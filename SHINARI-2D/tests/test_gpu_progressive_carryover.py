"""Progressive subset reduction combined with the carry-over on the GPU route.

Worker 0.14.0 adds a stateful carry-over session that also runs the
progressive chain (src/gpu_worker/shinari_gpu_zncc). This file starts with
the wire contract the session, the client and the provider share
(stateful_protocol: the kinds 5 and 6, the per-point chain record, its stop
reasons and flags, and their checks) and with the two keyword arguments the
parent session's carry-over procedure gained for the chain's first-stage
failures (StatefulZNCCSession._carryover_rows). The session itself
(progressive_carryover_backend.ProgressiveCarryoverSession) is tested against
the CPU's _match_progressive_carryover_point in later sections: every image
of a scene gives the session the inputs the CPU engine gave its points, and
every point's row, chain record and chain values are compared. No GPU is
needed: the session runs with OpenCV in place of the CUDA search of each
stage and of the target-size search, and the worker's NumPy IC-GN in place of
the CUDA kernel, as in tests/test_gpu_carryover.py. From worker 0.14.0 the
session warps the templates with Keys' cubic kernel (a = -0.75) in float64 at
positions that are not rounded (a CUDA kernel; here its NumPy twin
progressive_warp.HostTemplateWarp), and the CPU engine it
is compared with makes the same templates bit for bit through
scripts/gpu_qualification/keys_template_warp.py in place of the product's
OpenCV warpAffine (which rounds the positions to 1/32 px and sums in
float32), so the comparisons keep their conditions.

The last sections connect the route (worker.py, worker_client.py,
provider.py, dic_engine.py): the worker builds the session and writes each
chain record into shared memory, the client and the provider check it, and
the engine stores the rows, decides which missing points the review may
retry, and counts its diagnostics from the record. There the product's
provider, client and worker run in this process around the emulated session,
and every output of the engine is compared with the CPU engine's.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import json
import os
import threading
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.gpu_qualification import keys_template_warp as substitute
from scripts.gpu_qualification.record_product_qualification import _session_order_evidence
from src.core import dic_engine
from src.core import progressive_dic
from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core.gpu_execution import GPUSequenceDataError
from src.gpu import provider as provider_module
from src.gpu.worker_client import GPUWorkerProtocolError, ShinariGPUWorkerClient
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
from src.gpu_worker.shinari_gpu_zncc import patch_correlation
from src.gpu_worker.shinari_gpu_zncc import progressive_backend
from src.gpu_worker.shinari_gpu_zncc import progressive_carryover_backend as pcb
from src.gpu_worker.shinari_gpu_zncc import progressive_warp as pw
from src.gpu_worker.shinari_gpu_zncc import stateful_backend
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
from src.gpu_worker.shinari_gpu_zncc import worker as worker_module
from src.gpu_worker.shinari_gpu_zncc.capability import CapabilityReport
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.errors import (
    UnsupportedWorkloadError, ZNCCExecutionError, failure_code,
)
from src.gpu_worker.shinari_gpu_zncc.fused_backend import FusedZNCCOptions
from src.gpu_worker.shinari_gpu_zncc.progressive_warp import warp_inverses
from src.gpu_worker.shinari_gpu_zncc.stateful_backend import StatefulZNCCSession
from tests.carryover_progressive_support import (
    analytic_image, analytic_texture, motion, occlude, speckle, translate,
)
from tests.test_gpu_carryover import (
    _EmulatedProvider, _SeededMatcher, _Store, _hard_image, _params, _texture,
)

SEQUENCE = (33, 29, 25, 21, 17)
RADII = (4, 8, 10)


@pytest.fixture
def cpu_patch_pairs(monkeypatch):
    """OpenCV in place of the CUDA correlation of the one-sided and fallback fits."""
    def pairs(patches, templates, *, device_index=0, threads_per_block=512):
        return np.stack([cv2.matchTemplate(np.ascontiguousarray(p), np.ascontiguousarray(t),
                                           cv2.TM_CCOEFF_NORMED) for p, t in zip(patches, templates)])
    monkeypatch.setattr(patch_correlation, "correlate_patch_pairs", pairs)


def _keys_cpu(monkeypatch):
    """The CPU warps its templates as the GPU does: Keys' cubic kernel in float64.

    progressive_dic.match_seeded_subset calls the substitute
    (keys_template_warp.KeysTemplateWarp) instead of the product's OpenCV
    warped_reference_template (the same footprints and calls); the returned
    substitute counts the templates it made.
    """
    warp = substitute.KeysTemplateWarp()
    monkeypatch.setattr(progressive_dic, "warped_reference_template", warp)
    return warp


# --- Wire constants -----------------------------------------------------------

def test_carry_kinds_are_the_product_kinds():
    for name in ("CARRY_FAILED", "CARRY_FROM_START", "CARRY_FROM_SEARCH", "CARRY_PEAK_FIT",
                 "CARRY_FALLBACK_FIT", "CARRY_FROM_PROGRESSIVE", "CARRY_PROGRESSIVE_FALLBACK_FIT"):
        assert getattr(protocol, name) == getattr(dic_engine, name), name
    assert protocol.CARRY_KINDS == (0, 1, 2, 3, 4)
    assert protocol.PROGRESSIVE_CARRY_KINDS == (0, 1, 2, 3, 4, 5, 6)


def test_chain_record_layout():
    assert protocol.CHAIN_COLUMNS == ("chain_ran", "selected_subset", "target_reached",
                                      "stop_reason", "boundary_expansions", "flags")
    assert protocol.CHAIN_WIDTH == 6 and protocol.CHAIN_UNSET == -1
    assert protocol.chain_record_spec(7) == (np.dtype("int32"), (7, 6))
    flags = (protocol.CHAIN_ICGN_ATTEMPTED, protocol.CHAIN_ICGN_ACCEPTED,
             protocol.CHAIN_RETAINED, protocol.CHAIN_RETRYABLE)
    assert flags == (1, 2, 4, 8) and protocol.CHAIN_FLAG_MASK == 15
    assert sorted(protocol.CHAIN_REASON_NAMES) == [1, 2, 3, 4, 5, 6]
    assert protocol.CHAIN_REASON_NONE == 0 and protocol.CHAIN_REASON_NONE not in protocol.CHAIN_REASON_NAMES


def _stage_reason_names():
    """The failure names ProgressiveZNCCSession._stage assigns."""
    tree = ast.parse(Path(progressive_backend.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_stage":
            return {item.value.value for item in ast.walk(node)
                    if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str)
                    and any(isinstance(t, ast.Subscript) and getattr(t.value, "id", "") == "reasons"
                            for t in item.targets)}
    raise AssertionError("ProgressiveZNCCSession._stage not found")


def test_stop_reasons_name_the_stage_failures_of_both_routes():
    names = set(protocol.CHAIN_REASON_NAMES.values())
    assert names == _stage_reason_names()
    product_source = Path(progressive_dic.__file__).read_text(encoding="utf-8-sig")
    for name in names:
        assert f'"{name}"' in product_source, name


def _cpu_chain(reference, centre):
    return progressive_dic.match_progressive_point(
        reference, reference, centre, subset_sequence=(33, 29), capture_radius=6,
        refine_search_radii=(4,), subpixel_method="parabola",
        subpixel_offset=OpenCVBackend._subpixel_offset)


def test_stop_status_is_the_cpu_chain_status():
    rng = np.random.default_rng(20261112)
    reference = cv2.GaussianBlur(rng.uniform(0, 255, (80, 80)), (0, 0), 1.2).astype(np.float32)
    first = _cpu_chain(reference, (14.0, 40.0))
    assert first.selected_subset_size is None
    assert protocol.chain_stop_status((33, 29), 0, protocol.CHAIN_REASON_OUTSIDE_IMAGE) == first.status
    ring = reference.copy()
    ring[26:55, 26:55] = 100.0  # 33 keeps its outer texture, 29 is flat
    later = _cpu_chain(ring, (40.0, 40.0))
    assert later.selected_subset_size == 33
    assert protocol.chain_stop_status((33, 29), 33, protocol.CHAIN_REASON_FLAT) == later.status
    assert (protocol.chain_stop_status(SEQUENCE, np.int32(25), np.int32(4))
            == "subset_21:best_peak_on_search_boundary")


@pytest.mark.parametrize("selected, reason", [
    (17, 4), (31, 4), (0, 0), (0, 7), (0, True), (29.0, 4), (0, 2.0),
])
def test_stop_status_rejects_what_no_stopped_chain_has(selected, reason):
    with pytest.raises(ValueError):
        protocol.chain_stop_status(SEQUENCE, selected, reason)


# --- Chain record checks ------------------------------------------------------

def _icgn_record():
    return np.array([
        [0, 0, 0, 0, 0, 0],    # no chain
        [1, 17, 1, 0, 2, 3],   # target, IC-GN accepted
        [1, 17, 1, 0, 0, 5],   # target, rejected, the chain's value kept
        [1, 17, 1, 0, 0, 9],   # target, rejected and missing, retryable
        [1, 25, 0, 6, 2, 1],   # stopped at 21, rejected and missing
        [1, 29, 0, 4, 4, 3],   # stopped at 25 after every radius, accepted
        [1, 0, 0, 1, 0, 0],    # first stage outside the image
    ], dtype=np.int32)


def _peak_record():
    return np.array([
        [0, 0, 0, 0, 0, 0],
        [1, 17, 1, 0, 1, 0],
        [1, 33, 0, 2, 0, 0],
        [1, 0, 0, 3, 0, 0],
    ], dtype=np.int32)


def test_valid_chain_records_pass():
    for record, icgn in ((_icgn_record(), True), (_peak_record(), False)):
        assert protocol.validate_chain_record(record, len(record), SEQUENCE, RADII, icgn=icgn) is record
    empty = np.zeros((0, 6), dtype=np.int32)
    assert protocol.validate_chain_record(empty, 0, SEQUENCE, RADII, icgn=True) is empty


@pytest.mark.parametrize("row, column, value, message", [
    (0, 4, 1, "all-zero"),
    (1, 0, 2, "0 or 1"),
    (1, 2, -1, "unset"),
    (1, 1, 31, "size of subset_sequence"),
    (5, 2, 1, "target_reached"),
    (1, 2, 0, "target_reached"),
    (5, 3, 0, "stop_reason"),
    (1, 3, 3, "stop_reason"),
    (6, 3, 7, "stop_reason"),
    (6, 4, 1, "boundary_expansions"),
    (5, 4, 5, "boundary_expansions"),
    (1, 5, 19, "unknown chain flags"),
    (1, 5, 2, "attempted exactly"),
    (6, 5, 1, "attempted exactly"),
    (1, 5, 7, "exclude"),
    (3, 5, 13, "exclude"),
])
def test_chain_record_violations_are_refused(row, column, value, message):
    record = _icgn_record()
    record[row, column] = value
    with pytest.raises(ValueError, match=message):
        protocol.validate_chain_record(record, len(record), SEQUENCE, RADII, icgn=True)


def test_chain_record_shape_dtype_and_peak_flags_are_checked():
    record = _icgn_record()
    with pytest.raises(ValueError, match="int32"):
        protocol.validate_chain_record(record.astype(np.int64), len(record), SEQUENCE, RADII, icgn=True)
    with pytest.raises(ValueError, match="int32"):
        protocol.validate_chain_record(record[:, :5].copy(), len(record), SEQUENCE, RADII, icgn=True)
    with pytest.raises(ValueError, match="int32"):
        protocol.validate_chain_record(record, len(record) + 1, SEQUENCE, RADII, icgn=True)
    peak = _peak_record()
    peak[1, 5] = 1
    with pytest.raises(ValueError, match="IC-GN only"):
        protocol.validate_chain_record(peak, len(peak), SEQUENCE, RADII, icgn=False)
    with pytest.raises(ValueError, match="subset_sequence"):
        protocol.validate_chain_record(record, len(record), (17, 33), RADII, icgn=True)
    with pytest.raises(ValueError, match="refine_radii"):
        protocol.validate_chain_record(record, len(record), SEQUENCE, (), icgn=True)


def _rows(found, kinds, width=14):
    rows = np.full((len(found), width), np.nan)
    rows[:, 0] = np.arange(len(found))
    rows[:, 1] = found
    rows[:, 5] = kinds
    return rows


def _icgn_nan_case():
    record = np.array([
        [0, 0, 0, 0, 0, 0],    # no chain: missing
        [1, 17, 1, 0, 2, 3],   # accepted: kind 5
        [1, 17, 1, 0, 0, 9],   # rejected, missing, retryable
        [1, 25, 0, 6, 2, 1],   # rejected, missing
        [1, 0, 0, 1, 0, 0],    # first stage failed: IC-GN from the start (kind 1)
        [1, 0, 0, 3, 0, 0],    # first stage failed: searched (kind 2)
        [1, 0, 0, 2, 0, 0],    # first stage failed: missing
    ], dtype=np.int32)
    return record, _rows([0, 1, 0, 0, 1, 1, 0], [0, 5, 0, 0, 1, 2, 0])


def _icgn_parabola_case():
    record = np.array([
        [0, 0, 0, 0, 0, 0],
        [1, 17, 1, 0, 2, 3],   # accepted: kind 5
        [1, 17, 1, 0, 0, 5],   # rejected: kind 6
        [1, 29, 0, 4, 4, 5],   # stopped at 25, rejected: kind 6
        [1, 0, 0, 1, 0, 0],    # first stage failed: peak fit after rejection (kind 4)
        [1, 0, 0, 2, 0, 0],    # first stage failed: IC-GN from the start
    ], dtype=np.int32)
    return record, _rows([0, 1, 1, 1, 1, 1], [0, 5, 6, 6, 4, 1], width=20)


def _peak_case():
    record = np.array([
        [0, 0, 0, 0, 0, 0],    # its start's search succeeded: kind 3
        [0, 0, 0, 0, 0, 0],    # not matched
        [1, 17, 1, 0, 1, 0],   # the chain: kind 5
        [1, 33, 0, 2, 0, 0],   # stopped at 29, keeps 33: kind 5
        [1, 0, 0, 1, 0, 0],    # first stage failed: grid search fitted (kind 3)
        [1, 0, 0, 3, 0, 0],    # first stage failed: missing
    ], dtype=np.int32)
    return record, _rows([1, 0, 1, 1, 1, 0], [3, 0, 5, 5, 3, 0])


@pytest.mark.parametrize("case, icgn, fallback", [
    (_icgn_nan_case, True, "nan"), (_icgn_parabola_case, True, "parabola"),
    (_peak_case, False, "nan"), (_peak_case, False, "parabola"),
])
def test_valid_chain_rows_pass(case, icgn, fallback):
    record, rows = case()
    protocol.validate_chain_record(record, len(record), SEQUENCE, RADII, icgn=icgn)
    assert protocol.validate_chain_rows(rows, record, icgn=icgn, icgn_fallback=fallback) is not None


@pytest.mark.parametrize("case, icgn, fallback, row, found, kind, message", [
    (_icgn_nan_case, True, "nan", 0, 1, 1, "without a chain"),
    (_icgn_nan_case, True, "nan", 1, 1, 6, "IC-GN outcome"),
    (_icgn_nan_case, True, "nan", 2, 1, 5, "IC-GN outcome"),
    (_icgn_nan_case, True, "nan", 4, 1, 3, "carry-over row"),
    (_icgn_nan_case, True, "nan", 4, 1, 5, "carry-over row"),
    (_icgn_nan_case, True, "nan", 4, 0, 1, "solved row"),
    (_icgn_nan_case, True, "nan", 6, 1, 0, "solved row"),
    (_icgn_nan_case, True, "nan", 1, 1, 7, "unknown carry-over kind"),
    (_icgn_nan_case, True, "nan", 1, 1, np.nan, "unknown carry-over kind"),
    (_icgn_nan_case, True, "nan", 1, 0.5, 5, "found"),
    (_icgn_nan_case, True, "nan", 4, 1, 4, "no peak fit"),
    (_icgn_parabola_case, True, "parabola", 2, 1, 5, "IC-GN outcome"),
    (_peak_case, False, "nan", 2, 1, 3, "gives kind 5"),
    (_peak_case, False, "nan", 4, 1, 5, "kind 0 or 3"),
    (_peak_case, False, "nan", 0, 1, 5, "kind 0 or 3"),
    (_peak_case, False, "nan", 4, 1, 1, "kind 0 or 3"),
])
def test_chain_row_violations_are_refused(case, icgn, fallback, row, found, kind, message):
    record, rows = case()
    rows[row, 1], rows[row, 5] = found, kind
    with pytest.raises(ValueError, match=message):
        protocol.validate_chain_rows(rows, record, icgn=icgn, icgn_fallback=fallback)


def test_chain_rows_follow_the_fallback_setting():
    # icgn_fallback="parabola": a rejected chain IC-GN always keeps the chain's value.
    record, rows = _icgn_parabola_case()
    record[2, 5] = protocol.CHAIN_ICGN_ATTEMPTED
    rows[2, 1], rows[2, 5] = 0, protocol.CARRY_FAILED
    protocol.validate_chain_record(record, len(record), SEQUENCE, RADII, icgn=True)
    with pytest.raises(ValueError, match="keeps the chain's value"):
        protocol.validate_chain_rows(rows, record, icgn=True, icgn_fallback="parabola")
    # icgn_fallback="nan" never keeps it.
    record, rows = _icgn_nan_case()
    record[2, 5] = protocol.CHAIN_ICGN_ATTEMPTED | protocol.CHAIN_RETAINED
    rows[2, 1], rows[2, 5] = 1, protocol.CARRY_PROGRESSIVE_FALLBACK_FIT
    protocol.validate_chain_record(record, len(record), SEQUENCE, RADII, icgn=True)
    with pytest.raises(ValueError, match="never keeps"):
        protocol.validate_chain_rows(rows, record, icgn=True, icgn_fallback="nan")


def test_chain_rows_must_describe_the_record_points():
    record, rows = _icgn_nan_case()
    with pytest.raises(ValueError, match="same points"):
        protocol.validate_chain_rows(rows[:, :13], record, icgn=True, icgn_fallback="nan")
    with pytest.raises(ValueError, match="same points"):
        protocol.validate_chain_rows(rows[:-1], record, icgn=True, icgn_fallback="nan")
    with pytest.raises(ValueError, match="icgn_fallback"):
        protocol.validate_chain_rows(rows, record, icgn=True, icgn_fallback="none")


# --- The parent's carry-over procedure on a subset of the points --------------

def test_carryover_rows_keywords_are_keyword_only_with_the_former_defaults():
    parameters = inspect.signature(StatefulZNCCSession._carryover_rows).parameters
    for name in ("frame_points", "prepared"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is None


@pytest.mark.parametrize("frame_points", [2, True, np.bool_(True), 3.0])
def test_carryover_rows_refuses_a_frame_count_below_its_points(frame_points):
    session = StatefulZNCCSession.__new__(StatefulZNCCSession)
    with pytest.raises(ValueError, match="frame_points"):
        session._carryover_rows(None, None, None, None, np.ones(3, dtype=bool),
                                frame_points=frame_points)


@pytest.mark.parametrize("changes", [
    dict(), dict(icgn_interp="bspline3"), dict(icgn_fallback="parabola"),
    dict(subpixel_method="parabola"),
])
def test_carryover_rows_keywords_keep_the_rows_and_solve_a_subset(monkeypatch, cpu_patch_pairs,
                                                                  changes):
    """Each image of the hard carry-over sequence (competing peaks, failures,
    the fallback fit) is also solved with explicit keywords equal to the
    defaults, and for every other point only, counted against the image."""
    original = StatefulZNCCSession._carryover_rows
    original_candidates = StatefulZNCCSession._carryover_candidates
    denominators = []

    def recording(self, image, state, rounded, compact, ids, zncc, initial, prepared, frame_points):
        denominators.append(frame_points)
        return original_candidates(self, image, state, rounded, compact, ids, zncc, initial,
                                   prepared, frame_points)

    checked = []

    def checking(self, image, state, rounded, seeds, active, **keywords):
        assert not keywords  # the parent's match passes the defaults
        rows, search_ms = original(self, image, state, rounded, seeds, active)
        counters = (self.last_candidate_triggered, self.last_candidate_switched)
        count = int(np.count_nonzero(active))
        refiner = self.refiner
        prepared = refiner.prepare_frame(image) if refiner is not None else None
        frames = getattr(refiner, "frames", 0)
        del denominators[:]
        again, _ = original(self, image, state, rounded, seeds, active,
                            frame_points=count, prepared=prepared)
        assert again.tobytes() == rows.tobytes()
        assert getattr(refiner, "frames", 0) == frames  # the given preparation was used
        assert all(value == count for value in denominators)
        subset = active & (np.arange(len(active)) % 2 == 0)
        del denominators[:]
        part, _ = original(self, image, state, rounded, seeds, subset,
                           frame_points=count, prepared=prepared)
        assert getattr(refiner, "frames", 0) == frames
        assert all(value == count for value in denominators)
        assert part[subset].tobytes() == rows[subset].tobytes()
        rest = ~subset
        np.testing.assert_array_equal(part[rest, 0], np.flatnonzero(rest))
        assert not part[rest, 1].any() and (part[rest, 5] == protocol.CARRY_FAILED).all()
        assert np.isnan(part[rest][:, [2, 3, 4, 6, 7, 8, 9, 10, 11]]).all()
        assert (part[rest, 12] == ir.STATUS_REFERENCE_OUT_OF_BOUNDS).all()
        assert not part[rest, 13].any()
        checked.append(len(denominators))
        self.last_candidate_triggered, self.last_candidate_switched = counters
        return rows, search_ms

    monkeypatch.setattr(StatefulZNCCSession, "_carryover_candidates", recording)
    monkeypatch.setattr(StatefulZNCCSession, "_carryover_rows", checking)
    params = _params(subset_size=15, step_size=9, search_range=8, **changes)
    texture = _texture()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_EmulatedProvider())
    try:
        engine.set_reference_image(_hard_image(texture, 0), (3, 3, 154, 154))
        for k in range(1, 5):
            engine.process_frame(_hard_image(texture, k))
    finally:
        engine.close()
    assert len(checked) == 4
    if changes.get("subpixel_method", "icgn") == "icgn" and changes.get("icgn_interp", "bspline5") == "bspline5":
        # The competing peaks of the subset's searched points were refined.
        assert sum(checked) > 0


# --- The combined session: emulation ------------------------------------------

STAGE_KEYS = pcb.STAGE_TEMPLATE_KEYS
_CARRY_FINAL_STATUSES = (2, 3, 4, 9)   # the engine's _CARRY_GPU_FINAL_STATUSES


def _bits(value):
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


class _StageMatcher:
    """OpenCV in place of the CUDA ``match_seeded`` of one stage (full search domain).

    It correlates the plain reference template, or the warped one the session
    recorded for this image and stage, with cv2.matchTemplate on float32, as
    progressive_dic.match_seeded_subset does, and takes the first maximum in
    row-major order. Each call also checks that the template arrays the
    session installed hold, for every point it matches, the statistics of
    exactly that template: a warped template left from another image or stage
    fails here.
    """

    def __init__(self, session, size, radius):
        self.session = session
        self.geometry = ZNCCGeometry(size, radius)
        reference = session.reference
        self.cx, self.cy = session.grid[:, 0].copy(), session.grid[:, 1].copy()
        half = size // 2
        height, width = reference.shape
        self.valid = ((self.cx - half >= 0) & (self.cy - half >= 0)
                      & (self.cx + half + 1 <= width) & (self.cy + half + 1 <= height))
        self.valid_indices = np.flatnonzero(self.valid).astype(np.int64)
        offsets = np.arange(-half, half + 1)
        ids = self.valid_indices
        self.plain = np.ascontiguousarray(reference[self.cy[ids][:, None, None] + offsets[None, :, None],
                                                    self.cx[ids][:, None, None] + offsets[None, None, :]])
        self.plain_statistics = pcb.template_statistics(np, self.plain)
        for name in STAGE_KEYS:
            setattr(self, name, self.plain_statistics[name].copy())
        self.calls = []
        self.closed = False

    def match_seeded(self, image, seeds, active, *, full_domain=True):
        assert full_domain is True and not self.closed
        g = self.geometry
        half, radius, m, patch = g.half, g.search_range, g.response_size, g.patch_size
        n = len(self.cx)
        height, width = image.shape
        active = np.asarray(active, dtype=bool)
        centres = np.column_stack((self.cx, self.cy))
        shift = (np.rint(centres + np.where(active[:, None], seeds, 0.0)) - centres).astype(np.int64)
        x0 = self.cx + shift[:, 0] - half - radius
        y0 = self.cy + shift[:, 1] - half - radius
        valid = (self.valid & active & (x0 >= 0) & (y0 >= 0)
                 & (x0 + patch <= width) & (y0 + patch <= height))
        position = np.full(n, -1, dtype=np.int64)
        position[self.valid_indices] = np.arange(len(self.valid_indices))
        warped_ids, warped = self.session._frame_templates.get(
            g.subset_size, (np.zeros(0, dtype=np.int64), None))
        row_of = {int(i): j for j, i in enumerate(warped_ids)}
        installed = pcb.template_statistics(np, warped) if row_of else None
        peak_x = np.full(n, -1, dtype=np.int32)
        peak_y = np.full(n, -1, dtype=np.int32)
        score = np.full(n, np.nan, dtype=np.float32)
        cross = np.full((n, 5), np.nan, dtype=np.float32)
        for i in np.flatnonzero(valid):
            pos, j = int(position[i]), row_of.get(int(i))
            if j is None:
                template = self.plain[pos]
                expected = {name: self.plain_statistics[name][pos] for name in STAGE_KEYS}
            else:
                template = warped[j]
                expected = {name: installed[name][j] for name in STAGE_KEYS}
            for name in STAGE_KEYS:
                assert _bits(getattr(self, name)[pos]) == _bits(expected[name]), \
                    (g.subset_size, radius, int(i), name, j is not None)
            window = np.ascontiguousarray(image[y0[i]:y0[i] + patch, x0[i]:x0[i] + patch],
                                          dtype=np.float32)
            surface = cv2.matchTemplate(window, np.ascontiguousarray(template, dtype=np.float32),
                                        cv2.TM_CCOEFF_NORMED)
            finite = np.where(np.isfinite(surface), surface, -np.inf)
            py, px = np.unravel_index(int(np.argmax(finite)), surface.shape)
            peak_x[i], peak_y[i], score[i] = px, py, surface[py, px]
            cross[i] = (surface[py, px], surface[py, max(0, px - 1)], surface[py, min(m - 1, px + 1)],
                        surface[max(0, py - 1), px], surface[min(m - 1, py + 1), px])
        self.calls.append((g.subset_size, radius, np.flatnonzero(valid)))
        bounds = np.zeros((n, 4), dtype=np.int32)
        bounds[valid] = (0, m, 0, m)
        # The fused kernel's name: the provider accepts a frame only from it.
        return CompactZNCCResult(peak_x, peak_y, score, cross, valid, "cuda:0", 1, 0.25,
                                 response_bounds=bounds, algorithm="cupy-fused-shared")

    def close(self):
        self.closed = True
        self.session.closed_matchers.append((self.geometry.subset_size, self.geometry.search_range))


class _Refiner:
    """The worker's NumPy IC-GN (LAPACK invariants) in place of a CUDA IC-GN session.

    ``step`` 2 serves the parent's store, whose slot 2i is point i; 1 a
    session of another subset size, whose rows are the points.
    """

    def __init__(self, reference, center_x, center_y, size, settings, step):
        self.points = ir.prepare_reference(reference, np.asarray(center_x, dtype=np.int64),
                                           np.asarray(center_y, dtype=np.int64), size,
                                           inverse="lapack", shape=settings.shape)
        self.precomp = self.points
        self.settings, self.step, self.size = settings, step, size
        self.last_kernel_ms = 0.0
        self.frames = 0
        self.calls = []
        self.closed = False

    def prepare_frame(self, image):
        self.frames += 1
        self.last_kernel_ms = 0.0
        return ir.prepare_current(image, self.settings.interpolation)

    def refine_batch(self, prepared, shape, settings, precomp, rows, ox, oy, initial, valid, *,
                     backend="cuda"):
        assert backend == "cuda" and precomp is self.precomp
        assert settings.shape == self.settings.shape
        rows = np.asarray(rows, dtype=np.int64)
        assert np.all(rows % self.step == 0)
        initial = np.asarray(initial, dtype=np.float64)
        assert initial.shape == (len(rows), ir.p_width(settings.shape))
        self.calls.append((rows // self.step, initial.copy()))
        self.last_kernel_ms += 0.1
        return ir.refine_batch(prepared, shape, settings, self.points, rows // self.step, ox, oy,
                               initial, valid)

    def close(self):
        self.closed = True


class _ParentMatcher(_SeededMatcher):
    """The parent's target-size search (tests/test_gpu_carryover.py), closable."""

    def close(self):
        pass


class _ParentStore(_Store):
    def close(self):
        pass


class _EmulatedCombinedSession(pcb.ProgressiveCarryoverSession):
    """The session with NumPy arrays, emulated matchers, IC-GN and template kernel, and no
    device memory check."""

    free_bytes = None

    def _bind(self, active):
        pass

    def _array_module(self):
        return np

    def _new_template_warp(self):
        # The NumPy twin of CudaTemplateWarp (tests/test_gpu_progressive_warp_cuda.py
        # fixes the two to each other on a real GPU).
        return pw.HostTemplateWarp(self.reference)

    def _new_stage_matcher(self, size, radius, options):
        assert options.track_outside_max is False
        return _StageMatcher(self, size, radius)

    def _new_size_refiner(self, size):
        assert size != self.ss
        return _Refiner(self.reference, self.grid[:, 0], self.grid[:, 1], size, self.settings, 1)

    def _device_free_bytes(self):
        return self.free_bytes

    def _release_unused(self, matcher):
        pass


def _metadata(params, **changes):
    values = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0,
                  state_epoch=0, mode="carryover", global_motion_comp=False,
                  icgn_fallback=str(params.icgn_fallback))
    values.update(changes)
    return values


def _icgn_settings(params):
    return ir.ICGNSettings(
        interpolation=params.icgn_interp, max_iter=int(params.icgn_max_iter),
        conv_tol=float(params.icgn_conv_tol), reject_zncc=float(params.icgn_reject_zncc),
        seed_retry=False, seed_retry_max_dev=float(params.icgn_seed_retry_max_dev),
        shape=str(params.icgn_shape))


def _combined_session(reference, centers, params, state, progressive, *, metadata=None,
                      cls=_EmulatedCombinedSession):
    """The parent's attributes as in tests/test_gpu_carryover.py, then the progressive set-up."""
    return _build_emulated(
        cls, reference, centers, subset_size=params.subset_size,
        search_range=params.search_range, metadata=metadata or _metadata(params), state=state,
        method=params.subpixel_method,
        settings=_icgn_settings(params) if params.subpixel_method == "icgn" else None,
        progressive=progressive)


def _build_emulated(cls, reference, centers, *, subset_size, search_range, metadata, state,
                    method, settings, progressive, fused_options=None):
    s = cls.__new__(cls)
    s.metadata = protocol.validate_metadata(metadata, "init")
    s.mode = s.metadata["mode"]
    s.n, s.ss = len(centers), int(subset_size)
    s.method = method
    s.settings = settings
    s.state = protocol.freeze_arrays(protocol.validate_state_arrays(state, s.n, s.ss, s._warp_width()))
    s.geometry = ZNCCGeometry(s.ss, int(search_range))
    s.image_shape = tuple(reference.shape)
    s.device_index = 0
    s.grid_shape = None
    s.carry_candidates = (s.mode == "carryover" and s.method == "icgn"
                          and settings.interpolation == "bspline5")
    s.epoch = s.frame_index = s.processed_frames = 0
    s.phase, s.failed, s.closed = "ready", False, False
    s._lock = threading.RLock()
    s.slots = 2 * np.arange(s.n, dtype=np.int64)
    s.attempt_id = "emulated"
    s.last_kernel_ms, s.last_algorithm, s.last_accepted = 0.0, "", 0
    s.last_status, s.last_retry_rounds, s.last_rescued = {}, 0, 0
    s.last_candidate_triggered = s.last_candidate_switched = 0
    s._nonfinite_operations, s.capability = [], None
    s.closed_matchers = []
    centres = np.asarray(centers, dtype=np.float64)
    s.matcher = _ParentMatcher(s.state["templates"], s.geometry, s.carry_candidates)
    s.refiner = (_Refiner(reference, np.rint(centres[:, 0]), np.rint(centres[:, 1]), s.ss,
                          s.settings, 2) if s.method == "icgn" else None)
    s.store = _ParentStore(s.refiner.points.status if s.refiner is not None
                           else np.full(s.n, ir.STATUS_RUNNING, dtype=np.uint8))
    config = progressive_backend.normalize_progressive_config(progressive, s.ss,
                                                              int(search_range))
    s._initialize_progressive(reference, centres, config, fused_options or FusedZNCCOptions())
    return s


def _combined_params(subpixel="icgn", *, subset=13, search=10, step=10, radii=(4, 8, 10),
                     fallback="nan", interp="bspline5", shape="affine", reject=None):
    values = dict(subset_size=subset, step_size=step, search_range=search,
                  fixed_reference_carryover=True, subpixel_method=subpixel, icgn_interp=interp,
                  icgn_fallback=fallback, icgn_shape=shape, n_workers=1,
                  extra={"intensity_mode": "native", "progressive_subset": {
                      "enabled": True, "start_subset_size": 33, "subset_step": 4,
                      "refine_search_radii": list(radii)}})
    if reject is not None:
        values["icgn_reject_zncc"] = reject
    return DICParameters(**values)


def _record_cpu_points(monkeypatch):
    """Record the CPU's per-point rows and chain outcomes, one entry per image."""
    real = dic_engine._match_progressive_carryover_point
    frames = []

    def point(i, context):
        if not frames or frames[-1]["context"] is not context:
            frames.append({"context": context, "rows": {}, "outcomes": {}})
        row, outcome = real(i, context)
        frames[-1]["rows"][i] = row
        frames[-1]["outcomes"][i] = outcome
        return row, outcome

    monkeypatch.setattr(dic_engine, "_match_progressive_carryover_point", point)
    return frames


def _frame_arrays(context, n):
    """The per-frame carry-over arrays the engine sends for the CPU's inputs of an image."""
    with np.errstate(invalid="ignore"):
        below = np.asarray(context["expected_score"], dtype=np.float64) - dic_engine.CARRY_RESEARCH_DROP
    return {"search_centers": np.array(context["search_centres"], dtype=np.float64),
            "template_epochs": np.zeros(n, dtype=np.int64),
            "update_mask": np.zeros(n, dtype=np.uint8),
            "start_warps": np.array(context["init_warp"], dtype=np.float64),
            "has_start": (np.asarray(context["init_source"]) != 0).astype(np.uint8),
            "research_below": below}


def _new_stats():
    return dict(frames=0, points=0, chained=0, kind5=0, kind6=0, flag8=0, first_failed=0,
                start_first_failed=0, nontarget=0, start_search=0, chained_later=0, warped=0,
                warp_outside=0, cropped=0, kernel_made=0, flat=0, capture=0, expansions=0,
                icgn_rows=0, icgn_max_diff=0.0, icgn_bit_equal=0, rejected_final=0,
                fallback_reasons=0, cpu_templates=0)


def _replayed_session_order(target, frames_sizes):
    """The IC-GN session order a combined session should record for these images.

    ``frames_sizes`` holds each image's refined subset sizes. The target size's
    session exists first; within an image the sizes are refined from the
    largest down, a size's session is made when it first appears, and a later
    launch of a size larger than the session made last is counted.
    """
    created, launches = [int(target)], 0
    for sizes in frames_sizes:
        for size in sorted({int(v) for v in sizes}, reverse=True):
            if size not in created:
                created.append(size)
            elif size > created[-1]:
                launches += 1
    return {"icgn_session_creation_order": created,
            "intermediate_subset_sizes": sorted(created[1:]),
            "larger_session_launches_after_smaller_creation": launches}


def _compare_frame(frame, context, record, rows, chain, detail, params, stats):
    """One image: every point's row, chain record and chain values against the CPU's."""
    icgn = params.subpixel_method == "icgn"
    quadratic = icgn and params.icgn_shape == "quadratic"
    sequence, radii = (tuple(int(v) for v in item) for item in context["progressive"])
    n = len(rows)
    protocol.validate_chain_record(chain, n, sequence, radii, icgn=icgn)
    protocol.validate_chain_rows(rows, chain, icgn=icgn, icgn_fallback=str(params.icgn_fallback))
    poi0 = context["poi0"]
    for i in range(n):
        row, outcome = record["rows"][i], record["outcomes"][i]
        where = (frame, i)
        found = bool(row[1])
        assert (rows[i, 1] == 1) == found, (where, row, rows[i])
        kind = int(row[10]) if found else protocol.CARRY_FAILED
        assert int(rows[i, 5]) == kind, (where, kind, rows[i, 5])
        if outcome is None:
            assert not chain[i].any(), (where, chain[i])
            if found and kind == protocol.CARRY_PEAK_FIT:
                stats["start_search"] += 1
        else:
            match = outcome.match
            size = int(match.selected_subset_size or 0)
            assert chain[i, 0] == 1 and chain[i, 1] == size, (where, chain[i], match)
            assert chain[i, 2] == int(match.success), (where, chain[i], match)
            assert chain[i, 4] == match.boundary_expansion_count, (where, chain[i], match)
            if match.success:
                assert chain[i, 3] == 0, (where, chain[i])
            else:
                assert protocol.chain_stop_status(sequence, size, int(chain[i, 3])) == match.status, \
                    (where, chain[i], match.status)
            flags = ((protocol.CHAIN_ICGN_ATTEMPTED if outcome.icgn_attempted else 0)
                     | (protocol.CHAIN_ICGN_ACCEPTED if outcome.icgn_accepted else 0)
                     | (protocol.CHAIN_RETAINED if outcome.retained else 0))
            if (outcome.icgn_attempted and not outcome.icgn_accepted and not outcome.retained
                    and bool(row[2])):
                flags |= protocol.CHAIN_RETRYABLE
            assert chain[i, 5] == flags, (where, chain[i], flags)
            if size:
                assert detail["selected"][i] == size, where
                assert _bits(detail["displacement"][i]) == _bits(
                    np.asarray(match.displacement_xy, dtype=np.float64)), \
                    (where, detail["displacement"][i], match.displacement_xy)
                assert _bits(detail["correlation"][i]) == _bits(np.float64(match.correlation)), \
                    (where, detail["correlation"][i], match.correlation)
            stats["chained"] += 1
            stats["chained_later"] += int(frame > 0)
            stats["first_failed"] += int(size == 0)
            # A point with a start whose first stage failed (IC-GN: the
            # carry-over procedure from that start; Parabola/Gaussian: the
            # failed search around it is kept).
            stats["start_first_failed"] += int(size == 0 and context["init_source"][i] != 0)
            stats["nontarget"] += int(icgn and 0 < size != sequence[-1])
            stats["flag8"] += int(bool(chain[i, 5] & protocol.CHAIN_RETRYABLE))
            # A rejected, missing chain IC-GN whose target template is
            # degenerate: the retry must skip it, whatever its status says.
            stats["rejected_final"] += int(size > 0 and not found and not row[2])
            stats["expansions"] += int(chain[i, 4])
            stats["flat"] += int(chain[i, 3] == protocol.CHAIN_REASON_FLAT)
            stats["capture"] += int(chain[i, 3] == protocol.CHAIN_REASON_CAPTURE)
        # The engine's retryable: a solved row, flag 8 of a rejected chain row,
        # the status rule otherwise (_store_carryover_provider_matrix).
        if found:
            retry = True
        elif chain[i, 0] == 1 and chain[i, 1] > 0:
            retry = bool(chain[i, 5] & protocol.CHAIN_RETRYABLE)
        else:
            retry = int(rows[i, 12]) not in _CARRY_FINAL_STATUSES
        assert retry == bool(row[2]), (where, retry, row, rows[i, 12])
        if not found:
            columns = [2, 3, 4, 6, 7, 8, 9, 10, 11] + (list(range(14, 20)) if quadratic else [])
            assert np.isnan(rows[i, columns]).all(), (where, rows[i])
            continue
        stats[f"kind{kind}"] = stats.get(f"kind{kind}", 0) + 1
        values = np.array([rows[i, 6], rows[i, 7], rows[i, 8], rows[i, 9], rows[i, 10],
                           rows[i, 11], rows[i, 4]]
                          + (list(rows[i, 14:20]) if quadratic else []), dtype=np.float64)
        expected = np.array(list(row[3:10]) + (list(row[11:17]) if quadratic else []),
                            dtype=np.float64)
        assert rows[i, 2] == np.float64(poi0[i, 0]) + rows[i, 6], where
        assert rows[i, 3] == np.float64(poi0[i, 1]) + rows[i, 7], where
        if icgn and kind in (protocol.CARRY_FROM_START, protocol.CARRY_FROM_SEARCH,
                             protocol.CARRY_FROM_PROGRESSIVE):
            # The worker's NumPy IC-GN is the CUDA kernel's specification, not
            # the CPU's _icgn_refine: its sums run in another order.
            difference = float(np.max(np.abs(values - expected)))
            stats["icgn_rows"] += 1
            stats["icgn_bit_equal"] += int(_bits(values) == _bits(expected))
            stats["icgn_max_diff"] = max(stats["icgn_max_diff"], difference)
            assert difference <= 1.0e-9, (where, kind, values, expected)
        else:
            assert _bits(values) == _bits(expected), (where, kind, values, expected)


def _compare_summaries(frame, record, chain, params, progressive, stats):
    """The engine's diagnostics from the chain record equal those from the CPU's outcomes.

    OpenCVBackend._progressive_carryover_chain_summary (GPU route) and
    _progressive_carryover_summary (CPU route) get the same final-solution
    masks: the image's rows before the engine's review, a random part of
    them, and their complement (the masks only change which points count as
    solved, so any mask checks the arithmetic).
    """
    icgn = params.subpixel_method == "icgn"
    ss = int(params.subset_size)
    n = len(chain)
    rows = [record["rows"][i] for i in range(n)]
    outcomes = [record["outcomes"][i] for i in range(n)]
    found = np.array([bool(row[1]) for row in rows])
    kinds = np.array([int(row[10]) if row[1] else 0 for row in rows])
    rng = np.random.default_rng(1000 + frame)
    sequence = tuple(progressive["subset_sequence"])
    for ok in (found, found & (rng.uniform(size=n) < 0.7), ~found):
        from_chain = ok & np.isin(kinds, (protocol.CARRY_FROM_PROGRESSIVE,
                                          protocol.CARRY_PROGRESSIVE_FALLBACK_FIT))
        expected = OpenCVBackend._progressive_carryover_summary(rows, outcomes, ok, from_chain,
                                                                ss, icgn)
        actual = OpenCVBackend._progressive_carryover_chain_summary(chain, ok, from_chain, ss,
                                                                    icgn, sequence)
        assert _bits(actual["subset_size"]) == _bits(expected["subset_size"]), frame
        assert actual["diagnostics"] == expected["diagnostics"], (frame, actual, expected)
        assert list(actual["diagnostics"]) == list(expected["diagnostics"])
        reasons = actual["diagnostics"]["fallback_reasons"]
        assert list(reasons) == list(expected["diagnostics"]["fallback_reasons"])
        assert all(type(v) is int for k, v in actual["diagnostics"].items()
                   if k != "fallback_reasons")
        assert all(type(k) is str and type(v) is int for k, v in reasons.items())
    stats["fallback_reasons"] += len(reasons)


def _run_combined(monkeypatch, params, reference, roi, frames):
    """Run the CPU engine and the emulated session on the same inputs, image by image.

    Both warp the templates with Keys' cubic kernel in float64 (the CPU
    through the substitute, the session through the kernel's NumPy twin); the session's IC-GN session order is checked against a replay of
    the sizes it refined.
    """
    records = _record_cpu_points(monkeypatch)
    cpu_warp = _keys_cpu(monkeypatch)
    engine = DICEngine(copy.deepcopy(params))
    session = None
    stats = _new_stats()
    refined_sizes = []
    try:
        engine.set_reference_image(reference, roi)
        backend = engine._backend
        n = len(backend._poi0)
        assert backend._ref.dtype == np.float32
        backend._gpu_template_epochs = np.zeros(n, dtype=np.int64)
        state = backend._gpu_state_snapshot()
        ss = int(params.subset_size)
        progressive = {
            "subset_sequence": [int(v) for v in backend._progressive_config.subset_sequence(ss)],
            "refine_search_radii": [int(v) for v in backend._progressive_config.refine_search_radii]}
        session = _combined_session(backend._ref, backend._poi0.astype(np.float64), params, state,
                                    progressive)
        for k, image in enumerate(frames):
            engine.process_frame(image)
            assert len(records) == k + 1
            record = records[k]
            context = record["context"]
            assert context["curr"].dtype == np.float32
            arrays = _frame_arrays(context, n)
            header = dict(schema_version=1, session_id="emulated", signature="0" * 64,
                          frame_index=k, state_epoch=k)
            rows, _ack = session.match(context["curr"], header, arrays)
            assert session._frame_templates == {}
            _compare_frame(k, context, record, rows, session.last_chain, session.last_chain_detail,
                           params, stats)
            _compare_summaries(k, record, session.last_chain, params, progressive, stats)
            for stage in session.last_progressive["stages"]:
                stats["warped"] += stage.get("warped_count", 0)
                stats["warp_outside"] += stage.get("warp_outside_count", 0)
                stats["cropped"] += stage.get("warp_cropped_count", 0)
                stats["kernel_made"] += stage.get("warp_kernel_count", 0)
            selected = session.last_chain_detail["selected"]
            refined_sizes.append(selected[selected > 0].tolist())
            record_progressive = session.execution_record()["progressive"]
            if params.subpixel_method == "icgn":
                expected = _replayed_session_order(ss, refined_sizes)
                for key, value in expected.items():
                    assert record_progressive[key] == value, (k, key, record_progressive[key], value)
                assert set(record_progressive["intermediate_subset_sizes"]) == set(session.size_refiners)
            else:
                assert record_progressive["icgn_session_creation_order"] == []
            json.dumps(session.execution_record(), allow_nan=False)
            update = dict(schema_version=1, session_id="emulated", signature="0" * 64,
                          frame_index=k, from_epoch=k, to_epoch=k + 1)
            session.update(update, arrays)
            stats["frames"] += 1
            stats["points"] += n
    finally:
        engine.close()
        if session is not None:
            session.close()
    stats["cpu_templates"] = cpu_warp.templates_returned
    return stats, session


# --- The combined session: scenes ---------------------------------------------

TEXTURE_SEED = 202611112


def _rotation_scene(**changes):
    texture = analytic_texture(TEXTURE_SEED)
    frames = [analytic_image(texture, motion(rotation_deg=5.0 * k)) for k in range(1, 7)]
    return (_combined_params(**changes), analytic_image(texture, motion()), (60, 60, 81, 81),
            frames)


def _stretch_shear_scene(**changes):
    # Turn and unequal stretch, then a shear: du/dx != dv/dy and du/dy != dv/dx.
    texture = analytic_texture(TEXTURE_SEED)
    shear = np.array([[.015, .03], [-.015, -.01]])
    mappings = [motion(rotation_deg=4.0 * k, stretch=(1 + .03 * k, 1 - .02 * k)) for k in (1, 2, 3)]
    mappings += [(mappings[-1][0] + k * shear, np.array([.3 * k, -.2 * k])) for k in (1, 2)]
    return (_combined_params(**changes), analytic_image(texture, motion()), (60, 60, 81, 81),
            [analytic_image(texture, mapping) for mapping in mappings])


def _edge_scene(subpixel="icgn", **changes):
    # No ROI: the 33 px first stage of the outer points leaves the image.
    texture = analytic_texture(202611071)
    frames = [analytic_image(texture, motion(rotation_deg=.5 * k, shift=(.6 * k, -.4 * k)))
              for k in (1, 2, 3)]
    return (_combined_params(subpixel, subset=21, search=6, step=30, radii=(2, 4, 6), **changes),
            analytic_image(texture, motion()), None, frames)


def _edge_occluded_scene(subpixel="icgn", **changes):
    # The edge scene with noise over the left and top 26 px of the second and
    # third images: the outer points have starts there, their searches around
    # the starts fail or lose correlation, and their 33 px first stage does
    # not fit the image.
    params, reference, roi, frames = _edge_scene(subpixel, **changes)
    rng = np.random.default_rng(202611121)
    for k in (1, 2):
        frames[k] = frames[k].copy()
        frames[k][:, :26] = rng.uniform(60.0, 140.0, (frames[k].shape[0], 26)).astype(np.float32)
        frames[k][:26, :] = rng.uniform(60.0, 140.0, (26, frames[k].shape[1])).astype(np.float32)
    return params, reference, roi, frames


def _edge_warp_scene(**changes):
    # Points 20-35 px from the left edge turn about (24, 100) by 5 degrees per
    # image: the 33 px plain template fits, the template warped by the
    # start's turn does not, and the stage matches the plain one there.
    texture = analytic_texture(TEXTURE_SEED)
    fixed = np.array([24.0, 100.0])
    centre = (200 - 1) / 2.0
    frames = []
    for k in range(1, 6):
        a = motion(rotation_deg=5.0 * k)[0]
        frames.append(analytic_image(texture, (a, fixed - centre - a @ (fixed - centre))))
    return (_combined_params(subset=13, search=3, step=5, radii=(2, 3), **changes),
            analytic_image(texture, motion()), (14, 80, 30, 40), frames)


def _capture_scene(subpixel="icgn", **changes):
    # 12.6 px in the first image: points keep the 33 px result.
    reference = speckle(160, 160, seed=59)
    frames = [translate(reference, *shift) for shift in ((12.6, -3.3), (13.4, -2.9), (14.1, -2.6))]
    return (_combined_params(subpixel, subset=15, search=15, step=9, radii=(4, 8, 12), **changes),
            reference, (40, 40, 80, 80), frames)


def _flat_scene(**changes):
    # A saturated 19 px square around (64, 64): the 17 px stage of that grid
    # point is flat, so it keeps the 21 px stage and refines there.
    reference = speckle(128, 128, seed=300)
    reference[55:74, 55:74] = 255
    frames = [np.roll(reference, shift, axis=(0, 1)) for shift in ((1, 2), (2, 3), (2, 5))]
    return (_combined_params(subset=17, search=10, step=6, radii=(4, 8, 10), **changes),
            reference, (38, 38, 49, 49), frames)


def _occluded_scene(subpixel="icgn", **changes):
    # The third image hides the centre: those points fail and restart.
    texture = analytic_texture(202611093)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k, shift=(.4 * k, -.2 * k)))
              for k in range(1, 6)]
    frames[2] = occlude(frames[2], 202611094)
    return (_combined_params(subpixel, subset=21, search=3, step=14, radii=(2, 3), **changes),
            analytic_image(texture, motion()), (55, 55, 91, 91), frames)


def _quadratic_scene(**changes):
    texture = analytic_texture(TEXTURE_SEED)
    frames = [analytic_image(texture, motion(rotation_deg=3.0 * k)) for k in range(1, 4)]
    return (_combined_params(shape="quadratic", **changes), analytic_image(texture, motion()),
            (60, 60, 81, 81), frames)


# scene, settings, and the counters of _new_stats that must be positive (the
# paths the scene takes)
COMBINED_CASES = {
    "rotation": (_rotation_scene, {}, ("warped", "kind5", "cropped")),
    "stretch_shear_bspline3": (_stretch_shear_scene, {"interp": "bspline3"}, ("warped", "kind5")),
    "edge": (_edge_scene, {}, ("first_failed", "start_first_failed", "warped",
                                "fallback_reasons")),
    "edge_occluded_fallback_parabola": (_edge_occluded_scene, {"fallback": "parabola"},
                                        ("start_first_failed",)),
    "edge_warp": (_edge_warp_scene, {}, ("warp_outside", "first_failed")),
    "capture": (_capture_scene, {}, ("nontarget", "capture", "kind5")),
    "capture_reject_parabola": (_capture_scene, {"fallback": "parabola", "reject": 1.0},
                                ("kind6",)),
    "capture_reject_nan": (_capture_scene, {"reject": 1.0}, ("flag8",)),
    "flat": (_flat_scene, {}, ("flat", "nontarget")),
    # Every IC-GN rejected: the flat point (degenerate target template)
    # stays unretryable although its rejected 21 px refinement converged.
    "flat_reject_nan": (_flat_scene, {"reject": 1.0}, ("flag8", "rejected_final")),
    "occluded_fallback_parabola": (_occluded_scene, {"fallback": "parabola"}, ("warped", "kind5")),
    "quadratic": (_quadratic_scene, {}, ("warped", "kind5", "cropped")),
    "peak_occluded_parabola": (_occluded_scene, {"subpixel": "parabola"},
                               ("start_search", "chained_later")),
    "peak_occluded_gaussian": (_occluded_scene, {"subpixel": "gaussian"},
                               ("start_search", "chained_later")),
    "peak_edge_parabola": (_edge_scene, {"subpixel": "parabola"},
                           ("first_failed", "fallback_reasons")),
    "peak_edge_occluded_parabola": (_edge_occluded_scene, {"subpixel": "parabola"},
                                    ("start_first_failed",)),
    "peak_capture_parabola": (_capture_scene, {"subpixel": "parabola"}, ("capture",)),
}


@pytest.mark.parametrize("case", sorted(COMBINED_CASES))
def test_session_reproduces_the_cpu_combination(monkeypatch, cpu_patch_pairs, case):
    """Every point of every image: the row, the chain record and the chain values.

    The chain (integer peaks from OpenCV, the peak fits, every whole-pixel,
    flatness and bounds decision) and the peak-fit rows must be the CPU's bit
    for bit; values refined by IC-GN within 1e-9, because the worker's NumPy
    IC-GN sums in the CUDA kernel's order. Both sides warp with Keys' cubic
    kernel in float64 (a template cut from an earlier stage of the session must
    equal the CPU's template made at that size).
    """
    scene, changes, required = COMBINED_CASES[case]
    stats, _session = _run_combined(monkeypatch, *scene(**changes))
    for name in required:
        assert stats[name] > 0, (name, stats)
    assert stats["chained"] > 0
    # The CPU really warped with the substitute where the session warped.
    if stats["warped"]:
        assert stats["cpu_templates"] > 0, stats


# --- The combined session: stages ---------------------------------------------

def _state_for(reference, centers, subset_size, warp_width=6):
    """A carry-over init state for ``centers`` on ``reference``."""
    n = len(centers)
    arrays = {key: np.zeros(shape, dtype=dtype)
              for key, (dtype, shape) in protocol.array_specs(n, subset_size, warp_width).items()}
    templates, rings, edges, valid = OpenCVBackend._reference_template_block(
        reference, centers, subset_size)
    arrays.update(templates=templates, template_rings=rings, template_edges=edges,
                  template_valid=valid, reference_centers=centers.copy(),
                  search_centers=centers.copy(), point_ids=np.arange(n, dtype=np.int64))
    arrays["active"][:] = 1
    return arrays


STAGE_SEQUENCE = (33, 29, 25, 21, 17, 13)
STAGE_RADII = (4, 8, 10)
STAGE_CAPTURE = 10
FLAT_POINT = (100.0, 100.0)


def _stage_fixture(subpixel="icgn"):
    """A reference with a saturated square, a turned current image and points near the edges."""
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    reference[90:111, 90:111] = 255.0
    current = analytic_image(texture, motion(rotation_deg=6.0, shift=(1.3, -0.7)))
    lines = np.array([17.0, 19.0, 22.0, 27.0, 60.0, 100.0, 140.0, 172.0, 177.0, 182.0])
    centers = np.array([(x, y) for y in lines for x in lines])
    params = _combined_params(subpixel, subset=13, search=STAGE_CAPTURE, radii=STAGE_RADII)
    progressive = {"subset_sequence": list(STAGE_SEQUENCE), "refine_search_radii": list(STAGE_RADII)}
    session = _combined_session(reference, centers, params, _state_for(reference, centers, 13),
                                progressive)
    return session, reference, current, centers


def _stage_inputs(centers, rng, radius):
    """Seeds, capture origins and start gradients of one stage attempt (all kinds).

    The capture origin lies within the slack the radius leaves for most
    points and just beyond it for some. Gradients: the true turn, a 25 degree
    turn, zero, an orientation-reversing warp, or no start.
    """
    n = len(centers)
    truth = (centers - 99.5) @ motion(rotation_deg=6.0)[0].T + 99.5 + (1.3, -0.7) - centers
    seed = truth + rng.uniform(-1.6, 1.6, (n, 2))
    slack = STAGE_CAPTURE - radius
    offset = rng.integers(-slack - 1, slack + 2, (n, 2))
    if slack == 0:
        offset[rng.uniform(size=n) < 0.8] = 0
    flat_point = int(np.flatnonzero((centers == FLAT_POINT).all(axis=1))[0])
    offset[flat_point] = 0
    origin = np.rint(seed).astype(np.int64) - offset
    turn = tuple(float(v) for v in (motion(rotation_deg=6.0)[0] - np.eye(2)).ravel())
    big = tuple(float(v) for v in (motion(rotation_deg=25.0)[0] - np.eye(2)).ravel())
    choices = [turn, big, (0.0, 0.0, 0.0, 0.0), (-0.5, 0.0, 0.0, -1.5), None]
    gradients = [choices[int(k)] for k in rng.integers(0, len(choices), n)]
    return seed, origin, gradients, flat_point


@pytest.mark.parametrize("size, radius", [(33, STAGE_CAPTURE), (25, 4), (21, 8), (13, 10)])
def test_stage_is_the_cpu_match_seeded_subset(monkeypatch, size, radius):
    """One stage attempt, warped or plain, point for point against progressive_dic.

    Accepted displacements and correlations bit for bit, and each failure
    with the reason the CPU names first (capture, image, flat, boundary,
    bounds), including warped footprints outside the image and flat plain
    templates. The CPU warps with the Keys substitute.
    """
    cpu_warp = _keys_cpu(monkeypatch)
    session, reference, current, centers = _stage_fixture()
    rng = np.random.default_rng(size * 100 + radius)
    seed, origin, gradients, flat_point = _stage_inputs(centers, rng, radius)
    n = len(centers)
    mask = rng.uniform(size=n) < 0.9
    mask[flat_point] = True
    warp = np.zeros(n, dtype=bool)
    inverses = np.zeros((n, 2, 2), dtype=np.float64)
    ids = np.flatnonzero([g is not None for g in gradients])
    inverses[ids], warp[ids] = warp_inverses(np.array([gradients[i] for i in ids], dtype=np.float64))
    stage = {}
    try:
        flat = session._stage_templates(size, mask, inverses, warp, stage)
        accepted, boundary, displacement, score, reasons, _ms = session._seeded_stage(
            current, size, radius, seed, mask, origin, flat, "parabola")
    finally:
        session._restore_stage_templates(size)
    codes = {name: code for code, name in protocol.CHAIN_REASON_NAMES.items()}
    seen = set()
    for i in np.flatnonzero(mask):
        cpu = progressive_dic.match_seeded_subset(
            reference, current, tuple(centers[i]), tuple(seed[i]), subset_size=size,
            search_radius=radius, capture_radius=STAGE_CAPTURE, subpixel_method="parabola",
            subpixel_offset=OpenCVBackend._subpixel_offset,
            capture_origin_xy=(int(origin[i, 0]), int(origin[i, 1])),
            template_gradient=gradients[i])
        seen.add(cpu.status)
        assert bool(accepted[i]) == cpu.success, (i, cpu.status, reasons[i])
        if cpu.success:
            assert _bits(displacement[i]) == _bits(np.asarray(cpu.displacement_xy)), i
            assert _bits(score[i]) == _bits(np.float64(cpu.correlation)), i
            assert reasons[i] == 0
        else:
            assert reasons[i] == codes[cpu.status], (i, cpu.status, reasons[i])
            assert bool(boundary[i]) == (cpu.status == "best_peak_on_search_boundary"), i
    assert not reasons[~mask].any() and not accepted[~mask].any()
    assert "ok" in seen and "local_search_exceeds_capture_bounds" in seen
    if size == 33:
        assert "full_search_domain_outside_image" in seen
        assert stage["warp_outside_count"] > 0
    if size == 13:
        assert "reference_subset_is_flat" in seen
    assert stage["warped_count"] > 0 and stage["warp_kernel_count"] > 0
    assert cpu_warp.templates_returned > 0


def test_stage_without_origin_or_warp_is_the_progressive_stage():
    """With origin 0 and plain templates a stage decides as ProgressiveZNCCSession._stage.

    The displacement adds the whole pixels before the subpixel offset, as the
    CPU does (test_stage_is_the_cpu_match_seeded_subset); _stage adds them
    after, so the two may differ in the last bit.
    """
    session, _reference, current, centers = _stage_fixture()
    rng = np.random.default_rng(7)
    n = len(centers)
    stage = progressive_backend.ProgressiveZNCCSession.__new__(
        progressive_backend.ProgressiveZNCCSession)
    stage.stage_matchers = session.stage_matchers
    stage.geometry = session.geometry
    stage.centers = session.centers
    stage.subpixel_method = "icgn"
    stage.stage_texture = {key: session._stage_texture[key[0]] for key in session.stage_matchers}
    names = dict(protocol.CHAIN_REASON_NAMES)
    for size, radius in ((33, STAGE_CAPTURE), (29, 4), (17, 8), (13, 10)):
        # The capture range less the radius is the slack of the search centre:
        # none for the full radius, 2 px or more for the others.
        spread = 0.49 if radius == STAGE_CAPTURE else 3.0
        seed = rng.uniform(-spread, spread, (n, 2))
        mask = rng.uniform(size=n) < 0.9
        compact, accepted, boundary, displacement, reasons = stage._stage(
            current, size, radius, seed, mask)
        ours = session._seeded_stage(current, size, radius, seed, mask,
                                     np.zeros((n, 2), dtype=np.int64), np.zeros(n, dtype=bool),
                                     "parabola")
        np.testing.assert_array_equal(ours[0], accepted)
        np.testing.assert_array_equal(ours[1], boundary)
        for i in np.flatnonzero(mask):
            expected = "ok" if ours[0][i] else names[int(ours[4][i])]
            assert reasons[i] == expected, (size, radius, i, reasons[i], expected)
        np.testing.assert_allclose(ours[2][accepted], displacement[accepted], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(ours[3][accepted], compact.score[accepted].astype(np.float64))
        assert accepted.any() and (mask & ~accepted).any()


def test_flat_warped_templates_fail_after_the_capture_and_image_checks():
    session, _reference, current, centers = _stage_fixture()
    size, radius = 29, 4
    n = len(centers)
    seed = np.zeros((n, 2))
    origin = np.zeros((n, 2), dtype=np.int64)
    capture = np.zeros(n, dtype=bool)
    capture[::7] = True
    origin[capture] = (8, 0)        # the capture range then excludes radius 4 around 0
    flat = np.zeros(n, dtype=bool)
    flat[::3] = True
    mask = np.ones(n, dtype=bool)
    matcher = session.stage_matchers[size, radius]
    before = len(matcher.calls)
    accepted, _boundary, _d, _s, reasons, _ms = session._seeded_stage(
        current, size, radius, seed, mask, origin, flat, "parabola")
    requested = matcher.calls[before][2]
    assert not set(np.flatnonzero(flat)) & set(requested)
    half = size // 2
    cx, cy = centers[:, 0], centers[:, 1]
    domain = (session._stage_fits[size] & (cx - half - radius >= 0) & (cy - half - radius >= 0)
              & (cx + half + radius + 1 <= 200) & (cy + half + radius + 1 <= 200))
    assert (reasons[capture] == protocol.CHAIN_REASON_CAPTURE).all()
    outside = flat & ~capture & ~domain
    assert outside.any() and (reasons[outside] == protocol.CHAIN_REASON_OUTSIDE_IMAGE).all()
    inside = flat & ~capture & domain
    assert inside.any() and (reasons[inside] == protocol.CHAIN_REASON_FLAT).all()
    assert not accepted[flat].any()


# Reference pixels set to NaN: outside every plain template of the stage
# fixture's grid, inside the boxes of templates warped by 25 degrees at 33 and
# 29 px around (60, 60) and (100, 60), and 2 px outside them at 25 px.
NAN_PIXELS = ((60, 80), (140, 120))   # (row, column)


def _stage_sequence_inputs(centers, seed):
    """Start gradients of every kind for the stage fixture's points (25 degrees at (60, 60))."""
    rng = np.random.default_rng(seed)
    n = len(centers)
    turn = tuple(float(v) for v in (motion(rotation_deg=6.0)[0] - np.eye(2)).ravel())
    big = tuple(float(v) for v in (motion(rotation_deg=25.0)[0] - np.eye(2)).ravel())
    choices = [big, big, turn, (0.0, 0.0, 0.0, 0.0), (-0.5, 0.0, 0.0, -1.5)]
    gradients = np.array([choices[int(k)] for k in rng.integers(0, len(choices), n)])
    for point in ((60.0, 60.0), (100.0, 60.0)):
        gradients[int(np.flatnonzero((centers == point).all(axis=1))[0])] = big
    return warp_inverses(gradients)


def test_stage_templates_cut_later_stages_and_equal_templates_made_at_each_size():
    """An image's stages from 33 down: every installed template is, bit for bit, the
    NumPy reference made at that size (progressive_warp.keys_warp_templates).

    The first warped stage of a point makes its template with the kernel
    (here its NumPy twin); a later stage cuts its centre unless the point was
    outside the image or its box held a NaN, and is made again then: a box
    with a NaN gives a template of NaN, the smaller box 2 px from the NaN a
    finite template (its taps never reach the NaN). The flat flags are the
    reference's, and the crop sources are forgotten at the end of a chain.
    """
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    reference[90:111, 90:111] = 255.0
    for row, column in NAN_PIXELS:
        reference[row, column] = np.nan
    lines = np.array([17.0, 19.0, 22.0, 27.0, 60.0, 100.0, 140.0, 172.0, 177.0, 182.0])
    centers = np.array([(x, y) for y in lines for x in lines])
    params = _combined_params("icgn", subset=13, search=STAGE_CAPTURE, radii=STAGE_RADII)
    progressive = {"subset_sequence": list(STAGE_SEQUENCE), "refine_search_radii": list(STAGE_RADII)}
    session = _combined_session(reference, centers, params, _state_for(reference, centers, 13),
                                progressive)
    assert session._warp.has_nonfinite
    inverses, warp = _stage_sequence_inputs(centers, 20261113)
    prepared = pw.prepare_keys_reference(reference)
    pending = np.ones(len(centers), dtype=bool)
    nan_point = int(np.flatnonzero((centers == (60.0, 60.0)).all(axis=1))[0])
    totals = dict(cropped=0, made=0, nonfinite=0, outside=0)
    for size in STAGE_SEQUENCE:
        stage = {}
        flat = session._stage_templates(size, pending, inverses, warp, stage)
        ids, raw = session._frame_templates[size]
        mask = warp & session._stage_fits[size] & session._stage_texture[size]
        direct = pw.keys_warp_templates(prepared, session.grid, size, inverses, mask)
        expected = np.flatnonzero(direct.applied & ~direct.flat)
        assert np.array_equal(ids, expected), size
        assert raw.dtype == np.float32 and raw.shape == (expected.size, size, size)
        assert raw.tobytes() == direct.templates[expected].tobytes(), size
        assert np.array_equal(flat, direct.applied & direct.flat), size
        assert stage["warp_outside_count"] == direct.outside_count
        assert stage["warp_nonfinite_count"] == int(np.count_nonzero(direct.nonfinite))
        assert stage["warp_kernel_count"] + stage["warp_cropped_count"] == direct.applied_count
        assert stage["warped_count"] == expected.size
        assert stage["warped_flat_count"] == int(np.count_nonzero(direct.flat))
        if size == STAGE_SEQUENCE[0]:
            assert stage["warp_cropped_count"] == 0
        if size in (33, 29):
            assert direct.nonfinite[nan_point] and np.isnan(raw[ids == nan_point]).all()
        if size == 25:
            # Made again (not cut): its 29 px template was NaN.
            assert direct.croppable[nan_point] and not direct.nonfinite[nan_point]
            assert session._crop_size[nan_point] == 25
        session._restore_stage_templates(size)
        totals["cropped"] += stage["warp_cropped_count"]
        totals["made"] += stage["warp_kernel_count"]
        totals["nonfinite"] += stage["warp_nonfinite_count"]
        totals["outside"] += stage["warp_outside_count"]
    assert all(value > 0 for value in totals.values()), totals
    session._release_template_cache()
    assert not session._crop_sources and (session._crop_source == -1).all()
    session.close()


def test_flat_warped_templates_are_judged_on_the_device_and_not_installed(monkeypatch):
    """A warped template whose float64 standard deviation is at most 1e-12 is flat:
    its stage fails there and the matchers keep its plain template."""
    session, _reference, _current, centers = _stage_fixture()
    size = 21
    ids = _interior(session, size, 8)[:6]
    inverses, warp = warp_inverses(np.tile((.02, .05, -.05, .01), (len(centers), 1)))
    real = session._warp.templates

    def some_constant(points, subset_size, inverse, nonfinite):
        made, kernel_ms = real(points, subset_size, inverse, nonfinite)
        made[0::2] = np.float32(37.25)   # exactly constant: flat
        return made, kernel_ms

    monkeypatch.setattr(session._warp, "templates", some_constant)
    pending = np.zeros(len(centers), dtype=bool)
    pending[ids] = True
    stage = {}
    flat = session._stage_templates(size, pending, inverses, warp, stage)
    installed, raw = session._frame_templates[size]
    assert np.array_equal(np.flatnonzero(flat), ids[0::2])
    assert np.array_equal(installed, ids[1::2])
    assert stage["warped_flat_count"] == 3 and stage["warped_count"] == 3
    rows = session._stage_positions[size]
    plain = session._stage_plain[size]
    for key in session._stage_keys[size]:
        matcher = session.stage_matchers[key]
        for name in STAGE_KEYS:
            assert _bits(getattr(matcher, name)[rows[ids[0::2]]]) == _bits(plain[name][rows[ids[0::2]]])
    session._restore_stage_templates(size)
    session.close()


# --- The combined session: templates never outlive their image ----------------

def _warped_batch(session, size, ids, gradient):
    """Warped templates of ``ids`` as the session's kernel makes them: arrays on its device."""
    inverses, warp = warp_inverses(np.tile(gradient, (len(ids), 1)))
    assert warp.all()
    inside, _boxes = pw.warp_footprints(session.grid[ids], size, inverses, session.image_shape)
    assert inside.all()
    templates, _kernel_ms = session._warp.templates(session.grid[ids], size, inverses,
                                                    np.zeros(len(ids), dtype=bool))
    assert isinstance(templates, session._xp.ndarray) and templates.dtype == np.float32
    return templates


def _interior(session, size, radius):
    """Points whose plain template has texture and whose search fits around the grid point."""
    half = size // 2
    cx, cy = session.grid[:, 0], session.grid[:, 1]
    height, width = session.reference.shape
    window = ((cx - half - radius >= 0) & (cy - half - radius >= 0)
              & (cx + half + radius + 1 <= width) & (cy + half + radius + 1 <= height))
    return np.flatnonzero(session._stage_fits[size] & session._stage_texture[size] & window)


def test_each_image_installs_warped_templates_into_a_fresh_copy_of_the_plain_set():
    session, _reference, _current, _centers = _stage_fixture()
    size = 21
    plain = {name: session._stage_plain[size][name].copy() for name in STAGE_KEYS}
    inside = _interior(session, size, 8)
    first, second = inside[:12], inside[8:20]
    keys = session._stage_keys[size]
    session._install_stage_templates(size, first, _warped_batch(session, size, first,
                                                                (.02, .05, -.05, .01)))
    session._restore_stage_templates(size)
    raw = _warped_batch(session, size, second, (-.03, .02, .04, .02))
    session._install_stage_templates(size, second, raw)
    statistics = pcb.template_statistics(np, raw)
    rows = session._stage_positions[size]
    only_first = rows[np.setdiff1d(first, second)]
    for key in keys:
        matcher = session.stage_matchers[key]
        for name in STAGE_KEYS:
            values = getattr(matcher, name)
            assert values is getattr(session.stage_matchers[keys[0]], name)
            # The points of the first image only are plain again.
            assert _bits(values[only_first]) == _bits(plain[name][only_first])
            assert _bits(values[rows[second]]) == _bits(statistics[name])
            others = np.setdiff1d(np.arange(len(plain[name])), rows[second])
            assert _bits(values[others]) == _bits(plain[name][others])
    session._restore_stage_templates(size)
    for key in keys:
        for name in STAGE_KEYS:
            assert getattr(session.stage_matchers[key], name) is session._stage_plain[size][name]
    for name in STAGE_KEYS:
        assert _bits(session._stage_plain[size][name]) == _bits(plain[name])
    assert session._frame_templates == {}


def test_a_warped_template_left_in_the_plain_set_is_caught(monkeypatch):
    """The emulated matcher fails a stage that would match a stale warped template."""
    session, _reference, current, centers = _stage_fixture()
    size, radius = 21, 8

    def in_place(self, size, ids, raw):
        plain = self._stage_plain[size]
        if len(ids):
            statistics = pcb.template_statistics(np, raw)
            for name in STAGE_KEYS:
                plain[name][self._stage_positions[size][ids]] = statistics[name]
        for key in self._stage_keys[size]:
            for name in STAGE_KEYS:
                setattr(self.stage_matchers[key], name, plain[name])
        self._frame_templates[size] = (np.array(ids, dtype=np.int64), raw)

    first = _interior(session, size, radius)[:6]
    assert len(first) == 6
    n = len(centers)
    mask = np.zeros(n, dtype=bool)
    mask[first] = True
    zero = np.zeros((n, 2))
    origin = np.zeros((n, 2), dtype=np.int64)
    no_flat = np.zeros(n, dtype=bool)
    raw = _warped_batch(session, size, first, (.02, .05, -.05, .01))
    matcher = session.stage_matchers[size, radius]
    # The session's own install: the next image matches the plain templates.
    session._install_stage_templates(size, first, raw)
    session._restore_stage_templates(size)
    session._install_stage_templates(size, first[:0], None)
    session._seeded_stage(current, size, radius, zero, mask, origin, no_flat, "parabola")
    assert set(matcher.calls[-1][2]) == set(first)
    session._restore_stage_templates(size)
    # Writing into the plain set leaves the warped statistics for the next image.
    monkeypatch.setattr(_EmulatedCombinedSession, "_install_stage_templates", in_place)
    session._install_stage_templates(size, first, raw)
    session._restore_stage_templates(size)
    session._install_stage_templates(size, first[:0], None)
    with pytest.raises(AssertionError):
        session._seeded_stage(current, size, radius, zero, mask, origin, no_flat, "parabola")


# --- The combined session: set-up, records and refusals ------------------------

def test_initialization_needs_the_progressive_configuration_before_any_device_work():
    with pytest.raises(ValueError, match="progressive configuration is required"):
        pcb.ProgressiveCarryoverSession(np.zeros((40, 40), np.float32), np.zeros((1, 2)),
                                        progressive=None, subset_size=5, search_range=2)
    with pytest.raises(ValueError, match="descend"):
        pcb.ProgressiveCarryoverSession(np.zeros((40, 40), np.float32), np.zeros((1, 2)),
                                        progressive={"subset_sequence": [5, 9],
                                                     "refine_search_radii": [1]},
                                        subset_size=5, search_range=2)


@pytest.mark.parametrize("change, error, message", [
    ("gmc", ValueError, "global motion"),
    ("fixed", ValueError, "carry-over mode"),
    ("reference", ValueError, "does not give the submitted templates"),
    ("valid", ValueError, "template_valid"),
    ("centres", UnsupportedWorkloadError, "integer pixels"),
])
def test_initialization_refuses_a_session_it_cannot_reproduce(change, error, message):
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    centers = np.array([(x, y) for y in (60.0, 80.0, 100.0) for x in (60.0, 80.0, 100.0)])
    params = _combined_params(subset=13, search=10)
    state = _state_for(reference, centers, 13)
    metadata = _metadata(params)
    progressive = {"subset_sequence": list(STAGE_SEQUENCE), "refine_search_radii": [4, 8, 10]}
    if change == "gmc":
        metadata["global_motion_comp"] = True
    elif change == "fixed":
        metadata["mode"] = "fixed"
    elif change == "reference":
        reference = reference.copy()
        reference[80, 80] += 1.0
    elif change == "valid":
        state["template_valid"][4] = 0
    else:
        centers = centers + 0.25
        state["reference_centers"] = centers.copy()
        state["search_centers"] = centers.copy()
    with pytest.raises(error, match=message):
        _combined_session(reference, centers, params, state, progressive, metadata=metadata)


def test_too_little_free_device_memory_refuses_the_session_as_out_of_memory(monkeypatch):
    monkeypatch.setattr(_EmulatedCombinedSession, "free_bytes", 1000)
    with pytest.raises(UnsupportedWorkloadError) as caught:
        _stage_fixture()
    assert failure_code(caught.value) == "out_of_memory"
    assert caught.value.detail["free_bytes"] == 1000
    monkeypatch.setattr(_EmulatedCombinedSession, "free_bytes", 10 ** 12)
    session = _stage_fixture()[0]
    assert 0 < session.memory_estimate() < 10 ** 12


def test_the_stage_matchers_of_a_size_share_one_plain_set_and_close_after_it():
    session = _stage_fixture()[0]
    every_key = [(33, STAGE_CAPTURE)] + [(s, r) for s in STAGE_SEQUENCE[1:] for r in STAGE_RADII]
    for size in STAGE_SEQUENCE:
        keys = session._stage_keys[size]
        assert keys == (((size, STAGE_CAPTURE),) if size == STAGE_SEQUENCE[0]
                        else tuple((size, r) for r in STAGE_RADII))
        for key in keys:
            for name in STAGE_KEYS:
                assert getattr(session.stage_matchers[key], name) is session._stage_plain[size][name]
    refiner = session.size_refiners[21] = _Refiner(
        session.reference, session.grid[:, 0], session.grid[:, 1], 21, session.settings, 1)
    warp = session._warp
    assert isinstance(warp, pw.HostTemplateWarp) and not warp.closed
    session.close()
    assert session.closed and session._warp is None and warp.closed
    assert refiner.closed and not session.size_refiners and not session.stage_matchers
    order = session.closed_matchers
    assert sorted(order) == sorted(every_key)
    for size in STAGE_SEQUENCE[1:]:
        # The matcher that made the shared arrays closes last.
        assert order.index((size, STAGE_RADII[0])) > order.index((size, STAGE_RADII[-1]))


def test_carryover_rows_of_the_session_solve_whole_images_only():
    session = _stage_fixture()[0]
    with pytest.raises(ValueError, match="whole images"):
        session._carryover_rows(None, None, None, None, np.ones(session.n, dtype=bool),
                                frame_points=session.n)


def test_execution_record_states_the_route_and_the_image(monkeypatch, cpu_patch_pairs):
    params, reference, roi, frames = _rotation_scene()
    stats, session = _run_combined(monkeypatch, params, reference, roi, frames[:2])
    record = session.execution_record()
    progressive = record["progressive"]
    n = stats["points"] // 2
    assert progressive["numerical_device"] == "cuda"
    assert progressive["row_status_semantics"] == "progressive-carryover-v1"
    assert progressive["template_source"] == "cuda-keys-f64"
    assert progressive["config"] == {"subset_sequence": [33, 29, 25, 21, 17, 13],
                                     "refine_search_radii": [4, 8, 10]}
    assert progressive["chain_point_count"] == n
    stages = progressive["stages"]
    assert [stage["subset_size"] for stage in stages] == [33, 29, 25, 21, 17, 13]
    assert stages[0]["attempts"] == [{"radius": 10, "point_count": n}]
    assert all(stage["warped_count"] > 0 for stage in stages)
    # The second image warps: the first stage makes the templates, the later
    # stages cut theirs from them.
    assert stages[0]["warp_kernel_count"] > 0 and stages[0]["warp_cropped_count"] == 0
    assert all(stage["warp_cropped_count"] > 0 for stage in stages[1:])
    for stage in stages:
        assert stage["warped_count"] + stage["warped_flat_count"] == (
            stage["warp_kernel_count"] + stage["warp_cropped_count"])
        for name in ("warp_cpu_ms", "warp_kernel_ms", "warp_install_ms"):
            assert type(stage[name]) is float and stage[name] >= 0.0, name
    for name in ("warp_cpu_ms", "warp_kernel_ms", "warp_install_ms"):
        assert progressive[name] == pytest.approx(sum(stage[name] for stage in stages)), name
    assert "warp_ms" not in progressive
    assert progressive["icgn_session_creation_order"][0] == 13
    assert progressive["intermediate_subset_sizes"] == sorted(
        progressive["icgn_session_creation_order"][1:])
    assert type(progressive["larger_session_launches_after_smaller_creation"]) is int
    assert record["stateful"]["mode"] == "carryover"
    json.dumps(record, allow_nan=False)


def test_execution_record_before_the_first_image_names_the_route():
    session = _stage_fixture()[0]
    progressive = session.execution_record()["progressive"]
    assert progressive == {
        "config": {"subset_sequence": list(STAGE_SEQUENCE), "refine_search_radii": list(STAGE_RADII)},
        "numerical_device": "cuda", "row_status_semantics": "progressive-carryover-v1",
        "template_source": "cuda-keys-f64", "icgn_session_creation_order": [13],
        "intermediate_subset_sizes": [], "larger_session_launches_after_smaller_creation": 0}
    session.close()
    peak = _stage_fixture("parabola")[0]
    assert peak._warp is None
    assert peak.execution_record()["progressive"]["icgn_session_creation_order"] == []
    peak.close()


class _CountingRefiner:
    """A stand-in IC-GN session of one size: it records its launches."""

    def __init__(self, size, launches):
        self.size, self.launches, self.precomp = size, launches, None
        self.last_kernel_ms = 0.0

    def prepare_frame(self, image):
        return None

    def refine_batch(self, prepared, shape, settings, precomp, rows, *args, **kwargs):
        self.launches.append(self.size)
        return None

    def close(self):
        pass


def test_the_session_records_the_order_of_its_icgn_sessions(monkeypatch):
    """The names and meaning of the GPU check of 1.24.1 (icgn_session_order_exercised).

    The target size's session (13) exists first; a size's session is made
    when first used, and a launch of a size larger than the session made last
    counts (it failed up to 1.24.0, when the session made last set the shared
    kernel's dynamic shared-memory limit).
    """
    session = _stage_fixture()[0]
    launches = []
    monkeypatch.setattr(session, "_new_size_refiner", lambda size: _CountingRefiner(size, launches))
    monkeypatch.setattr(stateful_backend.StatefulZNCCSession, "_refine",
                        lambda self, prepared, ids, *args: launches.append(self.ss))
    ids = np.arange(3)
    zeros = np.zeros(3)
    timing = {"stage_kernel_ms": 0.0, "size_icgn_prepare_ms": 0.0}
    order = (33, 21, 25, 33, 21, 13, 29, 33, 25)
    for size in order:
        if size == session.ss:
            session._refine(None, ids, zeros, zeros, np.zeros((3, 6)))
        else:
            session._refine_size(size, None, ids, zeros, zeros, np.zeros((3, 6)), timing)
    session._refine(None, ids[:0], zeros[:0], zeros[:0], np.zeros((0, 6)))  # no launch, not noted
    assert launches == list(order) + [13]
    progressive = session.execution_record()["progressive"]
    expected = {"icgn_session_creation_order": [13, 33, 21, 25, 29],
                "intermediate_subset_sizes": [21, 25, 29, 33],
                # 33 after 25 was made; 33 after 29 was made (25 is smaller than 29).
                "larger_session_launches_after_smaller_creation": 2}
    assert {key: progressive[key] for key in expected} == expected
    assert expected == _replayed_session_order(13, [[33, 21], [25], [33, 21, 13], [29], [33, 25]])
    assert _session_order_evidence(progressive, 13)
    session.close()


def test_install_takes_only_float32_stage_templates_on_the_device():
    session = _stage_fixture()[0]
    size = 21
    ids = _interior(session, size, 8)[:3]
    good = _warped_batch(session, size, ids, (.02, .05, -.05, .01))
    for wrong in (good.tolist(), good.astype(np.float64), good[:2], good[:, :-1, :-1]):
        with pytest.raises(ValueError, match="on the session's device"):
            session._install_stage_templates(size, ids, wrong)
    session._install_stage_templates(size, ids, good)
    session._restore_stage_templates(size)
    session.close()


# --- The worker: the combined session and its chain record (worker.py) ---------

def _wire_metadata(**changes):
    values = dict(schema_version=1, session_id="wire", signature="a" * 64, frame_index=0,
                  state_epoch=0, mode="carryover", global_motion_comp=False, icgn_fallback="nan")
    values.update(changes)
    return values


def _wire_state(n, ss, warp_width=6):
    arrays = {key: np.zeros(shape, dtype=dtype)
              for key, (dtype, shape) in protocol.array_specs(n, ss, warp_width).items()}
    arrays["point_ids"][:] = np.arange(n)
    arrays["active"][:] = 1
    return arrays


WIRE_PROGRESSIVE = {"subset_sequence": [9, 5], "refine_search_radii": [2, 4]}


class _FakeCombinedSession:
    """Records how the worker builds the combined session; returns a fixed chain record."""

    created = []

    def __init__(self, reference, centers, *, progressive, **kwargs):
        self.progressive, self.kwargs = progressive, kwargs
        self.last_chain = None
        self.chain_dtype = np.int32
        self.closed = False
        type(self).created.append(self)

    def execution_record(self):
        return {"fake": True}

    def match(self, image, metadata, arrays):
        n = len(arrays["point_ids"])
        rows = np.zeros((n, 14), dtype=np.float64)
        rows[:, 0] = np.arange(n)
        rows[:, 2] = image[0, 0]
        # Each image gives its own record (its first pixel shifts the values).
        self.last_chain = (np.arange(n * 6).reshape(n, 6)
                           + int(image[0, 0])).astype(self.chain_dtype)
        return rows, {"ack": "match"}

    def update(self, metadata, arrays):
        return {"ack": "update"}

    def close(self):
        self.closed = True


@pytest.fixture
def wire_buffers():
    """Shared memory blocks holding given arrays, closed and unlinked afterwards."""
    created = []

    def make(values):
        views, descriptors = {}, {}
        for key, value in values.items():
            shm = shared_memory.SharedMemory(create=True, size=value.nbytes)
            created.append(shm)
            views[key] = np.ndarray(value.shape, dtype=value.dtype, buffer=shm.buf)
            views[key][...] = value
            descriptors[key] = dict(name=shm.name, shape=list(value.shape), dtype=value.dtype.str,
                                    nbytes=value.nbytes)
        return views, descriptors

    yield make
    for shm in created:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


def _worker_state():
    state = worker_module._WorkerState()
    state.handshake_complete = True
    state.capability = CapabilityReport(available=False, reason_code="test", detail="test",
                                        python="", platform="")
    return state


def _wire_values(n=2, ss=5):
    values = _wire_state(n, ss)
    values.update(reference=np.zeros((32, 32), np.float32), centers=np.full((n, 2), 12.0),
                  current=np.zeros((32, 32), np.float32), output=np.zeros((n, 14)),
                  chain=np.zeros((n, 6), np.int32))
    return values


def _wire_init(descriptors, **changes):
    request = dict(image_shape=[32, 32], image_dtype="float32", subset_count=2, subset_size=5,
                   search_range=4, fused_threads=512, subpixel_method="parabola",
                   stateful=_wire_metadata(), progressive=copy.deepcopy(WIRE_PROGRESSIVE),
                   shared_memory=descriptors)
    request.update(changes)
    return request


def test_worker_builds_the_combined_session_and_writes_its_chain_record(monkeypatch, wire_buffers):
    _FakeCombinedSession.created = []
    monkeypatch.setattr(pcb, "ProgressiveCarryoverSession", _FakeCombinedSession)
    views, descriptors = wire_buffers(_wire_values())
    state = _worker_state()
    try:
        response = state.initialize(_wire_init(descriptors))
        protocol.verify_ack(response["stateful_ack"], _wire_metadata(), _wire_state(2, 5))
        session = _FakeCombinedSession.created[-1]
        assert session.progressive == WIRE_PROGRESSIVE
        assert session.kwargs["subset_size"] == 5 and session.kwargs["search_range"] == 4
        assert session.kwargs["metadata"]["mode"] == "carryover"
        assert state.chain is not None
        views["current"][0, 0] = 7
        views["chain"][...] = protocol.CHAIN_UNSET
        state.match_stateful({"stateful": {}})
        assert (views["output"][:, 2] == 7).all()
        np.testing.assert_array_equal(views["chain"], session.last_chain)
        # Each match writes the session's new record.
        views["current"][0, 0] = 8
        session.last_chain = None
        state.match_stateful({"stateful": {}})
        np.testing.assert_array_equal(views["chain"], session.last_chain)
        state.update_stateful({"stateful": {}})
        state.reset()
        assert session.closed and state.chain is None and not state.stateful_shms
    finally:
        state.close()


def test_worker_without_progressive_needs_no_chain_buffer(monkeypatch, wire_buffers):
    built = []

    class Plain(_FakeCombinedSession):
        def __init__(self, reference, centers, **kwargs):
            built.append(kwargs)
            self.closed = False

    monkeypatch.setattr(stateful_backend, "StatefulZNCCSession", Plain)
    values = _wire_values()
    del values["chain"]
    _views, descriptors = wire_buffers(values)
    state = _worker_state()
    try:
        state.initialize(_wire_init(descriptors, progressive=None))
        assert built and "progressive" not in built[-1] and state.chain is None
    finally:
        state.close()


@pytest.mark.parametrize("changes, message", [
    (dict(stateful=_wire_metadata(mode="adaptive")), "carry-over mode"),
    (dict(stateful=_wire_metadata(mode="fixed")), "carry-over mode"),
    (dict(stateful=_wire_metadata(global_motion_comp=True)), "global motion"),
    (dict(progressive={"subset_sequence": [9, 5], "refine_search_radii": [2, 6]}), "radii"),
    (dict(progressive={"subset_sequence": [9, 7], "refine_search_radii": [2, 4]}), "target"),
    (dict(numerical_mode="opencv_compatible"), "fast mode"),
    ("no chain", "chain descriptor"),
])
def test_worker_refuses_a_combined_init_outside_the_route(monkeypatch, wire_buffers, changes,
                                                          message):
    _FakeCombinedSession.created = []
    monkeypatch.setattr(pcb, "ProgressiveCarryoverSession", _FakeCombinedSession)
    values = _wire_values()
    if changes == "no chain":
        del values["chain"]
        changes = {}
    _views, descriptors = wire_buffers(values)
    state = _worker_state()
    try:
        with pytest.raises(worker_module._ProtocolViolation, match=message):
            state.initialize(_wire_init(descriptors, **changes))
        assert not _FakeCombinedSession.created and state.session is None
    finally:
        state.close()


def test_worker_fails_a_match_whose_chain_record_has_another_layout(monkeypatch, wire_buffers):
    _FakeCombinedSession.created = []
    monkeypatch.setattr(pcb, "ProgressiveCarryoverSession", _FakeCombinedSession)
    views, descriptors = wire_buffers(_wire_values())
    state = _worker_state()
    try:
        state.initialize(_wire_init(descriptors))
        session = _FakeCombinedSession.created[-1]
        session.chain_dtype = np.int64
        views["output"][...] = -5.0
        with pytest.raises(ZNCCExecutionError, match="chain record"):
            state.match_stateful({"stateful": {}})
        # Nothing of the failed match reached the shared output.
        assert (views["output"] == -5.0).all()
    finally:
        state.close()


# --- The client: the chain buffer and its check (worker_client.py) ------------

def _client_stub(n=3, *, icgn=False, progressive=True):
    """A worker client after a carry-over init of ``n`` points (no worker process)."""
    client = object.__new__(ShinariGPUWorkerClient)
    client._closed = client._poisoned = False
    client._stateful_metadata = _wire_metadata()
    client._subset_count = n
    client._stateful_subset_size = 5
    state = _wire_state(n, 5)
    client._state_views = {key: np.array(value, copy=True) for key, value in state.items()}
    client._current_view = np.zeros((32, 32), np.float32)
    client._output_view = np.zeros((n, 14), np.float64)
    if progressive:
        client._chain_view = np.zeros((n, 6), np.int32)
        client._progressive_config = copy.deepcopy(WIRE_PROGRESSIVE)
    client._subpixel_method = "icgn" if icgn else "parabola"
    client._reference_shape = (32, 32)
    client._reference_dtype = np.dtype(np.float32)
    client._call_lock = threading.Lock()
    client._execution_record = {}
    client._abort_and_cleanup = lambda: None
    client._register_carry_static(state)
    return client, state


def _client_reply(client, state, chain):
    """A worker reply that writes ``chain`` and point IDs and acknowledges the frame."""
    seen = []

    def request(command, body):
        seen.append((command, None if client._chain_view is None else client._chain_view.copy()))
        rows = np.zeros((client._subset_count, 14))
        rows[:, 0] = np.arange(client._subset_count)
        client._output_view[...] = rows
        if client._chain_view is not None:
            client._chain_view[...] = chain
        per = {key: state[key] for key in protocol.CARRY_PER_FRAME_KEYS}
        return {"stateful_ack": protocol.carry_frame_ack(body["stateful"], per,
                                                         protocol.carry_static_digest(state)),
                "row_count": client._subset_count, "execution_record": {"worker": True}}

    client._request = request
    return seen


VALID_WIRE_CHAIN = np.array([[1, 5, 1, 0, 0, 0], [1, 9, 0, 2, 0, 0], [0, 0, 0, 0, 0, 0]],
                            dtype=np.int32)


def test_client_returns_the_chain_record_of_a_progressive_match():
    client, state = _client_stub()
    seen = _client_reply(client, state, VALID_WIRE_CHAIN)
    client._chain_view[...] = 77   # left from an earlier image
    rows, record, chain = client.match_progressive_carryover(
        np.zeros((32, 32), np.float32), state=state, frame_index=0, state_epoch=0)
    assert [command for command, _ in seen] == ["match_stateful"]
    # The buffer is unset before the worker writes the image's record.
    assert (seen[0][1] == protocol.CHAIN_UNSET).all()
    np.testing.assert_array_equal(chain, VALID_WIRE_CHAIN)
    assert chain.dtype == np.int32 and not np.shares_memory(chain, client._chain_view)
    assert record == {"worker": True} and rows.shape == (3, 14) and not client._poisoned


@pytest.mark.parametrize("change", ["unset", "size", "flags"])
def test_client_refuses_an_invalid_chain_record_and_becomes_unusable(change):
    client, state = _client_stub()
    chain = VALID_WIRE_CHAIN.copy()
    if change == "unset":
        chain[2, 4] = protocol.CHAIN_UNSET
    elif change == "size":
        chain[0, 1] = 7
    else:
        chain[0, 5] = protocol.CHAIN_ICGN_ATTEMPTED    # flags without IC-GN
    _client_reply(client, state, chain)
    with pytest.raises(GPUWorkerProtocolError, match="chain record"):
        client.match_progressive_carryover(np.zeros((32, 32), np.float32), state=state,
                                           frame_index=0, state_epoch=0)
    assert client._poisoned


def test_client_keeps_the_chain_record_out_of_the_other_match():
    client, state = _client_stub()
    client._request = lambda *args: pytest.fail("a progressive session matched without its record")
    with pytest.raises(ValueError, match="match_progressive_carryover"):
        client.match_stateful(np.zeros((32, 32), np.float32), state=state, frame_index=0,
                              state_epoch=0)
    assert not client._poisoned
    plain, plain_state = _client_stub(progressive=False)
    plain._request = lambda *args: pytest.fail("a plain session has no chain record")
    with pytest.raises(ValueError, match="no progressive chain record"):
        plain.match_progressive_carryover(np.zeros((32, 32), np.float32), state=plain_state,
                                          frame_index=0, state_epoch=0)
    assert not plain._poisoned


@pytest.mark.parametrize("metadata", [_wire_metadata(mode="adaptive"),
                                      _wire_metadata(global_motion_comp=True)])
def test_client_refuses_progressive_with_another_reference_mode_before_any_buffer(metadata):
    client = object.__new__(ShinariGPUWorkerClient)
    client._owned_shm, client._all_shm_names = {}, []
    with pytest.raises(ValueError, match="carry-over mode"):
        client._initialize_shared_session(
            np.zeros((32, 32), np.float32), np.full((2, 2), 12.0), subset_size=5, search_range=4,
            numerical_mode="fast", frame_count=1, fused_threads=512,
            progressive=copy.deepcopy(WIRE_PROGRESSIVE),
            stateful={"metadata": metadata, "arrays": _wire_state(2, 5)})
    assert not client._owned_shm and not client._all_shm_names


# --- The provider: declaration, checks and the new call (provider.py) ---------

def test_provider_declares_the_combination_and_admits_only_the_carry_over_alone():
    assert provider_module.Shinari2DZNCCProvider.supports_progressive_carryover is True
    combined = _combined_params()
    provider_module._require_supported(combined)
    for change in ("global_motion_comp", "update_reference", "adaptive_reference"):
        # DICParameters turns reference updates off for the carry-over; set
        # them afterwards, as a changed parameter object would carry them.
        params = copy.deepcopy(combined)
        setattr(params, change, True)
        with pytest.raises(ValueError, match="fixed reference without GMC"):
            provider_module._require_supported(params)
    provider = provider_module.Shinari2DZNCCProvider(frame_count=2)
    backend = OpenCVBackend(combined, zncc_provider=provider)
    backend.close()
    assert provider_module._progressive_carryover_enabled(combined)
    gmc = copy.deepcopy(combined)
    gmc.global_motion_comp = True
    assert not provider_module._progressive_carryover_enabled(gmc)
    plain = dataclasses.replace(combined, extra={"intensity_mode": "native"})
    assert not provider_module._progressive_carryover_enabled(plain)


def test_provider_record_literals_are_the_worker_constants():
    source = inspect.getsource(
        provider_module.Shinari2DZNCCProvider._require_progressive_carryover_record)
    assert f'"{pcb.ROW_STATUS_SEMANTICS}"' in source and f'"{pcb.TEMPLATE_SOURCE}"' in source


PROVIDER_PARAMS = dict(subset=17, search=10)   # the sequence SEQUENCE and radii RADII


def _provider_case():
    """Rows, chain record and execution record of a combined IC-GN image ("nan")."""
    chain, rows = _icgn_nan_case()
    found = rows[:, 1] == 1
    rows[found, 2:5] = (40.0, 41.0, 0.97)
    rows[found, 6:12] = (0.5, -0.25, 0.01, 0.0, 0.0, 0.01)
    rows[:, 12], rows[:, 13] = 0.0, 3.0
    params = _combined_params(**PROVIDER_PARAMS)
    config = {"subset_sequence": list(SEQUENCE), "refine_search_radii": list(RADII)}
    metadata = _wire_metadata()
    record = dict(selected_backend="cuda-fused", selected_engine="fused", fused_qualified=True,
                  numerical_mode="fast", input_dtype="float32", image_edge_policy="one_sided",
                  last_actual_device="cuda:0", last_algorithm="cupy-fused-shared",
                  last_cpu_verified_subsets=0, session_failed=False, last_subpixel_method="icgn",
                  icgn={"interpolation": "bspline5", "shape": "affine", "actual_device": "cuda:0"},
                  stateful={**{key: metadata[key] for key in
                               ("schema_version", "session_id", "signature", "mode")},
                            "frame_index": 0, "state_epoch": 0},
                  progressive={"config": config, "numerical_device": "cuda",
                               "row_status_semantics": "progressive-carryover-v1",
                               "template_source": "cuda-keys-f64",
                               "chain_point_count": int(np.count_nonzero(chain[:, 0])),
                               "stages": []})
    return params, rows, chain, record


class _CannedClient:
    def __init__(self, rows, chain, record):
        self.reply = (rows, chain, record)
        self.calls = []

    def match_progressive_carryover(self, current, *, state, frame_index, state_epoch):
        self.calls.append((frame_index, state_epoch))
        rows, chain, record = self.reply
        return rows.copy(), copy.deepcopy(record), chain.copy()

    def match_stateful(self, *args, **kwargs):
        raise AssertionError("the combined session was matched without its chain record")


def _provider_stub(params, client):
    provider = object.__new__(provider_module.Shinari2DZNCCProvider)
    provider._subset_count = 7
    provider._stateful_metadata = _wire_metadata()
    provider._reference_shape = (64, 64)
    provider._reference_dtype = np.dtype(np.float32)
    provider._last_execution_record = {}
    provider._require_ready = lambda: (client, params)
    return provider


STUB_STATE = {"active": np.ones(7, dtype=np.uint8)}


def test_provider_returns_read_only_rows_and_chain_record():
    params, rows, chain, record = _provider_case()
    client = _CannedClient(rows, chain, record)
    provider = _provider_stub(params, client)
    matrix, values = provider.match_progressive_carryover(
        np.zeros((64, 64), np.float32), state=STUB_STATE, frame_index=0, state_epoch=0)
    assert client.calls == [(0, 0)]
    assert _bits(matrix) == _bits(rows) and _bits(values) == _bits(chain)
    assert not matrix.flags.writeable and not values.flags.writeable
    assert provider.execution_record == record
    # The same combined session refuses the call that would drop the record.
    with pytest.raises(ValueError, match="match_progressive_carryover"):
        provider.match_stateful(np.zeros((64, 64), np.float32), state=STUB_STATE,
                                frame_index=0, state_epoch=0)
    plain = _provider_stub(dataclasses.replace(params, extra={"intensity_mode": "native"}),
                           client)
    with pytest.raises(ValueError, match="no progressive carry-over"):
        plain.match_progressive_carryover(np.zeros((64, 64), np.float32), state=STUB_STATE,
                                          frame_index=0, state_epoch=0)
    with pytest.raises(GPUSequenceDataError):
        provider.match_progressive_carryover(np.zeros((64, 63), np.float32), state=STUB_STATE,
                                             frame_index=0, state_epoch=0)


def _set(target, path, value):
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value


@pytest.mark.parametrize("part, change, message", [
    ("rows", (4, 5, 5), "carry-over row"),
    ("rows", (1, 5, 6), "IC-GN outcome"),
    ("rows", (1, 5, 7), "invalid point"),
    ("rows", (2, 5, 1), "invalid point"),
    ("chain", (6, 4, -1), "chain record is invalid"),
    ("chain", (1, 1, 31), "chain record is invalid"),
    ("record", (("progressive", "template_source"), "warped-on-gpu"), "execution record"),
    ("record", (("progressive", "row_status_semantics"), "progressive-match-v1"),
     "execution record"),
    ("record", (("progressive", "config", "refine_search_radii"), [4, 8]), "execution record"),
    ("record", (("progressive", "chain_point_count"), 5), "execution record"),
    ("record", (("progressive", "chain_point_count"), 6.0), "execution record"),
    ("record", (("progressive", "stages"), KeyError), "execution record"),
    ("record", (("progressive",), KeyError), "execution record"),
    ("record", (("last_algorithm",), ""), "fused kernel"),
])
def test_provider_refuses_inconsistent_rows_records_and_execution_records(part, change, message):
    params, rows, chain, record = _provider_case()
    if part == "rows":
        row, column, value = change
        rows[row, column] = value
    elif part == "chain":
        row, column, value = change
        chain[row, column] = value
    else:
        _set(record, *change)
    provider = _provider_stub(params, _CannedClient(rows, chain, record))
    with pytest.raises(provider_module.Shinari2DIntegrationError, match=message):
        provider.match_progressive_carryover(np.zeros((64, 64), np.float32), state=STUB_STATE,
                                             frame_index=0, state_epoch=0)
    assert provider.execution_record == {}


def test_provider_keeps_kinds_5_and_6_out_of_the_carry_over_alone():
    params, rows, _chain, record = _provider_case()
    plain = dataclasses.replace(params, extra={"intensity_mode": "native"})
    provider = _provider_stub(plain, None)
    with pytest.raises(provider_module.Shinari2DIntegrationError, match="invalid point"):
        provider._validated_stateful_matrix(rows, record, STUB_STATE, 0, 0, plain)
    rows[1, 5] = protocol.CARRY_FROM_SEARCH
    provider._validated_stateful_matrix(rows, record, STUB_STATE, 0, 0, plain)


# --- The engine on the combined provider (dic_engine.py) ------------------------

def test_engine_chain_constants_are_the_wire_constants():
    assert dic_engine._CHAIN_STOP_REASONS == protocol.CHAIN_REASON_NAMES
    assert (dic_engine._CHAIN_ICGN_ATTEMPTED, dic_engine._CHAIN_ICGN_ACCEPTED,
            dic_engine._CHAIN_RETAINED, dic_engine._CHAIN_RETRYABLE) == (
        protocol.CHAIN_ICGN_ATTEMPTED, protocol.CHAIN_ICGN_ACCEPTED, protocol.CHAIN_RETAINED,
        protocol.CHAIN_RETRYABLE)
    assert protocol.CHAIN_COLUMNS == ("chain_ran", "selected_subset", "target_reached",
                                      "stop_reason", "boundary_expansions", "flags")


class _Lease:
    def __init__(self, path):
        pass

    def acquire(self):
        pass

    def close(self):
        pass


class _InProcessClient(ShinariGPUWorkerClient):
    """The product's worker client wired to the worker's _WorkerState in this process.

    The shared buffers are real, and every request and reply goes through
    JSON as on the control pipe (no NaN). The handshake reports CUDA and the
    worker's own identity; the session is whatever
    progressive_carryover_backend.ProgressiveCarryoverSession is.
    """

    def _start_worker(self):
        self.worker_state = worker_module._WorkerState()

    def _request(self, command, body):
        state = self.worker_state
        request = json.loads(json.dumps({"command": command, **body}, allow_nan=False))
        if command == "handshake":
            state.handshake_complete = True
            state.capability = CapabilityReport(available=True, reason_code="emulated",
                                                detail="", python="", platform="")
            result = {"protocol_version": worker_module.PROTOCOL_VERSION,
                      "runtime_identity": worker_module.runtime_identity(),
                      "capability": {"available": True}}
        elif command == "init":
            result = state.initialize(request)
        elif command == "match_stateful":
            result = state.match_stateful(request)
        elif command == "update_stateful":
            result = state.update_stateful(request)
        elif command == "close":
            state.close()
            result = {"closed": True}
        else:
            raise AssertionError(f"unexpected worker command {command}")
        return json.loads(json.dumps(result, allow_nan=False))


def _worker_session(reference, centers, *, progressive, subset_size, search_range, metadata,
                    arrays, subpixel_method, icgn_settings, fused_options, **_ignored):
    """The emulated combined session built from the worker's own arguments."""
    return _build_emulated(_EmulatedCombinedSession, reference, centers, subset_size=subset_size,
                           search_range=search_range, metadata=metadata, state=dict(arrays),
                           method=subpixel_method, settings=icgn_settings,
                           progressive=progressive, fused_options=fused_options)


def _engine_frame(engine, result):
    backend = engine._backend
    return dict(result=result, age=backend._carry_age.copy(), warp=backend._carry_warp.copy(),
                score=backend._carry_score.copy(),
                counts=dict(backend.last_carryover_diagnostics),
                diagnostics=engine.last_progressive_diagnostics)


def _run_on_provider(monkeypatch, params, reference, roi, frames):
    """The CPU engine, then the engine on the product's provider, client and worker.

    The GPU route may not match a point on the CPU. The neighbour-seeded
    retry's inputs (which points are solved and which may be retried) are
    kept for both engines. The CPU warps its templates with the Keys
    substitute, as the worker's session does.
    """
    retries = {"cpu": [], "gpu": []}
    phase = ["cpu"]
    original_retry = OpenCVBackend._icgn_neighbour_retry_rounds

    def retry(self, **kwargs):
        retries[phase[0]].append((kwargs["ok"].copy(), kwargs["retryable"].copy()))
        return original_retry(self, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_icgn_neighbour_retry_rounds", retry)
    monkeypatch.setattr(pcb, "ProgressiveCarryoverSession", _worker_session)
    _keys_cpu(monkeypatch)
    cpu_engine = DICEngine(copy.deepcopy(params))
    cpu = []
    try:
        cpu_engine.set_reference_image(reference, roi)
        for image in frames:
            cpu.append(_engine_frame(cpu_engine, cpu_engine.process_frame(image)))
        cpu_record = cpu_engine.execution_record
    finally:
        cpu_engine.close()

    def forbidden(*args, **kwargs):
        raise AssertionError("the GPU route matched a point on the CPU")

    phase[0] = "gpu"
    monkeypatch.setattr(dic_engine, "_match_progressive_carryover_point", forbidden)
    monkeypatch.setattr(dic_engine, "_match_carryover_point", forbidden)
    provider = provider_module.Shinari2DZNCCProvider(
        frame_count=len(frames), device_lease_factory=_Lease,
        worker_client_factory=_InProcessClient)
    gpu_engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    gpu = []
    session = None
    try:
        gpu_engine.set_reference_image(reference, roi)
        session = provider._gpu_client.worker_state.session
        assert isinstance(session, _EmulatedCombinedSession)
        for image in frames:
            gpu.append(_engine_frame(gpu_engine, gpu_engine.process_frame(image)))
        info = dict(record=gpu_engine.execution_record, provider_record=provider.execution_record,
                    processed=session.processed_frames, retries=retries, cpu_record=cpu_record)
    finally:
        gpu_engine.close()
    assert session.closed
    return cpu, gpu, info


def _float_bits(values):
    return values.view(np.uint64 if values.dtype == np.float64 else np.uint32)


def _assert_engines_agree(cpu, gpu, exact, stats):
    """Every engine output and carry-over state; values within 1e-9 unless ``exact``."""
    assert len(cpu) == len(gpu)
    for k, (a, b) in enumerate(zip(cpu, gpu)):
        assert a["counts"] == b["counts"], (k, a["counts"], b["counts"])
        assert a["diagnostics"] == b["diagnostics"], k
        assert (list(a["diagnostics"]["fallback_reasons"])
                == list(b["diagnostics"]["fallback_reasons"])), k
        assert _bits(a["age"]) == _bits(b["age"]), k
        pairs = [(field.name, getattr(a["result"], field.name), getattr(b["result"], field.name))
                 for field in dataclasses.fields(a["result"])]
        pairs += [("carry_warp", a["warp"], b["warp"]), ("carry_score", a["score"], b["score"])]
        for name, x, y in pairs:
            where = (k, name)
            if isinstance(x, np.ndarray):
                assert isinstance(y, np.ndarray) and x.dtype == y.dtype and x.shape == y.shape, where
                if x.dtype.kind not in "fc" or exact:
                    assert x.tobytes() == y.tobytes(), where
                    continue
                np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y), err_msg=str(where))
                finite = np.isfinite(x)
                difference = float(np.max(np.abs(x[finite] - y[finite]), initial=0.0))
                stats["max_diff"] = max(stats["max_diff"], difference)
                stats["values"] += int(finite.sum())
                stats["bit_equal"] += int(np.count_nonzero(
                    _float_bits(x[finite]) == _float_bits(y[finite])))
                assert difference <= 1.0e-9, (where, difference)
            elif isinstance(x, dict):
                assert x == y and list(x) == list(y), where
            else:
                assert x == y, where


@pytest.mark.parametrize("case", sorted(COMBINED_CASES))
def test_engine_on_the_product_provider_reproduces_the_cpu_combination(monkeypatch,
                                                                       cpu_patch_pairs, case):
    """The whole GPU route without a GPU, against the CPU engine, image by image.

    The engine sends each image's starts through the product's provider and
    client to the worker, whose combined session (emulated as above) returns
    the rows and chain records through shared memory. Discrete results
    (solved points, kinds, selected sizes, diagnostics, counts, carry ages and
    the neighbour-seeded retry's inputs) are the CPU's exactly; values too
    for Parabola/Gaussian, and within 1e-9 px where the worker's NumPy IC-GN
    refined them.
    """
    scene, changes, _required = COMBINED_CASES[case]
    params, reference, roi, frames = scene(**changes)
    cpu, gpu, info = _run_on_provider(monkeypatch, params, reference, roi, frames)
    icgn = params.subpixel_method == "icgn"
    stats = dict(max_diff=0.0, values=0, bit_equal=0)
    _assert_engines_agree(cpu, gpu, not icgn, stats)
    assert info["processed"] == len(frames)
    retries = info["retries"]
    assert len(retries["cpu"]) == len(retries["gpu"]) == (len(frames) if icgn else 0)
    for (ok_a, retry_a), (ok_b, retry_b) in zip(retries["cpu"], retries["gpu"]):
        assert _bits(ok_a) == _bits(ok_b) and _bits(retry_a) == _bits(retry_b)
    assert info["record"]["carryover"] == info["cpu_record"]["carryover"]
    progressive = info["provider_record"]["progressive"]
    assert progressive["template_source"] == "cuda-keys-f64"
    assert progressive["chain_point_count"] == gpu[-1]["diagnostics"]["progressive_attempt_count"]
    if case == "flat_reject_nan":
        # The flat point's rejected refinement converged, a status the
        # review would retry; only the chain record keeps it from the retry,
        # as the CPU's degenerate target template does.
        retryable = retries["gpu"][-1][1]
        assert 0 < int(np.count_nonzero(~retryable)) < retryable.size


def test_engine_refuses_a_chain_record_that_does_not_follow_the_grid(monkeypatch,
                                                                    cpu_patch_pairs):
    monkeypatch.setattr(pcb, "ProgressiveCarryoverSession", _worker_session)
    original = provider_module.Shinari2DZNCCProvider.match_progressive_carryover

    def short(self, *args, **kwargs):
        rows, chain = original(self, *args, **kwargs)
        return rows, chain[:, :5]

    monkeypatch.setattr(provider_module.Shinari2DZNCCProvider, "match_progressive_carryover",
                        short)
    params, reference, roi, frames = _rotation_scene()
    provider = provider_module.Shinari2DZNCCProvider(
        frame_count=1, device_lease_factory=_Lease, worker_client_factory=_InProcessClient)
    engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    try:
        engine.set_reference_image(reference, roi)
        with pytest.raises(RuntimeError, match="does not follow the grid"):
            engine.process_frame(frames[0])
    finally:
        engine.close()


# --- The combined route on a real GPU (SHINARI_TEST_CUDA=1) ---------------------

GPU = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                         reason="explicit real CUDA run required")


@GPU
@pytest.mark.parametrize("case", ["rotation", "capture", "quadratic"])
def test_actual_cuda_combined_route_follows_the_cpu_with_keys_templates(monkeypatch, case):
    """The worker's real CUDA session (kernel templates, crops, stages, IC-GN) on the product route.

    Run in the product's environment with SHINARI_GPU_RUNTIME set to a GPU
    runtime holding this tree's worker. The CPU engine warps with the same
    Keys templates in float64 (the substitute); the GPU must keep the
    same valid points and selected subset sizes, within 0.01 px, as the other
    progressive CUDA checks (tests/test_gpu_progressive.py). This is a check
    of the implementation, not of accuracy. The record names the kernel, which
    made and cut templates.
    """
    from src.gpu.provider import create_accelerated_engine, execution_record
    scene, changes, _required = COMBINED_CASES[case]
    params, reference, roi, frames = scene(**changes)
    cpu_warp = _keys_cpu(monkeypatch)
    cpu = DICEngine(copy.deepcopy(params))
    gpu = create_accelerated_engine(copy.deepcopy(params), frame_count=len(frames), timeout_s=180)
    made = cropped = 0
    try:
        cpu.set_reference_image(reference, roi)
        gpu.set_reference_image(reference, roi)
        for k, image in enumerate(frames):
            expected, actual = cpu.process_frame(image), gpu.process_frame(image)
            np.testing.assert_array_equal(np.isfinite(actual.displacements),
                                          np.isfinite(expected.displacements), err_msg=str(k))
            np.testing.assert_allclose(actual.displacements, expected.displacements, atol=0.01,
                                       equal_nan=True, err_msg=str(k))
            np.testing.assert_array_equal(actual.progressive_subset_size,
                                          expected.progressive_subset_size, err_msg=str(k))
            progressive = execution_record(gpu)["progressive"]
            assert progressive["template_source"] == "cuda-keys-f64"
            assert progressive["icgn_session_creation_order"][0] == int(params.subset_size)
            made += sum(stage.get("warp_kernel_count", 0) for stage in progressive["stages"])
            cropped += sum(stage.get("warp_cropped_count", 0) for stage in progressive["stages"])
    finally:
        cpu.close()
        gpu.close()
    assert made > 0 and cpu_warp.templates_returned > 0
    if case != "capture":
        assert cropped > 0
