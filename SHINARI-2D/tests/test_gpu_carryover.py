"""Carry-over on the stateful GPU route, emulated without a GPU.

The worker session's carry-over order runs with OpenCV in place of the CUDA
search and the worker's NumPy IC-GN in place of the CUDA kernel. These tests
check the wire state, the order of the carry-over decisions and the engine's
review against the CPU path. The CUDA arithmetic itself is checked by the GPU
qualification (cases X21-X28 and the carry-over E-fallback variants).
"""
from __future__ import annotations

import copy
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import dic_engine, gpu_execution as ge
from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
from src.gpu_worker.shinari_gpu_zncc import patch_correlation
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.stateful_backend import StatefulZNCCSession

SIZE = 160


def _texture(seed=20261107):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, 50)
    radius = rng.uniform(.03, .16, 50)
    frequency = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return frequency, rng.uniform(0, 2 * np.pi, 50), rng.uniform(.4, 1., 50)


def _image(texture, rotation_deg=0.0, shift=(0.0, 0.0), stretch=1.0):
    frequency, phase, amplitude = texture
    t = np.radians(rotation_deg)
    a = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * stretch
    inverse = np.linalg.inv(a)
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    c = (SIZE - 1) / 2.0
    px, py = xx - c - shift[0], yy - c - shift[1]
    x = inverse[0, 0] * px + inverse[0, 1] * py + c
    y = inverse[1, 0] * px + inverse[1, 1] * py + c
    value = np.full(xx.shape, 100.0)
    for f, ph, amp in zip(frequency, phase, amplitude):
        value += 12 * amp * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + ph)
    return value.astype(np.float32)


class _SeededMatcher:
    """OpenCV in place of the CUDA ``match_seeded`` (nominal response cells)."""

    def __init__(self, templates, geometry, track_outside_max):
        self.templates = np.asarray(templates, dtype=np.float32)
        self.geometry = geometry
        self.track = track_outside_max
        self.cx = np.full(len(templates), geometry.half, dtype=np.int64)
        self.cy = self.cx.copy()
        self.searched = []

    def match_seeded(self, image, seeds, active, *, full_domain=True):
        assert full_domain is False
        g = self.geometry
        half, sr, ss, m = g.half, g.search_range, g.subset_size, g.response_size
        n = len(self.templates)
        h, w = image.shape
        peak_x = np.full(n, -1, dtype=np.int32)
        peak_y = np.full(n, -1, dtype=np.int32)
        score = np.full(n, np.nan, dtype=np.float32)
        cross = np.full((n, 5), np.nan, dtype=np.float32)
        bounds = np.zeros((n, 4), dtype=np.int32)
        valid = np.zeros(n, dtype=bool)
        outside = np.full(n, np.nan, dtype=np.float32)
        self.searched.append(np.flatnonzero(active))
        for i in np.flatnonzero(active):
            sx, sy = int(self.cx[i] + seeds[i, 0]), int(self.cy[i] + seeds[i, 1])
            x0, y0 = sx - half - sr, sy - half - sr
            b = (int(np.clip(-x0, 0, m)), int(np.clip(w - ss + 1 - x0, 0, m)),
                 int(np.clip(-y0, 0, m)), int(np.clip(h - ss + 1 - y0, 0, m)))
            if b[1] <= b[0] or b[3] <= b[2]:
                continue
            patch = image[max(0, y0):min(h, y0 + g.patch_size), max(0, x0):min(w, x0 + g.patch_size)]
            response = cv2.matchTemplate(patch, self.templates[i], cv2.TM_CCOEFF_NORMED)
            _, value, _, (lx, ly) = cv2.minMaxLoc(response)
            rh, rw = response.shape
            cross[i] = (response[ly, lx], response[ly, max(0, lx - 1)], response[ly, min(rw - 1, lx + 1)],
                        response[max(0, ly - 1), lx], response[min(rh - 1, ly + 1), lx])
            masked = response.copy()
            masked[max(0, ly - 3):ly + 4, max(0, lx - 3):lx + 4] = -np.inf
            finite = np.isfinite(masked)
            outside[i] = masked[finite].max() if finite.any() else -np.inf
            peak_x[i], peak_y[i], score[i] = lx + b[0], ly + b[2], value
            bounds[i], valid[i] = b, True
        return CompactZNCCResult(peak_x, peak_y, score, cross, valid, "cuda:0", 1, 0.5,
                                 response_bounds=bounds, outside_max=outside if self.track else None,
                                 algorithm="cupy-fused-shared")


class _NumpyRefiner:
    """The worker's NumPy IC-GN in place of the CUDA kernel; slot 2i is point i.

    The invariants use the CPU's LAPACK inverse. With the kernel's
    Gauss-Jordan inverse, a template whose texture is left in one interior row
    is singular (exactly dependent gradients), while LAPACK rounds it to an
    invertible matrix and the CPU accepts it. That difference belongs to every
    fixed-reference GPU route, not to the carry-over order tested here.
    """

    def __init__(self, reference, centers, subset_size, settings):
        cx, cy = np.rint(centers[:, 0]).astype(np.int64), np.rint(centers[:, 1]).astype(np.int64)
        self.points = ir.prepare_reference(reference, cx, cy, subset_size, inverse="lapack")
        self.precomp = self.points
        self.settings = settings
        self.last_kernel_ms = 0.0
        self.frames = 0

    def prepare_frame(self, image):
        self.last_kernel_ms = 0.0
        self.frames += 1
        return ir.prepare_current(image, self.settings.interpolation)

    def refine_batch(self, prepared, shape, settings, precomp, rows, ox, oy, initial, valid, *, backend):
        assert backend == "cuda" and precomp is self.precomp
        rows = np.asarray(rows)
        assert np.all(rows % 2 == 0)
        self.last_kernel_ms += 0.1
        return ir.refine_batch(prepared, shape, settings, self.points, rows // 2, ox, oy, initial, valid)


class _Store:
    def __init__(self, status):
        self.host_status = np.full(2 * len(status), ir.STATUS_REFERENCE_SINGULAR, dtype=np.uint8)
        self.host_status[0::2] = status

    def icgn_fields(self):
        return {"host_status": self.host_status.copy(),
                "host_usable": self.host_status == ir.STATUS_RUNNING}

    def fence(self):
        pass

    def stage(self, rows, templates, rings, edges):
        raise AssertionError("a carry-over session never replaces its templates")


class _EmulatedSession(StatefulZNCCSession):
    def _bind(self, active):
        pass


def _settings(params):
    return ir.ICGNSettings(
        interpolation=params.icgn_interp, max_iter=int(params.icgn_max_iter),
        conv_tol=float(params.icgn_conv_tol), reject_zncc=float(params.icgn_reject_zncc),
        seed_retry=False, seed_retry_max_dev=float(params.icgn_seed_retry_max_dev))


def _session(reference, centers, params, state, metadata):
    s = _EmulatedSession.__new__(_EmulatedSession)
    s.metadata = protocol.validate_metadata(metadata, "init")
    s.mode = s.metadata["mode"]
    s.n, s.ss = len(centers), int(params.subset_size)
    s.state = protocol.freeze_arrays(protocol.validate_state_arrays(state, s.n, s.ss))
    s.method = params.subpixel_method
    s.settings = _settings(params) if s.method == "icgn" else None
    s.geometry = ZNCCGeometry(s.ss, int(params.search_range))
    s.image_shape = tuple(reference.shape)
    s.device_index = 0
    s.carry_candidates = s.mode == "carryover" and s.method == "icgn" and params.icgn_interp == "bspline5"
    s.epoch = s.frame_index = s.processed_frames = 0
    s.phase, s.failed, s.closed = "ready", False, False
    s._lock = threading.RLock()
    s.slots = 2 * np.arange(s.n, dtype=np.int64)
    s.last_kernel_ms, s.last_algorithm, s.last_accepted = 0.0, "", 0
    s.last_status, s.last_retry_rounds, s.last_rescued = {}, 0, 0
    s._nonfinite_operations, s.capability = [], None
    s.matcher = _SeededMatcher(s.state["templates"], s.geometry, s.carry_candidates)
    s.refiner = (_NumpyRefiner(reference, np.asarray(centers, dtype=np.float64), s.ss, s.settings)
                 if s.method == "icgn" else None)
    s.store = _Store(s.refiner.points.status if s.refiner is not None
                     else np.full(s.n, ir.STATUS_RUNNING, dtype=np.uint8))
    return s


class _EmulatedProvider:
    supports_icgn = True
    supports_stateful = True
    supports_carryover = True

    def initialize(self, reference, centers, params, *, stateful_state=None):
        assert stateful_state is not None
        self.metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64,
                             frame_index=0, state_epoch=0, mode="carryover",
                             global_motion_comp=bool(params.global_motion_comp),
                             icgn_fallback=str(params.icgn_fallback))
        self.session = _session(np.asarray(reference, dtype=np.float32), centers, params,
                                copy.deepcopy(stateful_state), self.metadata)
        self.states = []
        self.frame_searches = []
        self.candidate_counts = []

    def _header(self, frame_index, **epochs):
        return {**{key: self.metadata[key] for key in ("schema_version", "session_id", "signature")},
                "frame_index": frame_index, **epochs}

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        self.states.append(copy.deepcopy(state))
        before = len(self.session.matcher.searched)
        rows, _ack = self.session.match(current, self._header(frame_index, state_epoch=state_epoch), state)
        self.frame_searches.append(sum(len(ids) for ids in self.session.matcher.searched[before:]))
        self.candidate_counts.append((self.session.last_candidate_triggered,
                                      self.session.last_candidate_switched))
        return rows

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        self.session.update(self._header(frame_index, from_epoch=from_epoch, to_epoch=to_epoch), state)

    @property
    def execution_record(self):
        return {}

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _cpu_patch_pairs(monkeypatch):
    def pairs(patches, templates, *, device_index=0, threads_per_block=512):
        return np.stack([cv2.matchTemplate(np.ascontiguousarray(p), np.ascontiguousarray(t),
                                           cv2.TM_CCOEFF_NORMED) for p, t in zip(patches, templates)])
    monkeypatch.setattr(patch_correlation, "correlate_patch_pairs", pairs)


def _params(**changes):
    values = dict(subset_size=21, step_size=12, search_range=6, fixed_reference_carryover=True,
                  subpixel_method="icgn", icgn_interp="bspline5", icgn_fallback="nan",
                  n_workers=1, extra={"intensity_mode": "native"})
    values.update(changes)
    return DICParameters(**values)


ROI = (30, 30, 100, 100)
# Rotation and a stretch beyond the 6 px search, then a jump within it.
MOTIONS = ([dict(rotation_deg=1.5 * k) for k in range(1, 6)]
           + [dict(rotation_deg=7.5, stretch=1.02, shift=(1.5, -1.0)),
              dict(rotation_deg=7.5, stretch=1.02, shift=(5.0, -3.5))])


def _pair(params, frames=MOTIONS, texture=None):
    """Run the CPU engine and the emulated GPU route on the same images."""
    texture = _texture() if texture is None else texture
    provider = _EmulatedProvider()
    engines = (DICEngine(copy.deepcopy(params)),
               DICEngine(copy.deepcopy(params), zncc_provider=provider))
    out = ([], [])
    try:
        for engine in engines:
            engine.set_reference_image(_image(texture), ROI)
        for motion in frames:
            image = _image(texture, **motion)
            for engine, store in zip(engines, out):
                result = engine.process_frame(image)
                backend = engine._backend
                store.append(dict(
                    displacements=np.array(result.displacements, dtype=np.float64),
                    correlation=np.array(result.correlation, dtype=np.float64),
                    age=backend._carry_age.copy(), warp=backend._carry_warp.copy(),
                    counts=dict(backend.last_carryover_diagnostics)))
    finally:
        for engine in engines:
            engine.close()
    return out[0], out[1], provider


def _assert_same(cpu, gpu, tol):
    assert len(cpu) == len(gpu)
    for a, b in zip(cpu, gpu):
        assert a["counts"] == b["counts"]
        np.testing.assert_array_equal(a["age"], b["age"])
        np.testing.assert_array_equal(np.isfinite(a["displacements"]), np.isfinite(b["displacements"]))
        np.testing.assert_allclose(a["displacements"], b["displacements"], atol=tol, rtol=0, equal_nan=True)
        np.testing.assert_allclose(a["warp"], b["warp"], atol=tol, rtol=0)


@pytest.mark.parametrize("changes, tol", [
    (dict(), 1e-6),
    (dict(icgn_interp="bspline3"), 1e-6),
    (dict(icgn_fallback="parabola"), 1e-6),
    (dict(subpixel_method="parabola"), 1e-4),
    (dict(subpixel_method="gaussian"), 1e-4),
])
def test_gpu_route_reproduces_the_cpu_carry_over(changes, tol):
    cpu, gpu, provider = _pair(_params(**changes))
    _assert_same(cpu, gpu, tol)
    # The rotation exceeds the search range only through the carried starts.
    assert np.isfinite(gpu[4]["displacements"]).all()
    counts = [frame["counts"] for frame in gpu]
    n = counts[0]["points"]
    assert provider.frame_searches[0] == n
    if changes.get("subpixel_method", "icgn") == "icgn":
        # After the first image every point starts from its own solution and
        # no point is searched.
        assert counts[0]["from_search"] == n
        assert all(c["from_start"] == n for c in counts[1:5])
        assert provider.frame_searches[1:5] == [0, 0, 0, 0]
    else:
        assert all(c["peak_fit"] == n for c in counts[:5])
        assert provider.frame_searches == [n] * len(MOTIONS)


def test_icgn_rejections_use_the_parabola_fit_on_both_routes():
    cpu, gpu, _ = _pair(_params(icgn_fallback="parabola", icgn_reject_zncc=1.0), frames=MOTIONS[:3])
    _assert_same(cpu, gpu, 1e-6)
    for frame in gpu:
        assert frame["counts"]["peak_fit"] == frame["counts"]["points"]


def test_lost_correlation_is_searched_again_on_both_routes(monkeypatch):
    """A carried solution below research_below is searched as well."""
    texture = _texture()
    cpu, gpu, provider = _pair(_params(), frames=MOTIONS[:3], texture=texture)
    sent = provider.states[2]
    expected = DICEngine(_params())
    try:
        expected.set_reference_image(_image(texture), ROI)
        for motion in MOTIONS[:2]:
            expected.process_frame(_image(texture, **motion))
        init, source, centres, score = expected._backend._carryover_initial_guesses()
    finally:
        expected.close()
    np.testing.assert_array_equal(sent["has_start"], (source != 0).astype(np.uint8))
    np.testing.assert_allclose(sent["start_warps"], init, atol=1e-6)
    np.testing.assert_allclose(sent["search_centers"], centres, atol=1e-6)
    np.testing.assert_allclose(sent["research_below"], score - dic_engine.CARRY_RESEARCH_DROP,
                               atol=1e-6, equal_nan=True)
    # Raise every threshold above any ZNCC: every point is searched again and
    # keeps whichever solution correlates better, as on the CPU.
    session = provider.session
    state = copy.deepcopy(sent)
    state["research_below"][:] = 1.5
    session.phase, session.frame_index, session.epoch = "ready", 2, 2
    header = provider._header(2, state_epoch=2)
    rows, _ = session.match(_image(texture, **MOTIONS[2]), header, state)
    assert len(session.matcher.searched[-1]) == session.n
    assert set(rows[:, 5]) <= {protocol.CARRY_FROM_START, protocol.CARRY_FROM_SEARCH}


def test_gpu_route_runs_no_cpu_first_pass_and_solves_nothing_when_nothing_is_reviewed(monkeypatch):
    """Since 1.21.0 the B-spline coefficients of each image are prepared in a
    thread while the GPU matches, once per image; nothing is solved on the CPU
    when the review questions no point."""
    def forbidden(*args, **kwargs):
        raise AssertionError("the GPU route matched a point on the CPU")

    prepared = []
    original = OpenCVBackend._icgn_prepare_frame

    def counting(image, interp):
        prepared.append((interp, threading.current_thread().name))
        return original(image, interp)

    params = _params()
    provider = _EmulatedProvider()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    texture = _texture()
    try:
        engine.set_reference_image(_image(texture), ROI)
        monkeypatch.setattr(dic_engine, "_match_carryover_point", forbidden)
        monkeypatch.setattr(OpenCVBackend, "_icgn_seed_retry_one", staticmethod(forbidden))
        monkeypatch.setattr(OpenCVBackend, "_icgn_prepare_frame", staticmethod(counting))
        for motion in MOTIONS[:4]:
            result = engine.process_frame(_image(texture, **motion))
            assert np.isfinite(result.displacements).all()
        assert "carryover_review" not in engine.execution_record
    finally:
        engine.close()
    assert prepared == [("bspline5", "shinari-carryover-bspline")] * 4
    assert provider.session.processed_frames == 4


def test_wire_carries_starts_only_in_carryover_mode():
    n, ss = 2, 5
    arrays = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in protocol.array_specs(n, ss).items()}
    arrays["point_ids"][:] = np.arange(n)
    arrays["active"][:] = arrays["template_valid"][:] = 1
    protocol.validate_state_arrays(arrays, n, ss)
    for key, value in (("start_warps", np.inf), ("has_start", 2), ("research_below", -np.inf)):
        bad = copy.deepcopy(arrays)
        bad[key][0] = value
        with pytest.raises(ValueError):
            protocol.validate_state_arrays(bad, n, ss)
    missing = copy.deepcopy(arrays)
    missing["has_start"][0] = 1
    missing["start_warps"][0, 3] = np.nan
    with pytest.raises(ValueError, match="start warps"):
        protocol.validate_state_arrays(missing, n, ss)
    arrays["research_below"][1] = np.nan
    protocol.validate_state_arrays(arrays, n, ss)
    assert "carryover" in protocol.MODES
    assert set(protocol.CARRY_FRAME_KEYS) <= set(protocol.ARRAY_KEYS)


@pytest.mark.parametrize("mode", ["fixed", "carryover"])
def test_only_carry_over_may_change_the_starts_between_frames(mode):
    texture = _texture()
    params = _params(fixed_reference_carryover=mode == "carryover", global_motion_comp=mode == "fixed")
    engine = DICEngine(copy.deepcopy(params))
    try:
        engine.set_reference_image(_image(texture), ROI)
        backend = engine._backend
        backend._gpu_template_epochs = np.zeros(len(backend._poi0), dtype=np.int64)
        state = backend._gpu_state_snapshot()
        poi0 = backend._poi0.astype(np.float64)
    finally:
        engine.close()
    metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0,
                    state_epoch=0, mode=mode, global_motion_comp=mode == "fixed", icgn_fallback="nan")
    session = _session(_image(texture), poi0, params, state, metadata)
    changed = copy.deepcopy(state)
    changed["has_start"][:] = 1
    changed["start_warps"][:, 0] = 0.25
    header = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0, state_epoch=0)
    if mode == "fixed":
        with pytest.raises(ValueError, match="match changed committed"):
            session.match(_image(texture, rotation_deg=1.0), header, changed)
        return
    rows, _ = session.match(_image(texture, rotation_deg=1.0), header, changed)
    assert np.all(rows[:, 1] == 1)
    update = dict(header, from_epoch=0, to_epoch=1)
    del update["state_epoch"]
    replaced = copy.deepcopy(state)
    replaced["update_mask"][0] = 1
    replaced["template_epochs"][0] = 1
    with pytest.raises(ValueError, match="fixed references cannot change templates"):
        session.update(update, replaced)


def test_capability_key_names_the_carry_over_route():
    assert ge.gpu_capability_key(_params()) == "carryover:icgn:bspline5"
    assert ge.gpu_capability_key(_params(global_motion_comp=True,
                                         subpixel_method="parabola")) == "carryover:gmc:parabola"
    keys = [key for key in ge.GPU_CAPABILITY_KEYS
            if key.startswith("carryover:") and "quadratic:" not in key]
    assert len(keys) == 8
    assert {ge._QUALIFICATION_CASE_CAPABILITY[f"X{i}"] for i in range(21, 29)} == set(keys)
    # The quadratic IC-GN carry-over keys have their own cases (schema 9).
    quadratic = [key for key in ge.GPU_CAPABILITY_KEYS
                 if key.startswith("carryover:") and "quadratic:" in key]
    assert {ge._QUALIFICATION_CASE_CAPABILITY[f"X{i}"] for i in range(41, 45)} == set(quadratic)
    assert ge.gpu_capability_label("carryover:icgn:bspline5").startswith("逐次初期値更新")
    assert not [reason for reason, _ in ge._unsupported_setting_reasons(
        _params(), np.zeros((64, 64), np.float32), 10)]


def test_a_stateful_provider_without_carry_over_is_refused():
    provider = SimpleNamespace(supports_stateful=True, supports_icgn=True, close=lambda: None)
    with pytest.raises(ValueError, match="fixed_reference_carryover"):
        OpenCVBackend(_params(), zncc_provider=provider)


def _hard_image(texture, k):
    """Rotation and drift with a 2.6 px step across x = 105 from image 3 on,
    a 7 px lattice band (competing peaks) and a flat square (degenerate
    templates), on a grid that reaches the image edges."""
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    a = _image(texture, rotation_deg=1.0 * k, shift=(0.6 * k, -0.4 * k))
    b = _image(texture, rotation_deg=1.0 * k, shift=(0.6 * k + (2.6 if k >= 3 else 0.0), -0.4 * k))
    image = np.where(xx > 105, b, a)
    lattice = 30 * np.cos(2 * np.pi * (xx - 0.6 * k) / 7.0) * np.cos(2 * np.pi * (yy + 0.4 * k) / 7.0)
    image = np.where((yy > 15) & (yy < 55), 100 + lattice + 0.05 * (image - 100), image)
    # Rows 97-129: no template keeps texture in a single interior row, whose
    # exactly dependent gradients would make IC-GN depend on rounding.
    image[97:130, 20:55] = 100.0
    return image.astype(np.float32)


@pytest.mark.parametrize("changes", [
    dict(), dict(icgn_interp="bspline3"), dict(icgn_fallback="parabola"),
    dict(subpixel_method="parabola"),
])
def test_review_paths_agree_on_a_hard_sequence(monkeypatch, changes):
    """Competing peaks, failures, the jump review, the neighbour retry and the
    neighbour check run on the same points on both routes."""
    switched = []
    original = StatefulZNCCSession._carryover_candidates

    def counting(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        switched.append(len(out))
        return out

    monkeypatch.setattr(StatefulZNCCSession, "_carryover_candidates", counting)
    params = _params(subset_size=15, step_size=9, search_range=8, **changes)
    texture = _texture()
    provider = _EmulatedProvider()
    engines = (DICEngine(copy.deepcopy(params)),
               DICEngine(copy.deepcopy(params), zncc_provider=provider))
    out = ([], [])
    try:
        for engine in engines:
            engine.set_reference_image(_hard_image(texture, 0), (3, 3, 154, 154))
        for k in range(1, 7):
            image = _hard_image(texture, k)
            for engine, store in zip(engines, out):
                result = engine.process_frame(image)
                backend = engine._backend
                store.append(dict(
                    displacements=np.array(result.displacements, dtype=np.float64),
                    age=backend._carry_age.copy(), warp=backend._carry_warp.copy(),
                    counts=dict(backend.last_carryover_diagnostics)))
    finally:
        for engine in engines:
            engine.close()
    _assert_same(out[0], out[1], 1e-6)
    total = {key: sum(frame["counts"][key] for frame in out[1]) for key in out[1][0]["counts"]}
    assert total["failed"] and total["review_withdrawn"]
    if changes.get("subpixel_method", "icgn") == "icgn":
        assert total["from_neighbour"] and total["neighbour_check_replaced"] and total["from_search"]
        # Later images search only the points that need it.
        n = out[1][0]["counts"]["points"]
        assert 0 < sum(provider.frame_searches[1:]) < 5 * n // 2
    if changes.get("icgn_fallback") == "parabola":
        assert total["peak_fit"]
    if changes.get("icgn_interp", "bspline5") == "bspline5" and "subpixel_method" not in changes:
        assert sum(switched) > 0
        # The execution record reports the competing peaks of every image.
        assert sum(c[1] for c in provider.candidate_counts) == sum(switched)
        assert all(c[0] >= c[1] for c in provider.candidate_counts)


@pytest.mark.parametrize("frame_points, chunks", [(1000, [70]), (639, [64, 6])])
def test_candidate_chunk_counts_every_matched_point_of_the_image(monkeypatch, frame_points, chunks):
    """The OpenCV recomputation runs in chunks of max(64, 10 %) of the image's points."""
    from src.gpu_worker.shinari_gpu_zncc import opencv_policy
    s = StatefulZNCCSession.__new__(StatefulZNCCSession)
    s.settings = ir.ICGNSettings(seed_retry=False)
    s.geometry, s.image_shape = ZNCCGeometry(5, 4), (64, 64)
    n, searched = 1000, 70
    compact = CompactZNCCResult(np.full(n, 4), np.full(n, 4), np.full(n, .9, dtype=np.float32),
                                np.full((n, 5), .5, dtype=np.float32), np.ones(n, dtype=bool),
                                "cuda:0", 1, 0.1, response_bounds=np.tile([0, 9, 0, 9], (n, 1)),
                                outside_max=np.full(n, .9, dtype=np.float32))
    calls = []
    monkeypatch.setattr(opencv_policy, "seeded_integer_candidates",
                        lambda *args, **kwargs: calls.append(len(args[4])) or [(0.9, [])] * len(args[4]))
    ids = np.arange(searched)
    run = lambda: s._carryover_candidates(np.zeros((64, 64), np.float32), {"templates": None},
                                          np.full((n, 2), 30), compact, ids, np.full(searched, .95),
                                          np.zeros((searched, 6)), None, frame_points)
    # 70 > max(64, 64) splits the call; every searched point is recomputed
    # and the GPU attempt continues, as on the fixed route.
    assert run() == {} and calls == chunks


def _hard_route(chunk_one):
    """Run the CPU engine and the emulated GPU route on the hard sequence;
    with ``chunk_one`` the OpenCV recomputation takes one point per call."""
    from src.gpu_worker.shinari_gpu_zncc import opencv_policy

    class Recording(_EmulatedProvider):
        def match_stateful(self, current, **kwargs):
            rows = super().match_stateful(current, **kwargs)
            self.rows.append(np.array(rows, copy=True).tobytes())
            return rows

    calls = []
    original = opencv_policy.seeded_integer_candidates

    def counted(*args, **kwargs):
        calls.append(len(args[4]))
        return original(*args, **kwargs)

    params = _params(subset_size=15, step_size=9, search_range=8)
    texture = _texture()
    provider = Recording()
    provider.rows = []
    engines = (DICEngine(copy.deepcopy(params)),
               DICEngine(copy.deepcopy(params), zncc_provider=provider))
    out = ([], [])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(opencv_policy, "seeded_integer_candidates", counted)
        if chunk_one:
            m.setattr(ir, "CANDIDATE_RECOMPUTE_CHUNK_MIN", 1)
            m.setattr(ir, "CANDIDATE_RECOMPUTE_CHUNK_FRACTION", 0.0)
        try:
            for engine in engines:
                engine.set_reference_image(_hard_image(texture, 0), (3, 3, 154, 154))
            for k in range(1, 7):
                image = _hard_image(texture, k)
                for engine, store in zip(engines, out):
                    result = engine.process_frame(image)
                    backend = engine._backend
                    store.append(dict(
                        displacements=np.array(result.displacements, dtype=np.float64),
                        age=backend._carry_age.copy(), warp=backend._carry_warp.copy(),
                        counts=dict(backend.last_carryover_diagnostics)))
        finally:
            for engine in engines:
                engine.close()
    return out[0], out[1], provider, calls


def test_one_point_chunks_keep_the_carry_over_rows_and_cpu_switches():
    """Competing peaks recomputed one point per call: the same rows, counts
    and switches as the default chunk, and the CPU's carry-over values."""
    _cpu, _gpu, default, default_calls = _hard_route(False)
    cpu, gpu, chunked, calls = _hard_route(True)
    assert calls and set(calls) == {1}
    assert sum(default_calls) == len(calls) > len(default_calls), \
        "an image must recompute more than one point to exercise the chunks"
    assert chunked.rows == default.rows
    assert chunked.candidate_counts == default.candidate_counts
    assert sum(c[1] for c in chunked.candidate_counts) > 0
    _assert_same(cpu, gpu, 1e-6)
