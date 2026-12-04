"""GPU carry-over transfer and review processes (1.21.0), checked without a GPU.

The worker session runs with its CUDA parts emulated as in
tests/test_gpu_carryover.py: OpenCV in place of the CUDA integer search and
the worker's NumPy IC-GN in place of the CUDA refinement. These tests check
that the reference part of the state is cut and sent once, that each image
transfers and acknowledges only the per-frame arrays, that a mismatch fails
explicitly, that the review processes give the results of solving here (and
leave no process after a stop or a failure), and that the vectorized steps
equal the former per-point code bit for bit.
"""
from __future__ import annotations

import copy
import math
import threading
import time
import warnings

import cv2
import numpy as np
import pytest

from src.core import carryover_review, dic_engine
from src.core.cpu_point_execution import CPUPointCancelled
from src.core.dic_engine import DICEngine, OpenCVBackend
from src.gpu.worker_client import GPUWorkerProtocolError, ShinariGPUWorkerClient
from src.gpu_worker.shinari_gpu_zncc import patch_correlation
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
from src.gpu_worker.shinari_gpu_zncc.icgn_reference import (
    STATUS_ACCEPTED_CONVERGED, STATUS_REFERENCE_OUT_OF_BOUNDS, STATUS_SEARCH_BOUNDARY,
    STATUS_SEED_INVALID, mark_moved_from_start)
from src.gpu_worker.shinari_gpu_zncc.stateful_backend import StatefulZNCCSession, _boundary
from src.gpu_worker.shinari_gpu_zncc.stateful_protocol import (
    CARRY_FAILED, CARRY_FALLBACK_FIT, CARRY_FROM_SEARCH, CARRY_FROM_START, CARRY_PEAK_FIT,
    ROW_WIDTH)
from tests import test_gpu_carryover as emulation


@pytest.fixture(autouse=True)
def _cpu_patch_pairs(monkeypatch):
    def pairs(patches, templates, *, device_index=0, threads_per_block=512):
        return np.stack([cv2.matchTemplate(np.ascontiguousarray(p), np.ascontiguousarray(t),
                                           cv2.TM_CCOEFF_NORMED) for p, t in zip(patches, templates)])
    monkeypatch.setattr(patch_correlation, "correlate_patch_pairs", pairs)


class _RecordingProvider(emulation._EmulatedProvider):
    """The emulated provider, keeping the state objects it receives."""

    def initialize(self, reference, centers, params, *, stateful_state=None):
        self.initial_state = stateful_state
        self.raw_states = []
        self.raw_updates = []
        super().initialize(reference, centers, params, stateful_state=stateful_state)

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        self.raw_states.append(state)
        return super().match_stateful(current, state=state, frame_index=frame_index,
                                      state_epoch=state_epoch)

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        self.raw_updates.append(state)
        return super().update_stateful(state=state, frame_index=frame_index,
                                       from_epoch=from_epoch, to_epoch=to_epoch)


HARD_PARAMS = dict(subset_size=15, step_size=9, search_range=8)
HARD_ROI = (3, 3, 154, 154)


def _hard_run(params, *, frames=6, prepare=None, after_frame=None):
    """Run the emulated GPU route on the hard sequence; every output per image."""
    texture = emulation._texture()
    provider = _RecordingProvider()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    out = []
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        if prepare is not None:
            prepare(engine)
        for k in range(1, frames + 1):
            result = engine.process_frame(emulation._hard_image(texture, k))
            backend = engine._backend
            out.append([np.array(result.displacements), np.array(result.correlation),
                        np.array(result.grid_x), np.array(result.grid_y),
                        np.array(result.affine_dudx), np.array(result.affine_dvdy),
                        backend._carry_warp.copy(), backend._carry_score.copy(),
                        backend._carry_age.copy(), dict(backend.last_carryover_diagnostics)])
            if after_frame is not None:
                after_frame(engine, k)
        record = engine.execution_record
    finally:
        engine.close()
    return out, record, provider


def _assert_bits(first, second):
    assert len(first) == len(second)
    for a, b in zip(first, second):
        for x, y in zip(a, b):
            if isinstance(x, dict):
                assert x == y
            else:
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def _force_processes(monkeypatch, workers=2, min_jobs=1):
    monkeypatch.setattr(carryover_review, "plan_review_workers",
                        lambda params, shape, **kwargs: (workers, "test"))
    monkeypatch.setattr(dic_engine, "CARRY_REVIEW_PROCESS_MIN_JOBS", min_jobs)


def _start_and_wait(engine, timeout=120.0):
    """Start the review processes of ``engine`` and wait until they are ready."""
    backend = engine._backend
    deadline = time.monotonic() + timeout
    while backend._carry_review_pool_for(10 ** 6) is None:
        assert time.monotonic() < deadline, "review processes did not start"
        time.sleep(0.05)
    return backend._carry_review_pool


# ---------------------------------------------------------------------------
# The reference part: cut once, sent once
# ---------------------------------------------------------------------------

def test_reference_part_is_cut_once_and_every_image_builds_only_per_frame_arrays():
    params = emulation._params(**HARD_PARAMS)
    _out, _record, provider = _hard_run(params, frames=4)
    static = protocol.CARRY_STATIC_KEYS
    per_frame = protocol.CARRY_PER_FRAME_KEYS
    assert set(static) | set(per_frame) == set(protocol.ARRAY_KEYS)
    assert not set(static) & set(per_frame)
    initial = provider.initial_state
    assert len(provider.raw_states) == 4 and len(provider.raw_updates) == 4
    for state in provider.raw_states + provider.raw_updates:
        for key in static:
            # The same frozen objects as at initialization: nothing is cut,
            # copied or hashed again for an image.
            assert state[key] is initial[key]
            assert protocol.is_frozen(state[key])
        for key in per_frame:
            assert state[key] is not initial[key] and state[key].flags.writeable
    # The frozen reference part equals what the snapshot builds without it.
    texture = emulation._texture()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_RecordingProvider())
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        backend = engine._backend
        cached = backend._gpu_state_snapshot()
        reference = backend._carry_gpu_reference
        backend._carry_gpu_reference = None
        fresh = backend._gpu_state_snapshot()
        backend._carry_gpu_reference = reference
    finally:
        engine.close()
    assert list(cached) == list(fresh)
    for key in protocol.ARRAY_KEYS:
        assert cached[key].dtype == fresh[key].dtype and cached[key].shape == fresh[key].shape
        assert cached[key].tobytes() == fresh[key].tobytes(), key
    # Template sets are kept per subset size; another size is cut once and added.
    assert list(reference.template_sets) == [params.subset_size]
    block = OpenCVBackend._reference_template_block(
        emulation._hard_image(texture, 0), reference.point_arrays["reference_centers"], 21)
    reference.add_template_set(21, block)
    assert reference.template_sets[21]["templates"].shape[1:] == (21, 21)
    assert all(protocol.is_frozen(value) for value in reference.template_sets[21].values())
    with pytest.raises(ValueError, match="already exists"):
        reference.add_template_set(21, block)


def _carry_client(state):
    """A worker client whose carry-over session was initialized with ``state``."""
    client = object.__new__(ShinariGPUWorkerClient)
    client._closed = client._poisoned = False
    client._stateful_metadata = dict(schema_version=1, session_id="test", signature="a" * 64,
                                     frame_index=0, state_epoch=0, mode="carryover",
                                     global_motion_comp=False, icgn_fallback="nan")
    n = len(state["point_ids"])
    client._subset_count = n
    client._stateful_subset_size = state["templates"].shape[1]
    # The shared buffers after init: the full state written once.
    client._state_views = {key: np.array(value, copy=True) for key, value in state.items()}
    client._current_view = np.zeros((32, 32), np.float32)
    client._output_view = np.zeros((n, 14), np.float64)
    client._reference_shape = (32, 32)
    client._reference_dtype = np.dtype(np.float32)
    client._call_lock = threading.Lock()
    client._execution_record = {}
    client._abort_and_cleanup = lambda: None
    client._register_carry_static(state)
    return client


def _carry_states():
    params = emulation._params(**HARD_PARAMS)
    _out, _record, provider = _hard_run(params, frames=2)
    return provider.initial_state, provider.raw_states


def _rows_for(client):
    rows = np.zeros((client._subset_count, 14))
    rows[:, 0] = np.arange(client._subset_count)
    client._output_view[...] = rows


def test_client_copies_and_acknowledges_only_the_per_frame_arrays(monkeypatch):
    initial, frames = _carry_states()
    client = _carry_client(initial)
    # Mark the reference part of the shared buffers: a frame must not write it.
    for key in protocol.CARRY_STATIC_KEYS:
        client._state_views[key].view(np.uint8)[...] = 0xA5
    marked = {key: client._state_views[key].tobytes() for key in protocol.CARRY_STATIC_KEYS}

    def forbidden(*args, **kwargs):
        raise AssertionError("a carry-over frame hashed the whole state")

    monkeypatch.setattr(protocol, "state_ack", forbidden)
    state = frames[1]
    digest = protocol.carry_static_digest(initial)
    seen = []

    def request(command, body):
        for key in protocol.CARRY_STATIC_KEYS:
            assert client._state_views[key].tobytes() == marked[key], key
        for key in protocol.CARRY_PER_FRAME_KEYS:
            assert client._state_views[key].tobytes() == state[key].tobytes(), key
        seen.append(command)
        per = {key: state[key] for key in protocol.CARRY_PER_FRAME_KEYS}
        _rows_for(client)
        return {"stateful_ack": protocol.carry_frame_ack(body["stateful"], per, digest),
                "row_count": client._subset_count, "execution_record": {}}

    client._request = request
    rows, _record = client.match_stateful(np.zeros((32, 32), np.float32), state=state,
                                          frame_index=1, state_epoch=1)
    assert seen == ["match_stateful"] and not client._poisoned
    np.testing.assert_array_equal(rows[:, 0], np.arange(client._subset_count))


def test_a_worker_with_another_reference_part_fails_the_call_explicitly():
    initial, frames = _carry_states()
    client = _carry_client(initial)
    other = dict(initial)
    templates = np.array(initial["templates"], copy=True)
    templates[0, 0, 0] += 1
    other["templates"] = templates
    wrong = protocol.carry_static_digest(other)

    def request(command, body):
        per = {key: frames[1][key] for key in protocol.CARRY_PER_FRAME_KEYS}
        return {"stateful_ack": protocol.carry_frame_ack(body["stateful"], per, wrong),
                "row_count": client._subset_count, "execution_record": {}}

    client._request = request
    with pytest.raises(GPUWorkerProtocolError, match="ACK"):
        client.match_stateful(np.zeros((32, 32), np.float32), state=frames[1],
                              frame_index=1, state_epoch=1)
    assert client._poisoned


def test_a_changed_reference_part_is_refused_before_sending():
    initial, frames = _carry_states()
    client = _carry_client(initial)
    client._request = lambda *args: pytest.fail("a changed reference part was sent")
    changed = dict(frames[1])
    templates = np.array(initial["templates"], copy=True)
    templates[1, 2, 3] += 0.5
    changed["templates"] = templates
    with pytest.raises(ValueError, match="templates changed after initialization"):
        client.match_stateful(np.zeros((32, 32), np.float32), state=changed,
                              frame_index=1, state_epoch=1)
    assert not client._poisoned
    # Invalid per-frame input stays a caller error as well.
    bad = dict(frames[1])
    bad["has_start"] = np.full_like(frames[1]["has_start"], 2)
    with pytest.raises(ValueError, match="has_start"):
        client.match_stateful(np.zeros((32, 32), np.float32), state=bad,
                              frame_index=1, state_epoch=1)
    assert not client._poisoned
    # Equal but writable copies are compared byte for byte and accepted.
    copied = dict(frames[1])
    copied["templates"] = np.array(initial["templates"], copy=True)
    calls = []

    def request(command, body):
        calls.append(command)
        per = {key: copied[key] for key in protocol.CARRY_PER_FRAME_KEYS}
        _rows_for(client)
        return {"stateful_ack": protocol.carry_frame_ack(
                    body["stateful"], per, protocol.carry_static_digest(initial)),
                "row_count": client._subset_count, "execution_record": {}}

    client._request = request
    client.match_stateful(np.zeros((32, 32), np.float32), state=copied,
                          frame_index=1, state_epoch=1)
    assert calls == ["match_stateful"] and not client._poisoned


def test_worker_session_keeps_its_reference_part_and_checks_the_frame_arrays():
    params = emulation._params(**HARD_PARAMS)
    texture = emulation._texture()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_RecordingProvider())
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        backend = engine._backend
        state = backend._gpu_state_snapshot()
        centers = backend._poi0.astype(np.float64)
    finally:
        engine.close()
    metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0,
                    state_epoch=0, mode="carryover", global_motion_comp=False, icgn_fallback="nan")
    header = dict(schema_version=1, session_id="emulated", signature="0" * 64,
                  frame_index=0, state_epoch=0)
    reference = emulation._hard_image(texture, 0)
    image = emulation._hard_image(texture, 1)
    first = emulation._session(reference, centers, params, state, metadata)
    second = emulation._session(reference, centers, params, state, metadata)
    rows, ack = first.match(image, header, state)
    # A wrong reference part on the wire is not read: the session keeps its own.
    garbage = dict(state)
    for key in protocol.CARRY_STATIC_KEYS:
        garbage[key] = np.zeros_like(state[key])
    rows_again, ack_again = second.match(image, header, garbage)
    assert rows.tobytes() == rows_again.tobytes() and ack == ack_again
    per = {key: state[key] for key in protocol.CARRY_PER_FRAME_KEYS}
    assert ack == protocol.carry_frame_ack(header, per, protocol.carry_static_digest(state))
    update = dict(header, from_epoch=0, to_epoch=1)
    del update["state_epoch"]
    generation = dict(state)
    generation["template_epochs"] = state["template_epochs"] + 1
    with pytest.raises(ValueError, match="template generation does not match update mask"):
        first.update(update, generation)
    masked = dict(state)
    masked["update_mask"] = np.ones_like(state["update_mask"])
    masked["template_epochs"] = state["template_epochs"] + 1
    with pytest.raises(ValueError, match="fixed references cannot change templates"):
        second.update(update, masked)
    assert first.failed and second.failed


def test_a_new_session_receives_the_reference_part_again():
    """A worker started again (a new provider session) is initialized with the full state."""
    params = emulation._params(**HARD_PARAMS)
    texture = emulation._texture()
    provider = _RecordingProvider()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    try:
        results = []
        for _start in range(2):
            engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
            state = provider.initial_state
            assert all(protocol.is_frozen(state[key]) for key in protocol.CARRY_STATIC_KEYS)
            assert provider.session.state["templates"].tobytes() == state["templates"].tobytes()
            results.append([np.array(engine.process_frame(emulation._hard_image(texture, k))
                                     .displacements) for k in (1, 2)])
        for a, b in zip(*results):
            assert a.tobytes() == b.tobytes()
    finally:
        engine.close()
    client = object.__new__(ShinariGPUWorkerClient)
    client._register_carry_static(state)
    assert client._carry_static_digest == protocol.carry_static_digest(state)
    client._clear_carry_static()
    assert client._carry_static is None and client._carry_static_digest is None


# ---------------------------------------------------------------------------
# Review processes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [2, 3])
def test_review_processes_give_the_results_of_solving_here(monkeypatch, workers):
    expected, record, _ = _hard_run(emulation._params(**HARD_PARAMS))
    assert record["carryover_review"]["engine_points"] > 0
    assert "process_points" not in record["carryover_review"]
    _force_processes(monkeypatch, workers=workers, min_jobs=1)
    actual, record, _ = _hard_run(emulation._params(**HARD_PARAMS, n_workers=0),
                                  prepare=_start_and_wait)
    _assert_bits(expected, actual)
    review = record["carryover_review"]
    assert review["processes"] == workers and review["process_points"] > 0
    assert review.get("fallback_reason") is None


def test_few_points_are_solved_here_and_more_in_the_processes(monkeypatch):
    _force_processes(monkeypatch, workers=2, min_jobs=4)
    params = emulation._params(**HARD_PARAMS, n_workers=0)
    texture = emulation._texture()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_RecordingProvider())
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        backend = engine._backend
        pool = _start_and_wait(engine)
        current = emulation._hard_image(texture, 1)
        coefficients = OpenCVBackend._icgn_prepare_frame(current, "bspline5")
        icgn = (int(params.icgn_max_iter), float(params.icgn_conv_tol),
                float(params.icgn_reject_zncc), str(params.icgn_interp), str(params.icgn_fallback))
        ss = params.subset_size
        half = ss // 2
        invariants = dic_engine._PointInvariants(backend._ref, backend._poi0, half, ss)
        resolver = backend._carry_review_resolver(invariants, half, *current.shape, icgn)
        poi0 = backend._poi0
        jobs = [(int(i), float(poi0[i, 0]), float(poi0[i, 1]), float(poi0[i, 0]),
                 float(poi0[i, 1]), (0.3, 0.25, 0.0, 0.0, 0.0, 0.0)) for i in range(0, 40, 4)]
        here = [OpenCVBackend._icgn_seed_retry_one(
                    i, x, y, sx, sy, seed, coefficients, half, *current.shape, icgn,
                    OpenCVBackend._icgn_precompute_at(backend._ref, int(round(x)),
                                                      int(round(y)), ss),
                    max_dev=2.0) for (i, x, y, sx, sy, seed) in jobs]
        assert resolver(jobs[:3], coefficients) == here[:3]
        record = backend._carry_review_record
        assert record["engine_points"] == 3 and "process_points" not in record
        assert resolver(jobs, coefficients) == here
        assert record["process_points"] == len(jobs)
        assert pool.execution_record["process_calls"] == 1
    finally:
        engine.close()
    assert not any(child.is_alive() for child in pool.children)


def test_a_stop_leaves_no_review_process():
    reference = np.random.default_rng(3).normal(100, 20, (48, 48)).astype(np.float32)
    stop = threading.Event()
    pool = carryover_review.CarryoverReviewPool(2, reference, 15, is_cancelled=stop.is_set)
    pool.start()
    deadline = time.monotonic() + 120
    while not pool.ready():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    coefficients = OpenCVBackend._icgn_prepare_frame(reference, "bspline5")
    stop.set()
    jobs = [(i, 20.0, 20.0, 20.0, 20.0, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0)) for i in range(8)]
    with pytest.raises(CPUPointCancelled):
        pool.solve(jobs, coefficients, (7, 48, 48, (20, .01, .5, "bspline5", "nan"), 2.0))
    assert len(pool.children) == 2 and not any(child.is_alive() for child in pool.children)
    assert pool.execution_record["closed"] is True and pool._shm is None
    with pytest.raises(carryover_review.CarryoverReviewError):
        pool.ready()


def test_closing_the_engine_and_a_stop_during_analysis_end_the_processes(monkeypatch):
    _force_processes(monkeypatch, workers=2, min_jobs=1)
    params = emulation._params(**HARD_PARAMS, n_workers=0)
    stop = threading.Event()
    texture = emulation._texture()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_RecordingProvider())
    engine.set_cancellation_check(stop.is_set)
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        pool = _start_and_wait(engine)
        stop.set()
        with pytest.raises(CPUPointCancelled):
            for k in range(1, 7):
                engine.process_frame(emulation._hard_image(texture, k))
        assert not any(child.is_alive() for child in pool.children)
        assert engine._backend._carry_review_pool is None
    finally:
        engine.close()
    engine = DICEngine(copy.deepcopy(params), zncc_provider=_RecordingProvider())
    try:
        engine.set_reference_image(emulation._hard_image(texture, 0), HARD_ROI)
        pool = _start_and_wait(engine)
        assert all(child.is_alive() for child in pool.children)
    finally:
        engine.close()
    assert not any(child.is_alive() for child in pool.children)


def test_a_failed_review_process_falls_back_with_the_same_results(monkeypatch):
    expected, _record, _ = _hard_run(emulation._params(**HARD_PARAMS))
    _force_processes(monkeypatch, workers=2, min_jobs=1)
    killed = []

    def kill_one(engine, k):
        pool = engine._backend._carry_review_pool
        if k == 1 and pool is not None:
            pool.children[0].kill()
            pool.children[0].join(10)
            killed.append(pool)

    actual, record, _ = _hard_run(emulation._params(**HARD_PARAMS, n_workers=0),
                                  prepare=_start_and_wait, after_frame=kill_one)
    _assert_bits(expected, actual)
    assert killed and record["carryover_review"]["fallback_reason"] == "worker_failed"
    assert not any(child.is_alive() for child in killed[0].children)


def test_review_process_plan_follows_the_cpu_and_memory_budget(monkeypatch):
    from src.core import cpu_point_policy
    params = emulation._params(n_workers=0)
    budget = {"worker_limit": 16, "memory_budget_bytes": 8 * 1024 ** 3,
              "available_bytes": 16 * 1024 ** 3}
    monkeypatch.setattr(cpu_point_policy, "standalone_cpu_budget", lambda: dict(budget))
    monkeypatch.setattr(carryover_review.os, "cpu_count", lambda: 32)
    monkeypatch.delenv("SHINARI_SUBSET_WORKERS", raising=False)
    plan = carryover_review.plan_review_workers
    assert plan(params, (800, 1280)) == (8, "review_processes")
    monkeypatch.setattr(carryover_review.os, "cpu_count", lambda: 4)
    assert plan(params, (800, 1280)) == (3, "review_processes")
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", "2")
    assert plan(params, (800, 1280)) == (2, "review_processes")
    monkeypatch.delenv("SHINARI_SUBSET_WORKERS")
    params.n_workers = 1
    assert plan(params, (800, 1280)) == (0, "cpu_budget")
    params.n_workers = 0
    assert plan(params, (800, 1280), worker_limit=1) == (0, "cpu_budget")
    budget["memory_budget_bytes"] = 600 * 1024 ** 2
    assert plan(params, (800, 1280)) == (2, "review_processes")
    budget["memory_budget_bytes"] = 0
    assert plan(params, (800, 1280)) == (0, "memory_budget")


# ---------------------------------------------------------------------------
# Vectorized steps equal the former per-point code
# ---------------------------------------------------------------------------

def test_fast_median_has_the_bits_of_numpy_nanmedian():
    rng = np.random.default_rng(20261110)
    values = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.5, 1e-300, -1e-300])
    for trial in range(1500):
        k = int(rng.integers(1, 12))
        shape = (k,) + tuple(int(rng.integers(1, 7)) for _ in range(int(rng.integers(1, 4))))
        if trial % 3 == 0:
            a = rng.choice(values, size=shape)
        elif trial % 3 == 1:
            a = rng.choice(np.array([0.0, -0.0, np.nan, 1.0]), size=shape)
        else:
            a = rng.normal(size=shape)
            a[rng.random(shape) < rng.random()] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.nanmedian(a, axis=0)
        actual = dic_engine._nanmedian_axis0(a)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), (trial, a)


def _former_store(matrix, poi0, displacements, scores, new_poi):
    """1.20.0: _carryover_provider_rows and the row loop of _match_carryover."""
    nan = float("nan")
    rows = []
    for row in matrix:
        i = int(row[0])
        if row[1]:
            rows.append((i, True, True, float(row[6]), float(row[7]),
                         float(row[8]), float(row[9]), float(row[10]),
                         float(row[11]), float(row[4]), int(row[5])))
        else:
            rows.append((i, False, int(row[12]) not in dic_engine._CARRY_GPU_FINAL_STATUSES,
                         nan, nan, nan, nan, nan, nan, 0.0, dic_engine.CARRY_FAILED))
    n = len(poi0)
    ok = np.zeros(n, dtype=bool)
    retryable = np.ones(n, dtype=bool)
    warp = np.full((n, 6), np.nan, dtype=np.float64)
    znc = np.zeros(n, dtype=np.float64)
    kind = np.zeros(n, dtype=np.int8)
    for (i, accepted, may_retry, u, v, ux, uy, vx, vy, zncc, how) in rows:
        retryable[i] = bool(may_retry)
        if accepted:
            cx = np.float64(poi0[i, 0]) + u
            cy = np.float64(poi0[i, 1]) + v
            displacements[i] = [cx - poi0[i, 0], cy - poi0[i, 1]]
            new_poi[i] = [cx, cy]
            scores[i] = float(zncc)
            ok[i] = True
            warp[i] = (u, v, ux, uy, vx, vy)
            znc[i] = float(zncc)
            kind[i] = how
        else:
            displacements[i] = [np.nan, np.nan]
            scores[i] = 0.0
    return ok, retryable, warp, znc, kind


def test_vectorized_provider_rows_equal_the_former_loop():
    rng = np.random.default_rng(7)
    engine = DICEngine(emulation._params(**HARD_PARAMS))
    try:
        engine.set_reference_image(emulation._hard_image(emulation._texture(), 0), HARD_ROI)
        backend = engine._backend
        poi0 = backend._poi0
        n = len(poi0)
        for trial in range(20):
            found = rng.random(n) < 0.8
            matrix = np.full((n, 14), np.nan)
            matrix[:, 0] = np.arange(n)
            matrix[:, 1] = found
            matrix[found, 2:4] = poi0[found] + rng.normal(0, 3, (found.sum(), 2))
            matrix[found, 4] = rng.uniform(0.5, 1, found.sum())
            matrix[:, 5] = 0
            matrix[found, 5] = rng.integers(1, 5, found.sum())
            matrix[found, 6:12] = rng.normal(0, 1, (found.sum(), 6)) * [3, 3, .01, .01, .01, .01]
            matrix[:, 12] = rng.integers(0, 11, n)
            matrix[:, 13] = rng.integers(0, 20, n)
            outputs = []
            for method in ("former", "vectorized"):
                displacements = np.full((n, 2), np.nan, dtype=np.float32)
                scores = np.full(n, np.nan, dtype=np.float32)
                new_poi = backend._poi.copy() + np.float32(trial)
                if method == "former":
                    arrays = _former_store(matrix, poi0, displacements, scores, new_poi)
                else:
                    ok = np.zeros(n, dtype=bool)
                    retryable = np.ones(n, dtype=bool)
                    warp = np.full((n, 6), np.nan, dtype=np.float64)
                    znc = np.zeros(n, dtype=np.float64)
                    kind = np.zeros(n, dtype=np.int8)
                    backend._store_carryover_provider_matrix(
                        matrix, displacements, scores, new_poi, ok, retryable, warp, znc, kind)
                    arrays = (ok, retryable, warp, znc, kind)
                outputs.append((displacements, scores, new_poi, *arrays))
            for a, b in zip(*outputs):
                assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    finally:
        engine.close()


@pytest.mark.parametrize("changes", [
    dict(), dict(icgn_interp="bspline3"), dict(icgn_fallback="parabola"),
    dict(subpixel_method="parabola"),
])
def test_vectorized_worker_rows_equal_the_former_dictionary_code(monkeypatch, changes):
    compared = []
    vectorized = StatefulZNCCSession._carryover_rows

    def both(self, image, state, rounded, seeds, active):
        rows, search_ms = vectorized(self, image, state, rounded, seeds, active)
        counts = (self.last_candidate_triggered, self.last_candidate_switched)
        former, former_ms = _former_carryover_rows(self, image, state, rounded, seeds, active)
        assert rows.tobytes() == former.tobytes() and search_ms == former_ms
        assert counts == (self.last_candidate_triggered, self.last_candidate_switched)
        compared.append(int(np.count_nonzero(rows[:, 1])))
        return rows, search_ms

    monkeypatch.setattr(StatefulZNCCSession, "_carryover_rows", both)
    _hard_run(emulation._params(**HARD_PARAMS, **changes))
    assert len(compared) == 6 and sum(compared) > 0


# The worker's _carryover_rows of 0.10.0 (1.20.0), unchanged except for its
# name, its docstring and the start-distance rejection of worker 0.14.5
# (1.28.3) marked below: the reference for the vectorized rows above.
def _former_carryover_rows(self, image, state, rounded, seeds, active):
    half, sr = self.geometry.half, self.geometry.search_range
    h, w = self.image_shape
    n = self.n
    rows = np.full((n, ROW_WIDTH), np.nan, dtype=np.float64)
    rows[:, 0], rows[:, 1], rows[:, 5] = np.arange(n), 0, CARRY_FAILED
    self.last_candidate_triggered = self.last_candidate_switched = 0
    fail_status = np.full(n, STATUS_REFERENCE_OUT_OF_BOUNDS, dtype=np.int64)
    fail_iterations = np.zeros(n, dtype=np.int64)
    centres = state["reference_centers"]
    grid = np.rint(centres).astype(np.int64)
    has_start = state["has_start"].astype(bool)
    starts = state["start_warps"]
    icgn = self.method == "icgn"
    solved = {}
    search = active.copy()
    prepared = None
    if icgn:
        fields = self.store.icgn_fields()
        usable = active & fields["host_usable"][self.slots]
        degenerate = active & ~usable
        fail_status[degenerate] = fields["host_status"][self.slots][degenerate]
        prepared = self.refiner.prepare_frame(image)
        ids = np.flatnonzero(usable & has_start)
        u0, v0 = starts[ids, 0], starts[ids, 1]
        ru, rv = np.rint(u0), np.rint(v0)
        x0, y0 = grid[ids, 0] + ru, grid[ids, 1] + rv
        inside = (x0 >= half) & (x0 < w - half) & (y0 >= half) & (y0 < h - half)
        ids, u0, v0, ru, rv, x0, y0 = (a[inside] for a in (ids, u0, v0, ru, rv, x0, y0))
        if ids.size:
            initial = np.column_stack((u0 - ru, starts[ids, 2], starts[ids, 3],
                                       v0 - rv, starts[ids, 4], starts[ids, 5]))
            result = self._refine(prepared, ids, x0, y0, initial)
            ok = self._usable(result)
            u = (x0 + result.p[:, 0]) - centres[ids, 0]
            v = (y0 + result.p[:, 3]) - centres[ids, 1]
            with np.errstate(invalid="ignore"):
                ok &= (np.abs(u - u0) <= sr) & (np.abs(v - v0) <= sr)
            for j in np.flatnonzero(ok):
                p = result.p[j]
                solved[int(ids[j])] = (u[j], v[j], p[1], p[2], p[4], p[5],
                    float(result.zncc[j]), int(result.status[j]),
                    int(result.iterations[j]), CARRY_FROM_START)
        below = state["research_below"]
        kept = np.zeros(n, dtype=bool)
        for i, item in solved.items():
            kept[i] = not (math.isfinite(below[i]) and item[6] < below[i])
        search = usable & ~kept
    search_ms = 0.0
    if np.any(search):
        compact = self._search(image, seeds, search)
        search_ms = float(compact.kernel_ms)
        found = np.flatnonzero(np.asarray(compact.valid, dtype=bool) & search)
        fail_status[search] = STATUS_SEED_INVALID  # no response inside the image
        boundary = np.zeros(n, dtype=bool)
        for i in found:
            boundary[i] = _boundary(compact.peak_x[i], compact.peak_y[i], compact.response_bounds[i],
                                    rounded[i], half, sr, self.image_shape)
        fail_status[boundary] = STATUS_SEARCH_BOUNDARY
        peaks = found[~boundary[found]]
        gradients = np.where(has_start[:, None], starts[:, 2:6], 0.0)
        fit_ids, method = peaks, self.method
        if icgn and peaks.size:
            origin = rounded[peaks] - sr + np.column_stack((compact.peak_x[peaks], compact.peak_y[peaks]))
            ox, oy = origin[:, 0].astype(np.float64), origin[:, 1].astype(np.float64)
            initial = np.zeros((peaks.size, 6), dtype=np.float64)
            initial[:, [1, 2, 4, 5]] = gradients[peaks]
            result = self._refine(prepared, peaks, ox, oy, initial)
            # Added with worker 0.14.5: a refinement from a searched peak must
            # stay within 3 px of that peak along x and along y.
            mark_moved_from_start(result.status, result.p, initial)
            ok = self._usable(result)
            fail_status[peaks] = result.status
            fail_iterations[peaks] = result.iterations
            switched = (self._carryover_candidates(image, state, rounded, compact, peaks[ok],
                                                   result.zncc[ok], initial[ok], prepared,
                                                   int(np.count_nonzero(active)))
                        if self.carry_candidates and np.any(ok) else {})
            for j in np.flatnonzero(ok):
                i = int(peaks[j])
                x0j, y0j, p, zncc, status, iterations = switched.get(i, (
                    ox[j], oy[j], result.p[j], float(result.zncc[j]),
                    int(result.status[j]), int(result.iterations[j])))
                if i in solved and not zncc > solved[i][6]:
                    continue
                solved[i] = ((x0j + p[0]) - grid[i, 0], (y0j + p[3]) - grid[i, 1],
                             p[1], p[2], p[4], p[5], zncc, status, iterations, CARRY_FROM_SEARCH)
            fit_ids = np.asarray([i for i in peaks if int(i) not in solved], dtype=np.int64)
            if self.metadata["icgn_fallback"] != "parabola":
                fit_ids = fit_ids[:0]
            method = "parabola"
        if fit_ids.size:
            fits = self._peak_offsets(image, state, rounded, compact, fit_ids, method, corrected=False)
            for i in fit_ids:
                i = int(i)
                dx, dy = fits[i]
                sx0, sy0 = max(0, int(rounded[i, 0])-half-sr), max(0, int(rounded[i, 1])-half-sr)
                mx = int(compact.peak_x[i])-int(compact.response_bounds[i, 0])
                my = int(compact.peak_y[i])-int(compact.response_bounds[i, 2])
                cx, cy = sx0+(mx+dx)+half, sy0+(my+dy)+half
                tx, ty = centres[i]
                x, y = tx+(cx-round(tx)), ty+(cy-round(ty))
                if icgn:
                    ux, uy, vx, vy = gradients[i]
                    kind, status = CARRY_FALLBACK_FIT, int(fail_status[i])
                else:
                    ux = uy = vx = vy = 0.0
                    kind, status = CARRY_PEAK_FIT, STATUS_ACCEPTED_CONVERGED
                solved[i] = (x-tx, y-ty, ux, uy, vx, vy, float(compact.score[i]),
                             status, int(fail_iterations[i]), kind)
    rows[:, 12], rows[:, 13] = fail_status, fail_iterations
    for i, (u, v, ux, uy, vx, vy, zncc, status, iterations, kind) in solved.items():
        rows[i, 1:6] = 1, centres[i, 0] + u, centres[i, 1] + v, zncc, kind
        rows[i, 6:12] = u, v, ux, uy, vx, vy
        rows[i, 12:14] = status, iterations
    return rows, search_ms
