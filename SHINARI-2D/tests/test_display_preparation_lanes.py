"""Several preparation lanes: identical bytes, priority, cancellation, pausing.

The real spawned children are used throughout. "Slow" frames are large
all-point corrections (a few hundred milliseconds each), "fast" frames the
small synthetic results of test_display_preparation_process.py, so ordering
assertions do not depend on fine timing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, fields
import os
import threading
import time

import numpy as np
import pytest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import DICResult, recompute_result_strain_measure
from src.gui import display_preparation as module
from src.gui.display_preparation import (
    DISPLAY_COMPONENTS, DisplayPreparationCancelled, DisplayPreparationError,
    DisplayPreparationService, LanePlan, lookahead_count, plan_display_lanes,
)
from src.gui.result_cache_queue import PriorityResultQueue, run_series
from tests.test_display_preparation_process import (
    POST, _result, _same_prepared, _same_result, _wait_until,
)


MIB = 1024 ** 2
THREE = LanePlan(lanes=3, speculative=2)
CORRECTION = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)
CORRECTION_SETTINGS = dict(correction_params=asdict(CORRECTION), step_size=5,
                           measure="green_lagrange", **POST)
STRAIN_SETTINGS = dict(measure="true", step=5, source_measure="engineering",
                       force_recompute=True, **POST)
SLOW = CorrectionParameters(enabled=True, mode="all_points", polyfit_window=2, polyfit_degree=2)
SLOW_SETTINGS = dict(correction_params=asdict(SLOW), step_size=5)


def _slow_result(index=0, n=500):
    """A frame whose all-point correction takes a few hundred milliseconds."""
    yy, xx = np.indices((n, n), dtype=np.float64)
    u = 0.01 * xx + 0.002 * yy + 0.001 * index
    v = -0.004 * yy
    return DICResult(displacements=np.stack((u, v), -1), correlation=np.ones((n, n)),
                     exx=np.zeros((n, n)), eyy=np.zeros((n, n)), exy=np.zeros((n, n)),
                     grid_x=xx * 5., grid_y=yy * 5., backend="slow")


def _same_bytes(prepared, other):
    for field in fields(DICResult):
        a, b = getattr(prepared.result, field.name), getattr(other.result, field.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape, field.name
            assert a.tobytes(order="C") == b.tobytes(order="C"), field.name
        else:
            assert a == b, field.name
    # Every component for identity, the stored ones for correction and strain
    # (checked against the operation by _same_prepared).
    assert set(prepared.components) == set(other.components)
    assert set(prepared.components) <= set(DISPLAY_COMPONENTS)
    for name in prepared.components:
        a, b = prepared.components[name], other.components[name]
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert a.tobytes(order="C") == b.tobytes(order="C"), name
    assert prepared.cache_key == other.cache_key


def _warm(service, timeout=30.0):
    service.warmup(all_lanes=True)
    _wait_until(lambda: service.statistics["lanes_ready"] == service.lane_count, timeout=timeout)


# ---------------------------------------------------------------- planning

@pytest.mark.parametrize("cores, available_mib, expected", [
    # One speculative lane per three physical cores (at most eight) plus the
    # reserve lane, then limited by memory: free memory less the 256 MiB
    # headroom and the display cache's default budget (a quarter of the free
    # memory), halved, over 164 MiB per lane.
    (24, 98304, (9, 8)),  # 8 speculative lanes + the reserve lane
    (24, 2048, (3, 2)),   # the memory rule is unchanged: 640 MiB covers 3 lanes
    (16, 8192, (6, 5)),   # 5 speculative lanes + the reserve lane
    (16, 4096, (6, 5)),   # (4096-256-1024)/2 = 1408 MiB covers 8 lanes: the CPU limits
    (16, 2048, (3, 2)),   # (2048-256-512)/2 = 640 MiB covers 3 lanes
    (16, 1536, (2, 1)),   # 448 MiB covers two lanes
    (16, 1024, (1, 1)),   # 256 MiB covers one lane
    (16, 512, (1, 1)),    # too little free memory: one lane serves everything
    (12, 8192, (5, 4)),
    (8, 8192, (3, 2)),
    (4, 8192, (2, 1)),
    (2, 8192, (2, 1)),
    (1, 8192, (1, 1)),    # no reserve lane without a second core
    (64, 65536, (9, 8)),  # capped at eight speculative lanes
])
def test_lane_plan_follows_cpu_and_free_memory(cores, available_mib, expected, monkeypatch):
    monkeypatch.delenv(module.LANE_COUNT_ENV, raising=False)
    plan = plan_display_lanes(physical_cores=cores, available_memory_bytes=available_mib * MIB)
    assert (plan.lanes, plan.speculative) == expected
    assert plan.reserve == plan.lanes - plan.speculative
    assert plan.lookahead == lookahead_count(plan.speculative)


def test_lane_plan_counts_the_display_cache_budget(monkeypatch):
    monkeypatch.delenv(module.LANE_COUNT_ENV, raising=False)
    from src.gui.display_cache_store import default_ram_budget_bytes
    # The default budget is the store's own rule (a quarter of free memory).
    assert (plan_display_lanes(16, 2048 * MIB)
            == plan_display_lanes(16, 2048 * MIB, store_budget_bytes=default_ram_budget_bytes(2048 * MIB)))
    # A user-chosen budget takes its place: 1 GiB of 2 GiB leaves 384 MiB
    # for lanes, 4 MiB leaves 894 MiB.
    assert plan_display_lanes(16, 2048 * MIB, store_budget_bytes=1024 * MIB) == LanePlan(2, 1)
    assert plan_display_lanes(16, 2048 * MIB, store_budget_bytes=4 * MIB) == LanePlan(5, 4)
    # A budget beyond the free memory leaves one lane, never zero.
    assert plan_display_lanes(16, 2048 * MIB, store_budget_bytes=8192 * MIB) == LanePlan(1, 1)


def test_lane_plan_override_and_lookahead(monkeypatch, tmp_path):
    monkeypatch.delenv(module.LANE_COUNT_ENV, raising=False)
    assert plan_display_lanes(16, 8192 * MIB, override=3) == LanePlan(3, 2)
    assert plan_display_lanes(16, 8192 * MIB, override="1") == LanePlan(1, 1)
    monkeypatch.setenv(module.LANE_COUNT_ENV, "2")
    assert plan_display_lanes(16, 512 * MIB) == LanePlan(2, 1)
    monkeypatch.setenv(module.LANE_COUNT_ENV, "not-a-number")
    assert plan_display_lanes(16, 8192 * MIB) == LanePlan(6, 5)
    assert LanePlan(5, 4).lookahead == 8
    assert LanePlan(3, 2).lookahead == 4
    assert LanePlan(1, 1).lookahead == 2
    assert LanePlan(2, 1).lookahead == 2
    with pytest.raises(ValueError):
        DisplayPreparationService(tmp_path / "invalid", lanes=LanePlan(2, 3))


# ---------------------------------------------------------- identical bytes

@pytest.mark.parametrize("operation, settings", [
    ("correction", CORRECTION_SETTINGS), ("strain", STRAIN_SETTINGS), ("identity", None)])
def test_three_lanes_prepare_the_same_bytes_as_one_lane(tmp_path, operation, settings):
    raw = [_result(i, affine=bool(i % 2)) for i in range(12)]
    originals = deepcopy(raw)
    expected = []
    for item in raw:
        if operation == "correction":
            expected.append(apply_correction_to_result(
                item, CORRECTION, 5, measure="green_lagrange", **POST))
        elif operation == "strain":
            expected.append(recompute_result_strain_measure(item, **STRAIN_SETTINGS))
        else:
            expected.append(item)
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        with DisplayPreparationService(tmp_path / "one", memory_budget_bytes=64 * MIB) as single:
            alone = [single.prepare(item, operation=operation, settings=settings,
                                    series_key="series", frame_index=i, frame_count=len(raw))
                     for i, item in enumerate(raw)]
        with DisplayPreparationService(tmp_path / "three", memory_budget_bytes=64 * MIB,
                                       lanes=THREE) as service:
            futures = [pool.submit(service.prepare, item, operation=operation, settings=settings,
                                   series_key="series", frame_index=i, frame_count=len(raw))
                       for i, item in enumerate(raw)]
            parallel = [future.result(timeout=60) for future in futures]
            stats = service.statistics
            assert stats["lane_count"] == 3 and stats["speculative_lanes"] == 2
            # Speculative requests used both speculative lanes, never the reserve.
            used = [lane for lane in stats["lanes"] if lane["requests_completed"]]
            assert len(used) == 2 and not any(lane["reserve"] for lane in used)
            assert stats["requests_completed"] == len(raw)
            pids = {lane["child_pid"] for lane in used}
            assert len(pids) == 2 and os.getpid() not in pids
        for first, second, reference, source, original in zip(alone, parallel, expected, raw, originals):
            _same_bytes(second, first)
            _same_prepared(second, reference, operation)
            _same_result(source, original)
    finally:
        pool.shutdown(wait=True)


# ------------------------------------------------------------- priority

def test_priority_request_completes_before_the_speculative_backlog(tmp_path):
    service = DisplayPreparationService(tmp_path / "priority", memory_budget_bytes=256 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=8)
    order, lock = [], threading.Lock()
    try:
        _warm(service)

        def speculative(index):
            value = service.prepare(_slow_result(index), operation="correction",
                                    settings=SLOW_SETTINGS, series_key="slow",
                                    frame_index=index, frame_count=6)
            with lock:
                order.append(("slow", index))
            return value

        futures = [pool.submit(speculative, index) for index in range(6)]
        _wait_until(lambda: service.statistics["active_lanes"] == 2
                    and service.statistics["requests_started"] == 2, timeout=30)
        started = time.monotonic()
        current = service.prepare(_result(3), series_key="display", priority=True)
        waited = time.monotonic() - started
        with lock:
            order.append(("display", 3))
        _same_prepared(current, _result(3))
        for future in futures:
            future.result(timeout=120)
        position = order.index(("display", 3))
        # At most the two frames already running could finish first; the
        # four queued speculative frames did not delay the display request.
        assert position <= 2, order
        stats = service.statistics
        reserve = [lane for lane in stats["lanes"] if lane["reserve"]]
        assert len(reserve) == 1 and reserve[0]["requests_completed"] == 1
        assert stats["child_starts"] == 3
        # The request ran at once on the idle reserve lane: no speculative
        # frame had to finish first.
        assert waited < 5.0
    finally:
        service.close()
        pool.shutdown(wait=True)


def test_queued_speculative_item_is_promoted_when_it_becomes_priority(tmp_path):
    service = DisplayPreparationService(tmp_path / "promote", memory_budget_bytes=256 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=8)
    promoted = threading.Event()
    order, lock = [], threading.Lock()
    try:
        _warm(service)

        def speculative(index, check=None):
            service.prepare(_slow_result(index), operation="correction",
                            settings=SLOW_SETTINGS, series_key="slow",
                            frame_index=index, frame_count=6, priority_check=check)
            with lock:
                order.append(index)

        futures = [pool.submit(speculative, index) for index in range(4)]
        _wait_until(lambda: service.statistics["requests_started"] == 2, timeout=30)
        futures.append(pool.submit(speculative, 5, promoted.is_set))
        _wait_until(lambda: len(service._pending) == 3)
        promoted.set()   # the viewer now waits for frame 5
        for future in futures:
            future.result(timeout=120)
        # Frame 5 was queued last but ran on the reserve lane as soon as it
        # was promoted, so it finished before the two still-queued frames.
        assert order.index(5) <= 2, order
        reserve = next(lane for lane in service.statistics["lanes"] if lane["reserve"])
        assert reserve["requests_completed"] == 1
    finally:
        promoted.set()
        service.close()
        pool.shutdown(wait=True)


# --------------------------------------------------- cancellation / faults

def test_cancelling_in_flight_requests_publishes_nothing_and_keeps_children(tmp_path):
    root = tmp_path / "cancel"
    service = DisplayPreparationService(root, memory_budget_bytes=256 * MIB, lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=8)
    cancel = threading.Event()
    try:
        _warm(service)
        retained = service.prepare(_result(), series_key="retained")
        retained_bytes = retained.components["e1"].tobytes()
        assert service.wait_persisted(timeout=30)
        records_before = set(root.glob("*.json"))
        futures = [pool.submit(service.prepare, _slow_result(index), operation="correction",
                               settings=SLOW_SETTINGS, series_key="slow", frame_index=index,
                               frame_count=5, is_cancelled=cancel.is_set) for index in range(4)]
        futures.append(pool.submit(service.prepare, _slow_result(4), operation="correction",
                                   settings=SLOW_SETTINGS, series_key="slow", frame_index=4,
                                   frame_count=5, is_cancelled=cancel.is_set, priority=True))
        _wait_until(lambda: service.statistics["active_lanes"] == 3, timeout=30)
        cancel.set()
        for future in futures:
            with pytest.raises(DisplayPreparationCancelled):
                future.result(timeout=60)
        stats = service.statistics
        assert all(lane["active_request_id"] is None for lane in stats["lanes"])
        assert service.wait_persisted(timeout=30)
        assert set(root.glob("*.json")) == records_before
        assert stats["requests_completed"] == 1
        assert stats["storage"]["ram_used_bytes"] == stats["storage"]["ram_allocated_bytes"]
        assert retained.components["e1"].tobytes() == retained_bytes
        # Abandoned in place: every child is still the one started by warmup.
        assert stats["child_starts"] == 3 and stats["lanes_ready"] == 3
        cancel.clear()
        again = [pool.submit(service.prepare, _result(index), series_key="again",
                             frame_index=index, frame_count=3) for index in range(3)]
        for index, future in enumerate(again):
            _same_prepared(future.result(timeout=60), _result(index))
        assert service.statistics["child_starts"] == 3
    finally:
        cancel.set()
        service.close()
        pool.shutdown(wait=True)


def test_one_lane_child_exit_leaves_other_lanes_correct_and_recovers(tmp_path):
    service = DisplayPreparationService(tmp_path / "exit", memory_budget_bytes=256 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        _warm(service)
        processes = service.worker_processes
        assert len(processes) == 3 and all(p is not None and p.is_alive() for p in processes)
        slow = [_slow_result(index) for index in range(2)]
        futures = [pool.submit(service.prepare, item, operation="correction",
                               settings=SLOW_SETTINGS, series_key="slow",
                               frame_index=index, frame_count=2)
                   for index, item in enumerate(slow)]
        _wait_until(lambda: service.statistics["active_lanes"] == 2
                    and all(lane["active_phase"] == "computing"
                            for lane in service.statistics["lanes"] if not lane["reserve"]),
                    timeout=30)
        lanes = service.statistics["lanes"]
        victim = next(lane for lane in lanes if lane["active_request_id"] is not None)
        victim_index = victim["index"]
        processes[victim_index].terminate()
        results = []
        for future in futures:
            try:
                results.append(future.result(timeout=120))
            except DisplayPreparationError as exc:
                results.append(exc)
        failures = [value for value in results if isinstance(value, Exception)]
        assert len(failures) == 1 and not isinstance(failures[0], DisplayPreparationCancelled)
        survivor = next(value for value in results if not isinstance(value, Exception))
        survivor_index = next(i for i, value in enumerate(results) if value is survivor)
        # The lane that lost its child starts another one on its next request.
        recovered = [pool.submit(service.prepare, _result(index), series_key="recover",
                                 frame_index=index, frame_count=4) for index in range(4)]
        for index, future in enumerate(recovered):
            _same_prepared(future.result(timeout=60), _result(index))
        stats = service.statistics
        assert stats["lanes"][victim_index]["child_starts"] == 2
        assert stats["child_starts"] == 4 and stats["lanes_ready"] == 3
        # The surviving lane's frame was published intact: the same content
        # and settings return it from the cache with identical bytes.
        again = service.prepare(slow[survivor_index], operation="correction",
                                settings=SLOW_SETTINGS, series_key="again")
        _same_bytes(again, survivor)
        assert service.statistics["cache_hits"] == 1
        assert not processes[victim_index].is_alive()
        assert service.worker_processes[victim_index].pid != processes[victim_index].pid
    finally:
        service.close()
        pool.shutdown(wait=True)
    assert all(not p.is_alive() for p in service.worker_processes if p is not None)


def test_close_stops_every_lane_and_keeps_views(tmp_path):
    service = DisplayPreparationService(tmp_path / "close", memory_budget_bytes=64 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        _warm(service)
        futures = [pool.submit(service.prepare, _result(index), series_key="held",
                               frame_index=index, frame_count=3) for index in range(3)]
        prepared = [future.result(timeout=60) for future in futures]
        processes = [p for p in service.worker_processes if p is not None]
        assert len(processes) == 3
        views = [np.asarray(item.components["e1"]).copy() for item in prepared]
        started = time.monotonic()
        service.close(wait=False)
        assert time.monotonic() - started < 0.5
        service.close()
        for process in processes:
            process.join(timeout=5)
            assert not process.is_alive()
        assert service.statistics["warmup_status"] == "closed"
        for item, view in zip(prepared, views):
            np.testing.assert_array_equal(np.asarray(item.components["e1"]), view)
        with pytest.raises(DisplayPreparationError):
            service.prepare(_result(9))
    finally:
        service.close()
        pool.shutdown(wait=True)


# ---------------------------------------------------------------- pausing

def test_paused_service_runs_only_priority_requests_on_one_lane(tmp_path):
    service = DisplayPreparationService(tmp_path / "paused", memory_budget_bytes=64 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        _warm(service)
        service.set_paused(True)
        background = [pool.submit(service.prepare, _result(index), series_key="background",
                                  frame_index=index, frame_count=3) for index in range(3)]
        _wait_until(lambda: len(service._pending) == 3)
        time.sleep(0.3)
        assert service.statistics["requests_started"] == 0
        current = service.prepare(_result(7), series_key="display", priority=True)
        _same_prepared(current, _result(7))
        stats = service.statistics
        assert stats["requests_started"] == stats["requests_completed"] == 1
        assert all(not future.done() for future in background)
        service.set_paused(False)
        for index, future in enumerate(background):
            _same_prepared(future.result(timeout=60), _result(index))
        assert service.statistics["child_starts"] == 3
    finally:
        service.set_paused(False)
        service.close()
        pool.shutdown(wait=True)


# ------------------------------------------------- startup and first request

def _medium_result(index=0):
    """A frame like the author's data (about 19,500 points) with outliers and gaps."""
    shape = (89, 219)
    rng = np.random.default_rng(index)
    yy, xx = np.indices(shape, dtype=np.float64)
    x, y = 20 + 4 * xx, 30 + 4 * yy
    u = .02 * x + .005 * y + rng.standard_normal(shape) * .02
    v = -.004 * x - .012 * y + rng.standard_normal(shape) * .02
    outliers = rng.random(shape) < .02
    u[outliers] += 4
    missing = rng.random(shape) < .005
    u[missing] = v[missing] = np.nan
    zero = np.zeros(shape)
    return DICResult(displacements=np.stack((u, v), -1), correlation=np.full(shape, .9),
                     exx=zero, eyy=zero.copy(), exy=zero.copy(),
                     grid_x=x + np.where(np.isfinite(u), u, 0),
                     grid_y=y + np.where(np.isfinite(v), v, 0), backend="medium")


def test_warmup_starts_the_first_speculative_and_reserve_lanes_only(tmp_path):
    service = DisplayPreparationService(tmp_path / "warm-set", memory_budget_bytes=64 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        service.warmup()
        _wait_until(lambda: service.statistics["lanes_ready"] == 2, timeout=30)
        time.sleep(0.3)
        lanes = service.statistics["lanes"]
        # The lanes a first display request and its lookahead use start at
        # once; the other speculative lane waits for its first request, so
        # a project load is not joined by every child.
        assert [lane["child_ready"] for lane in lanes] == [True, False, True]
        assert lanes[1]["child_pid"] is None and lanes[1]["warmup_status"] == "idle"
        # One speculative request at a time goes to the ready lane; the cold
        # lane does not start a child for it.
        for index in range(3):
            _same_prepared(service.prepare(_result(index), series_key="single", frame_index=index,
                                           frame_count=3), _result(index))
        stats = service.statistics
        assert stats["lanes"][0]["requests_completed"] == 3
        assert stats["lanes"][1]["child_pid"] is None and stats["child_starts"] == 2
        # Two at once: the ready lane is busy, so the cold lane starts its child.
        futures = [pool.submit(service.prepare, _slow_result(index), operation="correction",
                               settings=SLOW_SETTINGS, series_key="slow", frame_index=index,
                               frame_count=2) for index in range(2)]
        for future in futures:
            future.result(timeout=60)
        stats = service.statistics
        assert stats["lanes_ready"] == 3 and stats["child_starts"] == 3
        assert stats["lanes"][1]["child_starts"] == 1
        assert stats["lanes"][1]["requests_completed"] == 1
        service.warmup(all_lanes=True)      # already ready: nothing restarts
        time.sleep(0.2)
        assert service.statistics["child_starts"] == 3
    finally:
        service.close()
        pool.shutdown(wait=True)


def test_warmed_child_serves_its_first_request_without_first_call_cost(tmp_path):
    # The correction path imports SciPy on its first call (hundreds of
    # milliseconds). A warmed child has done that during startup, so the
    # first display request costs about as much as the later ones.
    service = DisplayPreparationService(tmp_path / "first-request", memory_budget_bytes=256 * MIB)
    try:
        _warm(service)
        frames = [_medium_result(index) for index in range(5)]
        timings = []
        for index, frame in enumerate(frames):
            started = time.perf_counter()
            prepared = service.prepare(frame, operation="correction", settings=CORRECTION_SETTINGS,
                                       series_key="first", frame_index=index,
                                       frame_count=len(frames), priority=True)
            timings.append(time.perf_counter() - started)
            _same_prepared(prepared, apply_correction_to_result(
                frame, CORRECTION, 5, measure="green_lagrange", **POST), "correction")
        later = sorted(timings[1:])[len(timings[1:]) // 2]
        assert timings[0] < 0.12 + 2 * later, f"first request {timings[0]:.3f}s, later {later:.3f}s"
    finally:
        service.close()


def test_warm_child_numerics_runs_both_operations_and_imports_scipy():
    import sys
    module._warm_child_numerics()
    assert "src.core.correlation_rematch" in sys.modules and "scipy.ndimage" in sys.modules
    # The synthetic frame has outliers that the correction replaces, so the
    # warm-up exercises the replacement path, not only the detection.
    raw = module._warmup_result()
    corrected = apply_correction_to_result(raw, CorrectionParameters(enabled=True), 5)
    assert np.isfinite(corrected.u[4, 5]) and corrected.u[4, 5] != raw.u[4, 5]
    assert np.isfinite(corrected.v[7, 3]) and corrected.v[7, 3] != raw.v[7, 3]


# ---------------------------------------------------------- promotion wake

def test_display_token_on_a_held_item_wakes_the_service():
    woken = []
    results = [object() for _ in range(3)]
    queue = PriorityResultQueue(results, hold_series_for_display=False,
                                on_promoted=lambda: woken.append(True))
    held = queue.take()
    queue.request(results[2], ("frame", 2))      # not held: no wake needed
    assert woken == []
    queue.request(held, ("frame", 0))            # held by a taker: wake
    assert woken == [True]
    queue.request(held, ("frame", 0))            # already promoted: once is enough
    assert woken == [True]
    queue.put(held, "value")
    assert queue.completed_token(held) == ("frame", 0)


def test_series_queue_wakes_the_service_on_promotion():
    from src.gui.display_cache_ui import series_queue
    calls = []

    class Service:
        lane_count = 3
        speculative_lanes = 2

        def notify_promotion(self):
            calls.append(True)

    results = [object(), object()]
    queue = series_queue(results, Service())
    held = queue.take()
    queue.request(held, "token")
    assert calls == [True]
    assert series_queue(results, None).take() is results[0]


def test_promoted_request_starts_on_the_reserve_lane_at_once(tmp_path, monkeypatch):
    # Idle lanes re-read the queue every LANE_IDLE_WAIT_S unless woken. With a
    # long interval only an explicit wake lets the promoted request start.
    monkeypatch.setattr(module, "LANE_IDLE_WAIT_S", 2.0)
    service = DisplayPreparationService(tmp_path / "promote-wake", memory_budget_bytes=256 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=4)
    promoted = threading.Event()
    try:
        _warm(service)
        futures = [pool.submit(service.prepare, _slow_result(index, n=1000), operation="correction",
                               settings=SLOW_SETTINGS, series_key="slow", frame_index=index,
                               frame_count=3) for index in range(2)]
        _wait_until(lambda: service.statistics["active_lanes"] == 2, timeout=30)
        futures.append(pool.submit(service.prepare, _result(7), series_key="display",
                                   priority_check=promoted.is_set))
        _wait_until(lambda: len(service._pending) == 1)
        time.sleep(0.1)
        assert service.statistics["requests_started"] == 2
        promoted.set()
        service.notify_promotion()
        _wait_until(lambda: service.statistics["requests_started"] == 3, timeout=0.5)
        _same_prepared(futures[2].result(timeout=30), _result(7))
        reserve = next(lane for lane in service.statistics["lanes"] if lane["reserve"])
        assert reserve["requests_completed"] == 1
        for future in futures[:2]:
            future.result(timeout=60)
    finally:
        promoted.set()
        service.close()
        pool.shutdown(wait=True)


# --------------------------------------------- closing while a frame settles

def test_close_interrupts_the_wait_for_an_abandoned_frame(tmp_path):
    # A cancelled request lets its child finish the frame. Closing must not
    # wait for that: the child is stopped and close() returns at once.
    service = DisplayPreparationService(tmp_path / "abandon-close", memory_budget_bytes=256 * MIB)
    pool = ThreadPoolExecutor(max_workers=1)
    cancel = threading.Event()
    try:
        _warm(service)
        future = pool.submit(service.prepare, _slow_result(0, n=1500), operation="correction",
                             settings=SLOW_SETTINGS, series_key="slow", is_cancelled=cancel.is_set)
        _wait_until(lambda: service.statistics["active_phase"] == "computing", timeout=30)
        time.sleep(0.3)
        cancel.set()
        _wait_until(lambda: service.statistics["active_phase"] == "settling", timeout=5)
        process = service.worker_process
        assert process is not None and process.is_alive()
        time.sleep(0.15)
        started = time.monotonic()
        service.close()
        elapsed = time.monotonic() - started
        assert elapsed < 0.75, f"close() blocked for {elapsed:.2f}s"
        with pytest.raises(DisplayPreparationCancelled):
            future.result(timeout=5)
        process.join(timeout=5)
        assert not process.is_alive()
        assert service.statistics["warmup_status"] == "closed"
    finally:
        cancel.set()
        service.close()
        pool.shutdown(wait=True)


def test_discard_in_flight_stops_children_and_fails_queued_requests(tmp_path):
    service = DisplayPreparationService(tmp_path / "discard", memory_budget_bytes=256 * MIB,
                                        lanes=THREE)
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        _warm(service)
        processes = service.worker_processes
        futures = [pool.submit(service.prepare, _slow_result(index, n=1500), operation="correction",
                               settings=SLOW_SETTINGS, series_key="slow", frame_index=index,
                               frame_count=3) for index in range(3)]
        _wait_until(lambda: service.statistics["active_lanes"] == 2
                    and len(service._pending) == 1, timeout=30)
        time.sleep(0.3)
        started = time.monotonic()
        service.discard_in_flight()
        for future in futures:
            with pytest.raises(DisplayPreparationCancelled):
                future.result(timeout=5)
        assert time.monotonic() - started < 1.0
        stats = service.statistics
        assert stats["requests_completed"] == 0
        assert all(lane["active_request_id"] is None for lane in stats["lanes"])
        # The two children computing a frame were stopped; the reserve lane's
        # child was idle and is kept. The service is still usable.
        assert [lane["child_ready"] for lane in stats["lanes"]] == [False, False, True]
        assert not processes[0].is_alive() and not processes[1].is_alive()
        assert processes[2].is_alive()
        again = [pool.submit(service.prepare, _result(index), series_key="again",
                             frame_index=index, frame_count=2) for index in range(2)]
        for index, future in enumerate(again):
            _same_prepared(future.result(timeout=60), _result(index))
        assert service.statistics["child_starts"] >= 4
    finally:
        service.close()
        pool.shutdown(wait=True)


# ------------------------------------------------------------ series queue

def test_series_takers_compute_each_item_once_and_deliver_tokens():
    results = [object() for _ in range(40)]
    queue = PriorityResultQueue(results, hold_series_for_display=False)
    queue.prioritize_neighborhood(results[20])
    computed, lock = [], threading.Lock()
    tokens = []
    stop = threading.Event()

    def compute(item):
        with lock:
            computed.append(item)
        time.sleep(0.002)
        return ("value", id(item))

    def on_item(item, count):
        token = queue.completed_token(item)
        if token is not None:
            tokens.append((item, token))

    pending_at_request = []

    def viewer():
        for index in (30, 5, 35, 12):
            # A request for a frame that is still unprepared (queued or
            # already being computed) carries its token to completion; the
            # viewer reads a completed frame directly instead.
            if queue.request(results[index], ("frame", index)):
                pending_at_request.append(index)
            queue.set_lookahead(results[index + 1:index + 4])
            time.sleep(0.01)
            queue.resume(background=True)

    thread = threading.Thread(target=viewer)
    thread.start()
    error = run_series(queue, compute, stop=stop.is_set, on_item=on_item,
                       concurrency=3, priority_taker=True)
    thread.join()
    assert error is None
    assert len(computed) == len(results) == len({id(item) for item in computed})
    assert queue.completed_count == 40 and queue.in_progress_count == 0
    assert queue.completed() == [("value", id(item)) for item in results]
    assert pending_at_request and 30 in pending_at_request
    assert {index for item, (_, index) in tokens} == set(pending_at_request)
    assert queue.lookahead() == []


def test_series_takers_stop_after_the_first_error_and_report_it_once():
    results = [object() for _ in range(20)]
    queue = PriorityResultQueue(results, hold_series_for_display=False)
    seen = []

    def compute(item):
        if len(seen) == 3:
            raise RuntimeError("one lane failed")
        seen.append(item)
        time.sleep(0.005)
        return item

    error = run_series(queue, compute, stop=lambda: False, on_item=lambda *_: None,
                       concurrency=3, priority_taker=True)
    assert isinstance(error, RuntimeError) and str(error) == "one lane failed"
    assert queue.completed_count < len(results) and queue.in_progress_count <= 3


def test_single_lane_queue_keeps_the_original_hold_semantics():
    results = [object() for _ in range(4)]
    queue = PriorityResultQueue(results)
    first = queue.take()
    queue.request(results[2], "token")
    queue.put(first, "0")
    assert queue.take() is results[2]
    queue.put(results[2], "2")
    assert queue.completed_token(results[2]) == "token"
    # Awaiting presentation: nothing may be taken until the viewer resumes.
    stop = [False]
    taken = []
    thread = threading.Thread(target=lambda: taken.append(queue.take(lambda: stop[0])))
    thread.start()
    time.sleep(0.1)
    assert not taken
    queue.resume(background=True)
    thread.join(2)
    assert taken and taken[0] is results[1]


def test_lookahead_extras_keep_a_worker_alive_and_are_bounded():
    series = [object() for _ in range(2)]
    queue = PriorityResultQueue(series, hold_series_for_display=False, max_extras=4)
    for item in series:
        queue.put(item, "done")
    extras = [object() for _ in range(6)]
    queue.set_lookahead(extras)
    assert queue.lookahead() == extras[:4]
    taken = [queue.take() for _ in range(4)]
    assert taken == extras[:4]
    for item in taken:
        queue.put(item, ("extra", id(item)))
    assert all(queue.get(item) == ("extra", id(item)) for item in taken)
    queue.put(extras[5], "fifth")
    assert queue.get(extras[0]) is None   # evicted: bounded extras
    assert queue.get(extras[5]) == "fifth"
    assert queue.take() is None            # drained, nothing awaited


def _reached(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.001)
    return True


def _series_with_lookahead_after_display(late):
    """One item ``a`` with one general and one display-only taker.

    The display-only taker computes the displayed ``a``; the display is then
    released while that taker is held in ``idle`` (outside the queue lock).
    ``b``, outside the series, is queued by set_lookahead() while the general
    taker still waits (``late=False``) or after it has left take() for good
    (``late=True``). Returns whether run_series returned within the limit.
    """
    limit = 10.0   # far above the milliseconds each step needs on an idle PC
    a, b = object(), object()
    general_ended = threading.Event()

    class Queue(PriorityResultQueue):
        def take(self, cancelled=None, idle=None, *, priority_only=False):
            item = super().take(cancelled, idle, priority_only=priority_only)
            if item is None and not priority_only:
                general_ended.set()   # concurrency=1: the calling thread's loop ends
            return item

    queue = Queue([a])
    stop = threading.Event()
    hold, held, release = threading.Event(), threading.Event(), threading.Event()
    computed, outcome = [], {}

    def compute(item):
        computed.append(item)
        return ("value", id(item))

    def idle():
        if threading.current_thread().name.endswith("-display") and hold.is_set():
            hold.clear()
            held.set()
            release.wait(limit)

    def worker():
        outcome["error"] = run_series(queue, compute, stop=stop.is_set,
                                      on_item=lambda *_: None, concurrency=1,
                                      priority_taker=True, idle=idle, name="late")

    thread = threading.Thread(target=worker, daemon=True)
    # Requested before the series starts, so the display-only taker (which
    # run_series lets enter take() first) computes ``a``. A request made
    # after the start could come when the general taker has already
    # computed ``a`` and the series has ended.
    queue.request(a, "token")
    thread.start()
    try:
        assert _reached(lambda: queue.get(a) is not None, limit)
        if not late:
            queue.set_lookahead([b])
        hold.set()
        assert held.wait(limit)
        queue.resume(background=True)
        if late:
            assert general_ended.wait(limit)
            queue.set_lookahead([b])
        release.set()
        thread.join(limit)
        return not thread.is_alive(), outcome, computed, queue, a, b
    finally:
        # Never leave a stuck series behind, whatever failed above.
        stop.set()
        release.set()
        queue.wake()
        thread.join(limit)


def test_lookahead_after_the_last_general_taker_does_not_keep_the_series_alive():
    returned, outcome, computed, queue, a, b = _series_with_lookahead_after_display(late=True)
    assert returned, "run_series still waits for an extra nobody can compute"
    assert outcome["error"] is None
    assert computed == [a]
    assert queue.get(b) is None
    assert queue.lookahead() == []


def test_lookahead_while_a_general_taker_is_alive_is_computed():
    returned, outcome, computed, queue, a, b = _series_with_lookahead_after_display(late=False)
    assert returned and outcome["error"] is None
    assert computed == [a, b]
    assert queue.get(b) == ("value", id(b))
    assert queue.lookahead() == []


def test_ended_extras_are_dropped_and_displays_are_still_served():
    a, b = object(), object()
    early, pending, late = object(), object(), object()
    queue = PriorityResultQueue([a, b])
    queue.set_lookahead([early])
    assert queue.take() is early
    queue.put(early, "early")
    queue.set_lookahead([pending])
    queue.end_extras()
    assert queue.lookahead() == []          # queued extras are dropped
    queue.set_lookahead([b, late])
    assert queue.lookahead() == [b]         # series items are still preferred
    queue.set_lookahead([late])
    assert queue.lookahead() == []          # later extras are not accepted
    queue.request(a, "token")
    deadline = time.monotonic() + 2.0
    assert queue.take(lambda: time.monotonic() > deadline, priority_only=True) is a
    queue.put(a, "a")
    assert queue.completed_token(a) == "token"
    assert queue.get(early) == "early"      # computed before: still available
    assert queue.get(pending) is None and queue.get(late) is None
