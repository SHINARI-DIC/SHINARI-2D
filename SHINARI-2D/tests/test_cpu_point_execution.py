"""State, failure and real-spawn checks for CPU point processes.

The slow cases start real workers and belong on a machine with sufficient RAM.
Ordinary cases inject executor failures without spawning or bypassing matching.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core import cpu_point_execution as execution
from src.core import cpu_point_policy as policy
from src.core.dic_engine import DICEngine, DICParameters
from src.core.global_motion import GlobalMotionTracker


def _reference():
    rng = np.random.default_rng(202610261)
    image = cv2.GaussianBlur(rng.normal(size=(190, 190)).astype(np.float32),
                             (0, 0), 1.2)
    return (120. + image * (20. / image.std())).astype(np.float32)


def _params(mode, *, gmc=False, interp="bspline5"):
    return DICParameters(
        subset_size=31, step_size=17, search_range=12,
        adaptive_reference=mode == "adaptive", update_reference=mode == "sequential",
        subpixel_method="icgn", icgn_interp=interp, icgn_fallback="nan",
        adaptive_update_threshold=.995, adaptive_max_fail=2,
        global_motion_comp=gmc, n_workers=2, use_gpu=False,
        extra={"intensity_mode": "native"},
    )


@pytest.fixture
def process_plan(monkeypatch):
    def select(params, **kwargs):
        return policy.CpuPointPlan(
            "processes", 2, "test_process_route", params.n_workers, 2,
            kwargs["frame_count"], kwargs["point_count"], 0, 0, 0)
    monkeypatch.setattr(policy, "plan_cpu_point_execution", select)


def _engine(params, reference, *, processes=False):
    engine = DICEngine(replace(params))
    if processes:
        engine.set_cpu_execution_context(frame_count=20, worker_limit=2)
    engine.set_reference_image(reference, (30, 30, 131, 131))
    return engine


def _same_results(left, right):
    for name in ("displacements", "correlation", "grid_x", "grid_y",
                 "exx", "eyy", "exy", "inplane_jacobian"):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))


def _same_state(left, right):
    for name in ("_poi", "_poi0", "_a_pos", "_a_template_offset", "_a_fail",
                 "_a_lost", "_sequential_lost", "_gm_material_coordinates",
                 "_gm_last_transform", "last_search_centres"):
        actual, expected = getattr(left, name), getattr(right, name)
        if expected is None:
            assert actual is None, name
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
    if left._a_tmpl is not None:
        for actual, expected in zip(left._a_tmpl, right._a_tmpl):
            np.testing.assert_array_equal(actual, expected)


class _FailedExecutor:
    workers = 2
    error = execution.CPUPointExecutionError

    def __init__(self, *args, **kwargs):
        self.closed = False

    def start(self):
        pass

    def match(self, mode, context):
        raise self.error("injected incomplete point batch")

    def close(self):
        self.closed = True

    @property
    def execution_record(self):
        return {"closed": self.closed, "completed_frames": 0}


@pytest.mark.parametrize("mode", ["adaptive", "sequential"])
def test_failed_point_batch_retries_without_advancing_gmc_twice(
        monkeypatch, process_plan, mode):
    monkeypatch.setattr(execution, "CPUPointExecutor", _FailedExecutor)
    reference = _reference()
    frame = cv2.warpAffine(reference, np.float32([[1, 0, .35], [0, 1, -.2]]),
                           reference.shape[::-1], flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT_101)
    params = _params(mode, gmc=True)
    expected = _engine(params, reference)
    actual = _engine(params, reference, processes=True)
    try:
        baseline = expected.process_frame(frame)
        calls = []
        original = GlobalMotionTracker.update

        def count_update(self, image):
            calls.append(id(self))
            return original(self, image)

        monkeypatch.setattr(GlobalMotionTracker, "update", count_update)
        result = actual.process_frame(frame)
        assert len(calls) == 1
        _same_results(result, baseline)
        _same_state(actual._backend, expected._backend)
        record = actual.execution_record["cpu_point_parallel"]
        assert record["actual_mode"] == "threads"
        assert record["actual_workers"] == 2
        assert record["fallback_reason"] == "worker_failed"
        assert actual.params.n_workers == 2
        # The failed process pool stays off for the remainder of the sequence.
        _same_results(actual.process_frame(frame), expected.process_frame(frame))
        assert actual._backend._cpu_point_executor is None
    finally:
        actual.close()
        expected.close()


def test_startup_failure_uses_threads_before_gmc_and_keeps_record(
        monkeypatch, process_plan):
    class StartupFailure(_FailedExecutor):
        def __init__(self, *args, **kwargs):
            raise OSError("spawn unavailable")

    monkeypatch.setattr(execution, "CPUPointExecutor", StartupFailure)
    reference = _reference()
    engine = _engine(_params("adaptive", gmc=True), reference, processes=True)
    calls = []
    original = GlobalMotionTracker.update

    def count_update(self, image):
        calls.append(id(self))
        return original(self, image)

    monkeypatch.setattr(GlobalMotionTracker, "update", count_update)
    try:
        result = engine.process_frame(reference)
        assert np.isfinite(result.displacements).all()
        assert len(calls) == 1
        assert engine.execution_record["cpu_point_parallel"]["fallback_reason"] == "startup_failed"
    finally:
        engine.close()
    assert engine.execution_record["cpu_point_parallel"]["actual_mode"] == "threads"


@pytest.mark.parametrize("mode", ["adaptive", "sequential"])
def test_cancelled_batch_does_not_apply_partial_points_and_requires_new_reference(
        monkeypatch, process_plan, mode):
    class CancelledExecutor(_FailedExecutor):
        error = execution.CPUPointCancelled

    monkeypatch.setattr(execution, "CPUPointExecutor", CancelledExecutor)
    reference = _reference()
    engine = _engine(_params(mode), reference, processes=True)
    control = _engine(_params(mode), reference)
    try:
        with pytest.raises(execution.CPUPointCancelled):
            engine.process_frame(reference)
        _same_state(engine._backend, control._backend)
        with pytest.raises(RuntimeError, match="参照画像"):
            engine.process_frame(reference)
        monkeypatch.setattr(execution, "CPUPointExecutor", _FailedExecutor)
        engine.set_reference_image(reference, (30, 30, 131, 131))
        _same_results(engine.process_frame(reference), control.process_frame(reference))
    finally:
        engine.close()
        control.close()


def test_omitted_context_preserves_existing_engine_contract(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A direct engine without sequence context chose a process plan")
    monkeypatch.setattr(policy, "plan_cpu_point_execution", forbidden)
    reference = _reference()
    engine = _engine(_params("adaptive"), reference)
    try:
        assert np.isfinite(engine.process_frame(reference).displacements).all()
        assert engine.execution_record == {}
    finally:
        engine.close()


@pytest.mark.parametrize("problem", ["missing_failure_row", "stale_frame", "wrong_shard"])
def test_executor_rejects_incomplete_or_misassigned_adaptive_results(monkeypatch, problem):
    executor = execution.CPUPointExecutor(2, 2)
    sent = []

    class Pipe:
        def send(self, request):
            sent.append(request)

    executor._pipes = [Pipe(), Pipe()]
    monkeypatch.setattr(executor, "start", lambda: None)
    monkeypatch.setattr(executor, "close", lambda: setattr(executor, "_closed", True))

    def respond(index, timeout):
        request = sent[index]
        response = {"token": request["token"], "point_ids": request["point_ids"],
                    "rows": [(index, None)], "compute_seconds": 0.}
        if index == 0:
            if problem == "missing_failure_row":
                response["rows"] = []
            elif problem == "stale_frame":
                response["token"] = (executor._analysis, -1, 1)
            else:
                response["point_ids"] = (1,)
        return response

    monkeypatch.setattr(executor, "_receive", respond)
    with pytest.raises(execution.CPUPointExecutionError):
        executor.match("adaptive", {"a_tmpl": [np.ones((3, 3)) for _ in range(2)]})
    assert executor._closed
    assert executor.execution_record["completed_frames"] == 0


def _continuous_frames():
    """Independent analytic texture; expected displacement is the chosen shift."""
    rng = np.random.default_rng(202610262)
    angle = rng.uniform(0, 2 * np.pi, 40)
    radius = rng.uniform(.025, .13, 40)
    frequencies = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    phases = rng.uniform(0, 2 * np.pi, 40)
    amplitudes = rng.uniform(.4, 1., 40)
    yy, xx = np.indices((190, 190), dtype=np.float64)
    for dx, dy in ((0., 0.), (.3, -.15), (.6, -.3), (1.05, .1)):
        value = np.full(xx.shape, 10000., dtype=np.float64)
        for frequency, phase, amplitude in zip(frequencies, phases, amplitudes):
            value += 5 * amplitude * np.cos(
                2 * np.pi * ((xx-dx) * frequency[0] + (yy-dy) * frequency[1]) + phase)
        yield value, np.array([dx, dy])


@pytest.mark.slow
@pytest.mark.parametrize("mode,interp,gmc", [
    ("adaptive", "bspline3", False), ("adaptive", "bspline5", True),
    ("sequential", "bspline3", True), ("sequential", "bspline5", False),
])
def test_real_spawn_keeps_known_motion_updates_loss_and_reference_reset(
        process_plan, mode, interp, gmc):
    frames = list(_continuous_frames())
    reference = frames[0][0]
    params = _params(mode, gmc=gmc, interp=interp)
    expected = _engine(params, reference)
    actual = _engine(params, reference, processes=True)
    updates = 0
    try:
        for frame, shift in frames[1:]:
            previous = list(actual._backend._a_tmpl or [])
            baseline = expected.process_frame(frame)
            result = actual.process_frame(frame)
            _same_results(result, baseline)
            _same_state(actual._backend, expected._backend)
            np.testing.assert_allclose(result.displacements,
                                       np.broadcast_to(shift, result.displacements.shape),
                                       atol=.025, rtol=0)
            updates += sum(old is not new for old, new in zip(
                previous, actual._backend._a_tmpl or []))
        if mode == "adaptive":
            assert updates > 0, "The series must replace actual adaptive templates"
        for frame in (np.zeros_like(reference), np.zeros_like(reference), frames[-1][0]):
            _same_results(actual.process_frame(frame), expected.process_frame(frame))
            _same_state(actual._backend, expected._backend)
        lost = (actual._backend._a_lost if mode == "adaptive"
                else actual._backend._sequential_lost)
        assert np.any(lost)
        old_analysis = actual._backend._cpu_point_executor._analysis
        # Reuse the same number of points on a different image: old template
        # generations must never match the new reference's initial generation.
        for engine in (actual, expected):
            engine.set_reference_image(frames[-1][0], (30, 30, 131, 131))
        _same_results(actual.process_frame(frames[-1][0]),
                      expected.process_frame(frames[-1][0]))
        _same_state(actual._backend, expected._backend)
        assert actual._backend._cpu_point_executor._analysis != old_analysis
        record = actual.execution_record["cpu_point_parallel"]
        assert record["actual_mode"] == "processes"
        assert len(record["worker_pids"]) == 2
        assert len(set(record["worker_pids"])) == 2
        assert all(item["opencv_threads"] == 1 for item in record["worker_native_threads"])
    finally:
        actual.close()
        expected.close()
    assert actual.execution_record["cpu_point_parallel"]["closed"]


@pytest.mark.slow
def test_real_worker_exit_retries_only_the_same_frame_points(process_plan):
    frames = list(_continuous_frames())
    reference = frames[0][0]
    params = _params("adaptive", gmc=True)
    actual = _engine(params, reference, processes=True)
    expected = _engine(params, reference)
    try:
        initial = list(actual._backend._a_tmpl)
        _same_results(actual.process_frame(frames[1][0]),
                      expected.process_frame(frames[1][0]))
        assert any(old is not new for old, new in zip(initial, actual._backend._a_tmpl))
        assert np.any(actual._backend._a_template_offset != 0.)
        child = actual._backend._cpu_point_executor._children[0]
        child.terminate()
        child.join(timeout=5.)
        assert not child.is_alive()
        _same_results(actual.process_frame(frames[2][0]),
                      expected.process_frame(frames[2][0]))
        _same_state(actual._backend, expected._backend)
        assert actual.execution_record["cpu_point_parallel"]["fallback_reason"] == "worker_failed"
    finally:
        actual.close()
        expected.close()


@pytest.mark.slow
def test_real_workers_stop_during_a_submitted_frame_and_restart_after_reference_reset(
        process_plan):
    import threading
    import psutil

    reference = cv2.resize(_reference(), (370, 370), interpolation=cv2.INTER_CUBIC)
    frame = cv2.warpAffine(reference, np.float32([[1, 0, .4], [0, 1, -.2]]),
                           reference.shape[::-1], flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT_101)
    params = replace(_params("adaptive"), step_size=8)
    actual = DICEngine(replace(params))
    control = DICEngine(replace(params))
    actual.set_cpu_execution_context(frame_count=20, worker_limit=2)
    roi = (30, 30, 311, 311)
    for engine in (actual, control):
        engine.set_reference_image(reference, roi)
    cancelled = threading.Event()
    timer = None
    submitted = []
    try:
        _same_results(actual.process_frame(reference), control.process_frame(reference))
        executor = actual._backend._cpu_point_executor
        workers = [psutil.Process(pid) for pid in executor.execution_record["worker_pids"]]
        assert all(worker.is_running() for worker in workers)

        class ObservedPipe:
            def __init__(self, pipe):
                self.pipe = pipe

            def send(self, request):
                nonlocal timer
                self.pipe.send(request)
                if request["operation"] == "frame":
                    submitted.append(request["token"])
                    if len(submitted) == executor.workers:
                        # Both real workers have received this substantial
                        # frame before the stop is raised during point work.
                        timer = threading.Timer(.01, cancelled.set)
                        timer.start()

            def poll(self, timeout):
                return self.pipe.poll(timeout)

            def recv(self):
                return self.pipe.recv()

            def close(self):
                self.pipe.close()

        executor._pipes = [ObservedPipe(pipe) for pipe in executor._pipes]
        actual.set_cancellation_check(cancelled.is_set)
        with pytest.raises(execution.CPUPointCancelled):
            actual.process_frame(frame)
        assert len(submitted) == 2 and cancelled.is_set()
        assert all(not worker.is_running() for worker in workers)
        _same_state(actual._backend, control._backend)
        with pytest.raises(RuntimeError, match="参照画像"):
            actual.process_frame(frame)
        actual.set_cancellation_check(None)
        for engine in (actual, control):
            engine.set_reference_image(frame, roi)
        _same_results(actual.process_frame(frame), control.process_frame(frame))
        _same_state(actual._backend, control._backend)
        assert actual.execution_record["cpu_point_parallel"]["completed_frames"] == 1
    finally:
        if timer is not None:
            timer.join(timeout=2.)
        actual.close()
        control.close()


@pytest.mark.parametrize("kind", ["cpu_stop", "ordinary_interruption"])
def test_gpu_sequence_converts_only_the_specific_cpu_point_cancellation(kind):
    from src.core.gpu_execution import _run_complete_sequence, GPUExecutionCancelledError

    error = (execution.CPUPointCancelled("stop") if kind == "cpu_stop"
             else InterruptedError("unrelated interruption"))

    class Engine:
        def set_reference_image(self, *args):
            pass

        def process_frame(self, frame):
            raise error

    expected = GPUExecutionCancelledError if kind == "cpu_stop" else InterruptedError
    with pytest.raises(expected) as raised:
        _run_complete_sequence(Engine(), np.ones((3, 3)), None,
                               lambda: iter([np.ones((3, 3))]), 1, None, None)
    if kind == "ordinary_interruption":
        assert raised.value is error
