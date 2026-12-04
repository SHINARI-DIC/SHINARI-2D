"""A failed process attempt is discarded; data/save/cancel failures are not retried."""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import queue
import threading

import cv2
import numpy as np
import pytest

from src.core import parallel_batch
from src.core.dic_engine import DICParameters
from src.gui import batch_panel as bp
from tests.test_batch_frame_processes import (
    assert_same_value, budget, sequence, write_source, run_job,
)
from tests.test_global_motion_batch_progress import (
    recorded_routes, _worker, _result,
)


@pytest.fixture(autouse=True)
def bounded_runtime(monkeypatch):
    previous_threads = cv2.getNumThreads()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "2")
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(previous_threads)


def same_results(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert vars(a).keys() == vars(b).keys()
        for name, left in vars(a).items():
            assert_same_value(left, getattr(b, name), name)


def broken_chunks(monkeypatch, error, prefix=(), on_failure=lambda: None):
    calls = []
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)

    def chunks(_ref, _roi, _params, frames, **kwargs):
        calls.append(1)
        kwargs["plan_cb"]({"mode": "process", "planned_workers": 2,
                           "requested_workers": 2, "fallback_to_sequential": False})
        if prefix:
            yield 0, [next(iter(frames))], list(prefix)
        on_failure()
        raise error

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", chunks)
    return calls


@pytest.mark.parametrize("prefix_count", [0, 1])
@pytest.mark.parametrize("failure_type", [BrokenProcessPool, OSError, RuntimeError])
def test_frame_pool_retry_discards_prefix_and_matches_every_result_field(
    tmp_path, monkeypatch, prefix_count, failure_type,
):
    source = write_source(tmp_path)
    loader = bp.ImageLoader.from_folder(str(source), start=0, end=4, step=1)
    params = DICParameters(subset_size=15, step_size=16, search_range=5, n_workers=1)
    results, plans, progress, statuses = [], [], [], []
    try:
        ref, initial, start_at = bp._prepare_batch_reference(loader, None, input_mode="legacy_uint8")
        baseline = list(bp._iter_cpu_batch_results(
            ref, None, params, initial, expected=3, start_at=1, job_start=0,
            job_step=1, source=source, is_cancelled=lambda: False,
            budget={**budget(), "frame_workers": 1}))
        ref, initial, start_at = bp._prepare_batch_reference(loader, None, input_mode="legacy_uint8")
        calls = broken_chunks(monkeypatch, failure_type("injected process failure"),
                              prefix=[baseline[0]] if prefix_count else [])
        real_frames = bp.iter_analysis_frames
        reopens = []

        def reopen(*args):
            reopens.append(args)
            return real_frames(*args)

        monkeypatch.setattr(bp, "iter_analysis_frames", reopen)
        bp._collect_cpu_batch_results(
            ref, None, params, initial, results=results,
            progress_cb=lambda n, reset: progress.append((n, reset)),
            retry_status_cb=statuses.append, expected=3, start_at=start_at,
            job_start=0, job_step=1, source=source, is_cancelled=lambda: False,
            budget=budget(), plan_cb=plans.append, loader=loader)
    finally:
        loader.close()
    same_results(results, baseline)
    assert len(calls) == len(reopens) == len(statuses) == 1
    assert (0, True) in progress
    assert progress[-3:] == [(1, False), (2, False), (3, False)]
    assert plans[-1]["planned_workers"] == 1
    assert plans[-1]["reduction_reason"] == "pool_failed"
    assert plans[-1]["fallback_to_sequential"] is True
    assert plans[-1]["attempted_frame_plan"]["discarded_frames"] == prefix_count
    assert plans[-1]["attempted_frame_plan"]["failure_type"] == failure_type.__name__


@pytest.mark.parametrize("failure_type", [OSError, RuntimeError, ValueError, MemoryError, InterruptedError])
def test_input_exceptions_keep_their_identity_in_a_process_plan(monkeypatch, failure_type):
    ref, frames = sequence()
    failure = failure_type("input failed")
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)

    def broken_input():
        yield frames[0]
        raise failure

    def consume(_ref, _roi, _params, input_frames, **kwargs):
        kwargs["plan_cb"]({"mode": "process", "planned_workers": 2})
        list(input_frames)
        yield 0, [], []

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", consume)
    with pytest.raises(failure_type) as caught:
        list(bp._iter_cpu_batch_results(ref, None, DICParameters(), broken_input(),
            expected=3, start_at=1, job_start=0, job_step=1, source=Path("input"),
            is_cancelled=lambda: False, budget=budget(), _classify_pool_failures=True))
    assert caught.value is failure


def test_input_error_precedes_a_pool_cleanup_error(monkeypatch):
    ref, _frames = sequence()
    failure = OSError("source read failed")
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)

    def broken_input():
        raise failure
        yield

    def consume(_ref, _roi, _params, input_frames, **kwargs):
        kwargs["plan_cb"]({"mode": "process", "planned_workers": 2})
        try:
            list(input_frames)
        except OSError:
            raise BrokenProcessPool("cleanup also failed")
        yield 0, [], []

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", consume)
    with pytest.raises(OSError) as caught:
        list(bp._iter_cpu_batch_results(ref, None, DICParameters(), broken_input(),
            expected=3, start_at=1, job_start=0, job_step=1, source=Path("input"),
            is_cancelled=lambda: False, budget=budget(), _classify_pool_failures=True))
    assert caught.value is failure


@pytest.mark.parametrize("kind", ["dimension", "count", "plan_callback", "sequential_engine"])
def test_validation_callbacks_and_memory_demoted_engine_do_not_become_pool_failures(monkeypatch, kind):
    ref, frames = sequence()
    failure = RuntimeError("callback/engine failed")
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)

    def chunks(_ref, _roi, _params, input_frames, **kwargs):
        kwargs["plan_cb"]({"mode": "sequential" if kind == "sequential_engine" else "process",
                           "planned_workers": 1 if kind == "sequential_engine" else 2})
        if kind == "sequential_engine":
            raise failure
        list(input_frames)
        yield 0, [], []

    def plan(_value):
        if kind == "plan_callback":
            raise failure

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", chunks)
    inputs = [np.zeros((4, 4), np.uint8)] if kind == "dimension" else frames
    with pytest.raises(Exception) as caught:
        list(bp._iter_cpu_batch_results(ref, None, DICParameters(), iter(inputs),
            expected=2 if kind == "count" else 3, start_at=1,
            job_start=0, job_step=1, source=Path("input"),
            is_cancelled=lambda: False, budget=budget(), plan_cb=plan,
            _classify_pool_failures=True))
    assert not isinstance(caught.value, bp._BatchFramePoolFailure)
    if kind in {"dimension", "count"}:
        assert isinstance(caught.value, (bp._BatchInputValidationError, bp._BatchAnalysisError))
    else:
        assert caught.value is failure


@pytest.mark.parametrize("during", ["cancel", "reread", "serial_engine"])
def test_retry_does_not_repeat_after_cancel_input_or_sequential_failure(tmp_path, monkeypatch, during):
    source = write_source(tmp_path)
    loader = bp.ImageLoader.from_folder(str(source), start=0, end=4, step=1)
    ref, initial, start_at = bp._prepare_batch_reference(loader, None, input_mode="legacy_uint8")
    stop = threading.Event()
    results, progress, statuses = [], [], []
    calls = broken_chunks(monkeypatch, BrokenProcessPool("process stopped"),
                          prefix=[object()], on_failure=stop.set if during == "cancel" else lambda: None)
    reads = []
    actual_frames = bp.iter_analysis_frames

    def reread(*args):
        reads.append(1)
        if during == "reread":
            raise OSError("reread failed")
        return actual_frames(*args)

    class FailingEngine:
        def __init__(self, params):
            pass
        def set_reference_image(self, *_args, **_kwargs):
            pass
        def process_frame(self, *_args, **_kwargs):
            raise RuntimeError("sequential engine failed")
        def close(self):
            pass

    monkeypatch.setattr(bp, "iter_analysis_frames", reread)
    expected_error = {"cancel": InterruptedError, "reread": OSError, "serial_engine": RuntimeError}[during]
    try:
        with pytest.raises(expected_error):
            bp._collect_cpu_batch_results(ref, None, DICParameters(), initial,
                results=results, progress_cb=lambda n, reset: progress.append((n, reset)),
                retry_status_cb=statuses.append, expected=3, start_at=start_at,
                job_start=0, job_step=1, source=source, is_cancelled=stop.is_set,
                budget=budget(), plan_cb=lambda _: None, loader=loader,
                engine_factory=FailingEngine)
    finally:
        loader.close()
    assert len(calls) == 1 and results == []
    assert progress[-1] == (0, True)
    assert len(reads) == (0 if during == "cancel" else 1)
    assert len(statuses) == (0 if during == "cancel" else 1)


@pytest.mark.parametrize("gmc", [False, True])
def test_gui_caller_restarts_from_input_and_keeps_progress_without_counting_prefix(
    app, tmp_path, monkeypatch, recorded_routes, gmc,
):
    _source, state = recorded_routes
    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_k: budget())
    calls = broken_chunks(monkeypatch, BrokenProcessPool("frame pool"), prefix=[_result(99)])
    worker = _worker(tmp_path, gmc)
    saves, progress, statuses, errors = [], [], [], []
    real_save = bp.ProjectFile.save

    def capture(*args, **kwargs):
        saves.append(kwargs)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", capture)
    worker.job_progress.connect(lambda _i, pct: progress.append(pct))
    worker.job_status.connect(lambda _i, text: statuses.append(text))
    worker.job_error.connect(lambda _i, text: errors.append(text))
    worker._run_serial()
    assert not errors and worker._terminal_summary == (1, 1)
    assert len(calls) == len(saves) == len(statuses) == 1
    assert [r.u[0, 0] for r in saves[0]["results"]] == [1, 2, 3]
    assert [value for value, _transform in state["process"]] == [1, 2, 3]
    assert worker._processed_frames_by_job[0] == 3
    assert progress == sorted(progress) and progress[-1] == 100
    meta = saves[0]["preset"]["gpu_execution_meta"]["cpu_frame_parallel"]
    assert meta["fallback_to_sequential"] is True and meta["planned_workers"] == 1
    assert len(state["prep_calls"]) == (2 if gmc else 0)


def test_save_failure_is_not_retried_after_frame_recovery(tmp_path, monkeypatch):
    source = write_source(tmp_path)
    calls = broken_chunks(monkeypatch, BrokenProcessPool("frame pool"))
    saves = []

    def fail_save(*args, **kwargs):
        saves.append(1)
        raise OSError("save failed")

    monkeypatch.setattr(bp.ProjectFile, "save", fail_save)
    outcome = run_job(source, tmp_path / "out")
    assert outcome["status"] == "failed"
    assert len(calls) == len(saves) == 1
    assert not list((tmp_path / "out").rglob("*.dicproj"))


@pytest.mark.parametrize("gmc", [False, True])
def test_child_caller_retries_once_and_transports_status_and_real_counts(
    app, tmp_path, monkeypatch, recorded_routes, gmc,
):
    source, state = recorded_routes
    calls = broken_chunks(monkeypatch, OSError("worker startup failed"), prefix=[_result(99)])
    owner = _worker(tmp_path, gmc)
    q = queue.Queue()
    outcome = bp._run_one_job_in_subprocess(
        {"path": str(source), "n_source_frames": 4, "start_frame": 0,
         "end_frame": 4, "step": 1, "fps": 20., "output_basename": "child"},
        bp._params_to_picklable_dict(owner._params), str(tmp_path / "out"), None,
        False, False, None, 1, progress_queue=q, cpu_budget=budget())
    assert outcome["status"] == "ok", outcome["message"]
    assert outcome["n_frames"] == outcome["expected_frames"] == 3
    assert len(calls) == 1
    assert [value for value, _transform in state["process"]] == [1, 2, 3]
    progress, statuses = [], []
    owner.job_progress.connect(lambda _i, pct: progress.append(pct))
    owner.job_status.connect(lambda _i, text: statuses.append(text))
    owner._drain_progress(q)
    assert len(statuses) == 1
    assert progress == sorted(progress) and progress[-1] == 99
    assert owner._processed_frames_by_job[0] == 3
    assert len(state["prep_calls"]) == (2 if gmc else 0)


def outer_fixture(app, tmp_path, monkeypatch, outcomes, *, stop_on_shutdown=False,
                  phase=None, late_progress=()):
    events, statuses, errors = [], [], []
    progress_q = queue.Queue()
    worker = bp.BatchAnalysisThread([
        bp.BatchJob(tmp_path / f"source{i}", fps=20., start_frame=0,
                    end_frame=4, step=1, n_source_frames=4)
        for i in range(len(outcomes))], DICParameters(), tmp_path / "out",
        max_workers=2, export_strain=False, export_displacement=False)
    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_k: {**budget(), "concurrent_jobs": 2})

    class Manager:
        def Queue(self): return progress_q
        def Event(self): return threading.Event()
        def shutdown(self): events.append(("manager_shutdown", None))

    class Pool:
        def __init__(self, **_kwargs):
            if phase == "startup": raise OSError("startup resources unavailable")
            self.index = 0
        def submit(self, *_args, **_kwargs):
            if phase == "submit" and self.index == 1:
                raise OSError("submit resources unavailable")
            result = outcomes[self.index]
            self.index += 1
            future = Future()
            if isinstance(result, Exception): future.set_exception(result)
            else: future.set_result(result)
            return future
        def shutdown(self, **_kwargs):
            events.append(("shutdown", None))
            for payload in late_progress:
                progress_q.put(payload)
            if stop_on_shutdown: worker.stop()

    monkeypatch.setattr(bp.multiprocessing, "Manager", Manager)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(bp, "wait", lambda pending, **_k: (set(pending), set()))
    monkeypatch.setattr(worker, "_run_serial", lambda **kw: events.append(("serial", kw)))
    worker.job_finished.connect(lambda i, _p: events.append(("finished", i)))
    worker.job_error.connect(lambda i, text: errors.append((i, text)))
    worker.job_status.connect(lambda i, text: statuses.append((i, text)))
    return worker, events, statuses, errors


@pytest.mark.parametrize("stop", [False, True])
def test_outer_broken_pool_retries_only_unfinished_after_shutdown(app, tmp_path, monkeypatch, stop):
    outcomes = [dict(status="ok", project_dir="first.dicproj", n_frames=3, expected_frames=3),
                BrokenProcessPool("child died"),
                dict(status="failed", project_dir="", message="input failed", n_frames=0)]
    worker, events, _statuses, errors = outer_fixture(
        app, tmp_path, monkeypatch, outcomes, stop_on_shutdown=stop,
        late_progress=[(1, 66, 2, 3)])
    worker._report_job_progress(1, 2, 3)
    worker._run_parallel()
    assert worker._processed_frames_by_job[1] == 0
    assert worker._display_percent_by_job[1] == 66
    assert events.count(("finished", 0)) == 1
    retry = [kw for name, kw in events if name == "serial"]
    if stop:
        assert retry == [] and worker._terminal_summary == (1, 3)
        assert worker._terminal_processed_frames == 3
        assert sorted(i for i, _ in errors) == [1, 2]
    else:
        assert len(retry) == 1
        assert retry[0]["job_indices"] == [1] and retry[0]["initial_success"] == 1
        assert retry[0]["force_sequential_job_indices"] == {1}
        assert retry[0].get("force_sequential_cpu", False) is False
        assert events.index(("shutdown", None)) < events.index(("serial", retry[0]))
        assert events.index(("manager_shutdown", None)) < events.index(("serial", retry[0]))
        assert [i for i, _ in errors] == [2]


@pytest.mark.parametrize("gmc", [False, True])
def test_outer_recovery_uses_no_frame_pool_and_keeps_its_previous_display(
    app, tmp_path, monkeypatch, recorded_routes, gmc,
):
    _source, state = recorded_routes
    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_k: budget())
    calls = broken_chunks(monkeypatch, AssertionError("a second pool must not start"))
    worker = _worker(tmp_path, gmc)
    worker._display_percent_by_job[0] = 80
    worker._processed_frames_by_job[0] = 0
    progress, statuses, errors = [], [], []
    worker.job_progress.connect(lambda _i, pct: progress.append(pct))
    worker.job_status.connect(lambda _i, text: statuses.append(text))
    worker.job_error.connect(lambda _i, text: errors.append(text))
    worker._run_serial(force_sequential_cpu=True)
    assert not calls and not errors and worker._terminal_summary == (1, 1)
    assert len(statuses) == 1
    assert progress == sorted(progress) and min(progress) >= 80 and progress[-1] == 100
    assert worker._processed_frames_by_job[0] == 3
    assert [value for value, _transform in state["process"]] == [1, 2, 3]
    assert len(state["prep_calls"]) == (1 if gmc else 0)


@pytest.mark.parametrize("phase", ["startup", "submit"])
def test_outer_startup_and_submit_os_failures_keep_existing_fallback(app, tmp_path, monkeypatch, phase):
    outcomes = [dict(status="ok", project_dir="first.dicproj", n_frames=3), {}, {}]
    worker, events, _statuses, errors = outer_fixture(app, tmp_path, monkeypatch, outcomes, phase=phase)
    worker._run_parallel()
    retry = [kw for name, kw in events if name == "serial"]
    assert len(retry) == 1 and errors == []
    assert retry[0]["job_indices"] == ([0, 1, 2] if phase == "startup" else [1, 2])
    assert retry[0]["initial_success"] == (0 if phase == "startup" else 1)
    assert retry[0].get("force_sequential_cpu", False) is False
    assert set(retry[0].get("force_sequential_job_indices", ())) == set()


def test_unacknowledged_saved_output_is_not_overwritten_or_called_success(app, tmp_path, monkeypatch):
    worker, events, _statuses, errors = outer_fixture(
        app, tmp_path, monkeypatch, [BrokenProcessPool("lost result"),
                                    dict(status="failed", message="input failed")],
        late_progress=[(0, 66, 2, 3)])
    path = bp._compute_dicproj_path(worker._save_root, worker._output_basenames[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"existing unacknowledged output")
    worker._run_parallel()
    assert not [kw for name, kw in events if name == "serial"]
    assert worker._terminal_summary == (0, 2)
    assert worker._terminal_processed_frames == 0
    assert path.read_bytes() == b"existing unacknowledged output"
    assert sorted(i for i, _ in errors) == [0, 1]


def test_ordinary_future_failure_is_not_retried(app, tmp_path, monkeypatch):
    worker, events, _statuses, errors = outer_fixture(
        app, tmp_path, monkeypatch, [RuntimeError("ordinary task failure"),
                                    dict(status="failed", message="input failed")])
    worker._run_parallel()
    assert not [kw for name, kw in events if name == "serial"]
    assert worker._terminal_summary == (0, 2)
    assert sorted(i for i, _ in errors) == [0, 1]


def test_child_retry_queue_resets_actual_count_but_keeps_display_percent(app, tmp_path):
    worker = _worker(tmp_path, gmc=False)
    progress, statuses = [], []
    worker.job_progress.connect(lambda _i, pct: progress.append(pct))
    worker.job_status.connect(lambda _i, text: statuses.append(text))
    worker._report_job_progress(0, 2, 3)
    q = queue.Queue()
    q.put(("job_status", 0, "retrying"))
    q.put((0, 66, 0, 3, True))
    q.put((0, 66, 1, 3, False))
    worker._drain_progress(q)
    assert statuses == ["retrying"]
    assert progress == [66, 66, 66]
    assert worker._processed_frames_by_job[0] == 1



@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("phase", ["startup", "submit"])
def test_unstarted_job_pool_notice_does_not_claim_a_restart(
        app, tmp_path, monkeypatch, language, phase):
    from src import i18n

    monkeypatch.setattr(i18n, "_LANG", language)
    outcomes = [dict(status="ok", project_dir="first.dicproj", n_frames=3), {}, {}]
    worker, events, _statuses, errors = outer_fixture(
        app, tmp_path, monkeypatch, outcomes, phase=phase)
    notices = []
    worker.execution_plan_ready.connect(lambda *_a: notices.append(_a))
    worker._run_parallel()
    assert errors == []
    assert notices[-1] == (1, False, i18n.tr(
        "並列処理を開始できないため、未開始の入力を1件ずつ解析します。"))
    fallback = [kw for name, kw in events if name == "serial"]
    assert len(fallback) == 1
    assert fallback[0]["job_indices"] == ([0, 1, 2] if phase == "startup" else [1, 2])
    # Frame scheduling is covered by test_batch_unstarted_frame_parallel.py.
