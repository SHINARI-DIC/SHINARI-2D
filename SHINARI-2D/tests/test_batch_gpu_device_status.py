"""Batch device decisions and row feedback with CPU results and GPU stubs."""

from copy import deepcopy
from concurrent.futures import Future
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from src import i18n
from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters, DICResult
from src.core.io_handler import ProjectFile
from src.gui import batch_panel as bp


DATA_KEYS = ("low_texture_frame", "gpu_capacity", "gpu_memory", "gpu_busy")
FAILURE_KEYS = ("gpu_runtime_mismatch", "gpu_start_failed", "gpu_failed_midrun")


@pytest.fixture(autouse=True)
def japanese(monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", "ja")


def _params():
    return DICParameters(
        method="TplMatch", subset_size=21, search_range=12,
        update_reference=False,
        extra={"gpu_execution": {"schema_version": 1, "mode": "auto",
                                 "numerical_mode": "fast", "fused_threads": 512}},
    )


def _result():
    values = np.zeros((1, 1), dtype=np.float32)
    return DICResult(
        displacements=np.zeros((1, 1, 2), dtype=np.float32),
        correlation=np.ones_like(values), exx=values.copy(), eyy=values.copy(),
        exy=values.copy(), grid_x=values.copy(), grid_y=values.copy(),
    )


def _plan(key=""):
    details = {"subset_size": 21, "search_range": 12, "max_search_range": 5} if key == "geometry" else {}
    return ge.GPUExecutionPlan(
        requested_mode="auto", backend="cpu" if key else "gpu",
        reason=ge.gpu_reason_text(key, details) if key else "",
        reason_key=key, reason_detail=details, frame_count=1,
        reason_code="unsupported_settings" if key else "gpu_preflight_ready",
    )


def _meta(key=""):
    detail = {"frame": 1} if key in ("low_texture_frame", "gpu_failed_midrun") else {}
    return {
        "schema_version": 1, "planned_backend": "gpu",
        "actual_backend": "cpu" if key else "gpu", "cpu_fallback": bool(key),
        "plan_reason": "", "plan_reason_key": "", "plan_reason_detail": {},
        "fallback_reason_key": key, "fallback_reason_detail": detail,
        "fallback_reason": ge.gpu_reason_text(key, detail) if key else "",
    }


def _jobs(tmp_path):
    jobs = []
    for index in range(3):
        path = tmp_path / f"sequence_{index}"
        path.mkdir()
        jobs.append(bp.BatchJob(path=path, fps=30.0, start_frame=0, end_frame=2,
                                step=1, n_source_frames=2))
    return jobs


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_runtime_probe_timeout_stops_batch_before_any_job_starts(
    app, monkeypatch, tmp_path, mode,
):
    params = _params()
    params.extra["gpu_execution"].update(mode=mode, auto_min_point_frames=0)
    worker = bp.BatchAnalysisThread(
        _jobs(tmp_path), params, tmp_path / "saved", max_workers=2,
        export_strain=False, export_displacement=False,
    )
    monkeypatch.setattr(worker, "_schedule_reference_for_job",
                        lambda _job: np.zeros((64, 64), np.uint8))
    monkeypatch.setattr(ge, "_runtime_candidates", lambda _root: [Path(sys.executable)])
    checks = []

    def timed_out(_params, *, is_cancelled=None):
        assert callable(is_cancelled) and is_cancelled() is False
        checks.append(True)
        return ge.GPUPreflightStatus(
            False, ge.gpu_reason_body("gpu_probe_timeout", {}),
            reason_key="gpu_probe_timeout",
        )

    monkeypatch.setattr(ge, "probe_gpu_runtime", timed_out)
    monkeypatch.setattr(worker, "_run_serial", lambda: pytest.fail("CPU/GPU job was started"))
    monkeypatch.setattr(worker, "_run_parallel", lambda: pytest.fail("CPU jobs were started"))
    started, errors, completed = [], [], []
    worker.job_started.connect(lambda *args: started.append(args))
    worker.job_error.connect(lambda *args: errors.append(args))
    worker.all_finished.connect(lambda *args: completed.append(args))
    worker.run()
    assert checks == [True]
    assert started == []
    assert len(errors) == 3
    assert all(ge.gpu_reason_body("gpu_probe_timeout", {}) in message for _, message in errors)
    assert completed == [(0, 3)]
    assert not (tmp_path / "saved").exists()


def _serial_run(monkeypatch, tmp_path, metas, *, plan_keys=("", "", ""), raise_first=False, max_workers=1):
    frames = np.arange(1024, dtype=np.uint8).reshape(32, 32)

    class Loader:
        def total_frames(self):
            return 2

        def frames(self):
            return iter((frames, frames.copy()))

    cpu_calls, cpu_closed, planned, executed, events, errors = [], [], [], [], [], []

    class Engine:
        def __init__(self, params):
            cpu_calls.append(params)

        def set_reference_image(self, reference, roi=None):
            assert reference.shape == frames.shape

        def process_frame(self, frame):
            return _result()

        def close(self):
            cpu_closed.append(True)

    worker = bp.BatchAnalysisThread(
        _jobs(tmp_path), _params(), tmp_path / "saved", max_workers=max_workers,
        export_strain=False, export_displacement=False,
    )
    worker._execution_preview_plan = _plan()
    monkeypatch.setattr(bp, "_prepare_batch_imaging_sources", lambda path, *_a, **_k: (path, None))
    monkeypatch.setattr(bp.ImageLoader, "from_folder", lambda *_a, **_k: Loader())
    monkeypatch.setattr(bp, "maybe_estimate_static_layer", lambda *_a, **_k: None)
    monkeypatch.setattr(bp, "_aggregate_progressive_diagnostics", lambda _r: {})
    monkeypatch.setattr(bp, "_build_confidence_temporal_cache", lambda *_a, **_k: (None, None, ""))
    monkeypatch.setattr("src.core.static_layer.apply_ghost_cell_repair", lambda *_a, **_k: None)
    monkeypatch.setattr(bp, "DICEngine", Engine)

    def plan(*args, **kwargs):
        choice = _plan(plan_keys[len(planned)])
        planned.append((args, kwargs, choice))
        return choice

    def execute(params, reference, roi, factory, count, **kwargs):
        index = len(executed)
        executed.append(kwargs["prevalidated_plan"])
        assert len(list(factory())) == count == 1
        if raise_first and index == 0:
            raise ge.GPUExecutionError("injected CPU retry failure", execution_meta=metas[index])
        return SimpleNamespace(results=[_result()], execution_meta=deepcopy(metas[index]))

    monkeypatch.setattr(ge, "plan_gpu_execution", plan)
    monkeypatch.setattr(ge, "execute_frame_sequence", execute)
    worker.execution_plan_ready.connect(lambda *args: events.append(("plan", args)))
    worker.job_started.connect(lambda *args: events.append(("started", args)))
    worker.job_device.connect(lambda *args: events.append(("device", args)))
    worker.job_warning.connect(lambda *args: events.append(("warning", args)))
    worker.job_finished.connect(lambda *args: events.append(("finished", args)))
    worker.job_error.connect(lambda *args: errors.append(args))
    worker._run_serial()
    saved = {args[0]: ProjectFile.load(args[1]).preset["gpu_execution_meta"]
             for kind, args in events if kind == "finished"}
    assert len(cpu_closed) == len(cpu_calls)
    return SimpleNamespace(worker=worker, planned=planned, executed=executed,
                           cpu_calls=cpu_calls, events=events, errors=errors, saved=saved)


@pytest.mark.parametrize("key", DATA_KEYS)
def test_data_related_fallback_does_not_demote_later_jobs(app, monkeypatch, tmp_path, key):
    run = _serial_run(monkeypatch, tmp_path, [_meta(key), _meta(), _meta()])
    assert run.errors == []
    assert len(run.planned) == len(run.executed) == 3
    assert all(plan.backend == "gpu" for plan in run.executed)
    assert all(kwargs["prevalidated_gpu_plan"] is run.worker._execution_preview_plan
               for _args, kwargs, _plan_value in run.planned)
    assert not run.cpu_calls
    assert [run.saved[i]["actual_backend"] for i in range(3)] == ["cpu", "gpu", "gpu"]


@pytest.mark.parametrize("key", FAILURE_KEYS)
def test_device_failure_demotes_later_jobs(app, monkeypatch, tmp_path, key):
    run = _serial_run(monkeypatch, tmp_path, [_meta(key)])
    assert run.errors == []
    assert len(run.planned) == len(run.executed) == 1
    assert len(run.cpu_calls) == 2
    for index in (1, 2):
        saved = run.saved[index]
        assert saved["actual_backend"] == "cpu"
        assert saved["plan_reason_key"] == "batch_gpu_failure"
        assert saved["reason_code"] == "batch_gpu_failure_cpu_replan"
        assert saved["plan_reason"] == ge.gpu_reason_text("batch_gpu_failure", {})
        assert saved["plan_reason_detail"] == {}
        assert saved["capability_key"] == "parabola"


def test_job_device_signal(app, monkeypatch, tmp_path):
    run = _serial_run(monkeypatch, tmp_path, [_meta(), _meta("low_texture_frame")],
                      plan_keys=("", "", "geometry"))
    assert run.errors == []
    devices = [args for kind, args in run.events if kind == "device"]
    assert devices == [
        (0, "gpu", "", ""),
        (1, "cpu", "low_texture_frame", _meta("low_texture_frame")["fallback_reason"]),
        (2, "cpu", "geometry", _plan("geometry").reason),
    ]
    assert [args[0] for kind, args in run.events if kind == "warning"] == [1]
    for device in devices:
        assert run.events.index(("device", device)) < next(
            i for i, (kind, args) in enumerate(run.events)
            if kind == "finished" and args[0] == device[0])


@pytest.fixture
def panel(app, monkeypatch, tmp_path):
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(bp.QMessageBox, kind, lambda *_a, **_k: None)
    value = bp.BatchAnalysisPanel(params_provider=_params)
    value._jobs = _jobs(tmp_path)
    for job in value._jobs:
        value._append_row(job)
    value._row_map = [0, 1, 2]
    try:
        yield value
    finally:
        # Close while message-box patches still exist; no QThread was started.
        assert value._thread is None
        value.close()
        value.deleteLater()


def test_row_tooltips(panel):
    reason = _meta("low_texture_frame")["fallback_reason"]
    geometry = _plan("geometry").reason
    warning = "追加の注意"
    for args in ((0, "gpu", "", ""), (1, "cpu", "low_texture_frame", reason),
                 (2, "cpu", "geometry", geometry)):
        panel._on_job_device(*args)
        if args[0] == 1:
            panel._on_job_warning(1, warning)
            assert panel._table.item(1, bp._COL_STATUS).toolTip() == "計算装置: CPU\n" + reason + "\n" + warning
        panel._on_job_finished(args[0], "saved.dicproj")
    assert panel._table.item(0, bp._COL_STATUS).toolTip() == "計算装置: GPU"
    assert panel._table.item(1, bp._COL_STATUS).text() == "保存完了（注意あり）"
    assert panel._table.item(1, bp._COL_STATUS).toolTip() == "計算装置: CPU\n" + reason + "\n" + warning
    assert panel._table.item(2, bp._COL_STATUS).text() == "保存完了"
    assert panel._table.item(2, bp._COL_STATUS).toolTip() == "計算装置: CPU\n" + geometry
    assert panel._job_status_tooltip(99, warning) == warning


def test_overall_status_shows_the_device(panel):
    for count, gpu, suffix in ((1, True, "（計算装置: GPU）"), (4, False, "（計算装置: CPU）"), (1, False, "（計算装置: CPU）")):
        panel._on_execution_plan_ready(count, gpu, "r")
        assert panel._lbl_status.text().endswith(suffix)
        assert panel._lbl_status.toolTip() == "r"


@pytest.mark.parametrize("key", DATA_KEYS + FAILURE_KEYS)
def test_retry_exception_demotes_only_device_failures(app, monkeypatch, tmp_path, key):
    run = _serial_run(monkeypatch, tmp_path, [_meta(key), _meta(), _meta()], raise_first=True)
    assert len(run.errors) == 1 and run.errors[0][0] == 0
    assert set(run.saved) == {1, 2}
    failure = key in FAILURE_KEYS
    assert len(run.planned) == (1 if failure else 3)
    assert len(run.cpu_calls) == (2 if failure else 0)
    assert [run.saved[i]["actual_backend"] for i in (1, 2)] == (["cpu", "cpu"] if failure else ["gpu", "gpu"])


def test_parallel_cpu_jobs_emit_preview_reason_before_finished(app, monkeypatch, tmp_path):
    # This device-signal contract requires the mocked outer pool to start.
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "4")
    monkeypatch.setattr("src.core.hardware.available_memory_bytes", lambda: 8 * 1024 ** 3)
    submissions, events = [], []

    class Manager:
        def Queue(self):
            return queue.Queue()

        def Event(self):
            return threading.Event()

        def shutdown(self):
            pass

    class Executor:
        def __init__(self, max_workers):
            assert max_workers == 2

        def submit(self, function, *args, **kwargs):
            submissions.append((args, kwargs))
            future = Future()
            future.set_result({"status": "ok", "project_dir": "saved.dicproj", "n_frames": 1, "expected_frames": 1})
            return future

        def shutdown(self, **kwargs):
            assert kwargs == {"wait": True, "cancel_futures": True}

    worker = bp.BatchAnalysisThread(_jobs(tmp_path), _params(), tmp_path / "saved", max_workers=2)
    worker._execution_preview_plan = _plan("geometry")
    monkeypatch.setattr(bp.multiprocessing, "Manager", Manager)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", Executor)
    worker.job_device.connect(lambda *args: events.append(("device", args)))
    worker.job_finished.connect(lambda *args: events.append(("finished", args)))
    worker._run_parallel()
    assert len(submissions) == 3
    for args, _kwargs in submissions:
        parent = args[12]
        assert parent["reason_key"] == "geometry"
        assert parent["reason_detail"] == _plan("geometry").reason_detail
    for index in range(3):
        device = ("device", (index, "cpu", "geometry", _plan("geometry").reason))
        finished = ("finished", (index, "saved.dicproj"))
        assert events.count(device) == 1
        assert events.index(device) < events.index(finished)
    assert worker._terminal_summary == (3, 3)


@pytest.mark.parametrize("workers,gpu", [(1, True), (4, False), (1, False)])
def test_overall_device_survives_started_and_finished_slots(panel, workers, gpu):
    device = "GPU" if gpu else "CPU"
    suffix = f"（計算装置: {device}）"
    panel._on_execution_plan_ready(workers, gpu, "initial reason")
    panel._on_job_started(0)
    if workers >= 2:
        assert panel._lbl_status.text() == "並列実行中 (0/3 完了)..." + suffix
    else:
        assert panel._lbl_status.text() == "[1/3] sequence_0" + suffix
    assert panel._lbl_status.toolTip() == "initial reason"
    panel._on_job_finished(0, "saved.dicproj")
    assert panel._lbl_status.text() == "完了 1/3" + suffix
    assert panel._completed_count == 1
    assert panel._table.item(0, bp._COL_STATUS).text() == "保存完了"
    # A real failure changes the remaining schedule: the display follows it.
    panel._on_execution_plan_ready(2, False, "CPU replan reason")
    panel._on_job_started(1)
    assert panel._lbl_status.text() == "並列実行中 (1/3 完了)...（計算装置: CPU）"
    assert panel._lbl_status.toolTip() == "CPU replan reason"
    assert panel._completed_count == 1


def test_direct_job_status_without_a_plan_keeps_existing_text(panel):
    panel._on_job_started(0)
    assert panel._lbl_status.text() == "[1/3] sequence_0"
    panel._on_job_finished(0, "saved.dicproj")
    assert panel._lbl_status.text() == "完了 1/3"


@pytest.mark.parametrize("workers,failure_index", [(1, 0), (2, 1)])
def test_serial_cpu_replan_notifies_device_before_next_job(panel, monkeypatch, tmp_path, workers, failure_index):
    run_path = tmp_path / "serial_replan"
    run_path.mkdir()
    metas = [_meta() for _ in range(failure_index)] + [_meta("gpu_failed_midrun")]
    run = _serial_run(monkeypatch, run_path, metas, max_workers=workers)
    reason = ge.gpu_reason_text("batch_gpu_failure", {})
    plan_event = ("plan", (1, False, reason))
    assert [event for event in run.events if event[0] == "plan"] == [plan_event]
    assert run.events.index(plan_event) < run.events.index(("started", (failure_index + 1,)))
    assert run.errors == []
    assert len(run.planned) == len(run.executed) == failure_index + 1
    assert len(run.cpu_calls) == 2 - failure_index
    assert run.worker._terminal_summary == (3, 3)
    assert set(run.saved) == {0, 1, 2}
    for index in range(failure_index + 1, 3):
        assert run.saved[index]["actual_backend"] == "cpu"
        assert run.saved[index]["plan_reason_key"] == "batch_gpu_failure"
        assert run.saved[index]["reason_code"] == "batch_gpu_failure_cpu_replan"
    # Replay the actual worker signal ordering, rather than injecting a replan.
    panel._on_execution_plan_ready(1, True, "initial GPU plan")
    for kind, args in run.events:
        if kind == "plan":
            panel._on_execution_plan_ready(*args)
        elif kind == "started":
            panel._on_job_started(*args)
            if args[0] > failure_index:
                assert panel._lbl_status.text().endswith("（計算装置: CPU）")
                assert panel._lbl_status.toolTip() == reason
        elif kind == "device":
            panel._on_job_device(*args)
        elif kind == "warning":
            panel._on_job_warning(*args)
        elif kind == "finished":
            panel._on_job_finished(*args)
    assert panel._completed_count == 3
    assert panel._lbl_status.text() == "完了 3/3（計算装置: CPU）"


@pytest.mark.parametrize("raise_first", [False, True])
def test_real_constant_subset_refusal_keeps_later_jobs_on_gpu(
    app, monkeypatch, tmp_path, raise_first,
):
    from src.gpu.worker_client import GPUWorkerExecutionError

    # Use the real classifier: a direct invented reason key would pass the old
    # code because its unknown-key kind is empty, masking the missing mapping.
    error = GPUWorkerExecutionError(
        "private worker diagnostic", worker_error_code="constant_template_roundoff")
    key, detail = ge._fallback_reason(error, 0)
    meta = _meta()
    meta.update(actual_backend="cpu", cpu_fallback=True,
                fallback_reason_key=key, fallback_reason_detail=detail,
                fallback_reason=ge.gpu_reason_text(key, detail))
    run = _serial_run(monkeypatch, tmp_path, [meta, _meta(), _meta()],
                      raise_first=raise_first)
    assert len(run.errors) == int(raise_first)
    assert len(run.planned) == len(run.executed) == 3
    assert all(plan.backend == "gpu" for plan in run.executed)
    assert not run.cpu_calls
    assert [run.saved[i]["actual_backend"] for i in (1, 2)] == ["gpu", "gpu"]
    assert all(kwargs["prevalidated_gpu_plan"] is run.worker._execution_preview_plan
               for _args, kwargs, _plan in run.planned)
    assert not any("残りはCPU" in str(args) for kind, args in run.events)
    if not raise_first:
        assert run.saved[0]["actual_backend"] == "cpu"
        assert run.saved[0]["fallback_reason_key"] == "constant_template_roundoff"
