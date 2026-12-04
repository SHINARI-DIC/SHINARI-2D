"""Regression tests for cross-feature and cancellation safety in batch DIC."""

from __future__ import annotations

import os
import queue
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.core.dic_engine import DICParameters
from src.gui.batch_panel import (
    BatchAnalysisPanel,
    BatchAnalysisThread,
    BatchJob,
    _COL_STATUS,
    _build_dicproj_preset,
)


@pytest.fixture
def parallel_job_resources(monkeypatch):
    """Keep outer-pool lifecycle tests independent of host CPU/free RAM."""
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "4")
    monkeypatch.setattr("src.core.hardware.available_memory_bytes", lambda: 8 * 1024 ** 3)




@pytest.fixture(autouse=True)
def _restore_process_runtime_settings():
    """Restore settings changed by worker helpers and CLI signal registration."""
    import cv2
    import os
    import signal
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

class _PanelThreadStub:
    def __init__(self, *, running: bool = True, wait_result: bool = True) -> None:
        self.running = running
        self.wait_result = wait_result
        self.stop_calls = 0
        self.wait_calls: list[int] = []

    def isRunning(self) -> bool:
        return self.running

    def stop(self) -> None:
        self.stop_calls += 1

    def wait(self, timeout_ms: int) -> bool:
        self.wait_calls.append(timeout_ms)
        return self.wait_result


def test_busy_provider_refuses_new_batch_before_job_validation(app, monkeypatch):
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        busy_provider=lambda: True,
    )

    # The external busy check runs before validation of an empty job list.
    panel._toggle_batch()

    assert len(messages) == 1
    assert "処理中" in messages[0][0]
    assert "別の処理" in messages[0][1]
    assert panel._thread is None
    panel.deleteLater()


def test_parameter_provider_value_error_refuses_batch_before_job_or_output_work(
    app, monkeypatch,
):
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.warning",
        lambda _parent, title, message: messages.append((title, message)),
    )

    def invalid_params() -> DICParameters:
        raise ValueError("progressive subset mismatch")

    panel = BatchAnalysisPanel(params_provider=invalid_params)
    panel._toggle_batch()

    from src.gui.user_errors import GENERAL, user_error_message
    from src.i18n import tr

    # No file is involved, so the message is about the settings.
    assert messages == [(
        tr("解析設定エラー"),
        user_error_message(ValueError("progressive subset mismatch"), context=GENERAL),
    )]
    assert "progressive subset mismatch" not in messages[0][1]
    assert panel._thread is None
    panel.deleteLater()


def test_preset_provider_failure_refuses_batch_with_actionable_message(
    app, monkeypatch, tmp_path,
):
    """Reject a failed settings provider before creating batch output."""
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.warning",
        lambda _parent, title, message: messages.append((title, message)),
    )

    def broken_preset_provider():
        raise RuntimeError(r"secret failure at C:\private\preset.json")

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        preset_provider=broken_preset_provider,
    )
    job = BatchJob(
        path=tmp_path / "input.avi",
        fps=30.0,
        start_frame=0,
        end_frame=2,
        step=1,
        n_source_frames=2,
    )
    panel._jobs = [job]
    panel._table.setRowCount(1)
    panel._edit_output.setText(str(tmp_path / "output"))
    panel._edit_csv.clear()
    monkeypatch.setattr(panel, "_row_to_job", lambda _row: job)

    panel._toggle_batch()

    expected = (
        "一括解析へ現在の補正・時間処理設定を引き継げません。\n"
        "シングル解析タブの設定を確認して、もう一度実行してください。"
    )
    assert messages == [("警告", expected)]
    assert panel._lbl_status.text() == expected
    assert "secret failure" not in messages[0][1]
    assert panel._thread is None
    assert not (tmp_path / "output").exists()
    panel.deleteLater()


def test_nondict_preset_provider_is_not_treated_as_default_settings(app):
    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        preset_provider=lambda: ["not", "a", "preset"],
    )
    with pytest.raises(ValueError, match="一括解析へ現在の補正"):
        panel._resolve_extra_preset()
    panel.deleteLater()


def test_research_mode_provider_failure_preserves_settings_and_refuses_batch(
        app, monkeypatch, tmp_path):
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.warning",
        lambda _parent, title, message: messages.append((title, message)),
    )

    def broken_mode_provider():
        raise RuntimeError("internal mode provider failure")

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(
            method="muDIC",
            update_reference=True,
        ),
        research_preview_provider=broken_mode_provider,
    )
    panel._edit_output.setText(str(tmp_path / "must-not-exist"))

    panel._toggle_batch()

    expected = (
        "研究機能の有効状態を確認できないため、一括解析を開始しませんでした。\n"
        "画面の解析モードを確認して、もう一度実行してください。"
    )
    assert messages == [("解析設定エラー", expected)]
    assert panel._lbl_status.text() == expected
    assert panel._thread is None
    assert not (tmp_path / "must-not-exist").exists()
    panel.deleteLater()


def test_running_batch_stop_route_precedes_external_busy_check(app):
    def unexpected_busy_query() -> bool:
        raise AssertionError("busy_provider must not run on the Stop route")

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        busy_provider=unexpected_busy_query,
    )
    thread = _PanelThreadStub(running=True)
    panel._thread = thread  # type: ignore[assignment]

    panel._toggle_batch()

    assert thread.stop_calls == 1
    assert "停止" in panel._lbl_status.text()

    # A stopped worker still awaits completion handling. The button must not
    # start another batch or query the external busy provider yet.
    thread.running = False
    panel._toggle_batch()
    assert thread.stop_calls == 1
    assert panel._thread is thread
    assert "処理中" in panel._lbl_status.text()
    panel.deleteLater()


def test_public_batch_lifecycle_api_is_safe_for_main_window(app):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    assert panel.is_running() is False
    assert panel.wait_for_finish(25) is True

    thread = _PanelThreadStub(running=True, wait_result=False)
    panel._thread = thread  # type: ignore[assignment]
    assert panel.is_running() is True
    panel.request_stop()
    assert thread.stop_calls == 1
    assert panel.wait_for_finish(1234) is False
    assert thread.wait_calls == [1234]

    # A stopped worker still belongs to an unfinished batch until its
    # completion signals are handled. wait_for_finish returns False here.
    thread.running = False
    assert panel.is_running() is True
    panel.request_stop()
    assert thread.stop_calls == 1
    assert "処理中" in panel._lbl_status.text()
    assert panel.wait_for_finish(1) is False
    assert thread.wait_calls == [1234]

    panel._thread = None
    assert panel.is_running() is False
    assert panel.wait_for_finish(1) is True
    panel.deleteLater()


def test_terminal_cleanup_is_identity_guarded_and_releases_only_current_owner(
    app, tmp_path, monkeypatch,
):
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    old = BatchAnalysisThread([], DICParameters(), tmp_path / "old")
    current = BatchAnalysisThread([], DICParameters(), tmp_path / "current")
    panel._thread = current

    # Ignore completion calls for an older thread instance.
    assert panel._record_thread_all_finished(old, 99, 99) is False
    assert panel._finalize_thread(old) is False
    assert panel._thread is current
    assert panel._thread_terminal_summary is None
    assert messages == []

    # Record the summary from all_finished and keep the current thread.
    assert panel._record_thread_all_finished(current, 1, 2) is True
    assert panel.is_running() is True
    assert panel._thread is current
    assert messages == []

    # Finalization clears the current thread and displays its summary.
    assert panel._finalize_thread(current) is True
    assert panel._thread is None
    assert panel.is_running() is False
    assert len(messages) == 1
    assert "1 / 2" in messages[0][1]

    # A second finalization call must not display the summary again.
    assert panel._finalize_thread(current) is False
    assert len(messages) == 1
    old.deleteLater()
    current.deleteLater()
    panel.deleteLater()


def test_qthread_body_exit_remains_busy_until_queued_finished_dispatch(
    app, tmp_path, monkeypatch,
):
    messages: list[str] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.information",
        lambda _parent, _title, message: messages.append(message),
    )
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    worker = BatchAnalysisThread([], DICParameters(), tmp_path)
    panel._thread = worker
    panel._thread_terminal_summary = None
    worker.all_finished.connect(panel._on_thread_all_finished)
    worker.finished.connect(panel._on_thread_finished)

    worker.start()
    assert worker.wait(2000) is True
    assert worker.isRunning() is False

    # wait() returns after the worker ends; the GUI has not yet processed
    # the queued completion signals.
    assert panel.is_running() is True
    assert panel._thread is worker
    assert panel.wait_for_finish(0) is False
    assert messages == []

    app.processEvents()
    assert panel._thread is None
    assert panel.is_running() is False
    assert len(messages) == 1
    panel.deleteLater()


def test_cancelled_batch_keeps_actual_progress_and_marks_unstarted_rows(
    app, tmp_path, monkeypatch,
):
    from PySide6.QtWidgets import QTableWidgetItem

    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    jobs = [
        BatchJob(
            path=Path(f"video_{index}.avi"),
            fps=30.0,
            start_frame=0,
            end_frame=count + 1,
            step=1,
            n_source_frames=count + 1,
        )
        for index, count in enumerate((3, 7))
    ]
    panel._jobs = jobs
    panel._row_map = [0, 1]
    panel._table.setRowCount(2)
    panel._table.setItem(0, _COL_STATUS, QTableWidgetItem("保存完了"))
    panel._table.setItem(1, _COL_STATUS, QTableWidgetItem("待機"))
    panel._frames_per_job = [3, 7]
    panel._total_frames = 10
    panel._job_pct = {0: 100, 1: 100}
    panel._job_terminal_states = {0: "finished"}
    panel._edit_output.setText(str(tmp_path))

    panel._on_all_finished(
        1,
        2,
        cancelled=True,
        processed_frames=3,
        total_frames=10,
        processed_by_job={0: 3, 1: 0},
        expected_by_job={0: 3, 1: 7},
    )

    assert panel._progress.value() == 30
    assert "3/10" in panel._progress.format().replace(" ", "")
    assert "停止" in panel._lbl_status.text()
    assert panel._table.item(1, _COL_STATUS).text() == "停止"
    assert messages and "停止" in messages[0][0]
    assert "3 / 10" in messages[0][1]
    panel.deleteLater()


def test_delayed_worker_progress_cannot_pollute_new_generation(app, tmp_path):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    old = BatchAnalysisThread([], DICParameters(), tmp_path / "old")
    current = BatchAnalysisThread([], DICParameters(), tmp_path / "current")
    old.job_progress.connect(panel._on_job_progress)
    current.job_progress.connect(panel._on_job_progress)
    panel._thread = current
    panel._frames_per_job = [100]
    panel._total_frames = 100
    panel._job_pct = {}

    old.job_progress.emit(0, 80)
    assert panel._job_pct == {}

    current.job_progress.emit(0, 25)
    assert panel._job_pct == {0: 25}

    # After the current thread's completion summary arrives, ignore its
    # later progress notifications.
    panel._thread_terminal_summary = (0, 1)
    current.job_progress.emit(0, 90)
    assert panel._job_pct == {0: 25}

    panel._thread = None
    old.deleteLater()
    current.deleteLater()
    panel.deleteLater()


def test_missing_update_reference_defaults_to_fixed_reference(app):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._override_preset = {
        "method": "TplMatch",
        "subset_size": 21,
        "step_size": 10,
        "search_range": 15,
        # update_reference intentionally omitted (legacy/partial preset)
    }
    assert panel._resolve_params().update_reference is False

    saved = _build_dicproj_preset(
        params_dict={"method": "TplMatch"},
        job_dict={"fps": 30.0, "start_frame": 0, "end_frame": 2, "step": 1},
    )
    assert saved["update_reference"] is False
    panel.deleteLater()


def test_serial_stop_after_partial_frames_never_publishes_truncated_project(
    app, tmp_path, monkeypatch,
):
    sequence_dir = tmp_path / "sequence"
    sequence_dir.mkdir()
    save_root = tmp_path / "out"
    events: list[tuple[str, object]] = []

    class FakeLoader:
        def total_frames(self):
            return 4

        def frames(self):
            return iter([object(), object(), object(), object()])

    worker_holder: dict[str, BatchAnalysisThread] = {}

    class FakeEngine:
        def __init__(self, _params, **kwargs) -> None:
            assert kwargs == {}
            self.closed = False

        def set_reference_image(self, _frame, roi=None) -> None:
            assert roi is None

        def process_frame(self, _frame):
            # Stop after one result; the remaining frames make this job incomplete.
            # The test requires no project file or CSV directory to be created.
            worker_holder["worker"].stop()
            return object()

        def close(self) -> None:
            self.closed = True

    def unexpected_save(*_args, **_kwargs):
        raise AssertionError("a stopped partial serial job must not be saved")

    fake_loader = FakeLoader()
    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder",
        lambda *_args, **_kwargs: fake_loader,
    )
    monkeypatch.setattr("src.gui.batch_panel.DICEngine", FakeEngine)
    monkeypatch.setattr("src.gui.batch_panel.ProjectFile.save", unexpected_save)

    job = BatchJob(
        path=sequence_dir,
        fps=30.0,
        start_frame=0,
        end_frame=4,
        step=1,
        n_source_frames=4,
    )
    worker = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(),
        save_root=save_root,
        csv_root=tmp_path / "csv",
        export_strain=True,
    )
    worker_holder["worker"] = worker
    worker.job_finished.connect(
        lambda idx, path: events.append(("finished", (idx, path)))
    )
    worker.job_error.connect(
        lambda idx, message: events.append(("error", (idx, message)))
    )

    worker._run_serial()

    assert worker._terminal_summary == (0, 1)
    assert [kind for kind, _payload in events] == ["error"]
    assert "停止" in str(events[0][1])
    assert not save_root.exists()
    assert not (tmp_path / "csv").exists()


def test_serial_stop_during_project_save_removes_reserved_output(
    app, tmp_path, monkeypatch,
):
    sequence_dir = tmp_path / "sequence"
    sequence_dir.mkdir()
    output_path = tmp_path / "out" / "sequence.dicproj"
    events: list[tuple[str, object]] = []

    class FakeLoader:
        def total_frames(self):
            return 2

        def frames(self):
            return iter((object(), object()))

    class FakeEngine:
        def __init__(self, _params, **kwargs):
            assert kwargs == {}

        def set_reference_image(self, _frame, roi=None):
            assert roi is None

        def process_frame(self, _frame):
            return object()

        def close(self):
            pass

    worker_holder: dict[str, BatchAnalysisThread] = {}

    def save_then_stop(path, **_kwargs):
        written = Path(path)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_bytes(b"reserved output")
        worker_holder["worker"].stop()
        return written

    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder",
        lambda *_args, **_kwargs: FakeLoader(),
    )
    monkeypatch.setattr("src.gui.batch_panel.DICEngine", FakeEngine)
    monkeypatch.setattr(
        "src.gui.batch_panel.maybe_estimate_static_layer",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._aggregate_progressive_diagnostics",
        lambda _results: {},
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._build_confidence_temporal_cache",
        lambda *_args, **_kwargs: (None, None, ""),
    )
    monkeypatch.setattr(
        "src.core.static_layer.apply_ghost_cell_repair",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ProjectFile.save", save_then_stop,
    )
    worker = BatchAnalysisThread(
        [BatchJob(
            path=sequence_dir, fps=30.0, start_frame=0,
            end_frame=2, step=1, n_source_frames=2,
        )],
        DICParameters(),
        tmp_path / "out",
    )
    worker_holder["worker"] = worker
    worker.job_finished.connect(
        lambda index, path: events.append(("finished", (index, path)))
    )
    worker.job_error.connect(
        lambda index, message: events.append(("error", (index, message)))
    )

    worker._run_serial()

    assert worker._terminal_summary == (0, 1)
    assert [kind for kind, _payload in events] == ["error"]
    assert "停止" in str(events[0][1])
    assert not output_path.exists()


def test_parallel_cancel_waits_for_running_child_before_all_finished(
    app, tmp_path, monkeypatch, parallel_job_resources,
):
    events: list[str] = []

    class FakeFuture:
        def __init__(self, state: str) -> None:
            self.state = state

        def running(self) -> bool:
            return self.state == "running"

        def done(self) -> bool:
            return self.state in {"done", "cancelled"}

        def cancelled(self) -> bool:
            return self.state == "cancelled"

        def cancel(self) -> bool:
            if self.state == "pending":
                self.state = "cancelled"
                events.append("queued_child_cancelled")
                return True
            return False

        def result(self):
            assert self.state == "done"
            return {"status": "ok", "project_dir": "saved.dicproj"}

    futures: list[FakeFuture] = []

    class FakeExecutor:
        def __init__(self, max_workers: int) -> None:
            assert max_workers == 2

        def submit(self, *_args, **_kwargs):
            state = "running" if not futures else "pending"
            future = FakeFuture(state)
            futures.append(future)
            return future

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            events.append("shutdown_entered")
            assert wait is True
            assert cancel_futures is True
            assert futures[0].running(), "test must exercise an active child"
            # Simulate shutdown(wait=True): it returns only after the running
            # process has completed.
            futures[0].state = "done"
            events.append("running_child_finished")
            events.append("shutdown_returned")

    class EmptyProgressQueue:
        def get_nowait(self):
            raise queue.Empty

    class FakeEvent:
        def __init__(self) -> None:
            self.value = False

        def set(self) -> None:
            self.value = True

        def is_set(self) -> bool:
            return self.value

    class FakeManager:
        def __init__(self) -> None:
            self.event = FakeEvent()

        def Queue(self):
            return EmptyProgressQueue()

        def Event(self):
            return self.event

        def shutdown(self) -> None:
            events.append("manager_shutdown")

    jobs = [
        BatchJob(
            path=Path(f"video_{index}.avi"),
            fps=30.0,
            start_frame=0,
            end_frame=2,
            step=1,
            n_source_frames=2,
        )
        for index in range(2)
    ]
    worker = BatchAnalysisThread(
        jobs=jobs,
        params=DICParameters(),
        save_root=tmp_path,
        max_workers=2,
    )

    def cancel_while_children_are_pending(pending, **_kwargs):
        worker.stop()
        return set(), pending

    monkeypatch.setattr("src.gui.batch_panel.ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr("src.gui.batch_panel.multiprocessing.Manager", FakeManager)
    monkeypatch.setattr("src.gui.batch_panel.wait", cancel_while_children_are_pending)
    worker.all_finished.connect(
        lambda _success, _total: events.append("all_finished")
    )
    worker.job_finished.connect(
        lambda idx, _path: events.append(f"job_{idx}_finished")
    )
    worker.job_error.connect(
        lambda idx, _message: events.append(f"job_{idx}_stopped")
    )

    worker._run_parallel()

    assert futures[0].done()
    assert worker._terminal_summary == (1, 2)
    assert events.index("running_child_finished") < events.index("all_finished")
    assert events.index("shutdown_returned") < events.index("all_finished")
    assert events.index("manager_shutdown") < events.index("all_finished")
    assert events.index("running_child_finished") < events.index("job_0_finished")
    assert events.index("job_0_finished") < events.index("all_finished")
    assert events.count("job_0_finished") == 1
    assert events.count("job_1_stopped") == 1


def test_partial_parallel_submit_failure_runs_only_unsubmitted_jobs_serially(
    app, tmp_path, monkeypatch, parallel_job_resources,
):
    events: list[tuple[str, object]] = []

    class DoneFuture:
        def running(self):
            return False

        def done(self):
            return True

        def cancelled(self):
            return False

        def result(self):
            return {
                "status": "ok",
                "project_dir": "first.dicproj",
                "n_frames": 1,
                "expected_frames": 1,
            }

    class FakeExecutor:
        def __init__(self, max_workers):
            assert max_workers == 2
            self.calls = 0

        def submit(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return DoneFuture()
            raise RuntimeError("injected submit failure")

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures

    class EmptyQueue:
        def get_nowait(self):
            raise queue.Empty

    class FakeEvent:
        def set(self):
            pass

        def is_set(self):
            return False

    class FakeManager:
        def Queue(self):
            return EmptyQueue()

        def Event(self):
            return FakeEvent()

        def shutdown(self):
            pass

    jobs = [
        BatchJob(
            path=Path(f"video_{index}.avi"), fps=30.0,
            start_frame=0, end_frame=2, step=1, n_source_frames=2,
        )
        for index in range(3)
    ]
    worker = BatchAnalysisThread(
        jobs, DICParameters(), tmp_path, max_workers=2,
    )
    monkeypatch.setattr("src.gui.batch_panel.ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr("src.gui.batch_panel.multiprocessing.Manager", FakeManager)
    monkeypatch.setattr(
        "src.gui.batch_panel.wait",
        lambda pending, **_kwargs: (set(pending), set()),
    )
    monkeypatch.setattr(
        worker,
        "_run_serial",
        lambda **kwargs: events.append(("serial", kwargs)),
    )
    worker.job_finished.connect(
        lambda index, _path: events.append(("finished", index))
    )
    worker.job_error.connect(
        lambda index, _message: events.append(("error", index))
    )

    worker._run_parallel()

    assert events[0] == ("finished", 0)
    serial_kwargs = next(payload for kind, payload in events if kind == "serial")
    assert serial_kwargs["job_indices"] == [1, 2]
    assert serial_kwargs["initial_success"] == 1
    assert all(event != ("error", 0) for event in events)


def test_gpu_fallback_replans_remaining_jobs_even_if_first_save_fails(
    app, tmp_path, monkeypatch,
):
    from types import SimpleNamespace
    import numpy as np
    from src.core.gpu_execution import GPUExecutionPlan

    sequence_dirs = []
    for index in range(3):
        path = tmp_path / f"sequence_{index}"
        path.mkdir()
        sequence_dirs.append(path)

    class FakeLoader:
        def total_frames(self):
            return 2

        def frames(self):
            frame = np.zeros((32, 32), dtype=np.uint8)
            return iter((frame, frame.copy()))

    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        search_range=12,
        update_reference=False,
        extra={
            "gpu_execution": {
                "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
            }
        },
    )
    gpu_plan = GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=1,
    )
    jobs = [
        BatchJob(
            path=path, fps=30.0, start_frame=0, end_frame=2,
            step=1, n_source_frames=2,
        )
        for path in sequence_dirs
    ]
    worker = BatchAnalysisThread(
        jobs, params, tmp_path / "out", max_workers=2,
    )
    events: list[tuple[str, object]] = []

    monkeypatch.setattr(
        "src.gui.batch_panel._prepare_batch_imaging_sources",
        lambda path, _ref, _extra, cancel=None: (path, None),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder",
        lambda *_args, **_kwargs: FakeLoader(),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.maybe_estimate_static_layer",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._aggregate_progressive_diagnostics",
        lambda _results: {},
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._build_confidence_temporal_cache",
        lambda *_args, **_kwargs: (None, None, ""),
    )
    monkeypatch.setattr(
        "src.core.static_layer.apply_ghost_cell_repair",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution",
        lambda *_args, **_kwargs: gpu_plan,
    )
    execute_calls: list[bool] = []

    def fake_execute(*_args, **_kwargs):
        execute_calls.append(True)
        return SimpleNamespace(
            results=[object()],
            execution_meta={
                "cpu_fallback": True,
                "fallback_reason": "injected GPU failure",
                "fallback_reason_key": "gpu_failed_midrun",
            },
        )

    monkeypatch.setattr(
        "src.core.gpu_execution.execute_frame_sequence", fake_execute,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ProjectFile.save",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("injected save failure")
        ),
    )
    monkeypatch.setattr(
        worker,
        "_run_parallel",
        lambda **kwargs: events.append(("parallel", kwargs)),
    )
    worker.job_error.connect(
        lambda index, message: events.append(("error", (index, message)))
    )

    worker._run_serial()

    assert execute_calls == [True]
    parallel_kwargs = next(payload for kind, payload in events if kind == "parallel")
    assert parallel_kwargs == {"job_indices": [1, 2], "initial_success": 0}
    errors = [payload for kind, payload in events if kind == "error"]
    assert len(errors) == 1 and errors[0][0] == 0


def test_data_integrity_failure_keeps_gpu_plan_for_remaining_jobs(
    app, tmp_path, monkeypatch,
):
    """Keep the GPU plan after a job reports inconsistent frame counts."""

    from types import SimpleNamespace
    import numpy as np
    from src.core.gpu_execution import GPUExecutionPlan, GPUSequenceDataError

    sequence_dirs = []
    for index in range(3):
        path = tmp_path / f"sequence_{index}"
        path.mkdir()
        sequence_dirs.append(path)

    class FakeLoader:
        def total_frames(self):
            return 2

        def frames(self):
            frame = np.zeros((32, 32), dtype=np.uint8)
            return iter((frame, frame.copy()))

    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        search_range=12,
        update_reference=False,
        extra={
            "gpu_execution": {
                "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
            }
        },
    )
    gpu_plan = GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=1,
    )
    jobs = [
        BatchJob(
            path=path, fps=30.0, start_frame=0, end_frame=2,
            step=1, n_source_frames=2,
        )
        for path in sequence_dirs
    ]
    worker = BatchAnalysisThread(
        jobs, params, tmp_path / "out", max_workers=2,
    )
    events: list[tuple[str, object]] = []

    monkeypatch.setattr(
        "src.gui.batch_panel._prepare_batch_imaging_sources",
        lambda path, _ref, _extra, cancel=None: (path, None),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder",
        lambda *_args, **_kwargs: FakeLoader(),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.maybe_estimate_static_layer",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._aggregate_progressive_diagnostics",
        lambda _results: {},
    )
    monkeypatch.setattr(
        "src.gui.batch_panel._build_confidence_temporal_cache",
        lambda *_args, **_kwargs: (None, None, ""),
    )
    monkeypatch.setattr(
        "src.core.static_layer.apply_ghost_cell_repair",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution",
        lambda *_args, **_kwargs: gpu_plan,
    )
    execute_calls: list[bool] = []

    def fake_execute(*_args, **_kwargs):
        execute_calls.append(True)
        if len(execute_calls) == 1:
            # The input-data error explicitly records cpu_fallback=False.
            raise GPUSequenceDataError(
                "解析画像の数が予定と一致しないため、結果を確定できません。",
                execution_meta={
                    "cpu_fallback": False,
                    "actual_backend": "gpu",
                },
            )
        return SimpleNamespace(results=[object()], execution_meta={})

    monkeypatch.setattr(
        "src.core.gpu_execution.execute_frame_sequence", fake_execute,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ProjectFile.save",
        lambda *_args, **_kwargs: str(tmp_path / "out" / "saved.dicproj"),
    )
    monkeypatch.setattr(
        worker,
        "_run_parallel",
        lambda **kwargs: events.append(("parallel", kwargs)),
    )
    worker.job_error.connect(
        lambda index, message: events.append(("error", (index, message)))
    )
    worker.job_finished.connect(
        lambda index, _path: events.append(("finished", index))
    )

    worker._run_serial()

    errors = [payload for kind, payload in events if kind == "error"]
    assert len(errors) == 1 and errors[0][0] == 0
    assert "解析画像の数が予定と一致しない" in errors[0][1]
    # The remaining jobs keep the GPU candidate plan: every job still goes
    # through execute_frame_sequence and no CPU replan is dispatched.
    assert execute_calls == [True, True, True]
    assert [payload for kind, payload in events if kind == "parallel"] == []
    assert [payload for kind, payload in events if kind == "finished"] == [1, 2]


def test_unreadable_probe_job_does_not_abort_batch_device_preview(
    app, tmp_path, monkeypatch,
):
    """Skip unreadable input during device planning and still dispatch the batch."""

    import numpy as np
    from src.core.gpu_execution import GPUExecutionPlan

    broken_dir = tmp_path / "broken"
    healthy_dir = tmp_path / "healthy"
    broken_dir.mkdir()
    healthy_dir.mkdir()

    class _BrokenLoader:
        def get_frame(self, _index):
            return None

        def close(self):
            return None

    class _HealthyLoader:
        def get_frame(self, _index):
            return np.zeros((32, 32), dtype=np.uint8)

        def close(self):
            return None

    def fake_from_folder(path, **_kwargs):
        return _BrokenLoader() if "broken" in str(path) else _HealthyLoader()

    cpu_plan = GPUExecutionPlan(
        requested_mode="auto",
        backend="cpu",
        reason="small workload",
        reason_code="auto_small_workload",
        frame_count=1,
    )
    plan_references = []

    def fake_plan(_params, reference, _roi, _count, **_kwargs):
        plan_references.append(reference)
        return cpu_plan

    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        search_range=12,
        update_reference=False,
        extra={
            "gpu_execution": {
                "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
            }
        },
    )
    jobs = [
        BatchJob(
            path=path, fps=30.0, start_frame=0, end_frame=2,
            step=1, n_source_frames=2,
        )
        for path in (broken_dir, healthy_dir)
    ]
    worker = BatchAnalysisThread(jobs, params, tmp_path / "out")
    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder", fake_from_folder,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution", fake_plan,
    )
    events: list[tuple[str, object]] = []
    monkeypatch.setattr(
        worker,
        "_run_serial",
        lambda **kwargs: events.append(("serial", kwargs)),
    )
    worker.job_error.connect(
        lambda index, message: events.append(("error", (index, message)))
    )
    worker.all_finished.connect(
        lambda done, total: events.append(("all_finished", (done, total)))
    )

    worker.run()

    # The device preview skips the unreadable source. The serial-run stub
    # is called without emitting a job error or all_finished.
    assert ("serial", {}) in events
    assert [payload for kind, payload in events if kind == "error"] == []
    assert [payload for kind, payload in events if kind == "all_finished"] == []
    assert len(plan_references) == 1
    assert plan_references[0].shape == (32, 32)


def test_parallel_preprocessing_stop_wins_over_concurrent_failure(
    app, tmp_path, monkeypatch,
):
    from types import SimpleNamespace

    from src.gui.batch_panel import _run_one_job_in_subprocess

    source = tmp_path / "input.avi"
    source.write_bytes(b"placeholder")

    class FakeEvent:
        def __init__(self):
            self.stopped = False

        def set(self):
            self.stopped = True

        def is_set(self):
            return self.stopped

    cancel_event = FakeEvent()

    def stop_while_imaging(*_args, **_kwargs):
        cancel_event.set()
        return SimpleNamespace(
            ok=False,
            out_dir=None,
            cancelled=False,
            message="failure concurrent with Stop",
        )

    monkeypatch.setattr(
        "src.gui.batch_panel.imaging.has_enabled_steps", lambda _value: True,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.imaging.run_imaging", stop_while_imaging,
    )

    result = _run_one_job_in_subprocess(
        {
            "path": str(source),
            "n_source_frames": 2,
            "start_frame": 0,
            "end_frame": 2,
            "step": 1,
            "fps": 30.0,
        },
        {"method": "TplMatch"},
        str(tmp_path / "out"),
        None,
        False,
        False,
        None,
        1,
        extra_preset={
            "imaging": {
                "enabled": True,
                "pipeline": {"steps": [{"type": "normalize"}]},
            }
        },
        cancel_event=cancel_event,
    )

    assert result["status"] == "cancelled"
    assert result["message"] == "停止されました"


def test_stopped_batch_job_does_not_increment_error_count(app):
    from PySide6.QtWidgets import QTableWidgetItem

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._jobs = [
        BatchJob(
            path=Path("video.avi"),
            fps=30.0,
            start_frame=0,
            end_frame=2,
            step=1,
            n_source_frames=2,
        )
    ]
    panel._row_map = [0]
    panel._table.setRowCount(1)
    panel._table.setItem(0, _COL_STATUS, QTableWidgetItem("実行中"))
    panel._completed_count = 0
    panel._error_count = 0
    panel._frames_per_job = [1]
    panel._total_frames = 1
    panel._job_pct = {}
    panel._job_terminal_states = {}

    panel._on_job_error(0, "停止されました")

    assert panel._error_count == 0
    assert panel._job_terminal_states == {0: "stopped"}
    assert panel._table.item(0, _COL_STATUS).text() == "停止"
    panel.deleteLater()


def test_parallel_child_stop_after_project_write_removes_reserved_output(
    app, tmp_path, monkeypatch,
):
    import cv2
    import numpy as np
    from src.gui.batch_panel import (
        _params_to_picklable_dict,
        _run_one_job_in_subprocess,
    )

    sequence = tmp_path / "sequence"
    sequence.mkdir()
    frame = np.random.default_rng(23).integers(
        0, 256, size=(64, 64), dtype=np.uint8,
    )
    for index in range(2):
        assert cv2.imwrite(str(sequence / f"Img{index:06d}.tif"), frame)

    class FakeEvent:
        def __init__(self):
            self.stopped = False

        def set(self):
            self.stopped = True

        def is_set(self):
            return self.stopped

    cancel_event = FakeEvent()
    expected_path = tmp_path / "out" / "reserved.dicproj"

    def save_then_stop(path, **_kwargs):
        written = Path(path)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_bytes(b"not a complete project")
        cancel_event.set()
        return written

    monkeypatch.setattr(
        "src.core.io_handler.ProjectFile.save", save_then_stop,
    )
    params = DICParameters()
    result = _run_one_job_in_subprocess(
        {
            "path": str(sequence),
            "output_basename": "reserved",
            "n_source_frames": 2,
            "start_frame": 0,
            "end_frame": 2,
            "step": 1,
            "fps": 30.0,
        },
        _params_to_picklable_dict(params),
        str(tmp_path / "out"),
        None,
        False,
        False,
        None,
        1,
        parent_execution_plan={
            "requested_mode": "cpu",
            "backend": "cpu",
            "reason": "CPU only",
            "reason_code": "cpu_requested",
        },
        cancel_event=cancel_event,
    )

    assert result["status"] == "cancelled"
    assert result["n_frames"] == 1
    assert not expected_path.exists()


def test_serial_gpu_stop_uses_cpu_retry_progress_and_reports_stopped(
    app, tmp_path, monkeypatch,
):
    import numpy as np
    from src.core.gpu_execution import (
        GPUExecutionCancelledError,
        GPUExecutionPlan,
    )

    sequence = tmp_path / "sequence"
    sequence.mkdir()

    class FakeLoader:
        def total_frames(self):
            return 101

        def frames(self):
            frame = np.zeros((32, 32), dtype=np.uint8)
            return iter(frame.copy() for _ in range(101))

    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        search_range=12,
        update_reference=False,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 0,
        }},
    )
    plan = GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=100,
        fused_threads=512,
        runtime_python="qualified-python",
    )
    job = BatchJob(
        path=sequence,
        fps=30.0,
        start_frame=0,
        end_frame=101,
        step=1,
        n_source_frames=101,
    )
    worker = BatchAnalysisThread([job], params, tmp_path / "out")
    events = []

    monkeypatch.setattr(
        "src.gui.batch_panel._prepare_batch_imaging_sources",
        lambda path, _ref, _extra, cancel=None: (path, None),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.ImageLoader.from_folder",
        lambda *_args, **_kwargs: FakeLoader(),
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.maybe_estimate_static_layer",
        lambda *_args, **_kwargs: None,
    )
    worker._execution_preview_plan = plan
    reused_plans = []

    def fake_plan(*_args, **kwargs):
        reused_plans.append(kwargs.get("prevalidated_gpu_plan"))
        return plan

    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution", fake_plan,
    )

    def stop_during_cpu_retry(*_args, **kwargs):
        progress = kwargs["progress_cb"]
        # Model GPU progress followed by CPU-retry progress, then inject cancellation.
        progress(80, 100)
        progress(0, 100)
        progress(5, 100)
        worker._stop = True
        raise GPUExecutionCancelledError("stop")

    monkeypatch.setattr(
        "src.core.gpu_execution.execute_frame_sequence",
        stop_during_cpu_retry,
    )
    worker.job_error.connect(
        lambda index, message: events.append((index, message))
    )

    worker._run_serial()

    assert events == [(0, "停止されました")]
    assert reused_plans == [plan]
    assert worker._processed_frames_by_job == {0: 5}
    assert worker._terminal_cancelled is True
    assert worker._terminal_processed_frames == 5


class _HeldBatchThread(BatchAnalysisThread):
    """A batch thread that is owned by the panel but never runs its body."""

    def start(self, *_args, **_kwargs) -> None:  # noqa: D401 - Qt override
        self.held = True

    def isRunning(self) -> bool:
        return True


def _start_held_batch(panel, tmp_path, monkeypatch, *, count: int = 2):
    """Start a batch through the run button's own slot with a held thread."""

    monkeypatch.setattr("src.gui.batch_panel.BatchAnalysisThread", _HeldBatchThread)
    panel._jobs.clear()
    panel._table.setRowCount(0)
    for index in range(count):
        job = BatchJob(
            path=tmp_path / f"video_{index}.avi",
            fps=30.0,
            start_frame=0,
            end_frame=4,
            step=1,
            n_source_frames=4,
            status="待機",
        )
        panel._jobs.append(job)
        panel._append_row(job)
    panel._btn_run.setEnabled(True)
    panel._edit_output.setText(str(tmp_path / "projects"))
    panel._edit_csv.clear()

    panel._toggle_batch()

    assert panel.is_running() is True
    assert isinstance(panel._thread, _HeldBatchThread)
    return panel._thread


def test_running_batch_keeps_its_job_list_and_stop_button(
    app, tmp_path, monkeypatch,
):
    """Input controls must not replace the running batch's rows.

    The run button is the Stop button while a batch runs, and worker signals
    address table rows chosen at the start.  Switching the input mode or
    scanning another folder used to clear both.
    """

    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.gui.batch_panel.QMessageBox.information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    other = tmp_path / "other_inputs"
    other.mkdir()
    picked: list[str] = []

    def pick_other_folder(*_args, **_kwargs) -> str:
        picked.append(str(other))
        return str(other)

    monkeypatch.setattr(
        "src.gui.batch_panel.QFileDialog.getExistingDirectory",
        pick_other_folder,
    )
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    thread = _start_held_batch(panel, tmp_path, monkeypatch)

    # The whole input/destination group is unavailable while the batch runs.
    for widget in (
        panel._combo_input_mode,
        panel._edit_output,
        panel._edit_csv,
        panel._spin_workers,
    ):
        assert widget.isEnabled() is False

    # A mode change that still arrives must not discard the running rows.
    panel._combo_input_mode.setCurrentIndex(1)
    assert panel._combo_input_mode.currentIndex() == 0
    assert panel._lbl_input.text() == "動画フォルダ:"
    panel._pick_input_folder()
    assert picked == []
    assert messages == []

    assert [job.path.name for job in panel._jobs] == [
        "video_0.avi", "video_1.avi",
    ]
    assert panel._table.rowCount() == 2
    assert panel._btn_run.isEnabled() is True
    assert panel._btn_run.text() == "一括解析停止"

    # Worker signals still reach the rows they were started for.
    panel._on_job_started(1)
    assert panel._table.item(1, _COL_STATUS).text() == "実行中"
    assert panel._lbl_status.text() == "[2/2] video_1.avi"
    panel._on_job_finished(1, str(tmp_path / "projects" / "video_1"))
    assert panel._completed_count == 1
    assert panel._table.item(1, _COL_STATUS).text() == "保存完了"

    # The Stop route is still reachable from the button.
    panel._btn_run.click()
    assert "停止" in panel._lbl_status.text()

    # Completion gives the controls back.
    assert panel._record_thread_all_finished(thread, 1, 2) is True
    assert panel._finalize_thread(thread) is True
    assert panel.is_running() is False
    for widget in (
        panel._combo_input_mode,
        panel._edit_output,
        panel._edit_csv,
        panel._spin_workers,
    ):
        assert widget.isEnabled() is True
    assert len(messages) == 1
    assert str(tmp_path / "projects") in messages[0][1]

    panel._combo_input_mode.setCurrentIndex(1)
    assert panel._combo_input_mode.currentIndex() == 1
    assert panel._lbl_input.text() == "親フォルダ:"
    assert panel._table.rowCount() == 0
    thread.deleteLater()
    panel.deleteLater()


def test_rerun_clears_previous_row_status_and_warning(app, tmp_path, monkeypatch):
    monkeypatch.setattr("src.gui.batch_panel.QMessageBox.information", lambda *_args: None)
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    first = _start_held_batch(panel, tmp_path, monkeypatch)
    panel._on_job_warning(1, "前回の注意")
    panel._on_job_finished(1, str(tmp_path / "projects" / "video_1.dicproj"))
    assert panel._table.item(1, _COL_STATUS).toolTip()
    panel._record_thread_all_finished(first, 1, 2)
    panel._finalize_thread(first)

    panel._toggle_batch()
    second = panel._thread
    assert second is not first
    assert [panel._table.item(row, _COL_STATUS).text() for row in range(2)] == ["待機", "待機"]
    assert [panel._table.item(row, _COL_STATUS).toolTip() for row in range(2)] == ["", ""]
    panel._record_thread_all_finished(second, 0, 2)
    panel._finalize_thread(second)
    first.deleteLater()
    second.deleteLater()
    panel.deleteLater()


def test_batch_without_terminal_summary_still_releases_input_controls(
    app, tmp_path, monkeypatch,
):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    thread = _start_held_batch(panel, tmp_path, monkeypatch, count=1)
    assert panel._combo_input_mode.isEnabled() is False

    assert panel._finalize_thread(thread) is False
    assert panel.is_running() is False
    assert panel._combo_input_mode.isEnabled() is True
    assert panel._edit_output.isEnabled() is True
    thread.deleteLater()
    panel.deleteLater()
