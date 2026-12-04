"""Batch-dialog checks for following the processing window and for closing.

The dialog is non-modal, so the processing window can replace or edit its
pipeline while the dialog is open. These tests check that the listed steps
are the steps a run applies, and that Esc cannot hide a running batch.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from src.gui.preprocess import batch_dialog as dialog_module  # noqa: E402
from src.gui.preprocess.batch_dialog import BatchDialog  # noqa: E402
from src.gui.preprocess.main_window import MainWindow  # noqa: E402
from src.preprocess.batch import BatchTask  # noqa: E402
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import (  # noqa: E402
    BCAdjustStep,
    GaussianBlurStep,
    OutlierRemovalStep,
)


class _RunningWorker:
    """Stand-in for a batch worker that is still processing."""

    def __init__(self, *, stops_when_waited: bool = False) -> None:
        self.stops_when_waited = stops_when_waited
        self.running = True
        self.cancel_calls = 0
        self.wait_calls: list[int] = []

    def isRunning(self) -> bool:
        return self.running

    def cancel(self) -> None:
        self.cancel_calls += 1

    def wait(self, timeout_ms: int) -> bool:
        self.wait_calls.append(timeout_ms)
        if self.stops_when_waited:
            self.running = False
        return self.stops_when_waited


@pytest.fixture
def window(app):
    """A processing window with two enabled steps and no image source."""
    win = MainWindow()
    win.pipeline_panel.set_pipeline(
        ProcessingPipeline(steps=[GaussianBlurStep(sigma=1.0), BCAdjustStep()])
    )
    win._preview_timer.stop()
    yield win
    dialog = getattr(win, "_batch_dialog", None)
    if dialog is not None:
        # A stand-in worker left by a failed test must not block the close.
        dialog._thread = None
    win.close()
    win.deleteLater()
    app.processEvents()


def _open_dialog(win: MainWindow) -> BatchDialog:
    win._on_batch()
    dialog = win._batch_dialog
    assert isinstance(dialog, BatchDialog)
    return dialog


def _shown_steps(dialog: BatchDialog) -> list[str]:
    return dialog._pipeline_summary_label.text().split("\n")


def _press_run(dialog: BatchDialog, patch, tmp_path) -> ProcessingPipeline:
    """Press Run without discovery or a worker start; return the applied pipeline."""
    task = BatchTask(
        name="t0", input_path=tmp_path / "in0", output_tiff_folder=tmp_path / "out0"
    )
    patch.setattr(dialog, "_scan_tasks_silently", lambda *_a, **_k: [task])
    patch.setattr(dialog_module.BatchThread, "start", lambda _self: None)
    dialog.write_tfolder_box.setChecked(True)
    dialog.write_avi_box.setChecked(False)
    dialog._on_run()
    assert dialog._thread is not None
    return dialog._thread.pipeline


# ----------------------------------------------------------------------
# Following the processing window
# ----------------------------------------------------------------------

def test_run_applies_a_preset_loaded_in_the_window_after_the_dialog_opened(
    window, tmp_path, monkeypatch,
):
    dialog = _open_dialog(window)
    assert _shown_steps(dialog) == ["✓ ガウシアンブラー", "✓ 表示輝度範囲の測定"]

    replacement = ProcessingPipeline(
        steps=[OutlierRemovalStep(radius=3), GaussianBlurStep(sigma=2.5)]
    )
    preset = tmp_path / "replacement.json"
    preset.write_text(replacement.to_json(), encoding="utf-8")
    window._load_preset_file(preset)
    window._preview_timer.stop()

    assert _shown_steps(dialog) == ["✓ 外れ値除去", "✓ ガウシアンブラー"]
    with monkeypatch.context() as patch:
        applied = _press_run(dialog, patch, tmp_path)
        assert applied.to_json() == replacement.to_json()
        assert _shown_steps(dialog) == ["✓ 外れ値除去", "✓ ガウシアンブラー"]
        dialog._thread = None


def test_listed_steps_follow_enable_add_and_remove_in_the_window(window):
    dialog = _open_dialog(window)
    panel = window.pipeline_panel

    panel._editors[0].enabled_box.setChecked(False)
    assert _shown_steps(dialog) == [
        "— ガウシアンブラー（無効）",
        "✓ 表示輝度範囲の測定",
    ]

    panel._add_combo.setCurrentIndex(panel._add_combo.findData("外れ値除去"))
    panel._on_add_clicked()
    assert _shown_steps(dialog)[-1] == "✓ 外れ値除去"

    panel._editors[0].remove_button.click()
    assert _shown_steps(dialog) == ["✓ 表示輝度範囲の測定", "✓ 外れ値除去"]
    window._preview_timer.stop()


def test_run_lists_the_steps_it_applies_without_a_change_notification(
    app, tmp_path, monkeypatch,
):
    """Edits that reach the dialog without a signal are listed when Run is pressed."""
    live = ProcessingPipeline(steps=[GaussianBlurStep(), BCAdjustStep()])
    dialog = BatchDialog(live)
    try:
        live.steps[0].enabled = False
        live.add_step(OutlierRemovalStep())
        with monkeypatch.context() as patch:
            applied = _press_run(dialog, patch, tmp_path)
            assert applied.to_json() == live.to_json()
            assert _shown_steps(dialog) == [
                "— ガウシアンブラー（無効）",
                "✓ 表示輝度範囲の測定",
                "✓ 外れ値除去",
            ]
            dialog._thread = None
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_running_batch_keeps_listing_the_applied_steps_and_locks_the_source(
    window, tmp_path, monkeypatch,
):
    dialog = _open_dialog(window)
    with monkeypatch.context() as patch:
        applied = _press_run(dialog, patch, tmp_path)
        listed = _shown_steps(dialog)
        assert listed == ["✓ ガウシアンブラー", "✓ 表示輝度範囲の測定"]
        assert not dialog._builtin_combo.isEnabled()
        assert not dialog.btn_load_preset.isEnabled()
        assert not dialog.btn_sync_preset.isEnabled()

        # Edits in the window during the run change neither the run nor its list.
        window.pipeline_panel._editors[0].enabled_box.setChecked(False)
        window.pipeline_panel.set_pipeline(
            ProcessingPipeline(steps=[OutlierRemovalStep()])
        )
        window._preview_timer.stop()
        assert _shown_steps(dialog) == listed
        assert [step.enabled for step in applied.steps] == [True, True]

        # After the worker finishes, the list shows what a new run would apply.
        dialog._on_thread_finished()
        assert _shown_steps(dialog) == ["✓ 外れ値除去"]
        assert dialog.btn_load_preset.isEnabled()
        assert dialog.btn_sync_preset.isEnabled()
        assert dialog.btn_run.isEnabled()
        dialog._thread = None


def test_settings_loaded_in_the_dialog_stay_until_the_window_settings_are_restored(
    window, tmp_path, monkeypatch,
):
    dialog = _open_dialog(window)
    loaded = tmp_path / "loaded.json"
    loaded.write_text(
        ProcessingPipeline(steps=[OutlierRemovalStep()]).to_json(), encoding="utf-8"
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(loaded), "")
        )
        dialog._on_load_preset_file()
    assert _shown_steps(dialog) == ["✓ 外れ値除去"]

    window.pipeline_panel.set_pipeline(
        ProcessingPipeline(steps=[GaussianBlurStep(sigma=4.0)])
    )
    window._preview_timer.stop()
    assert _shown_steps(dialog) == ["✓ 外れ値除去"]
    assert "設定ファイル" in dialog._preset_label.text()

    dialog._on_sync_with_gui()
    assert dialog.pipeline is window.pipeline_panel.pipeline
    assert _shown_steps(dialog) == ["✓ ガウシアンブラー"]
    assert "メイン画面の現在の設定" in dialog._preset_label.text()


# ----------------------------------------------------------------------
# Closing while a batch is running
# ----------------------------------------------------------------------

def _shown_dialog(app) -> BatchDialog:
    dialog = BatchDialog(ProcessingPipeline(steps=[GaussianBlurStep()]))
    dialog.show()
    app.processEvents()
    assert dialog.isVisible()
    return dialog


def _discard(app, dialog: BatchDialog) -> None:
    dialog._thread = None
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


def test_escape_closes_an_idle_dialog(app):
    dialog = _shown_dialog(app)
    try:
        QTest.keyClick(dialog, Qt.Key_Escape)
        app.processEvents()
        assert not dialog.isVisible()
    finally:
        _discard(app, dialog)


def test_escape_during_a_run_asks_and_keeps_the_dialog_when_declined(
    app, monkeypatch,
):
    dialog = _shown_dialog(app)
    worker = _RunningWorker()
    questions: list[bool] = []
    try:
        with monkeypatch.context() as patch:
            patch.setattr(dialog, "_thread", worker)
            patch.setattr(
                QMessageBox,
                "question",
                lambda *_a, **_k: questions.append(True) or QMessageBox.No,
            )
            QTest.keyClick(dialog, Qt.Key_Escape)
            app.processEvents()

            assert questions == [True], "Esc must reach the close confirmation"
            assert dialog.isVisible(), "a running batch must stay on screen"
            assert worker.cancel_calls == 0
            assert worker.wait_calls == []
    finally:
        _discard(app, dialog)


def test_escape_during_a_run_cancels_and_closes_when_confirmed(app, monkeypatch):
    dialog = _shown_dialog(app)
    worker = _RunningWorker(stops_when_waited=True)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(dialog, "_thread", worker)
            patch.setattr(
                QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes
            )
            QTest.keyClick(dialog, Qt.Key_Escape)
            app.processEvents()

            assert worker.cancel_calls == 1
            assert worker.wait_calls == [3000]
            assert not dialog.isVisible()
    finally:
        _discard(app, dialog)


def test_escape_keeps_the_dialog_while_a_cancelled_run_is_still_stopping(
    app, monkeypatch,
):
    dialog = _shown_dialog(app)
    worker = _RunningWorker()
    questions: list[bool] = []
    notices: list[bool] = []
    try:
        with monkeypatch.context() as patch:
            patch.setattr(dialog, "_thread", worker)
            patch.setattr(
                QMessageBox,
                "question",
                lambda *_a, **_k: questions.append(True) or QMessageBox.Yes,
            )
            patch.setattr(
                QMessageBox, "information", lambda *_a, **_k: notices.append(True)
            )
            QTest.keyClick(dialog, Qt.Key_Escape)
            QTest.keyClick(dialog, Qt.Key_Escape)
            app.processEvents()

            # The second Esc waits again without asking a second time.
            assert questions == [True]
            assert notices == [True, True]
            assert worker.cancel_calls == 1
            assert worker.wait_calls == [3000, 3000]
            assert dialog.isVisible()
    finally:
        _discard(app, dialog)


class _WaitingThread(dialog_module.BatchThread):
    """A real worker thread that runs until it is cancelled (at most 10 s)."""

    def run(self) -> None:  # type: ignore[override]
        deadline = time.monotonic() + 10.0
        while not self._cancel_flag and time.monotonic() < deadline:
            self.msleep(5)


def test_escape_stops_a_real_worker_before_the_dialog_closes(
    app, tmp_path, monkeypatch,
):
    dialog = _shown_dialog(app)
    worker = None
    try:
        with monkeypatch.context() as patch:
            task = BatchTask(
                name="t0",
                input_path=tmp_path / "in0",
                output_tiff_folder=tmp_path / "out0",
            )
            patch.setattr(dialog_module, "BatchThread", _WaitingThread)
            patch.setattr(dialog, "_scan_tasks_silently", lambda *_a, **_k: [task])
            patch.setattr(
                QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes
            )
            dialog.write_tfolder_box.setChecked(True)
            dialog._on_run()
            worker = dialog._thread
            assert isinstance(worker, _WaitingThread) and worker.isRunning()
            assert not dialog.btn_close.isEnabled()

            QTest.keyClick(dialog, Qt.Key_Escape)

            assert not worker.isRunning(), "the dialog closed over a running worker"
            assert not dialog.isVisible()
            app.processEvents()  # deliver the worker's finished signal
            assert dialog.btn_run.isEnabled()
            assert dialog.btn_load_preset.isEnabled()
    finally:
        if worker is not None and worker.isRunning():
            worker.cancel()
            worker.wait(5000)
        _discard(app, dialog)


def test_window_reuses_the_dialog_of_a_running_batch_and_refuses_to_close(
    window, monkeypatch,
):
    """A second dialog would leave the first worker unchecked when the window closes."""
    dialog = _open_dialog(window)
    worker = _RunningWorker()
    with monkeypatch.context() as patch:
        patch.setattr(dialog, "_thread", worker)
        patch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.No)

        window._on_batch()
        assert window._batch_dialog is dialog
        assert [
            child for child in window.findChildren(BatchDialog) if child.isVisible()
        ] == [dialog]

        assert window.close() is False
        assert dialog.isVisible()
        assert worker.cancel_calls == 0


def test_window_opens_a_fresh_dialog_after_an_idle_one_was_closed(window, app):
    first = _open_dialog(window)
    first.input_root_edit.setText("kept only while this dialog is open")
    assert first.close() is True

    second = _open_dialog(window)
    assert second.isVisible()
    assert second.input_root_edit.text() == ""
    assert second.pipeline is window.pipeline_panel.pipeline

    # Reopening while the dialog is visible keeps the same dialog and its entries.
    second.input_root_edit.setText("typed")
    assert _open_dialog(window) is second
    assert second.input_root_edit.text() == "typed"
    app.processEvents()
