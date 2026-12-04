"""Callback tests for BatchDialog progress bars and user-facing labels.

Progress callbacks update indeterminate bars and task or frame counts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest

# Qt is required by the shared fixtures and this dialog module.
pytest.importorskip("PySide6")

from src.preprocess.pipeline import ProcessingPipeline
from src.gui.preprocess.batch_dialog import BatchDialog


def _make_empty_pipeline() -> ProcessingPipeline:
    return ProcessingPipeline(steps=[])


def test_parallel_task_completion_switches_marquee_to_count(app, tmp_path):
    """An actual task-completion callback switches an existing marquee to
    the completed-task count; this test does not exercise run startup."""
    dlg = BatchDialog(_make_empty_pipeline())
    # Prepare 2 dummy tasks (does not run an actual batch)
    from src.preprocess.batch import BatchTask
    dlg._tasks = [
        BatchTask(name=f"t{i}", input_path=tmp_path / f"in{i}",
                  output_tiff=None, output_tiff_folder=tmp_path / f"out{i}",
                  output_avi=None, ref_slice=None)
        for i in range(2)
    ]
    dlg._populate_task_table(dlg._tasks)
    # parallel workers
    dlg.workers_spin.setValue(2)

    # Arrange an already-running parallel display without starting a thread.
    dlg._is_parallel = True
    dlg.frame_bar.setRange(0, 0)

    # Task 0 completes -> frame_bar returns to determinate and shows 1/2
    from src.preprocess.batch import BatchResult
    dlg.overall_bar.setRange(0, 2)
    dlg.overall_bar.setValue(1)   # _on_overall_progress 相当
    fake_result = BatchResult(task=dlg._tasks[0], status="ok",
                              message="", elapsed_sec=1.0,
                              n_frames_written=10)
    dlg._on_task_done(0, fake_result)
    assert dlg.frame_bar.maximum() > 0, "returns to determinate"
    assert dlg.frame_bar.value() == 1
    dlg.deleteLater()


def test_serial_mode_starts_marquee_then_switches_on_progress(app, tmp_path):
    """Serial task-start, phase, and frame callbacks update the progress bar."""
    dlg = BatchDialog(_make_empty_pipeline())
    from src.preprocess.batch import BatchTask
    dlg._tasks = [
        BatchTask(name="t0", input_path=tmp_path / "in0",
                  output_tiff=None, output_tiff_folder=tmp_path / "out0",
                  output_avi=None, ref_slice=None)
    ]
    dlg._populate_task_table(dlg._tasks)
    dlg.workers_spin.setValue(1)

    dlg._is_parallel = False
    dlg._on_task_started(0, dlg._tasks[0])
    assert dlg.frame_bar.maximum() == 0, "serial mode also starts in marquee"

    # A phase-progress update (fixed-pattern/CLAHE-range measurement) switches it to a
    # determinate "measuring" display.
    dlg._on_phase_progress(0, "fixed_pattern", 3, 20)
    assert dlg.frame_bar.maximum() == 20
    assert dlg.frame_bar.value() == 3

    # The main per-frame loop then takes over and resets the format.
    dlg._on_frame_progress(0, 5, 50)
    assert dlg.frame_bar.maximum() == 50
    assert dlg.frame_bar.value() == 5
    assert dlg.frame_bar.format() == "画像: %v/%m"
    dlg.deleteLater()


def test_phase_progress_ignored_in_parallel_mode(app, tmp_path):
    """A phase-progress callback preserves the parallel indeterminate bar."""
    dlg = BatchDialog(_make_empty_pipeline())
    from src.preprocess.batch import BatchTask
    dlg._tasks = [
        BatchTask(name=f"t{i}", input_path=tmp_path / f"in{i}",
                  output_tiff=None, output_tiff_folder=tmp_path / f"out{i}",
                  output_avi=None, ref_slice=None)
        for i in range(2)
    ]
    dlg._populate_task_table(dlg._tasks)
    dlg._is_parallel = True
    dlg.frame_bar.setRange(0, 0)

    dlg._on_phase_progress(0, "fixed_pattern", 3, 20)
    assert dlg.frame_bar.maximum() == 0, "parallel marquee must stay untouched"
    dlg.deleteLater()


def test_overall_progress_updates_both_bars_in_parallel(app, tmp_path):
    """In parallel mode, overall_progress is also reflected in frame_bar."""
    dlg = BatchDialog(_make_empty_pipeline())
    from src.preprocess.batch import BatchTask
    dlg._tasks = [
        BatchTask(name=f"t{i}", input_path=tmp_path / f"in{i}",
                  output_tiff=None, output_tiff_folder=tmp_path / f"out{i}",
                  output_avi=None, ref_slice=None)
        for i in range(4)
    ]
    dlg._populate_task_table(dlg._tasks)
    dlg._is_parallel = True
    # Make frame_bar determinate on the first done
    dlg.frame_bar.setRange(0, 4)
    dlg.frame_bar.setValue(1)

    dlg._on_overall_progress(3, 4)
    assert dlg.overall_bar.value() == 3
    assert dlg.frame_bar.value() == 3
    dlg.deleteLater()


def test_batch_dialog_hides_serialized_pipeline_and_uses_user_labels(app):
    """Selected labels and pipeline summaries use user-facing text."""
    from src.gui.preprocess.batch_dialog import _batch_status_label
    from src.preprocess.steps import I0CorrectionStep, OutlierRemovalStep

    pipeline = ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path="C:/example/reference.tif"),
        OutlierRemovalStep(enabled=False, radius=3, threshold=0.25),
    ])
    dlg = BatchDialog(pipeline)

    assert dlg.windowTitle() == "画像処理の一括適用"
    assert [
        dlg.btn_scan.text(),
        dlg.btn_run.text(),
        dlg.btn_cancel.text(),
        dlg.btn_close.text(),
    ] == ["入力を検索", "実行", "処理を中止", "閉じる"]
    assert [
        dlg.task_table.horizontalHeaderItem(index).text()
        for index in range(dlg.task_table.columnCount())
    ] == ["対象", "状態", "画像数", "経過時間", "出力先"]
    assert dlg.overall_bar.format() == "全体: %v/%m 件"
    assert dlg.frame_bar.format() == "画像: %v/%m"

    summary = "\n".join(dlg._format_pipeline())
    # Same step titles as the image-processing window's step list.
    assert "✓ I0 補正" in summary
    assert "外れ値除去（無効）" in summary
    for internal in (
        "i0_correction",
        "outlier_removal",
        "bg_path",
        "threshold",
        "enabled=",
        "[0]",
    ):
        assert internal not in summary
    assert dlg._pipeline_summary_label.wordWrap()
    assert [
        _batch_status_label(status)
        for status in ("ok", "skipped", "failed", "cancelled")
    ] == ["完了", "スキップ", "失敗", "中止"]
    dlg.deleteLater()
