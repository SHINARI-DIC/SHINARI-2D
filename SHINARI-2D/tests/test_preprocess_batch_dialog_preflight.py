"""Batch-dialog checks for enabled steps and review-AVI settings.

Invalid settings are checked before task discovery and worker creation.
The tests inspect guidance, the selected output folder, pipeline snapshots,
and translated step titles.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton  # noqa: E402

from src.gui.preprocess.batch_dialog import BatchDialog  # noqa: E402
from src.i18n import get_language, set_language, tr  # noqa: E402
from src.preprocess.batch import (  # noqa: E402
    pipeline_has_enabled_step,
    pipeline_supports_review_avi,
)
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import BCAdjustStep, GaussianBlurStep  # noqa: E402


AVI_GUIDANCE = (
    "確認用AVIの書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
    "この処理を追加・有効化するか、［8-bit AVI（確認用）］のチェックを外してください。"
)
NO_STEP_GUIDANCE = (
    "有効な画像処理がありません。\n"
    "画像処理画面で処理を追加・有効化するか、保存済みの設定を読み込んでください。"
)


def _dialog_for(pipeline, monkeypatch):
    dlg = BatchDialog(pipeline)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, title, body, *args, **kwargs: warnings.append((title, body)),
    )
    return dlg, warnings


def _write_series(root, name="series_a", frames=3):
    folder = root / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(frames):
        tifffile.imwrite(
            str(folder / f"Img{index:06d}.tif"),
            rng.uniform(1.0, 8.0, size=(6, 6)).astype(np.float32),
        )
    return folder


def test_same_series_name_in_two_groups_explains_how_to_separate_outputs(app, tmp_path, monkeypatch):
    root = tmp_path / "groups"
    for group in ("first", "second"):
        _write_series(root / group / "run", "tif", frames=1)
    dlg, warnings = _dialog_for(ProcessingPipeline(steps=[GaussianBlurStep()]), monkeypatch)
    try:
        dlg.input_root_edit.setText(str(root))
        dlg.discovery_combo.setCurrentIndex(1)
        dlg.write_tfolder_box.setChecked(False)
        dlg.write_tiff_box.setChecked(True)
        dlg.tiff_dir_edit.setText(str(tmp_path / "exports"))
        assert dlg._scan_tasks_silently(complain=True) is None
        assert "系列名" in warnings[-1][1]
        dlg.tiff_dir_edit.clear()
        assert len(dlg._scan_tasks_silently(complain=True)) == 2
    finally:
        dlg.close()
        dlg.deleteLater()


def test_review_avi_support_requires_an_enabled_display_range_step():
    assert not pipeline_supports_review_avi(ProcessingPipeline(steps=[]))
    assert not pipeline_supports_review_avi(
        ProcessingPipeline(steps=[GaussianBlurStep()])
    )
    assert not pipeline_supports_review_avi(
        ProcessingPipeline(steps=[BCAdjustStep(enabled=False)])
    )
    assert pipeline_supports_review_avi(
        ProcessingPipeline(steps=[GaussianBlurStep(), BCAdjustStep()])
    )


def test_enabled_step_check_ignores_disabled_steps():
    assert not pipeline_has_enabled_step(ProcessingPipeline(steps=[]))
    assert not pipeline_has_enabled_step(
        ProcessingPipeline(steps=[BCAdjustStep(enabled=False)])
    )
    assert pipeline_has_enabled_step(
        ProcessingPipeline(steps=[BCAdjustStep(enabled=False), GaussianBlurStep()])
    )


@pytest.mark.parametrize(
    "steps",
    [[GaussianBlurStep()], [GaussianBlurStep(), BCAdjustStep(enabled=False)]],
    ids=["no-range-step", "disabled-range-step"],
)
def test_avi_without_display_range_stops_before_scan_without_creating_output_folder(
    app, tmp_path, monkeypatch, steps,
):
    source_root = tmp_path / "input"
    _write_series(source_root)
    out_dir = tmp_path / "processed"
    dlg, warnings = _dialog_for(ProcessingPipeline(steps=steps), monkeypatch)
    scans: list[bool] = []
    original_scan = dlg._scan_tasks_silently

    def recording_scan(*args, **kwargs):
        scans.append(True)
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(dlg, "_scan_tasks_silently", recording_scan)
    dlg.input_root_edit.setText(str(source_root))
    dlg.tiff_dir_edit.setText(str(out_dir))
    dlg.write_tfolder_box.setChecked(True)
    dlg.write_avi_box.setChecked(True)

    dlg._on_run()

    assert warnings == [("一括処理を実行", AVI_GUIDANCE)]
    assert scans == []
    assert dlg._thread is None
    assert dlg.btn_run.isEnabled()
    assert not out_dir.exists()
    assert "予期しない問題" not in dlg.log_view.toPlainText()
    dlg.deleteLater()


@pytest.mark.parametrize(
    ("steps", "write_avi"),
    [
        ([], False),
        ([], True),
        ([BCAdjustStep(enabled=False)], True),
        ([GaussianBlurStep(enabled=False)], False),
    ],
    ids=["empty", "empty-with-avi", "disabled-range-with-avi", "disabled-blur"],
)
def test_pipeline_without_enabled_step_stops_before_scan_without_creating_output_folder(
    app, tmp_path, monkeypatch, steps, write_avi,
):
    """A pipeline without enabled steps is rejected before task discovery.

    This check comes before the AVI check, so a pipeline with nothing enabled
    gets this guidance even when the AVI output is selected.
    """
    source_root = tmp_path / "input"
    _write_series(source_root)
    out_dir = tmp_path / "processed"
    dlg, warnings = _dialog_for(ProcessingPipeline(steps=steps), monkeypatch)
    scans: list[bool] = []
    original_scan = dlg._scan_tasks_silently

    def recording_scan(*args, **kwargs):
        scans.append(True)
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(dlg, "_scan_tasks_silently", recording_scan)
    dlg.input_root_edit.setText(str(source_root))
    dlg.tiff_dir_edit.setText(str(out_dir))
    dlg.write_tfolder_box.setChecked(True)
    dlg.write_avi_box.setChecked(write_avi)

    dlg._on_run()

    assert warnings == [("一括処理を実行", NO_STEP_GUIDANCE)]
    assert scans == []
    assert dlg._thread is None
    assert dlg.btn_run.isEnabled()
    assert not out_dir.exists()
    assert "予期しない問題" not in dlg.log_view.toPlainText()
    dlg.deleteLater()


@pytest.mark.parametrize(
    ("steps", "write_avi"),
    [
        ([GaussianBlurStep(), BCAdjustStep()], True),
        ([GaussianBlurStep()], False),
    ],
    ids=["avi-with-range-step", "tiff-only-without-range-step"],
)
def test_supported_output_choices_continue_to_the_task_scan(
    app, monkeypatch, steps, write_avi,
):
    dlg, warnings = _dialog_for(ProcessingPipeline(steps=steps), monkeypatch)
    scans: list[bool] = []

    def stop_at_scan(*_args, **_kwargs):
        scans.append(True)
        return None  # Isolate the preflight checks from task discovery.

    monkeypatch.setattr(dlg, "_scan_tasks_silently", stop_at_scan)
    dlg.write_tfolder_box.setChecked(True)
    dlg.write_avi_box.setChecked(write_avi)

    dlg._on_run()

    assert scans == [True]
    assert warnings == []
    assert dlg._thread is None
    dlg.deleteLater()


def test_preflight_uses_the_dialog_current_pipeline(app, monkeypatch):
    """The check follows the pipeline the batch will actually use."""
    dlg, warnings = _dialog_for(
        ProcessingPipeline(steps=[GaussianBlurStep(), BCAdjustStep()]), monkeypatch
    )
    monkeypatch.setattr(dlg, "_scan_tasks_silently", lambda *_a, **_k: None)
    dlg.pipeline = ProcessingPipeline(steps=[GaussianBlurStep()])
    dlg.write_avi_box.setChecked(True)

    dlg._on_run()

    assert warnings == [("一括処理を実行", AVI_GUIDANCE)]
    dlg.deleteLater()


def test_run_uses_a_copy_that_later_window_edits_do_not_change(
    app, tmp_path, monkeypatch,
):
    """The dialog is non-modal; the window's live steps must not reach the run."""
    from src.gui.preprocess import batch_dialog as dialog_module
    from src.preprocess.batch import BatchTask

    live = ProcessingPipeline(steps=[GaussianBlurStep(sigma=1.0), BCAdjustStep()])
    dlg, warnings = _dialog_for(live, monkeypatch)
    task = BatchTask(name="t0", input_path=tmp_path / "in0",
                     output_tiff_folder=tmp_path / "out0")
    monkeypatch.setattr(dlg, "_scan_tasks_silently", lambda *_a, **_k: [task])
    monkeypatch.setattr(dialog_module.BatchThread, "start", lambda _self: None)
    dlg.write_tfolder_box.setChecked(True)
    dlg.write_avi_box.setChecked(True)

    dlg._on_run()

    assert warnings == []
    used = dlg._thread.pipeline
    assert used is not live
    assert all(a is not b for a, b in zip(used.steps, live.steps))
    assert used.to_json() == live.to_json()
    live.steps[0].sigma = 5.0          # e.g. a spin-box edit during the run
    live.steps[1].enabled = False
    assert used.steps[0].sigma == 1.0
    assert used.steps[1].enabled
    dlg._thread = None
    dlg.deleteLater()


def test_pipeline_summary_uses_the_step_titles_of_the_processing_window(app):
    """Guidance names [Display range]; the summary must show the same title."""
    dlg = BatchDialog(ProcessingPipeline(steps=[GaussianBlurStep(), BCAdjustStep()]))
    assert dlg._format_pipeline() == ["✓ ガウシアンブラー", "✓ 表示輝度範囲の測定"]
    dlg.deleteLater()


@pytest.mark.parametrize(
    ("write_tiff", "write_avi"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["numbered-only", "with-single-tiff", "with-avi", "with-single-tiff-and-avi"],
)
def test_three_level_layout_refuses_a_checked_numbered_tiff_output(
    app, tmp_path, monkeypatch, write_tiff, write_avi,
):
    """Discovery cannot write numbered TIFF folders; never drop that choice silently."""
    sequence = tmp_path / "group_a" / "series_a" / "tif"
    sequence.mkdir(parents=True)
    tifffile.imwrite(str(sequence / "Img000000.tif"), np.zeros((4, 4), np.float32))
    dlg, warnings = _dialog_for(ProcessingPipeline(steps=[GaussianBlurStep()]), monkeypatch)
    dlg.input_root_edit.setText(str(tmp_path))
    dlg.discovery_combo.setCurrentIndex(1)
    dlg.write_tfolder_box.setChecked(True)
    dlg.write_tiff_box.setChecked(write_tiff)
    dlg.write_avi_box.setChecked(write_avi)

    assert dlg._scan_tasks_silently(complain=True) is None
    assert [title for title, _body in warnings] == ["入力を検索"]
    assert "連番TIFFフォルダへ出力できません" in warnings[0][1]

    dlg.write_tfolder_box.setChecked(False)
    dlg.write_tiff_box.setChecked(True)
    tasks = dlg._scan_tasks_silently(complain=True)
    assert tasks is not None and len(tasks) == 1
    assert tasks[0].output_tiff_folder is None
    dlg.deleteLater()


def test_ellipsis_browse_buttons_are_named_after_the_dialog_they_open(app, monkeypatch):
    """The three buttons that show only an ellipsis need a tooltip and an accessible name.

    Clicking each button records the title of the dialog it opens, so every name
    is checked against what its button does and the check does not depend on the
    order in which the buttons were created.
    """
    titles: list[str] = []

    def record_directory(_parent, title, *_args, **_kwargs):
        titles.append(title)
        return ""

    def record_file(_parent, title, *_args, **_kwargs):
        titles.append(title)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", record_directory)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", record_file)
    expected = {
        "ja": {"入力ルートを選択", "TIFF 出力ディレクトリを選択", "ログファイル"},
        "en": {"Select input root", "Select TIFF output folder", "Log file"},
    }
    previous = get_language()
    dialogs = []
    try:
        for language, names in expected.items():
            set_language(language)
            dlg = BatchDialog(ProcessingPipeline(steps=[GaussianBlurStep()]))
            dialogs.append(dlg)
            buttons = dlg.findChildren(QPushButton, "IconButton")
            assert len(buttons) == 3
            seen = set()
            for button in buttons:
                titles.clear()
                button.click()
                assert button.toolTip() != ""
                assert button.accessibleName() == button.toolTip()
                assert titles == [button.toolTip()]
                seen.add(button.toolTip())
            assert seen == names
    finally:
        set_language(previous)
        for dlg in dialogs:
            dlg.deleteLater()


def test_avi_guidance_is_translated():
    previous = get_language()
    try:
        set_language("en")
        assert tr(AVI_GUIDANCE) == (
            "The review AVI requires an enabled “Display range” step.\n"
            "Add or enable this step, or clear “8-bit AVI (for review)”."
        )
        assert tr("表示輝度範囲の測定") == "Display range"
        assert tr("8-bit AVI（確認用）") == "8-bit AVI (for review)"
        assert tr(NO_STEP_GUIDANCE) == (
            "No image-processing steps are enabled.\n"
            "Add or enable a step in the image-processing window, "
            "or load saved settings."
        )
    finally:
        set_language(previous)
