"""Check guidance for selected image-processing settings and input failures.
Synthetic TIFF inputs exercise integrated results, directly run export workers,
batch-source preparation, and Japanese/English message mappings.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QMessageBox

from src.core import imaging
from src.core.input_errors import ImagingUserError
from src.gui.user_errors import (
    ANALYSIS,
    EXPORT,
    PREVIEW,
    background_image_message,
    reference_image_out_of_range_message,
    roi_outside_image_message,
    user_error_message,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import (
    BackgroundImageMissingError,
    BackgroundSizeMismatchError,
    BCAdjustStep,
    FixedPatternRemovalStep,
    I0CorrectionStep,
    ReferenceImageOutOfRangeError,
    RoiOutsideImageError,
)

# One input: the next action is to fix the area for this input.
_BC_GUIDANCE = (
    "［表示輝度範囲の測定］の範囲が、入力の画像からはみ出しています。\n"
    "左端・上端・幅・高さをすべて0（画像全体）にするか、画像処理画面で範囲を選び直してください。"
)
_FP_GUIDANCE = (
    "［固定パターン除去］の範囲が、入力の画像からはみ出しています。\n"
    "画像処理画面の［補正範囲を選択］で範囲を選び直すか、この工程を無効にしてください。"
)
_REF_GUIDANCE = (
    "［表示輝度範囲の測定］の［基準画像番号］が、入力の画像の枚数以上です。\n"
    "基準画像番号を0にするか、画像の枚数より小さい番号にしてください。"
)
_BG_SIZE_GUIDANCE = (
    "［I0 補正］の背景画像の大きさが、入力の画像と違います。\n"
    "入力と同じ大きさの背景画像を［背景画像］で選び直してください。"
)
_BG_MISSING_GUIDANCE = (
    "［I0 補正］の背景画像が見つかりません。\n"
    "［背景画像］でファイルを選び直してから実行してください。"
)
_NOT_FOUND_GUIDANCE = "指定したファイルまたはフォルダが見つかりません。"
_FOREIGN_OUTPUT_GUIDANCE = (
    "画像処理の出力先「{name}」は、SHINARI-2Dが作成したフォルダではないため上書きできません。"
)
# Several series: the batch dialog of the image-processing window.
_SERIES_WORDING = "この系列の画像からはみ出しています。"
_GENERAL_ANALYSIS = "解析を完了できませんでした。"
_GENERAL_SETTINGS = "現在の入力または設定では処理を続けられません。"
_JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


@pytest.fixture
def small_stack(tmp_path):
    path = tmp_path / "small_48x64.tif"
    data = np.random.default_rng(2).uniform(1, 8, (4, 48, 64)).astype(np.float32)
    tifffile.imwrite(str(path), data, photometric="minisblack")
    return path


def _too_large_bc_pipeline() -> ProcessingPipeline:
    return ProcessingPipeline(steps=[
        BCAdjustStep(roi_x=10, roi_y=10, roi_width=100, roi_height=80),
    ])


def _reference_beyond_input_pipeline() -> ProcessingPipeline:
    # The small_stack fixture has 4 images (numbers 0-3).
    return ProcessingPipeline(steps=[BCAdjustStep(ref_slice=10)])


def _background(folder: Path, height: int, width: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "background.tif"
    tifffile.imwrite(
        str(path), np.full((height, width), 4.0, dtype=np.float32),
        photometric="minisblack",
    )
    return path


def _mismatched_background_pipeline(tmp_path: Path) -> ProcessingPipeline:
    # The small_stack fixture has 48 x 64 images; the background is 24 x 32.
    return ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path=str(_background(tmp_path / "bg", 24, 32))),
    ])


def _shown_by_image_processing_tab(main_window, monkeypatch, result) -> str:
    """Apply a failed imaging result on the Image processing tab; return the dialog text."""
    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *a, **kw: shown.append(str(text)))
    main_window._apply_imaging_result(result)
    assert len(shown) == 1
    assert main_window._imaging_panel._lbl_status.text() == shown[0]
    return shown[0]


def _standalone_export_failure(small_stack: Path, pipeline, tmp_path: Path, *, ref_slice=0):
    import src.gui.preprocess.main_window as mw

    errors: list[str] = []
    thread = mw.ExportThread(
        pipeline=pipeline,
        stack=ImageStack.from_path(str(small_stack)),
        ref_slice=ref_slice,
        mode="tiff",
        out_tiff=tmp_path / "out.tif",
    )
    thread.failed.connect(errors.append)
    thread.run()
    assert len(errors) == 1
    assert not (tmp_path / "out.tif").exists()
    return errors[0]


def _batch_job_failure(source: Path, pipeline) -> BaseException:
    import src.gui.batch_panel as batch_module

    preset = {"imaging": {"enabled": True, "pipeline": json.loads(pipeline.to_json())}}
    with pytest.raises(Exception) as info:
        batch_module._prepare_batch_imaging_sources(source, None, preset)
    return info.value


# ---------------------------------------------------------------------------
# Step area beyond the input images
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("context", [ANALYSIS, PREVIEW, EXPORT])
def test_user_error_message_names_the_step(context):
    bc = RoiOutsideImageError("ROI extends beyond the image", step_name="bc_adjust")
    fp = RoiOutsideImageError(
        "ROI extends beyond the image", step_name="fixed_pattern_removal")
    assert user_error_message(bc, context=context) == _BC_GUIDANCE
    assert user_error_message(fp, context=context) == _FP_GUIDANCE
    wrapped = RuntimeError("image processing failed")
    wrapped.__cause__ = bc
    assert user_error_message(wrapped, context=context) == _BC_GUIDANCE
    for message in (_BC_GUIDANCE, _FP_GUIDANCE):
        assert len(message.splitlines()) == 2
        # One input: no series to choose from, so the series wording is not used.
        assert _SERIES_WORDING not in message
        assert "画像処理画面" in message
    # Other value errors keep their usual guidance.
    assert roi_outside_image_message(ValueError("other")) is None


def test_single_input_guidance_is_translated():
    from src.i18n_catalog import EN

    for key, labels in (
        (_BC_GUIDANCE, ("“Display range”",)),
        (_FP_GUIDANCE, ("“Fixed-pattern removal”", "“Select correction region”")),
    ):
        english = EN[key]
        assert len(english.splitlines()) == 2
        for label in labels:
            assert label in english
        assert "series" not in english
        assert not _JAPANESE.search(english)
    # The labels are the ones on the screen.
    assert EN["表示輝度範囲の測定"] == "Display range"
    assert EN["固定パターン除去"] == "Fixed-pattern removal"
    assert EN["補正範囲を選択"] == "Select correction region"


def test_batch_dialog_of_image_processing_window_keeps_the_series_wording():
    """Check series-specific recovery wording from the image-processing batch formatter."""
    from src.gui.preprocess.batch_dialog import batch_failure_message
    from src.preprocess.batch import (
        ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE,
        ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    )

    bc_series = batch_failure_message(ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE)
    fp_series = batch_failure_message(ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE)
    assert bc_series.startswith("［表示輝度範囲の測定］の範囲が、" + _SERIES_WORDING)
    assert fp_series.startswith("［固定パターン除去］の範囲が、" + _SERIES_WORDING)
    for message in (bc_series, fp_series):
        assert "同じ大きさの画像の系列だけで実行してください" in message
        assert len(message.splitlines()) == 2
    assert {bc_series, fp_series}.isdisjoint({_BC_GUIDANCE, _FP_GUIDANCE})


def test_image_processing_tab_explains_area_outside_the_images(
    main_window, small_stack, monkeypatch,
):
    result = imaging.run_imaging(
        small_stack, _too_large_bc_pipeline().to_json(), use_cache=False)
    assert not result.ok
    assert isinstance(result.error, RoiOutsideImageError)

    shown = _shown_by_image_processing_tab(main_window, monkeypatch, result)

    assert shown == _BC_GUIDANCE
    assert _GENERAL_ANALYSIS not in shown


def test_standalone_window_export_explains_area_outside_the_images(
    app, small_stack, tmp_path,
):
    error = _standalone_export_failure(small_stack, _too_large_bc_pipeline(), tmp_path)
    assert error == _BC_GUIDANCE


def test_batch_analysis_job_explains_area_outside_the_images(small_stack):
    pipeline = ProcessingPipeline(steps=[
        FixedPatternRemovalStep(
            mode="subtract", n_sample_frames=4,
            roi_x=0, roi_y=0, roi_width=100, roi_height=80),
    ])
    error = _batch_job_failure(small_stack, pipeline)
    assert isinstance(error, RuntimeError)
    # Check guidance conversion for the captured batch-source error.
    assert user_error_message(error, context=ANALYSIS) == _FP_GUIDANCE


# ---------------------------------------------------------------------------
# Display range reference image number beyond the input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("context", [ANALYSIS, PREVIEW, EXPORT])
def test_user_error_message_names_the_reference_image_number(context):
    error = ReferenceImageOutOfRangeError(
        "measure_bc: ref_slice=10 out of range [0, 4)", ref_slice=10, n_frames=4)
    message = user_error_message(error, context=context)
    assert message == _REF_GUIDANCE
    assert len(message.splitlines()) == 2
    wrapped = RuntimeError("image processing failed")
    wrapped.__cause__ = error
    assert user_error_message(wrapped, context=context) == _REF_GUIDANCE
    # Other value errors, including a negative number, keep their usual guidance.
    assert reference_image_out_of_range_message(ValueError("other")) is None
    negative = ValueError("measure_bc: ref_slice=-1 out of range [0, 4)")
    assert user_error_message(negative, context=context) != _REF_GUIDANCE


def test_reference_image_number_guidance_is_translated():
    from src.i18n_catalog import EN

    english = EN[_REF_GUIDANCE]
    assert len(english.splitlines()) == 2
    # The step and field are quoted with their names on the screen.
    assert "“Display range”" in english and "“Image index”" in english
    assert EN["表示輝度範囲の測定"] == "Display range"
    assert EN["基準画像番号:"] == "Image index:"
    assert not _JAPANESE.search(english)


def test_image_processing_tab_explains_reference_image_beyond_input(
    main_window, small_stack, monkeypatch,
):
    result = imaging.run_imaging(
        small_stack, _reference_beyond_input_pipeline().to_json(), use_cache=False)
    assert not result.ok
    assert isinstance(result.error, ReferenceImageOutOfRangeError)

    shown = _shown_by_image_processing_tab(main_window, monkeypatch, result)

    assert shown == _REF_GUIDANCE
    assert _GENERAL_ANALYSIS not in shown


def test_standalone_window_export_explains_reference_image_beyond_input(
    app, small_stack, tmp_path,
):
    error = _standalone_export_failure(
        small_stack, _reference_beyond_input_pipeline(), tmp_path, ref_slice=10)
    assert error == _REF_GUIDANCE
    assert _GENERAL_SETTINGS not in error


def test_batch_analysis_job_explains_reference_image_beyond_input(small_stack):
    error = _batch_job_failure(small_stack, _reference_beyond_input_pipeline())
    assert user_error_message(error, context=ANALYSIS) == _REF_GUIDANCE


# ---------------------------------------------------------------------------
# I0 correction background image that does not fit the input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("context", [ANALYSIS, PREVIEW, EXPORT])
def test_user_error_message_names_the_background_image(context):
    mismatch = BackgroundSizeMismatchError(
        "Background shape (24, 32) does not match input frame shape (48, 64).")
    assert user_error_message(mismatch, context=context) == _BG_SIZE_GUIDANCE
    wrapped = RuntimeError("image processing failed")
    wrapped.__cause__ = mismatch
    assert user_error_message(wrapped, context=context) == _BG_SIZE_GUIDANCE
    # A missing background file names the step instead of the general
    # "file or folder not found" text of its FileNotFoundError base class.
    missing = BackgroundImageMissingError("Background image not found: bg.tif")
    assert user_error_message(missing, context=context) == _BG_MISSING_GUIDANCE
    for message in (_BG_SIZE_GUIDANCE, _BG_MISSING_GUIDANCE):
        assert len(message.splitlines()) == 2
        assert "この系列" not in message
    assert background_image_message(ValueError("other")) is None
    assert background_image_message(FileNotFoundError("other")) is None


def test_background_image_guidance_is_translated():
    from src.i18n_catalog import EN

    for key in (_BG_SIZE_GUIDANCE, _BG_MISSING_GUIDANCE):
        english = EN[key]
        assert len(english.splitlines()) == 2
        assert "“Flat-field correction (I/I0)”" in english and "“Flat-field image (I0)”" in english
        assert "series" not in english
        assert not _JAPANESE.search(english)
    assert EN["I0 補正"] == "Flat-field correction (I/I0)"


def test_image_processing_tab_explains_background_size_mismatch(
    main_window, small_stack, tmp_path, monkeypatch,
):
    result = imaging.run_imaging(
        small_stack, _mismatched_background_pipeline(tmp_path).to_json(),
        use_cache=False)
    assert not result.ok
    assert isinstance(result.error, BackgroundSizeMismatchError)

    shown = _shown_by_image_processing_tab(main_window, monkeypatch, result)

    assert shown == _BG_SIZE_GUIDANCE
    assert _GENERAL_ANALYSIS not in shown


def test_standalone_window_export_explains_background_size_mismatch(
    app, small_stack, tmp_path,
):
    error = _standalone_export_failure(
        small_stack, _mismatched_background_pipeline(tmp_path), tmp_path)
    assert error == _BG_SIZE_GUIDANCE
    assert _GENERAL_SETTINGS not in error


def test_batch_analysis_job_explains_background_size_mismatch(small_stack, tmp_path):
    error = _batch_job_failure(small_stack, _mismatched_background_pipeline(tmp_path))
    assert user_error_message(error, context=ANALYSIS) == _BG_SIZE_GUIDANCE


# ---------------------------------------------------------------------------
# Other failures of the integrated image processing keep a specific cause
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("context", [ANALYSIS, PREVIEW, EXPORT])
def test_imaging_user_error_guidance_is_shown_unchanged(context):
    error = ImagingUserError("原因を示す1行目。\n次の操作を示す2行目。")
    assert user_error_message(error, context=context) == error.guidance
    wrapped = RuntimeError("image processing failed")
    wrapped.__cause__ = error
    assert user_error_message(wrapped, context=context) == error.guidance
    # Check that missing guidance still produces a nonempty message.
    assert user_error_message(ImagingUserError(), context=context) != ""


def test_image_processing_tab_explains_missing_input(main_window, tmp_path, monkeypatch):
    """Check not-found guidance for a nonexistent path under tmp_path."""
    missing = tmp_path / "unplugged_drive" / "movie.avi"
    result = imaging.run_imaging(
        missing, _too_large_bc_pipeline().to_json(),
        out_dir=tmp_path / "out", use_cache=False)
    assert not result.ok
    assert isinstance(result.error, FileNotFoundError)

    shown = _shown_by_image_processing_tab(main_window, monkeypatch, result)

    assert shown.startswith(_NOT_FOUND_GUIDANCE)
    assert len(shown.splitlines()) == 2
    assert _GENERAL_ANALYSIS not in shown


def test_batch_analysis_job_explains_missing_input(tmp_path):
    missing = tmp_path / "unplugged_drive" / "movie.avi"
    error = _batch_job_failure(missing, _too_large_bc_pipeline())
    assert isinstance(error, FileNotFoundError)
    assert user_error_message(error, context=ANALYSIS).startswith(_NOT_FOUND_GUIDANCE)


def test_run_imaging_explains_an_output_folder_it_did_not_make(small_stack, tmp_path):
    foreign = tmp_path / "results"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("not a SHINARI-2D cache", encoding="utf-8")
    pipeline = ProcessingPipeline(steps=[BCAdjustStep()])

    result = imaging.run_imaging(
        small_stack, pipeline.to_json(), out_dir=foreign, use_cache=False)

    assert not result.ok
    assert isinstance(result.error, ImagingUserError)
    message = user_error_message(result.error, context=ANALYSIS)
    assert message.startswith(_FOREIGN_OUTPUT_GUIDANCE.format(name="results"))
    assert len(message.splitlines()) == 2
    assert (foreign / "notes.txt").read_text(encoding="utf-8") == "not a SHINARI-2D cache"
