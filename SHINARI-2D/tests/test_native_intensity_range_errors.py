"""Reject intensity overflows without misreporting them as source NaN/Inf."""

import numpy as np
import pytest
import tifffile

from src.core.dic_engine import (
    DICParameters, apply_intensity_normalization, compute_intensity_normalization,
    to_native_float32,
)
from src.core.io_handler import ImageLoader
from src.core.input_errors import ImagingUserError
from src.gui.app_window import AnalysisThread
from src.gui import batch_panel
from src.i18n import tr


@pytest.mark.parametrize("value", [1e300, -1e300])
def test_finite_float64_file_is_not_replaced_as_original_infinity(tmp_path, value):
    source = np.full((32, 32), value, dtype=np.float64)
    path = tmp_path / "frames"
    path.mkdir()
    tifffile.imwrite(path / "frame000.tif", source, photometric="minisblack")
    loader = ImageLoader.from_folder(str(path))
    try:
        assert loader.count_nonfinite(0) == 0
        with pytest.raises(ImagingUserError, match="float32") as captured:
            loader.get_analysis_frame(0, mode="native")
        assert str(captured.value).splitlines()[1] == tr(
            "float32 で扱える値に変換した画像を用意してから、もう一度解析してください。")
        assert loader.nonfinite_pixel_counts() == {
            "nan": 0, "positive_infinity": 0, "negative_infinity": 0, "frames": 0,
        }
        np.testing.assert_array_equal(tifffile.imread(path / "frame000.tif"), source)
    finally:
        loader.close()


def test_representable_float64_and_source_nonfinite_values_keep_the_existing_cast():
    limit = float(np.finfo(np.float32).max)
    source = np.array([[limit, -limit, 1.0, np.nan, np.inf, -np.inf]], dtype=np.float64)
    np.testing.assert_array_equal(to_native_float32(source), source.astype(np.float32))
    rgba = np.ones((2, 2, 4), dtype=np.float64)
    rgba[..., 3] = 1e300
    converted = to_native_float32(rgba)
    np.testing.assert_array_equal(converted[..., :3], np.ones((2, 2, 3), dtype=np.float32))


def test_finite_reference_overflow_stops_before_nonfinite_matching():
    source = np.full((16, 16), np.float32(3e38), dtype=np.float32)
    source[:2] = np.float32(-3e38)
    before = source.tobytes()
    norm = compute_intensity_normalization(
        source, None, integer_source=False, source_dtype="float32", stage="before_preprocess",
    )
    with pytest.raises(ImagingUserError, match="明るさの変換") as captured:
        apply_intensity_normalization(source, norm)
    assert str(captured.value).splitlines()[1] == tr(
        "入力画像と補正値を確認してから、もう一度解析してください。")
    assert source.tobytes() == before


def test_later_frame_gain_overflow_stops_instead_of_publishing_infinity():
    reference = np.full((16, 16), np.float32(0.01), dtype=np.float32)
    reference[:2] = np.float32(-0.01)
    norm = compute_intensity_normalization(
        reference, None, integer_source=False, source_dtype="float32", stage="before_preprocess",
    )
    with pytest.raises(ImagingUserError, match="明るさの変換"):
        apply_intensity_normalization(np.full_like(reference, np.float32(3e38)), norm)


@pytest.mark.parametrize("dtype,values", [
    (np.float64, (1e300, 1e300)),
    (np.float32, (3e38, -3e38)),
])
def test_analysis_thread_reports_range_error_and_retains_no_completed_result(app, tmp_path, dtype, values):
    path = tmp_path / "frames"
    path.mkdir()
    source = np.full((32, 32), values[0], dtype=dtype)
    source[:4] = values[1]
    for index in range(2):
        tifffile.imwrite(path / f"frame{index:03d}.tif", source, photometric="minisblack")
    loader = ImageLoader.from_folder(str(path))
    thread = AnalysisThread(loader, DICParameters(subset_size=9, step_size=8, search_range=3))
    errors, done = [], []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(done.append)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            thread.run()
        assert len(errors) == 1
        assert "範囲を超え" in errors[0]
        assert "もう一度解析" in errors[0]
        assert not thread.results
        assert True not in done
    finally:
        loader.close()


@pytest.mark.parametrize("dtype,values,expected_message", [
    (np.float64, (1e300, 1e300),
     "画像の有限な画素値が float32 で扱える範囲を超えています。\n"
     "float32 で扱える値に変換した画像を用意してから、もう一度解析してください。"),
    (np.float32, (3e38, -3e38),
     "画像の値が明るさの変換で扱える範囲を超えました。\n"
     "入力画像と補正値を確認してから、もう一度解析してください。"),
])
def test_serial_batch_reports_full_range_error_without_a_saved_result(
    app, tmp_path, dtype, values, expected_message,
):
    path = tmp_path / "frames"
    path.mkdir()
    source = np.full((32, 32), values[0], dtype=dtype)
    source[:4] = values[1]
    for index in range(2):
        tifffile.imwrite(path / f"frame{index:03d}.tif", source, photometric="minisblack")
    save_root = tmp_path / "saved"
    save_root.mkdir()
    job = batch_panel.BatchJob(
        path=path, fps=30.0, start_frame=0, end_frame=2, step=1, n_source_frames=2,
    )
    thread = batch_panel.BatchAnalysisThread(
        jobs=[job], params=DICParameters(subset_size=9, step_size=8, search_range=3),
        save_root=save_root, export_strain=False, export_displacement=False,
    )
    errors, finished = [], []
    thread.job_error.connect(lambda index, message: errors.append((index, message)))
    thread.job_finished.connect(lambda index, result: finished.append((index, result)))
    with np.errstate(over="ignore", invalid="ignore"):
        thread._run_serial()
    assert errors == [(0, tr(expected_message))]
    assert finished == []
    assert not list(save_root.glob("*.dicproj"))
