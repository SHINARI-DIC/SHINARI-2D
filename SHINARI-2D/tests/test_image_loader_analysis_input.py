"""Original image values remain separate from the legacy display mapping."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.native_input_support import (
    write_mjpg_avi, write_multipage_tiff, write_png_folder, write_tiff_folder,
)
from src.core.io_handler import (
    AnalysisFrameDtypeError, ImageLoader, iter_analysis_frames,
    legacy_uint8_from_decoded, loader_display_image, loader_native_dtype_stop,
    loader_sequence_dtype_names, loader_source_dtype_name, native_analysis_array,
    probe_source_dtype_name, read_analysis_frame, replace_nonfinite,
)


def _images(dtype, count=3, channels=None):
    rng = np.random.default_rng(20261008)
    shape = (count, 48, 64) + (() if channels is None else (channels,))
    if np.issubdtype(dtype, np.integer):
        values = rng.integers(100, 4000 if dtype == np.uint16 else 256, shape)
    else:
        values = rng.uniform(2.2, 3.4, shape)
    return list(values.astype(dtype))


def _write_source(tmp_path, frames, kind="folder"):
    path = tmp_path / ("frames.tif" if kind == "multipage" else "frames")
    if kind == "multipage":
        write_multipage_tiff(path, frames)
    elif kind == "png":
        write_png_folder(path, frames)
    else:
        write_tiff_folder(path, frames)
    return path


@pytest.mark.parametrize("kind", ["folder", "multipage"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_native_values_equal_file(tmp_path, kind, dtype):
    images = _images(dtype)
    loader = ImageLoader(str(_write_source(tmp_path, images, kind)))
    try:
        assert loader.total_frames() == len(images)
        for index, expected in enumerate(images):
            actual = loader.get_analysis_frame(index, mode="native")
            assert actual.dtype == np.float32
            assert not actual.flags.writeable
            np.testing.assert_array_equal(actual, expected.astype(np.float32))
        for actual, expected in zip(loader.analysis_frames(mode="native"), images, strict=True):
            assert not actual.flags.writeable
            np.testing.assert_array_equal(actual, expected.astype(np.float32))
    finally:
        loader.close()


def test_native_png16_values_equal_file(tmp_path):
    images = _images(np.uint16)
    loader = ImageLoader(str(_write_source(tmp_path, images, "png")))
    try:
        for index, expected in enumerate(images):
            actual = loader.get_analysis_frame(index, mode="native")
            assert actual.dtype == np.float32
            assert not actual.flags.writeable
            np.testing.assert_array_equal(actual, expected.astype(np.float32))
    finally:
        loader.close()


def test_native_uint8_is_get_frame(tmp_path):
    images = _images(np.uint8)
    for kind in ("folder", "png", "video"):
        if kind == "video":
            path = tmp_path / "frames.avi"
            write_mjpg_avi(path, images)
        else:
            path = _write_source(tmp_path / kind, images, kind)
        loader = ImageLoader(str(path))
        try:
            for index in range(len(images)):
                actual = loader.get_analysis_frame(index, mode="native")
                assert actual.dtype == np.uint8
                assert actual.flags.writeable
                np.testing.assert_array_equal(actual, loader.get_frame(index))
            for actual, expected in zip(
                loader.analysis_frames(mode="native"), loader.frames(), strict=True,
            ):
                np.testing.assert_array_equal(actual, expected)
        finally:
            loader.close()


@pytest.mark.parametrize("dtype,channels", [
    (np.uint16, None), (np.float32, None), (np.float64, None), (np.uint16, 4),
])
def test_legacy_mode_is_get_frame(tmp_path, dtype, channels):
    images = _images(dtype, channels=channels)
    loader = ImageLoader(str(_write_source(tmp_path, images)))
    try:
        for index in range(len(images)):
            np.testing.assert_array_equal(
                loader.get_analysis_frame(index, mode="legacy_uint8"), loader.get_frame(index),
            )
    finally:
        loader.close()


@pytest.mark.parametrize("dtype,channels", [
    (np.uint16, None), (np.float32, None), (np.float64, None),
    (np.uint16, 4), (np.float32, 4),
])
def test_get_frame_matches_formula(tmp_path, dtype, channels):
    images = _images(dtype, channels=channels)
    for frame in images:
        frame[0, :3] = (0, 1, 60000) if channels is None else 0
        if np.issubdtype(dtype, np.floating):
            if channels is None:
                frame[1, :3] = (np.nan, np.inf, -np.inf)
            else:
                frame[1, :3, 0] = (np.nan, np.inf, -np.inf)
                frame[..., 3] = np.linspace(0, 1, frame.shape[1])
                frame[2, :3, 3] = (np.nan, np.inf, -np.inf)
    loader = ImageLoader(str(_write_source(tmp_path, images)))
    try:
        for index in range(len(images)):
            decoded = loader._decode_frame(index)
            color = decoded[..., :3] if channels == 4 else decoded
            actual = loader.get_frame(index)
            lower, upper = loader._float_display_range
            scaled = (color.astype(np.float32) - lower) / (upper - lower) * 255.0
            expected = np.nan_to_num(
                np.clip(scaled, 0, 255), nan=0.0, posinf=255.0, neginf=0.0,
            ).astype(np.uint8)
            if channels == 4:
                alpha = decoded[..., 3].astype(np.float32)
                alpha = alpha / float(np.iinfo(dtype).max) * 255.0 if dtype == np.uint16 else alpha * 255.0
                alpha = np.nan_to_num(np.clip(alpha, 0, 255), nan=0.0, posinf=255.0, neginf=0.0).astype(np.uint8)
                expected = np.concatenate((expected, alpha[..., None]), axis=-1)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                legacy_uint8_from_decoded(decoded.astype(np.float32), lower, upper, source_dtype=dtype),
                expected,
            )
    finally:
        loader.close()


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_display_image_of_native_equals_get_frame(tmp_path, dtype):
    images = _images(dtype)
    path = _write_source(tmp_path, images)
    native, legacy = ImageLoader(str(path)), ImageLoader(str(path))
    try:
        legacy.get_frame(0)
        for index in range(len(images)):
            actual = native.display_image(native.get_analysis_frame(index, mode="native"), mode="native")
            np.testing.assert_array_equal(actual, legacy.get_frame(index))
    finally:
        native.close()
        legacy.close()


def test_nonfinite_replaced_and_counted(tmp_path):
    images = _images(np.float32, count=4)
    for index in (1, 3):
        images[index][0, :3] = (np.nan, np.inf, -np.inf)
    loader = ImageLoader(str(_write_source(tmp_path, images)))
    try:
        assert loader.count_nonfinite(1) == 3
        assert loader.count_nonfinite(0) == 0
        assert loader.high_bit_display_metadata() is None
        for _ in range(2):
            frames = list(loader.analysis_frames(mode="native"))
            lower, upper = loader.ensure_display_range()
            assert all(np.isfinite(frame).all() for frame in frames)
            for index in (1, 3):
                np.testing.assert_array_equal(frames[index][0, :3], np.float32([lower, upper, lower]))
            assert loader.nonfinite_pixel_counts() == {
                "nan": 2, "positive_infinity": 2, "negative_infinity": 2, "frames": 2,
            }
        loader.get_analysis_frame(1, mode="native")
        assert loader.nonfinite_pixel_counts()["frames"] == 2
        list(loader.analysis_frames(mode="legacy_uint8"))
        assert loader.nonfinite_pixel_counts() == {
            "nan": 0, "positive_infinity": 0, "negative_infinity": 0, "frames": 0,
        }
    finally:
        loader.close()


def _mixed_images():
    images = _images(np.float32, count=4)
    images[2] = _images(np.uint16)[0]
    return images


def test_dtype_change_stops_sequence(tmp_path):
    loader = ImageLoader(str(_write_source(tmp_path, _mixed_images())))
    try:
        for _ in range(2):
            assert len(list(loader.analysis_frames(mode="native"))) == 2
            assert loader.native_dtype_stop() == {
                "frame_index": 2, "expected_dtype": "float32", "found_dtype": "uint16",
            }
            loader.native_dtype_stop()["frame_index"] = -1
        list(loader.analysis_frames(mode="legacy_uint8"))
        assert loader.native_dtype_stop() is None
    finally:
        loader.close()


def test_dtype_change_in_random_access_raises(tmp_path):
    loader = ImageLoader(str(_write_source(tmp_path, _mixed_images())))
    try:
        with pytest.raises(AnalysisFrameDtypeError) as caught:
            loader.get_analysis_frame(2, mode="native")
        assert caught.value.index == 2
        assert caught.value.expected_dtype == "float32"
        assert caught.value.found_dtype == "uint16"
    finally:
        loader.close()


def test_sequence_dtype_names(tmp_path):
    for label, images, expected in (
        ("float", _images(np.float32, count=5), ("float32",) * 3),
        ("mixed", [_images(np.uint8)[0]] + _images(np.uint16, count=4), ("uint8", "uint16", "uint16")),
    ):
        loader = ImageLoader(str(_write_source(tmp_path / label, images)))
        try:
            assert loader.sequence_dtype_names() == expected
            assert loader.high_bit_display_metadata() is None
            assert loader._source_dtype is None
        finally:
            loader.close()
    path = tmp_path / "frames.avi"
    write_mjpg_avi(path, _images(np.uint8))
    loader = ImageLoader(str(path))
    try:
        assert loader.sequence_dtype_names() == ("uint8",)
    finally:
        loader.close()


def test_unknown_mode_raises(tmp_path):
    loader = ImageLoader(str(_write_source(tmp_path, _images(np.float32))))
    try:
        with pytest.raises(ValueError, match="unsupported analysis input mode: x"):
            loader.get_analysis_frame(0, mode="x")
        frames = loader.analysis_frames(mode="x")
        with pytest.raises(ValueError, match="unsupported analysis input mode: x"):
            next(frames)
    finally:
        loader.close()


def test_ensure_display_range_uses_first_selected_frame(tmp_path):
    images = _images(np.float32, count=4)
    loader = ImageLoader(str(_write_source(tmp_path, images)))
    try:
        loader.get_analysis_frame(2, mode="native")
        assert loader.ensure_display_range() == tuple(float(np.percentile(images[0], q)) for q in (1.0, 99.0))
        ranged = loader.with_range(start=1)
        try:
            assert ranged._source_dtype is None
            assert ranged._float_display_range is None
            assert ranged.ensure_display_range() == tuple(float(np.percentile(images[1], q)) for q in (1.0, 99.0))
        finally:
            ranged.close()
    finally:
        loader.close()


def test_helpers_fall_back_for_plain_loader():
    frame = np.zeros((4, 5), dtype=np.uint8)
    loader = SimpleNamespace(get_frame=lambda index: frame, frames=lambda: iter([frame]), total_frames=lambda: 1)
    assert read_analysis_frame(loader, 0, "native") is frame
    assert next(iter_analysis_frames(loader, "native")) is frame
    assert loader_source_dtype_name(loader) is None
    assert loader_sequence_dtype_names(loader) == ()
    assert loader_native_dtype_stop(loader) is None
    assert loader_display_image(loader, frame, "native") is frame
    loader.get_analysis_frame = loader.analysis_frames = False
    assert read_analysis_frame(loader, 0, "native") is frame
    assert next(iter_analysis_frames(loader, "native")) is frame


def test_nonfinite_alpha_is_not_counted_or_replaced():
    frame = np.ones((4, 5, 4), dtype=np.float32)
    frame[0, 0] = (np.nan, np.inf, -np.inf, np.nan)
    frame[1, 1, 3] = np.inf
    actual, counts = replace_nonfinite(frame, 2.0, 3.0)
    assert counts == (1, 1, 1)
    np.testing.assert_array_equal(actual[0, 0, :3], [2, 3, 2])
    np.testing.assert_array_equal(actual[..., 3], frame[..., 3])
    assert np.isnan(frame[0, 0, 0])
    finite = np.ones((4, 5), dtype=np.float32)
    assert replace_nonfinite(finite, 2, 3)[0] is finite
    assert native_analysis_array(finite) is finite
    integers = np.ones((4, 5), dtype=np.uint8)
    assert replace_nonfinite(integers, 2, 3)[0] is integers


def test_source_dtype_probe_and_empty_indices(tmp_path):
    images = _mixed_images()
    path = _write_source(tmp_path, images)
    assert probe_source_dtype_name(path, 2) == "uint16"
    assert probe_source_dtype_name(tmp_path / "missing") is None
    loader = ImageLoader(str(path), start=2, end=3)
    try:
        assert loader.source_dtype_name() == "uint16"
        assert loader.get_analysis_frame(-1, mode="native") is None
        assert loader.get_analysis_frame(1, mode="native") is None
    finally:
        loader.close()


@pytest.mark.parametrize("location", [(2, 2), (20, 20)])
def test_roi_cast_distinguishes_unused_overflow_from_source_nonfinite(tmp_path, location):
    from src.core.dic_engine import DICParameters, native_intensity_region
    from src.core.input_errors import ImagingUserError

    image = np.full((48, 64), 3.0, dtype=np.float64)
    image[location] = 1e300
    image[22, 22:25] = [np.nan, np.inf, -np.inf]
    before = image.tobytes()
    loader = ImageLoader(str(_write_source(tmp_path, [image])))
    loader._float_display_range = (2.0, 4.0)
    loader.set_analysis_intensity_region(native_intensity_region(
        DICParameters(subset_size=9, search_range=3), (16, 16, 32, 24)))
    try:
        if location == (20, 20):
            with pytest.raises(ImagingUserError, match="float32"):
                loader.get_analysis_frame(0, mode="native")
        else:
            result = loader.get_analysis_frame(0, mode="native")
            assert result[2, 2] == 0.0
            np.testing.assert_array_equal(result[22, 22:25], [2.0, 4.0, 2.0])
            assert loader.nonfinite_pixel_counts() == {
                "nan": 1, "positive_infinity": 1, "negative_infinity": 1, "frames": 1,
            }
            ranged = loader.with_range(0, 1)
            try:
                assert ranged.analysis_intensity_region == loader.analysis_intensity_region
            finally:
                ranged.close()
        assert image.tobytes() == before
    finally:
        loader.close()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_direct_engine_ignores_only_unused_new_overflow(dtype):
    from src.core.dic_engine import DICEngine, DICParameters
    clean = _images(dtype, count=1)[0]
    bad = clean.copy()
    bad[2, 2] = 1e300 if dtype == np.float64 else np.float32(3e38)
    outputs = []
    for current in (clean, bad):
        params = DICParameters(subset_size=9, step_size=8, search_range=3,
                               extra={"intensity_mode": "native"})
        engine = DICEngine(params)
        try:
            engine.set_reference_image(clean, (16, 16, 32, 24))
            outputs.append(engine.process_frame(current))
        finally:
            engine.close()
    for field in ("displacements", "correlation", "exx", "eyy", "exy"):
        assert getattr(outputs[0], field).tobytes() == getattr(outputs[1], field).tobytes(), field
