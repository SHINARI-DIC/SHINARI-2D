"""Intensity metadata describes the conversion used by the image reader."""

import json

import numpy as np
import pytest
import tifffile

from src.core.io_handler import ImageLoader


def test_percentile_metadata_is_captured_after_actual_read_and_stays_fixed(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    images = [np.arange(100, dtype=np.uint16).reshape(10, 10) + offset for offset in (0, 1000)]
    for index, image in enumerate(images):
        tifffile.imwrite(folder / f"{index}.tif", image)
    loader = ImageLoader.from_folder(str(folder))
    try:
        assert loader.high_bit_display_metadata() is None
        actual = loader.get_frame(1)
        metadata = loader.high_bit_display_metadata()
        lower, upper = np.percentile(images[1].astype(np.float32), [1, 99])
        assert metadata["lower_intensity"] == pytest.approx(lower, abs=2e-5)
        assert metadata["upper_intensity"] == pytest.approx(upper, abs=2e-5)
        assert metadata["range_source"] == "first_read_frame_percentiles_1_99"
        lower, upper = metadata["lower_intensity"], metadata["upper_intensity"]
        expected = np.clip((images[1].astype(np.float32) - lower) / (upper-lower) * 255, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(actual, expected)
        loader.get_frame(0)
        assert loader.high_bit_display_metadata() == metadata
        metadata["lower_intensity"] = -100
        assert loader.high_bit_display_metadata()["lower_intensity"] == lower
    finally:
        loader.close()


def test_embedded_and_inherited_ranges_keep_their_origin(tmp_path):
    path = tmp_path / "frame.tif"
    tifffile.imwrite(path, np.arange(100, dtype=np.float32).reshape(10, 10),
                     description=json.dumps({"shinari_display_min": 10, "shinari_display_max": 90}))
    source = ImageLoader.from_video(str(path))
    reference = ImageLoader.from_video(str(path))
    try:
        source.get_frame(0)
        reference.inherit_high_bit_display_range(source)
        record = source.high_bit_display_metadata()
        assert record["range_source"] == "embedded_display_range"
        assert (record["lower_intensity"], record["upper_intensity"]) == (10, 90)
        assert reference.high_bit_display_metadata() == record
    finally:
        source.close()
        reference.close()


def test_uint8_input_does_not_claim_high_bit_conversion(tmp_path):
    path = tmp_path / "frame.tif"
    tifffile.imwrite(path, np.arange(100, dtype=np.uint8).reshape(10, 10))
    loader = ImageLoader.from_video(str(path))
    try:
        loader.get_frame(0)
        assert loader.high_bit_display_metadata() is None
    finally:
        loader.close()


def _native_record_loader(tmp_path, dtype=np.float32, *, nonfinite=False):
    from tests.native_input_support import write_tiff_folder

    rng = np.random.default_rng(20261008)
    frames = [rng.uniform(2.2, 3.4, (48, 64)).astype(dtype) for _ in range(4 if nonfinite else 3)]
    if nonfinite:
        for index in (1, 3):
            frames[index][0, :3] = (np.nan, np.inf, -np.inf)
    write_tiff_folder(tmp_path, frames)
    return ImageLoader(str(tmp_path)), frames


def test_native_record_fields(tmp_path):
    loader, frames = _native_record_loader(tmp_path)
    try:
        list(loader.analysis_frames(mode="native"))
        record = loader.analysis_input_metadata(mode="native", reason_codes=("unused",))
        assert set(record) == {
            "schema", "analysis_input_mode", "legacy_reason_codes", "source_dtype",
            "analysis_dtype", "analysis_value_mapping", "nonfinite_replaced_pixels",
            "nonfinite_replacement_values", "engine_intensity_offset",
            "engine_intensity_scale", "engine_intensity_stage", "display_range", "dtype_change_stop",
            "bright_outlier_scan",
        }
        assert record["schema"] == "shinari/intensity-conversion/2"
        assert record["analysis_input_mode"] == "native"
        assert record["legacy_reason_codes"] == []
        assert record["source_dtype"] == record["analysis_dtype"] == "float32"
        assert record["analysis_value_mapping"] == "identity"
        assert record["nonfinite_replaced_pixels"] == {
            "nan": 0, "positive_infinity": 0, "negative_infinity": 0, "frames": 0,
        }
        assert record["nonfinite_replacement_values"] is None
        assert record["dtype_change_stop"] is None
        assert record["bright_outlier_scan"] is None
        assert record["engine_intensity_offset"] == 0.0
        assert record["engine_intensity_scale"] == 1.0
        assert record["engine_intensity_stage"] == "none"
        assert record["display_range"]["used_for"] == "display_only"
        assert record["display_range"]["lower_intensity"] == float(np.percentile(frames[0], 1.0))
    finally:
        loader.close()


def test_legacy_record_keeps_schema1_fields(tmp_path):
    loader, _ = _native_record_loader(tmp_path)
    try:
        list(loader.frames())
        record = loader.analysis_input_metadata(mode="legacy_uint8", reason_codes=("ghost_removal",))
        old_record = loader.high_bit_display_metadata()
        assert set(old_record) - {"schema"} <= set(record)
        for key, value in old_record.items():
            if key != "schema":
                assert record[key] == value
        assert record["schema"] == "shinari/intensity-conversion/2"
        assert record["legacy_reason_codes"] == ["ghost_removal"]
        assert record["display_range"]["used_for"] == "analysis_and_display"
        assert record["analysis_dtype"] == "uint8"
        assert record["analysis_value_mapping"] == "display_range_to_uint8_truncate"
    finally:
        loader.close()


@pytest.mark.parametrize("dtype,mapping", [
    (np.float64, "float64_to_float32_nearest"), (np.uint16, "uint16_to_float32_exact"),
])
def test_float64_and_uint16_mapping(tmp_path, dtype, mapping):
    loader, _ = _native_record_loader(tmp_path, dtype)
    try:
        record = loader.analysis_input_metadata(mode="native")
        assert record["analysis_value_mapping"] == mapping
        assert record["analysis_dtype"] == "float32"
    finally:
        loader.close()


def test_uint8_record(tmp_path):
    loader, _ = _native_record_loader(tmp_path, np.uint8)
    try:
        record = loader.analysis_input_metadata(mode="native")
        assert record["source_dtype"] == record["analysis_dtype"] == "uint8"
        assert record["analysis_value_mapping"] == "identity"
        assert record["display_range"] is None
    finally:
        loader.close()


def test_record_with_replaced_nonfinite(tmp_path):
    loader, _ = _native_record_loader(tmp_path, nonfinite=True)
    try:
        list(loader.analysis_frames(mode="native"))
        record = loader.analysis_input_metadata(mode="native")
        lower, upper = loader.ensure_display_range()
        assert record["nonfinite_replaced_pixels"] == {
            "nan": 2, "positive_infinity": 2, "negative_infinity": 2, "frames": 2,
        }
        assert record["nonfinite_replacement_values"] == {
            "nan": lower, "positive_infinity": upper, "negative_infinity": lower,
        }
    finally:
        loader.close()
