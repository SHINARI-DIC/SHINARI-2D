"""Input policy is shared by GUI and batch analysis and remains deterministic."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.analysis_input import (
    analysis_dtype_stop_warning, analysis_input_notice, apply_engine_intensity_mode,
    batch_analysis_input_notice, engine_normalization_record, nonfinite_first_frame_notice,
    nonfinite_total_warning, plan_analysis_input, plan_analysis_input_for_loader,
    reference_dtype_error_message,
)
from src.core.dic_engine import DICParameters, reference_intensity_normalization
from src.core.io_handler import AnalysisFrameDtypeError, ImageLoader
from src.core.reference_builder import ReferenceFrameConfig
from src.i18n import tr
from tests.native_input_support import write_tiff_folder, unit_pattern_pair


ROWS = [
    ("float32", None, ("float32",) * 3, {}, "native", ()),
    ("uint16", None, ("uint16",) * 3, {"subpixel_method": "icgn", "icgn_interp": "bspline5"}, "native", ()),
    ("uint8", None, ("uint8",) * 3, {"preprocess_static_layer": True}, "native", ()),
    ("float32", None, ("float32",) * 3, {"preprocess_static_layer": True}, "legacy_uint8", ("ghost_removal",)),
    ("uint16", None, ("uint16",) * 3, {"preprocess_clahe": True}, "legacy_uint8", ("engine_clahe",)),
    ("float64", None, ("float64",) * 3, {"method": "muDIC"}, "native", ()),
    ("float32", "float32", ("float32",) * 3, {}, "native", ()),
    ("float32", "uint8", ("float32",) * 3, {}, "legacy_uint8", ("reference_dtype_differs",)),
    ("uint8", "float32", ("uint8",) * 3, {}, "legacy_uint8", ("reference_dtype_differs",)),
    ("float32", None, ("float32", "uint16", "float32"), {}, "legacy_uint8", ("mixed_source_dtypes",)),
    ("uint8", None, ("uint8", "uint16", "uint8"), {}, "legacy_uint8", ("mixed_source_dtypes",)),
    ("uint8", None, ("uint8", None, "uint8"), {}, "native", ()),
    ("float32", None, ("float32", "float64", "float32"), {"preprocess_static_layer": True}, "legacy_uint8", ("ghost_removal", "mixed_source_dtypes")),
    (None, None, (), {}, "native", ()),
]


def _plan(row):
    source, reference, sequence, options, _, _ = row
    return plan_analysis_input(source_dtype=source, reference_source_dtype=reference,
                               sequence_dtypes=sequence, params=DICParameters(**options))


@pytest.mark.parametrize("row", ROWS)
def test_plan_table(row):
    plan = _plan(row)
    assert plan.mode == row[4]
    assert plan.reason_codes == row[5]
    assert plan.source_dtype == row[0]
    assert plan.reference_source_dtype == row[1]
    assert plan.sequence_dtypes == row[2]


def test_notice_text():
    text = analysis_input_notice(_plan(ROWS[3]))
    assert text == tr(
        "16 bit・浮動小数点の画像を、8 bitに変換して解析します（理由: {reasons}）。\n"
        "元の値で解析するには、理由にある設定や条件をなくしてください。"
    ).format(reasons=tr("ゴースト除去"))
    assert text.count("\n") == 1
    assert analysis_input_notice(_plan(ROWS[0])) == ""


def test_batch_notice_text():
    plans = [_plan(ROWS[index]) for index in (0, 3, 4)]
    text = batch_analysis_input_notice(plans)
    assert text == tr(
        "{count} 件の入力は、16 bit・浮動小数点の画像を8 bitに変換して解析します（理由: {reasons}）。\n"
        "元の値で解析するには、理由にある設定や条件をなくしてください。"
    ).format(count=2, reasons=", ".join(map(tr, ("ゴースト除去", "解析時のCLAHE"))))
    assert text.count("\n") == 1
    assert batch_analysis_input_notice([plans[0]]) == ""


def test_engine_key_rule():
    for index, expected in ((0, "native"), (2, None), (3, None), (5, "native")):
        params = DICParameters(**ROWS[index][3])
        params.extra["intensity_mode"] = "native"
        assert apply_engine_intensity_mode(params, _plan(ROWS[index])) is (expected == "native")
        assert params.extra.get("intensity_mode") == expected


def test_engine_normalization_record():
    ref, _ = unit_pattern_pair(20261008, 260, 200, [(0.25, 0.37), (0.65, -0.21)])
    image = np.float32(2.889 + 0.047 * ref)
    roi = (10, 10, 240, 180)
    params = DICParameters(extra={"intensity_mode": "native"})
    norm = reference_intensity_normalization(image, roi)
    assert engine_normalization_record(params, image, roi) == (norm["offset"], 2.0 ** norm["scale_log2"], "before_preprocess")
    params.method = "muDIC"
    assert engine_normalization_record(params, image, roi) == (0.0, 1.0, "none")
    params = DICParameters(method="muDIC")
    assert engine_normalization_record(params, image, roi) == (0.0, 1.0, "none")
    params = DICParameters()
    assert engine_normalization_record(params, image, roi) == (norm["offset"], 2.0 ** norm["scale_log2"], "after_preprocess")


def test_plan_for_loader(tmp_path):
    frame = np.arange(256, dtype=np.float32).reshape(16, 16) / 100
    source = tmp_path / "float"
    other = tmp_path / "uint16"
    mixed = tmp_path / "mixed"
    write_tiff_folder(source, [frame] * 4)
    write_tiff_folder(other, [frame.astype(np.uint16)] * 4)
    write_tiff_folder(mixed, [frame] * 2 + [frame.astype(np.uint16)] * 2)
    loader = ImageLoader.from_folder(str(source))
    try:
        plan = plan_analysis_input_for_loader(loader, None, DICParameters())
        assert (plan.mode, plan.reason_codes) == ("native", ())
        config = ReferenceFrameConfig(enabled=True, use_range=True, source_path=str(other), ref_start=0, ref_end=2)
        plan = plan_analysis_input_for_loader(loader, config, DICParameters())
        assert (plan.mode, plan.reason_codes) == ("legacy_uint8", ("reference_dtype_differs",))
    finally:
        loader.close()
    loader = ImageLoader.from_folder(str(mixed), start=0, end=2)
    try:
        config = ReferenceFrameConfig(enabled=True, use_range=True, source_path=None, ref_start=2, ref_end=4)
        plan = plan_analysis_input_for_loader(loader, config, DICParameters())
        assert (plan.mode, plan.reason_codes) == ("legacy_uint8", ("reference_dtype_differs",))
    finally:
        loader.close()
    plan = plan_analysis_input_for_loader(SimpleNamespace(), None, DICParameters())
    assert (plan.mode, plan.reason_codes, plan.source_dtype) == ("native", (), None)


def test_message_helpers():
    assert nonfinite_first_frame_notice(0) == ""
    first = nonfinite_first_frame_notice(3)
    assert "3" in first and first.count("\n") == 1
    total = nonfinite_total_warning({"nan": 2, "positive_infinity": 1, "negative_infinity": 0, "frames": 2})
    assert "2 枚" in total and "合計 3 画素" in total and total.count("\n") == 1
    stop = analysis_dtype_stop_warning({"frame_index": 2, "expected_dtype": "float32", "found_dtype": "uint16"}, 1)
    assert all(value in stop for value in ("3 枚目", "uint16", "float32", "1 枚分"))
    assert stop.count("\n") == 1
    reference = reference_dtype_error_message(AnalysisFrameDtypeError(1, "float32", "uint16"))
    assert all(value in reference for value in ("2 枚目", "uint16", "float32"))
    assert reference.count("\n") == 1
