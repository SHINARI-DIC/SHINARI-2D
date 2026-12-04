"""Choose and describe the pixel-value domain for one analysis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.dic_engine import INTENSITY_STAGE_NONE, reference_intensity_normalization
from src.core.io_handler import (
    HIGH_BIT_DTYPE_NAMES, AnalysisFrameDtypeError, loader_source_dtype_name,
    loader_sequence_dtype_names, probe_source_dtype_name, read_analysis_frame,
)
from src.i18n import tr

LEGACY_REASON_GHOST_REMOVAL = "ghost_removal"
LEGACY_REASON_ENGINE_CLAHE = "engine_clahe"
LEGACY_REASON_LUCAS_KANADE = "lucas_kanade"
LEGACY_REASON_REFERENCE_DTYPE = "reference_dtype_differs"
LEGACY_REASON_MIXED_DTYPES = "mixed_source_dtypes"
_REASON_ORDER = (
    LEGACY_REASON_GHOST_REMOVAL, LEGACY_REASON_ENGINE_CLAHE,
    LEGACY_REASON_LUCAS_KANADE, LEGACY_REASON_REFERENCE_DTYPE,
    LEGACY_REASON_MIXED_DTYPES,
)

BRIGHT_OUTLIER_MEDIAN_SIZE = 5
BRIGHT_OUTLIER_SPAN_FACTOR = 3.0


@dataclass(frozen=True)
class AnalysisInputPlan:
    mode: str
    reason_codes: Tuple[str, ...]
    source_dtype: Optional[str]
    reference_source_dtype: Optional[str]
    sequence_dtypes: Tuple[Optional[str], ...]


def plan_analysis_input(*, source_dtype: Optional[str],
                        reference_source_dtype: Optional[str], params,
                        sequence_dtypes: Sequence[Optional[str]] = ()) -> AnalysisInputPlan:
    names = tuple(name for name in sequence_dtypes if name is not None)
    mixed = len(set(names)) >= 2
    high = (source_dtype in HIGH_BIT_DTYPE_NAMES
            or reference_source_dtype in HIGH_BIT_DTYPE_NAMES
            or any(name in HIGH_BIT_DTYPE_NAMES for name in names))
    reasons = []
    if high or mixed:
        if params.preprocess_static_layer:
            reasons.append(LEGACY_REASON_GHOST_REMOVAL)
        if params.preprocess_clahe:
            reasons.append(LEGACY_REASON_ENGINE_CLAHE)
        if reference_source_dtype is not None and reference_source_dtype != source_dtype:
            reasons.append(LEGACY_REASON_REFERENCE_DTYPE)
        if mixed:
            reasons.append(LEGACY_REASON_MIXED_DTYPES)
    return AnalysisInputPlan(
        "legacy_uint8" if reasons else "native", tuple(reasons),
        source_dtype, reference_source_dtype, tuple(sequence_dtypes),
    )


def plan_analysis_input_for_loader(loader, ref_config, params) -> AnalysisInputPlan:
    source_dtype = loader_source_dtype_name(loader)
    sequence = loader_sequence_dtype_names(loader)
    reference_source_dtype = None
    if ref_config is not None and ref_config.enabled and ref_config.use_range:
        if ref_config.source_path:
            reference_source_dtype = probe_source_dtype_name(
                ref_config.source_path, ref_config.ref_start)
        else:
            source_path = str(getattr(loader, "source_path", "") or "")
            if source_path:
                reference_source_dtype = probe_source_dtype_name(
                    source_path, ref_config.ref_start,
                    folder_order=getattr(loader, "folder_order", "natural"))
    return plan_analysis_input(
        source_dtype=source_dtype, reference_source_dtype=reference_source_dtype,
        params=params, sequence_dtypes=sequence,
    )


def legacy_reason_label(code: str) -> str:
    return {
        LEGACY_REASON_GHOST_REMOVAL: tr("ゴースト除去"),
        LEGACY_REASON_ENGINE_CLAHE: tr("解析時のCLAHE"),
        LEGACY_REASON_LUCAS_KANADE: tr("Lucas-Kanade"),
        LEGACY_REASON_REFERENCE_DTYPE: tr("参照画像の型が解析画像と異なる"),
        LEGACY_REASON_MIXED_DTYPES: tr("画像の型が混ざっている"),
    }.get(code, code)


def analysis_input_notice(plan) -> str:
    if plan.mode == "native":
        return ""
    return tr(
        "16 bit・浮動小数点の画像を、8 bitに変換して解析します（理由: {reasons}）。\n"
        "元の値で解析するには、理由にある設定や条件をなくしてください。"
    ).format(reasons=", ".join(legacy_reason_label(code) for code in plan.reason_codes))


def batch_analysis_input_notice(plans: Sequence[AnalysisInputPlan]) -> str:
    legacy = [plan for plan in plans if plan.mode == "legacy_uint8"]
    if not legacy:
        return ""
    codes = {code for plan in legacy for code in plan.reason_codes}
    reasons = ", ".join(legacy_reason_label(code) for code in _REASON_ORDER if code in codes)
    return tr(
        "{count} 件の入力は、16 bit・浮動小数点の画像を8 bitに変換して解析します（理由: {reasons}）。\n"
        "元の値で解析するには、理由にある設定や条件をなくしてください。"
    ).format(count=len(legacy), reasons=reasons)


def plan_uses_engine_native_mode(plan) -> bool:
    return plan.mode == "native" and plan.source_dtype in HIGH_BIT_DTYPE_NAMES


def apply_engine_intensity_mode(params, plan) -> bool:
    native = plan_uses_engine_native_mode(plan)
    if native:
        params.extra["intensity_mode"] = "native"
    else:
        params.extra.pop("intensity_mode", None)
    return native


def engine_normalization_record(params, reference_image, roi) -> Tuple[float, float, str]:
    norm = reference_intensity_normalization(reference_image, roi, params)
    if norm is None:
        return 0.0, 1.0, INTENSITY_STAGE_NONE
    return float(norm["offset"]), 2.0 ** int(norm["scale_log2"]), str(norm["stage"])


def nonfinite_first_frame_notice(count: int) -> str:
    if count <= 0:
        return ""
    return tr(
        "先頭の画像に、数値でない画素（NaN・無限大）が {count} 画素あります。\n"
        "表示範囲の下限・上限の値に置き換えて解析します。"
    ).format(count=count)



def nonfinite_reference_notice(counts: Dict[str, int]) -> str:
    count = sum(counts.get(key, 0) for key in ("nan", "positive_infinity", "negative_infinity"))
    if count <= 0:
        return ""
    return tr(
        "参照に使う {frames} 枚の画像で、数値でない画素（NaN・無限大）を {count} 画素置き換えました。\n"
        "置き換えた値は、表示範囲の下限（NaN・−∞）と上限（+∞）です。"
    ).format(frames=counts["frames"], count=count)


def nonfinite_total_warning(counts: Dict[str, int]) -> str:
    count = sum(counts.get(key, 0) for key in ("nan", "positive_infinity", "negative_infinity"))
    if count == 0:
        return ""
    return tr(
        "{frames} 枚の画像で、数値でない画素（NaN・無限大）を合計 {count} 画素置き換えて解析しました。\n"
        "置き換えた値は、表示範囲の下限（NaN・−∞）と上限（+∞）です。"
    ).format(frames=counts["frames"], count=count)


def analysis_dtype_stop_warning(stop: Dict[str, Any], actual: int) -> str:
    return tr(
        "{index} 枚目の画像の型（{found}）が先頭の画像（{expected}）と違うため、解析をその手前で止めました。\n"
        "{actual} 枚分の結果を確定しました。型の違う画像を除いてから、解析し直してください。"
    ).format(index=stop["frame_index"] + 1, found=stop["found_dtype"],
             expected=stop["expected_dtype"], actual=actual)


def reference_dtype_error_message(error: AnalysisFrameDtypeError) -> str:
    return tr(
        "参照画像に使う範囲に、型の違う画像があります（{index} 枚目が {found}、先頭は {expected}）。\n"
        "同じ型の画像だけにしてから、もう一度実行してください。"
    ).format(index=error.index + 1, found=error.found_dtype, expected=error.expected_dtype)


def count_bright_outliers(image, roi):
    source = np.asarray(image)
    if source.ndim == 3:
        source = cv2.cvtColor(
            np.ascontiguousarray(source[..., :3], dtype=np.float32), cv2.COLOR_BGR2GRAY)
    g = np.ascontiguousarray(source, dtype=np.float32)
    residual = g - cv2.medianBlur(g, BRIGHT_OUTLIER_MEDIAN_SIZE)
    h, w = g.shape
    if roi:
        x, y, rw, rh = (int(v) for v in roi)
    else:
        x, y, rw, rh = 0, 0, w, h
    x0 = max(0, x); y0 = max(0, y); x1 = min(w, x + rw); y1 = min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = 0, 0, w, h
    region = g[y0:y1, x0:x1]
    finite = region[np.isfinite(region)]
    result = {"count": 0, "threshold": 0.0, "p50": None, "p99": None,
              "region_xywh": [x0, y0, x1 - x0, y1 - y0]}
    if finite.size == 0:
        return result
    p50, p99 = (float(v) for v in np.percentile(finite.astype(np.float64), [50.0, 99.0]))
    span = p99 - p50
    result.update({"p50": p50, "p99": p99,
                   "threshold": float(BRIGHT_OUTLIER_SPAN_FACTOR * span)})
    if span <= 0:
        return result
    result["count"] = int(np.count_nonzero(
        residual[y0:y1, x0:x1] > BRIGHT_OUTLIER_SPAN_FACTOR * span))
    return result


def scan_bright_outliers(loader, roi, mode: str) -> dict:
    """Count bright defects in three selected images without modifying them."""
    n = int(loader.total_frames())
    indices = sorted({0, (n - 1) // 2, n - 1}) if n > 0 else []
    frames = []
    for index in indices:
        image = read_analysis_frame(loader, index, mode)
        if image is not None:
            frames.append({"index": index, **count_bright_outliers(image, roi)})
    maximum = max(frames, key=lambda frame: frame["count"]) if frames else None
    return {
        "frames": frames,
        "max_count": maximum["count"] if maximum is not None else 0,
        "max_count_index": maximum["index"] if maximum is not None else None,
        "max_count_threshold": maximum["threshold"] if maximum is not None else None,
    }


def bright_outlier_notice(scan: dict) -> str:
    if scan["max_count"] < 1:
        return ""
    return tr(
        "解析領域に明るい異常画素が {count} 個あります（{frame} 枚目、しきい値 {threshold}）。\n"
        "画像処理の［外れ値除去］で除けます。解析はそのまま続けます。"
    ).format(count=scan["max_count"], frame=scan["max_count_index"] + 1,
             threshold=format(scan["max_count_threshold"], ".3g"))
