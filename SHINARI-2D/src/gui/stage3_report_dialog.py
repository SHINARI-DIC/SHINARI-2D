"""Graph-first report for position and spatial-processing comparisons.

The report uses generated images with known displacement and strain.  Its
recommendations are for reference and do not change the current analysis settings.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.regularization_scale import regularization_wavelength_px
from src.gui import save_locations, theme
from src.i18n import get_language, tr


def _public_payload(result: object) -> dict[str, Any]:
    """Convert a result to a display mapping without validating its contents."""

    if isinstance(result, Mapping):
        return dict(result)
    public = getattr(result, "to_public_dict", None)
    if callable(public):
        value = public()
        if isinstance(value, Mapping):
            return dict(value)
    if dataclasses.is_dataclass(result):
        value = dataclasses.asdict(result)
        if isinstance(value, dict):
            return value
    value = getattr(result, "__dict__", None)
    return dict(value) if isinstance(value, dict) else {}


def _first(mapping: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return default




def _candidate_rows(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = _first(
        payload,
        "candidate_results",
        "core_evaluations",
        "candidates",
        "development_candidates",
        default=(),
    )
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    rows: list[dict[str, Any]] = []
    for value in raw:
        if isinstance(value, Mapping):
            rows.append(dict(value))
        elif dataclasses.is_dataclass(value):
            rows.append(dataclasses.asdict(value))
        elif isinstance(getattr(value, "__dict__", None), dict):
            rows.append(dict(value.__dict__))
    return tuple(rows)


def _postprocess_rows(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = payload.get("postprocess_evaluations", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    rows: list[dict[str, Any]] = []
    for value in raw:
        if isinstance(value, Mapping):
            rows.append(dict(value))
        elif dataclasses.is_dataclass(value):
            rows.append(dataclasses.asdict(value))
        elif isinstance(getattr(value, "__dict__", None), dict):
            rows.append(dict(value.__dict__))
    return tuple(rows)


def _postprocess_stratum_rows(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    raw = payload.get("postprocess_strata", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    postprocess = _postprocess_rows(payload)
    settings_by_candidate = {
        str(row.get("candidate_id", "")): row
        for row in postprocess
        if str(row.get("candidate_id", ""))
    }
    settings_by_identity = {
        (
            str(row.get("core_candidate_id", "")),
            str(row.get("postprocess_id", "")),
        ): row
        for row in postprocess
        if (
            str(row.get("core_candidate_id", ""))
            and str(row.get("postprocess_id", ""))
        )
    }
    rows: list[dict[str, Any]] = []
    for value in raw:
        converted = _public_payload(value)
        if converted:
            candidate_id = str(converted.get("candidate_id", ""))
            identity = (
                str(converted.get("core_candidate_id", "")),
                str(converted.get("postprocess_id", "")),
            )
            # Per-deformation records append a condition suffix to candidate_id.
            # The stable join is the core/post-process identity pair; exact IDs
            # remain as a compatibility fallback for older saved results.
            settings = settings_by_identity.get(identity)
            if settings is None:
                settings = settings_by_candidate.get(candidate_id, {})
            rows.append({**settings, **converted})
    return tuple(rows)




def _case_rows(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = payload.get("case_evaluations", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    rows: list[dict[str, Any]] = []
    for value in raw:
        if isinstance(value, Mapping):
            rows.append(dict(value))
        elif dataclasses.is_dataclass(value):
            rows.append(dataclasses.asdict(value))
        elif isinstance(getattr(value, "__dict__", None), dict):
            rows.append(dict(value.__dict__))
    return tuple(rows)


def _case_specs_by_id(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    protocol = _public_payload(payload.get("protocol", {}))
    raw_specs = protocol.get("case_specs", ())
    specs: dict[str, dict[str, Any]] = {}
    if isinstance(raw_specs, Sequence) and not isinstance(
            raw_specs, (str, bytes, bytearray)):
        for raw in raw_specs:
            value = _public_payload(raw)
            case_id = str(value.get("case_id", ""))
            if case_id:
                specs[case_id] = value
    return specs




def _mode_id_from_evaluation(row: Mapping[str, Any]) -> str:
    method = str(_first(
        row, "subpixel_mode", "subpixel_method", default="") or "")
    interpolation = str(_first(
        row, "icgn_interp", "interpolation_kernel", default="") or "")
    if method in {"icgn_bspline3", "icgn_bspline5"}:
        return method
    if method == "icgn":
        if interpolation in {"bspline3", "bspline5"}:
            return f"icgn_{interpolation}"
    if method in {"parabola", "gaussian"}:
        return method
    candidate_id = str(row.get("candidate_id", ""))
    for known in ("icgn_bspline5", "icgn_bspline3", "gaussian", "parabola"):
        if candidate_id.endswith(known):
            return known
    return ""




def _guard_detail_rows(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    protocol = _public_payload(payload.get("protocol", {}))
    guard_ids = tuple(str(value) for value in _sequence_values(
        protocol.get("guard_case_ids")))
    guard_order = {case_id: index for index, case_id in enumerate(guard_ids)}
    mode_order = {
        str(mode): index for index, mode in enumerate(_sequence_values(
            protocol.get("subpixel_modes")))
    }
    rows = [
        row for row in _case_rows(payload)
        if str(row.get("case_id", "")) in guard_order
    ]
    return tuple(sorted(
        rows,
        key=lambda row: (
            mode_order.get(_mode_id_from_evaluation(row), 1_000_000),
            guard_order.get(str(row.get("case_id", "")), 1_000_000),
        ),
    ))




def _development_complete(payload: Mapping[str, Any]) -> bool:
    status = str(_first(payload, "status", "run_status", default="")).lower()
    explicit = _first(
        payload,
        "development_complete",
        "technical_complete",
        "completed",
        default=None,
    )
    if explicit is not None:
        return bool(explicit) and status == "development_complete"
    return status == "development_complete"


def _development_usable(payload: Mapping[str, Any]) -> bool:
    return bool(payload.get("development_usable", False))




def _sequence_values(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)):
        return tuple(value)
    return ()






def _finite_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _plain_number(value: Any, *, digits: int = 3) -> str:
    number = _finite_number(value)
    if number is None:
        return tr("値なし")
    return f"{number:.{digits}f}".rstrip("0").rstrip(".")


def _nice_axis_maximum(
    values: Sequence[float], *, minimum: float = 0.0,
    fixed: Optional[float] = None,
) -> float:
    """Return a stable upper bound suited to three labelled axis ticks."""

    if fixed is not None:
        return max(float(fixed), 1.0e-12)
    target = max(
        (float(value) for value in values if math.isfinite(float(value))),
        default=0.0,
    )
    target = max(target, float(minimum), 1.0e-12)
    exponent = 10.0 ** math.floor(math.log10(target))
    normalized = target / exponent
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if normalized <= candidate + 1.0e-12:
            return candidate * exponent
    return 10.0 * exponent


def _axis_tick_text(value: float, *, percent: bool) -> str:
    text = f"{value:.4g}"
    return f"{text}%" if percent else text


def _first_display_line(text: str) -> str:
    return str(text).splitlines()[0] if str(text).splitlines() else ""


def _mode_gui_fields(row_or_mode: Mapping[str, Any] | str) -> tuple[str, str]:
    mode = (
        _mode_id_from_evaluation(row_or_mode)
        if isinstance(row_or_mode, Mapping)
        else str(row_or_mode)
    )
    return {
        "parabola": (tr("放物線"), tr("使用しない")),
        "gaussian": (tr("ガウス"), tr("使用しない")),
        "icgn_bspline3": (tr("IC-GN"), tr("bspline3")),
        "icgn_bspline5": (tr("IC-GN"), tr("bspline5")),
    }.get(mode, (tr("値なし"), tr("値なし")))


def _position_result_rows(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    selected = str(payload.get("selected_primary_mode", "") or "")
    guard_details = _guard_detail_rows(payload)
    specs = _case_specs_by_id(payload)
    output = []
    for row in _candidate_rows(payload):
        mode = _mode_id_from_evaluation(row)
        method, interpolation = _mode_gui_fields(row)
        recovery = _finite_number(row.get("short_wave_recovery"))
        if recovery is None:
            recovery_values = []
            for detail in guard_details:
                if _mode_id_from_evaluation(detail) != mode:
                    continue
                case_id = str(detail.get("case_id", ""))
                if str(specs.get(case_id, {}).get("truth_pair_id", "")) != (
                        "sinusoidal_short"):
                    continue
                value = _finite_number(detail.get("short_wave_recovery"))
                if value is not None:
                    recovery_values.append(value)
            recovery = (
                sum(recovery_values) / len(recovery_values)
                if recovery_values else None
            )
        error = _finite_number(_first(
            row,
            "displacement_error",
            "displacement_rmse_px",
            "u_rmse_px",
        ))
        failed = _finite_number(_first(
            row,
            "failure_fraction",
            "failure_rate",
            "invalid_fraction",
            "failed_point_fraction",
        ))
        chart_label = (
            method
            if interpolation == tr("使用しない")
            else f"{method} / {interpolation}"
        )
        output.append({
            "mode": mode,
            "method": method,
            "interpolation": interpolation,
            "label": chart_label,
            "error_px": error,
            "recovery_percent": (
                None if recovery is None else recovery * 100.0),
            "failure_percent": None if failed is None else failed * 100.0,
            "selected": bool(mode and mode == selected),
        })
    return tuple(output)


def _spatial_metric(row: Mapping[str, Any]) -> Optional[float]:
    # Keep failed points in the metric; do not substitute success-only error.
    return _finite_number(row.get("balanced_strain_risk"))


def _spatial_reference(
    rows: Sequence[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    usable = [
        row for row in rows
        if (
            _finite_number(row.get("smoothing_sigma_grid")) is not None
            and _finite_number(row.get("strain_window")) is not None
            and _finite_number(row.get("displacement_regularization"))
            is not None
        )
    ]
    if not usable:
        return None
    return min(
        usable,
        key=lambda row: (
            abs(float(row["smoothing_sigma_grid"])),
            abs(float(row["strain_window"]) - 1.0),
            abs(float(row["displacement_regularization"])),
        ),
    )


def _same_number(left: Any, right: Any) -> bool:
    a = _finite_number(left)
    b = _finite_number(right)
    return a is not None and b is not None and abs(a - b) <= 1.0e-12


_NOISE_TRUTH_PAIR_IDS = (
    "translation_subpixel",
    "translation_observed",
    "sinusoidal_short",
    "sinusoidal_medium",
    "sinusoidal_long",
    "local_sharp",
    "local_medium",
    "local_broad",
)
# Deformations that have a true strain.  The overall value averages only these:
# a uniform translation has none, so its normalized strain error is always 1.
_STRAIN_TRUTH_PAIR_IDS = tuple(
    pair_id for pair_id in _NOISE_TRUTH_PAIR_IDS
    if not pair_id.startswith("translation_")
)


def _validated_noise_strain_risk(
    payload: Mapping[str, Any],
) -> Optional[
    dict[tuple[str, str], dict[tuple[str, bool], float]]
]:
    """Validate normalized strain errors for each represented setting.

    Require one aggregate per deformation and noise condition, with consistent
    case and point counts.  Return None for missing or invalid records so the
    chart does not compare averages over different deformation types.
    """

    rows = _postprocess_stratum_rows(payload)
    if not rows:
        return None
    grouped: dict[
        tuple[str, str], dict[tuple[str, bool], float]
    ] = {}
    expected_pairs = set(_NOISE_TRUTH_PAIR_IDS)
    for row in rows:
        identity = (
            str(row.get("core_candidate_id", "")),
            str(row.get("postprocess_id", "")),
        )
        pair_id = str(row.get("truth_pair_id", ""))
        noisy = row.get("noise_variant")
        if not all(identity) or pair_id not in expected_pairs or not isinstance(noisy, bool):
            return None
        case_count = _finite_number(row.get("case_count"))
        total_count = _finite_number(row.get("total_count"))
        lost_count = _finite_number(row.get("lost_count"))
        failure = _finite_number(row.get("failure_fraction"))
        strain_risk = _finite_number(row.get("strain_risk"))
        expected_cases = 3.0 if noisy else 1.0
        if (
            case_count is None
            or abs(case_count - expected_cases) > 1.0e-12
            or total_count is None
            or total_count <= 0.0
            or lost_count is None
            or lost_count < 0.0
            or lost_count > total_count
            or failure is None
            or abs(failure - lost_count / total_count) > 1.0e-12
            or strain_risk is None
            or not 0.0 <= strain_risk <= 1.0
        ):
            return None
        key = (pair_id, noisy)
        values = grouped.setdefault(identity, {})
        if key in values:
            return None
        values[key] = strain_risk

    expected_keys = {
        (pair_id, noisy)
        for pair_id in _NOISE_TRUTH_PAIR_IDS
        for noisy in (False, True)
    }
    for identity, values in grouped.items():
        if set(values) != expected_keys:
            return None
    return grouped


def _noise_split_strain_risk(
    payload: Mapping[str, Any],
) -> Optional[dict[tuple[str, str], tuple[float, float]]]:
    """Average normalized strain error over the deformations with a true strain."""

    grouped = _validated_noise_strain_risk(payload)
    if grouped is None:
        return None
    count = len(_STRAIN_TRUTH_PAIR_IDS)
    output: dict[tuple[str, str], tuple[float, float]] = {}
    for identity, values in grouped.items():
        clean = sum(values[(pair_id, False)] for pair_id in _STRAIN_TRUTH_PAIR_IDS) / count
        noisy = sum(values[(pair_id, True)] for pair_id in _STRAIN_TRUTH_PAIR_IDS) / count
        output[identity] = (clean, noisy)
    return output


def _short_wave_noise_split_strain_risk(
    payload: Mapping[str, Any],
) -> Optional[dict[tuple[str, str], tuple[float, float]]]:
    """Return normalized strain error for the short wave, by noise condition."""

    grouped = _validated_noise_strain_risk(payload)
    if grouped is None:
        return None
    return {
        identity: (
            values[("sinusoidal_short", False)],
            values[("sinusoidal_short", True)],
        )
        for identity, values in grouped.items()
    }


def _regularization_setting_label(lam: float, step: Optional[float]) -> str:
    if lam == 0:
        return tr("なし")
    if lam > 0 and step is not None and step > 0:
        wavelength = regularization_wavelength_px(lam, step)
        if wavelength is not None:
            return f"{_plain_number(wavelength, digits=1)} px"
    return tr("あり / λ={value}").format(value=f"{lam:g}")


def _spatial_factor_rows(
    payload: Mapping[str, Any],
    factor: str,
) -> tuple[dict[str, Any], ...]:
    rows = _postprocess_rows(payload)
    reference = _spatial_reference(rows)
    if reference is None:
        return ()
    fields = (
        "smoothing_sigma_grid",
        "strain_window",
        "displacement_regularization",
    )
    fixed = tuple(name for name in fields if name != factor)
    matched = [
        row for row in rows
        if all(_same_number(row.get(name), reference.get(name)) for name in fixed)
    ]
    noise_split = _noise_split_strain_risk(payload)
    short_wave_split = _short_wave_noise_split_strain_risk(payload)
    by_value: dict[float, dict[str, Any]] = {}
    for row in matched:
        factor_value = _finite_number(row.get(factor))
        if factor_value is None:
            continue
        metric = _spatial_metric(row)
        recovery = _finite_number(row.get("short_wave_recovery"))
        identity = (
            str(row.get("core_candidate_id", "")),
            str(row.get("postprocess_id", "")),
        )
        clean_noisy = None if noise_split is None else noise_split.get(identity)
        short_clean_noisy = (
            None if short_wave_split is None else short_wave_split.get(identity)
        )
        by_value[factor_value] = {
            "value": factor_value,
            "error": metric,
            "clean_strain_risk": (
                None if clean_noisy is None else clean_noisy[0]),
            "noisy_strain_risk": (
                None if clean_noisy is None else clean_noisy[1]),
            "short_clean_strain_risk": (
                None if short_clean_noisy is None else short_clean_noisy[0]),
            "short_noisy_strain_risk": (
                None if short_clean_noisy is None else short_clean_noisy[1]),
            "recovery_percent": (
                None if recovery is None else recovery * 100.0),
        }
    protocol = _public_payload(payload.get("protocol", {}))
    step = _finite_number(protocol.get("comparison_step_size_px"))
    output = []
    for value in sorted(by_value):
        point = by_value[value]
        if factor == "strain_window":
            point["label"] = f"{int(round(value))}×{int(round(value))}"
        elif factor == "displacement_regularization":
            point["label"] = _regularization_setting_label(value, step)
        else:
            point["label"] = _plain_number(value, digits=2)
        output.append(point)
    if any(
        point["clean_strain_risk"] is None
        or point["noisy_strain_risk"] is None
        or point["short_clean_strain_risk"] is None
        or point["short_noisy_strain_risk"] is None
        for point in output
    ):
        for point in output:
            point["clean_strain_risk"] = None
            point["noisy_strain_risk"] = None
            point["short_clean_strain_risk"] = None
            point["short_noisy_strain_risk"] = None
    return tuple(output)


def _mark_best(
    points: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    target: Optional[float] = None,
) -> tuple[dict[str, Any], ...]:
    finite = [
        (index, _finite_number(point.get(value_key)))
        for index, point in enumerate(points)
    ]
    finite = [(index, value) for index, value in finite if value is not None]
    best_index = None
    if finite:
        best_index = min(
            finite,
            key=lambda item: (
                item[1] if target is None else abs(item[1] - target),
                item[0],
            ),
        )[0]
    return tuple(
        {**point, "highlight": index == best_index}
        for index, point in enumerate(points)
    )


def _status_text(payload: Mapping[str, Any]) -> str:
    if not _development_complete(payload):
        return tr("比較は未完了です")
    if not _development_usable(payload):
        return tr("比較は完了しましたが、設定選びには使えません")
    return tr("比較完了。設定は自動変更しません")


def _recommendation_text(payload: Mapping[str, Any]) -> str:
    if not _development_usable(payload):
        return tr("今回の推奨はありません。比較結果と解析失敗率を確認してください。")
    selected = str(payload.get("selected_primary_mode", "") or "")
    if not selected:
        return tr("今回の推奨はありません。比較結果と解析失敗率を確認してください。")
    method, interpolation = _mode_gui_fields(selected)
    if interpolation == tr("使用しない"):
        return tr("今回の推奨: 補間方法 = {method}").format(method=method)
    return tr(
        "今回の推奨: 補間方法 = {method} / IC-GN 補間 = {interpolation}"
    ).format(method=method, interpolation=interpolation)


def _short_wave_parameters(
    payload: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Return the registered short wave, or None when the protocol disagrees."""

    protocol = _public_payload(payload.get("protocol", {}))
    subset = _finite_number(protocol.get("provisional_subset_size_px"))
    step = _finite_number(protocol.get("comparison_step_size_px"))
    specs = _sequence_values(protocol.get("case_specs"))
    short_specs = []
    for raw in specs:
        spec = _public_payload(raw)
        if str(spec.get("truth_pair_id", "")) == "sinusoidal_short":
            short_specs.append(spec)
    noise_flags = [spec.get("noise_variant") for spec in short_specs]

    def protocol_rect(name: str) -> Optional[tuple[float, float, float, float]]:
        values = tuple(
            _finite_number(value)
            for value in _sequence_values(protocol.get(name))
        )
        if (
            len(values) != 4
            or any(value is None for value in values)
            or float(values[2]) <= 0.0
            or float(values[3]) <= 0.0
        ):
            return None
        return tuple(float(value) for value in values)  # type: ignore[arg-type]

    source_rect = protocol_rect("source_roi_xywh")
    if protocol.get("source_roi_xywh") is None:
        # No region was selected, so the comparison used the whole image.
        shape = tuple(
            _finite_number(value)
            for value in _sequence_values(protocol.get("reference_shape"))
        )[:2]
        if len(shape) == 2 and all(value and value > 0.0 for value in shape):
            source_rect = (0.0, 0.0, float(shape[1]), float(shape[0]))
    patch_rect = protocol_rect("patch_roi_xywh")
    if (
        subset is None
        or step is None
        or subset <= 0.0
        or step <= 0.0
        or abs(subset - round(subset)) > 1.0e-12
        or abs(step - round(step)) > 1.0e-12
        or len(short_specs) != 4
        or any(not isinstance(value, bool) for value in noise_flags)
        or noise_flags.count(False) != 1
        or noise_flags.count(True) != 3
        or any(str(spec.get("kind", "")) != "sinusoidal" for spec in short_specs)
        or source_rect is None
        or patch_rect is None
    ):
        return None
    source_x, source_y, source_width, source_height = source_rect
    patch_x, patch_y, patch_width, patch_height = patch_rect
    if (
        patch_x < source_x
        or patch_y < source_y
        or patch_x + patch_width > source_x + source_width
        or patch_y + patch_height > source_y + source_height
        # The patch is centered to a whole pixel, rounded towards the origin.
        or not math.isclose(
            patch_x,
            source_x + math.floor((source_width - patch_width) / 2.0),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            patch_y,
            source_y + math.floor((source_height - patch_height) / 2.0),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        return None
    expected = 2.0 * (subset + 2.0 * step)
    for spec in short_specs:
        period = tuple(
            _finite_number(value)
            for value in _sequence_values(spec.get("period_xy_px"))
        )
        if (
            len(period) != 2
            or any(value is None or value <= 0.0 for value in period)
            or not all(
                math.isclose(
                    float(value), expected, rel_tol=0.0, abs_tol=1.0e-12)
                for value in period
            )
        ):
            return None
    return {
        "subset": int(round(subset)),
        "step": int(round(step)),
        "period": expected,
        "patch_shape": (int(patch_height), int(patch_width)),
        "spec": next(
            spec for spec in short_specs if spec.get("noise_variant") is False),
    }


def _recorded_pixel_scale(payload: Mapping[str, Any]) -> Optional[float]:
    protocol = _public_payload(payload.get("protocol", {}))
    scale = _finite_number(protocol.get("pixel_scale_mm_per_px"))
    return scale if scale is not None and scale > 0.0 else None


def format_length_mm(value: float) -> str:
    """Return a length in mm with three significant digits and no exponent."""

    number = float(value)
    if number == 0.0:
        return "0"
    digits = max(0, 2 - math.floor(math.log10(abs(number))))
    text = f"{number:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _signed(text: str) -> str:
    return text.replace("-", "\u2212")


def _length_text(pixels: float, scale: Optional[float]) -> str:
    """Return a pixel length, with its length in mm when the scale is recorded."""

    value = _plain_number(pixels, digits=3)
    if scale is None:
        return f"{value} px"
    return tr("{pixels} px（{length} mm）").format(
        pixels=value, length=format_length_mm(float(pixels) * scale))


def _pair_text(first: float, second: float, scale: Optional[float]) -> str:
    """Return an x/y pair in pixels, with mm when the scale is recorded."""

    values = {
        "first": _signed(_plain_number(first, digits=3)),
        "second": _signed(_plain_number(second, digits=3)),
    }
    if scale is None:
        return tr("{first}／{second} px").format(**values)
    return tr("{first}／{second} px（{first_mm}／{second_mm} mm）").format(
        **values,
        first_mm=_signed(format_length_mm(float(first) * scale)),
        second_mm=_signed(format_length_mm(float(second) * scale)),
    )


def _short_wave_description(payload: Mapping[str, Any]) -> str:
    """Describe the registered short wave from the embedded protocol."""

    parameters = _short_wave_parameters(payload)
    if parameters is None:
        return tr(
            "短波長の生成条件を確認できません。\n"
            "完全な結果JSONを開き直してください。"
        )
    values = {
        "subset": parameters["subset"],
        "step": parameters["step"],
        "period": _plain_number(parameters["period"], digits=3),
    }
    scale = _recorded_pixel_scale(payload)
    if scale is None:
        return tr(
            "検査波長: 2×(サブセット {subset} + 2×比較用グリッド間隔 {step}) = {period} px\n"
            "比較用に定めた波長で、入力画像の選択範囲中央に正弦波変位を与えます。実画像から測った波長ではありません。"
        ).format(**values)
    return tr(
        "検査波長: 2×(サブセット {subset} + 2×比較用グリッド間隔 {step}) = {period} px（{length} mm）\n"
        "比較用に定めた波長で、入力画像の選択範囲中央に正弦波変位を与えます。実画像から測った波長ではありません。"
    ).format(
        **values, length=format_length_mm(parameters["period"] * scale))


def _recovery_scope_note() -> str:
    return tr(
        "100%に近いほど、検査波長で与えた変位の振幅をよく再現しています。"
    )


def _short_wave_tooltip(payload: Mapping[str, Any]) -> str:
    description = _short_wave_description(payload)
    if _short_wave_parameters(payload) is None:
        return description
    return description + "\n\n" + _recovery_scope_note()


def _truth_summary_text(payload: Mapping[str, Any]) -> str:
    """Return the two lines that state the short wave and its known truth.

    They name one deformation only.  Most graphs aggregate several, and the
    Known truth tab says which ones.
    """

    parameters = _short_wave_parameters(payload)
    if parameters is None:
        return _first_display_line(_short_wave_description(payload))
    scale = _recorded_pixel_scale(payload)
    wavelength = _length_text(parameters["period"], scale)
    subset = _length_text(parameters["subset"], scale)
    first_line = (
        tr("短波長 λ = {wavelength}｜比較領域（サブセット）{subset}｜実寸の記録なし")
        if scale is None else
        tr("短波長 λ = {wavelength}｜比較領域（サブセット）{subset}｜スケール {scale} mm/px")
    ).format(
        wavelength=wavelength, subset=subset,
        scale=_plain_number(scale, digits=6),
    )
    spec = parameters["spec"]
    shift = tuple(_sequence_values(spec.get("shift_xy_px")))
    amplitude = tuple(_sequence_values(spec.get("amplitude_xy_px")))
    if len(shift) != 2 or len(amplitude) != 2:
        return first_line
    second_line = tr(
        "短波長の真値: u = {shift_u} + {amplitude_u} sin(2πx/λ) cos(2πy/λ) px、"
        "v = {shift_v} + {amplitude_v} cos(2πx/λ) sin(2πy/λ) px"
    ).format(
        shift_u=_signed(_plain_number(shift[0], digits=3)),
        amplitude_u=_plain_number(amplitude[0], digits=3),
        shift_v=_signed(_plain_number(shift[1], digits=3)),
        amplitude_v=_plain_number(amplitude[1], digits=3),
    )
    return first_line + "\n" + second_line


def _truth_pair_labels() -> tuple[tuple[str, str], ...]:
    return (
        ("sinusoidal_short", tr("短波長")),
        ("sinusoidal_medium", tr("中波長")),
        ("sinusoidal_long", tr("長波長")),
        ("local_sharp", tr("局所（狭い）")),
        ("local_medium", tr("局所（中）")),
        ("local_broad", tr("局所（広い）")),
        ("translation_subpixel", tr("一様移動（小数画素）")),
        ("translation_observed", tr("一様移動（観測した動き）")),
    )


def _truth_size_text(spec: Mapping[str, Any], scale: Optional[float]) -> str:
    kind = str(spec.get("kind", ""))
    if kind == "sinusoidal":
        amplitude = tuple(_sequence_values(spec.get("amplitude_xy_px")))
        return tr("λ {wavelength}、振幅 {amplitude}").format(
            wavelength=_length_text(
                float(_sequence_values(spec.get("period_xy_px"))[0]), scale),
            amplitude=_pair_text(amplitude[0], amplitude[1], scale),
        )
    if kind == "local":
        return tr("半径 r = {radius}").format(
            radius=_length_text(float(spec.get("local_radius_px")), scale))
    shift = tuple(_sequence_values(spec.get("shift_xy_px")))
    return tr("全点同じ移動 {shift}").format(
        shift=_pair_text(shift[0], shift[1], scale))


def _strain_text(value: float) -> str:
    return "0" if value == 0.0 else f"{value:.3g}"


def _clean_truth_specs(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the noise-free case of each deformation, by truth pair."""

    protocol = _public_payload(payload.get("protocol", {}))
    clean_specs = {}
    for raw in _sequence_values(protocol.get("case_specs")):
        spec = _public_payload(raw)
        if spec.get("noise_variant") is False:
            clean_specs[str(spec.get("truth_pair_id", ""))] = spec
    return clean_specs


def _truth_condition_rows(
    payload: Mapping[str, Any],
) -> tuple[dict[str, str], ...]:
    """Describe the eight deformations; empty when the protocol cannot support it."""

    from src.core.optimizer_stage3_known_truth import (
        registered_truth_strain_summary,
    )

    parameters = _short_wave_parameters(payload)
    if parameters is None:
        return ()
    clean_specs = _clean_truth_specs(payload)
    scale = _recorded_pixel_scale(payload)
    rows = []
    for pair_id, label in _truth_pair_labels():
        spec = clean_specs.get(pair_id)
        if spec is None:
            return ()
        try:
            peak, denominator = registered_truth_strain_summary(
                parameters["patch_shape"],
                parameters["subset"],
                parameters["step"],
                SimpleNamespace(**spec),
            )
            size = _truth_size_text(spec, scale)
        except (AttributeError, IndexError, TypeError, ValueError):
            return ()
        rows.append({
            "label": label,
            "size": size,
            "peak": _strain_text(peak),
            "denominator": (
                _strain_text(denominator)
                if pair_id in _STRAIN_TRUTH_PAIR_IDS
                else tr("10⁻⁵（下限・全体値から除外）")
            ),
        })
    return tuple(rows)


def _position_scope_confirmed(payload: Mapping[str, Any]) -> bool:
    """Return whether the position values aggregate the registered conditions."""

    from src.core.optimizer_stage3_known_truth import GUARD_CASE_IDS

    protocol = _public_payload(payload.get("protocol", {}))
    return tuple(_sequence_values(protocol.get("guard_case_ids"))) == GUARD_CASE_IDS


def _position_scope_caption(payload: Mapping[str, Any]) -> str:
    """Return the short, always visible statement of the position aggregate."""

    if not _position_scope_confirmed(payload):
        return tr("集計した条件を確認できません。小さいほど良い")
    return tr("一様移動・短波長・局所で集計。小さいほど良い")


def _position_recovery_caption(payload: Mapping[str, Any]) -> str:
    """Return the always visible statement of the position recovery aggregate."""

    if not _position_scope_confirmed(payload):
        return tr("集計した条件を確認できません。100%に近いほど良い")
    return tr("ノイズなしとノイズありの一部の試行で集計。100%に近いほど良い")


def _spatial_recovery_caption() -> str:
    """Return the always visible statement of the spatial recovery aggregate."""

    return tr("ノイズなしとノイズあり全試行を半々に平均。100%に近いほど良い")


def _recovery_aggregate_text(payload: Mapping[str, Any]) -> str:
    """Say how two graphs of one name aggregate different cases."""

    position = (
        tr(
            "［補間方法］の振幅再現率＝短波長のノイズなしとノイズあり1試行の2条件を、"
            "解析成功点の数で重み付けて平均した値。"
        )
        if _position_scope_confirmed(payload)
        else tr("［補間方法］の振幅再現率の集計条件を確認できません。")
    )
    return position + "\n" + tr(
        "［空間処理］の振幅再現率＝短波長のノイズなしの値と、"
        "ノイズあり3試行をまとめた値を半々に平均した値。\n"
        "集計が違うため、同じ設定でも2つの値が一致するとは限りません。"
    )


def _position_scope_text(payload: Mapping[str, Any]) -> str:
    """Name the conditions behind the values of the position comparison."""

    if not _position_scope_confirmed(payload):
        return tr(
            "変位RMSEとDIC解析失敗率を集計した条件を確認できません。\n"
            "完全な結果JSONを開き直してください。"
        )
    return tr(
        "変位RMSEとDIC解析失敗率は、4条件の評価点をまとめて集計した値です: "
        "一様移動（小数画素）のノイズなし、短波長のノイズなし、"
        "短波長のノイズあり1試行、局所（狭い）のノイズあり1試行。\n"
        "短波長変位の振幅再現率は、このうち短波長の2条件の値です。"
    )


def _truth_usage_text(payload: Mapping[str, Any]) -> str:
    """Say which deformations each graph of the result screen uses."""

    position = (
        tr(
            "［補間方法］の変位RMSEと失敗率＝一様移動（小数画素）と短波長の"
            "ノイズなし、短波長と局所（狭い）のノイズあり1試行の4条件。"
        )
        if _position_scope_confirmed(payload)
        else tr("［補間方法］の変位RMSEと失敗率の集計条件を確認できません。")
    )
    return (
        tr(
            "［空間処理］の［真値誤差］の全体値＝短波長・中波長・長波長と"
            "局所3種の平均。［短波長応答］＝短波長だけ。"
        )
        + "\n" + position
    )


def _local_truth_text(payload: Mapping[str, Any]) -> str:
    """Give the shape of the local deformations; empty if it cannot be stated."""

    specs = _clean_truth_specs(payload)
    peaks = {
        _finite_number(specs.get(pair_id, {}).get("local_peak_strain"))
        for pair_id in ("local_sharp", "local_medium", "local_broad")
    }
    if len(peaks) != 1:
        return ""
    peak = peaks.pop()
    if peak is None or peak <= 0.0:
        return ""
    return tr(
        "局所の真値: 中心で εxx = {peak} のガウス形。u = {peak} X G px、"
        "v = −{peak} r G px、G = exp(−(X²+Y²)/(2r²))、X, Y は中心からの座標差 px（符号付き）。\n"
        "中心は比較に使う範囲の中央です。"
        "真のひずみが中心の値の5%以上の点だけを評価します。"
    ).format(peak=_strain_text(peak))


def _truth_note_text(available: bool = True) -> str:
    if not available:
        return tr(
            "真値の条件を確認できません。\n"
            "完全な結果JSONを開き直してください。"
        )
    return tr(
        "誤差＝|測定−真値|÷分母を0〜1に制限。小さいほど良く、失敗点は1として残します。"
        "1つの波長での再現率で、空間分解能を測った値ではありません。"
    )


def _truth_peak_description() -> str:
    """Define the largest true strain and how the three waves relate."""

    return tr(
        "真値の最大ひずみ＝ひずみの大きさ √(εxx²+εyy²+2εxy²) の最大値です。\n"
        "中波長・長波長の真値は、短波長と同じ式で λ だけが違います。"
    )


def _noise_condition_description(payload: Mapping[str, Any]) -> str:
    """Describe the synthetic-noise comparison only when its inventory agrees."""

    invalid = tr(
        "合成ノイズの強度・試行数を確認できません。\n"
        "ノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。"
    )
    protocol = _public_payload(payload.get("protocol", {}))
    from src.core.optimizer_stage3_known_truth import (
        CALCULATION_CONTRACT_VERSION,
        READ_ONLY_CALCULATION_CONTRACT_VERSIONS,
    )

    version = protocol.get("calculation_contract_version")
    if version == CALCULATION_CONTRACT_VERSION:
        # Both images receive independent noise; every noisy case has its own seed.
        shared_seeds = False
    elif version in READ_ONLY_CALCULATION_CONTRACT_VERSIONS:
        # Deformed image only, with the same three seeds for every truth pair.
        shared_seeds = True
    else:
        return invalid
    specs = tuple(
        _public_payload(raw)
        for raw in _sequence_values(protocol.get("case_specs"))
    )
    expected_pairs = set(_NOISE_TRUTH_PAIR_IDS)
    if len(specs) != 4 * len(expected_pairs):
        return invalid
    case_ids = [spec.get("case_id") for spec in specs]
    pair_ids = [spec.get("truth_pair_id") for spec in specs]
    if (
        any(not isinstance(case_id, str) or not case_id for case_id in case_ids)
        or len(set(case_ids)) != len(case_ids)
        or any(not isinstance(pair_id, str) for pair_id in pair_ids)
        or set(pair_ids) != expected_pairs
        or any(not isinstance(spec.get("noise_variant"), bool) for spec in specs)
    ):
        return invalid

    common_seeds: Optional[set[int]] = None
    all_seeds: set[int] = set()
    noisy_sigmas: list[float] = []
    for pair_id in _NOISE_TRUTH_PAIR_IDS:
        pair_specs = [spec for spec in specs if spec.get("truth_pair_id") == pair_id]
        clean = [spec for spec in pair_specs if spec.get("noise_variant") is False]
        noisy = [spec for spec in pair_specs if spec.get("noise_variant") is True]
        if len(clean) != 1 or len(noisy) != 3:
            return invalid
        clean_sigma = clean[0].get("noise_sigma")
        clean_replica = clean[0].get("noise_replica_index")
        clean_seed = clean[0].get("noise_seed")
        if (
            isinstance(clean_sigma, bool)
            or _finite_number(clean_sigma) != 0.0
            or not isinstance(clean_replica, int)
            or isinstance(clean_replica, bool)
            or clean_replica != 0
            or not isinstance(clean_seed, int)
            or isinstance(clean_seed, bool)
            or clean_seed != 0
        ):
            return invalid
        raw_replica_indices = [spec.get("noise_replica_index") for spec in noisy]
        raw_seeds = [spec.get("noise_seed") for spec in noisy]
        if (
            any(
                not isinstance(index, int) or isinstance(index, bool)
                for index in raw_replica_indices
            )
            or any(
                not isinstance(seed, int) or isinstance(seed, bool)
                for seed in raw_seeds
            )
        ):
            return invalid
        replica_indices = {int(index) for index in raw_replica_indices}
        typed_seeds = {int(seed) for seed in raw_seeds}
        if replica_indices != {1, 2, 3} or len(typed_seeds) != 3:
            return invalid
        if not shared_seeds:
            if typed_seeds & all_seeds:
                return invalid
            all_seeds |= typed_seeds
        elif common_seeds is None:
            common_seeds = typed_seeds
        elif typed_seeds != common_seeds:
            return invalid
        for spec in noisy:
            raw_sigma = spec.get("noise_sigma")
            sigma = None if isinstance(raw_sigma, bool) else _finite_number(raw_sigma)
            if sigma is None or sigma <= 0.0:
                return invalid
            noisy_sigmas.append(sigma)

    if not noisy_sigmas or any(
        not math.isclose(
            sigma, noisy_sigmas[0], rel_tol=0.0, abs_tol=1.0e-12)
        for sigma in noisy_sigmas[1:]
    ):
        return invalid
    if shared_seeds:
        return tr(
            "ノイズあり＝変形画像だけへ標準偏差{sigma}（輝度値の単位）のガウスノイズを加えた旧方式の3試行の平均です。\n"
            "参照画像のノイズが両画像で共通になるため、ノイズの影響を小さく見積もります。"
        ).format(sigma=_plain_number(noisy_sigmas[0], digits=3))
    return tr(
        "ノイズあり＝参照画像と変形画像の両方へ、標準偏差{sigma}（輝度値の単位）の独立なガウスノイズを加えた3試行の平均です。\n"
        "ノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。"
    ).format(sigma=_plain_number(noisy_sigmas[0], digits=3))


def _overall_strain_error_description() -> str:
    """Explain how the all-deformation strain error is aggregated."""

    return tr(
        "全体値は、ひずみの真値がある{count}種類の変形"
        "（短波長・中波長・長波長と局所3種）を同じ重みで平均した値です。"
        "真のひずみが0の一様移動2種類は含めません。"
        "ノイズありは変形ごとに3試行です。"
        "ひずみ誤差は真値のひずみ大きさの95百分位（下限10⁻⁵）で正規化し、0から1へ制限します。"
        "解析失敗は1として残します。"
    ).format(count=len(_STRAIN_TRUTH_PAIR_IDS))


def _icgn_description() -> str:
    return tr("IC-GNは逆合成ガウス・ニュートン法です。bspline3は3次、bspline5は5次のBスプライン補間です。サブセットは比較する画像領域、グリッド間隔は測定点の間隔で、単位は画素です。")


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    safe_headers = [str(value).replace("|", "／") for value in headers]
    lines = [
        "| " + " | ".join(safe_headers) + " |",
        "|" + "|".join("---" for _ in safe_headers) + "|",
    ]
    if rows:
        for row in rows:
            lines.append("| " + " | ".join(
                str(value).replace("|", "／").replace("\n", " ")
                for value in row
            ) + " |")
    else:
        lines.append("| " + " | ".join(
            [tr("比較できる値がありません")] + ["—"] * (len(headers) - 1)
        ) + " |")
    return lines


def render_stage3_markdown(result: object, *, historical: bool = False) -> str:
    """Render the comparison as Markdown, using the GUI's labels."""

    payload = _public_payload(result)
    position = _position_result_rows(payload)
    lines = [
        "# " + tr("位置・空間処理の比較"),
        "",
        f"**{_status_text(payload)}**",
        "",
        tr("真値が既知の生成画像で解析設定を比較しました。推奨は参考情報で、設定は自動変更しません。"),
        "",
        *_truth_summary_text(payload).replace("\n", "\n\n").split("\n"),
        "",
        "## " + tr("目次"),
        "",
        "- [" + tr("補間方法") + "](#position)",
        "- [" + tr("空間処理") + "](#spatial)",
        "- [" + tr("真値の条件") + "](#truth)",
        "- [" + tr("見方") + "](#guide)",
    ]
    if historical:
        lines.extend((
            "",
            tr("保存した結果の表示です。現在の設定とは自動で結び付きません。"),
        ))
    lines.extend((
        "",
        '<a id="position"></a>',
        "",
        "## " + tr("補間方法"),
        "",
        _recommendation_text(payload),
        "",
        _icgn_description(),
        "",
        tr("変位の二乗平均平方根誤差（RMSE）は、解析成功点について集計します。\n"
           "デジタル画像相関（DIC）の解析失敗率と合わせて比べてください。どちらも小さいほど良好です。"),
        tr("短波長変位の振幅再現率は100%に近いほど良好です。"),
        "",
        *_position_scope_text(payload).replace("\n", "\n\n").split("\n"),
        "",
    ))
    lines.extend(_markdown_table(
        (
            tr("補間方法"),
            tr("IC-GN 補間"),
            tr("変位RMSE [px]"),
            tr("短波長変位の振幅再現率 [%]"),
        ),
        [
            (
                str(row["method"]),
                str(row["interpolation"]),
                _plain_number(row["error_px"], digits=4),
                _plain_number(row["recovery_percent"], digits=1),
            )
            for row in position
        ],
    ))
    lines.extend(("",))
    lines.extend(_markdown_table(
        (
            tr("補間方法"),
            tr("IC-GN 補間"),
            tr("DIC解析失敗率 [%]"),
            tr("今回の推奨"),
        ),
        [
            (
                str(row["method"]),
                str(row["interpolation"]),
                _plain_number(row["failure_percent"], digits=2),
                "●" if row["selected"] else "",
            )
            for row in position
        ],
    ))
    lines.extend((
        "",
        '<a id="spatial"></a>',
        "",
        "## " + tr("空間処理"),
        "",
        tr("各表は1項目だけを変え、ほかは処理なしに固定しています。ノイズ低減と細かな変形の減衰を見比べて選べます。"),
        "",
        tr("ひずみの正規化真値誤差 [0–1] は、真値との差を正規化した値で、小さいほど良好です。\n"
           "DIC解析失敗点は最大誤差1として含めます。"),
        "",
        _overall_strain_error_description(),
        "",
        _noise_condition_description(payload),
        "",
        _short_wave_description(payload),
        "",
        *_recovery_aggregate_text(payload).replace("\n", "\n\n").split("\n"),
    ))
    factor_specs = (
        ("smoothing_sigma_grid", tr("変位平滑 σ [グリッド間隔]")),
        ("strain_window", tr("ひずみ計算窓 N×N")),
        ("displacement_regularization", tr("90%保持波長 [px]")),
    )
    for field, title in factor_specs:
        points = _spatial_factor_rows(payload, field)
        lines.extend(("", f"### {title}", ""))
        if field == "strain_window":
            detail_header = tr(
                "短波長ひずみの正規化真値誤差：ノイズなし／あり [0–1]"
            )
            detail_values = [
                (
                    _plain_number(point["short_clean_strain_risk"], digits=4)
                    + " / "
                    + _plain_number(point["short_noisy_strain_risk"], digits=4)
                )
                for point in points
            ]
        else:
            detail_header = tr("短波長変位の振幅再現率 [%]")
            detail_values = [
                _plain_number(point["recovery_percent"], digits=1)
                for point in points
            ]
        lines.extend(_markdown_table(
            (
                title,
                tr("ひずみの正規化真値誤差（全体値）：ノイズなし [0–1]"),
                tr("ひずみの正規化真値誤差（全体値）：ノイズあり [0–1]"),
                detail_header,
            ),
            [
                (
                    str(point["label"]),
                    _plain_number(point["clean_strain_risk"], digits=4),
                    _plain_number(point["noisy_strain_risk"], digits=4),
                    detail,
                )
                for point, detail in zip(points, detail_values)
            ],
        ))
    truth_rows = _truth_condition_rows(payload)
    local_truth = _local_truth_text(payload) if truth_rows else ""
    lines.extend((
        "",
        '<a id="truth"></a>',
        "",
        "## " + tr("真値の条件"),
        "",
    ))
    if truth_rows:
        lines.extend((
            *_truth_usage_text(payload).replace("\n", "\n\n").split("\n"),
            "",
        ))
    lines.extend(_markdown_table(
        (tr("変形"), tr("大きさ"), tr("真値の最大ひずみ"), tr("誤差の分母")),
        [
            (row["label"], row["size"], row["peak"], row["denominator"])
            for row in truth_rows
        ],
    ))
    if truth_rows:
        lines.extend((
            "",
            *_truth_peak_description().replace("\n", "\n\n").split("\n"),
        ))
    if local_truth:
        lines.extend((
            "",
            *local_truth.replace("\n", "\n\n").split("\n"),
        ))
    lines.extend((
        "",
        *_truth_note_text(bool(truth_rows)).replace("\n", "\n\n").split("\n"),
        "",
        '<a id="guide"></a>',
        "",
        "## " + tr("見方"),
        "",
        tr("ノイズあり・なしの両方を小さく保てる設定を選びます。ひずみ計算窓では短波長ひずみの正規化真値誤差も確認してください。"),
        "",
        tr("試した画像と変形での比較です。別の画像や変形でも同じ順になるとは限りません。"),
        "",
        _recovery_scope_note(),
    ))
    return "\n".join(lines) + "\n"


def _html_horizontal_axis(
    *, maximum: float, y: float, label: str, percent: bool,
) -> str:
    parts = [
        f'<line class="axis-line" x1="190" y1="{y:g}" '
        f'x2="660" y2="{y:g}"/>',
    ]
    for value in (0.0, maximum / 2.0, maximum):
        x = 190.0 + 470.0 * value / maximum
        parts.append(
            f'<line class="axis-tick" x1="{x:g}" y1="{y:g}" '
            f'x2="{x:g}" y2="{y + 7:g}"/>'
            f'<text class="tick-label" x="{x:g}" y="{y + 23:g}" '
            f'text-anchor="middle">'
            f'{escape(_axis_tick_text(value, percent=percent))}</text>'
        )
    parts.append(
        f'<text class="axis-label" x="425" y="{y + 47:g}" '
        f'text-anchor="middle">{escape(label)}</text>'
    )
    return "".join(parts)


def _html_bar_chart(
    title: str,
    points: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    axis_label: str,
    percent: bool,
    digits: int,
    scale_floor: float = 0.0,
    tooltip: str = "",
) -> str:
    tooltip_attribute = (
        f' title="{escape(tooltip, quote=True)}"' if tooltip else ""
    )
    finite_values = [
        value for point in points
        if (value := _finite_number(point.get(value_key))) is not None
    ]
    if not finite_values:
        return (
            f'<figure{tooltip_attribute}><figcaption>{escape(title)}</figcaption>'
            f'<div class="empty">{escape(tr("比較できる値がありません"))}</div>'
            "</figure>"
        )
    maximum = _nice_axis_maximum(finite_values, minimum=scale_floor)
    axis_y = 66.0 + 34.0 * max(1, len(points))
    height = axis_y + 58.0
    rows = []
    for index, point in enumerate(points):
        value = _finite_number(point.get(value_key))
        if value is None:
            continue
        y = 48 + index * 34
        width = max(0.0, min(470.0, 470.0 * value / maximum))
        color = theme.c("accent_bright") if point.get("highlight") else theme.c("accent")
        label = escape(str(point.get("label", "")))
        plain_value = _plain_number(value, digits=digits)
        value_text = escape(f"{plain_value}%" if percent else plain_value)
        rows.append(
            f'<text x="176" y="{y + 16}" text-anchor="end">{label}</text>'
            f'<rect class="bar-track" x="190" y="{y}" width="470" height="22" rx="4" '
            f'fill="{theme.c("bg_alt")}"/>'
            f'<rect class="bar-value" x="190" y="{y}" width="{width:.2f}" height="22" rx="4" '
            f'fill="{color}"/>'
            f'<text x="674" y="{y + 16}" class="value">{value_text}</text>'
        )
    return (
        f'<figure{tooltip_attribute}><figcaption>{escape(title)}</figcaption>'
        f'<svg viewBox="0 0 760 {height}" role="img" '
        f'aria-label="{escape(title, quote=True)}">'
        + "".join(rows)
        + _html_horizontal_axis(
            maximum=maximum, y=axis_y, label=axis_label, percent=percent)
        + "</svg></figure>"
    )


def _html_noise_comparison_chart(
    points: Sequence[Mapping[str, Any]],
    *,
    title: str,
    axis_label: str,
    clean_key: str = "clean_strain_risk",
    noisy_key: str = "noisy_strain_risk",
    tooltip: str = "",
) -> str:
    tooltip_attribute = (
        f' title="{escape(tooltip, quote=True)}"' if tooltip else ""
    )
    if not points or any(
        _finite_number(point.get(key)) is None
        for point in points
        for key in (clean_key, noisy_key)
    ):
        return (
            f'<figure{tooltip_attribute}><figcaption>{escape(title)}</figcaption>'
            f'<div class="empty">{escape(tr("ノイズ別の結果を確認できません"))}</div>'
            "</figure>"
        )
    axis_y = 78.0 + 46.0 * max(1, len(points))
    height = axis_y + 58.0
    rows = [
        f'<rect x="190" y="42" width="13" height="8" rx="2" '
        f'fill="{theme.c("accent_bright")}"/>'
        f'<text x="210" y="51">{escape(tr("ノイズなし"))}</text>'
        f'<rect x="330" y="42" width="13" height="8" rx="2" '
        f'fill="{theme.c("status_warn")}"/>'
        f'<text x="350" y="51">{escape(tr("ノイズあり"))}</text>'
    ]
    for index, point in enumerate(points):
        clean = float(point[clean_key])
        noisy = float(point[noisy_key])
        y = 67 + index * 46
        label = escape(str(point.get("label", "")))
        rows.append(
            f'<text x="176" y="{y + 17}" text-anchor="end">{label}</text>'
            f'<rect class="bar-track" x="190" y="{y}" width="470" height="12" rx="3" '
            f'fill="{theme.c("bg_alt")}"/>'
            f'<rect class="bar-value" x="190" y="{y}" width="{470.0 * min(1.0, max(0.0, clean)):.2f}" height="12" rx="3" '
            f'fill="{theme.c("accent_bright")}"/>'
            f'<rect class="bar-track" x="190" y="{y + 17}" width="470" height="12" rx="3" '
            f'fill="{theme.c("bg_alt")}"/>'
            f'<rect class="bar-value" x="190" y="{y + 17}" width="{470.0 * min(1.0, max(0.0, noisy)):.2f}" height="12" rx="3" '
            f'fill="{theme.c("status_warn")}"/>'
            f'<text x="674" y="{y + 11}" class="value">'
            f'{escape(_plain_number(clean, digits=4))}</text>'
            f'<text x="674" y="{y + 28}" class="value">'
            f'{escape(_plain_number(noisy, digits=4))}</text>'
        )
    return (
        f'<figure{tooltip_attribute}><figcaption>{escape(title)}</figcaption>'
        f'<svg viewBox="0 0 760 {height}" role="img" '
        f'aria-label="{escape(title, quote=True)}">'
        + "".join(rows)
        + _html_horizontal_axis(
            maximum=1.0, y=axis_y, label=axis_label, percent=False)
        + "</svg></figure>"
    )


def render_stage3_html(result: object, *, historical: bool = False) -> str:
    """Render the comparison as a standalone HTML report with graphs."""

    payload = _public_payload(result)
    short_wave_description = _short_wave_tooltip(payload)
    recovery_aggregate = _recovery_aggregate_text(payload)
    recovery_description = recovery_aggregate + "\n\n" + short_wave_description
    noise_description = _noise_condition_description(payload)
    strain_error_description = tr(
        "ひずみの正規化真値誤差 [0–1] は、真値との差を正規化した値で、小さいほど良好です。\n"
        "DIC解析失敗点は最大誤差1として含めます。"
    )
    overall_strain_description = _overall_strain_error_description()
    position_scope = _position_scope_text(payload)
    position_caption = _position_scope_caption(payload)
    truth_rows = _truth_condition_rows(payload)
    local_truth = _local_truth_text(payload) if truth_rows else ""
    truth_items = "".join(
        "<li><b>" + escape(row["label"]) + "</b>: " + escape(row["size"])
        + "<br>" + escape(tr("真値の最大ひずみ")) + " " + escape(row["peak"])
        + " / " + escape(tr("誤差の分母")) + " " + escape(row["denominator"])
        + "</li>"
        for row in truth_rows
    )
    position = _position_result_rows(payload)
    position_error = _mark_best(position, "error_px")
    position_recovery = _mark_best(
        position, "recovery_percent", target=100.0)
    position_failure = _mark_best(position, "failure_percent")
    factor_specs = (
        ("smoothing_sigma_grid", tr("変位平滑 σ [グリッド間隔]")),
        ("strain_window", tr("ひずみ計算窓 N×N")),
        ("displacement_regularization", tr("90%保持波長 [px]")),
    )
    spatial_sections = []
    for field, title in factor_specs:
        raw = _spatial_factor_rows(payload, field)
        if field == "strain_window":
            detail_chart = _html_noise_comparison_chart(
                raw,
                title=tr(
                    "短波長ひずみの正規化真値誤差 [0–1]"
                    "（小さいほど良い）"
                ),
                axis_label=tr(
                    "短波長ひずみの正規化真値誤差 [0–1]\n"
                    "小さいほど良い"
                ).splitlines()[0],
                clean_key="short_clean_strain_risk",
                noisy_key="short_noisy_strain_risk",
                tooltip=(strain_error_description + "\n\n"
                         + short_wave_description + "\n\n" + noise_description),
            )
        else:
            recovery = _mark_best(raw, "recovery_percent", target=100.0)
            detail_chart = _html_bar_chart(
                tr("{metric}：{scope}").format(
                    metric=tr("短波長変位の振幅再現率 [%]"),
                    scope=_spatial_recovery_caption(),
                ),
                recovery,
                "recovery_percent",
                axis_label=tr("短波長変位の振幅再現率 [%]"),
                percent=True,
                digits=1,
                scale_floor=100.0,
                tooltip=recovery_description,
            )
        spatial_sections.append(
            f"<h3>{escape(title)}</h3><div class=\"pair\">"
            + _html_noise_comparison_chart(
                raw,
                title=tr(
                    "ひずみの正規化真値誤差 [0–1]"
                    "（全体値＝波状と局所の平均、小さいほど良い）"
                ),
                axis_label=tr("ひずみの正規化真値誤差 [0–1]"),
                tooltip=(strain_error_description + "\n"
                         + overall_strain_description
                         + "\n\n" + noise_description),
            )
            + detail_chart
            + "</div>"
        )
    history = (
        f"<p>{escape(tr('保存した結果の表示です。現在の設定とは自動で結び付きません。'))}</p>"
        if historical else ""
    )
    language = get_language()
    report_title = tr("位置・空間処理の比較")
    noise_line = _first_display_line(noise_description)
    short_wave_line = _first_display_line(short_wave_description)
    return (
        f'<!doctype html><html lang="{language}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(report_title)}</title><style>'
        "body{font-family:'Yu Gothic UI',sans-serif;max-width:980px;margin:24px auto;"
        f"padding:0 18px;color:{theme.c('text_primary')};background:{theme.c('bg_base')}}}"
        "h1{margin-bottom:8px}h2{margin-top:32px}h3{margin-top:24px}"
        "p{line-height:1.55;margin:8px 0}.status,.recommend{padding:10px 14px;border-radius:8px;"
        f"background:{theme.c('bg_alt')}}}.recommend{{border-left:4px solid {theme.c('accent_bright')}}}"
        "figure{margin:10px 0;padding:12px;border-radius:10px;min-width:0;break-inside:avoid;"
        f"border:1px solid {theme.c('border')};background:{theme.c('bg_panel')}}}"
        "figcaption{font-size:17px;font-weight:700;margin-bottom:4px}"
        "svg{display:block;width:100%;height:auto}"
        "svg text{font-size:14px;fill:currentColor}.value{font-variant-numeric:tabular-nums}"
        ".axis-line,.axis-tick{stroke:currentColor;stroke-width:1.5}"
        ".axis-label{font-size:15px;font-weight:700}.tick-label{font-size:13px}"
        ".pair{display:grid;grid-template-columns:1fr;gap:12px}"
        ".empty{padding:28px 8px;text-align:center;opacity:.75}"
        "li{line-height:1.55;margin:6px 0}"
        "@media print{body{max-width:none;margin:0;padding:0;color:#000;background:#fff;"
        "font-family:'Times New Roman','Yu Mincho',serif}.status,.recommend{background:#fff;"
        "border:1px solid #000}.recommend{border-left:4px solid #000}"
        "figure{background:#fff;border:1px solid #000;page-break-inside:avoid}"
        "svg text{fill:#000}.axis-line,.axis-tick{stroke:#000}"
        ".bar-track{fill:#fff!important;stroke:#777;stroke-width:1}}"
        "</style></head><body>"
        f"<h1>{escape(report_title)}</h1>"
        f'<p class="status"><b>{escape(_status_text(payload))}</b></p>'
        + history
        + "<p>" + escape(tr(
            "真値が既知の生成画像で解析設定を比較しました。推奨は参考情報で、設定は自動変更しません。"
        )) + "</p>"
        + '<p class="recommend">'
        + escape(_truth_summary_text(payload)).replace("\n", "<br>") + "</p>"
        + '<nav aria-label="' + escape(tr("目次"), quote=True) + '">'
        + escape(tr("目次")) + ': '
        + '<a href="#position">' + escape(tr("補間方法")) + '</a> · '
        + '<a href="#spatial">' + escape(tr("空間処理")) + '</a> · '
        + '<a href="#truth">' + escape(tr("真値の条件")) + '</a> · '
        + '<a href="#guide">' + escape(tr("見方")) + '</a></nav>'
        + f'<h2 id="position">{escape(tr("補間方法"))}</h2>'
        + "<p>" + escape(tr(
            "変位の二乗平均平方根誤差（RMSE）は、解析成功点について集計します。\n"
            "デジタル画像相関（DIC）の解析失敗率と合わせて比べてください。どちらも小さいほど良好です。"
        )).replace("\n", "<br>") + "</p>"
        + "<p>" + escape(position_scope).replace("\n", "<br>") + "</p>"
        + f'<p class="recommend">{escape(_recommendation_text(payload))}</p>'
        + "<p>" + escape(_icgn_description()) + "</p>"
        + _html_bar_chart(
            tr("{metric}：{scope}").format(
                metric=tr("変位RMSE [px]"), scope=position_caption),
            position_error,
            "error_px",
            axis_label=tr("変位RMSE [px]"),
            percent=False,
            digits=4,
        )
        + _html_bar_chart(
            tr("{metric}：{scope}").format(
                metric=tr("短波長変位の振幅再現率 [%]"),
                scope=_position_recovery_caption(payload),
            ),
            position_recovery,
            "recovery_percent",
            axis_label=tr("短波長変位の振幅再現率 [%]"),
            percent=True,
            digits=1,
            scale_floor=100.0,
            tooltip=recovery_description,
        )
        + _html_bar_chart(
            tr("{metric}：{scope}").format(
                metric=tr("DIC解析失敗率 [%]"), scope=position_caption),
            position_failure,
            "failure_percent",
            axis_label=tr("DIC解析失敗率 [%]"),
            percent=True,
            digits=2,
            scale_floor=1.0,
        )
        + f'<h2 id="spatial">{escape(tr("空間処理"))}</h2>'
        + "<p>" + escape(strain_error_description).replace("\n", "<br>") + "</p>"
        + "<p>" + escape(overall_strain_description) + "</p>"
        + '<p>' + escape(noise_description).replace('\n', '<br>') + '</p>'
        + f'<p title="{escape(short_wave_description, quote=True)}">{escape(short_wave_line)}</p>'
        + "<p>" + escape(recovery_aggregate).replace("\n", "<br>") + "</p>"
        + "".join(spatial_sections)
        + f'<h2 id="truth">{escape(tr("真値の条件"))}</h2>'
        + (
            "<p>" + escape(_truth_usage_text(payload)).replace("\n", "<br>") + "</p>"
            if truth_rows else ""
        )
        + (f"<ul>{truth_items}</ul>" if truth_items else "")
        + (
            "<p>" + escape(_truth_peak_description()).replace("\n", "<br>") + "</p>"
            if truth_rows else ""
        )
        + (
            "<p>" + escape(local_truth).replace("\n", "<br>") + "</p>"
            if local_truth else ""
        )
        + "<p>" + escape(_truth_note_text(bool(truth_rows))).replace("\n", "<br>") + "</p>"
        + f'<h2 id="guide">{escape(tr("見方"))}</h2>'
        + "<p>" + escape(tr(
            "試した画像と変形での比較です。別の画像や変形でも同じ順になるとは限りません。"
        )) + "</p>"
        + "<p>" + escape(_recovery_scope_note()) + "</p>"
        + "</body></html>"
    )


class Stage3ReportPathTooLongError(OSError):
    """The output path exceeds this writer's Windows path-length limit."""


_STAGE3_BUNDLE_FILES = (
    "result.json", "protocol.json", "report.md", "report.html",
)


def _stage3_bundle_name_budget(root: Path) -> Optional[int]:
    if os.name != "nt":
        return None
    # Win32's ordinary limit includes a trailing NUL.  Count WCHARs, not
    # Python code points: a non-BMP character occupies two UTF-16 units.
    prefix_units = len(os.fspath(root / "x").encode(
        "utf-16-le", errors="surrogatepass")) // 2 - 1
    child_units = max(len(name) for name in _STAGE3_BUNDLE_FILES) + 1
    # Every final/staging directory also stays below MAX_PATH - 12, since
    # protocol.json plus its separator needs 14 units beyond the directory.
    return 259 - prefix_units - child_units


def _stage3_bundle_name(
    stem: str, stamp: str, suffix: int, budget: Optional[int],
) -> str:
    ending = f"_{stamp}" + (f"_{suffix:02d}" if suffix else "")
    available = 120 if budget is None else min(120, budget - len(ending))
    if available < 1:
        raise Stage3ReportPathTooLongError(
            "Stage 3 report parent leaves no room for a complete result bundle")
    return (stem[:available].rstrip("._") or "s") + ending


def write_stage3_result_bundle(result: object, output_root: Path) -> Path:
    """Write four result files under output_root, then rename the completed directory."""

    root = Path(os.path.abspath(os.fspath(output_root)))
    from src.gui.simple_optimizer_report_dialog import (
        _has_redirecting_output_component,
        _is_redirecting_output_path,
        _write_text_fsynced,
    )
    if _has_redirecting_output_component(root):
        raise OSError(
            "Stage 3 report output must not be a symbolic link or junction")
    payload = _public_payload(result)
    source = str(_first(payload, "source_path", "stage2_source_path", default="stage3"))
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", Path(source).name).strip("._") or "stage3"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    budget = _stage3_bundle_name_budget(root)
    # Refuse an unusable parent before creating anything.  The minimum final
    # name (one character plus timestamp) is longer than mkdtemp's .tmp_ name.
    _stage3_bundle_name(stem, stamp, 0, budget)
    root.mkdir(parents=True, exist_ok=True)
    if _has_redirecting_output_component(root):
        raise OSError(
            "Stage 3 report output must not be a symbolic link or junction")
    # mkdtemp claims a new directory atomically, including on a name collision.
    staging = Path(tempfile.mkdtemp(prefix=".tmp_", dir=root))
    try:
        if budget is not None and len(staging.name) > budget:
            raise Stage3ReportPathTooLongError(
                "Stage 3 report staging name exceeds the safe Windows path")
        to_json = getattr(result, "to_json", None)
        result_text = to_json(indent=2) if callable(to_json) else json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ) + "\n"
        protocol_value = getattr(result, "protocol", None)
        if protocol_value is None:
            protocol_value = payload.get("protocol")
        protocol_to_json = getattr(protocol_value, "to_json", None)
        if callable(protocol_to_json):
            protocol_text = protocol_to_json(indent=2)
        else:
            protocol_payload = _public_payload(protocol_value)
            if not protocol_payload:
                raise ValueError(
                    "Stage 3 result does not contain its complete protocol")
            protocol_text = json.dumps(
                protocol_payload,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ) + "\n"
        _write_text_fsynced(staging / "result.json", result_text)
        _write_text_fsynced(staging / "protocol.json", protocol_text)
        _write_text_fsynced(
            staging / "report.md", render_stage3_markdown(result))
        _write_text_fsynced(
            staging / "report.html", render_stage3_html(result))
        suffix = 0
        while True:
            if _has_redirecting_output_component(root):
                raise OSError(
                    "Stage 3 report output changed to a link or junction")
            final = root / _stage3_bundle_name(stem, stamp, suffix, budget)
            suffix += 1
            if final.exists() or _is_redirecting_output_path(final):
                continue
            try:
                os.rename(staging, final)
                break
            except OSError:
                if final.exists() or _is_redirecting_output_path(final):
                    continue
                raise
    except Exception:
        if (
                staging.exists()
                and not _has_redirecting_output_component(staging)
                and staging.resolve(strict=False).parent == root.resolve(strict=False)):
            for child in staging.iterdir():
                if not _has_redirecting_output_component(child):
                    child.unlink(missing_ok=True)
            staging.rmdir()
        raise
    return final




class _HorizontalBarChart(QWidget):
    """Horizontal bar chart drawn with Qt."""

    minimum_text_point_size = 9.0

    def __init__(
        self,
        title: str,
        value_key: str,
        *,
        axis_label: str,
        percent: bool,
        digits: int,
        scale_floor: float = 0.0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.value_key = value_key
        self.axis_label = axis_label
        self.percent = bool(percent)
        self.digits = digits
        self.scale_floor = float(scale_floor)
        self.points: tuple[dict[str, Any], ...] = ()
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_points(self, points: Sequence[Mapping[str, Any]]) -> None:
        self.points = tuple(dict(point) for point in points)
        self.setMinimumHeight(max(210, 112 + 30 * len(self.points)))
        self.setToolTip("\n".join(
            f"{point.get('label', '')}: "
            f"{self._value_text(point.get(self.value_key))}"
            for point in self.points
        ))
        self.update()

    def axis_maximum(self) -> float:
        finite = [
            value for point in self.points
            if (value := _finite_number(point.get(self.value_key))) is not None
        ]
        return _nice_axis_maximum(finite, minimum=self.scale_floor)

    def _value_text(self, value: Any) -> str:
        if _finite_number(value) is None:
            return tr("値なし")
        text = _plain_number(value, digits=self.digits)
        return f"{text}%" if self.percent else text

    def _set_font(
        self,
        painter: QPainter,
        *,
        bold: bool = False,
        point_size: float = minimum_text_point_size,
    ) -> None:
        font = painter.font()
        font.setPointSizeF(max(float(point_size), self.minimum_text_point_size))
        font.setBold(bold)
        painter.setFont(font)

    def _draw_axis(
        self,
        painter: QPainter,
        *,
        left: float,
        width: float,
        y: float,
        maximum: float,
    ) -> None:
        painter.setPen(QPen(QColor(theme.c("text_primary")), 1.2))
        painter.drawLine(QRectF(left, y, width, 0.0).topLeft(),
                         QRectF(left, y, width, 0.0).topRight())
        self._set_font(painter, point_size=9.0)
        for value in (0.0, maximum / 2.0, maximum):
            x = left + width * value / maximum
            painter.drawLine(QRectF(x, y, 0.0, 6.0).topLeft(),
                             QRectF(x, y, 0.0, 6.0).bottomLeft())
            painter.drawText(
                QRectF(x - 45.0, y + 7.0, 90.0, 18.0),
                Qt.AlignHCenter | Qt.AlignTop,
                _axis_tick_text(value, percent=self.percent),
            )
        self._set_font(painter, bold=True, point_size=9.0)
        painter.drawText(
            QRectF(left, y + 25.0, width, 19.0),
            Qt.AlignHCenter | Qt.AlignTop,
            self.axis_label,
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme.c("bg_panel")))
        painter.setPen(QPen(QColor(theme.c("border")), 1.0))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(
            0.5, 0.5, -0.5, -0.5), 8.0, 8.0)

        painter.setPen(QColor(theme.c("text_bright")))
        self._set_font(painter, bold=True, point_size=10.0)
        two_line_title = "\n" in self.title
        title_height = 42.0 if two_line_title else 28.0
        painter.drawText(
            QRectF(12.0, 7.0, max(0.0, self.width() - 24.0), title_height),
            Qt.AlignLeft | Qt.AlignVCenter,
            self.title,
        )
        self._set_font(painter, point_size=9.0)

        finite = [
            value for point in self.points
            if (value := _finite_number(point.get(self.value_key))) is not None
        ]
        top = 59.0 if two_line_title else 45.0
        if not finite:
            painter.setPen(QColor(theme.c("text_muted")))
            painter.drawText(
                QRectF(12.0, top, max(0.0, self.width() - 24.0),
                       max(0.0, self.height() - top - 12.0)),
                Qt.AlignCenter,
                tr("比較できる値がありません"),
            )
            return

        maximum = self.axis_maximum()
        axis_y = max(top + 35.0, self.height() - 50.0)
        bottom = self.height() - axis_y + 8.0
        row_height = max(
            24.0,
            (self.height() - top - bottom) / max(1, len(self.points)),
        )
        metrics = painter.fontMetrics()
        widest_label = max(
            (metrics.horizontalAdvance(str(point.get("label", "")))
             for point in self.points),
            default=64,
        )
        label_width = min(
            max(84.0, self.width() * 0.32),
            max(64.0, float(widest_label + 8)),
        )
        widest_value = max(
            (metrics.horizontalAdvance(self._value_text(
                point.get(self.value_key))) for point in self.points),
            default=48,
        )
        value_width = max(56.0, float(widest_value + 8))
        bar_left = label_width + 18.0
        bar_width = max(25.0, self.width() - bar_left - value_width - 14.0)
        for index, point in enumerate(self.points):
            value = _finite_number(point.get(self.value_key))
            y = top + index * row_height + max(1.0, (row_height - 19.0) / 2.0)
            painter.setPen(QColor(theme.c("text_primary")))
            painter.drawText(
                QRectF(8.0, y - 2.0, label_width, 23.0),
                Qt.AlignRight | Qt.AlignVCenter,
                str(point.get("label", "")),
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(theme.c("bg_alt")))
            painter.drawRoundedRect(
                QRectF(bar_left, y, bar_width, 19.0), 4.0, 4.0)
            if value is not None:
                color = (
                    theme.c("accent_bright")
                    if point.get("highlight") else theme.c("accent")
                )
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(
                    QRectF(
                        bar_left,
                        y,
                        max(0.0, min(bar_width, bar_width * value / maximum)),
                        19.0,
                    ),
                    4.0,
                    4.0,
                )
            painter.setPen(QColor(theme.c("text_primary")))
            painter.drawText(
                QRectF(bar_left + bar_width + 6.0, y - 2.0,
                       value_width, 23.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                self._value_text(value),
            )
        self._draw_axis(
            painter,
            left=bar_left,
            width=bar_width,
            y=axis_y,
            maximum=maximum,
        )


class _NoiseComparisonBarChart(QWidget):
    """Compare normalized strain error with and without added noise."""

    minimum_text_point_size = 9.0

    def __init__(
        self,
        title: str,
        *,
        axis_label: str,
        clean_key: str = "clean_strain_risk",
        noisy_key: str = "noisy_strain_risk",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.axis_label = axis_label
        self.clean_key = clean_key
        self.noisy_key = noisy_key
        self.points: tuple[dict[str, Any], ...] = ()
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_points(self, points: Sequence[Mapping[str, Any]]) -> None:
        self.points = tuple(dict(point) for point in points)
        self.setMinimumHeight(max(210, 128 + 32 * len(self.points)))
        self.setToolTip("\n".join(
            tr("{label}: ノイズなし {clean} / ノイズあり {noisy}").format(
                label=point.get("label", ""),
                clean=_plain_number(point.get(self.clean_key), digits=4),
                noisy=_plain_number(point.get(self.noisy_key), digits=4),
            )
            for point in self.points
        ))
        self.update()

    def axis_maximum(self) -> float:
        return 1.0

    def _set_font(
        self,
        painter: QPainter,
        *,
        bold: bool = False,
        point_size: float = minimum_text_point_size,
    ) -> None:
        font = painter.font()
        font.setPointSizeF(max(float(point_size), self.minimum_text_point_size))
        font.setBold(bold)
        painter.setFont(font)

    def _draw_axis(
        self,
        painter: QPainter,
        *,
        left: float,
        width: float,
        y: float,
    ) -> None:
        painter.setPen(QPen(QColor(theme.c("text_primary")), 1.2))
        painter.drawLine(QRectF(left, y, width, 0.0).topLeft(),
                         QRectF(left, y, width, 0.0).topRight())
        self._set_font(painter, point_size=9.0)
        for value in (0.0, 0.5, 1.0):
            x = left + width * value
            painter.drawLine(QRectF(x, y, 0.0, 6.0).topLeft(),
                             QRectF(x, y, 0.0, 6.0).bottomLeft())
            painter.drawText(
                QRectF(x - 35.0, y + 7.0, 70.0, 18.0),
                Qt.AlignHCenter | Qt.AlignTop,
                _axis_tick_text(value, percent=False),
            )
        self._set_font(painter, bold=True, point_size=9.0)
        painter.drawText(
            QRectF(left, y + 25.0, width, 19.0),
            Qt.AlignHCenter | Qt.AlignTop,
            self.axis_label,
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme.c("bg_panel")))
        painter.setPen(QPen(QColor(theme.c("border")), 1.0))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(
            0.5, 0.5, -0.5, -0.5), 8.0, 8.0)

        painter.setPen(QColor(theme.c("text_bright")))
        self._set_font(painter, bold=True, point_size=10.0)
        two_line_title = "\n" in self.title
        title_height = 42.0 if two_line_title else 28.0
        painter.drawText(
            QRectF(12.0, 5.0, max(0.0, self.width() - 24.0), title_height),
            Qt.AlignLeft | Qt.AlignVCenter,
            self.title,
        )
        self._set_font(painter, point_size=9.0)

        legend_y = 51.0 if two_line_title else 37.0
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(theme.c("accent_bright")))
        painter.drawRoundedRect(QRectF(110.0, legend_y + 3.0, 14.0, 8.0), 2.0, 2.0)
        painter.setBrush(QColor(theme.c("status_warn")))
        painter.drawRoundedRect(QRectF(232.0, legend_y + 3.0, 14.0, 8.0), 2.0, 2.0)
        painter.setPen(QColor(theme.c("text_primary")))
        painter.drawText(QRectF(129.0, legend_y - 2.0, 94.0, 20.0), tr("ノイズなし"))
        painter.drawText(QRectF(251.0, legend_y - 2.0, 88.0, 20.0), tr("ノイズあり"))

        valid = bool(self.points) and all(
            _finite_number(point.get(key)) is not None
            for point in self.points
            for key in (self.clean_key, self.noisy_key)
        )
        if not valid:
            painter.setPen(QColor(theme.c("text_muted")))
            painter.drawText(
                QRectF(12.0, legend_y + 24.0,
                       max(0.0, self.width() - 24.0),
                       max(0.0, self.height() - legend_y - 36.0)),
                Qt.AlignCenter,
                tr("ノイズ別の結果を確認できません"),
            )
            return

        top = legend_y + 25.0
        axis_y = max(top + 36.0, self.height() - 50.0)
        bottom = self.height() - axis_y + 8.0
        row_height = max(
            29.0,
            (self.height() - top - bottom) / max(1, len(self.points)),
        )
        metrics = painter.fontMetrics()
        widest_label = max(
            (metrics.horizontalAdvance(str(point.get("label", "")))
             for point in self.points),
            default=64,
        )
        label_width = min(
            max(84.0, self.width() * 0.32),
            max(64.0, float(widest_label + 8)),
        )
        widest_value = max(
            (metrics.horizontalAdvance(
                f"{float(point[self.clean_key]):.3f} / "
                f"{float(point[self.noisy_key]):.3f}")
             for point in self.points),
            default=88,
        )
        value_width = max(96.0, float(widest_value + 8))
        bar_left = label_width + 16.0
        bar_width = max(24.0, self.width() - bar_left - value_width - 10.0)
        for index, point in enumerate(self.points):
            clean = float(point[self.clean_key])
            noisy = float(point[self.noisy_key])
            y = top + index * row_height + max(0.0, (row_height - 25.0) / 2.0)
            painter.setPen(QColor(theme.c("text_primary")))
            painter.drawText(
                QRectF(6.0, y + 1.0, label_width, 24.0),
                Qt.AlignRight | Qt.AlignVCenter,
                str(point.get("label", "")),
            )
            for offset, value, color in (
                (0.0, clean, theme.c("accent_bright")),
                (13.0, noisy, theme.c("status_warn")),
            ):
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(theme.c("bg_alt")))
                painter.drawRoundedRect(
                    QRectF(bar_left, y + offset, bar_width, 10.0), 3.0, 3.0)
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(
                    QRectF(
                        bar_left,
                        y + offset,
                        bar_width * min(1.0, max(0.0, value)),
                        10.0,
                    ),
                    3.0, 3.0,
                )
            painter.setPen(QColor(theme.c("text_primary")))
            painter.drawText(
                QRectF(bar_left + bar_width + 5.0, y, value_width, 25.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"{clean:.3f} / {noisy:.3f}",
            )
        self._draw_axis(
            painter,
            left=bar_left,
            width=bar_width,
            y=axis_y,
        )


def _two_line_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    two_line_height = label.fontMetrics().lineSpacing() * 2 + 8
    label.setMaximumHeight(two_line_height)
    if "\n" in text:
        label.setMinimumHeight(two_line_height)
    return label


class Stage3ReportDialog(QDialog):
    """Show the position and spatial-processing comparison at a glance."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._result: Optional[object] = None
        self._payload: dict[str, Any] = {}
        self._bundle_dir: Optional[Path] = None
        self._historical = False
        self.setWindowTitle(tr("位置・空間処理の比較"))
        self.resize(820, 620)
        self.setMinimumSize(720, 520)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 12)
        outer.setSpacing(9)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self._title = QLabel(tr("位置・空間処理の比較"))
        self._title.setToolTip(
            tr("真値が既知の生成画像で解析設定を比較しました。推奨は参考情報で、設定は自動変更しません。\n試した画像と変形での比較です。別の画像や変形でも同じ順になるとは限りません。")
        )
        self._title.setStyleSheet(
            f"color:{theme.c('text_bright')};font-size:22px;font-weight:700;")
        title_box.addWidget(self._title)
        header.addLayout(title_box, 1)
        self._badge = QLabel()
        self._badge.setAlignment(Qt.AlignCenter)
        self._badge.setMinimumWidth(130)
        header.addWidget(self._badge)
        outer.addLayout(header)

        # Stays above the tabs to state the short wave.  Most graphs aggregate
        # other deformations too: their titles and the Known truth tab say which.
        self._short_wave_note = _two_line_label("\n")
        self._short_wave_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._short_wave_note.setStyleSheet(
            f"color:{theme.c('text_primary')};font-size:11px;")
        outer.addWidget(self._short_wave_note)

        self._tabs = QTabWidget()
        outer.addWidget(self._tabs, 1)

        position_page = QWidget()
        position_layout = QVBoxLayout(position_page)
        position_layout.setContentsMargins(10, 9, 10, 9)
        position_layout.setSpacing(7)
        self._recommendation = _two_line_label("")
        self._recommendation.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._recommendation.setStyleSheet(
            f"background:{theme.c('bg_alt')};border-left:4px solid "
            f"{theme.c('accent_bright')};padding:6px;font-weight:700;")
        position_layout.addWidget(self._recommendation)

        self._position_metric_tabs = QTabWidget()
        self._position_charts = {
            # set_result adds to these titles what each value aggregates.
            "error": _HorizontalBarChart(
                tr("変位RMSE [px]"),
                "error_px",
                axis_label=tr("変位RMSE [px]"),
                percent=False,
                digits=4,
            ),
            "recovery": _HorizontalBarChart(
                tr("短波長変位の振幅再現率 [%]"),
                "recovery_percent",
                axis_label=tr("短波長変位の振幅再現率 [%]"),
                percent=True,
                digits=1,
                scale_floor=100.0,
            ),
            "failure": _HorizontalBarChart(
                tr("DIC解析失敗率 [%]"),
                "failure_percent",
                axis_label=tr("DIC解析失敗率 [%]"),
                percent=True,
                digits=2,
                scale_floor=1.0,
            ),
        }
        self._position_metric_tabs.addTab(
            self._position_charts["error"], tr("変位RMSE [px]"))
        self._position_metric_tabs.addTab(
            self._position_charts["recovery"], tr("短波長変位の振幅再現率 [%]"))
        self._position_metric_tabs.addTab(
            self._position_charts["failure"], tr("DIC解析失敗率 [%]"))
        position_layout.addWidget(self._position_metric_tabs, 1)
        self._tabs.addTab(position_page, tr("補間方法"))

        spatial_page = QWidget()
        spatial_layout = QVBoxLayout(spatial_page)
        spatial_layout.setContentsMargins(10, 9, 10, 9)
        spatial_layout.setSpacing(7)
        self._spatial_tabs = QTabWidget()
        self._spatial_charts: dict[str, dict[str, Any]] = {}
        self._spatial_metric_tabs: dict[str, QTabWidget] = {}
        factor_specs = (
            ("smoothing_sigma_grid", tr("変位平滑 σ")),
            ("strain_window", tr("ひずみ計算窓 N×N")),
            ("displacement_regularization", tr("90%保持波長 [px]")),
        )
        for field, title in factor_specs:
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(5, 5, 5, 5)
            layout.setSpacing(5)
            metric_tabs = QTabWidget()
            error_title = tr(
                "ひずみの正規化真値誤差 [0–1]\n"
                "全体値＝波状と局所の平均。小さいほど良い"
            )
            error_chart = _NoiseComparisonBarChart(
                error_title,
                axis_label=error_title.splitlines()[0],
            )
            if field == "strain_window":
                recovery_title = tr(
                    "短波長ひずみの正規化真値誤差 [0–1]\n"
                    "小さいほど良い"
                )
                recovery_chart = _NoiseComparisonBarChart(
                    recovery_title,
                    axis_label=recovery_title.splitlines()[0],
                    clean_key="short_clean_strain_risk",
                    noisy_key="short_noisy_strain_risk",
                )
            else:
                recovery_chart = _HorizontalBarChart(
                    tr("短波長変位の振幅再現率 [%]") + "\n"
                    + _spatial_recovery_caption(),
                    "recovery_percent",
                    axis_label=tr("短波長変位の振幅再現率 [%]"),
                    percent=True,
                    digits=1,
                    scale_floor=100.0,
                )
            metric_tabs.addTab(error_chart, tr("真値誤差"))
            metric_tabs.addTab(recovery_chart, tr("短波長応答"))
            layout.addWidget(metric_tabs, 1)
            self._spatial_charts[field] = {
                "error": error_chart,
                "recovery": recovery_chart,
            }
            self._spatial_metric_tabs[field] = metric_tabs
            tab_index = self._spatial_tabs.addTab(page, title)
            if field == "smoothing_sigma_grid":
                self._spatial_tabs.setTabToolTip(
                    tab_index, tr("単位: グリッド間隔"))
        spatial_layout.addWidget(self._spatial_tabs, 1)
        self._tabs.addTab(spatial_page, tr("空間処理"))

        truth_page = QWidget()
        truth_layout = QVBoxLayout(truth_page)
        truth_layout.setContentsMargins(10, 7, 10, 7)
        truth_layout.setSpacing(5)
        self._truth_usage = _two_line_label("")
        self._truth_usage.setStyleSheet(
            f"color:{theme.c('text_primary')};font-size:11px;")
        truth_layout.addWidget(self._truth_usage)
        self._truth_table = QTableWidget(0, 4)
        self._truth_table.setHorizontalHeaderLabels((
            tr("変形"), tr("大きさ"), tr("真値の最大ひずみ"), tr("誤差の分母"),
        ))
        self._truth_table.horizontalHeaderItem(2).setToolTip(
            _truth_peak_description())
        self._truth_table.verticalHeader().hide()
        self._truth_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self._truth_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._truth_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._truth_table.setFocusPolicy(Qt.NoFocus)
        self._truth_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Fixed columns around one stretched column always fit the width, and
        # the longest cells get the room.  Text that still does not fit wraps.
        columns = self._truth_table.horizontalHeader()
        columns.setSectionResizeMode(QHeaderView.Fixed)
        columns.setSectionResizeMode(1, QHeaderView.Stretch)
        for column, width in ((0, 150), (2, 120), (3, 190)):
            self._truth_table.setColumnWidth(column, width)
        # A heading wider than its fixed column takes a second line, not an ellipsis.
        columns.setDefaultAlignment(Qt.AlignCenter | Qt.TextWordWrap)
        if columns.sectionSizeHint(2) > columns.sectionSize(2):
            columns.setMinimumHeight(2 * columns.fontMetrics().lineSpacing() + 8)
        truth_layout.addWidget(self._truth_table, 1)
        self._local_truth = _two_line_label("")
        self._local_truth.setStyleSheet(
            f"color:{theme.c('text_primary')};font-size:11px;")
        truth_layout.addWidget(self._local_truth)
        self._truth_note = _two_line_label(_truth_note_text())
        self._truth_note.setStyleSheet(
            f"color:{theme.c('text_muted')};font-size:11px;")
        truth_layout.addWidget(self._truth_note)
        self._tabs.addTab(truth_page, tr("真値の条件"))

        buttons = QHBoxLayout()
        self._record = QLabel()
        self._record.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._record.setStyleSheet(
            f"color:{theme.c('text_muted')};font-size:10px;")
        buttons.addWidget(self._record, 1)
        save_html = QPushButton(tr("HTMLレポートを保存…"))
        save_html.clicked.connect(self._save_html)
        buttons.addWidget(save_html)
        save_json = QPushButton(tr("JSONを保存…"))
        save_json.clicked.connect(self._save_json)
        buttons.addWidget(save_json)
        close = QPushButton(tr("閉じる"))
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        outer.addLayout(buttons)

    def set_result(
        self,
        result: object,
        *,
        bundle_dir: Optional[Path] = None,
        historical: bool = False,
    ) -> None:
        self._result = result
        self._payload = _public_payload(result)
        self._bundle_dir = None if bundle_dir is None else Path(bundle_dir)
        self._historical = bool(historical)
        short_wave_description = _short_wave_tooltip(self._payload)
        recovery_description = (
            _recovery_aggregate_text(self._payload)
            + "\n\n" + short_wave_description)
        noise_description = _noise_condition_description(self._payload)
        strain_error_description = tr(
            "ひずみの正規化真値誤差 [0–1] は、真値との差を正規化した値で、小さいほど良好です。\n"
            "DIC解析失敗点は最大誤差1として含めます。"
        )
        self._noise_description = noise_description
        self._short_wave_note.setText(_truth_summary_text(self._payload))
        self._short_wave_note.setToolTip(short_wave_description)
        self._spatial_tabs.setToolTip(noise_description)
        truth_rows = _truth_condition_rows(self._payload)
        self._truth_table.setRowCount(len(truth_rows))
        for row_index, row in enumerate(truth_rows):
            for column, key in enumerate(
                    ("label", "size", "peak", "denominator")):
                item = QTableWidgetItem(row[key])
                if key == "peak":
                    item.setToolTip(_truth_peak_description())
                self._truth_table.setItem(row_index, column, item)
        self._truth_note.setText(_truth_note_text(bool(truth_rows)))
        # Both refer to the rows of the table, so they go when it is empty.
        local_truth = _local_truth_text(self._payload) if truth_rows else ""
        self._truth_usage.setText(_truth_usage_text(self._payload))
        self._truth_usage.setVisible(bool(truth_rows))
        self._local_truth.setText(_first_display_line(local_truth))
        self._local_truth.setToolTip(local_truth)
        self._local_truth.setVisible(bool(local_truth))

        complete = _development_complete(self._payload)
        usable = _development_usable(self._payload)
        if self._historical:
            badge = tr("保存結果")
            color = theme.c("status_warn")
        elif not complete:
            badge = tr("比較未完了")
            color = theme.c("status_error")
        elif not usable:
            badge = tr("設定選びに使用不可")
            color = theme.c("status_warn")
        else:
            badge = tr("比較完了")
            color = theme.c("status_ok")
        self._badge.setText(badge)
        self._badge.setStyleSheet(
            f"background:{color};color:{theme.c('on_accent')};padding:8px 12px;"
            "border-radius:13px;font-weight:700;")

        recommendation = _recommendation_text(self._payload)
        self._recommendation.setText(recommendation)
        self._recommendation.setToolTip(_icgn_description())
        position = _position_result_rows(self._payload)
        position_scope = _position_scope_text(self._payload)
        position_caption = _position_scope_caption(self._payload)
        self._position_charts["error"].title = (
            tr("変位RMSE [px]") + "\n" + position_caption)
        self._position_charts["recovery"].title = (
            tr("短波長変位の振幅再現率 [%]") + "\n"
            + _position_recovery_caption(self._payload))
        self._position_charts["failure"].title = (
            tr("DIC解析失敗率 [%]") + "\n" + position_caption)
        self._position_charts["error"].set_points(
            _mark_best(position, "error_px"))
        self._position_charts["error"].setToolTip(
            tr("変位の二乗平均平方根誤差（RMSE）は、解析成功点について集計します。\n"
               "デジタル画像相関（DIC）の解析失敗率と合わせて比べてください。どちらも小さいほど良好です。")
            + "\n" + position_scope
            + "\n\n" + self._position_charts["error"].toolTip()
        )
        self._position_charts["recovery"].set_points(
            _mark_best(position, "recovery_percent", target=100.0))
        self._position_charts["failure"].set_points(
            _mark_best(position, "failure_percent"))
        self._position_charts["failure"].setToolTip(
            position_scope + "\n\n"
            + self._position_charts["failure"].toolTip())
        self._position_charts["recovery"].setToolTip(recovery_description)

        for field, charts in self._spatial_charts.items():
            raw = _spatial_factor_rows(self._payload, field)
            charts["error"].set_points(raw)
            charts["error"].setToolTip(
                strain_error_description + "\n"
                + _overall_strain_error_description()
                + "\n\n" + noise_description)
            if field == "strain_window":
                charts["recovery"].set_points(raw)
                charts["recovery"].setToolTip(
                    strain_error_description + "\n\n"
                    + short_wave_description + "\n\n" + noise_description)
            else:
                charts["recovery"].set_points(
                    _mark_best(raw, "recovery_percent", target=100.0))
                charts["recovery"].setToolTip(recovery_description)
        record = (
            tr("保存先: {name}").format(name=self._bundle_dir.name)
            if self._bundle_dir is not None else ""
        )
        record_tip = record
        if self._bundle_dir is None and not self._historical:
            record = tr("自動保存されていません")
            record_tip = tr("自動保存されていません。保存ボタンから別の場所へ保存してください。")
        self._record.setText(record)
        self._record.setToolTip(record_tip)

    def _save_html(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("HTMLレポートを保存"),
            save_locations.start_path("reports", "position_spatial_comparison.html"),
            "HTML (*.html)")
        if not path:
            return
        save_locations.remember("reports", path)
        try:
            Path(path).write_text(
                render_stage3_html(self._result, historical=self._historical),
                encoding="utf-8",
                newline="\n",
            )
        except OSError:
            QMessageBox.critical(
                self, tr("保存エラー"),
                tr("ファイルを保存できませんでした。保存先とアクセス権を確認してください。"))

    def _save_json(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("JSONを保存"),
            save_locations.start_path("reports", "position_spatial_comparison.json"),
            "JSON (*.json)")
        if not path:
            return
        save_locations.remember("reports", path)
        try:
            to_json = getattr(self._result, "to_json", None)
            text = to_json(indent=2) if callable(to_json) else json.dumps(
                self._payload,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ) + "\n"
            Path(path).write_text(text, encoding="utf-8", newline="\n")
        except (OSError, TypeError, ValueError):
            QMessageBox.critical(
                self, tr("保存エラー"),
                tr("ファイルを保存できませんでした。保存先とアクセス権を確認してください。"))


__all__ = [
    "Stage3ReportDialog",
    "format_length_mm",
    "render_stage3_html",
    "render_stage3_markdown",
    "write_stage3_result_bundle",
    "Stage3ReportPathTooLongError",
]
