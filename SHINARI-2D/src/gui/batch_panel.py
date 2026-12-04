"""Batch-analysis controls and background execution.

Users select inputs and edit their frame ranges in a table. Each completed job
saves a .dicproj project; jobs can run sequentially or in parallel.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import multiprocessing
from numbers import Integral, Real
import os
import queue as _queue
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import (
    Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple,
)

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.gui import save_locations, theme
from src.gui.imaging_panel import (
    imaging_unrecoverable_pixels_notice,
    record_input_intensity_conversion,
)
from src.gui.saved_settings import (
    SettingsFileRejected,
    checked_parameters,
    checking_failed_guidance,
    merge_issues,
    read_saved_settings,
    settings_issue_notice,
)
from src.gui.widgets import normalized_range_end
from src.core.dic_engine import (
    DICEngine, DICParameters, params_strain_measure, normalize_icgn_interp,
    recompute_result_strain_measure, native_intensity_region,
    resolve_subset_workers,
    RetiredDICMethodError, validate_active_dic_method,
    STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE, STRAIN_MEASURES,
)
# Direct batch-panel imports must capture the same product-startup source
# snapshot as the main window; this performs no GPU or worker discovery.
from src.core import gpu_execution as _gpu_execution_startup_guard  # noqa: F401

# サブセット別 CSV の Type 行に書くラベル（app_window の対応表と同一）。
_SUBSET_CSV_MEASURE_LABEL = {
    STRAIN_MEASURE_ENGINEERING: "工学ひずみ",
    STRAIN_MEASURE_GREEN_LAGRANGE: "Green-Lagrange ひずみ",
    STRAIN_MEASURE_TRUE: "真ひずみ",
}


def _subset_csv_type_label(params, measure: Optional[str] = None) -> str:
    """バッチ結果が実際に持つ測度に対応する Type ラベル。"""
    return _SUBSET_CSV_MEASURE_LABEL.get(
        measure or params_strain_measure(params), "工学ひずみ")


# 出力設定の画面と同じ短い名前（一括解析の欄に選んだ値を並べる）。
_SUBSET_CSV_COMPONENT_LABELS = {
    "u": "U", "v": "V", "exx": "Exx", "eyy": "Eyy", "exy": "Exy",
    "e1": "ε1", "e2": "ε2", "gamma_max": "γ1", "theta_p": "θ_p",
    "ezz": "ε_zz 線形", "ezz_finite": "ε_zz 有限", "gamma_eq": "γ_eq",
    "correlation": "相関係数",
}
from src.core.io_handler import (
    AnalysisFrameDtypeError,
    ImageLoader,
    ProjectFile,
    ResultExporter,
    is_acceptable_video_frame_count_shortfall,
    iter_analysis_frames,
    loader_native_dtype_stop,
    video_frame_count_shortfall_warning,
)
from src.core.analysis_input import (
    analysis_dtype_stop_warning,
    analysis_input_notice,
    apply_engine_intensity_mode,
    batch_analysis_input_notice,
    bright_outlier_notice,
    engine_normalization_record,
    nonfinite_total_warning,
    plan_analysis_input,
    plan_analysis_input_for_loader,
    plan_uses_engine_native_mode,
    reference_dtype_error_message,
    scan_bright_outliers,
)
from src.core import imaging
from src.gui.user_errors import (
    ANALYSIS,
    EXPORT,
    GENERAL,
    LOAD_SETTINGS,
    SAVE_FILE,
    user_error_message,
)
from src.i18n import get_language, join_items, tr
from src.core.reference_builder import (
    ReferenceFrameConfig,
    build_reference_from_config,
)
from src.core.static_layer import (
    _STATIC_LAYER_EXECUTION_RESULT_KEYS,
    maybe_estimate_static_layer,
    static_layer_execution_preset,
)

logger = logging.getLogger(__name__)

def _batch_csv_export_warning() -> str:
    """Return a warning when only the optional CSV export fails."""

    return tr(
        "解析プロジェクトは保存しましたが、CSVの一部または全部を保存できませんでした。\n"
        "CSVの設定と保存先を確認し、保存済みプロジェクトから再出力してください。"
    )


def _incompressibility_fields(mode: Optional[str]) -> Tuple[str, ...]:
    """Return what an incompressibility formula adds to the fields and the subset CSV.

    gamma_eq is defined only with the linear ezz model and must not be offered
    as though it were compatible with the finite model.
    """
    return {"linear": ("ezz", "gamma_eq"), "finite": ("ezz_finite",)}.get(mode, ())


def _subset_csv_suffix(components: Sequence[str]) -> str:
    """End a batch CSV name as the single-analysis export names its default."""
    ordered = tuple(key for key in ResultExporter.SUBSET_ALL_COMPONENTS if key in components)
    if ordered == ("u", "v"):
        return "_displacement.csv"
    if ordered == ResultExporter.SUBSET_STRAIN_COMPONENTS:
        return "_strain.csv"
    return "_components.csv"


def _batch_csv_names(
    basename: str,
    *,
    export_strain: bool,
    export_displacement: bool,
    csv_components: Sequence[str] = (),
) -> List[str]:
    """Return the CSV file names one job writes."""
    names = []
    if export_strain:
        names.append(f"{basename}_strain.csv")
    if export_displacement:
        names.append(f"{basename}_displacement.csv")
    if csv_components:
        names.append(basename + _subset_csv_suffix(csv_components))
    return names


def _components_csv_type_label(components: Sequence[str], params, measure: str) -> str:
    """Return the Type row the single-analysis export writes for these values."""
    keys = set(components)
    if keys & set(ResultExporter.SUBSET_STRAIN_KEYS):
        return _subset_csv_type_label(params, measure)
    if keys <= {"u", "v"}:
        return "変位"
    return "相関係数" if keys == {"correlation"} else "成分選択"


def _batch_csv_export_state(extra_preset: Optional[Dict[str, Any]]) -> str:
    """Name the processing the batch CSV values have been through."""
    if _tfilter_params_from_preset(extra_preset) is not None:
        return "filtered"
    if _correction_params_from_preset(extra_preset) is not None:
        return "corrected"
    return "raw"


def _completed_frame_count_warning(
    loader: object,
    actual: int,
    expected: int,
) -> Optional[str]:
    """Return an empty string for exact completion, a warning, or None to reject.

    A native-value sequence that stopped before a frame of another dtype is
    accepted with its own warning when at least one result exists. A shortfall
    of one or more frames from an estimated video count is accepted with a
    warning when at least one result exists. Empty results, excess frames, and
    any other mismatch for a source with an exact frame count are rejected.
    """

    actual_count = int(actual)
    expected_count = int(expected)
    if actual_count <= 0:
        return None
    if actual_count == expected_count:
        return ""
    stop = loader_native_dtype_stop(loader)
    if stop is not None and actual_count < expected_count:
        return analysis_dtype_stop_warning(stop, actual_count)
    count_is_exact = bool(getattr(loader, "frame_count_is_exact", True))
    if (
        not count_is_exact
        and is_acceptable_video_frame_count_shortfall(
            actual_count, expected_count
        )
    ):
        return video_frame_count_shortfall_warning(actual_count, expected_count)
    return None


def show_load_notices(parent, title: str, notices) -> bool:
    """Show every notice of one settings load in a single dialog; return True if shown."""
    parts = [str(text) for text in notices if text]
    if not parts:
        return False
    QMessageBox.information(parent, title, "\n\n".join(parts))
    return True


def load_notice_line(labels) -> str:
    """Build the one status-bar line shown after opening an older project, or ""."""
    parts = [str(label) for label in labels if label]
    if not parts:
        return ""
    return tr("旧版のプロジェクト: {labels}").format(labels=join_items(parts))


def is_retired_sequential_peak_fit(preset: Dict[str, Any]) -> bool:
    """Identify only the retired saved combination; preserve adaptive precedence."""
    return bool(
        str(preset.get("method", "TplMatch")) == "TplMatch"
        and bool(preset.get("update_reference", False))
        and not bool(preset.get("adaptive_reference", False))
        and not bool(preset.get("fixed_reference_carryover", False))
        and str(preset.get("subpixel_method", "parabola")) in {"parabola", "gaussian"}
    )


def uses_retired_adaptive_reference(preset: Dict[str, Any]) -> bool:
    """Identify saved ZNCC adaptive reference updating (retired 2026-11-07)."""
    return bool(
        str(preset.get("method", "TplMatch")) == "TplMatch"
        and bool(preset.get("adaptive_reference", False))
    )


def migrate_retired_adaptive_reference(preset: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy whose next analysis carries the previous solution over.

    Adaptive reference updating was replaced by the fixed reference with the
    previous solution carried over, which tracked the same deformations more
    accurately in the known-displacement comparison. Only the settings of a new
    analysis migrate: saved presets and the lineage of saved results are not
    rewritten. The old precedence over a saved sequential flag carries over,
    so the reference stays fixed.
    """
    if not uses_retired_adaptive_reference(preset):
        return preset
    return dict(preset, adaptive_reference=False, update_reference=False,
                fixed_reference_carryover=True)


def _plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# The ranges of the progressive-analysis fields (ProgressiveSubsetPanel), so
# that a corrected saved value equals the value those fields would show.
_PROGRESSIVE_START_RANGE = (3, 401)
_PROGRESSIVE_STEP_RANGE = (2, 100)
_PROGRESSIVE_RADIUS_MAXIMA = (198, 199, 200)
# The upper end of the frame-range fields of the main window.
_FRAME_INDEX_MAXIMUM = 10_000_000


def _normalized_progressive_value(
    value: Dict[str, Any], target_subset: Optional[int],
) -> Dict[str, Any]:
    """Return progressive settings moved to the values the panel fields accept."""

    fixed = dict(value)
    start = fixed.get("start_subset_size")
    if _plain_int(start):
        low, high = _PROGRESSIVE_START_RANGE
        floor = low if target_subset is None else max(low, target_subset + 2)
        start = min(max(start, floor), high)
        if start % 2 == 0:
            start = start + 1 if start + 1 <= high else start - 1
        fixed["start_subset_size"] = start
    step = fixed.get("subset_step")
    if _plain_int(step):
        low, high = _PROGRESSIVE_STEP_RANGE
        step = min(max(step, low), high)
        if step % 2 != 0:
            step = step + 1 if step + 1 <= high else step - 1
        fixed["subset_step"] = step
    radii = fixed.get("refine_search_radii")
    if (isinstance(radii, (list, tuple))
            and radii and all(_plain_int(item) for item in radii)):
        maxima = (_PROGRESSIVE_RADIUS_MAXIMA
                  if len(radii) == len(_PROGRESSIVE_RADIUS_MAXIMA)
                  else (None,) * len(radii))
        moved: List[int] = []
        for item, maximum in zip(radii, maxima):
            radius = max(int(item), 1, moved[-1] + 1 if moved else 1)
            if maximum is not None:
                radius = min(radius, maximum)
            moved.append(radius)
        fixed["refine_search_radii"] = moved
    return fixed


def normalize_saved_settings(
    preset: Mapping[str, Any],
    *,
    announce_frame_range: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Return a copy with saved values moved to the nearest accepted values.

    The rules are the ones the input fields apply while typing: odd subset
    sizes and windows, the progressive start size above the subset size, an
    even size step and increasing radii, control points of at least the
    B-spline degree + 1, and range ends above their starts (-1 still means the
    last frame). Only plain integers are moved; other types are left for the
    usual checks. The second value lists the settings groups whose correction
    changes an analysis, for the load notice. A second pass changes nothing.
    ``announce_frame_range=False`` leaves the analysis range out of that list,
    for callers that take the range from elsewhere (the batch job table).
    """

    d = copy.deepcopy(dict(preset))
    groups: List[str] = []

    def _note(label: str) -> None:
        if label not in groups:
            groups.append(label)

    # The analysis already used the next odd size for an even one, so these
    # corrections change no result and are not announced.
    subset = d.get("subset_size", 21)
    if _plain_int(subset) and subset % 2 == 0:
        subset += 1
        d["subset_size"] = subset
    for key in ("tf_hampel_window", "tf_median_window"):
        window = d.get(key)
        if _plain_int(window) and window % 2 == 0:
            d[key] = window + 1

    # Progressive values are corrected also while OFF, so that turning it on
    # later keeps values close to the saved ones instead of the defaults.
    progressive = d.get("progressive_subset")
    if isinstance(progressive, dict):
        fixed = _normalized_progressive_value(
            progressive, subset if _plain_int(subset) else None,
        )
        if fixed != progressive:
            d["progressive_subset"] = fixed
            # muDIC runs without progressive analysis.
            if (progressive.get("enabled") is True
                    and str(d.get("method", "TplMatch")) == "TplMatch"):
                _note(tr("段階的解析（研究モード）"))

    order = d.get("b_spline_order", 3)
    if _plain_int(order):
        for key in ("n_elements_x", "n_elements_y"):
            count = d.get(key)
            if _plain_int(count) and count < order + 1:
                d[key] = order + 1
                if str(d.get("method", "TplMatch")) == "muDIC":
                    _note(tr("muDIC"))

    for start_key, end_key, label, announced in (
        ("ref_start", "ref_end", tr("参照フレーム"),
         bool(d.get("ref_custom_enabled", False))),
        ("frame_start", "frame_end", tr("範囲・スケール"), announce_frame_range),
    ):
        start = d.get(start_key, 0)
        end = d.get(end_key)
        if not (_plain_int(start) and _plain_int(end)) or end < 0 or end > start:
            continue
        d[end_key] = normalized_range_end(start, end, _FRAME_INDEX_MAXIMUM)
        if announced:
            _note(label)
    return d, groups


def _is_progressive_radius_error(error: BaseException) -> bool:
    """Return True when *error* comes from radii beyond the search range."""

    from src.core.progressive_dic import ProgressiveRadiusError

    current: Optional[BaseException] = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ProgressiveRadiusError):
            return True
        current = current.__cause__ or current.__context__
    return False


def progressive_conflict_message(preset: Mapping[str, Any]) -> str:
    """Name the setting to turn off for progressive analysis, or "".

    Progressive analysis runs only with ZNCC and a fixed reference, without
    global motion prediction, and with IC-GN only on the displacement field.
    Both settings are valid choices, so neither is changed: the message names
    what to turn off. Radii beyond the search range are checked with the
    parameters (ProgressiveRadiusError).
    """

    progressive = preset.get("progressive_subset")
    if not (isinstance(progressive, Mapping)
            and progressive.get("enabled") is True):
        return ""
    if str(preset.get("method", "TplMatch")) != "TplMatch":
        return ""
    if (bool(preset.get("update_reference", False))
            and not bool(preset.get("fixed_reference_carryover", False))):
        return tr("段階的解析には固定参照が必要です。\n"
                  "［逐次参照更新］をOFFにしてください。")
    if bool(preset.get("global_motion_comp", False)):
        return tr("段階的解析は［大域動き補償］と併用できません。\n"
                  "［大域動き補償］か［段階的解析を使用］をOFFにしてください。")
    if (str(preset.get("subpixel_method", "parabola")) == "icgn"
            and str(preset.get("strain_source", "grid")) != "grid"):
        return tr("段階的解析のIC-GNでは、［ひずみ源:］に［IC-GN 勾配］を使えません。\n"
                  "［ひずみ源:］を［格子微分］にするか、［段階的解析を使用］をOFFにしてください。")
    return ""


def dic_parameters_from_preset(
    preset: Dict[str, Any],
    *,
    include_research_features: bool = True,
) -> DICParameters:
    """Rebuild analysis parameters from a saved preset.

    Used by batch overrides and project restoration. The caller controls whether
    research features are included; this function does not read the UI profile.
    Saved values are first moved to the values the input fields accept
    (normalize_saved_settings), so that an older file is not refused.
    """

    d, _corrected = normalize_saved_settings(preset)
    requested_measure = str(d.get(
        "analysis_strain_measure",
        d.get("strain_measure", STRAIN_MEASURE_ENGINEERING),
    ))
    if requested_measure not in STRAIN_MEASURES:
        requested_measure = STRAIN_MEASURE_ENGINEERING
    extra = (
        {}
        if requested_measure == STRAIN_MEASURE_ENGINEERING
        else {"strain_measure": requested_measure}
    )
    progressive = (
        d.get("progressive_subset")
        if include_research_features else None
    )
    if progressive is not None:
        if not isinstance(progressive, dict):
            raise ValueError("progressive_subset must be a mapping")
        progressive = copy.deepcopy(progressive)
        # Progressive matching is a ZNCC setting; with another method it is
        # unused, as the main window treats it.
        if str(d.get("method", "TplMatch")) != "TplMatch":
            progressive["enabled"] = False
        extra["progressive_subset"] = progressive
    if "gpu_execution_mode" in d:
        gpu_mode = str(d.get("gpu_execution_mode", "cpu"))
        if gpu_mode not in {"cpu", "auto", "required"}:
            # Unrecognized modes fall back to CPU rather than enabling GPU execution.
            gpu_mode = "cpu"
        extra["gpu_execution"] = {
            "schema_version": 1,
            "mode": gpu_mode,
            "numerical_mode": "fast",
            "fused_threads": 512,
        }
    disp_reg_lambda = (
        float(d.get("disp_reg_lambda", 0.0))
        if bool(d.get("disp_reg_enabled", False)) else 0.0
    )
    return DICParameters(
        subset_size=int(d.get("subset_size", 21)),
        step_size=int(d.get("step_size", 10)),
        search_range=int(d.get("search_range", 15)),
        # The single-analysis path and DICParameters both default to a fixed
        # reference. Missing keys in older/partial presets retain that default.
        update_reference=bool(d.get("update_reference", False)),
        global_motion_comp=bool(d.get("global_motion_comp", False)),
        adaptive_reference=bool(d.get("adaptive_reference", False)),
        adaptive_update_threshold=float(
            d.get("adaptive_update_threshold", 0.7)
        ),
        adaptive_min_correlation=float(
            d.get("adaptive_min_correlation", 0.4)
        ),
        adaptive_max_fail=int(d.get("adaptive_max_fail", 5)),
        fixed_reference_carryover=bool(d.get("fixed_reference_carryover", False)),
        subpixel_method=str(d.get("subpixel_method", "parabola")),
        icgn_max_iter=int(d.get("icgn_max_iter", 20)),
        icgn_conv_tol=float(d.get("icgn_conv_tol", 1.0e-2)),
        icgn_reject_zncc=float(d.get("icgn_reject_zncc", 0.5)),
        icgn_interp=normalize_icgn_interp(d.get("icgn_interp"))[0],
        icgn_fallback=str(d.get("icgn_fallback", "nan")),
        # Presets and projects saved before the quadratic shape function
        # existed have no key and keep the affine (first-order) warp.
        icgn_shape=str(d.get("icgn_shape", "affine")),
        icgn_seed_retry=bool(d.get("icgn_seed_retry", True)),
        icgn_seed_retry_max_dev=float(
            d.get("icgn_seed_retry_max_dev", 2.0)
        ),
        rematch_outlier_threshold=float(d.get("correction_threshold", 2.0)),
        rematch_outlier_epsilon=float(d.get("rematch_outlier_epsilon", 0.1)),
        method=str(d.get("method", "TplMatch")),
        n_elements_x=int(d.get("n_elements_x", 10)),
        n_elements_y=int(d.get("n_elements_y", 10)),
        b_spline_order=int(d.get("b_spline_order", 3)),
        mudic_seed=int(d.get("mudic_seed", 21)),
        mudic_tol=float(d.get("mudic_tol", 1e-6)),
        mudic_max_iter=int(d.get("mudic_max_iter", 40)),
        lk_max_level=int(d.get("lk_max_level", 3)),
        lk_max_iter=int(d.get("lk_max_iter", 30)),
        lk_epsilon=float(d.get("lk_epsilon", 0.01)),
        displacement_smoothing_sigma=float(
            d.get("displacement_smoothing_sigma", 0.0)
        ),
        strain_window=int(d.get("strain_window", 1)),
        strain_source=str(d.get("strain_source", "grid")),
        disp_reg_lambda=disp_reg_lambda,
        preprocess_blur_sigma=float(d.get("preprocess_blur_sigma", 0.0)),
        preprocess_clahe=bool(d.get("preprocess_clahe", False)),
        preprocess_clahe_clip=float(d.get("preprocess_clahe_clip", 2.0)),
        preprocess_clahe_tile=int(d.get("preprocess_clahe_tile", 8)),
        preprocess_static_layer=bool(
            d.get("preprocess_static_layer", False)
        ),
        preprocess_static_layer_strength=float(
            d.get("preprocess_static_layer_strength", 1.0)
        ),
        preprocess_static_layer_method=str(
            d.get("preprocess_static_layer_method", "median")
        ),
        preprocess_static_layer_k=int(
            d.get("preprocess_static_layer_k", 0)
        ),
        preprocess_static_layer_k_max=int(
            d.get("preprocess_static_layer_k_max", 512)
        ),
        preprocess_static_layer_lo_ratio=float(
            d.get("preprocess_static_layer_lo_ratio", 0.35)
        ),
        preprocess_static_layer_hi_ratio=float(
            d.get("preprocess_static_layer_hi_ratio", 0.60)
        ),
        preprocess_static_layer_detect_sigma=float(
            d.get("preprocess_static_layer_detect_sigma", 4.0)
        ),
        n_workers=int(d.get("n_workers", 0)),
        use_gpu=bool(d.get("use_gpu", False)),
        extra=extra,
    )


class _FpsCellDelegate(QStyledItemDelegate):
    """Edit a job's FPS as a number: finite and 0 or more.

    A plain text cell let "30fps" fall back silently to the previous FPS and
    kept a negative FPS. The editor has the range of the main window's FPS.
    """

    def createEditor(self, parent, option, index):  # noqa: N802 (Qt override)
        editor = QDoubleSpinBox(parent)
        editor.setRange(0.0, 1_000_000.0)
        editor.setDecimals(3)
        editor.setFrame(False)
        editor.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return editor

    def setEditorData(self, editor, index):  # noqa: N802 (Qt override)
        try:
            value = float(index.data() or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        editor.setValue(value if math.isfinite(value) and value >= 0.0 else 0.0)

    def setModelData(self, editor, model, index):  # noqa: N802 (Qt override)
        editor.interpretText()
        value = float(editor.value())
        model.setData(index, f"{value:.3f}" if value else "0")


class _BatchInputValidationError(ValueError):
    """A controlled, actionable validation message that may reach the GUI."""


class _BatchAnalysisError(RuntimeError):
    """A controlled analysis failure message that may reach the GUI."""


class _TemporalSettingsUnsetError(ValueError):
    """Time integration is enabled, but its window or cutoff is still unset.

    This is a settings omission, not a malformed file, so the batch preflight
    turns it into its own actionable message instead of the generic
    settings-file text.
    """


# Video extensions targeted by the batch-analysis tab
_BATCH_VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")


def _prepare_batch_reference(
    loader, config: Optional[ReferenceFrameConfig], input_mode="legacy_uint8",
):
    """Return (reference, frame_iterator, iterator_start_index).

    An enabled custom reference uses the configured count/offset or range/source
    and leaves all selected analysis frames in the iterator. Otherwise, the
    first selected frame becomes the reference and is consumed from the iterator.
    """
    try:
        reference = build_reference_from_config(
            loader, config, input_mode=input_mode,
        )
    except AnalysisFrameDtypeError as exc:
        raise _BatchAnalysisError(reference_dtype_error_message(exc)) from exc
    frame_iter = iter_analysis_frames(loader, input_mode)
    if reference is not None:
        return reference, frame_iter, 0

    reference = next(frame_iter, None)
    if reference is None:
        raise _BatchAnalysisError(tr("フレームを1枚も読み込めませんでした"))
    return reference, frame_iter, 1


def _require_batch_frame_dimensions(
    reference: np.ndarray, frame: np.ndarray, *, frame_number: int,
    source: Path,
) -> None:
    """Reject changing image dimensions before saving a project."""
    reference_shape = np.asarray(reference).shape
    frame_shape = np.asarray(frame).shape
    reference_hw = reference_shape[:2]
    frame_hw = frame_shape[:2]
    # Matching non-image shapes are left to the analysis engine to validate.
    # An image/scalar mismatch is rejected below.
    if (len(reference_shape) < 2 and len(frame_shape) < 2
            and reference_shape == frame_shape):
        return
    if (len(reference_shape) >= 2 and len(frame_shape) >= 2
            and frame_hw == reference_hw):
        return
    reference_height = int(reference_hw[0]) if len(reference_hw) >= 1 else 0
    reference_width = int(reference_hw[1]) if len(reference_hw) >= 2 else 0
    frame_height = int(frame_hw[0]) if len(frame_hw) >= 1 else 0
    frame_width = int(frame_hw[1]) if len(frame_hw) >= 2 else 0
    raise _BatchInputValidationError(tr(
        "入力画像の寸法が途中で変わりました。基準: "
        "{reference_width}×{reference_height} px、対象: "
        "{frame_width}×{frame_height} px、フレーム: {frame_number}、"
        "入力元: {source}"
    ).format(
        reference_width=reference_width,
        reference_height=reference_height,
        frame_width=frame_width,
        frame_height=frame_height,
        frame_number=int(frame_number),
        source=source,
    ))


def _expected_batch_result_count(
    job,
    ref_config: Optional[ReferenceFrameConfig] = None,
) -> int:
    """Return the expected result count for the selected frame range.

    end_frame is exclusive. A first-frame reference consumes one selected image;
    an enabled custom reference leaves every selected image as an analysis target.
    Video counts depend on the source metadata.
    """

    frame_step = int(job.step)
    if frame_step <= 0:
        return 0
    selected_start = max(0, int(job.start_frame))
    selected_end = min(int(job.end_frame), int(job.n_source_frames))
    selected_count = max(
        0,
        (selected_end - selected_start + frame_step - 1) // frame_step,
    )
    custom_reference = bool(
        ref_config is not None and ref_config.enabled
    )
    return max(0, selected_count - (0 if custom_reference else 1))


def _batch_imaging_pipeline_json(
    extra_preset: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Serialize the enabled image-processing pipeline for batch execution.

    The preset uses the same enabled/pipeline structure as single analysis.
    """
    state = (extra_preset or {}).get("imaging")
    if not isinstance(state, dict) or not bool(state.get("enabled", False)):
        return None
    pipeline = state.get("pipeline")
    if not isinstance(pipeline, dict):
        raise _BatchInputValidationError(tr("有効な処理ステップがありません。"))
    pipeline_json = json.dumps(pipeline, ensure_ascii=False)
    if not imaging.has_enabled_steps(pipeline_json):
        raise _BatchInputValidationError(tr("有効な処理ステップがありません。"))
    return pipeline_json


def _orphaned_imaging_source_message(
    path: Path, reason: str = imaging.OrphanedImagingOutputError.REASON_PIPELINE,
) -> str:
    """Explain why a processed folder cannot be reused without its original input.

    reason distinguishes different processing settings from an output inventory
    that no longer matches the folder contents.
    """

    if reason == imaging.OrphanedImagingOutputError.REASON_INVENTORY:
        return tr(
            "{name} は画像処理済みのフォルダで、記録された画像と一致しないか、照合できません。\n"
            "元の入力を指定するか、フォルダを完全にコピーし直してから実行してください。"
        ).format(name=Path(path).name)
    return tr(
        "{name} は画像処理済みのフォルダで、元の入力を使えません。\n"
        "［解析前に画像処理を実行］をOFFにするか、元の入力を指定してから実行してください。"
    ).format(name=Path(path).name)


def _preflight_batch_imaging_sources(
    jobs: Iterable["BatchJob"],
    ref_config: Optional[ReferenceFrameConfig],
    extra_preset: Optional[Dict[str, Any]],
) -> None:
    """Reject incompatible processed inputs before starting any job.

    The per-job preparation repeats this check before using each source.
    """
    pipeline_json = _batch_imaging_pipeline_json(extra_preset)
    if pipeline_json is None:
        return
    sources = [Path(job.path) for job in jobs]
    if (
        ref_config is not None
        and ref_config.enabled
        and ref_config.use_range
        and ref_config.source_path
    ):
        sources.append(Path(ref_config.source_path))
    for source in sources:
        try:
            imaging.resolve_imaging_input(source, pipeline_json, verify_inventory=False)
        except imaging.OrphanedImagingOutputError as exc:
            raise _BatchInputValidationError(
                _orphaned_imaging_source_message(exc.path, exc.reason)
            ) from exc


def _batch_imaging_integer_notice(
    analysis_path: Path, extra_preset: Optional[Dict[str, Any]],
) -> str:
    """A job's notice for processed images saved with unrestorable pixels, or "".

    The counts come from the manifest of the processed folder, whether this
    job wrote it or reused it.
    """
    try:
        if _batch_imaging_pipeline_json(extra_preset) is None:
            return ""
        folder = Path(analysis_path)
        manifest = imaging.read_manifest(folder) if folder.is_dir() else None
        record = imaging.integer_output_from_manifest(manifest)
        if record is None:
            return ""
        return imaging_unrecoverable_pixels_notice(record, int(manifest.get("n_frames", 0)))
    except Exception:
        logger.debug("No 16-bit notice for %s", analysis_path, exc_info=True)
        return ""


def _prepare_batch_imaging_sources(
    job_path: Path,
    ref_config: Optional[ReferenceFrameConfig],
    extra_preset: Optional[Dict[str, Any]],
    *,
    cancel: Optional[Callable[[], bool]] = None,
) -> Tuple[Path, Optional[ReferenceFrameConfig]]:
    """Apply the captured Imaging pipeline to analysis/reference sources.

    Returns runtime-only processed paths.  Saved project provenance continues
    to point at the user's original sources and original reference config.
    """
    pipeline_json = _batch_imaging_pipeline_json(extra_preset)
    if pipeline_json is None:
        return Path(job_path), ref_config

    processed_by_raw: Dict[Path, Path] = {}

    def _process(source: Path) -> Path:
        # A completed image-processing folder whose original input is gone is
        # used as is with the same settings and refused with other settings;
        # it is never processed a second time.
        try:
            raw, already_processed = imaging.resolve_imaging_input(
                Path(source), pipeline_json, cancel=cancel)
        except imaging.ImagingCancelledError as exc:
            raise InterruptedError(tr("停止されました")) from exc
        except imaging.OrphanedImagingOutputError as exc:
            raise _BatchInputValidationError(
                _orphaned_imaging_source_message(exc.path, exc.reason)
            ) from exc
        raw = raw.resolve()
        if already_processed:
            return raw
        cached = processed_by_raw.get(raw)
        if cached is not None:
            return cached
        out_dir = imaging.imaging_output_dir(raw, pipeline_json)
        result = imaging.run_imaging(
            raw,
            pipeline_json,
            out_dir=out_dir,
            use_cache=True,
            cancel=cancel,
        )
        if not result.ok or result.out_dir is None:
            # A stop request wins even if the imaging worker reports a
            # concurrent ordinary failure before it can mark its result as
            # cancelled.  Otherwise a stopped parallel child is counted as an
            # analysis error in the parent panel.
            if result.cancelled or (cancel is not None and cancel()):
                raise InterruptedError(tr("停止されました"))
            # Keep the cause so that the job message can name a known one,
            # such as a step area outside this series' images.  A missing
            # input keeps its type so the job message says it was not found.
            log_message = tr("画像処理に失敗しました: {msg}").format(
                msg=result.message or tr("出力先を取得できませんでした")
            )
            if isinstance(result.error, FileNotFoundError):
                raise FileNotFoundError(log_message) from result.error
            raise RuntimeError(log_message) from result.error
        processed = Path(result.out_dir)
        processed_by_raw[raw] = processed
        return processed

    analysis_path = _process(Path(job_path))
    effective_ref = ref_config
    if (
        ref_config is not None
        and ref_config.enabled
        and ref_config.use_range
        and ref_config.source_path
    ):
        ref_dict = ref_config.to_dict()
        ref_dict["source_path"] = str(_process(Path(ref_config.source_path)))
        effective_ref = ReferenceFrameConfig.from_dict(ref_dict)
    return analysis_path, effective_ref


@dataclass
class BatchJob:
    """One table row: a video, an image-sequence folder, or a multipage TIFF."""

    path: Path
    fps: float
    start_frame: int
    end_frame: int        # exclusive (end_frame itself is not included)
    step: int
    n_source_frames: int  # total frame count of the input source
    status: str = "待機"


# ============================================================
# UI table column definitions
# ============================================================

_COL_FILE   = 0
_COL_FPS    = 1
_COL_START  = 2
_COL_END    = 3
_COL_STEP   = 4
_COL_TOTAL  = 5
_COL_STATUS = 6

_COLUMNS = ["ファイル名", "FPS", "開始フレーム", "終了フレーム", "ステップ", "総フレーム", "状態"]


# ============================================================
# Save-format helpers (unified with the single-analysis-path ProjectFile,
# using the same .dicproj zip format)
# ============================================================

# Additional processing, physical-scale, and display settings saved in the
# project preset and restored by the single-analysis GUI.
_BATCH_EXTRA_PRESET_KEYS = (
    # Requested output/display strain measure.  muDIC itself stores
    # engineering strain, so this must be kept separately from the stored
    # analysis measure in order to convert batch CSV output correctly.
    "strain_measure",
    # Requested and actual compute-device provenance.  This is execution
    # policy, not a scientific DIC parameter.
    "gpu_execution_mode",
    "gpu_execution_meta",
    # Integrated analysis-before-DIC image processing.  This is both persisted
    # and executed by every serial/parallel batch job.
    "imaging",
    # physical scale
    "scale_mm_per_px",
    # post-processing (reproduced on load via apply_correction_to_result)
    "correction_enabled",
    "correction_threshold",
    "correction_window",
    "correction_degree",
    "correction_mode",
    # incompressibility assumption (derives the 3rd strain axis in post-processing)
    "incompressibility_enabled",
    "incompressibility_formula",
    # temporal filter (recomputed on load)
    # Linear-trend removal and the high-pass filter were removed from the screens, so tf_detrend_on,
    # tf_hp_on and tf_hp_hz are not listed here and are never written; only the first two are read
    # from an old preset, by removed_tfilter_options_notice, to warn that they are ignored.
    "tf_hampel_on", "tf_hampel_window", "tf_hampel_n_sigma",
    "tf_median_on", "tf_median_window",
    "tf_ma_on",     "tf_ma_window",
    "tf_lp_on",     "tf_lp_hz",
    # whether the post-analysis filter is applied to output (batch CSV/export)
    "tf_apply_on_output",
    # Displacement regularization requires an explicit enable flag: the spin
    # value remains visible even while disabled.
    "disp_reg_enabled",
    # Research-feature settings are saved independently of the visible UI profile.
    "progressive_subset",
    "confidence_temporal_integration",
    # display-time interpolation mode (data-independent, saved to the preset so
    # it can be restored on open)
    "overlay_interpolation",
    # heatmap deformation-following mode (display only, restored on open)
    "overlay_follow_deformation",
    # Draw style combines interpolation and deformation-following.
    # The separate keys remain for readers that do not recognize draw_style.
    "draw_style",
    # Save the selected result field and colour map as project display settings.
    "overlay_field",
    "overlay_colormap",
)


def _requested_output_strain_measure(
    params: DICParameters,
    extra_preset: Optional[Dict[str, Any]],
) -> str:
    """Return the requested output strain measure, falling back to the backend measure.

    The saved GUI setting can differ from the strain measure stored by the backend;
    conversion is applied separately before CSV export.
    """
    requested = str((extra_preset or {}).get(
        "strain_measure", params_strain_measure(params)))
    return (requested if requested in STRAIN_MEASURES
            else params_strain_measure(params))


def _convert_results_to_strain_measure(
    results: List[Any],
    *,
    source_measure: str,
    target_measure: str,
    step_size: int,
    displacement_smoothing_sigma: float,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
) -> List[Any]:
    """Convert result strain fields without relabelling stored values."""
    if target_measure == source_measure:
        return results
    return [
        recompute_result_strain_measure(
            result,
            target_measure,
            step=float(step_size),
            displacement_smoothing_sigma=displacement_smoothing_sigma,
            strain_window=strain_window,
            disp_reg_lambda=disp_reg_lambda,
            source_measure=source_measure,
        )
        for result in results
    ]


def _canonical_confidence_temporal_preset_value(value: Any) -> Dict[str, Any]:
    """時間統合presetをMainWindowと共通の入れ子形式へ正規化する。"""

    if not isinstance(value, dict):
        raise ValueError("confidence_temporal_integration must be a mapping")

    from src.core.temporal_integration import (
        ALGORITHM_VERSION,
        LEGACY_ALGORITHM_VERSIONS,
        METHOD_ID,
        ConfidenceTemporalIntegrationParameters,
    )

    raw = value
    if "parameters" in value:
        allowed_outer = {
            "schema_version", "method", "algorithm_version", "parameters",
        }
        unknown_outer = sorted(set(value) - allowed_outer)
        if unknown_outer:
            raise ValueError(
                "unknown confidence temporal integration keys: "
                + ", ".join(unknown_outer)
            )
        schema = value.get("schema_version", 1)
        if (
            isinstance(schema, bool)
            or not isinstance(schema, Integral)
            or int(schema) != 1
        ):
            raise ValueError(
                "unsupported confidence temporal integration schema"
            )
        if value.get("method", METHOD_ID) != METHOD_ID:
            raise ValueError(
                "unsupported confidence temporal integration method"
            )
        algorithm = value.get("algorithm_version", ALGORITHM_VERSION)
        if (
            algorithm != ALGORITHM_VERSION
            and (
                not isinstance(algorithm, str)
                or algorithm not in LEGACY_ALGORITHM_VERSIONS
            )
        ):
            raise ValueError(
                "unsupported confidence temporal integration algorithm"
            )
        raw = value.get("parameters")
        if not isinstance(raw, dict):
            raise ValueError(
                "confidence temporal integration parameters must be a mapping"
            )

    allowed = {"enabled", "window_frames", "cutoff_hz"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(
            "unknown confidence temporal integration keys: "
            + ", ".join(unknown)
        )
    enabled_value = raw.get("enabled", False)
    window_value = raw.get("window_frames")
    if isinstance(window_value, bool) or not isinstance(window_value, Integral):
        window_value = None
    cutoff_value = raw.get("cutoff_hz")
    if isinstance(cutoff_value, bool) or not isinstance(cutoff_value, Real):
        cutoff_value = None
    enabled = enabled_value if isinstance(enabled_value, bool) else False
    if enabled and (window_value is None or cutoff_value is None):
        raise _TemporalSettingsUnsetError(
            "enabled temporal integration requires an explicit window and cutoff"
        )
    params = ConfidenceTemporalIntegrationParameters(
        # The JSON string "false" must not enable temporal estimation via truthiness.
        enabled=enabled,
        window_frames=(int(window_value) if window_value is not None else None),
        cutoff_hz=(float(cutoff_value) if cutoff_value is not None else None),
    )
    return {
        "schema_version": 1,
        "method": METHOD_ID,
        "algorithm_version": ALGORITHM_VERSION,
        "parameters": {
            "enabled": bool(params.enabled),
            "window_frames": (int(params.window_frames)
                              if window_value is not None else None),
            "cutoff_hz": (float(params.cutoff_hz)
                          if cutoff_value is not None else None),
        },
    }


def _build_dicproj_preset(
    params_dict: Dict[str, Any],
    job_dict: Dict[str, Any],
    ref_config_dict: Optional[Dict[str, Any]] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    extra_preset: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the preset saved by ProjectFile and restored by the analysis GUI.

    roi contains pixel coordinates (x, y, width, height). extra_preset supplies
    the additional processing, physical-scale, and display settings.
    """
    if roi is not None and (
        len(roi) != 4 or int(roi[2]) <= 0 or int(roi[3]) <= 0
    ):
        # Treat an invalid range the same as a disabled ROI
        roi = None
    params_extra = params_dict.get("extra")
    params_gpu_settings = (
        params_extra.get("gpu_execution")
        if isinstance(params_extra, dict) else None
    )
    params_gpu_mode = (
        str(params_gpu_settings.get("mode", "cpu")).strip().lower()
        if isinstance(params_gpu_settings, dict) else "cpu"
    )
    if params_gpu_mode not in {"cpu", "auto", "required"}:
        params_gpu_mode = "cpu"

    preset = {
        "analysis_input": "native",
        "method": str(params_dict.get("method", "TplMatch")),
        "subset_size": int(params_dict.get("subset_size", 21)),
        "step_size": int(params_dict.get("step_size", 10)),
        "search_range": int(params_dict.get("search_range", 15)),
        # An omitted update_reference key retains the fixed-reference default.
        "update_reference": bool(params_dict.get("update_reference", False)),
        "global_motion_comp": bool(params_dict.get("global_motion_comp", False)),
        "adaptive_reference": bool(params_dict.get("adaptive_reference", False)),
        "adaptive_update_threshold": float(
            params_dict.get("adaptive_update_threshold", 0.7)
        ),
        "adaptive_min_correlation": float(
            params_dict.get("adaptive_min_correlation", 0.4)
        ),
        "adaptive_max_fail": int(params_dict.get("adaptive_max_fail", 5)),
        "fixed_reference_carryover": bool(
            params_dict.get("fixed_reference_carryover", False)
        ),
        "subpixel_method": str(params_dict.get("subpixel_method", "parabola")),
        "icgn_max_iter": int(params_dict.get("icgn_max_iter", 20)),
        "icgn_conv_tol": float(params_dict.get("icgn_conv_tol", 1.0e-2)),
        "icgn_reject_zncc": float(params_dict.get("icgn_reject_zncc", 0.5)),
        "icgn_interp": str(params_dict.get("icgn_interp", "bspline5")),
        "icgn_fallback": str(params_dict.get("icgn_fallback", "nan")),
        "icgn_shape": str(params_dict.get("icgn_shape", "affine")),
        "icgn_seed_retry": bool(params_dict.get("icgn_seed_retry", True)),
        "icgn_seed_retry_max_dev": float(
            params_dict.get("icgn_seed_retry_max_dev", 2.0)
        ),
        "correction_threshold": float(params_dict.get("rematch_outlier_threshold", 2.0)),
        "rematch_outlier_epsilon": float(params_dict.get("rematch_outlier_epsilon", 0.1)),
        "displacement_smoothing_sigma": float(
            params_dict.get("displacement_smoothing_sigma", 0.0)
        ),
        "strain_window": int(params_dict.get("strain_window", 1)),
        "disp_reg_lambda": float(params_dict.get("disp_reg_lambda", 0.0)),
        "strain_source": str(params_dict.get("strain_source", "grid")),
        "preprocess_blur_sigma": float(params_dict.get("preprocess_blur_sigma", 0.0)),
        "preprocess_clahe": bool(params_dict.get("preprocess_clahe", False)),
        "preprocess_clahe_clip": float(params_dict.get("preprocess_clahe_clip", 2.0)),
        "preprocess_clahe_tile": int(params_dict.get("preprocess_clahe_tile", 8)),
        # Ghost removal (static-layer removal) flags/parameters.
        # The large delta/mask arrays are intentionally not included here (each
        # job estimates them from its own loader).
        "preprocess_static_layer": bool(
            params_dict.get("preprocess_static_layer", False)
        ),
        "preprocess_static_layer_strength": float(
            params_dict.get("preprocess_static_layer_strength", 1.0)
        ),
        "preprocess_static_layer_method": str(
            params_dict.get("preprocess_static_layer_method", "median")
        ),
        "preprocess_static_layer_k": int(
            params_dict.get("preprocess_static_layer_k", 0)
        ),
        "preprocess_static_layer_k_max": int(
            params_dict.get("preprocess_static_layer_k_max", 512)
        ),
        "preprocess_static_layer_lo_ratio": float(
            params_dict.get("preprocess_static_layer_lo_ratio", 0.35)
        ),
        "preprocess_static_layer_hi_ratio": float(
            params_dict.get("preprocess_static_layer_hi_ratio", 0.60)
        ),
        "preprocess_static_layer_detect_sigma": float(
            params_dict.get("preprocess_static_layer_detect_sigma", 4.0)
        ),
        # Keep the legacy GPU flag false; gpu_execution_mode selects the device.
        "use_gpu": False,
        "gpu_execution_mode": params_gpu_mode,
        "n_elements_x": int(params_dict.get("n_elements_x", 10)),
        "n_elements_y": int(params_dict.get("n_elements_y", 10)),
        "b_spline_order": int(params_dict.get("b_spline_order", 3)),
        "mudic_seed": int(params_dict.get("mudic_seed", 21)),
        "mudic_tol": float(params_dict.get("mudic_tol", 1.0e-6)),
        "mudic_max_iter": int(params_dict.get("mudic_max_iter", 40)),
        "lk_max_level": int(params_dict.get("lk_max_level", 3)),
        "lk_max_iter": int(params_dict.get("lk_max_iter", 30)),
        "lk_epsilon": float(params_dict.get("lk_epsilon", 0.01)),
        "fps": float(job_dict.get("fps", 0.0)),
        # scale_mm_per_px is filled in from extra_preset, so set 0.0 as a
        # placeholder here and merge it in later
        "scale_mm_per_px": 0.0,
        "frame_start": int(job_dict.get("start_frame", 0)),
        "frame_end": int(job_dict.get("end_frame", -1)),
        "frame_step": int(job_dict.get("step", 1)),
        "roi_enabled": roi is not None,
        "roi": [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])]
        if roi is not None else [0, 0, 0, 0],
    }
    if ref_config_dict:
        enabled = bool(ref_config_dict.get("enabled", False))
        use_range = bool(ref_config_dict.get("use_range", False))

        # Count/offset keys remain for older readers. They cannot represent an
        # independent reference range, which is disabled in this representation.
        legacy_enabled = enabled and not use_range
        preset["ref_avg_enabled"] = legacy_enabled
        preset["ref_avg_n_frames"] = int(ref_config_dict.get("n_frames", 1))
        preset["ref_avg_start_offset"] = int(
            ref_config_dict.get("start_offset", 0)
        )

        if use_range:
            # Save range-specific keys only in range mode. Their presence makes
            # the GUI use range semantics instead of the count/offset settings.
            source_path = str(ref_config_dict.get("source_path") or "")
            source_mode = "same"
            if source_path:
                source_mode = (
                    "folder" if Path(source_path).is_dir() else "file"
                )
            ref_end = ref_config_dict.get("ref_end", None)
            preset.update({
                "ref_custom_enabled": enabled,
                "ref_source_mode": source_mode,
                "ref_source_path": source_path,
                "ref_start": int(ref_config_dict.get("ref_start", 0)),
                "ref_end": -1 if ref_end is None else int(ref_end),
                "ref_step": int(ref_config_dict.get("ref_step", 1)),
            })
    # Merge supplemental settings when supplied; otherwise retain defaults.
    if extra_preset:
        for k in _BATCH_EXTRA_PRESET_KEYS:
            if k in extra_preset and k != "confidence_temporal_integration":
                preset[k] = copy.deepcopy(extra_preset[k])
        if "confidence_temporal_integration" in extra_preset:
            preset["confidence_temporal_integration"] = (
                _canonical_confidence_temporal_preset_value(
                    extra_preset["confidence_temporal_integration"]
                )
            )
        preset["disp_reg_enabled"] = bool(
            extra_preset.get(
                "disp_reg_enabled", preset.get("disp_reg_enabled", False)
            )
        )
        if not preset["disp_reg_enabled"]:
            preset["disp_reg_lambda"] = 0.0
    merged_gpu_mode = str(preset.get("gpu_execution_mode", "cpu")).lower()
    if merged_gpu_mode != params_gpu_mode:
        logger.warning(
            "batch extra preset compute mode %r differs from executed mode %r; "
            "saving the executed mode",
            merged_gpu_mode,
            params_gpu_mode,
        )
    preset["gpu_execution_mode"] = params_gpu_mode
    # Which strain measure the saved exx/eyy/exy actually are (matches the
    # single-analysis tab's project metadata; a missing key means engineering).
    preset["analysis_strain_measure"] = str(
        (params_dict.get("extra") or {}).get(
            "strain_measure", STRAIN_MEASURE_ENGINEERING))
    return preset


def _source_mode_for_path(path: Path) -> str:
    """Classify the project source as video, folder, or multipage_tif."""
    if path.is_dir():
        return "folder"
    if path.suffix.lower() in (".tif", ".tiff"):
        return "multipage_tif"
    return "video"


def _compute_dicproj_path(save_root: Path, basename: str) -> Path:
    """Return the exact project path for an already-reserved output basename."""
    save_root.mkdir(parents=True, exist_ok=True)
    return save_root / f"{basename}.dicproj"


def _existing_names(root: Optional[Path]) -> set[str]:
    """Return existing child names case-insensitively without creating *root*."""
    if root is None or not root.is_dir():
        return set()
    try:
        return {entry.name.casefold() for entry in root.iterdir()}
    except OSError:
        # Let the actual save report an inaccessible output folder.  Treating
        # an unreadable folder as empty here must not hide a later I/O error.
        return set()


def _allocate_output_basenames(
    jobs: List[BatchJob],
    save_root: Path,
    csv_root: Optional[Path],
    *,
    export_strain: bool,
    export_displacement: bool,
    csv_components: Sequence[str] = (),
) -> List[str]:
    """Choose distinct output basenames for this batch before starting workers.

    Each job shares its basename across the project and optional CSV files.
    Checks are case-insensitive and cover other jobs plus existing output names.
    A unique input stem is kept when available. This does not lock the destination
    against files created concurrently outside this batch.
    """
    if not jobs:
        return []

    stem_counts: Dict[str, int] = {}
    for job in jobs:
        key = (job.path.stem or "analysis").casefold()
        stem_counts[key] = stem_counts.get(key, 0) + 1

    preferred: List[str] = []
    for job in jobs:
        stem = job.path.stem or "analysis"
        if stem_counts[stem.casefold()] == 1:
            preferred.append(stem)
        else:
            kind = job.path.suffix.lstrip(".").casefold() or "folder"
            preferred.append(f"{stem}_{kind}")

    existing_project = _existing_names(save_root)
    existing_csv = _existing_names(csv_root)
    assigned: List[Optional[str]] = [None] * len(jobs)
    reserved: set[str] = set()

    def is_available(candidate: str) -> bool:
        folded = candidate.casefold()
        if folded in reserved:
            return False
        if f"{candidate}.dicproj".casefold() in existing_project:
            return False
        if csv_root is not None:
            names = _batch_csv_names(
                candidate, export_strain=export_strain,
                export_displacement=export_displacement,
                csv_components=csv_components)
            if any(name.casefold() in existing_csv for name in names):
                return False
        return True

    # Allocate unique input stems before derived duplicate labels. For example,
    # sample_avi.avi keeps priority over a label derived from sample.avi.
    # Other names are allocated in stable path order.
    order = sorted(
        range(len(jobs)),
        key=lambda i: (
            0 if stem_counts[(jobs[i].path.stem or "analysis").casefold()] == 1
            else 1,
            str(jobs[i].path).casefold(),
            i,
        ),
    )
    for idx in order:
        base = preferred[idx]
        candidate = base
        suffix = 2
        while not is_available(candidate):
            candidate = f"{base}_{suffix}"
            suffix += 1
        assigned[idx] = candidate
        reserved.add(candidate.casefold())

    if any(name is None for name in assigned):  # defensive invariant
        raise RuntimeError("Failed to reserve an output name for every batch job")
    return [str(name) for name in assigned]


def _bind_rematch_detector(params, preset):
    """Bind image candidate generation to this job's existing correction settings."""
    if not preset:
        return params
    return replace(
        params,
        rematch_outlier_threshold=float(preset.get(
            "correction_threshold", params.rematch_outlier_threshold)),
        rematch_outlier_epsilon=float(preset.get(
            "rematch_outlier_epsilon", params.rematch_outlier_epsilon)),
    )


def _correction_params_from_preset(
    extra_preset: Optional[Dict[str, Any]],
) -> Optional[Any]:
    """Build CorrectionParameters from the preset's correction_* fields.

    Return None when correction is disabled, no preset is supplied, or the
    settings cannot be parsed. Parsing failures are logged.
    """
    if not extra_preset:
        return None
    if not bool(extra_preset.get("correction_enabled", False)):
        return None
    # Deferred import to avoid circular imports.
    from src.core.correction import CorrectionParameters
    try:
        return CorrectionParameters(
            enabled=True,
            outlier_threshold=float(extra_preset.get("correction_threshold", 2.0)),
            epsilon_px=float(extra_preset.get("rematch_outlier_epsilon", 0.1)),
            polyfit_window=int(extra_preset.get("correction_window", 2)),
            polyfit_degree=int(extra_preset.get("correction_degree", 2)),
            mode=str(extra_preset.get("correction_mode", "outliers_only")),
        )
    except (ValueError, TypeError) as exc:
        logger.warning("Preset から CorrectionParameters 構築失敗: %s", exc)
        return None


def _apply_correction_to_results(
    results: List[Any],
    correction_params: Optional[Any],
    step_size: int,
    displacement_smoothing_sigma: float,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    strain_measure: str = "engineering",
) -> List[Any]:
    """Apply correction to each DICResult.

    Return the original list without copying when correction is absent or disabled.
    """
    if correction_params is None or not getattr(correction_params, "enabled", False):
        return results
    from src.core.correction import apply_correction_to_result
    return [
        apply_correction_to_result(
            r, correction_params, step_size, displacement_smoothing_sigma,
            strain_window=strain_window,
            disp_reg_lambda=disp_reg_lambda,
            measure=strain_measure,
        )
        for r in results
    ]


def removed_tfilter_options_notice(preset: Optional[Dict[str, Any]]) -> str:
    """Return the notice for settings that still switch on a removed filter option, or ""."""
    if not isinstance(preset, dict):
        return ""
    if not (bool(preset.get("tf_detrend_on", False)) or bool(preset.get("tf_hp_on", False))):
        return ""
    return tr(
        "この設定の［線形トレンド除去］と［ハイパス］は廃止されたため、無視しました。\n"
        "変位そのもの（累積変形）を消してしまうため、時系列フィルタから外しました。"
    )


def _tfilter_params_from_preset(
    extra_preset: Optional[Dict[str, Any]],
) -> Optional[Any]:
    """Build a ``TemporalFilterParameters`` from the preset's ``tf_*`` keys.

    Returns ``None`` when ``tf_apply_on_output`` is False / extra_preset=None /
    no filter is enabled (= do not apply a filter to the CSV). Uses the same
    key mapping as the single tab's ``_temporal_filter_params()``.
    """
    if not extra_preset or not bool(extra_preset.get("tf_apply_on_output", False)):
        return None
    from src.core.temporal_filter import TemporalFilterParameters
    try:
        tp = TemporalFilterParameters(
            enabled=True,
            hampel_on=bool(extra_preset.get("tf_hampel_on", False)),
            hampel_window=int(extra_preset.get("tf_hampel_window", 7)),
            hampel_n_sigma=float(extra_preset.get("tf_hampel_n_sigma", 3.0)),
            median_on=bool(extra_preset.get("tf_median_on", False)),
            median_window=int(extra_preset.get("tf_median_window", 5)),
            moving_avg_on=bool(extra_preset.get("tf_ma_on", False)),
            moving_avg_window=int(extra_preset.get("tf_ma_window", 10)),
            lowpass_on=bool(extra_preset.get("tf_lp_on", False)),
            lowpass_hz=float(extra_preset.get("tf_lp_hz", 100.0)),
        )
    except (ValueError, TypeError) as exc:
        logger.warning("Preset から TemporalFilterParameters 構築失敗: %s", exc)
        return None
    if not tp.has_active_filter():
        return None
    return tp


def _batch_tfilter_cutoff_warning(
    extra_preset: Optional[Dict[str, Any]],
    *,
    fps: float,
    frame_step: int,
) -> str:
    """Describe CSV filter cutoffs reduced to 99% of the Nyquist frequency.

    The effective sampling rate is fps / frame_step; this helper formats the
    warning without applying the filter.
    """

    tp = _tfilter_params_from_preset(extra_preset)
    if tp is None or float(fps) <= 0.0:
        return ""
    from src.core.temporal_filter import clamped_frequency_cutoffs

    effective_fps = float(fps) / max(1, int(frame_step))
    lines: List[str] = []
    for item in clamped_frequency_cutoffs(tp, effective_fps):
        template = (
            tr(
                "ローパスの遮断周波数{requested:g} Hzは、ナイキスト周波数{nyquist:g} Hz（サンプリング周波数{fps:g} Hzの半分）の99%を超えるため、{used:.4g} Hzで計算しました。"
            )
        )
        lines.append(template.format(
            requested=item["requested_hz"],
            nyquist=item["nyquist_hz"],
            fps=effective_fps,
            used=item["used_hz"],
        ))
    return "\n".join(lines)


def _apply_tfilter_to_results_for_csv(
    results: List[Any],
    extra_preset: Optional[Dict[str, Any]],
    fps: float,
    step_size: int,
    displacement_smoothing_sigma: float,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    frame_step: int = 1,
    strain_measure: str = "engineering",
) -> List[Any]:
    """Apply enabled output filters to displacements and recompute strain.

    CSV results are corrected before this step. The project retains the analysis
    results and saves any correlation-weighted temporal estimate separately.
    """
    tp = _tfilter_params_from_preset(extra_preset)
    if tp is None:
        return results
    effective_fps = float(fps) / max(1, int(frame_step))
    if (tp.lowpass_on and effective_fps <= 0.0):
        raise _BatchInputValidationError(tr(
            "ローパスフィルタのCSV出力には正のFPSが必要です。"
        ))
    from src.core.temporal_filter import apply_temporal_filter
    return apply_temporal_filter(
        results, tp, fps=effective_fps,
        recompute_strain_from_displacement=True,
        step_size=step_size,
        displacement_smoothing_sigma=displacement_smoothing_sigma,
        strain_window=strain_window,
        disp_reg_lambda=disp_reg_lambda,
        measure=strain_measure,
    )


def _confidence_temporal_params_from_preset(
    extra_preset: Optional[Dict[str, Any]],
) -> Optional[Any]:
    """保存された時系列推定設定を読み込み、値の範囲を確認する。"""

    raw_value = (extra_preset or {}).get("confidence_temporal_integration")
    if raw_value is None:
        return None
    canonical = _canonical_confidence_temporal_preset_value(raw_value)
    value = canonical["parameters"]
    if not value["enabled"]:
        return None
    from src.core.temporal_integration import (
        ConfidenceTemporalIntegrationParameters,
    )
    params = ConfidenceTemporalIntegrationParameters(
        enabled=bool(value.get("enabled", False)),
        window_frames=int(value["window_frames"]),
        cutoff_hz=float(value["cutoff_hz"]),
    )
    return params if params.enabled else None


def _preflight_confidence_temporal_batch_jobs(
    jobs: List[BatchJob],
    extra_preset: Optional[Dict[str, Any]],
    ref_config: Optional[ReferenceFrameConfig] = None,
    *,
    settings_from_file: bool = False,
) -> None:
    """Check correlation-weighted temporal-estimation settings before analysis.

    The expected result count comes from the selected frame range without decoding
    images. A custom reference retains all selected frames; otherwise the first
    frame is consumed as the reference. settings_from_file selects the guidance
    for missing values in a batch preset or the single-analysis tab.
    """

    try:
        params = _confidence_temporal_params_from_preset(extra_preset)
    except _TemporalSettingsUnsetError as exc:
        if settings_from_file:
            message = tr(
                "一括解析用の設定ファイルで、相関重み付き時系列推定の時間窓と遮断周波数が未設定です。\n"
                "ファイルに両方を記入するか、［シングル解析と同期］でシングル解析の設定に戻してください。"
            )
        else:
            message = tr(
                "相関重み付き時系列推定の時間窓と遮断周波数が未設定です。\n"
                "［シングル解析］タブで両方を入力するか、"
                "［相関重み付き時系列推定を使用］のチェックを外してください。"
            )
        raise _BatchInputValidationError(message) from exc
    except (TypeError, ValueError) as exc:
        logger.exception("相関重み付き時系列推定のプリセットを解釈できません")
        raise _BatchInputValidationError(
            user_error_message(exc, context=LOAD_SETTINGS)
        ) from exc
    if params is None:
        return

    from src.core.temporal_integration import (
        MAX_DCT_MODE_COUNT,
        temporal_mode_count,
    )

    window_frames = int(params.window_frames)
    cutoff_hz = float(params.cutoff_hz)
    for job in jobs:
        name = job.path.name or str(job.path)
        frame_step = int(job.step)
        if frame_step <= 0:
            raise _BatchInputValidationError(
                tr(
                    "{name}: 相関重み付き時系列推定を使うには、フレームの間引き幅を1以上に"
                    "してください。現在値: {step}"
                ).format(name=name, step=frame_step)
            )

        effective_fps = float(job.fps) / frame_step
        if not math.isfinite(effective_fps) or effective_fps <= 0.0:
            raise _BatchInputValidationError(
                tr(
                    "{name}: 相関重み付き時系列推定を使うには、サンプリング周波数が"
                    "0より大きい必要があります。"
                    "現在値: {fps} Hz"
                ).format(name=name, fps=f"{effective_fps:.6g}")
            )

        nyquist_hz = effective_fps / 2.0
        if cutoff_hz >= nyquist_hz:
            raise _BatchInputValidationError(
                tr(
                    "{name}: 相関重み付き時系列推定で残す変化の速さの上限（遮断周波数）は、"
                    "サンプリング周波数の半分"
                    "より小さくしてください。現在値: {cutoff} Hz、上限: "
                    "{limit} Hz未満"
                ).format(
                    name=name,
                    cutoff=f"{cutoff_hz:.6g}",
                    limit=f"{nyquist_hz:.6g}",
                )
            )

        expected_results = _expected_batch_result_count(
            job,
            ref_config,
        )
        if expected_results < window_frames:
            raise _BatchInputValidationError(
                tr(
                    "{name}: 相関重み付き時系列推定には解析結果が少なくとも{window}枚必要です"
                    "が、この条件では{count}枚の見込みです。フレーム範囲を広げるか、"
                    "時間窓を短くしてください。"
                ).format(
                    name=name,
                    window=window_frames,
                    count=expected_results,
                )
            )

        mode_count = temporal_mode_count(
            window_frames,
            effective_fps,
            cutoff_hz,
        )
        if mode_count == window_frames:
            raise _BatchInputValidationError(
                tr(
                    "{name}: この時系列推定設定は時間方向の全成分を残すため、"
                    "生の結果と同じになり効果がありません。遮断周波数を下げて"
                    "ください。"
                ).format(name=name)
            )
        if mode_count > MAX_DCT_MODE_COUNT:
            raise _BatchInputValidationError(
                tr(
                    "{name}: この時系列推定設定は時間方向の成分を{count}個使い、"
                    "計算上限の{limit}個を超えます。時間窓または遮断周波数を"
                    "小さくしてください。"
                ).format(
                    name=name,
                    count=mode_count,
                    limit=MAX_DCT_MODE_COUNT,
                )
            )


def _build_confidence_temporal_cache(
    results: List[Any],
    extra_preset: Optional[Dict[str, Any]],
    *,
    fps: float,
    frame_step: int,
    step_size: int,
    displacement_smoothing_sigma: float,
    strain_window: int,
    disp_reg_lambda: float,
    strain_measure: str,
) -> Tuple[Optional[List[Any]], Optional[Dict[str, Any]], str]:
    """一括解析結果から相関重み付き時系列推定の保存用データを作る。"""

    params = _confidence_temporal_params_from_preset(extra_preset)
    if params is None:
        return None, None, ""
    effective_fps = float(fps) / max(1, int(frame_step))
    from src.core.temporal_integration import (
        apply_confidence_temporal_integration,
    )
    integrated, diagnostics = apply_confidence_temporal_integration(
        results,
        params,
        effective_fps=effective_fps,
        step_size=float(step_size),
        displacement_smoothing_sigma=float(displacement_smoothing_sigma),
        strain_window=int(strain_window),
        disp_reg_lambda=float(disp_reg_lambda),
        measure=str(strain_measure),
    )
    if diagnostics.integrated_samples <= 0:
        logger.warning(
            "相関重み付き時系列推定を保存しません: %s",
            diagnostics.bypass_reason or "no integrated samples",
        )
        return (
            None,
            None,
            tr(
                "相関重み付き時系列推定は適用されませんでした。有効な相関値と変位を確認してください。"
                "プロジェクトには生の結果だけを保存しました。"
            ),
        )
    metadata = diagnostics.to_metadata(params)
    metadata["params_key"] = list(params.cache_key())
    metadata["worker_context"] = {
        "fps": float(fps),
        "frame_step": int(max(1, int(frame_step))),
        "effective_fps": float(effective_fps),
        "render_step_size": int(step_size),
        "displacement_smoothing_sigma": float(
            displacement_smoothing_sigma
        ),
        "strain_window": int(strain_window),
        "disp_reg_lambda": float(disp_reg_lambda),
        "source_strain_measure": str(strain_measure),
    }
    return list(integrated), metadata, ""


def _aggregate_progressive_diagnostics(
    results: List[Any],
) -> Dict[str, Any]:
    """フレーム別の段階的解析診断を集計して返す。"""

    count_keys = (
        "point_count",
        "progressive_success_count",
        "target_subset_success_count",
        "intermediate_subset_return_count",
        "single_pass_fallback_count",
        "single_pass_fallback_success_count",
        "single_pass_fallback_failure_count",
        "boundary_expansion_count",
        "icgn_refinement_attempt_count",
        "icgn_refinement_success_count",
        "icgn_refinement_retained_count",
    )
    # Only progressive reduction with the incremental initial guess adds
    # these; summed only when a frame has them, so the diagnostics of
    # progressive reduction alone keep their saved keys.
    combined_keys = ("carryover_start_count", "progressive_attempt_count")
    totals = {key: 0 for key in count_keys}
    combined: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    frames = 0
    for result in results:
        diagnostic = getattr(result, "progressive_diagnostics", None)
        if not isinstance(diagnostic, dict) or not diagnostic:
            continue
        frames += 1
        for key in count_keys:
            totals[key] += int(diagnostic.get(key, 0) or 0)
        for key in combined_keys:
            if key in diagnostic:
                combined[key] = combined.get(key, 0) + int(diagnostic[key] or 0)
        raw_reasons = diagnostic.get("fallback_reasons", {})
        if isinstance(raw_reasons, dict):
            for name, value in raw_reasons.items():
                label = str(name)
                reasons[label] = reasons.get(label, 0) + int(value or 0)
    if frames <= 0:
        return {}
    return {
        "schema_version": 1,
        "frames_with_diagnostics": frames,
        **totals,
        **combined,
        "fallback_reasons": dict(sorted(reasons.items())),
    }



def _batch_cpu_budget(
    concurrent_jobs: int = 1, *, subprocess_jobs: bool = False,
    standalone_job: bool = False, limits_cb=None,
):
    """Divide one CPU/memory allowance among concurrently running jobs.

    GUI serial jobs use the standalone allowance and frame-buffer policy.
    Outer job processes keep their interpreter and retained-result reserves.
    """
    from src.core.cpu_point_policy import standalone_cpu_budget

    allowance = standalone_cpu_budget()
    cpu_budget = int(allowance["worker_limit"])
    available = int(allowance["available_bytes"])
    memory_budget = int(allowance["memory_budget_bytes"])
    # Even a memory-demoted frame pool still has a job interpreter/engine.
    # Bound outer jobs against available RAM as well as the CPU allowance.
    memory_job_cap = max(1, memory_budget // (1024 ** 3))
    jobs = min(max(1, int(concurrent_jobs)), cpu_budget, memory_job_cap)
    per_job = max(1, cpu_budget // jobs)
    frame_workers = max(1, per_job - (1 if subprocess_jobs else 0))
    if limits_cb is not None:
        limits_cb({
            "requested_jobs": max(0, int(concurrent_jobs)),
            "cpu_jobs": cpu_budget, "memory_jobs": memory_job_cap,
            "memory_known": available > 0,
        })
    return {
        "schema_version": 1,
        "cpu_budget": cpu_budget,
        "concurrent_jobs": jobs,
        "frame_workers": frame_workers,
        "subset_threads": per_job,
        "memory_budget_bytes": max(
            0, memory_budget // jobs - (0 if standalone_job else 512 * 1024 ** 2)),
        **({"standalone_job": True} if standalone_job else {}),
    }


def _batch_job_reduction_status(requested: int, actual: int, limits) -> str:
    """Explain resource caps, keeping an input-count limit distinct."""
    eligible = int(limits.get("requested_jobs", actual))
    if actual >= eligible:
        return ""
    reasons = []
    if int(limits.get("cpu_jobs", eligible)) == actual:
        reasons.append("CPU")
    if int(limits.get("memory_jobs", eligible)) == actual:
        reasons.append(tr("空きメモリ") if limits.get("memory_known", False)
                       else tr("空きメモリを確認できません"))
    if not reasons:
        return ""
    if requested > eligible:
        template = tr("同時実行数: 設定 {requested}・対象 {eligible} → 実行 {actual}（{reason}）")
    else:
        template = tr("同時実行数: 設定 {requested} → 実行 {actual}（{reason}）")
    return template.format(requested=requested, eligible=eligible, actual=actual,
                           reason=" / ".join(reasons))


def _global_motion_progress_percent(done: int, total: int, *, preparing: bool) -> int:
    """Reserve half of job progress for search preparation, then stop at 99%."""
    fraction = min(1.0, max(0.0, int(done) / max(int(total), 1)))
    return int(50 * fraction) if preparing else 50 + int(49 * fraction)


def _batch_frame_memory_status(plan):
    """Describe memory-driven serial scheduling without marking a job failed."""
    if int(plan.get("planned_workers", 1)) != 1:
        return ""
    reason = plan.get("reduction_reason")
    if reason == "memory":
        return tr("メモリの空きが足りないため、1枚ずつ解析します。")
    if reason == "memory_unknown":
        return tr("メモリの空きを確認できないため、1枚ずつ解析します。")
    return ""


def _configure_cpu_point_execution(engine, params, *, frame_count, budget):
    """Preserve the user's request while applying a job's scheduling limits."""
    from src.core.cpu_point_policy import is_cpu_point_candidate

    configure = getattr(engine, "set_cpu_execution_context", None)
    if is_cpu_point_candidate(params) and callable(configure):
        configure(
            frame_count=int(frame_count),
            worker_limit=int(budget["frame_workers"]),
            memory_budget_bytes=int(budget["memory_budget_bytes"]),
        )


def _cpu_point_execution_record(engine):
    record = getattr(engine, "execution_record", {})
    point_plan = record.get("cpu_point_parallel") if isinstance(record, dict) else None
    return copy.deepcopy(point_plan) if isinstance(point_plan, dict) else None


def _copy_cpu_point_execution(plan, execution_meta):
    point_plan = plan.get("cpu_point_parallel")
    if isinstance(point_plan, dict):
        execution_meta["cpu_point_parallel"] = copy.deepcopy(point_plan)


class _BatchFramePoolFailure(RuntimeError):
    """A process-phase failure, excluding loader/validation/callback errors."""


def _collect_cpu_batch_results(
    ref, roi, params, frames, *, results, progress_cb, retry_status_cb,
    expected, start_at, job_start, job_step, source, is_cancelled, budget,
    plan_cb, engine_factory=None, loader=None, input_mode="legacy_uint8",
    reference_config=None, preparation_progress_cb=None, status_cb=None,
):
    """Own the result prefix and retry a failed frame pool once from input zero."""
    latest_plan = {}
    attempted_plan = None
    active_frames = frames
    active_budget = dict(budget)

    def record_plan(plan):
        latest_plan.clear()
        latest_plan.update(plan)
        if attempted_plan is not None:
            latest_plan.update(
                reduction_reason="pool_failed", fallback_to_sequential=True,
                attempted_frame_plan=copy.deepcopy(attempted_plan))
        plan_cb(dict(latest_plan))

    for attempt in range(2):
        iterator = _iter_cpu_batch_results(
            ref, roi, params, active_frames, expected=expected, start_at=start_at,
            job_start=job_start, job_step=job_step, source=source,
            is_cancelled=is_cancelled, budget=active_budget, plan_cb=record_plan,
            engine_factory=engine_factory, loader=loader, input_mode=input_mode,
            reference_config=reference_config,
            preparation_progress_cb=preparation_progress_cb, status_cb=status_cb,
            _classify_pool_failures=True)
        failed = None
        try:
            for result in iterator:
                results.append(result)
                progress_cb(len(results), False)
            return
        except _BatchFramePoolFailure as exc:
            if attempt or loader is None:
                raise
            failed = exc
            logger.warning("Batch frame pool failed; discard prefix and retry serially: %s",
                           source, exc_info=True)
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
            close = getattr(active_frames, "close", None)
            if callable(close):
                close()
        if failed is None:
            return
        discarded = len(results)
        results.clear()
        progress_cb(0, True)
        if is_cancelled():
            raise InterruptedError(tr("停止されました"))
        attempted_plan = copy.deepcopy(latest_plan)
        attempted_plan["discarded_frames"] = discarded
        attempted_plan["failure_type"] = type(failed.__cause__ or failed).__name__
        if retry_status_cb is not None:
            retry_status_cb(tr("並列での解析に失敗したため、最初から1枚ずつ解析し直します。"))
        active_budget = {**budget, "frame_workers": 1}
        active_frames = iter_analysis_frames(loader, input_mode)
        if start_at == 1:
            next(active_frames, None)


def _iter_cpu_batch_results(
    ref, roi, params, frames, *, expected, start_at, job_start, job_step,
    source, is_cancelled, budget, plan_cb=None, engine_factory=None,
    loader=None, input_mode="legacy_uint8", reference_config=None,
    preparation_progress_cb=None, status_cb=None, _classify_pool_failures=False,
    prepared_global_motion=None,
):
    """Yield ordered CPU results, preserving data checks and serial references.

    A supplied prepared_global_motion is already aligned to ``frames``; its
    first item is the first analysis target, not loader index zero. Reuse these
    records unchanged when retrying a GPU sequence, including acceptance state.
    """
    from src.core.parallel_batch import iter_chunk_results, should_use_parallel

    motion_transforms = prepared_global_motion
    if motion_transforms is None and params.global_motion_comp and loader is not None:
        from src.core.global_motion_sequence import (
            prepare_global_motion, GlobalMotionPreparationCancelled,
        )
        try:
            motion_transforms = prepare_global_motion(
                loader, ref, roi, input_mode, reference_config=reference_config,
                params=params,
                start_index=start_at, is_cancelled=is_cancelled,
                progress_cb=preparation_progress_cb,
                **({"include_status": True} if (
                    params.update_reference or params.adaptive_reference) else {}),
            )[start_at:]
        except GlobalMotionPreparationCancelled:
            return

    input_failure = [None]
    callback_failure = [None]
    actual_plan = {}

    def validated_frames():
        try:
            for index, frame in enumerate(frames, start=start_at):
                if is_cancelled():
                    return
                if index - start_at >= expected:
                    raise _BatchAnalysisError(tr(
                        "解析画像の数が予定より多いため、結果を確定できません。"
                    ))
                _require_batch_frame_dimensions(
                    ref, frame, frame_number=job_start + index * job_step + 1,
                    source=source,
                )
                yield frame
        except Exception as exc:
            input_failure[0] = exc
            raise

    requested = min(int(budget["frame_workers"]), max(1, int(expected)))
    parallel = (requested >= 2
                and should_use_parallel(params, expected))
    if parallel:
        height, width = ref.shape[:2]
        rx, ry, rw, rh = roi or (0, 0, width, height)
        half = params.subset_size // 2
        step = max(1, int(params.step_size))
        rows = len(range(max(half, ry + half), min(height - half, ry + rh - half), step))
        cols = len(range(max(half, rx + half), min(width - half, rx + rw - half), step))
        # GUI serial jobs match standalone analysis, which does not reserve
        # future retained results. Outer job processes keep their old reserve.
        standalone_job = bool(budget.get("standalone_job", False))
        retained_bytes = (0 if standalone_job else
                          max(0, int(expected)) * (rows * cols * 256 + 4096))
        frame_memory_budget = max(0, int(budget["memory_budget_bytes"]) - retained_bytes)

        def record_plan(plan):
            actual_plan.update(plan)
            try:
                if plan_cb is not None:
                    plan_cb({**plan, "retained_results_reserve_bytes": retained_bytes})
                message = _batch_frame_memory_status(plan)
                if message and status_cb is not None:
                    status_cb(message)
            except Exception as exc:
                callback_failure[0] = exc
                raise

        # Match standalone planning for GUI serial jobs. Outer job pools keep
        # smaller chunks for per-job progress; old custom budgets do too.
        chunks = iter_chunk_results(
            ref, roi, params, validated_frames(), n_procs=requested,
            chunk=8 if standalone_job else 2,
            max_inflight=0 if standalone_job else requested + 1,
            is_cancelled=is_cancelled,
            memory_budget_bytes=frame_memory_budget,
            plan_cb=record_plan,
            **({"global_motion_transforms": motion_transforms}
               if motion_transforms is not None else {}),
        )
        try:
            for _start, _frames, results in chunks:
                for result in results:
                    if is_cancelled():
                        return
                    yield result
        except (BrokenProcessPool, OSError, RuntimeError) as exc:
            if not _classify_pool_failures:
                raise
            source_failure = input_failure[0] or callback_failure[0]
            if source_failure is not None:
                if source_failure is exc:
                    raise
                raise source_failure from exc
            if (isinstance(exc, (InterruptedError,
                    _BatchInputValidationError, _BatchAnalysisError))
                    or actual_plan.get("mode") != "process"):
                raise
            # The loader and callbacks retain their original exceptions.
            # Only failure while executing a process plan authorizes retry.
            raise _BatchFramePoolFailure(str(exc)) from exc
        finally:
            chunks.close()
        return

    # Keep automatic selection consistent with single analysis while respecting
    # this job's share of the CPU. An explicit lower count is never increased.
    threads = resolve_subset_workers(
        params, worker_limit=int(budget["subset_threads"]),
    )
    serial_plan = {
        "schema_version": 1, "mode": "sequential",
        "requested_workers": requested, "planned_workers": 1,
        "chunk": 1, "max_inflight": 1, "estimated_bytes": 0,
        "subset_threads": threads,
        "budget_bytes": int(budget["memory_budget_bytes"]),
        "reduction_reason": ("reference_dependency" if
            params.update_reference or params.adaptive_reference
            or params.fixed_reference_carryover
            else "short_sequence_or_cpu_budget"),
    }
    if plan_cb is not None:
        plan_cb(dict(serial_plan))
    from src.core.cpu_point_policy import is_cpu_point_candidate
    point_candidate = is_cpu_point_candidate(params)
    engine = (engine_factory or DICEngine)(replace(
        params, n_workers=params.n_workers if point_candidate else threads, use_gpu=False,
    ))

    def record_point_plan():
        point_plan = _cpu_point_execution_record(engine)
        if point_plan is not None:
            serial_plan["cpu_point_parallel"] = point_plan
            if point_plan.get("actual_mode") == "processes":
                serial_plan["subset_threads"] = 0
            elif point_plan.get("actual_mode") == "threads":
                serial_plan["subset_threads"] = int(point_plan["actual_workers"])
            if plan_cb is not None:
                plan_cb(copy.deepcopy(serial_plan))

    try:
        _configure_cpu_point_execution(engine, params, frame_count=expected, budget=budget)
        set_cancel = getattr(engine, "set_cancellation_check", None)
        if callable(set_cancel):
            set_cancel(is_cancelled)

        engine.set_reference_image(ref, roi=roi)
        for index, frame in enumerate(validated_frames()):
            if is_cancelled():
                return
            result = engine.process_frame(frame, **(
                {"global_motion_transform": motion_transforms[index]}
                if motion_transforms is not None else {}))
            record_point_plan()
            if is_cancelled():
                return
            yield result
    finally:
        try:
            engine.close()
        finally:
            record_point_plan()


def _params_to_picklable_dict(
    params: "DICParameters",
    *,
    n_workers_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Serialize the parameter fields for a process worker.

    The extra mapping is copied shallowly. Per-job static-layer arrays are omitted
    because each job estimates them from its own input; other values must be
    picklable. n_workers_override limits subset threads in each process.
    """
    values = {
        field.name: getattr(params, field.name)
        for field in fields(DICParameters)
    }
    # Decouple the mapping itself from later caller mutation without changing
    # (or deep-copying) values such as NumPy arrays stored inside it.
    extra = dict(values.get("extra") or {})
    for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS:
        extra.pop(key, None)
    values["extra"] = extra
    if n_workers_override is not None:
        values["n_workers"] = int(n_workers_override)
    return values


# ============================================================
# Parallel job worker (used by ProcessPoolExecutor)
# ============================================================

# Must be at module top level (so it can be sent to the subprocess via pickle).

@contextmanager
def _batch_job_native_thread_budget():
    """Limit native parallelism only for the outer process-pool job owner.

    Subset threads use the job's CPU share; each native call uses one thread.
    Spawn has already imported NumPy/SciPy, so environment values alone are
    insufficient. Restore both loaded libraries and environment values when
    this job returns, including failures before its analysis error handler.
    The GUI's serial coordinator does not enter this context.
    """
    from threadpoolctl import threadpool_limits

    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        with threadpool_limits(limits=1):
            yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@_batch_job_native_thread_budget()
def _run_one_job_in_subprocess(
    job_dict: Dict[str, Any],
    params_dict: Dict[str, Any],
    save_root_str: str,
    csv_root_str: Optional[str],
    export_strain: bool,
    export_displacement: bool,
    ref_config_dict: Optional[Dict[str, Any]],
    cv2_threads: int,
    roi: Optional[Tuple[int, int, int, int]] = None,
    extra_preset: Optional[Dict[str, Any]] = None,
    job_idx: int = 0,
    progress_queue: Any = None,
    parent_execution_plan: Optional[Dict[str, Any]] = None,
    cancel_event: Any = None,
    language: Optional[str] = None,
    cpu_budget: Optional[Dict[str, Any]] = None,
    csv_components: Sequence[str] = (),
) -> Dict[str, Any]:
    """Run one job in a process worker and return its outcome.

    Arguments must be picklable. language sets the child's message language.
    csv_components selects the values of one per-subset CSV, as the
    single-analysis export does; the strain/displacement flags write the older files.
    An optional progress_queue receives (job_idx, percent, done, total) updates and
    ("job_status", job_idx, message) status texts. While frames are being retried, an
    update carries a fifth element, the reset flag.
    With global motion compensation, percent includes preparation while done
    counts only DIC results. Otherwise percent is derived from done/total; while frames
    are being retried, the largest percent reached so far is sent instead.
    These updates do not indicate that output saving has finished.

    The result contains status (ok, failed, or cancelled), project_dir (the
    .dicproj path or an empty string), message, n_frames, and expected_frames.
    A successful result also contains warning, which may be empty.
    """
    if language is not None:
        from src.i18n import set_language as _set_language
        _set_language(language)
    import cv2 as _cv2
    # Native BLAS/OpenMP limits are held by the outer job context above.
    try:
        _cv2.setNumThreads(int(max(1, cv2_threads)))
    except Exception:
        pass

    from src.core.io_handler import ImageLoader as _Loader, ProjectFile as _PF
    from src.core.dic_engine import DICEngine as _Engine, DICParameters as _Params
    from src.core.reference_builder import (
        ReferenceFrameConfig as _RefCfg,
    )
    from src.core.io_handler import ResultExporter as _Exp
    from src.core.static_layer import maybe_estimate_static_layer as _maybe_est_static

    job_path = Path(job_dict["path"])
    n_source_frames = int(job_dict["n_source_frames"])
    start_frame = int(job_dict["start_frame"])
    end_frame = int(job_dict["end_frame"])
    step = int(job_dict["step"])
    fps = float(job_dict["fps"])

    # The parent normally supplies a basename. Direct calls choose one
    # against the current output directory contents.
    output_basename = str(job_dict.get("output_basename") or "")
    if not output_basename:
        output_basename = _allocate_output_basenames(
            [BatchJob(
                path=job_path,
                fps=fps,
                start_frame=start_frame,
                end_frame=end_frame,
                step=step,
                n_source_frames=n_source_frames,
            )],
            Path(save_root_str),
            Path(csv_root_str) if csv_root_str else None,
            export_strain=export_strain,
            export_displacement=export_displacement,
            csv_components=csv_components,
        )[0]

    params = _Params(**{k: v for k, v in params_dict.items() if v is not None})
    params = _bind_rematch_detector(params, extra_preset)
    params_dict = _params_to_picklable_dict(params)
    ref_config = _RefCfg.from_dict(ref_config_dict) if ref_config_dict else None
    save_root = Path(save_root_str)
    csv_root = Path(csv_root_str) if csv_root_str else None

    loader = None
    set_region = None
    previous_region = None
    results: List[Any] = []
    exact_expected = 0
    published_paths: List[Path] = []

    def _cancelled() -> bool:
        try:
            return bool(cancel_event is not None and cancel_event.is_set())
        except Exception:
            # Without the manager connection, stop requests cannot be received.
            # Treat the lost connection as cancellation.
            return cancel_event is not None

    def _check_cancelled() -> None:
        if _cancelled():
            raise InterruptedError(tr("停止されました"))

    try:
        _check_cancelled()
        analysis_path, effective_ref_config = _prepare_batch_imaging_sources(
            job_path,
            ref_config,
            extra_preset,
            cancel=_cancelled,
        )
        # Open a sequence folder or a video/multipage-TIFF file.
        if analysis_path.is_dir():
            loader = _Loader.from_folder(
                str(analysis_path), start=start_frame, end=end_frame, step=step,
            )
        else:
            loader = _Loader.from_video(
                str(analysis_path), start=start_frame, end=end_frame, step=step,
            )
        # This invocation owns its parameters and estimates static-layer arrays
        # from its own input; large arrays are not transferred from the parent.
        plan = plan_analysis_input_for_loader(loader, effective_ref_config, params)
        mode = plan.mode
        apply_engine_intensity_mode(params, plan)
        # Apply the ROI in pixel coordinates; None selects the whole image.
        roi_tuple = (
            (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            if roi is not None and len(roi) == 4 and roi[2] > 0 and roi[3] > 0
            else None
        )
        set_region = getattr(loader, "set_analysis_intensity_region", None)
        previous_region = getattr(loader, "analysis_intensity_region", None)
        if callable(set_region):
            set_region(native_intensity_region(params, roi_tuple)
                       if plan_uses_engine_native_mode(plan) else None)
        scan = None
        if plan_uses_engine_native_mode(plan):
            try:
                scan = scan_bright_outliers(loader, roi, mode)
            except Exception:
                logger.exception("Could not scan bright outliers before batch analysis")
        _maybe_est_static(params, loader)
        _check_cancelled()

        ref_frame, frame_iter, start_at = _prepare_batch_reference(
            loader, effective_ref_config, input_mode=mode,
        )

        engine_offset, engine_scale, engine_stage = engine_normalization_record(
            params, ref_frame, roi_tuple,
        )
        exact_expected = max(int(loader.total_frames()) - start_at, 0)
        _check_cancelled()
        if parent_execution_plan is None:
            # Resolve a plan if the caller did not supply one. Parallel batch jobs
            # reuse the parent plan and avoid repeating live CUDA checks.
            from src.core.gpu_execution import (
                plan_gpu_execution as _plan_gpu_execution,
            )
            execution_plan = _plan_gpu_execution(
                params, ref_frame, roi_tuple, exact_expected,
            )
            execution_requested_mode = execution_plan.requested_mode
            execution_backend = execution_plan.backend
            execution_reason = execution_plan.reason
            execution_reason_code = execution_plan.reason_code
            execution_reason_key = execution_plan.reason_key
            execution_reason_detail = dict(execution_plan.reason_detail)
        else:
            if not isinstance(parent_execution_plan, dict):
                raise _BatchAnalysisError(tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度一括解析を開始し、続く場合はログを添えて報告してください。"
                ))
            execution_requested_mode = str(
                parent_execution_plan.get("requested_mode", "")
            ).strip().lower()
            execution_backend = str(
                parent_execution_plan.get("backend", "")
            ).strip().lower()
            execution_reason = str(
                parent_execution_plan.get("reason", "")
            )
            execution_reason_code = str(
                parent_execution_plan.get("reason_code", "")
            )
            execution_reason_key = str(parent_execution_plan.get("reason_key", ""))
            execution_reason_detail = dict(parent_execution_plan.get("reason_detail", {}))
            if execution_requested_mode not in {"cpu", "auto", "required"}:
                raise _BatchAnalysisError(tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度一括解析を開始し、続く場合はログを添えて報告してください。"
                ))
        if execution_backend != "cpu":
            raise _BatchAnalysisError(tr(
                "計算装置の準備を完了できませんでした。\n"
                "もう一度一括解析を開始し、続く場合はログを添えて報告してください。"
            ))
        cpu_frame_plan = {}
        budget = cpu_budget or _batch_cpu_budget()
        # Progress uses the advertised frame count, while saving enforces the
        # loader's exact-count or accepted short-video policy.
        stride = max(1, max(exact_expected, 1) // 100)

        last_preparation_percent = -1
        retrying_frames = False
        peak_percent = 0

        def _emit_status(message):
            if progress_queue is not None:
                try:
                    progress_queue.put_nowait(("job_status", int(job_idx), message))
                except Exception:
                    pass

        def _emit_progress(done: int, *, display_pct=None, reset=False) -> None:
            nonlocal retrying_frames, peak_percent
            retrying_frames = retrying_frames or reset
            if progress_queue is None:
                return
            pct = (int(display_pct) if display_pct is not None else
                   _global_motion_progress_percent(done, exact_expected, preparing=False)
                   if params.global_motion_comp else
                   min(99, int(done / max(exact_expected, 1) * 100)))
            peak_percent = max(peak_percent, pct)
            if retrying_frames:
                pct = peak_percent
            payload = (int(job_idx), pct, int(done), int(exact_expected))
            if retrying_frames:
                payload += (bool(reset),)
            try:
                progress_queue.put_nowait(payload)
            except Exception:
                pass

        def _preparation_progress(done: int, total: int) -> None:
            nonlocal last_preparation_percent
            pct = _global_motion_progress_percent(done, total, preparing=True)
            # Dense tracking can read many more images than DIC selects.
            if pct > last_preparation_percent:
                last_preparation_percent = pct
                _emit_progress(0, display_pct=pct)

        _collect_cpu_batch_results(
            ref_frame, roi_tuple, params, frame_iter,
            results=results, retry_status_cb=_emit_status,
            progress_cb=lambda done, reset: _emit_progress(done, reset=reset)
                if reset or done % stride == 0 else None,
            expected=exact_expected, start_at=start_at,
            job_start=start_frame, job_step=step, source=job_path,
            is_cancelled=_cancelled, budget=budget,
            plan_cb=cpu_frame_plan.update, engine_factory=_Engine,
            loader=loader, input_mode=mode, reference_config=effective_ref_config,
            preparation_progress_cb=(
                _preparation_progress if params.global_motion_comp else None),
        )
        _check_cancelled()
        frame_count_warning = _completed_frame_count_warning(
            loader, len(results), exact_expected
        )
        if frame_count_warning is None:
            results.clear()
            raise _BatchAnalysisError(tr(
                "解析画像の数が予定と一致しないため、結果を確定できません。"
            ))

        # Ghost cell repair (same post-processing stage as the single-analysis
        # path; a complete no-op when OFF)
        from src.core.static_layer import apply_ghost_cell_repair as _repair_ghost
        _repair_ghost(results, params)
        _check_cancelled()

        # Save a .dicproj project with the ROI, scale, and post-processing
        # settings needed to restore the analysis.
        preset = _build_dicproj_preset(
            params_dict=params_dict,
            job_dict={
                "fps": float(fps),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "step": int(step),
            },
            ref_config_dict=ref_config_dict,
            roi=roi_tuple,
            extra_preset=extra_preset,
        )
        progressive_summary = _aggregate_progressive_diagnostics(results)
        if progressive_summary:
            preset["progressive_subset_diagnostics"] = progressive_summary
        record_input_intensity_conversion(
            preset, loader, plan=plan,
            engine_offset=engine_offset, engine_scale=engine_scale, engine_stage=engine_stage,
            bright_outlier_scan=scan,
        )
        preset = static_layer_execution_preset(preset, params)
        execution_meta = {
            "schema_version": 1,
            "requested_mode": execution_requested_mode,
            "planned_backend": "cpu",
            "actual_backend": "cpu",
            "plan_reason": execution_reason,
            "plan_reason_key": execution_reason_key,
            "plan_reason_detail": execution_reason_detail,
            "fallback_reason_key": "",
            "fallback_reason_detail": {},
            "capability_key": _gpu_execution_startup_guard.gpu_capability_key(params),
            "reason_code": execution_reason_code,
            "frame_count": exact_expected,
            "processed_frames": len(results),
            "gpu_attempted": False,
            "cpu_fallback": False,
            "discarded_gpu_frames": 0,
            "partial_results_published": False,
            "completed": True,
            "provider_record": {},
            "frame_count_is_estimate": not bool(
                getattr(loader, "frame_count_is_exact", True)
            ),
            "frame_count_shortfall": max(
                0, int(exact_expected) - len(results)
            ),
        }
        if frame_count_warning:
            execution_meta["partial_results_published"] = True
            execution_meta["frame_count_warning"] = frame_count_warning
        execution_meta["cpu_frame_parallel"] = {**cpu_frame_plan, "batch_budget": dict(budget)}
        _copy_cpu_point_execution(cpu_frame_plan, execution_meta)
        preset["gpu_execution_meta"] = execution_meta
        _step = int(params_dict.get("step_size", 10))
        _sigma = float(
            params_dict.get("displacement_smoothing_sigma", 0.0)
        )
        _sw = int(params_dict.get("strain_window", 1))
        _reg = (
            float(params_dict.get("disp_reg_lambda", 0.0))
            if bool((extra_preset or {}).get("disp_reg_enabled", False))
            else 0.0
        )
        temporal_results, temporal_meta, temporal_warning = (
            _build_confidence_temporal_cache(
                results,
                extra_preset,
                fps=fps,
                frame_step=step,
                step_size=_step,
                displacement_smoothing_sigma=_sigma,
                strain_window=_sw,
                disp_reg_lambda=_reg,
                strain_measure=params_strain_measure(params),
            )
        )
        out_path = _compute_dicproj_path(save_root, output_basename)
        _check_cancelled()
        project_file = _PF.save(
            str(out_path),
            preset=preset,
            results=results,
            temporal_integration_results=temporal_results,
            temporal_integration_meta=temporal_meta,
            source_path=str(job_path),
            source_mode=_source_mode_for_path(job_path),
        )
        published_paths.append(Path(project_file))
        _check_cancelled()

        csv_warning = ""
        tfilter_cutoff_warning = ""
        if csv_root is not None and results and (
                export_strain or export_displacement or csv_components):
            try:
                csv_root.mkdir(parents=True, exist_ok=True)
                exp = _Exp(str(csv_root))
                # Prepare separate CSV results with the requested strain measure and
                # correction. Preserve the analysis results already saved in .dicproj.
                corr_params = _correction_params_from_preset(extra_preset)
                _source_measure = params_strain_measure(params)
                _output_measure = _requested_output_strain_measure(
                    params, extra_preset)
                results_for_csv = _convert_results_to_strain_measure(
                    results,
                    source_measure=_source_measure,
                    target_measure=_output_measure,
                    step_size=_step,
                    displacement_smoothing_sigma=_sigma,
                    strain_window=_sw,
                    disp_reg_lambda=_reg,
                )
                results_for_csv = _apply_correction_to_results(
                    results_for_csv, corr_params, step_size=_step,
                    displacement_smoothing_sigma=_sigma, strain_window=_sw,
                    disp_reg_lambda=_reg,
                    strain_measure=_output_measure,
                )
                # Apply the post-analysis filter to the output (after correction).
                results_for_csv = _apply_tfilter_to_results_for_csv(
                    results_for_csv, extra_preset, fps=fps,
                    step_size=_step, displacement_smoothing_sigma=_sigma,
                    strain_window=_sw, disp_reg_lambda=_reg,
                    frame_step=step,
                    strain_measure=_output_measure,
                )
                tfilter_cutoff_warning = _batch_tfilter_cutoff_warning(
                    extra_preset, fps=float(fps), frame_step=int(step),
                )
                kw = dict(
                    results=results_for_csv,
                    movie_base_frame=start_frame + 1,
                    movie_frame_step=step,
                    movie_total_frame=n_source_frames,
                    # Source frame = movie_base_frame + (i + first_rel_idx) * step.
                    # start_at is 0 for a custom reference and 1 for a first-frame reference.
                    first_rel_idx=start_at,
                )
                if export_strain:
                    csv_path = exp.to_subset_strain_csv(
                        filename=f"{output_basename}_strain.csv",
                        type_label=_subset_csv_type_label(
                            params, _output_measure), **kw)
                    published_paths.append(Path(csv_path))
                    _check_cancelled()
                if export_displacement:
                    csv_path = exp.to_subset_displacement_csv(
                        filename=f"{output_basename}_displacement.csv", **kw
                    )
                    published_paths.append(Path(csv_path))
                    _check_cancelled()
                if csv_components:
                    csv_path = exp.to_subset_components_csv(
                        components=csv_components,
                        filename=output_basename + _subset_csv_suffix(csv_components),
                        type_label=_components_csv_type_label(
                            csv_components, params, _output_measure),
                        export_state=_batch_csv_export_state(extra_preset),
                        strain_measure=_output_measure, **kw)
                    published_paths.append(Path(csv_path))
                    _check_cancelled()
            except InterruptedError:
                raise
            except Exception as csv_exc:
                # The project is already complete, so retain it
                # while making the optional CSV failure visible to the parent.
                logging.getLogger(__name__).exception(
                    "サブセット別 CSV 出力失敗: %s", csv_exc
                )
                csv_warning = _batch_csv_export_warning()

        _check_cancelled()
        input_record = preset.get("input_intensity_conversion")
        nonfinite_warning = (
            nonfinite_total_warning(input_record["nonfinite_replaced_pixels"])
            if isinstance(input_record, dict)
            and "nonfinite_replaced_pixels" in input_record else ""
        )
        visible_warnings = [
            str(value)
            for value in (
                analysis_input_notice(plan),
                _batch_imaging_integer_notice(analysis_path, extra_preset),
                nonfinite_warning,
                bright_outlier_notice(scan) if scan is not None else "",
                frame_count_warning,
                temporal_warning,
                # A failed CSV export makes the cutoff note irrelevant.
                csv_warning or tfilter_cutoff_warning,
            )
            if value
        ]
        return {
            "status": "ok",
            # The project_dir compatibility key holds a .dicproj file path.
            "project_dir": str(project_file),
            "message": "",
            "warning": "\n".join(visible_warnings),
            "n_frames": len(results),
            "expected_frames": int(exact_expected),
        }

    except InterruptedError:
        # Attempt to remove only output files created by this job.
        # Cleanup failures are logged below.
        for published_path in reversed(published_paths):
            try:
                published_path.unlink(missing_ok=True)
            except Exception:
                logging.getLogger(__name__).warning(
                    "停止後の一括解析出力を削除できません: %s",
                    published_path,
                    exc_info=True,
                )
        return {
            "status": "cancelled",
            "project_dir": "",
            "message": tr("停止されました"),
            "n_frames": len(results),
            "expected_frames": int(exact_expected),
        }
    except (_BatchInputValidationError, _BatchAnalysisError) as exc:
        logging.getLogger(__name__).exception(
            "並列ジョブの入力または整合性確認に失敗: %s", job_path
        )
        return {
            "status": "failed",
            "project_dir": "",
            "message": str(exc),
            "n_frames": len(results),
            "expected_frames": int(exact_expected),
        }
    except Exception as exc:
        logging.getLogger(__name__).exception("並列ジョブ失敗: %s", job_path)
        return {
            "status": "failed",
            "project_dir": "",
            "message": user_error_message(exc, context=ANALYSIS),
            "n_frames": len(results),
            "expected_frames": int(exact_expected),
        }
    finally:
        try:
            if callable(set_region):
                set_region(previous_region)
        finally:
            close_loader = getattr(loader, "close", None)
            if callable(close_loader):
                close_loader()


# ============================================================
# Batch analysis thread
# ============================================================

class BatchAnalysisThread(QThread):
    """Run batch jobs and save each completed analysis as a .dicproj project.
    Export per-subset strain/displacement CSV when enabled and csv_root is supplied.

    Signals
    -------
    job_started(int)              : serial start or parallel submission; job index
    job_progress(int, int)        : (job_index, percent)
    job_finished(int, str)        : (job_index, project_file_path)
    job_warning(int, str)         : (job_index, warning_message)
    job_status(int, str)          : (job_index, normal_scheduling_message)
    job_device(int, str, str, str): (job_index, backend, reason_key, reason_text)
    job_error(int, str)           : (job_index, error_message)
    execution_plan_ready(int, bool, str) : (worker_count, gpu_serial, reason)
    all_finished(int, int)        : (n_success, n_total)
    """

    job_started  = Signal(int)
    job_progress = Signal(int, int)
    job_finished = Signal(int, str)
    job_warning  = Signal(int, str)
    job_status   = Signal(int, str)
    job_device   = Signal(int, str, str, str)
    job_error    = Signal(int, str)
    execution_plan_ready = Signal(int, bool, str)
    all_finished = Signal(int, int)

    def __init__(
        self,
        jobs: List[BatchJob],
        params: DICParameters,
        save_root: Path,
        csv_root: Optional[Path] = None,
        export_strain: bool = True,
        export_displacement: bool = False,
        ref_config: Optional[ReferenceFrameConfig] = None,
        max_workers: int = 1,
        roi: Optional[Tuple[int, int, int, int]] = None,
        extra_preset: Optional[Dict[str, Any]] = None,
        csv_components: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self._jobs = jobs
        self._params = params
        self._save_root = save_root
        # Skip CSV output when csv_root is None or no CSV is requested. The
        # panel selects values (csv_components); the two flags write older files.
        self._csv_root = csv_root
        self._export_strain = export_strain
        self._export_displacement = export_displacement
        self._csv_components = tuple(csv_components)
        # Custom-reference settings. If absent or disabled, the first selected
        # image is consumed as the reference.
        self._ref_config = ref_config
        # Number of parallel jobs (1 = sequential, >=2 = ProcessPoolExecutor)
        self._requested_max_workers = max(1, int(max_workers))
        self._max_workers = self._requested_max_workers
        from src.core.gpu_execution import (
            get_mode as _gpu_execution_mode,
        )
        self._gpu_execution_mode = _gpu_execution_mode(self._params)
        # CUDA preflight can take several seconds. Run it on this QThread
        # rather than during construction on the GUI thread.
        self._gpu_candidate_serial = False
        self._execution_preview_plan = None
        self._stop = False
        # Written in the worker thread immediately before ``all_finished`` is
        # emitted.  The panel may observe QThread.finished before the queued
        # custom signal is dispatched, so keeping the terminal payload on the
        # owner makes finalization independent of queued-signal ordering.
        self._terminal_summary: Optional[Tuple[int, int]] = None
        self._expected_frames_by_job = {
            index: _expected_batch_result_count(job, self._ref_config)
            for index, job in enumerate(self._jobs)
        }
        self._processed_frames_by_job = {
            index: 0 for index in range(len(self._jobs))
        }
        self._display_percent_by_job: Dict[int, int] = {}
        self._terminal_cancelled = False
        self._terminal_processed_frames = 0
        self._terminal_expected_frames = sum(
            self._expected_frames_by_job.values()
        )
        # For cancellation in parallel mode (list of Futures)
        self._pending_futures: List[Future] = []
        self._parallel_cancel_event = None
        # ROI (x, y, width, height) in pixels; None selects the whole image.
        if roi is not None and (
            len(roi) != 4 or int(roi[2]) <= 0 or int(roi[3]) <= 0
        ):
            roi = None
        self._roi: Optional[Tuple[int, int, int, int]] = (
            (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            if roi is not None else None
        )
        # Carry supplemental settings into the project preset. None retains defaults.
        self._extra_preset: Optional[Dict[str, Any]] = (
            dict(extra_preset) if extra_preset else None
        )
        # Reserve every final output name once, in the parent thread object,
        # before serial execution or ProcessPool submission begins.  All output
        # formats for a job share the same basename.
        self._output_basenames = _allocate_output_basenames(
            self._jobs,
            self._save_root,
            self._csv_root,
            export_strain=self._export_strain,
            export_displacement=self._export_displacement,
            csv_components=self._csv_components,
        )

    def _report_job_progress(
        self,
        job_idx: int,
        done: int,
        total: int,
        *,
        reset_current_attempt: bool = False,
        display_pct: Optional[int] = None,
    ) -> None:
        """Record real DIC frame counts separately from optional phase progress."""

        index = int(job_idx)
        expected = max(0, int(total))
        processed = min(max(0, int(done)), expected) if expected else 0
        self._expected_frames_by_job[index] = expected
        if reset_current_attempt:
            # Automatic fallback starts a new CPU attempt at
            # frame zero.  Progress from the discarded GPU attempt must not be
            # reported as completed work if the CPU retry is later stopped.
            self._processed_frames_by_job[index] = processed
        else:
            self._processed_frames_by_job[index] = max(
                self._processed_frames_by_job.get(index, 0), processed
            )
        percent = 100 if expected == 0 else min(
            100, int(processed / expected * 100)
        )
        if display_pct is not None:
            percent = max(self._display_percent_by_job.get(index, 0),
                          min(100, max(0, int(display_pct))))
        if self._params.global_motion_comp:
            self._display_percent_by_job[index] = percent
        self.job_progress.emit(index, percent)

    def _schedule_reference_for_job(self, job: BatchJob) -> np.ndarray:
        """Read the first selected image for the batch device preview on this QThread.

        This preview uses input image dimensions before preprocessing. Per-job GPU
        eligibility is checked using the actual reference image.
        """

        if self._stop:
            raise _gpu_execution_startup_guard.GPUExecutionCancelledError(
                tr("解析を中止しました。")
            )
        source = Path(job.path)
        loader = (
            ImageLoader.from_folder(
                str(source),
                start=job.start_frame,
                end=job.end_frame,
                step=job.step,
            )
            if source.is_dir()
            else ImageLoader.from_video(
                str(source),
                start=job.start_frame,
                end=job.end_frame,
                step=job.step,
            )
        )
        try:
            reference = loader.get_frame(0)
        finally:
            loader.close()
        if self._stop:
            raise _gpu_execution_startup_guard.GPUExecutionCancelledError(
                tr("解析を中止しました。")
            )
        if reference is None:
            raise _BatchAnalysisError(tr("フレームを1枚も読み込めませんでした"))
        return reference

    def _resolve_execution_schedule(self):
        from src.core.gpu_execution import plan_gpu_execution

        uses_custom_reference = bool(
            self._ref_config is not None and self._ref_config.enabled
        )
        preview_plan = None

        if (
            self._gpu_execution_mode in ("auto", "required")
            and self._jobs
        ):
            # Use each input image size and selected frame count when deciding
            # whether automatic mode can schedule CPU jobs in parallel.
            first_cpu_plan = None
            for index, job in enumerate(self._jobs):
                try:
                    reference = self._schedule_reference_for_job(job)
                    if uses_custom_reference:
                        reference = np.asarray(reference, dtype=np.float32)
                except _gpu_execution_startup_guard.GPUExecutionCancelledError:
                    raise
                except Exception:
                    # An unreadable first frame is this job's own input
                    # problem.  Skip only its scheduling probe and let the
                    # job report the failure when it runs, so one broken
                    # file cannot abort the whole batch before any job
                    # starts.
                    logger.warning(
                        "計算装置の開始前確認で先頭フレームを読めません: %s",
                        job.path,
                        exc_info=True,
                    )
                    continue
                candidate = plan_gpu_execution(
                    self._params,
                    reference,
                    self._roi,
                    max(0, int(self._expected_frames_by_job.get(index, 0))),
                    is_cancelled=lambda: self._stop,
                )
                if candidate.backend == "gpu":
                    preview_plan = candidate
                    break
                if first_cpu_plan is None:
                    first_cpu_plan = candidate
            if preview_plan is None:
                preview_plan = first_cpu_plan

        if preview_plan is None:
            # This device-availability preview covers an empty job list and unreadable first frames.
            preview_dtype = np.uint8
            preview_params = copy.deepcopy(self._params)
            if self._gpu_execution_mode == "auto" and not self._jobs:
                preview_extra = copy.deepcopy(preview_params.extra)
                preview_settings = dict(
                    preview_extra.get("gpu_execution", {})
                )
                preview_settings["auto_min_point_frames"] = 0
                preview_extra["gpu_execution"] = preview_settings
                preview_params.extra = preview_extra
            preview_plan = plan_gpu_execution(
                preview_params,
                np.zeros((1, 1), dtype=preview_dtype),
                None,
                1,
                is_cancelled=lambda: self._stop,
            )
        self._gpu_candidate_serial = preview_plan.backend == "gpu"
        self._max_workers = (
            1 if self._gpu_candidate_serial else self._requested_max_workers
        )
        self._execution_preview_plan = preview_plan
        return preview_plan

    def run(self) -> None:  # noqa: C901
        try:
            _preflight_confidence_temporal_batch_jobs(
                self._jobs,
                self._extra_preset,
                self._ref_config,
            )
        except _BatchInputValidationError as exc:
            message = str(exc)
            logger.warning("相関重み付き時系列推定の開始前確認で一括解析を中止: %s", message)
            for idx in range(len(self._jobs)):
                self.job_error.emit(idx, message)
            self._emit_all_finished(0, len(self._jobs))
            return
        except Exception as exc:
            logger.exception("相関重み付き時系列推定の開始前確認で一括解析を中止")
            message = user_error_message(exc, context=ANALYSIS)
            for idx in range(len(self._jobs)):
                self.job_error.emit(idx, message)
            self._emit_all_finished(0, len(self._jobs))
            return
        try:
            preview_plan = self._resolve_execution_schedule()
        except _gpu_execution_startup_guard.GPUExecutionCancelledError:
            self._emit_all_finished(0, len(self._jobs))
            return
        except _BatchAnalysisError as exc:
            logger.exception("計算装置の開始前確認で一括解析を中止")
            message = str(exc)
            for idx in range(len(self._jobs)):
                self.job_error.emit(idx, message)
            self._emit_all_finished(0, len(self._jobs))
            return
        except Exception as exc:
            logger.exception("計算装置の開始前確認で一括解析を中止")
            # Preserve the translated guidance carried by GPU execution errors.
            message = (
                str(exc)
                if isinstance(
                    exc, _gpu_execution_startup_guard.GPUExecutionError
                )
                else user_error_message(exc, context=ANALYSIS)
            )
            for idx in range(len(self._jobs)):
                self.job_error.emit(idx, message)
            self._emit_all_finished(0, len(self._jobs))
            return
        if self._stop:
            self._emit_all_finished(0, len(self._jobs))
            return
        self.execution_plan_ready.emit(
            int(self._max_workers),
            bool(self._gpu_candidate_serial),
            str(preview_plan.reason),
        )
        if self._max_workers >= 2 and len(self._jobs) >= 2:
            self._run_parallel()
        else:
            self._run_serial()

    def _run_serial(
        self,
        *,
        job_indices: Optional[Iterable[int]] = None,
        initial_success: int = 0,
        initial_cpu_plan: Any = None,
        force_sequential_cpu: bool = False,
        force_sequential_job_indices: Optional[Iterable[int]] = None,
    ) -> None:
        selected_indices = (
            list(range(len(self._jobs)))
            if job_indices is None
            else [int(index) for index in job_indices]
        )
        n_success = int(initial_success)
        forced_cpu_plan = initial_cpu_plan
        # Only jobs whose process attempt failed need the one-frame retry.
        # Unsubmitted inputs retain the ordinary standalone frame budget.
        forced_job_indices = {int(index) for index in (force_sequential_job_indices or ())}

        for selected_position, idx in enumerate(selected_indices):
            job = self._jobs[idx]
            if self._stop:
                break

            force_sequential_for_job = bool(force_sequential_cpu or idx in forced_job_indices)
            self.job_started.emit(idx)
            if force_sequential_for_job:
                self.job_status.emit(idx, tr("並列での解析に失敗したため、最初から1枚ずつ解析し直します。"))
            replan_pending = False
            published_paths: List[Path] = []
            results: List[Any] = []
            execution_plan = None

            loader = None
            set_region = None
            previous_region = None
            try:
                analysis_path, effective_ref_config = (
                    _prepare_batch_imaging_sources(
                        job.path,
                        self._ref_config,
                        self._extra_preset,
                        cancel=lambda: self._stop,
                    )
                )
                # Open a sequence folder when analysis_path is a directory.
                loader = (
                    ImageLoader.from_folder(
                        str(analysis_path),
                        start=job.start_frame, end=job.end_frame, step=job.step,
                    )
                    if analysis_path.is_dir() else
                    ImageLoader.from_video(
                        str(analysis_path),
                        start=job.start_frame, end=job.end_frame, step=job.step,
                    )
                )
                results = []
                # Copy shared parameters before estimating this job's static layer
                # and motion mask, so arrays from another job cannot be reused.
                job_params = copy.deepcopy(self._params)
                job_params = _bind_rematch_detector(job_params, self._extra_preset)
                plan = plan_analysis_input_for_loader(
                    loader, effective_ref_config, job_params,
                )
                mode = plan.mode
                apply_engine_intensity_mode(job_params, plan)
                set_region = getattr(loader, "set_analysis_intensity_region", None)
                previous_region = getattr(loader, "analysis_intensity_region", None)
                if callable(set_region):
                    set_region(native_intensity_region(job_params, self._roi)
                               if plan_uses_engine_native_mode(plan) else None)
                scan = None
                if plan_uses_engine_native_mode(plan):
                    try:
                        scan = scan_bright_outliers(loader, self._roi, mode)
                    except Exception:
                        logger.exception("Could not scan bright outliers before batch analysis")
                maybe_estimate_static_layer(job_params, loader)

                # Reference generation is shared with the child-process path,
                # including independent range/separate-source configurations.
                ref_frame, frame_iter, start_at = _prepare_batch_reference(
                    loader, effective_ref_config, input_mode=mode,
                )
                engine_offset, engine_scale, engine_stage = engine_normalization_record(
                    job_params, ref_frame, self._roi,
                )

                # Advertised number of target frames.  A custom reference
                # analyzes loader frame 0 too; the ordinary first-frame
                # reference does not.  Image-backed counts are exact, while a
                # video container count may exceed the naturally decoded end.
                expected = max(int(loader.total_frames()) - start_at, 0)
                count_is_exact = bool(
                    getattr(loader, "frame_count_is_exact", True)
                )
                self._expected_frames_by_job[idx] = expected

                from src.core.gpu_execution import (
                    GPUExecutionCancelledError,
                    GPUSequenceDataError,
                    execute_frame_sequence,
                    plan_gpu_execution,
                )
                reusable_gpu_plan = (
                    self._execution_preview_plan
                    if self._execution_preview_plan is not None
                    and self._execution_preview_plan.backend == "gpu"
                    else None
                )
                execution_plan = forced_cpu_plan or plan_gpu_execution(
                    job_params,
                    ref_frame,
                    self._roi,
                    expected,
                    prevalidated_gpu_plan=reusable_gpu_plan,
                    is_cancelled=lambda: self._stop,
                )
                execution_meta: Dict[str, Any]

                if execution_plan.backend == "gpu":
                    motion_transforms = None
                    if job_params.global_motion_comp:
                        from src.core.global_motion_sequence import (
                            prepare_global_motion, GlobalMotionPreparationCancelled,
                        )
                        last_preparation_percent = -1

                        def _preparation_progress(done: int, total: int) -> None:
                            nonlocal last_preparation_percent
                            pct = _global_motion_progress_percent(done, total, preparing=True)
                            if pct > last_preparation_percent:
                                last_preparation_percent = pct
                                self._report_job_progress(idx, 0, expected, display_pct=pct)

                        self.job_status.emit(idx, tr("探索位置を準備中…"))
                        try:
                            motion_transforms = prepare_global_motion(
                                loader, ref_frame, self._roi, mode,
                                reference_config=effective_ref_config,
                                params=job_params, start_index=start_at,
                                is_cancelled=lambda: self._stop,
                                progress_cb=_preparation_progress,
                                **({"include_status": True} if (
                                    job_params.update_reference
                                    or job_params.adaptive_reference) else {}),
                            )[start_at:]
                        except GlobalMotionPreparationCancelled as exc:
                            raise GPUExecutionCancelledError(tr("解析を中止しました。")) from exc
                        if self._stop:
                            raise GPUExecutionCancelledError(tr("解析を中止しました。"))
                        self._report_job_progress(idx, 0, expected, display_pct=50)

                    def _gpu_progress(done: int, total: int) -> None:
                        self._report_job_progress(
                            idx,
                            done,
                            total,
                            reset_current_attempt=(int(done) == 0),
                            **({"display_pct": _global_motion_progress_percent(
                                done, total, preparing=False)}
                               if job_params.global_motion_comp else {}),
                        )

                    def _frames_from_start():
                        retry_iter = iter_analysis_frames(loader, mode)
                        if start_at == 1:
                            next(retry_iter, None)
                        for i, frame in enumerate(
                            retry_iter, start=start_at
                        ):
                            # GPU execution may retry this factory from frame
                            # zero on CPU.  Validate on every attempt so the
                            # accepted inputs cannot depend on which
                            # device happened to run the sequence.
                            try:
                                _require_batch_frame_dimensions(
                                    ref_frame,
                                    frame,
                                    frame_number=(
                                        job.start_frame + i * job.step + 1
                                    ),
                                    source=job.path,
                                )
                            except _BatchInputValidationError as data_exc:
                                # A mid-sequence dimension change is a data
                                # error of this job's input, not a device
                                # failure, so it must fail this job directly
                                # instead of starting a CPU rerun that reads
                                # the same input again.
                                raise GPUSequenceDataError(
                                    str(data_exc)
                                ) from data_exc
                            yield frame

                    cpu_retry_plan = {}
                    cpu_retry_engines = []
                    cpu_retry_budget = _batch_cpu_budget(standalone_job=True)

                    def _cpu_retry_from_start():
                        retry_results = _iter_cpu_batch_results(
                            ref_frame, self._roi, job_params, _frames_from_start(),
                            expected=expected, start_at=start_at,
                            job_start=job.start_frame, job_step=job.step,
                            source=job.path, is_cancelled=lambda: self._stop,
                            budget=cpu_retry_budget, plan_cb=cpu_retry_plan.update,
                            status_cb=lambda message: self.job_status.emit(idx, message),
                            loader=loader, input_mode=mode,
                            reference_config=effective_ref_config,
                            **({"prepared_global_motion": motion_transforms}
                               if motion_transforms is not None else {}),
                        )
                        try:
                            for done, result in enumerate(retry_results, start=1):
                                if self._stop:
                                    raise GPUExecutionCancelledError(tr("解析を中止しました。"))
                                _gpu_progress(done, expected)
                                if self._stop:
                                    raise GPUExecutionCancelledError(tr("解析を中止しました。"))
                                yield result
                            # The helper cooperatively stops by returning. A
                            # delegated retry must distinguish that from normal
                            # exhaustion before the executor accepts a prefix.
                            if self._stop:
                                raise GPUExecutionCancelledError(tr("解析を中止しました。"))
                        except InterruptedError as exc:
                            if self._stop:
                                raise GPUExecutionCancelledError(tr("解析を中止しました。")) from exc
                            raise
                        finally:
                            retry_results.close()

                    def _bounded_retry_engine(cpu_params, **_kwargs):
                        from src.core.cpu_point_policy import is_cpu_point_candidate
                        workers = (cpu_params.n_workers if is_cpu_point_candidate(cpu_params)
                                   else resolve_subset_workers(
                                       cpu_params,
                                       worker_limit=int(cpu_retry_budget["subset_threads"])))
                        retry_engine = DICEngine(replace(cpu_params, n_workers=workers))
                        try:
                            _configure_cpu_point_execution(
                                retry_engine, cpu_params, frame_count=expected, budget=cpu_retry_budget)
                        except Exception:
                            retry_engine.close()
                            raise
                        cpu_retry_engines.append(retry_engine)
                        return retry_engine

                    outcome = execute_frame_sequence(
                        job_params,
                        ref_frame,
                        self._roi,
                        _frames_from_start,
                        expected,
                        is_cancelled=lambda: self._stop,
                        progress_cb=_gpu_progress,
                        phase_cb=lambda message: self.job_warning.emit(
                            idx, message
                        ),
                        prevalidated_plan=execution_plan,
                        allow_short_sequence=not count_is_exact,
                        cpu_retry_runner=(
                            _cpu_retry_from_start
                            if execution_plan.requested_mode == "auto" else None
                        ),
                        engine_factory=_bounded_retry_engine,
                        **({"prepared_global_motion": motion_transforms}
                           if motion_transforms is not None else {}),
                    )
                    results = list(outcome.results)
                    execution_meta = copy.deepcopy(outcome.execution_meta)
                    if cpu_retry_plan and execution_meta.get("actual_backend") == "cpu":
                        if execution_meta.get("cpu_parallel_retry_failure_type"):
                            cpu_retry_plan = {
                                "schema_version": 1, "mode": "sequential", "planned_workers": 1,
                                "chunk": 1, "max_inflight": 1, "fallback_to_sequential": True,
                                "reduction_reason": "pool_failed",
                                "attempted_frame_plan": copy.deepcopy(cpu_retry_plan),
                            }
                        execution_meta["cpu_frame_parallel"] = {
                            **cpu_retry_plan, "batch_budget": dict(cpu_retry_budget),
                        }
                        _copy_cpu_point_execution(cpu_retry_plan, execution_meta)
                    if cpu_retry_engines and execution_meta.get("actual_backend") == "cpu":
                        point_plan = _cpu_point_execution_record(cpu_retry_engines[-1])
                        if point_plan is not None:
                            execution_meta["cpu_point_parallel"] = point_plan
                    frame_count_warning = _completed_frame_count_warning(
                        loader, len(results), expected
                    )
                    if frame_count_warning is None:
                        results.clear()
                        raise _BatchAnalysisError(tr(
                            "解析画像の数が予定と一致しないため、結果を確定できません。"
                        ))
                    execution_meta.update({
                        "processed_frames": len(results),
                        "completed": True,
                        "frame_count_is_estimate": not count_is_exact,
                        "frame_count_shortfall": max(
                            0, int(expected) - len(results)
                        ),
                    })
                    if frame_count_warning:
                        execution_meta["partial_results_published"] = True
                        execution_meta["frame_count_warning"] = (
                            frame_count_warning
                        )
                    completed_all_frames = True
                else:
                    cpu_frame_plan = {}
                    budget = _batch_cpu_budget(standalone_job=True)
                    completed_all_frames = False
                    last_preparation_percent = -1

                    def _preparation_progress(done: int, total: int) -> None:
                        nonlocal last_preparation_percent
                        pct = _global_motion_progress_percent(done, total, preparing=True)
                        if pct > last_preparation_percent:
                            last_preparation_percent = pct
                            self._report_job_progress(idx, 0, expected, display_pct=pct)

                    retrying_frames = force_sequential_for_job
                    peak_percent = max(
                        self._display_percent_by_job.get(idx, 0),
                        int(self._processed_frames_by_job.get(idx, 0) / max(expected, 1) * 100))

                    def _cpu_progress(done, reset=False):
                        nonlocal retrying_frames, peak_percent
                        retrying_frames = retrying_frames or reset
                        pct = (_global_motion_progress_percent(done, expected, preparing=False)
                               if job_params.global_motion_comp else
                               min(100, int(done / max(expected, 1) * 100)))
                        peak_percent = max(peak_percent, pct)
                        self._report_job_progress(
                            idx, done, expected, reset_current_attempt=reset,
                            display_pct=(peak_percent if retrying_frames else
                                         pct if job_params.global_motion_comp else None))

                    if force_sequential_for_job:
                        budget = {**budget, "frame_workers": 1}
                        _cpu_progress(0, True)
                    _collect_cpu_batch_results(
                        ref_frame, self._roi, job_params, frame_iter,
                        results=results, progress_cb=_cpu_progress,
                        retry_status_cb=lambda message: self.job_status.emit(idx, message),
                        expected=expected, start_at=start_at,
                        job_start=job.start_frame, job_step=job.step,
                        source=job.path, is_cancelled=lambda: self._stop,
                        budget=budget, plan_cb=cpu_frame_plan.update,
                        status_cb=lambda message: self.job_status.emit(idx, message),
                        loader=loader, input_mode=mode,
                        reference_config=effective_ref_config,
                        preparation_progress_cb=(
                            _preparation_progress if job_params.global_motion_comp else None),
                    )
                    if force_sequential_for_job:
                        cpu_frame_plan.update(reduction_reason="pool_failed",
                            fallback_to_sequential=True, retry_scope="job")
                    completed_all_frames = not self._stop
                    frame_count_warning = _completed_frame_count_warning(
                        loader, len(results), expected
                    )
                    if completed_all_frames and frame_count_warning is None:
                        results.clear()
                        raise _BatchAnalysisError(tr(
                            "解析画像の数が予定と一致しないため、結果を確定できません。"
                        ))
                    execution_meta = {
                        "schema_version": 1,
                        "requested_mode": execution_plan.requested_mode,
                        "planned_backend": "cpu",
                        "actual_backend": "cpu",
                        "plan_reason": execution_plan.reason,
                        "plan_reason_key": execution_plan.reason_key,
                        "plan_reason_detail": dict(execution_plan.reason_detail),
                        "fallback_reason_key": "",
                        "fallback_reason_detail": {},
                        "capability_key": _gpu_execution_startup_guard.gpu_capability_key(job_params),
                        "reason_code": execution_plan.reason_code,
                        "frame_count": expected,
                        "processed_frames": len(results),
                        "gpu_attempted": False,
                        "cpu_fallback": False,
                        "discarded_gpu_frames": 0,
                        "partial_results_published": False,
                        "completed": completed_all_frames,
                        "cpu_frame_parallel": {**cpu_frame_plan, "batch_budget": dict(budget)},
                        "provider_record": {},
                        "frame_count_is_estimate": not count_is_exact,
                        "frame_count_shortfall": max(
                            0, int(expected) - len(results)
                        ),
                    }
                    _copy_cpu_point_execution(cpu_frame_plan, execution_meta)
                    if frame_count_warning:
                        execution_meta["partial_results_published"] = True
                        execution_meta["frame_count_warning"] = (
                            frame_count_warning
                        )

                frame_count_warning = str(
                    execution_meta.get("frame_count_warning", "")
                )

                # Demote later jobs only after a device failure. Data-related
                # fallbacks leave the reusable GPU preview available to later jobs.
                # Retain a failure plan even if this job later fails during saving.
                if (
                    forced_cpu_plan is None
                    and execution_meta.get("cpu_fallback") is True
                    and _gpu_execution_startup_guard.gpu_reason_kind(
                        str(execution_meta.get("fallback_reason_key", ""))
                    ) == "failure"
                    and execution_plan.requested_mode == "auto"
                ):
                    from src.core.gpu_execution import GPUExecutionPlan

                    forced_cpu_plan = GPUExecutionPlan(
                        requested_mode="auto",
                        backend="cpu",
                        reason=_gpu_execution_startup_guard.gpu_reason_text("batch_gpu_failure", {}),
                        reason_key="batch_gpu_failure",
                        reason_code="batch_gpu_failure_cpu_replan",
                        frame_count=1,
                        fused_threads=int(
                            getattr(execution_plan, "fused_threads", 512)
                        ),
                    )
                    replan_pending = True

                if not completed_all_frames or self._stop:
                    raise InterruptedError(tr("停止されました"))

                # Ghost cell repair (same post-processing stage as the
                # single-analysis path; a complete no-op when OFF)
                from src.core.static_layer import apply_ghost_cell_repair as _repair_ghost
                _repair_ghost(results, job_params)
                if self._stop:
                    raise InterruptedError(tr("停止されました"))

                # Save the analysis results and restoration settings in a .dicproj
                # project before preparing the optional CSV output.
                preset = _build_dicproj_preset(
                    params_dict=_params_to_picklable_dict(job_params),
                    job_dict={
                        "fps": float(job.fps),
                        "start_frame": int(job.start_frame),
                        "end_frame": int(job.end_frame),
                        "step": int(job.step),
                    },
                    ref_config_dict=(
                        self._ref_config.to_dict() if self._ref_config else None
                    ),
                    roi=self._roi,
                    extra_preset=self._extra_preset,
                )
                progressive_summary = _aggregate_progressive_diagnostics(
                    results
                )
                if progressive_summary:
                    preset["progressive_subset_diagnostics"] = (
                        progressive_summary
                    )
                record_input_intensity_conversion(
                    preset, loader, plan=plan,
                    engine_offset=engine_offset, engine_scale=engine_scale, engine_stage=engine_stage,
                    bright_outlier_scan=scan,
                )
                preset = static_layer_execution_preset(preset, job_params)
                preset["gpu_execution_meta"] = copy.deepcopy(execution_meta)
                _step = int(job_params.step_size)
                _sigma = float(job_params.displacement_smoothing_sigma)
                _sw = int(getattr(job_params, "strain_window", 1))
                _reg = (
                    float(getattr(job_params, "disp_reg_lambda", 0.0))
                    if bool((self._extra_preset or {}).get(
                        "disp_reg_enabled", False
                    ))
                    else 0.0
                )
                temporal_results, temporal_meta, temporal_warning = (
                    _build_confidence_temporal_cache(
                        results,
                        self._extra_preset,
                        fps=float(job.fps),
                        frame_step=int(job.step),
                        step_size=_step,
                        displacement_smoothing_sigma=_sigma,
                        strain_window=_sw,
                        disp_reg_lambda=_reg,
                        strain_measure=params_strain_measure(job_params),
                    )
                )
                if self._stop:
                    raise InterruptedError(tr("停止されました"))
                output_basename = self._output_basenames[idx]
                out_path = _compute_dicproj_path(
                    self._save_root, output_basename)
                if self._stop:
                    raise InterruptedError(tr("停止されました"))
                project_file = ProjectFile.save(
                    str(out_path),
                    preset=preset,
                    results=results,
                    temporal_integration_results=temporal_results,
                    temporal_integration_meta=temporal_meta,
                    source_path=str(job.path),
                    source_mode=_source_mode_for_path(job.path),
                )
                published_paths.append(Path(project_file))
                if self._stop:
                    raise InterruptedError(tr("停止されました"))

                # Export optional strain/displacement CSV with the reserved output_basename.
                csv_warning = ""
                tfilter_cutoff_warning = ""
                if (
                    self._csv_root is not None and results
                    and (self._export_strain or self._export_displacement
                         or self._csv_components)
                ):
                    try:
                        if self._stop:
                            raise InterruptedError(tr("停止されました"))
                        self._csv_root.mkdir(parents=True, exist_ok=True)
                        exporter = ResultExporter(str(self._csv_root))
                        # Apply correction to the CSV results; retain the saved analysis results.
                        corr_params = _correction_params_from_preset(self._extra_preset)
                        _source_measure = params_strain_measure(job_params)
                        _output_measure = _requested_output_strain_measure(
                            job_params, self._extra_preset)
                        results_for_csv = _convert_results_to_strain_measure(
                            results,
                            source_measure=_source_measure,
                            target_measure=_output_measure,
                            step_size=_step,
                            displacement_smoothing_sigma=_sigma,
                            strain_window=_sw,
                            disp_reg_lambda=_reg,
                        )
                        results_for_csv = _apply_correction_to_results(
                            results_for_csv, corr_params, step_size=_step,
                            displacement_smoothing_sigma=_sigma, strain_window=_sw,
                            disp_reg_lambda=_reg,
                            strain_measure=_output_measure,
                        )
                        # Apply the post-analysis filter to the output (after correction).
                        results_for_csv = _apply_tfilter_to_results_for_csv(
                            results_for_csv, self._extra_preset,
                            fps=float(job.fps), step_size=_step,
                            displacement_smoothing_sigma=_sigma,
                            strain_window=_sw, disp_reg_lambda=_reg,
                            frame_step=job.step,
                            strain_measure=_output_measure,
                        )
                        tfilter_cutoff_warning = _batch_tfilter_cutoff_warning(
                            self._extra_preset,
                            fps=float(job.fps),
                            frame_step=int(job.step),
                        )
                        common_kwargs = dict(
                            results=results_for_csv,
                            movie_base_frame=job.start_frame + 1,  # 1-indexed
                            movie_frame_step=job.step,
                            movie_total_frame=job.n_source_frames,
                            # Source frame = movie_base_frame + (i + first_rel_idx) * step.
                            # start_at is 0 for a custom reference and 1 for a first-frame reference.
                            first_rel_idx=start_at,
                        )
                        if self._export_strain:
                            csv_path = exporter.to_subset_strain_csv(
                                filename=f"{output_basename}_strain.csv",
                                type_label=_subset_csv_type_label(
                                    job_params, _output_measure),
                                **common_kwargs,
                            )
                            published_paths.append(Path(csv_path))
                            if self._stop:
                                raise InterruptedError(tr("停止されました"))
                        if self._export_displacement:
                            csv_path = exporter.to_subset_displacement_csv(
                                filename=f"{output_basename}_displacement.csv",
                                **common_kwargs,
                            )
                            published_paths.append(Path(csv_path))
                            if self._stop:
                                raise InterruptedError(tr("停止されました"))
                        if self._csv_components:
                            csv_path = exporter.to_subset_components_csv(
                                components=self._csv_components,
                                filename=output_basename
                                + _subset_csv_suffix(self._csv_components),
                                type_label=_components_csv_type_label(
                                    self._csv_components, job_params, _output_measure),
                                export_state=_batch_csv_export_state(self._extra_preset),
                                strain_measure=_output_measure,
                                **common_kwargs,
                            )
                            published_paths.append(Path(csv_path))
                            if self._stop:
                                raise InterruptedError(tr("停止されました"))
                    except InterruptedError:
                        raise
                    except Exception as csv_exc:
                        # Keep the saved project and report the optional CSV failure as a warning.
                        # Record the exception details in the log.
                        logger.exception(
                            "サブセット別 CSV 出力失敗 (%s): %s",
                            job.path.name, csv_exc,
                        )
                        csv_warning = _batch_csv_export_warning()

                if self._stop:
                    raise InterruptedError(tr("停止されました"))
                n_success += 1
                self._report_job_progress(idx, len(results), expected, display_pct=100)
                visible_warnings = []
                input_notice = analysis_input_notice(plan)
                if input_notice:
                    visible_warnings.append(input_notice)
                integer_notice = _batch_imaging_integer_notice(
                    analysis_path, self._extra_preset)
                if integer_notice:
                    visible_warnings.append(integer_notice)
                input_record = preset.get("input_intensity_conversion")
                if (isinstance(input_record, dict)
                        and "nonfinite_replaced_pixels" in input_record):
                    nonfinite_warning = nonfinite_total_warning(
                        input_record["nonfinite_replaced_pixels"],
                    )
                    if nonfinite_warning:
                        visible_warnings.append(nonfinite_warning)
                fallback_warning = execution_meta.get("fallback_reason")
                if scan is not None:
                    outlier_warning = bright_outlier_notice(scan)
                    if outlier_warning:
                        visible_warnings.append(outlier_warning)
                if fallback_warning:
                    visible_warnings.append(str(fallback_warning))
                cleanup_warning = execution_meta.get("cleanup_warning")
                if cleanup_warning:
                    visible_warnings.append(str(cleanup_warning))
                if frame_count_warning:
                    visible_warnings.append(frame_count_warning)
                if temporal_warning:
                    visible_warnings.append(str(temporal_warning))
                if csv_warning:
                    visible_warnings.append(csv_warning)
                elif tfilter_cutoff_warning:
                    visible_warnings.append(tfilter_cutoff_warning)
                if execution_meta.get("actual_backend") == "gpu":
                    self.job_device.emit(idx, "gpu", "", "")
                else:
                    prefix = "fallback" if execution_meta.get("cpu_fallback") is True else "plan"
                    self.job_device.emit(
                        idx, "cpu", str(execution_meta.get(prefix + "_reason_key", "")),
                        str(execution_meta.get(prefix + "_reason", "")),
                    )
                if visible_warnings:
                    self.job_warning.emit(idx, "\n".join(visible_warnings))
                self.job_finished.emit(idx, str(project_file))

            except (
                InterruptedError,
                _gpu_execution_startup_guard.GPUExecutionCancelledError,
            ):
                results.clear()
                for published_path in reversed(published_paths):
                    try:
                        published_path.unlink(missing_ok=True)
                    except Exception:
                        logger.warning(
                            "停止後の一括解析出力を削除できません: %s",
                            published_path,
                            exc_info=True,
                        )
                self.job_error.emit(idx, tr("停止されました"))
            except (
                _BatchInputValidationError,
                _BatchAnalysisError,
                # A data-integrity failure of one job's input (frame count or
                # frame shape) says nothing about GPU health, so it must never
                # reach the device-failure handler below that demotes every
                # remaining job to CPU.
                _gpu_execution_startup_guard.GPUSequenceDataError,
            ) as exc:
                logger.exception(
                    "一括解析ジョブの入力または整合性確認に失敗: %s",
                    job.path,
                )
                self.job_error.emit(idx, str(exc))
            except Exception as exc:
                exception_meta = getattr(exc, "execution_meta", None)
                if (
                    forced_cpu_plan is None
                    and isinstance(exception_meta, dict)
                    and exception_meta.get("cpu_fallback") is True
                    and _gpu_execution_startup_guard.gpu_reason_kind(
                        str(exception_meta.get("fallback_reason_key", ""))
                    ) == "failure"
                    and execution_plan is not None
                    and execution_plan.requested_mode == "auto"
                ):
                    from src.core.gpu_execution import GPUExecutionPlan

                    forced_cpu_plan = GPUExecutionPlan(
                        requested_mode="auto",
                        backend="cpu",
                        reason=_gpu_execution_startup_guard.gpu_reason_text("batch_gpu_failure", {}),
                        reason_key="batch_gpu_failure",
                        reason_code="batch_gpu_failure_cpu_replan",
                        frame_count=1,
                        fused_threads=int(
                            getattr(execution_plan, "fused_threads", 512)
                        ),
                    )
                    replan_pending = True
                logger.exception("一括解析ジョブ失敗: %s", job.path)
                self.job_error.emit(
                    idx,
                    str(exc)
                    if isinstance(
                        exc, _gpu_execution_startup_guard.GPUExecutionError
                    )
                    else user_error_message(exc, context=ANALYSIS),
                )
            finally:
                try:
                    if callable(set_region):
                        set_region(previous_region)
                finally:
                    close_loader = getattr(loader, "close", None)
                    if callable(close_loader):
                        close_loader()

            # This transition is deliberately outside the completed job's
            # try/except.  A worker-pool startup problem must never relabel or
            # re-run the job that was just saved (or already reported failed).
            if replan_pending and forced_cpu_plan is not None:
                remaining_indices = selected_indices[selected_position + 1:]
                if (
                    len(remaining_indices) >= 2
                    and self._requested_max_workers >= 2
                    and not self._stop
                ):
                    self._execution_preview_plan = forced_cpu_plan
                    self._gpu_candidate_serial = False
                    self._max_workers = self._requested_max_workers
                    self.execution_plan_ready.emit(
                        int(self._max_workers),
                        False,
                        str(forced_cpu_plan.reason),
                    )
                    self._run_parallel(
                        job_indices=remaining_indices,
                        initial_success=n_success,
                    )
                    return
                elif remaining_indices and not self._stop:
                    # Serial continuation also needs the new CPU plan in the UI.
                    # Keep the existing schedule, counters and terminal handling.
                    self.execution_plan_ready.emit(
                        1, False, str(forced_cpu_plan.reason),
                    )

        self._emit_all_finished(n_success, len(self._jobs))

    # ------------------------------------------------------------------
    # Parallel job execution
    # ------------------------------------------------------------------

    def _run_parallel(
        self,
        *,
        job_indices: Optional[Iterable[int]] = None,
        initial_success: int = 0,
    ) -> None:
        """Run jobs in separate processes with independent analysis state.

        Fixed-reference jobs share a bounded frame-process budget. Reference
        updates remain sequential. Throughput depends on available resources.
        """
        n_total = len(self._jobs)
        selected_indices = (
            list(range(n_total))
            if job_indices is None
            else [int(index) for index in job_indices]
        )
        n_success = int(initial_success)
        job_limits = {}
        budget = _batch_cpu_budget(
            min(self._max_workers, len(selected_indices)), subprocess_jobs=True,
            limits_cb=job_limits.update,
        )
        job_workers = min(self._max_workers, budget["concurrent_jobs"])
        # Child frame workers always have one subset/OpenCV thread. A job's
        # serial branch can use only its share of the common CPU allowance.
        cv2_threads_per_worker = 1

        # Preserve both an explicit subset-thread limit and the automatic
        # selection until the job knows its execution path. The CPU runner
        # applies this job's shared budget as a ceiling, never as a request to
        # increase the selected thread count.
        params_dict = _params_to_picklable_dict(self._params)
        preview_plan = self._execution_preview_plan
        if preview_plan is None:
            # Without a parent execution plan, this helper accepts only an
            # explicit CPU request.
            if self._gpu_execution_mode != "cpu":
                raise _BatchAnalysisError(tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度一括解析を開始し、続く場合はログを添えて報告してください。"
                ))
            parent_execution_plan = {
                "requested_mode": "cpu",
                "backend": "cpu",
                "reason": tr("CPUのみの指定です。"),
                "reason_code": "cpu_requested",
                "reason_key": "cpu_requested",
                "reason_detail": {},
            }
        else:
            if preview_plan.backend != "cpu":
                raise _BatchAnalysisError(tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度一括解析を開始し、続く場合はログを添えて報告してください。"
                ))
            parent_execution_plan = {
                "requested_mode": str(preview_plan.requested_mode),
                "backend": "cpu",
                "reason": str(preview_plan.reason),
                "reason_code": str(preview_plan.reason_code),
                "reason_key": str(preview_plan.reason_key),
                "reason_detail": dict(preview_plan.reason_detail),
            }
        if preview_plan is None:
            from src.core.gpu_execution import GPUExecutionPlan

            cpu_plan = GPUExecutionPlan(
                requested_mode="cpu",
                backend="cpu",
                reason=str(parent_execution_plan["reason"]),
                reason_code=str(parent_execution_plan["reason_code"]),
                reason_key=str(parent_execution_plan["reason_key"]),
                reason_detail=dict(parent_execution_plan["reason_detail"]),
                frame_count=1,
            )
        else:
            cpu_plan = preview_plan
        ref_config_dict = (
            self._ref_config.to_dict() if self._ref_config else None
        )
        csv_root_str = str(self._csv_root) if self._csv_root else None

        logger.info(
            "並列バッチ開始: %d jobs × %d workers (cv2 threads/worker = %d)",
            n_total, job_workers, cv2_threads_per_worker,
        )

        if job_workers != self._max_workers:
            # Only resource reductions get a new reason; fewer input jobs
            # alone retain the device reason. The device plan is unchanged.
            reduction_status = _batch_job_reduction_status(
                self._max_workers, job_workers, job_limits)
            if reduction_status:
                logger.info("一括解析の同時実行数: %s", reduction_status)
            reasons = list(dict.fromkeys(
                text for text in (str(cpu_plan.reason), reduction_status) if text))
            self.execution_plan_ready.emit(
                job_workers, False, "\n".join(reasons))

        if job_workers == 1:
            # One remaining input uses the calling thread as coordinator and
            # receives the whole CPU/memory allowance for its frame pool.
            self._run_serial(
                job_indices=selected_indices, initial_success=n_success,
                initial_cpu_plan=cpu_plan,
            )
            return

        # Use a Manager queue for asynchronous child progress updates.
        # Its proxy can be passed to ProcessPoolExecutor workers on Windows.
        manager = None
        try:
            manager = multiprocessing.Manager()
            progress_q = manager.Queue()
            cancel_event = manager.Event()
            self._parallel_cancel_event = cancel_event
            if self._stop:
                cancel_event.set()
            executor = ProcessPoolExecutor(max_workers=job_workers)
        except Exception:
            logger.exception(
                "CPU並列ワーカーを開始できないため未開始分を直列実行"
            )
            self._parallel_cancel_event = None
            if manager is not None:
                try:
                    manager.shutdown()
                except Exception:
                    pass
            if self._stop:
                self._emit_all_finished(n_success, n_total)
                return
            self.execution_plan_ready.emit(
                1,
                False,
                tr(
                    "並列処理を開始できないため、未開始の入力を1件ずつ解析します。"
                ),
            )
            self._run_serial(
                job_indices=selected_indices,
                initial_success=n_success,
                initial_cpu_plan=cpu_plan,
            )
            return
        future_to_idx: Dict[Future, int] = {}
        reported_futures: set[Future] = set()
        pool_retry_indices: set[int] = set()
        pool_failed_indices: set[int] = set()

        def discard_pool_progress(idx):
            expected = self._expected_frames_by_job.get(idx, 0)
            previous_pct = int(self._processed_frames_by_job.get(idx, 0) / max(expected, 1) * 100)
            self._display_percent_by_job[idx] = max(
                self._display_percent_by_job.get(idx, 0), min(100, previous_pct))
            self._processed_frames_by_job[idx] = 0

        def report_future(fut: Future) -> None:
            """Emit exactly one terminal job signal and update success count."""
            nonlocal n_success
            if fut in reported_futures:
                return
            reported_futures.add(fut)
            idx = future_to_idx[fut]
            if fut.cancelled():
                self.job_error.emit(idx, tr("停止されました"))
                return
            try:
                result = fut.result()
            except BrokenProcessPool:
                logger.exception("Batch job pool failed; retry unfinished input after shutdown")
                pool_failed_indices.add(idx)
                discard_pool_progress(idx)
                if self._stop:
                    self.job_error.emit(idx, tr("停止されました"))
                else:
                    pool_retry_indices.add(idx)
                return
            except Exception as exc:
                logger.exception("並列ワーカーで未捕捉例外")
                self.job_error.emit(
                    idx, user_error_message(exc, context=ANALYSIS)
                )
                return
            status = str(result.get("status", "failed"))
            expected_frames = int(result.get(
                "expected_frames",
                self._expected_frames_by_job.get(idx, 0),
            ))
            if status == "ok":
                processed_frames = int(result.get(
                    "n_frames", expected_frames,
                ))
                self._report_job_progress(
                    idx, processed_frames, expected_frames,
                    display_pct=(100 if self._params.global_motion_comp else None),
                )
                n_success += 1
                warning = str(result.get("warning", ""))
                self.job_device.emit(
                    idx, "cpu", str(cpu_plan.reason_key), str(cpu_plan.reason),
                )
                if warning:
                    self.job_warning.emit(idx, warning)
                self.job_finished.emit(idx, result["project_dir"])
            elif status == "cancelled":
                self._report_job_progress(
                    idx,
                    int(result.get("n_frames", 0)),
                    expected_frames,
                    display_pct=(self._display_percent_by_job.get(idx, 0)
                                 if self._params.global_motion_comp else None),
                )
                self.job_error.emit(idx, tr("停止されました"))
            else:
                self._report_job_progress(
                    idx,
                    int(result.get("n_frames", 0)),
                    expected_frames,
                    display_pct=(self._display_percent_by_job.get(idx, 0)
                                 if self._params.global_motion_comp else None),
                )
                self.job_error.emit(idx, result["message"])

        unsubmitted_indices: List[int] = []
        # Children build warnings and failures in the display language.
        ui_language = get_language()
        try:
            for selected_position, idx in enumerate(selected_indices):
                job = self._jobs[idx]
                if self._stop:
                    break
                job_dict = {
                    "path": str(job.path),
                    "output_basename": self._output_basenames[idx],
                    "n_source_frames": int(job.n_source_frames),
                    "start_frame": int(job.start_frame),
                    "end_frame": int(job.end_frame),
                    "step": int(job.step),
                    "fps": float(job.fps),
                }
                try:
                    fut = executor.submit(
                        _run_one_job_in_subprocess,
                        job_dict, params_dict,
                        str(self._save_root), csv_root_str,
                        self._export_strain, self._export_displacement,
                        ref_config_dict,
                        cv2_threads_per_worker,
                        # Pass the ROI to the subprocess
                        self._roi,
                        # Pass post-processing/incompressibility/temporal filter/scale
                        # to the subprocess
                        self._extra_preset,
                        # Job index and asynchronous progress queue.
                        idx,
                        progress_q,
                        # Reuse the execution plan resolved by the parent QThread.
                        parent_execution_plan,
                        # Cooperative cancellation shared by every child.
                        cancel_event,
                        language=ui_language,
                        cpu_budget=budget,
                        csv_components=self._csv_components,
                    )
                except Exception:
                    logger.exception(
                        "CPU並列ジョブを投入できないため未開始分を直列実行"
                    )
                    unsubmitted_indices = selected_indices[selected_position:]
                    break
                future_to_idx[fut] = idx
                self._pending_futures.append(fut)
                self.job_started.emit(idx)

            # Drain progress updates between bounded waits for completed jobs.
            pending = set(future_to_idx)
            while pending and not self._stop:
                self._drain_progress(progress_q)
                done, pending = wait(
                    pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for fut in done:
                    report_future(fut)
            self._drain_progress(progress_q)   # flush any final leftovers
        finally:
            # On cancel, cancel Futures that have not yet started.  Running
            # child processes cannot be stopped safely on every supported
            # platform, so wait for them before this QThread emits
            # ``all_finished``.  Returning early here would make the GUI look
            # idle while a child still reads/writes analysis data, allowing a
            # conflicting single analysis or another batch to start.
            if self._stop:
                try:
                    cancel_event.set()
                except Exception:
                    pass
            for fut in self._pending_futures:
                if not fut.running() and not fut.done():
                    fut.cancel()
            try:
                executor.shutdown(wait=True, cancel_futures=True)
                # A running child may finish and save its project while
                # shutdown(wait=True) is blocking.  Account for every such
                # result before publishing the batch terminal summary; queued
                # cancelled futures are explicitly reported as stopped.
                self._drain_progress(progress_q)
                for fut in future_to_idx:
                    report_future(fut)
            finally:
                self._pending_futures.clear()
                self._parallel_cancel_event = None
                try:
                    manager.shutdown()
                except Exception:
                    pass

        # The final queue drain can contain pre-failure progress. Its result
        # prefix remains discarded even when cancellation or saved output blocks retry.
        for index in pool_failed_indices:
            discard_pool_progress(index)
        retry_indices = [index for index in selected_indices
                         if index in pool_retry_indices or index in unsubmitted_indices]
        if retry_indices and not self._stop:
            # A child can save just before its result channel breaks. Never
            # overwrite such an unacknowledged output or silently call it valid.
            safe_retry_indices = []
            for index in retry_indices:
                base = self._output_basenames[index]
                paths = [self._save_root / (base + ".dicproj")]
                if self._csv_root is not None:
                    paths += [self._csv_root / name for name in _batch_csv_names(
                        base, export_strain=self._export_strain,
                        export_displacement=self._export_displacement,
                        csv_components=self._csv_components)]
                if any(path.exists() for path in paths):
                    self.job_error.emit(index, tr(
                        "並列解析の保存完了を確認できません。\n"
                        "保存先の結果を確認してから、解析し直してください。"))
                else:
                    safe_retry_indices.append(index)
            if safe_retry_indices:
                fallback_text = (
                    tr("並列解析に失敗したため、未完了の入力を1件ずつ解析し直します。")
                    if any(index in pool_retry_indices for index in safe_retry_indices)
                    else tr("並列処理を開始できないため、未開始の入力を1件ずつ解析します。"))
                self.execution_plan_ready.emit(1, False, fallback_text)
                self._run_serial(
                    job_indices=safe_retry_indices, initial_success=n_success,
                    initial_cpu_plan=cpu_plan,
                    force_sequential_job_indices=pool_retry_indices.intersection(safe_retry_indices))
                return
        elif pool_retry_indices:
            # A stop arriving during shutdown cancels the proposed retry too.
            for index in sorted(pool_retry_indices):
                self.job_error.emit(index, tr("停止されました"))

        self._emit_all_finished(n_success, n_total)

    def _emit_all_finished(self, n_success: int, n_total: int) -> None:
        """Publish one terminal payload before queuing its GUI notification."""
        summary = (int(n_success), int(n_total))
        self._terminal_cancelled = bool(self._stop)
        self._terminal_processed_frames = sum(
            min(
                max(0, int(self._processed_frames_by_job.get(index, 0))),
                max(0, int(self._expected_frames_by_job.get(index, 0))),
            )
            for index in range(len(self._jobs))
        )
        self._terminal_expected_frames = sum(
            max(0, int(self._expected_frames_by_job.get(index, 0)))
            for index in range(len(self._jobs))
        )
        self._terminal_summary = summary
        self.all_finished.emit(*summary)

    def _drain_progress(self, progress_q) -> None:
        """Read queued progress updates and emit job_progress.

        Three-element ("job_status", job_idx, message) payloads become job_status texts.
        Four-element updates supply job_idx, percent, real DIC done, and total; a fifth
        element marks a reset of the current attempt while frames are being retried.
        The supplied percentage is displayed for GMC jobs and for five-element updates;
        otherwise the display percentage comes from done/total.
        A two-element (job_idx, percent) payload is still accepted although the worker no
        longer sends one. Empty/disconnected queues end this read.
        """
        try:
            while True:
                payload = progress_q.get_nowait()
                if len(payload) == 3 and payload[0] == "job_status":
                    self.job_status.emit(int(payload[1]), str(payload[2]))
                    continue
                if len(payload) >= 4:
                    job_idx, pct, done, total = payload[:4]
                    self._report_job_progress(
                        int(job_idx), int(done), int(total),
                        reset_current_attempt=(bool(payload[4]) if len(payload) >= 5 else False),
                        display_pct=(int(pct) if self._params.global_motion_comp or len(payload) >= 5 else None),
                    )
                else:
                    job_idx, pct = payload[:2]
                    self.job_progress.emit(int(job_idx), int(pct))
        except _queue.Empty:
            pass
        except (EOFError, OSError, BrokenPipeError):
            pass

    def stop(self) -> None:
        self._stop = True
        cancel_event = self._parallel_cancel_event
        if cancel_event is not None:
            try:
                cancel_event.set()
            except Exception:
                pass
        # Parallel mode only: attempt to cancel Futures that have not started
        for fut in list(self._pending_futures):
            if not fut.running() and not fut.done():
                fut.cancel()


# ============================================================
# Batch analysis panel
# ============================================================

class BatchAnalysisPanel(QWidget):
    """
    UI container for the batch-analysis tab.

    Parameters
    ----------
    params_provider : Callback invoked when analysis starts, returning the
                      current DICParameters. To share the same parameters as
                      the single-analysis tab, MainWindow builds and passes it
                      from the single-analysis tab's spin-box values.
    busy_provider : Optional callback that reports whether another feature is
                    using shared analysis state. A true result prevents only a
                    new batch start; the running batch's Stop route remains
                    available.
    research_preview_provider : Optional callback that permits research-only
                    batch features. False forces research methods off,
                    including a batch preset override. An exception refuses
                    the run because the requested mode is then unknown.
    sample_settings_provider : Optional callback that reports whether the
                    single-analysis settings still come from the bundled
                    sample template. Without a batch settings file, such a
                    run is stopped with guidance instead of analyzing the
                    user's inputs with the sample's ROI and settings.
    """

    # Emitted only when an accepted batch acquires/releases panel ownership.
    # The main window can suspend optional background work without blocking
    # user interaction or treating queued signals from old owners as current.
    execution_active_changed = Signal(bool)

    def __init__(
        self,
        params_provider: Callable[[], DICParameters],
        ref_config_provider: Optional[Callable[[], ReferenceFrameConfig]] = None,
        roi_provider: Optional[
            Callable[[], Optional[Tuple[int, int, int, int]]]
        ] = None,
        preset_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        parent: Optional[QWidget] = None,
        busy_provider: Optional[Callable[[], bool]] = None,
        research_preview_provider: Optional[Callable[[], bool]] = None,
        sample_settings_provider: Optional[Callable[[], bool]] = None,
        csv_options_provider: Optional[
            Callable[..., Optional[Sequence[str]]]
        ] = None,
    ) -> None:
        super().__init__(parent)
        self._params_provider = params_provider
        # Shows the single-analysis CSV value selection; None keeps the values.
        self._csv_options_provider = csv_options_provider
        self._csv_components: Tuple[str, ...] = ResultExporter.SUBSET_STRAIN_COMPONENTS
        self._sample_settings_provider = sample_settings_provider
        # Callback for custom-reference settings; None uses the first selected image.
        self._ref_config_provider = ref_config_provider
        # Callback for the single-analysis ROI; None selects the whole image.
        self._roi_provider = roi_provider
        # Callback for supplemental preset settings. Without a provider,
        # these settings retain defaults unless a batch preset overrides them.
        self._preset_provider = preset_provider
        # Optional callback that blocks a new batch while another feature is busy.
        self._busy_provider = busy_provider
        self._research_preview_provider = research_preview_provider
        # A batch-only preset overrides the single-analysis settings.
        # None uses the current single-analysis providers.
        self._override_preset: Optional[Dict[str, Any]] = None
        self._override_preset_path: Optional[str] = None
        self._jobs: List[BatchJob] = []
        self._thread: Optional[BatchAnalysisThread] = None
        # A non-None _thread means this panel owns a running batch until that
        # exact QThread's queued ``finished`` signal is handled.  Do not infer
        # idle merely from isRunning(): terminal job/all_finished signals may
        # still be queued on the GUI thread at that point.
        self._thread_terminal_summary: Optional[Tuple[int, int]] = None
        # Track terminal job counts separately from per-frame progress.
        self._completed_count: int = 0
        self._error_count: int = 0
        self._warning_count: int = 0
        self._job_warnings: Dict[int, str] = {}
        self._job_devices: Dict[int, Tuple[str, str, str]] = {}
        self._batch_plan_device: str = ""
        self._job_terminal_states: Dict[int, str] = {}
        # Input mode that the current job list was scanned with.
        self._input_mode: int = 0
        self._setup_ui()

    # ----------------------------------------------------------
    # Preset override
    # ----------------------------------------------------------

    def _settings_from_bundled_sample(self) -> bool:
        """Return whether the single-analysis settings are the sample's."""

        provider = self._sample_settings_provider
        if provider is None:
            return False
        try:
            return bool(provider())
        except Exception:
            # The flag is plain window state; an unreadable flag must not
            # block the user's batch.
            logger.exception("サンプル由来の設定かどうかを確認できません")
            return False

    def _research_features_enabled(self) -> bool:
        """Return whether research-only batch features may be executed."""

        provider = self._research_preview_provider
        if provider is None:
            # Standalone/legacy construction has no application profile.
            return True
        try:
            return bool(provider())
        except Exception as exc:
            logger.exception("研究モード状態の取得に失敗")
            raise _BatchInputValidationError(tr(
                "研究機能の有効状態を確認できないため、一括解析を開始しませんでした。\n"
                "画面の解析モードを確認して、もう一度実行してください。"
            )) from exc

    @staticmethod
    def _disable_research_features_in_preset(
        preset: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return a copy with the settings of a standard analysis.

        Research-only settings are explicitly OFF. Standard analysis always
        runs ZNCC with the previous solution carried over, also for a preset
        saved with another method, with carry-over OFF, or without the key.
        """

        disabled = copy.deepcopy(preset)
        disabled["fixed_reference_carryover"] = True
        # Carry-over replaced the retired adaptive reference update.
        if "adaptive_reference" in disabled:
            disabled["adaptive_reference"] = False
        safe_scalars = {
            "method": "TplMatch",
            "update_reference": False,
            "global_motion_comp": False,
            "displacement_smoothing_sigma": 0.0,
            "preprocess_static_layer": False,
            "strain_source": "grid",
            "incompressibility_enabled": False,
        }
        for key, value in safe_scalars.items():
            if key in disabled:
                disabled[key] = value
        if "progressive_subset" in disabled:
            progressive = disabled.get("progressive_subset")
            if not isinstance(progressive, dict):
                progressive = {}
            progressive = copy.deepcopy(progressive)
            progressive["enabled"] = False
            disabled["progressive_subset"] = progressive
        if "confidence_temporal_integration" in disabled:
            try:
                temporal = _canonical_confidence_temporal_preset_value(
                    disabled["confidence_temporal_integration"]
                )
            except (TypeError, ValueError):
                temporal = _canonical_confidence_temporal_preset_value({
                    "enabled": False,
                    "window_frames": None,
                    "cutoff_hz": None,
                })
            temporal["parameters"]["enabled"] = False
            disabled["confidence_temporal_integration"] = temporal
        return disabled

    @staticmethod
    def _disable_research_features_in_params(
        params: DICParameters,
    ) -> DICParameters:
        """Return detached parameters with the settings of a standard analysis.

        Research features are disabled, and the previous solution is carried
        over in ZNCC (DICParameters.__post_init__ does not run again here).
        """

        disabled = copy.deepcopy(params)
        disabled.method = "TplMatch"
        disabled.update_reference = False
        disabled.global_motion_comp = False
        disabled.adaptive_reference = False
        disabled.fixed_reference_carryover = True
        disabled.displacement_smoothing_sigma = 0.0
        disabled.preprocess_static_layer = False
        disabled.strain_source = "grid"
        disabled.extra = dict(disabled.extra or {})
        disabled.extra.pop("progressive_subset", None)
        return disabled

    def _resolve_params(self) -> DICParameters:
        """Return the DICParameters to use when running a batch.

        Builds from the preset dict when an override is set; otherwise uses
        the single-analysis tab's current values (params_provider).
        """
        if self._override_preset is None:
            params = self._params_provider()
            validate_active_dic_method(params)
            if self._research_features_enabled():
                return params
            return BatchAnalysisPanel._disable_research_features_in_params(params)
        if is_retired_sequential_peak_fit(self._override_preset):
            raise RetiredDICMethodError(reason="sequential_peak_fit")
        if self._override_preset.get("method") == "OpticalFlow":
            # Do not silently run an old batch with a different algorithm,
            # including when Standard mode would normally gate Lab settings.
            raise RetiredDICMethodError()
        # The loaded preset was announced as migrated when it was chosen.
        preset = migrate_retired_adaptive_reference(self._override_preset)
        research_enabled = self._research_features_enabled()
        if research_enabled:
            # Name the setting to turn off, as the main window does.
            conflict = progressive_conflict_message(preset)
            if conflict:
                raise _BatchInputValidationError(conflict)
        d = (
            preset
            if research_enabled
            else BatchAnalysisPanel._disable_research_features_in_preset(
                preset
            )
        )
        return dic_parameters_from_preset(
            d,
            include_research_features=research_enabled,
        )

    def _resolve_ref_config(self) -> Optional[ReferenceFrameConfig]:
        """Return the ReferenceFrameConfig to use when running a batch.

        The override takes priority; otherwise obtained via ref_config_provider.
        """
        if self._override_preset is None:
            return (self._ref_config_provider() if self._ref_config_provider else None)
        d = self._override_preset
        if "ref_custom_enabled" in d:
            # An OFF custom reference keeps an unused range, as in the main
            # window (_current_ref_config); that range is not checked.
            if not bool(d.get("ref_custom_enabled", False)):
                return ReferenceFrameConfig(enabled=False)
            mode = str(d.get("ref_source_mode", "same"))
            source_path = str(d.get("ref_source_path", "") or "")
            # In "same" mode the stored path is intentionally ignored.  This
            # mirrors MainWindow._apply_preset() and prevents a stale path from
            # unexpectedly changing the reference source.
            if mode == "same":
                source_path = ""
            return ReferenceFrameConfig.from_dict({
                "enabled": bool(d.get("ref_custom_enabled", False)),
                "use_range": True,
                "source_path": source_path or None,
                "ref_start": int(d.get("ref_start", 0)),
                "ref_end": int(d.get("ref_end", -1)),
                "ref_step": int(d.get("ref_step", 1)),
            })
        return ReferenceFrameConfig(
            enabled=bool(d.get("ref_avg_enabled", False)),
            n_frames=int(d.get("ref_avg_n_frames", 10)),
            start_offset=int(d.get("ref_avg_start_offset", 0)),
        )

    def _resolve_roi(self) -> Optional[Tuple[int, int, int, int]]:
        """Return the batch ROI as (x, y, width, height) in pixels.

        A batch preset takes priority over roi_provider. None means the ROI is
        disabled or invalid, so the whole image is analyzed.
        """
        if self._override_preset is None:
            return self._roi_provider() if self._roi_provider else None
        d = self._override_preset
        if not bool(d.get("roi_enabled", False)):
            return None
        roi_list = d.get("roi", [0, 0, 0, 0])
        if not isinstance(roi_list, (list, tuple)) or len(roi_list) != 4:
            return None
        try:
            x, y, w, h = (int(v) for v in roi_list)
        except (TypeError, ValueError):
            return None
        if w <= 0 or h <= 0:
            return None
        return (x, y, w, h)

    def _resolve_extra_preset(self) -> Optional[Dict[str, Any]]:
        """Return the additional settings listed in _BATCH_EXTRA_PRESET_KEYS.

        A batch preset takes priority over preset_provider. If neither is supplied,
        return None and leave the project defaults in effect.
        """
        if self._override_preset is not None:
            # Extract only the relevant fields from the override Preset
            resolved = {
                k: self._override_preset[k]
                for k in _BATCH_EXTRA_PRESET_KEYS
                if k in self._override_preset
            }
        else:
            if self._preset_provider is None:
                return None
            try:
                full = self._preset_provider()
            except Exception as exc:
                logger.exception("一括解析へ現在の設定を引き継げません")
                raise _BatchInputValidationError(tr(
                    "一括解析へ現在の補正・時間処理設定を引き継げません。\n"
                    "シングル解析タブの設定を確認して、もう一度実行してください。"
                )) from exc
            if not isinstance(full, dict):
                logger.error(
                    "一括解析の preset_provider が辞書以外を返しました: %s",
                    type(full).__name__,
                )
                raise _BatchInputValidationError(tr(
                    "一括解析へ現在の補正・時間処理設定を引き継げません。\n"
                    "シングル解析タブの設定を確認して、もう一度実行してください。"
                ))
            resolved = {
                k: full[k] for k in _BATCH_EXTRA_PRESET_KEYS if k in full
            }
        if not self._research_features_enabled():
            disabled = BatchAnalysisPanel._disable_research_features_in_preset(
                resolved
            )
            # Only the listed settings travel here; the reference strategy
            # travels with the analysis parameters (_resolve_params).
            resolved = {
                k: disabled[k] for k in _BATCH_EXTRA_PRESET_KEYS if k in disabled
            }
        return resolved

    def active_run_uses_research_features(self) -> bool:
        """Return whether the active batch settings include a research feature."""

        thread = self._thread
        if thread is None:
            return False
        params = getattr(thread, "_params", None)
        if params is not None:
            if str(getattr(params, "method", "TplMatch")) != "TplMatch":
                return True
            # Standard analysis always carries the previous solution over, so
            # a ZNCC run without it uses a research-only choice.
            if not bool(getattr(params, "fixed_reference_carryover", False)):
                return True
            if any(bool(getattr(params, name, False)) for name in (
                "update_reference",
                "global_motion_comp",
                "preprocess_static_layer",
            )):
                return True
            if float(getattr(
                params, "displacement_smoothing_sigma", 0.0
            )) != 0.0:
                return True
            if str(getattr(params, "strain_source", "grid")) != "grid":
                return True
        raw_extra = getattr(params, "extra", {}) if params is not None else {}
        if not isinstance(raw_extra, dict):
            return True
        progressive = raw_extra.get("progressive_subset")
        if progressive is not None:
            if (not isinstance(progressive, dict)
                    or bool(progressive.get("enabled", False))):
                return True
        extra = getattr(thread, "_extra_preset", None) or {}
        if not isinstance(extra, dict):
            return True
        if bool(extra.get("incompressibility_enabled", False)):
            return True
        temporal = extra.get("confidence_temporal_integration")
        if temporal is None:
            return False
        try:
            canonical = _canonical_confidence_temporal_preset_value(temporal)
        except (TypeError, ValueError):
            return True
        return bool(canonical["parameters"].get("enabled", False))

    def _on_load_batch_preset(self) -> None:
        """Load a JSON preset exclusively for Batch (does not affect the main GUI).

        Every value that can be read is used; a value that cannot be used is
        left out (the analysis uses its default) and named in one line. The
        values are not limited to the field ranges: the batch analyses with
        any value the analysis accepts. A value beyond a limit of the analysis
        itself (the correction window, the reference start and step) takes that
        limit and is named. The whole file is refused, with its
        reason, when it is not an analysis preset, when the method, the subset
        size or the grid step cannot be read, or when an item without a field
        holds a value the analysis cannot use.
        """
        import json
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("一括解析用の設定を開く"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json);;すべてのファイル (*.*)"),
        )
        if not path:
            return
        save_locations.remember("presets", path)
        format_error = tr(
            "設定ファイルの形式が正しくありません。\n"
            "本ソフトウェアで保存したJSON設定ファイルを選んでください。")
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            logger.exception("Batch Preset の読込に失敗")
            QMessageBox.critical(
                self,
                tr("読込失敗"),
                user_error_message(exc, context=LOAD_SETTINGS),
            )
            return
        except ValueError:
            # Not JSON, or not UTF-8 text.
            logger.info("Batch preset is not a JSON settings file", exc_info=True)
            QMessageBox.warning(self, tr("形式エラー"), format_error)
            return
        if not isinstance(data, dict):
            QMessageBox.warning(self, tr("形式エラー"), format_error)
            return
        # The Presets folder also holds image-processing presets and output
        # styles. They are JSON objects too and would reach the run unnoticed.
        is_analysis_preset = {"method", "subset_size", "step_size"}.issubset(data)
        if is_analysis_preset:
            try:
                read = read_saved_settings(
                    data, fallback=None, reject_hidden=True,
                    # The batch takes the analysis range from the job table.
                    announce_frame_range=False)
                _params, checked, extra = checked_parameters(
                    read.engine_preset, include_research_features=True,
                    reject_hidden=True)
            except SettingsFileRejected as exc:
                logger.info("Batch preset refused: %s", exc.guidance)
                QMessageBox.warning(self, tr("形式エラー"), exc.guidance)
                return
            except Exception:
                logger.exception("Batch Preset の設定を確かめられません")
                QMessageBox.warning(
                    self, tr("読込失敗"), checking_failed_guidance())
                return
        else:
            checked = data
        retired_reason = (
            "sequential_peak_fit" if is_retired_sequential_peak_fit(checked)
            else "optical_flow" if checked.get("method") == "OpticalFlow" else None
        )
        if retired_reason is not None:
            QMessageBox.warning(
                self, tr("解析方法を選び直してください"),
                user_error_message(
                    RetiredDICMethodError(reason=retired_reason), context=LOAD_SETTINGS),
            )
            return
        if not is_analysis_preset:
            QMessageBox.warning(
                self, tr("形式エラー"),
                tr("このファイルは解析プリセットではないため、読み込みませんでした。\n"
                   "画像処理プリセットは［画像処理］タブの［プリセット読込…］で読み込みます。"),
            )
            return
        previous_preset = self._override_preset
        previous_path = self._override_preset_path
        self._override_preset = checked
        self._override_preset_path = path
        # Check the settings now, not only when the batch starts, and keep the
        # previous settings when they cannot run.
        try:
            self._resolve_params()
        except _BatchInputValidationError as exc:
            self._override_preset = previous_preset
            self._override_preset_path = previous_path
            # A controlled message written for the user (as in _toggle_batch).
            message = str(exc)
            QMessageBox.warning(self, tr("解析設定エラー"), message)
            return
        except (TypeError, ValueError) as exc:
            self._override_preset = previous_preset
            self._override_preset_path = previous_path
            if _is_progressive_radius_error(exc):
                # Valid settings that do not fit together, as for the other
                # progressive conflicts: not a damaged file.
                QMessageBox.warning(
                    self, tr("解析設定エラー"),
                    user_error_message(exc, context=GENERAL))
                return
            # Every value was checked above, so this is a product fault.
            logger.exception("Batch Preset の設定を解釈できません")
            QMessageBox.warning(
                self, tr("読込失敗"), checking_failed_guidance())
            return
        if uses_retired_adaptive_reference(checked):
            QMessageBox.information(
                self, tr("設定の読み込み"),
                tr("この設定の適応参照更新は廃止しました。次の解析は［逐次初期値更新］で行います。\n"
                   "同じデータでも、結果の数値が旧版と変わります。"),
            )
        # update the label
        if hasattr(self, "_lbl_preset_status"):
            self._lbl_preset_status.setText(
                tr("<b>一括解析の設定:</b> ファイル {name}").format(
                    name=Path(path).name
                )
            )
            self._lbl_preset_status.setToolTip(path)
        self._lbl_status.setText(
            tr("一括解析の設定を読み込みました: {name}").format(
                name=Path(path).name
            )
        )
        show_load_notices(self, tr("設定の読み込み"), [
            tr("旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n"
               "同じデータでも、結果の数値が旧版と少し変わります。")
            if "analysis_input" not in checked else "",
            tr("この設定のIC-GN 補間「{old}」は廃止されました。「bspline5」に置き換えました。\n"
               "同じデータでも、結果の数値が旧版と変わります。")
            .format(old=normalize_icgn_interp(checked.get("icgn_interp"))[1])
            if str(checked.get("subpixel_method", "parabola")) == "icgn"
            and normalize_icgn_interp(checked.get("icgn_interp"))[1] is not None else "",
            removed_tfilter_options_notice(checked),
            settings_issue_notice(merge_issues(read.issues, extra)),
        ])

    def _on_sync_batch_preset_with_gui(self) -> None:
        """Reset Batch to "the single-analysis tab's current values" (clear the override)."""
        self._override_preset = None
        self._override_preset_path = None
        if hasattr(self, "_lbl_preset_status"):
            self._lbl_preset_status.setText(
                tr("<b>一括解析の設定:</b> シングル解析の現在値")
            )
            self._lbl_preset_status.setToolTip(
                tr("シングル解析の設定を一括解析にも使います（既定）。")
            )
        self._lbl_status.setText(tr("一括解析の設定をシングル解析と同期しました"))

    # ---------------------------------------------------------
    # Build the UI
    # ---------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel(tr("一括解析"))
        title.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {theme.c('accent_bright')};")
        layout.addWidget(title)

        # ---- Batch-specific Preset (can be set independently of the single-analysis tab) ----
        preset_grp = QGroupBox(tr("解析設定"))
        preset_layout = QVBoxLayout(preset_grp)
        self._lbl_preset_status = QLabel(
            tr("<b>一括解析の設定:</b> シングル解析の現在値")
        )
        self._lbl_preset_status.setStyleSheet(f"color: {theme.c('accent_pale')};")
        self._lbl_preset_status.setWordWrap(True)
        self._lbl_preset_status.setToolTip(
            tr("シングル解析の設定を一括解析にも使います（既定）。")
        )
        preset_layout.addWidget(self._lbl_preset_status)

        pbtn_row = QHBoxLayout()
        btn_load_preset = QPushButton(tr("ファイルから読込..."))
        btn_load_preset.setToolTip(
            tr("一括解析だけに使うJSON設定を読み込みます。\n"
               "シングル解析の設定は変更しません。")
        )
        btn_load_preset.clicked.connect(self._on_load_batch_preset)
        pbtn_row.addWidget(btn_load_preset)

        btn_sync_preset = QPushButton(tr("シングル解析と同期"))
        btn_sync_preset.setToolTip(
            tr("一括解析の設定をシングル解析の現在値に戻します。")
        )
        btn_sync_preset.clicked.connect(self._on_sync_batch_preset_with_gui)
        pbtn_row.addWidget(btn_sync_preset)
        pbtn_row.addStretch()
        preset_layout.addLayout(pbtn_row)

        layout.addWidget(preset_grp)

        # ---- Folder-selection group ----
        path_grp = QGroupBox(tr("入力・保存先"))
        # Disabled as a whole while a batch owns the job list and destinations.
        self._path_grp = path_grp
        path_layout = QVBoxLayout(path_grp)

        # Input modes: video files, sequence folders, and multipage TIFF files.
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel(tr("入力モード:")))
        self._combo_input_mode = QComboBox()
        self._combo_input_mode.addItems([
            tr("動画ファイル（AVI / MP4 / MOV / MKV）"),
            tr("TIF シーケンスフォルダ (親フォルダ → サブフォルダ各々を 1 ジョブ)"),
            tr("マルチページ TIFF (フォルダ内の .tif/.tiff 各ファイルを 1 ジョブ)"),
        ])
        self._combo_input_mode.setToolTip(
            tr("動画: 親フォルダ直下の.avi/.mp4/.mov/.mkvを1ジョブずつ解析します（8 bitで読み込みます）。\n"
            "TIF シーケンス: 親フォルダ直下のサブフォルダ（それぞれに.tif/.tiffがあるもの）を1ジョブずつ解析します。\n"
            "マルチページ TIFF: フォルダ直下の.tif/.tiffファイル（1ファイルに複数ページ）を1ジョブずつ解析します。\n"
            "単ページの.tif（連番画像の1枚）は自動で除外されます。")
        )
        self._combo_input_mode.currentIndexChanged.connect(self._on_input_mode_changed)
        mode_row.addWidget(self._combo_input_mode, stretch=1)
        path_layout.addLayout(mode_row)

        # Input video folder
        in_row = QHBoxLayout()
        self._lbl_input = QLabel(tr("動画フォルダ:"))
        in_row.addWidget(self._lbl_input)
        self._edit_input = QLineEdit()
        self._edit_input.setReadOnly(True)
        self._edit_input.setPlaceholderText(tr("動画が入っているフォルダを選択"))
        in_row.addWidget(self._edit_input, stretch=1)
        btn_in = QPushButton(tr("選択..."))
        btn_in.clicked.connect(self._pick_input_folder)
        in_row.addWidget(btn_in)
        path_layout.addLayout(in_row)

        # Project save location
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel(tr("プロジェクト保存先:")))
        self._edit_output = QLineEdit(str(save_locations.current_dir("projects")))
        out_row.addWidget(self._edit_output, stretch=1)
        btn_out = QPushButton(tr("選択..."))
        btn_out.clicked.connect(self._pick_output_folder)
        out_row.addWidget(btn_out)
        path_layout.addLayout(out_row)

        # Per-subset strain/displacement CSV save location.
        csv_row = QHBoxLayout()
        csv_row.addWidget(QLabel(tr("サブセット別 CSV 保存先:")))
        self._edit_csv = QLineEdit(str(save_locations.current_dir("csv")))
        self._edit_csv.setToolTip(
            tr("各入力のサブセット別CSVを保存します。ファイル名は重複を避けて自動調整します。\n"
               "＜出力名＞_strain.csv / _displacement.csv / _components.csv（選んだ値による）\n"
               "文字コードcp932、改行CRLF。列の定義は詳細マニュアルを参照してください。")
        )
        csv_row.addWidget(self._edit_csv, stretch=1)
        btn_csv = QPushButton(tr("選択..."))
        btn_csv.clicked.connect(self._pick_csv_folder)
        csv_row.addWidget(btn_csv)
        path_layout.addLayout(csv_row)

        # Per-subset CSV: switching it on asks which values to write, as the
        # single-analysis export does. The check box and the chosen values have
        # rows of their own: the sidebar rewraps a check box to its width, and
        # a wrapping label beside it made the two rewrap each other endlessly.
        self._chk_csv = QCheckBox(tr("サブセット別 CSV を保存"))
        self._chk_csv.setChecked(True)
        self._chk_csv.setToolTip(tr("チェックを入れるとCSVの成分を選べます。選び直すには一度外し、もう一度チェックします。"))
        self._chk_csv.clicked.connect(self._on_csv_clicked)
        path_layout.addWidget(self._chk_csv)
        self._lbl_csv_components = QLabel()
        self._lbl_csv_components.setWordWrap(True)
        self._lbl_csv_components.setStyleSheet(f"color: {theme.c('text_muted')};")
        path_layout.addWidget(self._lbl_csv_components)
        self._show_csv_components()

        # Bound the parallel job count using the hardware memory/core policy.
        par_row = QHBoxLayout()
        par_row.addWidget(QLabel(tr("並列ジョブ数:")))
        self._spin_workers = QSpinBox()
        from src.core.hardware import HardwareProfile
        _hw = HardwareProfile.detect()
        max_w = max(1, _hw.batch_job_workers())
        self._spin_workers.setRange(1, max_w)
        self._spin_workers.setValue(1)  # default: one job at a time
        self._spin_workers.setToolTip(
            tr("同時に解析する入力の数です。1では1件ずつ解析します。\n"
               "このPCでは最大{max_w}件を選べます（物理コア{phys}、メモリ{ram:.0f}GB）。\n"
               "増やすと処理が速くなる場合がありますが、使用メモリも増えます。").format(
                   phys=_hw.physical_cores, ram=_hw.ram_gb, max_w=max_w)
        )
        par_row.addWidget(self._spin_workers)
        par_row.addStretch()
        path_layout.addLayout(par_row)

        layout.addWidget(path_grp)

        # ---- Job list table ----
        table_grp = QGroupBox(tr("解析対象"))
        table_layout = QVBoxLayout(table_grp)

        self._table = QTableWidget()
        self._table.setColumnCount(len(_COLUMNS))
        # Translated at display time, per the convention of not calling tr() at module top level
        self._table.setHorizontalHeaderLabels([tr(c) for c in _COLUMNS])
        for column in (2, 3):
            self._table.horizontalHeaderItem(column).setToolTip(tr("画像番号は0から始まり、終了番号の画像は含みません。"))
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(_COL_FILE, QHeaderView.Stretch)
        for col in (_COL_FPS, _COL_START, _COL_END, _COL_STEP, _COL_TOTAL, _COL_STATUS):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        # The FPS cell is edited as a number, so text cannot replace it.
        self._fps_delegate = _FpsCellDelegate(self._table)
        self._table.setItemDelegateForColumn(_COL_FPS, self._fps_delegate)
        # File name, total frames, and status are not editable; the rest are
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setStyleSheet(
            f"QTableWidget {{ background-color: {theme.c('bg_pressed')}; color: {theme.c('text_tab')}; gridline-color: {theme.c('border')}; }}"
            f"QHeaderView::section {{ background-color: {theme.c('bg_alt')}; color: {theme.c('text_status')}; "
            "border: none; padding: 4px; }"
        )
        table_layout.addWidget(self._table)

        layout.addWidget(table_grp, stretch=1)

        # ---- Run controls ----
        run_grp = QGroupBox(tr("実行"))
        run_layout = QVBoxLayout(run_grp)

        self._btn_run = QPushButton(tr("一括解析開始"))
        self._btn_run.setObjectName("PrimaryButton")
        self._btn_run.setEnabled(False)
        self._btn_run.clicked.connect(self._toggle_batch)
        # Keep the action on its own full-width row. A changing status beside
        # it otherwise steals the button's width and repeatedly re-wraps it.
        run_layout.addWidget(self._btn_run)

        self._lbl_status = QLabel(tr("待機中"))
        self._lbl_status.setStyleSheet(f"color: {theme.c('text_muted')};")
        self._lbl_status.setWordWrap(True)
        run_layout.addWidget(self._lbl_status)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        run_layout.addWidget(self._progress)

        layout.addWidget(run_grp)

    # ---------------------------------------------------------
    # Folder selection
    # ---------------------------------------------------------

    def _on_input_mode_changed(self) -> None:
        """Update the UI hints when the input mode is switched. Discards any existing scan results."""
        if self.is_running():
            # The rows and the run/stop button belong to the running batch.
            self._combo_input_mode.blockSignals(True)
            self._combo_input_mode.setCurrentIndex(self._input_mode)
            self._combo_input_mode.blockSignals(False)
            return
        mode = self._combo_input_mode.currentIndex()
        self._input_mode = mode
        if mode == 1:
            self._lbl_input.setText(tr("親フォルダ:"))
            self._edit_input.setPlaceholderText(
                tr("親フォルダを選択 (直下に .tif/.tiff を含むサブフォルダが並んでいる)")
            )
        elif mode == 2:
            # Multipage TIFF files
            self._lbl_input.setText(tr("TIFF フォルダ:"))
            self._edit_input.setPlaceholderText(
                tr("マルチページ TIFF (.tif/.tiff) が入っているフォルダを選択")
            )
        else:
            self._lbl_input.setText(tr("動画フォルダ:"))
            self._edit_input.setPlaceholderText(tr("動画が入っているフォルダを選択"))
        # Clear existing scan results (a mode change also changes the jobs)
        self._edit_input.setText("")
        self._jobs.clear()
        self._table.setRowCount(0)
        self._btn_run.setEnabled(False)

    def _pick_input_folder(self) -> None:
        if self.is_running():
            # A rescan would replace the rows that worker signals address.
            return
        mode = self._combo_input_mode.currentIndex()
        if mode == 1:
            title = tr("親フォルダを選択 (TIF サブフォルダが並んでいる)")
        elif mode == 2:
            title = tr("マルチページ TIFF が入っているフォルダを選択")
        else:
            title = tr("動画フォルダを選択")
        folder = QFileDialog.getExistingDirectory(self, title)
        if not folder:
            return
        self._edit_input.setText(folder)
        if mode == 1:
            self._scan_tif_subfolders(folder)
        elif mode == 2:
            self._scan_multipage_tifs(folder)
        else:
            self._scan_folder(folder)

    def _pick_output_folder(self) -> None:
        self._pick_save_folder(self._edit_output, "projects", tr("プロジェクト保存先を選択"))

    def _pick_csv_folder(self) -> None:
        self._pick_save_folder(self._edit_csv, "csv", tr("サブセット別 CSV 保存先を選択"))

    def _on_csv_clicked(self, checked: bool) -> None:
        if checked and not self._choose_csv_components():
            self._chk_csv.setChecked(False)
        self._show_csv_components()

    def _csv_offer(self) -> Tuple[Tuple[str, ...], Dict[str, Any]]:
        """Return the CSV values the batch's settings offer and the dialog options.

        The rules are the single analysis's: no correlation for muDIC, and the
        incompressibility values only with engineering strain.
        """
        try:
            params = self._resolve_params()
            extra_preset = self._resolve_extra_preset() or {}
            measure = _requested_output_strain_measure(params, extra_preset)
        except Exception:
            # The run reports invalid settings; the choice only needs defaults.
            logger.exception("一括解析のCSVの選択に設定を使えません")
            params, extra_preset, measure = None, {}, STRAIN_MEASURE_ENGINEERING
        mode = (str(extra_preset.get("incompressibility_formula", "linear"))
                if extra_preset.get("incompressibility_enabled")
                and measure == STRAIN_MEASURE_ENGINEERING else None)
        correlation = getattr(params, "method", "TplMatch") != "muDIC"
        added = _incompressibility_fields(mode)
        offered = tuple(
            key for key in ResultExporter.SUBSET_ALL_COMPONENTS
            if (key != "correlation" or correlation)
            and (key not in ResultExporter.SUBSET_INCOMPRESSIBILITY_COMPONENTS or key in added))
        return offered, dict(correlation_available=correlation,
                             incompressibility_mode=mode, strain_measure=measure)

    def _choose_csv_components(self) -> bool:
        """Ask for the CSV values with the batch's own settings; False if cancelled."""
        if self._csv_options_provider is None:
            return True
        _offered, options = self._csv_offer()
        chosen = self._csv_options_provider(
            default_components=self._csv_components, **options)
        if not chosen:
            return False
        self._csv_components = tuple(chosen)
        return True

    def _show_csv_components(self) -> None:
        self._lbl_csv_components.setText(", ".join(
            tr(_SUBSET_CSV_COMPONENT_LABELS[key]) for key in self._csv_components))
        self._lbl_csv_components.setVisible(self._chk_csv.isChecked())

    def _pick_save_folder(self, edit: QLineEdit, kind: str, title: str) -> None:
        shown = edit.text().strip()
        start = shown if shown and Path(shown).is_dir() else save_locations.start_path(kind)
        folder = QFileDialog.getExistingDirectory(self, title, start)
        if folder:
            edit.setText(folder)
            save_locations.remember(kind, folder)

    def _scan_folder(self, folder: str) -> None:
        """List supported video files, read their metadata, and populate the table."""
        path = Path(folder)
        files: List[Path] = []
        for ext in _BATCH_VIDEO_EXTENSIONS:
            files.extend(path.glob(f"*{ext}"))
            files.extend(path.glob(f"*{ext.upper()}"))
        files = sorted(set(files))

        self._jobs.clear()
        self._table.setRowCount(0)

        if not files:
            QMessageBox.information(
                self, tr("情報"), tr("対象フォルダに動画ファイルが見つかりません。")
            )
            self._btn_run.setEnabled(False)
            return

        for file_path in files:
            try:
                loader = ImageLoader.from_video(str(file_path))
                meta = loader.get_video_metadata()
            except Exception as exc:
                logger.exception("メタデータ取得失敗: %s", file_path)
                meta = None

            if meta is None or meta.n_frames <= 0:
                # Skip if metadata cannot be read (still shown in the table, but with an error status)
                job = BatchJob(
                    path=file_path,
                    fps=0.0,
                    start_frame=0,
                    end_frame=0,
                    step=1,
                    n_source_frames=0,
                    status=tr("読み込み不可"),
                )
            else:
                job = BatchJob(
                    path=file_path,
                    fps=float(meta.fps) if meta.fps else 0.0,
                    start_frame=0,
                    end_frame=meta.n_frames,   # the full range is the default
                    step=1,
                    n_source_frames=meta.n_frames,
                    status=tr("待機"),
                )
            self._jobs.append(job)
            self._append_row(job)

        # Runnable if at least one job can be analyzed
        runnable = sum(1 for j in self._jobs if j.n_source_frames > 0)
        self._btn_run.setEnabled(runnable > 0)
        self._lbl_status.setText(
            tr('{v} 件検出（解析可能 {runnable} 件）').format(v=len(files), runnable=runnable)
        )

    def _scan_tif_subfolders(self, parent_folder: str) -> None:
        """Create a job for each direct subfolder containing TIFF images.

        The capture rate is not read from these images. FPS starts at zero and can
        be entered in the table.
        """
        path = Path(parent_folder)
        subfolders: List[Path] = []
        for sub in sorted(path.iterdir()):
            if not sub.is_dir():
                continue
            # Integrated preprocessing creates sibling TIF folders next to the
            # raw sequence. They are work/cache directories, not new inputs.
            if imaging.is_imaging_work_directory(sub):
                continue
            # Check whether it directly contains TIF files (not recursive)
            has_tif = False
            for entry in sub.iterdir():
                if entry.is_file() and entry.suffix.lower() in (".tif", ".tiff"):
                    has_tif = True
                    break
            if has_tif:
                subfolders.append(sub)

        self._jobs.clear()
        self._table.setRowCount(0)

        if not subfolders:
            QMessageBox.information(
                self, tr("情報"),
                tr("親フォルダ直下に TIF を含むサブフォルダが見つかりません。"),
            )
            self._btn_run.setEnabled(False)
            return

        for sub_dir in subfolders:
            try:
                loader = ImageLoader.from_folder(str(sub_dir))
                meta = loader.get_video_metadata()
            except Exception as exc:
                logger.exception("TIF サブフォルダ読込失敗: %s", sub_dir)
                meta = None

            if meta is None or meta.n_frames <= 0:
                job = BatchJob(
                    path=sub_dir, fps=0.0,
                    start_frame=0, end_frame=0, step=1,
                    n_source_frames=0, status=tr("読み込み不可"),
                )
            else:
                job = BatchJob(
                    path=sub_dir,
                    fps=0.0,                          # capture FPS is entered by the user
                    start_frame=0,
                    end_frame=meta.n_frames,
                    step=1,
                    n_source_frames=meta.n_frames,
                    status=tr("待機"),
                )
            self._jobs.append(job)
            self._append_row(job)

        runnable = sum(1 for j in self._jobs if j.n_source_frames > 0)
        self._btn_run.setEnabled(runnable > 0)
        self._lbl_status.setText(
            tr('TIF サブフォルダ {v} 件検出 (解析可能 {runnable} 件、FPS は手動入力してください)').format(v=len(subfolders), runnable=runnable)
        )

    def _scan_multipage_tifs(self, folder: str) -> None:
        """Create one job for each multipage TIFF directly inside the folder.

        Single-page files are excluded. FPS starts at zero for manual entry.
        The loader obtains the page count from TIFF headers without decoding pixels.
        """
        path = Path(folder)
        files: List[Path] = []
        for ext in (".tif", ".tiff"):
            files.extend(path.glob(f"*{ext}"))
            files.extend(path.glob(f"*{ext.upper()}"))
        files = sorted(set(files))

        self._jobs.clear()
        self._table.setRowCount(0)

        if not files:
            QMessageBox.information(
                self, tr("情報"),
                tr("対象フォルダに .tif/.tiff ファイルが見つかりません。"),
            )
            self._btn_run.setEnabled(False)
            return

        n_single = 0
        for file_path in files:
            try:
                # ImageLoader auto-detects multipage_tif from the extension in its constructor
                loader = ImageLoader.from_video(str(file_path))
                meta = loader.get_video_metadata()
            except Exception as exc:
                logger.exception("マルチページ TIFF 読込失敗: %s", file_path)
                meta = None

            if meta is not None and meta.n_frames == 1:
                # Single page = presumed to be one frame of a sequence -> not made into a job
                n_single += 1
                continue
            if meta is None or meta.n_frames <= 0:
                job = BatchJob(
                    path=file_path, fps=0.0,
                    start_frame=0, end_frame=0, step=1,
                    n_source_frames=0, status=tr("読み込み不可"),
                )
            else:
                job = BatchJob(
                    path=file_path,
                    fps=0.0,                      # capture FPS is entered by the user
                    start_frame=0,
                    end_frame=meta.n_frames,
                    step=1,
                    n_source_frames=meta.n_frames,
                    status=tr("待機"),
                )
            self._jobs.append(job)
            self._append_row(job)

        if not self._jobs:
            QMessageBox.information(
                self, tr("情報"),
                tr("マルチページ TIFF が見つかりません（単ページ .tif {v} 件は連番シーケンスと推定し除外）。\n"
                   "連番 TIF は「TIF シーケンスフォルダ」モードを使ってください。").format(v=n_single),
            )
            self._btn_run.setEnabled(False)
            return

        runnable = sum(1 for j in self._jobs if j.n_source_frames > 0)
        self._btn_run.setEnabled(runnable > 0)
        extra = (tr('、単ページ {v} 件除外').format(v=n_single) if n_single else "")
        self._lbl_status.setText(
            tr('マルチページ TIFF {v} 件検出 (解析可能 {runnable} 件、FPS は手動入力してください{extra})').format(
                v=len(self._jobs), runnable=runnable, extra=extra)
        )

    # ---------------------------------------------------------
    # Table row operations
    # ---------------------------------------------------------

    def _append_row(self, job: BatchJob) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        # File name (read-only)
        name_item = QTableWidgetItem(job.path.name)
        name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
        name_item.setToolTip(str(job.path))
        self._table.setItem(row, _COL_FILE, name_item)

        # FPS (editable)
        fps_item = QTableWidgetItem(f"{job.fps:.3f}" if job.fps else "0")
        fps_item.setTextAlignment(Qt.AlignCenter)
        self._table.setItem(row, _COL_FPS, fps_item)

        # Start/end/step (embed a QSpinBox)
        spin_start = QSpinBox()
        spin_start.setRange(0, max(job.n_source_frames, 1))
        spin_start.setValue(job.start_frame)
        self._table.setCellWidget(row, _COL_START, spin_start)

        spin_end = QSpinBox()
        spin_end.setRange(1, max(job.n_source_frames, 1))
        spin_end.setValue(max(job.end_frame, 1))
        self._table.setCellWidget(row, _COL_END, spin_end)

        spin_step = QSpinBox()
        spin_step.setRange(1, 1000)
        spin_step.setValue(job.step)
        self._table.setCellWidget(row, _COL_STEP, spin_step)

        # Total frame count (read-only)
        total_item = QTableWidgetItem(str(job.n_source_frames))
        total_item.setFlags(total_item.flags() & ~Qt.ItemIsEditable)
        total_item.setTextAlignment(Qt.AlignCenter)
        self._table.setItem(row, _COL_TOTAL, total_item)

        # Status (read-only)
        status_item = QTableWidgetItem(job.status)
        status_item.setFlags(status_item.flags() & ~Qt.ItemIsEditable)
        status_item.setTextAlignment(Qt.AlignCenter)
        self._table.setItem(row, _COL_STATUS, status_item)

    def _row_to_job(self, row: int) -> BatchJob:
        """Read the current values from a table row and rebuild a BatchJob."""
        base = self._jobs[row]
        try:
            fps = float(self._table.item(row, _COL_FPS).text())
        except (AttributeError, ValueError):
            fps = base.fps

        spin_start: QSpinBox = self._table.cellWidget(row, _COL_START)  # type: ignore[assignment]
        spin_end:   QSpinBox = self._table.cellWidget(row, _COL_END)    # type: ignore[assignment]
        spin_step:  QSpinBox = self._table.cellWidget(row, _COL_STEP)   # type: ignore[assignment]

        return BatchJob(
            path=base.path,
            fps=fps,
            start_frame=spin_start.value(),
            end_frame=spin_end.value(),
            step=spin_step.value(),
            n_source_frames=base.n_source_frames,
            status=tr("待機"),
        )

    def _set_row_status(self, row: int, text: str, color: Optional[str] = None) -> None:
        from PySide6.QtGui import QColor
        if color is None:
            color = theme.c('text_tab')
        item = self._table.item(row, _COL_STATUS)
        if item is None:
            return
        item.setText(text)
        item.setForeground(QColor(color))

    # ---------------------------------------------------------
    # Execution
    # ---------------------------------------------------------

    def is_running(self) -> bool:
        """Return whether this panel still owns an active batch generation.

        Ownership lasts through queued terminal-signal dispatch,
        even after ``QThread.isRunning()`` has become false.  This closes the
        window in which a replacement run could overwrite ``self._thread`` and
        then receive stale UI signals from the previous generation.
        """
        return self._thread is not None

    def request_stop(self) -> None:
        """Request a cooperative stop without starting a new batch."""
        thread = self._thread
        if thread is None:
            return
        if thread.isRunning():
            thread.stop()
            self._lbl_status.setText(tr("停止リクエスト中..."))
        else:
            # The worker body has returned but its identity-checked terminal
            # cleanup is still queued.  Keep ownership and do not call stop()
            # or reinterpret this click as a new start.
            self._lbl_status.setText(tr("処理中…"))

    def wait_for_finish(self, timeout_ms: int) -> bool:
        """Wait at most ``timeout_ms`` for the active batch to finish.

        ``True`` means the identity-checked GUI cleanup has already released
        ownership (or there was no batch).  If the worker exits while this call
        blocks the GUI thread, terminal signals are still pending, so the
        method returns ``False`` and lets the caller retry after event dispatch.
        """
        thread = self._thread
        if thread is None:
            return True
        if thread.isRunning():
            thread.wait(max(0, int(timeout_ms)))
        return self._thread is None

    def _toggle_batch(self) -> None:
        # The run button doubles as Stop.  Always preserve that route even if
        # another feature is reported busy while this batch is running.
        if self.is_running():
            self.request_stop()
            return

        # Do not start a batch while another feature owns shared analysis state.
        # If the optional busy callback fails, treat the state as busy.
        if self._busy_provider is not None:
            try:
                externally_busy = bool(self._busy_provider())
            except Exception:
                logger.exception("外部 busy 状態の取得に失敗")
                externally_busy = True
            if externally_busy:
                # The provider may represent analysis, optimization, export, or another task.
                message = tr("別の処理が実行中です。完了か停止後に試してください。")
                self._lbl_status.setText(message)
                QMessageBox.information(self, tr("処理中"), message)
                return

        # The bundled sample's settings (including its ROI) are for the sample
        # only.  Without a batch settings file they would silently become the
        # settings of every job, so the run is refused, not reset.
        if (self._override_preset is None
                and self._settings_from_bundled_sample()):
            message = tr(
                "現在の解析設定は同梱サンプル用です。\n"
                "［シングル解析］タブで自分の入力を開くか、"
                "［ファイルから読込...］で設定を選んでから実行してください。"
            )
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return

        # Validate shared parameters before creating jobs or output folders.
        # Report invalid settings through the GUI.
        try:
            params = self._resolve_params()
        except _BatchInputValidationError as exc:
            message = str(exc)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("解析設定エラー"), message)
            return
        except (TypeError, ValueError) as exc:
            logger.exception("一括解析の設定を解釈できません")
            # The settings were checked when they were chosen, so this is
            # about the settings, not about a file.
            QMessageBox.warning(self, tr("解析設定エラー"),
                                user_error_message(exc, context=GENERAL))
            return
        except Exception as exc:
            logger.exception("一括解析の設定を作成できません")
            QMessageBox.warning(
                self,
                tr("解析設定エラー"),
                user_error_message(exc, context=ANALYSIS),
            )
            return

        # Rebuild jobs with the current values
        jobs: List[BatchJob] = []
        for row in range(self._table.rowCount()):
            j = self._row_to_job(row)
            if j.n_source_frames <= 0:
                continue
            if j.end_frame <= j.start_frame:
                QMessageBox.warning(
                    self, tr("警告"),
                    tr('{name}: 終了フレームが開始フレーム以下です。').format(name=j.path.name)
                )
                return
            jobs.append(j)

        if not jobs:
            QMessageBox.warning(self, tr("警告"), tr("解析対象がありません。"))
            return

        output_text = self._edit_output.text().strip()
        if not output_text:
            QMessageBox.warning(self, tr("警告"), tr("解析結果の保存先を選択してください。"))
            return
        output_text = save_locations.prepare_default_text("projects", output_text)
        self._edit_output.setText(output_text)
        save_root = Path(output_text)

        # Subset CSV save location (skip CSV output if blank or switched off).
        # Values chosen under other settings that these no longer offer are dropped.
        csv_components: Tuple[str, ...] = ()
        if self._chk_csv.isChecked():
            offered, _options = self._csv_offer()
            csv_components = tuple(key for key in self._csv_components if key in offered)
            if not csv_components:
                message = tr("サブセット別 CSV に書き出せる値がありません。\n"
                             "［サブセット別 CSV を保存］をONにし直し、値を選んでください。")
                self._lbl_status.setText(message)
                QMessageBox.warning(self, tr("警告"), message)
                return
            if csv_components != self._csv_components:
                self._csv_components = csv_components
                self._show_csv_components()
        csv_root: Optional[Path] = None
        csv_text = self._edit_csv.text().strip()
        if csv_text and csv_components:
            csv_text = save_locations.prepare_default_text("csv", csv_text)
            self._edit_csv.setText(csv_text)
            csv_root = Path(csv_text)

        # If a Batch-specific Preset override is set, prefer it; otherwise use
        # the single-analysis tab's current values. The ROI likewise honors an
        # override (the single-analysis tab's ROI is the default).
        # Post-processing/incompressibility/temporal filter/scale similarly
        # come from the override or the single tab.
        try:
            ref_config = self._resolve_ref_config()
            roi = self._resolve_roi()
            extra_preset = self._resolve_extra_preset()
            batch_filter = _tfilter_params_from_preset(extra_preset)
        except _BatchInputValidationError as exc:
            message = str(exc)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return
        except Exception as exc:
            logger.exception("一括解析へ現在の設定を引き継げません")
            message = user_error_message(exc, context=ANALYSIS)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return
        if (csv_root is not None and batch_filter is not None
                and batch_filter.lowpass_on):
            fps_missing = [job.path.name for job in jobs if float(job.fps) <= 0.0]
            if fps_missing:
                names = ", ".join(fps_missing[:5])
                if len(fps_missing) > 5:
                    names += ", ..."
                message = tr(
                    "ローパスフィルタを一括CSVへ出力するには、"
                    "すべての対象に正のFPSが必要です。FPS未設定: {names}"
                ).format(names=names)
                self._lbl_status.setText(message)
                QMessageBox.warning(self, tr("FPS 未設定"), message)
                return
        try:
            _preflight_confidence_temporal_batch_jobs(
                jobs,
                extra_preset,
                ref_config,
                settings_from_file=self._override_preset is not None,
            )
        except _BatchInputValidationError as exc:
            message = str(exc)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return
        except Exception as exc:
            logger.exception("相関重み付き時系列推定の開始前確認に失敗")
            message = user_error_message(exc, context=ANALYSIS)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return
        try:
            _preflight_batch_imaging_sources(jobs, ref_config, extra_preset)
        except _BatchInputValidationError as exc:
            message = str(exc)
            self._lbl_status.setText(message)
            QMessageBox.warning(self, tr("警告"), message)
            return

        try:
            input_plans = []
            batch_pipeline_json = _batch_imaging_pipeline_json(extra_preset)
            if batch_pipeline_json is not None:
                # The processed images are float32, or uint16 with ［16 bit整数で保存］.
                output_dtype = imaging.requested_output_dtype(batch_pipeline_json)
                for job in jobs:
                    input_plans.append(plan_analysis_input(
                        source_dtype=output_dtype,
                        reference_source_dtype=(
                            output_dtype if ref_config is not None
                            and ref_config.enabled and ref_config.use_range
                            else None
                        ),
                        params=params,
                        sequence_dtypes=(output_dtype,),
                    ))
            else:
                for job in jobs:
                    loader = None
                    try:
                        loader_factory = (
                            ImageLoader.from_folder if job.path.is_dir()
                            else ImageLoader.from_video
                        )
                        loader = loader_factory(
                            str(job.path), start=job.start_frame,
                            end=job.end_frame, step=job.step,
                        )
                        input_plans.append(plan_analysis_input_for_loader(
                            loader, ref_config, params,
                        ))
                    except Exception:
                        # The actual job reports unreadable sources using its
                        # existing error handling; preflight only informs.
                        logger.exception("一括解析の入力の種類を確認できません: %s", job.path)
                    finally:
                        if loader is not None:
                            loader.close()
            notice = batch_analysis_input_notice(input_plans)
            if notice:
                QMessageBox.information(self, tr("解析入力"), notice)
        except Exception:
            logger.exception("一括解析の入力に関する開始前の知らせを準備できません")

        # Do not leave empty output folders behind when any setting or
        # start-condition check above refuses the run.
        try:
            save_root.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.exception("一括解析の保存先を作成できません: %s", save_root)
            QMessageBox.critical(
                self,
                tr("エラー"),
                user_error_message(exc, context=SAVE_FILE),
            )
            return
        if csv_root is not None:
            try:
                csv_root.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                logger.exception("CSV 保存先を作成できません: %s", csv_root)
                QMessageBox.critical(
                    self,
                    tr("エラー"),
                    user_error_message(exc, context=EXPORT),
                )
                return

        thread = BatchAnalysisThread(
            jobs, params, save_root, csv_root,
            export_strain=False,
            export_displacement=False,
            csv_components=csv_components,
            ref_config=ref_config,
            max_workers=int(self._spin_workers.value()),
            roi=roi,
            extra_preset=extra_preset,
        )
        self._thread = thread
        self._thread_terminal_summary = None
        # Released in _finalize_thread together with the ownership.
        self._path_grp.setEnabled(False)
        thread.job_started.connect(self._on_job_started)
        thread.job_progress.connect(self._on_job_progress)
        thread.job_finished.connect(self._on_job_finished)
        thread.job_warning.connect(self._on_job_warning)
        thread.job_status.connect(self._on_job_status)
        thread.job_device.connect(self._on_job_device)
        thread.job_error.connect(self._on_job_error)
        thread.execution_plan_ready.connect(self._on_execution_plan_ready)
        thread.all_finished.connect(self._on_thread_all_finished)
        thread.finished.connect(self._on_thread_finished)

        # Build a mapping from row index to the actual table row (since only
        # runnable jobs are extracted)
        self._row_map: List[int] = []
        for row in range(self._table.rowCount()):
            if self._jobs[row].n_source_frames > 0:
                self._row_map.append(row)
                self._set_row_status(row, tr("待機"))
                item = self._table.item(row, _COL_STATUS)
                if item is not None:
                    item.setToolTip("")

        self._btn_run.setText(tr("一括解析停止"))
        # Reset the progress counters
        self._completed_count = 0
        self._error_count = 0
        self._warning_count = 0
        self._job_warnings = {}
        self._job_devices = {}
        self._batch_plan_device = ""
        self._job_terminal_states = {}
        # Weight overall progress by expected frame count. Indices follow
        # the runnable job list and _row_map; this is not a time estimate.
        self._frames_per_job = [
            _expected_batch_result_count(j, ref_config) for j in jobs
        ]
        self._total_frames = sum(self._frames_per_job)
        # Keep each job's percentage so parallel progress can be combined.
        self._job_pct = {}
        # Capture this run's settings; completion releases the worker first.
        self._gmc_progress = bool(params.global_motion_comp)
        self._is_parallel = False
        self._progress.resetFormat()   # clear the frame notation left over from the previous run
        # Both serial and parallel execution report frame progress.
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        if self._gmc_progress:
            self._update_overall_progress()
        self._lbl_status.setText(tr("計算装置を確認中…"))
        self.execution_active_changed.emit(True)
        try:
            thread.start()
        except Exception as exc:
            logger.exception("一括解析スレッドを開始できません")
            if thread.isRunning():
                # If startup partially succeeded, retain ownership until the
                # normal finished signal confirms that work has stopped.
                self.request_stop()
            else:
                self._finalize_thread(thread)
                thread.deleteLater()
            QMessageBox.warning(
                self, tr("エラー"), user_error_message(exc, context=ANALYSIS),
            )

    # ---------------------------------------------------------
    # Progress-update helper
    # ---------------------------------------------------------

    def _accept_current_worker_signal(self) -> bool:
        """Reject delayed non-terminal signals from an older batch owner."""
        sender = self.sender()
        if sender is None:
            # Allow direct slot calls without a Qt signal sender.
            return True
        return bool(
            sender is self._thread
            and self._thread_terminal_summary is None
        )

    def _current_dic_frame_counts(self) -> Tuple[int, int]:
        """Read real DIC counts from the current owner, independently of phase %."""
        owner = self._thread
        expected = getattr(owner, "_expected_frames_by_job", {})
        processed = getattr(owner, "_processed_frames_by_job", {})
        counts = [max(0, int(expected.get(index, count)))
                  for index, count in enumerate(getattr(self, "_frames_per_job", []))]
        done = sum(min(max(0, int(processed.get(index, 0))), count)
                   for index, count in enumerate(counts))
        return done, sum(counts)

    def _update_overall_progress(self) -> None:
        """Show the frame-count-weighted percentage across jobs.

        frames_done = sum(frames_per_job[j] * job_pct[j] / 100)
        overall_percent = 100 * frames_done / total_frames

        This measures job progress, not elapsed time. Failed jobs also count as
        complete, so frames_done is not an exact count of successfully analyzed frames.
        """
        total_f = int(getattr(self, "_total_frames", 0))
        if total_f <= 0:
            # Use completed job counts when frame counts are unavailable.
            total = len(getattr(self, "_row_map", []))
            if total <= 0:
                return
            if self._progress.maximum() == 0:
                self._progress.setRange(0, 100)
            if getattr(self, "_gmc_progress", False):
                pct = int(sum(min(100, max(0, self._job_pct.get(index, 0)))
                              for index in range(total)) / total)
                self._progress.setValue(pct)
                done_f, count_f = self._current_dic_frame_counts()
                self._progress.setFormat(
                    tr('全体 {pct}% — DIC {done}/{total} フレーム').format(
                        pct=pct, done=done_f, total=count_f))
            else:
                self._progress.setValue(min(int(self._completed_count / total * 100), 100))
            return
        if self._progress.maximum() == 0:
            self._progress.setRange(0, 100)
        fpj = getattr(self, "_frames_per_job", [])
        jp = getattr(self, "_job_pct", {})
        frames_done = 0.0
        for i in range(len(fpj)):
            frames_done += fpj[i] * min(max(jp.get(i, 0), 0), 100) / 100.0
        pct = min(int(frames_done / total_f * 100), 100)
        self._progress.setValue(pct)
        if getattr(self, "_gmc_progress", False):
            done_f, count_f = self._current_dic_frame_counts()
        self._progress.setFormat(
            tr('全体 {pct}% — DIC {done}/{total} フレーム').format(
                pct=pct, done=done_f, total=count_f)
            if getattr(self, "_gmc_progress", False) else
            tr('全体 {pct}% — {done}/{total} フレーム').format(
                pct=pct, done=int(frames_done), total=total_f)
        )

    def _set_execution_status(self, status: str) -> None:
        device = self._batch_plan_device
        self._lbl_status.setText(
            tr("{status}（計算装置: {device}）").format(status=status, device=device)
            if device else status
        )

    @Slot(int, bool, str)
    def _on_execution_plan_ready(
        self, n_workers: int, gpu_serial: bool, reason: str,
    ) -> None:
        if not self._accept_current_worker_signal():
            return
        job_count = len(getattr(self, "_row_map", []))
        self._is_parallel = int(n_workers) >= 2 and job_count >= 2
        self._batch_plan_device = "GPU" if gpu_serial else "CPU"
        if gpu_serial:
            status = (
                tr("1件ずつ実行中 (0/{v} 完了)...").format(
                    v=job_count
                )
            )
        elif self._is_parallel:
            status = (
                tr('並列実行中（{n_workers}並列、0/{v} 完了）…').format(
                    n_workers=int(n_workers), v=job_count
                )
            )
        else:
            status = (
                tr('実行中 (0/{v} 完了)...').format(v=job_count)
            )
        self._set_execution_status(status)
        self._lbl_status.setToolTip(reason)
        logger.info("一括解析の計算装置計画: %s", reason)

    @Slot(int)
    def _on_job_started(self, job_idx: int) -> None:
        if not self._accept_current_worker_signal():
            return
        row = self._row_map[job_idx]
        state = tr("待機・処理中") if getattr(self, "_is_parallel", False) else tr("実行中")
        self._set_row_status(row, state, theme.c('accent_bright'))
        # Serial mode is sequential, so show "[X/N]"; parallel mode shows a summary instead
        if getattr(self, "_is_parallel", False):
            self._set_execution_status(
                tr('並列実行中 ({_completed_count}/{v} 完了)...').format(_completed_count=self._completed_count, v=len(self._row_map))
            )
        else:
            self._set_execution_status(
                f"[{job_idx + 1}/{len(self._row_map)}] {self._jobs[row].path.name}"
            )

    @Slot(int, int)
    def _on_job_progress(self, job_idx: int, percent: int) -> None:
        if not self._accept_current_worker_signal():
            return
        # Combine this job's percentage with progress from other jobs.
        jp = getattr(self, "_job_pct", None)
        if jp is None:
            return
        # Guard against a delayed progress update for an already-completed job
        # rewinding it from 100 back to, e.g., 99
        if jp.get(job_idx, 0) >= 100:
            return
        if getattr(self, "_is_parallel", False) and getattr(self, "_job_terminal_states", {}).get(job_idx) not in {"finished", "error", "stopped"}:
            self._set_row_status(self._row_map[job_idx], tr("実行中"), theme.c('accent_bright'))
        jp[job_idx] = (max(jp.get(job_idx, 0), min(100, max(0, int(percent))))
                       if getattr(self, "_gmc_progress", False) else int(percent))
        self._update_overall_progress()

    @Slot(int, str, str, str)
    def _on_job_device(self, job_idx, backend, reason_key, reason_text):
        if not self._accept_current_worker_signal():
            return
        self._job_devices[job_idx] = (backend, reason_key, reason_text)

    def _job_status_tooltip(self, job_idx, warning: str) -> str:
        device = self._job_devices.get(job_idx)
        if device is None:
            return warning
        backend, _reason_key, reason_text = device
        lines = [tr("計算装置: {device}").format(device="GPU" if backend == "gpu" else "CPU")]
        if backend == "cpu" and reason_text:
            lines.append(reason_text)
        if warning:
            lines.append(warning)
        return "\n".join(lines)

    @Slot(int, str)
    def _on_job_finished(self, job_idx: int, project_dir: str) -> None:
        if not self._accept_current_worker_signal():
            return
        row = self._row_map[job_idx]
        self._job_terminal_states[job_idx] = "finished"
        warning = self._job_warnings.get(job_idx, "")
        if warning:
            self._set_row_status(
                row, tr("保存完了（注意あり）"), theme.c('status_warn'))
        else:
            self._set_row_status(
                row, tr("保存完了"), theme.c('status_ok_bright'))
        item = self._table.item(row, _COL_STATUS)
        if item is not None:
            item.setToolTip(self._job_status_tooltip(job_idx, warning))
        logger.info("一括解析: %s → %s", self._jobs[row].path.name, project_dir)
        # Advance the completion count to update the progress bar in both parallel/serial mode
        self._completed_count += 1
        # Set the completed job to 100% so it is reflected in the sum
        if hasattr(self, "_job_pct"):
            self._job_pct[job_idx] = 100
        self._update_overall_progress()
        total = len(self._row_map)
        err_part = tr(' (エラー {_error_count})').format(_error_count=self._error_count) if self._error_count else ""
        self._set_execution_status(
            tr('完了 {_completed_count}/{total}{err_part}').format(_completed_count=self._completed_count, total=total, err_part=err_part)
        )

    @Slot(int, str)
    def _on_job_status(self, job_idx: int, message: str) -> None:
        """Show normal scheduling decisions without counting a job warning."""
        if not self._accept_current_worker_signal():
            return
        if self._job_terminal_states.get(job_idx) in {"finished", "error", "stopped"}:
            return
        self._set_execution_status(message)
        logger.info("一括解析の実行計画 (%s): %s", job_idx, message)

    @Slot(int, str)
    def _on_job_warning(self, job_idx: int, msg: str) -> None:
        """Keep a successful job's partial-feature failure visible to the user."""
        if not self._accept_current_worker_signal():
            return
        row = self._row_map[job_idx]
        if job_idx not in self._job_warnings:
            self._warning_count += 1
        self._job_warnings[job_idx] = str(msg)
        self._set_row_status(
            row, tr("注意: {v}").format(v=str(msg)[:30]),
            theme.c('status_warn'),
        )
        item = self._table.item(row, _COL_STATUS)
        if item is not None:
            item.setToolTip(self._job_status_tooltip(job_idx, str(msg)))

    @Slot(int, str)
    def _on_job_error(self, job_idx: int, msg: str) -> None:
        if not self._accept_current_worker_signal():
            return
        row = self._row_map[job_idx]
        message = str(msg)
        stopped = message == tr("停止されました")
        if not stopped and not isinstance(self.sender(), BatchAnalysisThread):
            # Direct calls have not passed through the worker's error formatter.
            # Convert their text to an actionable analysis error message.
            try:
                raise RuntimeError(message)
            except RuntimeError as exc:
                logger.exception("未分類の一括解析エラー文字列を安全化")
                message = user_error_message(exc, context=ANALYSIS)
        self._job_terminal_states[job_idx] = (
            "stopped" if stopped else "error"
        )
        if stopped:
            self._set_row_status(
                row, tr("停止"), theme.c('status_warn')
            )
        else:
            summary = message.splitlines()[0].strip()
            self._set_row_status(
                row,
                tr('エラー: {v}').format(v=summary[:30]),
                theme.c('status_error_bright'),
            )
            item = self._table.item(row, _COL_STATUS)
            if item is not None:
                item.setToolTip(message)
        # Count an error as "completed" too in the progress (to reflect the remaining jobs)
        self._completed_count += 1
        if not stopped:
            self._error_count += 1
        # A failed job contributes 100% completion, regardless of frames processed.
        if not stopped and hasattr(self, "_job_pct"):
            self._job_pct[job_idx] = 100
        self._update_overall_progress()
        total = len(self._row_map)
        if stopped:
            self._lbl_status.setText(tr("停止処理中…"))
        else:
            self._lbl_status.setText(
                tr('完了 {_completed_count}/{total} (エラー {_error_count})').format(_completed_count=self._completed_count, total=total, _error_count=self._error_count)
            )

    @Slot(int, int)
    def _on_thread_all_finished(self, n_success: int, n_total: int) -> None:
        """Record terminal data for the exact worker that emitted it."""
        owner = self.sender()
        if not isinstance(owner, BatchAnalysisThread):
            return
        self._record_thread_all_finished(owner, n_success, n_total)

    def _record_thread_all_finished(
        self,
        owner: BatchAnalysisThread,
        n_success: int,
        n_total: int,
    ) -> bool:
        """Identity-guard a custom terminal signal without releasing ownership."""
        if owner is not self._thread:
            return False
        self._thread_terminal_summary = (int(n_success), int(n_total))
        self._btn_run.setText(tr("処理中…"))
        self._lbl_status.setText(tr("処理中…"))
        return True

    @Slot()
    def _on_thread_finished(self) -> None:
        """Release ownership only for the exact QThread that has finished."""
        owner = self.sender()
        if not isinstance(owner, BatchAnalysisThread):
            return
        self._finalize_thread(owner)

    def _finalize_thread(self, owner: BatchAnalysisThread) -> bool:
        """Finalize one owned generation; ignore stale finished signals."""
        if owner is not self._thread:
            return False
        summary = self._thread_terminal_summary
        if summary is None:
            summary = owner._terminal_summary

        # Release ownership before displaying a modal completion message.
        # Any queued signal from this owner is stale from this point onward and
        # will be rejected by the sender-identity guard above.
        self._thread = None
        self._thread_terminal_summary = None
        self._path_grp.setEnabled(True)
        self.execution_active_changed.emit(False)

        if summary is None:
            logger.error("一括解析スレッドがterminal summaryなしで終了")
            self._btn_run.setText(tr("一括解析開始"))
            self._lbl_status.setText(tr("エラー"))
            return False

        self._on_all_finished(
            *summary,
            cancelled=bool(owner._terminal_cancelled),
            processed_frames=int(owner._terminal_processed_frames),
            total_frames=int(owner._terminal_expected_frames),
            processed_by_job=dict(owner._processed_frames_by_job),
            expected_by_job=dict(owner._expected_frames_by_job),
            display_by_job=dict(owner._display_percent_by_job),
        )
        return True

    def _on_all_finished(
        self,
        n_success: int,
        n_total: int,
        *,
        cancelled: bool = False,
        processed_frames: Optional[int] = None,
        total_frames: Optional[int] = None,
        processed_by_job: Optional[Dict[int, int]] = None,
        expected_by_job: Optional[Dict[int, int]] = None,
        display_by_job: Optional[Dict[int, int]] = None,
    ) -> None:
        """Render a terminal summary after worker ownership is released."""
        self._btn_run.setText(tr("一括解析開始"))
        if cancelled:
            self._progress.setRange(0, 100)
            done_f = max(0, int(processed_frames or 0))
            total_f = max(0, int(total_frames or 0))
            phased = bool(getattr(self, "_gmc_progress", False))
            pct = min(100, int(done_f / total_f * 100)) if total_f else 0
            if not phased:
                self._progress.setValue(pct)
            if total_f and not phased:
                self._progress.setFormat(
                    tr('全体 {pct}% — {done}/{total} フレーム').format(
                        pct=pct, done=done_f, total=total_f,
                    )
                )

            processed_map = processed_by_job or {}
            expected_map = expected_by_job or {}
            job_states = getattr(self, "_job_terminal_states", {})
            if hasattr(self, "_job_pct"):
                for index in range(len(getattr(self, "_row_map", []))):
                    expected = max(0, int(expected_map.get(index, 0)))
                    processed = min(
                        max(0, int(processed_map.get(index, 0))), expected
                    )
                    if phased:
                        # Pending queued progress must survive release of the owner.
                        # A zero-target, unstarted job must not become 100% here.
                        self._job_pct[index] = max(
                            self._job_pct.get(index, 0),
                            min(100, max(0, int((display_by_job or {}).get(index, 0)))),
                        )
                    else:
                        self._job_pct[index] = (
                            100 if expected == 0
                            else min(100, int(processed / expected * 100))
                        )
                    if job_states.get(index) not in {"finished", "error"}:
                        row = self._row_map[index]
                        self._set_row_status(
                            row, tr("停止"), theme.c('status_warn')
                        )
                        job_states[index] = "stopped"

            if phased:
                self._update_overall_progress()
                self._progress.setFormat(
                    tr('全体 {pct}% — DIC {done}/{total} フレーム').format(
                        pct=self._progress.value(), done=done_f, total=total_f))

            self._lbl_status.setText(
                tr('停止: {n_success}/{n_total} 件保存').format(
                    n_success=n_success, n_total=n_total,
                )
            )
            QMessageBox.information(
                self,
                tr("一括解析を停止しました"),
                tr(
                    '{n_success} / {n_total} 件のプロジェクトを保存しました。\n'
                    '処理済み: {done} / {total} フレーム\n保存先: {v}\n'
                    '集計されていない処理の出力が残る場合があります。保存先を確認してください。'
                ).format(
                    n_success=n_success,
                    n_total=n_total,
                    done=done_f,
                    total=total_f,
                    v=self._edit_output.text(),
                ),
            )
            return

        # Switch any remaining indeterminate state back to determinate and set 100%
        self._progress.setRange(0, 100)
        self._progress.setValue(100)
        total_f = int(getattr(self, "_total_frames", 0))
        # Finalization releases the owner before rendering this snapshot.
        # Explicit zero and a decoded range shorter than the estimate are real counts.
        done_f = max(0, int(processed_frames or 0))
        count_f = max(0, int(total_frames if total_frames is not None else total_f))
        if getattr(self, "_gmc_progress", False):
            self._progress.setFormat(
                tr('全体 {pct}% — DIC {done}/{total} フレーム').format(
                    pct=100, done=done_f, total=count_f))
        else:
            self._progress.setFormat(
                tr('全体 {pct}% — {done}/{total} フレーム').format(
                    pct=100, done=done_f, total=count_f))
        if self._warning_count:
            self._lbl_status.setText(
                tr(
                    '完了: {n_success}/{n_total} 件成功（注意 {count}件）'
                ).format(
                    n_success=n_success, n_total=n_total,
                    count=self._warning_count,
                )
            )
        else:
            self._lbl_status.setText(tr('完了: {n_success}/{n_total} 件成功').format(n_success=n_success, n_total=n_total))
        message = tr(
            '{n_success} / {n_total} 件のプロジェクトを保存しました。\n保存先: {v}'
        ).format(
            n_success=n_success, n_total=n_total, v=self._edit_output.text()
        )
        if self._warning_count:
            message += "\n\n" + tr(
                '注意事項がある結果が{count}件あります。'
                '一覧の「保存完了（注意あり）」へマウスを重ねると理由を確認できます。'
            ).format(count=self._warning_count)
        QMessageBox.information(
            self, tr("一括解析完了"),
            message,
        )
