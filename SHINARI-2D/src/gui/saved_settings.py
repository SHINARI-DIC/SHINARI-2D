"""Read saved analysis settings key by key, keeping every value that can be read.

A preset, a project or a batch settings file holds the values of the analysis
fields. ``read_saved_settings`` checks each key against the table below: a
value that cannot be read is left out (or replaced by the current value of the
field) and named in one line with the reason and the value used instead, so
that one bad value does not refuse the whole file. The whole file is refused
(``SettingsFileRejected``) only when the method, the subset size or the grid
step cannot be read, or, for a batch file, when an item without a field has a
value the analysis cannot use.

``checked_parameters`` then builds the analysis parameters. If the analysis
still refuses a value (a check added to it later), it finds that key, leaves
it out and names it, instead of the generic "could not interpret" message.

The rules of ``normalize_saved_settings`` (batch_panel) and the ranges of the
fields (SnapSpinBox and the other spin boxes of the main window) are the ones
the table follows. The module reads no widget.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.core.dic_engine import LEGACY_ICGN_INTERP_NAMES
from src.i18n import tr

logger = logging.getLogger(__name__)

# Kinds of SettingIssue.
KIND_RANGE = "range"
KIND_RULE = "rule"
KIND_UNREADABLE = "unreadable"
KIND_CHOICE = "choice"
KIND_GROUP = "group"

# Headers of settings_issue_notice.
PRESET_HEADER = "preset"
PROJECT_HEADER = "project"
# A project whose results are shown with substitute values: the notice that
# says so follows, so the header does not say the settings are kept.
PROJECT_SUBSTITUTED_HEADER = "project_substituted"

# Lines shown in one notice; the rest are counted, and every line is logged.
NOTICE_LINE_LIMIT = 10
# Characters of a saved value shown in a line.
_VALUE_TEXT_LIMIT = 20

# The upper end of the frame-range fields of the main window.
_FRAME_INDEX_MAXIMUM = 10_000_000

# Announce conditions of a field (FieldSpec.section).
_SECTION_MUDIC = "mudic"
_SECTION_REFERENCE = "reference"
_SECTION_FRAME_RANGE = "frame_range"


@dataclass(frozen=True)
class SettingIssue:
    """One saved value that could not be used as saved."""

    key: str                  # for tests and the log; never shown
    kind: str                 # "range" | "rule" | "unreadable" | "choice" | "group"
    line: str                 # the translated line shown to the user
    interprets_results: bool  # a project reads its results with this key


@dataclass(frozen=True)
class SettingsRead:
    """The result of ``read_saved_settings``.

    ``engine_preset``: types and choices checked, the linked rules applied
    (normalize_saved_settings); values outside the field ranges are kept,
    because an analysis may use them (a batch file, a project).
    ``widget_preset``: the same, then limited to the field ranges and with
    exactly three progressive radii, for the fields of the main window.
    ``typed_preset``: types and choices checked only (no rule, no range), for
    the analysis record of a project.
    ``issues``: the lines of ``engine_preset``.
    ``widget_issues``: the lines of the limits added for ``widget_preset``.
    ``widget_notice_issues``: the lines to show when ``widget_preset`` goes to
    the fields: one line per key, with the values the fields will hold.
    """

    engine_preset: Dict[str, Any]
    widget_preset: Dict[str, Any]
    typed_preset: Dict[str, Any]
    issues: Tuple[SettingIssue, ...]
    widget_issues: Tuple[SettingIssue, ...]
    widget_notice_issues: Tuple[SettingIssue, ...]


class SettingsFileRejected(ValueError):
    """The whole settings file is refused; ``guidance`` is the translated 2-line text."""

    def __init__(self, guidance: str) -> None:
        super().__init__(guidance)
        self.guidance = guidance


@dataclass(frozen=True)
class FieldSpec:
    """One saved key and the field it fills.

    ``label`` and ``group`` are the tr keys of the field label and of the group
    named before it ("" for none). ``low``/``high`` are the field range
    (``high`` None: no upper end), ``parity`` the parity the field keeps.
    ``choices`` pairs a saved value with the tr key of the choice shown.
    ``default`` is the value used downstream when the key is left out.
    ``shown`` pairs special values with the tr key the field shows for them.
    """

    key: str
    kind: str                       # "int" | "float" | "bool" | "choice"
    label: str = ""
    group: str = ""
    low: Optional[float] = None
    high: Optional[float] = None
    parity: Optional[int] = None
    choices: Tuple[Tuple[Any, str], ...] = ()
    default: Any = None
    shown: Tuple[Tuple[Any, str], ...] = ()
    section: str = ""
    core: bool = False
    interprets_results: bool = False


_RANGE_GROUP = "範囲・スケール"
_REFERENCE_GROUP = "参照フレーム"
_ROI_GROUP = "解析範囲（ROI）"
_PROGRESSIVE_GROUP = "段階的解析（研究モード）"
_TEMPORAL_GROUP = "相関重み付き時系列推定（研究モード）"
_HAMPEL = "ハンペルフィルタ（外れ値除去）"
_MEDIAN = "メディアンフィルタ（中央値）"
_MOVING_AVERAGE = "移動平均"
_LOW_PASS = "ローパスフィルタ（低域通過）"

# The table, in the order of the notice: DIC parameters, subpixel, muDIC,
# range and scale, ROI, reference, correction, incompressibility, temporal
# filter (progressive analysis and time integration follow separately).
FIELD_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec("method", "choice", "解析方法:",
              choices=(("TplMatch", "ZNCC"), ("muDIC", "muDIC"),
                       # Retired; the main window moves it to ZNCC.
                       ("OpticalFlow", "ZNCC")),
              default="TplMatch", core=True, interprets_results=True),
    FieldSpec("gpu_execution_mode", "choice", "計算装置:",
              choices=(("cpu", "CPUのみ"), ("auto", "自動"),
                       ("required", "GPU必須")),
              default="cpu"),
    FieldSpec("subset_size", "int", "サブセット:", low=9, high=201, parity=1,
              default=21, core=True, interprets_results=True),
    FieldSpec("step_size", "int", "グリッド間隔:", low=1, high=200,
              default=10, core=True, interprets_results=True),
    FieldSpec("search_range", "int", "探索範囲:", low=1, high=500, default=15),
    FieldSpec("update_reference", "bool", "逐次参照更新", default=False),
    FieldSpec("global_motion_comp", "bool", "大域動き補償", default=False),
    FieldSpec("fixed_reference_carryover", "bool", "逐次初期値更新",
              default=False),
    # Retired, without a field; an unreadable value is left out silently.
    FieldSpec("adaptive_reference", "bool", default=False),
    FieldSpec("displacement_smoothing_sigma", "float", "変位平滑 σ:",
              low=0.0, high=10.0, default=0.0),
    FieldSpec("strain_window", "int", "ひずみ計算窓 N×N:", low=1, high=15,
              default=1),
    FieldSpec("disp_reg_enabled", "bool", "変位正則化", default=False),
    # The field widens its upper end to the saved value.
    FieldSpec("disp_reg_lambda", "float", "正則化 λ:", low=0.0, default=50.0),
    FieldSpec("preprocess_static_layer", "bool", "ゴースト除去", default=False),
    FieldSpec("subpixel_method", "choice", "補間方法:",
              choices=(("parabola", "放物線"), ("gaussian", "ガウス"),
                       ("icgn", "IC-GN")),
              default="parabola"),
    FieldSpec("icgn_interp", "choice", "IC-GN 補間:",
              choices=(("bspline5", "bspline5"), ("bspline3", "bspline3")),
              default="bspline5"),
    FieldSpec("icgn_shape", "choice", "形状関数:",
              choices=(("affine", "一次"), ("quadratic", "二次")),
              default="affine"),
    FieldSpec("strain_source", "choice", "ひずみ源:",
              choices=(("grid", "格子微分"), ("icgn_affine", "IC-GN 勾配")),
              default="grid"),
    FieldSpec("n_elements_x", "int", "X 制御点数:", low=1, high=200,
              default=10, section=_SECTION_MUDIC),
    FieldSpec("n_elements_y", "int", "Y 制御点数:", low=1, high=200,
              default=10, section=_SECTION_MUDIC),
    FieldSpec("b_spline_order", "int", "B-spline 次数:", low=1, high=8,
              default=3, section=_SECTION_MUDIC),
    FieldSpec("mudic_seed", "int", "各軸の評価点数:", low=3, high=101,
              default=21, section=_SECTION_MUDIC),
    FieldSpec("mudic_tol", "float", "収束許容差:", low=1e-9, high=1e-2,
              default=1e-6, section=_SECTION_MUDIC),
    FieldSpec("mudic_max_iter", "int", "最大反復:", low=1, high=500,
              default=40, section=_SECTION_MUDIC),
    FieldSpec("frame_start", "int", "開始:", _RANGE_GROUP, low=0,
              high=_FRAME_INDEX_MAXIMUM, default=0,
              section=_SECTION_FRAME_RANGE, interprets_results=True),
    FieldSpec("frame_end", "int", "終了:", _RANGE_GROUP, low=-1,
              high=_FRAME_INDEX_MAXIMUM, default=-1, shown=((-1, "末尾まで"),),
              section=_SECTION_FRAME_RANGE),
    FieldSpec("frame_step", "int", "ステップ:", _RANGE_GROUP, low=1, high=1000,
              default=1, section=_SECTION_FRAME_RANGE,
              interprets_results=True),
    FieldSpec("fps", "float", "FPS:", low=0.0, high=1_000_000.0, default=0.0,
              shown=((0, "未設定"),), interprets_results=True),
    FieldSpec("scale_mm_per_px", "float", "スケール mm/px:", low=0.0,
              high=10000.0, default=0.0, shown=((0, "未設定"),),
              interprets_results=True),
    FieldSpec("roi_enabled", "bool", "ROI 有効化", default=False),
    FieldSpec("ref_custom_enabled", "bool", "カスタム参照を作成", default=False,
              interprets_results=True),
    FieldSpec("ref_source_mode", "choice", "ソース:",
              choices=(("same", "解析と同じ"), ("file", "別ファイル"),
                       ("folder", "別フォルダ")),
              default="same", section=_SECTION_REFERENCE),
    FieldSpec("ref_start", "int", "開始:", _REFERENCE_GROUP, low=0,
              high=_FRAME_INDEX_MAXIMUM, default=0, section=_SECTION_REFERENCE),
    FieldSpec("ref_end", "int", "終了:", _REFERENCE_GROUP, low=-1,
              high=_FRAME_INDEX_MAXIMUM, default=-1, shown=((-1, "末尾まで"),),
              section=_SECTION_REFERENCE),
    FieldSpec("ref_step", "int", "ステップ:", _REFERENCE_GROUP, low=1,
              high=1000, default=1, section=_SECTION_REFERENCE),
    FieldSpec("correction_enabled", "bool", "補正を適用", default=False),
    FieldSpec("correction_threshold", "float", "外れ値しきい値:", low=1.0,
              high=5.0, default=2.0),
    FieldSpec("correction_window", "int", "周囲の広さ:", low=1, high=8,
              default=2),
    FieldSpec("correction_degree", "choice", "多項式次数:",
              choices=((0, "0 — 局所平均"), (1, "1 — 局所平面"),
                       (2, "2 — 局所二次"), (3, "3 — 局所三次")),
              default=2),
    FieldSpec("correction_mode", "choice", "適用範囲:",
              choices=(("outliers_only", "外れ値のみ置換"),
                       ("all_points", "全点を局所フィット")),
              default="outliers_only"),
    FieldSpec("incompressibility_enabled", "bool", "非圧縮仮定モード",
              default=False),
    FieldSpec("incompressibility_formula", "choice", "計算式:",
              choices=(("linear", "線形近似"), ("finite", "有限変形式")),
              default="linear"),
    # The filter fields have no label of their own; the check names them.
    FieldSpec("tf_hampel_on", "bool", _HAMPEL, default=False),
    FieldSpec("tf_hampel_window", "int", _HAMPEL, low=3, high=99, parity=1,
              default=7),
    FieldSpec("tf_hampel_n_sigma", "float", _HAMPEL, low=0.5, high=10.0,
              default=3.0),
    FieldSpec("tf_median_on", "bool", _MEDIAN, default=False),
    FieldSpec("tf_median_window", "int", _MEDIAN, low=3, high=99, parity=1,
              default=5),
    FieldSpec("tf_ma_on", "bool", _MOVING_AVERAGE, default=False),
    FieldSpec("tf_ma_window", "int", _MOVING_AVERAGE, low=2, high=199,
              default=5),
    FieldSpec("tf_lp_on", "bool", _LOW_PASS, default=False),
    FieldSpec("tf_lp_hz", "float", _LOW_PASS, low=0.001, high=99999.0,
              default=100.0),
    FieldSpec("tf_apply_on_output", "bool", "書き出す結果にも適用",
              default=False),
)

# Progressive analysis: the keys inside "progressive_subset" and the panel
# fields. Ranges and parities are applied by normalize_saved_settings.
PROGRESSIVE_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec("enabled", "bool", "段階的解析を使用", _PROGRESSIVE_GROUP,
              default=False),
    FieldSpec("start_subset_size", "int", "開始サブセット [px]:",
              _PROGRESSIVE_GROUP, low=3, high=401, parity=1, default=33),
    FieldSpec("subset_step", "int", "縮小幅 [px]（偶数）:", _PROGRESSIVE_GROUP,
              low=2, high=100, parity=0, default=4),
    FieldSpec("refine_search_radii", "radii", "局所探索半径:",
              _PROGRESSIVE_GROUP, low=1, default=(4, 8, 12)),
)
PROGRESSIVE_RADIUS_MAXIMA: Tuple[int, ...] = (198, 199, 200)
_PROGRESSIVE_SPEC_BY_KEY = {spec.key: spec for spec in PROGRESSIVE_SPECS}

# Display-only keys: a result does not change, so a bad value is left out
# (or set to "no pin") without a line.
DISPLAY_STRING_KEYS: Tuple[str, ...] = (
    "overlay_interpolation", "overlay_follow_deformation", "draw_style",
    "overlay_colormap", "overlay_field", "strain_measure",
)
DISPLAY_KEYS: Tuple[str, ...] = DISPLAY_STRING_KEYS + (
    "subset_pins", "subset_active_pin",
)

# Keys without a field. (key, kind, choices)
HIDDEN_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec("icgn_max_iter", "int"),
    FieldSpec("icgn_conv_tol", "float"),
    FieldSpec("icgn_reject_zncc", "float"),
    FieldSpec("icgn_fallback", "choice",
              choices=(("nan", ""), ("parabola", ""))),
    FieldSpec("icgn_seed_retry", "bool"),
    FieldSpec("icgn_seed_retry_max_dev", "float"),
    # The analysis requires a finite positive value (low is exclusive here).
    FieldSpec("rematch_outlier_epsilon", "float", low=0.0),
    FieldSpec("adaptive_update_threshold", "float"),
    FieldSpec("adaptive_min_correlation", "float"),
    FieldSpec("adaptive_max_fail", "int"),
    FieldSpec("lk_max_level", "int"),
    FieldSpec("lk_max_iter", "int"),
    FieldSpec("lk_epsilon", "float"),
    FieldSpec("preprocess_blur_sigma", "float"),
    FieldSpec("preprocess_clahe", "bool"),
    FieldSpec("preprocess_clahe_clip", "float"),
    FieldSpec("preprocess_clahe_tile", "int"),
    FieldSpec("preprocess_static_layer_strength", "float"),
    FieldSpec("preprocess_static_layer_method", "choice",
              choices=(("median", ""), ("percentile", ""))),
    FieldSpec("preprocess_static_layer_k", "int"),
    FieldSpec("preprocess_static_layer_k_max", "int"),
    FieldSpec("preprocess_static_layer_lo_ratio", "float"),
    FieldSpec("preprocess_static_layer_hi_ratio", "float"),
    FieldSpec("preprocess_static_layer_detect_sigma", "float"),
    FieldSpec("n_workers", "int"),
    FieldSpec("use_gpu", "bool"),
)
HIDDEN_KEYS: Tuple[str, ...] = tuple(spec.key for spec in HIDDEN_SPECS)

# Keys checked separately (not in FIELD_SPECS) and keys passed unchanged.
SPECIAL_KEYS: Tuple[str, ...] = (
    "roi", "ref_source_path", "ref_avg_enabled", "ref_avg_n_frames",
    "ref_avg_start_offset", "progressive_subset",
    "confidence_temporal_integration", "analysis_input",
)
# Left to their own checks (imaging: apply_preset_state and its warning).
PASSED_KEYS: Tuple[str, ...] = (
    "imaging", "source_file_order", "display_view",
    "post_analysis_strain_params", "analysis_strain_measure",
    "gpu_execution_meta",
)

_SPEC_BY_KEY: Dict[str, FieldSpec] = {spec.key: spec for spec in FIELD_SPECS}
_HIDDEN_BY_KEY: Dict[str, FieldSpec] = {spec.key: spec for spec in HIDDEN_SPECS}

def _line_order() -> Dict[str, int]:
    """Order of the lines: the table, with the special groups where they belong."""

    keys: List[str] = []
    for spec in FIELD_SPECS:
        keys.append(spec.key)
        if spec.key == "roi_enabled":
            keys.append("roi")
        elif spec.key == "ref_step":
            keys.append("ref_avg_enabled")
    keys.append("progressive_subset")
    keys += ["progressive_subset." + spec.key for spec in PROGRESSIVE_SPECS]
    keys.append("confidence_temporal_integration")
    return {key: index for index, key in enumerate(keys)}


_ORDER: Dict[str, int] = _line_order()

_RESULT_KEYS = frozenset(
    spec.key for spec in FIELD_SPECS if spec.interprets_results)

_SILENT_KEYS = frozenset({"adaptive_reference"})


# ---------------------------------------------------------------------------
# Reading numbers
# ---------------------------------------------------------------------------

def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _number_from_text(value: str) -> Optional[float]:
    text = value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> Tuple[bool, int, bool]:
    """Read an integer field: (readable, value, rounded).

    Integers pass; an integral float (21.0) and a number written as text
    ("21") pass silently. A finite non-integral number is rounded half up
    and reported as rounded. NaN, infinity, true/false and anything else
    cannot be read.
    """

    if _is_bool(value):
        return False, 0, False
    if isinstance(value, Integral):
        return True, int(value), False
    number: Optional[float]
    if isinstance(value, str):
        text = value.strip()
        try:
            return True, int(text), False
        except (ValueError, OverflowError):
            number = _number_from_text(text)
    elif isinstance(value, Real):
        try:
            number = float(value)
        except (ValueError, OverflowError):
            return False, 0, False
        if not math.isfinite(number):
            return False, 0, False
    else:
        return False, 0, False
    if number is None:
        return False, 0, False
    if float(number).is_integer():
        return True, int(number), False
    return True, int(math.floor(number + 0.5)), True


def _as_float(value: Any) -> Tuple[bool, float]:
    """Read a real field: finite numbers and numbers written as text."""

    if _is_bool(value):
        return False, 0.0
    if isinstance(value, str):
        number = _number_from_text(value)
        return (number is not None), (number if number is not None else 0.0)
    if isinstance(value, Real):
        try:
            number = float(value)
        except (ValueError, OverflowError):
            return False, 0.0
        if math.isfinite(number):
            return True, number
    return False, 0.0


def _as_bool(value: Any) -> Tuple[bool, bool]:
    """Read an ON/OFF field: true/false, and 0/1 silently; not "false"."""

    if _is_bool(value):
        return True, bool(value)
    if isinstance(value, Real) and not isinstance(value, str):
        try:
            number = float(value)
        except (ValueError, OverflowError):
            return False, False
        if number in (0.0, 1.0):
            return True, number == 1.0
    return False, False


# ---------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------

def field_name_for_message(key: str) -> str:
    """Return the translated field name for a message.

    English and French drop the trailing colon (and the space before it);
    Japanese keeps the label as the field shows it.
    """

    text = tr(key)
    if text != key:
        text = text.rstrip(":  ")
    return text


def _label(spec: FieldSpec) -> str:
    field = field_name_for_message(spec.label)
    if spec.group:
        return tr("［{group}］の［{field}］").format(
            group=field_name_for_message(spec.group), field=field)
    return tr("［{field}］").format(field=field)


def _group_label(group: str) -> str:
    return tr("［{field}］").format(field=field_name_for_message(group))


def _shown_value(value: Any) -> str:
    """The saved value as written in the file, up to 20 characters."""

    if isinstance(value, str):
        text = value
    elif _is_bool(value):
        text = "true" if value else "false"
    elif isinstance(value, float) and math.isnan(value):
        text = "NaN"
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, allow_nan=True,
                              default=str)
        except (TypeError, ValueError):
            text = str(value)
    text = " ".join(text.split())
    if len(text) > _VALUE_TEXT_LIMIT:
        text = text[:_VALUE_TEXT_LIMIT] + "…"
    return text


def _number_text(value: Any) -> str:
    if isinstance(value, Integral) and not _is_bool(value):
        return str(int(value))
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return str(int(number))
    return f"{number:.6g}"


def _used_text(spec: Optional[FieldSpec], value: Any) -> str:
    """The value used, as the field shows it."""

    if spec is not None:
        for special, text in spec.shown:
            if (not _is_bool(value) and isinstance(value, Real)
                    and float(value) == float(special)):
                return tr(text)
        if spec.choices:
            for choice, text in spec.choices:
                if choice == value and not _is_bool(value):
                    return tr(text) if text else str(choice)
    if _is_bool(value):
        return "ON" if value else "OFF"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_used_text(None, item) for item in value) + "]"
    if isinstance(value, Real):
        return _number_text(value)
    return _shown_value(value)


def _issue_line(spec: Optional[FieldSpec], kind: str, raw: Any, used: Any,
                *, label: Optional[str] = None, refused: bool = False) -> str:
    text_label = label if label is not None else _label(spec)
    if kind == KIND_GROUP:
        return tr("・{label} の設定は読めないため、OFFにしました。").format(
            label=text_label)
    used_text = _used_text(spec, used)
    if kind == KIND_RANGE and spec is not None and spec.high is not None:
        return tr(
            "・{label} {value} は範囲（{low}〜{high}）の外です。{used} にしました。"
        ).format(label=text_label, value=_shown_value(raw),
                 low=_number_text(spec.low), high=_number_text(spec.high),
                 used=used_text)
    if kind in (KIND_RANGE, KIND_RULE):
        return tr(
            "・{label} {value} はこの欄に入れられません。近い値の {used} にしました。"
        ).format(label=text_label, value=_shown_value(raw), used=used_text)
    if kind == KIND_CHOICE:
        return tr(
            "・{label} の「{value}」はこの版にない選択肢です。代わりに {used} を使います。"
        ).format(label=text_label, value=_shown_value(raw), used=used_text)
    if refused:
        # The value was read, but the analysis refuses it (a grid step of 0).
        return tr(
            "・{label} の値「{value}」は解析に使えません。代わりに {used} を使います。"
        ).format(label=text_label, value=_shown_value(raw), used=used_text)
    return tr(
        "・{label} の値「{value}」は読めません。代わりに {used} を使います。"
    ).format(label=text_label, value=_shown_value(raw), used=used_text)


def _core_rejection(spec: FieldSpec, raw: Any) -> SettingsFileRejected:
    field = field_name_for_message(spec.label)
    if spec.kind == "choice" and isinstance(raw, str):
        return SettingsFileRejected(tr(
            "［{field}］の「{value}」はこの版にない選択肢のため、"
            "このプリセットは読み込みませんでした。\n"
            "新しい版で保存したプリセットは、その版で読み込んでください。"
        ).format(field=field, value=_shown_value(raw)))
    return SettingsFileRejected(tr(
        "［{field}］の値「{value}」を読めないため、このプリセットは読み込みませんでした。\n"
        "本ソフトウェアで保存し直したプリセットを選んでください。"
    ).format(field=field, value=_shown_value(raw)))


def _hidden_rejection(key: str) -> SettingsFileRejected:
    # The only line that names an item of the file: it has no field, and the
    # user wrote that name.
    return SettingsFileRejected(tr(
        "画面にない項目「{name}」に使えない値が入っているため、この設定は読み込みませんでした。\n"
        "この項目を消すか、本ソフトウェアで保存し直してから読み込んでください。"
    ).format(name=key))


def _checking_failed() -> SettingsFileRejected:
    return SettingsFileRejected(tr(
        "設定を確かめる途中で問題が起きたため、読み込みませんでした。\n"
        "［ヘルプ］メニューの［不具合報告・要望…］から、操作手順と表示内容を送ってください。"
    ))


def checking_failed_guidance() -> str:
    """The translated 2-line text of a check that failed with no reason to name."""

    return _checking_failed().guidance


def settings_issue_notice(issues: Sequence[SettingIssue],
                          header: str = PRESET_HEADER) -> str:
    """Return one notice block (header and one line per item), or "".

    ``header`` is PRESET_HEADER (a preset or a batch file), PROJECT_HEADER
    (a project, whose results keep the settings of their analysis) or
    PROJECT_SUBSTITUTED_HEADER (a project whose results are shown with
    substitute values). Ten lines at most are shown, the rest are counted;
    every line is logged.
    """

    issues = list(issues)
    if not issues:
        return ""
    for issue in issues:
        logger.info("Saved setting not used as saved (%s): %s",
                    issue.key, issue.line)
    if header == PROJECT_SUBSTITUTED_HEADER:
        title = tr(
            "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。"
        ).format(n=len(issues))
    elif header == PROJECT_HEADER:
        title = tr(
            "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。\n"
            "表示中の結果は、解析したときの設定のまま表示します。"
        ).format(n=len(issues))
    else:
        title = tr(
            "保存されていた値のうち、次の{n}項目は使えませんでした。\n"
            "項目ごとに、理由と代わりに使う値を示します。"
        ).format(n=len(issues))
    lines = [issue.line for issue in issues[:NOTICE_LINE_LIMIT]]
    rest = len(issues) - NOTICE_LINE_LIMIT
    if rest > 0:
        lines.append(tr("ほか{n}項目").format(n=rest))
    return "\n".join([title, *lines])


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Event:
    kind: str
    raw: Any
    label: Optional[str] = None   # a group label (KIND_GROUP)


def _parse(spec: FieldSpec, raw: Any) -> Tuple[bool, Any, bool]:
    """(readable, value, rounded) for one value of a field."""

    if spec.kind == "int":
        return _as_int(raw)
    if spec.kind == "float":
        ok, value = _as_float(raw)
        return ok, value, False
    if spec.kind == "bool":
        ok, value = _as_bool(raw)
        return ok, value, False
    values = [choice for choice, _text in spec.choices]
    if values and isinstance(values[0], int):
        ok, value, rounded = _as_int(raw)
        return (ok and not rounded and value in values), value, False
    return (isinstance(raw, str) and raw in values), raw, False


def _unreadable_kind(spec: FieldSpec, raw: Any) -> str:
    """An unknown choice ("lanczos", degree 5) or a value that cannot be read."""

    if spec.kind == "choice":
        values = [choice for choice, _text in spec.choices]
        if values and isinstance(values[0], int):
            ok, _value, rounded = _as_int(raw)
            if ok and not rounded:
                return KIND_CHOICE
        elif isinstance(raw, str):
            return KIND_CHOICE
    return KIND_UNREADABLE


def _temporal_off() -> Dict[str, Any]:
    from src.core.temporal_integration import ALGORITHM_VERSION, METHOD_ID

    return {
        "schema_version": 1,
        "method": METHOD_ID,
        "algorithm_version": ALGORITHM_VERSION,
        "parameters": {"enabled": False, "window_frames": None,
                       "cutoff_hz": None},
    }


def _temporal_was_on(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    params = value.get("parameters", value)
    if not isinstance(params, Mapping):
        return False
    ok, enabled = _as_bool(params.get("enabled", False))
    return ok and enabled


def _without_unknown_temporal_keys(value: Mapping[str, Any]) -> Dict[str, Any]:
    inner_keys = {"enabled", "window_frames", "cutoff_hz"}
    if "parameters" in value:
        cleaned = {key: value[key] for key in value if key in {
            "schema_version", "method", "algorithm_version", "parameters"}}
        params = cleaned.get("parameters")
        if isinstance(params, Mapping):
            cleaned["parameters"] = {
                key: params[key] for key in params if key in inner_keys}
        return cleaned
    return {key: value[key] for key in value if key in inner_keys}


class _Reader:
    def __init__(self, raw: Mapping[str, Any],
                 fallback: Optional[Mapping[str, Any]],
                 reject_core: bool, reject_hidden: bool) -> None:
        self.d: Dict[str, Any] = copy.deepcopy(dict(raw))
        self.fallback = fallback
        self.reject_core = reject_core
        self.reject_hidden = reject_hidden
        self.events: Dict[str, _Event] = {}

    def _replace(self, key: str) -> None:
        if self.fallback is not None and key in self.fallback:
            self.d[key] = copy.deepcopy(self.fallback[key])
        else:
            self.d.pop(key, None)

    def read(self) -> Dict[str, Any]:
        d = self.d
        for spec in FIELD_SPECS:
            if spec.key not in d:
                continue
            raw = d[spec.key]
            if spec.key == "icgn_interp" and (
                    raw is None or raw in LEGACY_ICGN_INTERP_NAMES):
                continue  # the retired names keep their own notice
            if spec.key == "strain_source" and raw == "displacement":
                d[spec.key] = "grid"  # the old project name
                continue
            ok, value, rounded = _parse(spec, raw)
            if ok and spec.key == "correction_threshold" and value <= 0:
                # The analysis refuses a threshold of 0 or less.
                d[spec.key] = spec.low
                self.events[spec.key] = _Event(KIND_RANGE, raw)
                continue
            if ok:
                d[spec.key] = value
                if rounded:
                    self.events[spec.key] = _Event(KIND_RULE, raw)
                continue
            if spec.core and self.reject_core:
                raise _core_rejection(spec, raw)
            if spec.key in _SILENT_KEYS:
                d.pop(spec.key, None)
                logger.info("Unreadable saved value left out: %s", spec.key)
                continue
            if spec.key == "gpu_execution_mode":
                d[spec.key] = "cpu"  # never enables the GPU by mistake
            elif spec.key == "icgn_interp" and (
                    self.fallback is None or spec.key not in self.fallback):
                # A missing key means a pre-B-spline preset; use the default.
                d[spec.key] = spec.default
            else:
                self._replace(spec.key)
            self.events[spec.key] = _Event(_unreadable_kind(spec, raw), raw)
        self._read_roi()
        self._read_reference()
        self._read_progressive()
        self._read_temporal()
        self._read_display()
        self._read_hidden()
        return d

    def _read_roi(self) -> None:
        d = self.d
        if "roi" not in d:
            return
        raw = d["roi"]
        values: List[int] = []
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            for index, item in enumerate(raw):
                ok, value, _rounded = _as_int(item)
                # x and y from 0, the width and the height from 1.
                if not ok or value < (0 if index < 2 else 1):
                    break
                values.append(value)
        if len(values) == 4:
            d["roi"] = values
            return
        if d.get("roi_enabled") is True:
            d["roi_enabled"] = False
            self.events["roi"] = _Event(KIND_GROUP, raw, _ROI_GROUP)
        else:
            logger.info("Unreadable ROI of a disabled ROI left out")
        self._replace("roi")

    def _read_reference(self) -> None:
        d = self.d
        if "ref_source_path" in d and not isinstance(d["ref_source_path"], str):
            d["ref_source_path"] = ""
        legacy = ("ref_avg_enabled", "ref_avg_n_frames", "ref_avg_start_offset")
        if not any(key in d for key in legacy):
            return
        readable = True
        if "ref_avg_enabled" in d:
            ok, value = _as_bool(d["ref_avg_enabled"])
            readable = readable and ok
            if ok:
                d["ref_avg_enabled"] = value
        for key, low in (("ref_avg_n_frames", 1), ("ref_avg_start_offset", 0)):
            if key in d:
                ok, value, rounded = _as_int(d[key])
                ok = ok and not rounded and value >= low
                readable = readable and ok
                if ok:
                    d[key] = value
        if readable:
            return
        raw = {key: d.get(key) for key in legacy if key in d}
        for key in legacy:
            d.pop(key, None)
        # Only an older file that has no current reference keys used them.
        if "ref_custom_enabled" not in d:
            self.events["ref_avg_enabled"] = _Event(
                KIND_GROUP, raw, _REFERENCE_GROUP)

    def _read_progressive(self) -> None:
        d = self.d
        key = "progressive_subset"
        if key not in d:
            return
        raw = d[key]
        fallback = (self.fallback or {}).get(key)
        fallback = fallback if isinstance(fallback, Mapping) else {}
        if not isinstance(raw, Mapping):
            self.events[key] = _Event(KIND_GROUP, raw, _PROGRESSIVE_GROUP)
            if fallback:
                d[key] = dict(copy.deepcopy(fallback), enabled=False)
            else:
                d.pop(key, None)
            return
        value: Dict[str, Any] = {}
        if "enabled" in raw:
            ok, enabled = _as_bool(raw["enabled"])
            value["enabled"] = enabled if ok else False
            if not ok:
                self.events[key] = _Event(KIND_GROUP, raw["enabled"],
                                          _PROGRESSIVE_GROUP)
        for inner in ("start_subset_size", "subset_step"):
            if inner not in raw:
                continue
            ok, number, rounded = _as_int(raw[inner])
            name = f"{key}.{inner}"
            if ok:
                value[inner] = number
                if rounded:
                    self.events[name] = _Event(KIND_RULE, raw[inner])
                continue
            if inner in fallback:
                value[inner] = fallback[inner]
            self.events[name] = _Event(KIND_UNREADABLE, raw[inner])
        if "refine_search_radii" in raw:
            radii_raw = raw["refine_search_radii"]
            radii: List[int] = []
            readable = isinstance(radii_raw, (list, tuple)) and bool(radii_raw)
            rounded_any = False
            if readable:
                for item in radii_raw:
                    ok, number, rounded = _as_int(item)
                    if not ok:
                        readable = False
                        break
                    radii.append(number)
                    rounded_any = rounded_any or rounded
            name = f"{key}.refine_search_radii"
            if readable:
                value["refine_search_radii"] = radii
                if rounded_any:
                    self.events[name] = _Event(KIND_RULE, radii_raw)
            else:
                if "refine_search_radii" in fallback:
                    value["refine_search_radii"] = list(
                        fallback["refine_search_radii"])
                self.events[name] = _Event(KIND_UNREADABLE, radii_raw)
        # Unknown keys are left out: the analysis refuses them when enabled.
        # Always the converted copy: 1 == True and 33.0 == 33 compare equal,
        # yet the analysis refuses 1 and 33.0 when progressive analysis is on.
        d[key] = value

    def _read_temporal(self) -> None:
        d = self.d
        key = "confidence_temporal_integration"
        if key not in d:
            return
        from src.gui.batch_panel import (
            _TemporalSettingsUnsetError,
            _canonical_confidence_temporal_preset_value,
        )

        raw = d[key]
        value = raw
        if isinstance(raw, Mapping):
            cleaned = _without_unknown_temporal_keys(raw)
            value = raw if cleaned == raw else cleaned
        try:
            _canonical_confidence_temporal_preset_value(
                dict(value) if isinstance(value, Mapping) else value)
        except _TemporalSettingsUnsetError:
            # ON without a window or cutoff: the fields show them unset, and
            # a batch run names what to enter.
            pass
        except (TypeError, ValueError):
            d[key] = _temporal_off()
            if _temporal_was_on(raw):
                self.events[key] = _Event(KIND_GROUP, raw, _TEMPORAL_GROUP)
            return
        d[key] = value

    def _read_display(self) -> None:
        d = self.d
        for key in DISPLAY_STRING_KEYS:
            if key in d and not isinstance(d[key], str):
                d.pop(key)
        if "subset_pins" in d:
            pins = d["subset_pins"]
            if not isinstance(pins, (list, tuple)):
                d.pop("subset_pins")
            else:
                kept = []
                for pin in pins:
                    if not isinstance(pin, (list, tuple)) or len(pin) < 2:
                        continue
                    row, col = _as_int(pin[0]), _as_int(pin[1])
                    if row[0] and col[0] and not (row[2] or col[2]):
                        kept.append([row[1], col[1]])
                d["subset_pins"] = kept
        if "subset_active_pin" in d:
            ok, value, rounded = _as_int(d["subset_active_pin"])
            d["subset_active_pin"] = value if ok and not rounded else -1
        if "analysis_input" in d and d["analysis_input"] not in (
                "native", "legacy_uint8"):
            d.pop("analysis_input")

    def _read_hidden(self) -> None:
        d = self.d
        for spec in HIDDEN_SPECS:
            if spec.key not in d:
                continue
            ok, value, rounded = _parse(spec, d[spec.key])
            if ok and spec.kind == "float" and spec.low is not None:
                ok = value > spec.low
            if ok and not rounded:
                d[spec.key] = value
                continue
            if self.reject_hidden:
                raise _hidden_rejection(spec.key)
            logger.info("Unusable value of an item without a field left out: %s",
                        spec.key)
            d.pop(spec.key)


def _announced(key: str, typed: Mapping[str, Any],
               announce_frame_range: bool) -> bool:
    if key.startswith("progressive_subset."):
        progressive = typed.get("progressive_subset")
        return (isinstance(progressive, Mapping)
                and progressive.get("enabled") is True
                and typed.get("method", "TplMatch") == "TplMatch")
    spec = _SPEC_BY_KEY.get(key)
    if spec is None:
        return True
    if spec.section == _SECTION_MUDIC:
        return typed.get("method") == "muDIC"
    if spec.section == _SECTION_REFERENCE:
        return typed.get("ref_custom_enabled") is True
    if spec.section == _SECTION_FRAME_RANGE:
        return announce_frame_range
    return True


def _spec_for(key: str) -> Optional[FieldSpec]:
    if key.startswith("progressive_subset."):
        return _PROGRESSIVE_SPEC_BY_KEY.get(key.split(".", 1)[1])
    return _SPEC_BY_KEY.get(key)


def _value_at(d: Mapping[str, Any], key: str) -> Tuple[bool, Any]:
    if key.startswith("progressive_subset."):
        progressive = d.get("progressive_subset")
        inner = key.split(".", 1)[1]
        if isinstance(progressive, Mapping) and inner in progressive:
            return True, progressive[inner]
        return False, None
    if key in d:
        return True, d[key]
    return False, None


def _make_issue(key: str, event: _Event, final: Mapping[str, Any]) -> SettingIssue:
    spec = _spec_for(key)
    if event.kind == KIND_GROUP:
        line = _issue_line(None, KIND_GROUP, event.raw,
                           None, label=_group_label(event.label or ""))
    else:
        present, used = _value_at(final, key)
        if not present:
            used = spec.default
        line = _issue_line(spec, event.kind, event.raw, used)
    return SettingIssue(key=key, kind=event.kind, line=line,
                        interprets_results=key in _RESULT_KEYS)


# Settings groups of normalize_saved_settings and their keys.
def _rule_group_of(key: str) -> Optional[str]:
    if key.startswith("progressive_subset."):
        return tr(_PROGRESSIVE_GROUP)
    if key in ("n_elements_x", "n_elements_y"):
        return tr("muDIC")
    if key == "ref_end":
        return tr(_REFERENCE_GROUP)
    if key == "frame_end":
        return tr(_RANGE_GROUP)
    return None


def _rule_changes(before: Mapping[str, Any], after: Mapping[str, Any],
                  groups: Sequence[str]) -> Dict[str, Any]:
    """Keys the linked rules changed in an announced group: key -> value before."""

    changed: Dict[str, Any] = {}
    candidates = ["n_elements_x", "n_elements_y", "ref_end", "frame_end"] + [
        "progressive_subset." + spec.key for spec in PROGRESSIVE_SPECS]
    for key in candidates:
        had, old = _value_at(before, key)
        has, new = _value_at(after, key)
        if had and has and old != new and _rule_group_of(key) in groups:
            changed[key] = old
    return changed


def _sorted(issues: Iterable[SettingIssue]) -> Tuple[SettingIssue, ...]:
    return tuple(sorted(issues, key=lambda issue: _ORDER.get(issue.key, len(_ORDER))))


def merge_issues(*groups: Iterable[SettingIssue]) -> Tuple[SettingIssue, ...]:
    """One line per key in the order of the table; a later group replaces a key."""

    merged: Dict[str, SettingIssue] = {}
    for group in groups:
        for issue in group:
            merged.pop(issue.key, None)
            merged[issue.key] = issue
    return _sorted(merged.values())


def _limit_to_fields(typed: Mapping[str, Any],
                     fallback: Optional[Mapping[str, Any]],
                     ) -> Tuple[Dict[str, Any], Dict[str, _Event]]:
    """Limit the values to the field ranges; return the copy and its events."""

    d = copy.deepcopy(dict(typed))
    events: Dict[str, _Event] = {}
    for spec in FIELD_SPECS:
        if spec.key not in d or spec.kind not in ("int", "float"):
            continue
        value = d[spec.key]
        if spec.key == "strain_window":
            # As the analysis: 0 or less is 1 and an even width the next odd
            # one, silently; only a width above the field is announced.
            if value <= 0:
                value = 1
            elif value % 2 == 0:
                value += 1
            if value > spec.high:
                events[spec.key] = _Event(KIND_RANGE, d[spec.key])
                value = int(spec.high)
            d[spec.key] = value
            continue
        if spec.key in ("frame_end", "ref_end") and value < -1:
            d[spec.key] = -1  # any negative end means "to the last frame"
            continue
        limited = value
        if spec.low is not None and limited < spec.low:
            limited = type(value)(spec.low)
        if spec.high is not None and limited > spec.high:
            limited = type(value)(spec.high)
        if limited != value:
            events[spec.key] = _Event(KIND_RANGE, value)
            d[spec.key] = limited
    progressive = d.get("progressive_subset")
    if isinstance(progressive, Mapping):
        radii = progressive.get("refine_search_radii")
        count = len(PROGRESSIVE_RADIUS_MAXIMA)
        if radii is not None and len(radii) != count:
            fixed = dict(progressive)
            fallback_value = (fallback or {}).get("progressive_subset")
            if (isinstance(fallback_value, Mapping)
                    and "refine_search_radii" in fallback_value):
                fixed["refine_search_radii"] = list(
                    fallback_value["refine_search_radii"])
            else:
                fixed.pop("refine_search_radii")
            d["progressive_subset"] = fixed
            events["progressive_subset.refine_search_radii"] = _Event(
                KIND_UNREADABLE, radii)
    return d, events


# Fields whose lower end (and upper end, when True) is also a limit of the
# analysis: a value beyond it stops a batch run, or turns the correction off
# with only a log line. Engine presets (a batch file, a project record) are
# otherwise not limited to the field ranges.
_ANALYSIS_LIMITED_FIELDS: Tuple[Tuple[str, bool], ...] = (
    ("correction_window", True),
    ("ref_start", False),
    ("ref_step", False),
)


def _limit_to_analysis(typed: Mapping[str, Any],
                       ) -> Tuple[Dict[str, Any], Dict[str, _Event]]:
    """Move the values beyond a limit of the analysis to that limit."""

    d = copy.deepcopy(dict(typed))
    events: Dict[str, _Event] = {}
    for key, with_high in _ANALYSIS_LIMITED_FIELDS:
        value = d.get(key)
        if not isinstance(value, Integral) or _is_bool(value):
            continue
        spec = _SPEC_BY_KEY[key]
        limited = max(int(value), int(spec.low))
        if with_high:
            limited = min(limited, int(spec.high))
        if limited != value:
            events[key] = _Event(KIND_RANGE, value)
            d[key] = limited
    return d, events


def read_saved_settings(
    raw: Mapping[str, Any],
    *,
    fallback: Optional[Mapping[str, Any]] = None,
    reject_core: bool = True,
    reject_hidden: bool = False,
    announce_frame_range: bool = True,
) -> SettingsRead:
    """Check saved settings key by key and keep every value that can be read.

    ``fallback`` (the main window: the current field values) replaces a value
    that cannot be read; without it the key is left out, so that the reader
    downstream uses its default. A key missing from the file is not added.
    ``reject_core=False`` (projects) never refuses the file: an unreadable
    method, subset size or grid step is left out and named like the others.
    ``reject_hidden=True`` (a batch file) refuses an item without a field
    whose value the analysis cannot use, since the batch analyses with it.
    ``announce_frame_range=False`` (a batch file, which takes its ranges from
    the job table) names no analysis-range value.

    ``engine_preset`` keeps any value the analysis accepts, beyond the field
    ranges, except the limits of _ANALYSIS_LIMITED_FIELDS, which it takes
    (named like a value beyond a field range).

    Raise ``SettingsFileRejected`` for the refusals above. The given mapping
    is not changed, and a second pass over ``engine_preset`` names nothing.
    """

    if not isinstance(raw, Mapping):
        raise TypeError("saved settings must be a mapping")
    from src.gui.batch_panel import normalize_saved_settings

    reader = _Reader(raw, fallback, reject_core, reject_hidden)
    typed = reader.read()
    events = reader.events

    def _issues_for(final: Dict[str, Any], groups: Sequence[str],
                    extra_events: Mapping[str, _Event]) -> List[SettingIssue]:
        merged: Dict[str, _Event] = {}
        for key, old in _rule_changes(typed, final, groups).items():
            merged[key] = _Event(KIND_RULE, old)
        for key, event in events.items():
            merged[key] = event
        for key, event in extra_events.items():
            previous = merged.get(key)
            if previous is not None and previous.kind in (
                    KIND_UNREADABLE, KIND_CHOICE, KIND_GROUP):
                continue
            raw_value = previous.raw if previous is not None else event.raw
            merged[key] = _Event(event.kind, raw_value, event.label)
        return [
            _make_issue(key, event, final)
            for key, event in merged.items()
            if event.kind == KIND_GROUP
            or _announced(key, typed, announce_frame_range)
        ]

    analysis_typed, analysis_events = _limit_to_analysis(typed)
    engine, groups = normalize_saved_settings(
        analysis_typed, announce_frame_range=announce_frame_range)
    issues = _sorted(_issues_for(engine, groups, analysis_events))

    limited, range_events = _limit_to_fields(typed, fallback)
    widget, widget_groups = normalize_saved_settings(
        limited, announce_frame_range=announce_frame_range)
    widget_issues = _sorted(
        _make_issue(key, event, widget)
        for key, event in range_events.items()
        if _announced(key, typed, announce_frame_range)
    )
    widget_notice = _sorted(_issues_for(widget, widget_groups, range_events))
    return SettingsRead(
        engine_preset=engine,
        widget_preset=widget,
        typed_preset=typed,
        issues=issues,
        widget_issues=widget_issues,
        widget_notice_issues=widget_notice,
    )


# ---------------------------------------------------------------------------
# The analysis check (safety net)
# ---------------------------------------------------------------------------

# Keys the analysis checks together: the control points need the degree and
# the method.
_LINKED_KEYS: Tuple[Tuple[str, ...], ...] = (
    ("method", "b_spline_order", "n_elements_x", "n_elements_y"),
)


def _probe_order(preset: Mapping[str, Any]) -> List[str]:
    keys = [key for key in _ORDER if key in preset]
    keys += [key for key in HIDDEN_KEYS if key in preset and key not in keys]
    keys += sorted(str(key) for key in preset if key not in keys)
    return keys


def _failing_keys(preset: Mapping[str, Any], build) -> Optional[Tuple[str, ...]]:
    """The first key (or linked keys) the analysis refuses on its own."""

    for key in _probe_order(preset):
        try:
            build({key: preset[key]})
        except (TypeError, ValueError, OverflowError):
            return (key,)
    for linked in _LINKED_KEYS:
        probe = {key: preset[key] for key in linked if key in preset}
        if len(probe) < 2:
            continue
        try:
            build(probe)
        except (TypeError, ValueError, OverflowError):
            return tuple(key for key in linked if key != "method" and key in probe)
    return None


def checked_parameters(
    preset: Mapping[str, Any],
    *,
    include_research_features: bool = True,
    reject_hidden: bool = False,
    fallback: Optional[Mapping[str, Any]] = None,
):
    """Build the analysis parameters of a read preset, leaving out refused keys.

    Return ``(params, checked_preset, issues)``. ``params`` is built without
    progressive analysis (``include_research_features`` is passed on), so that
    a combination it cannot run with is named when the analysis starts, not
    refused on loading; its form is checked with
    ``ProgressiveSubsetConfig.from_value``. ``checked_preset`` is the given
    preset without the refused keys (progressive analysis included).

    When the analysis refuses a value, the key is found by trying each key
    alone, left out and named; an item without a field is left out
    silently, or refused with its name when ``reject_hidden`` (a batch file).
    With ``fallback`` (the main window: the current field values), a refused
    key of a field takes its current value instead, when the analysis accepts
    that value. A refusal no single key explains raises
    ``SettingsFileRejected``.
    """

    from src.core.progressive_dic import ProgressiveSubsetConfig
    from src.gui.batch_panel import dic_parameters_from_preset

    def _build(values: Mapping[str, Any]):
        return dic_parameters_from_preset(
            dict(values), include_research_features=include_research_features)

    checked = copy.deepcopy(dict(preset))
    issues: Dict[str, SettingIssue] = {}
    saved_values: Dict[str, Any] = {}
    substituted: set = set()
    for _attempt in range(2 * len(checked) + 2):
        probe = dict(checked)
        progressive = probe.pop("progressive_subset", None)
        try:
            params = _build(probe)
        except (TypeError, ValueError, OverflowError) as exc:
            keys = _failing_keys(probe, _build)
            if not keys:
                logger.exception("Saved settings refused by no single key")
                raise _checking_failed() from exc
            for key in keys:
                raw = saved_values.setdefault(key, checked.pop(key))
                spec = _SPEC_BY_KEY.get(key)
                if spec is None or not spec.label:
                    if reject_hidden:
                        raise _hidden_rejection(key) from exc
                    logger.info("Value refused by the analysis left out: %s", key)
                    continue
                used = spec.default
                # Each key takes the current value once: a current value
                # refused again (with linked keys) is left out the next time.
                if (fallback is not None and key in fallback
                        and key not in substituted):
                    substituted.add(key)
                    try:
                        _build({key: fallback[key]})
                    except (TypeError, ValueError, OverflowError):
                        pass
                    else:
                        used = copy.deepcopy(fallback[key])
                        checked[key] = copy.deepcopy(used)
                issues[key] = SettingIssue(
                    key=key, kind=KIND_UNREADABLE,
                    line=_issue_line(spec, KIND_UNREADABLE, raw, used,
                                     refused=True),
                    interprets_results=key in _RESULT_KEYS)
            continue
        try:
            ProgressiveSubsetConfig.from_value(progressive)
        except (TypeError, ValueError):
            raw = checked.pop("progressive_subset")
            issues["progressive_subset"] = SettingIssue(
                key="progressive_subset", kind=KIND_GROUP,
                line=_issue_line(None, KIND_GROUP, raw, None,
                                 label=_group_label(_PROGRESSIVE_GROUP)),
                interprets_results=False)
        return params, checked, _sorted(issues.values())
    raise _checking_failed()


# ---------------------------------------------------------------------------
# Projects: the values their results are read with
# ---------------------------------------------------------------------------

def grid_step_from_result(result: Any, default: int = 10) -> int:
    """The grid step of a result's reference grid, rounded to whole pixels.

    The median spacing of the reference x coordinates along a row; with a
    single column, of the y coordinates along a column. ``default`` when
    neither gives a positive spacing.
    """

    for name, axis in (("ref_x", 1), ("ref_y", 0)):
        try:
            coords = np.asarray(getattr(result, name), dtype=np.float64)
        except Exception:
            continue
        if coords.ndim != 2 or coords.shape[axis] < 2:
            continue
        diffs = np.abs(np.diff(coords, axis=axis))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            step = int(round(float(np.median(diffs))))
            if step >= 1:
                return step
    return int(default)


def project_result_substitutes(results: Sequence[Any]) -> Dict[str, Any]:
    """Values for the keys a project reads its results with, when unreadable.

    The defaults of the table, except the grid step, taken from the first
    result's grid, and the method, muDIC when the results say so.
    """

    substitutes = {
        spec.key: copy.deepcopy(spec.default)
        for spec in FIELD_SPECS if spec.interprets_results
    }
    first = results[0] if results else None
    if first is not None:
        substitutes["step_size"] = grid_step_from_result(
            first, default=substitutes["step_size"])
        backend = str(getattr(first, "backend", "") or "").lower()
        if backend.startswith("mudic"):
            substitutes["method"] = "muDIC"
    return substitutes


def results_use_substitutes(issues: Iterable[SettingIssue]) -> bool:
    """Whether a value the results are read with could not be read."""

    return any(
        issue.interprets_results
        and issue.kind in (KIND_UNREADABLE, KIND_CHOICE, KIND_GROUP)
        for issue in issues
    )
