"""Modeless time-series plots for one or more selected subsets.

The main window supplies the selected points and analysis results. Completed
filter results are used when available. Editing the filter settings previews
the displayed curves; applying the filter to all results is a separate action.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.gui import save_locations, theme
from src.gui.save_notice import dismiss_save_notice, show_save_notice
from src.gui.widgets import SnapSpinBox
from src.gui.user_errors import (
    EXPORT as ERROR_EXPORT,
    OPEN_FOLDER as ERROR_OPEN_FOLDER,
    SAVE_FILE as ERROR_SAVE_FILE,
    user_error_message,
)
from src.core.dic_engine import (
    DICResult,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
    ezz_incompressible_finite,
    ezz_incompressible_linear,
    gamma_eq_incompressible,
    principal_angle_deg,
    principal_strains,
)
from src.i18n import tr
from src.core.temporal_filter import TemporalFilterParameters, apply_to_1d_series
from src.gui.plot_export import (
    FONT_FAMILIES,
    LEGEND_LOCS,
    STRAIN_UNITS,
    TimeSeriesPlotSettings,
    delete_plot_preset,
    list_plot_presets,
    load_plot_preset,
    plot_preset_name,
    load_plot_settings,
    prepare_snapshot_dir,
    rc_context,
    render_timeseries,
    save_plot_preset,
    save_plot_settings,
    unique_export_path,
)

logger = logging.getLogger(__name__)


# Axis labels and units for stored and derived result fields.
# key = DICResult attribute name / internal key, value = (Y-axis label, unit)
_FIELD_LABELS = {
    "exx":         ("Normal strain $\\varepsilon_x$",  "—"),
    "eyy":         ("Normal strain $\\varepsilon_y$",  "—"),
    "exy":         ("Shear strain $\\varepsilon_{xy}$",  "—"),
    "e1":          ("Principal strain $\\varepsilon_1$ (max)", "—"),
    "e2":          ("Principal strain $\\varepsilon_2$ (min)", "—"),
    "theta_p":     ("Principal angle $\\theta_p$",  "°"),
    "gamma_eq":    ("Equivalent shear strain $\\gamma_{eq}$ (incompressible)", "—"),
    "u":           ("Displacement $u$",    "px"),
    "v":           ("Displacement $v$",    "px"),
    # Correlation is dimensionless, but it is not a strain.  An empty unit keeps
    # it out of the strain-unit conversion used for exx/eyy/etc.
    "correlation": ("Correlation coefficient", ""),
    "ezz":         ("Out-of-plane strain $\\varepsilon_{zz}$ (incompressible, linear)",  "—"),
    "ezz_finite":  ("Out-of-plane strain $\\varepsilon_{zz}$ (incompressible, finite)",  "—"),
}

# Component names shown in the dialog. They match the short names of the main
# window's field selector (OVERLAY_LABELS and INCOMPRESSIBILITY_OVERLAY_LABELS);
# the English strings in _FIELD_LABELS are used only for plot axis labels.
_FIELD_UI_LABELS = {
    "exx": "Exx", "eyy": "Eyy", "exy": "Exy",
    "e1": "ε1", "e2": "ε2", "theta_p": "θ_p",
    "gamma_eq": "γ_eq",
    "u": "U", "v": "V",
    "correlation": "相関",
    "ezz": "ε_zz 線形", "ezz_finite": "ε_zz 有限",
}


def _field_ui_label(key: str) -> str:
    """Return the localized component name shown in the dialog."""
    return tr(_FIELD_UI_LABELS.get(key, key))


_STRAIN_FIELDS = frozenset({
    "exx", "eyy", "exy", "e1", "e2", "gamma_eq", "ezz", "ezz_finite",
})

# The principal-axis angle is not scaled as strain, but it is still derived
# from the selected strain tensor and therefore needs the same definition label.
_MEASURE_DEPENDENT_FIELDS = _STRAIN_FIELDS | frozenset({"theta_p"})


def _strain_measure_plot_label(measure: str) -> str:
    """Return the English strain-definition name used in plots."""
    if measure == STRAIN_MEASURE_GREEN_LAGRANGE:
        return "Green-Lagrange strain"
    if measure == STRAIN_MEASURE_TRUE:
        return "True strain (Hencky)"
    return "Small strain"


def _strain_measure_ui_label(measure: str) -> str:
    """Return the localized strain-definition name used in the dialog."""
    if measure == STRAIN_MEASURE_GREEN_LAGRANGE:
        return tr("Green–Lagrangeひずみ")
    if measure == STRAIN_MEASURE_TRUE:
        return tr("真ひずみ（Hencky）")
    return tr("工学ひずみ")


def _safe_float(text: str, fallback):
    try:
        value = float(text)
        return value if np.isfinite(value) else fallback
    except (TypeError, ValueError):
        return fallback


# Declarative spec for the settings panel: (section heading, [(label, settings
# attribute, kind, options)])
# kind: int/float=(lo,hi,step), bool, str (empty-field placeholder "Auto"), choice=options,
#       color, range=(min attribute, max attribute) shown as one row with 2 fields.
# strain_unit and fps are handled by the top-row controls, so they are not included here.
_SETTINGS_SPEC = [
    ("図", [
        ("幅 [cm]", "figsize_w_cm", "float", (2.0, 60.0, 0.5)),
        ("高さ [cm]", "figsize_h_cm", "float", (2.0, 60.0, 0.5)),
        ("DPI", "dpi", "int", (50, 1200, 10)),
    ]),
    ("フォント", [
        ("フォント", "font_family", "choice", FONT_FAMILIES),
        ("ラベル", "label_fontsize", "int", (4, 48, 1)),
        ("目盛り", "tick_labelsize", "int", (4, 48, 1)),
        ("タイトル", "title_fontsize", "int", (4, 48, 1)),
        ("太字", "bold", "bool", None),
    ]),
    ("軸", [
        ("横軸", "x_axis_mode", "choice", ("time", "frame")),
        ("タイトル表示", "show_title", "bool", None),
        ("タイトル", "title_text", "str", None),
        ("X軸ラベル", "xlabel", "str", None),
        ("Y軸ラベル", "ylabel", "str", None),
        ("X範囲", ("xmin", "xmax"), "range", None),
        ("Y範囲", ("ymin", "ymax"), "range", None),
        ("目盛り向き", "tick_direction", "choice", ("out", "in")),
        ("X書式", "xtick_format", "str", None),
        ("Y書式", "ytick_format", "str", None),
        ("X目盛り間隔", "xtick_step", "opt_float", None),
        ("Y目盛り間隔", "ytick_step", "opt_float", None),
        ("軸入替", "swap_axes", "bool", None),
        ("X反転", "invert_x", "bool", None),
        ("Y反転", "invert_y", "bool", None),
    ]),
    ("グリッド・線", [
        ("グリッド", "show_grid", "bool", None),
        ("線種", "grid_linestyle", "choice", ("--", "-", ":", "-.")),
        ("線色 フィルタ前", "line_color_raw", "color", None),
        ("線色 フィルタ後", "line_color_filtered", "color", None),
        ("線幅 フィルタ前", "line_width_raw", "float", (0.1, 10.0, 0.1)),
        ("線幅 フィルタ後", "line_width_filtered", "float", (0.1, 10.0, 0.1)),
    ]),
    ("凡例", [
        ("凡例", "legend_on", "bool", None),
        ("位置", "legend_loc", "choice", LEGEND_LOCS),
        ("サイズ", "legend_fontsize", "int", (4, 36, 1)),
        ("ラベル フィルタ前", "legend_label_raw", "str", None),
        ("ラベル フィルタ後", "legend_label_filtered", "str", None),
    ]),
]


# Display text for choice settings. The key is the stored (and Matplotlib)
# value, so saved settings and presets stay compatible; only the text is
# localized. Font names and line styles are shown as they are.
_CHOICE_LABELS = {
    "x_axis_mode": {"time": "時間", "frame": "フレーム番号"},
    "tick_direction": {"out": "外向き", "in": "内向き"},
    "legend_loc": {
        "best": "自動", "upper right": "右上", "upper left": "左上",
        "lower left": "左下", "lower right": "右下", "right": "右",
        "center left": "左中央", "center right": "右中央",
        "lower center": "下中央", "upper center": "上中央", "center": "中央",
    },
}


# These functions operate on one subset's strain time series. The finite
# thickness-strain path in _extract_series instead reads the DICResult property.
_DERIVED_FIELDS = {
    "e1": lambda x, y, xy: principal_strains(x, y, xy)[0],
    "e2": lambda x, y, xy: principal_strains(x, y, xy)[1],
    "theta_p": principal_angle_deg,
    "gamma_eq": gamma_eq_incompressible,
    "ezz": lambda x, y, xy: ezz_incompressible_linear(x, y),
    "ezz_finite": lambda x, y, xy: ezz_incompressible_finite(x, y),
}

# These incompressibility-based quantities are offered with engineering-strain
# results, matching the main window's field selection.
_ENGINEERING_ONLY_FIELDS = frozenset({"gamma_eq", "ezz", "ezz_finite"})


# In a series at least this long, _PREFETCH_SLOW_CHUNKS chunks of frames in a
# row whose values take longer than _PREFETCH_SLOW_FRAME_S per frame to read
# (pages read back one fault at a time, about 0.1 ms each; resident pages take
# about a microsecond) make the extraction ask Windows once for the pages of
# all remaining frames. The request itself costs 10-80 ms for 3,000 frames, so
# normally fast resident series do not trigger a request. One slow chunk alone
# does not trigger it; consecutive delays can also have other causes, such as
# another thread holding the interpreter, garbage collection, or scheduling.
_PREFETCH_MIN_FRAMES = 256
_PREFETCH_CHUNK_FRAMES = 64
_PREFETCH_SLOW_CHUNKS = 2
_PREFETCH_SLOW_FRAME_S = 50e-6
_PREFETCH_SPAN_BYTES = 256 * 1024
_PAGE_BYTES = 4096
_clock = time.perf_counter
_RESULT_FIELD_NAMES = frozenset(f.name for f in dataclasses.fields(DICResult))


def _stored_point_range(result, name: str, row: int, col: int) -> Optional[tuple]:
    """Page-aligned (start, length) of an already stored array around [row, col].

    The range covers the frame's whole array, at most _PREFETCH_SPAN_BYTES
    centred on the point, so later points of the same quantity are resident
    too. Never computes a derived property.
    """
    values = getattr(result, "_prepared_display_components", None)
    if values is not None and name in values:
        array = values[name]
    elif name in _RESULT_FIELD_NAMES:
        array = getattr(result, name, None)
    elif name in ("u", "v"):
        displacements = getattr(result, "displacements", None)
        if not isinstance(displacements, np.ndarray) or displacements.ndim != 3:
            return None
        array = displacements[..., 0 if name == "u" else 1]
    else:
        return None
    if (not isinstance(array, np.ndarray) or array.ndim != 2
            or not (0 <= row < array.shape[0] and 0 <= col < array.shape[1])):
        return None
    base = array.__array_interface__["data"][0]
    point = base + row * array.strides[0] + col * array.strides[1]
    low = base + sum(min(0, (n - 1) * s) for n, s in zip(array.shape, array.strides))
    high = (base + sum(max(0, (n - 1) * s) for n, s in zip(array.shape, array.strides))
            + array.itemsize)
    low = max(low, point - _PREFETCH_SPAN_BYTES // 2)
    high = min(high, point + _PREFETCH_SPAN_BYTES // 2)
    start = low & ~(_PAGE_BYTES - 1)
    end = (high + _PAGE_BYTES - 1) & ~(_PAGE_BYTES - 1)
    return start, end - start


def _prefetch_point_pages(results, name: str, row: int, col: int) -> bool:
    """Ask Windows to bring the memory around the point of every frame in at once.

    One request replaces one page fault per frame when the result copies are
    memory-mapped and no longer resident (about 0.5 s for 3,000 frames). The
    values are still read by the unchanged loop; this is only a hint, and any
    failure or another platform leaves extraction as it was.
    """
    if os.name != "nt" or not results:
        return False
    try:
        import ctypes
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            return False  # WIN32_MEMORY_RANGE_ENTRY below is two 64-bit words
        spans = []
        for result in results:
            span = _stored_point_range(result, name, row, col)
            if span is not None:
                spans.append(span)
        if not spans:
            return False
        ranges = np.array(spans, dtype=np.uint64).reshape(len(spans), 2)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        prefetch = kernel32.PrefetchVirtualMemory
        prefetch.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
        prefetch.restype = ctypes.c_int
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        return bool(prefetch(kernel32.GetCurrentProcess(), len(spans),
                             ranges.ctypes.data, 0))
    except Exception:
        return False


def _extract_base(results, row: int, col: int, name: str) -> Optional[np.ndarray]:
    """Extract the selected point from a 2D result component or property."""
    sample = results[0]
    from src.gui.display_cache_ui import component
    try:
        arr0 = component(sample, name)
    except AttributeError:
        return None
    if arr0 is None or getattr(arr0, "ndim", 0) != 2:
        return None
    if not (0 <= row < arr0.shape[0] and 0 <= col < arr0.shape[1]):
        return None
    out = np.empty(len(results), dtype=np.float64)
    watch = len(results) >= _PREFETCH_MIN_FRAMES
    slow_chunks = 0
    chunk_started = _clock() if watch else 0.0
    for i, r in enumerate(results):
        if watch and i and i % _PREFETCH_CHUNK_FRAMES == 0:
            now = _clock()
            if now - chunk_started > _PREFETCH_CHUNK_FRAMES * _PREFETCH_SLOW_FRAME_S:
                slow_chunks += 1
                if slow_chunks >= _PREFETCH_SLOW_CHUNKS:
                    # Pages are being read back one at a time: ask for the rest at once.
                    _prefetch_point_pages(results[i:], name, row, col)
                    watch = False
            else:
                slow_chunks = 0
            chunk_started = now
        try:
            out[i] = component(r, name)[row, col]
        except Exception:
            out[i] = np.nan
    return out


def _extract_series(
    results: List[DICResult],
    row: int,
    col: int,
    field: str,
) -> Optional[np.ndarray]:
    """Extract one subset's values across the result frames.

    Most derived fields use the point's strain series; finite thickness strain
    uses the result property based on the full in-plane deformation gradient.
    Unsupported fields or invalid initial indices return None. Unavailable
    values in later frames become NaN.
    """
    if not results:
        return None
    # Read the thickness-strain property, which uses the full in-plane
    # deformation gradient rather than only exx/eyy/exy.
    if field == "ezz_finite":
        return _extract_base(results, row, col, field)
    if field in _DERIVED_FIELDS:
        exx = _extract_base(results, row, col, "exx")
        eyy = _extract_base(results, row, col, "eyy")
        exy = _extract_base(results, row, col, "exy")
        if exx is None or eyy is None or exy is None:
            return None
        return _DERIVED_FIELDS[field](exx, eyy, exy)
    return _extract_base(results, row, col, field)


class _RcFigureCanvas(FigureCanvas):
    """Apply plot font settings during draw(), including deferred tick creation."""

    def __init__(self, figure, settings_getter, before_draw=None) -> None:
        super().__init__(figure)
        self._settings_getter = settings_getter
        self._before_draw = before_draw

    def draw(self):  # type: ignore[override]
        with rc_context(self._settings_getter()):
            if self._before_draw is not None:
                self._before_draw()
            super().draw()


class _TimeSeriesFilterDialog(QDialog):
    """Modeless filter editor with separate preview and full-result signals."""

    parameters_changed = Signal(object)
    apply_all_requested = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle(tr("時系列フィルタ"))
        self.setModal(False)
        self.setMinimumWidth(460)
        self._syncing = False
        self._dependent_widgets: list[tuple[QCheckBox, tuple[QWidget, ...]]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(7)

        info = QLabel(tr(
            "設定変更は表示中のグラフへすぐ反映されます。\n"
            "「ヒートマップ（フィルタ後）」の表示中は、全解析結果も計算し直します。"))
        info.setWordWrap(True)
        root.addWidget(info)

        self._lbl_sampling = QLabel()
        self._lbl_sampling.setStyleSheet(
            f"color: {theme.c('text_muted')}; font-size: 11px;")
        root.addWidget(self._lbl_sampling)

        filters = QVBoxLayout()
        filters.setSpacing(4)
        root.addLayout(filters)

        def _row(check: QCheckBox, *controls: QWidget) -> None:
            host = QWidget()
            layout = QHBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            layout.addWidget(check)
            for control in controls:
                layout.addWidget(control)
            layout.addStretch()
            filters.addWidget(host)
            self._dependent_widgets.append((check, tuple(controls)))
            check.toggled.connect(self._on_control_changed)
            for control in controls:
                if isinstance(control, (QSpinBox, QDoubleSpinBox)):
                    control.valueChanged.connect(self._on_control_changed)

        self._chk_hampel = QCheckBox(tr("ハンペルフィルタ（外れ値除去）"))
        self._chk_hampel.setToolTip(tr(
            "周囲の中央値から大きく外れた値を、その中央値で置き換えます。"))
        # Odd windows only: a typed even window moves to the next odd one.
        self._spin_hampel_window = SnapSpinBox(1)
        self._spin_hampel_window.setRange(3, 99)
        self._spin_hampel_window.setSuffix(tr(" 枚"))
        self._spin_hampel_sigma = QDoubleSpinBox()
        self._spin_hampel_sigma.setRange(0.5, 10.0)
        self._spin_hampel_sigma.setSingleStep(0.5)
        self._spin_hampel_sigma.setSuffix(" σ")
        self._spin_hampel_sigma.setToolTip(tr(
            "外れ値と判定する厳しさです。小さいほど多くの値を置き換えます。"))
        _row(
            self._chk_hampel,
            self._spin_hampel_window,
            self._spin_hampel_sigma,
        )

        self._chk_median = QCheckBox(tr("メディアンフィルタ（中央値）"))
        self._chk_median.setToolTip(tr(
            "各時刻の値を前後の中央値へ置き換え、短いスパイクを抑えます。"))
        self._spin_median_window = SnapSpinBox(1)
        self._spin_median_window.setRange(3, 99)
        self._spin_median_window.setSuffix(tr(" 枚"))
        _row(self._chk_median, self._spin_median_window)

        self._chk_moving_average = QCheckBox(tr("移動平均"))
        self._chk_moving_average.setToolTip(tr(
            "前後の値を平均してノイズを抑えます。急な変化も弱まります。"))
        self._spin_moving_average_window = QSpinBox()
        self._spin_moving_average_window.setRange(2, 199)
        self._spin_moving_average_window.setSuffix(tr(" 枚"))
        _row(self._chk_moving_average, self._spin_moving_average_window)

        self._chk_lowpass = QCheckBox(tr("ローパスフィルタ（低域通過）"))
        self._chk_lowpass.setToolTip(tr(
            "指定周波数より速い変化を弱めます。撮影速度の設定が必要です。"))
        self._spin_lowpass_hz = QDoubleSpinBox()
        self._spin_lowpass_hz.setRange(0.001, 99999.0)
        self._spin_lowpass_hz.setDecimals(3)
        self._spin_lowpass_hz.setSuffix(" Hz")
        _row(self._chk_lowpass, self._spin_lowpass_hz)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self._btn_apply_all = QPushButton(tr("全解析結果に適用"))
        self._btn_apply_all.setToolTip(tr(
            "プレビューは表示中の曲線を直接処理します。\n"
            "全体への適用では変位・変位勾配からひずみを再計算するため、結果が異なる場合があります。"))
        self._btn_apply_all.clicked.connect(self._emit_apply_all)
        buttons.addWidget(self._btn_apply_all)
        close_button = QPushButton(tr("閉じる"))
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        # Enter in a field only takes in the typed value. As a dialog default,
        # the first button would apply the filter to every result.
        for button in (self._btn_apply_all, close_button):
            button.setAutoDefault(False)
            button.setDefault(False)
        root.addLayout(buttons)

        self.set_parameters(TemporalFilterParameters(enabled=True))
        self.set_sampling_rate(None)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        # No button is the dialog default, so Enter in a field only takes in
        # the value; a button reached with Tab still takes Enter.
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            focused = self.focusWidget()
            if isinstance(focused, QPushButton) and focused.isEnabled():
                focused.click()
                event.accept()
                return
        super().keyPressEvent(event)

    def set_sampling_rate(
        self, fps: Optional[float], frame_step: int = 1,
    ) -> None:
        """Show the preview sampling rate: capture FPS divided by frame interval."""
        step = max(1, int(frame_step or 1))
        if fps and fps > 0 and step >= 2:
            self._lbl_sampling.setText(tr(
                "サンプリング周波数: {fps:g} Hz（撮影速度{capture:g} fps、"
                "解析のフレーム間隔{step}）"
            ).format(fps=float(fps) / step, capture=float(fps), step=step))
        elif fps and fps > 0:
            self._lbl_sampling.setText(
                tr("サンプリング周波数: {fps:g} Hz").format(fps=float(fps)))
        else:
            self._lbl_sampling.setText(tr(
                "撮影速度が未設定のため、周波数指定のフィルタはプレビューできません。"))

    def set_parameters(self, params: Optional[TemporalFilterParameters]) -> None:
        p = params or TemporalFilterParameters(enabled=True)

        def _assign(spin, value) -> None:
            # The main window echoes each edit back here. Assigning an equal
            # value would still rewrite the text the user is typing (a typed
            # "4" in an odd-only field already holds 5), so skip it.
            if spin.value() != value:
                spin.setValue(value)

        self._syncing = True
        try:
            self._chk_hampel.setChecked(bool(p.hampel_on))
            _assign(self._spin_hampel_window, int(p.hampel_window))
            _assign(self._spin_hampel_sigma, float(p.hampel_n_sigma))
            self._chk_median.setChecked(bool(p.median_on))
            _assign(self._spin_median_window, int(p.median_window))
            self._chk_moving_average.setChecked(bool(p.moving_avg_on))
            _assign(self._spin_moving_average_window, int(p.moving_avg_window))
            self._chk_lowpass.setChecked(bool(p.lowpass_on))
            _assign(self._spin_lowpass_hz, float(p.lowpass_hz))
        finally:
            self._syncing = False
        self._sync_visibility()
        self._btn_apply_all.setEnabled(self.parameters().has_active_filter())

    def parameters(self) -> TemporalFilterParameters:
        return TemporalFilterParameters(
            enabled=True,
            hampel_on=self._chk_hampel.isChecked(),
            hampel_window=int(self._spin_hampel_window.value()),
            hampel_n_sigma=float(self._spin_hampel_sigma.value()),
            median_on=self._chk_median.isChecked(),
            median_window=int(self._spin_median_window.value()),
            moving_avg_on=self._chk_moving_average.isChecked(),
            moving_avg_window=int(self._spin_moving_average_window.value()),
            lowpass_on=self._chk_lowpass.isChecked(),
            lowpass_hz=float(self._spin_lowpass_hz.value()),
        )

    def _sync_visibility(self) -> None:
        for check, controls in self._dependent_widgets:
            visible = check.isChecked()
            for control in controls:
                control.setVisible(visible)
                control.setEnabled(visible)

    def _on_control_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._sync_visibility()
        params = self.parameters()
        self._btn_apply_all.setEnabled(params.has_active_filter())
        self.parameters_changed.emit(params)

    def _emit_apply_all(self) -> None:
        params = self.parameters()
        if params.has_active_filter():
            self.apply_all_requested.emit(params)


class SubsetTimeSeriesDialog(QDialog):
    """Modeless plot of the selected subsets, with filter and export controls."""

    closed = Signal()    # Dialog-close notification (MainWindow stops watching the filter)
    # MainWindow._seek_to_abs_frame receives the source frame number, which
    # may be fractional when the user clicks between plotted frames.
    frame_selected = Signal(float)
    # Preview edits and requests to filter all results are separate signals.
    filter_preview_changed = Signal(object)
    apply_filter_to_all_requested = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        # Present the dialog as a separate window; MainWindow opens it with show().
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(tr("サブセット時系列"))
        self.resize(720, 480)

        self._results: List[DICResult] = []
        self._row: int = 0
        self._col: int = 0
        self._field: str = "exx"
        self._strain_measure: str = STRAIN_MEASURE_ENGINEERING
        self._incompressibility_fields: tuple[str, ...] = ()
        self._pending_strain_measure: Optional[str] = None
        self._fps: Optional[float] = None
        self._fps_user_overridden: bool = False
        self._frame_offset: int = 0           # Offset added to get the source frame number (= analysis start)
        self._frame_step: int = 1             # Analysis frame step (absolute number = offset + rel*step)
        self._first_rel_idx: int = 1          # Relative frame that results[0] corresponds to (standard=1 / averaged=0)
        self._filter_params: Optional[TemporalFilterParameters] = None
        # Completed filter results supplied by MainWindow. The curve preview
        # filters values directly, while full application recomputes strain
        # from filtered displacement or displacement gradients.
        self._filtered_results: Optional[List[DICResult]] = None
        # Cutoffs the main window lowered when it computed those results.
        self._filtered_lowered_cutoffs: Optional[List[Dict[str, float]]] = None
        self._filter_dialog: Optional[_TimeSeriesFilterDialog] = None
        self._show_raw: bool = True
        self._show_filtered: bool = False
        self._filter_controls_available: bool = False
        # Empty selects _row/_col; otherwise overlay the listed subsets using
        # colors shared with their image markers.
        self._subsets: List[tuple] = []          # [(row, col), ...]
        self._subset_colors: List[str] = []      # Hex color for each subset (shared with the marker)
        # Describes the supplied results, e.g. raw, corrected, or temporal DIC.
        self._base_label: str = "Raw"
        # Tracking-only results drawn when no curve box is checked; None when
        # the base already is that series or it is not ready.
        self._unprocessed_results: Optional[List[DICResult]] = None
        # Persisted plot settings edited through this dialog.
        self._plot_settings: TimeSeriesPlotSettings = load_plot_settings()

        # Source-frame cursor: vertical normally, horizontal with swapped axes.
        # MainWindow supplies _current_abs_frame; _cursor_line is a Line2D handle.
        self._current_abs_frame: Optional[float] = None
        self._cursor_line = None
        self._cursor_background = None
        self._cursor_background_key = None

        # Interactive zoom is separate from saved axis ranges and PNG/PDF output.
        # None uses the saved limits, or automatic limits where unspecified.
        self._zoom_xlim: Optional[tuple] = None
        self._zoom_ylim: Optional[tuple] = None
        self._rubber = None          # Rubber-band Rectangle while dragging
        self._drag_start = None      # (xdata, ydata) at Ctrl+press
        self._drag_last = None       # Most recent motion coordinate (guards against release outside the axes)
        # Show point markers at or below this visible-frame count. Marker size
        # decreases at higher counts in _update_markers.
        self._marker_threshold = 200

        self._setup_ui()

    # --------------------------------------------------------------
    # UI construction
    # --------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.resize(1040, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # Info label
        self._lbl_info = QLabel(tr("サブセット未選択"))
        self._lbl_info.setStyleSheet(f"color: {theme.c('accent_bright')}; font-size: 12px;")
        root.addWidget(self._lbl_info)

        # Top-row controls: field selector / Raw & Filtered / strain unit.
        top = QHBoxLayout()
        top.addWidget(QLabel(tr("成分:")))
        self._combo_field = QComboBox()
        for key in self._available_field_keys():
            self._combo_field.addItem(_field_ui_label(key), key)
        self._combo_field.currentIndexChanged.connect(self._on_field_changed)
        top.addWidget(self._combo_field)

        self._chk_raw = QCheckBox(tr("元データ"))
        self._chk_raw.setChecked(True)
        self._chk_raw.toggled.connect(self._on_toggle_raw)
        top.addWidget(self._chk_raw)

        self._chk_filtered = QCheckBox(tr("フィルタ後"))
        self._chk_filtered.setChecked(False)
        self._chk_filtered.setEnabled(False)
        self._chk_filtered.setVisible(False)
        self._chk_filtered.toggled.connect(self._on_toggle_filtered)
        top.addWidget(self._chk_filtered)

        self._lbl_unit = QLabel(tr("単位:"))
        top.addWidget(self._lbl_unit)
        self._combo_unit = QComboBox()
        self._combo_unit.addItems(list(STRAIN_UNITS))
        if self._plot_settings.strain_unit in STRAIN_UNITS:
            self._combo_unit.setCurrentText(self._plot_settings.strain_unit)
        self._combo_unit.currentTextChanged.connect(self._on_unit_changed)
        top.addWidget(self._combo_unit)

        top.addWidget(QLabel(tr("撮影速度:")))
        self._spin_fps = QDoubleSpinBox()
        self._spin_fps.setRange(0.0, 1_000_000.0)
        self._spin_fps.setDecimals(2)
        self._spin_fps.setSuffix(" fps")
        self._spin_fps.setSpecialValueText("—")   # 0 = unknown (x-axis falls back to frame number)
        self._spin_fps.setMaximumWidth(130)
        self._spin_fps.valueChanged.connect(self._on_fps_changed)
        top.addWidget(self._spin_fps)
        top.addStretch()
        root.addLayout(top)

        # Keep actions on their own compact row so field/filter labels do not
        # force the graph window wider than an 820-pixel workspace.
        actions = QHBoxLayout()
        self._btn_reset_view_range = QPushButton(tr("表示範囲を戻す"))
        self._btn_reset_view_range.setToolTip(tr(
            "拡大縮小を解除し、出力設定のX/Y範囲に戻します。範囲が未指定の場合は自動表示になります。"))
        self._btn_reset_view_range.clicked.connect(self._reset_zoom)
        actions.addWidget(self._btn_reset_view_range)
        self._btn_timeseries_filter = QPushButton(tr("時系列フィルタ…"))
        self._btn_timeseries_filter.setToolTip(tr(
            "表示中のグラフで設定を試せます。\n"
            "全解析結果への適用は設定画面内のボタンで実行します。"))
        self._btn_timeseries_filter.clicked.connect(self._show_filter_dialog)
        actions.addWidget(self._btn_timeseries_filter)
        actions.addStretch()
        root.addLayout(actions)
        self._sync_unit_visibility()

        # Main area: fitted plot preview and output settings.
        main = QHBoxLayout()
        self._preview_dpi = max(72, int(self.logicalDpiX()) or 96)
        self._figure = Figure(tight_layout=True)
        self._canvas = _RcFigureCanvas(
            self._figure, lambda: self._plot_settings, self._prepare_cursor_draw)
        self._canvas.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._ax = self._figure.add_subplot(111)
        # A plain click selects a source frame; Ctrl-click starts rectangle zoom.
        # Mouse events for rectangle zoom (Ctrl+drag) / wheel zoom.
        self._canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self._canvas.mpl_connect("button_release_event", self._on_canvas_release)
        self._canvas.mpl_connect("scroll_event", self._on_canvas_scroll)
        self._canvas.mpl_connect("draw_event", self._on_cursor_canvas_drawn)
        self._canvas.mpl_connect("resize_event", self._invalidate_cursor_background)
        self._canvas.setToolTip(
            tr("Ctrl+ドラッグで矩形ズーム、ホイールで拡大縮小、左クリックで表示画像を切り替えます。\n"
               "ダブルクリックかEscでズーム解除。ズームしていないときのEscは画面を閉じます。"))
        self._canvas_scroll = QScrollArea()
        self._canvas_scroll.setWidgetResizable(False)
        self._canvas_scroll.setAlignment(Qt.AlignCenter)
        # Fit the preview to this viewport; export uses the configured figure size.
        self._canvas_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._canvas_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._canvas_scroll.setWidget(self._canvas)
        main.addWidget(self._canvas_scroll, stretch=1)
        main.addWidget(self._build_settings_panel(), stretch=0)
        root.addLayout(main, stretch=1)
        self._apply_figure_size()

        self._preview_fit_timer = QTimer(self)
        self._preview_fit_timer.setSingleShot(True)
        self._preview_fit_timer.timeout.connect(self._fit_preview_to_viewport)

        # Bottom row: filter status + export buttons
        # PNG uses the image output folder and an automatic filename.
        # Save as selects the destination and also supports PDF.
        bottom = QHBoxLayout()
        self._lbl_filter_state = QLabel(tr("時系列フィルタ: OFF"))
        self._lbl_filter_state.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        self._lbl_filter_state.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred)
        bottom.addWidget(self._lbl_filter_state)
        bottom.addStretch()
        self._btn_open_dir = QPushButton(tr("保存先を開く"))
        self._btn_open_dir.setToolTip(
            tr("画像保存先フォルダを開きます。\n"
               "保存先はメイン画面の「出力 / 保存」で変更できます。"))
        self._btn_open_dir.clicked.connect(self._open_snapshot_dir)
        bottom.addWidget(self._btn_open_dir)
        self._btn_export = QPushButton(tr("PNG 出力（表示中）"))
        self._btn_export.setToolTip(
            tr("表示中の成分を画像保存先フォルダへ保存します。ファイル名が重複する場合は連番を付けます。"))
        self._btn_export.clicked.connect(self._on_export_current)
        bottom.addWidget(self._btn_export)
        self._btn_export_batch = QPushButton(tr("一括 PNG 出力（成分選択）"))
        self._btn_export_batch.setToolTip(
            tr("選択した複数成分を画像保存先フォルダへまとめて保存。"))
        self._btn_export_batch.clicked.connect(self._on_export_batch)
        bottom.addWidget(self._btn_export_batch)
        self._btn_export_as = QPushButton(tr("名前を付けて保存…"))
        self._btn_export_as.setToolTip(
            tr("保存先・ファイル名をダイアログで指定して保存（PDF もこちら）。"))
        self._btn_export_as.clicked.connect(self._on_export_save_as)
        bottom.addWidget(self._btn_export_as)
        root.addLayout(bottom)

        # Persist settings changes with debounced saving (avoids excessive I/O during
        # continuous adjustment)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(500)
        self._save_timer.timeout.connect(self._save_plot_settings_safely)

    def _save_plot_settings_safely(self) -> None:
        """Persist plot settings without exposing a Qt-slot exception to users."""
        try:
            save_plot_settings(self._plot_settings)
        except Exception as exc:
            logger.exception("Failed to save time-series plot settings")
            self._lbl_info.setText(
                user_error_message(exc, context=ERROR_SAVE_FILE)
            )

    # --------------------------------------------------------------
    # Output settings panel
    # --------------------------------------------------------------

    def _build_settings_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(250)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self._build_settings_container())
        self._settings_scroll = scroll
        return scroll

    def _build_settings_container(self) -> QWidget:
        """Build settings controls, recreated when a preset is applied."""
        container = QWidget()
        self._plot_option_rows = {}
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(8)
        vbox.addWidget(self._build_style_preset_group())
        for section_title, entries in _SETTINGS_SPEC:
            grp = QGroupBox(tr(section_title))
            form = QFormLayout(grp)
            form.setLabelAlignment(Qt.AlignLeft)
            form.setRowWrapPolicy(QFormLayout.WrapAllRows)
            for label, attr, kind, opts in entries:
                widget = self._make_setting_widget(attr, kind, opts)
                form.addRow(tr(label), widget)
                if attr in ("grid_linestyle", "legend_loc"):
                    self._plot_option_rows[attr] = (form, widget)
            vbox.addWidget(grp)
        vbox.addStretch()
        self._sync_plot_option_visibility()
        return container

    # --------------------------------------------------------------
    # Output style presets (named, in the Presets folder)
    # --------------------------------------------------------------
    # Save the whole set of output settings (font, figure size, DPI, etc.) under a
    # name so the user doesn't have to re-select them for every export. Saved to the
    # Presets folder of User_Analysis_Output (no file dialog). Selecting from the
    # combo applies it immediately.

    def _build_style_preset_group(self) -> QGroupBox:
        grp = QGroupBox(tr("出力スタイルプリセット"))
        v = QVBoxLayout(grp)
        self._combo_style_preset = QComboBox()
        self._combo_style_preset.setToolTip(
            tr("保存済みの出力設定一式（フォント・図サイズ・DPI 等）。選ぶと即適用。\n"
            "保存先: User_Analysis_Output の Presets（名前.plot_style.json）")
        )
        self._reload_style_presets()
        self._combo_style_preset.activated.connect(self._on_style_preset_selected)
        v.addWidget(self._combo_style_preset)
        row = QHBoxLayout()
        btn_save = QPushButton(tr("名前を付けて保存"))
        btn_save.setToolTip(tr("現在の出力設定一式をプリセットとして保存する。"))
        btn_save.clicked.connect(self._on_style_preset_save)
        row.addWidget(btn_save)
        btn_del = QPushButton(tr("削除"))
        btn_del.setToolTip(tr("選択中のプリセットを削除する。"))
        btn_del.clicked.connect(self._on_style_preset_delete)
        row.addWidget(btn_del)
        v.addLayout(row)
        return grp

    def _reload_style_presets(self, select: Optional[str] = None) -> None:
        """Reload the preset list into the combo (first entry is an unselected placeholder)."""
        combo = self._combo_style_preset
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(tr("（プリセットを選択）"), None)
        for name in list_plot_presets():
            combo.addItem(name, name)
        if select:
            idx = combo.findData(select)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _on_style_preset_selected(self, _idx: int) -> None:
        name = self._combo_style_preset.currentData()
        if not name:
            return
        s = load_plot_preset(str(name))
        if s is None:
            QMessageBox.warning(
                self, tr("読込失敗"),
                tr('プリセット "{name}" を読み込めませんでした。').format(name=name))
            self._reload_style_presets()
            return
        self._apply_plot_settings_object(s)
        self._lbl_info.setText(
            tr('出力スタイル "{name}" を適用しました').format(name=name))

    def _on_style_preset_save(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        current = self._combo_style_preset.currentData() or ""
        name, ok = QInputDialog.getText(
            self, tr("出力スタイルプリセットを保存"),
            tr("プリセット名（例: 論文用 / スライド用）:"), text=str(current))
        if not ok or not name.strip():
            return

        def confirm_overwrite(path: Path) -> bool:
            return QMessageBox.question(
                self, tr("上書き確認"), tr("{path} を上書きしますか？").format(path=str(path)),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) == QMessageBox.Yes

        try:
            path = save_plot_preset(name, self._plot_settings, confirm_overwrite=confirm_overwrite)
        except Exception as exc:
            logger.exception("Failed to save time-series plot preset")
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力失敗"),
                user_error_message(exc, context=ERROR_SAVE_FILE),
            )
            return
        if path is None:
            return
        self._reload_style_presets(select=plot_preset_name(path))
        self._lbl_info.setText(
            tr('出力スタイルを保存しました: {path}').format(path=path))

    def _on_style_preset_delete(self) -> None:
        name = self._combo_style_preset.currentData()
        if not name:
            return
        if QMessageBox.question(
            self, tr("削除"),
            tr('プリセット "{name}" を削除しますか？').format(name=name),
        ) != QMessageBox.Yes:
            return
        if not delete_plot_preset(str(name)):
            QMessageBox.warning(
                self, tr("削除失敗"),
                tr('プリセット "{name}" を削除できませんでした。').format(name=name))
        self._reload_style_presets()

    def _apply_plot_settings_object(self, s: TimeSeriesPlotSettings) -> None:
        """Replace plot settings and refresh the controls and fitted preview."""
        keep = self._combo_style_preset.currentData()
        self._plot_settings = s
        # Recreate the controls from the replacement settings object.
        self._settings_scroll.setWidget(self._build_settings_container())
        self._reload_style_presets(select=keep)
        # The unit combo in the top row is also part of the settings
        if s.strain_unit in STRAIN_UNITS:
            self._combo_unit.blockSignals(True)
            self._combo_unit.setCurrentText(s.strain_unit)
            self._combo_unit.blockSignals(False)
        self._apply_figure_size()
        self._redraw()
        self._save_timer.start()   # Also persist as the "current settings"

    def _sync_plot_option_visibility(self) -> None:
        """Keep inactive grid/legend choices out of the form without resetting style."""
        rows = getattr(self, "_plot_option_rows", {})
        for attr, visible in (
            ("grid_linestyle", self._plot_settings.show_grid),
            ("legend_loc", self._plot_settings.legend_on),
        ):
            row = rows.get(attr)
            if row is not None:
                form, widget = row
                form.setRowVisible(widget, bool(visible))

    def _make_setting_widget(self, attr, kind: str, opts) -> QWidget:
        if kind == "range":
            return self._make_range_widget(attr)
        cur = getattr(self._plot_settings, attr)
        if kind == "int":
            w = QSpinBox()
            lo, hi, step = opts
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setValue(int(cur))
            w.setMaximumWidth(95)
            w.valueChanged.connect(lambda v, a=attr: self._on_setting_changed(a, int(v)))
        elif kind == "float":
            w = QDoubleSpinBox()
            lo, hi, step = opts
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(2)
            w.setValue(float(cur))
            w.setMaximumWidth(95)
            w.valueChanged.connect(lambda v, a=attr: self._on_setting_changed(a, float(v)))
        elif kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(cur))
            w.toggled.connect(lambda v, a=attr: self._on_setting_changed(a, bool(v)))
        elif kind == "choice":
            w = QComboBox()
            labels = _CHOICE_LABELS.get(attr, {})
            for o in opts:
                # The stored value stays the original token; only the text is localized.
                w.addItem(tr(labels[o]) if o in labels else str(o), str(o))
            idx = w.findData(str(cur))
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.setMaximumWidth(130)
            w.currentIndexChanged.connect(
                lambda _i, a=attr, ww=w: self._on_setting_changed(a, ww.currentData()))
        elif kind == "str":
            w = QLineEdit("" if cur is None else str(cur))
            w.setMaximumWidth(150)
            ph = {"xtick_format": "{x:.1f}", "ytick_format": "{x:.2e}"}.get(attr, tr("自動"))
            w.setPlaceholderText(ph)
            w.editingFinished.connect(
                lambda a=attr, ww=w: self._on_setting_changed(a, ww.text())
            )
        elif kind == "color":
            w = QPushButton(str(cur))
            w.setStyleSheet(f"background:{cur}; color:#fff;")
            w.setMaximumWidth(95)
            w.clicked.connect(lambda _=False, a=attr, ww=w: self._pick_color(a, ww))
        elif kind == "opt_float":
            # Empty means automatic spacing; other input is parsed as a float.
            w = QLineEdit("" if cur is None else str(cur))
            w.setMaximumWidth(95)
            w.setPlaceholderText(tr("自動"))
            w.editingFinished.connect(
                lambda a=attr, ww=w: self._commit_number_text(a, ww)
            )
        else:
            w = QLabel(str(cur))
        return w

    def _commit_number_text(
        self, attr: str, edit: QLineEdit,
        bound: Optional[Tuple[str, bool]] = None,
    ) -> None:
        """Apply a typed number, or show the value in use again.

        An empty field means automatic. Text that is not a finite number, or
        a range end that would not stay above its minimum (``bound`` names the
        other end and whether this field is the minimum), returns the field to
        the value in use.
        """
        current = getattr(self._plot_settings, attr)
        text = edit.text().strip()
        value = None if text == "" else _safe_float(text, None)
        accepted = text == "" or value is not None
        if accepted and value is not None and bound is not None:
            other = getattr(self._plot_settings, bound[0])
            if other is not None:
                low, high = (value, other) if bound[1] else (other, value)
                accepted = low < high
        if not accepted:
            edit.setText("" if current is None else str(current))
            return
        self._on_setting_changed(attr, value)

    def _make_range_widget(self, attrs) -> QWidget:
        """Set min/max as a single row of two fields, "__ to __". Empty = automatic."""
        min_attr, max_attr = attrs
        cont = QWidget()
        h = QHBoxLayout(cont)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        for i, a in enumerate((min_attr, max_attr)):
            cur = getattr(self._plot_settings, a)
            e = QLineEdit("" if cur is None else str(cur))
            e.setPlaceholderText(tr("自動"))
            e.setMaximumWidth(64)
            bound = (max_attr, True) if i == 0 else (min_attr, False)
            e.editingFinished.connect(
                lambda a=a, ee=e, b=bound: self._commit_number_text(a, ee, b)
            )
            if i == 1:
                h.addWidget(QLabel("〜"))
            h.addWidget(e)
        return cont

    def _on_setting_changed(self, attr: str, value) -> None:
        try:
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError("non-finite plot value")
            if attr in ("xtick_format", "ytick_format") and value:
                str(value).format(x=1.0, pos=0)
        except (ValueError, KeyError, IndexError, TypeError):
            self._lbl_info.setText(tr("図の数値または目盛り書式を確認してください。"))
            return
        setattr(self._plot_settings, attr, value)
        if attr in ("show_grid", "legend_on"):
            self._sync_plot_option_visibility()
        if attr in ("figsize_w_cm", "figsize_h_cm"):
            self._apply_figure_size()   # Refit the preview to the changed dimensions.
        self._redraw()
        self._save_timer.start()

    def _pick_color(self, attr: str, btn: QPushButton) -> None:
        col = QColorDialog.getColor(
            QColor(str(getattr(self._plot_settings, attr))), self
        )
        if col.isValid():
            hexv = col.name()
            btn.setText(hexv)
            btn.setStyleSheet(f"background:{hexv}; color:#fff;")
            self._on_setting_changed(attr, hexv)

    def _on_field_changed(self) -> None:
        data = self._combo_field.currentData()
        if data:
            self._field = data
            self._sync_unit_visibility()
            # Do not carry interactive zoom between quantities with different ranges.
            # Saved output limits remain in effect.
            self._reset_transient_view_range()
            self._redraw()

    def _reset_transient_view_range(self) -> None:
        """Clear interactive zoom without changing the saved output limits."""
        self._zoom_xlim = None
        self._zoom_ylim = None

    def _apply_external_field(self, field: Optional[str]) -> None:
        """Apply a main-window field change with the same view reset as the combo."""
        if field is None or field == self._field:
            return
        idx = self._combo_field.findData(field)
        if idx < 0:
            return
        self._field = field
        self._combo_field.blockSignals(True)
        self._combo_field.setCurrentIndex(idx)
        self._combo_field.blockSignals(False)
        self._sync_unit_visibility()
        self._reset_transient_view_range()

    def _sync_unit_visibility(self) -> None:
        """Show strain-unit conversion only for quantities that are strains."""
        visible = self._field in _STRAIN_FIELDS
        self._lbl_unit.setVisible(visible)
        self._combo_unit.setVisible(visible)
        if self._field in _MEASURE_DEPENDENT_FIELDS:
            measure = (
                self._pending_strain_measure
                if self._strain_field_waiting(self._field)
                else self._strain_measure
            )
            self.setWindowTitle(
                tr("サブセット時系列 — {measure}").format(
                    measure=_strain_measure_ui_label(measure)
                )
            )
        else:
            self.setWindowTitle(tr("サブセット時系列"))

    def _field_label_for_plot(self, field: str) -> tuple[str, str]:
        """Append the selected strain definition to applicable axis labels."""
        label, unit = _FIELD_LABELS.get(field, (field, ""))
        if field in _MEASURE_DEPENDENT_FIELDS:
            measure = (
                self._pending_strain_measure
                if self._strain_field_waiting(field)
                else self._strain_measure
            )
            label = f"{label}\n{_strain_measure_plot_label(measure)}"
        return label, unit

    def _on_unit_changed(self, text: str) -> None:
        self._plot_settings.strain_unit = text
        self._redraw()
        self._save_timer.start()

    def _on_fps_changed(self, v: float) -> None:
        self._fps_user_overridden = True
        self._fps = float(v) if v > 0 else None
        if self._filter_dialog is not None:
            self._filter_dialog.set_sampling_rate(self._fps, self._frame_step)
        self._redraw()

    def _sync_source_fps(self, fps: Optional[float]) -> None:
        """Follow the main input FPS until the user edits this dialog's FPS."""
        if self._fps_user_overridden:
            return
        self._fps = float(fps) if fps and fps > 0 else None
        self._spin_fps.blockSignals(True)
        self._spin_fps.setValue(self._fps or 0.0)
        self._spin_fps.blockSignals(False)
        if self._filter_dialog is not None:
            self._filter_dialog.set_sampling_rate(self._fps, self._frame_step)

    def _filter_sampling_rate(self) -> Optional[float]:
        """Return the preview sampling frequency in Hz: capture FPS / frame interval.

        The time axis uses capture FPS itself. The dialog's FPS can be overridden
        independently of the main window.
        """
        if not (self._fps and self._fps > 0):
            return None
        return float(self._fps) / max(1, int(self._frame_step))

    def _refresh_filter_sampling_rate(self) -> None:
        if self._filter_dialog is not None:
            self._filter_dialog.set_sampling_rate(self._fps, self._frame_step)

    def _show_filter_dialog(self) -> None:
        if self._filter_dialog is None:
            dialog = _TimeSeriesFilterDialog(self)
            dialog.parameters_changed.connect(self._on_local_filter_changed)
            dialog.apply_all_requested.connect(
                self.apply_filter_to_all_requested.emit)
            self._filter_dialog = dialog
        self._filter_dialog.set_parameters(self._filter_params)
        self._filter_dialog.set_sampling_rate(self._fps, self._frame_step)
        self._filter_dialog.show()
        self._filter_dialog.raise_()
        self._filter_dialog.activateWindow()

    def _on_local_filter_changed(
        self, params: TemporalFilterParameters,
    ) -> None:
        # A completed full-field cache belongs to the previous settings.  Keep
        # the graph visible by immediately calculating this one point instead.
        self._filter_params = dataclasses.replace(params)
        self._filtered_results = None
        self._filtered_lowered_cutoffs = None
        self.filter_preview_changed.emit(dataclasses.replace(params))
        self._redraw()

    def _available_field_keys(self) -> List[str]:
        measure = self._pending_strain_measure or self._strain_measure
        return [
            key for key in _FIELD_LABELS
            if key not in _ENGINEERING_ONLY_FIELDS
            or (measure == STRAIN_MEASURE_ENGINEERING and key in self._incompressibility_fields)
        ]

    def _set_strain_measure(
        self, measure: str, *, preserve_view: bool = False,
        pending_measure: Optional[str] = None,
        incompressibility_fields: tuple[str, ...] = (),
    ) -> None:
        """Limit field choices to those offered for the selected strain definition."""
        normalized = (
            STRAIN_MEASURE_ENGINEERING
            if measure not in ("green_lagrange", "true")
            else measure
        )
        pending = (
            pending_measure
            if pending_measure in ("engineering", "green_lagrange", "true")
            else None
        )
        if (normalized == self._strain_measure
                and pending == self._pending_strain_measure
                and incompressibility_fields == self._incompressibility_fields):
            return
        self._strain_measure = normalized
        self._pending_strain_measure = pending
        self._incompressibility_fields = incompressibility_fields
        # A late background result preserves the user's view for the same
        # component. Removing an engineering-only component still requires a
        # new range because the plotted quantity changes.
        allowed = self._available_field_keys()
        selected = self._field if self._field in allowed else "exx"
        if not preserve_view or selected != self._field:
            self._reset_transient_view_range()
        self._field = selected
        self._combo_field.blockSignals(True)
        self._combo_field.clear()
        for key in allowed:
            self._combo_field.addItem(_field_ui_label(key), key)
        idx = self._combo_field.findData(selected)
        self._combo_field.setCurrentIndex(max(0, idx))
        self._combo_field.blockSignals(False)
        self._sync_unit_visibility()

    def _strain_field_waiting(self, field: str) -> bool:
        """Do not derive engineering-only quantities from finite strain."""
        return bool(
            self._pending_strain_measure == STRAIN_MEASURE_ENGINEERING
            and self._strain_measure != STRAIN_MEASURE_ENGINEERING
            and field in _ENGINEERING_ONLY_FIELDS
        )

    def _apply_figure_size(self) -> None:
        """Fit the export aspect ratio to the preview viewport.

        PNG/PDF output uses the configured centimetres and output DPI.
        """
        self._fit_preview_to_viewport()

    def _fit_preview_to_viewport(self) -> None:
        self._invalidate_cursor_background()
        s = self._plot_settings
        w_in = max(0.5, s.figsize_w_cm / 2.54)
        h_in = max(0.5, s.figsize_h_cm / 2.54)
        base_dpi = max(24, getattr(self, "_preview_dpi", 96))
        target_w = max(1, int(round(w_in * base_dpi)))
        target_h = max(1, int(round(h_in * base_dpi)))
        viewport = getattr(self, "_canvas_scroll", None)
        if viewport is not None:
            size = viewport.viewport().size()
            available_w = max(120, int(size.width()) - 4)
            available_h = max(100, int(size.height()) - 4)
        else:
            available_w, available_h = target_w, target_h
        scale = min(1.0, available_w / target_w, available_h / target_h)
        preview_dpi = max(8.0, float(base_dpi) * scale)
        ratio = self._canvas_pixel_ratio()
        canvas_w = max(1, int(round(w_in * preview_dpi)))
        canvas_h = max(1, int(round(h_in * preview_dpi)))
        figure_dpi = preview_dpi * ratio
        # Matplotlib sets dpi = ratio * _original_dpi whenever the screen ratio
        # changes, so keep the logical preview dpi there.
        self._figure._original_dpi = preview_dpi
        self._figure.set_dpi(figure_dpi)
        self._canvas.setFixedSize(canvas_w, canvas_h)
        # Same rule as the backend's resizeEvent (figure pixels = widget
        # pixels x ratio), also when the widget size did not change.
        self._figure.set_size_inches(
            canvas_w * ratio / figure_dpi, canvas_h * ratio / figure_dpi,
            forward=False)
        self._canvas.draw_idle()

    def _canvas_pixel_ratio(self) -> float:
        """Return the device pixel ratio Matplotlib uses for this canvas."""
        try:
            ratio = float(self._canvas.device_pixel_ratio)
        except (AttributeError, TypeError, ValueError):
            return 1.0
        return ratio if ratio > 0 else 1.0

    def showEvent(self, event) -> None:  # noqa: D401
        """Fit once layouts know the real viewport dimensions."""
        super().showEvent(event)
        if hasattr(self, "_preview_fit_timer"):
            self._preview_fit_timer.start(0)

    def resizeEvent(self, event) -> None:  # noqa: D401
        """Schedule preview resizing after the viewport size changes."""
        super().resizeEvent(event)
        if hasattr(self, "_preview_fit_timer"):
            self._preview_fit_timer.start(0)

    # --------------------------------------------------------------
    # PNG export
    # --------------------------------------------------------------

    def _compute_x(self, n: int):
        """Return source frame numbers, or seconds measured from source frame zero.

        Time mode uses capture FPS when positive; otherwise use frame numbers.
        """
        idx_abs = (
            self._frame_offset
            + (np.arange(n, dtype=np.float64) + self._first_rel_idx) * self._frame_step
        )
        if self._plot_settings.x_axis_mode == "time" and self._fps and self._fps > 0:
            return idx_abs / float(self._fps), "Time t, s"
        return idx_abs, "Frame number"

    # --------------------------------------------------------------
    # Source-frame cursor and click-to-frame selection
    # --------------------------------------------------------------

    def _frame_to_coord(self, abs_frame: float) -> float:
        """Convert a source frame number using the current frame/time axis mode."""
        if self._plot_settings.x_axis_mode == "time" and self._fps and self._fps > 0:
            return float(abs_frame) / float(self._fps)
        return float(abs_frame)

    def _coord_to_abs_frame(self, coord: float) -> float:
        """Convert an axis coordinate to a source frame number."""
        if self._plot_settings.x_axis_mode == "time" and self._fps and self._fps > 0:
            return float(coord) * float(self._fps)
        return float(coord)

    def set_current_frame(self, abs_frame: Optional[float]) -> None:
        """Update the cursor from the source frame number supplied by MainWindow."""
        self._current_abs_frame = abs_frame
        self._draw_cursor()

    def _invalidate_cursor_background(self, *args) -> None:
        self._cursor_background = None
        self._cursor_background_key = None

    def _cursor_blit_supported(self) -> bool:
        """Use partial drawing only when it preserves the full artist order."""
        line = self._cursor_line
        if (line is None or line not in self._ax.lines
                or not self._canvas.supports_blit or self._canvas.is_saving()
                or self._figure.axes != [self._ax]
                or self._figure.artists or self._figure.texts
                or self._figure.images or self._figure.legends):
            return False
        # Rubber-band zoom and any later foreground artist must remain above
        # the cursor, as they do in a normal Figure draw.
        return not any(
            artist is not line and artist.get_visible()
            and artist.get_zorder() >= line.get_zorder()
            for artist in self._ax.get_children()
        )

    def _prepare_cursor_draw(self) -> None:
        """Exclude only a safe cursor before a complete canvas draw."""
        self._invalidate_cursor_background()
        if self._cursor_line is not None:
            self._cursor_line.set_animated(self._cursor_blit_supported())

    def _cursor_scene_key(self) -> tuple:
        renderer = self._canvas.get_renderer()
        legend = self._ax.get_legend()
        # A 'best' legend may move when the cursor changes position. Rebuild
        # the background whenever its normal full-draw position would change.
        legend_bounds = (
            tuple(legend.get_window_extent(renderer).bounds)
            if legend is not None and legend.get_visible() else None
        )
        return (
            id(renderer), tuple(self._figure.bbox.bounds), self._figure.dpi,
            tuple(self._ax.bbox.bounds), tuple(self._ax.get_xlim()),
            tuple(self._ax.get_ylim()), legend_bounds,
        )

    def _on_cursor_canvas_drawn(self, event) -> None:
        line = self._cursor_line
        if (event.canvas is not self._canvas or line is None
                or not line.get_animated() or not self._cursor_blit_supported()):
            self._invalidate_cursor_background()
            return
        self._cursor_background = self._canvas.copy_from_bbox(self._figure.bbox)
        self._cursor_background_key = self._cursor_scene_key()
        # The Qt canvas presents this renderer after draw_event returns.
        self._ax.draw_artist(line)

    def _blit_cursor(self) -> bool:
        if (self._cursor_background is None or self._figure.stale
                or not self._cursor_blit_supported()
                or not self._cursor_line.get_animated()
                or self._cursor_background_key != self._cursor_scene_key()):
            return False
        self._canvas.restore_region(self._cursor_background)
        self._ax.draw_artist(self._cursor_line)
        self._canvas.blit(self._figure.bbox)
        return True

    def _draw_cursor(self) -> None:
        """Draw or move the vertical (horizontal when swapped) cursor at the current frame position.

        Since ``_redraw`` removes all artists via ``self._ax.clear()``, this method
        is also called at the end of ``_redraw`` to regenerate the cursor. PNG
        export goes through a separate ``Figure`` (``_export_one`` -> ``_render_into``),
        so the cursor never appears in exported output.
        """
        if self._current_abs_frame is None or not self._results:
            if self._cursor_line is not None:
                if self._cursor_line in self._ax.lines:
                    self._cursor_line.remove()
                self._cursor_line = None
                self._invalidate_cursor_background()
                self._canvas.draw_idle()
            return
        coord = self._frame_to_coord(self._current_abs_frame)
        swap = bool(self._plot_settings.swap_axes)
        line = self._cursor_line
        # Recreate a cursor that is no longer attached to this axes.
        if line is not None and line not in self._ax.lines:
            line = None
        # Rebuild it if the orientation (swap) has changed.
        if line is not None and getattr(line, "_shinari_swap", None) != swap:
            try:
                line.remove()
            except Exception:
                pass
            line = None
        if line is None:
            self._invalidate_cursor_background()
            if swap:
                line = self._ax.axhline(coord, color="#ffaa00", linewidth=1.3,
                                        linestyle="--", alpha=0.85, zorder=10)
            else:
                line = self._ax.axvline(coord, color="#ffaa00", linewidth=1.3,
                                        linestyle="--", alpha=0.85, zorder=10)
            line._shinari_swap = swap   # type: ignore[attr-defined]
            self._cursor_line = line
        else:
            if swap:
                line.set_ydata([coord, coord])
            else:
                line.set_xdata([coord, coord])
        if not self._blit_cursor():
            self._invalidate_cursor_background()
            self._canvas.draw_idle()

    def _event_to_abs_frame(self, event) -> Optional[float]:
        """Return a source frame number, or None outside the axes or without a coordinate."""
        if event.inaxes is not self._ax:
            return None
        swap = bool(self._plot_settings.swap_axes)
        val = event.ydata if swap else event.xdata
        if val is None:
            return None
        return self._coord_to_abs_frame(val)

    def _on_canvas_press(self, event) -> None:
        """Handle frame selection and rectangle zoom.

        Ctrl+left-drag starts zoom. A double-click without Ctrl clears zoom;
        a plain left click selects the source frame at that position.
        """
        if event.inaxes is not self._ax:
            return
        ctrl = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        # Double-click without Ctrl restores the configured axis ranges.
        if getattr(event, "dblclick", False) and not ctrl:
            self._reset_zoom()
            return
        # Ctrl+left-drag = start rectangle zoom
        if ctrl and getattr(event, "button", None) == 1 \
                and event.xdata is not None and event.ydata is not None:
            self._drag_start = (event.xdata, event.ydata)
            self._drag_last = (event.xdata, event.ydata)
            self._begin_rubber(event.xdata, event.ydata)
            return
        # Plain left click selects the source frame.
        if getattr(event, "button", None) == 1:
            abs_frame = self._event_to_abs_frame(event)
            if abs_frame is not None:
                self.frame_selected.emit(float(abs_frame))

    # --------------------------------------------------------------
    # Rectangle zoom + wheel zoom + plot marker display
    # --------------------------------------------------------------

    def _begin_rubber(self, x0: float, y0: float) -> None:
        self._end_rubber()
        self._rubber = Rectangle((x0, y0), 0.0, 0.0, fill=False,
                                 edgecolor="#00aaff", linestyle="--",
                                 linewidth=1.0, zorder=20)
        self._ax.add_patch(self._rubber)

    def _update_rubber(self, x1: float, y1: float) -> None:
        if self._rubber is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._rubber.set_x(min(x0, x1))
        self._rubber.set_y(min(y0, y1))
        self._rubber.set_width(abs(x1 - x0))
        self._rubber.set_height(abs(y1 - y0))
        self._canvas.draw_idle()

    def _end_rubber(self) -> None:
        if self._rubber is not None:
            try:
                self._rubber.remove()
            except Exception:
                pass
            self._rubber = None

    def _on_canvas_motion(self, event) -> None:
        if self._drag_start is None:
            return
        if event.xdata is not None and event.ydata is not None:
            self._drag_last = (event.xdata, event.ydata)
        if self._drag_last is not None:
            self._update_rubber(*self._drag_last)

    def _on_canvas_release(self, event) -> None:
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        if event.xdata is not None and event.ydata is not None:
            x1, y1 = event.xdata, event.ydata
        elif self._drag_last is not None:
            x1, y1 = self._drag_last
        else:
            x1, y1 = x0, y0
        self._end_rubber()
        self._drag_start = None
        self._drag_last = None
        # Zoom each axis independently if the drag spans at least 1% of its
        # displayed range. Ignore the drag if neither axis reaches that threshold.
        xr = abs(self._ax.get_xlim()[1] - self._ax.get_xlim()[0]) or 1.0
        yr = abs(self._ax.get_ylim()[1] - self._ax.get_ylim()[0]) or 1.0
        dx_ok = abs(x1 - x0) >= 0.01 * xr
        dy_ok = abs(y1 - y0) >= 0.01 * yr
        if dx_ok or dy_ok:
            # An axis below the threshold returns to its configured limits.
            self._zoom_xlim = (min(x0, x1), max(x0, x1)) if dx_ok else None
            self._zoom_ylim = (min(y0, y1), max(y0, y1)) if dy_ok else None
            self._redraw()
        else:
            self._canvas.draw_idle()   # Just clear the rubber band

    def _on_canvas_scroll(self, event) -> None:
        """Zoom in (wheel up) or out (wheel down) centered on the cursor position."""
        if event.inaxes is not self._ax or event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if (getattr(event, "step", 0) or 0) > 0 else 1.25
        x0, x1 = self._ax.get_xlim()
        y0, y1 = self._ax.get_ylim()
        cx, cy = event.xdata, event.ydata
        # An inverted axis reports its limits as (high, low).  Store ascending
        # limits, as rectangle zoom does; _apply_view_zoom restores the
        # configured direction.
        xa, xb = cx - (cx - x0) * factor, cx + (x1 - cx) * factor
        ya, yb = cy - (cy - y0) * factor, cy + (y1 - cy) * factor
        self._zoom_xlim = (min(xa, xb), max(xa, xb))
        self._zoom_ylim = (min(ya, yb), max(ya, yb))
        self._redraw()

    def _reset_zoom(self) -> None:
        """Clear interactive zoom and restore the configured axis ranges."""
        self._zoom_xlim = None
        self._zoom_ylim = None
        self._redraw()

    def _apply_view_zoom(self) -> None:
        """Apply interactive limits using the configured axis-inversion flags."""
        s = self._plot_settings
        if self._zoom_xlim is not None:
            lo, hi = self._zoom_xlim
            self._ax.set_xlim((hi, lo) if s.invert_x else (lo, hi))
        if self._zoom_ylim is not None:
            lo, hi = self._zoom_ylim
            self._ax.set_ylim((hi, lo) if s.invert_y else (lo, hi))

    def _update_markers(self) -> None:
        """Add data markers when 1 to the threshold number of frames are visible.

        The cursor is excluded. Export renders separately without these markers.
        """
        swap = bool(self._plot_settings.swap_axes)
        lo, hi = self._ax.get_ylim() if swap else self._ax.get_xlim()
        lo, hi = (min(lo, hi), max(lo, hi))
        data_lines = [ln for ln in self._ax.get_lines() if ln is not self._cursor_line]
        if not data_lines:
            return
        coords = data_lines[0].get_ydata() if swap else data_lines[0].get_xdata()
        coords = np.asarray(coords, dtype=float)
        visible = int(np.count_nonzero((coords >= lo) & (coords <= hi)))
        show = 0 < visible <= self._marker_threshold
        # Use smaller markers at higher visible point counts.
        if visible <= 30:
            msize = 6.0
        elif visible <= 90:
            msize = 4.0
        else:
            msize = 2.5
        for ln in data_lines:
            ln.set_marker("o" if show else "None")
            if show:
                ln.set_markersize(msize)

    def _default_name(self, field: str) -> str:
        show_filtered = self._filter_active() and self._show_filtered
        which = (
            "both" if (self._show_raw and show_filtered)
            else ("filtered" if show_filtered else "raw")
        )
        if len(self._subsets) >= 2:
            # NOTE: For a multi-subset overlay, build the filename from a representative coordinate + count
            r0, c0 = self._subsets[0]
            return f"timeseries_r{r0}_c{c0}_x{len(self._subsets)}_{field}_{which}.png"
        return f"timeseries_r{self._row}_c{self._col}_{field}_{which}.png"

    def _export_one(self, field: str, path: str) -> bool:
        """Save a field as PNG/PDF using the shared data and plot settings.

        Export uses a separate figure with the configured size and DPI. It omits
        interactive zoom, point markers, and the current-frame cursor.
        """
        if not self._results:
            return False
        s = self._plot_settings
        fig = Figure(
            figsize=(s.figsize_w_cm / 2.54, s.figsize_h_cm / 2.54),
            dpi=s.dpi, tight_layout=True,
        )
        ax = fig.add_subplot(111)
        with rc_context(s):
            ok = self._render_into(ax, field)
            if not ok:
                fig.clear()
                return False
            fig.savefig(path, dpi=s.dpi, bbox_inches="tight")
        fig.clear()
        return True

    def _open_snapshot_dir(self) -> None:
        """Open the image save folder in Explorer (creating it if it doesn't exist)."""
        try:
            out_dir = prepare_snapshot_dir()
            os.startfile(str(out_dir))  # Windows
        except Exception as exc:
            logger.exception("Failed to open the snapshot output directory")
            QMessageBox.warning(
                self,
                tr("出力失敗"),
                user_error_message(exc, context=ERROR_OPEN_FOLDER),
            )

    def _on_export_current(self) -> None:
        """One-click save the currently displayed field to the image save folder (automatic naming)."""
        if not self._results:
            QMessageBox.information(
                self, tr("情報"), tr("結果がありません。解析を実行してください。")
            )
            return
        try:
            out_dir = prepare_snapshot_dir()
            base = os.path.splitext(self._default_name(self._field))[0]
            path = unique_export_path(out_dir, base, ".png")
            ok = self._export_one(self._field, str(path))
        except Exception as exc:
            logger.exception("PNG 出力失敗")
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力失敗"),
                user_error_message(exc, context=ERROR_EXPORT),
            )
            return
        if ok:
            self._lbl_info.setText(tr("PNG を出力しました: {path}").format(path=path))
            # The window's own corner holds the export buttons and the settings.
            show_save_notice(self, path, within=self._canvas_scroll)
        else:
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力不可"),
                tr(
                    "選択した時系列を画像にできませんでした。\n"
                    "別の成分またはサブセットを選んで、もう一度出力してください。"
                ),
            )

    def _on_export_save_as(self) -> None:
        """Save the graph to a chosen path; PNG and PDF are offered."""
        if not self._results:
            QMessageBox.information(
                self, tr("情報"), tr("結果がありません。解析を実行してください。")
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("グラフを保存"),
            save_locations.start_path("snapshots", self._default_name(self._field)),
            tr("PNG (*.png);;PDF (*.pdf);;すべて (*)"),
        )
        if not path:
            return
        save_locations.remember("snapshots", path)
        try:
            ok = self._export_one(self._field, path)
        except Exception as exc:
            logger.exception("グラフ出力失敗")
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力失敗"),
                user_error_message(exc, context=ERROR_EXPORT),
            )
            return
        if ok:
            self._lbl_info.setText(tr("グラフを保存しました: {path}").format(path=path))
        else:
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力不可"),
                tr(
                    "選択した時系列を画像にできませんでした。\n"
                    "別の成分またはサブセットを選んで、もう一度出力してください。"
                ),
            )

    def _choose_fields(self) -> Optional[List[str]]:
        """Modal dialog for selecting multiple fields to export. Returns the list of selected keys, or None."""
        from PySide6.QtWidgets import QDialogButtonBox

        dlg = QDialog(self)
        dlg.setWindowTitle(tr("出力する成分を選択"))
        v = QVBoxLayout(dlg)
        boxes = {}
        for key in self._available_field_keys():
            cb = QCheckBox(_field_ui_label(key))
            cb.setChecked(key == self._field)
            boxes[key] = cb
            v.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return None
        return [k for k, cb in boxes.items() if cb.isChecked()]

    def _on_export_batch(self) -> None:
        """Batch-save the selected fields to the image save folder (no folder prompt)."""
        if not self._results:
            QMessageBox.information(
                self, tr("情報"), tr("結果がありません。解析を実行してください。")
            )
            return
        fields = self._choose_fields()
        if not fields:
            return
        try:
            out_dir = prepare_snapshot_dir()
        except Exception as exc:
            logger.exception("Failed to create the snapshot output directory")
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("出力失敗"),
                user_error_message(exc, context=ERROR_EXPORT),
            )
            return
        count = 0
        failed_count = 0
        for f in fields:
            try:
                base = os.path.splitext(self._default_name(f))[0]
                path = unique_export_path(out_dir, base, ".png")
                if self._export_one(f, str(path)):
                    count += 1
                else:
                    failed_count += 1
            except Exception as exc:
                logger.exception("PNG 一括出力失敗 (%s)", f)
                failed_count += 1
        if failed_count:
            dismiss_save_notice(self)
            QMessageBox.warning(
                self,
                tr("一括 PNG 出力"),
                tr(
                    "{saved} 件の PNG を出力し、{failed} 件は出力できませんでした。\n"
                    "対象データと保存先の空き容量・書き込み権限を確認して再実行してください。"
                ).format(saved=count, failed=failed_count),
            )
        else:
            QMessageBox.information(
                self, tr("一括 PNG 出力"),
                tr("{n} 件の PNG を出力しました。\n保存先: {path}").format(
                    n=count, path=out_dir),
            )

    # --------------------------------------------------------------
    # Public update methods
    # --------------------------------------------------------------

    def update_subset(
        self,
        results: List[DICResult],
        row: int,
        col: int,
        field: Optional[str] = None,
        fps: Optional[float] = None,
        frame_offset: int = 0,
        base_label: str = "Raw",
        frame_step: int = 1,
        first_rel_idx: int = 1,
        strain_measure: str = STRAIN_MEASURE_ENGINEERING,
        preserve_view: bool = False,
        pending_measure: Optional[str] = None,
        incompressibility_fields: tuple[str, ...] = (),
        *,
        unprocessed_results: Optional[List[DICResult]] = None,
    ) -> None:
        """Show a selected subset and redraw.

        ``base_label`` identifies the supplied results (raw, corrected, or a
        temporal-DIC result) in the checkbox and legend.
        ``preserve_view`` keeps interactive zoom when a background strain
        conversion arrives without changing the selected component.
        ``unprocessed_results`` are the tracking-only results in the same
        strain measure as ``results``, drawn when no curve box is checked;
        None when ``results`` already is that series or it is not ready.

        The source frame number is ``frame_offset + (k + first_rel_idx) *
        frame_step``. ``first_rel_idx=0`` includes the reference-averaged result.
        """
        self._results = results
        self._unprocessed_results = unprocessed_results
        self._row = int(row)
        self._col = int(col)
        self._subsets = []          # Revert to single mode
        self._subset_colors = []
        self._set_strain_measure(
            strain_measure, preserve_view=preserve_view,
            pending_measure=pending_measure, incompressibility_fields=incompressibility_fields)
        # None preserves the dialog's currently selected field.
        self._apply_external_field(field)
        self._sync_source_fps(fps)
        self._frame_offset = int(frame_offset)
        self._frame_step = int(max(frame_step, 1))
        self._first_rel_idx = int(first_rel_idx)
        self._refresh_filter_sampling_rate()
        if base_label != self._base_label:
            self._base_label = base_label
            self._chk_raw.setText(self._base_label_for_user())
        self._redraw()

    def update_subsets(
        self,
        results: List[DICResult],
        subsets: List[tuple],
        colors: List[str],
        field: Optional[str] = None,
        fps: Optional[float] = None,
        frame_offset: int = 0,
        base_label: str = "Raw",
        frame_step: int = 1,
        first_rel_idx: int = 1,
        strain_measure: str = STRAIN_MEASURE_ENGINEERING,
        preserve_view: bool = False,
        pending_measure: Optional[str] = None,
        incompressibility_fields: tuple[str, ...] = (),
        *,
        unprocessed_results: Optional[List[DICResult]] = None,
    ) -> None:
        """Overlay ``subsets=[(row, col), ...]`` with corresponding ``colors``.

        Colors match the image pins. When both unfiltered and filtered curves are
        shown, the former is semi-transparent. ``unprocessed_results`` are the
        tracking-only results in the same strain measure as ``results``, or
        None when ``results`` already is that series or it is not ready. Other
        arguments match :meth:`update_subset`.
        """
        self._results = results
        self._unprocessed_results = unprocessed_results
        self._subsets = [(int(r), int(c)) for (r, c) in subsets]
        self._subset_colors = list(colors)
        if self._subsets:
            self._row, self._col = self._subsets[0]
        self._set_strain_measure(
            strain_measure, preserve_view=preserve_view,
            pending_measure=pending_measure, incompressibility_fields=incompressibility_fields)
        self._apply_external_field(field)
        self._sync_source_fps(fps)
        self._frame_offset = int(frame_offset)
        self._frame_step = int(max(frame_step, 1))
        self._first_rel_idx = int(first_rel_idx)
        self._refresh_filter_sampling_rate()
        if base_label != self._base_label:
            self._base_label = base_label
            self._chk_raw.setText(self._base_label_for_user())
        self._redraw()

    def update_filter(
        self,
        params: Optional[TemporalFilterParameters],
        fps: Optional[float] = None,
        redraw: bool = True,
        filtered_results: Optional[List[DICResult]] = None,
        filtered_lowered_cutoffs: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        """Update filter parameters and optionally redraw.

        ``filtered_lowered_cutoffs`` records the cutoffs used for supplied
        results. If absent, they are inferred from the dialog's sampling rate.
        None or disabled parameters turn the filter off. Use ``redraw=False``
        before ``update_subset`` to avoid a second redraw.
        """
        self._filter_params = (
            dataclasses.replace(params) if params is not None else None)
        self._filtered_results = filtered_results
        self._filtered_lowered_cutoffs = (
            [dict(item) for item in filtered_lowered_cutoffs]
            if filtered_results is not None
            and filtered_lowered_cutoffs is not None
            else None
        )
        if self._filter_dialog is not None:
            self._filter_dialog.set_parameters(self._filter_params)
            self._filter_dialog.set_sampling_rate(self._fps, self._frame_step)
        if fps is not None:
            self._sync_source_fps(fps)
        self._sync_filter_controls()
        if redraw:
            self._redraw()

    # --------------------------------------------------------------
    # Internal
    # --------------------------------------------------------------

    def _on_toggle_raw(self, on: bool) -> None:
        self._show_raw = bool(on)
        self._redraw()

    def _on_toggle_filtered(self, on: bool) -> None:
        self._show_filtered = bool(on)
        self._redraw()

    def _base_label_for_user(self) -> str:
        return {
            "Raw": tr("元データ"),
            "Corrected": tr("補正後"),
            "Confidence temporal DIC": tr("相関重み付き時系列推定"),
        }.get(self._base_label, self._base_label)

    def _filter_configured(self) -> bool:
        return bool(
            self._filter_params is not None
            and self._filter_params.enabled
            and self._filter_params.has_active_filter()
        )

    def _full_filter_active(self) -> bool:
        return bool(
            self._filter_configured()
            and self._filtered_results is not None
            and len(self._filtered_results) == len(self._results)
        )

    def _filter_active(self) -> bool:
        # With active settings and data, use supplied filter results or compute
        # the selected curve preview in _filtered_series.
        return self._filter_configured() and bool(self._results)

    def _sync_filter_controls(self) -> None:
        """Only offer a filtered curve when a filter or its preview is active."""
        active = self._filter_active()
        if active and not self._filter_controls_available:
            self._show_filtered = True
        elif not active:
            self._show_filtered = False
            # Disabling a filter must reveal the source data even when the
            # user previously displayed only the filtered curve. Otherwise a
            # cleared base box shows the tracking-only series, if there is one.
            if self._filter_controls_available or not self._unprocessed_available():
                self._show_raw = True
        self._filter_controls_available = active
        for checkbox, checked in (
            (self._chk_raw, self._show_raw),
            (self._chk_filtered, self._show_filtered),
        ):
            blocked = checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(blocked)
        self._chk_filtered.setVisible(active)
        self._chk_filtered.setEnabled(active)
        if active:
            self._chk_filtered.setText(self._filtered_label_for_user())

    def _filtered_label_for_user(self) -> str:
        """Distinguish supplied full-result output from a curve preview."""
        return (
            tr("フィルタ後")
            if self._full_filter_active()
            else tr("フィルタプレビュー")
        )

    def _filtered_series(self, row: int, col: int, field: str):
        """Return full-field output when available, otherwise a one-point preview."""
        if not self._filter_configured() or self._strain_field_waiting(field):
            return None
        if self._full_filter_active():
            return _extract_series(self._filtered_results, row, col, field)
        source = _extract_series(self._results, row, col, field)
        if source is None:
            return None
        if field == "theta_p":
            radians2 = np.deg2rad(2.0 * source)
            c, s = [apply_to_1d_series(
                component, self._filter_params, self._filter_sampling_rate(), guard_dc=True
            ) for component in (np.cos(radians2), np.sin(radians2))]
            return 0.5 * np.rad2deg(np.arctan2(s, c))
        return apply_to_1d_series(
            source, self._filter_params, self._filter_sampling_rate(), guard_dc=True
        )

    def _unprocessed_available(self) -> bool:
        """True when a separate tracking-only series matches the base results."""
        return bool(
            self._base_label != "Raw"
            and self._unprocessed_results is not None
            and self._results
            and len(self._unprocessed_results) == len(self._results)
        )

    def _unprocessed_series(
        self, row: int, col: int, field: str, base_series: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Return one subset's tracking-only series, or None when unavailable."""
        if base_series is None or not self._unprocessed_available():
            return None
        series = _extract_series(self._unprocessed_results, row, col, field)
        if series is None or len(series) != len(base_series):
            return None
        return series

    def _build_multi_series(self, field: str):
        """Build curves in subset colors and return their common series length.

        When both versions are shown, the unfiltered curve is semi-transparent.
        Return ([], None) if no selected subset could be retrieved.
        """
        s = self._plot_settings
        filter_active = self._filter_active()
        show_filt = filter_active and self._show_filtered
        both = self._show_raw and show_filt
        series_list = []
        n = None
        for i, (r, c) in enumerate(self._subsets):
            series = _extract_series(self._results, r, c, field)
            if series is None:
                continue
            n = len(series)
            color = (self._subset_colors[i] if i < len(self._subset_colors)
                     else s.line_color_raw)
            label = f"({r},{c})"
            if self._show_raw:
                series_list.append({
                    "data": series, "color": color,
                    "linewidth": s.line_width_raw,
                    "alpha": 0.4 if both else 1.0,
                    "label": label,
                })
            if show_filt:
                filt = self._filtered_series(r, c, field)
                if filt is not None:
                    series_list.append({
                        "data": filt, "color": color,
                        "linewidth": s.line_width_filtered,
                        "alpha": 1.0,
                        "label": (
                            (
                                tr("{label}（フィルタ後）")
                                if self._full_filter_active()
                                else tr("{label}（フィルタプレビュー）")
                            ).format(label=label)
                            if self._show_raw else label),
                    })
            # If neither raw nor filtered is set to be drawn, show the
            # tracking-only series, or the base series to avoid an empty graph
            if not self._show_raw and not show_filt:
                unprocessed = self._unprocessed_series(r, c, field, series)
                series_list.append({
                    "data": series if unprocessed is None else unprocessed,
                    "color": color,
                    "linewidth": s.line_width_raw, "alpha": 1.0, "label": label,
                })
        return series_list, n

    def _render_into(self, ax, field: str) -> bool:
        """Render selected curves and shared plot settings into ``ax``.

        Return True when rendered. The live view adds zoom, markers, and a cursor
        separately; export chooses its own figure size and DPI.
        """
        if self._strain_field_waiting(field):
            return False
        s = self._plot_settings
        if self._subsets:
            series_list, n = self._build_multi_series(field)
            if not series_list or n is None:
                return False
            x, x_label = self._compute_x(n)
            y_label_text, y_unit = self._field_label_for_plot(field)
            render_timeseries(
                ax, x=x, x_label=x_label,
                raw_series=None, filtered_series=None,
                field_label=y_label_text, field_unit=y_unit,
                settings=s, series_list=series_list,
            )
            return True
        # Single-subset mode
        series = _extract_series(self._results, self._row, self._col, field)
        if series is None:
            return False
        x, x_label = self._compute_x(len(series))
        y_label_text, y_unit = self._field_label_for_plot(field)
        filtered = None
        if self._filter_active() and self._show_filtered:
            filtered = self._filtered_series(self._row, self._col, field)
        raw_series = series if (self._show_raw or filtered is None) else None
        base_label = self._base_label_for_user()
        if not self._show_raw and not (self._filter_active() and self._show_filtered):
            # No curve box is checked: draw the tracking-only series.
            unprocessed = self._unprocessed_series(self._row, self._col, field, series)
            if unprocessed is not None:
                raw_series = unprocessed
                base_label = tr("元データ")
        return render_timeseries(
            ax, x=x, x_label=x_label,
            raw_series=raw_series,
            base_label=base_label,
            filtered_label=self._filtered_label_for_user(),
            filtered_series=filtered,
            field_label=y_label_text, field_unit=y_unit, settings=s,
        )
        return True

    def _redraw(self) -> None:
        self._invalidate_cursor_background()
        self._sync_filter_controls()
        self._ax.clear()
        self._cursor_line = None

        if not self._results:
            self._lbl_info.setText(tr("結果がありません。解析を実行してください。"))
            self._canvas.draw_idle()
            return

        # Live drawing shares the same _render_into / render_timeseries used for PNG export
        with rc_context(self._plot_settings):
            ok = self._render_into(self._ax, self._field)

        if not ok:
            if self._strain_field_waiting(self._field):
                self._lbl_info.setText(tr(
                    "選択したひずみを計算中です。変位・相関は表示できます。"))
            elif self._subsets:
                self._lbl_info.setText(
                    tr("選択サブセットの時系列を取得できませんでした。"))
            else:
                self._lbl_info.setText(
                    tr(
                        "成分「{field}」を取得できないか、サブセット位置"
                        "（行 {row}, 列 {col}）が解析範囲外です。"
                        "解析範囲内のサブセットまたは別の成分を選択してください。"
                    ).format(
                        field=_field_ui_label(self._field),
                        row=self._row,
                        col=self._col,
                    )
                )
            self._canvas.draw_idle()
            return

        # Info label
        if self._subsets:
            coords = ", ".join(f"({r},{c})" for r, c in self._subsets)
            self._lbl_info.setText(
                tr("{n}点を重ね描き: {coords} — {field}").format(
                    n=len(self._subsets), coords=coords,
                    field=_field_ui_label(self._field)))
        else:
            self._lbl_info.setText(
                tr("観測点（行 {row}, 列 {col}）— {field}").format(
                    row=self._row, col=self._col,
                    field=_field_ui_label(self._field))
            )

        # Apply the transient zoom after rendering so it overrides the saved
        # axis limits set in _render_into. Show markers only when few frames
        # are visible.
        self._apply_view_zoom()
        self._update_markers()

        # NOTE: _ax.clear() also removes the cursor, so it must be regenerated after
        #       the data is drawn.
        self._draw_cursor()

        # Queue drawing; _RcFigureCanvas applies font settings when it runs.
        self._canvas.draw_idle()

        filter_active = self._filter_active()

        # Filter status display
        if filter_active:
            active = []      # filters actually applied
            skipped = []     # selected, but not applied (no capture rate)
            p = self._filter_params
            if p.hampel_on:      active.append(tr("ハンペルフィルタ"))
            if p.median_on:      active.append(tr("メディアン"))
            if p.moving_avg_on:  active.append(tr("移動平均"))
            # Frequency filters run only when the sampling rate is known.
            freq_target = active if (self._fps and self._fps > 0) else skipped
            if p.lowpass_on:     freq_target.append(tr("ローパス"))
            from src.core.temporal_filter import clamped_frequency_cutoffs

            lowered: list = []
            if (p.lowpass_on
                    and not (self._fps and self._fps > 0)):
                prefix = tr("時系列フィルタ: 撮影速度が未設定（周波数指定は未反映）")
            elif self._full_filter_active():
                prefix = tr("時系列フィルタ: 全解析結果へ適用済み")
                # Prefer recorded cutoffs; otherwise infer them from current settings.
                lowered = (
                    self._filtered_lowered_cutoffs
                    if self._filtered_lowered_cutoffs is not None
                    else clamped_frequency_cutoffs(
                        p, self._filter_sampling_rate()
                    )
                )
            else:
                prefix = tr("時系列フィルタ: このグラフにプレビュー中")
                # Report preview cutoffs using capture FPS / analysis frame interval.
                lowered = clamped_frequency_cutoffs(
                    p, self._filter_sampling_rate()
                )
            # Ignored legacy high-pass settings must not appear as low-pass cutoffs.
            lowered = [item for item in lowered if item["filter"] == "lowpass"]
            tooltip = (
                tr("適用順: {filters}").format(filters=" → ".join(active))
                if active else ""
            )
            if skipped:
                note = tr("未適用（撮影速度が未設定）: {filters}").format(
                    filters=skipped[0])
                tooltip = f"{tooltip}\n{note}" if tooltip else note
            if lowered:
                prefix += tr("（遮断周波数を下げて計算）")
                tooltip += "\n" + "\n".join(
                    (
                        tr(
                            "ローパスの遮断周波数{requested:g} Hzは、ナイキスト周波数"
                            "{nyquist:g} Hz（サンプリング周波数{fps:g} Hzの半分）の"
                            "99%を超えるため、{used:.4g} Hzで計算しました。"
                        )
                    ).format(
                        requested=item["requested_hz"],
                        nyquist=item["nyquist_hz"],
                        fps=2.0 * item["nyquist_hz"],
                        used=item["used_hz"],
                    )
                    for item in lowered
                )
            count_text = (
                tr("（{count}処理）").format(count=len(active)) if active else "")
            self._lbl_filter_state.setText(prefix + count_text)
            self._lbl_filter_state.setToolTip(tooltip)
            state_color = theme.c("status_warn") if lowered else theme.c("status_info")
            self._lbl_filter_state.setStyleSheet(
                f"color: {state_color}; font-size: 11px; font-weight: bold;"
            )
        else:
            self._lbl_filter_state.setText(tr("時系列フィルタ: OFF"))
            self._lbl_filter_state.setToolTip("")
            self._lbl_filter_state.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")

    # --------------------------------------------------------------
    # Close notification
    # --------------------------------------------------------------

    def keyPressEvent(self, event) -> None:  # noqa: D401
        """Esc clears interactive zoom, or closes the dialog when not zoomed."""
        if event.key() == Qt.Key_Escape and (
                self._zoom_xlim is not None or self._zoom_ylim is not None):
            self._reset_zoom()
            event.accept()
            return
        if event.key() == Qt.Key_Escape:
            # QDialog's default Esc handling hides the dialog through reject()
            # without a close event.  Close explicitly so that ``closed`` is
            # emitted on every way of dismissing the dialog.
            event.accept()
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: D401
        self._invalidate_cursor_background()
        if self._filter_dialog is not None:
            self._filter_dialog.close()
        self._results = []
        self._unprocessed_results = None
        self._filtered_results = None
        self._filtered_lowered_cutoffs = None
        self.closed.emit()
        super().closeEvent(event)
