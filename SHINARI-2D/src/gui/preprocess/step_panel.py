"""Parameter editors for preprocessing steps.

Editors update their supplied ``Step`` object in place and emit separate
signals for parameter edits, enable toggles, and removal requests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QTextLayout, QTextOption
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)

from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    FixedUint16EncodingStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OpticalDensityStep,
    OutlierRemovalStep,
    SpatialSelfBackgroundStep,
    Step,
    TemporalAverageStep,
    TemporalSpikeRemovalStep,
)
from src.preprocess.steps.base import BackgroundRangeError
from src.gui import theme
from src.i18n import by_language, tr
from src.preprocess.integer_output import IntegerOutputUnavailableError


@dataclass(frozen=True)
class IntegerOutputUiState:
    """How the I0 correction editor shows its ［16 bit整数で保存］ checkbox.

    ``enabled`` False greys the checkbox out. A nonempty ``tooltip`` replaces
    the usual tooltip, and a nonempty ``warning`` is shown under the checkbox.
    """

    enabled: bool = True
    tooltip: str = ""
    warning: str = ""


def integer_output_warning(reason: str, step_title: str = "") -> str:
    """Return the one-line cause shown under the checkbox, or "" for an unknown reason.

    ``reason`` is a reason code of ``IntegerOutputUnavailableError``;
    ``step_title`` is the title of the step that cannot be combined with it.
    """
    if reason == IntegerOutputUnavailableError.REASON_OTHER_STEP:
        return tr("［{step}］と一緒には使えません").format(step=step_title)
    if reason == IntegerOutputUnavailableError.REASON_INPUT_TYPE:
        return tr("グレースケールの整数の画像のときだけ使えます")
    if reason == IntegerOutputUnavailableError.REASON_MULTIPLE_I0:
        return tr("［I0 補正］が 1 つのときだけ使えます")
    if reason == IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE:
        return tr("背景画像の値が大きすぎます")
    if reason == IntegerOutputUnavailableError.REASON_BACKGROUND_NO_POSITIVE:
        return tr("背景画像に正の値がありません")
    return ""


def _keep_together(text: str) -> str:
    """Keep "I/I0" and "16-bit" on one line: a word joiner after each slash
    and after a hyphen that follows a digit."""
    return re.sub(r"(/|(?<=[0-9])-)", "\\1\N{WORD JOINER}", text)


def _wrap_label(text: str, font: QFont, width: int) -> str:
    """Break ``text`` into lines no wider than ``width`` pixels in ``font``.

    Lines break where Unicode line breaking allows, as in a word-wrapped
    label: at spaces and between Japanese characters, but not inside "I/I0"
    or "16-bit". A word wider than ``width`` is broken between its characters.
    """
    if width <= 0 or QFontMetrics(font).horizontalAdvance(text) <= width:
        return text
    joined = _keep_together(text)
    # QTextLayout counts UTF-16 code units; map them to Python indices.
    offsets: list[int] = []
    for index, character in enumerate(joined):
        offsets.extend([index] * (2 if ord(character) > 0xFFFF else 1))
    offsets.append(len(joined))
    layout = QTextLayout(joined, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    lines: list[str] = []
    layout.beginLayout()
    try:
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            start = line.textStart()
            part = joined[offsets[start]:offsets[start + line.textLength()]]
            lines.append(part.replace("\N{WORD JOINER}", "").rstrip(" "))
    finally:
        layout.endLayout()
    # One Japanese character alone on the last line reads badly ("保存" split
    # as "保" / "存"): the character before it moves down too.
    if (
        len(lines) >= 2 and len(lines[-1]) == 1 and len(lines[-2]) >= 3
        and all(ord(c) >= 0x3000 and c.isalnum() for c in (lines[-1], lines[-2][-1]))
    ):
        lines[-2], lines[-1] = lines[-2][:-1], lines[-2][-1] + lines[-1]
    return "\n".join(lines)


class WrappingCheckBox(QCheckBox):
    """A checkbox whose label wraps onto further lines instead of being cut off.

    Step editors are created after the analysis sidebar has set up its own
    wrapping, so this checkbox takes the width its layout offers and breaks
    its label to fit. ``full_text()`` returns the label without line breaks.
    """

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self.setAccessibleName(text)
        policy = self.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Ignored)
        self.setSizePolicy(policy)
        self.setMinimumWidth(0)

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        indicator = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, option, self)
        spacing = self.style().pixelMetric(QStyle.PM_CheckBoxLabelSpacing, option, self)
        # Text drawing leaves a few pixels around the label.
        width = self.width() - indicator.right() - 1 - spacing - 4
        wrapped = _wrap_label(self._full_text, self.font(), width)
        if wrapped != self.text():
            self.setText(wrapped)


class WrappingLabel(QLabel):
    """A plain-text label that breaks its own text into lines to fit.

    A word-wrapped QLabel in the step list can keep the height of an earlier
    width: when a vertical scroll bar appears and narrows it, its last line
    is cut off. This label inserts the line breaks itself whenever it is
    resized or shown, so its size hint has the height of the lines it shows.

    By default the label takes the width its layout offers (a row of its own)
    and breaks its text to that width. A form layout instead gives a label in
    its label column the label's size hint as width, even where the row has
    less room. With ``form_label`` the text is broken to the width given by
    ``set_room``, and the size hint follows the broken lines.
    ``full_text()`` returns the text without the inserted line breaks.
    """

    def __init__(
        self, text: str = "", parent: Optional[QWidget] = None, *, form_label: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.PlainText)
        self._form_label = bool(form_label)
        if not self._form_label:
            policy = self.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Ignored)
            self.setSizePolicy(policy)
        self.setMinimumWidth(0)
        self._full_text = ""
        self._room: Optional[int] = None
        self.set_full_text(text)

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = str(text)
        self.setAccessibleName(self._full_text)
        self._rewrap()

    def set_room(self, width: Optional[int]) -> None:
        """For a form label: break the text to ``width`` pixels (None: one line)."""
        self._room = None if width is None else max(1, int(width))
        self._rewrap()

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        hint = super().minimumSizeHint()
        if self._form_label:
            # The text breaks into lines for the room it gets, so its width
            # never sets the minimum width of the editor.
            hint.setWidth(0)
        return hint

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._rewrap()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._rewrap()

    def _rewrap(self) -> None:
        if not self.isVisible():
            # Broken into lines once it is shown and has its width.
            text = self._full_text
        elif self._form_label:
            text = (
                self._full_text if self._room is None
                else _wrap_label(self._full_text, self.font(), self._room)
            )
        else:
            text = _wrap_label(self._full_text, self.font(), self.contentsRect().width())
        if text != self.text():
            self.setText(text)


# ============================================================
# Base class
# ============================================================

class StepEditor(QWidget):
    """Edit a step in place with separate parameter, enable, and removal signals."""

    params_changed = Signal()
    enabled_changed = Signal(bool)
    remove_requested = Signal()

    def __init__(self, step: Step, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.step = step
        self._build_outer()

    @staticmethod
    def _make_compact_action_button(text: str) -> QPushButton:
        """Allow horizontal shrinking and keep the full button label in a tooltip."""
        button = QPushButton(text)
        # Narrow side padding (styles.py), so the text fits a 240 px sidebar.
        button.setObjectName("CompactActionButton")
        button.setToolTip(text)
        policy = button.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Ignored)
        button.setSizePolicy(policy)
        button.setMinimumWidth(0)
        return button

    def _build_outer(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(2)

        # Header: checkbox + title + remove button
        header = QHBoxLayout()
        self.enabled_box = QCheckBox()
        self.enabled_box.setChecked(self.step.enabled)
        self.enabled_box.setAccessibleName(
            tr("{step}を有効にする").format(step=self.title())
        )
        self.enabled_box.toggled.connect(self._on_enabled_toggle)
        header.addWidget(self.enabled_box)
        title_label = QLabel(f"<b>{_keep_together(self.title())}</b>")
        # A long title wraps instead of widening the editor past a narrow sidebar.
        # The label takes the free width itself: beside a stretch, a word-wrapped
        # label would also wrap where its text fits on one line.
        title_label.setWordWrap(True)
        title_label.setMinimumWidth(0)
        header.addWidget(title_label, 1)
        rm = QPushButton("×")
        rm.setObjectName("RemoveStepButton")
        rm.setFixedSize(24, 24)
        rm.setStyleSheet(
            "QPushButton#RemoveStepButton {"
            f" color: {theme.c('on_accent')}; background: {theme.c('status_error')};"
            f" border: 1px solid {theme.c('status_error')}; border-radius: 3px;"
            " font-size: 16px; font-weight: bold; padding: 0;"
            "}"
            "QPushButton#RemoveStepButton:hover {"
            f" background: {theme.c('status_error_bright')};"
            f" border-color: {theme.c('status_error_bright')};"
            "}"
            "QPushButton#RemoveStepButton:pressed {"
            f" background: {theme.darken(theme.c('status_error'), 0.2)};"
            "}"
            "QPushButton#RemoveStepButton:disabled {"
            f" color: {theme.c('text_muted')}; background: {theme.c('bg_pressed')};"
            f" border-color: {theme.c('border')};"
            "}"
        )
        rm.setToolTip(tr("このステップを削除"))
        rm.setAccessibleName(tr("このステップを削除"))
        rm.clicked.connect(self.remove_requested.emit)
        self.remove_button = rm
        header.addWidget(rm)
        outer.addLayout(header)

        # Parameter section is built by subclasses
        self._params_form = QFormLayout()
        self._params_form.setContentsMargins(20, 0, 0, 0)
        self._params_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        outer.addLayout(self._params_form)
        self._build_form(self._params_form)

        # Separator line
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        outer.addWidget(sep)

    # Implemented by subclasses
    def title(self) -> str:
        return self.step.name

    def _build_form(self, form: QFormLayout) -> None:
        raise NotImplementedError

    # ----------------------------------------------------------

    def _on_enabled_toggle(self, checked: bool) -> None:
        self.step.enabled = checked
        self.enabled_changed.emit(checked)


# ============================================================
# I0CorrectionEditor
# ============================================================

class I0CorrectionEditor(StepEditor):
    def title(self) -> str:
        return tr("I0 補正")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, I0CorrectionStep)
        bg_layout = QHBoxLayout()
        self.bg_edit = QLineEdit(self.step.bg_path)
        self.bg_edit.setToolTip(
            tr(
                "試料なしで撮影した背景画像（I0）を指定し、入力を画素ごとに割ります。\n"
                "背景値が0などで比を求められない画素は、測定値ではない0になります。"
            )
        )
        # Allow the path field to shrink within the compact sidebar.
        self.bg_edit.setMinimumWidth(0)
        self.bg_edit.editingFinished.connect(self._on_bg_text)
        bg_layout.addWidget(self.bg_edit, stretch=1)
        browse = QPushButton("…")
        browse.setMaximumWidth(32)
        browse.setToolTip(tr("背景画像を選択"))
        browse.setAccessibleName(tr("背景画像を選択"))
        # Use compact padding for this narrow browse button.
        browse.setObjectName("IconButton")
        browse.clicked.connect(self._browse_bg)
        bg_layout.addWidget(browse)
        # Breaks into lines rather than running past a narrow sidebar
        # (resizeEvent gives it the width of the form).
        self.bg_label = WrappingLabel(tr("背景画像:"), form_label=True)
        form.addRow(self.bg_label, bg_layout)

        # The image-processing panel decides whether the option can be used
        # (set_integer_output_state); the editor never changes the setting.
        self.uint16_box = WrappingCheckBox(tr("16 bit整数で保存"))
        self.uint16_box.setChecked(self.step.save_uint16 is True)
        self.uint16_box.setToolTip(
            tr(
                "処理後の画像を、32 bit浮動小数点ではなく16 bit整数の圧縮TIFFで保存します。\n"
                "保存値 ÷ 倍率 ＝ 背景との比。ファイルが小さくなり、解析の値の差は丸めの分だけです。"
            )
        )
        self._uint16_tooltip = self.uint16_box.toolTip()
        self.uint16_box.toggled.connect(self._on_uint16)
        form.addRow(self.uint16_box)
        self.uint16_warning = WrappingLabel()
        self.uint16_warning.setStyleSheet(
            f"color: {theme.c('status_warn')}; font-size: 11px;"
        )
        self.uint16_warning.setVisible(False)
        form.addRow(self.uint16_warning)

    def set_integer_output_state(self, state: IntegerOutputUiState) -> None:
        """Show whether ［16 bit整数で保存］ can be used, without changing the setting."""
        self.uint16_box.setEnabled(state.enabled)
        self.uint16_box.setToolTip(state.tooltip or self._uint16_tooltip)
        self.uint16_warning.set_full_text(state.warning)
        self.uint16_warning.setVisible(bool(state.warning))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        outer = self.layout().contentsMargins()
        form = self._params_form.contentsMargins()
        self.bg_label.set_room(
            self.width() - outer.left() - outer.right() - form.left() - form.right()
        )

    def _on_uint16(self, checked: bool) -> None:
        assert isinstance(self.step, I0CorrectionStep)
        self.step.save_uint16 = bool(checked)
        self.params_changed.emit()

    def _on_bg_text(self) -> None:
        assert isinstance(self.step, I0CorrectionStep)
        new_path = self.bg_edit.text().strip()
        if new_path != self.step.bg_path:
            self.step.bg_path = new_path
            # Invalidate the cache when the background image changes
            self.step._bg_cache = None
            self.step._bg_cache_path = ""
            self.step._bg_cache_sha256 = ""
            self.params_changed.emit()

    def _browse_bg(self) -> None:
        start = self.step.bg_path or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, tr("背景画像を選択"), start, tr("TIFF (*.tif *.tiff);;すべて (*.*)")
        )
        if path:
            self.bg_edit.setText(path)
            self._on_bg_text()


# ============================================================
# OutlierRemovalEditor
# ============================================================

class OutlierRemovalEditor(StepEditor):
    def title(self) -> str:
        return tr("外れ値除去")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, OutlierRemovalStep)
        self.radius_spin = QSpinBox()
        self.radius_spin.setToolTip(tr("正方形近傍の半径 r です。近傍の大きさは (2r+1)×(2r+1) 画素です。"))
        self.radius_spin.setRange(1, 20)
        self.radius_spin.setValue(int(self.step.radius))
        self.radius_spin.valueChanged.connect(self._on_radius)
        form.addRow(tr("半径 px:"), self.radius_spin)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setToolTip(
            tr(
                "近傍の中央値との輝度差です。入力の画像と同じ輝度の単位で指定します。\n"
                "初期値の 0.10 は対数変換後の値向けです。整数の画像では輝度に合わせて上げます。"
            )
        )
        self.threshold_spin.setRange(0.0, max(65535.0, float(self.step.threshold)))
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setValue(float(self.step.threshold))
        self.threshold_spin.valueChanged.connect(self._on_threshold)
        form.addRow(tr("閾値:"), self.threshold_spin)

        self.which_combo = QComboBox()
        self.which_combo.addItem(tr("明るい点"), "Bright")
        self.which_combo.addItem(tr("暗い点"), "Dark")
        self.which_combo.addItem(tr("明暗両方"), "Both")
        which_index = self.which_combo.findData(str(self.step.which))
        if which_index >= 0:
            self.which_combo.setCurrentIndex(which_index)
        self.which_combo.setToolTip(
            tr(
                "近傍の中央値と比べて、しきい値を超えた明るい点、暗い点、\n"
                "またはその両方を中央値へ置き換えます。"
            )
        )
        self.which_combo.currentIndexChanged.connect(self._on_which)
        form.addRow(tr("対象:"), self.which_combo)

    def _on_radius(self, val: int) -> None:
        self.step.radius = int(val)
        self.params_changed.emit()

    def _on_threshold(self, val: float) -> None:
        self.step.threshold = float(val)
        self.params_changed.emit()

    def _on_which(self, _index: int) -> None:
        self.step.which = str(self.which_combo.currentData())
        self.params_changed.emit()


# ============================================================
# BCAdjustEditor
# ============================================================

class BCAdjustEditor(StepEditor):

    request_roi_pick = Signal()  # "Pick ROI from image" button pressed

    def title(self) -> str:
        return tr("表示輝度範囲の測定")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, BCAdjustStep)

        self.x_spin = QSpinBox()
        self.x_spin.setToolTip(
            tr(
                "画像左上を原点とする画素座標です。"
            )
        )
        self.x_spin.setRange(0, max(2_147_483_647, int(self.step.roi_x)))
        self.x_spin.setValue(int(self.step.roi_x))
        self.x_spin.valueChanged.connect(self._on_roi_x)
        form.addRow(tr("左端 X:"), self.x_spin)

        self.y_spin = QSpinBox()
        self.y_spin.setToolTip(
            tr(
                "画像左上を原点とする画素座標です。"
            )
        )
        self.y_spin.setRange(0, max(2_147_483_647, int(self.step.roi_y)))
        self.y_spin.setValue(int(self.step.roi_y))
        self.y_spin.valueChanged.connect(self._on_roi_y)
        form.addRow(tr("上端 Y:"), self.y_spin)

        self.w_spin = QSpinBox()
        self.w_spin.setToolTip(
            tr(
                "幅・高さは画素数です。0を指定した方向は、指定した左端・上端から画像端まで使います。"
            )
        )
        self.w_spin.setRange(0, 10_000)
        self.w_spin.setValue(int(self.step.roi_width))
        self.w_spin.valueChanged.connect(self._on_roi_w)
        form.addRow(tr("幅:"), self.w_spin)

        self.h_spin = QSpinBox()
        self.h_spin.setToolTip(
            tr(
                "幅・高さは画素数です。0を指定した方向は、指定した左端・上端から画像端まで使います。"
            )
        )
        self.h_spin.setRange(0, 10_000)
        self.h_spin.setValue(int(self.step.roi_height))
        self.h_spin.valueChanged.connect(self._on_roi_h)
        form.addRow(tr("高さ:"), self.h_spin)

        self.ref_spin = QSpinBox()
        self.ref_spin.setToolTip(
            tr(
                "先頭画像は0番です。測定する画像の番号を指定します。"
            )
        )
        self.ref_spin.setRange(0, 1_000_000)
        self.ref_spin.setValue(int(self.step.ref_slice))
        self.ref_spin.valueChanged.connect(self._on_ref)
        form.addRow(tr("基準画像番号:"), self.ref_spin)

        pick_btn = self._make_compact_action_button(tr("測定範囲を選択"))
        pick_btn.clicked.connect(self.request_roi_pick.emit)
        form.addRow(pick_btn)
        self.pick_button = pick_btn

        # Wraps instead of widening the editor: a value such as 32419 after
        # the fixed 16-bit encoding made the row wider than the sidebar.
        self.measured_label = WrappingLabel(tr("測定値: 未測定"))
        self.measured_label.setStyleSheet(f"color: {theme.c('text_muted')};")
        form.addRow(self.measured_label)

    # ----------------------------------------------------------

    def update_roi_from_view(self, x: int, y: int, w: int, h: int) -> None:
        for spin, val in [
            (self.x_spin, x), (self.y_spin, y), (self.w_spin, w), (self.h_spin, h),
        ]:
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
        assert isinstance(self.step, BCAdjustStep)
        self.step.roi_x = x
        self.step.roi_y = y
        self.step.roi_width = w
        self.step.roi_height = h
        self.params_changed.emit()

    def update_measured(self, bc_min: float, bc_max: float) -> None:
        self.measured_label.set_full_text(
            tr("測定値: 最小 {minimum} / 最大 {maximum}").format(
                minimum=f"{float(bc_min):.6g}",
                maximum=f"{float(bc_max):.6g}",
            )
        )

    # ----------------------------------------------------------

    def _on_roi_x(self, v: int) -> None:
        self.step.roi_x = int(v)
        self.params_changed.emit()

    def _on_roi_y(self, v: int) -> None:
        self.step.roi_y = int(v)
        self.params_changed.emit()

    def _on_roi_w(self, v: int) -> None:
        self.step.roi_width = int(v)
        self.params_changed.emit()

    def _on_roi_h(self, v: int) -> None:
        self.step.roi_height = int(v)
        self.params_changed.emit()

    def _on_ref(self, v: int) -> None:
        self.step.ref_slice = int(v)
        self.params_changed.emit()


# ============================================================
# LogTransformEditor
# ============================================================

class LogTransformEditor(StepEditor):
    def title(self) -> str:
        return tr("対数変換")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, LogTransformStep)

        self.norm_spin = QDoubleSpinBox()
        self.norm_spin.setRange(1e-6, 1e6)
        self.norm_spin.setDecimals(6)
        self.norm_spin.setSingleStep(0.1)
        self.norm_spin.setValue(float(self.step.norm))
        self.norm_spin.setToolTip(
            tr(
                "I0補正後は1.0、補正前は試料なし画像の代表輝度を指定します。\n"
                "単一の値では、位置によって異なる照明むらを補正できません。"
            )
        )
        self.norm_spin.valueChanged.connect(self._on_norm)
        form.addRow(tr("基準輝度:"), self.norm_spin)

        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(1e-12, 1.0)
        self.clip_spin.setDecimals(12)
        self.clip_spin.setSingleStep(1e-7)
        self.clip_spin.setValue(float(self.step.clip_min))
        self.clip_spin.setToolTip(
            tr("入力を基準輝度で割った比が、この値未満ならこの値まで切り上げます。")
        )
        self.clip_spin.valueChanged.connect(self._on_clip)
        form.addRow(tr("入力比の下限:"), self.clip_spin)

        self.sign_combo = QComboBox()
        self.sign_combo.addItem(tr("減衰と同方向"), "negative")
        self.sign_combo.addItem(tr("透過と同方向"), "positive")
        sign_index = self.sign_combo.findData(str(self.step.sign))
        if sign_index >= 0:
            self.sign_combo.setCurrentIndex(sign_index)
        self.sign_combo.setToolTip(
            tr(
                "［減衰と同方向］は −ln(入力/基準輝度)、［透過と同方向］は ln(入力/基準輝度) です。\n"
                "入力と基準輝度の比によって、計算値は正にも負にもなります。"
            )
        )
        self.sign_combo.currentIndexChanged.connect(self._on_sign)
        form.addRow(tr("値の向き:"), self.sign_combo)

    def _on_norm(self, v: float) -> None:
        self.step.norm = float(v)
        self.params_changed.emit()

    def _on_clip(self, v: float) -> None:
        self.step.clip_min = float(v)
        self.params_changed.emit()

    def _on_sign(self, _index: int) -> None:
        self.step.sign = str(self.sign_combo.currentData())
        self.params_changed.emit()


# ============================================================
# TemporalAverageEditor
# ============================================================

class TemporalAverageEditor(StepEditor):
    def title(self) -> str:
        return tr("時間方向平均")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, TemporalAverageStep)

        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 99)
        self.n_spin.setSingleStep(2)
        self.n_spin.setValue(int(self.step.n_frames))
        self.n_spin.setToolTip(
            tr(
                "前後平均で偶数枚を指定すると、未来側を1枚多く使います。\n"
                "先頭と末尾では、利用できる画像だけを平均します。"
            )
        )
        self.n_spin.valueChanged.connect(self._on_n)
        form.addRow(tr("平均枚数:"), self.n_spin)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(tr("前後平均"), "centered")
        self.mode_combo.addItem(tr("直前平均"), "trailing")
        mode_index = self.mode_combo.findData(str(self.step.mode))
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.mode_combo.setToolTip(
            tr(
                "前後平均は表示時刻を中心にし、先頭と末尾だけ使用枚数を減らします。\n"
                "直前平均は現在と過去の画像だけを使います。"
            )
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        form.addRow(tr("平均方向:"), self.mode_combo)

        self.weights_combo = QComboBox()
        self.weights_combo.addItem(tr("等重み"), "uniform")
        self.weights_combo.addItem(tr("ガウス重み"), "gaussian")
        weights_index = self.weights_combo.findData(str(getattr(self.step, "weights", "uniform")))
        if weights_index >= 0:
            self.weights_combo.setCurrentIndex(weights_index)
        self.weights_combo.setToolTip(
            tr(
                "［等重み］は単純平均、［ガウス重み］は時間方向のガウシアンブラーで、中心のフレームほど重くします。\n"
                "撮影の端では、使える画像だけで重みを正規化します。"
            )
        )
        self.weights_combo.currentIndexChanged.connect(self._on_weights)
        form.addRow(tr("重み付け:"), self.weights_combo)

        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.05, 20.0)
        self.sigma_spin.setDecimals(2)
        self.sigma_spin.setSingleStep(0.1)
        self.sigma_spin.setValue(float(getattr(self.step, "sigma_frames", 0.5)))
        self.sigma_spin.setToolTip(
            tr(
                "時間方向のガウシアンの広がり σ（フレーム単位）です。\n"
                "［平均枚数:］は 6σ+1 枚以上にします。少ないとガウシアンが途中で切れます。"
            )
        )
        self.sigma_spin.valueChanged.connect(self._on_sigma)
        form.addRow(tr("時間 σ [frame]:"), self.sigma_spin)
        self._sync_sigma_visibility()

    def _sync_sigma_visibility(self) -> None:
        is_gauss = self.weights_combo.currentData() == "gaussian"
        self.sigma_spin.setVisible(is_gauss)
        lbl = self._params_form.labelForField(self.sigma_spin)
        if lbl is not None:
            lbl.setVisible(is_gauss)

    def _on_n(self, v: int) -> None:
        self.step.n_frames = int(v)
        self.params_changed.emit()

    def _on_mode(self, _index: int) -> None:
        self.step.mode = str(self.mode_combo.currentData())
        self.params_changed.emit()

    def _on_weights(self, _index: int) -> None:
        self.step.weights = str(self.weights_combo.currentData())
        self._sync_sigma_visibility()
        self.params_changed.emit()

    def _on_sigma(self, v: float) -> None:
        self.step.sigma_frames = float(v)
        self.params_changed.emit()


# ============================================================
# FixedPatternRemovalEditor
# ============================================================

class FixedPatternRemovalEditor(StepEditor):
    """Edit the region and estimation settings for fixed-pattern correction.

    ``request_roi_pick`` requests rectangle selection in the processed preview.
    """

    request_roi_pick = Signal()

    def title(self) -> str:
        return tr("固定パターン除去")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, FixedPatternRemovalStep)

        # Rectangular region for fixed-pattern correction.
        self.x_spin = QSpinBox()
        self.x_spin.setToolTip(
            tr(
                "画像左上を原点とする画素座標です。"
            )
        )
        self.x_spin.setRange(0, 2_147_483_647)
        self.x_spin.setValue(int(self.step.roi_x))
        self.x_spin.valueChanged.connect(self._on_roi_x)
        form.addRow(tr("左端 X:"), self.x_spin)

        self.y_spin = QSpinBox()
        self.y_spin.setToolTip(
            tr(
                "画像左上を原点とする画素座標です。"
            )
        )
        self.y_spin.setRange(0, 2_147_483_647)
        self.y_spin.setValue(int(self.step.roi_y))
        self.y_spin.valueChanged.connect(self._on_roi_y)
        form.addRow(tr("上端 Y:"), self.y_spin)

        self.w_spin = QSpinBox()
        self.w_spin.setToolTip(
            tr(
                "幅・高さは画素数です。両方とも1以上で、画像内に収まる範囲を指定してください。"
            )
        )
        self.w_spin.setRange(0, 2_147_483_647)
        self.w_spin.setValue(int(self.step.roi_width))
        self.w_spin.valueChanged.connect(self._on_roi_w)
        form.addRow(tr("幅:"), self.w_spin)

        self.h_spin = QSpinBox()
        self.h_spin.setToolTip(
            tr(
                "幅・高さは画素数です。両方とも1以上で、画像内に収まる範囲を指定してください。"
            )
        )
        self.h_spin.setRange(0, 2_147_483_647)
        self.h_spin.setValue(int(self.step.roi_height))
        self.h_spin.valueChanged.connect(self._on_roi_h)
        form.addRow(tr("高さ:"), self.h_spin)

        pick_btn = self._make_compact_action_button(tr("補正範囲を選択"))
        pick_btn.setToolTip(
            tr("処理後プレビュー上をドラッグして、補正する固定パターンを含む範囲を指定します。")
        )
        pick_btn.clicked.connect(self.request_roi_pick.emit)
        form.addRow(pick_btn)
        self.pick_button = pick_btn

        # --- mode ---
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(tr("自動検出"), "auto_inpaint")
        self.mode_combo.addItem(tr("差し引き"), "subtract")
        self.mode_combo.addItem(tr("範囲全体を補完"), "inpaint")
        mode_index = self.mode_combo.findData(str(self.step.mode))
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.mode_combo.setToolTip(
            tr(
                "自動検出は時間中央値から候補画素を求めて補完し、差し引きは推定した固定成分を引きます。\n"
                "範囲全体の補完は、指定範囲を周囲の画素値から埋めます。いずれの方式も実際の模様を変える場合があります。"
            )
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        form.addRow(tr("除去モード:"), self.mode_combo)

        # Temporal-median samples for automatic detection and subtraction.
        self.n_spin = QSpinBox()
        self.n_spin.setRange(2, 1000)
        self.n_spin.setValue(int(self.step.n_sample_frames))
        self.n_spin.setToolTip(
            tr(
                "時間方向の中央値を求めるため、系列全体から等間隔に抽出する画像数です。\n"
                "自動検出と差し引きで使い、抽出枚数に応じてメモリを使用します。"
            )
        )
        self.n_spin.valueChanged.connect(self._on_n)
        form.addRow(tr("サンプル枚数:"), self.n_spin)

        # --- baseline_mode (subtract only) ---
        self.baseline_combo = QComboBox()
        self.baseline_combo.addItem(tr("近傍"), "local_median")
        self.baseline_combo.addItem(tr("同じ行"), "per_row")
        self.baseline_combo.addItem(tr("画像全体"), "global")
        baseline_index = self.baseline_combo.findData(str(self.step.baseline_mode))
        if baseline_index >= 0:
            self.baseline_combo.setCurrentIndex(baseline_index)
        self.baseline_combo.setToolTip(
            tr(
                "差し引く固定成分の基準を、近傍・同じ行・画像全体の中央値から求めます。\n"
                "［同じ行］と［画像全体］では、範囲外の画素があればその中央値を使います。"
            )
        )
        self.baseline_combo.currentIndexChanged.connect(self._on_baseline_mode)
        form.addRow(tr("基準の求め方:"), self.baseline_combo)

        # Neighborhood width for automatic detection or local-median subtraction.
        self.lmsize_spin = QSpinBox()
        # Spin value 1 is shown as "自動" and stored as 0 (twice the ROI's
        # longest side plus one); positive widths start at 3.
        self.lmsize_spin.setRange(1, 99)
        self.lmsize_spin.setSingleStep(2)
        self.lmsize_spin.setSpecialValueText(tr("自動"))
        stored_size = int(self.step.local_median_size)
        self.lmsize_spin.setValue(1 if stored_size <= 0 else max(3, stored_size))
        self.lmsize_spin.setToolTip(
            tr(
                "基準の中央値を求める近傍窓の幅（画素数）です。偶数は次の奇数として計算します。\n"
                "自動検出と、基準を［近傍］にした差し引きに使います。［自動］は指定範囲の長辺の2倍+1です。"
            )
        )
        self.lmsize_spin.valueChanged.connect(self._on_lmsize)
        form.addRow(tr("近傍窓 [px]:"), self.lmsize_spin)

        # Detection threshold for automatic detection and subtraction.
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 20.0)
        self.threshold_spin.setSingleStep(0.5)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setValue(float(self.step.threshold_sigma))
        self.threshold_spin.setToolTip(
            tr(
                "自動検出・差し引きで、周囲のばらつきに対する検出しきい値の倍率を指定します。\n"
                "0では検出で絞り込まず、指定範囲全体を処理します。"
            )
        )
        self.threshold_spin.valueChanged.connect(self._on_threshold_sigma)
        form.addRow(tr("検出しきい値:"), self.threshold_spin)

        # --- threshold_dilate ---
        self.dilate_spin = QSpinBox()
        self.dilate_spin.setRange(0, 10)
        self.dilate_spin.setValue(int(self.step.threshold_dilate))
        self.dilate_spin.setToolTip(
            tr(
                "検出した範囲を縦横に広げる画素数です。0では広げません。\n"
                "拡張は指定範囲内に限ります。"
            )
        )
        self.dilate_spin.valueChanged.connect(self._on_dilate)
        form.addRow(tr("範囲拡張 [px]:"), self.dilate_spin)

        # Neighborhood radius for both inpainting modes.
        self.inpaint_r_spin = QDoubleSpinBox()
        self.inpaint_r_spin.setRange(1.0, 50.0)
        self.inpaint_r_spin.setSingleStep(0.5)
        self.inpaint_r_spin.setDecimals(1)
        self.inpaint_r_spin.setValue(float(self.step.inpaint_radius))
        self.inpaint_r_spin.setToolTip(
            tr(
                "自動検出または範囲全体の補完で、参照する周囲の画素の距離を指定します。\n"
                "半径は画素単位です。"
            )
        )
        self.inpaint_r_spin.valueChanged.connect(self._on_inpaint_r)
        form.addRow(tr("補完半径 [px]:"), self.inpaint_r_spin)
        self._sync_mode_visibility()

    # ------------------------------------------------------------------
    # Reflect the ROI using the same interface as the BC editor
    # ------------------------------------------------------------------

    def update_roi_from_view(self, x: int, y: int, w: int, h: int) -> None:
        for spin, val in [
            (self.x_spin, x), (self.y_spin, y),
            (self.w_spin, w), (self.h_spin, h),
        ]:
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
        assert isinstance(self.step, FixedPatternRemovalStep)
        self.step.roi_x = x
        self.step.roi_y = y
        self.step.roi_width = w
        self.step.roi_height = h
        self.params_changed.emit()

    # ------------------------------------------------------------------

    def _on_roi_x(self, v: int) -> None:
        self.step.roi_x = int(v)
        self.params_changed.emit()

    def _on_roi_y(self, v: int) -> None:
        self.step.roi_y = int(v)
        self.params_changed.emit()

    def _on_roi_w(self, v: int) -> None:
        self.step.roi_width = int(v)
        self.params_changed.emit()

    def _on_roi_h(self, v: int) -> None:
        self.step.roi_height = int(v)
        self.params_changed.emit()

    def _sync_mode_visibility(self) -> None:
        """The baseline choice is consumed only by subtraction."""
        self._params_form.setRowVisible(
            self.baseline_combo, self.step.mode == "subtract")

    def _on_mode(self, _index: int) -> None:
        self.step.mode = str(self.mode_combo.currentData())
        self._sync_mode_visibility()
        self.params_changed.emit()

    def _on_n(self, v: int) -> None:
        self.step.n_sample_frames = int(v)
        self.params_changed.emit()

    def _on_inpaint_r(self, v: float) -> None:
        self.step.inpaint_radius = float(v)
        self.params_changed.emit()

    def _on_baseline_mode(self, _index: int) -> None:
        self.step.baseline_mode = str(self.baseline_combo.currentData())
        self.params_changed.emit()

    def _on_threshold_sigma(self, v: float) -> None:
        self.step.threshold_sigma = float(v)
        self.params_changed.emit()

    def _on_dilate(self, v: int) -> None:
        self.step.threshold_dilate = int(v)
        self.params_changed.emit()

    def _on_lmsize(self, v: int) -> None:
        self.step.local_median_size = 0 if v <= 1 else int(v)
        self.params_changed.emit()


# ============================================================
# GaussianBlurEditor
# ============================================================

class GaussianBlurEditor(StepEditor):
    def title(self) -> str:
        return tr("ガウシアンブラー")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, GaussianBlurStep)

        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.1, 20.0)
        self.sigma_spin.setSingleStep(0.1)
        self.sigma_spin.setDecimals(2)
        self.sigma_spin.setValue(float(self.step.sigma))
        self.sigma_spin.setToolTip(
            tr(
                "ガウス関数の標準偏差（σ）を画素単位で指定します。\n"
                "値を大きくすると細かい模様もぼけるため、処理後の画像で確認してください。"
            )
        )
        self.sigma_spin.valueChanged.connect(self._on_sigma)
        form.addRow(tr("ぼかし幅 [px]:"), self.sigma_spin)

    def _on_sigma(self, v: float) -> None:
        self.step.sigma = float(v)
        self.params_changed.emit()


# ============================================================
# CLAHEEditor
# ============================================================

class CLAHEEditor(StepEditor):
    def title(self) -> str:
        return tr("局所コントラスト調整")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, CLAHEStep)

        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(0.1, 40.0)
        self.clip_spin.setSingleStep(0.1)
        self.clip_spin.setDecimals(2)
        self.clip_spin.setValue(float(self.step.clip_limit))
        self.clip_spin.setToolTip(
            tr(
                "局所的なコントラスト強調を抑える制限値です。\n"
                "CLAHEの値で、他ソフトの制限値とは尺度が異なる場合があります。\n値が大きいほど制限が緩くなり、ノイズも強調されることがあります。"
            )
        )
        self.clip_spin.valueChanged.connect(self._on_clip)
        form.addRow(tr("強調の上限:"), self.clip_spin)

        self.tile_spin = QSpinBox()
        self.tile_spin.setRange(1, 64)
        self.tile_spin.setValue(int(self.step.tile_grid))
        self.tile_spin.setToolTip(
            tr(
                "画像を縦横それぞれに分割する数です。初期設定の8では8×8領域に分けます。\n"
                "値を大きくすると1領域が小さくなり、より細かい範囲でコントラストを調整します。"
            )
        )
        self.tile_spin.valueChanged.connect(self._on_tile)
        form.addRow(tr("タイル分割数:"), self.tile_spin)

    def _on_clip(self, v: float) -> None:
        self.step.clip_limit = float(v)
        self.params_changed.emit()

    def _on_tile(self, v: int) -> None:
        self.step.tile_grid = int(v)
        self.params_changed.emit()


# ============================================================
# TemporalSpikeRemovalEditor
# ============================================================

class TemporalSpikeRemovalEditor(StepEditor):
    def title(self) -> str:
        return tr("時間方向外れ値除去")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, TemporalSpikeRemovalStep)

        self.ksize_spin = QSpinBox()
        self.ksize_spin.setRange(3, 15)
        self.ksize_spin.setSingleStep(2)
        self.ksize_spin.setValue(int(self.step.spatial_ksize))
        self.ksize_spin.setToolTip(tr("空間中央値フィルタの奇数カーネル幅（例: 3 = 3×3）です。"))
        self.ksize_spin.valueChanged.connect(self._on_ksize)
        form.addRow(tr("中央値幅 [px]:"), self.ksize_spin)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(0.0, 65535.0)
        # Three decimals: after optical density the image values are small.
        self.offset_spin.setDecimals(3)
        self.offset_spin.setSingleStep(1.0)
        self.offset_spin.setValue(float(self.step.base_offset))
        self.offset_spin.setToolTip(
            tr(
                "前後のフレームと周囲の中央値のすべてを、この値より大きく超えた画素を置き換えます。\n"
                "入力の画像と同じ輝度の単位で指定します。"
            )
        )
        self.offset_spin.valueChanged.connect(self._on_offset)
        form.addRow(tr("閾値:"), self.offset_spin)

        self.div_spin = QDoubleSpinBox()
        self.div_spin.setRange(0.1, 10000.0)
        self.div_spin.setDecimals(1)
        self.div_spin.setSingleStep(1.0)
        self.div_spin.setValue(float(self.step.median_divisor))
        self.div_spin.setToolTip(
            tr(
                "閾値に「周囲の中央値 ÷ この値」（小数切り捨て、負の中央値は0）を足し、明るい所ほど判定を厳しくします。\n"
                "値を大きくすると、足す分が小さくなります。"
            )
        )
        self.div_spin.valueChanged.connect(self._on_div)
        self.div_label = WrappingLabel(tr("明るさ比例の除数:"), form_label=True)
        form.addRow(self.div_label, self.div_spin)

        self.pol_combo = QComboBox()
        self.pol_combo.addItem(tr("明るい点"), "bright")
        self.pol_combo.addItem(tr("暗い点"), "dark")
        self.pol_combo.addItem(tr("明暗両方"), "both")
        idx = self.pol_combo.findData(str(self.step.polarity))
        if idx >= 0:
            self.pol_combo.setCurrentIndex(idx)
        self.pol_combo.setToolTip(
            tr(
                "1フレームだけに現れた点を、周囲の中央値に置き換えます。\n"
                "先頭と末尾のフレームは判定できないので、そのまま通します。"
            )
        )
        self.pol_combo.currentIndexChanged.connect(self._on_pol)
        form.addRow(tr("対象:"), self.pol_combo)

        # Shown by the pipeline panel when an earlier step makes the values small.
        self.placement_note = WrappingLabel(tr("値が小さく、この閾値では置換されません"))
        self.placement_note.setStyleSheet(f"color: {theme.c('status_warn')}; font-size: 11px;")
        self.placement_note.setToolTip(
            tr(
                "［光学濃度（OD）］、対数変換、［I0 補正］の後では、画像の値が小さくなります。\n"
                "［閾値:］を画像の値の大きさに合わせて下げてください。"
            )
        )
        self.placement_note.setVisible(False)
        form.addRow(self.placement_note)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        outer = self.layout().contentsMargins()
        form = self._params_form.contentsMargins()
        self.div_label.set_room(
            self.width() - outer.left() - outer.right() - form.left() - form.right()
        )

    def set_placement_note(self, visible: bool) -> None:
        """Show or hide the note that the threshold is too large for the values."""
        self.placement_note.setVisible(bool(visible))

    def _on_ksize(self, v: int) -> None:
        k = int(v)
        if k % 2 == 0:
            k += 1
            self.ksize_spin.blockSignals(True)
            self.ksize_spin.setValue(k)
            self.ksize_spin.blockSignals(False)
        self.step.spatial_ksize = k
        self.params_changed.emit()

    def _on_offset(self, v: float) -> None:
        self.step.base_offset = float(v)
        self.params_changed.emit()

    def _on_div(self, v: float) -> None:
        self.step.median_divisor = float(v)
        self.params_changed.emit()

    def _on_pol(self, _idx: int) -> None:
        self.step.polarity = str(self.pol_combo.currentData())
        self.params_changed.emit()


# ============================================================
# OpticalDensityEditor
# ============================================================

class OpticalDensityEditor(StepEditor):
    def title(self) -> str:
        return tr("光学濃度（OD）")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, OpticalDensityStep)

        # The label, the path field and the two buttons each take a row of
        # their own, so the field uses the full width of a narrow sidebar
        # in every language (beside the label and the buttons it kept only
        # a few characters in Japanese).
        self.bg_label = WrappingLabel(tr("背景パス:"), form_label=True)
        form.addRow(self.bg_label)
        self.bg_edit = QLineEdit(self.step.bg_path)
        self.bg_edit.setMinimumWidth(0)
        self._refresh_bg_tooltip()
        self.bg_edit.editingFinished.connect(self._on_bg_text)
        form.addRow(self.bg_edit)

        bg_row = QHBoxLayout()
        bg_row.addStretch(1)
        btn_file = QPushButton(tr("画像"))
        btn_file.setObjectName("IconButton")
        # Sized to the translated text: a fixed width cut off longer labels.
        btn_file.setMaximumWidth(btn_file.fontMetrics().horizontalAdvance(btn_file.text()) + 16)
        btn_file.setToolTip(tr("単一の背景画像ファイルを選択"))
        btn_file.clicked.connect(self._browse_file)
        bg_row.addWidget(btn_file)

        btn_dir = QPushButton(tr("フォルダ"))
        btn_dir.setObjectName("IconButton")
        btn_dir.setMaximumWidth(btn_dir.fontMetrics().horizontalAdvance(btn_dir.text()) + 16)
        btn_dir.setToolTip(tr("背景画像フォルダを選択"))
        btn_dir.clicked.connect(self._browse_dir)
        bg_row.addWidget(btn_dir)
        self.bg_file_button = btn_file
        self.bg_dir_button = btn_dir
        form.addRow(bg_row)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 10_000_000)
        self.start_spin.setValue(int(self.step.bg_start_1based))
        self.start_spin.setToolTip(tr("フォルダ背景時の開始番号（1始まり）。"))
        self.start_spin.valueChanged.connect(self._on_range)
        form.addRow(tr("開始番号:"), self.start_spin)

        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, 10_000_000)
        self.end_spin.setValue(int(self.step.bg_end_1based))
        self.end_spin.setSpecialValueText(tr("末尾"))
        self.end_spin.setToolTip(tr("フォルダ背景時の終了番号（1始まり、0 は末尾）。"))
        self.end_spin.valueChanged.connect(self._on_range)
        form.addRow(tr("終了番号:"), self.end_spin)

        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 10_000)
        self.step_spin.setValue(int(self.step.bg_step))
        self.step_spin.setToolTip(
            tr("背景フォルダの画像を何枚おきに使うかです。1 はすべて、4 は 4 枚ごとに 1 枚を使います。")
        )
        self.step_spin.valueChanged.connect(self._on_range)
        form.addRow(tr("間隔:"), self.step_spin)

        self.floor_spin = QDoubleSpinBox()
        self.floor_spin.setRange(1e-6, 1e6)
        self.floor_spin.setDecimals(3)
        self.floor_spin.setValue(float(self.step.sample_floor))
        self.floor_spin.setToolTip(tr("試料側の対数下限カウント [count]（既定 1.0）。"))
        self.floor_spin.valueChanged.connect(self._on_floor)
        form.addRow(tr("試料下限:"), self.floor_spin)

        self.summary_label = WrappingLabel()
        self.summary_label.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        form.addRow(self.summary_label)
        self._refresh_summary()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        outer = self.layout().contentsMargins()
        form = self._params_form.contentsMargins()
        self.bg_label.set_room(
            self.width() - outer.left() - outer.right() - form.left() - form.right()
        )

    def _refresh_summary(self) -> None:
        assert isinstance(self.step, OpticalDensityStep)
        bg = (self.step.bg_path or "").strip()
        s = int(self.step.bg_start_1based)
        e = int(self.step.bg_end_1based)
        st = int(self.step.bg_step)
        if not bg:
            if e > 0 and e >= s:
                n = (e - s) // st + 1
                step_txt = tr(" 間隔{step}").format(step=st) if st > 1 else ""
                txt = tr("背景未指定（指定範囲: {start}〜{end}{step_txt} / {n}枚）").format(
                    start=s, end=e, step_txt=step_txt, n=n
                )
            else:
                txt = tr("背景ファイルまたはフォルダを指定してください。")
        else:
            p = Path(bg)
            if p.is_file():
                txt = tr("単一背景ファイル: {name}").format(name=p.name)
            elif p.is_dir():
                try:
                    from src.preprocess.background_loader import select_background_files

                    files, _, s_eff, e_eff = select_background_files(
                        p, start_1based=s, end_1based=e, step=st
                    )
                    step_txt = tr(" 間隔{step}").format(step=st) if st > 1 else ""
                    txt = tr("フォルダ平均: {start}〜{end}{step_txt} ({n}枚)").format(
                        start=s_eff, end=e_eff, step_txt=step_txt, n=len(files)
                    )
                except BackgroundRangeError as exc:
                    txt = tr("背景フォルダは{total}枚です。範囲を{total}枚以内にしてください。").format(
                        total=int(exc.total)
                    )
                except Exception:
                    txt = tr("背景フォルダ範囲が無効です。")
            else:
                txt = tr("指定された背景パスが見つかりません。")
        self.summary_label.set_full_text(txt)

    def _refresh_bg_tooltip(self) -> None:
        """The field's tooltip: the description, then the path in full when one is set."""
        tip = tr("背景画像ファイルまたは背景フォルダを指定し、OD = ln(B) − ln(max(I, 下限)) を計算します。")
        path = (self.step.bg_path or "").strip()
        self.bg_edit.setToolTip(f"{tip}\n{path}" if path else tip)

    def _on_bg_text(self) -> None:
        assert isinstance(self.step, OpticalDensityStep)
        new_path = self.bg_edit.text().strip()
        if new_path != self.step.bg_path:
            self.step.bg_path = new_path
            self.step.invalidate_cache()
            self._refresh_bg_tooltip()
            self._refresh_summary()
            self.params_changed.emit()

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("背景画像を選択"),
            self.step.bg_path or "",
            tr("画像ファイル (*.tif *.tiff *.png *.bmp);;すべてのファイル (*)"),
        )
        if path:
            self.bg_edit.setText(path)
            self._on_bg_text()

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self,
            tr("背景フォルダを選択"),
            self.step.bg_path or "",
        )
        if d:
            self.bg_edit.setText(d)
            self._on_bg_text()

    def _on_range(self, _v: int) -> None:
        assert isinstance(self.step, OpticalDensityStep)
        self.step.bg_start_1based = int(self.start_spin.value())
        self.step.bg_end_1based = int(self.end_spin.value())
        self.step.bg_step = int(self.step_spin.value())
        self.step.invalidate_cache()
        self._refresh_summary()
        self.params_changed.emit()

    def _on_floor(self, v: float) -> None:
        self.step.sample_floor = float(v)
        self.params_changed.emit()


# ============================================================
# SpatialSelfBackgroundEditor
# ============================================================

class SpatialSelfBackgroundEditor(StepEditor):
    def title(self) -> str:
        return tr("ガウシアンブラー減算")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, SpatialSelfBackgroundStep)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(tr("縦横"), "subtract_2d_then_smooth_2d")
        self.mode_combo.addItem(tr("横のみ"), "smooth_2d_then_subtract_x1d")
        idx = self.mode_combo.findData(str(self.step.mode))
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.setToolTip(
            tr(
                "差し引く像のぼかし方です。\n"
                "［横のみ］は横方向にだけぼかした像を引き、縦方向の濃淡は残します。"
            )
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        form.addRow(tr("ぼかす方向:"), self.mode_combo)

        self.bg_sigma_spin = QDoubleSpinBox()
        self.bg_sigma_spin.setRange(0.1, 500.0)
        self.bg_sigma_spin.setDecimals(2)
        self.bg_sigma_spin.setValue(float(self.step.bg_sigma))
        self.bg_sigma_spin.setToolTip(
            tr(
                "この σ のガウシアンでぼかした像を画像から引き、緩やかな濃淡を落とします。\n"
                "スペックルの大きさより十分大きい値にします。"
            )
        )
        self.bg_sigma_spin.valueChanged.connect(self._on_bg_sigma)
        self.bg_sigma_label = WrappingLabel(tr("差し引く σ [px]:"), form_label=True)
        form.addRow(self.bg_sigma_label, self.bg_sigma_spin)

        self.smooth_sigma_spin = QDoubleSpinBox()
        self.smooth_sigma_spin.setRange(0.0, 100.0)
        self.smooth_sigma_spin.setDecimals(2)
        self.smooth_sigma_spin.setSingleStep(0.1)
        # 0 (the minimum) turns smoothing off and is shown by name.
        self.smooth_sigma_spin.setSpecialValueText(tr("平滑なし"))
        self.smooth_sigma_spin.setValue(float(self.step.smooth_sigma))
        self.smooth_sigma_spin.setToolTip(
            tr(
                "画素ごとのノイズを抑える小さいガウシアンブラーです。0 は平滑なしです。\n"
                "平滑ありの結果は、2 つのガウシアンブラーの差に当たります。"
            )
        )
        self.smooth_sigma_spin.valueChanged.connect(self._on_smooth_sigma)
        form.addRow(tr("平滑 σ [px]:"), self.smooth_sigma_spin)

        # Shown only while a loaded settings file fixes a kernel width that
        # differs from the automatic width for its σ.
        self.width_note = WrappingLabel()
        self.width_note.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        self.width_note.setToolTip(
            tr(
                "読み込んだ設定ファイルが、ぼかしの計算の幅を指定しています。\n"
                "σ を変えると、その σ に合う自動の幅に戻ります。"
            )
        )
        form.addRow(self.width_note)
        self._refresh_width_note()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        outer = self.layout().contentsMargins()
        form = self._params_form.contentsMargins()
        room = self.width() - outer.left() - outer.right() - form.left() - form.right()
        self.bg_sigma_label.set_room(room)

    def _file_widths(self) -> list:
        """Return the configured kernel widths that differ from the automatic ones."""
        assert isinstance(self.step, SpatialSelfBackgroundStep)
        widths = []
        bg_ksize = int(self.step.bg_ksize)
        if bg_ksize > 0 and bg_ksize != int(self.step.auto_ksize("bg")):
            widths.append(bg_ksize)
        smooth_ksize = int(self.step.smooth_ksize)
        if (
            float(self.step.smooth_sigma) > 0
            and smooth_ksize > 0
            and smooth_ksize != int(self.step.auto_ksize("smooth"))
        ):
            widths.append(smooth_ksize)
        return widths

    def _refresh_width_note(self) -> None:
        widths = self._file_widths()
        if widths:
            separator = by_language("・", " / ", " / ")
            self.width_note.set_full_text(
                tr("設定ファイルの幅を使用中（{widths} px）").format(
                    widths=separator.join(str(w) for w in widths)
                )
            )
        else:
            self.width_note.set_full_text("")
        self.width_note.setVisible(bool(widths))

    def _on_mode(self, _idx: int) -> None:
        self.step.mode = str(self.mode_combo.currentData())
        self._refresh_width_note()
        self.params_changed.emit()

    def _on_bg_sigma(self, v: float) -> None:
        # A σ chosen on screen uses the automatic width for that σ.
        self.step.bg_sigma = float(v)
        self.step.bg_ksize = 0
        self._refresh_width_note()
        self.params_changed.emit()

    def _on_smooth_sigma(self, v: float) -> None:
        self.step.smooth_sigma = float(v)
        self.step.smooth_ksize = 0
        self._refresh_width_note()
        self.params_changed.emit()


# ============================================================
# FixedUint16EncodingEditor
# ============================================================

class FixedUint16EncodingEditor(StepEditor):
    def title(self) -> str:
        return tr("固定スケール16 bit OD保存")

    def _build_form(self, form: QFormLayout) -> None:
        assert isinstance(self.step, FixedUint16EncodingStep)

        self.formula_label = WrappingLabel()
        self.formula_label.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        form.addRow(self.formula_label)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(0.0, 65535.0)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setValue(float(self.step.offset))
        self.offset_spin.valueChanged.connect(self._on_formula)
        form.addRow(tr("オフセット:"), self.offset_spin)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(1.0, 65535.0)
        self.scale_spin.setDecimals(1)
        self.scale_spin.setValue(float(self.step.scale))
        self.scale_spin.valueChanged.connect(self._on_formula)
        form.addRow(tr("倍率:"), self.scale_spin)

        self.comp_combo = QComboBox()
        self.comp_combo.addItem(tr("Deflate + Predictor=2"), "deflate_pred2")
        self.comp_combo.addItem(tr("Deflate"), "deflate")
        self.comp_combo.addItem(tr("非圧縮"), "none")
        idx = self.comp_combo.findData(str(self.step.compression_mode))
        if idx >= 0:
            self.comp_combo.setCurrentIndex(idx)
        self.comp_combo.currentIndexChanged.connect(self._on_comp)
        form.addRow(tr("TIFF圧縮:"), self.comp_combo)

        self.preserve_box = WrappingCheckBox(tr("元ファイル名を維持"))
        self.preserve_box.setChecked(bool(self.step.preserve_source_filenames))
        self.preserve_box.toggled.connect(self._on_flags)
        form.addRow(self.preserve_box)

        self.provenance_box = WrappingCheckBox(tr("処理の記録をTIFFに書く"))
        self.provenance_box.setChecked(bool(self.step.embed_provenance_description))
        self.provenance_box.setToolTip(
            tr("元のファイル名、保存の式、時間平均に使った範囲などを、各TIFFのImageDescriptionに書きます。")
        )
        self.provenance_box.toggled.connect(self._on_flags)
        form.addRow(self.provenance_box)

        # Out-of-range values always stop the export. The option appears only
        # for a settings file that turned it off, so that it can be turned on again.
        self.fail_clip_box: Optional[WrappingCheckBox] = None
        if not bool(self.step.fail_on_clip):
            self.fail_clip_box = WrappingCheckBox(tr("範囲外 (0〜65535) でエラー停止"))
            self.fail_clip_box.setChecked(False)
            self.fail_clip_box.toggled.connect(self._on_flags)
            form.addRow(self.fail_clip_box)

        self.fixed_warning = WrappingLabel()
        self.fixed_warning.setStyleSheet(f"color: {theme.c('status_warn')}; font-size: 11px;")
        self.fixed_warning.setVisible(False)
        form.addRow(self.fixed_warning)
        self._refresh_formula_label()

    def set_fixed_uint16_warning(self, message: str) -> None:
        self.fixed_warning.set_full_text(message)
        self.fixed_warning.setVisible(bool(message))

    def _refresh_formula_label(self) -> None:
        off = float(self.step.offset)
        sc = float(self.step.scale)
        off_s = str(int(off)) if off.is_integer() else f"{off:g}"
        sc_s = str(int(sc)) if sc.is_integer() else f"{sc:g}"
        self.formula_label.set_full_text(
            tr("変換式: Q = rint({off} + {sc} × S)").format(off=off_s, sc=sc_s)
        )

    def _on_formula(self, _v: float) -> None:
        self.step.offset = float(self.offset_spin.value())
        self.step.scale = float(self.scale_spin.value())
        self._refresh_formula_label()
        self.params_changed.emit()

    def _on_comp(self, _idx: int) -> None:
        self.step.compression_mode = str(self.comp_combo.currentData())
        self.params_changed.emit()

    def _on_flags(self, _checked: bool) -> None:
        self.step.preserve_source_filenames = bool(self.preserve_box.isChecked())
        self.step.embed_provenance_description = bool(self.provenance_box.isChecked())
        if self.fail_clip_box is not None:
            self.step.fail_on_clip = bool(self.fail_clip_box.isChecked())
        self.params_changed.emit()


# ============================================================
# Factory
# ============================================================

def make_editor(step: Step, parent: Optional[QWidget] = None) -> StepEditor:
    if isinstance(step, I0CorrectionStep):
        return I0CorrectionEditor(step, parent)
    if isinstance(step, OpticalDensityStep):
        return OpticalDensityEditor(step, parent)
    if isinstance(step, OutlierRemovalStep):
        return OutlierRemovalEditor(step, parent)
    if isinstance(step, TemporalSpikeRemovalStep):
        return TemporalSpikeRemovalEditor(step, parent)
    if isinstance(step, BCAdjustStep):
        return BCAdjustEditor(step, parent)
    if isinstance(step, LogTransformStep):
        return LogTransformEditor(step, parent)
    if isinstance(step, TemporalAverageStep):
        return TemporalAverageEditor(step, parent)
    if isinstance(step, SpatialSelfBackgroundStep):
        return SpatialSelfBackgroundEditor(step, parent)
    if isinstance(step, GaussianBlurStep):
        return GaussianBlurEditor(step, parent)
    # Fixed pattern removal
    if isinstance(step, FixedPatternRemovalStep):
        return FixedPatternRemovalEditor(step, parent)
    # Local contrast enhancement
    if isinstance(step, CLAHEStep):
        return CLAHEEditor(step, parent)
    if isinstance(step, FixedUint16EncodingStep):
        return FixedUint16EncodingEditor(step, parent)
    raise ValueError(f"No editor registered for step type: {type(step).__name__}")
