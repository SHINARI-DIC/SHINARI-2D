"""Shared GUI controls for progress, playback, tabs, and parameter input.

Project-save helpers temporarily disable the owning application window.
"""

from __future__ import annotations

import math
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QObject, QRectF, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QValidator

from src.gui import theme
from src.i18n import tr
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QBoxLayout,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


# ============================================================
# Project-save input lock
# ============================================================

_PROJECT_SAVE_LOCK_OWNER_ATTR = "_shinari_project_save_lock_owner"
_PROJECT_SAVE_LOCK_ENABLED_ATTR = "_shinari_project_save_lock_was_enabled"


def _project_save_lock_scope(source: QWidget) -> QWidget:
    """Return the top-level window whose input must stop during a save."""
    scope = source.window()
    return scope if isinstance(scope, QWidget) else source


def acquire_project_save_ui_lock(source: QWidget, owner: object) -> bool:
    """Disable one application window while *owner* saves a project.

    The owner identity keeps a deferred finite-strain calculation and the
    following archive write under one lock. It also prevents a stale worker's
    delayed completion signal from enabling a newer save operation.
    """
    if owner is None:
        raise ValueError("project-save UI lock owner must not be None")
    scope = _project_save_lock_scope(source)
    active_owner = getattr(scope, _PROJECT_SAVE_LOCK_OWNER_ATTR, None)
    if active_owner is owner:
        return True
    if active_owner is not None:
        return False
    setattr(scope, _PROJECT_SAVE_LOCK_ENABLED_ATTR, scope.isEnabled())
    setattr(scope, _PROJECT_SAVE_LOCK_OWNER_ATTR, owner)
    scope.setEnabled(False)
    return True


def release_project_save_ui_lock(source: QWidget, owner: object) -> bool:
    """Restore input only when *owner* still owns the project-save lock."""
    scope = _project_save_lock_scope(source)
    if getattr(scope, _PROJECT_SAVE_LOCK_OWNER_ATTR, None) is not owner:
        return False
    was_enabled = bool(
        getattr(scope, _PROJECT_SAVE_LOCK_ENABLED_ATTR, True)
    )
    delattr(scope, _PROJECT_SAVE_LOCK_OWNER_ATTR)
    delattr(scope, _PROJECT_SAVE_LOCK_ENABLED_ATTR)
    scope.setEnabled(was_enabled)
    return True


# ============================================================
# SectionTabBar / SectionTabWidget -- section-colored tabs
# ============================================================

class SectionTabBar(QTabBar):
    """Paint tabs using per-tab accents and the current theme's background colors.

    Selected tabs use an accent fill and background-colored text; other tabs
    use the tab background and accent text. QTabBar supplies the geometry.
    """

    def __init__(self, accents: List[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._accents = list(accents) or [theme.c("accent_bright")]

    def accent_for_index(self, index: int) -> str:
        return self._accents[index % len(self._accents)]

    def paintEvent(self, event) -> None:  # type: ignore[override]
        t = theme.current_theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        radius = 4.0
        for i in range(self.count()):
            rect = self.tabRect(i)
            if not rect.isValid() or not rect.intersects(event.rect()):
                continue
            r = QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5)
            accent = QColor(self.accent_for_index(i))
            selected = (i == self.currentIndex())
            enabled = self.isTabEnabled(i)

            # Tab shape rounded only at the top corners (matches the QSS
            # border-top-*-radius: 4px)
            path = QPainterPath()
            path.addRoundedRect(r, radius, radius)
            lower = QPainterPath()
            lower.addRect(QRectF(r.x(), r.y() + r.height() / 2.0,
                                 r.width(), r.height() / 2.0))
            path = path.united(lower)

            if not enabled:
                p.fillPath(path, QColor(t.bg_base))
                p.setPen(QColor(t.text_muted))
            elif selected:
                p.fillPath(path, accent)
                p.setPen(QColor(t.bg_base))
            else:
                p.fillPath(path, QColor(t.bg_tab))
                p.setPen(QPen(QColor(t.border), 1.0))
                p.drawPath(path)
                p.setPen(accent)

            font = p.font()
            font.setBold(selected)
            p.setFont(font)
            p.drawText(rect, Qt.AlignCenter, self.tabText(i))
        p.end()


class SectionTabWidget(QTabWidget):
    """Use accents in tab order, cycling the sequence when there are more tabs."""

    def __init__(self, accents: List[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._section_bar = SectionTabBar(accents, self)
        self.setTabBar(self._section_bar)


# ============================================================
# WheelGuard -- disables the mouse wheel on parameter widgets
# ============================================================

_SPINBOX_WIDTH_PAD_PX = 68
_SPINBOX_MIN_AUTO_WIDTH = 64
_SPINBOX_MAX_AUTO_WIDTH = 220


def _spinbox_display_texts(spin: QAbstractSpinBox) -> List[str]:
    texts = [spin.text()]
    special = spin.specialValueText()
    if special:
        texts.append(special)

    if isinstance(spin, (QSpinBox, QDoubleSpinBox)):
        prefix = spin.prefix()
        suffix = spin.suffix()
        for value in (spin.value(), spin.minimum(), spin.maximum()):
            try:
                texts.append(f"{prefix}{spin.textFromValue(value)}{suffix}")
            except Exception:
                texts.append(f"{prefix}{value}{suffix}")
    return [t for t in texts if t]


def _required_spinbox_width(spin: QAbstractSpinBox) -> int:
    metrics = spin.fontMetrics()
    text_w = max((metrics.horizontalAdvance(t) for t in _spinbox_display_texts(spin)), default=0)
    if text_w <= 0:
        return _SPINBOX_MIN_AUTO_WIDTH
    return max(
        _SPINBOX_MIN_AUTO_WIDTH,
        min(_SPINBOX_MAX_AUTO_WIDTH, text_w + _SPINBOX_WIDTH_PAD_PX),
    )


def _ensure_spinbox_text_width(spin: QAbstractSpinBox) -> None:
    if spin.property("_shinari_spin_width_busy"):
        return
    spin.setProperty("_shinari_spin_width_busy", True)
    try:
        needed = _required_spinbox_width(spin)
        max_default = 16777215
        was_fixed = 0 < spin.minimumWidth() == spin.maximumWidth() < max_default
        if was_fixed:
            if spin.minimumWidth() < needed:
                spin.setFixedWidth(needed)
        else:
            if spin.maximumWidth() < needed:
                spin.setMaximumWidth(needed)
            if spin.minimumWidth() < needed:
                spin.setMinimumWidth(needed)

        if not spin.property("_shinari_spin_width_connected") and hasattr(spin, "valueChanged"):
            spin.valueChanged.connect(lambda *_args, w=spin: _ensure_spinbox_text_width(w))
            spin.setProperty("_shinari_spin_width_connected", True)
    finally:
        spin.setProperty("_shinari_spin_width_busy", False)


# ============================================================
# Integer fields that hold only accepted values
# ============================================================

def _step_spin(spin: QSpinBox, target_of: Callable[[int], int]) -> None:
    """Step *spin* to ``target_of(value)`` and signal once, as Qt's stepBy does.

    Text still being typed (not yet taken in) is read first without a signal.
    When that text is not an acceptable number, the field takes it in but does
    not step. ``textChanged`` and ``valueChanged`` follow once, only when the
    value changed, so a step never reports the typed value and then the
    stepped one.
    """
    old = spin.value()
    line = spin.lineEdit()
    text = line.displayText()
    special = spin.specialValueText()
    if special and old == spin.minimum():
        shown = special
    else:
        shown = spin.prefix() + spin.textFromValue(old) + spin.suffix()
    pending = text != shown
    step = True
    if pending:
        state = spin.validate(text, line.cursorPosition())
        if isinstance(state, tuple):
            state = state[0]
        step = state == QValidator.State.Acceptable
    blocked = spin.blockSignals(True)
    try:
        if pending:
            spin.interpretText()
        if step:
            spin.setValue(target_of(spin.value()))
    finally:
        spin.blockSignals(blocked)
    value = spin.value()
    if value != old:
        spin.textChanged.emit(line.displayText())
        spin.valueChanged.emit(value)
    spin.selectAll()


class SnapSpinBox(QSpinBox):
    """Integer field that moves every entry to the nearest accepted value.

    Typed text, the arrows, the wheel and ``setValue`` share one rule: the
    value is raised to ``max(minimum(), floor)``, then moved up by 1 when its
    parity is wrong (down by 1 only when up would pass the maximum).
    ``parity=1`` keeps odd values, ``0`` even values and ``None`` any integer.
    With a parity, keep the minimum, the maximum and the floor of that parity,
    so that Qt's own range clamping cannot break it.

    The floor is a dynamic lower limit set by a related field. It is not
    Qt's minimum: a typed value below the floor is raised to the floor, while
    a typed value below the minimum still returns to the previous value.
    """

    def __init__(self, parity: Optional[int] = None,
                 parent: Optional[QWidget] = None) -> None:
        if parity not in (None, 0, 1):
            raise ValueError("parity must be None, 0 or 1")
        super().__init__(parent)
        self._parity: Optional[int] = parity
        self._floor: Optional[int] = None
        if parity is not None:
            self.setSingleStep(2)

    def parity(self) -> Optional[int]:
        return self._parity

    def floor(self) -> Optional[int]:
        return self._floor

    def set_floor(self, value: Optional[int]) -> bool:
        """Set the dynamic lower limit (``None`` removes it).

        Raise the current value when it is below the new limit, through
        ``setValue``. Return True when the value moved. An unmoved value is
        not assigned again, because ``setValue`` rewrites the text the user
        may still be typing.
        """
        self._floor = None if value is None else int(value)
        old = self.value()
        if self._snap(old) == old:
            return False
        self.setValue(old)
        return self.value() != old

    def _lower_limit(self) -> int:
        floor = getattr(self, "_floor", None)
        return self.minimum() if floor is None else max(self.minimum(), floor)

    def _snap(self, value: int) -> int:
        upper = self.maximum()
        snapped = min(max(int(value), self._lower_limit()), upper)
        parity = getattr(self, "_parity", None)
        if parity is not None and snapped % 2 != parity:
            snapped = snapped + 1 if snapped + 1 <= upper else snapped - 1
        return snapped

    def valueFromText(self, text: str) -> int:  # noqa: N802 (Qt override)
        return self._snap(super().valueFromText(text))

    def setValue(self, value: int) -> None:  # noqa: N802 (Qt override)
        super().setValue(self._snap(value))

    def stepBy(self, steps: int) -> None:  # noqa: N802 (Qt override)
        # Qt's own stepBy assigns the value internally and would skip the
        # floor, so the arrows, the wheel and Page Up/Down step here.
        delta = int(steps) * self.singleStep()
        _step_spin(self, lambda current: current + delta)

    def stepEnabled(self):  # noqa: N802 (Qt override)
        flags = QAbstractSpinBox.StepEnabledFlag.StepNone
        if self.isReadOnly():
            return flags
        value = self.value()
        if value < self.maximum():
            flags |= QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        if value > self._lower_limit():
            flags |= QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags


def normalized_range_end(start: int, end: int, maximum: int) -> int:
    """Return a frame-range end that is -1 (to the last frame) or above *start*.

    An end above *maximum* is first limited to *maximum*. A negative end is
    -1. An end from 0 to *start* becomes ``start + 1``, or -1 when
    ``start + 1`` would pass *maximum*.
    """
    start = int(start)
    maximum = int(maximum)
    end = min(int(end), maximum)
    if end < 0:
        return -1
    if end > start:
        return end
    return start + 1 if start + 1 <= maximum else -1


class RangeEndSpinBox(QSpinBox):
    """End field of a frame range: -1 for the last frame, else above the start.

    The field reads the start field each time instead of keeping its own lower
    limit, so the two cannot get out of step. Call ``follow_start`` after the
    start changes to raise an end that the start has reached.
    """

    def __init__(self, start_spin: QSpinBox,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._start_spin = start_spin

    def _normalized(self, value: int) -> int:
        start_spin = getattr(self, "_start_spin", None)
        if start_spin is None:
            return int(value)
        return normalized_range_end(start_spin.value(), value, self.maximum())

    def valueFromText(self, text: str) -> int:  # noqa: N802 (Qt override)
        return self._normalized(super().valueFromText(text))

    def setValue(self, value: int) -> None:  # noqa: N802 (Qt override)
        super().setValue(self._normalized(value))

    def stepBy(self, steps: int) -> None:  # noqa: N802 (Qt override)
        # The arrows move between "to the last frame" (-1) and the numbers
        # after the start.
        delta = int(steps) * self.singleStep()

        def _target(current: int) -> int:
            start = int(self._start_spin.value())
            if current < 0:
                return start + delta if delta > 0 else -1
            target = current + delta
            return -1 if target <= start else target

        _step_spin(self, _target)

    def stepEnabled(self):  # noqa: N802 (Qt override)
        flags = QAbstractSpinBox.StepEnabledFlag.StepNone
        if self.isReadOnly():
            return flags
        value = self.value()
        if value < 0:
            if int(self._start_spin.value()) + 1 <= self.maximum():
                flags |= QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
            return flags
        if value < self.maximum():
            flags |= QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        flags |= QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags

    def follow_start(self) -> bool:
        """Re-apply the rule after the start changed; True when the end moved.

        An unmoved end is not assigned again, so text being typed stays.
        """
        old = self.value()
        if self._normalized(old) == old:
            return False
        self.setValue(old)
        return self.value() != old


class WheelGuard(QObject):
    """Block wheel changes on spin boxes, combo boxes, and sliders.

    Forward wheel events to the parent for scroll handling. Other controls,
    including scrollbars and image views, retain their own wheel handling.
    The filter also increases spin-box widths using their displayed text and
    range limits.
    """

    def _apply_spinbox_widths(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        for widget in app.allWidgets():
            if isinstance(widget, QAbstractSpinBox):
                _ensure_spinbox_text_width(widget)

    def eventFilter(self, obj, ev):  # type: ignore[override]
        if (isinstance(obj, QAbstractSpinBox)
                and ev.type() in (QEvent.Type.Polish, QEvent.Type.Show,
                                  QEvent.Type.FontChange, QEvent.Type.StyleChange)):
            _ensure_spinbox_text_width(obj)
        if (ev.type() == QEvent.Type.Wheel
                and isinstance(obj, (QAbstractSpinBox, QComboBox, QSlider))):
            if not obj.isEnabled():
                # A disabled control already ignores the wheel, so Qt passes the
                # event up to the scroll area. Forwarding it here would stop at
                # a disabled parent and leave a locked page unable to scroll.
                return False
            parent = obj.parentWidget()
            if parent is not None:
                # Forward to the parent so an enclosing scroll area can handle the event.
                QApplication.sendEvent(parent, ev)
            return True   # Do not deliver to the widget itself -- the value does not change
        return False


def install_wheel_guard(app: QApplication) -> None:
    """Install the application filter once and update existing spin-box widths."""
    if app is None:
        return
    guard = getattr(app, "_shinari_wheel_guard", None)
    if guard is None:
        guard = WheelGuard(app)
        app.installEventFilter(guard)
        app._shinari_wheel_guard = guard   # hold a reference (prevent GC) + idempotency flag
    guard._apply_spinbox_widths()


class ViewportWidthScrollArea(QScrollArea):
    """Scroll area that reports changes of its visible width.

    Contents that choose a compact or a full form by the room available listen
    here; a scrollbar appearing does not count as a change of that width.
    """

    viewport_width_changed = Signal(int)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.viewport_width_changed.emit(event.size().width())


def fit_combo_popup_width(combo: QComboBox) -> None:
    """Set the popup's minimum width from its labels and style margins.

    Call after updating items. The closed combo's width remains under layout
    control; available screen space may still limit the popup.
    """

    view = combo.view()
    metrics = view.fontMetrics()
    text_width = max(
        (metrics.horizontalAdvance(combo.itemText(i))
         for i in range(combo.count())),
        default=0,
    )
    style = combo.style()
    scrollbar_width = style.pixelMetric(
        QStyle.PixelMetric.PM_ScrollBarExtent, None, combo)
    frame_width = style.pixelMetric(
        QStyle.PixelMetric.PM_DefaultFrameWidth, None, combo)
    popup_padding = 24
    view.setMinimumWidth(max(
        combo.width(),
        text_width + scrollbar_width + 2 * frame_width + popup_padding,
    ))


# ============================================================
# BusyOverlay
# ============================================================

class _Spinner(QWidget):
    """Animated ring of line segments."""

    def __init__(self, parent: Optional[QWidget] = None, size: int = 56) -> None:
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start(60)

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, _ev) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        cx = self._size / 2
        cy = self._size / 2
        radius = self._size / 2 - 6
        n = 12
        for i in range(n):
            angle = (self._angle + i * (360 / n)) % 360
            alpha = int(40 + 215 * (i / n))
            color = QColor(theme.c('accent_bright'))
            color.setAlpha(alpha)
            pen = QPen(color, 4, Qt.SolidLine, Qt.RoundCap)
            p.setPen(pen)
            import math
            rad = math.radians(angle)
            x1 = cx + math.cos(rad) * (radius - 8)
            y1 = cy + math.sin(rad) * (radius - 8)
            x2 = cx + math.cos(rad) * radius
            y2 = cy + math.sin(rad) * radius
            p.drawLine(int(x1), int(y1), int(x2), int(y2))


class BusyOverlay(QFrame):
    """Show a "processing" state as a semi-transparent overlay on top of the parent widget.

    The overlay covers only its parent. When the parent is narrower or lower
    than the card, the card wraps its text, uses a smaller padding and, if the
    height is still short, hides the spinner, so the whole text stays visible.
    A parent large enough for the card keeps the original layout.

    Usage::
        overlay = BusyOverlay(viewport)
        overlay.show_busy("Analyzing...")
        overlay.update_progress(42, "Frame 42/100")
        overlay.show_busy_indeterminate("Optimizing...")
        overlay.hide_busy()
    """

    cancel_requested = Signal()

    _BAR_MIN_WIDTH = 280
    _CARD_PADDING = 18
    _CARD_SPACING = 10
    _COMPACT_PADDING = 6
    _COMPACT_SPACING = 6
    _COMPACT_MARGIN = 4

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("BusyOverlay")
        self._active: bool = False
        self._animation_enabled: bool = True
        self._compact: bool = False
        # Semi-transparent background
        self.setStyleSheet(
            f"#BusyOverlay {{ background-color: {theme.c('overlay_dim_rgba')};"
            " border-radius: 8px; }"
        )
        self.setAutoFillBackground(False)

        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignCenter)
        outer.setSpacing(14)

        card = QFrame()
        card.setObjectName("BusyOverlayCard")
        # Keep the colors fixed at creation, as before; only the padding changes.
        self._card_style = (
            f"QFrame#BusyOverlayCard {{{{ background-color: {theme.c('bg_panel')}; border: 1px solid {theme.c('accent_bright')};"
            " border-radius: 10px; padding: {pad}px; }}"
        )
        card.setStyleSheet(self._card_style.format(pad=self._CARD_PADDING))
        card_layout = QVBoxLayout(card)
        card_layout.setAlignment(Qt.AlignCenter)
        card_layout.setSpacing(self._CARD_SPACING)
        self._card = card
        self._card_layout = card_layout

        self._spinner = _Spinner(card, size=56)
        spin_row = QHBoxLayout()
        spin_row.setAlignment(Qt.AlignCenter)
        spin_row.addWidget(self._spinner)
        card_layout.addLayout(spin_row)

        self._label = QLabel(tr("処理中…"))
        f = QFont()
        f.setPointSize(11)
        f.setBold(True)
        self._label.setFont(f)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setWordWrap(True)
        self._label.setStyleSheet(f"color: {theme.c('text_primary')};")
        card_layout.addWidget(self._label)

        self._sub_label = QLabel("")
        self._sub_label.setAlignment(Qt.AlignCenter)
        self._sub_label.setWordWrap(True)
        self._sub_label.setStyleSheet(f"color: {theme.c('text_status')}; font-size: 11px;")
        card_layout.addWidget(self._sub_label)

        self._bar = QProgressBar()
        self._bar.setRange(0, 0)  # indeterminate
        self._bar.setMinimumWidth(self._BAR_MIN_WIDTH)
        self._bar.setMaximumWidth(380)
        self._bar.setTextVisible(True)
        card_layout.addWidget(self._bar)

        self._btn_cancel = QPushButton(tr("キャンセル"))
        self._btn_cancel.clicked.connect(self.cancel_requested.emit)
        card_layout.addWidget(self._btn_cancel)

        outer.addWidget(card)

        self.hide()
        # Follow parent resizing
        parent.installEventFilter(self)
        self.setGeometry(parent.rect())

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # type: ignore[override]
        if obj is self.parent() and event.type() == QEvent.Resize:
            self.setGeometry(self.parent().rect())
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._fit_card()

    # ---- Card fitting ----

    def _set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        pad = self._COMPACT_PADDING if compact else self._CARD_PADDING
        self._card.setStyleSheet(self._card_style.format(pad=pad))
        self._card_layout.setSpacing(
            self._COMPACT_SPACING if compact else self._CARD_SPACING)
        # -1 restores the margin given by the style.
        margin = self._COMPACT_MARGIN if compact else -1
        self._card_layout.setContentsMargins(margin, margin, margin, margin)

    def _card_horizontal_chrome(self) -> int:
        self._card.ensurePolished()
        frame = self._card.contentsMargins()
        inner = self._card_layout.contentsMargins()
        return frame.left() + frame.right() + inner.left() + inner.right()

    def _fit_text_widths(self, natural: List[int], avail_w: int) -> None:
        text_w = max(1, avail_w - self._card_horizontal_chrome())
        for label, width in zip((self._label, self._sub_label), natural):
            label.setMinimumWidth(min(width, text_w))
        self._bar.setMinimumWidth(min(self._BAR_MIN_WIDTH, text_w))

    def _fit_card(self) -> None:
        """Keep the whole card, and every line of its text, inside the overlay."""
        outer = self.layout().contentsMargins()
        avail_w = max(1, self.width() - outer.left() - outer.right())
        avail_h = max(1, self.height() - outer.top() - outer.bottom())
        natural = []
        for label in (self._label, self._sub_label):
            # The width of the text without wrapping (lines split only at "\n").
            label.setWordWrap(False)
            natural.append(label.sizeHint().width())
            label.setWordWrap(True)
        widest = max(natural + [self._BAR_MIN_WIDTH])
        self._set_compact(False)
        if widest + self._card_horizontal_chrome() > avail_w:
            self._set_compact(True)
        self._fit_text_widths(natural, avail_w)
        self._card.setMaximumWidth(avail_w)
        self._card.setMinimumHeight(0)
        self._spinner.setVisible(True)
        # The card spans the available width, so its wrapped text needs
        # heightForWidth(avail_w); the size hint alone can cut the last line.
        need = self._card.heightForWidth(avail_w)
        if need > avail_h and not self._compact:
            self._set_compact(True)
            self._fit_text_widths(natural, avail_w)
            need = self._card.heightForWidth(avail_w)
        if need > avail_h:
            self._spinner.setVisible(False)
            need = self._card.heightForWidth(avail_w)
        self._card.setMinimumHeight(min(need, avail_h))
        self.layout().activate()

    def cancel_button(self) -> QPushButton:
        return self._btn_cancel

    # ---- Display control ----

    def show_busy_indeterminate(self, message: str, sub: str = "",
                                 cancellable: bool = True) -> None:
        self._label.setText(message)
        self._sub_label.setText(sub)
        self._bar.setRange(0, 0)
        self._bar.setTextVisible(False)
        self._bar.setValue(0)
        self._btn_cancel.setVisible(cancellable)
        self._show()

    def show_busy(self, message: str, percent: float = 0.0,
                  sub: str = "", cancellable: bool = True) -> None:
        self._label.setText(message)
        self._sub_label.setText(sub)
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(True)
        self._bar.setValue(int(max(0.0, min(100.0, percent))))
        self._btn_cancel.setVisible(cancellable)
        self._show()

    def update_progress(self, percent: float, sub: Optional[str] = None,
                         message: Optional[str] = None) -> None:
        self._bar.setTextVisible(True)
        if self._bar.maximum() == 0:
            self._bar.setRange(0, 100)
        self._bar.setValue(int(max(0.0, min(100.0, percent))))
        changed = False
        if sub is not None and sub != self._sub_label.text():
            self._sub_label.setText(sub)
            changed = True
        if message is not None and message != self._label.text():
            self._label.setText(message)
            changed = True
        if changed and self.isVisible():
            self._fit_card()

    def hide_busy(self) -> None:
        self._spinner.stop()
        self._active = False
        self.hide()

    def set_animation_enabled(self, enabled: bool) -> None:
        """Enable or pause the spinner without changing progress or worker state."""
        self._animation_enabled = bool(enabled)
        if self._active and self._animation_enabled:
            self._spinner.start()
        else:
            self._spinner.stop()

    def is_active(self) -> bool:
        """True while the overlay has an active processing state."""
        return self._active

    def _show(self) -> None:
        self.setGeometry(self.parent().rect())
        self._fit_card()
        self.raise_()
        self.show()
        if self._animation_enabled:
            self._spinner.start()
        self._active = True


# ============================================================
# PlaybackController
# ============================================================

class PlaybackSpeedSlider(QSlider):
    """Horizontal slider that grows from ``minimum`` px with the room it is given.

    It takes the room up to ``preferred`` px first and a third of any room
    beyond that; the playback buttons beside it share the rest.
    """

    def __init__(self, preferred: int, minimum: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Horizontal, parent)
        self._preferred = preferred
        self.extra = 0
        self.setMinimumWidth(minimum)

    def take_room(self, room: int) -> None:
        reach = self._preferred - self.minimumWidth()
        room = max(0, room)
        extra = min(room, reach) + max(0, room - reach) // 3
        if extra != self.extra:
            self.extra = extra
            self.updateGeometry()

    def sizeHint(self):  # noqa: N802 (Qt override)
        hint = super().sizeHint()
        hint.setWidth(self.minimumWidth() + self.extra)
        return hint


class PlaybackBarFrame(QFrame):
    """Frame that keeps two control groups on one row while the width allows."""

    _GROUP_GAP = 16

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._control_row: Optional[QBoxLayout] = None
        self._control_groups: Tuple[QBoxLayout, ...] = ()
        self._grower: Optional[PlaybackSpeedSlider] = None

    def join_control_groups(
        self, first: QBoxLayout, second: QBoxLayout,
        grower: Optional[PlaybackSpeedSlider] = None,
    ) -> QBoxLayout:
        """Return a row holding both groups; a narrow frame stacks them instead.

        Beside each other, the first group takes the width the second leaves.
        ``grower``, a slider in the second group, is offered the width beyond
        both groups' smallest preferred sizes and takes its share of it.
        """
        row = QBoxLayout(QBoxLayout.LeftToRight)
        row.setSpacing(self._GROUP_GAP)
        # Nested layouts would otherwise inherit the wider gap between the groups.
        first.setSpacing(self.layout().spacing())
        second.setSpacing(self.layout().spacing())
        row.addLayout(first, 1)
        row.addLayout(second)
        self._control_row = row
        self._control_groups = (first, second)
        self._grower = grower
        self._fit_control_groups()
        return row

    def _fit_control_groups(self) -> None:
        row = self._control_row
        layout = self.layout()
        if row is None or layout is None:
            return
        margins = layout.contentsMargins()
        sides = margins.left() + margins.right()
        first, second = (group.sizeHint().width() for group in self._control_groups)
        grower = self._grower
        if grower is not None:
            # Decide with the slider at its minimum, without the room it holds.
            second -= grower.extra
        # An explicit minimum lets the frame narrow past the one-row width; the
        # stacked groups may then shrink to their own minimums.
        self.setMinimumWidth(
            max(group.minimumSize().width() for group in self._control_groups) + sides)
        room = self.width() - (first + self._GROUP_GAP + second + sides)
        beside = room >= 0
        if grower is not None:
            # Stacked, the slider stretches across its own row instead.
            grower.take_room(room if beside else 0)
        direction = QBoxLayout.LeftToRight if beside else QBoxLayout.TopToBottom
        if row.direction() != direction:
            row.setDirection(direction)
            row.setSpacing(self._GROUP_GAP if beside else layout.spacing())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit_control_groups()


class PlaybackController(QObject):
    """Timer-driven playback of the loader's zero-based frame indices.

    ``frame_changed(index, image)`` supplies an available frame after a seek
    or timer update. ``state_changed(playing)`` reports play/pause requests.

    Frame positions follow elapsed monotonic time, rather than timer counts.
    Slow decoding or rendering drops intermediate frames without slowing the
    timeline. The default base rate makes one complete sequence ten seconds.
    ``skip`` remains an internal compatibility setting; the GUI uses speed only.
    """

    frame_changed = Signal(int, np.ndarray)
    state_changed = Signal(bool)
    frame_failed = Signal(int, object)
    _background_ready = Signal(object)

    # Nominal timer-rate limit; higher rates increase the source-frame step.
    MAX_TICK_FPS = 60.0

    def __init__(
        self,
        loader,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._total = max(loader.total_frames(), 1)
        self._index = 0
        self._speed = 1.0
        self._skip = 1
        self._fps_target = self._total / 10.0
        self._loop = True
        self._effective_step = 1  # automatically increased once the cap is exceeded
        self._background_provider = None
        self._background_pending = False
        self._presentation_pending = None
        self._clock_start = time.monotonic()
        self._clock_position = 0.0
        self._background_ready.connect(self._on_background_ready)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    # ---- Properties ----

    def total(self) -> int:
        return self._total

    def index(self) -> int:
        return self._index

    def is_playing(self) -> bool:
        return self._timer.isActive()

    def speed(self) -> float:
        return self._speed

    def skip(self) -> int:
        return self._skip

    def loop(self) -> bool:
        """Whether replay restarts at the first frame after the last one."""
        return self._loop

    # ---- Configuration ----

    def set_speed(self, speed: float) -> None:
        speed = float(speed)
        if not math.isfinite(speed) or speed <= 0:
            return
        rate = self._fps_target * speed * self._skip
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(self._total / rate):
            return
        self._reanchor_clock()
        self._speed = speed
        if self.is_playing():
            self._restart_timer()

    def set_skip(self, skip: int) -> None:
        self._reanchor_clock()
        self._skip = max(1, int(skip))
        # Recompute the source-frame step and nominal timer rate.
        if self.is_playing():
            self._restart_timer()

    def set_fps_target(self, fps: float) -> None:
        rate = fps * self._speed * self._skip
        if (math.isfinite(fps) and fps > 0 and math.isfinite(rate) and rate > 0
                and math.isfinite(self._total / rate)):
            self._reanchor_clock()
            self._fps_target = float(fps)
            if self.is_playing():
                self._restart_timer()

    def effective_step(self) -> int:
        """Frames advanced per tick (larger than skip once the cap is exceeded).

        The value follows the current rate, speed, and skip settings even
        while playback is stopped.
        """
        rate = self._playback_rate()
        if rate is not None:
            self._effective_step = int(rate["effective_skip"])
        return self._effective_step

    def _playback_rate(self):
        """Return the shared playback-rate result, or None for invalid settings."""
        if self._fps_target <= 0 or self._speed <= 0:
            return None
        try:
            from src.core.video_exporter import compute_playback_rate
            return compute_playback_rate(
                base_fps=float(self._fps_target),
                speed_multiplier=float(self._speed),
                skip=int(max(1, self._skip)),
                max_rate_fps=float(self.MAX_TICK_FPS),
            )
        except ValueError:
            return None

    def predicted_duration_sec(self) -> float:
        """Estimate the nominal duration of one full sequence in seconds.

        This is not the time remaining from the current index. Timer rounding,
        processing time, and discrete frame selection are not included.
        """
        from src.core.video_exporter import predict_playback_duration
        return predict_playback_duration(
            base_fps=self._fps_target,
            speed_multiplier=self._speed,
            skip=self._skip,
            n_total_frames=self._total,
        )

    def effective_out_fps(self) -> float:
        """Return the nominal output FPS from the shared playback/export settings."""
        try:
            from src.core.video_exporter import compute_playback_rate
            rate = compute_playback_rate(
                base_fps=float(self._fps_target),
                speed_multiplier=float(self._speed),
                skip=int(max(1, self._skip)),
                max_rate_fps=float(self.MAX_TICK_FPS),
            )
            return float(rate["out_fps"])
        except (ValueError, ImportError):
            return 0.0

    def set_loop(self, loop: bool) -> None:
        self._reanchor_clock()
        self._loop = bool(loop)

    def set_presentation_pending_callback(self, callback: Optional[Callable[[], bool]]) -> None:
        """Avoid superseding work until the current numerical frame is ready.

        The clock continues while waiting; the next request catches up to it.
        Manual seeks and exports still use set_index directly.
        """
        self._presentation_pending = callback

    # ---- Operations ----

    def play(self) -> None:
        if self._total <= 1:
            return
        if self.is_playing():
            return
        if not self._loop and self._index == self._total - 1:
            self.set_index(0)
        self._clock_position = float(self._index)
        self._clock_start = time.monotonic()
        self._restart_timer()
        self.state_changed.emit(True)

    def pause(self) -> None:
        self._timer.stop()
        self._clock_position = float(self._index)
        self._clock_start = time.monotonic()
        self.state_changed.emit(False)

    def toggle(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def step(self, delta: int) -> None:
        self.set_index(self._index + delta)

    def background_frame_ready(self, event) -> None:
        """Thread-safe callback supplied to a display-only background provider."""
        self._background_ready.emit(event)

    def set_background_provider(self, provider) -> None:
        """Replace/close a display provider; the original loader stays for export."""
        previous = self._background_provider
        if previous is provider:
            return
        self._background_provider = provider
        self._background_pending = False
        if previous is not None:
            previous.close(wait=False)
        if provider is not None:
            # Only plain Python state is touched after the QObject is destroyed.
            self.destroyed.connect(lambda: provider.close(wait=False))

    @Slot(object)
    def _on_background_ready(self, event) -> None:
        provider = self._background_provider
        if (provider is None or not provider.is_current(event)
                or event.index != self._index):
            return
        self._background_pending = False
        if event.error is not None:
            self.frame_failed.emit(event.index, event.error)
        elif event.frame is not None:
            self.frame_changed.emit(event.index, event.frame)

    def set_index(self, idx: int, emit: bool = True, *, synchronous: bool = False,
                  _keep_clock: bool = False) -> None:
        idx = max(0, min(self._total - 1, idx))
        self._index = idx
        if not _keep_clock:
            self._clock_position = float(idx)
            self._clock_start = time.monotonic()
        provider = self._background_provider
        if not emit:
            self._background_pending = False
            if provider is not None:
                provider.cancel_pending()
            return
        if provider is not None and not synchronous:
            self._background_pending = True
            provider.request(idx, step=self.effective_step())
            return
        self._background_pending = False
        if provider is not None:
            provider.cancel_pending()
        # Explicit export bypass (and the original path without a provider).
        frame = self._loader.get_frame(idx)
        if frame is not None:
            self.frame_changed.emit(idx, frame)

    # ---- Internal ----

    def _position_now(self) -> float:
        if not self.is_playing():
            return float(self._index)
        elapsed = max(0.0, time.monotonic() - self._clock_start)
        position = self._clock_position + elapsed * self._fps_target * self._speed * self._skip
        return position % self._total if self._loop else min(position, float(self._total))

    def _reanchor_clock(self) -> None:
        self._clock_position = self._position_now()
        self._clock_start = time.monotonic()

    def _restart_timer(self) -> None:
        """Poll the clock at up to 60 Hz; slow rates still stop on time."""
        rate = self._playback_rate()
        if rate is None:
            return
        self._effective_step = int(rate["effective_skip"])
        out_fps = float(rate["out_fps"])
        if out_fps <= 0:
            return
        interval_ms = max(1, int(round(1000.0 / self.MAX_TICK_FPS)))
        self._timer.start(interval_ms)

    def _tick(self) -> None:
        if not self.is_playing():
            return
        position = self._position_now()
        if not self._loop and position >= self._total:
            self.pause()
            # Always request the last image, even when a slow prior request
            # was pending. This final request is made only once.
            self.set_index(self._total - 1)
            return
        # Do not indefinitely supersede a slow active decode on every tick.
        # Manual seeks still replace it immediately through set_index().
        if (self._background_pending
                or (self._presentation_pending is not None
                    and self._presentation_pending())):
            return
        new_idx = int(position)
        if new_idx != self._index:
            self.set_index(new_idx, _keep_clock=True)
