"""Before/after previews with synchronized zoom and scrolling.

The image view supports region-of-interest (ROI) selection by dragging and
is adapted from ZoomGraphicsView in src/gui/app_window.py.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QEvent, QPointF, QRectF, QSize, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)

from src.i18n import tr


# ============================================================
# ZoomGraphicsView
# ============================================================

class ZoomGraphicsView(QGraphicsView):
    """Image view supporting mouse-wheel zoom and ROI-select drag."""

    roi_selected = Signal(int, int, int, int)  # (x, y, width, height), image pixels
    zoom_changed = Signal(float, QPointF)      # (factor, pivot scene-coord), for sync
    scrolled = Signal(int, int)                # (h_value, v_value), for sync

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        # The caller can replace these initial frame colors via set_frame_colors().
        self.set_frame_colors(bg="#000", border="#333")
        self._zoom_level = 0
        self._suppress_emit = False

        self._roi_mode = False
        self._roi_start: Optional[QPointF] = None
        self._roi_previous: Optional[QRectF] = None
        self._roi_rect_item: Optional[QGraphicsRectItem] = None

        self.horizontalScrollBar().valueChanged.connect(self._on_scroll)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll)

    def set_frame_colors(self, bg: str, border: str) -> None:
        """Set the view background and border colors."""
        self.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; "
            "border-radius: 6px;"
        )

    # ----------------------------------------------------------

    def set_image(self, qt_img: QImage) -> None:
        pixmap = QPixmap.fromImage(qt_img)
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.sceneBoundingRect())
        if self._zoom_level == 0:
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    # ----------------------------------------------------------
    # Zoom
    # ----------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            # Horizontal-only or zero-delta wheel events do not zoom.
            event.ignore()
            return
        if delta_y > 0:
            factor, self._zoom_level = 1.25, self._zoom_level + 1
        else:
            factor, self._zoom_level = 0.8, self._zoom_level - 1
        pivot = self.mapToScene(event.position().toPoint())
        self._apply_zoom(factor, pivot)
        if not self._suppress_emit:
            self.zoom_changed.emit(factor, pivot)

    def _apply_zoom(self, factor: float, pivot: QPointF) -> None:
        if self._zoom_level > 0:
            self.scale(factor, factor)
            self.centerOn(pivot)
        else:
            self._zoom_level = 0
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def sync_zoom(self, factor: float, pivot: QPointF) -> None:
        """Scale by the same amount in response to a zoom instruction from the paired view."""
        if factor > 1.0:
            self._zoom_level += 1
        else:
            self._zoom_level -= 1
        self._suppress_emit = True
        self._apply_zoom(factor, pivot)
        self._suppress_emit = False

    def _on_scroll(self, _value: int) -> None:
        if self._suppress_emit:
            return
        self.scrolled.emit(
            self.horizontalScrollBar().value(), self.verticalScrollBar().value()
        )

    def sync_scroll(self, h_value: int, v_value: int) -> None:
        self._suppress_emit = True
        self.horizontalScrollBar().setValue(h_value)
        self.verticalScrollBar().setValue(v_value)
        self._suppress_emit = False

    # ----------------------------------------------------------
    # ROI
    # ----------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._zoom_level == 0:
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def set_roi_mode(self, enabled: bool) -> None:
        self._roi_start = None
        self._roi_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.unsetCursor()

    def clear_roi(self) -> None:
        if self._roi_rect_item is not None:
            self._scene.removeItem(self._roi_rect_item)
            self._roi_rect_item = None

    def show_roi(self, x: int, y: int, w: int, h: int) -> None:
        """Display the supplied rectangle in image-pixel coordinates."""
        self.clear_roi()
        rect_item = QGraphicsRectItem(QRectF(x, y, w, h))
        pen = QPen(QColor(255, 200, 0))
        pen.setWidth(2)
        rect_item.setPen(pen)
        rect_item.setBrush(QColor(255, 200, 0, 40))
        self._scene.addItem(rect_item)
        self._roi_rect_item = rect_item

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._roi_mode and event.button() == Qt.LeftButton:
            self._roi_start = self.mapToScene(event.position().toPoint())
            self._roi_previous = QRectF(self._roi_rect_item.rect()) if self._roi_rect_item is not None else None
            self.clear_roi()
            rect_item = QGraphicsRectItem()
            pen = QPen(QColor(255, 200, 0))
            pen.setWidth(2)
            rect_item.setPen(pen)
            rect_item.setBrush(QColor(255, 200, 0, 40))
            self._scene.addItem(rect_item)
            self._roi_rect_item = rect_item
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._roi_mode and self._roi_start is not None and self._roi_rect_item is not None:
            cur = self.mapToScene(event.position().toPoint())
            self._roi_rect_item.setRect(QRectF(self._roi_start, cur).normalized())
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._roi_mode and self._roi_start is not None and self._roi_rect_item is not None:
            cur = self.mapToScene(event.position().toPoint())
            # The scene rectangle is the image.  Dragging past an edge, or into
            # the margin around a fitted image, selects up to that edge so the
            # emitted rectangle always lies inside the image.
            rect = QRectF(self._roi_start, cur).normalized().intersected(
                self._scene.sceneRect())
            self._roi_rect_item.setRect(rect)
            self._roi_start = None
            x, y = int(rect.x()), int(rect.y())
            w, h = int(rect.width()), int(rect.height())
            if w > 0 and h > 0:
                self.roi_selected.emit(x, y, w, h)
            elif self._roi_previous is not None:
                self._roi_rect_item.setRect(self._roi_previous)
            else:
                self.clear_roi()
            self._roi_previous = None
        else:
            super().mouseReleaseEvent(event)


# ============================================================
# PreviewPane: synchronized Before/After display
# ============================================================

def numpy_to_qimage_gray8(arr: np.ndarray) -> QImage:
    """Copy a two-dimensional uint8 array into an independent grayscale QImage.

    Non-contiguous input is converted to contiguous storage internally.
    """
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"expected 2D, got shape {arr.shape}")
    h, w = arr.shape
    arr = np.ascontiguousarray(arr)
    img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    # Copy pixels so the returned image no longer depends on the NumPy buffer.
    return img.copy()


def numpy_to_qimage_rgb8(arr: np.ndarray) -> QImage:
    """Copy a 3-channel uint8 RGB array into an independent QImage."""
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3), got shape {arr.shape}")
    h, w, _ = arr.shape
    arr = np.ascontiguousarray(arr)
    img = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888)
    return img.copy()


class _ElidingComboBox(QComboBox):
    """Combo box that may become narrower than its longest item.

    In a narrow window the current item ends in "…" instead of raising the
    window's minimum width; the open list still shows every item in full.
    While the current item is shortened, its full text is the tooltip.
    """

    _MIN_WIDTH = 120  # px

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # The tooltip is decided here, not in paintEvent: setting it while
        # painting could schedule another paint.
        self.currentIndexChanged.connect(self.refresh_elided_tooltip)
        model = self.model()
        model.rowsInserted.connect(self.refresh_elided_tooltip)
        model.rowsRemoved.connect(self.refresh_elided_tooltip)
        model.dataChanged.connect(self.refresh_elided_tooltip)
        model.modelReset.connect(self.refresh_elided_tooltip)

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), self._MIN_WIDTH), hint.height())

    def _label_option(self) -> QStyleOptionComboBox:
        """Style option whose ``currentText`` is what fits in the text field."""
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        field = self.style().subControlRect(
            QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self
        )
        opt.currentText = self.fontMetrics().elidedText(
            opt.currentText, Qt.ElideRight, max(0, field.width())
        )
        return opt

    def refresh_elided_tooltip(self, *_args) -> None:
        """Show the full current item as the tooltip only while it is elided.

        Call it after changing the current index with signals blocked.
        """
        full = self.currentText()
        shown = self._label_option().currentText
        tip = full if full and shown != full else ""
        if self.toolTip() != tip:
            self.setToolTip(tip)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.refresh_elided_tooltip()

    def changeEvent(self, event) -> None:  # type: ignore[override]
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.refresh_elided_tooltip()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        painter.drawComplexControl(QStyle.CC_ComboBox, opt)
        painter.drawControl(QStyle.CE_ComboBoxLabel, self._label_option())


class PreviewPane(QWidget):
    """Paired before/after previews with a zero-based frame selector."""

    frame_changed = Signal(int)  # Zero-based image index
    after_roi_selected = Signal(int, int, int, int)
    # Upper bound of the export range while no input is open.
    _NO_INPUT_FRAME_LIMIT = 9_999_999

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cached_after_uint8: Optional[np.ndarray] = None
        self._cached_removed_bg_uint8: Optional[np.ndarray] = None
        self._cached_spike_mask: Optional[np.ndarray] = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        # Two panes side by side. The headers share a grid row so both
        # images start at the same height even when the processed side's
        # header takes two lines.
        panes = QGridLayout()
        panes.setHorizontalSpacing(6)
        panes.setVerticalSpacing(2)
        outer.addLayout(panes, stretch=1)

        before_header = QVBoxLayout()
        before_header.setSpacing(2)
        self._before_label = QLabel(tr("原画"))
        before_header.addWidget(self._before_label)
        before_header.addStretch(1)

        # The display selector replaces the ［処理後］ title while it is shown
        # (its first item is ［処理後］); the replaced-pixel count goes on a
        # second line. On one line they made the window wider than 820 px.
        after_header = QVBoxLayout()
        after_header.setSpacing(2)
        title_row = QHBoxLayout()
        self._after_label = QLabel(tr("処理後"))
        title_row.addWidget(self._after_label)
        self.after_mode_combo = _ElidingComboBox()
        self.after_mode_combo.addItem(tr("処理後"), "after")
        self.after_mode_combo.currentIndexChanged.connect(self._on_after_mode_changed)
        self.after_mode_combo.setVisible(False)
        title_row.addWidget(self.after_mode_combo)
        title_row.addStretch(1)
        after_header.addLayout(title_row)
        self.spike_info_label = QLabel("")
        self.spike_info_label.setVisible(False)
        after_header.addWidget(self.spike_info_label)
        after_header.addStretch(1)

        self.view_before = ZoomGraphicsView()
        self.view_after = ZoomGraphicsView()
        panes.addLayout(before_header, 0, 0)
        panes.addLayout(after_header, 0, 1)
        panes.addWidget(self.view_before, 1, 0)
        panes.addWidget(self.view_after, 1, 1)
        panes.setColumnStretch(0, 1)
        panes.setColumnStretch(1, 1)
        panes.setRowStretch(1, 1)

        # Frame slider and optional export range
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel(tr("フレーム")))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.valueChanged.connect(self._on_slider)
        bottom.addWidget(self.slider, stretch=1)
        self.spin = QSpinBox()
        self.spin.setMinimum(0)
        self.spin.setMaximum(0)
        self.spin.valueChanged.connect(self._on_spin)
        bottom.addWidget(self.spin)
        self.total_label = QLabel("/ 0")
        bottom.addWidget(self.total_label)
        outer.addLayout(bottom)

        # The export range has its own row so the window still fits 820 px wide.
        export_row = QHBoxLayout()
        export_label = QLabel(tr("書出し (1始まり):"))
        # The longer label must not raise the window's minimum width above
        # 820 px; it keeps its full width whenever the row has room.
        export_label.setMinimumWidth(1)
        export_row.addWidget(export_label)
        self.export_start_spin = QSpinBox()
        self.export_start_spin.setRange(1, self._NO_INPUT_FRAME_LIMIT)
        self.export_start_spin.setValue(1)
        self.export_start_spin.setToolTip(
            tr(
                "書き出す先頭のフレーム番号です（1始まり。上のフレーム欄は0始まりなので1を足した値）。\n"
                "時間方向の処理は、範囲の外の前後のフレームも使います。"
            )
        )
        export_row.addWidget(self.export_start_spin)
        export_row.addWidget(QLabel("〜"))
        self.export_end_spin = QSpinBox()
        self.export_end_spin.setRange(0, self._NO_INPUT_FRAME_LIMIT)
        self.export_end_spin.setValue(0)
        self.export_end_spin.setSpecialValueText(tr("末尾"))
        self.export_end_spin.setToolTip(
            tr("書き出す終了フレーム番号（1始まり）。0 は末尾まで書き出します。")
        )
        export_row.addWidget(self.export_end_spin)
        export_row.addStretch(1)
        outer.addLayout(export_row)

        # Zoom / scroll sync
        self.view_before.zoom_changed.connect(self.view_after.sync_zoom)
        self.view_after.zoom_changed.connect(self.view_before.sync_zoom)
        self.view_before.scrolled.connect(self.view_after.sync_scroll)
        self.view_after.scrolled.connect(self.view_before.sync_scroll)

        # Relay the ROI selection from After
        self.view_after.roi_selected.connect(self.after_roi_selected.emit)

    # ----------------------------------------------------------

    def set_frame_colors(self, bg: str, border: str) -> None:
        """Set the background and border colors of both image views."""
        self.view_before.set_frame_colors(bg=bg, border=border)
        self.view_after.set_frame_colors(bg=bg, border=border)

    # ----------------------------------------------------------

    def set_total_frames(self, n: int) -> None:
        n = max(0, n)
        for view in (self.view_before, self.view_after):
            view._zoom_level = 0
            view.fitInView(view.scene().sceneRect(), Qt.KeepAspectRatio)
        upper = max(0, n - 1)
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setMaximum(upper)
        self.spin.setMaximum(upper)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        self.total_label.setText(f"/ {upper}")
        # The 1-based export range cannot go past the last frame of the input.
        limit = n if n > 0 else self._NO_INPUT_FRAME_LIMIT
        self.export_start_spin.setMaximum(max(1, limit))
        self.export_end_spin.setMaximum(limit)

    def current_index(self) -> int:
        return int(self.slider.value())

    def set_current_index(self, idx: int) -> None:
        self.slider.setValue(int(idx))

    def export_frame_range(self) -> tuple[int, int]:
        """Return ``(frame_start_1based, frame_end_1based)`` (0 = through end)."""
        return int(self.export_start_spin.value()), int(self.export_end_spin.value())

    def set_export_frame_range(self, start_1based: int, end_1based: int) -> None:
        self.export_start_spin.setValue(max(1, int(start_1based)))
        self.export_end_spin.setValue(max(0, int(end_1based)))

    def set_available_after_modes(self, *, has_removed_bg: bool, has_spike_mask: bool) -> None:
        """Show diagnostic preview modes only when the corresponding steps are enabled."""
        prev_mode = self.after_mode_combo.currentData() or "after"
        items = [(tr("処理後"), "after")]
        if has_removed_bg:
            items.append((tr("除去した低周波像"), "removed_bg"))
        if has_spike_mask:
            items.append((tr("置換位置"), "spike_mask"))

        self.after_mode_combo.blockSignals(True)
        self.after_mode_combo.clear()
        for label, key in items:
            self.after_mode_combo.addItem(label, key)
        idx = self.after_mode_combo.findData(prev_mode)
        self.after_mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.after_mode_combo.blockSignals(False)
        self.after_mode_combo.refresh_elided_tooltip()

        show_selector = bool(has_removed_bg or has_spike_mask)
        self.after_mode_combo.setVisible(show_selector)
        self._after_label.setVisible(not show_selector)
        # Keep ［原画］ level with the selector's text.
        self._before_label.setMinimumHeight(
            self.after_mode_combo.sizeHint().height() if show_selector else 0
        )
        self.spike_info_label.setVisible(bool(has_spike_mask))
        if not has_spike_mask:
            self.spike_info_label.setText("")
        self._render_current_after_mode()

    def set_before_image(self, arr_uint8: np.ndarray) -> None:
        self.view_before.set_image(numpy_to_qimage_gray8(arr_uint8))

    def set_after_image(self, arr_uint8: np.ndarray) -> None:
        self._cached_after_uint8 = arr_uint8
        self._cached_removed_bg_uint8 = None
        self._cached_spike_mask = None
        self._render_current_after_mode()

    def set_after_diagnostics(
        self,
        *,
        after_uint8: np.ndarray,
        removed_bg_uint8: Optional[np.ndarray] = None,
        spike_mask: Optional[np.ndarray] = None,
        spike_count: Optional[int] = None,
        spike_unassessed: bool = False,
    ) -> None:
        self._cached_after_uint8 = after_uint8
        self._cached_removed_bg_uint8 = removed_bg_uint8
        self._cached_spike_mask = spike_mask
        if spike_unassessed:
            self.spike_info_label.setText(tr("未評価（前後フレームなし）"))
        elif spike_count is not None:
            self.spike_info_label.setText(tr("置換: {n} px").format(n=int(spike_count)))
        else:
            self.spike_info_label.setText("")
        self._render_current_after_mode()

    def _on_after_mode_changed(self, _index: int) -> None:
        self._render_current_after_mode()

    def _render_current_after_mode(self) -> None:
        mode = self.after_mode_combo.currentData() or "after"
        if mode == "removed_bg" and self._cached_removed_bg_uint8 is not None:
            self.view_after.set_image(numpy_to_qimage_gray8(self._cached_removed_bg_uint8))
            return
        if mode == "spike_mask" and self._cached_after_uint8 is not None:
            base = np.asarray(self._cached_after_uint8, dtype=np.uint8)
            if (
                self._cached_spike_mask is not None
                and self._cached_spike_mask.shape == base.shape
            ):
                rgb = np.stack([base, base, base], axis=-1)
                mask = np.asarray(self._cached_spike_mask, dtype=bool)
                rgb[mask, 0] = 255
                rgb[mask, 1] = 64
                rgb[mask, 2] = 64
                self.view_after.set_image(numpy_to_qimage_rgb8(rgb))
                return
        if self._cached_after_uint8 is not None:
            self.view_after.set_image(numpy_to_qimage_gray8(self._cached_after_uint8))

    def set_after_roi_mode(self, enabled: bool) -> None:
        self.view_after.set_roi_mode(enabled)

    def show_after_roi(self, x: int, y: int, w: int, h: int) -> None:
        self.view_after.show_roi(x, y, w, h)

    def clear_after_roi(self) -> None:
        self.view_after.clear_roi()

    # ----------------------------------------------------------

    def _on_slider(self, value: int) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.frame_changed.emit(value)

    def _on_spin(self, value: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.frame_changed.emit(value)
