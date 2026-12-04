"""Display the processed frame's pixel-value distribution with QPainter.

The histogram uses finite values before conversion to an 8-bit preview.
Bar heights are relative to the largest bin count.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.i18n import tr


class HistogramWidget(QWidget):
    """Histogram with markers for the brightness/contrast (B&C) display range."""

    NBINS = 128
    # Qt's documented default maximum widget dimension (QWIDGETSIZE_MAX).
    _NO_MAX_HEIGHT = 16777215
    # Keep the empty-state height within 90 pixels.
    _EMPTY_MAX_HEIGHT = 90

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._counts: Optional[np.ndarray] = None
        self._edges: Optional[np.ndarray] = None
        self._bc_min: Optional[float] = None
        self._bc_max: Optional[float] = None
        self.setMinimumHeight(80)
        # Fill horizontal space and allow vertical resizing within the height limits.
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMaximumHeight(self._EMPTY_MAX_HEIGHT)
        # Default dark colors; set_theme_colors() applies the active theme.
        self._bg_color = "#181818"
        self._border_color = "#333"
        self._empty_text_color = "#666"
        self._label_color = "#ddd"
        self._apply_frame_style()

    def set_theme_colors(
        self,
        bg: str,
        border: str,
        empty_text: str,
        label: str,
    ) -> None:
        """Apply theme colors to the frame and text, then request a repaint."""
        self._bg_color = bg
        self._border_color = border
        self._empty_text_color = empty_text
        self._label_color = label
        self._apply_frame_style()
        self.update()

    def _apply_frame_style(self) -> None:
        self.setStyleSheet(
            f"background-color: {self._bg_color}; "
            f"border: 1px solid {self._border_color};"
        )

    # ----------------------------------------------------------

    def set_data(
        self,
        arr: np.ndarray,
        bc_min: Optional[float] = None,
        bc_max: Optional[float] = None,
    ) -> None:
        flat = np.asarray(arr).ravel()
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            self._counts = None
            self._edges = None
        else:
            lo = float(np.min(flat))
            hi = float(np.max(flat))
            # Widen a zero or narrow value range before dividing it into NBINS bins.
            if hi - lo < 1e-3 * max(1.0, abs(lo)):
                hi = lo + 1e-3 * max(1.0, abs(lo))
            try:
                counts, edges = np.histogram(flat, bins=self.NBINS, range=(lo, hi))
                self._counts = counts.astype(np.float32)
                self._edges = edges
            except ValueError:
                self._counts = None
                self._edges = None
        self._bc_min = bc_min
        self._bc_max = bc_max
        # Limit the height when no histogram is available; otherwise restore Qt's default.
        self.setMaximumHeight(
            self._NO_MAX_HEIGHT if self._counts is not None else self._EMPTY_MAX_HEIGHT
        )
        self.update()

    def clear(self) -> None:
        self._counts = None
        self._edges = None
        self._bc_min = None
        self._bc_max = None
        self.setMaximumHeight(self._EMPTY_MAX_HEIGHT)
        self.update()

    # ----------------------------------------------------------

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        w = self.width()
        h = self.height()
        painter.fillRect(0, 0, w, h, QColor(self._bg_color))
        painter.setPen(QColor(self._border_color))
        painter.drawRect(0, 0, max(0, w - 1), max(0, h - 1))

        if self._counts is None or self._edges is None or self._counts.max() == 0:
            painter.setPen(QColor(self._empty_text_color))
            painter.drawText(self.rect(), Qt.AlignCenter, tr("（データなし）"))
            return

        # Histogram bars
        max_count = float(self._counts.max())
        n = len(self._counts)
        bar_w = max(1.0, w / n)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(120, 200, 255, 200))
        for i, c in enumerate(self._counts):
            bh = int(round((c / max_count) * (h - 4)))
            painter.drawRect(int(i * bar_w), h - bh - 2, max(1, int(bar_w)), bh)

        # Display-range markers
        if self._bc_min is not None and self._bc_max is not None:
            lo = float(self._edges[0])
            hi = float(self._edges[-1])
            if hi > lo:
                pen = QPen(QColor(255, 200, 0))
                pen.setWidth(2)
                painter.setPen(pen)
                for v in (self._bc_min, self._bc_max):
                    if lo <= v <= hi:
                        x = int((v - lo) / (hi - lo) * w)
                        painter.drawLine(x, 0, x, h)

                painter.setPen(QColor(self._label_color))
                painter.drawText(
                    4, 12,
                    tr("表示輝度範囲: {minimum:.3g} ～ {maximum:.3g}").format(
                        minimum=self._bc_min, maximum=self._bc_max,
                    ),
                )
