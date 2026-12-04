"""A short notice inside a window that a file was saved, and where.

Saves without a file dialog would otherwise end silently. The notice sits in
the lower-right corner of the window, or of the part of it the caller names,
never takes input focus, and goes away by itself. What lies under the notice
cannot be clicked until then, so a caller names a part without controls and,
if a control can appear there, that control to keep clear of. A new save
updates the same notice, so a run of saves never stacks up.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.gui import theme
from src.gui.user_errors import OPEN_FOLDER as ERROR_OPEN_FOLDER, user_error_message
from src.i18n import tr

logger = logging.getLogger(__name__)

_DURATION_MS = 6000
_MARGIN = 16
_MAX_WIDTH = 440
# From this window width on, a usual save folder fits without being shortened.
_WIDE_WINDOW = 1320
_WIDE_MAX_WIDTH = 720
_PLACEMENT_EVENTS = (QEvent.Resize, QEvent.Move, QEvent.Show, QEvent.Hide)


class SaveNotice(QFrame):
    """The notice of one window. Use ``show_save_notice`` to reach it."""

    def __init__(self, host: QWidget) -> None:
        super().__init__(host)
        self.setObjectName("SaveNotice")
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._folder: Optional[Path] = None
        self._within: Optional[QWidget] = None
        self._clear_of: Optional[QWidget] = None

        self._title = QLabel(tr("保存しました"), self)
        self._location = QLabel(self)
        self._button = QPushButton(tr("フォルダを開く"), self)
        self._button.setFocusPolicy(Qt.NoFocus)
        self._button.clicked.connect(self._open_folder)

        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(self._title)
        text.addWidget(self._location)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(10)
        row.addLayout(text, 1)
        row.addWidget(self._button, 0, Qt.AlignVCenter)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_DURATION_MS)
        self._timer.timeout.connect(self.hide)
        host.installEventFilter(self)
        self.hide()

    def show_saved(
        self, saved_path, within: Optional[QWidget] = None,
        clear_of: Optional[QWidget] = None,
    ) -> None:
        """Show that ``saved_path`` was written, restarting the time on screen."""
        path = Path(saved_path)
        self._folder = path.parent
        self._within = within
        self._clear_of = clear_of
        for watched in (within, clear_of):
            if watched is not None:
                watched.installEventFilter(self)
        self.setToolTip(str(path))
        self.setStyleSheet(
            f"#SaveNotice {{ background-color: {theme.c('bg_elevated')};"
            f" border: 1px solid {theme.c('border')}; border-radius: 6px; }}"
        )
        self._title.setStyleSheet(
            f"color: {theme.c('text_bright')}; background: transparent; font-weight: 600;"
        )
        self._location.setStyleSheet(
            f"color: {theme.c('text_muted')}; background: transparent;"
        )
        self._place()
        self.show()
        self.raise_()
        self._timer.start()

    def dismiss(self) -> None:
        """Close the notice now; a failed save makes its message out of date."""
        self._timer.stop()
        self.hide()

    def _area(self) -> QRect:
        """The rectangle of the host, in its coordinates, that holds the notice."""
        host = self.parentWidget()
        if self._within is not None:
            return self._rect_in_host(self._within)
        area = host.rect()
        if isinstance(host, QMainWindow) and host.statusBar().isVisible():
            area.setHeight(area.height() - host.statusBar().height())
        return area

    def _rect_in_host(self, widget: QWidget) -> QRect:
        return QRect(widget.mapTo(self.parentWidget(), QPoint(0, 0)), widget.size())

    def _place(self) -> None:
        area = self._area()
        # The top-level window: a tab of the shell is a little narrower than it.
        limit = _WIDE_MAX_WIDTH if self.window().width() >= _WIDE_WINDOW else _MAX_WIDTH
        width = max(0, min(limit, area.width() - 2 * _MARGIN))
        self.setFixedWidth(width)
        margins = self.layout().contentsMargins()
        text_width = (
            width - margins.left() - margins.right()
            - self.layout().spacing() - self._button.sizeHint().width()
        )
        # Until the label is polished, font() is not the font it is drawn with,
        # so the first notice of a window would be measured too narrow.
        self._location.ensurePolished()
        self._location.setText(
            QFontMetrics(self._location.font()).elidedText(
                str(self._folder), Qt.ElideMiddle, max(0, text_width)
            )
        )
        height = self.sizeHint().height()
        place = QRect(
            area.x() + area.width() - width - _MARGIN,
            area.y() + area.height() - height - _MARGIN,
            width,
            height,
        )
        clear_of = self._clear_of
        if (clear_of is not None and clear_of.isVisible()
                and place.intersects(self._rect_in_host(clear_of))):
            place.moveTop(area.y() + _MARGIN)
        self.setGeometry(place)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if (event.type() in _PLACEMENT_EVENTS and self.isVisible()
                and watched in (self.parentWidget(), self._within, self._clear_of)):
            self._place()
        return False

    def enterEvent(self, event) -> None:  # noqa: N802
        # Keep the button from disappearing under the cursor.
        self._timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.isVisible():
            self._timer.start()
        super().leaveEvent(event)

    def _open_folder(self) -> None:
        try:
            os.startfile(str(self._folder))  # Windows
        except OSError as exc:
            logger.exception("保存先のフォルダを開けません")
            QMessageBox.critical(
                self.parentWidget(),
                tr("フォルダを開く"),
                user_error_message(exc, context=ERROR_OPEN_FOLDER),
            )


def show_save_notice(
    host: QWidget, saved_path, within: Optional[QWidget] = None,
    clear_of: Optional[QWidget] = None,
) -> SaveNotice:
    """Show the notice of ``host``, a main window or a dialog.

    ``within`` is a descendant of ``host`` to hold the notice in place of the
    whole window; its lower-right corner is used. While ``clear_of`` is shown
    where the notice would sit, the notice moves to the top of that area.
    """
    notice = host.findChild(SaveNotice, options=Qt.FindDirectChildrenOnly)
    if notice is None:
        notice = SaveNotice(host)
    notice.show_saved(saved_path, within, clear_of)
    return notice


def dismiss_save_notice(host: QWidget) -> None:
    """Close the notice of ``host``, if any, before reporting a failed save."""
    notice = host.findChild(SaveNotice, options=Qt.FindDirectChildrenOnly)
    if notice is not None:
        notice.dismiss()
