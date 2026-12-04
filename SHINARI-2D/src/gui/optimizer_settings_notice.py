"""A compact, browsable comparison of completed-run and current settings."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QLabel, QSizePolicy, QVBoxLayout, QWidget

from src.gui import theme
from src.i18n import tr


class OptimizerSettingsNotice(QWidget):
    """Keep the notice at two rows, regardless of the number of changed fields."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._message = QLabel(tr("計算時から条件が変更されています"))
        self._message.setWordWrap(False)
        self._message.setStyleSheet(f"color:{theme.c('status_warn')};")
        layout.addWidget(self._message)
        self._changes = QComboBox()
        self._changes.setAccessibleName(tr("変更した条件（計算時 → 現在）"))
        self._changes.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._changes.setMinimumContentsLength(1)
        self._changes.setMinimumWidth(0)
        self._changes.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self._changes.currentIndexChanged.connect(self._update_tooltip)
        layout.addWidget(self._changes)
        self.hide()

    def set_changes(self, changes: tuple[tuple[str, str, str], ...]) -> None:
        self._changes.clear()
        for label, before, after in changes:
            text = tr("{name}: 計算時 {before} → 現在 {after}").format(
                name=label.rstrip().rstrip(":："), before=before, after=after)
            self._changes.addItem(text)
            self._changes.setItemData(
                self._changes.count() - 1, text, Qt.ToolTipRole)
        self.setVisible(bool(changes))
        self._update_tooltip()

    def _update_tooltip(self, *_args) -> None:
        self._changes.setToolTip(self._changes.currentText())
