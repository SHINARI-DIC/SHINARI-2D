"""Tabbed viewer for the quick and detailed manuals."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.gui import theme
from src.gui.help_text import get_help
from src.i18n import REPO_ROOT, get_language, tr

# The manuals name their figures relative to this folder, such as ja/qs_1_input.png.
MANUAL_FIGURE_ROOT = REPO_ROOT / "assets" / "manual"


class HelpDialog(QDialog):
    """Load manuals using the language and theme active at construction."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        initial_tab: str = "simple",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("SHINARI-2D — マニュアル"))
        self.resize(880, 700)
        self.setStyleSheet(
            f"QDialog {{ background-color: {theme.c('bg_panel')}; }}"
            f"QTabBar::tab {{ background: {theme.c('bg_alt')}; color: {theme.c('text_tab')}; padding: 6px 14px; }}"
            f"QTabBar::tab:selected {{ background: {theme.c('accent')}; color: white; }}"
            f"QTabWidget::pane {{ border: 1px solid {theme.c('border')}; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        self._tabs = QTabWidget()
        lang = get_language()
        self._tabs.addTab(
            self._build_text_tab(get_help("simple", lang)), tr("簡易マニュアル")
        )
        self._tabs.addTab(
            self._build_text_tab(get_help("detailed", lang)), tr("詳細マニュアル")
        )

        if initial_tab == "detailed":
            self._tabs.setCurrentIndex(1)
        else:
            self._tabs.setCurrentIndex(0)

        layout.addWidget(self._tabs)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText(tr("閉じる"))
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

        # QDialog handles Escape; add Ctrl+W as another close shortcut.
        QShortcut(QKeySequence("Ctrl+W"), self, self.reject)

    @staticmethod
    def _build_text_tab(html: str) -> QWidget:
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        # Hide the horizontal scrollbar; the manual HTML includes wrapping styles.
        browser.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Set before setHtml, which loads the figures as it lays out the page.
        browser.setSearchPaths([str(MANUAL_FIGURE_ROOT)])
        browser.setHtml(html)
        browser.verticalScrollBar().setValue(0)
        browser.setStyleSheet(
            f"QTextBrowser {{ background-color: {theme.c('bg_panel')}; color: {theme.c('text_tab')}; "
            "border: none; padding: 8px; }"
        )
        return browser

    def show_tab(self, name: str) -> None:
        """Select the detailed manual for 'detailed', otherwise the quick manual."""
        self._tabs.setCurrentIndex(1 if name == "detailed" else 0)
