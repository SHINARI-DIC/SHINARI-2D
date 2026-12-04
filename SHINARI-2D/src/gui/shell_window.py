"""Host project windows as tabs within one application process.

Each tab contains a MainWindow. The shell forwards analysis-mode, language/theme,
image-save and layout preferences between tabs.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QToolButton,
    QWidget,
)

from src.i18n import tr
from src.gui import theme
from src.gui.app_window import MainWindow
from src.gui.gpu_heatmap import prime_window_surface
from src.gui.ui_profile import UiProfile, has_saved_ui_profile


class ShellWindow(QMainWindow):
    """Host one project MainWindow per tab."""

    def __init__(self, icon_path: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("SHINARI-2D")
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1320, 880)

        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.setMovable(True)
        self._tabs.setTabsClosable(True)
        self._style_project_tabs()
        self._tabs.tabCloseRequested.connect(self._on_tab_close_requested)
        self._last_current_window: Optional[MainWindow] = None
        self._project_tab_actions: list[QAction] = []
        self._tabs.currentChanged.connect(self._on_current_tab_changed)
        self.setCentralWidget(self._tabs)

        # Top-right "+": add a new empty project tab
        self._btn_add = QToolButton()
        self._btn_add.setText("＋")
        self._btn_add.setToolTip(tr("新しい空のプロジェクトタブを追加"))
        self._btn_add.clicked.connect(lambda: self.add_project_tab())
        self._tabs.setCornerWidget(self._btn_add, Qt.Corner.TopRightCorner)

        # Shell-level shortcuts (tab operations)
        QShortcut(QKeySequence("Ctrl+T"), self, activated=lambda: self.add_project_tab())
        QShortcut(QKeySequence("Ctrl+W"), self, activated=self._close_current_tab)

        self._initial_profile_ready = False
        self._profile_choice_pending = False
        self._profile_choice_active = False
        self._profile_choice_timer = QTimer(self)
        self._profile_choice_timer.setSingleShot(True)
        self._profile_choice_timer.timeout.connect(self._offer_initial_ui_profile)
        # Before the first show: a large heat map drawn on the GPU later would
        # otherwise recreate the shown window, which vanishes for a moment.
        prime_window_surface(self)
        self.add_project_tab()   # the first tab

    def _style_project_tabs(self) -> None:
        """Use the default theme's accent for the selected tab and current colors elsewhere."""
        bar = self._tabs.tabBar()
        bar.setObjectName("ProjectTabBar")
        current = theme.current_theme()
        brand = theme.THEMES[theme.DEFAULT_THEME_ID]
        bar.setStyleSheet(
            "QTabBar#ProjectTabBar::tab {"
            f" background-color: {current.bg_tab};"
            f" color: {current.text_tab};"
            f" border: 1px solid {current.border};"
            " border-bottom: none; padding: 7px 16px;"
            " border-top-left-radius: 4px;"
            " border-top-right-radius: 4px;"
            "}"
            "QTabBar#ProjectTabBar::tab:selected {"
            f" background-color: {brand.accent};"
            f" color: {brand.on_accent};"
            f" border-color: {brand.accent_bright};"
            " font-weight: 600;"
            "}"
            "QTabBar#ProjectTabBar::tab:hover:!selected {"
            f" background-color: {current.bg_hover};"
            "}"
        )

    # ------------------------------------------------------------
    # Tab creation / title
    # ------------------------------------------------------------

    def add_project_tab(self) -> MainWindow:
        """Add a new empty MainWindow tab and bring it to the front."""
        existing = self.current_main_window()
        offered = existing is not None and self._initial_profile_ready
        if offered:
            self._offer_initial_ui_profile()
        mw = MainWindow()
        if existing is not None:
            # Inherit the active tab's analysis mode without saving preferences
            # or emitting another change signal.
            mw._apply_ui_profile_from_shell(
                existing._ui_profile_policy.profile
            )
        # Restrict project shortcuts to the project's widget subtree.
        self._scope_shortcuts_to_widget(mw)
        mw.project_title_changed.connect(
            lambda title, w=mw: self._update_tab_title(w, title))
        mw.project_load_finished.connect(self._on_project_load_finished_for_mode)
        mw.ui_profile_changed.connect(
            lambda value, source=mw: self._sync_ui_profile(source, value)
        )
        mw.restart_preference_changed.connect(
            lambda kind, value, source=mw:
            self._sync_restart_preference(source, kind, value)
        )
        mw.snapshot_dir_changed.connect(
            lambda path, source=mw: self._sync_snapshot_dir(source, path)
        )
        mw.layout_preferences_changed.connect(
            lambda layout, source=mw: self._sync_layout_preferences(source, layout)
        )
        idx = self._tabs.addTab(mw, mw._current_tab_title())
        self._tabs.setCurrentIndex(idx)
        # The sample can finish while a new tab is being constructed.
        if existing is not None and self._initial_profile_ready and not offered:
            self._offer_initial_ui_profile()
        return mw

    def enable_initial_profile_choice(self, *, prompt_now: bool = False) -> None:
        """Allow one mode choice after the bundled sample has been displayed."""
        self._initial_profile_ready = True
        if prompt_now:
            self._offer_initial_ui_profile()
        elif self._tabs.count() > 1:
            self._schedule_initial_profile_choice()

    def _schedule_initial_profile_choice(self) -> None:
        self._profile_choice_pending = True
        self._profile_choice_timer.start(0)

    def _on_project_load_finished_for_mode(self, *_args) -> None:
        if self._profile_choice_pending and not self._profile_choice_active:
            self._schedule_initial_profile_choice()

    def _offer_initial_ui_profile(self) -> None:
        if self._profile_choice_active:
            return
        if has_saved_ui_profile():
            self._profile_choice_pending = False
            return
        window = self.current_main_window()
        if window is None:
            return
        # Project saving holds a lock on the entire shell, including while
        # its archive worker runs after the pending-save request is cleared.
        if not self.isEnabled():
            self._profile_choice_pending = True
            self._profile_choice_timer.start(200)
            return
        for index in range(self._tabs.count()):
            tab = self._tabs.widget(index)
            request = getattr(tab, "_project_load_request", None)
            if request is not None and not request.settled:
                self._profile_choice_pending = True
                return
            if getattr(tab, "_pending_project_save_request", None) is not None:
                self._profile_choice_pending = True
                self._profile_choice_timer.start(200)
                return
        if QApplication.activeModalWidget() is not None:
            self._profile_choice_pending = True
            self._profile_choice_timer.start(200)
            return
        self._profile_choice_pending = False
        self._profile_choice_timer.stop()
        self._profile_choice_active = True
        try:
            selected = self._ask_initial_ui_profile()
            if selected is None:
                return
            # The usual handler checks active work, saves the setting, and
            # synchronizes tabs. Save even the default selection explicitly.
            window._on_ui_profile_selected(
                window._ui_profile_actions[selected], ensure_saved=True,
            )
        finally:
            self._profile_choice_active = False

    def _ask_initial_ui_profile(self) -> Optional[UiProfile]:
        box = QMessageBox(self)
        box.setWindowTitle(tr("解析モードの選択"))
        box.setText(tr(
            "標準解析は基本的な機能、研究モードは高度な機能も使えます。\n"
            "モードは後から設定メニューで変更できます。"
        ))
        standard = box.addButton(tr("標準解析"), QMessageBox.AcceptRole)
        research = box.addButton(tr("研究モード"), QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(standard)
        box.exec()
        if box.clickedButton() is standard:
            return UiProfile.STANDARD
        if box.clickedButton() is research:
            return UiProfile.RESEARCH
        return None

    def _sync_ui_profile(self, source: MainWindow, value: str) -> None:
        """Forward the selected analysis mode; each tab decides whether it can switch."""

        for index in range(self._tabs.count()):
            window = self._tabs.widget(index)
            if window is source or not isinstance(window, MainWindow):
                continue
            window._apply_ui_profile_from_shell(value)

    def _sync_restart_preference(
            self, source: MainWindow, kind: str, value: str) -> None:
        """Keep every tab's pending language/theme menu selection consistent."""
        for index in range(self._tabs.count()):
            window = self._tabs.widget(index)
            if window is source or not isinstance(window, MainWindow):
                continue
            window._apply_restart_preference_from_shell(kind, value)

    def _sync_snapshot_dir(self, source: MainWindow, path: str) -> None:
        """Refresh the displayed image-save destination in every other tab."""
        for index in range(self._tabs.count()):
            window = self._tabs.widget(index)
            if window is source or not isinstance(window, MainWindow):
                continue
            window._apply_snapshot_dir_from_shell(path)

    def _sync_layout_preferences(
            self, source: MainWindow, layout: object) -> None:
        """Forward shared layout settings to the other project windows."""
        for index in range(self._tabs.count()):
            window = self._tabs.widget(index)
            if window is source or not isinstance(window, MainWindow):
                continue
            window._apply_layout_preferences_from_shell(layout)

    def _on_current_tab_changed(self, _index: int) -> None:
        """Rebind current-project actions, refresh tab state, and share the saved layout."""
        current = self.current_main_window()
        # Associate current-project actions with the outer tab controls.
        # Reuse the actions so their enabled states and handlers stay shared.
        shortcut_hosts = (self._tabs.tabBar(), self._btn_add)
        for host in shortcut_hosts:
            for action in self._project_tab_actions:
                host.removeAction(action)
        self._project_tab_actions = (
            [action for action in current.actions() if not action.shortcut().isEmpty()]
            if current is not None else []
        )
        for host in shortcut_hosts:
            for action in self._project_tab_actions:
                host.addAction(action)
        previous = self._last_current_window
        # All projects share one Qt GUI thread. Let only the selected project
        # spend it on playback, spinner animation, and result-image composition;
        # background analysis and I/O continue.
        for index in range(self._tabs.count()):
            window = self._tabs.widget(index)
            if isinstance(window, MainWindow):
                window._set_shell_tab_active(window is current)
        if (
            isinstance(previous, MainWindow)
            and previous is not current
            and self._tabs.indexOf(previous) >= 0
        ):
            previous._save_layout_prefs()
        self._last_current_window = current

    @staticmethod
    def _scope_shortcuts_to_widget(mw: QWidget) -> None:
        """Use WidgetWithChildrenShortcut for existing shortcuts and shortcut actions.

        Actions are associated with mw. On tab changes, the shell also associates
        the current project's actions with the outer tab controls.
        """
        ctx = Qt.ShortcutContext.WidgetWithChildrenShortcut
        for sc in mw.findChildren(QShortcut):
            sc.setContext(ctx)
        for act in mw.findChildren(QAction):
            if not act.shortcut().isEmpty():
                act.setShortcutContext(ctx)
                # QObject ownership alone does not register a shortcut with
                # this widget. Menu-only actions otherwise stop at the menu's
                # focus subtree after their context is narrowed above.
                mw.addAction(act)

    def _update_tab_title(self, mw: MainWindow, title: str) -> None:
        i = self._tabs.indexOf(mw)
        if i >= 0:
            self._tabs.setTabText(i, title or tr("新規プロジェクト"))

    def current_main_window(self) -> Optional[MainWindow]:
        """Return the MainWindow of the currently active tab (None if there is none)."""
        return self._tabs.currentWidget()

    # ------------------------------------------------------------
    # Tab closing
    # ------------------------------------------------------------

    def close_project_tab(self, window: MainWindow) -> bool:
        """Route a project's own Quit action through the tab-close lifecycle.

        ``True`` means that this shell owned the project and handled the
        request, including a request rejected by MainWindow's confirmation.
        The widget is looked up at call time because tabs can be reordered.
        """
        index = self._tabs.indexOf(window)
        if index < 0:
            return False
        self._on_tab_close_requested(index)
        return True

    def _on_tab_close_requested(self, index: int) -> None:
        w = self._tabs.widget(index)
        if w is None:
            return
        # MainWindow handles confirmation and cleanup; keep the tab if close is refused.
        if not w.close():
            return
        self._tabs.removeTab(index)
        w.deleteLater()
        if self._tabs.count() == 0:
            self.close()   # exit the app once the last tab is closed

    def _close_current_tab(self) -> None:
        self._on_tab_close_requested(self._tabs.currentIndex())

    def closeEvent(self, event) -> None:  # type: ignore[override]
        tabs = [self._tabs.widget(i) for i in range(self._tabs.count())]
        tabs = [w for w in tabs if w is not None]
        # Confirm before closing any tab, so a declined prompt leaves all tabs open.
        if any(w._is_busy() for w in tabs):
            ans = QMessageBox.question(
                self, tr("確認"),
                tr("実行中のタブがあります。すべて停止して終了しますか？"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                event.ignore()
                return
        # Confirm unsaved changes once for a visible shell. Child confirmations
        # are suppressed later by _shell_force_close.
        unsaved_tabs = [w for w in tabs if w._has_unsaved_results()]
        if self.isVisible() and unsaved_tabs:
            details = "\n\n".join(
                tr("「{name}」\n{changes}").format(
                    name=self._tabs.tabText(self._tabs.indexOf(w)),
                    changes=w._unsaved_change_summary(),
                ) for w in unsaved_tabs
            )
            ans = QMessageBox.question(
                self, tr("確認"),
                details + "\n\n" + tr("保存せずにすべてのタブを閉じますか？"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                event.ignore()
                return
        # Check every tab's readiness before close() releases any loaders or dialogs.
        for w in tabs:
            if not w._prepare_close_from_shell():
                # The reason is shown in that tab's status bar; bring it forward
                # so a rejected close is never silent on the visible tab.
                self._tabs.setCurrentWidget(w)
                event.ignore()
                return
        # Close tabs after all readiness checks pass, suppressing duplicate prompts.
        for w in tabs:
            w._shell_force_close = True
            if not w.close():
                # A child can still reject while a non-interruptible save/load
                # owns files, or while a worker is completing its terminal
                # callback.  Never accept the outer close in that state.
                for remaining in tabs:
                    remaining._shell_force_close = False
                event.ignore()
                return
        # A pending prompt must not appear after this window has closed.
        self._profile_choice_timer.stop()
        self._profile_choice_pending = False
        self._initial_profile_ready = False
        event.accept()
