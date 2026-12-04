"""Regression tests for project tabs and shared ShellWindow preferences.

Checks tab creation, selection, visibility, titles, shortcut routing, close
confirmation, hidden-tab presentation state, and shared preferences. The
startup check inspects source syntax; it does not launch the application.
"""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from src.gui.app_window import MainWindow, _ProjectLoadRequest, _ProjectLoadWorker
from src.gui import theme, ui_profile
from src.gui.shell_window import ShellWindow
from src.gui.ui_profile import UiProfile


@pytest.fixture(autouse=True)
def _isolated_preferences(monkeypatch, tmp_path):
    """Keep every ShellWindow test off the real config/app_preferences.json.

    Selecting another project tab saves the previous tab's layout, so even a test
    that only adds a tab would otherwise write the shared preferences file.
    """
    from src import i18n
    from src.gui import plot_export

    for module in (i18n, plot_export, theme, ui_profile):
        monkeypatch.setattr(module, "_PREF_PATH", tmp_path / "isolated" / "app_preferences.json")


def test_starts_with_one_tab(app):
    w = ShellWindow()
    try:
        assert w._tabs.count() == 1
        mw = w.current_main_window()
        assert isinstance(mw, MainWindow)
        assert hasattr(mw, "_lbl_status_log")   # where main.py writes the log path
    finally:
        w.close()


def test_add_tab_brings_to_front(app):
    w = ShellWindow()
    try:
        mw2 = w.add_project_tab()
        assert w._tabs.count() == 2
        assert w.current_main_window() is mw2
    finally:
        w.close()


def test_background_tab_is_hidden(app):
    """The inactive MainWindow is hidden after another project tab is selected."""
    w = ShellWindow()
    try:
        w.show()
        mw0 = w._tabs.widget(0)
        w.add_project_tab()    # tab 1 comes to the front
        for _ in range(3):
            app.processEvents()
        assert mw0.isVisible() is False
        assert w._tabs.widget(1).isVisible() is True
    finally:
        w.close()


def test_selected_project_tab_uses_shinari_blue(app):
    """The active outer tab uses the SHINARI-blue background."""
    shell = ShellWindow()
    try:
        style = shell._tabs.tabBar().styleSheet()
        brand_blue = theme.THEMES[theme.DEFAULT_THEME_ID].accent
        assert "QTabBar#ProjectTabBar::tab:selected" in style
        assert f"background-color: {brand_blue}" in style
    finally:
        shell.close()


def test_switching_tabs_pauses_hidden_playback(app):
    """Selecting another tab pauses the previous tab's playback stub."""
    shell = ShellWindow()
    first = shell.current_main_window()

    class FakePlayback:
        def __init__(self):
            self.playing = True
            self.pause_calls = 0

        def is_playing(self):
            return self.playing

        def pause(self):
            self.playing = False
            self.pause_calls += 1

    playback = FakePlayback()
    first._playback = playback
    try:
        shell.add_project_tab()
        assert playback.pause_calls == 1
        assert playback.playing is False
    finally:
        first._playback = None
        shell.close()


def test_hidden_tab_coalesces_heavy_display_refresh(app, monkeypatch):
    """Collapse repeated hidden redraws into one refresh on reactivation."""
    shell = ShellWindow()
    first = shell.current_main_window()
    calls = []
    monkeypatch.setattr(
        first, "_compose_display_image",
        lambda *, update_side_panels: calls.append(update_side_panels),
    )
    try:
        second = shell.add_project_tab()
        first._update_display()
        first._update_display()
        assert calls == []
        assert first._shell_display_refresh_pending is True

        shell._tabs.setCurrentWidget(first)
        app.processEvents()
        assert calls == [True]
        assert first._shell_display_refresh_pending is False
        assert second._shell_tab_active is False
    finally:
        shell.close()


def test_hidden_tab_pauses_busy_spinner_but_keeps_busy_state(app):
    """The hidden tab retains its busy flag while its spinner timer is paused."""
    shell = ShellWindow()
    first = shell.current_main_window()
    try:
        first._busy.show_busy("working")
        assert first._busy._spinner._timer.isActive()

        shell.add_project_tab()
        assert first._busy.is_active()
        assert not first._busy._spinner._timer.isActive()

        shell._tabs.setCurrentWidget(first)
        app.processEvents()
        assert first._busy.is_active()
        assert first._busy._spinner._timer.isActive()
    finally:
        first._busy.hide_busy()
        shell.close()


def test_tab_title_updates_on_title_signal(app):
    """project_title_changed -> the tab name updates to the file name."""
    w = ShellWindow()
    try:
        mw = w.current_main_window()
        assert w._tabs.tabText(0) == "新規プロジェクト"
        # simulates loading a project: setting the path and calling
        # _refresh_file_label emits the signal
        mw._loading_project_path = r"C:\data\sample_run.dicproj"
        mw._refresh_file_label()    # loader stays None -> _current_tab_title is the project name
        assert w._tabs.tabText(0) == "sample_run.dicproj"
    finally:
        w.close()


def test_shortcuts_scoped_to_widget(app):
    """Every tab's QShortcut must be scoped to WidgetWithChildrenShortcut."""
    w = ShellWindow()
    try:
        mw = w.current_main_window()
        shortcuts = mw.findChildren(QShortcut)
        assert shortcuts, "no playback shortcut found"
        assert all(sc.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut
                   for sc in shortcuts)
    finally:
        w.close()


@pytest.fixture
def keyboard_shell(app, monkeypatch, tmp_path):
    from src import i18n
    from src.gui import plot_export

    for module in (i18n, plot_export, theme, ui_profile):
        monkeypatch.setattr(module, "_PREF_PATH", tmp_path / "preferences.json")
    calls = []
    monkeypatch.setattr(
        MainWindow, "_save_project_inplace", lambda self: calls.append((self, "save")))
    monkeypatch.setattr(
        MainWindow, "_save_project", lambda self: calls.append((self, "save_as")))
    shell = ShellWindow()
    shell.show()
    shell.activateWindow()
    QTest.qWait(50)
    try:
        yield shell, calls
    finally:
        shell.close()


def _press_project_save(app, shell, calls, *, save_as=False, expected=None):
    """Send Ctrl+S or Ctrl+Shift+S key events to each tested focus target."""
    current = shell.current_main_window()
    modifiers = Qt.KeyboardModifier.ControlModifier
    if save_as:
        modifiers |= Qt.KeyboardModifier.ShiftModifier
    for focus in (current._tabs_panel.tabBar(), shell._tabs.tabBar(), shell._btn_add):
        focus.setFocus()
        app.processEvents()
        assert QApplication.focusWidget() is focus
        before = len(calls)
        QTest.keyClick(focus, Qt.Key.Key_S, modifiers)
        app.processEvents()
        if expected is None:
            assert len(calls) == before
        else:
            assert calls[before:] == [(expected, "save_as" if save_as else "save")]


def test_project_save_keys_follow_focus_current_tab_reordering_and_close(app, keyboard_shell):
    shell, calls = keyboard_shell
    first = shell.current_main_window()
    _press_project_save(app, shell, calls, expected=first)
    _press_project_save(app, shell, calls, save_as=True, expected=first)
    second = shell.add_project_tab()
    app.processEvents()
    for current in (second, first, second):
        shell._tabs.setCurrentWidget(current)
        app.processEvents()
        _press_project_save(app, shell, calls, expected=current)
        _press_project_save(app, shell, calls, save_as=True, expected=current)
    shell._tabs.tabBar().moveTab(shell._tabs.indexOf(second), 0)
    app.processEvents()
    assert shell.current_main_window() is second
    _press_project_save(app, shell, calls, expected=second)
    shell._on_tab_close_requested(shell._tabs.indexOf(second))
    app.processEvents()
    assert shell.current_main_window() is first
    _press_project_save(app, shell, calls, expected=first)


def test_project_save_keys_do_not_bypass_disabled_current_action(app, keyboard_shell):
    shell, calls = keyboard_shell
    first = shell.current_main_window()
    current = shell.add_project_tab()
    app.processEvents()
    save = next(action for action in current.findChildren(QAction)
                if action.shortcut() == QKeySequence("Ctrl+S"))
    save.setEnabled(False)
    _press_project_save(app, shell, calls)
    assert calls == []
    save.setEnabled(True)
    _press_project_save(app, shell, calls, expected=current)
    assert all(window is not first for window, _ in calls)


def test_close_tab_reduces_count(app):
    """Closing a tab reduces the tab count (unless it is the last one)."""
    w = ShellWindow()
    try:
        w.add_project_tab()
        assert w._tabs.count() == 2
        w._on_tab_close_requested(0)
        for _ in range(3):
            app.processEvents()
        assert w._tabs.count() == 1
    finally:
        w.close()


def test_busy_tab_cancel_aborts_close_without_teardown(app, monkeypatch):
    """Cancelling busy-tab exit keeps both tabs and skips the observed layout save."""
    from PySide6.QtWidgets import QMessageBox
    w = ShellWindow()
    w.add_project_tab()
    mw0, mw1 = w._tabs.widget(0), w._tabs.widget(1)
    mw0._is_busy = lambda: True            # make tab 0 look busy
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.No))
    teardown = []
    mw1._save_layout_prefs = lambda: teardown.append("mw1")   # Record whether the layout-save hook is called
    closed = w.close()    # closeEvent should be ignored
    assert closed is False
    assert w._tabs.count() == 2
    assert teardown == [], "a non-busy tab was torn down despite cancellation"
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.Yes))
    mw0._is_busy = lambda: False
    w.close()


def test_shell_close_is_rejected_when_a_child_rejects(app, monkeypatch):
    """A rejected child close keeps both tabs and clears the force-close flag."""
    shell = ShellWindow()
    shell.add_project_tab()
    first = shell._tabs.widget(0)
    try:
        with monkeypatch.context() as scoped_patch:
            scoped_patch.setattr(first, "close", lambda: False)
            assert shell.close() is False
            assert first._shell_force_close is False
            assert shell._tabs.count() == 2
    finally:
        shell.close()


def test_shell_preflights_every_tab_before_destructive_close(app, monkeypatch):
    """A later rejection must not destructively close an earlier tab."""
    shell = ShellWindow()
    shell.add_project_tab()
    first = shell._tabs.widget(0)
    second = shell._tabs.widget(1)
    close_calls = []
    try:
        monkeypatch.setattr(
            first, "close", lambda: close_calls.append("first") or True)
        monkeypatch.setattr(second, "_prepare_close_from_shell", lambda: False)

        assert shell.close() is False

        assert close_calls == []
        assert first._closing is False
        assert shell._tabs.count() == 2
    finally:
        monkeypatch.undo()
        shell.close()


def test_shell_video_export_retry_keeps_preceding_tab_alive(app, monkeypatch):
    """An export cancellation request keeps both tabs and the first tab unclosed."""
    shell = ShellWindow()
    shell.add_project_tab()
    first = shell._tabs.widget(0)
    second = shell._tabs.widget(1)
    second._video_export_in_progress = True
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.Yes),
    )
    try:
        assert shell.close() is False

        assert second._video_export_cancel_requested is True
        assert first._closing is False
        assert shell._tabs.count() == 2
    finally:
        second._video_export_in_progress = False
        shell.close()


def test_shell_close_retry_preserves_project_preparation_until_actual_close(
        app, monkeypatch):
    """Another tab's export must not settle or stop a pending project opening."""
    shell = ShellWindow()
    first = shell.current_main_window()
    second = shell.add_project_tab()
    # The archive worker has finished; only its display-preparation request
    # still owns opening. No files or numerical workers are needed here.
    worker = _ProjectLoadWorker("unstarted.dicproj", parent=first)
    request = _ProjectLoadRequest(
        object(), "preparing.dicproj", worker=worker,
        preparing=True, preparation_started=True, thread_finished=True,
        preparation_generation=first._results_generation,
    )
    first._project_load_request = request
    first._io_thread = worker
    first._display_prewarm_deferred = True
    events, cache_stops = [], []
    first.project_load_finished.connect(lambda *args: events.append(args))
    prepare_close_caches = MainWindow._prepare_close_caches

    def observed_cache_stop(window):
        cache_stops.append(window)
        return prepare_close_caches(window)

    monkeypatch.setattr(MainWindow, "_prepare_close_caches", observed_cache_stop)
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.Yes),
    )
    first._begin_io_busy("Opening project")
    second._video_export_in_progress = True
    try:
        assert shell.close() is False
        assert second._video_export_cancel_requested is True
        assert shell._tabs.count() == 2 and not first._closing
        assert first._project_load_request is request
        assert first._io_thread is worker
        assert request.preparing and not request.settled
        assert request.preparation_started and first._display_prewarm_deferred
        assert first._busy.is_active() and events == []
        assert first not in cache_stops

        # After the other tab releases its export, actual close may stop the
        # preparation and report exactly one unsuccessful opening completion.
        second._video_export_in_progress = False
        assert shell.close() is True
        assert first._closing and not first._busy.is_active()
        assert request.settled and not request.preparing
        assert first._project_load_request is None and first._io_thread is None
        assert cache_stops.count(first) == 1
        expected = [(request.token, request.normalized_path, False)]
        assert events == expected
        first._finish_project_load(request, False)
        assert events == expected
    finally:
        second._video_export_in_progress = False
        shell.close()


def test_busy_tab_confirm_force_closes(app, monkeypatch):
    """Confirming the busy-tab prompt accepts the shell close request."""
    from PySide6.QtWidgets import QMessageBox
    w = ShellWindow()
    w.add_project_tab()
    mw0 = w._tabs.widget(0)
    mw0._is_busy = lambda: True
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.Yes))
    assert w.close() is True       # finalized -> accept


def test_closing_window_closes_timeseries_dialog(app):
    """Closing a MainWindow hides its open time-series dialog."""
    w = ShellWindow()
    mw = w.current_main_window()
    mw._ensure_subset_dialog()
    dlg = mw._subset_ts_dialog
    dlg.show()
    assert dlg.isVisible()
    mw.close()
    for _ in range(3):
        app.processEvents()
    assert not dlg.isVisible()


def test_relaunch_aborts_when_close_cancelled(app, monkeypatch):
    """_relaunch: must not relaunch if the top-level close is cancelled."""
    from PySide6.QtCore import QProcess
    started = []
    quit_called = []
    monkeypatch.setattr(QProcess, "startDetached",
                        staticmethod(lambda *a, **k: started.append(a)))
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quit_called.append(True)))
    mw = MainWindow()
    try:
        mw.close = lambda: False     # simulate close being cancelled
        mw._relaunch()
        assert started == [], "must not start the relaunch process when close is cancelled"
        assert quit_called == []
    finally:
        # mw.close was overwritten, so tear down explicitly
        mw.deleteLater()


def test_main_shows_the_window_maximized(app):
    """The app starts maximized (not fullscreen).

    main() cannot be called here (splash screen plus heavy imports), so parse
    the AST of src/main.py and check that showMaximized() is called on the
    window and that show()/showFullScreen() are not.
    """
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "src" / "main.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    calls = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "window"
    ]
    assert "showMaximized" in calls, "the main window is not maximized at startup"
    assert "show" not in calls, "calling show() first makes the window flash at its small size"
    assert "showFullScreen" not in calls, "start maximized, not fullscreen"


def test_shell_window_keeps_a_restore_size(app):
    """Returning to normal size retains at least 1000 by 800 pixels."""
    w = ShellWindow()
    try:
        assert w.width() > 0 and w.height() > 0
        w.showMaximized()
        assert w.isMaximized()
        w.showNormal()
        assert w.width() >= 1000 and w.height() >= 800
    finally:
        w.close()


def test_project_quit_action_closes_only_the_current_project_tab(app):
    """File > Quit must remove its project tab without hiding the whole workspace."""
    shell = ShellWindow()
    shell.show()
    try:
        first = shell._tabs.widget(0)
        middle = shell.add_project_tab()
        last = shell.add_project_tab()
        shell._tabs.setTabText(0, "first.dicproj")
        shell._tabs.setTabText(1, "middle.dicproj")
        shell._tabs.setTabText(2, "last.dicproj")
        shell._tabs.setCurrentWidget(middle)
        app.processEvents()

        quit_action = next(
            action for action in middle.findChildren(QAction)
            if action.shortcut() == QKeySequence("Ctrl+Q")
        )
        quit_action.trigger()
        app.processEvents()

        assert shell.isVisible()
        assert shell._tabs.count() == 2
        assert shell._tabs.widget(0) is first
        assert shell._tabs.widget(1) is last
        assert shell._tabs.indexOf(middle) == -1
        assert [shell._tabs.tabText(i) for i in range(2)] == [
            "first.dicproj", "last.dicproj",
        ]
        assert shell.current_main_window() is last
        assert last.isVisible()
    finally:
        shell.close()


def test_project_quit_action_cancel_keeps_every_project_tab(
        app, monkeypatch):
    """Cancelling the unsaved-result warning must leave every tab untouched."""
    shell = ShellWindow()
    shell.show()
    try:
        first = shell._tabs.widget(0)
        middle = shell.add_project_tab()
        last = shell.add_project_tab()
        titles = ["first.dicproj", "middle.dicproj", "last.dicproj"]
        for index, title in enumerate(titles):
            shell._tabs.setTabText(index, title)
        shell._tabs.setCurrentWidget(middle)
        app.processEvents()

        quit_action = next(
            action for action in middle.findChildren(QAction)
            if action.shortcut() == QKeySequence("Ctrl+Q")
        )
        with monkeypatch.context() as scoped_patch:
            scoped_patch.setattr(middle, "_has_unsaved_results", lambda: True)
            scoped_patch.setattr(
                QMessageBox,
                "question",
                staticmethod(lambda *args, **kwargs: QMessageBox.No),
            )
            quit_action.trigger()
            app.processEvents()

        assert shell.isVisible()
        assert shell._tabs.count() == 3
        assert [shell._tabs.widget(i) for i in range(3)] == [
            first, middle, last,
        ]
        assert [shell._tabs.tabText(i) for i in range(3)] == titles
        assert shell.current_main_window() is middle
        assert middle.isVisible()
    finally:
        shell.close()


def test_hidden_tab_close_still_confirms_unsaved_changes(app, monkeypatch):
    """A non-selected tab must not bypass the visible shell's confirmation."""
    shell = ShellWindow()
    shell.show()
    try:
        hidden = shell._tabs.widget(0)
        current = shell.add_project_tab()
        shell._tabs.setCurrentWidget(current)
        app.processEvents()
        assert not hidden.isVisible()
        assert shell.isVisible()
        questions = []
        with monkeypatch.context() as scoped_patch:
            scoped_patch.setattr(
                hidden, "_has_unsaved_results", lambda: True
            )
            scoped_patch.setattr(
                QMessageBox,
                "question",
                staticmethod(
                    lambda *args, **kwargs: (
                        questions.append(args) or QMessageBox.No
                    )
                ),
            )

            shell._on_tab_close_requested(0)
            app.processEvents()

        assert len(questions) == 1
        assert shell._tabs.count() == 2
        assert shell._tabs.widget(0) is hidden
    finally:
        shell.close()


def test_shell_close_names_unsaved_content_for_each_affected_tab(app, monkeypatch):
    shell = ShellWindow()
    shell.show()
    try:
        first = shell._tabs.widget(0)
        second = shell.add_project_tab()
        shell._tabs.setTabText(0, "new-analysis.dicproj")
        shell._tabs.setTabText(1, "strain-setting.dicproj")
        questions = []
        with monkeypatch.context() as patcher:
            patcher.setattr(first, "_has_unsaved_results", lambda: True)
            patcher.setattr(second, "_has_unsaved_results", lambda: True)
            patcher.setattr(first, "_unsaved_change_summary", lambda: "解析結果が未保存です。")
            patcher.setattr(second, "_unsaved_change_summary", lambda: (
                "解析結果は保存済みです。\n未保存の設定: ひずみの計算方法\n"
                "設定を選び直せば、保存済みの解析結果から再計算できます。"))
            patcher.setattr(
                QMessageBox, "question", lambda _p, _t, text, *_a: (
                    questions.append(text) or QMessageBox.No))
            assert not shell.close()
        assert len(questions) == 1
        assert "new-analysis.dicproj」\n解析結果が未保存" in questions[0]
        assert "strain-setting.dicproj」\n解析結果は保存済み" in questions[0]
        assert "ひずみの計算方法" in questions[0]
        assert shell._tabs.count() == 2
    finally:
        shell.close()


def test_project_quit_action_keeps_standalone_close_behavior(
        app, monkeypatch):
    """The Quit action calls close() on a standalone MainWindow."""
    window = MainWindow()
    close_calls = []
    try:
        monkeypatch.setattr(window, "close", lambda: close_calls.append(True))
        quit_action = next(
            action for action in window.findChildren(QAction)
            if action.shortcut() == QKeySequence("Ctrl+Q")
        )
        quit_action.trigger()
        assert close_calls == [True]
    finally:
        window.deleteLater()


def test_project_quit_action_closes_shell_for_the_last_tab(app):
    """Closing the only project tab must still close the outer application window."""
    shell = ShellWindow()
    shell.show()
    try:
        project = shell.current_main_window()
        quit_action = next(
            action for action in project.findChildren(QAction)
            if action.shortcut() == QKeySequence("Ctrl+Q")
        )
        quit_action.trigger()
        app.processEvents()

        assert shell._tabs.count() == 0
        assert not shell.isVisible()
    finally:
        shell.close()


def test_analysis_mode_switch_is_synchronized_across_all_tabs(
        app, tmp_path, monkeypatch):
    """Returning to standard analysis disables research settings in background tabs."""

    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    w = ShellWindow()
    try:
        first = w._tabs.widget(0)
        second = w.add_project_tab()

        first._ui_profile_actions[UiProfile.RESEARCH].trigger()
        assert first._ui_profile_policy.profile is UiProfile.RESEARCH
        assert second._ui_profile_policy.profile is UiProfile.RESEARCH
        assert second._progressive_subset_panel.isHidden() is False

        second._spin_subset.setValue(15)
        second._progressive_subset_panel.set_from_preset({
            "enabled": True,
            "start_subset_size": 33,
            "subset_step": 4,
            "refine_search_radii": [4, 8, 12],
        })
        temporal = second._temporal_integration_panel.to_preset_value()
        temporal["parameters"].update({
            "enabled": True, "window_frames": 21, "cutoff_hz": 200.0,
        })
        assert second._temporal_integration_panel.set_from_preset(temporal)

        first._ui_profile_actions[UiProfile.STANDARD].trigger()
        assert first._ui_profile_policy.profile is UiProfile.STANDARD
        assert second._ui_profile_policy.profile is UiProfile.STANDARD
        assert second._ui_profile_actions[UiProfile.STANDARD].isChecked()
        assert second._progressive_subset_panel.isHidden() is True
        assert "progressive_subset" not in second._build_current_params().extra
        assert (
            second._preset_dict()["confidence_temporal_integration"]
            ["parameters"]["enabled"]
            is False
        )
        assert json.loads(pref.read_text(encoding="utf-8"))["ui_profile"] == "standard"
    finally:
        w.close()


def test_standard_mode_switch_preserves_research_batch_in_background_tab(
        app, tmp_path, monkeypatch):
    """Reject a mode change during background research batch work without requesting cancellation."""

    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    warnings = []
    stop_requests = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *args: warnings.append(args)),
    )
    w = ShellWindow()
    try:
        first = w._tabs.widget(0)
        second = w.add_project_tab()
        first._ui_profile_actions[UiProfile.RESEARCH].trigger()
        monkeypatch.setattr(
            second._batch_panel,
            "active_run_uses_research_features",
            lambda: True,
        )
        monkeypatch.setattr(
            second._batch_panel,
            "request_stop",
            lambda: stop_requests.append(True),
        )

        first._ui_profile_actions[UiProfile.STANDARD].trigger()

        assert first._ui_profile_policy.profile is UiProfile.RESEARCH
        assert second._ui_profile_policy.profile is UiProfile.RESEARCH
        assert first._ui_profile_actions[UiProfile.RESEARCH].isChecked()
        assert second._ui_profile_actions[UiProfile.RESEARCH].isChecked()
        assert stop_requests == []
        assert warnings
        assert "研究機能を使う一括解析" in str(warnings[-1][2])
        assert json.loads(pref.read_text(encoding="utf-8"))["ui_profile"] == "research"
    finally:
        w.close()


def test_new_tab_inherits_runtime_mode_when_saved_preference_differs(
        app, tmp_path, monkeypatch):
    """New tabs inherit the current shell mode despite externally changed saved preferences."""

    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "research"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    w = ShellWindow()
    try:
        first = w.current_main_window()
        assert first is not None
        assert first._ui_profile_policy.profile is UiProfile.RESEARCH

        # Set only the running shell to standard mode; leave saved preferences in research mode.
        first._apply_ui_profile_from_shell(UiProfile.STANDARD)
        assert json.loads(pref.read_text(encoding="utf-8"))["ui_profile"] == "research"

        second = w.add_project_tab()
        assert second._ui_profile_policy.profile is UiProfile.STANDARD
        assert second._ui_profile_actions[UiProfile.STANDARD].isChecked()
        assert second._progressive_subset_panel.isHidden() is True
        assert "progressive_subset" not in second._build_current_params().extra
        assert (
            second._preset_dict()["confidence_temporal_integration"]
            ["parameters"]["enabled"]
            is False
        )
        # Inherit the running mode without rewriting saved preferences.
        assert json.loads(pref.read_text(encoding="utf-8"))["ui_profile"] == "research"
    finally:
        w.close()


def test_pending_language_and_theme_are_reversible_and_synced(
        app, tmp_path, monkeypatch):
    import src.i18n as i18n
    from src.gui import theme

    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    runtime_language = i18n.get_language()
    runtime_theme = theme.current_theme().id
    pref.write_text(json.dumps({
        "language": runtime_language,
        "theme": runtime_theme,
    }), encoding="utf-8")
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.No)

    shell = ShellWindow()
    try:
        first = shell._tabs.widget(0)
        second = shell.add_project_tab()

        def action(group, value):
            return next(a for a in group.actions() if a.data() == value)

        alternate_language = "en" if runtime_language == "ja" else "ja"
        action(first._lang_action_group, alternate_language).trigger()
        assert action(second._lang_action_group, alternate_language).isChecked()
        action(second._lang_action_group, runtime_language).trigger()
        assert json.loads(pref.read_text(encoding="utf-8"))["language"] == runtime_language
        assert action(first._lang_action_group, runtime_language).isChecked()

        alternate_theme = next(t for t in theme.THEMES if t != runtime_theme)
        action(first._theme_action_group, alternate_theme).trigger()
        assert action(second._theme_action_group, alternate_theme).isChecked()
        action(second._theme_action_group, runtime_theme).trigger()
        assert json.loads(pref.read_text(encoding="utf-8"))["theme"] == runtime_theme
        assert action(first._theme_action_group, runtime_theme).isChecked()
    finally:
        shell.close()


def test_snapshot_destination_display_is_synchronized_across_tabs(
        app, tmp_path, monkeypatch):
    from src.gui import plot_export

    pref = tmp_path / "config" / "app_preferences.json"
    destination = tmp_path / "snapshots"
    destination.mkdir()
    monkeypatch.setattr(plot_export, "_PREF_PATH", pref)
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory",
        lambda *args, **kwargs: str(destination))

    shell = ShellWindow()
    try:
        first = shell._tabs.widget(0)
        second = shell.add_project_tab()
        third = shell.add_project_tab()
        first._pick_snapshot_dir()
        assert first._edit_snapshot_dir.text() == str(destination.resolve())
        assert second._edit_snapshot_dir.text() == str(destination.resolve())
        assert third._edit_snapshot_dir.text() == str(destination.resolve())
        assert second._snapshot_dir() == destination.resolve()
        for tab in (first, second, third):
            expected = str(destination.resolve())
            assert expected in tab._btn_export_png.toolTip()
            assert expected in tab._btn_open_snapshot_dir.toolTip()
    finally:
        shell.close()


def test_closing_background_tab_does_not_overwrite_shared_layout(
        app, monkeypatch):
    shell = ShellWindow()
    shell.show()
    app.processEvents()
    try:
        first = shell._tabs.widget(0)
        second = shell.add_project_tab()
        app.processEvents()
        calls = {"first": 0, "second": 0}
        monkeypatch.setattr(
            first, "_save_layout_prefs",
            lambda: calls.__setitem__("first", calls["first"] + 1))
        monkeypatch.setattr(
            second, "_save_layout_prefs",
            lambda: calls.__setitem__("second", calls["second"] + 1))

        assert first.isVisible() is False
        assert second.isVisible() is True
        shell._on_tab_close_requested(0)
        assert calls["first"] == 0
    finally:
        shell.close()


def test_foreground_tab_cannot_restore_an_older_shared_sidebar_layout(
        app, tmp_path, monkeypatch):
    """The remaining sidebar split is synchronized before another tab closes."""
    import src.gui.plot_export as plot_export

    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(plot_export, "_PREF_PATH", pref)
    shell = ShellWindow()
    shell.show()
    app.processEvents()
    try:
        first = shell._tabs.widget(0)
        second = shell.add_project_tab()
        shell._tabs.setCurrentWidget(first)
        first._main_splitter.setSizes([280, 1060])
        first._save_layout_prefs()
        app.processEvents()

        assert not hasattr(first, "_act_bottom_right")
        assert not hasattr(second, "_right_splitter")
        # 360 lies between the saved width 280 and the previous default 420.
        assert second._main_splitter.sizes()[0] < 360

        shell._tabs.setCurrentWidget(second)
        shell._on_tab_close_requested(shell._tabs.indexOf(second))

        saved = json.loads(pref.read_text(encoding="utf-8"))["layout"]
        assert set(saved) == {"main_split"}
        assert saved["main_split"][0] < 360
    finally:
        shell.close()
