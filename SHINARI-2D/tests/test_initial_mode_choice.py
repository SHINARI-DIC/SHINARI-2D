"""Initial analysis-mode choice and persistence across project tabs and launches."""

from __future__ import annotations

import json

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from src import i18n
from src.gui import display_cache_ui, plot_export, theme, ui_profile
from src.gui.shell_window import ShellWindow
from src.gui.ui_profile import UiProfile


@pytest.fixture
def preferences(tmp_path, monkeypatch):
    """Keep every preference writer on one private file, preserving other keys."""
    path = tmp_path / "config" / "app_preferences.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "language": "ja", "sample_loaded_revision": 3,
        "other_user_setting": {"value": 42},
    }), encoding="utf-8")
    for module in (i18n, plot_export, theme, ui_profile, display_cache_ui):
        monkeypatch.setattr(module, "_PREF_PATH", path)
    return path


def _stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _profiles(shell):
    return [shell._tabs.widget(i)._ui_profile_policy.profile
            for i in range(shell._tabs.count())]


@pytest.mark.parametrize("choice", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_first_sample_then_new_tab_asks_once_and_persists(
    app, preferences, monkeypatch, choice,
):
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or choice,
    )
    shell = ShellWindow()
    try:
        assert shell._tabs.count() == 1
        assert asked == []
        # The sample is visible now, but choosing waits for a new tab.
        shell.enable_initial_profile_choice(prompt_now=False)
        assert asked == []
        assert "ui_profile" not in _stored(preferences)
        shell.add_project_tab()
        assert asked == [shell]
        assert _profiles(shell) == [choice, choice]
        stored = _stored(preferences)
        assert stored["ui_profile"] == choice.value
        assert stored["sample_loaded_revision"] == 3
        assert stored["other_user_setting"] == {"value": 42}
        shell.add_project_tab()
        assert asked == [shell]
        assert _profiles(shell) == [choice, choice, choice]
    finally:
        shell.close()

    # A later application launch uses the same selection without asking.
    again = ShellWindow()
    try:
        again.enable_initial_profile_choice(prompt_now=True)
        assert asked == [shell]
        assert _profiles(again) == [choice]
        again.add_project_tab()
        assert _profiles(again) == [choice, choice]
        assert asked == [shell]
    finally:
        again.close()


@pytest.mark.parametrize("choice", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_second_launch_asks_immediately_and_remembers_choice(
    app, preferences, monkeypatch, choice,
):
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or choice,
    )
    shell = ShellWindow()
    try:
        assert asked == []
        shell.enable_initial_profile_choice(prompt_now=True)
        assert asked == [shell]
        assert _profiles(shell) == [choice]
        assert _stored(preferences)["ui_profile"] == choice.value
        shell.add_project_tab()
        assert asked == [shell]
        assert _profiles(shell) == [choice, choice]
    finally:
        shell.close()


@pytest.mark.parametrize("choice", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_existing_profile_does_not_prompt_or_change(
    app, preferences, monkeypatch, choice,
):
    stored = _stored(preferences)
    stored["ui_profile"] = choice.value
    preferences.write_text(json.dumps(stored), encoding="utf-8")
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.STANDARD,
    )
    shell = ShellWindow()
    try:
        shell.enable_initial_profile_choice(prompt_now=True)
        shell.add_project_tab()
        assert asked == []
        assert _profiles(shell) == [choice, choice]
        assert _stored(preferences)["ui_profile"] == choice.value
    finally:
        shell.close()


def test_cancel_does_not_mark_choice_and_retries_on_next_tab(
    app, preferences, monkeypatch,
):
    responses = iter([None, UiProfile.RESEARCH])
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or next(responses),
    )
    shell = ShellWindow()
    try:
        shell.enable_initial_profile_choice(prompt_now=False)
        shell.add_project_tab()
        assert len(asked) == 1
        assert "ui_profile" not in _stored(preferences)
        shell.add_project_tab()
        assert len(asked) == 2
        assert _stored(preferences)["ui_profile"] == "research"
        assert all(profile is UiProfile.RESEARCH for profile in _profiles(shell))
    finally:
        shell.close()


def test_failed_save_does_not_mark_choice_and_retries(
    app, preferences, monkeypatch,
):
    asked = []
    warnings = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.RESEARCH,
    )
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: warnings.append(args),
    )
    shell = ShellWindow()
    try:
        shell.enable_initial_profile_choice(prompt_now=False)
        with monkeypatch.context() as failure:
            def fail_replace(*_args):
                raise OSError("simulated preferences write failure")
            failure.setattr(ui_profile.os, "replace", fail_replace)
            shell.add_project_tab()
        assert len(asked) == 1
        assert warnings
        assert "ui_profile" not in _stored(preferences)
        assert all(profile is UiProfile.STANDARD for profile in _profiles(shell))
        shell.add_project_tab()
        assert len(asked) == 2
        assert _stored(preferences)["ui_profile"] == "research"
        assert all(profile is UiProfile.RESEARCH for profile in _profiles(shell))
        assert _stored(preferences)["other_user_setting"] == {"value": 42}
    finally:
        shell.close()

@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("choice", [UiProfile.STANDARD, UiProfile.RESEARCH, None])
def test_initial_choice_dialog_buttons_are_operable(
    app, preferences, language, choice,
):
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtTest import QTest

    old_language = i18n.get_language()
    i18n.set_language(language)
    shell = ShellWindow()
    observed = {}
    timeout = QTimer()
    timeout.setSingleShot(True)

    def interact():
        box = app.activeModalWidget()
        if not isinstance(box, QMessageBox):
            observed["error"] = "mode choice dialog was not active"
            return
        observed["title"] = box.windowTitle()
        observed["text"] = box.text()
        observed["buttons"] = [button.text() for button in box.buttons()]
        labels = {
            "ja": {UiProfile.STANDARD: "標準解析", UiProfile.RESEARCH: "研究モード"},
            "en": {UiProfile.STANDARD: "Standard Mode", UiProfile.RESEARCH: "Lab Mode"},
        }
        button = (
            box.button(QMessageBox.Cancel) if choice is None else
            next((item for item in box.buttons()
                  if item.text() == labels[language][choice]), None)
        )
        if button is None:
            observed["error"] = "requested button was missing"
            box.reject()
            return
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def close_on_timeout():
        observed["timeout"] = True
        modal = app.activeModalWidget()
        if isinstance(modal, QMessageBox):
            modal.reject()

    try:
        QTimer.singleShot(0, interact)
        timeout.timeout.connect(close_on_timeout)
        timeout.start(3000)
        selected = shell._ask_initial_ui_profile()
        timeout.stop()
        assert observed.get("error") is None
        assert not observed.get("timeout", False)
        assert selected is choice
        if language == "ja":
            assert observed["title"] == "解析モードの選択"
            assert {"標準解析", "研究モード"} <= set(observed["buttons"])
        else:
            assert observed["title"] == "Choose analysis mode"
            assert {"Standard Mode", "Lab Mode"} <= set(observed["buttons"])
    finally:
        timeout.stop()
        shell.close()
        i18n.set_language(old_language)

@pytest.mark.parametrize("choice", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_tab_opened_while_sample_loading_is_prompted_after_sample_display(
    app, preferences, monkeypatch, choice,
):
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or choice,
    )
    shell = ShellWindow()
    try:
        shell.add_project_tab()
        assert shell._tabs.count() == 2
        assert asked == []
        assert "ui_profile" not in _stored(preferences)

        # The sample has now finished displaying; another tab is already open.
        shell.enable_initial_profile_choice(prompt_now=False)
        QTest.qWait(20)
        assert asked == [shell]
        assert _profiles(shell) == [choice, choice]
        assert _stored(preferences)["ui_profile"] == choice.value
        shell.add_project_tab()
        assert asked == [shell]
        assert _profiles(shell) == [choice, choice, choice]
    finally:
        shell.close()


def test_choice_waits_until_all_other_tab_project_loads_finish(
    app, preferences, monkeypatch,
):
    from PySide6.QtTest import QTest
    from src.gui.app_window import _ProjectLoadRequest

    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.RESEARCH,
    )
    shell = ShellWindow()
    first = shell.current_main_window()
    second = shell.add_project_tab()
    requests = [
        _ProjectLoadRequest(object(), "first-loading.dicproj", preparing=True),
        _ProjectLoadRequest(object(), "second-loading.dicproj", preparing=True),
    ]
    first._project_load_request = requests[0]
    second._project_load_request = requests[1]
    try:
        shell.enable_initial_profile_choice(prompt_now=False)
        QTest.qWait(20)
        assert asked == []
        assert "ui_profile" not in _stored(preferences)

        first._finish_project_load(requests[0], True)
        QTest.qWait(20)
        assert asked == []
        assert "ui_profile" not in _stored(preferences)

        second._finish_project_load(requests[1], True)
        QTest.qWait(20)
        assert asked == [shell]
        assert _profiles(shell) == [UiProfile.RESEARCH, UiProfile.RESEARCH]
        assert _stored(preferences)["ui_profile"] == "research"
    finally:
        first._project_load_request = None
        second._project_load_request = None
        shell.close()


def test_reentrant_request_during_choice_does_not_show_another_dialog(
    app, preferences, monkeypatch,
):
    from PySide6.QtTest import QTest

    asked = []

    def ask_again_during_dialog(shell):
        asked.append(shell)
        if len(asked) == 1:
            shell._offer_initial_ui_profile()
        return UiProfile.RESEARCH

    monkeypatch.setattr(ShellWindow, "_ask_initial_ui_profile", ask_again_during_dialog)
    shell = ShellWindow()
    try:
        shell.enable_initial_profile_choice(prompt_now=True)
        QTest.qWait(20)
        assert asked == [shell]
        assert _profiles(shell) == [UiProfile.RESEARCH]
        assert _stored(preferences)["ui_profile"] == "research"
    finally:
        shell.close()



def test_choice_waits_for_other_tab_pending_save(
    app, preferences, monkeypatch,
):
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.RESEARCH,
    )
    shell = ShellWindow()
    first = shell.current_main_window()
    shell.add_project_tab()
    from src.gui.widgets import acquire_project_save_ui_lock, release_project_save_ui_lock

    owner = object()
    assert acquire_project_save_ui_lock(first, owner)
    first._pending_project_save_request = owner
    try:
        shell.enable_initial_profile_choice(prompt_now=False)
        QTest.qWait(250)
        assert asked == []
        assert "ui_profile" not in _stored(preferences)

        # During the actual archive write the pending request is already gone,
        # but the same owner keeps the save UI lock until the worker finishes.
        first._pending_project_save_request = None
        QTest.qWait(250)
        assert asked == []
        assert not shell.isEnabled()
        assert release_project_save_ui_lock(first, owner)
        QTest.qWait(300)
        assert asked == [shell]
        assert _profiles(shell) == [UiProfile.RESEARCH, UiProfile.RESEARCH]
        assert _stored(preferences)["ui_profile"] == "research"
    finally:
        first._pending_project_save_request = None
        release_project_save_ui_lock(first, owner)
        shell.close()


@pytest.mark.parametrize("close_allowed", [True, False])
def test_pending_choice_timer_respects_window_close_outcome(
    app, preferences, monkeypatch, close_allowed,
):
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.RESEARCH,
    )
    shell = ShellWindow()
    shell.show()
    first = shell.current_main_window()
    try:
        shell.enable_initial_profile_choice(prompt_now=False)
        shell._schedule_initial_profile_choice()
        assert shell._profile_choice_timer.isActive()
        with monkeypatch.context() as close_check:
            if not close_allowed:
                close_check.setattr(first, "_prepare_close_from_shell", lambda: False)
            assert shell.close() is close_allowed
        QTest.qWait(20)
        if close_allowed:
            assert asked == []
            assert not shell._profile_choice_timer.isActive()
            assert "ui_profile" not in _stored(preferences)
        else:
            assert asked == [shell]
            assert _stored(preferences)["ui_profile"] == "research"
    finally:
        shell.close()
