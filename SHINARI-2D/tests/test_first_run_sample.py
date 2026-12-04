from __future__ import annotations

import json
import logging
import os
import time

import cv2
import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt

import src.main as main_module
from src.gui.ui_profile import UiProfile

# The official logo.  It is the heat-map rectangle of the sample's last frame,
# enlarged to 1024 x 1024, with axis arrows (top left) and a color bar (right
# edge) drawn on top.
OFFICIAL_LOGO = main_module._ROOT / "assets" / "logo" / "SHINARI-2D-logo-official.png"
# Heat-map rectangle of the sample in its 512 x 512 view: the analysis grid,
# drawn at its initial positions, runs from pixel 24 to pixel 488 in both
# directions (117 points, 4 pixels apart).
_HEATMAP_ORIGIN, _HEATMAP_SIZE = 24, 465
# Limits within which a view counts as the official logo.  The differences are
# in 8-bit levels and the correlation is between gray levels (1 = same pattern).
# Measured with OpenCV 4.13.0 on Windows 11, offscreen Qt platform:
#   opening view (thickness-direction strain, last frame)   4.851 /  30 /  0.98899
#   in-plane strain Exx, last frame                       107.749 / 174 / -0.68469
#   thickness-direction strain, frame 5 of 10              22.959 / 169 /  0.94250
_MAX_MEAN_ABS_DIFF = 10.0
_MAX_ABS_DIFF = 60
_MIN_LUMA_CORRELATION = 0.97


class _FakeSignal:
    def __init__(self) -> None:
        self._slots = []

    def connect(self, slot) -> None:
        self._slots.append(slot)

    def disconnect(self, slot) -> None:
        if slot not in self._slots:
            raise TypeError("slot is not connected")
        self._slots.remove(slot)

    def emit(self, *args) -> None:
        for slot in tuple(self._slots):
            slot(*args)


class _FakeStatusBar:
    def __init__(self) -> None:
        self.messages = []

    def showMessage(self, message, *_args) -> None:
        self.messages.append(str(message))


class _FakeMainWindow:
    def __init__(self, *, started: bool = True, synchronous_success=None) -> None:
        self.project_load_finished = _FakeSignal()
        self._status = _FakeStatusBar()
        self.started = started
        self.synchronous_success = synchronous_success
        self.calls = []

    def statusBar(self):
        return self._status

    def _load_project_path(
        self,
        path,
        *,
        bind_save_path=True,
        completion_token=None,
        bundled_sample=False,
    ):
        self.calls.append((path, bind_save_path, completion_token))
        self.bundled_sample_flags = getattr(self, "bundled_sample_flags", [])
        self.bundled_sample_flags.append(bundled_sample)
        if self.synchronous_success is not None:
            self.project_load_finished.emit(
                completion_token,
                os.path.normcase(os.path.abspath(path)),
                bool(self.synchronous_success),
            )
        return self.started


class _FakeShell:
    def __init__(self, window) -> None:
        self.window = window
        self.mode_choices = []

    def current_main_window(self):
        return self.window

    def enable_initial_profile_choice(self, *, prompt_now=False):
        self.mode_choices.append(prompt_now)


def _prepare_paths(monkeypatch, tmp_path):
    sample = tmp_path / "samples" / "SHINARI-Logo-2D.dicproj"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"test sample")
    preference = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(main_module, "SAMPLE_PROJECT_PATH", sample)
    monkeypatch.setattr(main_module, "_SAMPLE_PREF_PATH", preference)
    return sample, preference


def _wait_for_presented_frame(window, app, index):
    """Require the selected frame after opening or a later asynchronous seek."""
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        app.processEvents()
        if (window._presented_frame_index == index
                and window._current_result is window._lookup_result_for_index(index)
                and window._pending_playback_display is None):
            return
        QTest.qWait(5)
    pytest.fail(f"sample frame {index} was not presented after loading")


def _wait_for_project_open(window):
    """Wait for archive restore and all display preparation required at open."""
    worker = window._io_thread
    assert worker is not None and worker.wait(5000)
    deadline = time.monotonic() + 15.0
    while window._io_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window._io_thread is None, window._busy._sub_label.text()


def _open_real_sample_as_first_launch(window, app, monkeypatch, tmp_path):
    """Open the bundled sample through the first-launch entry point.

    Returns the path of the temporary preference file that records the display.
    """
    preference = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(main_module, "_SAMPLE_PREF_PATH", preference)
    monkeypatch.setattr(
        main_module, "SAMPLE_PROJECT_PATH",
        main_module._ROOT / "samples" / "SHINARI-Logo-2D.dicproj",
    )
    main_module._maybe_load_sample_project(
        _FakeShell(window), logging.getLogger("test")
    )
    _wait_for_project_open(window)
    _wait_for_presented_frame(window, app, window._playback.index())
    return preference


def _difference_from_official_logo(view_bgr):
    """Compare the heat-map rectangle of a view with the official logo.

    Returns the mean and the maximum difference in 8-bit levels (the largest
    of the three color channels at each pixel) and the correlation between
    the gray levels of the two images.  The axis arrows and the color bar of
    the official image are not part of the application view, so those two
    areas are left out.
    """
    official = cv2.imdecode(
        np.fromfile(str(OFFICIAL_LOGO), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert official is not None and official.shape == (1024, 1024, 3)
    assert view_bgr is not None and view_bgr.shape == (512, 512, 3)
    stop = _HEATMAP_ORIGIN + _HEATMAP_SIZE
    rectangle = view_bgr[_HEATMAP_ORIGIN:stop, _HEATMAP_ORIGIN:stop]
    enlarged = cv2.resize(rectangle, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    compared = np.ones((1024, 1024), dtype=bool)
    compared[: int(0.50 * 1024), : int(0.47 * 1024)] = False  # axis arrows
    compared[:, int(0.925 * 1024):] = False  # color bar
    difference = np.abs(
        enlarged.astype(np.int16) - official.astype(np.int16)
    ).max(axis=-1)[compared]
    view_gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY).astype(np.float64)
    logo_gray = cv2.cvtColor(official, cv2.COLOR_BGR2GRAY).astype(np.float64)
    correlation = np.corrcoef(view_gray[compared], logo_gray[compared])[0, 1]
    return float(difference.mean()), int(difference.max()), float(correlation)


def _is_the_official_logo(difference) -> bool:
    mean_abs, max_abs, correlation = difference
    return (
        mean_abs <= _MAX_MEAN_ABS_DIFF
        and max_abs <= _MAX_ABS_DIFF
        and correlation >= _MIN_LUMA_CORRELATION
    )


@pytest.mark.parametrize("settings, expected", [
    ({"sample_loaded": True}, False),
    ({"sample_loaded": True, "sample_loaded_revision": 2}, False),
    ({"sample_loaded_revision": 3}, True),
    ({"sample_loaded_revision": 4}, True),
    ({"sample_loaded_revision": "3"}, False),
    ({"sample_loaded_revision": True}, False),
])
def test_loaded_marker_requires_sample_revision(
    monkeypatch, tmp_path, settings, expected,
):
    _sample, preference = _prepare_paths(monkeypatch, tmp_path)
    preference.parent.mkdir(parents=True)
    preference.write_text(json.dumps(settings), encoding="utf-8")

    assert main_module._sample_already_loaded() is expected


def test_sample_opens_once_more_after_the_revision_bump(monkeypatch, tmp_path):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    preference.parent.mkdir(parents=True)
    preference.write_text(
        json.dumps({"sample_loaded": True, "sample_loaded_revision": 2, "language": "en"}),
        encoding="utf-8",
    )
    window = _FakeMainWindow()
    shell = _FakeShell(window)

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    assert len(window.calls) == 1
    window.project_load_finished.emit(
        window.calls[0][2], os.path.normcase(os.path.abspath(sample)), True
    )
    stored = json.loads(preference.read_text(encoding="utf-8"))
    assert stored["sample_loaded_revision"] == 3
    assert stored["sample_loaded"] is True
    assert stored["language"] == "en"

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    assert len(window.calls) == 1


def test_sample_failure_after_the_bump_keeps_revision_2(monkeypatch, tmp_path):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    preference.parent.mkdir(parents=True)
    preference.write_text(
        json.dumps({"sample_loaded": True, "sample_loaded_revision": 2, "language": "en"}),
        encoding="utf-8",
    )
    before = preference.read_bytes()
    window = _FakeMainWindow()
    shell = _FakeShell(window)

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    assert len(window.calls) == 1
    window.project_load_finished.emit(
        window.calls[0][2], os.path.normcase(os.path.abspath(sample)), False
    )
    assert preference.read_bytes() == before

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    assert len(window.calls) == 2


def test_success_is_marked_only_after_matching_gui_completion(
    monkeypatch, tmp_path,
):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow()

    main_module._maybe_load_sample_project(
        _FakeShell(window), logging.getLogger("test")
    )

    assert len(window.calls) == 1
    assert window.calls[0][1] is False
    # The load request identifies the bundled sample as a template.
    assert window.bundled_sample_flags == [True]
    assert not preference.exists()
    token = window.calls[0][2]
    window.project_load_finished.emit(
        token, os.path.normcase(os.path.abspath(sample)), True
    )

    stored = json.loads(preference.read_text(encoding="utf-8"))
    assert stored["sample_loaded"] is True
    assert stored["sample_loaded_revision"] == 3
    expected = main_module.tr(
        "同梱サンプルを読み込みました: {name}"
        "（数式で与えた変位から、体積一定を仮定して推定した奥行き方向ひずみを表示）"
    ).format(name=sample.name)
    assert expected in window._status.messages


def test_failed_completion_remains_retryable(monkeypatch, tmp_path):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow()
    shell = _FakeShell(window)

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    first_token = window.calls[-1][2]
    window.project_load_finished.emit(
        first_token, os.path.normcase(os.path.abspath(sample)), False
    )
    assert not preference.exists()

    main_module._maybe_load_sample_project(shell, logging.getLogger("test"))
    assert len(window.calls) == 2
    assert window.calls[-1][2] is not first_token
    assert shell.mode_choices == []


def test_first_launch_offers_mode_only_after_the_sample_finishes(monkeypatch, tmp_path):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow()
    shell = _FakeShell(window)
    main_module._prepare_first_launch(shell, logging.getLogger("test"))
    assert shell.mode_choices == []
    token = window.calls[0][2]
    window.project_load_finished.emit(token, os.path.normcase(os.path.abspath(sample)), True)
    assert shell.mode_choices == [False]
    assert json.loads(preference.read_text(encoding="utf-8"))["sample_loaded_revision"] == 3

    next_shell = _FakeShell(_FakeMainWindow())
    main_module._prepare_first_launch(next_shell, logging.getLogger("test"))
    assert next_shell.window.calls == []
    assert next_shell.mode_choices == [True]


def test_real_sample_opens_before_mode_choice_and_new_tab(
        app, monkeypatch, tmp_path):
    from src.gui import ui_profile
    from src.gui.shell_window import ShellWindow

    preference = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(main_module, "_SAMPLE_PREF_PATH", preference)
    monkeypatch.setattr(ui_profile, "_PREF_PATH", preference)
    monkeypatch.setattr(
        main_module, "SAMPLE_PROJECT_PATH",
        main_module._ROOT / "samples" / "SHINARI-Logo-2D.dicproj",
    )
    asked = []
    monkeypatch.setattr(
        ShellWindow, "_ask_initial_ui_profile",
        lambda self: asked.append(self) or UiProfile.RESEARCH,
    )
    shell = ShellWindow()
    first = shell.current_main_window()
    try:
        main_module._prepare_first_launch(shell, logging.getLogger("test"))
        assert asked == []
        _wait_for_project_open(first)
        assert len(first._results) == 10
        assert shell._initial_profile_ready and asked == []
        second = shell.add_project_tab()
        assert asked == [shell]
        assert first._ui_profile_policy.profile is UiProfile.RESEARCH
        assert second._ui_profile_policy.profile is UiProfile.RESEARCH
        assert json.loads(preference.read_text(encoding="utf-8"))["ui_profile"] == "research"
    finally:
        assert shell.close()


def test_missing_sample_and_rejected_start_never_mark_success(
    monkeypatch, tmp_path,
):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    sample.unlink()
    missing_window = _FakeMainWindow()
    main_module._maybe_load_sample_project(
        _FakeShell(missing_window), logging.getLogger("test")
    )
    assert missing_window.calls == []

    sample.write_bytes(b"test sample")
    rejected_window = _FakeMainWindow(started=False)
    main_module._maybe_load_sample_project(
        _FakeShell(rejected_window), logging.getLogger("test")
    )
    assert len(rejected_window.calls) == 1
    assert rejected_window.project_load_finished._slots == []
    assert not preference.exists()


def test_synchronous_start_failure_is_handled_once(monkeypatch, tmp_path):
    _sample, preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow(started=False, synchronous_success=False)

    main_module._maybe_load_sample_project(
        _FakeShell(window), logging.getLogger("test")
    )

    assert len(window.calls) == 1
    assert window.project_load_finished._slots == []
    assert not preference.exists()
    assert any("次回起動時に再試行" in item for item in window._status.messages)


def test_stale_or_duplicate_completion_cannot_mark_twice(
    monkeypatch, tmp_path,
):
    sample, _preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow()
    marks = []
    monkeypatch.setattr(
        main_module, "_mark_sample_loaded", lambda: marks.append(True) or True
    )

    main_module._maybe_load_sample_project(
        _FakeShell(window), logging.getLogger("test")
    )
    token = window.calls[0][2]
    expected = os.path.normcase(os.path.abspath(sample))
    window.project_load_finished.emit(object(), expected, True)
    window.project_load_finished.emit(token, expected + ".other", True)
    assert marks == []

    window.project_load_finished.emit(token, expected, True)
    window.project_load_finished.emit(token, expected, True)
    assert marks == [True]


def test_marker_write_failure_reports_unrecorded_display(
    monkeypatch, tmp_path,
):
    sample, preference = _prepare_paths(monkeypatch, tmp_path)
    window = _FakeMainWindow()
    monkeypatch.setattr(main_module, "_mark_sample_loaded", lambda: False)

    main_module._maybe_load_sample_project(
        _FakeShell(window), logging.getLogger("test")
    )
    token = window.calls[0][2]
    window.project_load_finished.emit(
        token, os.path.normcase(os.path.abspath(sample)), True
    )

    assert not preference.exists()
    assert any("表示済み状態を保存できませんでした" in item
               for item in window._status.messages)


def test_corrupt_preference_is_never_overwritten(monkeypatch, tmp_path):
    _sample, preference = _prepare_paths(monkeypatch, tmp_path)
    preference.parent.mkdir(parents=True)
    preference.write_text("{broken", encoding="utf-8")

    assert main_module._mark_sample_loaded() is False
    assert preference.read_text(encoding="utf-8") == "{broken"


def test_atomic_replace_failure_preserves_existing_preferences(
    monkeypatch, tmp_path,
):
    _sample, preference = _prepare_paths(monkeypatch, tmp_path)
    preference.parent.mkdir(parents=True)
    original = json.dumps({"language": "en"})
    preference.write_text(original, encoding="utf-8")

    def fail_replace(_source, _target):
        raise PermissionError("test replacement failure")

    monkeypatch.setattr(main_module.os, "replace", fail_replace)
    assert main_module._mark_sample_loaded() is False
    assert preference.read_text(encoding="utf-8") == original
    assert list(preference.parent.glob(".app_preferences_*.tmp")) == []


def test_bundled_sample_load_records_revision_and_populates_gui(
    main_window, app, monkeypatch, tmp_path,
):
    preference = tmp_path / "config" / "app_preferences.json"
    real_sample = (
        main_module._ROOT / "samples" / "SHINARI-Logo-2D.dicproj"
    )
    monkeypatch.setattr(main_module, "_SAMPLE_PREF_PATH", preference)
    monkeypatch.setattr(main_module, "SAMPLE_PROJECT_PATH", real_sample)
    # A new installation starts in Standard analysis.
    assert main_window._ui_profile_policy.profile is UiProfile.STANDARD

    main_module._maybe_load_sample_project(
        _FakeShell(main_window), logging.getLogger("test")
    )
    assert not preference.exists()
    _wait_for_project_open(main_window)
    _wait_for_presented_frame(main_window, app, main_window._playback.index())
    stored = json.loads(preference.read_text(encoding="utf-8"))
    assert stored["sample_loaded_revision"] == 3
    assert len(main_window._results) == 10
    assert main_window._strain_source_value() == "grid"
    assert main_window._current_frame is not None
    assert main_window._current_project_path is None
    # The original sample's purpose is the logo opening view, not just loaded arrays.
    assert main_window._selected_overlay_key() == "ezz"
    assert main_window._incompressibility_mode() == "linear"
    assert main_window._combo_overlay_cmap.currentData() == "shinari_blue_glow"
    assert main_window._selected_display_mode() == "heatmap_raw"
    assert main_window._spin_cbar_min.value() == -0.03
    assert main_window._spin_cbar_max.value() == 0.03
    assert main_window._slider_opacity.value() == 60
    assert main_window._current_result is main_window._results[-1]
    # The logo view is shown in Standard analysis: the heat map of the last
    # frame over that frame, drawn at the initial positions.
    assert main_window._ui_profile_policy.profile is UiProfile.STANDARD
    assert main_window._combo_display_mode.currentData() == "heatmap_raw"
    assert main_window._playback.total() == 11
    assert main_window._playback.index() == main_window._playback.total() - 1
    assert main_window._draw_style() == "smooth_fixed"
    # The constant-volume controls stay a Lab Mode feature: the group is not
    # shown, and its stored setting is what offers the field for the sample.
    assert main_window._incompressibility_group.isHidden()
    assert main_window._chk_incompressibility.isChecked()

    # Loading the first-run sample must return usable menus, not just a view.
    main_window.show()
    app.processEvents()
    bar = main_window.menuBar()
    assert len(bar.actions()) == 3
    for action in bar.actions():
        menu = action.menu()
        try:
            QTest.mouseClick(bar, Qt.LeftButton,
                             pos=bar.actionGeometry(action).center())
            assert menu.isVisible(), action.text()
        finally:
            menu.close()


@pytest.mark.parametrize("display_changed_before_opening", [False, True])
def test_first_launch_view_of_the_sample_is_the_official_logo_image(
    main_window, app, monkeypatch, tmp_path, display_changed_before_opening,
):
    """A Standard-analysis start draws the sample as the official logo.

    The settings checked elsewhere can all be right while the picture is not,
    so this test compares the drawn image itself with the official PNG.  The
    same comparison must reject the in-plane view and an earlier frame, which
    shows that it can tell the logo from other views of the same sample.
    """
    window = main_window
    assert window._ui_profile_policy.profile is UiProfile.STANDARD
    if display_changed_before_opening:
        # A project does not store these display controls, so the opening
        # view must not depend on what they were set to before.
        vectors = window._combo_display_mode.findData("vectors")
        assert vectors >= 0
        window._combo_display_mode.setCurrentIndex(vectors)
        window._spin_cbar_min.setValue(-0.5)
        window._spin_cbar_max.setValue(0.5)
        window._slider_opacity.setValue(100)
        assert window._selected_display_mode() == "vectors"

    preference = _open_real_sample_as_first_launch(
        window, app, monkeypatch, tmp_path
    )

    stored = json.loads(preference.read_text(encoding="utf-8"))
    assert stored["sample_loaded_revision"] == 3
    assert window._ui_profile_policy.profile is UiProfile.STANDARD
    assert window._incompressibility_group.isHidden()
    assert window._selected_overlay_key() == "ezz"
    assert window._combo_overlay_cmap.currentData() == "shinari_blue_glow"
    assert window._selected_display_mode() == "heatmap_raw"
    assert window._spin_cbar_min.value() == -0.03
    assert window._spin_cbar_max.value() == 0.03
    assert window._slider_opacity.value() == 60
    assert window._playback.index() == window._playback.total() - 1
    assert window._current_result is window._results[-1]

    opening = _difference_from_official_logo(
        window._compose_display_image(update_side_panels=False)
    )
    mean_abs, max_abs, correlation = opening
    assert mean_abs <= _MAX_MEAN_ABS_DIFF, opening
    assert max_abs <= _MAX_ABS_DIFF, opening
    assert correlation >= _MIN_LUMA_CORRELATION, opening

    # The in-plane strain view of the same frame is not the logo.
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("exx"))
    app.processEvents()
    assert window._selected_overlay_key() == "exx"
    in_plane = _difference_from_official_logo(
        window._compose_display_image(update_side_panels=False)
    )
    assert not _is_the_official_logo(in_plane), in_plane
    assert in_plane[0] > _MAX_MEAN_ABS_DIFF, in_plane
    assert in_plane[1] > _MAX_ABS_DIFF, in_plane
    assert in_plane[2] < _MIN_LUMA_CORRELATION, in_plane

    # Nor is an earlier frame of the thickness-direction strain.
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("ezz"))
    window._pb_set_index(5)
    _wait_for_presented_frame(window, app, 5)
    assert window._selected_overlay_key() == "ezz"
    assert window._playback.index() == 5
    earlier = _difference_from_official_logo(
        window._compose_display_image(update_side_panels=False)
    )
    assert not _is_the_official_logo(earlier), earlier


def test_sample_view_failure_completes_unsuccessfully_and_retries(
    main_window, app, monkeypatch, tmp_path,
):
    """A display failure must use the load failure route, not escape Qt's slot."""
    import sys
    import src.gui.app_window as window_module

    preference = tmp_path / "sample_preferences.json"
    monkeypatch.setattr(main_module, "_SAMPLE_PREF_PATH", preference)
    escaped = []
    messages = []
    completions = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: escaped.append(args))
    monkeypatch.setattr(
        window_module.QMessageBox, "critical",
        lambda _parent, _title, text, *args: messages.append(text),
    )
    main_window.project_load_finished.connect(
        lambda _token, _path, success: completions.append(success)
    )
    original_view = main_window._apply_bundled_sample_view

    def fail_view():
        raise RuntimeError("injected sample view failure")

    monkeypatch.setattr(main_window, "_apply_bundled_sample_view", fail_view)
    main_module._maybe_load_sample_project(
        _FakeShell(main_window), logging.getLogger("test")
    )
    _wait_for_project_open(main_window)
    assert completions == [False]
    assert escaped == []
    assert messages
    assert not preference.exists()

    monkeypatch.setattr(main_window, "_apply_bundled_sample_view", original_view)
    main_module._maybe_load_sample_project(
        _FakeShell(main_window), logging.getLogger("test")
    )
    _wait_for_project_open(main_window)
    assert completions == [False, True]
    assert json.loads(preference.read_text(encoding="utf-8"))["sample_loaded_revision"] == 3
    assert escaped == []


def test_sample_view_shows_no_saturation_mark(main_window, app, monkeypatch, tmp_path):
    from src import i18n
    from src.gui import theme

    monkeypatch.setattr(i18n, "_LANG", "ja")
    _open_real_sample_as_first_launch(main_window, app, monkeypatch, tmp_path)
    assert main_window._bundled_sample_results_shown()
    assert main_window._lbl_stats.text() == (
        "値域: 最小=-0.0513  平均=-0.03059  最大=0.03007"
    )

    def assert_not_saturated():
        text = main_window._lbl_stats.text()
        assert "飽和" not in text
        assert "saturated" not in text
        style = main_window._lbl_stats.styleSheet()
        assert theme.c("text_muted") in style
        assert theme.c("status_error") not in style

    assert_not_saturated()
    for index in range(1, 11):
        main_window._pb_set_index(index)
        _wait_for_presented_frame(main_window, app, index)
        assert main_window._playback.index() == index
        assert_not_saturated()
    main_window._combo_overlay.setCurrentIndex(
        main_window._combo_overlay.findData("exx")
    )
    app.processEvents()
    assert main_window._selected_overlay_key() == "exx"
    assert_not_saturated()


def test_saturation_mark_returns_after_the_sample_is_replaced(
    main_window, app, monkeypatch, tmp_path,
):
    from src import i18n
    from src.gui import theme

    monkeypatch.setattr(i18n, "_LANG", "ja")
    _open_real_sample_as_first_launch(main_window, app, monkeypatch, tmp_path)
    assert main_window._bundled_sample_results_shown()
    assert "飽和" not in main_window._lbl_stats.text()
    displayed = main_window._select_result_for_mode(
        main_window._current_result, main_window._selected_display_mode()
    )
    data = getattr(displayed, main_window._selected_overlay_key())
    main_window._bundled_sample_generation = None
    main_window._update_stats_label(data)

    assert "飽和" in main_window._lbl_stats.text()
    assert theme.c("status_error") in main_window._lbl_stats.styleSheet()


def test_sample_description_returns_after_display_preparation(
    main_window, app, monkeypatch, tmp_path,
):
    """Preparation progress leaves the status bar once the frame is shown.

    The first-launch description tells a new user that the sample shows
    prescribed values, not calculated ones. Optional background preparation
    must not remove it, whether navigation uses stored values immediately or
    temporarily waits for a derived display component.
    """
    from src import i18n
    from src.i18n import tr

    monkeypatch.setattr(i18n, "_LANG", "ja")
    window = main_window
    _open_real_sample_as_first_launch(window, app, monkeypatch, tmp_path)
    description = tr(
        "同梱サンプルを読み込みました: {name}"
        "（数式で与えた変位から、体積一定を仮定して推定した奥行き方向ひずみを表示）"
    ).format(name=main_module.SAMPLE_PROJECT_PATH.name)
    preparing = "の表示を準備中"
    assert not window._busy._active

    def settled():
        return (window._pending_playback_display is None
                and window._viewport.preparation_message() == "")

    for index in (window._playback.index(), 5):
        if index != window._playback.index():
            window._pb_set_index(index)
            _wait_for_presented_frame(window, app, index)
        deadline = time.monotonic() + 10.0
        while not settled() and time.monotonic() < deadline:
            app.processEvents()
            QTest.qWait(5)
        assert settled()
        current = window.statusBar().currentMessage()
        assert preparing not in current, current
        assert current == description
    # Completion of opening no longer implies that every frame's optional
    # arrays are ready. The permanent sample description must nevertheless be
    # restored after each displayed frame, with the project remaining usable.
    assert window.centralWidget().isEnabled() and window.menuBar().isEnabled()
    assert not window._busy._active
