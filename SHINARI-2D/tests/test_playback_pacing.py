"""Elapsed-time playback, capture-time basis, and speed control regressions."""

from types import SimpleNamespace
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QSignalBlocker
from PySide6.QtTest import QTest

from src.gui.app_window import PLAYBACK_SPEED_STOPS
from src.gui.widgets import PlaybackBarFrame, PlaybackController


class _Loader:
    def __init__(self, count=3000, step=1):
        self.count = count
        self.step = step
        self.start = 0
        self.frames = []

    def total_frames(self):
        return self.count

    def get_frame(self, index):
        self.frames.append(index)
        return np.full((8, 8), index % 256, np.uint8)

    def close(self):
        pass


@pytest.fixture
def clock(monkeypatch):
    from src.gui import widgets
    now = [100.0]
    monkeypatch.setattr(widgets.time, "monotonic", lambda: now[0])
    return now


def test_capture_1000fps_3000_images_end_at_three_seconds(app, clock):
    loader = _Loader()
    pc = PlaybackController(loader)
    pc.set_fps_target(1000)
    pc.set_loop(False)
    try:
        assert pc.predicted_duration_sec() == 3
        pc.play()
        clock[0] += 1.25
        pc._tick()
        assert pc.index() == 1250
        clock[0] = 103
        pc._tick()
        assert not pc.is_playing()
        assert pc.index() == 2999
        assert loader.frames[-1] == 2999
    finally:
        pc.pause()


def test_missing_fps_3000_images_take_ten_seconds(app, clock):
    pc = PlaybackController(_Loader())
    pc.set_loop(False)
    try:
        assert pc.predicted_duration_sec() == 10
        pc.play()
        clock[0] += 5
        pc._tick()
        assert pc.index() == 1500
        clock[0] += 5
        pc._tick()
        assert not pc.is_playing()
        assert pc.index() == 2999
    finally:
        pc.pause()


@pytest.mark.parametrize("wait_kind", ["decode", "correction"])
def test_slow_preparation_catches_up_without_restarting_the_clock(app, clock, wait_kind):
    loader = _Loader()
    pc = PlaybackController(loader)
    pc.set_fps_target(1000)
    waiting = [True]
    if wait_kind == "decode":
        pc._background_pending = True
    else:
        pc.set_presentation_pending_callback(lambda: waiting[0])
    try:
        pc.play()
        clock[0] += 0.7
        pc._tick()
        assert not loader.frames
        pc._background_pending = False
        waiting[0] = False
        clock[0] = 101
        pc._tick()
        assert loader.frames == [1000]
    finally:
        pc.pause()


def test_pending_decode_is_replaced_once_by_the_final_image(app, clock):
    pc = PlaybackController(_Loader())
    requests = []
    provider = SimpleNamespace(request=lambda index, **kw: requests.append(index),
                               cancel_pending=lambda: None, close=lambda **kw: None)
    pc.set_background_provider(provider)
    pc.set_fps_target(1000)
    pc.set_loop(False)
    try:
        pc.set_index(0)
        pc.play()
        clock[0] += 3
        pc._tick()
        pc._tick()
        assert requests == [0, 2999]
        assert not pc.is_playing()
    finally:
        pc.pause()
        pc.set_background_provider(None)


def test_pause_seek_and_speed_change_preserve_their_time_origins(app, clock):
    pc = PlaybackController(_Loader())
    pc.set_fps_target(100)
    try:
        pc.play()
        clock[0] += 1
        pc._tick()
        assert pc.index() == 100
        pc.pause()
        clock[0] += 20
        pc.play()
        clock[0] += 1
        pc._tick()
        assert pc.index() == 200
        pc.set_index(1000)
        clock[0] += 1
        pc._tick()
        assert pc.index() == 1100
        pc.set_speed(2)
        clock[0] += 1
        pc._tick()
        assert pc.index() == 1300
    finally:
        pc.pause()


def test_loop_uses_elapsed_time_after_a_long_delay(app, clock):
    pc = PlaybackController(_Loader())
    pc.set_fps_target(1000)
    try:
        pc.play()
        clock[0] += 7.5
        pc._tick()
        assert pc.index() == 1500
        assert pc.is_playing()
    finally:
        pc.pause()


def test_disabling_loop_finishes_the_current_cycle(app, clock):
    pc = PlaybackController(_Loader())
    pc.set_fps_target(1000)
    try:
        pc.play()
        clock[0] += 7.5
        pc._tick()
        assert pc.index() == 1500
        pc.set_loop(False)
        clock[0] += 0.5
        pc._tick()
        assert pc.index() == 2000
        assert pc.is_playing()
        clock[0] += 1
        pc._tick()
        assert pc.index() == 2999
        assert not pc.is_playing()
    finally:
        pc.pause()


def test_slow_real_loader_drops_frames_and_finishes_on_time(app):
    class _SlowLoader(_Loader):
        def get_frame(self, index):
            time.sleep(0.035)
            return super().get_frame(index)

    loader = _SlowLoader(120)
    pc = PlaybackController(loader)
    pc.set_fps_target(240)
    pc.set_loop(False)
    started = time.monotonic()
    try:
        pc.play()
        while pc.is_playing() and time.monotonic() - started < 3:
            QTest.qWait(5)
        elapsed = time.monotonic() - started
        assert not pc.is_playing()
        assert 0.45 <= elapsed < 1.2
        assert loader.frames[-1] == 119
        assert len(loader.frames) < 30
        assert any(b - a > 1 for a, b in zip(loader.frames, loader.frames[1:]))
    finally:
        pc.pause()


def test_gui_capture_step_fallback_and_speed_input(main_window, monkeypatch):
    loader = _Loader(count=300, step=10)
    main_window._loader = loader
    monkeypatch.setattr(main_window, "_on_tfilter_changed", lambda: None)
    blocker = QSignalBlocker(main_window._spin_fps)
    main_window._spin_fps.setValue(1000)
    del blocker
    main_window._setup_playback(300)
    assert main_window._playback.predicted_duration_sec() == 3
    assert "1000" in main_window._lbl_playback_info.text()
    main_window._combo_speed.setCurrentText("0.007x")
    assert main_window._playback.speed() == 0.007
    main_window._slider_speed.setValue(PLAYBACK_SPEED_STOPS.index(10.0))
    assert main_window._playback.speed() == 10
    main_window._combo_speed.setCurrentText("1x")
    main_window._spin_fps.setValue(0)
    assert main_window._playback.predicted_duration_sec() == 10
    assert "全体10秒" in main_window._lbl_playback_info.text()
    assert not hasattr(main_window, "_spin_pb_skip")


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-2", "abc", "1e308"])
def test_invalid_speed_does_not_poison_the_controller(main_window, value):
    main_window._loader = _Loader()
    main_window._setup_playback(3000)
    main_window._combo_speed.setCurrentText(value)
    main_window._finish_speed_edit()
    assert main_window._playback.speed() == 1
    assert main_window._playback.predicted_duration_sec() == 10
    assert main_window._combo_speed.currentText() == "1x"


def test_incomplete_speed_edit_restores_last_value_without_a_loader(main_window):
    main_window._combo_speed.setCurrentText("0.4x")
    main_window._combo_speed.setCurrentText("")
    main_window._finish_speed_edit()
    assert main_window._combo_speed.currentText() == "0.4x"


def test_speed_controls_stay_visible_at_820_by_620(main_window, app):
    main_window._loader = _Loader()
    main_window._setup_playback(3000)
    main_window.resize(820, 620)
    main_window.show()
    app.processEvents()
    for control in (main_window._slider_speed, main_window._combo_speed,
                    main_window._chk_loop, main_window._lbl_playback_info):
        assert control.isVisible()
        assert not main_window._controls_scroll.isAncestorOf(control)
        actual = QRect(control.mapTo(main_window, QPoint()), control.size())
        assert main_window.rect().contains(actual)
    label = main_window._lbl_playback_info
    assert label.height() >= 2 * label.fontMetrics().height()


def test_speed_slider_stops_at_round_values_and_typing_stays_free(main_window):
    main_window._loader = _Loader()
    main_window._setup_playback(3000)
    slider = main_window._slider_speed
    speeds = []
    for position in range(slider.minimum(), slider.maximum() + 1):
        slider.setValue(position)
        speeds.append(main_window._playback.speed())
    assert speeds == [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    main_window._combo_speed.setCurrentText("0.4x")
    assert main_window._playback.speed() == 0.4
    assert PLAYBACK_SPEED_STOPS[slider.value()] == 0.5
    main_window._combo_speed.setCurrentText("500x")
    assert main_window._playback.speed() == 500
    assert slider.value() == slider.maximum()
    main_window._combo_speed.setCurrentText("0.001x")
    assert main_window._playback.speed() == 0.001
    assert slider.value() == slider.minimum()


def test_speed_controls_sit_beside_the_buttons_when_they_fit(main_window, app):
    bar = main_window._slider_speed.parentWidget()
    original_parent = bar.parentWidget()
    slider = main_window._slider_speed
    play, last = main_window._btn_play, main_window._btn_to_end
    bar.setParent(None)
    try:
        bar.resize(900, 180)
        bar.show()
        app.processEvents()
        app.processEvents()
        assert slider.geometry().left() > last.geometry().right()
        assert abs(slider.geometry().center().y() - play.geometry().center().y()) <= 2
        assert slider.width() >= 200
        assert bar.rect().contains(main_window._chk_loop.geometry())
        bar.resize(470, 180)
        app.processEvents()
        app.processEvents()
        assert slider.geometry().top() >= play.geometry().bottom()
        assert bar.rect().contains(main_window._chk_loop.geometry())
    finally:
        bar.hide()
        bar.setParent(original_parent)


def test_buttons_and_speed_slider_share_the_room_without_a_gap(main_window, app):
    bar = main_window._slider_speed.parentWidget()
    original_parent = bar.parentWidget()
    window = main_window
    steps = (window._btn_to_start, window._btn_back_jump, window._btn_back_step,
             window._btn_fwd_step, window._btn_fwd_jump, window._btn_to_end)
    bar.setParent(None)
    try:
        spans, sliders = {}, {}
        for width in (900, 1400):
            bar.resize(width, 180)
            bar.show()
            app.processEvents()
            app.processEvents()
            step_widths = [button.width() for button in steps]
            # The layout rounds an odd remainder to some of them.
            assert max(step_widths) - min(step_widths) <= 1
            assert abs(window._btn_play.width() - 2 * min(step_widths)) <= 3
            # The speed group follows the last button at the group gap.
            gap = window._lbl_speed.geometry().left() - window._btn_to_end.geometry().right()
            assert gap <= PlaybackBarFrame._GROUP_GAP + 2
            assert bar.width() - window._chk_loop.geometry().right() <= 16
            spans[width] = (window._btn_to_end.geometry().right()
                            - window._btn_to_start.geometry().left())
            sliders[width] = window._slider_speed.width()
        # Beyond the slider's 200 px, the buttons get two thirds of a wider pane.
        assert sliders[900] >= 200
        grown = (spans[1400] - spans[900]) / (sliders[1400] - sliders[900])
        assert 1.7 < grown < 2.3
        # Stacked below the buttons, the slider spans its own row.
        bar.resize(470, 180)
        app.processEvents()
        app.processEvents()
        assert window._slider_speed.geometry().top() >= window._btn_play.geometry().bottom()
        assert bar.width() - window._chk_loop.geometry().right() <= 16
    finally:
        bar.hide()
        bar.setParent(original_parent)


def test_playback_controls_fit_a_compact_pane(main_window, app):
    # The whole app can have other pane minimums; the playback bar itself
    # must remain usable in the available right-pane width.
    bar = main_window._slider_speed.parentWidget()
    original_parent = bar.parentWidget()
    bar.setParent(None)
    try:
        bar.resize(470, 180)
        bar.show()
        app.processEvents()
        assert bar.width() <= 470
        for control in (main_window._slider_speed, main_window._combo_speed,
                        main_window._slider_frame, main_window._btn_play):
            assert control.isVisible()
            assert bar.rect().contains(control.geometry())
        # No button is narrower than its label needs, playing or paused.
        for playing in (False, True):
            main_window._update_play_button(playing)
            app.processEvents()
            for button in (main_window._btn_to_start, main_window._btn_back_jump,
                           main_window._btn_back_step, main_window._btn_play,
                           main_window._btn_fwd_step, main_window._btn_fwd_jump,
                           main_window._btn_to_end):
                assert button.width() >= button.minimumSizeHint().width()
    finally:
        bar.hide()
        bar.setParent(original_parent)
