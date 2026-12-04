"""Drag previews use the latest requested frame and release lands exactly there."""
import time

from PySide6.QtCore import QSignalBlocker
from PySide6.QtTest import QTest


class _Playback:
    def __init__(self):
        self.positions = []

    def total(self):
        return 100

    def is_playing(self):
        return False

    def set_index(self, value):
        self.positions.append(value)


def _prepare(w, monkeypatch):
    playback = _Playback()
    monkeypatch.setattr(w, "_playback", playback)
    monkeypatch.setattr(w, "_playback_offset", lambda: 200)
    monkeypatch.setattr(w, "_playback_step", lambda: 2)
    with QSignalBlocker(w._slider_frame):
        w._slider_frame.setRange(200, 398)
    return playback


def test_drag_coalesces_old_positions_and_release_is_exact(main_window, monkeypatch):
    w = main_window
    playback = _prepare(w, monkeypatch)
    w._slider_frame.setSliderDown(True)
    for value in (202, 220, 260):
        w._slider_frame.setValue(value)
    assert playback.positions == []
    w._slider_frame.setSliderDown(False)
    assert playback.positions == [30]
    assert not w._frame_seek_timer.isActive()
    assert w._pending_frame_seek is None


def test_drag_still_previews_while_mouse_is_down(main_window, monkeypatch):
    w = main_window
    playback = _prepare(w, monkeypatch)
    w._slider_frame.setSliderDown(True)
    w._slider_frame.setValue(240)
    deadline = time.monotonic() + 5.0
    while not playback.positions and time.monotonic() < deadline:
        QTest.qWait(5)
    assert playback.positions == [20]
    w._slider_frame.setValue(280)
    w._slider_frame.setSliderDown(False)
    assert playback.positions == [20, 40]


def test_keyboard_or_single_seek_does_not_wait_for_drag_timer(main_window, monkeypatch):
    w = main_window
    playback = _prepare(w, monkeypatch)
    w._slider_frame.setValue(242)
    assert playback.positions == [21]
    assert not w._frame_seek_timer.isActive()


def test_pending_drag_cannot_seek_a_replaced_source(main_window, monkeypatch):
    w = main_window
    first = _prepare(w, monkeypatch)
    w._slider_frame.setSliderDown(True)
    w._slider_frame.setValue(240)
    second = _Playback()
    monkeypatch.setattr(w, "_playback", second)
    w._slider_frame.setSliderDown(False)
    assert first.positions == second.positions == []


def test_closing_discards_queued_seek(main_window, monkeypatch):
    w = main_window
    playback = _prepare(w, monkeypatch)
    w._slider_frame.setSliderDown(True)
    w._slider_frame.setValue(240)
    monkeypatch.setattr(w, "_closing", True)
    w._flush_pending_frame_seek()
    w._slider_frame.setSliderDown(False)
    assert playback.positions == []


def test_pending_drag_keeps_filtered_values_on_the_displayed_raw_frame(
        main_window, monkeypatch):
    w = main_window
    playback = _prepare(w, monkeypatch)
    raw = [object(), object(), object()]
    filtered = [object(), object(), object()]
    w._results = raw
    w._results_first_rel_idx = 1
    w._current_result = raw[0]
    requested = []

    def filtered_at(relative):
        requested.append(relative)
        return filtered[relative-w._results_first_rel_idx]

    monkeypatch.setattr(w, "_get_tfiltered_for_index", filtered_at)
    w._slider_frame.setSliderDown(True)
    # The visible raw result is at relative frame 1. The thumb has advanced
    # to relative frame 3, but the queued decoder/render has not run yet.
    w._slider_frame.setValue(206)
    assert playback.positions == []
    assert w._select_result_for_mode_base(w._current_result, "heatmap_filtered") is filtered[0]
    assert requested == [1]
    w._slider_frame.setSliderDown(False)
    assert playback.positions == [3]
    w._current_result = raw[2]
    assert w._select_result_for_mode_base(w._current_result, "heatmap_filtered") is filtered[2]
    assert requested == [1, 3]
