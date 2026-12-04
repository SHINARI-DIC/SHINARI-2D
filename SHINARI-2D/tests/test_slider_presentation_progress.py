"""A continuous drag presents completed frames instead of starving the view.

The decoder/correction gates make input deliberately faster than preparation.
Assertions cover the actual slider handlers and frame publication, not a
wall-clock performance threshold or a loop that waits after every input.
"""
from __future__ import annotations

import numpy as np
import threading
from types import SimpleNamespace

from PySide6.QtCore import QSignalBlocker
from PySide6.QtTest import QTest

from src.gui import widgets
from src.gui.background_frame_cache import BackgroundFrameCache
from src.gui.widgets import PlaybackController
from tests.test_background_frame_cache import _ControlledSource
from tests.test_interactive_result_preparation import (
    _block_correction, _prepare, _ready_components, _result, _until,
)


class _Loader:
    source_path = None

    def __init__(self, count=6):
        self.count = count

    def total_frames(self):
        return self.count

    def get_frame(self, index):
        return np.full((120, 140, 3), index, np.uint8)


def _playback(window, monkeypatch, count=6):
    playback = PlaybackController(_Loader(count))
    playback.frame_changed.connect(window._on_playback_frame)
    monkeypatch.setattr(window, "_playback", playback)
    return playback


def _observe_publications(window, monkeypatch):
    snapshots = []
    original = window._present_playback_frame

    def publish(index, frame, result, **kwargs):
        original(index, frame, result, **kwargs)
        snapshots.append((index, int(window._current_frame.flat[0]),
                          window._current_result, window._slider_frame.value(),
                          window._lbl_playback_pos.text()))

    monkeypatch.setattr(window, "_present_playback_frame", publish)
    return snapshots


def _drag_to(window, index):
    window._slider_frame.setValue(index)
    # Explicitly fire the coalescer so no operating-system timer timing is
    # involved in deciding whether an unfinished request is superseded.
    window._flush_pending_frame_seek()


def test_fast_drag_presents_active_decode_without_moving_thumb_back(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
    playback = _playback(w, monkeypatch)
    source = _ControlledSource(blocked=1)
    provider = BackgroundFrameCache(source, playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    snapshots = _observe_publications(w, monkeypatch)
    try:
        w._slider_frame.setSliderDown(True)
        _drag_to(w, 1)
        assert source.entered.wait(2)
        for index in (2, 3, 4):
            _drag_to(w, index)
        assert playback.index() == 1
        assert provider.current_request_id == 1
        assert w._pending_frame_seek == (playback, 4)
        assert snapshots == []

        source.release.set()
        _until(lambda: w._presented_frame_index == 4)
        assert [entry[0] for entry in snapshots] == [1, 4]
        assert snapshots[0][1:4] == (1, raw[1], 4)
        assert "1 / 5" in snapshots[0][4]
        assert snapshots[1][1:4] == (4, raw[4], 4)
        assert source.calls == [1, 4]
    finally:
        source.release.set()
        w._slider_frame.setSliderDown(False)
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)


def test_fast_corrected_drag_presents_progress_and_finishes_at_released_target(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    playback = _playback(w, monkeypatch)
    entered, release, _ = _block_correction(monkeypatch)
    snapshots = _observe_publications(w, monkeypatch)
    try:
        w._slider_frame.setSliderDown(True)
        _drag_to(w, 1)
        _until(entered.is_set)
        for index in (2, 3, 4):
            _drag_to(w, index)
        assert playback.index() == 1
        assert w._pending_playback_display[2] == 1
        assert w._pending_frame_seek == (playback, 4)
        release.set()
        _until(lambda: w._presented_frame_index == 4)
        assert [entry[0] for entry in snapshots] == [1, 4]
        assert snapshots[0][1:4] == (1, raw[1], 4)

        w._slider_frame.setValue(5)
        w._slider_frame.setSliderDown(False)
        _until(lambda: w._presented_frame_index == 5)
        assert snapshots[-1][1:4] == (5, raw[5], 5)
        assert w._pending_frame_seek is None
        assert w._pending_playback_display is None
    finally:
        release.set()
        w._slider_frame.setSliderDown(False)


def test_release_supersedes_active_correction_and_drops_its_old_frame(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    playback = _playback(w, monkeypatch)
    entered, release, _ = _block_correction(monkeypatch)
    snapshots = _observe_publications(w, monkeypatch)
    try:
        w._slider_frame.setSliderDown(True)
        _drag_to(w, 1)
        _until(entered.is_set)
        _drag_to(w, 5)
        w._slider_frame.setSliderDown(False)
        assert playback.index() == 5
        assert w._pending_frame_seek is None
        assert w._pending_playback_display[2] == 5
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        assert [entry[0] for entry in snapshots] == [5]
        assert snapshots[0][1:4] == (5, raw[5], 5)
    finally:
        release.set()
        w._slider_frame.setSliderDown(False)


def test_replaced_playback_discards_queued_drag_target(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    old = _playback(w, monkeypatch)
    old._background_pending = True
    w._slider_frame.setSliderDown(True)
    _drag_to(w, 4)
    assert w._pending_frame_seek == (old, 4)
    new = _playback(w, monkeypatch)
    w._flush_pending_frame_seek()
    assert new.index() == 0
    assert w._pending_frame_seek is None
    assert not w._frame_seek_timer.isActive()
    w._slider_frame.setSliderDown(False)


def test_continuous_two_ms_inputs_keep_publishing_across_slow_decodes(
        main_window, monkeypatch):
    """Thirty-one inputs keep moving, while each decode waits over one tick."""
    w = main_window
    _prepare(w, monkeypatch)
    raw = [_ready_components(_result(index * .1)) for index in range(40)]
    w._results = raw
    w._current_result = raw[0]
    with QSignalBlocker(w._combo_display_mode), QSignalBlocker(w._slider_frame):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
        w._slider_frame.setRange(0, 39)
    playback = _playback(w, monkeypatch, count=40)

    class Source:
        total = 40

        def __init__(self):
            self.gates = {}

        def open(self):
            return self

        def get_frame(self, index):
            release = self.gates[index] = threading.Event()
            assert release.wait(5), "test must release every active decoder"
            return np.full((120, 140, 3), index, np.uint8)

        def close(self):
            pass

    source = Source()
    provider = BackgroundFrameCache(source, playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    snapshots = _observe_publications(w, monkeypatch)
    try:
        w._slider_frame.setSliderDown(True)
        _drag_to(w, 1)
        for active in (1, 11, 21):
            _until(lambda: active in source.gates)
            # Input arrives faster than the 16 ms coalescer. Every active
            # decode remains blocked through ten more positions (>20 ms).
            for target in range(active + 1, active + 11):
                w._slider_frame.setValue(target)
                QTest.qWait(2)
            assert playback.index() == active
            assert w._pending_frame_seek == (playback, active + 10)
            source.gates[active].set()
            _until(lambda: any(entry[0] == active for entry in snapshots))
        _until(lambda: 31 in source.gates)
        w._slider_frame.setSliderDown(False)
        source.gates[31].set()
        _until(lambda: w._presented_frame_index == 31)
        assert [entry[0] for entry in snapshots] == [1, 11, 21, 31]
        assert [entry[3] for entry in snapshots] == [11, 21, 31, 31]
        assert all(entry[1] == entry[0] and entry[2] is raw[entry[0]]
                   for entry in snapshots)
        assert w._pending_frame_seek is None
        assert w._pending_playback_display is None
    finally:
        for release in source.gates.values():
            release.set()
        w._slider_frame.setSliderDown(False)
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)


def test_timer_playback_waits_for_corrected_publication_before_advancing(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    now = [100.0]
    monkeypatch.setattr(widgets, "time", SimpleNamespace(monotonic=lambda: now[0]))
    # Use the product hookup so the test also detects a controller callback
    # that exists but was never connected by the application.
    monkeypatch.setattr(w, "_playback", None)
    monkeypatch.setattr(w, "_loader", _Loader())
    monkeypatch.setattr(w, "_current_source_path", lambda **kwargs: None)
    w._setup_playback(6)
    playback = w._playback
    entered, release, _ = _block_correction(monkeypatch)
    snapshots = _observe_publications(w, monkeypatch)
    try:
        playback.set_index(1)
        _until(entered.is_set)
        assert not playback._background_pending
        playback.play()
        # The next image is due, but the corrected current image is not ready.
        now[0] += 1.5 / (playback._fps_target * playback._speed * playback._skip)
        for _ in range(40):
            playback._tick()
        assert playback.index() == 1
        assert w._pending_playback_display[2] == 1
        assert snapshots == []
        release.set()
        # The real timer also ticks, so image 2 can replace image 1 between two
        # polls. The publication record keeps both.
        _until(lambda: len(snapshots) >= 1)
        playback._tick()
        _until(lambda: len(snapshots) >= 2)
        assert [entry[0] for entry in snapshots] == [1, 2]
        assert all(entry[1] == entry[0] and entry[2] is raw[entry[0]]
                   for entry in snapshots)
    finally:
        release.set()
        playback.pause()


def test_timer_presentation_wait_preserves_manual_and_export_seeks(app, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(widgets, "time", SimpleNamespace(monotonic=lambda: now[0]))
    playback = PlaybackController(_Loader())
    playback.set_presentation_pending_callback(lambda: True)
    frames = []
    playback.frame_changed.connect(lambda index, _frame: frames.append(index))
    playback.play()
    now[0] += 2.0
    playback._tick()
    assert frames == [] and playback.index() == 0
    playback.set_index(3)
    assert frames == [3]
    playback.set_index(5, synchronous=True)
    assert frames == [3, 5]
    playback.set_presentation_pending_callback(None)
    now[0] += 2.0
    playback._tick()
    playback.pause()
    assert frames == [3, 5, 0]
