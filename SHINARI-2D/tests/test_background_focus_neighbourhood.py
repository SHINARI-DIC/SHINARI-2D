"""Speculative correction waits only for background images near the view.

The session disk preparation of background images fills the requested frame's
neighbourhood (FOCUS_NEIGHBOURHOOD_FRAMES before and after it) first and then
continues in source order. The raw-first prewarm waits until that neighbourhood
is stored, not until the whole series is; images themselves are unchanged.
"""
from __future__ import annotations

import pytest

from src.gui import background_frame_cache as bfc
from src.gui.background_frame_cache import BackgroundFrameCache
from tests.test_background_frame_cache import _ControlledSource, _wait
from tests.test_display_prewarm_order import _raw_view


def test_disk_preparation_fills_the_requested_neighbourhood_first(tmp_path, monkeypatch):
    monkeypatch.setattr(bfc, "FOCUS_NEIGHBOURHOOD_FRAMES", 5)
    source = _ControlledSource(blocked=0)
    source.total = 40
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=0, backward=0)
    try:
        provider.set_prefetch_enabled(False)
        provider.enable_full_cache(tmp_path)
        assert not provider.focus_neighbourhood_prepared()  # preparing, nothing requested
        provider.request(30)
        _wait(lambda: events and provider.statistics["active_index"] is None)
        assert not provider.focus_neighbourhood_prepared()
        provider.set_prefetch_enabled(True)
        assert source.entered.wait(4)  # the source-order scan reached frame 0
        assert source.calls == [30, 31, 29, 32, 28, 33, 27, 34, 26, 35, 25, 0]
        stats = provider.statistics
        assert stats["disk_state"] == "preparing" and stats["disk_prepared"] == 11
        assert provider.focus_neighbourhood_prepared()
        source.release.set()
        _wait(lambda: provider.statistics["disk_state"] == "ready")
        assert sorted(source.calls) == list(range(40))
        assert all(event.frame[0, 0] == event.index for event in events)
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)
    assert provider.focus_neighbourhood_prepared()  # closed: nothing pending


def test_neighbourhood_is_clipped_at_the_ends_and_disabled_preparation_is_not_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(bfc, "FOCUS_NEIGHBOURHOOD_FRAMES", 4)
    source = _ControlledSource(blocked=0)
    source.total = 12
    provider = BackgroundFrameCache(source, lambda event: None, forward=0, backward=0)
    try:
        assert provider.focus_neighbourhood_prepared()  # disk preparation disabled
        provider.set_prefetch_enabled(False)
        provider.enable_full_cache(tmp_path)
        provider.request(11)
        _wait(lambda: source.calls == [11] and provider.statistics["active_index"] is None)
        provider.set_prefetch_enabled(True)
        assert source.entered.wait(4)
        assert source.calls == [11, 10, 9, 8, 7, 0]
        assert provider.focus_neighbourhood_prepared()
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)


class _Provider:
    def __init__(self):
        self.statistics = {"disk_state": "preparing", "disk_prepared": 10, "disk_total": 3001}
        self.near_ready = False

    def enable_full_cache(self, root):
        pass

    def set_prefetch_enabled(self, enabled):
        pass

    def focus_neighbourhood_prepared(self):
        return self.near_ready


def test_prewarm_starts_when_the_neighbourhood_is_ready_while_the_series_prepares(main_window, monkeypatch):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    for result in raw:
        result._prepared_display_components = {}
    provider = _Provider()
    monkeypatch.setattr(w, "_background_provider", lambda: provider)
    monkeypatch.setattr(w, "_prepare_display_components", lambda *a, **k: True)
    starts = []
    monkeypatch.setattr(w, "_start_corrected_results_worker", lambda *a, **k: starts.append(a))
    w._prewarm_corrected_results_cache()
    assert not starts and w._display_prewarm_deferred and w._display_prewarm_waits_background
    assert w._background_progress_timer.isActive()
    w._update_background_preparation()
    assert not starts  # neighbourhood still preparing
    provider.near_ready = True
    w._update_background_preparation()
    assert len(starts) == 1 and not w._display_prewarm_deferred
    assert not w._display_prewarm_waits_background
    # The rest of the series keeps its progress display and is not started twice.
    assert w._background_progress_timer.isActive() and not w._lbl_background_progress.isHidden()
    w._update_background_preparation()
    assert len(starts) == 1
    provider.statistics["disk_state"] = "ready"
    w._update_background_preparation()
    assert not w._background_progress_timer.isActive()


@pytest.mark.parametrize("deferred_for", ["raw", "none"])
def test_progress_tick_does_not_start_prewarm_deferred_for_raw_values(main_window, monkeypatch, deferred_for):
    w = main_window
    provider = _Provider()
    provider.near_ready = True
    monkeypatch.setattr(w, "_background_provider", lambda: provider)
    resumed = []
    monkeypatch.setattr(w, "_prewarm_corrected_results_cache", lambda: resumed.append(True))
    w._display_prewarm_deferred = deferred_for == "raw"
    w._display_prewarm_waits_background = False
    w._update_background_preparation()
    assert not resumed
