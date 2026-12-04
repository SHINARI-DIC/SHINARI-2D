"""Stable-result preparation, real progress, and foreground-work priorities."""
from types import SimpleNamespace

import pytest

from src.i18n import tr
from tests.test_display_prewarm_order import _raw_view


class Provider:
    def __init__(self):
        self.statistics = {"disk_state": "disabled", "disk_prepared": 0,
                           "disk_total": 3001}
        self.roots = []
        self.enabled = []

    def enable_full_cache(self, root):
        self.roots.append(root)
        if self.statistics["disk_state"] == "disabled":
            self.statistics["disk_state"] = "starting"

    def set_prefetch_enabled(self, enabled):
        self.enabled.append(enabled)


def _provider(window, monkeypatch):
    provider = Provider()
    # Patch the accessor, not the playback object: fixture close still owns it.
    monkeypatch.setattr(window, "_background_provider", lambda: provider)
    return provider


@pytest.mark.parametrize("busy", ["analysis", "batch", "thread"])
def test_no_full_scan_without_stable_results(main_window, monkeypatch, busy):
    w = main_window
    provider = _provider(w, monkeypatch)
    w._prepare_background_series()
    assert not provider.roots
    _raw_view(w, monkeypatch)
    if busy == "analysis":
        monkeypatch.setattr(w, "_analysis_in_progress", True)
    elif busy == "batch":
        monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    else:
        monkeypatch.setattr(w, "_thread", SimpleNamespace(isRunning=lambda: True))
    w._prepare_background_series()
    assert not provider.roots and provider.enabled == [False]
    # Restore before the main-window fixture closes.
    monkeypatch.setattr(w, "_analysis_in_progress", False)
    if busy == "thread":
        monkeypatch.setattr(w, "_thread", None)
    if busy == "batch":
        monkeypatch.setattr(w._batch_panel, "is_running", lambda: False)


@pytest.mark.parametrize("end_state", ["ready", "failed"])
def test_percentage_and_completion_resume_deferred_work(
        main_window, monkeypatch, tmp_path, end_state):
    w = main_window
    provider = _provider(w, monkeypatch)
    _raw_view(w, monkeypatch)
    monkeypatch.setattr("src.gui.display_cache_ui.CACHE_OUTPUT_ROOT", tmp_path)
    w._prepare_background_series()
    assert provider.roots == [tmp_path / "bg"]
    assert w._background_progress_timer.isActive()
    assert not w._lbl_background_progress.isHidden()
    assert w._lbl_background_progress.text() == tr("背景準備: {percent}%").format(percent=0)
    provider.statistics.update(disk_state="preparing", disk_prepared=1501)
    w._update_background_preparation()
    assert w._lbl_background_progress.text() == tr("背景準備: {percent}%").format(percent=50)
    resumed = []
    monkeypatch.setattr(w, "_prewarm_corrected_results_cache", lambda: resumed.append(True))
    w._display_prewarm_deferred = True
    provider.statistics["disk_state"] = end_state
    w._update_background_preparation()
    assert resumed == [True]
    assert w._lbl_background_progress.isHidden()
    assert not w._background_progress_timer.isActive()


def test_background_barrier_only_defers_unselected_correction(main_window, monkeypatch):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    for result in raw:
        result._prepared_display_components = {}
    provider = _provider(w, monkeypatch)
    provider.statistics["disk_state"] = "preparing"
    starts = []
    monkeypatch.setattr(w, "_prepare_display_components", lambda *a, **k: True)
    monkeypatch.setattr(w, "_start_corrected_results_worker",
                        lambda *a, **k: starts.append(a))
    w._prewarm_corrected_results_cache()
    assert not starts and w._display_prewarm_deferred
    # Explicit graph request still reaches correction while backgrounds prepare.
    assert w._get_corrected_results_for_dialog(raw) is None
    assert len(starts) == 1
    # Selecting corrected display removes the speculative-only barrier.
    monkeypatch.setattr(w, "_selected_display_mode", lambda: "heatmap_corrected")
    w._prewarm_corrected_results_cache()
    assert len(starts) == 2 and not w._display_prewarm_deferred


def test_batch_pauses_both_neighbor_and_full_background_preparation(main_window, monkeypatch):
    w = main_window
    provider = _provider(w, monkeypatch)
    monkeypatch.setattr(w, "_prewarm_corrected_results_cache", lambda: None)
    monkeypatch.setattr(w, "_resume_pending_playback_display", lambda: None)
    w._on_batch_execution_active_changed(True)
    w._on_batch_execution_active_changed(False)
    assert provider.enabled == [False, True]


def test_provider_replacement_hides_old_progress(main_window, monkeypatch):
    w = main_window
    _raw_view(w, monkeypatch)
    _provider(w, monkeypatch)
    w._prepare_background_series()
    assert not w._lbl_background_progress.isHidden()
    monkeypatch.setattr(w, "_background_provider", lambda: None)
    w._display_prewarm_deferred = False
    w._update_background_preparation()
    assert w._lbl_background_progress.isHidden()
    assert not w._background_progress_timer.isActive()
