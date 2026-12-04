"""Usable saved fields never wait for unrelated background preparation."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker

from src.gui.app_window import ZoomGraphicsView
from src.i18n import tr
from tests.test_interactive_result_preparation import (
    _result, _prepare, _block_correction, _until,
)


@pytest.mark.parametrize("mode,field", [
    ("heatmap_raw", "u"), ("heatmap_raw", "exx"),
    ("heatmap_raw", "correlation"), ("heatmap_raw", "e1"),
    ("heatmap_raw", "ezz_finite"), ("subset_after", "ezz_finite"),
])
def test_stored_fields_do_not_wait_for_all_component_preparation(
        main_window, monkeypatch, mode, field):
    w = main_window
    raw = _result(0.)
    # Modern saved results have the exact in-plane determinant already.
    raw.inplane_jacobian = np.full(raw.exx.shape, 1.01)
    w._results = [raw]
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: field)
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *args: False)
    def unrelated_preparation(*args, **kwargs):
        pytest.fail("A ready field must not wait for all twelve components")
    monkeypatch.setattr(w, "_prepare_display_components", unrelated_preparation)
    assert w._prepare_playback_result(raw)


@pytest.mark.parametrize("mode", ["heatmap_raw", "subset_after"])
def test_legacy_thickness_still_prepares_gradients_off_gui(main_window, monkeypatch, mode):
    w = main_window
    raw = _result(0.)
    w._results = [raw]
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "ezz_finite")
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *args: False)
    seen = []
    monkeypatch.setattr(w, "_prepare_display_components",
                        lambda *args, **kwargs: seen.append(kwargs["current"]) or False)
    assert not w._prepare_playback_result(raw)
    assert seen == [raw]


def test_corrected_wait_reports_background_count_and_raw_switch_keeps_it(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    entered, release, _ = _block_correction(monkeypatch)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        bar = w._viewport._preparation_progress
        # The notice and its bar appear once the wait outlasts the delay.
        _until(lambda: not bar.isHidden())
        assert bar.maximum() == len(raw)
        initial = bar.value()
        assert initial == w._corrected_worker.queue.completed_count
        assert w._display_progress_timer.isActive()
        # An unrequested background frame completes without a display signal.
        # The periodic notice must still expose its new progress.
        w._corrected_worker.queue.put(raw[2], raw[2])
        _until(lambda: bar.value() == initial + 1)
        assert w._current_result is raw[0]
        with QSignalBlocker(w._combo_display_mode):
            w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
        w._update_display()
        assert w._current_result is raw[5] and not release.is_set()
        # Correction is on and its series still runs: the raw view keeps the
        # notice and the series count; it ends with the series.
        assert not bar.isHidden() and w._display_progress_timer.isActive()
        assert bar.value() == initial + 1 and bar.maximum() == len(raw)
        release.set()
        _until(bar.isHidden)
        assert w._viewport.preparation_message() == ""
        assert not w._display_progress_timer.isActive()
    finally:
        release.set()
        _until(lambda: w._corrected_worker is None)


def test_progress_is_viewport_only_and_clears_with_image_notice(app):
    view = ZoomGraphicsView()
    try:
        view.resize(820, 620)
        view.set_preparation_message(tr("計算中"))
        view.set_preparation_progress(7, 20)
        assert view._preparation_progress.parent() is view.viewport()
        assert view._preparation_progress.value() == 7
        assert view._preparation_progress.maximum() == 20
        view.set_preparation_message("")
        assert view._preparation_progress.isHidden()
    finally:
        view.close()
        view.deleteLater()
