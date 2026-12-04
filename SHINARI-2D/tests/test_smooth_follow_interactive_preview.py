"""Only moving screen previews trade raster detail for faster updates.

Stored values, direct image/video composition and the settled view retain the
original raster. Endpoints, translation and invalid regions remain defined by
the same tracked grid while the preview is reduced.
"""
from __future__ import annotations

import dataclasses
import numpy as np
from PySide6.QtCore import QSignalBlocker

from src.core.dic_engine import DICParameters, DICResult
from src.gui import app_window, overlay_render
from src.gui.widgets import PlaybackController


def _configure(window, monkeypatch):
    x, y = np.meshgrid(np.arange(50., 1051., 25.), np.arange(50., 551., 25.))
    u, v = .04 * y + 5, .01 * x + 3
    result = DICResult(displacements=np.stack([u, v], -1),
                       correlation=np.ones_like(x), exx=.01 * np.sin(x / 130),
                       eyy=np.zeros_like(x), exy=np.zeros_like(x),
                       grid_x=x + u, grid_y=y + v)
    window._results = [result]
    window._current_result = result
    window._current_frame = np.zeros((650, 1150, 3), np.uint8)
    window._analysis_params = DICParameters(step_size=25)
    for combo, key in ((window._combo_display_mode, "heatmap_raw"),
                       (window._combo_draw_style, "smooth_follow"),
                       (window._combo_overlay, "exx")):
        with QSignalBlocker(combo):
            combo.setCurrentIndex(combo.findData(key))
    monkeypatch.setattr(window, "_select_result_for_mode", lambda result, _mode: result)
    monkeypatch.setattr(window, "_prepare_playback_result", lambda *_a, **_k: True)
    monkeypatch.setattr(window, "_refresh_subset_picking", lambda: None)
    return result


def _watch_inverse(monkeypatch):
    calls = []
    original = overlay_render.inverse_tracked_grid

    def observed(gx, gy, px, py, valid, orientation):
        calls.append(px.shape)
        return original(gx, gy, px, py, valid, orientation)

    monkeypatch.setattr(overlay_render, "inverse_tracked_grid", observed)
    return calls


def test_only_live_drag_uses_reduced_warp_and_release_restores_without_new_index(
        main_window, monkeypatch):
    w = main_window
    result = _configure(w, monkeypatch)
    before = {field.name: getattr(result, field.name).tobytes()
              for field in dataclasses.fields(result)
              if isinstance(getattr(result, field.name), np.ndarray)}
    calls = _watch_inverse(monkeypatch)
    original = w._compose_display_image(update_side_panels=False)
    full_shape = calls[-1]
    assert np.prod(full_shape) > app_window._SMOOTH_FOLLOW_SCREEN_MAX_PIXELS

    w._slider_frame.setSliderDown(True)
    w._update_display()
    preview_shape = calls[-1]
    assert np.prod(preview_shape) <= 121000
    assert preview_shape != full_shape
    assert w._smooth_follow_preview_presented
    # This is also the composition path used by PNG/video; even nesting it
    # inside a retained live marker scope must keep the full raster.
    monkeypatch.setattr(w, "_live_subset_markers", app_window._SubsetMarkerLayerData())
    exported = w._compose_display_image(update_side_panels=False)
    np.testing.assert_array_equal(exported, original)
    assert calls[-1] == full_shape
    count = len(calls)
    w._slider_frame.setSliderDown(False)
    assert len(calls) == count + 1  # Same frame, a full-quality redraw.
    assert calls[-1] == full_shape
    assert not w._smooth_follow_preview_presented
    for name, data in before.items():
        assert getattr(result, name).tobytes() == data


def test_playback_pause_restores_full_quality_without_changing_frame(
        main_window, monkeypatch):
    w = main_window
    _configure(w, monkeypatch)
    class Loader:
        def total_frames(self):
            return 3
    playback = PlaybackController(Loader())
    monkeypatch.setattr(w, "_playback", playback)
    playback.state_changed.connect(w._update_play_button)
    calls = _watch_inverse(monkeypatch)
    playback.play()
    w._update_display()
    assert w._smooth_follow_preview_presented
    assert np.prod(calls[-1]) <= 121000
    count = len(calls)
    playback.pause()
    assert len(calls) == count + 1
    assert np.prod(calls[-1]) > 121000
    assert not w._smooth_follow_preview_presented
    assert playback.index() == 0


def test_released_pending_final_target_publishes_full_quality_when_ready(
        main_window, monkeypatch):
    w = main_window
    first = _configure(w, monkeypatch)
    second = dataclasses.replace(first, exx=-first.exx)
    w._results = [first, second]
    w._results_first_rel_idx = 0
    w._slider_frame.setRange(0, 1)
    calls = _watch_inverse(monkeypatch)
    w._slider_frame.setSliderDown(True)
    w._update_display()
    assert w._smooth_follow_preview_presented
    ready = [False]
    monkeypatch.setattr(w, "_prepare_playback_result", lambda *_a, **_k: ready[0])
    w._on_playback_frame(1, w._current_frame)
    assert w._pending_playback_display[2] == 1
    count = len(calls)
    w._slider_frame.setSliderDown(False)
    assert len(calls) == count
    ready[0] = True
    w._resume_pending_playback_display()
    assert w._pending_playback_display is None
    assert w._presented_frame_index == 1
    assert w._current_result is second
    assert np.prod(calls[-1]) > 121000
    assert not w._smooth_follow_preview_presented


def test_reduced_warp_keeps_exact_translation_and_missing_subset_centre(
        main_window, monkeypatch):
    w = main_window
    result = _configure(w, monkeypatch)
    result.exx[10, 20] = np.nan
    # Use a uniform positive LUT so a transparent region is unambiguous.
    monkeypatch.setattr(w, "_heatmap_lut", lambda: np.full((256, 3), 255, np.uint8))
    w._slider_opacity.setValue(100)
    base = np.zeros_like(w._current_frame)
    w._blend_overlay(base, result.exx, result, screen_raster=True)
    x = int(round(result.grid_x[10, 20]))
    y = int(round(result.grid_y[10, 20]))
    assert not base[y, x].any()
    assert base[y, x + 25].all()
    moved = dataclasses.replace(result,
        grid_x=result.grid_x + 13, grid_y=result.grid_y + 7,
        displacements=result.displacements + np.array([13., 7.]))
    shifted = np.zeros_like(base)
    w._blend_overlay(shifted, moved.exx, moved, screen_raster=True)
    expected = np.zeros_like(base)
    expected[7:, 13:] = base[:-7, :-13]
    np.testing.assert_array_equal(shifted, expected)


def test_small_warp_is_identical_with_preview_enabled(main_window, monkeypatch):
    from tests.test_heatmap_geometry_contract import _configure_overlay, _make_result
    w = main_window
    result = _make_result(13., 7.)
    w._results = [result]
    w._current_result = result
    _configure_overlay(w, monkeypatch)
    with QSignalBlocker(w._combo_draw_style):
        w._combo_draw_style.setCurrentIndex(w._combo_draw_style.findData("smooth_follow"))
    full = np.zeros((120, 140, 3), np.uint8)
    preview = full.copy()
    w._blend_overlay(full, result.exx, result)
    w._blend_overlay(preview, result.exx, result, screen_raster=True)
    np.testing.assert_array_equal(preview, full)
