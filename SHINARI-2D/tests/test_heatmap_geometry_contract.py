"""Small pixel-level checks for fixed and deformation-follow heatmaps."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from src.core.dic_engine import DICResult
from src.gui.app_window import (
    _bounded_smooth_follow_size,
    _resample_grid_nodes,
)


def _make_result(
        dx: float = 0.0, dy: float = 0.0,
        axis: np.ndarray | None = None) -> DICResult:
    if axis is None:
        axis = np.array([30.0, 50.0, 70.0], dtype=np.float32)
    else:
        axis = np.asarray(axis, dtype=np.float32)
    ref_x, ref_y = np.meshgrid(axis, axis)
    u = np.full(ref_x.shape, dx, dtype=np.float32)
    v = np.full(ref_y.shape, dy, dtype=np.float32)
    values = np.tile(
        np.linspace(0.0, 1.0, axis.size, dtype=np.float32),
        (axis.size, 1),
    )
    return DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.ones_like(ref_x),
        exx=values,
        eyy=np.zeros_like(values),
        exy=np.zeros_like(values),
        grid_x=ref_x + u,
        grid_y=ref_y + v,
        backend="geometry-contract",
    )


def _configure_overlay(window, monkeypatch, roi=None) -> None:
    ramp = np.arange(256, dtype=np.uint8)
    lut = np.stack(
        [ramp, 255 - ramp, np.full(256, 127, dtype=np.uint8)], axis=1,
    )
    window._slider_opacity.setValue(100)
    monkeypatch.setattr(window, "_resolve_overlay_range", lambda *_: (0.0, 1.0))
    monkeypatch.setattr(window, "_selected_overlay_key", lambda: "exx")
    monkeypatch.setattr(window, "_heatmap_colormap", lambda: lut[:, None, :])
    monkeypatch.setattr(window, "_heatmap_lut", lambda: lut)
    monkeypatch.setattr(window, "_current_roi", lambda: roi)
    window._analysis_preset_snapshot = None


def _render(window, result: DICResult, style: str) -> np.ndarray:
    combo = window._combo_draw_style
    combo.setCurrentIndex(combo.findData(style))
    window._current_result = result
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    window._blend_overlay(image, result.exx, result)
    return image


def test_smooth_follow_dimensions_are_bounded_for_large_images():
    assert _bounded_smooth_follow_size(800, 600) == (800, 600)
    width, height = _bounded_smooth_follow_size(3840, 2160)
    assert width * height <= 1_210_000
    assert abs(width / height - 16 / 9) < 0.01


def test_dense_grid_resampling_places_nodes_at_both_endpoints():
    nodes = np.array([
        [0.0, 40.0, 170.0, 255.0],
        [10.0, 50.0, 180.0, 245.0],
        [20.0, 60.0, 190.0, 235.0],
    ], dtype=np.float32)

    dense = _resample_grid_nodes(nodes, 31, 21, cv2.INTER_CUBIC)

    for source_row, dense_row in enumerate((0, 10, 20)):
        for source_col, dense_col in enumerate((0, 10, 20, 30)):
            np.testing.assert_allclose(
                dense[dense_row, dense_col], nodes[source_row, source_col],
                rtol=0.0, atol=1e-4,
            )


def test_fixed_heatmap_is_pixel_stable_under_horizontal_translation(main_window, monkeypatch):
    """Check identical fixed-overlay pixels for the supplied horizontal translations."""
    results = [_make_result(d) for d in (0.0, 3.9, 4.1, 12.0)]
    main_window._results = results
    _configure_overlay(main_window, monkeypatch, roi=(20, 20, 61, 61))

    rendered = [_render(main_window, result, "smooth_fixed") for result in results]
    for image in rendered[1:]:
        np.testing.assert_array_equal(image, rendered[0])


def test_fixed_smooth_heatmap_aligns_values_with_subset_centres(
        main_window, monkeypatch):
    axis = np.array([20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    result = _make_result(axis=axis)
    main_window._results = [result]
    _configure_overlay(main_window, monkeypatch, roi=(15, 15, 41, 41))

    image = _render(main_window, result, "smooth_fixed")
    lut = main_window._heatmap_lut()
    expected_indices = np.rint(
        np.linspace(0.0, 255.0, axis.size)).astype(np.uint8)
    for y in axis.astype(int):
        for col, x in enumerate(axis.astype(int)):
            np.testing.assert_array_equal(image[y, x], lut[expected_indices[col]])


def test_fixed_heatmap_uses_analysis_time_roi_after_live_edit(
        main_window, monkeypatch):
    result = _make_result()
    main_window._results = [result]
    _configure_overlay(main_window, monkeypatch, roi=(90, 90, 10, 10))
    main_window._analysis_preset_snapshot = {
        "roi_enabled": True,
        "roi": [20, 20, 61, 61],
    }

    image = _render(main_window, result, "cell_fixed")

    assert np.any(image[30:71, 30:71] != 0)
    assert not np.any(image[90:100, 90:100] != 0)


def test_smooth_follow_translates_exactly_and_keeps_a_gradient(main_window, monkeypatch):
    """Check translation by 13 px horizontally and 7 px vertically,
    with more than 20 distinct values in the first color channel.
    """
    base = _make_result()
    moved = _make_result(13.0, 7.0)
    main_window._results = [base, moved]
    _configure_overlay(main_window, monkeypatch)

    base_image = _render(main_window, base, "smooth_follow")
    moved_image = _render(main_window, moved, "smooth_follow")
    expected = np.zeros_like(base_image)
    expected[7:, 13:] = base_image[:-7, :-13]

    np.testing.assert_array_equal(moved_image, expected)
    painted = np.any(base_image > 0, axis=2)
    assert painted.any()
    assert np.unique(base_image[..., 0][painted]).size > 20


def test_smooth_follow_aligns_values_with_subset_centres(
        main_window, monkeypatch):
    axis = np.array([20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    result = _make_result(axis=axis)
    main_window._results = [result]
    _configure_overlay(main_window, monkeypatch)

    image = _render(main_window, result, "smooth_follow")
    lut = main_window._heatmap_lut()
    expected_indices = np.rint(
        np.linspace(0.0, 255.0, axis.size)).astype(np.uint8)
    for y in axis.astype(int):
        for col, x in enumerate(axis.astype(int)):
            np.testing.assert_array_equal(
                image[y, x], lut[expected_indices[col]])


def test_smooth_follow_uses_displayed_grid_and_tracks_local_shear(main_window, monkeypatch):
    """Check sheared overlay bounds using the supplied result when the current result differs."""
    anchor = _make_result()
    raw = _make_result(45.0, 0.0)
    shown = _make_result()
    shear = 0.2 * (shown.grid_y - 30.0)
    shown.displacements[..., 0] = shear
    shown.grid_x += shear
    main_window._results = [anchor]
    main_window._current_result = raw
    _configure_overlay(main_window, monkeypatch)

    combo = main_window._combo_draw_style
    combo.setCurrentIndex(combo.findData("smooth_follow"))
    image = np.zeros((120, 140, 3), dtype=np.uint8)
    main_window._blend_overlay(image, shown.exx, shown)
    mask = np.any(image > 0, axis=2)

    top_x = np.where(mask[30])[0]
    bottom_x = np.where(mask[70])[0]
    assert top_x.size and bottom_x.size
    assert bottom_x.min() - top_x.min() >= 7
    assert bottom_x.max() - top_x.max() >= 7
    assert top_x.max() < 80  # stale raw grid would start near x=75


def test_cell_follow_preserves_each_subset_value_without_averaging(main_window, monkeypatch):
    """Check checkerboard colors at subset centres and an unpainted NaN centre."""
    result = _make_result(11.0, 6.0)
    checker = np.array([
        [0.0, 1.0, 0.0],
        [1.0, np.nan, 1.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    result.exx[...] = checker
    result.grid_x += 0.2 * (result.grid_y - np.nanmin(result.grid_y))
    main_window._results = [result]
    _configure_overlay(main_window, monkeypatch)

    image = _render(main_window, result, "cell_follow")
    ramp = np.arange(256, dtype=np.uint8)
    lut = np.stack(
        [ramp, 255 - ramp, np.full(256, 127, dtype=np.uint8)], axis=1,
    )
    for r in range(checker.shape[0]):
        for c in range(checker.shape[1]):
            x = int(np.rint(result.grid_x[r, c]))
            y = int(np.rint(result.grid_y[r, c]))
            if np.isfinite(checker[r, c]):
                expected = lut[255 if checker[r, c] > 0.5 else 0]
                np.testing.assert_array_equal(image[y, x], expected)
            else:
                np.testing.assert_array_equal(image[y, x], np.zeros(3, dtype=np.uint8))

    painted = np.any(image != 0, axis=2)
    colors = {tuple(color) for color in np.unique(image[painted], axis=0)}
    assert colors == {tuple(lut[0]), tuple(lut[255])}


def test_smooth_follow_preset_roundtrip_and_legacy_compatibility(main_window):
    combo = main_window._combo_draw_style
    combo.setCurrentIndex(combo.findData("smooth_follow"))
    preset = main_window._preset_dict()
    assert preset["draw_style"] == "smooth_follow"
    assert preset["overlay_interpolation"] == "cubic"
    assert preset["overlay_follow_deformation"] == "follow"

    combo.setCurrentIndex(combo.findData("smooth_fixed"))
    main_window._apply_preset(preset)
    assert main_window._draw_style() == "smooth_follow"

    # A preset without draw_style maps the follow setting to cell_follow.
    main_window._apply_preset({
        "overlay_interpolation": "cubic",
        "overlay_follow_deformation": "follow",
    })
    assert main_window._draw_style() == "cell_follow"
