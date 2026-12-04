"""Known-geometry and legacy-pixel checks for deformation-follow heatmaps."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.gui.overlay_render import inverse_tracked_grid, paint_cell_quads


@pytest.mark.parametrize("matrix", [
    [[2.6, .0], [.0, .8]],
    [[.25, .0], [.0, 1.4]],
    [[.4, -1.2], [1.2, .4]],
    [[1.0, 1.4], [.2, 1.0]],
])
def test_inverse_has_no_holes_for_large_affine_deformation(matrix):
    """Integer image pixels inside a known affine mesh must all be mapped."""
    rr, cc = np.indices((5, 6), dtype=np.float64)
    matrix = 9.0 * np.asarray(matrix)
    gx = 70 + matrix[0, 0] * cc + matrix[0, 1] * rr
    gy = 20 + matrix[1, 0] * cc + matrix[1, 1] * rr
    yy, xx = np.indices((160, 220), dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    expected_s = inverse[0, 0] * (xx - 70) + inverse[0, 1] * (yy - 20)
    expected_t = inverse[1, 0] * (xx - 70) + inverse[1, 1] * (yy - 20)
    expected_inside = ((expected_s >= -1e-7) & (expected_s <= 5 + 1e-7)
                       & (expected_t >= -1e-7) & (expected_t <= 4 + 1e-7))

    s, t, inside = inverse_tracked_grid(gx, gy, xx, yy, np.ones_like(gx, bool))

    np.testing.assert_array_equal(inside, expected_inside)
    np.testing.assert_allclose(s[inside], expected_s[inside], atol=3e-7, rtol=0)
    np.testing.assert_allclose(t[inside], expected_t[inside], atol=3e-7, rtol=0)


def test_inverse_bilinear_shear_has_complete_interior_and_correct_values():
    rr, cc = np.indices((4, 6), dtype=np.float64)
    gx = 15 + 12 * cc + 3.5 * cc * rr
    gy = 20 + 11 * rr + .5 * cc * rr
    yy, xx = np.indices((95, 155), dtype=np.float64)
    s, t, inside = inverse_tracked_grid(gx, gy, xx, yy, np.ones_like(gx, bool))
    # The boundary is straight on each side for this globally bilinear mesh.
    polygon = np.array([[gx[0, 0], gy[0, 0]], [gx[0, -1], gy[0, -1]],
                        [gx[-1, -1], gy[-1, -1]], [gx[-1, 0], gy[-1, 0]]], np.float32)
    expected = np.array([
        cv2.pointPolygonTest(polygon, (float(x), float(y)), True) >= -1e-6
        for x, y in zip(xx.ravel(), yy.ravel())
    ]).reshape(xx.shape)
    np.testing.assert_array_equal(inside, expected)
    mapped_x = 15 + 12 * s.astype(float) + 3.5 * s.astype(float) * t
    mapped_y = 20 + 11 * t.astype(float) + .5 * s.astype(float) * t
    np.testing.assert_allclose(mapped_x[inside], xx[inside], atol=8e-6, rtol=0)
    np.testing.assert_allclose(mapped_y[inside], yy[inside], atol=3e-6, rtol=0)


def test_inverse_keeps_missing_and_folded_geometry_transparent():
    rr, cc = np.indices((4, 5), dtype=np.float64)
    gx, gy = 10 + cc * 15, 10 + rr * 15
    valid = np.ones_like(gx, bool)
    valid[1, 1] = False
    yy, xx = np.indices((80, 90), dtype=np.float64)
    _, _, mask = inverse_tracked_grid(gx, gy, xx, yy, valid)
    assert not mask[25, 25]
    assert not mask[20, 20]
    assert mask[35, 55]
    assert not mask[5, 55]
    # The final column points backwards: do not paint its folded cell merely
    # because the field values themselves are finite.
    gx[:, -1] = gx[:, -2] - 10
    _, _, folded = inverse_tracked_grid(gx, gy, xx, yy, np.ones_like(gx, bool))
    assert not folded[25, 60]
    assert folded[25, 40]


def _old_paint(image, vx, vy, drawable, indices, lut):
    """Frozen old painter: use OpenCV's scalar area/convexity as the oracle."""
    for r, c in np.ndindex(drawable.shape):
        if not drawable[r, c]:
            continue
        points = np.array([[vx[r, c], vy[r, c]], [vx[r, c + 1], vy[r, c + 1]],
                           [vx[r + 1, c + 1], vy[r + 1, c + 1]],
                           [vx[r + 1, c], vy[r + 1, c]]])
        if not np.isfinite(points).all():
            continue
        quad = np.rint(points).astype(np.int32)
        if abs(cv2.contourArea(quad)) < .5 or not cv2.isContourConvex(quad):
            continue
        cv2.fillConvexPoly(image, quad, tuple(map(int, lut[indices[r, c]])), lineType=cv2.LINE_8)


@pytest.mark.parametrize("case", ["regular", "deformed", "missing", "folded", "rounding"])
def test_vectorized_cell_painter_matches_every_legacy_pixel(case):
    rng = np.random.default_rng(20261021)
    y, x = np.indices((19, 23), dtype=float)
    x, y = 5 * x - 12, 4 * y - 9
    if case == "deformed":
        x += .21 * y + 2 * np.sin(y / 9)
        y += 3 * np.cos(x / 11)
    if case == "missing":
        x[6, 7] = np.nan
        y[12, 8] = np.inf
    if case == "folded":
        x[5:8, 6:9] -= 15
        y[10:13, 4:7] += 12
        x[15, 2:5] = x[14, 2:5]
        y[15, 2:5] = y[14, 2:5]
    if case == "rounding":
        x += rng.choice([-.5, .0, .5], x.shape)
        y += rng.choice([-.5, .0, .5], y.shape)
    drawable = rng.random((18, 22)) > .12
    indices = rng.integers(0, 256, drawable.shape, dtype=np.uint8)
    lut = rng.integers(0, 256, (256, 3), dtype=np.uint8)
    before = rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)
    actual, expected = before.copy(), before.copy()
    paint_cell_quads(actual, x, y, drawable, indices, lut)
    _old_paint(expected, x, y, drawable, indices, lut)
    np.testing.assert_array_equal(actual, expected)


def test_smooth_renderer_keeps_values_missing_at_their_tracked_centres(main_window, monkeypatch):
    from src.core.dic_engine import DICResult
    yy, xx = np.indices((5, 5), dtype=np.float32)
    ref_x, ref_y = 10 + xx * 10, 10 + yy * 10
    gx, gy = 20 + xx * 20, 20 + yy * 10
    norm = np.full(gx.shape, 128, np.uint8)
    valid = np.ones_like(norm, bool)
    valid[2, 2] = False
    result = DICResult(
        displacements=np.stack([gx - ref_x, gy - ref_y], axis=-1),
        grid_x=gx, grid_y=gy, correlation=np.ones_like(gx),
        exx=gx * 0, eyy=gx * 0, exy=gx * 0)
    monkeypatch.setattr(main_window, "_fixed_overlay_grid", lambda _: (ref_x, ref_y))
    monkeypatch.setattr(main_window, "_heatmap_lut", lambda: np.full((256, 3), 255, np.uint8))
    image = np.zeros((100, 130, 3), np.uint8)
    assert main_window._blend_overlay_deformed_smooth(image, norm, result, gx, gy, 1.0, valid)
    assert not image[40, 60].any()
    assert image[40, 80].all()
    assert image[30, 40].all()
    assert not image[10, 40].any()


@pytest.mark.parametrize("alpha", [0.0, .01, .5, .65, 1.0])
def test_cell_blend_retains_legacy_float32_rounding(main_window, monkeypatch, alpha):
    from src.core.dic_engine import DICResult
    gx, gy = np.meshgrid(np.array([20., 40., 60.]), np.array([30., 50., 70.]))
    result = DICResult(
        displacements=np.zeros(gx.shape + (2,)), grid_x=gx, grid_y=gy,
        correlation=np.ones_like(gx), exx=gx * 0, eyy=gx * 0, exy=gx * 0)
    color = np.array([35, 174, 237], np.uint8)
    monkeypatch.setattr(main_window, "_heatmap_lut", lambda: np.tile(color, (256, 1)))
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (90, 100, 3), np.uint8)
    expected = image.copy()
    region = expected[30:71, 20:61]
    region[:] = (alpha * np.broadcast_to(color, region.shape).astype(np.float32)
                 + (1 - alpha) * region.astype(np.float32)).astype(np.uint8)
    main_window._blend_overlay_deformed(image, np.zeros(gx.shape, np.uint8), result, alpha)
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("matrix, shift", [
    (np.eye(2), (.3, .7)),
    (np.array([[1., .03], [0., 1.]]), (0., 0.)),
    (np.array([[1.02, .008], [.003, 1.02]]), (0., 0.)),
])
def test_smooth_small_deformation_matches_exact_inverse_sampling(
        main_window, monkeypatch, matrix, shift):
    """No avoidable color changes from solving small or fractional motion."""
    from src.core.dic_engine import DICResult
    from src.gui.app_window import _resample_grid_nodes
    x, y = np.meshgrid(np.arange(30., 151., 10.), np.arange(20., 111., 10.))
    gx = matrix[0, 0] * x + matrix[0, 1] * y + shift[0]
    gy = matrix[1, 0] * x + matrix[1, 1] * y + shift[1]
    result = DICResult(
        displacements=np.stack([gx - x, gy - y], -1), grid_x=gx, grid_y=gy,
        correlation=np.ones_like(x), exx=x * 0, eyy=x * 0, exy=x * 0)
    ramp = np.arange(256, dtype=np.uint8)
    lut = np.stack([ramp, 255 - ramp, np.full(256, 127, np.uint8)], -1)
    monkeypatch.setattr(main_window, "_heatmap_lut", lambda: lut)
    monkeypatch.setattr(main_window, "_fixed_overlay_grid", lambda _: (x, y))
    py, px = np.indices((170, 200), dtype=float)
    inverse = np.linalg.inv(matrix)
    sx = inverse[0, 0] * (px - shift[0]) + inverse[0, 1] * (py - shift[1])
    sy = inverse[1, 0] * (px - shift[0]) + inverse[1, 1] * (py - shift[1])
    mask = ((sx >= 30 - 1e-6) & (sx <= 150 + 1e-6)
            & (sy >= 20 - 1e-6) & (sy <= 110 + 1e-6))
    fields = [np.tile(np.linspace(20, 230, x.shape[1], dtype=np.uint8), (x.shape[0], 1)),
              ((np.indices(x.shape).sum(axis=0) % 2) * 160 + 45).astype(np.uint8)]
    for norm in fields:
        dense = _resample_grid_nodes(norm, 121, 91, cv2.INTER_CUBIC)
        values = cv2.remap(dense, (sx - 30).astype(np.float32), (sy - 20).astype(np.float32),
                           cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        expected = lut[values]
        expected[~mask] = 0
        image = np.zeros((170, 200, 3), np.uint8)
        assert main_window._blend_overlay_deformed_smooth(
            image, norm, result, gx, gy, 1.0, np.ones_like(x, bool))
        np.testing.assert_array_equal(image, expected)
