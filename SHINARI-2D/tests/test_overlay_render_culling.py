"""Exact legacy pixels and bounded draw calls for off-image cell quads."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.gui.overlay_render import paint_cell_quads


def _legacy_paint(image, vx, vy, drawable, indices, lut):
    """Frozen scalar painter: OpenCV, not the new bbox rule, is the oracle."""
    calls = []
    for r, c in np.ndindex(drawable.shape):
        if not drawable[r, c]:
            continue
        points = np.array([
            [vx[r, c], vy[r, c]], [vx[r, c + 1], vy[r, c + 1]],
            [vx[r + 1, c + 1], vy[r + 1, c + 1]],
            [vx[r + 1, c], vy[r + 1, c]],
        ])
        if not np.isfinite(points).all():
            continue
        quad = np.rint(points).astype(np.int32)
        if abs(cv2.contourArea(quad)) < .5 or not cv2.isContourConvex(quad):
            continue
        color = tuple(map(int, lut[indices[r, c]]))
        calls.append((quad.copy(), color))
        cv2.fillConvexPoly(image, quad, color, lineType=cv2.LINE_8)
    return calls


def _lut():
    index = np.arange(256, dtype=np.uint16)
    return np.stack([index, 255 - index, (37 * index) % 256], axis=-1).astype(np.uint8)


def _rectangle(left, top, right, bottom):
    return (np.array([[left, right], [left, right]], dtype=np.float64),
            np.array([[top, top], [bottom, bottom]], dtype=np.float64))


def _quad(points):
    """Turn TL, TR, BR, BL into a one-cell vertex grid, without reordering."""
    points = np.asarray(points, dtype=np.float64)
    return (points[[0, 1, 3, 2], 0].reshape(2, 2),
            points[[0, 1, 3, 2], 1].reshape(2, 2))


def _compare_to_legacy(monkeypatch, vx, vy, *, drawable=None, indices=None,
                       size=(8, 10)):
    shape = (vx.shape[0] - 1, vx.shape[1] - 1)
    if drawable is None:
        drawable = np.ones(shape, dtype=bool)
    if indices is None:
        indices = np.full(shape, 7, dtype=np.uint8)
    lut = _lut()
    rng = np.random.default_rng(20261023)
    before = rng.integers(0, 256, size + (3,), dtype=np.uint8)
    expected = before.copy()
    old_calls = _legacy_paint(expected, vx, vy, drawable, indices, lut)
    saved = [value.copy() for value in (vx, vy, drawable, indices, lut)]
    calls = []
    real_fill = cv2.fillConvexPoly

    def record(image, quad, color, **kwargs):
        # The optimization may remove calls, never alter their rasterizer.
        assert kwargs == {"lineType": cv2.LINE_8}
        assert np.asarray(quad).dtype == np.int32
        calls.append((np.asarray(quad).copy(), tuple(color)))
        return real_fill(image, quad, color, **kwargs)

    actual = before.copy()
    with monkeypatch.context() as patcher:
        patcher.setattr(cv2, "fillConvexPoly", record)
        paint_cell_quads(actual, vx, vy, drawable, indices, lut)
    np.testing.assert_array_equal(actual, expected)
    for value, original in zip((vx, vy, drawable, indices, lut), saved):
        np.testing.assert_array_equal(value, original)
    return actual, before, old_calls, calls


@pytest.mark.parametrize("bounds", [
    (-8, 2, -2, 6), (12, 2, 18, 6),
    (2, -8, 7, -2), (2, 10, 7, 16),
], ids=["left", "right", "top", "bottom"])
def test_fully_outside_quad_keeps_every_pixel_and_skips_the_call(monkeypatch, bounds):
    actual, before, old, calls = _compare_to_legacy(monkeypatch, *_rectangle(*bounds))
    assert len(old) == 1
    assert calls == []
    np.testing.assert_array_equal(actual, before)


@pytest.mark.parametrize("bounds,pixel", [
    ((-4, -3, 13, 11), (0, 0)),  # All vertices outside; encloses the image.
    ((-20, 1, 2, 6), (3, 1)),    # Centre is outside; the quad still enters.
    ((-10, 3, 20, 4), (3, 5)),   # All vertices outside; a strip crosses it.
    ((-1_000_000, -1_000_000, 1_000_000, 1_000_000), (7, 9)),
], ids=["enclosing", "centre-outside", "crossing-strip", "oversized-enclosing"])
def test_crossing_or_enclosing_quad_is_not_discarded(monkeypatch, bounds, pixel):
    actual, _, old, calls = _compare_to_legacy(monkeypatch, *_rectangle(*bounds))
    assert len(old) == len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], old[0][0])
    assert calls[0][1] == old[0][1]
    np.testing.assert_array_equal(actual[pixel], _lut()[7])


def test_oversized_coordinates_outside_the_image_do_not_reach_opencv(monkeypatch):
    actual, before, old, calls = _compare_to_legacy(
        monkeypatch, *_rectangle(1_000_000, 1_000_000, 2_000_000, 2_000_000))
    assert len(old) == 1
    assert calls == []
    np.testing.assert_array_equal(actual, before)


# Hand-set expected intersections after ties-to-even rounding. Image width=10
# and height=8: the last pixel centres are x=9 and y=7. Do not compute the
# expected decision with the implementation's min/max predicate.
_BORDER_CASES = [
    pytest.param(side, edge, touches, id=f"{side}-{edge}")
    for side, examples in (
        ("left", [(-.51, False), (-.5, True), (-.49, True),
                  (.49, True), (.5, True), (.51, True)]),
        ("top", [(-.51, False), (-.5, True), (-.49, True),
                 (.49, True), (.5, True), (.51, True)]),
        ("right", [(8.49, True), (8.5, True), (8.51, True),
                   (9.49, True), (9.5, False), (9.51, False)]),
        ("bottom", [(6.49, True), (6.5, True), (6.51, True),
                    (7.49, True), (7.5, False), (7.51, False)]),
    )
    for edge, touches in examples
]


@pytest.mark.parametrize("side,edge,touches", _BORDER_CASES)
def test_image_edge_culling_uses_the_original_integer_rounding(
        monkeypatch, side, edge, touches):
    bounds, pixel = {
        "left": ((-3, 2, edge, 6), (3, 0)),
        "right": ((edge, 2, 13, 6), (3, 9)),
        "top": ((2, -3, 6, edge), (0, 3)),
        "bottom": ((2, edge, 6, 11), (7, 3)),
    }[side]
    actual, before, old, calls = _compare_to_legacy(monkeypatch, *_rectangle(*bounds))
    assert len(old) == 1
    assert len(calls) == int(touches)
    if touches:
        np.testing.assert_array_equal(calls[0][0], old[0][0])
        np.testing.assert_array_equal(actual[pixel], _lut()[7])
    else:
        np.testing.assert_array_equal(actual, before)


def test_culling_preserves_overlapping_cells_in_their_original_row_order(monkeypatch):
    # Six cells: the first/last are wholly outside; the middle four overlap
    # or touch an image edge. The reversed middle edge is still a convex cell.
    vx = np.tile(np.array([-10., -4., 7., 3., 9., 20., 25.]), (2, 1))
    vy = np.tile(np.array([[1.], [6.]]), (1, 7))
    indices = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.uint8)
    actual, _, old, calls = _compare_to_legacy(monkeypatch, vx, vy, indices=indices)
    assert len(old) == 6
    assert len(calls) == 4
    for recorded, reference in zip(calls, old[1:5]):
        np.testing.assert_array_equal(recorded[0], reference[0])
        assert recorded[1] == reference[1]
    lut = _lut()
    np.testing.assert_array_equal(actual[3, 1], lut[2])
    np.testing.assert_array_equal(actual[3, 5], lut[4])
    np.testing.assert_array_equal(actual[3, 9], lut[5])


@pytest.mark.parametrize("points", [
    [(2, 2), (7, 2), (2, 6), (7, 6)],  # Self-intersecting.
    [(1, 1), (7, 1), (3, 3), (1, 7)],  # Concave.
    [(2, 2), (7, 2), (7, 2), (2, 6)],  # Repeated vertex.
    [(2, 3), (4, 3), (7, 3), (5, 3)],  # Collinear.
    [(2.1, 2), (2.2, 2), (2.2, 6), (2.1, 6)],  # Zero width after rounding.
], ids=["crossed", "concave", "repeated", "collinear", "rounded-degenerate"])
def test_invalid_or_degenerate_geometry_retains_the_legacy_rejection(monkeypatch, points):
    actual, before, old, calls = _compare_to_legacy(monkeypatch, *_quad(points))
    assert old == []
    assert calls == []
    np.testing.assert_array_equal(actual, before)


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_nonfinite_vertex_is_not_painted(monkeypatch, nonfinite):
    vx, vy = _rectangle(2, 2, 7, 6)
    vx[1, 1] = nonfinite
    actual, before, old, calls = _compare_to_legacy(monkeypatch, vx, vy)
    assert old == []
    assert calls == []
    np.testing.assert_array_equal(actual, before)


@pytest.mark.parametrize("rows,cols", [(0, 0), (0, 3), (4, 0)])
def test_empty_cell_grids_make_no_draw_calls(monkeypatch, rows, cols):
    vy, vx = np.indices((rows + 1, cols + 1), dtype=np.float64)
    actual, before, old, calls = _compare_to_legacy(monkeypatch, vx, vy)
    assert old == []
    assert calls == []
    np.testing.assert_array_equal(actual, before)


def test_no_drawable_cells_make_no_draw_calls(monkeypatch):
    vy, vx = np.indices((3, 4), dtype=np.float64)
    actual, before, old, calls = _compare_to_legacy(
        monkeypatch, vx * 3, vy * 3, drawable=np.zeros((2, 3), dtype=bool))
    assert old == []
    assert calls == []
    np.testing.assert_array_equal(actual, before)


def test_large_off_image_grid_reduces_calls_without_changing_pixels(monkeypatch):
    vx, vy = np.meshgrid(np.arange(-120., 121., 10.), np.arange(-100., 101., 10.))
    indices = (np.arange(480).reshape(20, 24) % 256).astype(np.uint8)
    actual, _, old, calls = _compare_to_legacy(
        monkeypatch, vx, vy, indices=indices, size=(12, 16))
    assert len(old) == 480
    # The 16x12 image meets x/y intervals [-10,0], [0,10], [10,20]:
    # exactly three columns and three rows, including the edge-touching cells.
    assert len(calls) == 9
    expected_order = [r * 24 + c for r in (9, 10, 11) for c in (11, 12, 13)]
    for recorded, old_index in zip(calls, expected_order):
        np.testing.assert_array_equal(recorded[0], old[old_index][0])
        assert recorded[1] == old[old_index][1]
    np.testing.assert_array_equal(actual[5, 5], _lut()[indices[10, 12]])
    np.testing.assert_array_equal(actual[11, 15], _lut()[indices[11, 13]])
