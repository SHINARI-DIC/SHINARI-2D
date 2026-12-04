"""Independent CPU contour checks for the screen-mesh builder."""
import hashlib
import warnings

import cv2
import numpy as np
import pytest

from src.gui.heatmap_mesh import dual_vertices, follow_mesh, fixed_mesh


def _cpu_quads(gx, gy, valid, width, height):
    vx, vy, finite = dual_vertices(gx, gy)
    quads, ids = [], []
    for row, col in np.ndindex(gx.shape):
        if not (finite[row, col] and valid[row, col]):
            continue
        points = np.array([[vx[row, col], vy[row, col]],
                           [vx[row, col + 1], vy[row, col + 1]],
                           [vx[row + 1, col + 1], vy[row + 1, col + 1]],
                           [vx[row + 1, col], vy[row + 1, col]]])
        if not np.isfinite(points).all():
            continue
        quad = np.rint(points).astype(np.int32)
        if abs(cv2.contourArea(quad)) < .5 or not cv2.isContourConvex(quad):
            continue
        if (quad[:, 0].max() < 0 or quad[:, 0].min() >= width
                or quad[:, 1].max() < 0 or quad[:, 1].min() >= height):
            continue
        quads.append(quad)
        ids.append(row * gx.shape[1] + col)
    return np.array(quads, np.int32).reshape(-1, 4, 2), np.array(ids, np.int32)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", ["regular", "missing", "folded", "rounded", "clipped", "all_missing"])
def test_screen_mesh_matches_scalar_opencv_contours(dtype, case):
    rng = np.random.default_rng(20261027)
    yy, xx = np.indices((19, 23), dtype=dtype)
    gx, gy = 10 + xx * 4 + .2 * yy, 8 + yy * 4 + np.sin(xx)
    if case == "missing":
        gx[5, 7], gy[9, 10] = np.nan, np.inf
    elif case == "folded":
        gx[4:8, 6:10] -= 15
        gy[7:11, 9:12] += 10
    elif case == "rounded":
        gx += rng.choice([-.5, 0., .5], gx.shape).astype(dtype)
        gy += rng.choice([-.5, 0., .5], gy.shape).astype(dtype)
    elif case == "clipped":
        gx -= 60
        gy -= 50
    valid = rng.random(gx.shape) > .1
    if case == "all_missing":
        valid[:] = False
    indices = rng.integers(0, 256, gx.shape, np.uint8)
    lut = rng.integers(0, 256, (256, 3), np.uint8)
    inputs = (gx, gy, valid, indices, lut)
    before = tuple(value.tobytes() for value in inputs)
    mesh = follow_mesh(gx, gy, indices, valid, lut, (80, 100))
    expected_quads, expected_ids = _cpu_quads(gx, gy, valid, 100, 80)
    np.testing.assert_array_equal(mesh.quads, expected_quads)
    np.testing.assert_array_equal(mesh.source_ids, expected_ids)
    expected_triangles = expected_quads[:, [0, 1, 2, 0, 2, 3]].astype(np.float32) + .5
    np.testing.assert_array_equal(mesh.vertices.reshape(-1, 6, 5)[..., :2], expected_triangles)
    assert before == tuple(value.tobytes() for value in inputs)
    assert mesh.vertices.flags.c_contiguous
    for output in (mesh.vertices, mesh.quads, mesh.source_ids):
        assert not output.flags.writeable
        assert not any(np.shares_memory(output, value) for value in inputs)


@pytest.mark.parametrize("scale,expected_digest", [
    (2147483647., "8b2fec7e541b4b0aa4399fda568accad575ca716702429f1f553e4cd297cef8b"),
    (2147483648., "8b2fec7e541b4b0aa4399fda568accad575ca716702429f1f553e4cd297cef8b"),
    (4294967296., "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    (1.e30, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
])
def test_existing_int32_overflow_mesh_is_unchanged(scale, expected_digest):
    # Frozen payload digests of the reference output, including NumPy's int32
    # cast; huge coordinates must not be silently clamped.
    yy, xx = np.indices((5, 7), dtype=np.float64)
    gx, gy = (xx - 3) * scale, (yy - 2) * scale
    indices = np.arange(35, dtype=np.uint8).reshape(5, 7)
    lut = np.arange(768, dtype=np.uint16).reshape(256, 3).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mesh = follow_mesh(gx, gy, indices, np.ones_like(indices, bool), lut, (80, 100))
    payload = mesh.vertices.tobytes() + mesh.source_ids.tobytes() + mesh.quads.tobytes()
    assert hashlib.sha256(payload).hexdigest() == expected_digest


@pytest.mark.parametrize("style", ["fixed", "follow"])
def test_every_lut_channel_retains_original_float32_rounding(style):
    yy, xx = np.indices((16, 16), dtype=np.float64)
    indices = np.arange(256, dtype=np.uint8).reshape(16, 16)
    lut = np.column_stack((np.arange(256), np.arange(255, -1, -1),
                           (np.arange(256) * 37) % 256)).astype(np.uint8)
    make = fixed_mesh if style == "fixed" else follow_mesh
    mesh = make(10 + xx * 5, 10 + yy * 5, indices, np.ones_like(indices, bool), lut, (100, 100))
    original = lut[indices.ravel()[mesh.source_ids], ::-1].astype(np.float32) / np.float32(255)
    colors = mesh.vertices.reshape(-1, 6, 5)[..., 2:]
    assert colors.tobytes() == np.broadcast_to(original[:, None, :], colors.shape).tobytes()
