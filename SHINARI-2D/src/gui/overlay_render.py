"""Geometry calculations for heatmaps; these never change DIC result arrays."""

from __future__ import annotations

import cv2
import numpy as np


def paint_cell_quads(
    image: np.ndarray,
    vertex_x: np.ndarray,
    vertex_y: np.ndarray,
    drawable: np.ndarray,
    indices: np.ndarray,
    lut: np.ndarray,
) -> None:
    """Paint the original rounded convex polygons, in their original row order.

    Constructing and checking every quad separately in Python is considerably
    more expensive than the rasterization. Keep OpenCV's rasterizer and painter
    order, but prepare all integer vertices and convexity tests together.
    """
    quads_f = np.stack([
        np.stack([vertex_x[:-1, :-1], vertex_y[:-1, :-1]], axis=-1),
        np.stack([vertex_x[:-1, 1:], vertex_y[:-1, 1:]], axis=-1),
        np.stack([vertex_x[1:, 1:], vertex_y[1:, 1:]], axis=-1),
        np.stack([vertex_x[1:, :-1], vertex_y[1:, :-1]], axis=-1),
    ], axis=-2).reshape(-1, 4, 2)
    finite = np.isfinite(quads_f).all(axis=(1, 2))
    quads = np.rint(np.where(np.isfinite(quads_f), quads_f, 0.0)).astype(np.int32)
    # Match contourArea/isContourConvex after rounding, including rejection of
    # collinear edges. Float64 products avoid integer multiplication overflow.
    q = quads.astype(np.float64)
    edges = np.roll(q, -1, axis=1) - q
    following = np.roll(edges, -1, axis=1)
    cross = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
    convex = np.all(cross > 0.0, axis=1) | np.all(cross < 0.0, axis=1)
    twice_area = np.abs(np.sum(
        q[..., 0] * np.roll(q[..., 1], -1, axis=1)
        - q[..., 1] * np.roll(q[..., 0], -1, axis=1), axis=1))
    keep = np.asarray(drawable).ravel() & finite & convex & (twice_area >= 1.0)
    # Reject only polygons wholly outside the image, after OpenCV's rounding.
    # Crossing, enclosing and boundary-touching polygons keep the original order.
    height, width = image.shape[:2]
    lower = quads.min(axis=1)
    upper = quads.max(axis=1)
    keep &= ((upper[:, 0] >= 0) & (lower[:, 0] < width)
             & (upper[:, 1] >= 0) & (lower[:, 1] < height))
    colors = np.asarray(lut, dtype=np.uint8)[np.asarray(indices).ravel()[keep]]
    # Shared polygon boundaries are deliberately not batched by color: doing so
    # would change which subset owns an overlapping boundary pixel.
    for quad, color in zip(quads[keep], colors.tolist()):
        cv2.fillConvexPoly(image, quad, color, lineType=cv2.LINE_8)


def inverse_tracked_grid(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    pixel_x: np.ndarray,
    pixel_y: np.ndarray,
    coord_valid: np.ndarray,
    orientation: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the bilinear tracked grid without a small-deformation assumption.

    Return logical column/row coordinates and a validity mask. Cell rasterization
    locates a starting cell, a stable quadratic solve inverts its bilinear map,
    and Newton iterations resolve shared boundaries using the exact Jacobian.
    This works for stretch/rotation where a fixed number of displacement-
    subtraction steps can leave large residual holes. Pixel coordinates must
    describe a uniform rectangular mesh with at least two pixels on each axis.
    Only nonfolded cells with finite original vertices can be painted; failure
    to invert a pixel never creates a fabricated field value.
    """
    gx = np.asarray(grid_x, dtype=np.float64)
    gy = np.asarray(grid_y, dtype=np.float64)
    rows, cols = gx.shape
    valid = np.asarray(coord_valid, dtype=bool)
    shape = np.asarray(pixel_x).shape
    empty = np.full(shape, -1.0, dtype=np.float32)
    if valid.sum() < 3:
        return empty, empty.copy(), np.zeros(shape, dtype=bool)
    px = np.asarray(pixel_x, dtype=np.float64)
    py = np.asarray(pixel_y, dtype=np.float64)

    # The four bilinear coefficients in each cell. Coordinates are filled by
    # the caller only to keep neighboring calculations finite; original
    # coord_valid is retained below so missing geometry remains transparent.
    a = np.stack([gx[:-1, :-1], gy[:-1, :-1]], axis=-1)
    b = np.stack([gx[:-1, 1:], gy[:-1, 1:]], axis=-1) - a
    c = np.stack([gx[1:, :-1], gy[1:, :-1]], axis=-1) - a
    d = np.stack([gx[1:, 1:], gy[1:, 1:]], axis=-1) - a - b - c

    def cross(left, right):
        return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]

    cell_valid = (valid[:-1, :-1] & valid[:-1, 1:]
                  & valid[1:, :-1] & valid[1:, 1:])
    for horizontal, vertical in ((b, c), (b, c + d), (b + d, c), (b + d, c + d)):
        cell_valid &= orientation * cross(horizontal, vertical) > 1e-9

    coefficients = np.concatenate([a, b, c, d], axis=-1).reshape(-1, 8)
    # Rasterize cell identities, rather than values, to locate the inverse's
    # initial cell. This handles large rotations and local stretch without a
    # global small-deformation guess. OpenCV's edge rounding is only an initial
    # guess: the exact bilinear residual and logical bounds decide visibility.
    owners = np.full(shape, -1, dtype=np.int32)
    quads = np.stack([a, a + b, a + b + c + d, a + c], axis=-2).reshape(-1, 4, 2)
    scale_x = (shape[1] - 1) / (px[0, -1] - px[0, 0])
    scale_y = (shape[0] - 1) / (py[-1, 0] - py[0, 0])
    quads[..., 0] = (quads[..., 0] - px[0, 0]) * scale_x
    quads[..., 1] = (quads[..., 1] - py[0, 0]) * scale_y
    quads = np.rint(quads * 256.0).astype(np.int32)
    flat_valid = cell_valid.ravel()
    for cell in np.flatnonzero(flat_valid):
        cv2.fillConvexPoly(owners, quads[cell], int(cell), lineType=cv2.LINE_8, shift=8)
    pending = np.flatnonzero(owners.ravel() >= 0)
    s = np.zeros(px.size, dtype=np.float64)
    t = np.zeros(py.size, dtype=np.float64)
    px, py = px.ravel(), py.ravel()
    cells = owners.ravel()[pending]
    ax, ay, bx, by, cx, cy, ddx, ddy = coefficients[cells].T
    rx, ry = px[pending] - ax, py[pending] - ay
    # The inverse of a bilinear quad is a quadratic. A stable quadratic solve
    # handles almost every pixel immediately; Newton is only needed when the
    # rasterizer chose the adjacent cell at a shared, rounded boundary.
    qa = cy * ddx - cx * ddy
    qb = rx * ddy - ry * ddx - cx * by + cy * bx
    qc = rx * by - ry * bx
    discriminant = np.maximum(qb * qb - 4.0 * qa * qc, 0.0)
    q = -.5 * (qb + np.where(qb >= 0, 1.0, -1.0) * np.sqrt(discriminant))
    curved = np.abs(qa) > 1e-12 * np.maximum(np.abs(qb), 1.0)
    root1 = np.divide(q, qa, out=np.full_like(q, np.inf), where=curved)
    root2 = np.divide(qc, q, out=np.full_like(q, np.inf), where=np.abs(q) > 1e-15)
    ft = np.where(np.abs(root1 - .5) < np.abs(root2 - .5), root1, root2)
    ft = np.where(curved, ft, np.divide(-qc, qb, out=np.zeros_like(qc), where=np.abs(qb) > 1e-15))
    js_x, js_y = bx + ddx * ft, by + ddy * ft
    denominator = js_x * js_x + js_y * js_y
    fs = np.divide((rx - cx * ft) * js_x + (ry - cy * ft) * js_y,
                   denominator, out=np.zeros_like(ft), where=denominator > 1e-20)
    s[pending] = cells % (cols - 1) + fs
    t[pending] = cells // (cols - 1) + ft
    mapped = np.zeros(s.size, dtype=bool)
    exact = (np.hypot(bx * fs + cx * ft + ddx * fs * ft - rx,
                      by * fs + cy * ft + ddy * fs * ft - ry) <= 1e-5)
    local_inside = ((fs >= -1e-6) & (fs <= 1 + 1e-6)
                    & (ft >= -1e-6) & (ft <= 1 + 1e-6))
    done = exact & local_inside
    mapped[pending[done]] = True
    pending = pending[~done]
    # Retire converged pixels immediately. Otherwise a handful of guesses
    # outside a curved boundary would repeat work over the entire image.
    for _ in range(12):
        if not pending.size:
            break
        ss, tt = s[pending], t[pending]
        ci = np.clip(np.floor(ss), 0, cols - 2).astype(np.intp)
        ri = np.clip(np.floor(tt), 0, rows - 2).astype(np.intp)
        cells = ri * (cols - 1) + ci
        fs, ft = ss - ci, tt - ri
        ax, ay, bx, by, cx, cy, ddx, ddy = coefficients[cells].T
        rx = ax + bx * fs + cx * ft + ddx * fs * ft - px[pending]
        ry = ay + by * fs + cy * ft + ddy * fs * ft - py[pending]
        done = np.hypot(rx, ry) <= 1e-5
        inside = ((ss >= -1e-6) & (ss <= cols - 1 + 1e-6)
                  & (tt >= -1e-6) & (tt <= rows - 1 + 1e-6))
        mapped[pending[done]] = (inside & flat_valid[cells])[done]
        js_x, js_y = bx + ddx * ft, by + ddy * ft
        jt_x, jt_y = cx + ddx * fs, cy + ddy * fs
        determinant = js_x * jt_y - js_y * jt_x
        advance = ~done & np.isfinite(determinant) & (np.abs(determinant) > 1e-12)
        delta_s = (rx[advance] * jt_y[advance] - ry[advance] * jt_x[advance]) / determinant[advance]
        delta_t = (js_x[advance] * ry[advance] - js_y[advance] * rx[advance]) / determinant[advance]
        pending = pending[advance]
        # Bound runaway guesses outside the mesh, without limiting a valid
        # in-mesh update to the small-displacement regime.
        s[pending] -= np.clip(delta_s, -cols, cols)
        t[pending] -= np.clip(delta_t, -rows, rows)
    return (np.clip(s, 0, cols - 1).reshape(shape).astype(np.float32),
            np.clip(t, 0, rows - 1).reshape(shape).astype(np.float32), mapped.reshape(shape))
