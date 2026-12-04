"""Helpers for zero-mean normalized cross-correlation (ZNCC)."""

from __future__ import annotations

import math

from concurrent.futures import Executor
from typing import Iterable

import cv2
import numpy as np

from .contracts import CompactZNCCResult, ZNCCGeometry
from .opencv_policy import (
    acquire_single_thread_opencv,
    release_single_thread_opencv,
)


def rounded_centers(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round ``(N, 2)`` pixel centers to x/y arrays, with half ties to even."""
    arr = np.asarray(centers, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("centers must have shape (N, 2)")
    return np.round(arr[:, 0]).astype(np.int64), np.round(arr[:, 1]).astype(np.int64)


def matchable_mask_and_bounds(
    image_shape: tuple[int, int], centers: np.ndarray, geometry: ZNCCGeometry
) -> tuple[np.ndarray, np.ndarray]:
    """Return an N-element validity mask and ``(N, 4)`` candidate bounds.

    Templates must fit inside the image; search patches are clipped at its
    edges. Bounds are ``[x_min, x_stop, y_min, y_stop]`` with exclusive stops
    in the full response map; index ``search_range`` means zero displacement.
    Invalid rows have zero bounds. All coordinates are integer pixels.
    """

    h, w = int(image_shape[0]), int(image_shape[1])
    cx, cy = rounded_centers(centers)
    half = geometry.half
    sr = geometry.search_range
    ss = geometry.subset_size
    template_valid = (
        (cy - half >= 0)
        & (cx - half >= 0)
        & (cy + half + 1 <= h)
        & (cx + half + 1 <= w)
    )
    theoretical_x0 = cx - half - sr
    theoretical_y0 = cy - half - sr
    clipped_x0 = np.maximum(0, theoretical_x0)
    clipped_y0 = np.maximum(0, theoretical_y0)
    clipped_x1 = np.minimum(w, cx + half + sr + 1)
    clipped_y1 = np.minimum(h, cy + half + sr + 1)
    response_w = clipped_x1 - clipped_x0 - ss + 1
    response_h = clipped_y1 - clipped_y0 - ss + 1
    x_min = clipped_x0 - theoretical_x0
    y_min = clipped_y0 - theoretical_y0
    bounds = np.stack(
        [x_min, x_min + response_w, y_min, y_min + response_h], axis=1
    ).astype(np.int32, copy=False)
    valid = template_valid & (response_w > 0) & (response_h > 0)
    bounds[~valid] = 0
    return valid, bounds


def observable_axes(
    result: CompactZNCCResult, geometry: ZNCCGeometry
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row masks of the axes whose three-point neighbors exist.

    An axis is observable when the integer peak lies strictly inside the
    clipped response along that axis, so both ``cross`` neighbors on that
    axis are real observations rather than repeated boundary values. The two
    axes are judged independently, as in the product CPU path
    (``OpenCVBackend._subpixel_offset``). Invalid rows are False on both.
    """

    valid = np.asarray(result.valid, dtype=bool)
    px = np.asarray(result.peak_x, dtype=np.int64)
    py = np.asarray(result.peak_y, dtype=np.int64)
    if result.response_bounds is None:
        edge = geometry.response_size - 1
        x_observable = valid & (px > 0) & (px < edge)
        y_observable = valid & (py > 0) & (py < edge)
    else:
        bounds = np.asarray(result.response_bounds, dtype=np.int64)
        x_observable = valid & (px > bounds[:, 0]) & (px < bounds[:, 1] - 1)
        y_observable = valid & (py > bounds[:, 2]) & (py < bounds[:, 3] - 1)
    return x_observable, y_observable


def _three_point_offset(
    minus: np.ndarray, center: np.ndarray, plus: np.ndarray
) -> np.ndarray:
    """Return the parabolic vertex offset with the product CPU's rules.

    Operands are float64. The expression order matches the CPU code so that
    identical inputs give identical bits: the denominator
    ``minus - 2*center + plus`` must exceed 1e-10 in magnitude, and offsets
    outside [-1, 1] are replaced by zero.
    """

    denominator = minus - 2.0 * center + plus
    offset = np.zeros(center.shape, dtype=np.float64)
    np.divide(
        0.5 * (minus - plus), denominator, out=offset,
        where=np.abs(denominator) > 1.0e-10,
    )
    offset[(offset < -1.0) | (offset > 1.0)] = 0.0
    return offset


def subpixel_offsets_from_cross(
    result: CompactZNCCResult,
    geometry: ZNCCGeometry,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return x/y pixel offsets from integer peaks using their five scores.

    Each axis is fitted independently: an axis whose peak touches the clipped
    response boundary receives zero offset while the other axis can still be
    fitted. For ``gaussian``, the logarithmic fit is used only when the center
    score and the neighbors on every observable axis exceed 1e-6; otherwise
    both observable axes use the parabola on raw scores. Each axis also
    receives zero if its fit denominator has magnitude at most 1e-10 or its
    offset exceeds one pixel. Invalid rows retain NaN. Scores are converted to
    float64 before any arithmetic or logarithm, matching the product CPU.
    """

    if method not in ("parabola", "gaussian"):
        raise ValueError("method must be parabola or gaussian")
    valid = np.asarray(result.valid, dtype=bool)
    n = valid.size
    dx = np.full(n, np.nan, dtype=np.float64)
    dy = np.full(n, np.nan, dtype=np.float64)
    dx[valid] = 0.0
    dy[valid] = 0.0
    x_observable, y_observable = observable_axes(result, geometry)
    rows = np.flatnonzero(x_observable | y_observable)
    if rows.size == 0:
        return dx, dy
    values = np.asarray(result.cross)[rows].astype(np.float64)
    c, xm, xp, ym, yp = (values[:, j] for j in range(5))
    x_obs = x_observable[rows]
    y_obs = y_observable[rows]
    ox = np.zeros(rows.size, dtype=np.float64)
    oy = np.zeros(rows.size, dtype=np.float64)
    use_log = np.zeros(rows.size, dtype=bool)
    if method == "gaussian":
        use_log = c > 1.0e-6
        use_log &= ~x_obs | ((xm > 1.0e-6) & (xp > 1.0e-6))
        use_log &= ~y_obs | ((ym > 1.0e-6) & (yp > 1.0e-6))
    sel = x_obs & ~use_log
    if np.any(sel):
        ox[sel] = _three_point_offset(xm[sel], c[sel], xp[sel])
    sel = y_obs & ~use_log
    if np.any(sel):
        oy[sel] = _three_point_offset(ym[sel], c[sel], yp[sel])
    sel = x_obs & use_log
    if np.any(sel):
        ox[sel] = _three_point_offset(
            np.log(xm[sel]), np.log(c[sel]), np.log(xp[sel])
        )
    sel = y_obs & use_log
    if np.any(sel):
        oy[sel] = _three_point_offset(
            np.log(ym[sel]), np.log(c[sel]), np.log(yp[sel])
        )
    dx[rows] = ox
    dy[rows] = oy
    return dx, dy


def displacements_from_compact(
    result: CompactZNCCResult,
    geometry: ZNCCGeometry,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel displacements (u rightward, v downward), with invalids NaN."""
    sx, sy = subpixel_offsets_from_cross(result, geometry, method)
    u = np.full(result.valid.size, np.nan, dtype=np.float64)
    v = np.full(result.valid.size, np.nan, dtype=np.float64)
    idx = np.flatnonzero(result.valid)
    u[idx] = result.peak_x[idx].astype(np.float64) - geometry.search_range + sx[idx]
    v[idx] = result.peak_y[idx].astype(np.float64) - geometry.search_range + sy[idx]
    return u, v


def matched_centers_from_compact(
    result: CompactZNCCResult,
    geometry: ZNCCGeometry,
    method: str,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return matched centres and displacements in the product CPU's order.

    ``centers`` is the ``(N, 2)`` array of supplied reference centres. For
    every valid row the matched centre is formed exactly as the product CPU
    path (``OpenCVBackend._tplmatch_one``): clipped search origin, plus the
    local integer peak and its subpixel offset, plus the half width, then
    re-based on the supplied centre. With identical five-point scores this
    yields the same float64 bits as the CPU engine. Returns
    ``(center_x, center_y, u, v)``; invalid rows are NaN.
    """

    sx, sy = subpixel_offsets_from_cross(result, geometry, method)
    supplied = np.asarray(centers, dtype=np.float64)
    n = sx.size
    if supplied.ndim != 2 or supplied.shape != (n, 2):
        raise ValueError("centers must have shape (N, 2) matching the result")
    center_x = np.full(n, np.nan, dtype=np.float64)
    center_y = np.full(n, np.nan, dtype=np.float64)
    u = np.full(n, np.nan, dtype=np.float64)
    v = np.full(n, np.nan, dtype=np.float64)
    idx = np.flatnonzero(np.asarray(result.valid, dtype=bool))
    if idx.size == 0:
        return center_x, center_y, u, v
    tx, ty = rounded_centers(supplied[idx])
    half = geometry.half
    sr = geometry.search_range
    px = np.asarray(result.peak_x, dtype=np.int64)[idx]
    py = np.asarray(result.peak_y, dtype=np.int64)[idx]
    if result.response_bounds is None:
        x_min = np.zeros(idx.size, dtype=np.int64)
        y_min = np.zeros(idx.size, dtype=np.int64)
    else:
        bounds = np.asarray(result.response_bounds, dtype=np.int64)[idx]
        x_min = bounds[:, 0]
        y_min = bounds[:, 2]
    # CPU: sx0 = max(0, tx - half - sr); the local peak is px - x_min.
    search_x0 = tx - half - sr + x_min
    search_y0 = ty - half - sr + y_min
    local_x = px - x_min
    local_y = py - y_min
    # CPU: cx_f = sx0 + (max_loc[0] + dx_sub) + half, evaluated left to right.
    found_x = search_x0 + (local_x + sx[idx]) + half
    found_y = search_y0 + (local_y + sy[idx]) + half
    # CPU: new_cx = tpx + (cx_f - tx); the displacement is new_cx - tpx.
    tpx = supplied[idx, 0]
    tpy = supplied[idx, 1]
    cx = tpx + (found_x - tx)
    cy = tpy + (found_y - ty)
    center_x[idx] = cx
    center_y[idx] = cy
    u[idx] = cx - tpx
    v[idx] = cy - tpy
    return center_x, center_y, u, v


def verify_ambiguous_with_opencv(
    reference: np.ndarray,
    current: np.ndarray,
    centers: np.ndarray,
    geometry: ZNCCGeometry,
    indices: np.ndarray,
    peak_x: np.ndarray,
    peak_y: np.ndarray,
    score: np.ndarray,
    cross: np.ndarray,
    *,
    executor: Executor | None = None,
) -> int:
    """Recompute selected rows with OpenCV and replace peak/score/cross in place.

    Images must share a 2D shape and uint8 or float32 dtype; selected centers
    must have complete reference templates. Search patches are clipped at
    image edges. The caller selects indices; this function applies no
    ambiguity threshold. It returns the number of unique rows recomputed.

    OpenCV uses the shared single-thread limit during recomputation. An
    optional thread executor runs batches when there are at least 32 selected
    rows; process executors cannot serialize the local worker function.
    If recomputation fails, output arrays may have been partially updated.
    """

    import cv2

    ref = np.ascontiguousarray(reference)
    cur = np.ascontiguousarray(current)
    centers_arr = np.asarray(centers, dtype=np.float64)
    rows = np.unique(np.asarray(indices, dtype=np.int64))
    if rows.size == 0:
        return 0
    if ref.ndim != 2 or cur.shape != ref.shape or cur.ndim != 2:
        raise ValueError("reference/current must be same-shape 2D arrays")
    if ref.dtype != cur.dtype:
        raise ValueError("reference/current dtype mismatch")
    if np.any(rows < 0) or np.any(rows >= len(centers_arr)):
        raise ValueError("ambiguous verification index out of range")

    cx, cy = rounded_centers(centers_arr)
    half = geometry.half
    sr = geometry.search_range
    def one(raw_i: np.integer) -> tuple[int, int, int, np.float32, np.ndarray]:
        i = int(raw_i)
        tx, ty = int(cx[i]), int(cy[i])
        template = ref[ty-half:ty+half+1, tx-half:tx+half+1]
        theoretical_x0 = tx - half - sr
        theoretical_y0 = ty - half - sr
        sx0 = max(0, theoretical_x0)
        sy0 = max(0, theoretical_y0)
        sx1 = min(cur.shape[1], tx + half + sr + 1)
        sy1 = min(cur.shape[0], ty + half + sr + 1)
        response = cv2.matchTemplate(
            cur[sy0:sy1, sx0:sx1], template, cv2.TM_CCOEFF_NORMED
        )
        _, max_value, _, max_location = cv2.minMaxLoc(response)
        local_x, local_y = int(max_location[0]), int(max_location[1])
        px = local_x + (sx0 - theoretical_x0)
        py = local_y + (sy0 - theoretical_y0)
        xm = max(0, local_x - 1)
        xp = min(response.shape[1] - 1, local_x + 1)
        ym = max(0, local_y - 1)
        yp = min(response.shape[0] - 1, local_y + 1)
        neighborhood = np.asarray(
            [
                response[local_y, local_x],
                response[local_y, xm],
                response[local_y, xp],
                response[ym, local_x],
                response[yp, local_x],
            ],
            dtype=np.float32,
        )
        return i, px, py, np.float32(max_value), neighborhood

    acquire_single_thread_opencv(cv2)
    try:
        if executor is None or rows.size < 32:
            results: Iterable[tuple[int, int, int, np.float32, np.ndarray]] = map(
                one, rows
            )
        else:
            n_chunks = min(int(rows.size), 32)
            chunks = [chunk for chunk in np.array_split(rows, n_chunks) if chunk.size]

            def many(
                chunk: np.ndarray,
            ) -> list[tuple[int, int, int, np.float32, np.ndarray]]:
                return [one(raw_i) for raw_i in chunk]

            groups = executor.map(many, chunks)
            results = (row for group in groups for row in group)
        for i, px, py, max_value, neighborhood in results:
            peak_x[i] = px
            peak_y[i] = py
            score[i] = max_value
            cross[i] = neighborhood
    finally:
        release_single_thread_opencv(cv2)
    return int(rows.size)


def image_edge_axis_offset(curr, tmpl, x0, y0, axis, side, method) -> float:
    """Refine an image-edge peak using a template without its edge row/column."""
    H, W = curr.shape
    ss_y, ss_x = tmpl.shape
    if axis == 0 and side == -1:
        if x0 < 0 or x0 + ss_x + 1 > W:
            return 0.0
        sub = tmpl[:, 1:]
        strip = curr[y0:y0 + ss_y, x0:x0 + ss_x + 1]
    elif axis == 0 and side == 1:
        if x0 - 1 < 0 or x0 + ss_x > W:
            return 0.0
        sub = tmpl[:, :-1]
        strip = curr[y0:y0 + ss_y, x0 - 1:x0 + ss_x]
    elif axis == 1 and side == -1:
        if y0 < 0 or y0 + ss_y + 1 > H:
            return 0.0
        sub = tmpl[1:, :]
        strip = curr[y0:y0 + ss_y + 1, x0:x0 + ss_x]
    elif axis == 1 and side == 1:
        if y0 - 1 < 0 or y0 + ss_y > H:
            return 0.0
        sub = tmpl[:-1, :]
        strip = curr[y0 - 1:y0 + ss_y, x0:x0 + ss_x]
    else:
        return 0.0
    if sub.shape[1 if axis == 0 else 0] < 2:
        return 0.0
    if strip.dtype != sub.dtype:
        strip = strip.astype(np.float32, copy=False)
        sub = sub.astype(np.float32, copy=False)
    r = cv2.matchTemplate(
        np.ascontiguousarray(strip), np.ascontiguousarray(sub),
        cv2.TM_CCOEFF_NORMED,
    ).ravel()
    if r.size != 3 or not np.all(np.isfinite(r)):
        return 0.0
    cm, c0, cp = float(r[0]), float(r[1]), float(r[2])
    if method == "gaussian" and min(cm, c0, cp) > 1e-6:
        cm, c0, cp = math.log(cm), math.log(c0), math.log(cp)
    denom = cm - 2.0 * c0 + cp
    if not denom < -1e-10:
        return 0.0
    d = 0.5 * (cm - cp) / denom
    if d < -1.0 or d > 1.0:
        return 0.0
    return d


def refine_image_edge_axes(
    reference, current, centers, geometry, method, result,
    center_x, center_y, u, v,
) -> int:
    """Refit, in place, axes whose peak lies on an image-clipped response edge; return the number tried.

    A one-sided fit that fails leaves a zero offset (as on the CPU) and is still counted.
    """
    txs, tys = rounded_centers(centers)
    half = geometry.half
    sr = geometry.search_range
    ss = geometry.subset_size
    h, w = current.shape
    refined = 0
    for i in np.flatnonzero(result.valid):
        tx, ty = int(txs[i]), int(tys[i])
        theoretical_x0 = tx - half - sr
        theoretical_y0 = ty - half - sr
        sx0 = max(0, theoretical_x0)
        sy0 = max(0, theoretical_y0)
        rw = min(w, tx + half + sr + 1) - sx0 - ss + 1
        rh = min(h, ty + half + sr + 1) - sy0 - ss + 1
        local_x = int(result.peak_x[i]) - (sx0 - theoretical_x0)
        local_y = int(result.peak_y[i]) - (sy0 - theoretical_y0)
        side_x = side_y = 0
        if rw >= 2 and local_x == 0 and theoretical_x0 < 0:
            side_x = -1
        elif rw >= 2 and local_x == rw - 1 and tx + half + sr + 1 > w:
            side_x = 1
        if rh >= 2 and local_y == 0 and theoretical_y0 < 0:
            side_y = -1
        elif rh >= 2 and local_y == rh - 1 and ty + half + sr + 1 > h:
            side_y = 1
        if side_x:
            off = image_edge_axis_offset(
                current, reference[ty-half:ty+half+1, tx-half:tx+half+1],
                sx0 + local_x, sy0 + local_y, 0, side_x, method,
            )
            found = sx0 + (local_x + off) + half
            tpx = centers[i, 0]
            cx = tpx + (found - tx)
            center_x[i] = cx
            u[i] = cx - tpx
            refined += 1
        if side_y:
            off = image_edge_axis_offset(
                current, reference[ty-half:ty+half+1, tx-half:tx+half+1],
                sx0 + local_x, sy0 + local_y, 1, side_y, method,
            )
            found = sy0 + (local_y + off) + half
            tpy = centers[i, 1]
            cy = tpy + (found - ty)
            center_y[i] = cy
            v[i] = cy - tpy
            refined += 1
    return refined
