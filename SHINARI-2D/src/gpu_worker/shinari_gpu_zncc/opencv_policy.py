"""Shared OpenCV thread limit for CPU matching and peak verification.

Pair acquisitions and releases using the same cv2 module. The first acquisition
sets one thread; the last release restores the previous count. Other code in
the process must not change this setting while the limit is active.
"""

from __future__ import annotations

import threading
from typing import Any


_LOCK = threading.RLock()
_USERS = 0
_PREVIOUS = 1


def acquire_single_thread_opencv(cv2_module: Any) -> None:
    """Reference-count a process-wide OpenCV single-thread section."""

    global _USERS, _PREVIOUS
    with _LOCK:
        if _USERS == 0:
            _PREVIOUS = int(cv2_module.getNumThreads())
            cv2_module.setNumThreads(1)
        _USERS += 1


def release_single_thread_opencv(cv2_module: Any) -> None:
    global _USERS
    with _LOCK:
        if _USERS <= 0:
            return
        _USERS -= 1
        if _USERS == 0:
            cv2_module.setNumThreads(_PREVIOUS)



def distinct_peaks(response, limit, exclusion_radius):
    """Match the product's local-maxima, plateau and ordered exclusion rule."""
    import cv2
    import numpy as np

    response = np.asarray(response)
    finite = np.isfinite(response)
    if not finite.any():
        return []
    safe = np.where(finite, response, -np.inf)
    # The worker intentionally has no SciPy dependency. Dilation is the same
    # 3x3 maximum filter, including the -inf border. Eight-connected labels
    # merge the same plateau pixels; label numbers themselves are irrelevant
    # because representatives are chosen by their first row-major position.
    neighborhood = np.ones((3, 3), dtype=np.uint8)
    local_maximum = cv2.dilate(
        safe, neighborhood, borderType=cv2.BORDER_CONSTANT, borderValue=-np.inf,
    )
    maxima = finite & (safe == local_maximum)
    count, components = cv2.connectedComponents(
        maxima.astype(np.uint8), connectivity=8,
    )
    if count <= 1:  # OpenCV includes the background label in its count.
        return []
    flat = np.flatnonzero(maxima)
    _, first = np.unique(components.ravel()[flat], return_index=True)
    representatives = flat[first]
    ordered = sorted(representatives, key=lambda i: (-float(response.ravel()[i]), int(i)))
    peaks = []
    for index in ordered:
        y, x = divmod(int(index), response.shape[1])
        if any(max(abs(x - px), abs(y - py)) <= exclusion_radius for px, py in peaks):
            continue
        peaks.append((x, y))
        if len(peaks) == limit:
            break
    return peaks


def integer_candidates(reference, current, centers, geometry, rows,
                       peak_x, peak_y, response_bounds, *, limit, exclusion_radius):
    """Recompute candidate scores with OpenCV in nominal response coordinates.

    The rank-one value belongs to the supplied integer peak, while the other
    peaks follow the product's deterministic distinct-peak order. The shared
    single-thread policy is restored even if OpenCV raises.
    """
    import cv2
    import numpy as np
    from .reference import rounded_centers

    ref = np.ascontiguousarray(reference)
    cur = np.ascontiguousarray(current)
    pts = np.asarray(centers, dtype=np.float64)
    indices = np.asarray(rows, dtype=np.int64)
    bounds = np.asarray(response_bounds, dtype=np.int64)
    if ref.ndim != 2 or cur.shape != ref.shape or cur.dtype != ref.dtype:
        raise ValueError("reference/current must have the same 2D shape and dtype")
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(pts)):
        raise ValueError("candidate row index out of range")
    cx, cy = rounded_centers(pts)
    half, sr = geometry.half, geometry.search_range
    results = []
    acquire_single_thread_opencv(cv2)
    try:
        for raw_i in indices:
            i = int(raw_i)
            tx, ty = int(cx[i]), int(cy[i])
            template = ref[ty-half:ty+half+1, tx-half:tx+half+1]
            sx0, sy0 = max(0, tx-half-sr), max(0, ty-half-sr)
            sx1 = min(cur.shape[1], tx+half+sr+1)
            sy1 = min(cur.shape[0], ty+half+sr+1)
            response = cv2.matchTemplate(cur[sy0:sy1, sx0:sx1], template, cv2.TM_CCOEFF_NORMED)
            bx0, _, by0, _ = bounds[i]
            mx, my = int(peak_x[i])-int(bx0), int(peak_y[i])-int(by0)
            rank1_score = float(response[my, mx])
            candidates = [(x+int(bx0), y+int(by0), float(response[y, x]))
                          for x, y in distinct_peaks(response, limit, exclusion_radius)
                          if max(abs(x-mx), abs(y-my)) > exclusion_radius][:limit-1]
            results.append((rank1_score, candidates))
    finally:
        release_single_thread_opencv(cv2)
    return results


def seeded_integer_candidates(current, templates, search_centers, geometry, rows,
                              peak_x, peak_y, response_bounds, *, limit, exclusion_radius):
    """``integer_candidates`` for searches centred away from the template.

    ``templates[i]`` is point i's reference template and ``search_centers[i]``
    the integer centre of its search, the centre of the nominal response used
    by ``match_seeded``. The returned rank-one value and candidate cells
    follow ``integer_candidates`` in those nominal coordinates.
    """
    import cv2
    import numpy as np

    cur = np.ascontiguousarray(current)
    tmpl_all = np.asarray(templates)
    centres = np.asarray(search_centers, dtype=np.int64)
    indices = np.asarray(rows, dtype=np.int64)
    bounds = np.asarray(response_bounds, dtype=np.int64)
    if cur.ndim != 2 or tmpl_all.ndim != 3 or tmpl_all.dtype != cur.dtype:
        raise ValueError("current must be 2D and the templates of its dtype")
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(tmpl_all)):
        raise ValueError("candidate row index out of range")
    half, sr = geometry.half, geometry.search_range
    results = []
    acquire_single_thread_opencv(cv2)
    try:
        for raw_i in indices:
            i = int(raw_i)
            sx, sy = int(centres[i, 0]), int(centres[i, 1])
            sx0, sy0 = max(0, sx-half-sr), max(0, sy-half-sr)
            sx1 = min(cur.shape[1], sx+half+sr+1)
            sy1 = min(cur.shape[0], sy+half+sr+1)
            response = cv2.matchTemplate(cur[sy0:sy1, sx0:sx1],
                                         np.ascontiguousarray(tmpl_all[i]), cv2.TM_CCOEFF_NORMED)
            bx0, _, by0, _ = bounds[i]
            mx, my = int(peak_x[i])-int(bx0), int(peak_y[i])-int(by0)
            rank1_score = float(response[my, mx])
            candidates = [(x+int(bx0), y+int(by0), float(response[y, x]))
                          for x, y in distinct_peaks(response, limit, exclusion_radius)
                          if max(abs(x-mx), abs(y-my)) > exclusion_radius][:limit-1]
            results.append((rank1_score, candidates))
    finally:
        release_single_thread_opencv(cv2)
    return results
