"""OpenCV CPU matching for zero-mean normalized cross-correlation (ZNCC)."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np

from .contracts import CompactZNCCResult, ZNCCGeometry
from .opencv_policy import (
    acquire_single_thread_opencv,
    release_single_thread_opencv,
)
from .reference import matchable_mask_and_bounds, rounded_centers


class OpenCVCPUZNCCMatcher:
    """Match fixed-reference subsets with OpenCV's TM_CCOEFF_NORMED.

    Reference templates must lie inside the image; search patches are clipped
    at image edges. Input images keep their uint8 or float32 dtype.
    A persistent thread pool batches subset work, with serial processing for
    small batches. Use as a context manager or call ``close()`` when finished.
    valid reports template/search geometry; match reliability requires score
    and other checks separately.
    """

    def __init__(
        self,
        reference: np.ndarray,
        centers: np.ndarray,
        geometry: ZNCCGeometry,
        *,
        n_workers: int = 0,
        track_outside_max: bool = False,
    ) -> None:
        """Copy a finite 2D reference image and N centers in (x, y) order.

        Centers have shape ``(N, 2)`` and are rounded to integer pixels.
        A non-positive ``n_workers`` selects an automatic worker count.
        """
        import cv2

        self._cv2 = cv2
        self._cv_thread_policy_acquired = False
        self.reference = np.array(reference, copy=True, order="C")
        if self.reference.ndim != 2:
            raise ValueError("reference must be a 2D grayscale array")
        if self.reference.dtype not in (np.uint8, np.float32):
            raise ValueError("reference dtype must be uint8 or float32")
        if not np.all(np.isfinite(self.reference)):
            raise ValueError("reference must contain only finite values")
        self.centers = np.array(centers, dtype=np.float64, copy=True, order="C")
        if self.centers.ndim != 2 or self.centers.shape[1] != 2:
            raise ValueError("centers must have shape (N, 2)")
        if not np.all(np.isfinite(self.centers)):
            raise ValueError("centers must be finite")
        self.reference.flags.writeable = False
        self.centers.flags.writeable = False
        self.geometry = geometry
        if not isinstance(track_outside_max, bool):
            raise ValueError("track_outside_max must be a bool")
        self.track_outside_max = track_outside_max
        self.valid, self.response_bounds = matchable_mask_and_bounds(
            self.reference.shape, self.centers, geometry
        )
        self.cx, self.cy = rounded_centers(self.centers)
        if n_workers <= 0:
            n_workers = min(16, max(1, int((os.cpu_count() or 1) * 0.75)))
        self.n_workers = max(1, int(n_workers))
        # The subset pool supplies parallelism; disable OpenCV's nested pool.
        # The shared policy restores the prior setting after its last user exits.
        acquire_single_thread_opencv(self._cv2)
        self._cv_thread_policy_acquired = True
        self._closed = False
        self._executor = None
        try:
            if self.n_workers > 1:
                self._executor = ThreadPoolExecutor(max_workers=self.n_workers)
        except Exception:
            release_single_thread_opencv(self._cv2)
            self._cv_thread_policy_acquired = False
            self._closed = True
            raise

    def close(self) -> None:
        """Release the thread pool and shared OpenCV thread setting once."""
        if not self._closed:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
            if self._cv_thread_policy_acquired:
                release_single_thread_opencv(self._cv2)
                self._cv_thread_policy_acquired = False
            self._closed = True

    def __enter__(self) -> "OpenCVCPUZNCCMatcher":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def match(self, current: np.ndarray, *, return_maps: bool = False) -> CompactZNCCResult:
        """Return integer correlation peaks for a same-shape, same-dtype image.

        Output layout and invalid-row markers follow ``CompactZNCCResult``.
        Optional response maps use NaN outside clipped search bounds.
        ``kernel_ms`` measures scheduling, OpenCV matching and result assembly;
        input checks and construction of the result container are excluded.
        """
        if self._closed:
            raise RuntimeError("matcher is closed")
        cur = np.ascontiguousarray(current)
        if cur.shape != self.reference.shape or cur.ndim != 2:
            raise ValueError("current must match the 2D reference shape")
        if cur.dtype != self.reference.dtype:
            raise ValueError("current dtype must match reference dtype")
        if not np.all(np.isfinite(cur)):
            raise ValueError("current must contain only finite values")
        n = len(self.centers)
        m = self.geometry.response_size
        ss = self.geometry.subset_size
        half = self.geometry.half
        sr = self.geometry.search_range
        indices = np.flatnonzero(self.valid)
        peak_x = np.full(n, -1, dtype=np.int32)
        peak_y = np.full(n, -1, dtype=np.int32)
        score = np.full(n, np.nan, dtype=np.float32)
        cross = np.full((n, 5), np.nan, dtype=np.float32)
        maps = np.full((n, m, m), np.nan, dtype=np.float32) if return_maps else None
        outside_max = np.full(n, np.nan, dtype=np.float32) if self.track_outside_max else None

        def one(raw_i: np.integer) -> tuple[int, int, int, float, np.ndarray, np.ndarray | None]:
            i = int(raw_i)
            tx, ty = int(self.cx[i]), int(self.cy[i])
            tmpl = self.reference[ty-half:ty+half+1, tx-half:tx+half+1]
            theoretical_x0 = tx - half - sr
            theoretical_y0 = ty - half - sr
            sx0 = max(0, theoretical_x0)
            sy0 = max(0, theoretical_y0)
            sx1 = min(cur.shape[1], tx + half + sr + 1)
            sy1 = min(cur.shape[0], ty + half + sr + 1)
            patch = cur[sy0:sy1, sx0:sx1]
            response = self._cv2.matchTemplate(
                patch, tmpl, self._cv2.TM_CCOEFF_NORMED
            )
            _, max_val, _, max_loc = self._cv2.minMaxLoc(response)
            local_px, local_py = int(max_loc[0]), int(max_loc[1])
            px = local_px + (sx0 - theoretical_x0)
            py = local_py + (sy0 - theoretical_y0)
            local_w, local_h = response.shape[1], response.shape[0]
            xm = max(0, local_px - 1)
            xp = min(local_w - 1, local_px + 1)
            ym = max(0, local_py - 1)
            yp = min(local_h - 1, local_py + 1)
            neighborhood = np.asarray([
                response[local_py, local_px], response[local_py, xm], response[local_py, xp],
                response[ym, local_px], response[yp, local_px],
            ], dtype=np.float32)
            if outside_max is not None:
                masked = response.copy()
                masked[max(0, local_py - 3):local_py + 4,
                       max(0, local_px - 3):local_px + 4] = -np.inf
                finite = np.isfinite(masked)
                outside_max[i] = masked[finite].max() if np.any(finite) else -np.inf
            return i, px, py, float(max_val), neighborhood, response if return_maps else None

        t0 = time.perf_counter()
        if self._executor is None or len(indices) < 32:
            rows = map(one, indices)
        else:
            n_chunks = min(len(indices), self.n_workers * 4)
            chunks = [chunk for chunk in np.array_split(indices, n_chunks) if chunk.size]

            def many(chunk: np.ndarray) -> list[tuple[int, int, int, float, np.ndarray, np.ndarray | None]]:
                return [one(raw_i) for raw_i in chunk]

            assert self._executor is not None
            chunk_rows: Iterable[list[tuple[int, int, int, float, np.ndarray, np.ndarray | None]]]
            chunk_rows = self._executor.map(many, chunks)
            rows = (row for group in chunk_rows for row in group)
        for i, px, py, max_val, neighborhood, response in rows:
            peak_x[i] = px
            peak_y[i] = py
            score[i] = max_val
            cross[i] = neighborhood
            if maps is not None and response is not None:
                x0, x1, y0, y1 = self.response_bounds[i]
                maps[i, y0:y1, x0:x1] = response
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CompactZNCCResult(
            peak_x=peak_x,
            peak_y=peak_y,
            score=score,
            cross=cross,
            valid=self.valid.copy(),
            # Configured pool size; small batches may run serially.
            actual_device=f"opencv-cpu:{self.n_workers}-threads",
            # One subset per OpenCV call, regardless of executor grouping.
            chunk_size=1,
            kernel_ms=elapsed_ms,
            response_maps=maps,
            response_bounds=self.response_bounds.copy(),
            outside_max=outside_max,
            algorithm="opencv-matchTemplate",
        )
