"""Bounded, reusable pixel workspaces for the existing CPU heatmap renderer.

Only raster arithmetic lives here. DIC values, geometry, color ranges and the
polygon painter order remain the caller's responsibility. The float32 blend
preserves the fixed/cell renderer's truncation; the rounded blend preserves
the smooth-follow renderer's existing OpenCV rounding.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import cv2
import numpy as np


DEFAULT_SCRATCH_BYTES = 16 * 1024 * 1024


class OverlayCompositor:
    """Retain at most ``max_scratch_bytes`` of pixel arithmetic workspace.

The workspace is independent of the series display-value cache: it holds no
frames or result references and is a small, fixed per-renderer allowance.
Float32 blending and LUT work are tiled, even for images wider than the budget.
The rounded OpenCV operation retains its original full-ROI call shape: changing
the width can change SIMD/tail rounding. If its output exceeds the budget, that
one output is transient (as in the old renderer), rather than retained scratch.
``colorize`` returns its own BGR image; no returned value aliases this scratch.
Calls are serialized, so an export using the same instance cannot overwrite a
GUI call's intermediate pixels. No thread or worker is started here.

Blend inputs are uint8 BGR images. Foreground and destination may be the same
view, but partially overlapping views are not supported; the normal renderer
uses independent foreground and background images. Masks have one bool per
pixel. All methods modify only their documented destination.
    """

    def __init__(self, max_scratch_bytes: int = DEFAULT_SCRATCH_BYTES) -> None:
        if isinstance(max_scratch_bytes, bool) or int(max_scratch_bytes) < 24:
            raise ValueError("pixel workspace must hold at least one BGR float pair")
        self.max_scratch_bytes = int(max_scratch_bytes)
        self._scratch = np.empty(0, dtype=np.uint8)
        self._lock = threading.Lock()

    @property
    def scratch_bytes(self) -> int:
        """Currently retained scratch; never exceeds the configured limit."""
        return int(self._scratch.nbytes)

    def clear(self) -> None:
        """Release retained scratch after an image/project is no longer used."""
        with self._lock:
            self._scratch = np.empty(0, dtype=np.uint8)

    def _buffer(self, size: int) -> np.ndarray:
        if self._scratch.size < size:
            self._scratch = np.empty(size, dtype=np.uint8)
        return self._scratch[:size]

    def _tiles(self, height: int, width: int, bytes_per_pixel: int
               ) -> Iterator[tuple[slice, slice, int, int]]:
        if not height or not width:
            return
        pixels = self.max_scratch_bytes // bytes_per_pixel
        tile_width = min(width, pixels)
        tile_height = max(1, pixels // tile_width)
        for y in range(0, height, tile_height):
            h = min(tile_height, height - y)
            for x in range(0, width, tile_width):
                w = min(tile_width, width - x)
                yield slice(y, y + h), slice(x, x + w), h, w

    @staticmethod
    def _check_blend(destination: np.ndarray, foreground: np.ndarray,
                     mask: np.ndarray | None) -> None:
        if (destination.dtype != np.uint8 or foreground.dtype != np.uint8
                or destination.ndim != 3 or destination.shape[-1] != 3
                or destination.shape != foreground.shape):
            raise ValueError("blend requires equal-shaped uint8 BGR arrays")
        if mask is not None and (mask.dtype != np.bool_
                                 or mask.shape != destination.shape[:2]):
            raise ValueError("blend mask must be a matching boolean pixel array")
        same_view = (destination.ctypes.data == foreground.ctypes.data
                     and destination.strides == foreground.strides)
        if not same_view and np.shares_memory(destination, foreground):
            raise ValueError("partially overlapping blend inputs are unsupported")

    def blend_float32(self, destination: np.ndarray, foreground: np.ndarray,
                      alpha: float, mask: np.ndarray | None = None) -> None:
        """Truncate ``f32(fg*alpha) + f32(bg*(1-alpha))`` exactly as before.

Masking uses a direct strided write instead of gathering the selected pixels
into two temporary arrays. Both products are completed before any destination
pixel is overwritten, including when foreground is the destination itself.
        """
        self._check_blend(destination, foreground, mask)
        with self._lock:
            for ys, xs, h, w in self._tiles(*destination.shape[:2], 24):
                buffers = self._buffer(h * w * 24).view(np.float32).reshape(2, h, w, 3)
                fg, bg = buffers[0], buffers[1]
                target = destination[ys, xs]
                np.multiply(foreground[ys, xs], np.float32(alpha), out=fg, dtype=np.float32)
                np.multiply(target, np.float32(1 - alpha), out=bg, dtype=np.float32)
                np.add(fg, bg, out=fg)
                if mask is None:
                    np.copyto(target, fg, casting="unsafe")
                else:
                    np.copyto(target, fg, casting="unsafe", where=mask[ys, xs, None])

    def blend_rounded(self, destination: np.ndarray, foreground: np.ndarray,
                      alpha: float, mask: np.ndarray | None = None) -> None:
        """Keep smooth-follow's existing ``cv2.addWeighted`` rounding."""
        self._check_blend(destination, foreground, mask)
        if not destination.size:
            return
        with self._lock:
            if destination.nbytes <= self.max_scratch_bytes:
                blended = self._buffer(destination.nbytes).reshape(destination.shape)
            else:
                blended = np.empty(destination.shape, dtype=np.uint8)
            cv2.addWeighted(foreground, alpha, destination, 1 - alpha, 0, dst=blended)
            if mask is None:
                np.copyto(destination, blended)
            else:
                np.copyto(destination, blended, where=mask[..., None])

    def colorize(self, indices: np.ndarray, lut: np.ndarray) -> np.ndarray:
        """Return the exact 256-entry BGR lookup using OpenCV's compiled LUT."""
        if indices.dtype != np.uint8 or indices.ndim != 2:
            raise ValueError("color indices must be a uint8 pixel matrix")
        table = np.asarray(lut, dtype=np.uint8).reshape(256, 1, 3)
        table = np.ascontiguousarray(table)
        colored = np.empty((*indices.shape, 3), dtype=np.uint8)
        with self._lock:
            for ys, xs, h, w in self._tiles(*indices.shape, 3):
                tripled = self._buffer(h * w * 3).reshape(h, w, 3)
                np.copyto(tripled, indices[ys, xs, None])
                cv2.LUT(tripled, table, dst=colored[ys, xs])
        return colored
