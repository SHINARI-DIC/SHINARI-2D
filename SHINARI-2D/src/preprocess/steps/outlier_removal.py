"""Replace selected pixel intensities with a local median.

The square neighborhood has side length ``2 * radius + 1`` pixels.
``threshold`` is a difference in the same intensity units as the input.
The default 0.10 is suitable only when that difference is meaningful on the
input scale; rescale it when intensities are scaled, such as from 0..1 to 0..255.
Select pixels according to ``which`` and replace them with the median:

- ``Bright``: ``image - median > threshold``.
- ``Dark``: ``median - image > threshold``.
- ``Both``: ``abs(image - median) > threshold``.

A frame (H, W) or sequence (T, H, W) is converted to float32; each frame is
processed independently. This rule can also replace genuine image features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import cv2
import numpy as np
from scipy.ndimage import median_filter

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class OutlierRemovalStep(Step):
    """Local-median-based outlier removal."""

    name: str = "outlier_removal"
    radius: int = 2
    threshold: float = 0.10
    which: str = "Bright"  # "Bright" | "Dark" | "Both"

    # ----------------------------------------------------------

    @staticmethod
    def _median_filter(frame: np.ndarray, size: int) -> np.ndarray:
        """Apply a median filter, selecting the implementation by size and dtype.

        OpenCV handles float32 input with a 3 x 3 or 5 x 5 window. Other
        inputs use SciPy. Both paths extend the image by repeating edge
        pixel values.
        """
        if size in (3, 5) and frame.dtype == np.float32:
            return cv2.medianBlur(frame, size)
        return median_filter(frame, size=size, mode="nearest")

    def _apply_frame(self, frame: np.ndarray) -> np.ndarray:
        size = 2 * int(self.radius) + 1
        med = self._median_filter(frame, size)
        if self.which == "Bright":
            mask = (frame - med) > self.threshold
        elif self.which == "Dark":
            mask = (med - frame) > self.threshold
        elif self.which == "Both":
            mask = np.abs(frame - med) > self.threshold
        else:
            raise ValueError(f"OutlierRemovalStep: unknown which={self.which!r}")
        return np.where(mask, med, frame).astype(np.float32, copy=False)

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        s = ensure_float32(stack)
        if s.ndim == 2:
            return self._apply_frame(s)
        if s.ndim == 3:
            out = np.empty_like(s)
            for i in range(s.shape[0]):
                out[i] = self._apply_frame(s[i])
            return out
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "radius": int(self.radius),
            "threshold": float(self.threshold),
            "which": str(self.which),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OutlierRemovalStep":
        return cls(
            radius=int(d.get("radius", 2)),
            threshold=float(d.get("threshold", 0.10)),
            which=str(d.get("which", "Bright")),
        )
