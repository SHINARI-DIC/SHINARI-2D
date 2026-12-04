"""Spatial Gaussian smoothing of images.

Smoothing can reduce high-frequency noise but also removes fine texture
used for image matching. Choose ``sigma`` according to the image pattern
and the spatial detail that must remain visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import cv2
import numpy as np

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class GaussianBlurStep(Step):
    """Apply a 2D Gaussian blur independently to each frame.

    Accept a 2D image or an (N, H, W) stack and return float32 data.
    """

    name: str = "gaussian_blur"
    sigma: float = 1.0       # Standard deviation in both image axes [px]; must be positive.
    truncate: float = 3.0    # Stored in settings; does not affect filtering.

    # ----------------------------------------------------------

    def _apply_frame(self, frame: np.ndarray) -> np.ndarray:
        # OpenCV selects kernel size from sigma; image edges use BORDER_DEFAULT.
        return cv2.GaussianBlur(frame, (0, 0), float(self.sigma)).astype(
            np.float32, copy=False
        )

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        if self.sigma <= 0:
            raise ValueError(
                f"GaussianBlurStep: sigma must be positive (got {self.sigma}). "
                "To skip filtering, disable the step (enabled: false in JSON)."
            )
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
            "sigma": float(self.sigma),
            "truncate": float(self.truncate),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GaussianBlurStep":
        return cls(
            sigma=float(d.get("sigma", 1.0)),
            truncate=float(d.get("truncate", 3.0)),
        )
