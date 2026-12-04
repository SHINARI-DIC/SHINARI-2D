"""Local contrast enhancement with CLAHE (contrast-limited adaptive histogram equalization).

CLAHE can reveal local texture, but may amplify noise or alter features used
for image matching. Compare DIC results with and without this processing.
The DIC engine's separate ``preprocess_clahe`` option uses different input
handling and clip-limit scaling.

The method is from Zuiderveld (1994),
https://doi.org/10.1016/b978-0-12-336156-1.50061-6, and is computed by OpenCV.

Quantization and contrast limiting
----------------------------------
OpenCV CLAHE accepts unsigned 8-bit or 16-bit grayscale images. This step
normalizes floating-point intensities over ``[lo, hi]``, clips to that range,
and rounds to ``N_LEVELS`` (1024) input levels. Multiplying by ``_STRIDE`` (64)
places these levels at 0, 64, ..., 65472 in a uint16 image. The input-level
spacing is ``(hi - lo) / (N_LEVELS - 1)``. OpenCV's output is scaled from
0..65535 back to ``[lo, hi]`` as float32; the 16-bit output does not restore
intensity differences lost during input quantization.

With OpenCV's default 16-bit histogram of 65536 bins, passing
``clipLimit=clip_limit * _STRIDE`` gives a per-bin count threshold of
``max(1, int(clip_limit * A / N_LEVELS))``, where ``A`` is the tile area in
pixels, including any border padding. The threshold can remain unchanged
for a range of clip_limit values because it is an integer. Spreading the
input levels across the uint16 range also distributes them across the
histogram used to redistribute clipped counts. The parameter scale is
specific to this encoding; values are not interchangeable with other
implementations. See OpenCV's CLAHE implementation:
https://github.com/opencv/opencv/blob/4.13.0/modules/imgproc/src/clahe.cpp

Range shared by the input frames
-------------------------------
A non-None ``ctx["clahe_range"]`` takes priority for both 2D and 3D inputs.
Otherwise, the range comes from the supplied array: one frame for 2D, the
whole stack for 3D. Nonfinite image intensities are rejected, including when
a common range is supplied. A nonfinite, reversed, or constant range skips enhancement.
``ProcessingPipeline.measure_clahe_range()`` estimates the range before the
first enabled CLAHE step from at most ``RANGE_SAMPLE_FRAMES`` (32) evenly
spaced frames, after enabled preceding steps except display-range adjustment.

A common range keeps input quantization consistent across frames. CLAHE
still computes image-dependent local histograms, so equal input intensities
need not produce equal output intensities across frames or image locations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import cv2
import numpy as np

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class CLAHEStep(Step):
    """Apply CLAHE (local contrast enhancement) to each frame."""

    name: str = "clahe"
    clip_limit: float = 2.0   # Relative histogram clip factor; tune on the input.
    tile_grid: int = 8        # Number of tiles along each image axis.

    # Distinct input levels before uint16 encoding, not output precision.
    N_LEVELS: ClassVar[int] = 1024
    _STRIDE: ClassVar[int] = 65536 // N_LEVELS  # = 64

    # Maximum frames sampled by measure_clahe_range for the common range.
    RANGE_SAMPLE_FRAMES: ClassVar[int] = 32

    # ----------------------------------------------------------

    def _resolve_range(
        self, s: np.ndarray, ctx: Dict[str, Any]
    ) -> Optional[Tuple[float, float]]:
        """Use context limits or input extrema; return None if the range is invalid."""
        rng = ctx.get("clahe_range")
        if rng is not None:
            lo, hi = float(rng[0]), float(rng[1])
        else:
            lo, hi = float(s.min()), float(s.max())
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            return None
        return lo, hi

    def _apply_frame(self, frame: np.ndarray, lo: float, hi: float) -> np.ndarray:
        # Encode N_LEVELS rounded values separated by _STRIDE in uint16.
        norm = np.clip((frame - lo) * (1.0 / (hi - lo)), 0.0, 1.0)
        comb = np.round(norm * float(self.N_LEVELS - 1)) * float(self._STRIDE)
        u16 = comb.astype(np.uint16)
        clahe = cv2.createCLAHE(
            clipLimit=float(self.clip_limit) * float(self._STRIDE),
            tileGridSize=(int(self.tile_grid), int(self.tile_grid)),
        )
        eq = clahe.apply(u16)
        # Rescale the equalized output to the input range as float32.
        out = eq.astype(np.float32)
        out *= np.float32((hi - lo) / 65535.0)
        out += np.float32(lo)
        return out

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        if not (np.isfinite(self.clip_limit) and self.clip_limit > 0):
            raise ValueError(
                f"CLAHEStep: clip_limit must be finite and positive (got {self.clip_limit}). "
                "To skip CLAHE, disable the step (enabled: false in JSON)."
            )
        if int(self.tile_grid) < 1:
            raise ValueError(
                f"CLAHEStep: tile_grid must be at least 1 (got {self.tile_grid})"
            )
        s = ensure_float32(stack)
        if not np.isfinite(s).all():
            raise ValueError("CLAHE requires finite image intensities")
        if s.ndim == 2:
            rng = self._resolve_range(s, ctx)
            if rng is None:
                return s
            return self._apply_frame(s, rng[0], rng[1])
        if s.ndim == 3:
            rng = self._resolve_range(s, ctx)
            if rng is None:
                return s
            lo, hi = rng
            out = np.empty_like(s)
            for i in range(s.shape[0]):
                out[i] = self._apply_frame(s[i], lo, hi)
            return out
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_limit": float(self.clip_limit),
            "tile_grid": int(self.tile_grid),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CLAHEStep":
        return cls(
            clip_limit=float(d.get("clip_limit", 2.0)),
            tile_grid=int(d.get("tile_grid", 8)),
        )
