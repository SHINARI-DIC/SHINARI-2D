"""Display intensity limits for brightness/contrast (BC) adjustment.

BCAdjustStep measures the minimum and maximum in a rectangular region of
interest (ROI) and records ``ctx["bc_min"]`` and ``ctx["bc_max"]``. It returns
the input as float32 without rescaling intensities; this conversion can round
values. Preview and AVI export use the separate ``apply_bc_to_uint8`` helper
to clip and rescale the display range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from src.preprocess.steps.base import (
    ReferenceImageOutOfRangeError,
    RoiOutsideImageError,
    Step,
    ensure_float32,
)


@dataclass
class BCAdjustStep(Step):
    """Measure finite min/max within the ROI; reject a region with no finite pixels."""

    name: str = "bc_adjust"
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    ref_slice: int = 0  # zero-based image index

    # ----------------------------------------------------------

    def _resolve_roi(self, ref_frame: np.ndarray) -> tuple[int, int, int, int]:
        """Resolve the ROI in pixels and return ``(x, y, width, height)``.

        Non-positive width or height extends from the corner to that image
        edge. A negative corner raises ``ValueError``; an empty region or
        one extending beyond ``ref_frame`` raises :class:`RoiOutsideImageError`.
        """
        h, w = int(ref_frame.shape[-2]), int(ref_frame.shape[-1])
        x = int(self.roi_x)
        y = int(self.roi_y)
        rw = int(self.roi_width) if self.roi_width > 0 else (w - max(0, x))
        rh = int(self.roi_height) if self.roi_height > 0 else (h - max(0, y))

        if x < 0 or y < 0:
            raise ValueError(
                f"BCAdjustStep: ROI coordinates must be nonnegative (x={x}, y={y})"
            )
        # Reject an empty region or a region extending beyond the image.
        if rw <= 0 or rh <= 0 or x + rw > w or y + rh > h:
            raise RoiOutsideImageError(
                "BCAdjustStep: ROI extends beyond the image "
                f"(ROI=(x={x}, y={y}, w={rw}, h={rh}), frame={w}x{h})",
                step_name=self.name,
            )
        return x, y, rw, rh

    def _measure(self, ref_frame: np.ndarray) -> tuple[float, float]:
        x, y, rw, rh = self._resolve_roi(ref_frame)
        roi = ref_frame[y:y + rh, x:x + rw]
        finite = roi[np.isfinite(roi)]
        if finite.size == 0:
            raise ValueError("Display range ROI has no finite intensities")
        return float(np.min(finite)), float(np.max(finite))

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        """Return float32 input and record display limits in ``ctx``.

        Reuse both existing limits unless ``ref_slice_data`` is supplied.
        Otherwise measure that 2D reference, or select a stack frame using
        ``ctx["ref_slice"]`` (defaulting to ``self.ref_slice``). For 2D input
        without a reference, measure the input frame. When the limits coincide,
        add 1e-6 to the upper limit.
        """
        s = ensure_float32(stack)

        if (
            "bc_min" in ctx
            and "bc_max" in ctx
            and "ref_slice_data" not in ctx
        ):
            return s

        # An explicit reference image takes precedence over the stack index.
        if "ref_slice_data" in ctx:
            ref = ensure_float32(np.asarray(ctx["ref_slice_data"]))
            if ref.ndim != 2:
                raise ValueError("ctx['ref_slice_data'] must be a 2D frame.")
        elif s.ndim == 3:
            idx = int(ctx.get("ref_slice", self.ref_slice))
            if idx >= s.shape[0]:
                raise ReferenceImageOutOfRangeError(
                    f"BCAdjustStep: ref_slice={idx} out of range [0, {s.shape[0]})",
                    ref_slice=idx,
                    n_frames=s.shape[0],
                )
            if idx < 0:
                raise ValueError(
                    f"BCAdjustStep: ref_slice={idx} out of range [0, {s.shape[0]})"
                )
            ref = s[idx]
        else:
            ref = s  # Measure the input frame when no separate reference is supplied.

        bc_min, bc_max = self._measure(ref)
        if bc_max <= bc_min:
            bc_max = bc_min + 1e-6
        ctx["bc_min"] = bc_min
        ctx["bc_max"] = bc_max
        # Return float32 input without display-range scaling.
        return s

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roi_x": int(self.roi_x),
            "roi_y": int(self.roi_y),
            "roi_width": int(self.roi_width),
            "roi_height": int(self.roi_height),
            "ref_slice": int(self.ref_slice),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BCAdjustStep":
        return cls(
            roi_x=int(d.get("roi_x", 0)),
            roi_y=int(d.get("roi_y", 0)),
            roi_width=int(d.get("roi_width", 0)),
            roi_height=int(d.get("roi_height", 0)),
            ref_slice=int(d.get("ref_slice", 0)),
        )


# ----------------------------------------------------------
# Shared utilities
# ----------------------------------------------------------

def apply_bc_to_uint8(
    arr: np.ndarray, bc_min: float, bc_max: float
) -> np.ndarray:
    """Clip and linearly scale the supplied display range to 0-255 uint8.

    Convert input to float32 first. If ``bc_max <= bc_min``, use
    ``bc_min + 1e-6`` as the upper limit.
    """
    if bc_max <= bc_min:
        bc_max = bc_min + 1e-6
    a = ensure_float32(arr)
    norm = np.clip((a - bc_min) / (bc_max - bc_min), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)
