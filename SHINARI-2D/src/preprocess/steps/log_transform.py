"""Natural-log intensity transform with a selectable sign.

The default is ``-ln(max(I/norm, clip_min))``, where ``I`` is input intensity.
For a homogeneous material under a narrow monoenergetic beam, Beer-Lambert
transmission follows ``I/I0 = exp(-mu*t)``. Here ``I0`` is incident intensity,
``mu`` is the linear attenuation coefficient (inverse length), and ``t`` is
the material path length. Without clipping, the negative log of this ratio
equals the dimensionless product ``mu*t``. This transformation alone does
not establish more accurate displacement or strain. NaN and positive infinity
propagate; negative infinity is clipped. Zeros substituted by I0 correction
are also clipped and must not be interpreted as measured intensity ratios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class LogTransformStep(Step):
    """Apply ``out = +/-ln(max(I/norm, clip_min))`` and return float32 data."""

    name: str = "log_transform"
    norm: float = 1.0
    """Positive scalar divisor in the same intensity units as the input.
    Use 1.0 for input already divided by a flat-field image (I0).
    A single divisor does not correct spatially varying illumination."""

    clip_min: float = 1e-6
    """Positive lower limit for the dimensionless ratio ``I/norm``.
    Smaller values, including non-positive inputs, are clamped to this limit."""

    sign: str = "negative"
    """``"negative"`` uses ``-ln(r)``; ``"positive"`` uses ``ln(r)``.
    Here ``r = max(I/norm, clip_min)``; the output sign depends on r relative to 1."""

    # ----------------------------------------------------------

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        if not (np.isfinite(self.norm) and self.norm > 0):
            raise ValueError(
                f"LogTransformStep: norm must be finite and positive (got {self.norm})"
            )
        if not (np.isfinite(self.clip_min) and self.clip_min > 0):
            raise ValueError(
                f"LogTransformStep: clip_min must be finite and positive (got {self.clip_min})"
            )
        if self.sign not in ("negative", "positive"):
            raise ValueError(
                f"LogTransformStep: sign must be 'negative' or 'positive' "
                f"(got {self.sign!r})"
            )

        s = ensure_float32(stack)
        ratio = np.maximum(s / float(self.norm), float(self.clip_min))
        out = np.log(ratio).astype(np.float32, copy=False)
        if self.sign == "negative":
            out = -out
        return out

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "norm": float(self.norm),
            "clip_min": float(self.clip_min),
            "sign": str(self.sign),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LogTransformStep":
        return cls(
            norm=float(d.get("norm", 1.0)),
            clip_min=float(d.get("clip_min", 1e-6)),
            sign=str(d.get("sign", "negative")),
        )
