"""Spatial self-background removal and band-pass filtering for OD speckle extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import cv2
import numpy as np

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class SpatialSelfBackgroundStep(Step):
    """Subtract spatial low-frequency illumination/thickness background from each frame."""

    name: str = "spatial_self_background"
    mode: str = "subtract_2d_then_smooth_2d"  # "subtract_2d_then_smooth_2d" | "smooth_2d_then_subtract_x1d"
    bg_sigma: float = 48.0
    bg_ksize: int = 0  # 0 = automatic width from bg_sigma (see auto_ksize)
    smooth_sigma: float = 0.0  # 0 = no smoothing (default since 1.28.2)
    smooth_ksize: int = 0  # 0 = automatic width from smooth_sigma
    border_mode: str = "reflect101"

    def _validate(self) -> None:
        if self.mode not in ("subtract_2d_then_smooth_2d", "smooth_2d_then_subtract_x1d"):
            raise ValueError(f"SpatialSelfBackgroundStep: invalid mode {self.mode!r}")
        if self.border_mode != "reflect101":
            raise ValueError(
                f"SpatialSelfBackgroundStep: border_mode must be 'reflect101' (got {self.border_mode!r})"
            )
        bg_sigma = float(self.bg_sigma)
        if not np.isfinite(bg_sigma) or bg_sigma <= 0.0:
            raise ValueError(f"SpatialSelfBackgroundStep: bg_sigma must be finite > 0 (got {bg_sigma!r})")
        smooth_sigma = float(self.smooth_sigma)
        if not np.isfinite(smooth_sigma) or smooth_sigma < 0.0:
            raise ValueError(
                f"SpatialSelfBackgroundStep: smooth_sigma must be finite >= 0 (got {smooth_sigma!r})"
            )
        for attr in ("bg_ksize", "smooth_ksize"):
            k = int(getattr(self, attr))
            if k != 0 and (k < 1 or k % 2 == 0):
                raise ValueError(
                    f"SpatialSelfBackgroundStep: {attr} must be 0 or a positive odd integer (got {k})"
                )

    def auto_ksize(self, kind: str) -> int:
        """Return the kernel width used when the configured width is 0 (automatic).

        ``kind`` is ``"bg"`` or ``"smooth"``. The 2D blurs follow OpenCV's
        float rule ``round(8 sigma + 1) | 1``; the horizontal-only background
        uses ``2 round(4 sigma) + 1``. Returns 0 for smoothing with sigma 0
        (no smoothing). Display only; the computation lets OpenCV derive it.
        """
        if kind == "bg":
            sigma = float(self.bg_sigma)
            if self.mode == "smooth_2d_then_subtract_x1d":
                return max(1, int(2 * round(4.0 * sigma) + 1))
            return int(round(sigma * 8.0 + 1.0)) | 1
        if kind == "smooth":
            sigma = float(self.smooth_sigma)
            if sigma <= 0.0:
                return 0
            return int(round(sigma * 8.0 + 1.0)) | 1
        raise ValueError(f"SpatialSelfBackgroundStep.auto_ksize: unknown kind {kind!r}")

    def _apply_one(self, frame: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        f = ensure_float32(frame)
        bk = int(self.bg_ksize)
        sk = int(self.smooth_ksize)
        btype = cv2.BORDER_REFLECT_101

        # smooth_sigma 0 means no smoothing, whatever smooth_ksize says.
        smooth = float(self.smooth_sigma) > 0.0
        if self.mode == "subtract_2d_then_smooth_2d":
            bg = cv2.GaussianBlur(
                f, (bk, bk),
                sigmaX=float(self.bg_sigma), sigmaY=float(self.bg_sigma),
                borderType=btype,
            )
            diff = cv2.subtract(f, bg)
            if smooth:
                out = cv2.GaussianBlur(
                    diff, (sk, sk),
                    sigmaX=float(self.smooth_sigma), sigmaY=float(self.smooth_sigma),
                    borderType=btype,
                )
            else:
                out = diff
        else:  # "smooth_2d_then_subtract_x1d"
            if smooth:
                a = cv2.GaussianBlur(
                    f, (sk, sk),
                    sigmaX=float(self.smooth_sigma), sigmaY=float(self.smooth_sigma),
                    borderType=btype,
                )
            else:
                a = f
            eff_kx = bk if bk > 0 else int(2 * round(4.0 * float(self.bg_sigma)) + 1)
            if eff_kx < 1:
                eff_kx = 1
            kx = cv2.getGaussianKernel(eff_kx, float(self.bg_sigma), cv2.CV_32F)
            ky = np.ones((1, 1), dtype=np.float32)
            bg = cv2.sepFilter2D(a, cv2.CV_32F, kx, ky, borderType=btype)
            out = np.subtract(a, bg).astype(np.float32, copy=False)

        if ctx.get("collect_diagnostics"):
            ctx["diag_removed_background"] = np.asarray(bg, dtype=np.float32)
        return np.asarray(out, dtype=np.float32)

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        self._validate()
        s = ensure_float32(stack)
        if s.ndim == 2:
            return self._apply_one(s, ctx)
        if s.ndim == 3:
            out = np.empty_like(s)
            for t in range(int(s.shape[0])):
                out[t] = self._apply_one(s[t], ctx)
            return out
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": str(self.mode),
            "bg_sigma": float(self.bg_sigma),
            "bg_ksize": int(self.bg_ksize),
            "smooth_sigma": float(self.smooth_sigma),
            "smooth_ksize": int(self.smooth_ksize),
            "border_mode": str(self.border_mode),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SpatialSelfBackgroundStep":
        step = cls(
            mode=str(d.get("mode", "subtract_2d_then_smooth_2d")),
            bg_sigma=float(d.get("bg_sigma", 48.0)),
            bg_ksize=int(d.get("bg_ksize", 0)),
            smooth_sigma=float(d.get("smooth_sigma", 0.0)),
            smooth_ksize=int(d.get("smooth_ksize", 0)),
            border_mode=str(d.get("border_mode", "reflect101")),
        )
        step._validate()
        return step
