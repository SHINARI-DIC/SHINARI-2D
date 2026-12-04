"""Single-frame temporal spike removal for isolated bright/dark detector flashes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import median_filter

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class TemporalSpikeRemovalStep(Step):
    """Replace isolated 1-frame detector spikes with the spatial median."""

    name: str = "temporal_spike_removal"
    spatial_ksize: int = 3
    base_offset: float = 16.0
    median_divisor: float = 32.0
    polarity: str = "bright"  # "bright" | "dark" | "both"

    def _validate(self) -> None:
        k = int(self.spatial_ksize)
        if k < 3 or k % 2 == 0:
            raise ValueError(
                f"TemporalSpikeRemovalStep: spatial_ksize must be an odd integer >= 3 (got {k})"
            )
        base = float(self.base_offset)
        if not np.isfinite(base) or base < 0.0:
            raise ValueError(
                f"TemporalSpikeRemovalStep: base_offset must be finite >= 0 (got {self.base_offset!r})"
            )
        div = float(self.median_divisor)
        if not np.isfinite(div) or div <= 0.0:
            raise ValueError(
                f"TemporalSpikeRemovalStep: median_divisor must be finite > 0 (got {self.median_divisor!r})"
            )
        if self.polarity not in ("bright", "dark", "both"):
            raise ValueError(
                f"TemporalSpikeRemovalStep: polarity must be 'bright', 'dark', or 'both' (got {self.polarity!r})"
            )

    def is_temporal_window_step(self) -> bool:
        return True

    def max_window_width(self) -> int:
        return 3

    def temporal_reach(self, t: int, n_total: int) -> Tuple[int, int]:
        ti = int(t)
        total = int(n_total)
        if total <= 2 or ti <= 0 or ti >= total - 1:
            return (ti, ti + 1)
        return (ti - 1, ti + 2)

    def _spatial_median(self, cur: np.ndarray) -> np.ndarray:
        k = int(self.spatial_ksize)
        if k in (3, 5):
            return cv2.medianBlur(cur, k).astype(np.float32, copy=False)
        return median_filter(cur, size=k, mode="nearest").astype(np.float32, copy=False)

    def _process_interior_frame(
        self,
        prev: np.ndarray,
        cur: np.ndarray,
        nxt: np.ndarray,
        ctx: Dict[str, Any],
    ) -> np.ndarray:
        c = ensure_float32(cur)
        p = ensure_float32(prev)
        n = ensure_float32(nxt)
        med = self._spatial_median(c)
        # The brightness term only tightens the test in bright areas; a
        # negative median has no brightness, so the term stops at 0 there.
        th = np.float32(self.base_offset) + np.floor(
            np.maximum(med, np.float32(0.0)) / np.float32(self.median_divisor)
        )

        if self.polarity == "bright":
            mask = (c - med > th) & (c - p > th) & (c - n > th)
        elif self.polarity == "dark":
            mask = (med - c > th) & (p - c > th) & (n - c > th)
        else:
            bright_mask = (c - med > th) & (c - p > th) & (c - n > th)
            dark_mask = (med - c > th) & (p - c > th) & (n - c > th)
            mask = bright_mask | dark_mask

        out = np.where(mask, med, c).astype(np.float32, copy=False)
        ctx["center_bright_spike_pixels"] = int(np.count_nonzero(mask))
        ctx["diag_spike_unassessed"] = False
        if ctx.get("collect_diagnostics"):
            ctx["diag_spike_mask"] = mask
        return out

    def apply_temporal_window(
        self,
        frames_by_idx: Mapping[int, np.ndarray],
        t: int,
        n_total: int,
        ctx: Dict[str, Any],
    ) -> np.ndarray:
        self._validate()
        ti = int(t)
        total = int(n_total)
        cur = ensure_float32(frames_by_idx[ti])
        if total <= 2 or ti <= 0 or ti >= total - 1:
            if total <= 1:
                ctx["diag_spike_unassessed"] = True
                ctx["center_bright_spike_pixels"] = None
            else:
                ctx["diag_spike_unassessed"] = False
                ctx["center_bright_spike_pixels"] = 0
            if ctx.get("collect_diagnostics"):
                ctx["diag_spike_mask"] = np.zeros(cur.shape, dtype=bool)
            return cur.astype(np.float32, copy=True)
        return self._process_interior_frame(
            frames_by_idx[ti - 1], cur, frames_by_idx[ti + 1], ctx
        )

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        self._validate()
        s = ensure_float32(stack)
        if s.ndim == 2:
            neighbors: Optional[Sequence[np.ndarray]] = ctx.pop("_temporal_neighbors", None)
            if neighbors is None or len(neighbors) != 2:
                ctx["diag_spike_unassessed"] = True
                ctx["center_bright_spike_pixels"] = None
                if ctx.get("collect_diagnostics"):
                    ctx["diag_spike_mask"] = np.zeros(s.shape, dtype=bool)
                return s
            return self._process_interior_frame(neighbors[0], s, neighbors[1], ctx)

        if s.ndim != 3:
            raise ValueError(f"Unsupported ndim: {s.ndim}")
        total = int(s.shape[0])
        out = np.empty_like(s)
        if total == 0:
            return out
        out[0] = s[0]
        if total > 1:
            out[total - 1] = s[total - 1]
        for t in range(1, total - 1):
            out[t] = self._process_interior_frame(s[t - 1], s[t], s[t + 1], ctx)
        if total <= 2:
            ctx["diag_spike_unassessed"] = total <= 1
            ctx["center_bright_spike_pixels"] = None if total <= 1 else 0
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spatial_ksize": int(self.spatial_ksize),
            "base_offset": float(self.base_offset),
            "median_divisor": float(self.median_divisor),
            "polarity": str(self.polarity),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TemporalSpikeRemovalStep":
        step = cls(
            spatial_ksize=int(d.get("spatial_ksize", 3)),
            base_offset=float(d.get("base_offset", 16.0)),
            median_divisor=float(d.get("median_divisor", 32.0)),
            polarity=str(d.get("polarity", "bright")),
        )
        step._validate()
        return step
