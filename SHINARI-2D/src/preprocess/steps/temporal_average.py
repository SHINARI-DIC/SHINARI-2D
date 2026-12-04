"""Uniform or Gaussian-weighted temporal averaging of image intensities.

For a (T, H, W) stack and ``N = n_frames``, centered windows include indices
``t - (N-1)//2`` through ``t + N//2``; trailing windows include
``t - N + 1`` through ``t``. Both ranges are clipped to the available frames.
Even centered windows include one more following frame than preceding frame.
These window bounds are shared with streaming and ``ComposedSequence``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class TemporalAverageStep(Step):
    """Average image frames over time with uniform or Gaussian weights."""

    name: str = "temporal_average"
    n_frames: int = 3          # Number of frames before clipping at sequence boundaries.
    mode: str = "centered"     # "centered" | "trailing"
    weights: str = "uniform"   # "uniform" | "gaussian"
    sigma_frames: float = 0.5  # Used when weights == "gaussian"

    # ----------------------------------------------------------

    def _validate(self) -> None:
        if self.n_frames < 1:
            raise ValueError(
                f"TemporalAverageStep: n_frames must be at least 1 (got {self.n_frames})"
            )
        if self.mode not in ("centered", "trailing"):
            raise ValueError(
                f"TemporalAverageStep: mode must be 'centered' or 'trailing' "
                f"(got {self.mode!r})"
            )
        if self.weights not in ("uniform", "gaussian"):
            raise ValueError(
                f"TemporalAverageStep: weights must be 'uniform' or 'gaussian' "
                f"(got {self.weights!r})"
            )
        sigma = float(self.sigma_frames)
        if self.weights == "gaussian" and (not np.isfinite(sigma) or sigma <= 0.0):
            raise ValueError(
                f"TemporalAverageStep: sigma_frames must be finite > 0 (got {self.sigma_frames!r})"
            )

    def _window_indices(self, t: int, total: int) -> Tuple[int, int]:
        """Return frame indices ``(start, stop)`` with stop excluded."""
        n = int(self.n_frames)
        if self.mode == "centered":
            half = n // 2
            start = max(0, t - (n - 1) // 2)
            stop = min(total, t + half + 1)
        else:  # trailing
            start = max(0, t - n + 1)
            stop = t + 1
        return start, stop

    def is_temporal_window_step(self) -> bool:
        return True

    def temporal_reach(self, t: int, n_total: int) -> Tuple[int, int]:
        return self._window_indices(int(t), int(n_total))

    def max_window_width(self) -> int:
        return int(self.n_frames)

    def _gaussian_weights(self, start: int, stop: int, center: int) -> np.ndarray:
        offsets = np.arange(start, stop, dtype=np.float64) - float(center)
        raw_w = np.exp(-0.5 * (offsets / float(self.sigma_frames)) ** 2)
        total = float(raw_w.sum())
        return (raw_w / (total if total > 0.0 else 1.0)).astype(np.float32)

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
        start, stop = self._window_indices(ti, total)
        ctx["temporal_first"] = start + 1
        ctx["temporal_last"] = stop

        if self.weights == "gaussian":
            w = self._gaussian_weights(start, stop, ti)
            acc = np.zeros_like(ensure_float32(frames_by_idx[start]), dtype=np.float32)
            for k, idx in enumerate(range(start, stop)):
                acc = acc + ensure_float32(frames_by_idx[idx]) * w[k]
            return acc.astype(np.float32, copy=False)

        # Sum in float32 and divide by the float32 window count.
        first = ensure_float32(frames_by_idx[start])
        acc = first.astype(np.float32, copy=True)
        for idx in range(start + 1, stop):
            acc = acc + ensure_float32(frames_by_idx[idx])
        return (acc / np.float32(max(stop - start, 1))).astype(np.float32, copy=False)

    # ----------------------------------------------------------

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        self._validate()
        s = ensure_float32(stack)

        if s.ndim == 2:
            # Include the current frame as well as all supplied neighbors.
            neighbors: Optional[List[np.ndarray]] = ctx.pop("_temporal_neighbors", None)
            if neighbors is None or len(neighbors) == 0:
                return s
            arr = np.stack(
                [ensure_float32(n) for n in neighbors] + [s], axis=0
            )
            return arr.mean(axis=0).astype(np.float32, copy=False)

        if s.ndim != 3:
            raise ValueError(f"Unsupported ndim: {s.ndim}")

        total = int(s.shape[0])
        out = np.empty_like(s)
        if self.weights == "gaussian":
            for t in range(total):
                start, stop = self._window_indices(t, total)
                w = self._gaussian_weights(start, stop, t)
                acc = np.zeros_like(s[0], dtype=np.float32)
                for k, idx in enumerate(range(start, stop)):
                    acc = acc + s[idx] * w[k]
                out[t] = acc
            return out

        # Limit nonfinite values to windows containing them. Cumulative sums
        # would otherwise contaminate all later windows.
        if not np.isfinite(s).all():
            with np.errstate(invalid="ignore"):
                for t in range(total):
                    start, stop = self._window_indices(t, total)
                    out[t] = s[start:stop].mean(axis=0)
            return out
        # Obtain window totals from float64 cumulative sums; output stays float32.
        cum = np.zeros((total + 1, s.shape[1], s.shape[2]), dtype=np.float64)
        np.cumsum(s, axis=0, dtype=np.float64, out=cum[1:])
        for t in range(total):
            start, stop = self._window_indices(t, total)
            count = max(stop - start, 1)
            out[t] = ((cum[stop] - cum[start]) / count).astype(
                np.float32, copy=False
            )
        return out

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "n_frames": int(self.n_frames),
            "mode": str(self.mode),
            "weights": str(self.weights),
        }
        # Omit sigma_frames when uniform so existing preset/cache hashes stay unchanged.
        if self.weights == "gaussian":
            d["sigma_frames"] = float(self.sigma_frames)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TemporalAverageStep":
        step = cls(
            n_frames=int(d.get("n_frames", 3)),
            mode=str(d.get("mode", "centered")),
            weights=str(d.get("weights", "uniform")),
            sigma_frames=float(d.get("sigma_frames", 0.5)),
        )
        step._validate()
        return step
