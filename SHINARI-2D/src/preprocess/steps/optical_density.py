"""Optical density step: OD = ln(B) - ln(max(I, sample_floor))."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.preprocess.background_loader import (
    LoadedBackground,
    check_background_shape,
    load_background_snapshot,
)
from src.preprocess.steps.base import Step, ensure_float32


@dataclass
class OpticalDensityStep(Step):
    """Compute signed optical density relative to a positive background frame or folder."""

    name: str = "optical_density"
    bg_path: str = ""
    bg_start_1based: int = 1
    bg_end_1based: int = 0
    bg_step: int = 1
    sample_floor: float = 1.0

    _cached: Optional[LoadedBackground] = field(default=None, init=False, repr=False)
    _cached_key: Optional[Tuple[str, int, int, int]] = field(default=None, init=False, repr=False)
    _cached_log_bg: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def _validate(self) -> None:
        if int(self.bg_start_1based) < 1:
            raise ValueError(f"OpticalDensityStep: bg_start_1based must be >= 1 (got {self.bg_start_1based})")
        if int(self.bg_end_1based) < 0:
            raise ValueError(f"OpticalDensityStep: bg_end_1based must be >= 0 (got {self.bg_end_1based})")
        if int(self.bg_end_1based) > 0 and int(self.bg_end_1based) < int(self.bg_start_1based):
            raise ValueError(
                f"OpticalDensityStep: bg_end_1based ({self.bg_end_1based}) < bg_start_1based ({self.bg_start_1based})"
            )
        if int(self.bg_step) < 1:
            raise ValueError(f"OpticalDensityStep: bg_step must be >= 1 (got {self.bg_step})")
        sf = float(self.sample_floor)
        if not np.isfinite(sf) or sf <= 0.0:
            raise ValueError(f"OpticalDensityStep: sample_floor must be finite > 0 (got {self.sample_floor!r})")

    def invalidate_cache(self) -> None:
        self._cached = None
        self._cached_key = None
        self._cached_log_bg = None

    def background_snapshot(self, *, force_reload: bool = False) -> LoadedBackground:
        self._validate()
        key = (str(self.bg_path), int(self.bg_start_1based), int(self.bg_end_1based), int(self.bg_step))
        if force_reload or self._cached is None or self._cached_key != key:
            loaded = load_background_snapshot(
                self.bg_path,
                start_1based=int(self.bg_start_1based),
                end_1based=int(self.bg_end_1based),
                step=int(self.bg_step),
                strict_positive=True,
                step_name=self.name,
            )
            self._cached = loaded
            self._cached_key = key
            self._cached_log_bg = np.log(loaded.array).astype(np.float32, copy=False)
        return self._cached

    def _log_background(self, target_shape_hw: Tuple[int, int]) -> Tuple[np.ndarray, LoadedBackground]:
        loaded = self.background_snapshot(force_reload=False)
        check_background_shape(loaded.array, target_shape_hw, step_name=self.name)
        assert self._cached_log_bg is not None
        return self._cached_log_bg, loaded

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        self._validate()
        s = ensure_float32(stack)
        floor_v = np.float32(self.sample_floor)
        if s.ndim == 2:
            log_bg, loaded = self._log_background((int(s.shape[0]), int(s.shape[1])))
            ctx["flat_array_sha256"] = loaded.flat_array_sha256
            ctx["background_list_sha256"] = loaded.background_list_sha256
            clamped = np.maximum(s, floor_v)
            return np.subtract(log_bg, np.log(clamped)).astype(np.float32, copy=False)
        if s.ndim == 3:
            log_bg, loaded = self._log_background((int(s.shape[1]), int(s.shape[2])))
            ctx["flat_array_sha256"] = loaded.flat_array_sha256
            ctx["background_list_sha256"] = loaded.background_list_sha256
            clamped = np.maximum(s, floor_v)
            return np.subtract(log_bg[None, ...], np.log(clamped)).astype(np.float32, copy=False)
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bg_path": str(self.bg_path),
            "bg_start_1based": int(self.bg_start_1based),
            "bg_end_1based": int(self.bg_end_1based),
            "bg_step": int(self.bg_step),
            "sample_floor": float(self.sample_floor),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OpticalDensityStep":
        step = cls(
            bg_path=str(d.get("bg_path", "")),
            bg_start_1based=int(d.get("bg_start_1based", 1)),
            bg_end_1based=int(d.get("bg_end_1based", 0)),
            bg_step=int(d.get("bg_step", 1)),
            sample_floor=float(d.get("sample_floor", 1.0)),
        )
        step._validate()
        return step
