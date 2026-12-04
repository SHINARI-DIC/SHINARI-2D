"""Divide image intensities by a specimen-free background image I0.

The background must match each frame's dimensions and is reused for every
frame in a stack. Nonfinite quotients (NaN or infinity), including those
from division by zero, are replaced with 0. These replacement zeros do
not represent measured intensity ratios.

``save_uint16`` asks the TIFF writers to store the ratios as 16-bit integers
(see ``src.preprocess.integer_output``); the division itself is unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.preprocess.stack_io import _imread_unchanged, _to_grayscale_float32
from src.preprocess.steps.base import (
    BackgroundImageMissingError,
    BackgroundSizeMismatchError,
    Step,
    ensure_float32,
)


@dataclass
class I0CorrectionStep(Step):
    """I0 (flat field) correction step: divides by the background image."""

    name: str = "i0_correction"
    bg_path: str = ""
    # Store TIFF outputs as rint(ratio * scale) in uint16 instead of float32.
    save_uint16: bool = False
    # Internal cache (not part of JSON serialization)
    _bg_cache: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _bg_cache_path: str = field(default="", init=False, repr=False)
    # SHA-256 of the file bytes that _bg_cache was decoded from; "" when unknown.
    _bg_cache_sha256: str = field(default="", init=False, repr=False)

    # ----------------------------------------------------------

    def invalidate_cache(self) -> None:
        """Forget the loaded background, e.g. after ``bg_path`` is replaced."""
        self._bg_cache = None
        self._bg_cache_path = ""
        self._bg_cache_sha256 = ""

    def background_image(self) -> np.ndarray:
        """Return the background as (H, W) float32, reading it on first use.

        The cached array is shared; copy it before modifying its values. It is
        kept while ``bg_path`` stays the same, even if the file changes;
        :meth:`background_snapshot` checks the file's content.
        """
        if not self.bg_path:
            raise BackgroundImageMissingError("Select a background image for I0 correction")
        if self._bg_cache is not None and self._bg_cache_path == self.bg_path:
            return self._bg_cache
        path = Path(self.bg_path)
        if not path.exists():
            raise BackgroundImageMissingError(f"Background image not found: {path}")
        if path.is_dir():
            from src.preprocess.background_loader import load_background_snapshot
            loaded = load_background_snapshot(
                path, start_1based=1, end_1based=0, step=1,
                strict_positive=False, step_name=self.name,
            )
            self._bg_cache = loaded.array
            self._bg_cache_path = self.bg_path
            self._bg_cache_sha256 = ""
            return loaded.array
        # Convert before grayscale weighting to preserve fractional intensity.
        bg = _to_grayscale_float32(ensure_float32(_imread_unchanged(path)))
        self._bg_cache = bg
        self._bg_cache_path = self.bg_path
        self._bg_cache_sha256 = ""
        return bg

    def background_snapshot(self) -> Tuple[np.ndarray, str]:
        """Return the background and the SHA-256 of the file bytes it was decoded from.

        The file is read and hashed on every call. When the digest matches the
        cached background's, the cached array is returned; otherwise the array
        is decoded from the bytes just read and replaces the cache. The digest
        therefore always describes the array that later divisions use, also
        after the file was replaced under the same name.
        """
        if not self.bg_path:
            raise BackgroundImageMissingError("Select a background image for I0 correction")
        path = Path(self.bg_path)
        if not path.exists():
            raise BackgroundImageMissingError(f"Background image not found: {path}")
        if path.is_dir():
            from src.preprocess.background_loader import load_background_snapshot
            loaded = load_background_snapshot(
                path, start_1based=1, end_1based=0, step=1,
                strict_positive=False, step_name=self.name,
            )
            self._bg_cache = loaded.array
            self._bg_cache_path = self.bg_path
            self._bg_cache_sha256 = loaded.background_list_sha256
            return loaded.array, loaded.background_list_sha256
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if (
            self._bg_cache is not None
            and self._bg_cache_path == self.bg_path
            and self._bg_cache_sha256 == digest
        ):
            return self._bg_cache, digest
        bg = _to_grayscale_float32(ensure_float32(_imread_unchanged(path, data=data)))
        self._bg_cache = bg
        self._bg_cache_path = self.bg_path
        self._bg_cache_sha256 = digest
        return bg, digest

    def background_max(self) -> float:
        """Return the largest finite background value, or -inf if none is finite."""
        bg = self.background_image()
        return float(np.max(bg, where=np.isfinite(bg), initial=-np.inf))

    def _load_bg(self, target_shape_hw: tuple[int, int]) -> np.ndarray:
        """Load the background image and return it as (H, W) float32."""
        bg = self.background_image()

        if bg.shape != target_shape_hw:
            raise BackgroundSizeMismatchError(
                f"Background shape {bg.shape} does not match input "
                f"frame shape {target_shape_hw}."
            )
        return bg

    # ----------------------------------------------------------

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        s = ensure_float32(stack)
        if s.ndim == 2:
            bg = self._load_bg(s.shape)
            return self._safe_divide(s, bg)
        if s.ndim == 3:
            bg = self._load_bg(s.shape[1:])
            return self._safe_divide(s, bg[None, ...])
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    @staticmethod
    def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        """Return float32 quotients, replacing nonfinite results with zero."""
        with np.errstate(divide="ignore", invalid="ignore"):
            out = num / den
        out = np.where(np.isfinite(out), out, 0.0).astype(np.float32, copy=False)
        return out

    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        # Write the key only when set, so existing preset and cache hashes stay the same.
        d: Dict[str, Any] = {"bg_path": self.bg_path}
        if self.save_uint16 is True:
            d["save_uint16"] = True
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "I0CorrectionStep":
        # Only a JSON true turns the option on; "false", 1 and the like do not.
        return cls(bg_path=d.get("bg_path", ""), save_uint16=d.get("save_uint16") is True)
