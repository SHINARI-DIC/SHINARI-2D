"""Geometry and results for CPU/CUDA zero-mean normalized cross-correlation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ZNCCGeometry:
    """Define square subsets and integer searches in pixel units.

    ``subset_size`` is the positive odd subset width. ``search_range`` is the
    non-negative search radius in each image direction.
    """

    subset_size: int
    search_range: int

    def __post_init__(self) -> None:
        if self.subset_size <= 0 or self.subset_size % 2 != 1:
            raise ValueError("subset_size must be a positive odd integer")
        if self.search_range < 0:
            raise ValueError("search_range must be non-negative")

    @property
    def half(self) -> int:
        """Return the subset's half-width in pixels, excluding its center pixel."""
        return self.subset_size // 2

    @property
    def response_size(self) -> int:
        """Return the nominal count of integer candidates per image direction."""
        return 2 * self.search_range + 1

    @property
    def patch_size(self) -> int:
        """Return the search-image patch width before clipping at image edges."""
        return self.subset_size + 2 * self.search_range


@dataclass(frozen=True)
class CompactZNCCResult:
    """Store integer correlation peaks and their neighboring scores.

    ``peak_x``, ``peak_y``, ``score``, and ``valid`` have shape ``(N,)`` in
    input-center order. Peaks index the nominal square response map, where
    ``search_range`` represents zero displacement in each direction.
    ``cross`` has shape ``(N, 5)`` and holds dimensionless correlation values
    in the order ``center, x-, x+, y-, y+``. At a search boundary, a missing
    neighbor repeats the boundary value. ``score`` is the integer-peak value.

    Backends use peak=-1, score/cross=NaN, and valid=False for invalid rows;
    this container checks valid rows but does not normalize invalid values.
    Image-edge rows can be valid with a clipped search region.
    Optional diagnostic ``response_maps`` have shape ``(N, M, M)``, indexed
    by subset, y, x, where M is the nominal response-map width.
    Arrays are copied and marked read-only.
    """

    peak_x: np.ndarray
    peak_y: np.ndarray
    score: np.ndarray
    cross: np.ndarray
    valid: np.ndarray
    actual_device: str
    # Backend-reported batch size, measured in subsets.
    chunk_size: int
    # Milliseconds: CPU matching-loop time or CUDA kernel time. CUDA transfer
    # and optional OpenCV recomputation time are excluded from the latter.
    kernel_ms: float
    # Backend-reported bytes. CuPy currently records its pool's used bytes at
    # result collection, not the peak allocation implied by this field name.
    # The CPU matcher leaves this at zero without measuring memory use.
    max_allocated_bytes: int = 0
    response_maps: Optional[np.ndarray] = None
    # Shape (N, 4): x_min, x_max_exclusive, y_min, y_max_exclusive in nominal
    # response-map coordinates. These bounds describe clipping at image edges.
    response_bounds: Optional[np.ndarray] = None
    # Maximum integer score outside Chebyshev radius 3 of the selected peak.
    # No outside position: -inf; invalid row: NaN; reverified peak: +inf.
    outside_max: Optional[np.ndarray] = None
    algorithm: str = ""
    # Number of subsets recomputed with OpenCV when optional CPU verification
    # is enabled. The fast CUDA mode does not perform this recomputation.
    cpu_verified_subsets: int = 0
    # CPU verification triggers when the dimensionless best/second-best score
    # gap is at or below this threshold.
    ambiguity_tolerance: float = 0.0
    # A cross value with absolute magnitude at or below this positive threshold
    # also triggers CPU verification. Zero disables this additional condition.
    cross_verification_threshold: float = 0.0
    # Configured CPU verifier worker count; zero when verification is disabled.
    cpu_verifier_workers: int = 0

    def __post_init__(self) -> None:
        arrays = {
            "peak_x": np.array(self.peak_x, dtype=np.int32, copy=True, order="C"),
            "peak_y": np.array(self.peak_y, dtype=np.int32, copy=True, order="C"),
            "score": np.array(self.score, dtype=np.float32, copy=True, order="C"),
            "cross": np.array(self.cross, dtype=np.float32, copy=True, order="C"),
            "valid": np.array(self.valid, dtype=bool, copy=True, order="C"),
        }
        if self.response_maps is not None:
            arrays["response_maps"] = np.array(
                self.response_maps, dtype=np.float32, copy=True, order="C"
            )
        if self.response_bounds is not None:
            arrays["response_bounds"] = np.array(
                self.response_bounds, dtype=np.int32, copy=True, order="C"
            )
        if self.outside_max is not None:
            arrays["outside_max"] = np.array(
                self.outside_max, dtype=np.float32, copy=True, order="C"
            )
        for name, array in arrays.items():
            array.flags.writeable = False
            object.__setattr__(self, name, array)

        n = int(arrays["valid"].size)
        if arrays["peak_x"].shape != (n,):
            raise ValueError("peak_x shape mismatch")
        if arrays["peak_y"].shape != (n,):
            raise ValueError("peak_y shape mismatch")
        if arrays["score"].shape != (n,):
            raise ValueError("score shape mismatch")
        if arrays["cross"].shape != (n, 5):
            raise ValueError("cross shape mismatch")
        if self.response_bounds is not None and self.response_bounds.shape != (n, 4):
            raise ValueError("response_bounds shape mismatch")
        if self.outside_max is not None and self.outside_max.shape != (n,):
            raise ValueError("outside_max shape mismatch")
        valid = arrays["valid"]
        if np.any(arrays["peak_x"][valid] < 0) or np.any(arrays["peak_y"][valid] < 0):
            raise ValueError("valid rows must have non-negative peaks")
        if np.any(~np.isfinite(arrays["score"][valid])):
            raise ValueError("valid rows must have finite scores")
        if np.any(~np.isfinite(arrays["cross"][valid])):
            raise ValueError("valid rows must have finite cross values")
        if self.response_bounds is not None and np.any(valid):
            bounds = self.response_bounds
            if np.any(arrays["peak_x"][valid] < bounds[valid, 0]) or np.any(
                arrays["peak_x"][valid] >= bounds[valid, 1]
            ):
                raise ValueError("peak_x lies outside response bounds")
            if np.any(arrays["peak_y"][valid] < bounds[valid, 2]) or np.any(
                arrays["peak_y"][valid] >= bounds[valid, 3]
            ):
                raise ValueError("peak_y lies outside response bounds")
        if int(self.cpu_verified_subsets) < 0 or int(self.cpu_verified_subsets) > n:
            raise ValueError("cpu_verified_subsets must be within [0, N]")
        if not np.isfinite(float(self.ambiguity_tolerance)) or float(
            self.ambiguity_tolerance
        ) < 0:
            raise ValueError("ambiguity_tolerance must be finite and non-negative")
        if not np.isfinite(float(self.cross_verification_threshold)) or float(
            self.cross_verification_threshold
        ) < 0:
            raise ValueError(
                "cross_verification_threshold must be finite and non-negative"
            )
        if int(self.cpu_verifier_workers) < 0:
            raise ValueError("cpu_verifier_workers must be non-negative")
