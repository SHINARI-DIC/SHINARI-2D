"""Fit time-dependent DIC displacements using correlation-based weights.

Each moving window uses a band-limited type-II discrete cosine transform
(DCT-II) basis. Initial weights are ``clip(ZNCC, 0, 1)**2``, where ZNCC is
zero-mean normalized cross-correlation. Huber-style residual reweighting
reduces the influence of large residuals. The input is a series of
DIC displacements; images and alternative correlation
peaks are not used. The Huber-type weighting adapts the idea of Huber (1964),
https://doi.org/10.1214/aoms/1177703732 (independent implementation).

The weights are scalar heuristics, not calibrated inverse variances or full
parameter-information matrices. Higher ZNCC alone does not establish a more
accurate displacement. If the fitted centre differs from the original by more
than two pixels in Euclidean distance, the original value is retained. This
limit bounds the applied temporal correction; it does not establish accuracy.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, List, Optional, Tuple
import warnings

import numpy as np

from .dic_engine import (
    DICResult,
    strain_fields_and_jacobian_from_displacement,
)


METHOD_ID = "correlation_confidence_temporal_integration"
# Historical identifiers are accepted when reading saved processing records.
LEGACY_ALGORITHM_VERSIONS = frozenset({
    "zncc2_uv_dct_huber_v1",
    "zncc2_uv_dct_svd_info_envelope_v2",
})
ALGORITHM_VERSION = "zncc2_uv_dct_huber_correction_guard_v3"
CONFIDENCE_MODEL = "clip(ZNCC, 0, 1)^2"
ROBUST_ITERATIONS = 5
HUBER_C = 2.5
PEAK_RESELECTION = False
# Legacy metadata flag; False makes no claim about an external 6x6 method.
FULL_6X6_INFORMATION_EQUIVALENT = False
NORMAL_EIGENVALUE_RELATIVE_TOLERANCE = 1.0e-12
# Fixed limit (pixels) on the u/v distance between a fitted and the original
# centre; it is not user-adjustable and is not an accuracy threshold.
MAX_ACCEPTED_CORRECTION_FROM_RAW_PX = 2.0
MAX_DCT_MODE_COUNT = 64
MAX_OUTPUT_WORKING_BYTES = 512 * 1024 * 1024
MAX_TRACK_WORKING_BYTES = 128 * 1024 * 1024
MAX_SOLVER_WORKING_BYTES = 128 * 1024 * 1024
BACKEND_TAG = "+temporal-confidence-dct-v3"


ProgressCallback = Callable[[str, int, int], None]
CancelCheck = Callable[[], bool]


class TemporalIntegrationCancelled(RuntimeError):
    """Raised when a caller cooperatively cancels temporal integration."""


class TemporalIntegrationResourceError(RuntimeError):
    """Raised when the mode count or estimated work arrays exceed fixed limits."""


@dataclass(frozen=True, slots=True)
class ConfidenceTemporalIntegrationParameters:
    """Settings for temporal integration using scalar correlation weights.

    ``window_frames`` is the centred odd window.  ``cutoff_hz`` selects the
    DCT-II modes at or below that physical frequency.  Chunk sizes only limit
    working memory and do not change the numerical model, so they are excluded
    from :meth:`cache_key`.
    """

    enabled: bool = False
    window_frames: Optional[int] = None
    cutoff_hz: Optional[float] = None
    spatial_chunk_points: int = 256
    center_chunk_size: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise TypeError("enabled must be boolean")
        if self.enabled and (
            self.window_frames is None or self.cutoff_hz is None
        ):
            raise ValueError(
                "enabled temporal integration requires an explicit window and cutoff"
            )
        # Disabled parameters need numeric values for cache keys and metadata.
        # The minimum valid window and zero cutoff are inert placeholders.
        if self.window_frames is None:
            object.__setattr__(self, "window_frames", 3)
        if self.cutoff_hz is None:
            object.__setattr__(self, "cutoff_hz", 0.0)
        if (isinstance(self.window_frames, (bool, np.bool_))
                or not isinstance(self.window_frames, Integral)):
            raise TypeError("window_frames must be an odd integer >= 3")
        if int(self.window_frames) < 3 or int(self.window_frames) % 2 == 0:
            raise ValueError("window_frames must be an odd integer >= 3")
        if (isinstance(self.cutoff_hz, (bool, np.bool_))
                or not isinstance(self.cutoff_hz, Real)
                or not math.isfinite(float(self.cutoff_hz))
                or float(self.cutoff_hz) < 0.0):
            raise ValueError("cutoff_hz must be finite and non-negative")
        for name, value in (
            ("spatial_chunk_points", self.spatial_chunk_points),
            ("center_chunk_size", self.center_chunk_size),
        ):
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Integral) or int(value) < 1):
                raise ValueError(f"{name} must be a positive integer")

    def cache_key(self) -> Tuple[object, ...]:
        """Return method settings for the caller's result-cache key.

        Input results, sampling rate, and spatial reconstruction settings are
        supplied separately by the caller; this tuple does not identify them.
        """

        return (
            METHOD_ID,
            ALGORITHM_VERSION,
            bool(self.enabled),
            int(self.window_frames),
            float(self.cutoff_hz),
            CONFIDENCE_MODEL,
            ROBUST_ITERATIONS,
            HUBER_C,
            NORMAL_EIGENVALUE_RELATIVE_TOLERANCE,
            MAX_ACCEPTED_CORRECTION_FROM_RAW_PX,
            PEAK_RESELECTION,
            FULL_6X6_INFORMATION_EQUIVALENT,
        )

    def provenance_metadata(self, effective_fps: float) -> dict[str, object]:
        """Return method settings and the caller-supplied sampling rate."""

        return {
            "temporal_method": METHOD_ID,
            "algorithm_version": ALGORITHM_VERSION,
            "parameter_vector": ["u", "v"],
            "window_frames": int(self.window_frames),
            "cutoff_hz": float(self.cutoff_hz),
            "effective_fps": float(effective_fps),
            "confidence_source": "DICResult.correlation",
            "confidence_model": CONFIDENCE_MODEL,
            "robust_rule": (
                "one-sided Huber-style reweighting of frames in each point's "
                "moving window; confidence-scaled u/v residual distance, "
                "median-centred and MAD-scaled"
            ),
            "robust_iterations": ROBUST_ITERATIONS,
            "huber_c": HUBER_C,
            "linear_solver": (
                "weighted normal equations via symmetric eigendecomposition"
            ),
            "normal_eigenvalue_relative_tolerance": (
                NORMAL_EIGENVALUE_RELATIVE_TOLERANCE
            ),
            "requires_full_rank_at_every_robust_iteration": True,
            "maximum_accepted_correction_from_raw_px": (
                MAX_ACCEPTED_CORRECTION_FROM_RAW_PX
            ),
            "correction_guard_distance": (
                "Euclidean distance between fitted and raw centre u/v"
            ),
            "large_correction_policy": "raw centre passthrough",
            "peak_reselection": PEAK_RESELECTION,
            "uses_full_6x6_information_matrix": False,
            "equivalent_to_validated_full_6x6_information_method": (
                FULL_6X6_INFORMATION_EQUIVALENT
            ),
            "edge_policy": "preserve displacements; use grid strain",
            "invalid_target_policy": "preserve original non-finite value",
            "insufficient_information_policy": "raw passthrough",
            "full_dct_basis_policy": "preserve displacements without a temporal fit",
            "maximum_dct_mode_count": MAX_DCT_MODE_COUNT,
            "resource_limits_bytes": {
                "output": MAX_OUTPUT_WORKING_BYTES,
                "track_chunk": MAX_TRACK_WORKING_BYTES,
                "solver_chunk": MAX_SOLVER_WORKING_BYTES,
            },
            "spatial_reconstruction": (
                "recompute grid and strain from integrated u/v with caller "
                "spatial settings"
            ),
        }


@dataclass(frozen=True, slots=True)
class TemporalIntegrationDiagnostics:
    """Counts and method settings for one integration call.

    One sample is one time/grid location. When interior windows are evaluated,
    the four counts (integrated, invalid target, insufficient information, and
    large-correction fallback) partition ``interior_samples``. For an early
    bypass, inspect ``bypass_reason``; those counts may remain zero.

    Invalid target displacements remain invalid. These counts describe where
    a fit was applied, not its measurement accuracy. Memory estimates cover
    the named work arrays, not the process's total memory consumption.
    """

    n_frames: int
    grid_shape: Tuple[int, int]
    effective_fps: float
    window_frames: int
    cutoff_hz: float
    basis_mode_count: int
    edge_frames_each_side: int
    total_samples: int
    interior_samples: int
    edge_passthrough_samples: int
    integrated_samples: int
    invalid_target_samples: int
    insufficient_information_samples: int
    large_correction_fallback_samples: int
    large_correction_fallback_frames: int
    maximum_proposed_correction_from_raw_px: float
    rebuilt_frames: int
    effective_spatial_chunk_points: int
    effective_center_chunk_size: int
    estimated_output_working_bytes: int
    estimated_track_chunk_bytes: int
    estimated_solver_chunk_bytes: int
    bypass_reason: Optional[str] = None

    @property
    def raw_passthrough_samples(self) -> int:
        """Number of output samples that retain their original displacement."""

        return self.total_samples - self.integrated_samples

    def to_metadata(
        self, params: ConfidenceTemporalIntegrationParameters,
    ) -> dict[str, object]:
        """Combine method settings and diagnostic counts in one dictionary."""

        metadata = params.provenance_metadata(self.effective_fps)
        metadata.update({
            "grid_shape": list(self.grid_shape),
            "n_frames": self.n_frames,
            "basis_mode_count": self.basis_mode_count,
            "edge_frames_each_side": self.edge_frames_each_side,
            "total_samples": self.total_samples,
            "interior_samples": self.interior_samples,
            "edge_passthrough_samples": self.edge_passthrough_samples,
            "integrated_samples": self.integrated_samples,
            "invalid_target_samples": self.invalid_target_samples,
            "insufficient_information_samples": (
                self.insufficient_information_samples
            ),
            "large_correction_fallback_samples": (
                self.large_correction_fallback_samples
            ),
            "large_correction_fallback_frames": (
                self.large_correction_fallback_frames
            ),
            "maximum_proposed_correction_from_raw_px": (
                self.maximum_proposed_correction_from_raw_px
            ),
            "raw_passthrough_samples": self.raw_passthrough_samples,
            "rebuilt_frames": self.rebuilt_frames,
            "effective_spatial_chunk_points": (
                self.effective_spatial_chunk_points
            ),
            "effective_center_chunk_size": self.effective_center_chunk_size,
            "estimated_output_working_bytes": (
                self.estimated_output_working_bytes
            ),
            "estimated_track_chunk_bytes": self.estimated_track_chunk_bytes,
            "estimated_solver_chunk_bytes": self.estimated_solver_chunk_bytes,
            "bypass_reason": self.bypass_reason,
        })
        return metadata


def _raise_if_cancelled(cancel_check: Optional[CancelCheck]) -> None:
    if cancel_check is not None and bool(cancel_check()):
        raise TemporalIntegrationCancelled("temporal integration was cancelled")


def _emit_progress(
    callback: Optional[ProgressCallback], stage: str, completed: int, total: int,
) -> None:
    if callback is not None:
        callback(stage, int(completed), int(total))


def temporal_mode_count(
    window_frames: int, effective_fps: float, cutoff_hz: float,
) -> int:
    """Count DCT-II modes at or below the cutoff, including the constant mode.

    Mode ``k`` has frequency ``k * effective_fps / (2 * window_frames)``.
    The sampling rate is positive and the cutoff is below half that rate;
    both are in hertz. No basis array is allocated here.
    """

    fps = float(effective_fps)
    cutoff = float(cutoff_hz)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("effective_fps must be finite and positive")
    if not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("cutoff_hz must be finite and non-negative")
    if cutoff >= fps / 2.0:
        raise ValueError("cutoff_hz must be below the effective Nyquist frequency")
    window = int(window_frames)
    if window < 1:
        raise ValueError("window_frames must be positive")
    highest = math.floor((2.0 * window * cutoff / fps) + 1.0e-12)
    return min(window, max(1, int(highest) + 1))


def _dct_bandlimited_basis(
    window_frames: int, effective_fps: float, cutoff_hz: float,
) -> np.ndarray:
    """Build orthonormal DCT-II columns for the retained temporal frequencies."""

    mode_count = temporal_mode_count(
        window_frames, effective_fps, cutoff_hz,
    )

    window = int(window_frames)
    n = np.arange(window, dtype=np.float64)
    basis = np.empty((window, mode_count), dtype=np.float64)
    for mode in range(mode_count):
        scale = (
            1.0 / math.sqrt(window)
            if mode == 0 else math.sqrt(2.0 / window)
        )
        basis[:, mode] = scale * np.cos(
            math.pi * (n + 0.5) * float(mode) / window
        )
    if not np.allclose(
        basis.T @ basis, np.eye(mode_count), atol=1.0e-12, rtol=0.0,
    ):
        raise RuntimeError("DCT basis construction failed")
    return basis


def _weighted_normal_eigh(
    basis: np.ndarray,
    safe_values: np.ndarray,
    effective_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve weighted normal equations by symmetric eigendecomposition.

    Return fitted tracks and a full-rank mask. Eigenvalues at or below the
    relative tolerance are omitted from inversion; acceptance requires every
    basis mode to remain above that threshold.
    """

    normal = np.einsum(
        "bpw,wm,wn->bpmn",
        effective_weights,
        basis,
        basis,
        optimize=True,
    )
    right_hand_side = np.einsum(
        "bpw,wm,bpwc->bpmc",
        effective_weights,
        basis,
        safe_values,
        optimize=True,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(normal)
    largest = np.max(eigenvalues, axis=-1, keepdims=True)
    keep = (
        (largest > 0.0)
        & (
            eigenvalues
            > largest * NORMAL_EIGENVALUE_RELATIVE_TOLERANCE
        )
    )
    full_rank = np.count_nonzero(keep, axis=2) == basis.shape[1]
    inverse = np.divide(
        1.0,
        eigenvalues,
        out=np.zeros_like(eigenvalues),
        where=keep,
    )
    rotated = np.einsum(
        "bpmi,bpmc->bpic",
        eigenvectors,
        right_hand_side,
        optimize=True,
    )
    rotated *= inverse[..., :, None]
    coefficients = np.einsum(
        "bpmi,bpic->bpmc",
        eigenvectors,
        rotated,
        optimize=True,
    )
    predicted = np.einsum(
        "wm,bpmc->bpwc", basis, coefficients, optimize=True,
    )
    return predicted, full_rank


def _solve_scalar_confidence_windows(
    paths: np.ndarray,
    correlations: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit u/v windows with squared ZNCC and Huber-style residual weights.

    Both displacement components share a scalar weight at each time. Reweight
    distance d=sqrt(confidence*(du**2+dv**2)/2), with confidence=ZNCC**2
    for finite positive ZNCC. Set z=max(d-median(d),0)/max(1.4826*MAD,1e-6)
    and weight=min(1,2.5/max(z,2.5)); enough rows must have weight>0.05.
    Acceptance requires enough usable samples, full rank at every solve, and
    finite centre estimates. Return NaN estimates where these checks fail.
    The caller separately checks the correction from the original centre.
    """

    values = np.asarray(paths, dtype=np.float64)
    corr = np.asarray(correlations, dtype=np.float64)
    design_basis = np.asarray(basis, dtype=np.float64)
    if values.ndim != 4 or values.shape[-1] != 2:
        raise ValueError("paths must have shape (batch, points, window, 2)")
    if corr.shape != values.shape[:3]:
        raise ValueError("correlations must match the first three path axes")
    if design_basis.ndim != 2 or design_basis.shape[0] != values.shape[2]:
        raise ValueError("basis window does not match paths")
    if design_basis.shape[1] < 1:
        raise ValueError("basis must contain at least one mode")
    if not np.all(np.isfinite(design_basis)):
        raise ValueError("basis must be finite")

    finite = (
        np.all(np.isfinite(values), axis=3)
        & np.isfinite(corr)
        & (corr > 0.0)
    )
    confidence = np.where(
        finite, np.clip(corr, 0.0, 1.0) ** 2, 0.0,
    )
    safe_values = np.where(finite[..., None], values, 0.0)
    mode_count = int(design_basis.shape[1])
    enough_rows = np.count_nonzero(finite, axis=2) >= mode_count
    robust_rows_ok = np.ones(enough_rows.shape, dtype=bool)
    full_rank_ok = np.ones(enough_rows.shape, dtype=bool)
    robust_weights = finite.astype(np.float64)

    def solve_current() -> tuple[np.ndarray, np.ndarray]:
        return _weighted_normal_eigh(
            design_basis,
            safe_values,
            confidence * robust_weights,
        )

    predicted, current_rank = solve_current()
    full_rank_ok &= current_rank
    for _ in range(ROBUST_ITERATIONS):
        delta = np.where(finite[..., None], values - predicted, 0.0)
        distances = np.sqrt(
            np.maximum(confidence * np.sum(delta * delta, axis=3), 0.0) / 2.0
        )
        distances = np.where(finite, distances, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median = np.nanmedian(distances, axis=2, keepdims=True)
            # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
            # https://doi.org/10.1080/01621459.1993.10476408
            scale = 1.4826 * np.nanmedian(
                np.abs(distances - median), axis=2, keepdims=True,
            )
        scale = np.maximum(np.nan_to_num(scale, nan=1.0e-6), 1.0e-6)
        normalized = np.maximum(distances - median, 0.0) / scale
        usable = finite & np.isfinite(normalized)
        updated = np.zeros_like(robust_weights)
        updated[usable] = np.minimum(
            1.0,
            HUBER_C / np.maximum(normalized[usable], HUBER_C),
        )
        robust_rows_ok &= (
            np.count_nonzero(updated > 0.05, axis=2) >= mode_count
        )
        robust_weights = updated
        predicted, current_rank = solve_current()
        full_rank_ok &= current_rank

    half_window = values.shape[2] // 2
    fitted_centre = predicted[:, :, half_window, :]
    numerical_ok = np.all(np.isfinite(fitted_centre), axis=2)
    good = enough_rows & robust_rows_ok & full_rank_ok & numerical_ok
    return np.where(good[..., None], fitted_centre, np.nan), good


@dataclass(frozen=True, slots=True)
class _TemporalResourcePlan:
    spatial_chunk_points: int
    center_chunk_size: int
    estimated_output_working_bytes: int
    estimated_track_chunk_bytes: int
    estimated_solver_chunk_bytes: int


def _solver_problem_bytes(window_frames: int, mode_count: int) -> int:
    """Estimate solver work-array bytes for one point/window, including margin."""

    window = int(window_frames)
    modes = int(mode_count)
    float64_values = (
        4 * window * modes
        + 2 * modes * modes
        + 24 * window
        + 12 * modes
        + 32
    )
    return int(8 * float64_values + 4 * window)


def _resource_plan(
    results: List[DICResult],
    params: ConfidenceTemporalIntegrationParameters,
    *,
    n_frames: int,
    point_count: int,
    centre_count: int,
    window_frames: int,
    mode_count: int,
) -> _TemporalResourcePlan:
    """Choose chunk sizes within estimated array-memory limits or raise."""

    u_itemsize = max(np.asarray(result.u).dtype.itemsize for result in results)
    v_itemsize = max(np.asarray(result.v).dtype.itemsize for result in results)
    output_bytes = int(
        n_frames * point_count * (u_itemsize + v_itemsize + 1)
    )
    if output_bytes > MAX_OUTPUT_WORKING_BYTES:
        raise TemporalIntegrationResourceError(
            "temporal output working arrays require "
            f"{output_bytes} bytes, above the fixed "
            f"{MAX_OUTPUT_WORKING_BYTES}-byte limit"
        )

    basis_bytes = int(window_frames * mode_count * 8)
    per_problem = _solver_problem_bytes(window_frames, mode_count)
    if basis_bytes + per_problem > MAX_SOLVER_WORKING_BYTES:
        raise TemporalIntegrationResourceError(
            "one temporal solver problem exceeds the fixed memory limit"
        )
    max_solver_batch = max(
        1,
        (MAX_SOLVER_WORKING_BYTES - basis_bytes) // per_problem,
    )

    # u, v and correlation tracks are gathered as float64, then u/v are
    # stacked once more into the two-component track view.
    track_bytes_per_point = max(1, int(n_frames * 40 + 64))
    max_track_points = MAX_TRACK_WORKING_BYTES // track_bytes_per_point
    if max_track_points < 1:
        raise TemporalIntegrationResourceError(
            "one temporal point track exceeds the fixed track memory limit"
        )

    requested_points = min(
        int(params.spatial_chunk_points), int(point_count), int(max_track_points),
    )
    spatial_chunk = min(requested_points, int(max_solver_batch))
    if spatial_chunk < 1:
        raise TemporalIntegrationResourceError(
            "no temporal spatial chunk fits the fixed memory limits"
        )
    center_chunk = min(
        int(params.center_chunk_size),
        int(centre_count),
        max(1, int(max_solver_batch) // spatial_chunk),
    )
    if center_chunk < 1:
        raise TemporalIntegrationResourceError(
            "no temporal centre chunk fits the fixed memory limits"
        )
    return _TemporalResourcePlan(
        spatial_chunk_points=spatial_chunk,
        center_chunk_size=center_chunk,
        estimated_output_working_bytes=output_bytes,
        estimated_track_chunk_bytes=int(
            spatial_chunk * track_bytes_per_point
        ),
        estimated_solver_chunk_bytes=int(
            basis_bytes + spatial_chunk * center_chunk * per_problem
        ),
    )


def _result_grid_shape(results: List[DICResult]) -> Tuple[int, int]:
    if not results:
        return (0, 0)
    shape = tuple(np.asarray(results[0].u).shape)
    if len(shape) != 2:
        return (0, 0)
    return int(shape[0]), int(shape[1])


def _validate_result_shapes(results: List[DICResult]) -> Tuple[int, int]:
    rows, cols = _result_grid_shape(results)
    if rows < 1 or cols < 1:
        raise ValueError("DIC displacement fields must be non-empty 2-D arrays")
    expected = (rows, cols)
    for frame_index, result in enumerate(results):
        displacements = np.asarray(result.displacements)
        if displacements.shape != expected + (2,):
            raise ValueError(
                f"frame {frame_index} displacement shape is inconsistent"
            )
        if displacements.dtype.kind != "f":
            raise TypeError("DIC displacements must use a floating dtype")
        for name in ("correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
            value = np.asarray(getattr(result, name))
            if value.shape != expected:
                raise ValueError(f"frame {frame_index} {name} shape is inconsistent")
            if value.dtype.kind != "f":
                raise TypeError(f"DIC {name} must use a floating dtype")
    return expected


def _diagnostics(
    *,
    n_frames: int,
    grid_shape: Tuple[int, int],
    effective_fps: float,
    params: ConfidenceTemporalIntegrationParameters,
    basis_mode_count: int,
    integrated_samples: int = 0,
    invalid_target_samples: int = 0,
    insufficient_information_samples: int = 0,
    large_correction_fallback_samples: int = 0,
    large_correction_fallback_frames: int = 0,
    maximum_proposed_correction_from_raw_px: float = 0.0,
    rebuilt_frames: int = 0,
    effective_spatial_chunk_points: int = 0,
    effective_center_chunk_size: int = 0,
    estimated_output_working_bytes: int = 0,
    estimated_track_chunk_bytes: int = 0,
    estimated_solver_chunk_bytes: int = 0,
    bypass_reason: Optional[str] = None,
) -> TemporalIntegrationDiagnostics:
    points = int(grid_shape[0] * grid_shape[1])
    centres = max(0, int(n_frames) - int(params.window_frames) + 1)
    interior = centres * points
    total = int(n_frames) * points
    return TemporalIntegrationDiagnostics(
        n_frames=int(n_frames),
        grid_shape=grid_shape,
        effective_fps=float(effective_fps),
        window_frames=int(params.window_frames),
        cutoff_hz=float(params.cutoff_hz),
        basis_mode_count=int(basis_mode_count),
        edge_frames_each_side=min(int(params.window_frames) // 2, int(n_frames)),
        total_samples=total,
        interior_samples=interior,
        edge_passthrough_samples=total - interior,
        integrated_samples=int(integrated_samples),
        invalid_target_samples=int(invalid_target_samples),
        insufficient_information_samples=int(insufficient_information_samples),
        large_correction_fallback_samples=int(
            large_correction_fallback_samples
        ),
        large_correction_fallback_frames=int(
            large_correction_fallback_frames
        ),
        maximum_proposed_correction_from_raw_px=float(
            maximum_proposed_correction_from_raw_px
        ),
        rebuilt_frames=int(rebuilt_frames),
        effective_spatial_chunk_points=int(effective_spatial_chunk_points),
        effective_center_chunk_size=int(effective_center_chunk_size),
        estimated_output_working_bytes=int(estimated_output_working_bytes),
        estimated_track_chunk_bytes=int(estimated_track_chunk_bytes),
        estimated_solver_chunk_bytes=int(estimated_solver_chunk_bytes),
        bypass_reason=bypass_reason,
    )


def apply_confidence_temporal_integration(
    results: List[DICResult],
    params: ConfidenceTemporalIntegrationParameters,
    *,
    effective_fps: float,
    step_size: float = 1.0,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    measure: str = "engineering",
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> tuple[List[DICResult], TemporalIntegrationDiagnostics]:
    """Integrate existing DIC u/v tracks using scalar confidence.

    ``results`` must be ordered at a uniform sampling rate ``effective_fps``
    (frames per second), with matching grids tracking the same points. The
    caller supplies this rate after any frame subsampling; frame timestamps
    and grid correspondence are not checked here. Displacements and grid
    coordinates are in pixels. Spatial arguments are passed to
    ``strain_fields_and_jacobian_from_displacement`` for strain reconstruction.

    The first and last ``window_frames // 2`` frames keep their displacements.
    At an interior point, a non-finite target displacement remains non-finite.
    If too few reliable rows or a rank-deficient fit prevents integration, the
    original target displacement passes through bit-for-bit.  A numerically
    valid fit also passes through the raw target when its u/v correction is
    more than two pixels. The enabled estimate always uses grid strain,
    including on frames that retain their raw displacements.
    ``rebuilt_frames`` counts frames with temporally integrated displacements.

    The function is transactional: cancellation raises
    :class:`TemporalIntegrationCancelled` and never mutates ``results`` or any
    contained array.  ``progress_callback`` receives ``(stage, done, total)``;
    the stages are ``"integrate"`` (spatial points) and ``"rebuild"``
    (frames).
    """

    if not isinstance(params, ConfidenceTemporalIntegrationParameters):
        raise TypeError("params must be ConfidenceTemporalIntegrationParameters")
    if not params.enabled:
        grid_shape = _result_grid_shape(results)
        return results, _diagnostics(
            n_frames=len(results),
            grid_shape=grid_shape,
            effective_fps=float(effective_fps),
            params=params,
            basis_mode_count=0,
            bypass_reason="disabled",
        )

    _raise_if_cancelled(cancel_check)
    fps = float(effective_fps)
    window = int(params.window_frames)
    mode_count = temporal_mode_count(
        window, fps, float(params.cutoff_hz),
    )
    if mode_count != window and mode_count > MAX_DCT_MODE_COUNT:
        raise TemporalIntegrationResourceError(
            f"temporal request retains {mode_count} DCT modes, above the "
            f"fixed safety limit of {MAX_DCT_MODE_COUNT}"
        )
    if not results:
        return results, _diagnostics(
            n_frames=0,
            grid_shape=(0, 0),
            effective_fps=fps,
            params=params,
            basis_mode_count=mode_count,
            bypass_reason="empty_results",
        )

    rows, cols = _validate_result_shapes(results)
    n_frames = len(results)
    def with_grid_strain(result, u, v):
        exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(
            u, v, step_size, displacement_smoothing_sigma=displacement_smoothing_sigma,
            strain_window=strain_window, disp_reg_lambda=disp_reg_lambda, measure=measure,
        )
        return dataclasses.replace(
            result, exx=np.asarray(exx, dtype=result.exx.dtype),
            eyy=np.asarray(eyy, dtype=result.eyy.dtype),
            exy=np.asarray(exy, dtype=result.exy.dtype),
            inplane_jacobian=np.asarray(jacobian, dtype=result.exx.dtype),
            affine_dudx=None, affine_dudy=None, affine_dvdx=None, affine_dvdy=None,
            strain_from_affine=False, rematch_evidence=None,
        )

    def grid_passthrough(result):
        if result.strain_from_affine:
            _raise_if_cancelled(cancel_check)
            return with_grid_strain(result, result.u, result.v)
        if any(a is not None for a in (result.affine_dudx, result.affine_dudy,
                                       result.affine_dvdx, result.affine_dvdy)):
            return dataclasses.replace(
                result, affine_dudx=None, affine_dudy=None, affine_dvdx=None,
                affine_dvdy=None, rematch_evidence=None,
            )
        return result

    def passthrough_series():
        converted = [grid_passthrough(result) for result in results]
        return results if all(a is b for a, b in zip(converted, results)) else converted

    if mode_count == window:
        return passthrough_series(), _diagnostics(
            n_frames=len(results),
            grid_shape=(rows, cols),
            effective_fps=fps,
            params=params,
            basis_mode_count=mode_count,
            bypass_reason="all_dct_modes_raw_passthrough",
        )
    point_count = rows * cols
    half_window = window // 2
    centre_count = n_frames - 2 * half_window
    if centre_count <= 0:
        return passthrough_series(), _diagnostics(
            n_frames=n_frames,
            grid_shape=(rows, cols),
            effective_fps=fps,
            params=params,
            basis_mode_count=mode_count,
            bypass_reason="sequence_shorter_than_window",
        )

    resource_plan = _resource_plan(
        results,
        params,
        n_frames=n_frames,
        point_count=point_count,
        centre_count=centre_count,
        window_frames=window,
        mode_count=mode_count,
    )
    basis = _dct_bandlimited_basis(
        window, fps, float(params.cutoff_hz),
    )
    if basis.shape[1] != mode_count:
        raise RuntimeError("temporal mode preflight and basis differ")

    # Store full-sequence u/v outputs and a time/grid application mask.
    # Confidence and solver arrays use spatial chunks; frame flags and rebuilt
    # DICResult arrays are allocated separately.
    out_u = np.stack([np.asarray(result.u) for result in results], axis=0)
    out_v = np.stack([np.asarray(result.v) for result in results], axis=0)
    out_u_flat = out_u.reshape(n_frames, point_count)
    out_v_flat = out_v.reshape(n_frames, point_count)
    integrated_mask = np.zeros((n_frames, point_count), dtype=bool)

    integrated_samples = 0
    invalid_target_samples = 0
    insufficient_information_samples = 0
    large_correction_fallback_samples = 0
    large_correction_frame_mask = np.zeros(n_frames, dtype=bool)
    maximum_proposed_correction_from_raw_px = 0.0
    spatial_chunk = resource_plan.spatial_chunk_points
    centre_chunk = resource_plan.center_chunk_size

    _emit_progress(progress_callback, "integrate", 0, point_count)
    for point_start in range(0, point_count, spatial_chunk):
        _raise_if_cancelled(cancel_check)
        point_stop = min(point_start + spatial_chunk, point_count)
        u_tracks = np.stack([
            np.asarray(result.u).reshape(-1)[point_start:point_stop]
            for result in results
        ], axis=0).astype(np.float64, copy=False)
        v_tracks = np.stack([
            np.asarray(result.v).reshape(-1)[point_start:point_stop]
            for result in results
        ], axis=0).astype(np.float64, copy=False)
        corr_tracks = np.stack([
            np.asarray(result.correlation).reshape(-1)[point_start:point_stop]
            for result in results
        ], axis=0).astype(np.float64, copy=False)
        tracks = np.stack((u_tracks, v_tracks), axis=2)
        path_windows = np.moveaxis(
            np.lib.stride_tricks.sliding_window_view(
                tracks, window_shape=window, axis=0,
            ),
            -1,
            2,
        )
        correlation_windows = np.lib.stride_tricks.sliding_window_view(
            corr_tracks, window_shape=window, axis=0,
        )

        for centre_start in range(0, centre_count, centre_chunk):
            _raise_if_cancelled(cancel_check)
            centre_stop = min(centre_start + centre_chunk, centre_count)
            current_paths = path_windows[centre_start:centre_stop]
            estimates, good = (
                _solve_scalar_confidence_windows(
                    current_paths,
                    correlation_windows[centre_start:centre_stop],
                    basis,
                )
            )
            target_valid = np.all(
                np.isfinite(current_paths[:, :, half_window, :]), axis=2,
            )
            solver_accepted = good & target_valid
            raw_centres = current_paths[:, :, half_window, :]
            correction_px = np.hypot(
                estimates[:, :, 0] - raw_centres[:, :, 0],
                estimates[:, :, 1] - raw_centres[:, :, 1],
            )
            if np.any(solver_accepted):
                maximum_proposed_correction_from_raw_px = max(
                    maximum_proposed_correction_from_raw_px,
                    float(np.max(correction_px[solver_accepted])),
                )
            correction_ok = (
                np.isfinite(correction_px)
                & (correction_px <= MAX_ACCEPTED_CORRECTION_FROM_RAW_PX)
            )
            large_correction_fallback = solver_accepted & ~correction_ok
            accepted = solver_accepted & correction_ok
            destination = slice(
                centre_start + half_window,
                centre_stop + half_window,
            )
            destination_u = out_u_flat[
                destination, point_start:point_stop
            ]
            destination_v = out_v_flat[
                destination, point_start:point_stop
            ]
            destination_u[accepted] = estimates[:, :, 0][accepted]
            destination_v[accepted] = estimates[:, :, 1][accepted]
            integrated_mask[
                destination, point_start:point_stop
            ] = accepted
            integrated_samples += int(np.count_nonzero(accepted))
            invalid_target_samples += int(np.count_nonzero(~target_valid))
            insufficient_information_samples += int(
                np.count_nonzero(target_valid & ~good)
            )
            large_correction_fallback_samples += int(
                np.count_nonzero(large_correction_fallback)
            )
            fallback_centres = np.flatnonzero(
                np.any(large_correction_fallback, axis=1)
            )
            large_correction_frame_mask[
                fallback_centres + centre_start + half_window
            ] = True

        _emit_progress(
            progress_callback, "integrate", point_stop, point_count,
        )

    if (
        integrated_samples
        + invalid_target_samples
        + insufficient_information_samples
        + large_correction_fallback_samples
        != centre_count * point_count
    ):
        raise RuntimeError("temporal fallback diagnostics do not partition")

    if integrated_samples == 0:
        return passthrough_series(), _diagnostics(
            n_frames=n_frames,
            grid_shape=(rows, cols),
            effective_fps=fps,
            params=params,
            basis_mode_count=basis.shape[1],
            integrated_samples=0,
            invalid_target_samples=invalid_target_samples,
            insufficient_information_samples=insufficient_information_samples,
            large_correction_fallback_samples=(
                large_correction_fallback_samples
            ),
            large_correction_fallback_frames=int(
                np.count_nonzero(large_correction_frame_mask)
            ),
            maximum_proposed_correction_from_raw_px=(
                maximum_proposed_correction_from_raw_px
            ),
            effective_spatial_chunk_points=spatial_chunk,
            effective_center_chunk_size=centre_chunk,
            estimated_output_working_bytes=(
                resource_plan.estimated_output_working_bytes
            ),
            estimated_track_chunk_bytes=(
                resource_plan.estimated_track_chunk_bytes
            ),
            estimated_solver_chunk_bytes=(
                resource_plan.estimated_solver_chunk_bytes
            ),
            bypass_reason="no_integrable_samples",
        )

    output = list(results)
    rebuilt_frames = 0
    rebuild_stride = max(1, n_frames // 100)
    _emit_progress(progress_callback, "rebuild", 0, n_frames)
    for frame_index, result in enumerate(results):
        _raise_if_cancelled(cancel_check)
        frame_integrated = integrated_mask[frame_index].reshape(rows, cols)
        if np.any(frame_integrated):
            displacement_dtype = np.asarray(result.displacements).dtype
            uf = np.asarray(out_u[frame_index], dtype=displacement_dtype)
            vf = np.asarray(out_v[frame_index], dtype=displacement_dtype)
            raw_u = np.asarray(result.u, dtype=np.float64)
            raw_v = np.asarray(result.v, dtype=np.float64)
            gx_candidate = (
                np.asarray(result.grid_x, dtype=np.float64)
                - np.where(np.isfinite(raw_u), raw_u, 0.0)
                + np.asarray(uf, dtype=np.float64)
            )
            gy_candidate = (
                np.asarray(result.grid_y, dtype=np.float64)
                - np.where(np.isfinite(raw_v), raw_v, 0.0)
                + np.asarray(vf, dtype=np.float64)
            )
            # A rank/quality fallback retains its raw tracked coordinate
            # exactly.  Rebuilding the candidate for every finite point would
            # introduce avoidable subtract/add round-off at passthrough points.
            grid_x = np.where(
                frame_integrated & np.isfinite(uf),
                gx_candidate,
                result.grid_x,
            )
            grid_y = np.where(
                frame_integrated & np.isfinite(vf),
                gy_candidate,
                result.grid_y,
            )
            output[frame_index] = dataclasses.replace(
                with_grid_strain(result, uf, vf),
                displacements=np.stack((uf, vf), axis=-1),
                grid_x=np.asarray(grid_x, dtype=np.asarray(result.grid_x).dtype),
                grid_y=np.asarray(grid_y, dtype=np.asarray(result.grid_y).dtype),
                backend=(result.backend or "") + BACKEND_TAG,
            )
            rebuilt_frames += 1
        else:
            output[frame_index] = grid_passthrough(result)
        completed = frame_index + 1
        if completed % rebuild_stride == 0 or completed == n_frames:
            _emit_progress(
                progress_callback, "rebuild", completed, n_frames,
            )

    diagnostics = _diagnostics(
        n_frames=n_frames,
        grid_shape=(rows, cols),
        effective_fps=fps,
        params=params,
        basis_mode_count=basis.shape[1],
        integrated_samples=integrated_samples,
        invalid_target_samples=invalid_target_samples,
        insufficient_information_samples=insufficient_information_samples,
        large_correction_fallback_samples=(
            large_correction_fallback_samples
        ),
        large_correction_fallback_frames=int(
            np.count_nonzero(large_correction_frame_mask)
        ),
        maximum_proposed_correction_from_raw_px=(
            maximum_proposed_correction_from_raw_px
        ),
        rebuilt_frames=rebuilt_frames,
        effective_spatial_chunk_points=spatial_chunk,
        effective_center_chunk_size=centre_chunk,
        estimated_output_working_bytes=(
            resource_plan.estimated_output_working_bytes
        ),
        estimated_track_chunk_bytes=(
            resource_plan.estimated_track_chunk_bytes
        ),
        estimated_solver_chunk_bytes=(
            resource_plan.estimated_solver_chunk_bytes
        ),
    )
    return output, diagnostics


__all__ = [
    "ALGORITHM_VERSION",
    "BACKEND_TAG",
    "CONFIDENCE_MODEL",
    "ConfidenceTemporalIntegrationParameters",
    "FULL_6X6_INFORMATION_EQUIVALENT",
    "LEGACY_ALGORITHM_VERSIONS",
    "MAX_DCT_MODE_COUNT",
    "MAX_ACCEPTED_CORRECTION_FROM_RAW_PX",
    "METHOD_ID",
    "NORMAL_EIGENVALUE_RELATIVE_TOLERANCE",
    "PEAK_RESELECTION",
    "TemporalIntegrationCancelled",
    "TemporalIntegrationDiagnostics",
    "TemporalIntegrationResourceError",
    "apply_confidence_temporal_integration",
    "temporal_mode_count",
]
