"""Estimate detector-fixed image components and repair selected DIC cells.

A static layer is an intensity pattern that remains at the same detector
coordinates while specimen texture moves. This module estimates candidate
fixed patterns from an image sequence and checks their motion before use.

The working model is additive::

    I(x, t) = S(x, t) + C(x) + n(x, t)

Here S is the moving specimen signal, C is the fixed component, and n is
residual noise. Whether an additive model is suitable depends on image
formation and preprocessing; the module does not convert intensities to
logarithmic or absorbance values.

The default estimate uses a temporal median, then removes a local spatial
baseline. Residual thresholds, alternating-frame consistency, and motion
checks select candidate fixed structure. These checks can retain specimen
texture and do not establish that a pattern is contamination.

The image correction is::

    I_corrected = I - strength * mask * delta

The continuous mask in [0, 1] compares temporal intensity variation with
spatial contrast. It controls subtraction strength; it is not a probability
or a DIC confidence score. The same correction is used for reference and
current frames, followed by restoration of the input dtype and integer
clipping where needed.

After DIC, optional cell repair requires candidate overlap, a local
correlation deficit, and a displacement outlier. The outlier check is the
neighborhood-median variant documented in :mod:`src.core.correction`.
Selected displacements are replaced by local polynomial estimates and their
strain fields are updated.

Both operations can alter real specimen signals. This research feature is
off by default; see Detailed Manual, section 6.10 (Lab Mode), for its
measurement limits.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Small, serializable execution metadata.  Large correction arrays remain in
# ``params.extra`` only for the running analysis and are never written to a
# project preset.
STATIC_LAYER_FAILURE_REASON_KEY = "preprocess_static_layer_failure_reason"
GHOST_CELL_REPAIR_DIAGNOSTICS_KEY = "ghost_cell_repair_diagnostics"
STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY = "static_layer_product_diagnostics"

_STATIC_LAYER_EXECUTION_RESULT_KEYS = (
    STATIC_LAYER_FAILURE_REASON_KEY,
    GHOST_CELL_REPAIR_DIAGNOSTICS_KEY,
    STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY,
    "static_layer",
    "motion_mask",
    "static_layer_candidates",
    "static_layer_candidates_raw",
    "static_layer_verified",
    "static_layer_verification",
    "static_layer_candidate_min_overlap_fraction",
    "static_layer_min_correlation_deficit",
    "static_layer_convergence",
)


def _clear_static_layer_execution_results(extra: Dict[str, Any]) -> None:
    """Remove every result owned by a previous static-layer execution."""
    for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS:
        extra.pop(key, None)


def _small_static_layer_product_diagnostics(
    extra: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Extract the small, JSON-safe product decision from runtime details."""
    verification = extra.get("static_layer_verification")
    if not isinstance(verification, dict):
        return None
    policy = verification.get("product_policy")
    gate = verification.get("whole_stack_background_support")
    if not isinstance(policy, dict) or not isinstance(gate, dict):
        return None

    policy_id = policy.get("policy_id")
    region_scales = policy.get("region_scales")
    region_detect_sigma = policy.get("region_detect_sigma")
    legacy_detect_sigma = policy.get("legacy_detect_sigma")
    source_clip_sigma = policy.get("source_clip_sigma")
    region_count = policy.get("region_candidate_pixel_count")
    combined_count = policy.get("combined_candidate_pixel_count")
    gate_version = policy.get("background_support_gate_version")
    check_indices = policy.get("check_frame_indices")
    details_mode = policy.get("details_mode")
    comotion_gate_version = policy.get("material_comotion_gate_version")
    comotion_threshold = policy.get("material_comotion_advantage_threshold")
    comotion_max_checks = policy.get("material_comotion_max_check_frames")
    comotion_required_check_count = policy.get(
        "material_comotion_required_check_frame_count"
    )
    comotion_min_fraction = policy.get(
        "material_comotion_min_reliable_fraction"
    )
    comotion_min_checks = policy.get(
        "material_comotion_min_reliable_check_count"
    )
    comotion_coverage_fraction = policy.get(
        "material_comotion_required_coverage_fraction"
    )
    comotion_min_span = policy.get(
        "material_comotion_min_trajectory_span_px"
    )
    comotion_check_indices = policy.get(
        "material_comotion_check_frame_indices"
    )
    comotion_requested_check_indices = policy.get(
        "material_comotion_requested_check_frame_indices"
    )
    comotion_crossfit_fold_count = policy.get(
        "material_comotion_crossfit_fold_count"
    )
    comotion_min_crossfit_partition_count = policy.get(
        "material_comotion_min_crossfit_partition_count"
    )
    comotion_crossfit_definition = policy.get(
        "material_comotion_crossfit_definition"
    )
    comotion_crossfit_anchor_selection = policy.get(
        "material_comotion_crossfit_anchor_selection"
    )
    comotion_crossfit_combination = policy.get(
        "material_comotion_crossfit_combination"
    )
    comotion_crossfit_reliability_scope = policy.get(
        "material_comotion_crossfit_reliability_scope"
    )
    comotion_validation_status = policy.get(
        "material_comotion_validation_status"
    )
    comotion_policy_origin = policy.get("material_comotion_policy_origin")
    gate_passed = gate.get("passed")
    gate_reason = gate.get("reason")

    finite_float_fields = (
        region_detect_sigma, legacy_detect_sigma, source_clip_sigma,
    )
    if type(policy_id) is not str or not policy_id:
        return None
    if not (
        type(region_scales) is list
        and all(
            type(value) is float and math.isfinite(value)
            for value in region_scales
        )
    ):
        return None
    if not all(
        type(value) is float and math.isfinite(value)
        for value in finite_float_fields
    ):
        return None
    if not (
        type(region_count) is int
        and region_count >= 0
        and type(combined_count) is int
        and combined_count >= 0
        and type(gate_version) is int
        and gate_version > 0
    ):
        return None
    if not (
        type(check_indices) is list
        and all(type(value) is int for value in check_indices)
        and len(set(check_indices)) == len(check_indices)
    ):
        return None
    if type(details_mode) is not str or not details_mode:
        return None
    if type(gate_passed) is not bool:
        return None
    if type(gate_reason) is not str or not gate_reason:
        return None

    # Optional for backward compatibility with execution diagnostics written
    # before the material co-motion gate existed.  A partially present policy
    # is invalid; a fully absent one remains readable.
    comotion_values = (
        comotion_gate_version, comotion_threshold, comotion_max_checks,
        comotion_required_check_count,
        comotion_min_fraction, comotion_min_checks,
        comotion_coverage_fraction, comotion_min_span,
        comotion_check_indices, comotion_requested_check_indices,
        comotion_validation_status, comotion_policy_origin,
    )
    has_comotion_policy = any(value is not None for value in comotion_values)
    if has_comotion_policy:
        if not (
            type(comotion_gate_version) is int
            and comotion_gate_version > 0
            and type(comotion_threshold) is float
            and math.isfinite(comotion_threshold)
            and comotion_threshold >= 0.0
            and type(comotion_max_checks) is int
            and comotion_max_checks >= 4
            and (
                comotion_required_check_count is None
                or (
                    type(comotion_required_check_count) is int
                    and comotion_required_check_count == comotion_max_checks
                )
            )
            and type(comotion_min_fraction) is float
            and math.isfinite(comotion_min_fraction)
            and 0.0 < comotion_min_fraction <= 1.0
            and type(comotion_min_checks) is int
            and comotion_min_checks >= 4
            and type(comotion_coverage_fraction) is float
            and math.isfinite(comotion_coverage_fraction)
            and 0.0 < comotion_coverage_fraction <= 1.0
            and type(comotion_min_span) is float
            and math.isfinite(comotion_min_span)
            and comotion_min_span >= 0.0
            and type(comotion_check_indices) is list
            and all(type(value) is int for value in comotion_check_indices)
            and len(set(comotion_check_indices)) == len(comotion_check_indices)
            and type(comotion_validation_status) is str
            and bool(comotion_validation_status)
            and (
                comotion_policy_origin is None
                or (
                    type(comotion_policy_origin) is str
                    and bool(comotion_policy_origin)
                )
            )
        ):
            return None

    if comotion_requested_check_indices is not None:
        if not (
            type(comotion_requested_check_indices) is list
            and all(
                type(value) is int
                for value in comotion_requested_check_indices
            )
            and len(set(comotion_requested_check_indices))
            == len(comotion_requested_check_indices)
        ):
            return None
    crossfit_values = (
        comotion_crossfit_fold_count,
        comotion_min_crossfit_partition_count,
        comotion_crossfit_definition,
        comotion_crossfit_anchor_selection,
        comotion_crossfit_combination,
        comotion_crossfit_reliability_scope,
    )
    has_crossfit_policy = any(value is not None for value in crossfit_values)
    if has_crossfit_policy:
        if not (
            has_comotion_policy
            and type(comotion_crossfit_fold_count) is int
            and comotion_crossfit_fold_count == 2
            and type(comotion_min_crossfit_partition_count) is int
            and comotion_min_crossfit_partition_count >= 2
            and type(comotion_crossfit_definition) is str
            and bool(comotion_crossfit_definition)
            and type(comotion_crossfit_anchor_selection) is str
            and bool(comotion_crossfit_anchor_selection)
            and type(comotion_crossfit_combination) is str
            and bool(comotion_crossfit_combination)
            and type(comotion_crossfit_reliability_scope) is str
            and bool(comotion_crossfit_reliability_scope)
        ):
            return None

    out = {
        "policy_id": policy_id,
        "region_scales": [float(value) for value in region_scales],
        "region_detect_sigma": float(region_detect_sigma),
        "legacy_detect_sigma": float(legacy_detect_sigma),
        "source_clip_sigma": float(source_clip_sigma),
        "region_candidate_pixel_count": int(region_count),
        "combined_candidate_pixel_count": int(combined_count),
        "background_support_gate_version": int(gate_version),
        "check_frame_indices": [int(value) for value in check_indices],
        "details_mode": details_mode,
        "whole_stack_gate_passed": gate_passed,
        "whole_stack_gate_reason": gate_reason,
    }
    if has_comotion_policy:
        out.update({
            "material_comotion_gate_version": int(comotion_gate_version),
            "material_comotion_advantage_threshold": float(
                comotion_threshold
            ),
            "material_comotion_max_check_frames": int(comotion_max_checks),
            "material_comotion_min_reliable_fraction": float(
                comotion_min_fraction
            ),
            "material_comotion_min_reliable_check_count": int(
                comotion_min_checks
            ),
            "material_comotion_required_coverage_fraction": float(
                comotion_coverage_fraction
            ),
            "material_comotion_min_trajectory_span_px": float(
                comotion_min_span
            ),
            "material_comotion_check_frame_indices": [
                int(value) for value in comotion_check_indices
            ],
            "material_comotion_validation_status": (
                comotion_validation_status
            ),
        })
        if comotion_required_check_count is not None:
            out["material_comotion_required_check_frame_count"] = int(
                comotion_required_check_count
            )
        if comotion_policy_origin is not None:
            out["material_comotion_policy_origin"] = comotion_policy_origin
        if comotion_requested_check_indices is not None:
            out["material_comotion_requested_check_frame_indices"] = [
                int(value) for value in comotion_requested_check_indices
            ]
        if has_crossfit_policy:
            out.update({
                "material_comotion_crossfit_fold_count": int(
                    comotion_crossfit_fold_count
                ),
                "material_comotion_min_crossfit_partition_count": int(
                    comotion_min_crossfit_partition_count
                ),
                "material_comotion_crossfit_definition": (
                    comotion_crossfit_definition
                ),
                "material_comotion_crossfit_anchor_selection": (
                    comotion_crossfit_anchor_selection
                ),
                "material_comotion_crossfit_combination": (
                    comotion_crossfit_combination
                ),
                "material_comotion_crossfit_reliability_scope": (
                    comotion_crossfit_reliability_scope
                ),
            })
    return out


def static_layer_execution_preset(
    preset: Dict[str, Any], params: Any,
) -> Dict[str, Any]:
    """Return a preset whose ghost-removal fields describe what actually ran.

    The GUI checkbox records the requested setting, but a failed estimation
    switches the runtime parameter OFF.  The saved preset records that
    effective value and the failure reason, so it does not describe an
    uncorrected result as produced with removal enabled.
    """
    out = dict(preset)
    # Start from a result-free copy.  This prevents runtime arrays and stale
    # small diagnostics in an input preset from being serialized.  Only the
    # current execution's validated scalar records are added back below.
    _clear_static_layer_execution_results(out)
    if params is None:
        return out
    out["preprocess_static_layer"] = bool(
        getattr(params, "preprocess_static_layer", False)
    )
    extra = getattr(params, "extra", None) or {}
    reason = str(extra.get(STATIC_LAYER_FAILURE_REASON_KEY, "")).strip()
    if reason:
        out[STATIC_LAYER_FAILURE_REASON_KEY] = reason
    else:
        out.pop(STATIC_LAYER_FAILURE_REASON_KEY, None)
    repair_diagnostics = extra.get(GHOST_CELL_REPAIR_DIAGNOSTICS_KEY)
    if isinstance(repair_diagnostics, dict):
        # Keep only the small, JSON-serializable execution record.  The image
        # masks and correction arrays in ``params.extra`` remain runtime-only.
        out[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] = dict(repair_diagnostics)
    else:
        out.pop(GHOST_CELL_REPAIR_DIAGNOSTICS_KEY, None)
    product_diagnostics = _small_static_layer_product_diagnostics(extra)
    if product_diagnostics is not None:
        out[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY] = product_diagnostics
    else:
        out.pop(STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY, None)
    return out


# ------------------------------------------------------------------
# Basic helpers
# ------------------------------------------------------------------

def _to_gray_f32(frame: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale input to a grayscale float32 array."""
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame.astype(np.float32, copy=False)


def _sample_indices(total: int, k: int) -> np.ndarray:
    """Return an index array picking k evenly spaced frames (at least 2) out of total."""
    k = max(2, min(int(k), int(total)))
    return np.linspace(0, total - 1, k, dtype=int)


def sample_stack(loader, k_frames: int = 32) -> np.ndarray:
    """Sample evenly spaced frames and return a (K, H, W) float32 array.

    The loader supplies total_frames() and get_frame(index). Frames returned
    as None are skipped; fewer than two readable frames raises an exception.
    """
    total = int(loader.total_frames())
    if total < 2:
        raise ValueError("静的層推定には 2 フレーム以上が必要です (got %d)" % total)
    idxs = _sample_indices(total, k_frames)
    frames = []
    for i in idxs:
        f = loader.get_frame(int(i))
        if f is None:
            continue
        frames.append(_to_gray_f32(f))
    if len(frames) < 2:
        raise RuntimeError("静的層推定: サンプルフレームを 2 枚以上読めませんでした")
    return np.stack(frames, axis=0)


# ------------------------------------------------------------------
# Temporal intensity-variation gate
# ------------------------------------------------------------------

def _speckle_contrast(stack: np.ndarray, hp_sigma: float = 12.0) -> float:
    """Estimate spatial intensity contrast from high-pass sample frames.

    For each selected frame, subtract a Gaussian baseline and compute 1.4826
    times its median absolute deviation (MAD). This factor corresponds to a
    normal-distribution standard deviation. Return the median across selected
    frames, with a positive floor for subsequent division. The result is a
    contrast estimate, not a bound on temporal intensity variation.
    """
    n = stack.shape[0]
    step = max(1, n // 8)
    vals = []
    for f in stack[::step]:
        hp = f - cv2.GaussianBlur(f, (0, 0), float(hp_sigma))
        mad = float(np.median(np.abs(hp - np.median(hp))))
        # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
        # https://doi.org/10.1080/01621459.1993.10476408
        vals.append(1.4826 * mad)
    c = float(np.median(vals)) if vals else 0.0
    return c if c > 1e-6 else 1e-6


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def compute_motion_confidence_from_stack(
    stack: np.ndarray,
    *,
    lo_ratio: float = 0.35,
    hi_ratio: float = 0.60,
    hp_sigma: float = 12.0,
) -> np.ndarray:
    """Return an intensity-variation gate in [0, 1] for a (K, H, W) stack.

    Divide each pixel's temporal standard deviation by the estimated spatial
    contrast, then apply smoothstep between lo_ratio and hi_ratio. Larger
    ratios give larger weights. Motion, noise, and illumination changes can
    all affect this ratio; it does not directly measure displacement or prove
    that low-weight regions contain stationary specimen texture.
    """
    s = np.asarray(stack, dtype=np.float32)
    T = s.std(axis=0)
    C = _speckle_contrast(s, hp_sigma=hp_sigma)
    sweep = T / C
    denom = max(float(hi_ratio) - float(lo_ratio), 1e-6)
    return _smoothstep((sweep - float(lo_ratio)) / denom)


# ------------------------------------------------------------------
# Static-layer (removal map delta) estimation
# ------------------------------------------------------------------

def _local_median_2d(img: np.ndarray, k: int) -> np.ndarray:
    """Approximate a local median using a range-normalized uint8 image.

    Apply cv2.medianBlur with an odd kernel of at least three pixels, then
    restore the original intensity range as float32. The uint8 conversion
    introduces quantization with an intensity step of (maximum - minimum)/255.
    """
    k = max(3, int(k))
    if k % 2 == 0:
        k += 1
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-6:
        return np.full_like(img, lo, dtype=np.float32)
    u8 = np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    mb = cv2.medianBlur(u8, k).astype(np.float32)
    return mb / 255.0 * (hi - lo) + lo


def _auto_baseline_size(shape: Tuple[int, int]) -> int:
    """Choose an odd baseline kernel, about one sixth of the shorter side.

    The result is clamped to 41..121 pixels. This heuristic does not infer
    the physical size of contamination or specimen features.
    """
    k = int(min(shape) // 6)
    k = max(41, min(121, k))
    return k + 1 if k % 2 == 0 else k


def _tile_noise_map(D: np.ndarray, n_tiles: int = 8) -> np.ndarray:
    """Interpolate a local residual-scale map from tiled MAD estimates.

    Each tile uses 1.4826 times its median absolute deviation. Clip tile
    values to 0.25..1.5 times their median before bilinear interpolation.
    Residual specimen texture and contamination can both affect this scale.
    """
    H, W = D.shape
    th = max(32, H // n_tiles)
    tw = max(32, W // n_tiles)
    nh = (H + th - 1) // th
    nw = (W + tw - 1) // tw
    grid = np.zeros((nh, nw), np.float32)
    for i in range(nh):
        for j in range(nw):
            t = D[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            if t.size:
                # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
                # https://doi.org/10.1080/01621459.1993.10476408
                grid[i, j] = 1.4826 * float(np.median(np.abs(t - np.median(t))))
    g_med = float(np.median(grid)) + 1e-6
    grid = np.clip(grid, 0.25 * g_med, 1.5 * g_med)
    return cv2.resize(grid, (W, H), interpolation=cv2.INTER_LINEAR)


def _multiscale_region_candidates(
    residuals: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    scales: Tuple[float, ...],
    detect_sigma: float,
    source_clip_sigma: float,
    return_details: bool = False,
):
    """Find residual regions consistent across full and alternating-frame estimates.

    At each Gaussian scale, standardize each smoothed residual by its own
    local MAD scale. A candidate must exceed detect_sigma with the same sign
    in all three fields. Exclude a boundary of three Gaussian sigmas to avoid
    using reflected padding for detection.

    Before smoothing, clip each residual to source_clip_sigma times its raw
    local scale, limiting the influence of isolated peaks. Combine this mask
    with the unsmoothed detector before area filtering and dilation. The
    fields share images and neighboring pixels; their scores are screening
    statistics, not independent significance tests.
    """
    full, odd, even = (
        np.asarray(field, dtype=np.float32) for field in residuals
    )
    if full.shape != odd.shape or full.shape != even.shape or full.ndim != 2:
        raise ValueError("region residuals must be same-shaped 2-D arrays")

    H, W = full.shape
    union = np.zeros((H, W), dtype=bool)
    scale_masks = []
    score_details = []
    noise_details = []
    threshold = float(detect_sigma)
    clip_sigma = float(source_clip_sigma)
    aggregation_fields = []
    for field in (full, odd, even):
        raw_noise = _tile_noise_map(field).astype(np.float32, copy=False)
        clip_limit = clip_sigma * np.maximum(raw_noise, np.float32(1e-6))
        aggregation_fields.append(
            np.clip(field, -clip_limit, clip_limit).astype(
                np.float32, copy=False,
            )
        )

    for scale in scales:
        split_scores = []
        split_noises = []
        for field in aggregation_fields:
            smoothed = cv2.GaussianBlur(
                field, (0, 0), sigmaX=scale, sigmaY=scale,
                borderType=cv2.BORDER_REFLECT_101,
            ).astype(np.float32, copy=False)
            local_noise = _tile_noise_map(smoothed).astype(
                np.float32, copy=False,
            )
            score = np.divide(
                smoothed,
                np.maximum(local_noise, np.float32(1e-6)),
            ).astype(np.float32, copy=False)
            split_scores.append(score)
            split_noises.append(local_noise)

        score_full, score_odd, score_even = split_scores
        same_positive = (
            (score_full > 0.0) & (score_odd > 0.0) & (score_even > 0.0)
        )
        same_negative = (
            (score_full < 0.0) & (score_odd < 0.0) & (score_even < 0.0)
        )
        scale_mask = (
            np.isfinite(score_full)
            & np.isfinite(score_odd)
            & np.isfinite(score_even)
            & (np.abs(score_full) > threshold)
            & (np.abs(score_odd) > threshold)
            & (np.abs(score_even) > threshold)
            & (same_positive | same_negative)
        )

        # Gaussian reflection changes the sampling distribution near an image
        # edge.  Do not claim a locally standardized detection where a full
        # three-sigma kernel footprint was unavailable.
        margin = int(np.ceil(3.0 * scale))
        if margin > 0:
            if 2 * margin >= H or 2 * margin >= W:
                scale_mask[:] = False
            else:
                scale_mask[:margin, :] = False
                scale_mask[-margin:, :] = False
                scale_mask[:, :margin] = False
                scale_mask[:, -margin:] = False

        union |= scale_mask
        if return_details:
            scale_masks.append(scale_mask.astype(bool, copy=True))
            score_details.append(np.stack(split_scores, axis=0))
            noise_details.append(np.stack(split_noises, axis=0))

    if not return_details:
        return union, None

    n_scales = len(scales)
    if n_scales:
        scale_mask_array = np.stack(scale_masks, axis=0)
        score_array = np.stack(score_details, axis=0).astype(
            np.float32, copy=False,
        )
        noise_array = np.stack(noise_details, axis=0).astype(
            np.float32, copy=False,
        )
    else:  # Return correctly shaped empty details when no scales are supplied.
        scale_mask_array = np.zeros((0, H, W), dtype=bool)
        score_array = np.zeros((0, 3, H, W), dtype=np.float32)
        noise_array = np.zeros((0, 3, H, W), dtype=np.float32)
    return union, {
        "region_mask": union.astype(bool, copy=True),
        "region_scale_mask": scale_mask_array,
        "region_score": score_array,
        "region_noise": noise_array,
        "region_settings": {
            "scales": [float(scale) for scale in scales],
            "detect_sigma": threshold,
            "split_order": ["full", "odd", "even"],
            "boundary_exclusion_sigma": 3.0,
            "source_clip_sigma": clip_sigma,
            "score_interpretation": "robust_screening_score_not_p_value",
            "multiple_scale_correction": "none",
        },
    }


def build_static_correction_from_stack(
    stack: np.ndarray,
    *,
    method: str = "median",
    lo_ratio: float = 0.35,
    hi_ratio: float = 0.60,
    hp_sigma: float = 12.0,
    detect_sigma: float = 4.0,
    dilate: int = 1,
    min_area: int = 4,
    baseline_size: int = 0,
    return_details: bool = False,
    lightweight_details: bool = False,
    region_scales: Tuple[float, ...] = (),
    region_detect_sigma: float = 4.0,
):
    """Estimate a subtraction map and motion gate from a (K, H, W) stack.

    Use the temporal median, or the 20th percentile when method='percentile',
    and subtract a local spatial median. With positive detect_sigma, retain
    residuals exceeding that multiple of the local MAD scale. With at least
    four frames, also require agreement between alternating-frame estimates.
    Non-positive detect_sigma bypasses this screening.

    Optional region_scales, given as Gaussian sigmas in pixels, add spatially
    smoothed candidates consistent across the full and alternating-frame
    estimates. This route is disabled by default. Neither detector separates
    specimen texture from contamination conclusively; motion verification
    is performed separately by verify_static_blobs.

    Returns
    -------
    delta : (H, W) float32
        Estimated subtraction map, zero outside selected regions when
        screening is enabled.
    mask : (H, W) float32
        Continuous subtraction weight in [0, 1], not a DIC confidence score.
    details : dict, optional
        Returned only when return_details=True. With lightweight_details,
        retain the residual, noise map, and scalar region diagnostics while
        omitting per-scale score, noise, and mask arrays.
    """
    s = np.asarray(stack, dtype=np.float32)

    if region_scales is None:
        normalized_region_scales: Tuple[float, ...] = ()
    else:
        if isinstance(region_scales, (str, bytes)):
            raise ValueError(
                "region_scales must be a finite sequence of positive numbers"
            )
        try:
            normalized_region_scales = tuple(
                float(scale) for scale in region_scales
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "region_scales must be a finite sequence of positive numbers"
            ) from exc
    if normalized_region_scales:
        if not all(
            np.isfinite(scale) and scale > 0.0
            for scale in normalized_region_scales
        ):
            raise ValueError(
                "region_scales must contain only finite positive values"
            )
        try:
            normalized_region_detect_sigma = float(region_detect_sigma)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "region_detect_sigma must be finite and positive"
            ) from exc
        if (
            not np.isfinite(normalized_region_detect_sigma)
            or normalized_region_detect_sigma <= 0.0
        ):
            raise ValueError("region_detect_sigma must be finite and positive")
        try:
            legacy_detect_sigma = float(detect_sigma)
        except (TypeError, ValueError):
            legacy_detect_sigma = float("nan")
        normalized_source_clip_sigma = (
            legacy_detect_sigma
            if np.isfinite(legacy_detect_sigma) and legacy_detect_sigma > 0.0
            else normalized_region_detect_sigma
        )
    else:
        # Region thresholds are unused when no spatial scales are requested.
        normalized_region_detect_sigma = 0.0
        normalized_source_clip_sigma = 0.0

    def _layer_of(sub: np.ndarray) -> np.ndarray:
        if method == "percentile":
            return np.percentile(sub, 20.0, axis=0).astype(np.float32)
        if method == "median":
            return np.median(sub, axis=0).astype(np.float32)
        raise ValueError("method は 'median' | 'percentile' (got %r)" % method)

    layer = _layer_of(s)
    mask = compute_motion_confidence_from_stack(
        s, lo_ratio=lo_ratio, hi_ratio=hi_ratio, hp_sigma=hp_sigma
    )
    k = int(baseline_size) if baseline_size and baseline_size > 0 else _auto_baseline_size(layer.shape)
    delta_raw = (layer - _local_median_2d(layer, k)).astype(np.float32)

    if not (detect_sigma and detect_sigma > 0):
        if return_details:
            return delta_raw, mask, {
                "residual": delta_raw,
                "noise_map": np.ones_like(delta_raw, dtype=np.float32),
            }
        return delta_raw, mask

    noise_map = _tile_noise_map(delta_raw)

    def _detect(sub_layer: np.ndarray, factor: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return (local difference D, detected bool); flags outliers via local baseline + local noise floor."""
        d = (sub_layer - _local_median_2d(sub_layer, k)).astype(np.float32)
        return d, np.abs(d) > float(detect_sigma) * factor * noise_map

    hit_full = np.abs(delta_raw) > float(detect_sigma) * noise_map

    # Compare alternating-frame estimates, each with about K/2 samples.
    # Use a 0.7 threshold factor for each split and require matching signs.
    # Repeated specimen texture can also pass this screening rule.
    if s.shape[0] >= 4:
        da, ha = _detect(_layer_of(s[0::2]), factor=0.7)
        db, hb = _detect(_layer_of(s[1::2]), factor=0.7)
        consistent = hit_full & ha & hb & (np.sign(da) == np.sign(db))
    else:
        da = db = None
        consistent = hit_full

    region_details = None
    region_candidate_pixel_count = 0
    if normalized_region_scales:
        # The region route always requires two temporal splits.  Fewer than four
        # frames cannot provide robust odd/even estimates, so it contributes no
        # candidates rather than weakening the consistency requirement.
        if da is not None and db is not None:
            region_consistent, region_details = _multiscale_region_candidates(
                (delta_raw, da, db),
                scales=normalized_region_scales,
                detect_sigma=normalized_region_detect_sigma,
                source_clip_sigma=normalized_source_clip_sigma,
                return_details=bool(return_details and not lightweight_details),
            )
            region_candidate_pixel_count = int(np.count_nonzero(region_consistent))
            if return_details and region_details is None:
                region_details = {
                    "region_settings": {
                        "scales": [
                            float(scale) for scale in normalized_region_scales
                        ],
                        "detect_sigma": normalized_region_detect_sigma,
                        "split_order": ["full", "odd", "even"],
                        "boundary_exclusion_sigma": 3.0,
                        "source_clip_sigma": normalized_source_clip_sigma,
                        "score_interpretation": (
                            "robust_screening_score_not_p_value"
                        ),
                        "multiple_scale_correction": "none",
                    },
                }
            consistent = consistent | region_consistent
        elif return_details:
            H, W = delta_raw.shape
            n_scales = len(normalized_region_scales)
            region_details = {
                "region_settings": {
                    "scales": [
                        float(scale) for scale in normalized_region_scales
                    ],
                    "detect_sigma": normalized_region_detect_sigma,
                    "split_order": ["full", "odd", "even"],
                    "boundary_exclusion_sigma": 3.0,
                    "source_clip_sigma": normalized_source_clip_sigma,
                    "score_interpretation": (
                        "robust_screening_score_not_p_value"
                    ),
                    "multiple_scale_correction": "none",
                    "eligible": False,
                    "reason": "requires_at_least_four_frames",
                },
            }
            if not lightweight_details:
                region_details.update(
                    {
                        "region_mask": np.zeros((H, W), dtype=bool),
                        "region_scale_mask": np.zeros(
                            (n_scales, H, W), dtype=bool,
                        ),
                        "region_score": np.zeros(
                            (n_scales, 3, H, W), dtype=np.float32,
                        ),
                        "region_noise": np.zeros(
                            (n_scales, 3, H, W), dtype=np.float32,
                        ),
                    }
                )

    contam = consistent.astype(np.uint8)
    # Remove isolated single-pixel peaks (chance coincidences of residual speckle) with
    # a minimum-area filter.
    if min_area and min_area > 1 and contam.any():
        num, labels, stats, _ = cv2.connectedComponentsWithStats(contam, 8)
        keep = np.zeros_like(contam)
        for lab in range(1, num):
            if stats[lab, cv2.CC_STAT_AREA] >= int(min_area):
                keep[labels == lab] = 1
        contam = keep
    if dilate and dilate > 0 and contam.any():
        k = int(dilate)
        kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
        contam = cv2.dilate(contam, kernel)
    delta = np.where(contam.astype(bool), delta_raw, np.float32(0.0)).astype(np.float32)
    if return_details:
        details = {
            "residual": delta_raw,
            "noise_map": noise_map.astype(np.float32, copy=False),
        }
        if region_details is not None:
            region_details["region_settings"].setdefault("eligible", True)
            details.update(region_details)
            details["details_mode"] = (
                "lightweight" if lightweight_details else "debug"
            )
            details["region_candidate_pixel_count"] = int(
                region_candidate_pixel_count
            )
            details["combined_candidate_pixel_count"] = int(
                np.count_nonzero(contam)
            )
        return delta, mask, details
    return delta, mask


# ------------------------------------------------------------------
# Image-motion checks for fixed-pattern candidates
# ------------------------------------------------------------------

# Background-motion screening thresholds. Decisions use image measurements,
# without known displacements or post-correction errors.
BACKGROUND_PEAK_RATIO_THRESHOLD = 0.5
BACKGROUND_SUPPORT_REQUIRED_FRACTION = 0.75
BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT = 4
BACKGROUND_SUPPORT_GATE_VERSION = 3

# Reject candidates better explained by specimen motion. The empirical
# trajectory-span threshold is 5 px; the component size may require more motion.
# Independent evaluation of these thresholds is still required.
MATERIAL_COMOTION_GATE_VERSION = 2
MATERIAL_COMOTION_MAX_CHECK_FRAMES = 23
MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT = 23
MATERIAL_COMOTION_ADVANTAGE_THRESHOLD = 0.01
MATERIAL_COMOTION_MIN_RELIABLE_FRACTION = 0.50
MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT = 4
MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION = 0.75
MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX = 5.0
MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT = 2
MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT = 2
MATERIAL_COMOTION_CROSSFIT_FOLD_DEFINITION = (
    "chronological_reliable_order: fold_0_fit_even_positions_evaluate_odd_"
    "positions; fold_1_fit_odd_positions_evaluate_even_positions"
)
MATERIAL_COMOTION_CROSSFIT_RELIABILITY_SCOPE = (
    "all_times_image_only_phase_correlation; template_match_scores_are_not_"
    "used_to_define_reliability"
)
MATERIAL_COMOTION_CROSSFIT_ANCHOR_SELECTION = (
    "fit_fold_only_including_search_bounds: paired_advantage_then_material_"
    "mean_then_material_median; exact_ties_keep_first_anchor_y_x_scan_order"
)
MATERIAL_COMOTION_CROSSFIT_COMBINATION = (
    "pooled_arithmetic_mean_of_paired_scores_over_two_disjoint_held_out_"
    "folds; material_advantage=mean(material_score-fixed_score)"
)
MATERIAL_COMOTION_VALIDATION_STATUS = "independent_evaluation_required"

# Settings used by maybe_estimate_static_layer. The low-level estimator's
# region_scales=() default leaves multi-scale detection disabled.
STATIC_LAYER_PRODUCT_POLICY_ID = (
    "optional_region_3_5_sigma4__background_support_3of4__"
    "comotion23_crossfit_v4_span5"
)
STATIC_LAYER_PRODUCT_REGION_SCALES = (3.0, 5.0)
STATIC_LAYER_PRODUCT_REGION_DETECT_SIGMA = 4.0


def _signed_fft_index(index: int, size: int) -> int:
    """Return the signed circular displacement represented by an FFT index."""
    half = int(size) // 2
    return int(index if index < half else index - int(size))


def _evaluate_material_comotion(
    *,
    reference_hp: np.ndarray,
    trajectory_checks=None,
    trajectory_frame_provider=None,
    expected_check_indices,
    template: np.ndarray,
    template_mask: np.ndarray,
    template_bounds_xyxy,
    verification_window_center_xy,
    verification_half_window: int,
    background_required_motion_px: float,
) -> Dict[str, Any]:
    """Compare detector-fixed and specimen-moving template models.

    Measure local displacement from a surrounding phase-correlation window,
    without using template-match scores to select reliable times. Split those
    times into two alternating groups. Fit a constant trajectory offset to
    one group and compare both models at the same times in the other group;
    repeat with the groups exchanged and pool the score differences.

    Missing or non-finite required evidence rejects the candidate. Passing
    this image-based rule supports the fixed model under these settings; it
    does not prove that the pattern is contamination.
    """
    expected_indices = [int(value) for value in expected_check_indices]
    if trajectory_checks is not None:
        check_iterator = (
            (int(index), current) for index, current in trajectory_checks
        )
    elif callable(trajectory_frame_provider):
        check_iterator = (
            (int(index), trajectory_frame_provider(int(index)))
            for index in expected_indices
        )
    else:
        check_iterator = iter(())
    evaluated_indices = []
    expected_count = len(expected_indices)
    required_reliable_count = max(
        MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT,
        int(math.ceil(
            MATERIAL_COMOTION_MIN_RELIABLE_FRACTION * expected_count
        )),
    )
    requested_background_span = float(background_required_motion_px)
    effective_minimum_span = (
        max(
            float(MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX),
            requested_background_span,
        )
        if math.isfinite(requested_background_span)
        and requested_background_span >= 0.0
        else None
    )
    base = {
        "gate_version": int(MATERIAL_COMOTION_GATE_VERSION),
        "status": "not_evaluated",
        "passed": False,
        "reason": "material_comotion_not_evaluated",
        "advantage_threshold": float(MATERIAL_COMOTION_ADVANTAGE_THRESHOLD),
        "background_peak_ratio_threshold": float(
            BACKGROUND_PEAK_RATIO_THRESHOLD
        ),
        "required_reliable_fraction": float(
            MATERIAL_COMOTION_MIN_RELIABLE_FRACTION
        ),
        "required_coverage_fraction": float(
            MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION
        ),
        "minimum_trajectory_span_px": float(
            MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX
        ),
        # Component feature scale may require more motion than the product
        # floor.  Record the actual threshold even if a different evidence
        # check declines the component first.
        "effective_minimum_trajectory_span_px": effective_minimum_span,
        "expected_check_count": int(expected_count),
        "required_check_frame_count": int(
            MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT
        ),
        "evaluated_check_count": 0,
        "required_reliable_check_count": int(required_reliable_count),
        "reliable_check_count": 0,
        "required_coverage_count": 0,
        "material_model_used_check_count": 0,
        "fixed_model_used_check_count": 0,
        "comparison_time_basis": None,
        "check_frame_indices": evaluated_indices,
        "background_peak_ratios": [],
        "background_motion_xy": [],
        "trajectory_span_px": None,
        "fixed_mean_score": None,
        "material_mean_score": None,
        "material_advantage": None,
        "material_to_fixed_ratio": None,
        "crossfit_fold_count": int(MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT),
        "crossfit_min_partition_count": int(
            MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT
        ),
        "crossfit_fold_definition": MATERIAL_COMOTION_CROSSFIT_FOLD_DEFINITION,
        "crossfit_reliability_scope": (
            MATERIAL_COMOTION_CROSSFIT_RELIABILITY_SCOPE
        ),
        "crossfit_anchor_selection": (
            MATERIAL_COMOTION_CROSSFIT_ANCHOR_SELECTION
        ),
        "crossfit_combination": None,
        "crossfit_folds": [],
    }

    def _decline(reason: str, *, status: str) -> Dict[str, Any]:
        base["status"] = status
        base["reason"] = reason
        return base

    if expected_count != MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT:
        return _decline(
            "material_comotion_requires_23_check_frames",
            status="insufficient_evidence",
        )
    if (
        reference_hp.ndim != 2
        or template.ndim != 2
        or template_mask.shape != template.shape
    ):
        return _decline(
            "material_comotion_invalid_array_shape",
            status="invalid_evidence",
        )
    if effective_minimum_span is None:
        return _decline(
            "material_comotion_invalid_required_motion",
            status="invalid_evidence",
        )

    height, width = reference_hp.shape
    x1, y1, x2, y2 = (
        int(value) for value in template_bounds_xyxy
    )
    window_x, window_y = (
        int(value) for value in verification_window_center_xy
    )
    win = int(verification_half_window)
    if (
        win < 1
        or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
        or window_x - win < 0
        or window_x + win > width
        or window_y - win < 0
        or window_y + win > height
    ):
        return _decline(
            "material_comotion_invalid_verification_window",
            status="invalid_evidence",
        )

    # Phase correlation with a Hann window: Kuglin & Hines (1975), IEEE
    # International Conference on Cybernetics and Society, pp. 163-165 (no DOI).
    hann = cv2.createHanningWindow((2 * win, 2 * win), cv2.CV_32F)
    reference_window = (
        reference_hp[
            window_y - win:window_y + win,
            window_x - win:window_x + win,
        ]
        * hann
    )
    reference_fft = np.fft.rfft2(reference_window)
    yy, xx = np.mgrid[-win:win, -win:win]
    far = np.fft.ifftshift(
        np.hypot(xx, yy) >= float(background_required_motion_px)
    )
    if not far.any():
        return _decline(
            "material_comotion_no_far_background_region",
            status="insufficient_evidence",
        )

    background_moves = []
    peak_ratios = []
    fixed_scores = []
    responses = []
    fixed_indices_xy = []
    for frame_index, current in check_iterator:
        if current is None:
            continue
        evaluated_indices.append(int(frame_index))
        base["evaluated_check_count"] = len(evaluated_indices)
        base["check_frame_indices"] = list(evaluated_indices)
        current = np.asarray(current, dtype=np.float32)
        if current.shape != reference_hp.shape:
            return _decline(
                "material_comotion_frame_shape_mismatch",
                status="invalid_evidence",
            )
        current_window = (
            current[
                window_y - win:window_y + win,
                window_x - win:window_x + win,
            ]
            * hann
        )
        current_fft = np.fft.rfft2(current_window)
        cross_power = reference_fft * np.conj(current_fft)
        cross_power /= np.maximum(np.abs(cross_power), 1e-9)
        phase_response = np.fft.irfft2(
            cross_power, s=(2 * win, 2 * win)
        )
        if not np.isfinite(phase_response).all():
            return _decline(
                "material_comotion_phase_response_nonfinite",
                status="nonfinite_evidence",
            )
        far_response = np.where(far, phase_response, -np.inf)
        peak_y, peak_x = np.unravel_index(
            int(np.argmax(far_response)), far_response.shape
        )
        far_peak = float(far_response[peak_y, peak_x])
        total_peak = float(np.max(phase_response)) + 1e-9
        peak_ratio = far_peak / total_peak
        if not math.isfinite(peak_ratio):
            return _decline(
                "material_comotion_background_ratio_nonfinite",
                status="nonfinite_evidence",
            )
        phase_x = _signed_fft_index(int(peak_x), 2 * win)
        phase_y = _signed_fft_index(int(peak_y), 2 * win)
        # Af*conj(Bf) gives current-to-reference alignment.  Negating it gives
        # the local reference-to-current material displacement.
        background_moves.append([-float(phase_x), -float(phase_y)])
        peak_ratios.append(float(peak_ratio))

        search_radius = 18
        search_y1 = max(0, y1 - search_radius)
        search_y2 = min(height, y2 + search_radius)
        search_x1 = max(0, x1 - search_radius)
        search_x2 = min(width, x2 + search_radius)
        raw_response = cv2.matchTemplate(
            current[search_y1:search_y2, search_x1:search_x2],
            template,
            cv2.TM_CCORR_NORMED,
            mask=template_mask,
        )
        fixed_x = int(x1 - search_x1)
        fixed_y = int(y1 - search_y1)
        fixed_score = float(raw_response[fixed_y, fixed_x])
        if not math.isfinite(fixed_score):
            return _decline(
                "material_comotion_fixed_score_nonfinite",
                status="nonfinite_evidence",
            )
        # Keep non-finite response cells intact.  A candidate anchor may ignore
        # them while fitting if the remaining fit-fold coverage is sufficient,
        # but a selected anchor must have a finite score at every held-out
        # evaluation time or the whole component is rejected.
        response = np.asarray(raw_response, dtype=np.float32)
        fixed_scores.append(fixed_score)
        responses.append(response)
        fixed_indices_xy.append((fixed_x, fixed_y))

    if evaluated_indices != expected_indices:
        return _decline(
            "material_comotion_check_frames_missing",
            status="insufficient_evidence",
        )

    base["background_peak_ratios"] = peak_ratios
    base["background_motion_xy"] = background_moves
    moves = np.asarray(background_moves, dtype=np.float64)
    reliable = (
        np.asarray(peak_ratios, dtype=np.float64)
        >= float(BACKGROUND_PEAK_RATIO_THRESHOLD)
    )
    reliable_indices = np.flatnonzero(reliable)
    base["reliable_check_count"] = int(reliable_indices.size)
    if reliable_indices.size < required_reliable_count:
        return _decline(
            "material_comotion_reliable_times_insufficient",
            status="insufficient_evidence",
        )

    reliable_moves = moves[reliable_indices]
    trajectory_span = float(np.hypot(
        np.ptp(reliable_moves[:, 0]), np.ptp(reliable_moves[:, 1])
    ))
    base["trajectory_span_px"] = trajectory_span
    minimum_span = float(effective_minimum_span)
    if not math.isfinite(trajectory_span) or trajectory_span < minimum_span:
        return _decline(
            "material_comotion_trajectory_span_insufficient",
            status="insufficient_evidence",
        )

    reliable_order = [int(value) for value in reliable_indices]
    fold_specs = (
        (reliable_order[0::2], reliable_order[1::2]),
        (reliable_order[1::2], reliable_order[0::2]),
    )
    held_out_fixed_scores = []
    held_out_material_scores = []
    held_out_differences = []
    fold_records = []
    fit_required_counts = []

    def _score_at_anchor(index: int, anchor_x: int, anchor_y: int):
        response = responses[int(index)]
        fixed_x, fixed_y = fixed_indices_xy[int(index)]
        offset_x = int(round(float(moves[index, 0]))) - int(anchor_x)
        offset_y = int(round(float(moves[index, 1]))) - int(anchor_y)
        score_x = fixed_x + offset_x
        score_y = fixed_y + offset_y
        if not (
            0 <= score_y < response.shape[0]
            and 0 <= score_x < response.shape[1]
        ):
            return None, "outside_response"
        score = float(response[score_y, score_x])
        if not math.isfinite(score):
            return None, "nonfinite_score"
        return score, None

    def _frame_indices(position_indices):
        return [
            int(evaluated_indices[index]) for index in position_indices
        ]

    for fold_id, (fit_indices, evaluation_indices) in enumerate(fold_specs):
        if (
            len(fit_indices) < MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT
            or len(evaluation_indices)
            < MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT
        ):
            base["crossfit_folds"] = fold_records + [{
                "fold_id": int(fold_id),
                "status": "partition_too_small",
                "fit_frame_indices": _frame_indices(fit_indices),
                "evaluation_frame_indices": _frame_indices(
                    evaluation_indices
                ),
            }]
            return _decline(
                "material_comotion_crossfit_partition_too_small",
                status="insufficient_evidence",
            )
        fit_required = max(
            MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT,
            int(math.ceil(
                MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION
                * len(fit_indices)
            )),
        )
        fit_required_counts.append(int(fit_required))
        # The held-out fold cannot affect even the candidate-anchor search
        # bounds.  Only fit-fold phase-correlation moves define this grid.
        fit_moves = moves[np.asarray(fit_indices, dtype=np.int64)]
        anchor_x_min = int(np.floor(fit_moves[:, 0].min())) - 18
        anchor_x_max = int(np.ceil(fit_moves[:, 0].max())) + 18
        anchor_y_min = int(np.floor(fit_moves[:, 1].min())) - 18
        anchor_y_max = int(np.ceil(fit_moves[:, 1].max())) + 18
        best_fit = None
        for anchor_y in range(anchor_y_min, anchor_y_max + 1):
            for anchor_x in range(anchor_x_min, anchor_x_max + 1):
                fit_material_scores = []
                fit_used_indices = []
                for index in fit_indices:
                    score, _problem = _score_at_anchor(
                        index, anchor_x, anchor_y
                    )
                    if score is not None:
                        fit_material_scores.append(float(score))
                        fit_used_indices.append(int(index))
                if len(fit_material_scores) < fit_required:
                    continue
                fit_fixed_scores = np.asarray([
                    fixed_scores[index] for index in fit_used_indices
                ], dtype=np.float64)
                fit_material_array = np.asarray(
                    fit_material_scores, dtype=np.float64
                )
                fit_differences = fit_material_array - fit_fixed_scores
                paired_advantage = float(np.mean(fit_differences))
                material_mean = float(np.mean(fit_material_array))
                material_median = float(np.median(fit_material_array))
                if not all(math.isfinite(value) for value in (
                    paired_advantage, material_mean, material_median,
                )):
                    continue
                # The entire key is fit-fold-only.  Exact ties intentionally
                # retain the first deterministic (anchor_y, anchor_x) scan
                # position, so the held-out fold cannot influence selection.
                candidate_key = (
                    paired_advantage, material_mean, material_median,
                )
                if best_fit is None or candidate_key > best_fit[0]:
                    best_fit = (
                        candidate_key,
                        int(anchor_x),
                        int(anchor_y),
                        list(fit_used_indices),
                        [float(value) for value in fit_material_array],
                        [float(value) for value in fit_fixed_scores],
                        [float(value) for value in fit_differences],
                    )

        if best_fit is None:
            base["crossfit_folds"] = fold_records + [{
                "fold_id": int(fold_id),
                "status": "fit_coverage_insufficient",
                "fit_frame_indices": _frame_indices(fit_indices),
                "fit_required_count": int(fit_required),
                "evaluation_frame_indices": _frame_indices(
                    evaluation_indices
                ),
            }]
            return _decline(
                "material_comotion_crossfit_fit_coverage_insufficient",
                status="insufficient_evidence",
            )

        (
            (fit_advantage, fit_material_mean, fit_material_median),
            anchor_x,
            anchor_y,
            fit_used_indices,
            fit_material_values,
            fit_fixed_values,
            fit_differences,
        ) = best_fit
        evaluation_material_values = []
        evaluation_fixed_values = []
        evaluation_differences = []
        evaluation_used_indices = []
        pending_fold_record = {
            "fold_id": int(fold_id),
            "status": "evaluation_in_progress",
            "fit_frame_indices": _frame_indices(fit_indices),
            "fit_used_frame_indices": _frame_indices(fit_used_indices),
            "fit_required_count": int(fit_required),
            "fit_used_count": int(len(fit_used_indices)),
            "evaluation_frame_indices": _frame_indices(evaluation_indices),
            "evaluation_used_frame_indices": [],
            "evaluation_required_count": int(len(evaluation_indices)),
            "evaluation_used_count": 0,
            "best_anchor_xy": [int(anchor_x), int(anchor_y)],
            "fit_fixed_scores": fit_fixed_values,
            "fit_material_scores": fit_material_values,
            "fit_paired_differences": fit_differences,
            "fit_fixed_mean_score": float(np.mean(fit_fixed_values)),
            "fit_material_mean_score": float(fit_material_mean),
            "fit_material_median_score": float(fit_material_median),
            "fit_advantage": float(fit_advantage),
        }
        base["crossfit_folds"] = fold_records + [pending_fold_record]
        for index in evaluation_indices:
            score, problem = _score_at_anchor(index, anchor_x, anchor_y)
            if score is None:
                pending_fold_record["status"] = (
                    "evaluation_nonfinite"
                    if problem == "nonfinite_score"
                    else "evaluation_missing"
                )
                pending_fold_record["evaluation_used_frame_indices"] = (
                    _frame_indices(evaluation_used_indices)
                )
                pending_fold_record["evaluation_used_count"] = int(
                    len(evaluation_used_indices)
                )
                if problem == "nonfinite_score":
                    return _decline(
                        "material_comotion_crossfit_evaluation_nonfinite",
                        status="nonfinite_evidence",
                    )
                return _decline(
                    "material_comotion_crossfit_evaluation_missing",
                    status="insufficient_evidence",
                )
            fixed_score = float(fixed_scores[index])
            if not math.isfinite(fixed_score):
                pending_fold_record["status"] = "evaluation_nonfinite"
                pending_fold_record["evaluation_used_frame_indices"] = (
                    _frame_indices(evaluation_used_indices)
                )
                pending_fold_record["evaluation_used_count"] = int(
                    len(evaluation_used_indices)
                )
                return _decline(
                    "material_comotion_crossfit_evaluation_nonfinite",
                    status="nonfinite_evidence",
                )
            evaluation_material_values.append(float(score))
            evaluation_fixed_values.append(fixed_score)
            evaluation_differences.append(float(score - fixed_score))
            evaluation_used_indices.append(int(index))
        if len(evaluation_used_indices) != len(evaluation_indices):
            return _decline(
                "material_comotion_crossfit_evaluation_missing",
                status="insufficient_evidence",
            )

        evaluation_advantage = float(np.mean(evaluation_differences))
        evaluation_material_mean = float(np.mean(
            evaluation_material_values
        ))
        evaluation_fixed_mean = float(np.mean(evaluation_fixed_values))
        if not all(math.isfinite(value) for value in (
            evaluation_advantage,
            evaluation_material_mean,
            evaluation_fixed_mean,
        )):
            return _decline(
                "material_comotion_crossfit_evaluation_nonfinite",
                status="nonfinite_evidence",
            )

        fold_record = {
            "fold_id": int(fold_id),
            "status": "evaluated",
            "fit_frame_indices": _frame_indices(fit_indices),
            "fit_used_frame_indices": _frame_indices(fit_used_indices),
            "fit_required_count": int(fit_required),
            "fit_used_count": int(len(fit_used_indices)),
            "evaluation_frame_indices": _frame_indices(evaluation_indices),
            "evaluation_used_frame_indices": _frame_indices(
                evaluation_used_indices
            ),
            "evaluation_required_count": int(len(evaluation_indices)),
            "evaluation_used_count": int(len(evaluation_used_indices)),
            "best_anchor_xy": [int(anchor_x), int(anchor_y)],
            "fit_fixed_scores": fit_fixed_values,
            "fit_material_scores": fit_material_values,
            "fit_paired_differences": fit_differences,
            "fit_fixed_mean_score": float(np.mean(fit_fixed_values)),
            "fit_material_mean_score": float(fit_material_mean),
            "fit_material_median_score": float(fit_material_median),
            "fit_advantage": float(fit_advantage),
            "evaluation_fixed_scores": evaluation_fixed_values,
            "evaluation_material_scores": evaluation_material_values,
            "evaluation_paired_differences": evaluation_differences,
            "evaluation_fixed_mean_score": evaluation_fixed_mean,
            "evaluation_material_mean_score": evaluation_material_mean,
            "evaluation_advantage": evaluation_advantage,
        }
        fold_records.append(fold_record)
        base["crossfit_folds"] = fold_records
        held_out_fixed_scores.extend(evaluation_fixed_values)
        held_out_material_scores.extend(evaluation_material_values)
        held_out_differences.extend(evaluation_differences)

    if len(fold_records) != MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT:
        return _decline(
            "material_comotion_crossfit_folds_incomplete",
            status="insufficient_evidence",
        )
    expected_held_out_count = int(reliable_indices.size)
    if (
        len(held_out_fixed_scores) != expected_held_out_count
        or len(held_out_material_scores) != expected_held_out_count
        or len(held_out_differences) != expected_held_out_count
    ):
        return _decline(
            "material_comotion_crossfit_held_out_times_incomplete",
            status="insufficient_evidence",
        )

    fixed_mean = float(np.mean(held_out_fixed_scores))
    material_mean = float(np.mean(held_out_material_scores))
    advantage = float(np.mean(held_out_differences))
    ratio = float(material_mean / max(fixed_mean, 1e-9))
    if not all(math.isfinite(value) for value in (
        fixed_mean, material_mean, advantage, ratio,
    )):
        return _decline(
            "material_comotion_summary_nonfinite",
            status="nonfinite_evidence",
        )
    base["fixed_mean_score"] = fixed_mean
    base["material_mean_score"] = material_mean
    base["material_advantage"] = advantage
    base["material_to_fixed_ratio"] = ratio
    base["required_coverage_count"] = int(max(fit_required_counts))
    base["material_model_used_check_count"] = int(expected_held_out_count)
    base["fixed_model_used_check_count"] = int(expected_held_out_count)
    base["comparison_time_basis"] = (
        "same_held_out_times_for_fixed_and_material_models; pooled_mean_"
        "over_two_disjoint_held_out_folds"
    )
    base["crossfit_combination"] = MATERIAL_COMOTION_CROSSFIT_COMBINATION
    base["crossfit_folds"] = fold_records
    if advantage > float(MATERIAL_COMOTION_ADVANTAGE_THRESHOLD):
        base["status"] = "material_comotion_detected"
        base["reason"] = "material_comotion_advantage_exceeds_threshold"
        return base

    base["status"] = "detector_fixed_supported"
    base["passed"] = True
    base["reason"] = "material_comotion_not_supported"
    return base


def _material_comotion_gate_summary(
    component_records, requested_check_frame_indices,
):
    """Return a small JSON-safe summary while preserving component details."""
    evaluated = [
        record for record in component_records
        if record.get("material_comotion_status") not in (None, "not_evaluated")
    ]
    reason_counts = {}
    for record in evaluated:
        reason = str(record.get(
            "material_comotion_rejection_reason", "missing_reason"
        ))
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    rejected = [
        record for record in evaluated
        if record.get("material_comotion_passed") is not True
    ]
    insufficient = [
        record for record in rejected
        if record.get("material_comotion_status") in (
            "insufficient_evidence", "invalid_evidence", "nonfinite_evidence",
        )
    ]
    component_check_indices = [
        record.get("material_comotion_check_frame_indices")
        for record in evaluated
    ]
    check_indices_consistent = bool(
        not component_check_indices
        or all(
            type(values) is list
            and all(type(value) is int for value in values)
            and values == component_check_indices[0]
            for values in component_check_indices
        )
    )
    actual_check_indices = (
        list(component_check_indices[0])
        if component_check_indices and check_indices_consistent
        else []
    )
    return {
        "gate_version": int(MATERIAL_COMOTION_GATE_VERSION),
        "advantage_threshold": float(MATERIAL_COMOTION_ADVANTAGE_THRESHOLD),
        "max_check_frames": int(MATERIAL_COMOTION_MAX_CHECK_FRAMES),
        "required_check_frame_count": int(
            MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT
        ),
        "minimum_reliable_fraction": float(
            MATERIAL_COMOTION_MIN_RELIABLE_FRACTION
        ),
        "minimum_reliable_check_count": int(
            MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT
        ),
        "required_coverage_fraction": float(
            MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION
        ),
        "minimum_trajectory_span_px": float(
            MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX
        ),
        "requested_check_frame_indices": [
            int(value) for value in requested_check_frame_indices
        ],
        "actual_check_frame_indices": actual_check_indices,
        # Compatibility name: this always means actually evaluated frames,
        # never merely requested frames.
        "check_frame_indices": actual_check_indices,
        "component_check_indices_consistent": check_indices_consistent,
        "evaluated_component_count": len(evaluated),
        "passed_component_count": len(evaluated) - len(rejected),
        "rejected_component_count": len(rejected),
        "insufficient_evidence_component_count": len(insufficient),
        "reason_counts": reason_counts,
        # "truth" means known true displacement or contamination labels, and
        # "generator condition" means settings of a synthetic-image generator.
        # This image-only decision uses neither.
        "evidence_scope": (
            "image_only_pre_correction_local_background_trajectory; no truth, "
            "generator condition, or post-correction DIC error"
        ),
        "validation_status": MATERIAL_COMOTION_VALIDATION_STATUS,
    }


def _evaluate_whole_stack_background_support(component_records):
    """Check background-motion evidence across accepted components.

    Each component that passed the preceding checks must have consistent,
    finite evidence and motion support at 75% or more of at least four
    evaluated times. The default four checks therefore require three passes.
    Missing or inconsistent evidence rejects the complete correction map.
    Return the decision and reasons as JSON-serializable diagnostics.
    """
    accepted = [
        record for record in component_records
        if record.get(
            "component_verification_passed_before_whole_stack_gate"
        ) is True
    ]
    offending_labels = []
    failure_details = []
    component_pass = {}
    canonical_check_indices = None

    for record in accepted:
        label_value = record.get("label")
        label = label_value if type(label_value) is int else -1
        failures = []
        fraction = record.get("background_vote_fraction")
        vote_count = record.get("background_vote_count")
        check_count = record.get("background_check_count")
        stored_ratios_finite = record.get("background_peak_ratios_finite")
        peak_ratios = record.get("background_peak_ratios")
        check_indices = record.get("check_frame_indices")

        if type(label_value) is not int:
            failures.append("invalid_label_type")
        if type(fraction) is not float:
            failures.append("invalid_fraction_type")
        elif not math.isfinite(fraction):
            failures.append("nonfinite_fraction")
        if type(vote_count) is not int:
            failures.append("invalid_vote_count_type")
        if type(check_count) is not int:
            failures.append("invalid_check_count_type")
        if type(stored_ratios_finite) is not bool:
            failures.append("invalid_peak_ratios_finite_type")
        if type(peak_ratios) is not list:
            failures.append("invalid_peak_ratio_array_type")
        if type(check_indices) is not list:
            failures.append("invalid_check_index_array_type")

        strict_ratios = type(peak_ratios) is list and all(
            type(value) is float and math.isfinite(value)
            for value in peak_ratios
        )
        if type(peak_ratios) is list and not strict_ratios:
            failures.append("invalid_or_nonfinite_peak_ratio")
        recomputed_ratios_finite = bool(
            type(peak_ratios) is list
            and peak_ratios
            and strict_ratios
        )
        if (
            type(stored_ratios_finite) is bool
            and stored_ratios_finite is not recomputed_ratios_finite
        ):
            failures.append("peak_ratios_finite_flag_mismatch")
        strict_indices = type(check_indices) is list and all(
            type(value) is int for value in check_indices
        )
        if type(check_indices) is list and not strict_indices:
            failures.append("invalid_check_index")
        if strict_indices and len(set(check_indices)) != len(check_indices):
            failures.append("duplicate_check_index")

        if type(check_count) is int:
            if check_count < BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT:
                failures.append("too_few_evaluated_times")
            if strict_ratios and len(peak_ratios) != check_count:
                failures.append("peak_ratio_length_mismatch")
            if strict_indices and len(check_indices) != check_count:
                failures.append("check_index_length_mismatch")
            elif strict_indices:
                if canonical_check_indices is None:
                    canonical_check_indices = list(check_indices)
                elif check_indices != canonical_check_indices:
                    failures.append("check_indices_differ_between_components")

        if (
            type(vote_count) is int
            and type(check_count) is int
            and strict_ratios
            and check_count > 0
            and len(peak_ratios) == check_count
        ):
            recomputed_vote_count = sum(
                ratio >= BACKGROUND_PEAK_RATIO_THRESHOLD
                for ratio in peak_ratios
            )
            if vote_count != recomputed_vote_count:
                failures.append("vote_count_does_not_match_peak_ratios")
            expected_fraction = recomputed_vote_count / check_count
            if type(fraction) is float and fraction != expected_fraction:
                failures.append("fraction_does_not_match_peak_ratios")
            if (
                type(fraction) is float
                and math.isfinite(fraction)
                and fraction < BACKGROUND_SUPPORT_REQUIRED_FRACTION
            ):
                failures.append("support_below_required_fraction")

        passed = not failures
        component_pass[label] = passed
        if not passed:
            offending_labels.append(label)
            failure_details.append({
                "label": label,
                "reasons": failures,
            })

    if not accepted:
        reason = "no_component_passed_before_whole_stack_gate"
        passed = False
    elif offending_labels:
        reason = "accepted_component_background_support_insufficient"
        passed = False
    else:
        reason = "all_accepted_components_supported"
        passed = True

    return {
        "passed": passed,
        "gate_version": BACKGROUND_SUPPORT_GATE_VERSION,
        "reason": reason,
        "peak_ratio_threshold": BACKGROUND_PEAK_RATIO_THRESHOLD,
        "required_fraction": BACKGROUND_SUPPORT_REQUIRED_FRACTION,
        "required_check_count": BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT,
        "accepted_component_count_before_gate": len(accepted),
        "offending_component_labels": offending_labels,
        "failure_details": failure_details,
        "component_pass": component_pass,
        # "truth" and "generator condition" have the same meaning as in the
        # co-motion gate summary; this image-only decision uses neither.
        "evidence_scope": (
            "image_only_pre_correction_background_motion; no truth, generator "
            "condition, or post-correction DIC error"
        ),
    }


def _apply_whole_stack_background_support_gate(
    verified_support: np.ndarray,
    static_evidence: np.ndarray,
    component_records,
):
    """Apply the whole-stack decision atomically to masks and diagnostics.

    On failure both masks are cleared in place.  This makes a failed estimate a
    true no-op for image subtraction and for the later displacement-repair
    stage, even when another component independently had strong support.
    """
    gate = _evaluate_whole_stack_background_support(component_records)
    component_gate_pass = gate["component_pass"]
    for record in component_records:
        if record.get(
            "component_verification_passed_before_whole_stack_gate"
        ) is True:
            record["whole_stack_background_support_component_passed"] = bool(
                component_gate_pass.get(int(record.get("label", -1)), False)
            )

    if gate["passed"]:
        return gate

    # Atomic fail-safe: do not mix corrected and uncorrected components, and do
    # not let repair act on evidence from a rejected correction estimate.
    verified_support.fill(False)
    static_evidence.fill(False)
    for record in component_records:
        if "static_evidence" in record:
            record["static_evidence"] = False
        if record.get(
            "component_verification_passed_before_whole_stack_gate"
        ) is True:
            record["subtraction_verified"] = False
            record["reason"] = "whole_stack_background_support_gate_failed"
    return gate


def _apply_pre_comotion_whole_stack_safety_invariant(
    verified_support: np.ndarray,
    static_evidence: np.ndarray,
    component_records,
):
    """Require background support both before and after the co-motion check.

    Evaluate all components that passed the initial checks before removing
    any component for following specimen motion. If this set fails the
    background-support rule, clear the entire estimate. Rejecting individual
    components later cannot turn that failed estimate into an accepted one.
    """
    legacy_gate_records = []
    for record in component_records:
        legacy_record = dict(record)
        legacy_record[
            "component_verification_passed_before_whole_stack_gate"
        ] = bool(record.get(
            "component_verification_passed_before_material_comotion_gate"
        ) is True)
        legacy_gate_records.append(legacy_record)
    pre_material_comotion_gate = _evaluate_whole_stack_background_support(
        legacy_gate_records
    )
    if pre_material_comotion_gate["passed"]:
        whole_stack_gate = _apply_whole_stack_background_support_gate(
            verified_support, static_evidence, component_records,
        )
        return pre_material_comotion_gate, whole_stack_gate

    verified_support.fill(False)
    static_evidence.fill(False)
    for record in component_records:
        if "static_evidence" in record:
            record["static_evidence"] = False
        if record.get(
            "component_verification_passed_before_whole_stack_gate"
        ) is True:
            record["subtraction_verified"] = False
            record["reason"] = (
                "pre_material_comotion_background_support_gate_failed"
            )
    whole_stack_gate = dict(pre_material_comotion_gate)
    whole_stack_gate["reason"] = (
        "pre_material_comotion_"
        + str(pre_material_comotion_gate["reason"])
    )
    return pre_material_comotion_gate, whole_stack_gate


def verify_static_blobs(
    loader,
    delta: np.ndarray,
    *,
    n_check_frames: int = 4,
    max_motion_px: float = 2.0,
    min_blob_area: int = 12,
    bg_min_motion: float = 3.0,
    baseline_size: int = 0,
    min_static_match: float = 0.88,
    min_fixed_match_ratio: float = 0.97,
    residual: Optional[np.ndarray] = None,
    noise_map: Optional[np.ndarray] = None,
    support_sigma: float = 2.0,
    return_diagnostics: bool = False,
):
    """Screen connected correction candidates using image-motion evidence.

    Repetitive motion can leave specimen texture in both alternating-frame
    estimates. This function therefore requires additional checks:

    1. Template matches have median displacement <= max_motion_px, median
       score >= min_static_match, and median detector-fixed to best-match
       score ratio >= min_fixed_match_ratio. At least half of the evaluated matches
       must satisfy the score and displacement limits together.
    2. The surrounding phase-correlation window supports motion beyond
       max(bg_min_motion, feature_scale), where feature_scale is the candidate's
       inscribed-circle diameter in pixels.
    3. The specimen-moving template model does not outperform the fixed model
       by more than 0.01 on held-out times. This check requires 23 readable
       non-reference frames, sufficient reliable motion, and a trajectory span
       of at least max(5 px, feature_scale, bg_min_motion). Missing, non-finite,
       or out-of-range required evidence rejects the candidate.

    The complete estimate also requires background-motion support in at least
    75% of at least four evaluation times for every component that passed the
    initial checks. Failure clears both subtraction and repair masks. Small
    candidates, elongated components spanning most of an image axis, and
    candidates without a complete verification window are also rejected.

    These are empirical screening rules, not proof of contamination or a
    guarantee of measurement accuracy. Independent evaluation of the current
    co-motion thresholds is still required.

    Return the accepted correction map, with rejected regions set to zero.
    When return_diagnostics=True, also return the repair-candidate mask and
    the component and whole-estimate diagnostics.
    """
    background_peak_ratio_threshold = BACKGROUND_PEAK_RATIO_THRESHOLD
    det = (np.abs(delta) > 1e-6).astype(np.uint8)
    if not det.any():
        diagnostics = {
            "version": 4,
            "verification_half_window_px": None,
            "static_match_threshold": float(min_static_match),
            "fixed_to_best_match_ratio_threshold": float(min_fixed_match_ratio),
            "max_pattern_motion_px": float(max_motion_px),
            "background_peak_ratio_threshold": background_peak_ratio_threshold,
            "check_frame_indices": [],
            "material_comotion_requested_check_frame_indices": [],
            "material_comotion_check_frame_indices": [],
            "support_sigma": float(support_sigma),
            "components": [],
            "reason_counts": {},
            "n_candidates": 0,
            "n_static_evidence": 0,
            "n_verified": 0,
            "whole_stack_background_support": {
                **_evaluate_whole_stack_background_support([]),
                "reason": "no_candidate_components",
            },
        }
        if return_diagnostics:
            return delta, np.zeros_like(det, dtype=bool), diagnostics
        return delta
    num, lab, st, _ = cv2.connectedComponentsWithStats(det, 8)
    total = int(loader.total_frames())

    kb = int(baseline_size) if baseline_size and baseline_size > 0 else _auto_baseline_size(delta.shape)

    def _hp(img: np.ndarray) -> np.ndarray:
        # Convert into the same "local-median difference" space as delta before
        # matching. A small-sigma Gaussian high-pass would erase the structure of a
        # clipped, flat dark dust speck (uniform interior), breaking the match.
        return img - _local_median_2d(img, kb)

    ref_frame = loader.get_frame(0)
    if ref_frame is None:
        declined = np.zeros_like(delta, dtype=np.float32)
        diagnostics = {
            "version": 4,
            "verification_half_window_px": None,
            "static_match_threshold": float(min_static_match),
            "fixed_to_best_match_ratio_threshold": float(min_fixed_match_ratio),
            "max_pattern_motion_px": float(max_motion_px),
            "background_peak_ratio_threshold": background_peak_ratio_threshold,
            "check_frame_indices": [],
            "material_comotion_requested_check_frame_indices": [],
            "material_comotion_check_frame_indices": [],
            "support_sigma": float(support_sigma),
            "components": [],
            "reason_counts": {"no_reference_frames": 1},
            "n_candidates": int(det.sum()),
            "n_static_evidence": 0,
            "n_verified": 0,
            "whole_stack_background_support": {
                **_evaluate_whole_stack_background_support([]),
                "reason": "reference_frame_missing",
            },
        }
        if return_diagnostics:
            return declined, np.zeros_like(det, dtype=bool), diagnostics
        return declined
    ref_hp = _hp(_to_gray_f32(ref_frame))
    del ref_frame
    H, W = delta.shape
    check_idx = np.unique(np.linspace(
        total // 4, total - 1, max(1, int(n_check_frames)), dtype=int,
    ))
    if total > 1:
        material_comotion_check_idx = np.unique(np.linspace(
            1,
            total - 1,
            min(MATERIAL_COMOTION_MAX_CHECK_FRAMES, total - 1),
            dtype=int,
        ))
    else:
        material_comotion_check_idx = np.asarray([], dtype=int)
    requested_check_indices = [int(value) for value in check_idx]
    requested_material_comotion_indices = [
        int(value) for value in material_comotion_check_idx
    ]
    high_pass_by_index = {0: ref_hp}
    for index in sorted(set(requested_check_indices)):
        if index == 0:
            continue
        frame = loader.get_frame(int(index))
        if frame is not None:
            high_pass_by_index[int(index)] = _hp(_to_gray_f32(frame))
    checks = [
        high_pass_by_index[index]
        for index in requested_check_indices
        if index in high_pass_by_index
    ]
    evaluated_check_indices = [
        index for index in requested_check_indices
        if index in high_pass_by_index
    ]
    # Stream co-motion frames to limit memory use. Reuse the reference and
    # background-check images already cached above.
    def _material_comotion_frame_provider(index: int):
        index = int(index)
        cached = high_pass_by_index.get(index)
        if cached is not None:
            return cached
        frame = loader.get_frame(index)
        if frame is None:
            return None
        return _hp(_to_gray_f32(frame))
    if not checks:
        declined = np.zeros_like(delta, dtype=np.float32)
        diagnostics = {
            "version": 4,
            "verification_half_window_px": None,
            "static_match_threshold": float(min_static_match),
            "fixed_to_best_match_ratio_threshold": float(min_fixed_match_ratio),
            "max_pattern_motion_px": float(max_motion_px),
            "background_peak_ratio_threshold": background_peak_ratio_threshold,
            "check_frame_indices": [],
            "material_comotion_requested_check_frame_indices": list(
                requested_material_comotion_indices
            ),
            "material_comotion_check_frame_indices": [],
            "support_sigma": float(support_sigma),
            "components": [],
            "reason_counts": {"no_check_frames": 1},
            "n_candidates": int(det.sum()),
            "n_static_evidence": 0,
            "n_verified": 0,
            "whole_stack_background_support": {
                **_evaluate_whole_stack_background_support([]),
                "reason": "check_frames_missing",
            },
        }
        if return_diagnostics:
            return declined, np.zeros_like(det, dtype=bool), diagnostics
        return declined
    if len(checks) < BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT:
        declined = np.zeros_like(delta, dtype=np.float32)
        diagnostics = {
            "version": 4,
            "verification_half_window_px": None,
            "static_match_threshold": float(min_static_match),
            "fixed_to_best_match_ratio_threshold": float(min_fixed_match_ratio),
            "max_pattern_motion_px": float(max_motion_px),
            "background_peak_ratio_threshold": background_peak_ratio_threshold,
            "check_frame_indices": evaluated_check_indices,
            "material_comotion_requested_check_frame_indices": list(
                requested_material_comotion_indices
            ),
            "material_comotion_check_frame_indices": [],
            "support_sigma": float(support_sigma),
            "components": [],
            "reason_counts": {"too_few_distinct_check_frames": 1},
            "n_candidates": int(det.sum()),
            "n_static_evidence": 0,
            "n_verified": 0,
            "whole_stack_background_support": {
                **_evaluate_whole_stack_background_support([]),
                "reason": "too_few_evaluated_times",
            },
        }
        if return_diagnostics:
            return declined, np.zeros_like(det, dtype=bool), diagnostics
        return declined
    out = delta.copy()
    verified_support = np.zeros_like(det, dtype=bool)
    static_evidence = np.zeros_like(det, dtype=bool)
    component_records = []
    n_kill = 0
    verify_half_window = min(32, max(4, (min(H, W) - 2) // 2))
    for lb in range(1, num):
        area = int(st[lb, cv2.CC_STAT_AREA])
        bx, by = int(st[lb, cv2.CC_STAT_LEFT]), int(st[lb, cv2.CC_STAT_TOP])
        bw, bh = int(st[lb, cv2.CC_STAT_WIDTH]), int(st[lb, cv2.CC_STAT_HEIGHT])
        component = lab == lb
        record = {
            "label": int(lb),
            "area_px": area,
            "bbox": [bx, by, bw, bh],
            "feature_scale_px": None,
            "background_required_motion_px": None,
            "median_motion_px": None,
            "median_static_match": None,
            "median_fixed_to_best_match_ratio": None,
            "check_motion_px": [],
            "check_static_match_scores": [],
            "check_fixed_to_best_match_ratio": [],
            "check_frame_indices": [],
            "min_static_match": float(min_static_match),
            "min_fixed_match_ratio": float(min_fixed_match_ratio),
            "background_vote_fraction": 0.0,
            "background_vote_count": 0,
            "background_check_count": 0,
            "background_peak_ratios_finite": False,
            "background_peak_ratios": [],
            "background_peak_ratio_max": 0.0,
            "background_peak_ratio_median": 0.0,
            "static_vote_fraction": 0.0,
            "static_vote_count": 0,
            "static_check_count": 0,
            "material_comotion_gate_version": int(
                MATERIAL_COMOTION_GATE_VERSION
            ),
            "material_comotion_status": "not_evaluated",
            "material_comotion_passed": False,
            "material_comotion_rejection_reason": (
                "material_comotion_not_evaluated"
            ),
            "material_comotion_advantage_threshold": float(
                MATERIAL_COMOTION_ADVANTAGE_THRESHOLD
            ),
            "material_comotion_fixed_mean_score": None,
            "material_comotion_material_mean_score": None,
            "material_comotion_advantage": None,
            "material_comotion_material_to_fixed_ratio": None,
            "material_comotion_expected_check_count": int(
                len(requested_material_comotion_indices)
            ),
            "material_comotion_required_check_frame_count": int(
                MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT
            ),
            "material_comotion_evaluated_check_count": 0,
            "material_comotion_required_reliable_check_count": 0,
            "material_comotion_reliable_check_count": 0,
            "material_comotion_required_coverage_count": 0,
            "material_comotion_used_check_count": 0,
            "material_comotion_fixed_used_check_count": 0,
            "material_comotion_comparison_time_basis": None,
            "material_comotion_requested_check_frame_indices": list(
                requested_material_comotion_indices
            ),
            "material_comotion_check_frame_indices": [],
            "material_comotion_background_peak_ratios": [],
            "material_comotion_background_motion_xy": [],
            "material_comotion_trajectory_span_px": None,
            "material_comotion_effective_minimum_trajectory_span_px": None,
            "material_comotion_crossfit_fold_definition": None,
            "material_comotion_crossfit_reliability_scope": None,
            "material_comotion_crossfit_anchor_selection": None,
            "material_comotion_crossfit_combination": None,
            "material_comotion_crossfit_folds": [],
            "static_evidence": False,
            "static_evidence_before_whole_stack_gate": False,
            "subtraction_verified": False,
            "component_verification_passed_before_material_comotion_gate": False,
            "component_verification_passed_before_whole_stack_gate": False,
            "whole_stack_background_support_component_passed": None,
            "support_area_px": 0,
            "reason": None,
        }

        def _reject(reason: str) -> None:
            nonlocal n_kill
            out[component] = 0.0
            record["reason"] = reason
            component_records.append(record)
            n_kill += 1

        if area < int(min_blob_area):
            # Reject components below the minimum area for template matching.
            _reject("component_too_small")
            continue
        pad = 4
        x1, y1 = max(0, bx - pad), max(0, by - pad)
        x2, y2 = min(W, bx + bw + pad), min(H, by + bh + pad)
        horizontal_span = bw >= int(0.75 * W) and bh < int(0.25 * H)
        vertical_span = bh >= int(0.75 * H) and bw < int(0.25 * W)
        axis_spanning = horizontal_span or vertical_span
        # A template that spans an image axis cannot be translated and matched along
        # that axis: the search image has no surrounding support there.  In particular,
        # a full-width horizontal band under horizontal specimen motion is exactly
        # translation-invariant, so a material-locked band and detector-fixed band are
        # observationally indistinguishable.  Do not turn that symmetry into apparent
        # evidence of a static contaminant.
        if axis_spanning:
            _reject("translation_symmetry_unidentifiable")
            continue
        verify_margin = verify_half_window
        touches_unverifiable_boundary = (
            (x1 < verify_margin or x2 > W - verify_margin
             or y1 < verify_margin or y2 > H - verify_margin)
        )
        if touches_unverifiable_boundary:
            _reject("verification_window_clipped")
            continue
        # Use the estimated correction as the template. A single-frame patch
        # would also contain that frame's specimen texture.
        tpl = delta[y1:y2, x1:x2].astype(np.float32)
        if tpl.shape[0] < 8 or tpl.shape[1] < 8:
            _reject("template_too_small")
            continue
        blob_sel = (lab[y1:y2, x1:x2] == lb)
        wgt = np.abs(tpl) * blob_sel
        peak = float(wgt.max())
        if peak <= 1e-6:
            _reject("empty_template")
            continue
        m = (wgt / peak * 255.0).astype(np.float32)
        # Use the inscribed-circle diameter as a component size estimate and
        # require surrounding motion at least this large.
        dt = cv2.distanceTransform((lab == lb).astype(np.uint8), cv2.DIST_L2, 3)
        feat_scale = 2.0 * float(dt.max())
        record["feature_scale_px"] = feat_scale
        bg_required = max(float(bg_min_motion), feat_scale)
        record["background_required_motion_px"] = bg_required

        # In a window up to 64 px wide, compare the strongest phase-correlation
        # peak beyond bg_required with the overall peak. A sufficiently large
        # ratio supplies background-motion evidence for this screening rule.
        cxc, cyc = (x1 + x2) // 2, (y1 + y2) // 2
        win = verify_half_window
        wx = int(np.clip(cxc, win, W - win - 1))
        wy = int(np.clip(cyc, win, H - win - 1))
        hann = cv2.createHanningWindow((2 * win, 2 * win), cv2.CV_32F)
        a = ref_hp[wy - win:wy + win, wx - win:wx + win] * hann
        Af = np.fft.rfft2(a)
        yy, xx = np.mgrid[-win:win, -win:win]
        far = np.fft.ifftshift(np.hypot(xx, yy) >= bg_required)

        moves, match_scores, fixed_match_ratios = [], [], []
        bg_ok_votes, bg_peak_ratios = [], []
        for cur in checks:
            sr = 18
            sy1, sy2 = max(0, y1 - sr), min(H, y2 + sr)
            sx1, sx2 = max(0, x1 - sr), min(W, x2 + sr)
            r = cv2.matchTemplate(cur[sy1:sy2, sx1:sx2], tpl,
                                  cv2.TM_CCORR_NORMED, mask=m)
            safe_r = np.nan_to_num(r, nan=-1.0)
            _, max_match, _, ml = cv2.minMaxLoc(safe_r)
            fixed_x = int(x1 - sx1)
            fixed_y = int(y1 - sy1)
            fixed_match = float(safe_r[fixed_y, fixed_x])
            fixed_match_ratios.append(
                fixed_match / max(float(max_match), 1e-9)
            )
            move_x = float((sx1 + ml[0]) - x1)
            move_y = float((sy1 + ml[1]) - y1)
            # Finite elongated components remain localizable along their long axis.
            # Ignoring that component of motion would misclassify a material-locked
            # finite streak as detector-fixed when the specimen moves along the streak.
            moves.append(float(np.hypot(move_x, move_y)))
            match_scores.append(float(max_match))
            b = cur[wy - win:wy + win, wx - win:wx + win] * hann
            Bf = np.fft.rfft2(b)
            cps = Af * np.conj(Bf)
            cps /= np.maximum(np.abs(cps), 1e-9)
            resp = np.fft.irfft2(cps, s=(2 * win, 2 * win))
            mtot = float(resp.max()) + 1e-9
            mfar = float(resp[far].max()) if far.any() else 0.0
            peak_ratio = mfar / mtot
            bg_peak_ratios.append(peak_ratio)
            bg_ok_votes.append(peak_ratio >= background_peak_ratio_threshold)
        # Summarize matches by their medians to reduce the effect of isolated
        # mismatches; also retain the individual pass counts below.
        moved = float(np.median(moves))
        median_match = float(np.median(match_scores)) if match_scores else float("nan")
        median_fixed_ratio = (
            float(np.median(fixed_match_ratios))
            if fixed_match_ratios else float("nan")
        )
        static_votes = [
            (score >= float(min_static_match)) and (move <= float(max_motion_px))
            for score, move in zip(match_scores, moves)
        ]
        # The initial component check requires one supported motion state.
        # The whole-estimate check later requires support in at least 75% of
        # at least four evaluated times.
        bg_vote_fraction = float(np.mean(bg_ok_votes)) if bg_ok_votes else 0.0
        bg_ratios_finite = bool(
            bg_peak_ratios
            and all(np.isfinite(value) for value in bg_peak_ratios)
        )
        bg_ok = bool(
            bg_ratios_finite
            and max(bg_peak_ratios) >= background_peak_ratio_threshold
        )
        record["median_motion_px"] = moved
        record["median_static_match"] = median_match
        record["median_fixed_to_best_match_ratio"] = median_fixed_ratio
        record["check_motion_px"] = [float(value) for value in moves]
        record["check_static_match_scores"] = [
            float(value) for value in match_scores
        ]
        record["check_fixed_to_best_match_ratio"] = [
            float(value) for value in fixed_match_ratios
        ]
        record["check_frame_indices"] = list(evaluated_check_indices)
        record["background_vote_fraction"] = bg_vote_fraction
        record["background_vote_count"] = int(sum(bg_ok_votes))
        record["background_check_count"] = int(len(bg_peak_ratios))
        record["background_peak_ratios_finite"] = bg_ratios_finite
        record["background_peak_ratios"] = [
            float(value) for value in bg_peak_ratios
        ]
        record["background_peak_ratio_max"] = (
            float(np.max(bg_peak_ratios)) if bg_peak_ratios else 0.0
        )
        record["background_peak_ratio_median"] = (
            float(np.median(bg_peak_ratios)) if bg_peak_ratios else 0.0
        )
        static_vote_count = int(sum(static_votes))
        static_check_count = int(len(static_votes))
        record["static_vote_fraction"] = (
            float(np.mean(static_votes)) if static_votes else 0.0
        )
        record["static_vote_count"] = static_vote_count
        record["static_check_count"] = static_check_count
        if not np.isfinite(median_match) or median_match < float(min_static_match):
            _reject("pattern_match_below_threshold")
            continue
        if (
            not np.isfinite(median_fixed_ratio)
            or median_fixed_ratio < float(min_fixed_match_ratio)
        ):
            _reject("fixed_location_not_dominant")
            continue
        if moved > float(max_motion_px):
            _reject("pattern_motion_exceeds_limit")
            continue
        if not static_votes or static_vote_count * 2 < static_check_count:
            _reject("pattern_static_votes_insufficient")
            continue
        if not bg_ok:
            _reject("background_motion_unidentifiable")
            continue
        record[
            "component_verification_passed_before_material_comotion_gate"
        ] = True

        material_comotion = _evaluate_material_comotion(
            reference_hp=ref_hp,
            trajectory_frame_provider=_material_comotion_frame_provider,
            expected_check_indices=requested_material_comotion_indices,
            template=tpl,
            template_mask=m,
            template_bounds_xyxy=(x1, y1, x2, y2),
            verification_window_center_xy=(wx, wy),
            verification_half_window=win,
            background_required_motion_px=bg_required,
        )
        record["material_comotion_gate_version"] = int(
            material_comotion["gate_version"]
        )
        record["material_comotion_status"] = str(
            material_comotion["status"]
        )
        record["material_comotion_passed"] = bool(
            material_comotion["passed"]
        )
        record["material_comotion_rejection_reason"] = str(
            material_comotion["reason"]
        )
        record["material_comotion_advantage_threshold"] = float(
            material_comotion["advantage_threshold"]
        )
        record["material_comotion_fixed_mean_score"] = (
            material_comotion["fixed_mean_score"]
        )
        record["material_comotion_material_mean_score"] = (
            material_comotion["material_mean_score"]
        )
        record["material_comotion_advantage"] = (
            material_comotion["material_advantage"]
        )
        record["material_comotion_material_to_fixed_ratio"] = (
            material_comotion["material_to_fixed_ratio"]
        )
        record["material_comotion_expected_check_count"] = int(
            material_comotion["expected_check_count"]
        )
        record["material_comotion_required_check_frame_count"] = int(
            material_comotion["required_check_frame_count"]
        )
        record["material_comotion_evaluated_check_count"] = int(
            material_comotion["evaluated_check_count"]
        )
        record["material_comotion_required_reliable_check_count"] = int(
            material_comotion["required_reliable_check_count"]
        )
        record["material_comotion_reliable_check_count"] = int(
            material_comotion["reliable_check_count"]
        )
        record["material_comotion_required_coverage_count"] = int(
            material_comotion["required_coverage_count"]
        )
        record["material_comotion_used_check_count"] = int(
            material_comotion["material_model_used_check_count"]
        )
        record["material_comotion_fixed_used_check_count"] = int(
            material_comotion["fixed_model_used_check_count"]
        )
        record["material_comotion_comparison_time_basis"] = (
            material_comotion["comparison_time_basis"]
        )
        record["material_comotion_check_frame_indices"] = list(
            material_comotion["check_frame_indices"]
        )
        record["material_comotion_background_peak_ratios"] = list(
            material_comotion["background_peak_ratios"]
        )
        record["material_comotion_background_motion_xy"] = [
            list(value)
            for value in material_comotion["background_motion_xy"]
        ]
        record["material_comotion_trajectory_span_px"] = (
            material_comotion["trajectory_span_px"]
        )
        record["material_comotion_effective_minimum_trajectory_span_px"] = (
            material_comotion["effective_minimum_trajectory_span_px"]
        )
        record["material_comotion_crossfit_fold_definition"] = (
            material_comotion["crossfit_fold_definition"]
        )
        record["material_comotion_crossfit_reliability_scope"] = (
            material_comotion["crossfit_reliability_scope"]
        )
        record["material_comotion_crossfit_anchor_selection"] = (
            material_comotion["crossfit_anchor_selection"]
        )
        record["material_comotion_crossfit_combination"] = (
            material_comotion["crossfit_combination"]
        )
        record["material_comotion_crossfit_folds"] = list(
            material_comotion["crossfit_folds"]
        )
        if material_comotion["passed"] is not True:
            _reject(str(material_comotion["reason"]))
            continue

        support = component.copy()
        if residual is not None and noise_map is not None:
            res = np.asarray(residual, dtype=np.float32)
            noise = np.asarray(noise_map, dtype=np.float32)
            if res.shape == component.shape and noise.shape == component.shape:
                signed = res[component]
                sign = float(np.sign(np.median(signed))) if signed.size else 0.0
                if sign != 0.0:
                    allowed = (
                        np.sign(res) == sign
                    ) & (np.abs(res) >= float(support_sigma) * np.maximum(noise, 1e-6))
                    radius = max(2, min(24, int(np.ceil(feat_scale))))
                    # Grow through same-sign, lower-threshold pixels connected
                    # to the accepted component, rather than filling a dilation's
                    # entire footprint.
                    support = component.copy()
                    kernel = np.ones((3, 3), dtype=np.uint8)
                    for _ in range(radius):
                        grown = (
                            cv2.dilate(support.astype(np.uint8), kernel).astype(bool)
                            & allowed
                        )
                        grown |= component
                        if np.array_equal(grown, support):
                            break
                        support = grown
        record["support_area_px"] = int(support.sum())
        static_evidence[support] = True
        record["static_evidence"] = True
        record["static_evidence_before_whole_stack_gate"] = True

        record["subtraction_verified"] = True
        record["component_verification_passed_before_whole_stack_gate"] = True
        record["reason"] = "accepted"
        verified_support[support] = True
        component_records.append(record)

    # Require the whole-estimate background checks before and after excluding
    # components that follow specimen motion.
    (
        pre_material_comotion_gate,
        whole_stack_gate,
    ) = _apply_pre_comotion_whole_stack_safety_invariant(
        verified_support, static_evidence, component_records,
    )
    if n_kill:
        logger.info("静止成分の検査: %d 個の候補領域を条件不適合のため除外", n_kill)
    reason_counts = {}
    for record in component_records:
        reason = str(record["reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    source = np.asarray(residual, dtype=np.float32) if residual is not None else delta
    if source.shape != delta.shape:
        source = delta
    out = np.where(verified_support, source, np.float32(0.0)).astype(np.float32)
    material_comotion_gate = _material_comotion_gate_summary(
        component_records, requested_material_comotion_indices,
    )
    diagnostics = {
        "version": 4,
        "verification_half_window_px": int(verify_half_window),
        "static_match_threshold": float(min_static_match),
        "fixed_to_best_match_ratio_threshold": float(min_fixed_match_ratio),
        "max_pattern_motion_px": float(max_motion_px),
        "background_peak_ratio_threshold": background_peak_ratio_threshold,
        "check_frame_indices": evaluated_check_indices,
        "material_comotion_requested_check_frame_indices": list(
            requested_material_comotion_indices
        ),
        "material_comotion_check_frame_indices": list(
            material_comotion_gate["actual_check_frame_indices"]
        ),
        "support_sigma": float(support_sigma),
        "components": component_records,
        "reason_counts": reason_counts,
        "n_candidates": int(det.sum()),
        "n_static_evidence": int(static_evidence.sum()),
        "n_verified": int(np.count_nonzero(np.abs(out) > 1e-6)),
        "material_comotion_gate": material_comotion_gate,
        "pre_material_comotion_whole_stack_background_support": (
            pre_material_comotion_gate
        ),
        "whole_stack_background_support": whole_stack_gate,
    }
    if return_diagnostics:
        return out, static_evidence, diagnostics
    return out


# ------------------------------------------------------------------
# Sample-count selection and estimation diagnostics
# ------------------------------------------------------------------

# Approximate memory allowances per pixel: two sample buffers (8*K bytes)
# plus 48 bytes for estimation, or 96 bytes for verification with streamed
# co-motion frames. Entry points release the sample stack before verification.
_STATIC_MEM_BUDGET_BYTES = 2.5e9
_STATIC_K_HARD_CAP = 2000
_STATIC_STACK_BYTES_PER_PIXEL_SAMPLE = 8
_STATIC_STACK_FIXED_BYTES_PER_PIXEL = 48
_STATIC_VERIFY_BYTES_PER_PIXEL = 96


def choose_sample_count(total_frames: int, frame_hw: Tuple[int, int],
                        k_cfg: int = 0, k_max: int = 512) -> int:
    """Choose a static-layer sample count within frame and memory limits.

    A positive k_cfg requests an explicit count. Otherwise, use up to k_max
    frames. Both paths are capped by the available frames, memory estimate,
    and hard cap. At least two frames are required.

    For P = H*W pixels, the memory estimate is max(P*(48 + 8*K), P*96) bytes.
    SHINARI_GHOST_MEM_GB overrides the budget in decimal gigabytes. This
    estimate is not a bound on total process memory. More frames can reduce
    sampling variation, but cannot guarantee a more accurate fixed-layer
    estimate; see convergence_diagnostic for a split-sample comparison.
    """
    import os
    H, W = int(frame_hw[0]), int(frame_hw[1])
    if H <= 0 or W <= 0:
        raise ValueError("frame_hw must contain positive height and width")
    N = int(total_frames)
    if N < 2:
        raise ValueError("static-layer estimation requires at least 2 frames")
    try:
        budget = float(os.environ.get("SHINARI_GHOST_MEM_GB", "")) * 1e9
    except ValueError:
        budget = 0.0
    if budget <= 0 or not np.isfinite(budget):
        budget = _STATIC_MEM_BUDGET_BYTES
    pixels = H * W
    stack_fixed_bytes = pixels * _STATIC_STACK_FIXED_BYTES_PER_PIXEL
    verify_bytes = pixels * _STATIC_VERIFY_BYTES_PER_PIXEL
    bytes_per_sample = pixels * _STATIC_STACK_BYTES_PER_PIXEL_SAMPLE
    available_for_samples = budget - stack_fixed_bytes
    mem_cap = int(max(0.0, available_for_samples) // bytes_per_sample)
    minimum_bytes = max(verify_bytes, stack_fixed_bytes + 2 * bytes_per_sample)
    if budget < minimum_bytes or mem_cap < 2:
        raise MemoryError(
            "static-layer estimation cannot fit the required 2 samples "
            f"({H}x{W}, estimated minimum="
            f"{minimum_bytes / 1e9:.3g} GB, "
            f"budget={budget / 1e9:.3g} GB)"
        )
    if k_cfg and int(k_cfg) > 0:
        requested = min(int(k_cfg), _STATIC_K_HARD_CAP)
        if requested < 2:
            raise ValueError("explicit sample count must be at least 2")
        return int(min(requested, N, mem_cap))
    target = min(int(k_max) if k_max and k_max > 0 else 512,
                 _STATIC_K_HARD_CAP)
    if target < 2:
        raise ValueError("automatic sample-count cap must be at least 2")
    return int(min(N, mem_cap, target))


def convergence_diagnostic(stack: np.ndarray, *, baseline_size: int = 0,
                           converge_frac: float = 0.15) -> dict:
    """Compare residual maps from alternating-frame subsets.

    noise_floor is the median local MAD scale of the full-stack residual;
    split_half_rms is the root mean square difference between the two
    alternating-frame residual maps. Both use input intensity units.
    ratio = split_half_rms / noise_floor is dimensionless; smaller values
    indicate closer agreement relative to the estimated residual scale.

    For K >= 8, compare this RMS with the RMS after subsampling every other
    frame. improving is true when the full-stack RMS is less than 0.85 times
    that subsampled RMS. Status is 'converged' when ratio < converge_frac,
    otherwise 'improving' when that comparison passes, and 'limited' otherwise.
    Fewer than four frames produce non-finite RMS and ratio, with 'limited'
    status. These labels describe this comparison; they do not establish
    accuracy or predict the benefit of additional frames.
    """
    s = np.asarray(stack, dtype=np.float32)
    K = int(s.shape[0])
    kb = int(baseline_size) if baseline_size and baseline_size > 0 else _auto_baseline_size(s.shape[1:])

    def _delta(sub: np.ndarray) -> np.ndarray:
        M = np.median(sub, axis=0).astype(np.float32)
        return M - _local_median_2d(M, kb)

    d_full = _delta(s)
    noise = float(np.median(_tile_noise_map(d_full))) + 1e-9

    def _sh(sub: np.ndarray) -> float:
        if sub.shape[0] < 4:
            return float("nan")
        da = _delta(sub[0::2]); db = _delta(sub[1::2])
        return float(np.sqrt(np.mean((da - db) ** 2)))

    sh_full = _sh(s)
    sh_half = _sh(s[0::2]) if K >= 8 else sh_full
    ratio = sh_full / noise if np.isfinite(sh_full) else float("nan")
    improving = bool(np.isfinite(sh_full) and np.isfinite(sh_half) and sh_full < 0.85 * sh_half)
    if np.isfinite(ratio) and ratio < float(converge_frac):
        status = "converged"
    elif improving:
        status = "improving"
    else:
        status = "limited"
    return dict(k=K, noise_floor=noise, split_half_rms=float(sh_full),
                ratio=float(ratio), improving=improving, status=status)


def maybe_estimate_static_layer(params, loader) -> None:
    """Estimate enabled static-layer correction and store runtime results.

    Write the correction and motion gate to params.extra['static_layer'] and
    params.extra['motion_mask'], with candidate masks and diagnostics. Clear
    previous static-layer results before checking whether removal is enabled.
    If estimation fails, disable removal and record the failure reason so
    analysis can continue.

    The function mutates params. Concurrent analyses must use separate
    parameter instances.
    """
    extra = getattr(params, "extra", None)
    if not isinstance(extra, dict):
        extra = {}
        params.extra = extra
    # A params object may be reused after a prior analysis.  Clear every stale
    # static-layer result before doing anything, including the disabled
    # early-return path.  In particular, neither an old product-policy record
    # nor an old ``repaired`` record may describe this execution.
    _clear_static_layer_execution_results(extra)
    if not getattr(params, "preprocess_static_layer", False):
        return
    try:
        total = int(loader.total_frames())
        probe = loader.get_frame(0)
        hw = probe.shape[:2]
        del probe
        k_used = choose_sample_count(
            total, hw,
            k_cfg=int(getattr(params, "preprocess_static_layer_k", 0)),
            k_max=int(getattr(params, "preprocess_static_layer_k_max", 512)),
        )
        stack = sample_stack(loader, k_frames=k_used)
        diag = convergence_diagnostic(stack)
        # Pixel-level detection threshold: a multiple of the local MAD scale
        # applied to the unsmoothed residual. It is stored as
        # "legacy_detect_sigma" for compatibility with stored diagnostics; the
        # separate region_detect_sigma applies to smoothed region candidates.
        legacy_detect_sigma = float(
            getattr(params, "preprocess_static_layer_detect_sigma", 4.0)
        )
        delta_raw, mask, estimate_details = build_static_correction_from_stack(
            stack,
            method=str(getattr(params, "preprocess_static_layer_method", "median")),
            lo_ratio=float(getattr(params, "preprocess_static_layer_lo_ratio", 0.35)),
            hi_ratio=float(getattr(params, "preprocess_static_layer_hi_ratio", 0.60)),
            detect_sigma=legacy_detect_sigma,
            return_details=True,
            lightweight_details=True,
            region_scales=STATIC_LAYER_PRODUCT_REGION_SCALES,
            region_detect_sigma=STATIC_LAYER_PRODUCT_REGION_DETECT_SIGMA,
        )
        # Motion verification keeps several full-frame high-pass checks and connected-
        # component work arrays. It does not need the temporal sample stack.
        del stack
        # Use motion-screened components for subtraction and repair. Retain the
        # original threshold mask separately for diagnostics. A failed whole-estimate
        # check clears both correction masks.
        delta, repair_candidates, verification = verify_static_blobs(
            loader, delta_raw,
            residual=estimate_details["residual"],
            noise_map=estimate_details["noise_map"],
            return_diagnostics=True,
        )
        candidate_fraction = float(np.mean(repair_candidates))
        max_repair_candidate_fraction = 0.02
        repair_safety_declined = candidate_fraction > max_repair_candidate_fraction
        if repair_safety_declined:
            # Limit repair to sparse candidate regions. Above this area limit,
            # skip displacement replacement while retaining accepted subtraction.
            repair_candidates = np.zeros_like(repair_candidates, dtype=bool)
        verification["repair_candidate_fraction_before_safety"] = candidate_fraction
        verification["repair_candidate_fraction_limit"] = max_repair_candidate_fraction
        verification["repair_safety_declined"] = repair_safety_declined
        region_settings = estimate_details.get("region_settings") or {}
        gate_diagnostics = (
            verification.get("whole_stack_background_support") or {}
        )
        verification["product_policy"] = {
            "policy_id": STATIC_LAYER_PRODUCT_POLICY_ID,
            "region_scales": [
                float(value) for value in STATIC_LAYER_PRODUCT_REGION_SCALES
            ],
            "region_detect_sigma": float(
                STATIC_LAYER_PRODUCT_REGION_DETECT_SIGMA
            ),
            "legacy_detect_sigma": float(legacy_detect_sigma),
            "source_clip_sigma": float(
                region_settings.get("source_clip_sigma", legacy_detect_sigma)
            ),
            "region_candidate_pixel_count": int(
                estimate_details.get("region_candidate_pixel_count", 0)
            ),
            "combined_candidate_pixel_count": int(
                estimate_details.get(
                    "combined_candidate_pixel_count",
                    np.count_nonzero(np.abs(delta_raw) > 1e-6),
                )
            ),
            "background_support_gate_version": int(
                gate_diagnostics.get(
                    "gate_version", BACKGROUND_SUPPORT_GATE_VERSION,
                )
            ),
            "material_comotion_gate_version": int(
                MATERIAL_COMOTION_GATE_VERSION
            ),
            "material_comotion_advantage_threshold": float(
                MATERIAL_COMOTION_ADVANTAGE_THRESHOLD
            ),
            "material_comotion_max_check_frames": int(
                MATERIAL_COMOTION_MAX_CHECK_FRAMES
            ),
            "material_comotion_required_check_frame_count": int(
                MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT
            ),
            "material_comotion_min_reliable_fraction": float(
                MATERIAL_COMOTION_MIN_RELIABLE_FRACTION
            ),
            "material_comotion_min_reliable_check_count": int(
                MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT
            ),
            "material_comotion_required_coverage_fraction": float(
                MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION
            ),
            "material_comotion_min_trajectory_span_px": float(
                MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX
            ),
            "material_comotion_crossfit_fold_count": int(
                MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT
            ),
            "material_comotion_min_crossfit_partition_count": int(
                MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT
            ),
            "material_comotion_crossfit_definition": (
                MATERIAL_COMOTION_CROSSFIT_FOLD_DEFINITION
            ),
            "material_comotion_crossfit_anchor_selection": (
                MATERIAL_COMOTION_CROSSFIT_ANCHOR_SELECTION
            ),
            "material_comotion_crossfit_combination": (
                MATERIAL_COMOTION_CROSSFIT_COMBINATION
            ),
            "material_comotion_crossfit_reliability_scope": (
                MATERIAL_COMOTION_CROSSFIT_RELIABILITY_SCOPE
            ),
            "material_comotion_requested_check_frame_indices": list(
                verification.get(
                    "material_comotion_requested_check_frame_indices", []
                )
            ),
            "material_comotion_check_frame_indices": list(
                verification.get("material_comotion_check_frame_indices", [])
            ),
            "material_comotion_validation_status": (
                MATERIAL_COMOTION_VALIDATION_STATUS
            ),
            "check_frame_indices": list(
                verification.get("check_frame_indices", [])
            ),
            "details_mode": str(
                estimate_details.get("details_mode", "lightweight")
            ),
        }
        params.extra["static_layer"] = delta
        params.extra["motion_mask"] = mask
        params.extra["static_layer_candidates_raw"] = (np.abs(delta_raw) > 1e-6)
        params.extra["static_layer_candidates"] = repair_candidates
        params.extra["static_layer_verified"] = (np.abs(delta) > 1e-6)
        params.extra["static_layer_verification"] = verification
        params.extra["static_layer_candidate_min_overlap_fraction"] = 0.01
        params.extra["static_layer_min_correlation_deficit"] = 0.01
        params.extra["static_layer_convergence"] = diag
        logger.info(
            "ゴースト除去: 静止成分を推定（サンプル=%d/%d, 分割差の診断=%s, "
            "分割推定の差RMS=%.2f/残差尺度=%.2f）。"
            "減算対象 %.2f%% / 候補 %.2f%%",
            diag["k"], total, diag["status"], diag["split_half_rms"], diag["noise_floor"],
            100.0 * float(np.mean(np.abs(delta) > 1e-6)),
            100.0 * float(np.mean(np.abs(delta_raw) > 1e-6)))
        if diag["status"] == "improving" and k_used < total:
            logger.warning(
                "ゴースト除去: %d 枚での分割推定の差が基準を超えています。"
                "サンプル数を増やすと差が小さくなる可能性があります（総フレーム %d）。", k_used, total)
        elif diag["status"] == "limited":
            logger.info(
                "ゴースト除去: %d 枚で分割推定の一致基準を満たしていません。"
                "今回の比較では、サンプル数による改善も確認できません。", k_used)
    except Exception as exc:   # estimation failure is not fatal -> disable and continue
        logger.warning("ゴースト除去: 静的層の推定に失敗したため無効化します: %s", exc)
        params.preprocess_static_layer = False
        _clear_static_layer_execution_results(params.extra)
        params.extra[STATIC_LAYER_FAILURE_REASON_KEY] = (
            f"{type(exc).__name__}: {exc}"
        )


# ------------------------------------------------------------------
# Detection and repair of displacement cells affected by fixed-pattern candidates
# ------------------------------------------------------------------
# A repair cell must satisfy three conditions: candidate overlap, local
# correlation loss, and an outlying or non-finite displacement. These conditions
# are not statistically independent. Local polynomial replacement can alter real
# deformation, so detection and actual changes are recorded separately.

def _local_correlation_deficit(correlation: np.ndarray) -> np.ndarray:
    """Return the per-frame 5x5 local-median correlation deficit, NaN-safely."""
    import warnings
    from numpy.lib.stride_tricks import sliding_window_view

    corr = np.asarray(correlation, dtype=np.float64)
    if corr.ndim != 2 or min(corr.shape) < 1:
        raise ValueError("correlation must be a non-empty 2-D array")
    corr = np.where(np.isfinite(corr), corr, np.nan)
    windows = sliding_window_view(np.pad(corr, 2, mode="edge"), (5, 5))
    if np.isfinite(corr).all():
        neighborhood = np.median(windows, axis=(-2, -1))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            neighborhood = np.nanmedian(windows, axis=(-2, -1))
    deficit = neighborhood - corr
    deficit[~np.isfinite(corr) | ~np.isfinite(neighborhood)] = np.nan
    return deficit


def _candidate_overlap_for_result(
    candidates: np.ndarray,
    result,
    subset_size: int,
    grid_shape: Tuple[int, int],
    min_overlap_fraction: float = 0.0,
) -> np.ndarray:
    """Test a detector-fixed candidate mask at this frame's tracked grid."""
    gx = np.asarray(result.grid_x)
    gy = np.asarray(result.grid_y)
    if gx.shape != grid_shape or gy.shape != grid_shape:
        raise ValueError("tracked grid and correlation shapes must match")
    H, W = candidates.shape
    half = max(0, int(subset_size) // 2)
    overlap = np.zeros(grid_shape, dtype=bool)
    finite = np.isfinite(gx) & np.isfinite(gy)
    for i, j in zip(*np.nonzero(finite)):
        cx = int(np.rint(gx[i, j]))
        cy = int(np.rint(gy[i, j]))
        x0 = max(0, cx - half)
        x1 = min(W, cx + half + 1)
        y0 = max(0, cy - half)
        y1 = min(H, cy + half + 1)
        if x0 < x1 and y0 < y1:
            patch = candidates[y0:y1, x0:x1]
            fraction = float(np.mean(patch))
            overlap[i, j] = bool(
                patch.any() and fraction >= float(min_overlap_fraction)
            )
    return overlap


def _displacement_outlier_mask(result, grid_shape: Tuple[int, int]) -> np.ndarray:
    """Return neighborhood-median outliers and non-finite displacements.

    Use the normalized-residual variant in correction.detect_outliers_nmt.
    Include non-finite displacement components explicitly so rejected DIC
    cells remain eligible for the subsequent repair checks.
    """
    from src.core.correction import detect_outliers_nmt

    displacement = np.asarray(result.displacements)
    if displacement.ndim != 3 or displacement.shape[-1] < 2:
        raise ValueError("result displacements must have shape (rows, cols, >=2)")
    if displacement.shape[:2] != grid_shape:
        raise ValueError("result displacement and correlation shapes must match")
    u = np.asarray(displacement[..., 0])
    v = np.asarray(displacement[..., 1])
    nonfinite = ~np.isfinite(u) | ~np.isfinite(v)
    nmt = np.asarray(detect_outliers_nmt(u, v), dtype=bool)
    if nmt.shape != grid_shape:
        raise ValueError("NMT outlier mask and correlation shapes must match")
    return nmt | nonfinite


def _identify_ghost_cells_per_frame(
    results,
    candidates: np.ndarray,
    subset_size: int,
    *,
    z_thresh: float = 3.0,
    min_candidate_overlap_fraction: float = 0.0,
    min_correlation_deficit: float = 0.0,
) -> np.ndarray:
    """Return (frames, rows, cols) masks for displacement repair.

    A cell must overlap a fixed-pattern candidate, have a local correlation
    deficit, and have an outlying or non-finite displacement. Standardize the
    deficit by the pooled median and MAD scale across frames; z_thresh is a
    dimensionless threshold, not a significance level. Also require the
    absolute deficit to meet min_correlation_deficit.

    candidates is the (H, W) static-pattern-evidence mask
    (``params.extra['static_layer_candidates']``). Overlap with the tracked
    subset is evaluated independently at each frame; subset_size is the subset
    side length in pixels, and half of it sets the overlap radius.
    min_candidate_overlap_fraction is the minimum candidate fraction within the
    image-clipped subset footprint.
    """
    result_list = list(results)
    if not result_list:
        raise ValueError("at least one DIC result is required")
    cand = np.asarray(candidates, dtype=bool)
    if cand.ndim != 2 or min(cand.shape) < 1:
        raise ValueError("candidates must be a non-empty 2-D array")

    deficits = [_local_correlation_deficit(r.correlation) for r in result_list]
    grid_shape = deficits[0].shape
    if any(d.shape != grid_shape for d in deficits):
        raise ValueError("all result correlation grids must have the same shape")
    displacement_outliers = [
        _displacement_outlier_mask(result, grid_shape) for result in result_list
    ]
    finite_values = [d[np.isfinite(d)] for d in deficits if np.isfinite(d).any()]
    if not finite_values:
        return np.zeros((len(result_list),) + grid_shape, dtype=bool)
    pooled = np.concatenate(finite_values)
    center = float(np.median(pooled))
    # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
    # https://doi.org/10.1080/01621459.1993.10476408
    scale = 1.4826 * float(np.median(np.abs(pooled - center))) + 1e-9

    per_frame = np.zeros((len(result_list),) + grid_shape, dtype=bool)
    for frame_index, (result, deficit, displacement_outlier) in enumerate(
        zip(result_list, deficits, displacement_outliers)
    ):
        overlap = _candidate_overlap_for_result(
            cand, result, subset_size, grid_shape,
            min_overlap_fraction=min_candidate_overlap_fraction,
        )
        z = (deficit - center) / scale
        per_frame[frame_index] = (
            overlap & np.isfinite(deficit) & (z >= float(z_thresh))
            & (deficit >= float(min_correlation_deficit))
            & displacement_outlier
        )
    return per_frame


def repair_ghost_cells(results, ghost: np.ndarray, params,
                        progress_cb: Optional[Callable[[int, int], None]] = None) -> None:
    """Replace selected displacements with local polynomial estimates.

    ghost may be a 2-D mask applied to every result or a (frames, rows, cols)
    mask. Update tracked coordinates and strain fields using the configured
    strain measure. For affine-gradient results, only selected cells receive
    gradients from the repaired grid; other cells retain their local gradients.

    progress_cb(i, total), when provided, runs before processing each frame;
    i is one-based. It reports the frame index, not elapsed-time progress.
    """
    result_list = list(results)
    if not result_list:
        return
    masks = np.asarray(ghost, dtype=bool)
    if masks.ndim == 2:
        masks = np.broadcast_to(masks, (len(result_list),) + masks.shape)
    elif masks.ndim != 3 or masks.shape[0] != len(result_list):
        raise ValueError("ghost must be a 2-D mask or one 2-D mask per result")

    from src.core.correction import detect_outliers_nmt, fit_local_polynomial
    from src.core.dic_engine import (
        _displacement_gradients, inplane_jacobian_from_gradients,
        params_strain_measure, strain_fields_and_jacobian_from_displacement,
        strain_tensor_from_gradients,
    )
    step = float(getattr(params, "step_size", 1.0))
    sig = float(getattr(params, "displacement_smoothing_sigma", 0.0))
    sw = int(getattr(params, "strain_window", 1))
    lam = float(getattr(params, "disp_reg_lambda", 0.0))

    # Prepare all replacements before updating results, so a computation
    # failure cannot leave earlier frames partly repaired.
    updates = []
    n_total = len(result_list)
    for i, (r, frame_ghost) in enumerate(zip(result_list, masks), start=1):
        if progress_cb is not None:
            progress_cb(i, n_total)
        disp = np.asarray(r.displacements)
        if disp.ndim != 3 or disp.shape[-1] < 2:
            raise ValueError("result displacements must have shape (rows, cols, >=2)")
        if frame_ghost.shape != disp.shape[:2]:
            raise ValueError("ghost mask and result displacement shapes must match")
        if not frame_ghost.any():
            continue
        if not disp.flags.writeable:
            raise ValueError("result displacements must be writeable for ghost repair")

        grid_x_old = np.asarray(r.grid_x)
        grid_y_old = np.asarray(r.grid_y)
        exx_old = np.asarray(r.exx)
        eyy_old = np.asarray(r.eyy)
        exy_old = np.asarray(r.exy)
        for name, arr in (
            ("grid_x", grid_x_old), ("grid_y", grid_y_old),
            ("exx", exx_old), ("eyy", eyy_old), ("exy", exy_old),
        ):
            if arr.shape != frame_ghost.shape:
                raise ValueError(f"result {name} and ghost mask shapes must match")

        u_old = disp[..., 0].copy()
        v_old = disp[..., 1].copy()
        # Exclude non-finite neighbors and neighborhood-median outliers from
        # the fit. fit_local_polynomial reduces its degree when needed, uses a
        # median if the matrix fit fails, and retains values with no usable neighbors.
        neighbor_outliers = np.asarray(
            detect_outliers_nmt(u_old, v_old), dtype=bool,
        )
        if neighbor_outliers.shape != frame_ghost.shape:
            raise ValueError("NMT outlier mask and ghost mask shapes must match")
        valid_neighbors = (
            ~frame_ghost & ~neighbor_outliers
            & np.isfinite(u_old) & np.isfinite(v_old)
        )
        u_new = fit_local_polynomial(
            u_old, frame_ghost, window=2, degree=2,
            valid_mask=valid_neighbors,
        )
        v_new = fit_local_polynomial(
            v_old, frame_ghost, window=2, degree=2,
            valid_mask=valid_neighbors,
        )
        target_before = np.column_stack((
            u_old[frame_ghost], v_old[frame_ghost],
        ))
        target_after = np.column_stack((
            u_new[frame_ghost], v_new[frame_ghost],
        ))
        target_unchanged = (
            (target_before == target_after)
            | (np.isnan(target_before) & np.isnan(target_after))
        )
        if np.all(target_unchanged):
            # No fittable neighbor, or the fit reproduced the original value.
            # This frame must be a true no-op, including its stored strain arrays.
            continue
        changed_mask = np.zeros_like(frame_ghost, dtype=bool)
        changed_mask[frame_ghost] = ~np.all(target_unchanged, axis=1)
        subset_map_old = getattr(r, "progressive_subset_size", None)
        subset_map_new = None
        if subset_map_old is not None:
            subset_map_array = np.asarray(subset_map_old)
            if subset_map_array.shape != frame_ghost.shape:
                raise ValueError(
                    "progressive subset map and ghost mask shapes must match"
                )
            subset_map_new = subset_map_array.copy()
            # Zero means that this displayed displacement was fitted rather
            # than measured by one of the progressive-subset candidates.
            subset_map_new[changed_mask] = 0
        # Rejected (NaN) DIC cells retain their reference grid position. If repair
        # recovers one, add the full repaired displacement there; otherwise add the
        # finite delta at an already tracked cell.
        du = np.where(
            np.isfinite(u_old), u_new - u_old,
            np.where(frame_ghost & np.isfinite(u_new), u_new, 0.0),
        )
        dv = np.where(
            np.isfinite(v_old), v_new - v_old,
            np.where(frame_ghost & np.isfinite(v_new), v_new, 0.0),
        )
        du = np.where(frame_ghost, np.nan_to_num(du), 0.0)
        dv = np.where(frame_ghost, np.nan_to_num(dv), 0.0)
        disp_new = disp.copy()
        disp_new[..., 0] = u_new
        disp_new[..., 1] = v_new
        grid_x_new = (grid_x_old + du).astype(grid_x_old.dtype, copy=False)
        grid_y_new = (grid_y_old + dv).astype(grid_y_old.dtype, copy=False)
        # Repairing ghost cells rewrites the strain of the affected frames, so it
        # has to produce the same measure the analysis stored; otherwise repaired
        # frames would silently differ in measure from the rest.
        from_affine = bool(getattr(r, "strain_from_affine", False))
        if from_affine:
            affine_old = (
                r.affine_dudx, r.affine_dudy,
                r.affine_dvdx, r.affine_dvdy,
            )
            if any(field is None for field in affine_old):
                raise ValueError("IC-GN affine strain is missing gradient fields")
            for field in affine_old:
                if np.asarray(field).shape != frame_ghost.shape:
                    raise ValueError("affine gradient and ghost mask shapes must match")
            grid_gradients = _displacement_gradients(
                u_new, v_new, step,
                displacement_smoothing_sigma=sig,
                strain_window=sw,
                disp_reg_lambda=lam,
            )
            affine_new = tuple(
                np.where(frame_ghost, grid_field, np.asarray(old_field)).astype(
                    np.asarray(old_field).dtype, copy=False,
                )
                for old_field, grid_field in zip(affine_old, grid_gradients)
            )
            exx, eyy, exy = strain_tensor_from_gradients(
                *affine_new, measure=params_strain_measure(params),
            )
            jacobian = inplane_jacobian_from_gradients(*affine_new)
        else:
            affine_new = (None, None, None, None)
            exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(
                u_new, v_new, step, measure=params_strain_measure(params),
                displacement_smoothing_sigma=sig, strain_window=sw,
                disp_reg_lambda=lam,
            )
        updates.append((
            r, disp_new, grid_x_new, grid_y_new,
            exx.astype(exx_old.dtype, copy=False),
            eyy.astype(eyy_old.dtype, copy=False),
            exy.astype(exy_old.dtype, copy=False),
            affine_new, from_affine, jacobian, subset_map_new,
        ))

    # Preserve arrays and references before applying updates so an assignment
    # failure can restore the original result fields.
    originals = [
        (r, r.displacements.copy(), r.grid_x, r.grid_y, r.exx, r.eyy, r.exy,
         r.affine_dudx, r.affine_dudy, r.affine_dvdx, r.affine_dvdy,
         r.strain_from_affine, r.inplane_jacobian,
         getattr(r, "progressive_subset_size", None),
         getattr(r, "rematch_evidence", None),
         getattr(r, "correction_source", None))
        for r, *_ in updates
    ]
    try:
        for (r, disp_new, grid_x_new, grid_y_new, exx_new, eyy_new,
             exy_new, affine_new, from_affine, jacobian_new,
             subset_map_new) in updates:
            r.displacements[...] = disp_new
            r.grid_x = grid_x_new
            r.grid_y = grid_y_new
            r.exx = exx_new
            r.eyy = eyy_new
            r.exy = exy_new
            (r.affine_dudx, r.affine_dudy,
             r.affine_dvdx, r.affine_dvdy) = affine_new
            r.strain_from_affine = from_affine
            r.inplane_jacobian = jacobian_new
            r.progressive_subset_size = subset_map_new
            r.rematch_evidence = None
            r.correction_source = None
    except Exception:
        for (r, disp_old, grid_x_old, grid_y_old, exx_old, eyy_old, exy_old,
             dudx_old, dudy_old, dvdx_old, dvdy_old, from_affine_old,
             jacobian_old, subset_map_old, rematch_old, correction_source_old) in originals:
            r.displacements[...] = disp_old
            r.grid_x = grid_x_old
            r.grid_y = grid_y_old
            r.exx = exx_old
            r.eyy = eyy_old
            r.exy = exy_old
            r.affine_dudx = dudx_old
            r.affine_dudy = dudy_old
            r.affine_dvdx = dvdx_old
            r.affine_dvdy = dvdy_old
            r.strain_from_affine = from_affine_old
            r.inplane_jacobian = jacobian_old
            r.progressive_subset_size = subset_map_old
            r.rematch_evidence = rematch_old
            r.correction_source = correction_source_old
        raise


def _record_ghost_cell_repair(
    params, status: str, *, n_frames: int, candidate_pixels: int = 0,
    identified_frame_cells: int = 0, identified_union_cells: int = 0,
    actually_changed_frame_cells: int = 0,
    failure_reason: Optional[str] = None,
    exception_type: Optional[str] = None,
    repair_attempted: Optional[bool] = None,
) -> None:
    """Attach a small serializable record that distinguishes detection from change.

    ``identified_frame_cells`` counts selected frame/cell occurrences, whereas
    ``actually_changed_frame_cells`` counts only occurrences whose u or v value
    differs after repair.  Keeping both prevents a safe no-op caused by unavailable
    fit neighbors from being reported as an applied repair.
    """
    extra = getattr(params, "extra", None)
    if not isinstance(extra, dict):
        try:
            extra = {}
            params.extra = extra
        except Exception:
            return
    extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] = {
        # Version 2 only adds keys; every version-1 key remains available.
        # ``repair_applied`` is true only when some value actually changed.
        "version": 2,
        "status": str(status),
        "n_frames": int(max(0, n_frames)),
        "candidate_pixels": int(max(0, candidate_pixels)),
        "identified_frame_cells": int(max(0, identified_frame_cells)),
        "identified_union_cells": int(max(0, identified_union_cells)),
        "actually_changed_frame_cells": int(
            max(0, actually_changed_frame_cells)
        ),
        "repair_attempted": (
            bool(repair_attempted) if repair_attempted is not None
            else status in {"repaired", "identified_no_change"}
        ),
        "repair_applied": int(actually_changed_frame_cells) > 0,
        "failure_reason": failure_reason,
        "exception_type": exception_type,
    }


def apply_ghost_cell_repair(results, params, *, z_thresh: float = 3.0,
                            min_frames: int = 3,
                            progress_cb: Optional[Callable[[int, int], None]] = None):
    """Identify and repair selected displacement cells when removal is enabled.

    Return the 2-D union of identified cells, or None when skipped, when no
    cells are identified, or on failure. A returned mask does not mean every
    identified value changed; execution diagnostics record both counts.
    progress_cb(i, total) receives each one-based frame index before repair.
    """
    n_frames = len(results) if results is not None else 0
    if not getattr(params, "preprocess_static_layer", False):
        _record_ghost_cell_repair(
            params, "skipped_disabled", n_frames=n_frames,
        )
        return None
    cand = (getattr(params, "extra", None) or {}).get("static_layer_candidates")
    if cand is None:
        _record_ghost_cell_repair(
            params, "skipped_missing_candidates", n_frames=n_frames,
        )
        return None
    candidate_pixels = int(np.count_nonzero(np.asarray(cand, dtype=bool)))
    if results is None or n_frames < int(min_frames):
        _record_ghost_cell_repair(
            params, "skipped_insufficient_frames", n_frames=n_frames,
            candidate_pixels=candidate_pixels,
        )
        return None
    pipeline_stage = "identify"
    n_occurrences = 0
    identified_union_cells = 0
    try:
        extra = getattr(params, "extra", None) or {}
        per_frame = _identify_ghost_cells_per_frame(
            results, np.asarray(cand, dtype=bool),
            int(getattr(params, "subset_size", 17)), z_thresh=z_thresh,
            min_candidate_overlap_fraction=float(
                extra.get("static_layer_candidate_min_overlap_fraction", 0.0)
            ),
            min_correlation_deficit=float(
                extra.get("static_layer_min_correlation_deficit", 0.0)
            ),
        )
        ghost = np.any(per_frame, axis=0)
        n_occurrences = int(per_frame.sum())
        identified_union_cells = int(ghost.sum())
        if n_occurrences == 0:
            logger.info(
                "ゴーストセル修復: 固定成分候補との重なり、相関低下、変位の異常を同時に満たす解析点なし"
            )
            _record_ghost_cell_repair(
                params, "no_intervention", n_frames=n_frames,
                candidate_pixels=candidate_pixels,
            )
            return None
        pipeline_stage = "repair"
        selected_displacements_before = []
        for result, frame_ghost in zip(results, per_frame):
            displacement = np.asarray(result.displacements)
            selected_displacements_before.append(
                displacement[..., :2][frame_ghost].copy()
            )
        repair_ghost_cells(results, per_frame, params, progress_cb=progress_cb)
        actually_changed = 0
        for before, result, frame_ghost in zip(
            selected_displacements_before, results, per_frame,
        ):
            after = np.asarray(result.displacements)[..., :2][frame_ghost]
            same = (before == after) | (np.isnan(before) & np.isnan(after))
            actually_changed += int(np.count_nonzero(~np.all(same, axis=1)))
        if actually_changed > 0:
            status = "repaired"
            logger.info(
                "ゴーストセル修復: 検出延べ %d 点（位置 %d 箇所）のうち %d 点を"
                "局所多項式で置換（標準化した相関低下のしきい値 %.1f）",
                n_occurrences, int(ghost.sum()), actually_changed, z_thresh,
            )
        else:
            status = "identified_no_change"
            logger.info(
                "ゴーストセル修復: 延べ %d 点を検出しましたが、変位値は変わりませんでした"
                "（有効な近傍点が不足、または補間値と元の値が同じ）",
                n_occurrences,
            )
        _record_ghost_cell_repair(
            params, status, n_frames=n_frames,
            candidate_pixels=candidate_pixels,
            identified_frame_cells=n_occurrences,
            identified_union_cells=identified_union_cells,
            actually_changed_frame_cells=actually_changed,
            repair_attempted=True,
        )
        return ghost
    except Exception as exc:
        logger.warning("ゴーストセル修復に失敗（結果は未修復のまま続行）", exc_info=True)
        _record_ghost_cell_repair(
            params, "failed", n_frames=n_frames,
            candidate_pixels=candidate_pixels,
            identified_frame_cells=n_occurrences,
            identified_union_cells=identified_union_cells,
            failure_reason=f"{pipeline_stage}_exception",
            exception_type=type(exc).__name__,
            repair_attempted=pipeline_stage == "repair",
        )
        return None


def subtract_static_layer(
    gray: np.ndarray,
    delta: np.ndarray,
    mask: Optional[np.ndarray],
    strength: float = 1.0,
) -> np.ndarray:
    """Convert the input to float32 and subtract strength * mask * delta.

    mask=None applies the full correction. Restore the input dtype, clipping
    to its range for integer inputs. Reference and current images should use
    the same correction and strength. This operation does not interpolate
    replacement image texture.
    """
    if delta is None:
        return gray
    if delta.shape != gray.shape:
        logger.warning(
            "静的層の shape %s が入力 %s と不一致。減算をスキップ",
            delta.shape, gray.shape,
        )
        return gray
    corr = float(strength) * delta
    if mask is not None:
        if mask.shape != gray.shape:
            logger.warning("motion_mask shape 不一致。安全のため減算をスキップ")
            return gray
        corr = corr * mask
    out = gray.astype(np.float32, copy=False) - corr
    if np.issubdtype(gray.dtype, np.integer):
        info = np.iinfo(gray.dtype)
        return np.clip(out, info.min, info.max).astype(gray.dtype)
    return out.astype(gray.dtype, copy=False)
