"""Estimate DIC search radii from image-pair translations.

Fixed-reference mode compares targets with frame zero; stateful mode compares
consecutive frames. By default, every pair for the selected mode is examined.
An optional sampling limit selects pairs across the recording.

``scan_loader_motion`` returns search radii in pixels and quality-control (QC)
counts for accepted and rejected estimates. The radii use translations of
the full image or selected region; local deformation may need a larger range.
"""
from __future__ import annotations

import math
import logging
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np

from src.core.optimizer_parallel import open_analysis_threads


FIXED_REFERENCE = "fixed"
STATEFUL_REFERENCE = "stateful"


@dataclass(frozen=True)
class PhaseCorrelation:
    """Estimated translation from the first image to the second, in pixels.

    Positive ``dx`` is rightward and positive ``dy`` is downward. ``response``
    is OpenCV's dimensionless correlation-peak response, returned unchanged.
    Larger values indicate a more concentrated peak, not a calibrated
    probability that the displacement is correct.
    """

    dx: float
    dy: float
    response: float


@dataclass(frozen=True)
class MotionScanConfig:
    """Frame sampling, acceptance thresholds, and search-radius bounds.

    ``max_samples=0`` selects every pair; positive values cap the sampled
    pairs. A two-frame recording has one pair, so a cap of one is valid.
    ``min_response`` is the minimum OpenCV response. ``min_texture_std`` is
    the minimum grayscale intensity standard deviation for both images,
    measured without intensity rescaling. These are screening thresholds,
    not error bounds. Margins and search-radius limits are in pixels.
    """

    max_samples: int = 0
    min_response: float = 0.05
    min_texture_std: float = 1.0
    safety_margin: int = 5
    min_search_range: int = 5
    max_search_range: int = 100

    def __post_init__(self) -> None:
        if int(self.max_samples) < 0:
            raise ValueError("max_samples must be 0 (all pairs) or positive")
        if not math.isfinite(float(self.min_response)):
            raise ValueError("min_response must be finite")
        if not math.isfinite(float(self.min_texture_std)) or self.min_texture_std < 0:
            raise ValueError("min_texture_std must be a finite non-negative value")
        if int(self.safety_margin) < 0:
            raise ValueError("safety_margin must be non-negative")
        if int(self.min_search_range) < 0:
            raise ValueError("min_search_range must be non-negative")
        if int(self.max_search_range) < int(self.min_search_range):
            raise ValueError("max_search_range must be >= min_search_range")


@dataclass(frozen=True)
class MotionPairEstimate:
    """One attempted pair, with zero-based indices and shifts in pixels.

    ``texture_std`` is the smaller grayscale standard deviation of the pair.
    Rejected estimates remain in the results with a reason; quantities that
    could not be measured are NaN. ``accepted`` denotes passing the configured
    checks; no displacement-error estimate is calculated.
    """

    reference_index: int
    target_index: int
    dx: float
    dy: float
    response: float
    texture_std: float
    accepted: bool
    rejection_reason: str = ""


@dataclass(frozen=True)
class MotionQC:
    """Quality-control counts for the selected frame-pair mode.

    ``candidate_pair_count`` is the total possible pairs (frame count minus
    one, or zero). ``sampled_pair_count`` counts attempted pairs, including
    rejected pairs; it may be reduced by sampling or cancellation. Rejected
    pairs are counted once, at the first failed check.
    """

    total_frame_count: int
    candidate_pair_count: int
    sampled_pair_count: int
    accepted_pair_count: int
    rejected_low_texture_count: int
    rejected_low_response_count: int
    rejected_invalid_count: int
    warnings: Tuple[str, ...]

    @property
    def rejected_pair_count(self) -> int:
        return self.sampled_pair_count - self.accepted_pair_count


@dataclass(frozen=True)
class MotionSearchRecommendation:
    """Search radii in pixels, derived from accepted translation estimates.

    Each axis uses ceil(maximum absolute shift) plus the configured margin,
    clipped to the configured bounds. ``search_range`` is the larger radius.
    With no accepted pair, maxima are zero and radii use the minimum fallback.
    """

    reference_mode: str
    max_abs_dx: float
    max_abs_dy: float
    search_radius_x: int
    search_radius_y: int
    search_range: int
    safety_margin: int
    search_upper_bound: int
    clipped_by_upper_bound: bool
    qc: MotionQC
    samples: Tuple[MotionPairEstimate, ...]


def to_gray_f32(image: np.ndarray) -> np.ndarray:
    """Return a contiguous float32 image from gray, BGR, or BGRA input.

    Intensity values are not rescaled. Color conversion uses OpenCV's
    grayscale weights and ignores the alpha channel of BGRA input.
    """

    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image is empty")
    if array.ndim == 2:
        gray = array.astype(np.float32, copy=False)
    elif array.ndim == 3 and array.shape[2] == 1:
        gray = array[..., 0].astype(np.float32, copy=False)
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        # Convert to a dtype supported by cvtColor without rescaling values.
        colour = array.astype(np.float32, copy=False)
        code = cv2.COLOR_BGR2GRAY if array.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        gray = cv2.cvtColor(colour, code)
    else:
        raise ValueError(
            "image must be 2-D grayscale or have 1, 3 (BGR), or 4 (BGRA) channels"
        )
    if gray.ndim != 2 or min(gray.shape) < 2:
        raise ValueError("image must be at least 2 x 2 pixels")
    if not np.all(np.isfinite(gray)):
        raise ValueError("image contains non-finite values")
    return np.ascontiguousarray(gray, dtype=np.float32)


def phase_correlate_shift(reference: np.ndarray, target: np.ndarray) -> PhaseCorrelation:
    """Estimate translation with OpenCV phase correlation and a Hann window.

    Returns ``dx`` and ``dy`` in pixels and the unmodified OpenCV response.
    Private copies preserve both inputs because OpenCV's windowing can modify
    its source arrays in place. Phase correlation: Kuglin & Hines (1975), IEEE
    International Conference on Cybernetics and Society, pp. 163-165 (no DOI).
    """

    ref = np.array(
        to_gray_f32(reference), dtype=np.float32, order="C", copy=True)
    cur = np.array(
        to_gray_f32(target), dtype=np.float32, order="C", copy=True)
    if ref.shape != cur.shape:
        raise ValueError(f"phase-correlation shapes differ: {ref.shape} != {cur.shape}")
    window = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ref, cur, window)
    return PhaseCorrelation(float(dx), float(dy), float(response))


def scan_loader_motion(
    loader,
    roi: Optional[Tuple[int, int, int, int]] = None,
    *,
    reference_mode: str = FIXED_REFERENCE,
    config: Optional[MotionScanConfig] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    max_workers: int = 1,
) -> MotionSearchRecommendation:
    """Estimate DIC search radii from accepted frame-pair translations.

    ``loader`` supplies ``total_frames()`` and ``get_frame(index)``.
    ``roi`` is ``(x, y, width, height)`` in pixels, or None for the full image.
    Fixed mode compares selected targets to frame zero; stateful mode compares
    each selected start ``i`` with ``i + 1``. Cancellation returns the results
    collected so far. Inspect ``qc`` for skipped or rejected pairs.
    ``max_workers`` above one calculates pairs on up to four threads. Frames
    are still read on the calling thread, and the output does not change.
    """

    cfg = config or MotionScanConfig()
    cancelled = cancel_cb or (lambda: False)
    if reference_mode not in (FIXED_REFERENCE, STATEFUL_REFERENCE):
        raise ValueError(
            f"reference_mode must be {FIXED_REFERENCE!r} or {STATEFUL_REFERENCE!r}"
        )

    try:
        total_frames = max(0, int(loader.total_frames()))
    except Exception:
        logging.getLogger(__name__).warning("Motion scan could not read frame count", exc_info=True)
        return _empty_recommendation(
            reference_mode, cfg, "Could not read the loader frame count."
        )

    candidate_pairs = max(0, total_frames - 1)
    pair_indices = _representative_pairs(
        total_frames, reference_mode, int(cfg.max_samples)
    )
    if not pair_indices:
        return _empty_recommendation(
            reference_mode,
            cfg,
            "At least two frames are required; using the minimum search range.",
            total_frames=total_frames,
            candidate_pairs=candidate_pairs,
        )

    samples: List[MotionPairEstimate] = []
    low_texture = 0
    low_response = 0
    invalid = 0

    def collect(future: Future) -> None:
        nonlocal low_texture, low_response, invalid
        sample = future.result()
        if sample.rejection_reason == "low_texture":
            low_texture += 1
        elif sample.rejection_reason == "low_response":
            low_response += 1
        elif sample.rejection_reason == "invalid":
            invalid += 1
        samples.append(sample)

    fixed_ref = None
    if reference_mode == FIXED_REFERENCE:
        fixed_ref = _safe_load_prepared(loader, 0, roi)

    # Reuse the previous target as the next reference for consecutive pairs.
    cached_index = -1
    cached_frame: Optional[np.ndarray] = None
    executor = None
    window = 1
    pending: Deque[Future] = deque()
    try:
        for ref_index, target_index in pair_indices:
            if cancelled():
                break
            if reference_mode == FIXED_REFERENCE:
                ref = fixed_ref
            elif ref_index == cached_index:
                ref = cached_frame
            else:
                ref = _safe_load_prepared(loader, ref_index, roi)
            target = _safe_load_prepared(loader, target_index, roi)
            cached_index, cached_frame = target_index, target

            if executor is None:
                executor, window = open_analysis_threads(
                    max_workers, 0 if target is None else int(target.nbytes))
            # Results are taken in pair order, so the samples and their QC
            # counts match a pair-by-pair loop.
            pending.append(executor.submit(
                _estimate_pair, ref_index, target_index, ref, target, cfg))
            while len(pending) >= window:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    accepted = [sample for sample in samples if sample.accepted]
    max_dx = max((abs(sample.dx) for sample in accepted), default=0.0)
    max_dy = max((abs(sample.dy) for sample in accepted), default=0.0)
    if accepted:
        raw_x = int(math.ceil(max_dx)) + int(cfg.safety_margin)
        raw_y = int(math.ceil(max_dy)) + int(cfg.safety_margin)
    else:
        # Use the minimum fallback when no estimate passed the checks.
        raw_x = raw_y = int(cfg.min_search_range)
    radius_x = int(np.clip(raw_x, cfg.min_search_range, cfg.max_search_range))
    radius_y = int(np.clip(raw_y, cfg.min_search_range, cfg.max_search_range))
    clipped = raw_x > int(cfg.max_search_range) or raw_y > int(cfg.max_search_range)

    warnings = _qc_warnings(
        candidate_pairs=candidate_pairs,
        sampled_pairs=len(samples),
        accepted_pairs=len(accepted),
        low_texture=low_texture,
        low_response=low_response,
        invalid=invalid,
        clipped=clipped,
        upper_bound=int(cfg.max_search_range),
    )
    qc = MotionQC(
        total_frame_count=total_frames,
        candidate_pair_count=candidate_pairs,
        sampled_pair_count=len(samples),
        accepted_pair_count=len(accepted),
        rejected_low_texture_count=low_texture,
        rejected_low_response_count=low_response,
        rejected_invalid_count=invalid,
        warnings=tuple(warnings),
    )
    return MotionSearchRecommendation(
        reference_mode=reference_mode,
        max_abs_dx=float(max_dx),
        max_abs_dy=float(max_dy),
        search_radius_x=radius_x,
        search_radius_y=radius_y,
        search_range=max(radius_x, radius_y),
        safety_margin=int(cfg.safety_margin),
        search_upper_bound=int(cfg.max_search_range),
        clipped_by_upper_bound=clipped,
        qc=qc,
        samples=tuple(samples),
    )


def _estimate_pair(
    ref_index: int,
    target_index: int,
    ref: Optional[np.ndarray],
    target: Optional[np.ndarray],
    cfg: MotionScanConfig,
) -> MotionPairEstimate:
    """Check one prepared image pair and estimate its translation."""

    if ref is None or target is None or ref.shape != target.shape:
        return _rejected_sample(ref_index, target_index, "invalid")

    texture = min(float(np.std(ref)), float(np.std(target)))
    if not math.isfinite(texture) or texture < float(cfg.min_texture_std):
        return _rejected_sample(
            ref_index, target_index, "low_texture", texture_std=texture
        )

    try:
        estimate = phase_correlate_shift(ref, target)
    except (ValueError, cv2.error):
        return _rejected_sample(
            ref_index, target_index, "invalid", texture_std=texture
        )

    values = (estimate.dx, estimate.dy, estimate.response)
    if not all(math.isfinite(value) for value in values):
        return MotionPairEstimate(
            ref_index, target_index, estimate.dx, estimate.dy,
            estimate.response, texture, False, "invalid",
        )
    if estimate.response < float(cfg.min_response):
        return MotionPairEstimate(
            ref_index, target_index, estimate.dx, estimate.dy,
            estimate.response, texture, False, "low_response",
        )
    return MotionPairEstimate(
        ref_index, target_index, estimate.dx, estimate.dy,
        estimate.response, texture, True, "",
    )


def _prepare_frame(
    image: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("unsupported image dimensions")
    if roi is not None:
        if len(roi) != 4:
            raise ValueError("roi must contain x, y, width, height")
        x, y, width, height = (int(value) for value in roi)
        image_height, image_width = array.shape[:2]
        if (
            x < 0
            or y < 0
            or width < 2
            or height < 2
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError("roi is outside the image or smaller than 2 x 2")
        array = array[y:y + height, x:x + width]
    return to_gray_f32(array)


def _safe_load_prepared(loader, index: int, roi) -> Optional[np.ndarray]:
    try:
        frame = loader.get_frame(int(index))
    except Exception:
        logging.getLogger(__name__).warning("Motion scan could not load frame %d", index, exc_info=True)
        return None
    if frame is None:
        return None
    try:
        return _prepare_frame(frame, roi)
    except Exception:
        logging.getLogger(__name__).warning("Motion scan frame/ROI preparation failed at frame %d", index, exc_info=True)
        return None


def _representative_pairs(
    total_frames: int, reference_mode: str, max_samples: int
) -> List[Tuple[int, int]]:
    if total_frames < 2:
        return []
    count = (total_frames - 1 if max_samples <= 0
             else min(total_frames - 1, max_samples))
    if reference_mode == FIXED_REFERENCE:
        targets = _even_indices(1, total_frames - 1, count)
        return [(0, target) for target in targets]
    starts = _even_indices(0, total_frames - 2, count)
    return [(start, start + 1) for start in starts]


def _even_indices(first: int, last: int, count: int) -> List[int]:
    if count <= 0 or last < first:
        return []
    available = last - first + 1
    if count >= available:
        return list(range(first, last + 1))
    values = np.rint(np.linspace(first, last, count)).astype(np.int64)
    # Keep unique indices and include both endpoints.
    indices = sorted({int(value) for value in values})
    if indices[0] != first:
        indices.insert(0, first)
    if indices[-1] != last:
        indices.append(last)
    return indices[:count - 1] + [last] if len(indices) > count else indices


def _rejected_sample(
    reference_index: int,
    target_index: int,
    reason: str,
    *,
    texture_std: float = float("nan"),
) -> MotionPairEstimate:
    return MotionPairEstimate(
        reference_index=reference_index,
        target_index=target_index,
        dx=float("nan"),
        dy=float("nan"),
        response=float("nan"),
        texture_std=float(texture_std),
        accepted=False,
        rejection_reason=reason,
    )


def _qc_warnings(
    *,
    candidate_pairs: int,
    sampled_pairs: int,
    accepted_pairs: int,
    low_texture: int,
    low_response: int,
    invalid: int,
    clipped: bool,
    upper_bound: int,
) -> List[str]:
    warnings: List[str] = []
    if sampled_pairs < candidate_pairs:
        warnings.append(
            f"Scanned {sampled_pairs} frame pairs out of "
            f"{candidate_pairs} available in the full recording."
        )
    if low_texture:
        warnings.append(f"Excluded {low_texture} low-texture frame pair(s).")
    if low_response:
        warnings.append(
            f"Excluded {low_response} low phase-correlation response pair(s)."
        )
    if invalid:
        warnings.append(f"Excluded {invalid} unreadable or invalid frame pair(s).")
    if accepted_pairs == 0:
        warnings.append(
            "No motion pair passed the configured checks; using the minimum search range."
        )
    elif accepted_pairs * 2 < sampled_pairs:
        warnings.append(
            f"Only {accepted_pairs} of {sampled_pairs} sampled pair(s) passed QC."
        )
    if clipped:
        warnings.append(
            "Observed motion plus safety margin exceeded the explicit search "
            f"upper bound ({upper_bound} px); the recommendation was clipped."
        )
    return warnings


def _empty_recommendation(
    reference_mode: str,
    cfg: MotionScanConfig,
    warning: str,
    *,
    total_frames: int = 0,
    candidate_pairs: int = 0,
) -> MotionSearchRecommendation:
    minimum = int(cfg.min_search_range)
    qc = MotionQC(
        total_frame_count=total_frames,
        candidate_pair_count=candidate_pairs,
        sampled_pair_count=0,
        accepted_pair_count=0,
        rejected_low_texture_count=0,
        rejected_low_response_count=0,
        rejected_invalid_count=0,
        warnings=(warning,),
    )
    return MotionSearchRecommendation(
        reference_mode=reference_mode,
        max_abs_dx=0.0,
        max_abs_dy=0.0,
        search_radius_x=minimum,
        search_radius_y=minimum,
        search_range=minimum,
        safety_margin=int(cfg.safety_margin),
        search_upper_bound=int(cfg.max_search_range),
        clipped_by_upper_bound=False,
        qc=qc,
        samples=(),
    )


__all__ = [
    "FIXED_REFERENCE",
    "STATEFUL_REFERENCE",
    "MotionPairEstimate",
    "MotionQC",
    "MotionScanConfig",
    "MotionSearchRecommendation",
    "PhaseCorrelation",
    "phase_correlate_shift",
    "scan_loader_motion",
    "to_gray_f32",
]
