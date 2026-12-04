"""Select shared frames for digital image correlation (DIC) optimization.

A sequential scan selects frames for comparing parameter candidates and a
set for additional checks.  Selection does not depend on candidate DIC
parameters.  The report contains frame indices and feature summaries, without
decoded images; reference and adjacent images are held only during the scan.

Motion, image residuals, and phase-correlation responses guide frame selection.
These are screening measures, not ground-truth displacements.  A response below
``phase_trust_response`` excludes the shift from motion rankings and residual
alignment.  The ``trusted_*`` feature names denote this threshold test, not
verified displacement accuracy.
"""
from __future__ import annotations

import logging

import dataclasses
import hashlib
import json
import math
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.optimizer_motion import phase_correlate_shift, to_gray_f32
from src.core.optimizer_parallel import open_analysis_threads


FEATURE_NAMES = (
    "fixed_residual_p90",
    "fixed_residual_max",
    "adjacent_residual_p90",
    "adjacent_residual_max",
    "trusted_fixed_motion",
    "trusted_adjacent_motion",
    "fixed_phase_weakness",
    "adjacent_phase_weakness",
)


@dataclass(frozen=True)
class EventSamplerConfig:
    """Frame limits, image grid sizes, and heuristic screening thresholds.

    ``min_texture_std`` uses the grayscale input's intensity scale.  The two
    ``shutter_*_ratio`` values compare contrast with the first frame; they do
    not identify a physical shutter state. Peak separation is in frames.
    Input intensities must use an 8-bit-equivalent scale: 8-bit images, or the
    check images of optimizer_input.OptimizerFrameSource (reference standard
    deviation 48). Fixed contrast and residual-normalization floors are 2 and 1.
    """

    downsample_factor: int = 4
    block_rows: int = 12
    block_cols: int = 32
    uniform_count: int = 16
    comparison_limit: int = 64
    audit_limit: int = 96
    local_peaks_per_feature: int = 6
    audit_peaks_per_feature: int = 10
    peak_exclusion_radius: int = 3
    min_texture_std: float = 4.0
    shutter_texture_ratio: float = 0.12
    shutter_dynamic_range_ratio: float = 0.12
    phase_trust_response: float = 0.08

    def __post_init__(self) -> None:
        if self.downsample_factor < 1:
            raise ValueError("downsample_factor must be positive")
        if self.block_rows < 2 or self.block_cols < 2:
            raise ValueError("block grid must be at least 2 x 2")
        if self.uniform_count < 2:
            raise ValueError("uniform_count must be at least two")
        if self.comparison_limit < 2:
            raise ValueError("comparison_limit must be at least two")
        if self.audit_limit < self.comparison_limit:
            raise ValueError("audit_limit must be at least comparison_limit")
        if self.local_peaks_per_feature < 0 or self.audit_peaks_per_feature < 0:
            raise ValueError("feature peak limits must be non-negative")
        if self.audit_peaks_per_feature < self.local_peaks_per_feature:
            raise ValueError(
                "audit_peaks_per_feature must cover comparison peaks")
        if self.peak_exclusion_radius < 0:
            raise ValueError("peak_exclusion_radius must be non-negative")
        for name in (
            "min_texture_std", "shutter_texture_ratio",
            "shutter_dynamic_range_ratio", "phase_trust_response",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.phase_trust_response > 1.0:
            raise ValueError("phase_trust_response must not exceed one")


@dataclass(frozen=True)
class FrameEventFeatures:
    """Measurements for one zero-based frame index.

    ``fixed_*`` compares with frame zero; ``adjacent_*`` compares with the
    preceding valid frame only when no invalid frame intervenes.  Shifts use
    original-image pixels (right/down positive).  Texture standard deviation
    and the 95th-minus-5th percentile range use grayscale intensity units.
    Residuals are normalized image differences after phase alignment: the
    90th percentile and maximum of mean absolute differences on a 12x32 grid.
    Phase weakness is 1-response; motion uses the larger absolute axis shift.
    Residuals and phase responses are dimensionless; unavailable values are NaN.
    Frame zero has a fixed shift and residual of zero, with response one.
    """

    frame_index: int
    input_valid: bool
    input_reason: str
    texture_std: float
    dynamic_range: float
    fixed_phase_response: float
    adjacent_phase_response: float
    fixed_dx: float
    fixed_dy: float
    adjacent_dx: float
    adjacent_dy: float
    fixed_residual_p90: float
    fixed_residual_max: float
    adjacent_residual_p90: float
    adjacent_residual_max: float


@dataclass(frozen=True)
class FeatureSummary:
    """Statistics of finite feature values; p90 and p99 are percentiles.

    Missing values are excluded.  An empty feature has count zero, NaN
    statistics, and no maximum frame index.
    """

    feature_name: str
    finite_count: int
    minimum: float
    median: float
    p90: float
    p99: float
    maximum: float
    maximum_frame_index: Optional[int]


@dataclass(frozen=True)
class EventSamplerReport:
    """Selected frame indices, reasons, and summaries of the scanned frames.

    ``audit_frame_ids`` includes ``comparison_frame_ids``.  Truncation flags
    indicate selection limits; ``cancelled`` indicates an incomplete scan.
    """

    total_frame_count: int
    all_frames_seen: int
    input_invalid_count: int
    comparison_frame_ids: Tuple[int, ...]
    audit_frame_ids: Tuple[int, ...]
    comparison_reasons: Tuple[Tuple[int, Tuple[str, ...]], ...]
    audit_reasons: Tuple[Tuple[int, Tuple[str, ...]], ...]
    feature_summaries: Tuple[FeatureSummary, ...]
    feature_sha256: str
    comparison_truncated: bool
    audit_truncated: bool
    cancelled: bool


@dataclass(frozen=True)
class _ScanReference:
    """First-frame images and contrast values shared by every later frame."""

    full: np.ndarray
    small: np.ndarray
    texture: float
    dynamic_range: float


@dataclass(frozen=True)
class _PreparedFrame:
    """One scanned frame; ``full`` and ``small`` are None for a rejected input."""

    valid: bool
    reason: str
    texture: float
    dynamic_range: float
    full: Optional[np.ndarray]
    small: Optional[np.ndarray]


def screen_recording_events(
    loader,
    roi: Optional[Tuple[int, int, int, int]],
    config: Optional[EventSamplerConfig] = None,
    *,
    cancel_cb: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    max_workers: int = 1,
) -> EventSamplerReport:
    """Scan frames once to select a common comparison set and additional checks.

    The loader provides ``total_frames()`` and ``get_frame(index)``; indices
    are requested in ascending order until completion or cancellation.  The
    optional ROI is ``(x, y, width, height)`` in original-image pixels.
    Frames rejected for decoding or contrast retain their indices but do not
    contribute motion values.  The first frame supplies the reference and must
    decode to a finite image; otherwise ValueError is raised.  At least two
    frames are required.  ``progress_cb`` receives scanned and total counts.
    ``max_workers`` above one calculates features on up to four threads.
    Frames are still read on the calling thread, callbacks run there, and the
    report does not change.
    """

    cfg = config or EventSamplerConfig()
    cancelled = cancel_cb or (lambda: False)
    total = max(0, int(loader.total_frames()))
    if total < 2:
        raise ValueError("event screening requires at least two frames")

    features: List[FrameEventFeatures] = []
    seen = 0
    was_valid: Optional[bool] = None
    transitions: List[Tuple[int, str]] = []
    reference: Optional[_ScanReference] = None
    previous: Optional[Future] = None
    executor = None
    window = 1
    pending: Deque[Tuple[int, Future, Future]] = deque()

    def collect(index: int, prepared: Future, finished: Future) -> None:
        # Validity transitions and progress follow the frame order, whichever
        # thread finished first.
        nonlocal was_valid
        frame = prepared.result()
        feature = finished.result()
        if was_valid is not None and frame.valid != was_valid:
            transitions.append(
                (index, "input_resumed" if frame.valid else "input_lost"))
        was_valid = frame.valid
        features.append(feature)
        if progress_cb is not None:
            progress_cb(index + 1, total)

    try:
        for index in range(total):
            if cancelled():
                break
            load_error = None
            try:
                image = loader.get_frame(int(index))
            except Exception as exc:
                logging.getLogger(__name__).warning("Event screening could not load frame %d", index, exc_info=True)
                load_error = exc
                image = None
            seen += 1
            if index == 0:
                full = _prepared_roi(image, roi)
                if full is None:
                    raise ValueError("event-screening reference frame is invalid") from load_error
                reference_std, reference_range = _texture_statistics(full)
                reference = _ScanReference(
                    full, _downsample(full, cfg),
                    reference_std, reference_range)
                features.append(_reference_feature(
                    reference_std, reference_range))
                was_valid = True
                if progress_cb is not None:
                    progress_cb(seen, total)
                executor, window = open_analysis_threads(
                    max_workers, int(np.asarray(image).nbytes) + 2 * int(full.nbytes))
                previous = Future()
                previous.set_result(_PreparedFrame(
                    True, "reference", reference_std, reference_range,
                    reference.full, reference.small))
                continue

            prepared = executor.submit(
                _prepare_scanned_frame, image, roi, reference, cfg)
            # A frame's adjacent comparison waits for its predecessor, which
            # was submitted first and never waits itself, so it cannot block
            # the pool.
            finished = executor.submit(
                _frame_features, index, prepared, previous, reference, cfg)
            pending.append((index, prepared, finished))
            previous = prepared
            while len(pending) >= window:
                collect(*pending.popleft())
        while pending:
            collect(*pending.popleft())
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    selection_total = seen
    comparison, comparison_reasons, comparison_truncated = _select_events(
        features, transitions, selection_total, cfg,
        limit=int(cfg.comparison_limit),
        peaks_per_feature=int(cfg.local_peaks_per_feature),
        complete=(seen == total),
    )
    audit, audit_reasons, audit_truncated = _select_events(
        features, transitions, selection_total, cfg,
        limit=int(cfg.audit_limit),
        peaks_per_feature=int(cfg.audit_peaks_per_feature),
        complete=(seen == total),
    )
    # Include every comparison frame in the additional-check selection.
    audit_set = set(audit)
    audit_reason_map = {index: set(reasons)
                        for index, reasons in audit_reasons}
    for index, reasons in comparison_reasons:
        audit_set.add(index)
        audit_reason_map.setdefault(index, set()).update(reasons)
    if len(audit_set) > int(cfg.audit_limit):
        audit_truncated = True
        audit_set, audit_reason_map = _trim_selection(
            audit_set, audit_reason_map, int(cfg.audit_limit),
            selection_total, protected=set(comparison))
    audit = tuple(sorted(audit_set))
    audit_reasons = tuple(
        (index, tuple(sorted(audit_reason_map[index]))) for index in audit)

    summaries = _feature_summaries(features, cfg)
    return EventSamplerReport(
        total_frame_count=total,
        all_frames_seen=int(seen),
        input_invalid_count=sum(not item.input_valid for item in features),
        comparison_frame_ids=tuple(comparison),
        audit_frame_ids=tuple(audit),
        comparison_reasons=tuple(comparison_reasons),
        audit_reasons=tuple(audit_reasons),
        feature_summaries=summaries,
        feature_sha256=_feature_hash(features),
        comparison_truncated=bool(comparison_truncated),
        audit_truncated=bool(audit_truncated),
        cancelled=bool(seen < total),
    )


def _prepare_scanned_frame(
    image: Optional[np.ndarray],
    roi: Optional[Tuple[int, int, int, int]],
    reference: _ScanReference,
    cfg: EventSamplerConfig,
) -> _PreparedFrame:
    """Crop one frame and decide whether its input is usable."""

    full = _prepared_roi(image, roi)
    valid, reason, texture, dynamic_range = _input_state(
        full, reference.full, reference.texture, reference.dynamic_range, cfg)
    if not valid or full is None:
        return _PreparedFrame(False, reason, texture, dynamic_range, None, None)
    return _PreparedFrame(
        True, reason, texture, dynamic_range, full, _downsample(full, cfg))


def _frame_features(
    index: int,
    prepared: Future,
    previous: Future,
    reference: _ScanReference,
    cfg: EventSamplerConfig,
) -> FrameEventFeatures:
    """Compare one prepared frame with the first and the preceding frame."""

    frame = prepared.result()
    if not frame.valid:
        return _invalid_feature(
            index, frame.reason, frame.texture, frame.dynamic_range)
    fixed = _pair_features(
        reference.full, reference.small, frame.full, frame.small, cfg,
        full_resolution_residual=True)
    before = previous.result()
    adjacent = (
        _pair_features(
            before.full, before.small, frame.full, frame.small, cfg,
            # Fixed-reference residuals use the original ROI resolution.
            # Adjacent residuals use the configured resized images to
            # avoid a second full-size warp per frame.
            full_resolution_residual=False)
        if before.full is not None and before.small is not None
        else _missing_pair_features()
    )
    return FrameEventFeatures(
        int(index), True, "usable", float(frame.texture),
        float(frame.dynamic_range),
        float(fixed[0]), float(adjacent[0]),
        float(fixed[1]), float(fixed[2]),
        float(adjacent[1]), float(adjacent[2]),
        float(fixed[3]), float(fixed[4]),
        float(adjacent[3]), float(adjacent[4]),
    )


def _prepared_roi(
    image: Optional[np.ndarray],
    roi: Optional[Tuple[int, int, int, int]],
) -> Optional[np.ndarray]:
    if image is None:
        return None
    try:
        source = np.asarray(image)
        if source.ndim < 2:
            return None
        if roi is not None:
            x, y, width, height = (int(value) for value in roi)
            if (
                x < 0 or y < 0 or width < 8 or height < 8
                or x + width > source.shape[1]
                or y + height > source.shape[0]
            ):
                return None
            source = source[y:y + height, x:x + width]
        gray = to_gray_f32(source)
    except (TypeError, ValueError):
        return None
    if min(gray.shape, default=0) < 8:
        return None
    if not np.all(np.isfinite(gray)):
        return None
    return np.ascontiguousarray(gray, dtype=np.float32)


def _downsample(image: np.ndarray, cfg: EventSamplerConfig) -> np.ndarray:
    factor = int(cfg.downsample_factor)
    width = max(16, int(math.ceil(image.shape[1] / factor)))
    height = max(16, int(math.ceil(image.shape[0] / factor)))
    return cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)


def _texture_statistics(image: np.ndarray) -> Tuple[float, float]:
    texture = float(np.std(image))
    p05, p95 = np.percentile(image, (5.0, 95.0))
    return texture, float(p95 - p05)


def _input_state(
    image: Optional[np.ndarray],
    reference: Optional[np.ndarray],
    reference_std: float,
    reference_range: float,
    cfg: EventSamplerConfig,
) -> Tuple[bool, str, float, float]:
    if image is None or reference is None or image.shape != reference.shape:
        return False, "frame_invalid", float("nan"), float("nan")
    texture, dynamic_range = _texture_statistics(image)
    low_texture = texture < max(
        float(cfg.min_texture_std),
        float(cfg.shutter_texture_ratio) * float(reference_std))
    low_range = dynamic_range < max(
        2.0, float(cfg.shutter_dynamic_range_ratio) * float(reference_range))
    if low_texture and low_range:
        return False, "shutter_or_occlusion", texture, dynamic_range
    return True, "usable", texture, dynamic_range


def _pair_features(
    reference_full: np.ndarray,
    reference_small: np.ndarray,
    target_full: np.ndarray,
    target_small: np.ndarray,
    cfg: EventSamplerConfig,
    *,
    full_resolution_residual: bool,
) -> Tuple[float, float, float, float, float]:
    try:
        phase = phase_correlate_shift(reference_small, target_small)
    except (ValueError, cv2.error):
        return _missing_pair_features()
    response = float(phase.response)
    scale_x = float(target_full.shape[1]) / float(target_small.shape[1])
    scale_y = float(target_full.shape[0]) / float(target_small.shape[0])
    dx = float(phase.dx) * scale_x
    dy = float(phase.dy) * scale_y
    # Below-threshold responses contribute a phase-weakness feature, while
    # their shifts are excluded from residual alignment and motion rankings.
    trusted = response >= float(cfg.phase_trust_response)
    if full_resolution_residual:
        residual_reference = reference_full
        residual_target = target_full
        alignment_dx = dx if trusted else 0.0
        alignment_dy = dy if trusted else 0.0
    else:
        residual_reference = reference_small
        residual_target = target_small
        alignment_dx = float(phase.dx) if trusted else 0.0
        alignment_dy = float(phase.dy) if trusted else 0.0
    residual_p90, residual_max = _aligned_block_residual(
        residual_reference, residual_target,
        alignment_dx, alignment_dy, cfg)
    return response, dx, dy, residual_p90, residual_max


def _missing_pair_features() -> Tuple[float, float, float, float, float]:
    return (float("nan"),) * 5


def _aligned_block_residual(
    reference: np.ndarray,
    target: np.ndarray,
    dx: float,
    dy: float,
    cfg: EventSamplerConfig,
) -> Tuple[float, float]:
    if not all(math.isfinite(value) for value in (dx, dy)):
        return float("nan"), float("nan")
    matrix = np.asarray([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    aligned = cv2.warpAffine(
        target, matrix, (target.shape[1], target.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )
    # Normalize each image by its own mean and standard deviation (floor 1).
    # Summarize absolute intensity differences on the configured block grid.
    ref_std = max(float(np.std(reference)), 1.0)
    target_std = max(float(np.std(aligned)), 1.0)
    difference = np.abs(
        (reference - float(np.mean(reference))) / ref_std
        - (aligned - float(np.mean(aligned))) / target_std)
    blocks = cv2.resize(
        difference,
        (int(cfg.block_cols), int(cfg.block_rows)),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float64)
    finite = blocks[np.isfinite(blocks)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(finite, 90.0)), float(np.max(finite))


def _reference_feature(texture: float, dynamic_range: float) -> FrameEventFeatures:
    return FrameEventFeatures(
        0, True, "reference", texture, dynamic_range,
        1.0, float("nan"), 0.0, 0.0, float("nan"), float("nan"),
        0.0, 0.0, float("nan"), float("nan"))


def _invalid_feature(
    index: int, reason: str, texture: float, dynamic_range: float,
) -> FrameEventFeatures:
    nan = float("nan")
    return FrameEventFeatures(
        int(index), False, str(reason), float(texture), float(dynamic_range),
        nan, nan, nan, nan, nan, nan, nan, nan, nan, nan)


def _feature_values(
    features: Sequence[FrameEventFeatures],
    feature_name: str,
    cfg: EventSamplerConfig,
) -> np.ndarray:
    # Residuals, threshold-qualified motion, and phase weakness are ranked
    # separately; larger values receive higher priority within each feature.
    values = np.full(len(features), np.nan, dtype=np.float64)
    for position, item in enumerate(features):
        if not item.input_valid:
            continue
        if feature_name == "trusted_fixed_motion":
            if item.fixed_phase_response >= float(cfg.phase_trust_response):
                # Later DIC search range is an axis-wise radius, so rank motion
                # by its largest axis extent rather than Euclidean magnitude.
                values[position] = max(
                    abs(float(item.fixed_dx)), abs(float(item.fixed_dy)))
        elif feature_name == "trusted_adjacent_motion":
            if item.adjacent_phase_response >= float(cfg.phase_trust_response):
                values[position] = max(
                    abs(float(item.adjacent_dx)),
                    abs(float(item.adjacent_dy)))
        elif feature_name == "fixed_phase_weakness":
            if math.isfinite(item.fixed_phase_response):
                values[position] = 1.0 - float(item.fixed_phase_response)
        elif feature_name == "adjacent_phase_weakness":
            if math.isfinite(item.adjacent_phase_response):
                values[position] = 1.0 - float(item.adjacent_phase_response)
        else:
            values[position] = float(getattr(item, feature_name))
    return values


def _select_events(
    features: Sequence[FrameEventFeatures],
    transitions: Sequence[Tuple[int, str]],
    total: int,
    cfg: EventSamplerConfig,
    *,
    limit: int,
    peaks_per_feature: int,
    complete: bool,
) -> Tuple[
    Tuple[int, ...], Tuple[Tuple[int, Tuple[str, ...]], ...], bool,
]:
    reasons: Dict[int, set[str]] = {}
    protected: set[int] = set()

    def add(index: int, reason: str) -> None:
        if 0 <= int(index) < total:
            reasons.setdefault(int(index), set()).add(str(reason))

    add(0, "recording_start")
    protected.add(0)
    add(total - 1, "recording_end" if complete else "scan_stop")
    protected.add(total - 1)
    count = min(max(2, int(cfg.uniform_count)), total)
    uniform_indices = tuple(int(index) for index in np.unique(
        np.rint(np.linspace(0, total - 1, count)).astype(int)))
    for index in uniform_indices:
        add(int(index), "uniform")
        protected.add(int(index))
    for index, reason in transitions:
        for neighbour in (index - 1, index):
            add(neighbour, reason)

    for feature_name in FEATURE_NAMES:
        values = _feature_values(features, feature_name, cfg)
        finite_indices = np.flatnonzero(np.isfinite(values))
        if finite_indices.size:
            # Keep the absolute maximum independently of local-peak budgets.
            # np.argmax deterministically chooses the earliest exact tie.
            maximum_index = int(finite_indices[
                int(np.argmax(values[finite_indices]))])
            add(maximum_index, f"feature_max:{feature_name}")
            add(maximum_index, f"feature:{feature_name}")
            protected.add(maximum_index)
        for rank, index in enumerate(_ranked_local_peaks(
            values, peaks_per_feature, int(cfg.peak_exclusion_radius))
        ):
            add(index, f"feature:{feature_name}")
            add(index, f"feature_rank:{feature_name}:{rank:04d}")

    truncated = len(reasons) > limit
    selected, reasons = _trim_selection(
        set(reasons), reasons, limit, total, protected=protected)
    return (
        tuple(sorted(selected)),
        tuple((index, tuple(sorted(reasons[index])))
              for index in sorted(selected)),
        bool(truncated),
    )


def _ranked_local_peaks(
    values: np.ndarray, count: int, exclusion_radius: int,
) -> Tuple[int, ...]:
    if count <= 0:
        return ()
    array = np.asarray(values, dtype=np.float64)
    finite_indices = np.flatnonzero(np.isfinite(array))
    if finite_indices.size == 0:
        return ()
    local: List[int] = []
    for index in finite_indices:
        left = array[index - 1] if index > 0 else float("-inf")
        right = array[index + 1] if index + 1 < len(array) else float("-inf")
        if (
            (not math.isfinite(left) or array[index] >= left)
            and (not math.isfinite(right) or array[index] >= right)
        ):
            local.append(int(index))
    ranked = sorted(local, key=lambda index: (-array[index], index))
    chosen: List[int] = []
    for index in ranked:
        if all(abs(index - selected) > exclusion_radius for selected in chosen):
            chosen.append(index)
            if len(chosen) >= count:
                break
    return tuple(chosen)


def _trim_selection(
    selected: set[int],
    reasons: Dict[int, set[str]],
    limit: int,
    total: int,
    protected: Optional[set[int]] = None,
) -> Tuple[set[int], Dict[int, set[str]]]:
    if len(selected) <= limit:
        return selected, reasons
    protected_set = set(protected or ()) & selected
    mandatory = protected_set | {
        index for index in selected
        if (
            reasons.get(index, set()).intersection({
                "recording_start", "recording_end", "scan_stop", "uniform",
            })
            or any(reason.startswith("feature_max:")
                   for reason in reasons.get(index, set()))
        )
    }
    if len(mandatory) > limit:
        # Keep the protected set if it fits (including the comparison set
        # when trimming the additional checks).  Fill remaining slots with
        # endpoints, feature maxima, and then samples of the uniform selection.
        kept_mandatory = (
            set(protected_set)
            if protected_set and len(protected_set) <= limit else set()
        )
        endpoints = {
            index for index in mandatory
            if reasons[index].intersection({
                "recording_start", "recording_end", "scan_stop"})
        }
        kept_mandatory.update(sorted(
            endpoints - kept_mandatory
        )[:max(0, limit - len(kept_mandatory))])
        maximum_frames = sorted(
            (
                index for index in mandatory - kept_mandatory
                if any(reason.startswith("feature_max:")
                       for reason in reasons[index])
            ),
            key=lambda index: (
                -sum(reason.startswith("feature_max:")
                     for reason in reasons[index]),
                index,
            ),
        )
        kept_mandatory.update(maximum_frames[
            :max(0, limit - len(kept_mandatory))])
        if len(kept_mandatory) < limit:
            uniform_frames = sorted(
                index for index in mandatory - kept_mandatory
                if "uniform" in reasons[index])
            kept_mandatory.update(_time_spanning_pick(
                uniform_frames, limit - len(kept_mandatory)))
        if len(kept_mandatory) < limit:
            kept_mandatory.update(_time_spanning_pick(
                tuple(mandatory - kept_mandatory),
                limit - len(kept_mandatory)))
        mandatory = kept_mandatory

    kept = set(mandatory)
    # Allocate about half the remaining slots to peaks, cycling through
    # FEATURE_NAMES, then select validity transitions.  Reuse spare slots
    # for further peaks and remaining candidates.
    remaining_slots = max(0, int(limit) - len(kept))
    desired_feature_slots = (remaining_slots + 1) // 2
    feature_frames = _fair_feature_peak_pick(
        selected - kept, reasons, desired_feature_slots)
    kept.update(feature_frames)

    remaining_slots = max(0, int(limit) - len(kept))
    transition_frames = sorted(
        index for index in selected - kept
        if reasons[index].intersection({"input_lost", "input_resumed"})
    )
    kept.update(_time_spanning_pick(transition_frames, remaining_slots))

    remaining_slots = max(0, int(limit) - len(kept))
    kept.update(_fair_feature_peak_pick(
        selected - kept, reasons, remaining_slots))

    remaining_slots = max(0, int(limit) - len(kept))
    if remaining_slots:
        kept.update(_time_spanning_pick(
            tuple(selected - kept), remaining_slots))
    return kept, {index: reasons[index] for index in kept}


def _fair_feature_peak_pick(
    candidates: set[int],
    reasons: Dict[int, set[str]],
    count: int,
) -> Tuple[int, ...]:
    """Round-robin ranked local peaks across all event features."""

    requested = int(count)
    if requested <= 0 or not candidates:
        return ()
    pools: Dict[str, List[Tuple[int, int]]] = {
        name: [] for name in FEATURE_NAMES}
    prefix = "feature_rank:"
    for index in sorted(candidates):
        for reason in reasons.get(index, set()):
            if not reason.startswith(prefix):
                continue
            try:
                _prefix, name, rank_text = reason.split(":", 2)
                rank = int(rank_text)
            except (TypeError, ValueError):
                continue
            if name in pools:
                pools[name].append((rank, int(index)))
    for values in pools.values():
        values.sort()

    chosen: List[int] = []
    positions = {name: 0 for name in FEATURE_NAMES}
    while len(chosen) < requested:
        added = False
        for name in FEATURE_NAMES:
            pool = pools[name]
            while (
                positions[name] < len(pool)
                and pool[positions[name]][1] in chosen
            ):
                positions[name] += 1
            if positions[name] >= len(pool):
                continue
            index = int(pool[positions[name]][1])
            positions[name] += 1
            if index not in chosen:
                chosen.append(index)
                added = True
                if len(chosen) >= requested:
                    break
        if not added:
            break
    return tuple(chosen)


def _time_spanning_pick(
    values: Sequence[int], count: int,
) -> Tuple[int, ...]:
    """Pick evenly spaced positions in the sorted unique frame indices."""

    ordered = tuple(sorted({int(value) for value in values}))
    requested = int(count)
    if requested <= 0 or not ordered:
        return ()
    if len(ordered) <= requested:
        return ordered
    if requested == 1:
        return (ordered[(len(ordered) - 1) // 2],)
    positions = np.unique(np.rint(np.linspace(
        0, len(ordered) - 1, requested)).astype(np.int64))
    return tuple(ordered[int(position)] for position in positions)


def _feature_summaries(
    features: Sequence[FrameEventFeatures],
    cfg: EventSamplerConfig,
) -> Tuple[FeatureSummary, ...]:
    output: List[FeatureSummary] = []
    for name in FEATURE_NAMES:
        values = _feature_values(features, name, cfg)
        finite_indices = np.flatnonzero(np.isfinite(values))
        if finite_indices.size == 0:
            output.append(FeatureSummary(
                name, 0, float("nan"), float("nan"), float("nan"),
                float("nan"), float("nan"), None))
            continue
        finite = values[finite_indices]
        maximum_position = int(finite_indices[int(np.argmax(finite))])
        output.append(FeatureSummary(
            name, int(finite.size), float(np.min(finite)),
            float(np.median(finite)), float(np.percentile(finite, 90.0)),
            float(np.percentile(finite, 99.0)), float(np.max(finite)),
            int(features[maximum_position].frame_index),
        ))
    return tuple(output)


def _feature_hash(features: Sequence[FrameEventFeatures]) -> str:
    """Hash serialized feature records, with non-finite floats encoded as 'nan'."""

    records = []
    for item in features:
        row = dataclasses.asdict(item)
        records.append({
            key: (
                value if not isinstance(value, float) or math.isfinite(value)
                else "nan"
            )
            for key, value in row.items()
        })
    encoded = json.dumps(
        records, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "EventSamplerConfig",
    "EventSamplerReport",
    "FeatureSummary",
    "FrameEventFeatures",
    "screen_recording_events",
]
