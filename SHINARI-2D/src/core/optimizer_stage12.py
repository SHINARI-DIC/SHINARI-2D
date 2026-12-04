"""Diagnostic subset-size comparison on the recording supplied by the user.

Compare subset sizes on the supplied images using a common digital image
correlation (DIC) configuration.

Stage 1 estimates the fixed-reference motion range.  Stage 2 evaluates odd
subset sizes with zero-mean normalized cross-correlation (ZNCC), Gaussian
subpixel interpolation, a fixed frame-zero reference, and no displacement
smoothing or regularization.  Each candidate is summarized by its valid points
and by whether its search window was sufficient.  The output compares
candidates on these images; it does not establish accuracy against known
displacement or apply settings automatically.
"""
from __future__ import annotations

import dataclasses
import math
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core import optimizer_parallel
from src.core.dic_engine import DICEngine, DICParameters
from src.core.hardware import limit_native_threads
from src.core.optimizer_input import OptimizerFrameSource, baseline_extra
from src.core.optimizer_parallel import (
    OptimizerPoolCancelled,
    OptimizerPoolFailure,
    OptimizerProcessPool,
    SharedFrameStack,
)
from src.core.optimizer_event_sampler import (
    EventSamplerConfig,
    EventSamplerReport,
    screen_recording_events,
)
from src.core.optimizer_motion import (
    FIXED_REFERENCE,
    MotionScanConfig,
    MotionSearchRecommendation,
    scan_loader_motion,
    to_gray_f32,
)
from src.core.optimizer_stage12_edge_v2 import (
    AdjacentSubsetVerification,
    CandidateEdgeState,
    EdgeEvidenceConfig,
    EdgeHit,
    EdgePointKey,
    EdgeVerificationPlan,
    EdgeVerificationRecord,
    assess_edge_candidates,
    cluster_edge_hits,
    immediate_neighbour_subset_sizes,
    plan_edge_verification,
)



@dataclass(frozen=True)
class Stage12Config:
    """Configure frame sampling, subset sizes, and search checks.

    Pixel thresholds are application heuristics, not calibrated measurement
    uncertainties or acceptance criteria.
    """

    subset_min: int = 7
    subset_max: int = 49
    subset_step: int = 2
    sample_frame_count: int = 16
    motion_extreme_frame_count: int = 8
    # Limit the number of motion-scan pairs; zero selects every pair.
    # Sampling spans the recording but does not impose a wall-clock limit.
    motion_sample_count: int = 512
    target_grid_points: int = 700
    min_valid_zncc: float = 0.60
    motion_safety_margin: int = 8
    min_search_range: int = 6
    max_search_range: int = 128
    # Responses below this threshold do not set the initial search width.
    # Selected low-response frames receive a separate wide-window DIC check.
    phase_stress_min_response: float = 0.08
    low_response_audit_subset_sizes: Tuple[int, ...] = (9, 17, 27)
    low_response_audit_grid_rows: int = 3
    low_response_audit_grid_cols: int = 7
    low_response_audit_min_zncc: float = 0.60
    low_response_audit_min_peak_gap: float = 0.04
    low_response_audit_agreement_px: float = 2.0
    low_response_audit_closure_px: float = 1.0
    low_response_audit_workers: int = 4
    # Frame limit for wide-window checks of low phase responses; zero
    # checks every selected low-response/event frame.  All candidates share it.
    low_response_audit_max_frames: int = 96
    event_screening_enabled: bool = True
    event_comparison_frame_limit: int = 64
    event_audit_frame_limit: int = 96
    search_adjacent_agreement_px: float = 0.50
    # Limit retained edge-point records.  Exceeding either limit requests
    # a wider sweep when available, then excludes an unresolved candidate.
    # A truncated inventory is not used to accept a candidate.
    search_edge_max_raw_hits_per_candidate: int = 4096
    search_edge_max_raw_hits_total: int = 32768
    input_min_texture_std: float = 4.0
    shutter_texture_ratio: float = 0.12
    shutter_dynamic_range_ratio: float = 0.12

    def __post_init__(self) -> None:
        if self.subset_min < 5 or self.subset_max < self.subset_min:
            raise ValueError("subset range is invalid")
        if self.subset_step < 1:
            raise ValueError("subset_step must be positive")
        if self.sample_frame_count < 2:
            raise ValueError("sample_frame_count must be at least two")
        if self.motion_extreme_frame_count < 0:
            raise ValueError("motion_extreme_frame_count must be non-negative")
        if self.motion_sample_count != 0 and self.motion_sample_count < 2:
            raise ValueError("motion_sample_count must be zero or at least two")
        if self.low_response_audit_max_frames < 0:
            raise ValueError("low-response audit limit must be non-negative")
        if self.event_comparison_frame_limit < 2:
            raise ValueError("event comparison limit must be at least two")
        if self.event_audit_frame_limit < self.event_comparison_frame_limit:
            raise ValueError(
                "event audit limit must cover the event comparison limit")
        if (
            self.event_screening_enabled
            and self.low_response_audit_max_frames != 0
            and self.low_response_audit_max_frames
            < self.event_audit_frame_limit
        ):
            raise ValueError(
                "low-response audit limit must be zero (exhaustive) or "
                "cover the event audit limit")
        if self.target_grid_points < 16:
            raise ValueError("target_grid_points must be at least 16")
        for name in (
            "min_valid_zncc", "shutter_texture_ratio",
            "shutter_dynamic_range_ratio",
            "phase_stress_min_response",
            "low_response_audit_min_zncc",
            "low_response_audit_min_peak_gap",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if not math.isclose(
            float(self.min_valid_zncc),
            float(self.low_response_audit_min_zncc),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "candidate-valid and local edge-confirmation ZNCC thresholds "
                "must be identical"
            )
        if (
            not math.isfinite(float(self.input_min_texture_std))
            or float(self.input_min_texture_std) < 0.0
        ):
            raise ValueError(
                "input_min_texture_std must be finite and non-negative")
        if self.motion_safety_margin < 0:
            raise ValueError("motion_safety_margin must be non-negative")
        if self.min_search_range < 1 or self.max_search_range < self.min_search_range:
            raise ValueError("search-range bounds are invalid")
        if (
            not math.isfinite(float(self.search_adjacent_agreement_px))
            or self.search_adjacent_agreement_px < 0.0
        ):
            raise ValueError("search-window verification limits are invalid")
        if (
            int(self.search_edge_max_raw_hits_per_candidate) <= 0
            or int(self.search_edge_max_raw_hits_total)
            < int(self.search_edge_max_raw_hits_per_candidate)
        ):
            raise ValueError(
                "raw search-edge evidence limits must be positive and the "
                "global limit must cover one candidate"
            )
        if (
            self.low_response_audit_grid_rows < 2
            or self.low_response_audit_grid_cols < 2
            or self.low_response_audit_workers < 0
            or not math.isfinite(float(self.low_response_audit_agreement_px))
            or self.low_response_audit_agreement_px < 0.0
            or not math.isfinite(float(self.low_response_audit_closure_px))
            or self.low_response_audit_closure_px < 0.0
        ):
            raise ValueError("low-response search audit settings are invalid")
        sizes = tuple(int(value) for value in self.low_response_audit_subset_sizes)
        if (
            len(sizes) < 2 or len(set(sizes)) != len(sizes)
            or any(value < 5 or value % 2 != 1 for value in sizes)
        ):
            raise ValueError(
                "low_response_audit_subset_sizes must contain distinct odd sizes")

    def subset_sizes(self) -> Tuple[int, ...]:
        values: List[int] = []
        for value in range(
            int(self.subset_min), int(self.subset_max) + 1,
            int(self.subset_step),
        ):
            odd = int(value) if int(value) % 2 else int(value) + 1
            if odd <= self.subset_max and odd not in values:
                values.append(odd)
        if not values:
            raise ValueError("subset range contains no odd value")
        return tuple(values)


@dataclass(frozen=True)
class Stage12FrameState:
    """Zero-based frame index, input diagnostics, and comparison membership."""

    frame_index: int
    used_for_edge_check: bool
    reason: str
    texture_std: float
    dynamic_range: float
    # Edge-check and coverage selections can differ when event screening is
    # disabled.  Their union is decoded once; only coverage frames contribute
    # to the valid-point ratio.
    used_for_valid_point_ratio: bool = True


@dataclass(frozen=True)
class Stage12SubsetResult:
    """One subset comparison with its coverage and search-window outcome.

    The valid-point ratio divides accepted points by all expected points in
    coverage frames, including unreadable or rejected frames.
    """

    subset_size: int
    valid_point_ratio: float
    valid_point_count: int
    total_point_count: int
    # Search-window evidence is candidate-specific.  A raw edge landing is
    # retained in the graph but becomes exclusion evidence only after a
    # coherent spatial/temporal group is confirmed, or after that coherent
    # group cannot be checked within the bounded local audit.  Isolated hits
    # remain ordinary missing points.
    search_resolved: bool = True
    search_resolution_reason: str = "within_reliable_edge_limit"


@dataclass(frozen=True)
class Stage12EdgeClusterPassEvidence:
    """Point records and confirmation outcomes for one search-edge cluster."""

    cluster_id: str
    subset_size: int
    round_index: int
    required_point_keys: Tuple[Tuple[int, int, int], ...]
    confirmed_point_keys: Tuple[Tuple[int, int, int], ...]
    rejected_point_keys: Tuple[Tuple[int, int, int], ...]
    unverified_point_keys: Tuple[Tuple[int, int, int], ...]
    deferred_by_count_cap: bool
    reason: str
    required_hits: Tuple[EdgeHit, ...] = ()
    # The local audit checks every hit when the cluster fits its bounded
    # budget.  Larger clusters retain only bounded representative witnesses
    # and their original hit count, so retained evidence never grows without
    # a limit merely because many points landed on the search edge.
    cluster_hit_count: int = 0
    witness_bundles: Tuple[
        Tuple[str, Tuple[Tuple[int, int, int], ...]], ...
    ] = ()
    confirmed_witnesses: Tuple[
        Tuple[str, Tuple[Tuple[int, int, int], ...]], ...
    ] = ()
    unverified_witnesses: Tuple[
        Tuple[str, Tuple[Tuple[int, int, int], ...]], ...
    ] = ()


@dataclass(frozen=True)
class Stage12CandidateEdgePassEvidence:
    """Auditable search-edge decision for one candidate in one sweep."""

    subset_size: int
    action: str
    confirmation_status: str
    raw_max_fraction: float
    confirmed_max_fraction: float
    observed_point_count: int
    confirmed_point_count: int
    worst_frame_index: Optional[int]
    coherent_cluster_count: int
    confirmed_cluster_count: int
    unverified_cluster_count: int
    scheduled_anchor_count: int
    incomplete_round_indices: Tuple[int, ...] = ()
    frame_point_counts: Tuple[Tuple[int, int], ...] = ()
    frame_raw_edge_counts: Tuple[Tuple[int, int], ...] = ()
    frame_confirmed_edge_counts: Tuple[Tuple[int, int], ...] = ()
    clusters: Tuple[Stage12EdgeClusterPassEvidence, ...] = ()
    # Correlation-valid edge points that fed the clusters and verification plan.
    raw_edge_hits: Tuple[EdgeHit, ...] = ()
    # The count is taken before EdgeHit objects or clusters are allocated.
    # Overflow rows omit all point records and cannot qualify for selection.
    raw_edge_hit_count: int = 0
    stored_raw_edge_hit_count: int = 0
    raw_edge_hit_overflowed: bool = False
    raw_edge_hit_overflow_reason: str = "none"


@dataclass(frozen=True)
class Stage12SearchEdgePassEvidence:
    """Local search-edge confirmation records for one subset sweep."""

    sweep_index: int
    search_range: int
    candidates: Tuple[Stage12CandidateEdgePassEvidence, ...]
    scheduled_anchor_count: int
    count_cap_reached: bool
    time_cap_reached: bool
    round_count: int = 0
    deferred_round_indices: Tuple[int, ...] = ()
    incomplete_round_indices: Tuple[int, ...] = ()
    verification_records: Tuple[EdgeVerificationRecord, ...] = ()
    raw_edge_hit_count: int = 0
    stored_raw_edge_hit_count: int = 0
    raw_edge_hit_storage_limit: int = 0
    raw_edge_hit_overflowed: bool = False


@dataclass(frozen=True)
class Stage12Timings:
    """Wall-clock seconds for recorded phases; zero also denotes not run."""

    event_screening_seconds: float = 0.0
    motion_scan_seconds: float = 0.0
    search_audit_seconds: float = 0.0
    sample_loading_seconds: float = 0.0
    subset_sweep_seconds: float = 0.0
    search_verification_seconds: float = 0.0
    search_second_sweep_seconds: float = 0.0
    total_seconds: float = 0.0


@dataclass(frozen=True)
class Stage12Report:
    """Subset comparison and motion diagnostics, including partial results.

    The recommendation reads ``cancelled``, ``search_range``,
    ``comparison_step_size``, ``subset_results`` and ``timings.total_seconds``.
    The other fields record how those values were reached.
    """

    motion: MotionSearchRecommendation
    search_range: int
    comparison_step_size: int
    sampled_frames: Tuple[Stage12FrameState, ...]
    subset_results: Tuple[Stage12SubsetResult, ...]
    cancelled: bool
    # True when the motion evidence may exceed the largest checked search
    # window.  The recommendation does not read this flag; each candidate's
    # own edge check decides whether it can be selected.
    search_range_unresolved: bool = False
    motion_outlier_guard_applied: bool = False
    subset_sweep_pass_count: int = 0
    search_first_pass_range: int = 0
    timings: Stage12Timings = field(default_factory=Stage12Timings)
    event_screening: Optional[EventSamplerReport] = None
    search_edge_passes: Tuple[Stage12SearchEdgePassEvidence, ...] = ()


@dataclass
class _CandidateWork:
    subset_size: int
    valid_count: int
    total_count: int
    edge_frame_count: int
    frame_reliable_boundary_fraction: Tuple[float, ...]
    frame_indices: Tuple[int, ...] = ()
    frame_point_count: Tuple[int, ...] = ()
    frame_reliable_boundary_points: Tuple[
        Tuple["_ReliableBoundaryPoint", ...], ...
    ] = ()
    frame_confirmed_boundary_fraction: Optional[Tuple[float, ...]] = None
    boundary_confirmation_status: str = "not_evaluated"
    boundary_confirmation_action: str = "not_evaluated"
    # Counted from DIC result arrays before point objects are retained.
    # If absent, the confirmation layer computes the count from stored points.
    raw_edge_hit_count: Optional[int] = None
    raw_edge_hit_overflowed: bool = False
    raw_edge_hit_overflow_reason: str = "none"
    frame_raw_edge_counts: Tuple[Tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _ReliableBoundaryPoint:
    """One correlation-valid DIC point touching a search-window edge."""

    frame_index: int
    row: int
    column: int
    x: float
    y: float
    u: float
    v: float
    correlation: float


def _raw_edge_axes(
    point: _ReliableBoundaryPoint,
    search_range: int,
) -> Tuple[int, int]:
    edge_x = int(
        math.copysign(1, float(point.u))
        if abs(float(point.u)) >= float(search_range) - 1.0 else 0)
    edge_y = int(
        math.copysign(1, float(point.v))
        if abs(float(point.v)) >= float(search_range) - 1.0 else 0)
    return int(edge_x), int(edge_y)


def _candidate_raw_edge_count(
    work: _CandidateWork,
    search_range: int,
) -> int:
    """Count raw hits before allocating any :class:`EdgeHit` objects."""

    count = 0
    for points_in_frame in work.frame_reliable_boundary_points:
        for point in points_in_frame:
            if _raw_edge_axes(point, int(search_range)) != (0, 0):
                count += 1
    return int(count)


def _materialize_candidate_raw_edge_hits(
    work: _CandidateWork,
    search_range: int,
) -> Tuple[EdgeHit, ...]:
    """Materialise a previously admitted complete raw-hit inventory."""

    hits = []
    for points_in_frame in work.frame_reliable_boundary_points:
        for point in points_in_frame:
            edge_x, edge_y = _raw_edge_axes(point, int(search_range))
            if edge_x == 0 and edge_y == 0:
                continue
            hits.append(EdgeHit(
                subset_size=int(work.subset_size),
                frame_index=int(point.frame_index),
                grid_row=int(point.row),
                grid_col=int(point.column),
                reference_x_px=float(point.x),
                reference_y_px=float(point.y),
                u_px=float(point.u),
                v_px=float(point.v),
                zncc=float(point.correlation),
                edge_x=int(edge_x),
                edge_y=int(edge_y),
            ))
    return tuple(hits)


@dataclass(frozen=True)
class _LowResponseSearchAudit:
    candidate_count: int = 0
    scheduled_count: int = 0
    checked_count: int = 0
    input_invalid_count: int = 0
    trackable_count: int = 0
    untrackable_count: int = 0
    required_search_range: int = 0
    edge_frame_count: int = 0
    coverage_complete: bool = False
    stress_indices: Tuple[int, ...] = ()
    cancelled: bool = False


@dataclass(frozen=True)
class _AuditTileMatch:
    x: int
    y: int
    subset_size: int
    u: float
    v: float
    zncc: float
    second_zncc: float
    peak_gap: float
    peak_on_edge: bool
    valid: bool
    reason: str = ""


def _audit_backward_closure_error(
    reference: np.ndarray,
    target: np.ndarray,
    forward: _AuditTileMatch,
    cfg: Stage12Config,
) -> float:
    """Return Euclidean forward/backward closure in pixels.

    The backward template is centered on the forward landing rounded to an
    integer pixel; the returned error therefore includes that quantization.
    """

    half = int(forward.subset_size) // 2
    tx = int(round(float(forward.x) + float(forward.u)))
    ty = int(round(float(forward.y) + float(forward.v)))
    height, width = target.shape[:2]
    if (
        tx - half < 0 or ty - half < 0
        or tx + half >= width or ty + half >= height
    ):
        return float("inf")
    closure_radius = 3
    # The target template is centred at the forward landing.  A return to the
    # original reference point is therefore a local residual around that
    # source, and the closure error is that residual displacement itself.
    template = target[ty - half:ty + half + 1, tx - half:tx + half + 1]
    x = int(forward.x)
    y = int(forward.y)
    ref_height, ref_width = reference.shape[:2]
    if (
        x - half - closure_radius < 0 or y - half - closure_radius < 0
        or x + half + closure_radius >= ref_width
        or y + half + closure_radius >= ref_height
    ):
        return float("inf")
    search = reference[
        y - half - closure_radius:y + half + closure_radius + 1,
        x - half - closure_radius:x + half + closure_radius + 1,
    ]
    backward = _audit_match_prepared(
        template, search, x=x, y=y,
        subset_size=forward.subset_size,
        search_radius=closure_radius,
        min_zncc=float(cfg.low_response_audit_min_zncc),
        min_peak_gap=0.0,
        edge_margin=0,
    )
    if not backward.valid:
        return float("inf")
    return float(math.hypot(float(backward.u), float(backward.v)))


class _NoLoader:
    """Stands in for the loader in a worker, which reads shared frames only."""

    def total_frames(self) -> int:
        return 0


class _CancellableFrames:
    """Frames of a worker task; a cancelled task sees no more images."""

    def __init__(self, frames: Mapping[int, np.ndarray], cancel_event) -> None:
        self._frames = frames
        self._cancel_event = cancel_event

    def get(self, index: int, default=None):
        if self._cancel_event.is_set():
            return default
        return self._frames.get(index, default)


_SWEEP_WORKER: Dict[str, object] = {}


def _sweep_worker_init(
    cancel_event,
    stack: Tuple[str, Tuple[int, ...], str, Tuple[int, ...]],
    roi: Optional[Tuple[int, int, int, int]],
    config: Stage12Config,
    base_params: DICParameters,
    states: Tuple[Stage12FrameState, ...],
) -> None:
    """Attach the shared frames and prepare the evaluator of one worker."""

    _SWEEP_WORKER["native_thread_limit"] = limit_native_threads()
    memory, frames = optimizer_parallel.attach_shared_frames(*stack)
    optimizer = Stage12Optimizer(
        _NoLoader(), roi, config,
        base_params=dataclasses.replace(
            base_params, n_workers=1, use_gpu=False),
    )
    optimizer._frame_failure_ends_candidate = True
    _SWEEP_WORKER.update(
        memory=memory,
        reference=frames[0],
        frames=_CancellableFrames(frames, cancel_event),
        states=states,
        optimizer=optimizer,
    )


def _sweep_worker_task(
    subset: int,
    search_range: int,
    step_size: int,
) -> Optional[_CandidateWork]:
    """Evaluate one candidate with the per-candidate edge limit only.

    The limit shared by all candidates depends on their order, so the parent
    applies it to the results in order. None tells the parent to repeat the
    candidate in its own process. A frame that fails here also ends in None,
    because skipping it would lower the candidate's values with no record in
    the parent; a frame that also fails there is logged and skipped as usual.
    """

    try:
        optimizer = _SWEEP_WORKER["optimizer"]
        optimizer._raw_edge_materialized_count = 0
        return optimizer._evaluate_subset(
            subset, search_range, step_size,
            _SWEEP_WORKER["reference"],
            _SWEEP_WORKER["frames"],
            _SWEEP_WORKER["states"],
        )
    except Exception:
        logging.getLogger(__name__).warning(
            "Subset comparison worker failed: subset=%s", subset, exc_info=True)
        return None


class Stage12Optimizer:
    """Estimate a search range and compare subset sizes on supplied images.

    Loader access stays on the calling thread.  Calculations may run on
    threads, on DIC's own subset workers through :class:`DICEngine`, or on
    worker processes for a long candidate sweep; the results do not depend
    on that choice.
    """

    def __init__(
        self,
        loader,
        roi: Optional[Tuple[int, int, int, int]],
        config: Optional[Stage12Config] = None,
        *,
        base_params: Optional[DICParameters] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        phase_cb: Optional[Callable[[str, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Use a frame loader and an optional ``(x, y, width, height)`` ROI in px.

        The loader supplies ``total_frames()`` and ``get_frame(index)``.
        Progress callbacks receive ``(current, 10000)``; phase callbacks
        receive a phase identifier and detail string.  A true cancellation
        callback stops at the next cancellation check.
        """
        self._loader = loader
        self._roi = roi
        self._cfg = config or Stage12Config()
        self._base_params = base_params or DICParameters()
        self._progress_cb = progress_cb
        self._phase_cb = phase_cb
        self._cancel_cb = cancel_cb or (lambda: False)
        self._raw_edge_materialized_count = 0
        self._sweep_pool: Optional[OptimizerProcessPool] = None
        self._sweep_stack: Optional[SharedFrameStack] = None
        self._sweep_processes_unavailable = False
        self._frame_failure_ends_candidate = False

    def run(self) -> Stage12Report:
        """Return comparisons, or a partial report when cancelled."""
        try:
            return self._run_stages()
        finally:
            self._close_sweep_processes(abort=True)

    def _run_stages(self) -> Stage12Report:
        run_started = time.perf_counter()
        total_frames = int(self._loader.total_frames())
        if total_frames < 2:
            raise ValueError("optimizer stages 1 and 2 require at least two frames")
        source = OptimizerFrameSource(self._loader, self._roi)
        self._frame_source = source
        self._base_params = source.engine_params(self._base_params)
        engine_reference = source.engine_frame(0)
        if engine_reference is None:
            raise ValueError("could not load optimizer reference frame")
        reference = source.check_image(engine_reference)
        _validate_roi(reference, self._roi)

        scan_threads = min(
            optimizer_parallel.MAX_ANALYSIS_THREADS,
            optimizer_parallel.configured_worker_limit(self._base_params))
        event_report: Optional[EventSamplerReport] = None
        event_seconds = 0.0
        if self._cfg.event_screening_enabled:
            self._phase(
                "event_screening",
                f"frames={total_frames};comparison<="
                f"{self._cfg.event_comparison_frame_limit};audit<="
                f"{self._cfg.event_audit_frame_limit}",
            )

            def _event_progress(done: int, total: int) -> None:
                self._progress(int(1000 * done / max(1, total)))

            event_started = time.perf_counter()
            event_report = screen_recording_events(
                source,
                self._roi,
                EventSamplerConfig(
                    uniform_count=min(
                        16, int(self._cfg.event_comparison_frame_limit)),
                    comparison_limit=int(
                        self._cfg.event_comparison_frame_limit),
                    audit_limit=int(self._cfg.event_audit_frame_limit),
                    shutter_texture_ratio=float(
                        self._cfg.shutter_texture_ratio),
                    shutter_dynamic_range_ratio=float(
                        self._cfg.shutter_dynamic_range_ratio),
                    min_texture_std=float(
                        self._cfg.input_min_texture_std),
                    phase_trust_response=float(
                        self._cfg.phase_stress_min_response),
                ),
                cancel_cb=self._cancel_cb,
                progress_cb=_event_progress,
                max_workers=scan_threads,
            )
            event_seconds = time.perf_counter() - event_started
            if (
                event_report.cancelled
                or int(event_report.all_frames_seen) != total_frames
            ):
                # Return before running any expensive DIC candidate.  The
                # partial event report remains auditable and produces no
                # subset results.
                empty_motion = scan_loader_motion(
                    source, self._roi, reference_mode=FIXED_REFERENCE,
                    config=MotionScanConfig(
                        max_samples=2,
                        safety_margin=int(self._cfg.motion_safety_margin),
                        min_search_range=int(self._cfg.min_search_range),
                        max_search_range=int(self._cfg.max_search_range),
                    ),
                    cancel_cb=lambda: True,
                )
                return Stage12Report(
                    empty_motion, int(self._cfg.min_search_range), 0, (), (),
                    True,
                    timings=Stage12Timings(
                        event_screening_seconds=float(event_seconds),
                        total_seconds=float(time.perf_counter() - run_started)),
                    event_screening=event_report,
                )

        self._phase("motion", "fixed-reference maximum-motion scan")
        self._progress(1000 if event_report is not None else 0)
        motion_started = time.perf_counter()
        motion = scan_loader_motion(
            source,
            self._roi,
            reference_mode=FIXED_REFERENCE,
            config=MotionScanConfig(
                max_samples=(
                    0 if int(self._cfg.motion_sample_count) == 0 else
                    min(int(self._cfg.motion_sample_count), total_frames - 1)
                ),
                safety_margin=int(self._cfg.motion_safety_margin),
                min_search_range=int(self._cfg.min_search_range),
                max_search_range=int(self._cfg.max_search_range),
            ),
            cancel_cb=self._cancel_cb,
            max_workers=scan_threads,
        )
        motion_seconds = time.perf_counter() - motion_started
        self._progress(1200)
        motion_sampling_scope = (
            "exhaustive"
            if int(motion.qc.sampled_pair_count)
            >= int(motion.qc.candidate_pair_count)
            else "representative_time_spanning"
        )
        search_range, motion_outlier_guard = _initial_search_range(
            motion, self._cfg)
        motion_initial_search_range = int(search_range)
        weak_phase_count = sum(
            str(sample.rejection_reason) == "low_response"
            or (
                math.isfinite(float(sample.response))
                and float(sample.response) < float(self._cfg.phase_stress_min_response)
            )
            for sample in motion.samples
        )
        self._phase(
            "low_response_search_audit",
            f"pairs={weak_phase_count};"
            f"search={self._cfg.max_search_range}",
        )

        def _audit_progress(done: int, total: int) -> None:
            self._progress(1200 + int(800 * done / max(1, total)))

        audit_started = time.perf_counter()
        low_response_audit = _audit_low_response_search(
            source,
            reference,
            self._roi,
            motion,
            self._cfg,
            cancel_cb=self._cancel_cb,
            progress_cb=_audit_progress,
            additional_candidates=(
                tuple(event_report.audit_frame_ids)
                if event_report is not None else ()),
        )
        audit_seconds = time.perf_counter() - audit_started
        if low_response_audit.cancelled:
            return self._cancelled_report(
                motion, search_range, (), event_report=event_report,
                event_seconds=event_seconds, motion_seconds=motion_seconds,
                audit_seconds=audit_seconds)
        search_range = max(
            int(search_range),
            min(
                int(self._cfg.max_search_range),
                int(low_response_audit.required_search_range),
            ),
        )
        self._progress(2000)

        sample_loading_started = time.perf_counter()
        if event_report is not None:
            # One deterministic inventory is shared by every subset size.
            # Invalid/shutter frames deliberately remain in coverage_indices,
            # so they lower the valid-point ratio, while frame classification
            # keeps them out of the search-edge checks.
            common_indices = {
                int(index) for index in event_report.comparison_frame_ids
                if 0 < int(index) < total_frames
            }
            edge_indices = set(common_indices)
            coverage_indices = set(common_indices)
        else:
            edge_indices = set(_stage2_edge_check_indices(
                total_frames,
                int(self._cfg.sample_frame_count),
                motion,
                int(self._cfg.motion_extreme_frame_count),
            ))
            edge_indices.update(low_response_audit.stress_indices)
            coverage_indices = set(_uniform_target_indices(
                total_frames, int(self._cfg.sample_frame_count)))
        sample_indices = tuple(sorted(edge_indices | coverage_indices))
        engine_frames: Dict[int, np.ndarray] = {0: np.asarray(engine_reference)}
        frames = source.check_frames(engine_frames)
        states: List[Stage12FrameState] = []
        for index in sample_indices:
            if self._cancel_cb():
                return self._cancelled_report(
                    motion, search_range, states, event_report=event_report,
                    event_seconds=event_seconds,
                    motion_seconds=motion_seconds, audit_seconds=audit_seconds)
            engine_image = source.engine_frame(index)
            image = source.check_image(engine_image)
            if image is None:
                states.append(Stage12FrameState(
                    int(index), False, "frame_load_failed",
                    float("nan"), float("nan"),
                    int(index) in coverage_indices))
                continue
            state = _classify_frame_state(
                reference, image, int(index), self._roi, self._cfg)
            if state.reason == "usable":
                # Input-QC failures remain in the valid-point denominator but
                # are never submitted to DIC, so they cannot accidentally add
                # valid points.  Usable coverage-only images remain analysed.
                engine_frames[int(index)] = np.asarray(engine_image)
            phase_sample = next((
                sample for sample in motion.samples
                if int(sample.target_index) == int(index)
            ), None)
            states.append(dataclasses.replace(
                state,
                used_for_edge_check=(
                    state.used_for_edge_check
                    and int(index) in edge_indices
                    and not (
                        phase_sample is not None
                        and not phase_sample.accepted
                        and str(phase_sample.rejection_reason) == "low_texture"
                    )),
                used_for_valid_point_ratio=int(index) in coverage_indices,
            ))
        sample_loading_seconds = time.perf_counter() - sample_loading_started

        step_size = _comparison_step(reference, self._roi, self._cfg)
        _check_roi_fits_subsets(reference, self._roi, self._cfg)
        subsets = self._cfg.subset_sizes()
        verification_seconds = 0.0
        search_first_pass_range = int(search_range)
        sweep_pass_count = 1
        search_edge_passes: List[Stage12SearchEdgePassEvidence] = []
        second_sweep_seconds = 0.0
        # Evaluate all configured subset sizes.  At most one wider sweep
        # follows an unresolved edge check, reusing these frames and grids.
        subset_sweep_started = time.perf_counter()
        works = self._subset_sweep(
            subsets, search_range, step_size, engine_reference,
            engine_frames, states,
            pass_number=1, progress_start=2000, progress_span=6000)
        if works is None:
            return self._cancelled_report(
                motion, search_range, states, step_size=step_size,
                event_report=event_report, event_seconds=event_seconds,
                motion_seconds=motion_seconds, audit_seconds=audit_seconds)
        first_sweep_seconds = time.perf_counter() - subset_sweep_started
        subset_sweep_seconds = float(first_sweep_seconds)
        confirmation_started = time.perf_counter()
        self._phase(
            "search_edge_confirmation",
            f"search={search_range};candidates={len(works)}",
        )
        first_edge_pass = self._confirm_candidate_search_edges(
            works, int(search_range), reference, frames, sweep_index=1)
        search_edge_passes.append(first_edge_pass)
        verification_seconds += time.perf_counter() - confirmation_started
        # Use local confirmation actions to request a wider sweep.
        # Raw edge fractions are diagnostics, not the expansion criterion.
        boundary_fired = any(
            item.action == CandidateEdgeState.EXPAND_SEARCH.value
            for item in first_edge_pass.candidates)
        expanded_range = _expanded_boundary_verification_range(
            int(search_range), int(self._cfg.max_search_range))
        if boundary_fired and int(expanded_range) > int(search_range):
            # Re-evaluate every candidate at the same wider range and
            # replace the first-pass counts and confirmation results.
            search_range = int(expanded_range)
            sweep_pass_count = 2
            second_sweep_started = time.perf_counter()
            second_works = self._subset_sweep(
                subsets, search_range, step_size, engine_reference,
                engine_frames, states,
                pass_number=2, progress_start=8000, progress_span=1800)
            if second_works is None:
                return self._cancelled_report(
                    motion, search_range, states, step_size=step_size,
                    event_report=event_report,
                    event_seconds=event_seconds,
                    motion_seconds=motion_seconds,
                    audit_seconds=audit_seconds,
                )
            second_sweep_seconds = (
                time.perf_counter() - second_sweep_started)
            subset_sweep_seconds = float(
                first_sweep_seconds + second_sweep_seconds)
            works = second_works
            confirmation_started = time.perf_counter()
            self._phase(
                "search_edge_confirmation",
                f"search={search_range};candidates={len(works)};pass=2",
            )
            second_edge_pass = self._confirm_candidate_search_edges(
                works, int(search_range), reference, frames, sweep_index=2)
            search_edge_passes.append(second_edge_pass)
            verification_seconds += time.perf_counter() - confirmation_started

        subset_results = _finalize_candidates(works)
        if self._cancel_cb():
            return self._cancelled_report(
                motion, search_range, states,
                step_size=step_size,
                event_report=event_report,
                event_seconds=event_seconds,
                motion_seconds=motion_seconds,
                audit_seconds=audit_seconds,
            )
        # An unchanged, upper-bound-clipped motion recommendation remains
        # unresolved because no wider configured search is available.
        search_range_unresolved = bool(
            (motion.clipped_by_upper_bound and not motion_outlier_guard)
            or _phase_stress_required_range(motion, self._cfg, event_report)
            > int(self._cfg.max_search_range)
            or not low_response_audit.coverage_complete
            or low_response_audit.edge_frame_count > 0
            or low_response_audit.required_search_range
            > int(self._cfg.max_search_range))
        self._progress(10000)
        return Stage12Report(
            motion, search_range, step_size, tuple(states),
            tuple(subset_results), False,
            search_range_unresolved=bool(search_range_unresolved),
            motion_outlier_guard_applied=bool(motion_outlier_guard),
            subset_sweep_pass_count=int(sweep_pass_count),
            search_first_pass_range=int(search_first_pass_range),
            timings=Stage12Timings(
                event_screening_seconds=float(event_seconds),
                motion_scan_seconds=float(motion_seconds),
                search_audit_seconds=float(audit_seconds),
                sample_loading_seconds=float(sample_loading_seconds),
                subset_sweep_seconds=float(subset_sweep_seconds),
                search_verification_seconds=float(verification_seconds),
                search_second_sweep_seconds=float(second_sweep_seconds),
                total_seconds=float(time.perf_counter() - run_started),
            ),
            event_screening=event_report,
            search_edge_passes=tuple(search_edge_passes),
        )

    def _subset_sweep(
        self,
        subsets: Sequence[int],
        search_range: int,
        step_size: int,
        reference: np.ndarray,
        frames: Dict[int, np.ndarray],
        states: Sequence[Stage12FrameState],
        *,
        pass_number: int,
        progress_start: int,
        progress_span: int,
    ) -> Optional[List[_CandidateWork]]:
        """Evaluate every candidate in order; None reports a cancellation.

        Worker processes may calculate ahead, but results, phases and
        progress are handled in candidate order on either route.
        """

        works: List[_CandidateWork] = []
        self._raw_edge_materialized_count = 0
        futures = self._submit_sweep(
            subsets, search_range, step_size, reference, frames, states)
        for ordinal, subset in enumerate(subsets):
            if self._cancel_cb():
                return None
            self._phase(
                "subset_sweep",
                f"subset={subset};candidate={ordinal + 1};total={len(subsets)};"
                f"search={search_range};pass={pass_number}",
            )
            work = None
            if futures is not None and self._sweep_pool is not None:
                try:
                    work = self._take_sweep_result(futures[ordinal])
                except OptimizerPoolCancelled:
                    return None
            if work is None:
                work = self._evaluate_subset(
                    subset, search_range, step_size, reference, frames, states)
            works.append(work)
            self._progress(progress_start + int(
                progress_span * (ordinal + 1) / max(1, len(subsets))))
        return works

    def _submit_sweep(
        self,
        subsets: Sequence[int],
        search_range: int,
        step_size: int,
        reference: np.ndarray,
        frames: Dict[int, np.ndarray],
        states: Sequence[Stage12FrameState],
    ) -> Optional[list]:
        """Queue all candidates on the workers, or return None for this process."""

        if not self._ensure_sweep_processes(
                subsets, search_range, step_size, reference, frames, states):
            return None
        try:
            return [
                self._sweep_pool.submit(
                    _sweep_worker_task, int(subset), int(search_range),
                    int(step_size))
                for subset in subsets
            ]
        except OptimizerPoolFailure:
            self._retire_sweep_processes()
            return None

    def _ensure_sweep_processes(
        self,
        subsets: Sequence[int],
        search_range: int,
        step_size: int,
        reference: np.ndarray,
        frames: Dict[int, np.ndarray],
        states: Sequence[Stage12FrameState],
    ) -> bool:
        """Start the workers once, if this sweep is long enough to repay them."""

        if self._sweep_pool is not None:
            return True
        if self._sweep_processes_unavailable:
            return False
        image = np.asarray(reference)
        analysed = sum(1 for state in states if int(state.frame_index) in frames)
        # _common_grid_roi gives every candidate the same grid.
        points = _expected_point_count(
            image,
            _common_grid_roi(
                image, self._roi, int(subsets[0]), int(self._cfg.subset_max)),
            int(subsets[0]), int(step_size))
        gaining = sum(
            int(subset) <= optimizer_parallel.SUBSET_SWEEP_GAIN_MAX_SUBSET
            for subset in subsets)
        matches = analysed * points * gaining
        if not optimizer_parallel.shared_frames_fit(frames):
            return False
        plan = optimizer_parallel.plan_optimizer_processes(
            optimizer_parallel.configured_worker_limit(self._base_params),
            worker_bytes=optimizer_parallel.optimizer_worker_bytes(image, points),
            shared_bytes=optimizer_parallel.shared_frames_bytes(frames),
            task_count=len(subsets),
        )
        if matches < plan.min_matches(
                optimizer_parallel.SUBSET_SWEEP_PROCESS_MIN_MATCHES):
            return False
        logging.getLogger(__name__).info(
            "Subset comparison: %d workers (reason=%s, %d matches, "
            "available %d bytes)",
            plan.workers, plan.reason, matches, plan.available_bytes)
        if plan.workers < 2:
            return False
        # The edge confirmation after the sweep runs here. Keep the OpenCV
        # setting that DICEngine's subset threads leave on the thread route.
        cv2.setNumThreads(1)
        try:
            self._sweep_stack = SharedFrameStack(frames)
            self._sweep_pool = OptimizerProcessPool(
                plan.workers,
                _sweep_worker_init,
                (
                    (
                        self._sweep_stack.name, self._sweep_stack.shape,
                        self._sweep_stack.dtype, self._sweep_stack.indices,
                    ),
                    self._roi,
                    self._cfg,
                    self._base_params,
                    tuple(states),
                ),
            )
        except (OptimizerPoolFailure, OSError, ValueError, MemoryError):
            logging.getLogger(__name__).warning(
                "Subset comparison processes could not start; using threads",
                exc_info=True)
            self._retire_sweep_processes()
            return False
        return True

    def _take_sweep_result(self, future) -> Optional[_CandidateWork]:
        """Return a worker's candidate, or None to evaluate it in this process."""

        try:
            work = self._sweep_pool.result(future, self._cancel_cb)
        except OptimizerPoolFailure:
            logging.getLogger(__name__).warning(
                "Subset comparison processes failed; continuing on threads",
                exc_info=True)
            self._retire_sweep_processes()
            return None
        return None if work is None else self._apply_total_edge_limit(work)

    def _apply_total_edge_limit(self, work: _CandidateWork) -> _CandidateWork:
        """Reproduce the shared edge-point limit on a worker's candidate.

        A sequential sweep lowers each candidate's limit by the points kept
        for smaller candidates.  Workers apply only the per-candidate limit,
        so a candidate within that limit may exceed what remains of the total.
        """

        if work.raw_edge_hit_overflowed:
            return work
        count = int(work.raw_edge_hit_count or 0)
        remaining = max(
            0,
            int(self._cfg.search_edge_max_raw_hits_total)
            - int(self._raw_edge_materialized_count),
        )
        if count <= remaining:
            self._raw_edge_materialized_count += count
            return work
        return dataclasses.replace(
            work,
            frame_reliable_boundary_points=tuple(
                () for _value in work.frame_reliable_boundary_points),
            raw_edge_hit_overflowed=True,
            raw_edge_hit_overflow_reason="global_limit",
        )

    def _retire_sweep_processes(self) -> None:
        self._sweep_processes_unavailable = True
        self._close_sweep_processes(abort=True)

    def _close_sweep_processes(self, *, abort: bool) -> None:
        pool, self._sweep_pool = self._sweep_pool, None
        stack, self._sweep_stack = self._sweep_stack, None
        if pool is not None:
            pool.close(abort=abort)
        if stack is not None:
            stack.close()

    def _evaluate_subset(
        self,
        subset: int,
        search_range: int,
        step_size: int,
        reference: np.ndarray,
        frames: Dict[int, np.ndarray],
        states: Sequence[Stage12FrameState],
    ) -> _CandidateWork:
        candidate_roi = _common_grid_roi(
            reference, self._roi, int(subset), int(self._cfg.subset_max))
        params = stage12_baseline_params(
            self._base_params,
            subset_size=int(subset),
            step_size=int(step_size),
            search_range=int(search_range),
        )
        valid_count = 0
        total_count = 0
        frame_reliable_boundary_fraction: List[float] = []
        frame_indices: List[int] = []
        frame_point_count: List[int] = []
        frame_reliable_boundary_points: List[
            Tuple[_ReliableBoundaryPoint, ...]
        ] = []
        frame_raw_edge_counts: List[Tuple[int, int]] = []
        raw_edge_hit_count = 0
        raw_edge_hit_overflowed = False
        raw_edge_hit_overflow_reason = "none"
        raw_edge_materialization_limit = min(
            int(self._cfg.search_edge_max_raw_hits_per_candidate),
            max(
                0,
                int(self._cfg.search_edge_max_raw_hits_total)
                - int(self._raw_edge_materialized_count),
            ),
        )
        engine = DICEngine(params)
        try:
            engine.set_reference_image(reference, roi=candidate_roi)
            expected_points = _expected_point_count(
                reference, candidate_roi, subset, step_size)
            for state in states:
                image = frames.get(int(state.frame_index))
                edge_position: Optional[int] = None
                if state.used_for_edge_check:
                    edge_position = len(frame_indices)
                    frame_indices.append(int(state.frame_index))
                    frame_reliable_boundary_fraction.append(0.0)
                    frame_point_count.append(int(expected_points))
                    frame_reliable_boundary_points.append(())
                    frame_raw_edge_counts.append((
                        int(state.frame_index), 0))
                if state.used_for_valid_point_ratio:
                    total_count += expected_points
                if image is None:
                    continue
                try:
                    result = engine.process_frame(image)
                except Exception:
                    if self._frame_failure_ends_candidate:
                        raise
                    logging.getLogger(__name__).warning(
                        "Subset comparison failed: subset=%s frame=%s",
                        subset, state.frame_index, exc_info=True)
                    continue
                finite_match = (
                    np.isfinite(result.u) & np.isfinite(result.v)
                    & np.isfinite(result.correlation)
                )
                boundary = finite_match & (
                    (np.abs(result.u) >= float(search_range) - 1.0)
                    | (np.abs(result.v) >= float(search_range) - 1.0)
                )
                if edge_position is not None:
                    reliable_boundary = boundary & (
                        result.correlation >= float(self._cfg.min_valid_zncc))
                    reliable_indices = np.argwhere(reliable_boundary)
                    reliable_count = int(len(reliable_indices))
                    frame_reliable_boundary_fraction[edge_position] = float(
                        reliable_count / max(1, int(finite_match.size)))
                    frame_point_count[edge_position] = int(finite_match.size)
                    frame_raw_edge_counts[edge_position] = (
                        int(state.frame_index), int(reliable_count))
                    retained_points: List[_ReliableBoundaryPoint] = []
                    for row, column in reliable_indices:
                        row = int(row)
                        column = int(column)
                        u_px = float(result.u[row, column])
                        v_px = float(result.v[row, column])
                        raw_edge_hit_count += 1
                        if not raw_edge_hit_overflowed:
                            if (
                                int(raw_edge_hit_count)
                                <= int(raw_edge_materialization_limit)
                            ):
                                retained_points.append(
                                    _ReliableBoundaryPoint(
                                        frame_index=int(state.frame_index),
                                        row=row,
                                        column=column,
                                        x=float(result.ref_x[row, column]),
                                        y=float(result.ref_y[row, column]),
                                        u=u_px,
                                        v=v_px,
                                        correlation=float(
                                            result.correlation[row, column]),
                                    )
                                )
                            else:
                                raw_edge_hit_overflowed = True
                                raw_edge_hit_overflow_reason = (
                                    "per_candidate_limit"
                                    if int(raw_edge_hit_count) > int(
                                        self._cfg
                                        .search_edge_max_raw_hits_per_candidate)
                                    else "global_limit"
                                )
                                retained_points.clear()
                                frame_reliable_boundary_points[:] = [
                                    () for _value
                                    in frame_reliable_boundary_points
                                ]
                    if not raw_edge_hit_overflowed:
                        frame_reliable_boundary_points[edge_position] = tuple(
                            retained_points)
                valid = finite_match & (
                    result.correlation >= float(self._cfg.min_valid_zncc))
                valid &= ~boundary
                if state.used_for_valid_point_ratio:
                    valid_count += int(np.count_nonzero(valid))
        finally:
            engine.close()

        if (
            bool(raw_edge_hit_overflowed)
            and int(raw_edge_hit_count)
            > int(self._cfg.search_edge_max_raw_hits_per_candidate)
        ):
            raw_edge_hit_overflow_reason = "per_candidate_limit"
        if not raw_edge_hit_overflowed:
            self._raw_edge_materialized_count += int(raw_edge_hit_count)
        return _CandidateWork(
            int(subset), valid_count, total_count,
            sum(state.used_for_edge_check for state in states),
            tuple(float(value) for value in frame_reliable_boundary_fraction),
            tuple(int(value) for value in frame_indices),
            tuple(int(value) for value in frame_point_count),
            tuple(frame_reliable_boundary_points),
            raw_edge_hit_count=int(raw_edge_hit_count),
            raw_edge_hit_overflowed=bool(raw_edge_hit_overflowed),
            raw_edge_hit_overflow_reason=str(raw_edge_hit_overflow_reason),
            frame_raw_edge_counts=tuple(frame_raw_edge_counts),
        )

    def _confirm_candidate_search_edges(
        self,
        works: Sequence[_CandidateWork],
        search_range: int,
        reference: np.ndarray,
        frames: Mapping[int, np.ndarray],
        *,
        sweep_index: int,
    ) -> Stage12SearchEdgePassEvidence:
        """Classify candidates with local search-edge checks.

        EdgeEvidenceConfig limits each verification pass to 30 seconds. An
        interrupted round and later rounds remain unverified; those groups
        request search expansion or exclusion rather than being accepted.
        """

        candidate_subsets = tuple(sorted(
            int(work.subset_size) for work in works))
        by_subset = {int(work.subset_size): work for work in works}
        edge_cfg = EdgeEvidenceConfig(
            min_zncc=float(self._cfg.low_response_audit_min_zncc),
            min_peak_gap=float(self._cfg.low_response_audit_min_peak_gap),
            max_backward_closure_px=float(
                self._cfg.low_response_audit_closure_px),
            max_adjacent_difference_px=float(
                self._cfg.search_adjacent_agreement_px),
            subset_step=int(self._cfg.subset_step),
            # subset_sizes() rounds even values up to odd ones, so an odd
            # step gives spacings that differ from subset_step.  Neighbours
            # are therefore taken from the evaluated candidate list.
            candidate_subset_sizes=tuple(sorted(by_subset)),
        )
        expanded_range = _expanded_boundary_verification_range(
            int(search_range), int(self._cfg.max_search_range))
        expansion_available = bool(expanded_range > int(search_range))

        complete_subsets: set[int] = set()
        for work in works:
            complete = bool(
                len(work.frame_indices) == int(work.edge_frame_count)
                and len(work.frame_reliable_boundary_points)
                == int(work.edge_frame_count)
                and len(work.frame_point_count) == int(work.edge_frame_count)
            )
            if not complete:
                work.frame_confirmed_boundary_fraction = None
                work.boundary_confirmation_status = "not_evaluated"
                work.boundary_confirmation_action = (
                    CandidateEdgeState.EXCLUDE_CANDIDATE.value)
                continue
            complete_subsets.add(int(work.subset_size))

        # Check counts before allocating edge groups or verification plans.
        # When the combined storage limit is exceeded, every candidate with
        # edge hits is marked unresolved, regardless of processing order.
        raw_count_by_subset: Dict[int, int] = {}
        raw_frame_counts_by_subset: Dict[
            int, Tuple[Tuple[int, int], ...]
        ] = {}
        for work in sorted(works, key=lambda item: int(item.subset_size)):
            subset = int(work.subset_size)
            if work.raw_edge_hit_count is None:
                raw_count = _candidate_raw_edge_count(work, int(search_range))
                frame_counts = tuple(
                    (int(frame), int(len(points)))
                    for frame, points in zip(
                        work.frame_indices,
                        work.frame_reliable_boundary_points,
                    )
                )
            else:
                raw_count = int(work.raw_edge_hit_count)
                frame_counts = tuple(
                    (int(frame), int(count))
                    for frame, count in work.frame_raw_edge_counts
                )
                if (
                    int(raw_count) < 0
                    or sum(count for _frame, count in frame_counts)
                    != int(raw_count)
                ):
                    raise RuntimeError(
                        "precomputed raw search-edge inventory is invalid")
            raw_count_by_subset[subset] = int(raw_count)
            raw_frame_counts_by_subset[subset] = frame_counts
        per_candidate_limit = int(
            self._cfg.search_edge_max_raw_hits_per_candidate)
        global_limit = int(self._cfg.search_edge_max_raw_hits_total)
        individually_admissible_total = sum(
            int(count) for count in raw_count_by_subset.values()
            if int(count) <= per_candidate_limit
        )
        global_overflow = bool(
            int(individually_admissible_total) > int(global_limit))
        overflow_reason_by_subset: Dict[int, str] = {}
        for subset, count in raw_count_by_subset.items():
            if int(count) > per_candidate_limit:
                reason = "per_candidate_limit"
            elif bool(global_overflow) and int(count) > 0:
                reason = "global_limit"
            else:
                reason = "none"
            work = by_subset[int(subset)]
            if (
                bool(work.raw_edge_hit_overflowed)
                and str(work.raw_edge_hit_overflow_reason)
                == "per_candidate_limit"
            ):
                reason = "per_candidate_limit"
            elif bool(work.raw_edge_hit_overflowed) and int(count) > 0:
                reason = "global_limit"
            overflow_reason_by_subset[int(subset)] = str(reason)
        overflow_subsets = {
            int(subset) for subset, reason in overflow_reason_by_subset.items()
            if str(reason) != "none"
        }

        raw_hits_by_subset: Dict[int, Tuple[EdgeHit, ...]] = {}
        hits: List[EdgeHit] = []
        for work in sorted(works, key=lambda item: int(item.subset_size)):
            subset = int(work.subset_size)
            if subset in overflow_subsets:
                raw_hits = ()
                # Release any retained points after detecting overflow.
                work.frame_reliable_boundary_points = tuple(
                    () for _value in work.frame_reliable_boundary_points)
                work.frame_confirmed_boundary_fraction = None
                work.boundary_confirmation_status = (
                    "evidence_storage_limit_exceeded")
                work.boundary_confirmation_action = (
                    CandidateEdgeState.EXPAND_SEARCH.value
                    if int(sweep_index) == 1 and bool(expansion_available)
                    else CandidateEdgeState.EXCLUDE_CANDIDATE.value
                )
            else:
                raw_hits = _materialize_candidate_raw_edge_hits(
                    work, int(search_range))
                if len(raw_hits) != int(raw_count_by_subset[subset]):
                    raise RuntimeError(
                        "raw search-edge inventory changed during bounded "
                        "materialisation"
                    )
            raw_hits_by_subset[subset] = tuple(raw_hits)
            hits.extend(raw_hits)

        # A candidate with an incomplete edge-frame inventory is already
        # excluded.  Leave its raw hits out of the bounded local plan so the
        # global schedule has no verification records that the candidate's
        # ``not_evaluated`` row omits.
        auditable_hits = tuple(
            hit for hit in hits
            if int(hit.subset_size) in complete_subsets
            and int(hit.subset_size) not in overflow_subsets)
        clusters = cluster_edge_hits(auditable_hits, edge_cfg)
        plan = plan_edge_verification(clusters, edge_cfg)
        hit_by_key = {hit.key: hit for hit in auditable_hits}
        match_cache: Dict[Tuple[int, int, int, int], _AuditTileMatch] = {}

        def _match(anchor: EdgeHit, subset: int) -> _AuditTileMatch:
            key = (
                int(anchor.frame_index), int(subset),
                int(round(anchor.reference_x_px)),
                int(round(anchor.reference_y_px)),
            )
            cached = match_cache.get(key)
            if cached is not None:
                return cached
            image = frames.get(int(anchor.frame_index))
            if image is None or not expansion_available:
                result = _AuditTileMatch(
                    key[2], key[3], int(subset),
                    float("nan"), float("nan"), float("nan"),
                    float("nan"), float("nan"), False, False,
                    "confirmation_unavailable",
                )
            else:
                result = _audit_forward_match_at_radius(
                    reference, image, (key[2], key[3]), int(subset),
                    int(expanded_range), self._cfg)
            match_cache[key] = result
            return result

        def _optional(value: float) -> Optional[float]:
            return float(value) if math.isfinite(float(value)) else None

        records: List[EdgeVerificationRecord] = []
        verification_started = time.perf_counter()
        time_cap_reached = False
        interrupted_round: Optional[int] = None
        plan_by_anchor_key = _first_scheduled_round_by_anchor(plan)
        # Without a wider admissible radius no local match can be made.  Leave
        # the records empty: unrecorded anchors are unverified, so the
        # candidate is excluded (``..._without_expansion``) instead of building
        # a record whose expanded range equals the current range.
        if plan.scheduled_anchors and expansion_available:
            for anchor in plan.scheduled_anchors:
                if (
                    time.perf_counter() - verification_started
                    >= float(edge_cfg.max_verification_seconds)
                ):
                    time_cap_reached = True
                    interrupted_round = plan_by_anchor_key.get(anchor.key)
                    break
                image = frames.get(int(anchor.frame_index))
                input_valid = image is not None
                forward = _match(anchor, int(anchor.subset_size))
                completed = bool(
                    str(forward.reason) not in {
                        "confirmation_unavailable", "incomplete_search_window",
                        "opencv_error", "nonfinite_response", "low_texture",
                    }
                    and not bool(forward.peak_on_edge)
                )
                closure = (
                    _audit_backward_closure_error(
                        reference, image, forward, self._cfg)
                    if completed else float("nan")
                )
                adjacent_records: List[AdjacentSubsetVerification] = []
                for neighbour_subset in immediate_neighbour_subset_sizes(
                    int(anchor.subset_size), edge_cfg,
                ):
                    if neighbour_subset not in by_subset:
                        continue
                    neighbour = _match(anchor, neighbour_subset)
                    neighbour_completed = bool(
                        str(neighbour.reason) not in {
                            "confirmation_unavailable",
                            "incomplete_search_window", "opencv_error",
                            "nonfinite_response", "low_texture",
                        }
                        and not bool(neighbour.peak_on_edge)
                    )
                    neighbour_closure = (
                        _audit_backward_closure_error(
                            reference, image, neighbour, self._cfg)
                        if neighbour_completed else float("nan")
                    )
                    adjacent_records.append(AdjacentSubsetVerification(
                        subset_size=int(neighbour_subset),
                        completed=bool(neighbour_completed),
                        best_zncc=_optional(neighbour.zncc),
                        second_zncc=_optional(neighbour.second_zncc),
                        peak_gap=_optional(neighbour.peak_gap),
                        u_px=_optional(neighbour.u),
                        v_px=_optional(neighbour.v),
                        peak_on_expanded_edge=bool(neighbour.peak_on_edge),
                        backward_closure_px=_optional(neighbour_closure),
                        failure_reason=str(neighbour.reason),
                    ))
                records.append(EdgeVerificationRecord(
                    key=anchor.key,
                    current_search_range_px=int(search_range),
                    expanded_search_range_px=int(expanded_range),
                    completed=bool(completed),
                    input_valid=bool(input_valid),
                    best_zncc=_optional(forward.zncc),
                    second_zncc=_optional(forward.second_zncc),
                    peak_gap=_optional(forward.peak_gap),
                    u_px=_optional(forward.u),
                    v_px=_optional(forward.v),
                    peak_on_expanded_edge=bool(forward.peak_on_edge),
                    backward_closure_px=_optional(closure),
                    adjacent=tuple(sorted(
                        adjacent_records,
                        key=lambda item: int(item.subset_size))),
                    failure_reason=str(forward.reason),
                ))
                # A synchronous match and its neighbour/closure checks can
                # exceed the time limit.  Mark the interrupted round incomplete
                # so it does not qualify a candidate for selection.
                if (
                    time.perf_counter() - verification_started
                    >= float(edge_cfg.max_verification_seconds)
                ):
                    time_cap_reached = True
                    interrupted_round = plan_by_anchor_key.get(anchor.key)
                    break

        candidate_point_counts = {
            int(work.subset_size): int(sum(work.frame_point_count))
            for work in works
        }
        assessment = assess_edge_candidates(
            auditable_hits,
            records,
            candidate_point_counts=candidate_point_counts,
            candidate_subsets=candidate_subsets,
            sweep_index=int(sweep_index),
            expansion_available=bool(expansion_available),
            verification_time_cap_reached=bool(time_cap_reached),
            incomplete_round_indices=(
                () if interrupted_round is None
                else (int(interrupted_round),)
            ),
            config=edge_cfg,
            plan=plan,
            clusters=clusters,
        )
        evidence_by_subset = {
            int(item.subset_size): item
            for item in assessment.candidate_evidence
        }
        decision_by_subset = {
            int(item.subset_size): item for item in assessment.decisions
        }
        plan_by_cluster = {
            str(item.cluster_id): item for item in plan.clusters
        }
        pass_rows: List[Stage12CandidateEdgePassEvidence] = []
        for work in sorted(works, key=lambda item: int(item.subset_size)):
            subset = int(work.subset_size)
            raw_count = raw_count_by_subset[subset]
            stored_hits = raw_hits_by_subset.get(subset, ())
            overflow_reason = str(overflow_reason_by_subset[subset])
            overflowed = bool(overflow_reason != "none")
            raw_fractions = tuple(float(value) for value in (
                work.frame_reliable_boundary_fraction))
            raw_max = max(raw_fractions, default=0.0)
            if overflowed:
                raw_position = min((
                    index for index, value in enumerate(raw_fractions)
                    if math.isclose(
                        float(value), float(raw_max),
                        rel_tol=0.0, abs_tol=1.0e-15,
                    )
                ), default=None)
                raw_frame = (
                    int(work.frame_indices[raw_position])
                    if raw_position is not None
                    and len(work.frame_indices) == len(raw_fractions)
                    else None
                )
                pass_rows.append(Stage12CandidateEdgePassEvidence(
                    subset_size=subset,
                    action=str(work.boundary_confirmation_action),
                    confirmation_status="evidence_storage_limit_exceeded",
                    raw_max_fraction=float(raw_max),
                    confirmed_max_fraction=0.0,
                    observed_point_count=int(raw_count),
                    confirmed_point_count=0,
                    worst_frame_index=raw_frame,
                    coherent_cluster_count=0,
                    confirmed_cluster_count=0,
                    unverified_cluster_count=0,
                    scheduled_anchor_count=0,
                    incomplete_round_indices=(),
                    frame_point_counts=tuple(
                        (int(frame), int(count))
                        for frame, count in zip(
                            work.frame_indices, work.frame_point_count)),
                    frame_raw_edge_counts=raw_frame_counts_by_subset[subset],
                    frame_confirmed_edge_counts=(),
                    clusters=(),
                    raw_edge_hits=(),
                    raw_edge_hit_count=int(raw_count),
                    stored_raw_edge_hit_count=0,
                    raw_edge_hit_overflowed=True,
                    raw_edge_hit_overflow_reason=str(overflow_reason),
                ))
                continue
            if subset not in complete_subsets:
                raw_position = min((
                    index for index, value in enumerate(raw_fractions)
                    if math.isclose(
                        float(value), float(raw_max),
                        rel_tol=0.0, abs_tol=1.0e-15,
                    )
                ), default=None)
                raw_frame = (
                    int(work.frame_indices[raw_position])
                    if raw_position is not None
                    and len(work.frame_indices) == len(raw_fractions)
                    else None
                )
                pass_rows.append(Stage12CandidateEdgePassEvidence(
                    subset_size=subset,
                    action=CandidateEdgeState.EXCLUDE_CANDIDATE.value,
                    confirmation_status="not_evaluated",
                    raw_max_fraction=float(raw_max),
                    confirmed_max_fraction=0.0,
                    observed_point_count=len(raw_hits_by_subset.get(subset, ())),
                    confirmed_point_count=0,
                    worst_frame_index=raw_frame,
                    coherent_cluster_count=0,
                    confirmed_cluster_count=0,
                    unverified_cluster_count=0,
                    scheduled_anchor_count=0,
                    incomplete_round_indices=(),
                    frame_point_counts=tuple(
                        (int(frame), int(count))
                        for frame, count in zip(
                            work.frame_indices, work.frame_point_count)),
                    frame_raw_edge_counts=raw_frame_counts_by_subset[subset],
                    raw_edge_hits=raw_hits_by_subset.get(subset, ()),
                    raw_edge_hit_count=int(raw_count),
                    stored_raw_edge_hit_count=len(stored_hits),
                    raw_edge_hit_overflowed=False,
                    raw_edge_hit_overflow_reason="none",
                ))
                continue
            evidence = evidence_by_subset[subset]
            decision = decision_by_subset[subset]
            confirmed_keys = {
                key
                for summary in evidence.confirmation_summaries
                if bool(summary.confirmed_shortage)
                for key in summary.confirmed_anchor_keys
            }
            confirmed_by_frame: Dict[int, int] = {}
            for key in confirmed_keys:
                confirmed_by_frame[int(key.frame_index)] = (
                    confirmed_by_frame.get(int(key.frame_index), 0) + 1)
            cluster_rows = []
            for summary in evidence.confirmation_summaries:
                cluster_plan = plan_by_cluster[str(summary.cluster_id)]

                def _compact_key(key: object) -> Tuple[int, int, int]:
                    return (
                        int(key.frame_index),
                        int(key.grid_row),
                        int(key.grid_col),
                    )

                def _compact_witness(witness: object) -> Tuple[
                    str, Tuple[Tuple[int, int, int], ...]
                ]:
                    kind = getattr(witness.kind, "value", witness.kind)
                    return (
                        str(kind),
                        tuple(_compact_key(key) for key in witness.point_keys),
                    )

                cluster_rows.append(Stage12EdgeClusterPassEvidence(
                    cluster_id=str(summary.cluster_id),
                    subset_size=subset,
                    round_index=int(summary.round_index),
                    required_point_keys=tuple(
                        _compact_key(key)
                        for key in summary.required_anchor_keys),
                    confirmed_point_keys=tuple(
                        _compact_key(key)
                        for key in summary.confirmed_anchor_keys),
                    rejected_point_keys=tuple(
                        _compact_key(key)
                        for key in summary.failed_anchor_keys),
                    unverified_point_keys=tuple(
                        _compact_key(key)
                        for key in summary.unverified_anchor_keys),
                    deferred_by_count_cap=bool(
                        cluster_plan.deferred_by_count_cap),
                    reason=str(summary.reason),
                    required_hits=tuple(
                        hit_by_key[key]
                        for key in summary.required_anchor_keys),
                    cluster_hit_count=int(cluster_plan.cluster_hit_count),
                    witness_bundles=tuple(
                        _compact_witness(witness)
                        for witness in summary.witness_bundles),
                    confirmed_witnesses=tuple(
                        _compact_witness(witness)
                        for witness in summary.confirmed_witnesses),
                    unverified_witnesses=tuple(
                        _compact_witness(witness)
                        for witness in summary.unverified_witnesses),
                ))
            confirmed_fractions = []
            for position, frame_index in enumerate(work.frame_indices):
                denominator = max(1, int(work.frame_point_count[position]))
                confirmed_fractions.append(float(
                    confirmed_by_frame.get(int(frame_index), 0) / denominator))

            if evidence.has_unverified_coherent_evidence:
                status = "confirmation_budget_exceeded"
            elif evidence.has_confirmed_shortage:
                status = "confirmed_range_shortfall"
            elif int(evidence.coherent_cluster_count) > 0:
                status = "nonclosing_or_ambiguous_edge_cluster"
            elif int(evidence.edge_hit_count) > 0:
                status = "isolated_edge_points"
            else:
                status = "no_reliable_edge_points"
            scheduled = len({
                anchor.key
                for summary in evidence.confirmation_summaries
                if not plan_by_cluster[
                    summary.cluster_id
                ].deferred_by_count_cap
                for anchor in plan_by_cluster[summary.cluster_id].anchors
            })
            work.frame_confirmed_boundary_fraction = tuple(
                confirmed_fractions)
            work.boundary_confirmation_status = str(status)
            work.boundary_confirmation_action = str(decision.state.value)

            confirmed_max = max(confirmed_fractions, default=0.0)
            source = (
                confirmed_fractions
                if confirmed_max > 0.0 else raw_fractions)
            worst_position = min(
                (index for index, value in enumerate(source)
                 if math.isclose(
                     float(value), max(source, default=0.0),
                     rel_tol=0.0, abs_tol=1.0e-15)),
                default=None,
            )
            worst_frame = (
                int(work.frame_indices[worst_position])
                if worst_position is not None else None)
            pass_rows.append(Stage12CandidateEdgePassEvidence(
                subset_size=subset,
                action=str(decision.state.value),
                confirmation_status=str(status),
                raw_max_fraction=float(raw_max),
                confirmed_max_fraction=float(confirmed_max),
                observed_point_count=int(evidence.edge_hit_count),
                confirmed_point_count=int(len(confirmed_keys)),
                worst_frame_index=worst_frame,
                coherent_cluster_count=int(evidence.coherent_cluster_count),
                confirmed_cluster_count=int(len(evidence.confirmed_cluster_ids)),
                unverified_cluster_count=int(len(evidence.unverified_cluster_ids)),
                scheduled_anchor_count=int(scheduled),
                incomplete_round_indices=tuple(
                    int(value) for value in evidence.incomplete_round_indices),
                frame_point_counts=tuple(
                    (int(frame), int(count))
                    for frame, count in zip(
                        work.frame_indices, work.frame_point_count)),
                frame_raw_edge_counts=raw_frame_counts_by_subset[subset],
                frame_confirmed_edge_counts=tuple(
                    (int(frame), int(confirmed_by_frame.get(int(frame), 0)))
                    for frame in work.frame_indices),
                clusters=tuple(cluster_rows),
                raw_edge_hits=raw_hits_by_subset.get(subset, ()),
                raw_edge_hit_count=int(raw_count),
                stored_raw_edge_hit_count=len(stored_hits),
                raw_edge_hit_overflowed=False,
                raw_edge_hit_overflow_reason="none",
            ))

        return Stage12SearchEdgePassEvidence(
            sweep_index=int(sweep_index),
            search_range=int(search_range),
            candidates=tuple(pass_rows),
            scheduled_anchor_count=int(plan.scheduled_anchor_count),
            count_cap_reached=bool(plan.count_cap_reached),
            time_cap_reached=bool(time_cap_reached),
            round_count=int(plan.round_count),
            deferred_round_indices=tuple(
                int(value) for value in plan.deferred_round_indices),
            incomplete_round_indices=(
                () if interrupted_round is None
                else (int(interrupted_round),)
            ),
            verification_records=tuple(records),
            raw_edge_hit_count=sum(
                int(count) for count in raw_count_by_subset.values()),
            stored_raw_edge_hit_count=sum(
                len(values) for values in raw_hits_by_subset.values()),
            raw_edge_hit_storage_limit=int(global_limit),
            raw_edge_hit_overflowed=bool(overflow_subsets),
        )

    def _progress(self, current: int) -> None:
        if self._progress_cb is not None:
            self._progress_cb(int(np.clip(current, 0, 10000)), 10000)

    def _phase(self, phase: str, detail: str) -> None:
        if self._phase_cb is not None:
            self._phase_cb(str(phase), str(detail))

    def _cancelled_report(
        self,
        motion: MotionSearchRecommendation,
        search_range: int,
        states: Sequence[Stage12FrameState],
        *,
        step_size: int = 0,
        event_report: Optional[EventSamplerReport] = None,
        event_seconds: float = 0.0,
        motion_seconds: float = 0.0,
        audit_seconds: float = 0.0,
    ) -> Stage12Report:
        return Stage12Report(
            motion, int(search_range), int(step_size), tuple(states), (), True,
            timings=Stage12Timings(
                event_screening_seconds=float(event_seconds),
                motion_scan_seconds=float(motion_seconds),
                search_audit_seconds=float(audit_seconds),
            ),
            event_screening=event_report,
        )


def _initial_search_range(
    motion: MotionSearchRecommendation,
    cfg: Stage12Config,
) -> Tuple[int, bool]:
    """Choose the initial search radius from accepted phase estimates.

    Use the 95th percentile with at least 20 estimates passing the additional
    phase-response threshold, otherwise the
    maximum, then add the margin and apply configured bounds.  The report
    retains the original scan; selected low-response frames are checked
    separately with wide-window ZNCC.
    """

    trusted = tuple(
        sample for sample in motion.samples
        if (
            sample.accepted and math.isfinite(float(sample.response))
            and float(sample.response) >= float(cfg.phase_stress_min_response)
        )
    )
    reported = int(np.clip(
        int(motion.search_range),
        int(cfg.min_search_range), int(cfg.max_search_range)))
    if not trusted:
        fallback = int(cfg.min_search_range)
        return fallback, bool(fallback != reported)
    abs_dx = np.asarray([abs(float(item.dx)) for item in trusted], dtype=np.float64)
    abs_dy = np.asarray([abs(float(item.dy)) for item in trusted], dtype=np.float64)
    if not np.all(np.isfinite(abs_dx)) or not np.all(np.isfinite(abs_dy)):
        fallback = int(cfg.min_search_range)
        return fallback, bool(fallback != reported)
    percentile = 95.0 if len(trusted) >= 20 else 100.0
    robust_motion = max(float(np.percentile(abs_dx, percentile)),
                        float(np.percentile(abs_dy, percentile)))
    robust = int(np.clip(
        int(math.ceil(robust_motion)) + int(cfg.motion_safety_margin),
        int(cfg.min_search_range), int(cfg.max_search_range),
    ))
    return robust, bool(robust != reported)


def _phase_stress_required_range(
    motion: MotionSearchRecommendation,
    cfg: Stage12Config,
    event_report: Optional[EventSamplerReport] = None,
) -> int:
    """Return the search radius requested by accepted phase estimates.

    Combine the sampled scan with the all-frame event summary and add the
    configured margin.  Keep the result unclipped so the caller can compare it
    with ``max_search_range``.  This function does not run an additional DIC
    search.
    """

    magnitudes = [
        max(abs(float(item.dx)), abs(float(item.dy)))
        for item in motion.samples
        if (
            math.isfinite(float(item.dx)) and math.isfinite(float(item.dy))
            and item.accepted
            and math.isfinite(float(item.response))
            and float(item.response) >= float(cfg.phase_stress_min_response)
        )
    ]
    motion_required = (
        max(int(cfg.min_search_range), int(motion.search_range))
        if not magnitudes else max(
            int(cfg.min_search_range),
            int(math.ceil(max(magnitudes))) + int(cfg.motion_safety_margin),
        )
    )
    event_required = _event_trusted_fixed_motion_required_range(
        event_report, cfg)
    return max(int(motion_required), int(event_required))


def _event_trusted_fixed_motion_required_range(
    event_report: Optional[EventSamplerReport],
    cfg: Stage12Config,
) -> int:
    """Return unclipped search width required by trusted all-frame evidence.

    The event sampler has already applied the phase-response trust threshold
    and ranks motion by the largest axis extent.  Empty/non-finite summaries
    are not displacement evidence.  The returned width includes the same
    integer safety margin used by the representative motion scan.
    """

    if event_report is None:
        return int(cfg.min_search_range)
    maxima: List[float] = []
    for summary in tuple(event_report.feature_summaries):
        if str(summary.feature_name) != "trusted_fixed_motion":
            continue
        maximum = float(summary.maximum)
        if (
            int(summary.finite_count) > 0
            and math.isfinite(maximum)
            and maximum >= 0.0
        ):
            maxima.append(maximum)
    if not maxima:
        return int(cfg.min_search_range)
    return max(
        int(cfg.min_search_range),
        int(math.ceil(max(maxima))) + int(cfg.motion_safety_margin),
    )


def _audit_grid_centres(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    cfg: Stage12Config,
) -> Tuple[Tuple[int, int], ...]:
    """Return ROI points with a complete wide search inside the image.

    Templates stay within the ROI; target searches may extend beyond the ROI
    but remain inside the image.  Return no points if these margins do not fit.
    """

    height, width = np.asarray(image).shape[:2]
    if roi is None:
        rx, ry, rw, rh = 0, 0, width, height
    else:
        rx, ry, rw, rh = (int(value) for value in roi)
    maximum_half = max(int(value) for value in cfg.low_response_audit_subset_sizes) // 2
    margin = int(cfg.max_search_range) + maximum_half
    x0 = max(rx + maximum_half, margin)
    x1 = min(rx + rw - maximum_half - 1, width - margin - 1)
    y0 = max(ry + maximum_half, margin)
    y1 = min(ry + rh - maximum_half - 1, height - margin - 1)
    if x1 < x0 or y1 < y0:
        return ()
    xs = np.unique(np.rint(np.linspace(
        x0, x1, int(cfg.low_response_audit_grid_cols))).astype(np.int64))
    ys = np.unique(np.rint(np.linspace(
        y0, y1, int(cfg.low_response_audit_grid_rows))).astype(np.int64))
    return tuple((int(x), int(y)) for y in ys for x in xs)


def _audit_axis_offset(left: float, centre: float, right: float) -> float:
    if left > 0.0 and centre > 0.0 and right > 0.0:
        left, centre, right = math.log(left), math.log(centre), math.log(right)
    denominator = left - 2.0 * centre + right
    if not math.isfinite(denominator) or abs(denominator) <= 1.0e-12:
        return 0.0
    value = 0.5 * (left - right) / denominator
    return float(np.clip(value, -1.0, 1.0)) if math.isfinite(value) else 0.0


def _audit_match_prepared(
    template: np.ndarray,
    search: np.ndarray,
    *,
    x: int,
    y: int,
    subset_size: int,
    search_radius: int,
    min_zncc: float,
    min_peak_gap: float,
    edge_margin: int,
) -> _AuditTileMatch:
    texture = float(np.std(template))
    if not math.isfinite(texture) or texture < 5.0:
        return _AuditTileMatch(
            x, y, subset_size, float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan"), False, False, "low_texture")
    try:
        response = cv2.matchTemplate(
            np.ascontiguousarray(search, dtype=np.float32),
            np.ascontiguousarray(template, dtype=np.float32),
            cv2.TM_CCOEFF_NORMED,
        )
        _minimum, score, _minimum_location, peak = cv2.minMaxLoc(response)
    except cv2.error:
        return _AuditTileMatch(
            x, y, subset_size, float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan"), False, False, "opencv_error")
    px, py = (int(peak[0]), int(peak[1]))
    if (
        not math.isfinite(float(score)) or px < 0 or py < 0
        or px >= response.shape[1] or py >= response.shape[0]
    ):
        return _AuditTileMatch(
            x, y, subset_size, float("nan"), float("nan"), float(score),
            float("nan"), float("nan"), False, False,
            "nonfinite_response")

    suppression = max(2, int(subset_size) // 6)
    second_map = np.array(response, dtype=np.float32, copy=True)
    second_map[
        max(0, py - suppression):min(second_map.shape[0], py + suppression + 1),
        max(0, px - suppression):min(second_map.shape[1], px + suppression + 1),
    ] = -np.inf
    finite_second = second_map[np.isfinite(second_map)]
    second = (float(np.max(finite_second)) if finite_second.size
              else float("-inf"))
    gap = (float(score) - second if math.isfinite(second) else float("inf"))
    edge = bool(
        px < int(edge_margin) or py < int(edge_margin)
        or px >= response.shape[1] - int(edge_margin)
        or py >= response.shape[0] - int(edge_margin)
    )
    dx = dy = 0.0
    if 0 < px < response.shape[1] - 1 and 0 < py < response.shape[0] - 1:
        centre = float(response[py, px])
        dx = _audit_axis_offset(
            float(response[py, px - 1]), centre,
            float(response[py, px + 1]))
        dy = _audit_axis_offset(
            float(response[py - 1, px]), centre,
            float(response[py + 1, px]))
    u = float(px + dx - int(search_radius))
    v = float(py + dy - int(search_radius))
    unique = bool(gap >= float(min_peak_gap))
    valid = bool(float(score) >= float(min_zncc) and unique and not edge)
    if valid:
        reason = ""
    elif edge and float(score) >= float(min_zncc) and unique:
        reason = "search_edge"
    elif not unique:
        reason = "ambiguous_peak"
    else:
        reason = "low_zncc"
    return _AuditTileMatch(
        int(x), int(y), int(subset_size), u, v, float(score), second,
        float(gap), edge, valid, reason)


def _audit_forward_match(
    reference: np.ndarray,
    target: np.ndarray,
    centre: Tuple[int, int],
    subset_size: int,
    cfg: Stage12Config,
) -> _AuditTileMatch:
    x, y = (int(value) for value in centre)
    half = int(subset_size) // 2
    radius = int(cfg.max_search_range)
    template = reference[y - half:y + half + 1, x - half:x + half + 1]
    search = target[
        y - half - radius:y + half + radius + 1,
        x - half - radius:x + half + radius + 1,
    ]
    return _audit_match_prepared(
        template, search, x=x, y=y, subset_size=int(subset_size),
        search_radius=radius,
        min_zncc=float(cfg.low_response_audit_min_zncc),
        min_peak_gap=float(cfg.low_response_audit_min_peak_gap),
        edge_margin=3,
    )


def _audit_forward_match_at_radius(
    reference: np.ndarray,
    target: np.ndarray,
    centre: Tuple[int, int],
    subset_size: int,
    search_radius: int,
    cfg: Stage12Config,
) -> _AuditTileMatch:
    """Match one known DIC centre in a complete, explicitly sized window."""

    x, y = (int(value) for value in centre)
    half = int(subset_size) // 2
    radius = int(search_radius)
    height, width = np.asarray(reference).shape[:2]
    target_height, target_width = np.asarray(target).shape[:2]
    complete = bool(
        x - half >= 0 and y - half >= 0
        and x + half < width and y + half < height
        and x - half - radius >= 0 and y - half - radius >= 0
        and x + half + radius < target_width
        and y + half + radius < target_height
    )
    if not complete:
        return _AuditTileMatch(
            x, y, int(subset_size), float("nan"), float("nan"),
            float("nan"), float("nan"), float("nan"), False, False,
            "incomplete_search_window",
        )
    template = reference[y - half:y + half + 1, x - half:x + half + 1]
    search = target[
        y - half - radius:y + half + radius + 1,
        x - half - radius:x + half + radius + 1,
    ]
    return _audit_match_prepared(
        template,
        search,
        x=x,
        y=y,
        subset_size=int(subset_size),
        search_radius=radius,
        min_zncc=float(cfg.low_response_audit_min_zncc),
        min_peak_gap=float(cfg.low_response_audit_min_peak_gap),
        edge_margin=3,
    )


def _audit_backward_closure(
    reference: np.ndarray,
    target: np.ndarray,
    forward: _AuditTileMatch,
    cfg: Stage12Config,
) -> bool:
    """Confirm that the matched target patch returns to its source point."""
    return bool(
        _audit_backward_closure_error(reference, target, forward, cfg)
        <= float(cfg.low_response_audit_closure_px)
    )


def _evenly_pick(values: Sequence[int], count: int) -> Tuple[int, ...]:
    ordered = tuple(sorted({int(value) for value in values}))
    if count <= 0 or not ordered:
        return ()
    if len(ordered) <= int(count):
        return ordered
    positions = np.unique(np.rint(np.linspace(
        0, len(ordered) - 1, int(count))).astype(np.int64))
    return tuple(ordered[int(position)] for position in positions)


def _bounded_search_audit_indices(
    motion: MotionSearchRecommendation,
    candidates: Sequence[int],
    limit: int,
    *,
    protected: Sequence[int] = (),
) -> Tuple[int, ...]:
    """Choose a deterministic time-spanning weak-evidence audit inventory.

    Selection never ranks by weak phase-correlation displacement.  Half of
    the budget covers time uniformly; the remainder preserves weak-evidence
    interval boundaries and both ends of the response distribution.  The
    expensive wide real-image matcher, rather than weak phase dx/dy, then
    determines whether a selected frame can expand the search window.
    """

    ordered = tuple(sorted({int(value) for value in candidates}))
    maximum = int(limit)
    if maximum <= 0 or len(ordered) <= maximum:
        return ordered

    # Event-screening frames are the globally selected transition evidence.
    # Preserve them before filling any remaining budget with weak phase-scan
    # frames.  This does not trust their phase dx/dy: every retained frame is
    # still measured by the wide real-image matcher below.
    protected_ordered = tuple(sorted(
        {int(value) for value in protected} & set(ordered)))
    if protected_ordered:
        if len(protected_ordered) >= maximum:
            return _evenly_pick(protected_ordered, maximum)
        remaining = tuple(
            value for value in ordered if value not in set(protected_ordered))
        selected = set(protected_ordered)
        selected.update(_bounded_search_audit_indices(
            motion, remaining, maximum - len(protected_ordered)))
        return tuple(sorted(selected))

    candidate_set = set(ordered)
    by_index = {
        int(sample.target_index): float(sample.response)
        for sample in motion.samples
        if int(sample.target_index) in candidate_set
    }
    uniform_count = max(1, maximum // 2)
    boundary_count = max(1, maximum // 4)
    low_count = max(1, maximum // 8)
    high_count = max(1, maximum - uniform_count - boundary_count - low_count)
    chosen = set(_evenly_pick(ordered, uniform_count))

    boundaries: List[int] = []
    run_start = ordered[0]
    previous = ordered[0]
    for index in ordered[1:]:
        if int(index) != int(previous) + 1:
            boundaries.extend((int(run_start), int(previous)))
            run_start = int(index)
        previous = int(index)
    boundaries.extend((int(run_start), int(previous)))
    chosen.update(_evenly_pick(boundaries, boundary_count))

    def _response(index: int) -> float:
        value = float(by_index.get(int(index), float("nan")))
        return value if math.isfinite(value) else float("-inf")

    weakest = sorted(ordered, key=lambda index: (_response(index), int(index)))
    transition = sorted(
        ordered, key=lambda index: (-_response(index), int(index)))
    chosen.update(int(value) for value in weakest[:low_count])
    chosen.update(int(value) for value in transition[:high_count])

    if len(chosen) < maximum:
        remaining = tuple(index for index in ordered if index not in chosen)
        chosen.update(_evenly_pick(remaining, maximum - len(chosen)))
    # Integer-rounded pool sizes can exceed a small frame limit.
    if len(chosen) > maximum:
        chosen = set(_evenly_pick(tuple(chosen), maximum))
    return tuple(sorted(chosen))


def _audit_low_response_search(
    loader,
    reference_image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    motion: MotionSearchRecommendation,
    cfg: Stage12Config,
    *,
    cancel_cb: Callable[[], bool],
    progress_cb: Optional[Callable[[int, int], None]] = None,
    additional_candidates: Sequence[int] = (),
) -> _LowResponseSearchAudit:
    """Check selected low-response/event frames with wide-window ZNCC.

    Accept a displacement when consecutive configured subset sizes satisfy
    the agreement, peak-separation, and backward-closure thresholds at one
    point.  Untrackable frames are counted separately.  Corroborated edge
    peaks leave the required search range unresolved.
    """

    weak_candidates = {
        int(sample.target_index)
        for sample in motion.samples
        if (
            str(sample.rejection_reason) == "low_response"
            or (
                math.isfinite(float(sample.response))
                and float(sample.response) < float(cfg.phase_stress_min_response)
            )
        )
        and int(sample.target_index) > 0
    }
    protected_candidates = {
        int(index) for index in additional_candidates if int(index) > 0
    }
    candidates = tuple(sorted(weak_candidates | protected_candidates))
    scheduled = _bounded_search_audit_indices(
        motion, candidates, int(cfg.low_response_audit_max_frames),
        protected=tuple(protected_candidates))
    if not scheduled:
        return _LowResponseSearchAudit(
            candidate_count=len(candidates), coverage_complete=True,
            required_search_range=int(cfg.min_search_range))

    reference = to_gray_f32(np.asarray(reference_image))
    centres = _audit_grid_centres(reference, roi, cfg)
    if not centres:
        return _LowResponseSearchAudit(
            candidate_count=len(candidates), scheduled_count=len(scheduled),
            coverage_complete=False,
            required_search_range=int(cfg.min_search_range))
    subset_sizes = tuple(sorted(
        int(value) for value in cfg.low_response_audit_subset_sizes))
    workers = ThreadPoolExecutor(
        max_workers=(None if int(cfg.low_response_audit_workers) == 0
                     else int(cfg.low_response_audit_workers)))
    checked = input_invalid = trackable = untrackable = edge_frames = 0
    required_by_frame: List[Tuple[int, int]] = []
    cancelled = False
    try:
        for target_index in scheduled:
            if cancel_cb():
                cancelled = True
                break
            try:
                target_image = loader.get_frame(int(target_index))
            except Exception:
                target_image = None
            checked += 1
            if target_image is None:
                input_invalid += 1
                if progress_cb is not None:
                    progress_cb(checked, len(scheduled))
                continue
            state = _classify_frame_state(
                reference_image, target_image, int(target_index), roi, cfg)
            if not state.used_for_edge_check:
                input_invalid += 1
                if progress_cb is not None:
                    progress_cb(checked, len(scheduled))
                continue
            try:
                target = to_gray_f32(np.asarray(target_image))
            except (TypeError, ValueError):
                input_invalid += 1
                if progress_cb is not None:
                    progress_cb(checked, len(scheduled))
                continue
            if target.shape != reference.shape:
                input_invalid += 1
                if progress_cb is not None:
                    progress_cb(checked, len(scheduled))
                continue

            identities = [
                (centre, subset)
                for centre in centres for subset in subset_sizes
            ]
            futures = [
                workers.submit(
                    _audit_forward_match, reference, target, centre, subset, cfg)
                for centre, subset in identities
            ]
            forward = {
                (int(match.x), int(match.y), int(match.subset_size)): match
                for match in (future.result() for future in futures)
            }
            closure_jobs = {
                key: workers.submit(
                    _audit_backward_closure, reference, target, match, cfg)
                for key, match in forward.items()
                if match.valid or match.reason == "search_edge"
            }
            closure = {key: future.result()
                       for key, future in closure_jobs.items()}

            centre_motions: List[Tuple[float, float]] = []
            credible_edge = False
            for x, y in centres:
                matches = [forward[(x, y, subset)] for subset in subset_sizes]
                for first, second in zip(matches, matches[1:]):
                    agreement = math.hypot(
                        float(first.u) - float(second.u),
                        float(first.v) - float(second.v))
                    if agreement > float(cfg.low_response_audit_agreement_px):
                        continue
                    first_key = (x, y, int(first.subset_size))
                    second_key = (x, y, int(second.subset_size))
                    first_supported = bool(
                        (first.valid or first.reason == "search_edge")
                        and closure.get(first_key, False))
                    second_supported = bool(
                        (second.valid or second.reason == "search_edge")
                        and closure.get(second_key, False))
                    if (
                        first_supported and second_supported
                        and (
                            first.reason == "search_edge"
                            or second.reason == "search_edge"
                        )
                    ):
                        credible_edge = True
                    if (
                        first.valid and second.valid
                        and first_supported and second_supported
                    ):
                        centre_motions.append((
                            0.5 * (float(first.u) + float(second.u)),
                            0.5 * (float(first.v) + float(second.v)),
                        ))
                        break
            if credible_edge:
                edge_frames += 1
                required = int(cfg.max_search_range) + int(cfg.motion_safety_margin)
                required_by_frame.append((required, int(target_index)))
            elif centre_motions:
                trackable += 1
                maximum = max(
                    max(abs(float(u)), abs(float(v)))
                    for u, v in centre_motions)
                required = max(
                    int(cfg.min_search_range),
                    int(math.ceil(maximum)) + int(cfg.motion_safety_margin))
                required_by_frame.append((required, int(target_index)))
            else:
                untrackable += 1
            if progress_cb is not None:
                progress_cb(checked, len(scheduled))
    finally:
        workers.shutdown(wait=True, cancel_futures=True)

    stress_limit = max(1, int(cfg.motion_extreme_frame_count))
    stress = tuple(
        index for _required, index in sorted(
            required_by_frame, key=lambda item: (-item[0], item[1]))[:stress_limit]
    )
    required = max(
        (value for value, _index in required_by_frame),
        default=int(cfg.min_search_range))
    return _LowResponseSearchAudit(
        candidate_count=len(candidates),
        scheduled_count=len(scheduled),
        checked_count=int(checked),
        input_invalid_count=int(input_invalid),
        trackable_count=int(trackable),
        untrackable_count=int(untrackable),
        required_search_range=int(required),
        edge_frame_count=int(edge_frames),
        coverage_complete=bool(
            not cancelled and checked == len(scheduled)),
        stress_indices=tuple(sorted(set(stress))),
        cancelled=bool(cancelled),
    )


def _first_scheduled_round_by_anchor(
    plan: EdgeVerificationPlan,
) -> Dict[EdgePointKey, int]:
    """Map each local match to its first scheduled verification round.

    A corner hit can support both signed axes and consequently occur in two
    cluster plans.  The match executes once on its first occurrence.  Keeping
    that first round is essential when a wall-clock stop invalidates the whole
    currently executing round.
    """

    output: Dict[EdgePointKey, int] = {}
    for cluster_plan in plan.clusters:
        if bool(cluster_plan.deferred_by_count_cap):
            continue
        for anchor in cluster_plan.anchors:
            output.setdefault(anchor.key, int(cluster_plan.round_index))
    return output


def _expanded_boundary_verification_range(
    search_range: int,
    max_search_range: int,
) -> int:
    """Return one materially wider, still admissible verification radius."""

    current = int(search_range)
    expanded = max(current + 8, int(math.ceil(1.5 * current)))
    return int(min(int(max_search_range), expanded))


def stage12_baseline_params(
    base: DICParameters,
    *,
    subset_size: int,
    step_size: int,
    search_range: int,
) -> DICParameters:
    """Return the common fixed-reference template-matching parameters."""

    return dataclasses.replace(
        base,
        method="TplMatch",
        subset_size=int(subset_size),
        step_size=int(step_size),
        search_range=int(search_range),
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        # Candidates are compared image by image, without carried solutions.
        fixed_reference_carryover=False,
        subpixel_method="gaussian",
        # Use valid IC-GN defaults even though this comparison uses
        # Gaussian template matching; DICParameters validates all fields.
        icgn_max_iter=20,
        icgn_conv_tol=1.0e-2,
        icgn_reject_zncc=0.5,
        icgn_interp="bspline5",
        icgn_fallback="nan",
        icgn_seed_retry=True,
        icgn_seed_retry_max_dev=2.0,
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        strain_source="grid",
        disp_reg_lambda=0.0,
        preprocess_blur_sigma=0.0,
        preprocess_clahe=False,
        preprocess_static_layer=False,
        use_gpu=False,
        extra=baseline_extra(base),
    )


def _candidate_search_resolution(
    work: _CandidateWork,
) -> Tuple[bool, str]:
    """Return final common-window search evidence for one subset candidate.

    Only peaks whose correlation passes the ordinary validity threshold
    contribute to this guard.  Low-correlation edge landings remain invalid
    points, but are not evidence that a credible displacement lies outside
    the window.
    """

    # Confirmation actions determine resolution.  Isolated or rejected hits
    # remain missing points.
    if work.frame_confirmed_boundary_fraction is None:
        return False, "search_edge_confirmation_not_evaluated"
    fractions = tuple(
        float(value) for value in work.frame_confirmed_boundary_fraction)
    if (
        int(work.edge_frame_count) <= 0
        or len(fractions) != int(work.edge_frame_count)
        or any(not math.isfinite(value) for value in fractions)
    ):
        return False, "incomplete_reliable_edge_evidence"
    action = str(work.boundary_confirmation_action)
    resolved = action == CandidateEdgeState.MISSING_ONLY.value
    reason = str(work.boundary_confirmation_status)
    if not resolved and action not in {
        CandidateEdgeState.EXPAND_SEARCH.value,
        CandidateEdgeState.EXCLUDE_CANDIDATE.value,
    }:
        reason = "search_edge_confirmation_not_evaluated"
    return resolved, reason


def _finalize_candidates(
    works: Sequence[_CandidateWork],
) -> List[Stage12SubsetResult]:
    results: List[Stage12SubsetResult] = []
    for work in works:
        search_resolved, resolution_reason = _candidate_search_resolution(work)
        results.append(Stage12SubsetResult(
            subset_size=int(work.subset_size),
            valid_point_ratio=float(
                work.valid_count / max(1, work.total_count)),
            valid_point_count=int(work.valid_count),
            total_point_count=int(work.total_count),
            search_resolved=bool(search_resolved),
            search_resolution_reason=str(resolution_reason),
        ))
    return results


def _uniform_target_indices(total_frames: int, count: int) -> Tuple[int, ...]:
    if total_frames < 2:
        return ()
    size = min(max(1, int(count)), total_frames - 1)
    indices = np.unique(np.rint(
        np.linspace(1, total_frames - 1, size)).astype(int))
    return tuple(int(value) for value in indices)


def _stage2_edge_check_indices(
    total_frames: int,
    uniform_count: int,
    motion: MotionSearchRecommendation,
    extreme_count: int,
) -> Tuple[int, ...]:
    """Use a common deterministic mix of uniform and motion-stress frames."""

    accepted = [sample for sample in motion.samples if sample.accepted]
    # Sample accepted and low-response frames by their order in the scan.
    # Low-texture and invalid frames are excluded from this selection.
    usable_samples = [
        sample for sample in motion.samples
        if (
            sample.accepted
            or str(sample.rejection_reason) == "low_response"
        )
        and 0 < int(sample.target_index) < total_frames
    ]
    usable_indices = sorted({
        int(sample.target_index) for sample in usable_samples
    })
    if usable_indices:
        positions = np.unique(np.rint(np.linspace(
            0, len(usable_indices) - 1,
            min(int(uniform_count), len(usable_indices)),
        )).astype(int))
        chosen = {usable_indices[int(position)] for position in positions}
    else:
        chosen = set()

    ranked_motion = sorted(
        accepted,
        key=lambda sample: (
            -math.hypot(float(sample.dx), float(sample.dy)),
            int(sample.target_index),
        ),
    )
    low_response = [
        sample for sample in usable_samples
        if str(sample.rejection_reason) == "low_response"
    ]
    ranked_response = sorted(
        low_response,
        key=lambda sample: (
            float(sample.response) if math.isfinite(float(sample.response))
            else float("-inf"),
            int(sample.target_index),
        ),
    )
    # Include both ends of the low-response distribution.  Response
    # values select these frames; their displacement estimates are not ranked.
    ranked_transition = sorted(
        low_response,
        key=lambda sample: (
            -(float(sample.response) if math.isfinite(float(sample.response))
              else float("-inf")),
            int(sample.target_index),
        ),
    )
    per_family = int(math.ceil(max(0, extreme_count) / 3.0))
    for sample in (
        ranked_motion[:per_family]
        + ranked_transition[:per_family]
        + ranked_response[:per_family]
    ):
        if 0 < int(sample.target_index) < total_frames:
            chosen.add(int(sample.target_index))
    return tuple(sorted(chosen))


def _validate_roi(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
) -> None:
    height, width = np.asarray(image).shape[:2]
    if roi is None:
        return
    x, y, roi_width, roi_height = (int(value) for value in roi)
    if (
        x < 0 or y < 0 or roi_width < 8 or roi_height < 8
        or x + roi_width > width or y + roi_height > height
    ):
        raise ValueError("optimizer ROI is outside the image or too small")


def _common_grid_roi(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    subset_size: int,
    maximum_subset_size: int,
) -> Tuple[int, int, int, int]:
    """Adjust each ROI so every subset size owns the same centre grid.

    DICEngine normally offsets its first centre by ``subset_size // 2``.
    Shrinking/expanding the ROI by the complementary half-width keeps the
    first centre, last centre, and point count identical over the sweep.
    """

    height, width = np.asarray(image).shape[:2]
    x, y, roi_width, roi_height = (
        (0, 0, width, height) if roi is None
        else tuple(int(value) for value in roi)
    )
    half = int(subset_size) // 2
    maximum_half = int(maximum_subset_size) // 2
    adjusted = (
        x + maximum_half - half,
        y + maximum_half - half,
        roi_width - 2 * maximum_half + 2 * half,
        roi_height - 2 * maximum_half + 2 * half,
    )
    _validate_roi(image, adjusted)
    return adjusted


def _gray_roi(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim < 2:
        raise ValueError("image must have at least two dimensions")
    if roi is not None:
        x, y, width, height = (int(value) for value in roi)
        source = source[y:y + height, x:x + width]
    return np.ascontiguousarray(to_gray_f32(source))


def _classify_frame_state(
    reference: np.ndarray,
    target: np.ndarray,
    index: int,
    roi: Optional[Tuple[int, int, int, int]],
    cfg: Stage12Config,
) -> Stage12FrameState:
    try:
        ref = _gray_roi(reference, roi)
        cur = _gray_roi(target, roi)
    except (TypeError, ValueError) as error:
        reason = (
            "frame_nonfinite"
            if "finite" in str(error).lower() else "frame_invalid"
        )
        return Stage12FrameState(
            int(index), False, reason, float("nan"), float("nan"))
    if ref.shape != cur.shape:
        return Stage12FrameState(
            int(index), False, "frame_shape_mismatch",
            float("nan"), float("nan"))
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cur)):
        return Stage12FrameState(
            int(index), False, "frame_nonfinite",
            float("nan"), float("nan"))
    ref_std = float(np.std(ref))
    cur_std = float(np.std(cur))
    ref_range = float(np.percentile(ref, 95.0) - np.percentile(ref, 5.0))
    cur_range = float(np.percentile(cur, 95.0) - np.percentile(cur, 5.0))
    low_texture = cur_std < max(
        float(cfg.input_min_texture_std),
        cfg.shutter_texture_ratio * ref_std)
    low_range = cur_range < max(2.0, cfg.shutter_dynamic_range_ratio * ref_range)
    if low_texture and low_range:
        return Stage12FrameState(
            int(index), False, "shutter_or_occlusion",
            cur_std, cur_range)
    return Stage12FrameState(int(index), True, "usable", cur_std, cur_range)


def _comparison_step(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    cfg: Stage12Config,
) -> int:
    height, width = np.asarray(image).shape[:2]
    if roi is not None:
        _x, _y, width, height = (int(value) for value in roi)
    step = int(math.ceil(math.sqrt(
        max(1.0, float(width * height) / float(cfg.target_grid_points)))))
    return max(3, step)


def _check_roi_fits_subsets(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    cfg: Stage12Config,
) -> None:
    height, width = np.asarray(image).shape[:2]
    _x, _y, roi_width, roi_height = (
        (0, 0, width, height) if roi is None
        else tuple(int(value) for value in roi)
    )
    margin = int(cfg.subset_max) // 2 + 2
    if roi_width <= 2 * margin or roi_height <= 2 * margin:
        raise ValueError("ROI is too small for the requested subset range")


def _expected_point_count(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    subset: int,
    step: int,
) -> int:
    height, width = np.asarray(image).shape[:2]
    x, y, roi_width, roi_height = (
        (0, 0, width, height) if roi is None
        else tuple(int(value) for value in roi)
    )
    half = int(subset) // 2
    start_x = max(half, x + half)
    end_x = min(width - half, x + roi_width - half)
    start_y = max(half, y + half)
    end_y = min(height - half, y + roi_height - half)
    if start_x >= end_x or start_y >= end_y:
        return 0
    return int(len(np.arange(start_x, end_x, step))
               * len(np.arange(start_y, end_y, step)))


__all__ = [
    "Stage12Config", "Stage12FrameState", "Stage12Optimizer",
    "Stage12Report", "Stage12SubsetResult", "Stage12Timings",
    "stage12_baseline_params",
]
