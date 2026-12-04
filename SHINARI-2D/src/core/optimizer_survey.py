"""Estimate motion patterns from image pairs sampled across a recording.

Small image patches are matched by zero-mean normalized cross-correlation (ZNCC).
An affine displacement fit and its residuals provide approximate deformation
classes for optimizer candidate selection.  These classes use the configured
thresholds; they do not establish measurement accuracy.

Frames are read on the caller thread.  Independent OpenCV patch-matching jobs
may run in a thread pool, avoiding concurrent access to stateful loaders.
"""
from __future__ import annotations

import math
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np


ReferenceMode = Literal["fixed", "stateful"]
DeformationClass = Literal[
    "global_rigid", "uniaxial", "local", "mixed", "unknown"
]
PairEvidenceState = Literal[
    "qc_invalid", "neutral", "active_classified", "active_ambiguous"
]
Pair = Tuple[int, int]


@dataclass(frozen=True)
class CoarseSurveyConfig:
    """Sampling settings and application-specific classification thresholds.

    Lengths and displacements are in pixels; strain thresholds are dimensionless.
    ``min_texture_std`` uses grayscale input intensity units without rescaling.
    ``max_workers`` selects serial matching at 1 or the executor default at 0.
    """

    tile_size: int = 21
    grid_rows: int = 5
    grid_cols: int = 5
    search_radius: int = 8
    subpixel_method: Literal["parabola", "gaussian"] = "parabola"
    max_workers: int = 0
    # Sample evenly spaced pair indices; zero evaluates every available pair.
    max_pair_samples: int = 512
    min_texture_std: float = 5.0
    min_zncc: float = 0.45
    min_pair_coverage: float = 0.55
    min_valid_pairs: int = 2
    min_class_vote_fraction: float = 0.60
    # Minimum fraction of pairs that pass quality checks and are either
    # classified as active motion or below the neutral-motion threshold.
    min_classified_pair_fraction: float = 0.60
    neutral_motion_max_px: float = 0.12
    min_active_pairs: int = 2
    max_active_ambiguous_fraction: float = 0.40
    min_secondary_class_fraction: float = 0.25
    affine_trim_sigma: float = 3.5
    affine_trim_rounds: int = 3
    rigid_strain_max: float = 0.003
    affine_residual_max_px: float = 0.35
    strain_signal_min: float = 0.004
    uniaxial_minor_ratio_max: float = 0.35
    local_residual_min_px: float = 0.06
    # Scale in pixels for the residual threshold term (1 - median ZNCC).
    # This heuristic raises the threshold when correlation is lower.
    local_residual_noise_scale: float = 1.5
    rigid_null_calibration: bool = True
    rigid_null_residual_multiplier: float = 1.5
    rigid_null_residual_margin_px: float = 0.02
    local_support_min_fraction: float = 0.08
    local_support_max_fraction: float = 0.95

    def __post_init__(self) -> None:
        if self.tile_size < 5 or self.tile_size % 2 != 1:
            raise ValueError("tile_size must be an odd integer >= 5")
        if self.grid_rows < 2 or self.grid_cols < 2:
            raise ValueError("tile grid must be at least 2 x 2")
        if self.search_radius < 1:
            raise ValueError("search_radius must be positive")
        if self.subpixel_method not in {"parabola", "gaussian"}:
            raise ValueError("subpixel_method must be 'parabola' or 'gaussian'")
        if self.max_workers < 0 or self.max_pair_samples < 0:
            raise ValueError("worker and pair-sample counts must be non-negative")
        for name in (
            "min_pair_coverage", "min_class_vote_fraction",
            "min_classified_pair_fraction", "max_active_ambiguous_fraction",
            "min_secondary_class_fraction",
            "local_support_min_fraction", "local_support_max_fraction",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if self.local_support_min_fraction > self.local_support_max_fraction:
            raise ValueError("local support bounds are reversed")
        if self.local_residual_noise_scale < 0.0:
            raise ValueError("local_residual_noise_scale must be non-negative")
        if self.neutral_motion_max_px < 0.0:
            raise ValueError("neutral_motion_max_px must be non-negative")
        if self.rigid_null_residual_multiplier < 0.0:
            raise ValueError(
                "rigid_null_residual_multiplier must be non-negative")
        if self.rigid_null_residual_margin_px < 0.0:
            raise ValueError("rigid_null_residual_margin_px must be non-negative")
        if (self.min_valid_pairs < 1 or self.min_active_pairs < 1
                or self.affine_trim_rounds < 1):
            raise ValueError("pair and fit counts must be positive")


@dataclass(frozen=True)
class TileMatchEvidence:
    """Matched position (x, y) and displacement (u, v), in image pixels.

    x/u increase rightward and y/v downward.  Survey functions in this module
    use ROI-local positions and ZNCC at the integer peak.  ``texture_std`` uses
    reference grayscale intensity units.  Unavailable measurements are NaN;
    ``valid`` records the matching checks.
    """

    x: float
    y: float
    u: float
    v: float
    zncc: float
    texture_std: float
    peak_on_edge: bool
    valid: bool
    reason: str = ""


@dataclass(frozen=True)
class PairSurveyEvidence:
    """Patch matches and an approximate deformation class for one image pair.

    ``coverage`` and ``edge_fraction`` use all attempted patches as denominator;
    ``median_zncc`` uses valid patches.  Affine components are du/dx, du/dy,
    dv/dx, dv/dy, the two symmetric-gradient eigenvalues, and their absolute
    minor/major ratio.  Residual and motion magnitudes are in pixels; unavailable
    values are NaN.  ``evidence_state`` distinguishes failed quality checks,
    below-threshold motion, classified motion, and ambiguous motion.
    """

    reference_index: int
    target_index: int
    tiles: Tuple[TileMatchEvidence, ...]
    coverage: float
    median_zncc: float
    edge_fraction: float
    classification: DeformationClass = "unknown"
    classification_reason: str = "not_classified"
    affine_components: Tuple[float, ...] = ()
    residual_median_px: float = float("nan")
    residual_support_fraction: float = float("nan")
    local_residual_threshold_px: float = float("nan")
    rigid_null_residual_p95_px: float = float("nan")
    evidence_state: str = ""
    motion_median_px: float = float("nan")
    motion_p95_px: float = float("nan")


@dataclass(frozen=True)
class CoarseSurveyResult:
    """Classification and summary statistics for the evaluated image pairs.

    Coverage pools valid/attempted patches; pairs with no patches contribute
    neither count.  The ZNCC median uses valid patches.  Pair fractions use all
    completed pairs, including failed pairs, with zero for an empty list.
    ``class_vote_fraction`` is defined by ``classify_survey``.  Cancellation or
    an incomplete schedule produces an unknown classification.
    """

    reference_mode: ReferenceMode
    scheduled_pairs: Tuple[Pair, ...]
    completed_pairs: Tuple[PairSurveyEvidence, ...]
    classification: DeformationClass
    reason: str
    coverage: float
    median_zncc: float
    class_vote_fraction: float
    cancelled: bool
    classified_pair_fraction: float = float("nan")
    resolved_pair_fraction: float = float("nan")
    active_pair_fraction: float = float("nan")
    neutral_pair_fraction: float = float("nan")
    qc_invalid_pair_fraction: float = float("nan")
    # The result describes motion patterns, not approval of analysis settings.
    diagnostic_only: bool = field(default=True, init=False)
    authorizes_go: bool = field(default=False, init=False)


def all_pair_schedule(total_frames: int, reference_mode: ReferenceMode) -> Tuple[Pair, ...]:
    """Pair frame zero with each later frame, or pair consecutive frames.

    ``fixed`` uses frame zero; ``stateful`` uses the preceding frame.
    Indices are zero-based and returned in target-frame order.
    """
    total = max(0, int(total_frames))
    if reference_mode == "fixed":
        return tuple((0, target) for target in range(1, total))
    if reference_mode == "stateful":
        return tuple((index, index + 1) for index in range(max(0, total - 1)))
    raise ValueError("reference_mode must be 'fixed' or 'stateful'")


def representative_pair_schedule(
    total_frames: int,
    reference_mode: ReferenceMode,
    max_samples: int,
) -> Tuple[Pair, ...]:
    """Select evenly spaced indices from the available pair schedule.

    A nonpositive ``max_samples`` selects all pairs; a limit of one selects
    only the first pair.  Returned pairs retain source order.
    """
    pairs = all_pair_schedule(total_frames, reference_mode)
    limit = int(max_samples)
    if limit <= 0 or len(pairs) <= limit:
        return pairs
    positions = np.unique(np.rint(
        np.linspace(0, len(pairs) - 1, limit)).astype(int))
    return tuple(pairs[int(position)] for position in positions)


def _gray_roi(image: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] in (3, 4):
        code = cv2.COLOR_BGR2GRAY if array.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        array = cv2.cvtColor(array.astype(np.float32), code)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError("survey frames must be grayscale, BGR, or BGRA")
    if roi is not None:
        x, y, width, height = (int(value) for value in roi)
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("ROI is invalid")
        array = array[y:y + height, x:x + width]
    if min(array.shape, default=0) < 2 or not np.all(np.isfinite(array)):
        raise ValueError("survey ROI is empty or non-finite")
    return np.ascontiguousarray(array, dtype=np.float32)


def _tile_centres(shape: Tuple[int, int], cfg: CoarseSurveyConfig) -> Tuple[Tuple[int, int], ...]:
    height, width = shape
    margin = cfg.tile_size // 2 + cfg.search_radius
    if height <= 2 * margin or width <= 2 * margin:
        return ()
    ys = np.unique(np.rint(np.linspace(margin, height - margin - 1, cfg.grid_rows)).astype(int))
    xs = np.unique(np.rint(np.linspace(margin, width - margin - 1, cfg.grid_cols)).astype(int))
    return tuple((int(x), int(y)) for y in ys for x in xs)


def _match_tile(
    reference: np.ndarray,
    target: np.ndarray,
    centre: Tuple[int, int],
    cfg: CoarseSurveyConfig,
) -> TileMatchEvidence:
    x, y = centre
    half = cfg.tile_size // 2
    radius = cfg.search_radius
    template = reference[y - half:y + half + 1, x - half:x + half + 1]
    search = target[
        y - half - radius:y + half + radius + 1,
        x - half - radius:x + half + radius + 1,
    ]
    return _match_prepared_tile(template, search, x, y, cfg)


def _match_rigid_null_tile(
    reference: np.ndarray,
    centre: Tuple[int, int],
    shift: Tuple[float, float],
    cfg: CoarseSurveyConfig,
) -> TileMatchEvidence:
    """Match a patch translated synthetically from the reference image."""
    x, y = centre
    half = cfg.tile_size // 2
    radius = cfg.search_radius
    template = reference[y - half:y + half + 1, x - half:x + half + 1]
    # target(x, y) = reference(x - dx, y - dy).  Render only the search patch,
    # whose side length is tile_size + 2 * search_radius.
    offsets = np.arange(-half - radius, half + radius + 1, dtype=np.float32)
    map_x, map_y = np.meshgrid(
        offsets + float(x) - float(shift[0]),
        offsets + float(y) - float(shift[1]),
    )
    search = cv2.remap(
        reference,
        map_x,
        map_y,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    return _match_prepared_tile(template, search, x, y, cfg)


def _match_prepared_tile(
    template: np.ndarray,
    search: np.ndarray,
    x: int,
    y: int,
    cfg: CoarseSurveyConfig,
) -> TileMatchEvidence:
    radius = cfg.search_radius
    texture = float(np.std(template))
    if not np.isfinite(texture) or texture < cfg.min_texture_std:
        return TileMatchEvidence(x, y, np.nan, np.nan, np.nan, texture,
                                 False, False, "low_texture")
    try:
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _min_value, score, _min_loc, peak = cv2.minMaxLoc(response)
    except cv2.error:
        return TileMatchEvidence(x, y, np.nan, np.nan, np.nan, texture,
                                 False, False, "opencv_error")
    px, py = peak
    if (
        not np.isfinite(score)
        or px < 0 or py < 0
        or px >= response.shape[1] or py >= response.shape[0]
    ):
        # Reject invalid extrema before indexing neighbouring response values.
        return TileMatchEvidence(x, y, np.nan, np.nan, np.nan, texture,
                                 False, False, "nonfinite_response")
    edge = bool(px in (0, response.shape[1] - 1) or py in (0, response.shape[0] - 1))
    # Refine each axis from three neighbouring correlation values.  Gaussian
    # refinement uses their logarithms when all three are positive; otherwise
    # it falls back to a parabola.  Boundary peaks receive no refinement.
    dx = dy = 0.0
    if not edge:
        centre_value = float(response[py, px])

        def _axis_offset(left: float, centre: float, right: float) -> float:
            if cfg.subpixel_method == "gaussian":
                if left > 0.0 and centre > 0.0 and right > 0.0:
                    left, centre, right = (
                        math.log(left), math.log(centre), math.log(right))
            denominator = left - 2.0 * centre + right
            if not np.isfinite(denominator) or abs(denominator) <= 1.0e-12:
                return 0.0
            offset = 0.5 * (left - right) / denominator
            return float(np.clip(offset, -1.0, 1.0)) if np.isfinite(offset) else 0.0

        dx = _axis_offset(
            float(response[py, px - 1]), centre_value,
            float(response[py, px + 1]),
        )
        dy = _axis_offset(
            float(response[py - 1, px]), centre_value,
            float(response[py + 1, px]),
        )
    u = float(px + dx - radius)
    v = float(py + dy - radius)
    valid = bool(np.isfinite(score) and score >= cfg.min_zncc and not edge)
    reason = "" if valid else ("search_edge" if edge else "low_zncc")
    return TileMatchEvidence(x, y, u, v, float(score), texture, edge, valid, reason)


def _fit_affine(tiles: Sequence[TileMatchEvidence], cfg: CoarseSurveyConfig):
    """Fit an affine displacement field with iterative residual-based trimming."""
    valid = [tile for tile in tiles if tile.valid]
    if len(valid) < 6:
        return None
    xy = np.asarray([(tile.x, tile.y) for tile in valid], dtype=np.float64)
    centre = np.mean(xy, axis=0)
    scale = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1.0)
    design = np.column_stack((np.ones(len(valid)), (xy - centre) / scale))
    values = np.asarray([(tile.u, tile.v) for tile in valid], dtype=np.float64)
    keep = np.ones(len(valid), dtype=bool)
    coef = np.zeros((3, 2), dtype=np.float64)
    for _ in range(cfg.affine_trim_rounds):
        if np.count_nonzero(keep) < 6:
            return None
        if np.linalg.matrix_rank(design[keep]) < 3:
            return None
        coef = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        residual = np.linalg.norm(values - design @ coef, axis=1)
        median = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - median)))
        # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
        # https://doi.org/10.1080/01621459.1993.10476408
        cutoff = median + cfg.affine_trim_sigma * max(1.4826 * mad, 0.05)
        next_keep = residual <= cutoff
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    predicted = design @ coef
    residual = np.linalg.norm(values - predicted, axis=1)
    # Convert normalized-coordinate gradients back to displacement/pixel.
    gradient = coef[1:, :].T / scale  # [[du/dx,du/dy],[dv/dx,dv/dy]]
    return coef, gradient, residual


def classify_pair_evidence(
    evidence: PairSurveyEvidence,
    config: Optional[CoarseSurveyConfig] = None,
) -> PairSurveyEvidence:
    """Classify a pair using correlation, motion, and affine-fit residuals.

    ``global_rigid`` denotes a small symmetric displacement gradient;
    ``uniaxial`` denotes one dominant eigenvalue of that gradient.  ``local``
    denotes spatially limited residuals above threshold; ``mixed`` combines
    affine strain and local residuals.  These are threshold-based descriptions,
    not confirmation of physical loading conditions.  Failed quality checks
    and motion below ``neutral_motion_max_px`` receive separate evidence states.
    """
    cfg = config or CoarseSurveyConfig()
    valid_tiles = [tile for tile in evidence.tiles if tile.valid]
    motion = np.asarray([
        math.hypot(float(tile.u), float(tile.v)) for tile in valid_tiles
    ], dtype=np.float64)
    motion_median = (
        float(np.median(motion)) if motion.size else float("nan"))
    motion_p95 = (
        float(np.percentile(motion, 95.0)) if motion.size else float("nan"))
    if evidence.coverage < cfg.min_pair_coverage:
        return _classified(
            evidence, "unknown", "insufficient_tile_coverage",
            evidence_state="qc_invalid", motion_median=motion_median,
            motion_p95=motion_p95,
        )
    if not np.isfinite(evidence.median_zncc) or evidence.median_zncc < cfg.min_zncc:
        return _classified(
            evidence, "unknown", "insufficient_zncc",
            evidence_state="qc_invalid", motion_median=motion_median,
            motion_p95=motion_p95,
        )
    fit = _fit_affine(evidence.tiles, cfg)
    if fit is None:
        return _classified(
            evidence, "unknown", "affine_fit_underdetermined",
            evidence_state="qc_invalid", motion_median=motion_median,
            motion_p95=motion_p95,
        )
    coef, gradient, residual = fit
    symmetric = 0.5 * (gradient + gradient.T)
    eigen = np.linalg.eigvalsh(symmetric)
    major = float(np.max(np.abs(eigen)))
    minor_ratio = float(np.min(np.abs(eigen)) / max(major, 1.0e-12))
    residual_median = float(np.median(residual))
    residual_threshold = max(
        float(cfg.local_residual_min_px),
        float(cfg.local_residual_noise_scale)
        * max(0.0, 1.0 - float(evidence.median_zncc)),
    )
    if np.isfinite(evidence.rigid_null_residual_p95_px):
        residual_threshold = max(
            residual_threshold,
            float(cfg.rigid_null_residual_multiplier)
            * float(evidence.rigid_null_residual_p95_px)
            + float(cfg.rigid_null_residual_margin_px),
        )
    support = float(np.mean(residual >= residual_threshold))
    local = bool(
        cfg.local_support_min_fraction <= support <= cfg.local_support_max_fraction
        # Require at least one residual above threshold, including when the
        # configured minimum support fraction is zero.
        and np.max(residual) >= residual_threshold
    )
    affine = bool(major >= cfg.strain_signal_min)
    low_residual = bool(residual_median <= cfg.affine_residual_max_px and not local)
    if major <= cfg.rigid_strain_max and low_residual:
        label: DeformationClass = "global_rigid"
        reason = "low_strain_and_low_residual"
    elif affine and minor_ratio <= cfg.uniaxial_minor_ratio_max and low_residual:
        label = "uniaxial"
        reason = "one_dominant_principal_strain"
    elif local and affine:
        label = "mixed"
        reason = "affine_and_local_residual_components"
    elif local:
        label = "local"
        reason = "spatially_sparse_affine_residual"
    else:
        label = "unknown"
        reason = "deformation_evidence_not_separable"
    if label == "unknown":
        evidence_state: PairEvidenceState = "active_ambiguous"
    elif (label == "global_rigid"
          and np.isfinite(motion_p95)
          and motion_p95 <= cfg.neutral_motion_max_px):
        # A classified rigid pair with a small 95th-percentile motion counts
        # as neutral.  It contributes to resolved-pair coverage but does not
        # vote among active deformation classes in classify_survey.
        evidence_state = "neutral"
        reason = "high_quality_neutral_pair"
    else:
        evidence_state = "active_classified"
    components = tuple(float(value) for value in (
        gradient[0, 0], gradient[0, 1], gradient[1, 0], gradient[1, 1],
        eigen[0], eigen[1], minor_ratio,
    ))
    return _classified(evidence, label, reason, components,
                       residual_median, support, residual_threshold,
                       evidence_state=evidence_state,
                       motion_median=motion_median, motion_p95=motion_p95)


def _classified(
    evidence: PairSurveyEvidence,
    label: DeformationClass,
    reason: str,
    components: Tuple[float, ...] = (),
    residual: float = float("nan"),
    support: float = float("nan"),
    residual_threshold: float = float("nan"),
    *,
    evidence_state: str = "",
    motion_median: float = float("nan"),
    motion_p95: float = float("nan"),
) -> PairSurveyEvidence:
    return PairSurveyEvidence(
        evidence.reference_index, evidence.target_index, evidence.tiles,
        evidence.coverage, evidence.median_zncc, evidence.edge_fraction,
        label, reason, components, residual, support, residual_threshold,
        evidence.rigid_null_residual_p95_px,
        evidence_state, motion_median, motion_p95,
    )


def _pair_evidence_state(pair: PairSurveyEvidence) -> PairEvidenceState:
    """Use a recognized evidence state, or infer one from the classification."""
    value = str(getattr(pair, "evidence_state", ""))
    if value in {
        "qc_invalid", "neutral", "active_classified", "active_ambiguous",
    }:
        return value  # type: ignore[return-value]
    return (
        "active_classified"
        if pair.classification != "unknown"
        else "qc_invalid"
    )


def classify_survey(
    pairs: Sequence[PairSurveyEvidence],
    config: Optional[CoarseSurveyConfig] = None,
) -> Tuple[DeformationClass, str, float]:
    """Combine pair classes after checking quality and ambiguity fractions.

    Return the class, a reason code, and the largest class vote fraction among
    actively classified pairs.  Neutral pairs count toward resolved coverage
    but do not vote.  A survey passing the checks with no actively classified
    pairs returns ``global_rigid`` with fraction 1.0.  Failed preliminary checks
    return ``unknown`` with fraction 0.0; an unstable vote returns ``unknown``
    with its measured largest vote fraction.
    """
    cfg = config or CoarseSurveyConfig()
    states = [_pair_evidence_state(item) for item in pairs]
    neutral = [item for item, state in zip(pairs, states)
               if state == "neutral"]
    classified = [item for item, state in zip(pairs, states)
                  if state == "active_classified"]
    ambiguous = [item for item, state in zip(pairs, states)
                 if state == "active_ambiguous"]
    resolved_count = len(neutral) + len(classified)
    if resolved_count < cfg.min_valid_pairs:
        return "unknown", "insufficient_resolved_pairs", 0.0
    resolved_fraction = resolved_count / max(1, len(pairs))
    if resolved_fraction < cfg.min_classified_pair_fraction:
        return "unknown", "insufficient_resolved_pair_fraction", 0.0
    active_total = len(classified) + len(ambiguous)
    if active_total:
        ambiguous_fraction = len(ambiguous) / active_total
        if ambiguous_fraction > cfg.max_active_ambiguous_fraction:
            return "unknown", "too_many_ambiguous_active_pairs", 0.0
    if not classified:
        return "global_rigid", "high_quality_static_recording", 1.0
    required_active = min(int(cfg.min_active_pairs), max(1, len(pairs)))
    if len(classified) < required_active:
        return "unknown", "insufficient_active_pairs", 0.0
    counts = {label: sum(item.classification == label for item in classified)
              for label in ("global_rigid", "uniaxial", "local", "mixed")}
    winner = max(counts, key=lambda label: (counts[label], label))
    fraction = counts[winner] / len(classified)
    ordered_counts = sorted(counts.values(), reverse=True)
    secondary_fraction = (
        ordered_counts[1] / len(classified)
        if len(ordered_counts) > 1 else 0.0
    )
    if winner == "mixed" or secondary_fraction >= cfg.min_secondary_class_fraction:
        return "mixed", "temporal_heterogeneous_deformation", float(fraction)
    if fraction < cfg.min_class_vote_fraction:
        return "unknown", "unstable_pair_classification", float(fraction)
    return winner, f"stable_{winner}_vote", float(fraction)


def survey_loader_zncc(
    loader,
    roi: Optional[Tuple[int, int, int, int]] = None,
    *,
    reference_mode: ReferenceMode = "fixed",
    config: Optional[CoarseSurveyConfig] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    pairs: Optional[Sequence[Pair]] = None,
) -> CoarseSurveyResult:
    """Estimate motion patterns from sampled image pairs using patch ZNCC.

    ``loader`` supplies ``total_frames()`` and ``get_frame(index)``.  ``roi``
    is (x, y, width, height) in image pixels.  Explicit ``pairs`` override the
    sampled schedule; ``reference_mode`` still controls frame-zero caching.
    Progress reports completed and scheduled pair counts, including failed
    pairs.  Cancellation is checked between pairs and returns a partial result.
    """
    cfg = config or CoarseSurveyConfig()
    cancelled = cancel_cb or (lambda: False)
    total = max(0, int(loader.total_frames()))
    schedule = (
        tuple(pairs)
        if pairs is not None
        else representative_pair_schedule(
            total, reference_mode, cfg.max_pair_samples)
    )
    completed = []
    workers = None if cfg.max_workers == 1 else ThreadPoolExecutor(
        max_workers=(None if cfg.max_workers == 0 else cfg.max_workers))
    # Cache the most recently read frame.  Consecutive adjacent pairs can
    # reuse it as the next reference; frame zero is cached separately below.
    cached_index: Optional[int] = None
    cached_frame: Optional[np.ndarray] = None

    def _read_gray(index: int) -> np.ndarray:
        nonlocal cached_index, cached_frame
        if cached_index == index and cached_frame is not None:
            return cached_frame
        value = _gray_roi(loader.get_frame(index), roi)
        cached_index = int(index)
        cached_frame = value
        return value

    fixed_reference: Optional[np.ndarray] = None
    try:
        for reference_index, target_index in schedule:
            if cancelled():
                break
            # Loader access stays on this caller thread and completes before
            # any tile job is submitted.
            try:
                if reference_mode == "fixed" and reference_index == 0:
                    if fixed_reference is None:
                        fixed_reference = _read_gray(reference_index)
                    reference = fixed_reference
                else:
                    reference = _read_gray(reference_index)
                target = _read_gray(target_index)
            except (AttributeError, TypeError, ValueError) as exc:
                logging.getLogger(__name__).warning("Survey frame/ROI failure for pair %s/%s", reference_index, target_index, exc_info=True)
                reason = ("loader_contract_invalid" if isinstance(exc, AttributeError)
                          else "invalid_roi" if "ROI" in str(exc)
                          else "invalid_frame_data")
                completed.append(PairSurveyEvidence(
                    reference_index, target_index, (), 0.0, float("nan"),
                    0.0, "unknown", reason))
                if progress_cb is not None:
                    progress_cb(len(completed), len(schedule))
                continue
            if reference.shape != target.shape:
                completed.append(PairSurveyEvidence(
                    reference_index, target_index, (), 0.0, float("nan"),
                    0.0, "unknown", "frame_shape_mismatch"))
                if progress_cb is not None:
                    progress_cb(len(completed), len(schedule))
                continue
            centres = _tile_centres(reference.shape, cfg)
            if workers is None:
                tiles = tuple(_match_tile(reference, target, centre, cfg)
                              for centre in centres)
            else:
                futures = [workers.submit(_match_tile, reference, target, centre, cfg)
                           for centre in centres]
                tiles = tuple(future.result() for future in futures)
            valid = [tile for tile in tiles if tile.valid]
            coverage = len(valid) / max(1, len(tiles))
            score = float(np.median([tile.zncc for tile in valid])) if valid else float("nan")
            edge = sum(tile.peak_on_edge for tile in tiles) / max(1, len(tiles))
            rigid_null_p95 = float("nan")
            if cfg.rigid_null_calibration and len(valid) >= 6:
                # Estimate matching residuals on a synthetic translation of
                # this reference.  Its 95th-percentile residual can raise the
                # local-deformation threshold in classify_pair_evidence.
                null_dx = float(np.median([tile.u for tile in valid]))
                null_dy = float(np.median([tile.v for tile in valid]))
                null_shift = (null_dx, null_dy)
                if workers is None:
                    null_tiles = tuple(
                        _match_rigid_null_tile(
                            reference, centre, null_shift, cfg)
                        for centre in centres
                    )
                else:
                    null_futures = [
                        workers.submit(
                            _match_rigid_null_tile,
                            reference, centre, null_shift, cfg,
                        )
                        for centre in centres
                    ]
                    null_tiles = tuple(
                        future.result() for future in null_futures)
                null_fit = _fit_affine(null_tiles, cfg)
                if null_fit is not None:
                    rigid_null_p95 = float(np.percentile(
                        null_fit[2], 95.0))
            raw = PairSurveyEvidence(reference_index, target_index, tiles,
                                     coverage, score, edge,
                                     rigid_null_residual_p95_px=rigid_null_p95)
            completed.append(classify_pair_evidence(raw, cfg))
            if progress_cb is not None:
                progress_cb(len(completed), len(schedule))
    finally:
        if workers is not None:
            workers.shutdown(wait=True, cancel_futures=True)
    return _aggregate_survey_result(
        reference_mode,
        schedule,
        tuple(completed),
        cfg,
        incomplete=(len(completed) < len(schedule)),
    )


def _aggregate_survey_result(
    reference_mode: ReferenceMode,
    schedule: Sequence[Pair],
    completed: Sequence[PairSurveyEvidence],
    config: CoarseSurveyConfig,
    *,
    incomplete: bool,
) -> CoarseSurveyResult:
    label, reason, vote = classify_survey(completed, config)
    all_tiles = [tile for pair in completed for tile in pair.tiles]
    valid_tiles = [tile for tile in all_tiles if tile.valid]
    coverage = len(valid_tiles) / max(1, len(all_tiles))
    median_score = (float(np.median([tile.zncc for tile in valid_tiles]))
                    if valid_tiles else float("nan"))
    if incomplete:
        label, reason, vote = "unknown", "survey_cancelled_or_incomplete", 0.0
    states = [_pair_evidence_state(pair) for pair in completed]
    denominator = max(1, len(completed))
    classified_fraction = sum(
        state == "active_classified" for state in states
    ) / denominator
    resolved_fraction = sum(
        state in {"neutral", "active_classified"} for state in states
    ) / denominator
    active_fraction = sum(
        state in {"active_classified", "active_ambiguous"}
        for state in states
    ) / denominator
    neutral_fraction = sum(state == "neutral" for state in states) / denominator
    qc_invalid_fraction = sum(
        state == "qc_invalid" for state in states) / denominator
    return CoarseSurveyResult(reference_mode, tuple(schedule), tuple(completed),
                              label, reason, coverage, median_score, vote,
                              bool(incomplete), float(classified_fraction),
                              float(resolved_fraction), float(active_fraction),
                              float(neutral_fraction),
                              float(qc_invalid_fraction))


def survey_loader_zncc_dual(
    loader,
    roi: Optional[Tuple[int, int, int, int]] = None,
    *,
    config: Optional[CoarseSurveyConfig] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[CoarseSurveyResult, CoarseSurveyResult]:
    """Return fixed-reference and adjacent-pair surveys with shared frame reads.

    Each sampled target is matched first to its preceding frame and then to
    frame zero.  Both matches reuse that target image.  Consecutive sampled
    targets can also reuse the preceding target as the next adjacent reference.
    Frame zero is cached separately.  ``max_pair_samples`` limits each mode;
    the progress callback counts pairs across both modes.
    """
    cfg = config or CoarseSurveyConfig()
    total = max(0, int(loader.total_frames()))
    fixed_schedule = representative_pair_schedule(
        total, "fixed", cfg.max_pair_samples)
    adjacent_schedule = representative_pair_schedule(
        total, "stateful", cfg.max_pair_samples)
    combined: List[Pair] = []
    for adjacent, fixed in zip(adjacent_schedule, fixed_schedule):
        combined.extend((adjacent, fixed))
    combined_result = survey_loader_zncc(
        loader,
        roi,
        reference_mode="fixed",
        config=cfg,
        cancel_cb=cancel_cb,
        progress_cb=progress_cb,
        pairs=tuple(combined),
    )
    adjacent_completed = tuple(combined_result.completed_pairs[0::2])
    fixed_completed = tuple(combined_result.completed_pairs[1::2])
    fixed_incomplete = len(fixed_completed) < len(fixed_schedule)
    adjacent_incomplete = len(adjacent_completed) < len(adjacent_schedule)
    fixed_result = _aggregate_survey_result(
        "fixed", fixed_schedule, fixed_completed, cfg,
        incomplete=fixed_incomplete,
    )
    adjacent_result = _aggregate_survey_result(
        "stateful", adjacent_schedule, adjacent_completed, cfg,
        incomplete=adjacent_incomplete,
    )
    return fixed_result, adjacent_result


__all__ = [
    "CoarseSurveyConfig", "CoarseSurveyResult", "DeformationClass",
    "PairEvidenceState",
    "PairSurveyEvidence", "TileMatchEvidence", "all_pair_schedule",
    "classify_pair_evidence", "classify_survey",
    "representative_pair_schedule", "survey_loader_zncc",
    "survey_loader_zncc_dual",
]
