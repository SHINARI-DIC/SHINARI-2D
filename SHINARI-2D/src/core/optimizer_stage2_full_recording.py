"""Candidate selection and DIC summaries for full-recording optimization.

These helpers support the optimizer's full-recording step (Stage 2): they
select a subset using valid-point ratios and convert DIC results for
deformation classification.
The exact-count selection rule also supports saved results that used that rule.

The functions consume computed results; they do not load images or run DIC.
Their output describes the comparison and does not apply analysis settings.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .dic_engine import DICResult
from .optimizer_survey import (
    CoarseSurveyConfig,
    PairSurveyEvidence,
    TileMatchEvidence,
    classify_pair_evidence,
)


@dataclass(frozen=True)
class ValidPointCandidate:
    """Subset size in pixels and validity reported by the caller.

    ``valid_point_ratio`` is valid points divided by expected points, including
    failed points in the denominator.  ``search_resolved`` records whether the
    caller's search-range checks passed.  Integer counts are required only by
    :func:`select_complete_valid_point_candidate`.
    """

    subset_size: int
    valid_point_ratio: float
    search_resolved: bool
    valid_point_count: Optional[int] = None
    expected_point_count: Optional[int] = None


@dataclass(frozen=True)
class ValidPointPlateauCandidateEvidence:
    """Ratio comparisons and eligibility checks for one subset candidate."""

    subset_size: int
    valid_point_ratio: float
    search_resolved: bool
    larger_resolved_comparators: Tuple[Tuple[int, float], ...]
    best_larger_subset: Optional[int]
    best_larger_valid_point_ratio: float
    gap_to_best_larger_ratio: float
    meets_minimum_valid_point_ratio: bool
    has_required_larger_comparators: bool
    within_maximum_gap: bool
    eligible: bool
    exclusion_reasons: Tuple[str, ...]


@dataclass(frozen=True)
class ValidPointPlateauSelection:
    """Selected subset, selection thresholds, and per-candidate checks.

    ``selected_subset`` is ``None`` when no candidate meets the selection rule.
    """

    selected_subset: Optional[int]
    minimum_valid_point_ratio: float
    maximum_gap_to_best_larger_ratio: float
    required_larger_resolved_comparators: int
    candidates: Tuple[ValidPointPlateauCandidateEvidence, ...]
    reason: str

    @property
    def evidence_sufficient(self) -> bool:
        """Return whether the selection rule yielded a candidate."""
        return self.selected_subset is not None


def select_valid_point_plateau(
    candidates: Sequence[ValidPointCandidate],
    *,
    minimum_valid_point_ratio: float = 0.99,
    maximum_gap_to_best_larger_ratio: float = 0.005,
    required_larger_resolved_comparators: int = 2,
) -> ValidPointPlateauSelection:
    """Select the smallest subset meeting the configured ratio criteria.

    A candidate must have passed the caller's search-range checks, meet the
    minimum valid-point ratio, and have the required number of larger subsets
    that passed the same checks with ratios in [0, 1].  Its shortfall from the
    best larger ratio must be within the configured gap (tolerance 1e-12).
    A candidate better than all larger candidates has zero shortfall.

    The defaults require a ratio of at least 0.99, two larger comparators, and
    a gap of at most 0.005 (0.5 percentage points).  These are this software's
    selection criteria, not a measurement-accuracy guarantee.  Integer point
    counts are not used by this rule.  An empty input yields no selection.
    """

    minimum = float(minimum_valid_point_ratio)
    maximum_gap = float(maximum_gap_to_best_larger_ratio)
    required = int(required_larger_resolved_comparators)
    if not math.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
        raise ValueError("minimum_valid_point_ratio must be finite in [0, 1]")
    if not math.isfinite(maximum_gap) or maximum_gap < 0.0:
        raise ValueError(
            "maximum_gap_to_best_larger_ratio must be finite and non-negative")
    if required < 1:
        raise ValueError(
            "required_larger_resolved_comparators must be positive")

    ordered = tuple(sorted(
        (ValidPointCandidate(
            int(item.subset_size),
            float(item.valid_point_ratio),
            bool(item.search_resolved),
        ) for item in candidates),
        key=lambda item: item.subset_size,
    ))
    sizes = tuple(item.subset_size for item in ordered)
    if len(set(sizes)) != len(sizes):
        raise ValueError("subset candidate sizes must be unique")
    if any(size <= 0 for size in sizes):
        raise ValueError("subset candidate sizes must be positive")

    evidence = []
    for candidate in ordered:
        finite_ratio = math.isfinite(candidate.valid_point_ratio)
        ratio_in_bounds = bool(
            finite_ratio and 0.0 <= candidate.valid_point_ratio <= 1.0)
        comparators = tuple(
            (item.subset_size, item.valid_point_ratio)
            for item in ordered
            if (
                item.subset_size > candidate.subset_size
                and item.search_resolved
                and math.isfinite(item.valid_point_ratio)
                and 0.0 <= item.valid_point_ratio <= 1.0
            )
        )
        has_comparators = len(comparators) >= required
        if comparators:
            # Prefer the smaller subset only to make an exact-score tie stable.
            best_subset, best_ratio = max(
                comparators, key=lambda item: (item[1], -item[0]))
        else:
            best_subset, best_ratio = None, float("nan")
        gap = (
            max(0.0, float(best_ratio) - candidate.valid_point_ratio)
            if ratio_in_bounds and best_subset is not None
            else float("nan")
        )
        meets_minimum = bool(
            ratio_in_bounds and candidate.valid_point_ratio >= minimum)
        within_gap = bool(
            math.isfinite(gap) and gap <= maximum_gap + 1.0e-12)
        eligible = bool(
            candidate.search_resolved
            and meets_minimum
            and has_comparators
            and within_gap
        )
        reasons = []
        if not candidate.search_resolved:
            reasons.append("search_unresolved")
        if not finite_ratio:
            reasons.append("valid_point_ratio_nonfinite")
        elif not ratio_in_bounds:
            reasons.append("valid_point_ratio_out_of_bounds")
        elif not meets_minimum:
            reasons.append("valid_point_ratio_below_minimum")
        if not has_comparators:
            reasons.append("insufficient_larger_resolved_comparators")
        if best_subset is not None and ratio_in_bounds and not within_gap:
            reasons.append("gap_to_best_larger_ratio_exceeds_maximum")
        evidence.append(ValidPointPlateauCandidateEvidence(
            subset_size=candidate.subset_size,
            valid_point_ratio=candidate.valid_point_ratio,
            search_resolved=candidate.search_resolved,
            larger_resolved_comparators=comparators,
            best_larger_subset=best_subset,
            best_larger_valid_point_ratio=float(best_ratio),
            gap_to_best_larger_ratio=float(gap),
            meets_minimum_valid_point_ratio=meets_minimum,
            has_required_larger_comparators=has_comparators,
            within_maximum_gap=within_gap,
            eligible=eligible,
            exclusion_reasons=tuple(reasons),
        ))

    selected = next(
        (item.subset_size for item in evidence if item.eligible), None)
    return ValidPointPlateauSelection(
        selected_subset=selected,
        minimum_valid_point_ratio=minimum,
        maximum_gap_to_best_larger_ratio=maximum_gap,
        required_larger_resolved_comparators=required,
        candidates=tuple(evidence),
        reason=(
            "smallest_candidate_on_valid_point_plateau"
            if selected is not None
            else "no_candidate_met_valid_point_plateau_contract"
        ),
    )


_COMPLETE_SELECTION_REASONS = frozenset((
    "smallest_search_resolved_candidate_with_all_points_valid",
    "no_search_resolved_candidate_with_all_points_valid",
    "no_search_resolved_candidate",
))


def select_complete_valid_point_candidate(
    candidates: Sequence[ValidPointCandidate],
) -> ValidPointPlateauSelection:
    """Select a fully successful candidate and reconstruct saved exact-count selections.

    Select the smallest subset that passed the caller's search-range checks
    and has equal valid and expected point counts.  Counts must be integers
    with a positive expected count, and the supplied ratio must match them
    within 1e-12.  If no candidate qualifies, return no selection.

    The return structure is shared with the plateau rule for saved-format
    compatibility.  Larger-subset comparison fields are reported but do not
    determine eligibility under this rule.
    """

    ordered = tuple(sorted(
        (ValidPointCandidate(
            subset_size=int(item.subset_size),
            valid_point_ratio=float(item.valid_point_ratio),
            search_resolved=bool(item.search_resolved),
            valid_point_count=item.valid_point_count,
            expected_point_count=item.expected_point_count,
        ) for item in candidates),
        key=lambda item: item.subset_size,
    ))
    sizes = tuple(item.subset_size for item in ordered)
    if len(set(sizes)) != len(sizes):
        raise ValueError("subset candidate sizes must be unique")
    if any(size <= 0 for size in sizes):
        raise ValueError("subset candidate sizes must be positive")

    normalized_counts: dict[int, tuple[int, int]] = {}
    for candidate in ordered:
        valid = candidate.valid_point_count
        expected = candidate.expected_point_count
        if type(valid) is not int or type(expected) is not int:
            raise ValueError(
                "exact valid and expected point counts are required")
        if expected <= 0 or not 0 <= valid <= expected:
            raise ValueError("candidate point counts are invalid")
        ratio = candidate.valid_point_ratio
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("valid_point_ratio must be finite in [0, 1]")
        if not math.isclose(
                ratio, valid / expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(
                "valid_point_ratio is inconsistent with exact point counts")
        normalized_counts[candidate.subset_size] = (valid, expected)

    complete = tuple(
        item for item in ordered
        if (
            item.search_resolved
            and normalized_counts[item.subset_size][0]
            == normalized_counts[item.subset_size][1]
        )
    )
    resolved = tuple(item for item in ordered if item.search_resolved)
    if complete:
        selected = complete[0].subset_size
        reason = "smallest_search_resolved_candidate_with_all_points_valid"
    elif resolved:
        selected = None
        reason = "no_search_resolved_candidate_with_all_points_valid"
    else:
        selected = None
        reason = "no_search_resolved_candidate"

    evidence = []
    for candidate in ordered:
        valid, expected = normalized_counts[candidate.subset_size]
        exact_complete = valid == expected
        comparators = tuple(
            (item.subset_size, item.valid_point_ratio)
            for item in ordered
            if (
                item.subset_size > candidate.subset_size
                and item.search_resolved
            )
        )
        if comparators:
            best_subset, best_ratio = max(
                comparators, key=lambda item: (item[1], -item[0]))
            gap = max(0.0, float(best_ratio) - candidate.valid_point_ratio)
        else:
            best_subset, best_ratio, gap = None, float("nan"), float("nan")

        eligible = bool(candidate.search_resolved and exact_complete)

        reasons = []
        if not candidate.search_resolved:
            reasons.append("search_unresolved")
        if not exact_complete:
            reasons.append("valid_point_count_not_complete")
        evidence.append(ValidPointPlateauCandidateEvidence(
            subset_size=candidate.subset_size,
            valid_point_ratio=candidate.valid_point_ratio,
            search_resolved=candidate.search_resolved,
            larger_resolved_comparators=comparators,
            best_larger_subset=best_subset,
            best_larger_valid_point_ratio=float(best_ratio),
            gap_to_best_larger_ratio=float(gap),
            meets_minimum_valid_point_ratio=exact_complete,
            has_required_larger_comparators=bool(comparators),
            within_maximum_gap=bool(math.isfinite(gap) and gap <= 1.0e-12),
            eligible=eligible,
            exclusion_reasons=tuple(reasons),
        ))

    return ValidPointPlateauSelection(
        selected_subset=selected,
        minimum_valid_point_ratio=1.0,
        maximum_gap_to_best_larger_ratio=0.0,
        required_larger_resolved_comparators=1,
        candidates=tuple(evidence),
        reason=reason,
    )


def dic_result_to_pair_evidence(
    result: DICResult,
    *,
    reference_index: int,
    target_index: int,
    search_range: float,
    minimum_correlation: float = 0.60,
    classification_config: Optional[CoarseSurveyConfig] = None,
) -> PairSurveyEvidence:
    """Convert one full DIC field and classify it with the survey classifier.

    ``DICResult.grid_x`` and ``grid_y`` are tracked target-frame coordinates.
    The affine classifier needs reference coordinates, so this adapter subtracts
    the displacement before creating each :class:`TileMatchEvidence`.

    A point is valid only when its position, displacement and correlation are
    finite, its correlation is at least ``minimum_correlation``, and neither
    displacement component reaches the search-boundary proxy
    ``search_range - 0.75`` pixels.  This margin is the adapter's validity
    criterion, not an uncertainty estimate.

    Coverage and the search-edge fraction use all supplied points as their
    denominator, including invalid points.  An empty grid gives zero for both.
    Median correlation uses valid points only and is NaN if none are valid.
    """

    ref_index = int(reference_index)
    dst_index = int(target_index)
    if ref_index < 0 or dst_index < 0 or dst_index <= ref_index:
        raise ValueError(
            "reference_index and target_index must satisfy 0 <= reference < target")
    radius = float(search_range)
    if not math.isfinite(radius) or radius <= 0.75:
        raise ValueError("search_range must be finite and greater than 0.75")
    min_correlation = float(minimum_correlation)
    if not math.isfinite(min_correlation) or not -1.0 <= min_correlation <= 1.0:
        raise ValueError("minimum_correlation must be finite in [-1, 1]")

    displacement = np.asarray(result.displacements, dtype=np.float64)
    correlation = np.asarray(result.correlation, dtype=np.float64)
    grid_x = np.asarray(result.grid_x, dtype=np.float64)
    grid_y = np.asarray(result.grid_y, dtype=np.float64)
    if displacement.ndim != 3 or displacement.shape[-1] != 2:
        raise ValueError("DIC displacement must have shape (rows, cols, 2)")
    point_shape = displacement.shape[:2]
    if any(array.shape != point_shape for array in (correlation, grid_x, grid_y)):
        raise ValueError(
            "DIC correlation and coordinate grids must match the displacement grid")

    u_values = displacement[..., 0].ravel()
    v_values = displacement[..., 1].ravel()
    correlations = correlation.ravel()
    tracked_x = grid_x.ravel()
    tracked_y = grid_y.ravel()
    boundary_threshold = radius - 0.75
    tiles = []
    for tracked_px, tracked_py, u, v, score in zip(
        tracked_x, tracked_y, u_values, v_values, correlations,
    ):
        finite_motion_score = bool(
            math.isfinite(float(u))
            and math.isfinite(float(v))
            and math.isfinite(float(score))
        )
        finite_position = bool(
            math.isfinite(float(tracked_px)) and math.isfinite(float(tracked_py)))
        edge = bool(
            finite_motion_score
            and (
                abs(float(u)) >= boundary_threshold
                or abs(float(v)) >= boundary_threshold
            )
        )
        valid = bool(
            finite_motion_score
            and finite_position
            and float(score) >= min_correlation
            and not edge
        )
        if not finite_motion_score:
            reason = "nonfinite_dic_result"
        elif not finite_position:
            reason = "nonfinite_grid_coordinate"
        elif edge:
            reason = "search_edge"
        elif float(score) < min_correlation:
            reason = "low_correlation"
        else:
            reason = ""
        reference_x = (
            float(tracked_px) - float(u)
            if finite_position and math.isfinite(float(u)) else float("nan"))
        reference_y = (
            float(tracked_py) - float(v)
            if finite_position and math.isfinite(float(v)) else float("nan"))
        tiles.append(TileMatchEvidence(
            x=reference_x,
            y=reference_y,
            u=float(u),
            v=float(v),
            zncc=float(score),
            texture_std=float("nan"),
            peak_on_edge=edge,
            valid=valid,
            reason=reason,
        ))

    tile_tuple = tuple(tiles)
    valid_tiles = tuple(tile for tile in tile_tuple if tile.valid)
    denominator = max(1, len(tile_tuple))
    coverage = len(valid_tiles) / denominator
    median_correlation = (
        float(np.median([tile.zncc for tile in valid_tiles]))
        if valid_tiles else float("nan"))
    edge_fraction = sum(tile.peak_on_edge for tile in tile_tuple) / denominator
    raw = PairSurveyEvidence(
        reference_index=ref_index,
        target_index=dst_index,
        tiles=tile_tuple,
        coverage=float(coverage),
        median_zncc=median_correlation,
        edge_fraction=float(edge_fraction),
    )
    config = classification_config or CoarseSurveyConfig(
        min_zncc=min_correlation,
        rigid_null_calibration=False,
    )
    return classify_pair_evidence(raw, config)


__all__ = [
    "ValidPointCandidate",
    "ValidPointPlateauCandidateEvidence",
    "ValidPointPlateauSelection",
    "dic_result_to_pair_evidence",
    "select_complete_valid_point_candidate",
    "select_valid_point_plateau",
]
