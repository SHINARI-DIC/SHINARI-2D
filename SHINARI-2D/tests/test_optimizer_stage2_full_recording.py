from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.optimizer_stage2_full_recording import (
    ValidPointCandidate,
    dic_result_to_pair_evidence,
    select_complete_valid_point_candidate,
    select_valid_point_plateau,
)


def test_valid_point_plateau_selects_smallest_resolved_candidate_with_evidence():
    selection = select_valid_point_plateau([
        ValidPointCandidate(17, 0.995, True),
        ValidPointCandidate(7, 0.990, True),
        ValidPointCandidate(13, 0.996, True),
        ValidPointCandidate(15, 0.999, False),
        ValidPointCandidate(11, 0.997, True),
        ValidPointCandidate(9, 0.992, True),
    ])

    assert selection.selected_subset == 9
    assert selection.evidence_sufficient
    assert selection.reason == "smallest_candidate_on_valid_point_plateau"
    by_subset = {item.subset_size: item for item in selection.candidates}
    assert by_subset[7].gap_to_best_larger_ratio == pytest.approx(0.007)
    assert not by_subset[7].eligible
    assert "gap_to_best_larger_ratio_exceeds_maximum" in by_subset[7].exclusion_reasons
    assert by_subset[9].eligible
    assert by_subset[9].gap_to_best_larger_ratio == pytest.approx(0.005)
    assert by_subset[9].best_larger_subset == 11
    assert by_subset[9].larger_resolved_comparators == (
        (11, 0.997), (13, 0.996), (17, 0.995))
    assert 15 not in {
        subset for subset, _ratio in by_subset[9].larger_resolved_comparators}


def test_valid_point_plateau_fails_closed_without_two_larger_comparators():
    selection = select_valid_point_plateau([
        ValidPointCandidate(7, 1.20, True),
        ValidPointCandidate(9, 0.995, True),
        ValidPointCandidate(11, 0.999, False),
        ValidPointCandidate(13, 0.996, True),
    ])

    assert selection.selected_subset is None
    assert not selection.evidence_sufficient
    evidence = {item.subset_size: item for item in selection.candidates}
    assert "valid_point_ratio_out_of_bounds" in evidence[7].exclusion_reasons
    assert not evidence[9].has_required_larger_comparators
    assert evidence[9].larger_resolved_comparators == ((13, 0.996),)
    assert evidence[11].exclusion_reasons[0] == "search_unresolved"
    assert "insufficient_larger_resolved_comparators" in evidence[13].exclusion_reasons


def _counted_candidate(
    subset: int,
    valid: int,
    expected: int,
    resolved: bool = True,
) -> ValidPointCandidate:
    return ValidPointCandidate(
        subset_size=subset,
        valid_point_ratio=valid / expected,
        search_resolved=resolved,
        valid_point_count=valid,
        expected_point_count=expected,
    )


def test_complete_point_rule_selects_first_exact_100_percent_candidate():
    selection = select_complete_valid_point_candidate((
        _counted_candidate(7, 9_999, 10_000),
        _counted_candidate(9, 10_000, 10_000),
        _counted_candidate(11, 10_000, 10_000),
    ))

    assert selection.selected_subset == 9
    assert selection.reason == (
        "smallest_search_resolved_candidate_with_all_points_valid")
    evidence = {item.subset_size: item for item in selection.candidates}
    assert not evidence[7].meets_minimum_valid_point_ratio
    assert not evidence[7].eligible
    assert evidence[9].meets_minimum_valid_point_ratio
    assert evidence[9].eligible
    assert evidence[11].eligible


def test_complete_point_rule_refuses_to_recommend_when_no_candidate_is_complete():
    selection = select_complete_valid_point_candidate((
        _counted_candidate(7, 98, 100),
        _counted_candidate(9, 99, 100),
        _counted_candidate(11, 198, 200),
        _counted_candidate(13, 990, 1_000, resolved=False),
    ))

    assert selection.selected_subset is None
    assert not selection.evidence_sufficient
    assert selection.reason == (
        "no_search_resolved_candidate_with_all_points_valid")
    evidence = {item.subset_size: item for item in selection.candidates}
    assert not evidence[7].eligible
    assert not evidence[9].eligible
    assert not evidence[11].eligible
    assert not evidence[13].eligible
    assert "search_unresolved" in evidence[13].exclusion_reasons


def test_complete_point_rule_requires_counts_even_when_float_ratio_is_one():
    with pytest.raises(ValueError, match="exact valid and expected point counts"):
        select_complete_valid_point_candidate((
            ValidPointCandidate(7, 1.0, True),
        ))

    with pytest.raises(ValueError, match="inconsistent with exact point counts"):
        select_complete_valid_point_candidate((
            ValidPointCandidate(7, 1.0, True, 99, 100),
        ))


def test_complete_point_rule_fails_closed_without_resolved_search():
    selection = select_complete_valid_point_candidate((
        _counted_candidate(7, 100, 100, resolved=False),
        _counted_candidate(9, 99, 100, resolved=False),
    ))

    assert selection.selected_subset is None
    assert not selection.evidence_sufficient
    assert selection.reason == "no_search_resolved_candidate"


def _dic_result_with_rejections() -> DICResult:
    ref_x, ref_y = np.meshgrid(
        np.asarray((0.0, 10.0, 20.0)),
        np.asarray((0.0, 10.0, 20.0)),
    )
    displacement = np.zeros((3, 3, 2), dtype=np.float64)
    displacement[..., 0] = 0.2
    displacement[..., 1] = 0.1
    correlation = np.full((3, 3), 0.90, dtype=np.float64)
    correlation[0, 0] = 0.59
    displacement[0, 1, 0] = 4.25
    displacement[0, 2, 0] = np.nan
    tracked_x = ref_x + displacement[..., 0]
    tracked_y = ref_y + displacement[..., 1]
    blank = np.zeros((3, 3), dtype=np.float64)
    return DICResult(
        displacements=displacement,
        correlation=correlation,
        exx=blank.copy(),
        eyy=blank.copy(),
        exy=blank.copy(),
        grid_x=tracked_x,
        grid_y=tracked_y,
    )


def test_dic_result_adapter_applies_correlation_and_search_boundary_contract():
    evidence = dic_result_to_pair_evidence(
        _dic_result_with_rejections(),
        reference_index=0,
        target_index=1,
        search_range=5,
    )

    assert evidence.coverage == pytest.approx(6 / 9)
    assert evidence.median_zncc == pytest.approx(0.90)
    assert evidence.edge_fraction == pytest.approx(1 / 9)
    assert evidence.tiles[0].reason == "low_correlation"
    assert evidence.tiles[1].peak_on_edge
    assert not evidence.tiles[1].valid
    assert evidence.tiles[1].reason == "search_edge"
    assert evidence.tiles[2].reason == "nonfinite_dic_result"
    assert evidence.tiles[3].valid
    # grid_x/grid_y are tracked positions; classifier evidence must use the
    # original reference coordinate after subtracting displacement.
    assert evidence.tiles[3].x == pytest.approx(0.0)
    assert evidence.tiles[3].y == pytest.approx(10.0)
    assert evidence.classification == "global_rigid"
    assert evidence.evidence_state == "active_classified"


def test_dic_result_adapter_rejects_inconsistent_grid_shapes():
    result = _dic_result_with_rejections()
    result.correlation = result.correlation[:2]
    with pytest.raises(ValueError, match="must match the displacement grid"):
        dic_result_to_pair_evidence(
            result, reference_index=0, target_index=1, search_range=5)
