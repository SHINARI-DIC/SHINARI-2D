from __future__ import annotations

from dataclasses import replace
import random

import pytest

from src.core.optimizer_stage12_edge_v2 import (
    AdjacentSubsetVerification,
    CandidateEdgeState,
    EdgeEvidenceConfig,
    EdgeHit,
    EdgeWitnessKind,
    EdgeVerificationPlan,
    EdgeVerificationOutcome,
    EdgeVerificationRecord,
    _verification_outcome,
    assess_edge_candidates,
    cluster_edge_hits,
    immediate_neighbour_subset_sizes,
    plan_edge_verification,
)


def _classify(
    hit: EdgeHit,
    record: EdgeVerificationRecord,
    config: EdgeEvidenceConfig | None = None,
) -> EdgeVerificationOutcome:
    """Outcome of one recheck under the rule that assess_edge_candidates applies."""
    return EdgeVerificationOutcome(
        _verification_outcome(hit, record, config or EdgeEvidenceConfig()))


def _hit(
    subset: int,
    frame: int,
    row: int,
    col: int,
    *,
    edge_x: int = 1,
    edge_y: int = 0,
) -> EdgeHit:
    return EdgeHit(
        subset_size=subset,
        frame_index=frame,
        grid_row=row,
        grid_col=col,
        reference_x_px=20.0 + 5.0 * col,
        reference_y_px=20.0 + 5.0 * row,
        u_px=9.0 * edge_x,
        v_px=9.0 * edge_y,
        zncc=0.91,
        edge_x=edge_x,
        edge_y=edge_y,
    )


def _adjacent(
    hit: EdgeHit,
    *,
    subset_delta: int = 2,
    best_zncc: float = 0.89,
    second_zncc: float = 0.80,
    closure_px: float = 0.20,
    u_px: float = 9.60,
    v_px: float = 0.05,
) -> AdjacentSubsetVerification:
    return AdjacentSubsetVerification(
        subset_size=hit.subset_size + subset_delta,
        completed=True,
        best_zncc=best_zncc,
        second_zncc=second_zncc,
        peak_gap=best_zncc - second_zncc,
        u_px=u_px,
        v_px=v_px,
        peak_on_expanded_edge=False,
        backward_closure_px=closure_px,
    )


def _record(
    hit: EdgeHit,
    *,
    best_zncc: float = 0.92,
    second_zncc: float = 0.82,
    closure_px: float = 0.20,
    u_px: float = 9.50,
    v_px: float = 0.0,
    adjacent: tuple[AdjacentSubsetVerification, ...] | None = None,
    completed: bool = True,
) -> EdgeVerificationRecord:
    if adjacent is None:
        adjacent = (_adjacent(hit),)
    return EdgeVerificationRecord(
        key=hit.key,
        current_search_range_px=10,
        expanded_search_range_px=18,
        completed=completed,
        input_valid=True,
        best_zncc=best_zncc,
        second_zncc=second_zncc,
        peak_gap=best_zncc - second_zncc,
        u_px=u_px,
        v_px=v_px,
        peak_on_expanded_edge=False,
        backward_closure_px=closure_px,
        adjacent=tuple(sorted(adjacent, key=lambda item: item.subset_size)),
    )


def _confirmed_assessment(
    hits: list[EdgeHit],
    *,
    subset: int,
    sweep_index: int = 1,
    expansion_available: bool = True,
    config: EdgeEvidenceConfig | None = None,
):
    cfg = config or EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    return assess_edge_candidates(
        hits,
        records,
        candidate_point_counts={subset: 560},
        candidate_subsets=(subset,),
        sweep_index=sweep_index,
        expansion_available=expansion_available,
        config=cfg,
        plan=plan,
    )


def test_three_of_560_spatially_isolated_hits_are_missing_only() -> None:
    hits = [
        _hit(17, 4799, 0, 0),
        _hit(17, 4799, 0, 8),
        _hit(17, 4799, 8, 0),
    ]

    assessment = assess_edge_candidates(
        hits,
        candidate_point_counts={17: 560},
        candidate_subsets=(17,),
    )

    assert len(assessment.clusters) == 3
    assert all(not cluster.coherent for cluster in assessment.clusters)
    assert assessment.verification_plan.scheduled_anchor_count == 0
    evidence = assessment.candidate_evidence[0]
    assert evidence.edge_hit_count == 3
    assert evidence.edge_hit_fraction == pytest.approx(3.0 / 560.0)
    assert evidence.isolated_cluster_count == 3
    assert assessment.decisions[0].state is CandidateEdgeState.MISSING_ONLY


def test_three_connected_points_with_all_local_checks_request_expansion() -> None:
    hits = [
        _hit(13, 120, 5, 5),
        _hit(13, 120, 5, 6),
        _hit(13, 120, 6, 5),
    ]

    assessment = _confirmed_assessment(hits, subset=13)

    assert len(assessment.clusters) == 1
    assert assessment.clusters[0].maximum_same_frame_component == 3
    assert assessment.clusters[0].coherent
    assert assessment.verification_plan.scheduled_anchor_count == 3
    assert assessment.candidate_evidence[0].has_confirmed_shortage
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_two_nearby_frames_with_quality_checks_request_expansion() -> None:
    hits = [
        _hit(29, 300, 7, 8),
        _hit(29, 301, 7, 8),
    ]

    assessment = _confirmed_assessment(hits, subset=29)

    assert assessment.clusters[0].distinct_frame_count == 2
    assert assessment.verification_plan.scheduled_anchor_count == 2
    assert assessment.candidate_evidence[0].has_confirmed_shortage
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_temporal_plan_uses_an_actual_consecutive_pair_not_thinned_endpoints(
) -> None:
    hits = [
        _hit(29, 100, 7, 8),
        _hit(29, 101, 7, 8),
        _hit(29, 102, 7, 8),
    ]

    clusters = cluster_edge_hits(hits)
    plan = plan_edge_verification(clusters)

    assert len(clusters) == 1
    assert tuple(
        anchor.frame_index for anchor in plan.scheduled_anchors
    ) == (100, 101, 102)
    assert plan.clusters[0].witness_bundles[0].kind is (
        EdgeWitnessKind.TEMPORAL_CONSECUTIVE)
    assert tuple(
        key.frame_index
        for key in plan.clusters[0].witness_bundles[0].point_keys
    ) == (100, 101)


def test_sparse_recording_frames_are_not_temporal_persistence(
) -> None:
    hits = [
        _hit(29, 100, 7, 8),
        _hit(29, 102, 7, 8),
    ]
    cfg = EdgeEvidenceConfig()

    assessment = assess_edge_candidates(
        hits,
        candidate_subsets=(29,),
        config=cfg,
    )

    assert len(assessment.clusters) == 2
    assert all(not cluster.coherent for cluster in assessment.clusters)
    assert assessment.verification_plan.scheduled_anchor_count == 0
    assert assessment.decisions[0].state is CandidateEdgeState.MISSING_ONLY


@pytest.mark.parametrize(("override", "message"), [
    ({"min_spatial_cluster_points": 2}, "must be 3"),
    ({"min_temporal_frames": 1}, "must be 2"),
    ({"max_temporal_frame_gap": 2}, "cannot exceed one"),
])
def test_configuration_rejects_lower_witness_counts_and_larger_frame_gap(
    override: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        EdgeEvidenceConfig(**override)


def test_spatial_plan_preserves_a_connected_three_point_witness() -> None:
    hits = [_hit(15, 220, 4, column) for column in range(5)]
    cfg = EdgeEvidenceConfig()

    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    anchors = plan.scheduled_anchors
    records = [_record(anchor) for anchor in anchors]
    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(15,),
        config=cfg,
        plan=plan,
    )

    assert len(anchors) == 5
    assert {anchor.frame_index for anchor in anchors} == {220}
    remaining = {(anchor.grid_row, anchor.grid_col) for anchor in anchors}
    reached = {min(remaining)}
    while True:
        neighbours = {
            cell for cell in remaining - reached
            if any(max(abs(cell[0] - seen[0]), abs(cell[1] - seen[1])) <= 1
                   for seen in reached)
        }
        if not neighbours:
            break
        reached.update(neighbours)
    assert reached == remaining
    assert assessment.candidate_evidence[0].has_confirmed_shortage


def test_mixed_cluster_uses_confirmed_temporal_witness_after_spatial_rejection(
) -> None:
    hits = [
        _hit(15, 100, 0, 0),
        _hit(15, 100, 0, 1),
        _hit(15, 100, 1, 0),
        _hit(15, 101, 2, 1),
        _hit(15, 102, 2, 1),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = []
    for anchor in plan.scheduled_anchors:
        record = _record(anchor)
        if anchor.frame_index == 100:
            record = replace(
                record, best_zncc=0.90, second_zncc=0.88,
                peak_gap=0.02)
        records.append(record)

    assessment = assess_edge_candidates(
        hits, records, candidate_subsets=(15,), config=cfg, plan=plan)

    assert len(clusters) == 1
    assert len(plan.scheduled_anchors) == 5
    assert {item.kind for item in plan.clusters[0].witness_bundles} == {
        EdgeWitnessKind.SPATIAL_CONNECTED,
        EdgeWitnessKind.TEMPORAL_CONSECUTIVE,
    }
    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.confirmed_shortage
    assert tuple(item.kind for item in summary.confirmed_witnesses) == (
        EdgeWitnessKind.TEMPORAL_CONSECUTIVE,)
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_temporal_chain_uses_later_confirmed_pair_after_first_pair_rejection(
) -> None:
    hits = [_hit(29, frame, 7, 8) for frame in (10, 11, 12)]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    records[0] = replace(
        records[0], best_zncc=0.90, second_zncc=0.88, peak_gap=0.02)

    assessment = assess_edge_candidates(
        hits, records, candidate_subsets=(29,), config=cfg, plan=plan)

    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.confirmed_shortage
    assert tuple(
        key.frame_index for key in summary.confirmed_witnesses[0].point_keys
    ) == (11, 12)


def test_spatial_chain_uses_later_confirmed_triple_after_first_point_rejection(
) -> None:
    hits = [_hit(15, 220, 4, column) for column in range(4)]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    records[0] = replace(
        records[0], best_zncc=0.90, second_zncc=0.88, peak_gap=0.02)

    assessment = assess_edge_candidates(
        hits, records, candidate_subsets=(15,), config=cfg, plan=plan)

    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.confirmed_shortage
    assert tuple(
        key.grid_col for key in summary.confirmed_witnesses[0].point_keys
    ) == (1, 2, 3)


@pytest.mark.parametrize("failed_quality", [
    "low_correlation",
    "ambiguous_peak",
    "bad_closure",
    "neighbour_mismatch",
    "non_immediate_neighbour",
])
def test_coherent_hits_without_every_quality_check_remain_missing(
    failed_quality: str,
) -> None:
    hits = [
        _hit(21, 50, 2, 2),
        _hit(21, 50, 2, 3),
        _hit(21, 50, 3, 2),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    first = records[0]
    if failed_quality == "low_correlation":
        first = replace(
            first, best_zncc=0.55, second_zncc=0.40, peak_gap=0.15)
    elif failed_quality == "ambiguous_peak":
        first = replace(
            first, best_zncc=0.90, second_zncc=0.88, peak_gap=0.02)
    elif failed_quality == "bad_closure":
        first = replace(first, backward_closure_px=1.01)
    elif failed_quality == "neighbour_mismatch":
        first = replace(
            first,
            adjacent=(_adjacent(hits[0], u_px=11.0, v_px=2.0),),
        )
    elif failed_quality == "non_immediate_neighbour":
        first = replace(
            first,
            adjacent=(_adjacent(hits[0], subset_delta=4),),
        )
    records[0] = first

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(21,),
        config=cfg,
        plan=plan,
    )

    evidence = assessment.candidate_evidence[0]
    assert not evidence.has_confirmed_shortage
    assert not evidence.has_unverified_coherent_evidence
    assert assessment.decisions[0].state is CandidateEdgeState.MISSING_ONLY


def test_count_cap_requests_first_expansion_and_second_sweep_exclusion() -> None:
    hits = [
        _hit(31, 700, 4, 4),
        _hit(31, 700, 4, 5),
        _hit(31, 700, 5, 4),
    ]
    cfg = EdgeEvidenceConfig(max_verification_anchors_total=2)
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)

    first = assess_edge_candidates(
        hits,
        candidate_subsets=(31,),
        config=cfg,
        plan=plan,
        sweep_index=1,
        expansion_available=True,
    )
    final = assess_edge_candidates(
        hits,
        candidate_subsets=(31,),
        config=cfg,
        plan=plan,
        sweep_index=2,
        # Even if a caller mistakenly reports more range as available, a third
        # all-candidate sweep is forbidden by the policy.
        expansion_available=True,
    )

    assert plan.count_cap_reached
    assert plan.scheduled_anchor_count == 0
    assert first.candidate_evidence[0].has_unverified_coherent_evidence
    assert first.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH
    assert final.decisions[0].state is CandidateEdgeState.EXCLUDE_CANDIDATE
    assert final.decisions[0].third_sweep_allowed is False


def test_missing_scheduled_record_at_time_cap_is_not_silently_passed() -> None:
    hits = [
        _hit(35, 800, 6, 6),
        _hit(35, 800, 6, 7),
        _hit(35, 800, 7, 6),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors[:2]]

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(35,),
        verification_time_cap_reached=True,
        config=cfg,
        plan=plan,
    )

    evidence = assessment.candidate_evidence[0]
    assert evidence.verification_time_cap_reached
    assert evidence.has_unverified_coherent_evidence
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_one_failed_check_does_not_clear_other_unchecked_cap_evidence() -> None:
    hits = [
        _hit(37, 850, 6, 6),
        _hit(37, 850, 6, 7),
        _hit(37, 850, 7, 6),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    # Supply one ambiguous record and omit the other two records
    # while reporting that the verification time cap was reached.
    first = plan.scheduled_anchors[0]
    record = replace(
        _record(first),
        best_zncc=0.90,
        second_zncc=0.88,
        peak_gap=0.02,
    )

    assessment = assess_edge_candidates(
        hits,
        (record,),
        candidate_subsets=(37,),
        verification_time_cap_reached=True,
        config=cfg,
        plan=plan,
    )

    assert assessment.candidate_evidence[0].has_unverified_coherent_evidence


def test_alternative_temporal_witness_survives_rejected_spatial_witness() -> None:
    """Rejecting one witness must not hide another coherent witness."""

    hits = [
        _hit(17, 10, 0, 0),
        _hit(17, 10, 0, 1),
        _hit(17, 10, 0, 2),
        _hit(17, 11, 0, 3),
        _hit(17, 12, 0, 3),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    by_key = {anchor.key: anchor for anchor in plan.scheduled_anchors}
    records = []
    for key, anchor in by_key.items():
        record = _record(anchor)
        if key.frame_index == 10:
            record = replace(
                record,
                best_zncc=0.90,
                second_zncc=0.88,
                peak_gap=0.02,
            )
        records.append(record)

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(17,),
        config=cfg,
        plan=plan,
    )

    evidence = assessment.candidate_evidence[0]
    assert evidence.has_confirmed_shortage
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_unchecked_alternative_witness_is_fail_safe_unverified() -> None:
    hits = [
        _hit(17, 20, 0, 0),
        _hit(17, 20, 0, 1),
        _hit(17, 20, 0, 2),
        _hit(17, 21, 0, 3),
        _hit(17, 22, 0, 3),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = []
    for anchor in plan.scheduled_anchors:
        if anchor.frame_index == 22:
            continue
        record = _record(anchor)
        if anchor.frame_index == 20:
            record = replace(
                record,
                best_zncc=0.90,
                second_zncc=0.88,
                peak_gap=0.02,
            )
        records.append(record)

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(17,),
        config=cfg,
        plan=plan,
    )

    assert assessment.candidate_evidence[0].has_unverified_coherent_evidence
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_large_cluster_is_bounded_and_deferred_with_original_count() -> None:
    hits = [
        _hit(17, 30, 0, column)
        for column in range(10_000)
    ]
    cfg = EdgeEvidenceConfig(max_verification_anchors_per_candidate=8)

    plan = plan_edge_verification(cluster_edge_hits(hits, cfg), cfg)

    assert plan.scheduled_anchor_count == 0
    assert len(plan.clusters) == 1
    assert plan.clusters[0].deferred_by_count_cap
    assert plan.clusters[0].cluster_hit_count == 10_000
    assert len(plan.clusters[0].anchors) <= 5


def test_spatial_radius_zero_does_not_create_spatial_witness() -> None:
    cfg = EdgeEvidenceConfig(spatial_grid_radius=0)
    hits = [
        _hit(17, 40, 0, 0),
        _hit(17, 40, 0, 1),
        _hit(17, 40, 0, 2),
    ]

    clusters = cluster_edge_hits(hits, cfg)

    assert all(not cluster.coherent for cluster in clusters)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_spatial_cluster_points": 4},
        {"min_temporal_frames": 3},
    ],
)
def test_configuration_rejects_higher_witness_counts(kwargs) -> None:
    with pytest.raises(ValueError, match="for this check"):
        EdgeEvidenceConfig(**kwargs)


def test_supplied_plan_must_cover_every_coherent_cluster() -> None:
    hits = [
        _hit(17, 50, 0, 0),
        _hit(17, 50, 0, 1),
        _hit(17, 50, 0, 2),
    ]
    empty_plan = EdgeVerificationPlan((), 0, (), False)

    with pytest.raises(ValueError, match="deterministic bounded plan"):
        assess_edge_candidates(
            hits,
            candidate_subsets=(17,),
            plan=empty_plan,
        )


def test_supplied_plan_cannot_change_deferred_or_budget_evidence() -> None:
    hits = [
        _hit(17, 60, 0, 0),
        _hit(17, 60, 0, 1),
        _hit(17, 60, 0, 2),
    ]
    cfg = EdgeEvidenceConfig()
    plan = plan_edge_verification(cluster_edge_hits(hits, cfg), cfg)
    mutated = replace(
        plan,
        clusters=(replace(plan.clusters[0], deferred_by_count_cap=True),),
        deferred_cluster_ids=(plan.clusters[0].cluster_id,),
        count_cap_reached=True,
    )

    with pytest.raises(ValueError, match="deterministic bounded plan"):
        assess_edge_candidates(
            hits,
            candidate_subsets=(17,),
            config=cfg,
            plan=mutated,
        )


def test_completed_peak_on_expanded_edge_remains_unverified_fail_safe() -> None:
    hits = [
        _hit(39, 875, 6, 6),
        _hit(39, 875, 6, 7),
        _hit(39, 875, 7, 6),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    records[0] = replace(records[0], peak_on_expanded_edge=True)
    assert _classify(plan.scheduled_anchors[0], records[0]) is (
        EdgeVerificationOutcome.UNVERIFIED)

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(39,),
        config=cfg,
        plan=plan,
    )

    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.unverified_anchor_keys == (plan.scheduled_anchors[0].key,)
    assert summary.failed_anchor_keys == ()
    assert summary.unverified_fail_safe
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


@pytest.mark.parametrize("mutation", [
    lambda record: replace(record, input_valid=False),
    lambda record: replace(
        record, completed=True, failure_reason="incomplete_search_window"),
])
def test_invalid_input_or_incomplete_search_remains_unverified(
    mutation,
) -> None:
    hits = [
        _hit(43, 890, 6, 6),
        _hit(43, 890, 6, 7),
        _hit(43, 890, 7, 6),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    records[0] = mutation(records[0])

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(43,),
        config=cfg,
        plan=plan,
    )

    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.unverified_anchor_keys == (plan.scheduled_anchors[0].key,)
    assert summary.failed_anchor_keys == ()
    assert assessment.candidate_evidence[0].has_unverified_coherent_evidence


def test_adjacent_subset_peak_on_expanded_edge_is_also_unverified() -> None:
    hits = [
        _hit(45, 895, 6, 6),
        _hit(45, 895, 6, 7),
        _hit(45, 895, 7, 6),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    first = records[0]
    records[0] = replace(
        first,
        adjacent=(replace(first.adjacent[0], peak_on_expanded_edge=True),),
    )

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(45,),
        config=cfg,
        plan=plan,
    )

    summary = assessment.candidate_evidence[0].confirmation_summaries[0]
    assert summary.unverified_anchor_keys == (plan.scheduled_anchors[0].key,)
    assert summary.failed_anchor_keys == ()
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_confirmed_shortage_after_second_sweep_excludes_only_candidate() -> None:
    hits = [
        _hit(41, 910, 3, 3),
        _hit(41, 910, 3, 4),
        _hit(41, 910, 4, 3),
    ]

    assessment = _confirmed_assessment(
        hits,
        subset=41,
        sweep_index=2,
        expansion_available=True,
    )

    decision = assessment.decisions[0]
    assert decision.state is CandidateEdgeState.EXCLUDE_CANDIDATE
    assert decision.third_sweep_allowed is False


@pytest.mark.parametrize("subset", [9, 17, 41])
def test_confirmed_hits_request_expansion_for_three_subset_sizes(subset: int) -> None:
    hits = [
        _hit(subset, 1000, 8, 8),
        _hit(subset, 1000, 8, 9),
        _hit(subset, 1000, 9, 8),
    ]

    assessment = _confirmed_assessment(hits, subset=subset)

    assert assessment.decisions[0].subset_size == subset
    assert assessment.decisions[0].state is CandidateEdgeState.EXPAND_SEARCH


def test_clustering_planning_and_aggregation_are_input_order_deterministic() -> None:
    hits = [
        _hit(25, 40, 2, 2),
        _hit(25, 40, 2, 3),
        _hit(25, 40, 3, 2),
        _hit(25, 80, 10, 10),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]
    expected = assess_edge_candidates(
        hits,
        records,
        candidate_point_counts={25: 560},
        candidate_subsets=(25,),
        config=cfg,
        plan=plan,
    )

    shuffled_hits = list(hits)
    shuffled_records = list(records)
    random.Random(20260812).shuffle(shuffled_hits)
    random.Random(20260813).shuffle(shuffled_records)
    actual_clusters = cluster_edge_hits(shuffled_hits, cfg)
    actual_plan = plan_edge_verification(actual_clusters, cfg)
    actual = assess_edge_candidates(
        shuffled_hits,
        shuffled_records,
        candidate_point_counts={25: 560},
        candidate_subsets=(25,),
        config=cfg,
        plan=actual_plan,
    )

    assert actual == expected


def test_plan_preserves_candidate_round_robin_execution_order() -> None:
    hits = []
    for subset in (7, 9):
        for frame, origin in ((100, 0), (200, 10)):
            hits.extend((
                _hit(subset, frame, origin, origin),
                _hit(subset, frame, origin, origin + 1),
                _hit(subset, frame, origin + 1, origin),
            ))

    plan = plan_edge_verification(cluster_edge_hits(hits))

    assert tuple(item.subset_size for item in plan.clusters) == (7, 9, 7, 9)
    assert tuple(
        anchor.subset_size for anchor in plan.scheduled_anchors
    ) == (7, 7, 7, 9, 9, 9, 7, 7, 7, 9, 9, 9)


def test_insufficient_first_round_total_cap_defers_every_candidate_fairly(
) -> None:
    hits = [
        _hit(subset, 300, row, col)
        for subset in (7, 9)
        for row, col in ((2, 2), (2, 3), (3, 2))
    ]
    cfg = EdgeEvidenceConfig(max_verification_anchors_total=5)
    clusters = cluster_edge_hits(hits, cfg)

    plan = plan_edge_verification(clusters, cfg)
    reversed_plan = plan_edge_verification(tuple(reversed(clusters)), cfg)
    assessment = assess_edge_candidates(
        hits,
        candidate_subsets=(7, 9),
        config=cfg,
        plan=plan,
    )

    assert plan == reversed_plan
    assert plan.scheduled_anchor_count == 0
    assert plan.count_cap_reached
    assert tuple(item.subset_size for item in plan.clusters) == (7, 9)
    assert all(item.deferred_by_count_cap for item in plan.clusters)
    assert all(
        evidence.has_unverified_coherent_evidence
        for evidence in assessment.candidate_evidence
    )
    assert all(
        decision.state is CandidateEdgeState.EXPAND_SEARCH
        for decision in assessment.decisions
    )


def test_each_budget_round_is_atomic_and_all_later_rounds_stay_deferred(
) -> None:
    hits = []
    for subset in (7, 9):
        for frame, origin in ((100, 0), (200, 10), (300, 20)):
            hits.extend((
                _hit(subset, frame, origin, origin),
                _hit(subset, frame, origin, origin + 1),
                _hit(subset, frame, origin + 1, origin),
            ))
    cfg = EdgeEvidenceConfig(max_verification_anchors_total=8)
    clusters = cluster_edge_hits(hits, cfg)

    plan = plan_edge_verification(clusters, cfg)
    reversed_plan = plan_edge_verification(tuple(reversed(clusters)), cfg)

    assert plan == reversed_plan
    assert plan.round_count == 3
    assert plan.scheduled_round_indices == (1,)
    assert plan.deferred_round_indices == (2, 3)
    assert plan.scheduled_anchor_count == 6
    assert tuple(item.round_index for item in plan.clusters) == (
        1, 1, 2, 2, 3, 3)
    assert tuple(item.deferred_by_count_cap for item in plan.clusters) == (
        False, False, True, True, True, True)


def test_time_cap_mid_round_discards_that_round_prefix_for_every_candidate(
) -> None:
    hits = []
    for subset in (7, 9):
        for frame, origin in ((400, 0), (500, 10)):
            hits.extend((
                _hit(subset, frame, origin, origin),
                _hit(subset, frame, origin, origin + 1),
                _hit(subset, frame, origin + 1, origin),
            ))
    cfg = EdgeEvidenceConfig(max_verification_anchors_total=12)
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    round_one = tuple(
        anchor
        for item in plan.clusters if item.round_index == 1
        for anchor in item.anchors
    )
    round_two_prefix = tuple(plan.clusters[2].anchors)
    records = tuple(_record(anchor) for anchor in round_one + round_two_prefix)

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(7, 9),
        verification_time_cap_reached=True,
        incomplete_round_indices=(2,),
        config=cfg,
        plan=plan,
    )

    assert plan.scheduled_round_indices == (1, 2)
    for evidence in assessment.candidate_evidence:
        summaries = {
            summary.round_index: summary
            for summary in evidence.confirmation_summaries
        }
        assert summaries[1].confirmed_shortage
        assert not summaries[2].confirmed_shortage
        assert summaries[2].failed_anchor_keys == ()
        assert summaries[2].unverified_anchor_keys == (
            summaries[2].required_anchor_keys)
        assert evidence.incomplete_round_indices == (2,)
        assert evidence.verification_time_cap_reached
        assert evidence.has_unverified_coherent_evidence


def test_atomic_plan_and_assessment_ignore_input_and_candidate_order() -> None:
    hits = []
    for subset in (7, 9):
        for frame, origin in ((600, 0), (700, 10)):
            hits.extend((
                _hit(subset, frame, origin, origin),
                _hit(subset, frame, origin, origin + 1),
                _hit(subset, frame, origin + 1, origin),
            ))
    cfg = EdgeEvidenceConfig(max_verification_anchors_total=12)
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = tuple(_record(anchor) for anchor in plan.scheduled_anchors)
    expected = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=(7, 9),
        config=cfg,
        plan=plan,
    )

    shuffled_hits = list(reversed(hits))
    shuffled_clusters = tuple(reversed(cluster_edge_hits(shuffled_hits, cfg)))
    shuffled_plan = plan_edge_verification(shuffled_clusters, cfg)
    actual = assess_edge_candidates(
        shuffled_hits,
        tuple(reversed(records)),
        candidate_subsets=(9, 7),
        config=cfg,
        plan=shuffled_plan,
    )

    assert shuffled_plan == plan
    assert actual == expected


def test_all_22_candidates_can_be_decided_without_a_third_sweep() -> None:
    subsets = tuple(range(7, 50, 2))
    hits = [
        _hit(17, 1100, 1, 1),
        _hit(17, 1100, 1, 2),
        _hit(17, 1100, 2, 1),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = [_record(anchor) for anchor in plan.scheduled_anchors]

    assessment = assess_edge_candidates(
        hits,
        records,
        candidate_subsets=subsets,
        sweep_index=2,
        expansion_available=True,
        config=cfg,
        plan=plan,
    )

    assert len(assessment.decisions) == 22
    by_subset = {item.subset_size: item for item in assessment.decisions}
    assert by_subset[17].state is CandidateEdgeState.EXCLUDE_CANDIDATE
    assert all(
        decision.state is CandidateEdgeState.MISSING_ONLY
        for subset, decision in by_subset.items() if subset != 17)
    assert all(not decision.third_sweep_allowed
               for decision in assessment.decisions)


def test_preclustered_assessment_matches_single_call_contract() -> None:
    hits = (
        _hit(17, 1150, 2, 2),
        _hit(17, 1150, 2, 3),
        _hit(17, 1150, 3, 2),
    )
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)
    records = tuple(_record(anchor) for anchor in plan.scheduled_anchors)

    ordinary = assess_edge_candidates(
        hits, records, candidate_subsets=(17,), config=cfg, plan=plan)
    preclustered = assess_edge_candidates(
        hits, records, candidate_subsets=(17,), config=cfg, plan=plan,
        clusters=clusters)

    assert preclustered == ordinary


def test_corner_hit_supports_x_witness_without_mixing_pure_y_hits() -> None:
    hits = [
        _hit(17, 1200, 4, 4, edge_x=1, edge_y=0),
        _hit(17, 1200, 4, 5, edge_x=1, edge_y=1),
        _hit(17, 1200, 4, 6, edge_x=1, edge_y=0),
        _hit(17, 1200, 5, 5, edge_x=0, edge_y=1),
    ]
    cfg = EdgeEvidenceConfig()
    clusters = cluster_edge_hits(hits, cfg)
    plan = plan_edge_verification(clusters, cfg)

    x_clusters = tuple(
        item for item in clusters if (item.edge_x, item.edge_y) == (1, 0))
    y_clusters = tuple(
        item for item in clusters if (item.edge_x, item.edge_y) == (0, 1))
    assert any(item.coherent and len(item.hits) == 3 for item in x_clusters)
    assert all(not item.coherent for item in y_clusters)
    # The corner is coherent only in x; its non-coherent y group is not reserved.
    required_occurrences = sum(
        sum(anchor.key == hits[1].key for anchor in item.anchors)
        for item in plan.clusters
    )
    scheduled_occurrences = sum(
        anchor.key == hits[1].key for anchor in plan.scheduled_anchors)
    assert required_occurrences == 1
    assert scheduled_occurrences == 1
    assert plan.scheduled_anchor_count == len(plan.scheduled_anchors)


def test_corner_shared_by_two_coherent_axes_is_scheduled_once() -> None:
    hits = [
        _hit(17, 1300, 4, 4, edge_x=1, edge_y=0),
        _hit(17, 1300, 4, 5, edge_x=1, edge_y=1),
        _hit(17, 1300, 4, 6, edge_x=1, edge_y=0),
        _hit(17, 1300, 3, 5, edge_x=0, edge_y=1),
        _hit(17, 1300, 5, 5, edge_x=0, edge_y=1),
    ]
    cfg = EdgeEvidenceConfig()
    plan = plan_edge_verification(cluster_edge_hits(hits, cfg), cfg)

    coherent = tuple(item for item in plan.clusters)
    assert len(coherent) == 2
    assert sum(
        sum(anchor.key == hits[1].key for anchor in item.anchors)
        for item in coherent
    ) == 2
    assert sum(
        anchor.key == hits[1].key for anchor in plan.scheduled_anchors
    ) == 1
    assert plan.scheduled_anchor_count == 5


def test_immediate_neighbours_follow_the_candidate_list_when_supplied() -> None:
    # Without a candidate list the neighbours are one subset_step away.
    assert immediate_neighbour_subset_sizes(13) == (11, 15)
    assert immediate_neighbour_subset_sizes(
        13, EdgeEvidenceConfig(subset_step=4)) == (9, 17)

    # An odd step yields uneven spacings: 7, 11, 13, 17, 19 for a step of 3.
    uneven = EdgeEvidenceConfig(
        subset_step=3, candidate_subset_sizes=(7, 11, 13, 17, 19))
    assert immediate_neighbour_subset_sizes(13, uneven) == (11, 17)
    assert immediate_neighbour_subset_sizes(7, uneven) == (11,)
    assert immediate_neighbour_subset_sizes(19, uneven) == (17,)
    assert immediate_neighbour_subset_sizes(15, uneven) == ()
    assert immediate_neighbour_subset_sizes(
        7, EdgeEvidenceConfig(candidate_subset_sizes=(7,))) == ()


@pytest.mark.parametrize("candidate_subset_sizes", [
    (9, 7), (7, 7, 9), (0, 7), (-3, 7),
])
def test_configuration_rejects_unordered_candidate_subset_sizes(
    candidate_subset_sizes,
) -> None:
    with pytest.raises(ValueError, match="candidate_subset_sizes"):
        EdgeEvidenceConfig(candidate_subset_sizes=candidate_subset_sizes)


@pytest.mark.parametrize(("subset_step", "candidates", "subset", "delta"), [
    (1, (7, 9, 11, 13, 15), 11, 2),
    (1, (7, 9, 11, 13, 15), 11, -2),
    (3, (7, 11, 13, 17, 19), 13, 4),
    (3, (7, 11, 13, 17, 19), 13, -2),
])
def test_odd_step_candidate_list_neighbour_confirms_a_shortage(
    subset_step: int, candidates, subset: int, delta: int,
) -> None:
    hits = [
        _hit(subset, 120, 5, 5),
        _hit(subset, 120, 5, 6),
        _hit(subset, 120, 6, 5),
    ]
    step_only = EdgeEvidenceConfig(subset_step=subset_step)
    listed = EdgeEvidenceConfig(
        subset_step=subset_step, candidate_subset_sizes=candidates)
    record = _record(
        hits[0], adjacent=(_adjacent(hits[0], subset_delta=delta),))

    # The step alone names sizes that subset_sizes() never produces.
    assert _classify(
        hits[0], record, step_only) is EdgeVerificationOutcome.REJECTED
    assert _classify(
        hits[0], record, listed) is EdgeVerificationOutcome.CONFIRMED

    plan = plan_edge_verification(cluster_edge_hits(hits, listed), listed)
    records = [
        _record(anchor, adjacent=(_adjacent(anchor, subset_delta=delta),))
        for anchor in plan.scheduled_anchors
    ]
    assessment = assess_edge_candidates(
        hits, records, candidate_subsets=candidates, config=listed, plan=plan)
    by_subset = {
        int(item.subset_size): item for item in assessment.decisions}
    assert by_subset[subset].state is CandidateEdgeState.EXPAND_SEARCH


def test_candidate_list_excludes_a_non_adjacent_size_from_agreement() -> None:
    hit = _hit(13, 120, 5, 5)
    listed = EdgeEvidenceConfig(
        subset_step=3, candidate_subset_sizes=(7, 11, 13, 17, 19))
    # Subset 19 is not next to 13 in the list, so its agreeing match does not
    # stand in for the missing 11 and 17 results.
    record = _record(hit, adjacent=(_adjacent(hit, subset_delta=6),))

    assert _classify(
        hit, record, listed) is EdgeVerificationOutcome.REJECTED
