"""Check template-matching optimizer selection, search bounds, and frame coverage.

Use generated images and controlled engine, motion, and evaluation substitutes.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

import src.core.optimizer_stage12 as optimizer_stage12_module
import src.core.optimizer_stage12_edge_v2 as edge_v2_module
from src.core.dic_engine import DICParameters, DICResult
from src.core.optimizer_event_sampler import EventSamplerReport, FeatureSummary
from src.core.optimizer_motion import (
    FIXED_REFERENCE,
    MotionPairEstimate,
    MotionQC,
    MotionSearchRecommendation,
)
from src.core.optimizer_stage12 import (
    Stage12Config,
    Stage12Optimizer,
    _classify_frame_state,
    _common_grid_roi,
    _bounded_search_audit_indices,
    _expected_point_count,
    _initial_search_range,
    _stage2_edge_check_indices,
    stage12_baseline_params,
)
from src.core.optimizer_stage12_edge_v2 import (
    ClusterVerificationPlan,
    EdgeHit,
    EdgeVerificationPlan,
)


class _ArrayLoader:
    def __init__(self, frames):
        self._frames = [np.asarray(frame) for frame in frames]

    def total_frames(self):
        return len(self._frames)

    def get_frame(self, index):
        if 0 <= int(index) < len(self._frames):
            return self._frames[int(index)]
        return None


def _speckle(seed=20260812, shape=(112, 144)):
    rng = np.random.default_rng(seed)
    raw = rng.normal(127.0, 50.0, shape).astype(np.float32)
    image = cv2.GaussianBlur(raw, (0, 0), 1.2)
    return np.clip(image, 0, 255).astype(np.uint8)


def _shift(image, dx, dy):
    matrix = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        image, matrix, (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )


def _event_report(
    total, comparison, audit, *, seen=None, cancelled=False, truncated=False,
    feature_summaries=(),
):
    return EventSamplerReport(
        total_frame_count=int(total),
        all_frames_seen=int(total if seen is None else seen),
        input_invalid_count=0,
        comparison_frame_ids=tuple(int(value) for value in comparison),
        audit_frame_ids=tuple(int(value) for value in audit),
        comparison_reasons=(),
        audit_reasons=(),
        feature_summaries=tuple(feature_summaries),
        feature_sha256="test-feature-hash",
        comparison_truncated=bool(truncated),
        audit_truncated=bool(truncated),
        cancelled=bool(cancelled),
    )


def _feature_summary(
    name, maximum, *, finite_count=1, maximum_frame_index=1,
):
    return FeatureSummary(
        str(name), int(finite_count), 0.0, 0.0, 0.0, 0.0,
        float(maximum), maximum_frame_index,
    )


def test_stage12_subset_grid_contract():
    cfg = Stage12Config()
    assert cfg.subset_sizes() == tuple(range(7, 50, 2))
    assert cfg.motion_sample_count == 512
    assert cfg.low_response_audit_max_frames == 96
    assert cfg.event_screening_enabled is True
    assert cfg.event_comparison_frame_limit == 64
    assert cfg.event_audit_frame_limit == 96


def test_edge_confirmation_and_candidate_validity_use_one_zncc_threshold():
    with pytest.raises(ValueError, match="must be identical"):
        Stage12Config(
            min_valid_zncc=0.60,
            low_response_audit_min_zncc=0.61,
        )


def test_raw_edge_object_caps_require_positive_bounded_configuration():
    with pytest.raises(ValueError, match="global limit must cover"):
        Stage12Config(
            search_edge_max_raw_hits_per_candidate=128,
            search_edge_max_raw_hits_total=127,
        )
    with pytest.raises(ValueError, match="global limit must cover"):
        Stage12Config(
            search_edge_max_raw_hits_per_candidate=0,
            search_edge_max_raw_hits_total=128,
        )


def _all_edge_result(shape):
    rows, columns = (int(value) for value in shape)
    grid_y, grid_x = np.indices((rows, columns), dtype=np.float64)
    displacement = np.zeros((rows, columns, 2), dtype=np.float64)
    displacement[..., 0] = 9.0
    zeros = np.zeros((rows, columns), dtype=np.float64)
    return DICResult(
        displacement,
        np.full((rows, columns), 0.95, dtype=np.float64),
        zeros.copy(), zeros.copy(), zeros.copy(),
        grid_x + displacement[..., 0], grid_y,
    )


def _install_all_edge_engine(monkeypatch, result):
    class _FakeEngine:
        def __init__(self, _params):
            pass

        def set_reference_image(self, _reference, roi=None):
            del roi

        def process_frame(self, _image):
            return result

        def close(self):
            pass

    monkeypatch.setattr(optimizer_stage12_module, "DICEngine", _FakeEngine)


def _evaluate_all_edge_work(optimizer, subset, reference):
    state = optimizer_stage12_module.Stage12FrameState(
        frame_index=1,
        used_for_edge_check=True,
        reason="stress",
        texture_std=20.0,
        dynamic_range=200.0,
        used_for_valid_point_ratio=True,
    )
    return optimizer._evaluate_subset(
        int(subset), 9, 1, reference, {1: reference}, (state,))


def test_per_candidate_raw_edge_cap_precedes_point_object_materialisation(
    monkeypatch,
):
    result = _all_edge_result((200, 250))  # 50,000 reliable edge points.
    _install_all_edge_engine(monkeypatch, result)
    original_point_type = optimizer_stage12_module._ReliableBoundaryPoint
    constructed = []

    def counted_point(**values):
        constructed.append(1)
        return original_point_type(**values)

    monkeypatch.setattr(
        optimizer_stage12_module, "_ReliableBoundaryPoint", counted_point)
    cfg = Stage12Config(
        subset_min=7, subset_max=7, subset_step=2,
        search_edge_max_raw_hits_per_candidate=128,
        search_edge_max_raw_hits_total=256,
    )
    reference = np.zeros((300, 400), dtype=np.uint8)
    optimizer = Stage12Optimizer(_ArrayLoader((reference, reference)), None, cfg)

    work = _evaluate_all_edge_work(optimizer, 7, reference)

    assert work.raw_edge_hit_count == 50_000
    assert work.frame_raw_edge_counts == ((1, 50_000),)
    assert work.raw_edge_hit_overflowed is True
    assert work.raw_edge_hit_overflow_reason == "per_candidate_limit"
    assert sum(len(value) for value in work.frame_reliable_boundary_points) == 0
    # Count constructed point objects; check that the configured cap is reached.
    assert len(constructed) == cfg.search_edge_max_raw_hits_per_candidate

    first = optimizer._confirm_candidate_search_edges(
        (work,), 9, reference, {1: reference}, sweep_index=1)
    final = optimizer._confirm_candidate_search_edges(
        (work,), 9, reference, {1: reference}, sweep_index=2)
    first_row = first.candidates[0]
    final_row = final.candidates[0]
    assert first_row.action == "expand_search"
    assert final_row.action == "exclude_candidate"
    assert first_row.confirmation_status == "evidence_storage_limit_exceeded"
    assert first_row.raw_edge_hit_count == first.raw_edge_hit_count == 50_000
    assert first_row.stored_raw_edge_hit_count == 0
    assert first.stored_raw_edge_hit_count == 0
    assert first_row.raw_edge_hits == first.verification_records == ()
    assert first_row.clusters == () and first_row.scheduled_anchor_count == 0
    with pytest.raises(ValueError, match="exactly sweep 1 and sweep 2"):
        optimizer._confirm_candidate_search_edges(
            (work,), 9, reference, {1: reference}, sweep_index=3)


def test_global_raw_edge_cap_is_bounded_and_candidate_order_neutral(
    monkeypatch,
):
    result = _all_edge_result((100, 200))  # 20,000 points per candidate.
    _install_all_edge_engine(monkeypatch, result)
    original_point_type = optimizer_stage12_module._ReliableBoundaryPoint
    constructed = []

    def counted_point(**values):
        constructed.append(1)
        return original_point_type(**values)

    monkeypatch.setattr(
        optimizer_stage12_module, "_ReliableBoundaryPoint", counted_point)
    cfg = Stage12Config(
        subset_min=7, subset_max=9, subset_step=2,
        search_edge_max_raw_hits_per_candidate=25_000,
        search_edge_max_raw_hits_total=30_000,
    )
    reference = np.zeros((220, 320), dtype=np.uint8)
    optimizer = Stage12Optimizer(_ArrayLoader((reference, reference)), None, cfg)
    works = (
        _evaluate_all_edge_work(optimizer, 7, reference),
        _evaluate_all_edge_work(optimizer, 9, reference),
    )
    assert len(constructed) == cfg.search_edge_max_raw_hits_total
    assert sum(
        len(frame)
        for work in works
        for frame in work.frame_reliable_boundary_points
    ) == 20_000

    evidence = optimizer._confirm_candidate_search_edges(
        works, 9, reference, {1: reference}, sweep_index=1)
    rows = evidence.candidates
    assert evidence.raw_edge_hit_count == 40_000
    assert evidence.raw_edge_hit_storage_limit == 30_000
    assert evidence.raw_edge_hit_overflowed is True
    assert evidence.stored_raw_edge_hit_count == 0
    # Once the full sweep proves global overflow, both candidates are unsafe;
    # subset iteration order cannot allow the earlier candidate to look safe.
    assert all(row.action == "expand_search" for row in rows)
    assert all(row.raw_edge_hit_overflow_reason == "global_limit" for row in rows)
    assert all(row.raw_edge_hit_count == 20_000 for row in rows)
    assert all(row.raw_edge_hits == () and row.clusters == () for row in rows)
    assert sum(
        len(frame)
        for work in works
        for frame in work.frame_reliable_boundary_points
    ) == 0
    repeated = optimizer._confirm_candidate_search_edges(
        tuple(reversed(works)), 9, reference, {1: reference}, sweep_index=1)
    assert repeated.candidates == evidence.candidates
    assert repeated.raw_edge_hit_count == evidence.raw_edge_hit_count


def _selection_work(
    subset, boundary_fraction, *,
    confirmation_action="missing_only", confirmed_fraction=0.0,
):
    return optimizer_stage12_module._CandidateWork(
        subset_size=int(subset),
        valid_count=24,
        total_count=24,
        edge_frame_count=2,
        frame_reliable_boundary_fraction=(
            float(boundary_fraction), 0.0),
        frame_indices=(100, 200),
        frame_point_count=(12, 12),
        frame_reliable_boundary_points=((), ()),
        frame_confirmed_boundary_fraction=(
            float(confirmed_fraction), 0.0),
        boundary_confirmation_status=(
            "confirmed_range_shortfall"
            if confirmation_action != "missing_only"
            else "isolated_edge_points"
        ),
        boundary_confirmation_action=str(confirmation_action),
    )


def test_candidate_boundary_only_excludes_unresolved_sizes_from_selection():
    works = [
        _selection_work(
            7, 0.030,
            confirmation_action="exclude_candidate", confirmed_fraction=0.001),
        _selection_work(
            9, 0.017,
            confirmation_action="exclude_candidate", confirmed_fraction=0.001),
        _selection_work(11, 0.0),
        _selection_work(13, 0.0),
        _selection_work(15, 0.0),
    ]
    results = optimizer_stage12_module._finalize_candidates(works)
    by_subset = {item.subset_size: item for item in results}

    assert len(results) == 5
    assert [item.subset_size for item in results if not item.search_resolved] == [7, 9]
    assert by_subset[7].search_resolution_reason == (
        "confirmed_range_shortfall")
    assert by_subset[11].search_resolved is True
    assert by_subset[11].search_resolution_reason == "isolated_edge_points"


def test_isolated_raw_edge_rate_does_not_exclude_a_candidate():
    works = (
        _selection_work(7, 0.50),
        _selection_work(9, 0.00),
    )

    results = optimizer_stage12_module._finalize_candidates(works)

    assert results[0].search_resolved is True
    assert results[0].search_resolution_reason == "isolated_edge_points"
    assert results[1].search_resolved is True


def test_candidate_without_complete_edge_confirmation_is_unresolved():
    missing = dataclasses.replace(
        _selection_work(7, 0.0), frame_confirmed_boundary_fraction=None)
    short = dataclasses.replace(
        _selection_work(9, 0.0), frame_confirmed_boundary_fraction=(0.0,))
    unknown = dataclasses.replace(
        _selection_work(11, 0.0), boundary_confirmation_action="not_evaluated")

    results = optimizer_stage12_module._finalize_candidates(
        (missing, short, unknown))

    assert [item.search_resolved for item in results] == [False, False, False]
    assert [item.search_resolution_reason for item in results] == [
        "search_edge_confirmation_not_evaluated",
        "incomplete_reliable_edge_evidence",
        "search_edge_confirmation_not_evaluated",
    ]


def test_valid_point_ratio_keeps_every_expected_point_in_the_denominator():
    work = dataclasses.replace(_selection_work(7, 0.0), valid_count=18)

    result = optimizer_stage12_module._finalize_candidates((work,))[0]

    assert result.valid_point_count == 18
    assert result.total_point_count == 24
    assert result.valid_point_ratio == pytest.approx(0.75)


def test_roi_must_leave_a_margin_for_the_largest_subset():
    image = np.zeros((120, 160), dtype=np.uint8)
    cfg = Stage12Config(subset_min=9, subset_max=49)
    optimizer_stage12_module._check_roi_fits_subsets(image, (0, 0, 160, 120), cfg)
    optimizer_stage12_module._check_roi_fits_subsets(image, None, cfg)
    with pytest.raises(ValueError, match="too small"):
        optimizer_stage12_module._check_roi_fits_subsets(
            image, (0, 0, 52, 120), cfg)


def test_local_confirmation_time_cap_leaves_boundary_cluster_unverified(
    monkeypatch,
):
    reference = _speckle(seed=20261103)
    cfg = Stage12Config(subset_min=7, subset_max=9, subset_step=2)
    points = tuple(
        optimizer_stage12_module._ReliableBoundaryPoint(
            frame_index=100, row=0, column=column,
            x=70.0 + column, y=60.0, u=9.0, v=0.0,
            correlation=0.95,
        )
        for column in range(3)
    )
    first = dataclasses.replace(
        _selection_work(7, 0.25),
        frame_reliable_boundary_points=(points, ()),
        frame_point_count=(12, 12),
    )
    second = _selection_work(9, 0.0)

    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_forward_match_at_radius",
        lambda _reference, _target, centre, subset, radius, _cfg:
        optimizer_stage12_module._AuditTileMatch(
            int(centre[0]), int(centre[1]), int(subset),
            9.5, 0.0, 0.95, 0.80, 0.15, False, True, "",
        ),
    )
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_backward_closure_error",
        lambda *_args, **_kwargs: 0.0,
    )
    ticks = iter((0.0, 0.0, 31.0))
    monkeypatch.setattr(
        optimizer_stage12_module.time,
        "perf_counter",
        lambda: next(ticks),
    )

    evidence = Stage12Optimizer(
        _ArrayLoader([reference]), None, cfg,
    )._confirm_candidate_search_edges(
        (first, second), 9, reference, {100: reference}, sweep_index=1)

    by_subset = {item.subset_size: item for item in evidence.candidates}
    assert evidence.time_cap_reached is True
    assert evidence.incomplete_round_indices == (1,)
    assert by_subset[7].action == "expand_search"
    assert by_subset[7].confirmed_point_count == 0
    assert by_subset[7].unverified_cluster_count == 1
    assert by_subset[7].incomplete_round_indices == (1,)


def test_shared_corner_anchor_keeps_its_first_scheduled_round():
    corner = EdgeHit(
        subset_size=17,
        frame_index=100,
        grid_row=4,
        grid_col=5,
        reference_x_px=50.0,
        reference_y_px=40.0,
        u_px=9.0,
        v_px=9.0,
        zncc=0.95,
        edge_x=1,
        edge_y=1,
    )
    plan = EdgeVerificationPlan(
        clusters=(
            ClusterVerificationPlan(
                "vertical", 17, (corner,), False, 1,
                cluster_hit_count=1,
            ),
            ClusterVerificationPlan(
                "horizontal", 17, (corner,), False, 2,
                cluster_hit_count=1,
            ),
        ),
        scheduled_anchor_count=1,
        deferred_cluster_ids=(),
        count_cap_reached=False,
        round_count=2,
    )

    mapping = optimizer_stage12_module._first_scheduled_round_by_anchor(plan)

    assert mapping == {corner.key: 1}


def test_event_audit_inventory_cannot_be_silently_clipped_by_search_audit():
    with pytest.raises(ValueError, match="cover the event audit limit"):
        Stage12Config(
            event_screening_enabled=True,
            event_audit_frame_limit=96,
            low_response_audit_max_frames=32,
        )
    assert Stage12Config(
        event_screening_enabled=True,
        event_audit_frame_limit=96,
        low_response_audit_max_frames=0,
    ).low_response_audit_max_frames == 0


def test_weak_search_audit_is_bounded_time_spanning_and_deterministic():
    samples = tuple(
        MotionPairEstimate(
            0, index, 1.0e6 - index, -1.0e6 + index,
            0.001 * (index % 80), 20.0, False, "low_response",
        )
        for index in range(1, 9000)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 128, False,
        MotionQC(9000, 8999, 8999, 0, 0, 8999, 0, ()), samples,
    )
    candidates = tuple(range(1, 9000))
    first = _bounded_search_audit_indices(motion, candidates, 96)
    second = _bounded_search_audit_indices(motion, candidates, 96)
    assert first == second
    assert len(first) <= 96
    assert first[0] == 1 and first[-1] == 8999
    assert len({index // 1000 for index in first}) == 9

    # Weak phase dx/dy is never an ordering input.
    changed = dataclasses.replace(
        motion,
        samples=tuple(dataclasses.replace(item, dx=-item.dx, dy=-item.dy)
                      for item in samples),
    )
    assert _bounded_search_audit_indices(changed, candidates, 96) == first


def test_default_motion_scan_call_is_capped_for_9000_frames(monkeypatch):
    reference = _speckle(seed=20260902)
    captured = {}
    comparison_ids = tuple(range(64))
    audit_ids = tuple(range(96))

    def fake_motion(_loader, _roi, *, config, **_kwargs):
        captured["max_samples"] = int(config.max_samples)
        return MotionSearchRecommendation(
            FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 128, False,
            MotionQC(9000, 8999, 0, 0, 0, 0, 0, ()), (),
        )

    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion", fake_motion)
    monkeypatch.setattr(
        optimizer_stage12_module, "screen_recording_events",
        lambda *_args, **_kwargs: _event_report(
            9000, comparison_ids, audit_ids, truncated=True),
    )
    optimizer = Stage12Optimizer(_ArrayLoader([reference, reference]), None)
    # Simulate a 9000-frame recording without allocating 9000 images.
    optimizer._loader.total_frames = lambda: 9000
    optimizer._loader.get_frame = lambda index: reference
    def fake_audit(*_args, **kwargs):
        captured["audit_candidates"] = tuple(kwargs["additional_candidates"])
        return optimizer_stage12_module._LowResponseSearchAudit(
            candidate_count=95, scheduled_count=95, checked_count=95,
            trackable_count=95, coverage_complete=True,
            required_search_range=6)

    monkeypatch.setattr(
        optimizer_stage12_module, "_audit_low_response_search", fake_audit)
    evaluated_inventories = []

    def fake_evaluate(_self, subset, _search, _step, _reference,
                      _frames, states):
        inventory = tuple(state.frame_index for state in states)
        evaluated_inventories.append(inventory)
        edge_ids = tuple(
            int(state.frame_index)
            for state in states if state.used_for_edge_check)
        return optimizer_stage12_module._CandidateWork(
            subset_size=int(subset), valid_count=len(states),
            total_count=len(states), edge_frame_count=len(edge_ids),
            frame_reliable_boundary_fraction=tuple(0.0 for _ in edge_ids),
            frame_indices=edge_ids,
            frame_point_count=tuple(12 for _ in edge_ids),
            frame_reliable_boundary_points=tuple(() for _ in edge_ids))

    monkeypatch.setattr(Stage12Optimizer, "_evaluate_subset", fake_evaluate)
    # The substitute exists only in this process, not in worker processes.
    monkeypatch.setattr(
        optimizer_stage12_module.optimizer_parallel,
        "SUBSET_SWEEP_PROCESS_MIN_MATCHES", 10 ** 18)
    report = optimizer.run()
    assert captured["max_samples"] == 512
    assert report.subset_sweep_pass_count == 1
    assert report.event_screening.all_frames_seen == 9000
    assert len(evaluated_inventories) == 22
    assert len(set(evaluated_inventories)) == 1
    assert evaluated_inventories[0] == tuple(range(1, 64))
    assert sum(map(len, evaluated_inventories)) <= 64 * 22
    assert captured["audit_candidates"] == audit_ids
    assert len(captured["audit_candidates"]) <= 96
    assert report.search_range_unresolved is False


@pytest.mark.parametrize(
    ("seen", "event_cancelled"), ((7, True), (8, False)))
def test_incomplete_event_pass_never_produces_a_subset(
    monkeypatch, seen, event_cancelled,
):
    reference = _speckle(seed=20260903)
    total = 9
    monkeypatch.setattr(
        optimizer_stage12_module, "screen_recording_events",
        lambda *_args, **_kwargs: _event_report(
            total, (0, 2, 5), (0, 2, 5, 7), seen=seen,
            cancelled=event_cancelled),
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *_args, **_kwargs: MotionSearchRecommendation(
            FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 128, False,
            MotionQC(total, total - 1, 0, 0, 0, 0, 0, ()), ()),
    )
    monkeypatch.setattr(
        Stage12Optimizer, "_evaluate_subset",
        lambda *_args, **_kwargs: pytest.fail(
            "expensive subset sweep ran after an incomplete event pass"),
    )
    loader = _ArrayLoader([reference] * total)
    progress = []
    report = Stage12Optimizer(
        loader, None,
        progress_cb=lambda current, maximum:
        progress.append((current, maximum)),
    ).run()
    assert report.subset_results == ()
    assert report.subset_sweep_pass_count == 0
    assert report.cancelled is True
    assert not progress or progress[-1] != (10000, 10000)


def test_stage12_annotations_resolve_at_run_time():
    # Postponed annotations must name only imported objects, so that
    # typing.get_type_hints (used by documentation tools) does not fail.
    import inspect
    import typing

    unresolved = []
    for name, obj in vars(optimizer_stage12_module).items():
        if getattr(obj, "__module__", None) != optimizer_stage12_module.__name__:
            continue
        members = [obj]
        if inspect.isclass(obj):
            members.extend(
                member for member in vars(obj).values()
                if inspect.isfunction(member))
        for member in members:
            if not (inspect.isfunction(member) or inspect.isclass(member)):
                continue
            try:
                typing.get_type_hints(member)
            except NameError as exc:
                unresolved.append((name, str(exc)))
    assert unresolved == []


def test_low_phase_response_uniform_frame_remains_an_edge_check_challenge():
    samples = tuple(
        MotionPairEstimate(
            0, index, float(index), 0.0,
            0.01 if index == 5 else 0.9,
            20.0, index != 5,
            "low_response" if index == 5 else "",
        )
        for index in range(1, 10)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 9.0, 0.0, 12, 6, 12, 3, 24, False,
        MotionQC(10, 9, 9, 8, 0, 1, 0, ()), samples,
    )
    chosen = _stage2_edge_check_indices(10, 3, motion, 0)
    # Uniform indices over accepted+low-response images are 1, 5, 9.
    # Phase-correlation rejection alone must not erase the difficult middle.
    assert chosen == (1, 5, 9)


def test_low_response_frame_remains_stress_but_does_not_set_search_width():
    samples = tuple(
        MotionPairEstimate(
            0, index,
            80.0 if index == 5 else 0.1 * index,
            0.0,
            0.01 if index == 5 else 0.9,
            20.0, index != 5,
            "low_response" if index == 5 else "",
        )
        for index in range(1, 10)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.9, 0.0, 9, 6, 9, 8, 128, False,
        MotionQC(10, 9, 9, 8, 0, 1, 0, ()), samples,
    )
    chosen = _stage2_edge_check_indices(10, 2, motion, 3)
    assert 5 in chosen
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, Stage12Config()) == 9


def test_weak_phase_dx_dy_never_changes_stage2_frame_inventory():
    def motion_with(weak_dx):
        samples = tuple(
            MotionPairEstimate(
                0, index, weak_dx if index == 6 else 0.2 * index, 0.0,
                0.06 if index == 6 else 0.9, 20.0, True, "",
            )
            for index in range(1, 13)
        )
        return MotionSearchRecommendation(
            FIXED_REFERENCE, abs(weak_dx), 0.0, 24, 6, 24, 8, 24, True,
            MotionQC(13, 12, 12, 12, 0, 0, 0, ()), samples)

    first = _stage2_edge_check_indices(13, 4, motion_with(40.0), 6)
    second = _stage2_edge_check_indices(13, 4, motion_with(4000.0), 6)
    assert first == second
    assert 6 in first


def test_sparse_wide_audit_uses_images_not_weak_phase_displacements():
    reference = _speckle(seed=20260830, shape=(160, 220))
    frames = [reference, _shift(reference, 12.0, 0.0),
              _shift(reference, 2.0, 0.0)]
    samples = (
        MotionPairEstimate(0, 1, 10760.0, -3881.0, 0.01, 20.0,
                           False, "low_response"),
        MotionPairEstimate(0, 2, -999.0, 222.0, 0.06, 20.0, True, ""),
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 999.0, 222.0, 24, 24, 24, 8, 24, True,
        MotionQC(3, 2, 2, 1, 0, 1, 0, ()), samples)
    cfg = Stage12Config(
        max_search_range=24,
        low_response_audit_grid_rows=3,
        low_response_audit_grid_cols=4,
        low_response_audit_workers=2,
    )
    audit = optimizer_stage12_module._audit_low_response_search(
        _ArrayLoader(frames), reference, None, motion, cfg,
        cancel_cb=lambda: False)
    assert audit.coverage_complete is True
    assert audit.scheduled_count == audit.checked_count == 2
    assert audit.trackable_count == 2
    assert audit.edge_frame_count == 0
    assert 20 <= audit.required_search_range <= 22
    assert set(audit.stress_indices) == {1, 2}


def test_sparse_wide_audit_marks_two_size_edge_as_unresolved_evidence():
    reference = _speckle(seed=20260831, shape=(180, 240))
    target = _shift(reference, 24.0, 0.0)
    sample = MotionPairEstimate(
        0, 1, 9000.0, 0.0, 0.01, 20.0, False, "low_response")
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 24, False,
        MotionQC(2, 1, 1, 0, 0, 1, 0, ()), (sample,))
    cfg = Stage12Config(
        max_search_range=24,
        low_response_audit_grid_rows=3,
        low_response_audit_grid_cols=4,
        low_response_audit_workers=2,
    )
    audit = optimizer_stage12_module._audit_low_response_search(
        _ArrayLoader([reference, target]), reference, None, motion, cfg,
        cancel_cb=lambda: False)
    assert audit.coverage_complete is True
    assert audit.edge_frame_count == 1
    assert audit.required_search_range > cfg.max_search_range
    assert audit.stress_indices == (1,)


def test_sparse_wide_audit_one_edge_plus_agreeing_valid_size_is_unresolved(
    monkeypatch,
):
    reference = _speckle(seed=20260901, shape=(180, 240))
    sample = MotionPairEstimate(
        0, 1, 9000.0, 0.0, 0.01, 20.0, False, "low_response")
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 24, False,
        MotionQC(2, 1, 1, 0, 0, 1, 0, ()), (sample,))
    cfg = Stage12Config(
        max_search_range=24,
        low_response_audit_grid_rows=2,
        low_response_audit_grid_cols=2,
        low_response_audit_workers=1,
    )

    def fake_forward(_reference, _target, centre, subset, _cfg):
        x, y = centre
        if subset == 9:
            return optimizer_stage12_module._AuditTileMatch(
                x, y, subset, 23.0, 0.0, 0.95, 0.2, 0.75,
                True, False, "search_edge")
        if subset == 17:
            return optimizer_stage12_module._AuditTileMatch(
                x, y, subset, 22.0, 0.0, 0.94, 0.2, 0.74,
                False, True, "")
        return optimizer_stage12_module._AuditTileMatch(
            x, y, subset, 0.0, 0.0, 0.2, 0.19, 0.01,
            False, False, "low_zncc")

    monkeypatch.setattr(
        optimizer_stage12_module, "_audit_forward_match", fake_forward)
    monkeypatch.setattr(
        optimizer_stage12_module, "_audit_backward_closure",
        lambda *_args, **_kwargs: True)
    audit = optimizer_stage12_module._audit_low_response_search(
        _ArrayLoader([reference, reference]), reference, None, motion, cfg,
        cancel_cb=lambda: False)
    assert audit.coverage_complete is True
    assert audit.edge_frame_count == 1
    assert audit.required_search_range > cfg.max_search_range


def test_trusted_phase_stress_requirement_is_not_silently_clipped():
    samples = (
        MotionPairEstimate(
            0, 1, 200.0, 0.0, 0.20, 20.0, True, ""),
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 9, 6, 24, 8, 24, False,
        MotionQC(2, 1, 1, 1, 0, 0, 0, ()), samples,
    )
    cfg = Stage12Config(max_search_range=24)
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, cfg) == 208


def test_event_trusted_fixed_motion_merges_into_phase_stress_at_boundary():
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 24, False,
        MotionQC(3, 2, 0, 0, 0, 0, 0, ()), (),
    )
    cfg = Stage12Config(
        min_search_range=6, max_search_range=24,
        motion_safety_margin=8,
    )
    exact = _event_report(
        3, (0, 1, 2), (0, 1, 2),
        feature_summaries=(
            _feature_summary("trusted_fixed_motion", 16.0),),
    )
    above = _event_report(
        3, (0, 1, 2), (0, 1, 2),
        feature_summaries=(
            _feature_summary("trusted_fixed_motion", 16.0001),),
    )
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, cfg, exact) == cfg.max_search_range
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, cfg, above) == cfg.max_search_range + 1


@pytest.mark.parametrize(
    "summary",
    (
        _feature_summary("trusted_fixed_motion", float("nan")),
        _feature_summary("trusted_fixed_motion", float("inf")),
        # A zero finite count is how the event sampler reports recordings in
        # which every fixed phase estimate was below the trust threshold.
        _feature_summary(
            "trusted_fixed_motion", 1000.0, finite_count=0,
            maximum_frame_index=None),
        _feature_summary("fixed_phase_weakness", 1.0),
    ),
)
def test_event_nonfinite_or_weak_phase_summary_never_sets_search_width(summary):
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 24, False,
        MotionQC(3, 2, 0, 0, 0, 0, 0, ()), (),
    )
    cfg = Stage12Config(
        min_search_range=6, max_search_range=24,
        motion_safety_margin=8,
    )
    event = _event_report(
        3, (0, 1, 2), (0, 1, 2), feature_summaries=(summary,))
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, cfg, event) == cfg.min_search_range


def test_weak_event_phase_displacement_does_not_enter_required_width():
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.0, 0.0, 6, 6, 6, 8, 24, False,
        MotionQC(3, 2, 0, 0, 0, 2, 0, ()), (),
    )
    cfg = Stage12Config(
        min_search_range=6, max_search_range=24,
        motion_safety_margin=8,
    )
    event = _event_report(
        3, (0, 1, 2), (0, 1, 2),
        feature_summaries=(
            # Frame zero is the sole finite trusted value.  Arbitrarily large
            # dx/dy from weak target peaks do not enter this summary.
            _feature_summary(
                "trusted_fixed_motion", 0.0,
                finite_count=1, maximum_frame_index=0),
            _feature_summary("fixed_phase_weakness", 0.999),
        ),
    )
    assert optimizer_stage12_module._phase_stress_required_range(
        motion, cfg, event) == cfg.motion_safety_margin


def test_event_motion_above_search_cap_keeps_subset_results_and_flags_the_range(
    monkeypatch,
):
    reference = _speckle(seed=20260916)
    frames = [
        reference,
        _shift(reference, 0.4, 0.1),
        _shift(reference, 0.8, 0.2),
    ]
    event = _event_report(
        len(frames), (0, 1, 2), (0, 1, 2),
        feature_summaries=(
            _feature_summary("trusted_fixed_motion", 120.1),),
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.8, 0.2, 9, 6, 9, 8, 128, False,
        MotionQC(3, 2, 2, 2, 0, 0, 0, ()),
        (
            MotionPairEstimate(0, 1, 0.4, 0.1, 0.9, 20.0, True, ""),
            MotionPairEstimate(0, 2, 0.8, 0.2, 0.9, 20.0, True, ""),
        ),
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "screen_recording_events",
        lambda *_args, **_kwargs: event)
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *_args, **_kwargs: motion)
    monkeypatch.setattr(
        optimizer_stage12_module, "_audit_low_response_search",
        lambda *_args, **_kwargs: optimizer_stage12_module._LowResponseSearchAudit(
            candidate_count=2, scheduled_count=2, checked_count=2,
            trackable_count=2, required_search_range=6,
            coverage_complete=True),
    )

    evaluated = []

    def fake_evaluate(_self, subset, _search, _step, _reference,
                      _frames, states):
        evaluated.append(int(subset))
        edge_ids = tuple(
            int(state.frame_index)
            for state in states if state.used_for_edge_check)
        return optimizer_stage12_module._CandidateWork(
            subset_size=int(subset), valid_count=2, total_count=2,
            edge_frame_count=len(edge_ids),
            frame_reliable_boundary_fraction=tuple(0.0 for _ in edge_ids),
            frame_indices=edge_ids,
            frame_point_count=tuple(12 for _ in edge_ids),
            frame_reliable_boundary_points=tuple(() for _ in edge_ids),
        )

    monkeypatch.setattr(Stage12Optimizer, "_evaluate_subset", fake_evaluate)
    cfg = Stage12Config(
        subset_min=7, subset_max=49, subset_step=2,
        max_search_range=128,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()

    assert tuple(evaluated) == tuple(range(7, 50, 2))
    assert len(report.subset_results) == 22
    assert report.subset_sweep_pass_count == 1
    assert report.search_range_unresolved is True


def test_unverifiable_trusted_phase_stress_above_cap_flags_the_range(monkeypatch):
    reference = _speckle(seed=20260821)
    frames = [reference, _shift(reference, 0.4, 0.2), _shift(reference, 0.8, 0.4)]
    samples = tuple(
        MotionPairEstimate(
            0, index,
            200.0 if index == 1 else 0.4,
            0.0 if index == 1 else 0.2,
            0.20 if index == 1 else 0.95,
            20.0,
            True,
            "",
        )
        for index in range(1, 25)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 200.0, 0.2, 24, 6, 24, 8, 24, True,
        MotionQC(25, 24, 24, 24, 0, 0, 0, ()), samples,
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *args, **kwargs: motion,
    )
    cfg = Stage12Config(
        subset_min=11, subset_max=11, sample_frame_count=2,
        motion_extreme_frame_count=0,
        target_grid_points=40, min_search_range=6,
        max_search_range=24,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert report.motion_outlier_guard_applied is True
    assert report.search_range_unresolved is True


def test_motion_alias_cluster_only_changes_initial_search_window():
    samples = []
    for index in range(1, 399):
        if index <= 14:
            dx, dy, response = -96.0, 14.0, 0.06
        elif index == 15:
            dx, dy, response = -200.0, 58.0, 0.051
        else:
            dx, dy, response = 0.4, 0.3, 0.95
        samples.append(MotionPairEstimate(
            0, index, dx, dy, response, 20.0, True, ""))
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 200.0, 58.0, 128, 66, 128, 8, 128, True,
        MotionQC(399, 398, 398, 398, 0, 0, 0, ()), tuple(samples),
    )
    initial, guarded = _initial_search_range(motion, Stage12Config())
    assert initial == 9
    assert guarded is True
    # The suspicious large-shift records remain available for the DIC stress
    # inventory; the guard changes no raw measurement.
    assert max(abs(item.dx) for item in motion.samples) == 200.0


def test_clipped_phase_scan_does_not_block_when_dic_edges_are_clear(monkeypatch):
    # The low-response outlier must not inflate the initial search width.
    # Keep the clipped phase-scan report while checking that the candidate
    # edge checks resolve within the configured 24 px search limit.
    reference = _speckle(seed=20260817, shape=(384, 512))
    frames = [reference, _shift(reference, 0.4, 0.2), _shift(reference, 0.8, 0.4)]
    samples = tuple(
        MotionPairEstimate(
            0, index,
            -96.0 if index == 1 else 0.4,
            14.0 if index == 1 else 0.2,
            0.06 if index == 1 else 0.95,
            20.0, True, "",
        )
        for index in range(1, 25)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 96.0, 14.0, 104, 22, 24, 8, 24, True,
        MotionQC(25, 24, 24, 24, 0, 0, 0, ()), samples,
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *args, **kwargs: motion,
    )
    cfg = Stage12Config(
        subset_min=11, subset_max=13, sample_frame_count=2,
        motion_extreme_frame_count=0, target_grid_points=40,
        min_search_range=6, max_search_range=24,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), (140, 105, 220, 160), cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert report.motion.clipped_by_upper_bound is True
    assert report.motion_outlier_guard_applied is True
    assert report.search_first_pass_range < report.motion.search_range
    assert report.search_range_unresolved is False
    assert all(item.search_resolved for item in report.subset_results)


def test_robust_phase_body_at_upper_bound_remains_unresolved(monkeypatch):
    reference = _speckle(seed=20260820)
    frames = [reference, _shift(reference, 0.4, 0.2), _shift(reference, 0.8, 0.4)]
    samples = tuple(
        MotionPairEstimate(
            0, index, 25.0, 3.0, 0.9, 20.0, True, "")
        for index in range(1, 25)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 25.0, 3.0, 24, 11, 24, 8, 24, True,
        MotionQC(25, 24, 24, 24, 0, 0, 0, ()), samples,
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *args, **kwargs: motion,
    )
    cfg = Stage12Config(
        subset_min=11, subset_max=11, sample_frame_count=2,
        motion_extreme_frame_count=0,
        target_grid_points=40, max_search_range=24,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert report.motion_outlier_guard_applied is False
    assert report.search_range_unresolved is True


def test_stage12_baseline_resets_supplied_analysis_settings():
    original = DICParameters(
        method="OpticalFlow",
        subset_size=41,
        step_size=17,
        search_range=3,
        update_reference=True,
        global_motion_comp=True,
        adaptive_reference=True,
        subpixel_method="parabola",
        displacement_smoothing_sigma=2.5,
        strain_window=7,
        strain_source="icgn_affine",
        disp_reg_lambda=500.0,
        preprocess_blur_sigma=1.0,
        preprocess_clahe=True,
        preprocess_static_layer=True,
        use_gpu=True,
        extra={"strain_measure": "green_lagrange"},
    )
    # Supply alternate IC-GN values to check the baseline reset.
    # Deliberately invalid attributes must still restore the baseline parameters.
    original.icgn_fallback = "guarded_parabola"
    original.icgn_interp = "experimental_interp"
    params = stage12_baseline_params(
        original, subset_size=15, step_size=6, search_range=22)
    assert params.method == "TplMatch"
    assert (params.subset_size, params.step_size, params.search_range) == (15, 6, 22)
    assert params.subpixel_method == "gaussian"
    assert params.icgn_fallback == "nan"
    assert params.icgn_interp == "bspline5"
    assert params.update_reference is False
    assert params.global_motion_comp is False
    assert params.adaptive_reference is False
    assert params.displacement_smoothing_sigma == 0.0
    assert params.strain_window == 1
    assert params.strain_source == "grid"
    assert params.disp_reg_lambda == 0.0
    assert params.preprocess_blur_sigma == 0.0
    assert params.preprocess_clahe is False
    assert params.preprocess_static_layer is False
    assert params.use_gpu is False
    assert params.extra == {}


def test_low_correlation_points_stay_in_the_valid_point_denominator(monkeypatch):
    reference = _speckle()
    failed = _shift(reference, 1.0, 0.0)
    cfg = Stage12Config(
        subset_min=9, subset_max=9, sample_frame_count=2,
        motion_extreme_frame_count=0,
        target_grid_points=40, max_search_range=16,
    )
    original_process = optimizer_stage12_module.DICEngine.process_frame

    def low_correlation(self, image):
        result = original_process(self, image)
        result.correlation[:] = 0.1
        return result

    monkeypatch.setattr(
        optimizer_stage12_module.DICEngine, "process_frame", low_correlation)
    report = Stage12Optimizer(
        _ArrayLoader([reference, failed, failed]), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    item = report.subset_results[0]
    assert item.valid_point_count == 0
    assert item.total_point_count > 0
    assert item.valid_point_ratio == 0.0


def test_common_grid_roi_keeps_identical_point_inventory():
    image = np.zeros((160, 220), dtype=np.uint8)
    roi = (20, 30, 170, 100)
    inventories = []
    centres = []
    for subset in range(7, 50, 2):
        adjusted = _common_grid_roi(image, roi, subset, 49)
        inventories.append(_expected_point_count(image, adjusted, subset, 9))
        half = subset // 2
        centres.append((adjusted[0] + half, adjusted[1] + half))
    assert len(set(inventories)) == 1
    assert len(set(centres)) == 1


def test_zero_frame_is_excluded_from_edge_checks():
    reference = _speckle()
    cfg = Stage12Config()
    usable = _classify_frame_state(reference, _shift(reference, 1.0, 0.0), 1, None, cfg)
    shutter = _classify_frame_state(reference, np.zeros_like(reference), 2, None, cfg)
    assert usable.used_for_edge_check is True
    assert shutter.used_for_edge_check is False
    assert shutter.reason == "shutter_or_occlusion"


def test_stage12_input_qc_matches_event_finite_and_texture_rules():
    reference = _speckle(seed=20260913).astype(np.float32)
    nonfinite = reference.copy()
    nonfinite[20, 30] = np.nan
    cfg = Stage12Config(input_min_texture_std=4.0)
    state = _classify_frame_state(reference, nonfinite, 1, None, cfg)
    assert state.used_for_edge_check is False
    assert state.reason == "frame_nonfinite"

    low_texture = np.full_like(reference, 127.0)
    low_texture[::16, ::16] = 128.0
    state = _classify_frame_state(reference, low_texture, 2, None, cfg)
    assert state.used_for_edge_check is False
    assert state.reason == "shutter_or_occlusion"

    roi = (10, 10, 80, 60)
    outside_roi = reference.copy()
    outside_roi[0, 0] = np.inf
    state = _classify_frame_state(reference, outside_roi, 3, roi, cfg)
    assert state.used_for_edge_check is True
    assert state.reason == "usable"


@pytest.mark.slow
def test_shape_mismatch_stays_in_denominator_but_is_never_submitted_to_dic(
    monkeypatch,
):
    reference = _speckle(seed=20260914)
    mismatch = reference[:-7, :]
    frames = [
        reference,
        mismatch,
        _shift(reference, 0.4, 0.1),
        _shift(reference, 0.8, 0.2),
    ]
    cfg = Stage12Config(
        subset_min=11, subset_max=11,
        sample_frame_count=4,
        motion_sample_count=4,
        event_comparison_frame_limit=4,
        event_audit_frame_limit=4,
        low_response_audit_max_frames=4,
        target_grid_points=45,
        max_search_range=16,
    )
    seen_shapes = []
    original_process = optimizer_stage12_module.DICEngine.process_frame

    def record_shape(self, image):
        seen_shapes.append(tuple(np.asarray(image).shape))
        return original_process(self, image)

    monkeypatch.setattr(
        optimizer_stage12_module.DICEngine, "process_frame", record_shape)
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()

    mismatch_state = next(
        state for state in report.sampled_frames if state.frame_index == 1)
    assert mismatch_state.reason == "frame_shape_mismatch"
    assert mismatch_state.used_for_valid_point_ratio is True
    assert mismatch.shape not in seen_shapes
    assert all(item.valid_point_ratio <= (2.0 / 3.0) + 1.0e-12
               for item in report.subset_results)


@pytest.mark.slow
def test_stage12_zero_frame_lowers_valid_ratio():
    reference = _speckle()
    moving = [_shift(reference, 0.45 * index, 0.15 * index) for index in range(1, 6)]
    shutter = np.zeros_like(reference)
    cfg = Stage12Config(
        subset_min=9,
        subset_max=15,
        subset_step=2,
        sample_frame_count=5,
        motion_extreme_frame_count=0,
        motion_sample_count=0,
        target_grid_points=80,
        max_search_range=24,
    )
    clean = Stage12Optimizer(
        _ArrayLoader([reference, *moving]), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    with_shutter = Stage12Optimizer(
        _ArrayLoader([reference, *moving, shutter]), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert tuple(item.subset_size for item in clean.subset_results) == (9, 11, 13, 15)
    assert tuple(item.subset_size for item in with_shutter.subset_results) == (
        9, 11, 13, 15)
    clean_valid = {item.subset_size: item.valid_point_ratio for item in clean.subset_results}
    shutter_valid = {
        item.subset_size: item.valid_point_ratio for item in with_shutter.subset_results}
    assert all(shutter_valid[key] < clean_valid[key] for key in clean_valid)


@pytest.mark.slow
def test_zero_frame_interval_lowers_uniform_coverage():
    reference = _speckle(seed=20260813)
    moving = [_shift(reference, 0.35 * index, 0.10 * index)
              for index in range(1, 21)]
    shutters = [np.zeros_like(reference) for _ in range(20)]
    cfg = Stage12Config(
        subset_min=9, subset_max=13, subset_step=2,
        sample_frame_count=5, motion_extreme_frame_count=2,
        target_grid_points=60, max_search_range=24,
        # Disable event screening to sample edge-check and coverage frames
        # separately.
        event_screening_enabled=False,
    )
    clean = Stage12Optimizer(
        _ArrayLoader([reference, *moving]), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    with_shutter = Stage12Optimizer(
        _ArrayLoader([reference, *moving, *shutters]), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert all(
        after.valid_point_ratio < before.valid_point_ratio
        for before, after in zip(clean.subset_results, with_shutter.subset_results)
    )
    coverage_states = [
        state for state in with_shutter.sampled_frames
        if state.used_for_valid_point_ratio
    ]
    assert len(coverage_states) == cfg.sample_frame_count
    assert sum(state.reason == "shutter_or_occlusion"
               for state in coverage_states) >= 2


@pytest.mark.slow
def test_usable_coverage_only_frames_are_actually_analysed():
    reference = _speckle(seed=20260814)
    frames = [reference] + [
        _shift(
            reference,
            0.08 * index + (1.5 if index == 13 else 0.0),
            0.03 * index,
        )
        for index in range(1, 31)
    ]
    cfg = Stage12Config(
        subset_min=11, subset_max=11,
        sample_frame_count=7, motion_extreme_frame_count=1,
        target_grid_points=50, max_search_range=16,
        # Disable event screening to allow a separate coverage inventory.
        event_screening_enabled=False,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    # Check the usable coverage frames that were not selected for edge checks.
    coverage_only = [
        state for state in report.sampled_frames
        if state.used_for_valid_point_ratio
        and not state.used_for_edge_check
    ]
    assert coverage_only
    assert all(state.reason == "usable" for state in coverage_only)
    assert report.subset_results[0].valid_point_ratio > 0.95


@pytest.mark.slow
def test_stage12_is_numerically_deterministic_with_parallel_subset_jobs():
    reference = _speckle(seed=20260815, shape=(96, 128))
    frames = [reference] + [
        _shift(reference, 0.30 * index, -0.15 * index)
        for index in range(1, 8)
    ]
    cfg = Stage12Config(
        subset_min=9, subset_max=13, sample_frame_count=4,
        motion_extreme_frame_count=2, target_grid_points=45,
        max_search_range=20,
    )

    def run_once():
        return Stage12Optimizer(
            _ArrayLoader(frames), None, cfg,
            base_params=DICParameters(n_workers=2),
        ).run()

    first, second = run_once(), run_once()
    assert [item.valid_point_count for item in first.subset_results] == [
        item.valid_point_count for item in second.subset_results
    ]
    assert first.search_range == second.search_range


@pytest.mark.slow
def test_low_correlation_edge_is_not_credible_search_boundary(monkeypatch):
    reference = _speckle(seed=20260816)
    frames = [reference, _shift(reference, 1.0, 0.0), _shift(reference, 2.0, 0.0)]
    cfg = Stage12Config(
        subset_min=9, subset_max=11, sample_frame_count=2,
        motion_extreme_frame_count=0, target_grid_points=40,
        min_search_range=6, max_search_range=24,
    )
    original_process = optimizer_stage12_module.DICEngine.process_frame

    def low_correlation_edge(self, image):
        result = original_process(self, image)
        result.u[:] = float(self.params.search_range)
        result.v[:] = 0.0
        result.correlation[:] = 0.1
        return result

    monkeypatch.setattr(
        optimizer_stage12_module.DICEngine, "process_frame",
        low_correlation_edge,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert report.subset_sweep_pass_count == 1
    assert report.search_range < cfg.max_search_range
    # The edge itself is not credible motion evidence, but uniformly poor
    # correlation still leaves no valid points.
    assert all(item.search_resolved for item in report.subset_results)
    assert all(item.valid_point_count == 0 for item in report.subset_results)


@pytest.mark.slow
def test_ambiguous_small_subset_edge_does_not_inflate_common_search(monkeypatch):
    reference = _speckle(seed=20260818)
    frames = [reference] + [
        _shift(reference, 0.35 * index, 0.15 * index)
        for index in range(1, 5)
    ]
    cfg = Stage12Config(
        subset_min=7, subset_max=27, subset_step=20,
        sample_frame_count=3, motion_extreme_frame_count=0,
        target_grid_points=50, max_search_range=32,
    )
    original_process = optimizer_stage12_module.DICEngine.process_frame

    def small_subset_edge(self, image):
        result = original_process(self, image)
        if int(self.params.subset_size) == 7:
            result.u[:] = float(self.params.search_range)
            result.correlation[:] = 0.1
        return result

    monkeypatch.setattr(
        optimizer_stage12_module.DICEngine, "process_frame",
        small_subset_edge,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    assert report.subset_sweep_pass_count == 1
    assert all(item.search_resolved for item in report.subset_results)
    by_subset = {item.subset_size: item for item in report.subset_results}
    assert by_subset[7].valid_point_ratio == 0.0
    assert by_subset[27].valid_point_ratio > 0.95


@pytest.mark.slow
def test_two_small_high_correlation_edges_only_exclude_those_candidates(monkeypatch):
    reference = _speckle(seed=20260821)
    frames = [reference] + [
        _shift(reference, 0.35 * index, 0.15 * index)
        for index in range(1, 5)
    ]
    cfg = Stage12Config(
        subset_min=7, subset_max=27, subset_step=2,
        sample_frame_count=3, motion_extreme_frame_count=0,
        target_grid_points=50, max_search_range=20,
    )
    original_process = optimizer_stage12_module.DICEngine.process_frame

    def local_small_edge(self, image):
        result = original_process(self, image)
        if int(self.params.subset_size) in {7, 9}:
            result.u[:] = float(self.params.search_range)
            result.correlation[:] = 0.95
        return result

    monkeypatch.setattr(
        optimizer_stage12_module.DICEngine, "process_frame",
        local_small_edge,
    )
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        base_params=DICParameters(n_workers=1),
    ).run()
    # The local recheck uses the real image matcher. In this fixture, injected
    # edge points in the two small candidates remain unverified after one wider
    # sweep, so only those candidates are excluded.
    assert report.subset_sweep_pass_count == 2
    assert report.search_range < cfg.max_search_range
    by_subset = {item.subset_size: item for item in report.subset_results}
    assert by_subset[7].search_resolved is False
    assert by_subset[9].search_resolved is False
    assert by_subset[7].search_resolution_reason == (
        "confirmation_budget_exceeded")
    assert by_subset[9].search_resolution_reason == (
        "confirmation_budget_exceeded")
    assert all(
        by_subset[subset].search_resolved for subset in range(11, 28, 2))
    final_pass = {
        item.subset_size: item
        for item in report.search_edge_passes[-1].candidates
    }
    assert final_pass[7].observed_point_count > 0
    assert final_pass[7].confirmed_point_count == 0


def test_unavailable_edge_anchor_is_saved_as_unverified_record():
    reference = _speckle(seed=20260813)
    cfg = Stage12Config(subset_min=15, subset_max=19, subset_step=2)
    frame_indices = (100, 200)
    base = tuple(
        dataclasses.replace(
            _selection_work(subset, 0.0),
            frame_indices=frame_indices,
            frame_point_count=(2000, 2000),
            frame_reliable_boundary_fraction=(0.0, 0.0),
            frame_reliable_boundary_points=((), ()),
        )
        for subset in cfg.subset_sizes()
    )
    points = tuple(
        optimizer_stage12_module._ReliableBoundaryPoint(
            frame_index=100,
            row=0,
            column=column,
            x=60.0 + column,
            y=50.0,
            u=30.0,
            v=0.0,
            correlation=0.95,
        )
        for column in range(3)
    )
    works = tuple(
        dataclasses.replace(
            work,
            frame_reliable_boundary_fraction=(3.0 / 2000.0, 0.0),
            frame_reliable_boundary_points=(points, ()),
        ) if int(work.subset_size) == 17 else work
        for work in base
    )
    optimizer = Stage12Optimizer(
        _ArrayLoader([reference]), None, cfg,
        base_params=DICParameters(n_workers=1),
    )

    evidence = optimizer._confirm_candidate_search_edges(
        works, 30, reference, {}, sweep_index=1)
    candidate = next(
        item for item in evidence.candidates if item.subset_size == 17)
    records = tuple(
        item for item in evidence.verification_records
        if item.key.subset_size == 17)

    assert len(candidate.raw_edge_hits) == 3
    assert candidate.action == "expand_search"
    assert candidate.confirmation_status == "confirmation_budget_exceeded"
    assert len(records) == candidate.scheduled_anchor_count == 3
    assert all(not item.completed and not item.input_valid for item in records)
    assert all(item.failure_reason == "confirmation_unavailable" for item in records)
    assert all(
        tuple(adjacent.subset_size for adjacent in item.adjacent) == (15, 19)
        for item in records
    )


def test_edge_anchor_at_search_ceiling_excludes_candidate(monkeypatch):
    # At max_search_range no wider radius is admissible, so no local match is
    # made: the anchors stay unrecorded (unverified) and the candidate is
    # excluded instead of failing on a record with an unchanged range.
    reference = _speckle(seed=20260813)
    cfg = Stage12Config(
        subset_min=15, subset_max=19, subset_step=2, max_search_range=30)
    frame_indices = (100, 200)
    points = tuple(
        optimizer_stage12_module._ReliableBoundaryPoint(
            frame_index=100,
            row=0,
            column=column,
            x=60.0 + column,
            y=50.0,
            u=30.0,
            v=0.0,
            correlation=0.95,
        )
        for column in range(3)
    )

    def _works():
        return tuple(
            dataclasses.replace(
                _selection_work(subset, 0.0),
                frame_indices=frame_indices,
                frame_point_count=(2000, 2000),
                frame_reliable_boundary_fraction=(
                    (3.0 / 2000.0, 0.0) if subset == 17 else (0.0, 0.0)),
                frame_reliable_boundary_points=(
                    (points, ()) if subset == 17 else ((), ())),
            )
            for subset in cfg.subset_sizes()
        )

    optimizer = Stage12Optimizer(
        _ArrayLoader([reference]), None, cfg,
        base_params=DICParameters(n_workers=1),
    )
    decisions = []
    decide = edge_v2_module.decide_candidate_edge_state

    def _recording_decide(evidence, **kwargs):
        decision = decide(evidence, **kwargs)
        decisions.append(decision)
        return decision

    monkeypatch.setattr(
        edge_v2_module, "decide_candidate_edge_state", _recording_decide)

    for sweep_index, reason in (
        (1, "unverified_coherent_evidence_without_expansion"),
        (2, "unverified_coherent_evidence_after_final_allowed_sweep"),
    ):
        decisions.clear()
        evidence = optimizer._confirm_candidate_search_edges(
            _works(), 30, reference, {}, sweep_index=sweep_index)
        candidate = next(
            item for item in evidence.candidates if item.subset_size == 17)
        decision = next(item for item in decisions if item.subset_size == 17)

        assert len(candidate.raw_edge_hits) == 3
        assert candidate.action == "exclude_candidate"
        assert candidate.confirmation_status == "confirmation_budget_exceeded"
        assert decision.reason == reason
        assert evidence.verification_records == ()


def test_low_texture_edge_recheck_is_never_marked_completed(monkeypatch):
    reference = _speckle(seed=20260814)
    cfg = Stage12Config(subset_min=15, subset_max=19, subset_step=2)
    frame_indices = (100, 200)
    base = tuple(
        dataclasses.replace(
            _selection_work(subset, 0.0),
            frame_indices=frame_indices,
            frame_point_count=(2000, 2000),
            frame_reliable_boundary_fraction=(0.0, 0.0),
            frame_reliable_boundary_points=((), ()),
        )
        for subset in cfg.subset_sizes()
    )
    points = tuple(
        optimizer_stage12_module._ReliableBoundaryPoint(
            frame_index=100, row=0, column=column,
            x=60.0 + column, y=50.0, u=30.0, v=0.0,
            correlation=0.95,
        )
        for column in range(3)
    )
    works = tuple(
        dataclasses.replace(
            work,
            frame_reliable_boundary_fraction=(3.0 / 2000.0, 0.0),
            frame_reliable_boundary_points=(points, ()),
        ) if int(work.subset_size) == 17 else work
        for work in base
    )
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_forward_match_at_radius",
        lambda _reference, _target, centre, subset, _radius, _cfg:
        optimizer_stage12_module._AuditTileMatch(
            int(centre[0]), int(centre[1]), int(subset),
            float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan"), False, False, "low_texture",
        ),
    )
    closure_calls = []
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_backward_closure_error",
        lambda *_args, **_kwargs: closure_calls.append(1) or 0.0,
    )

    evidence = Stage12Optimizer(
        _ArrayLoader((reference,)), None, cfg,
    )._confirm_candidate_search_edges(
        works, 30, reference, {100: reference}, sweep_index=1)
    records = tuple(
        record for record in evidence.verification_records
        if int(record.key.subset_size) == 17)
    candidate = next(
        row for row in evidence.candidates if int(row.subset_size) == 17)

    assert records
    assert all(not record.completed for record in records)
    assert all(record.input_valid for record in records)
    assert all(record.failure_reason == "low_texture" for record in records)
    assert closure_calls == []
    assert candidate.action == "expand_search"
    assert candidate.confirmation_status == "confirmation_budget_exceeded"


@pytest.mark.parametrize(
    ("subset_step", "expected_sizes", "target", "expected_neighbours"),
    (
        (2, (7, 9, 11, 13, 15, 17, 19, 21), 15, (13, 17)),
        # subset_sizes() rounds even values up, so odd steps give spacings
        # that differ from the step itself.
        (1, (7, 9, 11, 13, 15, 17, 19, 21), 15, (13, 17)),
        (3, (7, 11, 13, 17, 19), 13, (11, 17)),
        (5, (7, 13, 17), 13, (7, 17)),
        (3, (7, 11, 13, 17, 19), 7, (11,)),
    ),
)
def test_edge_recheck_uses_neighbours_from_the_candidate_list(
    monkeypatch, subset_step, expected_sizes, target, expected_neighbours,
):
    reference = _speckle(seed=20261103)
    cfg = Stage12Config(
        subset_min=7, subset_max=21, subset_step=subset_step)
    assert cfg.subset_sizes() == expected_sizes
    points = tuple(
        optimizer_stage12_module._ReliableBoundaryPoint(
            frame_index=100, row=0, column=column,
            x=70.0 + column, y=60.0, u=9.0, v=0.0,
            correlation=0.95,
        )
        for column in range(3)
    )
    works = tuple(
        dataclasses.replace(
            _selection_work(subset, 0.25),
            frame_reliable_boundary_points=(points, ()),
        ) if subset == target
        else _selection_work(subset, 0.0)
        for subset in cfg.subset_sizes()
    )
    # Every wider-window match lands beyond the current 9 px search range
    # with a clear peak, at the candidate and at each neighbouring size.
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_forward_match_at_radius",
        lambda _reference, _target, centre, subset, _radius, _cfg:
        optimizer_stage12_module._AuditTileMatch(
            int(centre[0]), int(centre[1]), int(subset),
            9.5, 0.0, 0.95, 0.80, 0.15, False, True, "",
        ),
    )
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_backward_closure_error",
        lambda *_args, **_kwargs: 0.0,
    )

    evidence = Stage12Optimizer(
        _ArrayLoader([reference]), None, cfg,
    )._confirm_candidate_search_edges(
        works, 9, reference, {100: reference}, sweep_index=1)

    by_subset = {item.subset_size: item for item in evidence.candidates}
    records = tuple(
        record for record in evidence.verification_records
        if int(record.key.subset_size) == target)
    assert len(records) == 3
    assert all(
        tuple(adjacent.subset_size for adjacent in record.adjacent)
        == expected_neighbours
        for record in records
    )
    assert by_subset[target].action == "expand_search"
    assert by_subset[target].confirmation_status == "confirmed_range_shortfall"
    assert by_subset[target].confirmed_cluster_count == 1
    assert all(
        row.action == "missing_only"
        for subset, row in by_subset.items() if subset != target
    )


def _run_mocked_edge_sweeps(
    monkeypatch, *,
    second_pass_edge: bool = False,
    cancel_during_second: bool = False,
    cancel_after_sweeps: bool = False,
):
    reference = _speckle(seed=20261001)
    frames = [reference] + [
        _shift(reference, 0.2 * index, 0.1 * index)
        for index in range(1, 5)
    ]
    cfg = Stage12Config(
        subset_min=7, subset_max=49, subset_step=2,
        sample_frame_count=4, motion_extreme_frame_count=0,
        motion_sample_count=4, low_response_audit_max_frames=4,
        event_screening_enabled=False,
        target_grid_points=40,
        min_search_range=6, max_search_range=32,
    )
    motion_samples = tuple(
        MotionPairEstimate(
            0, index, 0.2 * index, 0.1 * index,
            0.9, 20.0, True, "accepted",
        )
        for index in range(1, 5)
    )
    motion = MotionSearchRecommendation(
        FIXED_REFERENCE, 0.8, 0.4, 9, 9, 9, 8, 32, False,
        MotionQC(5, 4, 4, 4, 0, 0, 0, ()), motion_samples,
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "scan_loader_motion",
        lambda *_args, **_kwargs: motion,
    )
    monkeypatch.setattr(
        optimizer_stage12_module, "_audit_low_response_search",
        lambda *_args, **_kwargs:
        optimizer_stage12_module._LowResponseSearchAudit(
            candidate_count=0, scheduled_count=0, checked_count=0,
            coverage_complete=True, required_search_range=6,
        ),
    )

    sweep_calls = []
    cancel_state = {"requested": False}

    def fake_evaluate(_self, subset, search, _step, _reference,
                      _loaded_frames, states):
        sweep_calls.append((int(subset), int(search)))
        edge_ids = tuple(
            int(state.frame_index)
            for state in states if state.used_for_edge_check)
        is_second_pass = int(search) > 9
        edge_present = bool(not is_second_pass or second_pass_edge)
        reliable = tuple(
            0.0015
            if (
                edge_present and int(subset) in {15, 17}
                and position == 0
            ) else 0.0
            for position, _frame_index in enumerate(edge_ids)
        )
        boundary_points = tuple(
            tuple(
                optimizer_stage12_module._ReliableBoundaryPoint(
                    frame_index=int(frame_index),
                    row=0,
                    column=column,
                    x=60.0 + column,
                    y=50.0,
                    u=float(search),
                    v=0.0,
                    correlation=0.95,
                )
                for column in range(3)
            )
            if (
                edge_present and int(subset) in {15, 17}
                and position == 0
            ) else ()
            for position, frame_index in enumerate(edge_ids)
        )
        work = optimizer_stage12_module._CandidateWork(
            subset_size=int(subset),
            # The second pass reports a different count so a test can show
            # which sweep the final result came from.
            valid_count=(11 if is_second_pass else 12) * len(states),
            total_count=12 * len(states),
            edge_frame_count=len(edge_ids),
            frame_reliable_boundary_fraction=reliable,
            frame_indices=edge_ids,
            # Three confirmed points among 2,000 are 0.15%; check that a
            # confirmed cluster triggers the sweep however small its rate.
            frame_point_count=tuple(2000 for _ in edge_ids),
            frame_reliable_boundary_points=boundary_points,
        )
        if (
            cancel_during_second and is_second_pass
            and sum(call_search > 9 for _subset, call_search in sweep_calls)
            >= 2
        ):
            cancel_state["requested"] = True
        if (
            cancel_after_sweeps and is_second_pass
            and int(subset) == int(cfg.subset_max)
        ):
            cancel_state["requested"] = True
        return work

    def fake_local_match(
        _reference, _target, centre, subset_size, search_radius, _cfg,
    ):
        x, y = (int(value) for value in centre)
        return optimizer_stage12_module._AuditTileMatch(
            x=x,
            y=y,
            subset_size=int(subset_size),
            u=float(int(search_radius) - 9),
            v=0.0,
            zncc=0.95,
            second_zncc=0.80,
            peak_gap=0.15,
            peak_on_edge=False,
            valid=True,
            reason="ok",
        )

    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_forward_match_at_radius",
        fake_local_match,
    )
    monkeypatch.setattr(
        optimizer_stage12_module,
        "_audit_backward_closure_error",
        lambda *_args, **_kwargs: 0.0,
    )
    monkeypatch.setattr(Stage12Optimizer, "_evaluate_subset", fake_evaluate)
    progress = []
    report = Stage12Optimizer(
        _ArrayLoader(frames), None, cfg,
        progress_cb=lambda current, total: progress.append((current, total)),
        cancel_cb=lambda: bool(cancel_state["requested"]),
        base_params=DICParameters(n_workers=1),
    ).run()
    return report, cfg, sweep_calls, progress


def test_confirmed_edge_runs_exactly_one_second_sweep_for_all_subsets(
    monkeypatch,
):
    report, cfg, sweep_calls, progress = _run_mocked_edge_sweeps(monkeypatch)
    assert len(sweep_calls) == 2 * len(cfg.subset_sizes()) == 44
    assert tuple(call[0] for call in sweep_calls[:22]) == cfg.subset_sizes()
    assert tuple(call[0] for call in sweep_calls[22:]) == cfg.subset_sizes()
    assert len({call[1] for call in sweep_calls[:22]}) == 1
    assert len({call[1] for call in sweep_calls[22:]}) == 1
    first_range = sweep_calls[0][1]
    second_range = sweep_calls[22][1]
    assert first_range < second_range == report.search_range
    assert report.subset_sweep_pass_count == 2
    assert report.search_first_pass_range == first_range
    first_edge_by_subset = {
        item.subset_size: item for item in report.search_edge_passes[0].candidates
    }
    assert first_edge_by_subset[15].confirmed_max_fraction == pytest.approx(
        3.0 / 2000.0)
    assert first_edge_by_subset[15].action == "expand_search"
    assert first_edge_by_subset[15].frame_raw_edge_counts[0][1] == 3
    assert first_edge_by_subset[15].frame_confirmed_edge_counts[0][1] == 3
    assert len(first_edge_by_subset[15].clusters) == 1
    cluster = first_edge_by_subset[15].clusters[0]
    assert cluster.round_index == 1
    assert len(cluster.required_point_keys) == 3
    assert cluster.confirmed_point_keys == cluster.required_point_keys
    assert cluster.rejected_point_keys == ()
    assert cluster.unverified_point_keys == ()
    records_by_key = {
        item.key: item for item in report.search_edge_passes[0].verification_records
        if int(item.key.subset_size) == 15
    }
    assert set(records_by_key) == {
        hit.key for hit in cluster.required_hits
    }
    assert all(record.best_zncc == pytest.approx(0.95)
               for record in records_by_key.values())
    # The final counts come from the second sweep, not the first.
    assert tuple(item.subset_size for item in report.subset_results) == (
        7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27,
        29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49)
    assert all(
        item.valid_point_ratio == pytest.approx(11.0 / 12.0)
        for item in report.subset_results)
    assert all(item.search_resolved for item in report.subset_results)
    assert report.cancelled is False
    assert progress[-1] == (10000, 10000)
    assert all(
        current <= following
        for (current, _), (following, _) in zip(progress, progress[1:])
    )


def test_second_sweep_edge_excludes_only_affected_candidates_without_third_sweep(
    monkeypatch,
):
    report, cfg, sweep_calls, progress = _run_mocked_edge_sweeps(
        monkeypatch, second_pass_edge=True)
    assert len(sweep_calls) == 2 * len(cfg.subset_sizes()) == 44
    assert report.subset_sweep_pass_count == 2
    assert tuple(
        item.subset_size for item in report.subset_results
        if not item.search_resolved) == (15, 17)
    assert report.cancelled is False
    assert progress[-1] == (10000, 10000)


def test_cancel_during_second_sweep_does_not_emit_completion(monkeypatch):
    report, cfg, sweep_calls, progress = _run_mocked_edge_sweeps(
        monkeypatch, cancel_during_second=True)
    assert len(cfg.subset_sizes()) < len(sweep_calls) < 2 * len(
        cfg.subset_sizes())
    assert report.cancelled is True
    assert progress[-1] != (10000, 10000)


def test_cancel_after_the_last_sweep_does_not_emit_completion(monkeypatch):
    report, cfg, sweep_calls, progress = _run_mocked_edge_sweeps(
        monkeypatch, cancel_after_sweeps=True)
    assert len(sweep_calls) == 2 * len(cfg.subset_sizes())
    assert report.cancelled is True
    assert report.subset_results == ()
    assert progress[-1] != (10000, 10000)


def test_second_sweep_decision_is_deterministic(monkeypatch):
    first = _run_mocked_edge_sweeps(monkeypatch, second_pass_edge=True)[0]
    second = _run_mocked_edge_sweeps(monkeypatch, second_pass_edge=True)[0]
    assert first.search_range == second.search_range
    assert first.subset_results == second.subset_results


def test_stage12_baseline_interpolation_is_bspline5():
    params = stage12_baseline_params(
        DICParameters(), subset_size=21, step_size=10, search_range=30)
    assert params.icgn_interp == "bspline5"
    assert params.subpixel_method == "gaussian"
