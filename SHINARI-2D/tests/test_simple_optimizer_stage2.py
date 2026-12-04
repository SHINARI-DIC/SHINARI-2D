from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import src.core.simple_optimizer_stage2 as stage2_module
from src.core.optimizer_stage2_full_recording import (
    ValidPointCandidate,
    select_valid_point_plateau,
)
from src.core.optimizer_survey import PairSurveyEvidence, TileMatchEvidence
from src.core.simple_optimizer_stage2 import (
    Stage2NoRecommendationResult,
    Stage2SimpleOptimizationCancelled,
    Stage2SimpleOptimizationError,
    Stage2SimpleOptimizationResult,
    build_stage2_no_recommendation_result,
    load_stage2_comparison_result,
    run_stage2_full_recording,
    stage12_candidate_evidence,
)


def _preliminary_report(
    rows,
    *,
    search_range: int = 12,
    comparison_step_size: int = 5,
    preliminary_seconds: float = 4.25,
):
    subset_results = tuple(
        SimpleNamespace(
            subset_size=int(subset),
            valid_point_count=int(valid),
            total_point_count=int(total),
            valid_point_ratio=float(valid / total),
            search_resolved=bool(resolved),
            search_resolution_reason=(
                "within_reliable_edge_limit" if resolved else "unresolved"
            ),
        )
        for subset, valid, total, resolved in rows
    )
    return SimpleNamespace(
        cancelled=False,
        subset_results=subset_results,
        comparison_step_size=int(comparison_step_size),
        search_range=int(search_range),
        timings=SimpleNamespace(total_seconds=float(preliminary_seconds)),
    )


def test_stage12_candidate_evidence_prefers_the_smallest_complete_subset():
    rows = (
        (7, 9_999, 10_000, True),
        (9, 10_000, 10_000, True),
        (11, 10_000, 10_000, True),
    )
    candidates, selection = stage12_candidate_evidence(
        _preliminary_report(rows)
    )

    assert selection.selected_subset == 9
    assert selection.reason == "smallest_search_resolved_candidate_with_all_points_valid"
    assert tuple(item.subset_size_px for item in candidates) == tuple(
        sorted(row[0] for row in rows)
    )
    selected = next(
        item
        for item in selection.candidates
        if item.subset_size == 9
    )
    assert selected.eligible
    assert selected.meets_minimum_valid_point_ratio
    assert selected.has_required_larger_comparators
    assert selected.gap_to_best_larger_ratio == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("rows", "expected_subset"),
    (
        (
            (
                (7, 9_950, 10_000, True),
                (9, 9_970, 10_000, True),
                (11, 9_980, 10_000, True),
            ),
            7,
        ),
        (
            (
                (7, 9_600, 10_000, True),
                (9, 9_800, 10_000, True),
                (11, 9_890, 10_000, True),
                (13, 9_940, 10_000, True),
                (15, 9_980, 10_000, True),
                (17, 9_970, 10_000, True),
            ),
            13,
        ),
    ),
)
def test_stage12_candidate_evidence_selects_guarded_valid_point_plateau(
    rows, expected_subset,
):
    candidates, selection = stage12_candidate_evidence(
        _preliminary_report(rows))

    assert selection.selected_subset == expected_subset
    assert selection.reason == "smallest_candidate_on_valid_point_plateau"
    assert selection.minimum_valid_point_ratio == pytest.approx(0.99)
    assert selection.maximum_gap_to_best_larger_ratio == pytest.approx(0.005)
    assert selection.required_larger_resolved_comparators == 2
    assert tuple(item.subset_size_px for item in candidates) == tuple(
        sorted(row[0] for row in rows))
    assert tuple(item.valid_point_count for item in candidates) == tuple(
        row[1] for row in sorted(rows))


@pytest.mark.parametrize(
    ("rows", "exclusion_reason"),
    (
        (
            (
                (7, 9_890, 10_000, True),
                (9, 9_880, 10_000, True),
                (11, 9_870, 10_000, True),
            ),
            "valid_point_ratio_below_minimum",
        ),
        (
            (
                (7, 9_900, 10_000, True),
                (9, 9_990, 10_000, True),
                (11, 9_995, 10_000, True),
            ),
            "gap_to_best_larger_ratio_exceeds_maximum",
        ),
        (
            (
                (7, 9_990, 10_000, True),
                (9, 9_995, 10_000, True),
            ),
            "insufficient_larger_resolved_comparators",
        ),
    ),
)
def test_stage12_candidate_evidence_rejects_unmet_ratio_or_comparator_thresholds(
    rows, exclusion_reason,
):
    _candidates, selection = stage12_candidate_evidence(
        _preliminary_report(rows))

    assert selection.selected_subset is None
    assert selection.reason == "no_candidate_met_valid_point_plateau_contract"
    assert any(
        exclusion_reason in item.exclusion_reasons
        for item in selection.candidates
    )


def test_stage12_candidate_evidence_accepts_a_lone_complete_subset():
    _candidates, selection = stage12_candidate_evidence(
        _preliminary_report((
            (7, 9_990, 10_000, True),
            (9, 10_000, 10_000, True),
        )))

    assert selection.selected_subset == 9
    assert selection.reason == "smallest_search_resolved_candidate_with_all_points_valid"
    selected = next(item for item in selection.candidates if item.subset_size == 9)
    assert selected.eligible
    assert selected.larger_resolved_comparators == ()


def test_stage12_candidate_evidence_keeps_unresolved_candidates_for_display():
    candidates, selection = stage12_candidate_evidence(_preliminary_report((
        (7, 90, 100, False),
        (9, 100, 100, False),
    )))

    assert tuple(item.subset_size_px for item in candidates) == (7, 9)
    assert selection.selected_subset is None
    assert selection.reason == "no_candidate_met_valid_point_plateau_contract"
    assert all(
        "search_unresolved" in item.exclusion_reasons
        for item in selection.candidates
    )


def test_stage12_candidate_evidence_rejects_cancelled_or_inconsistent_reports():
    cancelled = _preliminary_report(((7, 100, 100, True),))
    cancelled.cancelled = True
    with pytest.raises(Stage2SimpleOptimizationCancelled):
        stage12_candidate_evidence(cancelled)

    broken = _preliminary_report(((7, 100, 100, True),))
    broken.subset_results[0].valid_point_ratio = 0.5
    with pytest.raises(Stage2SimpleOptimizationError, match="inconsistent"):
        stage12_candidate_evidence(broken)


class _RecordingLoader:
    def __init__(self, frame_count: int):
        self.frames = tuple(f"frame-{index}" for index in range(frame_count))
        self.read_indices: list[int] = []
        self.source_path = "C:/input/recording"
        self.mode = "folder"
        self.start = 10
        self.end = 18
        self.step = 2

    def total_frames(self):
        return len(self.frames)

    def get_frame(self, index):
        self.read_indices.append(int(index))
        if 0 <= int(index) < len(self.frames):
            return self.frames[int(index)]
        return None


def test_full_recording_refuses_missing_recommendation_before_reading_input(
    monkeypatch,
):
    class UnreadableLoader:
        def total_frames(self):
            pytest.fail("full-recording input must not be inspected")

        def get_frame(self, _index):
            pytest.fail("full-recording input must not be read")

    monkeypatch.setattr(
        stage2_module,
        "DICEngine",
        lambda *_args, **_kwargs: pytest.fail(
            "the full-recording engine must not be constructed"),
    )
    report = _preliminary_report((
        (7, 99, 100, True),
        (9, 999, 1_000, True),
    ))

    with pytest.raises(
        Stage2SimpleOptimizationError,
        match="requires a qualified subset recommendation",
    ):
        run_stage2_full_recording(UnreadableLoader(), None, report)


def test_no_recommendation_result_round_trip_keeps_all_comparison_evidence():
    loader = _RecordingLoader(4)
    report = _preliminary_report(
        (
            (7, 9_800, 10_000, True),
            (9, 9_850, 10_000, True),
            (11, 9_890, 10_000, True),
        ),
        search_range=14,
        comparison_step_size=4,
        preliminary_seconds=3.5,
    )

    result = build_stage2_no_recommendation_result(
        loader, (2, 3, 40, 50), report)

    assert isinstance(result, Stage2NoRecommendationResult)
    assert result.selected_subset_size_px is None
    assert result.step2_passed is False
    assert result.analysis_start == 10
    assert result.analysis_end == 18
    assert result.analysis_step == 2
    assert result.frame_count == 4
    assert result.roi_xywh == (2, 3, 40, 50)
    assert result.comparison_step_size_px == 4
    assert result.search_range_px == 14
    assert result.preliminary_elapsed_seconds == pytest.approx(3.5)
    assert tuple(item.subset_size_px for item in result.candidates) == (7, 9, 11)
    assert result.plateau_selection.selected_subset is None
    assert result.input_content_sha256 == ""
    assert loader.read_indices == []

    restored = load_stage2_comparison_result(result.to_json())
    assert isinstance(restored, Stage2NoRecommendationResult)
    assert restored.to_public_dict() == result.to_public_dict()
    assert Stage2NoRecommendationResult.from_json(
        result.to_json()).to_public_dict() == result.to_public_dict()

    damaged = result.to_public_dict()
    damaged["candidates"][0]["valid_point_count"] -= 1
    with pytest.raises(ValueError, match="self-hash"):
        load_stage2_comparison_result(json.dumps(damaged))


def test_no_recommendation_builder_records_optional_input_fingerprint(tmp_path):
    from src.core.simple_optimizer_resume import fingerprint_stage2_input

    files = tuple(tmp_path / f"frame-{index}.tif" for index in range(2))
    for index, path in enumerate(files):
        path.write_bytes(bytes((index, index + 1, index + 2)))

    class PhysicalLoader:
        source_path = str(tmp_path)
        mode = "folder"
        start = 0
        end = 2
        step = 1

        def total_frames(self):
            return len(files)

        def selected_source_files(self):
            return files

    loader = PhysicalLoader()
    identity = fingerprint_stage2_input(loader)
    result = build_stage2_no_recommendation_result(
        loader,
        None,
        _preliminary_report(((7, 99, 100, True),)),
        input_identity=identity,
    )

    assert result.input_content_sha256 == identity.content_sha256
    assert result.input_file_count == 2
    assert result.input_total_size_bytes == 6
    restored = load_stage2_comparison_result(result.to_json())
    assert restored.input_content_sha256 == identity.content_sha256


def _valid_tile(index: int) -> TileMatchEvidence:
    return TileMatchEvidence(
        x=float(index),
        y=float(index + 1),
        u=0.2,
        v=0.1,
        zncc=0.95,
        texture_std=float("nan"),
        peak_on_edge=False,
        valid=True,
    )


def test_full_recording_runs_every_fixed_and_adjacent_pair_and_discards_tiles(
    monkeypatch,
):
    loader = _RecordingLoader(4)
    report = _preliminary_report(
        (
            (7, 9_950, 10_000, True),
            (9, 9_970, 10_000, True),
            (11, 10_000, 10_000, True),
        ),
        preliminary_seconds=4.25,
    )

    class FakeEngine:
        instances = []

        def __init__(self, params):
            self.index = len(self.instances)
            self.params = params
            self.references = []
            self.targets = []
            self.closed = False
            self.instances.append(self)

        def set_reference_image(self, reference, roi=None):
            self.references.append((reference, roi))

        def process_frame(self, target):
            self.targets.append(target)
            return self.index, target

        def close(self):
            self.closed = True

    adapter_calls = []

    def fake_adapter(
        engine_result,
        *,
        reference_index,
        target_index,
        search_range,
        minimum_correlation,
        classification_config,
    ):
        adapter_calls.append(
            (
                engine_result[0],
                int(reference_index),
                int(target_index),
                int(search_range),
                float(minimum_correlation),
                classification_config.subpixel_method,
            )
        )
        # Use six tiles per pair to check counts after individual tiles are
        # removed from retained pair evidence.
        tiles = tuple(_valid_tile(index) for index in range(6))
        return PairSurveyEvidence(
            reference_index=int(reference_index),
            target_index=int(target_index),
            tiles=tiles,
            coverage=1.0,
            median_zncc=0.95,
            edge_fraction=0.0,
            classification="local",
            classification_reason="fixture",
            affine_components=(0.01, 0.0, 0.0, -0.01, 0.01, -0.01, 0.0),
            residual_support_fraction=0.5,
            evidence_state="active_classified",
            motion_median_px=0.2,
            motion_p95_px=0.3,
        )

    retained_pair_inventories = []

    def spy_classify_survey(pairs, _config):
        retained_pair_inventories.append(tuple(pair.tiles for pair in pairs))
        return "local", "stable_local_vote", 1.0

    monkeypatch.setattr(stage2_module, "DICEngine", FakeEngine)
    monkeypatch.setattr(
        stage2_module, "dic_result_to_pair_evidence", fake_adapter
    )
    monkeypatch.setattr(stage2_module, "classify_survey", spy_classify_survey)
    progress = []
    phases = []

    result = run_stage2_full_recording(
        loader,
        (2, 3, 40, 50),
        report,
        worker_threads=99,
        progress_cb=lambda completed, total: progress.append(
            (completed, total)
        ),
        phase_cb=lambda phase, detail: phases.append((phase, detail)),
    )

    assert len(FakeEngine.instances) == 2
    fixed, adjacent = FakeEngine.instances
    assert fixed.params.method == "TplMatch"
    assert fixed.params.subpixel_method == "gaussian"
    assert fixed.params.displacement_smoothing_sigma == 0.0
    assert fixed.params.subset_size == 11
    assert fixed.params.step_size == 5
    assert fixed.params.search_range == 12
    assert fixed.params.n_workers == 8
    assert fixed.references == [("frame-0", (2, 3, 40, 50))]
    assert adjacent.references == [
        ("frame-0", (2, 3, 40, 50)),
        ("frame-1", (2, 3, 40, 50)),
        ("frame-2", (2, 3, 40, 50)),
    ]
    assert fixed.targets == ["frame-1", "frame-2", "frame-3"]
    assert adjacent.targets == ["frame-1", "frame-2", "frame-3"]
    assert fixed.closed and adjacent.closed
    assert loader.read_indices == [0, 1, 2, 3]
    assert adapter_calls == [
        (0, 0, 1, 12, 0.60, "gaussian"),
        (1, 0, 1, 12, 0.60, "gaussian"),
        (0, 0, 2, 12, 0.60, "gaussian"),
        (1, 1, 2, 12, 0.60, "gaussian"),
        (0, 0, 3, 12, 0.60, "gaussian"),
        (1, 2, 3, 12, 0.60, "gaussian"),
    ]
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert phases == [
        ("full_recording", "fixed and adjacent full-recording analysis")
    ]
    assert retained_pair_inventories == [
        ((), (), ()),
        ((), (), ()),
    ]
    assert result.fixed_reference.point_count == 18
    assert result.adjacent_reference.point_count == 18
    assert result.fixed_reference.valid_point_count == 18
    assert result.adjacent_reference.valid_point_count == 18
    assert result.union_resolved_pair_count == 3
    assert result.step2_passed
    assert result.preliminary_elapsed_seconds == pytest.approx(4.25)

    restored = Stage2SimpleOptimizationResult.from_json(result.to_json())
    assert restored.to_public_dict() == result.to_public_dict()
    restored_common = load_stage2_comparison_result(result.to_json())
    assert isinstance(restored_common, Stage2SimpleOptimizationResult)
    assert restored_common.to_public_dict() == result.to_public_dict()

    # Load a version 1 payload without adding input provenance.
    legacy = result.to_public_dict()
    legacy_selection = select_valid_point_plateau(tuple(
        ValidPointCandidate(
            subset_size=item.subset_size_px,
            valid_point_ratio=item.valid_point_ratio,
            search_resolved=item.search_resolved,
        )
        for item in result.candidates
    ))
    legacy["selected_subset_size_px"] = legacy_selection.selected_subset
    legacy["plateau_selection"] = stage2_module._json_ready(legacy_selection)
    for key in (
        "calculation_contract_version", "input_content_sha256",
        "input_file_count", "input_total_size_bytes", "run_contract_sha256",
        "checkpoint_chunk_size", "checkpoint_chunk_count",
        "checkpoint_chunk_sha256", "checkpoint_run_path", "result_sha256",
    ):
        legacy.pop(key)
    legacy["schema"] = "shinari/simple-optimizer-stage2-result/1"
    restored_legacy = Stage2SimpleOptimizationResult.from_json(
        json.dumps(legacy, ensure_ascii=False, allow_nan=False))
    assert restored_legacy.selected_subset_size_px == 7
    assert restored_legacy.input_content_sha256 == ""

    # A version 1 payload has no self-hash, so a reversed range is refused here.
    reversed_range = dict(legacy)
    reversed_range["analysis_start"] = 10
    reversed_range["analysis_end"] = 3
    with pytest.raises(ValueError, match="reversed"):
        Stage2SimpleOptimizationResult.from_json(
            json.dumps(reversed_range, ensure_ascii=False, allow_nan=False))

    damaged = result.to_public_dict()
    damaged["fixed_reference"]["valid_point_count"] -= 1
    with pytest.raises(ValueError, match="self-hash"):
        Stage2SimpleOptimizationResult.from_json(json.dumps(damaged))


def test_saved_result_json_rejects_non_finite_numbers():
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="non-finite JSON number"):
            Stage2SimpleOptimizationResult.from_json('{"a": %s}' % token)


def test_full_recording_cancellation_closes_both_engines_before_any_target(
    monkeypatch,
):
    loader = _RecordingLoader(4)
    report = _preliminary_report(
        (
            (7, 9_950, 10_000, True),
            (9, 9_970, 10_000, True),
            (11, 10_000, 10_000, True),
        )
    )

    class FakeEngine:
        instances = []

        def __init__(self, _params):
            self.references = []
            self.processed = []
            self.closed = False
            self.instances.append(self)

        def set_reference_image(self, reference, roi=None):
            self.references.append((reference, roi))

        def process_frame(self, target):
            self.processed.append(target)
            return target

        def close(self):
            self.closed = True

    monkeypatch.setattr(stage2_module, "DICEngine", FakeEngine)
    monkeypatch.setattr(
        stage2_module,
        "dic_result_to_pair_evidence",
        lambda *_args, **_kwargs: pytest.fail(
            "no pair adapter call is allowed after immediate cancellation"
        ),
    )

    with pytest.raises(
        Stage2SimpleOptimizationCancelled,
        match="full-recording analysis was cancelled",
    ):
        run_stage2_full_recording(
            loader,
            None,
            report,
            cancel_cb=lambda: True,
        )

    assert loader.read_indices == [0]
    assert len(FakeEngine.instances) == 2
    fixed, adjacent = FakeEngine.instances
    assert fixed.references == [("frame-0", None)]
    assert adjacent.references == []
    assert fixed.processed == [] and adjacent.processed == []
    assert fixed.closed and adjacent.closed


def _recommendation_candidates(rows):
    return [ValidPointCandidate(
        subset_size=subset, valid_point_ratio=valid / expected,
        search_resolved=resolved, valid_point_count=valid,
        expected_point_count=expected,
    ) for subset, valid, expected, resolved in rows]


@pytest.mark.parametrize("rows, expected_subset", [
    (((7, 9999, 10000, True), (9, 10000, 10000, True), (11, 10000, 10000, True)), 9),
    (((7, 9990, 10000, True), (9, 10000, 10000, True)), 9),
    (((7, 10000, 10000, False), (9, 10000, 10000, True), (11, 10000, 10000, True)), 9),
    (((13, 9940, 10000, True), (15, 9980, 10000, True), (17, 10000, 10000, True)), 17),
], ids=["A", "B", "G", "H"])
def test_recommendation_prefers_complete_over_plateau(rows, expected_subset):
    selection = stage2_module._select_recommended_subset(_recommendation_candidates(rows))
    assert selection.selected_subset == expected_subset
    assert selection.reason == "smallest_search_resolved_candidate_with_all_points_valid"


@pytest.mark.parametrize("rows, expected_subset, expected_reason", [
    (((7, 9950, 10000, True), (9, 9970, 10000, True), (11, 9980, 10000, True)),
     7, "smallest_candidate_on_valid_point_plateau"),
    (((7, 9600, 10000, True), (9, 9800, 10000, True), (11, 9900, 10000, True),
      (13, 9940, 10000, True), (15, 9980, 10000, True), (17, 9970, 10000, True)),
     13, "smallest_candidate_on_valid_point_plateau"),
    (((7, 9000, 10000, True), (9, 9500, 10000, True), (11, 9800, 10000, True)),
     None, "no_candidate_met_valid_point_plateau_contract"),
    (((7, 10000, 10000, False), (9, 10000, 10000, False)),
     None, "no_candidate_met_valid_point_plateau_contract"),
], ids=["C", "D", "E", "F"])
def test_recommendation_falls_back_to_the_plateau_rule_only_without_a_complete_subset(
    rows, expected_subset, expected_reason,
):
    selection = stage2_module._select_recommended_subset(_recommendation_candidates(rows))
    assert selection.selected_subset == expected_subset
    assert selection.reason == expected_reason


def test_complete_means_exact_counts_not_a_rounded_ratio():
    rows = ((7, 99999, 100000, True), (9, 100000, 100000, True),
            (11, 100000, 100000, True))
    selection = stage2_module._select_recommended_subset(_recommendation_candidates(rows))
    assert selection.selected_subset == 9
