"""Focused tests for the conservative static-subtraction support rule."""

from __future__ import annotations

import cv2
import gc
import numpy as np
import pytest
import weakref

import src.core.static_layer as static_layer_module
from src.core.static_layer import (
    BACKGROUND_PEAK_RATIO_THRESHOLD,
    BACKGROUND_SUPPORT_GATE_VERSION,
    BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT,
    BACKGROUND_SUPPORT_REQUIRED_FRACTION,
    MATERIAL_COMOTION_ADVANTAGE_THRESHOLD,
    MATERIAL_COMOTION_GATE_VERSION,
    MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX,
    STATIC_LAYER_PRODUCT_POLICY_ID,
    _apply_whole_stack_background_support_gate,
    _apply_pre_comotion_whole_stack_safety_invariant,
    _evaluate_material_comotion,
    _evaluate_whole_stack_background_support,
    _material_comotion_gate_summary,
    verify_static_blobs,
)


def _accepted_component(label: int, votes: int, checks: int = 4):
    ratios = [0.75] * votes + [0.25] * (checks - votes)
    return {
        "label": label,
        "background_vote_fraction": votes / checks,
        "background_vote_count": votes,
        "background_check_count": checks,
        "background_peak_ratios_finite": True,
        "background_peak_ratios": ratios,
        "check_frame_indices": list(range(10, 10 + checks)),
        "component_verification_passed_before_whole_stack_gate": True,
        "whole_stack_background_support_component_passed": None,
        "static_evidence": True,
        "subtraction_verified": True,
        "reason": "accepted",
        # Deliberately irrelevant fields: the production decision must not read
        # truth, generator settings, or an error measured after correction.
        "generator_condition": "must_not_be_used",
        "ground_truth_error": -999.0,
        "post_correction_dic_error": -999.0,
    }


def _nonempty_masks():
    verified = np.zeros((5, 5), dtype=bool)
    evidence = np.zeros((5, 5), dtype=bool)
    verified[1, 1] = True
    verified[3, 3] = True
    evidence[1:4, 1:4] = True
    return verified, evidence


class _FrameLoader:
    def __init__(self, frames):
        self.frames = frames

    def total_frames(self):
        return len(self.frames)

    def get_frame(self, index):
        return self.frames[index]


def _shift(image, dx):
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(
        image, matrix, image.shape[::-1],
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )


def test_constant_post_reference_motion_without_trajectory_span_is_no_op():
    size = 192
    rng = np.random.default_rng(77)
    base = np.zeros((size, size), dtype=np.float32)
    xs = rng.integers(0, size, size * size // 40)
    ys = rng.integers(0, size, size * size // 40)
    base[ys, xs] = 255.0
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = (base - base.min()) / (base.max() - base.min()) * 125.0 + 70.0
    yy, xx = np.mgrid[:size, :size]
    delta = (
        -20.0
        * np.exp(-((xx - 96.0) ** 2 + (yy - 96.0) ** 2) / (2.0 * 3.0 ** 2))
    ).astype(np.float32)
    delta[np.abs(delta) < 0.2] = 0.0
    motions = [0.0] + [20.0] * 23
    frames = [
        np.clip(_shift(base, motion) + delta, 0, 255).astype(np.uint8)
        for motion in motions
    ]

    out, evidence, diagnostics = verify_static_blobs(
        _FrameLoader(frames), delta, baseline_size=41,
        return_diagnostics=True,
    )

    assert diagnostics["version"] == 4
    assert diagnostics["whole_stack_background_support"]["passed"] is False
    assert diagnostics["whole_stack_background_support"]["gate_version"] == (
        BACKGROUND_SUPPORT_GATE_VERSION
    )
    assert diagnostics["check_frame_indices"] == [6, 11, 17, 23]
    assert not np.any(out)
    assert not np.any(evidence)
    component = diagnostics["components"][0]
    assert component["background_vote_fraction"] >= 0.75
    assert component["check_frame_indices"] == [6, 11, 17, 23]
    assert all(type(value) is int for value in component["check_frame_indices"])
    assert all(type(value) is float for value in component["background_peak_ratios"])
    assert all(np.isfinite(value) for value in component["background_peak_ratios"])
    assert component["background_vote_count"] == sum(
        value >= BACKGROUND_PEAK_RATIO_THRESHOLD
        for value in component["background_peak_ratios"]
    )
    assert component["material_comotion_status"] == "insufficient_evidence"
    assert component["reason"] == (
        "material_comotion_trajectory_span_insufficient"
    )


def _synthetic_comotion_inputs(
    kind: str,
    *,
    motions=None,
    placement_by_frame=None,
):
    """Return deterministic image-only arrays for the co-motion gate."""
    size = 128
    rng = np.random.default_rng(2)
    background = rng.normal(0.0, 20.0, (size, size)).astype(np.float32)
    background = cv2.GaussianBlur(background, (0, 0), 1.2)
    yy, xx = np.mgrid[-6:7, -6:7]
    template = (
        -30.0 * np.exp(-(xx * xx + yy * yy) / (2.0 * 2.0 ** 2))
    ).astype(np.float32)
    template_mask = (
        np.abs(template) / np.max(np.abs(template)) * 255.0
    ).astype(np.float32)
    x1 = y1 = 58
    x2 = y2 = 71

    def add_template(image, dx):
        out = image.copy()
        out[y1:y2, x1 + dx:x2 + dx] += template
        return out

    def shift_background(image, dx):
        matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
        return cv2.warpAffine(
            image, matrix, image.shape[::-1],
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
        )

    reference = add_template(background, 0)
    # Both chronological folds include the same trajectory states.
    # Out-of-range evaluation is covered by a separate rejection test.
    if motions is None:
        motions = np.asarray(([4, 10] * 11) + [4], dtype=int)
    else:
        motions = np.asarray(motions, dtype=int)
    placement_by_frame = placement_by_frame or {}
    checks = []
    for frame_index, motion in enumerate(motions, start=1):
        current = shift_background(background, int(motion))
        frame_kind = placement_by_frame.get(frame_index, kind)
        current = add_template(
            current,
            0 if frame_kind == "detector_fixed" else int(motion),
        )
        checks.append((frame_index, current))
    kwargs = dict(
        reference_hp=reference,
        expected_check_indices=list(range(1, 24)),
        template=template,
        template_mask=template_mask,
        template_bounds_xyxy=(x1, y1, x2, y2),
        verification_window_center_xy=(64, 64),
        verification_half_window=32,
        background_required_motion_px=3.0,
    )
    return kwargs, checks


def _synthetic_comotion_evidence(kind: str):
    """Return a deterministic image-only true/false candidate decision."""
    kwargs, checks = _synthetic_comotion_inputs(kind)
    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_checks=checks,
    )
    return decision, checks


def test_comotion_rule_keeps_synthetic_detector_fixed_signal():
    # These synthetic cases check the configured 0.01 margin and 5 px span.
    # Independent evaluation of these thresholds is still required.
    decision, _ = _synthetic_comotion_evidence("detector_fixed")

    assert decision["passed"] is True
    assert decision["status"] == "detector_fixed_supported"
    assert decision["fixed_mean_score"] > decision["material_mean_score"]
    assert decision["material_advantage"] <= MATERIAL_COMOTION_ADVANTAGE_THRESHOLD
    assert decision["evaluated_check_count"] == 23
    assert decision["reliable_check_count"] == 23
    assert len(decision["crossfit_folds"]) == 2
    held_out = []
    for fold in decision["crossfit_folds"]:
        assert fold["status"] == "evaluated"
        assert set(fold["fit_frame_indices"]).isdisjoint(
            fold["evaluation_frame_indices"]
        )
        assert fold["evaluation_frame_indices"] == (
            fold["evaluation_used_frame_indices"]
        )
        assert len(fold["evaluation_fixed_scores"]) == len(
            fold["evaluation_material_scores"]
        ) == len(fold["evaluation_frame_indices"])
        held_out.extend(fold["evaluation_frame_indices"])
    assert sorted(held_out) == list(range(1, 24))
    assert decision["material_model_used_check_count"] == 23
    assert decision["fixed_model_used_check_count"] == 23
    assert "same_held_out_times" in decision["comparison_time_basis"]


def test_four_pixel_trajectory_span_is_fail_closed():
    kwargs, checks = _synthetic_comotion_inputs(
        "detector_fixed",
        motions=np.asarray(([4, 8] * 11) + [4], dtype=int),
    )

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_checks=checks,
    )

    assert MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX == 5.0
    assert decision["minimum_trajectory_span_px"] == 5.0
    assert decision["effective_minimum_trajectory_span_px"] == 5.0
    assert decision["trajectory_span_px"] == pytest.approx(4.0)
    assert decision["passed"] is False
    assert decision["status"] == "insufficient_evidence"
    assert decision["reason"] == (
        "material_comotion_trajectory_span_insufficient"
    )


@pytest.mark.parametrize("upper_motion", [9, 10], ids=["span_5", "span_6"])
def test_five_and_six_pixel_spans_reach_model_comparison(
    upper_motion,
):
    kwargs, checks = _synthetic_comotion_inputs(
        "detector_fixed",
        motions=np.asarray(([4, upper_motion] * 11) + [4], dtype=int),
    )

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_checks=checks,
    )

    assert decision["trajectory_span_px"] == pytest.approx(upper_motion - 4)
    assert decision["effective_minimum_trajectory_span_px"] == 5.0
    assert decision["reason"] != (
        "material_comotion_trajectory_span_insufficient"
    )
    assert decision["status"] == "detector_fixed_supported"
    assert decision["passed"] is True


def test_comotion_policy_identity_is_explicit():
    assert MATERIAL_COMOTION_GATE_VERSION == 2
    assert MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX == 5.0
    assert STATIC_LAYER_PRODUCT_POLICY_ID == (
        "optional_region_3_5_sigma4__background_support_3of4__"
        "comotion23_crossfit_v4_span5"
    )


def test_effective_span_diagnostic_includes_larger_component_scale():
    kwargs, checks = _synthetic_comotion_inputs(
        "detector_fixed",
        motions=np.asarray(([6, 12] * 11) + [6], dtype=int),
    )
    kwargs["background_required_motion_px"] = 5.5

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_checks=checks,
    )

    assert decision["minimum_trajectory_span_px"] == 5.0
    assert decision["effective_minimum_trajectory_span_px"] == 5.5
    assert decision["trajectory_span_px"] == pytest.approx(6.0)
    assert decision["reason"] != (
        "material_comotion_trajectory_span_insufficient"
    )


def test_comotion_rule_rejects_synthetic_material_signal():
    decision, _ = _synthetic_comotion_evidence("material_locked")

    assert decision["passed"] is False
    assert decision["status"] == "material_comotion_detected"
    assert decision["reason"] == (
        "material_comotion_advantage_exceeds_threshold"
    )
    assert decision["material_mean_score"] > decision["fixed_mean_score"]
    assert decision["material_advantage"] > MATERIAL_COMOTION_ADVANTAGE_THRESHOLD
    assert all(
        fold["evaluation_frame_indices"]
        == fold["evaluation_used_frame_indices"]
        for fold in decision["crossfit_folds"]
    )


def test_crossfit_anchor_selection_does_not_read_held_out_template_scores():
    baseline_kwargs, baseline_checks = _synthetic_comotion_inputs(
        "material_locked"
    )
    changed_kwargs, changed_checks = _synthetic_comotion_inputs(
        "material_locked",
        placement_by_frame={
            frame_index: "detector_fixed"
            for frame_index in range(2, 24, 2)
        },
    )

    baseline = _evaluate_material_comotion(
        **baseline_kwargs, trajectory_checks=baseline_checks,
    )
    changed = _evaluate_material_comotion(
        **changed_kwargs, trajectory_checks=changed_checks,
    )

    # Fold 0 fits odd-numbered frames and evaluates even-numbered frames.  Only
    # its held-out images changed, so its fit-only anchor and every fit score
    # must remain bit-for-bit unchanged even though the final decision changes.
    baseline_fold = baseline["crossfit_folds"][0]
    changed_fold = changed["crossfit_folds"][0]
    assert baseline_fold["best_anchor_xy"] == changed_fold["best_anchor_xy"]
    assert baseline_fold["fit_frame_indices"] == changed_fold[
        "fit_frame_indices"
    ]
    assert baseline_fold["fit_material_scores"] == changed_fold[
        "fit_material_scores"
    ]
    assert baseline_fold["fit_advantage"] == changed_fold["fit_advantage"]
    assert baseline["status"] == "material_comotion_detected"
    assert changed["status"] == "detector_fixed_supported"


def test_crossfit_out_of_response_held_out_time_is_fail_closed():
    kwargs, checks = _synthetic_comotion_inputs(
        "material_locked",
        motions=np.rint(np.linspace(4.0, 16.0, 23)).astype(int),
    )

    decision = _evaluate_material_comotion(
        **kwargs, trajectory_checks=checks,
    )

    assert decision["passed"] is False
    assert decision["status"] == "insufficient_evidence"
    assert decision["reason"] == (
        "material_comotion_crossfit_evaluation_missing"
    )
    failed_fold = decision["crossfit_folds"][-1]
    assert failed_fold["status"] == "evaluation_missing"
    assert failed_fold["evaluation_used_count"] < (
        failed_fold["evaluation_required_count"]
    )


def test_crossfit_nonfinite_held_out_score_is_fail_closed(monkeypatch):
    kwargs, checks = _synthetic_comotion_inputs("detector_fixed")
    original_match_template = static_layer_module.cv2.matchTemplate
    call_count = 0

    def nonfinite_second_time(*args, **call_kwargs):
        nonlocal call_count
        response = original_match_template(*args, **call_kwargs)
        call_count += 1
        if call_count == 2:
            fixed_score = float(response[18, 18])
            response = np.full_like(response, np.nan)
            response[18, 18] = fixed_score
        return response

    monkeypatch.setattr(
        static_layer_module.cv2,
        "matchTemplate",
        nonfinite_second_time,
    )
    decision = _evaluate_material_comotion(
        **kwargs, trajectory_checks=checks,
    )

    assert decision["passed"] is False
    assert decision["status"] == "nonfinite_evidence"
    assert decision["reason"] == (
        "material_comotion_crossfit_evaluation_nonfinite"
    )
    assert decision["crossfit_folds"][0]["status"] == (
        "evaluation_nonfinite"
    )


def test_streaming_provider_is_ordered_and_does_not_retain_full_frames():
    kwargs, checks = _synthetic_comotion_inputs("detector_fixed")
    calls = []
    frame_refs = []
    live_before_each_call = []

    def provider(frame_index):
        gc.collect()
        live_before_each_call.append(sum(
            reference() is not None for reference in frame_refs
        ))
        calls.append(int(frame_index))
        frame = checks[int(frame_index) - 1][1].copy()
        frame_refs.append(weakref.ref(frame))
        return frame

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_frame_provider=provider,
    )
    gc.collect()

    assert decision["passed"] is True
    assert calls == list(range(1, 24))
    # The loop variable may retain only the immediately previous frame while
    # requesting the next one.  It must never accumulate the 23 full frames.
    assert max(live_before_each_call) <= 1
    assert not any(reference() is not None for reference in frame_refs)


@pytest.mark.parametrize(
    ("bad_frame", "expected_status", "expected_reason"),
    [
        (
            None,
            "insufficient_evidence",
            "material_comotion_check_frames_missing",
        ),
        (
            np.zeros((64, 64), dtype=np.float32),
            "invalid_evidence",
            "material_comotion_frame_shape_mismatch",
        ),
    ],
    ids=["provider_missing", "provider_shape_mismatch"],
)
def test_streaming_provider_invalid_frame_is_fail_closed(
    bad_frame, expected_status, expected_reason,
):
    kwargs, checks = _synthetic_comotion_inputs("detector_fixed")

    def provider(frame_index):
        if int(frame_index) == 7:
            return bad_frame
        return checks[int(frame_index) - 1][1]

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_frame_provider=provider,
    )

    assert decision["passed"] is False
    assert decision["status"] == expected_status
    assert decision["reason"] == expected_reason
    assert 7 not in decision["check_frame_indices"] or bad_frame is not None


def test_comotion_summary_distinguishes_requested_from_actual_frames():
    record = {
        "material_comotion_status": "insufficient_evidence",
        "material_comotion_passed": False,
        "material_comotion_rejection_reason": (
            "material_comotion_check_frames_missing"
        ),
        "material_comotion_check_frame_indices": [1, 3],
    }

    summary = _material_comotion_gate_summary([record], [1, 2, 3])

    assert summary["requested_check_frame_indices"] == [1, 2, 3]
    assert summary["actual_check_frame_indices"] == [1, 3]
    assert summary["check_frame_indices"] == [1, 3]
    assert summary["component_check_indices_consistent"] is True


def test_missing_comotion_time_is_fail_closed():
    _, checks = _synthetic_comotion_evidence("detector_fixed")
    template_decision, _ = _synthetic_comotion_evidence("detector_fixed")
    # Omit the final check frame and supply explicit reference/template arrays.
    size = 128
    reference = np.zeros((size, size), dtype=np.float32)
    template = np.ones((13, 13), dtype=np.float32)
    decision = _evaluate_material_comotion(
        reference_hp=reference,
        trajectory_checks=checks[:-1],
        expected_check_indices=list(range(1, 24)),
        template=template,
        template_mask=np.ones_like(template) * 255.0,
        template_bounds_xyxy=(58, 58, 71, 71),
        verification_window_center_xy=(64, 64),
        verification_half_window=32,
        background_required_motion_px=3.0,
    )

    assert template_decision["passed"] is True
    assert decision["passed"] is False
    assert decision["status"] == "insufficient_evidence"
    assert decision["reason"] == "material_comotion_check_frames_missing"


def test_comotion_rule_rejects_fewer_than_23_frames():
    kwargs, checks = _synthetic_comotion_inputs("detector_fixed")
    kwargs["expected_check_indices"] = list(range(1, 23))

    decision = _evaluate_material_comotion(
        **kwargs,
        trajectory_checks=checks[:-1],
    )

    assert decision["passed"] is False
    assert decision["status"] == "insufficient_evidence"
    assert decision["reason"] == "material_comotion_requires_23_check_frames"
    assert decision["required_check_frame_count"] == 23


def test_material_comotion_rejection_is_atomic_no_op(monkeypatch):
    material_decision, _ = _synthetic_comotion_evidence("material_locked")
    monkeypatch.setattr(
        static_layer_module, "_evaluate_material_comotion",
        lambda **_kwargs: material_decision,
    )

    size = 192
    rng = np.random.default_rng(77)
    base = np.zeros((size, size), dtype=np.float32)
    xs = rng.integers(0, size, size * size // 40)
    ys = rng.integers(0, size, size * size // 40)
    base[ys, xs] = 255.0
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = (base - base.min()) / (base.max() - base.min()) * 125.0 + 70.0
    yy, xx = np.mgrid[:size, :size]
    delta = (
        -20.0
        * np.exp(-((xx - 96.0) ** 2 + (yy - 96.0) ** 2) / (2.0 * 3.0 ** 2))
    ).astype(np.float32)
    delta[np.abs(delta) < 0.2] = 0.0
    frames = [
        np.clip(_shift(base, motion) + delta, 0, 255).astype(np.uint8)
        for motion in ([0.0] + [20.0] * 23)
    ]

    out, evidence, diagnostics = verify_static_blobs(
        _FrameLoader(frames), delta, baseline_size=41,
        return_diagnostics=True,
    )

    assert not np.any(out)
    assert not np.any(evidence)
    assert diagnostics["whole_stack_background_support"]["passed"] is False
    assert diagnostics["components"][0]["reason"] == (
        "material_comotion_advantage_exceeds_threshold"
    )


def test_product_path_with_fewer_than_four_distinct_times_stops_before_subtraction():
    frame = np.random.default_rng(9).integers(
        30, 220, (96, 96), dtype=np.uint8,
    )
    delta = np.zeros((96, 96), dtype=np.float32)
    delta[43:50, 43:50] = 20.0

    out, evidence, diagnostics = verify_static_blobs(
        _FrameLoader([frame.copy() for _ in range(4)]),
        delta,
        return_diagnostics=True,
    )

    assert diagnostics["check_frame_indices"] == [1, 2, 3]
    assert diagnostics["whole_stack_background_support"]["passed"] is False
    assert diagnostics["whole_stack_background_support"]["reason"] == (
        "too_few_evaluated_times"
    )
    assert not np.any(out)
    assert not np.any(evidence)


def test_strong_supported_components_pass_and_leave_both_masks_unchanged():
    records = [_accepted_component(1, 3), _accepted_component(2, 4)]
    verified, evidence = _nonempty_masks()
    verified_before = verified.copy()
    evidence_before = evidence.copy()

    decision = _apply_whole_stack_background_support_gate(
        verified, evidence, records,
    )

    assert decision["passed"] is True
    assert decision["reason"] == "all_accepted_components_supported"
    assert decision["required_fraction"] == pytest.approx(0.75)
    assert decision["required_check_count"] == 4
    np.testing.assert_array_equal(verified, verified_before)
    np.testing.assert_array_equal(evidence, evidence_before)
    assert all(record["subtraction_verified"] for record in records)


def test_two_of_four_component_clears_both_masks():
    # Support fractions of 0.50 and 0.75 reject the complete estimate
    # because the first component is below the required 0.75 fraction.
    records = [_accepted_component(1, 2), _accepted_component(2, 3)]
    verified, evidence = _nonempty_masks()

    decision = _apply_whole_stack_background_support_gate(
        verified, evidence, records,
    )

    assert decision["passed"] is False
    assert decision["offending_component_labels"] == [1]
    assert not np.any(verified)
    assert not np.any(evidence)
    # Even the individually strong component is not partially retained.
    assert not any(record["subtraction_verified"] for record in records)
    assert not any(record["static_evidence"] for record in records)
    assert records[0]["whole_stack_background_support_component_passed"] is False
    assert records[1]["whole_stack_background_support_component_passed"] is True


def test_comotion_rejection_preserves_two_of_four_background_rejection():
    weak_rejected_by_comotion = _accepted_component(1, 2)
    weak_rejected_by_comotion.update({
        "component_verification_passed_before_material_comotion_gate": True,
        "component_verification_passed_before_whole_stack_gate": False,
        "static_evidence": False,
        "subtraction_verified": False,
        "reason": "material_comotion_advantage_exceeds_threshold",
    })
    strong_remaining_component = _accepted_component(2, 3)
    strong_remaining_component.update({
        "component_verification_passed_before_material_comotion_gate": True,
    })
    verified, evidence = _nonempty_masks()

    pre_gate, final_gate = (
        _apply_pre_comotion_whole_stack_safety_invariant(
            verified,
            evidence,
            [weak_rejected_by_comotion, strong_remaining_component],
        )
    )

    assert pre_gate["passed"] is False
    assert pre_gate["offending_component_labels"] == [1]
    assert final_gate["passed"] is False
    assert final_gate["reason"].startswith("pre_material_comotion_")
    assert not np.any(verified)
    assert not np.any(evidence)
    assert strong_remaining_component["subtraction_verified"] is False
    assert strong_remaining_component["static_evidence"] is False
    assert strong_remaining_component["reason"] == (
        "pre_material_comotion_background_support_gate_failed"
    )


@pytest.mark.parametrize(
    ("votes", "expected"),
    [(3, True), (2, False)],
)
def test_selected_boundary_is_three_of_four(votes, expected):
    decision = _evaluate_whole_stack_background_support([
        _accepted_component(1, votes),
    ])
    assert decision["passed"] is expected
    assert BACKGROUND_SUPPORT_REQUIRED_FRACTION == pytest.approx(0.75)
    assert BACKGROUND_SUPPORT_REQUIRED_CHECK_COUNT == 4


def test_three_of_three_is_not_a_valid_substitute_for_three_of_four():
    decision = _evaluate_whole_stack_background_support([
        _accepted_component(1, 3, checks=3),
    ])
    assert decision["passed"] is False
    assert "too_few_evaluated_times" in decision["failure_details"][0]["reasons"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("background_vote_fraction", "0.75"),
        ("background_vote_fraction", np.float64(0.75)),
        ("background_vote_fraction", float("nan")),
        ("background_vote_count", "3"),
        ("background_vote_count", 3.9),
        ("background_vote_count", True),
        ("background_check_count", "4"),
        ("background_check_count", 4.0),
        ("background_check_count", True),
        ("background_peak_ratios_finite", "true"),
        ("background_peak_ratios_finite", np.bool_(True)),
        ("background_peak_ratios", [0.75, 0.75, 0.75, "0.25"]),
        ("background_peak_ratios", [0.75, 0.75, 0.75, np.float64(0.25)]),
        ("background_peak_ratios", [0.75, 0.75, 0.75, float("inf")]),
        ("background_peak_ratios", [0.75, 0.75, 0.75]),
        ("check_frame_indices", [10, 11, 12, "13"]),
        ("check_frame_indices", [10, 11, 12, np.int64(13)]),
        ("check_frame_indices", [10, 11, 12, True]),
        ("check_frame_indices", [10, 11, 11, 13]),
        ("check_frame_indices", [10, 11, 12]),
    ],
    ids=[
        "fraction_string", "fraction_numpy", "fraction_nonfinite",
        "vote_string", "vote_truncated_float", "vote_bool",
        "check_string", "check_float", "check_bool",
        "finite_flag_string", "finite_flag_numpy",
        "ratio_string", "ratio_numpy", "ratio_nonfinite", "ratio_short",
        "index_string", "index_numpy", "index_bool", "index_duplicate",
        "index_short",
    ],
)
def test_noncanonical_evidence_atomically_stops_both_stages(field, value):
    record = _accepted_component(1, 4)
    record[field] = value
    verified, evidence = _nonempty_masks()
    decision = _apply_whole_stack_background_support_gate(
        verified, evidence, [record],
    )
    assert decision["passed"] is False
    assert decision["offending_component_labels"] == [1]
    assert not np.any(verified)
    assert not np.any(evidence)


@pytest.mark.parametrize(
    "missing_field",
    [
        "background_vote_fraction", "background_vote_count",
        "background_check_count", "background_peak_ratios_finite",
        "background_peak_ratios",
        "check_frame_indices",
    ],
)
def test_missing_evidence_atomically_stops_both_stages(missing_field):
    record = _accepted_component(1, 4)
    record.pop(missing_field)
    verified, evidence = _nonempty_masks()
    decision = _apply_whole_stack_background_support_gate(
        verified, evidence, [record],
    )
    assert decision["passed"] is False
    assert not np.any(verified)
    assert not np.any(evidence)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.update(background_vote_count=4),
        lambda record: record.update(background_vote_fraction=1.0),
    ],
    ids=["vote_mismatch", "fraction_mismatch"],
)
def test_ratio_recalculation_must_match_stored_vote_and_fraction(mutate):
    record = _accepted_component(1, 3)
    mutate(record)
    decision = _evaluate_whole_stack_background_support([record])
    assert decision["passed"] is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.update(background_peak_ratios_finite=False),
        lambda record: record.pop("background_peak_ratios"),
        lambda record: record.update(
            background_peak_ratios=[0.75, 0.75, 0.75, float("inf")],
        ),
    ],
    ids=[
        "false_with_finite_ratios",
        "true_with_missing_ratios",
        "true_with_nonfinite_ratios",
    ],
)
def test_stored_finite_flag_must_match_actual_ratio_array(mutate):
    record = _accepted_component(1, 4)
    mutate(record)
    verified, evidence = _nonempty_masks()

    decision = _apply_whole_stack_background_support_gate(
        verified, evidence, [record],
    )

    assert decision["passed"] is False
    assert not np.any(verified)
    assert not np.any(evidence)


def test_components_must_describe_the_same_checked_frames():
    records = [_accepted_component(1, 4), _accepted_component(2, 4)]
    records[1]["check_frame_indices"] = [11, 12, 13, 14]

    decision = _evaluate_whole_stack_background_support(records)

    assert decision["passed"] is False
    assert decision["offending_component_labels"] == [2]
    assert "check_indices_differ_between_components" in (
        decision["failure_details"][0]["reasons"]
    )
