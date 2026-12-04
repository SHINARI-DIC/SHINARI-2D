"""Check frame selection using generated texture, motion, noise, and invalid inputs."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import src.core.optimizer_event_sampler as event_sampler_module
from src.core.optimizer_event_sampler import (
    EventSamplerConfig,
    FrameEventFeatures,
    screen_recording_events,
)


class _SequentialLoader:
    def __init__(self, frames):
        self._frames = tuple(
            None if frame is None else np.asarray(frame) for frame in frames)
        self.get_frame_calls = []

    def total_frames(self):
        return len(self._frames)

    def get_frame(self, index):
        self.get_frame_calls.append(int(index))
        if 0 <= int(index) < len(self._frames):
            return self._frames[int(index)]
        return None


def _speckle(seed=20260901, shape=(96, 144)):
    rng = np.random.default_rng(seed)
    raw = rng.normal(127.0, 48.0, shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(raw, (0, 0), 1.0), 0, 255).astype(
        np.uint8)


def _shift(image, dx, dy):
    matrix = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        image, matrix, (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _local_warp(image, amplitude=7.0, radius=13.0, centre=(86.0, 48.0)):
    yy, xx = np.mgrid[:image.shape[0], :image.shape[1]].astype(np.float32)
    weight = np.exp(-(
        (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2
    ) / (2.0 * radius ** 2))
    map_x = xx - amplitude * weight
    return cv2.remap(
        image, map_x, yy, cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT)


def _cfg(**changes):
    values = dict(
        uniform_count=6,
        comparison_limit=16,
        audit_limit=24,
        local_peaks_per_feature=3,
        audit_peaks_per_feature=5,
        peak_exclusion_radius=1,
        block_rows=8,
        block_cols=12,
    )
    values.update(changes)
    return EventSamplerConfig(**values)


def _reason_map(report, *, audit=False):
    rows = report.audit_reasons if audit else report.comparison_reasons
    return {index: reasons for index, reasons in rows}


def test_single_local_warp_is_selected_from_every_frame_pass():
    reference = _speckle()
    frames = [reference.copy() for _ in range(31)]
    frames[17] = _local_warp(reference)
    loader = _SequentialLoader(frames)
    report = screen_recording_events(loader, None, _cfg())

    assert loader.get_frame_calls == list(range(len(frames)))
    assert report.all_frames_seen == len(frames)
    assert report.cancelled is False
    assert 17 in report.comparison_frame_ids
    assert any(reason.startswith("feature:") for reason in _reason_map(report)[17])


def test_translation_is_selected_and_random_image_has_no_trusted_fixed_motion_reason():
    reference = _speckle(seed=20260902)
    frames = [reference.copy() for _ in range(25)]
    frames[11] = _shift(reference, 20.0, -7.0)
    report = screen_recording_events(
        _SequentialLoader(frames), None, _cfg())
    reasons = _reason_map(report)[11]
    assert 11 in report.comparison_frame_ids
    assert (
        "feature:trusted_fixed_motion" in reasons
        or "feature:fixed_residual_max" in reasons
    )

    # Check that the supplied random image has no trusted-fixed-motion selection reason.
    rng = np.random.default_rng(88)
    noisy = rng.integers(0, 256, reference.shape, dtype=np.uint8)
    frames[13] = noisy
    noisy_report = screen_recording_events(
        _SequentialLoader(frames), None, _cfg())
    noisy_reasons = _reason_map(noisy_report).get(13, ())
    assert "feature:trusted_fixed_motion" not in noisy_reasons


def test_noise_burst_is_selected_for_audit_with_feature_reason():
    reference = _speckle(seed=20260903)
    rng = np.random.default_rng(91)
    frames = [reference.copy() for _ in range(29)]
    noise = rng.normal(0.0, 45.0, reference.shape)
    frames[14] = np.clip(reference.astype(np.float32) + noise, 0, 255).astype(
        np.uint8)
    report = screen_recording_events(
        _SequentialLoader(frames), None, _cfg())
    assert 14 in report.audit_frame_ids
    assert any(
        reason.startswith("feature:")
        for reason in _reason_map(report, audit=True)[14])


def test_zero_frame_interval_is_invalid_and_both_boundaries_are_retained():
    reference = _speckle(seed=20260904)
    frames = [reference.copy() for _ in range(30)]
    for index in range(10, 18):
        frames[index] = np.zeros_like(reference)
    report = screen_recording_events(
        _SequentialLoader(frames), None, _cfg())
    reasons = _reason_map(report)

    assert report.input_invalid_count == 8
    assert {9, 10, 17, 18}.issubset(report.comparison_frame_ids)
    assert "input_lost" in reasons[9] and "input_lost" in reasons[10]
    assert "input_resumed" in reasons[17] and "input_resumed" in reasons[18]


def test_selection_and_feature_hash_are_numerically_deterministic():
    reference = _speckle(seed=20260905)
    frames = [
        _shift(reference, 0.25 * index, -0.08 * index)
        for index in range(36)
    ]
    frames[19] = _local_warp(frames[19], amplitude=5.0)
    first = screen_recording_events(_SequentialLoader(frames), None, _cfg())
    second = screen_recording_events(_SequentialLoader(frames), None, _cfg())

    assert first.comparison_frame_ids == second.comparison_frame_ids
    assert first.audit_frame_ids == second.audit_frame_ids
    assert first.feature_sha256 == second.feature_sha256
    assert first.feature_summaries == second.feature_summaries


def test_event_overflow_is_bounded_and_reported_without_losing_endpoints():
    reference = _speckle(seed=20260906)
    rng = np.random.default_rng(123)
    frames = [reference]
    for index in range(1, 80):
        noise = rng.normal(0.0, 8.0 + 20.0 * (index % 5 == 0), reference.shape)
        frames.append(np.clip(
            _shift(reference, float((index % 9) - 4), 0.0).astype(np.float32)
            + noise, 0, 255).astype(np.uint8))
    cfg = _cfg(
        comparison_limit=10, audit_limit=14,
        local_peaks_per_feature=8, audit_peaks_per_feature=12,
        peak_exclusion_radius=0,
    )
    report = screen_recording_events(_SequentialLoader(frames), None, cfg)

    assert len(report.comparison_frame_ids) == cfg.comparison_limit
    assert len(report.audit_frame_ids) == cfg.audit_limit
    assert set(report.comparison_frame_ids).issubset(report.audit_frame_ids)
    assert {0, len(frames) - 1}.issubset(report.comparison_frame_ids)
    assert report.comparison_truncated is True
    assert report.audit_truncated is True


def test_transition_overflow_keeps_global_guards_and_late_feature_maximum():
    reference = _speckle(seed=20260909)
    total = 151
    frames = [reference.copy() for _ in range(total)]
    # Create more validity-transition boundaries than the comparison budget
    # by alternating the reference with zero-valued frames.
    for index in range(1, 120, 2):
        frames[index] = np.zeros_like(reference)
    late_event = 143
    frames[late_event] = _local_warp(
        reference, amplitude=15.0, radius=10.0)
    cfg = EventSamplerConfig(
        uniform_count=16,
        comparison_limit=64,
        audit_limit=96,
        local_peaks_per_feature=8,
        audit_peaks_per_feature=12,
        peak_exclusion_radius=1,
        block_rows=8,
        block_cols=12,
    )

    first = screen_recording_events(
        _SequentialLoader(frames), None, cfg)
    second = screen_recording_events(
        _SequentialLoader(frames), None, cfg)

    assert first.comparison_frame_ids == second.comparison_frame_ids
    assert first.audit_frame_ids == second.audit_frame_ids
    assert len(first.comparison_frame_ids) <= cfg.comparison_limit
    assert len(first.audit_frame_ids) <= cfg.audit_limit
    assert {0, total - 1}.issubset(first.comparison_frame_ids)
    expected_uniform = set(np.unique(np.rint(np.linspace(
        0, total - 1, cfg.uniform_count)).astype(int)))
    assert expected_uniform.issubset(first.comparison_frame_ids)

    # Every finite absolute feature maximum is protected independently of the
    # local-peak and transition budgets.  The strongest residual is deliberately
    # placed late in the recording.
    maxima = {
        item.feature_name: item.maximum_frame_index
        for item in first.feature_summaries
        if item.maximum_frame_index is not None
    }
    assert maxima["fixed_residual_max"] == late_event
    assert set(maxima.values()).issubset(first.comparison_frame_ids)

    reasons = _reason_map(first)
    selected_transitions = sorted(
        index for index, item_reasons in reasons.items()
        if {"input_lost", "input_resumed"}.intersection(item_reasons)
    )
    assert selected_transitions
    # The selected transitions span all four quarters of the transition
    # interval instead of consuming the budget from the beginning only.
    assert all(any(
        lower <= index <= upper for index in selected_transitions)
        for lower, upper in ((0, 30), (31, 60), (61, 90), (91, 120))
    )
    assert first.comparison_truncated is True


def test_trusted_motion_feature_ranks_largest_axis_extent_not_diagonal_norm():
    def feature(index, dx, dy):
        return FrameEventFeatures(
            frame_index=index,
            input_valid=True,
            input_reason="usable",
            texture_std=20.0,
            dynamic_range=100.0,
            fixed_phase_response=0.9,
            adjacent_phase_response=0.9,
            fixed_dx=float(dx),
            fixed_dy=float(dy),
            adjacent_dx=float(dx),
            adjacent_dy=float(dy),
            fixed_residual_p90=0.0,
            fixed_residual_max=0.0,
            adjacent_residual_p90=0.0,
            adjacent_residual_max=0.0,
        )

    features = [feature(0, 0.0, 0.0)]
    features.extend(feature(index, 80.0, 80.0) for index in range(1, 7))
    axis_event = 7
    features.append(feature(axis_event, 100.0, 0.0))
    cfg = _cfg()

    fixed_values = event_sampler_module._feature_values(
        features, "trusted_fixed_motion", cfg)
    adjacent_values = event_sampler_module._feature_values(
        features, "trusted_adjacent_motion", cfg)
    assert int(np.nanargmax(fixed_values)) == axis_event
    assert int(np.nanargmax(adjacent_values)) == axis_event
    assert fixed_values[1] == 80.0
    assert fixed_values[axis_event] == 100.0


def test_transition_overflow_reserves_feature_fair_slot_for_late_local_warp():
    reference = _speckle(seed=20260910)
    total = 151
    frames = [reference.copy() for _ in range(total)]
    # An early noise burst is intended to produce the absolute residual maximum.
    rng = np.random.default_rng(301)
    frames[3] = rng.integers(0, 256, reference.shape, dtype=np.uint8)
    # Add validity transitions beyond the 64-frame comparison limit.
    for index in range(10, 130, 2):
        frames[index] = np.zeros_like(reference)
    late_warp = 143
    frames[late_warp] = _local_warp(
        reference, amplitude=8.0, radius=12.0)
    cfg = EventSamplerConfig(
        uniform_count=16,
        comparison_limit=64,
        audit_limit=96,
        local_peaks_per_feature=8,
        audit_peaks_per_feature=12,
        peak_exclusion_radius=1,
        block_rows=8,
        block_cols=12,
    )

    first = screen_recording_events(
        _SequentialLoader(frames), None, cfg)
    second = screen_recording_events(
        _SequentialLoader(frames), None, cfg)
    summaries = {
        item.feature_name: item for item in first.feature_summaries}
    reasons = _reason_map(first)

    assert summaries["fixed_residual_max"].maximum_frame_index == 3
    assert 3 in first.comparison_frame_ids
    assert late_warp in first.comparison_frame_ids
    assert "feature:fixed_residual_max" in reasons[late_warp]
    assert not any(reason.startswith("feature_max:")
                   for reason in reasons[late_warp])
    assert first.comparison_frame_ids == second.comparison_frame_ids
    assert len(first.comparison_frame_ids) == cfg.comparison_limit


def test_cancel_returns_a_bounded_partial_report():
    reference = _speckle(seed=20260907)
    loader = _SequentialLoader([reference.copy() for _ in range(50)])
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls > 12

    report = screen_recording_events(
        loader, None, _cfg(), cancel_cb=cancel)
    assert report.cancelled is True
    assert report.all_frames_seen == 12
    assert max(report.audit_frame_ids) < report.all_frames_seen


def test_missing_frame_keeps_sequential_requests_and_later_warp_selection():
    reference = _speckle(seed=20260908)
    frames = [reference.copy() for _ in range(21)]
    frames[5] = None
    frames[13] = _local_warp(reference, amplitude=8.0)
    loader = _SequentialLoader(frames)
    report = screen_recording_events(loader, None, _cfg())

    assert report.all_frames_seen == len(frames)
    assert report.input_invalid_count == 1
    assert loader.get_frame_calls == list(range(len(frames)))
    assert 13 in report.comparison_frame_ids


@pytest.mark.parametrize("nonfinite", (float("nan"), float("inf")))
def test_nonfinite_target_is_invalid_and_preserves_transition_identifiers(
    nonfinite,
):
    reference = _speckle(seed=20260911).astype(np.float32)
    frames = [reference.copy() for _ in range(12)]
    frames[6][20, 30] = nonfinite
    report = screen_recording_events(
        _SequentialLoader(frames), None, _cfg())
    reasons = _reason_map(report)

    assert report.all_frames_seen == len(frames)
    assert report.input_invalid_count == 1
    assert {5, 6, 7}.issubset(report.comparison_frame_ids)
    assert "input_lost" in reasons[5] and "input_lost" in reasons[6]
    assert "input_resumed" in reasons[7]


@pytest.mark.parametrize("nonfinite", (float("nan"), float("inf")))
def test_nonfinite_reference_is_rejected_explicitly(nonfinite):
    reference = _speckle(seed=20260912).astype(np.float32)
    reference[12, 18] = nonfinite
    with pytest.raises(ValueError, match="reference frame is invalid"):
        screen_recording_events(
            _SequentialLoader([reference, _speckle(seed=20260912)]),
            None,
            _cfg(),
        )


def test_nonfinite_pixel_outside_roi_does_not_reject_usable_frame():
    reference = _speckle(seed=20260915).astype(np.float32)
    target = reference.copy()
    target[0, 0] = np.nan
    roi = (12, 10, 100, 70)
    report = screen_recording_events(
        _SequentialLoader([reference, target]), roi, _cfg())
    assert report.input_invalid_count == 0
    assert report.all_frames_seen == 2
