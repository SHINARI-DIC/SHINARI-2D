"""Check phase-correlation shifts and search-range recommendations on generated images."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.optimizer_motion import (
    FIXED_REFERENCE,
    STATEFUL_REFERENCE,
    MotionScanConfig,
    phase_correlate_shift,
    scan_loader_motion,
    to_gray_f32,
)


class _Loader:
    def __init__(self, frames):
        self.frames = list(frames)

    def total_frames(self):
        return len(self.frames)

    def get_frame(self, index):
        return self.frames[index]


def _texture(height=80, width=96, *, seed=20260710):
    rng = np.random.default_rng(seed)
    image = rng.normal(127.0, 43.0, (height, width))
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.75)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _shift(image, dx, dy):
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        image, matrix, (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP,
    )


def _bgr(gray):
    # Non-identical channels exercise BGR conversion rather than a squeeze.
    return np.dstack((gray, np.roll(gray, 1, axis=1), np.roll(gray, -1, axis=0)))


def test_phase_correlation_returns_dx_dy_response_for_gray_and_bgr():
    gray = _texture()
    shifted = _shift(gray, 4, -3)

    gray_estimate = phase_correlate_shift(gray, shifted)
    bgr_estimate = phase_correlate_shift(_bgr(gray), _bgr(shifted))

    assert gray_estimate.dx == pytest.approx(4.0, abs=0.2)
    assert gray_estimate.dy == pytest.approx(-3.0, abs=0.2)
    assert gray_estimate.response > 0.5
    assert bgr_estimate.dx == pytest.approx(4.0, abs=0.25)
    assert bgr_estimate.dy == pytest.approx(-3.0, abs=0.25)
    assert bgr_estimate.response > 0.5
    assert to_gray_f32(_bgr(gray)).shape == gray.shape
    assert to_gray_f32(gray).dtype == np.float32


def test_phase_correlation_repeated_calls_preserve_float_inputs_and_result():
    """Check unchanged float32 input bytes and identical estimates over 32 calls."""

    reference = _texture(300, 800, seed=20260812).astype(np.float32)
    target = _shift(reference, 13.0, -7.0).astype(np.float32)
    reference_before = reference.tobytes()
    target_before = target.tobytes()
    reference_std = float(np.std(reference))
    target_std = float(np.std(target))

    estimates = [phase_correlate_shift(reference, target) for _ in range(32)]

    assert reference.tobytes() == reference_before
    assert target.tobytes() == target_before
    assert float(np.std(reference)) == reference_std
    assert float(np.std(target)) == target_std
    assert all(estimate == estimates[0] for estimate in estimates[1:])
    assert estimates[0].dx == pytest.approx(13.0, abs=0.2)
    assert estimates[0].dy == pytest.approx(-7.0, abs=0.2)
    assert estimates[0].response > 0.5


def test_fixed_scan_many_speckle_frames_has_no_texture_or_response_decay():
    """Check input bytes and constant response/texture values for 48 repeated targets."""

    reference = _texture(300, 800, seed=200).astype(np.float32)
    target = _shift(reference, 19.0, -4.0).astype(np.float32)
    frames = [reference] + [target.copy() for _ in range(48)]
    fingerprints = [frame.tobytes() for frame in frames]
    cfg = MotionScanConfig(
        min_response=0.05,
        min_texture_std=1.0,
        safety_margin=3,
        min_search_range=2,
        max_search_range=30,
    )

    result = scan_loader_motion(
        _Loader(frames), reference_mode=FIXED_REFERENCE, config=cfg,
    )

    assert result.qc.sampled_pair_count == 48
    assert result.qc.accepted_pair_count == 48
    assert all(
        frame.tobytes() == fingerprint
        for frame, fingerprint in zip(frames, fingerprints)
    )
    responses = np.asarray(
        [sample.response for sample in result.samples], dtype=np.float64)
    textures = np.asarray(
        [sample.texture_std for sample in result.samples], dtype=np.float64)
    assert np.ptp(responses) == pytest.approx(0.0, abs=1.0e-12)
    assert np.ptp(textures) == pytest.approx(0.0, abs=1.0e-12)
    assert responses[-1] == pytest.approx(responses[0], abs=1.0e-12)
    assert textures[-1] == pytest.approx(textures[0], abs=1.0e-12)


def test_fixed_scan_finds_mid_sequence_peak_despite_return_and_black_tail():
    base = _texture(88, 108)
    # The sequence returns to its origin, then ends in an unusable black frame.
    # A last-frame-only estimator cannot discover the 9 px middle excursion.
    positions = [(0, 0), (2, -1), (5, -2), (9, -4), (6, -3), (2, -1), (0, 0)]
    frames = [_bgr(_shift(base, dx, dy)) for dx, dy in positions]
    frames.append(np.zeros_like(frames[0]))
    cfg = MotionScanConfig(
        min_response=0.10,
        min_texture_std=1.0,
        safety_margin=3,
        min_search_range=2,
        max_search_range=30,
    )

    result = scan_loader_motion(
        _Loader(frames), reference_mode=FIXED_REFERENCE, config=cfg
    )

    assert result.max_abs_dx > 8.5
    assert result.max_abs_dy > 3.5
    assert result.search_radius_x >= 12  # ceil(about 9) + 3 px safety
    assert result.search_radius_y >= 7   # ceil(about 4) + 3 px safety
    assert result.search_range == max(result.search_radius_x, result.search_radius_y)
    assert result.safety_margin == 3
    assert result.search_upper_bound == 30
    assert result.qc.candidate_pair_count == len(frames) - 1
    assert result.qc.sampled_pair_count == len(frames) - 1
    assert result.qc.rejected_low_texture_count == 1
    assert result.qc.accepted_pair_count == len(frames) - 2
    assert any("low-texture" in warning for warning in result.qc.warnings)
    assert result.samples[-1].target_index == len(frames) - 1
    assert result.samples[-1].rejection_reason == "low_texture"


def test_stateful_representative_scan_uses_real_adjacent_pairs_and_is_bounded():
    base = _texture(42, 50)
    # With max_samples=64, this 139-pair sequence is sampled at 64 pairs.  Every scheduled
    # comparison must still be an actual i -> i+1 pair.
    frames = [_shift(base, index % 7, -(index % 5)) for index in range(140)]
    cfg = MotionScanConfig(max_samples=64, min_response=0.01)

    result = scan_loader_motion(
        _Loader(frames), reference_mode=STATEFUL_REFERENCE, config=cfg
    )

    assert result.qc.candidate_pair_count == 139
    assert result.qc.sampled_pair_count == 64
    assert result.samples[0].reference_index == 0
    assert result.samples[-1].target_index == 139
    assert all(
        sample.target_index == sample.reference_index + 1
        for sample in result.samples
    )
    assert any("full recording" in warning for warning in result.qc.warnings)


def test_default_scan_samples_all_pairs_and_detects_the_supplied_translation_spike():
    base = _texture(42, 50)
    frames = [base.copy() for _ in range(300)]
    frames[137] = _shift(base, 14, -9)
    cfg = MotionScanConfig(
        min_response=0.01, safety_margin=2, max_search_range=30,
    )

    fixed = scan_loader_motion(
        _Loader(frames), reference_mode=FIXED_REFERENCE, config=cfg,
    )
    stateful = scan_loader_motion(
        _Loader(frames), reference_mode=STATEFUL_REFERENCE, config=cfg,
    )

    assert fixed.qc.sampled_pair_count == 299
    assert stateful.qc.sampled_pair_count == 299
    assert fixed.max_abs_dx > 13.0
    assert stateful.max_abs_dx > 13.0
    assert fixed.search_range >= 16
    assert stateful.search_range >= 16
    assert not any("frame pairs out of" in w for w in fixed.qc.warnings)


def test_low_response_textured_pair_is_excluded_and_reported():
    base = _texture()
    unrelated = _texture(seed=17)
    frames = [base, _shift(base, 2, 1), unrelated, _shift(base, 4, 2)]
    cfg = MotionScanConfig(min_response=0.50, min_texture_std=1.0)

    result = scan_loader_motion(
        _Loader(frames), reference_mode=FIXED_REFERENCE, config=cfg
    )

    accepted = [sample for sample in result.samples if sample.accepted]
    assert len(accepted) == result.qc.accepted_pair_count >= 1
    expected_dx = max(abs(sample.dx) for sample in accepted)
    expected_dy = max(abs(sample.dy) for sample in accepted)
    assert result.max_abs_dx == pytest.approx(expected_dx)
    assert result.max_abs_dy == pytest.approx(expected_dy)
    import math
    expected_range = max(cfg.min_search_range, min(cfg.max_search_range, math.ceil(max(expected_dx, expected_dy)) + cfg.safety_margin))
    assert result.search_range == expected_range
    assert result.qc.rejected_low_response_count >= 1
    assert any("low phase-correlation" in warning for warning in result.qc.warnings)


def test_search_upper_bound_is_explicit_and_clipping_warns():
    base = _texture(96, 128)
    cfg = MotionScanConfig(
        safety_margin=4,
        min_search_range=2,
        max_search_range=10,
        min_response=0.05,
    )

    result = scan_loader_motion(
        _Loader([base, _shift(base, 18, -2)]),
        reference_mode=FIXED_REFERENCE,
        config=cfg,
    )

    assert result.max_abs_dx > 17.0
    assert result.search_radius_x == result.search_range == 10
    assert result.search_upper_bound == 10
    assert result.clipped_by_upper_bound
    assert any("upper bound" in warning for warning in result.qc.warnings)


def test_two_frame_recording_accepts_a_single_pair_cap():
    """Two frames give one pair; a cap of one must not be rejected."""
    from src.core import optimizer_motion

    config = MotionScanConfig(max_samples=1)
    assert config.max_samples == 1
    assert optimizer_motion._representative_pairs(
        2, FIXED_REFERENCE, int(config.max_samples)) == [(0, 1)]
    with pytest.raises(ValueError):
        MotionScanConfig(max_samples=-1)
