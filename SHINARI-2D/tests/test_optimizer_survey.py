from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

import src.core.optimizer_survey as survey_module
from src.core.optimizer_survey import (
    CoarseSurveyConfig,
    PairSurveyEvidence,
    TileMatchEvidence,
    all_pair_schedule,
    classify_pair_evidence,
    classify_survey,
    representative_pair_schedule,
    survey_loader_zncc,
    survey_loader_zncc_dual,
)


def test_pair_schedules_cover_fixed_and_true_adjacent_pairs():
    assert all_pair_schedule(5, "fixed") == ((0, 1), (0, 2), (0, 3), (0, 4))
    assert all_pair_schedule(5, "stateful") == ((0, 1), (1, 2), (2, 3), (3, 4))
    sampled = representative_pair_schedule(10_001, "fixed", 512)
    assert len(sampled) == 512
    assert sampled[0] == (0, 1)
    assert sampled[-1] == (0, 10_000)
    assert all(left[1] < right[1] for left, right in zip(sampled, sampled[1:]))


def _handmade_pair(kind: str, cfg: CoarseSurveyConfig) -> PairSurveyEvidence:
    tiles = []
    for y in np.linspace(0, 100, 7):
        for x in np.linspace(0, 100, 7):
            xn, yn = (x - 50.0) / 100.0, (y - 50.0) / 100.0
            u, v = 2.0, -1.0
            if kind in ("uniaxial", "mixed"):
                u += 1.2 * xn
            if kind in ("local", "mixed") and (x - 25) ** 2 + (y - 25) ** 2 < 24 ** 2:
                u += 1.0
                v -= 0.7
            tiles.append(TileMatchEvidence(x, y, u, v, 0.9, 20.0, False, True))
    raw = PairSurveyEvidence(0, 1, tuple(tiles), 1.0, 0.9, 0.0)
    return classify_pair_evidence(raw, cfg)


@pytest.mark.parametrize("kind, expected", (
    ("rigid", "global_rigid"),
    ("uniaxial", "uniaxial"),
    ("local", "local"),
    ("mixed", "mixed"),
))
def test_handmade_multi_evidence_classification(kind, expected):
    cfg = CoarseSurveyConfig(
        rigid_strain_max=0.003,
        strain_signal_min=0.004,
        local_residual_min_px=0.35,
        affine_residual_max_px=0.20,
    )
    result = _handmade_pair(kind, cfg)
    assert result.classification == expected
    assert result.classification_reason
    assert len(result.affine_components) == 7


def test_low_coverage_is_unknown_and_heterogeneous_votes_are_mixed():
    cfg = CoarseSurveyConfig(min_valid_pairs=2, min_class_vote_fraction=0.75)
    invalid = PairSurveyEvidence(0, 1, (), 0.2, 0.9, 0.0)
    assert classify_pair_evidence(invalid, cfg).classification == "unknown"
    rigid = _handmade_pair("rigid", cfg)
    local = _handmade_pair("local", cfg)
    label, reason, fraction = classify_survey((rigid, local), cfg)
    assert (label, reason, fraction) == (
        "mixed", "temporal_heterogeneous_deformation", 0.5)

    mostly_unknown = (rigid,) + tuple(
        PairSurveyEvidence(i, i + 1, (), 0.0, np.nan, 0.0)
        for i in range(1, 10)
    )
    label, reason, fraction = classify_survey(
        mostly_unknown,
        CoarseSurveyConfig(
            min_valid_pairs=1, min_classified_pair_fraction=0.60),
    )
    assert (label, reason, fraction) == (
        "unknown", "insufficient_resolved_pair_fraction", 0.0)


def test_record_vote_separates_quiet_evidence_from_image_failure():
    cfg = CoarseSurveyConfig(min_valid_pairs=2, min_active_pairs=2)
    rigid = _handmade_pair("rigid", cfg)
    local = _handmade_pair("local", cfg)
    neutral = dataclasses.replace(
        rigid,
        classification="global_rigid",
        classification_reason="high_quality_neutral_pair",
        evidence_state="neutral",
        motion_median_px=0.01,
        motion_p95_px=0.02,
    )
    local = dataclasses.replace(local, evidence_state="active_classified")
    qc_invalid = PairSurveyEvidence(
        0, 1, (), 0.0, np.nan, 0.0,
        evidence_state="qc_invalid",
    )
    ambiguous = dataclasses.replace(
        local, classification="unknown",
        classification_reason="deformation_evidence_not_separable",
        evidence_state="active_ambiguous",
    )

    label, reason, fraction = classify_survey(
        (neutral,) * 80 + (local,) * 20, cfg)
    assert (label, reason, fraction) == ("local", "stable_local_vote", 1.0)

    label, reason, fraction = classify_survey((neutral,) * 100, cfg)
    assert (label, reason, fraction) == (
        "global_rigid", "high_quality_static_recording", 1.0)

    label, reason, fraction = classify_survey(
        (qc_invalid,) * 80 + (local,) * 20, cfg)
    assert (label, reason, fraction) == (
        "unknown", "insufficient_resolved_pair_fraction", 0.0)

    label, reason, fraction = classify_survey(
        (neutral,) * 50 + (ambiguous,) * 10 + (local,) * 2, cfg)
    assert label == "unknown"
    assert reason == "too_many_ambiguous_active_pairs"


def test_temporally_distinct_active_deformations_are_mixed_not_unknown():
    cfg = CoarseSurveyConfig(min_valid_pairs=2, min_active_pairs=2)
    neutral = dataclasses.replace(
        _handmade_pair("rigid", cfg), evidence_state="neutral",
        classification_reason="high_quality_neutral_pair",
        motion_median_px=0.01, motion_p95_px=0.02,
    )
    uniaxial = dataclasses.replace(
        _handmade_pair("uniaxial", cfg), evidence_state="active_classified")
    local = dataclasses.replace(
        _handmade_pair("local", cfg), evidence_state="active_classified")
    label, reason, fraction = classify_survey(
        (uniaxial,) * 40 + (local,) * 35 + (neutral,) * 25, cfg)
    assert label == "mixed"
    assert reason == "temporal_heterogeneous_deformation"
    assert fraction == pytest.approx(40 / 75)


def test_local_residual_threshold_scales_with_zncc_noise_floor():
    cfg = CoarseSurveyConfig(
        local_residual_min_px=0.06,
        local_residual_noise_scale=1.5,
        local_support_min_fraction=0.05,
        local_support_max_fraction=0.95,
    )
    tiles = []
    for y in np.linspace(0, 100, 7):
        for x in np.linspace(0, 100, 7):
            local = 0.12 if (x - 25) ** 2 + (y - 25) ** 2 < 24 ** 2 else 0.0
            tiles.append(TileMatchEvidence(
                x, y, 1.0 + local, 0.0, 0.99, 20.0, False, True))
    high_quality = classify_pair_evidence(
        PairSurveyEvidence(0, 1, tuple(tiles), 1.0, 0.99, 0.0), cfg)
    noisy_peak = classify_pair_evidence(
        PairSurveyEvidence(0, 1, tuple(tiles), 1.0, 0.90, 0.0), cfg)
    assert high_quality.classification == "local"
    assert high_quality.local_residual_threshold_px == pytest.approx(0.06)
    assert noisy_peak.classification != "local"
    assert noisy_peak.local_residual_threshold_px == pytest.approx(0.15)


class _Loader:
    def __init__(self, frames):
        self.frames = frames
        self.reads = []

    def total_frames(self):
        return len(self.frames)

    def get_frame(self, index):
        self.reads.append(index)
        return self.frames[index]


def test_parallel_zncc_recovers_rigid_shift_and_reads_frames_once():
    rng = np.random.default_rng(20260811)
    base = cv2.GaussianBlur(
        rng.normal(127, 42, (96, 112)).astype(np.float32), (0, 0), 0.8)
    matrix = np.float32([[1, 0, 3], [0, 1, -2]])
    moved = cv2.warpAffine(base, matrix, (base.shape[1], base.shape[0]),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    config = CoarseSurveyConfig(
        tile_size=17, grid_rows=4, grid_cols=4, search_radius=6,
        min_valid_pairs=1, max_workers=2, min_zncc=0.7,
    )
    loader = _Loader([base, moved])
    result = survey_loader_zncc(loader, reference_mode="fixed", config=config)
    assert loader.reads == [0, 1]  # each required frame is read once
    assert result.classification == "global_rigid"
    assert result.diagnostic_only is True and result.authorizes_go is False
    assert result.coverage == pytest.approx(1.0)
    valid = [tile for tile in result.completed_pairs[0].tiles if tile.valid]
    assert np.median([tile.u for tile in valid]) == pytest.approx(3.0, abs=0.1)
    assert np.median([tile.v for tile in valid]) == pytest.approx(-2.0, abs=0.1)


def test_fractional_shift_is_recovered_and_adjacent_reads_are_reused():
    rng = np.random.default_rng(20260812)
    base = cv2.GaussianBlur(
        rng.normal(127, 38, (112, 120)).astype(np.float32), (0, 0), 0.9)
    frames = [base]
    for index in range(1, 4):
        matrix = np.float32([[1, 0, 0.38 * index], [0, 1, -0.27 * index]])
        frames.append(cv2.warpAffine(
            base, matrix, (base.shape[1], base.shape[0]),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
        ))
    loader = _Loader(frames)
    result = survey_loader_zncc(
        loader,
        reference_mode="stateful",
        config=CoarseSurveyConfig(
            tile_size=21, grid_rows=4, grid_cols=4, search_radius=4,
            min_valid_pairs=1, min_zncc=0.7, max_workers=2,
        ),
    )
    assert loader.reads == [0, 1, 2, 3]
    assert result.classification == "global_rigid"
    valid = [
        tile for pair in result.completed_pairs for tile in pair.tiles
        if tile.valid
    ]
    assert np.median([tile.u for tile in valid]) == pytest.approx(0.38, abs=0.16)
    assert np.median([tile.v for tile in valid]) == pytest.approx(-0.27, abs=0.16)

    dual_loader = _Loader(frames)
    fixed, adjacent = survey_loader_zncc_dual(
        dual_loader,
        config=CoarseSurveyConfig(
            tile_size=21, grid_rows=4, grid_cols=4, search_radius=4,
            min_valid_pairs=1, min_zncc=0.7, max_workers=2,
        ),
    )
    assert dual_loader.reads == [0, 1, 2, 3]
    assert fixed.scheduled_pairs == all_pair_schedule(4, "fixed")
    assert adjacent.scheduled_pairs == all_pair_schedule(4, "stateful")
    assert len(fixed.completed_pairs) == len(adjacent.completed_pairs) == 3


def test_rendered_speckle_rigid_uniaxial_local_and_mixed_are_separated():
    rng = np.random.default_rng(20260820)
    base = cv2.GaussianBlur(
        rng.normal(127, 45, (224, 224)).astype(np.float32), (0, 0), 1.2)
    yy, xx = np.mgrid[:224, :224].astype(np.float32)
    centre = 111.5

    def frames(kind):
        output = []
        for index in range(33):
            amplitude = np.sin(2.0 * np.pi * index / 32.0)
            u = np.full_like(xx, 1.8 * amplitude)
            v = np.full_like(yy, -0.8 * amplitude)
            if kind in {"uniaxial", "mixed"}:
                u += 0.012 * amplitude * (xx - centre)
            if kind in {"local", "mixed"}:
                shape = np.exp(
                    -((xx - 75.0) ** 2 + (yy - 120.0) ** 2)
                    / (2.0 * 26.0 ** 2))
                u += 1.8 * amplitude * shape
                v -= amplitude * shape
            output.append(cv2.remap(
                base, xx - u, yy - v, cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT,
            ))
        return output

    config = CoarseSurveyConfig(
        tile_size=21, grid_rows=7, grid_cols=7, search_radius=8,
        max_workers=2, min_valid_pairs=2,
    )
    for kind, expected in (
        ("rigid", "global_rigid"),
        ("uniaxial", "uniaxial"),
        ("local", "local"),
        ("mixed", "mixed"),
    ):
        result = survey_loader_zncc(
            _Loader(frames(kind)), reference_mode="fixed", config=config)
        assert result.classification == expected
        assert result.class_vote_fraction >= 0.80


def test_quiet_interval_with_local_event_is_classified_as_local_or_mixed():
    rng = np.random.default_rng(20260821)
    base = cv2.GaussianBlur(
        rng.normal(127, 43, (160, 160)).astype(np.float32), (0, 0), 1.0)
    yy, xx = np.mgrid[:160, :160].astype(np.float32)
    shape = np.exp(
        -((xx - 58.0) ** 2 + (yy - 94.0) ** 2) / (2.0 * 21.0 ** 2))
    frames = [base.copy() for _ in range(20)]
    for amplitude in (0.6, 1.2, 1.8, 2.4, 3.0):
        frames.append(cv2.remap(
            base,
            xx - amplitude * shape,
            yy + 0.45 * amplitude * shape,
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        ))
    result = survey_loader_zncc(
        _Loader(frames),
        reference_mode="stateful",
        config=CoarseSurveyConfig(
            tile_size=21, grid_rows=7, grid_cols=7, search_radius=6,
            max_workers=2, min_valid_pairs=2,
        ),
    )
    states = [pair.evidence_state for pair in result.completed_pairs]
    assert states.count("neutral") >= 18
    assert states.count("active_classified") >= 2
    assert result.classification in {"local", "mixed"}
    assert result.resolved_pair_fraction >= 0.90
    assert result.qc_invalid_pair_fraction == pytest.approx(0.0)


def test_constant_nan_response_and_boundary_peak_fail_closed(monkeypatch):
    cfg = CoarseSurveyConfig(
        tile_size=9, grid_rows=2, grid_cols=2, search_radius=3,
        min_valid_pairs=1, min_texture_std=1.0,
    )
    constant = np.full((48, 48), 127.0, dtype=np.float32)
    constant_result = survey_loader_zncc(
        _Loader([constant, constant]), config=cfg)
    assert constant_result.classification == "unknown"
    assert constant_result.coverage == 0.0
    assert {tile.reason for tile in constant_result.completed_pairs[0].tiles} == {
        "low_texture"
    }

    textured = np.arange(48 * 48, dtype=np.float32).reshape(48, 48)
    centre = (24, 24)
    monkeypatch.setattr(
        survey_module.cv2, "matchTemplate",
        lambda *_args, **_kwargs: np.full((7, 7), np.nan, dtype=np.float32),
    )
    invalid = survey_module._match_tile(textured, textured, centre, cfg)
    assert invalid.valid is False
    assert invalid.reason == "nonfinite_response"
    assert np.isnan(invalid.u) and np.isnan(invalid.v)
    assert np.isnan(invalid.zncc)

    boundary_response = np.zeros((7, 7), dtype=np.float32)
    boundary_response[3, 0] = 0.95
    monkeypatch.setattr(
        survey_module.cv2, "matchTemplate",
        lambda *_args, **_kwargs: boundary_response,
    )
    boundary = survey_module._match_tile(textured, textured, centre, cfg)
    assert boundary.valid is False
    assert boundary.peak_on_edge is True
    assert boundary.reason == "search_edge"


def test_cancel_returns_incomplete_unknown_diagnostic():
    frames = [np.arange(80 * 80, dtype=np.float32).reshape(80, 80)] * 4
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls > 1

    result = survey_loader_zncc(
        _Loader(frames), config=CoarseSurveyConfig(min_valid_pairs=1),
        cancel_cb=cancelled,
    )
    assert result.cancelled is True
    assert result.classification == "unknown"
    assert result.reason == "survey_cancelled_or_incomplete"
    assert result.authorizes_go is False
