"""Regression tests for static-layer correction in batch analysis.

Check parameter transport, project-preset diagnostics, estimation cleanup,
stationary synthetic scenes, short sequences, and per-job parameter copies.
The batch-panel checks call parameter helpers directly.

Usage:
    python -m pytest tests/test_static_layer_batch.py -v
"""
from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICParameters
from src.core.static_layer import (
    BACKGROUND_SUPPORT_GATE_VERSION,
    GHOST_CELL_REPAIR_DIAGNOSTICS_KEY,
    MATERIAL_COMOTION_ADVANTAGE_THRESHOLD,
    MATERIAL_COMOTION_CROSSFIT_ANCHOR_SELECTION,
    MATERIAL_COMOTION_CROSSFIT_COMBINATION,
    MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT,
    MATERIAL_COMOTION_CROSSFIT_FOLD_DEFINITION,
    MATERIAL_COMOTION_CROSSFIT_RELIABILITY_SCOPE,
    MATERIAL_COMOTION_GATE_VERSION,
    MATERIAL_COMOTION_MAX_CHECK_FRAMES,
    MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT,
    MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT,
    MATERIAL_COMOTION_MIN_RELIABLE_FRACTION,
    MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX,
    MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION,
    MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT,
    MATERIAL_COMOTION_VALIDATION_STATUS,
    STATIC_LAYER_FAILURE_REASON_KEY,
    STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY,
    STATIC_LAYER_PRODUCT_POLICY_ID,
    STATIC_LAYER_PRODUCT_REGION_DETECT_SIGMA,
    STATIC_LAYER_PRODUCT_REGION_SCALES,
    _STATIC_LAYER_EXECUTION_RESULT_KEYS,
    _small_static_layer_product_diagnostics,
    maybe_estimate_static_layer,
    static_layer_execution_preset,
)


# ------------------------------------------------------------------
# Synthetic data generation (a simplified variant of test_static_layer.py)
# ------------------------------------------------------------------

def _speckle(size=120, seed=7, dens=40, lo=70.0, hi=195.0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n = int(size * size / dens)
    xs = rng.integers(0, size, n)
    ys = rng.integers(0, size, n)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * (hi - lo) + lo
    return img


def _shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img, M, img.shape[::-1], flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def _fixed_dust(size=120, seed=7):
    fixed = np.zeros((size, size), np.float64)
    yy, xx = np.ogrid[:size, :size]
    for (x, y, r, a) in [(40, 50, 6, -60.0), (75, 65, 5, 60.0)]:
        fixed += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * r * r))
    return fixed


def _make_moving_sequence(K=24, size=120, sweep=14.0, seed=7, contam=True):
    """A uint8 frame sequence of moving speckle plus fixed dust."""
    base = _speckle(size, seed=seed)
    fixed = _fixed_dust(size, seed=seed) if contam else np.zeros((size, size))
    us = np.linspace(-sweep, sweep, K)
    vs = np.linspace(-sweep * 0.5, sweep * 0.5, K)
    frames = [
        np.clip(_shift(base, u, v) + fixed, 0, 255).astype(np.uint8)
        for u, v in zip(us, vs)
    ]
    return frames


def _make_static_sequence(K=10, size=120, seed=11, noise_sigma=1.5):
    """A frame sequence in which the specimen does not move at all (static),
    with only a tiny amount of readout noise per frame."""
    base = _speckle(size, seed=seed)
    rng = np.random.default_rng(seed + 1)
    frames = []
    for _ in range(K):
        noisy = base + rng.normal(0.0, noise_sigma, base.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return frames


class _FakeLoader:
    def __init__(self, frames):
        self._f = frames

    def total_frames(self):
        return len(self._f)

    def get_frame(self, i):
        return self._f[i]


# ------------------------------------------------------------------
# a. Batch picklable dict round-trip
# ------------------------------------------------------------------

class TestBatchParamsDictRoundtrip:
    _KEYS = (
        "preprocess_static_layer",
        "preprocess_static_layer_strength",
        "preprocess_static_layer_method",
        "preprocess_static_layer_k",
        "preprocess_static_layer_k_max",
        "preprocess_static_layer_lo_ratio",
        "preprocess_static_layer_hi_ratio",
        "preprocess_static_layer_detect_sigma",
    )

    def test_params_to_picklable_dict_contains_ghost_keys(self):
        from src.gui.batch_panel import _params_to_picklable_dict

        params = DICParameters(
            preprocess_static_layer=True,
            preprocess_static_layer_strength=0.7,
            preprocess_static_layer_method="percentile",
            preprocess_static_layer_k=16,
            preprocess_static_layer_k_max=256,
            preprocess_static_layer_lo_ratio=0.3,
            preprocess_static_layer_hi_ratio=0.55,
            preprocess_static_layer_detect_sigma=3.5,
        )
        d = _params_to_picklable_dict(params)
        for k in self._KEYS:
            assert k in d, f"missing key: {k}"
        assert d["preprocess_static_layer"] is True
        assert d["preprocess_static_layer_strength"] == pytest.approx(0.7)
        assert d["preprocess_static_layer_method"] == "percentile"
        assert d["preprocess_static_layer_k"] == 16
        assert d["preprocess_static_layer_k_max"] == 256
        assert d["preprocess_static_layer_lo_ratio"] == pytest.approx(0.3)
        assert d["preprocess_static_layer_hi_ratio"] == pytest.approx(0.55)
        assert d["preprocess_static_layer_detect_sigma"] == pytest.approx(3.5)

    def test_params_to_picklable_dict_reconstructs_via_subprocess_ctor(self):
        """DICParameters is reconstructed with the same expression _run_one_job_in_subprocess uses."""
        from src.gui.batch_panel import _params_to_picklable_dict

        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_k=8,
                                preprocess_static_layer_k_max=384)
        d = _params_to_picklable_dict(params)
        rebuilt = DICParameters(**{k: v for k, v in d.items() if v is not None})
        assert rebuilt.preprocess_static_layer is True
        assert rebuilt.preprocess_static_layer_k == 8
        assert rebuilt.preprocess_static_layer_k_max == 384

    def test_build_dicproj_preset_contains_ghost_keys(self):
        from src.gui.batch_panel import _build_dicproj_preset, _params_to_picklable_dict

        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_strength=0.42,
                                preprocess_static_layer_k_max=320)
        params_dict = _params_to_picklable_dict(params)
        preset = _build_dicproj_preset(
            params_dict=params_dict,
            job_dict={"fps": 100.0, "start_frame": 0, "end_frame": 10, "step": 1},
        )
        assert preset["preprocess_static_layer"] is True
        assert preset["preprocess_static_layer_strength"] == pytest.approx(0.42)
        assert preset["preprocess_static_layer_k_max"] == 320

    def test_effective_failure_overrides_requested_project_preset(self):
        params = DICParameters(preprocess_static_layer=False)
        params.extra[STATIC_LAYER_FAILURE_REASON_KEY] = (
            "RuntimeError: simulated read failure"
        )
        requested = {"preprocess_static_layer": True, "keep": 1}

        actual = static_layer_execution_preset(requested, params)

        assert requested["preprocess_static_layer"] is True
        assert actual["preprocess_static_layer"] is False
        assert actual[STATIC_LAYER_FAILURE_REASON_KEY].startswith("RuntimeError:")
        assert actual["keep"] == 1

    def test_execution_preset_retains_small_repair_diagnostics(self):
        params = DICParameters(preprocess_static_layer=True)
        diagnostics = {
            "version": 1,
            "status": "no_intervention",
            "n_frames": 12,
            "candidate_pixels": 40,
            "identified_frame_cells": 0,
            "identified_union_cells": 0,
            "repair_attempted": False,
            "repair_applied": False,
            "failure_reason": None,
            "exception_type": None,
        }
        params.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] = diagnostics

        actual = static_layer_execution_preset(
            {
                "preprocess_static_layer": True,
                GHOST_CELL_REPAIR_DIAGNOSTICS_KEY: {"status": "stale"},
            },
            params,
        )

        assert actual[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] == diagnostics
        assert actual[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] is not diagnostics

    def test_execution_preset_removes_stale_repair_diagnostics(self):
        params = DICParameters(preprocess_static_layer=True)

        actual = static_layer_execution_preset(
            {
                "preprocess_static_layer": True,
                GHOST_CELL_REPAIR_DIAGNOSTICS_KEY: {"status": "stale"},
            },
            params,
        )

        assert GHOST_CELL_REPAIR_DIAGNOSTICS_KEY not in actual

    def test_resolve_params_restores_ghost_flag_from_override_preset(self, qtbot=None):
        """BatchAnalysisPanel._resolve_params restores preprocess_static_layer
        from the override preset through a direct panel-method call."""
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src.gui.batch_panel import BatchAnalysisPanel

        app = QApplication.instance() or QApplication([])
        panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
        panel._override_preset = {
            "method": "TplMatch",
            "preprocess_static_layer": True,
            "preprocess_static_layer_k": 12,
            "preprocess_static_layer_k_max": 448,
            "preprocess_static_layer_method": "percentile",
        }
        params = panel._resolve_params()
        assert params.preprocess_static_layer is True
        assert params.preprocess_static_layer_k == 12
        assert params.preprocess_static_layer_k_max == 448
        assert params.preprocess_static_layer_method == "percentile"
        panel.deleteLater()

    def test_thread_params_transport_contains_ghost_keys(self):
        """The shared transport helper includes static-layer settings from a thread."""
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src.gui.batch_panel import BatchAnalysisThread, BatchJob
        from pathlib import Path

        app = QApplication.instance() or QApplication([])
        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_k=20)
        jobs = [
            BatchJob(path=Path("dummy1.avi"), fps=100.0, start_frame=0,
                     end_frame=10, step=1, n_source_frames=10),
            BatchJob(path=Path("dummy2.avi"), fps=100.0, start_frame=0,
                     end_frame=10, step=1, n_source_frames=10),
        ]
        thread = BatchAnalysisThread(
            jobs=jobs, params=params, save_root=Path("."), max_workers=2,
        )
        # Call the transport helper used by _run_parallel.
        from src.gui.batch_panel import _params_to_picklable_dict
        d = _params_to_picklable_dict(thread._params)
        assert d["preprocess_static_layer"] is True
        assert d["preprocess_static_layer_k"] == 20
        thread.deleteLater()


# ------------------------------------------------------------------
# b. Basic behavior of maybe_estimate_static_layer
# ------------------------------------------------------------------

class TestMaybeEstimateStaticLayer:
    @staticmethod
    def _seed_stale_execution_results(params):
        for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS:
            params.extra[key] = {"stale_key": key}

    def test_execution_result_key_set_is_complete(self):
        assert set(_STATIC_LAYER_EXECUTION_RESULT_KEYS) == {
            STATIC_LAYER_FAILURE_REASON_KEY,
            GHOST_CELL_REPAIR_DIAGNOSTICS_KEY,
            STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY,
            "static_layer",
            "motion_mask",
            "static_layer_candidates",
            "static_layer_candidates_raw",
            "static_layer_verified",
            "static_layer_verification",
            "static_layer_candidate_min_overlap_fraction",
            "static_layer_min_correlation_deficit",
            "static_layer_convergence",
        }

    def test_requested_comotion_indices_alone_are_not_a_complete_policy(self):
        extra = {
            "static_layer_verification": {
                "product_policy": {
                    "policy_id": "legacy_base_policy",
                    "region_scales": [3.0, 5.0],
                    "region_detect_sigma": 4.0,
                    "legacy_detect_sigma": 4.0,
                    "source_clip_sigma": 4.0,
                    "region_candidate_pixel_count": 0,
                    "combined_candidate_pixel_count": 0,
                    "background_support_gate_version": 2,
                    "check_frame_indices": [1, 2, 3, 4],
                    "details_mode": "lightweight",
                    "material_comotion_requested_check_frame_indices": [1],
                },
                "whole_stack_background_support": {
                    "passed": False,
                    "reason": "no_component_passed_before_whole_stack_gate",
                },
            },
        }

        assert _small_static_layer_product_diagnostics(extra) is None

    def test_disabled_flag_clears_all_stale_execution_results(self):
        params = DICParameters(preprocess_static_layer=False)
        self._seed_stale_execution_results(params)
        params.extra["unrelated"] = "must remain"
        loader = _FakeLoader(_make_moving_sequence(K=12))
        maybe_estimate_static_layer(params, loader)
        assert all(
            key not in params.extra
            for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS
        )
        assert params.extra["unrelated"] == "must remain"
        saved = static_layer_execution_preset(
            {
                "preprocess_static_layer": True,
                STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY: {
                    "policy_id": "stale",
                },
                "static_layer": np.ones((2, 2), dtype=np.float32),
            },
            params,
        )
        assert saved["preprocess_static_layer"] is False
        assert STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY not in saved
        assert "static_layer" not in saved

    def test_enabled_sets_extra_delta_and_mask(self):
        frames = _make_moving_sequence(K=20, contam=True)
        loader = _FakeLoader(frames)
        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_k=16)
        params.extra[STATIC_LAYER_FAILURE_REASON_KEY] = "stale failure"
        params.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] = {
            "status": "repaired",
        }
        maybe_estimate_static_layer(params, loader)
        assert params.preprocess_static_layer is True   # the flag stays set on success
        assert STATIC_LAYER_FAILURE_REASON_KEY not in params.extra
        assert GHOST_CELL_REPAIR_DIAGNOSTICS_KEY not in params.extra
        assert "static_layer" in params.extra
        assert "motion_mask" in params.extra
        verification = params.extra["static_layer_verification"]
        policy = verification["product_policy"]
        assert policy["policy_id"] == STATIC_LAYER_PRODUCT_POLICY_ID
        assert policy["region_scales"] == [3.0, 5.0]
        assert policy["region_detect_sigma"] == 4.0
        assert policy["legacy_detect_sigma"] == 4.0
        assert policy["source_clip_sigma"] == 4.0
        assert policy["background_support_gate_version"] == (
            BACKGROUND_SUPPORT_GATE_VERSION
        )
        assert policy["details_mode"] == "lightweight"
        assert policy["check_frame_indices"] == verification["check_frame_indices"]
        assert len(policy["check_frame_indices"]) == 4
        assert len(set(policy["check_frame_indices"])) == 4
        assert all(type(value) is int for value in policy["check_frame_indices"])
        delta = params.extra["static_layer"]
        mask = params.extra["motion_mask"]
        assert delta.shape == (120, 120)
        assert mask.shape == (120, 120)
        # Candidate estimation precedes the whole-stack acceptance gate.
        # Rejection at that gate clears the correction and candidate mask.
        assert policy["combined_candidate_pixel_count"] > 0
        assert policy["combined_candidate_pixel_count"] == int(
            np.count_nonzero(params.extra["static_layer_candidates_raw"])
        )
        assert policy["region_candidate_pixel_count"] <= (
            policy["combined_candidate_pixel_count"]
        )
        saved_diagnostics = static_layer_execution_preset(
            {"preprocess_static_layer": True}, params,
        )[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY]
        for key, value in policy.items():
            assert saved_diagnostics[key] == value
        final_gate = verification["whole_stack_background_support"]
        assert saved_diagnostics["whole_stack_gate_passed"] is (
            final_gate["passed"]
        )
        assert saved_diagnostics["whole_stack_gate_reason"] == (
            final_gate["reason"]
        )
        assert not any(
            isinstance(value, np.ndarray)
            for value in saved_diagnostics.values()
        )
        if verification["whole_stack_background_support"]["passed"]:
            assert float(np.max(np.abs(delta))) > 5.0
        else:
            assert not np.any(delta)
            assert not np.any(params.extra["static_layer_candidates"])

    def test_backend_policy_is_explicitly_forwarded_and_diagnosed(
        self, monkeypatch,
    ):
        import src.core.static_layer as static_layer_module

        captured = {}

        def fake_build(stack, **kwargs):
            assert all(
                key not in params.extra
                for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS
            )
            captured.update(kwargs)
            shape = stack.shape[1:]
            zeros = np.zeros(shape, dtype=np.float32)
            return zeros, np.ones(shape, dtype=np.float32), {
                "residual": zeros,
                "noise_map": np.ones(shape, dtype=np.float32),
                "details_mode": "lightweight",
                "region_settings": {"source_clip_sigma": 4.0},
                "region_candidate_pixel_count": 123,
                "combined_candidate_pixel_count": 456,
            }

        def fake_verify(_loader, delta, **_kwargs):
            return delta, np.zeros_like(delta, dtype=bool), {
                "version": 4,
                "check_frame_indices": [2, 3, 5, 7],
                "material_comotion_requested_check_frame_indices": list(
                    range(1, 24)
                ),
                "material_comotion_check_frame_indices": [
                    value for value in range(1, 24) if value != 7
                ],
                "whole_stack_background_support": {
                    "gate_version": BACKGROUND_SUPPORT_GATE_VERSION,
                    "passed": False,
                    "reason": "no_candidate_components",
                },
            }

        monkeypatch.setattr(
            static_layer_module, "build_static_correction_from_stack", fake_build,
        )
        monkeypatch.setattr(
            static_layer_module, "verify_static_blobs", fake_verify,
        )
        params = DICParameters(
            preprocess_static_layer=True, preprocess_static_layer_k=8,
        )
        self._seed_stale_execution_results(params)
        maybe_estimate_static_layer(
            params, _FakeLoader(_make_moving_sequence(K=8, contam=True)),
        )

        assert captured["region_scales"] == STATIC_LAYER_PRODUCT_REGION_SCALES
        assert captured["region_detect_sigma"] == (
            STATIC_LAYER_PRODUCT_REGION_DETECT_SIGMA
        )
        assert captured["return_details"] is True
        assert captured["lightweight_details"] is True
        policy = params.extra["static_layer_verification"]["product_policy"]
        assert policy == {
            "policy_id": STATIC_LAYER_PRODUCT_POLICY_ID,
            "region_scales": [3.0, 5.0],
            "region_detect_sigma": 4.0,
            "legacy_detect_sigma": 4.0,
            "source_clip_sigma": 4.0,
            "region_candidate_pixel_count": 123,
            "combined_candidate_pixel_count": 456,
            "background_support_gate_version": BACKGROUND_SUPPORT_GATE_VERSION,
            "material_comotion_gate_version": MATERIAL_COMOTION_GATE_VERSION,
            "material_comotion_advantage_threshold": (
                MATERIAL_COMOTION_ADVANTAGE_THRESHOLD
            ),
            "material_comotion_max_check_frames": (
                MATERIAL_COMOTION_MAX_CHECK_FRAMES
            ),
            "material_comotion_required_check_frame_count": (
                MATERIAL_COMOTION_REQUIRED_CHECK_FRAME_COUNT
            ),
            "material_comotion_min_reliable_fraction": (
                MATERIAL_COMOTION_MIN_RELIABLE_FRACTION
            ),
            "material_comotion_min_reliable_check_count": (
                MATERIAL_COMOTION_MIN_RELIABLE_CHECK_COUNT
            ),
            "material_comotion_required_coverage_fraction": (
                MATERIAL_COMOTION_REQUIRED_COVERAGE_FRACTION
            ),
            "material_comotion_min_trajectory_span_px": (
                MATERIAL_COMOTION_MIN_TRAJECTORY_SPAN_PX
            ),
            "material_comotion_crossfit_fold_count": (
                MATERIAL_COMOTION_CROSSFIT_FOLD_COUNT
            ),
            "material_comotion_min_crossfit_partition_count": (
                MATERIAL_COMOTION_MIN_CROSSFIT_PARTITION_COUNT
            ),
            "material_comotion_crossfit_definition": (
                MATERIAL_COMOTION_CROSSFIT_FOLD_DEFINITION
            ),
            "material_comotion_crossfit_anchor_selection": (
                MATERIAL_COMOTION_CROSSFIT_ANCHOR_SELECTION
            ),
            "material_comotion_crossfit_combination": (
                MATERIAL_COMOTION_CROSSFIT_COMBINATION
            ),
            "material_comotion_crossfit_reliability_scope": (
                MATERIAL_COMOTION_CROSSFIT_RELIABILITY_SCOPE
            ),
            "material_comotion_requested_check_frame_indices": list(
                range(1, 24)
            ),
            "material_comotion_check_frame_indices": [
                value for value in range(1, 24) if value != 7
            ],
            "material_comotion_validation_status": (
                MATERIAL_COMOTION_VALIDATION_STATUS
            ),
            "check_frame_indices": [2, 3, 5, 7],
            "details_mode": "lightweight",
        }
        saved = static_layer_execution_preset(
            {
                "preprocess_static_layer": True,
                STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY: {
                    "policy_id": "stale",
                },
                "static_layer": np.ones((2, 2), dtype=np.float32),
                "static_layer_verification": {
                    "large_debug_array": np.ones((2, 2), dtype=np.float32),
                },
            },
            params,
        )
        assert saved[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY] == {
            **policy,
            "whole_stack_gate_passed": False,
            "whole_stack_gate_reason": "no_candidate_components",
        }
        assert "static_layer" not in saved
        assert "static_layer_verification" not in saved
        assert not any(
            isinstance(value, np.ndarray)
            for value in saved[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY].values()
        )

    def test_estimation_failure_disables_flag_and_cleans_extra(self):
        """A frame-read exception disables correction and clears stale results."""

        class _BrokenLoader:
            def total_frames(self):
                return 10

            def get_frame(self, i):
                raise RuntimeError("simulated read failure")

        params = DICParameters(preprocess_static_layer=True)
        params.extra["stale"] = "should remain"  # unrelated keys may remain
        self._seed_stale_execution_results(params)
        maybe_estimate_static_layer(params, _BrokenLoader())
        assert params.preprocess_static_layer is False
        assert all(
            key not in params.extra
            for key in _STATIC_LAYER_EXECUTION_RESULT_KEYS
            if key != STATIC_LAYER_FAILURE_REASON_KEY
        )
        assert params.extra.get("stale") == "should remain"
        reason = params.extra[STATIC_LAYER_FAILURE_REASON_KEY]
        assert "RuntimeError" in reason
        assert "simulated read failure" in reason
        saved = static_layer_execution_preset(
            {
                "preprocess_static_layer": True,
                STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY: {
                    "policy_id": "stale",
                },
                "static_layer_candidates": np.ones((2, 2), dtype=bool),
            },
            params,
        )
        assert saved["preprocess_static_layer"] is False
        assert saved[STATIC_LAYER_FAILURE_REASON_KEY] == reason
        assert STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY not in saved
        assert "static_layer_candidates" not in saved


# ------------------------------------------------------------------
# c. Correction and motion mask on a stationary synthetic scene
# ------------------------------------------------------------------

class TestAllStaticScene:
    def test_static_scene_motion_mask_near_zero(self):
        """The stationary fixture has a low mean mask and few values above 0.5."""
        frames = _make_static_sequence(K=16)
        loader = _FakeLoader(frames)
        params = DICParameters(preprocess_static_layer=True)
        maybe_estimate_static_layer(params, loader)
        mask = params.extra["motion_mask"]
        # Limit the mean mask and the fraction of values above 0.5.
        assert float(np.mean(mask)) < 0.05
        assert float(np.mean(mask > 0.5)) < 0.02

    def test_static_scene_subtraction_is_effectively_noop(self):
        """Even using the delta/mask estimated from an all-static scene, the
        subtracted image is nearly unchanged from the original (gated by
        mask~=0, so it is effectively not applied)."""
        from src.core.static_layer import subtract_static_layer

        frames = _make_static_sequence(K=16)
        loader = _FakeLoader(frames)
        params = DICParameters(preprocess_static_layer=True)
        maybe_estimate_static_layer(params, loader)
        delta = params.extra["static_layer"]
        mask = params.extra["motion_mask"]
        img = frames[0]
        out = subtract_static_layer(img, delta, mask, 1.0)
        diff = np.abs(out.astype(np.float64) - img.astype(np.float64))
        assert float(np.mean(diff)) < 0.5
        assert float(np.max(diff)) < 5.0


# ------------------------------------------------------------------
# d. Estimation with two or three available frames
# ------------------------------------------------------------------

class TestSmallKDegenerate:
    @pytest.mark.parametrize("k", [2, 3])
    def test_small_k_runs_without_exception(self, k):
        frames = _make_moving_sequence(K=max(k, 8), contam=True)
        # Provide only two or three frames to the loader.
        loader = _FakeLoader(frames[:k] if len(frames) >= k else frames)
        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_k=k)
        maybe_estimate_static_layer(params, loader)
        # Check result keys on success and cleanup when correction is disabled.
        if params.preprocess_static_layer:
            assert "static_layer" in params.extra
            assert "motion_mask" in params.extra
        else:
            assert "static_layer" not in params.extra

    @pytest.mark.parametrize("k", [2, 3])
    def test_small_k_clean_correction_fraction_below_limit(self, k):
        """If enabled, nonzero corrections cover less than 90% of the clean fixture."""
        frames = _make_moving_sequence(K=max(k, 6), contam=False)
        loader = _FakeLoader(frames[:k])
        params = DICParameters(preprocess_static_layer=True,
                                preprocess_static_layer_k=k)
        maybe_estimate_static_layer(params, loader)
        if params.preprocess_static_layer:
            delta = params.extra["static_layer"]
            # Measure the fraction of pixels with a nonzero correction.
            frac_detected = float(np.mean(np.abs(delta) > 1e-6))
            assert frac_detected < 0.9


# ------------------------------------------------------------------
# e. Independent parameter copies for separate jobs
# ------------------------------------------------------------------

class TestJobIsolation:
    def test_deepcopy_prevents_cross_job_contamination(self):
        """Using the same pattern as _run_serial (duplicating params per
        job), the delta/mask from job 1 must not leak into job 2's params.extra.
        """
        shared_params = DICParameters(preprocess_static_layer=True,
                                       preprocess_static_layer_k=12)

        frames_a = _make_moving_sequence(K=16, seed=1, contam=True)
        frames_b = _make_moving_sequence(K=16, seed=2, contam=False)

        job_params_a = copy.deepcopy(shared_params)
        maybe_estimate_static_layer(job_params_a, _FakeLoader(frames_a))

        job_params_b = copy.deepcopy(shared_params)
        maybe_estimate_static_layer(job_params_b, _FakeLoader(frames_b))

        # the shared original object is not contaminated
        assert "static_layer" not in shared_params.extra
        assert "motion_mask" not in shared_params.extra
        # extra for the two jobs is independent (not the same object)
        assert job_params_a.extra is not job_params_b.extra
        if "static_layer" in job_params_a.extra and "static_layer" in job_params_b.extra:
            assert job_params_a.extra["static_layer"] is not job_params_b.extra["static_layer"]
