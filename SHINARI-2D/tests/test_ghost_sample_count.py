"""
Test frame-count selection and diagnostics for image-fixed static-layer removal.

K is the selected frame count; N is the available sequence length. Tests cover
explicit and automatic counts, frame/cap limits, and the implementation's memory
estimate (bytes), rather than total process memory.

For the synthetic translated patterns with a fixed dark spot, the dimensionless
ratio compares alternating-frame residual-map RMS with the residual noise scale.
Tests check its value and status labels at selected K values, storage in extra,
and disabling removal after a memory-budget failure. These diagnostics do not
establish estimation accuracy or sufficient sampling for every sequence.
"""
from __future__ import annotations

import numpy as np
import cv2
import pytest

from src.core.dic_engine import DICParameters
from src.core.static_layer import (choose_sample_count, convergence_diagnostic,
                                   maybe_estimate_static_layer)


def _speckle(size, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size)); n = int(size * size / 40)
    img[rng.integers(0, size, n), rng.integers(0, size, n)] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    return (img - img.min()) / (img.max() - img.min()) * 150 + 60


def _shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], borderMode=cv2.BORDER_REFLECT)


def _seq(K, size=140, sweep=14.0, seed=7, contam=True):
    base = _speckle(size, seed)
    yy, xx = np.ogrid[:size, :size]
    dust = (-70.0 * np.exp(-((xx - 70) ** 2 + (yy - 70) ** 2) / (2 * 6 * 6))) if contam else 0.0
    us = np.linspace(-sweep, sweep, K); vs = np.linspace(-sweep / 2, sweep / 2, K)
    return np.stack([np.clip(_shift(base, u, v) + dust, 0, 255).astype(np.uint8)
                     for u, v in zip(us, vs)])


class _Loader:
    def __init__(self, frames): self._f = frames
    def total_frames(self): return len(self._f)
    def get_frame(self, i): return self._f[i] if 0 <= i < len(self._f) else None


class TestChooseSampleCount:
    def test_explicit_is_honored_and_capped(self, monkeypatch):
        monkeypatch.delenv("SHINARI_GHOST_MEM_GB", raising=False)
        assert choose_sample_count(3001, (800, 1280), k_cfg=16) == 16
        assert choose_sample_count(50, (800, 1280), k_cfg=200) == 50   # N-limited

    def test_auto_scales_with_N_within_budget(self, monkeypatch):
        monkeypatch.delenv("SHINARI_GHOST_MEM_GB", raising=False)
        # Large frames: capped by the 8*K+48 stack/statistics phase, below k_max.
        k_big = choose_sample_count(10000, (800, 1280), k_cfg=0, k_max=512)
        pixels = 800 * 1280
        assert k_big == int((2.5e9 - pixels * 48) // (pixels * 8))
        # Short sequence: N-limited
        assert choose_sample_count(80, (800, 1280), k_cfg=0, k_max=512) == 80
        # Small frames + large k_max: can take more samples
        k_small = choose_sample_count(5000, (300, 300), k_cfg=0, k_max=2000)
        assert k_small >= 1000

    def test_kmax_and_hard_cap_are_strict(self, monkeypatch):
        monkeypatch.delenv("SHINARI_GHOST_MEM_GB", raising=False)
        assert choose_sample_count(100, (64, 64), k_cfg=0, k_max=8) == 8
        assert choose_sample_count(5, (64, 64), k_cfg=0, k_max=512) == 5
        assert choose_sample_count(5000, (64, 64), k_cfg=0, k_max=5000) == 2000

    def test_memory_budget_limits_large_frames(self, monkeypatch):
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.5")
        k = choose_sample_count(10000, (800, 1280), k_cfg=0, k_max=2000)
        pixels = 800 * 1280
        assert k == int((0.5e9 - pixels * 48) // (pixels * 8))
        assert max(pixels * (48 + k * 8), pixels * 96) <= 0.5e9

    def test_explicit_count_is_still_memory_capped(self, monkeypatch):
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.14")
        assert choose_sample_count(100, (1000, 1000), k_cfg=50) == 11

    def test_8k_default_is_rejected_when_fixed_workspaces_exceed_budget(self, monkeypatch):
        monkeypatch.delenv("SHINARI_GHOST_MEM_GB", raising=False)
        with pytest.raises(MemoryError):
            choose_sample_count(1000, (8192, 8192), k_cfg=0, k_max=512)

    def test_verification_phase_reserve_is_enforced(self, monkeypatch):
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.095")
        with pytest.raises(MemoryError):
            choose_sample_count(100, (1000, 1000), k_cfg=0, k_max=512)
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.097")
        assert choose_sample_count(100, (1000, 1000), k_cfg=0, k_max=512) == 6

    def test_budget_that_cannot_fit_two_samples_raises(self, monkeypatch):
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.001")
        with pytest.raises(MemoryError):
            choose_sample_count(100, (1024, 1024), k_cfg=0, k_max=512)


class TestConvergence:
    def test_more_frames_improves_ratio(self):
        r_lo = convergence_diagnostic(_seq(24))["ratio"]
        r_hi = convergence_diagnostic(_seq(200))["ratio"]
        assert r_hi < r_lo   # The split-sample diagnostic ratio is lower for this larger synthetic stack.

    def test_low_k_is_nonconverged_high_k_has_converged_diagnostic(self):
        assert convergence_diagnostic(_seq(24))["status"] in ("improving", "limited")
        d_hi = convergence_diagnostic(_seq(400))
        assert d_hi["status"] == "converged"
        assert d_hi["ratio"] < 0.15


class TestEstimateWiring:
    def test_auto_k_and_diag_recorded(self, monkeypatch):
        monkeypatch.delenv("SHINARI_GHOST_MEM_GB", raising=False)
        loader = _Loader(list(_seq(120)))
        p = DICParameters(preprocess_static_layer=True)   # k=0 (automatic), k_max=512
        maybe_estimate_static_layer(p, loader)
        diag = p.extra.get("static_layer_convergence")
        assert diag is not None
        assert diag["k"] == 120           # N=120 < 512 -> uses all frames (automatic scaling)
        assert diag["status"] in ("converged", "improving", "limited")
        assert "static_layer" in p.extra and "static_layer_candidates" in p.extra

    def test_memory_error_disables_removal_and_clears_stale_state(self, monkeypatch):
        monkeypatch.setenv("SHINARI_GHOST_MEM_GB", "0.000001")
        loader = _Loader([np.zeros((64, 64), dtype=np.uint8) for _ in range(3)])
        p = DICParameters(preprocess_static_layer=True)
        p.extra.update({
            "static_layer": np.ones((2, 2)),
            "motion_mask": np.ones((2, 2)),
            "static_layer_candidates": np.ones((2, 2), dtype=bool),
            "static_layer_convergence": {"status": "stale"},
        })

        maybe_estimate_static_layer(p, loader)

        assert not p.preprocess_static_layer
        for key in ("static_layer", "motion_mask", "static_layer_candidates",
                    "static_layer_convergence"):
            assert key not in p.extra
