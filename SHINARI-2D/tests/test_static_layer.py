"""
test_static_layer.py
====================
Verify video-based static-layer removal of detector-fixed contamination
("ghost removal").

Checks, each on its own synthetic input:
  1. With preprocess_static_layer=False, the input is returned unchanged
     (the same object)
  2. In a synthetic moving-speckle and contamination sequence, static-layer
     delta exceeds 8 intensity levels in magnitude at the planted dot centers.
     In a separate half-moving stack, the mean intensity-variation weight is
     high in the moving half
  3. Subtraction preserves the tested uint8 shape/dtype and float32 dtype;
     the float32 result matches subtraction by 10 intensity levels
  4. In the clean synthetic sequence, median displacement error and mean
     correlation remain within the stated tolerances
  5. The mean motion mask is below 0.25 in the stationary image half
  6. params.extra['static_layer'] and ['motion_mask'] survive a pickle
     round-trip
  7. In one constructed contamination case, displacement error decreases
     strongly in the contaminated band within a clean-region error tolerance
     of 0.15 pixels. This regression test does not guarantee results for
     arbitrary recordings.

Usage:
    python -m pytest tests/test_static_layer.py -v -s
"""
from __future__ import annotations

import pickle

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, preprocess_for_dic
from src.core.static_layer import (
    build_static_correction_from_stack,
    compute_motion_confidence_from_stack,
    sample_stack,
    subtract_static_layer,
    verify_static_blobs,
)

SIZE = 260
BAND = (60, 200)                      # y range of the contamination band
# Each tuple is (x, y, sigma_px, amplitude).
DOTS = [(90, 110, 7, -80.0), (150, 90, 6, -80.0),
        (120, 170, 8, 70.0), (185, 160, 6, 70.0)]   # sharp fixed dust (both bright and dark)


# ------------------------------------------------------------------
# Synthetic data generation
# ------------------------------------------------------------------

def _speckle(size=SIZE, seed=7, dens=40, lo=70.0, hi=195.0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n = int(size * size / dens)
    xs = rng.integers(0, size, n); ys = rng.integers(0, size, n)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * (hi - lo) + lo
    return img  # float


def _shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def _fixed_contamination(size=SIZE, gain=1.2, seed=7):
    """Detector-fixed static contamination (an additive map): sharp dust points
    plus a zero-mean fixed speckle-like fixed texture band.

    The fixed texture uses the speckle generator with a separate seed. Its
    standard deviation is scaled by `gain` and its mean is removed before
    applying the band mask. Frames are clipped to uint8 in _make_sequence.
    """
    fixed = np.zeros((size, size), np.float64)
    yy, xx = np.ogrid[:size, :size]
    for (x, y, r, a) in DOTS:
        fixed += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * r * r))
    base_contrast = float(_speckle(size, seed=seed).std())
    ft = _speckle(size, seed=seed + 99, dens=45)
    ft = ft - ft.mean()
    ft = ft / (ft.std() + 1e-6) * base_contrast * gain
    band = np.zeros((size, size), np.float64)
    band[BAND[0]:BAND[1], 40:size - 40] = 1.0
    band = cv2.GaussianBlur(band, (0, 0), 8.0)
    fixed += ft * band
    return fixed


def _make_sequence(K=24, size=SIZE, sweep=16.0, seed=7, contam=True, gain=1.2):
    """Return a uint8 frame sequence of moving (swept) speckle plus static
    contamination, along with the per-frame displacement."""
    base = _speckle(size, seed=seed)
    fixed = _fixed_contamination(size, gain=gain, seed=seed) if contam else np.zeros((size, size))
    us = np.linspace(-sweep, sweep, K)
    vs = np.linspace(-sweep * 0.5, sweep * 0.5, K)
    frames = [np.clip(_shift(base, u, v) + fixed, 0, 255).astype(np.uint8)
              for u, v in zip(us, vs)]
    return frames, us, vs


def _make_region_gate_stack(kind="clean", seed=22):
    """Synthetic stack for the optional weak-region detector only."""
    size = 160
    n_frames = 12
    rng = np.random.default_rng(seed)
    stack = (
        100.0 + rng.normal(0.0, 5.0, (n_frames, size, size))
    ).astype(np.float32)
    yy, xx = np.mgrid[:size, :size]
    gaussian = np.exp(
        -((xx - 80.0) ** 2 + (yy - 80.0) ** 2) / (2.0 * 10.0 ** 2)
    ).astype(np.float32)

    if kind == "gaussian":
        stack += 3.0 * gaussian
    elif kind == "streak":
        streak = (
            np.exp(-((yy - 80.0) ** 2) / (2.0 * 3.0 ** 2))
            * np.exp(
                -np.maximum(np.abs(xx - 80.0) - 50.0, 0.0) ** 2
                / (2.0 * 3.0 ** 2)
            )
        ).astype(np.float32)
        stack += 2.5 * streak
    elif kind == "sign_mismatch":
        stack[0::2] += 5.0 * gaussian
        stack[1::2] -= 3.0 * gaussian
    elif kind == "one_half":
        stack[0::2] += 5.0 * gaussian
    elif kind == "isolated_peak":
        stack[:, 80, 80] += 60.0
    elif kind != "clean":
        raise ValueError(kind)
    return stack


class _FakeLoader:
    def __init__(self, frames):
        self._f = frames
    def total_frames(self):
        return len(self._f)
    def get_frame(self, i):
        return self._f[i]


# ------------------------------------------------------------------
# 1. No-op
# ------------------------------------------------------------------

class TestNoOp:
    def test_disabled_is_noop(self):
        img = _speckle().astype(np.uint8)
        assert preprocess_for_dic(img, DICParameters()) is img

    def test_flag_on_but_no_layer_is_noop(self):
        img = _speckle().astype(np.uint8)
        p = DICParameters(preprocess_static_layer=True)
        assert preprocess_for_dic(img, p) is img   # safely a no-op when extra has no layer


# ------------------------------------------------------------------
# 2/5. Estimation and motion-confidence mask
# ------------------------------------------------------------------

class TestEstimation:
    def test_delta_recovers_planted_contamination(self):
        frames, _, _ = _make_sequence(contam=True)
        stack = np.stack([f.astype(np.float32) for f in frames], 0)
        delta, mask = build_static_correction_from_stack(stack)
        for (x, y, _r, a) in DOTS:
            assert abs(delta[y, x]) > 8.0, f"dot ({x},{y}) delta={delta[y,x]:.1f}"
        # a corner away from the contamination band and dust should have delta ~= 0
        # (real signal must not be mistaken for the static layer)
        assert abs(delta[15, 245]) < 6.0

    def test_clean_sequence_delta_small(self):
        frames, _, _ = _make_sequence(contam=False)
        stack = np.stack([f.astype(np.float32) for f in frames], 0)
        delta, _ = build_static_correction_from_stack(stack)
        # no contamination + sweep -> the detection gate keeps delta near 0
        # (does not inject residual speckle)
        assert float(np.mean(np.abs(delta) > 1e-6)) < 0.01
        assert float(np.median(np.abs(delta))) < 1.0

    def test_motion_mask_gates_low_motion(self):
        size = 200
        base = _speckle(size, seed=3)
        K = 20
        stack = np.empty((K, size, size), np.float32)
        for k, u in enumerate(np.linspace(-12, 12, K)):
            moving = _shift(base, u, 0.0)
            f = base.copy()
            f[:size // 2] = moving[:size // 2]   # only the top half moves
            stack[k] = f
        mask = compute_motion_confidence_from_stack(stack)
        top = float(mask[:size // 2].mean()); bot = float(mask[size // 2:].mean())
        assert top > 0.6 and bot < 0.25, f"top={top:.2f} bot={bot:.2f}"


class TestOptionalMultiscaleRegionGate:
    _kwargs = dict(
        detect_sigma=4.0,
        dilate=0,
        min_area=4,
        baseline_size=61,
        return_details=True,
    )
    _region_kwargs = dict(
        region_scales=(3.0, 5.0),
        region_detect_sigma=4.0,
    )

    def test_weak_broad_gaussian_and_streak_are_aggregated_without_lowering_4sigma(self):
        for kind, seed in (("gaussian", 22), ("streak", 321)):
            stack = _make_region_gate_stack(kind, seed=seed)
            legacy_delta, legacy_motion, legacy_details = (
                build_static_correction_from_stack(stack, **self._kwargs)
            )
            region_delta, region_motion, details = (
                build_static_correction_from_stack(
                    stack, **self._kwargs, **self._region_kwargs,
                )
            )

            # The legacy raw 4-sigma route remains untouched and has no accepted
            # connected component.  Spatial aggregation supplies the candidate.
            assert not np.any(legacy_delta), kind
            assert details["region_mask"][80, 80], kind
            assert int(details["region_mask"].sum()) > 100, kind
            assert np.count_nonzero(region_delta) > 100, kind
            np.testing.assert_array_equal(region_motion, legacy_motion)
            np.testing.assert_array_equal(
                details["residual"], legacy_details["residual"],
            )
            np.testing.assert_array_equal(
                details["noise_map"], legacy_details["noise_map"],
            )

            assert details["region_score"].shape == (2, 3, 160, 160)
            assert details["region_noise"].shape == (2, 3, 160, 160)
            assert details["region_scale_mask"].shape == (2, 160, 160)
            assert np.all(np.isfinite(details["region_score"]))
            assert np.all(details["region_noise"] > 0.0)
            assert details["region_settings"] == {
                "scales": [3.0, 5.0],
                "detect_sigma": 4.0,
                "split_order": ["full", "odd", "even"],
                "boundary_exclusion_sigma": 3.0,
                "source_clip_sigma": 4.0,
                "score_interpretation": "robust_screening_score_not_p_value",
                "multiple_scale_correction": "none",
                "eligible": True,
            }

    def test_clean_noise_does_not_create_a_region_candidate(self):
        # Check ten deterministic noise realizations with boundary exclusion.
        for seed in range(10):
            stack = _make_region_gate_stack("clean", seed=seed)
            delta, _, details = build_static_correction_from_stack(
                stack, **self._kwargs, **self._region_kwargs,
            )
            assert not np.any(details["region_mask"]), seed
            assert not np.any(delta), seed

    def test_split_sign_disagreement_is_rejected_even_when_all_scores_are_large(self):
        stack = _make_region_gate_stack("sign_mismatch")
        delta, _, details = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
        )

        # At scale=5 all three fields clear 4 sigma, but even has the opposite
        # sign.  Threshold exceedance alone must therefore be insufficient.
        scores = details["region_score"][1, :, 80, 80]
        assert np.all(np.abs(scores) > 4.0)
        assert scores[0] > 0.0 and scores[1] > 0.0 and scores[2] < 0.0
        assert not np.any(details["region_mask"])
        assert not np.any(delta)

    def test_feature_present_in_only_one_split_is_rejected(self):
        stack = _make_region_gate_stack("one_half")
        delta, _, details = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
        )

        scores = details["region_score"][1, :, 80, 80]
        assert abs(float(scores[0])) > 4.0
        assert abs(float(scores[1])) > 4.0
        assert abs(float(scores[2])) < 4.0
        assert not np.any(details["region_mask"])
        assert not np.any(delta)

    def test_small_isolated_peak_is_not_promoted_by_the_region_route(self):
        stack = _make_region_gate_stack("isolated_peak")
        delta, _, details = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
        )

        raw_score = (
            details["residual"][80, 80] / details["noise_map"][80, 80]
        )
        assert abs(float(raw_score)) > 4.0
        assert not np.any(details["region_mask"])
        # The shared minimum-area filter also keeps the single-pixel legacy hit
        # out of the correction map.
        assert not np.any(delta)

    def test_empty_region_scales_are_bit_identical_to_the_legacy_default(self):
        stack = _make_region_gate_stack("gaussian")
        default = build_static_correction_from_stack(stack, **self._kwargs)
        explicit_empty = build_static_correction_from_stack(
            stack, **self._kwargs, region_scales=(),
        )

        np.testing.assert_array_equal(default[0], explicit_empty[0])
        np.testing.assert_array_equal(default[1], explicit_empty[1])
        assert default[2].keys() == explicit_empty[2].keys()
        assert "region_mask" not in default[2]
        for key in default[2]:
            np.testing.assert_array_equal(default[2][key], explicit_empty[2][key])

    def test_lightweight_region_details_match_results_without_debug_tensors(self):
        stack = _make_region_gate_stack("gaussian")
        debug_delta, debug_motion, debug = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
        )
        light_delta, light_motion, light = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
            lightweight_details=True,
        )

        np.testing.assert_array_equal(light_delta, debug_delta)
        np.testing.assert_array_equal(light_motion, debug_motion)
        np.testing.assert_array_equal(light["residual"], debug["residual"])
        np.testing.assert_array_equal(light["noise_map"], debug["noise_map"])
        assert light["region_settings"] == debug["region_settings"]
        assert light["details_mode"] == "lightweight"
        assert light["region_candidate_pixel_count"] == int(
            np.count_nonzero(debug["region_mask"])
        )
        assert light["combined_candidate_pixel_count"] == int(
            np.count_nonzero(light_delta)
        )
        for large_debug_key in (
            "region_mask", "region_scale_mask", "region_score", "region_noise",
        ):
            assert large_debug_key not in light

    def test_fewer_than_four_frames_cannot_use_the_region_route(self):
        stack = _make_region_gate_stack("gaussian")[:3]
        delta, _, details = build_static_correction_from_stack(
            stack, **self._kwargs, **self._region_kwargs,
        )

        assert not np.any(details["region_mask"])
        assert details["region_settings"]["eligible"] is False
        assert details["region_settings"]["reason"] == (
            "requires_at_least_four_frames"
        )
        # The legacy degraded-mode route remains independent and may still
        # retain its own strong pixel candidates; only the region route is off.
        assert delta.shape == (160, 160)

    @pytest.mark.parametrize(
        ("scales", "threshold"),
        [
            ((0.0,), 4.0),
            ((-1.0,), 4.0),
            ((np.nan,), 4.0),
            ((np.inf,), 4.0),
            ("3.0", 4.0),
            ((3.0,), 0.0),
            ((3.0,), None),
            ((3.0,), np.nan),
            ((3.0,), np.inf),
        ],
    )
    def test_region_scales_and_threshold_must_be_finite_positive(
        self, scales, threshold,
    ):
        with pytest.raises(ValueError):
            build_static_correction_from_stack(
                _make_region_gate_stack("clean"),
                region_scales=scales,
                region_detect_sigma=threshold,
            )


class TestMotionVerificationSafety:
    @staticmethod
    def _no_motion_loader(size=96):
        frame = np.random.default_rng(41).integers(
            30, 220, (size, size), dtype=np.uint8,
        )
        return _FakeLoader([frame.copy() for _ in range(6)])

    def test_blob_below_minimum_area_is_removed(self):
        delta = np.zeros((96, 96), dtype=np.float32)
        delta[45:47, 45:47] = 20.0  # area 4 < min_blob_area
        out, _mask, diagnostics = verify_static_blobs(self._no_motion_loader(), delta, return_diagnostics=True)
        assert not np.any(out)
        assert diagnostics["components"][0]["reason"] == "component_too_small"

    def test_boundary_blob_is_rejected(self):
        delta = np.zeros((96, 96), dtype=np.float32)
        delta[0:4, 0:4] = -20.0  # area >= minimum, but touches both image edges
        out, _mask, diagnostics = verify_static_blobs(self._no_motion_loader(), delta, return_diagnostics=True)
        assert not np.any(out)
        assert diagnostics["components"][0]["reason"] == "verification_window_clipped"

    def test_low_motion_background_cannot_prove_blob_static(self):
        delta = np.zeros((96, 96), dtype=np.float32)
        delta[42:48, 42:48] = 20.0
        out = verify_static_blobs(self._no_motion_loader(), delta)
        assert not np.any(out)


# ------------------------------------------------------------------
# 3. dtype symmetry
# ------------------------------------------------------------------

class TestSubtractSymmetry:
    def test_dtype_and_shape_preserved(self):
        img_u8 = _speckle().astype(np.uint8)
        delta = np.full(img_u8.shape, 10.0, np.float32)
        mask = np.ones(img_u8.shape, np.float32)
        out_u8 = subtract_static_layer(img_u8, delta, mask, 1.0)
        assert out_u8.dtype == np.uint8 and out_u8.shape == img_u8.shape
        img_f = img_u8.astype(np.float32)
        out_f = subtract_static_layer(img_f, delta, mask, 1.0)
        assert out_f.dtype == np.float32
        np.testing.assert_allclose(out_f, img_f - 10.0, atol=1e-4)

    def test_shape_mismatch_skips(self):
        img = _speckle().astype(np.uint8)
        out = subtract_static_layer(img, np.zeros((10, 10), np.float32), None, 1.0)
        assert out is img

    def test_mask_shape_mismatch_skips(self):
        img = _speckle().astype(np.uint8)
        delta = np.full(img.shape, 10.0, np.float32)
        out = subtract_static_layer(img, delta, np.ones((10, 10), np.float32), 1.0)
        assert out is img


# ------------------------------------------------------------------
# 6. Worker hand-off (pickle)
# ------------------------------------------------------------------

class TestWorkerPassing:
    def test_extra_survives_pickle(self):
        delta = np.random.default_rng(0).standard_normal((50, 50)).astype(np.float32)
        mask = np.ones((50, 50), np.float32)
        p = DICParameters(preprocess_static_layer=True)
        p.extra["static_layer"] = delta
        p.extra["motion_mask"] = mask
        p2 = pickle.loads(pickle.dumps(p))
        np.testing.assert_array_equal(p2.extra["static_layer"], delta)
        np.testing.assert_array_equal(p2.extra["motion_mask"], mask)


# ------------------------------------------------------------------
# 4/7. DIC integration: improvement and signal integrity
# ------------------------------------------------------------------

def _dic_params(**extra):
    return DICParameters(subset_size=31, step_size=14, search_range=22,
                         subpixel_method="parabola", n_workers=1, **extra)


def _run_dic(ref, cur, params):
    eng = DICEngine(params)
    eng.set_reference_image(ref)
    res = eng.process_frame(cur)
    eng.close()
    return res


def _region_stats(res, du, dv, margin=45, size=SIZE):
    """Split a DICResult into the contaminated band / clean region (interior
    only, edges excluded). Return median error in pixels, count above 2 pixels,
    and count of finite errors for each region; non-finite errors are omitted."""
    X, Y = res.grid_x, res.grid_y
    err = np.sqrt((res.u - du) ** 2 + (res.v - dv) ** 2)
    interior = (X > margin) & (X < size - margin) & (Y > margin) & (Y < size - margin)
    inband = interior & (Y >= BAND[0]) & (Y <= BAND[1])
    clean = interior & ~((Y >= BAND[0]) & (Y <= BAND[1]))

    def stat(m):
        e = err[m & np.isfinite(err)]
        return (float(np.median(e)) if e.size else float("nan"),
                int(np.sum(e > 2.0)), int(e.size))
    return stat(inband), stat(clean)


class TestDicIntegration:
    def _estimate(self, frames):
        stack = np.stack([f.astype(np.float32) for f in frames], 0)
        return build_static_correction_from_stack(stack)

    def test_removal_recovers_contaminated_band(self):
        frames, us, vs = _make_sequence(K=24, contam=True)
        ri, ci = 6, 18
        du = float(us[ci] - us[ri]); dv = float(vs[ci] - vs[ri])
        delta, mask = self._estimate(frames)

        off = _run_dic(frames[ri], frames[ci], _dic_params())
        p_on = _dic_params(preprocess_static_layer=True)
        p_on.extra["static_layer"] = delta; p_on.extra["motion_mask"] = mask
        on = _run_dic(frames[ri], frames[ci], p_on)

        (b0, c0) = _region_stats(off, du, dv)
        (b1, c1) = _region_stats(on, du, dv)
        print(f"\n[contaminated] gt=({du:.1f},{dv:.1f})")
        print(f"  CONTAM-band  median-err {b0[0]:.3f}->{b1[0]:.3f}px  "
              f"outliers(>2px) {b0[1]}->{b1[1]}  (n={b0[2]})")
        print(f"  CLEAN-region median-err {c0[0]:.3f}->{c1[0]:.3f}px  "
              f"outliers {c0[1]}->{c1[1]}  (n={c0[2]})")
        # Require a median error ratio below 0.4 and fewer errors above 2 pixels.
        assert b1[0] < 0.4 * b0[0], f"band err {b0[0]:.2f}->{b1[0]:.2f}"
        assert b1[1] < b0[1]
        # Allow a clean-region median error increase of at most 0.15 pixels.
        assert c1[0] <= c0[0] + 0.15

    def test_clean_sequence_error_and_correlation_within_tolerances(self):
        frames, us, vs = _make_sequence(K=24, contam=False)
        ri, ci = 6, 18
        du = float(us[ci] - us[ri]); dv = float(vs[ci] - vs[ri])
        delta, mask = self._estimate(frames)

        off = _run_dic(frames[ri], frames[ci], _dic_params())
        p_on = _dic_params(preprocess_static_layer=True)
        p_on.extra["static_layer"] = delta; p_on.extra["motion_mask"] = mask
        on = _run_dic(frames[ri], frames[ci], p_on)

        e0 = float(np.nanmedian(np.sqrt((off.u - du) ** 2 + (off.v - dv) ** 2)))
        e1 = float(np.nanmedian(np.sqrt((on.u - du) ** 2 + (on.v - dv) ** 2)))
        c0 = float(np.nanmean(off.correlation)); c1 = float(np.nanmean(on.correlation))
        print(f"\n[clean seq] median-err {e0:.3f}->{e1:.3f}px  corr {c0:.3f}->{c1:.3f}")
        assert e1 <= e0 + 0.05        # median error tolerance: 0.05 pixels
        assert c1 >= c0 - 0.02        # mean correlation tolerance: 0.02

    def test_loader_path_estimates(self):
        frames, _, _ = _make_sequence(contam=True)
        # This test isolates estimation from a stack sampled through a loader,
        # as the product does.  Motion verification, including its conservative
        # whole-stack default, has focused tests in
        # test_static_background_support_gate.py.
        stack = sample_stack(_FakeLoader(frames), k_frames=16)
        delta, mask = build_static_correction_from_stack(stack)
        for (x, y, _r, a) in DOTS:
            assert abs(delta[y, x]) > 6.0
