"""Tests for the synthetic known-truth cases (translation, sinusoidal and local-contact fields)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from types import SimpleNamespace

from src.core.dic_engine import DICParameters, DICEngine, DICResult
from src.core.optimizer_validation import (
    LocalContactTruth,
    add_independent_gaussian_noise,
    make_local_contact_case,
    make_sinusoidal_case,
    make_translation_case,
)


def _texture(height: int = 72, width: int = 88, *, bgr: bool = False) -> np.ndarray:
    rng = np.random.default_rng(20260710)
    gray = rng.normal(127.0, 42.0, (height, width))
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    if not bgr:
        return gray
    return np.dstack((gray, np.roll(gray, 2, axis=1), np.roll(gray, -2, axis=0)))


def _exact_result(case, ref_x, ref_y) -> DICResult:
    u, v = case.displacement_at(ref_x, ref_y)
    exx, eyy, exy = case.strain_at(ref_x, ref_y)
    return DICResult(
        displacements=np.stack((u, v), axis=-1),
        correlation=np.ones_like(u),
        exx=exx,
        eyy=eyy,
        exy=exy,
        grid_x=ref_x + u,
        grid_y=ref_y + v,
        backend="known-truth",
    )


def _error_stats(error, mask, *, already_absolute=False):
    finite = mask & np.isfinite(error)
    values = np.asarray(error[finite], dtype=np.float64)
    if values.size == 0:
        return SimpleNamespace(rmse=float("nan"), p95=float("nan"), n=0)
    absolute = values if already_absolute else np.abs(values)
    return SimpleNamespace(
        rmse=float(np.sqrt(np.mean(values * values))),
        p95=float(np.percentile(absolute, 95.0)),
        n=int(values.size),
    )


def _truth_errors(result, case, *, include_strain=True):
    """Compare a result with the case truth inside the ROI and signal mask.

    Lost points stay in the denominator of ``lost_ratio``.
    """
    u = np.asarray(result.u, dtype=np.float64)
    v = np.asarray(result.v, dtype=np.float64)
    ref_x = np.asarray(result.ref_x, dtype=np.float64)
    ref_y = np.asarray(result.ref_y, dtype=np.float64)
    x0, y0, width, height = case.roi
    finite_coords = np.isfinite(ref_x) & np.isfinite(ref_y)
    in_roi = (
        finite_coords
        & (ref_x >= x0) & (ref_x < x0 + width)
        & (ref_y >= y0) & (ref_y < y0 + height)
    )
    selected = (in_roi & case.evaluation_mask(ref_x, ref_y)) | ~finite_coords
    lost = selected & (~np.isfinite(u) | ~np.isfinite(v) | ~finite_coords)
    valid = selected & ~lost
    truth_u, truth_v = case.displacement_at(ref_x, ref_y)
    err_u, err_v = u - truth_u, v - truth_v
    strain = None
    if include_strain:
        true_exx, true_eyy, true_exy = case.strain_at(ref_x, ref_y)
        strain = SimpleNamespace(
            exx=_error_stats(np.asarray(result.exx) - true_exx, valid),
            eyy=_error_stats(np.asarray(result.eyy) - true_eyy, valid),
            exy=_error_stats(np.asarray(result.exy) - true_exy, valid),
        )
    total = int(np.count_nonzero(selected))
    lost_count = int(np.count_nonzero(lost))
    return SimpleNamespace(
        u=_error_stats(err_u, valid),
        v=_error_stats(err_v, valid),
        vector=_error_stats(np.hypot(err_u, err_v), valid, already_absolute=True),
        lost_count=lost_count,
        total_count=total,
        lost_ratio=float(lost_count / total),
        strain=strain,
    )


def test_generators_are_deterministic_and_support_grayscale_and_bgr():
    roi = (9, 8, 65, 52)
    gray = _texture()
    bgr = _texture(bgr=True)

    gray_cases = (make_translation_case(gray, roi), make_sinusoidal_case(gray, roi))
    bgr_case_a = make_sinusoidal_case(bgr, roi)
    bgr_case_b = make_sinusoidal_case(bgr, roi)

    assert [case.name for case in gray_cases] == ["translation", "sinusoidal"]
    assert all(case.deformed.shape == gray.shape for case in gray_cases)
    assert all(case.deformed.dtype == gray.dtype for case in gray_cases)
    assert all(case.signal_fraction == 0.0 for case in gray_cases)
    assert bgr_case_a.deformed.shape == bgr.shape
    assert bgr_case_a.deformed.dtype == bgr.dtype
    np.testing.assert_array_equal(bgr_case_a.deformed, bgr_case_b.deformed)
    assert not np.array_equal(bgr_case_a.reference, bgr_case_a.deformed)


def test_independent_noise_variant_is_seeded_and_preserves_truth_and_dtype():
    case = make_translation_case(_texture(), (9, 8, 65, 52))
    first = add_independent_gaussian_noise(case, 3.0, seed=17)
    second = add_independent_gaussian_noise(case, 3.0, seed=17)
    other = add_independent_gaussian_noise(case, 3.0, seed=18)

    np.testing.assert_array_equal(first.deformed, second.deformed)
    assert not np.array_equal(first.deformed, other.deformed)
    assert first.deformed.dtype == case.deformed.dtype
    assert first.truth is case.truth
    # The default still leaves the reference untouched.
    np.testing.assert_array_equal(first.reference, case.reference)
    expected = np.clip(np.rint(
        case.deformed.astype(np.float64)
        + np.random.default_rng(17).normal(0.0, 3.0, case.deformed.shape)),
        0, 255).astype(case.deformed.dtype)
    np.testing.assert_array_equal(first.deformed, expected)


def test_reference_seed_adds_independent_noise_to_both_images():
    case = make_translation_case(_texture(), (9, 8, 65, 52))
    target_only = add_independent_gaussian_noise(case, 3.0, seed=17)
    both = add_independent_gaussian_noise(case, 3.0, seed=17, reference_seed=67)

    # The deformed image is unchanged by the option; the reference gets its own draw.
    np.testing.assert_array_equal(both.deformed, target_only.deformed)
    reference_noise = both.reference.astype(np.float64) - case.reference
    deformed_noise = both.deformed.astype(np.float64) - case.deformed
    assert 2.5 < float(np.std(reference_noise)) < 3.5
    assert abs(np.corrcoef(reference_noise.ravel(), deformed_noise.ravel())[0, 1]) < 0.1
    np.testing.assert_array_equal(
        both.reference,
        add_independent_gaussian_noise(case, 3.0, seed=17, reference_seed=67).reference)
    with pytest.raises(ValueError, match="differ"):
        add_independent_gaussian_noise(case, 3.0, seed=17, reference_seed=17)


@pytest.mark.parametrize("channels", [3, 4])
def test_shared_colour_noise_keeps_the_grayscale_noise_level(channels):
    gray = np.full((96, 96), 128.0, dtype=np.float32)
    image = np.repeat(gray[..., None], channels, axis=2)
    if channels == 4:
        image[..., 3] = 200.0
    case = make_translation_case(image, None, shift=(0.0, 0.0))
    shared = add_independent_gaussian_noise(
        case, 3.0, seed=5, reference_seed=6, shared_colour_noise=True)
    separate = add_independent_gaussian_noise(case, 3.0, seed=5, reference_seed=6)
    for noisy in (shared.reference, shared.deformed):
        np.testing.assert_array_equal(noisy[..., 0], noisy[..., 1])
        np.testing.assert_array_equal(noisy[..., 0], noisy[..., 2])
        if channels == 4:
            np.testing.assert_array_equal(noisy[..., 3], image[..., 3])
    gray_shared = cv2.cvtColor(shared.deformed[..., :3], cv2.COLOR_BGR2GRAY)
    gray_separate = cv2.cvtColor(separate.deformed[..., :3], cv2.COLOR_BGR2GRAY)
    # Equal channel samples keep sigma; independent ones shrink it to ~0.67 sigma.
    assert 2.8 < float(np.std(gray_shared - 128.0)) < 3.2
    assert 1.8 < float(np.std(gray_separate - 128.0)) < 2.2


def test_sinusoidal_generator_supports_independent_cubic_and_quintic_orders():
    reference = _texture()
    cubic = make_sinusoidal_case(reference, interpolation_order=3)
    quintic = make_sinusoidal_case(reference, interpolation_order=5)
    assert not np.array_equal(cubic.deformed, quintic.deformed)
    with pytest.raises(ValueError, match="interpolation_order"):
        make_sinusoidal_case(reference, interpolation_order=6)


def test_fourier_translation_has_correct_subpixel_sign_and_truth():
    yy, xx = np.mgrid[:80, :96]
    reference = np.exp(
        -((xx - 43.2) ** 2 + (yy - 37.4) ** 2) / (2.0 * 5.0 ** 2)
    ).astype(np.float32)
    shift = (0.41, -0.36)
    case = make_translation_case(reference, (12, 11, 70, 56), shift=shift)

    x = np.array([[20.0, 45.5]])
    y = np.array([[19.0, 57.0]])
    u, v = case.displacement_at(x, y)
    exx, eyy, exy = case.strain_at(x, y)
    np.testing.assert_allclose(u, shift[0], atol=0.0)
    np.testing.assert_allclose(v, shift[1], atol=0.0)
    np.testing.assert_array_equal(exx, np.zeros_like(x))
    np.testing.assert_array_equal(eyy, np.zeros_like(x))
    np.testing.assert_array_equal(exy, np.zeros_like(x))

    # The centroid of a smooth, isolated feature is independent of the peak
    # interpolator used by a DIC backend and therefore checks the generator.
    def centroid(image):
        mass = np.sum(image, dtype=np.float64)
        return (
            np.sum(image * xx, dtype=np.float64) / mass,
            np.sum(image * yy, dtype=np.float64) / mass,
        )

    measured = np.subtract(centroid(case.deformed), centroid(reference))
    np.testing.assert_allclose(measured, shift, atol=2e-5)


def test_sinusoidal_truth_strain_matches_central_difference():
    case = make_sinusoidal_case(
        _texture().astype(np.float32), (8, 7, 70, 55),
        offset=(0.1, -0.2), amplitude=(0.6, 0.4), period=(61.0, 49.0),
    )
    x = np.array([[19.2, 37.7], [53.1, 68.3]])
    y = np.array([[16.4, 25.8], [44.2, 51.6]])
    exx, eyy, exy = case.strain_at(x, y)
    h = 1e-5
    up, vp = case.displacement_at(x + h, y)
    um, vm = case.displacement_at(x - h, y)
    ux, vx = (up - um) / (2 * h), (vp - vm) / (2 * h)
    up, vp = case.displacement_at(x, y + h)
    um, vm = case.displacement_at(x, y - h)
    uy, vy = (up - um) / (2 * h), (vp - vm) / (2 * h)

    np.testing.assert_allclose(exx, ux, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(eyy, vy, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(exy, 0.5 * (uy + vx), rtol=2e-9, atol=2e-10)


def test_local_contact_truth_is_finite_and_has_declared_centre_strain():
    truth = LocalContactTruth(center=(44.5, 35.5), radius=20.0, peak_strain=0.012)
    x = np.array([[44.5, 64.5, -1.0e6], [24.5, 44.5, 1.0e6]])
    y = np.array([[35.5, 35.5, -1.0e6], [35.5, 55.5, 1.0e6]])

    u, v = truth.displacement(x, y)
    gradients = truth.gradients(x, y)
    strains = truth.engineering_strain(x, y)

    assert all(np.all(np.isfinite(field)) for field in (u, v, *gradients, *strains))
    assert u[0, 0] == pytest.approx(0.0, abs=0.0)
    assert v[0, 0] == pytest.approx(-0.012 * 20.0)
    assert strains[0][0, 0] == pytest.approx(0.012)
    assert strains[1][0, 0] == pytest.approx(0.0, abs=0.0)
    assert strains[2][0, 0] == pytest.approx(0.0, abs=0.0)


def test_local_contact_truth_gradients_match_central_difference():
    truth = LocalContactTruth(center=(53.2, 47.8), radius=19.0, peak_strain=-0.007)
    x = np.array([[33.4, 52.7], [61.1, 78.9]])
    y = np.array([[30.6, 48.3], [55.9, 70.2]])
    du_dx, du_dy, dv_dx, dv_dy = truth.gradients(x, y)
    exx, eyy, exy = truth.engineering_strain(x, y)
    h = 1e-5

    up, vp = truth.displacement(x + h, y)
    um, vm = truth.displacement(x - h, y)
    numeric_du_dx = (up - um) / (2.0 * h)
    numeric_dv_dx = (vp - vm) / (2.0 * h)
    up, vp = truth.displacement(x, y + h)
    um, vm = truth.displacement(x, y - h)
    numeric_du_dy = (up - um) / (2.0 * h)
    numeric_dv_dy = (vp - vm) / (2.0 * h)

    np.testing.assert_allclose(du_dx, numeric_du_dx, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(du_dy, numeric_du_dy, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(dv_dx, numeric_dv_dx, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(dv_dy, numeric_dv_dy, rtol=2e-9, atol=2e-11)
    np.testing.assert_array_equal(exx, du_dx)
    np.testing.assert_array_equal(eyy, dv_dy)
    np.testing.assert_allclose(exy, 0.5 * (du_dy + dv_dx), rtol=0.0, atol=0.0)


def test_local_contact_case_signal_evaluation_mask():
    case = make_local_contact_case(
        _texture(96, 112),
        (8, 8, 96, 80),
        center=(55.5, 47.5),
        radius=20.0,
        peak_strain=0.01,
        signal_fraction=0.10,
    )
    x, y = np.meshgrid(np.arange(12.0, 101.0, 8.0), np.arange(12.0, 85.0, 8.0))
    mask = case.evaluation_mask(x, y)

    assert case.signal_fraction == 0.10
    assert case.name == "local_contact_r20"
    assert mask.dtype == np.bool_
    assert mask.shape == x.shape
    assert np.any(mask)
    assert np.any(~mask)
    assert bool(case.evaluation_mask(np.array(55.5), np.array(47.5)))
    assert not bool(case.evaluation_mask(np.array(8.0), np.array(8.0)))

    # Deliberately corrupt every below-signal point.  The signal mask leaves
    # them out, so the error remains zero and only masked points are counted.
    result = _exact_result(case, x, y)
    result.displacements[..., 0][~mask] += 100.0
    result.displacements[..., 1][~mask] -= 100.0
    result.grid_x[~mask] += 100.0
    result.grid_y[~mask] -= 100.0
    metrics = _truth_errors(result, case, include_strain=False)
    assert metrics.total_count == int(np.count_nonzero(mask))
    assert metrics.lost_count == 0
    assert metrics.vector.p95 < 1e-14


def test_local_contact_noise_variant_preserves_the_signal_mask():
    case = make_local_contact_case(
        _texture(), radius=18.0, peak_strain=0.01, signal_fraction=0.15
    )
    noisy = add_independent_gaussian_noise(case, 2.0, seed=31)

    assert noisy.signal_fraction == case.signal_fraction
    x = np.array([case.truth.center[0], 0.0])
    y = np.array([case.truth.center[1], 0.0])
    np.testing.assert_array_equal(noisy.evaluation_mask(x, y), case.evaluation_mask(x, y))


def test_generated_translation_runs_through_real_dic_on_small_image():
    reference = _texture(80, 96)
    case = make_translation_case(reference, (12, 12, 72, 56), shift=(0.38, -0.32))
    params = DICParameters(
        method="TplMatch", subset_size=19, step_size=14, search_range=4,
        subpixel_method="gaussian", n_workers=1,
    )
    engine = DICEngine(params)
    engine.set_reference_image(case.reference, case.roi)
    result = engine.process_frame(case.deformed)

    metrics = _truth_errors(result, case, include_strain=False)

    assert metrics.lost_ratio == 0.0
    assert metrics.vector.rmse < 0.18
    assert metrics.vector.p95 < 0.25


def test_generated_local_contact_case_runs_through_real_dic():
    reference = _texture(112, 128)
    case = make_local_contact_case(
        reference,
        (12, 12, 104, 88),
        center=(63.5, 55.5),
        radius=20.0,
        peak_strain=0.02,
        signal_fraction=0.08,
    )
    params = DICParameters(
        method="TplMatch", subset_size=15, step_size=8, search_range=4,
        subpixel_method="gaussian", n_workers=1,
    )
    engine = DICEngine(params)
    engine.set_reference_image(case.reference, case.roi)
    result = engine.process_frame(case.deformed)

    metrics = _truth_errors(result, case, include_strain=False)

    assert metrics.total_count > 30
    assert metrics.lost_ratio < 0.10
    assert metrics.vector.rmse < 0.22
    assert metrics.vector.p95 < 0.35


def _measure_vector_rmse(case, *, subset: int, subpixel: str,
                         icgn_interp: str = "bspline5") -> float:
    """Run real DIC on a calibration case and return the vector RMSE vs truth."""
    kwargs = dict(
        method="TplMatch", subset_size=subset, step_size=10, search_range=5,
        update_reference=False, n_workers=1, subpixel_method=subpixel,
    )
    if subpixel == "icgn":
        kwargs["icgn_interp"] = icgn_interp
    engine = DICEngine(DICParameters(**kwargs))
    try:
        engine.set_reference_image(case.reference, case.roi)
        result = engine.process_frame(case.deformed)
    finally:
        engine.close()
    return _truth_errors(result, case, include_strain=False).vector.rmse


def test_subpixel_rmse_ranking_for_cubic_and_quintic_generation():
    """Compare subpixel RMSE for this texture under cubic and quintic warps.

    Check that both B-spline methods have lower displacement RMSE than
    Gaussian and that bspline5 RMSE differs by less than 0.02 pixels
    between the two generation orders.
    """
    reference = _texture(140, 160)
    roi = (16, 16, 128, 108)
    per_order = {}
    for order in (3, 5):
        case = make_sinusoidal_case(reference, roi, interpolation_order=order)
        per_order[order] = {
            "gaussian": _measure_vector_rmse(case, subset=21, subpixel="gaussian"),
            "bspline3": _measure_vector_rmse(
                case, subset=21, subpixel="icgn", icgn_interp="bspline3"),
            "bspline5": _measure_vector_rmse(
                case, subset=21, subpixel="icgn", icgn_interp="bspline5"),
        }

    for order, rmse in per_order.items():
        # Compare displacement RMSE for the three methods on each generated case.
        assert rmse["bspline5"] < rmse["gaussian"]
        assert rmse["bspline3"] < rmse["gaussian"]

    # Bound the bspline5 RMSE difference between these two generation orders.
    b5_gap = abs(per_order[5]["bspline5"] - per_order[3]["bspline5"])
    assert b5_gap < 0.02, f"bspline5 depends on generation order (gap {b5_gap:.4f})"


def test_generated_sinusoidal_case_runs_through_real_dic():
    """Check displacement and engineering-strain errors for a sinusoidal case."""
    reference = _texture(140, 160)
    case = make_sinusoidal_case(reference, (16, 16, 128, 108),
                                interpolation_order=5)
    rmse = _measure_vector_rmse(case, subset=21, subpixel="icgn",
                                icgn_interp="bspline5")
    # Evaluate strain as well as displacement in this run.
    engine = DICEngine(DICParameters(
        method="TplMatch", subset_size=21, step_size=10, search_range=5,
        update_reference=False, n_workers=1, subpixel_method="icgn",
        icgn_interp="bspline5"))
    try:
        engine.set_reference_image(case.reference, case.roi)
        result = engine.process_frame(case.deformed)
    finally:
        engine.close()
    metrics = _truth_errors(result, case, include_strain=True)

    assert metrics.lost_ratio == 0.0
    assert metrics.total_count > 60
    assert rmse < 0.06
    assert metrics.vector.rmse < 0.06
    assert metrics.vector.p95 < 0.09
    assert metrics.strain is not None
    assert metrics.strain.exx.rmse < 0.006
    assert metrics.strain.eyy.rmse < 0.006
    assert metrics.strain.exy.rmse < 0.006


@pytest.mark.parametrize(
    "reference, roi",
    [
        (np.zeros((8, 8, 2), np.uint8), None),
        (np.zeros((8, 8), np.uint8), (0, 0, 9, 8)),
    ],
)
def test_invalid_reference_or_roi_is_rejected(reference, roi):
    with pytest.raises(ValueError):
        make_translation_case(reference, roi)


def test_bgra_reference_is_supported():
    bgra = np.zeros((16, 18, 4), dtype=np.uint8)
    bgra[..., :3] = np.arange(18, dtype=np.uint8)[None, :, None]
    bgra[..., 3] = 255
    case = make_translation_case(bgra, (2, 2, 12, 10))
    assert case.reference.shape == bgra.shape
    assert case.deformed.shape == bgra.shape
