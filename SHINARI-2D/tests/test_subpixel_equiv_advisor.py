"""
test_subpixel_equiv_advisor.py
==============================
Regression tests for strain descriptors, subpixel interpolation, and settings:
  1. Equivalent shear strain γ_eq (DICResult.gamma_eq)
  2. Gaussian-fit subpixel interpolation on synthetic speckle images
  3. muDIC geometric starting settings from a strain-feature radius
"""
from __future__ import annotations

import os
import importlib

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, DICResult
from src.core.mudic_advisor import recommend_mudic_settings


# ==========================================================
# 1. Equivalent shear strain γ_eq
# ==========================================================

def _mk_result(exx, eyy, exy, shape=(4, 4)):
    z = np.zeros(shape)
    return DICResult(
        displacements=np.zeros(shape + (2,)),
        correlation=z.copy(),
        exx=np.full(shape, exx),
        eyy=np.full(shape, eyy),
        exy=np.full(shape, exy),
        grid_x=z.copy(),
        grid_y=z.copy(),
    )


def test_gamma_eq_pure_shear():
    """Positive pure shear (tensor exy=γ/2, others 0) gives γ_eq = γ."""
    eng_gamma = 0.02
    r = _mk_result(0.0, 0.0, eng_gamma / 2.0)  # tensor exy = 0.01
    assert np.allclose(r.gamma_eq, eng_gamma)


def test_gamma_eq_uniaxial():
    """Positive uniaxial strain with ε_yy=-ε/2 gives γ_eq = √3·ε."""
    eps = 0.01
    r = _mk_result(eps, -eps / 2.0, 0.0)
    assert np.allclose(r.gamma_eq, np.sqrt(3.0) * eps, atol=1e-6)


def test_gamma_eq_zero_and_nonneg():
    """Zero strain gives zero; the sampled mixed strain gives a non-negative value."""
    assert np.allclose(_mk_result(0, 0, 0).gamma_eq, 0.0)
    r = _mk_result(-0.03, 0.01, -0.02)
    assert np.all(r.gamma_eq >= 0.0)


def test_gamma_eq_formula_consistency():
    """Matches the definition sqrt(2(exx²+eyy²+ezz²)+4exy²), with ezz=-(exx+eyy)."""
    exx, eyy, exy = 0.012, -0.004, 0.006
    r = _mk_result(exx, eyy, exy)
    ezz = -(exx + eyy)
    expected = np.sqrt(2 * (exx**2 + eyy**2 + ezz**2) + 4 * exy**2)
    assert np.allclose(r.gamma_eq, expected)


# ==========================================================
# 2. Gaussian-fit subpixel interpolation
# ==========================================================

SIZE = 400
ROI = (40, 40, SIZE - 80, SIZE - 80)


def _make_speckle(size=SIZE, seed=0, sigma=1.0):
    """Generate seeded speckle blurred with the specified sigma in pixels."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n = int(size * size / 25)
    img[rng.integers(0, size, n), rng.integers(0, size, n)] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    return (img / img.max() * 255.0).astype(np.uint8)


def _deform_uniaxial(ref, exx):
    size = ref.shape[0]
    M = np.float32([[1 + exx, 0, 0], [0, 1, 0]])
    return cv2.warpAffine(ref, M, (size, size), flags=cv2.INTER_CUBIC)


def _run(subpixel, ref, deformed):
    p = DICParameters(method="TplMatch", subset_size=31, step_size=8,
                      search_range=20, update_reference=False, n_workers=1,
                      subpixel_method=subpixel)
    e = DICEngine(p)
    try:
        e.set_reference_image(ref, roi=ROI)
        return e.process_frame(deformed)
    finally:
        e.close()


def _int_half_ratio(u):
    """Ratio of mean densities in bins near integers and half-pixels (16 bins)."""
    fa = u.ravel() - np.floor(u.ravel())
    hist, _ = np.histogram(fa, bins=16, range=(0, 1), density=True)
    near_int = (hist[0] + hist[-1]) / 2.0
    near_half = (hist[7] + hist[8]) / 2.0
    return near_int / near_half if near_half > 1e-9 else np.inf


@pytest.fixture(scope="module")
def _uniaxial_pair():
    ref = _make_speckle(sigma=1.0)
    deformed = _deform_uniaxial(ref, 0.03)
    return ref, deformed


def test_gaussian_ratio_closer_to_one_for_synthetic_pair(_uniaxial_pair):
    """For this image pair, the integer/half-pixel density ratio is closer to 1."""
    ref, deformed = _uniaxial_pair
    r_par = _int_half_ratio(_run("parabola", ref, deformed).u)
    r_gau = _int_half_ratio(_run("gaussian", ref, deformed).u)
    # Compare the deviation of this histogram ratio from 1.
    assert abs(r_gau - 1.0) < abs(r_par - 1.0)


def test_gaussian_mean_strain_within_tolerance_for_synthetic_pair(_uniaxial_pair):
    """Interior mean exx is within 0.004 of the imposed 0.03 for this image pair."""
    ref, deformed = _uniaxial_pair
    res = _run("gaussian", ref, deformed)
    mean_exx = float(np.nanmean(res.exx[1:-1, 1:-1]))
    assert mean_exx == pytest.approx(0.03, abs=0.004)


def test_gaussian_returns_finite_displacement_for_blurred_speckle():
    """Gaussian interpolation returns at least one finite u for blurred speckle."""
    # Use speckle blurred with sigma=3 pixels and an imposed exx of 0.01.
    ref = _make_speckle(sigma=3.0)
    deformed = _deform_uniaxial(ref, 0.01)
    res = _run("gaussian", ref, deformed)
    assert np.isfinite(res.u).any()


# ==========================================================
# 3. muDIC geometric starting settings
# ==========================================================

def test_advisor_basic_element_size():
    """Element size h ≈ r / factor."""
    rec = recommend_mudic_settings(80.0, factor=4)
    assert rec.element_size_px == pytest.approx(20.0)
    assert rec.b_spline_order == 2


def test_advisor_roi_to_n_elements():
    """Legacy n_elements fields hold controls = requested spans + degree."""
    rec = recommend_mudic_settings(80.0, roi_width_px=600, roi_height_px=240, factor=4)
    assert rec.n_elements_x == 32   # 600/20 spans + degree 2
    assert rec.n_elements_y == 14   # 240/20 spans + degree 2
    assert rec.n_elements_x - rec.b_spline_order == 30
    assert rec.n_elements_y - rec.b_spline_order == 12


def test_mudic_spline_n_el_is_really_control_point_count():
    """Check control-point counts and knot spans for the installed muDIC spline API."""
    pytest.importorskip("muDIC")
    cls = importlib.import_module("muDIC.elements.b_splines").BSplineSurface
    surface = cls(deg_e=3, deg_n=3)
    surface.set_n_nodes((10, 8))

    assert int(surface.n_nodes_e) == 10
    assert int(surface.n_nodes_n) == 8
    assert np.count_nonzero(np.diff(np.unique(surface._knotvector_e_)) > 0) == 7
    assert np.count_nonzero(np.diff(np.unique(surface._knotvector_n_)) > 0) == 5


def test_advisor_no_roi():
    """n_elements is None when no ROI is given."""
    rec = recommend_mudic_settings(40.0, factor=3)
    assert rec.n_elements_x is None
    assert rec.element_size_px == pytest.approx(40.0 / 3.0)


def test_advisor_requires_an_explicit_factor():
    """Omitting the required factor argument raises TypeError."""
    with pytest.raises(TypeError):
        recommend_mudic_settings(80)


def test_advisor_factor_clamped():
    """factor is clamped to the range 2-6."""
    assert recommend_mudic_settings(80, factor=1).factor == 2.0
    assert recommend_mudic_settings(80, factor=99).factor == 6.0


def test_advisor_invalid_radius():
    with pytest.raises(ValueError):
        recommend_mudic_settings(0.0, factor=3)
    with pytest.raises(ValueError):
        recommend_mudic_settings(-5.0, factor=3)
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            recommend_mudic_settings(non_finite, factor=3)


def test_advisor_subset_odd():
    """Subset size for the local-DIC surrogate is odd."""
    for r in (30, 55, 80, 120):
        rec = recommend_mudic_settings(float(r), factor=3)
        assert rec.subset_size_px % 2 == 1


def test_advisor_summary_runs():
    """summary() returns a non-empty string."""
    rec = recommend_mudic_settings(80, 600, 240, factor=3)
    s = rec.summary()
    assert isinstance(s, str) and len(s) > 0
    assert "[局所 DIC の比較設定（ZNCC）]" in s
    assert "Lucas-Kanade" not in s


def test_advisor_summary_partial_roi_has_no_none():
    """A single-dimension ROI must not leak None into the summary."""
    for kw in ({"roi_width_px": 600}, {"roi_height_px": 240}):
        rec = recommend_mudic_settings(80, factor=3, **kw)
        s = rec.summary()
        assert "None" not in s
        assert "未指定" in s
        assert "ROI サイズ依存" not in s
        if "roi_width_px" in kw:
            assert f"X 方向制御点数 = {rec.n_elements_x}" in s
        else:
            # The Y count computed from the height must not be dropped.
            assert f"Y 方向制御点数 = {rec.n_elements_y}" in s
