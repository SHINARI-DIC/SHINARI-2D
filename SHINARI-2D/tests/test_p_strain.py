"""
test_p_strain.py
================
Tests for strain calculated from each subset's fitted affine gradients
(strain_source="icgn_affine").

These tests check parameter validation, uniform-deformation strain medians,
affine-gradient array shape and dtype, conditional propagation of nonfinite
du/dx values to exx, and parabola refinement's fallback to grid strain.
For 2% uniform x strain, strain and du/dx medians must be within 10% relative
error for IC-GN; the parabola/grid case allows 15%. Affine and grid
strain medians differ by at most 0.005.
Implicit and explicit grid settings are compared for finite strain values
and finite-value masks under the same synthetic deformation.

Synthetic speckle & deformation follow the same convention as test_icgn.py
(cv2.warpAffine, cubic).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters


# ----------------------------------------------------------
# Synthetic speckle & deformation (same convention as test_icgn.py, self-contained)
# ----------------------------------------------------------

def make_speckle(size: int = 320, seed: int = 0, sigma: float = 2.0,
                 density: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n_dots = int(size * size / density)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = (img - img.min()) / (img.max() - img.min()) * 220.0 + 20.0
    return img.astype(np.uint8)


def deform(ref: np.ndarray, exx=0.0, eyy=0.0, shear=0.0, tx=0.0, ty=0.0) -> np.ndarray:
    h, w = ref.shape
    M = np.float32([[1.0 + exx, shear, tx], [0.0, 1.0 + eyy, ty]])
    return cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_CUBIC)


def _run(ref, defimg, subpixel="icgn", strain_source="grid",
         search_range=15, n_workers=1, **kw):
    p = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=search_range,
        update_reference=False, n_workers=n_workers, subpixel_method=subpixel,
        strain_source=strain_source, **kw,
    )
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=(60, 60, ref.shape[1] - 120, ref.shape[0] - 120))
        return eng.process_frame(defimg)
    finally:
        eng.close()


# ----------------------------------------------------------
# a. Parameter validation
# ----------------------------------------------------------

def test_strain_source_default_is_grid():
    p = DICParameters()
    assert p.strain_source == "grid"


@pytest.mark.parametrize("settings,expected", [
    ({}, "icgn_affine"),
    ({"fixed_reference_carryover": True, "global_motion_comp": True}, "icgn_affine"),
    ({"subpixel_method": "parabola"}, "grid"),
    ({"update_reference": True}, "grid"),
    ({"adaptive_reference": True}, "grid"),
    ({"global_motion_comp": True}, "grid"),
    ({"icgn_seed_retry": False}, "grid"),
    ({"icgn_fallback": "parabola"}, "grid"),
])
def test_recorded_source_matches_the_available_gradient(settings, expected):
    options = dict(subpixel_method="icgn", strain_source="icgn_affine")
    p = DICParameters(**{**options, **settings})
    assert p.strain_source == expected


def test_invalid_strain_source_rejected():
    with pytest.raises(ValueError):
        DICParameters(strain_source="bogus")


# ----------------------------------------------------------
# b. Median recovery of a uniform strain exx=2%
# ----------------------------------------------------------

def test_uniform_strain_recovered_from_icgn_affine():
    ref = make_speckle(seed=1)
    defimg = deform(ref, exx=0.02)   # x' = 1.02 x → u = 0.02 x → du/dx = exx = 2%

    res_p = _run(ref, defimg, subpixel="icgn", strain_source="icgn_affine")
    # The p-gradient path is enabled and the arrays are populated
    assert res_p.affine_dudx is not None
    assert res_p.strain_from_affine is True
    np.testing.assert_allclose(res_p.exx, res_p.affine_dudx, equal_nan=True)

    exx_p = res_p.exx
    med_p = float(np.nanmedian(exx_p))
    # Within +-10% (relative) of 2%, i.e. [0.018, 0.022]
    assert abs(med_p - 0.02) <= 0.02 * 0.10, f"icgn_affine exx median={med_p:.5f}"

    # The fitted affine gradient du/dx is also close to 2%
    med_p1 = float(np.nanmedian(res_p.affine_dudx))
    assert abs(med_p1 - 0.02) <= 0.02 * 0.10, f"p1 median={med_p1:.5f}"

    # Also agrees with the grid path (same uniform field, so medians are close)
    res_g = _run(ref, defimg, subpixel="icgn", strain_source="grid")
    med_g = float(np.nanmedian(res_g.exx))
    assert abs(med_g - 0.02) <= 0.02 * 0.10, f"grid exx median={med_g:.5f}"
    # The difference between the two medians is small (two estimates of the same physical field)
    assert abs(med_p - med_g) <= 0.005, f"p={med_p:.5f} grid={med_g:.5f}"


# ----------------------------------------------------------
# c. Shape and NaN convention of the p-gradient arrays
# ----------------------------------------------------------

def test_affine_gradients_shape_and_nan():
    ref = make_speckle(seed=2)
    defimg = deform(ref, exx=0.01, ty=0.3)
    res = _run(ref, defimg, subpixel="icgn", strain_source="icgn_affine")

    gs = res.exx.shape
    for arr in (res.affine_dudx, res.affine_dudy, res.affine_dvdx, res.affine_dvdy):
        assert arr is not None
        assert arr.shape == gs, f"grad shape {arr.shape} != grid {gs}"
        assert arr.dtype == np.float64
    # More than half the points should be valid (small uniform deformation mostly converges)
    frac_valid = np.isfinite(res.affine_dudx).mean()
    assert frac_valid > 0.5, f"valid fraction too low: {frac_valid:.2f}"

    # Where du/dx is nonfinite, exx must also be nonfinite, if such points occur.
    nan_mask = ~np.isfinite(res.affine_dudx)
    if nan_mask.any():
        assert np.all(~np.isfinite(res.exx[nan_mask]))


# ----------------------------------------------------------
# d. Non-icgn (parabola) leaves the p gradients None -> falls back to grid
# ----------------------------------------------------------

def test_parabola_no_p_gradients_falls_back_to_grid():
    ref = make_speckle(seed=3)
    defimg = deform(ref, exx=0.02)

    # parabola does not collect p gradients
    res = _run(ref, defimg, subpixel="parabola", strain_source="icgn_affine")
    assert res.affine_dudx is None
    assert res.affine_dudy is None
    assert res.affine_dvdx is None
    assert res.affine_dvdy is None

    # Even with icgn_affine requested, strain still comes out via grid without raising (fallback)
    med = float(np.nanmedian(res.exx))
    assert abs(med - 0.02) <= 0.02 * 0.15, f"fallback grid exx median={med:.5f}"

    # Compare finite exx values and finite-value masks with explicit grid strain.
    res_g = _run(ref, defimg, subpixel="parabola", strain_source="grid")
    a = res.exx
    b = res_g.exx
    assert np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)])
    assert np.array_equal(np.isfinite(a), np.isfinite(b))


# ----------------------------------------------------------
# e. Implicit and explicit grid strain settings agree for this deformation
# ----------------------------------------------------------

def test_default_grid_matches_explicit_grid_icgn():
    """Compare finite strain values and masks for implicit and explicit grid settings."""
    ref = make_speckle(seed=4)
    defimg = deform(ref, exx=0.015, eyy=-0.005)

    # Use the default strain_source value.
    p_default = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=15,
        update_reference=False, n_workers=1, subpixel_method="icgn",
    )
    eng = DICEngine(p_default)
    try:
        eng.set_reference_image(ref, roi=(60, 60, ref.shape[1] - 120, ref.shape[0] - 120))
        res_default = eng.process_frame(defimg)
    finally:
        eng.close()

    res_grid = _run(ref, defimg, subpixel="icgn", strain_source="grid")

    for name in ("exx", "eyy", "exy"):
        a = getattr(res_default, name)
        b = getattr(res_grid, name)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), name
        assert np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)]), name
    # Compare finite displacement values.
    assert np.array_equal(
        res_default.displacements[np.isfinite(res_default.displacements)],
        res_grid.displacements[np.isfinite(res_grid.displacements)],
    )


def test_grid_source_leaves_p_gradients_but_uses_grid_strain():
    """Check grid strain and retained du/dx medians against the imposed strain."""
    ref = make_speckle(seed=5)
    defimg = deform(ref, exx=0.02)

    res_grid = _run(ref, defimg, subpixel="icgn", strain_source="grid")
    # IC-GN with seed_retry defaulting ON, so p gradients are collected and kept
    assert res_grid.affine_dudx is not None
    # Both medians must be within 10% relative error of the imposed 2% strain.
    assert abs(float(np.nanmedian(res_grid.exx)) - 0.02) <= 0.02 * 0.10
    assert abs(float(np.nanmedian(res_grid.affine_dudx)) - 0.02) <= 0.02 * 0.10
