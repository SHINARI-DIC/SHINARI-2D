"""Test DIC results against synthetic displacement and strain references.

Uniform affine cases use TplMatch, TplMatch with IC-GN refinement,
and optional muDIC B-spline analysis. Baseline
engineering strains are exx=du/dx, eyy=dv/dy, and tensor shear
exy=(du/dy+dv/dx)/2. Displacements are in pixels; strains are dimensionless.

warpAffine receives the forward reference-to-deformed matrix M without
WARP_INVERSE_MAP; OpenCV inverts M when sampling the reference image.
Finite-strain cases compare Green-Lagrange and logarithmic strain. A
nonuniform synthetic indentation-shaped field uses a sampled-grid reference.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine,
    DICParameters,
    recompute_result_strain_measure,
    strain_fields_from_displacement,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
)


# ----------------------------------------------------------
# Synthetic speckle & analytic deformation
# ----------------------------------------------------------

def make_speckle(size: int = 300, seed: int = 0) -> np.ndarray:
    """Generate a uint8 image of random dots blurred with Gaussian sigma 2 px."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n_dots = int(size * size / 40)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = img / img.max() * 255.0
    return img.astype(np.uint8)


def apply_uniform_deformation(
    ref: np.ndarray,
    exx: float = 0.0,
    eyy: float = 0.0,
    shear_eng: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    """Apply a forward affine map with cubic interpolation.

    exx and eyy are dimensionless stretch increments. shear_eng is the
    horizontal-displacement gradient du/dy for simple shear; the infinitesimal
    tensor shear is shear_eng/2. tx and ty are translations in pixels.
    """
    size = ref.shape[0]
    M = np.float32([
        [1.0 + exx, shear_eng, tx],
        [0.0,       1.0 + eyy,  ty],
    ])
    return cv2.warpAffine(ref, M, (size, size), flags=cv2.INTER_CUBIC)


def _interior_mean(field: np.ndarray) -> float:
    """Return a NaN-ignoring mean, omitting one grid layer on all four sides when possible."""
    if field.shape[0] < 3 or field.shape[1] < 3:
        return float(np.nanmean(field))
    return float(np.nanmean(field[1:-1, 1:-1]))


def run_dic(
    method: str,
    ref: np.ndarray,
    deformed: np.ndarray,
    roi,
):
    """Analyze one pair with the given backend and return a DICResult.

    The test label "TplMatch-ICGN" selects TplMatch with IC-GN refinement.
    """
    subpixel = "parabola"
    if method == "TplMatch-ICGN":
        method = "TplMatch"
        subpixel = "icgn"
    if method == "muDIC":
        params = DICParameters(
            method="muDIC",
            n_elements_x=6, n_elements_y=6,
            b_spline_order=2, mudic_seed=5,
            mudic_max_iter=60, mudic_tol=1e-7,
            update_reference=False,
        )
    else:
        params = DICParameters(
            method=method,
            subset_size=31, step_size=12, search_range=12,
            update_reference=False, n_workers=1,
            subpixel_method=subpixel,
        )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(ref, roi=roi)
        return engine.process_frame(deformed)
    finally:
        engine.close()


# ----------------------------------------------------------
# Fixtures
# ----------------------------------------------------------

SIZE = 300
ROI = (50, 50, SIZE - 100, SIZE - 100)  # keep inside the image to avoid interpolation breakdown at the edges

# Whether muDIC can be imported (skip muDIC cases when not installed)
try:
    import muDIC  # noqa: F401
    _HAS_MUDIC = True
except ModuleNotFoundError as exc:
    if exc.name != "muDIC":
        raise
    _HAS_MUDIC = False


@pytest.fixture(scope="module")
def speckle():
    return make_speckle(SIZE, seed=0)


def _backends():
    yield "TplMatch"
    yield "TplMatch-ICGN"   # IC-GN subpixel refinement
    if _HAS_MUDIC:
        yield pytest.param("muDIC")
    else:
        yield pytest.param(
            "muDIC", marks=pytest.mark.skip(reason="muDIC is not installed")
        )


ALL_BACKENDS = list(_backends())

# Acceptance tolerances for the interior means in these synthetic cases.
# Displacement tolerances are in pixels; strain tolerances are dimensionless.
ABS_STRAIN_TOL = 0.004   # absolute strain tolerance
ABS_DISP_TOL = 0.15      # displacement tolerance [px]
CROSS_TOL = 0.003        # tolerance for leakage into components that were not applied


# ----------------------------------------------------------
# Rigid translation -> zero strain, matching displacement
# ----------------------------------------------------------

@pytest.mark.parametrize("method", ALL_BACKENDS)
def test_rigid_translation(method, speckle):
    """Rigid translation: u~=tx, v~=ty, all strain components ~=0."""
    tx, ty = 5.0, 3.0
    deformed = apply_uniform_deformation(speckle, tx=tx, ty=ty)
    res = run_dic(method, speckle, deformed, ROI)

    assert _interior_mean(res.u) == pytest.approx(tx, abs=ABS_DISP_TOL)
    assert _interior_mean(res.v) == pytest.approx(ty, abs=ABS_DISP_TOL)
    assert _interior_mean(res.exx) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(res.eyy) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(res.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Uniaxial stretch exx
# ----------------------------------------------------------

@pytest.mark.parametrize("method", ALL_BACKENDS)
@pytest.mark.parametrize("exx_true", [0.01, 0.03])
def test_uniaxial_exx(method, speckle, exx_true):
    """Uniaxial stretch in x: exx~=exx_true, eyy/exy~=0."""
    deformed = apply_uniform_deformation(speckle, exx=exx_true)
    res = run_dic(method, speckle, deformed, ROI)

    assert _interior_mean(res.exx) == pytest.approx(exx_true, abs=ABS_STRAIN_TOL)
    assert _interior_mean(res.eyy) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(res.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Uniaxial stretch eyy
# ----------------------------------------------------------

@pytest.mark.parametrize("method", ALL_BACKENDS)
def test_uniaxial_eyy(method, speckle):
    """Uniaxial stretch in y: eyy~=eyy_true, exx/exy~=0."""
    eyy_true = 0.02
    deformed = apply_uniform_deformation(speckle, eyy=eyy_true)
    res = run_dic(method, speckle, deformed, ROI)

    assert _interior_mean(res.eyy) == pytest.approx(eyy_true, abs=ABS_STRAIN_TOL)
    assert _interior_mean(res.exx) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(res.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Simple shear: tensor component exy
# ----------------------------------------------------------

@pytest.mark.parametrize("method", ALL_BACKENDS)
def test_simple_shear_exy(method, speckle):
    """Apply engineering shear g to du/dy -> tensor shear exy ~= g/2."""
    shear_eng = 0.02
    expected_exy_tensor = shear_eng / 2.0  # = 0.01
    deformed = apply_uniform_deformation(speckle, shear_eng=shear_eng)
    res = run_dic(method, speckle, deformed, ROI)

    assert _interior_mean(res.exy) == pytest.approx(
        expected_exy_tensor, abs=ABS_STRAIN_TOL
    )
    assert _interior_mean(res.exx) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(res.eyy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Biaxial stretch exx + eyy
# ----------------------------------------------------------

@pytest.mark.parametrize("method", ALL_BACKENDS)
def test_biaxial(method, speckle):
    """Check interior exx/eyy means against the two stretch increments and exy near zero."""
    exx_true, eyy_true = 0.02, 0.01
    deformed = apply_uniform_deformation(speckle, exx=exx_true, eyy=eyy_true)
    res = run_dic(method, speckle, deformed, ROI)

    assert _interior_mean(res.exx) == pytest.approx(exx_true, abs=ABS_STRAIN_TOL)
    assert _interior_mean(res.eyy) == pytest.approx(eyy_true, abs=ABS_STRAIN_TOL)
    assert _interior_mean(res.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Real muDIC: analysis-time finite-strain definitions
# ----------------------------------------------------------

@pytest.mark.skipif(not _HAS_MUDIC, reason="muDIC is not installed")
@pytest.mark.parametrize(
    "measure,expected_exx,expected_eyy",
    [
        (STRAIN_MEASURE_ENGINEERING, 0.02, 0.01),
        (
            STRAIN_MEASURE_GREEN_LAGRANGE,
            0.5 * (1.02 ** 2 - 1.0),
            0.5 * (1.01 ** 2 - 1.0),
        ),
        (STRAIN_MEASURE_TRUE, np.log(1.02), np.log(1.01)),
    ],
)
def test_mudic_analysis_time_finite_strain_matches_biaxial_truth(
    speckle, measure, expected_exx, expected_eyy,
):
    """Real muDIC must apply the selected strain definition during analysis."""
    params = DICParameters(
        method="muDIC",
        n_elements_x=6,
        n_elements_y=6,
        b_spline_order=2,
        mudic_seed=5,
        mudic_max_iter=60,
        mudic_tol=1e-7,
        update_reference=False,
        extra={"strain_measure": measure},
    )
    deformed = apply_uniform_deformation(speckle, exx=0.02, eyy=0.01)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=ROI)
        result = engine.process_frame(deformed)
    finally:
        engine.close()

    # The unprocessed path must preserve muDIC's analytical B-spline
    # derivative rather than silently switching to sampled-grid differences.
    assert result.strain_from_affine is True
    assert _interior_mean(result.exx) == pytest.approx(
        expected_exx, abs=0.002
    )
    assert _interior_mean(result.eyy) == pytest.approx(
        expected_eyy, abs=0.002
    )
    assert _interior_mean(result.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# muDIC reconstruction for three element-grid configurations
# ----------------------------------------------------------

@pytest.mark.skipif(not _HAS_MUDIC, reason="muDIC is not installed")
@pytest.mark.parametrize("n_elx,n_ely", [(4, 4), (8, 3), (5, 6)])
def test_mudic_reconstruction_for_listed_element_grids(speckle, n_elx, n_ely):
    """Check nonempty exx and its interior mean for the three listed element grids."""
    params = DICParameters(
        method="muDIC", n_elements_x=n_elx, n_elements_y=n_ely,
        b_spline_order=2, mudic_seed=5, mudic_max_iter=40,
        update_reference=False,
    )
    deformed = apply_uniform_deformation(speckle, exx=0.01)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=ROI)
        res = engine.process_frame(deformed)
    finally:
        engine.close()

    # Check nonempty output and the specified strain tolerance.
    assert res.exx.size > 0
    assert _interior_mean(res.exx) == pytest.approx(0.01, abs=ABS_STRAIN_TOL)


@pytest.mark.skipif(not _HAS_MUDIC, reason="muDIC is not installed")
@pytest.mark.parametrize(
    "postprocess",
    [
        pytest.param({"strain_window": 3}, id="strain-window"),
        pytest.param(
            {"displacement_smoothing_sigma": 0.8}, id="displacement-smoothing"
        ),
        pytest.param({"disp_reg_lambda": 1.0}, id="regularization"),
    ],
)
def test_mudic_postprocessing_preserves_known_uniform_strain(
    speckle, postprocess,
):
    """Check the exx interior mean for each listed displacement post-processing option."""
    params = DICParameters(
        method="muDIC",
        n_elements_x=6,
        n_elements_y=6,
        b_spline_order=2,
        mudic_seed=5,
        mudic_max_iter=60,
        mudic_tol=1e-7,
        update_reference=False,
        **postprocess,
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=ROI)
        result = engine.process_frame(
            apply_uniform_deformation(speckle, exx=0.01)
        )
    finally:
        engine.close()

    assert _interior_mean(result.exx) == pytest.approx(0.01, abs=0.002)
    assert _interior_mean(result.eyy) == pytest.approx(0.0, abs=CROSS_TOL)
    assert _interior_mean(result.exy) == pytest.approx(0.0, abs=CROSS_TOL)


@pytest.mark.skipif(not _HAS_MUDIC, reason="muDIC is not installed")
def test_mudic_sequential_reference_accumulates_rigid_translation(speckle):
    """Real muDIC sequential updates must retain initial-reference displacement.

    The second target is shifted twice as far as the first target.  muDIC
    solves each adjacent pair, while SHINARI must transport and accumulate
    those increments so the returned displacement remains relative to the
    original reference image.  Rigid motion must also remain strain-free.
    """
    params = DICParameters(
        method="muDIC",
        n_elements_x=6,
        n_elements_y=6,
        b_spline_order=2,
        mudic_seed=5,
        mudic_max_iter=60,
        mudic_tol=1e-7,
        update_reference=True,
    )
    frame_1 = apply_uniform_deformation(speckle, tx=2.0, ty=1.0)
    frame_2 = apply_uniform_deformation(speckle, tx=4.0, ty=2.0)

    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=ROI)
        result_1 = engine.process_frame(frame_1)
        result_2 = engine.process_frame(frame_2)
    finally:
        engine.close()

    for result, expected_u, expected_v in (
        (result_1, 2.0, 1.0),
        (result_2, 4.0, 2.0),
    ):
        finite = np.isfinite(result.u) & np.isfinite(result.v)
        # Check at least 60% finite displacement points and the interior means.
        assert np.count_nonzero(finite) >= int(0.60 * finite.size)
        assert _interior_mean(result.u) == pytest.approx(
            expected_u, abs=ABS_DISP_TOL
        )
        assert _interior_mean(result.v) == pytest.approx(
            expected_v, abs=ABS_DISP_TOL
        )
        assert _interior_mean(result.exx) == pytest.approx(0.0, abs=CROSS_TOL)
        assert _interior_mean(result.eyy) == pytest.approx(0.0, abs=CROSS_TOL)
        assert _interior_mean(result.exy) == pytest.approx(0.0, abs=CROSS_TOL)


@pytest.mark.skipif(not _HAS_MUDIC, reason="muDIC is not installed")
def test_mudic_sequential_reference_composes_uniform_stretch(speckle):
    """Check cumulative strain after two prescribed one-percent stretches."""
    pair_stretch = 1.01
    cumulative_strains = (pair_stretch - 1.0, pair_stretch ** 2 - 1.0)
    params = DICParameters(
        method="muDIC",
        n_elements_x=6,
        n_elements_y=6,
        b_spline_order=2,
        mudic_seed=5,
        mudic_max_iter=60,
        mudic_tol=1e-7,
        update_reference=True,
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=ROI)
        results = [
            engine.process_frame(
                apply_uniform_deformation(speckle, exx=cumulative_strain)
            )
            for cumulative_strain in cumulative_strains
        ]
    finally:
        engine.close()

    for result, expected_exx in zip(results, cumulative_strains):
        assert _interior_mean(result.exx) == pytest.approx(
            expected_exx, abs=ABS_STRAIN_TOL
        )
        assert _interior_mean(result.eyy) == pytest.approx(0.0, abs=CROSS_TOL)
        assert _interior_mean(result.exy) == pytest.approx(0.0, abs=CROSS_TOL)


# ----------------------------------------------------------
# Finite strain for stretch at zero and five degrees of rotation
# ----------------------------------------------------------
# F = R(theta) @ diag(lx, ly), so C = F.T @ F = diag(lx^2, ly^2).
# Green-Lagrange strain is (C-I)/2; logarithmic strain is log(C)/2.
# Both are rotation independent for this affine field. Engineering strain
# uses sym(F-I), which depends on theta. The image tests use TplMatch with
# IC-GN refinement at theta=0 and 5 degrees.
ROT_LX, ROT_LY = 1.05, 0.97     # principal stretch (5% elongation / 3% shrinkage)
ROT_GL_XX = 0.5 * (ROT_LX ** 2 - 1.0)   # +0.05125
ROT_GL_YY = 0.5 * (ROT_LY ** 2 - 1.0)   # -0.029550
ROT_TRUE_XX = np.log(ROT_LX)            # +0.0487902...
ROT_TRUE_YY = np.log(ROT_LY)            # -0.0304592...


def _F_rot_stretch(theta_deg, lx, ly):
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
    return R @ np.diag([lx, ly]).astype(np.float64)


def _apply_F_about_center(ref, F):
    """Apply the deformation gradient F about the image center (keeps displacement bounded by fixing the center)."""
    size = ref.shape[0]
    cx = cy = (size - 1) / 2.0
    M = np.float32([
        [F[0, 0], F[0, 1], cx - (F[0, 0] * cx + F[0, 1] * cy)],
        [F[1, 0], F[1, 1], cy - (F[1, 0] * cx + F[1, 1] * cy)],
    ])
    return cv2.warpAffine(ref, M, (size, size), flags=cv2.INTER_CUBIC)


def _run_rot(ref, deformed):
    """Analyze one pair with TplMatch + IC-GN, using a wider search range to tolerate rotation."""
    params = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=22,
        update_reference=False, n_workers=1, subpixel_method="icgn",
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(ref, roi=ROI)
        return engine.process_frame(deformed)
    finally:
        engine.close()


def _measure(res, measure):
    out = recompute_result_strain_measure(res, measure, step=12.0)
    return _interior_mean(out.exx), _interior_mean(out.eyy), _interior_mean(out.exy)


def test_finite_strain_rotation_invariant_end_to_end(speckle):
    """Compare selected finite-strain interior means with affine formulas at zero and five degrees."""
    F0 = _F_rot_stretch(0.0, ROT_LX, ROT_LY)     # pure stretch (no rotation)
    F5 = _F_rot_stretch(5.0, ROT_LX, ROT_LY)     # 5 deg rotation + same stretch
    res0 = _run_rot(speckle, _apply_F_about_center(speckle, F0))
    res5 = _run_rot(speckle, _apply_F_about_center(speckle, F5))

    # --- Green-Lagrange: matches the closed form at theta=0, and is the same at theta=5 deg (rotation invariant) ---
    gl0 = _measure(res0, STRAIN_MEASURE_GREEN_LAGRANGE)
    gl5 = _measure(res5, STRAIN_MEASURE_GREEN_LAGRANGE)
    assert gl0[0] == pytest.approx(ROT_GL_XX, abs=ABS_STRAIN_TOL)
    assert gl0[1] == pytest.approx(ROT_GL_YY, abs=ABS_STRAIN_TOL)
    assert gl5[0] == pytest.approx(ROT_GL_XX, abs=2 * ABS_STRAIN_TOL)  # rotation invariant
    assert gl5[1] == pytest.approx(ROT_GL_YY, abs=2 * ABS_STRAIN_TOL)
    assert abs(gl5[0] - gl0[0]) < ABS_STRAIN_TOL   # theta=0 and theta=5 deg agree

    # --- True strain (Hencky): likewise matches the closed form and is rotation invariant ---
    tr0 = _measure(res0, STRAIN_MEASURE_TRUE)
    tr5 = _measure(res5, STRAIN_MEASURE_TRUE)
    assert tr0[0] == pytest.approx(ROT_TRUE_XX, abs=ABS_STRAIN_TOL)
    assert tr0[1] == pytest.approx(ROT_TRUE_YY, abs=ABS_STRAIN_TOL)
    assert tr5[0] == pytest.approx(ROT_TRUE_XX, abs=2 * ABS_STRAIN_TOL)  # rotation invariant
    assert abs(tr5[0] - tr0[0]) < ABS_STRAIN_TOL


def test_engineering_strain_rotation_dependence_for_affine_image_pairs(speckle):
    """Compare engineering and Green-Lagrange strain for the two rotation angles.

    At five degrees, sym(F-I) gives infinitesimal tensor shear
    sin(theta)*(lx-ly)/2, whereas Green-Lagrange shear is zero.
    """
    F0 = _F_rot_stretch(0.0, ROT_LX, ROT_LY)
    F5 = _F_rot_stretch(5.0, ROT_LX, ROT_LY)
    res0 = _run_rot(speckle, _apply_F_about_center(speckle, F0))
    res5 = _run_rot(speckle, _apply_F_about_center(speckle, F5))
    eng0 = _measure(res0, STRAIN_MEASURE_ENGINEERING)
    eng5 = _measure(res5, STRAIN_MEASURE_ENGINEERING)
    gl5 = _measure(res5, STRAIN_MEASURE_GREEN_LAGRANGE)

    # At theta=0, engineering exx ~= lx-1 and shear ~= 0.
    assert eng0[0] == pytest.approx(ROT_LX - 1.0, abs=ABS_STRAIN_TOL)
    assert eng0[2] == pytest.approx(0.0, abs=CROSS_TOL)

    # Compare the infinitesimal tensor shear with sin(theta)*(lx-ly)/2 at five degrees.
    expected_exy = 0.5 * np.sin(np.radians(5.0)) * (ROT_LX - ROT_LY)   # ~= +0.00349
    assert eng5[2] == pytest.approx(expected_exy, abs=CROSS_TOL)
    # Check Green-Lagrange shear near zero and smaller than infinitesimal shear.
    assert abs(gl5[2]) < CROSS_TOL
    assert abs(eng5[2]) > abs(gl5[2])
    # Engineering exx changes from its theta=0 value (lx-1) under rotation (cos(theta)*lx-1 != lx-1).
    assert abs(eng5[0] - (ROT_LX - 1.0)) > 0.002


# ----------------------------------------------------------
# DIC comparison for a synthetic indentation-shaped displacement field
# ----------------------------------------------------------
# v(X,Y)=A*exp(-(X-xc)^2/(2*w^2))*exp(-(Y-ys)/L), u=0.
# This prescribed field is a numerical test input, not a contact-mechanics
# solution. Comparisons sample one center point and one off-center point.
_IND_XC, _IND_YS, _IND_A, _IND_W, _IND_L = 100.0, 50.0, 22.0, 35.0, 100.0






def _ind_warp(speckle):
    """Warp the image using the inverse map of y=Y+v(X,Y), with x=X.

    remap samples dst(x,y)=src(mapx,mapy). Twelve fixed-point updates
    approximate the reference Y satisfying Y+v(X,Y)=y.
    """
    size = speckle.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dx = xx - _IND_XC
    gx = np.exp(-dx ** 2 / (2 * _IND_W ** 2))
    ymap = yy.copy()
    for _ in range(12):   # Fixed-point update Y <- y - v(X,Y).
        gy = np.exp(-(ymap - _IND_YS) / _IND_L)
        ymap = yy - _IND_A * gx * gy
    mapx = xx.astype(np.float32)
    mapy = ymap.astype(np.float32)
    return cv2.remap(speckle, mapx, mapy, interpolation=cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT)


def test_synthetic_indentation_matches_sampled_grid_reference(speckle):
    """Compare displacement and strain at one center and one off-center grid point.

    The strain reference samples the prescribed displacement on the recovered
    reference grid and uses the same gradient and strain functions as DIC.
    """
    deformed = _ind_warp(speckle)
    # Select the nearest grid points to (100, 67) and (130, 67).
    params = DICParameters(method="TplMatch", subset_size=31, step_size=10, search_range=30,
                           update_reference=False, n_workers=1, subpixel_method="icgn")
    roi = (55, 52, 90, 64)   # x,y,w,h (interior covering the dimple)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(speckle, roi=roi)
        res = engine.process_frame(deformed)
    finally:
        engine.close()

    res_gl = recompute_result_strain_measure(res, STRAIN_MEASURE_GREEN_LAGRANGE, step=10.0)
    res_tr = recompute_result_strain_measure(res, STRAIN_MEASURE_TRUE, step=10.0)

    # Reference (pre-deformation) subset center = tracked position - displacement.
    poi0_x = res.grid_x - res.u
    poi0_y = res.grid_y - res.v

    # Sample the prescribed displacement on the recovered reference grid.
    # The comparison shares gradient discretization and strain formulas
    # with the DIC result; it is not an independent closed-form strain check.
    dxg = poi0_x - _IND_XC
    gxg = np.exp(-dxg ** 2 / (2 * _IND_W ** 2))
    gyg = np.exp(-(poi0_y - _IND_YS) / _IND_L)
    u_an = np.zeros_like(poi0_x)
    v_an = _IND_A * gxg * gyg
    an = {
        "en": strain_fields_from_displacement(u_an, v_an, 10.0, measure=STRAIN_MEASURE_ENGINEERING),
        "gl": strain_fields_from_displacement(u_an, v_an, 10.0, measure=STRAIN_MEASURE_GREEN_LAGRANGE),
        "tr": strain_fields_from_displacement(u_an, v_an, 10.0, measure=STRAIN_MEASURE_TRUE),
    }
    dic = {
        "en": (res.exx, res.eyy, res.exy),
        "gl": (res_gl.exx, res_gl.eyy, res_gl.exy),
        "tr": (res_tr.exx, res_tr.eyy, res_tr.exy),
    }

    def nearest(px, py):
        d2 = (poi0_x - px) ** 2 + (poi0_y - py) ** 2
        return np.unravel_index(np.nanargmin(d2), d2.shape)

    # Use dimensionless strain tolerances 0.02 at the center and 0.035
    # at the selected off-center point.
    TOL_CENTER = 0.02
    TOL_EDGE = 0.035

    # Check displacement at the two selected grid points.
    ci = nearest(100.0, 67.0)
    ei = nearest(130.0, 67.0)
    for idx, lab in [(ci, "center"), (ei, "edge")]:
        assert float(res.u[idx]) == pytest.approx(float(u_an[idx]), abs=0.8), f"{lab} u"
        assert float(res.v[idx]) == pytest.approx(float(v_an[idx]), abs=0.8), f"{lab} v"

    # Compare center strain values with the sampled-grid reference.
    assert float(res.eyy[ci]) < -0.10, f"center eyy must be below -0.10: eyy={float(res.eyy[ci]):.3f}"
    assert abs(float(res.exy[ci])) < 0.04, f"center abs(exy) must be below 0.04: exy={float(res.exy[ci]):.3f}"
    for m in ("en", "gl", "tr"):
        for k in range(3):
            assert float(dic[m][k][ci]) == pytest.approx(float(an[m][k][ci]), abs=TOL_CENTER), \
                f"center {m}[{k}] DIC={float(dic[m][k][ci]):.3f} an={float(an[m][k][ci]):.3f}"
    # Compare the three strain definitions under compression at the center.
    c_en, c_gl, c_tr = float(res.eyy[ci]), float(res_gl.eyy[ci]), float(res_tr.eyy[ci])
    assert c_tr < c_en < c_gl, f"center strains must satisfy true < engineering < Green-Lagrange: tr={c_tr:.3f} en={c_en:.3f} gl={c_gl:.3f}"
    assert (c_en - c_gl) < -0.008 and (c_tr - c_en) < -0.008, \
        f"center strain differences must both be below -0.008: en-gl={c_en-c_gl:.3f} tr-en={c_tr-c_en:.3f}"

    # Compare the selected off-center strain values with the sampled-grid reference.
    assert abs(float(res.exy[ei])) > 0.05, f"selected off-center abs(exy) must exceed 0.05: exy={float(res.exy[ei]):.3f}"
    for m in ("en", "gl", "tr"):
        for k in range(3):
            assert float(dic[m][k][ei]) == pytest.approx(float(an[m][k][ei]), abs=TOL_EDGE), \
                f"edge {m}[{k}] DIC={float(dic[m][k][ei]):.3f} an={float(an[m][k][ei]):.3f}"
    # At the selected off-center point, check the finite-strain contribution
    # from the vertical-displacement gradient: GL exx exceeds engineering exx.
    assert float(res.exx[ei]) == pytest.approx(0.0, abs=0.03), f"selected off-center engineering exx must be near zero (abs tolerance 0.03): {float(res.exx[ei]):.3f}"
    assert float(res_gl.exx[ei]) - float(res.exx[ei]) > 0.008, \
        f"selected off-center GL exx minus engineering exx must exceed 0.008: GLexx-engexx={float(res_gl.exx[ei])-float(res.exx[ei]):.3f}"
