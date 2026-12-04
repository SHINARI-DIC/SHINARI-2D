"""Compare strain formulas with analytic uniform and localized deformation fields.

For F = R(theta) @ U, U = diag(lx, ly) acts before the rigid rotation R.
The right Cauchy-Green tensor C = F.T @ F = U**2 is independent of R.
Green-Lagrange strain is 0.5*(C-I); material logarithmic Hencky strain (the true-strain option) is 0.5*log(C),
where log denotes the matrix logarithm. The engineering option uses the
infinitesimal strain 0.5*(grad(u)+grad(u).T), which depends on finite rotation.
Returned exy is the tensor shear component; engineering shear is 2*exy
for the infinitesimal measure.

Grid indices are [row, col] = [y, x]. Uniform displacement u=(F-I)X gives
analytic gradients (F00-1, F01, F10, F11-1). Tests compare selected cases
with these formulas directly and through the displacement-gradient path.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import (
    DICResult,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
    _displacement_gradients,
    recompute_result_strain_measure,
    strain_fields_from_displacement,
    strain_tensor_from_gradients,
    principal_strains,
)


# ----------------------------------------------------------
# Analytic deformation gradient and displacement field
# ----------------------------------------------------------

def F_rot_stretch(theta_deg: float, lx: float, ly: float) -> np.ndarray:
    """Return F = R(theta) @ diag(lx, ly), applying stretch before rotation."""
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)],
                  [np.sin(th),  np.cos(th)]], dtype=np.float64)
    U = np.diag([lx, ly]).astype(np.float64)
    return R @ U


def grad_entries(F: np.ndarray):
    """Return the analytic gradients (du_dx, du_dy, dv_dx, dv_dy) of the uniform deformation u=(F-I)X, i.e. the components of (F-I)."""
    G = F - np.eye(2)
    return G[0, 0], G[0, 1], G[1, 0], G[1, 1]


def build_displacement_grid(F: np.ndarray, n: int = 40, step: float = 2.0):
    """Lay out the uniform deformation u=(F-I)X on an n x n grid and return (u_field, v_field) (float64)."""
    G = F - np.eye(2)
    rows = cols = n
    Y, X = np.meshgrid(np.arange(rows) * step, np.arange(cols) * step, indexing="ij")
    u = G[0, 0] * X + G[0, 1] * Y
    v = G[1, 0] * X + G[1, 1] * Y
    return u, v


LX, LY = 1.10, 0.95
THETAS = [0.0, 10.0, 30.0, 60.0]

# Closed form (theta independent)
GL_XX = 0.5 * (LX ** 2 - 1.0)   # +0.105
GL_YY = 0.5 * (LY ** 2 - 1.0)   # -0.04875
TRUE_XX = np.log(LX)            #  0.0953101798...
TRUE_YY = np.log(LY)            # -0.0512932943...


# ----------------------------------------------------------
# (1) Direct formula comparison with float64 tolerances
# ----------------------------------------------------------

@pytest.mark.parametrize("theta", THETAS)
def test_green_lagrange_exact_and_rotation_invariant(theta):
    a, b, c, d = grad_entries(F_rot_stretch(theta, LX, LY))
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_GREEN_LAGRANGE)
    assert float(exx) == pytest.approx(GL_XX, abs=1e-12)
    assert float(eyy) == pytest.approx(GL_YY, abs=1e-12)
    assert float(exy) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("theta", THETAS)
def test_true_strain_exact_and_rotation_invariant(theta):
    a, b, c, d = grad_entries(F_rot_stretch(theta, LX, LY))
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
    assert float(exx) == pytest.approx(TRUE_XX, abs=1e-12)
    assert float(eyy) == pytest.approx(TRUE_YY, abs=1e-12)
    assert float(exy) == pytest.approx(0.0, abs=1e-12)


def test_engineering_is_rotation_contaminated():
    """Compare infinitesimal exx at zero and 30-degree superposed rotation."""
    a0, b0, c0, d0 = grad_entries(F_rot_stretch(0.0, LX, LY))
    a3, b3, c3, d3 = grad_entries(F_rot_stretch(30.0, LX, LY))
    exx0, _, _ = strain_tensor_from_gradients(a0, b0, c0, d0, STRAIN_MEASURE_ENGINEERING)
    exx3, _, _ = strain_tensor_from_gradients(a3, b3, c3, d3, STRAIN_MEASURE_ENGINEERING)
    # Infinitesimal exx is lx-1 at zero rotation and cos(theta)*lx-1 otherwise.
    assert float(exx0) == pytest.approx(LX - 1.0, abs=1e-12)
    assert abs(float(exx3) - float(exx0)) > 0.10   # shifts by more than 0.1 due to rotation


def test_pure_rotation_gives_zero_finite_strain():
    """Under pure rotation (no stretch), both Green-Lagrange and true strain are exactly zero; infinitesimal strain is nonzero."""
    for theta in (5.0, 30.0, 60.0):
        a, b, c, d = grad_entries(F_rot_stretch(theta, 1.0, 1.0))
        gl = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_GREEN_LAGRANGE)
        tr_ = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
        assert np.allclose([float(x) for x in gl], 0.0, atol=1e-12)
        assert np.allclose([float(x) for x in tr_], 0.0, atol=1e-12)
        eng = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_ENGINEERING)
        # Infinitesimal strain exx=eyy=cos(theta)-1 != 0
        assert abs(float(eng[0])) > 1e-3


def test_principal_finite_strain_matches_diagonal():
    """For diagonal C, principal Green-Lagrange strains equal 0.5*(Cii-1)."""
    a, b, c, d = grad_entries(F_rot_stretch(30.0, LX, LY))
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_GREEN_LAGRANGE)
    e1, e2 = principal_strains(np.float64(exx), np.float64(eyy), np.float64(exy))
    assert float(e1) == pytest.approx(max(GL_XX, GL_YY), abs=1e-12)
    assert float(e2) == pytest.approx(min(GL_XX, GL_YY), abs=1e-12)


# ----------------------------------------------------------
# (2) Isotropic stretch with indeterminate principal directions
# ----------------------------------------------------------

def test_true_strain_isotropic_no_nan():
    """Equal stretches give isotropic C; its principal directions are undetermined."""
    lam = 1.08
    for theta in (0.0, 45.0):
        a, b, c, d = grad_entries(F_rot_stretch(theta, lam, lam))
        exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
        assert np.isfinite([float(exx), float(eyy), float(exy)]).all()
        assert float(exx) == pytest.approx(np.log(lam), abs=1e-12)
        assert float(eyy) == pytest.approx(np.log(lam), abs=1e-12)
        assert float(exy) == pytest.approx(0.0, abs=1e-12)


def test_true_strain_field_isotropic_no_nan():
    """A 2D array (some points isotropic) must not propagate NaN."""
    a = np.array([[0.1, 0.0], [0.05, 0.0]])      # All points are isotropic; some have zero deformation.
    b = np.zeros((2, 2)); c = np.zeros((2, 2)); d = np.array([[0.1, 0.0], [0.05, 0.0]])
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
    assert np.isfinite(exx).all() and np.isfinite(eyy).all() and np.isfinite(exy).all()


def test_true_strain_singular_F_yields_nan_not_silent_huge_value():
    """Singular F=diag(1, 0) gives invalid logarithmic strain components (NaN)."""
    a = np.array([0.0]); b = np.array([0.0]); c = np.array([0.0])
    d = np.array([-1.0])   # F = diag(1, 0) -> completely collapses in that direction
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
    assert np.isnan(exx).all() and np.isnan(eyy).all() and np.isnan(exy).all()


def test_hencky_strain_is_finite_for_point_seven_stretch():
    """A stretch ratio of 0.7 gives finite Hencky eyy=log(0.7)."""
    a = np.array([0.0]); b = np.array([0.0]); c = np.array([0.0])
    d = np.array([-0.30])   # dv_dy=-0.3 -> stretch ratio 0.7
    exx, eyy, exy = strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)
    assert float(eyy[0]) == pytest.approx(np.log(0.70), abs=1e-12)
    assert float(exx[0]) == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(float(exy[0]))


# ----------------------------------------------------------
# (3) Displacement-grid differentiation and strain conversion
# ----------------------------------------------------------

@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("measure,exp", [
    (STRAIN_MEASURE_GREEN_LAGRANGE, (GL_XX, GL_YY)),
    (STRAIN_MEASURE_TRUE, (TRUE_XX, TRUE_YY)),
])
def test_strain_fields_end_to_end(theta, measure, exp):
    """Grid -> np.gradient -> measure. The interior-point mean matches the closed form (loose tolerance since it goes through float32)."""
    u, v = build_displacement_grid(F_rot_stretch(theta, LX, LY), n=40, step=2.0)
    exx, eyy, exy = strain_fields_from_displacement(u, v, step=2.0, measure=measure)
    inner = (slice(2, -2), slice(2, -2))
    assert np.nanmean(exx[inner]) == pytest.approx(exp[0], abs=1e-3)
    assert np.nanmean(eyy[inner]) == pytest.approx(exp[1], abs=1e-3)
    assert np.nanmean(exy[inner]) == pytest.approx(0.0, abs=1e-3)


# ----------------------------------------------------------
# (4) Engineering component values equal the gradient formula
# ----------------------------------------------------------

def test_engineering_default_component_values_equal_gradient_formula():
    """The default measure matches du_dx, dv_dy, and tensor shear 0.5*(du_dy+dv_dx)."""
    rng = np.random.default_rng(0)
    u = rng.standard_normal((30, 25)).astype(np.float32)
    v = rng.standard_normal((30, 25)).astype(np.float32)
    step = 3.0
    # Default path (measure omitted = engineering)
    exx, eyy, exy = strain_fields_from_displacement(u, v, step)
    # Apply the component formula to gradients from the shared preprocessing.
    du_dx, du_dy, dv_dx, dv_dy = _displacement_gradients(u, v, step)
    assert np.array_equal(exx, du_dx)
    assert np.array_equal(eyy, dv_dy)
    assert np.array_equal(exy, 0.5 * (du_dy + dv_dx))
    # Explicit measure="engineering" must also match.
    exx2, eyy2, exy2 = strain_fields_from_displacement(
        u, v, step, measure=STRAIN_MEASURE_ENGINEERING)
    assert np.array_equal(exx, exx2) and np.array_equal(eyy, eyy2) and np.array_equal(exy, exy2)


# ----------------------------------------------------------
# (5) recompute_result_strain_measure (recompute from an already-analyzed result)
# ----------------------------------------------------------

def _make_result(F: np.ndarray, n: int = 40, step: float = 2.0) -> DICResult:
    """Build a DICResult for uniform deformation F (exx/eyy/exy are initialized with engineering strain)."""
    u, v = build_displacement_grid(F, n=n, step=step)
    disp = np.stack([u, v], axis=-1)
    exx, eyy, exy = strain_fields_from_displacement(u, v, step)  # engineering
    rows = cols = n
    gx, gy = np.meshgrid(np.arange(cols) * step, np.arange(rows) * step)
    return DICResult(displacements=disp, correlation=np.ones((rows, cols)),
                     exx=exx, eyy=eyy, exy=exy, grid_x=gx, grid_y=gy, backend="test")


def test_recompute_engineering_is_noop_identity():
    """measure='engineering' returns the original result unchanged (same object identity, i.e. no recomputation)."""
    res = _make_result(F_rot_stretch(0.0, LX, LY))
    out = recompute_result_strain_measure(res, STRAIN_MEASURE_ENGINEERING, step=2.0)
    assert out is res
    out_none = recompute_result_strain_measure(res, None, step=2.0)
    assert out_none is res


@pytest.mark.parametrize("measure,exp", [
    (STRAIN_MEASURE_GREEN_LAGRANGE, (GL_XX, GL_YY)),
    (STRAIN_MEASURE_TRUE, (TRUE_XX, TRUE_YY)),
])
def test_recompute_finite_from_engineering_result(measure, exp):
    """Recompute finite strain from a result saved with engineering strain (theta=30 deg rotation) -> matches the closed form.
    Displacement and grid are left unchanged (scenario equivalent to an already-analyzed project)."""
    res = _make_result(F_rot_stretch(30.0, LX, LY))
    affine = [np.full_like(res.exx, i, dtype=np.float64) for i in range(4)]
    (res.affine_dudx, res.affine_dudy,
     res.affine_dvdx, res.affine_dvdy) = affine
    out = recompute_result_strain_measure(res, measure, step=2.0)
    assert out is not res
    # Unchanged fields (share the same array)
    assert out.displacements is res.displacements
    assert out.grid_x is res.grid_x and out.grid_y is res.grid_y
    assert out.affine_dudx is affine[0] and out.affine_dudy is affine[1]
    assert out.affine_dvdx is affine[2] and out.affine_dvdy is affine[3]
    inner = (slice(2, -2), slice(2, -2))
    assert np.nanmean(out.exx[inner]) == pytest.approx(exp[0], abs=1e-3)
    assert np.nanmean(out.eyy[inner]) == pytest.approx(exp[1], abs=1e-3)
    assert np.nanmean(out.exy[inner]) == pytest.approx(0.0, abs=1e-3)
    # e1/e2 are eigenvalues of the selected strain tensor.
    # Here that tensor is diagonal, so they equal its diagonal entries.
    assert np.nanmean(out.e1[inner]) == pytest.approx(max(exp), abs=1e-3)
    assert np.nanmean(out.e2[inner]) == pytest.approx(min(exp), abs=1e-3)


def test_engineering_window_component_values_equal_gradient_formula():
    """Engineering components match the shared gradients with a five-point window."""
    rng = np.random.default_rng(1)
    u = rng.standard_normal((20, 20)).astype(np.float32)
    v = rng.standard_normal((20, 20)).astype(np.float32)
    exx, eyy, exy = strain_fields_from_displacement(u, v, 2.0, strain_window=5)
    du_dx, du_dy, dv_dx, dv_dy = _displacement_gradients(u, v, 2.0, strain_window=5)
    assert np.array_equal(exx, du_dx)
    assert np.array_equal(eyy, dv_dy)
    assert np.array_equal(exy, 0.5 * (du_dy + dv_dx))


# ======================================================================
# Analytic checks of a prescribed localized vertical displacement field
# ======================================================================
# Prescribed Gaussian dimple in image coordinates (X right, Y down).
# Its center is X=xc=100 and the depth coordinate starts at Y=ys=50:
#   v(X,Y) = A*exp(-(X-xc)^2/(2w^2))*exp(-(Y-ys)/L)   (v>0=downward, decays with depth)
#   u(X,Y) = 0
# Closed-form gradients:
#   du/dX=du/dY=0,  dv/dX=-A*(X-xc)/w^2*gx*gy,  dv/dY=-A/L*gx*gy
# Consequently:
#   - At the dimple center X=xc: dv/dX=0 -> shear eps_xy=0, rotation
#     omega=0, eps_yy=-A/L*gy<0 (compression).
#   - At X=xc+-w: |dv/dX| is maximal -> shear + local rotation appear.
# The tests compare the three strain measures at two specified positions.
# This prescribed field is not a contact-mechanics solution or a DIC test.

IND_XC, IND_YS = 100.0, 50.0
IND_A, IND_W, IND_L = 22.0, 35.0, 100.0   # vertical amplitude / Gaussian width / depth decay length


def indentation_gradients(X, Y):
    """Return the closed-form gradients (du_dx, du_dy, dv_dx, dv_dy) of the indentation displacement field."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    dx = X - IND_XC
    gx = np.exp(-dx ** 2 / (2.0 * IND_W ** 2))
    gy = np.exp(-(Y - IND_YS) / IND_L)
    du_dx = np.zeros_like(X)
    du_dy = np.zeros_like(X)
    dv_dx = -IND_A * (dx / IND_W ** 2) * gx * gy
    dv_dy = -IND_A / IND_L * gx * gy
    return du_dx, du_dy, dv_dx, dv_dy




def _polar_rotation_deg(F):
    """Return polar rotation angle [deg], principal stretches, and Vt from SVD."""
    W, S, Vt = np.linalg.svd(F)
    R = W @ Vt
    if np.linalg.det(R) < 0:        # correct a reflection into a rotation
        W[:, -1] *= -1
        R = W @ Vt
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), S, Vt


def test_indentation_center_compression_no_shear():
    """At the dimple center (X=100): eps_yy<0 (compression), zero shear, zero rotation. With no rotation, the finite-vs-infinitesimal
    difference comes only from the nonlinearity of finite strain (small). Compressive-side ordering is true < eng < GL."""
    a, b, c, d = indentation_gradients(100.0, 60.0)
    en = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_ENGINEERING)]
    gl = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_GREEN_LAGRANGE)]
    tr = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)]
    # Compression eps_yy ~= -0.20 (at the dimple center)
    assert en[1] == pytest.approx(-0.199, abs=0.01)
    assert en[1] < -0.15
    # Zero shear and rotation (axis of symmetry)
    assert abs(en[2]) < 1e-9 and abs(gl[2]) < 1e-9 and abs(tr[2]) < 1e-9
    rot = 0.5 * (float(c) - float(b))   # omega = 1/2(dv/dx - du/dy)
    assert abs(rot) < 1e-9
    # eps_xx is 0 (u=0)
    assert abs(en[0]) < 1e-9 and abs(gl[0]) < 1e-9 and abs(tr[0]) < 1e-9
    # With no rotation, the finite-vs-infinitesimal difference is only nonlinearity, i.e. small (~0.02).
    assert abs(en[1] - gl[1]) < 0.03 and abs(en[1] - tr[1]) < 0.03
    # Compressive-side ordering: true (most negative) < eng < GL
    assert tr[1] < en[1] < gl[1]


def test_indentation_edge_rotation_finite_differs_from_small():
    """At X=xc+w, compare local rotation and tensor shear across strain measures."""
    a, b, c, d = indentation_gradients(135.0, 60.0)
    F = np.array([[1 + float(a), float(b)], [float(c), 1 + float(d)]])
    rot_deg, S, Vt = _polar_rotation_deg(F)
    # Significant local rotation under large deformation
    assert abs(rot_deg) > 8.0
    en = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_ENGINEERING)]
    gl = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_GREEN_LAGRANGE)]
    tr = [float(x) for x in strain_tensor_from_gradients(a, b, c, d, STRAIN_MEASURE_TRUE)]
    # Shear is nonzero at X=xc+w and zero at the dimple center.
    assert abs(en[2]) > 0.1
    # Infinitesimal exx is zero; Green-Lagrange Exx includes 0.5*(dv/dx)^2.
    assert abs(en[0]) < 1e-9
    assert gl[0] > 0.04
    # The selected field gives a component difference greater than 0.04.
    assert max(abs(en[i] - gl[i]) for i in range(3)) > 0.04
    # Green-Lagrange is unchanged (rotation invariant) even when computed from the right stretch U with rotation removed.
    # F=R@U with U=Vt.T@diag(S)@Vt for numpy SVD output.
    # Passing grad(u)=U-I gives the same Green-Lagrange strain through C=U@U.
    U = Vt.T @ np.diag(S) @ Vt
    glU = [float(x) for x in strain_tensor_from_gradients(
        U[0, 0] - 1.0, U[0, 1], U[1, 0], U[1, 1] - 1.0, STRAIN_MEASURE_GREEN_LAGRANGE)]
    assert np.allclose(gl, glU, atol=1e-9)
    # True strain is likewise rotation invariant.
    trU = [float(x) for x in strain_tensor_from_gradients(
        U[0, 0] - 1.0, U[0, 1], U[1, 0], U[1, 1] - 1.0, STRAIN_MEASURE_TRUE)]
    assert np.allclose(tr, trU, atol=1e-9)
