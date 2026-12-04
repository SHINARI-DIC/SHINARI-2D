"""Unit tests for displacement-field regularization (regularize_displacement / disp_reg_lambda).

Properties verified under the synthetic conditions below:
  1. At lambda=0, the tested float32 field is unchanged (bit-exact).
  2. Rigid-body translation (constant displacement) has zero curvature, so the tested strain
     components remain within 1e-6 of zero.
  3. Constant displacement plus Gaussian noise: normal-strain standard deviations decrease by more than a factor of three.
  4. A linear ramp (constant strain) is preserved within 2% in the tested
     interior for the selected regularization strength. This does not establish
     preservation of arbitrary local strain or behavior at the boundary.
  5. The NaN mask is preserved for the tested isolated and adjacent missing values.
"""
import numpy as np
import pytest

from src.core.dic_engine import (
    regularize_displacement,
    strain_fields_from_displacement,
)


def _strain_std(u, v, step=1.0, lam=0.0):
    exx, eyy, exy = strain_fields_from_displacement(
        u, v, step, disp_reg_lambda=lam
    )
    return float(np.nanstd(exx)), float(np.nanstd(eyy))


def test_lambda_zero_is_identity():
    rng = np.random.default_rng(0)
    f = rng.standard_normal((30, 40)).astype(np.float32)
    before = f.copy()
    out = regularize_displacement(f, 0.0)
    assert out.dtype == before.dtype
    assert out.tobytes() == before.tobytes()
    assert f.tobytes() == before.tobytes()


def test_constant_field_zero_strain():
    u = np.full((40, 40), 5.0, dtype=np.float32)   # rigid-body translation
    v = np.full((40, 40), -3.0, dtype=np.float32)
    for lam in (0.0, 100.0):
        fields = strain_fields_from_displacement(u, v, 1.0, disp_reg_lambda=lam)
        assert len(fields) == 3
        for field in fields:
            assert field.shape == u.shape
            # Uniform but nonzero strain has zero spread too; verify the
            # actual normal and shear strains, with all values finite.
            assert np.isfinite(field).all()
            np.testing.assert_allclose(field, 0.0, rtol=0.0, atol=1e-6)


def test_rigid_translation_plus_noise_reduces_strain_spread():
    rng = np.random.default_rng(1)
    base_u = np.full((48, 48), 5.0, dtype=np.float32)
    base_v = np.full((48, 48), 0.0, dtype=np.float32)
    # Gaussian displacement noise with standard deviation 0.03 px
    u = base_u + rng.normal(0.0, 0.03, base_u.shape).astype(np.float32)
    v = base_v + rng.normal(0.0, 0.03, base_v.shape).astype(np.float32)
    sx0, sy0 = _strain_std(u, v, lam=0.0)
    sx1, sy1 = _strain_std(u, v, lam=80.0)
    # Each normal-strain standard deviation decreases by more than a factor of three
    assert sx1 < sx0 / 3.0
    assert sy1 < sy0 / 3.0


def test_linear_ramp_strain_preserved_interior():
    # u(x) = a*x, i.e. constant strain exx = a/step. Confirm the interior strain is preserved by regularization.
    rows, cols, step = 50, 50, 1.0
    a = 0.01  # dimensionless strain of 1% for step=1 px
    x = np.arange(cols, dtype=np.float32)[None, :]
    u = np.repeat(a * x, rows, axis=0).astype(np.float32)
    v = np.zeros((rows, cols), dtype=np.float32)
    exx0, _, _ = strain_fields_from_displacement(u, v, step, disp_reg_lambda=0.0)
    exx1, _, _ = strain_fields_from_displacement(u, v, step, disp_reg_lambda=80.0)
    # For this linear-ramp input and selected coefficient, interior strain is
    # within 2%; this assertion makes no claim about localized strain.
    core0 = exx0[4:-4, 4:-4]
    core1 = exx1[4:-4, 4:-4]
    assert np.allclose(core0, a, atol=1e-4)
    rel_err = np.abs(core1 - a) / a
    assert rel_err.max() < 0.02


def test_nan_not_propagated():
    rng = np.random.default_rng(2)
    f = rng.standard_normal((40, 40)).astype(np.float32)
    f[10, 10] = np.nan
    f[20:22, 30:32] = np.nan
    out = regularize_displacement(f, 50.0)
    nan_in = ~np.isfinite(f)
    nan_out = ~np.isfinite(out)
    assert np.array_equal(nan_in, nan_out)        # NaN stays only at the same locations
    assert np.all(np.isfinite(out[~nan_in]))      # everything else is finite (no propagation)


if __name__ == "__main__":
    # Print normal-strain standard deviations for selected regularization strengths.
    rng = np.random.default_rng(1)
    base = np.full((48, 48), 5.0, dtype=np.float32)
    u = base + rng.normal(0.0, 0.03, base.shape).astype(np.float32)
    v = np.zeros_like(base) + rng.normal(0.0, 0.03, base.shape).astype(np.float32)
    for lam in (0.0, 20.0, 80.0, 200.0):
        sx, sy = _strain_std(u, v, lam=lam)
        print(f"  λ={lam:6.1f}  std(exx)={sx:.5e}  std(eyy)={sy:.5e}")
