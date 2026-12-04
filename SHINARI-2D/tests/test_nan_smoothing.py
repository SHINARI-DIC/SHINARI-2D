"""Test displacement smoothing and strain computation with NaN missing values.

Synthetic affine fields cover isolated and clustered missing points, finite
regions, and selected strain components after smoothing and differentiation.
"""

import numpy as np
import pytest

from src.core.dic_engine import (
    smooth_field_preserve_gradient,
    strain_fields_from_displacement,
)


def _affine(rows=30, cols=40, a=1.0, bx=0.05, by=-0.02):
    eta, xi = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return (a + bx * xi + by * eta).astype(np.float32)


class TestSmoothFieldNaN:
    def test_finite_affine_field_is_preserved_within_tolerance(self):
        """A NaN-free affine field stays within 1e-3 of its input after smoothing."""
        f = _affine()
        out = smooth_field_preserve_gradient(f, sigma=2.0)
        np.testing.assert_allclose(out, f, atol=1e-3)
        assert np.all(np.isfinite(out))

    def test_nan_stays_put_and_does_not_spread(self):
        """An isolated missing value remains at the same grid point after smoothing."""
        f = _affine()
        f[15, 20] = np.nan
        out = smooth_field_preserve_gradient(f, sigma=2.0)
        nan_out = ~np.isfinite(out)
        assert nan_out.sum() == 1
        assert nan_out[15, 20]
        # Neighboring grid points remain finite and stay close to the affine field value
        assert abs(out[15, 21] - _affine()[15, 21]) < 0.05
        assert abs(out[14, 20] - _affine()[14, 20]) < 0.05

    def test_nan_not_silently_filled(self):
        """The original missing point remains non-finite after smoothing."""
        f = _affine()
        f[5, 5] = np.nan
        out = smooth_field_preserve_gradient(f, sigma=1.0)
        assert not np.isfinite(out[5, 5])

    def test_valid_values_far_from_nan_unaffected(self):
        """Pixels sufficiently far from the NaN match the result of smoothing without any NaN."""
        f0 = _affine()
        f1 = f0.copy()
        f1[2, 2] = np.nan
        out0 = smooth_field_preserve_gradient(f0, sigma=1.5)
        out1 = smooth_field_preserve_gradient(f1, sigma=1.5)
        # Far away (>6σ away) the results are effectively identical
        np.testing.assert_allclose(out1[15:, 15:], out0[15:, 15:], atol=1e-4)

    def test_cluster_of_nan_handled(self):
        """Even a 3x3 cluster of NaN leaves the rest finite; only the cluster comes back as NaN."""
        f = _affine()
        f[10:13, 10:13] = np.nan
        out = smooth_field_preserve_gradient(f, sigma=2.0)
        assert (~np.isfinite(out)).sum() == 9
        assert np.all(np.isfinite(np.delete(out.ravel(),
                                            np.flatnonzero(~np.isfinite(f.ravel())))))

    def test_all_nan_field_returns_nonfinite_values(self):
        f = np.full((12, 12), np.nan, dtype=np.float32)
        out = smooth_field_preserve_gradient(f, sigma=1.0)
        assert np.all(~np.isfinite(out))


class TestStrainPipelineWithNaN:
    def test_smoothed_affine_point_gradients_limit_nan_counts(self):
        """Bound the NaN counts for the smoothed affine field with pointwise gradients."""
        u = _affine(bx=0.10, by=0.0)
        v = _affine(bx=0.0, by=0.05)
        u[15, 20] = np.nan
        v[15, 20] = np.nan
        exx, eyy, exy = strain_fields_from_displacement(
            u, v, step=5.0, displacement_smoothing_sigma=2.0, strain_window=1)
        # Bound missing entries in Exx, Eyy, and Exy for this isolated point.
        assert np.isnan(exx).sum() <= 3
        assert np.isnan(eyy).sum() <= 3
        assert np.isnan(exy).sum() <= 6

    def test_windowed_affine_strain_has_finite_exx_and_eyy(self):
        """For an affine field with one missing point, window fitting yields finite Exx and Eyy."""
        u = _affine(bx=0.10, by=0.0)
        v = _affine(bx=0.0, by=0.05)
        u[15, 20] = np.nan
        v[15, 20] = np.nan
        exx, eyy, exy = strain_fields_from_displacement(
            u, v, step=5.0, displacement_smoothing_sigma=1.5, strain_window=5)
        assert np.all(np.isfinite(exx))
        assert np.all(np.isfinite(eyy))
        np.testing.assert_allclose(exx, 0.10 / 5.0, atol=1e-2)
