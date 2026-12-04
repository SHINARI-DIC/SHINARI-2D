"""
test_strain_window.py
=====================
Verification of the strain window (local least-squares plane fit,
lsq_plane_gradients / strain_fields_from_displacement).

Verification points:
  1. For the affine field, fitted gradients match the expected values within tolerance, including edges.
  2. For the seeded noise field, interior gradient standard deviations are less than half those from np.gradient.
  3. For a single missing sample, selected fitted gradients remain finite.
  4. With strain_window=1, the sampled strain fields match np.gradient within tolerance.
  5. DICParameters validation (even values are normalized to odd).
  6. Propagation through the correction pipeline (apply_correction_to_result).

How to run:
    python -m pytest tests/test_strain_window.py -v
"""

import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine,
    DICParameters,
    DICResult,
    lsq_plane_gradients,
    strain_fields_from_displacement,
)


def _affine_field(rows=20, cols=30, a=0.5, bx=0.02, by=-0.013):
    """Return a plane field u = a + bx*xi + by*eta (grid index coordinates)."""
    eta, xi = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return a + bx * xi + by * eta


class TestLsqPlaneGradients:
    def test_affine_gradients_within_tolerance_including_edges(self):
        bx, by, step = 0.02, -0.013, 5.0
        f = _affine_field(bx=bx, by=by)
        dfdy, dfdx = lsq_plane_gradients(f, step, 5)
        # Check the plane gradients within tolerance, including truncated edge windows.
        np.testing.assert_allclose(dfdx, bx / step, atol=1e-10)
        np.testing.assert_allclose(dfdy, by / step, atol=1e-10)

    def test_matches_np_gradient_on_affine(self):
        f = _affine_field()
        step = 2.0
        gy, gx = np.gradient(f, step)
        dfdy, dfdx = lsq_plane_gradients(f, step, 3)
        np.testing.assert_allclose(dfdx, gx, atol=1e-10)
        np.testing.assert_allclose(dfdy, gy, atol=1e-10)

    def test_noise_reduction_vs_gradient(self):
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 0.1, size=(40, 50))
        step = 1.0
        gy, gx = np.gradient(noise, step)
        dfdy5, dfdx5 = lsq_plane_gradients(noise, step, 5)
        # Compare interior points only (exclude edge one-sided-difference / shrunk-window differences)
        inner = (slice(4, -4), slice(4, -4))
        assert np.nanstd(dfdx5[inner]) < 0.5 * np.std(gx[inner])
        assert np.nanstd(dfdy5[inner]) < 0.5 * np.std(gy[inner])

    def test_single_nan_has_finite_gradients_at_selected_points(self):
        f = _affine_field()
        f[10, 15] = np.nan
        dfdy, dfdx = lsq_plane_gradients(f, 1.0, 5)
        # Check finite gradients at the missing sample and selected neighboring points.
        assert np.isfinite(dfdx[10, 15]) and np.isfinite(dfdy[10, 15])
        assert np.isfinite(dfdx[10, 16]) and np.isfinite(dfdy[9, 15])
        # Check the x-gradient at the missing sample against the plane gradient.
        np.testing.assert_allclose(dfdx[10, 15], 0.02, atol=1e-9)

    def test_all_nan_window_gives_nan(self):
        f = np.full((9, 9), np.nan)
        dfdy, dfdx = lsq_plane_gradients(f, 1.0, 3)
        assert np.all(np.isnan(dfdx)) and np.all(np.isnan(dfdy))

    def test_degenerate_single_row_of_valid_points_is_nan(self):
        # A single valid row cannot determine a two-dimensional plane; both gradients are NaN.
        f = np.full((7, 7), np.nan)
        f[3, :] = np.arange(7, dtype=float)
        dfdy, dfdx = lsq_plane_gradients(f, 1.0, 3)
        assert np.all(np.isnan(dfdx[3])) and np.all(np.isnan(dfdy[3]))


class TestStrainFieldsFromDisplacement:
    def test_window1_matches_np_gradient_within_tolerance(self):
        rng = np.random.default_rng(3)
        u = rng.normal(size=(15, 18))
        v = rng.normal(size=(15, 18))
        step = 4.0
        # Compare against direct np.gradient with the tolerances specified below.
        gy_u, gx_u = np.gradient(u.astype(np.float32), step)
        gy_v, gx_v = np.gradient(v.astype(np.float32), step)
        exx, eyy, exy = strain_fields_from_displacement(u, v, step,
                                                        displacement_smoothing_sigma=0.0,
                                                        strain_window=1)
        np.testing.assert_allclose(exx, gx_u, rtol=1e-6)
        np.testing.assert_allclose(eyy, gy_v, rtol=1e-6)
        np.testing.assert_allclose(exy, 0.5 * (gy_u + gx_v), rtol=1e-6)

    def test_window5_affine_strain_within_tolerance(self):
        step = 5.0
        u = _affine_field(bx=0.10, by=0.04)   # exx=0.10/5, du/dy=0.04/5
        v = _affine_field(bx=-0.02, by=0.06)  # eyy=0.06/5
        exx, eyy, exy = strain_fields_from_displacement(u, v, step, strain_window=5)
        np.testing.assert_allclose(exx, 0.10 / step, atol=1e-6)
        np.testing.assert_allclose(eyy, 0.06 / step, atol=1e-6)
        np.testing.assert_allclose(exy, 0.5 * (0.04 - 0.02) / step, atol=1e-6)


class TestDICParametersStrainWindow:
    def test_default_window_is_one(self):
        assert DICParameters().strain_window == 1

    def test_even_value_normalized_to_odd(self):
        assert DICParameters(strain_window=4).strain_window == 5

    def test_negative_value_normalized_to_one(self):
        assert DICParameters(strain_window=-3).strain_window == 1


class TestEnginePipeline:
    def _synthetic_pair(self, size=160):
        rng = np.random.default_rng(42)
        ref = (rng.random((size, size)) * 255).astype(np.uint8)
        import cv2
        M = np.float32([[1, 0, 3], [0, 1, 2]])
        cur = cv2.warpAffine(ref, M, (size, size))
        return ref, cur

    def test_process_frame_with_strain_window(self):
        ref, cur = self._synthetic_pair()
        engine = DICEngine(DICParameters(subset_size=21, step_size=10,
                                         search_range=10, strain_window=5))
        engine.set_reference_image(ref)
        result = engine.process_frame(cur)
        # Check finite interior exx and the maximum absolute exx for this translation pair.
        inner = (slice(1, -1), slice(1, -1))
        assert np.all(np.isfinite(result.exx[inner]))
        assert np.nanmax(np.abs(result.exx)) < 0.05

    def test_correction_path_accepts_strain_window(self):
        from src.core.correction import CorrectionParameters, apply_correction_to_result
        rows, cols, step = 12, 14, 5.0
        x = np.broadcast_to(np.arange(cols), (rows, cols))
        u = 0.001 * x ** 3
        v = _affine_field(rows, cols, bx=0.0, by=0.05)
        gx, gy = np.meshgrid(np.arange(cols) * step + 50,
                             np.arange(rows) * step + 50)
        res = DICResult(
            displacements=np.stack([u, v], axis=-1).astype(np.float32),
            correlation=np.ones((rows, cols), dtype=np.float32),
            exx=np.zeros((rows, cols)), eyy=np.zeros((rows, cols)),
            exy=np.zeros((rows, cols)),
            grid_x=gy, grid_y=gx,
        )
        cp = CorrectionParameters(enabled=True)
        out = apply_correction_to_result(res, cp, int(step), 0.0, strain_window=5)
        expected = 0.001 * (3 * x ** 2 + 3.4) / step
        np.testing.assert_allclose(out.exx[2:-2, 2:-2], expected[2:-2, 2:-2], atol=1e-6)
        assert not np.allclose(out.exx[2:-2, 2:-2], np.gradient(u, step, axis=1)[2:-2, 2:-2])
        np.testing.assert_allclose(out.eyy, 0.05 / step, atol=1e-6)
