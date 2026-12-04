"""Test normalized median outlier detection and local polynomial correction."""

import numpy as np
import pytest

from src.core.correction import (
    CorrectionParameters,
    MODE_ALL_POINTS,
    MODE_OUTLIERS_ONLY,
    apply_correction,
    detect_outliers_nmt,
    fit_local_polynomial,
)


# ----------------------------------------------------------
# CorrectionParameters validation
# ----------------------------------------------------------

class TestCorrectionParameters:
    def test_default_values(self):
        p = CorrectionParameters()
        assert p.enabled is False
        assert p.outlier_threshold == 2.0
        assert p.polyfit_degree == 2
        assert p.polyfit_window == 2
        assert p.mode == MODE_OUTLIERS_ONLY

    def test_invalid_degree_raises(self):
        with pytest.raises(ValueError, match="polyfit_degree"):
            CorrectionParameters(polyfit_degree=4)
        with pytest.raises(ValueError, match="polyfit_degree"):
            CorrectionParameters(polyfit_degree=-1)

    def test_invalid_window_raises(self):
        with pytest.raises(ValueError, match="polyfit_window"):
            CorrectionParameters(polyfit_window=0)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="mode"):
            CorrectionParameters(mode="bogus")


# ----------------------------------------------------------
# Neighborhood-median residual check (variant of the normalized median test)
# ----------------------------------------------------------

class TestUMT:
    def test_smooth_field_has_no_outliers(self):
        # Linear-gradient field (translation + linear deformation) -- expect zero outliers
        rows, cols = 10, 10
        y, x = np.mgrid[:rows, :cols]
        u = (0.5 * x + 0.2 * y).astype(np.float32)
        v = (0.1 * x - 0.3 * y).astype(np.float32)
        mask = detect_outliers_nmt(u, v, threshold=2.0)
        assert mask.sum() == 0

    def test_isolated_outlier_detected(self):
        u = np.zeros((7, 7), dtype=np.float32)
        u[3, 3] = 50.0   # zero all around, huge value only at the center
        v = np.zeros_like(u)
        mask = detect_outliers_nmt(u, v, threshold=2.0)
        assert mask[3, 3] == True

    def test_outlier_in_v_component_detected(self):
        u = np.zeros((7, 7), dtype=np.float32)
        v = np.zeros_like(u)
        v[3, 3] = -25.0
        mask = detect_outliers_nmt(u, v, threshold=2.0)
        assert mask[3, 3] == True

    def test_nan_marked_as_outlier(self):
        u = np.zeros((5, 5), dtype=np.float32)
        u[2, 2] = np.nan
        v = np.zeros_like(u)
        mask = detect_outliers_nmt(u, v)
        assert mask[2, 2] == True

    def test_higher_threshold_is_more_permissive(self):
        u = np.zeros((9, 9), dtype=np.float32)
        u[4, 4] = 0.5  # Normalized residual 5 lies between thresholds 1.5 and 10.
        v = np.zeros_like(u)
        m_strict = detect_outliers_nmt(u, v, threshold=1.5)
        m_loose = detect_outliers_nmt(u, v, threshold=10.0)
        assert m_strict.sum() > m_loose.sum()

    @pytest.mark.parametrize("flip", [False, True])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_run_of_bad_points_along_a_grid_edge_is_detected(self, flip, transpose):
        # Three adjacent top-row points about 400 px from the row beneath. The mirrored
        # window flags only the outer two (the middle one scores 0.99); the edge line catches it.
        u = np.full((8, 12), -15.7, dtype=np.float64)
        u[1:] += 0.02 * np.arange(1, 8)[:, None]
        u[0, 5:8] = (-416.162, -402.808, -385.638)
        v = np.zeros_like(u)
        if transpose:
            u, v = u.T, v.T
        if flip:
            u, v = u[::-1], v[::-1]
        mask = detect_outliers_nmt(u, v)
        if flip:
            mask = mask[::-1]
        if transpose:
            mask = mask.T
        expected = np.zeros((8, 12), dtype=bool)
        expected[0, 5:8] = True
        np.testing.assert_array_equal(mask, expected)

    def test_grid_corner_run_is_detected(self):
        u = np.zeros((6, 6))
        u[0, 0:2] = 300.0
        v = np.zeros_like(u)
        assert detect_outliers_nmt(u, v)[0, 0:2].all()

    @pytest.mark.parametrize("field", [
        pytest.param(lambda y, x: 3.0 * y - 2.0 * x, id="steep-uniform-gradient"),
        pytest.param(lambda y, x: 0.4 * y ** 2, id="quadratic-across-the-edge"),
        pytest.param(lambda y, x: 0.05 * y ** 3 + 0.1 * x, id="cubic-across-the-edge"),
        pytest.param(lambda y, x: 2.0 * np.sin(2 * np.pi * x / 6), id="short-wave-along-the-rows"),
        pytest.param(lambda y, x: 2.0 * np.cos(2 * np.pi * y / 6), id="short-wave-across-the-edge"),
    ])
    def test_smooth_field_leaves_the_edge_alone(self, field):
        y, x = np.mgrid[:9, :12].astype(np.float64)
        # Scale zero is the strictest case: only the gradient term can absorb curvature.
        from src.core.correction import _edge_departures
        values = field(y, x)
        assert not _edge_departures(values, np.zeros_like(x), 2.0, 0.1).any()

    def test_lone_edge_point_is_left_to_the_window(self):
        from src.core.correction import _edge_departures
        field = np.zeros((6, 9))
        field[0, 4] = 40.0
        assert not _edge_departures(field, np.zeros_like(field), 2.0, 0.1).any()
        assert detect_outliers_nmt(field, np.zeros_like(field))[0, 4]

    def test_two_adjacent_edge_points_are_detected(self):
        field = np.zeros((6, 9))
        field[0, 4:6] = 40.0
        expected = np.zeros(field.shape, dtype=bool)
        expected[0, 4:6] = True
        np.testing.assert_array_equal(
            detect_outliers_nmt(field, np.zeros_like(field)), expected)

    def test_good_point_between_two_bad_edge_points_stays_normal(self):
        from src.core.correction import _edge_departures
        field = np.zeros((6, 9))
        field[0, [3, 5]] = 40.0
        assert not _edge_departures(field, np.zeros_like(field), 2.0, 0.1)[0, 4]

    def test_three_rows_are_enough_for_the_line(self):
        from src.core.correction import _edge_departures
        field = np.zeros((3, 8))
        field[0, 3:6] = 40.0
        flags = _edge_departures(field, np.zeros_like(field), 2.0, 0.1)
        assert flags[0, 3:6].all()

    def test_grid_too_narrow_for_a_line_keeps_the_mirrored_result(self):
        from src.core.correction import _edge_departures
        field = np.zeros((2, 8))
        field[0, 3] = 500.0
        assert not _edge_departures(field, np.zeros_like(field), 2.0, 0.1).any()

    def test_interior_flags_are_those_of_the_median_rule(self):
        from src.core.correction import _median_3x3
        rng = np.random.default_rng(4)
        u, v = rng.normal(0, 0.4, (2, 14, 18))
        u[6:8, 9:12] += 30.0

        def rule(a):
            residual = np.abs(a - _median_3x3(a))
            return residual / (_median_3x3(residual) + 0.1) > 2.0

        mask = detect_outliers_nmt(u, v)
        np.testing.assert_array_equal(mask[1:-1, 1:-1], (rule(u) | rule(v))[1:-1, 1:-1])

    def test_nan_near_the_edge_is_not_reported_as_a_departure(self):
        from src.core.correction import _edge_departures
        field = np.zeros((6, 6))
        field[1, 2] = np.nan
        flags = _edge_departures(field, np.zeros_like(field), 2.0, 0.1)
        assert not flags.any()

    def test_median_3x3_fast_path_matches_nanmedian(self):
        """Compare the NaN-free 3x3 median with a nanmedian reference to 1e-12."""
        from numpy.lib.stride_tricks import sliding_window_view
        from src.core.correction import _median_3x3
        rng = np.random.default_rng(0)
        a = rng.standard_normal((12, 15)).astype(np.float64)
        padded = np.pad(a, 1, mode="symmetric")
        ref = np.nanmedian(
            sliding_window_view(padded, (3, 3)).reshape(a.shape[0], a.shape[1], 9),
            axis=-1,
        )
        np.testing.assert_allclose(_median_3x3(a), ref, rtol=0, atol=1e-12)

    def test_median_3x3_nan_uses_fallback(self):
        """When NaN is present, the nanmedian path returns the median ignoring NaN."""
        from src.core.correction import _median_3x3
        a = np.zeros((5, 5), dtype=np.float64)
        a[2, 2] = np.nan
        out = _median_3x3(a)
        assert out[2, 2] == 0.0           # zero all around + NaN at center -> nanmedian=0
        assert np.isfinite(out).all()


# ----------------------------------------------------------
# Local polynomial fit
# ----------------------------------------------------------

class TestLocalPolyfit:
    def test_replaces_outlier_with_neighbor_average(self):
        # A degree-one fit replaces the flagged center using zero-valued neighbors.
        u = np.zeros((7, 7), dtype=np.float32)
        u[3, 3] = 100.0
        mask = np.zeros_like(u, dtype=bool)
        mask[3, 3] = True
        out = fit_local_polynomial(u, mask, window=2, degree=1)
        assert abs(out[3, 3]) < 1e-6
        # Check the two unflagged corners.
        assert out[0, 0] == 0.0
        assert out[6, 6] == 0.0

    def test_linear_field_recovered_by_degree1(self):
        # Check the repaired center against the known linear-field value.
        rows, cols = 9, 9
        y, x = np.mgrid[:rows, :cols].astype(np.float64)
        u = 2.0 + 0.5 * x + 0.3 * y
        u_perturbed = u.copy()
        u_perturbed[4, 4] = 99.0  # corrupt just one point

        mask = np.zeros_like(u, dtype=bool)
        mask[4, 4] = True

        out = fit_local_polynomial(u_perturbed, mask, window=2, degree=1)
        np.testing.assert_allclose(out[4, 4], u[4, 4], atol=1e-6)

    def test_quadratic_field_recovered_by_degree2(self):
        # Check the repaired center against the known quadratic-field value.
        rows, cols = 11, 11
        y, x = np.mgrid[:rows, :cols].astype(np.float64)
        u = 1.0 + 0.2 * x + 0.1 * y + 0.05 * x * x + 0.03 * x * y + 0.02 * y * y
        u_perturbed = u.copy()
        u_perturbed[5, 5] = -50.0

        mask = np.zeros_like(u, dtype=bool)
        mask[5, 5] = True

        out = fit_local_polynomial(u_perturbed, mask, window=3, degree=2)
        np.testing.assert_allclose(out[5, 5], u[5, 5], atol=1e-5)

    def test_single_row_support_repairs_flagged_center(self):
        # Check repair using a single row of zero-valued valid neighbors.
        u = np.array([[0.0, 0.0, 100.0, 0.0, 0.0]], dtype=np.float32)
        mask = np.zeros_like(u, dtype=bool)
        mask[0, 2] = True
        valid = ~mask & np.isfinite(u)
        out = fit_local_polynomial(u, mask, window=2, degree=2, valid_mask=valid)
        # The repaired center matches the constant value of the valid neighbors.
        assert out[0, 2] == 0.0

    def test_flagged_top_row_recovers_linear_field(self):
        """Check linear-field recovery when the top row is flagged.

        A window of radius two leaves only two distinct valid rows near the
        top edge, so quadratic support is rank deficient.
        """
        rows, cols = 6, 9
        y, x = np.mgrid[:rows, :cols].astype(np.float64)
        u = 30.0 - 0.5 * y + 0.1 * x      # smooth linear field (extrapolates cleanly even at the edge)
        mask = np.zeros_like(u, dtype=bool)
        mask[0, :] = True                  # flag the entire top row as outliers (a consecutive run)
        valid = ~mask & np.isfinite(u)
        out = fit_local_polynomial(u, mask, window=2, degree=2, valid_mask=valid)
        # Check the repaired top row against the known field within 1e-3.
        assert np.abs(out[0] - u[0]).max() < 1e-3

    def test_degenerate_flat_no_wild_result(self):
        """Check the repaired edge cell stays within 1.0 of the flat-field value."""
        rows, cols = 5, 7
        u = np.full((rows, cols), 10.0, dtype=np.float64)
        u += np.random.default_rng(1).standard_normal((rows, cols)) * 0.05
        mask = np.zeros_like(u, dtype=bool)
        mask[0, 3] = True
        valid = ~mask & np.isfinite(u)
        out = fit_local_polynomial(u, mask, window=2, degree=2, valid_mask=valid)
        assert abs(out[0, 3] - 10.0) < 1.0

    def test_collinear_support_is_translation_invariant(self):
        """Check constant-offset preservation with diagonal-only support.

        Four valid points lie on x = y + 1; the repaired point is the origin.
        Their constant values differ by 900 between the two inputs.
        """
        target = (0, 0)
        support = ((0, 1), (1, 2), (2, 3), (3, 4))
        mask = np.zeros((5, 5), dtype=bool)
        mask[target] = True
        valid = np.zeros_like(mask)
        for point in support:
            valid[point] = True

        low = np.full(mask.shape, np.nan, dtype=np.float64)
        high = np.full(mask.shape, np.nan, dtype=np.float64)
        low[valid] = 103.0
        high[valid] = 1003.0

        low_out = fit_local_polynomial(
            low, mask, window=4, degree=1, valid_mask=valid
        )
        high_out = fit_local_polynomial(
            high, mask, window=4, degree=1, valid_mask=valid
        )

        assert low_out[target] == pytest.approx(103.0)
        assert high_out[target] == pytest.approx(1003.0)
        assert high_out[target] - low_out[target] == pytest.approx(900.0)

    def test_valid_mask_marking_nonfinite_cells_does_not_poison_fit(self):
        """Check that non-finite cells marked valid by the caller are excluded."""
        rows, cols = 7, 7
        y, x = np.mgrid[:rows, :cols].astype(np.float64)
        u = 2.0 + 0.5 * x + 0.3 * y
        truth = u[3, 3]
        u[3, 3] = 99.0
        u[3, 4] = np.nan
        u[2, 2] = np.inf
        mask = np.zeros(u.shape, dtype=bool)
        mask[3, 3] = True
        valid = ~mask   # the NaN and inf cells are marked valid here

        out = fit_local_polynomial(u, mask, window=2, degree=1, valid_mask=valid)

        assert np.isfinite(out[3, 3])
        np.testing.assert_allclose(out[3, 3], truth, atol=1e-6)


# ----------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------

class TestApplyCorrection:
    def test_disabled_returns_inputs_unchanged(self):
        u = np.array([[1.0, 2.0], [3.0, 4.0]])
        v = np.array([[0.5, -0.5], [1.0, -1.0]])
        params = CorrectionParameters(enabled=False)
        u2, v2, mask = apply_correction(u, v, params)
        np.testing.assert_array_equal(u2, u)
        np.testing.assert_array_equal(v2, v)
        assert mask.sum() == 0

    def test_outliers_only_keeps_clean_points(self):
        # Linear field + a single outlier point
        y, x = np.mgrid[:9, :9].astype(np.float64)
        u = 0.5 * x + 0.3 * y
        u[4, 4] = 200.0
        v = np.zeros_like(u)

        params = CorrectionParameters(
            enabled=True, polyfit_degree=1, polyfit_window=2,
            mode=MODE_OUTLIERS_ONLY,
        )
        u2, v2, mask = apply_correction(u, v, params)

        # The injected center point is marked as an outlier.
        assert mask[4, 4] == True
        # All unselected cells retain their original values.
        np.testing.assert_array_equal(u2[~mask], u[~mask])
        np.testing.assert_array_equal(v2[~mask], v[~mask])
        np.testing.assert_allclose(u2[0, 0], u[0, 0], atol=1e-6)
        np.testing.assert_allclose(u2[8, 8], u[8, 8], atol=1e-6)
        # The outlier moves toward the linear-field value
        expected = 0.5 * 4 + 0.3 * 4   # 3.2
        np.testing.assert_allclose(u2[4, 4], expected, atol=1e-3)

    def test_all_points_reduces_central_linear_field_error(self):
        # Linear field + noise
        rng = np.random.default_rng(0)
        y, x = np.mgrid[:11, :11].astype(np.float64)
        u_clean = 0.5 * x + 0.3 * y
        u_noisy = u_clean + rng.standard_normal(u_clean.shape) * 0.1
        v = np.zeros_like(u_noisy)

        params = CorrectionParameters(
            enabled=True, polyfit_degree=1, polyfit_window=3,
            mode=MODE_ALL_POINTS,
        )
        u2, v2, _ = apply_correction(u_noisy, v, params)

        # The corrected field is closer to the original clean field (evaluated near the center)
        center = (slice(2, 9), slice(2, 9))
        err_before = float(np.mean(np.abs(u_noisy[center] - u_clean[center])))
        err_after = float(np.mean(np.abs(u2[center] - u_clean[center])))
        assert err_after < err_before

    def test_outlier_mask_returns_what_nmt_finds(self):
        u = np.zeros((7, 7), dtype=np.float32)
        u[3, 3] = 50.0
        v = np.zeros_like(u)
        params = CorrectionParameters(enabled=True)
        _, _, mask = apply_correction(u, v, params)
        assert mask[3, 3] == True
        # Everything else is zero
        assert mask.sum() == 1


# ----------------------------------------------------------
# Verify displacement smoothing when recomputing strain after correction
# ----------------------------------------------------------

class TestCorrectionSigmaConsistency:
    """Check strain recomputation against gradients of smoothed displacement.

    Sigma sets the displacement smoothing width before differentiation.
    """

    def _make_result(self, u, v):
        """Build a minimal DICResult for testing. The strain fields are
        initialized to zero (this test only verifies the correction-side
        strain recomputation)."""
        from src.core.dic_engine import DICResult
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        shape = u.shape
        return DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones(shape, dtype=np.float32),
            exx=np.zeros(shape, dtype=np.float32),
            eyy=np.zeros(shape, dtype=np.float32),
            exy=np.zeros(shape, dtype=np.float32),
            grid_x=np.tile(np.arange(shape[1]).astype(np.float32), (shape[0], 1)),
            grid_y=np.tile(np.arange(shape[0]).astype(np.float32).reshape(-1, 1),
                           (1, shape[1])),
            backend="test",
        )

    def test_outliers_only_uses_displacement_to_choose_gradient_replacements(self):
        from src.core.correction import apply_correction_to_result

        zero = np.zeros((9, 9), dtype=np.float32)
        result = self._make_result(zero, zero)
        result.strain_from_affine = True
        result.affine_dudx = zero.copy()
        result.affine_dudy = zero.copy()
        result.affine_dvdx = zero.copy()
        result.affine_dvdy = zero.copy()
        result.affine_dudx[4, 4] = result.exx[4, 4] = 0.3
        corrected = apply_correction_to_result(
            result, CorrectionParameters(enabled=True, mode=MODE_OUTLIERS_ONLY),
            step_size=1, displacement_smoothing_sigma=0.0)
        np.testing.assert_array_equal(corrected.displacements, result.displacements)
        assert corrected.exx[4, 4] == result.exx[4, 4]
        assert corrected.affine_dudx[4, 4] == result.affine_dudx[4, 4]

    def test_sigma_zero_uses_raw_gradient(self):
        from src.core.correction import apply_correction_to_result
        rng = np.random.default_rng(0)
        u = rng.standard_normal((20, 20)).astype(np.float32)
        v = rng.standard_normal((20, 20)).astype(np.float32)
        r = self._make_result(u, v)
        params = CorrectionParameters(
            enabled=True, outlier_threshold=999.0,
            polyfit_window=1, polyfit_degree=0,
            mode=MODE_OUTLIERS_ONLY,
        )  # raise the threshold to effectively disable correction

        out = apply_correction_to_result(r, params, step_size=1, displacement_smoothing_sigma=0.0)
        # Expected: u is unchanged -> the gradient also matches the raw gradient
        expected_du_dy, expected_du_dx = np.gradient(u, 1.0)
        np.testing.assert_allclose(out.exx, expected_du_dx, atol=1e-6)

    def test_sigma_positive_smooths_strain(self):
        from src.core.correction import apply_correction_to_result
        import cv2
        rng = np.random.default_rng(0)
        u = rng.standard_normal((20, 20)).astype(np.float32) * 5.0
        v = rng.standard_normal((20, 20)).astype(np.float32) * 5.0
        r = self._make_result(u, v)
        params = CorrectionParameters(
            enabled=True, outlier_threshold=999.0,
            polyfit_window=1, polyfit_degree=0,
            mode=MODE_OUTLIERS_ONLY,
        )

        sigma = 2.0
        out = apply_correction_to_result(
            r, params, step_size=1, displacement_smoothing_sigma=sigma,
        )

        # Expected: gradient after the edge-gradient-preserving sigma smoothing
        from src.core.dic_engine import smooth_field_preserve_gradient
        u_smoothed = smooth_field_preserve_gradient(u, sigma)
        expected_du_dy, expected_du_dx = np.gradient(u_smoothed, 1.0)
        np.testing.assert_allclose(out.exx, expected_du_dx, atol=1e-5)

    def test_corrected_strain_is_smoother_than_raw_with_sigma(self):
        """Compare exx standard deviations at sigma zero and two for this noise field."""
        from src.core.correction import apply_correction_to_result
        rng = np.random.default_rng(0)
        u = rng.standard_normal((30, 30)).astype(np.float32) * 5.0
        v = rng.standard_normal((30, 30)).astype(np.float32) * 5.0
        r = self._make_result(u, v)
        params = CorrectionParameters(
            enabled=True, outlier_threshold=999.0,
            polyfit_window=1, polyfit_degree=0,
            mode=MODE_OUTLIERS_ONLY,
        )

        out_no_sigma = apply_correction_to_result(r, params, step_size=1, displacement_smoothing_sigma=0.0)
        out_sigma2 = apply_correction_to_result(r, params, step_size=1, displacement_smoothing_sigma=2.0)

        # Sigma two gives a lower standard deviation for this input.
        assert float(out_sigma2.exx.std()) < float(out_no_sigma.exx.std())


class TestEdgeStrainPreservation:
    """Test smoothing and correction on linear displacement fields at grid edges.

    For v = slope * row, the expected vertical strain is slope / grid step.
    """

    def _linear_v(self, rows=20, cols=20, slope=0.9):
        return np.tile(
            np.arange(rows).reshape(-1, 1).astype(np.float32), (1, cols)
        ) * slope

    def test_smooth_preserves_linear_gradient_at_edges(self):
        from src.core.dic_engine import smooth_field_preserve_gradient
        slope = 0.9
        v = self._linear_v(slope=slope)
        for sigma in (1.0, 2.0, 3.0):
            sm = smooth_field_preserve_gradient(v, sigma)
            dv_dy = np.gradient(sm, 1.0)[0]
            # Both the edges and the center match the true slope (no edge collapse)
            np.testing.assert_allclose(dv_dy, slope, atol=1e-3)

    def test_reflection_reduces_edge_gradient_compared_with_gradient_preserving_smoothing(self):
        """Compare Gaussian BORDER_REFLECT_101 with gradient-preserving smoothing."""
        import cv2
        from src.core.dic_engine import smooth_field_preserve_gradient
        slope = 0.9
        v = self._linear_v(slope=slope)
        mid = v.shape[1] // 2
        reflected_gradient = np.gradient(cv2.GaussianBlur(v, (0, 0), 2.0), 1.0)[0]
        preserved_gradient = np.gradient(smooth_field_preserve_gradient(v, 2.0), 1.0)[0]
        assert reflected_gradient[0, mid] < 0.5 * slope          # reflected boundary: reduced edge gradient
        assert abs(preserved_gradient[0, mid] - slope) < 1e-3     # gradient-preserving smoothing: matches the slope

    def test_sigma_zero_and_tiny_passthrough(self):
        from src.core.dic_engine import smooth_field_preserve_gradient
        f = np.random.default_rng(0).standard_normal((10, 10)).astype(np.float32)
        np.testing.assert_array_equal(smooth_field_preserve_gradient(f, 0.0), f)
        tiny = np.ones((3, 3), np.float32)         # size<=9 passes through unchanged
        np.testing.assert_array_equal(smooth_field_preserve_gradient(tiny, 2.0), tiny)

    def test_apply_correction_preserves_edge_eyy(self):
        """The corrected path (apply_correction_to_result) also preserves the edge eps_y (end-to-end)."""
        from src.core.correction import apply_correction_to_result
        from src.core.dic_engine import DICResult
        rows = cols = 16
        slope = 0.8
        v = self._linear_v(rows, cols, slope)
        u = np.zeros((rows, cols), np.float32)
        r = DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=np.zeros((rows, cols), np.float32),
            eyy=np.zeros((rows, cols), np.float32),
            exy=np.zeros((rows, cols), np.float32),
            grid_x=np.tile(np.arange(cols).astype(np.float32), (rows, 1)),
            grid_y=np.tile(np.arange(rows).astype(np.float32).reshape(-1, 1), (1, cols)),
            backend="test",
        )
        params = CorrectionParameters(
            enabled=True, outlier_threshold=999.0,
            polyfit_window=1, polyfit_degree=0, mode=MODE_OUTLIERS_ONLY,
        )
        out = apply_correction_to_result(
            r, params, step_size=1, displacement_smoothing_sigma=2.0,
        )
        mid = cols // 2
        # Both the edge (top row) and the center match the true slope
        assert abs(float(out.eyy[0, mid]) - slope) < 5e-3
        assert abs(float(out.eyy[rows // 2, mid]) - slope) < 5e-3

    def test_icgn_nan_does_not_poison_corrected_grid(self):
        """Check finite corrected coordinates after repairing isolated NaN displacements.

        The input keeps finite grid coordinates at four missing-displacement
        points. Repaired coordinates must also support integer conversion.
        """
        from src.core.correction import apply_correction_to_result
        from src.core.dic_engine import DICResult
        rows = cols = 16
        # Scatter isolated NaNs into a smooth linear displacement field (easy for correction to fill in)
        u = np.tile(np.arange(cols, dtype=np.float32) * 0.1, (rows, 1))
        v = np.tile(np.arange(rows, dtype=np.float32).reshape(-1, 1) * 0.2, (1, cols))
        grid_x = np.tile(np.arange(cols, dtype=np.float32), (rows, 1)) + u
        grid_y = np.tile(np.arange(rows, dtype=np.float32).reshape(-1, 1), (1, cols)) + v
        for (rr, cc) in [(4, 5), (8, 9), (10, 2), (6, 12)]:
            u[rr, cc] = np.nan
            v[rr, cc] = np.nan
        r = DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=np.zeros((rows, cols), np.float32),
            eyy=np.zeros((rows, cols), np.float32),
            exy=np.zeros((rows, cols), np.float32),
            grid_x=grid_x, grid_y=grid_y, backend="test",
            progressive_diagnostics={"enabled": True},
            progressive_subset_size=np.full(
                (rows, cols), 17, dtype=np.uint32
            ),
        )
        params = CorrectionParameters(
            enabled=True, outlier_threshold=2.0,
            polyfit_window=2, polyfit_degree=2, mode=MODE_OUTLIERS_ONLY,
        )
        out = apply_correction_to_result(r, params, step_size=1,
                                         displacement_smoothing_sigma=0.0)
        # Check finite grid coordinates after repairing the isolated missing points.
        assert np.isfinite(out.grid_x).all(), "corrected grid_x must not be NaN-poisoned"
        assert np.isfinite(out.grid_y).all(), "corrected grid_y must not be NaN-poisoned"
        for rr, cc in [(4, 5), (8, 9), (10, 2), (6, 12)]:
            assert out.progressive_subset_size[rr, cc] == 0
        assert out.progressive_subset_size[0, 0] == 17
        assert r.progressive_subset_size[4, 5] == 17
        assert out.progressive_diagnostics == {"enabled": True}
        # Must not raise even when passed through int(round(...)) (a precondition for GUI drawing)
        int(round(float(out.grid_x[4, 5])))
        int(round(float(out.grid_y[4, 5])))

    @pytest.mark.parametrize(
        ("lost", "polyfit_degree"),
        [((4, 4), 1), ((0, 0), 0)],
        ids=("interior-linear", "edge-constant-displacement-fit"),
    )
    def test_sequential_missing_point_does_not_double_add_cumulative_motion(
        self, lost, polyfit_degree
    ):
        """A lost sequential-reference point keeps its last tracked coordinate.

        When the cumulative displacement is already +3 px, replacing the NaN
        displacement from its neighbours must leave the corrected current
        coordinate at reference+3.  Treating NaN as zero would incorrectly
        produce reference+6.
        """
        from src.core.correction import apply_correction_to_result
        from src.core.dic_engine import DICResult

        rows = cols = 9
        ref_x = np.tile(np.arange(cols, dtype=np.float32), (rows, 1))
        ref_y = np.tile(
            np.arange(rows, dtype=np.float32).reshape(-1, 1), (1, cols)
        )
        u = np.full((rows, cols), 3.0, dtype=np.float32)
        v = np.full((rows, cols), -2.0, dtype=np.float32)
        grid_x = ref_x + u
        grid_y = ref_y + v

        u[lost] = np.nan
        v[lost] = np.nan
        # Sequential tracking retains the previous absolute position at the
        # lost point; here it already contains the cumulative +3/-2 motion.
        grid_x[lost] = ref_x[lost] + 3.0
        grid_y[lost] = ref_y[lost] - 2.0

        result = DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), dtype=np.float32),
            exx=np.zeros((rows, cols), dtype=np.float32),
            eyy=np.zeros((rows, cols), dtype=np.float32),
            exy=np.zeros((rows, cols), dtype=np.float32),
            grid_x=grid_x,
            grid_y=grid_y,
            backend="test",
        )
        params = CorrectionParameters(
            enabled=True,
            outlier_threshold=2.0,
            polyfit_window=2,
            polyfit_degree=polyfit_degree,
            mode=MODE_OUTLIERS_ONLY,
        )

        corrected = apply_correction_to_result(
            result,
            params,
            step_size=1,
            displacement_smoothing_sigma=0.0,
        )

        np.testing.assert_allclose(corrected.u[lost], 3.0, atol=1e-6)
        np.testing.assert_allclose(corrected.v[lost], -2.0, atol=1e-6)
        np.testing.assert_allclose(
            corrected.grid_x[lost], ref_x[lost] + 3.0, atol=1e-6
        )
        np.testing.assert_allclose(
            corrected.grid_y[lost], ref_y[lost] - 2.0, atol=1e-6
        )
        assert corrected.grid_x[lost] != pytest.approx(ref_x[lost] + 6.0)

    def test_missing_edge_column_preserves_reference_grid_with_gradient(self):
        """Repaired coordinates remain reference plus repaired displacement.

        This covers a whole lost edge column under a smooth displacement
        gradient.  The lost grid coordinates deliberately retain a different
        previous position, as sequential tracking does after loss.
        """
        from src.core.correction import apply_correction_to_result
        from src.core.dic_engine import DICResult

        rows = cols = 7
        row, col = np.mgrid[:rows, :cols].astype(np.float64)
        ref_x = 100.0 + 6.0 * col
        ref_y = 200.0 + 6.0 * row
        u = 3.0 + 0.25 * col + 0.10 * row
        v = -2.0 + 0.15 * col - 0.20 * row
        grid_x = ref_x + u
        grid_y = ref_y + v

        u[:, 0] = np.nan
        v[:, 0] = np.nan
        grid_x[:, 0] = ref_x[:, 0] + 1.0
        grid_y[:, 0] = ref_y[:, 0] - 1.0

        result = DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), dtype=np.float64),
            exx=np.zeros((rows, cols), dtype=np.float64),
            eyy=np.zeros((rows, cols), dtype=np.float64),
            exy=np.zeros((rows, cols), dtype=np.float64),
            grid_x=grid_x,
            grid_y=grid_y,
            backend="test",
        )
        corrected = apply_correction_to_result(
            result,
            CorrectionParameters(
                enabled=True,
                outlier_threshold=2.0,
                polyfit_window=2,
                polyfit_degree=1,
                mode=MODE_OUTLIERS_ONLY,
            ),
            step_size=6,
            displacement_smoothing_sigma=0.0,
        )

        assert np.isfinite(corrected.u[:, 0]).all()
        assert np.isfinite(corrected.v[:, 0]).all()
        np.testing.assert_allclose(
            corrected.grid_x - corrected.u, ref_x, atol=1e-9
        )
        np.testing.assert_allclose(
            corrected.grid_y - corrected.v, ref_y, atol=1e-9
        )


class TestSinglePixelEdgeOutlierGradient:
    """Compare gradient-preserving smoothing with odd-reflection controls for edge outliers."""

    def _flat_with_outlier(self, loc, amp=1.0, rows=50, cols=36, true_eyy=0.02):
        v = (np.arange(rows).reshape(-1, 1).astype(np.float32) * true_eyy)
        v = np.tile(v, (1, cols)).astype(np.float32)
        v[loc] += amp                       # a single-point outlier (1px)
        return v

    def test_edge_outlier_not_amplified(self):
        """Check the gradient bound for a one-pixel outlier on the top edge."""
        import cv2
        from src.core.dic_engine import smooth_field_preserve_gradient
        cols = 36
        v = self._flat_with_outlier((0, cols // 2), amp=1.0)
        preserved_gradient = np.gradient(smooth_field_preserve_gradient(v, 2.0), 1.0)[0]
        eyy_odd = np.gradient(
            np.pad(v, ((9, 9), (9, 9)), mode="reflect", reflect_type="odd"), 1.0
        )[0]  # odd-reflection padding reference, without Gaussian smoothing
        # Check maximum absolute vertical strain below 0.03 for this input.
        assert float(np.abs(preserved_gradient).max()) < 0.03
        # Use Gaussian smoothing with odd-reflection padding as a control.
        f = v.astype(np.float32)
        padded_odd = np.pad(f, ((9, 9), (9, 9)), mode="reflect", reflect_type="odd")
        odd_smoothed = cv2.GaussianBlur(padded_odd, (0, 0), 2.0)[9:9 + f.shape[0], 9:9 + f.shape[1]]
        odd_max_gradient = float(np.abs(np.gradient(odd_smoothed, 1.0)[0]).max())
        assert float(np.abs(preserved_gradient).max()) < 0.6 * odd_max_gradient  # substantially reduced

    def test_corner_outlier_mitigated(self):
        """Compare the maximum gradient for a one-pixel corner outlier."""
        import cv2
        from src.core.dic_engine import smooth_field_preserve_gradient
        v = self._flat_with_outlier((0, 0), amp=1.0)
        preserved_max_gradient = float(np.abs(np.gradient(smooth_field_preserve_gradient(v, 2.0), 1.0)[0]).max())
        f = v.astype(np.float32)
        padded_odd = np.pad(f, ((9, 9), (9, 9)), mode="reflect", reflect_type="odd")
        odd_smoothed = cv2.GaussianBlur(padded_odd, (0, 0), 2.0)[9:9 + f.shape[0], 9:9 + f.shape[1]]
        odd_max_gradient = float(np.abs(np.gradient(odd_smoothed, 1.0)[0]).max())
        # Check the maximum gradient is less than half the odd-reflection control.
        assert preserved_max_gradient < 0.5 * odd_max_gradient
        # Check the control exceeds ten times the background strain of 0.02.
        assert odd_max_gradient > 0.2

    def test_gradient_preserving_smoothing_recovers_affine_gradients(self):
        """Check both affine-field gradient components to an absolute error of 1e-3."""
        from src.core.dic_engine import smooth_field_preserve_gradient
        yy, xx = np.mgrid[0:24, 0:28].astype(np.float32)
        v = 0.7 * yy - 0.4 * xx + 3.0
        g = np.gradient(smooth_field_preserve_gradient(v, 2.0), 1.0)
        assert float(np.abs(g[0] - 0.7).max()) < 1e-3   # dv/dy constant, including at the edges
        assert float(np.abs(g[1] + 0.4).max()) < 1e-3   # dv/dx constant, including at the edges
