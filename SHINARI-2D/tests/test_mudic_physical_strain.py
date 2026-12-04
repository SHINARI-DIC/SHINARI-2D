"""Physical-coordinate strain reconstruction on nonuniform muDIC grids."""
import copy

import numpy as np
import pytest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import (
    DICResult, _displacement_gradients, _physical_displacement_gradients,
    recompute_result_strain_measure,
    strain_fields_and_jacobian_from_displacement, strain_tensor_from_gradients,
)
from src.core.temporal_filter import TemporalFilterParameters, apply_temporal_filter


USER_SETTINGS = dict(displacement_smoothing_sigma=1., strain_window=3, disp_reg_lambda=50.)


def _affine_result(deformation, offset=0., backend="muDIC/Global"):
    parameter = np.linspace(-1., 1., 21)
    x, y = np.meshgrid(100. + 70. * (parameter + .4 * parameter ** 3) + offset,
                       120. + 45. * (parameter + .3 * parameter ** 3) - 2. * offset)
    centered = np.stack([x - x.mean(), y - y.mean()], axis=-1)
    uv = np.einsum("ij,...j->...i", deformation - np.eye(2), centered) + [20., 8.]
    strain = .5 * (deformation.T @ deformation - np.eye(2))
    return DICResult(
        displacements=uv, correlation=np.ones(x.shape),
        exx=np.full(x.shape, strain[0, 0]), eyy=np.full(x.shape, strain[1, 1]),
        exy=np.full(x.shape, strain[0, 1]), grid_x=x + uv[..., 0], grid_y=y + uv[..., 1],
        backend=backend,
    ), strain


def _recompute(result, **settings):
    return recompute_result_strain_measure(
        result, "green_lagrange", step=10., source_measure="green_lagrange",
        force_recompute=True, **settings,
    )


@pytest.mark.parametrize("offset", [0., 1.e8])
@pytest.mark.parametrize("settings", [
    {}, {"displacement_smoothing_sigma": 1.}, {"strain_window": 3},
    {"disp_reg_lambda": 50.}, USER_SETTINGS,
])
@pytest.mark.parametrize("deformation", [
    np.array([[1.25, .08], [-.03, 1.20]]),
    np.array([[np.cos(.6), -np.sin(.6)], [np.sin(.6), np.cos(.6)]]),
])
def test_nonuniform_physical_affine_strain_is_preserved_at_edges(
        deformation, settings, offset):
    source, truth = _affine_result(deformation, offset)
    result = _recompute(source, **settings)
    for field, expected in ((result.exx, truth[0, 0]), (result.eyy, truth[1, 1]),
                            (result.exy, truth[0, 1])):
        # Includes corners and boundary rows, not only an interior crop.
        np.testing.assert_allclose(field, expected, atol=3.e-8, rtol=0.)
    np.testing.assert_allclose(result.inplane_jacobian, np.linalg.det(deformation), atol=3.e-8)
    np.testing.assert_array_equal(result.displacements, source.displacements)
    np.testing.assert_array_equal(result.grid_x, source.grid_x)
    np.testing.assert_array_equal(result.grid_y, source.grid_y)


def test_physical_affine_strain_survives_missing_neighbours_without_filling_uv():
    source, truth = _affine_result(np.array([[1.25, .08], [-.03, 1.20]]))
    source.displacements[0, 0] = np.nan
    source.displacements[8:10, 9:11] = np.nan
    result = _recompute(source, **USER_SETTINGS)
    assert np.array_equal(np.isnan(result.displacements), np.isnan(source.displacements))
    # Local windows have enough noncollinear neighbours even at these holes.
    assert np.isfinite(result.exx).all()
    np.testing.assert_allclose(result.exx, truth[0, 0], atol=1.e-12)
    np.testing.assert_allclose(result.eyy, truth[1, 1], atol=1.e-12)
    np.testing.assert_allclose(result.exy, truth[0, 1], atol=1.e-12)


def test_collinear_support_does_not_invent_unobservable_strain():
    source, _ = _affine_result(np.diag([1.25, 1.2]))
    source.displacements[:10] = np.nan
    source.displacements[11:] = np.nan
    result = _recompute(source, **USER_SETTINGS)
    assert np.isnan(result.exx).all()
    assert np.isnan(result.inplane_jacobian).all()


def test_mudic_new_postprocess_settings_override_cached_analytical_source():
    source, truth = _affine_result(np.diag([1.25, 1.2]))
    # Deliberately distinguish stored analytical data from the displacement
    # path: new postprocessing must use u/v, rather than return this metadata.
    source.affine_dudx = np.full(source.u.shape, .8)
    source.affine_dudy = np.zeros(source.u.shape)
    source.affine_dvdx = np.zeros(source.u.shape)
    source.affine_dvdy = np.full(source.u.shape, .8)
    source.strain_from_affine = True
    post = _recompute(source, **USER_SETTINGS)
    assert post.strain_from_affine is False
    np.testing.assert_allclose(post.exx, truth[0, 0], atol=1.e-12)
    retained = _recompute(source)
    assert retained.strain_from_affine is True
    np.testing.assert_allclose(retained.exx, .5 * (1.8 ** 2 - 1.))


def test_other_backends_retain_the_existing_numeric_path():
    result, _ = _affine_result(np.diag([1.25, 1.2]), backend="OpenCV/ICGN")
    expected = strain_tensor_from_gradients(
        *_displacement_gradients(result.u, result.v, 10., **USER_SETTINGS),
        "green_lagrange",
    )
    actual = _recompute(result, **USER_SETTINGS)
    for observed, truth in zip((actual.exx, actual.eyy, actual.exy), expected):
        np.testing.assert_array_equal(observed, truth)


def test_temporal_reconstruction_uses_physical_coordinates_and_new_settings():
    source, truth = _affine_result(np.diag([1.25, 1.2]))
    source.affine_dudx = np.full(source.u.shape, .8)
    source.affine_dudy = np.zeros(source.u.shape)
    source.affine_dvdx = np.zeros(source.u.shape)
    source.affine_dvdy = np.full(source.u.shape, .8)
    source.strain_from_affine = True
    results = [copy.deepcopy(source) for _ in range(5)]
    filtered = apply_temporal_filter(
        results, TemporalFilterParameters(enabled=True, moving_avg_on=True, moving_avg_window=3),
        fps=20., recompute_strain_from_displacement=True, step_size=10.,
        measure="green_lagrange", **USER_SETTINGS,
    )
    assert filtered[2].strain_from_affine is False
    np.testing.assert_allclose(filtered[2].exx, truth[0, 0], atol=1.e-12)
    np.testing.assert_allclose(filtered[2].eyy, truth[1, 1], atol=1.e-12)


@pytest.mark.parametrize("mode", ["all_points", "outliers_only"])
def test_correction_reconstruction_passes_recovered_physical_coordinates(monkeypatch, mode):
    source, truth = _affine_result(np.diag([1.25, 1.2]))
    source.affine_dudx = np.full(source.u.shape, .8)
    source.affine_dudy = np.zeros(source.u.shape)
    source.affine_dvdx = np.zeros(source.u.shape)
    source.affine_dvdy = np.full(source.u.shape, .8)
    source.strain_from_affine = True
    # Force the correction path while keeping its displacement estimate exact;
    # index-space outlier fitting is separate from this strain regression.
    import src.core.correction as correction
    monkeypatch.setattr(correction, "fit_local_polynomial",
                        lambda field, *args, **kwargs: (field.copy(), np.ones(field.shape, bool))
                        if kwargs.get("return_success") else field.copy())
    corrected = apply_correction_to_result(
        source, CorrectionParameters(enabled=True, mode=mode, outlier_threshold=100.),
        step_size=10., measure="green_lagrange", **USER_SETTINGS,
    )
    assert corrected is not source
    assert corrected.strain_from_affine is False
    np.testing.assert_allclose(corrected.exx, truth[0, 0], atol=1.e-12)
    np.testing.assert_allclose(corrected.eyy, truth[1, 1], atol=1.e-12)


def test_smoothing_still_attenuates_nonaffine_displacement_noise():
    source, truth = _affine_result(np.diag([1.25, 1.2]))
    # Keep the actual reference geometry fixed while adding a measured ripple.
    reference_x, reference_y = source.ref_x.copy(), source.ref_y.copy()
    indices = np.indices(source.u.shape)
    source.displacements[..., 0] += .08 * np.sin(2.3 * indices[1]) * np.cos(1.8 * indices[0])
    source.grid_x = reference_x + source.u
    source.grid_y = reference_y + source.v
    raw, filtered = _recompute(source), _recompute(source, **USER_SETTINGS)
    raw_error = np.sqrt(np.mean((raw.exx - truth[0, 0]) ** 2))
    filtered_error = np.sqrt(np.mean((filtered.exx - truth[0, 0]) ** 2))
    assert filtered_error < .2 * raw_error


def test_window_off_uses_nonuniform_difference_weights_for_quadratic_field():
    x, y = np.meshgrid([0., 1., 2., 4., 8., 15., 25.], np.linspace(0., 12., 7))
    u = .001 * x ** 2
    dudx, dudy, dvdx, dvdy = _physical_displacement_gradients(
        u, np.zeros_like(u), x, y, 0., 1, 0.,
    )
    # Interior nonuniform three-point differences are exact for a quadratic.
    np.testing.assert_allclose(dudx[:, 1:-1], .002 * x[:, 1:-1], atol=2.e-9)
    np.testing.assert_allclose(dudy, 0., atol=2.e-9)
    np.testing.assert_allclose(dvdx, 0., atol=2.e-9)
    np.testing.assert_allclose(dvdy, 0., atol=2.e-9)
