"""Material-point tracking with the real optional muDIC solver."""
import importlib
import importlib.util

import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from src.core.dic_engine import DICParameters, muDICBackend

# muDIC is optional. Without it every test here is collected and skipped, so
# a fresh installation does not report a file without tests as a failure.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("muDIC") is None,
    reason="muDIC (optional, requirements-mudic.txt) is not installed")


def _texture():
    rng = np.random.default_rng(246)
    image = rng.uniform(0.0, 255.0, (180, 220)).astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 1.5)


def _backend(**overrides):
    values = dict(
        method="muDIC", update_reference=True,
        n_elements_x=6, n_elements_y=6, b_spline_order=2,
        mudic_seed=9, mudic_max_iter=500, mudic_tol=1.0e-5,
        extra={"strain_measure": "green_lagrange"},
    )
    values.update(overrides)
    return muDICBackend(DICParameters(**values))


def _warp(image, deformation, translation):
    # Avoid OpenCV warpAffine's 1/32-pixel interpolation-table quantization:
    # its image-generation error can dominate a strain accuracy assertion.
    y, x = np.indices(image.shape, dtype=np.float64)
    source = np.linalg.solve(
        deformation,
        np.stack([x.ravel(), y.ravel()]) - np.asarray(translation)[:, None],
    )
    return map_coordinates(
        image, [source[1], source[0]], order=3, mode="reflect",
    ).reshape(image.shape)


@pytest.mark.parametrize("postprocess", [False, True])
@pytest.mark.parametrize("controls,degree", [(6, 2), (10, 3)])
def test_sequential_translation_keeps_material_points_outside_initial_roi(
        postprocess, controls, degree):
    reference = _texture()
    roi = (60, 50, 90, 70)
    settings = ({"displacement_smoothing_sigma": 1.0,
                 "strain_window": 3, "disp_reg_lambda": 50.0}
                if postprocess else {})
    backend = _backend(
        n_elements_x=controls, n_elements_y=controls,
        b_spline_order=degree, **settings,
    )
    backend.set_reference(reference, roi)
    first_reference_x = first_reference_y = None
    for tx, ty in ((2.0, 1.0), (4.0, 2.0), (6.0, 3.0)):
        result = backend.process_frame(_warp(reference, np.eye(2), [tx, ty]))
        assert np.isfinite(result.displacements).all()
        np.testing.assert_allclose(result.u, tx, atol=0.035)
        np.testing.assert_allclose(result.v, ty, atol=0.035)
        np.testing.assert_allclose(result.exx, 0.0, atol=0.003)
        np.testing.assert_allclose(result.eyy, 0.0, atol=0.003)
        np.testing.assert_allclose(result.exy, 0.0, atol=0.003)
        if first_reference_x is None:
            first_reference_x, first_reference_y = result.ref_x.copy(), result.ref_y.copy()
        else:
            np.testing.assert_allclose(result.ref_x, first_reference_x, atol=1e-10)
            np.testing.assert_allclose(result.ref_y, first_reference_y, atol=1e-10)
    assert np.max(result.grid_x) > roi[0] + roi[2] - 1
    assert np.max(result.grid_y) > roi[1] + roi[3] - 1
    assert result.strain_from_affine is (not postprocess)


def test_sequential_deformation_uses_initial_material_coordinates_and_total_gradient():
    reference = _texture()
    backend = _backend()
    roi = (70, 55, 70, 60)
    center = np.array([105.0, 85.0])
    backend.set_reference(reference, roi)
    stretch = np.array([[1.05, 0.0], [0.0, 1.03]])
    shear = np.array([[1.0, 0.045], [0.0, 1.0]])
    angle = np.deg2rad(2.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    total = np.eye(2)
    for increment in (stretch, shear, rotation):
        total = increment @ total
        translation = center - total @ center
        result = backend.process_frame(_warp(reference, total, translation))
        original = np.stack([result.ref_x, result.ref_y], axis=-1)
        expected = np.einsum("ij,...j->...i", total, original) + translation - original
        assert np.isfinite(result.displacements).all()
        np.testing.assert_allclose(result.displacements, expected, atol=0.03)
        np.testing.assert_allclose(result.affine_dudx, total[0, 0] - 1.0, atol=0.004)
        np.testing.assert_allclose(result.affine_dudy, total[0, 1], atol=0.004)
        np.testing.assert_allclose(result.affine_dvdx, total[1, 0], atol=0.004)
        np.testing.assert_allclose(result.affine_dvdy, total[1, 1] - 1.0, atol=0.004)
        strain = 0.5 * (total.T @ total - np.eye(2))
        np.testing.assert_allclose(result.exx, strain[0, 0], atol=0.004)
        np.testing.assert_allclose(result.eyy, strain[1, 1], atol=0.004)
        np.testing.assert_allclose(result.exy, strain[0, 1], atol=0.004)


def test_moving_mesh_near_camera_edge_uses_real_image_without_negative_crop():
    reference = _texture()
    backend = _backend()
    backend.set_reference(reference, (2, 3, 60, 55))
    for shift in (1.0, 2.0):
        result = backend.process_frame(_warp(reference, np.eye(2), [shift, shift]))
        assert np.isfinite(result.displacements).all()
        np.testing.assert_allclose(result.u, shift, atol=0.04)
        np.testing.assert_allclose(result.v, shift, atol=0.04)


def test_outside_camera_mesh_stops_without_advancing_reference_or_nodes(monkeypatch):
    reference = _texture()
    backend = _backend()
    backend.set_reference(reference, (60, 50, 90, 70))
    backend.process_frame(_warp(reference, np.eye(2), [2.0, 1.0]))
    old_reference = backend._ref.copy()
    old_initial = backend._initial_node_positions.copy()
    old_current = backend._current_node_positions.copy()
    solver = importlib.import_module("muDIC.solver.correlate")

    def outside_increment(nodes, mesh, image, reference_data, settings):
        return np.full_like(nodes, 300.0), reference_data.I0_stack.copy(), True

    with monkeypatch.context() as patch:
        patch.setattr(solver, "correlate_frames", outside_increment)
        with pytest.raises(RuntimeError, match="制御点が画像範囲を外れました"):
            backend.process_frame(_warp(reference, np.eye(2), [4.0, 2.0]))
    np.testing.assert_array_equal(backend._ref, old_reference)
    np.testing.assert_array_equal(backend._initial_node_positions, old_initial)
    np.testing.assert_array_equal(backend._current_node_positions, old_current)
    result = backend.process_frame(_warp(reference, np.eye(2), [4.0, 2.0]))
    np.testing.assert_allclose(result.u, 4.0, atol=0.035)
    np.testing.assert_allclose(result.v, 2.0, atol=0.035)


def test_new_reference_resets_material_mesh():
    reference = _texture()
    backend = _backend()
    backend.set_reference(reference, (60, 50, 90, 70))
    moved = _warp(reference, np.eye(2), [2.0, 1.0])
    backend.process_frame(moved)
    backend.set_reference(moved, (75, 65, 80, 60))
    assert backend._initial_node_positions is None
    assert backend._current_node_positions is None
    result = backend.process_frame(moved.copy())
    np.testing.assert_allclose(result.displacements, 0.0, atol=1e-6)
    assert result.ref_x.min() == pytest.approx(75.0)
    assert result.ref_y.min() == pytest.approx(65.0)
