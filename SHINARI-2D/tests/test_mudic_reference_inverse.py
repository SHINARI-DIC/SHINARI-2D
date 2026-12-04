"""Image-space verification of the moving B-spline reference inverse."""
import importlib
import importlib.util

import numpy as np
import pytest

from src.core.mudic_reference import (
    _boundary_polygon, _certainly_outside, _invert_points, _map,
    find_covered_pixel_blocks, moving_reference_generator,
)

# muDIC is optional. Without it every test here is collected and skipped, so
# a fresh installation does not report a file without tests as a failure.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("muDIC") is None,
    reason="muDIC (optional, requirements-mudic.txt) is not installed")


def _mesh():
    md = importlib.import_module("muDIC")
    images = md.image_stack_from_list([np.zeros((180, 220))] * 2)
    return md.Mesher(deg_e=3, deg_n=3, type="spline").mesh(
        images, Xc1=60., Xc2=140., Yc1=50., Yc2=110.,
        n_elx=10, n_ely=10, GUI=False,
    )


@pytest.mark.parametrize("angle", [0., 35., 90., 150.])
def test_rotated_sheared_mesh_inverts_all_known_interior_pixels(angle):
    mesh = _mesh()
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    deformation = rotation @ np.array([[1.2, .3], [.05, .9]])
    center = np.array([100., 80.])
    nodes = (np.column_stack([mesh.xnodes, mesh.ynodes]) - center) @ deformation.T + center
    # Start with integer image coordinates that are analytically inside the
    # affine image of the original rectangle, avoiding boundary ambiguity.
    y, x = np.mgrid[25:140:4, 35:170:4]
    pixels = np.column_stack([x.ravel(), y.ravel()]).astype(float)
    original = (pixels - center) @ np.linalg.inv(deformation).T + center
    inside = ((original[:, 0] > 61.) & (original[:, 0] < 139.)
              & (original[:, 1] > 51.) & (original[:, 1] < 109.))
    pixels = pixels[inside]
    es, ns, xs, ys = find_covered_pixel_blocks(
        nodes[:, 0], nodes[:, 1], mesh.element_def,
        xs=pixels[:, 0], ys=pixels[:, 1], keep_all=True, block_size=71,
    )
    parameters = np.column_stack([np.concatenate(es), np.concatenate(ns)])
    returned = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
    np.testing.assert_array_equal(returned, pixels)
    np.testing.assert_allclose(_map(mesh.element_def, nodes, parameters), pixels, atol=1.e-6, rtol=0.)


def test_curved_mesh_inverse_updates_both_jacobian_columns():
    mesh = _mesh()
    nodes = np.column_stack([mesh.xnodes, mesh.ynodes])
    x, y = nodes[:, 0] - 100., nodes[:, 1] - 80.
    nodes[:, 0] += .004 * y ** 2 + .13 * y
    nodes[:, 1] += .003 * x ** 2 - .08 * x
    rng = np.random.default_rng(412)
    truth = rng.uniform(.01, .99, (800, 2))
    pixels = _map(mesh.element_def, nodes, truth)
    seeds = np.clip(truth + rng.normal(0., .04, truth.shape), 0., 1.)
    parameters, error, success, iterations = _invert_points(
        mesh.element_def, nodes, pixels, seeds, 200, 1.e-7,
    )
    assert success.all()
    assert iterations.max() < 15
    np.testing.assert_allclose(parameters, truth, atol=1.e-8, rtol=0.)
    assert error.max() <= 1.e-7


def test_native_rounded_candidates_exclude_real_outside_points_without_false_roots():
    mesh = _mesh()
    nodes = np.column_stack([mesh.xnodes, mesh.ynodes])
    nodes[:, 1] += .005 * (nodes[:, 0] - 100.) ** 2 + .33
    reference = importlib.import_module("muDIC.solver.reference")
    x, y, _, _ = reference.identify_pixels_within_frame(nodes[:, 0], nodes[:, 1], mesh.element_def)
    candidates = np.column_stack([x, y])
    polygon = _boundary_polygon(mesh.element_def, nodes, 1.e-5)
    outside = _certainly_outside(candidates, polygon, 1.e-5)
    assert outside.any()
    e, n, xx, yy = find_covered_pixel_blocks(nodes[:, 0], nodes[:, 1], mesh.element_def)
    parameters = np.column_stack([np.concatenate(e), np.concatenate(n)])
    pixels = np.column_stack([np.concatenate(xx), np.concatenate(yy)])
    assert len(pixels) < len(candidates)
    assert not _certainly_outside(pixels, polygon, 1.e-5).any()
    np.testing.assert_allclose(_map(mesh.element_def, nodes, parameters), pixels, atol=1.e-6, rtol=0.)


def test_unresolved_interior_pixel_is_an_error_not_silently_dropped(monkeypatch):
    mesh = _mesh()
    import src.core.mudic_reference as inverse
    import scipy.optimize as optimize

    def stalled(element, nodes, points, seeds, max_iter, tolerance):
        return np.zeros_like(seeds), np.ones(len(points)), np.zeros(len(points), bool), np.ones(len(points), int)

    class FailedFit:
        x = np.array([0., 0.])

    monkeypatch.setattr(inverse, "_invert_points", stalled)
    monkeypatch.setattr(optimize, "least_squares", lambda *args, **kwargs: FailedFit())
    with pytest.raises(RuntimeError, match="Unresolved image pixel"):
        find_covered_pixel_blocks(mesh.xnodes, mesh.ynodes, mesh.element_def,
                                  xs=np.array([100.]), ys=np.array([80.]))


def test_folded_mesh_is_rejected_before_reference_creation():
    mesh = _mesh()
    with pytest.raises(RuntimeError, match="folded or locally singular"):
        find_covered_pixel_blocks(mesh.xnodes, -mesh.ynodes, mesh.element_def)


def test_reference_generator_is_local_and_keeps_installed_module_unchanged():
    installed = importlib.import_module("muDIC.solver.reference")
    original = installed.find_covered_pixel_blocks
    local = moving_reference_generator()
    assert installed.find_covered_pixel_blocks is original
    assert installed.generate_reference.__globals__["find_covered_pixel_blocks"] is original
    assert local.__globals__["find_covered_pixel_blocks"] is find_covered_pixel_blocks
    assert local.__code__ is installed.generate_reference.__code__
    assert local.__globals__["__name__"] == "muDIC.solver.reference"
