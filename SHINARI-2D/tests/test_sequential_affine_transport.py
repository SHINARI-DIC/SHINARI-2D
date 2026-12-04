"""Material coordinates follow affine deformation inside integer image crops."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


def _image_series(mode):
    rng = np.random.default_rng(260619)
    reference = gaussian_filter(rng.normal(size=(280, 360)), 1.5)
    reference = (
        (reference - reference.min()) / (reference.max() - reference.min()) * 3000 + 500
    ).astype(np.float32)
    yy, xx = np.indices(reference.shape, dtype=np.float64)
    coordinates = np.stack([xx.ravel(), yy.ravel()])
    center = np.array([180, 140])
    images = [reference]
    mappings = []
    for frame_index in range(1, 11):
        translation = np.array([0.27 * frame_index, -0.19 * frame_index])
        if mode == "stretch":
            matrix = np.diag([1 + 0.02 * frame_index, 1 - 0.01 * frame_index])
        elif mode == "rotation":
            angle = np.deg2rad(0.8 * frame_index)
            matrix = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ])
        else:
            raise ValueError(f"Unknown synthetic deformation: {mode}")
        offset = translation - (matrix - np.eye(2)) @ center
        original_coordinates = np.linalg.inv(matrix) @ (coordinates - offset[:, None])
        image = map_coordinates(
            reference, [original_coordinates[1], original_coordinates[0]],
            order=5, mode="mirror",
        ).reshape(reference.shape).astype(np.float32)
        images.append(image)
        mappings.append((matrix, offset))
    return images, mappings


def _image_pair(matrix, offset):
    reference = gaussian_filter(
        np.random.default_rng(260619).normal(size=(200, 220)), 1.5
    ).astype(np.float32)
    yy, xx = np.indices(reference.shape, dtype=np.float64)
    original_coordinates = np.linalg.inv(matrix) @ (
        np.stack([xx.ravel(), yy.ravel()]) - offset[:, None]
    )
    current = map_coordinates(
        reference, [original_coordinates[1], original_coordinates[0]],
        order=5, mode="mirror",
    ).reshape(reference.shape).astype(np.float32)
    return reference, current


@pytest.mark.parametrize("point", [(100.35, 98.6), (100.0, 99.0), (99.65, 99.4)])
def test_fractional_material_point_follows_the_refined_affine_map(point):
    """The tracked coordinate follows stretch/shear as well as translation."""
    matrix = np.array([[1.10, 0.04], [-0.03, 0.94]])
    offset = np.array([8.0, 5.0]) - (matrix - np.eye(2)) @ np.array([110.0, 100.0])
    reference, current = _image_pair(matrix, offset)
    coefficients = OpenCVBackend._icgn_prepare_frame(current, "bspline5")
    result = OpenCVBackend._tplmatch_one(
        0, *point, *point, reference, current, 15, 31, 25, *reference.shape,
        "icgn", coefficients, (50, 1e-4, 0.5, "bspline5", "nan"),
    )
    assert result is not None and result[-1] > 0.999
    expected = matrix @ np.asarray(point) + offset
    np.testing.assert_allclose(result[3:5], expected, atol=0.003, rtol=0)


@pytest.mark.parametrize("mode", ["stretch", "rotation"])
def test_sequential_affine_truth_over_ten_updates(mode):
    """Compare cumulative displacement with each image's known affine mapping."""
    images, mappings = _image_series(mode)
    parameters = DICParameters(
        subset_size=25, step_size=15, search_range=35, update_reference=True,
        subpixel_method="icgn", icgn_interp="bspline5", n_workers=1,
        extra={"intensity_mode": "native"}, strain_window=3,
    )
    engine = DICEngine(parameters)
    try:
        engine.set_reference_image(images[0], roi=(80, 70, 180, 135))
        points = engine._backend._poi0.copy()
        for image, (matrix, offset) in zip(images[1:], mappings):
            result = engine.process_frame(image)
            truth = points @ matrix.T + offset - points
            error = np.linalg.norm(result.displacements.reshape(-1, 2) - truth, axis=1)
            assert np.isfinite(error).all()
            assert float(error.max()) < 0.015
            np.testing.assert_allclose(
                result.grid_x - result.u, points[:, 0].reshape(result.u.shape), atol=2e-5,
            )
            np.testing.assert_allclose(
                result.grid_y - result.v, points[:, 1].reshape(result.v.shape), atol=2e-5,
            )
    finally:
        engine.close()
