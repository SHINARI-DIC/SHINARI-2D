"""Known-image-coordinate checks for GMC combined with reference updates.

The renderer samples a continuous texture; it never warps a product-generated
raster. Expected positions are computed from the prescribed affine mapping.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters


class ContinuousTexture:
    def __init__(self, shape=(220, 280), seed=202610211):
        rng = np.random.default_rng(seed)
        angle = rng.uniform(0, 2 * np.pi, 40)
        radius = rng.uniform(.025, .13, 40)
        self.f = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        self.phase = rng.uniform(0, 2 * np.pi, 40)
        self.amplitude = rng.uniform(.4, 1., 40)
        yy, xx = np.indices(shape, dtype=np.float64)
        self.xy = np.stack((xx, yy), axis=-1)

    def image(self, matrix=None, offset=None):
        matrix = np.eye(2) if matrix is None else np.asarray(matrix)
        offset = np.zeros(2) if offset is None else np.asarray(offset)
        material = (self.xy - offset) @ np.linalg.inv(matrix).T
        value = np.full(self.xy.shape[:2], 120.)
        for frequency, phase, amplitude in zip(self.f, self.phase, self.amplitude):
            value += 5 * amplitude * np.cos(
                2 * np.pi * (material @ frequency) + phase)
        return value.astype(np.float32)


def make_engine(reference, mode, method, search=5, global_motion=True):
    engine = DICEngine(DICParameters(
        subset_size=31, step_size=22, search_range=search,
        update_reference=mode == "sequential",
        adaptive_reference=mode == "adaptive", global_motion_comp=global_motion,
        subpixel_method=method, icgn_interp="bspline5", icgn_fallback="nan",
        n_workers=1, extra={"intensity_mode": "native"},
    ))
    engine.set_reference_image(reference, roi=(65, 65, 75, 75))
    return engine


@pytest.mark.parametrize("mode,method", [
    ("sequential", "icgn"),
    ("adaptive", "parabola"), ("adaptive", "gaussian"), ("adaptive", "icgn"),
])
def test_image_only_gmc_tracks_large_subpixel_steps_with_reference_updates(mode, method):
    texture = ContinuousTexture()
    engine = make_engine(texture.image(), mode, method)
    control = make_engine(texture.image(), mode, method, search=50, global_motion=False)
    try:
        assert engine.params.global_motion_comp
        assert (engine.params.update_reference if mode == "sequential"
                else engine.params.adaptive_reference)
        for shift in ((0., 0.), (12.25, -2.5), (28.5, 1.25), (37.75, 3.5), (37.75, 3.5)):
            result = engine.process_frame(texture.image(offset=shift))
            ordinary = control.process_frame(texture.image(offset=shift))
            assert np.isfinite(result.displacements).all()
            expected = np.broadcast_to(shift, result.displacements.shape)
            # GMC changes where the search happens, not the chosen method's
            # subpixel estimator. Adaptive three-point fits retain their
            # established bias (up to 0.331 px here, also present in 834700d).
            np.testing.assert_allclose(result.displacements, ordinary.displacements,
                                       atol=1e-5, rtol=0)
            np.testing.assert_allclose(result.correlation, ordinary.correlation,
                                       atol=1e-6, rtol=0)
            if mode == "sequential" or method == "icgn":
                np.testing.assert_allclose(result.displacements, expected, atol=.15, rtol=0)
        # The full 37.75 px belongs in the result exactly once. GMC is only
        # a search prediction, not an increment added to an already measured sum.
        if mode == "sequential" or method == "icgn":
            assert abs(float(np.median(result.u)) - 37.75) < .15
    finally:
        engine.close()
        control.close()


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_prepared_gmc_preserves_local_affine_motion_and_fractional_anchor(mode):
    texture = ContinuousTexture(seed=202610212)
    engine = make_engine(texture.image(), mode, "icgn", search=6)
    points = engine._backend._poi0.astype(np.float64).copy()
    try:
        for fraction in (.2, .4, .6, .8, 1., 1.):
            angle = .035 * fraction
            similarity = (1 + .03 * fraction) * np.array([
                [np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            local = np.array([[1 + .04 * fraction, .025 * fraction],
                              [0., 1 - .02 * fraction]])
            matrix = similarity @ local
            center = np.array([110., 105.])
            shift = fraction * np.array([42.25, -9.5])
            offset = center + shift - matrix @ center
            gmc_offset = center + shift - similarity @ center
            supplied = np.column_stack((similarity, gmc_offset))
            result = engine.process_frame(texture.image(matrix, offset),
                                          global_motion_transform=supplied)
            truth = points @ matrix.T + offset - points
            np.testing.assert_allclose(result.displacements.reshape(-1, 2),
                                       truth, atol=.025, rtol=0)
            assert np.isfinite(result.correlation).all()
    finally:
        engine.close()


def test_adaptive_gmc_retains_material_anchor_after_one_blank_frame():
    texture = ContinuousTexture(seed=202610213)
    reference = texture.image()
    engine = make_engine(reference, "adaptive", "icgn")
    try:
        first = engine.process_frame(texture.image(offset=(12.25, -2.5)))
        np.testing.assert_allclose(first.u, 12.25, atol=.02)
        templates = [value.copy() for value in engine._backend._a_tmpl]
        blank = engine.process_frame(np.zeros_like(reference))
        assert np.isnan(blank.displacements).all()
        for original, retained in zip(templates, engine._backend._a_tmpl):
            np.testing.assert_array_equal(original, retained)
        result = engine.process_frame(texture.image(offset=(26.5, 3.75)))
        expected = np.broadcast_to((26.5, 3.75), result.displacements.shape)
        np.testing.assert_allclose(result.displacements, expected, atol=.025, rtol=0)
        assert not engine._backend._a_lost.any()
    finally:
        engine.close()


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_local_measurements_during_held_gmc_do_not_double_count_on_recovery(mode):
    from src.core.global_motion import GlobalMotionEstimate

    texture = ContinuousTexture(seed=202610217)
    engine = make_engine(texture.image(), mode, "icgn")
    try:
        # GMC remains at 12.25 while two valid local DIC measurements advance
        # by 3 px each. Its recovery map must not add those 6 px a second time.
        for measured_x, predicted_x, accepted in (
            (12.25, 12.25, True), (15.25, 12.25, False),
            (18.25, 12.25, False), (40.5, 40.5, True),
        ):
            estimate = GlobalMotionEstimate(
                np.array([[1., 0., predicted_x], [0., 1., 0.]]), accepted)
            result = engine.process_frame(texture.image(offset=(measured_x, 0.)),
                                          global_motion_transform=estimate)
            expected = np.broadcast_to((measured_x, 0.), result.displacements.shape)
            np.testing.assert_allclose(result.displacements, expected, atol=.025, rtol=0)
    finally:
        engine.close()
