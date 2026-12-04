"""Reference updates must not turn a stationary image into accumulating motion."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


def _texture():
    return cv2.GaussianBlur(
        np.random.default_rng(31).normal(120.0, 40.0, (96, 96)).astype(np.float32),
        (0, 0), 1.2,
    )


def _parameters(method, strategy, **kwargs):
    return DICParameters(
        subset_size=21, step_size=16, search_range=7, n_workers=1,
        subpixel_method=method, update_reference=strategy == "sequential",
        adaptive_reference=strategy == "adaptive",
        extra={"intensity_mode": "native"}, **kwargs,
    )


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("strategy,threshold", [
    ("adaptive", 0.7),
    pytest.param("adaptive", 1.0, id="adaptive-test-only-upper-threshold"),
])
def test_identical_images_do_not_accumulate_reference_update_motion(
    method, strategy, threshold,
):
    image = _texture()
    engine = DICEngine(_parameters(
        method, strategy, adaptive_update_threshold=threshold,
    ))
    try:
        engine.set_reference_image(image, (24, 24, 37, 37))
        original = engine._backend._poi0.copy()
        for _ in range(80):
            result = engine.process_frame(image)
            np.testing.assert_array_equal(result.displacements, 0.0)
            np.testing.assert_array_equal(
                np.column_stack([result.grid_x.ravel(), result.grid_y.ravel()]),
                original,
            )
            assert np.isfinite(result.correlation).all()
    finally:
        engine.close()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_default_adaptive_update_does_not_add_motion_after_image_freezes(method):
    """Real template replacement at 0.4 <= ZNCC < 0.7, then identical pixels.

    Both images have zero prescribed spatial motion. Added fixed pixel noise
    gives measurement uncertainty on the first pair. The test does not call
    that first estimate exact: it requires the subsequent frozen image to add
    no further artificial motion after the actual template replacement.
    """
    reference = _texture()
    changed = (reference + np.random.default_rng(532).normal(
        0.0, 12.0, reference.shape
    )).astype(np.float32)
    engine = DICEngine(_parameters(method, "adaptive"))
    try:
        engine.set_reference_image(reference, (24, 24, 37, 37))
        backend = engine._backend
        assert backend.params.adaptive_update_threshold == 0.7
        assert backend.params.adaptive_min_correlation == 0.4
        initial_templates = list(backend._a_tmpl)
        first = engine.process_frame(changed)
        assert np.isfinite(first.displacements).all()
        assert np.all((first.correlation >= 0.4) & (first.correlation < 0.7))
        assert all(
            old is not new for old, new in zip(initial_templates, backend._a_tmpl)
        )
        updated_templates = list(backend._a_tmpl)
        accepted_offset = backend._a_template_offset.copy()
        for _ in range(30):
            frozen = engine.process_frame(changed)
            np.testing.assert_array_equal(frozen.displacements, first.displacements)
            assert np.isfinite(frozen.correlation).all()
            assert all(
                old is new for old, new in zip(updated_templates, backend._a_tmpl)
            )
            np.testing.assert_array_equal(backend._a_template_offset, accepted_offset)
    finally:
        engine.close()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("strategy", ["adaptive"])
@pytest.mark.parametrize("axis,side", [(0, -1), (0, 1), (1, -1), (1, 1)])
@pytest.mark.parametrize("starts_at_edge", [False, True])
def test_reference_and_current_edge_use_consistent_zero_position(
    method, strategy, axis, side, starts_at_edge,
):
    """Integer translation between edge/interior retains its known displacement.

    Only one of the two images can supply a full +/-1 neighbourhood at the
    matched template. Both correlation fits must use compatible image support.
    """
    reference = _texture()
    half = 10
    image_extent = reference.shape[1-axis]  # point axis is x/y; image axes are y/x
    edge_coordinate = half if side == -1 else image_extent - half - 1
    inner_coordinate = edge_coordinate - 7 * side
    point = np.array([47, 47])
    point[axis] = edge_coordinate if starts_at_edge else inner_coordinate
    displacement = np.zeros(2, dtype=np.float32)
    displacement[axis] = -7 * side if starts_at_edge else 7 * side
    affine = np.array([
        [1, 0, displacement[0]], [0, 1, displacement[1]]
    ], dtype=np.float32)
    current = cv2.warpAffine(
        reference, affine, reference.shape[::-1],
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    )
    parameters = _parameters(method, strategy)
    parameters.search_range = 10
    engine = DICEngine(parameters)
    try:
        engine.set_reference_image(
            reference, (int(point[0])-half, int(point[1])-half, 21, 21)
        )
        for _ in range(8):
            result = engine.process_frame(current)
            assert result.displacements.shape == (1, 1, 2)
            np.testing.assert_array_equal(result.displacements[0, 0], displacement)
            np.testing.assert_array_equal(
                [result.grid_x.item(), result.grid_y.item()], point+displacement,
            )
    finally:
        engine.close()


@pytest.mark.parametrize("nonpositive_map", ["reference", "current"])
def test_gaussian_fallback_uses_parabola_for_both_peak_neighborhoods(
    monkeypatch, nonpositive_map,
):
    reference_map = np.array([
        [0.25, 0.5, 0.25], [0.75, 1.0, 0.5], [0.25, 0.625, 0.25],
    ], dtype=np.float32)
    current_map = np.array([
        [0.25, 0.625, 0.25], [0.5, 0.875, 0.75], [0.25, 0.75, 0.25],
    ], dtype=np.float32)
    if nonpositive_map == "reference":
        reference_map[1, 0] = -0.25
    else:
        current_map[1, 0] = -0.25
    reference_maps = np.stack([reference_map, reference_map])
    methods = []
    original = OpenCVBackend._subpixel_offset

    def observe(response, x, y, method):
        methods.append(method)
        return original(response, x, y, method)

    monkeypatch.setattr(cv2, "matchTemplate", lambda *_args: current_map.copy())
    monkeypatch.setattr(OpenCVBackend, "_subpixel_offset", staticmethod(observe))
    offsets = OpenCVBackend._reference_corrected_offset(
        np.ones((21, 21), dtype=np.float32),
        np.ones((61, 61), dtype=np.float32),
        30, 30, "gaussian", reference_maps,
    )

    def parabola(response):
        c = float(response[1, 1])
        left, right = float(response[1, 0]), float(response[1, 2])
        upper, lower = float(response[0, 1]), float(response[2, 1])
        return np.array([
            0.5*(left-right)/(left-2*c+right),
            0.5*(upper-lower)/(upper-2*c+lower),
        ])

    assert methods == ["parabola", "parabola"]
    np.testing.assert_allclose(
        offsets, parabola(current_map)-parabola(reference_map), atol=1e-15, rtol=0,
    )


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_reference_bias_correction_does_not_recover_rejected_search_boundary(method):
    reference = _texture()
    shifted = cv2.warpAffine(
        reference, np.float32([[1, 0, 7], [0, 1, 0]]),
        reference.shape[::-1], flags=cv2.INTER_NEAREST,
    )
    sequential = DICEngine(_parameters("icgn", "sequential"))
    adaptive = DICEngine(_parameters(method, "adaptive", adaptive_max_fail=2))
    try:
        for engine in (sequential, adaptive):
            engine.set_reference_image(reference, (24, 24, 21, 21))
            assert np.isnan(engine.process_frame(shifted).displacements).all()
        # Sequential tracking cannot establish the lost material identity again.
        assert np.isnan(sequential.process_frame(reference).displacements).all()
        # Adaptive tracking retains the old template and can recover before K.
        np.testing.assert_array_equal(adaptive.process_frame(reference).displacements, 0.0)
        assert not adaptive._backend._a_lost.any()
        assert np.isnan(adaptive.process_frame(shifted).displacements).all()
        assert np.isnan(adaptive.process_frame(shifted).displacements).all()
        assert adaptive._backend._a_lost.all()
        assert np.isnan(adaptive.process_frame(reference).displacements).all()
    finally:
        sequential.close()
        adaptive.close()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_adaptive_low_correlation_holds_then_loses_the_existing_point(method):
    reference = _texture()
    unrelated = cv2.GaussianBlur(
        np.random.default_rng(4).normal(
            120.0, 40.0, reference.shape
        ).astype(np.float32),
        (0, 0), 1.2,
    )
    engine = DICEngine(_parameters(
        method, "adaptive", adaptive_max_fail=2,
    ))
    try:
        engine.set_reference_image(reference, (24, 24, 21, 21))
        backend = engine._backend
        template = backend._a_tmpl[0]
        saved_offset = backend._a_template_offset.copy()
        held = engine.process_frame(unrelated)
        # This is a finite, interior correlation peak below the default 0.4.
        # Unlike a rejected search boundary, it retains the previous output
        # until the configured consecutive-failure count is reached.
        assert 0.0 < held.correlation.item() < 0.4
        np.testing.assert_array_equal(held.displacements, 0.0)
        assert backend._a_tmpl[0] is template
        np.testing.assert_array_equal(backend._a_template_offset, saved_offset)
        assert backend._a_fail.tolist() == [1]
        assert not backend._a_lost.any()
        assert np.isnan(engine.process_frame(unrelated).displacements).all()
        assert backend._a_lost.all()
        assert backend._a_tmpl[0] is template
        assert np.isnan(engine.process_frame(reference).displacements).all()
    finally:
        engine.close()
