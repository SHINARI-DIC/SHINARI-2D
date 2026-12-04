"""Adaptive reference updates retain the established small-motion response."""

import json

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters


_FRAME_COUNT = 100
_FINAL_TRANSLATION = np.asarray([0.3, -0.21])
_FINAL_GRADIENT = np.asarray([[0.002, 0.0015], [-0.001, 0.001]])
_IMAGE_CENTER = np.asarray([64.0, 64.0])


def _analytic_sequences(separable):
    """Render every frame independently, never by warping a reference raster.

    The oblique texture tests
    cross-axis coupling; the separable texture remains a simpler control.
    """
    rng = np.random.default_rng(601027)
    frequencies = rng.uniform(0.025, 0.095, 48)
    directions = rng.uniform(0, 2*np.pi, 48)
    if separable:
        directions = (np.arange(48) % 2)*np.pi/2
    wavevectors = frequencies[:, None]*np.column_stack(
        [np.cos(directions), np.sin(directions)]
    )
    phases = rng.uniform(0, 2*np.pi, 48)
    amplitudes = rng.uniform(0.3, 1.0, 48)
    yy, xx = np.indices((128, 128), dtype=np.float64)
    coordinates = np.stack([xx.ravel(), yy.ravel()])

    def render(matrix, offset):
        material = np.linalg.solve(matrix, coordinates-offset[:, None])
        values = np.full(xx.size, 1000.0, dtype=np.float64)
        for wavevector, phase, amplitude in zip(wavevectors, phases, amplitudes):
            values += 35*amplitude*np.cos(2*np.pi*(wavevector @ material)+phase)
        return values.reshape(xx.shape).astype(np.float32)

    reference = render(np.eye(2), np.zeros(2))
    sequences = {}
    for mode, sign in (("translation", 1), ("reverse", -1), ("affine", 1)):
        frames, mappings = [], []
        for index in range(1, _FRAME_COUNT+1):
            fraction = index/_FRAME_COUNT
            gradient = (
                fraction*_FINAL_GRADIENT if mode == "affine" else np.zeros((2, 2))
            )
            matrix = np.eye(2)+gradient
            offset = sign*fraction*_FINAL_TRANSLATION-gradient @ _IMAGE_CENTER
            frames.append(render(matrix, offset))
            mappings.append((matrix, offset))
        sequences[mode] = (reference, frames, mappings)
    return sequences


@pytest.fixture(scope="module")
def analytic_sequences():
    return _analytic_sequences(separable=False)


@pytest.fixture(scope="module")
def separable_sequences():
    return _analytic_sequences(separable=True)


def _measure(sequence, method, reference_mode):
    reference, frames, mappings = sequence
    params = DICParameters(
        subset_size=41, step_size=24, search_range=5,
        subpixel_method=method,
        update_reference=reference_mode == "sequential",
        adaptive_reference=reference_mode == "adaptive",
        adaptive_update_threshold=0.7, adaptive_min_correlation=0.4,
        n_workers=1, strain_window=3, extra={"intensity_mode": "native"},
    )
    engine = DICEngine(params)
    observed, truth, correlations = [], [], []
    try:
        engine.set_reference_image(reference, roi=(20, 20, 89, 89))
        points = engine._backend._poi0.astype(np.float64).copy()
        assert points.shape == (9, 2)
        if reference_mode == "adaptive":
            initial_templates = [t.copy() for t in engine._backend._a_tmpl]
        for frame, (matrix, offset) in zip(frames, mappings):
            result = engine.process_frame(frame)
            values = np.asarray(result.displacements, dtype=np.float64).reshape(-1, 2)
            assert values.shape == (9, 2)
            # Every point-time remains in the comparisons, including failures.
            assert np.isfinite(values).all()
            assert np.isfinite(result.correlation).all()
            observed.append(values)
            truth.append(points @ matrix.T+offset-points)
            correlations.append(np.asarray(result.correlation).reshape(-1))
        if reference_mode == "adaptive":
            assert np.min(correlations) >= params.adaptive_update_threshold
            for initial, final in zip(initial_templates, engine._backend._a_tmpl):
                np.testing.assert_array_equal(final, initial)
    finally:
        engine.close()
    return points, np.asarray(observed), np.asarray(truth)


def _slopes(values):
    time = np.arange(1, _FRAME_COUNT+1, dtype=np.float64)/_FRAME_COUNT
    time -= time.mean()
    return np.einsum("t,tpc->pc", time, values)/np.dot(time, time)


def _gradient(points, displacement):
    design = np.column_stack([points-_IMAGE_CENTER, np.ones(len(points))])
    return np.linalg.lstsq(design, displacement, rcond=None)[0][:2].T


@pytest.fixture(scope="module")
def fixed_oblique_responses(analytic_sequences):
    """The fixed-reference path supplies the response the adaptive path must match."""
    return {
        (method, motion): _measure(sequence, method, "fixed")
        for method in ("parabola", "gaussian")
        for motion, sequence in analytic_sequences.items()
    }






@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_unchanged_adaptive_opposite_motion_retains_existing_sensitivity(
    analytic_sequences, fixed_oblique_responses, method, record_property,
):
    """The adaptive reference gives the same opposite-motion response as the fixed reference.

    The slopes and the values must agree between the two reference modes.
    The independent-axis bias both modes share is not presented as known-truth recovery.
    """
    _, positive, truth = _measure(analytic_sequences["translation"], method, "adaptive")
    _, negative, negative_truth = _measure(analytic_sequences["reverse"], method, "adaptive")
    old_positive = fixed_oblique_responses[method, "translation"][1]
    old_negative = fixed_oblique_responses[method, "reverse"][1]
    response = (positive-negative)/2
    old_response = (old_positive-old_negative)/2
    expected = (truth-negative_truth)/2
    sensitivity = _slopes(response)/_slopes(old_response)
    final_sensitivity = response[-1]/old_response[-1]
    assert np.all(_slopes(old_response)*_slopes(expected) > 0)
    assert np.all(_slopes(response)*_slopes(expected) > 0)
    record_property("unchanged_adaptive_sensitivity", json.dumps({
        "new_over_fixed_slope_min": float(sensitivity.min()),
        "new_over_fixed_slope_max": float(sensitivity.max()),
        "new_over_truth_slope_min": float((_slopes(response)/_slopes(expected)).min()),
        "new_over_truth_slope_max": float((_slopes(response)/_slopes(expected)).max()),
    }))
    np.testing.assert_allclose(sensitivity, 1, atol=0.05, rtol=0)
    np.testing.assert_allclose(final_sensitivity, 1, atol=0.05, rtol=0)
    np.testing.assert_allclose(response, old_response, atol=1e-5, rtol=0)


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_unchanged_adaptive_small_deformation_retains_existing_response(
    analytic_sequences, fixed_oblique_responses, method, record_property,
):
    """The adaptive reference gives the same small-deformation response as the fixed reference."""
    points, translated, _ = _measure(analytic_sequences["translation"], method, "adaptive")
    _, deformed, _ = _measure(analytic_sequences["affine"], method, "adaptive")
    old_translated = fixed_oblique_responses[method, "translation"][1]
    old_deformed = fixed_oblique_responses[method, "affine"][1]
    response = _gradient(points, deformed[-1]-translated[-1])
    old_response = _gradient(points, old_deformed[-1]-old_translated[-1])
    assert np.all(response*_FINAL_GRADIENT > 0)
    assert np.all(old_response*_FINAL_GRADIENT > 0)
    record_property("unchanged_adaptive_deformation_response", json.dumps({
        "new_gradient_response": response.tolist(),
        "unchanged_fixed_gradient_response": old_response.tolist(),
        "truth_gradient": _FINAL_GRADIENT.tolist(),
    }))
    np.testing.assert_allclose(response/old_response, 1, atol=0.05, rtol=0)
    np.testing.assert_allclose(response, old_response, atol=2e-6, rtol=0)


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("reference_mode", ["adaptive"])
@pytest.mark.parametrize("motion", ["translation", "affine"])
def test_separable_control_recovers_known_small_motion(
    separable_sequences, method, reference_mode, motion, record_property,
):
    """Check actual known-motion recovery under the independent-axis model."""
    points, observed, truth = _measure(separable_sequences[motion], method, reference_mode)
    gain = _slopes(observed)/_slopes(truth)
    final_gain = observed[-1]/truth[-1]
    error = np.linalg.norm(observed-truth, axis=-1)
    gradient = _gradient(points, observed[-1])
    record_property("control_accuracy", json.dumps({
        "slope_gain_min": float(gain.min()), "slope_gain_max": float(gain.max()),
        "last_max_error": float(error[-1].max()),
        "final_gradient": gradient.tolist(),
    }))
    # The original accuracy criteria are retained on the model control.
    np.testing.assert_allclose(gain, 1, atol=0.2, rtol=0)
    np.testing.assert_allclose(final_gain, 1, atol=0.2, rtol=0)
    assert np.max(error[-1]) < 0.06, f"final maximum error: {error[-1].max()} px"
    if motion == "affine":
        np.testing.assert_allclose(gradient, _FINAL_GRADIENT, atol=4e-4, rtol=0)
