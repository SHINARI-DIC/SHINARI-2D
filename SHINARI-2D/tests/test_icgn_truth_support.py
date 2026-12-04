"""Fast checks of the exact-truth speckle generator (tests/icgn_truth_support.py).

The images are small and non-square so that a swapped x/y axis or a wrong
displacement sign is visible.  These tests check the generator's geometry,
determinism and grey mapping; they do not measure any DIC estimator.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.icgn_truth_support import (
    AFFINE_GRADIENT,
    AFFINE_TRANSLATION,
    GREY_OFFSET,
    GREY_SPAN,
    TRANSLATION_PHASES,
    TruthCase,
    TruthImageGenerator,
    generate_pair,
    make_speckle_field,
    pixel_offsets,
    render,
    standard_cases,
)

SHAPE = (96, 128)  # rows, cols
SEED = 7


@pytest.fixture(scope="module")
def generator() -> TruthImageGenerator:
    return TruthImageGenerator(SHAPE, seed=SEED)


def _gradient_shift_estimate(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Global (u, v) from I_cur - I_ref = -(u dI/dx + v dI/dy) at the midpoint image.

    Independent of the generator: fourth-order central differences of the
    pixel images and linear least squares.  It is accurate to a few percent
    for sub-pixel shifts of this band-limited texture.
    """
    a = reference.astype(np.float64)
    b = current.astype(np.float64)
    m = 0.5 * (a + b)
    gx = (-m[2:-2, 4:] + 8.0 * m[2:-2, 3:-1] - 8.0 * m[2:-2, 1:-3] + m[2:-2, :-4]) / 12.0
    gy = (-m[4:, 2:-2] + 8.0 * m[3:-1, 2:-2] - 8.0 * m[1:-3, 2:-2] + m[:-4, 2:-2]) / 12.0
    design = np.column_stack((-gx.ravel(), -gy.ravel()))
    solution, *_ = np.linalg.lstsq(design, (b - a)[2:-2, 2:-2].ravel(), rcond=None)
    return solution


def test_integer_translation_is_an_exact_pixel_shift(generator):
    case = TruthCase.make_translation(3.0, 2.0)
    current = generator.current_float(case)
    # Content at reference pixel (row i, col j) appears at (i + 2, j + 3).
    np.testing.assert_allclose(
        current[2:, 3:], generator.reference_float[:-2, :-3], rtol=0.0, atol=1e-9)
    reference_u8, current_u8, truth = generator.pair(case)
    np.testing.assert_array_equal(current_u8[2:, 3:], reference_u8[:-2, :-3])
    u, v = truth(np.array([10.0, 50.0]), np.array([5.0, 70.0]))
    np.testing.assert_array_equal(u, [3.0, 3.0])
    np.testing.assert_array_equal(v, [2.0, 2.0])


@pytest.mark.parametrize("u, v", [(0.25, -0.125), (0.5, 0.0), (0.0, 0.375), (-0.3, 0.2)])
def test_subpixel_translation_matches_independent_gradient_estimate(generator, u, v):
    reference_u8, current_u8, truth = generator.pair(TruthCase.make_translation(u, v))
    estimate = _gradient_shift_estimate(reference_u8, current_u8)
    expected = np.array([u, v])
    assert np.all(np.abs(estimate - expected) <= 0.03 * np.abs(expected) + 0.005), estimate
    tu, tv = truth(0.0, 0.0)
    assert (float(tu), float(tv)) == (u, v)


def test_rendering_is_the_documented_pixel_average_of_the_field():
    field = make_speckle_field(SHAPE, seed=SEED)
    case = TruthCase.make_translation(0.25, 0.375)
    point = render(field, case.inverse_map, SHAPE, supersample=1)
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]].astype(np.float64)
    np.testing.assert_allclose(point, field(cols - 0.25, rows - 0.375), rtol=0.0, atol=1e-12)

    offsets = pixel_offsets(3)
    np.testing.assert_allclose(offsets, [-1.0 / 3.0, 0.0, 1.0 / 3.0], rtol=0.0, atol=1e-15)
    integrated = render(field, case.inverse_map, SHAPE, supersample=3)
    manual = np.mean([
        field(cols + ox - 0.25, rows + oy - 0.375) for oy in offsets for ox in offsets
    ], axis=0)
    np.testing.assert_allclose(integrated, manual, rtol=0.0, atol=1e-12)


def test_affine_truth_is_consistent_with_the_rendered_scene(generator):
    case = standard_cases(SHAPE)[-1]
    assert case.kind == "affine"
    assert case.gradient == AFFINE_GRADIENT and case.translation == AFFINE_TRANSLATION
    assert case.centre == ((SHAPE[1] - 1) / 2.0, (SHAPE[0] - 1) / 2.0)

    rng = np.random.default_rng(3)
    x_ref = rng.uniform(5.0, SHAPE[1] - 6.0, 200)
    y_ref = rng.uniform(5.0, SHAPE[0] - 6.0, 200)
    u, v = case.displacement(x_ref, y_ref)
    # The current scene shows reference point X at X + d(X).
    back_x, back_y = case.inverse_map(x_ref + u, y_ref + v)
    np.testing.assert_allclose(back_x, x_ref, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(back_y, y_ref, rtol=0.0, atol=1e-11)
    field = generator.field
    np.testing.assert_allclose(
        field(*case.inverse_map(x_ref + u, y_ref + v)), field(x_ref, y_ref),
        rtol=0.0, atol=1e-12)

    # Displacement gradients and the value at the centre are as declared.
    h = 1.0
    cx, cy = case.centre
    u0, v0 = case.displacement(cx, cy)
    ux, vx = case.displacement(cx + h, cy)
    uy, vy = case.displacement(cx, cy + h)
    assert (float(u0), float(v0)) == AFFINE_TRANSLATION
    np.testing.assert_allclose(
        [[ux - u0, uy - u0], [vx - v0, vy - v0]], AFFINE_GRADIENT, rtol=0.0, atol=1e-15)

    reference_u8, current_u8, truth = generator.pair(case)
    assert truth == case.displacement
    estimate = _gradient_shift_estimate(reference_u8, current_u8)
    centre_u, centre_v = AFFINE_TRANSLATION
    assert abs(estimate[0] - centre_u) < 0.03 and abs(estimate[1] - centre_v) < 0.03


def test_standard_cases_cover_the_requested_phases():
    cases = standard_cases((512, 512))
    names = [case.name for case in cases]
    assert len(names) == len(set(names)) == 8
    translations = [case.translation for case in cases if case.kind == "translation"]
    assert translations == [(p, p) for p in TRANSLATION_PHASES] + [(0.25, 0.0), (0.0, 0.25)]
    assert TRANSLATION_PHASES == (0.0, 0.125, 0.25, 0.375, 0.5)
    assert cases[-1].centre == (255.5, 255.5)


def test_seeded_generation_is_deterministic():
    case = TruthCase.make_translation(0.375, 0.125)
    first = generate_pair(case, shape=SHAPE, seed=SEED, noise_sigma=2.0, noise_seed=11)
    second = generate_pair(case, shape=SHAPE, seed=SEED, noise_sigma=2.0, noise_seed=11)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])

    other_noise = generate_pair(case, shape=SHAPE, seed=SEED, noise_sigma=2.0, noise_seed=12)
    assert not np.array_equal(first[0], other_noise[0])
    other_field = generate_pair(case, shape=SHAPE, seed=SEED + 1)
    assert not np.array_equal(generate_pair(case, shape=SHAPE, seed=SEED)[0], other_field[0])

    # Noise streams: the reference noise does not depend on the case.
    shifted = generate_pair(TruthCase.make_translation(0.5, 0.5), shape=SHAPE, seed=SEED,
                            noise_sigma=2.0, noise_seed=11)
    np.testing.assert_array_equal(first[0], shifted[0])
    with pytest.raises(ValueError):
        generate_pair(case, shape=SHAPE, seed=SEED, noise_sigma=2.0)


def test_uint8_range_and_documented_grey_mapping(generator):
    reference_u8, current_u8, _truth = generator.pair(TruthCase.make_translation(0.5, 0.25))
    for image in (reference_u8, current_u8):
        assert image.dtype == np.uint8 and image.shape == SHAPE
    assert generator.scaling.offset == GREY_OFFSET
    np.testing.assert_allclose(
        generator.scaling.gain * generator.reference_float.max(), GREY_SPAN, rtol=1e-12)
    np.testing.assert_array_equal(
        reference_u8,
        np.rint(GREY_OFFSET + generator.scaling.gain * generator.reference_float).astype(np.uint8))
    assert int(reference_u8.min()) >= int(GREY_OFFSET)
    assert int(reference_u8.max()) == int(GREY_OFFSET + GREY_SPAN)
    assert len(np.unique(reference_u8)) > 100

    noisy_reference, noisy_current, _ = generator.pair(
        TruthCase.make_translation(0.0, 0.0), noise_sigma=300.0, noise_seed=5)
    for image in (noisy_reference, noisy_current):
        assert image.dtype == np.uint8
        assert int(image.min()) == 0 and int(image.max()) == 255
