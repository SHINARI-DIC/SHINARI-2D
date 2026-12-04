"""Adaptive IC-GN retains image evidence when translation-only search decorrelates."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


def _engine(reference, point=(80, 80), search=20):
    engine = DICEngine(DICParameters(
        subset_size=31, step_size=22, search_range=search,
        adaptive_reference=True, subpixel_method="icgn",
        icgn_interp="bspline5", icgn_fallback="nan", n_workers=1,
        extra={"intensity_mode": "native"},
    ))
    engine.set_reference_image(
        reference, (point[0] - 15, point[1] - 15, 31, 31))
    return engine


@pytest.fixture
def candidate_case(monkeypatch):
    reference = cv2.GaussianBlur(
        np.random.default_rng(125).normal(120, 20, (160, 160)).astype(np.float32),
        (0, 0), 0.9,
    )
    engine = _engine(reference)
    backend = engine._backend
    response = np.zeros((41, 41), dtype=np.float32)
    response[20, 20] = 0.6
    response[20, 28] = 0.9
    monkeypatch.setattr(cv2, "matchTemplate", lambda *a, **kw: response)
    calls = []

    def install(local_score, distant_score, local_shift=(0.1, -0.2)):
        def refine(pre, current, x0, y0, initial, max_iter, tol, interp):
            calls.append((x0, y0))
            if x0 == 80:
                return (*local_shift, 0., 0., 0., 0., local_score,
                        bool(np.isfinite(local_score)))
            return (0., 0., 0., 0., 0., 0., distant_score,
                    bool(np.isfinite(distant_score)))
        monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))

    yield engine, backend, reference, response, calls, install
    engine.close()


def test_previous_candidate_wins_and_refreshes_before_integer_match_is_lost(
    candidate_case,
):
    engine, backend, reference, _, calls, install = candidate_case
    install(0.97, 0.75)
    original = backend._a_tmpl[0]
    result = engine.process_frame(reference)
    np.testing.assert_allclose(result.displacements.ravel(), (0.1, -0.2), atol=1e-5)
    assert result.correlation.item() == pytest.approx(0.97)
    assert calls == [(80., 80.), (88., 80.)]
    # Refined correlation alone would retain the stale template (0.97 > 0.7).
    # The accepted position's translation-only score is 0.6, so refresh now.
    assert backend._a_tmpl[0] is not original
    assert backend._a_precomp[0] is None
    np.testing.assert_allclose(backend._a_template_offset[0], (0.1, -0.2))


@pytest.mark.parametrize("previous_score", [float("nan"), 0.45, 0.72])
def test_global_match_remains_available_after_bad_or_failed_previous_seed(
    candidate_case, previous_score,
):
    engine, backend, reference, _, calls, install = candidate_case
    install(previous_score, 0.95)
    original = backend._a_tmpl[0]
    result = engine.process_frame(reference)
    np.testing.assert_array_equal(result.displacements.ravel(), (8., 0.))
    assert result.correlation.item() == pytest.approx(0.95)
    assert len(calls) == 2
    assert backend._a_tmpl[0] is original


def test_equal_final_correlations_do_not_replace_tracked_point_with_distant_peak(
    candidate_case,
):
    engine, _, reference, response, _, install = candidate_case
    response[20, 20] = 0.8
    install(0.95, 0.95)
    result = engine.process_frame(reference)
    np.testing.assert_allclose(result.displacements.ravel(), (0.1, -0.2), atol=1e-5)


def test_unusable_integer_boundary_peak_does_not_hide_valid_tracked_candidate(
    candidate_case,
):
    engine, _, reference, response, calls, install = candidate_case
    response[20, 0] = 0.99
    response[20, 20] = 0.8
    install(0.95, float("nan"))
    result = engine.process_frame(reference)
    np.testing.assert_allclose(result.displacements.ravel(), (0.1, -0.2), atol=1e-5)
    assert calls == [(80., 80.)]


def test_previous_refinement_cannot_accept_a_match_at_search_boundary(candidate_case):
    engine, backend, reference, response, _, install = candidate_case
    response[20, 0] = 0.99
    install(0.95, float("nan"), local_shift=(-20., 0.))
    original = backend._a_tmpl[0]
    for _ in range(backend.params.adaptive_max_fail):
        result = engine.process_frame(reference)
        assert np.isnan(result.displacements).all()
        assert backend._a_tmpl[0] is original
        np.testing.assert_array_equal(backend._a_pos[0], (80., 80.))
    assert backend._a_lost[0]


def _continuous_affine_frames(parameters):
    """Sample a continuous band-limited texture, independent of DIC interpolation."""
    rng = np.random.default_rng(202610201)
    angle = rng.uniform(0, 2 * np.pi, 96)
    radius = rng.uniform(.025, .16, 96)
    frequencies = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    phase = rng.uniform(0, 2 * np.pi, 96)
    amplitude = rng.uniform(.5, 1., 96)
    yy, xx = np.mgrid[:320, :320].astype(np.float64)
    for t, dx, dy in parameters:
        Y = (yy - 160 - dy) / (1 - .15 * t)
        X = (xx - 160 - dx - .25 * t * Y) / (1 + .4 * t)
        frame = np.full(xx.shape, 120., dtype=np.float64)
        for f, ph, amp in zip(frequencies, phase, amplitude):
            frame += 4 * amp * np.cos(2 * np.pi * (f[0] * X + f[1] * Y) + ph)
        yield np.asarray(frame, dtype=np.float32)


def _expected(point, t, dx, dy):
    x, y = np.asarray(point, dtype=np.float64) - 160
    return np.array((.4 * t * x + .25 * t * y + dx, -.15 * t * y + dy))


def test_deformed_texture_refines_from_measured_position_and_keeps_anchor_after_refresh():
    """Reproduce the wrong-peak regime, then test a true subpixel increment and hold."""
    point = (181, 115)
    states = [(0., 0., 0.), (.835, 10.02, -6.68),
              (.84, 10.08, -6.72), (.84, 10.12, -6.75),
              (.84, 10.12, -6.75)]
    frames = list(_continuous_affine_frames(states))
    engine = _engine(frames[0], point=point, search=80)
    try:
        backend = engine._backend
        initial = backend._a_tmpl[0]
        measured = []
        for state, frame in zip(states[1:], frames[1:]):
            result = engine.process_frame(frame)
            measured.append(result.displacements.ravel().copy())
            np.testing.assert_allclose(
                result.displacements.ravel(), _expected(point, *state), atol=.03)
            assert result.correlation.item() > .99
            assert not backend._a_lost[0]
        assert backend._a_tmpl[0] is not initial
        assert np.linalg.norm(backend._a_template_offset[0]) > .01
        np.testing.assert_allclose(measured[2] - measured[1], (.04, -.03), atol=.003)
        # A new seed can change the optimizer's stopping residual; this is
        # not an exact-zero guarantee for IC-GN. The 1e-3 px hold allowance is
        # one tenth of the configured .01 convergence tolerance. The tested
        # physical increment (.04/-.03 px) is 30--40 times this allowance.
        np.testing.assert_allclose(measured[3], measured[2], atol=.001)
        for _ in range(5):
            held = engine.process_frame(frames[-1])
            np.testing.assert_allclose(held.displacements.ravel(), measured[2], atol=.001)
    finally:
        engine.close()


def test_global_search_recovers_from_an_incorrect_previous_position():
    reference = next(_continuous_affine_frames([(0., 0., 0.)]))
    engine = _engine(reference, point=(181, 115), search=80)
    try:
        # A prior accepted match can be wrong. Temporal proximity must not
        # override better current image evidence at the original material point.
        engine._backend._a_pos[0] += (25., -15.)
        result = engine.process_frame(reference)
        np.testing.assert_allclose(result.displacements, 0., atol=.001)
        assert result.correlation.item() > .999
    finally:
        engine.close()


def test_large_sudden_translation_uses_global_search_when_previous_seed_is_unusable():
    states = [(0., 0., 0.), (0., 24.25, -12.5)]
    reference, current = _continuous_affine_frames(states)
    engine = _engine(reference, point=(181, 115), search=80)
    try:
        result = engine.process_frame(current)
        np.testing.assert_allclose(
            result.displacements.ravel(), (24.25, -12.5), atol=.01)
        assert result.correlation.item() > .999
    finally:
        engine.close()
