"""Check final-warp quality, material-point identity, reference-cache budgets,
and preprocessing decisions across template updates.

Synthetic image checks cover two B-spline interpolation modes and gradual
translation with parabola and IC-GN subpixel methods.
Injected solver outputs exercise final invalid-state rejection; these are
contract tests, not a general accuracy or convergence guarantee.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from src.core.dic_engine import DICParameters, OpenCVBackend, muDICBackend


def _texture():
    rng = np.random.default_rng(31)
    return cv2.GaussianBlur(
        rng.normal(120.0, 40.0, (96, 96)).astype(np.float32), (0, 0), 1.2
    )


def _translate(image, u, v=0.0):
    return cv2.warpAffine(
        image, np.float32([[1, 0, u], [0, 1, v]]),
        (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("early_stop", [False, True])
def test_returned_score_matches_returned_warp(interp, early_stop):
    reference = _texture()
    template = reference[38:59, 38:59]
    prepared = OpenCVBackend._icgn_prepare_frame(
        _translate(reference, 0.4, -0.3), interp
    )
    precomp = OpenCVBackend._icgn_precompute_at(reference, 48, 48, 21)
    u, v, ux, uy, vx, vy, score, usable = OpenCVBackend._icgn_refine(
        precomp, prepared, 48.0, 48.0, (0.0,) * 6,
        max_iter=3 if early_stop else 1,
        conv_tol=1e6 if early_stop else 0.0, interp=interp,
    )
    assert usable
    # IC-GN matches all 21 x 21 subset pixels.
    y, x = np.mgrid[-10:11, -10:11]
    query_x = 48.0 + u + (1.0 + ux) * x + uy * y
    query_y = 48.0 + v + vx * x + (1.0 + vy) * y
    sampled = map_coordinates(
        prepared, [query_y, query_x], order=int(interp[-1]),
        mode="mirror", prefilter=False,
    )
    expected_score = np.corrcoef(
        template.ravel(), sampled.ravel()
    )[0, 1]
    assert score == pytest.approx(expected_score, abs=2e-12)
    # This one-step refinement returns a final correlation above 0.99.
    assert score > 0.99


@pytest.mark.parametrize("early_stop", [False, True])
# A 100-pixel shift leaves image support; NaN is a non-finite warp.
@pytest.mark.parametrize("final_shift", [100.0, np.nan])
def test_final_update_cannot_return_an_invalid_warp(
    monkeypatch, early_stop, final_shift
):
    reference = _texture()
    prepared = OpenCVBackend._icgn_prepare_frame(reference, "bspline5")
    precomp = OpenCVBackend._icgn_precompute_at(reference, 48, 48, 21)

    def invalid_increment_inverse(_matrix):
        inverse = np.eye(3)
        inverse[0, 2] = final_shift
        return inverse

    monkeypatch.setattr(np.linalg, "inv", invalid_increment_inverse)
    with np.errstate(invalid="ignore"):
        result = OpenCVBackend._icgn_refine(
            precomp, prepared, 48.0, 48.0, (0.0,) * 6,
            max_iter=3 if early_stop else 1,
            conv_tol=1e6 if early_stop else 0.0, interp="bspline5",
        )
    assert not result[-1]


@pytest.mark.parametrize("iteration_budget", [0, -1])
def test_nonpositive_iteration_budget_is_not_a_usable_fit(iteration_budget):
    reference = _texture()
    result = OpenCVBackend._icgn_refine(
        OpenCVBackend._icgn_precompute_at(reference, 48, 48, 21),
        reference, 48.0, 48.0, (0.0,) * 6, max_iter=iteration_budget,
    )
    assert not result[-1]


@pytest.mark.parametrize("method", ["parabola", "icgn"])
@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_adaptive_updates_preserve_cumulative_subpixel_motion(method, direction):
    reference = _texture()
    backend = OpenCVBackend(DICParameters(
        subset_size=21, step_size=16, search_range=7, n_workers=1,
        adaptive_reference=True, adaptive_update_threshold=1.0,
        adaptive_min_correlation=0.4, subpixel_method=method,
        icgn_interp="bspline3",
    ))
    backend.set_reference(reference, (24, 24, 48, 48))
    try:
        original_grid = backend._poi0.copy()
        for index in range(1, 13):
            result = backend.process_frame(
                _translate(reference, direction * index * 0.25)
            )
        assert np.isfinite(result.u).all()
        # The three-point fit can accumulate interpolation error, so the mean
        # displacement over this generated sequence gets a 0.4 px tolerance.
        assert np.mean(result.u) == pytest.approx(direction * 3.0, abs=0.4)
        np.testing.assert_allclose(
            result.ref_x.ravel(), original_grid[:, 0], atol=3e-6
        )
        # A new reference must start a new material-point trajectory.
        backend.set_reference(reference, (24, 24, 48, 48))
        np.testing.assert_array_equal(backend._a_template_offset, 0.0)
        result = backend.process_frame(reference)
        np.testing.assert_allclose(result.u, 0.0, atol=0.03)
    finally:
        backend.close()


def test_adaptive_icgn_maps_fractional_material_offset_with_affine_warp(monkeypatch):
    reference = _texture()
    backend = OpenCVBackend(DICParameters(
        subset_size=21, step_size=16, search_range=7, n_workers=1,
        adaptive_reference=True, adaptive_update_threshold=0.7,
        subpixel_method="icgn",
    ))
    backend.set_reference(reference, (24, 24, 21, 21))
    try:
        backend._a_template_offset[0] = (0.25, -0.25)
        # The zero-translation mock maps the template centre to the same pixel.
        # Keep the tracked material position consistent with that fixture.
        backend._a_pos[0] = backend._poi0[0] + backend._a_template_offset[0]
        monkeypatch.setattr(
            OpenCVBackend, "_icgn_refine",
            staticmethod(lambda *args: (0.0, 0.0, 0.2, 0.1, -0.1, 0.3, 0.9, True)),
        )
        result = backend.process_frame(reference)
        # F = I + displacement gradient; F @ offset includes the affine offset change.
        # A translation-only adjustment would give (+.25, -.25).
        assert result.u.item() == pytest.approx(0.275, abs=3e-6)
        assert result.v.item() == pytest.approx(-0.35, abs=3e-6)
    finally:
        backend.close()


def test_reference_cache_budget_does_not_disable_neighbor_retry(monkeypatch):
    from src.core import hardware

    reference = _texture()

    def first_pass(i, x, y, *args):
        # One accepted seed and one retryable failure provide the same solver
        # state with/without the cache, independent of image matching accuracy.
        accepted = i == 0
        return (i, accepted, True, np.float64(x), np.float64(y),
                0.0, 0.0, 0.0, 0.0, 1.0 if accepted else 0.0)

    monkeypatch.setattr(
        OpenCVBackend, "_tplmatch_one_icgn_detail", staticmethod(first_pass)
    )
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_refine",
        staticmethod(lambda *args: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, True)),
    )
    results = []
    for cache_budget in (10_000_000, 0):
        monkeypatch.setattr(hardware, "icgn_reference_cache_limit_bytes",
                            lambda: cache_budget)
        backend = OpenCVBackend(DICParameters(
            subset_size=21, step_size=16, search_range=7, n_workers=1,
            subpixel_method="icgn", icgn_seed_retry=True,
        ))
        backend.set_reference(reference, (24, 24, 37, 21))
        try:
            result = backend.process_frame(reference)
            assert (backend._icgn_precomp is None) == (cache_budget == 0)
            assert np.isfinite(result.u).all()
            results.append(result)
        finally:
            backend.close()
    np.testing.assert_array_equal(results[0].displacements, results[1].displacements)
    np.testing.assert_array_equal(results[0].correlation, results[1].correlation)
    np.testing.assert_array_equal(results[0].affine_dudx, results[1].affine_dudx)


def test_mudic_averaged_reference_uses_same_clahe_decision_for_current():
    class CapturedBeforeSolver(Exception):
        pass

    class CaptureMuDIC:
        images = None

        def image_stack_from_list(self, images):
            self.images = images
            raise CapturedBeforeSolver

    # Construct the adapter without importing the optional solver: this test
    # exercises its shared preprocessing boundary, not muDIC convergence.
    backend = object.__new__(muDICBackend)
    backend.params = DICParameters(method="muDIC", preprocess_clahe=True)
    backend._md = CaptureMuDIC()
    image = _texture().astype(np.uint8)
    # A float32 averaged reference and current image both skip uint8-only CLAHE.
    backend.set_reference(image.astype(np.float32))
    with pytest.raises(CapturedBeforeSolver):
        backend.process_frame(image)
    reference, current = backend._md.images
    np.testing.assert_array_equal(reference, image.astype(np.float64))
    np.testing.assert_array_equal(current, reference)
