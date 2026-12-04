"""Bounded alternate-peak preparation and source/geometry contracts."""

import copy

import cv2
import numpy as np
import pytest

from src.core import correction
from src.core import correlation_rematch as rematch
from src.core.dic_engine import (
    DICParameters, DICResult, OpenCVBackend, recompute_result_strain_measure,
)


def _result(shape=(7, 7), bad=True):
    yy, xx = np.indices(shape, dtype=np.float64)
    u = np.zeros(shape, dtype=np.float32)
    if bad:
        u[shape[0] // 2, shape[1] // 2] = 6.0
    z = np.zeros(shape, dtype=np.float64)
    return DICResult(
        displacements=np.stack([u, np.zeros_like(u)], axis=-1),
        correlation=np.full(shape, 0.8, dtype=np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=xx * 10 + 50 + u, grid_y=yy * 10 + 50,
        affine_dudx=z.copy(), affine_dudy=z.copy(),
        affine_dvdx=z.copy(), affine_dvdy=z.copy(),
    )


def _prepare(monkeypatch, result=None, *, original_score=.8, refined_score=.99,
             detector_threshold=2., detector_epsilon=.1):
    result = _result() if result is None else result
    response = np.full((41, 41), -1.0, dtype=np.float32)
    response[20, 26] = .95
    response[20, 20] = .9
    monkeypatch.setattr(cv2, "matchTemplate", lambda *args: response.copy())
    monkeypatch.setattr(rematch, "_original_score", lambda *args: original_score)

    class Backend:
        _peak_on_response_boundary = staticmethod(OpenCVBackend._peak_on_response_boundary)
        calls = []
        @staticmethod
        def _icgn_precompute_at(image, tx, ty, subset_size):
            return (False,)
        @staticmethod
        def _icgn_refine(pre, coefficients, x0, y0, initial, iterations, tol, interpolation):
            Backend.calls.append((x0, y0))
            good = x0 % 10 == 0
            return .01 if good else 0., 0., 0., 0., 0., 0., refined_score if good else .8, True

    image = np.zeros((300, 300), dtype=np.float32)
    uv = np.asarray(result.displacements).reshape(-1, 2)
    tracked = np.column_stack([result.grid_x.ravel(), result.grid_y.ravel()])
    poi = np.where(np.isfinite(uv), tracked - uv, tracked)
    evidence = rematch.prepare_rematch_evidence(result, backend=Backend(),
        ref=image, current=image, coefficients=image.astype(np.float64),
        precomputations=None, poi0=poi, subset_size=13, search_radius=20,
        icgn=(50, 1e-4, .5, "bspline5", "nan"),
        detector_threshold=detector_threshold, detector_epsilon=detector_epsilon)
    return result, evidence


def test_distinct_peaks_ignore_shoulders_collapse_plateaus_and_break_ties():
    response = np.full((16, 16), -2.0)
    response[2:4, 2:4] = 1.
    response[9, 9] = .9
    response[12, 9] = .95
    response[9, 2] = .8
    response[2, 12] = .8
    response[2, 11] = .7
    assert rematch._distinct_peaks(response) == [(2, 2), (9, 12), (12, 2)]
    assert rematch._distinct_peaks(np.full((5, 5), np.nan)) == []


def test_prepare_flags_only_best_image_and_preserves_raw(monkeypatch):
    before = _result()
    result, evidence = _prepare(monkeypatch, copy.deepcopy(before))
    assert evidence["schema"] == 3
    np.testing.assert_array_equal(evidence["point_index"], [24])
    np.testing.assert_array_equal(evidence["candidate_rank"], [2])
    np.testing.assert_array_equal(evidence["processed_index"], [24])
    assert rematch.validate_evidence(evidence, result)
    for name in rematch._SOURCE_FIELDS:
        np.testing.assert_array_equal(getattr(result, name), getattr(before, name))
    assert result.rematch_evidence is None


@pytest.mark.parametrize("score", [.8, .7999])
def test_original_rechecked_score_wins_ties_and_higher_scores(monkeypatch, score):
    _, evidence = _prepare(monkeypatch, refined_score=score)
    assert evidence["metadata"]["processed"] == 1
    assert len(evidence["point_index"]) == 0


def test_image_selection_has_no_minimum_gain_or_move(monkeypatch):
    raw = _result(bad=False)
    raw.displacements[3, 3, 0] = .25
    raw.grid_x[3, 3] += .25
    result, evidence = _prepare(monkeypatch, raw, original_score=.98999999)
    assert len(evidence["point_index"]) == 1
    assert np.linalg.norm(evidence["candidate_uv"][0] - result.displacements[3, 3]) < 1
    assert rematch.validate_evidence(evidence, result)


def test_all_flagged_points_including_missing_are_processed_without_cap(monkeypatch):
    result = _result((14, 14), bad=False)
    result.displacements[..., 0] = 6.
    result.grid_x += 6.
    result.displacements[3, 3] = np.nan
    for name in rematch._SOURCE_FIELDS[4:]:
        getattr(result, name)[3, 3] = np.nan
    monkeypatch.setattr(correction, "detect_outliers_nmt", lambda u, v, **kw: np.ones(u.shape, bool))
    result, evidence = _prepare(monkeypatch, result)
    assert evidence["metadata"]["processed"] == 196
    assert evidence["metadata"]["truncated"] == 0
    assert len(evidence["processed_index"]) == 196
    assert 45 in evidence["point_index"]
    assert rematch.validate_evidence(evidence, result)
    row = np.flatnonzero(evidence["point_index"] == 45)[0]
    assert evidence["original_valid"][row] == 0
    assert evidence["original_corr"][row] == -1


def test_preparation_uses_current_nmt_settings_and_coverage(monkeypatch):
    result = _result(bad=False)
    result.displacements[3, 3, 0] = .25
    result.grid_x[3, 3] += .25
    result, evidence = _prepare(monkeypatch, result, detector_threshold=3.)
    assert len(evidence["processed_index"]) == 0
    flags = correction.detect_outliers_nmt(result.u, result.v, threshold=2.)
    assert flags[3, 3]
    assert not rematch.evidence_covers_outliers(evidence, flags)
    _, evidence = _prepare(monkeypatch, result, detector_threshold=2., detector_epsilon=.05)
    assert evidence["metadata"]["detector_epsilon"] == .05
    assert rematch.validate_evidence(evidence, result)
    assert rematch.evidence_covers_outliers(evidence, flags)


@pytest.mark.parametrize("mutation", ["schema", "dtype", "rank", "index", "digest", "nan", "grid_shape", "metadata", "gradient", "stale", "coverage", "reference", "tie", "policy", "endian", "extra", "rank4"])
def test_invalid_or_stale_evidence_is_rejected(monkeypatch, mutation):
    result, evidence = _prepare(monkeypatch)
    if mutation == "schema": evidence["schema"] = True
    elif mutation == "dtype": evidence["candidate_uv"] = evidence["candidate_uv"].astype(np.float32)
    elif mutation == "rank": evidence["candidate_rank"][0] = 0
    elif mutation == "rank4": evidence["candidate_rank"][0] = 4
    elif mutation == "index": evidence["point_index"][0] = -1
    elif mutation == "digest": evidence["source_digest"] = "0" * 64
    elif mutation == "nan": evidence["candidate_corr"][0] = np.nan
    elif mutation == "grid_shape": evidence["grid_shape"] = [49]
    elif mutation == "metadata": evidence["metadata"]["processed"] = "1"
    elif mutation == "gradient": result.affine_dudx = None
    elif mutation == "stale": result.displacements[0, 0, 0] += .01
    elif mutation == "coverage": evidence["processed_index"][0] = 23
    elif mutation == "reference": evidence["reference_xy"][0, 0] += 1
    elif mutation == "tie": evidence["original_corr"][0] = evidence["candidate_corr"][0]
    elif mutation == "policy": evidence["metadata"]["policy_id"] = "unknown"
    elif mutation == "endian": evidence["candidate_uv"] = evidence["candidate_uv"].astype(">f8")
    elif mutation == "extra": evidence["unknown"] = "discarded by persistence"
    assert not rematch.validate_evidence(evidence, result)


@pytest.mark.parametrize("key,value", [("solver", "parabola"), ("seed_retry", False), ("seed_retry", 1), ("fallback", "parabola"), ("fixed_reference", False), ("fixed_reference", 1)])
def test_unsupported_solver_metadata_is_rejected(monkeypatch, key, value):
    result, evidence = _prepare(monkeypatch)
    evidence["metadata"][key] = value
    assert not rematch.validate_evidence(evidence, result)


def test_resource_failure_propagates(monkeypatch):
    result, evidence = _prepare(monkeypatch)
    def fail(*args, **kwargs): raise MemoryError("resource")
    monkeypatch.setattr(rematch, "source_digest", fail)
    with pytest.raises(MemoryError): rematch.validate_evidence(evidence, result)


def test_original_score_matches_product_icgn_final_domain():
    params = DICParameters(subset_size=13, step_size=10, search_range=8,
                           subpixel_method="icgn", icgn_interp="bspline5")
    image = _texture()
    backend = OpenCVBackend(params)
    coefficients = backend._icgn_prepare_frame(image, "bspline5")
    precomp = backend._icgn_precompute_at(image, 30, 30, 13)
    score = rematch._original_score(precomp, coefficients, np.array([30., 30.]),
                                   np.zeros(2), np.zeros(4), "bspline5")
    assert score == pytest.approx(1., abs=1e-12)
    du, dv, ux, uy, vx, vy, refined, usable = backend._icgn_refine(
        precomp, coefficients, 30., 30., (0.,) * 6, 50, 1e-4, "bspline5")
    rescored = rematch._original_score(precomp, coefficients, np.array([30., 30.]),
                                     np.array([du, dv]), np.array([ux, uy, vx, vy]), "bspline5")
    assert usable and rescored == pytest.approx(refined, abs=1e-12)
    backend.close()


def test_source_digest_survives_dtype_layout_nan_and_zero_normalization():
    result = _result()
    result.displacements[0, 0] = np.nan
    other = copy.deepcopy(result)
    for name in rematch._SOURCE_FIELDS:
        a = getattr(other, name)
        setattr(other, name, np.asfortranarray(a.astype(np.float64)))
    other.displacements[0, 0] = np.array([0x7FF8000000000001, 0x7FF8000000000020], dtype=np.uint64).view(np.float64)
    other.affine_dudx[:] = -0.0
    assert rematch.source_digest(result) == rematch.source_digest(other)
    other.exx[:] = 20
    assert rematch.source_digest(result) == rematch.source_digest(other)
    other.affine_dudx[2, 2] = 0.01
    assert rematch.source_digest(result) != rematch.source_digest(other)


@pytest.mark.parametrize("uv,affine", [((20, 0), (0, 0, 0, 0)), ((21, 0), (0, 0, 0, 0)), ((0, 0), (-2, 0, 0, 0)), ((0, 0), (100, 0, 0, 0))])
def test_final_search_boundary_outside_reflection_and_missing_support_are_rejected(uv, affine):
    assert not rematch._geometry_valid((50, 50), uv, affine, 13, 20, (200, 200))


def test_physical_image_edge_visible_center_is_allowed():
    assert rematch._geometry_valid((6, 6), (0, 0), (0, 0, 0, 0), 13, 20, (200, 200))
    # The full integer template touches the image edge, but the smaller
    # IC-GN evaluation support remains visible after subpixel refinement.
    assert rematch._geometry_valid((6, 6), (-0.2, 0), (0, 0, 0, 0), 13, 20, (200, 200))
    assert not rematch._geometry_valid((6, 6), (-2.0, 0), (0, 0, 0, 0), 13, 20, (200, 200))


def _texture():
    return cv2.GaussianBlur(np.random.default_rng(1299).normal(100, 20, (80, 80)).astype(np.float32), (0, 0), 1.0)


@pytest.mark.parametrize("settings,eligible", [
    ({}, True), ({"icgn_seed_retry": False}, False),
    ({"icgn_fallback": "parabola"}, False), ({"update_reference": True}, False),
    ({"global_motion_comp": True}, False), ({"adaptive_reference": True}, False),
    ({"subpixel_method": "parabola"}, False), ({"icgn_interp": "bspline3"}, True),
    ({"extra": {"progressive_subset": {"enabled": True, "start_subset_size": 21,
        "subset_step": 4, "refine_search_radii": [2, 4, 6]}}}, False),
])
def test_engine_eligibility_and_raw_numerical_identity(monkeypatch, settings, eligible):
    params = DICParameters(subset_size=13, step_size=12, search_range=6, n_workers=1, subpixel_method="icgn", icgn_seed_retry=True)
    for name, value in settings.items():
        setattr(params, name, value)
    image = _texture()
    shifted = cv2.warpAffine(image, np.float32([[1, 0, .2], [0, 1, -.1]]), image.shape[::-1], flags=cv2.INTER_CUBIC)
    backend = OpenCVBackend(params)
    baseline = OpenCVBackend(copy.deepcopy(params))
    try:
        backend.set_reference(image, (18, 18, 44, 44))
        baseline.set_reference(image, (18, 18, 44, 44))
        result = backend.process_frame(shifted)
        assert (result.rematch_evidence is not None) == eligible
        if eligible:
            assert rematch.validate_evidence(result.rematch_evidence, result)
        monkeypatch.setattr(rematch, "prepare_rematch_evidence", lambda *args, **kwargs: None)
        without = baseline.process_frame(shifted)
        for name in (*rematch._SOURCE_FIELDS, "exx", "eyy", "exy", "inplane_jacobian"):
            np.testing.assert_array_equal(getattr(result, name), getattr(without, name))
    finally:
        backend.close()
        baseline.close()


def test_strain_only_clone_preserves_rematch_evidence(monkeypatch):
    result, evidence = _prepare(monkeypatch)
    result.rematch_evidence = evidence
    result.correction_source = np.zeros(result.correlation.shape, dtype=np.uint8)
    changed = recompute_result_strain_measure(result, "green_lagrange", 10.0)
    assert changed.rematch_evidence is evidence
    assert changed.correction_source is result.correction_source
    assert rematch.validate_evidence(evidence, changed)


def test_explicit_icgn_provider_never_prepares_cpu_rematches(monkeypatch):
    class Provider:
        supports_icgn = True
        provides_affine_gradients = True

        def initialize(self, reference_image, subset_centers, params):
            self.centers = subset_centers.copy()

        def match_rows(self, current_image, *, subpixel_method):
            rows = np.zeros((len(self.centers), 12), dtype=np.float64)
            rows[:, 0] = np.arange(len(rows))
            rows[:, 3:5] = self.centers
            rows[:, 5] = 1.0
            rows[:, 11] = 1
            return rows

        def close(self):
            pass

    def forbidden(*args, **kwargs):
        pytest.fail("GPU/provider result must not prepare CPU rematch evidence")

    monkeypatch.setattr(rematch, "prepare_rematch_evidence", forbidden)
    params = DICParameters(subset_size=13, step_size=12, search_range=6, n_workers=1, subpixel_method="icgn", icgn_seed_retry=True)
    backend = OpenCVBackend(params, zncc_provider=Provider())
    try:
        backend.set_reference(_texture(), (18, 18, 44, 44))
        result = backend.process_frame(_texture())
        assert result.rematch_evidence is None
        assert result.affine_dudx is not None
    finally:
        backend.close()


@pytest.mark.parametrize("codes", [None, ["f4"], ["f4", "f2", "f8"], ["f4", "f8", 4]])
def test_invalid_coordinate_precision_metadata_is_rejected(monkeypatch, codes):
    raw, evidence = _prepare(monkeypatch)
    evidence["metadata"]["coordinate_dtypes"] = codes
    assert not rematch.validate_evidence(evidence, raw)


def test_reference_binding_uses_operand_half_ulps_not_fixed_tolerance():
    reference = np.array([[1130., 1030.]])
    uv = np.array([[8.123456, -5.987654]], dtype=np.float32).astype(np.float64)
    tracked = (reference + uv).astype(np.float32).astype(np.float64)
    finite = np.ones((1, 2), bool)
    assert np.max(abs(reference - (tracked - uv))) > 1e-5
    assert rematch._reference_coordinates_match(reference, tracked, uv, finite, ["f4", "f4", "f4"])
    assert not rematch._reference_coordinates_match(reference + .001, tracked, uv, finite, ["f4", "f4", "f4"])
    assert not rematch._reference_coordinates_match(reference, tracked, uv, finite, ["f8", "f8", "f8"])


@pytest.mark.parametrize("key", ["solver", "seed_retry", "fallback", "fixed_reference"])
def test_missing_solver_metadata_is_rejected(monkeypatch, key):
    result, evidence = _prepare(monkeypatch)
    del evidence["metadata"][key]
    assert not rematch.validate_evidence(evidence, result)


def test_preparation_propagates_memory_error(monkeypatch):
    def fail(*args, **kwargs):
        raise MemoryError("preparation resource failure")
    monkeypatch.setattr(correction, "detect_outliers_nmt", fail)
    with pytest.raises(MemoryError, match="preparation resource failure"):
        _prepare(monkeypatch)


def test_no_outliers_produce_valid_empty_evidence(monkeypatch):
    result, evidence = _prepare(monkeypatch, _result(bad=False))
    assert evidence["metadata"]["processed"] == 0
    assert evidence["metadata"]["proposed"] == 0
    assert len(evidence["point_index"]) == 0
    assert rematch.validate_evidence(evidence, result)


@pytest.mark.parametrize("case", ["flat", "image_edge"])
def test_unusable_image_support_prepares_no_candidate_and_uses_polynomial(case):
    from dataclasses import replace
    from tests.test_correction_rematch import corrected, assert_numerically_equal

    result = _result()
    image = np.zeros((160, 160), dtype=np.float32)
    if case == "image_edge":
        image = cv2.GaussianBlur(np.random.default_rng(20261018).normal(
            100, 20, image.shape).astype(np.float32), (0, 0), 1.)
        # This template extends beyond the physical image; a different edge
        # test already establishes that fully visible edge support is allowed.
        result.grid_x[3, 3] = 2 + result.u[3, 3]
        result.grid_y[3, 3] = 2 + result.v[3, 3]
    uv = result.displacements.reshape(-1, 2)
    tracked = np.column_stack((result.grid_x.ravel(), result.grid_y.ravel()))
    poi = tracked - uv
    backend = OpenCVBackend(DICParameters(subset_size=13, n_workers=1,
        subpixel_method="icgn", icgn_interp="bspline5"))
    try:
        coefficients = backend._icgn_prepare_frame(image, "bspline5")
        evidence = rematch.prepare_rematch_evidence(result, backend=backend,
            ref=image, current=image, coefficients=coefficients, precomputations=None,
            poi0=poi, subset_size=13, search_radius=20,
            icgn=(50, 1e-4, .5, "bspline5", "nan"))
        assert evidence["metadata"]["processed"] == 1
        assert len(evidence["point_index"]) == 0
        assert rematch.validate_evidence(evidence, result)
        result.rematch_evidence = evidence
        out = corrected(result)
        old = corrected(replace(result, rematch_evidence=None))
        assert_numerically_equal(out, old)
        assert out.correction_source is None
    finally:
        backend.close()
