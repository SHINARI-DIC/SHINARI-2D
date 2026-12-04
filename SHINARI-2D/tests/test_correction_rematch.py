"""Image-rematching application, fallback and provenance contracts.

Candidate ranking belongs to correlation_rematch's numerical tests. These
tests exercise the actual correction consumer with bound numerical evidence.
"""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from src.core import correction
from src.core.correction import (
    CorrectionParameters, MODE_ALL_POINTS, apply_correction_to_result,
    detect_outliers_nmt, fit_local_polynomial,
)
from src.core.correlation_rematch import source_digest, validate_evidence
from src.core.dic_engine import (
    DICResult, strain_fields_and_jacobian_from_displacement,
    strain_tensor_from_gradients,
)


AFFINE_NAMES = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")
NUMERIC_NAMES = ("displacements", "correlation", "exx", "eyy", "exy",
                 "grid_x", "grid_y", *AFFINE_NAMES, "inplane_jacobian")


def make_result(*, points=((4, 4),), affine=True, shape=(9, 9)):
    yy, xx = np.indices(shape, dtype=np.float64)
    uv = np.zeros((*shape, 2), dtype=np.float32)
    corr = np.full(shape, .95, dtype=np.float32)
    for point in points:
        uv[point] = (8, -5)
        corr[point] = .6
    fields = [np.full(shape, value, np.float64)
              for value in (.01, .02, -.03, .04)]
    strain = strain_tensor_from_gradients(*fields)
    return DICResult(
        displacements=uv, correlation=corr,
        exx=strain[0], eyy=strain[1], exy=strain[2],
        grid_x=50 + 5 * xx + uv[..., 0],
        grid_y=50 + 5 * yy + uv[..., 1], backend="OpenCV",
        **dict(zip(AFFINE_NAMES, fields)), strain_from_affine=affine,
        inplane_jacobian=np.full(shape, 1.051),
    )


def attach_evidence(result, points=((4, 4),), uv=None, corr=None, affine=None,
                    detector_threshold=2., detector_epsilon=.1):
    from src.core.correlation_rematch import POLICY_ID
    n = len(points)
    indices = np.asarray([np.ravel_multi_index(point, result.correlation.shape)
                          for point in points], dtype=np.int64)
    processed = np.flatnonzero(detect_outliers_nmt(result.u, result.v,
        threshold=detector_threshold, epsilon=detector_epsilon).ravel()).astype(np.int64)
    raw_uv = result.displacements.reshape(-1, 2)[processed]
    tracked = np.column_stack([result.grid_x.ravel()[processed], result.grid_y.ravel()[processed]])
    reference = np.where(np.isfinite(raw_uv), tracked - raw_uv, tracked)
    original_valid = np.isfinite(result.displacements.reshape(-1, 2)[indices]).all(axis=1).astype(np.uint8)
    evidence = {
        "schema": 3, "source_digest": source_digest(result),
        "grid_shape": list(result.correlation.shape),
        "metadata": {"backend": "cpu", "interpolation": "bspline5",
            "solver": "icgn", "seed_retry": True, "fallback": "nan", "fixed_reference": True,
            "max_iterations": 50, "tolerance": 1e-4, "reject_threshold": .5,
            "subset_size": 13, "search_radius": 20, "image_shape": [200, 200],
            "detector_threshold": detector_threshold, "detector_epsilon": detector_epsilon,
            "eligible": len(processed), "processed": len(processed), "truncated": 0,
            "proposed": n, "max_candidates": 3, "policy_id": POLICY_ID,
            "coordinate_dtypes": ["f" + str(np.asarray(v).dtype.itemsize) for v in
                                  (result.displacements, result.grid_x, result.grid_y)]},
        "processed_index": processed, "reference_xy": reference,
        "point_index": indices,
        "candidate_uv": np.asarray(uv if uv is not None else [[.02, -.01]] * n, dtype=np.float64).reshape(n, 2),
        "candidate_corr": np.asarray(corr if corr is not None else [.99] * n, dtype=np.float64),
        "candidate_affine": np.asarray(affine if affine is not None else [[.05, -.02, .01, .03]] * n, dtype=np.float64).reshape(n, 4),
        "candidate_rank": np.full(n, 2, dtype=np.uint8),
        "original_corr": np.where(original_valid, .6, -1.).astype(np.float64),
        "original_valid": original_valid,
    }
    result.rematch_evidence = evidence
    return evidence


@pytest.mark.parametrize("affine", [True, False])
def test_image_match_updates_atomic_fields_and_preserves_raw_normal_points(affine):
    result = make_result(affine=affine)
    evidence = attach_evidence(result)
    assert validate_evidence(evidence, result)
    before = deepcopy(result)
    initial = detect_outliers_nmt(result.u, result.v)
    updated = correction._apply_reclassified_image_candidates(result, CorrectionParameters(enabled=True))
    out = corrected(result)
    np.testing.assert_array_equal(out.displacements[4, 4], [.02, -.01])
    assert out.correlation[4, 4] == .99
    assert out.correction_source[4, 4] == 1
    assert not out.correction_source[~initial].any()
    for name in ("displacements", "correlation", *AFFINE_NAMES):
        np.testing.assert_array_equal(getattr(out, name)[~initial], getattr(result, name)[~initial])
    for field, value in zip(AFFINE_NAMES, [.05, -.02, .01, .03]):
        assert getattr(out, field)[4, 4] == value
    np.testing.assert_allclose(out.grid_x - out.u, result.grid_x - result.u)
    np.testing.assert_allclose(out.grid_y - out.v, result.grid_y - result.v)
    assert out.strain_from_affine == affine
    if affine:
        expected = strain_tensor_from_gradients(*(getattr(out, field) for field in AFFINE_NAMES))
        np.testing.assert_array_equal(out.exx, expected[0])
        np.testing.assert_array_equal(updated.exx, out.exx)
    else:
        expected = strain_fields_and_jacobian_from_displacement(out.u, out.v, 5)
    for actual, expected_field in zip((out.exx, out.eyy, out.exy), expected[:3]):
        np.testing.assert_array_equal(actual, expected_field)
    assert out.rematch_evidence is None
    for key, value in before.rematch_evidence.items():
        if isinstance(value, np.ndarray):
            assert evidence[key].dtype == value.dtype
            assert evidence[key].tobytes() == value.tobytes()
        else:
            assert evidence[key] == value
    for name in NUMERIC_NAMES:
        np.testing.assert_array_equal(getattr(result, name), getattr(before, name))


def test_missing_original_recovers_using_stored_reference_centres():
    result = make_result()
    result.grid_x[4, 4] -= 8
    result.grid_y[4, 4] += 5
    result.displacements[4, 4] = np.nan
    result.correlation[4, 4] = np.nan
    for name in AFFINE_NAMES: getattr(result, name)[4, 4] = np.nan
    evidence = attach_evidence(result)
    assert validate_evidence(evidence, result)
    out = corrected(result)
    np.testing.assert_array_equal(out.displacements[4, 4], [.02, -.01])
    assert out.grid_x[4, 4] == 70.02
    assert out.grid_y[4, 4] == 69.99
    assert out.correction_source[4, 4] == 1


def test_image_only_recovery_marks_affine_early_return_as_corrected(monkeypatch):
    """Image-only recovery needs no polynomial target, yet the result is marked corrected."""
    result = make_result(affine=True)
    attach_evidence(result)
    original_fit = correction.fit_local_polynomial
    masks = []

    def record_fit(values, points_to_fix, *args, **kwargs):
        masks.append(points_to_fix.copy())
        return original_fit(values, points_to_fix, *args, **kwargs)

    monkeypatch.setattr(correction, "fit_local_polynomial", record_fit)
    out = corrected(result)
    assert masks and not any(mask.any() for mask in masks)
    assert out.correction_source[4, 4] == 1
    assert not detect_outliers_nmt(out.u, out.v).any()
    assert out.backend == "OpenCV+corrected"
    assert result.backend == "OpenCV"


def test_selected_image_is_reclassified_then_polynomial_uses_new_entire_field(monkeypatch):
    result = make_result(points=((2, 2), (6, 6)))
    attach_evidence(result, points=((2, 2), (6, 6)), uv=[[.02, -.01], [8., -5.]])
    initial = detect_outliers_nmt(result.u, result.v)
    final = initial.copy()
    final[2, 2] = False
    final[3, 3] = True  # Previously normal neighbour becomes a target.
    observed = []
    original_detector = correction.detect_outliers_nmt
    def detector(u, v, **kwargs):
        return initial.copy() if u[2, 2] == 8 else final.copy()
    monkeypatch.setattr(correction, "detect_outliers_nmt", detector)
    original_fit = correction.fit_local_polynomial
    def fit(field, targets, *args, **kwargs):
        observed.append((field.copy(), targets.copy(), kwargs["valid_mask"].copy()))
        return original_fit(field, targets, *args, **kwargs)
    monkeypatch.setattr(correction, "fit_local_polynomial", fit)
    out = corrected(result)
    assert len(observed) == 6  # u/v and four affine components
    for _, targets, supports in observed:
        np.testing.assert_array_equal(targets, final)
        assert supports[2, 2] and not supports[3, 3] and not supports[6, 6]
    assert observed[0][0][2, 2] == .02
    assert out.correction_source[2, 2] == 1
    assert out.correction_source[3, 3] == 2
    assert out.correction_source[6, 6] == 2
    assert out.correlation[6, 6] == result.correlation[6, 6]


def test_no_support_keeps_selected_image_unresolved_not_revoked(monkeypatch):
    result = make_result()
    attach_evidence(result, uv=[[7., -4.]])
    actual_detector = correction.detect_outliers_nmt
    def detector(u, v, **kw):
        return actual_detector(u, v, **kw) if u[4, 4] == 8 else np.ones(u.shape, bool)
    monkeypatch.setattr(correction, "detect_outliers_nmt", detector)
    out = corrected(result)
    # A candidate without polynomial support restores its input value.
    np.testing.assert_array_equal(out.displacements[4, 4], result.displacements[4, 4])
    assert out.correlation[4, 4] == result.correlation[4, 4]
    assert out.correction_source[4, 4] == 3


@pytest.mark.parametrize("affine", [True, False])
def test_partial_revocation_restores_correlation_without_changing_fitted_fields(affine):
    """Restore the dropped candidate's quality, preserving the existing fit."""
    points = ((2, 2), (6, 6))
    result = make_result(points=points, affine=affine)
    evidence = attach_evidence(result, points, uv=[[.02, -.01], [4., -3.]])
    before = deepcopy(result)
    assert validate_evidence(evidence, result)
    staged = correction._apply_reclassified_image_candidates(
        result, CorrectionParameters(enabled=True))
    # The existing post-image fitting path still consumes the candidate fields.
    fitted = corrected(staged)
    out = corrected(result)
    assert out.correction_source[2, 2] == 1
    assert out.correction_source[6, 6] == 2
    assert out.correlation[2, 2] == evidence["candidate_corr"][0]
    restore = out.correction_source != 1
    np.testing.assert_array_equal(out.correlation[restore], result.correlation[restore])
    assert staged.correlation[6, 6] == evidence["candidate_corr"][1]
    for field in NUMERIC_NAMES:
        if field != "correlation":
            np.testing.assert_array_equal(getattr(out, field), getattr(fitted, field))
        np.testing.assert_array_equal(getattr(result, field), getattr(before, field))
    np.testing.assert_array_equal(out.correction_source, fitted.correction_source)
    for key, value in before.rematch_evidence.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(evidence[key], value)
        else:
            assert evidence[key] == value


def test_current_flags_not_covered_falls_back_whole_field_without_partial_image(caplog):
    result = make_result(points=((2, 2),))
    result.displacements[6, 6] = [.25, 0.]
    result.grid_x[6, 6] += .25
    evidence = attach_evidence(result, points=((2, 2),), detector_threshold=3.)
    assert validate_evidence(evidence, result)
    assert len(evidence["processed_index"]) == 1
    baseline = corrected(replace(result, rematch_evidence=None))
    with caplog.at_level("INFO"):
        out = corrected(result)
    assert_numerically_equal(out, baseline)
    assert out.correction_source is None
    assert sum("do not cover all current" in record.message for record in caplog.records) == 1


def test_current_flags_subset_can_reuse_saved_evidence():
    result = make_result(points=((2, 2), (6, 6)))
    result.displacements[6, 6] = [.25, 0.]
    result.grid_x[6, 6] -= 7.75
    result.grid_y[6, 6] += 5
    attach_evidence(result, points=((2, 2), (6, 6)))
    out = corrected(result, outlier_threshold=3.)
    assert out.correction_source[2, 2] == 1
    assert out.correction_source[6, 6] == 0
    np.testing.assert_array_equal(out.displacements[6, 6], result.displacements[6, 6])


@pytest.mark.parametrize("problem", ["none", "stale", "schema", "shape", "nan", "empty", "legacy1", "legacy2"])
def test_unusable_empty_and_legacy_evidence_use_ordinary_polynomial(problem):
    result = make_result()
    attach_evidence(result)
    if problem == "none": result.rematch_evidence = None
    elif problem == "stale": result.affine_dudx[0, 0] += .001
    elif problem == "schema": result.rematch_evidence["schema"] = 999
    elif problem == "shape": result.rematch_evidence["candidate_uv"] = np.zeros((1, 3))
    elif problem == "nan": result.rematch_evidence["candidate_affine"][0, 0] = np.nan
    elif problem == "empty": attach_evidence(result, ())
    elif problem == "legacy1": result.rematch_evidence["schema"] = 1
    elif problem == "legacy2": result.rematch_evidence["schema"] = 2
    out = corrected(result)
    expected = corrected(replace(result, rematch_evidence=None))
    assert_numerically_equal(out, expected)
    assert out.correction_source is None


def test_disabled_and_all_points_preserve_existing_scope():
    result = make_result()
    attach_evidence(result)
    assert apply_correction_to_result(result, CorrectionParameters(), 5) is result
    expected = corrected(replace(result, rematch_evidence=None), mode=MODE_ALL_POINTS)
    out = corrected(result, mode=MODE_ALL_POINTS)
    assert_numerically_equal(out, expected)
    assert out.correction_source is None


def test_success_mask_distinguishes_unchanged_fit_from_missing_support():
    field = np.zeros((5, 5), dtype=np.float64)
    targets = np.ones(field.shape, dtype=bool)
    np.testing.assert_array_equal(fit_local_polynomial(field, targets), field)
    fitted, success = fit_local_polynomial(field, targets, valid_mask=targets, return_success=True)
    np.testing.assert_array_equal(fitted, field)
    assert success.all()
    retained, success = fit_local_polynomial(field, targets, valid_mask=~targets, return_success=True)
    np.testing.assert_array_equal(retained, field)
    assert not success.any()


def corrected(result, **kwargs):
    return apply_correction_to_result(
        result, CorrectionParameters(enabled=True, **kwargs), step_size=5,
    )


def assert_numerically_equal(actual, expected):
    for name in NUMERIC_NAMES:
        left, right = getattr(actual, name), getattr(expected, name)
        if right is None:
            assert left is None, name
        else:
            np.testing.assert_array_equal(left, right, err_msg=name)
    assert actual.strain_from_affine == expected.strain_from_affine


@pytest.mark.parametrize("mode", ["outliers_only", MODE_ALL_POINTS])
def test_recorrection_preserves_input_measurement_sources_and_legacy_numbers(mode):
    result = make_result(points=((2, 2), (6, 6)))
    source = np.zeros(result.u.shape, dtype=np.uint8)
    source[0, 0] = 1
    source[1, 1] = 2
    result.correction_source = source
    result.correlation[0, 0] = .99
    expected = corrected(replace(result, correction_source=None), mode=mode)
    out = corrected(result, mode=mode)
    assert_numerically_equal(out, expected)
    assert out.rematch_evidence is None
    assert out.correction_source[2, 2] == 2
    assert out.correction_source[6, 6] == 2
    if mode == MODE_ALL_POINTS:
        assert np.all(out.correction_source == 2)
    else:
        assert out.correction_source[0, 0] == 1
        assert out.correction_source[1, 1] == 2
        assert out.correction_source[0, 1] == 0
    np.testing.assert_array_equal(result.correction_source, source)


def test_recorrection_noop_keeps_affine_numbers_and_clears_stale_evidence():
    result = make_result(points=())
    source = np.ones(result.u.shape, dtype=np.uint8)
    result.correction_source = source
    result.rematch_evidence = {"schema": -1}
    out = corrected(result)
    assert_numerically_equal(out, result)
    np.testing.assert_array_equal(out.correction_source, source)
    assert out.rematch_evidence is None


def test_recorrection_without_support_records_unresolved():
    result = make_result(points=())
    result.displacements[:] = np.nan
    result.correction_source = np.ones(result.u.shape, dtype=np.uint8)
    out = corrected(result)
    assert_numerically_equal(out, result)
    assert np.all(out.correction_source == 3)


@pytest.mark.parametrize("schema", [1, 2])
def test_valid_legacy_schemas_are_readable_but_do_not_use_old_image_policy(schema):
    from src.core.correlation_rematch import LEGACY_POLICY_ID
    result = make_result()
    evidence = attach_evidence(result)
    evidence["schema"] = schema
    for key in ("processed_index", "reference_xy", "original_corr", "original_valid"):
        evidence.pop(key)
    metadata = evidence["metadata"]
    metadata["max_points"] = 128
    evidence["score_gain"] = evidence["candidate_corr"] - result.correlation.ravel()[evidence["point_index"]]
    if schema == 1:
        evidence["separated_gap"] = np.full(1, .03, dtype=np.float64)
    else:
        metadata.update(max_candidates=5, proposed_points=1, policy_id=LEGACY_POLICY_ID)
        evidence["candidate_rank"] = evidence["candidate_rank"].astype(np.int32)
        evidence["candidate_slot"] = np.zeros(1, dtype=np.uint8)
        evidence["seed_kind"] = np.ones(1, dtype=np.uint8)
        evidence["seed_uv"] = evidence["candidate_uv"].copy()
    assert validate_evidence(evidence, result)
    expected = corrected(replace(result, rematch_evidence=None))
    out = corrected(result)
    assert_numerically_equal(out, expected)
    assert out.correction_source is None


def test_high_threshold_returns_the_original_object():
    result = make_result()
    attach_evidence(result)
    assert corrected(result, outlier_threshold=1000) is result


def test_isolated_jump_recovers_from_the_real_second_peak(monkeypatch):
    from scipy.ndimage import binary_dilation
    from src.core import correlation_rematch as rematch
    from src.core.dic_engine import DICParameters, OpenCVBackend
    from tests.icgn_candidate_support import (
        make_wrong_peak_pair, wrong_peak_centers, wrong_peak_neighborhood_mask)

    reference = make_wrong_peak_pair(())[0]
    center = wrong_peak_centers(reference)[0]
    reference, current, truth = make_wrong_peak_pair((center,), noise_sigma=.245)
    # Keep the original deterministic pixels; only reduce image and grid extent.
    reference, current = reference[:194, :194].copy(), current[:194, :194].copy()
    params = DICParameters(subset_size=9, step_size=20, search_range=25,
        n_workers=1, subpixel_method="icgn", icgn_interp="bspline5",
        icgn_seed_retry=True, icgn_fallback="nan")
    backend = OpenCVBackend(params)
    actual_prepare = rematch.prepare_rematch_evidence
    captured = {}
    def capture(result, **kwargs):
        captured.update(kwargs)
        return actual_prepare(result, **kwargs)
    try:
        backend.set_reference(reference, (10, 10, 180, 180))
        with monkeypatch.context() as patch:
            patch.setattr(rematch, "prepare_rematch_evidence", capture)
            raw = backend.process_frame(current)
        index = int(np.flatnonzero((backend._poi0 == center).all(axis=1))[0])
        point = np.unravel_index(index, raw.correlation.shape)
        assert point == (4, 4)
        # Inject one erroneous displacement after real DIC. Candidate detection,
        # IC-GN, scoring and correction stay real.
        jumped = deepcopy(raw)
        jumped.rematch_evidence = None
        delta = np.asarray([17., -9.]) - jumped.displacements[point]
        jumped.displacements[point] = (17., -9.)
        jumped.grid_x[point] += delta[0]
        jumped.grid_y[point] += delta[1]
        initial = detect_outliers_nmt(jumped.u, jumped.v)
        # The injected jump is flagged, and nothing outside the support of the
        # pasted false copy. IC-GN matches all 9 x 9 pixels (since 1.18.1), so
        # the right neighbour's subset covers two rows of the copy (one row of
        # the former inner 7 x 7) and is flagged as well.
        shape = raw.correlation.shape
        support = wrong_peak_neighborhood_mask(
            backend._poi0[:, 0].reshape(shape), backend._poi0[:, 1].reshape(shape), (center,))
        neighbour = (point[0], point[1] + 1)
        assert initial[point] and initial[neighbour] and support[neighbour]
        elsewhere = ~support
        elsewhere[point] = False
        assert initial.sum() == 2 and not np.any(initial & elsewhere)
        evidence = actual_prepare(jumped, **captured)
        jumped.rematch_evidence = evidence
        assert rematch.validate_evidence(evidence, jumped)
        rows = np.flatnonzero(evidence["point_index"] == index)
        assert len(rows) == 1
        assert evidence["candidate_rank"][rows[0]] == 2
        cp = CorrectionParameters(enabled=True)
        out = apply_correction_to_result(jumped, cp, 20)
        old = apply_correction_to_result(replace(jumped, rematch_evidence=None), cp, 20)
        assert out.correction_source[point] == 1
        assert np.linalg.norm(out.displacements[point] - truth) <= .1
        good = ~binary_dilation(initial, structure=np.ones((5, 5), bool))
        assert good.sum() == 51
        assert out.displacements[good].dtype == old.displacements[good].dtype
        assert out.displacements[good].tobytes() == old.displacements[good].tobytes()
    finally:
        backend.close()


def test_good_points_keep_legacy_displacements_in_random_smooth_fields():
    from scipy.ndimage import binary_dilation

    rng = np.random.default_rng(20261015)
    total_good = adopted = 0
    for trial in range(600):
        shape = (24, 24)
        yy, xx = np.indices(shape, dtype=np.float64)
        a, b, c = rng.normal(0, .02, 3)
        u = (a * xx + b * yy + c * xx * yy / 24).astype(np.float32)
        v = (b * xx - a * yy).astype(np.float32)
        points = set()
        count = rng.integers(3, 25)
        while len(points) < count:
            point = tuple(int(x) for x in rng.integers(0, 24, 2))
            points.add(point)
            if rng.random() < .3:
                points.add((min(23, point[0] + 1), point[1]))
        for point in sorted(points):
            if rng.random() < .15:
                u[point] = v[point] = np.nan
            else:
                u[point] += rng.choice([-1, 1]) * rng.uniform(3, 12)
                v[point] += rng.choice([-1, 1]) * rng.uniform(0, 8)
        result = make_result(points=(), shape=shape, affine=bool(rng.random() < .5))
        result.displacements[..., 0], result.displacements[..., 1] = u, v
        result.grid_x = 50 + 5 * xx + np.where(np.isfinite(u), u, 0)
        result.grid_y = 50 + 5 * yy + np.where(np.isfinite(v), v, 0)
        for name in AFFINE_NAMES:
            getattr(result, name)[~np.isfinite(u)] = np.nan
        initial = detect_outliers_nmt(u, v)
        flagged = [tuple(int(t) for t in np.unravel_index(i, shape))
                   for i in np.flatnonzero(initial.ravel())]
        assert flagged
        chosen = [point for point in flagged if rng.random() < .7] or flagged[:1]
        uv = []
        for row, col in chosen:
            truth = np.asarray([a * col + b * row + c * col * row / 24,
                                b * col - a * row])
            uv.append(truth + (rng.normal(0, .01, 2) if rng.random() < .6
                               else rng.uniform(-12, 12, 2)))
        evidence = attach_evidence(result, points=tuple(chosen), uv=uv,
            corr=list(rng.uniform(.6, .99, len(chosen))),
            affine=[[0, 0, 0, 0]] * len(chosen))
        evidence["metadata"]["image_shape"] = [1000, 1000]
        assert validate_evidence(evidence, result), trial
        out = corrected(result)
        old = corrected(replace(result, rematch_evidence=None))
        adopted += int(np.any(out.correction_source == 1))
        good = ~binary_dilation(initial, structure=np.ones((5, 5), bool))
        total_good += int(good.sum())
        assert out.displacements[good].dtype == old.displacements[good].dtype
        assert out.displacements[good].tobytes() == old.displacements[good].tobytes(), trial
        if result.strain_from_affine:
            for name in ("exx", "eyy", "exy"):
                assert getattr(out, name)[good].tobytes() == getattr(old, name)[good].tobytes(), trial
    assert total_good > 200000 and adopted > 0
