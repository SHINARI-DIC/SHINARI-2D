"""Candidate selection contracts and a controlled wrong-integer-peak image.

Six false copies must be selected without switching, then replaced by the
known translation with switching. Unaffected accepted points keep their exact
stored values. These tests do not establish accuracy for arbitrary images.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core import dic_engine
from src.core.correction import detect_outliers_nmt
from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from tests.icgn_candidate_support import (
    WRONG_PEAK_ROI, make_wrong_peak_pair, wrong_peak_centers,
    wrong_peak_neighborhood_mask,
)


RESULT_FIELDS = (
    "displacements", "correlation", "affine_dudx", "affine_dudy",
    "affine_dvdx", "affine_dvdy", "grid_x", "grid_y",
)


def _params(**overrides):
    options = dict(
        method="TplMatch", subpixel_method="icgn", icgn_interp="bspline5",
        icgn_fallback="nan", icgn_seed_retry=True, subset_size=9,
        step_size=5, search_range=45, n_workers=1,
        extra={"intensity_mode": "native"},
    )
    options.update(overrides)
    return DICParameters(**options)


@pytest.fixture(scope="module")
def wrong_peak_pair():
    reference = make_wrong_peak_pair(())[0]
    centers = wrong_peak_centers(reference)
    reference, current, truth = make_wrong_peak_pair(centers)
    return reference, current, truth, centers


def _run(pair, **overrides):
    reference, current, _truth, centers = pair
    engine = DICEngine(_params(**overrides))
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        original = engine._backend._poi0.copy()
        result = engine.process_frame(current)
        diagnostics = engine.last_icgn_candidate_diagnostics
        indices = [int(np.flatnonzero(np.all(original == c, axis=1))[0])
                   for c in centers]
        return result, diagnostics, indices
    finally:
        engine.close()


def _fail_if_called(*_args, **_kwargs):
    raise AssertionError("candidate switching must not run on this path")


@pytest.fixture(scope="module")
def switched_run(wrong_peak_pair):
    return _run(wrong_peak_pair)


def test_wrong_peak_points_switch_to_the_true_peak(
    monkeypatch, wrong_peak_pair, switched_run,
):
    switched, diagnostics, indices = switched_run
    with monkeypatch.context() as patcher:
        patcher.setattr(dic_engine, "ICGN_CANDIDATE_TRIGGER_DELTA", -1.0)
        unchanged, _base_diagnostics, _ = _run(wrong_peak_pair)
    assert np.all(np.linalg.norm(
        unchanged.displacements.reshape(-1, 2)[indices] - (17, -9),
        axis=1,
    ) < 1.0), "The wrong-peak image pair must produce six wrong peaks when switching is disabled"
    assert np.all(diagnostics["state"].ravel()[indices] == 2), (
        "Candidate switching must replace all six wrong peaks in the wrong-peak image pair"
    )
    error = np.linalg.norm(
        switched.displacements.reshape(-1, 2)[indices] - wrong_peak_pair[2],
        axis=1,
    )
    assert np.all(error < 0.1), error
    assert diagnostics["switched"] >= 6
    assert diagnostics["state"].dtype == np.int8
    assert diagnostics["first_pass_ok"].dtype == np.bool_
    outside_paste = ~wrong_peak_neighborhood_mask(
        switched.ref_x, switched.ref_y, wrong_peak_pair[3],
    )
    retain = (outside_paste & (diagnostics["state"] != 2)
              & diagnostics["first_pass_ok"])
    assert np.count_nonzero(retain) > 0
    for name in RESULT_FIELDS:
        a, b = getattr(switched, name), getattr(unchanged, name)
        assert a is not None and b is not None, name
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert np.array_equal(a[retain], b[retain], equal_nan=True), name
        assert np.array_equal(np.isnan(a[retain]), np.isnan(b[retain])), name


def test_bspline3_never_calls_the_candidate_switch(monkeypatch, wrong_peak_pair):
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_candidate_switch", staticmethod(_fail_if_called),
    )
    _result, diagnostics, _indices = _run(wrong_peak_pair, icgn_interp="bspline3")
    assert diagnostics["switched"] == 0
    assert diagnostics["triggered"] == 0


def test_parabola_and_gaussian_do_not_use_the_detail_pass(monkeypatch, wrong_peak_pair):
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_candidate_switch", staticmethod(_fail_if_called),
    )
    monkeypatch.setattr(
        OpenCVBackend, "_tplmatch_one_icgn_detail", staticmethod(_fail_if_called),
    )
    for method in ("parabola", "gaussian"):
        _result, diagnostics, _indices = _run(wrong_peak_pair, subpixel_method=method)
        assert diagnostics is None


def _rule_call(monkeypatch, *, second=0.94, third=None,
               first_zncc=0.97, second_z=0.995, third_z=0.0,
               second_xy=(60, 45), accepted=True, response_dtype=np.float32):
    response = np.full((91, 91), 0.1, dtype=response_dtype)
    response[45, 45] = 0.95
    response[second_xy[1], second_xy[0]] = second
    if third is not None:
        response[20, 45] = third
    scores = {
        (second_xy[0] + 4, second_xy[1] + 4): second_z,
        (49, 24): third_z,
    }
    called = []

    def refine(_precomp, _current, x0, y0, *_args):
        called.append((x0, y0))
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                scores.get((x0, y0), 0.0), accepted)

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    maximum = cv2.minMaxLoc(response)[1]
    outcome = OpenCVBackend._icgn_candidate_switch(
        response, (45, 45), maximum, 0, 0, 4, 200, 200,
        (False,) * 4, None, None, (20, 0.01, 0.5, "bspline5", "nan"),
        first_zncc,
    )
    return outcome, called


@pytest.mark.parametrize("case,kwargs,state,center", [
    ("a", dict(second=0.93, second_z=0.99), 2, (64, 49)),
    ("b", dict(second=0.9299), 0, None),
    ("c", dict(second_z=0.9899), 1, None),
    ("d", dict(second_z=0.9905, first_zncc=0.9860), 1, None),
    ("e", dict(second_z=0.9905, first_zncc=0.9850), 2, (64, 49)),
    ("f", dict(third=0.935, second_z=0.992, third_z=0.995), 2, (49, 24)),
])
def test_switch_rules_at_the_thresholds(monkeypatch, case, kwargs, state, center):
    (actual_state, switched), _called = _rule_call(monkeypatch, **kwargs)
    assert actual_state == state, case
    if center is None:
        assert switched is None
    else:
        assert switched[:2] == center


@pytest.mark.parametrize("relative_to_bound,expected_state", [(-1, 0), (0, 2), (1, 2)])
def test_trigger_includes_exact_bound_and_excludes_its_predecessor(
    monkeypatch, relative_to_bound, expected_state,
):
    # Production responses are float32. This separate comparison-contract
    # probe uses float64 so the stored candidate can equal the Python-float
    # bound exactly; decimal float32 values 0.95 and 0.93 cannot do that.
    bound = 0.95 - dic_engine.ICGN_CANDIDATE_TRIGGER_DELTA
    second = bound if relative_to_bound == 0 else float(np.nextafter(
        bound, -np.inf if relative_to_bound < 0 else np.inf,
    ))
    (state, switched), _called = _rule_call(
        monkeypatch, second=second, response_dtype=np.float64,
    )
    assert state == expected_state
    assert (switched is not None) == (expected_state == 2)


def test_switch_ignores_candidates_on_the_search_boundary(monkeypatch):
    (state, switched), called = _rule_call(
        monkeypatch, second_xy=(0, 45), third=0.93, third_z=0.995,
    )
    assert state == 2 and switched[:2] == (49, 24)
    assert (4.0, 49.0) not in called


def test_switch_keeps_rank1_when_no_candidate_is_accepted(monkeypatch):
    (state, switched), called = _rule_call(monkeypatch, accepted=False)
    assert called
    assert state == 1 and switched is None


def test_rejected_rank1_is_not_filled_from_candidates(monkeypatch, wrong_peak_pair):
    cx, cy = wrong_peak_pair[3][0]
    original = OpenCVBackend._icgn_refine
    rejected_calls = []

    def reject_wrong_copy(precomp, current, x0, y0, *args):
        result = original(precomp, current, x0, y0, *args)
        if x0 == cx + 17 and y0 == cy - 9:
            rejected_calls.append((x0, y0))
            return (*result[:6], 0.4, True)
        return result

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(reject_wrong_copy))
    original_retry = OpenCVBackend._icgn_seed_retry_one

    def no_retry_for_rejected_point(i, tpx, tpy, *args, **kwargs):
        if tpx == cx and tpy == cy:
            return None
        return original_retry(i, tpx, tpy, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_icgn_seed_retry_one",
                        staticmethod(no_retry_for_rejected_point))
    result, diagnostics, indices = _run(wrong_peak_pair)
    assert rejected_calls, "the deliberately rejected rank 1 must be exercised"
    index = indices[0]
    assert not diagnostics["first_pass_ok"].ravel()[index]
    assert diagnostics["state"].ravel()[index] == 0
    # With the separate neighbour retry disabled only for this point, a
    # rejected rank 1 must remain missing; another peak must not fill it.
    assert np.isnan(result.displacements.reshape(-1, 2)[index]).all()
    assert result.correlation.ravel()[index] == 0.0
    for name in ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
        assert np.isnan(getattr(result, name).ravel()[index]), name


def test_detail_tuple_keeps_ten_elements_and_state_array(wrong_peak_pair):
    reference, current, _truth, centers = wrong_peak_pair
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        backend = engine._backend
        grid = backend._poi0
        index = int(np.flatnonzero(np.all(grid == centers[0], axis=1))[0])
        prepared = backend.prepare_matching_frame(current)
        coefficients = backend._icgn_prepare_frame(prepared, "bspline5")
        state = np.full(len(grid), -1, dtype=np.int8)
        detail = backend._tplmatch_one_icgn_detail(
            index, *grid[index], backend._ref, prepared, 4, 9, 45,
            *prepared.shape, coefficients, (20, 0.01, 0.5, "bspline5", "nan"),
            None, state,
        )
        assert len(detail) == 10
        assert isinstance(detail[3], np.float64)
        assert isinstance(detail[4], np.float64)
        assert state[index] in (0, 1, 2)
        assert np.count_nonzero(state != -1) == 1
    finally:
        engine.close()


def test_diagnostics_reset_between_frames(wrong_peak_pair):
    reference, current, _truth, _centers = wrong_peak_pair
    engine = DICEngine(_params())
    try:
        assert engine.last_icgn_candidate_diagnostics is None
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        engine.process_frame(current)
        first = engine.last_icgn_candidate_diagnostics
        assert first["switched"] >= 6
        engine.process_frame(reference)
        second = engine.last_icgn_candidate_diagnostics
        assert second["switched"] == 0
        assert first is not second
        assert first["switched"] >= 6
    finally:
        engine.close()


def test_rematch_evidence_does_not_flag_switched_points(switched_run):
    result, diagnostics, indices = switched_run
    assert result.rematch_evidence is not None
    assert np.all(diagnostics["state"].ravel()[indices] == 2)
    outliers = detect_outliers_nmt(
        result.u, result.v, threshold=2.0, epsilon=0.1,
    )
    assert not np.any(outliers.ravel()[indices])


def test_candidate_switches_never_worsen_the_known_truth(
    monkeypatch, wrong_peak_pair, switched_run,
):
    # Removing either acceptance guard can cause extra wrong switches away
    # from the six deliberate false copies; check unaffected points too.
    switched_result, diagnostics, _indices = switched_run
    with monkeypatch.context() as patcher:
        patcher.setattr(dic_engine, "ICGN_CANDIDATE_TRIGGER_DELTA", -1.0)
        unchanged, _base_diagnostics, _ = _run(wrong_peak_pair)
    truth = np.asarray(wrong_peak_pair[2])
    error_on = np.linalg.norm(switched_result.displacements - truth, axis=-1)
    error_off = np.linalg.norm(unchanged.displacements - truth, axis=-1)
    switched = diagnostics["state"] == 2
    assert np.count_nonzero(switched) >= 6
    paste = wrong_peak_neighborhood_mask(
        switched_result.ref_x, switched_result.ref_y, wrong_peak_pair[3],
    )
    worse = switched & ~(error_on <= error_off + 1e-9)
    assert not worse.any(), list(zip(
        switched_result.ref_x[worse], switched_result.ref_y[worse],
        error_off[worse], error_on[worse],
    ))
    outside_bad = switched & ~paste & (error_on >= 0.1)
    assert not outside_bad.any(), list(zip(
        switched_result.ref_x[outside_bad], switched_result.ref_y[outside_bad],
        error_on[outside_bad],
    ))


def test_diagnostics_are_cleared_before_a_frame_preparation_error(monkeypatch, wrong_peak_pair):
    reference, current, _truth, _centers = wrong_peak_pair
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        engine.process_frame(current)
        previous = engine.last_icgn_candidate_diagnostics
        assert previous["switched"] >= 6

        def fail_preparation(_image):
            raise RuntimeError("deliberate frame preparation failure")

        monkeypatch.setattr(engine._backend, "prepare_matching_frame", fail_preparation)
        with pytest.raises(RuntimeError, match="deliberate frame preparation failure"):
            engine.process_frame(current)
        assert engine.last_icgn_candidate_diagnostics is None
        assert previous["switched"] >= 6
    finally:
        engine.close()
