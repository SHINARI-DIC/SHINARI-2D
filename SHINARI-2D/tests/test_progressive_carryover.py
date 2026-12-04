"""Progressive subset reduction together with the incremental initial guess.

With both on, every image runs the carry-over steps around the
progressive chain (large subset to the target subset), which is centred on
each point's predicted position. IC-GN (since 1.23.0) runs the chain for
every point first, with templates warped by the start's gradients, and its
final IC-GN is the point's value (tests/test_progressive_chain_first.py).
Parabola and Gaussian keep the order of 1.20.0: a point without a start or
whose search fails runs the chain. Analytic images give the true displacement
of every grid point (tests/carryover_progressive_support.py).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.core import cpu_point_policy as policy
from src.core import dic_engine
from src.core import progressive_dic
from src.core.dic_engine import (
    CARRY_FAILED, CARRY_FROM_PROGRESSIVE, CARRY_PROGRESSIVE_FALLBACK_FIT, DICEngine,
    DICParameters, OpenCVBackend,
)
from src.core.parallel_batch import iter_chunk_results, should_use_parallel
from src.core.progressive_dic import (
    match_progressive_point, match_seeded_subset, validate_progressive_parameters,
)
from tests.carryover_progressive_support import (
    analytic_image, analytic_texture, analytic_truth, motion, occlude,
    periodic_image, speckle, translate,
)

ROI = (55, 55, 91, 91)
CHAIN = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
         "refine_search_radii": [2, 4, 6]}
RESULT_FIELDS = ("displacements", "correlation", "exx", "eyy", "exy", "grid_x",
                 "grid_y", "inplane_jacobian", "affine_dudx", "affine_dudy",
                 "affine_dvdx", "affine_dvdy")
CARRY_STATE = ("_carry_warp", "_carry_score", "_carry_age")


def _params(*, carry=True, progressive=True, subpixel="icgn", search=6, step=14,
            subset=21, chain=None, fallback="nan", **changes):
    extra = {"intensity_mode": "native"}
    if progressive:
        extra["progressive_subset"] = dict(chain or CHAIN)
    return DICParameters(
        subset_size=subset, step_size=step, search_range=search,
        fixed_reference_carryover=carry, subpixel_method=subpixel,
        icgn_interp="bspline5", icgn_fallback=fallback, n_workers=1,
        extra=extra, **changes)


def _run(params, texture, motions, roi=ROI):
    """Results, maximum errors (px) and valid-point fractions per image."""
    engine = DICEngine(params)
    try:
        engine.set_reference_image(analytic_image(texture, motion()), roi)
        points = engine._backend._poi0.astype(np.float64)
        results, errors, valid = [], [], []
        for mapping in motions:
            result = engine.process_frame(analytic_image(texture, mapping))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            ok = np.isfinite(d).all(axis=1)
            results.append(result)
            valid.append(ok.mean())
            errors.append(np.abs(d[ok] - analytic_truth(points, mapping)[ok]).max(initial=0.0))
        return results, np.asarray(errors), np.asarray(valid), engine.execution_record
    finally:
        engine.close()


def _bits(value):
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


def _assert_same_results(left, right, fields=RESULT_FIELDS):
    for name in fields:
        a, b = getattr(left, name), getattr(right, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert _bits(a) == _bits(b), name


def _assert_same_row(left, right):
    assert len(left) == len(right) == 11
    assert left[:3] == right[:3] and left[10] == right[10]
    assert _bits(np.asarray(left[3:10], dtype=np.float64)) == _bits(
        np.asarray(right[3:10], dtype=np.float64))


def _context(backend, current, mapping, *, i=None, offset=(0.0, 0.0),
             expected=float("nan"), source=1):
    """A _match_carryover_point context whose starts are the true displacement."""
    params = backend.params
    poi0 = backend._poi0
    n = len(poi0)
    rows, cols = backend._grid_shape
    i = (rows // 2) * cols + cols // 2 if i is None else i
    truth = analytic_truth(poi0.astype(np.float64), mapping)
    init = np.zeros((n, 6))
    if source:
        init[:, :2] = truth
        init[i, :2] += offset
    context = {
        "poi0": poi0, "ref_arr": backend._ref, "curr": current,
        "curr_f32": OpenCVBackend._icgn_prepare_frame(current, params.icgn_interp),
        "half": params.subset_size // 2, "ss": params.subset_size,
        "sr": params.search_range, "H": current.shape[0], "W": current.shape[1],
        "spm": params.subpixel_method,
        "icgn": (int(params.icgn_max_iter), float(params.icgn_conv_tol),
                 float(params.icgn_reject_zncc), str(params.icgn_interp),
                 str(params.icgn_fallback)),
        "icgn_pre": None, "init_warp": init,
        "init_source": np.full(n, source, np.int8),
        "search_centres": poi0.astype(np.float64) + init[:, :2],
        "expected_score": np.full(n, expected),
        "progressive": (
            tuple(backend._progressive_config.subset_sequence(params.subset_size)),
            tuple(backend._progressive_config.refine_search_radii)),
    }
    return context, i, truth[i]


def test_validation_accepts_the_combination_and_keeps_the_other_limits():
    params = _params()
    assert params.fixed_reference_carryover
    config = validate_progressive_parameters(params)
    assert config.enabled and config.subset_sequence(21) == (33, 29, 25, 21)
    with pytest.raises(ValueError, match="global_motion_comp must be disabled"):
        _params(global_motion_comp=True)
    with pytest.raises(ValueError, match="strain_source must be grid"):
        _params(strain_source="icgn_affine")
    # The carry-over keeps the reference fixed and takes precedence.
    both = _params(update_reference=True, adaptive_reference=True)
    assert both.fixed_reference_carryover
    assert not both.update_reference and not both.adaptive_reference
    engine = DICEngine(both)            # revalidated at construction
    engine.close()


@pytest.mark.parametrize("subpixel", ["icgn", "parabola"])
def test_first_image_equals_progressive_alone(subpixel):
    texture = analytic_texture(202611071)
    first = [motion(rotation_deg=2.0, shift=(.4, -.3))]
    (combined,), _e, _v, record = _run(_params(subpixel=subpixel), texture, first)
    (alone,), _e2, _v2, _r2 = _run(_params(carry=False, subpixel=subpixel), texture, first)
    mixed, single = combined.progressive_diagnostics, alone.progressive_diagnostics
    # Preconditions: what the combination deliberately changes did not occur.
    assert record["carryover"]["review_withdrawn"] == 0
    assert record["carryover"]["neighbour_check_replaced"] == 0
    assert single["single_pass_fallback_count"] == 0
    if subpixel == "icgn":
        assert single["icgn_refinement_success_count"] == single["icgn_refinement_attempt_count"]
    for name in ("correlation", "grid_x", "grid_y", "progressive_subset_size"):
        assert _bits(getattr(combined, name)) == _bits(getattr(alone, name)), name
    # Progressive reduction alone subtracts the float32 grid point from a
    # Python float centre, which NumPy 2 rounds to float32 first; the carry-over
    # writes the float64 difference. They differ by up to one float32 step of
    # the absolute coordinate.
    difference = np.abs(combined.displacements.astype(np.float64)
                        - alone.displacements.astype(np.float64))
    assert np.isfinite(difference).all()
    assert difference.max() <= np.spacing(np.float32(200))
    assert mixed["progressive_attempt_count"] == mixed["point_count"] == single["point_count"]
    assert mixed["carryover_start_count"] == 0
    for key in single:
        assert mixed[key] == single[key], key
    assert record["carryover"]["from_progressive"] == mixed["point_count"]


def test_later_images_run_the_chain_and_agree_with_the_carryover_alone():
    # IC-GN runs the chain for every point in every image. Where IC-GN from
    # the carried start finds the right solution, the chain's final IC-GN
    # finds the same one within the IC-GN tolerance.
    texture = analytic_texture(202611071)
    motions = [motion(rotation_deg=1.5 * k) for k in range(1, 6)]
    mixed, _errors, _valid, record = _run(_params(), texture, motions)
    single, *_ = _run(_params(progressive=False), texture, motions)
    for left, right in zip(mixed, single):
        diagnostics = left.progressive_diagnostics
        assert diagnostics["progressive_attempt_count"] == diagnostics["point_count"]
        assert diagnostics["carryover_start_count"] == 0
        assert np.all(left.progressive_subset_size == 21)
        assert right.progressive_subset_size is None
        np.testing.assert_allclose(left.displacements, right.displacements, atol=2e-3, rtol=0)
    assert record["carryover"]["from_start"] == 0
    assert record["carryover"]["from_progressive"] == record["carryover"]["points"]


@pytest.mark.parametrize("case", ["rotation", "stretch"])
def test_rotation_and_stretch_are_tracked_unlike_progressive_alone(case):
    if case == "rotation":
        texture = analytic_texture(202611071)
        motions = [motion(rotation_deg=1.5 * k) for k in range(1, 15)]   # to 21 degrees
        roi = ROI
    else:
        texture = analytic_texture(202611072)
        # 24 px and 18 % stretch, beyond the 6 px search around the grid.
        motions = [motion(stretch=(1 + .012 * k, 1 - .008 * k), shift=(1.6 * k, -.7 * k))
                   for k in range(1, 16)]
        roi = (40, 70, 80, 70)
    _r, errors, valid, record = _run(_params(), texture, motions, roi)
    assert valid.min() == 1.0
    assert errors.max() < 0.02
    assert record["carryover"]["failed"] == 0
    _r, alone_errors, alone_valid, _rec = _run(_params(carry=False), texture, motions, roi)
    assert alone_valid[-1] < 1.0 or alone_errors[-1] > 0.5


def test_periodic_texture_first_image_has_fewer_false_matches():
    # An 8 px lattice over a weak texture: the 13 px target subset often picks
    # a neighbouring cell, the 33 px first stage does not.
    shifts = [(1.3 + .9 * k, -.7 + .4 * k) for k in range(5)]
    chain = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
             "refine_search_radii": [2, 4, 8]}

    def false_matches(params):
        engine = DICEngine(params)
        try:
            engine.set_reference_image(periodic_image((0.0, 0.0), seed=1), (40, 40, 120, 120))
            counts = []
            for k, shift in enumerate(shifts):
                result = engine.process_frame(periodic_image(shift, seed=100 + k))
                d = result.displacements.reshape(-1, 2).astype(np.float64)
                error = np.where(np.isfinite(d).all(axis=1),
                                 np.abs(d - np.asarray(shift)).max(axis=1), np.inf)
                counts.append(int(np.count_nonzero(error > 1.0)))
            return np.asarray(counts), len(d)
        finally:
            engine.close()

    carried, n = false_matches(_params(progressive=False, subset=13, search=14, step=10))
    combined, _n = false_matches(_params(subset=13, search=14, step=10, chain=chain))
    assert carried[0] >= .1 * n              # precondition of the comparison
    assert combined[0] < carried[0] / 5
    assert combined.sum() < carried.sum()


def _no_start(i, context, precomp):
    raise AssertionError("the carried start is not solved where the chain runs")


def test_every_image_runs_the_chain_around_the_prediction(monkeypatch):
    # IC-GN: every point runs the chain in every image, centred on its own
    # previous solution, and the carried start alone is never solved.
    texture = analytic_texture(202611071)
    motions = [motion(rotation_deg=1.5 * k) for k in (1, 2)]
    state = {"frame": 0}
    calls = []
    real_chain = dic_engine.match_progressive_point

    def recording(*args, **kwargs):
        calls.append((state["frame"], tuple(args[2]), kwargs["predicted_displacement_xy"]))
        return real_chain(*args, **kwargs)

    monkeypatch.setattr(dic_engine, "match_progressive_point", recording)
    monkeypatch.setattr(dic_engine, "_carryover_start", _no_start)
    engine = DICEngine(_params())
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        points = backend._poi0.astype(np.float64)
        state["frame"] = 1
        engine.process_frame(analytic_image(texture, motions[0]))
        first = [call for call in calls if call[0] == 1]
        assert len(first) == len(points)
        assert all(prediction is None for *_rest, prediction in first)
        previous = [tuple(float(value) for value in backend._carry_warp[i, :2])
                    for i in range(len(points))]
        state["frame"] = 2
        result = engine.process_frame(analytic_image(texture, motions[1]))
        second = [call for call in calls if call[0] == 2]
        assert second == [(2, tuple(float(v) for v in point), previous[i])
                          for i, point in enumerate(points)]
        d = result.displacements.reshape(-1, 2).astype(np.float64)
        np.testing.assert_allclose(d, analytic_truth(points, motions[1]), atol=.02)
        diagnostics = result.progressive_diagnostics
        assert diagnostics["progressive_attempt_count"] == len(points)
        assert diagnostics["carryover_start_count"] == 0
    finally:
        engine.close()


@pytest.mark.parametrize("expected", [0.997, float("nan")])
def test_the_chain_refinement_is_the_value_without_the_carried_start(monkeypatch, expected):
    # 1.20.0 solved the carried start first and kept it unless its
    # correlation dropped. Since 1.23.0 the chain runs first and its single
    # IC-GN refinement is the point's value, whatever the expected score.
    texture = analytic_texture(202611071)
    mapping = motion(shift=(2.3, -1.4))
    engine = DICEngine(_params())
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        context, i, truth = _context(backend, analytic_image(texture, mapping), mapping,
                                     offset=(.4, -.3), expected=expected)
        real_refine = OpenCVBackend._icgn_refine
        calls = []

        def refine(precomp, coefficients, x0, y0, p_init, *args, **kwargs):
            calls.append((x0, y0))
            return real_refine(precomp, coefficients, x0, y0, p_init, *args, **kwargs)

        monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
        monkeypatch.setattr(dic_engine, "_carryover_start", _no_start)
        row, outcome = dic_engine._match_progressive_carryover_point(i, context)
        assert outcome is not None and outcome.icgn_accepted
        assert outcome.match.success and outcome.match.selected_subset_size == 21
        assert row[1] and row[-1] == CARRY_FROM_PROGRESSIVE
        assert calls == [tuple(float(v) for v in context["poi0"][i])]
        np.testing.assert_allclose(row[3:5], truth, atol=.02)
    finally:
        engine.close()


def test_capture_origin_is_the_rounded_prediction(monkeypatch):
    reference = speckle(128, 128, seed=31)
    current = translate(reference, 7.6, -3.4)
    common = dict(subset_sequence=(33, 29, 25, 21), refine_search_radii=(2, 4),
                  subpixel_method="parabola", subpixel_offset=OpenCVBackend._subpixel_offset)
    real = progressive_dic.match_seeded_subset
    seen = []

    def recording(*args, **kwargs):
        seen.append((tuple(args[3]), kwargs["search_radius"],
                     tuple(kwargs.get("capture_origin_xy", (0, 0)))))
        return real(*args, **kwargs)

    monkeypatch.setattr(progressive_dic, "match_seeded_subset", recording)
    predicted = match_progressive_point(reference, current, (64.0, 64.0), capture_radius=4,
                                        predicted_displacement_xy=(7.6, -3.4), **common)
    assert predicted.success, predicted.status
    # round(64 + 7.6) - 64 = 8 and round(64 - 3.4) - 64 = -3, for every stage.
    assert seen[0] == ((7.6, -3.4), 4, (8, -3))
    assert {origin for *_rest, origin in seen} == {(8, -3)}
    np.testing.assert_allclose(predicted.displacement_xy, (7.6, -3.4), atol=.3)
    # The same 4 px capture range around the grid point cannot reach 7.6 px
    # (it fails or keeps another texture match within 4 px).
    around_grid = match_progressive_point(reference, current, (64.0, 64.0),
                                          capture_radius=4, **common)
    assert (around_grid.displacement_xy is None
            or max(abs(value) for value in around_grid.displacement_xy) <= 4 + 1e-6)
    monkeypatch.setattr(progressive_dic, "match_seeded_subset", real)

    single = dict(subset_size=21, search_radius=2, capture_radius=4,
                  subpixel_method="parabola", subpixel_offset=OpenCVBackend._subpixel_offset)
    inside = match_seeded_subset(reference, current, (64.0, 64.0), (7.6, -3.4),
                                 capture_origin_xy=(8, -3), **single)
    assert inside.success
    # A stage 3 px from the origin with radius 2 reaches 5 px > capture 4.
    outside = match_seeded_subset(reference, current, (64.0, 64.0), (11.0, -3.0),
                                  capture_origin_xy=(8, -3), **single)
    assert outside.status == "local_search_exceeds_capture_bounds"
    assert match_seeded_subset(reference, current, (64.0, 64.0), (7.6, -3.4),
                               **single).status == "local_search_exceeds_capture_bounds"

    small = translate(reference, 1.3, -.6)
    assert match_progressive_point(reference, small, (64.0, 64.0), capture_radius=6, **common) \
        == match_progressive_point(reference, small, (64.0, 64.0), capture_radius=6,
                                   predicted_displacement_xy=(0.0, 0.0), **common)
    for bad in ((float("nan"), 0.0), (0.0, float("inf"))):
        assert match_progressive_point(reference, small, (64.0, 64.0), capture_radius=6,
                                       predicted_displacement_xy=bad,
                                       **common).status == "nonfinite_prediction"


def test_final_icgn_starts_from_the_carried_gradients(monkeypatch):
    texture = analytic_texture(202611071)
    motions = [motion(rotation_deg=1.5 * k, stretch=(1 + .004 * k, 1 - .003 * k)) for k in (1, 2)]
    target = 14
    state = {"frame": 0, "inside": False}
    warps, refines = [], []
    real_warp = OpenCVBackend._progressive_icgn_refine_warp
    real_refine = OpenCVBackend._icgn_refine

    def warp(tpx, tpy, ref, curr_f32, size, seed, icgn, precomp=None, gradient_init=None):
        state["inside"] = True
        try:
            out = real_warp(tpx, tpy, ref, curr_f32, size, seed, icgn, precomp,
                            gradient_init=gradient_init)
        finally:
            state["inside"] = False
        warps.append((state["frame"], (tpx, tpy), gradient_init, out))
        return out

    def refine(precomp, coefficients, x0, y0, p_init, *args):
        if state["inside"]:
            refines.append((state["frame"], x0, y0, tuple(p_init)))
        return real_refine(precomp, coefficients, x0, y0, p_init, *args)

    monkeypatch.setattr(OpenCVBackend, "_progressive_icgn_refine_warp", staticmethod(warp))
    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    engine = DICEngine(_params())
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        points = backend._poi0.astype(np.float64)
        grid = {(float(x), float(y)) for x, y in points}
        state["frame"] = 1
        engine.process_frame(analytic_image(texture, motions[0]))
        # Without a start, the refinement starts from zero gradients at the grid point.
        assert [w[2] for w in warps] == [None] * len(points)
        assert all((x0, y0) in grid and p[1:3] == (0.0, 0.0) and p[4:6] == (0.0, 0.0)
                   for _f, x0, y0, p in refines)
        init, source, _centres, _expected = backend._carryover_initial_guesses()
        assert (source == 1).all()
        gradients = tuple(float(value) for value in init[target, 2:6])
        # A fresh point starts from the median over its fresh neighbours.
        assert gradients != tuple(float(value) for value in backend._carry_warp[target, 2:6])
        state["frame"] = 2
        engine.process_frame(analytic_image(texture, motions[1]))
        # Every point refines its chain from its own start's gradients.
        second = [w for w in warps if w[0] == 2]
        assert [w[1] for w in second] == [tuple(float(v) for v in p) for p in points]
        assert [w[2] for w in second] == [tuple(float(v) for v in init[i, 2:6])
                                          for i in range(len(points))]
        _frame, centre, used, out = second[target]
        assert centre == tuple(float(v) for v in points[target]) and used == gradients
        (call,) = [r for r in refines if r[0] == 2 and (r[1], r[2]) == centre]
        assert (call[3][1], call[3][2], call[3][4], call[3][5]) == gradients
        # The six refined values are carried to the next image.
        assert out is not None
        assert _bits(backend._carry_warp[target]) == _bits(np.asarray(out[:6], dtype=np.float64))
        assert backend._carry_score[target] == out[6]
    finally:
        engine.close()


@pytest.mark.parametrize("fallback", ["nan", "parabola"])
def test_rejected_final_icgn_follows_icgn_fallback(monkeypatch, fallback):
    texture = analytic_texture(202611071)
    mapping = motion(rotation_deg=1.5)
    target = 14
    real_warp = OpenCVBackend._progressive_icgn_refine_warp
    rejected = {}

    def reject_one(tpx, tpy, *args, **kwargs):
        if (tpx, tpy) == rejected.get("centre"):
            return None
        return real_warp(tpx, tpy, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_progressive_icgn_refine_warp", staticmethod(reject_one))
    # Without the neighbour-seeded retry the rejected point keeps its own outcome.
    engine = DICEngine(_params(fallback=fallback, icgn_seed_retry=False))
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        points = backend._poi0.astype(np.float64)
        n = len(points)
        rejected["centre"] = tuple(float(v) for v in points[target])
        result = engine.process_frame(analytic_image(texture, mapping))
        d = result.displacements.reshape(-1, 2).astype(np.float64)
        sizes = result.progressive_subset_size.reshape(-1)
        diagnostics = result.progressive_diagnostics
        assert diagnostics["icgn_refinement_attempt_count"] == n
        assert diagnostics["icgn_refinement_success_count"] == n - 1
        others = np.arange(n) != target
        assert np.isfinite(d[others]).all()
        if fallback == "nan":
            assert not np.isfinite(d[target]).any()
            assert diagnostics["icgn_refinement_retained_count"] == 0
            assert sizes[target] == 0
            assert engine.execution_record["carryover"]["failed"] == 1
        else:
            # The parabola peak fit of the last stage, as progressive reduction keeps.
            np.testing.assert_allclose(d[target], analytic_truth(points, mapping)[target], atol=.2)
            assert diagnostics["icgn_refinement_retained_count"] == 1
            assert sizes[target] == 21
            assert engine.execution_record["carryover"]["from_progressive"] == n
            assert backend._carry_age[target] == 0
            np.testing.assert_array_equal(backend._carry_warp[target, 2:6], 0.0)
            context, i, _truth = _context(backend, analytic_image(texture, mapping), mapping,
                                          i=target, source=0)
            row, outcome = dic_engine._match_progressive_carryover_point(i, context)
            assert row[1] and row[-1] == CARRY_PROGRESSIVE_FALLBACK_FIT
            assert outcome.retained and not outcome.icgn_accepted

        # With a start, a rejected refinement follows icgn_fallback as well;
        # the carried start is not solved in its place. The fallback row
        # carries the start's gradients, as the carry-over's fallback does.
        current = analytic_image(texture, mapping)
        context, i, truth = _context(backend, current, mapping, i=target,
                                     offset=(.4, -.3), expected=.997)
        a = mapping[0]
        start_gradients = (float(a[0, 0] - 1.0), float(a[0, 1]), float(a[1, 0]),
                           float(a[1, 1] - 1.0))
        context["init_warp"][i, 2:6] = start_gradients
        monkeypatch.setattr(dic_engine, "_carryover_start", _no_start)
        row, outcome = dic_engine._match_progressive_carryover_point(i, context)
        assert outcome.icgn_attempted and not outcome.icgn_accepted
        if fallback == "nan":
            assert row[:3] == (i, False, True) and row[-1] == CARRY_FAILED
            assert not outcome.retained
        else:
            assert row[1] and row[-1] == CARRY_PROGRESSIVE_FALLBACK_FIT and outcome.retained
            assert row[5:9] == start_gradients
            np.testing.assert_allclose(row[3:5], truth, atol=.2)
    finally:
        engine.close()


def test_first_stage_failure_uses_the_carryover_search():
    texture = analytic_texture(202611071)
    mapping = motion(rotation_deg=1.5, shift=(.6, -.4))
    engine = DICEngine(_params(step=30))
    try:
        backend = engine._backend
        # No ROI: the first grid row and column lie 10 px from the image edge,
        # where the 33 px first stage and its 6 px search do not fit.
        engine.set_reference_image(analytic_image(texture, motion()), None)
        current = analytic_image(texture, mapping)
        rows, cols = backend._grid_shape
        edge = [i for i in range(rows * cols) if i < cols or i % cols == 0]
        for source in (0, 1):
            context, _i, _truth = _context(backend, current, mapping, i=0, source=source,
                                           offset=(.3, -.2))
            for i in edge:
                row, outcome = dic_engine._match_progressive_carryover_point(i, context)
                # Every point runs the chain first, with or without a start.
                assert outcome is not None
                assert outcome.match.status == "subset_33:full_search_domain_outside_image"
                assert not outcome.icgn_attempted
                _assert_same_row(row, dic_engine._match_carryover_point(i, context))
        result = engine.process_frame(current)
        diagnostics = result.progressive_diagnostics
        assert diagnostics["single_pass_fallback_count"] == len(edge)
        assert diagnostics["fallback_reasons"] == {
            "subset_33:full_search_domain_outside_image": len(edge)}
        d = result.displacements.reshape(-1, 2).astype(np.float64)
        valid = np.isfinite(d).all(axis=1)
        assert diagnostics["single_pass_fallback_success_count"] == int(valid[edge].sum()) > 0
        assert (diagnostics["single_pass_fallback_failure_count"]
                == len(edge) - diagnostics["single_pass_fallback_success_count"])
        truth = analytic_truth(backend._poi0.astype(np.float64), mapping)
        np.testing.assert_allclose(d[valid], truth[valid], atol=.02)
    finally:
        engine.close()
    # Points near the top edge move out of the image; the same points fail
    # without progressive reduction.
    (alone,), *_rest = _run(_params(progressive=False, step=30), texture, [mapping], None)
    alone_valid = np.isfinite(alone.displacements.reshape(-1, 2)).all(axis=1)
    np.testing.assert_array_equal(valid, alone_valid)


def test_subset_size_record_follows_the_final_value(monkeypatch):
    texture = analytic_texture(202611071)
    mapping = motion(rotation_deg=1.5)
    # 6 x 6 grid: A stops at 25, B jumps 12 px (withdrawn, re-solved from its
    # neighbours), C settles 2.9 px off (the neighbour check replaces it), D fails.
    a, b, c, d_point = 7, 10, 25, 28
    centres = {}
    real_chain = dic_engine.match_progressive_point
    real_warp = OpenCVBackend._progressive_icgn_refine_warp
    real_search = dic_engine._carryover_search

    def chain(ref, curr, centre, **kwargs):
        match = real_chain(ref, curr, centre, **kwargs)
        if tuple(centre) == centres[a]:
            return replace(match, success=False, status="subset_21:synthetic_stop",
                           selected_subset_size=25, completed_subsets=(33, 29, 25))
        if tuple(centre) == centres[d_point]:
            return progressive_dic.ProgressivePointMatch(False, "subset_33:synthetic_failure")
        return match

    def warp(tpx, tpy, *args, **kwargs):
        out = real_warp(tpx, tpy, *args, **kwargs)
        if (tpx, tpy) == centres[b]:
            return (out[0] + 12.0, *out[1:6], .99)
        if (tpx, tpy) == centres[c]:
            return (out[0] + 2.5, out[1] - 1.5, *out[2:6], .95)
        return out

    def search(i, context, precomp, carried, gradients):
        if i == d_point:
            nan = float("nan")
            return (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
        return real_search(i, context, precomp, carried, gradients)

    monkeypatch.setattr(dic_engine, "match_progressive_point", chain)
    monkeypatch.setattr(OpenCVBackend, "_progressive_icgn_refine_warp", staticmethod(warp))
    monkeypatch.setattr(dic_engine, "_carryover_search", search)
    engine = DICEngine(_params(step=14))
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        points = backend._poi0.astype(np.float64)
        centres.update({i: tuple(float(v) for v in points[i]) for i in (a, b, c, d_point)})
        result = engine.process_frame(analytic_image(texture, mapping))
        sizes = result.progressive_subset_size.reshape(-1)
        expected = np.full(len(points), 21, dtype=np.uint32)
        expected[a], expected[d_point] = 25, 0
        np.testing.assert_array_equal(sizes, expected)
        displacement = result.displacements.reshape(-1, 2).astype(np.float64)
        truth = analytic_truth(points, mapping)
        valid = np.arange(len(points)) != d_point
        np.testing.assert_allclose(displacement[valid], truth[valid], atol=.02)
        carry = engine.execution_record["carryover"]
        assert carry["review_withdrawn"] == 1 and carry["review_resolved"] == 1
        assert carry["neighbour_check_replaced"] == 1
        assert carry["from_progressive"] == len(points) - 3
        diagnostics = result.progressive_diagnostics
        assert diagnostics["intermediate_subset_return_count"] == 1
        assert diagnostics["single_pass_fallback_count"] == 1
        assert diagnostics["single_pass_fallback_failure_count"] == 1
        assert diagnostics["fallback_reasons"] == {"subset_33:synthetic_failure": 1}
    finally:
        engine.close()


@pytest.mark.parametrize("subpixel", ["icgn", "parabola"])
def test_intermediate_size_solution_is_carried_to_the_next_images(monkeypatch, subpixel):
    # The first image moves 12.6 px. Around the grid point, the radius-4 window
    # of the second stage leaves the 15 px capture range, so every point keeps
    # its 33 px solution, larger than the 15 px target. The next image starts
    # from that solution: with IC-GN every point runs the chain around its
    # carried displacement and reaches the target; with the parabola fit the
    # search runs at the target size, and a point whose search is refused runs
    # the chain around the carried displacement and reaches the target.
    reference = speckle(160, 160, seed=59)
    shifts = [(12.6, -3.3), (13.4, -2.9), (14.1, -2.6)]
    chain = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
             "refine_search_radii": [4, 8, 12]}
    params = _params(subpixel=subpixel, subset=15, step=9, search=15, chain=chain)
    target = 27                     # an inner point of the 8 x 8 grid
    state = {"frame": 0}
    predictions = {}
    real_chain = dic_engine.match_progressive_point
    real_fit = dic_engine._carryover_peak_fit

    def recording(*args, **kwargs):
        if state["frame"] == 2:
            predictions[tuple(args[2])] = kwargs["predicted_displacement_xy"]
        return real_chain(*args, **kwargs)

    def refuse_fit(i, context):                         # parabola
        if state["frame"] == 2 and i == target:
            nan = float("nan")
            return (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
        return real_fit(i, context)

    monkeypatch.setattr(dic_engine, "match_progressive_point", recording)
    monkeypatch.setattr(dic_engine, "_carryover_peak_fit", refuse_fit)
    engine = DICEngine(params)
    try:
        backend = engine._backend
        engine.set_reference_image(reference, (40, 40, 80, 80))
        n = len(backend._poi0)
        assert n == 64
        target_centre = tuple(float(v) for v in backend._poi0[target])
        tolerance = .05 if subpixel == "icgn" else .2
        history = []
        carried = None
        for k, shift in enumerate(shifts, start=1):
            state["frame"] = k
            if k == 2:
                carried = tuple(float(value) for value in backend._carry_warp[target, :2])
            result = engine.process_frame(translate(reference, *shift))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            np.testing.assert_allclose(d, np.broadcast_to(shift, d.shape), atol=tolerance)
            if k == 1:
                # Every point carries its 33 px solution to the next image.
                assert np.all(backend._carry_age == 0)
                np.testing.assert_allclose(backend._carry_warp[:, :2], d, atol=1e-4)
            diagnostics = result.progressive_diagnostics
            history.append((
                sorted(set(result.progressive_subset_size.reshape(-1).tolist())),
                diagnostics["intermediate_subset_return_count"],
                diagnostics["target_subset_success_count"],
                diagnostics["progressive_attempt_count"],
                diagnostics["carryover_start_count"],
                backend.last_carryover_diagnostics["from_progressive"]))
    finally:
        engine.close()
    # (selected sizes, intermediate returns, target successes, chain runs,
    #  points without a chain, final values from the chain) for each image.
    if subpixel == "icgn":
        assert history == [
            ([33], n, 0, n, 0, n),
            ([15], 0, n, n, 0, n),
            ([15], 0, n, n, 0, n),
        ]
        assert len(predictions) == n
    else:
        assert history == [
            ([33], n, 0, n, 0, n),
            ([15], 0, 1, 1, n - 1, 1),
            ([15], 0, 0, 0, n, 0),
        ]
        assert list(predictions) == [target_centre]
    # The target's chain was centred on its carried 33 px solution.
    assert predictions[target_centre] == carried


def test_peak_fit_uses_the_chain_only_for_the_first_image_and_failed_searches(monkeypatch):
    texture = analytic_texture(202611073)
    motions = [motion(shift=(1.3 * k, .45 * k)) for k in range(1, 6)]
    frames = [analytic_image(texture, mapping) for mapping in motions]
    reference = analytic_image(texture, motion())
    roi = (40, 60, 70, 70)
    chain = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
             "refine_search_radii": [2, 3]}
    params = _params(subpixel="parabola", search=3, chain=chain)
    alone, combined = DICEngine(_params(subpixel="parabola", search=3, progressive=False)), \
        DICEngine(params)
    try:
        for engine in (alone, combined):
            engine.set_reference_image(reference, roi)
        first = combined.process_frame(frames[0])
        alone.process_frame(frames[0])
        n = first.progressive_diagnostics["point_count"]
        assert first.progressive_diagnostics["progressive_attempt_count"] == n
        for name in CARRY_STATE:
            setattr(combined._backend, name, getattr(alone._backend, name).copy())
        for frame in frames[1:3]:
            left, right = combined.process_frame(frame), alone.process_frame(frame)
            _assert_same_results(left, right)
            assert left.progressive_diagnostics["progressive_attempt_count"] == 0
    finally:
        alone.close()
        combined.close()

    # One point whose search ends on the window boundary runs the chain.
    target = 5
    real = OpenCVBackend._tplmatch_one
    state = {"frame": 0}

    def boundary_once(i, *args, **kwargs):
        if state["frame"] == 3 and i == target:
            nan = float("nan")
            return (i, nan, nan, nan, nan, nan)
        return real(i, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_tplmatch_one", staticmethod(boundary_once))
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, roi)
        points = engine._backend._poi0.astype(np.float64)
        for k, frame in enumerate(frames, start=1):
            state["frame"] = k
            result = engine.process_frame(frame)
            attempts = result.progressive_diagnostics["progressive_attempt_count"]
            assert attempts == (n if k == 1 else 1 if k == 3 else 0)
            if k == 3:
                d = result.displacements.reshape(-1, 2).astype(np.float64)
                np.testing.assert_allclose(d[target], analytic_truth(points, motions[2])[target],
                                           atol=.2)
                assert result.progressive_subset_size.reshape(-1)[target] == 21
        assert engine.execution_record["carryover"]["from_progressive"] == n + 1
    finally:
        engine.close()


def test_threads_and_serial_match():
    texture = analytic_texture(202611093)
    motions = [motion(rotation_deg=1.5 * k, shift=(.4 * k, -.2 * k)) for k in range(1, 5)]
    frames = [analytic_image(texture, mapping) for mapping in motions]
    frames[2] = occlude(frames[2], 202611094)    # later starts fail and run the chain
    reference = analytic_image(texture, motion())
    outputs = []
    for workers in (1, 4):
        engine = DICEngine(replace(_params(), n_workers=workers))
        try:
            engine.set_reference_image(reference, ROI)
            outputs.append([engine.process_frame(frame) for frame in frames])
            assert engine._backend._n_workers == workers
        finally:
            engine.close()
    serial, threaded = outputs
    assert any(r.progressive_diagnostics["progressive_attempt_count"] for r in serial[1:])
    for left, right in zip(serial, threaded):
        _assert_same_results(left, right)
        assert _bits(left.progressive_subset_size) == _bits(right.progressive_subset_size)
        assert left.progressive_diagnostics == right.progressive_diagnostics


def test_no_frame_or_point_processes():
    params = _params()
    assert not should_use_parallel(params, 1000)
    with pytest.raises(ValueError):
        next(iter_chunk_results(np.zeros((64, 64), np.float32), None, params,
                                [np.zeros((64, 64), np.float32)]))
    plan = policy.plan_cpu_point_execution(params, frame_count=20, point_count=400,
                                           image_shape=(200, 200))
    assert plan.mode == "threads" and plan.reason == "progressive_not_covered"


@pytest.mark.slow
def test_forced_point_processes_do_not_receive_the_chain(monkeypatch):
    def select(params, **kwargs):
        return policy.CpuPointPlan(
            "processes", 2, "test_process_route", params.n_workers, 2,
            kwargs["frame_count"], kwargs["point_count"], 0, 0, 0)

    monkeypatch.setattr(policy, "plan_cpu_point_execution", select)
    texture = analytic_texture(202611071)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k, shift=(.5 * k, 0)))
              for k in range(1, 4)]
    params = replace(_params(step=10), n_workers=2)
    expected, actual = DICEngine(replace(params)), DICEngine(replace(params))
    actual.set_cpu_execution_context(frame_count=20, worker_limit=2)
    try:
        for engine in (expected, actual):
            engine.set_reference_image(analytic_image(texture, motion()), ROI)
        for frame in frames:
            left, right = actual.process_frame(frame), expected.process_frame(frame)
            _assert_same_results(left, right)
            assert _bits(left.progressive_subset_size) == _bits(right.progressive_subset_size)
        record = actual.execution_record["cpu_point_parallel"]
        assert record["completed_frames"] == 0
    finally:
        actual.close()
        expected.close()


def test_provenance_names_both_features():
    texture = analytic_texture(202611093)
    motions = [motion(rotation_deg=1.5 * k) for k in range(1, 5)]
    frames = [analytic_image(texture, mapping) for mapping in motions]
    frames[2] = occlude(frames[2], 202611094)
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(analytic_image(texture, motion()), ROI)
        assert engine.backend_name == "OpenCV/TplMatch+ProgressiveSubset+Carryover"
        for frame in frames:
            result = engine.process_frame(frame)
            assert result.backend == "OpenCV/TplMatch+ProgressiveSubset+Carryover"
            diagnostics = result.progressive_diagnostics
            assert (diagnostics["carryover_start_count"]
                    + diagnostics["progressive_attempt_count"] == diagnostics["point_count"])
            assert (diagnostics["progressive_success_count"]
                    + diagnostics["single_pass_fallback_count"]
                    == diagnostics["progressive_attempt_count"])
            assert engine.last_progressive_diagnostics == diagnostics
            assert result.progressive_subset_size is not None
        record = engine.execution_record["carryover"]
        assert record["frames"] == len(frames)
        accepted = (record["from_start"] + record["from_search"] + record["peak_fit"]
                    + record["from_neighbour"] + record["from_progressive"])
        assert accepted + record["failed"] == record["points"]
        assert record["from_progressive"] >= diagnostics["point_count"]
    finally:
        engine.close()
    # Either feature alone keeps its name and records no combined counts.
    for params, name in ((_params(progressive=False), "OpenCV/TplMatch"),
                         (_params(carry=False), "OpenCV/TplMatch+ProgressiveSubset")):
        single = DICEngine(params)
        try:
            single.set_reference_image(analytic_image(texture, motion()), ROI)
            result = single.process_frame(frames[0])
            assert result.backend == name
            assert "from_progressive" not in single.execution_record.get("carryover", {})
            assert "progressive_attempt_count" not in (result.progressive_diagnostics or {})
        finally:
            single.close()
