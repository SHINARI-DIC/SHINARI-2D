"""Fixed reference with each point's previous solution carried over.

The reference image and its templates stay those of the first image; every
later image starts IC-GN from the solution accepted in the image before it.
Images are analytic textures, so the true displacement of every grid point is
known exactly for rotation, stretch and translation.
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest

from src.core import cpu_point_policy as policy
from src.core import dic_engine
from src.core.dic_engine import (
    CARRY_FAILED, CARRY_FROM_START, DICEngine, DICParameters, OpenCVBackend,
)
from src.core.parallel_batch import iter_chunk_results, should_use_parallel
from src.gui.batch_panel import _build_dicproj_preset, dic_parameters_from_preset

SIZE = 200


def _texture(seed=202611071):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, 60)
    radius = rng.uniform(.03, .16, 60)
    frequency = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return frequency, rng.uniform(0, 2 * np.pi, 60), rng.uniform(.4, 1., 60)


def _map(rotation_deg=0.0, stretch=(1.0, 1.0), shift=(0.0, 0.0)):
    """Material point X appears at c + A (X - c) + shift."""
    t = np.radians(rotation_deg)
    rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return rotation @ np.diag(stretch), np.asarray(shift, dtype=np.float64)


def _image(texture, motion):
    frequency, phase, amplitude = texture
    a, shift = motion
    inverse = np.linalg.inv(a)
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    c = (SIZE - 1) / 2.0
    px, py = xx - c - shift[0], yy - c - shift[1]
    x = inverse[0, 0] * px + inverse[0, 1] * py + c
    y = inverse[1, 0] * px + inverse[1, 1] * py + c
    value = np.full(xx.shape, 100.0)
    for f, ph, amp in zip(frequency, phase, amplitude):
        value += 12 * amp * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + ph)
    return value.astype(np.float32)


def _truth(points, motion):
    a, shift = motion
    c = (SIZE - 1) / 2.0
    return (points - c) @ a.T + c + shift - points


def _params(*, carry=True, subpixel="icgn", search=6, step=14, **changes):
    return DICParameters(
        subset_size=31, step_size=step, search_range=search,
        fixed_reference_carryover=carry, subpixel_method=subpixel,
        icgn_interp="bspline5", icgn_fallback="nan", n_workers=1,
        extra={"intensity_mode": "native"}, **changes)


def _run(params, texture, motions, roi):
    engine = DICEngine(params)
    try:
        engine.set_reference_image(_image(texture, _map()), roi)
        points = engine._backend._poi0.astype(np.float64)
        errors, valid = [], []
        for motion in motions:
            result = engine.process_frame(_image(texture, motion))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            ok = np.isfinite(d).all(axis=1)
            valid.append(ok.mean())
            errors.append(np.abs(d[ok] - _truth(points, motion)[ok]).max(initial=0.0))
        return np.asarray(errors), np.asarray(valid), engine.execution_record
    finally:
        engine.close()


ROI = (55, 55, 91, 91)


def test_rotation_beyond_the_fixed_reference_limit_is_tracked():
    texture = _texture()
    motions = [_map(rotation_deg=1.5 * k) for k in range(1, 15)]   # to 21 degrees
    errors, valid, record = _run(_params(), texture, motions, ROI)
    assert valid.min() == 1.0
    assert errors.max() < 0.02
    counts = record["carryover"]
    assert counts["frames"] == len(motions)
    # Only the first image searches; later ones start from the carried warp.
    assert counts["from_search"] == counts["points"] // len(motions)
    assert counts["from_start"] == counts["points"] - counts["from_search"]
    # The ordinary fixed reference loses the same points at large rotation.
    fixed_errors, fixed_valid, _ = _run(
        _params(carry=False, search=6), texture, motions, ROI)
    assert fixed_valid[-1] < 1.0 or fixed_errors[-1] > 0.5


def test_stretch_and_translation_beyond_the_search_range():
    texture = _texture(202611072)
    motions = [_map(stretch=(1 + .012 * k, 1 - .008 * k), shift=(1.6 * k, -.7 * k))
               for k in range(1, 16)]   # 24 px > search 4, 18 % stretch
    errors, valid, _ = _run(_params(search=4), texture, motions, (40, 70, 80, 70))
    assert valid.min() == 1.0
    assert errors.max() < 0.02


def test_parabola_carries_the_position():
    texture = _texture(202611073)
    motions = [_map(shift=(1.3 * k, .45 * k)) for k in range(1, 21)]   # 26 px > search 3
    errors, valid, record = _run(
        _params(subpixel="parabola", search=3), texture, motions, (40, 60, 70, 70))
    assert valid.min() == 1.0
    # The three-point fit's own sub-pixel bias, not drift: the reference stays fixed.
    assert errors.max() < 0.2
    assert record["carryover"]["peak_fit"] == record["carryover"]["points"]


def test_first_image_is_the_ordinary_fixed_reference_result():
    texture = _texture()
    reference = _image(texture, _map())
    current = _image(texture, _map(rotation_deg=2.0, shift=(.4, -.3)))
    results = []
    for carry in (True, False):
        engine = DICEngine(_params(carry=carry, search=8))
        try:
            engine.set_reference_image(reference, ROI)
            results.append(engine.process_frame(current))
        finally:
            engine.close()
    carried, fixed = results
    for name in ("displacements", "correlation", "grid_x", "grid_y", "exx", "eyy", "exy",
                 "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
        np.testing.assert_array_equal(getattr(carried, name), getattr(fixed, name))
    # Carry-over also returns the IC-GN gradients of every accepted point.
    assert carried.affine_dudx is not None
    assert np.isfinite(carried.affine_dudx).all()


def test_a_start_that_leaves_its_neighbours_is_re_solved(monkeypatch):
    texture = _texture()
    motions = [_map(rotation_deg=1.0 * k) for k in (1, 2, 3)]
    engine = DICEngine(_params(step=10))
    original = dic_engine._match_carryover_point
    target = 12
    calls = {"frame": 0}

    def wrong_once(i, context):
        row = original(i, context)
        if calls["frame"] == 2 and i == target and row[1]:
            # Accepted with a high score, 15 px away from the true texture
            # (the review limit is min(step 10, half subset 15) = 10 px).
            return (i, True, True, row[3] + 15.0, row[4], *row[5:9], .97, CARRY_FROM_START)
        return row

    monkeypatch.setattr(dic_engine, "_match_carryover_point", wrong_once)
    try:
        engine.set_reference_image(_image(texture, _map()), ROI)
        points = engine._backend._poi0.astype(np.float64)
        for k, motion in enumerate(motions, start=1):
            calls["frame"] = k
            result = engine.process_frame(_image(texture, motion))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            np.testing.assert_allclose(d, _truth(points, motion), atol=.02)
            if k == 2:
                diag = engine._backend.last_carryover_diagnostics
                assert diag["review_withdrawn"] == 1
                assert diag["review_resolved"] == 1
                assert diag["from_neighbour"] == 1
        assert engine.execution_record["carryover"]["review_withdrawn"] == 1
    finally:
        engine.close()


def test_a_failed_point_restarts_from_a_fresh_neighbour(monkeypatch):
    texture = _texture()
    motions = [_map(rotation_deg=1.5 * k) for k in (1, 2, 3, 4)]
    engine = DICEngine(_params(icgn_seed_retry=False))
    original = dic_engine._match_carryover_point
    target = 7
    state = {"frame": 0}

    def fail_in_frame_two(i, context):
        if state["frame"] == 2 and i == target:
            nan = float("nan")
            return (i, False, True, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
        return original(i, context)

    monkeypatch.setattr(dic_engine, "_match_carryover_point", fail_in_frame_two)
    try:
        backend = engine._backend
        engine.set_reference_image(_image(texture, _map()), ROI)
        points = backend._poi0.astype(np.float64)
        for k, motion in enumerate(motions, start=1):
            state["frame"] = k
            if k == 3:
                init, source, _centres, expected = backend._carryover_initial_guesses()
                assert np.isfinite(expected[target]) and expected[target] > .9
                assert source[target] == 2
                assert np.all(source[np.arange(len(source)) != target] == 1)
            result = engine.process_frame(_image(texture, motion))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            if k == 2:
                assert not np.isfinite(d[target]).any()
                assert backend._carry_age[target] == 1
            else:
                np.testing.assert_allclose(d, _truth(points, motion), atol=.02)
        assert backend._carry_age[target] == 0
        # A new reference forgets every carried solution.
        engine.set_reference_image(_image(texture, _map()), ROI)
        assert np.all(backend._carry_age == -1)
    finally:
        engine.close()


def test_parameters_keep_a_fixed_reference_and_reject_other_strategies():
    both = DICParameters(fixed_reference_carryover=True, update_reference=True,
                         adaptive_reference=True, subpixel_method="icgn")
    assert both.fixed_reference_carryover
    assert not both.update_reference and not both.adaptive_reference
    saved = asdict(both)
    assert DICParameters(**saved) == both
    mudic = DICParameters(method="muDIC", fixed_reference_carryover=True)
    assert not mudic.fixed_reference_carryover
    # Since 1.20.0 progressive reduction runs with it (see
    # tests/test_progressive_carryover.py).
    combined = DICParameters(fixed_reference_carryover=True, subpixel_method="icgn",
                             extra={"progressive_subset": {
                                 "enabled": True, "start_subset_size": 41,
                                 "subset_step": 4, "refine_search_radii": [4]}})
    assert combined.fixed_reference_carryover
    assert combined.extra["progressive_subset"]["enabled"] is True


def test_carry_over_is_not_frame_parallel_and_needs_a_carry_over_provider():
    params = _params()
    assert not should_use_parallel(params, 1000)
    with pytest.raises(ValueError):
        next(iter_chunk_results(np.zeros((64, 64), np.float32), None, params,
                                [np.zeros((64, 64), np.float32)]))

    class _Provider:
        # A stateful provider must also declare supports_carryover
        # (tests/test_gpu_carryover.py runs the GPU route).
        supports_stateful = True
        supports_icgn = True

        def close(self):
            pass

    with pytest.raises(ValueError, match="fixed_reference_carryover"):
        OpenCVBackend(params, zncc_provider=_Provider())
    assert policy.is_cpu_point_candidate(params)
    assert not policy.is_cpu_point_candidate(_params(subpixel="parabola"))


def test_optimizer_baseline_keeps_images_independent():
    from src.core.optimizer_stage12 import stage12_baseline_params

    base = DICParameters(fixed_reference_carryover=True, subpixel_method="icgn")
    params = stage12_baseline_params(base, subset_size=21, step_size=10, search_range=15)
    assert params.fixed_reference_carryover is False
    assert not params.update_reference and not params.adaptive_reference


def test_batch_presets_round_trip_the_option():
    params = dic_parameters_from_preset({
        "method": "TplMatch", "subpixel_method": "icgn",
        "fixed_reference_carryover": True, "search_range": 9})
    assert params.fixed_reference_carryover and params.search_range == 9
    assert not dic_parameters_from_preset({}).fixed_reference_carryover
    preset = _build_dicproj_preset(asdict(params), {"path": "x", "start_frame": 0,
                                                    "end_frame": 1, "step": 1})
    assert preset["fixed_reference_carryover"] is True
    restored = dic_parameters_from_preset(preset)
    assert restored.fixed_reference_carryover


def test_batch_presets_round_trip_the_option_with_progressive_reduction():
    progressive = {"enabled": True, "start_subset_size": 41, "subset_step": 4,
                   "refine_search_radii": [2, 4, 8]}
    params = dic_parameters_from_preset({
        "method": "TplMatch", "subpixel_method": "icgn", "subset_size": 21,
        "search_range": 9, "fixed_reference_carryover": True,
        "progressive_subset": progressive})
    assert params.fixed_reference_carryover
    assert params.extra["progressive_subset"] == progressive
    # The batch saves the progressive mapping from the GUI preset (extra_preset).
    preset = _build_dicproj_preset(asdict(params), {"path": "x", "start_frame": 0,
                                                    "end_frame": 1, "step": 1},
                                   extra_preset={"progressive_subset": progressive})
    assert preset["fixed_reference_carryover"] is True
    assert preset["progressive_subset"] == progressive
    restored = dic_parameters_from_preset(preset)
    assert restored.fixed_reference_carryover
    assert restored.extra["progressive_subset"] == progressive
    assert DICEngine(restored).backend_name == "OpenCV/TplMatch+ProgressiveSubset+Carryover"


@pytest.mark.parametrize("expected, carried_score, searched", [
    (0.997, 0.70, True),            # far below the point and its neighbours
    (0.997, 0.96, False),           # within CARRY_RESEARCH_DROP
    (float("nan"), 0.70, False),    # nothing to compare with
])
def test_a_carried_start_that_lost_correlation_is_searched_again(
        monkeypatch, expected, carried_score, searched):
    texture = _texture()
    motion = _map(shift=(2.3, -1.4))
    engine = DICEngine(_params(search=6))
    try:
        backend = engine._backend
        engine.set_reference_image(_image(texture, _map()), ROI)
        current = _image(texture, motion)
        i = 12
        poi0 = backend._poi0
        truth = _truth(poi0.astype(np.float64), motion)[i]
        curr_f32 = OpenCVBackend._icgn_prepare_frame(current, "bspline5")
        real_refine = OpenCVBackend._icgn_refine
        calls = []

        def refine(precomp, coefficients, x0, y0, p_init, *args):
            calls.append((x0, y0))
            out = real_refine(precomp, coefficients, x0, y0, p_init, *args)
            if len(calls) == 1:
                # The carried start converges somewhere usable but poorly correlated.
                return (*out[:6], carried_score, True)
            return out

        monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
        n = len(poi0)
        init = np.zeros((n, 6))
        init[i, :2] = truth + (.4, -.3)
        context = {
            "poi0": poi0, "ref_arr": backend._ref, "curr": current, "curr_f32": curr_f32,
            "half": 15, "ss": 31, "sr": 6, "H": current.shape[0], "W": current.shape[1],
            "spm": "icgn", "icgn": (20, .01, .5, "bspline5", "nan"), "icgn_pre": None,
            "init_warp": init, "init_source": np.ones(n, np.int8),
            "search_centres": poi0.astype(np.float64) + init[:, :2],
            "expected_score": np.full(n, expected),
        }
        row = dic_engine._match_carryover_point(i, context)
        assert row[1]
        if searched:
            assert row[-1] == dic_engine.CARRY_FROM_SEARCH and len(calls) >= 2
            assert row[9] > carried_score
            np.testing.assert_allclose(row[3:5], truth, atol=.02)
        else:
            assert row[-1] == CARRY_FROM_START and len(calls) == 1
            assert row[9] == carried_score
    finally:
        engine.close()


def test_global_motion_prediction_centres_the_first_search():
    # The first image moves 14 px, beyond the 6 px search around the grid;
    # only the global prediction can centre its search. A speckle image is
    # used because the analytic texture misleads the image tracker.
    import cv2
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.normal(size=(240, 240)).astype(np.float32), (0, 0), 1.6)
    base = (100 + 40 * base / base.std()).astype(np.float32)

    def shifted(dx, dy):
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(base, matrix, (240, 240), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)

    shifts = [(14 + .8 * k, -5 - .3 * k) for k in range(6)]
    for gmc in (False, True):
        engine = DICEngine(_params(search=6, global_motion_comp=gmc))
        try:
            engine.set_reference_image(base, (70, 80, 90, 80))
            for k, shift in enumerate(shifts):
                d = engine.process_frame(shifted(*shift)).displacements.reshape(-1, 2)
                ok = np.isfinite(d).all(axis=1)
                if gmc:
                    assert ok.all()
                    # Includes the cubic interpolation error of the shifted images.
                    np.testing.assert_allclose(d, np.broadcast_to(shift, d.shape), atol=.06)
                else:
                    # Without a carried solution every image is searched around the grid.
                    assert not ok.any()
            if gmc:
                counts = engine.execution_record["carryover"]
                assert counts["from_search"] == counts["points"] // len(shifts)
        finally:
            engine.close()

@pytest.mark.parametrize("better", [True, False])
def test_a_solution_far_from_its_neighbours_is_solved_again_from_them(monkeypatch, better):
    texture = _texture()
    motion = _map(shift=(2.3, -1.4))
    engine = DICEngine(_params(search=6, step=10))
    try:
        backend = engine._backend
        engine.set_reference_image(_image(texture, _map()), ROI)
        current = _image(texture, motion)
        poi0 = backend._poi0
        n = len(poi0)
        rows, cols = backend._grid_shape
        i = (rows // 2) * cols + cols // 2          # an inner point
        truth = _truth(poi0.astype(np.float64), motion)
        warp = np.zeros((n, 6))
        warp[:, :2] = truth
        warp[i, :2] += (2.5, -1.5)                  # settled 2.9 px off
        znc = np.full(n, .996)
        znc[i] = .95
        ok = np.ones(n, dtype=bool)
        kind = np.full(n, CARRY_FROM_START, dtype=np.int8)
        displacements = warp[:, :2].astype(np.float32)
        new_poi = poi0.astype(np.float64) + warp[:, :2]
        scores = znc.copy()
        before = warp.copy()
        if not better:
            # A real discontinuity: the neighbours' prediction correlates worse.
            real = OpenCVBackend._icgn_seed_retry_one

            def worse(*args, **kwargs):
                out = real(*args, **kwargs)
                return None if out is None else (*out[:-1], .90)

            monkeypatch.setattr(OpenCVBackend, "_icgn_seed_retry_one", staticmethod(worse))
        replaced = backend._carryover_neighbour_check(
            curr_f32=OpenCVBackend._icgn_prepare_frame(current, "bspline5"),
            poi0=poi0, icgn_pre=None, half=15, ss=31,
            H=current.shape[0], W=current.shape[1],
            icgn=(20, .01, .5, "bspline5", "nan"), ok=ok, warp=warp, znc=znc,
            kind=kind, displacements=displacements, new_poi=new_poi,
            scores=scores, pool=None)
        others = np.arange(n) != i
        np.testing.assert_array_equal(warp[others], before[others])
        if better:
            assert replaced == 1
            np.testing.assert_allclose(warp[i, :2], truth[i], atol=.02)
            np.testing.assert_allclose(displacements[i], truth[i], atol=.02)
            assert kind[i] == CARRY_FAILED and znc[i] > .95 and scores[i] == znc[i]
        else:
            assert replaced == 0
            np.testing.assert_array_equal(warp[i], before[i])
            assert znc[i] == .95 and kind[i] == CARRY_FROM_START
    finally:
        engine.close()


@pytest.fixture
def process_plan(monkeypatch):
    def select(params, **kwargs):
        return policy.CpuPointPlan(
            "processes", 2, "test_process_route", params.n_workers, 2,
            kwargs["frame_count"], kwargs["point_count"], 0, 0, 0)
    monkeypatch.setattr(policy, "plan_cpu_point_execution", select)


@pytest.mark.slow
def test_point_processes_equal_threads(process_plan):
    texture = _texture()
    motions = [_map(rotation_deg=1.5 * k, shift=(.5 * k, 0)) for k in range(1, 6)]
    params = replace(_params(step=10), n_workers=2)
    expected = DICEngine(replace(params))
    actual = DICEngine(replace(params))
    actual.set_cpu_execution_context(frame_count=20, worker_limit=2)
    try:
        for engine in (expected, actual):
            engine.set_reference_image(_image(texture, _map()), ROI)
        for motion in motions:
            frame = _image(texture, motion)
            left, right = actual.process_frame(frame), expected.process_frame(frame)
            for name in ("displacements", "correlation", "grid_x", "grid_y",
                         "exx", "eyy", "exy", "affine_dudx", "affine_dvdy"):
                np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
            for name in ("_carry_warp", "_carry_score", "_carry_age"):
                np.testing.assert_array_equal(getattr(actual._backend, name),
                                              getattr(expected._backend, name))
        record = actual.execution_record["cpu_point_parallel"]
        assert record["actual_mode"] == "processes"
    finally:
        actual.close()
        expected.close()
