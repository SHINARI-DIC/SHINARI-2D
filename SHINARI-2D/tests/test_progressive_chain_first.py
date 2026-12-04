"""Progressive reduction with the incremental initial guess and IC-GN (1.23.0).

With both on and IC-GN, every point runs the progressive chain around its
predicted position in every image, before anything else. At every stage of a
point with a start, the reference template is warped by the start's first
derivatives (du/dx, du/dy, dv/dx, dv/dy): template pixel d holds the reference
value at centre + A^-1 d with A = I + grad u
(progressive_dic.warped_reference_template). The selected subset is refined
once by IC-GN from the chain's displacement and the start's gradients, and
that refinement is the point's value. A point whose first, largest subset
fails uses the carry-over procedure alone. The parabola and Gaussian peak fits
keep the order of 1.20.0 (tests/test_progressive_carryover.py,
tests/test_progressive_carryover_peak_baseline.py). Analytic images give the
true displacement (tests/carryover_progressive_support.py).
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core import dic_engine
from src.core.dic_engine import (
    CARRY_FROM_PROGRESSIVE, DICEngine, DICParameters, OpenCVBackend,
)
from src.core.progressive_dic import (
    ProgressiveSubsetConfig, match_progressive_point, match_seeded_subset,
    template_warp_inverse, warped_reference_template,
)
from tests.carryover_progressive_support import (
    ANALYTIC_SIZE, analytic_image, analytic_texture, analytic_truth, motion, occlude,
    periodic_image, speckle,
)

RESULT_FIELDS = ("displacements", "correlation", "exx", "eyy", "exy", "grid_x",
                 "grid_y", "inplane_jacobian", "affine_dudx", "affine_dudy",
                 "affine_dvdx", "affine_dvdy", "progressive_subset_size")
CARRY_STATE = ("_carry_warp", "_carry_score", "_carry_age")
SEQUENCE_9 = (33, 29, 25, 21, 17, 13, 9)
TEXTURE_SEED = 202611112
ROI = (60, 60, 81, 81)


def _params(*, subpixel="icgn", subset=13, search=10, step=10, radii=(4, 8, 10),
            workers=1, progressive=True, **changes):
    extra = {"intensity_mode": "native"}
    if progressive:
        extra["progressive_subset"] = {"enabled": True, "start_subset_size": 33,
                                       "subset_step": 4, "refine_search_radii": list(radii)}
    return DICParameters(
        subset_size=subset, step_size=step, search_range=search,
        fixed_reference_carryover=True, subpixel_method=subpixel,
        icgn_interp="bspline5", icgn_fallback="nan", n_workers=workers,
        extra=extra, **changes)


def _gradient(a):
    """(du/dx, du/dy, dv/dx, dv/dy) of the linear part ``a`` of a mapping."""
    a = np.asarray(a, dtype=np.float64)
    return (float(a[0, 0] - 1.0), float(a[0, 1]), float(a[1, 0]), float(a[1, 1] - 1.0))


def _bits(value):
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


def _assert_same_results(left, right):
    for name in RESULT_FIELDS:
        a, b = getattr(left, name), getattr(right, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert _bits(a) == _bits(b), name
    assert left.progressive_diagnostics == right.progressive_diagnostics


def _zncc(target, template):
    return float(cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED)[0, 0])


def _rotating(frames=6, step=5.0):
    """Reference and images turning ``step`` degrees per image about the centre."""
    texture = analytic_texture(TEXTURE_SEED)
    motions = [motion(rotation_deg=step * k) for k in range(1, frames + 1)]
    return (analytic_image(texture, motion()), motions,
            [analytic_image(texture, mapping) for mapping in motions])


def _key(point):
    return tuple(float(value) for value in point)


def test_the_order_is_not_a_setting():
    # The prototypes chose the order with progressive_subset.carryover_order.
    # The product has one order per subpixel method and refuses the key.
    with pytest.raises(ValueError, match="unknown progressive_subset keys: carryover_order"):
        ProgressiveSubsetConfig.from_value({"enabled": True, "carryover_order": "chain_first_warp"})
    with pytest.raises(ValueError, match="carryover_order"):
        DICParameters(subset_size=13, search_range=10, fixed_reference_carryover=True,
                      extra={"progressive_subset": {"enabled": True,
                                                    "carryover_order": "carry_first"}})
    assert "carryover_order" not in ProgressiveSubsetConfig.from_value(
        {"enabled": True}).to_extra_value()


def test_warped_template_is_the_reference_seen_through_the_start_warp():
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    # At A = I (or a warp far below OpenCV's 1/32 px sampling step) the warp
    # reproduces the plain subset bit for bit.
    for ss in (33, 9):
        h = ss // 2
        plain = reference[100 - h:101 + h, 100 - h:101 + h]
        for inverse in (((1.0, 0.0), (0.0, 1.0)), template_warp_inverse((1e-12, 0.0, 0.0, 1e-12))):
            warped = warped_reference_template(reference, (100, 100), ss, inverse)
            assert warped.dtype == np.float32 and warped.shape == (ss, ss)
            assert warped.tobytes() == np.ascontiguousarray(plain).tobytes()
    # Zero, non-finite and orientation-reversing gradients do not warp.
    assert template_warp_inverse((0.0, 0.0, 0.0, 0.0)) is None
    assert template_warp_inverse((float("nan"), 0.0, 0.0, 0.0)) is None
    assert template_warp_inverse((-1.0, 0.0, 0.0, 0.0)) is None       # det A = 0
    assert template_warp_inverse((-0.5, 0.0, 0.0, -1.5)) is None      # det A < 0
    with pytest.raises(ValueError):
        template_warp_inverse((0.1, 0.0, 0.0))
    inverse = template_warp_inverse((0.1, 0.2, -0.3, 0.05))
    np.testing.assert_allclose(np.asarray(inverse) @ np.array([[1.1, 0.2], [-0.3, 1.05]]),
                               np.eye(2), atol=1e-12)
    # The plain 33 px subset at x = 20 fits; turned by 30 degrees it does not.
    turned = template_warp_inverse(_gradient(motion(rotation_deg=30.0)[0]))
    assert warped_reference_template(reference, (20, 100), 33, turned) is None

    # Under a 30 degree rotation the warped template matches the current
    # subset at the true position, while the plain 33 px one no longer does.
    rotation = motion(rotation_deg=30.0)[0]
    centre = (ANALYTIC_SIZE - 1) / 2.0
    for x, y in ((84, 92), (110, 105), (95, 120)):
        p = centre + rotation @ (np.array([x, y], dtype=np.float64) - centre)
        shift = np.round(p) - p                     # the true position on a whole pixel
        current = analytic_image(texture, motion(rotation_deg=30.0, shift=tuple(shift)))
        tx, ty = (int(v) for v in np.round(p))
        for ss in (33, 9):
            h = ss // 2
            target = current[ty - h:ty + h + 1, tx - h:tx + h + 1]
            plain = np.ascontiguousarray(reference[y - h:y + h + 1, x - h:x + h + 1])
            assert _zncc(target, warped_reference_template(reference, (x, y), ss, turned)) > .999
            if ss == 33:
                assert _zncc(target, plain) < .2, (x, y)


@pytest.mark.parametrize("a", [
    motion(rotation_deg=20.0, stretch=(1.15, 0.90))[0],
    motion(rotation_deg=-12.0, stretch=(0.88, 1.12))[0],
    np.array([[1.06, 0.15], [-0.08, 0.95]]),
], ids=["turn_stretch", "turn_back_stretch", "shear"])
def test_stretch_and_shear_warp_the_template_and_expose_a_swapped_order(a):
    # A rotation alone has du/dx = dv/dy and A^-1 = A^T, so it cannot tell a
    # swapped diagonal or a transposed matrix from the right warp. With
    # unequal stretch or shear the right gradients give the current subset
    # (ZNCC above 0.999), while the gradients in another order and the wrong
    # matrices (A, A^T, A^-T) leave it (below 0.99), as does the plain subset.
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    gradient = _gradient(a)
    ux, uy, vx, vy = gradient
    assert ux != vy and uy != vx
    inverse = template_warp_inverse(gradient)
    np.testing.assert_allclose(np.asarray(inverse) @ a, np.eye(2), atol=1e-12)
    wrong = {
        "transposed": template_warp_inverse((ux, vx, uy, vy)),
        "swapped_diagonal": template_warp_inverse((vy, uy, vx, ux)),
        "A": tuple(map(tuple, a)),
        "A_transposed": tuple(map(tuple, a.T)),
        "inverse_transposed": tuple(map(tuple, np.linalg.inv(a).T)),
    }
    assert all(value is not None for value in wrong.values())
    centre = (ANALYTIC_SIZE - 1) / 2.0
    for x, y in ((84, 92), (110, 105), (95, 120)):
        p = centre + a @ (np.array([x, y], dtype=np.float64) - centre)
        current = analytic_image(texture, (a, np.round(p) - p))
        tx, ty = (int(v) for v in np.round(p))
        for ss in (33, 9):
            h = ss // 2
            target = current[ty - h:ty + h + 1, tx - h:tx + h + 1]
            assert _zncc(target, warped_reference_template(reference, (x, y), ss, inverse)) \
                > .999, (x, y, ss)
        target = current[ty - 16:ty + 17, tx - 16:tx + 17]
        for name, matrix in wrong.items():
            template = warped_reference_template(reference, (x, y), 33, matrix)
            assert _zncc(target, template) < .99, (name, x, y)
        plain = np.ascontiguousarray(reference[y - 16:y + 17, x - 16:x + 17])
        assert _zncc(target, plain) < .99, (x, y)


@pytest.mark.parametrize("angle", [25.0, 35.0])
def test_warped_chain_stays_on_the_true_peak_where_the_plain_chain_takes_another(angle):
    # The start is the previous image's solution, 1.5 degrees behind: its
    # displacement centres the capture range and its gradients warp the
    # templates. The translation-only chain reaches 9 px on another peak at
    # many points; the warped chain reaches 9 px next to the truth at all.
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    current = analytic_image(texture, motion(rotation_deg=angle))
    xs = np.arange(70.0, 131.0, 6.0)
    points = np.array([(x, y) for y in xs for x in xs])
    truth = analytic_truth(points, motion(rotation_deg=angle))
    previous = motion(rotation_deg=angle - 1.5)
    predicted = analytic_truth(points, previous)
    gradient = _gradient(previous[0])
    common = dict(subset_sequence=SEQUENCE_9, capture_radius=10, refine_search_radii=(4, 8, 10),
                  subpixel_method="parabola", subpixel_offset=OpenCVBackend._subpixel_offset)
    other_peak = 0
    for k, (x, y) in enumerate(points):
        start = tuple(float(v) for v in predicted[k])
        plain = match_progressive_point(reference, current, (x, y),
                                        predicted_displacement_xy=start, **common)
        warped = match_progressive_point(reference, current, (x, y),
                                         predicted_displacement_xy=start,
                                         template_gradient=gradient, **common)
        assert warped.success and warped.selected_subset_size == 9, (k, warped.status)
        assert np.hypot(*(np.asarray(warped.displacement_xy) - truth[k])) < .8, k
        if plain.success and np.hypot(*(np.asarray(plain.displacement_xy) - truth[k])) > 1.0:
            other_peak += 1
    assert other_peak >= 10


@pytest.mark.parametrize("square", [17, 19])
def test_flat_reference_stage_fails_before_the_warp(square):
    # A saturated square (255) fills the reference subset of the 17 px stage.
    # Interpolating a constant leaves float32 rounding noise, so the warped
    # 17 px template is not flat to the 1e-12 threshold, and correlating it
    # took a random peak as the 17 px result. Flatness is judged on the plain
    # subset before the warp: that stage fails as flat, and the chain keeps
    # the 33 px stage next to the truth, as the unwarped chain does.
    gradient = (0.002, 0.01, -0.01, 0.002)
    inverse = template_warp_inverse(gradient)
    common = dict(capture_radius=10, subpixel_method="parabola",
                  subpixel_offset=OpenCVBackend._subpixel_offset)
    chain = dict(subset_sequence=(65, 33, 17), refine_search_radii=(4, 8, 10),
                 predicted_displacement_xy=(2.0, 1.0), **common)
    h = square // 2
    for seed in range(6):
        reference = speckle(128, 128, seed=300 + seed)
        reference[64 - h:65 + h, 64 - h:65 + h] = 255
        current = np.roll(reference, (1, 2), axis=(0, 1))     # moved by (2, 1) px
        warped = warped_reference_template(reference, (64, 64), 17, inverse)
        assert float(np.std(warped, dtype=np.float64)) > 1e-12, seed
        single = match_seeded_subset(reference, current, (64, 64), (2.0, 1.0), subset_size=17,
                                     search_radius=4, capture_origin_xy=(2, 1),
                                     template_gradient=gradient, **common)
        assert not single.success and single.status == "reference_subset_is_flat", seed
        for template in ({}, {"template_gradient": gradient}):
            match = match_progressive_point(reference, current, (64, 64), **chain, **template)
            assert match.status == "subset_17:reference_subset_is_flat", (seed, template)
            assert match.selected_subset_size == 33 and match.completed_subsets == (65, 33), \
                (seed, template)
            assert np.hypot(match.displacement_xy[0] - 2.0,
                            match.displacement_xy[1] - 1.0) < .1, (seed, template)


def test_zero_gradients_give_the_unwarped_chain(monkeypatch):
    # The chain functions: zero gradients and a warp below the sampling step
    # return exactly the unwarped result.
    texture = analytic_texture(TEXTURE_SEED)
    reference = analytic_image(texture, motion())
    current = analytic_image(texture, motion(rotation_deg=8.0, shift=(1.4, -.6)))
    common = dict(capture_radius=10, subpixel_method="parabola",
                  subpixel_offset=OpenCVBackend._subpixel_offset)
    for point in ((80.0, 90.0), (100.0, 100.0), (118.0, 84.0)):
        single = match_seeded_subset(reference, current, point, (1.0, -1.0), subset_size=21,
                                     search_radius=6, **common)
        assert single.success
        assert match_seeded_subset(reference, current, point, (1.0, -1.0), subset_size=21,
                                   search_radius=6, template_gradient=(0.0, 0.0, 0.0, 0.0),
                                   **common) == single
        chain = match_progressive_point(reference, current, point, subset_sequence=SEQUENCE_9,
                                        refine_search_radii=(4, 8, 10),
                                        predicted_displacement_xy=(1.0, -1.0), **common)
        assert chain.success
        for gradient in ((0.0, 0.0, 0.0, 0.0), (1e-12, 0.0, 0.0, 1e-12)):
            assert match_progressive_point(
                reference, current, point, subset_sequence=SEQUENCE_9,
                refine_search_radii=(4, 8, 10), predicted_displacement_xy=(1.0, -1.0),
                template_gradient=gradient, **common) == chain

    # The engine: with the start gradients set to zero, the combined path
    # passes them and matches the run whose chain drops them, bit for bit.
    real_guesses = OpenCVBackend._carryover_initial_guesses

    def flat_guesses(self, global_centres=None):
        init, source, centres, expected = real_guesses(self, global_centres)
        init = init.copy()
        init[:, 2:6] = 0.0
        return init, source, centres, expected

    real_chain = dic_engine.match_progressive_point
    passed = []

    def recording(ref, curr, centre, **kwargs):
        if "template_gradient" in kwargs:
            passed.append(kwargs["template_gradient"])
        return real_chain(ref, curr, centre, **kwargs)

    def unwarped(ref, curr, centre, **kwargs):
        kwargs.pop("template_gradient", None)
        return real_chain(ref, curr, centre, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_carryover_initial_guesses", flat_guesses)
    reference, _motions, frames = _rotating(frames=4)

    def run(chain):
        monkeypatch.setattr(dic_engine, "match_progressive_point", chain)
        engine = DICEngine(_params())
        try:
            engine.set_reference_image(reference, ROI)
            results, counts = [], []
            for frame in frames:
                results.append(engine.process_frame(frame))
                counts.append(dict(engine._backend.last_carryover_diagnostics))
            return results, counts, [getattr(engine._backend, name).copy() for name in CARRY_STATE]
        finally:
            engine.close()

    warped = run(recording)
    assert passed and set(passed) == {(0.0, 0.0, 0.0, 0.0)}
    plain = run(unwarped)
    for left, right in zip(plain[0], warped[0]):
        _assert_same_results(left, right)
    assert plain[1] == warped[1]
    for left, right in zip(plain[2], warped[2]):
        assert _bits(left) == _bits(right)


def test_every_point_runs_the_warped_chain_around_its_prediction(monkeypatch):
    texture = analytic_texture(202611071)
    motions = [motion(rotation_deg=.5 * k, shift=(.6 * k, -.4 * k)) for k in (1, 2, 3)]
    state = {"frame": 0}
    chains, fallbacks, starts, refines = [], [], [], []
    real_chain = dic_engine.match_progressive_point
    real_fallback = dic_engine._match_carryover_point
    real_start = dic_engine._carryover_start
    real_refine = OpenCVBackend._progressive_icgn_refine_warp

    def chain(ref, curr, centre, **kwargs):
        match = real_chain(ref, curr, centre, **kwargs)
        chains.append((state["frame"], _key(centre), kwargs["predicted_displacement_xy"],
                       kwargs.get("template_gradient"), match.status))
        return match

    def fallback(i, context):
        fallbacks.append((state["frame"], i))
        return real_fallback(i, context)

    def start(i, context, precomp):
        starts.append((state["frame"], i))
        return real_start(i, context, precomp)

    def refine(tpx, tpy, *args, gradient_init=None, **kwargs):
        refines.append((state["frame"], (tpx, tpy), gradient_init))
        return real_refine(tpx, tpy, *args, gradient_init=gradient_init, **kwargs)

    monkeypatch.setattr(dic_engine, "match_progressive_point", chain)
    monkeypatch.setattr(dic_engine, "_match_carryover_point", fallback)
    monkeypatch.setattr(dic_engine, "_carryover_start", start)
    monkeypatch.setattr(OpenCVBackend, "_progressive_icgn_refine_warp", staticmethod(refine))
    # No ROI: the first grid row and column lie 10 px from the image edge,
    # where the 33 px first stage does not fit.
    engine = DICEngine(_params(subset=21, search=6, step=30, radii=(2, 4, 6)))
    try:
        backend = engine._backend
        engine.set_reference_image(analytic_image(texture, motion()), None)
        points = backend._poi0.astype(np.float64)
        n = len(points)
        grid = [_key(p) for p in points]
        for frame, mapping in enumerate(motions, start=1):
            init, source, _centres, _expected = backend._carryover_initial_guesses()
            assert (source == 0).all() if frame == 1 else (source == 1).sum() > n // 2
            state["frame"] = frame
            result = engine.process_frame(analytic_image(texture, mapping))
            calls = [call for call in chains if call[0] == frame]
            # Every point, in grid order (one worker), runs the chain, centred
            # on its prediction and warped by its start's four gradients.
            assert [call[1] for call in calls] == grid
            for i, call in enumerate(calls):
                if source[i]:
                    assert call[2] == (float(init[i, 0]), float(init[i, 1])), i
                    assert call[3] == tuple(float(v) for v in init[i, 2:6]), i
                else:
                    assert call[2] is None and call[3] is None, i
            edge = {i for i, call in enumerate(calls) if call[4].startswith("subset_33:")}
            assert 0 < len(edge) < n
            # Only a point whose first stage failed uses the carry-over
            # procedure, and only there is the carried start solved.
            assert sorted(i for f, i in fallbacks if f == frame) == sorted(edge)
            assert {i for f, i in starts if f == frame} == {i for i in edge if source[i]}
            # The other points refine the chain from the start's gradients.
            refined = [r for r in refines if r[0] == frame]
            inner = [i for i in range(n) if i not in edge]
            assert [r[1] for r in refined] == [grid[i] for i in inner]
            for i, r in zip(inner, refined):
                expected = tuple(float(v) for v in init[i, 2:]) if source[i] else None
                assert r[2] == expected, i
            diagnostics = result.progressive_diagnostics
            assert diagnostics["progressive_attempt_count"] == n
            assert diagnostics["carryover_start_count"] == 0
            assert diagnostics["single_pass_fallback_count"] == len(edge)
            assert diagnostics["fallback_reasons"] == {
                "subset_33:full_search_domain_outside_image": len(edge)}
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            mask = np.array([i not in edge for i in range(n)])
            assert np.isfinite(d[mask]).all()
            np.testing.assert_allclose(d[mask], analytic_truth(points, mapping)[mask], atol=.02)
    finally:
        engine.close()


@pytest.mark.parametrize("subpixel", ["parabola", "gaussian"])
def test_peak_fits_keep_their_order_and_plain_templates(monkeypatch, subpixel):
    # Only the first image (no start yet) runs the chain, and no stage is warped.
    texture = analytic_texture(202611073)
    motions = [motion(shift=(1.3 * k, .45 * k)) for k in range(1, 4)]
    state = {"frame": 0}
    calls = []
    real_chain = dic_engine.match_progressive_point

    def chain(ref, curr, centre, **kwargs):
        calls.append((state["frame"], "template_gradient" in kwargs))
        return real_chain(ref, curr, centre, **kwargs)

    monkeypatch.setattr(dic_engine, "match_progressive_point", chain)
    engine = DICEngine(_params(subpixel=subpixel, subset=21, search=3, step=14, radii=(2, 3)))
    try:
        engine.set_reference_image(analytic_image(texture, motion()), (40, 60, 70, 70))
        n = len(engine._backend._poi0)
        for frame, mapping in enumerate(motions, start=1):
            state["frame"] = frame
            diagnostics = engine.process_frame(analytic_image(texture, mapping)).progressive_diagnostics
            attempts = n if frame == 1 else 0
            assert diagnostics["progressive_attempt_count"] == attempts
            assert diagnostics["carryover_start_count"] == n - attempts
            assert sum(1 for f, _warped in calls if f == frame) == attempts
    finally:
        engine.close()
    assert calls and not any(warped for _frame, warped in calls)


def test_chain_keeps_the_true_cell_where_the_carried_start_converges_to_the_next(monkeypatch):
    # An 8 px lattice over a weak texture moves 6 px between the two images.
    # The carried start (1.3 px) lies 2 px from the neighbouring cell
    # (-0.7 px) and 6 px from the true one (7.3 px). IC-GN from the start
    # alone converges to the neighbouring cell at every point with almost the
    # same correlation, so neither the correlation drop nor the neighbour
    # review would notice it (1.20.0 kept that start). The 33 px first stage
    # around the same prediction separates the cells, so the chain stays on
    # the true one.
    shifts = [(1.3, -0.7), (7.3, -0.7)]
    real_point = dic_engine._match_progressive_carryover_point
    state = {"frame": 0}
    carried = {}

    def point(i, context):
        if int(context["init_source"][i]):
            precomp = dic_engine._carryover_precomp(i, context)
            if precomp is not None and not precomp[-1]:
                carried[(state["frame"], i)] = dic_engine._carryover_start(i, context, precomp)
        return real_point(i, context)

    monkeypatch.setattr(dic_engine, "_match_progressive_carryover_point", point)
    engine = DICEngine(_params(subset=13, search=10, step=10, radii=(2, 4, 8)))
    try:
        engine.set_reference_image(periodic_image((0.0, 0.0), seed=1), (40, 40, 120, 120))
        errors = []
        for k, shift in enumerate(shifts):
            state["frame"] = k + 1
            result = engine.process_frame(periodic_image(shift, seed=100 + k))
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            errors.append(d - np.asarray(shift))
        counts = dict(engine._backend.last_carryover_diagnostics)
    finally:
        engine.close()
    n = errors[0].shape[0]
    assert n == 121
    for error in errors:
        assert np.isfinite(error).all() and np.abs(error).max() < .1
    assert counts["from_start"] == 0
    # The start alone would have landed one cell (8 px) behind everywhere.
    second = [carried.get((2, i)) for i in range(n)]
    assert all(row is not None and row[1] for row in second)
    u = np.array([row[3] for row in second])
    v = np.array([row[4] for row in second])
    assert np.abs(u - (shifts[1][0] - 8.0)).max() < .2
    assert np.abs(v - shifts[1][1]).max() < .1


def _record_chains(monkeypatch, *, warp=True):
    """Replace the engine's chain; return ``(state, records)``.

    ``records[frame][grid point]`` is the chain's match. ``warp=False`` drops
    ``template_gradient``, which gives the unwarped chain of the same points.
    The product function is the one imported above, so a second call within
    a test does not wrap the replacement of the first.
    """
    real_chain = match_progressive_point
    state = {"frame": 0}
    records = {}

    def chain(ref, curr, centre, **kwargs):
        gradient = kwargs.pop("template_gradient", None) if not warp else \
            kwargs.get("template_gradient")
        match = real_chain(ref, curr, centre, **kwargs)
        records.setdefault(state["frame"], {})[_key(centre)] = (match, gradient)
        return match

    monkeypatch.setattr(dic_engine, "match_progressive_point", chain)
    return state, records


def _chain_errors(records, points, mapping):
    """Selected size and distance (px) of each grid point's chain from the truth."""
    truth = analytic_truth(points, mapping)
    size = np.zeros(len(points), dtype=int)
    position = np.full((len(points), 2), np.nan)
    for i, p in enumerate(points):
        match, _gradient_used = records[_key(p)]
        if match.selected_subset_size is not None and match.displacement_xy is not None:
            size[i] = int(match.selected_subset_size)
            position[i] = match.displacement_xy
    return size, np.hypot(*(position - truth).T)


def test_engine_chain_stays_on_the_true_peak_where_the_unwarped_chain_takes_another(monkeypatch):
    # Six images turning 5 degrees each. Without the warp the chain reaches
    # the 13 px target on other peaks from 20 degrees on (its final IC-GN
    # still recovers on this smooth texture); with it the chain reaches the
    # target next to the truth at every point of every image. Nothing is
    # warped in the first image, which has no start yet.
    reference, motions, frames = _rotating(frames=6)

    def run(warp):
        state, records = _record_chains(monkeypatch, warp=warp)
        engine = DICEngine(_params())
        try:
            engine.set_reference_image(reference, ROI)
            points = engine._backend._poi0.astype(np.float64)
            results = []
            for k, frame in enumerate(frames, start=1):
                state["frame"] = k
                results.append(engine.process_frame(frame))
        finally:
            engine.close()
        chained = [_chain_errors(records[k], points, mapping)
                   for k, mapping in enumerate(motions, start=1)]
        return points, results, chained

    points, plain_results, plain_chain = run(False)
    _points, warp_results, warp_chain = run(True)
    _assert_same_results(plain_results[0], warp_results[0])
    other_peak = sum(int(((size == 13) & (error > 1.0)).sum())
                     for size, error in plain_chain[3:])
    assert other_peak >= 10
    for (size, error), result, mapping in zip(warp_chain, warp_results, motions):
        assert (size == 13).all()
        assert error.max() < .8
        d = result.displacements.reshape(-1, 2).astype(np.float64)
        np.testing.assert_allclose(d, analytic_truth(points, mapping), atol=.01)


def test_stretch_and_shear_reach_the_chain_as_du_dx_du_dy_dv_dx_dv_dy(monkeypatch):
    # Unequal stretch and shear (du/dx != dv/dy, du/dy != dv/dx): from the
    # second image on, each point's chain is warped by the previous image's
    # gradients in the order (du/dx, du/dy, dv/dx, dv/dy). The transposed or
    # diagonal-swapped order would differ by 0.025 per image or more.
    texture = analytic_texture(TEXTURE_SEED)
    shear = np.array([[.015, .03], [-.015, -.01]])
    mappings = [(np.eye(2) + k * shear, np.array([.3 * k, -.2 * k])) for k in range(1, 6)]
    reference = analytic_image(texture, motion())
    state, records = _record_chains(monkeypatch)
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, ROI)
        points = engine._backend._poi0.astype(np.float64)
        for k, mapping in enumerate(mappings, start=1):
            state["frame"] = k
            result = engine.process_frame(analytic_image(texture, mapping))
            size, error = _chain_errors(records[k], points, mapping)
            assert (size == 13).all() and error.max() < .8, k
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            np.testing.assert_allclose(d, analytic_truth(points, mapping), atol=.01)
            used = np.array([records[k][_key(p)][1] if k > 1 else (np.nan,) * 4
                             for p in points], dtype=np.float64)
            if k == 1:
                assert all(records[k][_key(p)][1] is None for p in points)
                continue
            expected = np.asarray(_gradient(mappings[k - 2][0]))
            np.testing.assert_allclose(used, np.broadcast_to(expected, used.shape), atol=2e-3)
            ux, uy, vx, vy = expected
            for other in ((ux, vx, uy, vy), (vy, uy, vx, ux)):
                assert np.abs(used - np.asarray(other)).max(axis=1).min() > .015
    finally:
        engine.close()


def test_quadratic_shape_warps_with_the_first_derivatives_and_refines_from_ten(monkeypatch):
    # The quadratic start has twelve values. The template is warped by its
    # four first derivatives only; the final IC-GN starts from the four
    # gradients and the six second derivatives, and every row ends with the
    # refined second derivatives, which the next image starts from.
    reference, motions, frames = _rotating(frames=3, step=3.0)
    real_refine = OpenCVBackend._progressive_icgn_refine_warp
    real_point = dic_engine._match_progressive_carryover_point
    state, records = _record_chains(monkeypatch)
    refines, rows = [], []

    def refine(tpx, tpy, *args, gradient_init=None, **kwargs):
        refines.append((state["frame"], (tpx, tpy), gradient_init))
        return real_refine(tpx, tpy, *args, gradient_init=gradient_init, **kwargs)

    def point(i, context):
        row, outcome = real_point(i, context)
        rows.append((state["frame"], i, row))
        return row, outcome

    monkeypatch.setattr(OpenCVBackend, "_progressive_icgn_refine_warp", staticmethod(refine))
    monkeypatch.setattr(dic_engine, "_match_progressive_carryover_point", point)
    engine = DICEngine(_params(icgn_shape="quadratic"))
    try:
        backend = engine._backend
        engine.set_reference_image(reference, ROI)
        points = backend._poi0.astype(np.float64)
        n = len(points)
        for k, (frame, mapping) in enumerate(zip(frames, motions), start=1):
            init, source, _centres, _expected = backend._carryover_initial_guesses()
            assert init.shape == (n, 12)
            state["frame"] = k
            result = engine.process_frame(frame)
            refined = [r for r in refines if r[0] == k]
            assert [r[1] for r in refined] == [_key(p) for p in points]
            for i, p in enumerate(points):
                _match, gradient = records[k][_key(p)]
                if source[i]:
                    assert gradient == tuple(float(v) for v in init[i, 2:6]), i
                    assert refined[i][2] == tuple(float(v) for v in init[i, 2:12]), i
                else:
                    assert gradient is None and refined[i][2] is None, i
            frame_rows = [row for f, _i, row in rows if f == k]
            assert len(frame_rows) == n
            assert all(len(row) == 17 and row[10] == CARRY_FROM_PROGRESSIVE
                       and np.isfinite(row[11:17]).all() for row in frame_rows)
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            np.testing.assert_allclose(d, analytic_truth(points, mapping), atol=.01)
            assert backend.last_carryover_diagnostics["from_progressive"] == n
        assert backend._carry_warp.shape == (n, 12)
        assert (source != 0).all()
    finally:
        engine.close()


def test_threads_and_serial_match_for_the_warped_chain():
    texture = analytic_texture(202611093)
    motions = [motion(rotation_deg=2.5 * k, stretch=(1 + .01 * k, 1 - .008 * k),
                      shift=(.4 * k, -.2 * k)) for k in range(1, 5)]
    frames = [analytic_image(texture, mapping) for mapping in motions]
    frames[2] = occlude(frames[2], 202611094)    # some points restart from a neighbour
    reference = analytic_image(texture, motion())
    outputs = []
    for workers in (1, 4):
        engine = DICEngine(replace(_params(subset=21, search=6, step=14, radii=(2, 4, 6)),
                                   n_workers=workers))
        try:
            engine.set_reference_image(reference, (55, 55, 91, 91))
            results = [engine.process_frame(frame) for frame in frames]
            outputs.append((results, [getattr(engine._backend, name).copy()
                                      for name in CARRY_STATE]))
            assert engine._backend._n_workers == workers
        finally:
            engine.close()
    (serial, serial_state), (threaded, threaded_state) = outputs
    for left, right in zip(serial, threaded):
        _assert_same_results(left, right)
    for left, right in zip(serial_state, threaded_state):
        assert _bits(left) == _bits(right)
