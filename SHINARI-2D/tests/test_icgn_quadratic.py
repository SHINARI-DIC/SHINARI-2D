"""IC-GN with the quadratic (second-order) shape function.

The quadratic warp adds the three second derivatives of u and of v to the
affine warp. These tests check the solver against images with a known
quadratic or curved displacement, the warp algebra used by the inverse
composition, every engine path that runs IC-GN, the carried twelve-value
state, the saved setting and its compatibility with projects saved before it
existed, and that the affine path keeps its results.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

from src.core import dic_engine
from src.core.dic_engine import (
    DICEngine, DICParameters, ICGN_SHAPE_AFFINE, ICGN_SHAPE_QUADRATIC,
    OpenCVBackend, _quadratic_warp_matrix, icgn_settings_shape,
    icgn_shape_is_quadratic, icgn_warp_width, shift_quadratic_warp,
)
from src.core.hardware import icgn_reference_cache_bytes
from src.gui.batch_panel import _build_dicproj_preset, dic_parameters_from_preset

# True quadratic field about the subset centre: (u, ux, uy, uxx, uxy, uyy).
A_U = (0.37, 0.010, -0.004, 0.0012, -0.0006, 0.0009)
A_V = (-0.21, 0.003, 0.012, -0.0008, 0.0011, -0.0005)


def _quadratic_pair(size=128):
    rng = np.random.default_rng(7)
    ref = gaussian_filter(rng.normal(size=(size, size)), 1.6)
    ref = (ref - ref.min()) / (ref.max() - ref.min()) * 200 + 20
    c = size / 2.0

    def disp(x, y):
        dx, dy = x - c, y - c
        u = (A_U[0] + A_U[1] * dx + A_U[2] * dy + .5 * A_U[3] * dx * dx
             + A_U[4] * dx * dy + .5 * A_U[5] * dy * dy)
        v = (A_V[0] + A_V[1] * dx + A_V[2] * dy + .5 * A_V[3] * dx * dx
             + A_V[4] * dx * dy + .5 * A_V[5] * dy * dy)
        return u, v

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    x, y = xx.copy(), yy.copy()
    for _ in range(60):
        u, v = disp(x, y)
        x, y = xx - u, yy - v
    coefficients = spline_filter(ref, order=5, mode="mirror")
    cur = map_coordinates(coefficients, (y, x), order=5, mode="mirror", prefilter=False)
    return ref, cur, int(c)


def test_shape_names_and_widths():
    assert icgn_shape_is_quadratic(ICGN_SHAPE_QUADRATIC)
    assert not icgn_shape_is_quadratic(ICGN_SHAPE_AFFINE)
    with pytest.raises(ValueError):
        icgn_shape_is_quadratic("cubic")
    assert icgn_warp_width("affine") == 6 and icgn_warp_width("quadratic") == 12
    assert icgn_settings_shape((20, .01, .5, "bspline5", "nan")) == "affine"
    assert icgn_settings_shape((20, .01, .5, "bspline5", "nan", "quadratic")) == "quadratic"
    assert DICParameters().icgn_shape == "affine"
    with pytest.raises(ValueError):
        DICParameters(icgn_shape="second")


def test_quadratic_refine_recovers_a_quadratic_field_that_affine_averages():
    ref, cur, c = _quadratic_pair()
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    for ss in (21, 33):
        affine = OpenCVBackend._icgn_refine(
            OpenCVBackend._icgn_precompute_at(ref, c, c, ss), coefficients,
            float(c), float(c), (0.0,) * 6, 50, 1e-6, "bspline5")
        quad = []
        result = OpenCVBackend._icgn_refine(
            OpenCVBackend._icgn_precompute_at(ref, c, c, ss, "quadratic"), coefficients,
            float(c), float(c), (0.0,) * 6, 50, 1e-6, "bspline5", quad_out=quad)
        u, v, ux, uy, vx, vy, zncc, ok = result
        assert ok and zncc > 0.9999
        np.testing.assert_allclose((u, v), (A_U[0], A_V[0]), atol=2e-4)
        np.testing.assert_allclose((ux, uy, vx, vy), (A_U[1], A_U[2], A_V[1], A_V[2]), atol=2e-5)
        np.testing.assert_allclose(quad, (A_U[3], A_U[4], A_U[5], A_V[3], A_V[4], A_V[5]),
                                   atol=1e-5)
        # The affine warp averages the curvature: a systematic error of
        # several hundredths of a pixel at the centre.
        assert abs(affine[0] - A_U[0]) > 0.02


def test_quadratic_start_values_and_failure_outputs():
    ref, cur, c = _quadratic_pair()
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    pre = OpenCVBackend._icgn_precompute_at(ref, c, c, 25, "quadratic")
    assert pre[2].shape[0] == 12 and pre[3].shape == (12, 12)
    start = (A_U[0], A_U[1], A_U[2], A_V[0], A_V[1], A_V[2],
             A_U[3], A_U[4], A_U[5], A_V[3], A_V[4], A_V[5])
    quad = []
    result = OpenCVBackend._icgn_refine(pre, coefficients, float(c), float(c), start,
                                        20, 1e-2, "bspline5", quad_out=quad)
    assert result[7]
    # A start at the solution stops after one small update.
    np.testing.assert_allclose(result[:2], (A_U[0], A_V[0]), atol=2e-4)
    # No iteration budget: the start comes back, not accepted.
    quad = []
    out = OpenCVBackend._icgn_refine(pre, coefficients, float(c), float(c), start,
                                     0, 1e-2, "bspline5", quad_out=quad)
    assert out[7] is False and out[6] == 0.0
    assert quad == list(start[6:])
    with pytest.raises(ValueError):
        OpenCVBackend._icgn_refine(pre, coefficients, float(c), float(c), (0.0,) * 8,
                                   20, 1e-2, "bspline5")


def test_affine_precomp_ignores_second_derivatives_and_reports_zero():
    ref, cur, c = _quadratic_pair()
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    pre = OpenCVBackend._icgn_precompute_at(ref, c, c, 25)
    quad = [1.0] * 6
    with_tail = OpenCVBackend._icgn_refine(pre, coefficients, float(c), float(c),
                                           (0.0,) * 6 + (0.5,) * 6, 20, 1e-2, "bspline5",
                                           quad_out=quad)
    plain = OpenCVBackend._icgn_refine(pre, coefficients, float(c), float(c), (0.0,) * 6,
                                       20, 1e-2, "bspline5")
    assert with_tail == plain
    assert quad == [0.0] * 6


def test_flat_subset_is_singular_for_both_shapes():
    flat = np.full((40, 40), 7.0)
    for shape in ("affine", "quadratic"):
        assert OpenCVBackend._icgn_precompute_at(flat, 20, 20, 15, shape)[-1] is True


def test_warp_matrix_rows_inverse_and_composition():
    q = np.array([0.4, 0.02, -0.01, 0.003, -0.002, 0.001,
                  -0.3, 0.015, 0.025, -0.001, 0.002, -0.004])
    m = _quadratic_warp_matrix(q)
    # Rows 3 and 4 hold the warp itself.
    np.testing.assert_allclose(m[3], (.5 * q[3], q[4], .5 * q[5], 1 + q[1], q[2], q[0]))
    np.testing.assert_allclose(m[4], (.5 * q[9], q[10], .5 * q[11], q[7], 1 + q[8], q[6]))
    np.testing.assert_allclose(m[5], (0, 0, 0, 0, 0, 1))
    np.testing.assert_allclose(_quadratic_warp_matrix(np.zeros(12)), np.eye(6))
    # Rows 0-2 are xi'^2, xi'eta', eta'^2 truncated after the second order:
    # their constant, linear and quadratic coefficients match the expansion.
    rng = np.random.default_rng(3)
    for xi, eta in rng.uniform(-1e-3, 1e-3, size=(5, 2)):
        mono = np.array([xi * xi, xi * eta, eta * eta, xi, eta, 1.0])
        xp = (q[0] + (1 + q[1]) * xi + q[2] * eta + .5 * q[3] * xi * xi
              + q[4] * xi * eta + .5 * q[5] * eta * eta)
        yp = (q[6] + q[7] * xi + (1 + q[8]) * eta + .5 * q[9] * xi * xi
              + q[10] * xi * eta + .5 * q[11] * eta * eta)
        mapped = m @ mono
        np.testing.assert_allclose(mapped[3:5], (xp, yp), atol=1e-15)
        np.testing.assert_allclose(mapped[:3], (xp * xp, xp * yp, yp * yp), atol=1e-8)


def test_shift_quadratic_warp_is_exact_for_a_quadratic_field():
    warp = (0.4, -0.3, 0.02, -0.01, 0.015, 0.025, 0.003, -0.002, 0.001, -0.001, 0.002, -0.004)
    u, v, ux, uy, vx, vy, uxx, uxy, uyy, vxx, vxy, vyy = warp

    def field(x, y):
        return (u + ux * x + uy * y + .5 * uxx * x * x + uxy * x * y + .5 * uyy * y * y,
                v + vx * x + vy * y + .5 * vxx * x * x + vxy * x * y + .5 * vyy * y * y)

    dx, dy = 4.0, -8.0
    shifted = shift_quadratic_warp(warp, dx, dy)
    for x, y in ((0.0, 0.0), (3.0, 1.0), (-2.0, 5.0)):
        np.testing.assert_allclose(
            (shifted[0] + shifted[2] * x + shifted[3] * y + .5 * shifted[6] * x * x
             + shifted[7] * x * y + .5 * shifted[8] * y * y,
             shifted[1] + shifted[4] * x + shifted[5] * y + .5 * shifted[9] * x * x
             + shifted[10] * x * y + .5 * shifted[11] * y * y),
            field(x + dx, y + dy), atol=1e-12)


def test_reference_cache_estimate_grows_with_the_quadratic_shape():
    affine = icgn_reference_cache_bytes(100, 21)
    quadratic = icgn_reference_cache_bytes(100, 21, "quadratic")
    assert affine == 100 * (72 * 441 + 1312)
    assert quadratic == 100 * (120 * 441 + 2176)


# ---------------------------------------------------------------- engine paths

SIZE = 200
CENTRE = (SIZE - 1) / 2.0
_RNG = np.random.default_rng(20261111)
_ANGLE = _RNG.uniform(0, 2 * np.pi, 60)
_RADIUS = _RNG.uniform(.04, .18, 60)
_FREQUENCY = _RADIUS[:, None] * np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))
_PHASE = _RNG.uniform(0, 2 * np.pi, 60)
_AMPLITUDE = _RNG.uniform(.4, 1., 60)
ROI = (40, 40, 120, 120)


def _field(x, y, k):
    """A short-wavelength sine plus a local bump, growing with the image index k."""
    a = k / 4.0
    bump = np.exp(-((x - CENTRE - 15) ** 2 + (y - CENTRE) ** 2) / (2 * 14.0 ** 2))
    u = 0.6 * a * np.sin(2 * np.pi * (y - CENTRE) / 48.0) + 2.0 * a * bump + 1.2 * a
    v = 0.3 * a * np.sin(2 * np.pi * (x - CENTRE) / 64.0) - 1.2 * a * bump - 0.6 * a
    return u, v


def _texture(x, y):
    value = np.full(np.shape(x), 100.0)
    for f, phase, amplitude in zip(_FREQUENCY, _PHASE, _AMPLITUDE):
        value += 12 * amplitude * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + phase)
    return value


def _image(k):
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    x, y = xx.copy(), yy.copy()
    for _ in range(60):
        u, v = _field(x, y, k)
        x, y = xx - u, yy - v
    return _texture(x, y).astype(np.float32)


@pytest.fixture(scope="module")
def frames():
    return [_image(k) for k in range(5)]


def _run(params, frames):
    engine = DICEngine(params)
    try:
        engine.set_reference_image(frames[0], ROI)
        points = engine._backend._poi0.astype(np.float64)
        errors, valid, results = [], [], []
        for k in range(1, len(frames)):
            result = engine.process_frame(frames[k])
            results.append(result)
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            truth = np.column_stack(_field(points[:, 0], points[:, 1], k))
            ok = np.isfinite(d).all(axis=1)
            valid.append(ok.mean())
            errors.append(d[ok] - truth[ok])
        e = np.concatenate(errors)
        carry = getattr(engine._backend, "_carry_warp", None)
        width = None if carry is None else carry.shape[1]
        return float(np.sqrt(np.mean(np.sum(e * e, axis=1)))), float(np.mean(valid)), width, results
    finally:
        engine.close()


_BASE = DICParameters(subset_size=25, step_size=10, search_range=8, subpixel_method="icgn",
                      icgn_interp="bspline5", icgn_fallback="nan", n_workers=1,
                      extra={"intensity_mode": "native"})
_PROGRESSIVE = {"progressive_subset": {"enabled": True, "start_subset_size": 33,
                                       "subset_step": 4, "refine_search_radii": [4, 8]}}
_PATHS = {
    "fixed": {},
    "carryover": {"fixed_reference_carryover": True},
    "carryover_parabola_fallback": {"fixed_reference_carryover": True, "icgn_fallback": "parabola"},
    "progressive": {"extra": {**_BASE.extra, **_PROGRESSIVE}},
    "progressive_carryover": {"fixed_reference_carryover": True,
                              "extra": {**_BASE.extra, **_PROGRESSIVE}},
    "sequential": {"update_reference": True},
    "global_motion": {"global_motion_comp": True},
    "adaptive": {"adaptive_reference": True},
}


@pytest.mark.parametrize("path", sorted(_PATHS))
def test_every_icgn_path_uses_the_quadratic_shape(frames, path):
    change = _PATHS[path]
    affine, affine_valid, affine_width, _ = _run(replace(_BASE, **change), frames)
    quad, quad_valid, quad_width, _ = _run(
        replace(_BASE, icgn_shape="quadratic", **change), frames)
    assert affine_valid == 1.0 and quad_valid == 1.0
    # The curved field leaves about 0.1 px of affine error; the quadratic
    # warp follows it.
    assert affine > 0.08
    assert quad < 0.25 * affine
    if change.get("fixed_reference_carryover"):
        assert affine_width == 6 and quad_width == 12


def test_quadratic_icgn_gradients_feed_the_gradient_strain(frames):
    params = replace(_BASE, icgn_shape="quadratic", strain_source="icgn_affine")
    _, _, _, results = _run(params, frames)
    last = results[-1]
    assert last.strain_from_affine and last.affine_dudx is not None
    assert np.isfinite(last.affine_dudx).all()


def test_carried_second_derivatives_follow_the_field(frames):
    params = replace(_BASE, icgn_shape="quadratic", fixed_reference_carryover=True)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(frames[0], ROI)
        for k in range(1, len(frames)):
            engine.process_frame(frames[k])
        backend = engine._backend
        points = backend._poi0.astype(np.float64)
        warp = backend._carry_warp
        assert warp.shape == (len(points), 12)
        # d2u/dy2 of the sine term at the last image (k = 4, amplitude 0.6):
        k = len(frames) - 1
        expected_uyy = (-0.6 * k / 4.0 * (2 * np.pi / 48.0) ** 2
                        * np.sin(2 * np.pi * (points[:, 1] - CENTRE) / 48.0))
        far = np.hypot(points[:, 0] - CENTRE - 15, points[:, 1] - CENTRE) > 45
        assert np.count_nonzero(far) > 3
        # The quadratic that fits the sine over the 25 px subset has a smaller
        # curvature than its pointwise second derivative (about 0.83 times
        # for a 48 px wavelength), so compare after one common scale.
        got, want = warp[far, 8], expected_uyy[far]
        scale = float(got @ want / (want @ want))
        assert 0.7 < scale < 1.0
        assert np.sqrt(np.mean((got - scale * want) ** 2)) < 1e-3
    finally:
        engine.close()


def test_provider_without_quadratic_declaration_is_refused():
    class Provider:
        supports_icgn = True
        supports_stateful = True

        def close(self):
            pass

    with pytest.raises(ValueError):
        OpenCVBackend(replace(_BASE, icgn_shape="quadratic"), zncc_provider=Provider())


# ---------------------------------------------------------------- saved setting

def test_presets_carry_the_shape_and_old_presets_stay_affine():
    params = replace(_BASE, icgn_shape="quadratic")
    preset = _build_dicproj_preset(params.__dict__ | {"extra": params.extra}, {}, None, None)
    assert preset["icgn_shape"] == "quadratic"
    assert dic_parameters_from_preset(preset).icgn_shape == "quadratic"
    old = dict(preset)
    del old["icgn_shape"]
    assert dic_parameters_from_preset(old).icgn_shape == "affine"


def test_rematch_evidence_names_the_quadratic_shape(monkeypatch):
    from src.core import correlation_rematch

    seen = {}
    original = correlation_rematch._original_score

    def spy(precomp, coefficients, center, uv, affine, interp, second=None):
        seen.setdefault("second", second)
        seen.setdefault("rows", precomp[2].shape[0])
        return original(precomp, coefficients, center, uv, affine, interp, second)

    monkeypatch.setattr(correlation_rematch, "_original_score", spy)
    ref, cur, c = _quadratic_pair(96)
    engine = DICEngine(DICParameters(subset_size=21, step_size=6, search_range=6,
                                     subpixel_method="icgn", icgn_shape="quadratic",
                                     n_workers=1, extra={"intensity_mode": "native"}))
    try:
        engine.set_reference_image(ref.astype(np.float32), (20, 20, 56, 56))
        result = engine.process_frame(cur.astype(np.float32))
    finally:
        engine.close()
    evidence = result.rematch_evidence
    assert evidence is not None
    assert evidence["metadata"]["shape_function"] == "quadratic"
    if "second" in seen:
        assert seen["rows"] == 12
        assert seen["second"] is not None and len(seen["second"]) == 6


def test_affine_settings_tuple_keeps_five_element_compatibility():
    ref, cur, c = _quadratic_pair()
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    five = (20, 1e-2, .5, "bspline5", "nan")
    six = five + ("affine",)
    ref32, cur32 = ref.astype(np.float32), cur.astype(np.float32)
    args = (0, float(c), float(c), ref32, cur32, 12, 25, 6, ref.shape[0], ref.shape[1],
            coefficients)
    assert (OpenCVBackend._tplmatch_one_icgn_detail(*args, five)
            == OpenCVBackend._tplmatch_one_icgn_detail(*args, six))
    quad = OpenCVBackend._tplmatch_one_icgn_detail(*args, five + ("quadratic",))
    assert len(quad) == 16 and quad[1]


@pytest.mark.slow
def test_quadratic_carryover_point_processes_equal_threads(frames, monkeypatch):
    from src.core import cpu_point_policy as policy

    def select(params, **kwargs):
        return policy.CpuPointPlan(
            "processes", 2, "test_process_route", params.n_workers, 2,
            kwargs["frame_count"], kwargs["point_count"], 0, 0, 0)

    monkeypatch.setattr(policy, "plan_cpu_point_execution", select)
    params = replace(_BASE, icgn_shape="quadratic", fixed_reference_carryover=True,
                     n_workers=2)
    expected = DICEngine(replace(params))
    actual = DICEngine(replace(params))
    actual.set_cpu_execution_context(frame_count=len(frames), worker_limit=2)
    try:
        for engine in (expected, actual):
            engine.set_reference_image(frames[0], ROI)
        for frame in frames[1:]:
            left, right = actual.process_frame(frame), expected.process_frame(frame)
            for name in ("displacements", "correlation", "affine_dudx", "affine_dvdy"):
                np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
            np.testing.assert_array_equal(actual._backend._carry_warp,
                                          expected._backend._carry_warp)
        assert actual.execution_record["cpu_point_parallel"]["actual_mode"] == "processes"
    finally:
        actual.close()
        expected.close()


# ---------------------------------------------------------------- branches a run rarely takes

def _warp_point(q, xi, eta):
    """Map a subset offset through a quadratic warp in solver order."""
    return (xi + q[0] + q[1] * xi + q[2] * eta + .5 * q[3] * xi * xi + q[4] * xi * eta
            + .5 * q[5] * eta * eta,
            eta + q[6] + q[7] * xi + q[8] * eta + .5 * q[9] * xi * xi + q[10] * xi * eta
            + .5 * q[11] * eta * eta)


def _inverse_point(q, x, y):
    """Solve W(q)(z) = (x, y) for z by Newton's method."""
    z = np.array([x, y], dtype=np.float64)
    for _ in range(60):
        wx, wy = _warp_point(q, z[0], z[1])
        jac = np.array([[1 + q[1] + q[3] * z[0] + q[4] * z[1], q[2] + q[4] * z[0] + q[5] * z[1]],
                        [q[7] + q[9] * z[0] + q[10] * z[1], 1 + q[8] + q[10] * z[0] + q[11] * z[1]]])
        step = np.linalg.solve(jac, [wx - x, wy - y])
        z -= step
        if np.max(np.abs(step)) < 1e-15:
            break
    return z


def test_update_composes_the_warp_with_the_inverse_increment_in_that_order():
    # A warp with a curvature of a few 1e-4 per px (a bend of about 0.02 px
    # across a 21 px subset) and an increment of one late IC-GN iteration.
    q = np.array([0.4, 0.06, -0.03, 0.0004, -0.0002, 0.0003,
                  -0.3, 0.02, 0.07, -0.0003, 0.0002, -0.0004])
    dq = 0.3 * np.array([2e-3, 1e-3, -5e-4, 4e-5, -3e-5, 2e-5,
                         -1e-3, 6e-4, 8e-4, -2e-5, 3e-5, -4e-5])
    updated = dic_engine._compose_quadratic_update(q, dq)
    reversed_order = np.linalg.inv(_quadratic_warp_matrix(dq)) @ _quadratic_warp_matrix(q)
    wrong = np.array([reversed_order[3, 5], reversed_order[3, 3] - 1, reversed_order[3, 4],
                      2 * reversed_order[3, 0], reversed_order[3, 1], 2 * reversed_order[3, 2],
                      reversed_order[4, 5], reversed_order[4, 3], reversed_order[4, 4] - 1,
                      2 * reversed_order[4, 0], reversed_order[4, 1], 2 * reversed_order[4, 2]])
    err_right, err_wrong = [], []
    for xi in (-10.0, -4.0, 0.0, 5.0, 10.0):
        for eta in (-10.0, 0.0, 7.0, 10.0):
            exact = _warp_point(q, *_inverse_point(dq, xi, eta))
            err_right.append(np.hypot(*np.subtract(_warp_point(updated, xi, eta), exact)))
            err_wrong.append(np.hypot(*np.subtract(_warp_point(wrong, xi, eta), exact)))
    # The matrix composition is truncated after the second order, so it is
    # not exact (the error vanishes with the increment at convergence); it
    # stays well inside the reversed order's error.
    assert max(err_right) < 5e-5
    assert max(err_wrong) > 5 * max(err_right)
    assert dic_engine._compose_quadratic_update(q, np.full(12, np.nan)) is None


def test_original_score_uses_the_second_derivatives():
    from src.core.correlation_rematch import _original_score

    ref, cur, c = _quadratic_pair()
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    pre = OpenCVBackend._icgn_precompute_at(ref, c, c, 33, "quadratic")
    quad = []
    u, v, ux, uy, vx, vy, zncc, ok = OpenCVBackend._icgn_refine(
        pre, coefficients, float(c), float(c), (0.0,) * 6, 50, 1e-6, "bspline5", quad_out=quad)
    assert ok
    center = (float(c), float(c))
    score = _original_score(pre, coefficients, center, (u, v), (ux, uy, vx, vy), "bspline5", quad)
    affine_only = _original_score(pre, coefficients, center, (u, v), (ux, uy, vx, vy), "bspline5")
    assert abs(score - zncc) < 1e-12
    assert zncc - affine_only > 1e-5


def test_quadratic_rematch_needs_the_second_derivatives():
    from src.core.correlation_rematch import prepare_rematch_evidence

    with pytest.raises(ValueError):
        prepare_rematch_evidence(
            None, backend=None, ref=None, current=None, coefficients=None,
            precomputations=None, poi0=None, subset_size=21, search_radius=6,
            icgn=(20, 1e-2, .5, "bspline5", "nan", "quadratic"))


def test_engine_hands_the_second_derivatives_to_the_rematch(monkeypatch):
    from src.core import correlation_rematch

    seen = {}
    original = correlation_rematch.prepare_rematch_evidence

    def spy(result, **kwargs):
        seen.update(kwargs)
        return original(result, **kwargs)

    monkeypatch.setattr(correlation_rematch, "prepare_rematch_evidence", spy)
    ref, cur, _c = _quadratic_pair(96)
    engine = DICEngine(DICParameters(subset_size=21, step_size=6, search_range=6,
                                     subpixel_method="icgn", icgn_shape="quadratic",
                                     n_workers=1, extra={"intensity_mode": "native"}))
    try:
        engine.set_reference_image(ref.astype(np.float32), (20, 20, 56, 56))
        result = engine.process_frame(cur.astype(np.float32))
    finally:
        engine.close()
    second = seen["second_derivatives"]
    found = np.isfinite(result.displacements.reshape(-1, 2)).all(axis=1)
    assert second.shape == (len(found), 6)
    assert np.isfinite(second[found]).all() and found.any()
    np.testing.assert_allclose(second[found].mean(axis=0),
                               (A_U[3], A_U[4], A_U[5], A_V[3], A_V[4], A_V[5]), atol=2e-4)


def test_carryover_provider_rows_carry_the_second_derivatives():
    backend = OpenCVBackend.__new__(OpenCVBackend)
    backend._poi0 = np.array([[10.0, 10.0], [20.0, 10.0], [30.0, 10.0]], dtype=np.float32)
    n = 3
    matrix = np.full((n, 20), np.nan)
    matrix[:, 0] = np.arange(n)
    matrix[:, 1] = (1.0, 0.0, 1.0)            # point 1 rejected
    matrix[:, 4] = (0.99, 0.0, 0.98)
    matrix[:, 5] = 1
    matrix[:, 6:12] = np.arange(18).reshape(3, 6) * 0.01
    matrix[:, 12] = (0, 8, 1)
    matrix[:, 14:20] = np.arange(18).reshape(3, 6) * 1e-4
    displacements = np.zeros((n, 2), dtype=np.float32)
    scores = np.zeros(n)
    new_poi = np.zeros((n, 2), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    retryable = np.ones(n, dtype=bool)
    warp = np.full((n, 12), np.nan)
    znc = np.zeros(n)
    kind = np.zeros(n, dtype=np.int8)
    backend._store_carryover_provider_matrix(
        matrix, displacements, scores, new_poi, ok, retryable, warp, znc, kind)
    assert list(ok) == [True, False, True]
    np.testing.assert_array_equal(warp[[0, 2], :6], matrix[[0, 2], 6:12])
    np.testing.assert_array_equal(warp[[0, 2], 6:], matrix[[0, 2], 14:20])
    assert np.isnan(warp[1]).all()
    with pytest.raises(RuntimeError):
        backend._store_carryover_provider_matrix(
            matrix[:, :14], displacements, scores, new_poi, ok, retryable, warp, znc, kind)


def test_a_point_without_its_own_solution_starts_from_a_quadratic_neighbour(frames):
    engine = DICEngine(replace(_BASE, icgn_shape="quadratic", fixed_reference_carryover=True))
    try:
        engine.set_reference_image(frames[0], ROI)
        engine.process_frame(frames[1])
        backend = engine._backend
        rows, cols = backend._grid_shape
        i = (rows // 2) * cols + cols // 2
        backend._carry_age[i] = 1           # its own solution is stale
        init, source, _centres, _expected = backend._carryover_initial_guesses()
        assert source[i] == 2
        r, c = divmod(i, cols)
        neighbours = [rr * cols + cc for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1)
                      if (rr, cc) != (r, c)]
        best = max(neighbours, key=lambda j: backend._carry_score[j])
        dx, dy = backend._poi0[i].astype(np.float64) - backend._poi0[best]
        np.testing.assert_allclose(
            init[i], shift_quadratic_warp(backend._carry_warp[best], dx, dy), rtol=0, atol=1e-15)
    finally:
        engine.close()


def _carry_context(ref, cur, centre, start, icgn, ss=21, sr=6):
    poi0 = np.array([centre], dtype=np.float32)
    return {
        "poi0": poi0, "ref_arr": ref.astype(np.float32), "curr": cur.astype(np.float32),
        "curr_f32": OpenCVBackend._icgn_prepare_frame(cur, icgn[3]),
        "half": ss // 2, "ss": ss, "sr": sr, "H": ref.shape[0], "W": ref.shape[1],
        "spm": "icgn", "icgn": icgn, "icgn_pre": None,
        "init_warp": np.array([start], dtype=np.float64),
        "init_source": np.array([1], dtype=np.int8),
        "search_centres": poi0.astype(np.float64) + np.array(start[:2]),
        "expected_score": np.array([np.nan]),
    }


def test_peak_fit_fallback_rows_carry_the_start_second_derivatives():
    ref, cur, c = _quadratic_pair()
    start = (A_U[0], A_V[0], A_U[1], A_U[2], A_V[1], A_V[2],
             A_U[3], A_U[4], A_U[5], A_V[3], A_V[4], A_V[5])
    # An acceptance threshold above 1 rejects every IC-GN result, so the
    # parabola fallback must answer and carry the start's derivatives.
    icgn = (20, 1e-2, 1.5, "bspline5", "parabola", "quadratic")
    context = _carry_context(ref, cur, (c, c), start, icgn)
    row = dic_engine._match_carryover_point(0, context)
    assert row[10] == dic_engine.CARRY_FALLBACK_FIT and row[1]
    assert len(row) == 17
    assert row[5:9] == start[2:6] and row[11:17] == start[6:12]
    context["progressive"] = ((29, 25, 21), (4, 6))
    chain_row, outcome = dic_engine._match_progressive_carryover_point(0, context)
    assert chain_row[10] == dic_engine.CARRY_PROGRESSIVE_FALLBACK_FIT and outcome.retained
    assert len(chain_row) == 17 and chain_row[11:17] == start[6:12]
    failed = dic_engine._match_carryover_point(
        0, {**context, "icgn": icgn[:4] + ("nan", "quadratic")})
    assert failed[1] is False and len(failed) == 17 and np.isnan(failed[11:17]).all()


def test_candidate_switch_and_review_pass_second_derivatives(monkeypatch):
    from tests.icgn_candidate_support import (
        WRONG_PEAK_ROI, make_wrong_peak_pair, wrong_peak_centers,
    )

    reference = make_wrong_peak_pair(())[0]
    centers = wrong_peak_centers(reference)
    reference, current, truth = make_wrong_peak_pair(centers)
    params = DICParameters(subset_size=9, step_size=5, search_range=45, subpixel_method="icgn",
                           icgn_interp="bspline5", icgn_shape="quadratic", n_workers=1,
                           extra={"intensity_mode": "native"})
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        original = engine._backend._poi0.copy()
        result = engine.process_frame(current)
        diagnostics = engine.last_icgn_candidate_diagnostics
    finally:
        engine.close()
    indices = [int(np.flatnonzero(np.all(original == c, axis=1))[0]) for c in centers]
    assert np.all(diagnostics["state"].ravel()[indices] == 2)
    error = np.linalg.norm(result.displacements.reshape(-1, 2)[indices] - truth, axis=1)
    assert np.all(error < 0.1), error
    # The carry-over review on the same image re-solves points from their
    # neighbours and checks them against the neighbours' quadratic predictions.
    # The review needs wrong solutions that pass the IC-GN gates. From 1.28.3
    # the fold and start-distance gates already reject them on this image
    # (5, 2 and 0 points instead of 11, 6 and 2), so they are bypassed here to
    # keep exercising the review with quadratic warps; their effect on this
    # pair is checked in tests/test_icgn_fold_and_departure.py.
    from src.core import dic_engine
    monkeypatch.setattr(dic_engine, "_icgn_warp_folds", lambda *args, **kwargs: False)
    monkeypatch.setattr(dic_engine, "_icgn_moved_from_start", lambda *args, **kwargs: False)
    engine = DICEngine(replace(params, fixed_reference_carryover=True, search_range=20))
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        engine.process_frame(current)
        counts = engine._backend.last_carryover_diagnostics
        warp = engine._backend._carry_warp
        age = engine._backend._carry_age
    finally:
        engine.close()
    # Neighbour-seeded re-solves, withdrawn jumps and the neighbour check all
    # occur on this image (11, 6 and 2 points when written).
    assert counts["from_neighbour"] > 0
    assert counts["review_withdrawn"] > 0 and counts["neighbour_check_replaced"] > 0
    assert warp.shape[1] == 12 and np.isfinite(warp[age == 0]).all()


def test_review_processes_solve_quadratic_seeds_as_here():
    from src.core import carryover_review

    ref, cur, c = _quadratic_pair()
    ss = 21
    half = ss // 2
    coefficients = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    icgn = (20, 1e-2, .5, "bspline5", "nan", "quadratic")
    seed = (A_U[0], A_V[0], A_U[1], A_U[2], A_V[1], A_V[2],
            A_U[3], A_U[4], A_U[5], A_V[3], A_V[4], A_V[5])
    jobs = [(k, float(c + dx), float(c + dy), float(c), float(c), seed)
            for k, (dx, dy) in enumerate(((0, 0), (8, 0), (0, -8), (-8, 8)))]
    here = [OpenCVBackend._icgn_seed_retry_one(
                i, x, y, sx, sy, s, coefficients, half, *cur.shape, icgn,
                OpenCVBackend._icgn_precompute_at(ref.astype(np.float32), int(round(x)),
                                                  int(round(y)), ss, "quadratic"),
                max_dev=2.0) for (i, x, y, sx, sy, s) in jobs]
    assert all(r is not None and len(r) == 15 for r in here)
    pool = carryover_review.CarryoverReviewPool(2, ref.astype(np.float32), ss)
    try:
        pool.start()
        deadline = time.monotonic() + 120
        while not pool.ready():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        solved = pool.solve(jobs, np.ascontiguousarray(coefficients),
                            (half, *cur.shape, icgn, 2.0))
    finally:
        pool.close()
    assert solved == here
