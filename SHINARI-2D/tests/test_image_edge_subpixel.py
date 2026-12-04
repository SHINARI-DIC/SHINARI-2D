"""Image-edge three-point fits, with analytic translations and fixed tolerances."""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from tests.native_input_support import make_blobs, render_translation


@pytest.fixture(scope="module")
def edge_images():
    blobs = make_blobs(np.random.default_rng(20261008), 241, 241)

    def render(dx, dy):
        image = render_translation(blobs, 241, 241, dx, dy)
        return np.clip(np.rint(30.0 + 140.0 * image / 1.6), 0, 255).astype(np.uint8)

    return render


def _run(edge_images, shifts, *, method="parabola", roi=None, **kwargs):
    params = DICParameters(
        method="TplMatch", subset_size=21, step_size=10, search_range=10,
        subpixel_method=method, n_workers=1, **kwargs,
    )
    engine = DICEngine(params)
    try:
        reference = edge_images(0.0, 0.0)
        engine.set_reference_image(reference, roi)
        return [engine.process_frame(
            reference if dx == 0.0 and dy == 0.0 else edge_images(dx, dy))
            for dx, dy in shifts]
    finally:
        engine.close()


def _normal_edges(result):
    assert result.u.shape == result.v.shape == (23, 23)
    return {
        "left_u": result.u[1:22, 0], "right_u": result.u[1:22, 22],
        "top_v": result.v[0, 1:22], "bottom_v": result.v[22, 1:22],
    }


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_edge_points_recover_subpixel_translation(edge_images, method):
    shifts = [(0.40, 0.30), (-0.40, -0.30), (0.25, 0.10)]
    results = _run(edge_images, shifts, method=method)
    for (dx, dy), result in zip(shifts, results):
        metrics = []
        for name, values in _normal_edges(result).items():
            truth = dx if name.endswith("_u") else dy
            mean = float(np.mean(values))
            mean_error = abs(mean - truth)
            maximum = float(np.max(np.abs(values - truth)))
            metrics.append({
                "edge": name, "points": int(values.size), "truth_px": truth,
                "mean_px": mean, "absolute_mean_error_px": mean_error,
                "maximum_point_absolute_error_px": maximum,
            })
        for values, row in zip(_normal_edges(result).values(), metrics):
            assert np.all(np.isfinite(values)), row
            assert row["absolute_mean_error_px"] <= 0.05, row
            assert row["maximum_point_absolute_error_px"] <= 0.30, row


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_identical_frame_edge_points_stay_near_zero(edge_images, method):
    result = _run(edge_images, [(0.0, 0.0)], method=method)[0]
    assert np.all(np.isfinite(result.displacements))
    for values in _normal_edges(result).values():
        assert np.all(np.abs(values) <= 0.10)


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_non_edge_axes_are_unchanged_by_the_edge_fit(edge_images, method, monkeypatch):
    refined = _run(edge_images, [(0.40, 0.30)], method=method)[0]
    with monkeypatch.context() as patch:
        patch.setattr(OpenCVBackend, "_image_edge_axis_offset",
                      staticmethod(lambda *args, **kwargs: 0.0))
        plain = _run(edge_images, [(0.40, 0.30)], method=method)[0]
    for name in ("u", "v"):
        assert np.array_equal(getattr(refined, name)[1:22, 1:22],
                              getattr(plain, name)[1:22, 1:22])
    for col in (0, 22):
        assert np.array_equal(refined.v[1:22, col], plain.v[1:22, col])
    for row in (0, 22):
        assert np.array_equal(refined.u[row, 1:22], plain.u[row, 1:22])
    assert np.array_equal(refined.correlation, plain.correlation)
    assert np.count_nonzero(plain.u[1:22, 22] == 0.0) >= 15
    assert np.count_nonzero(refined.u[1:22, 22] == 0.0) <= 3


def _forbid_edge_fit(*args, **kwargs):
    raise AssertionError("image-edge fit must not be used on this route")


def test_inner_roi_never_uses_edge_fit(edge_images, monkeypatch):
    monkeypatch.setattr(OpenCVBackend, "_image_edge_axis_offset",
                        staticmethod(_forbid_edge_fit))
    result = _run(edge_images, [(0.40, 0.30)], roi=(25, 25, 190, 190))[0]
    assert np.all(np.isfinite(result.displacements))


def test_icgn_never_uses_edge_fit(edge_images, monkeypatch):
    monkeypatch.setattr(OpenCVBackend, "_image_edge_axis_offset",
                        staticmethod(_forbid_edge_fit))
    _run(edge_images, [(0.40, 0.30)], method="icgn",
         icgn_interp="bspline5", icgn_fallback="nan")


def test_edge_fit_helper_returns_zero_when_strip_leaves_image():
    tmpl = np.arange(25, dtype=np.uint8).reshape(5, 5)
    curr = tmpl.copy()
    for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1)):
        assert OpenCVBackend._image_edge_axis_offset(
            curr, tmpl, 0, 0, axis, side, "parabola") == 0.0


def test_edge_fit_helper_returns_zero_for_flat_strip():
    tmpl = np.random.default_rng(1).integers(0, 256, (7, 7), dtype=np.uint8)
    curr = np.full((7, 9), 100, dtype=np.uint8)
    assert OpenCVBackend._image_edge_axis_offset(
        curr, tmpl, 0, 0, 0, -1, "parabola") == 0.0


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_edge_fit_helper_symmetric_scores_give_zero(method):
    x = np.arange(9.0)
    y = np.arange(7.0)
    curr = (np.cos(0.9 * (x - 3.5))[None, :]
            * (1.0 + 0.3 * np.sin(1.3 * y))[:, None]).astype(np.float32)
    tmpl = curr[:, 0:7].copy()
    assert abs(OpenCVBackend._image_edge_axis_offset(
        curr, tmpl, 0, 0, 0, -1, method)) <= 1e-6


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_edge_fit_helper_recovers_known_shift(method):
    def pat(s):
        xx = np.arange(40.0)[None, :] - s
        yy = np.arange(21.0)[:, None]
        return (100.0 + 60.0 * np.sin(0.55 * xx + 0.2 * yy)
                + 30.0 * np.cos(0.31 * xx - 0.4 * yy)).astype(np.float32)

    tmpl = pat(0.0)[:, 0:21].copy()
    for shift in (0.3, -0.3):
        value = OpenCVBackend._image_edge_axis_offset(
            pat(shift), tmpl, 0, 0, 0, -1, method)
        assert abs(value - shift) <= 0.03


def test_sequential_update_tracks_inward_edge_and_drops_outward_edge(edge_images):
    results = _run(edge_images, [(0.3 * k, 0.2 * k) for k in range(1, 9)],
                   update_reference=True, method="icgn")
    final = results[-1]
    assert abs(float(np.mean(final.u[1:22, 0])) - 2.4) <= 0.15
    assert abs(float(np.mean(final.v[0, 1:22])) - 1.6) <= 0.15
    assert np.all(np.isnan(final.u[1:22, 22]))
    assert np.all(np.isnan(final.v[1:22, 22]))
    assert np.all(np.isnan(final.u[22, 1:22]))
    assert np.all(np.isnan(final.v[22, 1:22]))


def test_adaptive_reference_edge_points_track_inward_motion(edge_images):
    results = _run(edge_images, [(0.3 * k, 0.2 * k) for k in range(1, 9)],
                   adaptive_reference=True)
    final = results[-1]
    assert abs(float(np.mean(final.u[1:22, 0])) - 2.4) <= 0.15
    assert abs(float(np.mean(final.v[0, 1:22])) - 1.6) <= 0.15


def test_icgn_rejection_uses_parabola_at_full_image_edges(edge_images, monkeypatch):
    shifts = [(0.40, 0.30), (-0.40, -0.30), (0.25, 0.10)]
    expected = _run(edge_images, shifts, method="parabola", roi=None)
    refinements, edge_calls = [], []
    original_refine = OpenCVBackend._icgn_refine
    original_edge = OpenCVBackend._image_edge_axis_offset

    def observe_refine(*args, **kwargs):
        result = original_refine(*args, **kwargs)
        refinements.append((result[-2], result[-1]))
        return result

    def observe_edge(*args, **kwargs):
        edge_calls.append(1)
        return original_edge(*args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(observe_refine))
    monkeypatch.setattr(OpenCVBackend, "_image_edge_axis_offset", staticmethod(observe_edge))
    actual = _run(edge_images, shifts, method="icgn", roi=None,
                  icgn_interp="bspline5", icgn_fallback="parabola",
                  icgn_reject_zncc=2.0)
    assert refinements and edge_calls
    assert not any(converged and score >= 2.0 for score, converged in refinements)
    for (dx, dy), got, want in zip(shifts, actual, expected):
        for name, values in _normal_edges(got).items():
            reference = _normal_edges(want)[name]
            assert np.isfinite(values).all()
            assert values.dtype == reference.dtype and values.shape == reference.shape
            assert values.tobytes() == reference.tobytes(), name
            truth = dx if name.endswith("_u") else dy
            assert abs(float(np.mean(values)) - truth) <= 0.05
            assert float(np.max(np.abs(values - truth))) <= 0.30
