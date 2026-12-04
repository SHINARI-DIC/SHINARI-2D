"""IC-GN rejects a warp that folds the subset or that left a start matched in the image.

Workstation report of 2026-11-27 (SHINARI-2D 1.28.2, GPU worker 0.14.4,
quadratic IC-GN, fixed reference, 25 px subsets): at one grid point the
refinement started at the integer ZNCC peak (+66, +38) px, became worse at
every iteration after the first, and ended its 20 iterations at
(+624.89, +28.54) px with ZNCC 0.535 and a Jacobian determinant of -127.9 at
the subset centre (376 of its 625 pixels folded). Reaching the iteration cap
was accepted whenever the final ZNCC passed the 0.5 gate, so this value was
stored; the next image's value at the same point was +53.28 px.

From 1.28.3 (worker 0.14.5) a final warp is also rejected when
  A. its Jacobian determinant is zero, negative or not finite at a subset
     pixel (every call; CPU ``_icgn_warp_folds``, worker ``mark_folded``), or
  B. it started from a position matched in this image (an integer peak or a
     progressive match) and its translation moved more than 3 px along x or y
     from that start (CPU ``_icgn_moved_from_start``, worker
     ``mark_moved_from_start``). Predicted starts keep their own limits.
The iteration itself is unchanged, so an accepted value is the same as before.
"""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "gpu_worker"))

from src.core import dic_engine
from src.core.dic_engine import (
    ICGN_CANDIDATE_EXCLUSION_RADIUS, ICGN_PEAK_MOVE_LIMIT, OpenCVBackend,
    _icgn_moved_from_start, _icgn_warp_folds,
)
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry

SS = 21
HALF = SS // 2
CX = CY = 47


def _texture(seed=31, size=96):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.normal(120.0, 40.0, (size, size)).astype(np.float32), (0, 0), 1.2)


def _mirror_about_column(image, column):
    """current[y, x] = image[y, 2*column - x]; columns without a source keep their own value."""
    out = image.copy()
    for x in range(image.shape[1]):
        source = 2 * column - x
        if 0 <= source < image.shape[1]:
            out[:, x] = image[:, source]
    return out


def _translated(image, u, v):
    return cv2.warpAffine(image, np.float32([[1, 0, u], [0, 1, v]]),
                          (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def _offsets(half):
    idx = np.arange(-half, half + 1, dtype=np.float64)
    xi, eta = np.meshgrid(idx, idx)
    return xi.ravel(), eta.ravel()


def _brute_min_det(row, half):
    ux, uy, vx, vy = row[1], row[2], row[4], row[5]
    second = row[6:12] if len(row) == 12 else np.zeros(6)
    uxx, uxy, uyy, vxx, vxy, vyy = second
    low = np.inf
    for eta in range(-half, half + 1):
        for xi in range(-half, half + 1):
            j11 = 1.0 + ux + uxx * xi + uxy * eta
            j12 = uy + uxy * xi + uyy * eta
            j21 = vx + vxx * xi + vxy * eta
            j22 = 1.0 + vy + vxy * xi + vyy * eta
            low = min(low, j11 * j22 - j12 * j21)
    return low


# --------------------------------------------------------------- the rules
def test_limits_and_status_codes_agree_between_cpu_worker_and_product():
    from src.gpu import worker_client

    assert ICGN_PEAK_MOVE_LIMIT == ir.PEAK_MOVE_LIMIT == float(ICGN_CANDIDATE_EXCLUSION_RADIUS) == 3.0
    assert ir.STATUS_WARP_FOLDED == 10 and ir.STATUS_MOVED_FROM_START == 11
    assert ir.STATUS_NAMES[10] == "WARP_FOLDED" and ir.STATUS_NAMES[11] == "MOVED_FROM_START"
    assert ir.STATUS_MAX == worker_client.ICGN_STATUS_MAX == dic_engine._GPU_ICGN_STATUS_MAX == 11
    assert not ir.accepted_mask(np.array([10, 11])).any()


def test_fold_rule_affine_and_quadratic():
    xi, eta = _offsets(HALF)
    assert not _icgn_warp_folds(0.1, 0.2, -0.1, 0.05)
    assert _icgn_warp_folds(-1.0, 0.0, 0.0, 0.0)          # det 0: the subset collapses
    assert _icgn_warp_folds(-2.0, 0.0, 0.0, 0.0)          # mirror: det -1
    assert _icgn_warp_folds(0.0, 1.5, 1.5, 0.0)           # det 1 - 2.25 < 0
    assert _icgn_warp_folds(np.nan, 0.0, 0.0, 0.0)
    # Positive at the centre, folded at the left edge only (1 + u_xx * xi <= 0 at xi = -h).
    edge = (1.0 / HALF, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert not _icgn_warp_folds(0.0, 0.0, 0.0, 0.0)
    assert _icgn_warp_folds(0.0, 0.0, 0.0, 0.0, edge, xi, eta)
    gentle = (0.2 / HALF, 0.1 / HALF, -0.1 / HALF, 0.05 / HALF, 0.0, 0.1 / HALF)
    assert not _icgn_warp_folds(0.05, -0.02, 0.03, 0.01, gentle, xi, eta)
    assert _icgn_warp_folds(0.0, 0.0, 0.0, 0.0, (np.inf, 0.0, 0.0, 0.0, 0.0, 0.0), xi, eta)


def test_move_rule_is_per_axis_with_the_limit_kept():
    start = (0.25, 0.0, 0.0, -0.5, 0.0, 0.0)
    assert not _icgn_moved_from_start(0.25 + 3.0, -0.5 - 3.0, start)   # exactly 3 px: kept
    assert not _icgn_moved_from_start(0.25 + 2.9, -0.5 + 2.9, start)   # 4.1 px apart, 2.9 per axis
    assert _icgn_moved_from_start(0.25 + 3.0001, -0.5, start)
    assert _icgn_moved_from_start(0.25, -0.5 - 3.0001, start)
    assert _icgn_moved_from_start(np.nan, 0.0, start)


def test_worker_min_det_matches_the_written_formula():
    rng = np.random.default_rng(7)
    rows = rng.normal(0.0, 0.3, (40, 12))
    rows[:, 6:12] *= 0.05
    low = ir.warp_min_jacobian_det(rows, HALF)
    for row, value in zip(rows, low):
        assert value == pytest.approx(_brute_min_det(row, HALF), rel=1e-12, abs=1e-12)
    affine = rows[:, :6]
    np.testing.assert_array_equal(
        ir.warp_min_jacobian_det(affine, HALF),
        (1.0 + affine[:, 1]) * (1.0 + affine[:, 5]) - affine[:, 2] * affine[:, 4])
    bad = rows[:3].copy()
    bad[0, 1] = np.nan
    bad[1, 9] = np.inf
    assert np.isnan(ir.warp_min_jacobian_det(bad, HALF)[:2]).all()
    assert np.isfinite(ir.warp_min_jacobian_det(bad, HALF)[2])


def test_cpu_and_worker_fold_decisions_agree():
    rng = np.random.default_rng(11)
    xi, eta = _offsets(HALF)
    rows = rng.normal(0.0, 0.6, (300, 12))
    rows[:, 6:12] = rng.normal(0.0, 0.08, (300, 6))
    worker = ~(ir.warp_min_jacobian_det(rows, HALF) > 0.0)
    cpu = np.array([_icgn_warp_folds(r[1], r[2], r[4], r[5], tuple(r[6:12]), xi, eta) for r in rows])
    assert worker.any() and (~worker).any()
    np.testing.assert_array_equal(cpu, worker)


def test_marking_only_touches_accepted_rows():
    status = np.array([0, 1, 8, 0, 0], dtype=np.uint8)
    p = np.zeros((5, 6))
    p[:, 1] = [-2.0, -2.0, -2.0, 0.1, 0.0]
    ir.mark_folded(status, p, HALF)
    assert status.tolist() == [10, 10, 8, 0, 0]
    status = np.array([0, 1, 8, 0, 0], dtype=np.uint8)
    p = np.zeros((5, 6))
    p[:, 0] = [3.5, 0.0, 9.0, 3.0, 9.0]
    p[:, 3] = [0.0, -3.5, 0.0, -3.0, 0.0]
    ir.mark_moved_from_start(status, p, np.zeros((5, 6)), np.array([3.0, 3.0, 3.0, 3.0, np.inf]))
    assert status.tolist() == [11, 11, 8, 0, 0]


# ------------------------------------------------- the rules in the solvers
@pytest.mark.parametrize("shape", ["affine", "quadratic"])
def test_cpu_rejects_a_mirror_match_although_its_zncc_is_one(shape):
    """An exact match through a mirror warp: ZNCC 1, determinant -1 everywhere."""
    reference = _texture()
    current = _mirror_about_column(reference, CX)
    precomp = OpenCVBackend._icgn_precompute_at(reference, CX, CY, SS, shape)
    prepared = OpenCVBackend._icgn_prepare_frame(current, "bspline5")
    start = (0.0, -2.0, 0.0, 0.0, 0.0, 0.0) + ((0.0,) * 6 if shape == "quadratic" else ())
    quad = [] if shape == "quadratic" else None
    kw = {} if quad is None else {"quad_out": quad}
    u, v, ux, uy, vx, vy, zncc, ok = OpenCVBackend._icgn_refine(
        precomp, prepared, float(CX), float(CY), start, 20, 1.0e-2, "bspline5", **kw)
    assert ux == pytest.approx(-2.0, abs=1e-6) and abs(u) < 1e-6
    assert not ok and zncc == 0.0


@pytest.mark.parametrize("shape", ["affine", "quadratic"])
def test_cpu_still_accepts_an_ordinary_subpixel_match(shape):
    reference = _texture()
    current = _translated(reference, 0.3, -0.2)
    precomp = OpenCVBackend._icgn_precompute_at(reference, CX, CY, SS, shape)
    prepared = OpenCVBackend._icgn_prepare_frame(current, "bspline5")
    quad = [] if shape == "quadratic" else None
    kw = {} if quad is None else {"quad_out": quad}
    u, v, *_rest, zncc, ok = OpenCVBackend._icgn_refine(
        precomp, prepared, float(CX), float(CY), (0.0,) * 6, 20, 1.0e-2, "bspline5", **kw)
    assert ok and zncc > 0.99
    assert u == pytest.approx(0.3, abs=0.05) and v == pytest.approx(-0.2, abs=0.05)


@pytest.mark.parametrize("shape", ["affine", "quadratic"])
def test_worker_reference_marks_the_mirror_match_folded(shape):
    reference = _texture().astype(np.float64)
    current = _mirror_about_column(reference.astype(np.float32), CX)
    settings = ir.ICGNSettings(shape=shape, seed_retry=False)
    cx = np.array([CX, CX], dtype=np.int64)
    cy = np.array([CY, CY], dtype=np.int64)
    precomp = ir.prepare_reference(reference, cx, cy, SS, shape=shape)
    prepared = ir.prepare_current(current, "bspline5")
    width = ir.p_width(shape)
    start = np.zeros((2, width))
    start[0, 1] = -2.0                      # row 0: the mirror warp
    result = ir.refine_batch(prepared, current.shape, settings, precomp, np.array([0, 1]),
                             cx.astype(np.float64), cy.astype(np.float64), start,
                             np.ones(2, dtype=bool))
    assert result.status[0] == ir.STATUS_WARP_FOLDED
    assert result.zncc[0] > 0.999            # the score is kept for the record
    # Row 1 starts without deformation on the same mirrored image: whatever it
    # ends on, an accepted row does not fold.
    if ir.accepted_mask(result.status[1:2])[0]:
        assert ir.warp_min_jacobian_det(result.p[1:2], HALF)[0] > 0.0


# -------------------------------------------------- the start-distance wiring
def _icgn_tuple(shape="affine", interp="bspline3"):
    return (20, 1.0e-2, 0.5, interp, "nan", shape)


def test_first_pass_rejects_a_refinement_that_left_the_integer_peak(monkeypatch):
    reference = _texture()
    prepared = OpenCVBackend._icgn_prepare_frame(reference, "bspline3")
    answers = []

    def refine(precomp, curr, x0, y0, p_init, *args, **kwargs):
        return answers[-1]

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    for (u, v), expected in (((3.5, 0.0), False), ((0.0, -3.01), False),
                             ((3.0, -3.0), True), ((0.4, 0.2), True)):
        answers.append((u, v, 0.0, 0.0, 0.0, 0.0, 0.99, True))
        detail = OpenCVBackend._tplmatch_one_icgn_detail(
            0, float(CX), float(CY), reference, reference, HALF, SS, 5,
            reference.shape[0], reference.shape[1], prepared, _icgn_tuple())
        assert detail[1] is expected, (u, v)


def test_progressive_refinement_keeps_the_match_when_it_moved_away(monkeypatch):
    reference = _texture()
    prepared = OpenCVBackend._icgn_prepare_frame(reference, "bspline3")
    seed = (12.4, -7.6)
    answers = []

    def refine(precomp, curr, x0, y0, p_init, *args, **kwargs):
        assert p_init[0] == seed[0] and p_init[3] == seed[1]
        return answers[-1]

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    answers.append((seed[0] + 3.2, seed[1], 0.0, 0.0, 0.0, 0.0, 0.99, True))
    assert OpenCVBackend._progressive_icgn_refine_one(
        float(CX), float(CY), reference, prepared, SS, seed, _icgn_tuple()) is None
    assert OpenCVBackend._progressive_icgn_refine_warp(
        float(CX), float(CY), reference, prepared, SS, seed, _icgn_tuple()) is None
    answers.append((seed[0] + 2.8, seed[1] - 2.8, 0.0, 0.0, 0.0, 0.0, 0.99, True))
    assert OpenCVBackend._progressive_icgn_refine_one(
        float(CX), float(CY), reference, prepared, SS, seed, _icgn_tuple()) is not None
    assert OpenCVBackend._progressive_icgn_refine_warp(
        float(CX), float(CY), reference, prepared, SS, seed, _icgn_tuple()) is not None


def test_competing_peak_that_left_its_peak_cannot_win(monkeypatch):
    reference = _texture()
    prepared = OpenCVBackend._icgn_prepare_frame(reference, "bspline5")
    precomp = OpenCVBackend._icgn_precompute_at(reference, CX, CY, SS, "affine")
    # Rank 1 at (10, 10); a competing peak 5 px away, outside the distinct-peak box.
    res = np.zeros((21, 21), dtype=np.float32)
    res[10, 10] = 0.95
    res[10, 15] = 0.94
    answers = []

    def refine(precomp, curr, x0, y0, p_init, *args, **kwargs):
        return answers[-1]

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    args = (res, (10, 10), 0.95, 0, 0, HALF, 96, 96, (False,) * 4, precomp, prepared,
            _icgn_tuple(interp="bspline5"), 0.95)
    answers.append((3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.999, True))
    state, best = OpenCVBackend._icgn_candidate_switch(*args)
    assert state == 1 and best is None
    answers.append((0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.999, True))
    state, best = OpenCVBackend._icgn_candidate_switch(*args)
    assert state == 2 and best[2] == 0.5


def test_carried_start_keeps_its_own_limit(monkeypatch):
    """A carried start is a prediction: only the existing search-range limit applies."""
    reference = _texture()
    prepared = OpenCVBackend._icgn_prepare_frame(reference, "bspline3")
    calls = []

    def refine(precomp, curr, x0, y0, p_init, *args, **kwargs):
        calls.append(p_init)
        return (p_init[0] + 5.0, p_init[3], 0.0, 0.0, 0.0, 0.0, 0.99, True)

    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(refine))
    context = {
        "poi0": np.array([[float(CX), float(CY)]]), "half": HALF, "sr": 10,
        "H": 96, "W": 96, "icgn": _icgn_tuple(), "init_warp": np.array([[2.0, 1.0, 0, 0, 0, 0]]),
        "curr_f32": prepared,
    }
    row = dic_engine._carryover_start(0, context, object())
    assert calls and row is not None and row[3] == pytest.approx(7.0)


def test_worker_first_pass_marks_moved_rows():
    n = 3
    centers = np.array([[30.0, 30.0], [42.0, 30.0], [54.0, 30.0]])
    geometry = ZNCCGeometry(subset_size=SS, search_range=6)
    compact = CompactZNCCResult(
        peak_x=np.full(n, 6), peak_y=np.full(n, 6), score=np.full(n, 0.9, dtype=np.float32),
        cross=np.tile(np.array([.9, .5, .6, .45, .65], dtype=np.float32), (n, 1)),
        valid=np.ones(n, dtype=bool), actual_device="cpu", chunk_size=n, kernel_ms=0.0,
        response_bounds=np.tile(np.array([0, 13, 0, 13], dtype=np.int32), (n, 1)))
    precomp = ir.prepare_reference(np.asarray(_texture(), dtype=np.float64),
                                   centers[:, 0].astype(np.int64), centers[:, 1].astype(np.int64), SS)
    moves = np.array([[3.5, 0.0], [0.0, -3.0], [-0.4, 0.2]])

    def refine(prepared, shape, settings, precomp, rows, ox, oy, initial, valid, *, backend):
        p = np.array(initial, dtype=np.float64, copy=True)
        p[:, 0] += moves[rows, 0]
        p[:, 3] += moves[rows, 1]
        m = len(rows)
        return ir.RefineResult(p, np.full(m, 0.99), np.full(m, 4, dtype=np.int32),
                               np.zeros(m, dtype=np.uint8), np.ones(m, dtype=bool))

    settings = ir.ICGNSettings(seed_retry=False)
    result = ir.run_fixed_reference_icgn(compact, geometry, centers, precomp, None, (96, 96),
                                         settings, refine=refine, grid_shape=(1, 3))
    assert result.status.tolist() == [ir.STATUS_MOVED_FROM_START, 0, 0]
    rows = ir.rows_from_result(result, centers, precomp.center_x, precomp.center_y)
    assert np.isnan(rows[0, 1:10]).all() and rows[0, 10] == ir.STATUS_MOVED_FROM_START
    assert rows[1, 2] == pytest.approx(-3.0) and rows[2, 1] == pytest.approx(-0.4)


# ------------------------------------------- a pair with deliberately wrong peaks
@pytest.mark.parametrize("shape", ["quadratic", "affine"])
def test_gates_remove_wrong_values_only_where_the_texture_was_replaced(monkeypatch, shape):
    """The wrong-peak pair of the candidate-switch tests, fixed reference.

    A uniform translation of (0.45, 0.37) px with six noisy copies pasted 17 px
    right and 9 px up of six grid points; where a copy lands, the true texture
    is gone and no correct match exists. Measured on the Workstation
    (2026-11-30): the gates removed 18 (quadratic) and 4 (affine) values there,
    16 and 4 of them wrong by more than 0.4 px, and changed nothing elsewhere.
    """
    from dataclasses import replace

    from src.core.dic_engine import DICEngine, DICParameters
    from tests.icgn_candidate_support import (
        WRONG_PEAK_ROI, make_wrong_peak_pair, wrong_peak_centers, wrong_peak_neighborhood_mask,
    )

    reference = make_wrong_peak_pair(())[0]
    centers = wrong_peak_centers(reference)
    reference, current, shift = make_wrong_peak_pair(centers)
    params = DICParameters(subset_size=9, step_size=5, search_range=45, subpixel_method="icgn",
                           icgn_interp="bspline5", icgn_shape=shape, n_workers=1,
                           extra={"intensity_mode": "native"})

    def displacements():
        engine = DICEngine(replace(params))
        try:
            engine.set_reference_image(reference, WRONG_PEAK_ROI)
            poi0 = engine._backend._poi0.copy()
            result = engine.process_frame(current)
            return poi0, np.asarray(result.displacements, dtype=np.float64).reshape(-1, 2)
        finally:
            engine.close()

    poi0, with_gates = displacements()
    monkeypatch.setattr(dic_engine, "_icgn_warp_folds", lambda *args, **kwargs: False)
    monkeypatch.setattr(dic_engine, "_icgn_moved_from_start", lambda *args, **kwargs: False)
    _, without_gates = displacements()
    near = wrong_peak_neighborhood_mask(poi0[:, 0], poi0[:, 1], centers)
    # Away from the copies every value, valid or missing, is the same bit for bit.
    assert with_gates[~near].tobytes() == without_gates[~near].tobytes()
    truth = np.asarray(shift, dtype=np.float64)

    def wrong(disp):
        valid = np.all(np.isfinite(disp), axis=1)
        return int(np.count_nonzero(valid & (np.linalg.norm(disp - truth, axis=1) > 1.0)))

    removed = np.all(np.isfinite(without_gates), axis=1) & ~np.all(np.isfinite(with_gates), axis=1)
    assert removed.any() and not (removed & ~near).any()
    assert wrong(with_gates) < wrong(without_gates)


# ------------------------------- the retry recovers a point the gates refused
_SECOND = (4.0e-4, -2.0e-4, 3.0e-4, -3.0e-4, 2.0e-4, -4.0e-4)
_SHIFT = (2.6, -3.4)


def _speckle_u8(size, seed):
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _quadratic_field(points, size):
    c = (size - 1) / 2.0
    dx, dy = points[:, 0] - c, points[:, 1] - c
    s = _SECOND
    u = _SHIFT[0] + .5 * s[0] * dx * dx + s[1] * dx * dy + .5 * s[2] * dy * dy
    v = _SHIFT[1] + .5 * s[3] * dx * dx + s[4] * dx * dy + .5 * s[5] * dy * dy
    return np.column_stack([u, v])


def _curved_u8(image):
    """``image`` under the quadratic field (reference point X moves to X + u(X))."""
    from scipy.ndimage import map_coordinates, spline_filter

    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = xx.copy(), yy.copy()
    for _ in range(50):
        uv = _quadratic_field(np.column_stack([x.ravel(), y.ravel()]), w)
        x = xx - uv[:, 0].reshape(h, w)
        y = yy - uv[:, 1].reshape(h, w)
    coefficients = spline_filter(image.astype(np.float64), order=5, mode="mirror")
    out = map_coordinates(coefficients, (y, x), order=5, mode="mirror", prefilter=False)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def test_worker_refuses_a_wrong_peak_start_and_rescues_the_point_from_neighbours():
    """Four interior points get an integer peak 7 px right and 6 px up of the true one.

    Their first-pass refinement cannot end on a usable match near the start;
    the neighbour-seeded retry, predicted through the neighbours' quadratic
    warps, then recovers all four at the true displacement.
    """
    from dataclasses import replace

    from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher

    size, subset, search = 256, 13, 12
    reference = _speckle_u8(size, 9).astype(np.float32)
    current = _curved_u8(reference.astype(np.uint8)).astype(np.float32)
    coords = np.arange(48, 209, 8, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords)
    centers = np.column_stack([gx.ravel(), gy.ravel()])
    geometry = ZNCCGeometry(subset_size=subset, search_range=search)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    wrong = np.array([5 * gx.shape[1] + 5, 8 * gx.shape[1] + 12, 12 * gx.shape[1] + 7,
                      15 * gx.shape[1] + 15])
    px = np.array(compact.peak_x, copy=True)
    py = np.array(compact.peak_y, copy=True)
    px[wrong] += 7
    py[wrong] -= 6
    assert np.all((px[wrong] > 0) & (px[wrong] < 2 * search) & (py[wrong] > 0) & (py[wrong] < 2 * search))
    bad = replace(compact, peak_x=px, peak_y=py)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    pre = ir.prepare_reference(reference.astype(np.float64), tx, ty, subset, shape="quadratic")
    prepared = ir.prepare_current(current, "bspline5")
    settings = ir.ICGNSettings(shape="quadratic", seed_retry=True)
    result = ir.run_fixed_reference_icgn(bad, geometry, centers, pre, prepared, current.shape,
                                         settings, grid_shape=gx.shape)
    rows = ir.rows_from_result(result, centers, tx, ty)
    error = np.linalg.norm(rows[:, 1:3] - _quadratic_field(centers, size), axis=1)
    assert result.rescued >= len(wrong)
    assert ir.accepted_mask(result.status).all()
    assert np.all(error[wrong] < 0.05) and np.all(error < 0.05), error[wrong]
