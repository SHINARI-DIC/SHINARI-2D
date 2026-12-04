"""The faster correction and strain kernels return the original bytes.

``_median_3x3`` (correction outlier check) and ``lsq_plane_gradients`` (strain
plane fit) were rewritten for speed: a median network for NaN-free interior
windows, a closed-form determinant, and one set of weights and normal matrices
shared by u and v when they have the same finite samples. The functions below
are verbatim copies of the previous implementations (commit 098dc5c0); every
output must match them byte for byte, including signed zeros, NaN, inf, ties,
borders and error types. Inputs are synthetic.
"""
from __future__ import annotations

import itertools
import warnings

import cv2
import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from src.core import correction, dic_engine
from src.core.dic_engine import (
    _displacement_gradients,
    _strain_axis_steps,
    lsq_plane_gradients,
    lsq_plane_gradients_pair,
)


# ---------------------------------------------------------------- previous code
def _reference_median_3x3(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float64)
    padded = np.pad(a, 1, mode="symmetric")
    windows = sliding_window_view(padded, (3, 3))
    flat = windows.reshape(a.shape[0], a.shape[1], 9)
    if not np.isnan(a).any():
        return np.median(flat, axis=-1)
    flat_rows = flat.reshape(-1, 9)
    nan_rows = np.isnan(flat_rows).any(axis=1)
    medians = np.empty(flat_rows.shape[0], dtype=np.float64)
    medians[~nan_rows] = np.median(flat_rows[~nan_rows], axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians[nan_rows] = np.nanmedian(flat_rows[nan_rows], axis=-1)
    return medians.reshape(a.shape)


def _reference_lsq_plane_gradients(f, step, window):
    f64 = np.asarray(f, dtype=np.float64)
    rows, cols = f64.shape
    k = int(window) // 2
    dx = np.arange(-k, k + 1, dtype=np.float64)
    kx = np.tile(dx, (2 * k + 1, 1))
    ky = kx.T
    ones = np.ones_like(kx)

    valid = np.isfinite(f64)
    w = valid.astype(np.float64)
    fz = np.where(valid, f64, 0.0)

    def _corr(img, kern):
        return cv2.filter2D(img, cv2.CV_64F, kern,
                            borderType=cv2.BORDER_CONSTANT)

    s00 = _corr(w, ones)
    s10 = _corr(w, kx)
    s01 = _corr(w, ky)
    s20 = _corr(w, kx * kx)
    s11 = _corr(w, kx * ky)
    s02 = _corr(w, ky * ky)
    b0 = _corr(fz, ones)
    b1 = _corr(fz, kx)
    b2 = _corr(fz, ky)

    a_mat = np.empty((rows * cols, 3, 3), dtype=np.float64)
    a_mat[:, 0, 0] = s00.ravel()
    a_mat[:, 0, 1] = s10.ravel()
    a_mat[:, 0, 2] = s01.ravel()
    a_mat[:, 1, 0] = s10.ravel()
    a_mat[:, 1, 1] = s20.ravel()
    a_mat[:, 1, 2] = s11.ravel()
    a_mat[:, 2, 0] = s01.ravel()
    a_mat[:, 2, 1] = s11.ravel()
    a_mat[:, 2, 2] = s02.ravel()
    rhs = np.stack([b0.ravel(), b1.ravel(), b2.ravel()], axis=1)

    det = np.linalg.det(a_mat)
    solvable = (s00.ravel() >= 3.0) & (np.abs(det) > 0.5)

    dfdx = np.full(rows * cols, np.nan, dtype=np.float64)
    dfdy = np.full(rows * cols, np.nan, dtype=np.float64)
    if np.any(solvable):
        sol = np.linalg.solve(a_mat[solvable], rhs[solvable][..., None])[..., 0]
        row_step, column_step = _strain_axis_steps(step)
        dfdx[solvable] = sol[:, 1] / column_step
        dfdy[solvable] = sol[:, 2] / row_step
    return dfdy.reshape(rows, cols), dfdx.reshape(rows, cols)


# ---------------------------------------------------------------- helpers
def _outcome(fn, *args):
    try:
        return "ok", fn(*args)
    except Exception as exc:
        return "error", type(exc).__name__


def _assert_same(old, new):
    assert old[0] == new[0], (old, new)
    if old[0] == "error":
        assert old[1] == new[1]
        return
    a = old[1] if isinstance(old[1], tuple) else (old[1],)
    b = new[1] if isinstance(new[1], tuple) else (new[1],)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert x.tobytes() == y.tobytes()


def _median_cases():
    rng = np.random.default_rng(20261029)
    huge = np.finfo(np.float64).max
    for shape in [(1, 1), (1, 7), (7, 1), (2, 2), (2, 9), (3, 3), (3, 4), (4, 3), (6, 5), (31, 47)]:
        size = int(np.prod(shape))
        nan = rng.normal(size=shape)
        nan.flat[rng.integers(0, size, size=max(1, size // 6))] = np.nan
        special = rng.normal(size=shape)
        special.flat[rng.integers(0, size, size=max(1, size // 4))] = rng.choice(
            [np.inf, -np.inf, np.nan, 0.0, -0.0], size=max(1, size // 4))
        yield from {
            "random": rng.normal(size=shape),
            "ties": rng.integers(-2, 3, size=shape).astype(np.float64),
            "signed_zero": rng.choice([0.0, -0.0, 1.0, -1.0], size=shape),
            "only_zeros": rng.choice([0.0, -0.0], size=shape),
            "nan": nan,
            "special": special,
            "all_nan": np.full(shape, np.nan),
            "constant": np.full(shape, 3.25),
            "negative_zero": np.full(shape, -0.0),
            "float32": rng.normal(size=shape).astype(np.float32),
            "subnormal": rng.normal(size=shape) * 1e-310,
            "huge": rng.choice([huge, -huge, 1.0], size=shape),
        }.items()


# ---------------------------------------------------------------- median
def test_median_network_selects_the_fifth_value_of_every_order():
    """All 9! orders of nine distinct values, and all 512 zero/one inputs."""
    orders = np.array(list(itertools.permutations(range(9))), dtype=np.float64)
    median = correction._median9_network(orders[:, i] for i in range(9))
    assert np.array_equal(median, np.full(len(orders), 4.0))
    bits = np.array(list(itertools.product([0.0, 1.0], repeat=9)))
    median = correction._median9_network(bits[:, i] for i in range(9))
    assert np.array_equal(median, (bits.sum(axis=1) >= 5).astype(np.float64))


@pytest.mark.parametrize("case", list(_median_cases()), ids=lambda case: f"{case[0]}{case[1].shape}")
def test_median_3x3_matches_the_original_bytes(case):
    _name, field = case
    _assert_same(_outcome(_reference_median_3x3, field), _outcome(correction._median_3x3, field))


def test_median_3x3_every_zero_one_centre_window_and_signed_zero_ties():
    for bits in itertools.product([0.0, 1.0], repeat=9):
        field = np.full((5, 5), 0.5)
        field[1:4, 1:4] = np.reshape(bits, (3, 3))
        _assert_same(_outcome(_reference_median_3x3, field), _outcome(correction._median_3x3, field))
    # A zero median tied between +0.0 and -0.0 keeps the original sign choice.
    for signs in itertools.product([0.0, -0.0], repeat=5):
        field = np.full((5, 5), 7.0)
        field[1:4, 1:4] = np.array([*signs, 1.0, 2.0, -1.0, -2.0]).reshape(3, 3)
        _assert_same(_outcome(_reference_median_3x3, field), _outcome(correction._median_3x3, field))


@pytest.mark.parametrize("field", [np.empty((0, 5)), np.empty((4, 0)), np.arange(7.0),
                                   np.zeros((2, 3, 4))], ids=["no_rows", "no_cols", "1d", "3d"])
def test_median_3x3_rejects_the_same_inputs(field):
    _assert_same(_outcome(_reference_median_3x3, field), _outcome(correction._median_3x3, field))


# ---------------------------------------------------------------- plane fit
def _plane_cases():
    rng = np.random.default_rng(1029)
    for shape in [(3, 3), (3, 7), (5, 4), (12, 12), (23, 31)]:
        base = rng.normal(size=shape)
        yield f"full{shape}", base, base * 0.5 + 1.0
        for fraction in (0.05, 0.4, 0.9):
            mask = rng.random(shape) < fraction
            u = base.copy()
            u[mask] = np.nan
            v = rng.normal(size=shape)
            v[mask] = np.nan
            yield f"same_mask{fraction}{shape}", u, v
            other = v.copy()
            other[rng.random(shape) < fraction] = np.inf
            yield f"different_mask{fraction}{shape}", u, other
        column = np.full(shape, np.nan)
        column[:, shape[1] // 2] = 1.0
        yield f"collinear{shape}", column, column.copy()
        yield f"signed_zero{shape}", rng.choice([0.0, -0.0], size=shape), rng.choice([0.0, -0.0], size=shape)
        yield f"float32{shape}", base.astype(np.float32), (2 * base).astype(np.float32)
        yield f"all_nan{shape}", np.full(shape, np.nan), np.full(shape, np.nan)


@pytest.mark.parametrize("window", [3, 5, 7, 9, 15])
@pytest.mark.parametrize("step", [1.0, 5, (2.0, 3.5)], ids=["1", "5", "pair"])
def test_plane_gradients_and_pair_match_the_original_bytes(window, step):
    for _name, u, v in _plane_cases():
        old_u = _outcome(_reference_lsq_plane_gradients, u, step, window)
        old_v = _outcome(_reference_lsq_plane_gradients, v, step, window)
        _assert_same(old_u, _outcome(lsq_plane_gradients, u, step, window))
        joined = (("ok", (*old_u[1], *old_v[1])) if old_u[0] == old_v[0] == "ok"
                  else (old_u if old_u[0] == "error" else old_v))
        _assert_same(joined, _outcome(lsq_plane_gradients_pair, u, v, step, window))


@pytest.mark.parametrize("window", [3, 5])
def test_closed_form_solvability_matches_every_3x3_validity_pattern(window):
    """Every finite-sample pattern of a 3x3 block, inside the field and at a corner."""
    values = 1.0 + np.arange(9.0).reshape(3, 3)
    for bits in itertools.product([False, True], repeat=9):
        mask = np.reshape(bits, (3, 3))
        for corner in (False, True):
            field = np.full((7, 7), np.nan)
            block = (slice(0, 3), slice(0, 3)) if corner else (slice(2, 5), slice(2, 5))
            field[block] = np.where(mask, values, np.nan)
            _assert_same(_outcome(_reference_lsq_plane_gradients, field, 1.0, window),
                         _outcome(lsq_plane_gradients, field, 1.0, window))


def test_displacement_gradients_share_the_pair_without_changing_bytes(monkeypatch):
    rng = np.random.default_rng(5)
    u = rng.normal(size=(19, 23)).astype(np.float32)
    v = rng.normal(size=(19, 23)).astype(np.float32)
    u[3, 4] = v[3, 4] = np.nan
    calls = []
    original = dic_engine.lsq_plane_gradients_pair

    def counted(*args):
        calls.append(args[3])
        return original(*args)

    monkeypatch.setattr(dic_engine, "lsq_plane_gradients_pair", counted)
    du_dx, du_dy, dv_dx, dv_dy = _displacement_gradients(u, v, (2.0, 3.0), strain_window=5)
    assert calls == [5]
    old_du_dy, old_du_dx = _reference_lsq_plane_gradients(u, (2.0, 3.0), 5)
    old_dv_dy, old_dv_dx = _reference_lsq_plane_gradients(v, (2.0, 3.0), 5)
    _assert_same(("ok", (old_du_dx, old_du_dy, old_dv_dx, old_dv_dy)),
                 ("ok", (du_dx, du_dy, dv_dx, dv_dy)))
