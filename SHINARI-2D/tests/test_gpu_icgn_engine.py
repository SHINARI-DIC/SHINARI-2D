"""The engine preserves CPU IC-GN field types and numerical agreement.

CPU-only: a fake provider computes 12-column rows with the worker's reference
pipeline (OpenCV integer peaks + ``icgn_reference``), the engine stores them
through ``_store_provider_icgn_rows``, and compares the stored arrays with
the plain CPU IC-GN engine. Float32 fields match bit for bit; float64 affine
quantities and their derived strains use an absolute tolerance of 1e-12.
Rejected-point masks and optional-field presence must agree exactly.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ref
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher


RESULT_FIELDS = (
    "displacements", "correlation", "grid_x", "grid_y",
    "exx", "eyy", "exy", "inplane_jacobian",
    "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
)


def _speckle(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _warp(image, shift, affine=(0.0, 0.0, 0.0, 0.0)):
    a = np.float32([[1.0 + affine[0], affine[1], shift[0]], [affine[2], 1.0 + affine[3], shift[1]]])
    return cv2.warpAffine(image, a, image.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


class _ReferenceICGNProvider:
    """Fake GPU provider: OpenCV integer peaks + the worker's IC-GN reference."""

    supports_icgn = True
    provides_affine_gradients = True

    def __init__(self, params: DICParameters) -> None:
        self.params = params
        self.reference = None
        self.centers = None
        self.closed = False

    def initialize(self, reference_image, subset_centers, params) -> None:
        self.reference = np.asarray(reference_image).copy()
        self.centers = np.asarray(subset_centers, dtype=np.float64).copy()
        self.grid_shape = ref.grid_shape_from_centers(self.centers)

    def match_rows(self, current_image, *, subpixel_method):
        assert subpixel_method == "icgn"
        params = self.params
        geometry = ZNCCGeometry(params.subset_size, params.search_range)
        with OpenCVCPUZNCCMatcher(self.reference, self.centers, geometry, n_workers=1) as matcher:
            compact = matcher.match(np.asarray(current_image))
        tx = np.rint(self.centers[:, 0]).astype(np.int64)
        ty = np.rint(self.centers[:, 1]).astype(np.int64)
        pre = ref.prepare_reference(self.reference, tx, ty, params.subset_size)
        prepared = ref.prepare_current(current_image, params.icgn_interp, backend="opencv")
        settings = ref.ICGNSettings(
            interpolation=params.icgn_interp, max_iter=params.icgn_max_iter,
            conv_tol=params.icgn_conv_tol, reject_zncc=params.icgn_reject_zncc,
            seed_retry=params.icgn_seed_retry, seed_retry_max_dev=params.icgn_seed_retry_max_dev,
        )
        result = ref.run_fixed_reference_icgn(
            compact, geometry, self.centers, pre, prepared, self.reference.shape,
            settings, grid_shape=self.grid_shape, backend="opencv",
        )
        self.last_result = result
        return ref.rows_from_result(result, self.centers, tx, ty)

    def match(self, current_image, *, subpixel_method):
        return (tuple(float(v) for v in row) for row in self.match_rows(current_image, subpixel_method=subpixel_method))

    @property
    def execution_record(self):
        return {"provider": "reference-icgn"}

    def close(self) -> None:
        self.closed = True


def _params(subset, search, interp, seed_retry, strain_source, **overrides):
    return DICParameters(
        method="TplMatch", subset_size=subset, step_size=8, search_range=search,
        update_reference=False, subpixel_method="icgn", icgn_interp=interp,
        icgn_fallback="nan", icgn_seed_retry=seed_retry, n_workers=1, use_gpu=False,
        strain_source=strain_source, **overrides,
    )


def _run(params, reference, current, provider=None):
    engine = DICEngine(params, zncc_provider=provider)
    try:
        engine.set_reference_image(reference, (0, 0) + reference.shape[::-1])
        return engine.process_frame(current)
    finally:
        engine.close()


def _assert_bit_identical(cpu, via):
    """float32 result arrays must match bitwise; float64 affine quantities
    (and strains derived from them) only to round-off, because the worker
    inverts the Hessian by Gauss-Jordan while the CPU uses LAPACK."""
    for name in RESULT_FIELDS:
        a = getattr(cpu, name)
        b = getattr(via, name)
        if a is None or b is None:
            assert a is b, name
            continue
        a = np.ascontiguousarray(a)
        b = np.ascontiguousarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype, name
        if a.dtype == np.float64:
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=name)
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=name)
        else:
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=name)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("seed_retry,strain_source", [(False, "grid"), (True, "grid"), (True, "icgn_affine")])
def test_provider_icgn_rows_reproduce_cpu_engine_bits(interp, seed_retry, strain_source):
    reference = _speckle(224, 21)
    current = _warp(reference, (0.37, -0.21))
    params = _params(21, 12, interp, seed_retry, strain_source)
    cpu = _run(params, reference, current)
    via = _run(params, reference, current, _ReferenceICGNProvider(params))
    assert np.isfinite(cpu.displacements).all()
    _assert_bit_identical(cpu, via)
    if strain_source == "icgn_affine":
        assert cpu.strain_from_affine and via.strain_from_affine


@pytest.mark.parametrize("seed_retry", [False, True])
def test_provider_icgn_rows_reproduce_rejections_and_boundary_semantics(seed_retry):
    reference = _speckle(224, 23)
    current = _warp(reference, (2.6, -3.4), affine=(0.004, 0.002, -0.001, -0.003))
    params = _params(17, 50, "bspline5", seed_retry, "icgn_affine" if seed_retry else "grid")
    cpu = _run(params, reference, current)
    provider = _ReferenceICGNProvider(params)
    via = _run(params, reference, current, provider)
    assert not np.isfinite(cpu.displacements).all()  # rejections present
    _assert_bit_identical(cpu, via)
    assert provider.closed


def test_icgn_provider_requires_nan_fallback_and_support_flag():
    params = DICParameters(
        method="TplMatch", subset_size=21, step_size=8, search_range=12,
        subpixel_method="icgn", icgn_fallback="parabola", n_workers=1,
    )
    with pytest.raises(ValueError):
        DICEngine(params, zncc_provider=_ReferenceICGNProvider(params))

    class _NoICGN(_ReferenceICGNProvider):
        supports_icgn = False

    params_ok = DICParameters(
        method="TplMatch", subset_size=21, step_size=8, search_range=12,
        subpixel_method="icgn", icgn_fallback="nan", n_workers=1,
    )
    with pytest.raises(ValueError):
        DICEngine(params_ok, zncc_provider=_NoICGN(params_ok))
    DICEngine(params_ok, zncc_provider=_ReferenceICGNProvider(params_ok)).close()


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
def test_provider_icgn_rows_reproduce_rescued_points_bits(interp):
    """Points rescued by the neighbour-seeded retry must be stored exactly like
    the CPU retry pass (float64 difference rounded once to float32)."""
    reference = _speckle(224, 31)
    current = _warp(reference, (0.3, 0.2), affine=(0.006, 0.0, 0.0, 0.006))
    # One iteration and a strict gate reject many first-pass points; the
    # retry then rescues a large share of them from accepted neighbours.
    params = _params(21, 12, interp, True, "icgn_affine", icgn_max_iter=1, icgn_reject_zncc=0.99)
    cpu = _run(params, reference, current)
    provider = _ReferenceICGNProvider(params)
    via = _run(params, reference, current, provider)
    assert provider.last_result.rescued > 0
    assert provider.last_result.retry_rounds > 0
    _assert_bit_identical(cpu, via)


# --------------------------------------------------------------------------
# Malformed provider results
# --------------------------------------------------------------------------

FORMAT_12 = "GPU照合結果の形式が不正です（各点は12要素が必要です）。"
POINT_COUNT = "GPU照合結果の点数が参照画像の格子点数と一致しません。"
POINT_ORDER = "GPU照合結果の点番号または順序が不正です。"
NOT_A_NUMBER = "GPU照合結果に数値でない値が含まれています。"
ACCEPT_REJECT = "GPU照合結果の採否の情報が不正です。"


class _SyntheticICGNProvider:
    """Fake GPU provider: zero-displacement IC-GN rows, optionally damaged."""

    supports_icgn = True
    provides_affine_gradients = True

    def __init__(self, damage=None) -> None:
        self.damage = damage
        self.centers = None
        self.match_calls = 0
        self.closed = False

    def initialize(self, reference_image, subset_centers, params) -> None:
        self.centers = np.asarray(subset_centers, dtype=np.float64).copy()

    def _rows(self) -> np.ndarray:
        count = len(self.centers)
        rows = np.zeros((count, 12), dtype=np.float64)
        rows[:, 0] = np.arange(count)
        rows[:, 3:5] = self.centers
        rows[:, 5] = 1.0   # zncc
        rows[:, 11] = 1.0  # iterations; status stays 0 (accepted)
        return rows

    def match_rows(self, current_image, *, subpixel_method):
        assert subpixel_method == "icgn"
        rows = self._rows()
        return rows if self.damage is None else self.damage(rows)

    def match(self, current_image, *, subpixel_method):
        self.match_calls += 1
        return (
            (index, 0.0, 0.0, float(x), float(y), 1.0)
            for index, (x, y) in enumerate(self.centers)
        )

    def close(self) -> None:
        self.closed = True


class _TupleOnlyICGNProvider(_SyntheticICGNProvider):
    """Declares IC-GN support but offers only the six-value tuples of match()."""

    match_rows = None  # type: ignore[assignment]


def _six_columns(rows):
    return rows[:, :6].copy()


def _thirteen_columns(rows):
    return np.hstack([rows, np.zeros((len(rows), 1))])


def _flat(rows):
    return rows.ravel()


def _ragged_list(rows):
    table = [list(row) for row in rows]
    table[-1] = table[-1][:11]
    return table


def _missing_row(rows):
    return rows[:-1].copy()


def _swapped_points(rows):
    rows[[0, 1], 0] = rows[[1, 0], 0]
    return rows


def _status_above_range(rows):
    rows[0, 10] = 10.0
    return rows


def _status_below_range(rows):
    rows[0, 10] = -1.0
    return rows


def _values_in_rejected_row(rows):
    rows[0, 10] = 5.0  # rejected, but columns 1..9 stay finite
    return rows


def _text_value(rows):
    table = [list(row) for row in rows]
    table[0][1] = "abc"
    return table


def _nan_in_accepted_row(rows):
    rows[0, 3] = np.nan
    return rows


def _infinity_in_rejected_row(rows):
    rows[0, 1:10] = np.nan
    rows[0, 1] = np.inf
    rows[0, 10] = 5.0
    return rows


def _nonfinite_iterations(rows):
    rows[0, 11] = np.nan
    return rows


def _fractional_iterations(rows):
    rows[0, 11] = 1.5
    return rows


def _negative_iterations(rows):
    rows[0, 11] = -1.0
    return rows


def _iterations_above_limit(rows):
    rows[0, 11] = 21.0
    return rows


def _icgn_engine_inputs():
    params = _params(21, 12, "bspline5", True, "grid")
    return params, _speckle(96, 5)


def test_synthetic_icgn_rows_are_stored():
    params, reference = _icgn_engine_inputs()
    provider = _SyntheticICGNProvider()
    result = _run(params, reference, reference, provider)
    assert np.all(result.displacements == 0.0)
    assert np.all(result.correlation == 1.0)
    assert provider.closed


def test_valid_rejected_icgn_row_is_stored_as_missing():
    def reject_first(rows):
        rows[0, 1:10] = np.nan
        rows[0, 10] = 5.0
        return rows

    params, reference = _icgn_engine_inputs()
    result = _run(params, reference, reference, _SyntheticICGNProvider(reject_first))
    displacements = result.displacements.reshape(-1, 2)
    assert np.all(np.isnan(displacements[0]))
    assert np.all(displacements[1:] == 0.0)
    assert result.correlation.reshape(-1)[0] == 0.0


@pytest.mark.parametrize("seed_retry", [False, True])
def test_search_boundary_icgn_row_stores_the_policy_correlation(seed_retry):
    def boundary_first(rows):
        rows[0, 1:10] = np.nan
        rows[0, 10] = 9.0
        return rows

    reference = _speckle(96, 5)
    params = _params(21, 12, "bspline5", seed_retry, "grid")
    result = _run(params, reference, reference, _SyntheticICGNProvider(boundary_first))
    assert np.all(np.isnan(result.displacements.reshape(-1, 2)[0]))
    stored = result.correlation.reshape(-1)[0]
    if seed_retry:
        assert stored == 0.0
    else:
        assert np.isnan(stored)


@pytest.mark.parametrize("damage, message", [
    pytest.param(damage, message, id=damage.__name__.lstrip("_"))
    for damage, message in (
        (_six_columns, FORMAT_12),
        (_thirteen_columns, FORMAT_12),
        (_flat, FORMAT_12),
        (_ragged_list, FORMAT_12),
        (_missing_row, POINT_COUNT),
        (_swapped_points, POINT_ORDER),
        (_status_above_range, ACCEPT_REJECT),
        (_status_below_range, ACCEPT_REJECT),
        (_values_in_rejected_row, ACCEPT_REJECT),
        (_text_value, NOT_A_NUMBER),
        (_nan_in_accepted_row, NOT_A_NUMBER),
        (_infinity_in_rejected_row, ACCEPT_REJECT),
        (_nonfinite_iterations, ACCEPT_REJECT),
        (_fractional_iterations, ACCEPT_REJECT),
        (_negative_iterations, ACCEPT_REJECT),
        (_iterations_above_limit, ACCEPT_REJECT),
    )
])
def test_malformed_icgn_rows_raise_the_product_error(damage, message):
    """With IC-GN requested, only complete 12-column rows are stored.

    Six-column rows must not be taken as an IC-GN result, and a table that
    NumPy cannot build must not surface as a NumPy exception.
    """
    params, reference = _icgn_engine_inputs()
    provider = _SyntheticICGNProvider(damage)
    with pytest.raises(RuntimeError) as captured:
        _run(params, reference, reference, provider)
    assert str(captured.value) == message
    assert provider.closed


def test_icgn_is_not_read_from_six_value_tuples():
    params, reference = _icgn_engine_inputs()
    provider = _TupleOnlyICGNProvider()
    with pytest.raises(RuntimeError) as captured:
        _run(params, reference, reference, provider)
    assert str(captured.value) == FORMAT_12
    assert provider.match_calls == 0
    assert provider.closed
