"""Correction acceleration retains arithmetic, geometry and failure contracts."""
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pytest

from src.core import correction


@pytest.fixture(autouse=True)
def isolated_geometry_cache():
    with correction._POLYNOMIAL_GEOMETRY_LOCK:
        correction._POLYNOMIAL_GEOMETRY_CACHE.clear()
        correction._POLYNOMIAL_GEOMETRY_BYTES = 0
    yield
    with correction._POLYNOMIAL_GEOMETRY_LOCK:
        correction._POLYNOMIAL_GEOMETRY_CACHE.clear()
        correction._POLYNOMIAL_GEOMETRY_BYTES = 0


def assert_bytes_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('shape', [(1, 1), (1, 2), (2, 1), (2, 3), (13, 11)])
@pytest.mark.parametrize('missing', [0.0, 0.01, 0.2, 0.8, 1.0])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sparse_nan_median_matches_original_whole_field_arithmetic(shape, missing, dtype):
    rng = np.random.default_rng(246)
    field = rng.normal(size=shape).astype(dtype)
    field[rng.random(shape) < missing] = np.nan
    if field.size > 4:
        field.flat[:4] = [np.inf, -np.inf, -0.0, 0.0]
    values = field.astype(np.float64)
    windows = sliding_window_view(np.pad(values, 1, mode='symmetric'), (3, 3))
    flat = windows.reshape(*shape, 9)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        expected = (np.nanmedian(flat, axis=-1) if np.isnan(values).any()
                    else np.median(flat, axis=-1))
        actual = correction._median_3x3(field)
    assert_bytes_equal(actual, expected)


@pytest.mark.parametrize('degree', range(4))
@pytest.mark.parametrize('window', [1, 2, 8])
@pytest.mark.parametrize('support', ['missing', 'diagonal', 'random'])
def test_cached_fit_matches_uncached_with_changed_values_and_support(monkeypatch, degree, window, support):
    rng = np.random.default_rng(81)
    field = rng.normal(size=(13, 11))
    field[0, :3] = [np.nan, np.inf, -0.0]
    if support == 'missing':
        valid = np.zeros(field.shape, bool)
    elif support == 'diagonal':
        valid = np.eye(*field.shape, dtype=bool)
    else:
        valid = rng.random(field.shape) > 0.35
    targets = np.ones(field.shape, bool)
    correction.fit_local_polynomial(field, targets, window, degree, valid_mask=valid)
    # Shared geometry must not retain sample values, nor a mutable validity mask.
    field[:] = field * 1.75 + 4.0
    valid[1, 1] = ~valid[1, 1]
    actual, success = correction.fit_local_polynomial(
        field, targets, window, degree, valid_mask=valid, return_success=True)
    with monkeypatch.context() as patch:
        patch.setattr(correction, '_cached_polynomial_geometry', lambda key: None)
        patch.setattr(correction, '_remember_polynomial_geometry', lambda *args: None)
        patch.setattr(correction, '_prefill_polynomial_geometry', lambda *args: None)
        expected, expected_success = correction.fit_local_polynomial(
            field, targets, window, degree, valid_mask=valid, return_success=True)
    assert_bytes_equal(actual, expected)
    assert_bytes_equal(success, expected_success)


def test_cached_geometry_is_bounded_and_read_only(monkeypatch):
    monkeypatch.setattr(correction, '_POLYNOMIAL_GEOMETRY_MAX_ENTRIES', 3)
    monkeypatch.setattr(correction, '_POLYNOMIAL_GEOMETRY_MAX_BYTES', 2000)
    rng = np.random.default_rng(417)
    field = rng.normal(size=(15, 17))
    targets = np.ones(field.shape, bool)
    for _ in range(3):
        valid = rng.random(field.shape) > 0.4
        correction.fit_local_polynomial(field, targets, 2, 2, valid_mask=valid)
    entries = correction._POLYNOMIAL_GEOMETRY_CACHE
    assert 0 < len(entries) <= 3
    assert correction._POLYNOMIAL_GEOMETRY_BYTES <= 2000
    assert correction._POLYNOMIAL_GEOMETRY_BYTES == sum(value[1] for value in entries.values())
    for geometry, _size in entries.values():
        assert all(not array.flags.writeable for array in geometry)
        assert all(array.base is None for array in geometry)


@pytest.mark.parametrize('failure', ['pinv', 'matrix_rank'])
def test_transient_matrix_failure_is_not_cached(monkeypatch, failure):
    y, x = np.mgrid[-2:3, -2:3]
    field = 7.0 + x * x + 2.0 * y * y
    field[2, 2] = 100.0
    targets = np.zeros(field.shape, bool)
    targets[2, 2] = True
    valid = ~targets
    original = getattr(np.linalg, failure)

    def fail_quadratic(matrix, *args, **kwargs):
        if matrix.shape[-1] == 6:
            raise np.linalg.LinAlgError('controlled transient failure')
        return original(matrix, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, failure, fail_quadratic)
        failed = correction.fit_local_polynomial(field, targets, 2, 2, valid_mask=valid)
    assert abs(failed[2, 2] - 7.0) > 1.0
    assert not correction._POLYNOMIAL_GEOMETRY_CACHE
    recovered = correction.fit_local_polynomial(field, targets, 2, 2, valid_mask=valid)
    np.testing.assert_allclose(recovered[2, 2], 7.0, rtol=0, atol=1e-12)


def test_concurrent_fits_with_eviction_match_uncached(monkeypatch):
    monkeypatch.setattr(correction, '_POLYNOMIAL_GEOMETRY_MAX_ENTRIES', 4)
    rng = np.random.default_rng(137)
    jobs = [(rng.normal(size=(13, 11)), rng.random((13, 11)) > 0.35)
            for _ in range(12)]

    def fit(job):
        field, valid = job
        return correction.fit_local_polynomial(
            field, np.ones(field.shape, bool), 2, 2, valid_mask=valid,
            return_success=True)

    with monkeypatch.context() as patch:
        patch.setattr(correction, '_cached_polynomial_geometry', lambda key: None)
        patch.setattr(correction, '_remember_polynomial_geometry', lambda *args: None)
        patch.setattr(correction, '_prefill_polynomial_geometry', lambda *args: None)
        expected = [fit(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(fit, jobs))
    for (values, success), (reference, reference_success) in zip(actual, expected):
        assert_bytes_equal(values, reference)
        assert_bytes_equal(success, reference_success)
    assert len(correction._POLYNOMIAL_GEOMETRY_CACHE) <= 4


@pytest.mark.parametrize('failure', ['matrix_rank', 'pinv'])
def test_batch_solver_failure_preserves_scalar_fallback(monkeypatch, failure):
    rng = np.random.default_rng(618)
    field = rng.normal(size=(13, 11))
    valid = rng.random(field.shape) > 0.35
    targets = ~valid
    with monkeypatch.context() as patch:
        patch.setattr(correction, '_cached_polynomial_geometry', lambda key: None)
        patch.setattr(correction, '_remember_polynomial_geometry', lambda *args: None)
        patch.setattr(correction, '_prefill_polynomial_geometry', lambda *args: None)
        expected, expected_success = correction.fit_local_polynomial(
            field, targets, 2, 2, valid_mask=valid, return_success=True)
    saved = getattr(np.linalg, failure)
    failed_batches = []

    def reject_stacked(matrix, *args, **kwargs):
        if matrix.ndim == 3:
            failed_batches.append(matrix.shape)
            raise np.linalg.LinAlgError('controlled stacked solver failure')
        return saved(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, failure, reject_stacked)
    actual, success = correction.fit_local_polynomial(
        field, targets, 2, 2, valid_mask=valid, return_success=True)
    assert failed_batches
    assert_bytes_equal(actual, expected)
    assert_bytes_equal(success, expected_success)


def test_prefill_bounds_matrix_batches_and_uses_original_degree_policy(monkeypatch):
    rng = np.random.default_rng(51028)
    field = rng.normal(size=(19, 23))
    valid = rng.random(field.shape) > 0.35
    targets = np.ones(field.shape, dtype=bool)
    calls, matrices = [], []
    saved_prefill = correction._prefill_polynomial_geometry
    saved_rank = np.linalg.matrix_rank

    def track_prefill(rows, cols, *args):
        calls.append(len(rows))
        return saved_prefill(rows, cols, *args)

    def track_rank(matrix, *args, **kwargs):
        if matrix.ndim == 3:
            matrices.append(matrix.shape)
        return saved_rank(matrix, *args, **kwargs)

    monkeypatch.setattr(correction, '_prefill_polynomial_geometry', track_prefill)
    monkeypatch.setattr(np.linalg, 'matrix_rank', track_rank)
    actual, success = correction.fit_local_polynomial(
        field, targets, 8, 3, valid_mask=valid, return_success=True)
    assert len(calls) > 1
    assert max(calls) <= correction._POLYNOMIAL_PREFILL_BLOCK == 128
    assert matrices and any(shape[0] > 1 for shape in matrices)
    assert all(shape[0] <= 128 and shape[1] <= 289 and shape[2] <= 10
               for shape in matrices)
    with monkeypatch.context() as patch:
        patch.setattr(correction, '_cached_polynomial_geometry', lambda key: None)
        patch.setattr(correction, '_remember_polynomial_geometry', lambda *args: None)
        patch.setattr(correction, '_prefill_polynomial_geometry', lambda *args: None)
        expected, expected_success = correction.fit_local_polynomial(
            field, targets, 8, 3, valid_mask=valid, return_success=True)
    assert_bytes_equal(actual, expected)
    assert_bytes_equal(success, expected_success)
