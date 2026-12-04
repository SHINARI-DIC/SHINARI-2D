"""Unresolved correction restores the caller's input measurements."""
from copy import deepcopy
from math import log

import numpy as np
import pytest

from src.core import correction, dic_engine
from src.core.correction import CorrectionParameters, apply_correction_to_result
from tests.test_correction_rematch import AFFINE_NAMES, NUMERIC_NAMES, attach_evidence, make_result


def assert_restored(actual, raw):
    """Prove exact input value restoration without changing output-array dtype.

    Casting back alone misses errors smaller than a float32 rounding interval.
    Both directions must match bytes; NaN payload and signed zero are not hidden
    by an equal_nan or tolerance comparison. The product's only promotion here
    is float32 to float64.
    """
    if raw is None:
        assert actual is None
        return
    actual, raw = np.asarray(actual), np.asarray(raw)
    assert actual.shape == raw.shape
    assert (raw.dtype, actual.dtype) in (
        (np.dtype("float32"), np.dtype("float32")),
        (np.dtype("float32"), np.dtype("float64")),
        (np.dtype("float64"), np.dtype("float64")),
    )
    assert np.ascontiguousarray(actual.astype(raw.dtype)).tobytes() == np.ascontiguousarray(raw).tobytes()
    assert np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(raw.astype(actual.dtype)).tobytes()


def assert_raw_unchanged(result, before):
    for name in NUMERIC_NAMES:
        actual, raw = getattr(result, name), getattr(before, name)
        if raw is None:
            assert actual is None
        else:
            assert actual.dtype == raw.dtype
            assert actual.shape == raw.shape
            assert actual.tobytes() == raw.tobytes(), name
    for key, raw in (before.rematch_evidence or {}).items():
        actual = result.rematch_evidence[key]
        if isinstance(raw, np.ndarray):
            assert actual.dtype == raw.dtype
            assert actual.shape == raw.shape
            assert actual.tobytes() == raw.tobytes(), key
        else:
            assert actual == raw


def reject_after_image(monkeypatch):
    real_detector = correction.detect_outliers_nmt

    def detector(u, v, **kwargs):
        # Only the selected (7, -4) image candidate causes the unsupported
        # second classification. The original (8, -5) uses the real detector.
        if u[4, 4] == 7 and v[4, 4] == -4:
            return np.ones(u.shape, dtype=bool)
        return real_detector(u, v, **kwargs)

    monkeypatch.setattr(correction, "detect_outliers_nmt", detector)


def run(result, **kwargs):
    return apply_correction_to_result(result, CorrectionParameters(enabled=True), 5, **kwargs)


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unresolved_image_restores_atomic_input_fields(monkeypatch, affine, dtype):
    result = make_result(affine=affine)
    result.displacements = result.displacements.astype(dtype)
    result.correlation = result.correlation.astype(dtype)
    attach_evidence(result, uv=[[7., -4.]])
    before = deepcopy(result)
    reject_after_image(monkeypatch)

    out = run(result)

    assert np.all(out.correction_source == 3)
    assert out.displacements.dtype == np.float64
    assert out.correlation.dtype == np.float64
    for name in ("displacements", "correlation", "grid_x", "grid_y", *AFFINE_NAMES):
        assert_restored(getattr(out, name), getattr(before, name))
    assert out.strain_from_affine is affine
    assert out.rematch_evidence is None
    assert_raw_unchanged(result, before)


@pytest.mark.parametrize("measure, expected", [
    ("engineering", (.25, .5, 0.)),
    ("green_lagrange", (.28125, .625, 0.)),
    ("true", (log(1.25), log(1.5), 0.)),
])
def test_unresolved_affine_strain_uses_restored_gradients_and_selected_measure(monkeypatch, measure, expected):
    result = make_result()
    # A diagonal stretch with known engineering, Green and logarithmic strains.
    # Stale stored strain must not be copied back instead of being recomputed.
    for name, value in zip(AFFINE_NAMES, (.25, 0., 0., .5)):
        getattr(result, name)[4, 4] = value
    for name in ("exx", "eyy", "exy", "inplane_jacobian"):
        # Engineering strains can share the gradient arrays in make_result.
        # Stale stored strain must not overwrite the input gradient itself.
        field = np.array(getattr(result, name), copy=True)
        field[4, 4] = -123.
        setattr(result, name, field)
    attach_evidence(result, uv=[[7., -4.]])
    reject_after_image(monkeypatch)

    out = run(result, measure=measure)

    assert out.correction_source[4, 4] == 3
    assert [getattr(out, name)[4, 4] for name in ("exx", "eyy", "exy")] == pytest.approx(expected, rel=0, abs=1e-14)
    assert out.inplane_jacobian[4, 4] == 1.875


def test_grid_strain_follows_restored_displacement_including_neighbours(monkeypatch):
    result = make_result(affine=False)
    attach_evidence(result, uv=[[7., -4.]])
    reject_after_image(monkeypatch)

    out = run(result)

    # The centre is (8,-5), its neighbours are zero and grid spacing is 5 px.
    # Central differences at its left/top neighbours therefore have denominators
    # 2*5. These hand values distinguish the rejected (7,-4) candidate and show
    # why grid-derived strain cannot simply be copied at the failed point.
    assert out.exx[4, 3] == pytest.approx(.8, rel=0, abs=1e-15)
    assert out.eyy[3, 4] == pytest.approx(-.5, rel=0, abs=1e-15)
    assert out.exy[4, 3] == pytest.approx(-.25, rel=0, abs=1e-15)
    assert out.exy[3, 4] == pytest.approx(.4, rel=0, abs=1e-15)
    assert out.inplane_jacobian[4, 3] == pytest.approx(1.8, rel=0, abs=1e-15)
    assert out.inplane_jacobian[3, 4] == pytest.approx(.5, rel=0, abs=1e-15)


def test_grid_postprocessing_receives_restored_field_and_original_options(monkeypatch):
    result = make_result(affine=False)
    attach_evidence(result, uv=[[7., -4.]])
    reject_after_image(monkeypatch)
    calls = []
    original = dic_engine.strain_fields_and_jacobian_from_displacement

    def record(u, v, step, **kwargs):
        calls.append((u.copy(), v.copy(), step, kwargs.copy()))
        return original(u, v, step, **kwargs)

    monkeypatch.setattr(dic_engine, "strain_fields_and_jacobian_from_displacement", record)
    run(result, displacement_smoothing_sigma=1., strain_window=3,
        disp_reg_lambda=.02, measure="green_lagrange")

    assert len(calls) == 1
    u, v, step, options = calls[0]
    assert_restored(u, result.u)
    assert_restored(v, result.v)
    assert tuple(step) == (5., 5.)
    assert options == dict(measure="green_lagrange", displacement_smoothing_sigma=1.,
                           strain_window=3, disp_reg_lambda=.02,
                           reference_x=None, reference_y=None)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_existing_sources_without_candidates_preserve_missing_gradients_and_input_bits(monkeypatch, dtype):
    result = make_result(points=(), affine=False)
    result.displacements = result.displacements.astype(dtype)
    result.correlation = result.correlation.astype(dtype)
    result.displacements[4, 4] = (-0., np.nan)
    result.correlation[4, 4] = -0.
    result.correlation[3, 3] = np.nan
    result.grid_x[4, 4] = -0.
    result.grid_y[4, 4] = np.nan
    result.correction_source = np.ones(result.u.shape, dtype=np.uint8)
    for name in AFFINE_NAMES:
        setattr(result, name, None)
    result.inplane_jacobian = None
    before = deepcopy(result)
    monkeypatch.setattr(correction, "detect_outliers_nmt", lambda u, v, **kwargs: np.ones(u.shape, dtype=bool))

    out = run(result)

    assert np.all(out.correction_source == 3)
    for name in ("displacements", "correlation", "grid_x", "grid_y", *AFFINE_NAMES):
        assert_restored(getattr(out, name), getattr(before, name))
    assert out.displacements.dtype == np.float64
    assert out.correlation.dtype == dtype
    assert out.rematch_evidence is None
    assert_raw_unchanged(result, before)


@pytest.mark.parametrize("affine", [True, False])
def test_existing_sources_restore_gradients_when_displacement_fit_fails(monkeypatch, affine):
    result = make_result(points=((2, 2), (4, 4)), affine=affine)
    result.correction_source = np.zeros(result.u.shape, dtype=np.uint8)
    before = deepcopy(result)
    targets = np.zeros(result.u.shape, dtype=bool)
    targets[2, 2] = targets[4, 4] = True
    monkeypatch.setattr(correction, "detect_outliers_nmt", lambda u, v, **kwargs: targets.copy())
    gradient_fits = []

    def separate_fit_outcomes(field, points, window, degree, *, valid_mask=None, return_success=False):
        output = np.asarray(field, dtype=np.float64).copy()
        if return_success:
            # One point succeeds; the other remains unresolved. Rejected partial
            # output must not leak into the restored measurement.
            success = np.zeros(field.shape, dtype=bool)
            success[2, 2] = True
            output[2, 2], output[4, 4] = 0., 1234.
            return output, success
        gradient_fits.append(field)
        output[2, 2], output[4, 4] = .5, 99.
        return output

    monkeypatch.setattr(correction, "fit_local_polynomial", separate_fit_outcomes)
    out = run(result)

    assert out.correction_source[2, 2] == 2
    assert out.correction_source[4, 4] == 3
    assert len(gradient_fits) == 4
    for name in ("displacements", "correlation", "grid_x", "grid_y", *AFFINE_NAMES):
        assert_restored(getattr(out, name)[4, 4], getattr(before, name)[4, 4])
    for name in AFFINE_NAMES:
        assert getattr(out, name)[2, 2] == .5
    if affine:
        assert out.exx[4, 4] == .01
        assert out.eyy[4, 4] == .04
        assert out.exy[4, 4] == pytest.approx(-.005, rel=0, abs=1e-15)
        assert out.inplane_jacobian[4, 4] == pytest.approx(1.051, rel=0, abs=1e-15)
    assert_raw_unchanged(result, before)


def test_exact_restoration_assert_rejects_change_hidden_by_float32_roundtrip():
    raw = np.array([.6], dtype=np.float32)
    changed = raw.astype(np.float64) + 2.**-40
    assert changed.astype(np.float32).tobytes() == raw.tobytes()
    with pytest.raises(AssertionError):
        assert_restored(changed, raw)
