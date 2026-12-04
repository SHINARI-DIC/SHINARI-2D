"""B-spline sampler comparison and fail-closed GPU planning."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy import ndimage

from src.core import gpu_execution
from src.gpu import provider as provider_module
from src.gpu import sampling_probe
from src.gpu.sampling_probe import (
    PROBE_POINTS,
    PROBE_SHAPE,
    SamplingTruth,
    probe_population,
    probe_sampling_truth,
)
from src.gpu_worker.shinari_gpu_zncc import remap_emulation as emu
from tests.test_gpu_execution import _qualification_payload, _qualified_params


INTERPOLATIONS = ("bspline3", "bspline5")
REFERENCE = np.zeros((64, 64), dtype=np.uint8)
SAMPLING_REASON = "このPCではIC-GN 補間「{interp}」のCPUとGPUの計算が一致しません。"
PASSING = SamplingTruth(bspline3=True, bspline5=True, scipy_version="1.18.0", details={})
FAILING = SamplingTruth(bspline3=False, bspline5=False, scipy_version="", details={})


@pytest.fixture(autouse=True)
def _fresh_probe():
    sampling_probe.reset_sampling_probe_cache()
    yield
    sampling_probe.reset_sampling_probe_cache()


def _use_truth(monkeypatch, truth):
    monkeypatch.setattr(sampling_probe, "probe_sampling_truth", lambda: truth)


def _icgn_params(interpolation="bspline5", **kwargs):
    values = {
        "subpixel_method": "icgn", "icgn_interp": interpolation,
        "icgn_fallback": "nan", "strain_source": "icgn_affine",
    }
    values.update(kwargs)
    return _qualified_params("required", **values)


# ------------------------------------------------------------------ probe
def test_probe_population_is_the_documented_recipe():
    image, x, y = probe_population()
    again = probe_population()
    assert image.dtype == np.float32 and image.shape == PROBE_SHAPE
    assert all(np.array_equal(a, b) for a, b in zip((image, x, y), again))
    h, w = PROBE_SHAPE
    assert x.shape == y.shape == (PROBE_POINTS,)
    k = PROBE_POINTS // 10
    for values, size in ((x, w), (y, h)):
        assert values.min() >= -3.0 and values.max() < size + 3.0
        ties = values[:k] * 64.0
        assert np.all(ties == np.rint(ties)) and np.all(np.rint(ties) % 2 == 1)
        assert np.all(values[k:2 * k] == np.rint(values[k:2 * k]))
        assert np.count_nonzero(values[2 * k:] != np.rint(values[2 * k:])) > 0


def test_probe_matches_on_this_machine_and_is_cached():
    truth = probe_sampling_truth()
    assert truth.bspline3 is True
    import scipy

    assert truth.scipy_version == scipy.__version__
    details = truth.details
    assert details["errors"] == {}
    assert details["bspline3_prefilter_mismatches"] == 0
    assert details["bspline3_sample_mismatches"] == 0
    assert 0 < details["bspline3_points"] < PROBE_POINTS
    assert all(truth.supports(name) for name in INTERPOLATIONS)
    assert truth.supports("bspline5")
    assert probe_sampling_truth() is truth
    sampling_probe.probe_sampling_truth.cache_clear()
    assert probe_sampling_truth() is not truth



def test_probe_reports_bspline5():
    truth = probe_sampling_truth()
    assert truth.bspline5 is True and truth.supports("bspline5")
    details = truth.details
    assert details["bspline5_prefilter_mismatches"] == 0
    assert details["bspline5_sample_mismatches"] == 0
    assert details["bspline5_points"] == details["bspline3_points"] > 0
    assert "bspline5=True" in truth.summary()
    assert not SamplingTruth(bspline3=True, bspline5=False, scipy_version="1.18.0", details={}).supports("bspline5")


def test_probe_bspline5_fails_alone_when_only_order_5_differs(monkeypatch):
    real = ndimage.map_coordinates

    def perturbed(coeffs, coordinates, *args, **kwargs):
        out = real(coeffs, coordinates, *args, **kwargs)
        return out * (1.0 + 2.0 ** -52) if kwargs.get("order") == 5 else out

    monkeypatch.setattr(ndimage, "map_coordinates", perturbed)
    truth = probe_sampling_truth()
    assert truth.bspline3 is True and truth.bspline5 is False
    assert truth.details["bspline5_prefilter_mismatches"] == 0
    assert truth.details["bspline5_sample_mismatches"] > 0


def test_bspline3_fails_without_or_with_a_different_scipy(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    truth = probe_sampling_truth()
    assert truth.bspline3 is False and truth.scipy_version == ""
    assert "scipy" in truth.details["errors"]
    assert gpu_execution._current_product_environment()["scipy"] == ""
    monkeypatch.undo()

    from scipy import ndimage

    sampling_probe.reset_sampling_probe_cache()
    real = ndimage.map_coordinates
    monkeypatch.setattr(
        ndimage, "map_coordinates",
        lambda *args, **kwargs: real(*args, **kwargs) * (1.0 + 2.0 ** -52),
    )
    truth = probe_sampling_truth()
    assert truth.bspline3 is False
    assert truth.details["bspline3_prefilter_mismatches"] == 0
    assert truth.details["bspline3_sample_mismatches"] > 0


# ------------------------------------------------------- product gating
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_icgn_plan_is_rejected_when_the_sampler_does_not_match(monkeypatch, interpolation):
    _use_truth(monkeypatch, FAILING)
    reasons = gpu_execution._unsupported_reasons(_icgn_params(interpolation), REFERENCE, 3)
    assert reasons == [("sampling_mismatch", {"interp": interpolation})]
    for method in ("parabola", "gaussian"):
        params = _qualified_params("required", subpixel_method=method)
        assert gpu_execution._unsupported_reasons(params, REFERENCE, 3) == []
    _use_truth(monkeypatch, PASSING)
    assert gpu_execution._unsupported_reasons(_icgn_params(interpolation), REFERENCE, 3) == []


def test_each_interpolation_requires_its_own_sampler(monkeypatch):
    for truth, allowed in [
        (SamplingTruth(bspline3=True, bspline5=False, scipy_version="", details={}), {"bspline3"}),
        (SamplingTruth(bspline3=False, bspline5=True, scipy_version="", details={}), {"bspline5"}),
    ]:
        _use_truth(monkeypatch, truth)
        for interpolation in INTERPOLATIONS:
            reasons = gpu_execution._unsupported_reasons(
                _icgn_params(interpolation), REFERENCE, 3
            )
            assert (reasons == []) is (interpolation in allowed)


def test_probe_exception_and_unqualified_settings(monkeypatch):
    def explode():
        raise RuntimeError("probe broke")

    monkeypatch.setattr(sampling_probe, "probe_sampling_truth", explode)
    assert gpu_execution._unsupported_reasons(_icgn_params(), REFERENCE, 3) == [("sampling_mismatch", {"interp": str(_icgn_params().icgn_interp)})]
    with pytest.raises(ValueError, match="does not match the GPU reproduction"):
        provider_module._require_supported(_icgn_params(), fused_threads=512)
    # Unqualified settings report the settings reason only.
    _use_truth(monkeypatch, FAILING)
    reasons = gpu_execution._unsupported_reasons(
        _icgn_params(method="muDIC"), REFERENCE, 3
    )
    assert reasons and all(key != "sampling_mismatch" for key, _ in reasons)


def test_sampling_reason_is_translated():
    from src.i18n_catalog import EN

    assert gpu_execution.gpu_reason_body("sampling_mismatch", {"interp": "bspline5"})

    assert EN[SAMPLING_REASON] == (
        "On this PC the CPU and GPU calculations of the IC-GN interpolation “{interp}” do not match."
    )


# --------------------------------------------------------------- provider
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_provider_refuses_unmatched_samplers_before_a_worker_starts(monkeypatch, interpolation):
    _use_truth(monkeypatch, FAILING)
    with pytest.raises(ValueError, match=f"SciPy {interpolation} sampling"):
        provider_module._require_supported(_icgn_params(interpolation), fused_threads=512)
    provider_module._require_supported(
        _qualified_params("required"), fused_threads=512
    )
    _use_truth(monkeypatch, PASSING)
    provider_module._require_supported(_icgn_params(interpolation), fused_threads=512)

    started = []

    class Lease:
        def __init__(self, _path):
            started.append("lease")

    provider = provider_module.Shinari2DZNCCProvider(
        frame_count=2, device_lease_factory=Lease,
        worker_client_factory=lambda *a, **k: started.append("client"),
    )
    _use_truth(monkeypatch, FAILING)
    centers = np.array([[20.0, 20.0], [40.0, 20.0]])
    with pytest.raises(ValueError, match="does not match"):
        provider.initialize(REFERENCE.astype(np.float32), centers, _icgn_params(interpolation))
    assert started == []






# ------------------------------------------------- qualification record
def test_product_environment_records_scipy_but_old_records_still_match():
    import scipy

    current = gpu_execution._current_product_environment()
    assert current["scipy"] == scipy.__version__
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    validate = gpu_execution._validate_product_qualification
    assert validate(project_root, payload=payload)[0] is True
    old = dict(payload, product_environment={
        key: value for key, value in current.items() if key != "scipy"
    })
    assert gpu_execution._validate_qualification_manifest_shape(old) == "final"
    assert validate(project_root, payload=old)[0] is True
    changed = dict(payload, product_environment={**current, "scipy": "0.0.1"})
    assert validate(project_root, payload=changed)[0] is False
    missing_scipy = dict(payload, product_environment={**current, "scipy": ""})
    gpu_execution._validate_product_environment_shape(missing_scipy["product_environment"])
    for damaged in (
        {**current, "scipy": 1},
        {**current, "extra": "x"},
        {key: value for key, value in current.items() if key != "numpy"},
    ):
        with pytest.raises(ValueError):
            gpu_execution._validate_product_environment_shape(damaged)


def test_product_hash_covers_the_probe():
    assert "src/gpu/sampling_probe.py" in gpu_execution._PRODUCT_QUALIFICATION_FILES
