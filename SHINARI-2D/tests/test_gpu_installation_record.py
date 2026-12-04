"""Check installation evidence without running the full GPU release suite."""
import json

import pytest

from src.core import gpu_execution
from tests.test_gpu_qualification_record import _prepare_recorder


@pytest.fixture
def installation(tmp_path, monkeypatch):
    recorder, destination, source, runtime, _ = _prepare_recorder(monkeypatch, tmp_path)
    token = "e" * 32
    candidate = recorder.create_installation_candidate(token)
    normalized = "d" * 64

    def product_hash(root, *, installation=False):
        return normalized if installation else source["product_integration_hash"]

    monkeypatch.setattr(recorder, "_product_integration_hash", product_hash)
    monkeypatch.setattr(gpu_execution, "_product_integration_hash", product_hash)
    monkeypatch.setattr(gpu_execution, "_LOADED_PRODUCT_INTEGRATION_HASH", source["product_integration_hash"])
    monkeypatch.setattr(gpu_execution, "_current_product_environment", lambda: source["product_environment"])
    monkeypatch.setattr(gpu_execution, "_expected_runtime_identity", lambda root: source["worker_identity"])
    measurement = {
        "fixture": "carryover_subpixel_float32_v1", "frames": 2, "points": 361,
        "frame_results": [
            {"true_u_px": 4.3, "true_v_px": 2.6, "valid_points": 361,
             "median_u_px": 4.301, "median_v_px": 2.599,
             "p95_error_px": 0.02, "max_error_px": 0.04},
            {"true_u_px": 8.6, "true_v_px": 5.2, "valid_points": 360,
             "median_u_px": 8.598, "median_v_px": 5.202,
             "p95_error_px": 0.03, "max_error_px": 0.05},
        ],
        "capability_key": "carryover:icgn:bspline5", "stateful_mode": "carryover",
        "actual_backend": "gpu", "cpu_fallback": False, "completed": True,
        "actual_device": "cuda:0", "icgn_device": "cuda:0",
    }
    return recorder, destination, token, candidate, measurement, runtime


def test_short_record_is_distinct_and_usable_only_for_the_measured_installation(installation, monkeypatch):
    recorder, destination, token, candidate, measured, _ = installation
    final = recorder.make_installation_record(candidate, token, measured)
    assert gpu_execution._validate_qualification_manifest_shape(final) == "final"
    assert final["check_type"] == "installation"
    assert final["measurement"] == measured
    assert {"candidate_token", "cases", "speed"}.isdisjoint(final)
    assert final["capabilities"] == dict.fromkeys(gpu_execution.GPU_CAPABILITY_KEYS, True)
    assert json.loads(destination.read_text(encoding="utf-8")) == candidate
    assert not gpu_execution._validate_product_qualification(destination.parent, payload=candidate)[0]
    assert gpu_execution._validate_product_qualification(destination.parent, payload=final)[0]
    monkeypatch.setattr(gpu_execution, "_expected_runtime_identity", lambda root: {})
    assert not gpu_execution._validate_product_qualification(destination.parent, payload=final)[0]


def _with_frame(measured, index, **changed):
    frames = [dict(frame) for frame in measured["frame_results"]]
    frames[index].update(changed)
    return {**measured, "frame_results": frames}


@pytest.mark.parametrize("changed", [
    {"actual_backend": "cpu"}, {"cpu_fallback": True}, {"icgn_device": "cuda:1"},
    {"fixture": "translation_4_3_affine_bspline5_v1"}, {"frames": 1}, {"points": 49},
    {"capability_key": "icgn:bspline5"}, {"stateful_mode": "fixed"},
])
def test_invalid_measurement_never_promotes_candidate(installation, changed):
    recorder, destination, token, candidate, measured, _ = installation
    with pytest.raises(ValueError):
        recorder.make_installation_record(candidate, token, {**measured, **changed})
    assert json.loads(destination.read_text(encoding="utf-8")) == candidate


@pytest.mark.parametrize("index, changed, reason", [
    (0, {"valid_points": 342}, "342/361 valid points"),
    (1, {"valid_points": 0}, "0/361 valid points"),
    (1, {"median_u_px": 8.6 + 0.0501}, "median_u_px"),
    (0, {"median_v_px": 2.6 - 0.0501}, "median_v_px"),
    (0, {"median_u_px": float("nan")}, "median_u_px"),
    (1, {"p95_error_px": 0.1, "max_error_px": 0.2}, "95th-percentile"),
    (0, {"p95_error_px": 0.05, "max_error_px": 0.04}, "percentiles"),
    (1, {"true_u_px": 4.3}, "true displacement"),
])
def test_each_frame_limit_rejects_the_record(installation, index, changed, reason):
    recorder, destination, token, candidate, measured, _ = installation
    with pytest.raises(ValueError, match=reason):
        recorder.make_installation_record(candidate, token, _with_frame(measured, index, **changed))
    assert json.loads(destination.read_text(encoding="utf-8")) == candidate


def test_values_just_inside_the_limits_are_accepted(installation):
    recorder, _, token, candidate, measured, _ = installation
    inside = _with_frame(measured, 0, valid_points=343, median_u_px=4.3 + 0.049,
                         median_v_px=2.6 - 0.049, p95_error_px=0.0999, max_error_px=0.3)
    final = recorder.make_installation_record(candidate, token, inside)
    assert gpu_execution._validate_qualification_manifest_shape(final) == "final"


def test_record_without_the_second_frame_is_rejected(installation):
    recorder, _, token, candidate, measured, _ = installation
    with pytest.raises(ValueError, match="setup fixture"):
        recorder.make_installation_record(
            candidate, token, {**measured, "frame_results": measured["frame_results"][:1]})


def test_short_check_binds_the_guarded_session_and_live_device(installation, monkeypatch):
    recorder, _, token, candidate, measured, runtime = installation
    with pytest.raises(ValueError, match="session"):
        recorder.make_installation_record(candidate, "f" * 32, measured)
    monkeypatch.setattr(recorder, "_live_runtime_fingerprint", lambda: {**runtime, "cuda_driver": 999})
    with pytest.raises(RuntimeError, match="device changed"):
        recorder.make_installation_record(candidate, token, measured)
