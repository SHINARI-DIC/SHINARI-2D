"""Supplemental qualification contracts; these CPU tests do not qualify CUDA."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_gpu_qualification_record import (
    _load_recorder, _load_selfcheck, _progressive_payload,
)


def test_progressive_matrix_keeps_failed_low_texture_case_and_writes_next_case(tmp_path, monkeypatch):
    module = _load_selfcheck()
    cases = module._progressive_cases()[:2]
    monkeypatch.setattr(module, "_progressive_cases", lambda: cases)
    monkeypatch.setattr(module, "_matrix_identity", lambda *_: {})
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_REPORTS", str(tmp_path))
    monkeypatch.setattr(module, "_run_product_path", lambda *_: (SimpleNamespace(execution_meta={}), 0.1))
    monkeypatch.setattr(module, "_progressive_low_texture_metrics", lambda _: {"max_grid_difference_px": float("inf")})
    monkeypatch.setattr(module, "_progressive_metrics", lambda *args: (["low_texture_cpu_parity"], {}))
    args = SimpleNamespace(output_dir=tmp_path, qualification_session="test")
    assert module._run_progressive_matrix(args) == 0
    for case in cases:
        record = json.loads((tmp_path / ("case_" + case["case_id"] + ".json")).read_bytes())
        assert record["passed"] is False and record["low_texture_metrics"]["max_grid_difference_px"] is None


@pytest.mark.parametrize("case_id", ["P01", "P02", "P03", "P04", "P05", "P06"])
def test_progressive_fixture_really_exercises_target_edge_and_retention(case_id):
    module = _load_selfcheck()
    case = next(c for c in module._progressive_cases() if c["case_id"] == case_id)
    params = module._progressive_parameters(case, "cpu")
    assert params.n_workers == 1 and params.icgn_seed_retry is False
    outcome, seconds = module._run_product_path(case["reference"], case["frames"], case["roi"], params)
    failures, metrics = module._progressive_metrics(case, outcome, outcome, seconds, seconds, True)
    assert failures == ["cuda_stages_proven"]
    assert metrics["target_stage_exercised"] is True
    assert metrics["edge_fallback_exercised"] is True
    assert metrics["retained_larger_exercised"] is True
    assert metrics["repeated_frames_equal"] is True


@pytest.mark.parametrize("case_id", ["P07", "P08", "P09", "P10"])
def test_session_order_fixture_makes_a_smaller_session_after_a_larger_one(case_id):
    # The CPU sizes stand for the GPU's here (the GPU must keep the same ones).
    module = _load_selfcheck()
    case = next(c for c in module._progressive_cases() if c["case_id"] == case_id)
    params = module._progressive_parameters(case, "cpu")
    outcome, seconds = module._run_product_path(case["reference"], case["frames"], case["roi"], params)
    failures, metrics = module._progressive_metrics(case, outcome, outcome, seconds, seconds, None)
    assert failures == ["cuda_stages_proven"]
    # Frame 1 keeps the inner points at 33; frame 2 first keeps 21, 25 and 29
    # and then runs 33 again, as do frames 3 and 4.
    assert metrics["icgn_session_creation_order"] == [15, 33, 21, 25, 29]
    assert metrics["intermediate_subset_sizes"] == [21, 25, 29, 33]
    assert metrics["larger_session_launches_after_smaller_creation"] == 3
    for flag in ("icgn_session_order_exercised", "target_stage_exercised",
                 "retained_larger_exercised", "repeated_frames_equal", "grid_strain_only"):
        assert metrics[flag] is True, flag
    assert "low_texture_cpu_parity" not in metrics


def test_session_order_needs_a_smaller_session_made_after_a_larger_one():
    module = _load_selfcheck()

    def frame(*sizes):
        return SimpleNamespace(progressive_subset_size=np.array(sizes, dtype=np.uint32))

    def exercised(*frames):
        order = module._progressive_session_order(frames, 15)
        return order, module._progressive_session_order_exercised(order)

    # The qualification's P03/P04: one intermediate size only.
    assert exercised(frame(15, 15), frame(0, 15, 33), frame(15, 15))[1] is False
    # Smaller sizes first, larger later: every new session raises the limit.
    order, ok = exercised(frame(15, 21, 25), frame(15, 33, 21))
    assert order["icgn_session_creation_order"] == [15, 21, 25, 33] and not ok
    # The fault of 1.24.0: 33 made in frame 1, 25 in frame 2, then 33 runs.
    order, ok = exercised(frame(15, 33), frame(15, 25, 33), frame(33))
    assert order["larger_session_launches_after_smaller_creation"] == 2 and ok


@pytest.mark.parametrize("case_id", ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10"])
def test_supplemental_report_requires_independent_bound_evidence(case_id):
    recorder = _load_recorder()
    module = _load_selfcheck()
    case = next(c for c in module._progressive_cases() if c["case_id"] == case_id)
    candidate = {"product_integration_hash": "a" * 64, "worker_identity": {"source_hash": "b" * 64},
                 "product_environment": {"python": "stub"}, "runtime_fingerprint": {"device_name": "stub"}}
    payload = _progressive_payload(case_id, source={k: v for k, v in candidate.items() if k != "runtime_fingerprint"},
                                   runtime=candidate["runtime_fingerprint"], token="f" * 32)
    assert recorder._progressive_report_passed(case_id, payload, candidate, "f" * 32)
    for flag in module._progressive_required_flags(case):
        damaged = deepcopy(payload)
        damaged["metrics"][flag] = False
        with pytest.raises(ValueError, match="pass flag"):
            recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
    for key, value in (("qualification_session", "e" * 32), ("product_integration_hash", "c" * 64)):
        damaged = deepcopy(payload)
        damaged[key] = value
        with pytest.raises(ValueError, match="identity"):
            recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
    damaged = deepcopy(payload)
    damaged["provider_record"]["progressive"]["numerical_device"] = "cpu"
    with pytest.raises(ValueError, match="pass flag"):
        recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
    if case_id in module.PROGRESSIVE_SESSION_ORDER_CASES:
        # The flag alone is not enough: the recorded order must show the purpose.
        for key, value in (("larger_session_launches_after_smaller_creation", 0),
                           ("icgn_session_creation_order", [15, 21, 25, 29, 33]),
                           ("intermediate_subset_sizes", [33])):
            damaged = deepcopy(payload)
            damaged["metrics"][key] = value
            with pytest.raises(ValueError, match="pass flag"):
                recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
        damaged = deepcopy(payload)
        damaged["low_texture_metrics"] = {}
        with pytest.raises(ValueError, match="identity"):
            recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
        damaged = deepcopy(payload)
        damaged["case"]["step"] = 16
        with pytest.raises(ValueError, match="identity"):
            recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
        return
    damaged = deepcopy(payload)
    damaged["low_texture_metrics"]["max_displacement_difference_px"] = 100.0
    with pytest.raises(ValueError, match="pass flag"):
        recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)
    damaged = deepcopy(payload)
    damaged["low_texture_metrics"]["cuda_stages_proven"] = False
    with pytest.raises(ValueError, match="pass flag"):
        recorder._progressive_report_passed(case_id, damaged, candidate, "f" * 32)


def test_existing_method_evidence_never_authorizes_progressive():
    recorder = _load_recorder()
    cases = {name: {"passed": not name.startswith("P")} for name in recorder.REQUIRED_CASE_IDS}
    capabilities = recorder._derive_capabilities(cases)
    assert all(value for key, value in capabilities.items() if not key.startswith("progressive:"))
    assert not any(value for key, value in capabilities.items() if key.startswith("progressive:"))
    cases["P01"]["passed"] = True
    assert recorder._derive_capabilities(cases)["progressive:parabola"]
    cases["C01"]["passed"] = False
    assert not recorder._derive_capabilities(cases)["progressive:parabola"]


def test_progressive_matrix_rejects_tolerance_overrides():
    with pytest.raises(SystemExit) as error:
        _load_selfcheck().main(["--progressive-matrix", "--p99-atol", "1"])
    assert error.value.code == 2


@pytest.mark.parametrize("case_id", ["P01", "P02"])
def test_low_texture_report_includes_the_measured_outlier_fraction(monkeypatch, case_id):
    from dataclasses import replace
    module = _load_selfcheck()
    case = next(c for c in module._progressive_cases() if c["case_id"] == case_id)
    original = module._run_product_path

    def cpu_path(reference, frames, roi, params):
        params = replace(params, extra={**params.extra, "gpu_execution": {"mode": "cpu"}})
        return original(reference, frames, roi, params)

    monkeypatch.setattr(module, "_run_product_path", cpu_path)
    monkeypatch.setattr(module, "_progressive_cuda_proven", lambda *_: True)
    metrics = module._progressive_low_texture_metrics(case)
    assert metrics["displacement_outlier_fraction"] == 0.0
    assert module._progressive_low_texture_passed(metrics, case)
    metrics["displacement_outlier_fraction"] = 1.0
    assert not module._progressive_low_texture_passed(metrics, case)
