"""Test invalid qualification-report rejection and preservation after write failure.

These CPU-only stubs do not qualify a GPU device."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from tests.test_gpu_qualification_record import (
    _load_recorder,
    _prepare_recorder,
    _primary_payload,
    _write_selfchecks,
)


@pytest.mark.parametrize("name", sorted(_load_recorder().REQUIRED_REPORT_NAMES))
@pytest.mark.parametrize("schema", [True, 1.0, "1", None])
def test_primary_schema_requires_an_integer(candidate_run, name, schema):
    recorder, destination, _, _, args = candidate_run
    path = recorder._qualification_reports_root() / name
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = schema
    path.write_text(json.dumps(payload), encoding="utf-8")
    previous = destination.read_bytes()
    expected_reason = (
        r"^stateful report: schema/session$"
        if name in {"case_stateful_transitions.json", "case_stateful_long.json"}
        else "shape"
    )
    with pytest.raises(ValueError, match=expected_reason):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("field,value", [
    ("points", True), ("points", 1.1), ("points", "10"),
    ("float64_neither_matches", False),
    ("float64_neither_matches", 0.9), ("float64_neither_matches", "0"),
])
def test_math_audit_counts_are_not_coerced(field, value):
    recorder = _load_recorder()
    name = "case_K.json"
    payload = _primary_payload(name)
    payload[field] = value
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(name, payload)


@pytest.mark.parametrize("value", [True, "5.1", float("inf"), float("nan"), None])
def test_invalid_speedup_is_zeroed_without_becoming_a_pass_gate(value):
    recorder = _load_recorder()
    payload = {"metrics": {"cpu_seconds": 2.0, "gpu_seconds": 1.0, "speedup": value}}
    assert recorder._report_speed(payload) == {"cpu_s": 0.0, "gpu_s": 0.0, "ratio": 0.0}


@pytest.mark.parametrize("mode", ["missing", None, "float64", "other"])
def test_fast_soak_requires_explicit_fast_numerical_mode(mode):
    recorder = _load_recorder()
    name = "case_L-parabola.json"
    payload = _primary_payload(name)
    if mode == "missing":
        payload.pop("numerical_mode")
    else:
        payload["numerical_mode"] = mode
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(name, payload)


@pytest.mark.parametrize("value", [100.9, 100.0, "100", True])
def test_soak_frame_count_requires_exact_integer(value):
    recorder = _load_recorder()
    name = "case_L-parabola.json"
    payload = _primary_payload(name)
    payload["actual_cuda_frames"] = value
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(name, payload)


@pytest.mark.parametrize("value", ["cuda:", "cuda:0+opencv-cpu", "cuda:bad", "cpu"])
def test_primary_requires_an_unmixed_cuda_device(value):
    recorder = _load_recorder()
    name = "case_K.json"
    payload = _primary_payload(name)
    payload["actual_device"] = value
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(name, payload)


@pytest.mark.parametrize("damage", ["duplicate", "missing", "extra", "boolean_as_int"])
def test_matrix_requires_distinct_fixed_case_names(candidate_run, damage):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()
    if damage == "duplicate":
        args.selfcheck_report[1] = args.selfcheck_report[0]
    elif damage == "missing":
        args.selfcheck_report.pop()
    elif damage == "extra":
        args.selfcheck_report.append(args.selfcheck_report[0])
    else:
        path = args.selfcheck_report[0]
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["case"]["frames"] = True
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("raw", [
    '{"passed": false, "passed": true}',
    '{"metrics": {"difference": NaN}}',
    '{"difference": Infinity}', '{"difference": -Infinity}',
    '{"difference": 1e999}', '[]',
])
def test_report_parser_rejects_ambiguous_or_nonfinite_json(monkeypatch, tmp_path, raw):
    recorder = _load_recorder()
    monkeypatch.setattr(recorder, "_qualification_reports_root", lambda: tmp_path)
    path = tmp_path / "report.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        recorder._read_json_report(path, started_at_ns=1)


def test_report_parser_hashes_exact_bytes_and_enforces_size(monkeypatch, tmp_path):
    recorder = _load_recorder()
    monkeypatch.setattr(recorder, "_qualification_reports_root", lambda: tmp_path)
    path = tmp_path / "report.json"
    raw = b'{"finite": 1.5}\r\n'
    path.write_bytes(raw)
    payload, digest, relative = recorder._read_json_report(path, started_at_ns=1)
    assert payload == {"finite": 1.5}
    assert digest == hashlib.sha256(raw).hexdigest()
    assert relative == "report.json"
    monkeypatch.setattr(recorder, "MAX_REPORT_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="too large"):
        recorder._read_json_report(path, started_at_ns=1)


def test_report_cannot_escape_results(monkeypatch, tmp_path):
    recorder = _load_recorder()
    results = tmp_path / "reports"
    results.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(recorder, "_qualification_reports_root", lambda: results)
    with pytest.raises(ValueError, match="outside results|not in the subpath"):
        recorder._read_json_report(outside, started_at_ns=1)
    with pytest.raises(ValueError):
        recorder._read_json_report(results / ".." / "outside.json", started_at_ns=1)


@pytest.fixture
def candidate_run(monkeypatch, tmp_path):
    recorder, destination, source, runtime, reports = _prepare_recorder(monkeypatch, tmp_path)
    token = "f" * 32
    recorder._create_candidate(SimpleNamespace(
        candidate_token=token,
        started_at_ns=time.time_ns() - 1_000_000_000,
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"],
        report=reports,
    ))
    selfchecks = _write_selfchecks(recorder, source=source, runtime=runtime, token=token)
    args = SimpleNamespace(finalize_token=token, report=reports, selfcheck_report=selfchecks)
    return recorder, destination, source, runtime, args


@pytest.mark.parametrize("field,value", [
    ("subset", 17.9), ("subset", "17"), ("search", 50.9),
    ("fused_threads", 256.9), ("fused_threads", True),
])
def test_selfcheck_case_values_are_not_truncated(candidate_run, field, value):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()
    path = args.selfcheck_report[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["case"][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="shape or identity"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("field", [
    "p99_displacement_difference_px", "max_displacement_difference_px",
    "displacement_outlier_fraction", "p99_correlation_difference",
    "max_correlation_difference", "max_strain_difference",
    "max_inplane_jacobian_difference",
])
@pytest.mark.parametrize("damage", ["missing", "too_large", "boolean", "negative"])
def test_every_selfcheck_metric_is_required_and_bounded(candidate_run, field, damage):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()
    path = args.selfcheck_report[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    if damage == "missing":
        metrics.pop(field)
    elif damage == "too_large":
        metrics[field] = recorder.SELFCHECK_METRIC_LIMITS[field] + 1.0e-5
    elif damage == "boolean":
        metrics[field] = False
    else:
        metrics[field] = -1.0e-5
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="pass flag disagrees|shape or identity|metrics shape"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("damage", [
    "token", "duplicate_case", "schema_bool", "fallback", "algorithm", "failures",
    "source", "runtime", "primary_invalid_shape", "stale_selfcheck",
    "candidate_has_cases", "candidate_future", "candidate_schema_float",
])
def test_finalization_rejects_inconsistent_evidence_without_overwriting(candidate_run, damage):
    recorder, destination, _, _, args = candidate_run
    path = args.selfcheck_report[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if damage == "token":
        payload["qualification_session"] = "0" * 32
    elif damage == "duplicate_case":
        payload["case"] = json.loads(args.selfcheck_report[1].read_text(encoding="utf-8"))["case"]
    elif damage == "schema_bool":
        payload["schema_version"] = True
    elif damage == "fallback":
        payload["cpu_fallback"] = True
    elif damage == "algorithm":
        payload["actual_algorithm"] = "cpu"
    elif damage == "failures":
        payload["failures"] = ["fixture did not complete"]
    elif damage == "source":
        payload["product_integration_hash"] = "0" * 64
    elif damage == "runtime":
        payload["runtime_fingerprint"]["device_index"] = 1
    elif damage == "primary_invalid_shape":
        primary = json.loads(args.report[0].read_text(encoding="utf-8"))
        primary["schema_version"] = True
        args.report[0].write_text(json.dumps(primary), encoding="utf-8")
    elif damage.startswith("candidate_"):
        candidate = json.loads(destination.read_text(encoding="utf-8"))
        if damage == "candidate_has_cases":
            candidate["cases"] = {"C01": {"sha256": "a" * 64, "passed": True}}
        elif damage == "candidate_future":
            candidate["qualification_started_at_ns"] = time.time_ns() + 10**12
        else:
            candidate["schema_version"] = 3.0
        destination.write_text(json.dumps(candidate), encoding="utf-8")
    path.write_text(json.dumps(payload), encoding="utf-8")
    if damage == "stale_selfcheck":
        os.utime(path, ns=(1, 1))
    previous = destination.read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


def test_finalization_accepts_metric_boundaries_and_rejects_token_replay(candidate_run):
    recorder, destination, _, _, args = candidate_run
    for path in args.selfcheck_report:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["case_id"] in recorder._QUALIFICATION_STATE_SAFETY_CASES:
            continue  # These reports have nested, independently checked state metrics.
        if payload["case_id"].startswith(("X", "E-")):
            from scripts.gpu_qualification.extension_contract import EXTENSION_LIMITS
            for variant in payload["variants"]:
                variant["metrics"].update(EXTENSION_LIMITS["icgn" if variant["icgn"] else "zncc"])
        elif payload["case_id"] in recorder._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES:
            from scripts.gpu_qualification.qualify_progressive_carryover import LIMITS
            for variant in payload["variants"]:
                variant["metrics"].update(LIMITS["icgn" if variant["icgn"] else "zncc"])
        elif payload["case_id"].startswith("P"):
            from scripts.gpu_selfcheck import PROGRESSIVE_METRIC_LIMITS
            limits = PROGRESSIVE_METRIC_LIMITS["icgn" if payload["case"]["subpixel"] == "icgn" else "zncc"]
            payload["metrics"].update(limits)
            if "low_texture_metrics" in payload:  # P07-P10 have no low-texture frame.
                payload["low_texture_metrics"].update(limits)
        else:
            payload["metrics"].update(
                recorder.ICGN_SELFCHECK_METRIC_LIMITS
                if payload["case"]["subpixel"] == "icgn"
                else recorder.SELFCHECK_METRIC_LIMITS
            )
        path.write_text(json.dumps(payload), encoding="utf-8")
    assert recorder._finalize(args) == 0
    final = json.loads(destination.read_text(encoding="utf-8"))
    assert final["passed"] is True
    assert "candidate_token" not in final
    assert final["qualification_session_sha256"] == hashlib.sha256(args.finalize_token.encode("ascii")).hexdigest()
    with pytest.raises(ValueError, match="does not match this session"):
        recorder._finalize(args)


def test_replace_failure_preserves_record_and_cleans_temporary(candidate_run, monkeypatch):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()

    def fail_replace(source, target):
        assert Path(source).is_file()
        assert Path(target) == destination
        raise OSError("simulated replace failure")

    monkeypatch.setattr(recorder.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


@pytest.mark.parametrize("change", ["product", "worker", "environment", "device"])
def test_live_identity_drift_prevents_finalization(candidate_run, change):
    recorder, destination, source, runtime, args = candidate_run
    previous = destination.read_bytes()
    if change == "product":
        source["product_integration_hash"] = "0" * 64
    elif change == "worker":
        source["worker_identity"]["source_hash"] = "0" * 64
    elif change == "environment":
        source["product_environment"]["numpy"] = "changed"
    else:
        runtime["device_index"] = 1
    with pytest.raises(RuntimeError, match="changed during qualification"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


def test_partial_write_failure_preserves_record_and_cleans_temporary(candidate_run, monkeypatch):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()
    create_temporary = recorder.tempfile.NamedTemporaryFile

    class FailingWrite:
        def __init__(self, *args, **kwargs):
            self.stream = create_temporary(*args, **kwargs)
            self.name = self.stream.name

        def __enter__(self):
            self.stream.__enter__()
            return self

        def write(self, content):
            self.stream.write(content[:8])
            raise OSError("simulated partial write failure")

        def __exit__(self, *exc):
            return self.stream.__exit__(*exc)

    monkeypatch.setattr(recorder.tempfile, "NamedTemporaryFile", FailingWrite)
    with pytest.raises(OSError, match="simulated partial write failure"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


@pytest.mark.parametrize("field,key,value", [
    ("worker_identity", "schema_version", True),
    ("worker_identity", "schema_version", 1.0),
    ("runtime_fingerprint", "device_index", False),
    ("runtime_fingerprint", "device_index", 0.0),
])
def test_selfcheck_identity_preserves_json_types(candidate_run, field, key, value):
    recorder, destination, _, _, args = candidate_run
    previous = destination.read_bytes()
    path = args.selfcheck_report[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field][key] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="pass flag disagrees|shape or identity|metrics shape"):
        recorder._finalize(args)
    assert destination.read_bytes() == previous
