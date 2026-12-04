"""Test GPU qualification records and related scripts with synthetic reports
and engine stubs.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_QUALIFICATION_DIR = REPO_ROOT / "scripts" / "gpu_qualification"
RECORDER_PATH = GPU_QUALIFICATION_DIR / "record_product_qualification.py"
SELFCHECK_PATH = REPO_ROOT / "scripts" / "gpu_selfcheck.py"
QUALIFICATION_IMPORT_SCRIPTS = (
    RECORDER_PATH,
    SELFCHECK_PATH,
    GPU_QUALIFICATION_DIR / "audit_wide_fast_math.py",
    GPU_QUALIFICATION_DIR / "benchmark_shinari_2d_product.py",
    GPU_QUALIFICATION_DIR / "qualify_shinari_2d.py",
    GPU_QUALIFICATION_DIR / "soak_cuda.py",
)


def _load_recorder():
    spec = importlib.util.spec_from_file_location(
        "gpu_qualification_recorder_test", RECORDER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


def _load_selfcheck():
    spec = importlib.util.spec_from_file_location(
        "gpu_product_selfcheck_test", SELFCHECK_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


def _primary_payload(name: str) -> dict:
    common = {"schema_version": 1, "passed": True, "created_at": "now"}
    if name == "case_K.json":
        return {**common, "actual_device": "cuda:0", "points": 10, "float64_neither_matches": 0}
    if name in ("case_L-parabola.json", "case_L-icgn.json", "case_L-icgn-quadratic.json"):
        payload = {
            **common, "numerical_mode": "fast", "actual_device": "cuda:0",
            "actual_cuda_frames": 100, "pure_gpu_proven": True,
            "exact_repeat": True, "memory_growth_bytes": 0,
        }
        if name != "case_L-parabola.json":
            payload.update(subpixel_method="icgn", icgn_interp="bspline5", icgn_actual_device="cuda:0",
                           icgn_shape="quadratic" if name == "case_L-icgn-quadratic.json" else "affine")
            payload["case"] = {"fixture_id": "dense-speckle-icgn-v1", "fixture_seed": 77}
        return payload
    raise AssertionError(name)


def _matrix_payload(case_id: str, *, source: dict, runtime: dict, token: str) -> dict:
    selfcheck = _load_selfcheck()
    row = next(value for value in selfcheck.MATRIX_CASES if value[0] == case_id)
    _, capability, image, dtype, subset, search, step = row
    subpixel, _, interpolation = capability.partition(":")
    interpolation = interpolation or "bspline5"
    return {
        "schema_version": 1, "created_at": "now", "case_id": case_id,
        "capability": capability, "passed": True, "failures": [],
        "qualification_session": token, **source, "runtime_fingerprint": runtime,
        "case": {
            "image": image, "dtype": dtype, "subset": subset, "search": search,
            "step": step, "subpixel": subpixel, "icgn_interp": interpolation,
            "points": 10, "frames": 2 if case_id == "C19" else 4, "fused_threads": 512,
            "displacement_outlier_threshold_px": 5.0e-3,
        },
        "metrics": {
            "cpu_seconds": 2.0, "gpu_seconds": 1.0, "speedup": 2.0,
            "truth_rmse_cpu_px": 0.001, "truth_rmse_gpu_px": 0.001,
            "paired_valid_points": 40,
            "p99_displacement_difference_px": 1.0e-4,
            "max_displacement_difference_px": 1.0e-4,
            "displacement_outlier_fraction": 0.0,
            "p99_correlation_difference": 1.0e-4,
            "max_correlation_difference": 1.0e-4,
            "max_strain_difference": 1.0e-4,
            "inplane_jacobian_shapes_equal": True,
            "inplane_jacobian_finite_masks_equal": True,
            "max_inplane_jacobian_difference": 1.0e-4,
            "max_grid_difference_px": 1.0e-4,
            "affine_gradients_compared": subpixel == "icgn",
            "max_affine_gradient_difference": 1.0e-4 if subpixel == "icgn" else None,
            "valid_point_sets_equal": True, "planned_backend": "gpu",
            "actual_backend": "gpu", "cpu_fallback": False,
            "gpu_metadata_valid": True, "repeated_frames_equal": True,
            **({"candidate_switch_frames_cpu": [{"point_count": 10, "count": 6, "sha256": "c" * 64}] * 2,
                "candidate_switch_frames_gpu": [{"point_count": 10, "count": 6, "sha256": "c" * 64}] * 2,
                "candidate_switch_sets_equal": True, "candidate_switch_exercised": True}
               if case_id == "C19" else {}),
        },
        "actual_device": "cuda:0", "actual_algorithm": "cupy-fused-shared",
        "image_edge_policy": "one_sided",
        "cpu_fallback": False, "actual_subpixel_method": subpixel,
        "actual_icgn_interpolation": interpolation if subpixel == "icgn" else "",
    }


def _prepare_recorder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    recorder = _load_recorder()
    results = tmp_path / "qualification-reports"
    results.mkdir(parents=True)
    destination = tmp_path / "qualification.json"
    source = {
        "product_integration_hash": "a" * 64,
        "worker_identity": {
            "schema_version": 1,
            "package": "shinari-gpu-zncc",
            "version": "test",
            "build_id": "test-build",
            "qualification_id": "test-qualification",
            "source_hash": "b" * 64,
        },
        "product_environment": {
            "python_executable": "test-product-python",
            "python": "3.14.0",
            "numpy": "test",
            "opencv": "test",
        },
    }
    runtime = {
        "runtime_python": "test-python",
        "python": "3.14.0",
        "numpy": "test",
        "opencv": "test",
        "cupy": "test",
        "cuda_driver": 13000,
        "cuda_runtime": 13000,
        "device_index": 0,
        "device_name": "test GPU",
        "gpu_uuid": "gpu-00112233445566778899aabbccddeeff",
        "gpu_pci_bus_id": "0000:65:00.0",
        "gpu_identity_kind": "uuid",
        "gpu_physical_identity": (
            "gpu-00112233445566778899aabbccddeeff"
        ),
        "compute_capability": "8.9",
        "total_vram_bytes": 16 * 1024 ** 3,
    }
    monkeypatch.setattr(recorder, "PRODUCT_ROOT", tmp_path)
    monkeypatch.setattr(
        recorder, "_qualification_reports_root", lambda: results
    )
    monkeypatch.setattr(recorder, "_qualification_manifest_path", lambda: destination)
    monkeypatch.setattr(recorder, "_source_fingerprint", lambda: dict(source))
    monkeypatch.setattr(recorder, "_live_runtime_fingerprint", lambda: dict(runtime))
    reports = []
    for name in (f"case_{value}.json" for value in recorder._QUALIFICATION_EXTRA_CASES
                 if value in ("K", "L-parabola", "L-icgn", "L-icgn-quadratic")):
        path = results / name
        path.write_text(
            json.dumps(_primary_payload(name)), encoding="utf-8"
        )
        reports.append(path)
    return recorder, destination, source, runtime, reports


def _write_selfchecks(recorder, *, source: dict, runtime: dict, token: str) -> list[Path]:
    selfchecks = []
    for case_id in recorder._QUALIFICATION_MATRIX_CASES:
        payload = _matrix_payload(case_id, source=source, runtime=runtime, token=token)
        path = recorder._qualification_reports_root() / f"case_{case_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        selfchecks.append(path)
    for case_id in recorder._QUALIFICATION_PROGRESSIVE_CASES:
        payload = _progressive_payload(case_id, source=source, runtime=runtime, token=token)
        path = recorder._qualification_reports_root() / f"case_{case_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        selfchecks.append(path)
    for case_id in (*recorder._QUALIFICATION_STATEFUL_CASES, *recorder._QUALIFICATION_QUADRATIC_CASES,
                    *recorder._QUALIFICATION_EXTENSION_CASES):
        payload = _extension_payload(case_id, source=source, runtime=runtime, token=token)
        path = recorder._qualification_reports_root() / f"case_{case_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        selfchecks.append(path)
    from tests.gpu_stateful_contract_support import stateful_payload
    for case_id in recorder._QUALIFICATION_STATE_SAFETY_CASES:
        payload = stateful_payload(case_id, source=source, runtime=runtime, token=token)
        path = recorder._qualification_reports_root() / f"case_{case_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        selfchecks.append(path)
    for case_id in recorder._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES:
        payload = progressive_carryover_payload(case_id, source=source, runtime=runtime, token=token)
        path = recorder._qualification_reports_root() / f"case_{case_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        selfchecks.append(path)
    return selfchecks


def progressive_carryover_record(case_id):
    """The final image's execution record a Q report keeps (CPU-only stub, not CUDA evidence)."""
    from scripts.gpu_qualification import qualify_progressive_carryover as qpc
    subpixel, interpolation, shape = qpc.solver(case_id)
    record = {"last_actual_device": "cuda:0", "last_cpu_verified_subsets": 0,
              "selected_backend": "cuda-fused", "image_edge_policy": "one_sided",
              "last_kernel_ms": 1.0, "last_subpixel_method": subpixel,
              "last_algorithm": "cupy-fused-shared",
              "progressive": {"numerical_device": "cuda",
                              "row_status_semantics": "progressive-carryover-v1",
                              "template_source": qpc.WORKER_TEMPLATE_SOURCE,
                              "config": {"subset_sequence": list(qpc.SUBSET_SEQUENCE),
                                         "refine_search_radii": list(qpc.PROGRESSIVE["refine_search_radii"])},
                              "stages": [{"subset_size": size, "accepted_count": 1}
                                         for size in qpc.SUBSET_SEQUENCE]}}
    if subpixel == "icgn":
        record["icgn"] = {"interpolation": interpolation, "shape": shape, "actual_device": "cuda:0"}
    return record


def progressive_carryover_payload(case_id, *, source, runtime, token):
    """A passing Q report: every check of every variant and every flag holds (not CUDA evidence)."""
    from scripts.gpu_qualification import qualify_progressive_carryover as qpc
    spec = qpc.case_spec(case_id)
    icgn = spec["subpixel"] == "icgn"
    variants = []
    for name in spec["variants"]:
        metrics = dict.fromkeys(qpc.AGREEMENT_FLAGS, True)
        metrics.update(dict.fromkeys(qpc.LIMITS["icgn" if icgn else "zncc"], 0.0))
        metrics.update(dict.fromkeys(qpc.COUNT_KEYS, 1))
        metrics.update(cpu_seconds=1.0, gpu_seconds=1.0, gpu_frames=qpc.variant_frames(name),
                       gpu_points=10, valid_frames=qpc.expected_frame_validity(case_id, name))
        if icgn:
            # Sessions of 33, 29, 25 and 21 px made after the target's, in
            # that order, and 33 launched again (the scene's flat squares).
            metrics.update(icgn_session_creation_order=[17, 33, 29, 25, 21],
                           intermediate_subset_sizes=[21, 25, 29, 33],
                           larger_session_launches_after_smaller_creation=5)
        variants.append({"name": name, "icgn": icgn, "metrics": metrics,
                         "provider_record": progressive_carryover_record(case_id),
                         "input_sha256": ["0" * 64] * (qpc.variant_frames(name) + 1)})
    return {"schema_version": 1, "case_id": case_id, "capability": spec["capability"],
            "case": spec, "created_at": "now", "qualification_session": token, **source,
            "runtime_fingerprint": runtime, "passed": True, "failures": [],
            "flags": qpc.case_flags(case_id, variants), "variants": variants,
            "metrics": {"cpu_seconds": 1.0, "gpu_seconds": 1.0}}


def _extension_payload(case_id, *, source, runtime, token):
    """Synthetic report for validation tests; this is not CUDA evidence."""
    from scripts.gpu_qualification.extension_contract import (
        case_spec, REQUIRED_FLAGS, EXTENSION_LIMITS, variant_uses_icgn, expected_frame_validity,
    )
    spec = case_spec(case_id)
    variants = []
    for name in spec.get("variants", [spec.get("capability")]):
        metrics = dict.fromkeys(REQUIRED_FLAGS, True)
        metrics.update(dict.fromkeys(EXTENSION_LIMITS['icgn'], 0.0))
        metrics.update(cpu_seconds=1.0, gpu_seconds=1.0, gpu_frames=spec['frames'], gpu_points=10)
        metrics['valid_frames'] = expected_frame_validity(case_id, name)
        if case_id.startswith('E-fallback') and name.startswith('adaptive'):
            metrics.update(final_lost_count=16, final_fail_max=3)
        variants.append({'name': name, 'icgn': variant_uses_icgn(case_id, name),
            'metrics': metrics, 'provider_record': {'last_actual_device': 'cuda:0',
                'last_cpu_verified_subsets': 0, 'selected_backend': 'cuda-fused',
                'image_edge_policy': 'one_sided'}})
    return {'schema_version': 1, 'case_id': case_id, 'case': spec, 'created_at': 'now',
            'qualification_session': token, **source, 'runtime_fingerprint': runtime,
            'passed': True, 'failures': [], 'metrics': {}, 'variants': variants}


@functools.lru_cache(maxsize=1)
def _progressive_fixtures():
    """One self-check module and its progressive fixtures by case ID (deterministic).

    Built once: report stubs for all ten progressive cases are written inside the
    measured interval of test_gpu_check_matrix.test_duration_is_recorded.
    """
    module = _load_selfcheck()
    return module, {case["case_id"]: case for case in module._progressive_cases()}


def _progressive_payload(case_id, *, source, runtime, token):
    """CPU-only report stub; this is never evidence of a real CUDA run."""
    module, cases = _progressive_fixtures()
    case = cases[case_id]
    progress = {"config": {"subset_sequence": [33, 29, 25, 21, 17, 15],
                           "refine_search_radii": [4, 8, 12]},
                "numerical_device": "cuda", "row_status_semantics": "progressive-match-v1",
                "stages": [{"subset_size": size, "accepted_count": 1}
                           for size in (33, 29, 25, 21, 17, 15)]}
    limits = module.PROGRESSIVE_METRIC_LIMITS["icgn" if case["subpixel"] == "icgn" else "zncc"]
    metrics = {key: 0.0 for key in limits}
    metrics.update(dict.fromkeys(module._progressive_required_flags(case), True))
    metrics.update(cpu_seconds=1.0, gpu_seconds=1.0)
    payload = {"schema_version": 1, "created_at": "now", "case_id": case_id,
               "capability": case["capability"], "passed": True, "failures": [],
               "qualification_session": token, **source, "runtime_fingerprint": runtime,
               "metrics": metrics,
               "case": module._progressive_case_record(case),
               "provider_record": {"last_actual_device": "cuda:0", "last_cpu_verified_subsets": 0, "last_kernel_ms": 1.0,
                                   "image_edge_policy": "one_sided",
                                   "last_algorithm": "cupy-fused-shared", "last_subpixel_method": case["subpixel"],
                                   "icgn": {"interpolation": case["icgn_interp"], "shape": case["icgn_shape"],
                                            "actual_device": "cuda:0"},
                                   "progressive": progress}}
    if case_id in module.PROGRESSIVE_SESSION_ORDER_CASES:
        # The order of P07-P10's frames (target 15 at the start; 33 in frame 1;
        # 21, 25 and 29 in frame 2, after which 33 runs again in frames 2-4).
        metrics.update(icgn_session_creation_order=[15, 33, 21, 25, 29],
                       intermediate_subset_sizes=[21, 25, 29, 33],
                       larger_session_launches_after_smaller_creation=3)
    else:
        payload["low_texture_fixture"] = module._progressive_unsafe_evidence(case)
        payload["low_texture_metrics"] = {**{key: 0.0 for key in limits},
            "numeric_masks_equal": True, "selected_subset_sizes_equal": True,
            "diagnostics_equal": True, "cuda_stages_proven": True}
    return payload


def test_historical_reports_cannot_finalize_current_candidate(monkeypatch, tmp_path):
    recorder, destination, source, runtime, reports = _prepare_recorder(monkeypatch, tmp_path)
    token = "c" * 32
    started_at_ns = time.time_ns() - 1_000_000_000
    assert recorder._create_candidate(SimpleNamespace(
        candidate_token=token, started_at_ns=started_at_ns,
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"], report=[],
    )) == 0
    selfchecks = _write_selfchecks(recorder, source=source, runtime=runtime, token=token)
    for report in reports:
        os.utime(report, ns=(started_at_ns - 10_000_000_000,) * 2)
    previous = destination.read_bytes()
    with pytest.raises(ValueError, match="stale"):
        recorder._finalize(SimpleNamespace(finalize_token=token, report=reports, selfcheck_report=selfchecks))
    assert destination.read_bytes() == previous


def test_candidate_requires_complete_structured_selfcheck_matrix_to_finalize(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    recorder, destination, source, runtime, reports = _prepare_recorder(
        monkeypatch, tmp_path
    )
    token = "d" * 32
    started_at_ns = time.time_ns() - 1_000_000_000
    candidate_args = SimpleNamespace(
        candidate_token=token,
        started_at_ns=started_at_ns,
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"],
        report=reports,
    )
    assert recorder._create_candidate(candidate_args) == 0
    candidate = json.loads(destination.read_text(encoding="utf-8"))
    assert candidate["passed"] is False
    assert candidate["candidate"] is True
    assert candidate["schema_version"] == 10
    assert candidate["capabilities"] == dict.fromkeys(recorder.GPU_CAPABILITY_KEYS, True)
    assert candidate["cases"] == candidate["speed"] == {}
    assert candidate["duration_s"] == 0.0

    selfchecks = _write_selfchecks(
        recorder, source=source, runtime=runtime, token=token
    )

    incomplete_args = SimpleNamespace(
        finalize_token=token,
        report=reports,
        selfcheck_report=selfchecks[:-1],
    )
    with pytest.raises(ValueError, match="report set differs"):
        recorder._finalize(incomplete_args)

    final_args = SimpleNamespace(
        finalize_token=token,
        report=reports,
        selfcheck_report=selfchecks,
    )
    assert recorder._finalize(final_args) == 0
    final = json.loads(destination.read_text(encoding="utf-8"))
    assert final["passed"] is True
    assert final["candidate"] is False
    assert all(case["passed"] for case in final["cases"].values())
    assert "candidate_token" not in final
    assert len(final["cases"]) == 90
    assert len(final["speed"]) == 19
    assert final["schema_version"] == 10
    assert final["capabilities"] == candidate["capabilities"]


@pytest.mark.parametrize(
    "memory_growth_bytes, accepted",
    [
        (0, True),
        (1, True),
        (1024 ** 2, True),
        (1024 ** 2 + 1, False),
    ],
)
def test_soak_memory_growth_boundary_matches_soak_gate(
    memory_growth_bytes: int, accepted: bool,
) -> None:
    recorder = _load_recorder()
    payload = _primary_payload("case_L-parabola.json")
    payload["memory_growth_bytes"] = memory_growth_bytes

    if accepted:
        recorder._validate_primary_report(
            "case_L-parabola.json", payload
        )
    else:
        with pytest.raises(ValueError, match="lacks required GPU evidence"):
            recorder._validate_primary_report(
                "case_L-parabola.json", payload
            )


@pytest.mark.parametrize(
    "damage",
    ["missing_shape", "missing_mask", "missing_max", "over_limit"],
)
def test_recorder_rejects_incomplete_jacobian_selfcheck_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    damage: str,
) -> None:
    recorder, destination, source, runtime, reports = _prepare_recorder(
        monkeypatch, tmp_path
    )
    token = "e" * 32
    started_at_ns = time.time_ns() - 1_000_000_000
    assert recorder._create_candidate(SimpleNamespace(
        candidate_token=token,
        started_at_ns=started_at_ns,
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"],
        report=reports,
    )) == 0
    selfchecks = _write_selfchecks(
        recorder, source=source, runtime=runtime, token=token
    )
    damaged = json.loads(selfchecks[0].read_text(encoding="utf-8"))
    metrics = damaged["metrics"]
    if damage == "missing_shape":
        metrics.pop("inplane_jacobian_shapes_equal")
    elif damage == "missing_mask":
        metrics.pop("inplane_jacobian_finite_masks_equal")
    elif damage == "missing_max":
        metrics.pop("max_inplane_jacobian_difference")
    elif damage == "over_limit":
        metrics["max_inplane_jacobian_difference"] = 5.0e-3 + 1.0e-12
    else:  # pragma: no cover - parametrization is exhaustive
        raise AssertionError(damage)
    selfchecks[0].write_text(json.dumps(damaged), encoding="utf-8")

    with pytest.raises(ValueError, match="pass flag disagrees|metrics shape"):
        recorder._finalize(SimpleNamespace(
            finalize_token=token,
            report=reports,
            selfcheck_report=selfchecks,
        ))
    candidate = json.loads(destination.read_text(encoding="utf-8"))
    assert candidate["candidate"] is True


def _numeric_result(inplane_jacobian: np.ndarray) -> SimpleNamespace:
    scalar = np.ones((2, 2), dtype=np.float64)
    return SimpleNamespace(
        displacements=np.ones((2, 2, 2), dtype=np.float64),
        correlation=scalar.copy(),
        grid_x=scalar.copy(),
        grid_y=scalar.copy(),
        exx=scalar.copy(),
        eyy=scalar.copy(),
        exy=scalar.copy(),
        inplane_jacobian=inplane_jacobian,
    )


def test_selfcheck_compares_jacobian_shape_mask_and_maximum_difference() -> None:
    selfcheck = _load_selfcheck()
    cpu = _numeric_result(np.asarray([[1.0, np.nan], [1.0, 1.0]]))
    gpu = _numeric_result(np.asarray([[1.002, np.nan], [1.0, 1.0]]))

    result = selfcheck._numeric_differences([cpu], [gpu])

    assert result[0] == []
    assert result[7] is True
    assert result[8] is True
    assert result[9] == pytest.approx(2.0e-3)

    shape_mismatch = _numeric_result(np.ones((1, 2), dtype=np.float64))
    result = selfcheck._numeric_differences([cpu], [shape_mismatch])
    assert result[7] is False
    assert result[8] is False

    mask_mismatch = _numeric_result(
        np.asarray([[1.0, 1.0], [1.0, 1.0]])
    )
    result = selfcheck._numeric_differences([cpu], [mask_mismatch])
    assert result[7] is True
    assert result[8] is False


@pytest.mark.parametrize(
    ("quantity", "expected_metrics"),
    [
        ("displacement", {1: float("inf"), 2: float("inf"), 3: 1.0}),
        ("correlation", {4: float("inf"), 5: float("inf")}),
        ("strain", {6: float("inf")}),
    ],
)
def test_selfcheck_fails_when_no_paired_finite_values(
    quantity: str, expected_metrics: dict[int, float]
) -> None:
    selfcheck = _load_selfcheck()
    cpu = _numeric_result(np.ones((2, 2), dtype=np.float64))
    gpu = _numeric_result(np.ones((2, 2), dtype=np.float64))
    for side in (cpu, gpu):
        if quantity == "displacement":
            side.displacements[:] = np.nan
        elif quantity == "correlation":
            side.correlation[:] = np.nan
        else:
            side.exx[:] = np.nan
            side.eyy[:] = np.nan
            side.exy[:] = np.nan

    result = selfcheck._numeric_differences([cpu], [gpu])

    assert f"no paired finite {quantity} values to compare" in result[0]
    for index, value in expected_metrics.items():
        assert result[index] == value


def test_selfcheck_help_explains_scope_and_units(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    selfcheck = _load_selfcheck()
    monkeypatch.setattr(selfcheck.sys, "argv", ["gpu_selfcheck.py", "--help"])
    with pytest.raises(SystemExit) as captured:
        selfcheck.main()
    assert captured.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "not evaluated" in text
    assert "0.005 px" in text
    assert "dimensionless" in text


def test_recorder_has_no_boolean_selfcheck_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _load_recorder()
    monkeypatch.setattr(
        recorder.sys,
        "argv",
        ["record_product_qualification.py", "--selfcheck-passed"],
    )
    with pytest.raises(SystemExit) as captured:
        recorder.main()
    assert captured.value.code == 2


def test_qualification_imports_ignore_inherited_path_packages(
    tmp_path: Path,
) -> None:
    attacker_root = tmp_path / "inherited-path"
    marker_source = (
        "import os\n"
        "from pathlib import Path\n"
        "Path(os.environ['SHINARI_IMPORT_MARKER']).write_text("
        "__name__, encoding='utf-8')\n"
        "raise RuntimeError('inherited package was imported')\n"
    )
    for package in ("src", "integration", "shinari_gpu_zncc"):
        package_root = attacker_root / package
        package_root.mkdir(parents=True)
        (package_root / "__init__.py").write_text(
            marker_source, encoding="utf-8"
        )

    inherited_paths = (
        attacker_root,
        REPO_ROOT,
        REPO_ROOT / "src" / "gpu_worker",
        GPU_QUALIFICATION_DIR,
    )
    for script in QUALIFICATION_IMPORT_SCRIPTS:
        marker = tmp_path / f"{script.stem}.imported"
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            str(path) for path in inherited_paths
        )
        environment["SHINARI_IMPORT_MARKER"] = str(marker)
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import runpy, sys; "
                    "runpy.run_path(sys.argv[1], "
                    "run_name='qualification_import_guard')"
                ),
                str(script),
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
        assert completed.returncode == 0, (
            f"{script.name} imported from an inherited path:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
        assert not marker.exists(), (
            f"{script.name} imported inherited package "
            f"{marker.read_text(encoding='utf-8')}"
        )


def test_qualification_launcher_source_has_isolation_and_environment_restore_steps(
) -> None:
    launcher = (GPU_QUALIFICATION_DIR / "qualify_product.ps1").read_text(
        encoding="utf-8"
    )
    # Inspect launcher text for the expected helper calls and isolated flags.
    # Environment restoration is checked structurally, without running PowerShell.
    # Installation check or, for full validation, the fingerprint, start time,
    # candidate, validation cases and finalization.
    # Runtime: audit, parabola soak, IC-GN soak, quadratic IC-GN soak.
    assert launcher.count("-FilePath $ProductPython") == 11
    assert launcher.count("-FilePath $RuntimePython") == 4
    assert launcher.count("'-I', '-X', 'utf8', '-B'") == 15
    assert "& $ProductPython" not in launcher
    assert "& $RuntimePython" not in launcher
    assert "$PreviousPythonEnvironment = @{}" in launcher
    assert "Get-ChildItem Env:" in launcher
    assert "-match '^PYTHON'" in launcher
    assert "$PreviousPythonEnvironment.GetEnumerator()" in launcher
    assert "[System.EnvironmentVariableTarget]::Process" in launcher


@pytest.fixture
def wide_math_audit(monkeypatch: pytest.MonkeyPatch):
    # The script deliberately replaces sys.path in place during import.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location(
        "gpu_wide_math_audit_test", GPU_QUALIFICATION_DIR / "audit_wide_fast_math.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


@pytest.mark.parametrize(
    "case, expected",
    [
        ("perfect", True),
        ("gpu_float64_match", True),
        ("cpu_float64_match", False),
        ("neither_float64_match", False),
        ("cpu_invalid", False),
        ("gpu_invalid", False),
        ("both_invalid", False),
        ("all_invalid", False),
        ("cpu_nan", False),
        ("gpu_nan", False),
        ("all_nan", False),
        ("gpu_inf", False),
        ("p99_at_limit", True),
        ("p99_above_limit", False),
        ("tail_at_limit", True),
        ("tail_above_limit", False),
        ("sixteen_mismatches", True),
        ("seventeen_mismatches", False),
        ("cpu_verification", False),
        ("cpu_device", False),
    ],
)
def test_wide_math_audit_result_boundaries(
    wide_math_audit, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str], case: str, expected: bool,
) -> None:
    audit = wide_math_audit
    count = 10_000  # One tail outlier is exactly the permitted 1 / 10,000.
    centers = np.tile(np.array([[8.0, 8.0]]), (count, 1))

    def result(device):
        return SimpleNamespace(
            peak_x=np.full(count, 50), peak_y=np.full(count, 50),
            valid=np.ones(count, dtype=bool), score=np.ones(count),
            cross=np.ones((count, 5)), u=np.zeros(count), v=np.zeros(count),
            actual_device=device, algorithm="test", cpu_verified_subsets=0,
        )

    cpu, gpu = result("cpu"), result("cuda:0")
    # Make one integer peak differ without changing u or v, so the float64
    # reference check is tested apart from the displacement-difference limits.
    if case != "perfect":
        cpu.peak_x[0] = 49
    if case == "cpu_float64_match":
        reference_peak = (49, 50)
    elif case == "neither_float64_match":
        reference_peak = (48, 50)
    else:
        reference_peak = (50, 50)
    if "invalid" in case:
        selected = [cpu, gpu] if case in ("both_invalid", "all_invalid") else [
            cpu if case == "cpu_invalid" else gpu
        ]
        rows = slice(None) if case == "all_invalid" else -1
        for selected_result in selected:
            selected_result.valid[rows] = False
            selected_result.u[rows] = np.nan
    if case in ("cpu_nan", "gpu_nan", "gpu_inf", "all_nan"):
        selected_result = cpu if case == "cpu_nan" else gpu
        rows = slice(None) if case == "all_nan" else -1
        selected_result.u[rows] = np.inf if case == "gpu_inf" else np.nan
    if case in ("p99_at_limit", "p99_above_limit"):
        gpu.u[:] = 1.0e-3 if case == "p99_at_limit" else np.nextafter(1.0e-3, np.inf)
    if case in ("tail_at_limit", "tail_above_limit"):
        gpu.u[:1 if case == "tail_at_limit" else 2] = 0.006
    if case in ("sixteen_mismatches", "seventeen_mismatches"):
        cpu.peak_x[:16 if case == "sixteen_mismatches" else 17] = 49
    if case == "cpu_verification":
        gpu.cpu_verified_subsets = 1
    if case == "cpu_device":
        gpu.actual_device = "cpu"

    class Matcher:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def match(self, current):
            return self.value

    reference_calls = []

    def float64_peak(*args):
        reference_calls.append(1)
        return reference_peak

    monkeypatch.setattr(audit, "_speckle", lambda: np.ones((32, 32), dtype=np.uint8))
    monkeypatch.setattr(audit, "_centers", lambda *args: centers)
    monkeypatch.setattr(audit, "OpenCVCPUZNCCMatcher", lambda *a, **k: Matcher(cpu))
    monkeypatch.setattr(audit, "CupyFusedZNCCMatcher", lambda *a, **k: Matcher(gpu))
    monkeypatch.setattr(audit, "_exact_peak", float64_peak)
    monkeypatch.setattr(audit, "displacements_from_compact", lambda value, *a: (value.u, value.v))
    output = tmp_path / "wide-math.json"
    monkeypatch.setattr(sys, "argv", [str(audit.__file__), "--output", str(output)])
    exit_code = audit.main()
    payload = json.loads(
        output.read_text(encoding="utf-8"),
        parse_constant=lambda value: pytest.fail(f"non-standard JSON number: {value}"),
    )
    assert payload["passed"] is expected
    assert exit_code == (0 if expected else 1)
    assert len(reference_calls) <= 16
    if "invalid" in case or case in ("cpu_nan", "gpu_nan", "gpu_inf", "all_nan"):
        assert payload["unusable_points"] >= 1
    capsys.readouterr()


@pytest.mark.parametrize("center", [(8, 8), (24, 24), (39, 39)])
def test_wide_math_audit_float64_reference_identity(wide_math_audit, center) -> None:
    image = wide_math_audit._speckle(size=48, seed=20)
    geometry = wide_math_audit.ZNCCGeometry(17, 5)
    assert wide_math_audit._exact_peak(image, image, np.array(center), geometry) == (5, 5)


def test_wide_math_audit_centers_keep_whole_templates_in_image(wide_math_audit) -> None:
    centers = wide_math_audit._centers(size=21)
    assert np.all(centers >= 8)
    assert np.all(centers + 8 < 21)


@pytest.fixture
def product_benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location(
        "gpu_product_benchmark_test",
        GPU_QUALIFICATION_DIR / "benchmark_shinari_2d_product.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


@pytest.mark.parametrize("case, expected", [
    ("perfect", True), ("both_nan", False), ("all_nan", False),
    ("both_inf", False), ("missing_correlation", False),
    ("pipeline_early_corruption", False), ("sync_early_corruption", False),
    ("cpu_early_corruption", False), ("pipeline_missing_frame", False),
    ("math_string_pass", False), ("math_wrong_step", False),
    ("p99_at_limit", True), ("p99_above_limit", False),
    ("tail_at_limit", True), ("tail_above_limit", False),
    ("correlation_at_limit", True), ("correlation_above_limit", False),
    ("truth_above_limit", False), ("speed_at_limit", True),
    ("speed_below_limit", True),
    ("reference_grid_mismatch", False),
    ("reference_grid_roundoff", True),
    ("all_strain_nan", False), ("all_jacobian_missing", False),
    ("derived_shape_mismatch", False),
])
def test_product_benchmark_boundaries(
    product_benchmark, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str], case: str, expected: bool,
) -> None:
    from copy import deepcopy

    benchmark = product_benchmark
    shape = (100, 100)  # One bad point is exactly 1 / 10,000.
    reference_x, reference_y = np.meshgrid(np.arange(100), np.arange(100))

    def result():
        return SimpleNamespace(
            displacements=np.broadcast_to([0.61, 0.47], (*shape, 2)).copy(),
            correlation=np.ones(shape), ref_x=reference_x, ref_y=reference_y,
            grid_x=reference_x.copy(), grid_y=reference_y.copy(),
            exx=np.zeros(shape), eyy=np.zeros(shape), exy=np.zeros(shape),
            inplane_jacobian=np.ones(shape),
        )

    cpu, gpu = result(), result()
    if case == "all_strain_nan":
        cpu.exx[:] = gpu.exx[:] = np.nan
    if case == "all_jacobian_missing":
        cpu.inplane_jacobian = gpu.inplane_jacobian = None
    if case == "derived_shape_mismatch":
        cpu.exx = np.empty((0, 0))
        gpu.eyy = np.ones((100, 1))
    if case == "reference_grid_mismatch":
        gpu.ref_x = gpu.ref_x + 1
    if case == "reference_grid_roundoff":
        gpu.ref_x = gpu.ref_x + float(np.spacing(np.float32(256)))
    if case in ("both_nan", "all_nan", "both_inf"):
        for item in (cpu, gpu):
            item.displacements[... if case == "all_nan" else (0, 0)] = (
                np.inf if case == "both_inf" else np.nan
            )
    if case == "missing_correlation":
        cpu.correlation[0, 0] = gpu.correlation[0, 0] = np.nan
    if case in ("p99_at_limit", "p99_above_limit"):
        # Use exact zero as the CPU baseline to avoid addition roundoff.
        cpu.displacements[..., 0] = 0.0
        gpu.displacements[..., 0] = (
            1.0e-3 if case == "p99_at_limit" else np.nextafter(1.0e-3, np.inf)
        )
    if case in ("tail_at_limit", "tail_above_limit"):
        gpu.displacements[0, :1 if case == "tail_at_limit" else 2, 0] += 0.006
    if case in ("correlation_at_limit", "correlation_above_limit"):
        cpu.correlation[:] = 0.0
        gpu.correlation[:] = (
            2.0e-3 if case == "correlation_at_limit" else np.nextafter(2.0e-3, np.inf)
        )
    if case == "truth_above_limit":
        # A tiny baseline error permits a truth-ratio failure below p99's limit.
        cpu.displacements[:] = [0.51, 0.47]
        gpu.displacements[:] = [0.5101, 0.47]
    clock = [0.0]

    class Engine:
        def __init__(self, is_gpu=False):
            self.is_gpu = is_gpu
            self.calls = 0
            self.closed = False
            self.provider = SimpleNamespace()
            self.provider.worker_client = SimpleNamespace(match=lambda: None)

            def match():
                self.provider.worker_client.match()
                clock[0] += 0.03125

            self.provider.match = match

        def set_reference_image(self, *args):
            pass

        def process_frame(self, *args):
            self.calls += 1
            if self.is_gpu:
                self.provider.match()
            clock[0] += 0.09375 if self.is_gpu else 1.25
            item = deepcopy(gpu if self.is_gpu else cpu)
            if self.calls == 1 and case == (
                "sync_early_corruption" if self.is_gpu else "cpu_early_corruption"
            ):
                item.displacements[0, 0, 0] += 1.0
            return item

        def close(self):
            self.closed = True

    engines = []

    def engine_factory(is_gpu):
        engine = Engine(is_gpu)
        engines.append(engine)
        return engine

    def pipeline(engine, frames):
        clock[0] += 0.75 if case == "speed_at_limit" else (
            0.751 if case == "speed_below_limit" else 0.375
        )
        items = [deepcopy(gpu) for _ in frames]
        if case == "pipeline_early_corruption":
            items[0].exx[0, 0] = 1.0
        if case == "pipeline_missing_frame":
            items.pop(0)
        return items

    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark, "DICEngine", lambda *a: engine_factory(False))
    monkeypatch.setattr(benchmark, "create_accelerated_engine", lambda *a, **k: engine_factory(True))
    monkeypatch.setattr(benchmark, "provider_for_engine", lambda engine: engine.provider)
    monkeypatch.setattr(benchmark, "process_frames_pipelined", pipeline)
    monkeypatch.setattr(benchmark, "execution_record", lambda engine: {
        "last_actual_device": "cuda:0", "last_cpu_verified_subsets": 0,
        "last_algorithm": "cupy-fused-shared",
    })
    # Use a positive match duration to make the overlap estimate well-defined.
    def timed_clock():
        value = clock[0]
        clock[0] += 1.0e-9
        return value
    if case not in ("speed_at_limit", "speed_below_limit"):
        monkeypatch.setattr(benchmark.time, "perf_counter", timed_clock)
    audit = tmp_path / "math.json"
    audit.write_text(json.dumps({
        "schema_version": 1, "image_size": [256, 256], "points": 10_000,
        "subset_size": 17, "step_size": 7 if case == "math_wrong_step" else 5,
        "search_range": 50, "integer_peak_mismatches": 0,
        "float64_gpu_matches": 0, "float64_cpu_matches": 0,
        "float64_neither_matches": 0,
        "passed": "false" if case == "math_string_pass" else True,
    }), encoding="utf-8")
    output = tmp_path / "product.json"
    monkeypatch.setattr(sys, "argv", [str(benchmark.__file__), "--size", "256",
        "--cpu-workers", "1", "--math-audit", str(audit), "--output", str(output)])
    if case == "math_wrong_step":
        with pytest.raises((ValueError, RuntimeError), match="geometry"):
            benchmark.main()
    else:
        exit_code = benchmark.main()
        payload = json.loads(output.read_text(encoding="utf-8"), parse_constant=(
            lambda value: pytest.fail(f"non-standard JSON number: {value}")
        ))
        assert payload["passed"] is expected
        assert exit_code == (0 if expected else 1)
        assert "pipeline_speedup" not in payload["qualification_checks"]
        assert payload["speed"]["pipeline_speedup_vs_best_cpu"] == payload["pipeline_speedup_vs_best_cpu"]
        if case in ("both_nan", "both_inf", "all_nan", "missing_correlation"):
            assert payload["unusable_points"] > 0
        if case == "all_nan":
            assert payload["max_displacement_abs_diff_px"] is None
            assert payload["max_diff_grid_index"] is None
        if case in ("all_strain_nan", "all_jacobian_missing"):
            assert any(payload["derived_field_unusable_points"]["gpu"].values())
        if case == "derived_shape_mismatch":
            assert payload["derived_field_unusable_points"]["cpu"]["exx"] == 10_000
            assert payload["derived_field_unusable_points"]["gpu"]["eyy"] == 10_000
    assert all(engine.closed for engine in engines)
    capsys.readouterr()


@pytest.fixture
def core_integration(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location(
        "gpu_core_integration_test", GPU_QUALIFICATION_DIR / "qualify_shinari_2d.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


def _integration_result():
    x, y = np.meshgrid(np.arange(4, dtype=float), np.arange(3, dtype=float))
    return SimpleNamespace(
        displacements=np.zeros((3, 4, 2)), correlation=np.zeros((3, 4)),
        exx=np.zeros((3, 4)), eyy=np.zeros((3, 4)), exy=np.zeros((3, 4)),
        grid_x=x.copy(), grid_y=y.copy(), ref_x=x.copy(), ref_y=y.copy(),
        inplane_jacobian=np.ones((3, 4)), backend="OpenCV/TplMatch",
    )


@pytest.mark.parametrize("field", [
    "displacements", "correlation", "exx", "eyy", "exy",
    "grid_x", "grid_y", "inplane_jacobian",
])
@pytest.mark.parametrize("bad_value", ["nan", "inf", "empty", "short"])
def test_core_integration_rejects_unusable_fields(core_integration, field, bad_value):
    left, right = _integration_result(), _integration_result()
    for result in (left, right):
        array = getattr(result, field)
        if bad_value in ("nan", "inf"):
            array[0, 0] = float(bad_value)
        else:
            setattr(result, field, array[:0 if bad_value == "empty" else 1])
    comparison = core_integration.compare_results(left, right)
    assert comparison["all_points_usable"] is False
    assert comparison["unusable_points"] > 0 or comparison["points"] == 0
    json.dumps(comparison, allow_nan=False)


@pytest.mark.parametrize("case, expected", [
    ("perfect", True), ("all_nan", False), ("missing_jacobian", False),
    ("displacement_at_limit", True), ("displacement_above_limit", False),
    ("correlation_at_limit", True), ("correlation_above_limit", False),
    ("strain_at_limit", True), ("strain_above_limit", False),
    ("early_corruption", False), ("early_cpu_fallback", False),
    ("early_cpu_verification", False), ("wrong_frame_count", False),
    ("wrong_mode", False), ("wrong_backend", False),
    ("wrong_reference_grid", False), ("reference_grid_roundoff", True),
    ("overflow_difference", False),
])
def test_core_integration_scenario_boundaries(
    core_integration, monkeypatch: pytest.MonkeyPatch, case, expected,
):
    from copy import deepcopy

    module = core_integration
    cpu, gpu = _integration_result(), _integration_result()
    if case == "all_nan":
        cpu.displacements[:] = gpu.displacements[:] = np.nan
    if case == "missing_jacobian":
        cpu.inplane_jacobian = gpu.inplane_jacobian = None
    if case == "overflow_difference":
        cpu.displacements[:] = np.finfo(float).max
        gpu.displacements[:] = -np.finfo(float).max
    for metric, field, limit in (("displacement", "displacements", 5e-3),
                                 ("correlation", "correlation", 2e-3),
                                 ("strain", "exx", 5e-3)):
        if case.startswith(metric + "_"):
            getattr(gpu, field)[:] = (limit if case.endswith("at_limit")
                                     else np.nextafter(limit, np.inf))
    if case == "wrong_backend":
        gpu.backend = "other"
    if case in ("wrong_reference_grid", "reference_grid_roundoff"):
        gpu.ref_x += 1.0 if case == "wrong_reference_grid" else np.spacing(np.float32(96))
    engines = []

    class Engine:
        def __init__(self, is_gpu):
            self.is_gpu, self.calls, self.closed = is_gpu, 0, False
            engines.append(self)

        def set_reference_image(self, *args):
            pass

        def process_frame(self, *args):
            self.calls += 1
            result = deepcopy(gpu if self.is_gpu else cpu)
            if self.is_gpu and self.calls == 1 and case == "early_corruption":
                result.displacements[0, 0] = 1.0
            return result

        def close(self):
            self.closed = True

    def record(engine):
        return {
            "last_actual_device": "cpu" if case == "early_cpu_fallback" and engine.calls == 1 else "cuda:0",
            "numerical_mode": "other" if case == "wrong_mode" else "fast",
            "last_cpu_verified_subsets": int(case == "early_cpu_verification" and engine.calls == 1),
            "processed_frames": 0 if case == "wrong_frame_count" else engine.calls,
        }

    monkeypatch.setattr(module, "DICEngine", lambda *a: Engine(False))
    monkeypatch.setattr(module, "create_accelerated_engine", lambda *a, **k: Engine(True))
    monkeypatch.setattr(module, "requires_sequential_product_loop", lambda engine: True)
    monkeypatch.setattr(module, "execution_record", record)
    reference = np.zeros((96, 96), dtype=np.uint8)
    report, results = module._run_scenario(
        reference, [reference] * 3, subpixel_method="parabola", preprocess=False,
    )
    assert report["passed"] is expected
    assert len(results) == len(report["frame_comparisons"]) == 3
    assert report["point_frames"] == 36
    if case in ("all_nan", "overflow_difference"):
        assert report["max_displacement_abs_diff_px"] is None
    assert all(engine.closed for engine in engines)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("failure", ["gpu_create", "cpu_reference", "gpu_reference", "cpu_frame", "gpu_frame", "gpu_close"])
def test_core_integration_closes_engines(core_integration, monkeypatch, failure):
    module = core_integration
    engines = []

    class Engine:
        def __init__(self, name):
            self.name, self.closed = name, False
            engines.append(self)

        def set_reference_image(self, *args):
            if failure == self.name + "_reference":
                raise RuntimeError(failure)

        def process_frame(self, *args):
            if failure == self.name + "_frame":
                raise RuntimeError(failure)
            return _integration_result()

        def close(self):
            self.closed = True
            if failure == self.name + "_close":
                raise RuntimeError(failure)

    def gpu_create(*args, **kwargs):
        if failure == "gpu_create":
            raise RuntimeError(failure)
        return Engine("gpu")

    monkeypatch.setattr(module, "DICEngine", lambda *a: Engine("cpu"))
    monkeypatch.setattr(module, "create_accelerated_engine", gpu_create)
    monkeypatch.setattr(module, "requires_sequential_product_loop", lambda engine: True)
    monkeypatch.setattr(module, "execution_record", lambda engine: {})
    frame = np.zeros((96, 96), dtype=np.uint8)
    with pytest.raises(RuntimeError, match=failure):
        module._run_scenario(frame, [frame], subpixel_method="parabola", preprocess=False)
    assert all(engine.closed for engine in engines)


@pytest.mark.parametrize("case", ["perfect", "early_corruption", "missing_frame", "shared_nan", "cpu_fallback", "cpu_verification", "wrong_mode"])
def test_core_integration_pipeline_boundaries(core_integration, monkeypatch, case):
    from copy import deepcopy

    module = core_integration
    expected = [_integration_result() for _ in range(3)]
    if case == "shared_nan":
        expected[0].exx[0, 0] = np.nan
    actual = deepcopy(expected)
    if case == "early_corruption":
        actual[0].exx[0, 0] = 1.0
    if case == "missing_frame":
        actual.pop(0)
    closed = []
    engine = SimpleNamespace(set_reference_image=lambda *a: None,
                             close=lambda: closed.append(True))
    monkeypatch.setattr(module, "create_accelerated_engine", lambda *a, **k: engine)
    monkeypatch.setattr(module, "process_frames_pipelined", lambda *a: actual)
    monkeypatch.setattr(module, "execution_record", lambda engine: {
        "last_actual_device": "cuda:0+opencv-cpu" if case == "cpu_fallback" else "cuda:0",
        "processed_frames": 3,
        "last_cpu_verified_subsets": int(case == "cpu_verification"),
        "numerical_mode": "other" if case == "wrong_mode" else "fast",
    })
    frame = np.zeros((96, 96), dtype=np.uint8)
    report = module._pipeline_qualification(frame, [frame] * 3, expected)
    assert report["passed"] is (case == "perfect")
    assert closed == [True]


@pytest.mark.parametrize("case", ["pass", "fail", "nonfinite"])
def test_core_integration_main_report(core_integration, monkeypatch, tmp_path, capsys, case):
    module = core_integration
    output = tmp_path / "core.json"
    output.write_text("old report", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(module.__file__), "--size", "96", "--frames", "1", "--output", str(output)])
    monkeypatch.setattr(module, "_run_scenario", lambda *a, **k: ({
        "passed": case != "fail", "worker_execution_record": {},
        "diagnostic": float("nan") if case == "nonfinite" else 0.0,
    }, [_integration_result()]))
    monkeypatch.setattr(module, "_project_roundtrip", lambda *a: {
        "saved": True, "arrays_equal": True,
        "restored_backend_matches_product_schema": True, "execution_meta_equal": True,
    })
    monkeypatch.setattr(module, "_fault_injection", lambda *a: {"passed": True})
    monkeypatch.setattr(module, "_pipeline_qualification", lambda *a: {"passed": True})
    if case == "nonfinite":
        with pytest.raises(ValueError, match="JSON"):
            module.main()
        assert output.read_text(encoding="utf-8") == "old report"
    else:
        assert module.main() == (0 if case == "pass" else 1)
        payload = json.loads(output.read_text(encoding="utf-8"), parse_constant=(
            lambda value: pytest.fail(f"non-standard JSON number: {value}")
        ))
        assert payload["passed"] is (case == "pass")
    capsys.readouterr()


@pytest.mark.parametrize("case", ["both_rejected", "first_accepted", "second_accepted", "unregistered", "caller_changed", "terminate_failure"])
def test_core_integration_fault_injection(core_integration, monkeypatch, case):
    module = core_integration
    events = []

    class Engine:
        calls = 0

        def set_reference_image(self, *args):
            events.append("reference")

        def process_frame(self, *args):
            self.calls += 1
            events.append(f"frame{self.calls}")
            if (case, self.calls) not in (("first_accepted", 1), ("second_accepted", 2)):
                raise module.GPUWorkerProtocolError("worker terminated")
            return _integration_result()

        def close(self):
            events.append("close")

    def terminate():
        events.append("terminate")
        if case == "terminate_failure":
            raise RuntimeError("injected terminate failure")

    def create(params, **kwargs):
        if case == "caller_changed":
            params.n_workers = 1
        return Engine()

    monkeypatch.setattr(module, "create_accelerated_engine", create)
    monkeypatch.setattr(module, "requires_sequential_product_loop", lambda *a: case != "unregistered")
    monkeypatch.setattr(module, "provider_for_engine", lambda *a: SimpleNamespace(
        worker_client=SimpleNamespace(_process=SimpleNamespace(
            terminate=terminate, wait=lambda **k: events.append("wait"),
        )),
    ))
    frame = np.zeros((96, 96), dtype=np.uint8)
    if case == "terminate_failure":
        with pytest.raises(RuntimeError, match="terminate failure"):
            module._fault_injection(frame, frame)
        assert events == ["reference", "terminate", "close"]
    else:
        report = module._fault_injection(frame, frame)
        assert report["passed"] is (case == "both_rejected")
        assert events == ["reference", "terminate", "wait", "frame1", "frame2", "close"]


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_product_benchmark_closes_on_reference_failure(
    product_benchmark, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    failure_index: int,
) -> None:
    benchmark = product_benchmark
    engines = []
    clock = [0.0]

    class Engine:
        def __init__(self):
            self.index = len(engines)
            self.closed = False
            engines.append(self)
            self.provider = SimpleNamespace()
            self.provider.worker_client = SimpleNamespace(match=lambda: None)
            self.provider.match = lambda: self.provider.worker_client.match()

        def set_reference_image(self, *args):
            if self.index == failure_index:
                raise RuntimeError("injected reference failure")

        def process_frame(self, *args):
            self.provider.match()
            clock[0] += 1.0
            return SimpleNamespace(**{
                name: np.zeros((2, 2, 2) if name == "displacements" else (2, 2))
                for name in ("displacements", "correlation", "exx", "eyy", "exy",
                    "grid_x", "grid_y", "ref_x", "ref_y", "inplane_jacobian")
            })

        def close(self):
            self.closed = True

    monkeypatch.setattr(benchmark, "DICEngine", lambda *a: Engine())
    monkeypatch.setattr(benchmark, "create_accelerated_engine", lambda *a, **k: Engine())
    monkeypatch.setattr(benchmark, "provider_for_engine", lambda engine: engine.provider)
    monkeypatch.setattr(benchmark, "execution_record", lambda engine: {})
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    audit = tmp_path / "math.json"
    audit.write_text(json.dumps({"schema_version": 1, "image_size": [256, 256],
        "subset_size": 17, "step_size": 5, "search_range": 50}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(benchmark.__file__), "--size", "256",
        "--cpu-workers", "1", "--math-audit", str(audit)])
    with pytest.raises(RuntimeError, match="injected reference failure"):
        benchmark.main()
    assert len(engines) == failure_index + 1
    assert all(engine.closed for engine in engines)
