"""Qualification matrix contracts; GPU paths use explicit CPU-only stubs here."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import gpu_execution
from src.core.dic_engine import DICResult
from tests.icgn_truth_support import TruthCase
from tests.test_gpu_qualification_record import (
    _load_selfcheck, _prepare_recorder, _write_selfchecks,
)


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "0123456789abcdef0123456789abcdef"
EXPECTED_CASES = (
    ("C01", "parabola", "A", "uint8", 21, 30, 10),
    ("C02", "parabola", "B", "uint8", 9, 45, 5),
    ("C03", "parabola", "A", "uint8", 41, 20, 10),
    ("C04", "gaussian", "A", "uint8", 21, 12, 10),
    ("C05", "gaussian", "A", "uint8", 17, 50, 5),
    ("C06", "icgn:bspline3", "A", "uint8", 21, 30, 10),
    ("C07", "icgn:bspline3", "A", "uint8", 17, 50, 5),
    ("C08", "icgn:bspline5", "A", "uint8", 21, 30, 10),
    ("C09", "icgn:bspline5", "B", "uint8", 9, 45, 5),
    ("C10", "parabola", "A", "float32", 21, 30, 10),
    ("C11", "parabola", "A", "uint16", 17, 50, 5),
    ("C12", "gaussian", "A", "uint16", 21, 12, 10),
    ("C13", "gaussian", "B", "float32", 9, 45, 5),
    ("C14", "icgn:bspline3", "A", "uint16", 21, 30, 10),
    ("C15", "icgn:bspline3", "A", "float32", 17, 50, 5),
    ("C16", "icgn:bspline5", "A", "float32", 21, 30, 10),
    ("C17", "icgn:bspline5", "B", "float32", 9, 45, 5),
    ("C18", "icgn:bspline5", "A", "float32", 41, 20, 10),
    ("C19", "icgn:bspline5", "Q", "float32", 9, 45, 5),
)


@pytest.fixture(scope="module")
def matrix():
    module = _load_selfcheck()
    return module, module._matrix_cases(module._matrix_images())


def test_matrix_cases_match_the_plan(matrix):
    module, cases = matrix
    assert module.MATRIX_CASES == EXPECTED_CASES
    assert {row[0]: row[1] for row in EXPECTED_CASES} == {
        key: value for key, value in gpu_execution._QUALIFICATION_CASE_CAPABILITY.items()
        if key.startswith("C")}
    for case, row in zip(cases, EXPECTED_CASES):
        assert tuple(case[key] for key in ("case_id", "capability", "image", "dtype", "subset", "search", "step")) == row
        params = module._matrix_parameters(case, "required")
        assert params.subpixel_method == row[1].split(":")[0]
        assert params.icgn_interp == (row[1].split(":")[1] if ":" in row[1] else "bspline5")
        assert params.n_workers == 1
        assert gpu_execution._unsupported_setting_reasons(params, case["reference"], 4) == []


def test_matrix_images_and_types(matrix):
    module, cases = matrix
    for case in cases:
        reference = case["reference"]
        assert reference.shape == ((512, 512) if case["image"] == "A" else (384, 384))
        assert str(reference.dtype) == case["dtype"]
        assert len(case["frames"]) == (2 if case["case_id"] == "C19" else 4)
        assert all(value.dtype == reference.dtype for value in case["frames"])
        params = module._matrix_parameters(case, "cpu")
        if case["dtype"] == "uint8":
            assert 20 <= reference.min() <= reference.max() <= 235
            assert "intensity_mode" not in params.extra
        elif case["dtype"] == "uint16":
            assert reference.min() >= 320 and reference.max() == 3760
            assert params.extra["intensity_mode"] == "native"
        else:
            assert reference.max() == np.float32(3.0)
            assert params.extra["intensity_mode"] == "native"


@pytest.mark.parametrize("case_id", ["C01", "C06", "C08", "C09", "C10", "C16", "C17"])
def test_matrix_cpu_truth_error(matrix, case_id):
    module, cases = matrix
    case = next(value for value in cases if value["case_id"] == case_id)
    outcome, seconds = module._matrix_cpu_result(case)
    cpu, gpu, points = module._matrix_truth_rmse(case, outcome.results, outcome.results)
    assert points > 0 and seconds >= 0.0
    assert cpu == gpu
    assert cpu <= (0.10 if case_id in ("C01", "C10") else 0.02)


def _small_images():
    reference = np.arange(1, 4097, dtype=np.float64).reshape(64, 64)
    translation = TruthCase.make_translation(0.25, 0.25)
    affine = TruthCase("affine", "affine", (0.25, 0.5), ((0.125, 0.0625), (0.0, -0.125)), (32.0, 32.0))
    images = {name: {"reference": reference, "frames": [reference] * 4,
                    "truth": [translation, affine, translation, affine]} for name in ("A", "B")}
    images["Q"] = {"reference": reference, "frames": [reference] * 2,
                   "truth": [translation] * 2, "wrong_peak_centers": []}
    return images


def _perfect_outcome(case):
    values = np.array([24.0, 28.0, 32.0]) if case["case_id"] == "C19" else np.array([24.0, 32.0])
    x, y = np.meshgrid(values, values)
    results = []
    for truth in case["truth"]:
        u, v = truth.displacement(x, y)
        result = DICResult(
            displacements=np.stack((u, v), axis=-1), correlation=np.ones_like(x),
            exx=np.zeros_like(x), eyy=np.zeros_like(x), exy=np.zeros_like(x),
            grid_x=x + u, grid_y=y + v, inplane_jacobian=np.ones_like(x),
        )
        for field in ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
            setattr(result, field, np.zeros_like(x))
        results.append(result)
    metadata = {
        "planned_backend": "gpu", "actual_backend": "gpu", "gpu_attempted": True,
        "cpu_fallback": False, "completed": True,
        "provider_record": {
            "selected_backend": "cuda-fused", "fused_qualified": True,
            "image_edge_policy": "one_sided",
            "last_actual_device": "cuda:0", "last_algorithm": "cupy-fused-shared",
            "last_cpu_verified_subsets": 0, "last_subpixel_method": case["subpixel"],
            "icgn": {"interpolation": case["icgn_interp"], "actual_device": "cuda:0"},
        },
    }
    if case["case_id"] == "C19":
        metadata["candidate_switch_frames"] = [{"point_count": 9, "count": 6, "sha256": "c" * 64}] * 2
    return SimpleNamespace(results=results, execution_meta=metadata)


@pytest.mark.parametrize("failure_kind", ["exception", "invalid_metadata"])
def test_matrix_continues_after_a_failure(monkeypatch, tmp_path, failure_kind):
    module = _load_selfcheck()
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_REPORTS", str(tmp_path))
    monkeypatch.setattr(module, "_matrix_images", _small_images)
    monkeypatch.setattr(module, "_matrix_cpu_result", lambda case: (_perfect_outcome(case), 2.0))
    calls = []

    def gpu(case, plan):
        calls.append(case["case_id"])
        outcome = deepcopy(_perfect_outcome(case))
        if case["case_id"] == "C03":
            if failure_kind == "exception":
                raise RuntimeError("injected failure")
            outcome.execution_meta = None
        return outcome, 1.0

    monkeypatch.setattr(module, "_matrix_gpu_result", gpu)
    monkeypatch.setattr(module, "_matrix_identity", lambda token: {
        "qualification_session": token, "product_integration_hash": "a" * 64,
        "worker_identity": {"source_hash": "b" * 64},
        "product_environment": {"python": "stub"},
        "runtime_fingerprint": {"device_name": "stub; GPU was not queried"},
    })
    output = tmp_path / "reports"
    assert module.main(["--matrix", "--output-dir", str(output), "--qualification-session", TOKEN]) == 0
    assert calls == [row[0] for row in EXPECTED_CASES]
    paths = sorted(output.glob("case_*.json"))
    assert len(paths) == 19
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert {"qualification_session", "product_integration_hash", "worker_identity", "product_environment", "runtime_fingerprint"} <= report.keys()
        assert report["passed"] is (path.stem != "case_C03")
        if path.stem == "case_C03":
            assert report["failures"] == (["RuntimeError"] if failure_kind == "exception" else ["AttributeError"])
            assert report["metrics"]["cpu_seconds"] == 2.0
            assert report["metrics"]["gpu_seconds"] == (0.0 if failure_kind == "exception" else 1.0)
            assert {"cpu_seconds", "gpu_seconds", "speedup", "truth_rmse_cpu_px", "truth_rmse_gpu_px"} <= report["metrics"].keys()


@pytest.mark.parametrize("option", [
    "--p99-atol", "--max-atol", "--outlier-fraction-atol",
    "--correlation-p99-atol", "--correlation-max-atol",
    "--strain-max-atol", "--jacobian-max-atol", "--affine-max-atol",
])
def test_matrix_rejects_tolerance_arguments(option):
    module = _load_selfcheck()
    with pytest.raises(SystemExit) as error:
        module.main(["--matrix", option, "1"])
    assert error.value.code == 2


def _record_run(monkeypatch, tmp_path, *, age=1):
    recorder, destination, source, runtime, reports = _prepare_recorder(monkeypatch, tmp_path)
    # Bind reports to this checkout/product environment. Runtime identity is an
    # explicit CPU-only stub because this test never probes a GPU device.
    source.update({
        "product_integration_hash": gpu_execution._product_integration_hash(ROOT),
        "worker_identity": gpu_execution._expected_runtime_identity(ROOT),
        "product_environment": gpu_execution._current_product_environment(),
    })
    assert recorder._create_candidate(SimpleNamespace(
        candidate_token=TOKEN, started_at_ns=time.time_ns() - int(age * 1e9),
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"], report=[],
    )) == 0
    checks = _write_selfchecks(recorder, source=source, runtime=runtime, token=TOKEN)
    return recorder, destination, {path.stem.removeprefix("case_"): path for path in [*reports, *checks]}


def _fail_report(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["passed"] = False
    if "metrics" in payload:
        payload["metrics"]["truth_rmse_gpu_px"] = 1.0
        payload["failures"] = ["GPU truth RMSE exceeds the limit"]
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("failed", [(), ("C17",), ("K",), ("all",)])
def test_capabilities_from_reports(monkeypatch, tmp_path, failed):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    previous = destination.read_bytes()
    for case_id in (paths if failed == ("all",) else failed):
        _fail_report(paths[case_id])
    code = recorder.main(["--finalize-token", TOKEN])
    if failed in (("K",), ("all",)):
        assert code == 1
        assert destination.read_bytes() == previous
    else:
        assert code == 0
        record = json.loads(destination.read_text(encoding="utf-8"))
        assert record["capabilities"] == {key: not (key.endswith("icgn:bspline5") and failed) for key in gpu_execution.GPU_CAPABILITY_KEYS}
        assert len(record["cases"]) == 90


def test_soak_report_gates_only_its_methods(monkeypatch, tmp_path):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    _fail_report(paths["L-icgn"])
    assert recorder.main(["--finalize-token", TOKEN]) == 0
    assert json.loads(destination.read_text(encoding="utf-8"))["capabilities"] == {
        "parabola": True, "gaussian": True, "icgn:bspline3": False, "icgn:bspline5": False,
        "progressive:parabola": True, "progressive:gaussian": True,
        "progressive:icgn:bspline3": False, "progressive:icgn:bspline5": False,
        **{key: "icgn:" not in key for key in gpu_execution._GPU_STATEFUL_KEYS},
        **{key: "icgn:" not in key for key in gpu_execution._GPU_PROGRESSIVE_CARRYOVER_KEYS},
        # A quadratic key also needs its affine key.
        **dict.fromkeys(gpu_execution._GPU_QUADRATIC_KEYS, False),
    }


def test_missing_report_counts_as_failed(monkeypatch, tmp_path):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    paths["C05"].unlink()
    assert recorder.main(["--finalize-token", TOKEN]) == 0
    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["capabilities"]["gaussian"] is False
    assert record["cases"]["C05"] == {
        "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "passed": False,
    }


def test_invalid_report_aborts_the_record(monkeypatch, tmp_path):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    previous = destination.read_bytes()
    payload = json.loads(paths["C05"].read_text(encoding="utf-8"))
    payload["qualification_session"] = "0" * 32
    paths["C05"].write_text(json.dumps(payload), encoding="utf-8")
    assert recorder.main(["--finalize-token", TOKEN]) == 1
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("damage", ["missing", "boolean"])
def test_matrix_rejects_malformed_failed_metrics(monkeypatch, tmp_path, damage):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    previous = destination.read_bytes()
    payload = json.loads(paths["C05"].read_text(encoding="utf-8"))
    payload["passed"] = False
    payload["failures"] = ["GPU truth RMSE exceeds the limit"]
    if damage == "missing":
        payload["metrics"] = {}
    else:
        payload["metrics"]["truth_rmse_gpu_px"] = True
    paths["C05"].write_text(json.dumps(payload), encoding="utf-8")
    assert recorder.main(["--finalize-token", TOKEN]) == 1
    assert destination.read_bytes() == previous


@pytest.mark.parametrize("exception_report", [False, True])
def test_matrix_preserves_exception_reports_and_missing_speed(monkeypatch, tmp_path, exception_report):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    payload = json.loads(paths["C05"].read_text(encoding="utf-8"))
    if exception_report:
        payload["passed"] = False
        payload["failures"] = ["RuntimeError"]
        payload["metrics"] = {"truth_rmse_cpu_px": 0.0, "truth_rmse_gpu_px": 0.0}
    else:
        for key in ("cpu_seconds", "gpu_seconds", "speedup"):
            payload["metrics"].pop(key)
    paths["C05"].write_text(json.dumps(payload), encoding="utf-8")
    assert recorder.main(["--finalize-token", TOKEN]) == 0
    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["cases"]["C05"]["passed"] is (not exception_report)
    assert record["capabilities"]["gaussian"] is (not exception_report)
    assert record["speed"]["C05"] == {"cpu_s": 0.0, "gpu_s": 0.0, "ratio": 0.0}


def test_speed_is_not_a_pass_condition(monkeypatch, tmp_path):
    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    payload = json.loads(paths["C01"].read_text(encoding="utf-8"))
    payload["metrics"]["speedup"] = 0.1
    paths["C01"].write_text(json.dumps(payload), encoding="utf-8")
    assert recorder.main(["--finalize-token", TOKEN]) == 0
    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["capabilities"]["parabola"] is True
    assert record["speed"]["C01"]["ratio"] == 0.1


def test_duration_is_recorded(monkeypatch, tmp_path):
    # The record holds the time since the candidate's start (dated 300 s back).
    # Bound the excess by this test's own run time, not a fixed 2 s: writing and
    # checking the 90 reports can use most of 2 s while other test files run.
    before = time.time_ns()
    recorder, destination, _ = _record_run(monkeypatch, tmp_path, age=300)
    assert recorder.main(["--finalize-token", TOKEN]) == 0
    elapsed = (time.time_ns() - before) / 1e9
    duration = json.loads(destination.read_text(encoding="utf-8"))["duration_s"]
    assert 300 <= duration <= 300 + elapsed + 1e-6


def _load_tool(filename):
    spec = importlib.util.spec_from_file_location("matrix_" + Path(filename).stem, ROOT / "scripts/gpu_qualification" / filename)
    module = importlib.util.module_from_spec(spec)
    original_path, original_values = sys.path, list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_values
    return module


def test_worker_float32_conversion():
    image = np.clip(np.rint(np.random.default_rng(20261009).normal(115, 30, (256, 256))), 0, 255).astype(np.uint8)
    modules = [_load_tool(name) for name in ("audit_wide_fast_math.py", "soak_cuda.py")]
    actual = []
    for module in modules:
        converted = module.to_worker_float32(image)
        constants = module.worker_float32_constants(image)
        np.testing.assert_array_equal(converted, module.to_worker_float32(image, constants))
        assert converted.dtype == np.float32 and abs(converted.mean()) < 1
        assert 32 < converted.std() <= 64
        other = np.clip(image.astype(np.int16) + 10, 0, 255).astype(np.uint8)
        mean = module.to_worker_float32(other, constants).mean()
        assert 9 * (2.0 ** constants[1]) < mean < 11 * (2.0 ** constants[1])
        assert np.isfinite(module.to_worker_float32(np.full((2, 2), 115, dtype=np.uint8))).all()
        actual.append(converted)
    np.testing.assert_array_equal(*actual)


def test_launcher_stage_order():
    text = (ROOT / "scripts/gpu_qualification/qualify_product.ps1").read_text(encoding="utf-8-sig")
    stages = ["Source fingerprints", "Candidate qualification record", "Integer-peak numerical audit",
              "Nineteen truth-image comparisons", "Repeated GPU calculations (parabola, 100 frames)",
              "Repeated GPU calculations (IC-GN, 100 frames)", "Finalize qualification record"]
    assert [text.index(value) for value in stages] == sorted(text.index(value) for value in stages)
    assert "benchmark_shinari_2d_product.py" not in text and "qualify_shinari_2d.py" not in text
    assert "'--frames', '500'" not in text


def test_setup_announces_the_short_product_gpu_check():
    text = (ROOT / "setup.ps1").read_text(encoding="utf-8-sig")
    assert "GPUで、画素の端数を含む既知の移動を与えた画像3枚（基準と2枚）を［逐次初期値更新］とIC-GNで解析し、移動を正しく測定できるか確認します。" in text
    assert "Setup checks that the GPU measures known displacements, including fractions of a pixel, in three images (a reference and two shifted images) analyzed with “Incremental initial guess” and IC-GN." in text


def test_truth_rmse_uses_shared_reference_coordinates_and_displacement_mask():
    module = _load_selfcheck()
    case = module._matrix_cases(_small_images())[0]
    case["truth"] = [_small_images()["A"]["truth"][1]] * 4
    outcome = _perfect_outcome(case)
    for result in outcome.results:
        result.correlation[:] = np.nan  # Correlation does not shrink the truth denominator.
    cpu, gpu, points = module._matrix_truth_rmse(case, outcome.results, deepcopy(outcome.results))
    assert cpu == gpu == 0.0
    assert points == 16
    shifted_truth = case["truth"][0].displacement(outcome.results[0].grid_x, outcome.results[0].grid_y)
    assert np.any(np.stack(shifted_truth, axis=-1) != outcome.results[0].displacements)


@pytest.mark.parametrize("case_id", ["C01", "C04", "C06"])
@pytest.mark.parametrize("condition,message", [
    ("ratio", "GPU truth RMSE exceeds 1.02 times the CPU truth RMSE"),
    ("limit", "GPU truth RMSE exceeds the limit"),
    ("repeat", "repeated frames differ between the first and the second pass"),
])
def test_matrix_rejects_each_independent_truth_condition(
    monkeypatch, tmp_path, case_id, condition, message,
):
    module = _load_selfcheck()
    case = next(item for item in module._matrix_cases(_small_images())
                if item["case_id"] == case_id)
    limit = 0.02 if case["subpixel"] == "icgn" else 0.10

    def outcome(bias):
        result = _perfect_outcome(case)
        for frame in result.results:
            # Move tracked coordinates too, keeping the reference grid fixed.
            frame.displacements += bias
            frame.grid_x += bias
            frame.grid_y += bias
        return result

    cpu_bias = 0.001 if condition == "ratio" else limit * 1.1 if condition == "limit" else 0.0
    gpu_bias = cpu_bias * 1.03 if condition == "ratio" else cpu_bias
    cpu = outcome(cpu_bias)
    gpu = outcome(gpu_bias)
    if condition == "repeat":
        for frame in gpu.results[2:]:
            # One bit in each of frames 3 and 4; all numeric limits still pass.
            frame.exx.view(np.uint64)[0, 0] ^= np.uint64(1)
    calls = []

    def gpu_result(current_case, plan):
        calls.append(current_case["case_id"])
        return deepcopy(gpu), 1.0

    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_REPORTS", str(tmp_path))
    monkeypatch.setattr(module, "_matrix_images", _small_images)
    monkeypatch.setattr(module, "_matrix_cases", lambda images: [case])
    monkeypatch.setattr(module, "_matrix_cpu_result", lambda current_case: (deepcopy(cpu), 2.0))
    monkeypatch.setattr(module, "_matrix_gpu_result", gpu_result)
    monkeypatch.setattr(module, "_matrix_identity", lambda token: {
        "qualification_session": token, "product_integration_hash": "a" * 64,
        "worker_identity": {"source_hash": "b" * 64},
        "product_environment": {"python": "stub"},
        "runtime_fingerprint": {"device_name": "stub; GPU was not queried"},
    })
    output = tmp_path / "reports"
    assert module.main(["--matrix", "--output-dir", str(output),
                        "--qualification-session", TOKEN]) == 0
    assert calls == [case_id]
    report = json.loads((output / f"case_{case_id}.json").read_text(encoding="utf8"))
    # An exact singleton proves no other failed condition masks this guard.
    assert report["failures"] == [message]
    assert report["passed"] is False
    metrics = report["metrics"]
    assert metrics["paired_valid_points"] > 0
    assert metrics["repeated_frames_equal"] is (condition != "repeat")
    if condition == "ratio":
        assert metrics["truth_rmse_gpu_px"] == pytest.approx(metrics["truth_rmse_cpu_px"] * 1.03)
        assert metrics["truth_rmse_gpu_px"] < limit
    elif condition == "limit":
        assert metrics["truth_rmse_gpu_px"] > limit
        assert metrics["truth_rmse_gpu_px"] <= metrics["truth_rmse_cpu_px"] * 1.02
    else:
        assert metrics["truth_rmse_gpu_px"] == metrics["truth_rmse_cpu_px"] == 0.0

def test_root_readme_describes_the_installed_gpu_check():
    text = (ROOT / "README.md").read_text(encoding="utf-8-sig")
    if "Setup checks that the GPU measures known displacements, including fractions of a pixel, in three images (a reference and two shifted images) analyzed with " in text:
        assert "Setup reuses a valid passing result for this PC." in text
    else:
        assert "GPUで、参照画像1枚と、画素の端数を含む既知の変位を与えた画像2枚を［逐次初期値更新］とIC-GNで解析し、変位を正しく測定できるか確認します。" in text
        assert "このPCで有効な合格記録があれば再試験を省きます。" in text
