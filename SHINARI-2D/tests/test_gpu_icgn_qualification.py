"""Test the IC-GN qualification gates, record field and product gating.

Benchmark, core-integration, self-check and soak scripts run with stub engines,
sessions and execution records; the recorder and the product validator use
synthetic reports. No CUDA, GPU worker or real qualification is involved.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import gpu_execution
from src.core.gpu_execution import (
    GPUPreflightStatus,
    GPURequiredUnavailableError,
    plan_gpu_execution,
)
from tests.test_gpu_execution import _qualification_payload, _qualified_params
from tests.test_gpu_qualification_record import (
    _load_recorder,
    _load_selfcheck,
    _prepare_recorder,
    _primary_payload,
    _write_selfchecks,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_QUALIFICATION_DIR = REPO_ROOT / "scripts" / "gpu_qualification"
INTERPOLATIONS = ("bspline3", "bspline5")
AFFINE_FIELDS = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")

def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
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


@pytest.fixture(autouse=True)
def _runtime_candidate_for_auto_tests(monkeypatch):
    monkeypatch.setattr(gpu_execution, "_runtime_candidates", lambda root: [Path(sys.executable)])


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return _load_script(
        GPU_QUALIFICATION_DIR / "benchmark_shinari_2d_product.py",
        "icgn_product_benchmark_test",
    )


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return _load_script(
        GPU_QUALIFICATION_DIR / "qualify_shinari_2d.py", "icgn_core_test"
    )


@pytest.fixture
def soak(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return _load_script(GPU_QUALIFICATION_DIR / "soak_cuda.py", "icgn_soak_test")


def _icgn_record(interpolation: str = "bspline5", **overrides) -> dict:
    record = {
        "image_edge_policy": "one_sided",
        "last_actual_device": "cuda:0",
        "last_cpu_verified_subsets": 0,
        "last_algorithm": "cupy-fused-shared",
        "last_kernel_ms": 10.0,
        "numerical_mode": "fast",
        "last_subpixel_method": "icgn",
        "icgn": {
            "interpolation": interpolation,
            "actual_device": "cuda:0",
            "kernel_ms": 4.5,
            "prefilter_ms": 1.25,
        },
    }
    record.update(overrides)
    return record


# --------------------------------------------------------------------------
# Product benchmark (--subpixel icgn)
# --------------------------------------------------------------------------

def _benchmark_result(shape=(100, 100)) -> SimpleNamespace:
    reference_x, reference_y = np.meshgrid(
        np.arange(shape[1], dtype=float), np.arange(shape[0], dtype=float)
    )
    zeros = np.zeros(shape)
    return SimpleNamespace(
        displacements=np.broadcast_to([0.61, 0.47], (*shape, 2)).copy(),
        correlation=np.ones(shape), ref_x=reference_x, ref_y=reference_y,
        grid_x=reference_x.copy(), grid_y=reference_y.copy(),
        exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        inplane_jacobian=np.ones(shape),
        **{name: zeros.copy() for name in AFFINE_FIELDS},
    )


def _run_icgn_benchmark(
    benchmark, monkeypatch, tmp_path, *, case: str = "perfect",
    interpolation: str = "bspline5", extra_argv=(), output: bool = True,
):
    from copy import deepcopy

    cpu, gpu = _benchmark_result(), _benchmark_result()
    limits = {
        "displacement": 3.0e-2, "p99": 1.5e-2, "affine": 4.0e-3,
        "correlation": 2.0e-3, "strain": 8.0e-3, "jacobian": 8.0e-3,
    }
    for metric, limit in limits.items():
        if not case.startswith(metric + "_"):
            continue
        value = limit if case.endswith("at_limit") else np.nextafter(limit, np.inf)
        # Exact zero CPU baselines avoid subtraction roundoff at the limit.
        if metric == "displacement":
            cpu.displacements[0, 0, 0] = 0.0
            gpu.displacements[0, 0, 0] = value
        elif metric == "p99":
            cpu.displacements[..., 0] = 0.0
            gpu.displacements[..., 0] = value
        elif metric == "affine":
            gpu.affine_dvdy[:] = value
        elif metric == "correlation":
            cpu.correlation[:] = 0.0
            gpu.correlation[:] = value
        elif metric == "strain":
            gpu.exy[:] = value
        else:
            cpu.inplane_jacobian[:] = 0.0
            gpu.inplane_jacobian[:] = value
    if case == "shared_rejection":
        for item in (cpu, gpu):
            item.displacements[0, 0] = np.nan
            item.correlation[0, 0] = 0.0
            for name in ("exx", "eyy", "exy", "inplane_jacobian", *AFFINE_FIELDS):
                getattr(item, name)[0, 0] = np.nan
    if case == "accept_mask_mismatch":
        gpu.displacements[5, 5] = np.nan
    if case == "affine_missing":
        gpu.affine_dudy = None
    clock = [0.0]
    engines = []
    captured = []

    class Engine:
        def __init__(self, params, is_gpu):
            self.params = params
            self.is_gpu = is_gpu
            self.calls = 0
            self.closed = False
            self.provider = SimpleNamespace()
            self.provider.worker_client = SimpleNamespace(match=lambda: None)

            def match_rows():
                self.provider.worker_client.match()
                clock[0] += 0.03125

            self.provider.match_rows = match_rows
            engines.append(self)

        def set_reference_image(self, *args):
            pass

        def process_frame(self, *args):
            self.calls += 1
            if self.is_gpu:
                self.provider.match_rows()
            clock[0] += 0.09375 if self.is_gpu else 1.25
            item = deepcopy(gpu if self.is_gpu else cpu)
            if not self.is_gpu and self.calls == 1 and case == "cpu_affine_nonrepeatable":
                item.affine_dudx[0, 0] = 1.0e-6
            return item

        def close(self):
            self.closed = True

    def gpu_engine(params, **kwargs):
        captured.append(("gpu", params, kwargs))
        return Engine(params, True)

    def cpu_engine(params):
        captured.append(("cpu", params, {}))
        return Engine(params, False)

    def pipeline(engine, frames):
        clock[0] += 0.75 if case == "speed_at_limit" else (
            0.751 if case == "speed_below_limit" else 0.375
        )
        items = [deepcopy(gpu) for _ in frames]
        if case == "pipeline_affine_corruption":
            items[0].affine_dudx[0, 0] = 1.0
        return items

    def record(engine):
        if case == "record_not_icgn":
            return _icgn_record(interpolation, last_subpixel_method="parabola")
        if case == "record_wrong_interpolation":
            return _icgn_record("bspline3" if interpolation != "bspline3" else "bspline5")
        return _icgn_record(interpolation)

    def timed_clock():
        value = clock[0]
        clock[0] += 1.0e-9
        return value

    monkeypatch.setattr(
        benchmark.time, "perf_counter",
        (lambda: clock[0]) if case.startswith("speed_") else timed_clock,
    )
    monkeypatch.setattr(benchmark, "DICEngine", cpu_engine)
    monkeypatch.setattr(benchmark, "create_accelerated_engine", gpu_engine)
    monkeypatch.setattr(benchmark, "provider_for_engine", lambda engine: engine.provider)
    monkeypatch.setattr(benchmark, "process_frames_pipelined", pipeline)
    monkeypatch.setattr(benchmark, "execution_record", record)
    audit = tmp_path / "math.json"
    audit.write_text(json.dumps({
        "schema_version": 1, "image_size": [256, 256], "points": 10_000,
        "subset_size": 17, "step_size": 5, "search_range": 50,
        "integer_peak_mismatches": 0, "float64_gpu_matches": 0,
        "float64_cpu_matches": 0, "float64_neither_matches": 0, "passed": True,
    }), encoding="utf-8")
    destination = tmp_path / "icgn-product.json"
    argv = [
        str(benchmark.__file__), "--size", "256", "--subpixel", "icgn",
        "--icgn-interp", interpolation, "--math-audit", str(audit),
        *extra_argv,
    ]
    if case == "partial_worker_list":
        argv += ["--cpu-workers", "1"]
    if output:
        argv += ["--output", str(destination)]
    monkeypatch.setattr(sys, "argv", argv)
    exit_code = benchmark.main()
    assert all(engine.closed for engine in engines)
    return exit_code, destination, captured


@pytest.mark.parametrize("case, expected", [
    ("perfect", True), ("shared_rejection", True),
    ("accept_mask_mismatch", False),
    ("displacement_at_limit", True), ("displacement_above_limit", False),
    ("p99_at_limit", True), ("p99_above_limit", False),
    ("affine_at_limit", True), ("affine_above_limit", False),
    ("affine_missing", False),
    ("correlation_at_limit", True), ("correlation_above_limit", False),
    ("strain_at_limit", True), ("strain_above_limit", False),
    ("jacobian_at_limit", True), ("jacobian_above_limit", False),
    ("speed_at_limit", True), ("speed_below_limit", True),
    ("partial_worker_list", False),
    ("record_not_icgn", False), ("record_wrong_interpolation", False),
    ("pipeline_affine_corruption", False), ("cpu_affine_nonrepeatable", False),
])
def test_icgn_benchmark_gate_boundaries(
    benchmark, monkeypatch, tmp_path, capsys, case, expected,
):
    exit_code, destination, _captured = _run_icgn_benchmark(
        benchmark, monkeypatch, tmp_path, case=case
    )
    payload = json.loads(destination.read_text(encoding="utf-8"), parse_constant=(
        lambda value: pytest.fail(f"non-standard JSON number: {value}")
    ))
    assert payload["passed"] is expected, payload["failed_checks"]
    assert exit_code == (0 if expected else 1)
    assert payload["subpixel_method"] == "icgn"
    assert payload["fast_numerical_gate_passed"] is (
        expected or case in {
            "speed_below_limit", "partial_worker_list", "record_not_icgn",
            "record_wrong_interpolation", "pipeline_affine_corruption",
        }
    )
    capsys.readouterr()


def test_icgn_benchmark_report_fields_parameters_and_recorder_acceptance(
    benchmark, monkeypatch, tmp_path, capsys,
):
    exit_code, destination, captured = _run_icgn_benchmark(
        benchmark, monkeypatch, tmp_path, interpolation="bspline3"
    )
    assert exit_code == 0
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["case"]["subpixel_method"] == "icgn"
    assert payload["case"]["icgn_interp"] == "bspline3"
    assert payload["case"]["strain_source"] == "icgn_affine"
    assert payload["icgn_interp"] == "bspline3"
    assert payload["affine_max_abs_diff"] == 0.0
    assert payload["strain_max_abs_diff"] == 0.0
    assert payload["jacobian_max_abs_diff"] == 0.0
    assert payload["gpu_icgn_kernel_ms"] == [4.5, 4.5, 4.5]
    assert payload["gpu_icgn_prefilter_ms"] == [1.25, 1.25, 1.25]
    assert len(payload["cpu_icgn_frame_ms"]) == 3
    assert payload["cpu_worker_counts"] == [1, 2, 4, 8, 16]
    assert payload["acceptance_policy"]["max_displacement_abs_diff_px"] == 0.03
    assert payload["acceptance_policy"]["max_p99_displacement_abs_diff_px"] == 0.015
    assert payload["acceptance_policy"]["max_affine_gradient_abs_diff"] == 0.004
    assert "min_measured_pipeline_speedup" not in payload["acceptance_policy"]
    assert "pipeline_speedup_vs_best_cpu" in payload["speed"]
    assert not any("speed" in key for key in payload["qualification_checks"])
    assert "opencv_max_displacement_compatibility_gate_passed" not in payload
    assert [kind for kind, _params, _kwargs in captured].count("cpu") == 5
    for kind, params, kwargs in captured:
        assert params.subpixel_method == "icgn"
        assert params.icgn_interp == "bspline3"
        assert params.icgn_fallback == "nan"
        assert params.icgn_seed_retry is True
        assert params.strain_source == "icgn_affine"
        assert (params.subset_size, params.step_size, params.search_range) == (17, 5, 50)
        if kind == "gpu":
            assert kwargs["fused_threads"] == 512
            assert kwargs["numerical_mode"] == "fast"
    recorder = _load_recorder()
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report("shinari_2d_product_wide_icgn_bspline3.json", payload)
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(
            "shinari_2d_product_wide_icgn_bspline5.json", payload
        )
    capsys.readouterr()


def test_icgn_benchmark_default_output_name(benchmark, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(benchmark, "SHINARI_ROOT", tmp_path)
    exit_code, _destination, _captured = _run_icgn_benchmark(
        benchmark, monkeypatch, tmp_path, interpolation="bspline5", output=False,
    )
    assert exit_code == 0
    written = tmp_path / "work" / "gpu_qualification" / "shinari_2d_product_wide_icgn_bspline5.json"
    assert json.loads(written.read_text(encoding="utf-8"))["icgn_interp"] == "bspline5"
    assert not (tmp_path / "work" / "gpu_qualification" / "shinari_2d_product_wide_fast.json").exists()
    capsys.readouterr()


# --------------------------------------------------------------------------
# Core integration (--icgn)
# --------------------------------------------------------------------------

def _core_result(rows: int = 3, columns: int = 4) -> SimpleNamespace:
    x, y = np.meshgrid(np.arange(columns, dtype=float), np.arange(rows, dtype=float))
    zeros = np.zeros((rows, columns))
    return SimpleNamespace(
        displacements=np.zeros((rows, columns, 2)), correlation=zeros.copy(),
        exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=x.copy(), grid_y=y.copy(), ref_x=x.copy(), ref_y=y.copy(),
        inplane_jacobian=np.ones((rows, columns)), backend="OpenCV/TplMatch",
        **{name: zeros.copy() for name in AFFINE_FIELDS},
    )


def _reject(result: SimpleNamespace, row: int, column: int) -> None:
    result.displacements[row, column] = np.nan
    for name in ("exx", "eyy", "exy", "inplane_jacobian", "grid_x", "grid_y",
                 "ref_x", "ref_y", *AFFINE_FIELDS):
        getattr(result, name)[row, column] = np.nan


def test_compare_icgn_results_accepts_only_shared_rejections(core):
    left, right = _core_result(), _core_result()
    for item in (left, right):
        _reject(item, 0, 0)
    comparison = core.compare_icgn_results(left, right)
    assert comparison["field_shapes_valid"] is True
    assert comparison["finite_masks_equal"] is True
    assert comparison["geometry_equal"] is True
    assert comparison["accepted_points"] == {"cpu": 11, "gpu": 11}
    assert comparison["max_displacement_abs_diff_px"] == 0.0
    assert comparison["max_affine_abs_diff"] == 0.0
    json.dumps(comparison, allow_nan=False)

    _reject(right, 1, 1)
    assert core.compare_icgn_results(left, right)["finite_masks_equal"] is False

    right = _core_result()
    right.affine_dvdx = None
    comparison = core.compare_icgn_results(_core_result(), right)
    assert comparison["field_shapes_valid"] is False
    assert comparison["max_affine_abs_diff"] is None


@pytest.mark.parametrize("case, expected", [
    ("perfect", True), ("shared_rejection", True),
    ("displacement_at_limit", True), ("displacement_above_limit", False),
    ("p99_at_limit", True), ("p99_above_limit", False),
    ("affine_at_limit", True), ("affine_above_limit", False),
    ("correlation_above_limit", False),
    ("strain_at_limit", True), ("strain_above_limit", False),
    ("jacobian_at_limit", True), ("jacobian_above_limit", False),
    ("mask_mismatch", False), ("all_rejected", False),
    ("record_missing_icgn", False), ("record_wrong_interpolation", False),
    ("record_cpu_icgn", False),
])
def test_core_icgn_scenario_boundaries(core, monkeypatch, case, expected):
    from copy import deepcopy

    # 100 points: one displacement outlier leaves the per-frame p99 small.
    cpu, gpu = _core_result(10, 10), _core_result(10, 10)
    for metric, field, limit in (
        ("p99", "displacements", 1.5e-2), ("affine", "affine_dudx", 4.0e-3),
        ("correlation", "correlation", 2.0e-3), ("strain", "eyy", 8.0e-3),
    ):
        if case.startswith(metric + "_"):
            getattr(gpu, field)[:] = (
                limit if case.endswith("at_limit") else np.nextafter(limit, np.inf)
            )
    if case.startswith("displacement_"):
        gpu.displacements[4, 4, 1] = (
            3.0e-2 if case.endswith("at_limit") else np.nextafter(3.0e-2, np.inf)
        )
    if case.startswith("jacobian_"):
        cpu.inplane_jacobian[:] = 0.0
        gpu.inplane_jacobian[:] = (
            8.0e-3 if case.endswith("at_limit") else np.nextafter(8.0e-3, np.inf)
        )
    if case == "shared_rejection":
        _reject(cpu, 2, 3)
        _reject(gpu, 2, 3)
    if case == "mask_mismatch":
        _reject(gpu, 2, 3)
    if case == "all_rejected":
        for item in (cpu, gpu):
            for row in range(10):
                for column in range(10):
                    _reject(item, row, column)
    engines = []

    class Engine:
        def __init__(self, params, is_gpu):
            self.params, self.is_gpu, self.calls, self.closed = params, is_gpu, 0, False
            engines.append(self)

        def set_reference_image(self, *args):
            pass

        def process_frame(self, *args):
            self.calls += 1
            return deepcopy(gpu if self.is_gpu else cpu)

        def close(self):
            self.closed = True

    def record(engine):
        values = _icgn_record(
            "bspline5" if case == "record_wrong_interpolation" else "bspline3",
            processed_frames=engine.calls,
        )
        if case == "record_missing_icgn":
            values["icgn"] = None
        if case == "record_cpu_icgn":
            values["icgn"]["actual_device"] = "cpu"
        return values

    monkeypatch.setattr(core, "DICEngine", lambda params: Engine(params, False))
    monkeypatch.setattr(
        core, "create_accelerated_engine", lambda params, **k: Engine(params, True)
    )
    monkeypatch.setattr(core, "requires_sequential_product_loop", lambda engine: True)
    monkeypatch.setattr(core, "execution_record", record)
    reference = np.zeros((96, 96), dtype=np.uint8)
    report, results = core._run_scenario(
        reference, [reference] * 3, subpixel_method="icgn", preprocess=True,
        icgn_interp="bspline3", strain_source="icgn_affine",
    )
    assert report["passed"] is expected
    assert len(results) == len(report["frame_comparisons"]) == 3
    assert report["subpixel_method"] == "icgn"
    assert report["icgn_interp"] == "bspline3"
    assert report["strain_source"] == "icgn_affine"
    assert report["preprocess_enabled"] is True
    assert report["point_frames"] == 300
    assert all(engine.closed for engine in engines)
    for engine in engines:
        params = engine.params
        assert params.subpixel_method == "icgn"
        assert params.icgn_interp == "bspline3"
        assert params.icgn_fallback == "nan"
        assert params.icgn_seed_retry is True
        assert params.strain_source == "icgn_affine"
        assert params.preprocess_clahe is True
        assert params.use_gpu is False
    json.dumps(report, allow_nan=False)


def test_core_parabola_scenario_parameters_are_unchanged(core):
    common = core._scenario_common("parabola", False)
    assert common == dict(
        method="TplMatch", subset_size=21, step_size=10, search_range=12,
        update_reference=False, global_motion_comp=False,
        adaptive_reference=False, subpixel_method="parabola", n_workers=8,
        use_gpu=False, preprocess_blur_sigma=0.0, preprocess_clahe=False,
        preprocess_clahe_clip=2.0, preprocess_clahe_tile=8,
        icgn_interp="bspline5",
    )
    assert list(common) == [
        "method", "subset_size", "step_size", "search_range",
        "update_reference", "global_motion_comp", "adaptive_reference",
        "subpixel_method", "icgn_interp", "n_workers", "use_gpu", "preprocess_blur_sigma",
        "preprocess_clahe", "preprocess_clahe_clip", "preprocess_clahe_tile",
    ]


@pytest.mark.parametrize("case", ["perfect", "affine_corruption", "wrong_interpolation", "missing_frame"])
def test_core_icgn_pipeline_boundaries(core, monkeypatch, case):
    from copy import deepcopy

    expected = [_core_result() for _ in range(3)]
    actual = deepcopy(expected)
    if case == "affine_corruption":
        actual[1].affine_dudy[0, 0] = 1.0
    if case == "missing_frame":
        actual.pop()
    closed = []
    engine = SimpleNamespace(set_reference_image=lambda *a: None,
                             close=lambda: closed.append(True))
    monkeypatch.setattr(core, "create_accelerated_engine", lambda *a, **k: engine)
    monkeypatch.setattr(core, "process_frames_pipelined", lambda *a: actual)
    monkeypatch.setattr(core, "execution_record", lambda engine: _icgn_record(
        "bspline5" if case == "wrong_interpolation" else "bspline3",
        processed_frames=3,
    ))
    frame = np.zeros((96, 96), dtype=np.uint8)
    params = SimpleNamespace(subpixel_method="icgn")
    report = core._icgn_pipeline_qualification(
        frame, [frame] * 3, expected, params, "bspline3"
    )
    assert report["passed"] is (case == "perfect")
    assert closed == [True]


def test_core_icgn_main_runs_the_full_scenario_matrix(core, monkeypatch, tmp_path, capsys):
    calls = []
    fault_params = []
    pipeline_calls = []

    def scenario(reference, frames, **kwargs):
        calls.append(kwargs)
        return ({
            "passed": True, "subpixel_method": kwargs["subpixel_method"],
            "icgn_interp": kwargs["icgn_interp"],
            "strain_source": kwargs["strain_source"],
            "preprocess_enabled": kwargs["preprocess"],
            "gpu_actual_device": "cuda:0", "worker_execution_record": {},
        }, [_core_result()])

    monkeypatch.setattr(core, "QUALIFICATION_WORK_ROOT", tmp_path)
    monkeypatch.setattr(core, "_run_scenario", scenario)
    monkeypatch.setattr(core, "_project_roundtrip", lambda *a: {
        "saved": True, "arrays_equal": True,
        "restored_backend_matches_product_schema": True, "execution_meta_equal": True,
    })
    monkeypatch.setattr(core, "_fault_injection", lambda *a, params=None: (
        fault_params.append(params) or {"passed": True}
    ))
    monkeypatch.setattr(core, "_icgn_pipeline_qualification", lambda *a: (
        pipeline_calls.append(a) or {"passed": True}
    ))
    monkeypatch.setattr(sys, "argv", [str(core.__file__), "--size", "96", "--frames", "1", "--icgn"])
    assert core.main() == 0
    payload = json.loads(
        (tmp_path / "shinari_2d_core_integration_icgn.json").read_text(encoding="utf-8")
    )
    assert payload["passed"] is True
    assert payload["subpixel_method"] == "icgn"
    assert all(item["subpixel_method"] == "icgn" for item in calls)
    recorder = _load_recorder()
    assert {
        (item["icgn_interp"], item["strain_source"], item["preprocess"])
        for item in calls
    } == {(interp, strain, preprocess) for interp in ("bspline3", "bspline5") for strain in ("grid", "icgn_affine") for preprocess in (False, True)}
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report("shinari_2d_core_integration_icgn.json", payload)
    assert fault_params[0].subpixel_method == "icgn"
    assert fault_params[0].icgn_fallback == "nan"
    assert pipeline_calls[0][3].subpixel_method == "icgn"
    assert pipeline_calls[0][4] == "bspline3"
    assert not (tmp_path / "shinari_2d_core_integration_fast.json").exists()
    capsys.readouterr()


# --------------------------------------------------------------------------
# Product self-check (--subpixel icgn)
# --------------------------------------------------------------------------

def test_selfcheck_tolerances_follow_the_method_and_match_the_recorder():
    selfcheck = _load_selfcheck()
    recorder = _load_recorder()
    names = tuple(selfcheck.TOLERANCE_DEFAULTS["icgn"])
    icgn = SimpleNamespace(subpixel="icgn", **{name: None for name in names})
    selfcheck._resolve_tolerances(icgn)
    assert (icgn.p99_atol, icgn.max_atol, icgn.outlier_fraction_atol) == (0.015, 0.03, None)
    assert (icgn.strain_max_atol, icgn.jacobian_max_atol, icgn.affine_max_atol) == (0.008, 0.008, 0.004)
    parabola = SimpleNamespace(subpixel="parabola", **{name: None for name in names})
    parabola.max_atol = 0.1
    selfcheck._resolve_tolerances(parabola)
    assert (parabola.p99_atol, parabola.max_atol, parabola.outlier_fraction_atol) == (1e-3, 0.1, 1e-4)
    assert parabola.affine_max_atol is None
    limits = recorder.ICGN_SELFCHECK_METRIC_LIMITS
    assert limits["p99_displacement_difference_px"] == icgn.p99_atol
    assert limits["max_displacement_difference_px"] == icgn.max_atol
    assert limits["p99_correlation_difference"] == icgn.correlation_p99_atol
    assert limits["max_correlation_difference"] == icgn.correlation_max_atol
    assert limits["max_strain_difference"] == icgn.strain_max_atol
    assert limits["max_inplane_jacobian_difference"] == icgn.jacobian_max_atol
    assert limits["max_affine_gradient_difference"] == icgn.affine_max_atol


def test_selfcheck_affine_comparison():
    selfcheck = _load_selfcheck()
    plain = [SimpleNamespace(), SimpleNamespace()]
    assert selfcheck._affine_differences(plain, plain) == ([], float("inf"), False)
    cpu = [_core_result()]
    gpu = [_core_result()]
    gpu[0].affine_dudx[0, 1] = 0.003
    failures, maximum, compared = selfcheck._affine_differences(cpu, gpu)
    assert (failures, compared) == ([], True) and maximum == pytest.approx(0.003)
    gpu[0].affine_dvdy = None
    failures, _maximum, _compared = selfcheck._affine_differences(cpu, gpu)
    assert any("one side" in item for item in failures)
    gpu = [_core_result()]
    gpu[0].affine_dvdx[1, 1] = np.nan
    failures, _maximum, _compared = selfcheck._affine_differences(cpu, gpu)
    assert any("validity masks differ" in item for item in failures)


def test_selfcheck_metadata_requires_cuda_icgn_with_the_interpolation():
    selfcheck = _load_selfcheck()
    metadata = {
        "planned_backend": "gpu", "actual_backend": "gpu", "gpu_attempted": True,
        "cpu_fallback": False, "completed": True,
        "provider_record": {
            **_icgn_record("bspline3"),
            "selected_backend": "cuda-fused", "fused_qualified": True,
        },
    }
    assert selfcheck._validate_gpu_metadata(metadata, icgn_interpolation="bspline3") == []
    assert selfcheck._validate_gpu_metadata(metadata) == []
    assert selfcheck._validate_gpu_metadata(metadata, icgn_interpolation="bspline5")
    damaged = copy.deepcopy(metadata)
    damaged["provider_record"]["icgn"]["actual_device"] = "cpu"
    assert selfcheck._validate_gpu_metadata(damaged, icgn_interpolation="bspline3")
    damaged = copy.deepcopy(metadata)
    damaged["provider_record"]["last_subpixel_method"] = "parabola"
    assert selfcheck._validate_gpu_metadata(damaged, icgn_interpolation="bspline3")


def _run_selfcheck(monkeypatch, tmp_path, *, subpixel="icgn", interpolation="bspline3", case="pass"):
    selfcheck = _load_selfcheck()
    # 200 u/v components per frame: one outlier leaves the p99 small.
    shape = (10, 10)

    def result(gpu: bool):
        zeros = np.zeros(shape)
        values = SimpleNamespace(
            displacements=np.zeros((*shape, 2)),
            correlation=np.full(shape, 0.99), grid_x=np.full(shape, 10.0),
            grid_y=np.full(shape, 20.0), exx=zeros.copy(), eyy=zeros.copy(),
            exy=zeros.copy(), inplane_jacobian=np.ones(shape),
        )
        if subpixel == "icgn":
            for name in AFFINE_FIELDS:
                setattr(values, name, zeros.copy())
        if gpu and case == "at_limits":
            values.displacements[0, 0, 0] = 0.03
            values.affine_dudx[:] = 0.004
            values.exx[:] = 0.008
            values.inplane_jacobian[:] = 1.0 + 0.0078125
        if gpu and case == "affine_above":
            values.affine_dudx[:] = np.nextafter(0.004, np.inf)
        if gpu and case == "displacement_above":
            values.displacements[0, 0, 0] = 0.0301
        if gpu and case == "affine_missing":
            values.affine_dvdy = None
        return values

    record = (
        _icgn_record("bspline3" if case == "wrong_interpolation" and interpolation != "bspline3" else ("bspline5" if case == "wrong_interpolation" else interpolation))
        if subpixel == "icgn" else
        {"image_edge_policy": "one_sided", "last_actual_device": "cuda:0", "last_algorithm": "cupy-fused-shared",
         "last_cpu_verified_subsets": 0, "icgn": None,
         "last_subpixel_method": subpixel}
    )
    record.update({"selected_backend": "cuda-fused", "fused_qualified": True})
    executed = []

    def execute(params, reference, roi, factory, count):
        executed.append(params)
        frames = list(factory())
        if params.extra["gpu_execution"]["mode"] == "cpu":
            return SimpleNamespace(results=[result(False) for _ in frames], execution_meta={})
        return SimpleNamespace(
            results=[result(True) for _ in frames],
            execution_meta={
                "planned_backend": "gpu", "actual_backend": "gpu",
                "gpu_attempted": True, "cpu_fallback": False,
                "completed": True, "provider_record": record,
            },
        )

    monkeypatch.setattr(selfcheck, "execute_frame_sequence", execute)
    monkeypatch.setattr(selfcheck, "_product_integration_hash", lambda root: "a" * 64)
    monkeypatch.setattr(selfcheck, "_expected_runtime_identity", lambda root: {"source_hash": "b" * 64})
    monkeypatch.setattr(selfcheck, "_current_product_environment", lambda: {"python": "test"})
    monkeypatch.setattr(selfcheck, "_qualified_runtime_fingerprint", lambda: {"device_index": 0})
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_REPORTS", str(tmp_path))
    output = tmp_path / f"selfcheck_{subpixel}_{case}.json"
    argv = [
        "gpu_selfcheck.py", "--size", "64", "--frames", "2", "--subset", "17",
        "--search", "5", "--step", "10", "--subpixel", subpixel,
        "--fused-threads", "512", "--qualification-session", "c" * 32,
        "--output", str(output),
    ]
    if subpixel == "icgn":
        argv += ["--icgn-interp", interpolation]
    monkeypatch.setattr(selfcheck.sys, "argv", argv)
    exit_code = selfcheck.main()
    return exit_code, json.loads(output.read_text(encoding="utf-8")), executed


@pytest.mark.parametrize("case, expected", [
    ("pass", True), ("at_limits", True), ("affine_above", False),
    ("displacement_above", False), ("affine_missing", False),
    ("wrong_interpolation", False),
])
def test_selfcheck_icgn_report_and_limits(monkeypatch, tmp_path, capsys, case, expected):
    exit_code, payload, executed = _run_selfcheck(monkeypatch, tmp_path, case=case)
    assert (exit_code == 0) is expected
    assert payload["passed"] is expected
    assert payload["case"]["subpixel"] == "icgn"
    assert payload["case"]["icgn_interp"] == "bspline3"
    assert payload["actual_subpixel_method"] == "icgn"
    metrics = payload["metrics"]
    if case != "affine_missing":
        assert metrics["affine_gradients_compared"] is True
    assert metrics["gpu_icgn_kernel_ms"] == 4.5
    assert metrics["gpu_icgn_prefilter_ms"] == 1.25
    for params in executed:
        assert params.subpixel_method == "icgn"
        assert params.icgn_interp == "bspline3"
        assert params.icgn_fallback == "nan"
        assert params.icgn_seed_retry is True
    if expected:
        recorder = _load_recorder()
        for key, limit in recorder.ICGN_SELFCHECK_METRIC_LIMITS.items():
            assert 0.0 <= metrics[key] <= limit
    capsys.readouterr()


def test_selfcheck_parabola_report_has_no_icgn_fields(monkeypatch, tmp_path, capsys):
    exit_code, payload, executed = _run_selfcheck(
        monkeypatch, tmp_path, subpixel="parabola"
    )
    assert exit_code == 0 and payload["passed"] is True
    assert "icgn_interp" not in payload["case"]
    assert "actual_subpixel_method" not in payload
    assert "actual_icgn_interpolation" not in payload
    assert not any("affine" in key or "icgn" in key for key in payload["metrics"])
    assert all(params.subpixel_method == "parabola" for params in executed)
    assert all(params.icgn_interp == "bspline5" for params in executed)
    capsys.readouterr()


# --------------------------------------------------------------------------
# CUDA soak (--subpixel icgn) with a stub matcher and IC-GN session
# --------------------------------------------------------------------------

@dataclass
class _Capability:
    available: bool = True


def _run_icgn_soak(soak, monkeypatch, tmp_path, *, case="repeat", frames=3, interpolation="bspline3"):
    sessions, closed = [], []
    state = {"frame": 0, "warmup": 1}

    class Pool:
        def __init__(self):
            self.used = 4096

        def used_bytes(self):
            return self.used

    matcher_pool, icgn_pool = Pool(), Pool()

    class Matcher:
        def __init__(self, reference, centers, geometry, options=None):
            self.memory_pool = matcher_pool

        def match(self, current):
            return SimpleNamespace(
                kernel_ms=2.0, actual_device="cuda:0", algorithm="cupy-fused-shared",
                cpu_verified_subsets=int(case == "cpu_verified" and state["frame"] > 1),
            )

        def close(self):
            closed.append("matcher")

    class Session:
        algorithm = "stub-icgn"

        def __init__(self, reference, center_x, center_y, subset_size, settings, *, device_index=0):
            self.settings = settings
            self.subset_size = subset_size
            self.device_index = device_index
            self.threads = 128
            self.memory_pool = icgn_pool
            self.precomp = SimpleNamespace(center_x=center_x, center_y=center_y)
            self.last_kernel_ms = 0.0
            self.last_prefilter_ms = 0.0
            sessions.append(self)

        def prepare_frame(self, current):
            self.last_kernel_ms = 3.0
            self.last_prefilter_ms = 0.5
            return ("prepared", current.shape)

        def refine_batch(self, *args, **kwargs):  # pragma: no cover - stub run only
            raise AssertionError("the stub frame does not refine")

        def close(self):
            closed.append("session")

    def run_fixed(compact, geometry, centers, precomp, prepared, shape, settings, *, refine, grid_shape):
        assert refine == sessions[0].refine_batch
        assert grid_shape == (8, 8)
        state["frame"] += 1
        status = np.zeros(len(centers), dtype=np.uint8)
        if case == "no_accepted":
            status[:] = 8
        if case == "memory_growth" and state["frame"] == state["warmup"] + 1:
            icgn_pool.used += 1024 ** 2 + 1
        return SimpleNamespace(
            status=status, accepted=status <= 1, retry_rounds=1, rescued=0,
            index=state["frame"],
        )

    def rows_from(frame, centers, center_x, center_y):
        rows = np.zeros((len(centers), 12))
        rows[:, 0] = np.arange(len(centers))
        if case == "rows_change" and frame.index == state["warmup"] + frames:
            rows[3, 1] = 1.0e-12
        return rows

    monkeypatch.setattr(soak, "probe_cuda", lambda: _Capability())
    monkeypatch.setattr(soak, "CupyFusedZNCCMatcher", Matcher)
    monkeypatch.setattr(soak, "FixedReferenceICGNSession", Session)
    monkeypatch.setattr(soak, "run_fixed_reference_icgn", run_fixed)
    monkeypatch.setattr(soak, "rows_from_result", rows_from)
    monkeypatch.setattr(soak, "result_digest", lambda result, geometry: "compact")
    monkeypatch.setattr(soak, "source_sha256", lambda: "0" * 64)
    output = tmp_path / f"soak_{case}.json"
    monkeypatch.setattr(sys, "argv", [
        "soak_cuda.py", "--frames", str(frames), "--warmup", "1", "--size", "200",
        "--numerical-mode", "fast", "--subpixel", "icgn", "--icgn-interp", interpolation,
        "--output", str(output),
    ])
    exit_code = soak.main()
    return exit_code, json.loads(output.read_text(encoding="utf-8")), sessions, closed


@pytest.mark.parametrize("case, expected", [
    ("repeat", True), ("rows_change", False), ("memory_growth", False),
    ("no_accepted", False), ("cpu_verified", False),
])
def test_icgn_soak_requires_exact_rows_and_bounded_memory(
    soak, monkeypatch, tmp_path, capsys, case, expected,
):
    exit_code, payload, sessions, closed = _run_icgn_soak(
        soak, monkeypatch, tmp_path, case=case
    )
    assert payload["passed"] is expected
    assert exit_code == (0 if expected else 1)
    assert payload["subpixel_method"] == "icgn"
    assert payload["icgn_interp"] == "bspline3"
    assert payload["icgn_actual_device"] == "cuda:0"
    assert payload["exact_repeat"] is (case != "rows_change")
    assert payload["memory_growth_bytes"] == (
        payload["matcher_memory_growth_bytes"] + payload["icgn_memory_growth_bytes"]
    )
    assert payload["case"]["grid_shape"] == [8, 8]
    assert payload["icgn_kernel_median_ms"] == 3.0
    assert sessions[0].settings.interpolation == "bspline3"
    assert sessions[0].device_index == 0
    assert sorted(closed) == ["matcher", "session"]
    capsys.readouterr()


def test_icgn_soak_report_satisfies_the_recorder(soak, monkeypatch, tmp_path, capsys):
    exit_code, payload, _sessions, _closed = _run_icgn_soak(
        soak, monkeypatch, tmp_path, frames=100, interpolation="bspline5"
    )
    assert exit_code == 0
    assert payload["actual_cuda_frames"] == 100
    recorder = _load_recorder()
    payload["created_at"] = "now"
    recorder._validate_primary_report("case_L-icgn.json", payload)
    capsys.readouterr()


# --------------------------------------------------------------------------
# Recorder: IC-GN matrix reports and capability records
# --------------------------------------------------------------------------

def test_recorder_matrix_matches_the_product_validator():
    recorder = _load_recorder()
    assert recorder.QUALIFICATION_SCHEMA_VERSION == gpu_execution._QUALIFICATION_SCHEMA_VERSION == 10
    assert recorder.REQUIRED_REPORT_NAMES == {f"case_{name}.json" for name in (*gpu_execution._QUALIFICATION_MATRIX_CASES, *gpu_execution._QUALIFICATION_EXTRA_CASES)}
    assert tuple(recorder.REQUIRED_CASE_IDS) == (*gpu_execution._QUALIFICATION_MATRIX_CASES, *gpu_execution._QUALIFICATION_EXTRA_CASES)
    assert len(recorder.REQUIRED_CASE_IDS) == 90
    assert recorder.GPU_CAPABILITY_KEYS == gpu_execution.GPU_CAPABILITY_KEYS
    assert recorder._QUALIFICATION_CASE_CAPABILITY == gpu_execution._QUALIFICATION_CASE_CAPABILITY



@pytest.mark.parametrize("kind,field,value,accepted", [
    ("matrix_top", "actual_icgn_interpolation", "bspline3", False),
    ("matrix_top", "actual_subpixel_method", "parabola", False),
    ("matrix_metric", "speedup", 4.99, True),
    ("matrix_metric", "gpu_metadata_valid", False, False),
    ("matrix_top", "actual_device", "cpu", False),
    ("soak", "icgn_interp", "bspline3", False),
    ("soak", "icgn_actual_device", "cpu", False),
    ("soak", "memory_growth_bytes", 1024 ** 2 + 1, False),
    ("soak", "exact_repeat", False, False),
    ("soak", "actual_cuda_frames", 99, False),
    ("soak", "subpixel_method", "parabola", False),
    ("soak", "icgn_shape", "quadratic", False),
    ("soak_quadratic", "icgn_shape", "affine", False),
    ("soak_quadratic", "icgn_interp", "bspline3", False),
    ("matrix_metric", "planned_backend", "cpu", False),
    ("matrix_metric", "cpu_fallback", True, False),
    ("matrix_top", "capability", None, False),
])
def test_icgn_reports_require_gpu_evidence_and_keep_speed_display_only(icgn_candidate, kind, field, value, accepted):
    recorder, destination, args = icgn_candidate
    if kind in ("soak", "soak_quadratic"):
        name = "case_L-icgn-quadratic.json" if kind == "soak_quadratic" else "case_L-icgn.json"
        payload = _primary_payload(name)
        recorder._validate_primary_report(name, copy.deepcopy(payload))
        payload[field] = value
        with pytest.raises(ValueError, match="lacks required GPU evidence"):
            recorder._validate_primary_report(name, payload)
        return
    candidate = json.loads(destination.read_text(encoding="utf-8"))
    path = next(path for path in args.selfcheck_report if path.name == "case_C17.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert recorder._matrix_report_passed("C17", payload, candidate, args.finalize_token) is True
    (payload["metrics"] if kind == "matrix_metric" else payload)[field] = value
    if accepted:
        assert recorder._matrix_report_passed("C17", payload, candidate, args.finalize_token) is True
        assert recorder._report_speed(payload)["ratio"] == 4.99
    else:
        with pytest.raises(ValueError): recorder._matrix_report_passed("C17", payload, candidate, args.finalize_token)




@pytest.mark.parametrize("damage", ["duplicate", "missing", "extra", "wrong_interpolation", "failed", "cpu_device", "not_icgn", "frame_count_as_bool"])
def test_icgn_matrix_report_requires_case_identity_and_gpu_evidence(icgn_candidate, damage):
    recorder, destination, args = icgn_candidate
    candidate = json.loads(destination.read_text(encoding="utf-8"))
    target = next(path for path in args.selfcheck_report if path.name == "case_C17.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    if damage == "duplicate": payload["case_id"] = "C16"
    elif damage == "missing": payload["case"].pop("icgn_interp")
    elif damage == "extra": payload["capability"] = "icgn:other"
    elif damage == "wrong_interpolation": payload["case"]["icgn_interp"] = "bspline3"
    elif damage == "failed": payload["metrics"]["gpu_metadata_valid"] = False
    elif damage == "cpu_device": payload["actual_device"] = "cpu"
    elif damage == "not_icgn": payload["actual_subpixel_method"] = "parabola"
    else: payload["case"]["frames"] = True
    with pytest.raises(ValueError): recorder._matrix_report_passed("C17", payload, candidate, args.finalize_token)



def test_capabilities_follow_the_covering_cases():
    recorder = _load_recorder()
    cases = {name: {"sha256": "a" * 64, "passed": True} for name in recorder.REQUIRED_CASE_IDS}
    expected = dict.fromkeys(recorder.GPU_CAPABILITY_KEYS, True)
    assert recorder._derive_capabilities(cases) == expected
    quadratic_b5 = {key for key in gpu_execution._GPU_QUADRATIC_KEYS if key.endswith("bspline5")}
    for failed_case, failed_keys in (
        ("C17", {"icgn:bspline5", "progressive:icgn:bspline5"}),
        # Quadratic cases (schema 9): the fixed-reference quadratic key, one
        # quadratic route, and the quadratic soak.
        ("X30", quadratic_b5),
        ("X44", {"carryover:gmc:quadratic:icgn:bspline5"}),
        ("P06", {"progressive:quadratic:icgn:bspline5"}),
        # IC-GN sessions of several sizes (1.24.1): the same keys as P03-P06.
        ("P10", {"progressive:quadratic:icgn:bspline5"}),
        ("L-icgn-quadratic", set(gpu_execution._GPU_QUADRATIC_KEYS)),
        ("C06", {"icgn:bspline3", "progressive:icgn:bspline3"}),
        ("L-icgn", {"icgn:bspline3", "icgn:bspline5",
                    "progressive:icgn:bspline3", "progressive:icgn:bspline5"}),
        ("L-parabola", {"parabola", "gaussian", "progressive:parabola", "progressive:gaussian"}),
        ("C04", {"gaussian", "progressive:gaussian"}),
        ("P01", {"progressive:parabola"}),
        ("P02", {"progressive:gaussian"}),
        ("P03", {"progressive:icgn:bspline3"}),
        ("P04", {"progressive:icgn:bspline5"}),
        ("P07", {"progressive:icgn:bspline3"}),
        ("P08", {"progressive:icgn:bspline5"}),
        # Progressive analysis with the incremental initial guess (Q01-Q06):
        # the combination key alone (its quadratic pair follows the affine one).
        ("Q01", {"progressive:carryover:parabola"}),
        ("Q02", {"progressive:carryover:gaussian"}),
        ("Q04", {"progressive:carryover:icgn:bspline5"}),
        ("Q05", {"progressive:carryover:quadratic:icgn:bspline3"}),
        ("K", set(recorder.GPU_CAPABILITY_KEYS)),
    ):
        damaged = copy.deepcopy(cases)
        damaged[failed_case]["passed"] = False

        def fails(key):
            # A failed key, a key on a failed base method, a quadratic key
            # whose affine key fails, or a combination key of progressive
            # analysis and the incremental initial guess whose progressive or
            # carry-over key of the same solver fails.
            solver = key[len("progressive:carryover:"):]
            return (any(key == f or (f in ("parabola", "gaussian", "icgn:bspline3", "icgn:bspline5")
                                     and key.endswith(":" + f)) for f in failed_keys)
                    or ("quadratic:" in key and fails(key.replace("quadratic:", "")))
                    or (key.startswith("progressive:carryover:")
                        and (fails("progressive:" + solver) or fails("carryover:" + solver))))

        assert recorder._derive_capabilities(damaged) == {
            key: not fails(key) for key in recorder.GPU_CAPABILITY_KEYS}



@pytest.fixture
def icgn_candidate(monkeypatch, tmp_path):
    recorder, destination, source, runtime, reports = _prepare_recorder(monkeypatch, tmp_path)
    token = "e" * 32
    recorder._create_candidate(SimpleNamespace(
        candidate_token=token,
        started_at_ns=time.time_ns() - 1_000_000_000,
        expected_product_hash=source["product_integration_hash"],
        expected_worker_source_hash=source["worker_identity"]["source_hash"],
        report=reports,
    ))
    selfchecks = _write_selfchecks(recorder, source=source, runtime=runtime, token=token)
    args = SimpleNamespace(finalize_token=token, report=reports, selfcheck_report=selfchecks)
    return recorder, destination, args


@pytest.mark.parametrize("damage", [
    "affine_above", "affine_missing", "affine_not_compared",
    "displacement_above_icgn_limit", "interpolation_mismatch",
    "subpixel_mismatch", "missing_interpolation", "unknown_interpolation",
    "zncc_case_with_interpolation",
])
def test_icgn_selfcheck_evidence_is_required(icgn_candidate, damage):
    recorder, destination, args = icgn_candidate
    payloads = {
        path: json.loads(path.read_text(encoding="utf-8"))
        for path in args.selfcheck_report
    }
    icgn_path = next(path for path, payload in payloads.items() if payload["case"]["subpixel"] == "icgn")
    zncc_path = next(path for path, payload in payloads.items() if payload["case"]["subpixel"] != "icgn")
    target = zncc_path if damage == "zncc_case_with_interpolation" else icgn_path
    payload = payloads[target]
    if damage == "affine_above":
        payload["metrics"]["max_affine_gradient_difference"] = 4.0e-3 + 1.0e-6
    elif damage == "affine_missing":
        payload["metrics"].pop("max_affine_gradient_difference")
    elif damage == "affine_not_compared":
        payload["metrics"]["affine_gradients_compared"] = False
    elif damage == "displacement_above_icgn_limit":
        # Within the parabola limit (0.2 px), above the IC-GN limit (0.03 px).
        payload["metrics"]["max_displacement_difference_px"] = 0.1
    elif damage == "interpolation_mismatch":
        payload["actual_icgn_interpolation"] = "bspline3" if payload["case"]["icgn_interp"] != "bspline3" else "bspline5"
    elif damage == "subpixel_mismatch":
        payload["actual_subpixel_method"] = "parabola"
    elif damage == "missing_interpolation":
        payload["case"].pop("icgn_interp")
    elif damage == "unknown_interpolation":
        payload["case"]["icgn_interp"] = "lanczos"
    else:
        payload["case"]["icgn_interp"] = "lanczos"
    target.write_text(json.dumps(payload), encoding="utf-8")
    previous = destination.read_bytes()
    with pytest.raises(ValueError):
        recorder._finalize(args)
    assert destination.read_bytes() == previous


def test_finalize_records_capabilities_and_rejects_a_tampered_candidate(icgn_candidate):
    recorder, destination, args = icgn_candidate
    candidate = json.loads(destination.read_text(encoding="utf-8"))
    expected = dict.fromkeys(recorder.GPU_CAPABILITY_KEYS, True)
    assert candidate["capabilities"] == expected
    tampered = copy.deepcopy(candidate)
    tampered["capabilities"]["icgn:bspline5"] = False
    destination.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError): recorder._finalize(args)
    assert json.loads(destination.read_text(encoding="utf-8")) == tampered
    destination.write_text(json.dumps(candidate), encoding="utf-8")
    assert recorder._finalize(args) == 0
    final = json.loads(destination.read_text(encoding="utf-8"))
    assert final["capabilities"] == expected
    assert final["schema_version"] == 10
    assert gpu_execution._validate_qualification_manifest_shape(final) == "final"
    assert set(final["cases"]) == set(recorder.REQUIRED_CASE_IDS)
    assert len(final["speed"]) == 19
    assert all(record["passed"] for record in final["cases"].values())



# --------------------------------------------------------------------------
# Product gating (src/core/gpu_execution.py)
# --------------------------------------------------------------------------

REFERENCE = np.zeros((64, 64), dtype=np.uint8)
INTERPOLATION_REASON = ("setting_icgn_interp", {"interp": "lanczos"})
DETAIL_REASON = ("setting_icgn_values", {})


def _icgn_params(mode: str = "required", **kwargs):
    values = {
        "subpixel_method": "icgn", "icgn_interp": "bspline5",
        "icgn_fallback": "nan", "strain_source": "icgn_affine",
    }
    values.update(kwargs)
    return _qualified_params(mode, **values)


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("strain_source", ["grid", "icgn_affine"])
@pytest.mark.parametrize("seed_retry", [True, False])
def test_qualified_icgn_settings_are_supported(interpolation, strain_source, seed_retry):
    params = _icgn_params(
        icgn_interp=interpolation, strain_source=strain_source,
        icgn_seed_retry=seed_retry,
    )
    assert gpu_execution._unsupported_reasons(params, REFERENCE, 3) == []


@pytest.mark.parametrize("field, value, reason", [
    ("icgn_fallback", "invalid", ("setting_icgn_fallback", {})),
    ("icgn_interp", "lanczos", INTERPOLATION_REASON),
    ("icgn_max_iter", True, DETAIL_REASON),
    ("icgn_max_iter", 20.0, DETAIL_REASON),
    ("icgn_seed_retry", "yes", DETAIL_REASON),
    ("icgn_seed_retry_max_dev", float("nan"), DETAIL_REASON),
    ("icgn_seed_retry_max_dev", -1.0, DETAIL_REASON),
])
def test_unqualified_icgn_settings_are_unsupported(field, value, reason):
    params = _icgn_params()
    setattr(params, field, value)
    assert reason in gpu_execution._unsupported_reasons(params, REFERENCE, 3)


def test_zncc_methods_allow_the_engine_to_resolve_strain_source():
    params = _qualified_params("required", strain_source="icgn_affine")
    assert gpu_execution._unsupported_reasons(params, REFERENCE, 3) == []
    assert gpu_execution._unsupported_reasons(_qualified_params("required"), REFERENCE, 3) == []


def test_record_capabilities_gate_each_icgn_interpolation():
    root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(root)
    payload["cases"]["C17"]["passed"] = False
    payload["capabilities"]["icgn:bspline5"] = False
    payload["capabilities"]["progressive:icgn:bspline5"] = False
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_STATEFUL_KEYS if key.endswith("icgn:bspline5")})
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_PROGRESSIVE_CARRYOVER_KEYS if key.endswith("icgn:bspline5")})
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_QUADRATIC_KEYS if key.endswith("icgn:bspline5")})
    assert gpu_execution._validate_qualification_manifest_shape(payload) == "final"
    validate = gpu_execution._validate_product_qualification
    valid, reason = validate(root, payload=payload, params=_icgn_params(icgn_interp="bspline5"))
    assert valid is False and reason == ("capability_missing", {"capability": "icgn:bspline5"})
    assert validate(root, payload=payload, params=_icgn_params(icgn_interp="bspline3"))[0] is True
    assert validate(root, payload=payload, params=_qualified_params("required"))[0] is True
    assert validate(root, payload=payload)[0] is True
    payload["cases"]["C04"]["passed"] = False
    payload["capabilities"]["gaussian"] = False
    payload["capabilities"]["progressive:gaussian"] = False
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_STATEFUL_KEYS if key.endswith("gaussian")})
    payload["capabilities"]["progressive:carryover:gaussian"] = False
    assert gpu_execution._validate_qualification_manifest_shape(payload) == "final"
    assert validate(root, payload=payload, params=_qualified_params("required", subpixel_method="gaussian"))[0] is False



def test_record_without_capabilities_qualifies_no_method():
    root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(root)
    payload.pop("capabilities")
    for params in (_icgn_params(), _qualified_params("required")):
        assert gpu_execution._qualification_covers(payload, params) is False
        assert gpu_execution._validate_product_qualification(root, payload=payload, params=params)[0] is False



@pytest.mark.parametrize("damage", ["not_dict", "missing_icgn_interpolation", "extra_method", "integer_flag", "icgn_not_bool", "extra_interpolation", "string_flag", "schema_3"])
def test_capabilities_shape_is_strict(damage):
    root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(root)
    methods = payload["capabilities"]
    if damage == "not_dict": payload["capabilities"] = ["parabola"]
    elif damage == "missing_icgn_interpolation": methods.pop("icgn:bspline3")
    elif damage == "extra_method": methods["muDIC"] = True
    elif damage == "integer_flag": methods["parabola"] = 1
    elif damage == "icgn_not_bool": methods["icgn:bspline3"] = {}
    elif damage == "extra_interpolation": methods["icgn:lanczos"] = True
    elif damage == "string_flag": methods["icgn:bspline3"] = "true"
    else: payload["schema_version"] = 3
    with pytest.raises(ValueError): gpu_execution._validate_qualification_manifest_shape(payload)
    assert gpu_execution._validate_product_qualification(root, payload=payload)[0] is False



def test_preflight_and_engine_creation_check_the_plan_method(monkeypatch):
    params = _icgn_params(icgn_interp="bspline3")
    seen = []
    detail = {"capability": "icgn:bspline3"}
    monkeypatch.setattr(gpu_execution, "_validate_product_qualification", lambda root, **kwargs: seen.append(kwargs.get("params")) or (False, ("capability_missing", detail)))
    status = gpu_execution.probe_gpu_runtime(params)
    assert status.available is False and status.reason_key == "capability_missing"
    assert status.reason == gpu_execution.gpu_reason_body("capability_missing", detail)
    assert seen == [params]
    snapshots = []
    monkeypatch.setattr(gpu_execution, "_qualified_product_snapshot", lambda root, params=None: snapshots.append(params) or (None, ("capability_missing", detail)))
    with pytest.raises(GPURequiredUnavailableError) as caught: gpu_execution.create_gpu_engine(params, 3)
    assert str(caught.value) == gpu_execution.gpu_reason_body("capability_missing", detail)
    assert snapshots == [params]



def test_icgn_plan_reaches_the_gpu_only_with_qualified_settings(monkeypatch):
    monkeypatch.setattr(
        gpu_execution, "probe_gpu_runtime",
        lambda params, **kwargs: GPUPreflightStatus(True, "ok", runtime_python="python.exe"),
    )
    plan = plan_gpu_execution(_icgn_params("required"), REFERENCE, None, 3)
    assert plan.backend == "gpu" and plan.reason_code == "gpu_preflight_ready"
    auto = plan_gpu_execution(_icgn_params("auto", icgn_fallback="parabola"), REFERENCE, None, 3)
    assert auto.backend == "gpu" and auto.reason_code == "gpu_preflight_ready"
    with pytest.raises(GPURequiredUnavailableError):
        unsupported = _icgn_params("required")
        unsupported.icgn_interp = "lanczos"
        plan_gpu_execution(unsupported, REFERENCE, None, 3)


def test_worker_source_hash_covers_the_icgn_worker_modules(tmp_path):
    package = Path("src/gpu_worker/shinari_gpu_zncc")
    for source in (REPO_ROOT / package).rglob("*.py"):
        destination = tmp_path / source.relative_to(REPO_ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    previous = gpu_execution._expected_runtime_identity(tmp_path)["source_hash"]
    for name in ("icgn_reference.py", "icgn_backend.py", "remap_emulation.py"):
        source = tmp_path / package / name
        source.write_bytes(source.read_bytes() + b"\n")
        current = gpu_execution._expected_runtime_identity(tmp_path)["source_hash"]
        assert current != previous
        previous = current
