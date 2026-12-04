"""Test GPU execution policy using stub probes, engines, and synthetic manifests.

Provider integration and import checks use product code without CUDA execution.
Qualification here refers to SHINARI setup records, not external certification.
"""
from __future__ import annotations

import ast
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import types
import weakref

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core import gpu_execution
from src.core.gpu_execution import (
    GPUExecutionCancelledError,
    GPUExecutionError,
    GPUPreflightStatus,
    GPURequiredUnavailableError,
    GPUSequenceDataError,
    execute_frame_sequence,
    get_mode,
    plan_gpu_execution,
)
from src.core.parallel_batch import should_use_parallel


@pytest.fixture(autouse=True)
def _isolated_preflight_cache(monkeypatch):
    actual_runtime_candidates = gpu_execution._runtime_candidates
    monkeypatch.setattr(gpu_execution, "_runtime_candidates", lambda root: [Path(sys.executable)])
    gpu_execution._PREFLIGHT_CACHE.clear()
    try:
        yield actual_runtime_candidates
    finally:
        gpu_execution._PREFLIGHT_CACHE.clear()


def _gpu_settings(mode: str) -> dict:
    return {
        "gpu_execution": {
            "schema_version": 1,
            "mode": mode,
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 0,
        }
    }


def _qualified_params(mode: str, **kwargs) -> DICParameters:
    values = {
        "method": "TplMatch",
        "subset_size": 21,
        "step_size": 20,
        "search_range": 12,
        "subpixel_method": "parabola",
        "update_reference": False,
        "extra": _gpu_settings(mode),
    }
    values.update(kwargs)
    return DICParameters(**values)


def _qualification_runtime_fingerprint() -> dict:
    return {
        "runtime_python": r"C:\qualified-runtime\python.exe",
        "python": "3.14.1",
        "numpy": "2.4.1",
        "opencv": "4.13.0",
        "cupy": "14.2.0",
        "cuda_driver": 13030,
        "cuda_runtime": 13030,
        "device_index": 0,
        "device_name": "test GPU",
        "gpu_uuid": "gpu-00112233445566778899aabbccddeeff",
        "gpu_pci_bus_id": "0000:65:00.0",
        "gpu_identity_kind": "uuid",
        "gpu_physical_identity": "gpu-00112233445566778899aabbccddeeff",
        "compute_capability": "8.9",
        "total_vram_bytes": 16 * 1024 ** 3,
    }


def _qualification_payload(project_root: Path, *, candidate: bool = False) -> dict:
    payload = {
        "schema_version": 10, "passed": not candidate, "candidate": candidate,
        "created_at": "now", "qualification_started_at_ns": 1,
        "product_integration_hash": gpu_execution._product_integration_hash(project_root),
        "worker_identity": gpu_execution._expected_runtime_identity(project_root),
        "product_environment": gpu_execution._current_product_environment(),
        "runtime_fingerprint": _qualification_runtime_fingerprint(),
        "capabilities": {key: True for key in gpu_execution.GPU_CAPABILITY_KEYS},
        "cases": {} if candidate else {name: {"sha256": "a" * 64, "passed": True} for name in (*gpu_execution._QUALIFICATION_MATRIX_CASES, *gpu_execution._QUALIFICATION_EXTRA_CASES)},
        "speed": {} if candidate else {name: {"cpu_s": 1.0, "gpu_s": 1.0, "ratio": 1.0} for name in gpu_execution._QUALIFICATION_MATRIX_CASES},
        "duration_s": 0 if candidate else 1.0,
    }
    payload["candidate_token" if candidate else "qualification_session_sha256"] = "a" * (32 if candidate else 64)
    return payload


class _FakeSequenceEngine:
    def __init__(self, label: str, *, fail_at: int | None = None) -> None:
        self.label = label
        self.fail_at = fail_at
        self.reference_calls = 0
        self.process_calls = 0
        self.closed = False

    def set_reference_image(self, reference, roi=None) -> None:
        self.reference_calls += 1

    def process_frame(self, frame):
        index = self.process_calls
        self.process_calls += 1
        if self.fail_at == index:
            raise RuntimeError("injected provider failure")
        return f"{self.label}:{int(frame)}"

    @property
    def execution_record(self):
        return {"backend": self.label, "calls": self.process_calls}

    def close(self) -> None:
        self.closed = True


class _CloseFailingSequenceEngine(_FakeSequenceEngine):
    def close(self) -> None:
        self.closed = True
        raise RuntimeError("injected cleanup failure")


class GPUWorkerRuntimeMismatchError(RuntimeError):
    """Test double whose type name matches the isolated client contract."""


def test_cpu_mode_never_probes_gpu_or_obeys_use_gpu_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("cpu", use_gpu=True)
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: pytest.fail("CPU-only mode probed the GPU"),
    )
    cpu_engines = []

    def cpu_factory(cpu_params, **kwargs):
        assert cpu_params.use_gpu is False
        assert kwargs == {}
        engine = _FakeSequenceEngine("cpu")
        cpu_engines.append(engine)
        return engine

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        engine_factory=cpu_factory,
        gpu_engine_factory=lambda *_args: pytest.fail("GPU engine was created"),
    )

    assert outcome.results == ["cpu:0", "cpu:1"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["gpu_attempted"] is False
    assert len(cpu_engines) == 1 and cpu_engines[0].closed


def test_short_sequence_remains_strict_without_video_authorization() -> None:
    params = _qualified_params("cpu")

    with pytest.raises(GPUExecutionError) as captured:
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            2,
            engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine(
                "cpu"
            ),
        )

    assert "解析画像の数が予定と一致しない" in str(captured.value.__cause__)


def test_cpu_accepts_authorized_decoded_video_prefix() -> None:
    params = _qualified_params("cpu")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        3,
        engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine("cpu"),
        allow_short_sequence=True,
    )

    assert outcome.results == ["cpu:0", "cpu:1"]
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["frame_count_is_estimate"] is True
    assert outcome.execution_meta["frame_count_shortfall"] == 1
    assert outcome.execution_meta["partial_results_published"] is True
    assert "最終フレーム番号" in outcome.execution_meta["frame_count_warning"]


def test_cpu_accepts_video_prefix_short_by_more_than_one_frame() -> None:
    params = _qualified_params("cpu")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0,)),
        3,
        engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine(
            "cpu"
        ),
        allow_short_sequence=True,
    )

    assert outcome.results == ["cpu:0"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["frame_count_shortfall"] == 2
    assert outcome.execution_meta["partial_results_published"] is True
    assert "2枚少なく" in outcome.execution_meta["frame_count_warning"]

def test_gpu_accepts_authorized_decoded_video_prefix() -> None:
    params = _qualified_params("auto")
    plan = gpu_execution.GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=3,
        fused_threads=512,
        runtime_python="qualified-python",
    )

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        3,
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine("gpu"),
        prevalidated_plan=plan,
        allow_short_sequence=True,
    )

    assert outcome.results == ["gpu:0", "gpu:1"]
    assert outcome.execution_meta["actual_backend"] == "gpu"
    assert outcome.execution_meta["frame_count_shortfall"] == 1
    assert "最終フレーム番号" in outcome.execution_meta["frame_count_warning"]


def test_required_gpu_accepts_video_prefix_short_by_more_than_one_frame() -> None:
    params = _qualified_params("required")
    plan = gpu_execution.GPUExecutionPlan(
        requested_mode="required",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=3,
        fused_threads=512,
        runtime_python="qualified-python",
    )

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0,)),
        3,
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine("gpu"),
        prevalidated_plan=plan,
        allow_short_sequence=True,
    )

    assert outcome.results == ["gpu:0"]
    assert outcome.execution_meta["actual_backend"] == "gpu"
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["frame_count_shortfall"] == 2
    assert outcome.execution_meta["partial_results_published"] is True
    assert "2枚少なく" in outcome.execution_meta["frame_count_warning"]

def test_cpu_retry_accepts_authorized_decoded_video_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        3,
        engine_factory=lambda *_args, **_kwargs: pytest.fail(
            "the delegated CPU retry should be used"
        ),
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine(
            "gpu", fail_at=0
        ),
        cpu_retry_runner=lambda: ["parallel-cpu:0", "parallel-cpu:1"],
        allow_short_sequence=True,
    )

    assert outcome.results == ["parallel-cpu:0", "parallel-cpu:1"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["cpu_fallback"] is True
    assert outcome.execution_meta["frame_count_shortfall"] == 1
    assert "最終フレーム番号" in outcome.execution_meta["frame_count_warning"]


def test_cpu_retry_accepts_video_prefix_short_by_more_than_one_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        4,
        engine_factory=lambda *_args, **_kwargs: pytest.fail(
            "the delegated CPU retry should be used"
        ),
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine(
            "gpu", fail_at=0
        ),
        cpu_retry_runner=lambda: ["parallel-cpu:0", "parallel-cpu:1"],
        allow_short_sequence=True,
    )

    assert outcome.results == ["parallel-cpu:0", "parallel-cpu:1"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["cpu_fallback"] is True
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["frame_count_shortfall"] == 2
    assert outcome.execution_meta["partial_results_published"] is True
    assert "2枚少なく" in outcome.execution_meta["frame_count_warning"]

def test_prevalidated_gpu_plan_avoids_a_second_live_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    reference = np.zeros((64, 64), dtype=np.uint8)
    plan = gpu_execution.GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=2,
        fused_threads=512,
        runtime_python="qualified-python",
    )
    monkeypatch.setattr(
        gpu_execution,
        "plan_gpu_execution",
        lambda *_args, **_kwargs: pytest.fail(
            "execute_frame_sequence repeated the live GPU probe"
        ),
    )
    engine = _FakeSequenceEngine("gpu")

    outcome = execute_frame_sequence(
        params,
        reference,
        None,
        lambda: iter((0, 1)),
        2,
        gpu_engine_factory=lambda *_args: engine,
        prevalidated_plan=plan,
    )

    assert outcome.results == ["gpu:0", "gpu:1"]
    assert outcome.execution_meta["actual_backend"] == "gpu"
    assert engine.closed is True


def test_real_batch_plan_reuses_the_successful_scheduling_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    probe_calls = []

    def available(_params):
        probe_calls.append(True)
        return GPUPreflightStatus(
            True,
            "ready",
            runtime_python="qualified-python",
        )

    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", available)
    monkeypatch.setattr(gpu_execution, "_static_gpu_status", lambda params: GPUPreflightStatus(True, "ready", runtime_python="qualified-python"))
    scheduling_plan = plan_gpu_execution(
        params,
        np.zeros((1, 1), dtype=np.uint8),
        None,
        1,
    )
    real_plan = plan_gpu_execution(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        37,
        prevalidated_gpu_plan=scheduling_plan,
    )

    assert probe_calls == [True]
    assert real_plan.backend == "gpu"
    assert real_plan.frame_count == 37
    assert real_plan.runtime_python == "qualified-python"


def test_missing_explicit_policy_defaults_to_cpu() -> None:
    params = DICParameters(use_gpu=True)
    assert get_mode(params) == "cpu"


def test_runtime_discovery_never_uses_project_local_copied_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path, _isolated_preflight_cache,
) -> None:
    # This boundary test must inspect the real discovery function, not its planning stub.
    monkeypatch.setattr(gpu_execution, "_runtime_candidates", _isolated_preflight_cache)
    project_root = tmp_path / "product"
    copied_python = (
        project_root / ".runtime" / "venv" / "Scripts" / "python.exe"
    )
    copied_python.parent.mkdir(parents=True)
    copied_python.write_bytes(b"copied environment")
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.delenv("SHINARI_GPU_RUNTIME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    candidates = gpu_execution._runtime_candidates(project_root)

    assert copied_python.resolve() not in candidates
    assert candidates == [
        (
            local_app_data
            / "SHINARI-2D"
            / "gpu"
            / "venv"
            / "Scripts"
            / "python.exe"
        ).resolve()
    ]


def test_loaded_project_cannot_select_executable_gpu_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    malicious_root = tmp_path / "untrusted"
    identity_source = (
        malicious_root
        / "src"
        / "gpu_worker"
        / "shinari_gpu_zncc"
        / "identity.py"
    )
    identity_source.parent.mkdir(parents=True)
    marker = tmp_path / "executed.txt"
    identity_source.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('bad')\n",
        encoding="utf-8",
    )
    settings = _gpu_settings("auto")
    settings["gpu_execution"]["project_root"] = str(malicious_root)
    params = DICParameters(extra=settings)

    resolved = gpu_execution._project_root(params)

    assert resolved == gpu_execution.Path(
        gpu_execution.__file__
    ).resolve().parents[2]
    assert resolved != malicious_root.resolve()
    assert not marker.exists()


def test_regular_src_package_precedes_namespace_search_path_candidate(
    tmp_path: Path,
) -> None:
    """Python selects the regular src package over this namespace candidate.

    The candidate has no src/__init__.py, so this checks package search order;
    it does not prove rejection of an already reachable foreign src.gpu.
    """
    attacker_root = tmp_path / "attacker"
    package_root = attacker_root / "src" / "gpu"
    package_root.mkdir(parents=True)
    marker = tmp_path / "foreign-provider-imported.txt"
    (package_root / "__init__.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path(os.environ['SHINARI_PROVIDER_MARKER']).write_text('bad')\n"
        "raise RuntimeError('foreign src.gpu imported')\n",
        encoding="utf-8",
    )
    code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(attacker_root)!r}); "
        "from src.core import gpu_execution; "
        "provider = gpu_execution._load_provider_class(); "
        "module = sys.modules[provider.__module__]; "
        "print(Path(module.__file__).resolve())"
    )
    environment = os.environ.copy()
    environment["SHINARI_PROVIDER_MARKER"] = str(marker)

    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    expected = (
        Path(__file__).resolve().parents[1] / "src" / "gpu" / "provider.py"
    ).resolve()
    assert Path(completed.stdout.strip().splitlines()[-1]) == expected
    assert not marker.exists()


@pytest.mark.parametrize(
    "module_name,is_package",
    [
        ("src.gpu", True),
        ("src.gpu.provider", False),
        ("src.gpu.worker_client", False),
        ("src.gpu.device_lock", False),
    ],
)
def test_provider_import_rejects_preloaded_noncanonical_modules(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module_name: str,
    is_package: bool,
) -> None:
    foreign_path = tmp_path.joinpath(*module_name.split("."))
    source = (
        foreign_path / "__init__.py"
        if is_package
        else foreign_path.with_suffix(".py")
    )
    source.parent.mkdir(parents=True, exist_ok=True)
    marker = tmp_path / "preloaded-foreign-provider-executed.txt"
    source.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('bad')\n",
        encoding="utf-8",
    )
    foreign = types.ModuleType(module_name)
    foreign.__file__ = str(source)
    if is_package:
        foreign.__path__ = [str(source.parent)]
    monkeypatch.setitem(sys.modules, module_name, foreign)

    with pytest.raises(ImportError, match="non-canonical GPU provider"):
        gpu_execution._load_provider_class()

    assert not marker.exists()


def test_auto_preflight_unavailable_plans_and_executes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(
            False, gpu_execution.gpu_reason_body("gpu_runtime_missing", {}), reason_key="gpu_runtime_missing"
        ),
    )
    reference = np.zeros((64, 64), dtype=np.uint8)
    plan = plan_gpu_execution(params, reference, None, 2)
    assert plan.backend == "cpu"
    assert plan.reason_code == "preflight_unavailable"

    factory_calls = 0

    def frames_factory():
        nonlocal factory_calls
        factory_calls += 1
        return iter((0, 1))

    outcome = execute_frame_sequence(
        params,
        reference,
        None,
        frames_factory,
        2,
        engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine("cpu"),
        gpu_engine_factory=lambda *_args: pytest.fail("GPU engine was created"),
    )
    assert outcome.results == ["cpu:0", "cpu:1"]
    assert factory_calls == 1
    assert outcome.execution_meta["cpu_fallback"] is False


@pytest.mark.parametrize(
    "cuda_available, expected_backend", [(False, "cpu"), (True, "gpu")]
)
def test_stubbed_capability_preflight_preserves_cpu_scheduler_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    cuda_available: bool,
    expected_backend: str,
) -> None:
    import src.core.parallel_batch as parallel_batch

    params = _qualified_params("auto")
    project_root = gpu_execution._project_root(params)
    runtime_python = tmp_path / "venv" / "Scripts" / "python.exe"
    runtime_python.parent.mkdir(parents=True)
    runtime_python.write_bytes(b"test runtime")
    expected_identity = gpu_execution._expected_runtime_identity(project_root)
    probe_calls = []

    class _ProbeProcess:
        def __init__(self, *_args, **_kwargs) -> None:
            probe_calls.append(True)
            self.returncode = 0

        def communicate(self, timeout=None):
            runtime_fingerprint = {
                "runtime_python": str(runtime_python),
                "python": "3.14.0",
                "device_name": "test GPU",
            }
            stdout = json.dumps({
                "identity": expected_identity,
                "capability": {
                    "available": cuda_available,
                    "reason_code": "ok" if cuda_available else "cuda_unavailable",
                },
                "runtime_fingerprint": runtime_fingerprint,
            }) + "\n"
            return stdout, ""

        def poll(self):
            return self.returncode

    monkeypatch.setattr(gpu_execution, "_load_provider_class", lambda: object)
    monkeypatch.setattr(
        gpu_execution,
        "_validate_product_qualification",
        lambda _root, **_kwargs: (True, ("", {})),
    )
    monkeypatch.setattr(
        gpu_execution, "_runtime_candidates", lambda _root: [runtime_python]
    )
    monkeypatch.setattr(
        gpu_execution,
        "_qualified_runtime_fingerprint",
        lambda: {
            "runtime_python": str(runtime_python),
            "python": "3.14.0",
            "device_name": "test GPU",
        },
    )
    monkeypatch.setattr(
        gpu_execution,
        "_runtime_probe_cache_key",
        lambda _python, _root: (str(runtime_python),),
    )
    monkeypatch.setattr(gpu_execution.subprocess, "Popen", _ProbeProcess)
    monkeypatch.setattr(parallel_batch.os, "cpu_count", lambda: 16)
    gpu_execution._PREFLIGHT_CACHE.clear()

    reference = np.zeros((64, 64), dtype=np.uint8)
    first = plan_gpu_execution(params, reference, None, 96)
    second = plan_gpu_execution(params, reference, None, 96)

    assert first.backend == second.backend == expected_backend
    assert probe_calls == ([True] if not cuda_available else [True, True])
    if not cuda_available:
        assert first.reason_code == "preflight_unavailable"
        assert should_use_parallel(
            params, 96, execution_backend=first.backend
        ) is True
    else:
        assert first.reason_code == "gpu_preflight_ready"
        assert should_use_parallel(
            params, 96, execution_backend=first.backend
        ) is False
    gpu_execution._PREFLIGHT_CACHE.clear()


def test_product_gpu_preflight_requires_current_source_qualification(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    params = _qualified_params("auto")
    qualification = tmp_path / "qualification.json"
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION", str(qualification))
    monkeypatch.setattr(
        gpu_execution,
        "_load_provider_class",
        lambda: pytest.fail("unqualified provider source was imported"),
    )
    monkeypatch.setattr(
        gpu_execution,
        "_probe_runtime_candidate",
        lambda *_args, **_kwargs: pytest.fail(
            "an unqualified product attempted to start a GPU runtime probe"
        ),
    )

    missing = gpu_execution.probe_gpu_runtime(params)
    assert missing.available is False
    # Candidate-file discovery precedes qualification; importing or starting the GPU does not.
    assert missing.reason_key == "qualification_missing"
    assert missing.reason == gpu_execution.gpu_reason_body("qualification_missing", {})

    project_root = gpu_execution._project_root(params)
    valid_payload = _qualification_payload(project_root)
    qualification.write_text(
        json.dumps(valid_payload), encoding="utf-8"
    )
    valid, reason = gpu_execution._validate_product_qualification(
        project_root
    )
    assert valid is True and reason == ("", {})

    valid_payload["product_integration_hash"] = "0" * 64
    qualification.write_text(
        json.dumps(valid_payload), encoding="utf-8"
    )
    stale, reason = gpu_execution._validate_product_qualification(
        project_root
    )
    assert stale is False and reason == ("qualification_mismatch", {})

    valid_payload = _qualification_payload(project_root, candidate=True)
    qualification.write_text(
        json.dumps(valid_payload), encoding="utf-8"
    )
    candidate, _reason = gpu_execution._validate_product_qualification(
        project_root
    )
    assert candidate is False
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_SELFTEST", "a" * 32)
    candidate, reason = gpu_execution._validate_product_qualification(
        project_root
    )
    assert candidate is True and reason == ("", {})


def test_stubbed_running_runtime_probe_can_be_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_state = {"terminated": False, "killed": False}

    class _HangingProbeProcess:
        def __init__(self, *_args, **_kwargs) -> None:
            self.returncode = None

        def communicate(self, timeout=None):
            if process_state["terminated"] or process_state["killed"]:
                self.returncode = -15
                return "", ""
            raise subprocess.TimeoutExpired("probe", timeout)

        def poll(self):
            return self.returncode

        def terminate(self) -> None:
            process_state["terminated"] = True

        def kill(self) -> None:
            process_state["killed"] = True

    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    monkeypatch.setattr(
        gpu_execution.subprocess,
        "Popen",
        _HangingProbeProcess,
    )

    with pytest.raises(GPUExecutionCancelledError, match="中止"):
        gpu_execution._collect_runtime_probe_payload(
            Path(sys.executable),
            Path(__file__).resolve().parents[1],
            timeout_s=20.0,
            is_cancelled=cancelled,
        )

    assert process_state["terminated"] is True
    assert process_state["killed"] is False


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_startup_timeout_never_starts_a_cpu_sequence(monkeypatch, mode):
    params = _qualified_params(mode)
    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", lambda *_a, **_k:
        GPUPreflightStatus(False, "timeout", reason_key="gpu_probe_timeout"))
    def forbidden(*_a, **_k):
        pytest.fail("A startup timeout must not create an engine or consume frames")
    with pytest.raises(GPUExecutionError) as caught:
        execute_frame_sequence(params, np.zeros((64, 64), dtype=np.uint8), None,
                               forbidden, 1000, engine_factory=forbidden,
                               gpu_engine_factory=forbidden)
    assert caught.value.execution_meta["plan_reason_key"] == "gpu_probe_timeout"
    assert "CPUを明示" in str(caught.value)
    if mode == "required":
        assert isinstance(caught.value, GPURequiredUnavailableError)


def test_startup_timeout_allows_immediate_fresh_probe(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    runtime = Path(sys.executable)
    key = ("retry-timeout",)
    fingerprint = {"device_name": "test GPU"}
    calls = []
    monkeypatch.setattr(gpu_execution, "_runtime_probe_cache_key", lambda *_a: key)
    monkeypatch.setattr(gpu_execution, "_qualified_runtime_fingerprint", lambda: fingerprint)
    def probe(*_a, **_k):
        calls.append(1)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("probe", 120)
        return {"runtime_fingerprint": fingerprint}
    monkeypatch.setattr(gpu_execution, "_collect_runtime_probe_payload", probe)
    first = gpu_execution._probe_runtime_candidate(runtime, root)
    assert first.reason_key == "gpu_probe_timeout"
    assert key not in gpu_execution._PREFLIGHT_CACHE
    second = gpu_execution._probe_runtime_candidate(runtime, root)
    assert second.available and len(calls) == 2


@pytest.mark.parametrize("finish_after, succeeds", [(30.0, True), (130.0, False)])
def test_startup_wait_accepts_slow_gpu_but_remains_bounded(monkeypatch, finish_after, succeeds):
    clock = [0.0]
    root = Path(__file__).resolve().parents[1]
    payload = {"identity": {"test": "identity"}, "capability": {"available": True},
               "runtime_fingerprint": {"device_name": "test GPU"}}
    monkeypatch.setattr(gpu_execution, "_expected_runtime_identity", lambda _root: payload["identity"])
    monkeypatch.setattr(gpu_execution.time, "monotonic", lambda: clock[0])
    class Probe:
        returncode = None
        terminated = False
        def communicate(self, timeout):
            if self.terminated:
                return "", ""
            assert 0 < timeout <= 0.1
            clock[0] += timeout
            if clock[0] >= finish_after:
                self.returncode = 0
                return json.dumps(payload), ""
            raise subprocess.TimeoutExpired("probe", timeout)
        def poll(self): return self.returncode
        def terminate(self):
            self.terminated = True
            self.returncode = -15
        def kill(self): pytest.fail("cooperative termination should suffice")
    process = Probe()
    monkeypatch.setattr(gpu_execution.subprocess, "Popen", lambda *_a, **_k: process)
    if succeeds:
        assert gpu_execution._collect_runtime_probe_payload(Path(sys.executable), root) == payload
        assert 30 <= clock[0] < 31 and not process.terminated
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            gpu_execution._collect_runtime_probe_payload(Path(sys.executable), root)
        assert 120 <= clock[0] < 121 and process.terminated


@pytest.mark.parametrize(
    "damage",
    [
        "missing_cases_field",
        "missing_matrix_case",
        "invalid_case_hash",
        "missing_soak_case",
        "unexpected_case_replaces_matrix_case",
        "invalid_session_hash",
        "candidate_token_on_final",
        "invalid_start_time",
        "incomplete_runtime_fingerprint",
        "inconsistent_runtime_gpu_identity",
    ],
)
def test_incomplete_final_qualification_manifest_is_rejected(
    damage: str,
) -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    if damage == "missing_cases_field":
        payload.pop("cases")
    elif damage == "missing_matrix_case":
        payload["cases"].pop("C01")
    elif damage == "invalid_case_hash":
        payload["cases"]["C01"]["sha256"] = "0" * 63
    elif damage == "missing_soak_case":
        payload["cases"].pop("L-icgn")
    elif damage == "unexpected_case_replaces_matrix_case":
        payload["cases"]["unexpected"] = payload["cases"].pop("C02")
    elif damage == "invalid_session_hash":
        payload["qualification_session_sha256"] = "not-a-hash"
    elif damage == "candidate_token_on_final":
        payload["candidate_token"] = "a" * 32
    elif damage == "invalid_start_time":
        payload["qualification_started_at_ns"] = 0
    elif damage == "incomplete_runtime_fingerprint":
        payload["runtime_fingerprint"].pop("cupy")
    elif damage == "inconsistent_runtime_gpu_identity":
        payload["runtime_fingerprint"]["gpu_physical_identity"] = (
            "gpu-ffeeddccbbaa99887766554433221100"
        )
    else:  # pragma: no cover - parametrization is exhaustive
        raise AssertionError(damage)

    valid, _reason = gpu_execution._validate_product_qualification(
        project_root, payload=payload
    )

    assert valid is False


@pytest.mark.parametrize(
    "damage",
    [
        "invalid_token",
        "missing_matrix_case",
        "premature_case_evidence",
        "session_hash_on_candidate",
    ],
)
def test_incomplete_candidate_qualification_manifest_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root, candidate=True)
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION_SELFTEST", "a" * 32)
    if damage == "invalid_token":
        payload["candidate_token"] = "a" * 31
    elif damage == "missing_matrix_case":
        payload.pop("cases")
    elif damage == "premature_case_evidence":
        payload["cases"]["C01"] = {"sha256": "a" * 64, "passed": True}
    elif damage == "session_hash_on_candidate":
        payload["qualification_session_sha256"] = "f" * 64
    else:  # pragma: no cover - parametrization is exhaustive
        raise AssertionError(damage)

    valid, _reason = gpu_execution._validate_product_qualification(
        project_root, payload=payload
    )

    assert valid is False


def test_product_update_after_import_requires_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    monkeypatch.setattr(
        gpu_execution, "_LOADED_PRODUCT_INTEGRATION_HASH", "0" * 64
    )

    valid, reason = gpu_execution._validate_product_qualification(
        project_root, payload=payload
    )

    assert valid is False
    assert reason == ("product_updated_restart", {})


def test_missing_gpu_bundle_hash_invalidates_qualification_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    monkeypatch.setattr(
        gpu_execution,
        "_product_integration_hash",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            FileNotFoundError("GPU runtime is incomplete")
        ),
    )

    assert gpu_execution._capture_product_integration_hash() is None

    monkeypatch.setattr(
        gpu_execution, "_LOADED_PRODUCT_INTEGRATION_HASH", None
    )
    valid, reason = gpu_execution._validate_product_qualification(
        project_root, payload=payload
    )
    assert valid is False
    assert reason == ("gpu_program_incomplete", {})


@pytest.mark.parametrize(
    "module_name,relative_path",
    [
        ("src.gui.app_window", "src/gui/app_window.py"),
        ("src.gui.batch_panel", "src/gui/batch_panel.py"),
    ],
)
def test_gui_entrypoints_capture_gpu_source_with_core_import(
    module_name: str,
    relative_path: str,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    tree = ast.parse(
        (repo_root / relative_path).read_text(encoding="utf-8")
    )
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "src.core"
        and any(alias.name == "gpu_execution" for alias in node.names)
        for node in tree.body
    )
    code = (
        "import importlib, sys; "
        "import src.core.dic_engine; "
        "assert 'src.core.gpu_execution' not in sys.modules; "
        f"importlib.import_module({module_name!r}); "
        "assert 'src.core.gpu_execution' in sys.modules; "
        "from src.core import gpu_execution; "
        "assert gpu_execution._LOADED_PRODUCT_INTEGRATION_HASH"
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=repo_root,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_runtime_fingerprint_accepts_explicit_pci_identity_fallback() -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    runtime = payload["runtime_fingerprint"]
    runtime["gpu_uuid"] = ""
    runtime["gpu_identity_kind"] = "pci_bus_id"
    runtime["gpu_physical_identity"] = runtime["gpu_pci_bus_id"]

    assert gpu_execution._validate_qualification_manifest_shape(
        payload
    ) == "final"


@pytest.mark.parametrize("schema_version", [3.0, "final", True])
def test_qualification_schema_version_must_be_the_integer(
    schema_version: object,
) -> None:
    project_root = gpu_execution._project_root(_qualified_params("required"))
    payload = _qualification_payload(project_root)
    payload["schema_version"] = schema_version

    with pytest.raises(ValueError, match="schema is invalid"):
        gpu_execution._validate_qualification_manifest_shape(payload)


def test_stubbed_runtime_fingerprint_mismatch_rejects_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    runtime_python = tmp_path / "venv" / "Scripts" / "python.exe"
    runtime_python.parent.mkdir(parents=True)
    runtime_python.write_bytes(b"runtime")
    project_root = gpu_execution._project_root(_qualified_params("required"))
    monkeypatch.setattr(
        gpu_execution,
        "_runtime_probe_cache_key",
        lambda _python, _root: ("fingerprint-change",),
    )
    monkeypatch.setattr(
        gpu_execution,
        "_collect_runtime_probe_payload",
        lambda _python, _root, **_kwargs: {
            "runtime_fingerprint": {"device_name": "replacement GPU"},
        },
    )
    monkeypatch.setattr(
        gpu_execution,
        "_qualified_runtime_fingerprint",
        lambda: {"device_name": "qualified GPU"},
    )
    gpu_execution._PREFLIGHT_CACHE.clear()

    status = gpu_execution._probe_runtime_candidate(
        runtime_python, project_root
    )

    assert status.available is False
    assert status.reason_key == "gpu_environment_changed"
    assert status.reason == gpu_execution.gpu_reason_body("gpu_environment_changed", {})
    gpu_execution._PREFLIGHT_CACHE.clear()


def test_runtime_identity_is_read_without_executing_worker_source(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "product"
    package_root = (
        project_root / "src" / "gpu_worker" / "shinari_gpu_zncc"
    )
    package_root.mkdir(parents=True)
    marker = tmp_path / "must_not_exist.txt"
    (package_root / "identity.py").write_text(
        "\n".join((
            "from pathlib import Path",
            f"Path({str(marker)!r}).write_text('executed')",
            "IDENTITY_SCHEMA_VERSION = 1",
            "PACKAGE_ID = 'test-package'",
            "PACKAGE_VERSION = '1.2.3'",
            "BUILD_ID = 'test-build'",
            "QUALIFICATION_ID = 'test-qualification'",
        )) + "\n",
        encoding="utf-8",
    )
    (package_root / "worker.py").write_text("VALUE = 1\n", encoding="utf-8")

    identity = gpu_execution._expected_runtime_identity(project_root)

    assert identity["package"] == "test-package"
    assert len(identity["source_hash"]) == 64
    assert not marker.exists()


def test_gpu_engine_revalidates_and_binds_runtime_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("required")
    expected = _qualification_runtime_fingerprint()
    captured: dict = {}
    validations: list[Path] = []

    class _Provider:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        gpu_execution,
        "_qualified_product_snapshot",
        lambda root, params=None: (
            validations.append(root) or _qualification_payload(root),
            ("", {}),
        ),
    )
    monkeypatch.setattr(gpu_execution, "_load_provider_class", lambda: _Provider)
    monkeypatch.setattr(
        gpu_execution,
        "DICEngine",
        lambda *_args, **kwargs: SimpleNamespace(provider=kwargs["zncc_provider"]),
    )

    cancelled = lambda: False
    engine = gpu_execution.create_gpu_engine(
        params,
        6,
        is_cancelled=cancelled,
    )

    assert validations == [gpu_execution._project_root(params)]
    assert captured["expected_runtime_fingerprint"] == expected
    assert captured["cancellation_check"] is cancelled
    assert engine.provider is not None


def test_gpu_factory_receives_sequence_cancellation_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("required")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params, **_kwargs: GPUPreflightStatus(
            True,
            "ready",
            runtime_python="fake-python",
        ),
    )
    captured = {}
    cancelled = lambda: False

    def gpu_factory(_params, _frame_count, *, is_cancelled):
        captured["callback"] = is_cancelled
        return _FakeSequenceEngine("gpu")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0,)),
        1,
        is_cancelled=cancelled,
        gpu_engine_factory=gpu_factory,
    )

    assert outcome.results == ["gpu:0"]
    assert captured["callback"] is cancelled


def test_auto_small_workload_stays_on_cpu_without_probing_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    params.extra["gpu_execution"].pop("auto_min_point_frames")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: pytest.fail("small Auto workload probed the GPU"),
    )

    plan = plan_gpu_execution(
        params,
        np.zeros((256, 256), dtype=np.uint8),
        None,
        6,
    )

    assert plan.backend == "cpu"
    assert plan.reason_code == "auto_small_workload"


def test_explicit_cpu_mode_does_not_rehash_or_import_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("cpu")
    monkeypatch.setattr(
        gpu_execution, "_LOADED_PRODUCT_INTEGRATION_HASH", None
    )
    monkeypatch.setattr(
        gpu_execution,
        "_product_integration_hash",
        lambda *_args, **_kwargs: pytest.fail("CPU mode rehashed GPU source"),
    )
    monkeypatch.setattr(
        gpu_execution,
        "_load_provider_class",
        lambda: pytest.fail("CPU mode imported the GPU provider"),
    )
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: pytest.fail("CPU mode probed the GPU runtime"),
    )

    plan = plan_gpu_execution(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        6,
    )

    assert plan.backend == "cpu"
    assert plan.reason_code == "cpu_requested"
    assert get_mode(params) == "cpu"


def test_required_preflight_failure_does_not_create_cpu_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("required")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(False, gpu_execution.gpu_reason_body("gpu_runtime_missing", {}), reason_key="gpu_runtime_missing"),
    )
    created = []

    with pytest.raises(GPURequiredUnavailableError, match="GPU必須"):
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            1,
            engine_factory=lambda *_args, **_kwargs: created.append("cpu"),
        )
    assert created == []


def test_auto_mid_sequence_failure_discards_gpu_results_and_restarts_frame_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(
            True,
            "ready",
            runtime_python="fake-python",
        ),
    )
    frame_factory_calls = 0
    yielded = []

    def frames_factory():
        nonlocal frame_factory_calls
        attempt = frame_factory_calls
        frame_factory_calls += 1

        def _frames():
            for index in range(3):
                yielded.append((attempt, index))
                yield index

        return _frames()

    gpu_engine = _FakeSequenceEngine("gpu", fail_at=1)
    cpu_engines = []

    def cpu_factory(*_args, **_kwargs):
        engine = _FakeSequenceEngine("cpu")
        cpu_engines.append(engine)
        return engine

    progress = []
    phases = []
    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        frames_factory,
        3,
        progress_cb=lambda done, total: progress.append((done, total)),
        phase_cb=phases.append,
        engine_factory=cpu_factory,
        gpu_engine_factory=lambda *_args: gpu_engine,
    )

    assert outcome.results == ["cpu:0", "cpu:1", "cpu:2"]
    assert all(not value.startswith("gpu:") for value in outcome.results)
    assert frame_factory_calls == 2
    assert yielded == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    assert len(cpu_engines) == 1
    assert cpu_engines[0].reference_calls == 1
    assert gpu_engine.closed and cpu_engines[0].closed
    assert progress == [(0, 3), (1, 3), (0, 3), (1, 3), (2, 3), (3, 3)]
    assert phases == ["GPU結果を破棄し、CPUで先頭から再実行中です…"]
    assert outcome.execution_meta["cpu_fallback"] is True
    assert outcome.execution_meta["discarded_gpu_frames"] == 1
    assert outcome.execution_meta["partial_results_published"] is False
    assert outcome.execution_meta["actual_backend"] == "cpu"


@pytest.mark.parametrize("frames,allow_short_sequence,discarded", [
    ((0,), False, 1), ((), True, 0),
])
def test_auto_frame_count_mismatch_is_a_data_error_without_cpu_rerun(
    monkeypatch: pytest.MonkeyPatch, frames, allow_short_sequence, discarded,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(
            True, "ready", runtime_python="fake-python"
        ),
    )
    frame_factory_calls = 0

    def frames_factory():
        nonlocal frame_factory_calls
        frame_factory_calls += 1
        return iter(frames)

    gpu_engine = _FakeSequenceEngine("gpu")

    with pytest.raises(GPUSequenceDataError) as captured:
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            frames_factory,
            3,
            engine_factory=lambda *_args, **_kwargs: pytest.fail(
                "a data-integrity mismatch started a frame-zero CPU rerun"
            ),
            gpu_engine_factory=lambda *_args: gpu_engine,
            allow_short_sequence=allow_short_sequence,
        )

    assert "解析画像の数が予定と一致しない" in str(captured.value)
    assert frame_factory_calls == 1
    assert gpu_engine.closed is True
    metadata = captured.value.execution_meta
    assert metadata["actual_backend"] == "gpu"
    assert metadata["cpu_fallback"] is False
    assert metadata["discarded_gpu_frames"] == discarded
    assert metadata["data_failure_type"] == "GPUSequenceDataError"
    assert "gpu_failure_type" not in metadata
    assert "fallback_reason" not in metadata
    assert metadata["fallback_reason_key"] == ""
    assert metadata["fallback_reason_detail"] == {}


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_completed_gpu_results_survive_cleanup_only_failure(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    params = _qualified_params(mode)
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(
            True,
            "ready",
            runtime_python="fake-python",
        ),
    )
    gpu_engine = _CloseFailingSequenceEngine("gpu")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        engine_factory=lambda *_args, **_kwargs: pytest.fail(
            "a cleanup-only failure triggered a CPU retry"
        ),
        gpu_engine_factory=lambda *_args: gpu_engine,
    )

    assert outcome.results == ["gpu:0", "gpu:1"]
    assert gpu_engine.closed is True
    assert outcome.execution_meta["actual_backend"] == "gpu"
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["cpu_fallback"] is False
    assert outcome.execution_meta["discarded_gpu_frames"] == 0
    assert outcome.execution_meta["gpu_cleanup_failure_type"] == "RuntimeError"
    assert "正常に確定" in outcome.execution_meta["cleanup_warning"]


def test_gpu_failure_resets_progress_before_an_already_pending_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(
            True, "ready", runtime_python="fake-python"
        ),
    )
    cancelled = False
    progress = []

    class _FailAndCancelEngine(_FakeSequenceEngine):
        def process_frame(self, frame):
            nonlocal cancelled
            if frame == 1:
                cancelled = True
                raise RuntimeError("injected GPU failure")
            return super().process_frame(frame)

    with pytest.raises(GPUExecutionCancelledError, match="中止"):
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0, 1, 2)),
            3,
            is_cancelled=lambda: cancelled,
            progress_cb=lambda done, total: progress.append((done, total)),
            engine_factory=lambda *_args, **_kwargs: pytest.fail(
                "a pending stop constructed the CPU retry engine"
            ),
            gpu_engine_factory=lambda *_args: _FailAndCancelEngine("gpu"),
        )

    assert progress == [(0, 3), (1, 3), (0, 3)]


def test_auto_gpu_and_cpu_retry_failure_preserves_device_outcome_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )

    with pytest.raises(GPUExecutionError, match="CPU再実行") as captured:
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            1,
            engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine(
                "cpu", fail_at=0,
            ),
            gpu_engine_factory=lambda *_args: _FakeSequenceEngine(
                "gpu", fail_at=0,
            ),
        )

    metadata = captured.value.execution_meta
    assert metadata["cpu_fallback"] is True
    assert metadata["gpu_failure_type"] == "RuntimeError"
    assert metadata["cpu_failure_type"] == "RuntimeError"
    assert metadata["completed"] is False


def test_auto_gpu_failure_can_delegate_cpu_retry_to_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )
    scheduler_calls = []

    def cpu_retry_runner():
        scheduler_calls.append(True)
        return ["parallel-cpu:0", "parallel-cpu:1"]

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        engine_factory=lambda *_args, **_kwargs: pytest.fail(
            "sequential CPU engine was created"
        ),
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine(
            "gpu", fail_at=0,
        ),
        cpu_retry_runner=cpu_retry_runner,
    )

    assert scheduler_calls == [True]
    assert outcome.results == ["parallel-cpu:0", "parallel-cpu:1"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["cpu_fallback"] is True


def test_gpu_failure_before_first_result_reports_cpu_switch_without_discard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )
    phases = []

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        phase_cb=phases.append,
        engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine("cpu"),
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine("gpu", fail_at=0),
    )

    assert outcome.results == ["cpu:0", "cpu:1"]
    assert outcome.execution_meta["discarded_gpu_frames"] == 0
    assert outcome.execution_meta["fallback_reason_key"] == "gpu_start_failed"
    assert outcome.execution_meta["fallback_reason"] == gpu_execution.gpu_reason_text("gpu_start_failed", {})
    assert "破棄" not in outcome.execution_meta["fallback_reason"]
    assert phases == ["GPUを利用できなかったため、CPUで解析を開始します…"]


def test_parallel_cpu_retry_failure_falls_back_to_sequential_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )
    phases = []

    def broken_parallel_retry():
        raise OSError("process pool unavailable")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        phase_cb=phases.append,
        engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine("cpu"),
        gpu_engine_factory=lambda *_args: _FakeSequenceEngine("gpu", fail_at=0),
        cpu_retry_runner=broken_parallel_retry,
    )

    assert outcome.results == ["cpu:0", "cpu:1"]
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert outcome.execution_meta["cpu_parallel_retry_failure_type"] == "OSError"
    assert phases == [
        "GPUを利用できなかったため、CPUで解析を開始します…",
        "CPUの並列実行を開始できなかったため、逐次実行へ切り替えます…",
    ]


def test_auto_retry_releases_discarded_gpu_results_before_cpu_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the tracked discarded result is released before CPU creation."""

    params = _qualified_params("auto")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )
    gpu_result_refs = []

    class _TrackedResult:
        pass

    class _TrackedFailingEngine(_FakeSequenceEngine):
        def process_frame(self, frame):
            if self.process_calls == 1:
                self.process_calls += 1
                raise RuntimeError("injected late GPU failure")
            self.process_calls += 1
            value = _TrackedResult()
            gpu_result_refs.append(weakref.ref(value))
            return value

    def cpu_factory(*_args, **_kwargs):
        gc.collect()
        assert gpu_result_refs and gpu_result_refs[0]() is None
        return _FakeSequenceEngine("cpu")

    outcome = execute_frame_sequence(
        params,
        np.zeros((64, 64), dtype=np.uint8),
        None,
        lambda: iter((0, 1)),
        2,
        engine_factory=cpu_factory,
        gpu_engine_factory=lambda *_args: _TrackedFailingEngine("gpu"),
    )

    assert outcome.results == ["cpu:0", "cpu:1"]
    assert outcome.execution_meta["discarded_gpu_frames"] == 1


def test_cancellation_during_final_frame_never_returns_completed_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("cpu")
    cancelled = False

    class _CancellingEngine(_FakeSequenceEngine):
        def process_frame(self, frame):
            nonlocal cancelled
            value = super().process_frame(frame)
            cancelled = True
            return value

    with pytest.raises(GPUExecutionCancelledError, match="中止"):
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            1,
            is_cancelled=lambda: cancelled,
            engine_factory=lambda *_args, **_kwargs: _CancellingEngine("cpu"),
            gpu_engine_factory=lambda *_args: pytest.fail(
                "GPU engine was created"
            ),
        )


def test_cancellation_after_planning_never_constructs_an_engine() -> None:
    params = _qualified_params("cpu")

    with pytest.raises(GPUExecutionCancelledError, match="中止"):
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            1,
            is_cancelled=lambda: True,
            engine_factory=lambda *_args, **_kwargs: pytest.fail(
                "a cancelled attempt constructed the CPU engine"
            ),
            gpu_engine_factory=lambda *_args, **_kwargs: pytest.fail(
                "a cancelled attempt constructed the GPU engine"
            ),
        )


def test_required_runtime_failure_never_runs_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _qualified_params("required")
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )
    cpu_created = []

    with pytest.raises(GPUExecutionError, match="GPU必須") as captured:
        execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0, 1)),
            2,
            engine_factory=lambda *_args, **_kwargs: cpu_created.append(True),
            gpu_engine_factory=lambda *_args: _FakeSequenceEngine(
                "gpu", fail_at=0
            ),
        )
    assert cpu_created == []
    assert isinstance(captured.value.__cause__, RuntimeError)


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_runtime_identity_mismatch_has_setup_guidance_and_policy(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    params = _qualified_params(mode)
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda _params: GPUPreflightStatus(True, "ready"),
    )

    class _MismatchedEngine(_FakeSequenceEngine):
        def set_reference_image(self, reference, roi=None) -> None:
            raise GPUWorkerRuntimeMismatchError("stale worker")

    cpu_created = []
    if mode == "required":
        with pytest.raises(GPUExecutionError, match="setup.bat") as captured:
            execute_frame_sequence(
                params,
                np.zeros((64, 64), dtype=np.uint8),
                None,
                lambda: iter((0,)),
                1,
                engine_factory=lambda *_args, **_kwargs: cpu_created.append(True),
                gpu_engine_factory=lambda *_args: _MismatchedEngine("gpu"),
            )
        assert captured.value.execution_meta["gpu_failure_type"] == (
            "GPUWorkerRuntimeMismatchError"
        )
        assert cpu_created == []
    else:
        outcome = execute_frame_sequence(
            params,
            np.zeros((64, 64), dtype=np.uint8),
            None,
            lambda: iter((0,)),
            1,
            engine_factory=lambda *_args, **_kwargs: _FakeSequenceEngine("cpu"),
            gpu_engine_factory=lambda *_args: _MismatchedEngine("gpu"),
        )
        assert outcome.results == ["cpu:0"]
        assert outcome.execution_meta["cpu_fallback"] is True
        assert outcome.execution_meta["fallback_reason_key"] == "gpu_runtime_mismatch"
        assert outcome.execution_meta["fallback_reason"] == gpu_execution.gpu_reason_text("gpu_runtime_mismatch", {})


class _ProviderFailure(RuntimeError):
    pass


class _FailingProvider:
    def __init__(self, failure: Exception) -> None:
        self.failure = failure
        self.initialized = False
        self.closed = False

    def initialize(self, reference_image, subset_centers, params) -> None:
        self.initialized = True

    def match(self, current_image, *, subpixel_method):
        raise self.failure

    @property
    def execution_record(self):
        return {"provider": "fake"}

    def close(self) -> None:
        self.closed = True


class _ZeroDisplacementProvider:
    def __init__(self) -> None:
        self.centers = None
        self.closed = False

    def initialize(self, reference_image, subset_centers, params) -> None:
        self.centers = np.asarray(subset_centers).copy()

    def match(self, current_image, *, subpixel_method):
        assert self.centers is not None
        return (
            (index, 0.0, 0.0, float(x), float(y), 1.0)
            for index, (x, y) in enumerate(self.centers)
        )

    @property
    def execution_record(self):
        return {"provider": "zero"}

    def close(self) -> None:
        self.closed = True


def test_explicit_provider_supplies_complete_match_tuple_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=20,
        search_range=12,
        subpixel_method="parabola",
    )
    provider = _ZeroDisplacementProvider()
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_pool",
        lambda *_args: pytest.fail("explicit provider created a CPU point pool"),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_tplmatch_one",
        lambda *_args, **_kwargs: pytest.fail("CPU point matching was called"),
    )
    reference = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)
    engine = DICEngine(params, zncc_provider=provider)
    try:
        # Keep complete search responses inside the image; edge-centred points
        # can place the zero-displacement peak on a clipped response boundary.
        engine.set_reference_image(reference, roi=(20, 20, 56, 56))
        result = engine.process_frame(reference)
        assert np.allclose(result.u, 0.0)
        assert np.allclose(result.v, 0.0)
        assert np.allclose(result.correlation, 1.0)
        assert engine.execution_record == {"provider": "zero"}
    finally:
        engine.close()
    assert provider.closed


class _ListRowsProvider(_ZeroDisplacementProvider):
    """Return the rows as a list of lists; ``short_last_row`` makes it ragged."""

    def __init__(self, *, short_last_row: bool) -> None:
        super().__init__()
        self.short_last_row = short_last_row

    def match_rows(self, current_image, *, subpixel_method):
        rows = [list(row) for row in self.match(
            current_image, subpixel_method=subpixel_method
        )]
        if self.short_last_row:
            rows[-1] = rows[-1][:5]
        return rows


def test_explicit_provider_rows_of_unequal_length_raise_the_format_error() -> None:
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=20,
        search_range=12,
        subpixel_method="parabola",
    )
    reference = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)

    def run(provider):
        engine = DICEngine(params, zncc_provider=provider)
        try:
            engine.set_reference_image(reference, roi=(20, 20, 56, 56))
            return engine.process_frame(reference)
        finally:
            engine.close()

    complete = run(_ListRowsProvider(short_last_row=False))
    assert np.allclose(complete.u, 0.0) and np.allclose(complete.correlation, 1.0)

    provider = _ListRowsProvider(short_last_row=True)
    with pytest.raises(RuntimeError) as captured:
        run(provider)
    assert str(captured.value) == (
        "GPU照合結果の形式が不正です（各点は6要素が必要です）。"
    )
    assert provider.closed


def test_explicit_provider_exception_is_not_hidden_by_cpu_fallback() -> None:
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=20,
        search_range=12,
        subpixel_method="parabola",
    )
    failure = _ProviderFailure("provider boom")
    provider = _FailingProvider(failure)
    engine = DICEngine(params, zncc_provider=provider)
    reference = np.arange(96 * 96, dtype=np.uint8).reshape(96, 96)
    try:
        engine.set_reference_image(reference)
        with pytest.raises(_ProviderFailure) as captured:
            engine.process_frame(reference)
        assert captured.value is failure
    finally:
        engine.close()
    assert provider.initialized and provider.closed


@pytest.mark.parametrize("frame_count", [96, 500])
def test_gpu_plan_suppresses_frame_process_pool(
    monkeypatch: pytest.MonkeyPatch,
    frame_count: int,
) -> None:
    import src.core.parallel_batch as parallel_batch

    monkeypatch.setattr(parallel_batch.os, "cpu_count", lambda: 16)
    params = DICParameters(update_reference=False, adaptive_reference=False)
    assert should_use_parallel(
        params,
        frame_count,
        execution_backend="gpu",
    ) is False
    assert should_use_parallel(
        params,
        frame_count,
        execution_backend="cpu",
    ) is True


def test_cpu_pool_worker_builds_plain_cpu_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.core.parallel_batch as parallel_batch

    captured = {}

    class _WorkerEngine:
        def __init__(self, params, **kwargs):
            captured["kwargs"] = kwargs

        def set_reference_image(self, ref, roi):
            captured["reference_set"] = True

    monkeypatch.setattr(parallel_batch, "DICEngine", _WorkerEngine)
    params = _qualified_params("auto")
    parallel_batch._init_worker(
        np.zeros((64, 64), dtype=np.uint8),
        None,
        params,
    )
    assert captured["kwargs"] == {}
    assert captured["reference_set"] is True

    captured.clear()
    parallel_batch._init_worker(
        np.zeros((64, 64), dtype=np.uint8),
        None,
        DICParameters(),
    )
    assert captured["kwargs"] == {}
    assert captured["reference_set"] is True


def test_completed_cpu_results_survive_cleanup_failure():
    params = _qualified_params("cpu")

    class ClosingFailure(_FakeSequenceEngine):
        def __init__(self):
            super().__init__("cpu")
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            raise OSError("cleanup failed")

    engine = ClosingFailure()
    outcome = execute_frame_sequence(
        params, np.zeros((64, 64), dtype=np.uint8), None,
        lambda: iter((0, 1)), 2, engine_factory=lambda *_args: engine,
    )
    assert len(outcome.results) == 2
    assert outcome.execution_meta["completed"] is True
    assert outcome.execution_meta["cpu_cleanup_failure_type"] == "OSError"
    assert engine.close_calls == 1



@pytest.mark.parametrize("route", ["cpu", "gpu", "auto", "auto_retry_failed"])
def test_prepared_motion_follows_target_order_on_every_execution_attempt(
    monkeypatch, route,
):
    from src.core.global_motion import GlobalMotionEstimate

    mode = "cpu" if route == "cpu" else "required" if route == "gpu" else "auto"
    params = _qualified_params(mode, global_motion_comp=True, adaptive_reference=True)
    prepared = [GlobalMotionEstimate(
        np.array([[1., 0., value], [0., 1., -value]]), accepted=index != 1,
    ) for index, value in enumerate((120., 240., 360.))]
    calls = {"cpu": [], "gpu": []}
    retry_calls = []
    plan = gpu_execution.GPUExecutionPlan(
        requested_mode=mode, backend="cpu" if route == "cpu" else "gpu",
        reason="stub plan", reason_code="cpu_requested" if route == "cpu" else "gpu_preflight_ready",
        frame_count=3, fused_threads=512, runtime_python="stub-python",
    )
    monkeypatch.setattr(gpu_execution, "plan_gpu_execution", lambda *_a, **_k: plan)

    class MotionEngine(_FakeSequenceEngine):
        def process_frame(self, frame, *, global_motion_transform=None):
            calls[self.label].append((int(frame), global_motion_transform))
            return super().process_frame(frame)

    gpu_engine = MotionEngine("gpu", fail_at=1 if mode == "auto" else None)
    cpu_engine = MotionEngine("cpu")

    def failed_dedicated_retry():
        retry_calls.append("started")
        yield "discard this incomplete CPU attempt"
        raise RuntimeError("injected CPU retry failure after one result")

    outcome = execute_frame_sequence(
        params, np.zeros((64, 64), np.uint8), None,
        lambda: iter((60, 120, 180)), 3,
        engine_factory=lambda *_a, **_k: cpu_engine,
        gpu_engine_factory=lambda *_a, **_k: gpu_engine,
        cpu_retry_runner=failed_dedicated_retry if route == "auto_retry_failed" else None,
        prepared_global_motion=prepared,
    )

    final_backend = "gpu" if route == "gpu" else "cpu"
    assert outcome.results == [f"{final_backend}:{value}" for value in (60, 120, 180)]
    assert outcome.execution_meta["actual_backend"] == final_backend
    expected = {"cpu": 3 if final_backend == "cpu" else 0,
                "gpu": 0 if route == "cpu" else 3 if route == "gpu" else 2}
    for backend, count in expected.items():
        assert [value for value, _ in calls[backend]] == [60, 120, 180][:count]
        for index, (_, actual) in enumerate(calls[backend]):
            assert actual is prepared[index]
            assert actual.accepted is (index != 1)
    assert retry_calls == (["started"] if route == "auto_retry_failed" else [])
    if mode == "auto":
        assert outcome.execution_meta["cpu_fallback"] is True
        assert outcome.execution_meta["discarded_gpu_frames"] == 1
        assert gpu_engine.closed and cpu_engine.closed
