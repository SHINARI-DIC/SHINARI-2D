"""Isolated regressions for optional GPU setup, detection and CPU fallback.

Installation and hardware operations use stubs. These tests do not establish
that a real GPU is usable or that its numerical results match the CPU.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from src.gpu_worker.shinari_gpu_zncc.capability import probe_cuda


REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_TOOLS = REPO_ROOT / "scripts" / "gpu_qualification"


def _run_setup_functions(tmp_path, body, environment=None):
    """Load definitions only; no installation, user Desktop or GPU access."""
    powershell = shutil.which("powershell.exe")
    if os.name != "nt" or powershell is None:
        pytest.skip("requires Windows PowerShell")
    harness = tmp_path / "setup-functions.ps1"
    harness.write_text(
        r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$tokens = $null; $parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:SHINARI_SETUP_PATH, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) { throw 'setup.ps1 parse failed' }
foreach ($definition in $ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $false)) {
    Invoke-Expression $definition.Extent.Text
}
""" + body,
        encoding="utf-8-sig",
    )
    return subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
         "Bypass", "-File", str(harness)],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=30,
        env={**os.environ, "SHINARI_SETUP_PATH": str(REPO_ROOT / "setup.ps1"),
             "TEMP": str(tmp_path), "TMP": str(tmp_path), **(environment or {})},
    )


_PREPARE_CALLS = ["detector", "readiness", "runtime", "qualification", "readiness"]


@pytest.mark.parametrize("scenario,padded,expected_calls,expected_status", [
    ("reuse", False, ["detector", "readiness"], "ready"),
    ("reuse_partial", False, _PREPARE_CALLS, "partial"),
    ("partial_recovers", False, _PREPARE_CALLS, "ready"),
    ("prepare", False, _PREPARE_CALLS, "ready"),
    ("prepare_partial", False, _PREPARE_CALLS, "partial"),
    ("postcheck_unavailable", False, _PREPARE_CALLS, "unavailable"),
    ("postcheck_false_exit_zero", False, _PREPARE_CALLS, "unavailable"),
    ("no_gpu", False, ["detector"], "not_detected"),
    ("no_driver_tool", False, ["detector"], "not_detected"),
    ("query_failed", False, ["detector"], "check_failed"),
    ("runtime_failure", True, ["detector", "readiness", "runtime"], "unavailable"),
    ("runtime_nonzero", True, ["detector", "readiness", "runtime"], "unavailable"),
    ("qualification_busy", True, _PREPARE_CALLS[:-1], "unavailable"),
    ("qualification_nonzero", True, _PREPARE_CALLS[:-1], "unavailable"),
])
def test_setup_gpu_orchestration_preserves_unowned_record(
    tmp_path, scenario, padded, expected_calls, expected_status
):
    """Exercise setup control flow using stdlib child stubs and injected lock failure.

    Single-line and padded child outputs both preserve an unowned qualification
    record. These stubs do not qualify CUDA or run pip.
    """
    product = tmp_path / "product"
    tools = product / "scripts/gpu_qualification"
    tools.mkdir(parents=True)
    child = r'''
import json, os
from pathlib import Path
stage = "detector" if Path(__file__).stem == "detect_nvidia_gpu" else "readiness"
calls = Path(os.environ["SETUP_TEST_CALLS"])
qualified = calls.exists() and "qualification" in calls.read_text(encoding="utf-8-sig")
with calls.open("a", encoding="utf-8") as out:
    out.write(stage + "\n")
scenario = os.environ["SETUP_TEST_SCENARIO"]
available = (scenario not in ("no_gpu", "no_driver_tool", "query_failed") if stage == "detector"
             else scenario in ("reuse", "reuse_partial", "partial_recovers")
             or qualified and scenario in ("prepare", "prepare_partial"))
partial = (scenario == "reuse_partial"
           or scenario == "partial_recovers" and not qualified
           or scenario == "prepare_partial" and qualified)
if os.environ["SETUP_TEST_PADDED"] == "1":
    print("child diagnostic before JSON")
print(json.dumps({"available": available,
    "reason_code": {"no_gpu": "no_nvidia_gpu", "no_driver_tool": "nvidia_smi_not_found"}.get(scenario, "nvidia_smi_failed"),
    "devices": [{"name": "Test NVIDIA GPU"}] if available else [],
    "reason_key": "",
    "capabilities": {"parabola": True, "gaussian": True,
                     "icgn:bspline3": not partial,
                     "icgn:bspline5": not partial}}))
raise SystemExit(0 if stage == "detector" or available
                 or qualified and scenario == "postcheck_false_exit_zero" else 1)
'''
    for name in ("detect_nvidia_gpu.py", "check_current.py"):
        (tools / name).write_text(child, encoding="utf-8")
    for stage, name, failure in (
        ("runtime", "setup_runtime.ps1", "runtime_failure"),
        ("qualification", "qualify_product.ps1", "qualification_busy"),
    ):
        (tools / name).write_text(
            "param([string]$RuntimeRoot, [switch]$InstallationCheck)\n"
            f"$label = '{stage}'\n"
            "if ($label -eq 'qualification') { $label = if ($InstallationCheck) "
            "{ 'qualification:installation' } else { 'qualification:full' } }\n"
            "Add-Content -LiteralPath $env:SETUP_TEST_CALLS -Value $label\n"
            f"if ($env:SETUP_TEST_SCENARIO -eq '{failure}') {{ throw 'injected {failure}' }}\n"
            f"if ($env:SETUP_TEST_SCENARIO -eq '{stage}_nonzero') {{ $global:LASTEXITCODE = 23; return }}\n"
            "$global:LASTEXITCODE = 0\n", encoding="utf-8-sig",
        )
    local = tmp_path / "local"
    record = local / "SHINARI-2D/gpu/qualification.json"
    record.parent.mkdir(parents=True)
    original = b'{"owned_by_another_run": true}'
    record.write_bytes(original)
    calls = tmp_path / "calls.txt"
    completion = tmp_path / "completion.json"
    result = _run_setup_functions(tmp_path, r"""
$Root = $env:SETUP_TEST_PRODUCT
$lock = [IO.File]::Open((Join-Path $env:LOCALAPPDATA 'SHINARI-2D\gpu\qualification.lock'),
    'OpenOrCreate', 'ReadWrite', 'None')
try { Initialize-OptionalGpuRuntime -ProductPython $env:SETUP_TEST_PYTHON }
finally { $lock.Dispose() }
Write-Host 'CPU_SETUP_CONTINUES'
$messages = @(Write-GpuSetupCompletion 6>&1 | ForEach-Object {
    @{text=[string]$_.MessageData.Message; color=[string]$_.MessageData.ForegroundColor}
})
@{status=$script:GpuSetupStatus; messages=$messages} | ConvertTo-Json -Depth 4 |
    Set-Content -LiteralPath $env:SETUP_TEST_COMPLETION -Encoding UTF8
""", {
        "LOCALAPPDATA": str(local), "SHINARI_GPU_RUNTIME": "",
        "SETUP_TEST_PRODUCT": str(product), "SETUP_TEST_PYTHON": sys.executable,
        "SETUP_TEST_SCENARIO": scenario, "SETUP_TEST_CALLS": str(calls),
        "SETUP_TEST_COMPLETION": str(completion),
        "SETUP_TEST_PADDED": "1" if padded else "0",
    })
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.is_file(), result.stdout + result.stderr
    assert record.read_bytes() == original
    mode = "full" if scenario in {"reuse_partial", "partial_recovers"} else "installation"
    assert calls.read_text(encoding="utf-8-sig").splitlines() == [
        f"qualification:{mode}" if stage == "qualification" else stage for stage in expected_calls
    ]
    assert "CPU_SETUP_CONTINUES" in result.stdout
    if scenario == "reuse":
        assert "現行版で確認済みのGPU環境をそのまま使用します" in result.stdout
    if scenario in {"reuse_partial", "partial_recovers"}:
        assert "icgn:bspline3, icgn:bspline5" in result.stdout
        assert "GPUの確認で不合格だった方法があります:" in result.stdout
        assert "Some methods failed the GPU check:" in result.stdout
        assert "後で確認をやり直すには、setup.bat をもう一度実行してください。" in result.stdout
        assert "To repeat the check later, run setup.bat again." in result.stdout
        assert "powershell -NoProfile -ExecutionPolicy Bypass -File scripts" not in result.stdout
    if scenario == "reuse":
        assert "GPUの確認で不合格だった方法があります:" not in result.stdout
    if scenario in {"prepare", "partial_recovers"}:
        assert "この端末では対応条件の解析にGPUを自動使用できます" in result.stdout
    if scenario == "no_gpu":
        assert "NVIDIA GPUは検出されませんでした" in result.stdout
    if scenario == "query_failed":
        assert "NVIDIA GPUの有無を確認できませんでした" in result.stdout
    if expected_status == "unavailable":
        assert "GPUだけを準備できませんでした。CPU解析はそのまま利用できます" in result.stdout
    if scenario not in {"prepare", "partial_recovers"}:
        assert "この端末では対応条件の解析にGPUを自動使用できます" not in result.stdout
    outcome = json.loads(completion.read_text(encoding="utf-8-sig"))
    assert outcome["status"] == expected_status
    messages = [item for item in outcome["messages"] if item["text"]]
    if expected_status in {"unavailable", "check_failed", "partial"}:
        assert messages and all(item["color"] == "Red" for item in messages)
        final_text = "\n".join(item["text"] for item in messages)
        assert "GPU設定エラー:" in final_text
        assert "ソフトウェアのセットアップは完了しており、CPU解析は利用できます。" in final_text
        assert "setup.bat をもう一度実行してください。" in final_text
        assert "GPU SETUP ERROR:" in final_text
        assert "Software setup has completed. CPU analysis is available." in final_text
        assert "run setup.bat in this folder again." in final_text
        if expected_status == "partial":
            assert "その方法ではGPUを利用できません。" in final_text
            assert "GPU解析は利用できません。" not in final_text
    else:
        assert messages == []


@pytest.mark.parametrize("helper", ["Invoke-NativeShowOutput", "Invoke-NativeCaptureStdout"])
@pytest.mark.parametrize("failure", ["missing", "invalid_executable"])
def test_setup_native_launch_failure_never_reports_success(tmp_path, helper, failure):
    executable = tmp_path / "failed-tool.exe"
    if failure == "invalid_executable":
        executable.write_bytes(b"not an executable")
    outcome = tmp_path / "outcome.json"
    result = _run_setup_functions(tmp_path, f"""
$failure = $null; $returned = $null
try {{ $returned = {helper} -FilePath $env:SETUP_TEST_TOOL }}
catch {{ $failure = $_.Exception.Message }}
@{{error=$failure; exit_code=$LASTEXITCODE; result=$returned;
   preference=[string]$ErrorActionPreference}} | ConvertTo-Json |
    Set-Content -LiteralPath $env:SETUP_TEST_OUTCOME -Encoding UTF8
""", {"SETUP_TEST_TOOL": str(executable), "SETUP_TEST_OUTCOME": str(outcome)})
    assert result.returncode == 0, result.stdout + result.stderr
    actual = json.loads(outcome.read_text(encoding="utf-8-sig"))
    assert actual["preference"] == "Stop"
    assert actual["error"] or (
        isinstance(actual["exit_code"], int) and actual["exit_code"] != 0
    )
    if helper == "Invoke-NativeShowOutput" and not actual["error"]:
        assert isinstance(actual["result"], int) and actual["result"] != 0


@pytest.mark.parametrize("thrown", [
    # Bilingual messages in the style of qualify_product.ps1 and an unknown message
    # must both reach the warning unchanged.
    "GPU計算の数値検査に失敗しました。CPUを使用し、setup.bat を再実行してください。"
    " / GPU numerical checks failed; use CPU processing and rerun setup.bat",
    "GPUでの解析結果の検査に失敗しました。CPUを使用してください。"
    " / GPU analysis checks failed; use CPU processing. Report: C:\\x\\report.json",
    "some unexpected qualification failure",
])
def test_setup_shows_failed_gpu_qualification_message_unchanged(tmp_path, thrown):
    """The CPU-fallback warning must quote the qualification failure as thrown."""
    product = tmp_path / "product"
    tools = product / "scripts/gpu_qualification"
    tools.mkdir(parents=True)
    (tools / "detect_nvidia_gpu.py").write_text(
        "import json\n"
        'print(json.dumps({"available": True, "devices": [{"name": "Test NVIDIA GPU"}]}))\n',
        encoding="utf-8")
    (tools / "check_current.py").write_text(
        "import json\n"
        'print(json.dumps({"available": False}))\n'
        "raise SystemExit(1)\n", encoding="utf-8")
    (tools / "setup_runtime.ps1").write_text(
        "param([string]$RuntimeRoot)\n$global:LASTEXITCODE = 0\n", encoding="utf-8-sig")
    (tools / "qualify_product.ps1").write_text(
        "throw $env:SETUP_TEST_THROW\n", encoding="utf-8-sig")
    local = tmp_path / "local"
    local.mkdir()
    result = _run_setup_functions(tmp_path, r"""
$Root = $env:SETUP_TEST_PRODUCT
Initialize-OptionalGpuRuntime -ProductPython $env:SETUP_TEST_PYTHON
Write-Host 'CPU_SETUP_CONTINUES'
""", {
        "LOCALAPPDATA": str(local), "SHINARI_GPU_RUNTIME": "",
        "SETUP_TEST_PRODUCT": str(product), "SETUP_TEST_PYTHON": sys.executable,
        "SETUP_TEST_THROW": thrown,
    })
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "CPU_SETUP_CONTINUES" in output
    # PowerShell wraps long warnings at the console width, so compare without whitespace.
    expected = "GPUだけを準備できませんでした。CPU解析はそのまま利用できます。理由: " + thrown
    assert re.sub(r"\s+", "", expected) in re.sub(r"\s+", "", output)


def test_setup_cuda_check_failure_points_to_the_driver(tmp_path):
    """A failed CUDA check ends with the driver update and the unsupported-GPU hint."""
    product = tmp_path / "product"
    tools = product / "scripts/gpu_qualification"
    tools.mkdir(parents=True)
    (tools / "detect_nvidia_gpu.py").write_text(
        "import json\n"
        'print(json.dumps({"available": True, "devices": [{"name": "Test NVIDIA GPU"}]}))\n',
        encoding="utf-8")
    (tools / "check_current.py").write_text(
        "import json\n"
        'print(json.dumps({"available": False}))\n'
        "raise SystemExit(1)\n", encoding="utf-8")
    # The same message as setup_runtime.ps1 when CuPy cannot run on the GPU.
    (tools / "setup_runtime.ps1").write_text(
        "param([string]$RuntimeRoot)\nthrow 'real CUDA/CuPy verification failed'\n",
        encoding="utf-8-sig")
    (tools / "qualify_product.ps1").write_text(
        "throw 'qualification must not run'\n", encoding="utf-8-sig")
    local = tmp_path / "local"
    local.mkdir()
    completion = tmp_path / "completion.json"
    result = _run_setup_functions(tmp_path, r"""
$Root = $env:SETUP_TEST_PRODUCT
Initialize-OptionalGpuRuntime -ProductPython $env:SETUP_TEST_PYTHON
$messages = @(Write-GpuSetupCompletion 6>&1 | ForEach-Object { [string]$_.MessageData.Message })
@{status=$script:GpuSetupStatus; messages=$messages} | ConvertTo-Json -Depth 4 |
    Set-Content -LiteralPath $env:SETUP_TEST_COMPLETION -Encoding UTF8
""", {
        "LOCALAPPDATA": str(local), "SHINARI_GPU_RUNTIME": "",
        "SETUP_TEST_PRODUCT": str(product), "SETUP_TEST_PYTHON": sys.executable,
        "SETUP_TEST_COMPLETION": str(completion),
    })
    assert result.returncode == 0, result.stdout + result.stderr
    outcome = json.loads(completion.read_text(encoding="utf-8-sig"))
    assert outcome["status"] == "unavailable"
    final_text = "\n".join(outcome["messages"])
    assert "CUDAの動作確認に失敗した" in final_text
    assert "NVIDIAドライバーを更新して、このフォルダの setup.bat をもう一度実行してください。" in final_text
    assert "580以降のNVIDIAドライバーが必要です。" in final_text
    assert "Update the NVIDIA driver and run setup.bat in this folder again." in final_text
    assert "NVIDIA driver 580 or later." in final_text
    assert "review the errors above" not in final_text


@pytest.mark.parametrize("uninstall_exit", [0, 23])
def test_setup_opencv_uninstall_checks_failure_but_accepts_absent_package(
    tmp_path, uninstall_exit
):
    outcome = tmp_path / "outcome.json"
    result = _run_setup_functions(tmp_path, r"""
$script:steps = @()
function Invoke-NativeShowOutput([string]$FilePath, [string[]]$ArgumentList) {
    $script:steps += $ArgumentList -join ' '
    if ($ArgumentList -contains 'uninstall') {
        $script:LastNativeOutput = 'access denied'
        return [int]$env:SETUP_TEST_UNINSTALL_EXIT
    }
    return 0
}
$failure = $null
try { Install-AppRequirements -PythonPath 'unused-python' -RequirementsPath 'unused-requirements' }
catch { $failure = $_.Exception.Message }
@{error=$failure; steps=$script:steps} | ConvertTo-Json |
    Set-Content -LiteralPath $env:SETUP_TEST_OUTCOME -Encoding UTF8
""", {"SETUP_TEST_UNINSTALL_EXIT": str(uninstall_exit), "SETUP_TEST_OUTCOME": str(outcome)})
    assert result.returncode == 0, result.stdout + result.stderr
    actual = json.loads(outcome.read_text(encoding="utf-8-sig"))
    assert bool(actual["error"]) == bool(uninstall_exit)
    assert len(actual["steps"]) == (2 if uninstall_exit else 4)


def test_setup_stops_when_running_app_inspection_fails(tmp_path):
    result = _run_setup_functions(tmp_path, r"""
function Get-CimInstance { throw 'injected process inspection failure' }
$blocked = $false
try { Assert-AppNotRunning -RuntimeBasePath (Join-Path $env:TEMP 'SHINARI-2D') }
catch { $blocked = $true; if ($_.Exception.Message -notmatch '起動中.*確認') { throw } }
if (-not $blocked) { throw 'runtime changes continued without checking running apps' }
""")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("extra_chars,long_paths,blocked", [
    (0, False, False), (1, False, True), (1, True, False),
])
def test_setup_long_path_guard_covers_current_pyside_asset(
    tmp_path, extra_chars, long_paths, blocked
):
    # A path present in the pinned PySide6_Essentials 6.11.0 wheel RECORD.
    suffix = (
        r"\venv\Lib\site-packages\PySide6\qml\QtQuick\Controls\FluentWinUI3"
        r"\light\images\pageindicatordelegate-indicator-delegate-current-pressed@3x.png"
    )
    result = _run_setup_functions(tmp_path, r"""
$guards = @($ast.FindAll({ param($node)
    $node -is [System.Management.Automation.Language.IfStatementAst] -and
    $node.Clauses[0].Item1.Extent.Text.Contains('$runtimeBase.Length')
}, $true))
if ($guards.Count -ne 1) { throw 'runtime length guard not found exactly once' }
$runtimeBase = 'x' * [int]$env:SETUP_TEST_BASE_LENGTH
$longPathsEnabled = $env:SETUP_TEST_LONG_PATHS -eq '1'
$blocked = $false
try { Invoke-Expression $guards[0].Extent.Text }
catch { $blocked = $true }
if ($blocked -ne ($env:SETUP_TEST_BLOCKED -eq '1')) {
    throw "path guard mismatch: actual blocked=$blocked expected=$env:SETUP_TEST_BLOCKED"
}
""", {
        "SETUP_TEST_BASE_LENGTH": str(259 - len(suffix) + extra_chars),
        "SETUP_TEST_LONG_PATHS": "1" if long_paths else "0",
        "SETUP_TEST_BLOCKED": "1" if blocked else "0",
    })
    assert result.returncode == 0, result.stdout + result.stderr


def _load_detector():
    path = GPU_TOOLS / "detect_nvidia_gpu.py"
    spec = importlib.util.spec_from_file_location("gpu_detector_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_nvidia_utility_skips_query_and_reports_not_found(tmp_path):
    detector = _load_detector()
    calls = []

    result = detector.detect_nvidia_gpu(
        {},
        which=lambda _name: None,
        runner=lambda *_args, **_kwargs: calls.append(True),
    )

    assert result["available"] is False
    assert result["reason_code"] == "nvidia_smi_not_found"
    assert calls == []


def test_nvidia_detection_returns_stable_device_inventory(tmp_path):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command,
            0,
            "0, NVIDIA Test GPU, GPU-ABC, 590.12\n",
            "",
        )

    result = detector.detect_nvidia_gpu(
        {}, which=lambda _name: str(utility), runner=runner
    )

    assert result == {
        "available": True,
        "reason_code": "ok",
        "detail": "NVIDIA GPU detected",
        "device_count": 1,
        "devices": [
            {
                "index": 0,
                "name": "NVIDIA Test GPU",
                "uuid": "gpu-abc",
                "driver_version": "590.12",
            }
        ],
    }
    assert len(calls) == 1
    assert calls[0][1]["timeout"] == 10.0
    assert calls[0][0] == [
        str(utility),
        "--query-gpu=index,name,uuid,driver_version",
        "--format=csv,noheader,nounits",
    ]
    assert not calls[0][1].get("shell", False)


@pytest.mark.parametrize("failure_site", ["which", "resolve", "is_file"])
def test_nvidia_detection_reports_discovery_failure(monkeypatch, failure_site):
    detector = _load_detector()
    calls = []

    def fail(*_args, **_kwargs):
        raise OSError("driver utility path is inaccessible")

    with monkeypatch.context() as patch:
        if failure_site != "which":
            patch.setattr(detector.Path, failure_site, fail)
        result = detector.detect_nvidia_gpu(
            {},
            which=fail if failure_site == "which" else lambda _name: "nvidia-smi",
            runner=lambda *_args, **_kwargs: calls.append(True),
        )

    assert result["available"] is False
    assert result["reason_code"] == "nvidia_smi_failed"
    assert result["device_count"] == 0
    assert result["devices"] == []
    assert calls == []


@pytest.mark.parametrize(
    "error,reason",
    [
        (subprocess.TimeoutExpired("nvidia-smi", 10), "nvidia_smi_timeout"),
        (PermissionError("utility cannot run"), "nvidia_smi_failed"),
    ],
)
def test_nvidia_detection_reports_query_failure(tmp_path, error, reason):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")

    def runner(*_args, **_kwargs):
        raise error

    result = detector.detect_nvidia_gpu(
        {}, which=lambda _name: str(utility), runner=runner
    )

    assert result["available"] is False
    assert result["reason_code"] == reason
    assert result["device_count"] == 0
    assert result["devices"] == []


def test_nvidia_detection_rejects_failed_driver_query(tmp_path):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")
    result = detector.detect_nvidia_gpu(
        {},
        which=lambda _name: str(utility),
        runner=lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 9, "0, GPU, GPU-ABC, 590.12\n", "driver failure " * 100
        ),
    )

    assert result["available"] is False
    assert result["reason_code"] == "nvidia_driver_unavailable"
    assert result["devices"] == []
    assert len(result["detail"]) <= 500


@pytest.mark.parametrize(
    "response",
    [
        "0,,,\n",
        "0, GPU, GPU-ABC, 590.12, unexpected\n",
        "-1, GPU, GPU-ABC, 590.12\n",
        "unknown, GPU, GPU-ABC, 590.12\n",
        '0, "unclosed GPU, GPU-ABC, 590.12\n',
        "0, GPU, GPU-ABC, 590.12\nmalformed\n",
    ],
)
def test_nvidia_detection_rejects_malformed_inventory(tmp_path, response):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")
    result = detector.detect_nvidia_gpu(
        {},
        which=lambda _name: str(utility),
        runner=lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 0, response, ""
        ),
    )

    assert result["available"] is False
    assert result["reason_code"] == "nvidia_smi_invalid_response"
    assert result["device_count"] == 0
    assert result["devices"] == []


def test_nvidia_detection_parses_csv_names_and_multiple_devices(tmp_path):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")
    result = detector.detect_nvidia_gpu(
        {},
        which=lambda _name: str(utility),
        runner=lambda command, **_kwargs: subprocess.CompletedProcess(
            command,
            0,
            '\n0, "NVIDIA GPU, test", GPU-ABC, 590.12\n'
            '1, "NVIDIA ""quoted"" GPU", GPU-DEF, 590.12\n',
            "",
        ),
    )

    assert result["available"] is True
    assert result["device_count"] == 2
    assert result["devices"] == [
        {"index": 0, "name": "NVIDIA GPU, test", "uuid": "gpu-abc", "driver_version": "590.12"},
        {"index": 1, "name": 'NVIDIA "quoted" GPU', "uuid": "gpu-def", "driver_version": "590.12"},
    ]


def test_nvidia_detection_distinguishes_empty_from_malformed_inventory(tmp_path):
    detector = _load_detector()
    utility = tmp_path / "nvidia-smi.exe"
    utility.write_bytes(b"fixture")
    result = detector.detect_nvidia_gpu(
        {},
        which=lambda _name: str(utility),
        runner=lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 0, " \n\n", ""
        ),
    )

    assert result["available"] is False
    assert result["reason_code"] == "no_nvidia_gpu"
    assert result["device_count"] == 0
    assert result["devices"] == []


def test_product_capability_probe_uses_cupy_without_torch():
    class Runtime:
        @staticmethod
        def getDeviceCount():
            return 1

        @staticmethod
        def runtimeGetVersion():
            return 13030

        @staticmethod
        def getDeviceProperties(_index):
            return {
                "name": b"NVIDIA Test GPU\0",
                "major": 8,
                "minor": 9,
                # 16 bytes of UUID followed by two bytes of the next field.
                "uuid": bytes(range(1, 17)) + b"\xb4\xe6",
            }

    class Device:
        mem_info = (8 * 1024**3, 16 * 1024**3)

        def __init__(self, index):
            assert index == 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class Cuda:
        pass

    Cuda.runtime = Runtime()
    Cuda.Device = Device

    class CuPy:
        pass

    CuPy.__version__ = "14.2.0"
    CuPy.cuda = Cuda()

    report = probe_cuda(cupy_module=CuPy())

    assert report.available is True
    assert report.cupy_version == "14.2.0"
    assert report.device_name == "NVIDIA Test GPU"
    assert report.compute_capability == "8.9"
    assert report.gpu_uuid == bytes(range(1, 17)).hex()
    assert not {"torch_version", "torch_cuda_version"} & json.loads(report.to_json()).keys()


def test_normal_setup_contains_gpu_skip_reuse_and_cpu_fallback_contracts():
    setup = (REPO_ROOT / "setup.ps1").read_text(encoding="utf-8-sig")
    detection_branch = setup.index("if (-not [bool]$detection.available)")
    runtime_call = setup.index("& $runtimeSetup -RuntimeRoot $gpuRoot")

    assert detection_branch < runtime_call
    assert "NVIDIA GPUは検出されませんでした。CPU解析を使用します。" in setup
    assert "NVIDIA GPUの有無を確認できませんでした。CPU解析を使用します。" in setup
    assert "解析への利用可否は続けて確認します" in setup
    assert "現行版で確認済みのGPU環境をそのまま使用します" in setup
    assert "GPUだけを準備できませんでした。CPU解析はそのまま利用できます" in setup
    assert "Initialize-OptionalGpuRuntime -ProductPython $VenvPython" in setup
    assert "Get-GpuRuntimeRoot" in setup
    assert "Join-Path $env:LOCALAPPDATA 'SHINARI-2D\\gpu'" in setup


@pytest.mark.skipif(os.name != "nt", reason="PowerShell path behavior requires Windows")
def test_explicit_gpu_runtime_setup_uses_configured_venv_parent(tmp_path):
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is unavailable")
    configured_venv = tmp_path / "custom-gpu" / "venv"
    harness = tmp_path / "gpu_runtime_root.ps1"
    harness.write_text(
        r"""
$ErrorActionPreference = 'Stop'
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:SHINARI_SETUP_PATH, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) { throw 'setup.ps1 parse failed' }
$matches = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -eq 'Get-GpuRuntimeRoot'
}, $true))
if ($matches.Count -ne 1) { throw 'function not found exactly once' }
Invoke-Expression $matches[0].Extent.Text
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Write-Output (Get-GpuRuntimeRoot)
""".lstrip(),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
        env={
            **os.environ,
            "SHINARI_SETUP_PATH": str(REPO_ROOT / "setup.ps1"),
            "SHINARI_GPU_RUNTIME": str(configured_venv),
        },
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    actual_root = Path(completed.stdout.strip().splitlines()[-1])
    assert os.path.normcase(str(actual_root)) == os.path.normcase(
        str(configured_venv.parent.resolve())
    )


def test_qualification_launcher_isolates_and_restores_report_location():
    script = (GPU_TOOLS / "qualify_product.ps1").read_text(encoding="utf-8-sig")
    assert "$PreviousQualificationReports = $env:SHINARI_GPU_QUALIFICATION_REPORTS" in script
    assert "$env:SHINARI_GPU_QUALIFICATION_REPORTS = $Results" in script
    assert "$env:SHINARI_GPU_QUALIFICATION_REPORTS = $PreviousQualificationReports" in script
    assert "Remove-Item Env:\\SHINARI_GPU_QUALIFICATION_REPORTS" in script


def test_gpu_worker_package_is_small_explicit_and_torch_free():
    worker_root = REPO_ROOT / "src" / "gpu_worker"
    gpu_lock = (worker_root / "requirements-gpu.lock").read_text(encoding="utf-8")
    cpu_lock = (worker_root / "requirements-cpu.lock").read_text(encoding="utf-8")
    project = (worker_root / "pyproject.toml").read_text(encoding="utf-8")

    assert "cupy-cuda13x==14.2.0" in gpu_lock
    assert "torch==" not in gpu_lock.lower()
    assert "download.pytorch.org" not in gpu_lock
    for lock in (cpu_lock, gpu_lock):
        assert "setuptools==84.1.0" in lock
        assert "setuptools==78.1.0" not in lock
    assert 'requires = ["setuptools==84.1.0"]' in project
    assert 'packages = ["shinari_gpu_zncc"]' in project
    assert 'package-dir = {"" = "src"}' not in project


def test_product_gpu_source_uses_bundled_provider_and_worker_client():
    execution = (REPO_ROOT / "src" / "core" / "gpu_execution.py").read_text(
        encoding="utf-8"
    )
    provider = (REPO_ROOT / "src" / "gpu" / "provider.py").read_text(
        encoding="utf-8"
    )
    client = (REPO_ROOT / "src" / "gpu" / "worker_client.py").read_text(
        encoding="utf-8"
    )

    assert 'importlib.import_module("src.gpu.provider")' in execution
    assert "from .worker_client import (" in provider
    assert 'PROTOCOL_VERSION = "shinari-gpu-zncc-ipc/3"' in client


def _powershell_function(source: str, name: str) -> str:
    """Return one top-level function definition from a PowerShell script."""
    start = source.index(f"function {name}")
    end = source.index("\n}\n", start) + 3
    return source[start:end]


def test_gpu_runtime_setup_recognizes_python_under_windows_powershell(tmp_path):
    """The interpreter probe must succeed in the shell that setup.bat starts."""
    powershell = shutil.which("powershell.exe")
    if os.name != "nt" or powershell is None:
        pytest.skip("requires Windows PowerShell")
    if sys.version_info[:2] != (3, 14) or sys.maxsize <= 2**32:
        pytest.skip("the probe accepts only 64-bit CPython 3.14")

    source = (GPU_TOOLS / "setup_runtime.ps1").read_text(encoding="utf-8-sig")
    source = source.replace("\r\n", "\n")
    functions = "\n".join(
        _powershell_function(source, name)
        for name in ("Invoke-NativeCaptureStdout", "Test-Python314X64")
    )
    harness = tmp_path / "probe.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f"{functions}\n"
        "$resolved = Test-Python314X64 $env:PROBE_PYTHON\n"
        "Write-Output \"RESOLVED=$resolved\"\n"
        "$lines = @(Invoke-NativeCaptureStdout -FilePath $env:PROBE_PYTHON "
        "-ArgumentList @('-c', 'print(12345)'))\n"
        "Write-Output \"LAST=$($lines[-1])\"\n",
        encoding="utf-8-sig",
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        env={**os.environ, "PROBE_PYTHON": sys.executable},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    resolved = [
        line.split("=", 1)[1] for line in result.stdout.splitlines()
        if line.startswith("RESOLVED=")
    ]
    assert len(resolved) == 1 and resolved[0], result.stdout
    assert os.path.normcase(resolved[0]) == os.path.normcase(
        os.path.abspath(sys.executable))
    assert "LAST=12345" in result.stdout

    # Callers must keep a one-line result an array before indexing it.
    unwrapped = [
        line for line in source.splitlines()
        if "= Invoke-NativeCaptureStdout" in line
    ]
    assert unwrapped == []


def test_nvidia_detection_reads_fallback_locations_from_the_process_environment(
        monkeypatch, tmp_path):
    """Without nvidia-smi on PATH, the standard folders must still be searched."""
    detector = _load_detector()
    program_files = tmp_path / "Program Files"
    system_root = tmp_path / "Windows"
    monkeypatch.setenv("ProgramFiles", str(program_files))
    monkeypatch.setenv("ProgramW6432", str(program_files))
    monkeypatch.setenv("SystemRoot", str(system_root))

    expected = {
        os.path.normcase(str(program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")),
        os.path.normcase(str(system_root / "System32" / "nvidia-smi.exe")),
    }
    from_process = {
        os.path.normcase(str(path))
        for path in detector._candidate_paths(None, which=lambda _name: None)
    }
    assert from_process == expected
    # A supplied mapping may use the documented mixed-case variable names.
    from_mapping = {
        os.path.normcase(str(path))
        for path in detector._candidate_paths(
            {"ProgramFiles": str(program_files), "SystemRoot": str(system_root)},
            which=lambda _name: None,
        )
    }
    assert from_mapping == expected
