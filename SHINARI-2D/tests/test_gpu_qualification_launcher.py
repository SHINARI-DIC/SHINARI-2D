"""Exercise Windows qualification orchestration without CUDA or installed GPU state.

The real PowerShell launcher runs against temporary Python environments and
stdlib-only child stubs. These tests check locking, process failures, cleanup
and environment restoration; they do not establish numerical GPU qualification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import venv

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts/gpu_qualification/qualify_product.ps1"
POWERSHELL = shutil.which("powershell.exe")
pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not POWERSHELL,
    reason="requires Windows PowerShell for Windows launcher behavior",
)

CHILD_STUB = r'''
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
stage = Path(__file__).stem
if stage == "record_product_qualification":
    stage = ("fingerprint" if "--print-source-fingerprint" in args else
             "candidate" if "--candidate-token" in args else "finalize")
# IC-GN child calls are labelled stage:icgn[:interpolation].
label = stage
if "--progressive-matrix" in args:
    label += ":progressive"
if "--icgn" in args or (
    "--subpixel" in args and args[args.index("--subpixel") + 1] == "icgn"
):
    label = stage + ":icgn"
    if "--icgn-interp" in args:
        label += ":" + args[args.index("--icgn-interp") + 1]
    if "--icgn-shape" in args:
        label += ":" + args[args.index("--icgn-shape") + 1]
with Path(os.environ["LAUNCHER_TEST_CALLS"]).open("a", encoding="utf-8") as out:
    out.write(json.dumps({"stage": stage, "label": label, "args": args,
        "isolated": sys.flags.isolated, "utf8": sys.flags.utf8_mode,
        "python_env": sorted(k for k in os.environ if k.startswith("PYTHON")),
        "session": os.environ.get("SHINARI_GPU_QUALIFICATION_SELFTEST")}) + "\n")
if stage in ("candidate", "finalize"):
    Path(os.environ["SHINARI_GPU_QUALIFICATION"]).write_text(
        json.dumps({"stage": stage, "capabilities": {"parabola": True, "gaussian": True, "icgn:bspline3": True, "icgn:bspline5": True}, "speed": {f"C{i:02}": {"cpu_s": 1.0, "gpu_s": 1.0, "ratio": 1.0} for i in range(1, 20)}, "duration_s": 1.0}), encoding="utf-8")
if stage == "check_installation":
    staged = Path(args[args.index("--staged-record") + 1])
    staged.write_text('{"installation": true}', encoding="utf-8")
    if os.environ.get("LAUNCHER_TEST_FAIL") == "reuse":
        raise SystemExit(3)
if os.environ.get("LAUNCHER_TEST_FAIL") in (stage, label):
    print("injected child failure", file=sys.stderr)
    raise SystemExit(23)
if stage == "fingerprint":
    print(json.dumps({"product_integration_hash": "test-product",
                      "worker_identity": {"source_hash": "test-worker"}}))
if "--matrix" in args:
    directory = Path(args[args.index("--output-dir") + 1])
    for i in range(1, 20):
        (directory / f"case_C{i:02}.json").write_text("{}", encoding="utf-8")
if "--progressive-matrix" in args:
    directory = Path(args[args.index("--output-dir") + 1])
    for i in range(1, 11):
        (directory / f"case_P{i:02}.json").write_text("{}", encoding="utf-8")
if stage == "qualify_reference_modes":
    directory = Path(args[args.index("--output-dir") + 1])
    for name in [*(f"X{i:02}" for i in range(1, 45)), "E-dtype", "E-capacity", "E-fallback",
                 "E-capacity-quadratic", "E-fallback-quadratic"]:
        (directory / f"case_{name}.json").write_text("{}", encoding="utf-8")
if stage in ("qualify_stateful_transitions", "qualify_stateful_long"):
    directory = Path(args[args.index("--output-dir") + 1])
    (directory / f"case_{stage.removeprefix('qualify_')}.json").write_text("{}", encoding="utf-8")
if stage == "qualify_progressive_carryover":
    directory = Path(args[args.index("--output-dir") + 1])
    for i in range(1, 7):
        (directory / f"case_Q{i:02}.json").write_text("{}", encoding="utf-8")
if "--output" in args:
    Path(args[args.index("--output") + 1]).write_text("{}", encoding="utf-8")
print("benign child diagnostic", file=sys.stderr)
'''


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _powershell(script: str, tmp_path: Path, environment: dict) -> None:
    runner = tmp_path / "runner.ps1"
    runner.write_text(script, encoding="utf-8-sig")
    completed = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
         "Bypass", "-File", str(runner)],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.fixture
def isolated_launcher(tmp_path: Path):
    product = tmp_path / "product"
    scripts = product / "scripts/gpu_qualification"
    scripts.mkdir(parents=True)
    launcher = scripts / LAUNCHER.name
    shutil.copy2(LAUNCHER, launcher)
    local = tmp_path / "local"
    product_venv = local / "SHINARI-2D/venv"
    runtime_venv = tmp_path / "runtime/venv"
    # No pip, packages, GPU probe or writes to either installed product runtime.
    for root in (product_venv, runtime_venv):
        venv.EnvBuilder(with_pip=False).create(root)
    for name in ("record_product_qualification", "check_installation", "audit_wide_fast_math",
                 "benchmark_shinari_2d_product", "qualify_shinari_2d", "qualify_reference_modes",
                 "qualify_stateful_transitions", "qualify_stateful_long", "soak_cuda",
                 "qualify_progressive_carryover"):
        (scripts / f"{name}.py").write_text(CHILD_STUB, encoding="utf-8")
    (product / "scripts/gpu_selfcheck.py").write_text(CHILD_STUB, encoding="utf-8")
    record = local / "SHINARI-2D/gpu/qualification.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"previous": true}', encoding="utf-8")
    calls = tmp_path / "calls.jsonl"
    outcome = tmp_path / "outcome.json"
    environment = os.environ.copy()
    environment.update({
        "LOCALAPPDATA": str(local), "SHINARI_GPU_RUNTIME": str(runtime_venv),
        "SHINARI_GPU_QUALIFICATION": "original-record",
        "SHINARI_GPU_QUALIFICATION_REPORTS": "original-reports",
        "SHINARI_GPU_QUALIFICATION_SELFTEST": "original-session",
        "PYTHONPATH": "original-python-path", "PYTHONUTF8": "1",
        "LAUNCHER_TEST_CALLS": str(calls), "LAUNCHER_TEST_FAIL": "",
    })

    def run(*, fail="", locked=False, arguments="", fresh=False):
        if fresh:
            record.unlink()
        environment["LAUNCHER_TEST_FAIL"] = fail
        lock_path = record.parent / "qualification.lock"
        script = f"""
$ErrorActionPreference = 'Stop'
$held = $null
if ({'$true' if locked else '$false'}) {{
    $held = [IO.File]::Open({_ps_quote(lock_path)}, 'OpenOrCreate', 'ReadWrite', 'None')
}}
$failure = $null
try {{ & {_ps_quote(launcher)} {arguments} }}
catch {{ $failure = $_.Exception.Message }}
finally {{ if ($held) {{ $held.Dispose() }} }}
$released = $false
try {{
    $check = [IO.File]::Open({_ps_quote(lock_path)}, 'OpenOrCreate', 'ReadWrite', 'None')
    $check.Dispose()
    $released = $true
}} catch {{ }}
@{{ error=$failure; lock_released=$released;
    qualification=$env:SHINARI_GPU_QUALIFICATION;
    reports=$env:SHINARI_GPU_QUALIFICATION_REPORTS;
    selftest=$env:SHINARI_GPU_QUALIFICATION_SELFTEST;
    pythonpath=$env:PYTHONPATH; pythonutf8=$env:PYTHONUTF8
}} | ConvertTo-Json | Set-Content -LiteralPath {_ps_quote(outcome)} -Encoding UTF8
"""
        _powershell(script, tmp_path, environment)
        result = json.loads(outcome.read_text(encoding="utf-8-sig"))
        assert result["lock_released"]
        assert result["qualification"] == "original-record"
        assert result["reports"] == "original-reports"
        assert result["selftest"] == "original-session"
        assert result["pythonpath"] == "original-python-path"
        assert result["pythonutf8"] == "1"
        entries = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
        for entry in entries:
            assert entry["isolated"] == entry["utf8"] == 1
            assert entry["python_env"] == []
        return result, entries, record

    return run


def test_competing_qualification_keeps_the_active_record(isolated_launcher):
    result, calls, record = isolated_launcher(locked=True)
    assert result["error"] is not None
    assert "qualification lock" in result["error"]
    assert calls == []
    assert record.read_text(encoding="utf-8") == '{"previous": true}'


@pytest.mark.parametrize("fail,locked,fresh,expected_value", [
    ("", False, True, {"installation": True}),
    ("", False, False, {"installation": True}),
    ("check_installation", False, False, {"previous": True}),
    ("reuse", False, False, {"previous": True}),
    ("", True, False, {"previous": True}),
])
def test_short_check_only_publishes_its_successful_stage(
    isolated_launcher, fail, locked, fresh, expected_value,
):
    result, calls, record = isolated_launcher(
        fail=fail, locked=locked, fresh=fresh, arguments="-InstallationCheck",
    )
    assert (result["error"] is not None) == (locked or fail == "check_installation")
    assert [call["stage"] for call in calls] == ([] if locked else ["check_installation"])
    assert json.loads(record.read_text()) == expected_value
    assert not (record.parent / "installation-candidate.json").exists()


@pytest.mark.parametrize("stage", ["fingerprint", "candidate", "finalize"])
def test_owned_control_stage_failure_removes_any_qualification_record(isolated_launcher, stage):
    result, calls, record = isolated_launcher(fail=stage)
    assert result["error"] is not None
    assert calls[-1]["stage"] == stage
    assert not record.exists()


@pytest.mark.parametrize("label", ["audit_wide_fast_math", "gpu_selfcheck", "gpu_selfcheck:progressive", "qualify_reference_modes", "qualify_stateful_transitions", "qualify_stateful_long", "soak_cuda", "soak_cuda:icgn:bspline5", "soak_cuda:icgn:bspline5:quadratic", "qualify_progressive_carryover"])
def test_measurement_child_failure_continues_to_finalizer(isolated_launcher, label):
    # A nonzero measurement exit is recorded by its report/absence. The
    # finalizer, not the launcher, decides whether any capability remains.
    result, calls, record = isolated_launcher(fail=label)
    assert result["error"] is None
    assert [c["label"] for c in calls] == EXPECTED_LABELS
    assert any(c["label"] == label for c in calls)
    assert json.loads(record.read_text())["stage"] == "finalize"


EXPECTED_LABELS = ["fingerprint", "candidate", "audit_wide_fast_math", "gpu_selfcheck", "gpu_selfcheck:progressive", "qualify_reference_modes", "qualify_stateful_transitions", "qualify_stateful_long", "soak_cuda", "soak_cuda:icgn:bspline5", "soak_cuda:icgn:bspline5:quadratic", "qualify_progressive_carryover", "finalize"]
PRIMARY_REPORTS = ({"case_K.json", "case_L-parabola.json", "case_L-icgn.json", "case_L-icgn-quadratic.json"}
    | {f"case_C{i:02}.json" for i in range(1, 20)} | {f"case_P{i:02}.json" for i in range(1, 11)}
    | {f"case_X{i:02}.json" for i in range(1, 45)}
    | {f"case_E-{v}.json" for v in ('dtype', 'capacity', 'fallback', 'capacity-quadratic', 'fallback-quadratic')}
    | {"case_stateful_transitions.json", "case_stateful_long.json"}
    | {f"case_Q{i:02}.json" for i in range(1, 7)})



def _values(args: list[str], flag: str) -> list[str]:
    return [args[index + 1] for index, value in enumerate(args) if value == flag]


@pytest.mark.parametrize("arguments", ["", "-IntegrationSize 96 -IntegrationFrames 1"])
def test_success_runs_matrix_and_soaks_before_finalization(isolated_launcher, arguments):
    before_ns = time.time_ns()
    result, calls, record = isolated_launcher(arguments=arguments)
    assert result["error"] is None
    assert json.loads(record.read_text())["stage"] == "finalize"
    assert [c["label"] for c in calls] == EXPECTED_LABELS
    assert len(calls) == 13
    candidate_args = calls[1]["args"]
    token = _values(candidate_args, "--candidate-token")[0]
    assert before_ns <= int(_values(candidate_args, "--started-at-ns")[0]) <= time.time_ns()
    assert _values(candidate_args, "--expected-product-hash") == ["test-product"]
    assert _values(candidate_args, "--expected-worker-source-hash") == ["test-worker"]
    assert _values(candidate_args, "--report") == []
    matrix = calls[3]
    assert "--matrix" in matrix["args"]
    assert matrix["session"] == token
    assert _values(matrix["args"], "--qualification-session") == [token]
    output_dir = Path(_values(matrix["args"], "--output-dir")[0])
    assert {p.name for p in output_dir.glob("case_C*.json")} == {f"case_C{i:02}.json" for i in range(1, 20)}
    assert Path(_values(calls[2]["args"], "--output")[0]).name == "case_K.json"
    assert "--progressive-matrix" in calls[4]["args"]
    assert calls[4]["session"] == token
    assert calls[5]["session"] == token
    assert calls[6]["session"] == calls[7]["session"] == token
    for index, subset, search, name in ((8, "17", "50", "case_L-parabola.json"), (9, "9", "45", "case_L-icgn.json"),
                                        (10, "9", "45", "case_L-icgn-quadratic.json")):
        args = calls[index]["args"]
        assert _values(args, "--frames") == ["100"]
        assert _values(args, "--warmup") == ["10"]
        assert _values(args, "--subset") == [subset]
        assert _values(args, "--search") == [search]
        assert _values(args, "--numerical-mode") == ["fast"]
        assert Path(_values(args, "--output")[0]).name == name
    assert "--subpixel" not in calls[8]["args"]
    assert _values(calls[9]["args"], "--subpixel") == ["icgn"]
    assert _values(calls[9]["args"], "--icgn-interp") == ["bspline5"]
    assert "--icgn-shape" not in calls[9]["args"]
    assert _values(calls[10]["args"], "--subpixel") == ["icgn"]
    assert _values(calls[10]["args"], "--icgn-interp") == ["bspline5"]
    assert _values(calls[10]["args"], "--icgn-shape") == ["quadratic"]
    # Stage 12: the product path with the session token again, after the soaks.
    combined = calls[11]
    assert combined["stage"] == "qualify_progressive_carryover"
    assert combined["session"] == token
    assert _values(combined["args"], "--qualification-session") == [token]
    assert Path(_values(combined["args"], "--output-dir")[0]) == output_dir
    assert all(calls[index]["session"] is None for index in (8, 9, 10))
    finalize_args = calls[-1]["args"]
    assert {Path(path).name for path in _values(finalize_args, "--report")} == PRIMARY_REPORTS
    assert len(_values(finalize_args, "--report")) == 90
    assert _values(finalize_args, "--finalize-token") == [token]
    assert calls[-1]["session"] is None


@pytest.mark.parametrize("helper", ["Invoke-NativeShowOutput", "Invoke-NativeCaptureStdout"])
@pytest.mark.parametrize("failure", ["missing", "invalid_executable"])
def test_native_launch_failure_never_reports_success(tmp_path: Path, helper, failure):
    outcome = tmp_path / "native-outcome.json"
    executable = tmp_path / "failed-tool.exe"
    if failure == "invalid_executable":
        executable.write_bytes(b"not an executable")
    # Extract only the production function: importing the complete script would
    # run qualification. The missing or invalid executable cannot touch an installed runtime.
    script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $parseErrors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile(
    {_ps_quote(LAUNCHER)}, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) {{ throw 'launcher parse failure' }}
$definition = $ast.Find({{ param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -eq {_ps_quote(helper)}
}}, $true)
Invoke-Expression $definition.Extent.Text
$failure = $null
$returned = $null
try {{ $returned = {helper} -FilePath {_ps_quote(executable)} }}
catch {{ $failure = $_.Exception.Message }}
    @{{ error=$failure; exit_code=$LASTEXITCODE; result=$returned; preference=[string]$ErrorActionPreference }} |
    ConvertTo-Json | Set-Content -LiteralPath {_ps_quote(outcome)} -Encoding UTF8
"""
    _powershell(script, tmp_path, os.environ.copy())
    result = json.loads(outcome.read_text(encoding="utf-8-sig"))
    # The calling harness keeps its preference; this does not prove helper-internal restoration.
    assert result["preference"] == "Stop"
    assert result["error"] or (result["exit_code"] is not None and result["exit_code"] != 0)
    if helper == "Invoke-NativeShowOutput" and not result["error"]:
        assert result["result"] != 0


@pytest.mark.parametrize("arguments", ["-IntegrationSize 95", "-IntegrationFrames 0"])
def test_invalid_parameters_preserve_record_without_starting_children(isolated_launcher, arguments):
    result, calls, record = isolated_launcher(arguments=arguments)
    assert result["error"] is not None
    assert calls == []
    assert record.read_text(encoding="utf-8") == '{"previous": true}'
