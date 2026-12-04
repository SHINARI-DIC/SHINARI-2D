"""Check Windows launcher and setup behavior with temporary test fixtures.

Most launcher checks use a native executable stub. GUI preflight checks use
the active Python environment; setup checks execute selected script sections.
"""
from __future__ import annotations

import os
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows launchers")

STUB_SOURCE = r'''
using System;
using System.IO;
using System.Threading;
public class Stub {
    public static int Main(string[] args) {
        string root = Environment.GetEnvironmentVariable("SHINARI_STUB_ROOT");
        File.AppendAllText(Path.Combine(root, "calls.txt"), String.Join(" ", args) + "\n");
        bool check = Array.Exists(args, a => a.EndsWith("check_startup.py"));
        if (check) {
            if (Environment.GetEnvironmentVariable("SHINARI_STUB_BLOCK_OUTPUT") == "1") {
                string log = Environment.GetEnvironmentVariable("SHINARI_STARTUP_ERROR_NOTIFIED_FILE").Replace(".notified", ".log");
                Directory.CreateDirectory(log + ".application.stdout");
                Directory.CreateDirectory(log + ".application.stderr");
            }
            if (Environment.GetEnvironmentVariable("SHINARI_STUB_TIMEOUT") == "1") Thread.Sleep(10000);
            if (File.Exists(Path.Combine(root, "repaired.txt"))) return 0;
            Console.Error.WriteLine(Environment.GetEnvironmentVariable("SHINARI_STUB_DETAIL"));
            return Int32.Parse(Environment.GetEnvironmentVariable("SHINARI_STUB_CHECK") ?? "0");
        }
        if (Environment.GetEnvironmentVariable("SHINARI_STUB_NOTIFIED") == "1") {
            File.WriteAllText(Environment.GetEnvironmentVariable("SHINARI_STARTUP_ERROR_NOTIFIED_FILE"), "shown");
            File.WriteAllText(Path.Combine(root, "notification-written.txt"), "shown");
        }
        File.WriteAllText(Path.Combine(root, "app-ran.txt"), "yes");
        if (Environment.GetEnvironmentVariable("SHINARI_STUB_NOISY") == "1") {
            for (int i = 0; i < 256; i++) Console.Write(new string('x', 16384));
            Console.WriteLine("END_OF_LARGE_OUTPUT");
        }
        Console.Error.WriteLine(Environment.GetEnvironmentVariable("SHINARI_STUB_APP_DETAIL"));
        return Int32.Parse(Environment.GetEnvironmentVariable("SHINARI_STUB_APP") ?? "0");
    }
}
'''


@pytest.fixture(scope="module")
def stub_executable(tmp_path_factory):
    folder = tmp_path_factory.mktemp("launcher-native-stub")
    source = folder / "stub.cs"
    source.write_text(STUB_SOURCE, encoding="utf-8")
    exe = folder / "python.exe"
    env = {**os.environ, "TEMP": str(folder), "TMP": str(folder), "STUB_SOURCE": str(source), "STUB_EXE": str(exe)}
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", "Add-Type -Path $env:STUB_SOURCE -OutputAssembly $env:STUB_EXE -OutputType ConsoleApplication"],
        env=env, check=True, capture_output=True, timeout=30,
    )
    # On the development PC, the first run of a newly built executable took about
    # 15 seconds, while later runs and identical copies started in under 0.1 seconds
    # (the cause was not identified). Run it once here so short timeouts do not
    # depend on test order.
    subprocess.run([str(exe)], env={**env, "SHINARI_STUB_ROOT": str(folder)}, capture_output=True, timeout=120)
    return exe


@pytest.fixture
def launch_tree(tmp_path, stub_executable):
    product = tmp_path / "日本語と spaces [release]"
    scripts = product / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/launch_app.ps1", scripts / "launch_app.ps1")
    shutil.copy2(ROOT / "scripts/check_startup.py", scripts / "check_startup.py")
    for name in ("Start_SHINARI-2D.bat", "Start_Preprocess.bat"):
        shutil.copy2(ROOT / name, product / name)
    runtime = tmp_path / "local app data" / "SHINARI-2D" / "venv" / "Scripts"
    runtime.mkdir(parents=True)
    shutil.copy2(stub_executable, runtime / "python.exe")
    setup = product / "setup.ps1"
    setup.write_text(
        "param([switch]$NoLaunch, [switch]$NoPause)\n"
        # Setup starts the application when it ends. The launcher starts it
        # itself after a repair, so it must tell setup not to.
        "if (-not $NoLaunch) { throw 'Repair setup must not start the application' }\n"
        "if (-not $NoPause) { throw 'Headless setup must not pause for input' }\n"
        "[System.IO.File]::AppendAllText((Join-Path $env:SHINARI_STUB_ROOT 'setup-calls.txt'), \"called`n\")\n"
        "if ($env:SHINARI_STUB_SETUP_FAIL -eq '1') { exit 1 }\n"
        "[System.IO.File]::WriteAllText((Join-Path $env:SHINARI_STUB_ROOT 'repaired.txt'), 'yes')\nexit 0\n",
        encoding="utf-8-sig",
    )
    env = {**os.environ, "LOCALAPPDATA": str(tmp_path / "local app data"), "SHINARI_STUB_ROOT": str(tmp_path), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    return product, tmp_path, env


def run_launcher(tree, *, repair=False, timeout=120, application="main", **variables):
    product, scratch, env = tree
    env.update(variables)
    args = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(product / "scripts/launch_app.ps1"), "-NoDialog", "-ProbeTimeoutSeconds", str(timeout), "-Application", application]
    if not repair:
        args.append("-NoRepair")
    return subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25)


@pytest.mark.parametrize("application", ["main", "preprocess"])
def test_native_application_failure_is_reported(launch_tree, application):
    result = run_launcher(launch_tree, application=application, SHINARI_STUB_APP="42")
    assert result.returncode == 1
    assert (launch_tree[1] / "app-ran.txt").is_file()
    assert "startup-" in result.stdout
    assert "setup.bat" in result.stdout


def test_incomplete_runtime_is_repaired_before_launch(launch_tree):
    result = run_launcher(launch_tree, repair=True, SHINARI_STUB_CHECK="20")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (launch_tree[1] / "app-ran.txt").is_file()
    assert (launch_tree[1] / "setup-calls.txt").read_text() == "called\n"
    assert (launch_tree[1] / "calls.txt").read_text(encoding="utf-8").count("check_startup.py") == 2


def test_failed_repair_never_launches_partial_runtime(launch_tree):
    result = run_launcher(launch_tree, repair=True, SHINARI_STUB_CHECK="20", SHINARI_STUB_SETUP_FAIL="1")
    assert result.returncode == 1
    assert not (launch_tree[1] / "app-ran.txt").exists()
    assert (launch_tree[1] / "setup-calls.txt").read_text() == "called\n"


@pytest.mark.parametrize("code", ["21", "22", "23"])
def test_incompatible_environment_does_not_reinstall(launch_tree, code):
    result = run_launcher(launch_tree, repair=True, SHINARI_STUB_CHECK=code)
    assert result.returncode == 1
    assert not (launch_tree[1] / "app-ran.txt").exists()
    assert not (launch_tree[1] / "setup-calls.txt").exists()
    assert "startup-" in result.stdout


def test_blocked_startup_is_bounded(launch_tree):
    result = run_launcher(launch_tree, timeout=1, SHINARI_STUB_TIMEOUT="1")
    assert result.returncode == 1
    assert not (launch_tree[1] / "app-ran.txt").exists()
    assert "startup-" in result.stdout


def test_already_reported_error_is_not_shown_twice(launch_tree):
    result = run_launcher(launch_tree, SHINARI_STUB_APP="1", SHINARI_STUB_NOTIFIED="1")
    assert result.returncode == 1
    assert (launch_tree[1] / "app-ran.txt").is_file()
    assert (launch_tree[1] / "notification-written.txt").read_text() == "shown"
    assert "setup.bat" not in result.stdout


def test_valid_runtime_starts_without_repair(launch_tree):
    result = run_launcher(launch_tree)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (launch_tree[1] / "app-ran.txt").exists()
    assert not (launch_tree[1] / "setup-calls.txt").exists()


def test_qt_platform_failure_is_caught_without_native_dialog(tmp_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "shinari_missing_platform_probe", "PYTHONUTF8": "1", "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/check_startup.py"), "--gui-only"], env=env, capture_output=True, timeout=15)
    assert result.returncode == 23, result.stderr.decode("utf-8", errors="replace")
    assert b"platform plugin" in result.stderr


def test_real_gui_preflight_succeeds_offscreen(tmp_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1", "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/check_startup.py")], env=env, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert b"SHINARI_STARTUP_READY" in result.stdout


@pytest.mark.parametrize("error,expected", [
    (PermissionError(13, "Permission denied", r"C:\cpu\runtime\data"), 23),
    (RuntimeError("CPU dispatcher tracer already initialized"), 23),
    (ImportError("DLL load failed while importing _psutil_windows"), 23),
    (ModuleNotFoundError("No module named 'numpy'"), 20),
    (RuntimeError("This CPU does not support the required instructions"), 22),
    (RuntimeError("Unsupported CPU detected"), 22),
    (RuntimeError("Illegal instruction"), 22),
    (RuntimeError("This version of NumPy was built with baseline optimizations: AVX2"), 22),
])
def test_startup_probe_classifies_dependency_errors(monkeypatch, capsys, error, expected):
    """Hardware guidance requires an instruction-support error, not a CPU path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("startup_probe", ROOT / "scripts/check_startup.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "verify_interpreter", lambda: None)

    def failed_import(name):
        raise error

    monkeypatch.setattr(probe.importlib, "import_module", failed_import)
    assert probe.main([]) == expected
    captured = capsys.readouterr()
    assert str(error) in captured.err
    assert "SHINARI_STARTUP_READY" not in captured.out


def test_unwritable_log_folder_uses_fallback(launch_tree):
    _, scratch, _ = launch_tree
    (scratch / "local app data/SHINARI-2D/logs").write_text("not a directory")
    result = run_launcher(launch_tree, SHINARI_STUB_APP="42")
    assert result.returncode == 1
    assert (scratch / "app-ran.txt").exists()
    assert "startup-" in result.stdout
    assert list((scratch / "SHINARI-2D/logs").glob("*.log"))


def test_missing_log_destinations_do_not_prevent_launch(launch_tree):
    _, scratch, _ = launch_tree
    (scratch / "local app data/SHINARI-2D/logs").write_text("not a directory")
    (scratch / "SHINARI-2D").write_text("not a directory")
    result = run_launcher(launch_tree)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (scratch / "app-ran.txt").exists()


def test_output_sink_failure_does_not_block_noisy_application(launch_tree):
    result = run_launcher(launch_tree, SHINARI_STUB_BLOCK_OUTPUT="1", SHINARI_STUB_NOISY="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (launch_tree[1] / "app-ran.txt").exists()


def test_long_output_has_bounded_storage(launch_tree):
    result = run_launcher(launch_tree, SHINARI_STUB_NOISY="1")
    assert result.returncode == 0, result.stdout + result.stderr
    logs = launch_tree[1] / "local app data/SHINARI-2D/logs"
    stdout = next(logs.glob("*.application.stdout"))
    assert stdout.stat().st_size <= 1048576
    assert "END_OF_LARGE_OUTPUT" in next(logs.glob("*.log")).read_text(encoding="utf-8-sig")


def test_capture_keeps_draining_after_write_failure(tmp_path):
    harness = tmp_path / "capture_failure.ps1"
    harness.write_text(r'''
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:LAUNCHER_FILE, [ref]$null, [ref]$null)
$functionAst = $ast.FindAll({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Initialize-BoundedCapture' }, $false)[0]
. ([scriptblock]::Create($functionAst.Extent.Text))
Initialize-BoundedCapture
Add-Type -TypeDefinition @'
using System.IO;
public class FailedDiskWriter : StringWriter {
    public override void Write(char[] buffer, int index, int count) { throw new IOException("simulated disk full"); }
}
'@
$data = [System.Text.Encoding]::UTF8.GetBytes(('x' * 4194304) + 'END_AFTER_DISK_FAILURE')
$stream = New-Object System.IO.MemoryStream(,$data)
$reader = New-Object System.IO.StreamReader($stream)
$capture = New-Object ShinariStartupCapture($reader, (New-Object FailedDiskWriter))
if (-not $capture.Completion.Wait(5000)) { throw 'capture stopped draining' }
if ($stream.Position -ne $stream.Length) { throw 'not all output was consumed' }
if (-not $capture.Tail.EndsWith('END_AFTER_DISK_FAILURE')) { throw 'last output lost' }
Write-Host 'DISK_FAILURE_DRAIN_OK'
''', encoding="utf-8-sig")
    env = {**os.environ, "LAUNCHER_FILE": str(ROOT / "scripts/launch_app.ps1"), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DISK_FAILURE_DRAIN_OK" in result.stdout


def test_real_setup_failure_exit_is_preserved_without_hidden_prompt(tmp_path):
    # Conflicting switches stop the real setup before Python lookup, package
    # downloads, runtime changes or shortcuts. Exercise Start-Process's exit
    # handling with the same no-launch/no-pause boundary used by the launcher.
    harness = tmp_path / "setup_exit.ps1"
    harness.write_text(r'''
$arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $env:SETUP_FILE + '" -NoLaunch -NoPause -NoShortcut -CreatePreprocessShortcut'
$process = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -ArgumentList $arguments -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput (Join-Path $env:AUDIT_OUTPUT 'setup-out.txt') -RedirectStandardError (Join-Path $env:AUDIT_OUTPUT 'setup-err.txt')
if ($process.ExitCode -ne 1) { throw "incorrect setup exit: $($process.ExitCode)" }
Write-Host 'SETUP_FAILURE_EXIT_PRESERVED'
''', encoding="utf-8-sig")
    env = {**os.environ, "SETUP_FILE": str(ROOT / "setup.ps1"), "AUDIT_OUTPUT": str(tmp_path), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SETUP_FAILURE_EXIT_PRESERVED" in result.stdout


@pytest.mark.parametrize("launcher,application", [("Start_SHINARI-2D.bat", "main"), ("Start_Preprocess.bat", "preprocess")])
def test_batch_entry_reports_bootstrap_failure(launch_tree, stub_executable, launcher, application):
    product, scratch, env = launch_tree
    stub_folder = scratch / "fake powershell"
    stub_folder.mkdir()
    shutil.copy2(stub_executable, stub_folder / "powershell.exe")
    env.update(PATH=str(stub_folder) + os.pathsep + env["PATH"], SHINARI_STUB_APP="42")
    result = subprocess.run([os.environ["COMSPEC"], "/d", "/c", str(product / launcher)], env=env, input="\n", capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    assert result.returncode == 42
    assert "SHINARI-2D could not start. Check the messages above." in result.stdout
    call = (scratch / "calls.txt").read_text()
    assert "launch_app.ps1" in call and f"-Application {application}" in call
    assert "-WindowStyle Hidden" not in call


@pytest.mark.parametrize("language,expected", [("ja", "アプリが予期せず終了しました"), ("en", "The application closed unexpectedly"), ("fr", "L'application s'est arrêtée de façon inattendue")])
def test_startup_guidance_uses_saved_language(launch_tree, language, expected):
    product, _, _ = launch_tree
    config = product / "config"
    config.mkdir()
    (config / "app_preferences.json").write_text(json.dumps({"language": language}), encoding="utf-8")
    result = run_launcher(launch_tree, SHINARI_STUB_APP="42")
    assert result.returncode == 1
    assert expected in result.stdout


@pytest.mark.parametrize("entry", ['-m src.main', '"-B" "-m" "src.main"', '"C:\\product files\\scripts\\preprocess_app.py"'])
@pytest.mark.parametrize("product,blocked", [("SHINARI-2D", True), ("OTHER-APP", False)])
def test_setup_running_guard_handles_quoted_main_and_preprocess(tmp_path, entry, product, blocked):
    harness = tmp_path / "running_guard.ps1"
    harness.write_text(r'''
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:SETUP_FILE, [ref]$null, [ref]$null)
$functionAst = $ast.FindAll({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Assert-AppNotRunning' }, $false)[0]
. ([scriptblock]::Create($functionAst.Extent.Text))
function Get-CimInstance { [pscustomobject]@{ Name='python.exe'; CommandLine=$env:FAKE_COMMAND; ProcessId=123 } }
$blocked = $false
try { Assert-AppNotRunning -RuntimeBasePath 'C:\isolated\SHINARI-2D' } catch { $blocked = $true }
if ($blocked -ne ($env:EXPECTED_BLOCKED -eq '1')) { throw "incorrect running-app decision: $blocked" }
Write-Host 'RUNNING_GUARD_OK'
''', encoding="utf-8-sig")
    env = {**os.environ, "SETUP_FILE": str(ROOT / "setup.ps1"), "FAKE_COMMAND": f'"C:\\isolated\\{product}\\venv\\Scripts\\python.exe" {entry}', "EXPECTED_BLOCKED": "1" if blocked else "0", "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RUNNING_GUARD_OK" in result.stdout


@pytest.mark.parametrize("scenario", ["main_denied", "preprocess_denied", "success", "skip"])
def test_optional_shortcut_stage_handles_success_denial_and_skip(tmp_path, scenario):
    """Check shortcut-stage control flow with stubbed shortcut operations.

    The extracted setup stage uses a temporary directory in place of Desktop;
    it does not install packages or verify the complete setup.
    """
    product = tmp_path / "product"
    (product / "scripts").mkdir(parents=True)
    (product / "scripts" / "preprocess_app.py").write_text("", encoding="utf-8")
    desktop = tmp_path / "desktop"
    desktop.mkdir()
    preserved = desktop / "unrelated.lnk"
    preserved.write_bytes(b"keep this existing shortcut")
    harness = tmp_path / "optional_shortcut.ps1"
    harness.write_text(r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:SETUP_FILE, [ref]$null, [ref]$null)
$stages = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.IfStatementAst] -and
    $node.Clauses[0].Item1.Extent.Text -eq '-not $NoShortcut'
}, $true))
if ($stages.Count -ne 1) { throw 'optional shortcut stage was not found exactly once' }
$stage = $stages[0].Extent.Text
$desktopLookup = '[Environment]::GetFolderPath("Desktop")'
if ([regex]::Matches($stage, [regex]::Escape($desktopLookup)).Count -ne 1) {
    throw 'desktop lookup must be isolated exactly once'
}
$stage = $stage.Replace($desktopLookup, '$env:AUDIT_DESKTOP')
$Root = $env:AUDIT_PRODUCT
$NoShortcut = $env:AUDIT_SCENARIO -eq 'skip'
$CreatePreprocessShortcut = $true
$script:shortcutCalls = 0
$script:legacyCalls = 0
function Write-Step([string]$Text) {}
function Convert-PngToIcoIfNeeded {}
function Move-LegacyItemToObsolete { $script:legacyCalls++ }
function Test-IsOwnedPreprocessShortcut { throw 'unexpected existing-shortcut inspection' }
function New-Shortcut {
    param($Name, $TargetPath, $Arguments, $WorkingDirectory, $Description)
    $script:shortcutCalls++
    if (($env:AUDIT_SCENARIO -eq 'main_denied' -and $script:shortcutCalls -eq 1) -or
        ($env:AUDIT_SCENARIO -eq 'preprocess_denied' -and $script:shortcutCalls -eq 2)) {
        throw [System.UnauthorizedAccessException]::new('injected desktop save refusal')
    }
}
. ([scriptblock]::Create($stage))
if ($env:AUDIT_SCENARIO -eq 'main_denied' -and
    ($script:shortcutCalls -ne 1 -or $script:legacyCalls -ne 0)) {
    throw 'failed main shortcut must not retire previous launchers'
}
if ($env:AUDIT_SCENARIO -eq 'skip' -and
    ($script:shortcutCalls -ne 0 -or $script:legacyCalls -ne 0)) {
    throw 'NoShortcut must leave all shortcut work untouched'
}
if ($env:AUDIT_SCENARIO -in @('preprocess_denied', 'success') -and
    $script:shortcutCalls -ne 2) { throw 'both requested shortcuts must be attempted' }
Write-Host 'VERIFIED_RUNTIME_SETUP_CONTINUES'
''', encoding="utf-8-sig")
    env = {
        **os.environ, "SETUP_FILE": str(ROOT / "setup.ps1"),
        "AUDIT_PRODUCT": str(product), "AUDIT_DESKTOP": str(desktop),
        "AUDIT_SCENARIO": scenario, "TEMP": str(tmp_path), "TMP": str(tmp_path),
    }
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "VERIFIED_RUNTIME_SETUP_CONTINUES" in result.stdout
    assert preserved.read_bytes() == b"keep this existing shortcut"
    if scenario.endswith("_denied"):
        assert "Start_SHINARI-2D.bat" in result.stdout
        assert "セットアップに失敗" not in result.stdout


def test_setup_replaces_shortcut_whose_launcher_is_gone_from_a_kept_folder(tmp_path):
    """Replace shortcuts to missing launchers when their old folder still exists.

    The fixture retains an output directory but omits both old launchers.
    It checks replacement without warnings and rejection of an existing
    launcher belonging to another application.
    """
    old = tmp_path / "SHINARI-2D-old"
    (old / "output").mkdir(parents=True)
    new = tmp_path / "SHINARI-2D-new"
    new.mkdir()
    for launcher in ("Start_SHINARI-2D.bat", "Start_Preprocess.bat"):
        (new / launcher).write_text("@echo off\n", encoding="utf-8")
    other = tmp_path / "OTHER-APP"
    other.mkdir()
    (other / "Start_Preprocess.bat").write_text("@echo off\n", encoding="utf-8")
    desktop = tmp_path / "desktop"
    desktop.mkdir()
    harness = tmp_path / "removed_launcher_shortcut.ps1"
    harness.write_text(r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:SETUP_FILE, [ref]$null, [ref]$null)
foreach ($name in @(
    'Test-IsOwnedShinari2DShortcutMetadata', 'Test-IsOwnedShinari2DShortcut', 'New-Shortcut'
)) {
    $found = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
            $node.Name -eq $name
    }, $true))
    if ($found.Count -ne 1) { throw "function not found exactly once: $name" }
    . ([scriptblock]::Create($found[0].Extent.Text))
}
$Root = $env:NEW_ROOT
$old = $env:OLD_ROOT
$desktop = $env:AUDIT_DESKTOP
$wsh = New-Object -ComObject WScript.Shell
foreach ($case in @(
    @{ Name = 'SHINARI-2D.lnk'; Launcher = 'Start_SHINARI-2D.bat' },
    @{ Name = 'SHINARI-2D Image Preprocessing.lnk'; Launcher = 'Start_Preprocess.bat' }
)) {
    $stale = Join-Path $old $case.Launcher
    if (-not (Test-IsOwnedShinari2DShortcutMetadata -TargetPath $stale -Arguments '' `
        -WorkingDirectory $old -ExpectedLauncher $case.Launcher)) {
        throw "shortcut to a removed launcher was refused: $($case.Launcher)"
    }
    $path = Join-Path $desktop $case.Name
    $link = $wsh.CreateShortcut($path)
    $link.TargetPath = $stale
    $link.Arguments = ''
    $link.WorkingDirectory = $old
    $link.Save()
    $fresh = Join-Path $Root $case.Launcher
    $warnings = @(& {
        New-Shortcut -Name $case.Name -TargetPath $fresh -Arguments '' `
            -WorkingDirectory $Root -Description 'SHINARI-2D test' -DesktopPath $desktop
    } 3>&1 | Where-Object { $_ -is [System.Management.Automation.WarningRecord] })
    if ($warnings.Count -ne 0) { throw "unexpected warning: $($warnings -join ' | ')" }
    $updated = $wsh.CreateShortcut($path)
    if ($updated.TargetPath -ne $fresh -or $updated.WorkingDirectory -ne $Root) {
        throw "shortcut was not moved to the new folder: $($case.Name)"
    }
}
$otherLauncher = Join-Path $env:OTHER_ROOT 'Start_Preprocess.bat'
if (Test-IsOwnedShinari2DShortcutMetadata -TargetPath $otherLauncher -Arguments '' `
    -WorkingDirectory $env:OTHER_ROOT -ExpectedLauncher 'Start_Preprocess.bat') {
    throw 'another application''s existing launcher was claimed'
}
Write-Host 'REMOVED_LAUNCHER_SHORTCUT_REPLACED'
""", encoding="utf-8-sig")
    env = {
        **os.environ, "SETUP_FILE": str(ROOT / "setup.ps1"),
        "NEW_ROOT": str(new), "OLD_ROOT": str(old), "OTHER_ROOT": str(other),
        "AUDIT_DESKTOP": str(desktop), "TEMP": str(tmp_path), "TMP": str(tmp_path),
    }
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REMOVED_LAUNCHER_SHORTCUT_REPLACED" in result.stdout


@pytest.mark.parametrize("language,expected", [("ja", "展開し直して"), ("en", "Extract the complete application archive again")])
def test_missing_startup_check_asks_for_complete_extraction(launch_tree, language, expected):
    product, scratch, _ = launch_tree
    config = product / "config"
    config.mkdir(exist_ok=True)
    (config / "app_preferences.json").write_text(json.dumps({"language": language}), encoding="utf-8")
    (product / "scripts" / "check_startup.py").unlink()
    result = run_launcher(launch_tree, repair=True)
    assert result.returncode == 1
    assert expected in result.stdout
    assert "setup.bat" not in result.stdout
    assert not (scratch / "app-ran.txt").exists()
    assert not (scratch / "setup-calls.txt").exists()


@pytest.mark.parametrize(("language", "expected"), [("ja", "アプリを起動できませんでした"), ("en", "The application could not start")])
def test_startup_check_failure_uses_startup_guidance(launch_tree, language, expected):
    product, _, _ = launch_tree
    config = product / "config"
    config.mkdir(exist_ok=True)
    (config / "app_preferences.json").write_text(json.dumps({"language": language}), encoding="utf-8")
    result = run_launcher(launch_tree, SHINARI_STUB_CHECK="1")
    assert result.returncode == 1
    assert expected in result.stdout


def test_application_exit_is_not_reported_as_startup_or_permission_failure(launch_tree):
    product, _, _ = launch_tree
    config = product / "config"
    config.mkdir(exist_ok=True)
    (config / "app_preferences.json").write_text(json.dumps({"language": "en"}), encoding="utf-8")
    result = run_launcher(launch_tree, SHINARI_STUB_APP="42", SHINARI_STUB_APP_DETAIL="PermissionError: [WinError 5]")
    assert result.returncode == 1
    assert "closed unexpectedly" in result.stdout
    assert "could not start" not in result.stdout
    assert "Extract the application into a folder" not in result.stdout
    startup = run_launcher(launch_tree, SHINARI_STUB_CHECK="1", SHINARI_STUB_DETAIL="PermissionError: [WinError 5]")
    assert "Extract the application into a folder" in startup.stdout


def test_guidance_without_log_file_does_not_point_to_one(launch_tree):
    product, scratch, _ = launch_tree
    config = product / "config"
    config.mkdir(exist_ok=True)
    (config / "app_preferences.json").write_text(json.dumps({"language": "en"}), encoding="utf-8")
    (scratch / "local app data/SHINARI-2D/logs").write_text("not a directory")
    (scratch / "SHINARI-2D").write_text("not a directory")
    result = run_launcher(launch_tree, SHINARI_STUB_CHECK="1")
    assert result.returncode == 1
    assert "setup.bat" in result.stdout
    assert "startup-" not in result.stdout
    assert "Diagnostic log:" not in result.stdout
    assert "Review logs for personal information before sharing." in result.stdout


def test_setup_and_launcher_pass_filesystem_paths_literally():
    """Folder names may contain wildcard characters such as square brackets."""
    pattern = re.compile(
        r"^[^#]*\b(Test-Path|Push-Location|Set-Location|Resolve-Path|Get-Item|"
        r"Remove-Item|Copy-Item|Get-Content|Set-Content)\s+[$\"(]"
    )
    for relative in ("setup.ps1", "scripts/launch_app.ps1"):
        text = (ROOT / relative).read_text(encoding="utf-8-sig")
        offenders = [
            f"{relative}:{number}: {line.strip()}"
            for number, line in enumerate(text.splitlines(), 1)
            if pattern.search(line)
        ]
        assert offenders == []
