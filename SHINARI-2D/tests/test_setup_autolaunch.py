"""Check how setup ends: it starts the application for a person at the console.

Only the closing part of ``setup.ps1`` and the whole of ``setup.bat`` run here,
with stand-ins in temporary folders. Nothing is installed, no desktop shortcut
is touched and the real application is never started.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows setup scripts")

LAUNCHER = "Start_SHINARI-2D.bat"
STARTED_LINES = (
    "SHINARI-2D を起動しました。",
    "SHINARI-2D のウィンドウが表示されたら、セットアップは成功です。",
    "初回の起動では同梱のサンプルが開きます。",
    "このセットアップの画面は閉じて構いません。",
    "SHINARI-2D has been started.",
    "When the SHINARI-2D window appears, setup has succeeded.",
    "On the first start, the bundled sample opens.",
    "You can close this setup window.",
)
NOT_STARTED_LINES = (
    "SHINARI-2D は自動では起動しません。",
    "SHINARI-2D is not started automatically.",
)
COULD_NOT_START_LINES = (
    "SHINARI-2D を自動で起動できませんでした。セットアップは完了しています。",
    "デスクトップの SHINARI-2D、または SHINARI-2D フォルダの中の Start_SHINARI-2D.bat を開いてください。",
    "SHINARI-2D could not be started automatically. Setup itself has completed.",
    "Open the SHINARI-2D desktop shortcut, or Start_SHINARI-2D.bat in the SHINARI-2D folder.",
)

# Loads the function definitions of setup.ps1 and finds its closing statements
# (start the application, show GPU status, wait, exit 0) without earlier stages.
HARNESS_HEAD = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$tokens = $null; $parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:AUDIT_SETUP_FILE, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) { throw 'setup.ps1 parse failed' }
foreach ($definition in $ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $false)) {
    . ([scriptblock]::Create($definition.Extent.Text))
}
$closing = @()
foreach ($statement in $ast.EndBlock.Statements) {
    if ($statement -isnot [System.Management.Automation.Language.TryStatementAst]) { continue }
    $statements = @($statement.Body.Statements)
    for ($index = 0; $index -lt $statements.Count; $index++) {
        $candidate = $statements[$index]
        if ($candidate -is [System.Management.Automation.Language.IfStatementAst] -and
            $candidate.Clauses[0].Item1.Extent.Text -eq '-not $NoLaunch') {
            $closing += [pscustomobject]@{ Try = $statement; Statements = $statements; Index = $index }
        }
    }
}
if ($closing.Count -ne 1) { throw 'the closing start stage was not found exactly once' }
$stage = $closing[0].Statements[$closing[0].Index].Extent.Text
$tail = @($closing[0].Statements[$closing[0].Index..($closing[0].Statements.Count - 1)] |
    ForEach-Object { $_.Extent.Text })
if ($tail.Count -ne 4 -or $tail[1] -ne 'Write-GpuSetupCompletion' -or
    $tail[2] -ne 'Wait-BeforeExit' -or $tail[3] -ne 'exit 0') {
    throw ('setup must end with start, GPU status, wait and exit 0: ' + ($tail -join ' | '))
}
if ($stage -match 'Read-Host') { throw 'the start stage must not ask a question' }
$catch = @($closing[0].Try.CatchClauses | ForEach-Object { $_.Extent.Text }) -join "`n"
$Root = $env:AUDIT_PRODUCT
$NoLaunch = $env:AUDIT_NO_LAUNCH -eq '1'
$NoPause = $true
$script:GpuSetupStatus = if ($env:AUDIT_GPU_STATUS) { $env:AUDIT_GPU_STATUS } else { 'skipped' }
'''

# Runs the real closing statements inside the real failure handler, so the
# process exit code is the one setup itself would return.
PIPE_HARNESS = HARNESS_HEAD + r'''
if ($env:AUDIT_CONSOLE -eq 'attended') { function Test-InteractiveConsole { return $true } }
function Start-ApplicationLauncher([string]$LauncherPath, [string]$WorkingDirectory) {
    [System.IO.File]::AppendAllText(
        $env:AUDIT_CALLS, ($LauncherPath + "`n" + $WorkingDirectory + "`n"),
        [System.Text.UTF8Encoding]::new($false))
    if ($env:AUDIT_LAUNCHER -eq 'refused') { throw 'injected launcher refusal' }
}
. ([scriptblock]::Create("try {`n" + ($tail -join "`n") + "`n} " + $catch))
Write-Host 'CLOSING_STATEMENTS_DID_NOT_EXIT'
exit 3
'''

# Runs in a console window of its own, so the product's own rule and its own
# launcher call are used. The console is not captured; results go to a file.
CONSOLE_HARNESS = HARNESS_HEAD + r'''
$lines = @()
$lines += 'USER_INTERACTIVE=' + [Environment]::UserInteractive
$lines += 'INPUT_REDIRECTED=' + [Console]::IsInputRedirected
$lines += 'INTERACTIVE_CONSOLE=' + (Test-InteractiveConsole)
try {
    $lines += @(& { . ([scriptblock]::Create($stage)) } *>&1 | ForEach-Object { [string]$_ })
    $lines += 'CLOSING_STAGE_RETURNED'
} catch {
    $lines += 'CLOSING_STAGE_THREW=' + $_.Exception.Message
}
[System.IO.File]::WriteAllLines(
    $env:AUDIT_RESULT, [string[]]$lines, [System.Text.UTF8Encoding]::new($false))
'''


def _powershell() -> str:
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        pytest.skip("requires Windows PowerShell")
    return powershell


def _product(tmp_path: Path, name: str = "product") -> Path:
    """A folder holding only a stand-in launcher that leaves two marker files."""
    product = tmp_path / name
    product.mkdir()
    (product / LAUNCHER).write_bytes(
        b"@echo off\r\n"
        b'echo started> "%~dp0launched-by-path.txt"\r\n'
        b"echo started> launched-in-working-folder.txt\r\n"
        b"exit /b 0\r\n"
    )
    return product


def _environment(tmp_path: Path, product: Path, **variables: str) -> dict[str, str]:
    return {
        **os.environ,
        "AUDIT_SETUP_FILE": str(ROOT / "setup.ps1"),
        "AUDIT_PRODUCT": str(product),
        "AUDIT_CALLS": str(tmp_path / "launcher-calls.txt"),
        "AUDIT_RESULT": str(tmp_path / "console-result.txt"),
        "TEMP": str(tmp_path), "TMP": str(tmp_path),
        **variables,
    }


def _run_closing_statements(tmp_path, product, *, non_interactive=False, **variables):
    """Run the end of setup with captured output and a recording launcher."""
    harness = tmp_path / "closing_statements.ps1"
    harness.write_text(PIPE_HARNESS, encoding="utf-8-sig")
    arguments = [_powershell(), "-NoProfile"]
    if non_interactive:
        arguments.append("-NonInteractive")
    arguments += ["-ExecutionPolicy", "Bypass", "-File", str(harness)]
    result = subprocess.run(
        arguments, env=_environment(tmp_path, product, **variables),
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    calls = tmp_path / "launcher-calls.txt"
    recorded = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return result, recorded


def _run_in_own_console(tmp_path, product, *switches):
    """Run the end of setup in a hidden console window that is not redirected."""
    harness = tmp_path / "closing_stage.ps1"
    harness.write_text(CONSOLE_HARNESS, encoding="utf-8-sig")
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    completed = subprocess.run(
        [_powershell(), "-NoProfile", *switches, "-ExecutionPolicy", "Bypass",
         "-File", str(harness)],
        env=_environment(tmp_path, product), timeout=120,
        creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
    )
    result = tmp_path / "console-result.txt"
    assert completed.returncode == 0 and result.is_file(), "the console harness did not finish"
    lines = result.read_text(encoding="utf-8").splitlines()
    if "USER_INTERACTIVE=True" not in lines or "INPUT_REDIRECTED=False" not in lines:
        pytest.skip("this session cannot open a console window for a user")
    return lines


def _wait_for(path: Path, seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.is_file():
            return True
        time.sleep(0.1)
    return path.is_file()


def test_setup_starts_the_application_by_default(tmp_path):
    product = _product(tmp_path)
    result, calls = _run_closing_statements(tmp_path, product, AUDIT_CONSOLE="attended")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [str(product / LAUNCHER), str(product)]
    for line in STARTED_LINES:
        assert line in result.stdout
    assert "(y/n)" not in result.stdout
    assert "セットアップに失敗" not in result.stdout


def test_no_launch_switch_suppresses_the_start(tmp_path):
    product = _product(tmp_path)
    result, calls = _run_closing_statements(
        tmp_path, product, AUDIT_CONSOLE="attended", AUDIT_NO_LAUNCH="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == []
    for line in STARTED_LINES + NOT_STARTED_LINES + COULD_NOT_START_LINES:
        assert line not in result.stdout


@pytest.mark.parametrize("gpu_status", ["unavailable", "check_failed", "partial"])
@pytest.mark.parametrize("no_launch", ["0", "1"])
def test_gpu_failure_remains_visible_at_the_end_without_failing_cpu_setup(
    tmp_path, gpu_status, no_launch,
):
    product = _product(tmp_path)
    result, calls = _run_closing_statements(
        tmp_path, product, AUDIT_CONSOLE="attended", AUDIT_NO_LAUNCH=no_launch,
        AUDIT_GPU_STATUS=gpu_status,
    )
    output = result.stdout
    assert result.returncode == 0, output + result.stderr
    assert "セットアップに失敗しました。" not in output
    assert "GPU設定エラー:" in output
    assert "ソフトウェアのセットアップは完了しており、CPU解析は利用できます。" in output
    assert "setup.bat をもう一度実行してください。" in output
    assert output.rstrip().endswith(
        "Close the application, review the errors above, and run setup.bat in this folder again."
    )
    if no_launch == "0":
        assert calls == [str(product / LAUNCHER), str(product)]
        assert output.index(STARTED_LINES[-1]) < output.index("GPU設定エラー:")
    else:
        assert calls == []


@pytest.mark.parametrize("gpu_status", ["ready", "not_detected", "skipped"])
def test_gpu_ready_absent_or_explicitly_skipped_has_no_final_error(tmp_path, gpu_status):
    product = _product(tmp_path)
    result, _ = _run_closing_statements(
        tmp_path, product, AUDIT_CONSOLE="attended", AUDIT_GPU_STATUS=gpu_status,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GPU設定エラー:" not in result.stdout
    assert "GPU SETUP ERROR:" not in result.stdout


@pytest.mark.parametrize("non_interactive", [False, True])
def test_setup_without_an_interactive_console_does_not_start_the_application(
    tmp_path, non_interactive,
):
    """Redirected input alone, and with -NonInteractive, both count as unattended."""
    product = _product(tmp_path)
    result, calls = _run_closing_statements(
        tmp_path, product, non_interactive=non_interactive)
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == []
    for line in NOT_STARTED_LINES:
        assert line in result.stdout
    assert "Start_SHINARI-2D.bat" in result.stdout
    for line in STARTED_LINES:
        assert line not in result.stdout


def test_a_start_failure_is_reported_without_failing_setup(tmp_path):
    product = _product(tmp_path)
    result, calls = _run_closing_statements(
        tmp_path, product, AUDIT_CONSOLE="attended", AUDIT_LAUNCHER="refused")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [str(product / LAUNCHER), str(product)]
    for line in COULD_NOT_START_LINES:
        assert line in result.stdout
    assert "SHINARI-2D を起動しました。" not in result.stdout
    assert "SHINARI-2D has been started." not in result.stdout
    assert "セットアップに失敗" not in result.stdout
    # The technical cause stays out of the window.
    assert "injected launcher refusal" not in result.stdout + result.stderr


def test_a_missing_launcher_is_reported_without_failing_setup(tmp_path):
    """The product's own launcher call meets a folder without the launcher."""
    product = _product(tmp_path)
    (product / LAUNCHER).unlink()
    harness = tmp_path / "missing_launcher.ps1"
    harness.write_text(HARNESS_HEAD + r'''
function Test-InteractiveConsole { return $true }
. ([scriptblock]::Create("try {`n" + ($tail -join "`n") + "`n} " + $catch))
exit 3
''', encoding="utf-8-sig")
    result = subprocess.run(
        [_powershell(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(harness)],
        env=_environment(tmp_path, product), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for line in COULD_NOT_START_LINES:
        assert line in result.stdout
    assert "SHINARI-2D を起動しました。" not in result.stdout
    assert "セットアップに失敗" not in result.stdout


def test_a_person_at_the_console_gets_the_application_started(tmp_path):
    """The product's own rule and launcher call, from a folder with a hard name.

    The stand-in launcher runs in a console window that closes at once.
    """
    product = _product(tmp_path, "日本語と spaces [release]")
    lines = _run_in_own_console(tmp_path, product)
    assert "INTERACTIVE_CONSOLE=True" in lines
    assert "CLOSING_STAGE_RETURNED" in lines, lines
    shown = "\n".join(lines)
    for line in STARTED_LINES:
        assert line in shown
    # The launcher was found by its full path and ran in the product folder.
    assert _wait_for(product / "launched-by-path.txt"), shown
    assert _wait_for(product / "launched-in-working-folder.txt"), shown


@pytest.mark.parametrize("switch", ["-NonInteractive", "-noni", "/NonInteractive"])
def test_a_non_interactive_powershell_never_starts_the_application(tmp_path, switch):
    """A real console is not enough when PowerShell was told not to ask."""
    product = _product(tmp_path)
    lines = _run_in_own_console(tmp_path, product, switch)
    assert "INTERACTIVE_CONSOLE=False" in lines
    assert "CLOSING_STAGE_RETURNED" in lines, lines
    shown = "\n".join(lines)
    for line in NOT_STARTED_LINES:
        assert line in shown
    time.sleep(1.0)
    assert not (product / "launched-by-path.txt").exists()
    assert not (product / "launched-in-working-folder.txt").exists()


def test_setup_asks_no_question_before_it_ends():
    setup = (ROOT / "setup.ps1").read_text(encoding="utf-8-sig")
    assert "[switch]$NoLaunch" in setup
    assert "Start SHINARI-2D now" not in setup
    assert "(y/n)" not in setup
    # The only prompt left is the wait for Enter, which -NoPause skips.
    assert setup.count("Read-Host") == 1
    assert 'Read-Host "Enter キーを押して閉じる / Press Enter to close"' in setup


@pytest.mark.parametrize("setup_exit", [0, 7])
def test_setup_batch_file_reports_how_setup_ended(tmp_path, setup_exit):
    """Run the real setup.bat with a stand-in setup.ps1 that only exits."""
    product = tmp_path / "product"
    product.mkdir()
    shutil.copy2(ROOT / "setup.bat", product / "setup.bat")
    (product / "setup.ps1").write_text(
        "param([switch]$NoLaunch, [switch]$NoPause)\n"
        "if ($NoLaunch) { exit 91 }\n"
        "if (-not $NoPause) { exit 92 }\n"
        "exit [int]$env:AUDIT_SETUP_EXIT\n",
        encoding="utf-8-sig",
    )
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", str(product / "setup.bat")],
        env={**os.environ, "AUDIT_SETUP_EXIT": str(setup_exit),
             "TEMP": str(tmp_path), "TMP": str(tmp_path)},
        input="\n", capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    # setup.bat passes the exit code of setup.ps1 on and never adds -NoLaunch.
    assert result.returncode == setup_exit, result.stdout + result.stderr
    succeeded = (
        "SHINARI-2D setup finished.",
        "When the SHINARI-2D window appears, setup has succeeded.",
        "If it does not appear, open the SHINARI-2D desktop shortcut",
        "or Start_SHINARI-2D.bat in the SHINARI-2D folder.",
        "Check the final GPU status above. If a red GPU error is shown, CPU analysis is still available.",
        "To enable GPU analysis in that case, follow the next step shown with the error.",
    )
    if setup_exit == 0:
        for line in succeeded:
            assert line in result.stdout
        assert "setup failed" not in result.stdout
    else:
        assert f"SHINARI-2D setup failed. Exit code: {setup_exit}" in result.stdout
        for line in succeeded:
            assert line not in result.stdout


def test_setup_batch_file_still_pauses_before_returning_the_exit_code():
    lines = [
        line.strip() for line in
        (ROOT / "setup.bat").read_text(encoding="ascii").splitlines() if line.strip()
    ]
    assert lines[-2:] == ["pause", "exit /b %SHINARI_SETUP_EXIT%"]
    assert 'set "SHINARI_SETUP_EXIT=%ERRORLEVEL%"' in lines
    assert (
        'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -NoPause'
        in lines
    )
