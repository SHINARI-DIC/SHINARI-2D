"""GPU setup rejects unsafe destinations before running an installer."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "gpu_qualification" / "setup_runtime.ps1"
pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell setup")


def _setup(root, cwd):
    shell = shutil.which("powershell.exe")
    if not shell:
        pytest.skip("Windows PowerShell is unavailable")
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(SCRIPT), "-RuntimeRoot", str(root), "-SkipCuda"],
        cwd=cwd, capture_output=True, timeout=30,
    )


def test_existing_unmarked_runtime_is_preserved(tmp_path):
    runtime = tmp_path / "runtime"
    scripts = runtime / "venv" / "Scripts"
    scripts.mkdir(parents=True)
    sentinel = scripts / "python.exe"
    sentinel.write_bytes(b"unrelated environment")
    result = _setup("runtime/../runtime/", tmp_path)
    assert result.returncode != 0
    assert b"marker is missing" in result.stderr
    assert sentinel.read_bytes() == b"unrelated environment"
    assert not (runtime / ".shinari-gpu-runtime").exists()


def test_trailing_separator_does_not_bypass_forbidden_root(tmp_path):
    result = _setup(str(ROOT) + "\\", tmp_path)
    assert result.returncode != 0
    assert b"dedicated subfolder" in result.stderr
