"""Portable verification must not create or erase data inside the delivery."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.conftest import _validate_test_basetemp


def _product(root: Path, *, development: bool = False) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "src/version.py").write_text('__version__ = "0.0.0"\n')
    (root / "Start_SHINARI-2D.bat").write_text("@echo off\n")
    if development:
        # Git worktrees have a .git file instead of a directory.
        (root / ".git").write_text("gitdir: unused-for-this-test\n")
    return root


@pytest.mark.parametrize("relative", [False, True])
def test_portable_basetemp_rejected_before_existing_data_is_touched(
    tmp_path, monkeypatch, relative,
):
    product = _product(tmp_path / "delivery")
    temporary = product / "work/pt"
    temporary.mkdir(parents=True)
    sentinel = temporary / "existing.txt"
    sentinel.write_bytes(b"retain this data")
    monkeypatch.chdir(product)
    argument = "work/pt" if relative else str(temporary)
    with pytest.raises(pytest.UsageError, match="outside the Portable"):
        _validate_test_basetemp(product, argument)
    assert sentinel.read_bytes() == b"retain this data"


def test_development_worktree_allows_dedicated_internal_basetemp(tmp_path):
    product = _product(tmp_path / "development", development=True)
    _validate_test_basetemp(product, str(product / "work/pt"))


def test_portable_allows_default_and_separate_temp_without_creating_it(tmp_path):
    product = _product(tmp_path / "delivery")
    temporary = tmp_path / "pt"
    _validate_test_basetemp(product, None)
    _validate_test_basetemp(product, str(temporary))
    assert not temporary.exists()


def test_portable_parent_is_not_an_acceptable_temporary_directory(tmp_path):
    product = _product(tmp_path / "delivery")
    with pytest.raises(pytest.UsageError, match="one of its parents"):
        _validate_test_basetemp(product, str(tmp_path))


@pytest.mark.parametrize("development,inside,expected_exit", [
    (False, True, pytest.ExitCode.USAGE_ERROR),
    (False, False, pytest.ExitCode.OK),
    (True, True, pytest.ExitCode.OK),
])
def test_real_pytest_checks_workspace_before_clearing_basetemp(
    tmp_path, development, inside, expected_exit,
):
    product = _product(tmp_path / "delivery", development=development)
    tests = product / "tests"
    tests.mkdir()
    shutil.copy2(Path(__file__).with_name("conftest.py"), tests / "conftest.py")
    (product / "pytest.ini").write_text("[pytest]\n")
    (tests / "test_probe.py").write_text(
        "import pytest\n"
        "@pytest.fixture(autouse=True)\n"
        "def _isolated_app_preferences():\n"
        "    pass\n"
        "def test_probe(tmp_path):\n"
        "    (tmp_path / 'created.txt').write_text('ok')\n",
        encoding="utf-8",
    )
    temporary = (product if inside else tmp_path) / "pt"
    temporary.mkdir()
    sentinel = temporary / "existing.txt"
    sentinel.write_bytes(b"must survive rejected pytest invocation")
    environment = dict(os.environ)
    environment.pop("PYTEST_ADDOPTS", None)
    environment["PYTHONUTF8"] = "1"
    environment["QT_QPA_PLATFORM"] = "offscreen"
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider",
         "tests/test_probe.py", "-q", "--basetemp", str(temporary)],
        cwd=product, env=environment, capture_output=True, text=True,
        encoding="utf-8", timeout=60,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == expected_exit, output
    if expected_exit == pytest.ExitCode.USAGE_ERROR:
        assert "outside the Portable" in output
        assert sentinel.read_bytes() == b"must survive rejected pytest invocation"
        assert not tuple(temporary.rglob("created.txt"))
    else:
        assert "1 passed" in output
        assert tuple(temporary.rglob("created.txt"))
