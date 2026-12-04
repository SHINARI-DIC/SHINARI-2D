"""Tests for runtime installation checks and pinned dependency versions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "verify_runtime.py"
SOURCE_COMMIT_MARKER = REPO_ROOT / "SOURCE_COMMIT"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("shinari_runtime_verifier", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_installed_lock_for_tree(verifier, source_commit_marker: Path) -> None:
    try:
        verifier.verify_python_and_distributions()
    except RuntimeError as exc:
        message = str(exc)
        version_drift_only = (
            message.startswith("dependency lock mismatch:")
            and ": missing (expected " not in message
        )
        if source_commit_marker.is_file() or not version_drift_only:
            raise

        pytest.skip(
            "direct dependency pins are checked against requirements.txt only when SOURCE_COMMIT (the exported source commit marker) is present; "
            f"runtime drift: {exc}"
        )


def test_runtime_verifier_matches_direct_dependency_pins():
    verifier = _load_verifier()
    requirement_pins = {
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    expected_pins = {
        f"{name}=={version}"
        for name, version in verifier.VALIDATED_DISTRIBUTIONS.items()
    }
    assert requirement_pins == expected_pins


def test_runtime_verifier_executes_real_dic_smoke():
    verifier = _load_verifier()
    verifier.verify_dic_backends()


def test_runtime_verifier_reads_bundled_sample_settings_and_image_count():
    verifier = _load_verifier()
    verifier.verify_bundled_sample()


def test_runtime_verifier_initializes_qt_with_offscreen_platform(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    _load_verifier().verify_gui_startup(timeout=15)


def test_runtime_verifier_rejects_unloadable_gui_platform(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "shinari_missing_platform_probe")
    with pytest.raises(RuntimeError, match="shinari_missing_platform_probe"):
        _load_verifier().verify_gui_startup(timeout=15)


def test_runtime_verifier_matches_installed_dependencies():
    verifier = _load_verifier()
    _verify_installed_lock_for_tree(verifier, SOURCE_COMMIT_MARKER)


def test_source_commit_marker_keeps_dependency_gate_strict(tmp_path):
    class DriftVerifier:
        @staticmethod
        def verify_python_and_distributions():
            raise RuntimeError("dependency lock mismatch: numpy test drift")

    marker = tmp_path / "SOURCE_COMMIT"
    marker.write_text("0" * 40 + "\n", encoding="ascii")
    verifier = DriftVerifier()

    with pytest.raises(RuntimeError, match="dependency lock mismatch"):
        _verify_installed_lock_for_tree(verifier, marker)


def test_tree_without_source_commit_does_not_hide_missing_dependency(tmp_path):
    class MissingVerifier:
        @staticmethod
        def verify_python_and_distributions():
            raise RuntimeError(
                "dependency lock mismatch: numpy: missing (expected 2.4.1)"
            )

    marker = tmp_path / "missing-SOURCE_COMMIT"
    with pytest.raises(RuntimeError, match="missing"):
        _verify_installed_lock_for_tree(MissingVerifier(), marker)
