"""Tests for logging fallbacks and startup-error notifications."""
from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import pytest

from src import main as main_module
from src.gui.user_errors import ANALYSIS, STARTUP, user_error_message
from src.i18n import get_language, set_language


@pytest.mark.parametrize("no_console", [False, True])
def test_unwritable_log_uses_fallback_handler(monkeypatch, tmp_path, no_console):
    monkeypatch.setattr(main_module.tempfile, "gettempdir", lambda: str(tmp_path))
    if no_console:
        monkeypatch.setattr(sys, "stderr", None)

    def denied(*_args, **_kwargs):
        raise PermissionError("injected log-file access denial")

    handlers = []
    monkeypatch.setattr(logging, "FileHandler", denied)
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: handlers.extend(kw["handlers"]))
    assert main_module._configure_logging() is None
    assert len(handlers) == 1
    assert isinstance(handlers[0], logging.NullHandler if no_console else logging.StreamHandler)


def test_missing_temporary_folder_returns_no_log_path(monkeypatch):
    def missing():
        raise FileNotFoundError("no writable temporary folder")

    monkeypatch.setattr(main_module.tempfile, "gettempdir", missing)
    monkeypatch.setattr(logging, "basicConfig", lambda **_kwargs: None)
    assert main_module._configure_logging() is None


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("error", [ImportError("private DLL detail"), ModuleNotFoundError("private module")])
def test_missing_component_gives_repair_step(language, error):
    old_language = get_language()
    try:
        set_language(language)
        message = user_error_message(error, context=STARTUP)
        assert "setup.bat" in message
        assert "private" not in message
        assert message.count("\n") == 1
        assert ("必要な部品" in message) if language == "ja" else ("required application component" in message)
    finally:
        set_language(old_language)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_startup_memory_error_does_not_ask_to_reduce_an_input_range(language):
    old_language = get_language()
    try:
        set_language(language)
        message = user_error_message(MemoryError(), context=STARTUP)
        assert message.count("\n") == 1
        assert "SHINARI-2D" in message
        assert ("起動に必要なメモリ" in message) if language == "ja" else ("not enough memory to start SHINARI-2D" in message)
        assert ("入力範囲" not in message) if language == "ja" else ("input range" not in message)
        analysis = user_error_message(MemoryError(), context=ANALYSIS)
        assert ("入力範囲を小さく" in analysis) if language == "ja" else ("Reduce the input range" in analysis)
    finally:
        set_language(old_language)


def test_startup_failure_uses_native_message_before_qt(monkeypatch, tmp_path):
    import ctypes

    def fail():
        raise ImportError("private missing component")

    shown = []
    marker = tmp_path / "notified.marker"
    monkeypatch.setenv("SHINARI_STARTUP_ERROR_NOTIFIED_FILE", str(marker))
    monkeypatch.setattr(main_module, "main", fail)
    monkeypatch.setattr(main_module, "QApplication", SimpleNamespace(instance=lambda: None))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=SimpleNamespace(
        MessageBoxW=lambda *args: shown.append(args) or 1,
    )), raising=False)
    assert main_module._run_entrypoint() == 1
    assert len(shown) == 1
    assert "setup.bat" in shown[0][1]
    assert "private" not in shown[0][1]
    assert marker.read_text(encoding="ascii") == "notified\n"


def test_optional_analysis_import_does_not_promise_setup_will_install_it():
    message = user_error_message(ImportError("optional backend absent"), context=ANALYSIS)
    assert "setup.bat" not in message
    assert "optional backend" not in message


def test_startup_failure_marks_only_successful_notification(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("injected startup failure")

    def cannot_notify(*_args):
        raise RuntimeError("no working display")

    marker = tmp_path / "notified.marker"
    monkeypatch.setenv("SHINARI_STARTUP_ERROR_NOTIFIED_FILE", str(marker))
    monkeypatch.setattr(main_module, "main", fail)
    monkeypatch.setattr(main_module, "QApplication", SimpleNamespace(instance=lambda: object()))
    monkeypatch.setattr(main_module.QMessageBox, "critical", cannot_notify)
    assert main_module._run_entrypoint() == 1
    assert not marker.exists()


def test_successful_notification_preserves_existing_marker(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("injected startup failure")

    marker = tmp_path / "notified.marker"
    marker.write_text("keep existing content", encoding="ascii")
    monkeypatch.setenv("SHINARI_STARTUP_ERROR_NOTIFIED_FILE", str(marker))
    monkeypatch.setattr(main_module, "main", fail)
    monkeypatch.setattr(main_module, "QApplication", SimpleNamespace(instance=lambda: object()))
    monkeypatch.setattr(main_module.QMessageBox, "critical", lambda *_args: None)
    assert main_module._run_entrypoint() == 1
    assert marker.read_text(encoding="ascii") == "keep existing content"


def test_normal_application_exit_is_not_reported_as_startup_failure(monkeypatch):
    def finish():
        raise SystemExit(0)

    monkeypatch.setattr(main_module, "main", finish)
    with pytest.raises(SystemExit) as exited:
        main_module._run_entrypoint()
    assert exited.value.code == 0
