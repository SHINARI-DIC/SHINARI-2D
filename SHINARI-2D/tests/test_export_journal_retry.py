"""Export journals tolerate only bounded transient Windows replacement denial."""

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core import io_handler


def _denied(winerror):
    error = PermissionError(errno.EACCES, "injected journal replacement denial")
    if winerror is not None:
        error.winerror = winerror
    return error


def _inject(monkeypatch, phase, winerror, *, permanent=False):
    original = io_handler.os.replace
    failed_paths, sleeps = [], []
    error = _denied(winerror)

    def replace(source, destination):
        source = Path(source)
        if source.name.endswith(".journal.tmp"):
            payload = json.loads(source.read_text(encoding="utf8"))
            if payload["phase"] == phase and (permanent or not failed_paths):
                failed_paths.append((source, Path(destination), source.read_bytes()))
                raise error
        return original(source, destination)

    monkeypatch.setattr(io_handler.os, "replace", replace)
    monkeypatch.setattr(io_handler.time, "sleep", sleeps.append)
    return failed_paths, sleeps, error


@pytest.mark.skipif(os.name != "nt", reason="Windows journal denial retry")
@pytest.mark.parametrize("phase", ["prepared", "committed"])
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_transient_journal_denial_commits_once_without_replaying_writer(tmp_path, monkeypatch, phase, winerror):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    writes = []
    failed, sleeps, _ = _inject(monkeypatch, phase, winerror)

    def write(path):
        writes.append(path)
        path.write_bytes(b"new generation")

    io_handler.atomic_write_file_set([(target, write)])
    assert target.read_bytes() == b"new generation"
    assert len(writes) == len(failed) == 1
    assert sleeps == [0.05]
    assert not list(tmp_path.glob(".shinari-export-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows journal denial retry")
@pytest.mark.parametrize("phase", ["prepared", "committed"])
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_permanent_journal_denial_is_bounded_and_restores_old_generation(tmp_path, monkeypatch, phase, winerror):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    failed, sleeps, error = _inject(monkeypatch, phase, winerror, permanent=True)
    with pytest.raises(PermissionError) as caught:
        io_handler.atomic_write_file_set([(target, lambda p: p.write_bytes(b"new generation"))])
    assert caught.value is error
    assert len(failed) == 4
    assert all(record == failed[0] for record in failed)
    assert sleeps == [0.05, 0.10, 0.20]
    assert sum(sleeps) < 0.36
    assert target.read_bytes() == b"old generation"
    assert not list(tmp_path.glob(".shinari-export-*"))


@pytest.mark.parametrize("winerror", [None, 2, 17])
def test_other_journal_errors_are_immediate(tmp_path, monkeypatch, winerror):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    failed, sleeps, error = _inject(monkeypatch, "committed", winerror, permanent=True)
    with pytest.raises(PermissionError) as caught:
        io_handler.atomic_write_file_set([(target, lambda p: p.write_bytes(b"new generation"))])
    assert caught.value is error
    assert len(failed) == 1
    assert sleeps == []
    assert target.read_bytes() == b"old generation"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_non_windows_journal_denial_is_not_retried(tmp_path, monkeypatch):
    proxy = SimpleNamespace(**vars(os))
    proxy.name = "posix"
    monkeypatch.setattr(io_handler, "os", proxy)
    attempts, sleeps = [], []
    error = _denied(5)

    def refuse(source, destination):
        attempts.append((source, destination))
        raise error

    monkeypatch.setattr(proxy, "replace", refuse)
    monkeypatch.setattr(io_handler.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError) as caught:
        io_handler._write_export_journal(tmp_path / "journal.json", {"transaction_id": "a" * 32})
    assert caught.value is error
    assert len(attempts) == 1
    assert sleeps == []
    assert not list(tmp_path.glob("*.journal.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Windows journal denial retry")
@pytest.mark.parametrize("phase", ["prepared", "committed"])
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_journal_retries_log_each_attempt_error_and_phase(
    tmp_path, monkeypatch, caplog, phase, winerror,
):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    failed, sleeps, error = _inject(monkeypatch, phase, winerror, permanent=True)

    with caplog.at_level("WARNING", logger=io_handler.__name__):
        with pytest.raises(PermissionError) as caught:
            io_handler.atomic_write_file_set([
                (target, lambda path: path.write_bytes(b"new generation")),
            ])

    assert caught.value is error
    records = [record for record in caplog.records
               if record.name == io_handler.__name__]
    assert [record.levelname for record in records] == ["WARNING"] * 3
    assert [record.getMessage() for record in records] == [
        f"Retrying export journal replacement: retry={attempt}/3 "
        f"winerror={winerror} phase={phase}"
        for attempt in (1, 2, 3)
    ]
    assert len(failed) == 4
    assert sleeps == [0.05, 0.10, 0.20]
    assert target.read_bytes() == b"old generation"


@pytest.mark.parametrize("step", ["target_to_backup", "staged_to_target"])
def test_output_generation_replacement_denial_is_not_retried(
    tmp_path, monkeypatch, step,
):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    original_replace = io_handler.os.replace
    error = _denied(5)
    denied, sleeps = [], []

    def replace(source, destination):
        source, destination = Path(source), Path(destination)
        is_target_backup = source == target and destination.suffix == ".bak"
        is_staged_target = (
            destination == target and source.name.endswith(".tmp.csv")
        )
        selected = (is_target_backup if step == "target_to_backup"
                    else is_staged_target)
        if selected and not denied:
            denied.append((source, destination))
            raise error
        return original_replace(source, destination)

    monkeypatch.setattr(io_handler.os, "replace", replace)
    monkeypatch.setattr(io_handler.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError) as caught:
        io_handler.atomic_write_file_set([
            (target, lambda path: path.write_bytes(b"new generation")),
        ])

    assert caught.value is error
    assert len(denied) == 1
    assert sleeps == []
    assert target.read_bytes() == b"old generation"
    assert not list(tmp_path.glob(".shinari-export-*"))
