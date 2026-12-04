"""Cancellation protects input and completed caches during full-content checks."""
import ast
import json
import os
from pathlib import Path
import numpy as np
import pytest
import tifffile
from src.core import imaging
from src.gui.imaging_panel import ImagingThread


def pipeline_json():
    return json.dumps({"schema_version": "1.0", "steps": [{"name": "gaussian_blur", "enabled": True, "params": {"sigma": 1.0}}]})


def make_input(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    for index in range(3):
        tifffile.imwrite(source / f"frame{index}.tif", np.arange(64, dtype=np.float32).reshape(8, 8) + index)
    return source


def snapshot(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_hash_checks_cancel_between_megabyte_reads(tmp_path):
    source = tmp_path / "large.bin"
    source.write_bytes(b"x" * (4 * 1024 * 1024))
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        return calls == 3
    with pytest.raises(imaging.ImagingCancelledError):
        imaging._full_file_sha256(source, cancel=cancel)
    assert calls == 3


def test_cancel_during_cache_inventory_does_not_recompute_or_modify_cache(tmp_path, monkeypatch):
    source = make_input(tmp_path)
    pipeline = pipeline_json()
    result = imaging.run_imaging(source, pipeline)
    assert result.ok
    before = snapshot(tmp_path)
    cancelled = False
    original = imaging._full_file_sha256
    def digest(path, **kwargs):
        nonlocal cancelled
        if Path(path).parent == result.out_dir:
            cancelled = True
        return original(path, **kwargs)
    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    # The cache identity parses the settings, which is not processing.
    settings_hash = imaging.pipeline_sha256(pipeline)
    monkeypatch.setattr(imaging, "pipeline_sha256", lambda _pipeline: settings_hash)
    monkeypatch.setattr(imaging, "load_pipeline_from_json", lambda *args: pytest.fail("cancelled validation must not start processing"))
    stages = []
    stopped = imaging.run_imaging(source, pipeline, full_content=True, cancel=lambda: cancelled, status_cb=stages.append)
    assert stopped.cancelled and not stopped.ok
    assert snapshot(tmp_path) == before
    assert stages


def test_cancel_during_export_inventory_discards_only_staging(tmp_path):
    source = make_input(tmp_path)
    before = snapshot(tmp_path)
    cancelled = False
    def status(text):
        nonlocal cancelled
        if text == "書き出した画像の内容を確認中…":
            cancelled = True
    result = imaging.run_imaging(source, pipeline_json(), cancel=lambda: cancelled, status_cb=status)
    assert result.cancelled and not result.ok
    assert snapshot(tmp_path) == before
    assert not list(tmp_path.glob("*.part.*"))


def test_orphan_cancel_is_not_cache_invalid_and_never_runs_processing(tmp_path, monkeypatch, app):
    source = make_input(tmp_path)
    pipeline = pipeline_json()
    result = imaging.run_imaging(source, pipeline)
    source.rename(tmp_path / "moved")
    frame = next(result.out_dir.glob("*.tif"))
    stat = frame.stat()
    os.utime(frame, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    before = snapshot(result.out_dir)
    worker = ImagingThread(result.out_dir, pipeline)
    emitted = []
    worker.finished_result.connect(emitted.append)
    original = imaging._full_file_sha256
    def digest(path, **kwargs):
        worker.stop()
        return original(path, **kwargs)
    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    monkeypatch.setattr(imaging, "run_imaging", lambda *args, **kwargs: pytest.fail("orphan validation cancellation must not process"))
    worker.run()
    assert len(emitted) == 1 and emitted[0].cancelled
    assert emitted[0].error is None
    assert snapshot(result.out_dir) == before


def test_gui_cache_checks_are_delegated_to_worker():
    tree = ast.parse(Path("src/gui/app_window.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for name in ("_start_imaging_stage", "_continue_preprocessed_reference_preview"):
        calls = [node for node in ast.walk(functions[name]) if isinstance(node, ast.Call)]
        assert not any(isinstance(node.func, ast.Attribute) and node.func.attr in {"is_cache_valid", "source_signature", "_output_inventory_matches"} for node in calls)



def test_orphan_modified_inventory_is_rejected_before_any_processing(tmp_path, monkeypatch, app):
    source = make_input(tmp_path)
    pipeline = pipeline_json()
    result = imaging.run_imaging(source, pipeline)
    source.rename(tmp_path / "moved")
    frame = next(result.out_dir.glob("*.tif"))
    frame.write_bytes(frame.read_bytes() + b"changed")
    worker = ImagingThread(result.out_dir, pipeline)
    emitted = []
    worker.finished_result.connect(emitted.append)
    monkeypatch.setattr(imaging, "run_imaging", lambda *args, **kwargs: pytest.fail("invalid orphan must never be reprocessed"))
    worker.run()
    assert len(emitted) == 1 and not emitted[0].ok and not emitted[0].cancelled
    assert isinstance(emitted[0].error, imaging.OrphanedImagingOutputError)


def test_valid_orphan_is_adopted_only_after_full_inventory_check(tmp_path, monkeypatch, app):
    source = make_input(tmp_path)
    pipeline = pipeline_json()
    result = imaging.run_imaging(source, pipeline)
    source.rename(tmp_path / "moved")
    worker = ImagingThread(result.out_dir, pipeline)
    emitted = []
    worker.finished_result.connect(emitted.append)
    checked = []
    original = imaging._full_file_sha256
    def digest(path, **kwargs):
        checked.append(Path(path).name)
        return original(path, **kwargs)
    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    monkeypatch.setattr(imaging, "run_imaging", lambda *args, **kwargs: pytest.fail("valid orphan must not be processed again"))
    worker.run()
    assert len(emitted) == 1 and emitted[0].ok and emitted[0].from_cache
    assert len(checked) == 0
    assert emitted[0].out_dir == result.out_dir
    (result.out_dir / imaging.VERIFIED_STAT_NAME).unlink()
    emitted.clear()
    worker.run()
    assert len(emitted) == 1 and emitted[0].ok and emitted[0].from_cache
    assert len(checked) == 3
    assert emitted[0].out_dir == result.out_dir
