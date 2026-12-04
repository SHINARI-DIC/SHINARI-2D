"""Active I0 files participate in cache identity while unchanged inputs reuse completed preprocessing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.core import imaging
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader
from src.core.reference_builder import ReferenceFrameConfig
from src.gui.app_window import AnalysisThread
from src.gui.batch_panel import _prepare_batch_imaging_sources
from src.gui.imaging_panel import ImagingThread
from src.gui.user_errors import background_image_message
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import I0CorrectionStep, LogTransformStep
from src.preprocess.steps.base import BackgroundImageMissingError


def _case(tmp_path, *, mode="i0"):
    yy, xx = np.mgrid[:24, :32]
    a = (2000 + 8 * xx + 3 * yy).astype(np.uint16)
    b = (a + (xx > 15) * 500 + (yy > 11) * 200).astype(np.uint16)
    raw = np.rint(b * (0.4 + 0.1 * np.random.default_rng(1202).random(a.shape))).astype(np.uint16)
    background = tmp_path / "background.tif"
    tifffile.imwrite(background, a)
    source = _series(tmp_path / "raw", raw)
    steps = [LogTransformStep()]
    if mode != "none":
        steps.insert(0, I0CorrectionStep(bg_path=str(background), enabled=mode == "i0"))
    pipeline = ProcessingPipeline(steps).to_json()
    return source, background, a, b, raw, pipeline


def _series(path, raw):
    path.mkdir()
    for index in range(3):
        tifffile.imwrite(path / f"f{index:03d}.tif", raw)
    return path


def _overwrite(path, array, *, keep_time=False):
    previous = path.stat()
    tifffile.imwrite(path, array)
    assert path.stat().st_size == previous.st_size
    os.utime(path, ns=(previous.st_atime_ns,
                      previous.st_mtime_ns if keep_time else previous.st_mtime_ns + 5_000_000_000))


def _pixels(path):
    return [tifffile.imread(item) for item in sorted(path.glob("*.tif"))]


def _assert_expected(path, raw, background):
    expected = -np.log(raw.astype(np.float64) / background.astype(np.float64))
    frames = _pixels(path)
    assert len(frames) == 3
    assert all(frame.dtype == np.float32 for frame in frames)
    assert max(float(np.max(np.abs(frame - expected))) for frame in frames) <= 1e-6


def _hash_spy(monkeypatch):
    original = imaging._full_file_sha256
    calls = []
    def digest(path, **kwargs):
        calls.append(Path(path).resolve())
        return original(path, **kwargs)
    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    return calls


def _snapshot(path):
    return {item.name: item.read_bytes() for item in path.iterdir() if item.is_file()}


@pytest.mark.parametrize("full_content", [False, True])
def test_background_overwrite_rebuilds_with_independent_expected_values(tmp_path, full_content):
    source, bg, _a, b, raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok and not first.from_cache
    name = first.out_dir
    _overwrite(bg, b)
    assert not imaging.is_cache_valid(source, pipeline, name)
    second = imaging.run_imaging(source, pipeline, full_content=full_content)
    assert second.ok and not second.from_cache
    assert second.out_dir == name == imaging.imaging_output_dir(source, pipeline)
    _assert_expected(second.out_dir, raw, b)
    assert imaging.read_manifest(second.out_dir)["dependency_sig"]["files"]


def test_unchanged_background_reuses_without_full_hash_on_second_and_third_calls(tmp_path, monkeypatch):
    source, _bg, _a, _b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    calls = _hash_spy(monkeypatch)
    for _ in range(2):
        repeated = imaging.run_imaging(source, pipeline)
        assert repeated.ok and repeated.from_cache
    assert calls == []


def test_timestamp_only_change_hashes_background_once_and_refreshes_fast_record(tmp_path, monkeypatch):
    source, bg, _a, _b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    manifest_before = (first.out_dir / imaging.MANIFEST_NAME).read_bytes()
    before = (first.out_dir / imaging.VERIFIED_STAT_NAME).read_bytes()
    stat = bg.stat()
    os.utime(bg, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    calls = _hash_spy(monkeypatch)
    repeated = imaging.run_imaging(source, pipeline)
    assert repeated.ok and repeated.from_cache
    assert calls == [bg.resolve()]
    assert (first.out_dir / imaging.MANIFEST_NAME).read_bytes() == manifest_before
    assert (first.out_dir / imaging.VERIFIED_STAT_NAME).read_bytes() != before
    refreshed = imaging._read_verified_stat(first.out_dir)
    old_record = json.loads(before)
    assert refreshed["source"] == old_record["source"]
    assert refreshed["output"] == old_record["output"]
    calls.clear()
    assert imaging.run_imaging(source, pipeline).from_cache
    assert calls == []


def test_same_size_same_time_is_an_explicit_normal_mode_blind_spot(tmp_path):
    source, bg, _a, b, raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    old_pixels = _pixels(first.out_dir)
    _overwrite(bg, b, keep_time=True)
    normal = imaging.run_imaging(source, pipeline)
    assert normal.ok and normal.from_cache
    assert all(a.tobytes() == b.tobytes() for a, b in zip(old_pixels, _pixels(normal.out_dir)))
    full = imaging.run_imaging(source, pipeline, full_content=True)
    assert full.ok and not full.from_cache
    _assert_expected(full.out_dir, raw, b)


@pytest.mark.parametrize("mode", ["i0", "disabled", "none"])
def test_legacy_dependency_absence_rebuilds_only_active_i0_once(tmp_path, monkeypatch, mode):
    source, bg, _a, _b, _raw, pipeline = _case(tmp_path, mode=mode)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    manifest_path = first.out_dir / imaging.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("dependency_sig", None)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    record_path = first.out_dir / imaging.VERIFIED_STAT_NAME
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record.pop("dependency_stat", None)
    record["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    record_path.write_text(json.dumps(record), encoding="utf-8")
    if mode != "i0":
        bg.unlink()  # An inactive I0 path is not a dependency.
    repeated = imaging.run_imaging(source, pipeline)
    assert repeated.ok and repeated.from_cache is (mode != "i0")
    calls = _hash_spy(monkeypatch)
    assert imaging.run_imaging(source, pipeline).from_cache
    assert calls == []


def test_missing_background_stops_with_existing_two_line_guidance(tmp_path):
    source, bg, _a, _b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    before = _snapshot(first.out_dir)
    bg.unlink()
    failed = imaging.run_imaging(source, pipeline)
    assert not failed.ok and not failed.from_cache
    assert isinstance(failed.error, BackgroundImageMissingError)
    guidance = background_image_message(failed.error)
    assert guidance == ("［I0 補正］の背景画像が見つかりません。\n"
                        "［背景画像］でファイルを選び直してから実行してください。")
    assert len(guidance.splitlines()) == 2
    assert _snapshot(first.out_dir) == before


def test_processed_only_input_still_adopts_without_raw_or_background(tmp_path, monkeypatch, app):
    source, bg, _a, _b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    source.rename(tmp_path / "raw_moved")
    bg.unlink()
    calls = _hash_spy(monkeypatch)
    got = []
    worker = ImagingThread(first.out_dir, pipeline)
    worker.finished_result.connect(got.append)
    worker.run()
    assert len(got) == 1 and got[0].ok and got[0].from_cache
    assert got[0].out_dir == first.out_dir
    assert calls == []


def test_background_changed_during_processing_discards_staging_and_keeps_old_cache(tmp_path):
    source, bg, _a, b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    before = _snapshot(first.out_dir)
    changed = []
    def progress(current, total):
        if not changed:
            _overwrite(bg, b)
            changed.append(True)
    failed = imaging.run_imaging(source, pipeline, use_cache=False, progress_cb=progress)
    assert changed and not failed.ok and not failed.cancelled
    assert isinstance(failed.error, imaging.ImagingUserError)
    assert _snapshot(first.out_dir) == before
    assert not list(tmp_path.glob("*.part.*"))


def test_cancel_during_background_only_check_preserves_cache(tmp_path, monkeypatch):
    source, bg, _a, _b, _raw, pipeline = _case(tmp_path)
    first = imaging.run_imaging(source, pipeline)
    assert first.ok
    before = _snapshot(first.out_dir)
    stat = bg.stat()
    os.utime(bg, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    cancelled = []
    original = imaging._full_file_sha256
    def digest(path, **kwargs):
        assert Path(path).resolve() == bg.resolve()
        cancelled.append(True)
        return original(path, **kwargs)
    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    result = imaging.run_imaging(source, pipeline, cancel=lambda: bool(cancelled))
    assert result.cancelled and not result.ok
    assert _snapshot(first.out_dir) == before


def test_integrated_target_and_separate_reference_refresh_to_identical_pixels(tmp_path, monkeypatch, app):
    source, bg, _a, b, raw, pipeline = _case(tmp_path)
    reference = _series(tmp_path / "reference", raw)
    assert imaging.run_imaging(source, pipeline).ok
    assert imaging.run_imaging(reference, pipeline).ok
    _overwrite(bg, b)
    got = []
    target = ImagingThread(source, pipeline)
    target.finished_result.connect(got.append)
    target.run()
    assert len(got) == 1 and got[0].ok and not got[0].from_cache
    original = imaging.run_imaging
    calls = []
    def run(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result
    monkeypatch.setattr(imaging, "run_imaging", run)
    loader = ImageLoader(str(source))
    worker = AnalysisThread(loader, DICParameters(global_motion_comp=False),
        ref_config=ReferenceFrameConfig(enabled=True, use_range=True, source_path=str(reference), ref_start=0, ref_end=1),
        reference_pipeline_json=pipeline)
    try:
        assert worker._preprocess_separate_reference_source()
        assert len(calls) == 1 and calls[0].ok and not calls[0].from_cache
        _assert_expected(got[0].out_dir, raw, b)
        _assert_expected(calls[0].out_dir, raw, b)
        assert all(a.tobytes() == b.tobytes() for a, b in zip(_pixels(got[0].out_dir), _pixels(calls[0].out_dir)))
    finally:
        loader.close()


def test_batch_route_refreshes_same_background_path(tmp_path, monkeypatch):
    source, bg, _a, b, raw, pipeline = _case(tmp_path)
    assert imaging.run_imaging(source, pipeline).ok
    _overwrite(bg, b)
    original = imaging.run_imaging
    calls = []
    def run(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result
    monkeypatch.setattr(imaging, "run_imaging", run)
    output, reference = _prepare_batch_imaging_sources(source, None,
        {"imaging": {"enabled": True, "pipeline": json.loads(pipeline)}})
    assert reference is None
    assert len(calls) == 1 and calls[0].ok and not calls[0].from_cache
    assert output == calls[0].out_dir
    _assert_expected(output, raw, b)
