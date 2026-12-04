"""Test image preprocessing, caches, and digital image correlation (DIC) integration.

Temporary synthetic images exercise processing, panel settings, and the
preprocessing-to-DIC path. The aip_ identifiers denote image-processing APIs.
"""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtWidgets import QMessageBox

from src.core import imaging
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader
from src.core.reference_builder import (
    ReferenceFrameConfig,
    build_reference_from_config,
)
from src.gui.app_window import AnalysisThread


@pytest.fixture
def speckle_folder(tmp_path):
    """Create eight synthetic TIF frames translated by 0.4 px horizontally and 0.2 px vertically per frame."""
    rng = np.random.default_rng(42)
    base = (rng.random((96, 96)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    src = tmp_path / "raw"
    src.mkdir()
    for i in range(8):
        M = np.float32([[1, 0, i * 0.4], [0, 1, i * 0.2]])
        img = cv2.warpAffine(base, M, (96, 96))
        cv2.imwrite(str(src / f"frame_{i:03d}.tif"), img)
    return src


def _simple_pipeline_json(sigma: float = 1.0) -> str:
    return json.dumps({
        "schema_version": "1.0",
        "steps": [
            {"name": "gaussian_blur", "enabled": True,
             "params": {"sigma": sigma, "truncate": 3.0}},
            {"name": "bc_adjust", "enabled": True,
             "params": {"roi_x": 0, "roi_y": 0, "roi_width": 0,
                        "roi_height": 0, "ref_slice": 0}},
        ],
    })


def _write_completed_cache(source, index: int, *, marker="preprocessed"):
    cache = source.parent / f"{source.name}_{marker}_{index:012x}"
    cache.mkdir()
    (cache / imaging.MANIFEST_NAME).write_text(json.dumps({
        "version": 1,
        "completed": True,
        "source": str(source.resolve()),
        "source_sig": imaging.source_signature(source),
        "pipeline_sha256": f"{index:064x}",
        "n_frames": 1,
    }), encoding="utf-8")
    os.utime(cache, (1000.0 + index, 1000.0 + index))
    return cache


# ----------------------------------------------------------
# core: run_imaging
# ----------------------------------------------------------

def test_old_completed_caches_keep_live_loader_lease(speckle_folder):
    caches = [_write_completed_cache(speckle_folder, i) for i in range(4)]
    lease = imaging.acquire_imaging_cache_lease(caches[0])
    assert lease is not None and lease.exists()

    removed = imaging.cleanup_old_imaging_caches(
        speckle_folder,
        keep=(caches[-1],),
        max_completed=0,
        min_age_seconds=0.0,
        now=2_000_000_000.0,
    )

    assert caches[0].is_dir(), "a live loader lease must protect its cache"
    assert caches[-1].is_dir(), "the current/newest cache must be retained"
    assert set(removed) == {caches[1], caches[2]}
    imaging.release_imaging_cache_lease(lease)

    removed = imaging.cleanup_old_imaging_caches(
        speckle_folder,
        keep=(caches[-1],),
        max_completed=0,
        min_age_seconds=0.0,
        now=2_000_000_000.0,
    )
    assert removed == [caches[0]]
    assert not caches[0].exists()


def test_image_loader_releases_completed_cache_lease(speckle_folder):
    cache = _write_completed_cache(speckle_folder, 99)
    cv2.imwrite(str(cache / "frame_000.tif"), np.zeros((8, 8), np.uint8))

    loader = ImageLoader.from_folder(str(cache))
    leases = list(cache.glob(".lease.*"))
    assert len(leases) == 1
    loader.close()
    assert list(cache.glob(".lease.*")) == []


def test_moved_processed_folder_uses_only_its_local_lock(speckle_folder, tmp_path):
    cache = _write_completed_cache(speckle_folder, 99)
    cv2.imwrite(str(cache / "frame_000.tif"), np.full((8, 8), 25, np.uint8))
    path = cache / imaging.MANIFEST_NAME
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["source"] = str(tmp_path / "absent_original_parent" / "raw")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    loader = ImageLoader.from_folder(str(cache))
    try:
        assert loader.total_frames() == 1
        if os.name == "nt":
            assert not list(cache.glob(".lease.*"))
            with pytest.raises(PermissionError):
                cache.rename(cache.with_name("in_use"))
        else:
            assert list(cache.glob(".lease.*"))
    finally:
        loader.close()
    assert not (tmp_path / "absent_original_parent").exists()


def test_old_completed_cache_cleanup_keeps_newest_and_grace_period(
        speckle_folder):
    caches = [_write_completed_cache(speckle_folder, i) for i in range(6)]
    now = 2_000_000_000.0
    # The oldest three are eligible; the newest three are retained.
    # The last two are also within the 24-hour grace period.
    mtimes = [
        now - 200_000,
        now - 190_000,
        now - 180_000,
        now - 170_000,
        now - 100,
        now - 10,
    ]
    for cache, modified in zip(caches, mtimes):
        os.utime(cache, (modified, modified))

    removed = imaging.cleanup_old_imaging_caches(
        speckle_folder,
        max_completed=3,
        min_age_seconds=24 * 60 * 60,
        now=now,
    )

    assert set(removed) == set(caches[:3])
    assert all(not cache.exists() for cache in caches[:3])
    assert all(cache.is_dir() for cache in caches[3:])


def test_old_completed_cache_cleanup_ignores_unverified_directories(
        speckle_folder):
    cache = _write_completed_cache(speckle_folder, 1)
    wrong_source = _write_completed_cache(speckle_folder, 2)
    manifest_path = wrong_source / imaging.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source"] = str((speckle_folder.parent / "other").resolve())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    legacy = speckle_folder.parent / f"{speckle_folder.name}_aip"
    legacy.mkdir()
    legacy_hashed = _write_completed_cache(
        speckle_folder, 3, marker="aip"
    )
    legacy_tombstone_source = _write_completed_cache(
        speckle_folder, 4, marker="aip"
    )
    legacy_tombstone = legacy_tombstone_source.with_name(
        f"{legacy_tombstone_source.name}.delete.999.{'a' * 32}"
    )
    legacy_tombstone_source.rename(legacy_tombstone)
    now = 2_000_000_000.0
    for path in (cache, wrong_source, legacy, legacy_hashed, legacy_tombstone):
        os.utime(path, (now - 200_000, now - 200_000))

    removed = imaging.cleanup_old_imaging_caches(
        speckle_folder,
        max_completed=0,
        min_age_seconds=0.0,
        now=now,
    )

    assert removed == [cache]
    assert wrong_source.is_dir()
    assert legacy.is_dir()
    assert legacy_hashed.is_dir()
    assert legacy_tombstone.is_dir()
    assert imaging.is_imaging_work_directory(legacy_tombstone)

def test_run_imaging_produces_tiff_folder_and_manifest(speckle_folder):
    pj = _simple_pipeline_json()
    result = imaging.run_imaging(speckle_folder, pj)
    assert result.ok and not result.cancelled
    assert result.n_frames == 8
    out = result.out_dir
    assert out == imaging.imaging_output_dir(speckle_folder, pj)
    assert out is not None and out.name.startswith("raw_preprocessed_")
    assert len(list(out.glob("*.tif"))) == 8
    m = imaging.read_manifest(out)
    assert m is not None and m["completed"] and m["n_frames"] == 8
    inventory = m["output_inventory"]
    assert len(inventory["files"]) == 8
    assert all(len(record["content_sha256"]) == 64 for record in inventory["files"])
    # Check that the manifest records the brightness/contrast display range.
    assert m["bc_min"] is not None and m["bc_max"] is not None
    # No unique staging folder (.part.<pid>.<thread>.<uuid>) remains.
    assert not list(out.parent.glob(f"{out.name}.part.*"))


def test_run_imaging_reports_an_uncreatable_output_location(
        speckle_folder, monkeypatch):
    """A read-only or full input location is a reported failure, not a crash."""
    from src.preprocess import exporters

    def refuse(self, *_args, **_kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(exporters.TiffFolderWriter, "__init__", refuse)
    result = imaging.run_imaging(speckle_folder, _simple_pipeline_json())
    assert not result.ok and not result.cancelled
    assert isinstance(result.error, PermissionError)
    assert "出力先を作成できません" in result.message
    assert len(result.message.splitlines()) == 2
    assert not list(speckle_folder.parent.glob("*.part.*"))


def test_run_imaging_rejects_source_as_output_without_touching_input(
        speckle_folder):
    before = {
        path.name: path.read_bytes()
        for path in sorted(speckle_folder.iterdir())
    }

    result = imaging.run_imaging(
        speckle_folder,
        _simple_pipeline_json(),
        out_dir=speckle_folder,
    )

    assert not result.ok
    assert "親子関係" in result.message
    assert {
        path.name: path.read_bytes()
        for path in sorted(speckle_folder.iterdir())
    } == before
    assert list(speckle_folder.parent.glob(f"{speckle_folder.name}.part.*")) == []


def test_run_imaging_rejects_unowned_existing_destination(speckle_folder):
    destination = speckle_folder.parent / "existing_user_folder"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_bytes(b"user-owned")

    result = imaging.run_imaging(
        speckle_folder,
        _simple_pipeline_json(),
        out_dir=destination,
    )

    assert not result.ok
    assert "既存の画像処理キャッシュではない" in result.message
    assert sentinel.read_bytes() == b"user-owned"
    assert list(destination.parent.glob(f"{destination.name}.part.*")) == []


def test_run_imaging_output_loadable_by_shinari_loader(speckle_folder):
    result = imaging.run_imaging(speckle_folder, _simple_pipeline_json())
    assert result.ok
    loader = ImageLoader(str(result.out_dir))
    try:
        assert loader.total_frames() == 8
        f0 = loader.get_frame(0)
        assert f0 is not None and f0.dtype == np.uint8
        assert f0.shape == (96, 96)
    finally:
        loader.close()


def test_run_imaging_cache_reuse_and_invalidation(speckle_folder):
    pj = _simple_pipeline_json(sigma=1.0)
    r1 = imaging.run_imaging(speckle_folder, pj)
    assert r1.ok and not r1.from_cache
    # same source, same pipeline -> cache is reused
    r2 = imaging.run_imaging(speckle_folder, pj)
    assert r2.ok and r2.from_cache
    # Changed pipeline -> a separate immutable cache is created.  The first
    # settings remain reusable instead of being replaced in place.
    pj2 = _simple_pipeline_json(sigma=2.0)
    assert not imaging.is_cache_valid(speckle_folder, pj2, r1.out_dir)
    r3 = imaging.run_imaging(speckle_folder, pj2)
    assert r3.ok and not r3.from_cache
    assert r3.out_dir != r1.out_dir
    assert imaging.is_cache_valid(speckle_folder, pj, r1.out_dir)
    assert imaging.is_cache_valid(speckle_folder, pj2, r3.out_dir)
    # changed source (frame added) -> cache invalidated
    extra = np.zeros((96, 96), np.uint8)
    cv2.imwrite(str(speckle_folder / "frame_099.tif"), extra)
    assert not imaging.is_cache_valid(speckle_folder, pj2, r3.out_dir)


def test_cache_inventory_rejects_truncated_completed_folder(speckle_folder):
    pipeline_json = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline_json)
    assert first.ok and first.out_dir is not None
    cache = first.out_dir
    frames = sorted(cache.glob("*.tif"))
    assert len(frames) == 8

    for frame in frames[2:]:
        frame.unlink()

    assert not imaging.is_cache_valid(speckle_folder, pipeline_json, cache)
    rebuilt = imaging.run_imaging(speckle_folder, pipeline_json)
    assert rebuilt.ok and not rebuilt.from_cache
    assert rebuilt.out_dir == cache
    assert len(list(cache.glob("*.tif"))) == 8
    manifest = imaging.read_manifest(cache)
    assert manifest is not None
    assert len(manifest["output_inventory"]["files"]) == 8


def test_active_completed_cache_is_not_replaced_when_source_changes(
        speckle_folder):
    pipeline_json = _simple_pipeline_json(sigma=1.0)
    first = imaging.run_imaging(speckle_folder, pipeline_json)
    assert first.ok and first.out_dir is not None
    cache = first.out_dir
    manifest_before = (cache / imaging.MANIFEST_NAME).read_bytes()
    first_tiff = sorted(cache.glob("*.tif"))[0]
    tiff_before = first_tiff.read_bytes()

    loader = ImageLoader.from_folder(str(cache))
    try:
        loaded_before = loader.get_frame(0).copy()
        source_frame = sorted(speckle_folder.glob("*.tif"))[0]
        source_stat = source_frame.stat()
        changed = np.full((96, 96), 255, np.uint8)
        assert cv2.imwrite(str(source_frame), changed)
        os.utime(
            source_frame,
            ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 2_000_000_000),
        )

        replacement = imaging.run_imaging(speckle_folder, pipeline_json)

        assert not replacement.ok
        assert cache.is_dir()
        assert (cache / imaging.MANIFEST_NAME).read_bytes() == manifest_before
        assert first_tiff.read_bytes() == tiff_before
        assert list(cache.glob(".lease.*"))
        assert np.array_equal(loader.get_frame(0), loaded_before)
    finally:
        loader.close()


def test_source_signature_detects_same_size_same_mtime_content_change(tmp_path):
    source = tmp_path / "same_metadata"
    source.mkdir()
    frame = source / "frame_000.bmp"
    # Change a byte at a fixed pixel offset while preserving file size and mtime.
    # The content change must invalidate the cache.
    assert cv2.imwrite(str(frame), np.zeros((256, 256), np.uint8))
    original_stat = frame.stat()
    pipeline_json = _simple_pipeline_json(sigma=1.0)

    signature_before = imaging.source_signature(source)
    first = imaging.run_imaging(source, pipeline_json)
    assert first.ok and first.out_dir is not None

    changed = bytearray(frame.read_bytes())
    pixel_offset = int.from_bytes(changed[10:14], byteorder="little")
    changed[pixel_offset + 12_000] ^= 0x01
    frame.write_bytes(changed)
    assert frame.stat().st_size == original_stat.st_size
    os.utime(
        frame,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )

    signature_after = imaging.source_signature(source)
    assert signature_after != signature_before
    assert not imaging.is_cache_valid(source, pipeline_json, first.out_dir)

    # The normal metadata path intentionally cannot detect this change.
    reused = imaging.run_imaging(source, pipeline_json)
    assert reused.ok and reused.from_cache
    second = imaging.run_imaging(source, pipeline_json, full_content=True)
    assert second.ok and not second.from_cache
    assert imaging.read_manifest(second.out_dir)["source_sig"] == signature_after


def test_metadata_only_legacy_source_signature_is_refreshed(speckle_folder):
    pipeline_json = _simple_pipeline_json(sigma=1.0)
    first = imaging.run_imaging(speckle_folder, pipeline_json)
    assert first.ok and first.out_dir is not None

    manifest_path = first.out_dir / imaging.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = manifest["source_sig"]
    manifest["source_sig"] = {
        "kind": "folder",
        "n_files": current["n_files"],
        "total_bytes": current["total_bytes"],
        "mtime": current["mtime"],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert not imaging.is_cache_valid(
        speckle_folder, pipeline_json, first.out_dir
    )
    refreshed = imaging.run_imaging(speckle_folder, pipeline_json)
    assert refreshed.ok and not refreshed.from_cache
    refreshed_signature = imaging.read_manifest(refreshed.out_dir)["source_sig"]
    assert refreshed_signature["signature_version"] == 3
    assert len(refreshed_signature["content_sha256"]) == 64


def test_pipeline_specific_cache_paths_do_not_replace_each_other(speckle_folder):
    pj1 = _simple_pipeline_json(sigma=1.0)
    pj2 = _simple_pipeline_json(sigma=2.0)
    out1 = imaging.imaging_output_dir(speckle_folder, pj1)
    out2 = imaging.imaging_output_dir(speckle_folder, pj2)
    assert out1 != out2
    r1 = imaging.run_imaging(speckle_folder, pj1, out1)
    r2 = imaging.run_imaging(speckle_folder, pj2, out2)
    assert r1.ok and r2.ok
    assert imaging.is_cache_valid(speckle_folder, pj1, out1)
    assert imaging.is_cache_valid(speckle_folder, pj2, out2)


def test_pipeline_cache_paths_distinguish_sibling_sources_with_same_stem(
        tmp_path):
    pipeline_json = _simple_pipeline_json()
    frame_folder = tmp_path / "movie"
    frame_folder.mkdir()
    video_avi = tmp_path / "movie.avi"
    video_mp4 = tmp_path / "movie.mp4"
    video_avi.touch()
    video_mp4.touch()

    for selected_pipeline in (None, pipeline_json):
        paths = {
            imaging.imaging_output_dir(source, selected_pipeline)
            for source in (frame_folder, video_avi, video_mp4)
        }

        assert len(paths) == 3
        assert imaging.imaging_output_dir(
            video_avi, selected_pipeline) in paths
        assert all(path.parent == tmp_path for path in paths)

    source_identity = os.path.normcase(str(video_avi.resolve()))
    previous_digest = hashlib.sha256(
        f"{source_identity}\0{imaging.pipeline_sha256(pipeline_json)}".encode(
            "utf-8")
    ).hexdigest()[:12]
    assert imaging.imaging_output_dir(video_avi, pipeline_json) == (
        tmp_path / f"movie_preprocessed_{previous_digest}"
    )


def test_legacy_caches_are_untouched_and_new_cache_is_reused(
        speckle_folder):
    pipeline_json = _simple_pipeline_json()
    legacy = speckle_folder.parent / f"{speckle_folder.name}_aip"
    legacy_hashed = speckle_folder.parent / (
        f"{speckle_folder.name}_aip_0123456789ab"
    )
    legacy_result = imaging.run_imaging(
        speckle_folder, pipeline_json, out_dir=legacy)
    assert legacy_result.ok and not legacy_result.from_cache
    assert imaging.is_cache_valid(speckle_folder, pipeline_json, legacy)
    legacy_hashed_result = imaging.run_imaging(
        speckle_folder, pipeline_json, out_dir=legacy_hashed)
    assert legacy_hashed_result.ok and not legacy_hashed_result.from_cache
    assert imaging.is_cache_valid(speckle_folder, pipeline_json, legacy_hashed)

    first = imaging.run_imaging(speckle_folder, pipeline_json)
    assert first.ok and not first.from_cache
    assert first.out_dir == imaging.imaging_output_dir(
        speckle_folder, pipeline_json
    )
    assert first.out_dir != legacy
    assert first.out_dir != legacy_hashed
    assert imaging.is_cache_valid(speckle_folder, pipeline_json, legacy)
    assert imaging.is_cache_valid(speckle_folder, pipeline_json, legacy_hashed)

    legacy_reuse = imaging.run_imaging(
        speckle_folder, pipeline_json, out_dir=legacy)
    assert legacy_reuse.ok and legacy_reuse.from_cache

    second = imaging.run_imaging(speckle_folder, pipeline_json)
    assert second.ok and second.from_cache
    assert second.out_dir == first.out_dir
    assert legacy.is_dir() and legacy_hashed.is_dir()


def test_same_cache_concurrent_workers_leave_one_complete_result(speckle_folder):
    pj = _simple_pipeline_json(sigma=1.25)
    out = imaging.imaging_output_dir(speckle_folder, pj)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda _index: imaging.run_imaging(speckle_folder, pj, out),
            range(2),
        ))
    assert all(result.ok for result in results)
    assert imaging.is_cache_valid(speckle_folder, pj, out)
    assert len(list(out.glob("*.tif"))) == 8
    assert not list(out.parent.glob(f"{out.name}.part.*"))


@pytest.mark.parametrize("legacy_thread_field", [False, True])
def test_stale_staging_cleanup_removes_only_abandoned_exact_names(
        speckle_folder, monkeypatch, legacy_thread_field):
    """Old crash remnants are reclaimed without touching live/cache/unrelated dirs."""
    old = 1_000_000.0
    dead_pid = 987654
    live_pid = 123456

    def stage_name(stem, pid, thread, token):
        thread_field = f".{thread}" if legacy_thread_field else ""
        return f"{stem}.part.{pid}{thread_field}.{token * 32}"

    stale = speckle_folder.parent / (
        stage_name("raw_preprocessed_0123456789ab", dead_pid, 77, "a")
    )
    fresh = speckle_folder.parent / (
        stage_name("raw_preprocessed_0123456789ab", dead_pid, 78, "b")
    )
    live = speckle_folder.parent / (
        stage_name("raw_preprocessed_0123456789ab", live_pid, 79, "c")
    )
    completed = speckle_folder.parent / "raw_preprocessed_0123456789ab"
    old_staging = speckle_folder.parent / (
        stage_name("raw_aip_0123456789ab", dead_pid, 76, "e")
    )
    unrelated = speckle_folder.parent / (
        stage_name("other_preprocessed_0123456789ab", dead_pid, 80, "d")
    )
    for path in (stale, fresh, live, completed, old_staging, unrelated):
        path.mkdir()
    os.utime(stale, (old - 10_000, old - 10_000))
    os.utime(old_staging, (old - 10_000, old - 10_000))
    os.utime(fresh, (old - 10, old - 10))
    os.utime(live, (old - 10_000, old - 10_000))
    monkeypatch.setattr(
        imaging, "_process_is_running", lambda pid: pid == live_pid
    )

    removed = imaging.cleanup_stale_imaging_staging(
        speckle_folder, min_age_seconds=100, now=old
    )

    assert removed == [stale]
    assert not stale.exists()
    assert fresh.exists()
    assert live.exists()
    assert completed.exists()
    assert old_staging.exists()
    assert unrelated.exists()
    assert imaging.is_imaging_work_directory(fresh)
    assert imaging.is_imaging_work_directory(live)
    assert imaging.is_imaging_work_directory(old_staging)


def test_run_imaging_reports_cancellation(speckle_folder):
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3  # abort after processing a few frames

    pipeline_json = _simple_pipeline_json()
    out_dir = imaging.imaging_output_dir(speckle_folder, pipeline_json)
    result = imaging.run_imaging(speckle_folder, pipeline_json, cancel=cancel)
    assert not result.ok and result.cancelled
    # Neither the default output folder nor its unique staging folders remain.
    assert not out_dir.exists()
    assert not list(out_dir.parent.glob(f"{out_dir.name}.part.*"))


def test_run_imaging_rejects_empty_pipeline(speckle_folder):
    empty = json.dumps({"schema_version": "1.0", "steps": []})
    result = imaging.run_imaging(speckle_folder, empty)
    assert not result.ok
    disabled = json.dumps({"schema_version": "1.0", "steps": [
        {"name": "gaussian_blur", "enabled": False,
         "params": {"sigma": 1.0, "truncate": 3.0}}]})
    assert not imaging.has_enabled_steps(disabled)


def test_resolve_raw_source_roundtrip(speckle_folder):
    result = imaging.run_imaging(speckle_folder, _simple_pipeline_json())
    assert result.ok
    # output folder -> reverse lookup to the original source (prevents double processing)
    assert imaging.resolve_raw_source(result.out_dir) == speckle_folder.resolve()
    # a normal path passes through unchanged
    assert imaging.resolve_raw_source(speckle_folder) == speckle_folder


@pytest.mark.parametrize(
    "pipeline_json",
    ["[]", "null", "5", '{"steps": 5}', '{"steps": ["x"]}', '{"steps": [null]}'],
)
def test_has_enabled_steps_rejects_pipeline_of_wrong_shape(pipeline_json):
    assert imaging.has_enabled_steps(pipeline_json) is False


@pytest.mark.parametrize(
    "manifest_text",
    ["[1]", '"x"', "null", '{"completed": true, "source": 5}'],
)
def test_resolve_raw_source_ignores_manifest_of_wrong_shape(tmp_path, manifest_text):
    out_dir = tmp_path / "out_preprocessed"
    out_dir.mkdir()
    (out_dir / imaging.MANIFEST_NAME).write_text(manifest_text, encoding="utf-8")
    assert imaging.resolve_raw_source(out_dir) == out_dir


def test_preprocessing_editor_source_provider_returns_raw_source(main_window, speckle_folder):
    pipeline_json = _simple_pipeline_json()
    out = imaging.imaging_output_dir(speckle_folder, pipeline_json)
    result = imaging.run_imaging(speckle_folder, pipeline_json, out)
    assert result.ok
    main_window._loader = ImageLoader.from_folder(str(result.out_dir))
    assert main_window._current_source_path() == speckle_folder.resolve()


def test_analysis_thread_preprocesses_separate_reference_with_same_pipeline(
    speckle_folder, tmp_path, monkeypatch,
):
    reference = tmp_path / "reference"
    reference.mkdir()
    processed = tmp_path / "reference_preprocessed_hash"
    pipeline_json = _simple_pipeline_json()
    calls = []

    def fake_run(source, pipeline, out_dir, **kwargs):
        calls.append((source, pipeline, out_dir, kwargs))
        return imaging.ImagingResult(ok=True, out_dir=processed, n_frames=1)

    monkeypatch.setattr(imaging, "run_imaging", fake_run)
    loader = ImageLoader.from_folder(str(speckle_folder))
    try:
        worker = AnalysisThread(
            loader,
            DICParameters(),
            ref_config=ReferenceFrameConfig(
                enabled=True, use_range=True, source_path=str(reference),
            ),
            reference_pipeline_json=pipeline_json,
        )
        assert worker._preprocess_separate_reference_source()
        assert calls and calls[0][0] == reference.resolve()
        assert calls[0][1] == pipeline_json
        assert worker._ref_config.source_path == str(processed)
    finally:
        loader.close()


# ----------------------------------------------------------
# GUI: tab layout / panel API
# ----------------------------------------------------------

def test_imaging_tab_is_leftmost(main_window):
    assert main_window._tabs_panel.tabText(0) == "画像処理"
    assert main_window._tabs_panel.tabText(1) == "入力"
    # The input tab is selected initially.
    assert main_window._tabs_panel.currentIndex() == 1
    assert main_window._imaging_panel.aip_available()


def test_imaging_panel_default_state(main_window):
    panel = main_window._imaging_panel
    # Preprocessing is disabled by default.
    assert not panel.stage_enabled()
    # The initial pipeline contains no processing steps.
    steps = json.loads(panel.pipeline_json())["steps"]
    assert steps == []


def test_imaging_panel_pipeline_json_roundtrip(main_window):
    panel = main_window._imaging_panel
    pj = _simple_pipeline_json(sigma=1.25)
    assert panel.set_pipeline_json(pj)
    d = json.loads(panel.pipeline_json())
    names = [s["name"] for s in d["steps"]]
    assert names == ["gaussian_blur", "bc_adjust"]
    sigma = [s for s in d["steps"] if s["name"] == "gaussian_blur"][0]["params"]["sigma"]
    assert sigma == pytest.approx(1.25)


def test_imaging_preset_state_via_main_preset(main_window):
    """The imaging state round-trips through _preset_dict / _apply_preset."""
    panel = main_window._imaging_panel
    panel.set_pipeline_json(_simple_pipeline_json(sigma=1.75))
    panel.set_stage_enabled(True)
    d = main_window._preset_dict()
    assert d["imaging"]["enabled"] is True
    assert any(s["name"] == "gaussian_blur" for s in d["imaging"]["pipeline"]["steps"])

    # scramble the state, then restore it
    panel.set_stage_enabled(False)
    panel.set_pipeline_json(json.dumps({"schema_version": "1.0", "steps": []}))
    main_window._apply_preset(d)
    assert panel.stage_enabled() is True
    steps = json.loads(panel.pipeline_json())["steps"]
    sigma = [s for s in steps if s["name"] == "gaussian_blur"][0]["params"]["sigma"]
    assert sigma == pytest.approx(1.75)


def test_preset_without_imaging_key_disables_preprocessing(main_window):
    """A preset without an imaging entry disables preprocessing."""
    panel = main_window._imaging_panel
    panel.set_stage_enabled(True)
    d = main_window._preset_dict()
    d.pop("imaging", None)
    main_window._apply_preset(d)  # must not raise
    assert panel.stage_enabled() is False
    assert main_window._project_preset_dict()["imaging"]["enabled"] is False


def test_unsupported_imaging_schema_disables_preprocessing_with_one_warning(
        main_window, monkeypatch):
    """An unsupported pipeline schema disables preprocessing and emits one warning."""
    panel = main_window._imaging_panel
    assert panel.set_pipeline_json(_simple_pipeline_json(sigma=2.5))
    panel.set_stage_enabled(True)
    preset = main_window._preset_dict()
    preset["imaging"] = {
        "enabled": True,
        "pipeline": {"schema_version": "future", "steps": []},
    }
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(
            (str(title), str(message))
        ),
    )
    assert main_window._apply_preset(preset) is True

    expected = (
        "画像処理設定を復元できなかったため、画像処理は無効にしました。\n"
        "互換性のあるプリセットを読み込み直してから再実行してください。"
    )
    assert panel.stage_enabled() is False
    assert warnings == [("画像処理設定", expected)]
    assert "future" not in warnings[0][1]
    assert expected.replace("\n", " ") in panel._lbl_status.text()


def test_imaging_widget_apply_exception_fails_closed(
        main_window, monkeypatch):
    """A stubbed widget-application failure leaves preprocessing disabled."""
    panel = main_window._imaging_panel
    assert panel.set_pipeline_json(_simple_pipeline_json(sigma=1.25))
    panel.set_stage_enabled(True)
    preset = main_window._preset_dict()
    preset["imaging"] = {
        "enabled": True,
        "pipeline": json.loads(_simple_pipeline_json(sigma=2.75)),
    }
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(
            (str(title), str(message))
        ),
    )

    def fail_widget_apply(_pipeline):
        raise OverflowError(r"internal GUI failure at C:\private\pipeline.json")

    monkeypatch.setattr(
        panel._pipeline_panel, "set_pipeline", fail_widget_apply
    )

    assert main_window._apply_preset(preset) is True

    assert panel.stage_enabled() is False
    assert len(warnings) == 1
    assert "復元できなかった" in warnings[0][1]
    assert "OverflowError" not in warnings[0][1]
    assert "C:\\private" not in warnings[0][1]


def test_imaging_enabled_flag_requires_a_boolean(main_window):
    """The JSON string 'false' must not be interpreted as enabled."""
    panel = main_window._imaging_panel
    panel.set_stage_enabled(True)
    state = {
        "enabled": "false",
        "pipeline": json.loads(_simple_pipeline_json()),
    }

    assert panel.apply_preset_state(state) is False
    assert panel.stage_enabled() is False
    assert "画像処理設定を復元できなかった" in panel._lbl_status.text()


# ----------------------------------------------------------
# GUI: the one-shot chain
# ----------------------------------------------------------

def _wait_thread(app, thread, timeout_ms=60000):
    assert thread is not None
    assert thread.wait(timeout_ms)
    app.processEvents()


def test_full_chain_imaging_then_dic(main_window, speckle_folder, app, monkeypatch):
    """Starting analysis processes images, switches inputs, then runs DIC."""
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)

    main_window._loader = ImageLoader.from_folder(str(speckle_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)

    panel = main_window._imaging_panel
    panel.set_pipeline_json(_simple_pipeline_json())
    panel.set_stage_enabled(True)

    main_window._toggle_analysis()
    # phase 1: the imaging thread
    assert main_window._imaging_thread is not None
    _wait_thread(app, main_window._imaging_thread)
    # phase 2: the completion signal auto-continues into the DIC thread
    assert main_window._imaging_thread is None
    assert main_window._loader.source_path.name.startswith("raw_preprocessed_")
    _wait_thread(app, main_window._thread)

    results = main_window._active_results()
    assert results, "no DIC results were produced"
    # the original source can be traced from the processed folder's manifest
    m = imaging.read_manifest(main_window._loader.source_path)
    assert m is not None and m["source"] == str(speckle_folder.resolve())


def test_reference_preview_builds_missing_cache_and_uses_processed_frames(
        main_window, speckle_folder, app, monkeypatch):
    """Preview preprocessing runs off-thread and does not replace the live source."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    main_window._loader = ImageLoader.from_folder(str(speckle_folder))
    main_window._post_load()
    panel = main_window._imaging_panel
    pipeline_json = _simple_pipeline_json(sigma=2.0)
    panel.set_pipeline_json(pipeline_json)
    panel.set_stage_enabled(True)
    main_window._chk_ref_avg.setChecked(True)
    main_window._combo_ref_source.setCurrentIndex(
        main_window._combo_ref_source.findData("same"))
    main_window._spin_ref_start.setValue(0)
    main_window._spin_ref_end.setValue(2)
    main_window._spin_ref_step.setValue(1)
    displayed = []
    monkeypatch.setattr(
        main_window, "_on_frame_ready",
        lambda frame, result: displayed.append(np.array(frame, copy=True)),
    )

    main_window._preview_averaged_reference()

    worker = main_window._imaging_thread
    assert worker is not None
    _wait_thread(app, worker)
    assert main_window._imaging_thread is None
    assert main_window._reference_preview_request is None
    assert main_window._loader.source_path == speckle_folder
    out_dir = imaging.imaging_output_dir(speckle_folder, pipeline_json)
    expected_loader = ImageLoader.from_folder(str(out_dir))
    try:
        expected = build_reference_from_config(
            expected_loader,
            ReferenceFrameConfig(
                enabled=True, use_range=True,
                ref_start=0, ref_end=2, ref_step=1,
            ),
        )
    finally:
        expected_loader.close()
    assert expected is not None and displayed
    np.testing.assert_array_equal(
        displayed[-1], np.clip(expected, 0, 255).astype(np.uint8))


def test_full_chain_uses_prepopulated_imaging_cache(main_window, speckle_folder, app, monkeypatch):
    """The worker verifies a populated cache and starts DIC without preprocessing again."""
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)

    pj = _simple_pipeline_json()
    r0 = imaging.run_imaging(
        speckle_folder, pj, imaging.imaging_output_dir(speckle_folder, pj)
    )  # pre-populate the integrated GUI cache
    assert r0.ok

    main_window._loader = ImageLoader.from_folder(str(speckle_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    panel = main_window._imaging_panel
    panel.set_pipeline_json(pj)
    panel.set_stage_enabled(True)

    observed = []
    original_run = imaging.run_imaging
    def observed_run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        observed.append(result)
        return result
    monkeypatch.setattr(imaging, "run_imaging", observed_run)
    main_window._toggle_analysis()
    _wait_thread(app, main_window._imaging_thread)
    assert len(observed) == 1 and observed[0].from_cache
    assert main_window._thread is not None
    assert main_window._loader.source_path.name.startswith("raw_preprocessed_")
    _wait_thread(app, main_window._thread)
    assert main_window._active_results()


def test_stage_enabled_without_steps_blocks_start(main_window, speckle_folder, monkeypatch):
    """If the stage is ON with no enabled steps, warn and do not start analysis."""
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda *a, **kw: warnings.append(a))
    main_window._loader = ImageLoader.from_folder(str(speckle_folder))
    main_window._post_load()
    panel = main_window._imaging_panel
    panel.set_pipeline_json(json.dumps({"schema_version": "1.0", "steps": []}))
    panel.set_stage_enabled(True)
    main_window._toggle_analysis()
    assert warnings, "no warning was raised"
    assert main_window._thread is None
    assert main_window._imaging_thread is None


def test_stage_disabled_runs_dic_directly(main_window, speckle_folder, app, monkeypatch):
    """With preprocessing disabled, DIC runs directly on the original source."""
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._loader = ImageLoader.from_folder(str(speckle_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    assert not main_window._imaging_panel.stage_enabled()
    main_window._toggle_analysis()
    assert main_window._imaging_thread is None
    _wait_thread(app, main_window._thread)
    assert main_window._active_results()
    # the source was not swapped
    assert main_window._loader.source_path == speckle_folder


# ----------------------------------------------------------
# GUI: launching the full image-processing window
# ----------------------------------------------------------

def test_launch_preprocessing_window_and_sync_back(main_window, app):
    panel = main_window._imaging_panel
    panel.set_pipeline_json(_simple_pipeline_json(sigma=1.0))
    panel.launch_aip_window()
    win = panel._aip_window
    assert win is not None
    try:
        # The image-processing window has a nonempty stylesheet.
        assert win.styleSheet(), "the theme QSS was not applied to the image-processing window"
        # the tab's pipeline carries over
        names = [type(s).__name__ for s in win.pipeline_panel.pipeline.steps]
        assert "GaussianBlurStep" in names
        # Editing in the window updates the tab before the window closes.
        for s in win.pipeline_panel.pipeline.steps:
            if type(s).__name__ == "GaussianBlurStep":
                s.sigma = 3.5
        win.pipeline_panel.pipeline_changed.emit()
        immediate = json.loads(panel.pipeline_json())["steps"]
        assert next(s for s in immediate if s["name"] == "gaussian_blur")["params"]["sigma"] == pytest.approx(3.5)

        panel.set_pipeline_json(_simple_pipeline_json(sigma=2.25))
        full_sigma = next(
            s.sigma for s in win.pipeline_panel.pipeline.steps
            if type(s).__name__ == "GaussianBlurStep"
        )
        assert full_sigma == pytest.approx(2.25)
    finally:
        win.close()
        app.processEvents()

    assert panel._aip_window is None
    steps = json.loads(panel.pipeline_json())["steps"]
    sigma = [s for s in steps if s["name"] == "gaussian_blur"][0]["params"]["sigma"]
    assert sigma == pytest.approx(2.25)


def test_launch_preprocessing_window_reports_failed_settings_handoff(
    main_window, app, monkeypatch,
):
    panel = main_window._imaging_panel
    panel.set_pipeline_json(_simple_pipeline_json(sigma=2.75))
    original_pipeline = json.loads(panel.pipeline_json())
    warnings = []

    def fail_handoff(*_args, **_kwargs):
        raise OSError(r"C:\private\pipeline-detail")

    monkeypatch.setattr(imaging, "load_pipeline_from_json", fail_handoff)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )

    panel.launch_aip_window()
    win = panel._aip_window
    assert win is not None
    try:
        assert len(warnings) == 1
        message = warnings[0][0][2]
        assert "設定または入力を引き継げませんでした" in message
        assert "private" not in message
        assert "読み込み直してください" in message
    finally:
        win.close()
        app.processEvents()

    assert panel._aip_window is None
    assert len(warnings) == 1, (
        "closing after the reported handoff failure must not repeat the same "
        "modal warning"
    )
    assert json.loads(panel.pipeline_json()) == original_pipeline, (
        "the full editor's unrelated default pipeline must not overwrite the "
        "pipeline that it failed to receive"
    )
    assert "編集内容を反映しました" not in panel._lbl_status.text()


def test_preset_dialogs_open_in_presets_folder_created_on_demand(
    main_window, tmp_path, monkeypatch,
):
    """Create the Presets folder before invoking the stubbed file dialogs.
    """
    import shutil

    import src.gui.imaging_panel as panel_module
    from src.gui import save_locations

    # The product's own folder is listed, but the dialogs do not start there.
    monkeypatch.setattr(imaging, "PRESETS_DIR", tmp_path / "extracted" / "presets" / "preprocess")
    folder = save_locations.default_dir("presets")
    panel = main_window._imaging_panel
    target = folder / "mine.json"
    seen: list[tuple[str, str]] = []

    def fake_save(_parent, _title, directory, _filter):
        seen.append(("save", directory))
        return str(target), ""

    def fake_open(_parent, _title, directory, _filter):
        seen.append(("open", directory))
        return "", ""

    monkeypatch.setattr(panel_module.QFileDialog, "getSaveFileName", fake_save)
    monkeypatch.setattr(panel_module.QFileDialog, "getOpenFileName", fake_open)

    assert not folder.exists()
    panel._on_save_preset()
    assert seen == [("save", str(folder))]
    assert target.is_file()
    # The saved preset is offered in the Saved menu without a restart.
    assert "mine" in [action.text() for action in panel._builtin_menu.actions()]

    shutil.rmtree(folder)
    panel._on_load_preset()
    assert seen[-1] == ("open", str(folder))
    assert folder.is_dir()


def test_builtin_menu_lists_presets_saved_elsewhere_when_opened(
    main_window, tmp_path, monkeypatch,
):
    """Refresh the menu when a preset file is added to the settings directory."""
    folder = tmp_path / "extracted" / "presets" / "preprocess"
    monkeypatch.setattr(imaging, "PRESETS_DIR", folder)
    panel = main_window._imaging_panel
    menu = panel._builtin_menu
    panel._rebuild_builtin_menu()
    assert [action.text() for action in menu.actions()] == ["(プリセットなし)"]

    folder.mkdir(parents=True)
    (folder / "from_other_window.json").write_text(
        _simple_pipeline_json(), encoding="utf-8")
    menu.aboutToShow.emit()

    assert [action.text() for action in menu.actions()] == ["from_other_window"]
    assert "保存済みの画像処理設定" in panel._btn_builtin.toolTip()
    # No preset is bundled, so the list is named after what it holds: the
    # settings the user saved (same name as the image-processing window).
    assert panel._btn_builtin.text() == "保存済み ▾"


def _count_content_checks(monkeypatch):
    calls = []
    original = imaging._full_file_sha256

    def counted(path, **kwargs):
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(imaging, "_full_file_sha256", counted)
    return calls


def test_reuse_reads_no_file_content_when_the_record_matches(speckle_folder, monkeypatch):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    calls = _count_content_checks(monkeypatch)
    second = imaging.run_imaging(speckle_folder, pipeline)
    assert second.ok and second.from_cache
    assert calls == []
    assert (second.out_dir / imaging.VERIFIED_STAT_NAME).is_file()


def test_legacy_cache_is_verified_once_then_recorded(speckle_folder, monkeypatch):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    record = first.out_dir / imaging.VERIFIED_STAT_NAME
    record.unlink()
    calls = _count_content_checks(monkeypatch)
    second = imaging.run_imaging(speckle_folder, pipeline)
    assert second.ok and second.from_cache
    assert len(calls) == 16
    assert record.is_file()
    calls.clear()
    third = imaging.run_imaging(speckle_folder, pipeline)
    assert third.ok and third.from_cache
    assert calls == []


def test_size_change_falls_back_to_full_verification(speckle_folder, monkeypatch):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    frame = sorted(first.out_dir.glob("*.tif"))[0]
    stat = frame.stat()
    with frame.open("ab") as stream:
        stream.write(b"x")
    os.utime(frame, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    calls = _count_content_checks(monkeypatch)
    second = imaging.run_imaging(speckle_folder, pipeline)
    assert second.ok and not second.from_cache
    assert len(calls) >= 1


def test_mtime_only_change_is_accepted_after_a_full_check_and_recorded(speckle_folder, monkeypatch):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    frame = sorted(first.out_dir.glob("*.tif"))[0]
    stat = frame.stat()
    os.utime(frame, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    calls = _count_content_checks(monkeypatch)
    second = imaging.run_imaging(speckle_folder, pipeline)
    assert second.ok and second.from_cache
    assert len(calls) >= 1
    calls.clear()
    third = imaging.run_imaging(speckle_folder, pipeline)
    assert third.ok and third.from_cache
    assert calls == []


def test_source_change_invalidates(speckle_folder):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    assert cv2.imwrite(str(speckle_folder / "frame_extra.tif"), np.zeros((96, 96), np.uint8))
    second = imaging.run_imaging(speckle_folder, pipeline)
    assert second.ok and not second.from_cache


def test_record_bound_to_the_manifest(speckle_folder):
    first = imaging.run_imaging(speckle_folder, _simple_pipeline_json())
    assert first.ok
    assert imaging._read_verified_stat(first.out_dir) is not None
    with (first.out_dir / imaging.MANIFEST_NAME).open("ab") as stream:
        stream.write(b" ")
    assert imaging._read_verified_stat(first.out_dir) is None


def test_verified_stat_atomic_write_fits_the_final_record_path(tmp_path, monkeypatch):
    """A writable final path must not need a longer auxiliary filename."""
    (tmp_path / imaging.MANIFEST_NAME).write_text('{"completed": true}', encoding="utf-8")
    (tmp_path / "frame.tif").write_bytes(b"image inventory fixture")
    destination = tmp_path / imaging.VERIFIED_STAT_NAME
    previous = b'{"previous": true}'
    destination.write_bytes(previous)
    limit = len(str(destination))
    real_os_open, real_io_open, real_replace = os.open, io.open, os.replace
    replacements = []

    def check_path(path):
        if not isinstance(path, int) and len(os.fspath(path)) > limit:
            raise FileNotFoundError("simulated Windows path limit")

    def bounded_os_open(path, *args, **kwargs):
        check_path(path)
        return real_os_open(path, *args, **kwargs)

    def bounded_io_open(path, *args, **kwargs):
        check_path(path)
        return real_io_open(path, *args, **kwargs)

    def replace(source, target):
        # The new JSON is complete before the old record is replaced.
        assert destination.read_bytes() == previous
        assert source.parent == destination.parent
        payload = json.loads(source.read_text(encoding="utf-8"))
        assert payload["source"] == {"n_files": 1, "stat_sha256": "a" * 64}
        replacements.append(source)
        real_replace(source, target)

    monkeypatch.setattr(os, "open", bounded_os_open)
    monkeypatch.setattr(io, "open", bounded_io_open)
    monkeypatch.setattr(os, "replace", replace)
    imaging._write_verified_stat(tmp_path, (1, "a" * 64))
    assert len(replacements) == 1
    assert imaging._read_verified_stat(tmp_path) is not None
    assert not list(tmp_path.glob("*.tmp"))


def test_verified_stat_failed_replace_preserves_old_record(tmp_path, monkeypatch):
    (tmp_path / imaging.MANIFEST_NAME).write_text('{"completed": true}', encoding="utf-8")
    destination = tmp_path / imaging.VERIFIED_STAT_NAME
    previous = b'{"previous": true}'
    destination.write_bytes(previous)

    def denied_replace(source, target):
        assert source.is_file()
        raise PermissionError("replacement denied")

    monkeypatch.setattr(os, "replace", denied_replace)
    imaging._write_verified_stat(tmp_path, (0, "a" * 64))
    assert destination.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_verified_stat_write_failure_logs_one_warning(tmp_path, monkeypatch, caplog):
    (tmp_path / imaging.MANIFEST_NAME).write_text('{"completed": true}', encoding="utf-8")
    destination = tmp_path / imaging.VERIFIED_STAT_NAME
    previous = b'{"previous": true}'
    destination.write_bytes(previous)

    def denied_replace(source, target):
        raise PermissionError("replacement denied")

    monkeypatch.setattr(os, "replace", denied_replace)
    with caplog.at_level("WARNING", logger=imaging.__name__):
        imaging._write_verified_stat(tmp_path, (0, "a" * 64))

    records = [record for record in caplog.records if record.name == imaging.__name__]
    assert len(records) == 1
    assert records[0].levelname == "WARNING"
    assert records[0].getMessage() == (
        f"imaging: could not record verified file statistics: {tmp_path}"
    )
    assert records[0].exc_info is None
    assert len(records[0].getMessage().splitlines()) == 1
    assert destination.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_cancelled_full_check_leaves_no_record(speckle_folder, monkeypatch):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    record = first.out_dir / imaging.VERIFIED_STAT_NAME
    record.unlink()
    cancelled = False
    original = imaging._full_file_sha256

    def digest(path, **kwargs):
        nonlocal cancelled
        if path.parent == first.out_dir:
            cancelled = True
        return original(path, **kwargs)

    monkeypatch.setattr(imaging, "_full_file_sha256", digest)
    stopped = imaging.run_imaging(speckle_folder, pipeline, cancel=lambda: cancelled)
    assert stopped.cancelled and not stopped.ok
    assert not record.exists()


def test_stat_pass_cost_is_small(tmp_path):
    for index in range(3001):
        (tmp_path / f"frame_{index:04d}.tif").write_bytes(b"x")
    start = time.perf_counter()
    count, _ = imaging._stat_signature(tmp_path)
    elapsed = time.perf_counter() - start
    assert count == 3001
    assert elapsed < 1.0


def _add_unsafe_cache_entry(out_dir, entry_kind, monkeypatch):
    if entry_kind == "directory":
        (out_dir / "unexpected.tif").mkdir()
    else:
        frame = sorted(out_dir.glob("*.tif"))[0]
        original = imaging._path_is_link_or_junction
        monkeypatch.setattr(
            imaging, "_path_is_link_or_junction",
            lambda path: path == frame or original(path),
        )


@pytest.mark.parametrize("entry_kind", ["link", "directory"])
def test_quick_cache_rejects_linked_or_non_file_output_entries(
    speckle_folder, monkeypatch, entry_kind,
):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    record = imaging._read_verified_stat(first.out_dir)
    assert record is not None
    _add_unsafe_cache_entry(first.out_dir, entry_kind, monkeypatch)
    # The ordinary image-only statistics cannot distinguish either change.
    assert imaging._stat_signature(first.out_dir) == (
        record["output"]["n_files"], record["output"]["stat_sha256"])
    calls = _count_content_checks(monkeypatch)
    assert not imaging.is_cache_valid_quick(speckle_folder, pipeline, first.out_dir)
    assert calls == []


@pytest.mark.parametrize("entry_kind", ["link", "directory"])
def test_orphan_quick_check_rejects_linked_or_non_file_output_entries(
    speckle_folder, monkeypatch, entry_kind, tmp_path,
):
    pipeline = _simple_pipeline_json()
    first = imaging.run_imaging(speckle_folder, pipeline)
    assert first.ok
    speckle_folder.rename(tmp_path / "moved")
    record = imaging._read_verified_stat(first.out_dir)
    assert record is not None
    _add_unsafe_cache_entry(first.out_dir, entry_kind, monkeypatch)
    assert imaging._stat_signature(first.out_dir) == (
        record["output"]["n_files"], record["output"]["stat_sha256"])
    calls = _count_content_checks(monkeypatch)
    with pytest.raises(imaging.OrphanedImagingOutputError) as caught:
        imaging.resolve_imaging_input(first.out_dir, pipeline)
    assert caught.value.reason == imaging.OrphanedImagingOutputError.REASON_INVENTORY
    assert calls == []
