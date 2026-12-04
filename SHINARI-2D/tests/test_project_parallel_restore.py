"""Parallel restore of large projects changes timing only, never the bytes.

Small archives are forced onto the mapped route. Both layouts with deflated
arrays are covered: uncompressed outer members holding deflated arrays as
written from 2026-09 to v1.12 (decoded in place) and deflate-wrapped members
as written before 2026-09 (copied first). Uncompressed arrays (v1.13+), which
are mapped without decoding, are covered by test_project_stored_arrays.py.
"""
from dataclasses import fields
import gc
import json
import os
import struct
import threading
import zipfile

import numpy as np
import pytest

from src.core.dic_engine import DICResult
import src.core.io_handler as io_handler
from src.core.io_handler import ProjectFile, ProjectLoadCancelled
from src.core import project_read_storage as storage_module


HELPER_THREADS = ("project-inflate", "project-prefetch")


def _results(n=3, rows=4, cols=5, *, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for index in range(n):
        shape = (rows, cols)
        displacements = rng.standard_normal((rows, cols, 2))
        displacements[0, 0, 0] = np.nan
        displacements[1, 1, 1] = -0.0
        out.append(DICResult(
            displacements=displacements,
            correlation=rng.random(shape),
            exx=rng.standard_normal(shape), eyy=rng.standard_normal(shape),
            exy=rng.standard_normal(shape),
            grid_x=np.tile(np.arange(cols, dtype=np.float64), (rows, 1)) + index,
            grid_y=np.tile(np.arange(rows, dtype=np.float64).reshape(-1, 1), (1, cols)),
            backend="icgn",
            affine_dudx=rng.standard_normal(shape), affine_dudy=rng.standard_normal(shape),
            affine_dvdx=rng.standard_normal(shape), affine_dvdy=rng.standard_normal(shape),
            strain_from_affine=True,
            inplane_jacobian=1 + 0.1 * rng.standard_normal(shape),
            progressive_subset_size=rng.integers(7, 21, shape, dtype=np.uint32),
            correction_source=rng.integers(0, 4, shape, dtype=np.uint8),
        ))
    return out


def _derived(results, *, seed, strain_only=False, grid_strain=False):
    rng = np.random.default_rng(seed)
    out = []
    for index, raw in enumerate(results):
        shape = raw.exx.shape
        noise = lambda: rng.standard_normal(shape).astype(np.float32)
        out.append(DICResult(
            displacements=raw.displacements if strain_only
            else rng.standard_normal((*shape, 2)).astype(np.float32),
            correlation=raw.correlation,
            exx=noise(), eyy=noise(), exy=noise(),
            grid_x=raw.grid_x if strain_only else noise(),
            grid_y=raw.grid_y if strain_only else noise(),
            backend=raw.backend + "+cache",
            affine_dudx=noise(), affine_dudy=noise(),
            affine_dvdx=noise(), affine_dvdy=noise(),
            # A temporal estimate always carries grid strain (ProjectFile.save checks it).
            strain_from_affine=not grid_strain,
            inplane_jacobian=None if index == 1 else noise(),
        ))
    return out


def _save(path, *, frames=3, with_tfilter=True,
          compression=zipfile.ZIP_DEFLATED):
    """Save with deflated arrays (the 2026-09 to v1.12 layout) by default."""
    results = _results(frames)
    rng = np.random.default_rng(5)
    previous = io_handler.PROJECT_ARRAY_COMPRESSION
    io_handler.PROJECT_ARRAY_COMPRESSION = compression
    try:
        return ProjectFile.save(
            str(path),
            preset={"method": "icgn", "subset_size": 9, "step_size": 2,
                    "strain_measure": "green_lagrange"},
            results=results,
            tfilter_results=_derived(results, seed=2) if with_tfilter else None,
            tfilter_meta={"window": 3} if with_tfilter else None,
            temporal_integration_results=_derived(results, seed=3, grid_strain=True),
            temporal_integration_meta={"window": 5},
            strain_results=_derived(results, seed=4, strain_only=True),
            strain_meta={"measure": "green_lagrange"},
            source_path="unchanged/source.tif", source_mode="tiff",
            reference_frame=rng.integers(0, 65535, (6, 7), dtype=np.uint16),
            analysis_reference_frame=rng.random((6, 7)).astype(np.float32),
        )
    finally:
        io_handler.PROJECT_ARRAY_COMPRESSION = previous


def _rewrap(source, target, compress_type=zipfile.ZIP_DEFLATED):
    """Rewrite every outer member with ``compress_type`` (the pre-2026-09 layout)."""
    with zipfile.ZipFile(source, "r") as reader, zipfile.ZipFile(target, "w") as writer:
        for info in reader.infolist():
            entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            entry.compress_type = compress_type
            with reader.open(info) as stream, writer.open(entry, "w", force_zip64=True) as out:
                out.write(stream.read())
    return target


def _project(tmp_path, layout, **kwargs):
    stored = _save(tmp_path / "stored.dicproj", **kwargs)
    if layout == "stored":
        return stored
    return _rewrap(stored, tmp_path / "deflate.dicproj")


def _same_array(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _same_results(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        for item in fields(a):
            av, bv = getattr(a, item.name), getattr(b, item.name)
            if isinstance(av, np.ndarray):
                _same_array(av, bv)
            else:
                assert av == bv, item.name


def _same_project(actual, expected):
    for item in fields(actual):
        a, b = getattr(actual, item.name), getattr(expected, item.name)
        if item.name.endswith("results"):
            _same_results(a, b)
        elif isinstance(a, np.ndarray):
            _same_array(a, b)
        else:
            assert a == b, item.name


def _sequential(monkeypatch):
    """The former route: one inflate at a time, copy first, no early copies."""
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    monkeypatch.setattr(storage_module, "MAX_DECODE_THREADS", 1)
    monkeypatch.setattr(storage_module, "PREFETCH_OUTER_MEMBERS", False)
    monkeypatch.setattr(storage_module, "DECODE_STORED_IN_PLACE", False)


def _parallel(monkeypatch, threads):
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    monkeypatch.setattr(storage_module, "MAX_DECODE_THREADS", threads)
    monkeypatch.setattr(storage_module, "PREFETCH_OUTER_MEMBERS", True)
    monkeypatch.setattr(storage_module, "DECODE_STORED_IN_PLACE", True)


def _helper_threads():
    return [t for t in threading.enumerate() if t.name in HELPER_THREADS]


def _member_span(path, member):
    """Absolute byte range of one outer member's (compressed) data."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
    with open(path, "rb") as handle:
        handle.seek(info.header_offset)
        header = struct.unpack(zipfile.structFileHeader, handle.read(zipfile.sizeFileHeader))
    start = info.header_offset + zipfile.sizeFileHeader + header[10] + header[11]
    return start, info.compress_size


def _corrupt(path, member, where=0.5):
    start, size = _member_span(path, member)
    with open(path, "r+b") as handle:
        handle.seek(start + int(size * where))
        byte = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([byte[0] ^ 0xFF]))


@pytest.mark.parametrize("layout", ["stored", "deflate"])
@pytest.mark.parametrize("threads", [1, 2, 4])
def test_parallel_restore_matches_sequential_and_ram_bytes(tmp_path, monkeypatch, layout, threads):
    path = _project(tmp_path, layout)
    ram = ProjectFile.load(str(path))
    assert ram.results and ram.tfilter_results and ram.temporal_integration_results
    assert ram.strain_results and ram.reference_frame is not None
    assert ram.analysis_reference_frame is not None
    _sequential(monkeypatch)
    sequential = ProjectFile.load(str(path), cache_root=tmp_path / "seq")
    _same_project(sequential, ram)
    counts = []
    original_start = storage_module._InflateWorkers.start

    def start(workers):
        counts.append(workers.count)
        original_start(workers)

    monkeypatch.setattr(storage_module._InflateWorkers, "start", start)
    _parallel(monkeypatch, threads)
    stages = []
    parallel = ProjectFile.load(str(path), cache_root=tmp_path / "par",
                                progress=lambda done, total, stage: stages.append(stage))
    _same_project(parallel, sequential)
    _same_project(parallel, ram)
    assert counts and max(counts) == min(threads, os.cpu_count() or 1)
    copied = any(stage.startswith("read:") for stage in stages)
    assert copied == (layout == "deflate")
    assert not _helper_threads()


def test_in_place_decode_streams_blocks_from_the_project_file(tmp_path, monkeypatch):
    path = _project(tmp_path, "stored")
    _parallel(monkeypatch, 4)
    window_reads, chunk_reads = [], []
    original_window = storage_module._FileWindow.read
    original_chunk = zipfile.ZipExtFile.read
    original_read = zipfile.ZipFile.read

    def window_read(window, size=-1):
        window_reads.append(size)
        assert 0 < size <= storage_module.COPY_BLOCK_BYTES
        return original_window(window, size)

    def chunk(reader, size=-1):
        if reader.name.endswith((".npz", ".npy")):
            chunk_reads.append(size)
            assert 0 < size <= storage_module.COPY_BLOCK_BYTES
        return original_chunk(reader, size)

    def read(archive, name, *args, **kwargs):
        assert not str(name).endswith(".npz")
        return original_read(archive, name, *args, **kwargs)

    monkeypatch.setattr(storage_module._FileWindow, "read", window_read)
    monkeypatch.setattr(zipfile.ZipExtFile, "read", chunk)
    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    assert window_reads and chunk_reads and len(data.results) == 3
    assert not list((tmp_path / "cache").rglob("*.npz"))


@pytest.mark.parametrize("layout", ["stored", "deflate"])
def test_progress_stays_on_caller_thread_monotonic_and_reaches_actual_totals(
        tmp_path, monkeypatch, layout):
    path = _project(tmp_path, layout)
    _parallel(monkeypatch, 4)
    monkeypatch.setattr(storage_module, "COPY_BLOCK_BYTES", 256)
    caller = threading.get_ident()
    reports = []
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache", progress=lambda
                            done, total, stage: reports.append((done, total, stage, threading.get_ident())))
    assert len(data.results) == 3
    assert {ident for *_, ident in reports} == {caller}
    with zipfile.ZipFile(path) as archive:
        outer = {info.filename: info.file_size for info in archive.infolist()}
        inner = {}
        for name in outer:
            if name.endswith(".npz"):
                with archive.open(name) as stream, zipfile.ZipFile(stream) as nested:
                    inner[name] = sum(info.file_size for info in nested.infolist())
    # Split the same stage name into occurrences: a new occurrence restarts at 0.
    occurrences = []
    for done, total, stage, _ in reports:
        if occurrences and occurrences[-1][0] == stage and done != 0:
            occurrences[-1][1].append((done, total))
        else:
            occurrences.append((stage, [(done, total)]))
    for stage, values in occurrences:
        dones = [done for done, _ in values]
        totals = {total for _, total in values}
        assert len(totals) == 1 and dones == sorted(dones), stage
        assert dones[0] == 0 and dones[-1] == totals.pop(), stage
        kind, _, member = stage.partition(":")
        if kind == "read":
            assert values[0][1] == outer[member]
        elif kind == "decode":
            assert values[0][1] == inner[member]
        elif kind == "restore":
            assert values[0][1] == 3
    names = [stage for stage, _ in occurrences]
    expected = ["results.npz", "tfilter.npz", "temporal_p.npz", "strain.npz"]
    assert [n[8:] for n in names if n.startswith("restore:")] == expected
    assert [n[7:] for n in names if n.startswith("decode:")] == ["reference.npz", *expected]
    if layout == "deflate":
        assert [n[5:] for n in names if n.startswith("read:")] == ["reference.npz", *expected]
        # Earlier copies start before the member is requested; decode order is kept.
        assert names.index("read:results.npz") < names.index("decode:results.npz")
    else:
        assert not any(n.startswith("read:") for n in names)


@pytest.mark.parametrize("layout, trigger", [
    ("stored", "u.npy"), ("deflate", "u.npy"),
    ("deflate", "results.npz"), ("deflate", "strain.npz"),
    ("stored", "strain-decode"), ("deflate", "strain-decode")])
def test_cancel_during_parallel_work_stops_helpers_and_releases_files(
        tmp_path, monkeypatch, layout, trigger):
    """Cancellation is requested while a helper is in the middle of its work.

    ``u.npy`` is being inflated by a worker, ``results.npz``/``strain.npz`` are
    being copied by the prefetch thread, ``strain-decode`` starts the last
    member's workers.
    """
    path = _project(tmp_path, layout)
    original = path.read_bytes()
    cache = tmp_path / "cache"
    _parallel(monkeypatch, 4)
    monkeypatch.setattr(storage_module, "COPY_BLOCK_BYTES", 64)
    cancelled = threading.Event()
    reads = {}
    original_chunk = zipfile.ZipExtFile.read
    original_start = storage_module._InflateWorkers.start

    def chunk(reader, size=-1):
        reads[reader.name] = reads.get(reader.name, 0) + 1
        if reader.name == trigger and reads[reader.name] == 3:
            cancelled.set()
        return original_chunk(reader, size)

    def start(workers):
        if trigger == "strain-decode" and len(workers.entries) == 4:
            cancelled.set()
        original_start(workers)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", chunk)
    monkeypatch.setattr(storage_module._InflateWorkers, "start", start)
    stages = []
    with pytest.raises(ProjectLoadCancelled):
        ProjectFile.load(str(path), cache_root=cache, is_cancelled=cancelled.is_set,
                         progress=lambda done, total, stage: stages.append(stage))
    assert cancelled.is_set()
    assert not _helper_threads()
    gc.collect()
    assert not list(cache.iterdir())
    assert path.read_bytes() == original
    if trigger == "strain-decode":
        assert stages[-1] == "decode:strain.npz"
    elif trigger == "u.npy":
        assert stages[-1] == "decode:results.npz"
    else:
        assert "restore:strain.npz" not in stages


@pytest.mark.parametrize("layout", ["stored", "deflate"])
def test_one_failed_inner_array_stops_the_others_with_the_same_exception(
        tmp_path, monkeypatch, layout):
    path = _project(tmp_path, layout)
    cache = tmp_path / "cache"
    original_chunk = zipfile.ZipExtFile.read

    def failing_chunk(reader, size=-1):
        if reader.name == "v.npy":
            raise OSError("injected inflate failure")
        return original_chunk(reader, size)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", failing_chunk)
    _sequential(monkeypatch)
    with pytest.raises(OSError, match="injected"):
        ProjectFile.load(str(path), cache_root=cache / "seq")

    # Now every other worker's read waits until the failure has been noticed,
    # so each can read at most the one block it was already in.
    workers = []
    original_start = storage_module._InflateWorkers.start
    failed = threading.Event()
    blocks_after_failure = []

    def start(instance):
        workers.append(instance)
        original_start(instance)

    def waiting_chunk(reader, size=-1):
        if reader.name == "v.npy":
            failed.set()
            raise OSError("injected inflate failure")
        if reader.name.endswith(".npy") and workers and len(workers[-1].entries) > 4:
            assert failed.wait(10) and workers[-1]._stop.wait(10)
            blocks_after_failure.append(reader.name)
        return original_chunk(reader, size)

    monkeypatch.setattr(storage_module._InflateWorkers, "start", start)
    monkeypatch.setattr(zipfile.ZipExtFile, "read", waiting_chunk)
    _parallel(monkeypatch, 4)
    monkeypatch.setattr(storage_module, "COPY_BLOCK_BYTES", 64)
    with pytest.raises(OSError, match="injected") as caught:
        ProjectFile.load(str(path), cache_root=cache / "par")
    assert caught.value is not None
    assert failed.is_set() and workers[-1].count == 4
    assert not _helper_threads()
    assert len(blocks_after_failure) <= 3
    gc.collect()
    assert not any(p.is_file() for p in cache.rglob("*"))


@pytest.mark.parametrize("layout", ["stored", "deflate"])
def test_failed_optional_member_keeps_fallback_and_removes_partial_files(
        tmp_path, monkeypatch, layout):
    path = _project(tmp_path, layout)
    _parallel(monkeypatch, 4)
    clean = ProjectFile.load(str(path), cache_root=tmp_path / "clean")
    clean_files = len(list((tmp_path / "clean").rglob("*.npy")))
    assert clean.strain_results
    original_chunk = zipfile.ZipExtFile.read

    def chunk(reader, size=-1):
        if reader.name == "exy.npy" and getattr(reader, "_strain_marker", False):
            raise zipfile.BadZipFile("injected")
        return original_chunk(reader, size)

    original_open = zipfile.ZipFile.open

    def open_member(archive, name, *args, **kwargs):
        stream = original_open(archive, name, *args, **kwargs)
        entry = name.filename if isinstance(name, zipfile.ZipInfo) else name
        if entry == "exy.npy" and _is_strain_archive(archive):
            stream._strain_marker = True
        return stream

    def _is_strain_archive(archive):
        return {info.filename for info in archive.infolist()} == {
            "exx.npy", "eyy.npy", "exy.npy", "inplane_jacobian.npy"}

    monkeypatch.setattr(zipfile.ZipExtFile, "read", chunk)
    monkeypatch.setattr(zipfile.ZipFile, "open", open_member)
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    assert data.strain_results == [] and data.strain_meta == {}
    _same_results(data.results, clean.results)
    _same_results(data.tfilter_results, clean.tfilter_results)
    assert len(list((tmp_path / "cache").rglob("*.npy"))) == clean_files - 4
    assert not list((tmp_path / "cache").rglob("*.npz"))
    assert not _helper_threads()


def test_unrequested_early_copy_is_removed_before_the_project_is_in_use(tmp_path, monkeypatch):
    path = _project(tmp_path, "deflate")
    # A legacy filter cache is skipped when raw results carry rematch metadata.
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    meta = json.loads(members[ProjectFile.PROJECT_NAME])
    meta["rematch_meta"] = {"schema": 1, "frames": [None] * 3}
    members[ProjectFile.PROJECT_NAME] = json.dumps(meta).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    _parallel(monkeypatch, 4)
    seen_npz = []
    cache = tmp_path / "cache"

    def progress(done, total, stage):
        if stage == "restore:strain.npz":
            seen_npz.append(sorted(p.name for p in cache.rglob("*.npz")))

    data = ProjectFile.load(str(path), cache_root=cache, progress=progress)
    assert data.tfilter_results == [] and data.strain_results
    assert seen_npz and all(not names for names in seen_npz)
    assert not list(cache.rglob("*.npz"))
    assert not _helper_threads()


def test_failed_early_copy_keeps_fallback_and_leaves_no_file(tmp_path, monkeypatch):
    path = _project(tmp_path, "deflate")
    _corrupt(path, ProjectFile.STRAIN_NAME)
    _sequential(monkeypatch)
    expected = ProjectFile.load(str(path), cache_root=tmp_path / "seq")
    assert expected.strain_results == [] and expected.results
    _parallel(monkeypatch, 4)
    cache = tmp_path / "cache"
    data = ProjectFile.load(str(path), cache_root=cache)
    _same_project(data, expected)
    assert not list(cache.rglob("*.npz"))
    assert not _helper_threads()


def test_failed_early_copy_of_results_raises_like_the_sequential_route(tmp_path, monkeypatch):
    path = _project(tmp_path, "deflate")
    _corrupt(path, ProjectFile.RESULTS_NAME)
    _sequential(monkeypatch)
    with pytest.raises(Exception) as sequential:
        ProjectFile.load(str(path), cache_root=tmp_path / "seq")
    _parallel(monkeypatch, 4)
    cache = tmp_path / "cache"
    with pytest.raises(Exception) as parallel:
        ProjectFile.load(str(path), cache_root=cache)
    assert type(parallel.value) is type(sequential.value)
    assert not _helper_threads()
    gc.collect()
    assert not list(cache.iterdir())


def test_decode_thread_count_is_bounded_by_cap_cores_and_arrays(monkeypatch):
    monkeypatch.setattr(storage_module, "MAX_DECODE_THREADS", 4)
    monkeypatch.setattr(storage_module.os, "cpu_count", lambda: 24)
    assert storage_module.decode_thread_count(19) == 4
    assert storage_module.decode_thread_count(3) == 3
    assert storage_module.decode_thread_count(0) == 1
    monkeypatch.setattr(storage_module.os, "cpu_count", lambda: 2)
    assert storage_module.decode_thread_count(19) == 2
    monkeypatch.setattr(storage_module.os, "cpu_count", lambda: None)
    assert storage_module.decode_thread_count(19) == 1
