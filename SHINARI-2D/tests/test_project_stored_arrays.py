"""Uncompressed project arrays (v1.13+): saved bytes, in-place mapping, saving over.

New projects store their inner NPY arrays uncompressed and 64-byte aligned, so a
large project maps them read-only from the file instead of inflating them.
Older layouts (deflated arrays in stored or deflated outer members) must load
the same bytes as before. Small archives are forced onto the mapped route; the
numbers below are fixtures, not a performance claim.
"""
import ctypes
from dataclasses import fields
import gc
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import types
import zipfile
import zlib

import numpy as np
import pytest

import src.core.io_handler as io_handler
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from src.core import project_read_storage as storage_module

WINDOWS = pytest.mark.skipif(os.name != "nt", reason="Windows file-sharing behaviour")
ARRAY_MEMBERS = (ProjectFile.RESULTS_NAME, ProjectFile.TFILTER_NAME,
                 ProjectFile.TEMPORAL_INTEGRATION_NAME, ProjectFile.STRAIN_NAME)


def _results(n=3, rows=4, cols=5, *, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for index in range(n):
        shape = (rows, cols)
        displacements = rng.standard_normal((rows, cols, 2))
        displacements[0, 0, 0] = np.nan
        displacements[1, 1, 1] = -0.0
        out.append(DICResult(
            displacements=displacements, correlation=rng.random(shape),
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
            correlation=raw.correlation, exx=noise(), eyy=noise(), exy=noise(),
            grid_x=raw.grid_x if strain_only else noise(),
            grid_y=raw.grid_y if strain_only else noise(),
            backend=raw.backend + "+cache",
            affine_dudx=noise(), affine_dudy=noise(), affine_dvdx=noise(), affine_dvdy=noise(),
            # A temporal estimate always carries grid strain (ProjectFile.save checks it).
            strain_from_affine=not grid_strain,
            inplane_jacobian=None if index == 1 else noise(),
        ))
    return out


def _save(path, *, compression=zipfile.ZIP_STORED, preset_extra=None, data=None):
    """Save the fixture, or re-save loaded ``data``, with that array compression."""
    previous = io_handler.PROJECT_ARRAY_COMPRESSION
    io_handler.PROJECT_ARRAY_COMPRESSION = compression
    try:
        if data is not None:
            return ProjectFile.save(
                str(path), preset={**data.preset, **(preset_extra or {})},
                results=data.results, tfilter_results=data.tfilter_results,
                tfilter_meta=data.tfilter_meta,
                temporal_integration_results=data.temporal_integration_results,
                temporal_integration_meta=data.temporal_integration_meta,
                strain_results=data.strain_results, strain_meta=data.strain_meta,
                source_path=data.source_path, source_mode=data.source_mode,
                reference_frame=data.reference_frame,
                analysis_reference_frame=data.analysis_reference_frame)
        results = _results()
        rng = np.random.default_rng(5)
        return ProjectFile.save(
            str(path),
            preset={"method": "icgn", "subset_size": 9, "step_size": 2,
                    "strain_measure": "green_lagrange", **(preset_extra or {})},
            results=results,
            tfilter_results=_derived(results, seed=2), tfilter_meta={"window": 3},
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


def _rewrap(source, target):
    """Deflate every outer member (the pre-2026-09 layout)."""
    with zipfile.ZipFile(source) as reader, zipfile.ZipFile(target, "w") as writer:
        for info in reader.infolist():
            entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            entry.compress_type = zipfile.ZIP_DEFLATED
            with reader.open(info) as stream, writer.open(entry, "w", force_zip64=True) as out:
                out.write(stream.read())
    return target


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


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _force_mapping(monkeypatch, cache):
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    monkeypatch.setattr(storage_module, "DEFAULT_CACHE_ROOT", cache)


def _inner_entries(path, member):
    """(entry, absolute data offset, raw stored bytes) of one member's arrays."""
    rows = []
    with zipfile.ZipFile(path) as archive, open(path, "rb") as handle:
        span = storage_module._stored_member_span(str(path), archive.getinfo(member))
        with archive.open(member) as stream, zipfile.ZipFile(stream) as nested:
            for entry in nested.infolist():
                start = storage_module._member_data_start(handle, span[0], entry)
                rows.append((entry, start, nested.read(entry)))
    return rows


def _array_fields(project):
    """Every restored array that comes from an NPY member (not the interleaved u/v)."""
    for name in ("results", "tfilter_results", "temporal_integration_results", "strain_results"):
        for result in getattr(project, name):
            for item in ("correlation", "exx", "eyy", "exy", "grid_x", "grid_y",
                         "inplane_jacobian", "affine_dudx", "affine_dudy", "affine_dvdx",
                         "affine_dvdy", "progressive_subset_size", "correction_source"):
                value = getattr(result, item)
                if isinstance(value, np.ndarray):
                    yield f"{name}.{item}", value


def test_new_projects_store_aligned_arrays_with_unchanged_npy_bytes(tmp_path):
    stored = _save(tmp_path / "stored.dicproj")
    deflated = _save(tmp_path / "deflated.dicproj", compression=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(stored) as archive:
        assert archive.testzip() is None
        outer = {info.filename: info for info in archive.infolist()}
        assert outer[ProjectFile.PROJECT_NAME].compress_type == zipfile.ZIP_DEFLATED
        for name, info in outer.items():
            if name.endswith(".npz"):
                assert info.compress_type == zipfile.ZIP_STORED
                with archive.open(info) as stream, zipfile.ZipFile(stream) as nested:
                    assert nested.testzip() is None
    for member in ARRAY_MEMBERS:
        new_rows = _inner_entries(stored, member)
        old_rows = _inner_entries(deflated, member)
        assert [row[0].filename for row in new_rows] == [row[0].filename for row in old_rows]
        for (entry, start, payload), (old_entry, _old_start, old_payload) in zip(new_rows, old_rows):
            assert entry.compress_type == zipfile.ZIP_STORED
            assert old_entry.compress_type == zipfile.ZIP_DEFLATED
            assert start % 64 == 0, (member, entry.filename)
            # The NPY member (header and C-order bytes) is the same as before.
            assert payload == old_payload, (member, entry.filename)
        with zipfile.ZipFile(stored) as archive:
            # The ordinary NumPy NPZ reader (also v1.12's small-project route).
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as arrays:
                assert set(arrays.files) == {row[0].filename[:-4] for row in new_rows}
    reference = _inner_entries(stored, ProjectFile.REFERENCE_NAME)
    assert {entry.compress_type for entry, *_ in reference} == {zipfile.ZIP_DEFLATED}


@pytest.mark.parametrize("layout", ["stored_arrays", "stored_arrays_deflated_outer",
                                    "deflated_arrays", "deflated_outer"])
def test_every_layout_loads_the_same_bytes_on_both_routes(tmp_path, monkeypatch, layout):
    stored = _save(tmp_path / "stored.dicproj")
    if layout == "stored_arrays":
        path = stored
    elif layout == "stored_arrays_deflated_outer":
        # No SHINARI version writes this; the arrays are copied, not mapped.
        path = _rewrap(stored, tmp_path / "outer.dicproj")
    else:
        path = _save(tmp_path / "deflated.dicproj", compression=zipfile.ZIP_DEFLATED)
        if layout == "deflated_outer":
            path = _rewrap(path, tmp_path / "outer.dicproj")
    expected = ProjectFile.load(str(stored))
    ram = ProjectFile.load(str(path))
    _same_project(ram, expected)
    original = _digest(path)
    _force_mapping(monkeypatch, tmp_path / "cache")
    mapped = ProjectFile.load(str(path))
    _same_project(mapped, expected)
    writable = {name: value.flags.writeable for name, value in _array_fields(mapped)}
    assert writable
    if layout == "stored_arrays":
        assert not any(writable.values()), writable
    else:
        # Decoded or copied private files keep their historical writable mappings.
        assert all(writable.values()), writable
    assert all(result.displacements.flags.writeable for result in mapped.results)
    assert _digest(path) == original


def test_mapped_arrays_are_read_only_and_never_copied(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    original = _digest(path)
    cache = tmp_path / "cache"
    _force_mapping(monkeypatch, cache)
    generated = []
    next_path = storage_module._Directory.next_path

    def record(owner, suffix=".npy"):
        result = next_path(owner, suffix)
        generated.append(result)
        return result

    monkeypatch.setattr(storage_module._Directory, "next_path", record)
    stages = []
    data = ProjectFile.load(str(path), progress=lambda done, total, stage: stages.append(stage))
    assert not any(stage.startswith("read:") for stage in stages)
    # Only the small deflated reference image is decoded.
    assert {stage for stage in stages if stage.startswith("decode:")} == {"decode:reference.npz"}
    # Private files: the 2 reference images and one interleaved displacement
    # series each for raw, filtered and integrated results.
    assert len(generated) == 5 and all(item.suffix == ".npy" for item in generated)
    for name, value in _array_fields(data):
        assert not value.flags.writeable, name
        with pytest.raises(ValueError, match="read-only"):
            value[(0,) * value.ndim] = 0
        view = np.asarray(value)[..., ::2]
        assert not view.flags.writeable
    assert _digest(path) == original
    # A 100-unit root plus the generated suffix stays within 220 UTF-16 units.
    units = lambda value: len(str(value).encode("utf-16-le")) // 2
    for item in generated:
        suffix = "\\" + str(item.relative_to(tmp_path)).replace("/", "\\")
        assert units(suffix) <= 120 and 100 + units(suffix) <= 220
    del data, value, view
    gc.collect()
    assert not list(cache.iterdir())


@WINDOWS
def test_saving_over_the_open_project_keeps_open_views(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    tmp_path = tmp_path / "日本語 フォルダ"
    tmp_path.mkdir()
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, cache)
    first = ProjectFile.load(str(path))
    before = [result.exx.copy() for result in first.results]
    with pytest.raises(PermissionError):
        # The plain replace is refused while the file is mapped ...
        os.replace(_save(tmp_path / "other.dicproj"), path)
    saved = _save(path, data=first, preset_extra={"generation": 1})
    # ... the save replaced it all the same, and the open views are unchanged.
    assert saved == path
    for result, expected in zip(first.results, before):
        _same_array(result.exx, expected)
    second = ProjectFile.load(str(path))
    assert second.preset["generation"] == 1
    _same_results(second.results, first.results)
    _same_results(second.strain_results, first.strain_results)
    # Two generations are mapped now (the replaced one has no name any more).
    _save(path, data=second, preset_extra={"generation": 2})
    assert ProjectFile.load(str(path)).preset["generation"] == 2
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "other.dicproj", "project.dicproj"]
    # Save As, then save over the new name, while the first file stays open.
    copy = _save(tmp_path / "copy.dicproj", data=first, preset_extra={"generation": 3})
    third = ProjectFile.load(str(copy))
    _save(copy, data=third, preset_extra={"generation": 4})
    assert ProjectFile.load(str(copy)).preset["generation"] == 4
    # Closing (releasing every view) frees both files completely.
    del first, second, third, result, expected
    gc.collect()
    os.replace(_save(tmp_path / "plain.dicproj"), path)
    path.unlink()
    copy.unlink()
    assert not list(cache.iterdir())


@pytest.mark.parametrize("stage", ["decode:reference.npz", "displacements",
                                   "restore:results.npz", "restore:strain.npz"])
def test_cancelled_load_releases_the_mapped_file(tmp_path, monkeypatch, stage):
    path = _save(tmp_path / "project.dicproj")
    original = _digest(path)
    cache = tmp_path / "cache"
    _force_mapping(monkeypatch, cache)
    cancelled = False

    def progress(done, total, current):
        nonlocal cancelled
        if current == stage:
            cancelled = True

    with pytest.raises(storage_module.ProjectLoadCancelled) as caught:
        ProjectFile.load(str(path), progress=progress, is_cancelled=lambda: cancelled)
    assert caught.value is not None
    gc.collect()
    assert not list(cache.iterdir())
    assert _digest(path) == original
    # No mapping survives the cancelled load: an ordinary replace works.
    os.replace(_save(tmp_path / "other.dicproj"), path)


@WINDOWS
def test_failed_replace_keeps_the_project_and_the_open_views(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    original = _digest(path)
    _force_mapping(monkeypatch, tmp_path / "cache")
    data = ProjectFile.load(str(path))
    expected = data.results[0].exx.copy()
    monkeypatch.setattr(io_handler, "replace_with_posix_semantics", lambda *args: False)
    with pytest.raises(PermissionError) as caught:
        _save(path, data=data, preset_extra={"generation": 1})
    assert getattr(caught.value, "winerror", None) == 5
    assert _digest(path) == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ["cache", "project.dicproj"]
    _same_array(data.results[0].exx, expected)


def _rename_once_free(source, target, seconds=5.0):
    """Rename a folder; a search indexer may briefly open files just written."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


@WINDOWS
def test_folders_holding_a_mapped_project_stay_locked_until_its_views_are_released(
        tmp_path, monkeypatch):
    # The manual (§12.1) states this limit: while arrays
    # are mapped from the project file, Windows refuses to rename or move the
    # folder that contains it and every folder above it. The copy route (other
    # drives, and every earlier version after loading) keeps no handle.
    grand = tmp_path / "data"
    parent = grand / "Trial001"
    parent.mkdir(parents=True)
    path = _save(parent / "project.dicproj")
    cache = tmp_path / "cache"
    _force_mapping(monkeypatch, cache)
    monkeypatch.setattr(storage_module, "MAP_STORED_IN_PLACE", False)
    copied = ProjectFile.load(str(path))
    assert copied.results[0].exx.flags.writeable
    expected = copied.results[0].exx.copy()
    _rename_once_free(parent, grand / "renamed")
    _rename_once_free(grand / "renamed", parent)
    del copied
    gc.collect()
    monkeypatch.setattr(storage_module, "MAP_STORED_IN_PLACE", True)
    mapped = ProjectFile.load(str(path))
    assert not mapped.results[0].exx.flags.writeable
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for source, target in ((parent, grand / "renamed"), (grand, tmp_path / "renamed"),
                           (parent, elsewhere / "Trial001")):
        with pytest.raises(PermissionError) as caught:
            os.rename(source, target)
        assert getattr(caught.value, "winerror", None) == 5, (source, target)
    # The file itself can still be renamed, as the documents say.
    os.rename(path, parent / "renamed.dicproj")
    os.rename(parent / "renamed.dicproj", path)
    _same_array(mapped.results[0].exx, expected)
    # Releasing every view (what quitting the application does) lifts the limit.
    del mapped, caught
    gc.collect()
    _rename_once_free(parent, grand / "renamed")
    _rename_once_free(grand, tmp_path / "renamed")
    assert not list(cache.iterdir())


@pytest.mark.parametrize("reason", ["no_posix_replace", "not_a_fixed_drive"])
def test_volume_that_cannot_keep_a_mapping_copies_arrays_instead(tmp_path, monkeypatch, reason):
    path = _save(tmp_path / "project.dicproj")
    expected = ProjectFile.load(str(path))
    original = _digest(path)
    cache = tmp_path / "cache"
    _force_mapping(monkeypatch, cache)
    if reason == "no_posix_replace" or os.name != "nt":
        monkeypatch.setattr(storage_module, "_open_for_mapping", lambda filename: None)
    else:
        monkeypatch.setattr(storage_module, "_on_fixed_drive", lambda filename: False)
    stages = []
    data = ProjectFile.load(str(path), progress=lambda done, total, stage: stages.append(stage))
    _same_project(data, expected)
    assert {"decode:" + member for member in ARRAY_MEMBERS} <= set(stages)
    assert all(value.flags.writeable for _name, value in _array_fields(data))
    if os.name == "nt":
        # Nothing maps the project file: an ordinary replace works.
        os.replace(_save(tmp_path / "other.dicproj"), path)
    else:
        assert _digest(path) == original


def test_arrays_another_writer_did_not_align_use_the_copy_route(tmp_path, monkeypatch):
    shape = (3, 4, 5)
    arrays = {name: np.arange(60, dtype=np.float64).reshape(shape) + offset
              for offset, name in enumerate(
                  ("u", "v", "exx", "eyy", "exy", "correlation", "grid_x", "grid_y"))}
    payload = io.BytesIO()
    np.savez(payload, **arrays)   # stored, without alignment padding
    path = tmp_path / "foreign.dicproj"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(ProjectFile.PROJECT_NAME, json.dumps({"preset": {}}))
        archive.writestr(zipfile.ZipInfo(ProjectFile.RESULTS_NAME), payload.getvalue())
    ram = ProjectFile.load(str(path))
    _force_mapping(monkeypatch, tmp_path / "cache")
    mapped = ProjectFile.load(str(path))
    _same_project(mapped, ram)
    for index, result in enumerate(mapped.results):
        _same_array(result.exx, arrays["exx"][index])


def test_a_process_exit_releases_the_mapped_project(tmp_path):
    path = _save(tmp_path / "project.dicproj")
    cache = tmp_path / "cache"
    script = """
import sys
from src.core import project_read_storage as storage
from src.core.io_handler import ProjectFile
storage.LARGE_PROJECT_BYTES = 1
held = ProjectFile.load(sys.argv[1], cache_root=sys.argv[2])
view = held.results[0].exx[:, 1:]
assert not view.flags.writeable
"""
    completed = subprocess.run([sys.executable, "-B", "-c", script, str(path), str(cache)],
                               cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert not list(cache.iterdir())
    path.unlink()


@WINDOWS
def test_another_process_can_save_over_a_project_open_here(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, tmp_path / "cache")
    data = ProjectFile.load(str(path))
    expected = data.results[1].exx.copy()
    script = """
import sys
from src.core.io_handler import ProjectFile
loaded = ProjectFile.load(sys.argv[1])
ProjectFile.save(sys.argv[1], preset={**loaded.preset, "writer": "other"},
                 results=loaded.results, source_path=loaded.source_path,
                 source_mode=loaded.source_mode)
"""
    completed = subprocess.run([sys.executable, "-B", "-c", script, str(path)],
                               cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert ProjectFile.load(str(path)).preset["writer"] == "other"
    _same_array(data.results[1].exx, expected)


@WINDOWS
def test_window_saves_over_its_open_project_before_and_after_closing(
        app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from src.gui.app_window import MainWindow

    path = _save(tmp_path / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = []
    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, _kind=kind, **kwargs: (
            messages.append((_kind, [str(item) for item in args[1:3]]))
            or (QMessageBox.Yes if _kind == "question" else QMessageBox.Ok)))
    window = MainWindow()
    for name in ("_request_raw_finite_strain_cache", "_prewarm_corrected_results_cache"):
        monkeypatch.setattr(window, name, lambda *args, **kwargs: None)

    def settle(seconds=30):
        deadline = time.monotonic() + seconds
        while window._io_thread is not None or window._project_load_request is not None:
            app.processEvents()
            assert time.monotonic() < deadline, "worker did not settle"
            time.sleep(0.005)
        app.processEvents()

    done = []
    window.project_load_finished.connect(lambda _token, _path, ok: done.append(ok))
    try:
        assert window._load_project_path(str(path))
        settle()
        assert done == [True]
        assert window._current_project_path == str(path)
        assert not window._results[0].exx.flags.writeable
        before = _digest(path)
        window._save_project_inplace()
        settle()
        assert not [item for item in messages if item[0] == "critical"], messages
        assert _digest(path) != before
        assert sorted(item.name for item in tmp_path.iterdir()) == ["cache", "project.dicproj"]
        _same_results(ProjectFile.load(str(path)).results, window._results)
    finally:
        window._shell_force_close = True
        assert window.close()
        window.deleteLater()   # as ShellWindow does when a project tab closes
        app.processEvents()
    del window
    gc.collect()
    # Whether or not a closed window is still referenced, the file can be
    # saved over again and deleted.
    _save(path, preset_extra={"generation": "after close"})
    assert ProjectFile.load(str(path)).preset["generation"] == "after close"
    path.unlink()
    assert sorted(item.name for item in tmp_path.iterdir()) == ["cache"]


# ---------------------------------------------------------------------------
# After opening: the CRC-32 of mapped arrays is checked in the background.
# ---------------------------------------------------------------------------

def _flip_array_byte(path, member=ProjectFile.RESULTS_NAME, name="exx.npy"):
    """Invert one byte of an array's data (not of its NPY header) in the file."""
    for entry, start, payload in _inner_entries(path, member):
        if entry.filename == name:
            header = io.BytesIO(payload)
            version = np.lib.format.read_magic(header)
            (np.lib.format.read_array_header_2_0 if version == (2, 0)
             else np.lib.format.read_array_header_1_0)(header)
            offset = start + header.tell() + 5
            break
    else:
        raise AssertionError(f"{member}/{name} not found")
    with open(path, "r+b") as handle:
        handle.seek(offset)
        value = handle.read(1)[0]
        handle.seek(offset)
        handle.write(bytes([value ^ 0xFF]))


def _finish(check, seconds=60):
    check.start()
    deadline = time.monotonic() + seconds
    while not check.done():
        assert time.monotonic() < deadline, "the check did not finish"
        time.sleep(0.01)
    assert check.close()
    return check


def _hold_checks(monkeypatch, release):
    """Keep check threads in their first CRC-32 block until ``release()`` is true.

    Returns the event set once a thread is held and the checks started since.
    A check that is closed meanwhile lets its thread go too, so no test leaves
    a thread behind.
    """
    entered = threading.Event()
    started = []
    real_crc32, real_start = zlib.crc32, storage_module.StoredArrayCheck.start

    def start(self):
        started.append(self)
        real_start(self)

    def crc32(*args):
        entered.set()
        me = threading.current_thread()
        mine = [check for check in started if check._thread is me]
        while not release() and not (mine and mine[0].stopped):
            time.sleep(0.005)
        return real_crc32(*args)

    monkeypatch.setattr(storage_module.StoredArrayCheck, "start", start)
    monkeypatch.setattr(storage_module, "zlib", types.SimpleNamespace(crc32=crc32))
    return entered, started


def _check_threads():
    return [thread for thread in threading.enumerate() if thread.name == "project-crc-check"]


def test_deferred_check_finds_a_damaged_array_that_opening_maps_silently(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    names = sorted(f"{member}/{row[0].filename}"
                   for member in ARRAY_MEMBERS for row in _inner_entries(path, member))
    # The small-project route reads, and so checks, every array itself.
    assert ProjectFile.load(str(path), deferred_check=True).stored_array_check is None
    _force_mapping(monkeypatch, tmp_path / "cache")
    assert ProjectFile.load(str(path)).stored_array_check is None   # only on request
    intact = ProjectFile.load(str(path), deferred_check=True)
    check = intact.stored_array_check
    assert sorted(check.names) == names   # every mapped array, and only those
    _finish(check)
    assert check.mismatched == [] and check.error is None
    assert check.checked_bytes == check.total_bytes > 0
    expected = intact.results[0].exx.copy()
    del intact, check
    gc.collect()
    _flip_array_byte(path)
    damaged = ProjectFile.load(str(path), deferred_check=True)
    # Opening maps the damaged value without noticing; the check names it.
    assert damaged.results[0].exx.tobytes() != expected.tobytes()
    check = _finish(damaged.stored_array_check)
    assert check.mismatched == [f"{ProjectFile.RESULTS_NAME}/exx.npy"]
    assert check.error is None
    # A load whose check is never started lets go of the file with its views.
    unstarted = ProjectFile.load(str(path), deferred_check=True)
    assert unstarted.stored_array_check is not None
    del damaged, check, unstarted
    gc.collect()
    os.replace(_save(tmp_path / "other.dicproj"), path)
    # The copy route still stops at the damaged member, as before v1.13.
    _flip_array_byte(path)
    monkeypatch.setattr(storage_module, "MAP_STORED_IN_PLACE", False)
    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        ProjectFile.load(str(path), deferred_check=True)


@WINDOWS
def test_saving_over_the_project_while_its_check_runs(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, tmp_path / "cache")
    data = ProjectFile.load(str(path), deferred_check=True)
    released = threading.Event()
    entered, _started = _hold_checks(monkeypatch, released.is_set)
    check = data.stored_array_check
    check.start()
    assert entered.wait(10)   # its thread reads the project through its own handle now
    _save(path, data=data, preset_extra={"generation": 1})
    assert ProjectFile.load(str(path)).preset["generation"] == 1
    assert sorted(item.name for item in tmp_path.iterdir()) == ["cache", "project.dicproj"]
    released.set()
    _finish(check)
    # It went on with the file the views map, which the save did not change.
    assert check.mismatched == [] and check.error is None
    assert check.checked_bytes == check.total_bytes


def test_closing_a_running_check_ends_its_thread_and_frees_the_file(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, tmp_path / "cache")
    data = ProjectFile.load(str(path), deferred_check=True)
    check = data.stored_array_check
    entered, _started = _hold_checks(monkeypatch, lambda: False)   # held until closed
    check.start()
    assert entered.wait(10)
    started = time.monotonic()
    assert check.close(timeout=5)   # it stops at its next block
    assert time.monotonic() - started < 1
    assert check.done() and check.mismatched == [] and not _check_threads()
    check.start()   # never again after a close
    assert not _check_threads()
    del data, check
    gc.collect()
    # Neither the views nor the check hold the project any more.
    os.replace(_save(tmp_path / "other.dicproj"), path)


def test_a_paused_check_reads_nothing_until_resumed_and_still_closes(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, tmp_path / "cache")
    data = ProjectFile.load(str(path), deferred_check=True)
    check = data.stored_array_check
    check.pause()
    check.start()
    time.sleep(0.2)
    assert check.checked_bytes == 0 and not check.done()
    check.pause(False)
    _finish(check)
    assert check.mismatched == [] and check.checked_bytes == check.total_bytes
    # A close ends a paused check too, without waiting for a resume.
    other = ProjectFile.load(str(path), deferred_check=True).stored_array_check
    other.pause()
    other.start()
    assert other.close(timeout=5) and other.done() and not _check_threads()


def test_the_check_reads_no_faster_than_its_limit(tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj")
    _force_mapping(monkeypatch, tmp_path / "cache")
    check = ProjectFile.load(str(path), deferred_check=True).stored_array_check
    monkeypatch.setattr(check, "MAX_BYTES_PER_SECOND", check.total_bytes / 0.5)
    started = time.monotonic()
    _finish(check)
    # The whole fixture at twice its size per second takes about half a second.
    assert time.monotonic() - started >= 0.4
    assert check.mismatched == [] and check.checked_bytes == check.total_bytes


# ---------------------------------------------------------------------------
# A disk that can be unplugged (USB and the like) gets copies, not mappings.
# ---------------------------------------------------------------------------

_DISKS = {"usb": (7, False), "sd_card": (12, False), "removable_media": (11, True),
          "query_failed": None, "nvme": (17, False), "sata": (11, False)}


def _answer_disk_query(monkeypatch, answer):
    """Replace DeviceIoControl with the storage descriptor Windows would return."""
    kernel32 = storage_module._windows_api()[2]
    calls = []

    def device_io_control(handle, code, query, query_size, out, out_size, returned,
                          overlapped):
        calls.append(code)
        if answer is None:
            return 0
        bus_type, removable = answer
        descriptor = bytearray(40)   # STORAGE_DEVICE_DESCRIPTOR without strings
        struct.pack_into("<II", descriptor, 0, len(descriptor), len(descriptor))
        descriptor[10] = int(removable)
        struct.pack_into("<I", descriptor, 28, bus_type)
        ctypes.memmove(out, bytes(descriptor), len(descriptor))
        returned.contents.value = len(descriptor)
        return 1

    monkeypatch.setattr(kernel32, "DeviceIoControl", device_io_control)
    return calls


@WINDOWS
@pytest.mark.parametrize("disk", sorted(_DISKS))
def test_a_disk_that_can_be_unplugged_gets_copies_instead_of_mappings(
        tmp_path, monkeypatch, disk):
    path = _save(tmp_path / "project.dicproj")
    expected = ProjectFile.load(str(path))
    _force_mapping(monkeypatch, tmp_path / "cache")
    calls = _answer_disk_query(monkeypatch, _DISKS[disk])
    stages = []
    data = ProjectFile.load(str(path), deferred_check=True,
                            progress=lambda done, total, stage: stages.append(stage))
    assert calls and set(calls) == {storage_module._IOCTL_STORAGE_QUERY_PROPERTY}
    _same_project(data, expected)
    writable = [value.flags.writeable for _name, value in _array_fields(data)]
    if disk in ("nvme", "sata"):
        assert not any(writable) and data.stored_array_check is not None
        data.stored_array_check.close()
    else:
        # Copied as before v1.13 (also when Windows cannot tell the disk type):
        # nothing maps the file, so nothing is left to check either.
        assert all(writable) and data.stored_array_check is None
        assert {"decode:" + member for member in ARRAY_MEMBERS} <= set(stages)
        os.replace(_save(tmp_path / "other.dicproj"), path)


@WINDOWS
def test_the_system_drive_answers_the_disk_query_without_administrator_rights():
    # Real calls on this PC's system drive only; no other drive is asked.
    system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    bus = storage_module._volume_bus(system)
    assert bus is not None
    bus_type, removable = bus
    assert not removable and bus_type not in storage_module._DETACHABLE_BUS_TYPES, bus
    assert not storage_module._may_detach(system)


# ---------------------------------------------------------------------------
# The window: the check after opening, and closing a tab lets go of the file.
# ---------------------------------------------------------------------------

def _record_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    messages = []
    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, _kind=kind, **kwargs: (
            messages.append((_kind, [str(item) for item in args[1:3]]))
            or (QMessageBox.Yes if _kind == "question" else QMessageBox.Ok)))
    return messages


def _settle(app, window, seconds=30):
    deadline = time.monotonic() + seconds
    while window._io_thread is not None or window._project_load_request is not None:
        app.processEvents()
        assert time.monotonic() < deadline, "worker did not settle"
        time.sleep(0.005)
    app.processEvents()


def _open_in_window(app, monkeypatch, path):
    from src.gui.app_window import MainWindow

    window = MainWindow()
    for name in ("_request_raw_finite_strain_cache", "_prewarm_corrected_results_cache"):
        monkeypatch.setattr(window, name, lambda *args, **kwargs: None)
    done = []
    window.project_load_finished.connect(lambda _token, _path, ok: done.append(ok))
    assert window._load_project_path(str(path))
    _settle(app, window)
    assert done == [True]
    return window


def _await_check(app, window, seconds=60):
    deadline = time.monotonic() + seconds
    while window._stored_array_check is not None:
        app.processEvents()
        assert time.monotonic() < deadline, "the check did not finish"
        time.sleep(0.01)
    app.processEvents()


def _close(app, window):
    window._shell_force_close = True
    assert window.close()
    window.deleteLater()   # as ShellWindow does when a project tab closes
    app.processEvents()


@WINDOWS
@pytest.mark.parametrize("case", ["intact", "damaged", "damaged_then_replaced"])
def test_window_warns_once_after_opening_a_project_with_a_damaged_array(
        app, tmp_path, monkeypatch, caplog, case):
    path = _save(tmp_path / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    if case != "intact":
        _flip_array_byte(path)
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    caplog.set_level(logging.INFO, logger="src.gui.app_window")
    released = threading.Event()
    if case == "damaged_then_replaced":
        entered, _started = _hold_checks(monkeypatch, released.is_set)
    else:
        released.set()
    window = _open_in_window(app, monkeypatch, path)
    try:
        assert not window._results[0].exx.flags.writeable   # mapped, opened at once
        if case == "damaged_then_replaced":
            assert entered.wait(10)
            # New results (an analysis or another input) replace the project's
            # before its check ends: the damaged values are no longer shown,
            # so the next poll ends the check (reopening checks again).
            window._results_generation += 1
            _await_check(app, window)
            released.set()
            for thread in _check_threads():
                thread.join(10)
            assert not _check_threads()
        _await_check(app, window)
        warnings = [text for kind, text in messages if kind == "warning"]
        if case == "damaged":
            assert len(warnings) == 1, messages
            title, text = warnings[0]
            assert "project.dicproj" in text and text.count("\n") == 1, text
            # The log names the damaged array.
            assert f"{ProjectFile.RESULTS_NAME}/exx.npy" in caplog.text
        else:
            assert not warnings, messages
        if case == "intact":
            assert "Checked the CRC-32 of" in caplog.text
        elif case == "damaged_then_replaced":
            assert "its results were replaced" in caplog.text
        assert not [item for item in messages if item[0] == "critical"], messages
    finally:
        _close(app, window)


@WINDOWS
def test_opening_another_project_ends_the_previous_check(app, tmp_path, monkeypatch):
    extra = {"method": "TplMatch", "strain_measure": "engineering"}
    first = _save(tmp_path / "first.dicproj", preset_extra=extra)
    second = _save(tmp_path / "second.dicproj", preset_extra=extra)
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    go = threading.Event()
    entered, checks = _hold_checks(monkeypatch, go.is_set)
    window = _open_in_window(app, monkeypatch, first)
    try:
        assert entered.wait(10) and len(checks) == 1   # the first check holds its handles
        outcome = []
        window.project_load_finished.connect(lambda _token, _path, ok: outcome.append(ok))
        assert window._load_project_path(str(second))
        _settle(app, window)
        assert outcome == [True]
        # The new project's check replaced the first one, which has ended.
        assert len(checks) == 2 and checks[0].stopped
        checks[0]._thread.join(5)
        assert not checks[0]._thread.is_alive() and checks[0].mismatched == []
        assert window._stored_array_check is checks[1]
        go.set()
        _await_check(app, window)
        assert checks[1].mismatched == [] and checks[1].checked_bytes == checks[1].total_bytes
        gc.collect()
        # Nothing holds the first project's file any more.
        os.replace(_save(tmp_path / "other.dicproj"), first)
        assert not [item for item in messages if item[0] in ("warning", "critical")], messages
    finally:
        go.set()
        _close(app, window)


@WINDOWS
def test_quitting_the_application_ends_a_running_check(app, tmp_path, monkeypatch):
    from src.gui.shell_window import ShellWindow

    path = _save(tmp_path / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    entered, checks = _hold_checks(monkeypatch, lambda: False)   # held until closed
    shell = ShellWindow()
    try:
        if shell._tabs.count() == 0:
            shell.add_project_tab()
        window = shell._tabs.currentWidget()
        for name in ("_request_raw_finite_strain_cache", "_prewarm_corrected_results_cache"):
            monkeypatch.setattr(window, name, lambda *args, **kwargs: None)
        assert window._load_project_path(str(path))
        _settle(app, window)
        assert entered.wait(10) and _check_threads()
        started = time.monotonic()
        assert shell.close()   # what quitting does: every tab closes
        assert time.monotonic() - started < 5
        app.processEvents()
        assert checks and all(check.done() for check in checks) and not _check_threads()
        assert not [item for item in messages if item[0] in ("warning", "critical")], messages
    finally:
        for index in range(shell._tabs.count()):
            shell._tabs.widget(index)._shell_force_close = True
        shell.close()


def test_a_process_exits_without_waiting_for_its_check(tmp_path):
    path = _save(tmp_path / "project.dicproj")
    cache = tmp_path / "cache"
    script = """
import sys, time
from src.core import project_read_storage as storage
from src.core.io_handler import ProjectFile
storage.LARGE_PROJECT_BYTES = 1
storage.StoredArrayCheck.MAX_BYTES_PER_SECOND = 1   # would take days
held = ProjectFile.load(sys.argv[1], cache_root=sys.argv[2], deferred_check=True)
held.stored_array_check.start()
time.sleep(0.2)
assert not held.stored_array_check.done()
"""
    started = time.monotonic()
    completed = subprocess.run([sys.executable, "-B", "-c", script, str(path), str(cache)],
                               cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert time.monotonic() - started < 30
    assert not list(cache.iterdir())
    path.unlink()   # nothing holds the file after the process ended


@WINDOWS
def test_window_pauses_its_check_while_it_plays(app, tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    _record_dialogs(monkeypatch)
    released = threading.Event()
    entered, _started = _hold_checks(monkeypatch, released.is_set)
    window = _open_in_window(app, monkeypatch, path)
    try:
        check = window._stored_array_check
        assert entered.wait(10)   # in its first block
        playing = {"on": True}
        # (No source images here, so the window has no player of its own.)
        monkeypatch.setattr(window, "_playback", types.SimpleNamespace(
            is_playing=lambda: playing["on"], pause=lambda: None))
        window._poll_stored_array_check()
        released.set()
        deadline = time.monotonic() + 10
        while not check.checked_bytes:   # its first block ends ...
            assert time.monotonic() < deadline
            time.sleep(0.005)
        held = check.checked_bytes
        time.sleep(0.3)
        # Held before its next block while the window plays ...
        assert check.checked_bytes == held < check.total_bytes and not check.done()
        playing["on"] = False
        # ... and it goes on once playback stops.
        _await_check(app, window)
        assert check.done() and check.mismatched == []
        assert check.checked_bytes == check.total_bytes
    finally:
        _close(app, window)


@WINDOWS
def test_window_saves_and_closes_while_its_check_runs(app, tmp_path, monkeypatch):
    path = _save(tmp_path / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    entered, checks = _hold_checks(monkeypatch, lambda: False)   # held until closed
    window = _open_in_window(app, monkeypatch, path)
    closed = False
    try:
        assert entered.wait(10) and _check_threads()   # the check holds its handles
        before = _digest(path)
        window._save_project_inplace()
        _settle(app, window)
        assert not [item for item in messages if item[0] == "critical"], messages
        assert _digest(path) != before
        assert sorted(item.name for item in tmp_path.iterdir()) == ["cache", "project.dicproj"]
        assert window._stored_array_check is checks[-1]   # still running
        started = time.monotonic()
        _close(app, window)
        closed = True
        assert time.monotonic() - started < 5
        # The close ended the check: no thread is left and nothing is reported.
        assert checks[-1].done() and not _check_threads()
        for _ in range(5):
            app.processEvents()
            time.sleep(0.05)
        assert not [item for item in messages if item[0] == "warning"], messages
    finally:
        if not closed:
            _close(app, window)


@WINDOWS
def test_closing_waits_at_most_a_second_for_a_check_whose_read_stalls(
        app, tmp_path, monkeypatch, caplog):
    # A close waits for the check to finish the block it
    # reads, and a read the disk does not answer holds the close for a second
    # at most. The check then stops once that read returns, and only then lets
    # go of the file, so the folders that hold it can be renamed again.
    grand = tmp_path / "data"
    parent = grand / "Trial001"
    parent.mkdir(parents=True)
    path = _save(parent / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    caplog.set_level(logging.INFO, logger="src.gui.app_window")
    disk = threading.Event()
    entered = threading.Event()
    real_crc32 = zlib.crc32

    def crc32(*args):
        if threading.current_thread().name == "project-crc-check":
            entered.set()
            disk.wait(30)   # its read returns only once the disk answers
        return real_crc32(*args)

    monkeypatch.setattr(storage_module, "zlib", types.SimpleNamespace(crc32=crc32))
    window = _open_in_window(app, monkeypatch, path)
    closed = False
    try:
        check = window._stored_array_check
        assert check is not None and entered.wait(10)
        started = time.monotonic()
        _close(app, window)
        closed = True
        waited = time.monotonic() - started
        # The close waited a second for the check, then went on without it.
        assert 0.9 <= waited < 10, waited
        assert "ends in the background" in caplog.text
        assert not check.done() and _check_threads()
        gc.collect()
        # The closed tab dropped its views; the stalled check still holds the file.
        for source, target in ((parent, grand / "renamed"), (grand, tmp_path / "renamed")):
            with pytest.raises(PermissionError):
                os.rename(source, target)
        disk.set()
        for thread in _check_threads():
            thread.join(10)
        assert check.done() and not _check_threads() and check.mismatched == []
        _rename_once_free(parent, grand / "renamed")
        _rename_once_free(grand, tmp_path / "renamed")
        app.processEvents()
        assert window._results == []
        assert not [item for item in messages if item[0] in ("warning", "critical")], messages
    finally:
        disk.set()
        if not closed:
            _close(app, window)


@WINDOWS
def test_closing_the_tab_lets_go_of_the_project_file_and_its_folders(
        app, tmp_path, monkeypatch):
    # v1.13 maps the arrays of a large project from its file. While a view
    # lives, Windows refuses to rename the folders that hold the file; the
    # closed window's Python object lives on (closures, an event filter and
    # the panels' providers refer to it), so closing must drop its views.
    grand = tmp_path / "data"
    parent = grand / "Trial001"
    parent.mkdir(parents=True)
    path = _save(parent / "project.dicproj",
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    _force_mapping(monkeypatch, tmp_path / "cache")
    messages = _record_dialogs(monkeypatch)
    window = _open_in_window(app, monkeypatch, path)
    kept_alive = window
    try:
        _await_check(app, window)
        assert not window._results[0].exx.flags.writeable
        with pytest.raises(PermissionError):
            os.rename(parent, grand / "renamed")   # held while the project is open
        generation = window._results_generation
        window._shell_force_close = True
        assert window.close()
        # Notifications that arrive after the close (before Qt deletes the
        # window) find the released attributes behind the closing gate.
        window._prepare_restored_project_views(generation)
        window._prepare_restored_project_views(window._results_generation)
        window._poll_stored_array_check()
        window._update_display()
        window.deleteLater()
        app.processEvents()
    finally:
        del window
    gc.collect()
    _rename_once_free(parent, grand / "renamed")
    _rename_once_free(grand, tmp_path / "renamed")
    assert kept_alive._results == [] and kept_alive._current_result is None
    assert kept_alive._results_generation != generation
    assert not [item for item in messages if item[0] in ("warning", "critical")], messages


@WINDOWS
def test_closing_the_tab_of_an_older_project_removes_its_private_copies(
        app, tmp_path, monkeypatch):
    # A project saved before v1.13 (deflated arrays) is decoded into private
    # files; a closed tab whose object lives on used to keep them until exit.
    path = _save(tmp_path / "project.dicproj", compression=zipfile.ZIP_DEFLATED,
                 preset_extra={"method": "TplMatch", "strain_measure": "engineering"})
    cache = tmp_path / "cache"
    _force_mapping(monkeypatch, cache)
    messages = _record_dialogs(monkeypatch)
    window = _open_in_window(app, monkeypatch, path)
    kept_alive = window
    assert window._results[0].exx.flags.writeable and window._stored_array_check is None
    assert any(cache.iterdir())
    try:
        _close(app, window)
    finally:
        del window
    gc.collect()
    assert not list(cache.iterdir())
    assert kept_alive._results == []
    assert not [item for item in messages if item[0] in ("warning", "critical")], messages
