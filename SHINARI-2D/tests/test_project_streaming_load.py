"""Large-project loading contracts with small archives forced onto disk.

These are bounded fixtures, not a performance claim about a 3000-frame project.
"""
from dataclasses import fields
import gc
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from src.core.io_handler import ProjectFile, ProjectLoadCancelled
from src.core import project_read_storage as storage_module


def _npz(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def _project(path, *, dtype=np.float64, optional=True, legacy_jacobian=False):
    shape = (3, 4, 5)
    base = np.arange(np.prod(shape), dtype=dtype).reshape(shape) / 123.0
    base[0, 0, 0] = np.nan
    base[2, 1, 1] = -0.0
    arrays = {name: np.asfortranarray(base + offset) for offset, name in enumerate(
        ("u", "v", "exx", "eyy", "exy", "correlation", "grid_x", "grid_y"))}
    arrays["u"] = base.copy()
    if optional:
        arrays.update({name: base * (i + 1) for i, name in enumerate(
            ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS)})
        arrays["strain_from_affine"] = np.array([True, False, True])
        arrays["inplane_jacobian"] = base + 1
        arrays["progressive_subset_size"] = np.full(shape, 9, dtype=np.int64)
        arrays["correction_source"] = np.ones(shape, dtype=np.uint8)
        arrays["correction_source_present"] = np.array([True, False, True])
    derived = {name: value.astype(np.float16) for name, value in arrays.items()
               if name in (*ProjectFile.TFILTER_BASE_FLOAT32_FIELDS,
                           *ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS)}
    if optional:
        derived["strain_from_affine"] = np.ones(3, dtype=np.bool_)
        derived["inplane_jacobian"] = np.ones(shape, dtype=np.float16)
        derived["inplane_jacobian"][1] = np.nan
    meta = {"preset": {"method": "icgn", "strain_measure": "green_lagrange"},
            "n_frames": 3, "source_path": "unchanged/source.tif", "source_mode": "tiff",
            "created_at": "2026-10-27", "version": "legacy",
            "tfilter_meta": {"window": 3}, "temporal_integration_meta": {"window": 5, "strain_source": "grid"},
            "strain_meta": {"measure": "green_lagrange"}}
    members = {ProjectFile.PROJECT_NAME: json.dumps(meta).encode(),
               ProjectFile.RESULTS_NAME: _npz(**arrays),
               ProjectFile.REFERENCE_NAME: _npz(
                   reference_frame=np.arange(40, dtype=np.uint16).reshape(5, 8),
                   analysis_reference_frame=np.ones((5, 8), dtype=np.float32)),
               ProjectFile.TFILTER_NAME: _npz(**derived),
               ProjectFile.STRAIN_NAME: _npz(**{k: v for k, v in derived.items()
                   if k in ("exx", "eyy", "exy", "inplane_jacobian")})}
    temporal = dict(derived)
    if optional and not legacy_jacobian:
        temporal["inplane_jacobian_present"] = np.array([True, False, True])
    members[ProjectFile.TEMPORAL_INTEGRATION_NAME] = _npz(**temporal)
    _write_members(path, members)
    return arrays, members


def _write_members(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("optional", [True, False])
def test_mapped_project_matches_ram_dtype_bytes_metadata_and_legacy(
        tmp_path, monkeypatch, dtype, optional):
    path = tmp_path / "original.dicproj"
    arrays, _ = _project(path, dtype=dtype, optional=optional, legacy_jacobian=True)
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    ram = ProjectFile.load(str(path))
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    mapped = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    _same_project(mapped, ram)
    for i, result in enumerate(mapped.results):
        _same_array(result.u, arrays["u"][i])
        _same_array(result.exx, arrays["exx"][i])
    assert all(result.exx.dtype == np.float32 for result in mapped.strain_results)
    assert mapped.temporal_integration_results[1].inplane_jacobian is None
    # Historical in-memory results are writable; only private cache bytes change.
    mapped.results[0].exx[1, 1] = -1
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original


def test_large_route_never_reads_complete_npz_or_stacks_displacement(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _project(path)
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    original_read = zipfile.ZipFile.read
    reads = []
    original_chunk = zipfile.ZipExtFile.read

    def read(archive, name, *args, **kwargs):
        assert not str(name).endswith(".npz")
        return original_read(archive, name, *args, **kwargs)

    def chunk(reader, size=-1):
        if reader.name.endswith((".npz", ".npy")):
            reads.append(size)
            assert 0 < size <= storage_module.COPY_BLOCK_BYTES
        return original_chunk(reader, size)

    def stack(*args, **kwargs):
        raise AssertionError("full displacement stack is forbidden on mapped route")

    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    monkeypatch.setattr(zipfile.ZipExtFile, "read", chunk)
    monkeypatch.setattr(np, "stack", stack)
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    assert reads and len(data.results) == 3


def test_array_views_own_mapping_after_project_and_results_are_gone(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _project(path)
    cache = tmp_path / "cache"
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    data = ProjectFile.load(str(path), cache_root=cache)
    view = np.asarray(data.results[1].exx)[1:, ::2]
    expected = view.copy()
    del data
    gc.collect()
    assert list(cache.iterdir())
    _same_array(view, expected)
    del view
    gc.collect()
    assert not list(cache.iterdir())


def test_normal_process_exit_releases_cache_even_with_live_global_results(tmp_path):
    path, cache = tmp_path / "original.dicproj", tmp_path / "cache"
    _project(path)
    # A closed Qt window may remain referenced by Python until interpreter
    # shutdown. Do not rely on deleting its results or an explicit gc.collect.
    script = """
import sys
from pathlib import Path
from src.core import project_read_storage as storage
from src.core.io_handler import ProjectFile
storage.LARGE_PROJECT_BYTES = 1
held = ProjectFile.load(sys.argv[1], cache_root=sys.argv[2])
view = held.results[0].exx[:, 1:]
assert list(Path(sys.argv[2]).rglob('*.npy'))
assert len(held.results) == 3
"""
    completed = subprocess.run([sys.executable, "-B", "-c", script, str(path), str(cache)],
                               cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert not list(cache.iterdir()), completed.stderr


def test_progress_reports_actual_member_bytes_and_restored_frames(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _, members = _project(path)
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    reports = []
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache",
                            progress=lambda *args: reports.append(args))
    assert len(data.results) == 3
    for done, total, stage in reports:
        assert 0 <= done <= total
        if stage.startswith("read:"):
            assert total == len(members[stage[5:]])
        if stage.startswith("restore:"):
            assert total == 3
    for member, payload in members.items():
        if member.endswith(".npz"):
            assert (0, len(payload), "read:" + member) in reports
            assert (len(payload), len(payload), "read:" + member) in reports
            with zipfile.ZipFile(io.BytesIO(payload)) as inner:
                total = sum(i.file_size for i in inner.infolist())
            assert (total, total, "decode:" + member) in reports


@pytest.mark.parametrize("stage", ["read:results.npz", "decode:results.npz",
    "displacements", "restore:results.npz", "cast", "read:strain.npz",
    "decode:strain.npz", "restore:strain.npz", "read:tfilter.npz",
    "read:temporal_p.npz", "read:reference.npz"])
def test_cancel_releases_private_files_even_when_exception_is_retained(
        tmp_path, monkeypatch, stage):
    path = tmp_path / "original.dicproj"
    _project(path)
    original = path.read_bytes()
    cache = tmp_path / "cache"
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    monkeypatch.setattr(storage_module, "COPY_BLOCK_BYTES", 128)
    cancelled = False

    def progress(done, total, current):
        nonlocal cancelled
        if current == stage and done > 0:
            cancelled = True

    with pytest.raises(ProjectLoadCancelled) as caught:
        ProjectFile.load(str(path), cache_root=cache, progress=progress,
                         is_cancelled=lambda: cancelled)
    assert caught.value is not None
    gc.collect()
    assert not list(cache.iterdir())
    assert path.read_bytes() == original


def test_mapped_results_remain_compatible_with_existing_save_api(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _project(path)
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    saved = ProjectFile.save(str(tmp_path / "saved.dicproj"), preset=data.preset,
        results=data.results, tfilter_results=data.tfilter_results,
        tfilter_meta=data.tfilter_meta, strain_results=data.strain_results,
        strain_meta=data.strain_meta,
        temporal_integration_results=data.temporal_integration_results,
        temporal_integration_meta=data.temporal_integration_meta,
        reference_frame=data.reference_frame,
        analysis_reference_frame=data.analysis_reference_frame)
    again = ProjectFile.load(str(saved), cache_root=tmp_path / "cache2")
    for name in ("results", "tfilter_results", "strain_results", "temporal_integration_results"):
        _same_results(getattr(again, name), getattr(data, name))


def test_bad_optional_cache_keeps_existing_fallback(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _, members = _project(path, optional=False)
    members[ProjectFile.STRAIN_NAME] = b"invalid zip"
    members[ProjectFile.TFILTER_NAME] = _npz(exx=np.ones((3, 4, 5)))
    _write_members(path, members)
    ram = ProjectFile.load(str(path))
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    mapped = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    _same_project(mapped, ram)
    assert mapped.strain_results == []
    assert mapped.tfilter_restore_issue == "legacy_strain_only"


def test_highly_compressed_large_fields_switch_before_array_inflation(tmp_path, monkeypatch):
    path = tmp_path / "compressed.dicproj"
    shape = (3, 64, 64)
    payload = _npz(**{name: np.zeros(shape, dtype=np.float64) for name in
                     ("u", "v", "exx", "eyy", "exy", "grid_x", "grid_y", "correlation")})
    limit = 64 * 1024
    assert len(payload) < limit
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", limit)
    _write_members(path, {"project.json": b'{"preset":{}}', "results.npz": payload})
    data = ProjectFile.load(str(path), cache_root=tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir())
    assert data.results[0].u.dtype == np.float64
    assert not np.any(data.results[0].u)


def test_failed_required_array_releases_files_with_retained_traceback(tmp_path, monkeypatch):
    path = tmp_path / "incomplete.dicproj"
    _write_members(path, {"project.json": b'{"preset":{}}',
                         "results.npz": _npz(u=np.ones((3, 4, 5)))})
    cache = tmp_path / "cache"
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    with pytest.raises(KeyError) as caught:
        ProjectFile.load(str(path), cache_root=cache)
    assert caught.value is not None
    gc.collect()
    assert not list(cache.iterdir())


def test_one_project_release_does_not_remove_other_live_project(tmp_path, monkeypatch):
    path = tmp_path / "original.dicproj"
    _project(path)
    cache = tmp_path / "cache"
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    first = ProjectFile.load(str(path), cache_root=cache)
    second = ProjectFile.load(str(path), cache_root=cache)
    assert len(list(cache.iterdir())) == 2
    expected = second.results[0].exx.copy()
    del first
    gc.collect()
    assert len(list(cache.iterdir())) == 1
    _same_array(second.results[0].exx, expected)
    del second
    gc.collect()
    assert not list(cache.iterdir())


def test_generated_paths_with_100_unit_root_and_windows_cleanup(tmp_path, monkeypatch):
    # Measure every real generated name (including transient NPZ), then replace
    # the installation root by 100 UTF-16 units. All writes stay in the runner's
    # temporary directory, also when these tests run against a Portable copy.
    units = lambda value: len(str(value).encode("utf-16-le")) // 2
    generated = []
    original = storage_module._Directory.next_path

    def next_path(owner, suffix=".npy"):
        result = original(owner, suffix)
        generated.append(result)
        return result

    monkeypatch.setattr(storage_module._Directory, "next_path", next_path)
    path = tmp_path / "input.dicproj"
    _project(path)
    monkeypatch.setattr(storage_module, "LARGE_PROJECT_BYTES", 1)
    data = ProjectFile.load(str(path), cache_root=tmp_path / "output" / "pread")
    assert generated and any(p.suffix == ".npz" for p in generated)
    for item in generated:
        suffix = "\\" + str(item.relative_to(tmp_path)).replace("/", "\\")
        assert units(suffix) <= 120
        assert 100 + units(suffix) <= 220
    del data
    gc.collect()
    assert not list((tmp_path / "output" / "pread").iterdir())
