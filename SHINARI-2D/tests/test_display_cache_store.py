"""Typed storage, completed-frame reuse and live-view ownership contracts."""
from __future__ import annotations

import gc
import hashlib
import json
import math
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
import threading
import time
import zlib

import numpy as np
import pytest

from src.gui import display_cache_store as store_module

from src.gui.display_cache_store import (
    MAX_SLAB_BYTES, STAGING_ALIGNMENT, AttachedArrays, DisplayCacheStore, attach_array,
    content_digest, default_ram_budget_bytes, write_arrays,
)


COMPONENTS = (
    "u", "v", "exx", "eyy", "exy", "e1", "e2", "theta_p",
    "correlation", "ezz", "ezz_finite", "gamma_eq",
)


def _components(frame=0):
    result = {}
    for index, name in enumerate(COMPONENTS):
        dtype = np.float32 if name in ("u", "v", "correlation") else np.float64
        # Non-contiguous input views exercise copying without changing either
        # logical order or dtype. Signed zero and NaN payloads test bytes too.
        a = (np.arange(48, dtype=dtype).reshape(6, 8) + .03125 * index + frame)[:, ::2]
        a[0, 0] = -0.0
        if dtype is np.float64:
            a[1, 0] = np.array([0x7FF8000000000001], np.uint64).view(np.float64)[0]
        else:
            a[1, 0] = np.array([0x7FC00001], np.uint32).view(np.float32)[0]
        result[name] = a
    return result


def _specs(values):
    return {name: {"dtype": a.dtype.str, "shape": a.shape} for name, a in values.items()}


def _digest(values):
    value = hashlib.sha256()
    for name, a in sorted(values.items()):
        value.update(name.encode())
        value.update(a.dtype.str.encode())
        value.update(str(a.shape).encode())
        value.update(a.tobytes())
    return value.hexdigest()


def _settings(**values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _assert_values(actual, expected):
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        a = actual[name]
        assert a.dtype == reference.dtype and a.shape == reference.shape, name
        np.testing.assert_array_equal(np.isnan(a), np.isnan(reference), err_msg=name)
        assert a.tobytes() == reference.tobytes(), name
        assert not a.flags.writeable, name


def _write_frame(store, values, *, series="series", index=0, count=1, settings=None, metadata=None):
    settings = settings or _settings(mode="raw")
    allocations = store.allocate_frame(series, index, count, _specs(values),
        result_digest=_digest(values), settings_digest=settings)
    assert store.get_frame(series, index) is None
    for name, allocation in allocations.items():
        allocation.array[...] = values[name]
    store.commit_frame(series, index, metadata=metadata or {"frame": index})
    return allocations


@pytest.mark.parametrize("budget", [0, 1024 * 1024], ids=["disk", "ram"])
def test_all_components_keep_dtype_shape_nan_and_bytes_and_publish_only_on_commit(tmp_path, budget):
    store = DisplayCacheStore(tmp_path / "cache", ram_budget_bytes=budget)
    allocations = []
    try:
        # Visiting a later frame first must not expose unwritten earlier slots.
        for index in (2, 0, 1):
            values = _components(index)
            allocations.append(_write_frame(store, values, index=index, count=3))
            _assert_values(store.get_frame("series", index), values)
            if index == 2:
                assert store.get_frame("series", 0) is None
                assert store.get_frame("series", 1) is None
        for index in range(3):
            _assert_values(store.get_frame("series", index), _components(index))
        kinds = {a.descriptor["kind"] for group in allocations for a in group.values()}
        assert kinds == ({"memmap"} if budget == 0 else {"shared_memory"})
        assert store.ram_allocated_bytes <= budget
    finally:
        store.close()


def test_slab_layout_is_frame_then_component_then_point_with_separate_dtypes(tmp_path):
    store = DisplayCacheStore(tmp_path / "layout", ram_budget_bytes=1024 * 1024)
    try:
        values = _components()
        first = _write_frame(store, values, count=3)
        second = _write_frame(store, _components(1), index=1, count=3)
        for dtype in (np.dtype("float32"), np.dtype("float64")):
            names = [name for name, a in values.items() if a.dtype == dtype]
            plane_bytes = values[names[0]].nbytes
            descriptors = [first[name].descriptor for name in names]
            assert len({d["name"] for d in descriptors}) == 1
            offsets = sorted(d["offset"] for d in descriptors)
            assert offsets == list(range(offsets[0], offsets[0] + len(names) * plane_bytes, plane_bytes))
            for name in names:
                assert second[name].descriptor["offset"] - first[name].descriptor["offset"] == len(names) * plane_bytes
                assert first[name].array.flags.c_contiguous
        assert first["u"].descriptor["name"] != first["exx"].descriptor["name"]
        assert not np.shares_memory(first["exx"].array, first["eyy"].array)
    finally:
        store.close()


def test_input_staging_and_scratch_reservation_also_reduce_available_ram(tmp_path):
    store = DisplayCacheStore(tmp_path / "budget", ram_budget_bytes=4096)
    lease = store.reserve_scratch(1024)
    first = second = None
    try:
        first = store.stage(np.arange(128, dtype=np.float64))
        assert first.descriptor["kind"] == "shared_memory"
        second = store.stage(np.arange(512, dtype=np.float64))
        assert second.descriptor["kind"] == "memmap"
        assert store.scratch_reserved_bytes >= 1024
        assert store.ram_allocated_bytes >= first.array.nbytes
        assert store.ram_allocated_bytes <= store.ram_budget_bytes
        assert store.estimated_peak_bytes >= store.ram_allocated_bytes + store.scratch_reserved_bytes
        np.testing.assert_array_equal(second.array, np.arange(512, dtype=np.float64))
    finally:
        if second is not None:
            second.close()
        if first is not None:
            first.close()
        lease.close()
        store.close()


def test_stage_block_packs_a_request_into_one_shared_segment_even_past_the_budget(tmp_path):
    # A spent budget (4 KiB) must not move the inputs to per-array files:
    # the block is the request's working memory, counted as scratch.
    store = DisplayCacheStore(tmp_path / "block", ram_budget_bytes=4096)
    inputs = {
        "i0": (np.arange(48, dtype=np.float64).reshape(6, 8))[:, ::2],   # non-contiguous view
        "i1": np.arange(30, dtype=np.float32).reshape(5, 6),
        "i2": np.array([1, 2, 3], dtype=np.uint8),
        "i3": np.empty((0, 2), dtype=np.int64),                           # no candidates
        "i4": np.array(2.5, dtype=np.float64),                             # 0-d
        "i5": np.array([[7, 8], [9, 10]], dtype=np.int16),
    }
    inputs["i1"][1, 1] = np.array([0x7FC00001], np.uint32).view(np.float32)[0]
    block = store.stage_block(inputs)
    try:
        names = {descriptor["name"] for descriptor in block.descriptors.values()}
        assert len(names) == 1
        assert all(descriptor["kind"] == "shared_memory" for descriptor in block.descriptors.values())
        assert all(descriptor["offset"] % STAGING_ALIGNMENT == 0 for descriptor in block.descriptors.values())
        assert store.scratch_reserved_bytes >= sum(a.nbytes for a in inputs.values())
        assert store.ram_allocated_bytes == 0
        with AttachedArrays(block.descriptors, writable=False) as attached:
            assert attached.arrays.keys() == inputs.keys()
            for name, expected in inputs.items():
                actual = attached.arrays[name]
                assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
                assert actual.tobytes() == expected.tobytes(order="C"), name
                assert not actual.flags.writeable, name
            del actual
    finally:
        block.close()
        assert store.scratch_reserved_bytes == 0
        store.close()
    del attached
    gc.collect()
    # The segment is gone once the block and every view of it are released.
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=next(iter(names)))


def test_write_arrays_maps_each_slab_once_and_keeps_every_byte(tmp_path):
    store = DisplayCacheStore(tmp_path / "write", ram_budget_bytes=1024 * 1024)
    try:
        values = _components(3)
        allocations = store.allocate_frame("series", 0, 1, _specs(values),
                                           result_digest=_digest(values), settings_digest=_settings(mode="raw"))
        descriptors = {name: allocation.descriptor for name, allocation in allocations.items()}
        assert len({d["name"] for d in descriptors.values()}) == 2      # one slab per dtype
        write_arrays(descriptors, values)
        for allocation in allocations.values():
            allocation.close()
        store.commit_frame("series", 0, metadata={"frame": 0})
        _assert_values(store.get_frame("series", 0), values)
        with pytest.raises(TypeError):
            write_arrays(descriptors, {name: a.astype(np.float16) for name, a in values.items()})
    finally:
        store.close()


def test_committed_frame_is_served_at_once_and_its_mirror_reopens_later(tmp_path):
    root = tmp_path / "mirror"
    store = DisplayCacheStore(root, ram_budget_bytes=8 * 1024 * 1024)
    values = _components(5)
    settings = _settings(mode="raw")
    try:
        _write_frame(store, values, count=3, settings=settings, metadata={"frame": 0})
        # Served from the shared-memory slab before the persister ran.
        hit = store.lookup_frame(result_digest=_digest(values), settings_digest=settings)
        assert hit is not None
        _assert_values(hit[0], values)
        assert hit[1] == {"frame": 0}
        assert store.wait_persisted(timeout=30)
        assert store.persist_failures == 0
        record = json.loads(next(root.glob("f*.json")).read_text(encoding="utf-8"))
        assert record["complete"] is True
        for name, stored in record["arrays"].items():
            mirror = np.load(root / stored["path"], mmap_mode="r")
            raw = np.ndarray(tuple(stored["shape"]), dtype=stored["dtype"],
                             buffer=mirror.base, offset=int(stored["offset"]))
            assert raw.tobytes() == values[name].tobytes(order="C"), name
            # A later session checks the bytes against this before reuse.
            assert stored["crc32"] == zlib.crc32(values[name].tobytes(order="C")), name
            del raw, mirror
    finally:
        store.close()
    reopened = DisplayCacheStore(root, ram_budget_bytes=0)
    try:
        hit = reopened.lookup_frame(result_digest=_digest(values), settings_digest=settings)
        assert hit is not None
        _assert_values(hit[0], values)
    finally:
        reopened.close()


def test_default_budget_is_quarter_of_available_memory_capped_at_four_gib():
    assert default_ram_budget_bytes(2 * 1024 ** 3) == 512 * 1024 ** 2
    assert default_ram_budget_bytes(32 * 1024 ** 3) == 4 * 1024 ** 3


def test_full_content_digest_includes_typed_values_and_nested_metadata():
    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    original = {"values": a, "metadata": {"source": "raw", "measure": "engineering"}}
    key = content_digest(original)
    assert content_digest({"metadata": dict(original["metadata"]), "values": a.copy()}) == key
    assert content_digest({**original, "values": np.asfortranarray(a)}) == key
    changed_value = a.copy()
    changed_value[1, 1] = np.nextafter(changed_value[1, 1], np.inf)
    variants = [
        {**original, "values": changed_value},
        {**original, "values": a.astype(np.float32)},
        {**original, "values": a.reshape(4, 3)},
        {**original, "metadata": {"source": "filtered", "measure": "engineering"}},
        {**original, "metadata": {"source": "raw", "measure": "true"}},
    ]
    assert all(content_digest(value) != key for value in variants)
    # A valid rematch record may contain no proposed alternatives.
    assert content_digest({"candidates": np.empty((0, 2))}) != content_digest(
        {"candidates": np.empty((0, 4))})
    assert content_digest({"candidates": np.empty((0, 2))}) == content_digest(
        {"candidates": np.empty((0, 2))})


@pytest.mark.parametrize("budget", [0, 1024 * 1024], ids=["disk", "ram"])
def test_attached_writer_closes_without_unlinking_parent_allocation(tmp_path, budget):
    store = DisplayCacheStore(tmp_path / "attach", ram_budget_bytes=budget)
    allocation = store.stage(np.zeros((3, 4), np.float64))
    attached = attach_array(allocation.descriptor, writable=True)
    try:
        attached.array[...] = np.arange(12).reshape(3, 4)
        attached.close()
        np.testing.assert_array_equal(allocation.array, np.arange(12).reshape(3, 4))
        again = attach_array(allocation.descriptor, writable=False)
        try:
            assert not again.array.flags.writeable
            np.testing.assert_array_equal(again.array, allocation.array)
        finally:
            again.close()
    finally:
        attached.close()
        allocation.close()
        store.close()


@pytest.mark.parametrize("budget", [0, 1024 * 1024], ids=["disk", "ram"])
def test_live_numpy_view_survives_allocation_and_store_close(tmp_path, budget):
    store = DisplayCacheStore(tmp_path / "lifetime", ram_budget_bytes=budget)
    allocation = store.stage(np.arange(24, dtype=np.float64).reshape(4, 6))
    descriptor = dict(allocation.descriptor)
    view = np.asarray(allocation.array)[1:, ::2]
    expected = view.copy()
    allocation.close()
    del allocation
    store.close()
    del store
    gc.collect()
    np.testing.assert_array_equal(view, expected)
    if descriptor["kind"] == "shared_memory":
        handle = shared_memory.SharedMemory(name=descriptor["name"])
        handle.close()
    else:
        assert Path(descriptor["path"]).is_file()
    del view
    gc.collect()
    if descriptor["kind"] == "shared_memory":
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=descriptor["name"])


def test_only_completed_frames_are_reusable_with_full_source_and_settings_hashes(tmp_path):
    root = tmp_path / "persistent"
    store = DisplayCacheStore(root, ram_budget_bytes=0)
    settings = _settings(measure="engineering", sigma=.4)
    values, partial = _components(0), _components(1)
    metadata = {"backend": "OpenCV+tfilter(disp)", "frame": 0,
                "processing": {"filter_applied": True, "measure": "engineering"}}
    complete = _write_frame(store, values, count=2, settings=settings, metadata=metadata)
    unfinished = store.allocate_frame("series", 1, 2, _specs(partial),
        result_digest=_digest(partial), settings_digest=settings)
    for name, allocation in unfinished.items():
        allocation.array[...] = partial[name]
    store.close()
    del complete, unfinished, store
    gc.collect()
    reopened = DisplayCacheStore(root, ram_budget_bytes=0)
    try:
        hit = reopened.lookup_frame(result_digest=_digest(values), settings_digest=settings)
        assert hit is not None
        arrays, stored_metadata = hit
        _assert_values(arrays, values)
        assert stored_metadata == metadata
        assert reopened.lookup_frame(result_digest=_digest(partial), settings_digest=settings) is None
        assert reopened.lookup_frame(result_digest=_digest(_components(2)), settings_digest=settings) is None
        assert reopened.lookup_frame(result_digest=_digest(values),
            settings_digest=_settings(measure="true", sigma=.4)) is None
    finally:
        reopened.close()


def test_completed_views_remain_valid_during_later_series_and_owner_close(tmp_path):
    store = DisplayCacheStore(tmp_path / "saved-snapshot", ram_budget_bytes=0)
    values = _components(0)
    _write_frame(store, values, series="save-snapshot")
    held = store.get_frame("save-snapshot", 0)
    assert held is not None
    view = held["exx"][1:, 1:]
    expected = view.copy()
    _write_frame(store, _components(1), series="new-display")
    store.close()
    gc.collect()
    _assert_values(held, values)
    np.testing.assert_array_equal(view, expected)


@pytest.mark.parametrize("has_completed_neighbor", [False, True])
def test_aborted_slot_can_retry_without_invalidating_completed_neighbor(tmp_path, has_completed_neighbor):
    store = DisplayCacheStore(tmp_path / "retry", ram_budget_bytes=0)
    held = None
    try:
        if has_completed_neighbor:
            _write_frame(store, _components(0), index=0, count=2)
            held = store.get_frame("series", 0)
        values = _components(1)
        interrupted = store.allocate_frame("series", 1, 2, _specs(values),
            result_digest=_digest(values), settings_digest=_settings(mode="raw"))
        interrupted["exx"].array[...] = 999
        for allocation in interrupted.values():
            allocation.close()
        store.abort_frame("series", 1)
        assert store.get_frame("series", 1) is None
        assert store.lookup_frame(result_digest=_digest(values),
                                  settings_digest=_settings(mode="raw")) is None
        _write_frame(store, values, index=1, count=2)
        _assert_values(store.get_frame("series", 1), values)
        if held is not None:
            _assert_values(held, _components(0))
    finally:
        store.close()


def test_frame_block_boundary_continues_on_disk_without_reserving_the_whole_series(tmp_path):
    values = {"exx": np.arange(256, dtype=np.float64).reshape(16, 16)}
    frames_per_block = MAX_SLAB_BYTES // values["exx"].nbytes
    count = frames_per_block * 3
    root = tmp_path / "blocks"
    store = DisplayCacheStore(root, ram_budget_bytes=MAX_SLAB_BYTES)
    try:
        first = _write_frame(store, values, count=count)
        assert first["exx"].descriptor["kind"] == "shared_memory"
        assert store.ram_allocated_bytes == MAX_SLAB_BYTES
        # Reading a distant current frame allocates its block only, with no
        # completed visibility for neighbouring or skipped frames.
        later_values = {"exx": values["exx"] + 3}
        later = _write_frame(store, later_values, index=frames_per_block, count=count)
        assert later["exx"].descriptor["kind"] == "memmap"
        assert store.ram_allocated_bytes == MAX_SLAB_BYTES
        _assert_values(store.get_frame("series", 0), values)
        _assert_values(store.get_frame("series", frames_per_block), later_values)
        assert store.get_frame("series", frames_per_block - 1) is None
        assert store.get_frame("series", frames_per_block + 1) is None
        arrays, _ = store.lookup_frame(result_digest=_digest(later_values),
                                      settings_digest=_settings(mode="raw"))
        _assert_values(arrays, later_values)
        # Includes the completed RAM block's persistent mirror (written by
        # the persister thread after commit), but excludes the never-visited
        # third block. Each .npy adds only a small header.
        assert store.wait_persisted(timeout=30)
        files = list(root.rglob("*.npy"))
        assert len(files) == 2
        assert all(path.stat().st_size <= MAX_SLAB_BYTES + 512 for path in files)
    finally:
        store.close()


def test_generated_paths_fit_product_suffix_and_100_unit_root_budget(tmp_path, monkeypatch):
    # No artificial long directory is needed: measure all real generated names,
    # then substitute the required 100 UTF-16-unit product installation root.
    root = tmp_path / "output" / ("view_" + "a" * 16) / "display_cache"
    temporary_paths = []
    replace = Path.replace

    def observed_replace(path, target):
        if path.is_relative_to(root):
            temporary_paths.append(path)
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", observed_replace)
    store = DisplayCacheStore(root, ram_budget_bytes=0)
    try:
        values = _components()
        _write_frame(store, values, series="a" * 64)
        # The record (and its temporary name) is written by the persister.
        assert store.wait_persisted(timeout=30)
        staging = store.stage(values["exx"])
        try:
            generated = [p for p in tmp_path.rglob("*") if p.is_file()] + temporary_paths
            assert temporary_paths and all(p.suffix == ".tmp" for p in temporary_paths)
            assert generated and any(p.suffix == ".npy" for p in generated)
            for path in generated:
                suffix = "\\" + str(path.relative_to(tmp_path)).replace("/", "\\")
                units = len(suffix.encode("utf-16-le")) // 2
                assert units <= 120, (path, units)
                assert 100 + units <= 220, (path, units)
        finally:
            staging.close()
    finally:
        store.close()


# Run in a separate process: before the fix, reading a released slab ended
# the process without a traceback (access violation).
_CLOSE_SCRIPT = r'''
import gc, json, sys, threading, time
from multiprocessing import shared_memory
from pathlib import Path
import numpy as np
from src.gui import display_cache_store as module

root, nbytes, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
# close() waits this long for the persister before it retires the slabs.
module.PERSIST_DRAIN_TIMEOUT_S = 0.05
entered, release = threading.Event(), threading.Event()
original = module._write_bytes

def slow(path, offset, value):
    # The first mirror write stalls, as on a busy disk.
    if not entered.is_set():
        entered.set()
        release.wait(30)
    return original(path, offset, value)

module._write_bytes = slow
store = module.DisplayCacheStore(root, ram_budget_bytes=64 * 1024 ** 2)
points = nbytes // 8
frames = [np.arange(points, dtype=np.float64) + 1000.0 * i for i in range(3)]
names = set()
for index, values in enumerate(frames):
    allocations = store.allocate_frame("s", index, 3, {"exx": {"dtype": "<f8", "shape": (points,)}},
                                       result_digest="r%d" % index, settings_digest="s")
    names.add(allocations["exx"].descriptor["name"])
    allocations["exx"].array[...] = values
    del allocations
    store.commit_frame("s", index, metadata={"frame": index})
assert entered.wait(30)
started = time.perf_counter()
if mode == "exit":
    # A normal process exit waits briefly, then abandons the queued mirrors.
    store.close(wait=False)
    module._finish_persisting_at_exit(0.05)
else:
    store.close()
close_s = time.perf_counter() - started
release.set()
persisted = store.wait_persisted(30)
gc.collect()
gone = True
for name in names:
    try:
        shared_memory.SharedMemory(name=name).close()
        gone = False
    except FileNotFoundError:
        pass
reopened = module.DisplayCacheStore(root, ram_budget_bytes=0)
same = []
for index, values in enumerate(frames):
    hit = reopened.lookup_frame(result_digest="r%d" % index, settings_digest="s")
    same.append(hit is not None and hit[0]["exx"].tobytes() == values.tobytes())
    del hit
reopened.close()
print(json.dumps({"close_s": close_s, "persisted": persisted, "failures": store.persist_failures,
                  "skipped": getattr(store, "persist_skipped", None), "gone": gone, "same": same}))
'''


@pytest.mark.parametrize("mode", ["close", "exit"])
@pytest.mark.parametrize("nbytes", [512, 2 * 1024 * 1024], ids=["512B", "2MiB"])
def test_slabs_outlive_their_queued_mirror_writes_after_close(tmp_path, nbytes, mode):
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", _CLOSE_SCRIPT, str(tmp_path / "cache"), str(nbytes), mode],
        cwd=root, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, (completed.returncode, completed.stderr[-2000:])
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["close_s"] < 1.0
    assert report["persisted"] is True
    assert report["failures"] == 0
    # The slabs are released once the persister is done with them.
    assert report["gone"] is True
    if mode == "close":
        # The persister finishes after close() gave up waiting, from slabs
        # that stayed mapped for it: every frame reopens with its bytes.
        assert report["same"] == [True, True, True]
        assert report["skipped"] == 0
    else:
        # The frame being written completes; the queued ones are dropped
        # without touching their released slabs.
        assert report["same"] == [True, False, False]
        assert report["skipped"] == 2


@pytest.mark.parametrize("case", ["new_series", "vanished_group", "vanished_group_alone"])
def test_slab_created_outside_the_lock_joins_the_series_current_at_registration(
        tmp_path, monkeypatch, case):
    store = DisplayCacheStore(tmp_path / case, ram_budget_bytes=64 * 1024 ** 2)
    plane = {"exx": np.arange(512, dtype=np.float64)}
    frames_per_block = MAX_SLAB_BYTES // plane["exx"].nbytes
    count = 2 * frames_per_block
    racing_values = {"exx": plane["exx"] + 7}
    if case == "new_series":
        # The racing frame needs a slab of its own (the next block).
        racing_index = frames_per_block
    else:
        # The racing frame shares the first frame's slab, which is discarded
        # while the racing lane creates its other (float32) slab. Another
        # lane registers the series again, or (alone) nobody does and the
        # racing lane must create the vanished slab itself.
        racing_index = 1
        racing_values["u"] = np.arange(8, dtype=np.float32)
    entered, release, racer = threading.Event(), threading.Event(), {}
    original = store._allocate

    def allocate(*args, **kwargs):
        if threading.current_thread() is racer.get("thread"):
            entered.set()
            assert release.wait(30)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_allocate", allocate)
    outcome = {}

    def race():
        try:
            outcome["allocations"] = store.allocate_frame(
                "series", racing_index, count, _specs(racing_values),
                result_digest="racing", settings_digest="s")
        except BaseException as exc:      # reported below
            outcome["error"] = exc

    try:
        first = store.allocate_frame("series", 0, count, _specs(plane),
                                     result_digest="first", settings_digest="s")
        racer["thread"] = threading.Thread(target=race)
        racer["thread"].start()
        assert entered.wait(30)
        # Meanwhile every frame of the series is aborted, and another lane
        # starts the series again (except when the racing lane is alone).
        del first
        assert store.abort_frame("series", 0)
        alone = case == "vanished_group_alone"
        again_values = {"exx": plane["exx"] + 3}
        again = None if alone else store.allocate_frame(
            "series", 2, count, _specs(again_values), result_digest="again", settings_digest="s")
        release.set()
        racer["thread"].join(30)
        assert "error" not in outcome, repr(outcome.get("error"))
        if again is not None:
            for name, allocation in again.items():
                allocation.array[...] = again_values[name]
            store.commit_frame("series", 2, metadata={"frame": 2})
        for name, allocation in outcome["allocations"].items():
            allocation.array[...] = racing_values[name]
        store.commit_frame("series", racing_index, metadata={"frame": racing_index})
        if again is not None:
            _assert_values(store.get_frame("series", 2), again_values)
        _assert_values(store.get_frame("series", racing_index), racing_values)
        hit = store.lookup_frame(result_digest="racing", settings_digest="s")
        assert hit is not None
        _assert_values(hit[0], racing_values)
        del hit
        assert store.wait_persisted(timeout=30)
        assert store.persist_failures == 0
    finally:
        release.set()
        store.close()


@pytest.mark.parametrize("budget", [0, 1024 * 1024], ids=["disk", "ram"])
@pytest.mark.parametrize("damage", ["record", "empty_record", "missing_mirror",
                                    "truncated_mirror", "zeroed_mirror"])
def test_damaged_cache_is_a_miss_and_the_recomputed_frame_replaces_it(tmp_path, budget, damage):
    root = tmp_path / "damaged"
    values, settings = _components(4), _settings(mode="raw")
    digest = _digest(values)
    with DisplayCacheStore(root, ram_budget_bytes=budget) as store:
        _write_frame(store, values, settings=settings)
        assert store.wait_persisted(timeout=30)
    record_path = next(root.glob("f*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if damage == "record":
        record_path.write_text(record_path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    elif damage == "empty_record":
        record_path.write_bytes(b"")
    else:
        for stored in record["arrays"].values():
            mirror = root / stored["path"]
            if damage == "missing_mirror":
                mirror.unlink(missing_ok=True)
            elif damage == "truncated_mirror":
                # The file's extension was lost: it ends inside the frame.
                with open(mirror, "r+b") as stream:
                    stream.truncate(int(stored["offset"]) + 8)
            else:
                # The record reached the disk but the data pages did not
                # (power failure): they read back as zeros.
                with open(mirror, "r+b") as stream:
                    stream.seek(int(stored["offset"]))
                    stream.write(bytes(np.dtype(stored["dtype"]).itemsize
                                       * math.prod(stored["shape"])))
    with DisplayCacheStore(root, ram_budget_bytes=budget) as store:
        assert store.lookup_frame(result_digest=digest, settings_digest=settings) is None
        _write_frame(store, values, settings=settings)
        assert store.wait_persisted(timeout=30)
        assert store.persist_failures == 0
    with DisplayCacheStore(root, ram_budget_bytes=0) as store:
        hit = store.lookup_frame(result_digest=digest, settings_digest=settings)
        assert hit is not None
        _assert_values(hit[0], values)
        del hit


def test_a_record_of_another_frame_under_the_same_short_name_is_kept(tmp_path):
    # Short record names keep 96 bits of the identity. A record carrying
    # another full identity is neither reused nor replaced: writing this
    # frame's record fails (counted), and the values are still served.
    root = tmp_path / "collision"
    values, settings = _components(5), _settings(mode="raw")
    digest = _digest(values)
    with DisplayCacheStore(root, ram_budget_bytes=0) as store:
        _write_frame(store, values, settings=settings)
        assert store.wait_persisted(timeout=30)
    record_path = next(root.glob("f*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["result_digest"] = "0" * len(record["result_digest"])
    other = json.dumps(record, ensure_ascii=False) + "\n"
    record_path.write_text(other, encoding="utf-8")
    with DisplayCacheStore(root, ram_budget_bytes=0) as store:
        assert store.lookup_frame(result_digest=digest, settings_digest=settings) is None
        _write_frame(store, values, settings=settings)
        assert store.wait_persisted(timeout=30)
        assert store.persist_failures == 1
        hit = store.lookup_frame(result_digest=digest, settings_digest=settings)
        assert hit is not None
        _assert_values(hit[0], values)
        del hit
    assert record_path.read_text(encoding="utf-8") == other


def test_a_persister_that_dies_stops_persisting_without_hanging_or_changing_values(
        tmp_path, monkeypatch):
    def fatal(*_args):
        raise SystemExit("persister stopped")

    monkeypatch.setattr(store_module, "_write_bytes", fatal)
    root = tmp_path / "dead"
    store = DisplayCacheStore(root, ram_budget_bytes=1024 * 1024)
    try:
        first, second = _components(0), _components(1)
        _write_frame(store, first, count=2)
        assert store.wait_persisted(timeout=5)
        _write_frame(store, second, index=1, count=2)
        assert store.wait_persisted(timeout=5)
        _assert_values(store.get_frame("series", 0), first)
        hit = store.lookup_frame(result_digest=_digest(second), settings_digest=_settings(mode="raw"))
        assert hit is not None
        _assert_values(hit[0], second)
        del hit
        assert store.persist_failures == 1
        assert store.persist_skipped == 1
        assert "persister stopped" in store.persist_error
        assert not list(root.glob("f*.json"))
    finally:
        started = time.monotonic()
        store.close()
        assert time.monotonic() - started < 2.0


def test_persist_backlog_is_bounded_and_a_stalled_disk_does_not_hold_up_commits(
        tmp_path, monkeypatch):
    frames = [{"exx": np.arange(512, dtype=np.float64) + index} for index in range(10)]
    frame_bytes = frames[0]["exx"].nbytes
    monkeypatch.setattr(store_module, "PERSIST_BACKLOG_BYTES", 3 * frame_bytes)
    monkeypatch.setattr(store_module, "PERSIST_ROOM_WAIT_S", 0.05)
    entered, release = threading.Event(), threading.Event()
    original = store_module._write_bytes

    def slow(*args):
        entered.set()
        release.wait(30)
        return original(*args)

    monkeypatch.setattr(store_module, "_write_bytes", slow)
    root = tmp_path / "backlog"
    store = DisplayCacheStore(root, ram_budget_bytes=1024 * 1024)
    try:
        started = time.monotonic()
        for index, values in enumerate(frames):
            _write_frame(store, values, index=index, count=len(frames))
            assert store.persist_backlog_bytes <= 3 * frame_bytes
        # One short wait for room, then the stalled disk is skipped at once.
        assert time.monotonic() - started < 2.0
        assert entered.wait(5)
        assert store.persist_skipped == 7
        release.set()
        assert store.wait_persisted(timeout=30)
        assert store.persist_failures == 0
        assert store.persist_backlog_bytes == 0
        assert len(list(root.glob("f*.json"))) == 3
        for index, values in enumerate(frames):
            _assert_values(store.get_frame("series", index), values)
    finally:
        release.set()
        store.close()


def test_a_collection_inside_the_view_count_lock_does_not_stop_the_caller(tmp_path):
    """A garbage collection while the lock is held may free the last view of a cache file.

    Its release counts down under the same lock on the same thread. With a
    plain lock the cleanup thread then waited for itself for good, keeping
    the output's cleanup locks (the GUI froze at the next view change).
    """
    script = """
import gc, os, sys, threading
import numpy as np
from src.gui import display_cache_store as module

real = module._FILE_VIEWS_LOCK


class CollectingLock:
    # The module's lock, with a collection right after acquiring it.
    def __enter__(self):
        real.acquire()
        gc.collect()
        return self

    def __exit__(self, *exc):
        real.release()
        return False


root = sys.argv[1]
slab = os.path.join(root, "s0000000000000001", "g000.npy")
mapping = module._Mapping(np.zeros(4096, dtype=np.uint8), file_key=module._file_key(slab))
gc.disable()
view = mapping.view((16,))
cycle = [view]
cycle.append(cycle)                     # the last view, garbage in a reference cycle
del view, cycle
module._FILE_VIEWS_LOCK = CollectingLock()
result = {}
thread = threading.Thread(
    target=lambda: result.setdefault("value", module.has_live_views_under(root)), daemon=True)
thread.start()
thread.join(10)
print("returned" if "value" in result else "stuck", result.get("value"), flush=True)
os._exit(0)
"""
    root = tmp_path / "output" / "view_0000000000000001" / "display_cache"
    child = subprocess.run([sys.executable, "-B", "-c", script, str(root)],
                           cwd=Path(__file__).resolve().parents[1],
                           capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stderr
    # The freed view counted down first, so no live view is left.
    assert child.stdout.split() == ["returned", "False"], (child.stdout, child.stderr)
