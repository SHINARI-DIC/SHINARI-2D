"""Parent-owned, dtype-preserving storage for prepared display results.

Allocation and hashing are frame-local. Contiguous frame blocks bound initial
file extension and address-space reservation; they are never filled ahead of
the requested frame. Only an acknowledged frame is published. Returned NumPy
arrays retain their mapping through their base object, including after
``np.asarray`` and ordinary slicing.

A committed frame is published from its mapping at once; its persistent
mirror and record are written afterwards by the store's persister thread
with ordinary file writes, which release the GIL. Previously the commit
copied the frame into a mapped mirror and flushed it through
``mmap.flush``, which on Windows holds the GIL for the whole synchronous
write (tens of milliseconds while the disk is busy) and ran under the store
lock, so every committed frame stalled the other lanes and the GUI thread.
Disk slabs (used once the RAM budget is spent) are written by the child
through their mapping and written back lazily by the operating system.

Nothing is forced to the disk (no flush, no fsync), so after a power
failure a record may survive while its data pages read back as zeros. Each
record therefore carries a CRC-32 of every array, and a later session
reuses a frame only if its bytes match; a damaged or unreadable record, or
a missing mirror, is a cache miss, and the recomputed frame replaces it.
A queued mirror write holds a lease on its slabs, so closing the store
never unmaps memory the persister is about to read; ``close`` does not wait
for the disk unless asked to, and a normal process exit waits briefly for
the remaining writes.

While a project stays open, its copies of earlier settings would otherwise
accumulate in one cache group. When the group alone exceeds the disk limit,
the cleanup thread calls :func:`trim_open_group`: copies of earlier sessions
that no frame uses are deleted first, then this session's unused series,
oldest first. A series is in use while a frame is being computed or any of
its slabs has a live view (displayed arrays and queued writes alike).
"""
from __future__ import annotations

import atexit
from collections import deque
from dataclasses import fields, is_dataclass
import functools
import hashlib
import json
import logging
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Mapping
import weakref
import zlib

import numpy as np


logger = logging.getLogger(__name__)

# 2: every stored array carries "crc32", checked before reuse.
SCHEMA_VERSION = 2
DEFAULT_RAM_CAP_BYTES = 4 * 1024 ** 3
MAX_SLAB_BYTES = 16 * 1024 ** 2
# Inputs staged for one request are packed into one segment at these offsets.
STAGING_ALIGNMENT = 64
# How long ``close(wait=True)`` and a normal process exit wait for the
# persister to write the queued mirrors.
PERSIST_DRAIN_TIMEOUT_S = 10.0
# Mirror bytes waiting for the persister. The queued frames' slabs are
# allocated anyway, so this bounds how far persisting falls behind (what is
# left to write after close or at exit), not memory; a short series that
# outruns the disk (300 identity frames, 268 MiB, in about a second) stays
# below it. Beyond it a commit waits up to PERSIST_ROOM_WAIT_S for room
# (backpressure), then leaves that frame unpersisted; it stays readable in
# this session either way.
PERSIST_BACKLOG_BYTES = 512 * 1024 ** 2
PERSIST_ROOM_WAIT_S = 1.0
# Names this store writes in a cache directory (trimming touches no others).
_RECORD_NAME = re.compile(r"f[0-9a-f]{24}\.json\Z")
_SLAB_PATH = re.compile(r"s[0-9a-f]{16}[\\/]g[0-9]{3,}\.npy\Z")
_SERIES_DIRECTORY = re.compile(r"s[0-9a-f]{16}\Z")

# Persistent cache files with live views in this process (any store, open
# or closed), by normalized path: such a file is in use and never trimmed.
# Reentrant: a garbage collection while the lock is held can free a last
# view, whose release counts down here on the same thread.
_FILE_VIEWS: dict[str, int] = {}
_FILE_VIEWS_LOCK = threading.RLock()


def _file_key(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _count_file_views(key, delta):
    if sys.is_finalizing():
        # Nothing trims any more, and a thread frozen at exit may hold the lock.
        return
    with _FILE_VIEWS_LOCK:
        count = _FILE_VIEWS.get(key, 0) + delta
        if count > 0:
            _FILE_VIEWS[key] = count
        else:
            _FILE_VIEWS.pop(key, None)


def _file_in_use(key) -> bool:
    with _FILE_VIEWS_LOCK:
        return _FILE_VIEWS.get(key, 0) > 0


def has_live_views_under(root) -> bool:
    """Whether this process still has a view of a cache file below ``root``.

    For example values of a closed window that a pending event still holds
    after the window gave up its claim (see ``UsageLease.release``).
    """
    prefix = _file_key(root).rstrip("\\/") + os.sep
    with _FILE_VIEWS_LOCK:
        # Copy the keys in one C loop: iterating the live dict here would
        # let a collection that frees a last view change it underneath.
        keys = list(_FILE_VIEWS)
    return any(key.startswith(prefix) for key in keys)


def default_ram_budget_bytes(available_memory_bytes: int | None = None) -> int:
    """Use a quarter of available physical memory, capped at four GiB."""
    if available_memory_bytes is None:
        import psutil
        available_memory_bytes = int(psutil.virtual_memory().available)
    return min(max(0, int(available_memory_bytes)) // 4, DEFAULT_RAM_CAP_BYTES)


def content_digest(value: Any) -> str:
    """Hash complete numerical content and typed metadata, never object ids.

    The store itself uses it only to name a cache record, from the pair of
    strings (result digest, settings digest) that the broker computes with its
    own digest function; it is never run over a complete series.
    """
    digest = hashlib.sha256()

    def token(data: bytes) -> None:
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    def visit(item: Any) -> None:
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("Display cache arrays must not contain Python objects")
            token(b"ndarray")
            visit(np.lib.format.dtype_to_descr(item.dtype))
            visit(tuple(item.shape))
            array = np.ascontiguousarray(item)
            # Feed a view rather than constructing another full byte string.
            # Sparse rematch evidence can legitimately have no candidates.
            token(array.nbytes.to_bytes(8, "little"))
            if array.nbytes:
                digest.update(memoryview(array).cast("B"))
        elif isinstance(item, np.generic):
            visit(np.asarray(item))
        elif is_dataclass(item) and not isinstance(item, type):
            token((type(item).__module__ + "." + type(item).__qualname__).encode())
            for field in fields(item):
                visit(field.name)
                visit(getattr(item, field.name))
        elif isinstance(item, Mapping):
            token(b"mapping")
            # Product settings and result metadata use string keys.
            for key in sorted(item):
                visit(key)
                visit(item[key])
            token(b"end")
        elif isinstance(item, (tuple, list)):
            token(b"tuple" if isinstance(item, tuple) else b"list")
            for child in item:
                visit(child)
            token(b"end")
        elif item is None:
            token(b"none")
        elif isinstance(item, bool):
            token(b"true" if item else b"false")
        elif isinstance(item, int):
            token(b"int" + str(item).encode())
        elif isinstance(item, float):
            token(b"float" + float(item).hex().encode())
        elif isinstance(item, str):
            token(b"str" + item.encode("utf-8"))
        elif isinstance(item, bytes):
            token(b"bytes" + item)
        elif isinstance(item, Path):
            token(b"path" + str(item).encode("utf-8"))
        else:
            raise TypeError(f"Unsupported display cache metadata: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


class _Budget:
    def __init__(self, limit: int):
        self.limit = max(0, int(limit))
        self.allocated = 0
        self.scratch = 0
        self.peak = 0
        self.lock = threading.RLock()

    def try_allocate(self, size: int) -> bool:
        with self.lock:
            if self.allocated + self.scratch + size > self.limit:
                return False
            self.allocated += size
            self.peak = max(self.peak, self.allocated + self.scratch)
            return True

    def release(self, size: int) -> None:
        with self.lock:
            self.allocated -= size


class _ScratchReservation:
    def __init__(self, budget: _Budget, size: int):
        self._budget = budget
        self.nbytes = max(0, int(size))
        with budget.lock:
            budget.scratch += self.nbytes
            budget.peak = max(budget.peak, budget.allocated + budget.scratch)

    def close(self) -> None:
        budget, self._budget = self._budget, None
        if budget is not None:
            with budget.lock:
                budget.scratch -= self.nbytes

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class _ArrayBase:
    """NumPy's actual base owner; stripping subclasses cannot drop the lease."""
    def __init__(self, mapping, shape, offset, writable, dtype=None):
        self.mapping = mapping
        mapping.acquire_view()
        dtype = mapping.dtype if dtype is None else np.dtype(dtype)
        self.__array_interface__ = {
            "version": 3, "shape": tuple(shape), "typestr": dtype.str,
            "data": (int(mapping.array.ctypes.data) + offset, not writable),
        }

    def __del__(self):
        mapping, self.mapping = getattr(self, "mapping", None), None
        if mapping is not None:
            mapping.release_view()


class _Mapping:
    def __init__(self, array, *, shm=None, path=None, owns_shm=False,
                 budget=None, reserved=0, delete_file=False, cache_usage=None,
                 file_key=None):
        self.array = array
        self.dtype = array.dtype
        self.shm = shm
        self.path = Path(path) if path is not None else None
        self.owns_shm = owns_shm
        self.budget = budget
        self.reserved = reserved
        self.delete_file = delete_file
        self.cache_usage = cache_usage
        # The persistent cache file these bytes are (or will be mirrored
        # to); its live views keep the file from being trimmed.
        self.file_key = file_key
        self.offset = int(getattr(array, "offset", 0))
        self.views = 0
        self.retired = False
        self.closed = False
        self.lock = threading.RLock()

    def acquire_view(self):
        with self.lock:
            if self.closed:
                raise RuntimeError("Display mapping is closed")
            self.views += 1
            if self.views == 1 and self.file_key is not None:
                _count_file_views(self.file_key, 1)

    def release_view(self):
        usage = None
        with self.lock:
            self.views -= 1
            if self.retired and not self.views:
                usage = self._close()
            if not self.views and self.file_key is not None:
                # Only once unmapped: until then the file counts as in use,
                # so no cleanup tries to delete a still mapped file.
                _count_file_views(self.file_key, -1)
        _request_cleanup_after_release(usage)

    def view(self, shape, offset=0, *, writable=False, dtype=None):
        """A view at ``offset`` bytes into the data; ``dtype`` defaults to the mapping's."""
        return np.asarray(_ArrayBase(self, shape, offset, writable, dtype))

    def descriptor(self, shape, offset=0, dtype=None):
        result = {"dtype": (self.dtype if dtype is None else np.dtype(dtype)).str,
                  "shape": list(shape), "offset": self.offset + int(offset)}
        if self.shm is not None:
            result.update(kind="shared_memory", name=self.shm.name)
        else:
            result.update(kind="memmap", path=str(self.path))
        return result

    def retire(self):
        usage = None
        with self.lock:
            self.retired = True
            if not self.views:
                usage = self._close()
        _request_cleanup_after_release(usage)

    def _close(self):
        """Unmap (lock held); return the usage claim it kept alive, if any."""
        if self.closed:
            return None
        self.closed = True
        array, self.array = self.array, None
        mmap = getattr(array, "_mmap", None)
        del array
        if mmap is not None:
            mmap.close()
        if self.shm is not None:
            self.shm.close()
            if self.owns_shm:
                try:
                    self.shm.unlink()
                except FileNotFoundError:
                    pass
        if self.budget is not None:
            self.budget.release(self.reserved)
            self.budget = None
        if self.delete_file and self.path is not None:
            _unlink_quietly(self.path)
        # The final external array / persister owns this lease until unmapping.
        usage, self.cache_usage = self.cache_usage, None
        return usage

    def __del__(self):
        # External views own this object, so finalization cannot precede them.
        if not getattr(self, "closed", True):
            self.retire()


def _unlink_quietly(path):
    """Delete a slab file this store no longer needs; never raise.

    Another program (backup, indexing, antivirus) may hold it open, and
    Windows then refuses (WinError 32). The file stays in its cache folder,
    which the disk limit's cleanup deletes later; closing goes on meanwhile.
    """
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        # The message only: a kept traceback would keep the closing frames'
        # values (this store's usage claim among them) alive.
        logger.warning("Could not delete a display cache file: %s (%s)", path, f"{exc}")


def _retire_quietly(mapping):
    """Retire one slab while closing or discarding; a failure is logged only."""
    try:
        mapping.retire()
    except Exception:
        logger.warning("Could not release a display cache slab", exc_info=True)


def _request_cleanup_after_release(usage):
    """The last view of a released group's slab is gone: clean up now.

    A closed window gives its claim up while a pending event may still hold
    some of its values; cleanup leaves that group alone until then (see
    ``has_live_views_under``). Outside the mapping lock; never at shutdown.
    """
    if usage is None or not getattr(usage, "released", False) or sys.is_finalizing():
        return
    request = getattr(getattr(usage, "policy", None), "request_cleanup", None)
    if callable(request):
        try:
            request()
        except Exception:
            logger.warning("Could not request display cache cleanup", exc_info=True)


class Allocation:
    """A writable broker/child allocation, separate from published read views."""
    def __init__(self, mapping, shape, offset=0, *, owns_mapping=False,
                 writable=True):
        self._mapping = mapping
        self._shape = tuple(shape)
        self._offset = int(offset)
        self._owns_mapping = owns_mapping
        self._writable = writable
        self.descriptor = mapping.descriptor(self._shape, self._offset)

    @property
    def array(self):
        if self._mapping is None:
            raise RuntimeError("Display allocation is closed")
        return self._mapping.view(self._shape, self._offset, writable=self._writable)

    @property
    def closed(self):
        return self._mapping is None

    def close(self):
        mapping, self._mapping = self._mapping, None
        if mapping is not None and self._owns_mapping:
            mapping.retire()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


def attach_array(descriptor: Mapping[str, Any], *, writable: bool = True) -> Allocation:
    """Attach in the child; closing this handle never unlinks parent storage."""
    dtype = np.dtype(descriptor["dtype"])
    shape = tuple(descriptor["shape"])
    offset = int(descriptor["offset"])
    if descriptor["kind"] == "shared_memory":
        shm = shared_memory.SharedMemory(name=descriptor["name"], create=False)
        try:
            array = np.ndarray(shape, dtype=dtype, buffer=shm.buf, offset=offset)
            mapping = _Mapping(array, shm=shm)
            mapping.offset = offset
        except BaseException:
            shm.close()
            raise
    elif descriptor["kind"] == "memmap":
        array = np.memmap(descriptor["path"], dtype=dtype, shape=shape,
                          offset=offset, mode="r+" if writable else "r")
        mapping = _Mapping(array, path=descriptor["path"])
    else:
        raise ValueError("Unknown display storage kind")
    return Allocation(mapping, shape, owns_mapping=True, writable=writable)


def _attach_segment(descriptor: Mapping[str, Any], *, writable: bool) -> _Mapping:
    """Map a whole segment once, as bytes; arrays are views at their offsets."""
    if descriptor["kind"] == "shared_memory":
        shm = shared_memory.SharedMemory(name=descriptor["name"], create=False)
        try:
            array = np.ndarray((shm.size,), dtype=np.uint8, buffer=shm.buf)
            mapping = _Mapping(array, shm=shm)
        except BaseException:
            shm.close()
            raise
    elif descriptor["kind"] == "memmap":
        array = np.memmap(descriptor["path"], dtype=np.uint8, mode="r+" if writable else "r")
        mapping = _Mapping(array, path=descriptor["path"])
    else:
        raise ValueError("Unknown display storage kind")
    mapping.offset = 0
    return mapping


class AttachedArrays:
    """Child-side views of several descriptors, opening each segment once.

    A request's inputs share one staging segment and its outputs share one
    slab per dtype, so this opens two or three OS mappings per frame instead
    of one per array. Closing never unlinks parent storage.
    """

    def __init__(self, descriptors: Mapping[str, Mapping[str, Any]], *, writable: bool):
        self.arrays = {}
        self._mappings = {}
        try:
            for name, descriptor in descriptors.items():
                key = (descriptor["kind"], descriptor.get("name"), descriptor.get("path"))
                mapping = self._mappings.get(key)
                if mapping is None:
                    mapping = _attach_segment(descriptor, writable=writable)
                    self._mappings[key] = mapping
                self.arrays[name] = mapping.view(
                    tuple(descriptor["shape"]), int(descriptor["offset"]),
                    writable=writable, dtype=descriptor["dtype"])
        except BaseException:
            self.close()
            raise

    def close(self):
        self.arrays.clear()
        mappings, self._mappings = list(self._mappings.values()), {}
        for mapping in mappings:
            mapping.retire()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class StagedBlock:
    """One request's input arrays, packed into a single parent segment.

    ``descriptors`` map each name to the child-side descriptor of its array.
    The block counts as scratch (working memory of one request) rather than
    cached storage: it exists only until the child has detached.
    """

    def __init__(self, mapping, descriptors, scratch):
        self._mapping = mapping
        self.descriptors = descriptors
        self._scratch = scratch

    @property
    def closed(self):
        return self._mapping is None

    def close(self):
        mapping, self._mapping = self._mapping, None
        if mapping is not None:
            mapping.retire()
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            scratch.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


def _create_disk_file(path, dtype, shape):
    """Create an ``.npy`` file of its final size; return the data offset.

    The file is extended like ``open_memmap(mode="w+")`` does, by writing
    its last byte, which costs about a millisecond: the file system
    records the new end and zeroes the extent lazily. (``os.ftruncate`` on
    Windows writes the zeros at once, 16 MiB per slab, 50 ms and more.)
    Mirrors of shared-memory slabs are then filled by the persister with
    ordinary writes in frame order, so the zeroing covers only the gaps in
    front of out-of-order frames; disk slabs are written by the child
    through their mapping and written back lazily by the operating system.
    """
    dtype = np.dtype(dtype)
    shape = tuple(int(size) for size in shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.lib.format.write_array_header_1_0(stream, {
            "descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False,
            "shape": shape})
        header = stream.tell()
        nbytes = math.prod(shape) * dtype.itemsize
        if nbytes:
            stream.seek(header + nbytes - 1)
            stream.write(b"\0")
    return header


def _create_disk_array(path, dtype, shape):
    """Create an ``.npy`` file of its final size and map it read-write."""
    _create_disk_file(path, dtype, shape)
    return np.lib.format.open_memmap(path, mode="r+")


def _write_bytes(path, offset, value):
    """Write one C-ordered array into ``path`` at ``offset`` with an ordinary write."""
    with open(path, "r+b") as stream:
        stream.seek(int(offset))
        stream.write(memoryview(np.ascontiguousarray(value)).cast("B"))


def _crc32(value):
    """CRC-32 of an array's C-ordered bytes (zlib releases the GIL above 5 KiB)."""
    return zlib.crc32(np.ascontiguousarray(value).reshape(-1).view(np.uint8))


def _read_record(path):
    """The parsed record at ``path``, or None if it is unreadable or not a record."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):     # includes JSON and UTF-8 decoding errors
        return None
    return record if isinstance(record, dict) else None


def _record_matches(record, result_digest, settings_digest):
    return (record.get("schema_version") == SCHEMA_VERSION
            and record.get("complete") is True
            and record.get("result_digest") == str(result_digest)
            and record.get("settings_digest") == str(settings_digest))


def _record_names_another_frame(record, result_digest, settings_digest):
    """Whether a readable record carries another full identity (a short-name collision)."""
    result, settings = record.get("result_digest"), record.get("settings_digest")
    return (isinstance(result, str) and isinstance(settings, str)
            and (result != str(result_digest) or settings != str(settings_digest)))


class _Lease:
    """Keeps mappings mapped until released: ``retire`` closes them only after."""

    def __init__(self, mappings):
        self._mappings = []
        try:
            for mapping in mappings:
                mapping.acquire_view()
                self._mappings.append(mapping)
        except BaseException:
            self.release()
            raise

    def release(self):
        mappings, self._mappings = self._mappings, []
        for mapping in mappings:
            mapping.release_view()


def write_arrays(descriptors: Mapping[str, Mapping[str, Any]], values: Mapping[str, Any]) -> None:
    """Child-side: copy each array into its allocated storage, without casting.

    Each segment (a shared-memory slab, or a disk slab whose pages the
    operating system writes back lazily) is mapped once for all its arrays.
    """
    with AttachedArrays(descriptors, writable=True) as attached:
        for name, target in attached.arrays.items():
            np.copyto(target, values[name], casting="no")


class _MirrorFile:
    """The on-disk copy of a shared-memory slab, written by the persister."""

    def __init__(self, path, dtype, offset):
        self.path = Path(path)
        self.dtype = np.dtype(dtype)
        self.offset = int(offset)
        self.delete_file = False

    @classmethod
    def create(cls, path, dtype, shape):
        return cls(path, dtype, _create_disk_file(Path(path), dtype, shape))

    def descriptor(self, shape, offset=0):
        return {"dtype": self.dtype.str, "shape": list(shape),
                "offset": self.offset + int(offset), "kind": "memmap", "path": str(self.path)}

    def retire(self):
        if self.delete_file:
            _unlink_quietly(self.path)


_LIVE_PERSISTERS = set()
_LIVE_LOCK = threading.Lock()


def _finish_persisting_at_exit(timeout=None):
    """At a normal process exit, let the persisters finish, then drop the rest.

    The GUI closes stores without waiting for the disk; the process waits
    here (after its windows are gone) at most ``timeout`` seconds in all.
    Queued writes still waiting then are dropped, releasing their slabs; a
    write in progress completes from its leased slab.
    """
    timeout = PERSIST_DRAIN_TIMEOUT_S if timeout is None else float(timeout)
    deadline = time.monotonic() + timeout
    with _LIVE_LOCK:
        persisters = list(_LIVE_PERSISTERS)
    for persister in persisters:
        persister.close()
    for persister in persisters:
        persister.join(max(0.0, deadline - time.monotonic()))
    for persister in persisters:
        persister.abandon()


atexit.register(_finish_persisting_at_exit)


class _Persister:
    """Mirrors committed frames to disk on one thread, GIL mostly released.

    Each task writes one frame into its persistent mirror file with an
    ordinary write (which releases the GIL) and then writes the frame's
    record. Persisting serves reopening the cache later: a committed frame
    is read from its mapping, never from the disk file, until the store is
    reopened.

    Every task holds a lease on the slabs it reads, released when it has run
    or is dropped, so a closed store's slabs stay mapped until then. The
    queued bytes are bounded (see PERSIST_BACKLOG_BYTES). A task that raises
    an ordinary exception counts as a failure; anything else ending the
    thread turns persisting off for this store (counted, logged) instead of
    leaving waiters blocked. Display values never depend on persisting.
    """

    def __init__(self):
        self._condition = threading.Condition(threading.Lock())
        self._tasks = deque()
        self._thread = None
        self._busy = False
        self._closed = False
        self._stopped = False
        self._completions = 0
        self._stalled_at = None
        self._idle_callbacks = []
        self.backlog_bytes = 0
        self.failures = 0
        self.skipped = 0
        self.error = None

    def call_when_idle(self, callback):
        """Run ``callback`` once no write is queued or running (now, if none is).

        It runs on the persister thread after the last queued write, or
        here. Exceptions are logged.
        """
        with self._condition:
            if self._tasks or self._busy:
                self._idle_callbacks.append(callback)
                return
        self._run_callbacks([callback])

    def _take_idle_callbacks_locked(self):
        if self._tasks or self._busy or not self._idle_callbacks:
            return []
        callbacks, self._idle_callbacks = self._idle_callbacks, []
        return callbacks

    @staticmethod
    def _run_callbacks(callbacks):
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.warning("Display cache idle callback failed", exc_info=True)

    def wait_for_room(self, timeout):
        """Backpressure for a commit; False means: do not persist this frame.

        Waits (GIL released) while the queued bytes exceed the bound. After
        one wait timed out, later commits do not wait again until a task
        has completed, so a stalled disk delays at most one commit.
        """
        with self._condition:
            if self._closed or self._stopped:
                return False
            if self.backlog_bytes < PERSIST_BACKLOG_BYTES:
                return True
            if self._stalled_at == self._completions:
                return False
            deadline = time.monotonic() + float(timeout)
            while self.backlog_bytes >= PERSIST_BACKLOG_BYTES:
                if self._closed or self._stopped:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._stalled_at = self._completions
                    return False
                self._condition.wait(remaining)
            return not (self._closed or self._stopped)

    def submit(self, task, lease, nbytes):
        """Queue ``task``, which owns ``lease``; False if persisting is off."""
        with self._condition:
            if self._closed or self._stopped:
                return False
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="display-cache-persist",
                                          daemon=True)
                try:
                    thread.start()
                except BaseException as exc:      # e.g. no thread can be started
                    self._stop_locked(exc)
                    return False
                self._thread = thread
                with _LIVE_LOCK:
                    _LIVE_PERSISTERS.add(self)
            self._tasks.append((task, lease, int(nbytes)))
            self.backlog_bytes += int(nbytes)
            self._condition.notify_all()
            return True

    def count_skipped(self):
        with self._condition:
            self.skipped += 1

    def _note_failure(self, exc):
        with self._condition:
            self.failures += 1
            first = self.error is None
            if first:
                self.error = f"{type(exc).__name__}: {exc}"
        if first:
            logger.warning("Could not write a display cache record: %s", self.error)

    def _run(self):
        fatal = None
        try:
            while fatal is None:
                with self._condition:
                    while not self._tasks and not self._closed:
                        self._condition.wait()
                    if not self._tasks:
                        return
                    task, lease, nbytes = self._tasks.popleft()
                    self._busy = True
                try:
                    task()
                except Exception as exc:
                    # The frame stays readable from its mapping; only its
                    # reuse by a later session is lost.
                    self._note_failure(exc)
                except BaseException as exc:
                    self._note_failure(exc)
                    fatal = exc
                finally:
                    # Release before reporting idle: a closed store's slabs
                    # are unmapped here, after their last read.
                    lease.release()
                    with self._condition:
                        self._busy = False
                        self.backlog_bytes -= nbytes
                        self._completions += 1
                        self._condition.notify_all()
                        callbacks = self._take_idle_callbacks_locked()
                    self._run_callbacks(callbacks)
        except BaseException as exc:
            fatal = exc
        finally:
            if fatal is not None:
                with self._condition:
                    self._stop_locked(fatal)
            with self._condition:
                callbacks = self._take_idle_callbacks_locked()
            self._run_callbacks(callbacks)
            with _LIVE_LOCK:
                _LIVE_PERSISTERS.discard(self)

    def _stop_locked(self, exc):
        """Turn persisting off after an unexpected error (condition held)."""
        self._stopped = True
        if self.error is None:
            self.error = f"{type(exc).__name__}: {exc}"
        self._drop_locked()
        self._busy = False
        self._condition.notify_all()
        logger.error("Display cache records are no longer written: %s", self.error)

    def _drop_locked(self):
        while self._tasks:
            _task, lease, nbytes = self._tasks.popleft()
            lease.release()
            self.backlog_bytes -= nbytes
            self.skipped += 1

    def wait_idle(self, timeout=None):
        """True once no task is queued or running (whether it succeeded or not)."""
        with self._condition:
            return self._condition.wait_for(lambda: not self._tasks and not self._busy, timeout)

    def close(self):
        """Accept no more tasks; the thread finishes the queue and exits."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def abandon(self):
        """Drop the queued tasks (process exit); a running one completes."""
        with self._condition:
            self._closed = True
            self._drop_locked()
            self._condition.notify_all()
            callbacks = self._take_idle_callbacks_locked()
        self._run_callbacks(callbacks)

    def join(self, timeout):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)


def _remove_private_directory(path, parent):
    try:
        # Only the folder this store created, never its parent.
        if path.resolve().parent != parent.resolve():
            raise RuntimeError("Display cache working folder escaped its parent")
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except Exception:
        logger.warning("Could not remove a display cache working folder: %s", path, exc_info=True)


class _PrivateDirectory:
    """A folder in the system's temporary directory for a store with no claim.

    Used only when neither the project's group nor a temporary group of the
    output folder can be claimed: no cleanup of the output folder reaches it.
    The store and each of its mappings hold this object, like a usage claim,
    so the folder is removed once the last of them is gone (at the latest at
    interpreter exit). Its files are deleted with their mappings.
    """

    def __init__(self, path):
        self.path = path
        self._cleanup = weakref.finalize(self, _remove_private_directory, path, path.parent)

    @classmethod
    def create(cls):
        try:
            return cls(Path(tempfile.mkdtemp(prefix="shinari-dc-")).absolute())
        except OSError:
            logger.warning("No working folder for display values outside the output folder; "
                           "using the project's folder", exc_info=True)
            return None


class DisplayCacheStore:
    """Shared budget and completed-frame cache owned by one preparation broker.

    The broker must detach the child before releasing staging allocations or
    closing the store. Persistent files belong to committed cache records and
    survive closing; shared memory, temporary staging files, uncommitted slabs
    and, when persistence is off, every slab file are removed.
    """
    def __init__(self, cache_root, *, ram_budget_bytes=None,
                 available_memory_bytes=None, persist=True, cache_policy=None):
        self._cache_usage = None
        # A folder outside the output folder, used only when no group can be
        # claimed there (see _PrivateDirectory).
        self._private = None
        self._cache_policy = cache_policy
        self._persist_enabled = bool(persist)
        self.cache_root = Path(cache_root).absolute()
        if cache_policy is not None:
            try:
                self._cache_usage = cache_policy.acquire(self.cache_root)
            except OSError:
                # An unavailable group must not delay display or be used while
                # another process removes it. Validate a separate work path.
                logger.warning("Display cache unavailable; using temporary storage", exc_info=True)
                try:
                    self._cache_usage = cache_policy.acquire_temporary()
                except OSError:
                    # For example a mount point above the output folder, or a
                    # file system without byte-range locks: the display still
                    # appears, with no policy and no copies kept for reuse.
                    logger.warning("Temporary display cache storage is unavailable too; "
                                   "display values are kept for this session only", exc_info=True)
                    self._cache_policy = None
                    # Unclaimed, the project's group is no place for working
                    # files: another process may be deleting it.
                    self._private = _PrivateDirectory.create()
                    if self._private is not None:
                        self.cache_root = self._private.path
                else:
                    self.cache_root = self._cache_usage.cache_root
                self._persist_enabled = False
        self.cache_root = self.cache_root.resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        limit = (default_ram_budget_bytes(available_memory_bytes)
                 if ram_budget_bytes is None else int(ram_budget_bytes))
        self._budget = _Budget(limit)
        self._series = {}
        self._loaded = {}
        # (result_digest, settings_digest) -> (series_key, frame_index) of
        # frames committed by this store, served by lookup_frame without
        # reading their record or disk mirror.
        self._committed = {}
        self._persister = _Persister()
        # Record paths that a lookup found damaged (or whose data no longer
        # matches): the recomputed frame's record replaces them.
        self._invalid_records = set()
        self._records_lock = threading.Lock()
        self._closed = False
        self._lock = threading.RLock()
        # For release_usage after close, held weakly: the last mapping or
        # view must still release the claim on its own.
        self._usage_for_release = (weakref.ref(self._cache_usage)
                                   if self._cache_usage is not None else None)
        self._release_after_close = False
        if self._cache_policy is not None and self._cache_usage is not None:
            self._cache_policy.register_store(self)

    @property
    def cache_usage(self):
        """The owner may retain this lease across service replacement in a tab."""
        return self._cache_usage

    def _owner(self):
        """What every mapping keeps alive until it is unmapped (lock held or init)."""
        return self._cache_usage if self._cache_usage is not None else self._private

    @property
    def closed(self):
        return self._closed

    def release_usage(self):
        """Give up this store's usage claim once its queued records are written.

        For a closed window whose objects may outlive it: its group may then
        be trimmed or evicted although arrays handed out may still exist (they
        stay valid, see ``UsageLease.release``). Before the store is closed,
        this takes effect when it closes.
        """
        with self._lock:
            if not self._closed:
                self._release_after_close = True
                return
            reference, self._usage_for_release = self._usage_for_release, None
        lease = reference() if reference is not None else None
        if lease is not None:
            self._persister.call_when_idle(lease.release)

    def request_cleanup(self):
        """Series completion hook; never called for individual frames."""
        if self._cache_policy is not None:
            self._cache_policy.request_cleanup()

    @property
    def ram_budget_bytes(self):
        return self._budget.limit

    @property
    def ram_allocated_bytes(self):
        return self._budget.allocated

    @property
    def scratch_reserved_bytes(self):
        return self._budget.scratch

    @property
    def ram_used_bytes(self):
        return self._budget.allocated + self._budget.scratch

    @property
    def estimated_peak_bytes(self):
        return self._budget.peak

    def reserve_scratch(self, nbytes):
        # This is an estimate of unavoidable numerical work, not an allocation.
        # If it alone exceeds the budget, expose that fact and put storage on disk.
        with self._lock:
            self._check_open()
            return _ScratchReservation(self._budget, nbytes)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Display cache store is closed")

    def _allocate(self, shape, dtype, path, *, temporary=False, disk_only=False):
        dtype = np.dtype(dtype)
        if dtype.hasobject or dtype.fields is not None:
            raise TypeError("Display cache storage requires a plain numerical dtype")
        nbytes = math.prod(shape) * dtype.itemsize
        reserved = max(1, nbytes)
        if not disk_only and self._budget.try_allocate(reserved):
            try:
                shm = shared_memory.SharedMemory(create=True, size=reserved)
            except OSError:
                self._budget.release(reserved)
            else:
                array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
                # ``path`` is where the persister mirrors this slab.
                return _Mapping(array, shm=shm, owns_shm=True,
                                budget=self._budget, reserved=reserved, cache_usage=self._owner(),
                                file_key=_file_key(path))
        return _Mapping(_create_disk_array(path, dtype, shape), path=path,
                        delete_file=temporary, cache_usage=self._owner(),
                        file_key=_file_key(path))

    def stage(self, array) -> Allocation:
        """Copy one input array without casting; release after the child detaches.

        A single array counted against the cache budget (on disk once the
        budget is spent). Requests stage all their inputs at once with
        :meth:`stage_block`, which never waits for disk files.
        """
        with self._lock:
            self._check_open()
            source = np.asarray(array)
            path = self.cache_root / ("t" + uuid.uuid4().hex[:16] + ".npy")
            mapping = self._allocate(source.shape, source.dtype, path, temporary=True)
            try:
                np.copyto(mapping.array, source, casting="no")
            except BaseException:
                mapping.retire()
                raise
            return Allocation(mapping, source.shape, owns_mapping=True)

    def _allocate_staging(self, nbytes, path):
        """One byte segment for a request's inputs: shared memory, else a file."""
        try:
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
        except OSError:
            return _Mapping(_create_disk_array(path, np.uint8, (nbytes,)), path=path,
                            delete_file=True, cache_usage=self._owner())
        array = np.ndarray((nbytes,), dtype=np.uint8, buffer=shm.buf)
        return _Mapping(array, shm=shm, owns_shm=True, cache_usage=self._owner())

    def stage_block(self, arrays: Mapping[str, Any]) -> StagedBlock:
        """Copy a request's input arrays, without casting, into one segment.

        The segment is the request's working memory (accounted as scratch,
        like the numerical scratch the broker reserves per frame), so it is
        shared memory even when the cache budget is spent; a disk file is
        used only if the operating system refuses the segment. The copies
        run outside the store lock. Release the block after the child has
        detached.
        """
        layout = []
        total = 0
        for name, value in arrays.items():
            source = np.asarray(value)
            if source.dtype.hasobject:
                raise TypeError("Display cache storage requires a plain numerical dtype")
            offset = -(-total // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
            layout.append((name, source, offset))
            total = offset + source.nbytes
        with self._lock:
            self._check_open()
            scratch = _ScratchReservation(self._budget, total)
            path = self.cache_root / ("t" + uuid.uuid4().hex[:16] + ".npy")
            try:
                mapping = self._allocate_staging(max(1, total), path)
            except BaseException:
                scratch.close()
                raise
        try:
            segment = mapping.array
            descriptors = {}
            for name, source, offset in layout:
                if source.nbytes:
                    target = np.ndarray(source.shape, dtype=source.dtype, buffer=segment,
                                        offset=offset)
                    np.copyto(target, source, casting="no")
                descriptors[name] = mapping.descriptor(source.shape, offset, dtype=source.dtype)
        except BaseException:
            mapping.retire()
            scratch.close()
            raise
        return StagedBlock(mapping, descriptors, scratch)

    def allocate_frame(self, series_key, frame_index, frame_count, specs, *,
                       result_digest, settings_digest):
        """Reserve same-dtype/shape component slabs, but do not publish a frame.

        A new slab (shared memory, or a file once the budget is spent) is
        created outside the store lock, so the other lanes' frames are not
        held up by its creation. Meanwhile other lanes may abort every frame
        of the series (dropping it and its unused slabs) and start it again,
        so the frame is registered in the series current when the lock is
        retaken, and any slab it needs that vanished is created again.
        """
        index, count = int(frame_index), int(frame_count)
        if not 0 <= index < count:
            raise IndexError("Display frame is outside the series")
        grouped = {}
        for name, spec in sorted(specs.items()):
            dtype, shape = np.dtype(spec["dtype"]), tuple(spec["shape"])
            grouped.setdefault((dtype.str, shape), []).append(name)
        layout = []
        for (dtype, shape), names in grouped.items():
            size = math.prod(shape) * np.dtype(dtype).itemsize
            frame_bytes = size * len(names)
            # Even sparse file extension can be costly on Windows. Do not
            # reserve a whole long series before its requested first frame.
            # A single frame larger than the cap remains one indivisible
            # block, preserving the result's own dtype and shape.
            block_count = min(count, max(1, MAX_SLAB_BYTES // max(1, frame_bytes)))
            block_start = index // block_count * block_count
            block_length = min(block_count, count - block_start)
            key = (dtype, shape, tuple(names), block_start)
            layout.append((key, dtype, shape, names, size, block_start,
                           (block_length, len(names), *shape)))
        # Slabs created outside the lock and not yet registered, by key.
        created = {}
        try:
            while True:
                with self._lock:
                    self._check_open()
                    series = self._series.get(series_key)
                    if series is None:
                        directory = self.cache_root / ("s" + uuid.uuid4().hex[:16])
                        series = {"count": count, "groups": {}, "frames": {},
                                  "path": directory, "next_group": 0,
                                  "used": time.monotonic_ns()}
                        self._series[series_key] = series
                    series["used"] = time.monotonic_ns()
                    if series["count"] != count:
                        raise ValueError("Display series frame count changed")
                    if index in series["frames"]:
                        raise ValueError("Display frame was already allocated")
                    missing = []
                    for key, dtype, shape, names, size, block_start, slab_shape in layout:
                        if key not in series["groups"] and key not in created:
                            path = series["path"] / f"g{series['next_group']:03d}.npy"
                            series["next_group"] += 1
                            missing.append((key, dtype, slab_shape, path, block_start))
                    if not missing:
                        # Register in this (current) series. A slab another
                        # lane registered first wins; ours is discarded. A
                        # slab created for an earlier, dropped series keeps
                        # its file there (records store the path relative
                        # to the cache root, so any directory serves).
                        for key, *_ in layout:
                            group = created.pop(key, None)
                            if key not in series["groups"]:
                                series["groups"][key] = group
                            elif group is not None:
                                self._discard_group(group)
                        entries = {}
                        for key, dtype, shape, names, size, block_start, slab_shape in layout:
                            group = series["groups"][key]
                            for component, name in enumerate(names):
                                offset = ((index - block_start) * len(names) + component) * size
                                entries[name] = (group, shape, offset)
                        series["frames"][index] = {"entries": entries, "ready": False,
                                                    "result_digest": str(result_digest),
                                                    "settings_digest": str(settings_digest)}
                        return {name: Allocation(group["mapping"], shape, offset)
                                for name, (group, shape, offset) in entries.items()}
                for key, dtype, slab_shape, path, block_start in missing:
                    mapping = self._allocate(slab_shape, dtype, path,
                                             temporary=not self._persist_enabled)
                    created[key] = {"mapping": mapping, "disk": None, "path": path,
                                    "key": mapping.file_key, "shape": slab_shape,
                                    "committed": False, "first_frame": block_start}
        except BaseException:
            for group in created.values():
                self._discard_group(group)
            raise

    @staticmethod
    def _discard_group(group):
        """Release a slab that no committed frame uses, deleting its files."""
        mapping, disk = group["mapping"], group["disk"]
        mapping.delete_file = mapping.path is not None
        _retire_quietly(mapping)
        if disk is not None and disk is not mapping:
            disk.delete_file = True
            _retire_quietly(disk)

    def abort_frame(self, series_key, frame_index):
        """Discard an unpublished slot after the child has stopped using it.

        Completed frames and their external views are never retired by an
        interrupted neighbour. A subsequent attempt may allocate the slot again.
        """
        with self._lock:
            series = self._series.get(series_key)
            index = int(frame_index)
            frame = series["frames"].get(index) if series else None
            if frame is None or frame["ready"]:
                return False
            del series["frames"][index]
            used = {id(group) for other in series["frames"].values()
                    for group, _, _ in other["entries"].values()}
            for key, group in list(series["groups"].items()):
                if id(group) in used:
                    continue
                del series["groups"][key]
                self._discard_group(group)
            if not series["frames"] and not series["groups"]:
                del self._series[series_key]
            return True

    def _record_path(self, result_digest, settings_digest):
        key = content_digest((str(result_digest), str(settings_digest)))
        return self.cache_root / ("f" + key[:24] + ".json")

    def commit_frame(self, series_key, frame_index, *, metadata=None):
        """Publish the completed frame and queue its persistent mirror.

        ``metadata`` is an opaque JSON-safe reconstruction tree, for example
        ``{'changes': {}, 'components': {'exx': 'a0'}, 'protocol': 6,
        'result_components': ['exx']}``.
        The store does not reinterpret references to unchanged raw fields.

        The frame is readable through :meth:`get_frame` and
        :meth:`lookup_frame` when this returns. Its disk mirror and its
        record (the identity a reopened store finds) are written by the
        persister thread with ordinary writes, which release the GIL;
        :meth:`wait_persisted` awaits them. The queued write holds a lease
        on the frame's slabs, so closing the store never unmaps them under
        it. A mirror that cannot be written (for example a full disk) is
        counted in :attr:`persist_failures`, one left out because the disk
        is far behind or persisting is off in :attr:`persist_skipped`; the
        frame stays readable from its mapping either way. Returns the
        record path.
        """
        return self._commit(series_key, frame_index, metadata, publish=False)[0]

    def commit_and_get_frame(self, series_key, frame_index, *, metadata=None):
        """:meth:`commit_frame`, returning :meth:`get_frame`'s views.

        The views are taken under the same lock as the commit, so the
        frame's series is in use from the moment it is published and an
        unused-series trim can never remove it before its caller has it.
        """
        return self._commit(series_key, frame_index, metadata, publish=True)[1]

    def _commit(self, series_key, frame_index, metadata, *, publish):
        # Metadata is the broker's JSON-safe reconstruction tree.
        metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
        # Backpressure outside the store lock (other lanes keep going).
        room = self._persist_enabled and self._persister.wait_for_room(PERSIST_ROOM_WAIT_S)
        with self._lock:
            self._check_open()
            series = self._series[series_key]
            frame = series["frames"][int(frame_index)]
            if frame["ready"]:
                raise ValueError("Display frame was already committed")
            series["used"] = time.monotonic_ns()
            path = self._record_path(frame["result_digest"], frame["settings_digest"])
            for group, _, _ in frame["entries"].values():
                group["committed"] = True
            frame.update(ready=True, metadata=metadata)
            self._committed[(frame["result_digest"], frame["settings_digest"])] = (
                series_key, int(frame_index))
            queued = False
            if room:
                entries = dict(frame["entries"])
                groups = {id(group): group for group, _, _ in entries.values()}
                lease = _Lease(group["mapping"] for group in groups.values())
                nbytes = sum(math.prod(shape) * group["mapping"].dtype.itemsize
                             for group, shape, _ in entries.values())
                queued = self._persister.submit(functools.partial(
                    self._persist_frame, int(frame_index), entries, metadata,
                    frame["result_digest"], frame["settings_digest"], path), lease, nbytes)
                if not queued:
                    lease.release()
            if not queued:
                self._persister.count_skipped()
            arrays = ({name: group["mapping"].view(shape, offset)
                       for name, (group, shape, offset) in frame["entries"].items()}
                      if publish else None)
        return path, arrays

    def _persist_frame(self, frame_index, entries, metadata, result_digest, settings_digest, path):
        """Persister thread: mirror one committed frame and write its record.

        The task's lease keeps the frame's slabs mapped until it returns,
        even if the store is closed meanwhile, so no store lock is needed
        here. A group's mirror file is created on its first committed frame
        and filled with ordinary writes, which release the GIL (see
        :func:`_create_disk_file`). The record lists a CRC-32 of every
        array, computed from the bytes the session serves.
        """
        descriptors = {}
        seen = set()
        for name, (group, shape, offset) in entries.items():
            mapping = group["mapping"]
            disk = group["disk"]
            if disk is None:
                # A disk-backed slab is its own mirror: the child wrote the
                # frame into the file. A shared-memory slab gets a file of
                # the same layout, filled one committed frame at a time.
                disk = (mapping if mapping.path is not None else
                        _MirrorFile.create(group["path"], mapping.dtype, group["shape"]))
                group["disk"] = disk
            if id(group) not in seen:
                if disk is not mapping:
                    local_index = frame_index - group["first_frame"]
                    frame_shape = tuple(group["shape"][1:])
                    frame_bytes = math.prod(frame_shape) * mapping.dtype.itemsize
                    source = mapping.view(frame_shape, local_index * frame_bytes)
                    _write_bytes(disk.path, disk.offset + local_index * frame_bytes, source)
                    del source
                seen.add(id(group))
            value = mapping.view(shape, offset)
            descriptor = disk.descriptor(shape, offset)
            descriptor["path"] = str(disk.path.relative_to(self.cache_root))
            descriptor["crc32"] = _crc32(value)
            del value
            descriptors[name] = descriptor
        record = {"schema_version": SCHEMA_VERSION, "complete": True,
                  "result_digest": result_digest, "settings_digest": settings_digest,
                  "arrays": descriptors, "metadata": metadata}
        self._write_record(path, record)

    def _write_record(self, path, record):
        """Create the frame's record unless a usable one has the same identity.

        A usable earlier record is immutable (another reader may have mapped
        its arrays). An unreadable record, one of another format, or one a
        lookup of this store found damaged is replaced atomically; readers
        holding its old arrays keep them.
        """
        with self._records_lock:
            replace = path in self._invalid_records
        if not replace and path.exists():
            existing = _read_record(path)
            if existing is not None:
                if _record_names_another_frame(existing, record["result_digest"],
                                               record["settings_digest"]):
                    raise ValueError("Short display cache name has a different full identity")
                if _record_matches(existing, record["result_digest"], record["settings_digest"]):
                    return
        temporary = path.with_suffix("." + uuid.uuid4().hex[:8] + ".tmp")
        text = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                stream.write(text)
            temporary.replace(path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        with self._records_lock:
            self._invalid_records.discard(path)

    def _forget_record(self, path):
        """A lookup found this record unusable: a recomputed frame replaces it."""
        with self._records_lock:
            self._invalid_records.add(path)

    def forget_frame(self, *, result_digest, settings_digest):
        """The caller found a looked-up frame unusable (for example its metadata).

        As for a damaged record: the frame is computed again, and its new
        record replaces this one.
        """
        self._forget_record(self._record_path(result_digest, settings_digest))

    def wait_persisted(self, timeout=None):
        """Wait until every frame committed so far is persisted or given up.

        Returns False only on timeout. Frames that could not be persisted
        are counted in :attr:`persist_failures` and :attr:`persist_skipped`.
        """
        return self._persister.wait_idle(timeout)

    @property
    def persist_failures(self):
        """Frames whose mirror or record could not be written (diagnostics)."""
        return self._persister.failures

    @property
    def persist_skipped(self):
        """Committed frames left unpersisted: backlog full, closed or stopped."""
        return self._persister.skipped

    @property
    def persist_error(self):
        """The first persisting error, or None (diagnostics)."""
        return self._persister.error

    @property
    def persist_backlog_bytes(self):
        """Mirror bytes queued or being written by the persister."""
        return self._persister.backlog_bytes

    def get_frame(self, series_key, frame_index):
        """Return read-only values only after the parent acknowledges completion."""
        with self._lock:
            series = self._series.get(series_key)
            frame = series["frames"].get(int(frame_index)) if series else None
            if not frame or not frame["ready"]:
                return None
            series["used"] = time.monotonic_ns()
            return {name: group["mapping"].view(shape, offset)
                    for name, (group, shape, offset) in frame["entries"].items()}

    def lookup_frame(self, *, result_digest, settings_digest):
        """Return ``(dict[str, readonly ndarray], metadata)`` or ``None``.

        Only complete frames with both full identities are reusable. Mapping a
        slab once per store avoids opening one OS mapping for every component
        and time point of a long saved series.

        A frame from a disk record (an earlier session) is reused only if
        every array lies inside its mirror and matches the record's CRC-32;
        an unreadable or damaged record, a missing or short mirror, or
        changed bytes is a miss, and the recomputed frame's record replaces
        it. A frame committed by this store is served from its mapping
        without that check.
        """
        with self._lock:
            self._check_open()
            committed = self._committed.get((str(result_digest), str(settings_digest)))
            if committed is not None:
                # Committed by this store: serve its mapping directly, like
                # get_frame, instead of parsing the record and mapping the
                # mirror again.
                series = self._series.get(committed[0])
                frame = series["frames"].get(committed[1]) if series else None
                if frame is not None and frame["ready"]:
                    series["used"] = time.monotonic_ns()
                    arrays = {name: group["mapping"].view(shape, offset)
                              for name, (group, shape, offset) in frame["entries"].items()}
                    return arrays, frame["metadata"]
            if not self._persist_enabled:
                return None
            path = self._record_path(result_digest, settings_digest)
            if not path.exists():
                return None
            record = _read_record(path)
            if record is None or not _record_matches(record, result_digest, settings_digest):
                # A record of another frame under the same short name is kept:
                # writing this frame's record then fails, as it always did.
                if record is None or not _record_names_another_frame(
                        record, result_digest, settings_digest):
                    self._forget_record(path)
                return None
            arrays, checks = {}, []
            try:
                for name, stored in record["arrays"].items():
                    file_path = self.cache_root / stored["path"]
                    mapping = self._loaded.get(file_path)
                    if mapping is None:
                        raw = np.load(file_path, mmap_mode="r", allow_pickle=False)
                        mapping = _Mapping(raw, path=file_path, cache_usage=self._owner(),
                                           file_key=_file_key(file_path))
                        self._loaded[file_path] = mapping
                    dtype = np.dtype(stored["dtype"])
                    shape = tuple(int(size) for size in stored["shape"])
                    start = int(stored["offset"]) - mapping.offset
                    checksum = stored["crc32"]
                    if (mapping.dtype != dtype or not isinstance(checksum, int) or start < 0
                            or start + math.prod(shape) * dtype.itemsize > mapping.array.nbytes):
                        raise ValueError("Display cache record does not fit its mirror")
                    arrays[name] = mapping.view(shape, start)
                    checks.append((name, checksum))
                metadata = record["metadata"]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                arrays.clear()
                self._forget_record(path)
                return None
        # Outside the lock (zlib releases the GIL): data pages lost at a
        # power failure read back as zeros while the record survived.
        for name, checksum in checks:
            if _crc32(arrays[name]) != checksum:
                arrays.clear()
                self._forget_record(path)
                return None
        return arrays, metadata

    # ---- trimming an open group (cleanup thread; see trim_open_group) ----

    def _series_in_use(self, series):
        """Lock held: a frame is still being computed, or a slab has a live view.

        Views count displayed arrays (also those of another store mapping
        this store's records) and the persister's queued writes alike.
        """
        if any(not frame["ready"] for frame in series["frames"].values()):
            return True
        return any(group["mapping"].views or _file_in_use(group["key"])
                   for group in series["groups"].values())

    def _owned_file_keys(self):
        """Slab files of this store's series, which only the store trims."""
        with self._lock:
            if self._closed:
                return set()
            return {group["key"] for series in self._series.values()
                    for group in series["groups"].values()}

    def _trim_candidates(self):
        """``(last use, series key)`` of this store's unused series that have files."""
        with self._lock:
            if self._closed:
                return []
            found = [(series["used"], key, [group["path"] for group in series["groups"].values()],
                      self._persist_enabled and any(frame["ready"]
                                                    for frame in series["frames"].values()))
                     for key, series in self._series.items() if not self._series_in_use(series)]
        return [(used, key) for used, key, paths, records in found
                if records or any(os.path.exists(path) for path in paths)]

    def _trim_series(self, series_key, release=None):
        """Delete one unused series: its indexes first, then records, then slabs.

        Returns the bytes removed (0 if the series became used meanwhile).
        A later request for one of its frames misses and is computed again.
        ``release`` unmaps other stores' unviewed mappings of its slabs.
        """
        with self._lock:
            series = self._series.get(series_key)
            if self._closed or series is None or self._series_in_use(series):
                return 0
            del self._series[series_key]
            for identity, (owner, _index) in list(self._committed.items()):
                if owner == series_key:
                    del self._committed[identity]
            records = (sorted({self._record_path(frame["result_digest"], frame["settings_digest"])
                               for frame in series["frames"].values() if frame["ready"]})
                       if self._persist_enabled else [])
            slabs = []
            for group in series["groups"].values():
                mapping, disk = group["mapping"], group["disk"]
                # Unmap before deleting: Windows cannot delete a mapped file.
                mapping.delete_file = False
                if disk is not None and disk is not mapping:
                    disk.delete_file = False
                mapping.retire()
                slabs.append(Path(group["path"]))
        return _delete_cache_files(self.cache_root, records, slabs, release=release)

    def _release_loaded(self, keys):
        """Unmap earlier sessions' slabs in ``keys``; return the keys still viewed."""
        busy = set()
        with self._lock:
            for path, mapping in list(self._loaded.items()):
                key = mapping.file_key or _file_key(path)
                if key not in keys:
                    continue
                if mapping.views:
                    busy.add(key)
                    continue
                del self._loaded[path]
                mapping.retire()
        return busy

    def close(self, *, wait=True):
        """Retire every slab; never waits for the disk unless ``wait``.

        A committed frame whose mirror is still queued keeps its slabs
        mapped through the queued task's lease; the persister finishes the
        queue and its last release unmaps them. ``wait=True`` (the default
        for direct use) then waits up to PERSIST_DRAIN_TIMEOUT_S for that.
        The preparation service closes with ``wait=False``, so closing a
        project in the GUI never waits for the disk; a normal process exit
        waits briefly for every persister.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._persister.close()
            self._committed.clear()
            for series in self._series.values():
                for group in series["groups"].values():
                    mapping, disk = group["mapping"], group["disk"]
                    if not group["committed"] or not self._persist_enabled:
                        mapping.delete_file = mapping.path is not None
                        if disk is not None:
                            disk.delete_file = True
                    # One slab that cannot be released must not keep the rest
                    # (and this store's claim) alive.
                    _retire_quietly(mapping)
                    if disk is not None and disk is not mapping:
                        _retire_quietly(disk)
            self._series.clear()
            for mapping in self._loaded.values():
                _retire_quietly(mapping)
            self._loaded.clear()
            self._cache_usage = None
            # A working folder outside the output goes with the last mapping
            # (now, when none is viewed); removed outside the store lock.
            private, self._private = self._private, None
            release = self._release_after_close
        del private
        if release:
            self.release_usage()
        if wait:
            self._persister.wait_idle(PERSIST_DRAIN_TIMEOUT_S)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        # Finalization may run on the GUI thread: never wait for the disk.
        if hasattr(self, "_lock") and hasattr(self, "_persister"):
            self.close(wait=False)


def _record_slab_keys(path, root):
    """Normalized slab files a record names; None if it cannot be read.

    A name outside this store's layout yields a key that no slab has, so
    such a record never counts as naming only known slabs.
    """
    record = _read_record(Path(path))
    arrays = record.get("arrays") if record is not None else None
    if not isinstance(arrays, dict):
        return None
    keys = set()
    for stored in arrays.values():
        relative = stored.get("path") if isinstance(stored, dict) else None
        if isinstance(relative, str) and _SLAB_PATH.fullmatch(relative):
            keys.add(_file_key(Path(root) / relative))
        else:
            keys.add("?")
    return keys


def _delete_cache_files(root, records, slabs, *, release=None):
    """Delete records (those naming no other slab), then slabs; return bytes.

    ``release(keys)`` runs between the two and returns the slab keys still
    viewed, which are kept. Every folder is checked for links once. A file
    that cannot be deleted is logged and kept: a later lookup then reuses it
    after its CRC check, or misses and computes the frame again.
    """
    from src.gui.display_cache_policy import (
        check_cleanup_stop, plain_path, rmdir_checked, unlink_checked)
    root = Path(root)
    allowed = {_file_key(path) for path in slabs}
    checked, kept, directories = set(), set(), set()
    state = {"freed": 0, "failures": 0}

    def remove(path):
        # At interpreter exit this stops between files (records go first:
        # a slab left without its record is simply not reused).
        check_cleanup_stop()
        path = Path(path)
        try:
            directory = _file_key(path.parent)
            if directory not in checked:
                plain_path(path.parent)
                checked.add(directory)
            state["freed"] += unlink_checked(path)
        except FileNotFoundError:
            return True
        except OSError:
            state["failures"] += 1
            if state["failures"] == 1:
                logger.warning("Could not delete a display cache file: %s", path, exc_info=True)
            return False
        return True

    for path in records:
        refs = _record_slab_keys(path, root)
        if refs is not None and not refs <= allowed:
            continue        # the same frame's record, naming another series' slab
        if not remove(path) and refs:
            kept |= refs
    busy = release(allowed) if release is not None else set()
    for path in slabs:
        key = _file_key(path)
        if key in kept or key in busy or _file_in_use(key):
            continue
        if remove(path):
            directories.add(Path(path).parent)
    for directory in directories:
        if _file_key(directory) != _file_key(root) and _SERIES_DIRECTORY.fullmatch(directory.name):
            try:
                rmdir_checked(directory)
            except OSError:
                pass        # still holds another series' slab or a leftover
    if state["failures"] > 1:
        logger.warning("Could not delete %d display cache files in %s", state["failures"], root)
    return state["freed"]


def _previous_units(root, owned):
    """Earlier sessions' records (also closed stores') with the slabs only they name.

    Records naming a slab of an open store's series, an unknown file, or
    nothing readable are left alone, and so is every slab they name. Units
    are ordered by their newest record, oldest first. ``owned()`` gives the
    open stores' slabs; it is read after the records, so a series created
    meanwhile (whose record might already be listed) still counts as open.
    """
    from src.gui.display_cache_policy import check_cleanup_stop
    root = Path(root)
    entries = []
    with os.scandir(root) as listing:
        for entry in listing:
            if _RECORD_NAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                entries.append((entry.path, entry.stat(follow_symlinks=False).st_mtime_ns))
    parsed = []
    for path, mtime in entries:
        check_cleanup_stop()        # thousands of records may be read here
        parsed.append((path, mtime, _record_slab_keys(path, root)))
    owned = owned()
    parent = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    records, protected = [], set()
    for path, mtime, refs in parsed:
        if not refs or "?" in refs or refs & owned:
            protected |= refs or set()
            continue
        records.append((path, mtime, refs))
        first = None
        for key in refs:
            parent.setdefault(key, key)
            if first is None:
                first = find(key)
            else:
                other = find(key)
                if other != first:
                    parent[other] = first
    units = {}
    for path, mtime, refs in records:
        unit = units.setdefault(find(next(iter(refs))), {"records": [], "slabs": set(), "newest": 0})
        unit["records"].append(path)
        unit["slabs"] |= refs
        unit["newest"] = max(unit["newest"], mtime)
    found = [unit for unit in units.values() if not unit["slabs"] & protected]
    found.sort(key=lambda unit: (unit["newest"], min(unit["records"])))
    return found


def trim_open_group(root, stores, excess, *, previous_sessions):
    """Delete copies no frame uses from a group this process has open.

    Called by the cleanup thread when the group alone exceeds the disk
    limit, with the open stores of the group. Earlier sessions' copies go
    first (only if ``previous_sessions``, that is no other process holds the
    group), oldest record first; then this session's unused series of all
    those stores, least recently used first. Stops once ``excess`` bytes
    are removed and returns the bytes removed. In-use data is never touched:
    the series being computed or displayed, and queued writes, stay.
    """
    from src.gui.display_cache_policy import check_cleanup_stop
    root = Path(root)
    freed = 0

    def release(keys):
        # Another open store may have mapped these files for reuse.
        busy = set()
        for store in stores:
            busy |= store._release_loaded(keys)
        return busy

    if previous_sessions and excess > 0:
        def owned():
            keys = set()
            for store in stores:
                keys |= store._owned_file_keys()
            return keys

        try:
            units = _previous_units(root, owned)
        except OSError:
            logger.warning("Could not list earlier display cache records: %s", root, exc_info=True)
            units = []
        for unit in units:
            if freed >= excess:
                break
            if any(_file_in_use(key) for key in unit["slabs"]):
                continue
            freed += _delete_cache_files(root, sorted(unit["records"]),
                                         [Path(key) for key in sorted(unit["slabs"])],
                                         release=release)
    if freed < excess:
        candidates = []
        for order, store in enumerate(stores):
            candidates.extend((used, order, key, store) for used, key in store._trim_candidates())
        candidates.sort(key=lambda item: item[:2])
        for _used, _order, key, store in candidates:
            if freed >= excess:
                break
            check_cleanup_stop()
            freed += store._trim_series(key, release=release)
    return freed
