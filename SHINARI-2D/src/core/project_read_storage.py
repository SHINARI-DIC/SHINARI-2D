"""Bounded-memory reading of the existing nested ZIP/NPZ project format.

Projects saved by v1.13 and later store their inner NPY arrays uncompressed
and aligned. A large project maps each such array read-only straight from the
project file: nothing is inflated or copied, and the views only read the bytes
that are used. On Windows the file is opened so that it can still be renamed,
deleted or replaced by a later save (see ``replace_with_posix_semantics``), but
not written. On a removable, USB-connected or network drive, or where the
volume cannot replace a file that is in use this way, the arrays are copied as
below instead. Mapped arrays skip the CRC-32 check a ZIP read does; the caller
can run that check afterwards in the background (``StoredArrayCheck``).

Compressed (older) arrays are decoded into private, short-lived NPY files.
Each exported ndarray owns its mapping through ``base``; ordinary slicing and
``np.asarray`` therefore keep the files alive without adding fields to
scientific results.

Independent work runs on helper threads: the inner arrays of one member are
inflated at the same time, later outer members are copied while the current
one is decoded, and a stored outer member is decoded in place without a
copy. Every helper only moves bytes and counts them; progress callbacks and
cancellation checks stay on the calling thread, and the restored bytes do not
depend on the thread count.
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import functools
import io
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import threading
import time
import weakref
import zipfile
import zlib

import numpy as np

logger = logging.getLogger(__name__)
LARGE_PROJECT_BYTES = 256 * 1024 ** 2
COPY_BLOCK_BYTES = 1024 ** 2
# Inner arrays inflated at once. zlib, CRC-32 and file I/O release the GIL, so
# a few threads scale; more mostly contend for one disk, each holding a block.
MAX_DECODE_THREADS = 4
# Copy the outer members that follow on one helper thread while decoding.
PREFETCH_OUTER_MEMBERS = True
# Decode an uncompressed outer member straight from the project file.
DECODE_STORED_IN_PLACE = True
# Map an uncompressed, aligned inner array of such a member read-only from the
# project file instead of copying it (projects saved by v1.13 and later).
MAP_STORED_IN_PLACE = True
WAIT_SECONDS = 0.05
DEFAULT_CACHE_ROOT = Path(__file__).resolve().parents[2] / "output" / "pread"
_LENGTH_MISMATCH = "Project member length does not match its archive entry"
# NPY magic, version, length field and NumPy's largest accepted header.
_NPY_HEADER_READ_BYTES = 12 + 10000

# Windows file access (kernel32), used to map a project with delete sharing
# and to replace a file that another handle maps.
_GENERIC_READ = 0x80000000
_DELETE = 0x00010000
_SYNCHRONIZE = 0x00100000
_FILE_SHARE_READ = 0x1
_FILE_SHARE_WRITE = 0x2
_FILE_SHARE_DELETE = 0x4
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x80
_FILE_SUPPORTS_POSIX_UNLINK_RENAME = 0x400
_FILE_RENAME_INFO_EX = 22
_FILE_RENAME_FLAG_REPLACE_IF_EXISTS = 0x1
_FILE_RENAME_FLAG_POSIX_SEMANTICS = 0x2
_DRIVE_FIXED = 3
# IOCTL_STORAGE_QUERY_PROPERTY with a STORAGE_PROPERTY_QUERY for
# StorageDeviceProperty (0) / PropertyStandardQuery (0). It needs no access
# rights, so a volume handle opened with none (no administrator) suffices.
_IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400
_STORAGE_PROPERTY_QUERY_BYTES = 12
# STORAGE_DEVICE_DESCRIPTOR: RemovableMedia (BOOLEAN) and BusType (enum).
_DESCRIPTOR_REMOVABLE_OFFSET = 10
_DESCRIPTOR_BUS_OFFSET = 28
# STORAGE_BUS_TYPE of disks that can be unplugged or lose their link while a
# project is open: IEEE 1394 (4), USB (7), iSCSI (9), SD (12), MMC (13), and
# a disk image mounted from a file (15), which may itself be on such a drive.
_DETACHABLE_BUS_TYPES = frozenset({4, 7, 9, 12, 13, 15})


@functools.lru_cache(maxsize=1)
def _windows_api():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.GetVolumeInformationByHandleW.argtypes = (
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD)
    kernel32.GetVolumeInformationByHandleW.restype = wintypes.BOOL
    kernel32.SetFileInformationByHandle.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.GetVolumePathNameW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    kernel32.GetVolumePathNameW.restype = wintypes.BOOL
    kernel32.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
    kernel32.GetDriveTypeW.restype = wintypes.UINT
    kernel32.GetVolumeNameForVolumeMountPointW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    kernel32.GetVolumeNameForVolumeMountPointW.restype = wintypes.BOOL
    kernel32.DeviceIoControl.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
    kernel32.DeviceIoControl.restype = wintypes.BOOL
    return ctypes, wintypes, kernel32, ctypes.c_void_p(-1).value


def _on_fixed_drive(filename):
    """True for a file on a fixed local drive (not removable, network or RAM)."""
    ctypes, _wintypes, kernel32, _invalid = _windows_api()
    root = ctypes.create_unicode_buffer(32768)
    if not kernel32.GetVolumePathNameW(os.fspath(Path(filename).absolute()), root, len(root)):
        return False
    return kernel32.GetDriveTypeW(root.value) == _DRIVE_FIXED


def _volume_bus(filename):
    """(STORAGE_BUS_TYPE, removable media) of the disk under a file, or None.

    Asks the volume that holds the file (also one mounted in a folder), not
    any other drive. None when Windows cannot answer (an unusual volume).
    """
    ctypes, wintypes, kernel32, _invalid = _windows_api()
    root = ctypes.create_unicode_buffer(32768)
    volume = ctypes.create_unicode_buffer(64)
    if not (kernel32.GetVolumePathNameW(os.fspath(Path(filename).absolute()), root, len(root))
            and kernel32.GetVolumeNameForVolumeMountPointW(root.value, volume, len(volume))):
        return None
    # "\\?\Volume{GUID}" without its trailing backslash opens the volume.
    handle = _create_file(volume.value.rstrip("\\"), 0, _FILE_SHARE_READ | _FILE_SHARE_WRITE)
    if handle is None:
        return None
    try:
        query = ctypes.create_string_buffer(_STORAGE_PROPERTY_QUERY_BYTES)
        descriptor = ctypes.create_string_buffer(1024)
        returned = wintypes.DWORD()
        if not kernel32.DeviceIoControl(
                handle, _IOCTL_STORAGE_QUERY_PROPERTY, query, len(query),
                descriptor, len(descriptor), ctypes.pointer(returned), None):
            return None
    finally:
        kernel32.CloseHandle(handle)
    if returned.value < _DESCRIPTOR_BUS_OFFSET + 4:
        return None
    bus_type, = struct.unpack_from("<I", descriptor.raw, _DESCRIPTOR_BUS_OFFSET)
    return bus_type, bool(descriptor.raw[_DESCRIPTOR_REMOVABLE_OFFSET])


def _may_detach(filename):
    """True unless Windows reports a disk under the file that stays attached.

    USB, IEEE 1394, memory cards, iSCSI, mounted disk images and removable
    media count as detachable. So does a failed query: it only happens on
    unusual volumes (C: answers without administrator rights), and copying
    costs opening time where a mapping that loses its disk ends the program.
    """
    bus = _volume_bus(filename)
    if bus is None:
        logger.debug("The disk type of %s is unknown; its arrays are copied", filename)
        return True
    bus_type, removable = bus
    return removable or bus_type in _DETACHABLE_BUS_TYPES


def _create_file(path, access, share):
    """Open an existing file with ``CreateFileW``; return the handle or None."""
    _ctypes, _wintypes, kernel32, invalid = _windows_api()
    handle = kernel32.CreateFileW(os.fspath(path), access, share, None,
                                  _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL, None)
    return None if handle in (None, invalid) else handle


def _open_for_mapping(filename):
    """Open a project file to map arrays from it, or return None.

    On Windows the handle lets other programs read, rename or delete the file
    but not write it, so no one changes the mapped bytes. It is only returned
    for a fixed local drive whose volume can replace a file in use with POSIX
    semantics, which a later save over this project needs. A removable,
    USB-connected or network drive could disappear under a mapping (Windows
    reports a USB disk as fixed too), so its arrays are copied.
    """
    try:
        if os.name != "nt":
            return open(filename, "rb")
        ctypes, wintypes, kernel32, _invalid = _windows_api()
        if not _on_fixed_drive(filename) or _may_detach(filename):
            return None
        handle = _create_file(filename, _GENERIC_READ,
                              _FILE_SHARE_READ | _FILE_SHARE_DELETE)
        if handle is None:
            return None
        try:
            flags = wintypes.DWORD()
            if not (kernel32.GetVolumeInformationByHandleW(
                    handle, None, 0, None, None, ctypes.byref(flags), None, 0)
                    and flags.value & _FILE_SUPPORTS_POSIX_UNLINK_RENAME):
                kernel32.CloseHandle(handle)
                return None
            import msvcrt
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY)
        except BaseException:
            kernel32.CloseHandle(handle)
            raise
        try:
            return os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise
    except OSError:
        logger.debug("Project file cannot be mapped in place: %s", filename,
                     exc_info=True)
        return None


def replace_with_posix_semantics(source, target):
    """Rename ``source`` over ``target`` with POSIX semantics; True on success.

    Windows refuses ``os.replace`` onto a file that another handle keeps open
    (including SHINARI's own read-only mappings of an open project). When all
    such handles allow deletion, this rename still replaces the name at once
    and atomically; the open handles keep the previous file until they close,
    and the system then removes it. Returns False (changing nothing) where the
    rename is refused or unsupported, and always on other systems.
    """
    if os.name != "nt":
        return False
    try:
        ctypes, wintypes, kernel32, _invalid = _windows_api()
        name = os.fspath(Path(target).absolute())
        units = len(name.encode("utf-16-le")) // 2

        class RenameInfo(ctypes.Structure):
            _fields_ = (("Flags", wintypes.DWORD),
                        ("RootDirectory", wintypes.HANDLE),
                        ("FileNameLength", wintypes.DWORD),
                        ("FileName", ctypes.c_wchar * (units + 1)))

        info = RenameInfo(
            _FILE_RENAME_FLAG_REPLACE_IF_EXISTS | _FILE_RENAME_FLAG_POSIX_SEMANTICS,
            None, units * 2, name)
        handle = _create_file(source, _DELETE | _SYNCHRONIZE,
                              _FILE_SHARE_READ | _FILE_SHARE_WRITE | _FILE_SHARE_DELETE)
        if handle is None:
            return False
        try:
            return bool(kernel32.SetFileInformationByHandle(
                handle, _FILE_RENAME_INFO_EX, ctypes.byref(info), ctypes.sizeof(info)))
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, ValueError, TypeError):
        logger.debug("POSIX-semantics replace failed: %s", target, exc_info=True)
        return False


def decode_thread_count(count):
    """Threads for ``count`` independent inner arrays: cores and cap bound it."""
    return max(1, min(int(count), MAX_DECODE_THREADS, os.cpu_count() or 1))


def _remove_directory(path, parent):
    try:
        # Only this newly created directory may be removed, never its root.
        if path.resolve().parent != parent.resolve():
            raise RuntimeError("Project read cache escaped its parent")
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except Exception:
        logger.warning("Could not remove project read cache: %s", path, exc_info=True)


class ProjectLoadCancelled(Exception):
    """The caller cancelled a project read; never treat it as an absent cache."""


class _Directory:
    def __init__(self, parent):
        self.parent = Path(parent).absolute()
        self.parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="p", dir=self.parent))
        self.counter = 0
        # Normal view lifetime and interpreter shutdown both release this
        # private folder. Mapping finalizers are registered later, so they run
        # first at shutdown, including when a closed Qt window is still held.
        self._cleanup = weakref.finalize(self, _remove_directory, self.path, self.parent)

    def next_path(self, suffix=".npy"):
        self.counter += 1
        return self.path / (f"a{self.counter:05d}" + suffix)

class _ArrayOwner:
    def __init__(self, mapping, directory):
        self.mapping = mapping
        self.directory = directory
        self.__array_interface__ = dict(mapping.__array_interface__)
        self._cleanup = weakref.finalize(self, mapping._mmap.close)


class _MappedNpz:
    """NPZ-like access to one member's arrays.

    ``paths`` are private NPY files (writable mappings); ``layouts`` are arrays
    mapped read-only from the project file through ``handle``, which stays
    open only while the member is in use. ``names`` keeps the archive order.
    """

    def __init__(self, paths, directory, layouts=None, handle=None, names=None):
        self.paths = paths
        self.layouts = layouts or {}
        self.handle = handle
        names = list(paths) + list(self.layouts) if names is None else names
        self.names = names
        self.files = [name[:-4] if name.endswith(".npy") else name for name in names]
        self.directory = directory
        self.loaded = {}

    def __contains__(self, key):
        return key in self.files or key in self.names

    def __getitem__(self, key):
        name = key if key in self.paths or key in self.layouts else key + ".npy"
        if name not in self.paths and name not in self.layouts:
            raise KeyError(key)
        if name not in self.loaded:
            if name in self.layouts:
                offset, dtype, shape, fortran, _start = self.layouts[name]
                mapping = np.memmap(self.handle, dtype=dtype, mode="r", offset=offset,
                                    shape=shape, order="F" if fortran else "C")
                self.loaded[name] = np.asarray(_ArrayOwner(mapping, None))
            else:
                mapping = np.load(self.paths[name], mmap_mode="r+", allow_pickle=False)
                self.loaded[name] = np.asarray(_ArrayOwner(mapping, self.directory))
        return self.loaded[name]

    def close(self):
        self.loaded.clear()
        self.directory = None
        self.handle = None


class _FileWindow(io.RawIOBase):
    """A stored outer member as a seekable read-only file for a nested ZipFile.

    Each thread opens its own window, so no handle or position is shared.
    """

    def __init__(self, filename, start, size):
        super().__init__()
        self._file = None
        self._start = start
        self._size = size
        self._pos = 0
        self._file = open(filename, "rb")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise OSError(errno.EINVAL, "Invalid argument")
        self._pos = target
        return target

    def read(self, size=-1):
        remaining = max(0, self._size - self._pos)
        if size is None or size < 0 or size > remaining:
            size = remaining
        if size == 0:
            return b""
        self._file.seek(self._start + self._pos)
        data = self._file.read(size)
        self._pos += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if not self.closed and self._file is not None:
            self._file.close()
        super().close()


def _is_plain_stored(info):
    return (info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 0x1
            and info.compress_size == info.file_size)


def _member_data_start(handle, base, info):
    """Absolute offset of a member's bytes; its archive starts at ``base``."""
    handle.seek(base + info.header_offset)
    header = handle.read(zipfile.sizeFileHeader)
    if (len(header) != zipfile.sizeFileHeader
            or header[:4] != zipfile.stringFileHeader):
        raise zipfile.BadZipFile("Bad magic number for file header")
    fields = struct.unpack(zipfile.structFileHeader, header)
    # Local header fields: 3 general-purpose flags, 10 name length,
    # 11 extra length (the ZIP format, as read by ZipFile.open).
    name = handle.read(fields[10])
    encoding = "utf-8" if fields[3] & 0x800 else "cp437"
    if name.decode(encoding) != info.orig_filename:
        raise zipfile.BadZipFile("File name in directory and header differ")
    return base + info.header_offset + zipfile.sizeFileHeader + fields[10] + fields[11]


def _stored_member_span(filename, info):
    """Return (offset, size) of an uncompressed member's bytes, else None."""
    if filename is None or not _is_plain_stored(info):
        return None
    with open(filename, "rb") as handle:
        start = _member_data_start(handle, 0, info)
    return start, info.file_size


def _in_place_layout(handle, span, entry):
    """(offset, dtype, shape, fortran, start) of a stored NPY entry to map, else None.

    ``span`` is the (start, size) of the enclosing stored NPZ member in the
    project file; ``start`` is where the entry's NPY bytes (the extent of its
    CRC-32) begin and ``offset`` where its array data begin. Anything unusual
    (a header NumPy would reject, an object dtype, a size mismatch, an empty
    or misaligned array) returns None so the ordinary copy route handles that
    entry with NumPy's own checks.
    """
    try:
        if not _is_plain_stored(entry) or not entry.filename.endswith(".npy"):
            return None
        span_start, span_size = span
        start = _member_data_start(handle, span_start, entry)
        if start + entry.file_size > span_start + span_size:
            return None
        handle.seek(start)
        head = io.BytesIO(handle.read(min(entry.file_size, _NPY_HEADER_READ_BYTES)))
        version = np.lib.format.read_magic(head)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(head)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(head)
        else:
            return None
        offset = start + head.tell()
        count = math.prod(shape)
        if (dtype.hasobject or count == 0
                or offset - start + count * dtype.itemsize != entry.file_size
                or offset % max(1, dtype.alignment)):
            return None
        return offset, dtype, tuple(shape), bool(fortran), start
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, UnicodeDecodeError):
        return None


@contextmanager
def _nested_archive(source):
    """Open the inner NPZ from a private copy (Path) or a (file, start, size) span."""
    if isinstance(source, Path):
        with zipfile.ZipFile(source, "r") as nested:
            yield nested
        return
    filename, start, size = source
    with _FileWindow(filename, start, size) as window, \
            zipfile.ZipFile(window, "r") as nested:
        yield nested


def _close_files(files):
    while files:
        try:
            files.pop().close()
        except OSError:
            pass


class StoredArrayCheck:
    """CRC-32 check of the arrays a load mapped in place, run after opening.

    A ZIP reader checks a member's CRC-32 as it reads the member to the end.
    Arrays mapped from the project file are never read that way, which is what
    makes opening fast. ``start`` reads each mapped NPY member once on a
    background thread and compares its CRC-32 with the archive's record. It
    reads through duplicates of the mapping handles: the very file the arrays
    map, even after a save has replaced the project under its name, shared for
    reading and deletion, so such a save still succeeds meanwhile.

    It reads at most ``MAX_BYTES_PER_SECOND`` so that it leaves the computer
    to the display, which prepares frames at the same time after opening, and
    ``pause`` holds it before its next block (time paused does not count).
    Afterwards ``mismatched`` lists the arrays ("<member>/<entry>") whose bytes
    differ, and ``error`` holds the exception (an OSError, say) that ended the
    check early.
    ``close`` stops the thread at its next block, waiting at most ``timeout``
    seconds for it, and every handle is released once it ends; dropping a check
    that never started releases them too.
    """

    # A block fits in a core's cache, so zlib reads what the copy just wrote.
    BLOCK_BYTES = COPY_BLOCK_BYTES
    MAX_BYTES_PER_SECOND = 400 * 1024 ** 2

    def __init__(self, filename):
        self.filename = str(filename)
        self.mismatched = []
        self.error = None
        self.checked_bytes = 0
        self.wall_seconds = None
        self.cpu_seconds = None
        self._groups = []
        self._files = []
        self._stop = threading.Event()
        self._go = threading.Event()
        self._go.set()
        self._finished = threading.Event()
        self._thread = None
        self._release = weakref.finalize(self, _close_files, self._files)

    @property
    def names(self):
        return [entry[0] for _file, entries in self._groups for entry in entries]

    @property
    def entries(self):
        return sum(len(entries) for _file, entries in self._groups)

    @property
    def total_bytes(self):
        return sum(entry[2] for _file, entries in self._groups for entry in entries)

    @property
    def stopped(self):
        return self._stop.is_set()

    def add(self, handle, entries):
        """Check ``entries`` ((name, start, size, CRC-32), ...) of ``handle``'s file."""
        descriptor = os.dup(handle.fileno())
        try:
            file = os.fdopen(descriptor, "rb", buffering=0)
        except BaseException:
            os.close(descriptor)
            raise
        self._files.append(file)
        self._groups.append((file, list(entries)))

    def start(self):
        """Begin on a daemon thread; at most once and never after ``close``."""
        if self._thread is None and not self._stop.is_set():
            self._thread = threading.Thread(
                target=self._run, name="project-crc-check", daemon=True)
            self._thread.start()

    def done(self):
        return self._finished.is_set()

    def pause(self, paused=True):
        """Hold the thread before its next block, or let it go on (False)."""
        if paused and not self._stop.is_set():
            self._go.clear()
        else:
            self._go.set()

    def _run(self):
        wall, cpu = time.monotonic(), time.thread_time()
        view = memoryview(bytearray(self.BLOCK_BYTES))
        paused = 0.0
        try:
            for file, entries in self._groups:
                for name, start, size, expected in entries:
                    file.seek(start)
                    crc, left = 0, size
                    while left and not self._stop.is_set():
                        if not self._go.is_set():
                            held = time.monotonic()
                            self._go.wait()
                            paused += time.monotonic() - held
                            continue
                        count = file.readinto(view[:min(left, len(view))])
                        if not count:
                            break
                        # zlib and the read both release the GIL for a block.
                        crc = zlib.crc32(view[:count], crc)
                        left -= count
                        self.checked_bytes += count
                        ahead = (self.checked_bytes / self.MAX_BYTES_PER_SECOND
                                 - (time.monotonic() - wall - paused))
                        if ahead > 0:
                            self._stop.wait(ahead)
                    if self._stop.is_set():
                        return
                    if left or crc != expected:
                        self.mismatched.append(name)
        except Exception as exc:   # reported as "could not check", never as checked
            self.error = exc
        finally:
            _close_files(self._files)
            self.wall_seconds = time.monotonic() - wall
            self.cpu_seconds = time.thread_time() - cpu
            self._finished.set()

    def close(self, timeout=0.0):
        """Stop and release the handles; True once no thread holds them."""
        self._stop.set()
        self._go.set()
        thread = self._thread
        if thread is None:
            _close_files(self._files)
            self._finished.set()
            return True
        thread.join(timeout)
        return not thread.is_alive()


class _CopyJob:
    """One outer member copied to a private file; ``done`` only grows."""

    def __init__(self, member, size, path):
        self.member = member
        self.size = size
        self.path = path
        self.done = 0
        self.error = None
        self.skip = False
        self.finished = threading.Event()


class _Prefetch:
    """Copy planned outer members in request order on one helper thread.

    The thread opens its own archive handle and deletes any file it did not
    complete; the owner removes the completed ones after ``join``. A skipped
    job ends at its next block, ``stop`` ends everything.
    """

    def __init__(self, filename):
        self.filename = filename
        self.jobs = []
        self._condition = threading.Condition()
        self._stopped = False
        self._failure = None
        self._thread = None

    def submit(self, job):
        with self._condition:
            if self._stopped or self._failure is not None:
                job.error = self._failure or ProjectLoadCancelled(
                    "Project loading was cancelled")
                job.finished.set()
                return
            self.jobs.append(job)
            self._condition.notify()
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="project-prefetch", daemon=True)
                self._thread.start()

    def _next(self, index):
        with self._condition:
            while index >= len(self.jobs) and not self._stopped:
                self._condition.wait()
            return None if self._stopped else self.jobs[index]

    def _run(self):
        index = 0
        try:
            with zipfile.ZipFile(self.filename, "r") as archive:
                while (job := self._next(index)) is not None:
                    index += 1
                    self._copy(archive, job)
        except BaseException as exc:
            with self._condition:
                self._failure = exc
        finally:
            # Nothing waits forever: jobs this thread never reached end too.
            with self._condition:
                pending = self.jobs[index:]
                failure = self._failure
            for job in pending:
                job.error = failure or ProjectLoadCancelled(
                    "Project loading was cancelled")
                job.finished.set()

    def _copy(self, archive, job):
        complete = False
        try:
            if not (job.skip or self._stopped):
                with archive.open(job.member) as reader, job.path.open("xb") as writer:
                    while not (job.skip or self._stopped):
                        block = reader.read(COPY_BLOCK_BYTES)
                        if not block:
                            complete = True
                            break
                        writer.write(block)
                        job.done += len(block)
                if complete and job.done != job.size:
                    complete = False
                    raise ValueError(_LENGTH_MISMATCH)
        except BaseException as exc:
            job.error = exc
        finally:
            if not complete:
                job.path.unlink(missing_ok=True)
                if job.error is None:
                    job.error = ProjectLoadCancelled("Project loading was cancelled")
            job.finished.set()

    def stop(self):
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def join(self):
        if self._thread is not None:
            self._thread.join()


class _InflateWorkers:
    """Inflate the independent inner arrays to private NPY files at once.

    Workers pull entries largest first, each through its own archive handle,
    and add written bytes to ``done``. The first failure stops the others at
    their next block and is raised again by the owner thread.
    """

    def __init__(self, source, entries, targets, count):
        self.source = source
        self.order = sorted(range(len(entries)),
                            key=lambda index: entries[index].file_size, reverse=True)
        self.entries = entries
        self.targets = targets
        self.count = count
        self.done = 0
        self.error = None
        self._lock = threading.Lock()
        self._next = 0
        self._active = 0
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._threads = []

    def start(self):
        self._active = self.count
        for _ in range(self.count):
            thread = threading.Thread(target=self._run, name="project-inflate", daemon=True)
            thread.start()
            self._threads.append(thread)

    def _take(self):
        with self._lock:
            if self._stop.is_set() or self._next >= len(self.order):
                return None
            index = self.order[self._next]
            self._next += 1
            return index

    def _run(self):
        try:
            with _nested_archive(self.source) as nested:
                while (index := self._take()) is not None:
                    self._inflate(nested, self.entries[index], self.targets[index])
        except BaseException as exc:
            with self._lock:
                if self.error is None:
                    self.error = exc
            self._stop.set()
        finally:
            with self._lock:
                self._active -= 1
                last = self._active == 0
            if last:
                self._finished.set()

    def _inflate(self, nested, entry, path):
        copied = 0
        with nested.open(entry) as reader, path.open("xb") as writer:
            while not self._stop.is_set():
                block = reader.read(COPY_BLOCK_BYTES)
                if not block:
                    break
                writer.write(block)
                copied += len(block)
                with self._lock:
                    self.done += len(block)
        if not self._stop.is_set() and copied != entry.file_size:
            raise ValueError(_LENGTH_MISMATCH)

    def wait(self, timeout):
        return self._finished.wait(timeout)

    def stop(self):
        self._stop.set()

    def join(self):
        for thread in self._threads:
            thread.join()


class ProjectReadStorage:
    """One load's storage and genuine per-stage progress/cancellation checks.

    ``progress(done, total, stage)`` reports bytes copied or frames processed.
    Stages are internal identifiers (``read:<member>``, ``decode:<member>``,
    ``displacements``, ``cast``, ``restore:<member>``), not translated UI text.
    The GUI must identify the stage if it displays a percentage: its denominator
    is that stage's actual work, not an invented total duration estimate.
    ``read:<member>`` is only reported for members that need a private copy,
    and ``decode:<member>`` only counts the inner arrays that are inflated or
    copied, not those mapped in place from the project file.
    With ``deferred_check`` the arrays mapped in place are collected into a
    ``StoredArrayCheck`` that ``take_stored_array_check`` hands over; one not
    taken is released at ``close``.
    """

    def __init__(self, archive, *, progress=None, is_cancelled=None, cache_root=None,
                 threads=None, deferred_check=False):
        self.progress = progress
        self.is_cancelled = is_cancelled
        self.cache_root = Path(cache_root) if cache_root is not None else DEFAULT_CACHE_ROOT
        self.threads = threads
        self.stored_array_check = (StoredArrayCheck(archive.filename)
                                   if deferred_check and archive.filename else None)
        self.directory = None
        self._last_report = None
        self._last_time = 0.0
        self._planned = []
        self._requested = set()
        self._jobs = {}
        self._prefetch = None
        threshold = LARGE_PROJECT_BYTES
        try:
            import psutil
            threshold = min(threshold, max(16 * 1024 ** 2,
                            int(psutil.virtual_memory().available) // 8))
        except (ImportError, OSError):
            pass
        total = sum(info.file_size for info in archive.infolist()
                    if info.filename.endswith(".npz"))
        self.threshold = threshold
        self.mapped = total >= threshold
        self.check()

    def check(self):
        if self.is_cancelled is not None and self.is_cancelled():
            raise ProjectLoadCancelled("Project loading was cancelled")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def report(self, done, total, stage):
        self.check()
        now = time.monotonic()
        token = (stage, int(total))
        if (self.progress is not None and (token != self._last_report
                or done == 0 or done == total or now - self._last_time >= 0.1)):
            self.progress(int(done), int(total), stage)
            self._last_report, self._last_time = token, now
            self.check()

    def _directory(self):
        if self.directory is None:
            self.directory = _Directory(self.cache_root)
        return self.directory

    def _thread_count(self, count):
        if self.threads is not None:
            return max(1, min(int(count), int(self.threads)))
        return decode_thread_count(count)

    def prefetch(self, archive, members):
        """Declare the members ``npz`` will request, in order, to copy them early.

        Only members that need a private copy are copied, on one helper thread
        and in this order, while earlier members are decoded. A declared member
        that is never requested is released when a later one is requested or
        at close. Requests outside the plan are served as before.
        """
        for member in members:
            if member not in self._planned:
                self._planned.append(member)
        if self.mapped:
            self._start_planned(archive)

    def _start_planned(self, archive):
        if not PREFETCH_OUTER_MEMBERS or archive.filename is None:
            return
        for member in self._planned:
            if member in self._jobs or member in self._requested:
                continue
            info = archive.getinfo(member)
            if (DECODE_STORED_IN_PLACE and info.compress_type == zipfile.ZIP_STORED
                    and not info.flag_bits & 0x1
                    and info.compress_size == info.file_size):
                continue
            job = _CopyJob(member, info.file_size, self._directory().next_path(".npz"))
            self._jobs[member] = job
            if self._prefetch is None:
                self._prefetch = _Prefetch(archive.filename)
            self._prefetch.submit(job)

    def _claim(self, member):
        """Take this member's copy job; earlier planned, unrequested ones are dropped."""
        if member in self._planned:
            for earlier in self._planned[:self._planned.index(member)]:
                job = self._jobs.pop(earlier, None)
                if job is not None:
                    job.skip = True
                    if job.finished.is_set():
                        job.path.unlink(missing_ok=True)
        self._requested.add(member)
        job = self._jobs.pop(member, None)
        return None if job is None or job.skip else job

    def _await(self, job, stage):
        self.report(0, job.size, stage)
        while not job.finished.wait(WAIT_SECONDS):
            self.report(min(job.done, job.size), job.size, stage)
        if job.error is not None:
            raise job.error
        self.report(job.size, job.size, stage)

    def _copy(self, reader, path, total, stage, *, offset=0, stage_total=None):
        copied = 0
        with path.open("xb") as writer:
            while True:
                self.check()
                block = reader.read(COPY_BLOCK_BYTES)
                if not block:
                    break
                writer.write(block)
                copied += len(block)
                self.report(offset + copied, total if stage_total is None else stage_total, stage)
        if copied != total:
            raise ValueError(_LENGTH_MISMATCH)

    def _decode(self, source, stage, directory, entries):
        """Inflate each given inner entry to its own NPY file; return name -> path."""
        if not entries:
            return {}
        total = sum(entry.file_size for entry in entries)
        self.report(0, total, stage)
        targets = [directory.next_path() for _ in entries]
        workers = _InflateWorkers(source, entries, targets,
                                  self._thread_count(len(entries)))
        try:
            workers.start()
            while not workers.wait(WAIT_SECONDS):
                self.report(min(workers.done, total), total, stage)
            if workers.error is not None:
                raise workers.error
            self.report(total, total, stage)
        except BaseException:
            workers.stop()
            workers.join()
            for path in targets:
                path.unlink(missing_ok=True)
            raise
        finally:
            workers.join()
        return {entry.filename: path for entry, path in zip(entries, targets)}

    @contextmanager
    def npz(self, archive, member):
        self.check()
        self._requested.add(member)
        if not self.mapped:
            size = archive.getinfo(member).file_size
            self.report(0, size, "read:" + member)
            payload = archive.read(member)
            self.report(size, size, "read:" + member)
            # Old np.savez_compressed projects can have tiny NPZ members but
            # large NPY arrays (for example a zero-displacement series). Inspect
            # their central directory before inflating any numeric array.
            with zipfile.ZipFile(io.BytesIO(payload), "r") as nested:
                expanded = sum(info.file_size for info in nested.infolist())
            if expanded < self.threshold:
                with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
                    yield arrays
                return
            self.mapped = True
            del payload
            self._start_planned(archive)
        directory = self._directory()
        job = self._claim(member)
        temporary = None
        arrays = None
        handle = None
        try:
            if job is not None:
                temporary = job.path
                self._await(job, "read:" + member)
                source = temporary
            else:
                info = archive.getinfo(member)
                span = (_stored_member_span(archive.filename, info)
                        if DECODE_STORED_IN_PLACE else None)
                if span is not None:
                    source = (archive.filename, *span)
                else:
                    temporary = directory.next_path(".npz")
                    size = info.file_size
                    self.report(0, size, "read:" + member)
                    with archive.open(member) as reader:
                        self._copy(reader, temporary, size, "read:" + member)
                    source = temporary
            with _nested_archive(source) as nested:
                entries = [entry for entry in nested.infolist() if not entry.is_dir()]
            layouts = {}
            if (MAP_STORED_IN_PLACE and not isinstance(source, Path)
                    and any(_is_plain_stored(entry) for entry in entries)):
                handle = _open_for_mapping(archive.filename)
                if handle is not None:
                    checks = []
                    for entry in entries:
                        layout = _in_place_layout(handle, source[1:], entry)
                        if layout is not None:
                            layouts[entry.filename] = layout
                            checks.append((f"{member}/{entry.filename}", layout[4],
                                           entry.file_size, entry.CRC))
                    if not layouts:
                        handle.close()
                        handle = None
                    elif self.stored_array_check is not None:
                        self.stored_array_check.add(handle, checks)
            self.check()
            paths = self._decode(source, "decode:" + member, directory,
                                 [entry for entry in entries if entry.filename not in layouts])
            if temporary is not None:
                # No nested ZIP handle survives removal on Windows.
                temporary.unlink()
            arrays = _MappedNpz(paths, directory, layouts, handle,
                                [entry.filename for entry in entries])
            yield arrays
        finally:
            if arrays is not None:
                arrays.close()
            if handle is not None:
                # Mapped arrays hold their own handles; this one is released.
                handle.close()
            if temporary is not None and (job is None or job.finished.is_set()):
                temporary.unlink(missing_ok=True)

    def allocate(self, shape, dtype):
        directory = self._directory()
        mapping = np.lib.format.open_memmap(directory.next_path(), mode="w+",
                                           dtype=dtype, shape=shape)
        return np.asarray(_ArrayOwner(mapping, directory))

    def cast(self, array, dtype, *, copy=True):
        source = np.asarray(array)
        if not self.mapped:
            return source.astype(dtype, copy=copy)
        if source.dtype == np.dtype(dtype):
            return source
        target = self.allocate(source.shape, dtype)
        count = source.shape[0] if source.ndim else 1
        self.report(0, count, "cast")
        for index in range(count):
            self.check()
            if source.ndim:
                np.copyto(target[index:index + 1], source[index:index + 1],
                          casting="unsafe")
            else:
                target[...] = source
            self.report(index + 1, count, "cast")
        return target

    def uint32_range_valid(self, array):
        """Check provenance one frame at a time without a series-sized mask."""
        for frame in array if array.ndim else (array,):
            self.check()
            if np.any(frame < 0) or np.any(frame > np.iinfo(np.uint32).max):
                return False
        return True

    def displacements(self, u, v):
        """Return a mapped interleaved series, or None for the original RAM route."""
        if not self.mapped:
            return None
        if u.shape != v.shape:
            raise ValueError("Displacement components have different shapes")
        self.report(0, len(u), "displacements")
        result = self.allocate((*u.shape, 2), np.result_type(u.dtype, v.dtype))
        for index in range(len(u)):
            self.check()
            result[index, ..., 0] = u[index]
            result[index, ..., 1] = v[index]
            self.report(index + 1, len(u), "displacements")
        return result

    def take_stored_array_check(self):
        """Hand over the deferred check of the arrays mapped in place, or None."""
        check, self.stored_array_check = self.stored_array_check, None
        if check is not None and not check.entries:
            check.close()
            return None
        return check

    def close(self):
        check, self.stored_array_check = self.stored_array_check, None
        if check is not None:
            check.close()
        prefetch, self._prefetch = self._prefetch, None
        self._jobs.clear()
        if prefetch is not None:
            # Helper handles must be closed before any private file is removed.
            prefetch.stop()
            prefetch.join()
            for job in prefetch.jobs:
                job.path.unlink(missing_ok=True)
        self.directory = None
