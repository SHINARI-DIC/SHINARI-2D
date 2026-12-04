"""Disposable display-only frame storage owned by one background worker.

The single file is deliberately not memory mapped: preparing a long series
must not add its entire backing store to this process's resident mappings.
Read frames own their NumPy storage and remain usable after the store closes.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import numpy as np


class BackgroundFrameStore:
    """Write-once uint8 frame slots, valid only for the current loader session."""

    def __init__(self, root, total):
        self.root = Path(root).resolve()
        self.total = int(total)
        if self.total < 1:
            raise ValueError("A display store needs at least one frame")
        self._ready = bytearray(self.total)
        # Source indices are independent of their physical slots: the first
        # requested frame is often the last one. Extending a file to that
        # source offset can synchronously zero-fill gigabytes on Windows and
        # block every subsequent foreground decode on this worker.
        self._offsets = np.full(self.total, -1, dtype=np.int64)
        self.prepared_count = 0
        self.byte_size = 0
        self.shape = None
        self._frame_bytes = 0
        self._file = None
        self._closed = False
        self._created_directory = False
        self.directory = self.root / uuid.uuid4().hex[:16]
        self.path = self.directory / "f.dat"

    def _check_index(self, index):
        if self._closed:
            raise RuntimeError("The display store is closed")
        index = int(index)
        if not 0 <= index < self.total:
            raise IndexError(index)
        return index

    def has(self, index):
        return bool(self._ready[self._check_index(index)])

    def next_unprepared(self, start=0):
        if self._closed:
            raise RuntimeError("The display store is closed")
        try:
            return self._ready.index(0, max(0, int(start)))
        except ValueError:
            return None

    def _open_for(self, frame):
        self.shape = frame.shape
        self._frame_bytes = int(frame.nbytes)
        self.byte_size = self.total * self._frame_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        reserve = min(64 * 1024 ** 2, max(1024 ** 2, self.byte_size // 100))
        if shutil.disk_usage(self.root).free < self.byte_size + reserve:
            raise OSError("Insufficient free space for the display background cache")
        self.directory.mkdir()
        self._created_directory = True
        try:
            self._file = self.path.open("w+b", buffering=0)
        except BaseException:
            self.close()
            raise

    def write(self, index, frame):
        """Commit a slot only after a complete write; repeated writes are no-ops."""
        index = self._check_index(index)
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim not in (2, 3) or not frame.size:
            raise ValueError("Display background cache requires nonempty uint8 images")
        if self.shape is not None and frame.shape != self.shape:
            raise ValueError("Display background frame dimensions changed")
        if self._ready[index]:
            return False
        if self._file is None:
            self._open_for(frame)
        payload = memoryview(np.ascontiguousarray(frame)).cast("B")
        # Append committed frames densely. An incomplete write is not given
        # a source index, and its slot is overwritten by the next attempt.
        slot_offset = self.prepared_count * self._frame_bytes
        self._file.seek(slot_offset)
        offset = 0
        while offset < self._frame_bytes:
            written = self._file.write(payload[offset:])
            if not written:
                raise OSError("Incomplete display background cache write")
            offset += written
        self._offsets[index] = slot_offset
        self._ready[index] = 1
        self.prepared_count += 1
        return True

    def read(self, index):
        index = self._check_index(index)
        if not self._ready[index]:
            raise ValueError("The selected display background is not prepared")
        frame = np.empty(self.shape, dtype=np.uint8)
        payload = memoryview(frame).cast("B")
        self._file.seek(int(self._offsets[index]))
        offset = 0
        while offset < self._frame_bytes:
            count = self._file.readinto(payload[offset:])
            if not count:
                raise OSError("Incomplete display background cache read")
            offset += count
        return frame

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
        self._closed = True
        # Delete only this instance's own file and empty directory; never scan
        # or recursively remove neighbouring sessions or existing user files.
        if self.directory.parent != self.root or self.path.parent != self.directory:
            raise RuntimeError("Invalid display cache cleanup path")
        if self._created_directory:
            self.path.unlink(missing_ok=True)
            if self.directory.exists():
                self.directory.rmdir()
