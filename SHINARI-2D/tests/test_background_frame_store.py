"""Owned-file display proxy pixels, bounds, partial IO, and cleanup."""
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from src.gui.background_frame_store import BackgroundFrameStore


@pytest.mark.parametrize("channels", [None, 3, 4])
def test_disk_frames_are_exact_owned_arrays_and_survive_close(tmp_path, channels):
    shape = (8, 10) if channels is None else (8, 10, channels)
    frames = [np.arange(np.prod(shape), dtype=np.uint8).reshape(shape) + i for i in range(4)]
    store = BackgroundFrameStore(tmp_path, len(frames))
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("keep")
    try:
        for index in [3, 0, 2, 1]:
            assert store.write(index, frames[index])
            assert store.has(index)
            assert store.prepared_count == sum(store.has(i) for i in range(4))
            assert store.path.stat().st_size == store.prepared_count * frames[index].nbytes
        assert store.next_unprepared() is None
        assert store.path.stat().st_size == sum(f.nbytes for f in frames)
        for index, expected in enumerate(frames):
            assert store.read(index).tobytes() == expected.tobytes()
        loaded = store.read(2)
        assert loaded.flags.owndata
        assert loaded.tobytes() == frames[2].tobytes()
        loaded[0, 0] = 0
        assert store.read(2).tobytes() == frames[2].tobytes()
        assert not store.write(2, frames[2] + 1)  # Session slots are write-once.
        assert store.prepared_count == 4
        loaded = store.read(2)
    finally:
        store.close()
    assert loaded.tobytes() == frames[2].tobytes()
    assert not store.path.exists() and not store.directory.exists()
    assert unrelated.read_text() == "keep"
    store.close()


def test_unprepared_bounds_shape_and_type_do_not_publish(tmp_path):
    store = BackgroundFrameStore(tmp_path, 3)
    try:
        assert store.next_unprepared() == 0
        with pytest.raises(ValueError, match="not prepared"):
            store.read(0)
        for index in (-1, 3):
            with pytest.raises(IndexError):
                store.write(index, np.zeros((4, 4), np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            store.write(0, np.zeros((4, 4), np.uint16))
        store.write(0, np.zeros((4, 4), np.uint8))
        with pytest.raises(ValueError, match="dimensions"):
            store.write(1, np.zeros((8, 4), np.uint8))
        assert store.prepared_count == 1 and not store.has(1)
        assert store.next_unprepared() == 1
    finally:
        store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.read(0)


def test_insufficient_disk_space_creates_no_session_file(tmp_path, monkeypatch):
    monkeypatch.setattr("src.gui.background_frame_store.shutil.disk_usage",
                        lambda _path: SimpleNamespace(free=0))
    store = BackgroundFrameStore(tmp_path, 3)
    try:
        with pytest.raises(OSError, match="free space"):
            store.write(0, np.zeros((4, 4), np.uint8))
        assert store.prepared_count == 0
        assert not store.directory.exists()
    finally:
        store.close()


class _PartialWriter:
    def __init__(self, stream, *, fail):
        self.stream, self.fail, self.calls = stream, fail, 0

    def __getattr__(self, key):
        return getattr(self.stream, key)

    def write(self, payload):
        self.calls += 1
        if self.fail and self.calls == 2:
            raise OSError("injected partial write")
        return self.stream.write(payload[:max(1, len(payload) // 2)])


@pytest.mark.parametrize("fail", [False, True])
def test_partial_writes_mark_ready_only_after_all_bytes(tmp_path, fail):
    store = BackgroundFrameStore(tmp_path, 2)
    frame = np.arange(64, dtype=np.uint8).reshape(8, 8)
    try:
        store.write(0, frame)
        store._file = _PartialWriter(store._file, fail=fail)
        if fail:
            with pytest.raises(OSError, match="partial write"):
                store.write(1, frame)
            assert not store.has(1) and store.prepared_count == 1
        else:
            store.write(1, frame)
            assert store.has(1) and store.read(1).tobytes() == frame.tobytes()
    finally:
        store.close()
    assert not store.directory.exists()


def test_truncated_read_fails_instead_of_returning_uninitialized_pixels(tmp_path):
    store = BackgroundFrameStore(tmp_path, 2)
    try:
        store.write(1, np.zeros((8, 8), np.uint8))
        store._file.truncate(63)
        with pytest.raises(OSError, match="Incomplete"):
            store.read(1)
    finally:
        store.close()


def test_first_request_for_last_frame_writes_only_one_frame(tmp_path):
    # A normal 3,001-frame background must not allocate/zero-fill the complete
    # series before the first foreground seek can finish.
    store = BackgroundFrameStore(tmp_path, 3001)
    frame = np.arange(80, dtype=np.uint8).reshape(8, 10)
    try:
        store.write(3000, frame)
        assert store.byte_size == 3001 * frame.nbytes  # Full-series space budget.
        assert store.path.stat().st_size == frame.nbytes
        assert store.next_unprepared() == 0
        assert store.read(3000).tobytes() == frame.tobytes()
        store.write(0, frame + 1)
        assert store.path.stat().st_size == 2 * frame.nbytes
        assert store.read(0).tobytes() == (frame + 1).tobytes()
        assert store.read(3000).tobytes() == frame.tobytes()
    finally:
        store.close()


def test_incomplete_append_does_not_claim_or_corrupt_another_frame(tmp_path):
    store = BackgroundFrameStore(tmp_path, 3)
    frame = np.arange(64, dtype=np.uint8).reshape(8, 8)
    try:
        store.write(2, frame)
        stream = store._file
        store._file = _PartialWriter(stream, fail=True)
        with pytest.raises(OSError, match="partial write"):
            store.write(0, frame + 1)
        assert not store.has(0) and store.prepared_count == 1
        store._file = stream
        store.write(1, frame + 2)
        assert store.path.stat().st_size == 2 * frame.nbytes
        store.write(0, frame + 1)
        assert store.path.stat().st_size == 3 * frame.nbytes
        for index, expected in [(2, frame), (0, frame + 1), (1, frame + 2)]:
            assert store.read(index).tobytes() == expected.tobytes()
    finally:
        store.close()


def test_session_path_is_bounded_with_a_hundred_unit_root(tmp_path_factory):
    # Use the chosen short test workspace, also when tests are imported from
    # Portable. Never create synthetic paths inside the installed product.
    parent = tmp_path_factory.getbasetemp().parent / ("bpx_" + uuid.uuid4().hex[:6])
    if 100 - len(str(parent)) - 1 < 1:
        pytest.skip("the product folder path leaves no room for a 100-unit root")
    root = parent / ("r" * (100 - len(str(parent)) - 1))
    assert len(str(root).encode("utf-16-le")) // 2 == 100
    store = BackgroundFrameStore(root, 1)
    try:
        store.write(0, np.zeros((2, 2), np.uint8))
        relative = str(store.path.relative_to(root))
        assert len(relative.encode("utf-16-le")) // 2 <= 120
        assert len(str(store.path).encode("utf-16-le")) // 2 <= 220
    finally:
        store.close()
        if root.exists():
            root.rmdir()
        if parent.exists():
            parent.rmdir()


def test_existing_session_directory_is_not_deleted_on_creation_collision(tmp_path):
    store = BackgroundFrameStore(tmp_path, 1)
    store.directory.mkdir()
    store.path.write_bytes(b"unrelated")
    with pytest.raises(FileExistsError):
        store.write(0, np.zeros((2, 2), np.uint8))
    store.close()
    assert store.path.read_bytes() == b"unrelated"
