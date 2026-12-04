"""Keep video pixels and selected frame indices unchanged while reusing reads."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.io_handler import ImageLoader


class _Capture:
    def __init__(self, *, count=20, shape=(4, 6, 3), offset=0,
                 reliable_position=True, fail_sequential_at=None):
        self.count = count
        self.shape = shape
        self.offset = offset
        self.reliable_position = reliable_position
        self.fail_sequential_at = fail_sequential_at
        self.position = 0
        self.seeks = []
        self.reads = 0
        self.count_reads = 0
        self.released = False
        self.just_seeked = False

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            self.count_reads += 1
            return self.count
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self.position if self.reliable_position else 0
        return 0

    def set(self, prop, value):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.position = int(value)
        self.seeks.append(self.position)
        self.just_seeked = True
        return True

    def read(self):
        self.reads += 1
        if self.position == self.fail_sequential_at and not self.just_seeked:
            self.fail_sequential_at = None
            return False, None
        self.just_seeked = False
        if self.position >= self.count:
            return False, None
        value = self.offset + self.position
        self.position += 1
        return True, np.full(self.shape, value, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def video_factory(tmp_path, monkeypatch):
    path = tmp_path / "clip.avi"
    path.write_bytes(b"input")
    options = {}
    captures = []

    def create(_path):
        cap = _Capture(**options)
        captures.append(cap)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", create)
    loader = ImageLoader(str(path))
    yield loader, options, captures, path
    loader.close()


def test_count_and_sequential_reads_reuse_one_capture(video_factory):
    loader, _options, caps, _path = video_factory
    assert loader.total_frames() == 20
    assert loader.total_frames() == 20
    for index in range(6):
        assert np.all(loader.get_frame(index) == index)
    assert len(caps) == 1
    assert caps[0].count_reads == 1
    assert caps[0].seeks == [0]
    assert caps[0].reads == 6


def test_recent_frame_storage_never_aliases_returned_arrays(video_factory):
    loader, _options, caps, _path = video_factory
    first = loader.get_frame(4)
    first[:] = 251
    repeated = loader.get_frame(4)
    assert np.all(repeated == 4)
    repeated[:] = 252
    assert np.all(loader.get_analysis_frame(4, mode="native") == 4)
    assert np.all(loader.get_analysis_frame(4, mode="legacy_uint8") == 4)
    assert caps[0].reads == 1
    assert not np.shares_memory(first, repeated)


def test_cache_keeps_two_recent_frames_and_preserves_decoder_position(video_factory):
    loader, _options, caps, _path = video_factory
    for index in (0, 1, 0, 2, 0, 3):
        assert np.all(loader.get_frame(index) == index)
    # Cache hits do not move the decoder; after a cached frame 0, frame 3 is
    # still the next decoder frame, and does not need a seek.
    assert caps[0].seeks == [0]
    assert caps[0].reads == 4
    assert len(loader._video_frame_cache) == 2
    assert np.all(loader.get_frame(1) == 1)
    assert caps[0].seeks == [0, 1]


@pytest.mark.parametrize("shape,expected_cache_size", [
    ((1024, 2048, 3), 2),   # two 6 MiB frames
    ((1536, 2048, 3), 1),   # two 9 MiB frames exceed the total budget
    ((3072, 2048, 3), 0),   # one 18 MiB frame bypasses the cache
])
def test_frame_cache_has_a_byte_limit(video_factory, shape, expected_cache_size):
    loader, options, _caps, _path = video_factory
    options["shape"] = shape
    for index in range(3):
        frame = loader.get_frame(index)
        assert frame.shape == shape
        assert int(frame[0, 0, 0]) == index
    assert len(loader._video_frame_cache) == expected_cache_size
    assert sum(a.nbytes for a in loader._video_frame_cache.values()) <= 16 * 1024 * 1024


def test_range_edits_use_absolute_indices_and_recompute_selected_count(video_factory):
    loader, _options, caps, _path = video_factory
    assert np.all(loader.get_frame(3) == 3)
    loader.start, loader.end, loader.step = 3, 14, 3
    assert loader.total_frames() == 4
    for selected, absolute in enumerate((3, 6, 9, 12)):
        assert np.all(loader.get_frame(selected) == absolute)
    assert loader.get_frame(4) is None
    assert loader.get_frame(-1) is None
    loader.start, loader.end, loader.step = 0, 2, 0
    assert loader.total_frames() == 2
    assert np.all(loader.get_frame(1) == 1)
    assert caps[0].count_reads == 1


def test_close_reopens_and_drops_pixels_and_count(video_factory):
    loader, options, caps, _path = video_factory
    assert np.all(loader.get_frame(0) == 0)
    loader.close()
    assert caps[0].released
    options.update(offset=70, count=9)
    assert loader.total_frames() == 9
    assert np.all(loader.get_frame(0) == 70)
    assert len(caps) == 2


def test_replaced_video_drops_pixels_and_count_without_reusing_old_handle(video_factory):
    loader, options, caps, path = video_factory
    assert np.all(loader.get_frame(0) == 0)
    options.update(offset=80, count=7)
    path.write_bytes(b"replacement video")
    assert loader.total_frames() == 7
    assert np.all(loader.get_frame(0) == 80)
    assert caps[0].released
    assert len(caps) == 2
    reloaded = ImageLoader(str(path))
    try:
        assert np.all(reloaded.get_frame(0) == 80)
    finally:
        reloaded.close()


def test_unknown_decoder_position_uses_original_seek_read(video_factory):
    loader, options, caps, _path = video_factory
    options["reliable_position"] = False
    for index in (0, 1, 2, 5):
        assert np.all(loader.get_frame(index) == index)
    assert caps[0].seeks == [0, 1, 2, 5]


def test_failed_sequential_read_retries_original_seek_read(video_factory):
    loader, options, caps, _path = video_factory
    options["fail_sequential_at"] = 1
    assert np.all(loader.get_frame(0) == 0)
    assert np.all(loader.get_frame(1) == 1)
    assert np.all(loader.get_frame(2) == 2)
    assert caps[0].seeks == [0, 1]
    assert caps[0].reads == 4


def test_iterated_analysis_has_a_separate_capture(video_factory):
    loader, _options, caps, _path = video_factory
    loader.end = 5
    assert np.all(loader.get_frame(3) == 3)
    stream = loader.analysis_frames(mode="native")
    try:
        assert np.all(next(stream) == 0)
        assert np.all(loader.get_frame(4) == 4)
        assert np.all(next(stream) == 1)
        assert np.all(loader.get_frame(0) == 0)
        assert np.all(next(stream) == 2)
    finally:
        stream.close()
    assert len(caps) == 2
    assert caps[1].released
    assert not caps[0].released


def _write_video(path, codec, count=18):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 30, (64, 48))
    if not writer.isOpened():
        pytest.skip(f"{codec} encoder unavailable")
    rng = np.random.default_rng(914)
    try:
        for _index in range(count):
            writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    finally:
        writer.release()


@pytest.mark.parametrize("start,end,step", [(0, None, 1), (2, 17, 3)])
@pytest.mark.parametrize("codec,extension", [("MJPG", ".avi"), ("mp4v", ".mp4")])
def test_real_codec_pixels_match_original_seek_read(tmp_path, start, end, step, codec, extension):
    path = tmp_path / ("real" + extension)
    _write_video(path, codec)
    baseline = cv2.VideoCapture(str(path))
    loader = ImageLoader(str(path), start=start, end=end, step=step)
    try:
        n = loader.total_frames()
        order = list(range(n)) + [n-1, 0, min(n-1, 3), 1, 0, 1]
        for selected in order:
            baseline.set(cv2.CAP_PROP_POS_FRAMES, start + selected*step)
            ok, expected = baseline.read()
            assert ok
            actual = loader.get_frame(selected)
            assert actual.dtype == expected.dtype
            assert np.array_equal(actual, expected)
            actual[:] = 0  # A GUI consumer must not corrupt the analysis read.
            assert np.array_equal(loader.get_analysis_frame(selected, mode="native"), expected)
        stream = loader.frames()
        try:
            for selected, actual in enumerate(stream):
                baseline.set(cv2.CAP_PROP_POS_FRAMES, start + selected*step)
                ok, expected = baseline.read()
                assert ok and np.array_equal(actual, expected)
        finally:
            stream.close()
    finally:
        loader.close()
        baseline.release()
