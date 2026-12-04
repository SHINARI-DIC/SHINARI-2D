"""Display-only nearby image decoding and asynchronous playback contracts."""
import threading
import time
from pathlib import Path
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
import tifffile

from src.core.io_handler import ImageLoader
from src.gui.background_frame_cache import BackgroundFrameCache
from src.gui.widgets import PlaybackController


def _wait(predicate, app=None):
    deadline = time.monotonic() + 4
    while not predicate() and time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        time.sleep(0.002)
    assert predicate()


class _ControlledSource:
    total = 50

    def __init__(self, blocked=None, *, failed=None):
        self.blocked = blocked
        self.failed = failed
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.calls = []
        self.threads = []

    def open(self):
        self.threads.append(threading.get_ident())
        return self

    def get_frame(self, index):
        self.calls.append(index)
        self.threads.append(threading.get_ident())
        if index == self.blocked:
            self.entered.set()
            assert self.release.wait(4), "test did not release its own decoder"
        if index == self.failed:
            raise OSError("controlled image read failure")
        return np.full((8, 8), index, dtype=np.uint8)

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed.set()


@pytest.mark.parametrize("kind", ["gray8", "gray16", "float32", "bgr8", "bgra8"])
@pytest.mark.parametrize("order", ["natural", "lexical"])
def test_folder_pixels_range_order_and_parent_decoder_unchanged(tmp_path, kind, order):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in (1, 2, 10, 21, 3):
        base = np.arange(48, dtype=np.float32).reshape(6, 8) + i * 30
        if kind == "gray16":
            frame = (base * 100).astype(np.uint16)
        elif kind == "float32":
            frame = base * 0.013
        elif kind == "bgr8":
            frame = np.stack([base % 256, base * 0 + 19, base * 0 + 203], axis=-1).astype(np.uint8)
        elif kind == "bgra8":
            frame = np.stack([base % 256, base * 0 + 19, base * 0 + 203,
                              base * 0 + 127], axis=-1).astype(np.uint8)
        else:
            frame = (base % 256).astype(np.uint8)
        if frame.ndim == 3:
            assert cv2.imwrite(str(folder / f"frame{i}.png"), frame)
        else:
            tifffile.imwrite(folder / f"frame{i}.tif", frame)
    parent = ImageLoader(str(folder), start=1, end=5, step=2, folder_order=order)
    total = parent.total_frames()
    parent.get_frame(0)
    original_metadata = parent.high_bit_display_metadata()
    expected = parent.get_frame(total - 1)
    events = []
    provider = BackgroundFrameCache.from_loader(parent, total, events.append,
                                               forward=0, backward=0)
    try:
        provider.request(total - 1)
        _wait(lambda: len(events) == 1)
        event = events[0]
        assert event.error is None
        assert event.frame.dtype == expected.dtype == np.uint8
        assert event.frame.shape == expected.shape
        assert event.frame.tobytes() == expected.tobytes()
        assert parent.high_bit_display_metadata() == original_metadata
        assert not event.frame.flags.writeable
    finally:
        assert provider.close(wait=True, timeout=4)
        parent.close()


def test_unresolved_float_range_uses_first_selected_frame_not_current(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(4):
        tifffile.imwrite(folder / f"{i}.tif",
                         np.arange(48, dtype=np.float32).reshape(6, 8) + 100 * i)
    parent = ImageLoader(str(folder), start=1)
    oracle = ImageLoader(str(folder), start=1)
    oracle.ensure_display_range()
    expected = oracle.get_frame(2)
    events = []
    provider = BackgroundFrameCache.from_loader(parent, parent.total_frames(), events.append,
                                               forward=0, backward=0)
    try:
        assert parent.high_bit_display_metadata() is None
        provider.request(2)
        _wait(lambda: events)
        assert events[0].frame.tobytes() == expected.tobytes()
        assert parent.high_bit_display_metadata() is None
    finally:
        assert provider.close(wait=True, timeout=4)
        parent.close()
        oracle.close()


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_multipage_tiff_pixel_channel_and_alpha_contract(tmp_path, channels):
    path = tmp_path / "pages.tif"
    with tifffile.TiffWriter(path) as writer:
        for i in range(4):
            frame = np.full((6, 8), i * 20, dtype=np.uint8)
            if channels > 1:
                frame = np.stack([frame + c * 40 for c in range(channels)], axis=-1)
            writer.write(frame, photometric="rgb" if channels > 1 else "minisblack")
    parent = ImageLoader(str(path), start=1, step=2)
    parent.get_frame(0)
    expected = parent.get_frame(1)
    events = []
    provider = BackgroundFrameCache.from_loader(parent, parent.total_frames(), events.append,
                                               forward=0, backward=0)
    try:
        provider.request(1)
        _wait(lambda: events)
        assert events[0].error is None
        assert events[0].frame.shape == expected.shape
        assert events[0].frame.tobytes() == expected.tobytes()
    finally:
        assert provider.close(wait=True, timeout=4)
        parent.close()


def test_video_selected_range_matches_original_decoder(tmp_path):
    path = tmp_path / "frames.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG writer is unavailable")
    try:
        for i in range(6):
            writer.write(np.full((48, 64, 3), (i * 20, 100, 200), dtype=np.uint8))
    finally:
        writer.release()
    parent = ImageLoader(str(path), start=1, end=6, step=2)
    expected = parent.get_frame(2)
    events = []
    provider = BackgroundFrameCache.from_loader(parent, parent.total_frames(), events.append,
                                               forward=0, backward=0)
    try:
        provider.request(2)
        _wait(lambda: events)
        assert events[0].error is None
        assert events[0].frame.tobytes() == expected.tobytes()
    finally:
        assert provider.close(wait=True, timeout=4)
        parent.close()


def test_latest_seek_preempts_prefetch_and_old_decode_never_publishes():
    source = _ControlledSource(blocked=0)
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=2, backward=1)
    try:
        provider.request(0)
        assert source.entered.wait(2)
        provider.request(20)
        provider.request(30)
        source.release.set()
        _wait(lambda: events)
        assert [event.index for event in events] == [30]
        _wait(lambda: len(source.calls) == 5)
        assert source.calls == [0, 30, 31, 32, 29]
        assert len(set(source.threads)) == 1
        assert source.threads[0] != threading.get_ident()
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)
    assert source.closed.is_set()


def test_cache_budget_hits_and_published_view_survives_close():
    source = _ControlledSource()
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=128,
                                    forward=0, backward=0)
    try:
        for index in range(4):
            provider.request(index)
            _wait(lambda: len(events) == index + 1)
            assert provider.statistics["cached_bytes"] <= 128
        before = len(source.calls)
        provider.request(3)
        assert len(events) == 5  # Caller-thread cache hit preserves signal order.
        assert len(source.calls) == before
        view = np.asarray(events[-1].frame)[::2, ::2]
        assert provider.statistics["cached_frames"] == 2
    finally:
        assert provider.close(wait=True, timeout=4)
    assert np.all(view == 3)
    assert provider.statistics["cached_bytes"] == 0


def _wait_for_background_idle(provider):
    def idle():
        with provider._condition:
            return provider._active_index is None and not provider._neighbours and provider._pending is None
    _wait(idle)


def test_prefetch_preserves_sixty_explicit_frames_inside_sixty_five_frame_budget():
    source = _ControlledSource()
    source.total = 200
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=65 * 64,
                                    forward=12, backward=4)
    try:
        for index in range(60):
            provider.request(index)
            _wait(lambda: events and events[-1].index == index)
            _wait_for_background_idle(provider)
            assert provider.statistics["cached_bytes"] <= 65 * 64
        assert set(range(60)).issubset(provider._cache)
        assert provider.statistics["prefetch_budget_bytes"] == 4 * 64
        assert provider._prefetched == {60, 61, 62, 63}
        calls = len(source.calls)
        provider.set_prefetch_enabled(False)
        for index in range(60):
            before = len(events)
            provider.request(index)
            assert len(events) == before + 1  # A synchronous cache hit.
            assert events[-1].index == index
            assert provider.is_current(events[-1])
        assert len(source.calls) == calls
    finally:
        assert provider.close(wait=True, timeout=4)


@pytest.mark.parametrize("step", [1, 3])
def test_long_forward_scan_keeps_nearest_prefetch_and_short_reverse_hits(step):
    source = _ControlledSource()
    source.total = 1000
    # Keep uint8 fixture values valid for the stride-three sequence.
    source.get_frame = lambda index: (source.calls.append(index) or
                                     np.full((8, 8), index % 256, dtype=np.uint8))
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=65 * 64,
                                    forward=12, backward=4)
    try:
        for index in range(0, 150 * step, step):
            provider.request(index, step=step)
            _wait(lambda: events and events[-1].index == index)
            _wait_for_background_idle(provider)
            assert provider._prefetched == {index + k * step for k in range(1, 5)}
            assert index not in provider._prefetched  # Cache-hit promotion.
            assert provider.statistics["cached_bytes"] <= 65 * 64
        # The reserve continues to work after >2 full LRU lengths, and distant
        # +5..+12 candidates are not pointlessly decoded then discarded.
        assert source.calls == list(range(0, 154 * step, step))
        assert provider.statistics["cache_hits"] == 149
        for index in [*range(148 * step, 139 * step, -step),
                      *range(140 * step, 150 * step, step)]:
            before = len(events)
            provider.request(index, step=step)
            assert len(events) == before + 1
            assert int(events[-1].frame[0, 0]) == index % 256
        _wait_for_background_idle(provider)
        assert provider.statistics["cached_bytes"] <= 65 * 64
    finally:
        assert provider.close(wait=True, timeout=4)


def test_prefetch_bytes_stay_bounded_for_mixed_sizes_and_oversized_requests():
    source = _ControlledSource()
    widths = [8, 16, 1, 128, 512, 1024, 8, 16]
    source.total = len(widths)
    source.get_frame = lambda index: np.full((8, widths[index]), index, dtype=np.uint8)
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=65 * 64,
                                    forward=12, backward=4)
    try:
        for index in [0, 1, 2, 3, 4, 5, 6, 7, 2, 0]:
            provider.request(index)
            _wait(lambda: events and events[-1].index == index)
            _wait_for_background_idle(provider)
            assert events[-1].frame.shape == (8, widths[index])
            assert np.all(events[-1].frame == index)
            with provider._condition:
                assert provider._bytes == sum(frame.nbytes for frame in provider._cache.values())
                assert provider._prefetched_bytes == sum(provider._cache[i].nbytes for i in provider._prefetched)
                assert provider._bytes <= 65 * 64
                assert provider._prefetched_bytes <= provider._prefetch_budget_bytes
        assert any(event.index == 5 and event.frame.nbytes > provider.budget_bytes for event in events)
    finally:
        assert provider.close(wait=True, timeout=4)


def test_active_prefetch_becomes_requested_without_changing_latest_session_rules():
    source = _ControlledSource(blocked=1)
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=65 * 64,
                                    forward=12, backward=4)
    try:
        provider.request(0)
        assert source.entered.wait(2)
        provider.request(1)
        source.release.set()
        _wait(lambda: events and events[-1].index == 1)
        _wait_for_background_idle(provider)
        assert 1 in provider._cache and 1 not in provider._prefetched
        previous = events[-1]
        provider.request(2)
        _wait(lambda: events[-1].index == 2)
        assert not provider.is_current(previous)
        from dataclasses import replace
        assert not provider.is_current(replace(events[-1], session="different-session"))
        assert source.calls.count(1) == 1
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)


def test_full_disk_enable_wakes_idle_worker_and_read_does_not_decode(tmp_path):
    source = _ControlledSource()
    source.total = 20
    events = []
    provider = BackgroundFrameCache(source, events.append, budget_bytes=65 * 64,
                                    forward=0, backward=0)
    path = None
    try:
        assert provider.statistics["disk_state"] == "disabled"
        assert provider.enable_full_cache(tmp_path)
        assert provider.enable_full_cache(tmp_path / "unused-second-root")
        _wait(lambda: provider.statistics["disk_state"] == "ready")
        stats = provider.statistics
        path = Path(stats["disk_path"])
        assert stats["disk_prepared"] == stats["disk_total"] == 20
        assert stats["disk_bytes"] == 20 * 64
        assert stats["cached_bytes"] == 0  # Full preparation does not fill the RAM LRU.
        assert source.calls == list(range(20)) and not events
        assert path.parent.parent == tmp_path
        provider.request(16)
        _wait(lambda: events)
        assert np.all(events[-1].frame == 16) and not events[-1].frame.flags.writeable
        assert provider.statistics["disk_reads"] == 1
        assert source.calls == list(range(20))
        frame = events[-1].frame
    finally:
        assert provider.close(wait=True, timeout=4)
    assert not path.exists() and not path.parent.exists()
    assert np.all(frame == 16) and source.closed.is_set()
    assert provider.statistics["disk_state"] == "closed"
    assert not provider.enable_full_cache(tmp_path)


def test_full_disk_pause_keeps_explicit_priority_and_resumes(tmp_path):
    source = _ControlledSource()
    source.total = 20
    events = []
    provider = BackgroundFrameCache(source, events.append)
    try:
        provider.set_prefetch_enabled(False)
        provider.enable_full_cache(tmp_path)
        time.sleep(.02)
        assert not source.calls and provider.statistics["disk_state"] == "starting"
        provider.request(7)
        _wait(lambda: events)
        _wait(lambda: provider.statistics["active_index"] is None)
        assert source.calls == [7]
        assert provider.statistics["disk_prepared"] == 1
        provider.cancel_pending()
        assert not provider.is_current(events[-1])
        provider.set_prefetch_enabled(True)
        _wait(lambda: provider.statistics["disk_state"] == "ready")
        assert sorted(source.calls) == list(range(20))
    finally:
        assert provider.close(wait=True, timeout=4)


def test_latest_explicit_request_preempts_full_scan_after_active_decode(tmp_path):
    source = _ControlledSource(blocked=0)
    source.total = 20
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=0, backward=0)
    try:
        provider.enable_full_cache(tmp_path)
        assert source.entered.wait(2)
        provider.request(10)
        provider.request(12)
        source.release.set()
        _wait(lambda: events)
        assert [event.index for event in events] == [12]
        assert source.calls[:2] == [0, 12]
        _wait(lambda: provider.statistics["disk_state"] == "ready")
        assert source.calls.count(12) == 1
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)


@pytest.mark.parametrize("failure", ["write", "read", "shape", "decode"])
def test_disk_failures_fall_back_to_native_display_without_waiting_forever(tmp_path, monkeypatch, failure):
    from src.gui.background_frame_store import BackgroundFrameStore
    source = _ControlledSource(failed=3 if failure == "decode" else None)
    source.total = 10
    if failure == "shape":
        source.get_frame = lambda index: (source.calls.append(index) or
            np.full((8, 16 if index == 3 else 8), index, np.uint8))
    original_write = BackgroundFrameStore.write
    if failure == "write":
        def fail_write(store, index, frame):
            if index == 3:
                raise OSError("injected disk failure")
            return original_write(store, index, frame)
        monkeypatch.setattr(BackgroundFrameStore, "write", fail_write)
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=0, backward=0)
    try:
        provider.enable_full_cache(tmp_path)
        if failure == "read":
            _wait(lambda: provider.statistics["disk_state"] == "ready")
            def fail_read(store, index):
                raise OSError("injected read failure")
            monkeypatch.setattr(BackgroundFrameStore, "read", fail_read)
        else:
            _wait(lambda: provider.statistics["disk_state"] == "failed")
        provider.request(7)
        _wait(lambda: events)
        assert events[-1].error is None and np.all(events[-1].frame == 7)
        assert provider.statistics["disk_state"] == "failed"
        assert provider.statistics["disk_error"]
        assert not provider.enable_full_cache(tmp_path)  # Do not retry a failed scan forever.
        assert not list(tmp_path.iterdir())
        provider.request(8)
        _wait(lambda: events[-1].index == 8)
        assert events[-1].error is None and np.all(events[-1].frame == 8)
    finally:
        assert provider.close(wait=True, timeout=4)


def test_close_during_full_decode_removes_own_disk_file_after_worker_exit(tmp_path):
    source = _ControlledSource(blocked=2)
    source.total = 20
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=0, backward=0)
    try:
        provider.enable_full_cache(tmp_path)
        assert source.entered.wait(2)
        path = Path(provider.statistics["disk_path"])
        assert path.exists()
        assert not provider.close(wait=False)
        source.release.set()
        assert provider.close(wait=True, timeout=4)
        assert not events and not path.exists() and not path.parent.exists()
        assert source.closed.is_set()
    finally:
        source.release.set()
        assert provider.close(wait=True, timeout=4)


@pytest.mark.parametrize("close_before_exit", [False, True])
def test_normal_process_exit_joins_disk_decoder_and_leaves_no_session_files(tmp_path, close_before_exit):
    root = tmp_path / "background"
    script = r'''
import sys, threading, time
import numpy as np
from src.gui.background_frame_cache import BackgroundFrameCache
class Source:
    total = 4
    entered = threading.Event()
    def open(self): return self
    def get_frame(self, index):
        if index == 1:
            self.entered.set()
            time.sleep(.3)
        return np.full((8, 8), index, np.uint8)
    def close(self): pass
source = Source()
provider = BackgroundFrameCache(source, lambda event: None, forward=0, backward=0)
provider.enable_full_cache(sys.argv[1])
assert source.entered.wait(4)
assert provider.statistics["disk_prepared"] == 1
if sys.argv[2] == "yes":
    assert not provider.close(wait=False)
# Deliberately leave an active daemon decode. atexit must complete ownership cleanup.
'''
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    completed = subprocess.run([sys.executable, "-B", "-c", script, str(root),
                                "yes" if close_before_exit else "no"],
                               env=env, cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert root.exists() and not list(root.iterdir())


def test_close_during_decode_is_nonblocking_discards_callback_and_closes_owner():
    source = _ControlledSource(blocked=0)
    events = []
    provider = BackgroundFrameCache(source, events.append)
    provider.request(0)
    assert source.entered.wait(2)
    assert not provider.close(wait=False)
    assert not events
    source.release.set()
    assert provider.close(wait=True, timeout=4)
    assert source.closed.is_set() and not events


def test_prefetch_can_pause_but_explicit_current_still_runs():
    source = _ControlledSource()
    events = []
    provider = BackgroundFrameCache(source, events.append, forward=2, backward=0)
    try:
        provider.set_prefetch_enabled(False)
        provider.request(5)
        _wait(lambda: events)
        assert source.calls == [5]
        provider.set_prefetch_enabled(True)
        _wait(lambda: len(source.calls) == 3)
        assert source.calls == [5, 6, 7]
    finally:
        assert provider.close(wait=True, timeout=4)


class _ParentLoader:
    def __init__(self):
        self.calls = []

    def total_frames(self):
        return 50

    def get_frame(self, index):
        self.calls.append(index)
        return np.full((8, 8), index + 100, dtype=np.uint8)


def test_playback_miss_is_async_latest_only_and_hit_keeps_signal_order(app):
    parent = _ParentLoader()
    playback = PlaybackController(parent)
    source = _ControlledSource(blocked=0)
    provider = BackgroundFrameCache(source, playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    seen, threads = [], []
    playback.frame_changed.connect(lambda i, frame: (seen.append(i), threads.append(threading.get_ident())))
    try:
        playback.set_index(0)
        assert source.entered.wait(2)
        playback.set_index(3)
        source.release.set()
        _wait(lambda: seen, app)
        assert seen == [3] and parent.calls == []
        assert threads == [threading.get_ident()]
        playback.set_index(3)
        assert seen == [3, 3]
        playback.pause()
        playback.step(1)
        _wait(lambda: seen == [3, 3, 4], app)
    finally:
        source.release.set()
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)


@pytest.mark.parametrize("action", ["silent", "sync", "replace"])
def test_playback_silent_export_and_provider_replacement_invalidate_queued_reply(app, action):
    parent = _ParentLoader()
    playback = PlaybackController(parent)
    source = _ControlledSource(blocked=0)
    provider = BackgroundFrameCache(source, playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    seen = []
    playback.frame_changed.connect(lambda i, frame: seen.append((i, int(frame[0, 0]))))
    try:
        playback.set_index(0)
        assert source.entered.wait(2)
        if action == "silent":
            playback.set_index(4, emit=False)
            expected = []
        elif action == "sync":
            playback.set_index(4, synchronous=True)
            expected = [(4, 104)]
            assert seen == expected
        else:
            playback.set_background_provider(None)
            playback.set_index(4)
            expected = [(4, 104)]
        source.release.set()
        _wait(lambda: provider.statistics["active_index"] is None, app)
        app.processEvents()
        assert seen == expected
    finally:
        source.release.set()
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)


def test_playback_decode_failure_is_not_a_frame_and_is_reported_on_gui_thread(app):
    playback = PlaybackController(_ParentLoader())
    provider = BackgroundFrameCache(_ControlledSource(failed=2), playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    failures, frames = [], []
    playback.frame_failed.connect(lambda index, error: failures.append((index, error)))
    playback.frame_changed.connect(lambda *args: frames.append(args))
    try:
        playback.set_index(2)
        _wait(lambda: failures, app)
        assert failures[0][0] == 2 and isinstance(failures[0][1], OSError)
        assert not frames and not playback._background_pending
    finally:
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)
