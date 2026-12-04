"""Session-only, bounded display-frame prefetch with a private decoder.

This provider never reads native analysis frames, changes image coordinates,
or participates in export. A worker owns its ImageLoader from creation through
close. Callbacks may run on either the caller or the worker thread; Qt callers
must route them through a queued signal and recheck session/request identity.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import atexit
import logging
from pathlib import Path
import threading
import uuid

import numpy as np

from src.core.io_handler import ImageLoader

logger = logging.getLogger(__name__)
DEFAULT_BACKGROUND_BYTES = 64 * 1024 ** 2
# Frames (in the requested playback step) before and after the latest explicit
# request that the session disk preparation fills before it continues in
# source order; see focus_neighbourhood_prepared().
FOCUS_NEIGHBOURHOOD_FRAMES = 30


@dataclass(frozen=True)
class BackgroundSource:
    path: str
    start: int
    end: int | None
    step: int
    folder_order: str
    total: int
    display_range: tuple[float, float] | None = None
    display_source: str | None = None
    folder_files: tuple[Path, ...] | None = None

    @classmethod
    def from_loader(cls, loader, total):
        """Snapshot already-known metadata without decoding or enumerating."""
        limits = getattr(loader, "_float_display_range", None)
        files = getattr(loader, "_files_cache", None)
        return cls(str(loader.source_path), int(loader.start), loader.end,
                   int(loader.step), loader.folder_order, int(total),
                   tuple(limits) if limits is not None else None,
                   getattr(loader, "_float_display_source", None),
                   tuple(files) if files is not None else None)

    def open(self):
        loader = ImageLoader(self.path, start=self.start, end=self.end,
                             step=self.step, folder_order=self.folder_order)
        try:
            if self.folder_files is not None:
                loader._files_cache = list(self.folder_files)
            if self.display_range is not None:
                loader._float_display_range = self.display_range
                loader._float_display_source = self.display_source
            else:
                # A distant current frame must not choose a different percentile
                # scale. This runs on the worker, from the first selected frame.
                loader.ensure_display_range()
            return loader
        except BaseException:
            loader.close()
            raise


@dataclass(frozen=True)
class BackgroundFrameEvent:
    session: str
    request_id: int
    index: int
    frame: np.ndarray | None
    error: Exception | None = None


class BackgroundFrameCache:
    """Latest request, bounded neighbours, and optional session-only disk frames.

    The byte budget covers retained uint8 cache arrays. One native decode and
    its conversion scratch, the loader's existing cache, and published views
    retained by a caller are additional; this is not an operating-system RSS
    cap. Decode of an active frame ends normally before close/cancel cleanup.
    """

    def __init__(self, source, on_ready, *, budget_bytes=DEFAULT_BACKGROUND_BYTES,
                 forward=12, backward=4):
        self.source = source
        self.session = uuid.uuid4().hex
        self.budget_bytes = max(0, int(budget_bytes))
        self._forward = max(0, int(forward))
        self._backward = max(0, int(backward))
        self._on_ready = on_ready
        self._condition = threading.Condition()
        self._cache = OrderedDict()
        self._prefetched = set()
        self._prefetched_bytes = 0
        self._prefetch_budget_bytes = 0
        self._frame_bytes = 0
        self._neighbour_rank = {}
        self._bytes = 0
        self._request_id = 0
        self._pending = None
        self._neighbours = deque()
        self._prefetch_enabled = True
        self._closed = False
        self._hits = 0
        self._decoded = 0
        self._active_index = None
        self._active_requested = False
        self._disk_root = None
        self._disk_store = None  # Created/read/written/closed only by the worker.
        self._disk_state = "disabled"
        self._disk_prepared = 0
        self._disk_bytes = 0
        self._disk_path = None
        self._disk_error = None
        self._disk_reads = 0
        self._disk_next_index = 0
        # Which source frames the session disk store holds, readable under the
        # condition by any thread (the store itself belongs to the worker).
        self._disk_ready = bytearray(max(0, int(source.total)))
        self._focus = None  # (index, step) of the latest explicit request
        self._atexit_registered = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="SHINARI display images")
        self._thread.start()

    @classmethod
    def from_loader(cls, loader, total, on_ready, **kwargs):
        return cls(BackgroundSource.from_loader(loader, total), on_ready, **kwargs)

    @property
    def current_request_id(self):
        with self._condition:
            return self._request_id

    @property
    def statistics(self):
        with self._condition:
            return {"cached_bytes": self._bytes, "cached_frames": len(self._cache),
                    "prefetched_bytes": self._prefetched_bytes,
                    "prefetched_frames": len(self._prefetched),
                    "prefetch_budget_bytes": self._prefetch_budget_bytes,
                    "cache_hits": self._hits, "decoded_frames": self._decoded,
                    "active_index": self._active_index,
                    "thread_alive": self._thread.is_alive(), "closed": self._closed,
                    "disk_state": self._disk_state, "disk_prepared": self._disk_prepared,
                    "disk_total": self.source.total, "disk_bytes": self._disk_bytes,
                    "disk_path": self._disk_path, "disk_error": self._disk_error,
                    "disk_reads": self._disk_reads}

    def enable_full_cache(self, root):
        """Enable background preparation for loaded/finished results, once.

        No file access occurs on the caller's thread. Repeated calls keep the
        first root and never restart a failed session. Explicit requests stay
        available if disk preparation fails or background prefetch is paused.
        """
        with self._condition:
            if self._closed or self._disk_state == "failed":
                return False
            if self._disk_root is None:
                self._disk_root = str(root)
                self._disk_state = "starting"
                # GUI close stays nonblocking. A normal process exit still
                # waits for its own active decoder to finish and remove the
                # session file, before Python abandons daemon workers.
                atexit.register(self._close_at_exit)
                self._atexit_registered = True
            self._condition.notify_all()
            return True

    def _close_at_exit(self):
        self.close(wait=True)

    def is_current(self, event):
        with self._condition:
            return (not self._closed and event.session == self.session
                    and event.request_id == self._request_id)

    def request(self, index, *, step=1):
        index, step = int(index), max(1, int(step))
        if not 0 <= index < self.source.total:
            raise IndexError(index)
        event = None
        with self._condition:
            if self._closed:
                raise RuntimeError("Background image provider is closed")
            self._request_id += 1
            request_id = self._request_id
            self._focus = (index, step)
            candidates = [index + step * i for i in range(1, self._forward + 1)]
            candidates += [index - step * i for i in range(1, self._backward + 1)]
            self._neighbours = deque(i for i in candidates if 0 <= i < self.source.total)
            self._neighbour_rank = {i: rank for rank, i in enumerate(self._neighbours)}
            if index == self._active_index:
                self._active_requested = True
            if index in self._cache:
                frame = self._cache.pop(index)
                self._cache[index] = frame
                if index in self._prefetched:
                    self._prefetched.remove(index)
                    self._prefetched_bytes -= frame.nbytes
                self._reserve_prefetch(frame.nbytes)
                self._trim_requested()
                self._hits += 1
                self._pending = None
                event = BackgroundFrameEvent(self.session, request_id, index, frame)
            else:
                self._pending = (request_id, index)
            self._condition.notify_all()
        if event is not None:
            self._deliver(event)
        return request_id

    def cancel_pending(self):
        """Invalidate notifications while allowing the active decode to finish."""
        with self._condition:
            self._request_id += 1
            self._pending = None
            self._neighbours.clear()
            self._neighbour_rank.clear()
            self._condition.notify_all()

    def set_prefetch_enabled(self, enabled):
        with self._condition:
            self._prefetch_enabled = bool(enabled)
            self._condition.notify_all()

    def close(self, *, wait=False, timeout=None):
        with self._condition:
            self._closed = True
            self._request_id += 1
            self._pending = None
            self._neighbours.clear()
            self._neighbour_rank.clear()
            self._cache.clear()
            self._prefetched.clear()
            self._prefetched_bytes = 0
            self._bytes = 0
            self._on_ready = None
            self._disk_state = "closed"
            self._condition.notify_all()
        if wait and threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _deliver(self, event):
        with self._condition:
            callback = self._on_ready if self.is_current(event) else None
        if callback is not None:
            try:
                callback(event)
            except RuntimeError:
                # A queued Qt recipient may already have been destroyed.
                logger.debug("Display image receiver was closed", exc_info=True)

    def _remove(self, index):
        frame = self._cache.pop(index)
        self._bytes -= frame.nbytes
        if index in self._prefetched:
            self._prefetched.remove(index)
            self._prefetched_bytes -= frame.nbytes

    def _reserve_prefetch(self, frame_bytes):
        """Reserve at most 1/16 of the byte limit, in whole current frames.

        A 65-frame cache retains 61 explicitly requested frames and four
        neighbours. The small reserve keeps forward playback useful even
        after a long scan fills the requested-frame LRU. Tiny budgets that
        cannot hold one reserved frame retain their original usable capacity.
        Only an explicit request changes the split, including for mixed sizes.
        """
        self._frame_bytes = max(1, frame_bytes)
        self._prefetch_budget_bytes = (
            self.budget_bytes // 16 // self._frame_bytes * self._frame_bytes
            if self._forward or self._backward else 0)
        while self._prefetched_bytes > self._prefetch_budget_bytes:
            victim = max(self._prefetched, key=lambda i: self._neighbour_rank.get(i, float("inf")))
            self._remove(victim)

    def _trim_requested(self):
        limit = self.budget_bytes - self._prefetch_budget_bytes
        while self._bytes - self._prefetched_bytes > limit:
            victim = next(i for i in self._cache if i not in self._prefetched)
            self._remove(victim)

    def _prefetch_victims(self, index, frame_bytes):
        """Plan replacement among speculative neighbours, nearest first.

        Return None when this decode/store cannot improve the reserved cache.
        In particular, +12 cannot replace +1. Old requested frames are never
        evicted here; only a later explicit request replaces their LRU entries.
        """
        rank = self._neighbour_rank.get(index)
        if rank is None or frame_bytes > self._prefetch_budget_bytes:
            return None
        needed = self._prefetched_bytes + frame_bytes - self._prefetch_budget_bytes
        victims = []
        for victim in sorted(self._prefetched,
                             key=lambda i: self._neighbour_rank.get(i, float("inf")), reverse=True):
            if needed <= 0:
                break
            if self._neighbour_rank.get(victim, float("inf")) <= rank:
                return None
            victims.append(victim)
            needed -= self._cache[victim].nbytes
        return victims if needed <= 0 else None

    def _store(self, index, frame, *, requested):
        if frame.nbytes > self.budget_bytes:
            return
        if index in self._cache:
            self._remove(index)
        if requested:
            self._reserve_prefetch(frame.nbytes)
        else:
            victims = self._prefetch_victims(index, frame.nbytes)
            if victims is None:
                return
            for victim in victims:
                self._remove(victim)
        self._cache[index] = frame
        self._bytes += frame.nbytes
        if requested:
            self._trim_requested()
        else:
            self._prefetched.add(index)
            self._prefetched_bytes += frame.nbytes

    def _fail_disk(self, error):
        """Drop only the optional disk route; normal frame decoding survives."""
        store, self._disk_store = self._disk_store, None
        if store is not None:
            try:
                store.close()
            except OSError:
                logger.warning("Could not remove the display background cache", exc_info=True)
        with self._condition:
            if not self._closed:
                self._disk_state = "failed"
            self._disk_error = f"{type(error).__name__}: {error}"
        logger.warning("Display background disk cache disabled: %s", error)

    def _write_disk(self, index, frame):
        with self._condition:
            if self._closed or self._disk_root is None or self._disk_state == "failed":
                return
            root = self._disk_root
        try:
            if self._disk_store is None:
                from src.gui.background_frame_store import BackgroundFrameStore
                self._disk_store = BackgroundFrameStore(root, self.source.total)
            store = self._disk_store
            store.write(index, frame)
            with self._condition:
                self._disk_ready[index] = 1
                self._disk_path = str(store.path)
                self._disk_bytes = store.byte_size
                self._disk_prepared = store.prepared_count
                if not self._closed:
                    self._disk_state = ("ready" if self._disk_prepared == self.source.total
                                        else "preparing")
        except Exception as exc:
            self._fail_disk(exc)

    def _focus_window(self):
        """Source indices near the latest explicit request, nearest first."""
        if self._focus is None:
            return []
        index, step = self._focus
        window = [index]
        for distance in range(1, FOCUS_NEIGHBOURHOOD_FRAMES + 1):
            window.extend((index + step * distance, index - step * distance))
        return [i for i in window if 0 <= i < len(self._disk_ready)]

    def focus_neighbourhood_prepared(self):
        """Whether no session disk preparation remains near the latest request.

        True when the disk preparation is not running (disabled, ready, failed
        or closed) or when the requested frame and FOCUS_NEIGHBOURHOOD_FRAMES
        frames before and after it are stored. False before the first request
        while the preparation runs. The preparation fills that neighbourhood
        first, so speculative work elsewhere can start without waiting for the
        whole series; images themselves are unchanged.
        """
        with self._condition:
            if self._disk_state not in ("starting", "preparing"):
                return True
            window = self._focus_window()
            return bool(window) and all(self._disk_ready[i] for i in window)

    def _next_disk_frame(self):
        if self._disk_state not in ("starting", "preparing"):
            return None
        for index in self._focus_window():
            if not self._disk_ready[index]:
                return index
        store = self._disk_store
        index = (store.next_unprepared(self._disk_next_index)
                 if store is not None else self._disk_next_index)
        if index is not None:
            self._disk_next_index = index
        return index

    def _run(self):
        loader = None
        try:
            while True:
                with self._condition:
                    while True:
                        if self._closed:
                            return
                        if self._pending is not None:
                            request_id, index = self._pending
                            self._pending = None
                            kind = "requested"
                            break
                        if self._prefetch_enabled and self._neighbours:
                            index = self._neighbours.popleft()
                            if index in self._cache:
                                continue
                            if self._prefetch_victims(index, self._frame_bytes) is None:
                                continue
                            request_id = None
                            kind = "nearby"
                            break
                        if self._prefetch_enabled:
                            index = self._next_disk_frame()
                            if index is not None:
                                request_id = None
                                kind = "full"
                                break
                        self._condition.wait()
                    self._active_index = index
                    self._active_requested = request_id is not None
                frame, error, decoded = None, None, False
                try:
                    if self._disk_store is not None and self._disk_store.has(index):
                        try:
                            frame = self._disk_store.read(index)
                            with self._condition:
                                self._disk_reads += 1
                        except Exception as exc:
                            self._fail_disk(exc)
                    if frame is None and kind == "full":
                        with self._condition:
                            frame = self._cache.get(index)
                    if frame is None:
                        if loader is None:
                            loader = self.source.open()
                        decoded = True
                        frame = loader.get_frame(index)
                    if frame is None:
                        raise ValueError("The selected display frame could not be read")
                    if frame.dtype != np.uint8:
                        raise ValueError("Display frames must use the loader's uint8 conversion")
                    frame.flags.writeable = False
                    self._write_disk(index, frame)
                except Exception as exc:
                    error = exc.with_traceback(None)
                    frame = None
                    if self._disk_root is not None and self._disk_state != "failed":
                        self._fail_disk(exc)
                with self._condition:
                    requested = self._active_requested
                    self._active_index = None
                    self._active_requested = False
                    self._decoded += int(decoded)
                    if self._closed:
                        return
                    if frame is not None and (requested or kind != "full"):
                        self._store(index, frame, requested=requested)
                        if frame.nbytes > self.budget_bytes:
                            self._neighbours.clear()
                    # A new same-index request made during decoding can reuse
                    # this result without decoding it a second time.
                    if self._pending is not None and self._pending[1] == index:
                        request_id = self._pending[0]
                        self._pending = None
                    event = (BackgroundFrameEvent(self.session, request_id, index, frame, error)
                             if request_id is not None else None)
                if event is not None:
                    self._deliver(event)
        finally:
            try:
                if loader is not None:
                    loader.close()
            finally:
                if self._disk_store is not None:
                    try:
                        self._disk_store.close()
                    except OSError as exc:
                        with self._condition:
                            self._disk_error = f"{type(exc).__name__}: {exc}"
                        logger.warning("Could not remove the display background cache", exc_info=True)
                    self._disk_store = None
                if self._atexit_registered:
                    atexit.unregister(self._close_at_exit)
                    self._atexit_registered = False
