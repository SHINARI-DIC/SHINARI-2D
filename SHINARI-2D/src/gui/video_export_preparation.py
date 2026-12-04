"""Prepare the numerical stages of a video export ahead of its loop, on the display lanes.

The AVI export composes each frame on the GUI thread with the unchanged
composition code. Before this helper, a frame whose spatial correction (or
strain-measure conversion) was not yet in a display cache was corrected
synchronously on the GUI thread, one frame at a time. This helper hands the
same two calculations to the project's display preparation service (the
child processes that prepare values for the display) in export order, a few
frames ahead of the loop, and the loop takes each prepared value as soon as
it needs it. Nothing else changes: the composition still reads the values
through the same single-frame and session caches it reads today.

The children call the same numerical functions with one BLAS/OpenCV thread,
so their values equal the GUI thread's synchronous calculation bit for bit in
the product's default configuration (``src/main.py`` limits BLAS to one
thread; see ``src/gui/export_reuse.py``). The owner uses prepared values only
while ``blas_is_single_threaded()`` holds, and recalculates the first frame
of each stage synchronously to compare it with the prepared value before
any prepared value is drawn.

No Qt is used here; the owner polls the GUI event loop while it waits.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

# A frame that is neither prepared nor failed within this time is treated as a
# failure of the preparation: the export continues synchronously.
WAIT_TIMEOUT_S = 60.0
# How often the owner's poll (GUI events, cancellation) runs while waiting.
WAIT_POLL_S = 0.01


@dataclass
class PreparedExportFrame:
    """The values of one export frame; ``ready`` once every required stage is present."""

    corrected: Any = None
    converted: Any = None
    ready: bool = False
    taken: bool = False


class VideoExportPreparation:
    """Correct and convert the frames of one export ahead of its loop, in export order.

    ``frames`` are the results of the export frames in export order (``None``
    for frames without a result). ``correction`` and ``strain`` are the
    settings of the two stages as the display preparation service expects
    them, or ``None`` for a stage the export does not draw. ``takers`` threads
    hand frames to the service at once; with every request marked as a
    priority request, every lane of the service may serve the export.

    ``window`` bounds how many prepared frames may wait ahead of the loop, so
    a long export does not retain the whole corrected series in this helper;
    the service's own store keeps the published values within its budget.
    """

    def __init__(self, service, frames: Sequence[Any], *, correction: Optional[dict] = None,
                 strain: Optional[dict] = None, takers: int = 1, window: Optional[int] = None,
                 name: str = "video-export"):
        if correction is None and strain is None:
            raise ValueError("Video export preparation needs at least one stage")
        self._service = service
        self.frames = list(frames)
        self._correction = dict(correction) if correction is not None else None
        self._strain = dict(strain) if strain is not None else None
        self._takers = max(1, int(takers))
        self._window = int(window) if window else max(8, 3 * self._takers)
        self._name = name
        self._key = (name, id(self))
        self._entries = [PreparedExportFrame() for _ in self.frames]
        self._condition = threading.Condition()
        self._next = 0
        self._consumed = -1
        # Frames before this position have had their values released.
        self._released = 0
        self._stopped = False
        self._started = False
        self._error: Optional[BaseException] = None
        self._threads: list[threading.Thread] = []
        self._prepared = 0
        self._waits = 0
        self._wait_seconds = 0.0

    # ---- owner side (GUI thread) ----

    @property
    def active(self) -> bool:
        """Whether the loop may still expect prepared values from this helper."""
        with self._condition:
            return self._started and not self._stopped and self._error is None

    @property
    def error(self) -> Optional[BaseException]:
        with self._condition:
            return self._error

    @property
    def statistics(self) -> dict:
        with self._condition:
            return dict(prepared=self._prepared, waits=self._waits,
                        wait_seconds=self._wait_seconds, consumed=self._consumed + 1,
                        frames=len(self.frames), takers=self._takers, window=self._window)

    def prefill(self, position: int, *, corrected: Any = None, converted: Any = None) -> None:
        """Record values the owner already holds, before ``start``."""
        with self._condition:
            entry = self._entries[position]
            if corrected is not None:
                entry.corrected = corrected
            if converted is not None:
                entry.converted = converted
            self._settle(position)

    def offer(self, position: int, *, corrected: Any = None) -> None:
        """Give a frame its correction from elsewhere unless a taker already holds it."""
        with self._condition:
            entry = self._entries[position]
            if corrected is not None and not entry.taken and entry.corrected is None:
                entry.corrected = corrected
                self._settle(position)

    def resolve(self, position: int) -> None:
        """The loop needs nothing more for this frame; a taker that holds it finishes anyway."""
        with self._condition:
            entry = self._entries[position]
            if not entry.taken:
                entry.ready = True
                self._condition.notify_all()

    def start(self) -> None:
        with self._condition:
            if self._started:
                return
            self._started = True
            for index in range(self._takers):
                thread = threading.Thread(target=self._run, name=f"{self._name}-{index}", daemon=True)
                self._threads.append(thread)
        for thread in self._threads:
            thread.start()

    def value(self, position: int) -> Optional[PreparedExportFrame]:
        with self._condition:
            entry = self._entries[position]
            return entry if entry.ready else None

    def wait(self, position: int, *, poll: Optional[Callable[[], None]] = None,
             is_cancelled: Optional[Callable[[], bool]] = None,
             timeout: float = WAIT_TIMEOUT_S) -> Optional[PreparedExportFrame]:
        """Return the frame's values, polling ``poll`` meanwhile; None when unavailable.

        None means the helper stopped, failed, or did not deliver within
        ``timeout`` (the owner then stops it and continues synchronously), or
        that ``is_cancelled`` reported cancellation.
        """
        deadline = time.monotonic() + timeout
        waited = False
        started = time.monotonic()
        try:
            while True:
                with self._condition:
                    entry = self._entries[position]
                    if entry.ready:
                        return entry
                    if self._stopped or self._error is not None:
                        return None
                    if not waited:
                        waited = True
                        self._waits += 1
                    # Short waits with the lock released; the poll runs outside it.
                    self._condition.wait(WAIT_POLL_S)
                if is_cancelled is not None and is_cancelled():
                    return None
                if poll is not None:
                    poll()
                if time.monotonic() > deadline:
                    logger.warning("Video export frame %d was not prepared within %.0f s",
                                   position, timeout)
                    return None
        finally:
            if waited:
                with self._condition:
                    self._wait_seconds += time.monotonic() - started

    def advance(self, position: int) -> None:
        """The loop finished with this frame: let the takers move the window and free it."""
        with self._condition:
            if position > self._consumed:
                self._consumed = position
            # The loop never returns to this or an earlier frame (their values
            # were moved to the window's caches already); drop them here. A
            # frame still in flight is released when it settles (_settle).
            for index in range(self._released, position + 1):
                entry = self._entries[index]
                entry.corrected = entry.converted = None
            self._released = max(self._released, position + 1)
            self._condition.notify_all()

    def stop(self) -> None:
        """Stop the takers; a frame in flight is cancelled in the service."""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def join(self, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            thread.join(remaining)
            if thread.is_alive():
                return False
        return True

    # ---- taker side ----

    def _is_stopped(self) -> bool:
        with self._condition:
            return self._stopped

    def _settle(self, position: int) -> None:
        """Mark a frame ready once every stage the export draws is present (under the lock)."""
        entry = self._entries[position]
        if self.frames[position] is None:
            entry.ready = True
        elif ((self._correction is None or entry.corrected is not None)
                and (self._strain is None or entry.converted is not None)):
            entry.ready = True
        if position < self._released:
            # The loop passed this frame before it was prepared (it waited
            # no longer or calculated it itself); keep nothing for it.
            entry.corrected = entry.converted = None
        if entry.ready:
            self._condition.notify_all()

    def _take(self) -> Optional[int]:
        with self._condition:
            while True:
                if self._stopped or self._error is not None:
                    return None
                while self._next < len(self.frames):
                    position = self._next
                    entry = self._entries[position]
                    if entry.ready or entry.taken or position < self._released:
                        # Ready, held by another taker, or already passed by the loop.
                        self._next += 1
                        continue
                    if position > self._consumed + self._window:
                        break
                    entry.taken = True
                    self._next += 1
                    return position
                if self._next >= len(self.frames):
                    return None
                self._condition.wait(0.05)

    def _run(self) -> None:
        try:
            while True:
                position = self._take()
                if position is None:
                    return
                self._prepare(position)
        except BaseException as exc:  # reported to the owner through ``error``
            with self._condition:
                if self._error is None and not self._stopped:
                    self._error = exc
                    logger.warning("Video export preparation stopped: %s", exc)
                self._condition.notify_all()

    def _prepare(self, position: int) -> None:
        raw = self.frames[position]
        with self._condition:
            entry = self._entries[position]
            corrected, converted = entry.corrected, entry.converted
        if raw is None:
            with self._condition:
                self._settle(position)
            return
        count = len(self.frames)
        if self._correction is not None and corrected is None:
            corrected = self._service.prepare(
                raw, operation="correction", settings=self._correction,
                series_key=self._key + ("correction",), frame_index=position, frame_count=count,
                is_cancelled=self._is_stopped, priority=True).result
            with self._condition:
                entry.corrected = corrected
        if self._strain is not None and converted is None:
            base = corrected if self._correction is not None else raw
            converted = self._service.prepare(
                base, operation="strain", settings=self._strain,
                series_key=self._key + ("strain",), frame_index=position, frame_count=count,
                is_cancelled=self._is_stopped, priority=True).result
            with self._condition:
                entry.converted = converted
        with self._condition:
            self._prepared += 1
            self._settle(position)
