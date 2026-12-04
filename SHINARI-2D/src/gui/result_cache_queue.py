"""A background series calculation with a replaceable display priority.

Only the owner worker computes values. GUI requests move the next item forward;
completed objects are shared, never copied or calculated a second time.

Several taker threads of the same owner may hold items at once (one per
preparation lane); an item is never taken twice. A display request for an
item that is already being computed attaches its token to that item instead
of queueing it again, so the frame is published as soon as it completes.
"""
from __future__ import annotations

from collections import OrderedDict
import threading
import time
import traceback


class PriorityResultQueue:
    def __init__(self, results, *, hold_series_for_display=True, max_extras=32,
                 on_promoted=None):
        """``on_promoted()`` runs (outside the lock) when a display token is
        attached to an item that a taker already holds, so the preparation
        service can re-evaluate that item's priority at once."""
        self.results = list(results)
        self._on_promoted = on_promoted
        self._indices = {}
        for i, result in enumerate(self.results):
            self._indices.setdefault(id(result), []).append(i)
        self._values = [None] * len(self.results)
        self._priority = None
        # id(result) -> [result, token] for items taken and not yet put.
        self._in_progress = {}
        # id(result) -> (result, token) recorded by put(); read by the owner.
        self._completed_tokens = {}
        self._display_active = False
        self._awaiting_display = False
        # With a single preparation lane a display request can only run when
        # the series is held back; with several lanes the reserve lane serves
        # it, so speculative work continues while the display waits.
        self._hold = bool(hold_series_for_display)
        # Values of items outside the series (derived display frames), newest last.
        self._extras = OrderedDict()
        self._max_extras = max(1, int(max_extras))
        self._extra_pending = []
        # Set by end_extras() when no taker that computes extras is left:
        # extras are not queued any more.
        self._extras_closed = False
        self._cursor = 0
        self._preferred = []
        self._count = 0
        # Display-only takers currently waiting for a request. While one is
        # waiting, speculative takers leave a display request to it, so a
        # speculative lane does not spend its slot on that frame.
        self._idle_display_takers = 0
        self._display_take_calls = 0
        # Set by release(): nothing is stored or taken any more.
        self._released = False
        self._lock = threading.Lock()
        # Wakes an idle worker as soon as a request, resume or cancellation
        # changes what it may take, instead of polling every few milliseconds.
        self._changed = threading.Condition(self._lock)

    def _index(self, result):
        indices = self._indices.get(id(result))
        return indices if indices and self.results[indices[0]] is result else None

    def _get(self, result):
        i = self._index(result)
        if i is not None:
            return self._values[i[0]]
        extra = self._extras.get(id(result))
        if extra is not None and extra[0] is result:
            return extra[1]
        return None

    def _taken(self, result):
        entry = self._in_progress.get(id(result))
        return entry is not None and entry[0] is result

    def get(self, result):
        with self._lock:
            return self._get(result)

    @property
    def completed_count(self):
        """Number of stored series frames, excluding temporary priority items."""
        with self._lock:
            return self._count

    @property
    def in_progress_count(self):
        with self._lock:
            return len(self._in_progress)

    def request(self, result, token=None):
        """Compute ``result`` next; return whether it was still unprepared.

        A token given for an item already being computed is attached to it,
        so the item is reported with that token when it completes.
        """
        promoted = False
        with self._lock:
            self._priority = (result, token)
            unprepared = self._get(result) is None
            if token is not None:
                self._display_active = True
                entry = self._in_progress.get(id(result))
                if entry is not None and entry[0] is result:
                    promoted = entry[1] is None
                    entry[1] = token
            self._changed.notify_all()
        if promoted and self._on_promoted is not None:
            # The item is queued or running in the preparation service, which
            # only re-reads its priority when woken.
            self._on_promoted()
        return unprepared

    def resume(self, *, background=False):
        with self._lock:
            self._awaiting_display = False
            if background:
                self._display_active = False
            self._changed.notify_all()

    def prioritize_neighborhood(self, result, radius=2):
        """Warm the current frame and its neighbors before the remaining series."""
        with self._lock:
            indices = self._index(result)
            if indices is None:
                return
            center = indices[0]
            offsets = [0]
            for distance in range(1, radius + 1):
                offsets.extend((distance, -distance))
            self._preferred = [center + offset for offset in offsets
                               if 0 <= center + offset < len(self.results)]
            self._changed.notify_all()

    def set_lookahead(self, results):
        """Prepare these items next, in this order, replacing an earlier list.

        Series items are taken before the remaining series; items outside the
        series (for example corrected frames whose conversion is wanted ahead
        of a moving view) are computed as extras and kept in ``get``. After
        ``end_extras()`` items outside the series are no longer queued.
        """
        with self._lock:
            preferred, extras = [], []
            for result in results:
                indices = self._index(result)
                if indices is not None:
                    preferred.append(indices[0])
                elif self._get(result) is None and not self._taken(result):
                    extras.append(result)
            self._preferred = preferred
            self._extra_pending = [] if self._extras_closed else extras[:self._max_extras]
            self._changed.notify_all()

    def end_extras(self):
        """Drop the queued extras and accept no new ones.

        Only the general takers compute extras; a display-only taker never
        does. Once the last general taker has ended, an extra queued
        afterwards could never be computed and would keep a display-only
        taker waiting forever, so the queued extras are dropped and later
        ones are not accepted. Values of extras already computed stay
        available through ``get``.
        """
        with self._lock:
            self._extras_closed = True
            self._extra_pending = []
            self._changed.notify_all()

    def lookahead(self):
        """Items still waiting from the latest lookahead, in order (diagnostics)."""
        with self._lock:
            items = [self.results[i] for i in self._preferred if self._values[i] is None]
            return items + list(self._extra_pending)

    def current_is_priority(self, result):
        with self._lock:
            entry = self._in_progress.get(id(result))
            return entry is not None and entry[0] is result and entry[1] is not None

    def wake(self):
        """Let a waiting worker re-check its cancellation callback now."""
        with self._lock:
            self._changed.notify_all()

    def completed_token(self, result):
        with self._lock:
            item = self._completed_tokens.get(id(result))
            return item[1] if item is not None and item[0] is result else None

    def _drained(self):
        return (self._count == len(self.results) and not self._in_progress
                and not self._extra_pending)

    @property
    def idle_display_takers(self):
        with self._lock:
            return self._idle_display_takers

    @property
    def display_take_calls(self):
        with self._lock:
            return self._display_take_calls

    def release(self):
        """Forget the series and every value, token and request it holds.

        For a finished worker of a closed window: the stored values are views
        of the display cache, and the worker object lives on until Qt deletes
        it, after its window has given up the cache. Afterwards nothing is
        stored or taken; the queue reports an empty, completed series.
        """
        with self._lock:
            self._released = True
            self.results = []
            self._indices = {}
            self._values = []
            self._count = 0
            self._priority = None
            self._in_progress.clear()
            self._completed_tokens.clear()
            self._extras.clear()
            self._extra_pending = []
            self._preferred = []
            self._cursor = 0
            self._display_active = False
            self._awaiting_display = False
            self._changed.notify_all()

    def _next(self, priority_only):
        if self._released:
            return None
        if self._hold and self._awaiting_display:
            return None
        priority = self._priority
        if priority is not None and (priority_only or not self._idle_display_takers):
            self._priority = None
            result, token = priority
            if self._get(result) is None and not self._taken(result):
                self._in_progress[id(result)] = [result, token]
                return result
        if priority_only:
            return None
        if self._hold and self._display_active:
            return None
        while self._extra_pending:
            result = self._extra_pending.pop(0)
            if self._get(result) is None and not self._taken(result):
                self._in_progress[id(result)] = [result, None]
                return result
        while self._preferred:
            i = self._preferred.pop(0)
            result = self.results[i]
            if self._values[i] is None and not self._taken(result):
                self._in_progress[id(result)] = [result, None]
                return result
        while self._cursor < len(self.results):
            i = self._cursor
            self._cursor += 1
            result = self.results[i]
            if self._values[i] is None and not self._taken(result):
                self._in_progress[id(result)] = [result, None]
                return result
        return None

    def take(self, cancelled=None, idle=None, *, priority_only=False):
        """Return the next item to compute, or None when cancelled or complete.

        While nothing may be taken, ``idle`` (if given) runs outside the lock
        after each short wait, so the owner can report progress meanwhile.
        A ``priority_only`` taker serves display requests and otherwise
        waits. ``None`` is returned only once every item of the series and
        every queued extra has been stored, nothing is being computed and no
        display request is active (``resume(background=True)`` ends it), or
        when ``cancelled`` reports cancellation. Extras still queued when
        the general takers have ended are dropped instead (``end_extras``).
        Waiting while the display is active keeps a single-frame conversion
        worker alive between the frames of a held drag instead of starting a
        thread per frame.
        """
        waited = False
        if priority_only:
            with self._lock:
                # Counted as idle from entry until an item is returned, so a
                # speculative taker never races it for a display request.
                self._idle_display_takers += 1
                self._display_take_calls += 1
        try:
            while True:
                if cancelled is not None and cancelled():
                    return None
                if waited and idle is not None:
                    idle()
                waited = True
                with self._lock:
                    item = self._next(priority_only)
                    if item is not None:
                        return item
                    if (self._drained() and not self._awaiting_display
                            and not self._display_active):
                        return None
                    # No GUI event or numerical operation is performed under the
                    # lock; waiting releases it. Requests, resumes and wake() notify
                    # at once; the timeout bounds an unnotified cancellation check.
                    self._changed.wait(0.05)
        finally:
            if priority_only:
                with self._lock:
                    self._idle_display_takers -= 1
                    self._changed.notify_all()

    def put(self, result, value):
        with self._lock:
            if self._released:
                return self._count
            i = self._index(result)
            if i is None:
                # A derived display frame may be prioritized during raw-series
                # conversion. Keep a bounded number of the latest such values.
                self._extras.pop(id(result), None)
                self._extras[id(result)] = (result, value)
                while len(self._extras) > self._max_extras:
                    old, _ = self._extras.popitem(last=False)
                    self._completed_tokens.pop(old, None)
            else:
                for index in i:
                    if self._values[index] is None:
                        self._count += 1
                    self._values[index] = value
            entry = self._in_progress.pop(id(result), None)
            token = entry[1] if entry is not None and entry[0] is result else None
            self._completed_tokens[id(result)] = (result, token)
            if token is not None:
                self._awaiting_display = True
            self._changed.notify_all()
            return self._count

    def completed(self):
        with self._lock:
            if self._count != len(self.results):
                raise RuntimeError("result series is not complete")
            return self._values


def run_series(queue, compute, *, stop, on_item, concurrency=1,
               priority_taker=False, idle=None, name="series"):
    """Take, compute and store queue items on this thread and helper threads.

    ``concurrency`` takers serve any item; one more serves display requests
    only when ``priority_taker`` is set, so a request never waits for the
    speculative takers to finish their current items. ``stop()`` is polled
    between items; an item finished after ``stop()`` is not stored, exactly as
    the single-threaded loop did. ``on_item(item, count)`` runs on the taker
    that stored the item. Returns the first exception raised by any taker
    (after every taker has ended) or ``None``.
    """
    errors = []
    abort = threading.Event()

    def stopped():
        return abort.is_set() or stop()

    def loop(priority_only):
        try:
            while (item := queue.take(stopped, idle=idle, priority_only=priority_only)) is not None:
                value = compute(item)
                if stopped():
                    return
                count = queue.put(item, value)
                on_item(item, count)
        except BaseException as exc:  # reported once by the owner
            errors.append(exc)
            abort.set()
            queue.wake()

    helpers = []
    display = None
    if priority_taker:
        display = threading.Thread(target=loop, args=(True,), name=f"{name}-display", daemon=True)
        display.start()
        # Let it enter take() first, so an initial display request is not
        # taken by a speculative taker that happens to start earlier.
        deadline = time.monotonic() + 1.0
        while (queue.display_take_calls == 0 and display.is_alive()
               and time.monotonic() < deadline):
            time.sleep(0.0005)
    for index in range(max(1, int(concurrency)) - 1):
        helper = threading.Thread(target=loop, args=(False,), name=f"{name}-{index + 1}", daemon=True)
        helpers.append(helper)
        helper.start()
    try:
        loop(False)
    finally:
        queue.wake()
        # The general takers are joined first. Only they compute extras, and
        # the display-only taker leaves take() only when no extra is queued:
        # an extra that set_lookahead() queues after the last general taker
        # has ended would keep it waiting forever. Once they have all ended,
        # end_extras() drops such extras and refuses later ones, and the
        # display-only taker leaves as soon as no display is active or awaited.
        for helper in helpers:
            helper.join()
        if display is not None:
            queue.end_extras()
            display.join()
    for error in errors:
        # Every taker has ended. An exception keeps its traceback's frames,
        # and their locals keep the last values a taker computed (views of
        # the display cache) until the cyclic GC finds the exception's
        # reference cycle: a stopped series, such as a closed window's, would
        # keep them in use. The traceback stays printable.
        traceback.clear_frames(error.__traceback__)
    return errors[0] if errors else None
