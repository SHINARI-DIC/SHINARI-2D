"""Qt adapters and local preferences for derived display values.

The numerical process and its storage have no Qt dependency. These adapters
retain the GUI's result identities and request tokens in the parent process.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from src.gui.result_cache_queue import PriorityResultQueue, run_series
from src.i18n import REPO_ROOT

_PREF_PATH = REPO_ROOT / "config" / "app_preferences.json"
CACHE_OUTPUT_ROOT = REPO_ROOT / "output"
_PREFERENCE_KEY = "display_cache_memory_mib"
_DISK_PREFERENCE_KEY = "display_cache_disk_mib"
# 20 GiB keeps several corrected projects of about 20,000 points and 3,000
# frames (the corrected copy of one is about 3.5 GiB; each series whose view
# draws a derived component adds about 3 GiB) plus smaller projects (the
# author's choice, 2026-10-28).
_DEFAULT_DISK_LIMIT_MIB = 20480
_MAX_DISK_LIMIT_MIB = 65536


def load_memory_limit(path=None):
    """Zero selects min(25% available RAM, 4 GiB); positive values are MiB."""
    try:
        data = json.loads(Path(path or _PREF_PATH).read_text(encoding="utf-8"))
        value = int(data.get(_PREFERENCE_KEY, 0))
        return max(0, min(value, 65536))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def save_memory_limit(value, path=None):
    pref = Path(path or _PREF_PATH)
    try:
        data = json.loads(pref.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("preferences must be a JSON object")
    except FileNotFoundError:
        data = {}
    data[_PREFERENCE_KEY] = int(value)
    pref.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=pref.parent, prefix=".display_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(name, pref)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _validated_disk_limit(value):
    if type(value) is not int or not 0 <= value <= _MAX_DISK_LIMIT_MIB:
        raise ValueError("display disk limit must be an integer from 0 to 65536 MiB")
    return value


def load_disk_limit(path=None):
    """Return the reusable-copy limit in MiB; zero keeps no reusable copies."""
    try:
        data = json.loads(Path(path or _PREF_PATH).read_text(encoding="utf-8"))
        return _validated_disk_limit(data.get(_DISK_PREFERENCE_KEY, _DEFAULT_DISK_LIMIT_MIB))
    except (OSError, ValueError, TypeError, AttributeError):
        return _DEFAULT_DISK_LIMIT_MIB


def save_disk_limit(value, path=None):
    """Save a valid limit atomically, retaining every unrelated preference."""
    value = _validated_disk_limit(value)
    pref = Path(path or _PREF_PATH)
    try:
        data = json.loads(pref.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("preferences must be a JSON object")
    except FileNotFoundError:
        data = {}
    data[_DISK_PREFERENCE_KEY] = value
    pref.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=pref.parent, prefix=".display_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(name, pref)
    finally:
        if os.path.exists(name):
            os.unlink(name)


# The display components a result does not store but calculates from its
# properties (display_preparation.DERIVED_COMPONENTS): principal strains and
# angle, thickness strain, equivalent shear. The view prepares them for a
# whole series (raw, filtered, corrected or converted) only while it draws
# one of them; the correction and the strain conversion do not make them.
DERIVED_COMPONENTS = ("e1", "e2", "theta_p", "ezz", "ezz_finite", "gamma_eq")


def attach_components(result, components):
    """Keep prepared views with their result, outside scientific dataclass fields.

    Components already attached stay unless ``components`` names them again:
    a correction that changes nothing returns the frame itself, with its
    stored components only, and must not drop the derived ones the frame's
    own series prepared. A result's fields never change, so both sets hold
    the same values.
    """
    existing = getattr(result, "_prepared_display_components", None)
    if existing:
        merged = dict(existing)
        merged.update(components)
        components = merged
    result._prepared_display_components = components
    return result


def has_derived_components(result):
    """Whether ``result`` carries its prepared derived components (all or none)."""
    values = getattr(result, "_prepared_display_components", None)
    return values is not None and all(name in values for name in DERIVED_COMPONENTS)


def component(result, name):
    values = getattr(result, "_prepared_display_components", None)
    if values is not None and name in values:
        return values[name]
    return getattr(result, name)


def series_concurrency(service):
    """How many items a series worker may hand to ``service`` at once.

    Returns ``(takers, priority_taker)``: one speculative taker per
    speculative lane, plus a display-only taker when the service keeps a
    reserve lane. Without a service (or with one lane) this is the original
    single loop.
    """
    lanes = int(getattr(service, "lane_count", 1) or 1)
    speculative = int(getattr(service, "speculative_lanes", lanes) or 1)
    return max(1, speculative), lanes > speculative


def series_queue(results, service):
    """The priority queue for a series worker that uses ``service``.

    A display token attached to an item the service already holds wakes the
    service, so its reserve lane re-reads the item's priority at once.
    """
    lanes = int(getattr(service, "lane_count", 1) or 1)
    notify = getattr(service, "notify_promotion", None)
    return PriorityResultQueue(results, hold_series_for_display=lanes <= 1,
                               on_promoted=notify if callable(notify) else None)


def create_preparation_service(cache_root, **kwargs):
    """Apply the shared disk policy to every GUI preparation entry point."""
    from src.gui.display_cache_policy import get_cache_policy
    from src.gui.display_preparation import DisplayPreparationService
    limit = load_disk_limit() * 1024 ** 2
    policy = get_cache_policy(CACHE_OUTPUT_ROOT, limit)
    return DisplayPreparationService(cache_root, persist=limit > 0,
                                     cache_policy=policy, **kwargs)


def request_disk_cache_cleanup():
    from src.gui.display_cache_policy import get_cache_policy
    get_cache_policy(CACHE_OUTPUT_ROOT, load_disk_limit() * 1024 ** 2).request_cleanup()


def apply_disk_limit(value_mib):
    """Give the running policy a newly saved limit; a change starts cleanup.

    Whether a service keeps copies at all (0) is still decided when the
    next service is created.
    """
    from src.gui.display_cache_policy import get_cache_policy
    return get_cache_policy(CACHE_OUTPUT_ROOT, _validated_disk_limit(value_mib) * 1024 ** 2)


def prepare_frame(worker, raw, operation, settings):
    """Called only by an adapter thread; no arrays cross the GUI event loop."""
    if worker._preparation_service is None:
        worker._preparation_service = create_preparation_service(
            CACHE_OUTPUT_ROOT / "display" / "display_cache")
        worker._owns_preparation_service = True
    indices = worker._display_indices
    in_series = id(raw) in indices
    stop = getattr(worker, "_stop_requested", None)
    if stop is None:
        stop = ((lambda: worker._cancel) if operation == "correction"
                else worker.isInterruptionRequested)
    prepared = worker._preparation_service.prepare(
        raw, operation=operation, settings=settings,
        series_key=(operation, id(worker), None if in_series else id(raw)),
        frame_index=indices.get(id(raw), 0),
        frame_count=len(worker._results) if in_series else 1,
        is_cancelled=stop,
        priority=worker.queue.current_is_priority(raw),
        # A speculative item the viewer starts waiting for is promoted in
        # the service queue instead of being requested a second time.
        priority_check=lambda: worker.queue.current_is_priority(raw),
    )
    return attach_components(prepared.result, prepared.components)


class DisplayComponentsWorker(QThread):
    """Prepare properties of already computed results without filtering again."""

    frame_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, results, service, generation, parent=None):
        super().__init__(parent)
        self._results = list(results)
        self._service = service
        self._generation = generation
        self.queue = series_queue(results, service)
        self._indices = {id(r): i for i, r in enumerate(results)}
        self._series_key = ("identity", generation, tuple(self._indices))
        # Set by the window while its view draws this series; such a
        # preparation stops once the view draws other frames.
        self.prepares_view = False
        self._interruption_requested = False

    def requestInterruption(self):
        self._interruption_requested = True
        super().requestInterruption()
        self.queue.wake()

    def isInterruptionRequested(self):
        """Stays true once requested, also after the thread has finished.

        QThread reports false again once its thread has finished, while the
        window still lists the worker until the queued ``finished`` slot runs.
        Such a stopped worker must not count as preparing its series: a view
        that returns to the series in that moment starts a new preparation.
        """
        return self._interruption_requested or super().isInterruptionRequested()

    def run(self):
        try:
            takers, priority_taker = series_concurrency(self._service)

            def compute(raw):
                return self._service.prepare(
                    raw, operation="identity", series_key=self._series_key,
                    frame_index=self._indices.get(id(raw), 0),
                    frame_count=len(self._results),
                    is_cancelled=self.isInterruptionRequested,
                    priority=self.queue.current_is_priority(raw),
                    priority_check=lambda: self.queue.current_is_priority(raw),
                )

            def on_item(raw, _count):
                self.frame_ready.emit((raw, self.queue.completed_token(raw)))

            error = run_series(
                self.queue, compute, stop=self.isInterruptionRequested, on_item=on_item,
                concurrency=takers, priority_taker=priority_taker, name="display-components")
            if error is not None:
                raise error
        except Exception as exc:
            if not self.isInterruptionRequested():
                from src.gui.user_errors import PREVIEW, user_error_message
                self.failed.emit(user_error_message(exc, context=PREVIEW))
