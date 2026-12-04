"""The display-wait notice neither flashes on short waits nor blinks between frames.

The real correction and finite-strain workers run through the controlled
adapter seam of test_interactive_result_preparation.py. Gates hold the
calculation of chosen frames, so each wait, presentation and next wait occurs
in a known order while the Qt event loop keeps running. Visibility is recorded
from the widgets' own ShowToParent/HideToParent events, which Qt sends every
time their explicit visibility changes, also for a window that is not shown.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QObject, QSignalBlocker
from PySide6.QtTest import QTest

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import recompute_result_strain_measure
from src.gui import app_window
from src.i18n import tr
from tests.test_interactive_result_preparation import (
    Playback, _prepare, _ready_components, _reference_preparation, _result, _until,
)

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


class _Movement(Playback):
    """Playback of ``count`` frames whose replay state the test switches."""

    def __init__(self, count):
        self.count = count
        self.playing = False

    def total(self):
        return self.count

    def is_playing(self):
        return self.playing


class _Gate:
    """Hold chosen calculations in the worker until the test releases them."""

    def __init__(self, function):
        self._function = function
        self._cond = threading.Condition()
        self._held = set()
        self._hold_all = False
        self._permits = 0
        self._released = set()
        self._open = False
        self.entered = []

    def __call__(self, raw, *args, **kwargs):
        with self._cond:
            self.entered.append(raw)
            self._cond.notify_all()
            deadline = time.monotonic() + 10
            while not self._may_run(raw):
                remaining = deadline - time.monotonic()
                assert remaining > 0, "test did not release a held calculation"
                self._cond.wait(remaining)
        return self._function(raw, *args, **kwargs)

    def _may_run(self, raw):
        if self._open:
            return True
        if id(raw) in self._held:
            return False
        if self._hold_all:
            if id(raw) in self._released:
                # Released by identity: with several lanes, other frames
                # (prepared ahead of the view) also wait here, so an
                # anonymous permit could go to one of them instead.
                self._released.discard(id(raw))
                return True
            if self._permits <= 0:
                return False
            self._permits -= 1
        return True

    def has_entered(self, raw):
        with self._cond:
            return any(value is raw for value in self.entered)

    def count(self):
        with self._cond:
            return len(self.entered)

    def hold(self, *results):
        with self._cond:
            self._held.update(id(result) for result in results)

    def hold_all(self):
        with self._cond:
            self._hold_all = True

    def release(self, raw):
        with self._cond:
            self._held.discard(id(raw))
            if self._hold_all:
                self._released.add(id(raw))
            self._cond.notify_all()

    def grant(self):
        with self._cond:
            self._permits += 1
            self._cond.notify_all()

    def open(self):
        with self._cond:
            self._open = True
            self._cond.notify_all()


class _VisibilityLog(QObject):
    """Record each explicit show/hide of the viewport notice and its bar."""

    def __init__(self, window):
        super().__init__()
        self.events = []
        self._watched = [("notice", window._viewport._preparation_notice),
                         ("bar", window._viewport._preparation_progress)]
        for _name, widget in self._watched:
            widget.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802 - Qt override
        kind = event.type()
        if kind in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            name = next((n for n, widget in self._watched if widget is obj), None)
            self.events.append((name, kind == QEvent.Type.ShowToParent, time.monotonic()))
        return False

    def changes(self, name):
        return [shown for widget, shown, _ in self.events if widget == name]

    def first_shown(self, name):
        return next(t for widget, shown, t in self.events if widget == name and shown)

    def close(self):
        for _name, widget in self._watched:
            widget.removeEventFilter(self)


def _frame(index):
    return np.full((120, 140, 3), index, np.uint8)


def _series(w, monkeypatch, count=12):
    """A corrected heat map of ``count`` frames with frame 0 presented."""
    _prepare(w, monkeypatch)
    raw = [_ready_components(_result(index * .1)) for index in range(count)]
    w._results = raw
    w._current_result = raw[0]
    playback = _Movement(count)
    monkeypatch.setattr(w, "_playback", playback)
    with QSignalBlocker(w._slider_frame):
        w._slider_frame.setRange(0, count - 1)
    _ready_components(w._correct_result_for_display(raw[0]))
    w._present_playback_frame(0, _frame(0), raw[0])
    assert w._presented_frame_index == 0 and w._pending_playback_display is None
    return raw, playback


def _select(combo, value):
    with QSignalBlocker(combo):
        combo.setCurrentIndex(combo.findData(value))


def _observe_until(predicate, observe, timeout=5000):
    """Like _until, calling ``observe`` after every event-loop turn."""
    deadline = time.monotonic() + timeout / 1000
    observe()
    while not predicate():
        assert time.monotonic() < deadline, "condition was not reached"
        QTest.qWait(2)
        observe()


def _observe_for(duration_ms, observe):
    deadline = time.monotonic() + duration_ms / 1000
    while time.monotonic() < deadline:
        QTest.qWait(2)
        observe()


def _start_movement(w, playback, movement):
    if movement == "slider":
        w._slider_frame.setSliderDown(True)
    else:
        playback.playing = True


def _stop_movement(w, playback, movement):
    if movement == "slider":
        w._slider_frame.setSliderDown(False)  # emits sliderReleased
    else:
        playback.playing = False
        w._update_play_button(False)  # what PlaybackController.pause() reports


def _settle_workers(w):
    w._slider_frame.setSliderDown(False)
    _until(lambda: w._corrected_worker is None and w._strain_cache_worker is None,
           timeout=10000)


def _single_waits_only(w, monkeypatch):
    """Leave out the notice of a whole-series calculation.

    These tests cover the displayed frame's own wait: with correction on,
    the corrected series that frame belongs to keeps the notice up until it
    ends (test_series_preparation_notice.py), which would hide whether the
    wait itself shows, keeps and ends the notice as intended.
    """
    monkeypatch.setattr(w, "_series_notice_progress", lambda: None)


def _status_log(w):
    w.statusBar().showMessage("baseline message")
    changes = []
    w.statusBar().messageChanged.connect(changes.append)
    return changes


def test_short_single_wait_never_shows_notice_or_bar(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    # A long delay keeps this independent of machine speed: the held frame
    # is presented long before it, and nothing may appear afterwards either.
    monkeypatch.setattr(app_window, "DISPLAY_NOTICE_DELAY_MS", 800)
    _single_waits_only(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    log = _VisibilityLog(w)
    statuses = _status_log(w)
    try:
        w._on_playback_frame(4, _frame(4))
        assert w._pending_playback_display[2] == 4
        _until(lambda: gate.has_entered(raw[4]))
        QTest.qWait(40)
        gate.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
        QTest.qWait(app_window.DISPLAY_NOTICE_DELAY_MS + 150)
        assert log.events == []
        assert w._viewport.preparation_message() == ""
        assert w._viewport._preparation_progress.isHidden()
        assert not w._display_notice_delay_timer.isActive()
        assert statuses == []
        assert w.statusBar().currentMessage() == "baseline message"
    finally:
        log.close()
        gate.open()
        _settle_workers(w)


def test_long_wait_shows_notice_with_the_correction_series_count(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    log = _VisibilityLog(w)
    bar = w._viewport._preparation_progress
    try:
        requested = time.monotonic()
        w._on_playback_frame(4, _frame(4))
        _until(lambda: not bar.isHidden())
        assert log.first_shown("notice") - requested >= app_window.DISPLAY_NOTICE_DELAY_MS / 1000
        assert w._viewport.preparation_message() == tr("計算中")
        worker = w._corrected_worker
        _until(lambda: bar.value() == worker.queue.completed_count)
        assert bar.maximum() == len(raw)
        assert bar.format() == tr("補正: {done}/{total} 枚 (%p%)").format(
            done=bar.value(), total=len(raw))
        assert w._pending_playback_display[2] == 4 and w._presented_frame_index == 0
        # The series notice can show the bar a moment before the wait writes
        # its status text (two timers started one after the other).
        _until(lambda: w.statusBar().currentMessage() == tr("補正後の表示を準備中…"))
        assert w.statusBar().currentMessage() == tr("補正後の表示を準備中…")
        assert w._display_progress_timer.isActive()
    finally:
        log.close()
        gate.open()
        _settle_workers(w)


def _consecutive_waits(w, raw, gate, targets, observe):
    """Wait -> presentation -> next wait, with the event loop running throughout."""
    notice = w._viewport._preparation_notice
    for number, index in enumerate(targets):
        w._on_playback_frame(index, _frame(index))
        assert w._pending_playback_display[2] == index
        if number == 0:
            _until(lambda: not notice.isHidden())
        _observe_until(lambda: gate.has_entered(raw[index]), observe)
        _observe_for(20, observe)
        assert w._presented_frame_index == (targets[number - 1] if number else 0)
        gate.release(raw[index])
        _observe_until(lambda: w._presented_frame_index == index, observe)
        # The next input follows within the grace time; painting may run.
        _observe_for(30, observe)


@pytest.mark.parametrize("movement", ["slider", "playback"])
def test_consecutive_waits_keep_one_notice_visible(main_window, monkeypatch, movement):
    w = main_window
    raw, playback = _series(w, monkeypatch, count=14)
    _single_waits_only(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    targets = [2, 4, 6, 8, 10, 12]
    gate.hold(*(raw[index] for index in targets))
    _reference_preparation(monkeypatch, correction=gate)
    notice, bar = w._viewport._preparation_notice, w._viewport._preparation_progress
    log = _VisibilityLog(w)
    shown = []

    def visible():
        if shown or not notice.isHidden():
            shown.append(True)
            assert not notice.isHidden() and not bar.isHidden()

    try:
        _start_movement(w, playback, movement)
        _consecutive_waits(w, raw, gate, targets, visible)
        assert log.changes("notice") == [True]
        assert log.changes("bar") == [True]
        _stop_movement(w, playback, movement)
        # Stopping with nothing pending hides the lingering notice at once.
        assert notice.isHidden() and bar.isHidden()
        assert log.changes("notice") == [True, False]
        assert log.changes("bar") == [True, False]
        assert not w._display_notice_linger_timer.isActive()
    finally:
        log.close()
        gate.open()
        _settle_workers(w)


def test_one_status_text_per_wait_however_many_frames(main_window, monkeypatch):
    w = main_window
    raw, playback = _series(w, monkeypatch, count=12)
    gate = _Gate(apply_correction_to_result)
    targets = [2, 4, 6, 8, 10]
    gate.hold(*(raw[index] for index in targets))
    _reference_preparation(monkeypatch, correction=gate)
    statuses = _status_log(w)
    try:
        _start_movement(w, playback, "slider")
        _consecutive_waits(w, raw, gate, targets, lambda: None)
        # Five frame numbers, one unchanged text: no frame-by-frame rewrite.
        assert statuses == [tr("補正後の表示を準備中…")]
        _stop_movement(w, playback, "slider")
        assert statuses == [tr("補正後の表示を準備中…"), "baseline message"]
    finally:
        gate.open()
        _settle_workers(w)


def test_notice_hides_after_grace_time_when_no_next_wait_starts(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    _single_waits_only(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    notice = w._viewport._preparation_notice
    statuses = _status_log(w)
    try:
        w._slider_frame.setSliderDown(True)
        w._on_playback_frame(4, _frame(4))
        _until(lambda: not notice.isHidden())
        gate.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
        presented = time.monotonic()
        # Still dragging: the notice waits briefly for the next frame's wait.
        assert not notice.isHidden()
        _until(notice.isHidden, timeout=3000)
        assert time.monotonic() - presented >= app_window.DISPLAY_NOTICE_LINGER_MS / 1000 - .03
        assert w._viewport._preparation_progress.isHidden()
        assert statuses == [tr("補正後の表示を準備中…"), "baseline message"]
    finally:
        gate.open()
        _settle_workers(w)


def test_single_presentation_hides_notice_at_once(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    _single_waits_only(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    statuses = _status_log(w)
    try:
        w._on_playback_frame(4, _frame(4))
        _until(lambda: bool(w._viewport.preparation_message()))
        gate.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
        # Checked on the first loop turn that sees the image: no grace time.
        assert w._viewport.preparation_message() == ""
        assert w._viewport._preparation_progress.isHidden()
        assert not w._display_progress_timer.isActive()
        assert not w._display_notice_linger_timer.isActive()
        assert statuses == [tr("補正後の表示を準備中…"), "baseline message"]
    finally:
        gate.open()
        _settle_workers(w)


@pytest.mark.parametrize("series_running", [False, True])
def test_raw_switch_during_movement_hides_notice_and_stops_timers(
        main_window, monkeypatch, series_running):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    if not series_running:
        _single_waits_only(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    try:
        w._slider_frame.setSliderDown(True)
        w._on_playback_frame(4, _frame(4))
        _until(lambda: bool(w._viewport.preparation_message()))
        assert w._display_progress_timer.isActive()
        _select(w._combo_display_mode, "heatmap_raw")
        w._update_display()
        assert w._presented_frame_index == 4 and w._current_result is raw[4]
        assert not w._display_notice_delay_timer.isActive()
        assert not w._display_notice_linger_timer.isActive()
        if series_running:
            # Correction is on and its series (held at frame 4) continues:
            # the notice stays, now counting that series for the raw view.
            bar = w._viewport._preparation_progress
            assert w._viewport.preparation_message() == tr("計算中")
            assert not bar.isHidden() and bar.maximum() == len(raw)
            assert bar.format().startswith(tr("補正: {done}/{total} 枚 (%p%)").split("{")[0])
            assert w._display_progress_timer.isActive()
        else:
            assert w._viewport.preparation_message() == ""
            assert w._viewport._preparation_progress.isHidden()
            assert not w._display_progress_timer.isActive()
        # The raw view did not wait for, or stop, the held correction.
        assert w._corrected_worker is not None and gate.has_entered(raw[4])
    finally:
        gate.open()
        _settle_workers(w)


def test_conversion_and_correction_waits_keep_the_correction_count(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=10)
    _select(w._combo_strain_measure, "true")
    assert w._strain_recompute_required()
    correction = _Gate(apply_correction_to_result)
    strain = _Gate(recompute_result_strain_measure)
    # Frame 9 stays held, so the corrected series is incomplete throughout.
    correction.hold(*(raw[index] for index in (3, 5, 7, 9)))
    strain.hold_all()
    _reference_preparation(monkeypatch, correction=correction, strain=strain)
    notice, bar = w._viewport._preparation_notice, w._viewport._preparation_progress
    log = _VisibilityLog(w)
    correction_label = tr("補正: {done}/{total} 枚 (%p%)").split("{")[0]
    seen = []

    def observe():
        if seen or not notice.isHidden():
            assert not notice.isHidden() and not bar.isHidden()
            seen.append((bar.format(), bar.value(), bar.maximum()))

    try:
        w._slider_frame.setSliderDown(True)
        for number, index in enumerate((2, 3, 4, 5, 6, 7)):
            w._on_playback_frame(index, _frame(index))
            if index % 2:
                # Waits for correction first, then for conversion.
                _observe_until(lambda: correction.has_entered(raw[index]), observe)
                _observe_for(20, observe)
                correction.release(raw[index])
            # A corrected frame (even index) waits only for its conversion.
            # Frames ahead of the drag are converted as well; the wait ends
            # only when the displayed frame's own conversion is released.
            _observe_until(lambda: strain.has_entered(
                w._cached_corrected_display_result(raw[index])), observe)
            if number == 0:
                _until(lambda: not notice.isHidden())
            _observe_for(20, observe)
            assert w._presented_frame_index != index
            strain.release(w._cached_corrected_display_result(raw[index]))
            _observe_until(lambda: w._presented_frame_index == index, observe)
            _observe_for(20, observe)
        assert seen
        assert all(text.startswith(correction_label) for text, _value, _total in seen)
        values = [value for _text, value, _total in seen]
        assert values == sorted(values)
        assert {total for _text, _value, total in seen} == {len(raw)}
        assert log.changes("notice") == [True] and log.changes("bar") == [True]
    finally:
        log.close()
        correction.open()
        strain.open()
        _settle_workers(w)


def test_shown_count_survives_a_restarted_worker_but_not_new_settings(
        main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=8)

    class Queue:
        completed_count = 5

    class Worker:
        queue = Queue()

    monkeypatch.setattr(w, "_corrected_worker", Worker())
    monkeypatch.setattr(w, "_corrected_worker_key", w._corrected_dialog_cache_key(raw))
    monkeypatch.setattr(w, "_corrected_worker_cancel_requested", False)
    assert w._display_wait_progress() == ("correction", 5, 8)
    # A replacement worker for the same settings starts from a smaller count.
    Queue.completed_count = 1
    assert w._display_wait_progress() == ("correction", 5, 8)
    # So does the moment while the owner is being replaced.
    monkeypatch.setattr(w, "_corrected_worker_cancel_requested", True)
    assert w._display_wait_progress() == ("correction", 5, 8)
    # Changed correction settings are another series and count again.
    monkeypatch.setattr(w, "_corrected_worker_cancel_requested", False)
    with QSignalBlocker(w._spin_corr_threshold):
        w._spin_corr_threshold.setValue(w._spin_corr_threshold.value() + .5)
    monkeypatch.setattr(w, "_corrected_worker_key", w._corrected_dialog_cache_key(raw))
    Queue.completed_count = 2
    assert w._display_wait_progress() == ("correction", 2, 8)


def test_raw_view_counts_the_selected_measure_series_conversion(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=8)
    _select(w._combo_display_mode, "heatmap_raw")
    _select(w._combo_strain_measure, "true")
    strain = _Gate(recompute_result_strain_measure)
    strain.hold_all()
    _reference_preparation(monkeypatch, strain=strain)
    bar = w._viewport._preparation_progress
    try:
        w._request_raw_finite_strain_cache()
        _until(lambda: strain.count() >= 1)  # one held conversion per lane
        worker = w._strain_cache_worker
        assert len(worker._results) == len(raw)
        w._on_playback_frame(5, _frame(5))
        assert w._pending_playback_display[2] == 5
        _until(lambda: not bar.isHidden())
        assert bar.maximum() == len(raw)
        assert bar.value() == worker.queue.completed_count
        assert bar.format() == tr("ひずみ変換: {done}/{total} 枚 (%p%)").format(
            done=bar.value(), total=len(raw))
        assert w.statusBar().currentMessage() == tr("選択したひずみ測度の表示を準備中…")
    finally:
        strain.open()
        _settle_workers(w)


def test_single_frame_conversion_shows_the_notice_without_a_bar(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=8)
    _select(w._combo_display_mode, "heatmap_raw")
    _select(w._combo_strain_measure, "true")
    strain = _Gate(recompute_result_strain_measure)
    strain.hold_all()
    _reference_preparation(monkeypatch, strain=strain)
    bar = w._viewport._preparation_progress
    try:
        w._on_playback_frame(5, _frame(5))
        _until(lambda: strain.count() >= 1)  # the frame, plus lookahead on other lanes
        assert len(w._strain_cache_worker._results) == 1
        _until(lambda: bool(w._viewport.preparation_message()))
        assert bar.isHidden()
        assert w.statusBar().currentMessage() == tr("選択したひずみ測度の表示を準備中…")
        # Periodic refreshes keep it a notice without an indefinite bar.
        QTest.qWait(300)
        assert bar.isHidden() and w._viewport.preparation_message() == tr("計算中")
        assert (bar.minimum(), bar.maximum()) != (0, 0)
    finally:
        strain.open()
        _settle_workers(w)


def test_finite_progress_updates_the_restored_text_not_the_wait_text(
        main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch)
    gate = _Gate(apply_correction_to_result)
    gate.hold(raw[4])
    _reference_preparation(monkeypatch, correction=gate)
    w.statusBar().showMessage(
        tr('有限ひずみを全フレーム計算中… {current} / {total}').format(current=0, total=12))
    statuses = []
    w.statusBar().messageChanged.connect(statuses.append)
    wait_text = tr("補正後の表示を準備中…")
    try:
        w._on_playback_frame(4, _frame(4))
        _until(lambda: bool(w._viewport.preparation_message()))
        # The series notice can appear a moment before the wait writes its
        # status text (two timers started one after the other).
        _until(lambda: w.statusBar().currentMessage() == wait_text)
        assert w.statusBar().currentMessage() == wait_text
        for current in (1, 5, 9):
            w._on_raw_finite_strain_cache_progress(current, 12)
            assert w.statusBar().currentMessage() == wait_text
        gate.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
        latest = tr('有限ひずみを全フレーム計算中… {current} / {total}').format(
            current=9, total=12)
        assert w.statusBar().currentMessage() == latest
        assert statuses == [wait_text, latest]
    finally:
        gate.open()
        _settle_workers(w)


def test_finite_worker_reports_by_time_and_always_reports_completion(app, monkeypatch):
    from src.gui.app_window import _FiniteStrainCacheWorker
    _reference_preparation(monkeypatch)
    monkeypatch.setattr(app_window, "FINITE_STRAIN_PROGRESS_INTERVAL_S", 60.0)
    raw = [_result(index * .1) for index in range(6)]
    worker = _FiniteStrainCacheWorker(raw, "true", (10, 0.0, 1, 0.0), 0)
    progress = []
    worker.progress.connect(lambda done, total: progress.append((done, total)))
    worker.run()  # In this thread: every report is delivered immediately.
    assert progress == [(1, 6), (6, 6)]


class _ThreeLaneService:
    """Enough of a preparation service for the workers to use three takers."""
    lane_count = 3
    speculative_lanes = 2

    def notify_promotion(self):
        pass


def test_series_workers_never_report_a_smaller_count_after_a_larger_one(app, monkeypatch):
    from src.gui.app_window import _CorrectedResultsWorker, _FiniteStrainCacheWorker
    from src.core.correction import CorrectionParameters
    monkeypatch.setattr(app_window, "FINITE_STRAIN_PROGRESS_INTERVAL_S", 0.0)
    # Three takers store items concurrently; calculations of different
    # lengths finish out of order, so counts reach the workers out of order.
    delays = iter([0.0, 0.03, 0.0, 0.02, 0.0, 0.01] * 10)
    lock = threading.Lock()

    def uneven(function):
        def calculate(raw, *args, **kwargs):
            with lock:
                delay = next(delays, 0.0)
            time.sleep(delay)
            return function(raw, *args, **kwargs)
        return calculate

    _reference_preparation(monkeypatch, correction=uneven(apply_correction_to_result),
                           strain=uneven(recompute_result_strain_measure))
    raw = [_result(index * .1) for index in range(30)]
    corrected = _CorrectedResultsWorker(
        results=raw, params=CorrectionParameters(enabled=True), step_size=10, sigma=0.0,
        strain_window=1, disp_reg_lambda=0.0, source_measure="engineering",
        preparation_service=_ThreeLaneService())
    finite = _FiniteStrainCacheWorker(raw, "true", (10, 0.0, 1, 0.0), 0,
                                      preparation_service=_ThreeLaneService())
    for worker in (corrected, finite):
        progress = []
        worker.progress.connect(lambda done, total, p=progress: p.append((done, total)))
        # Started as in the window: every taker reports from its own thread
        # and the reports are queued to this thread in emission order.
        worker.start()
        try:
            _until(lambda: not worker.isRunning(), timeout=30000)
        finally:
            worker.wait(5000)
        QTest.qWait(50)
        counts = [done for done, _total in progress]
        assert counts == sorted(counts), counts      # never backwards
        assert len(counts) > 2 and progress[-1] == (len(raw), len(raw))
        assert len(worker.queue.completed()) == len(raw)


def test_finite_worker_reports_its_last_count_while_display_waits(app, monkeypatch):
    from src.gui.app_window import _FiniteStrainCacheWorker
    _reference_preparation(monkeypatch)
    interval = .3
    monkeypatch.setattr(app_window, "FINITE_STRAIN_PROGRESS_INTERVAL_S", interval)
    raw = [_result(index * .1) for index in range(6)]
    worker = _FiniteStrainCacheWorker(raw, "true", (10, 0.0, 1, 0.0), 0)
    progress = []
    worker.progress.connect(
        lambda done, total: progress.append((done, total, time.monotonic())))
    worker.queue.request(raw[3], "first displayed frame")
    worker.start()
    try:
        _until(lambda: len(progress) == 1)
        assert progress[0][:2] == (1, 6)
        worker.queue.resume()  # presented; the display keeps priority
        worker.queue.request(raw[4], "second displayed frame")
        _until(lambda: worker.queue.completed_count == 2)
        # Display priority stops the series here. The waiting worker still
        # reports this count once the interval has passed.
        _until(lambda: len(progress) == 2, timeout=3000)
        assert progress[1][:2] == (2, 6)
        assert progress[1][2] - progress[0][2] >= interval - .02
        assert worker.isRunning() and worker.queue.completed_count == 2
    finally:
        worker.requestInterruption()
        assert worker.wait(5000)
