"""The notice stays up while the whole corrected series is being calculated.

With ``Apply correction`` on, changing a correction setting recalculates every
frame. The viewport notice and its count appear DISPLAY_NOTICE_DELAY_MS after
that calculation began and stay until it ends, whatever the displayed frame
waits for, instead of appearing only while the displayed frame itself waits.
The correction and finite-strain calculations run through the controlled
adapter seam of test_interactive_result_preparation.py; gates hold chosen
frames, and visibility is recorded from the widgets' own show/hide events.
"""
from __future__ import annotations

import time

import pytest
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtTest import QTest

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import recompute_result_strain_measure
from src.gui import app_window
from src.i18n import tr
from tests.test_interactive_result_preparation import _reference_preparation, _until
from tests.test_preparation_notice_stability import (
    _Gate, _VisibilityLog, _frame, _observe_for, _observe_until, _select, _series,
    _settle_workers, _start_movement, _stop_movement,
)

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)

CORRECTION_LABEL = tr("補正: {done}/{total} 枚 (%p%)").split("{")[0]
CONVERSION_LABEL = tr("ひずみ変換: {done}/{total} 枚 (%p%)").split("{")[0]


def _change_threshold(w, step=.1):
    spin = w._spin_corr_threshold
    spin.setValue(round(spin.value() + step, 2))


def _held_series(w, monkeypatch, count=12, **gates):
    """A corrected heat map whose next correction holds every frame.

    The displayed frame passes once, so only the rest of the series waits.
    """
    raw, playback = _series(w, monkeypatch, count=count)
    _settle_workers(w)
    correction = _Gate(apply_correction_to_result)
    correction.hold_all()
    correction.release(raw[0])
    _reference_preparation(monkeypatch, correction=correction, **gates)
    return raw, playback, correction


def _notice_visible(w):
    notice, bar = w._viewport._preparation_notice, w._viewport._preparation_progress
    return not notice.isHidden() and not bar.isHidden()


def _assert_notice_ended(w):
    assert w._viewport.preparation_message() == ""
    assert w._viewport._preparation_progress.isHidden()
    assert not w._display_progress_timer.isActive()
    assert not w._series_notice_delay_timer.isActive()
    assert w._series_notice_started is None


def _finish(w, *gates):
    for gate in gates:
        gate.open()
    _settle_workers(w)


def test_notice_stays_until_the_whole_corrected_series_ends(main_window, monkeypatch):
    """1: one setting change shows the notice once, until the series ends."""
    w = main_window
    raw, _playback, gate = _held_series(w, monkeypatch)
    log = _VisibilityLog(w)
    bar = w._viewport._preparation_progress
    try:
        changed = time.monotonic()
        _change_threshold(w)
        # The displayed frame alone was calculated; the series still runs.
        _until(lambda: w._presented_frame_index == 0 and gate.count() >= 2)
        _until(lambda: _notice_visible(w))
        assert log.first_shown("notice") - changed >= app_window.DISPLAY_NOTICE_DELAY_MS / 1000 - .01
        assert w._viewport.preparation_message() == tr("計算中")
        assert bar.maximum() == len(raw) and bar.format().startswith(CORRECTION_LABEL)
        # Nothing the view waits for: the notice stays for the series alone.
        _until(lambda: w._pending_playback_display is None)
        _observe_for(app_window.DISPLAY_NOTICE_LINGER_MS + 300,
                     lambda: _notice_visible(w) or pytest.fail("the notice blinked"))
        gate.open()
        _until(lambda: w._viewport.preparation_message() == "", timeout=10000)
        assert w._subset_dialog_corrected_cache[0] == w._corrected_dialog_cache_key(raw)
        _assert_notice_ended(w)
        assert log.changes("notice") == [True, False]
        assert log.changes("bar") == [True, False]
    finally:
        log.close()
        _finish(w, gate)


def test_replaced_series_keeps_the_notice_and_restarts_its_count(main_window, monkeypatch):
    """2: three more changes replace the worker; the notice never hides."""
    w = main_window
    raw, _playback, gate = _held_series(w, monkeypatch)
    log = _VisibilityLog(w)
    bar = w._viewport._preparation_progress
    try:
        _change_threshold(w)
        _until(lambda: _notice_visible(w))
        for _ in range(3):
            _change_threshold(w)
            # The held worker is being replaced; the new series counts from 0.
            assert _notice_visible(w)
            assert bar.value() == 0 and bar.format().startswith(CORRECTION_LABEL)
            assert w._series_notice_progress() == ("correction", 0, len(raw))
            _observe_for(80, lambda: _notice_visible(w) or pytest.fail("the notice blinked"))
        assert log.changes("notice") == [True]
        gate.open()
        _until(lambda: w._viewport.preparation_message() == "", timeout=10000)
        assert w._subset_dialog_corrected_cache[0] == w._corrected_dialog_cache_key(raw)
        _assert_notice_ended(w)
        assert log.changes("notice") == [True, False]
    finally:
        log.close()
        _finish(w, gate)


def test_raw_view_shows_the_running_correction_series(main_window, monkeypatch):
    """3: the uncorrected view, with correction on, shows the series too."""
    w = main_window
    raw, _playback, gate = _held_series(w, monkeypatch)
    _select(w._combo_display_mode, "heatmap_raw")
    w._update_display()
    log = _VisibilityLog(w)
    bar = w._viewport._preparation_progress
    try:
        _change_threshold(w)
        _until(lambda: _notice_visible(w))
        assert not w._display_needs_correction()
        assert bar.format().startswith(CORRECTION_LABEL)
        assert bar.toolTip() == tr("補正前の表示へ切り替えても計算は続きます。")
        _observe_for(300, lambda: _notice_visible(w) or pytest.fail("the notice blinked"))
        gate.open()
        _until(lambda: w._viewport.preparation_message() == "", timeout=10000)
        _assert_notice_ended(w)
        assert log.changes("notice") == [True, False]
    finally:
        log.close()
        _finish(w, gate)


def test_series_prepared_while_correction_is_off_shows_no_notice(main_window, monkeypatch):
    """4: off, the series prepared ahead is silent; on shows it, off ends it."""
    w = main_window
    _raw, _playback = _series(w, monkeypatch)
    w._chk_correction.setChecked(False)
    _settle_workers(w)
    gate = _Gate(apply_correction_to_result)
    gate.hold_all()
    _reference_preparation(monkeypatch, correction=gate)
    log = _VisibilityLog(w)
    try:
        # As after an analysis or a project load: correction is off, and the
        # corrected series is prepared ahead in the background.
        with QSignalBlocker(w._spin_corr_threshold):
            _change_threshold(w)
        w._prewarm_corrected_results_cache()
        _until(lambda: w._corrected_worker is not None and gate.count() >= 1)
        QTest.qWait(app_window.DISPLAY_NOTICE_DELAY_MS + 250)
        assert log.events == [] and w._series_notice_progress() is None
        assert not w._display_progress_timer.isActive()
        # Turning correction on while it runs shows it.
        w._chk_correction.setChecked(True)
        assert w._corrected_worker is not None
        _until(lambda: _notice_visible(w))
        # Turning it off again hides it at once, though the series continues.
        w._chk_correction.setChecked(False)
        _assert_notice_ended(w)
        assert w._corrected_worker is not None
        assert log.changes("notice") == [True, False]
    finally:
        log.close()
        _finish(w, gate)


def test_short_series_never_shows_the_notice(main_window, monkeypatch):
    """5: a series finishing within the delay shows nothing."""
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=6)
    _settle_workers(w)
    # A delay longer than any run of this series keeps this independent of
    # machine speed: the series ends while its notice is still due.
    monkeypatch.setattr(app_window, "DISPLAY_NOTICE_DELAY_MS", 60000)
    log = _VisibilityLog(w)
    try:
        _change_threshold(w)
        _until(lambda: w._series_notice_delay_timer.isActive())
        _until(lambda: w._subset_dialog_corrected_cache is not None
               and w._subset_dialog_corrected_cache[0] == w._corrected_dialog_cache_key(raw))
        QTest.qWait(100)
        assert log.events == []
        _assert_notice_ended(w)
    finally:
        log.close()
        _settle_workers(w)


def test_corrected_view_goes_on_with_the_conversion_count(main_window, monkeypatch):
    """6: in a corrected view the conversion follows without hiding the notice."""
    w = main_window
    strain = _Gate(recompute_result_strain_measure)
    raw, _playback = _series(w, monkeypatch, count=10)
    _select(w._combo_strain_measure, "true")
    w._update_display()
    _settle_workers(w)
    assert w._strain_recompute_required() and w._display_needs_correction()
    correction = _Gate(apply_correction_to_result)
    correction.hold_all()
    strain.hold_all()
    _reference_preparation(monkeypatch, correction=correction, strain=strain)
    notice, bar = w._viewport._preparation_notice, w._viewport._preparation_progress
    log = _VisibilityLog(w)
    formats = []

    def observe():
        if formats or not notice.isHidden():
            assert not notice.isHidden() and not bar.isHidden()
            if not formats or formats[-1] != bar.format():
                formats.append(bar.format())

    try:
        _change_threshold(w)
        _observe_until(lambda: not notice.isHidden(), observe)
        _observe_for(100, observe)
        correction.open()
        # The displayed frame keeps priority over the series until it is
        # shown, so its own conversion passes first.
        _observe_until(lambda: w._cached_corrected_display_result(raw[0]) is not None
                       and strain.has_entered(w._cached_corrected_display_result(raw[0])),
                       observe, timeout=10000)
        strain.release(w._cached_corrected_display_result(raw[0]))
        _observe_until(lambda: w._pending_playback_display is None, observe, timeout=10000)
        _observe_until(lambda: bar.format().startswith(CONVERSION_LABEL), observe,
                       timeout=10000)
        assert w._series_notice_progress()[0] == "conversion"
        _observe_for(100, observe)
        strain.open()
        _until(lambda: notice.isHidden(), timeout=10000)
        assert formats[0].startswith(CORRECTION_LABEL)
        assert formats[-1].startswith(CONVERSION_LABEL)
        assert log.changes("notice") == [True, False]
        assert log.changes("bar") == [True, False]
        _assert_notice_ended(w)
    finally:
        log.close()
        _finish(w, correction, strain)


def test_raw_view_notice_ends_with_the_correction_not_the_conversion(
        main_window, monkeypatch):
    """6: in an uncorrected view the conversion of the corrected series is silent."""
    w = main_window
    strain = _Gate(recompute_result_strain_measure)
    raw, _playback = _series(w, monkeypatch, count=10)
    _select(w._combo_display_mode, "heatmap_raw")
    _select(w._combo_strain_measure, "true")
    w._update_display()
    _settle_workers(w)
    correction = _Gate(apply_correction_to_result)
    correction.hold_all()
    strain.hold_all()
    _reference_preparation(monkeypatch, correction=correction, strain=strain)
    log = _VisibilityLog(w)
    try:
        _change_threshold(w)
        _until(lambda: _notice_visible(w))
        correction.open()
        _until(lambda: w._viewport.preparation_message() == "", timeout=10000)
        # The corrected series is still being converted, without a notice.
        assert w._subset_dialog_corrected_cache[0] == w._corrected_dialog_cache_key(raw)
        assert w._strain_cache_worker is not None
        _assert_notice_ended(w)
        QTest.qWait(300)
        assert log.changes("notice") == [True, False]
    finally:
        log.close()
        _finish(w, correction, strain)


@pytest.mark.parametrize("event", ["failure", "batch", "close"])
def test_failure_batch_or_close_ends_the_series_notice(main_window, monkeypatch, event):
    """7: these end the notice at once and stop its timers."""
    w = main_window
    raw, _playback, gate = _held_series(w, monkeypatch)
    log = _VisibilityLog(w)
    try:
        _change_threshold(w)
        _until(lambda: _notice_visible(w))
        if event == "failure":
            w._on_corrected_worker_failed("controlled failure")
        elif event == "batch":
            monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
            w._on_batch_execution_active_changed(True)
        else:
            gate.open()  # the close waits for the cancelled worker
            assert w._prepare_close_caches()
        _assert_notice_ended(w)
        gate.open()
        _until(lambda: w._corrected_worker is None, timeout=10000)
        QTest.qWait(app_window.DISPLAY_NOTICE_DELAY_MS + 100)
        # Nothing relights it afterwards.
        assert log.changes("notice") == [True, False]
        _assert_notice_ended(w)
    finally:
        log.close()
        _finish(w, gate)


@pytest.mark.parametrize("movement", ["slider", "playback"])
def test_movement_with_a_running_series_shows_the_notice_once(
        main_window, monkeypatch, movement):
    """8: waits during a drag or replay and the series share one notice."""
    w = main_window
    raw, playback = _series(w, monkeypatch, count=16)
    _settle_workers(w)
    gate = _Gate(apply_correction_to_result)
    targets = [2, 4, 6, 8]
    # The last frame keeps the series incomplete after the movement.
    gate.hold(*(raw[index] for index in targets), raw[15])
    _reference_preparation(monkeypatch, correction=gate)
    notice = w._viewport._preparation_notice
    log = _VisibilityLog(w)
    seen = []

    def visible():
        if seen or not notice.isHidden():
            seen.append(True)
            assert _notice_visible(w)

    try:
        _start_movement(w, playback, movement)
        for number, index in enumerate(targets):
            w._on_playback_frame(index, _frame(index))
            if number == 0:
                _until(lambda: not notice.isHidden())
            _observe_until(lambda: gate.has_entered(raw[index]), visible)
            _observe_for(20, visible)
            gate.release(raw[index])
            _observe_until(lambda: w._presented_frame_index == index, visible)
            _observe_for(30, visible)
        _stop_movement(w, playback, movement)
        # The series still runs, so stopping keeps the notice.
        _observe_for(app_window.DISPLAY_NOTICE_LINGER_MS + 200, visible)
        assert w._series_notice_progress() is not None
        gate.release(raw[15])
        _until(notice.isHidden, timeout=10000)
        assert log.changes("notice") == [True, False]
        assert log.changes("bar") == [True, False]
        _assert_notice_ended(w)
    finally:
        log.close()
        _finish(w, gate)


@pytest.mark.parametrize("name,keys_typed,expected", [
    ("_spin_corr_threshold", ["3", "{dp}", "4", "5"], 3.45),
    ("_spin_corr_window", ["5", Qt.Key_Backspace, "6"], 6),
])
def test_typing_a_correction_value_restarts_the_series_once(
        main_window, monkeypatch, name, keys_typed, expected):
    """b4: typing restarts nothing until Enter; arrows and setValue as before."""
    w = main_window
    _raw, _playback = _series(w, monkeypatch, count=6)
    _settle_workers(w)
    keys = []

    def start(_results, key, **_kwargs):
        if key not in keys:
            keys.append(key)

    monkeypatch.setattr(w, "_start_corrected_results_worker", start)
    spin = getattr(w, name)
    assert spin.isEnabled() and not spin.keyboardTracking()
    spin.lineEdit().selectAll()
    for key in keys_typed:
        if isinstance(key, str):
            QTest.keyClicks(spin, key.format(dp=spin.locale().decimalPoint()))
        else:
            QTest.keyClick(spin, key)
    # Each digit typed would have been a value of its own.
    assert keys == [] and spin.value() != expected
    QTest.keyClick(spin, Qt.Key_Return)
    assert spin.value() == pytest.approx(expected)
    assert len(keys) == 1
    # Arrows and programmatic values restart it at each step, as before.
    QTest.keyClick(spin, Qt.Key_Up)
    QTest.keyClick(spin, Qt.Key_Up)
    assert len(keys) == 3
    spin.setValue(spin.minimum())
    assert len(keys) == 4


def test_filtered_view_keeps_one_notice_until_its_result_is_shown(main_window, monkeypatch):
    """9: choosing the filtered view while the corrected series is recalculated.

    The notice shows the correction count while the filter waits for that
    series, then the filter stage without a bar, and hides once, when the
    filtered result is shown.
    """
    from src.core import temporal_filter

    w = main_window
    raw, _playback, gate = _held_series(w, monkeypatch)
    w._chk_tf_median.setChecked(True)
    real_filter = temporal_filter.apply_temporal_filter
    filter_gate = _Gate(lambda results, *a, **k: real_filter(results, *a, **k))
    filter_gate.hold_all()
    monkeypatch.setattr(temporal_filter, "apply_temporal_filter",
                        lambda results, *a, **k: filter_gate(results, *a, **k))
    notice, bar = w._viewport._preparation_notice, w._viewport._preparation_progress
    log = _VisibilityLog(w)
    stages = []

    def observe():
        if stages or not notice.isHidden():
            assert not notice.isHidden(), "the notice blinked"
            progress = w._series_notice_progress()
            stage = progress[0] if progress else None
            if not stages or stages[-1] != stage:
                stages.append(stage)

    try:
        _change_threshold(w)
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_filtered"))
        _observe_until(lambda: w._tfilter_waiting_key is not None, observe, timeout=10000)
        _observe_until(lambda: _notice_visible(w), observe)
        assert bar.format().startswith(CORRECTION_LABEL)
        _observe_for(100, observe)
        gate.open()
        # The filter runs on the complete corrected series; it has no count.
        _observe_until(lambda: filter_gate.count() >= 1, observe, timeout=10000)
        _observe_until(lambda: w._series_notice_progress() == ("filter", 0, 0), observe)
        assert bar.isHidden() and not notice.isHidden()
        assert w._viewport.preparation_message() == tr("計算中")
        _observe_for(100, observe)
        filter_gate.open()
        _until(lambda: notice.isHidden(), timeout=10000)
        assert w._selected_display_mode() == "heatmap_filtered"
        assert w._tfilter_cache_valid()
        assert stages[0] == "correction" and stages[-1] == "filter"
        assert log.changes("notice") == [True, False]
        assert log.changes("bar") == [True, False]
        _assert_notice_ended(w)
    finally:
        log.close()
        filter_gate.open()
        _finish(w, gate)
        _until(lambda: w._tfilter_worker is None, timeout=10000)
