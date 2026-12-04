"""Frames ahead of a moving view are prepared on idle lanes before the series.

The correction and finite-strain workers run through the controlled adapter
seam of test_interactive_result_preparation.py; gates hold chosen frames so
the order in which the takers enter the calculation can be observed. The
window's service has three lanes (two speculative takers and one display
taker, see conftest), so the lookahead window holds four frames.
"""
from __future__ import annotations

import statistics
import time

import numpy as np
import pytest
from PySide6.QtTest import QTest

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import recompute_result_strain_measure
from tests.test_interactive_result_preparation import _reference_preparation, _until
from tests.test_preparation_notice_stability import (
    _Gate, _Movement, _frame, _select, _series, _settle_workers,
)


class _Replay(_Movement):
    """Replay with a source-frame step and loop setting, like PlaybackController."""

    def __init__(self, count, step=1, loop=True):
        super().__init__(count)
        self.step = step
        self._loop = loop

    def effective_step(self):
        return self.step

    def loop(self):
        return self._loop


def _entered_indices(gate, raw):
    indices = [next((i for i, r in enumerate(raw) if r is item), None) for item in gate.entered]
    return sorted(index for index in indices if index is not None)


def test_replay_lookahead_follows_step_and_loop(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    playback = _Replay(12, step=3, loop=True)
    monkeypatch.setattr(w, "_playback", playback)
    playback.playing = True
    assert w._display_lookahead_count() == 2  # no service yet: nothing to prepare
    w._get_display_preparation_service()      # three lanes (conftest), no child yet
    assert w._display_lookahead_count() == 4
    # Replay order from frame 4 with step 3: 7, 10, then back to 0 and 3.
    assert w._display_lookahead_indices(4) == [7, 10, 0, 3]
    playback._loop = False
    assert w._display_lookahead_indices(10) == []
    assert w._display_lookahead_indices(4) == [7, 10]
    playback._loop = True
    gate = _Gate(apply_correction_to_result)
    gate.hold_all()
    _reference_preparation(monkeypatch, correction=gate)
    try:
        w._on_playback_frame(4, _frame(4))
        assert [index for index, _raw in w._display_lookahead] == [7, 10, 0, 3]
        # The display taker holds frame 4; the two speculative takers hold
        # the next replay frames instead of the start of the series.
        _until(lambda: gate.count() == 3)
        assert _entered_indices(gate, raw) == [4, 7, 10]
        gate.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
        # The next replay frame is already being prepared: its request
        # attaches to that calculation instead of starting a new one.
        w._on_playback_frame(7, _frame(7))
        assert w._pending_playback_display[2] == 7
        QTest.qWait(50)
        assert gate.count() == 3
        gate.release(raw[7])
        _until(lambda: w._presented_frame_index == 7)
        assert [index for index, _raw in w._display_lookahead] == [10, 0, 3, 6]
        _until(lambda: gate.count() == 4)
        assert _entered_indices(gate, raw) == [3, 4, 7, 10]
    finally:
        gate.open()
        _settle_workers(w)
    expected = apply_correction_to_result(
        raw[10], w._correction_params().__class__(**{**vars(w._correction_params()), "enabled": True}),
        w._render_step_size(), displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
        strain_window=w._spin_strain_window.value(), disp_reg_lambda=w._disp_reg_lambda_value(),
        measure=w._result_strain_measure())
    actual = w._cached_corrected_display_result(raw[10])
    np.testing.assert_array_equal(actual.displacements, expected.displacements)


def test_drag_lookahead_follows_the_movement_direction(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    w._get_display_preparation_service()
    w._slider_frame.setSliderDown(True)
    try:
        assert w._display_lookahead_indices(6) == [7, 8, 9, 10, 5, 4]
        # Moving backwards: ahead means lower indices, two frames behind too.
        assert w._display_lookahead_indices(4) == [3, 2, 1, 0, 5, 6]
        assert w._display_lookahead_indices(1) == [0, 2, 3]
        gate = _Gate(apply_correction_to_result)
        gate.hold_all()
        _reference_preparation(monkeypatch, correction=gate)
        try:
            w._on_playback_frame(8, _frame(8))
            w._display_lookahead_previous = 8
            _until(lambda: gate.count() == 3)
            assert _entered_indices(gate, raw) == [8, 9, 10]
        finally:
            gate.open()
    finally:
        w._slider_frame.setSliderDown(False)
        _settle_workers(w)


def test_stopped_view_prepares_only_the_neighbourhood(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    w._get_display_preparation_service()
    assert w._display_lookahead_indices(4) == [5, 3, 6, 2]
    assert w._display_lookahead_indices(0) == [1, 2]
    assert w._display_lookahead_indices(11) == [10, 9]


def test_corrected_lookahead_frames_are_converted_ahead(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    _select(w._combo_strain_measure, "true")
    assert w._strain_recompute_required()
    strain = _Gate(recompute_result_strain_measure)
    strain.hold_all()
    _reference_preparation(monkeypatch, strain=strain)
    w._slider_frame.setSliderDown(True)
    try:
        w._on_playback_frame(4, _frame(4))
        assert [index for index, _raw in w._display_lookahead] == [5, 6, 7, 8, 3, 2]
        # The displayed frame converts on the display taker; corrected
        # lookahead frames convert on the speculative takers as they appear.
        _until(lambda: strain.count() == 3, timeout=10000)
        bases = {index: w._cached_corrected_display_result(raw[index]) for index in (4, 5, 6)}
        assert all(base is not None for base in bases.values())
        assert all(strain.has_entered(base) for base in bases.values())
        assert w._presented_frame_index == 0
        strain.release(bases[4])
        _until(lambda: w._presented_frame_index == 4)
        worker = w._strain_cache_worker
        assert worker is not None and len(worker._results) == 1
        strain.release(bases[5])
        strain.release(bases[6])
        sig = w._strain_measure_params()
        _until(lambda: all(
            (w._strain_result_identity(bases[index]), "true", sig) in w._strain_measure_cache
            for index in (5, 6)))
        # Frame 5 is now served from the cache without any new conversion.
        before = strain.count()
        w._on_playback_frame(5, _frame(5))
        _until(lambda: w._presented_frame_index == 5)
        assert strain.count() >= before
        assert not any(
            item is bases[5] for item in strain.entered[before:])
    finally:
        strain.open()
        w._slider_frame.setSliderDown(False)
        _settle_workers(w)
    # Values equal the two-stage reference: correction, then conversion.
    sig = w._strain_measure_params()
    for index in (5, 6):
        base = w._cached_corrected_display_result(raw[index])
        expected = recompute_result_strain_measure(
            base, "true", step=sig[0], displacement_smoothing_sigma=sig[1],
            strain_window=sig[2], disp_reg_lambda=sig[3],
            source_measure=w._result_strain_measure())
        actual = w._select_result_for_mode(raw[index], "heatmap_corrected")
        np.testing.assert_array_equal(actual.exx, expected.exx)
        np.testing.assert_array_equal(actual.eyy, expected.eyy)


def test_lookahead_update_is_cheap_on_the_gui_thread(main_window, monkeypatch):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    _select(w._combo_strain_measure, "true")
    gate = _Gate(apply_correction_to_result)
    gate.hold_all()
    _reference_preparation(monkeypatch, correction=gate)
    w._slider_frame.setSliderDown(True)
    try:
        w._on_playback_frame(4, _frame(4))
        _until(lambda: gate.count() >= 1)
        durations = []
        for repeat in range(200):
            index = 2 + repeat % 8
            started = time.perf_counter()
            w._update_display_lookahead(index)
            durations.append(time.perf_counter() - started)
        median = statistics.median(durations) * 1e3
        assert median < 2.0, f"lookahead update took {median:.3f} ms (median)"
        print(f"lookahead update: median {median:.3f} ms, max {max(durations) * 1e3:.3f} ms")
    finally:
        gate.open()
        w._slider_frame.setSliderDown(False)
        _settle_workers(w)


@pytest.mark.parametrize("mode", ["heatmap_raw"])
def test_raw_view_conversion_lookahead_uses_the_series_worker(main_window, monkeypatch, mode):
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=12)
    _select(w._combo_display_mode, mode)
    _select(w._combo_strain_measure, "true")
    strain = _Gate(recompute_result_strain_measure)
    strain.hold_all()
    _reference_preparation(monkeypatch, strain=strain)
    w._slider_frame.setSliderDown(True)
    try:
        w._on_playback_frame(4, _frame(4))
        _until(lambda: strain.count() == 3)
        # Raw frames need no correction: the lookahead frames themselves are
        # converted next to the displayed one.
        assert _entered_indices(strain, raw) == [4, 5, 6]
        strain.release(raw[4])
        _until(lambda: w._presented_frame_index == 4)
    finally:
        strain.open()
        w._slider_frame.setSliderDown(False)
        _settle_workers(w)
