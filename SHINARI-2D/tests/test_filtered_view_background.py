"""The filtered view calculates its result beside the user's work.

Choosing ［ヒートマップ（フィルタ後）］ with no current result starts the filter
over all results once the settings stay put; the window does not become busy,
and the source is drawn until the result arrives. These tests hold the filter
calculation with permits to fix the order of events, and check what the busy
flag no longer guards: changed settings, replaced results, an opened project,
closing, a failure, and the button sharing the same calculation.
"""
from __future__ import annotations

import dataclasses
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from src.gui import app_window as aw
from tests.test_display_correction_independence import (
    display_window, _select, _state, _wait_until,
)
from tests.test_filtered_display_availability import normal_window

DELAY_S = aw.TFILTER_AUTO_DELAY_MS / 1000


def _frames(count=8, offset=0.0):
    x, y = np.meshgrid(np.arange(5, dtype=float), np.arange(5, dtype=float))
    out = []
    for index in range(count):
        value = offset + index + .3 * (index % 3)
        u = np.full((5, 5), value)
        u[2, 2] = 100.0
        out.append(DICResult(
            displacements=np.stack((u, np.full((5, 5), 2 * value)), axis=-1),
            correlation=np.ones((5, 5)), exx=np.zeros((5, 5)),
            eyy=np.zeros((5, 5)), exy=np.zeros((5, 5)), grid_x=x, grid_y=y))
    return out


class _Permits:
    """Hold each filter calculation until the test grants it."""

    def __init__(self, monkeypatch):
        from src.core import temporal_filter
        self._real = temporal_filter.apply_temporal_filter
        self._permits = threading.Semaphore(0)
        self._open = threading.Event()
        self.inputs = []
        self.error = None
        monkeypatch.setattr(temporal_filter, "apply_temporal_filter", self._filter)

    def _filter(self, results, *args, **kwargs):
        self.inputs.append(results)
        deadline = 10.0
        while not self._open.is_set():
            if self._permits.acquire(timeout=.01):
                break
            deadline -= .01
            assert deadline > 0, "the test did not release a held filter calculation"
        if self.error is not None:
            raise self.error
        return self._real(results, *args, **kwargs)

    def grant(self, count=1):
        for _ in range(count):
            self._permits.release()

    def open(self):
        self._open.set()


@pytest.fixture
def background(normal_window, monkeypatch):
    window, starts = normal_window
    window._results = _frames()
    window._results_generation += 1
    # Every redraw goes through the view's own request, as _update_display does.
    monkeypatch.setattr(window, "_update_display", window._schedule_filtered_view_result)
    started = []
    real_start = aw._TemporalFilterWorker.start

    def record(worker, *args, **kwargs):
        started.append(worker)
        return real_start(worker, *args, **kwargs)

    monkeypatch.setattr(aw._TemporalFilterWorker, "start", record)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda _p, title, text, *a, **k: warnings.append((title, text)))
    permits = _Permits(monkeypatch)
    state = SimpleNamespace(window=window, starts=starts, started=started,
                            permits=permits, warnings=warnings)
    yield state
    permits.open()
    _wait_until(lambda: window._tfilter_worker is None)
    window._tfilter_auto_timer.stop()


def _corrected(window):
    raw = window._results
    step, sigma, strain_window, weight = window._strain_measure_params(raw[0])
    params = dataclasses.replace(window._correction_params(), enabled=True)
    return [apply_correction_to_result(
        r, params, step, sigma, strain_window=strain_window, disp_reg_lambda=weight,
        measure=window._result_strain_measure()) for r in raw]


def _idle(window):
    return (window._tfilter_worker is None and not window._tfilter_auto_timer.isActive()
            and window._tfilter_pending_restart is None)


@pytest.mark.parametrize("correction", [False, True])
def test_choosing_the_view_calculates_in_the_background(background, correction):
    w = background.window
    _state(w, correction, True)
    preset = w._preset_dict()

    _select(w, "heatmap_filtered")

    if correction:
        # Only the series of the display lanes is filtered; it is incomplete.
        _wait_until(lambda: w._tfilter_waiting_key is not None)
        QTest.qWait(int(DELAY_S * 1000) + 100)
        assert background.started == []
        corrected = _corrected(w)
        w._on_corrected_results_ready(w._corrected_dialog_cache_key(w._results), corrected)
    _wait_until(lambda: len(background.started) == 1)
    worker = background.started[0]
    # Nothing waits on it: not busy, no full-window overlay, controls usable.
    assert not w._is_busy() and w._io_thread is None
    assert w._busy.isHidden()
    assert w._combo_display_mode.isEnabled() and w._btn_tfilter_apply.isEnabled()
    assert w._spin_corr_threshold.isEnabled() is correction
    assert w._lbl_tfilter_status.text() == "ステータス: 計算中…"
    assert w._selected_display_mode() == (
        "heatmap_corrected" if correction else "heatmap_raw")
    # The filter is given a corrected series, never asked to correct.
    assert worker._correction_params is None
    expected_input = corrected if correction else w._results
    assert all(a is b for a, b in zip(worker._results, expected_input))
    assert (worker._detach_from is not None) is correction

    background.permits.grant()
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid()
    assert w._selected_display_mode() == "heatmap_filtered"
    assert w._combo_display_mode.currentData() == "heatmap_filtered"
    assert len(background.started) == 1
    assert w._preset_dict() == preset
    assert background.warnings == []


def test_typing_and_replay_start_one_calculation(background):
    w = background.window
    _state(w, False, True)
    _select(w, "heatmap_filtered")
    # Ten changes 50 ms apart: the calculation waits until they stop. No value
    # repeats, not even the one before them: the delay compares the settings at
    # two instants only, so a value that came back would look unchanged.
    for value in range(23, 3, -2):
        w._spin_tf_median_w.setValue(value)
        QTest.qWait(50)
    assert background.started == []
    _wait_until(lambda: len(background.started) == 1)
    key = w._tfilter_request_key
    assert key == w._tfilter_cache_key_now()
    # A replay redraws every frame while it runs: still one calculation.
    for _ in range(60):
        w._update_display()
        QTest.qWait(10)
    QTest.qWait(int(DELAY_S * 1000) + 100)
    assert len(background.started) == 1
    background.permits.grant()
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid() and w._tfilter_cache_key == key
    assert len(background.started) == 1


def test_a_result_for_changed_settings_is_discarded_and_recalculated(background):
    w = background.window
    _state(w, False, True)
    _select(w, "heatmap_filtered")
    _wait_until(lambda: len(background.started) == 1)
    first_key = w._tfilter_request_key

    w._spin_tf_median_w.setValue(5)
    new_key = w._tfilter_cache_key_now()
    assert new_key != first_key
    # One calculation at a time: the new one waits for the running one.
    _wait_until(lambda: w._tfilter_pending_restart is not None)
    assert len(background.started) == 1
    background.permits.grant()
    _wait_until(lambda: len(background.started) == 2)
    # The finished result belonged to the old settings and was not kept.
    assert w._tfilter_cache is None
    assert w._tfilter_request_key == new_key
    assert w._lbl_tfilter_status.text() == "ステータス: 計算中…"
    background.permits.grant()
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid() and w._tfilter_cache_key == new_key
    assert len(background.started) == 2


@pytest.mark.parametrize("event", ["analysis_start", "results", "project"])
def test_replaced_results_during_the_calculation_keep_nothing_old(
        background, tmp_path, event):
    w = background.window
    _state(w, False, True)
    _select(w, "heatmap_filtered")
    _wait_until(lambda: len(background.started) == 1)
    old_results = list(w._results)
    if event == "analysis_start":
        # What starting an analysis does to the session (_start_analysis).
        w._analysis_in_progress = True
        w._results_generation += 1
        w._results = []
        w._invalidate_tfilter_cache()
    elif event == "results":
        w._thread = SimpleNamespace(results=_frames(9, offset=5.0), execution_meta={},
                                    _loader=None)
        w._on_analysis_done(True)
        w._on_analysis_thread_finished_for_finite_cache()
        w._thread = None
    else:
        path = tmp_path / "other.dicproj"
        ProjectFile.save(str(path), preset=w._preset_dict(), results=_frames(9, offset=5.0),
                         reference_frame=np.zeros((64, 64, 3), dtype=np.uint8))
        w._loading_project_path = str(path)
        w._on_project_loaded(ProjectFile.load(str(path)))
    background.permits.open()
    _wait_until(lambda: _idle(w))
    QTest.qWait(int(DELAY_S * 1000) + 100)
    _wait_until(lambda: _idle(w))
    if event == "analysis_start":
        # Nothing starts while an analysis runs.
        assert len(background.started) == 1
        assert w._tfilter_cache is None
        w._analysis_in_progress = False
    else:
        # The old calculation's result was dropped; the view calculated the new one.
        assert w._tfilter_cache_valid()
        assert len(w._tfilter_cache) == len(w._results) == 9
        assert all(a is not b for a, b in zip(w._tfilter_cache, old_results))
        assert len(background.started) == 2
    assert background.warnings == []


def test_failed_automatic_calculation_is_quiet_and_not_retried(background):
    w = background.window
    _state(w, False, True)
    background.permits.open()
    background.permits.error = RuntimeError("controlled failure")

    _select(w, "heatmap_filtered")

    _wait_until(lambda: len(background.started) == 1)
    _wait_until(lambda: _idle(w))
    assert w._lbl_tfilter_status.text() == "ステータス: ✗ エラー"
    assert background.warnings == []
    for _ in range(5):
        w._update_display()
    QTest.qWait(int(DELAY_S * 1000) * 2)
    assert len(background.started) == 1
    # The button still reports why it failed.
    w._on_tfilter_apply_clicked()
    _wait_until(lambda: _idle(w) and len(background.started) == 2)
    assert [title for title, _ in background.warnings] == ["時系列フィルタ エラー"]
    # Other settings are tried again by themselves.
    background.permits.error = None
    w._spin_tf_median_w.setValue(5)
    _wait_until(lambda: len(background.started) == 3)
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid()


def test_the_button_uses_the_same_calculation_without_a_busy_overlay(
        background, monkeypatch):
    w = background.window
    _state(w, True, True)
    busy = []
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: busy.append(a))

    w._on_tfilter_apply_clicked()

    # It waits for the corrected series like the view does.
    assert w._tfilter_waiting_key == w._tfilter_cache_key_now()
    assert background.started == [] and busy == [] and not w._is_busy()
    w._on_corrected_results_ready(w._corrected_dialog_cache_key(w._results), _corrected(w))
    _wait_until(lambda: len(background.started) == 1)
    assert background.started[0]._correction_params is None
    background.permits.grant()
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid()
    # The view was not chosen, so nothing else started.
    assert w._combo_display_mode.currentData() == "heatmap_raw"
    assert len(background.started) == 1 and busy == []


def test_a_failed_corrected_series_ends_a_waiting_request(background):
    w = background.window
    _state(w, True, True)
    _select(w, "heatmap_filtered")
    _wait_until(lambda: w._tfilter_waiting_key is not None)
    key = w._tfilter_waiting_key
    w._corrected_worker_key = w._corrected_dialog_cache_key(w._results)

    w._on_corrected_worker_failed("controlled failure")

    assert w._tfilter_waiting_key is None and w._tfilter_failed_key == key
    assert w._lbl_tfilter_status.text() == "ステータス: ✗ エラー"
    QTest.qWait(int(DELAY_S * 1000) * 2)
    assert background.started == []
    # The view's own request reports nothing beyond the status.
    assert background.warnings == []


CORRECTION_FAILURE = ("補正後の結果を作れなかったため、フィルタを計算できませんでした。\n"
                      "［後処理 / 補正］の設定を変えてから、もう一度押してください。")


@pytest.mark.parametrize("when", ["before", "while_waiting"])
def test_the_button_reports_a_failed_corrected_series(background, when):
    w = background.window
    _state(w, True, True)
    key = w._corrected_dialog_cache_key(w._results)
    if when == "before":
        # The series failed earlier (shown only in the status bar).
        w._corrected_worker_failed_key = key
        w._on_tfilter_apply_clicked()
    else:
        w._on_tfilter_apply_clicked()
        assert w._tfilter_waiting_key is not None and w._tfilter_waiting_explicit
        w._corrected_worker_key = key
        w._on_corrected_worker_failed("controlled failure")

    assert background.warnings == [("時系列フィルタ エラー", CORRECTION_FAILURE)]
    assert w._tfilter_waiting_key is None
    assert w._lbl_tfilter_status.text() == "ステータス: ✗ エラー"
    QTest.qWait(int(DELAY_S * 1000) * 2)
    assert background.started == []


@pytest.mark.parametrize("origin", ["view", "button"])
def test_a_stopped_corrected_series_leaves_no_request_waiting(background, origin):
    """［中止］ stops the corrected series a filter request waits for.

    Nothing would complete or fail it any more: the filtered view asks for the
    series again by itself, and the button's request ends.
    """
    w = background.window
    _state(w, True, True)
    if origin == "view":
        _select(w, "heatmap_filtered")
        _wait_until(lambda: w._tfilter_waiting_key is not None)
    else:
        w._on_tfilter_apply_clicked()
        assert w._tfilter_waiting_key is not None
    asked = len(background.starts)

    w._on_busy_cancel()

    assert w._tfilter_waiting_key is None or origin == "view"
    if origin == "button":
        assert w._lbl_tfilter_status.text() == "ステータス: 未適用"
        QTest.qWait(int(DELAY_S * 1000) * 2)
        assert background.started == [] and len(background.starts) == asked
        assert w._tfilter_waiting_key is None
        return
    # The view asked for the corrected series again and waits for it.
    _wait_until(lambda: len(background.starts) > asked
                and w._tfilter_waiting_key == w._tfilter_cache_key_now())
    assert w._lbl_tfilter_status.text() == "ステータス: 計算中…"
    w._on_corrected_results_ready(w._corrected_dialog_cache_key(w._results), _corrected(w))
    _wait_until(lambda: len(background.started) == 1)
    background.permits.grant()
    _wait_until(lambda: _idle(w))
    assert w._tfilter_cache_valid()
    assert w._lbl_tfilter_status.text().startswith("ステータス: ✓")
    assert background.warnings == []


def test_closing_during_the_calculation_waits_and_leaves_no_thread(app, monkeypatch):
    """The real window: its own redraw starts the calculation; closing awaits it."""
    permits = _Permits(monkeypatch)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail(str(a)))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: pytest.fail(str(a)))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    window = aw.MainWindow()
    try:
        window._results = _frames()
        window._results_generation += 1
        _state(window, False, True)
        _select(window, "heatmap_filtered")
        window._update_display()
        _wait_until(lambda: window._tfilter_worker is not None
                    and window._tfilter_worker.isRunning())
        worker = window._tfilter_worker
        # The close waits for the filter (it cannot be interrupted).
        threading.Timer(.3, permits.grant).start()
        window._shell_force_close = True
        assert window.close()
        assert not worker.isRunning()
        assert window._tfilter_cache is None
        QTest.qWait(50)
        assert [t for t in window.findChildren(QThread) if t.isRunning()] == []
        assert not window._tfilter_auto_timer.isActive()
    finally:
        permits.open()
