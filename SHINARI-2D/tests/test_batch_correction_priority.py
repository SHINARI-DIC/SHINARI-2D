"""Batch gets CPU priority; raw graphs and completed correction stay usable."""
from __future__ import annotations

import threading
import time

import numpy as np

from src.core.dic_engine import DICResult

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


def _results():
    xx, yy = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
    return [DICResult(
        displacements=np.stack((xx * 0.01 + i, yy * 0.02), axis=-1),
        correlation=np.ones_like(xx), exx=xx * 0, eyy=xx * 0, exy=xx * 0,
        grid_x=xx, grid_y=yy,
    ) for i in range(3)]


def _until(app, predicate):
    deadline = time.monotonic() + 10.0
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert predicate()


def test_batch_suspends_correction_and_resumes_after_releasing_ownership(
        main_window, app, monkeypatch):
    import src.core.correction as correction

    w = main_window
    raw = _results()
    snapshots = [r.displacements.copy() for r in raw]
    w._results = raw
    active = [False]
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: active[0])
    entered, release = threading.Event(), threading.Event()
    calls = []
    original = correction.apply_correction_to_result

    def pause_current_frame(*args, **kwargs):
        calls.append(args[0])
        entered.set()
        assert release.wait(10.0)
        return original(*args, **kwargs)

    from tests.test_interactive_result_preparation import _reference_preparation
    _reference_preparation(monkeypatch, correction=pause_current_frame)
    try:
        w._prewarm_corrected_results_cache()
        _until(app, entered.is_set)
        active[0] = True
        w._batch_panel.execution_active_changed.emit(True)
        assert w._corrected_worker_cancel_requested
        assert w._pending_corrected_worker_request is None
        # Both automatic preparation and an explicit corrected graph request
        # must refrain from scheduling more work during batch ownership.
        w._prewarm_corrected_results_cache()
        assert w._get_corrected_results_for_dialog(raw) is None
        assert w._pending_corrected_worker_request is None
        release.set()
        _until(app, lambda: w._corrected_worker is None)
        # One frame per speculative lane was in flight when the batch took
        # over; none of them is published.
        in_flight = len(calls)
        assert 1 <= in_flight <= w._display_preparation_service.speculative_lanes
        assert w._subset_dialog_corrected_cache is None
        assert w._results is raw
        for r, before in zip(raw, snapshots):
            np.testing.assert_array_equal(r.displacements, before)

        active[0] = False
        w._batch_panel.execution_active_changed.emit(False)
        _until(app, lambda: w._corrected_worker is None)
        assert len(calls) == in_flight + len(raw)  # canceled frames plus complete resumed series
        assert len(w._subset_dialog_corrected_cache[1]) == len(raw)
        assert w._get_corrected_results_for_dialog(raw) is w._subset_dialog_corrected_cache[1]
    finally:
        active[0] = False
        release.set()
        worker = w._corrected_worker
        if worker is not None:
            worker.cancel()
            assert worker.wait(10000)
            _until(app, lambda: w._corrected_worker is None)


def test_batch_preserves_ready_cache_and_raw_results(main_window, monkeypatch):
    w = main_window
    raw, corrected = _results(), _results()
    w._results = raw
    key = w._corrected_dialog_cache_key(raw)
    cache = (key, corrected)
    w._subset_dialog_corrected_cache = cache
    active = [True]
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: active[0])
    w._batch_panel.execution_active_changed.emit(True)
    assert w._get_corrected_results_for_dialog(raw) is corrected
    assert w._results is raw
    active[0] = False
    w._batch_panel.execution_active_changed.emit(False)
    assert w._subset_dialog_corrected_cache is cache
    assert w._corrected_worker is None


def test_batch_does_not_start_correction_from_new_requests(main_window, monkeypatch):
    w = main_window
    w._results = _results()
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    w._batch_panel.execution_active_changed.emit(True)
    w._prewarm_corrected_results_cache()
    assert w._get_corrected_results_for_dialog(w._results) is None
    assert w._corrected_worker is None
    assert w._pending_corrected_worker_request is None
