"""Test background preparation of corrected results for time-series dialogs.

Checks cover cache reuse and invalidation, forced correction for dialog
requests, worker cancellation and ownership, failure display, and the
analysis-completion hook that requests cache preparation.
"""

from __future__ import annotations

import dataclasses
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QTimer

from src.core.correction import CorrectionParameters


def _synth_results(n=3, rows=6, cols=6):
    from src.core.dic_engine import DICResult
    rng = np.random.default_rng(11)
    out = []
    for _ in range(n):
        u = rng.standard_normal((rows, cols)).astype(np.float32)
        v = rng.standard_normal((rows, cols)).astype(np.float32)
        out.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=rng.standard_normal((rows, cols)).astype(np.float32),
            eyy=rng.standard_normal((rows, cols)).astype(np.float32),
            exy=rng.standard_normal((rows, cols)).astype(np.float32),
            grid_x=np.tile(np.arange(cols, dtype=np.float32), (rows, 1)),
            grid_y=np.tile(
                np.arange(rows, dtype=np.float32).reshape(-1, 1), (1, cols)),
            backend="test"))
    return out


def _wait_corrected_worker(w, app, timeout_ms=15000):
    # Automatic correction may start after the raw display has been fully prepared.
    _process_until(app, lambda: w._corrected_worker is not None
                   or w._subset_dialog_corrected_cache is not None,
                   timeout_s=timeout_ms / 1000.0)
    worker = w._corrected_worker
    if worker is None:
        return
    assert worker.wait(timeout_ms), "corrected worker did not finish in time"
    # `done` is queued to the GUI thread; deliver it.
    for _ in range(10):
        app.processEvents()


def _process_until(app, predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert predicate(), "expected GUI/worker event was not delivered"


def test_dialog_key_ignores_the_enabled_toggle(main_window, monkeypatch):
    """OFF and ON must address the same corrected series (it is forced on)."""
    w = main_window
    w._results = _synth_results()
    base = CorrectionParameters(enabled=True)
    monkeypatch.setattr(w, "_correction_params", lambda: base)
    key_on = w._corrected_dialog_cache_key(w._results)
    monkeypatch.setattr(
        w, "_correction_params",
        lambda: CorrectionParameters(enabled=False))
    key_off = w._corrected_dialog_cache_key(w._results)
    assert key_on == key_off


def test_dialog_key_tracks_generation_and_strain_params(main_window, monkeypatch):
    w = main_window
    w._results = _synth_results()
    monkeypatch.setattr(
        w, "_correction_params", lambda: CorrectionParameters(enabled=True))
    key0 = w._corrected_dialog_cache_key(w._results)
    w._results_generation += 1
    key1 = w._corrected_dialog_cache_key(w._results)
    assert key0 != key1, "replacing the results must invalidate the series"
    w._spin_strain_window.setValue(int(w._spin_strain_window.value()) + 2)
    key2 = w._corrected_dialog_cache_key(w._results)
    assert key2 != key1, "the strain window is consumed by the worker; key must track it"


def test_dialog_key_is_stable_for_a_shallow_series_copy(main_window,
                                                         monkeypatch):
    """Prewarm and dialog paths may wrap the same result objects in new lists."""
    w = main_window
    w._results = _synth_results()
    monkeypatch.setattr(
        w, "_correction_params", lambda: CorrectionParameters(enabled=True))

    assert w._corrected_dialog_cache_key(w._results) == (
        w._corrected_dialog_cache_key(list(w._results))
    )


def test_dialog_request_forces_correction_and_reuses_cache(
        main_window, app, monkeypatch):
    """Check the corrected backend suffix and cache reuse with correction disabled."""
    w = main_window
    raw = _synth_results()
    w._results = raw
    monkeypatch.setattr(
        w, "_correction_params",
        lambda: CorrectionParameters(enabled=False))

    got = w._get_corrected_results_for_dialog(raw)
    assert got is None, (
        "the first call must return before the corrected series is ready; "
        "the graph caller supplies explicitly labelled raw data meanwhile"
    )
    _wait_corrected_worker(w, app)

    cached = w._subset_dialog_corrected_cache
    assert cached is not None
    corrected = cached[1]
    assert len(corrected) == len(raw)
    assert all(r.backend.endswith("+corrected") for r in corrected), (
        "dialog results must be corrected even when the correction setting is disabled")

    # The second call is a synchronous cache hit.
    assert w._get_corrected_results_for_dialog(raw) is corrected


@pytest.mark.parametrize("enabled", [False, True])
def test_prewarm_fills_the_cache_silently(
        main_window, app, monkeypatch, enabled):
    w = main_window
    raw = _synth_results()
    w._results = raw
    monkeypatch.setattr(
        w, "_correction_params", lambda: CorrectionParameters(enabled=enabled))

    w._prewarm_corrected_results_cache()
    assert not w._busy.is_active(), "prewarm must not show a progress overlay"
    _wait_corrected_worker(w, app)
    assert w._subset_dialog_corrected_cache is not None

    # A dialog-results request reuses the cache without starting another worker.
    def _fail(*a, **k):
        raise AssertionError("a prewarmed request must not start a new worker")
    monkeypatch.setattr(w, "_start_corrected_results_worker", _fail)
    out = w._get_corrected_results_for_dialog(raw)
    assert out is w._subset_dialog_corrected_cache[1]
    assert all(r.backend.endswith("+corrected") for r in out)


def test_prewarm_and_dialog_request_leave_gui_responsive(
        main_window, app, monkeypatch):
    """A queued GUI event runs while correction is still computing."""
    import src.core.correction as correction

    w = main_window
    w._results = _synth_results()
    monkeypatch.setattr(
        w, "_correction_params",
        lambda: CorrectionParameters(enabled=False))
    entered = threading.Event()
    release = threading.Event()
    ticks = []
    real_apply = correction.apply_correction_to_result

    def paused_apply(*args, **kwargs):
        entered.set()
        assert release.wait(5.0), "test did not release correction worker"
        return real_apply(*args, **kwargs)

    from tests.test_interactive_result_preparation import _reference_preparation
    # Control the parent Qt adapter; the numerical process has its own real
    # spawn tests and cannot inherit this thread Event.
    _reference_preparation(monkeypatch, correction=paused_apply)
    try:
        w._prewarm_corrected_results_cache()
        _process_until(app, lambda: w._corrected_worker is not None)
        worker = w._corrected_worker
        assert worker is not None
        _process_until(app, entered.is_set)
        assert w._get_corrected_results_for_dialog(w._results) is None
        assert w._corrected_worker is worker
        assert not w._busy.is_active()
        assert w.isEnabled()
        QTimer.singleShot(0, lambda: ticks.append("GUI is responsive"))
        _process_until(app, lambda: bool(ticks))
        assert worker.isRunning()
        assert w._subset_dialog_corrected_cache is None
    finally:
        release.set()
        if w._corrected_worker is not None:
            _wait_corrected_worker(w, app)
    assert w._subset_dialog_corrected_cache is not None


def test_result_replacement_drops_the_dialog_series(main_window):
    w = main_window
    w._subset_dialog_corrected_cache = (("stale",), _synth_results())
    w._pending_corrected_worker_request = (
        _synth_results(), ("stale-request",), False,
    )
    w._clear_strain_measure_cache()
    assert w._subset_dialog_corrected_cache is None
    assert w._pending_corrected_worker_request is None


def test_result_replacement_ignores_queued_old_worker_notifications(
        main_window, monkeypatch):
    """A queued old success/failure cannot alter the replacement session."""
    w = main_window

    class FinishedOwner:
        def isRunning(self):
            return False

    owner = FinishedOwner()
    old_key = ("old-result-generation",)
    try:
        w._corrected_worker = owner
        w._corrected_worker_key = old_key
        w._subset_dialog_corrected_cache = None
        failures = []
        monkeypatch.setattr(
            w, "_on_corrected_worker_failed", lambda msg: failures.append(msg)
        )

        w._clear_strain_measure_cache()
        # Even if another lifecycle step clears the cancellation flag before the
        # already-queued signal is delivered, clearing the old key is authoritative.
        w._corrected_worker_cancel_requested = False
        w._on_current_corrected_results_ready(owner, old_key, _synth_results())
        w._on_current_corrected_worker_failed(
            owner, old_key, "old worker failure"
        )

        assert w._subset_dialog_corrected_cache is None
        assert failures == []
        w._corrected_worker = None
    finally:
        w._corrected_worker = None
        w._pending_corrected_worker_request = None


def test_corrected_worker_failure_preserves_filter_on_raw(main_window, monkeypatch):
    window = main_window
    window._chk_correction.setChecked(False)
    monkeypatch.setattr(window, "_selected_display_mode", lambda: "heatmap_filtered")
    monkeypatch.setattr(window, "_show_correction_fallback",
                        lambda **kwargs: pytest.fail("raw filter needs no corrected data"))
    window._on_corrected_worker_failed("unavailable")


def test_corrected_worker_failure_returns_display_to_explicit_raw(
        main_window, monkeypatch):
    """Check the raw display mode and sanitized status after a worker failure."""
    w = main_window
    w._chk_correction.setChecked(True)
    combo = w._combo_display_mode
    idx = combo.findData("subset_corrected")
    assert idx >= 0
    blocked = combo.blockSignals(True)
    combo.setCurrentIndex(idx)
    combo.blockSignals(blocked)
    failed_key = ("failed-corrected-series",)
    w._corrected_worker_key = failed_key
    refreshes = []
    monkeypatch.setattr(
        w, "_refresh_subset_dialog_if_open",
        lambda *args, **kwargs: refreshes.append("dialog"),
    )
    monkeypatch.setattr(w, "_update_display", lambda: None)

    w._on_corrected_worker_failed(
        r"PermissionError: C:\private\research\sample.dicproj"
    )

    assert w._corrected_worker_failed_key == failed_key
    assert combo.currentData() == "subset_after"
    status = w.statusBar().currentMessage()
    assert "補正後データを作成できなかった" in status
    assert "PermissionError" not in status
    assert "C:\\private" not in status
    assert refreshes == ["dialog"]


def test_slow_cancelled_corrected_worker_keeps_ownership_until_finished(
        main_window, monkeypatch):
    """Check worker ownership and queued replacement using a running stub."""
    w = main_window
    raw = _synth_results()
    replacement_key = ("replacement",)

    class SlowOwner:
        def __init__(self):
            self.cancel_calls = 0
            self.wait_calls = []
            self.deleted = False
            self.running = True

        def isRunning(self):
            return self.running

        def cancel(self):
            self.cancel_calls += 1

        def wait(self, timeout_ms):
            self.wait_calls.append(timeout_ms)
            return False

        def deleteLater(self):
            self.deleted = True

    owner = SlowOwner()
    w._corrected_worker = owner
    w._corrected_worker_key = ("old",)
    w._subset_dialog_corrected_cache = None

    w._start_corrected_results_worker(raw, replacement_key)

    assert w._corrected_worker is owner
    assert owner.cancel_calls == 1
    assert owner.wait_calls == [], "worker replacement must not wait on the GUI thread"
    queued = w._pending_corrected_worker_request
    assert queued is not None
    assert queued[0] is raw
    assert queued[1] == replacement_key

    # A last-moment result from the cancelled owner is not published.
    w._on_current_corrected_results_ready(owner, ("old",), _synth_results())
    assert w._subset_dialog_corrected_cache is None

    starts = []
    monkeypatch.setattr(
        w, "_start_corrected_results_worker",
        lambda results, key, *, silent=False: starts.append(
            (results, key, silent)
        ),
    )
    owner.running = False
    w._on_current_corrected_worker_finished(owner)
    assert owner.deleted is True
    assert w._corrected_worker is None
    assert starts == [(raw, replacement_key, True)]


@pytest.mark.parametrize("notification", ["success", "failure"])
def test_setting_change_rejects_old_worker_notification(
        main_window, monkeypatch, notification):
    """A changed setting invalidates output even before another request starts."""
    w = main_window
    w._results = _synth_results()
    params = [CorrectionParameters(enabled=True)]
    monkeypatch.setattr(w, "_correction_params", lambda: params[0])
    old_key = w._corrected_dialog_cache_key(w._results)
    owner = object()
    failures = []
    monkeypatch.setattr(
        w, "_on_corrected_worker_failed", lambda msg: failures.append(msg))
    try:
        w._corrected_worker = owner
        w._corrected_worker_key = old_key
        w._corrected_worker_cancel_requested = False
        w._pending_corrected_worker_request = None
        params[0] = dataclasses.replace(
            params[0], outlier_threshold=params[0].outlier_threshold + 1.0)
        assert w._corrected_dialog_cache_key(w._results) != old_key
        if notification == "success":
            w._on_current_corrected_results_ready(
                owner, old_key, _synth_results())
        else:
            w._on_current_corrected_worker_failed(
                owner, old_key, "failure from obsolete correction settings")
        assert w._subset_dialog_corrected_cache is None
        assert failures == []
    finally:
        w._corrected_worker = None
        w._corrected_worker_key = None


def test_repeated_replacement_keeps_only_latest_request(
        main_window, monkeypatch):
    """Changing settings repeatedly must not run obsolete queued corrections."""
    w = main_window

    class RunningOwner:
        def __init__(self):
            self.cancel_calls = 0
            self.running = True

        def isRunning(self):
            return self.running

        def cancel(self):
            self.cancel_calls += 1

        def wait(self, *_args):
            pytest.fail("worker replacement blocked the GUI")

        def deleteLater(self):
            pass

    owner = RunningOwner()
    first, latest = _synth_results(), _synth_results()
    try:
        w._corrected_worker = owner
        w._corrected_worker_key = ("old",)
        w._start_corrected_results_worker(first, ("first",), silent=True)
        w._start_corrected_results_worker(latest, ("latest",), silent=True)
        assert w._corrected_worker is owner
        assert w._pending_corrected_worker_request[0] is latest
        assert w._pending_corrected_worker_request[1] == ("latest",)
        assert not w._busy.is_active()
        starts = []
        monkeypatch.setattr(
            w, "_start_corrected_results_worker",
            lambda results, key, *, silent=False: starts.append((results, key)),
        )
        owner.running = False
        w._on_current_corrected_worker_finished(owner)
        assert starts == [(latest, ("latest",))]
    finally:
        w._corrected_worker = None
        w._corrected_worker_key = None
        w._pending_corrected_worker_request = None


@pytest.mark.parametrize("request_path", ["prewarm", "dialog"])
def test_settings_return_to_cancelled_owner_requeues_current_settings(
        main_window, app, monkeypatch, request_path):
    """A -> B -> A must replace queued B even while cancelled A still owns the worker."""
    w = main_window
    raw = _synth_results()
    w._results = raw
    params_a = CorrectionParameters(enabled=True)
    params_b = dataclasses.replace(
        params_a, outlier_threshold=params_a.outlier_threshold + 1.0)
    selected = [params_a]
    monkeypatch.setattr(w, "_correction_params", lambda: selected[0])
    key_a = w._corrected_dialog_cache_key(raw)

    class RunningOwner:
        running = True

        def isRunning(self):
            return self.running

        def cancel(self):
            pass

        def wait(self, *_args):
            pytest.fail("replacing correction blocked the GUI")

        def deleteLater(self):
            pass

    owner = RunningOwner()

    def request():
        if request_path == "prewarm":
            w._prewarm_corrected_results_cache()
        else:
            assert w._get_corrected_results_for_dialog(raw) is None

    try:
        w._corrected_worker = owner
        w._corrected_worker_key = key_a
        selected[0] = params_b
        key_b = w._corrected_dialog_cache_key(raw)
        request()
        assert w._pending_corrected_worker_request[1] == key_b
        selected[0] = params_a
        request()
        assert w._pending_corrected_worker_request[1] == key_a
        assert w._corrected_worker is owner
        # Cancellation remains authoritative even though A is current again.
        w._on_current_corrected_results_ready(owner, key_a, _synth_results())
        assert w._subset_dialog_corrected_cache is None
        owner.running = False
        w._on_current_corrected_worker_finished(owner)
        assert w._corrected_worker is not None
        assert w._corrected_worker is not owner
        _wait_corrected_worker(w, app)
        assert w._subset_dialog_corrected_cache[0] == key_a
        assert all(result.backend.endswith("+corrected")
                   for result in w._subset_dialog_corrected_cache[1])
    finally:
        if w._corrected_worker is owner:
            w._corrected_worker = None
        elif w._corrected_worker is not None:
            w._corrected_worker.cancel()
            _wait_corrected_worker(w, app)
        w._pending_corrected_worker_request = None


def test_close_waits_for_owned_corrected_worker_and_drops_queued_replacement(
        main_window):
    w = main_window

    class SlowOwner:
        def __init__(self):
            self.cancel_calls = 0

        def isRunning(self):
            return True

        def cancel(self):
            self.cancel_calls += 1

        def wait(self, _timeout_ms):
            return False

    owner = SlowOwner()
    w._corrected_worker = owner
    w._pending_corrected_worker_request = (
        _synth_results(), ("queued",), False,
    )

    assert w._prepare_close_caches() is False
    assert owner.cancel_calls == 1
    assert w._corrected_worker is owner
    assert w._pending_corrected_worker_request is None

    # Leave the shared fixture in a normal state for teardown.
    w._corrected_worker = None


def test_busy_cancel_drops_queued_corrected_replacement(main_window):
    """Check that cancellation drops queued replacements and ignores results."""
    w = main_window

    class RunningOwner:
        def __init__(self):
            self.cancel_calls = 0
            self.running = True

        def isRunning(self):
            return self.running

        def cancel(self):
            self.cancel_calls += 1

    owner = RunningOwner()
    try:
        w._corrected_worker = owner
        w._corrected_worker_key = ("active",)
        w._pending_corrected_worker_request = (
            _synth_results(), ("queued",), False,
        )

        w._on_busy_cancel()

        assert owner.cancel_calls == 1
        assert w._corrected_worker_key is None
        assert w._pending_corrected_worker_request is None
        w._on_current_corrected_results_ready(
            owner, ("active",), _synth_results()
        )
        assert w._subset_dialog_corrected_cache is None

        # The same intent wins in the narrow window after run() returned but
        # before the queued finished callback releases ownership.
        owner.running = False
        w._pending_corrected_worker_request = (
            _synth_results(), ("queued-after-run",), False,
        )
        w._on_busy_cancel()
        assert w._pending_corrected_worker_request is None
        w._on_current_corrected_results_ready(
            owner, ("queued-after-run",), _synth_results()
        )
        assert w._subset_dialog_corrected_cache is None
        w._corrected_worker = None
    finally:
        w._corrected_worker = None
        w._pending_corrected_worker_request = None


def test_analysis_completion_hook_prewarms(main_window, monkeypatch):
    w = main_window
    w._pending_finite_cache_after_analysis = True
    calls = []
    monkeypatch.setattr(
        w, "_request_raw_finite_strain_cache", lambda: calls.append("finite"))
    monkeypatch.setattr(
        w, "_prewarm_corrected_results_cache", lambda: calls.append("corrected"))
    w._on_analysis_thread_finished_for_finite_cache()
    assert calls == ["finite", "corrected"]
