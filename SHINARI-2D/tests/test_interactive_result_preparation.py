"""Playback waits for exact background values without blocking GUI events.

The controlled adapter seam runs reference maths in the existing QThread so
events can deterministically hold individual completions. Real spawned-process
calculation and lifetime are covered by test_display_preparation_process.py;
these tests retain their GUI generation, priority and presentation assertions.
"""
from __future__ import annotations

import dataclasses
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtTest import QTest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import DICParameters, DICResult, recompute_result_strain_measure
from src.gui import display_cache_ui
from src.gui.display_preparation import DISPLAY_COMPONENTS
from src.gui.plot_export import save_snapshot_dir
from src.gui.result_cache_queue import PriorityResultQueue

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


def _result(offset):
    x, y = np.meshgrid(np.arange(7)*10.+20, np.arange(6)*10.+20)
    u, v = .02*x+offset, -.01*y
    u[3, 3] += 8
    return DICResult(displacements=np.stack((u, v), axis=-1),
                     correlation=x*0+.95, exx=x*0, eyy=x*0, exy=x*0,
                     grid_x=x+u, grid_y=y+v, backend="test")


class Playback:
    def total(self):
        return 6

    def is_playing(self):
        return False

    def pause(self):
        pass

    def index(self):
        return 5


def _until(predicate, timeout=5000):
    # One reading per turn: a predicate on a count that worker threads
    # advance can be true once and false at a second reading.
    deadline = time.monotonic()+timeout/1000
    while not (reached := predicate()) and time.monotonic() < deadline:
        QTest.qWait(5)
    assert reached or predicate()


def _reference_preparation(monkeypatch, *, correction=None, strain=None):
    """Replace only the worker seam in this test, never the global GUI fixture."""
    correction = correction or apply_correction_to_result
    strain = strain or recompute_result_strain_measure

    def prepare(worker, raw, operation, settings):
        if operation == "correction":
            params = settings["params"]
            if isinstance(params, dict):
                params = CorrectionParameters(**params)
            result = correction(raw, params, settings["step_size"],
                displacement_smoothing_sigma=settings["displacement_smoothing_sigma"],
                strain_window=settings["strain_window"],
                disp_reg_lambda=settings["disp_reg_lambda"], measure=settings["measure"])
        elif operation == "strain":
            result = strain(raw, **settings)
        else:
            assert operation == "identity"
            result = raw
        return _ready_components(result)

    monkeypatch.setattr(display_cache_ui, "prepare_frame", prepare)


def _ready_components(result):
    return display_cache_ui.attach_components(result,
        {name: getattr(result, name) for name in DISPLAY_COMPONENTS})


def _prepare(w, monkeypatch):
    _reference_preparation(monkeypatch)
    w._chk_correction.setChecked(True)
    # Start at an already displayed/prepared raw series. Cold identity
    # preparation belongs to the real-service GUI integration tests; leaving
    # it pending here would introduce unrelated completions into the controlled
    # correction/finite-strain queue races below.
    w._results = [_ready_components(_result(i*.1)) for i in range(6)]
    w._results_first_rel_idx = 0
    w._analysis_params = DICParameters(step_size=10)
    monkeypatch.setattr(w, "_playback", Playback())
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_corrected"))
    with QSignalBlocker(w._slider_frame):
        w._slider_frame.setRange(0, 5)
    _ready_components(w._correct_result_for_display(w._results[0]))
    w._present_playback_frame(0, np.zeros((120, 140, 3), np.uint8), w._results[0])
    return w._results


def _block_correction(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def slow(raw, *args, **kwargs):
        calls.append((raw, threading.get_ident()))
        entered.set()
        assert release.wait(5), "test did not release correction worker"
        return apply_correction_to_result(raw, *args, **kwargs)

    _reference_preparation(monkeypatch, correction=slow)
    return entered, release, calls


def test_old_calculation_cannot_publish_while_new_background_is_decoding(main_window, monkeypatch):
    from src.gui.background_frame_cache import BackgroundFrameCache
    from src.gui.widgets import PlaybackController
    from tests.test_background_frame_cache import _ControlledSource, _ParentLoader

    w = main_window
    raw = _prepare(w, monkeypatch)
    playback = PlaybackController(_ParentLoader())
    source = _ControlledSource(blocked=5)
    provider = BackgroundFrameCache(source, playback.background_frame_ready,
                                    forward=0, backward=0)
    playback.set_background_provider(provider)
    playback.frame_changed.connect(w._on_playback_frame)
    monkeypatch.setattr(w, "_playback", playback)
    entered, release, _ = _block_correction(monkeypatch)
    try:
        playback.set_index(2, emit=False)
        w._on_playback_frame(2, np.full((120, 140, 3), 2, np.uint8))
        _until(entered.is_set)
        playback.set_index(5)
        assert source.entered.wait(2)
        with QSignalBlocker(w._slider_frame):
            w._slider_frame.setValue(5)
        release.set()
        _until(lambda: w._corrected_worker.queue.get(raw[2]) is not None)
        QTest.qWait(20)
        assert w._current_result is raw[0]
        assert w._presented_frame_index == 0
        assert w._slider_frame.value() == 5
        source.release.set()
        _until(lambda: w._current_result is raw[5])
        assert w._presented_frame_index == 5
        assert int(w._current_frame[0, 0]) == 5
    finally:
        release.set()
        source.release.set()
        playback.set_background_provider(None)
        assert provider.close(wait=True, timeout=4)


def test_priority_series_keeps_order_and_latest_request_without_recalculation():
    raw = [object() for _ in range(5)]
    queue = PriorityResultQueue(raw)
    first = queue.take()
    queue.request(raw[2])
    queue.request(raw[4])
    queue.put(first, "0")
    assert queue.take() is raw[4]
    queue.put(raw[4], "4")
    queue.request(raw[4])
    assert queue.take() is raw[1]
    queue.put(raw[1], "1")
    queue.put(queue.take(), "2")
    queue.put(queue.take(), "3")
    assert queue.take() is None
    assert queue.completed() == ["0", "1", "2", "3", "4"]


def test_priority_can_convert_derived_frame_and_shared_references_once():
    a, b, derived = object(), object(), object()
    queue = PriorityResultQueue([a, a, b])
    queue.request(derived)
    assert queue.take() is derived
    value = object()
    queue.put(derived, value)
    assert queue.get(derived) is value
    assert queue.take() is a
    queue.put(a, "a")
    assert queue.take() is b
    queue.put(b, "b")
    assert queue.completed() == ["a", "a", "b"]


def test_released_queue_keeps_nothing_alive_and_takes_nothing():
    """A closed window's finished worker forgets its series and prepared values."""
    import gc
    import weakref

    class Item:
        pass

    raw = [Item() for _ in range(3)]
    derived, token = Item(), Item()
    values = [Item() for _ in range(4)]
    watched = [weakref.ref(value) for value in (*raw, derived, token, *values)]
    queue = PriorityResultQueue(raw, hold_series_for_display=False)
    queue.request(raw[1], token)              # a display request and its token
    for value in values[:3]:
        queue.put(queue.take(), value)
    queue.request(derived)                    # a frame outside the series
    queue.put(queue.take(), values[3])
    assert queue.completed_token(raw[1]) is token and queue.get(derived) is values[3]
    queue.release()
    queue.put(raw[0], Item())                 # a late store is dropped
    del raw, derived, token, values, value
    gc.collect()
    assert [ref() for ref in watched] == [None] * len(watched)
    assert queue.take() is None
    assert queue.completed() == [] and queue.completed_count == 0


def test_stopped_series_error_keeps_no_computed_value_alive():
    """A cancelled taker's exception keeps its frames, not the values it computed.

    Its traceback otherwise holds the last value (views of the display
    cache) until the cyclic GC runs, after its window has closed.
    """
    import weakref
    from src.gui.result_cache_queue import run_series

    class Value:
        pass

    raw = [object() for _ in range(3)]
    queue = PriorityResultQueue(raw)
    made = []

    def compute(item):
        if len(made) == 2:
            raise RuntimeError("Display preparation was cancelled")
        value = Value()
        made.append(weakref.ref(value))
        return value

    error = run_series(queue, compute, stop=lambda: False, on_item=lambda item, count: None)
    assert isinstance(error, RuntimeError) and error.__traceback__ is not None
    queue.release()                           # the window closes
    assert [ref() for ref in made] == [None, None]      # no garbage collection needed


def test_latest_drag_is_background_only_and_publishes_matching_snapshot(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    entered, release, calls = _block_correction(monkeypatch)
    frames = [np.full((120, 140, 3), i, np.uint8) for i in range(6)]
    painted = []
    original = w._viewport.set_image
    monkeypatch.setattr(w._viewport, "set_image", lambda image: (
        painted.append((w._presented_frame_index, w._current_frame[0, 0, 0], w._current_result)),
        original(image)))
    try:
        w._prewarm_corrected_results_cache()
        _until(entered.is_set)
        w._on_playback_frame(2, frames[2])
        w._on_playback_frame(5, frames[5])
        assert w._current_result is raw[0]
        assert w._presented_frame_index == 0
        assert w._pending_playback_display[2] == 5
        assert painted == []
        tick = []
        QTimer.singleShot(0, lambda: tick.append(True))
        _until(lambda: bool(tick))
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        assert painted[0] == (5, 5, raw[5])
        assert all(tid != threading.get_ident() for _, tid in calls)
        _until(lambda: w._corrected_worker is None)
        # Frame zero was seeded from its previously calculated display cache,
        # so the series starts with frame 1, which is held. The requested
        # frame 5 does not wait behind the series: it starts within the first
        # round after the release, among the held frame and the ``lanes``
        # frames that may start together with it. With several lanes the
        # reserve lane takes it, but a speculative lane woken a moment
        # earlier may start its next frames first; with one lane it follows
        # the held frame.
        computed = [r for r, _ in calls]
        assert not any(r is raw[0] for r in computed) and computed[0] is raw[1]
        lanes = w._display_preparation_service.lane_count
        assert any(r is raw[5] for r in computed[:lanes + 1])
        assert len(calls) == len({id(r) for r, _ in calls}) == 5
        expected = apply_correction_to_result(
            raw[5], dataclasses.replace(w._correction_params(), enabled=True),
            w._render_step_size(), w._displacement_smoothing_sigma_value(),
            strain_window=w._spin_strain_window.value(),
            disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure())
        actual = w._correct_result_for_display(raw[5])
        np.testing.assert_array_equal(actual.displacements, expected.displacements)
        np.testing.assert_array_equal(actual.exx, expected.exx)
    finally:
        release.set()


@pytest.mark.parametrize("measure", ["engineering", "green_lagrange"])
def test_first_redraw_after_cache_reset_prepares_off_gui_thread(
        main_window, monkeypatch, measure):
    w = main_window
    raw = _prepare(w, monkeypatch)
    w._clear_strain_measure_cache()
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(
            w._combo_strain_measure.findData(measure))
    assert w._presented_frame_index is None and w._current_result is raw[0]
    gui_thread = threading.get_ident()
    entered, release = threading.Event(), threading.Event()
    calls = []

    def controlled(result, *args, **kwargs):
        calls.append(threading.get_ident())
        if threading.get_ident() != gui_thread:
            entered.set()
            assert release.wait(5)
        return apply_correction_to_result(result, *args, **kwargs)

    _reference_preparation(monkeypatch, correction=controlled)
    try:
        w._update_display()
        assert gui_thread not in calls
        assert w._presented_frame_index is None
        assert w._pending_playback_display[2] == 0
        _until(entered.is_set)
        ticks = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        _until(lambda: bool(ticks))
        release.set()
        _until(lambda: w._presented_frame_index == 0)
        assert w._pending_playback_display is None
        assert w._current_result is raw[0]
        assert w._current_frame[0, 0, 0] == 0
        actual = w._select_result_for_mode(raw[0], "heatmap_corrected")
        expected_base = apply_correction_to_result(
            raw[0], dataclasses.replace(w._correction_params(), enabled=True),
            w._render_step_size(), w._displacement_smoothing_sigma_value(),
            strain_window=w._spin_strain_window.value(),
            disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure())
        from src.gui.app_window import recompute_result_strain_measure
        sig = w._strain_measure_params()
        expected = recompute_result_strain_measure(
            expected_base, measure, step=sig[0],
            displacement_smoothing_sigma=sig[1], strain_window=sig[2],
            disp_reg_lambda=sig[3], source_measure=w._result_strain_measure())
        np.testing.assert_array_equal(actual.displacements, expected.displacements)
        np.testing.assert_array_equal(actual.exx, expected.exx)
        assert gui_thread not in calls
        _until(lambda: w._corrected_worker is None and w._strain_cache_worker is None)
    finally:
        release.set()


def test_replaced_project_and_close_discard_pending_snapshot(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    entered, release, _ = _block_correction(monkeypatch)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        w._results_generation += 1
        w._clear_strain_measure_cache()
        w._results = [_result(8)]
        w._current_result = w._results[0]
        release.set()
        _until(lambda: w._corrected_worker is None)
        assert w._current_result is not raw[5]
        assert w._pending_playback_display is None
        assert w._prepare_close_caches()
        assert w._pending_playback_display is None
    finally:
        release.set()


def test_changed_settings_never_publish_old_partial_correction(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    entered, release, _ = _block_correction(monkeypatch)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        cp = dataclasses.replace(w._correction_params(), outlier_threshold=3.25)
        monkeypatch.setattr(w, "_correction_params", lambda: cp)
        w._update_display()
        assert w._presented_frame_index == 0
        assert w._corrected_worker_cancel_requested
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        assert w._cached_corrected_display_result(raw[5]) is not None
        assert w._corrected_dialog_cache_key(raw)[3].outlier_threshold == 3.25
    finally:
        release.set()


def test_batch_pauses_preparation_and_resumes_latest_frame(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    active = [True]
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: active[0])
    w._on_batch_execution_active_changed(True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    assert w._corrected_worker is None
    assert w._current_result is raw[0]
    active[0] = False
    w._on_batch_execution_active_changed(False)
    _until(lambda: w._presented_frame_index == 5)
    assert w._current_result is raw[5]


def test_video_export_keeps_exact_synchronous_frame_path(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    monkeypatch.setattr(w, "_video_export_in_progress", True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    assert w._current_result is raw[5]
    assert w._presented_frame_index == 5
    assert w._pending_playback_display is None
    assert w._display_corrected_frame[1] is raw[5]
    assert w._compose_display_image(False) is not None


def test_png_filename_uses_displayed_frame_while_requested_frame_waits(
        main_window, monkeypatch, tmp_path):
    w = main_window
    _prepare(w, monkeypatch)
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    save_snapshot_dir(tmp_path)
    with QSignalBlocker(w._slider_frame):
        w._slider_frame.setValue(5)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    w._export_view_png()
    files = list(tmp_path.glob("*.png"))
    assert len(files) == 1 and "_f0_" in files[0].name


def test_finite_conversion_uses_worker_and_never_relabels_old_frame(main_window, monkeypatch):
    from src.gui import app_window as module
    w = main_window
    raw = _prepare(w, monkeypatch)
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("true"))
    entered, release = threading.Event(), threading.Event()
    original = module.recompute_result_strain_measure
    calls = []

    def slow(*args, **kwargs):
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    _reference_preparation(monkeypatch, strain=slow)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        assert w._presented_frame_index == 0
        assert w._current_result is raw[0]
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        assert all(tid != threading.get_ident() for tid in calls)
        actual = w._select_result_for_mode(raw[5], "heatmap_raw")
        sig = w._strain_measure_params()
        expected = original(raw[5], "true", step=sig[0],
                            displacement_smoothing_sigma=sig[1], strain_window=sig[2],
                            disp_reg_lambda=sig[3], source_measure=w._result_strain_measure())
        np.testing.assert_array_equal(actual.exx, expected.exx)
    finally:
        release.set()


def test_inflight_frame_is_cached_without_painting_over_newer_request(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    entered2, entered5 = threading.Event(), threading.Event()
    release2, release5 = threading.Event(), threading.Event()

    def controlled(result, *args, **kwargs):
        if result is raw[2]:
            entered2.set()
            assert release2.wait(5)
        elif result is raw[5]:
            entered5.set()
            assert release5.wait(5)
        return apply_correction_to_result(result, *args, **kwargs)

    _reference_preparation(monkeypatch, correction=controlled)
    try:
        w._on_playback_frame(2, np.full((120, 140, 3), 2, np.uint8))
        _until(entered2.is_set)
        with QSignalBlocker(w._slider_frame):
            w._slider_frame.setValue(5)
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        release2.set()
        _until(entered5.is_set)
        # Frame 5 may already be held as a speculative item of another lane;
        # the released frame 2 completes and is cached without being painted.
        _until(lambda: w._corrected_worker.queue.get(raw[2]) is not None)
        assert w._current_result is raw[0]
        assert w._current_frame[0, 0, 0] == 0
        assert w._presented_frame_index == 0
        assert w._slider_frame.value() == 5
        assert w._pending_playback_display[2] == 5
        release5.set()
        _until(lambda: w._presented_frame_index == 5)
        assert w._pending_playback_display is None
    finally:
        release2.set()
        release5.set()


def test_finite_worker_prioritizes_derived_frame_during_raw_series(main_window, monkeypatch):
    from src.gui import app_window as module
    w = main_window
    raw = _prepare(w, monkeypatch)
    corrected = w._correct_result_for_display(raw[5])
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("true"))
    entered, release = threading.Event(), threading.Event()
    original = module.recompute_result_strain_measure
    calls = []

    def controlled(result, *args, **kwargs):
        calls.append((result, release.is_set()))
        if result is raw[0]:
            entered.set()
            assert release.wait(5)
        return original(result, *args, **kwargs)

    _reference_preparation(monkeypatch, strain=controlled)
    try:
        w._request_raw_finite_strain_cache()
        _until(entered.is_set)
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        if w._display_preparation_service.lane_count > 1:
            # The display taker converts the derived frame while the series
            # taker still holds raw[0]; the view does not wait for the series.
            _until(lambda: w._presented_frame_index == 5)
            assert any(r is corrected and not released for r, released in calls)
        else:
            # One lane: the derived frame is next, right after the held one.
            QTest.qWait(50)
            assert w._presented_frame_index == 0 and w._pending_playback_display[2] == 5
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        _until(lambda: w._strain_cache_worker is None)
        assert [r for r, _ in calls][0] in (raw[0], raw[1])
        assert len(calls) == 7
        assert w._cached_finite_strain_results(raw, "true", w._strain_measure_params()) is not None
    finally:
        release.set()


def test_old_finite_failure_cannot_block_new_display_settings(main_window, monkeypatch):
    from src.gui.app_window import _FiniteStrainCacheWorker
    w = main_window
    raw = _prepare(w, monkeypatch)
    old_key = w._display_preparation_key()
    worker = _FiniteStrainCacheWorker(raw, "true", w._strain_measure_params(), w._results_generation)
    monkeypatch.setattr(w, "_strain_cache_worker", worker)
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("true"))
    w._on_current_finite_cache_failed(worker, old_key, "old failure")
    assert w._display_prepare_failed is None


def test_changed_correction_during_finite_conversion_resumes_new_base(
        main_window, monkeypatch):
    from src.gui import app_window as module
    w = main_window
    raw = _prepare(w, monkeypatch)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(True)
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("true"))
    entered, release = threading.Event(), threading.Event()
    original = module.recompute_result_strain_measure
    calls = []

    def controlled(result, *args, **kwargs):
        calls.append(result)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return original(result, *args, **kwargs)

    _reference_preparation(monkeypatch, strain=controlled)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        # Use the actual settings signal: it replaces the correction worker
        # while the old corrected frame is still being converted.
        w._spin_corr_threshold.setValue(3.25)
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        assert w._pending_playback_display is None
        assert w._current_result is raw[5]
        assert w._current_frame[0, 0, 0] == 5
        _until(lambda: w._corrected_worker is None and w._strain_cache_worker is None)
        expected_base = apply_correction_to_result(
            raw[5], dataclasses.replace(w._correction_params(), enabled=True),
            w._render_step_size(), w._displacement_smoothing_sigma_value(),
            strain_window=w._spin_strain_window.value(),
            disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure())
        sig = w._strain_measure_params()
        expected = original(
            expected_base, "true", step=sig[0], displacement_smoothing_sigma=sig[1],
            strain_window=sig[2], disp_reg_lambda=sig[3],
            source_measure=w._result_strain_measure())
        actual = w._select_result_for_mode(raw[5], "heatmap_corrected")
        assert calls[0] is not w._cached_corrected_display_result(raw[5])
        np.testing.assert_array_equal(actual.displacements, expected.displacements)
        np.testing.assert_array_equal(actual.exx, expected.exx)
    finally:
        release.set()
