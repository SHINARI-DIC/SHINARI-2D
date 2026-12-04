"""A held drag reuses display work instead of rebuilding it for every frame.

Regression for the corrected-heatmap redraw time. The checks
fix call counts and computed values, not wall-clock time:

* while the frame slider is held, consecutive frames that need a
  finite-strain conversion share one conversion thread;
* the pin/hover layer is reordered only where it was drawn, never by a
  whole-canvas colour conversion, and keeps identical bytes;
* an idle display queue waits for a request instead of polling.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from src.gui import app_window as module
from src.gui.result_cache_queue import PriorityResultQueue
from tests.test_interactive_result_preparation import _prepare, _reference_preparation

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


def _until(predicate, timeout=5000):
    deadline = time.monotonic() + timeout / 1000
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


def test_held_drag_reuses_one_finite_conversion_thread(main_window, monkeypatch):
    # This tests the Qt adapter/queue lifetime. Real child reuse and numerical
    # byte equality have their own spawned-process acceptance tests.
    w = main_window
    _prepare(w, monkeypatch)
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(
            w._combo_strain_measure.findData("true"))
    starts = []
    original = w._start_finite_strain_cache_worker
    entered, release = threading.Event(), threading.Event()
    conversions = []

    def controlled(result, *args, **kwargs):
        conversions.append(result)
        if len(conversions) == 1:
            entered.set()
            assert release.wait(5)
        return module.recompute_result_strain_measure(result, *args, **kwargs)

    _reference_preparation(monkeypatch, strain=controlled)

    def counted(results, *args, **kwargs):
        starts.append(len(results))
        return original(results, *args, **kwargs)

    monkeypatch.setattr(w, "_start_finite_strain_cache_worker", counted)
    try:
        # The whole-series finite preparation starts when correction
        # completes. Observe that worker before it can finish, then request
        # held drag frames through its existing priority queue.
        w._prewarm_corrected_results_cache()
        _until(entered.is_set)
        assert starts == [6]
        w._slider_frame.setSliderDown(True)
        for index in (1, 2, 3, 4):
            w._on_playback_frame(index, np.full((120, 140, 3), index, np.uint8))
            if index == 1:
                # Establish display priority before releasing the first
                # background conversion, regardless of machine speed.
                release.set()
            _until(lambda: w._presented_frame_index == index
                   and w._pending_playback_display is None)
            # Slider positions arrive tens of milliseconds apart in a drag;
            # an idle per-frame thread would end within this gap.
            QTest.qWait(40)
        # The original whole-series worker served all four held frames.
        assert starts == [6]
        if w._strain_cache_worker is None:
            # A fully prepared series can retire during the drag. Its
            # completed cache must then serve the remaining frames without
            # another worker.
            assert w._cached_finite_strain_results(
                w._subset_dialog_corrected_cache[1], "true",
                w._strain_measure_params()) is not None
    finally:
        release.set()
        w._slider_frame.setSliderDown(False)
    _until(lambda: w._strain_cache_worker is None)
    assert starts == [6]
    assert len(conversions) == len({id(result) for result in conversions}) == 6

    sig = w._strain_measure_params()
    for index in (1, 2, 3, 4):
        base = w._correct_result_for_display(w._results[index])
        expected = module.recompute_result_strain_measure(
            base, "true", step=sig[0], displacement_smoothing_sigma=sig[1],
            strain_window=sig[2], disp_reg_lambda=sig[3],
            source_measure=w._result_strain_measure())
        actual = w._select_result_for_mode(w._results[index], "heatmap_corrected")
        np.testing.assert_array_equal(actual.exx, expected.exx)
        np.testing.assert_array_equal(actual.eyy, expected.eyy)
        np.testing.assert_array_equal(actual.exy, expected.exy)


def test_held_drag_keeps_one_conversion_thread_while_correction_is_incomplete(
        main_window, monkeypatch):
    # The corrected series is still being computed, so every dragged frame
    # is converted by the single-frame display worker. That worker must stay
    # alive between the frames of the drag (its queue waits while the display
    # is active) instead of ending after each presented frame and being
    # started again for the next one.
    from src.core.correction import apply_correction_to_result
    from tests.test_preparation_notice_stability import (
        _Gate, _frame, _select, _series, _settle_workers,
    )
    w = main_window
    raw, _playback = _series(w, monkeypatch, count=8)
    _select(w._combo_strain_measure, "true")
    assert w._strain_recompute_required()
    correction = _Gate(apply_correction_to_result)
    correction.hold_all()   # released frame by frame: the series never completes
    _reference_preparation(monkeypatch, correction=correction)
    starts = []
    original = w._start_finite_strain_cache_worker

    def counted(results, *args, **kwargs):
        starts.append(len(results))
        return original(results, *args, **kwargs)

    monkeypatch.setattr(w, "_start_finite_strain_cache_worker", counted)
    w._slider_frame.setSliderDown(True)
    try:
        for index in (1, 2, 3, 4):
            w._on_playback_frame(index, _frame(index))
            _until(lambda: correction.has_entered(raw[index]))
            correction.release(raw[index])
            _until(lambda: w._presented_frame_index == index
                   and w._pending_playback_display is None)
            # Slider positions arrive tens of milliseconds apart in a drag;
            # an idle per-frame thread would end within this gap.
            QTest.qWait(40)
        assert starts == [1]
        worker = w._strain_cache_worker
        assert worker is not None and worker.isRunning() and len(worker._results) == 1
        assert w._corrected_worker is not None
    finally:
        correction.open()
        w._slider_frame.setSliderDown(False)
        _settle_workers(w)


def _qimage_rgba(image):
    width, height = image.width(), image.height()
    raw = np.frombuffer(bytes(image.constBits())[:image.sizeInBytes()], np.uint8)
    return raw.reshape(height, image.bytesPerLine())[:, :width * 4].reshape(
        height, width, 4)


def test_marker_layer_is_reordered_only_where_drawn(app, monkeypatch):
    canvas = np.zeros((300, 400, 4), np.uint8)
    cv2.circle(canvas, (200 * 16 + 5, 150 * 16 + 9), 20 * 16, (10, 200, 255, 255),
               2, cv2.LINE_AA, 4)
    cv2.putText(canvas, "(5,29)", (230, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 0, 255), 2, cv2.LINE_AA)
    canvas[299, 0, 2] = 3          # an isolated byte in a corner still counts
    expected = cv2.cvtColor(canvas, cv2.COLOR_BGRA2RGBA)

    converted = []
    real = cv2.cvtColor

    def recording(src, code, *args, **kwargs):
        converted.append(np.asarray(src).shape)
        return real(src, code, *args, **kwargs)

    monkeypatch.setattr(module.cv2, "cvtColor", recording)
    data = module._SubsetMarkerLayerData()
    data.set_decoration(canvas)
    assert canvas.shape not in converted
    image = data.decoration
    assert image.format() == QImage.Format_RGBA8888_Premultiplied
    np.testing.assert_array_equal(_qimage_rgba(image), expected)
    # The layer owns its bytes: later drawing on the canvas cannot leak in.
    canvas[:] = 255
    np.testing.assert_array_equal(_qimage_rgba(image), expected)

    empty = module._SubsetMarkerLayerData()
    empty.set_decoration(np.zeros((5, 7, 4), np.uint8))
    assert not _qimage_rgba(empty.decoration).any()
    empty.set_decoration(None)
    assert empty.decoration is None


def test_idle_display_queue_waits_for_a_request_without_polling(monkeypatch):
    first, later = object(), object()
    queue = PriorityResultQueue([first])
    queue.request(first, token=("frame", 1))
    assert queue.take() is first
    queue.put(first, "value")          # awaits presentation of this frame

    worker_sleeps = []
    real_sleep = time.sleep

    def recording_sleep(seconds):
        worker_sleeps.append(threading.get_ident())
        return real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", recording_sleep)
    taken = []
    worker = threading.Thread(target=lambda: taken.append(queue.take()), daemon=True)
    worker.start()
    real_sleep(0.2)
    assert worker.is_alive() and not taken
    queue.resume()                     # frame presented; display still active
    # Slider positions arrive tens of milliseconds apart in a held drag.
    # The series ([first]) is complete, yet the worker must stay alive until
    # the display is released, not end as soon as its frame is presented.
    real_sleep(0.1)
    assert worker.is_alive() and not taken
    queue.request(later, token=("frame", 2))
    worker.join(2.0)
    assert taken == [later]
    assert worker.ident not in worker_sleeps

    stop = [False]
    waiting = threading.Thread(target=lambda: taken.append(queue.take(lambda: stop[0])),
                               daemon=True)
    queue.put(later, "later")          # awaiting presentation again
    waiting.start()
    real_sleep(0.05)
    stop[0] = True
    queue.wake()
    waiting.join(2.0)
    assert not waiting.is_alive() and taken[-1] is None
    assert waiting.ident not in worker_sleeps
