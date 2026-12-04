"""The AVI export takes corrections and conversions prepared ahead on the display lanes.

The export loop composes every frame with the unchanged composition code.
These tests export a small synthetic series through ``_export_video`` with
the real display preparation children and compare every written frame with
the synchronous path, exercise frames that are not ready in time, failing and
timed-out preparation, cancellation, changed settings, a prepared value that
differs, other views, and the single-thread BLAS condition.
Playback, dialogs, the AVI writer and the AVI reader are test doubles; the
composition and the numerical functions are real.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QFileDialog, QMessageBox
from threadpoolctl import threadpool_limits

from src.core.dic_engine import (
    DICParameters, DICResult, strain_fields_and_jacobian_from_displacement,
)
from src.gui import app_window as aw
from src.gui import export_reuse
from src.gui import video_export_preparation as preparation_module
from src.gui.display_preparation import DisplayPreparationService
from src.gui.video_export_preparation import VideoExportPreparation

# The window tests run with three preparation lanes and with one (tests/conftest.py).
DISPLAY_LANE_COUNTS = (3, 1)


# ---------------------------------------------------------------------------
# Synthetic series and window setup
# ---------------------------------------------------------------------------

def _result(index, shape=(10, 12), seed=11):
    rng = np.random.default_rng(seed + index)
    yy, xx = np.indices(shape, dtype=np.float64)
    x, y = 12 + 5 * xx, 14 + 5 * yy
    u = 0.004 * x + 0.002 * y + 0.2 * np.sin(x / 30.0 + index) + rng.normal(0.0, 0.02, shape)
    v = -0.003 * y + 0.001 * x + rng.normal(0.0, 0.02, shape)
    outliers = rng.random(shape) < 0.04
    u[outliers] += 3.0
    v[outliers] -= 2.0
    u, v = u.astype(np.float32), v.astype(np.float32)
    exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(u, v, 5)
    correlation = np.clip(0.95 + rng.normal(0.0, 0.02, shape), -1, 1).astype(np.float32)
    return DICResult(displacements=np.stack([u, v], axis=-1), correlation=correlation,
                     exx=exx, eyy=eyy, exy=exy, grid_x=x + u, grid_y=y + v,
                     backend="OpenCV/ICGN", inplane_jacobian=jacobian)


class _Playback:
    """The export's synchronous seek, delivering frames through the real handler."""

    def __init__(self, window, frames, *, index=1):
        self._window = window
        self._frames = frames
        self._index = index
        self._fps_target = 30.0
        self.visited = []

    def total(self):
        return len(self._frames)

    def speed(self):
        return 1.0

    def skip(self):
        return 1

    def index(self):
        return self._index

    def is_playing(self):
        return False

    def pause(self):
        pass

    def play(self):
        pass

    def set_index(self, index, *, synchronous=False):
        assert synchronous, "video rendering must bypass asynchronous display frames"
        self._index = int(index)
        self.visited.append(self._index)
        if self._window._video_export_in_progress:
            self._window._on_playback_frame(self._index, self._frames[self._index])

    def set_fps_target(self, fps):
        self._fps_target = float(fps)


class _MemoryWriter:
    instances = []

    def __init__(self, path, *, fps, frame_size):
        self.path = path
        self.frames = []
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            Path(self.path).write_bytes(b"complete fake AVI")
        return False

    def write(self, frame):
        self.frames.append(np.asarray(frame).copy())


class _ReadableCapture:
    def __init__(self, _path):
        self._position = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == aw.cv2.CAP_PROP_FRAME_COUNT:
            return len(_MemoryWriter.instances[-1].frames)
        return 0

    def set(self, prop, value):
        if prop == aw.cv2.CAP_PROP_POS_FRAMES:
            self._position = int(value)
        return True

    def read(self):
        frames = _MemoryWriter.instances[-1].frames
        if not (0 <= self._position < len(frames)):
            return False, None
        frame = frames[self._position]
        self._position += 1
        return True, frame

    def release(self):
        return None


def _install(w, monkeypatch, tmp_path, *, count=12, measure="engineering",
             mode="heatmap_corrected", draw_style="cell_follow"):
    """A loaded series with real correction, no background worker, export dialogs stubbed."""
    from src.core import video_exporter
    w._chk_correction.setChecked(True)          # before results: no prewarm starts
    w._thread = None
    w._results = [_result(index) for index in range(count)]
    w._results_first_rel_idx = 1
    w._results_generation += 1
    w._analysis_params = DICParameters(step_size=5)
    w._result_strain_measure_value = "engineering"
    with QSignalBlocker(w._spin_strain_window):
        w._spin_strain_window.setValue(1)
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData(mode))
    with QSignalBlocker(w._combo_draw_style):
        w._combo_draw_style.setCurrentIndex(w._combo_draw_style.findData(draw_style))
    with QSignalBlocker(w._combo_overlay):
        w._combo_overlay.setCurrentIndex(w._combo_overlay.findData("exx"))
    rng = np.random.default_rng(3)
    frames = [(rng.random((90, 100)) * 200 + 30).astype(np.uint8) for _ in range(count + 1)]
    playback = _Playback(w, frames)
    w._loader = SimpleNamespace(close=lambda: None, step=1, start=0,
                                source_path=tmp_path / "input.tif")
    w._playback = playback
    w._current_frame = frames[1]
    w._reference_frame = frames[0].copy()
    w._image_size = frames[0].shape
    out_path = tmp_path / "export.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out_path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    messages = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            lambda *a, _n=name, **k: messages.append((_n, a[1:3])))
    monkeypatch.setattr(w, "_is_busy", lambda: False)
    monkeypatch.setattr(w, "_update_playback_info", lambda: None)
    monkeypatch.setattr(w, "_on_tfilter_changed", lambda: None)
    blocked = w._spin_fps.blockSignals(True)
    w._spin_fps.setValue(30.0)
    w._spin_fps.blockSignals(blocked)
    monkeypatch.setattr(video_exporter, "VideoWriter", _MemoryWriter)
    monkeypatch.setattr(aw.cv2, "VideoCapture", _ReadableCapture)
    return SimpleNamespace(playback=playback, out_path=out_path, messages=messages, frames=frames)


def _export(w):
    """Run the export and return the written frames and the preparation summary."""
    _MemoryWriter.instances.clear()
    w._video_export_last_summary = None
    w._display_corrected_frame = None
    w._strain_measure_cache.clear()
    with threadpool_limits(limits=1, user_api="blas"):
        w._export_video()
    assert w._video_export_in_progress is False
    assert w._video_export_screen_deferred is False
    assert w._video_export_preparation is None and w._video_export_plan is None
    frames = _MemoryWriter.instances[-1].frames if _MemoryWriter.instances else []
    return frames, w._video_export_last_summary


def _same(first, second):
    return (len(first) == len(second)
            and all(a.shape == b.shape and a.tobytes() == b.tobytes()
                    for a, b in zip(first, second)))


def _counting_prepare(monkeypatch, *, before=None):
    """Count the real service's prepare calls per operation; ``before`` runs first."""
    calls = []
    real = DisplayPreparationService.prepare

    def prepare(service, result, **kwargs):
        calls.append(kwargs.get("operation"))
        if before is not None:
            before(service, result, kwargs)
        return real(service, result, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", prepare)
    return calls


# ---------------------------------------------------------------------------
# 1. Prepared values and the synchronous path write the same frames
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("measure", ["engineering", "true"],
                         ids=["stored-measure", "converted-measure"])
def test_prepared_export_frames_equal_the_synchronous_frames(main_window, monkeypatch,
                                                            tmp_path, measure):
    w = main_window
    setup = _install(w, monkeypatch, tmp_path, measure=measure)
    screen_calls = []
    real_compose = w._compose_display_image

    def compose(update_side_panels=True):
        if update_side_panels:
            screen_calls.append(w._playback.index())
        return real_compose(update_side_panels=update_side_panels)

    monkeypatch.setattr(w, "_compose_display_image", compose)

    # Synchronous reference: the preparation is refused when BLAS is multi-threaded.
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, summary = _export(w)
    assert summary is None and len(reference) == 13
    assert setup.out_path.read_bytes() == b"complete fake AVI"
    monkeypatch.undo()
    setup = _install(w, monkeypatch, tmp_path, measure=measure)
    monkeypatch.setattr(w, "_compose_display_image", compose)

    calls = _counting_prepare(monkeypatch)
    screen_calls.clear()
    prepared, summary = _export(w)
    assert _same(prepared, reference)
    assert summary is not None and summary["error"] is None
    assert summary["installed_corrections"] == 12 and summary["correction_verified"]
    assert summary["installed_conversions"] == (12 if measure == "true" else 0)
    assert summary["conversion_verified"] is (measure == "true")
    assert calls.count("correction") == 12
    assert calls.count("strain") == (12 if measure == "true" else 0)
    # The screen was composed only right before events were processed: after
    # the first frame and every tenth frame, as the loop painted before.
    assert screen_calls == [0, 9]
    assert setup.playback.visited == list(range(13)) + [1]
    assert not [m for m in setup.messages if m[0] != "information"]
    service = w._display_preparation_service
    assert service is not None and service.child_pid is not None


# ---------------------------------------------------------------------------
# 2. Frames that are not ready in time, failing and timed-out preparation
# ---------------------------------------------------------------------------

def test_late_failed_and_timed_out_preparation_still_write_the_same_frames(
        main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    monkeypatch.undo()

    # Every correction arrives late: the loop waits for each frame.
    _install(w, monkeypatch, tmp_path)
    _counting_prepare(monkeypatch, before=lambda s, r, k: time.sleep(0.15))
    late, summary = _export(w)
    assert _same(late, reference)
    assert summary["installed_corrections"] == 12 and summary["waits"] >= 1
    monkeypatch.undo()

    # The third correction fails: the frames after it are calculated synchronously.
    _install(w, monkeypatch, tmp_path)
    seen = []

    def fail_third(service, result, kwargs):
        seen.append(result)
        if len(seen) == 3:
            raise RuntimeError("child unavailable")

    _counting_prepare(monkeypatch, before=fail_third)
    failed, summary = _export(w)
    assert _same(failed, reference)
    # Frames prepared before the failure may be used; the rest are synchronous.
    assert summary["error"] is not None and summary["installed_corrections"] < 12
    monkeypatch.undo()

    # A frame that never arrives: the loop gives up after the timeout and continues.
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(preparation_module, "WAIT_TIMEOUT_S", 1.5)
    stall = threading.Event()
    seen.clear()

    def stall_from_fourth(service, result, kwargs):
        if kwargs.get("frame_index", 0) >= 4:
            stall.wait(5)

    _counting_prepare(monkeypatch, before=stall_from_fourth)
    try:
        timed_out, summary = _export(w)
    finally:
        stall.set()
    assert _same(timed_out, reference)
    # Positions 1-3 are prepared with any number of lanes (position 0, the
    # reference frame, has no result); position 4 times out.
    assert summary["error"] is None and summary["installed_corrections"] == 3


# ---------------------------------------------------------------------------
# 3. Cancellation leaves no partial file and stops the preparation
# ---------------------------------------------------------------------------

def test_cancel_during_export_removes_the_staged_file_and_stops_preparation(
        main_window, monkeypatch, tmp_path):
    w = main_window
    setup = _install(w, monkeypatch, tmp_path)
    setup.out_path.write_bytes(b"old complete AVI")
    calls = _counting_prepare(monkeypatch, before=lambda s, r, k: time.sleep(0.1))
    captured = []
    real_start = VideoExportPreparation.start

    def capture_start(preparation):
        captured.append(preparation)
        real_start(preparation)

    monkeypatch.setattr(VideoExportPreparation, "start", capture_start)
    process_calls = []
    real_process = aw.QApplication.processEvents

    def cancel_inside_the_loop(*args, **kwargs):
        # The loop waits for frame 1's preparation and processes events meanwhile.
        # Events are processed before the first frame (busy overlay), after it
        # (index 0), then inside the loop (index 1 and later): cancel there.
        process_calls.append(w._playback.index())
        if 0 in process_calls[:-1] and w._playback.index() >= 1:
            w._video_export_cancel_requested = True
        real_process(*args, **kwargs)

    monkeypatch.setattr(aw.QApplication, "processEvents", cancel_inside_the_loop)
    frames, summary = _export(w)
    assert process_calls[-1] == 1 and 0 in process_calls
    assert setup.out_path.read_bytes() == b"old complete AVI"
    assert not list(tmp_path.glob(".shinari-export-*"))
    assert [m[0] for m in setup.messages] == ["information"]
    assert "中止" in str(setup.messages[0][1][0])
    assert len(captured) == 1
    preparation = captured[0]
    assert not preparation.active
    assert preparation.join(10)
    started = len(calls)
    time.sleep(0.4)
    assert len(calls) == started, "no preparation request may start after the cancellation"
    assert summary["consumed"] < 13


# ---------------------------------------------------------------------------
# 4. Prepared values are refused without a single-threaded BLAS
# ---------------------------------------------------------------------------

def test_multithreaded_blas_keeps_the_synchronous_path(main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    calls = _counting_prepare(monkeypatch)
    frames, summary = _export(w)
    assert len(frames) == 13 and summary is None and calls == []
    assert w._display_preparation_service is None


# ---------------------------------------------------------------------------
# 4b. A setting changed while a frame is awaited never installs old values
# ---------------------------------------------------------------------------

def _set_correction_mode(w, mode):
    # While the export owns the controls, a correction change only updates the
    # value (the refresh is deferred), so set it without its signal. Fitting
    # all points instead of replacing outliers changes every corrected value
    # (the threshold alone would not: its maximum still flags these outliers).
    with QSignalBlocker(w._combo_corr_mode):
        w._combo_corr_mode.setCurrentIndex(w._combo_corr_mode.findData(mode))


def test_correction_changed_during_a_wait_writes_the_synchronous_frames(
        main_window, monkeypatch, tmp_path):
    w = main_window
    # Reference: the synchronous path with the same change right before frame 4.
    _install(w, monkeypatch, tmp_path, measure="true")
    _set_correction_mode(w, "outliers_only")
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    real_use = w._use_prepared_video_frame

    def change_before_frame_four(position):
        if position == 4 and w._combo_corr_mode.currentData() == "outliers_only":
            _set_correction_mode(w, "all_points")
        return real_use(position)

    monkeypatch.setattr(w, "_use_prepared_video_frame", change_before_frame_four)
    reference, summary = _export(w)
    assert summary is None and len(reference) == 13
    monkeypatch.undo()

    # Prepared: frame 4's correction is held back, so the loop waits for it,
    # and the mode changes while events are processed in that wait.
    _install(w, monkeypatch, tmp_path, measure="true")
    _set_correction_mode(w, "outliers_only")
    held = w._results[3]          # export position 4 shows results[4 - first_rel_idx]

    def hold_frame_four(service, result, kwargs):
        if result is held and kwargs.get("operation") == "correction":
            time.sleep(0.6)

    _counting_prepare(monkeypatch, before=hold_frame_four)
    changed = []
    real_poll = w._poll_video_export_events

    def poll():
        if not changed and w._playback.index() == 4:
            _set_correction_mode(w, "all_points")
            changed.append(4)
        real_poll()

    monkeypatch.setattr(w, "_poll_video_export_events", poll)
    try:
        prepared, summary = _export(w)
    finally:
        _set_correction_mode(w, "outliers_only")
    assert changed == [4], "the loop must have waited for frame 4"
    assert _same(prepared, reference)
    # Values prepared under the old mode are not used from frame 4 on.
    assert summary["installed_corrections"] <= 4 and summary["installed_conversions"] <= 4


def test_a_seek_while_a_frame_is_awaited_does_not_change_the_written_frame(
        main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    monkeypatch.undo()

    # Frame 4's correction is held back; while the loop waits for it, the
    # user drags the slider to frame 2 and the playback controller delivers
    # that frame through the window's handler.
    setup = _install(w, monkeypatch, tmp_path)
    held = w._results[3]

    def hold_frame_four(service, result, kwargs):
        if result is held and kwargs.get("operation") == "correction":
            time.sleep(0.6)

    _counting_prepare(monkeypatch, before=hold_frame_four)
    seeks = []
    real_poll = w._poll_video_export_events

    def poll():
        if not seeks and w._playback.index() == 4:
            seeks.append(2)
            setup.playback._index = 2
            w._on_playback_frame(2, setup.frames[2])
        real_poll()

    monkeypatch.setattr(w, "_poll_video_export_events", poll)
    frames, summary = _export(w)
    assert seeks == [2], "the loop must have waited for frame 4"
    assert _same(frames, reference)
    assert summary["installed_corrections"] == 12


@pytest.mark.parametrize("prepared", [True, False], ids=["prepared", "synchronous"])
def test_a_step_before_the_first_frame_does_not_change_the_written_frames(
        main_window, monkeypatch, tmp_path, prepared):
    w = main_window
    setup = _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    # Without a step: one synchronous seek per written frame, then the restore.
    assert setup.playback.visited == list(range(13)) + [1]
    monkeypatch.undo()

    # The events processed right before the first frame is composed deliver
    # the user's step to frame 1 through the window's handler. Frame 0, the
    # reference image, has no result, so nothing is awaited for it.
    setup = _install(w, monkeypatch, tmp_path)
    if not prepared:
        monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    steps = []
    real_process = aw.QApplication.processEvents

    def step_before_the_first_frame(*args, **kwargs):
        if not steps and w._video_export_in_progress and setup.playback.visited == [0]:
            steps.append(1)
            setup.playback._index = 1
            w._on_playback_frame(1, setup.frames[1])
        real_process(*args, **kwargs)

    monkeypatch.setattr(aw.QApplication, "processEvents", step_before_the_first_frame)
    frames, summary = _export(w)
    assert steps == [1]
    assert _same(frames, reference)
    # Frame 0 was presented again once; the other seeks are unchanged.
    assert setup.playback.visited == [0, 0] + list(range(1, 13)) + [1]
    assert (summary is not None) is prepared


def test_a_step_back_still_on_its_way_does_not_change_the_written_frame(
        main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    monkeypatch.undo()

    # While the loop waits for frame 4, the user shows frame 2 and then
    # steps back to frame 4, whose image is not delivered yet: the playback
    # position is the written frame again, but frame 2 is presented.
    setup = _install(w, monkeypatch, tmp_path)
    held = w._results[3]

    def hold_frame_four(service, result, kwargs):
        if result is held and kwargs.get("operation") == "correction":
            time.sleep(0.6)

    _counting_prepare(monkeypatch, before=hold_frame_four)
    shown = []
    real_poll = w._poll_video_export_events

    def poll():
        if not shown and w._playback.index() == 4:
            shown.append(2)
            setup.playback._index = 2
            w._on_playback_frame(2, setup.frames[2])
            setup.playback._index = 4
        real_poll()

    monkeypatch.setattr(w, "_poll_video_export_events", poll)
    frames, summary = _export(w)
    assert shown == [2], "the loop must have waited for frame 4"
    assert _same(frames, reference)
    assert summary["installed_corrections"] == 12
    # Frame 4 was presented again once before it was composed.
    assert setup.playback.visited == list(range(5)) + [4] + list(range(5, 13)) + [1]


def test_a_failing_screen_refresh_does_not_stop_the_export(main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    monkeypatch.undo()

    setup = _install(w, monkeypatch, tmp_path)
    real_update = w._update_display
    failures = []

    def update_display():
        # Fail only the screen refresh the loop makes itself (deferral lifted).
        if (w._video_export_in_progress and not w._video_export_screen_deferred
                and not failures):
            failures.append(True)
            raise RuntimeError("screen composition failed")
        return real_update()

    monkeypatch.setattr(w, "_update_display", update_display)
    frames, summary = _export(w)
    assert failures == [True]
    assert _same(frames, reference)
    assert setup.out_path.read_bytes() == b"complete fake AVI"
    assert not [m for m in setup.messages if m[0] == "critical"]


# ---------------------------------------------------------------------------
# 4c. Other views, and a prepared value that differs from the synchronous one
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["heatmap_raw", "vectors"])
def test_raw_and_vector_views_with_a_converted_measure_write_the_synchronous_frames(
        main_window, monkeypatch, tmp_path, mode):
    w = main_window
    _install(w, monkeypatch, tmp_path, measure="true", mode=mode)
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, summary = _export(w)
    assert summary is None and len(reference) == 13
    monkeypatch.undo()

    _install(w, monkeypatch, tmp_path, measure="true", mode=mode)
    calls = _counting_prepare(monkeypatch)
    prepared, summary = _export(w)
    assert _same(prepared, reference)
    assert summary is not None and summary["error"] is None
    if mode == "heatmap_raw":
        # The raw view converts the uncorrected values: no correction is prepared.
        assert calls.count("correction") == 0 and calls.count("strain") == 12
        assert summary["installed_corrections"] == 0
        assert summary["installed_conversions"] == 12 and summary["conversion_verified"]
    else:
        assert calls.count("correction") == 12


def test_a_prepared_value_that_differs_returns_to_the_synchronous_path(
        main_window, monkeypatch, tmp_path):
    w = main_window
    _install(w, monkeypatch, tmp_path, measure="true")
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, _ = _export(w)
    monkeypatch.undo()

    # The children return a correction that is off by one unit in the last place.
    _install(w, monkeypatch, tmp_path, measure="true")
    real_prepare = DisplayPreparationService.prepare

    def nudged(service, result, **kwargs):
        prepared = real_prepare(service, result, **kwargs)
        if kwargs.get("operation") == "correction":
            value = prepared.result
            exx = np.array(value.exx, copy=True)
            exx.flat[0] = np.nextafter(exx.flat[0], np.inf)
            prepared = SimpleNamespace(result=dataclasses.replace(value, exx=exx))
        return prepared

    monkeypatch.setattr(DisplayPreparationService, "prepare", nudged)
    frames, summary = _export(w)
    assert _same(frames, reference)
    assert summary["installed_corrections"] == 0 and not summary["correction_verified"]
    assert summary["installed_conversions"] == 0


# ---------------------------------------------------------------------------
# 5. The helper itself: order, window, prefilled frames and stopping
# ---------------------------------------------------------------------------

class _FakeService:
    lane_count = 2

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def prepare(self, result, *, operation, settings, series_key, frame_index, frame_count,
                is_cancelled, priority, priority_check=None):
        assert priority
        with self.lock:
            self.calls.append((operation, frame_index))
        time.sleep(0.01)
        if is_cancelled():
            raise RuntimeError("cancelled")
        return SimpleNamespace(result=(operation, result))


def _until(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert predicate()


def test_helper_prepares_in_order_within_the_window_and_skips_known_frames():
    service = _FakeService()
    frames = [None] + [object() for _ in range(20)]
    helper = VideoExportPreparation(service, frames, correction={"a": 1}, strain={"b": 2},
                                    takers=2, window=4)
    helper.prefill(3, corrected="known")
    helper.prefill(5, corrected="known", converted="known")
    helper.resolve(12)
    helper.start()
    _until(lambda: all(helper.value(i) is not None for i in (1, 2, 3)))
    time.sleep(0.1)
    # Nothing beyond the window of the loop (still before frame 0) is taken.
    assert {index for _, index in service.calls} == {1, 2, 3}
    assert helper.value(4) is None
    assert helper.value(5).corrected == "known" and helper.value(5).converted == "known"
    assert helper.value(0).ready and helper.value(0).corrected is None
    entry = helper.value(3)
    assert entry.corrected == "known" and entry.converted == ("strain", "known")
    assert helper.value(1).corrected == ("correction", frames[1])
    assert helper.value(1).converted == ("strain", ("correction", frames[1]))
    for position in range(0, 10):
        helper.advance(position)
    _until(lambda: helper.value(13) is not None)
    taken = {index for _, index in service.calls}
    # Frames the loop has finished with (0..9) need not be prepared any more;
    # the window ahead of the loop is.
    assert 5 not in taken and 12 not in taken and {1, 2, 3, 10, 11, 13} <= taken
    assert helper.value(1).corrected is None      # released behind the loop
    helper.stop()
    assert helper.join(5) and not helper.active
    assert helper.wait(19, timeout=0.05) is None


class _GatedService(_FakeService):
    """Holds the correction of one frame until ``gate`` is set."""

    def __init__(self, held_index):
        super().__init__()
        self.held_index = held_index
        self.gate = threading.Event()
        self.entered = threading.Event()

    def prepare(self, result, *, operation, frame_index, **kwargs):
        if frame_index == self.held_index:
            self.entered.set()
            self.gate.wait(5)
        return super().prepare(result, operation=operation, frame_index=frame_index, **kwargs)


def test_helper_releases_a_frame_that_settles_after_the_loop_passed_it():
    service = _GatedService(held_index=2)
    frames = [object() for _ in range(8)]
    helper = VideoExportPreparation(service, frames, correction={"a": 1}, takers=2, window=4)
    helper.start()
    _until(service.entered.is_set)
    # The loop gives up on frame 2 (it calculates it itself) and moves on.
    for position in range(0, 5):
        helper.advance(position)
    service.gate.set()
    _until(lambda: helper.value(2) is not None)
    entry = helper.value(2)
    assert entry.ready and entry.corrected is None and entry.converted is None
    for position in range(0, 5):
        value = helper.value(position)
        assert value is None or value.corrected is None
    helper.stop()
    assert helper.join(5)


def test_helper_takes_a_correction_offered_before_a_taker_holds_the_frame():
    service = _GatedService(held_index=0)
    frames = [object() for _ in range(6)]
    helper = VideoExportPreparation(service, frames, correction={"a": 1}, strain={"b": 2},
                                    takers=1, window=4)
    helper.start()
    _until(service.entered.is_set)
    # Frame 0 is held in the service; frame 2's correction arrives from the
    # display meanwhile, so only its conversion is left to prepare.
    helper.offer(2, corrected="from display")
    # A frame a taker holds keeps the taker's value.
    helper.offer(0, corrected="too late")
    service.gate.set()
    _until(lambda: helper.value(2) is not None)
    assert helper.value(2).corrected == "from display"
    assert helper.value(2).converted == ("strain", "from display")
    assert ("correction", 2) not in service.calls
    assert helper.value(0).corrected == ("correction", frames[0])
    helper.stop()
    assert helper.join(5)
