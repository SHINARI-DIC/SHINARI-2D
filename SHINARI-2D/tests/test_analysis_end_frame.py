"""The slider and frame number name the frame on show when an analysis ends.

A real analysis runs through the window: the frames of a run reach the view by
their own route, and the playback controls learn of them only from this ending.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from src.i18n import tr


FRAMES = 7


def _pump(seconds: float = 0.05) -> None:
    app = QApplication.instance()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.002)


def _wait_for(condition, limit: float = 60.0) -> None:
    start = time.perf_counter()
    while time.perf_counter() - start < limit:
        _pump()
        if condition():
            return
    raise AssertionError("the window did not reach the expected state")


@pytest.fixture
def prepared(main_window, tmp_path, monkeypatch):
    for name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    noise = np.random.default_rng(5).normal(128.0, 40.0, (180, 220)).astype(np.float32)
    base = cv2.GaussianBlur(noise, (0, 0), 1.3)
    images = []
    for index in range(FRAMES):
        image = np.clip(np.roll(base, index * 3, axis=1), 0, 255).astype(np.uint8)
        cv2.imwrite(str(tmp_path / f"f{index:03d}.png"), image)
        images.append(image.astype(np.float32))
    window = main_window
    window._load_media_path(tmp_path)
    _wait_for(lambda: window._loader is not None and not window._is_busy())
    window._spin_subset.setValue(21)
    window._spin_step.setValue(40)
    window._spin_search.setValue(12)
    return window, images


def _image_on_show(window, images) -> int:
    frame = window._current_frame
    plane = (frame if frame.ndim == 2 else frame[..., 0]).astype(np.float32)
    return int(np.argmin([np.mean(np.abs(plane - image)) for image in images]))


def _settled(window, index) -> bool:
    return (window._presented_frame_index == index
            and window._pending_playback_display is None
            and (window._thread is None or not window._thread.isRunning()))


def _assert_controls_name(window, images, index) -> None:
    absolute = window._abs_frame(index)
    last = window._abs_frame(window._playback.total() - 1)
    assert window._playback.index() == index
    assert window._slider_frame.value() == absolute
    assert window._lbl_playback_pos.text().startswith(
        tr("フレーム {absolute} / {last_abs}{time_part}").format(
            absolute=absolute, last_abs=last, time_part=""))
    assert _image_on_show(window, images) == absolute
    assert window._current_result is window._lookup_result_for_index(index)


@pytest.mark.parametrize("start,step,moved_to", [
    (0, 1, 0),   # the slider where a loaded input leaves it
    (0, 1, 3),   # the user looked at another frame first
    (1, 2, 0),   # a range that does not start at the first frame
])
def test_finished_analysis_ends_on_the_last_frame(prepared, start, step, moved_to):
    window, images = prepared
    window._spin_frame_start.setValue(start)
    window._spin_frame_step.setValue(step)
    _pump(0.3)
    if moved_to:
        window._pb_set_index(moved_to)
        _wait_for(lambda: _settled(window, moved_to))

    window._toggle_analysis()
    last = window._playback.total() - 1
    _wait_for(lambda: not window._analysis_in_progress and _settled(window, last))

    assert len(window._results) == last
    assert window._current_result is window._results[-1]
    _assert_controls_name(window, images, last)


def test_replay_starts_from_the_position_the_controls_name(prepared):
    window, images = prepared
    window._toggle_analysis()
    last = window._playback.total() - 1
    _wait_for(lambda: not window._analysis_in_progress and _settled(window, last))
    window._pb_step(-1)
    _wait_for(lambda: _settled(window, last - 1))
    _assert_controls_name(window, images, last - 1)


def test_stopped_analysis_leaves_the_controls_on_the_frame_on_show(prepared):
    window, images = prepared
    window._pb_set_index(2)
    _wait_for(lambda: _settled(window, 2))

    window._toggle_analysis()
    window._toggle_analysis()
    _wait_for(lambda: not window._analysis_in_progress
              and (window._thread is None or not window._thread.isRunning()))
    # A stop can keep some of the results or none: the last one, or the frame
    # the controls named before the run.
    results = window._active_results()
    expected = len(results) - 1 + window._results_first_rel_idx if results else 2
    _wait_for(lambda: _settled(window, expected))
    _assert_controls_name(window, images, expected)
