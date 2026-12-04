"""GUI video-export contract tests with synthetic frames and test doubles.

These tests call the export, close-event, and post-load handlers. Playback,
loading, dialogs, encoding, and selected GUI callbacks use test doubles;
the successful-export test also replaces video decoding while retaining
display composition. Codec-dependent checks are in test_video_export_integration.py.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox


class _Playback:
    def __init__(self, window, frames, *, index=1, playing=True):
        self._window = window
        self._frames = frames
        self._index = index
        self._playing = playing
        self._fps_target = 20.0
        self.pause_calls = 0
        self.play_calls = 0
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
        return self._playing

    def pause(self):
        self.pause_calls += 1
        self._playing = False

    def play(self):
        self.play_calls += 1
        self._playing = True

    def set_index(self, index, *, synchronous=False):
        assert synchronous, "video rendering must bypass asynchronous display frames"
        self._index = int(index)
        self.visited.append(self._index)
        self._window._current_frame = self._frames[self._index]

    def set_fps_target(self, fps):
        self._fps_target = float(fps)


class _MemoryWriter:
    instances = []

    def __init__(self, path, *, fps, frame_size):
        self.path = path
        self.fps = fps
        self.frame_size = frame_size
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


def test_real_export_path_restores_playing_state(main_window, monkeypatch, tmp_path):
    from src.core import video_exporter
    from src.gui import app_window

    class _ReadableCapture:
        def __init__(self, _path):
            self._position = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == app_window.cv2.CAP_PROP_FRAME_COUNT:
                return len(_MemoryWriter.instances[-1].frames)
            return 0

        def set(self, prop, value):
            if prop == app_window.cv2.CAP_PROP_POS_FRAMES:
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

    frames = [np.full((24, 32), value, np.uint8) for value in (20, 80, 140)]
    playback = _Playback(main_window, frames, index=1, playing=True)
    main_window._loader = SimpleNamespace(close=lambda: None, step=5)
    main_window._playback = playback
    main_window._current_frame = frames[1]
    main_window._reference_frame = frames[0].copy()
    main_window._image_size = frames[0].shape

    out_path = tmp_path / "export.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out_path), ""))
    def confirm(_owner, _title, message, *_args):
        assert main_window._combo_display_mode.currentText() in message
        assert main_window._selected_display_mode() not in message
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    information_calls = []
    critical_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *a, **k: information_calls.append((a, k)),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *a, **k: critical_calls.append((a, k)),
    )
    monkeypatch.setattr(main_window, "_is_busy", lambda: False)
    busy_calls = []
    monkeypatch.setattr(
        main_window, "_begin_io_busy",
        lambda *a, **k: busy_calls.append((a, k)),
    )
    monkeypatch.setattr(main_window, "_end_io_busy", lambda: None)
    monkeypatch.setattr(main_window, "_update_playback_info", lambda: None)
    monkeypatch.setattr(main_window, "_on_tfilter_changed", lambda: None)
    blocked = main_window._spin_fps.blockSignals(True)
    main_window._spin_fps.setValue(100.0)
    main_window._spin_fps.blockSignals(blocked)
    main_window._on_input_fps_changed(100.0)
    _MemoryWriter.instances.clear()
    monkeypatch.setattr(video_exporter, "VideoWriter", _MemoryWriter)
    monkeypatch.setattr(app_window.cv2, "VideoCapture", _ReadableCapture)
    real_compose = main_window._compose_display_image
    busy_during_render = []

    def compose_while_recording_busy(*args, **kwargs):
        busy_during_render.append(main_window._video_export_in_progress)
        return real_compose(*args, **kwargs)

    monkeypatch.setattr(
        main_window, "_compose_display_image", compose_while_recording_busy)

    main_window._export_video()

    assert len(_MemoryWriter.instances) == 1
    # The loaded sequence contains every fifth source frame: 100 / 5 = 20 fps.
    assert _MemoryWriter.instances[0].fps == 20.0
    assert len(_MemoryWriter.instances[0].frames) == 3
    assert playback.visited == [0, 1, 2, 1]
    assert playback.pause_calls == 1
    assert playback.play_calls == 1
    assert playback.is_playing()
    assert playback.index() == 1
    assert busy_during_render and all(busy_during_render)
    assert busy_calls and busy_calls[-1][1]["cancellable"] is True
    assert main_window._video_export_in_progress is False
    assert out_path.read_bytes() == b"complete fake AVI"
    assert not critical_calls
    assert information_calls
    main_window._video_export_in_progress = True
    assert type(main_window)._is_busy(main_window)
    main_window._video_export_in_progress = False


def test_close_during_video_export_requests_cancel_and_keeps_window_alive(
        main_window, monkeypatch):
    class CloseEvent:
        accepted = False
        ignored = False

        def accept(self):
            self.accepted = True

        def ignore(self):
            self.ignored = True

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("video export close must not enter generic close")),
    )
    main_window._video_export_in_progress = True
    main_window._video_export_cancel_requested = False
    event = CloseEvent()
    try:
        main_window.closeEvent(event)
        assert event.ignored and not event.accepted
        assert main_window._video_export_cancel_requested
        assert not main_window._closing
        assert "動画エクスポートの中止を待っています" in (
            main_window.statusBar().currentMessage())
    finally:
        main_window._video_export_in_progress = False
        main_window._video_export_cancel_requested = False


def test_cancelled_export_preserves_an_existing_video(
        main_window, monkeypatch, tmp_path):
    from src.core import video_exporter
    from src.gui import app_window

    frames = [
        np.full((24, 32), value, np.uint8)
        for value in range(12)
    ]
    playback = _Playback(main_window, frames, index=4, playing=False)
    main_window._loader = SimpleNamespace(
        close=lambda: None,
        step=1,
        source_path=tmp_path / "input.tif",
    )
    main_window._playback = playback
    main_window._current_frame = frames[4]
    main_window._reference_frame = frames[0].copy()
    main_window._image_size = frames[0].shape
    out_path = tmp_path / "existing.avi"
    out_path.write_bytes(b"old complete AVI")

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(out_path), ""),
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    information_calls = []
    critical_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *a, **k: information_calls.append((a, k)),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *a, **k: critical_calls.append((a, k)),
    )
    monkeypatch.setattr(main_window, "_is_busy", lambda: False)
    monkeypatch.setattr(main_window, "_begin_io_busy", lambda *a, **k: None)
    monkeypatch.setattr(main_window, "_end_io_busy", lambda: None)
    monkeypatch.setattr(main_window, "_update_playback_info", lambda: None)
    monkeypatch.setattr(main_window, "_on_tfilter_changed", lambda: None)
    blocked = main_window._spin_fps.blockSignals(True)
    main_window._spin_fps.setValue(30.0)
    main_window._spin_fps.blockSignals(blocked)
    _MemoryWriter.instances.clear()
    monkeypatch.setattr(video_exporter, "VideoWriter", _MemoryWriter)

    process_calls = 0

    def request_cancel_during_loop():
        nonlocal process_calls
        process_calls += 1
        if process_calls >= 2:
            main_window._video_export_cancel_requested = True

    monkeypatch.setattr(
        app_window.QApplication,
        "processEvents",
        request_cancel_during_loop,
    )

    main_window._export_video()

    assert process_calls >= 2
    assert out_path.read_bytes() == b"old complete AVI"
    assert not list(tmp_path.glob(".shinari-export-*"))
    assert not critical_calls
    assert information_calls
    assert playback.index() == 4
    assert main_window._video_export_in_progress is False


class _Loader:
    def __init__(self, frames, source_path):
        self._frames = frames
        self.source_path = Path(source_path)

    def total_frames(self):
        return len(self._frames)

    def raw_total_frames(self):
        return len(self._frames)

    def first_frame(self):
        return self._frames[0]

    def get_frame(self, index):
        return self._frames[index]

    def close(self):
        return None


def test_post_load_enables_real_export_button(main_window, tmp_path):
    frames = [np.zeros((12, 16), np.uint8), np.ones((12, 16), np.uint8)]
    main_window._loader = _Loader(frames, tmp_path / "input.tif")

    main_window._post_load()

    assert main_window._btn_export_video.isEnabled()
    assert main_window._playback is not None
    assert main_window._playback.total() == 2
