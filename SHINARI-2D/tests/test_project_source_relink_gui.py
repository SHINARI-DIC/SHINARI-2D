"""Relinking moved source images to a project restored without them."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QScrollArea

from src.core.dic_engine import DICResult
from src.core.io_handler import ImageLoader, ProjectFile

SHAPE = (48, 64)
FRAMES = 6
RESULTS = FRAMES - 1   # the first frame is the reference
ORIGINAL_NAME = "float32_series_for_relink_test_long_folder_name"


def _frames(seed: int):
    rng = np.random.default_rng(seed)
    return [rng.uniform(200.0, 3000.0, SHAPE).astype(np.float32) for _ in range(FRAMES)]


def _write_folder(folder: Path, frames) -> Path:
    folder.mkdir(parents=True)
    for index, frame in enumerate(frames):
        assert cv2.imwrite(str(folder / f"frame_{index:03d}.tif"), frame)
    return folder


def _result(value: float) -> DICResult:
    grid_x, grid_y = np.meshgrid(np.array([16.0, 32.0, 48.0]), np.array([16.0, 32.0]))
    shape = grid_x.shape
    return DICResult(
        displacements=np.zeros(shape + (2,), dtype=np.float32),
        correlation=np.ones(shape, dtype=np.float32),
        exx=np.full(shape, value, dtype=np.float32),
        eyy=np.zeros(shape, dtype=np.float32),
        exy=np.zeros(shape, dtype=np.float32),
        grid_x=grid_x, grid_y=grid_y, backend="test",
    )


def _wait_until(condition, message: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if condition():
            return
        QTest.qWait(5)
    pytest.fail(message)


@pytest.fixture
def moved_project(main_window, tmp_path, monkeypatch):
    """A saved project whose processed float32 folder was moved and renamed."""
    w = main_window
    monkeypatch.setattr(w, "_request_raw_finite_strain_cache", lambda *a: None)
    monkeypatch.setattr(w, "_prewarm_corrected_results_cache", lambda *a: None)
    original = _write_folder(tmp_path / "data" / ORIGINAL_NAME, _frames(1))
    loader = ImageLoader(str(original))
    native = np.array(loader.get_analysis_frame(0, mode="native"), copy=True)
    display = np.array(loader.display_image(native, mode="native"), copy=True)
    loader.close()
    preset = w._preset_dict()
    preset["input_intensity_conversion"] = {
        "schema": "shinari/intensity-conversion/2",
        "analysis_input_mode": "native", "source_dtype": "float32",
    }
    project = tmp_path / "projects" / "run.dicproj"
    project.parent.mkdir()
    ProjectFile.save(
        str(project), preset=preset,
        results=[_result(0.001 * (i + 1)) for i in range(RESULTS)],
        source_path=str(original), source_mode="folder",
        reference_frame=display, analysis_reference_frame=native,
    )
    moved = tmp_path / "archive" / "processed_tif_renamed"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))
    return project, original, moved, native


def _open(window, project: Path) -> None:
    assert window._load_project_path(str(project))
    _wait_until(lambda: window._io_thread is None and window._results,
                "the project did not open")


def test_moved_source_shows_the_notice_and_relinks_without_replacing_results(
        main_window, moved_project, monkeypatch, tmp_path):
    w = main_window
    project, original, moved, native = moved_project
    _open(w, project)

    assert w._loader is None
    assert len(w._results) == RESULTS
    assert not w._btn_relink_source.isHidden()
    lines = w._lbl_file.text().splitlines()
    assert len(lines) == 2 and lines[0].startswith("元画像なし: ")
    assert lines[1] == f"結果 {RESULTS} フレーム・背景は参照画像"
    assert w._lbl_file.toolTip() == str(original)
    assert "元画像なし・背景は参照画像" in w.statusBar().currentMessage()
    assert not np.any(w._current_frame)        # blank frame kept for the frame state
    assert np.any(w._compose_display_image(update_side_panels=False))
    assert not w._has_unsaved_results()

    results = list(w._results)
    generation = w._results_generation
    saved_fingerprint = w._saved_project_fingerprint
    starts = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda parent, title, start: starts.append((title, start)) or str(moved))
    w._choose_relink_source()

    assert starts and ORIGINAL_NAME in starts[0][0]
    assert starts[0][1] == str(original.parent)   # nearest existing folder
    assert w._loader is not None and Path(w._loader.source_path) == moved
    assert w._results_generation == generation
    assert len(w._results) == RESULTS
    assert all(a is b for a, b in zip(w._results, results))
    np.testing.assert_array_equal(w._analysis_reference_frame, native)
    assert w._btn_relink_source.isHidden()
    assert w._lbl_file.text().startswith("processed_tif_renamed")
    assert w._playback is not None and w._playback.total() == FRAMES
    assert w._btn_export_video.isEnabled() and w._btn_run.isEnabled()
    assert "元画像の場所を更新しました" in w.statusBar().currentMessage()
    _wait_until(lambda: w._presented_frame_index == FRAMES - 1
                and w._pending_playback_display is None,
                "the last result frame was not shown with its background")
    assert w._current_result is w._results[-1]
    assert np.any(w._current_frame)
    # Changed, but not written: Save records the new location.
    assert w._has_unsaved_results()
    assert w._saved_project_fingerprint == saved_fingerprint
    launched = []
    monkeypatch.setattr(w, "_launch_project_save",
                        lambda snapshot, cached: launched.append(snapshot))
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *a: False)
    w._save_project_to(str(project))
    assert launched and launched[0].source_path == str(moved)
    assert launched[0].source_mode == "folder"
    np.testing.assert_array_equal(launched[0].analysis_reference_frame, native)
    assert ProjectFile.load(str(project)).source_path == str(original)


def test_a_different_folder_is_rejected_without_any_change(
        main_window, moved_project, monkeypatch, tmp_path):
    w = main_window
    project, _original, moved, _native = moved_project
    _open(w, project)
    other = _write_folder(tmp_path / "other", _frames(2))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda parent, title, text: warnings.append(text))
    generation = w._results_generation
    results = list(w._results)

    assert not w._relink_source(other)

    assert len(warnings) == 1 and len(warnings[0].splitlines()) == 2
    assert "参照画像の内容" in warnings[0]
    assert w._loader is None
    assert w._results_generation == generation
    assert all(a is b for a, b in zip(w._results, results))
    assert not w._btn_relink_source.isHidden()
    assert not w._has_unsaved_results()
    # A file is not a folder input.
    stack = tmp_path / "stack.tif"
    assert cv2.imwritemulti(str(stack), _frames(1))
    assert not w._relink_source(stack)
    assert "フォルダを選んで" in warnings[-1]
    assert w._relink_source(moved)


def test_opening_the_same_folder_as_input_keeps_the_results(
        main_window, moved_project, monkeypatch):
    w = main_window
    project, _original, moved, _native = moved_project
    _open(w, project)
    generation = w._results_generation
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a))

    assert w._load_media_path(moved) is None

    assert not asked
    assert w._loader is not None and Path(w._loader.source_path) == moved
    assert w._results_generation == generation and len(w._results) == RESULTS
    assert w._current_project_path == str(project)
    assert w._btn_save_project.isEnabled()


def test_opening_another_input_asks_before_discarding_clean_results(
        main_window, moved_project, monkeypatch, tmp_path):
    w = main_window
    project, _original, _moved, _native = moved_project
    _open(w, project)
    QApplication.processEvents()       # the hidden window offers nothing
    w.show()
    QApplication.processEvents()
    assert not w._has_unsaved_results()
    other = _write_folder(tmp_path / "other", _frames(3))
    answers = [QMessageBox.No, QMessageBox.Yes]
    asked = []

    def question(parent, title, text, *args):
        asked.append(text)
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "question", question)

    assert w._load_media_path(other) is None
    assert len(asked) == 1 and "結果を破棄" in asked[0]
    assert w._loader is None and len(w._results) == RESULTS

    assert w._load_media_path(other) is False
    assert len(asked) == 2
    assert w._results == []
    assert Path(w._loader.source_path) == other
    assert w._btn_relink_source.isHidden()
    assert w._lbl_file.toolTip() == str(other)


def test_unverifiable_input_lets_the_user_choose(
        main_window, tmp_path, monkeypatch):
    """An old project without a stored reference cannot compare the content."""
    w = main_window
    monkeypatch.setattr(w, "_request_raw_finite_strain_cache", lambda *a: None)
    monkeypatch.setattr(w, "_prewarm_corrected_results_cache", lambda *a: None)
    from src.core.io_handler import ProjectData
    folder = _write_folder(tmp_path / "processed", _frames(4))
    data = ProjectData(
        preset=w._preset_dict(), results=[_result(0.0) for _ in range(RESULTS)],
        source_path=str(tmp_path / "gone"), source_mode="folder",
    )
    w._loading_project_path = str(tmp_path / "p.dicproj")
    w._on_project_loaded(data)
    assert w._source_relink_available()
    replies = [QMessageBox.No, QMessageBox.Yes]
    questions = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: questions.append(text) or replies.pop(0))

    assert not w._relink_source(folder)
    assert w._loader is None
    assert w._relink_source(folder)
    assert len(questions) == 2 and "照合できません" in questions[0]
    assert len(questions[0].splitlines()) == 2
    assert w._loader is not None and len(w._results) == RESULTS


def test_the_offer_appears_once_when_the_window_is_visible(
        main_window, moved_project, monkeypatch):
    w = main_window
    project, _original, moved, _native = moved_project
    w.show()
    QApplication.processEvents()
    _open(w, project)
    _wait_until(lambda: any(box.isVisible() for box in w.findChildren(QMessageBox)),
                "the locate offer was not shown")
    boxes = [box for box in w.findChildren(QMessageBox) if box.isVisible()]
    assert len(boxes) == 1
    box = boxes[0]
    assert box.windowTitle() == "元画像が見つかりません"
    assert len(box.text().splitlines()) == 2
    assert box.windowModality() == Qt.WindowModal
    labels = [button.text() for button in box.buttons()]
    assert labels == ["場所を選ぶ…", "結果のみ表示"]
    chosen = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a: chosen.append(a) or str(moved))
    next(b for b in box.buttons() if b.text() == "場所を選ぶ…").click()
    _wait_until(lambda: w._loader is not None, "choosing the location did not relink")
    assert len(chosen) == 1 and len(w._results) == RESULTS


def test_results_only_closes_the_offer_and_keeps_the_results_playable(
        main_window, moved_project):
    w = main_window
    project, *_ = moved_project
    w.show()
    QApplication.processEvents()
    _open(w, project)
    _wait_until(lambda: any(box.isVisible() for box in w.findChildren(QMessageBox)),
                "the locate offer was not shown")
    box = next(box for box in w.findChildren(QMessageBox) if box.isVisible())
    generation = w._results_generation
    next(b for b in box.buttons() if b.text() == "結果のみ表示").click()
    _wait_until(lambda: not any(b.isVisible() for b in w.findChildren(QMessageBox)),
                "the offer stayed open")
    assert w._loader is None and not w._btn_relink_source.isHidden()
    assert w._results_generation == generation and len(w._results) == RESULTS
    assert w._playback is not None and w._playback.total() == FRAMES
    assert w._btn_play.isEnabled() and w._slider_frame.isEnabled()
    w._btn_back_step.click()
    _wait_until(lambda: w._presented_frame_index == FRAMES - 2
                and w._pending_playback_display is None,
                "stepping back did not show the previous result")
    assert w._current_result is w._results[-2]


@pytest.mark.parametrize("sidebar", [None, 270])
def test_notice_and_button_fit_at_820_by_620(main_window, moved_project, sidebar):
    w = main_window
    project, *_ = moved_project
    _open(w, project)
    QApplication.processEvents()          # hidden: no offer
    w.resize(820, 620)
    w.show()
    if sidebar is not None:
        w._main_splitter.setSizes([sidebar, 820 - sidebar])
    w._tabs_panel.setCurrentIndex(1)
    for box in w.findChildren(QMessageBox):
        box.close()
    QApplication.processEvents()
    QTest.qWait(20)
    QApplication.processEvents()
    assert (w.width(), w.height()) == (820, 620)
    scroll = w._tabs_panel.widget(1)
    assert isinstance(scroll, QScrollArea)
    assert scroll.horizontalScrollBar().maximum() == 0
    label = w._lbl_file
    metrics = label.fontMetrics()
    width = label.contentsRect().width()
    lines = label.text().splitlines()
    assert len(lines) == 2
    assert all(metrics.horizontalAdvance(line) <= width for line in lines), (lines, width)
    # The long folder name is shortened in the middle; the tooltip has the path.
    assert "…" in lines[0] and lines[0].endswith(ORIGINAL_NAME[-2:])
    for control in (label, w._btn_relink_source):
        assert control.isVisible()
        rect = control.rect()
        rect.moveTopLeft(control.mapTo(scroll.viewport(), rect.topLeft()))
        assert rect.left() >= 0 and rect.right() <= scroll.viewport().width()
    assert w.grab().save(str(project.parent / f"relink_820x620_{sidebar}.png"))


def test_a_failed_attach_returns_to_the_results_only_state(
        main_window, moved_project, monkeypatch):
    w = main_window
    project, _original, moved, native = moved_project
    _open(w, project)
    generation = w._results_generation
    blank = w._current_frame

    def broken_post_load():
        raise OSError("injected display failure")

    errors = []
    monkeypatch.setattr(w, "_post_load", broken_post_load)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a))

    assert not w._relink_source(moved)

    assert errors
    assert w._loader is None
    # Back to playing the results over the stand-in background.
    assert w._playback is not None and w._playback.total() == FRAMES
    assert w._playback.index() == FRAMES - 1
    assert w._results_generation == generation and len(w._results) == RESULTS
    assert w._current_frame is blank
    np.testing.assert_array_equal(w._analysis_reference_frame, native)
    assert not w._btn_relink_source.isHidden()
    assert not w._has_unsaved_results()


def _shown(window, index: int) -> bool:
    return (window._presented_frame_index == index
            and window._pending_playback_display is None)


def test_results_only_view_steps_and_plays_the_saved_results(
        main_window, moved_project):
    w = main_window
    project, *_ = moved_project
    _open(w, project)

    assert w._loader is None and w._source_relink_available()
    # The reference image and the five results, numbered as in the source.
    assert w._playback is not None and w._playback.total() == FRAMES
    for control in (w._slider_frame, w._btn_to_start, w._btn_back_step,
                    w._btn_play, w._btn_fwd_step, w._btn_to_end,
                    w._combo_speed, w._chk_loop):
        assert control.isEnabled()
    assert (w._slider_frame.minimum(), w._slider_frame.maximum()) == (0, FRAMES - 1)
    # Opens at the last result, like a project whose source is found.
    _wait_until(lambda: _shown(w, FRAMES - 1), "the last result was not shown")
    assert w._current_result is w._results[-1]
    assert w._slider_frame.value() == FRAMES - 1

    w._btn_to_start.click()
    _wait_until(lambda: _shown(w, 0), "the reference image was not shown")
    assert w._current_result is None
    assert w._current_frame is w._blank_background
    assert np.any(w._compose_display_image(update_side_panels=False))
    for _step in range(2):
        w._btn_fwd_step.click()
    _wait_until(lambda: _shown(w, 2), "stepping forward did not show result 2")
    assert w._current_result is w._results[1]
    assert w._current_frame is w._blank_background
    assert w._slider_frame.value() == 2
    assert w._lbl_playback_pos.text().startswith(f"フレーム 2 / {FRAMES - 1}")
    w._slider_frame.setValue(4)
    _wait_until(lambda: _shown(w, 4), "the slider did not show result 4")
    assert w._current_result is w._results[3]

    w._spin_fps.setValue(50.0)          # 50 images per second
    w._chk_loop.setChecked(True)
    w._btn_play.click()
    assert w._playback.is_playing() and w._btn_play.text() == "⏸ 停止"
    visited = set()

    def moved_on() -> bool:
        if w._presented_frame_index is not None:
            visited.add(w._presented_frame_index)
        return len(visited) >= 3

    _wait_until(moved_on, "playback did not advance through the results")
    w._btn_play.click()
    assert not w._playback.is_playing() and w._btn_play.text() == "▶ 再生"
    assert w._loader is None and len(w._results) == RESULTS


def test_results_only_analysis_and_optimization_explain_the_missing_source(
        main_window, moved_project, monkeypatch):
    w = main_window
    project, *_ = moved_project
    _open(w, project)
    generation = w._results_generation
    assert w._btn_run.isEnabled() and w._popt_btn_run.isEnabled()
    shown = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda parent, title, text, *a: shown.append((title, text)))

    w._btn_run.click()
    w._popt_btn_run.click()

    assert [title for title, _text in shown] == ["元画像が見つかりません"] * 2
    assert shown[0][1].startswith("元画像が見つからないため、解析できません。")
    assert shown[1][1].startswith("元画像が見つからないため、最適化できません。")
    for _title, text in shown:
        lines = text.splitlines()
        assert len(lines) == 2
        assert "［入力］タブの［元画像の場所を選ぶ…］" in lines[1]
    assert w._thread is None and w._popt_worker is None
    assert w._results_generation == generation and len(w._results) == RESULTS
    assert w._btn_run.text() == "解析開始"


def test_results_only_save_keeps_the_source_location_for_later(
        main_window, moved_project, monkeypatch, tmp_path):
    w = main_window
    project, original, moved, native = moved_project
    _open(w, project)
    w._pb_set_index(2)
    _wait_until(lambda: _shown(w, 2), "result 2 was not shown")
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *a: False)
    copy = tmp_path / "projects" / "results_only.dicproj"

    w._save_project_to(str(copy))
    _wait_until(lambda: w._io_thread is None and copy.is_file(),
                "the results-only project was not saved")

    saved = ProjectFile.load(str(copy))
    assert saved.source_path == str(original)
    assert saved.source_mode == "folder"
    assert saved.preset["display_view"]["frame"] == 2
    assert len(saved.results) == RESULTS
    np.testing.assert_array_equal(saved.analysis_reference_frame, native)
    assert w._current_project_path == str(copy)
    assert not w._has_unsaved_results()

    # Once the images are back where they were, the saved copy uses them again.
    shutil.move(str(moved), str(original))
    _open(w, copy)
    assert w._loader is not None and Path(w._loader.source_path) == original
    assert w._btn_relink_source.isHidden()
    assert w._playback.total() == FRAMES
    _wait_until(lambda: _shown(w, 2), "the saved frame was not shown with its source")
    assert w._current_result is w._results[1]
    assert w._current_frame is not w._blank_background and np.any(w._current_frame)


def test_results_only_video_and_still_export_use_the_stand_in_background(
        main_window, moved_project, monkeypatch, tmp_path):
    from src.core import video_exporter
    from src.gui import app_window
    from src.gui.plot_export import save_snapshot_dir

    w = main_window
    project, *_ = moved_project
    _open(w, project)
    _wait_until(lambda: _shown(w, FRAMES - 1), "the last result was not shown")
    assert w._btn_export_video.isEnabled() and w._btn_export_png.isEnabled()
    writers = []

    class _MemoryWriter:
        def __init__(self, path, *, fps, frame_size):
            self.path, self.frames = path, []
            writers.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is None:
                Path(self.path).write_bytes(b"complete fake AVI")
            return False

        def write(self, frame):
            self.frames.append(np.asarray(frame).copy())

    class _Capture:
        def __init__(self, _path):
            self._position = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return (len(writers[-1].frames)
                    if prop == app_window.cv2.CAP_PROP_FRAME_COUNT else 0)

        def set(self, prop, value):
            self._position = int(value)
            return True

        def read(self):
            frames = writers[-1].frames
            if 0 <= self._position < len(frames):
                self._position += 1
                return True, frames[self._position - 1]
            return False, None

        def release(self):
            return None

    out = tmp_path / "results_only.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    finished = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: finished.append(a))
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *a, **k: pytest.fail(f"export failed: {a}"))
    monkeypatch.setattr(video_exporter, "VideoWriter", _MemoryWriter)
    monkeypatch.setattr(app_window.cv2, "VideoCapture", _Capture)

    w._export_video()

    assert len(writers) == 1 and len(writers[0].frames) == FRAMES
    assert out.read_bytes() == b"complete fake AVI"
    frames = writers[0].frames
    assert np.any(frames[0])                           # the reference image behind
    assert not np.array_equal(frames[0], frames[-1])   # a result drawn over it
    assert finished
    assert w._playback.index() == FRAMES - 1 and w._loader is None

    snapshots = tmp_path / "snapshots"
    save_snapshot_dir(snapshots)
    w._export_view_png()
    pngs = list(snapshots.glob("*.png"))
    assert len(pngs) == 1 and pngs[0].name.startswith(f"view_f{FRAMES - 1}_")
