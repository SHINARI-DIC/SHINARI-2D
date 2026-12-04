"""Saved project ROI survives an unrelated previous input.

The tests use the product archive writer and asynchronous GUI restore. Numeric
results below are small fixtures; these checks do not rerun image correlation.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QAction, QDropEvent
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectData, ProjectFile
from src.gui import app_window as window_module


ROI = (160, 120, 128, 96)
MAXIMA = (319, 255, 320, 256)


@pytest.fixture
def windows(app, monkeypatch):
    opened = []
    messages = []
    for name in ("information", "warning", "critical", "question"):
        def answer(_parent, title, message, *args, _name=name, **kwargs):
            messages.append((_name, str(title), str(message)))
            return QMessageBox.Yes if _name == "question" else QMessageBox.Ok
        monkeypatch.setattr(QMessageBox, name, answer)

    def create():
        window = window_module.MainWindow()
        opened.append(window)
        for name in ("_request_raw_finite_strain_cache", "_prewarm_corrected_results_cache"):
            monkeypatch.setattr(window, name, lambda *args, **kwargs: None)
        return window

    yield create, messages
    # Close while the dialog patches are still active, before monkeypatch undo.
    for window in reversed(opened):
        window._shell_force_close = True
        assert window.close()
    app.processEvents()


def _sequence(folder, height, width):
    folder.mkdir()
    base = np.random.default_rng(114).integers(20, 230, (height, width), dtype=np.uint8)
    for index in range(3):
        assert cv2.imwrite(str(folder / f"f{index:03d}.png"), np.roll(base, index, axis=1))
    return folder


def _result(roi):
    x, y, width, height = roi
    gx, gy = np.meshgrid(
        np.arange(x + 10, x + width - 10, 20, dtype=np.float32),
        np.arange(y + 10, y + height - 10, 20, dtype=np.float32),
    )
    shape = gx.shape
    displacement = np.zeros(shape + (2,), dtype=np.float32)
    displacement[..., 0] = 1.25
    return DICResult(
        displacements=displacement, correlation=np.full(shape, 0.98, np.float32),
        exx=np.full(shape, 0.001, np.float32), eyy=np.zeros(shape, np.float32),
        exy=np.zeros(shape, np.float32), grid_x=gx, grid_y=gy, backend="test",
    )


def _save_project(create, folder, *, height=256, width=320, roi=ROI):
    folder.mkdir()
    source = _sequence(folder / "images", height, width)
    writer = create()
    writer._load_media_path(source)
    writer._spin_subset.setValue(21)
    writer._spin_step.setValue(20)
    writer._spin_search.setValue(10)
    writer._chk_roi.setChecked(True)
    for spin, value in zip(writer._roi_spin_boxes(), roi):
        spin.setValue(value)
    assert _roi_state(writer)[0] == roi
    path = ProjectFile.save(
        str(folder / "saved.dicproj"), preset=writer._project_preset_dict(),
        results=[_result(roi), _result(roi)], source_path=str(source), source_mode="folder",
        reference_frame=writer._loader.first_frame(),
    )
    return path


def _roi_state(window):
    return (tuple(spin.value() for spin in window._roi_spin_boxes()),
            tuple(spin.maximum() for spin in window._roi_spin_boxes()), window._image_size)


def _load(window, app, monkeypatch, path, *, route="direct", **kwargs):
    done = []
    def finished(_token, _path, success):
        done.append(success)
    window.project_load_finished.connect(finished)
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kw: (str(path), ""))
        if route == "direct":
            assert window._load_project_path(str(path), **kwargs)
        elif route == "button":
            window._btn_load_project.click()
        elif route == "drop":
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(path))])
            event = QDropEvent(QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
            window.dropEvent(event)
        else:
            assert route == "menu"
            actions = [action for action in window.findChildren(QAction)
                       if ".dicproj" in action.text()
                       and any(word in action.text() for word in ("読込", "Open", "Load"))]
            assert len(actions) == 1
            actions[0].trigger()
        deadline = time.monotonic() + 15
        while not done or window._io_thread is not None:
            app.processEvents()
            assert time.monotonic() < deadline, "project load did not settle"
            time.sleep(0.001)
        assert done == [True]
    finally:
        window.project_load_finished.disconnect(finished)


@pytest.mark.parametrize("route", ["button", "drop", "menu"])
def test_saved_roi_survives_small_previous_input(windows, app, monkeypatch, tmp_path, route):
    create, _messages = windows
    path = _save_project(create, tmp_path / "large")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    window = create()
    window._load_media_path(_sequence(tmp_path / "small", 64, 96))
    assert _roi_state(window)[1] == (95, 63, 96, 64)
    _load(window, app, monkeypatch, path, route=route)
    assert _roi_state(window) == (ROI, MAXIMA, (256, 320))
    assert window._current_roi() == ROI
    assert window._analysis_preset_snapshot["roi"] == list(ROI)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("previous", ["empty", "small"])
def test_reanalysis_worker_receives_saved_roi(windows, app, monkeypatch, tmp_path, previous):
    create, _messages = windows
    path = _save_project(create, tmp_path / "large")
    window = create()
    if previous == "small":
        window._load_media_path(_sequence(tmp_path / "small", 64, 96))
    _load(window, app, monkeypatch, path)
    received = []
    class Signal:
        def connect(self, slot):
            pass
    class Worker:
        def __init__(self, loader, params, *, roi, **kwargs):
            received.append(roi)
            for name in ("progress", "frame_count", "frame_ready", "status", "input_notice",
                         "cpu_parallel_planned", "analysis_done", "error", "finished"):
                setattr(self, name, Signal())
        def start(self):
            pass
    monkeypatch.setattr(window_module, "AnalysisThread", Worker)
    try:
        window._start_dic_analysis()
        assert received == [ROI]
        assert window._analysis_preset_snapshot["roi"] == list(ROI)
    finally:
        window._thread = None
        window._analysis_in_progress = False
        window._end_io_busy()


@pytest.mark.parametrize("roi", [(540, 460, 80, 80), (20, 20, 600, 520)])
def test_saved_roi_can_exceed_bundled_sample_limits(windows, app, monkeypatch, tmp_path, roi):
    create, _messages = windows
    path = _save_project(create, tmp_path / "large", height=560, width=640, roi=roi)
    window = create()
    sample = window_module.BUNDLED_SAMPLE_PROJECT_PATH
    sample_before = hashlib.sha256(sample.read_bytes()).hexdigest()
    _load(window, app, monkeypatch, sample, bind_save_path=False, bundled_sample=True)
    assert _roi_state(window)[1] == (511, 511, 512, 512)
    _load(window, app, monkeypatch, path)
    assert _roi_state(window) == (roi, (639, 559, 640, 560), (560, 640))
    assert window._current_roi() == roi
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == sample_before


def test_failed_restore_keeps_previous_roi_limits_and_saved_session(windows, app, monkeypatch, tmp_path):
    create, messages = windows
    path = _save_project(create, tmp_path / "small", height=64, width=96, roi=(8, 6, 64, 48))
    window = create()
    _load(window, app, monkeypatch, path)
    # The first playback frame reaches the window after the load signal.
    deadline = time.monotonic() + 15
    while window._current_result is None:
        app.processEvents()
        assert time.monotonic() < deadline, "first frame did not arrive"
        time.sleep(0.001)
    state = _roi_state(window)
    loader = window._loader
    results = list(window._results)
    current = window._current_result
    generation = window._saved_results_generation
    fingerprint = window._saved_project_fingerprint
    preset = copy.deepcopy(window._preset_dict())
    preset["roi"] = list(ROI)
    preset["imaging"] = {"enabled": True, "pipeline": {"schema_version": "future", "steps": []}}
    window._loading_project_path = str(tmp_path / "failed.dicproj")
    window._on_project_loaded(ProjectData(preset=preset, results=[_result(ROI)], source_path=""))
    assert any(kind == "critical" and "この版では復元できません" in message
               for kind, _title, message in messages)
    assert _roi_state(window) == state
    assert window._current_roi() == state[0]
    assert window._loader is loader
    assert len(window._results) == len(results)
    assert all(actual is expected for actual, expected in zip(window._results, results))
    assert window._current_result is current
    assert window._saved_results_generation == generation
    assert window._saved_project_fingerprint == fingerprint
    assert not window._has_unsaved_results()


def test_loaded_snapshot_and_resave_preserve_original_roi_and_values(windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    path = _save_project(create, tmp_path / "large")
    original_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    original = ProjectFile.load(str(path))
    window = create()
    window._load_media_path(_sequence(tmp_path / "small", 64, 96))
    _load(window, app, monkeypatch, path)
    assert window._analysis_display_roi() == ROI
    assert window._project_preset_dict()["roi"] == list(ROI)
    resaved = ProjectFile.save(
        str(tmp_path / "resaved.dicproj"), preset=window._project_preset_dict(),
        results=window._results, source_path=str(window._loader.source_path), source_mode="folder",
    )
    restored = ProjectFile.load(str(resaved))
    assert restored.preset["roi"] == original.preset["roi"] == list(ROI)
    assert len(restored.results) == len(original.results)
    for old, new in zip(original.results, restored.results):
        for field in ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
            a, b = np.asarray(getattr(old, field)), np.asarray(getattr(new, field))
            assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_sha
