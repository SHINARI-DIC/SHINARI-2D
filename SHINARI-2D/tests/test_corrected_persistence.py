"""Spatial correction is prepared after loading and never saved as project data."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from tests.test_interactive_result_preparation import _reference_preparation


def _results():
    yy, xx = np.mgrid[0:5, 0:5].astype(np.float32)
    xx *= 5.0
    yy *= 5.0
    results = []
    for index in range(3):
        u = np.full(xx.shape, 0.1 * index, dtype=np.float32)
        v = np.full(yy.shape, 0.2 * index, dtype=np.float32)
        zeros = np.zeros(xx.shape, dtype=np.float32)
        results.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones(xx.shape, dtype=np.float32),
            exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
            grid_x=xx + u, grid_y=yy + v, backend="test",
        ))
    return results


def _process_until(app, predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert predicate(), "expected GUI/worker event was not delivered"


def _drain_corrected_worker(window, app):
    worker = window._corrected_worker
    if worker is not None:
        assert worker.wait(10000), "corrected worker did not finish"
    for _ in range(10):
        app.processEvents()


def test_gui_save_keeps_spatial_correction_cache_out_of_archive(
        main_window, app, monkeypatch, tmp_path):
    """Exercise the real GUI snapshot, save worker, and ZIP serializer."""
    window = main_window
    raw = _results()
    window._results = raw
    window._current_result = raw[-1]
    window._analysis_preset_snapshot = window._project_preset_dict()
    window._analysis_reference_frame = None
    window._analysis_reference_display_frame = None
    # Use visibly distinct derived arrays, so accidental replacement of raw
    # result values is caught as well as an additional archive member.
    corrected = _results()
    for result in corrected:
        result.displacements += 999.0
        result.exx += 777.0
        result.backend = "test+corrected"
    window._subset_dialog_corrected_cache = (
        window._corrected_dialog_cache_key(raw), corrected)
    monkeypatch.setattr(window, "_strain_recompute_required", lambda *_a: False)
    errors = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *_a, **_k: errors.append(text),
    )
    path = tmp_path / "raw-with-session-correction.dicproj"

    window._save_project_to(str(path))
    worker = window._io_thread
    assert worker is not None
    assert worker.wait(10000), "project save worker did not finish"
    _process_until(app, lambda: window._io_thread is None)
    assert errors == []
    assert path.is_file()

    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {
            ProjectFile.PROJECT_NAME, ProjectFile.RESULTS_NAME,
        }
        metadata = json.loads(archive.read(ProjectFile.PROJECT_NAME))
        assert "corrected_results" not in metadata
        assert "corrected_cache" not in metadata
        assert "tfilter_meta" not in metadata
        with np.load(io.BytesIO(archive.read(ProjectFile.RESULTS_NAME))) as arrays:
            for name in ("u", "v", "exx", "eyy", "exy"):
                np.testing.assert_array_equal(
                    arrays[name], np.stack([getattr(result, name) for result in raw]))
    restored = ProjectFile.load(str(path))
    assert restored.tfilter_results == []
    assert restored.temporal_integration_results == []
    for original, loaded in zip(raw, restored.results):
        np.testing.assert_array_equal(loaded.displacements, original.displacements)
        np.testing.assert_array_equal(loaded.exx, original.exx)


@pytest.mark.parametrize("correction_enabled", [False, True])
def test_project_restore_prepares_correction_without_blocking_gui(
        main_window, app, monkeypatch, tmp_path, correction_enabled):
    """Actual project loading starts the worker after committing the raw session."""
    import src.core.correction as correction

    window = main_window
    preset = window._project_preset_dict()
    preset["correction_enabled"] = correction_enabled
    path = ProjectFile.save(
        str(tmp_path / "load.dicproj"), preset=preset, results=_results())
    loaded = ProjectFile.load(str(path))
    errors = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *_a, **_k: errors.append(text),
    )
    entered = threading.Event()
    release = threading.Event()
    ticks = []
    original_apply = correction.apply_correction_to_result
    completed = []
    original_finish = window._finish_project_load

    def record_finish(request, success):
        original_finish(request, success)
        completed.append(success)

    def paused_apply(*args, **kwargs):
        entered.set()
        assert release.wait(5.0), "test did not release correction worker"
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(window, "_finish_project_load", record_finish)
    # Correction runs in the display child; hold it at the worker's
    # in-process seam so the test can observe the running worker.
    _reference_preparation(monkeypatch, correction=paused_apply)
    monkeypatch.setattr(
        window, "_loading_project_path", str(path), raising=False)
    try:
        window._on_project_loaded(loaded)
        assert completed == [True]
        assert errors == []
        assert len(window._results) == 3
        if not correction_enabled:
            # Without correction or a temporal filter the project offers no
            # corrected view, so loading starts no correction.
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.005)
            assert not entered.is_set()
            assert window._corrected_worker is None
            assert window.isEnabled()
            assert not window._busy.is_active()
            return
        _process_until(app, entered.is_set)
        assert window._subset_dialog_corrected_cache is None
        assert window._corrected_worker is not None
        assert window._corrected_worker.isRunning()
        assert window.isEnabled()
        assert not window._busy.is_active()
        QTimer.singleShot(0, lambda: ticks.append(True))
        _process_until(app, lambda: bool(ticks))
        assert window._corrected_worker.isRunning()
    finally:
        release.set()
        _drain_corrected_worker(window, app)
    cache = window._subset_dialog_corrected_cache
    assert cache is not None
    assert cache[0] == window._corrected_dialog_cache_key(window._results)
    assert len(cache[1]) == len(window._results)
    assert all(result.backend.endswith("+corrected") for result in cache[1])


def test_loading_replacement_project_discards_running_correction(
        main_window, app, monkeypatch, tmp_path):
    """Replacing a project queues its correction without waiting for old work."""
    import src.core.correction as correction

    window = main_window
    old = _results()
    window._results = old
    window._current_result = old[-1]
    preset = window._project_preset_dict()
    # The replacement offers a corrected view, so its correction is queued.
    preset["correction_enabled"] = True
    replacement = _results()
    for result in replacement:
        result.displacements += 20.0
    path = ProjectFile.save(
        str(tmp_path / "replacement.dicproj"),
        preset=preset, results=replacement,
    )
    loaded = ProjectFile.load(str(path))
    entered = threading.Event()
    release = threading.Event()
    original_apply = correction.apply_correction_to_result
    errors = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *_a, **_k: errors.append(text),
    )

    def paused_old_apply(result, *args, **kwargs):
        if result is old[0]:
            entered.set()
            assert release.wait(5.0), "test did not release old correction"
        return original_apply(result, *args, **kwargs)

    _reference_preparation(monkeypatch, correction=paused_old_apply)
    monkeypatch.setattr(
        window, "_loading_project_path", str(path), raising=False)
    try:
        window._prewarm_corrected_results_cache()
        _process_until(app, entered.is_set)
        old_worker = window._corrected_worker
        assert old_worker is not None
        generation = window._results_generation
        window._on_project_loaded(loaded)
        assert errors == []
        assert window._results_generation == generation + 1
        assert window._corrected_worker is old_worker
        assert old_worker.isRunning()
        pending = window._pending_corrected_worker_request
        # Since v1.11.1 the new correction may first wait for the raw display
        # values; once queued, it must target the replacement results.
        assert (pending is None
                or pending[1] == window._corrected_dialog_cache_key(window._results))
        assert window._subset_dialog_corrected_cache is None
        assert window.isEnabled()
        assert not window._busy.is_active()
    finally:
        release.set()
        _drain_corrected_worker(window, app)
    _process_until(
        app, lambda: window._subset_dialog_corrected_cache is not None)
    _drain_corrected_worker(window, app)
    cache_key, corrected = window._subset_dialog_corrected_cache
    assert cache_key == window._corrected_dialog_cache_key(window._results)
    for source, result in zip(replacement, corrected):
        np.testing.assert_allclose(result.displacements, source.displacements)
