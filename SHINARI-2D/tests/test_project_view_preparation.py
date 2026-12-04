"""Opening restores saved results; optional view preparation never gates it.

Real saved projects exercise the archive reader, UI restore and numerical worker.
A controlled preparation barrier proves that the raw view and menus are usable
before derived arrays finish, then the exact completed arrays are compared with
the direct numerical functions.
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from src.gui.app_window import _ProjectLoadRequest
from src.gui.display_cache_ui import component
from src.gui.display_preparation import (
    DISPLAY_COMPONENTS, DisplayPreparationCancelled, DisplayPreparationService,
)


def _result(offset=0.0):
    y, x = np.indices((6, 7), dtype=np.float64)
    x, y = x * 10 + 20, y * 10 + 20
    u, v = .02 * x + .002 * y + offset, -.01 * y
    u[3, 3] += 8
    return DICResult(
        displacements=np.stack((u, v), -1), correlation=x * 0 + .95,
        exx=x * 0 + .02, eyy=y * 0 - .01, exy=x * 0 + .001,
        grid_x=x + u, grid_y=y + v, backend="test",
    )


@pytest.mark.parametrize("disabled_before", [False, True])
def test_project_controls_restore_explicit_state_after_inherited_parent_lock(
        main_window, disabled_before):
    w = main_window
    central, menu = w.centralWidget(), w.menuBar()
    action = QAction("Preparation lock test", w)
    shortcut = QShortcut(QKeySequence("Ctrl+Alt+F12"), w)
    central.setEnabled(True)
    for control in (menu, action, shortcut):
        control.setEnabled(not disabled_before)
    request = _ProjectLoadRequest(object(), "parent-lock.dicproj", preparing=True)
    w._project_load_request = request
    events = []
    w.project_load_finished.connect(lambda *args: events.append(args))
    try:
        # Another tab's save may disable the shared parent before this
        # project's preparation begins. That inherited state is temporary.
        w.setEnabled(False)
        assert not central.isEnabled() and not menu.isEnabled()
        assert not central.testAttribute(Qt.WA_ForceDisabled)
        assert menu.testAttribute(Qt.WA_ForceDisabled) == disabled_before

        w._lock_project_view_controls(request)
        w.setEnabled(True)
        assert all(not control.isEnabled()
                   for control in (central, menu, action, shortcut))

        w._finish_project_load(request, True)
        assert central.isEnabled()
        assert all(control.isEnabled() == (not disabled_before)
                   for control in (menu, action, shortcut))
        assert events == [(request.token, request.normalized_path, True)]
        assert request.settled and not request.locked_controls
    finally:
        w.setEnabled(True)
        w._finish_project_load(request, False)
        w._project_load_request = None


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("parent_locked", [False, True])
def test_project_load_restores_real_menus_and_disabled_actions(
        main_window, app, success, parent_locked):
    w = main_window
    bar = w.menuBar()
    top_actions = bar.actions()
    assert len(top_actions) == 3
    # Keep deliberately unavailable items unavailable, including a submenu.
    settings_submenus = [action for action in top_actions[1].menu().actions()
                         if action.menu() is not None]
    settings_submenus[-1].menu().setEnabled(False)
    top_actions[0].menu().actions()[0].setEnabled(False)
    before = [(action, action.isEnabled()) for action in w.findChildren(QAction)]
    request = _ProjectLoadRequest(object(), "menu-restore.dicproj", preparing=True)
    w._project_load_request = request
    try:
        w.setEnabled(not parent_locked)
        w._lock_project_view_controls(request)
        w.setEnabled(True)
        assert not bar.isEnabled()
        assert all(not action.isEnabled() for action in top_actions)

        w._finish_project_load(request, success)
        assert bar.isEnabled()
        assert [(action.text(), action.isEnabled()) for action, _ in before] == [
            (action.text(), enabled) for action, enabled in before]
        w.show()
        app.processEvents()
        for action in top_actions:
            menu = action.menu()
            try:
                QTest.mouseClick(bar, Qt.LeftButton,
                                 pos=bar.actionGeometry(action).center())
                assert menu.isVisible(), action.text()
            finally:
                menu.close()
        assert settings_submenus[0].isEnabled()
    finally:
        w.setEnabled(True)
        w._finish_project_load(request, False)
        w._project_load_request = None


def _until(predicate, seconds=25):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate()


def _bytes_equal(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _saved_project(window, root, *, correction_enabled=True, offset=0.0, field="exx"):
    """A saved project; ``field`` is the field its view draws when opened.

    Derived fields (e1, ...) have their components prepared for the whole
    series after opening; stored fields (exx, ...) have none prepared.
    """
    root.mkdir(exist_ok=True)
    source = root / "frames"
    source.mkdir()
    for index in range(4):
        frame = np.full((120, 140), 20 + index, np.uint8)
        assert cv2.imwrite(str(source / f"frame{index}.png"), frame)
    preset = window._preset_dict()
    preset.update(step_size=10, subset_size=9, strain_measure="engineering",
                  analysis_strain_measure="engineering", strain_window=1,
                  displacement_smoothing_sigma=0.0, disp_reg_lambda=0.0,
                  disp_reg_enabled=False, correction_enabled=correction_enabled,
                  overlay_field=field)
    original = [_result(offset + .1 * index) for index in range(3)]
    path = ProjectFile.save(
        str(root / "ready.dicproj"), preset=preset, results=original,
        source_path=str(source), source_mode="images",
        reference_frame=np.full((120, 140), 20, np.uint8))
    return path, original


def _observe_open(window, monkeypatch, path):
    events, errors = [], []
    token = object()
    window.project_load_finished.connect(lambda *args: events.append(args))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    assert window._load_project_path(str(path), completion_token=token)
    assert events == [] and window._busy._active
    return token, events, errors


def _assert_open(window, path, token, events, errors):
    _until(lambda: bool(events) and window._io_thread is None)
    assert events == [(token, os.path.normcase(os.path.abspath(path)), True)]
    assert not errors and not window._busy._active
    assert window._project_load_request is None
    assert window.centralWidget().isEnabled() and window.menuBar().isEnabled()
    assert window._slider_frame.isEnabled() and window._combo_display_mode.isEnabled()
    assert all(action.isEnabled() for action in window.menuBar().actions())


def _withhold_preparation(monkeypatch):
    """Hold only background numerical work; GUI I/O and playback remain real."""
    started, release = threading.Event(), threading.Event()
    operations = []
    prepare = DisplayPreparationService.prepare

    def held(service, *args, **kwargs):
        operations.append(kwargs.get("operation", "identity"))
        started.set()
        while not release.wait(.01):
            cancelled = kwargs.get("is_cancelled")
            if cancelled is not None and cancelled():
                raise DisplayPreparationCancelled("test preparation retired")
        return prepare(service, *args, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", held)
    return started, release, operations


def _select_mode(window, mode):
    index = window._combo_display_mode.findData(mode)
    assert index >= 0, mode
    window._combo_display_mode.setCurrentIndex(index)


@pytest.mark.parametrize("correction_enabled", [True, False])
def test_saved_project_opens_before_view_preparation_and_keeps_exact_results(
        main_window, monkeypatch, tmp_path, correction_enabled):
    w = main_window
    # The view draws a derived field, so its components are prepared after opening.
    path, original = _saved_project(w, tmp_path, correction_enabled=correction_enabled,
                                    field="e1")
    started, release, operations = _withhold_preparation(monkeypatch)
    token, events, errors = _observe_open(w, monkeypatch, path)
    try:
        _assert_open(w, path, token, events, errors)
        _until(started.is_set)
        assert not release.is_set()
        assert w._subset_dialog_corrected_cache is None
        assert any(getattr(r, "_prepared_display_components", None) is None
                   for r in w._results)

        # Move the actual slider while every derived-array request is held.
        # Its last frame must arrive, rather than merely moving the thumb.
        _select_mode(w, "heatmap_raw")
        for value in (3, 1, 2, 3):
            w._slider_frame.setValue(value)
        _until(lambda: w._current_result is w._results[-1])
        assert w._presented_frame_index == 3
        assert not w._viewport.preparation_message()
        assert not w._busy._active

        if correction_enabled:
            _select_mode(w, "heatmap_corrected")
            _until(lambda: bool(w._viewport.preparation_message()))
            assert not w._viewport._preparation_progress.isHidden()
            assert not w._busy._active
            assert w.centralWidget().isEnabled() and w.menuBar().isEnabled()
            for mode in ("heatmap_raw", "subset_after"):
                _select_mode(w, mode)
                # The view itself waits for nothing, but correction is on and
                # its series is still held: the notice stays with its count.
                _until(lambda: w._pending_playback_display is None)
                assert w._viewport.preparation_message()
                assert w._series_notice_progress()[0] == "correction"
                assert not w._viewport._preparation_progress.isHidden()
                assert w._current_result is w._results[-1]
            _select_mode(w, "heatmap_raw")
    finally:
        release.set()

    _until(lambda: all(getattr(r, "_prepared_display_components", None) is not None
                       for r in w._results))
    if correction_enabled:
        _until(lambda: w._subset_dialog_corrected_cache is not None)
        corrected = w._subset_dialog_corrected_cache[1]
        assert len(corrected) == len(original) and "correction" in operations
    else:
        w._prewarm_corrected_results_cache()
        QTest.qWait(350)
        assert w._subset_dialog_corrected_cache is None
        assert "correction" not in operations
        corrected = [None] * len(original)
    _until(lambda: w._corrected_worker is None and w._strain_cache_worker is None
           and not w._display_components_workers)
    assert events == [(token, os.path.normcase(os.path.abspath(path)), True)]
    assert not errors and not w._busy._active
    # One child per used lane (the warmed service), and no lane restarted.
    service_stats = w._display_preparation_service.statistics
    assert 1 <= service_stats["child_starts"] <= w._display_preparation_service.lane_count
    assert all(lane["child_starts"] <= 1 for lane in service_stats["lanes"])
    params = dataclasses.replace(w._correction_params(), enabled=True)
    for raw, changed, expected_raw in zip(w._results, corrected, original):
        if correction_enabled:
            expected_corrected = apply_correction_to_result(
                expected_raw, params, w._render_step_size(),
                displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
                strain_window=w._spin_strain_window.value(),
                disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure(),
            )
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(raw, name), getattr(expected_raw, name))
            if correction_enabled:
                _bytes_equal(component(changed, name), getattr(expected_corrected, name))


@pytest.mark.parametrize("background_state", ["preparing", "failed"])
def test_background_series_state_does_not_hold_or_fail_project_open(
        main_window, monkeypatch, tmp_path, background_state):
    w = main_window
    path, _original = _saved_project(w, tmp_path, correction_enabled=False)
    # Only the optional full-series background cache is controlled. Playback's
    # independent decoder still reads and presents the real source images.
    provider = SimpleNamespace(
        statistics={"disk_state": background_state, "disk_prepared": 1, "disk_total": 4},
        set_prefetch_enabled=lambda enabled: None,
        enable_full_cache=lambda root: None,
    )
    monkeypatch.setattr(w, "_background_provider", lambda: provider)
    token, events, errors = _observe_open(w, monkeypatch, path)
    _assert_open(w, path, token, events, errors)
    w._slider_frame.setValue(3)
    _until(lambda: w._current_result is w._results[-1])
    assert w._presented_frame_index == 3 and not w._busy._active
    assert provider.statistics["disk_state"] == background_state


@pytest.mark.parametrize("operation", ["identity", "correction"])
def test_failed_optional_numerical_preparation_keeps_open_project_successful(
        main_window, monkeypatch, tmp_path, operation):
    w = main_window
    # A derived field, so that both optional preparations run after opening.
    path, _original = _saved_project(w, tmp_path, field="e1")
    failures = []
    prepare = DisplayPreparationService.prepare

    def failed(service, *args, **kwargs):
        if kwargs.get("operation", "identity") == operation:
            failures.append(operation)
            raise RuntimeError("controlled optional cache failure")
        return prepare(service, *args, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", failed)
    token, events, errors = _observe_open(w, monkeypatch, path)
    _assert_open(w, path, token, events, errors)
    _until(lambda: bool(failures))
    _until(lambda: not w._display_components_workers and w._corrected_worker is None)
    assert events == [(token, os.path.normcase(os.path.abspath(path)), True)]
    assert not errors and not w._busy._active
    _select_mode(w, "heatmap_raw")
    w._slider_frame.setValue(3)
    _until(lambda: w._current_result is w._results[-1])
    assert w.centralWidget().isEnabled() and w.menuBar().isEnabled()


def test_project_replacement_retires_held_preparation_without_late_publication(
        main_window, monkeypatch, tmp_path):
    w = main_window
    first, _old = _saved_project(w, tmp_path / "first")
    second, expected = _saved_project(w, tmp_path / "second", offset=40)
    started, release, _operations = _withhold_preparation(monkeypatch)
    token, events, errors = _observe_open(w, monkeypatch, first)
    try:
        _assert_open(w, first, token, events, errors)
        _until(started.is_set)
        old_results = w._results
        generation = w._results_generation
        next_token = object()
        assert w._load_project_path(str(second), completion_token=next_token)
        _until(lambda: len(events) == 2 and w._io_thread is None)
        assert events[-1] == (next_token, os.path.normcase(os.path.abspath(second)), True)
        assert w._results_generation > generation
        assert w._results is not old_results
        assert w._subset_dialog_corrected_cache is None
        assert w.centralWidget().isEnabled() and not w._busy._active
    finally:
        release.set()
    _until(lambda: w._subset_dialog_corrected_cache is not None)
    assert w._subset_dialog_corrected_cache[0] == w._corrected_dialog_cache_key(w._results)
    params = dataclasses.replace(w._correction_params(), enabled=True)
    for actual, changed, reference in zip(
            w._results, w._subset_dialog_corrected_cache[1], expected):
        _bytes_equal(actual.displacements, reference.displacements)
        expected_corrected = apply_correction_to_result(
            reference, params, w._render_step_size(),
            displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
            strain_window=w._spin_strain_window.value(),
            disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure(),
        )
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(changed, name), getattr(expected_corrected, name))
    assert len(events) == 2 and not errors


def test_close_cancels_held_preparation_after_successful_open(
        main_window, monkeypatch, tmp_path):
    w = main_window
    path, _original = _saved_project(w, tmp_path)
    started, release, _operations = _withhold_preparation(monkeypatch)
    token, events, errors = _observe_open(w, monkeypatch, path)
    try:
        _assert_open(w, path, token, events, errors)
        _until(started.is_set)
        w._shell_force_close = True
        assert w.close()
        assert w._closing and w._io_thread is None
        assert events == [(token, os.path.normcase(os.path.abspath(path)), True)]
        assert not errors
    finally:
        release.set()
