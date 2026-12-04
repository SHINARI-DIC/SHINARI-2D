"""Every input control is usable again however an analysis ends.

A real analysis runs through the window on synthetic speckle, because the fault
this guards against lived in the order of two queued handlers: the settings were
restored while the running flag was still set, and nothing looked again once the
thread had really stopped.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox, QMessageBox,
)

from src.core import imaging
from src.gui.ui_profile import UiProfile
from src.i18n import tr

# These follow the results, so an analysis is meant to change them.
RESULT_DEPENDENT = {
    "_btn_export_subset_csv", "_btn_save_project", "_btn_save_project_inplace",
}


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


def _controls(window):
    return {
        name: value for name, value in vars(window).items()
        if isinstance(value, (QAbstractButton, QComboBox, QAbstractSpinBox, QAbstractSlider))
    }


def _own_state(window):
    return {name: not widget.testAttribute(Qt.WA_ForceDisabled)
            for name, widget in _controls(window).items()}


@pytest.fixture
def prepared(main_window, tmp_path, monkeypatch):
    for name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    noise = np.random.default_rng(5).normal(128.0, 40.0, (180, 220)).astype(np.float32)
    base = cv2.GaussianBlur(noise, (0, 0), 1.3)
    for index in range(6):
        cv2.imwrite(str(tmp_path / f"f{index:03d}.png"),
                    np.clip(np.roll(base, index, axis=1), 0, 255).astype(np.uint8))
    window = main_window
    window._load_media_path(tmp_path)
    _wait_for(lambda: window._loader is not None and not window._is_busy())
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._combo_method.setCurrentIndex(window._combo_method.findData("TplMatch"))
    window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData("icgn"))
    window._spin_subset.setValue(21)
    window._spin_step.setValue(40)
    window._spin_search.setValue(12)
    # A small run would choose the CPU anyway; fix it so the failed ending always
    # goes through the CPU engine that the test replaces.
    window._combo_gpu_execution.setCurrentIndex(window._combo_gpu_execution.findData("cpu"))
    return window


def _select(window, reference):
    window._chk_carryover.setChecked(reference == "carryover")
    window._chk_update_ref.setChecked(reference == "sequential")
    _pump(0.1)


def _finish(window):
    thread = window._thread
    _wait_for(lambda: (not window._analysis_in_progress
                       and (thread is None or not thread.isRunning())))
    _pump(0.2)


def _end_analysis(window, ending, monkeypatch):
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(
        lambda *args, **kwargs: errors.append(str(args[2])) or QMessageBox.StandardButton.Yes))
    if ending == "failed":
        # An error raised while the run starts ends it through the error path.
        def refuse(*args, **kwargs):
            raise RuntimeError("the device is busy")

        monkeypatch.setattr("src.gui.app_window.DICEngine", refuse)
    window._toggle_analysis()
    if ending == "stopped":
        window._toggle_analysis()
    _finish(window)
    if ending == "failed":
        # The user sees one translated explanation, not the raw exception text.
        assert len(errors) == 1 and "解析中にエラーが発生しました" in errors[0]
        assert "the device is busy" not in errors[0]
    else:
        assert errors == []
    if ending == "finished":
        assert window._active_results()


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
@pytest.mark.parametrize("reference", ["sequential", "carryover", "fixed"])
def test_controls_return_to_their_state_before_the_analysis(prepared, monkeypatch, ending, reference):
    window = prepared
    _select(window, reference)
    before = _own_state(window)
    _end_analysis(window, ending, monkeypatch)
    after = _own_state(window)
    turned_off = sorted(name for name, enabled in before.items()
                        if enabled and not after[name] and name not in RESULT_DEPENDENT)
    assert turned_off == []
    assert window._btn_run.isEnabled()


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_reference_choice_can_be_changed_after_the_analysis(prepared, monkeypatch, ending):
    window = prepared
    _select(window, "sequential")
    _end_analysis(window, ending, monkeypatch)
    window._tabs_panel.setCurrentIndex(window._tabs_panel.indexOf(
        next(window._tabs_panel.widget(i) for i in range(window._tabs_panel.count())
             if window._tabs_panel.widget(i).isAncestorOf(window._chk_carryover))))
    _pump(0.1)
    for box in (window._chk_update_ref, window._chk_carryover, window._chk_global_motion):
        assert box.isEnabled()
    box = window._chk_carryover
    QTest.mouseClick(box, Qt.LeftButton, pos=QPoint(8, box.height() // 2))
    _pump(0.1)
    assert window._chk_carryover.isChecked()
    assert not window._chk_update_ref.isChecked()


def test_settings_stay_locked_while_the_analysis_runs(prepared, monkeypatch):
    """The fix must not unlock anything early."""
    window = prepared
    _select(window, "sequential")
    original = window._update_method_dependent_visibility
    seen = []

    def recording():
        original()
        if window._analysis_in_progress:
            seen.append(window._chk_carryover.isEnabled())

    monkeypatch.setattr(window, "_update_method_dependent_visibility", recording)
    window._toggle_analysis()
    assert not window._chk_update_ref.isEnabled()
    assert not window._chk_carryover.isEnabled()
    window._update_method_dependent_visibility()
    _finish(window)
    assert seen and not any(seen)


class _ImagingStandIn:
    """Takes the place of the image processing thread; the test delivers its result."""

    def __init__(self, *_args, **_kwargs):
        signal = SimpleNamespace(connect=lambda *_a, **_k: None)
        self.progress = self.status = self.finished_result = self.finished = signal

    def start(self):
        pass

    def stop(self):
        pass

    def isRunning(self):
        return False

    def wait(self, *_args):
        return True

    def deleteLater(self):
        pass


def _start_image_processing(window, monkeypatch):
    monkeypatch.setattr("src.gui.app_window.ImagingThread", _ImagingStandIn)
    window._start_imaging_stage()
    assert window._btn_run.text() == tr("解析停止")


def _deliver(window, result):
    window._on_imaging_finished(result)
    window._on_imaging_thread_finished()


def _assert_locked_for_image_processing(window):
    # This is what an analysis would read, and nothing may unlock it early.
    window._update_method_dependent_visibility()
    for control in (window._spin_subset, window._spin_frame_start, window._chk_update_ref,
                    window._chk_carryover, window._chk_global_motion,
                    window._imaging_panel._btn_preset_load):
        assert not control.isEnabled()
    assert not window._lbl_run_lock.isHidden()
    assert window._lbl_run_lock.text() == tr("解析中は解析条件を変更できません")


def _refuse_settings(*_args, **_kwargs):
    raise ValueError("synthetic refusal")


def test_invalid_settings_leave_existing_input_and_results_before_imaging(prepared, monkeypatch):
    window = prepared
    loader = window._loader
    results = window._results
    monkeypatch.setattr(window._imaging_panel, "stage_enabled", lambda: True)
    monkeypatch.setattr(window, "_progressive_reference_conflict", lambda: "incompatible settings")
    monkeypatch.setattr(window, "_start_imaging_stage", lambda: pytest.fail("invalid settings started preprocessing"))
    warning = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warning.append(args[2]))
    window._toggle_analysis()
    assert warning == ["incompatible settings"]
    assert window._loader is loader and window._results is results


@pytest.mark.parametrize(
    "path", ["no_result", "cancelled", "failed", "switch_failed", "settings_refused"])
def test_controls_return_when_image_processing_leads_to_no_analysis(prepared, monkeypatch, path):
    window = prepared
    _select(window, "sequential")
    before = _own_state(window)
    _start_image_processing(window, monkeypatch)
    _assert_locked_for_image_processing(window)

    if path == "switch_failed":
        monkeypatch.setattr(window, "_switch_source_to_processed", lambda *a, **k: False)
    elif path == "settings_refused":
        monkeypatch.setattr(window, "_switch_source_to_processed", lambda *a, **k: True)
        monkeypatch.setattr(window, "_build_current_params", _refuse_settings)
    _deliver(window, {
        "no_result": None,
        "cancelled": imaging.ImagingResult(ok=False, cancelled=True),
        "failed": imaging.ImagingResult(ok=False, message="synthetic failure"),
        "switch_failed": imaging.ImagingResult(ok=True, out_dir=Path("processed")),
        "settings_refused": imaging.ImagingResult(ok=True, out_dir=Path("processed")),
    }[path])

    assert not window._analysis_in_progress
    assert window._btn_run.text() == tr("解析開始")
    assert window._btn_run.isEnabled()
    assert window._imaging_panel._btn_preset_load.isEnabled()
    assert window._lbl_run_lock.isHidden()
    assert _own_state(window) == before


def test_the_analysis_that_follows_image_processing_keeps_the_lock(prepared, monkeypatch):
    window = prepared
    _select(window, "sequential")
    _start_image_processing(window, monkeypatch)
    monkeypatch.setattr(window, "_switch_source_to_processed", lambda *a, **k: True)

    _deliver(window, imaging.ImagingResult(ok=True, out_dir=Path("processed")))

    assert window._analysis_in_progress
    assert window._btn_run.text() == tr("解析停止")
    assert not window._spin_subset.isEnabled()
    assert not window._imaging_panel._btn_preset_load.isEnabled()
    _finish(window)
    assert window._spin_subset.isEnabled()
    assert window._imaging_panel._btn_preset_load.isEnabled()
    assert window._lbl_run_lock.isHidden()


def test_a_reference_preview_does_not_lock_the_reference_choice(prepared):
    """No recalculation follows a preview, so a lock here would never be lifted."""
    window = prepared
    _select(window, "sequential")
    window._imaging_purpose = "reference_preview"
    window._update_method_dependent_visibility()
    window._imaging_purpose = None
    assert window._chk_update_ref.isEnabled()
    assert window._chk_carryover.isEnabled()
