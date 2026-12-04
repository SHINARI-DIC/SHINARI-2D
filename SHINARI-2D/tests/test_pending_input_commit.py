"""A number typed into a field without Enter counts when the user saves or starts.

The fields whose edits rebuild something take a value only when it is
committed (keyboard tracking off), so Ctrl+S right after typing used the
earlier value while the field showed the new one.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QMessageBox,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
)

from src.core.dic_engine import DICResult


def _show_field(window, spin) -> None:
    """Show the window and the tab holding ``spin``, then focus it."""
    window.show()
    window.activateWindow()
    child = spin
    parent = spin.parentWidget()
    while parent is not None:
        if isinstance(parent, QStackedWidget):
            tabs = parent.parentWidget()
            if isinstance(tabs, QTabWidget):
                tabs.setCurrentWidget(child)
            else:
                parent.setCurrentWidget(child)
        child, parent = parent, parent.parentWidget()
    QTest.qWait(10)
    spin.setFocus(Qt.OtherFocusReason)
    QTest.qWait(5)
    assert QApplication.focusWidget() in (spin, spin.lineEdit())


def _type(window, spin, text: str) -> None:
    _show_field(window, spin)
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    # Still typed only: the field has not taken the value in.
    assert line.text().startswith(text)


def _quiet_boxes(monkeypatch) -> list:
    shown = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QMessageBox, name,
            lambda *args, _name=name, **_kwargs: shown.append(_name))
    return shown


def test_ctrl_s_saves_the_typed_value(main_window, monkeypatch, tmp_path):
    w = main_window
    target = tmp_path / "typed.json"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(target), ""))
    panel = w._progressive_subset_panel
    _type(w, w._spin_subset, "40")
    assert w._spin_subset.value() == 21
    w._save_preset()
    saved = json.loads(target.read_text(encoding="utf-8"))
    # The even size moved to the next odd one, as with the arrow buttons,
    # and the start size of the progressive analysis followed it.
    assert saved["subset_size"] == 41
    assert w._spin_subset.value() == 41
    assert w._spin_subset.lineEdit().text() == "41"
    assert panel.start_subset_spin.value() >= 43


def test_the_strain_window_is_taken_in_before_saving(main_window, monkeypatch, tmp_path):
    w = main_window
    target = tmp_path / "window.json"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(target), ""))
    _type(w, w._spin_strain_window, "4")
    w._save_preset()
    assert json.loads(target.read_text(encoding="utf-8"))["strain_window"] == 5
    assert w._spin_strain_window.value() == 5


def test_other_entries_take_the_value_in(main_window, monkeypatch):
    w = main_window
    shown = _quiet_boxes(monkeypatch)
    monkeypatch.setattr(w, "_guard_can_save", lambda: False)
    monkeypatch.setattr(w, "_save_project_to", lambda path: shown.append(path))
    w._current_project_path = "bound.dicproj"
    entries = (
        w._save_project_inplace,     # stops at the save check
        w._export_subset_csv,        # no results to export
        w._toggle_analysis,          # no input to analyze
        w._toggle_practical_opt,     # no input to optimize
    )
    for typed, entry in zip(("23", "25", "27", "29"), entries):
        _type(w, w._spin_subset, typed)
        entry()
        assert w._spin_subset.value() == int(typed), entry.__name__
    assert "bound.dicproj" not in shown
    w._current_project_path = None


def _write_sequence(folder: Path) -> None:
    folder.mkdir()
    for index in range(4):
        image = np.full((24, 32), 10 + index, dtype=np.uint8)
        assert cv2.imwrite(str(folder / f"frame{index}.png"), image)


def _install_results(window) -> DICResult:
    grid_x, grid_y = np.meshgrid(np.array([8.0, 16.0]), np.array([8.0, 16.0]))
    shape = grid_x.shape
    result = DICResult(
        displacements=np.zeros(shape + (2,), dtype=np.float32),
        correlation=np.ones(shape, dtype=np.float32),
        exx=np.zeros(shape, dtype=np.float32),
        eyy=np.zeros(shape, dtype=np.float32),
        exy=np.zeros(shape, dtype=np.float32),
        grid_x=grid_x, grid_y=grid_y, backend="test",
    )
    window._thread = None
    window._results = [result]
    window._current_result = result
    window._results_generation = 10
    window._saved_results_generation = None
    window._saved_project_fingerprint = None
    return result


def test_a_typed_range_asks_once_and_no_keeps_the_save(main_window, monkeypatch, tmp_path):
    w = main_window
    source = tmp_path / "frames"
    _write_sequence(source)
    w._load_media_path(source)
    result = _install_results(w)
    w._current_project_path = str(tmp_path / "existing.dicproj")
    asked = []

    def _answer():
        asked.append(True)
        return False

    monkeypatch.setattr(w, "_confirm_replace_results", _answer)
    saved = []
    monkeypatch.setattr(w, "_save_project_to", saved.append)
    _type(w, w._spin_frame_step, "2")
    w._save_project_inplace()
    # The typed step was taken in, the user kept the results, and the save went on.
    assert asked == [True]
    assert w._spin_frame_step.value() == 1
    assert w._loader.step == 1
    assert w._active_results() == [result]
    assert saved == [str(tmp_path / "existing.dicproj")]


def test_a_field_of_another_window_is_left_alone(main_window):
    w = main_window
    dialog = QDialog(w)
    spin = QSpinBox(dialog)
    spin.setRange(0, 99)
    spin.setValue(5)
    spin.setKeyboardTracking(False)
    QVBoxLayout(dialog).addWidget(spin)
    dialog.show()
    dialog.activateWindow()
    QTest.qWait(10)
    spin.setFocus(Qt.OtherFocusReason)
    QTest.qWait(5)
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, "42")
    w._commit_pending_input()
    assert spin.value() == 5
    dialog.close()
