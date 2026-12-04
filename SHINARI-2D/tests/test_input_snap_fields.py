"""Typed values move to accepted values in the main window's fields.

Each case types into the real field (select all, keys, Enter), as a user
does, then saves a preset and loads it back: the saved value is the corrected
one and loading it brings the same value back without a load failure.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import DICResult
from src.gui.ui_profile import UiProfile


def _type(spin, text: str) -> int:
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    spin.interpretText()
    return spin.value()


class _Boxes:
    """Record message boxes instead of showing them."""

    def __init__(self, monkeypatch, answer=QMessageBox.Yes):
        self.rows: list[tuple[str, str, str]] = []

        def _box(kind):
            def _show(*args, **_kwargs):
                self.rows.append((kind, str(args[1]) if len(args) > 1 else "",
                                  str(args[2]) if len(args) > 2 else ""))
                return QMessageBox.Ok
            return _show

        def _question(*args, **_kwargs):
            self.rows.append(("question", str(args[1]), str(args[2])))
            return answer

        for kind in ("critical", "warning", "information"):
            monkeypatch.setattr(QMessageBox, kind, _box(kind))
        monkeypatch.setattr(QMessageBox, "question", _question)

    def kinds(self, kind: str) -> list:
        return [row for row in self.rows if row[0] == kind]


def _round_trip(window, tmp_path, monkeypatch, boxes) -> dict:
    path = tmp_path / "preset.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window._save_preset()
    saved = json.loads(path.read_text(encoding="utf-8"))
    window._load_preset()
    assert not boxes.kinds("critical"), boxes.rows
    assert str(path) in window.statusBar().currentMessage()
    return saved


def _research(window, progressive: bool = False) -> None:
    window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    if progressive:
        window._progressive_subset_panel.enabled_checkbox.setChecked(True)


def test_even_subset_becomes_odd_in_field_preset_and_parameters(
        main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    assert _type(w._spin_subset, "20") == 21
    assert w._spin_subset.lineEdit().text() == "21"
    assert w._preset_dict()["subset_size"] == 21
    # The analysis snapshot is a copy of this preset taken at the run start.
    assert w._build_current_params().subset_size == 21
    w._spin_subset.setValue(41)
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["subset_size"] == 41
    assert w._spin_subset.value() == 41
    w._spin_subset.setValue(20)
    assert w._spin_subset.value() == 21


@pytest.mark.parametrize("typed, expected", [("34", 35), ("15", 23)])
def test_progressive_start_size_moves_above_the_subset(
        main_window, tmp_path, monkeypatch, typed, expected):
    w = main_window
    boxes = _Boxes(monkeypatch)
    _research(w, progressive=True)
    panel = w._progressive_subset_panel
    assert w._spin_subset.value() == 21
    assert _type(panel.start_subset_spin, typed) == expected
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["progressive_subset"]["start_subset_size"] == expected
    assert panel.start_subset_spin.value() == expected
    assert panel.enabled_checkbox.isChecked()


def test_raising_the_subset_pushes_the_progressive_start_size(main_window):
    w = main_window
    _research(w, progressive=True)
    panel = w._progressive_subset_panel
    assert panel.start_subset_spin.value() == 33
    assert _type(w._spin_subset, "40") == 41
    assert panel.start_subset_spin.value() == 43
    assert panel.configuration().subset_sequence(41)[0] == 43


def test_odd_size_step_becomes_even(main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    _research(w, progressive=True)
    panel = w._progressive_subset_panel
    assert _type(panel.subset_step_spin, "3") == 4
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["progressive_subset"]["subset_step"] == 4
    assert panel.subset_step_spin.value() == 4


def test_radii_stay_increasing(main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    _research(w, progressive=True)
    radii = w._progressive_subset_panel.radius_spins
    assert _type(radii[2], "6") == 9
    assert [spin.value() for spin in radii] == [4, 8, 9]
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["progressive_subset"]["refine_search_radii"] == [4, 8, 9]
    assert [spin.value() for spin in radii] == [4, 8, 9]
    assert _type(radii[0], "10") == 10
    assert [spin.value() for spin in radii] == [10, 11, 12]


def test_mudic_control_points_stay_above_the_degree(
        main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    _research(w)
    w._combo_method.setCurrentIndex(w._combo_method.findData("muDIC"))
    assert w._spin_bspline.value() == 3
    assert _type(w._spin_n_elx, "3") == 4
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["n_elements_x"] == 4 and saved["b_spline_order"] == 3
    assert w._spin_n_elx.value() == 4
    w._spin_bspline.setValue(8)
    assert w._spin_n_elx.value() >= 9 and w._spin_n_ely.value() >= 9
    w._build_current_params()


def test_saved_degree_is_applied_before_the_control_points(main_window):
    w = main_window
    w._spin_bspline.setValue(8)
    preset = w._preset_dict()
    preset.update(n_elements_x=4, n_elements_y=5, b_spline_order=2)
    assert w._apply_preset(preset)
    assert (w._spin_n_elx.value(), w._spin_n_ely.value(),
            w._spin_bspline.value()) == (4, 5, 2)


def test_hampel_and_median_arrows_keep_odd_windows(main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    # The window fields accept typing while their filter is on.
    w._chk_tf_hampel.setChecked(True)
    w._chk_tf_median.setChecked(True)
    for spin, start in ((w._spin_tf_hampel_w, 7), (w._spin_tf_median_w, 5)):
        assert spin.isEnabled()
        assert spin.value() == start
        spin.stepBy(1)
        assert spin.value() == start + 2
        assert _type(spin, "8") == 9
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert saved["tf_hampel_window"] == 9 and saved["tf_median_window"] == 9


def test_frame_range_end_stays_after_the_start(main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    start, end = w._spin_frame_start, w._spin_frame_end
    assert _type(end, "5") == 5
    assert _type(start, "10") == 10
    assert end.value() == 11
    assert _type(end, "3") == 11
    assert _type(end, "0") == 11
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert (saved["frame_start"], saved["frame_end"]) == (10, 11)
    assert (start.value(), end.value()) == (10, 11)
    end.setValue(-1)
    assert _type(start, "20") == 20
    assert end.value() == -1


def test_reference_range_end_stays_after_the_start(main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    w._chk_ref_avg.setChecked(True)
    start, end = w._spin_ref_start, w._spin_ref_end
    assert _type(start, "10") == 10
    # An untouched default still follows the start.
    assert end.value() == 20
    assert _type(end, "5") == 11
    assert _type(start, "15") == 15
    assert end.value() == 16
    saved = _round_trip(w, tmp_path, monkeypatch, boxes)
    assert (saved["ref_start"], saved["ref_end"]) == (15, 16)
    assert (start.value(), end.value()) == (15, 16)
    end.setValue(-1)
    assert _type(start, "30") == 30
    assert end.value() == -1


def _frames(folder: Path, count: int = 6) -> Path:
    folder.mkdir()
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    for index in range(count):
        assert cv2.imwrite(str(folder / f"frame{index:02d}.png"),
                           np.roll(base, index, axis=1))
    return folder


def _result() -> DICResult:
    grid_x, grid_y = np.meshgrid(np.array([16.0, 32.0]), np.array([16.0, 32.0]))
    zero = np.zeros(grid_x.shape, dtype=np.float32)
    return DICResult(
        displacements=np.zeros(grid_x.shape + (2,), dtype=np.float32),
        correlation=np.ones(grid_x.shape, dtype=np.float32),
        exx=zero.copy(), eyy=zero.copy(), exy=zero.copy(),
        grid_x=grid_x, grid_y=grid_y, backend="test",
    )


def test_typed_end_rebuilds_the_input_once_with_unsaved_results(
        main_window, tmp_path, monkeypatch):
    w = main_window
    w._load_media_path(_frames(tmp_path / "frames"))
    QTest.qWait(50)
    assert w._loader is not None and w._loader.total_frames() == 6
    w.show()
    QTest.qWait(50)
    boxes = _Boxes(monkeypatch, answer=QMessageBox.Yes)
    result = _result()
    w._thread = None
    w._results = [result]
    w._current_result = result
    w._results_generation = 10
    w._saved_results_generation = None
    w._saved_project_fingerprint = None
    builds = []
    original = w._build_loader_from_inputs

    def _counting(*args, **kwargs):
        builds.append(w._spin_frame_end.value())
        return original(*args, **kwargs)

    monkeypatch.setattr(w, "_build_loader_from_inputs", _counting)
    end = w._spin_frame_end
    line = end.lineEdit()
    end.setFocus()
    line.selectAll()
    for key in "300":
        QTest.keyClick(line, key)
        QTest.qWait(5)
        assert not boxes.kinds("question")
        assert builds == []
    QTest.keyClick(line, Qt.Key_Return)
    QTest.qWait(5)
    assert len(boxes.kinds("question")) == 1
    assert builds == [300]
    assert end.value() == 300


@pytest.mark.parametrize("answer", [QMessageBox.No, QMessageBox.Yes])
def test_arrow_after_a_typed_end_asks_once(
        main_window, tmp_path, monkeypatch, answer):
    w = main_window
    w._load_media_path(_frames(tmp_path / "frames"))
    QTest.qWait(50)
    assert w._loader is not None and w._loader.total_frames() == 6
    w.show()
    QTest.qWait(50)
    boxes = _Boxes(monkeypatch, answer=answer)
    result = _result()
    w._thread = None
    w._results = [result]
    w._current_result = result
    w._results_generation = 10
    w._saved_results_generation = None
    w._saved_project_fingerprint = None
    builds = []
    original = w._build_loader_from_inputs

    def _counting(*args, **kwargs):
        builds.append(w._spin_frame_end.value())
        return original(*args, **kwargs)

    monkeypatch.setattr(w, "_build_loader_from_inputs", _counting)
    end = w._spin_frame_end
    line = end.lineEdit()
    end.setFocus()
    line.selectAll()
    QTest.keyClick(line, "3")
    QTest.qWait(5)
    assert builds == []
    # Up without Enter: the typed 3 is taken in and stepped to 4 at once.
    QTest.keyClick(end, Qt.Key_Up)
    QTest.qWait(5)
    assert len(boxes.kinds("question")) == 1
    assert builds == [4]
    if answer == QMessageBox.No:
        assert end.value() == -1
        assert w._results == [result]
    else:
        assert end.value() == 4


def _series(count: int = 5) -> list:
    grid_x, grid_y = np.meshgrid(np.arange(2, dtype=np.float64),
                                 np.arange(2, dtype=np.float64))
    out = []
    for index in range(count):
        field = np.full((2, 2), float(index), dtype=np.float64)
        out.append(DICResult(
            displacements=np.stack((field, 2.0 * field), axis=-1),
            correlation=np.full((2, 2), 0.8),
            exx=field * 0.01, eyy=field * 0.02, exy=np.zeros((2, 2)),
            grid_x=grid_x, grid_y=grid_y,
        ))
    return out


def test_graph_filter_windows_keep_the_typed_digits(main_window, monkeypatch):
    # The graph's filter popup sends each edit to the main window, which
    # sends the settings back to the popup while the user is still typing.
    w = main_window
    boxes = _Boxes(monkeypatch)
    raw = _series()
    w._thread = None
    w._results = raw
    w._result_strain_measure_value = "engineering"
    w._viewport.set_subset_picking_enabled(True, raw[0].grid_x, raw[0].grid_y)
    monkeypatch.setattr(w, "_update_display", lambda: None)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "u")
    monkeypatch.setattr(w, "_apply_measure_to_results_for_dialog", lambda r: r)
    w._on_subset_right_clicked(0, 0)
    dialog = w._subset_ts_dialog
    assert dialog is not None
    dialog._btn_timeseries_filter.click()
    QTest.qWait(5)
    popup = dialog._filter_dialog
    assert popup is not None and popup.isVisible()
    echoes = []
    real_set = popup.set_parameters

    def _counting(params):
        echoes.append(params)
        real_set(params)

    monkeypatch.setattr(popup, "set_parameters", _counting)
    popup._chk_hampel.setChecked(True)
    popup._chk_median.setChecked(True)
    for spin, main_spin, typed in (
            (popup._spin_hampel_window, w._spin_tf_hampel_w, "45"),
            (popup._spin_median_window, w._spin_tf_median_w, "67")):
        echoes.clear()
        spin.setFocus()
        line = spin.lineEdit()
        line.selectAll()
        for key in typed:
            QTest.keyClick(line, key)
        # The edit went round the main window and back.
        assert echoes
        assert spin.value() == int(typed)
        assert main_spin.value() == int(typed)
        # Leave the field without Enter (test_dialog_enter_key covers Enter).
        spin.interpretText()
        assert spin.value() == int(typed)
    params = popup.parameters()
    assert params.hampel_window == 45 and params.median_window == 67
    assert boxes.rows == []
    dialog.close()
