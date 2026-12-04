"""Progressive analysis combined with a setting it cannot run with.

Both choices are valid, so neither is changed: the preset saves and loads as
shown, the panel gives the reason, and starting the analysis stops with a
message that names what to turn off. With muDIC, progressive analysis is an
unused setting and is saved OFF.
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
from src.core.progressive_dic import ProgressiveRadiusError
from src.gui import app_window as aw
from src.gui.batch_panel import progressive_conflict_message
from src.gui.ui_profile import UiProfile
from src.gui.user_errors import GENERAL, user_error_message
from src.i18n import tr

FIXED_REFERENCE = tr("段階的解析には固定参照が必要です。\n"
                     "［逐次参照更新］をOFFにしてください。")
GLOBAL_MOTION = tr("段階的解析は［大域動き補償］と併用できません。\n"
                   "［大域動き補償］か［段階的解析を使用］をOFFにしてください。")
ICGN_GRADIENT = tr("段階的解析のIC-GNでは、［ひずみ源:］に［IC-GN 勾配］を使えません。\n"
                   "［ひずみ源:］を［格子微分］にするか、［段階的解析を使用］をOFFにしてください。")
RADIUS_PANEL = tr("最大の局所探索半径を、［探索範囲:］以下にしてください。")


def _radius_message() -> str:
    return user_error_message(ProgressiveRadiusError("radius"), context=GENERAL)


def _select(combo, data) -> None:
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)


def _type(spin, text: str) -> int:
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    spin.interpretText()
    return spin.value()


def _setup(window, variant: str) -> None:
    if variant == "update_ref_icgn":
        _select(window._combo_subpixel, "icgn")
        if not window._chk_update_ref.isChecked():
            window._chk_update_ref.click()
    elif variant == "global_motion":
        if not window._chk_global_motion.isChecked():
            window._chk_global_motion.click()
    elif variant == "strain_icgn_affine":
        _select(window._combo_subpixel, "icgn")
        _select(window._combo_strain_source, "icgn_affine")
    elif variant == "radius":
        _type(window._spin_search, "10")


def _screen(window) -> dict:
    return {
        "subpixel": window._combo_subpixel.currentData(),
        "update_reference": window._update_reference_enabled(),
        "carryover": window._carryover_enabled(),
        "global_motion": window._global_motion_comp_enabled(),
        "strain_source": window._strain_source_value(),
        "search": window._spin_search.value(),
        "progressive": window._progressive_subset_panel.to_preset_value(),
    }


def _frames(folder: Path, count: int = 4) -> Path:
    folder.mkdir()
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    for index in range(count):
        assert cv2.imwrite(str(folder / f"f{index}.png"), np.roll(base, index, axis=1))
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


class _Boxes:
    def __init__(self, monkeypatch):
        self.rows: list[tuple[str, str, str]] = []

        def _box(kind):
            def _show(*args, **_kwargs):
                self.rows.append((kind, str(args[1]), str(args[2])))
                return QMessageBox.Ok
            return _show

        for kind in ("critical", "warning", "information"):
            monkeypatch.setattr(QMessageBox, kind, _box(kind))
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)

    def of(self, *kinds) -> list:
        return [row for row in self.rows if row[0] in kinds]


VARIANTS = {
    "update_ref_icgn": FIXED_REFERENCE,
    "global_motion": GLOBAL_MOTION,
    "strain_icgn_affine": ICGN_GRADIENT,
    "radius": None,
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_combination_saves_loads_and_is_named_at_start(
        main_window, tmp_path, monkeypatch, variant):
    w = main_window
    w._load_media_path(_frames(tmp_path / "frames"))
    QTest.qWait(50)
    assert w._loader is not None
    boxes = _Boxes(monkeypatch)
    path = tmp_path / "preset.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    panel = w._progressive_subset_panel
    panel.enabled_checkbox.click()
    _setup(w, variant)
    screen = _screen(w)
    assert screen["progressive"]["enabled"] is True

    w._save_preset()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["progressive_subset"]["enabled"] is True
    w._load_preset()
    assert not boxes.of("critical"), boxes.rows
    assert _screen(w) == screen

    if variant == "radius":
        assert panel.summary_label.text() == RADIUS_PANEL
        expected = _radius_message()
    else:
        prefix = tr("現在の解析条件では使用できません: {reason}").split("{")[0]
        assert panel.compatibility_label.text().startswith(prefix)
        expected = VARIANTS[variant]

    result = _result()
    w._results = [result]
    w._current_result = result
    generation = w._results_generation
    monkeypatch.setattr(aw, "AnalysisThread",
                        lambda *a, **k: pytest.fail("the analysis started"))
    boxes.rows.clear()
    w._btn_run.click()
    warnings = boxes.of("warning", "critical")
    assert [(row[1], row[2]) for row in warnings] == [(tr("解析設定エラー"), expected)]
    assert "ファイル" not in expected
    assert w._results == [result] and w._current_result is result
    assert w._results_generation == generation
    assert not w._analysis_in_progress


def test_mudic_saves_progressive_off_and_runs_without_it(
        main_window, tmp_path, monkeypatch):
    w = main_window
    boxes = _Boxes(monkeypatch)
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._progressive_subset_panel.enabled_checkbox.click()
    _select(w._combo_method, "muDIC")
    preset = w._preset_dict()
    assert preset["method"] == "muDIC"
    assert preset["progressive_subset"]["enabled"] is False
    # The checkbox keeps the choice for a later return to ZNCC.
    assert w._progressive_subset_panel.enabled_checkbox.isChecked()
    params = w._validated_analysis_params()
    assert params is not None and params.method == "muDIC"
    assert "progressive_subset" not in params.extra
    assert w._progressive_reference_conflict() == ""
    assert not boxes.of("warning", "critical")


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_batch_file_with_a_combination_is_refused_when_chosen(
        main_window, tmp_path, monkeypatch, variant):
    w = main_window
    boxes = _Boxes(monkeypatch)
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._progressive_subset_panel.enabled_checkbox.click()
    _setup(w, variant)
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(w._preset_dict()), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    panel = w._batch_panel
    previous = panel._override_preset
    panel._on_load_batch_preset()
    # Radii beyond the search range are named like the other combinations,
    # not as a file that cannot be read.
    expected = _radius_message() if variant == "radius" else VARIANTS[variant]
    warnings = boxes.of("warning", "critical")
    assert [(row[1], row[2]) for row in warnings] == [(tr("解析設定エラー"), expected)]
    assert panel._override_preset is previous


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_batch_with_the_main_settings_names_the_combination(
        main_window, tmp_path, monkeypatch, variant):
    w = main_window
    boxes = _Boxes(monkeypatch)
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._progressive_subset_panel.enabled_checkbox.click()
    _setup(w, variant)
    w._settings_from_bundled_sample = False
    panel = w._batch_panel
    panel._override_preset = None
    panel._toggle_batch()
    expected = _radius_message() if variant == "radius" else VARIANTS[variant]
    warnings = boxes.of("warning", "critical")
    assert [(row[1], row[2]) for row in warnings] == [(tr("解析設定エラー"), expected)]
    assert panel._thread is None


def _preset(**changes) -> dict:
    preset = {"method": "TplMatch",
              "progressive_subset": {"enabled": True, "start_subset_size": 33,
                                     "subset_step": 4,
                                     "refine_search_radii": [4, 8, 12]}}
    preset.update(changes)
    return preset


@pytest.mark.parametrize("preset, expected", [
    (_preset(), ""),
    (_preset(update_reference=True), FIXED_REFERENCE),
    (_preset(update_reference=True, fixed_reference_carryover=True), ""),
    (_preset(global_motion_comp=True), GLOBAL_MOTION),
    (_preset(update_reference=True, global_motion_comp=True), FIXED_REFERENCE),
    (_preset(subpixel_method="icgn", strain_source="icgn_affine"), ICGN_GRADIENT),
    (_preset(subpixel_method="icgn", strain_source="grid"), ""),
    (_preset(subpixel_method="parabola", strain_source="icgn_affine"), ""),
    (_preset(global_motion_comp=True, subpixel_method="icgn",
             strain_source="icgn_affine"), GLOBAL_MOTION),
    (_preset(method="muDIC", global_motion_comp=True), ""),
    (dict(_preset(global_motion_comp=True),
          progressive_subset={"enabled": False}), ""),
    ({"global_motion_comp": True}, ""),
])
def test_conflict_message_table(preset, expected):
    assert progressive_conflict_message(preset) == expected
