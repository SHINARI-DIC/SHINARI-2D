"""Precise translated notices without changing saved results."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from src import i18n
from src.core.io_handler import ProjectFile
from src.gui.app_window import MainWindow
from src.gui.optimizer_settings_notice import OptimizerSettingsNotice
from src.i18n import tr
from tests.test_optimizer_report_retention import _completed_report
from tests.test_retired_method_gui import _legacy_preset, _saved_result
from tests.test_standard_carryover_gui import readable_render_font


@pytest.fixture(params=["ja", "en"])
def language(request, monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", request.param)
    return request.param


@pytest.fixture
def localized_window(app, language, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    window = MainWindow()
    try:
        yield window
    finally:
        window._shell_force_close = True
        assert window.close()
        window.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("label,expected_name", [
    ("ROI / X:", "ROI / X"),
    ("ROI / X：", "ROI / X"),
    ("ROI / X::", "ROI / X"),
    ("ROI / X", "ROI / X"),
    ("Group: ROI / X:  ", "Group: ROI / X"),
])
def test_changed_setting_uses_one_separator_without_rewriting_values(
        app, language, label, expected_name):
    notice = OptimizerSettingsNotice()
    before, after = "C:/old::value", "D:/new:value"
    try:
        notice.set_changes(((label, before, after),))
        expected = tr("{name}: 計算時 {before} → 現在 {after}").format(
            name=expected_name, before=before, after=after)
        assert notice._changes.currentText() == expected
        assert notice._changes.itemData(0, Qt.ToolTipRole) == expected
        assert notice._changes.toolTip() == expected
    finally:
        notice.close()
        notice.deleteLater()
        app.processEvents()


def test_changed_checkbox_uses_consistent_enabled_disabled_case(localized_window, language):
    window = localized_window
    window._chk_roi.setChecked(False)
    before = window._optimizer_settings_snapshot()["_chk_roi"]
    window._chk_roi.setChecked(True)
    after = window._optimizer_settings_snapshot()["_chk_roi"]
    assert before[1] is False and after[1] is True
    assert (before[2], after[2]) == (
        ("無効", "有効") if language == "ja" else ("Disabled", "Enabled"))
    notice = OptimizerSettingsNotice(window)
    notice.set_changes(((after[0], before[2], after[2]),))
    assert before[2] in notice._changes.currentText()
    assert after[2] in notice._changes.currentText()


def test_correction_explanations_cover_both_scopes(localized_window, language):
    window = localized_window
    window._chk_correction.setChecked(True)
    for mode in ("outliers_only", "all_points"):
        window._combo_corr_mode.setCurrentIndex(window._combo_corr_mode.findData(mode))
        assert window._combo_corr_mode.currentData() == mode
        lines = window._chk_correction.toolTip().splitlines()
        assert len(lines) == 2
        assert all(len(line) <= 64 for line in lines)
        info = window._correction_info.text()
        detail = window._correction_info.toolTip()
        if language == "en":
            assert "selected scope" in lines[0]
            assert "uncorrected analysis results are retained" in lines[1]
            assert "outliers" in info and "all points" in info
            assert "recheck" in detail and "without rematch candidates" in detail
        else:
            assert "選んだ適用範囲" in lines[0]
            assert "補正前の解析結果は保持" in lines[1]
            assert "外れ値置換" in info and "全点フィット" in info
            assert "再判定後の外れ値" in detail and "画像候補を使わず全点" in detail


def test_old_lk_project_status_names_retirement_and_keeps_results(
        localized_window, language, tmp_path, monkeypatch):
    window = localized_window
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: pytest.fail("project load failed"))
    monkeypatch.setattr(window, "_request_raw_finite_strain_cache", lambda *_a: None)
    monkeypatch.setattr(window, "_prewarm_corrected_results_cache", lambda *_a: None)
    path = tmp_path / "old.dicproj"
    result = _saved_result()
    ProjectFile.save(str(path), preset=_legacy_preset(window), results=[result],
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    original_bytes = path.read_bytes()
    window._loading_project_path = str(path)
    window._on_project_loaded(ProjectFile.load(str(path)))
    text = window.statusBar().currentMessage()
    assert "Lucas-Kanade" in text and "ZNCC" in text
    assert ("廃止" if language == "ja" else "retired") in text
    assert "\n" not in text
    assert text.startswith("旧版のプロジェクト: " if language == "ja" else "Older project: ")
    assert window._analysis_params.method == "OpticalFlow"
    assert window._build_current_params().method == "TplMatch"
    assert window._project_preset_dict()["method"] == "OpticalFlow"
    for field in ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
        np.testing.assert_array_equal(getattr(window._results[0], field), getattr(result, field))
    assert path.read_bytes() == original_bytes


def test_changed_settings_are_readable_at_820_by_620_in_both_languages(
        language, app, tmp_path, readable_render_font):
    # Language and the local rendering font are ready before widget creation.
    window = MainWindow()
    try:
        with readable_render_font(window):
            _completed_report(window)
            for name in ("_spin_subset", "_spin_roi_x", "_spin_corr_threshold", "_popt_subset_min"):
                widget = getattr(window, name)
                widget.setValue(widget.value() + widget.singleStep())
            window._show_optimizer_graph()
            dialog = window._simple_optimizer_report_dialog
            try:
                with readable_render_font(dialog):
                    dialog.resize(820, 620)
                    app.processEvents()
                    notice = dialog._optimizer_settings_notice
                    assert notice.layout().count() == 2
                    assert notice._changes.count() == 4
                    assert (dialog.width(), dialog.height()) == (820, 620)
                    assert dialog._overview_scroll.horizontalScrollBar().maximum() == 0
                    assert notice.geometry().right() < dialog.width()
                    assert dialog._save_json.mapTo(dialog, dialog._save_json.rect().bottomRight()).y() < 620
                    roi_index = next(i for i in range(notice._changes.count())
                                     if " / X:" in notice._changes.itemText(i))
                    notice._changes.setCurrentIndex(roi_index)
                    app.processEvents()
                    assert "X::" not in notice._changes.currentText()
                    assert dialog.grab().save(str(tmp_path / f"changed_settings_{language}.png"))
            finally:
                dialog.close()
    finally:
        window._shell_force_close = True
        assert window.close()
        window.deleteLater()
        app.processEvents()
