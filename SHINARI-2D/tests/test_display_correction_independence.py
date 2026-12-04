"""Display selection is independent of saved correction settings.

The side-effect probe explicitly checks each target index. While spatial
correction is off, corrected entries must be absent; selecting an unavailable
entry would not exercise a real user operation.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from src import i18n
from src.core.dic_engine import DICParameters, DICResult
from src.core.io_handler import ProjectFile
from src.core.temporal_filter import TemporalFilterParameters
from src.gui import app_window as aw


MODES = ("heatmap_raw", "heatmap_corrected", "subset_after", "subset_corrected")


def _results():
    x, y = np.meshgrid(np.arange(5, dtype=float), np.arange(5, dtype=float))
    out = []
    for value in (1.0, 2.0, 3.0):
        u = np.full((5, 5), value)
        u[2, 2] = 100.0
        out.append(DICResult(
            displacements=np.stack((u, np.full((5, 5), 2 * value)), axis=-1),
            correlation=np.ones((5, 5)), exx=np.zeros((5, 5)),
            eyy=np.zeros((5, 5)), exy=np.zeros((5, 5)), grid_x=x, grid_y=y))
    return out


@pytest.fixture
def display_window(main_window, monkeypatch):
    w = main_window
    monkeypatch.setattr(i18n, "_LANG", "ja")
    for kind in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: None)
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *a, **k: pytest.fail(str(a[-1])))
    monkeypatch.setattr(w, "_update_display", lambda: None)
    monkeypatch.setattr(w, "_request_raw_finite_strain_cache", lambda *a, **k: None)
    monkeypatch.setattr(w, "_apply_measure_to_results_for_dialog", lambda r: r)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "u")
    monkeypatch.setattr(aw, "record_input_intensity_conversion", lambda *a, **k: None)
    starts = []
    monkeypatch.setattr(
        w, "_start_corrected_results_worker",
        lambda *a, **k: starts.append((a, k)))
    w._thread = None
    w._results = _results()
    w._result_strain_measure_value = "engineering"
    w._analysis_params = DICParameters()
    w._analysis_preset_snapshot = w._preset_dict()
    yield w, starts
    # Fake completion and export workers must not reach close-time QThread checks.
    w._thread = None
    w._io_thread = None
    w._pending_finite_cache_after_analysis = False
    w._shell_force_close = True
    assert w.close()


def _state(w, correction, filtering):
    for name in ("_chk_tf_hampel", "_chk_tf_median", "_chk_tf_ma", "_chk_tf_lp"):
        getattr(w, name).setChecked(name == "_chk_tf_median" and filtering)
    w._spin_tf_median_w.setValue(3)
    w._chk_tf_apply_output.setChecked(False)
    w._chk_correction.setChecked(correction)
    # This is the real GUI parameter builder: enabled alone does not mean ON.
    tf = w._temporal_filter_params()
    assert tf.enabled
    assert tf.has_active_filter() is filtering


def _wait_until(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


def _select(w, mode):
    index = w._combo_display_mode.findData(mode)
    assert index >= 0, f"Missing display choice: {mode}"
    w._combo_display_mode.setCurrentIndex(index)
    assert w._combo_display_mode.currentData() == mode


@pytest.mark.parametrize("lang,raw,scope_words", [
    ("ja", "空間補正前", ("外れ値", "全測定点")),
    ("en", "before spatial correction", ("outliers", "every measurement point")),
    ("fr", "avant la correction spatiale", ("aberrants", "chaque point de mesure")),
])
def test_tracked_position_help_follows_correction_scope(display_window, monkeypatch, lang, raw, scope_words):
    window, _ = display_window
    monkeypatch.setattr(i18n, "_LANG", lang)
    _state(window, True, False)
    combo = window._combo_display_mode
    _select(window, "subset_after")
    assert raw in combo.toolTip()
    _select(window, "heatmap_corrected")
    for scope, phrase in zip(("outliers_only", "all_points"), scope_words):
        scope_combo = window._combo_corr_mode
        scope_combo.setCurrentIndex(scope_combo.findData(scope))
        assert phrase in combo.toolTip()
        for mode in ("heatmap_corrected", "subset_corrected"):
            assert phrase in combo.itemData(combo.findData(mode), Qt.ToolTipRole)
        assert raw in combo.itemData(combo.findData("subset_after"), Qt.ToolTipRole)


def _assert_choices(w, available, *, filtered_available):
    for mode in ("heatmap_corrected", "subset_corrected"):
        assert (w._combo_display_mode.findData(mode) >= 0) is available
    assert w._combo_display_mode.findData("heatmap_raw") >= 0
    assert w._combo_display_mode.findData("subset_after") >= 0
    # Filtering has its own effective condition.
    assert (w._combo_display_mode.findData("heatmap_filtered") >= 0) is filtered_available


@pytest.mark.parametrize("correction,filtering,mode", [
    *((True, filtering, mode) for filtering in (False, True) for mode in MODES),
    (False, True, "heatmap_raw"), (False, True, "subset_after"),
])
def test_available_mode_selection_preserves_settings_and_authority(
        display_window, monkeypatch, correction, filtering, mode):
    w, _ = display_window
    _state(w, correction, filtering)
    _select(w, "subset_after" if mode == "heatmap_raw" else "heatmap_raw")
    w._saved_results_generation = w._results_generation
    w._saved_project_fingerprint = w._current_project_fingerprint()
    assert w._saved_project_fingerprint is not None
    assert not w._has_unsaved_results()
    preset = w._preset_dict()
    invalidations = []
    monkeypatch.setattr(w, "_invalidate_optimizer_authority", lambda *a, **k: invalidations.append(1))

    _select(w, mode)

    assert w._chk_correction.isChecked() is correction
    assert w._correction_params().enabled is correction
    assert w._preset_dict() == preset
    assert w._preset_dict()["correction_enabled"] is correction
    assert not w._has_unsaved_results()
    assert invalidations == []


@pytest.mark.parametrize("route", ["analysis", "project", "preset"])
@pytest.mark.parametrize("correction", [False, True])
def test_result_entry_routes_restore_available_choices(
        display_window, monkeypatch, tmp_path, route, correction):
    w, starts = display_window
    restored = []
    restore_views = w._prepare_restored_project_views
    monkeypatch.setattr(w, "_prepare_restored_project_views", lambda generation: (
        restored.append(generation), restore_views(generation))[1])
    _state(w, correction, False)
    preset = w._preset_dict()
    starts.clear()
    if route == "analysis":
        w._thread = SimpleNamespace(results=_results(), execution_meta={}, _loader=None)
        w._on_analysis_done(True)
        w._on_analysis_thread_finished_for_finite_cache()
        w._thread = None
    else:
        # Restore opposite settings so the load must actually refresh the choices.
        _state(w, not correction, False)
        starts.clear()
        if route == "project":
            path = tmp_path / "saved.dicproj"
            ProjectFile.save(str(path), preset=preset, results=_results(),
                             reference_frame=np.zeros((64, 64, 3), dtype=np.uint8))
            original = path.read_bytes()
            w._loading_project_path = str(path)
            w._on_project_loaded(ProjectFile.load(str(path)))
            assert path.read_bytes() == original
        else:
            path = tmp_path / "saved.json"
            path.write_text(json.dumps(preset), encoding="utf-8")
            w._load_preset_path(path)
    assert w._results
    assert w._chk_correction.isChecked() is correction
    _assert_choices(w, correction, filtered_available=False)
    if route in ("analysis", "project"):
        if route == "project":
            # The opened project prepares its views one event turn later.
            _wait_until(lambda: restored == [w._results_generation])
        # The view draws u, a stored field: no derived components are
        # prepared, and correction does not wait for any.
        assert not w._display_components_workers
        assert all(getattr(r, "_prepared_display_components", None) is None
                   for r in w._active_results())
        opened = [call for call in starts if call[0][0][0] is w._results[0]]
        if route == "project" and not correction:
            # The real load and direct restore paths both skip speculative
            # correction of the opened results when the project offers no
            # corrected display. Called directly, without the load worker
            # that keeps the window busy (and defers this until the new
            # results are in), the restored correction setting already
            # re-prepares the previous results; nothing waits for their
            # derived components any more to hold that back.
            assert not opened
        else:
            assert opened
        assert all(call[1].get("silent") is True for call in starts)
    # Waiting for preparation does not change the choices or the setting.
    assert w._chk_correction.isChecked() is correction
    _assert_choices(w, correction, filtered_available=False)


@pytest.mark.parametrize("raw,corrected", [
    ("heatmap_raw", "heatmap_corrected"), ("subset_after", "subset_corrected")])
def test_enabling_after_analysis_restores_choices_without_selecting_them(
        display_window, raw, corrected):
    w, _ = display_window
    _state(w, False, False)
    _select(w, raw)
    w._chk_correction.setChecked(True)
    _assert_choices(w, True, filtered_available=False)
    assert w._combo_display_mode.currentData() == raw
    _select(w, corrected)
    w._chk_correction.setChecked(False)
    _assert_choices(w, False, filtered_available=False)
    assert w._combo_display_mode.currentData() == raw


@pytest.mark.parametrize("mode,raw", [
    ("heatmap_corrected", "heatmap_raw"), ("subset_corrected", "subset_after")])
@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("filtering", [False, True])
def test_preset_keeps_eligible_choice_across_intermediate_off_off(
        display_window, tmp_path, mode, raw, correction, filtering):
    w, _ = display_window
    _state(w, True, False)
    _select(w, mode)
    preset = w._preset_dict()
    preset.update(correction_enabled=correction, tf_median_on=filtering, tf_median_window=3)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(preset), encoding="utf-8")

    w._load_preset_path(path)

    assert w._chk_correction.isChecked() is correction
    assert w._chk_tf_median.isChecked() is filtering
    # An active filter offers its view; the result is calculated when chosen.
    _assert_choices(w, correction, filtered_available=filtering)
    assert w._combo_display_mode.currentData() == (mode if correction else raw)


def _raw_heatmap_name(w):
    combo = w._combo_display_mode
    return combo.itemText(combo.findData("heatmap_raw"))


def test_heatmap_name_follows_correction_and_keeps_the_selection(display_window):
    w, _ = display_window
    _state(w, False, False)
    _select(w, "heatmap_raw")
    combo = w._combo_display_mode
    changes = []
    combo.currentIndexChanged.connect(changes.append)
    preset = w._preset_dict()
    assert combo.currentText() == "ヒートマップ"

    w._chk_correction.setChecked(True)

    assert combo.currentData() == "heatmap_raw"
    assert combo.currentText() == "ヒートマップ（補正前）"
    assert combo.itemText(combo.findData("heatmap_corrected")) == "ヒートマップ（補正後）"

    w._chk_correction.setChecked(False)

    assert combo.currentData() == "heatmap_raw"
    assert combo.currentText() == "ヒートマップ"
    assert changes == []
    assert w._preset_dict() == preset


@pytest.mark.parametrize("route", ["project", "preset"])
@pytest.mark.parametrize("mode", ["heatmap_raw", "heatmap_corrected"])
@pytest.mark.parametrize("correction", [False, True])
def test_restored_settings_choose_the_heatmap_by_key_not_by_name(
        display_window, tmp_path, route, mode, correction):
    """The name follows correction; the selection and the saved data do not."""
    w, _ = display_window
    _state(w, True, False)
    _select(w, mode)
    preset = w._preset_dict()
    preset["correction_enabled"] = correction
    # The view is chosen by its key, so no name can reach a saved file.
    assert "ヒートマップ" not in json.dumps(preset, ensure_ascii=False)

    if route == "project":
        path = tmp_path / "restored.dicproj"
        ProjectFile.save(str(path), preset=preset, results=_results(),
                         reference_frame=np.zeros((64, 64, 3), dtype=np.uint8))
        w._loading_project_path = str(path)
        w._on_project_loaded(ProjectFile.load(str(path)))
    else:
        path = tmp_path / "restored.json"
        path.write_text(json.dumps(preset), encoding="utf-8")
        w._load_preset_path(path)

    assert w._chk_correction.isChecked() is correction
    assert w._combo_display_mode.currentData() == (
        mode if correction else "heatmap_raw")
    assert _raw_heatmap_name(w) == (
        "ヒートマップ（補正前）" if correction else "ヒートマップ")


@pytest.mark.parametrize("mode,raw", [
    ("heatmap_corrected", "heatmap_raw"), ("subset_corrected", "subset_after")])
def test_active_filter_does_not_keep_corrected_choices_with_correction_off(
        display_window, mode, raw):
    w, _ = display_window
    _state(w, True, True)
    _select(w, mode)
    w._chk_correction.setChecked(False)
    _assert_choices(w, False, filtered_available=True)
    assert w._combo_display_mode.currentData() == raw


@pytest.mark.parametrize("correction", [False, True])
def test_preset_keeps_a_filtered_view_after_cache_invalidation(
        display_window, tmp_path, correction):
    w, _ = display_window
    _state(w, correction, True)
    w._tfilter_cache = list(w._results)
    w._tfilter_cache_key = w._tfilter_cache_key_now()
    assert w._tfilter_cache_valid()
    w._sync_profile_display_modes(refresh_views=False)
    _select(w, "heatmap_filtered")
    preset = w._preset_dict()
    preset["tf_median_window"] = 5
    path = tmp_path / "changed_filter.json"
    path.write_text(json.dumps(preset), encoding="utf-8")

    w._load_preset_path(path)

    assert w._spin_tf_median_w.value() == 5
    assert not w._tfilter_cache_valid()
    # The view stays and draws its source until the new result is calculated.
    assert w._combo_display_mode.currentData() == "heatmap_filtered"
    assert w._selected_display_mode() == (
        "heatmap_corrected" if correction else "heatmap_raw")


@pytest.mark.parametrize("correction,filtering", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("multi", [False, True])
def test_graph_offers_filtered_only_with_an_active_filter(display_window, correction, filtering, multi):
    w, _ = display_window
    _state(w, correction, filtering)
    _select(w, "subset_after")
    r = w._results[0]
    w._viewport.set_subset_picking_enabled(True, r.grid_x, r.grid_y)
    w._on_subset_right_clicked(0, 0)
    if multi:
        w._viewport.add_pin(1, 1)
        w._on_subset_add_clicked(1, 1)
    d = w._subset_ts_dialog
    assert d is not None and d.isVisible()
    assert not d._chk_raw.isHidden()
    assert d._chk_raw.isChecked()
    assert d._base_label == "Raw"
    assert d._chk_raw.text() == "元データ"
    assert d._chk_filtered.isHidden() is (not filtering)
    assert d._chk_filtered.isEnabled() is filtering
    if filtering:
        assert d._filtered_label_for_user() == "フィルタプレビュー"


def test_active_curve_preview_is_visible_even_when_inactive_choices_are_hidden(display_window):
    w, _ = display_window
    _state(w, False, False)
    _select(w, "subset_after")
    r = w._results[0]
    w._viewport.set_subset_picking_enabled(True, r.grid_x, r.grid_y)
    w._on_subset_right_clicked(0, 0)
    d = w._subset_ts_dialog
    assert d._chk_filtered.isHidden()
    d.update_filter(
        TemporalFilterParameters(enabled=True, median_on=True, median_window=3))
    assert not d._chk_filtered.isHidden()
    assert d._chk_filtered.isEnabled()
    assert d._filtered_label_for_user() == "フィルタプレビュー"


def test_raw_display_preserves_corrected_export_default_and_csv_values(
        display_window, monkeypatch, tmp_path):
    w, _ = display_window
    _state(w, True, False)
    w._combo_overlay.setCurrentIndex(w._combo_overlay.findData("u"))
    original_worker = aw._SubsetCsvExportWorker
    requests, defaults = [], []

    class Signal:
        def connect(self, slot):
            pass

    class CaptureWorker:
        def __init__(self, **kwargs):
            requests.append(kwargs)
            self.exported, self.failed, self.finished = Signal(), Signal(), Signal()

        def start(self):
            pass

    def select_state(**options):
        defaults.append(options["default_idx"])
        return "corrected", options["default_components"]

    monkeypatch.setattr(aw, "_SubsetCsvExportWorker", CaptureWorker)
    monkeypatch.setattr(w, "_ask_subset_csv_options", select_state)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: None)
    paths = [tmp_path / "corrected_view.csv", tmp_path / "raw_view.csv"]
    for mode, path in zip(("heatmap_corrected", "heatmap_raw"), paths):
        _select(w, mode)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _p=path, **k: (str(_p), "CSV"))
        try:
            w._export_subset_csv()
        finally:
            w._io_thread = None
    assert defaults == [1, 1]
    assert len(requests) == 2
    for request in requests:
        assert request["export_state"] == "corrected"
        assert request["correction_params"].enabled
        request.pop("parent")
        worker = original_worker(**request)
        failures = []
        worker.failed.connect(failures.append)
        worker.run()
        assert failures == []
    assert paths[0].read_bytes() == paths[1].read_bytes()
    # Prove this is a corrected export: the artificial 100 px outlier changes.
    raw_path = tmp_path / "raw.csv"
    raw_request = dict(requests[0], out_path=str(raw_path), export_state="raw")
    worker = original_worker(**raw_request)
    failures = []
    worker.failed.connect(failures.append)
    worker.run()
    assert failures == []
    assert paths[0].read_bytes() != raw_path.read_bytes()


def test_startup_off_off_choices_are_hidden_without_hiding_raw(main_window):
    assert not main_window._active_results()
    assert not main_window._chk_correction.isChecked()
    assert not main_window._temporal_filter_params().has_active_filter()
    _assert_choices(main_window, False, filtered_available=False)
