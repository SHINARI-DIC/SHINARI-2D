"""Offer the filtered heatmap while a time-series filter can be shown.

The choice follows the filter settings, not whether the result over all
frames has been calculated: choosing the view calculates a missing or stale
result in the background (test_filtered_view_background.py). It leaves the
list only when no filter result can be calculated, and then says why.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.io_handler import ProjectFile
from src.gui.ui_profile import UiProfile
from tests.test_display_correction_independence import (
    display_window, _results, _select, _state,
)


@pytest.fixture
def normal_window(display_window):
    window, starts = display_window
    window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert not window._is_research_preview()
    return window, starts


def _set_cache(window, state):
    window._tfilter_cache = None if state == "missing" else list(window._results)
    window._tfilter_cache_key = (
        window._tfilter_cache_key_now() if state == "valid" else None)
    assert window._tfilter_cache_valid() is (state == "valid")
    window._sync_profile_display_modes(refresh_views=False)


def _source(correction):
    return "heatmap_corrected" if correction else "heatmap_raw"


@pytest.mark.parametrize("correction", [False, True])
def test_filtered_choice_follows_an_active_filter_not_a_computed_result(
        normal_window, correction):
    window, _ = normal_window
    _state(window, correction, True)
    assert window._temporal_filter_params().has_active_filter()
    preset = window._preset_dict()
    for cache_state in ("missing", "stale", "valid"):
        _set_cache(window, cache_state)
        assert window._combo_display_mode.findData("heatmap_filtered") >= 0
        assert window._combo_display_mode.currentData() == "heatmap_raw"
        assert window._preset_dict() == preset


@pytest.mark.parametrize("correction", [False, True])
def test_no_filtered_choice_without_an_active_filter(normal_window, correction):
    window, _ = normal_window
    _state(window, correction, False)
    assert not window._temporal_filter_params().has_active_filter()
    assert window._combo_display_mode.findData("heatmap_filtered") == -1


def test_no_filtered_choice_with_fewer_than_three_results(normal_window):
    window, _ = normal_window
    _state(window, False, True)
    window._results = window._results[:2]
    window._results_generation += 1
    window._sync_profile_display_modes(refresh_views=False)
    assert window._combo_display_mode.findData("heatmap_filtered") == -1


@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("cache_state", ["valid", "stale"])
def test_selecting_filtered_preserves_settings_and_draws_the_source_meanwhile(
        normal_window, monkeypatch, correction, cache_state):
    window, _ = normal_window
    _state(window, correction, True)
    _select(window, "heatmap_raw")
    _set_cache(window, cache_state)
    index = window._combo_display_mode.findData("heatmap_filtered")
    assert index >= 0
    preset = copy.deepcopy(window._preset_dict())
    analysis = copy.deepcopy(vars(window._analysis_params))
    snapshot = copy.deepcopy(window._analysis_preset_snapshot)
    window._saved_results_generation = window._results_generation
    window._saved_project_fingerprint = window._current_project_fingerprint()
    assert window._saved_project_fingerprint is not None
    assert not window._has_unsaved_results()
    invalidations = []
    monkeypatch.setattr(window, "_invalidate_optimizer_authority", lambda *a, **k: invalidations.append(1))
    starts = []
    monkeypatch.setattr(window, "_start_tfilter_computation",
                        lambda **kwargs: starts.append(kwargs))
    monkeypatch.setattr(window, "_update_display", window._schedule_filtered_view_result)

    window._combo_display_mode.setCurrentIndex(index)

    # The selection stays; a stale result is replaced in the background.
    assert window._combo_display_mode.currentData() == "heatmap_filtered"
    assert window._selected_display_mode() == (
        "heatmap_filtered" if cache_state == "valid" else _source(correction))
    assert window._tfilter_auto_timer.isActive() is (cache_state == "stale")
    if cache_state == "stale":
        window._tfilter_auto_timer.stop()
        window._on_tfilter_auto_timeout()
        assert starts == [{"explicit": False}]
    assert window._chk_correction.isChecked() is correction
    assert window._temporal_filter_params().has_active_filter()
    assert window._preset_dict() == preset
    assert vars(window._analysis_params) == analysis
    assert window._analysis_preset_snapshot == snapshot
    assert not window._has_unsaved_results()
    assert invalidations == []


@pytest.mark.parametrize("route", ["analysis", "project", "preset"])
@pytest.mark.parametrize("correction,filtering", [
    (False, True), (True, True), (True, False)])
def test_new_results_offer_the_filtered_choice_with_an_active_filter(
        normal_window, tmp_path, route, correction, filtering):
    window, starts = normal_window
    _state(window, correction, filtering)
    preset = window._preset_dict()
    starts.clear()
    if route == "analysis":
        window._thread = SimpleNamespace(results=_results(), execution_meta={}, _loader=None)
        window._on_analysis_done(True)
        window._on_analysis_thread_finished_for_finite_cache()
        window._thread = None
    else:
        _state(window, not correction, not filtering)
        if route == "project":
            path = tmp_path / "filtered.dicproj"
            ProjectFile.save(str(path), preset=preset, results=_results(),
                             reference_frame=np.zeros((64, 64, 3), dtype=np.uint8))
            original = path.read_bytes()
            window._loading_project_path = str(path)
            window._on_project_loaded(ProjectFile.load(str(path)))
            assert path.read_bytes() == original
        else:
            path = tmp_path / "filtered.json"
            path.write_text(json.dumps(preset), encoding="utf-8")
            original = path.read_bytes()
            window._load_preset_path(path)
            assert path.read_bytes() == original
    assert window._results
    assert window._chk_correction.isChecked() is correction
    assert window._temporal_filter_params().has_active_filter() is filtering
    assert (window._combo_display_mode.findData("heatmap_filtered") >= 0) is filtering
    assert window._tfilter_cache is None
    assert window._combo_display_mode.currentData() == "heatmap_raw"


@pytest.mark.parametrize("correction", [False, True])
def test_filter_result_arrival_keeps_the_selection(
        normal_window, monkeypatch, correction):
    window, _ = normal_window
    _state(window, correction, True)
    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    monkeypatch.setattr(window, "_accept_owned_worker_signal", lambda *_a, **_k: True)

    window._on_tfilter_computed(list(window._results))

    assert window._tfilter_cache_valid()
    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    assert window._combo_display_mode.currentData() == "heatmap_raw"


@pytest.mark.parametrize("correction", [False, True])
def test_changed_filter_setting_keeps_the_filtered_view(normal_window, correction):
    window, _ = normal_window
    _state(window, correction, True)
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")
    window.statusBar().clearMessage()

    window._spin_tf_median_w.setValue(5)

    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    assert window._combo_display_mode.currentData() == "heatmap_filtered"
    # The source is drawn until the new result arrives.
    assert not window._tfilter_cache_valid()
    assert window._selected_display_mode() == _source(correction)
    assert "戻しました" not in window.statusBar().currentMessage()
    # The same settings make the kept result current again.
    window._spin_tf_median_w.setValue(3)
    assert window._combo_display_mode.currentData() == "heatmap_filtered"
    assert window._selected_display_mode() == "heatmap_filtered"


def test_stale_filter_draws_the_plain_heatmap_without_correction(normal_window):
    window, _ = normal_window
    _state(window, False, True)
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")

    window._spin_tf_median_w.setValue(5)

    assert window._combo_display_mode.currentData() == "heatmap_filtered"
    assert window._selected_display_mode() == "heatmap_raw"
    assert window._combo_display_mode.itemText(
        window._combo_display_mode.findData("heatmap_raw")) == "ヒートマップ"


@pytest.mark.parametrize("correction", [False, True])
def test_correction_change_keeps_the_filtered_view(normal_window, correction):
    window, _ = normal_window
    _state(window, correction, True)
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")
    window.statusBar().clearMessage()

    window._chk_correction.setChecked(not correction)

    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    assert window._combo_display_mode.currentData() == "heatmap_filtered"
    assert window._selected_display_mode() == _source(not correction)
    assert "戻しました" not in window.statusBar().currentMessage()


def test_opening_a_project_keeps_a_filtered_view_when_its_result_is_restored(
        normal_window, tmp_path):
    window, _ = normal_window
    _state(window, False, True)
    results = _results()
    window._results = results
    window._results_generation += 1
    preset = window._preset_dict()
    path = tmp_path / "with_filter.dicproj"
    params = window._temporal_filter_params()
    correction = window._correction_params()
    ProjectFile.save(
        str(path), preset=preset, results=results,
        reference_frame=np.zeros((64, 64, 3), dtype=np.uint8),
        tfilter_results=_results(),
        tfilter_meta={
            "params_key": list(params.cache_key()),
            "correction_key": [
                bool(correction.enabled), float(correction.outlier_threshold),
                int(correction.polyfit_window), int(correction.polyfit_degree),
                str(correction.mode),
            ],
            "worker_context": window._tfilter_provenance_now(),
        })
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")

    window._loading_project_path = str(path)
    window._on_project_loaded(ProjectFile.load(str(path)))

    assert window._tfilter_cache_valid()
    assert window._combo_display_mode.currentData() == "heatmap_filtered"


def test_failed_project_load_keeps_a_filtered_view(
        normal_window, monkeypatch, tmp_path):
    window, _ = normal_window
    _state(window, False, True)
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")
    preset = window._preset_dict()
    preset["tf_median_window"] = 5
    path = tmp_path / "degraded.dicproj"
    ProjectFile.save(str(path), preset=preset, results=_results(),
                     reference_frame=np.zeros((64, 64, 3), dtype=np.uint8))
    data = ProjectFile.load(str(path))
    real_apply = window._apply_preset
    calls = []

    def apply(settings, **kwargs):
        calls.append(settings)
        real_apply(settings, **kwargs)
        # The project's settings report a failure; the roll-back succeeds.
        return len(calls) != 1

    monkeypatch.setattr(window, "_apply_preset", apply)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)

    window._loading_project_path = str(path)
    window._on_project_loaded(data)

    assert len(calls) == 2
    assert window._spin_tf_median_w.value() == 3
    assert window._tfilter_cache_valid()
    assert window._combo_display_mode.currentData() == "heatmap_filtered"


@pytest.mark.parametrize("correction", [False, True])
def test_disabling_last_filter_returns_to_source_and_reenabling_offers_it(
        normal_window, correction):
    window, _ = normal_window
    _state(window, correction, True)
    _set_cache(window, "valid")
    _select(window, "heatmap_filtered")

    window._chk_tf_median.setChecked(False)

    expected = _source(correction)
    assert window._chk_correction.isChecked() is correction
    assert not window._temporal_filter_params().has_active_filter()
    assert window._combo_display_mode.findData("heatmap_filtered") == -1
    assert window._combo_display_mode.currentData() == expected
    assert window.statusBar().currentMessage() == (
        "時系列フィルタがすべてOFFのため、フィルタ前の結果へ戻しました。")
    window._chk_tf_median.setChecked(True)
    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    assert window._combo_display_mode.currentData() == expected


@pytest.mark.parametrize("control_name", [
    "_chk_tf_hampel", "_chk_tf_median", "_chk_tf_ma", "_chk_tf_lp"])
def test_each_filter_alone_offers_filtered_without_mutating_settings(
        normal_window, control_name):
    window, _ = normal_window
    _state(window, False, False)
    window._spin_fps.setValue(30.0)
    assert window._combo_display_mode.findData("heatmap_filtered") == -1
    preset = copy.deepcopy(window._preset_dict())
    analysis = copy.deepcopy(vars(window._analysis_params))
    snapshot = copy.deepcopy(window._analysis_preset_snapshot)
    control = getattr(window, control_name)

    control.setChecked(True)

    assert window._temporal_filter_params().has_active_filter()
    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    assert window._combo_display_mode.currentData() == "heatmap_raw"
    assert not window._chk_correction.isChecked()
    control.setChecked(False)
    assert window._preset_dict() == preset
    assert vars(window._analysis_params) == analysis
    assert window._analysis_preset_snapshot == snapshot
    assert window._combo_display_mode.findData("heatmap_filtered") == -1


def test_low_pass_without_a_frame_rate_offers_no_choice_and_says_why(normal_window):
    window, _ = normal_window
    _state(window, True, False)
    window._spin_fps.setValue(0.0)
    window._chk_tf_lp.setChecked(True)
    assert window._combo_display_mode.findData("heatmap_filtered") == -1
    window._spin_fps.setValue(30.0)
    assert window._combo_display_mode.findData("heatmap_filtered") >= 0
    _select(window, "heatmap_filtered")

    window._spin_fps.setValue(0.0)

    assert window._combo_display_mode.findData("heatmap_filtered") == -1
    assert window._combo_display_mode.currentData() == "heatmap_corrected"
    assert window.statusBar().currentMessage() == (
        "ローパスフィルタにはFPSが必要なため、フィルタ前の結果へ戻しました。 "
        "［入力］タブで［FPS:］を設定してください。")


@pytest.mark.parametrize("export", ["png", "video"])
def test_filtered_view_exports_nothing_until_its_result_arrives(
        normal_window, monkeypatch, export):
    window, _ = normal_window
    _state(window, False, True)
    _set_cache(window, "stale")
    _select(window, "heatmap_filtered")
    notes = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _parent, title, text, *a, **k: notes.append((title, text)))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: pytest.fail("no export may start"))
    monkeypatch.setattr(window, "_compose_display_image",
                        lambda *a, **k: pytest.fail("no image may be composed"))
    monkeypatch.setattr(window, "_playback", SimpleNamespace(pause=lambda: None))

    (window._export_view_png if export == "png" else window._export_video)()

    assert notes == [("出力不可", "フィルタ後の結果を計算中です。\n"
                                  "計算が終わってから、もう一度書き出してください。")]

    # A failed calculation is not retried for these settings: waiting would
    # not help, so the note says what does.
    notes.clear()
    window._tfilter_failed_key = window._tfilter_cache_key_now()

    (window._export_view_png if export == "png" else window._export_video)()

    assert notes == [("出力不可", "フィルタ後の結果を計算できませんでした。\n"
                                  "設定を変えるか、［全解析結果に適用］を押してやり直してください。")]


def test_filtered_choice_stays_while_the_finished_analysis_thread_closes(normal_window):
    """The results arrive before the analysis thread's run() returns.

    The choice must not leave the list meanwhile: no signal offers it again
    when the thread stops. Only the automatic calculation waits for it.
    """
    window, _ = normal_window
    _state(window, False, True)
    assert not window._tfilter_auto_waits()
    window._analysis_in_progress = False
    # The thread is kept as the result source (_active_results).
    window._thread = SimpleNamespace(isRunning=lambda: True, results=window._results)
    try:
        window._sync_profile_display_modes(refresh_views=False)
        assert window._combo_display_mode.findData("heatmap_filtered") >= 0
        assert window._tfilter_auto_waits()
    finally:
        window._thread = None
    assert not window._tfilter_auto_waits()


def test_display_sync_before_filter_controls_finish_then_uses_final_settings(
        normal_window, monkeypatch):
    window, _ = normal_window
    _state(window, True, False)
    preset = copy.deepcopy(window._preset_dict())
    # The same sentinel is absent while MainWindow builds the filter controls.
    # Only construction-time safety is asserted inside the temporary state.
    with monkeypatch.context() as setup:
        setup.delattr(window, "_lbl_tfilter_status")
        window._sync_profile_display_modes(refresh_views=False)
    for profile in (UiProfile.RESEARCH, UiProfile.STANDARD):
        window._apply_ui_profile_from_shell(profile)
        window._sync_profile_display_modes(refresh_views=False)
        assert window._combo_display_mode.findData("heatmap_filtered") == -1
        assert window._combo_display_mode.findData("heatmap_corrected") >= 0
        assert window._chk_correction.isChecked()
        assert not window._temporal_filter_params().has_active_filter()
    # Profile changes may legitimately alter effective hidden settings. Compare
    # after returning to the original Standard profile, not at the midpoint.
    assert window._preset_dict() == preset


def test_manuals_explain_when_the_filtered_choice_is_offered():
    from src.gui.help_text import get_help

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")
    fr = get_help("detailed", "fr")
    assert ("<td>［ヒートマップ（フィルタ後）］</td><td>時系列フィルタのいずれかがON"
            "（ローパスフィルタがONなら［FPS:］も設定済み）</td>") in ja
    assert (
        "<td><b>Heatmap (after filtering)</b></td><td>At least one time-series "
        "filter is on (with the low-pass filter on, <b>Frame rate [fps]:</b> is also set)</td>"
    ) in en
    assert (
        "<td><b>Cartographie (après filtrage)</b></td><td>Au moins un filtre temporel "
        "est activé (si le filtre passe-bas est activé, <b>Fréquence d’images [fps]</b> "
        "doit aussi être définie)</td>"
    ) in fr
    for text in (ja, en, fr):
        assert "全解析結果に適用］の結果が現在の設定と一致している" not in text
    # Step 2 of §16.2: the graph's settings window also recalculates a
    # displayed filtered view.
    assert ("設定の変更は表示中の曲線にすぐ反映されます。［ヒートマップ（フィルタ後）］の"
            "表示中は、全解析結果も計算し直します。") in ja
    assert ("While <b>Heatmap (after filtering)</b> is displayed, all analysis results "
            "are recalculated too.") in en
    assert ("Lorsque <b>Cartographie (après filtrage)</b> est affichée, tous les "
            "résultats d’analyse sont aussi recalculés.") in fr
    for text in (ja, en, fr):
        assert "曲線にだけ反映" not in text
        assert "only on the displayed curve" not in text
        assert "uniquement sur la courbe affichée" not in text
        assert "The result of <b>Apply to all analysis results</b> matches" not in text
