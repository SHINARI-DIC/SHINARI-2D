"""Retire sequential peak fitting while preserving historical results.

The next analysis of a retired setting uses the incremental initial guess
(fixed_reference_carryover), which replaced the adaptive reference update.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import DICParameters, DICResult, RetiredDICMethodError
from src.core.io_handler import ProjectFile
from src.gui.batch_panel import (
    BatchAnalysisPanel, is_retired_sequential_peak_fit,
)
from src.gui.ui_profile import UiProfile
from src.gui.user_errors import LOAD_SETTINGS, user_error_message
from src.i18n import get_language, set_language


@pytest.fixture(autouse=True)
def japanese_messages():
    previous = get_language()
    set_language("ja")
    yield
    set_language(previous)


def _legacy_preset(window, subpixel="parabola"):
    preset = window._preset_dict()
    preset.update(method="TplMatch", update_reference=True,
                  adaptive_reference=False, global_motion_comp=True)
    # Presets written before 1.18.0 have no carry-over key.
    preset.pop("fixed_reference_carryover", None)
    if subpixel is None:
        preset.pop("subpixel_method", None)
    else:
        preset["subpixel_method"] = subpixel
    return preset


def _saved_result():
    gx, gy = np.meshgrid(np.arange(3.) * 10 + 20, np.arange(3.) * 10 + 20)
    zeros = np.zeros((3, 3))
    return DICResult(
        displacements=np.stack((gx * .01, gy * .02), axis=-1),
        correlation=np.full((3, 3), .91), exx=zeros + .01,
        eyy=zeros + .02, exy=zeros.copy(), grid_x=gx, grid_y=gy,
    )


def _assert_migrated(window, subpixel="parabola"):
    params = window._build_current_params()
    assert params.method == "TplMatch"
    assert params.subpixel_method == (subpixel or "parabola")
    assert params.update_reference is False
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False
    batch = window._batch_panel._resolve_params()
    assert batch.update_reference is False
    assert batch.fixed_reference_carryover is True
    assert batch.adaptive_reference is False
    assert batch.subpixel_method == params.subpixel_method
    assert batch.global_motion_comp is params.global_motion_comp


@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian", "icgn"])
@pytest.mark.parametrize("method", ["TplMatch", "muDIC", "OpticalFlow"])
@pytest.mark.parametrize("sequential,adaptive,carryover", [
    (False, False, False), (True, False, False), (True, True, False), (True, False, True),
])
def test_retirement_predicate_is_narrow_and_keeps_adaptive_and_carryover_precedence(
        subpixel, method, sequential, adaptive, carryover):
    saved = dict(method=method, update_reference=sequential,
                 adaptive_reference=adaptive, fixed_reference_carryover=carryover)
    if subpixel is not None:
        saved["subpixel_method"] = subpixel
    before = copy.deepcopy(saved)
    assert is_retired_sequential_peak_fit(saved) is bool(
        method == "TplMatch" and sequential and not adaptive and not carryover
        and subpixel in {None, "parabola", "gaussian"})
    assert saved == before


def test_retirement_predicate_uses_legacy_method_and_subpixel_defaults():
    assert is_retired_sequential_peak_fit({"update_reference": True})
    assert not is_retired_sequential_peak_fit({})


@pytest.mark.parametrize("profile", [UiProfile.STANDARD, UiProfile.RESEARCH])
@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian"])
def test_old_preset_migrates_next_analysis_and_current_settings_batch_only(
        main_window, tmp_path, monkeypatch, profile, subpixel):
    main_window._apply_ui_profile_from_shell(profile)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("load failed"))
    path = tmp_path / "old.json"
    raw = json.dumps(_legacy_preset(main_window, subpixel)).encode()
    path.write_bytes(raw)
    main_window._load_preset_path(path)
    _assert_migrated(main_window, subpixel)
    assert main_window._build_current_params().global_motion_comp is (
        profile == UiProfile.RESEARCH)
    notice = main_window.statusBar().currentMessage()
    assert "廃止" in notice and "次回は逐次初期値更新" in notice
    next_preset = main_window._preset_dict()
    assert next_preset["update_reference"] is False
    assert next_preset["fixed_reference_carryover"] is True
    assert "adaptive_reference" not in next_preset
    assert path.read_bytes() == raw


@pytest.mark.parametrize("profile", [UiProfile.STANDARD, UiProfile.RESEARCH])
@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian"])
def test_old_project_retains_arrays_and_analysis_snapshot_when_resaved(
        main_window, tmp_path, monkeypatch, profile, subpixel):
    main_window._apply_ui_profile_from_shell(profile)
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("load failed"))
    monkeypatch.setattr(main_window, "_request_raw_finite_strain_cache", lambda *_a: None)
    monkeypatch.setattr(main_window, "_prewarm_corrected_results_cache", lambda *_a: None)
    original = tmp_path / "old.dicproj"
    result = _saved_result()
    preset = _legacy_preset(main_window, subpixel)
    ProjectFile.save(str(original), preset=preset, results=[result],
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    original_bytes = original.read_bytes()
    loaded = ProjectFile.load(str(original))
    saved_preset = copy.deepcopy(loaded.preset)
    main_window._loading_project_path = str(original)
    main_window._on_project_loaded(loaded)
    _assert_migrated(main_window, subpixel)
    assert main_window._analysis_params.update_reference is True
    assert main_window._analysis_params.adaptive_reference is False
    assert main_window._analysis_params.fixed_reference_carryover is False
    assert main_window._analysis_params.subpixel_method == (subpixel or "parabola")
    assert main_window._analysis_preset_snapshot == saved_preset
    assert "次回は逐次初期値更新" in main_window.statusBar().currentMessage()
    project_preset = main_window._project_preset_dict()
    assert project_preset["update_reference"] is True
    assert project_preset["adaptive_reference"] is False
    assert project_preset["fixed_reference_carryover"] is False
    assert project_preset.get("subpixel_method", "parabola") == (subpixel or "parabola")
    resaved = tmp_path / "resaved.dicproj"
    ProjectFile.save(str(resaved), preset=project_preset, results=main_window._results,
                     source_path="", source_mode="folder",
                     reference_frame=main_window._reference_frame)
    restored = ProjectFile.load(str(resaved))
    assert restored.preset["update_reference"] is True
    assert restored.preset["adaptive_reference"] is False
    assert restored.preset["fixed_reference_carryover"] is False
    for field in ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
        np.testing.assert_array_equal(getattr(main_window._results[0], field),
                                      getattr(result, field))
        np.testing.assert_array_equal(getattr(restored.results[0], field),
                                      getattr(result, field))
    assert original.read_bytes() == original_bytes


@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian"])
@pytest.mark.parametrize("research", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_batch_rejects_old_settings_before_standard_profile_gating(
        subpixel, research, override):
    saved = {"method": "TplMatch", "update_reference": True}
    if subpixel is not None:
        saved["subpixel_method"] = subpixel
    panel = SimpleNamespace(
        _override_preset=saved if override else None,
        _params_provider=lambda: DICParameters(**saved),
        _research_features_enabled=lambda: research,
    )
    with pytest.raises(RetiredDICMethodError) as caught:
        BatchAnalysisPanel._resolve_params(panel)
    assert caught.value.reason == "sequential_peak_fit"
    message = user_error_message(caught.value, context=LOAD_SETTINGS)
    assert len(message.splitlines()) == 2 and "逐次参照" in message
    assert "Lucas-Kanade" not in message


def test_batch_old_preset_rejection_keeps_prior_override_and_path(app, tmp_path, monkeypatch):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    previous = {"method": "TplMatch", "subset_size": 21}
    panel._override_preset = previous
    panel._override_preset_path = "previous.json"
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"update_reference": True}), encoding="utf8")
    notices = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: notices.append(msg))
    try:
        panel._on_load_batch_preset()
        assert panel._override_preset is previous
        assert panel._override_preset_path == "previous.json"
        assert len(notices) == 1
        assert len(notices[0].splitlines()) == 2 and "逐次参照" in notices[0]
    finally:
        panel.close()
        panel.deleteLater()


@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_carryover_is_shared_by_current_and_override_settings(override):
    params = DICParameters(fixed_reference_carryover=True, global_motion_comp=True,
                           displacement_smoothing_sigma=2, preprocess_static_layer=True)
    panel = SimpleNamespace(
        _override_preset=vars(params) if override else None,
        _params_provider=lambda: params,
        _research_features_enabled=lambda: False,
    )
    actual = BatchAnalysisPanel._resolve_params(panel)
    assert actual.fixed_reference_carryover is True
    assert actual.adaptive_reference is False
    assert actual.update_reference is False
    assert actual.global_motion_comp is False
    assert actual.displacement_smoothing_sigma == 0
    assert actual.preprocess_static_layer is False
    assert params.fixed_reference_carryover is True and params.global_motion_comp is True


@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_carries_over_without_a_saved_reference_setting(override):
    panel = SimpleNamespace(
        _override_preset={} if override else None,
        _params_provider=lambda: DICParameters(),
        _research_features_enabled=lambda: False,
    )
    params = BatchAnalysisPanel._resolve_params(panel)
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False
    assert params.update_reference is False


def test_standard_generic_adaptive_preset_loads_as_carryover_across_profile_switch_and_reload(
        main_window):
    def assert_carryover():
        params = main_window._build_current_params()
        assert params.fixed_reference_carryover is True
        assert params.adaptive_reference is False
        assert params.update_reference is False

    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._apply_preset(dict(method="TplMatch", adaptive_reference=True))
    assert main_window._last_preset_legacy_adaptive
    assert_carryover()
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert_carryover()
    assert main_window._apply_preset(dict(method="TplMatch", adaptive_reference=True))
    assert main_window._last_preset_legacy_adaptive
    assert_carryover()


def test_migrated_preset_reloads_as_carryover_without_a_special_persisted_permission(main_window):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert main_window._apply_preset(_legacy_preset(main_window))
    _assert_migrated(main_window)
    migrated_preset = main_window._preset_dict()
    assert not any("migrat" in key or "legacy_reference" in key for key in migrated_preset)
    assert "adaptive_reference" not in migrated_preset
    # Carry-over is a supported saved Standard-analysis setting.
    assert main_window._apply_preset(migrated_preset)
    assert not main_window._last_preset_legacy_reference
    assert not main_window._last_preset_legacy_adaptive
    _assert_migrated(main_window)


@pytest.mark.parametrize("action,carry", [
    ("fixed_preset", False), ("icgn", True), ("mudic", False), ("carryover_off", False),
])
def test_migrated_settings_follow_ordinary_reference_and_method_choices(main_window, action, carry):
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._apply_preset(_legacy_preset(main_window))
    _assert_migrated(main_window)
    if action == "fixed_preset":
        assert main_window._apply_preset({})
    elif action == "icgn":
        main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    elif action == "mudic":
        main_window._combo_method.setCurrentIndex(main_window._combo_method.findData("muDIC"))
    else:
        main_window._chk_carryover.setChecked(False)
    params = main_window._build_current_params()
    assert params.fixed_reference_carryover is carry
    assert params.adaptive_reference is False
    # Standard analysis carries over whatever the research choice was.
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    params = main_window._build_current_params()
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False


def test_cancelled_range_replacement_keeps_migrated_current_settings(main_window, monkeypatch):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert main_window._apply_preset(_legacy_preset(main_window))
    monkeypatch.setattr(main_window, "_prepare_preset_range", lambda _d: False)
    assert main_window._apply_preset({}) is False
    _assert_migrated(main_window)


def test_failed_project_load_restores_carryover_settings_and_previous_results(
        main_window, tmp_path, monkeypatch):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert main_window._apply_preset(_legacy_preset(main_window))
    previous_results = [_saved_result()]
    main_window._results = previous_results
    main_window._current_result = previous_results[0]
    original_apply = main_window._apply_preset
    calls = []
    def partial_failure(preset, **kwargs):
        calls.append(preset)
        applied = original_apply(preset, **kwargs)
        return False if len(calls) == 1 else applied
    monkeypatch.setattr(main_window, "_apply_preset", partial_failure)
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *_a, **_k: None)
    path = tmp_path / "incoming.dicproj"
    ProjectFile.save(str(path), preset={}, results=[_saved_result()],
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    main_window._loading_project_path = str(path)
    main_window._on_project_loaded(ProjectFile.load(str(path)))
    assert len(calls) == 2
    assert main_window._results is previous_results
    _assert_migrated(main_window)


@pytest.mark.parametrize("subpixel", ["parabola", "gaussian"])
def test_sequential_control_keeps_icgn_against_peak_fit_and_is_retained_for_mudic(
        main_window, subpixel):
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    main_window._chk_update_ref.setChecked(True)
    # A peak fit is not offered while the sequential update is chosen.
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData(subpixel))
    assert main_window._combo_subpixel.currentData() == "icgn"
    assert not main_window._chk_update_ref.isHidden()
    assert main_window._chk_update_ref.isEnabled()
    assert main_window._chk_update_ref.isChecked()
    assert main_window._build_current_params().update_reference is True
    assert main_window._preset_dict()["update_reference"] is True
    main_window._combo_method.setCurrentIndex(main_window._combo_method.findData("muDIC"))
    assert main_window._chk_update_ref.isEnabled()
    assert main_window._build_current_params().update_reference is True


def test_dormant_mudic_sequential_value_survives_standard_profile(main_window):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert main_window._apply_preset(dict(method="muDIC", update_reference=True,
                                         subpixel_method="parabola"))
    assert main_window._build_current_params().update_reference is False
    assert main_window._build_current_params().adaptive_reference is False
    assert main_window._build_current_params().fixed_reference_carryover is True
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    params = main_window._build_current_params()
    assert params.method == "muDIC" and params.update_reference is True
    assert params.fixed_reference_carryover is False


def test_reference_tooltips_name_supported_methods_and_remain_wrapped(main_window):
    sequential = main_window._chk_update_ref.toolTip()
    carryover = main_window._chk_carryover.toolTip()
    assert "ZNCC" in sequential and "IC-GN専用" in sequential
    assert "［逐次初期値更新］" in sequential
    # Every ZNCC subpixel method carries over; parabola/Gaussian only the position.
    assert "放物線・ガウスは位置だけ" in carryover
    for message in (sequential, carryover):
        assert len(message.splitlines()) == 2
        assert all(len(line) <= 64 for line in message.splitlines())


@pytest.mark.parametrize("language", ["ja", "en"])
def test_sequential_retirement_has_distinct_translated_two_line_guidance(language):
    set_language(language)
    message = user_error_message(
        RetiredDICMethodError(reason="sequential_peak_fit"), context=LOAD_SETTINGS)
    assert len(message.splitlines()) == 2
    assert "IC-GN" in message and "Lucas-Kanade" not in message
    assert ("廃止" in message) if language == "ja" else ("retired" in message)
    if language == "ja":
        assert "［逐次初期値更新］" in message
    else:
        assert "“Incremental initial guess”" in message
