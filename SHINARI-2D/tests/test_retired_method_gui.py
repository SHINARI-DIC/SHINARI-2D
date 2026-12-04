"""Retired LK results remain readable; no new analysis can select that method."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import DICParameters, DICResult, RetiredDICMethodError
from src.core.io_handler import ProjectFile
from src.gui.batch_panel import BatchAnalysisPanel, dic_parameters_from_preset
from src.gui.ui_profile import UiProfile
from src.gui.user_errors import LOAD_SETTINGS, user_error_message
from src.i18n import get_language, set_language


def _legacy_preset(window):
    preset = window._preset_dict()
    preset.update(method="OpticalFlow", lk_max_level=5, lk_max_iter=55,
                  lk_epsilon=0.005, update_reference=True)
    return preset


def _saved_result():
    gx, gy = np.meshgrid(np.arange(3.) * 10 + 20, np.arange(3.) * 10 + 20)
    zeros = np.zeros((3, 3))
    return DICResult(
        displacements=np.stack((gx * 0.01, gy * 0.02), axis=-1),
        correlation=np.full((3, 3), 0.91), exx=zeros + 0.01,
        eyy=zeros + 0.02, exy=zeros.copy(), grid_x=gx, grid_y=gy,
    )


@pytest.mark.parametrize("profile", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_removed_method_has_no_selectable_controls(main_window, profile):
    main_window._apply_ui_profile_from_shell(profile)
    choices = [main_window._combo_method.itemData(i)
               for i in range(main_window._combo_method.count())]
    assert choices == (["TplMatch", "muDIC"]
                       if profile == UiProfile.RESEARCH else ["TplMatch"])
    assert not hasattr(main_window, "_lk_group")
    assert not any(key.startswith("lk_") for key in main_window._preset_dict())


@pytest.mark.parametrize("language", ["ja", "en"])
def test_legacy_preset_switch_is_explicit_and_preserves_file(
        main_window, tmp_path, monkeypatch, language):
    old_language = get_language()
    set_language(language)
    messages = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _p, _t, msg: messages.append(msg))
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *_args: pytest.fail("preset load failed"))
    path = tmp_path / "old.json"
    content = json.dumps(_legacy_preset(main_window)).encode()
    path.write_bytes(content)
    try:
        main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
        main_window._load_preset_path(path)
        assert main_window._build_current_params().method == "TplMatch"
        assert main_window._last_preset_legacy_method
        assert any("Lucas-Kanade" in x and "ZNCC" in x for x in messages)
        assert path.read_bytes() == content
    finally:
        set_language(old_language)


@pytest.mark.parametrize("profile", [UiProfile.STANDARD, UiProfile.RESEARCH])
def test_legacy_project_load_and_resave_keep_values_and_original_method(
        main_window, tmp_path, monkeypatch, profile):
    main_window._apply_ui_profile_from_shell(profile)
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *_a: pytest.fail("project load failed"))
    # Preparation is covered separately. This test isolates restoration and
    # persistence of already computed values without starting new analyses.
    monkeypatch.setattr(main_window, "_request_raw_finite_strain_cache", lambda *_a: None)
    monkeypatch.setattr(main_window, "_prewarm_corrected_results_cache", lambda *_a: None)
    original = tmp_path / "old.dicproj"
    result = _saved_result()
    ProjectFile.save(str(original), preset=_legacy_preset(main_window),
                     results=[result], source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    original_bytes = original.read_bytes()
    loaded = ProjectFile.load(str(original))
    main_window._loading_project_path = str(original)
    main_window._on_project_loaded(loaded)
    assert len(main_window._results) == 1
    assert main_window._analysis_params.method == "OpticalFlow"
    assert main_window._analysis_params.lk_max_iter == 55
    assert main_window._build_current_params().method == "TplMatch"
    assert "Lucas-Kanade" in main_window.statusBar().currentMessage()
    preset = main_window._project_preset_dict()
    assert preset["method"] == "OpticalFlow"
    assert preset["lk_max_iter"] == 55
    resaved = tmp_path / "resaved.dicproj"
    ProjectFile.save(str(resaved), preset=preset, results=main_window._results,
                     source_path="", source_mode="folder",
                     reference_frame=main_window._reference_frame)
    restored = ProjectFile.load(str(resaved))
    assert restored.preset["method"] == "OpticalFlow"
    for field in ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
        np.testing.assert_array_equal(getattr(restored.results[0], field),
                                      getattr(result, field))
    assert original.read_bytes() == original_bytes


@pytest.mark.parametrize("research", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_batch_never_reinterprets_retired_method(research, override):
    panel = SimpleNamespace(
        _override_preset={"method": "OpticalFlow"} if override else None,
        _params_provider=lambda: DICParameters(method="OpticalFlow"),
        _research_features_enabled=lambda: research,
    )
    with pytest.raises(RetiredDICMethodError):
        BatchAnalysisPanel._resolve_params(panel)


def test_batch_preset_rejection_keeps_previous_settings(app, tmp_path, monkeypatch):
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    original = {"method": "TplMatch", "subset_size": 21}
    panel._override_preset = original
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"method": "OpticalFlow"}), encoding="utf8")
    messages = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: messages.append(msg))
    try:
        panel._on_load_batch_preset()
        assert panel._override_preset is original
        assert len(messages) == 1 and "ZNCC" in messages[0]
    finally:
        panel.close()
        panel.deleteLater()


@pytest.mark.parametrize("language", ["ja", "en"])
def test_retired_method_has_translated_recovery_message(language):
    previous = get_language()
    set_language(language)
    try:
        message = user_error_message(RetiredDICMethodError(), context=LOAD_SETTINGS)
        assert "ZNCC" in message and len(message.splitlines()) == 2
        assert ("廃止" in message) if language == "ja" else ("removed" in message)
    finally:
        set_language(previous)
