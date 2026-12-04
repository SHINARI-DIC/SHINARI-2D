"""Standard analysis always uses the incremental initial guess.

Since 2026-11-10 standard analysis carries the previous solution over in ZNCC
with every subpixel method and hides the checkbox; the research profile shows
it, on by default, and can turn it off. The checkbox keeps the research choice
across profile switches. It replaced the retired adaptive reference update
(2026-11-07); saved adaptive settings migrate to it for the next analysis while
saved lineage is kept.
"""
from __future__ import annotations

import copy
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QFileDialog, QMessageBox, QScrollArea

from src.core.dic_engine import DICParameters, DICResult
from src.core.io_handler import ProjectFile
from src.gui.batch_panel import BatchAnalysisPanel, _params_to_picklable_dict
from src.gui.ui_profile import UiProfile
from src.i18n import get_language, set_language


METHODS = ["parabola", "gaussian", "icgn"]


@pytest.fixture
def readable_render_font(app):
    """Provide real glyphs only for the six offscreen rendering cases."""
    previous_app_font = QFont(app.font())
    registered_ids = []

    def supported_font():
        families = QFontDatabase.families()
        preferred = ["Meiryo", "Yu Gothic UI", "Yu Gothic", "MS Gothic",
                     "Noto Sans CJK JP", previous_app_font.family()]
        ordered = list(dict.fromkeys(preferred + families))
        for family in ordered:
            if family not in families:
                continue
            font = QFont(previous_app_font)
            font.setFamily(family)
            metrics = QFontMetrics(font)
            if metrics.inFont("A") and metrics.inFont("適"):
                return font
        return None

    try:
        font = supported_font()
        if font is None:
            windows_root = Path(os.environ.get("SystemRoot") or
                                os.environ.get("WINDIR") or r"C:\Windows")
            assert windows_root.is_absolute() and not str(windows_root).startswith("\\\\")
            fonts_dir = (windows_root / "Fonts").resolve()
            for filename in ("meiryo.ttc", "segoeui.ttf"):
                path = (fonts_dir / filename).resolve()
                assert path.is_relative_to(fonts_dir)
                if not path.is_file():
                    continue
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id >= 0:
                    registered_ids.append(font_id)
                font = supported_font()
                if font is not None:
                    break
        assert font is not None, "A font with Latin and Japanese glyphs is required for visual review"
        app.setFont(font)
        assert QFontMetrics(app.font()).inFont("A")
        assert QFontMetrics(app.font()).inFont("適")

        @contextmanager
        def apply_to(window):
            previous_window_font = QFont(window.font())
            try:
                window.setFont(font)
                assert QFontMetrics(window.font()).inFont("A")
                assert QFontMetrics(window.font()).inFont("適")
                yield
            finally:
                window.setFont(previous_window_font)

        yield apply_to
    finally:
        app.setFont(previous_app_font)
        for font_id in reversed(registered_ids):
            assert QFontDatabase.removeApplicationFont(font_id)


def _select(window, subpixel, profile=UiProfile.STANDARD):
    window._apply_ui_profile_from_shell(profile)
    window._combo_method.setCurrentIndex(window._combo_method.findData("TplMatch"))
    window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData(subpixel))


def _assert_standard(window):
    """Standard analysis: ZNCC carry-over, research settings off, rows hidden."""
    params = window._build_current_params()
    assert params.method == "TplMatch"
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False
    assert params.update_reference is False
    assert params.global_motion_comp is False
    assert params.preprocess_static_layer is False
    assert params.displacement_smoothing_sigma == 0
    assert params.strain_source == "grid"
    assert "progressive_subset" not in params.extra
    assert window._preset_dict()["fixed_reference_carryover"] is True
    assert window._chk_carryover.isHidden()
    assert not window._chk_carryover.isEnabled()
    assert not window._param_form.isRowVisible(window._chk_carryover)
    assert window._chk_update_ref.isHidden()
    assert window._chk_global_motion.isHidden()
    assert window._mudic_group.isHidden()
    return params


@pytest.mark.parametrize("subpixel", METHODS)
def test_standard_always_carries_over_whatever_the_hidden_checkbox_holds(main_window, subpixel):
    _select(main_window, subpixel)
    # A new window starts with the checkbox on.
    assert main_window._chk_carryover.isChecked()
    params = _assert_standard(main_window)
    assert params.subpixel_method == subpixel
    batch = main_window._batch_panel._resolve_params()
    assert _params_to_picklable_dict(batch) == _params_to_picklable_dict(params)
    main_window._chk_carryover.setChecked(False)
    params = _assert_standard(main_window)
    assert params.subpixel_method == subpixel
    # The hidden checkbox keeps the value it was given; nothing rewrites it.
    assert not main_window._chk_carryover.isChecked()
    batch = main_window._batch_panel._resolve_params()
    assert _params_to_picklable_dict(batch) == _params_to_picklable_dict(params)
    assert main_window._lbl_search_centre.text().splitlines()[0] == (
        "探索中心: 前の画像で求めた位置")


@pytest.mark.parametrize("subpixel", METHODS)
def test_standard_saves_carryover_on_and_runs_old_and_off_presets_with_it(
        main_window, tmp_path, monkeypatch, subpixel):
    _select(main_window, subpixel)
    main_window._chk_carryover.setChecked(False)
    path = tmp_path / "carryover.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("preset I/O failed"))
    main_window._save_preset()
    saved = json.loads(path.read_text(encoding="utf8"))
    # The effective value is saved, not the hidden checkbox.
    assert saved["fixed_reference_carryover"] is True
    assert "adaptive_reference" not in saved
    assert saved["subpixel_method"] == subpixel
    # A preset without the key reads as OFF; standard analysis still carries over.
    assert main_window._apply_preset({})
    assert not main_window._chk_carryover.isChecked()
    _assert_standard(main_window)
    main_window._load_preset_path(path)
    assert main_window._chk_carryover.isChecked()
    params = _assert_standard(main_window)
    current_batch = main_window._batch_panel._resolve_params()
    main_window._batch_panel._override_preset = saved
    override_batch = main_window._batch_panel._resolve_params()
    main_window._batch_panel._override_preset = dict(saved, fixed_reference_carryover=False)
    off_batch = main_window._batch_panel._resolve_params()
    for actual in (current_batch, override_batch, off_batch):
        assert actual.fixed_reference_carryover and not actual.update_reference
        assert not actual.adaptive_reference
        assert actual.subpixel_method == subpixel
        assert actual.global_motion_comp is False
    assert params.subpixel_method == subpixel


@pytest.mark.parametrize("subpixel", METHODS)
def test_research_profile_shows_carryover_on_by_default_and_can_turn_it_off(
        main_window, subpixel):
    _select(main_window, subpixel, UiProfile.RESEARCH)
    box = main_window._chk_carryover
    assert box.isChecked()
    assert not box.isHidden() and box.isEnabled()
    assert main_window._param_form.isRowVisible(box)
    assert main_window._build_current_params().fixed_reference_carryover is True
    assert main_window._preset_dict()["fixed_reference_carryover"] is True
    box.setChecked(False)
    params = main_window._build_current_params()
    assert params.fixed_reference_carryover is False
    assert params.update_reference is False
    assert params.subpixel_method == subpixel
    assert main_window._preset_dict()["fixed_reference_carryover"] is False
    assert main_window._batch_panel._resolve_params().fixed_reference_carryover is False
    assert main_window._lbl_search_centre.text() == "探索中心: 初期位置"


@pytest.mark.parametrize("checked", [False, True])
def test_profile_switches_keep_the_research_carryover_choice(main_window, checked):
    _select(main_window, "parabola", UiProfile.RESEARCH)
    main_window._chk_carryover.setChecked(checked)
    for _ in range(2):
        main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
        _assert_standard(main_window)
        assert main_window._chk_carryover.isChecked() is checked
        main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
        assert main_window._chk_carryover.isChecked() is checked
        assert not main_window._chk_carryover.isHidden()
        assert main_window._chk_carryover.isEnabled()
        assert main_window._build_current_params().fixed_reference_carryover is checked


def test_old_settings_without_the_key_read_as_off_in_research_and_run_on_in_standard(
        main_window):
    _select(main_window, "gaussian", UiProfile.RESEARCH)
    old = main_window._preset_dict()
    old.pop("fixed_reference_carryover")
    assert main_window._chk_carryover.isChecked()
    assert main_window._apply_preset(old)
    assert not main_window._chk_carryover.isChecked()
    assert main_window._build_current_params().fixed_reference_carryover is False
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert not main_window._chk_carryover.isChecked()
    _assert_standard(main_window)
    assert main_window._apply_preset(old)
    _assert_standard(main_window)
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._build_current_params().fixed_reference_carryover is False


def test_progressive_analysis_starts_with_the_default_carryover(main_window, monkeypatch):
    # 1.19.0 asked to turn the default carry-over off; since 1.20.0 the two
    # run together and neither choice is rewritten. Since 1.25.0 the
    # combination may also run on the GPU, so the panel no longer says CPU.
    from src.gui import app_window as aw

    _select(main_window, "parabola", UiProfile.RESEARCH)
    assert main_window._carryover_enabled()
    main_window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    device_help = main_window._progressive_subset_panel.compatibility_label
    assert device_help.text() == "ZNCC・固定参照で使用できます。"
    assert "大きいサブセットから順に照合します" in device_help.toolTip()
    assert "GPUは、対応条件" in device_help.toolTip()
    assert "CPU" not in device_help.text() + device_help.toolTip()
    main_window._chk_carryover.setChecked(False)
    assert "放物線・ガウス・IC-GNから選びます" in device_help.toolTip()
    main_window._chk_carryover.setChecked(True)
    assert "大きいサブセットから順に照合します" in device_help.toolTip()
    warnings, created = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_k: warnings.append(args))

    class _Signal:
        def connect(self, _slot):
            pass

    class _Worker:
        def __init__(self, _loader, params, **_kwargs):
            created.append(params)
            for name in ("progress", "frame_count", "frame_ready", "status",
                         "input_notice", "cpu_parallel_planned",
                         "analysis_done", "error", "finished"):
                setattr(self, name, _Signal())

        def start(self):
            pass

        def isRunning(self):
            return False

    monkeypatch.setattr(aw, "AnalysisThread", _Worker)
    try:
        main_window._start_dic_analysis()
    finally:
        main_window._thread = None
        main_window._analysis_in_progress = False
        main_window._set_param_widgets_enabled(True)
        if main_window._busy is not None:
            main_window._busy.hide_busy()
    assert warnings == []
    assert len(created) == 1
    params = created[0]
    assert params.fixed_reference_carryover and not params.update_reference
    assert params.extra["progressive_subset"]["enabled"] is True
    assert main_window._chk_carryover.isChecked()
    assert main_window._progressive_subset_panel.enabled_checkbox.isChecked()


@pytest.mark.parametrize("carry", [True, False])
def test_progressive_radius_beyond_search_range_names_both_fields(
        main_window, monkeypatch, carry):
    # The largest local search radius (12 px by default) may not exceed the
    # search range. Since 1.20.0 the single and batch starts name both fields
    # instead of the generic text about an unreadable settings file.
    from src.gui import app_window as aw
    from src.gui.user_errors import LOAD_SETTINGS, user_error_message

    _select(main_window, "parabola", UiProfile.RESEARCH)
    main_window._chk_carryover.setChecked(carry)
    main_window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    main_window._spin_search.setValue(10)
    warnings, created = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_k: warnings.append(args))
    monkeypatch.setattr(aw, "AnalysisThread", lambda *args, **_k: created.append(args))
    main_window._start_dic_analysis()
    assert created == []
    assert len(warnings) == 1
    message = warnings[0][2]
    assert "［局所探索半径:］" in message and "［探索範囲:］" in message
    assert "ファイル" not in message
    with pytest.raises(ValueError) as caught:
        main_window._build_batch_params()
    assert user_error_message(caught.value, context=LOAD_SETTINGS) == message
    assert main_window._spin_search.value() == 10
    assert main_window._chk_carryover.isChecked() is carry


def test_subset_comparison_ignores_the_progressive_choice(main_window):
    _select(main_window, "parabola", UiProfile.RESEARCH)
    main_window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    params = main_window._build_current_params()
    assert params.fixed_reference_carryover is True
    assert params.extra["progressive_subset"]["enabled"] is True
    # The comparison never uses progressive matching, so it leaves the choice
    # out and still starts when its radii do not fit the search range.
    base = main_window._build_optimizer_base_params()
    assert "progressive_subset" not in base.extra
    assert base.fixed_reference_carryover is True
    main_window._spin_search.setValue(10)
    with pytest.raises(ValueError, match="search_range"):
        main_window._build_current_params()
    base = main_window._build_optimizer_base_params()
    assert "progressive_subset" not in base.extra
    assert base.search_range == 10


def test_research_batch_runs_progressive_analysis_with_the_default_carryover(main_window):
    _select(main_window, "parabola", UiProfile.RESEARCH)
    main_window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    params = main_window._batch_panel._resolve_params()
    assert params.fixed_reference_carryover is True
    assert params.extra["progressive_subset"]["enabled"] is True
    main_window._chk_carryover.setChecked(False)
    params = main_window._batch_panel._resolve_params()
    assert params.fixed_reference_carryover is False
    assert params.extra["progressive_subset"]["enabled"] is True
    # Standard analysis drops progressive analysis and carries over.
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    params = main_window._batch_panel._resolve_params()
    assert params.fixed_reference_carryover is True
    assert "progressive_subset" not in params.extra


def test_research_batch_names_the_sequential_update_that_blocks_progressive_analysis(
        main_window):
    from src.gui.batch_panel import _BatchInputValidationError
    from src.i18n import tr

    _select(main_window, "icgn", UiProfile.RESEARCH)
    main_window._chk_update_ref.setChecked(True)
    assert main_window._update_reference_enabled()
    assert not main_window._carryover_enabled()
    main_window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    with pytest.raises(_BatchInputValidationError) as caught:
        main_window._batch_panel._resolve_params()
    assert str(caught.value) == tr(
        "段階的解析には固定参照が必要です。\n［逐次参照更新］をOFFにしてください。")
    assert main_window._chk_update_ref.isChecked()
    assert main_window._progressive_subset_panel.enabled_checkbox.isChecked()


@pytest.mark.parametrize("subpixel", METHODS)
@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_preserves_carryover_but_disables_other_research_settings(
        subpixel, override):
    original = DICParameters(
        fixed_reference_carryover=True, global_motion_comp=True, subpixel_method=subpixel,
        displacement_smoothing_sigma=2, preprocess_static_layer=True,
        strain_source="icgn_affine" if subpixel == "icgn" else "grid")
    saved = _params_to_picklable_dict(original)
    before = copy.deepcopy(saved)
    panel = SimpleNamespace(
        _override_preset=saved if override else None,
        _params_provider=lambda: original,
        _research_features_enabled=lambda: False)
    params = BatchAnalysisPanel._resolve_params(panel)
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False
    assert params.subpixel_method == subpixel
    assert params.update_reference is False
    assert params.global_motion_comp is False
    assert params.preprocess_static_layer is False
    assert params.displacement_smoothing_sigma == 0
    assert params.strain_source == "grid"
    assert "progressive_subset" not in params.extra
    assert saved == before
    assert original.fixed_reference_carryover and original.global_motion_comp


@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_disables_progressive_and_carries_over_instead(override):
    # Progressive matching is a research-only choice; standard analysis drops
    # it and carries over.
    original = DICParameters(extra={"progressive_subset": {"enabled": True}})
    saved = _params_to_picklable_dict(original)
    before = copy.deepcopy(saved)
    panel = SimpleNamespace(
        _override_preset=saved if override else None,
        _params_provider=lambda: original,
        _research_features_enabled=lambda: False)
    params = BatchAnalysisPanel._resolve_params(panel)
    assert params.method == "TplMatch"
    assert params.adaptive_reference is False
    assert params.fixed_reference_carryover is True
    assert params.update_reference is False
    assert params.global_motion_comp is False
    assert "progressive_subset" not in params.extra
    assert saved == before
    assert _params_to_picklable_dict(original) == before


@pytest.mark.parametrize("saved", [
    {"fixed_reference_carryover": False},
    {"method": "muDIC", "update_reference": True, "fixed_reference_carryover": False},
    {"method": "muDIC", "adaptive_reference": True, "update_reference": True,
     "fixed_reference_carryover": True},
    {},
], ids=["zncc-off", "mudic-sequential", "mudic-flags", "no-key"])
@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_carries_over_off_non_zncc_and_old_settings(saved, override):
    before = copy.deepcopy(saved)
    original = DICParameters(**saved)

    def resolve(research):
        return BatchAnalysisPanel._resolve_params(SimpleNamespace(
            _override_preset=saved if override else None,
            _params_provider=lambda: original,
            _research_features_enabled=lambda: research))

    params = resolve(False)
    assert params.method == "TplMatch"
    assert params.fixed_reference_carryover is True
    assert params.adaptive_reference is False
    assert params.update_reference is False
    # The research profile keeps each saved choice; only ZNCC can carry over.
    research = resolve(True)
    assert research.method == saved.get("method", "TplMatch")
    assert research.fixed_reference_carryover is bool(
        saved.get("method", "TplMatch") == "TplMatch"
        and saved.get("fixed_reference_carryover", False))
    assert saved == before


@pytest.mark.parametrize("override", [False, True])
def test_standard_batch_keeps_carryover_and_drops_progressive_from_the_combination(override):
    # A research preset may combine both (1.20.0); the standard batch keeps
    # only the incremental initial guess.
    original = DICParameters(
        subset_size=21, search_range=12, fixed_reference_carryover=True,
        subpixel_method="icgn",
        extra={"progressive_subset": {"enabled": True, "start_subset_size": 33,
                                      "subset_step": 4, "refine_search_radii": [4, 8, 12]}})
    saved = _params_to_picklable_dict(original)
    before = copy.deepcopy(saved)
    panel = SimpleNamespace(
        _override_preset=saved if override else None,
        _params_provider=lambda: original,
        _research_features_enabled=lambda: False)
    params = BatchAnalysisPanel._resolve_params(panel)
    assert params.fixed_reference_carryover is True
    assert params.subpixel_method == "icgn"
    assert params.update_reference is False and params.adaptive_reference is False
    assert "progressive_subset" not in params.extra
    assert saved == before
    assert _params_to_picklable_dict(original) == before


@pytest.mark.parametrize("carry", [True, False])
@pytest.mark.parametrize("subpixel", METHODS)
def test_standard_project_keeps_saved_analysis_and_carries_over_next(
        main_window, tmp_path, monkeypatch, subpixel, carry):
    _select(main_window, subpixel, UiProfile.RESEARCH)
    main_window._chk_carryover.setChecked(carry)
    main_window._chk_global_motion.setChecked(True)
    saved_preset = main_window._preset_dict()
    gx, gy = np.meshgrid(np.arange(3.) * 10 + 20, np.arange(3.) * 10 + 20)
    z = np.zeros((3, 3))
    result = DICResult(displacements=np.stack((gx*.01, gy*.02), -1),
                       correlation=z+.95, exx=z+.01, eyy=z+.02,
                       exy=z.copy(), grid_x=gx, grid_y=gy)
    path = tmp_path / "research.dicproj"
    ProjectFile.save(str(path), preset=saved_preset, results=[result],
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    original_bytes = path.read_bytes()
    _select(main_window, "parabola")
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("project load failed"))
    monkeypatch.setattr(main_window, "_request_raw_finite_strain_cache", lambda *_a: None)
    monkeypatch.setattr(main_window, "_prewarm_corrected_results_cache", lambda *_a: None)
    main_window._loading_project_path = str(path)
    main_window._on_project_loaded(ProjectFile.load(str(path)))
    params = _assert_standard(main_window)
    assert params.subpixel_method == subpixel
    assert main_window._chk_carryover.isChecked() is carry
    # The saved analysis keeps its own settings; only the next one carries over.
    assert main_window._analysis_params.fixed_reference_carryover is carry
    assert main_window._analysis_params.global_motion_comp is True
    assert main_window._analysis_preset_snapshot == saved_preset
    project = main_window._project_preset_dict()
    assert project["global_motion_comp"] is True
    assert project["fixed_reference_carryover"] is carry
    for field in ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y"):
        np.testing.assert_array_equal(getattr(main_window._results[0], field),
                                      getattr(result, field))
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("subpixel", METHODS)
def test_research_profile_switch_preserves_carryover_and_keeps_other_controls_research_only(
        main_window, subpixel):
    _select(main_window, subpixel, UiProfile.RESEARCH)
    main_window._chk_carryover.setChecked(True)
    main_window._chk_global_motion.setChecked(True)
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    _assert_standard(main_window)
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    params = main_window._build_current_params()
    assert params.fixed_reference_carryover and params.global_motion_comp
    # Offered with every method in research; choosing it would select IC-GN.
    assert not main_window._chk_update_ref.isHidden()
    assert main_window._combo_subpixel.currentData() == subpixel
    main_window._combo_method.setCurrentIndex(main_window._combo_method.findData("muDIC"))
    assert main_window._chk_carryover.isHidden()
    assert not main_window._chk_carryover.isEnabled()
    assert main_window._build_current_params().fixed_reference_carryover is False
    assert not main_window._chk_update_ref.isHidden()
    assert main_window._chk_update_ref.isEnabled()


def test_standard_carries_over_beside_a_dormant_mudic_reference_without_later_loss(main_window):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert main_window._apply_preset(dict(method="muDIC", update_reference=True))
    for subpixel in METHODS:
        main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData(subpixel))
        _assert_standard(main_window)
    # The research profile gets its muDIC sequential setting back unchanged.
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    params = main_window._build_current_params()
    assert params.method == "muDIC" and params.update_reference is True
    assert params.fixed_reference_carryover is False


@pytest.mark.parametrize("subpixel", METHODS)
def test_research_carryover_control_remains_locked_during_analysis(main_window, monkeypatch, subpixel):
    _select(main_window, subpixel, UiProfile.RESEARCH)
    monkeypatch.setattr(main_window, "_analysis_in_progress", True, raising=False)
    try:
        main_window._set_param_widgets_enabled(False)
        assert not main_window._chk_carryover.isEnabled()
        main_window._apply_ui_profile_visibility()
        assert not main_window._chk_carryover.isEnabled()
    finally:
        main_window._analysis_in_progress = False
        main_window._set_param_widgets_enabled(True)
    main_window._update_method_dependent_visibility()
    assert main_window._chk_carryover.isEnabled()
    # The end of an analysis in standard analysis leaves the hidden control off.
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    main_window._set_param_widgets_enabled(True)
    main_window._update_method_dependent_visibility()
    _assert_standard(main_window)


@pytest.mark.parametrize("subpixel", METHODS)
def test_carryover_only_batch_allows_standard_switch_while_research_choices_block(
        main_window, monkeypatch, subpixel):
    _select(main_window, subpixel, UiProfile.RESEARCH)
    params = DICParameters(subpixel_method=subpixel, fixed_reference_carryover=True)
    monkeypatch.setattr(main_window._batch_panel, "_thread", SimpleNamespace(
        _params=params, _extra_preset={}))
    assert not main_window._batch_panel.active_run_uses_research_features()
    assert main_window._standard_profile_switch_block_reason() == ""
    params.global_motion_comp = True
    assert main_window._batch_panel.active_run_uses_research_features()
    assert main_window._standard_profile_switch_block_reason()
    # Standard analysis cannot run without carry-over, a research-only choice.
    params.global_motion_comp = False
    params.fixed_reference_carryover = False
    assert main_window._batch_panel.active_run_uses_research_features()
    assert main_window._standard_profile_switch_block_reason()
    # Restore the QObject-owned worker slot before MainWindow teardown.
    monkeypatch.setattr(main_window._batch_panel, "_thread", None)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("subpixel", METHODS)
def test_research_carryover_is_reachable_at_820_by_620(
        app, tmp_path, monkeypatch, subpixel, language, readable_render_font):
    from src.gui.app_window import MainWindow

    previous = get_language()
    set_language(language)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    main_window = MainWindow()
    try:
        with readable_render_font(main_window):
            _select(main_window, subpixel, UiProfile.RESEARCH)
            main_window.resize(820, 620)
            main_window.show()
            main_window._main_splitter.setSizes([270, 550])
            main_window._tabs_panel.setCurrentIndex(2)
            app.processEvents()
            assert (main_window.width(), main_window.height()) == (820, 620)
            scroll = main_window._tabs_panel.widget(2)
            assert isinstance(scroll, QScrollArea)
            assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
            assert scroll.horizontalScrollBar().maximum() == 0
            control = main_window._chk_carryover
            # A label wrapped to two lines after the first scroll changes the
            # height, so scroll again once the layout has settled.
            for _ in range(2):
                scroll.ensureWidgetVisible(control)
                app.processEvents()
            assert control.isVisible() and control.isEnabled()
            rect = control.rect()
            rect.moveTopLeft(control.mapTo(scroll.viewport(), rect.topLeft()))
            assert scroll.viewport().rect().contains(rect)
            assert main_window.grab().save(str(tmp_path / f"research_carryover_{subpixel}_{language}.png"))
    finally:
        main_window._shell_force_close = True
        assert main_window.close()
        main_window.deleteLater()
        app.processEvents()
        set_language(previous)

# ----------------------------------------------------------------------
# Saved adaptive reference settings (retired 2026-11-07) migrate to carry-over
# ----------------------------------------------------------------------

@pytest.mark.parametrize("subpixel", METHODS)
def test_saved_adaptive_preset_loads_as_carryover_with_one_notice(
        main_window, tmp_path, monkeypatch, subpixel):
    _select(main_window, subpixel)
    legacy = dict(main_window._preset_dict(), adaptive_reference=True,
                  update_reference=True)
    legacy.pop("fixed_reference_carryover")
    path = tmp_path / "legacy_adaptive.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    original = path.read_bytes()
    shown = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _parent, _title, text, *_a, **_k: shown.append(text))
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("preset load failed"))
    main_window._load_preset_path(path)
    params = _assert_standard(main_window)
    assert params.subpixel_method == subpixel
    assert main_window._chk_carryover.isChecked()
    assert len(shown) == 1 and "適応参照更新は廃止しました" in shown[0]
    assert path.read_bytes() == original
    # The batch override reads the same saved file without rewriting it.
    main_window._batch_panel._override_preset = json.loads(original)
    batch = main_window._batch_panel._resolve_params()
    assert batch.fixed_reference_carryover and not batch.adaptive_reference
    assert not batch.update_reference
    assert json.loads(original)["adaptive_reference"] is True


def test_saved_adaptive_project_keeps_lineage_but_next_analysis_carries_over(
        main_window, tmp_path, monkeypatch):
    _select(main_window, "icgn")
    preset = dict(main_window._preset_dict(), adaptive_reference=True)
    preset.pop("fixed_reference_carryover")
    gx, gy = np.meshgrid(np.arange(3.) * 10 + 20, np.arange(3.) * 10 + 20)
    z = np.zeros((3, 3))
    result = DICResult(displacements=np.stack((gx*.01, gy*.02), -1),
                       correlation=z+.95, exx=z+.01, eyy=z+.02,
                       exy=z.copy(), grid_x=gx, grid_y=gy)
    path = tmp_path / "adaptive.dicproj"
    ProjectFile.save(str(path), preset=preset, results=[result],
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    original_bytes = path.read_bytes()
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: pytest.fail("project load failed"))
    monkeypatch.setattr(main_window, "_request_raw_finite_strain_cache", lambda *_a: None)
    monkeypatch.setattr(main_window, "_prewarm_corrected_results_cache", lambda *_a: None)
    main_window._loading_project_path = str(path)
    main_window._on_project_loaded(ProjectFile.load(str(path)))
    _assert_standard(main_window)
    assert main_window._last_preset_legacy_adaptive
    # The saved result keeps its own lineage: it was analysed with adaptive updates.
    assert main_window._analysis_params.adaptive_reference is True
    assert main_window._analysis_params.fixed_reference_carryover is False
    assert main_window._analysis_preset_snapshot["adaptive_reference"] is True
    assert path.read_bytes() == original_bytes
    # Saving without a new analysis keeps that lineage, also after reopening.
    project_preset = main_window._project_preset_dict()
    assert project_preset["adaptive_reference"] is True
    assert project_preset["fixed_reference_carryover"] is False
    resaved = tmp_path / "resaved.dicproj"
    ProjectFile.save(str(resaved), preset=project_preset, results=main_window._results,
                     source_path="", source_mode="folder",
                     reference_frame=np.zeros((64, 64, 3), np.uint8))
    main_window._loading_project_path = str(resaved)
    main_window._on_project_loaded(ProjectFile.load(str(resaved)))
    assert main_window._analysis_params.adaptive_reference is True
    assert main_window._analysis_params.fixed_reference_carryover is False
    _assert_standard(main_window)


def test_retired_sequential_peak_fit_now_migrates_to_carryover(main_window, monkeypatch):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    assert main_window._apply_preset(dict(method="TplMatch", subpixel_method="gaussian",
                                          update_reference=True))
    assert main_window._last_preset_legacy_reference
    params = _assert_standard(main_window)
    assert params.subpixel_method == "gaussian"
