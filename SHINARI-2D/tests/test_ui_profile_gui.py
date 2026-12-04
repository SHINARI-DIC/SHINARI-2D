"""MainWindow と表示区分設定の軽量な接続回帰試験。"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
import pytest

from src.gui import ui_profile
from src.gui.app_window import MainWindow
from src.gui.ui_profile import UiFeature, UiProfile
from src.gui.user_errors import SAVE_FILE, user_error_message
from src.i18n import get_language, set_language, tr


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_live_switch_preserves_research_values_but_disables_effectively(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({
            "language": "ja",
            "theme": "shinari2d",
            "ui_profile": "research",
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    previous_language = get_language()
    set_language("ja")
    window = MainWindow()
    try:
        assert window._ui_profile_policy.profile is UiProfile.RESEARCH
        assert window._ui_profile_actions[UiProfile.RESEARCH].isChecked()
        assert window._ui_profile_actions[UiProfile.STANDARD].text() == "標準解析"
        assert window._ui_profile_actions[UiProfile.RESEARCH].text() == "研究モード"

        extra_widget = QWidget(window)
        window._register_ui_profile_widget(
            UiFeature.PROGRESSIVE_SUBSET, extra_widget,
        )
        assert extra_widget.isHidden() is False

        window._spin_subset.setValue(15)
        # Progressive analysis needs carry-over (on by default) turned off.
        window._chk_carryover.setChecked(False)
        window._progressive_subset_panel.set_from_preset({
            "enabled": True,
            "start_subset_size": 33,
            "subset_step": 4,
            "refine_search_radii": [4, 8, 12],
        })
        temporal = window._temporal_integration_panel.to_preset_value()
        temporal["parameters"].update({
            "enabled": True,
            "window_frames": 31,
            "cutoff_hz": 150.0,
        })
        assert window._temporal_integration_panel.set_from_preset(temporal)

        assert "progressive_subset" in window._build_current_params().extra
        assert window._preset_dict()["progressive_subset"]["enabled"] is True
        assert (
            window._preset_dict()["confidence_temporal_integration"]
            ["parameters"]["enabled"]
            is True
        )
        assert window._progressive_subset_panel.isHidden() is False
        assert window._temporal_integration_panel.isHidden() is False
        # The display choice waits for a calculated estimate.
        assert window._combo_display_mode.findData("heatmap_temporal_p") == -1
        assert window._stage3_group.isHidden() is False
        assert window._act_open_stage3_result.isVisible()
        assert window._ui_profile_widgets[UiFeature.ADVANCED_OPTIMIZATION] == [
            window._stage3_group,
            window._act_open_stage3_result,
        ]

        changed: list[str] = []
        window.ui_profile_changed.connect(changed.append)
        window._ui_profile_actions[UiProfile.STANDARD].trigger()

        assert window._ui_profile_policy.profile is UiProfile.STANDARD
        assert extra_widget.isHidden() is True
        assert changed == ["standard"]
        assert window._progressive_subset_panel.isHidden() is True
        assert window._temporal_integration_panel.isHidden() is True
        assert window._combo_display_mode.findData("heatmap_temporal_p") == -1
        assert window._stage3_group.isHidden() is True
        assert not window._act_open_stage3_result.isVisible()
        assert window._build_practical_opt_config().subset_min == int(
            window._popt_subset_min.value())
        assert window._popt_btn_run.isHidden() is False
        assert window._btn_optimizer_graph.isHidden() is False
        assert "progressive_subset" not in window._build_current_params().extra
        assert window._preset_dict()["progressive_subset"]["enabled"] is False
        standard_temporal = window._preset_dict()[
            "confidence_temporal_integration"
        ]["parameters"]
        assert standard_temporal["enabled"] is False
        assert standard_temporal["window_frames"] == 31
        assert standard_temporal["cutoff_hz"] == 150.0

        # 標準解析で無効化するのは外へ渡す実効値だけで、研究設定値は保持する。
        assert window._progressive_subset_panel.to_preset_value()["enabled"] is True
        assert (
            window._temporal_integration_panel.to_preset_value()
            ["parameters"]["enabled"]
            is True
        )

        # 表示選択を介さない直接呼出しでも、標準解析は元の解析結果を選ぶ。
        raw_sentinel = object()
        assert window._select_result_for_mode_base(
            raw_sentinel, "heatmap_temporal_p",
        ) is raw_sentinel
        window._combo_display_mode.addItem(
            "hidden temporal mode", "heatmap_temporal_p",
        )
        window._combo_display_mode.setCurrentIndex(
            window._combo_display_mode.findData("heatmap_temporal_p")
        )
        assert window._selected_display_mode() == "heatmap_raw"

        # 一括解析用プリセットでも、標準解析では研究機能を無効にする。
        override = window._preset_dict()
        # A research preset with progressive analysis has carry-over off.
        override["fixed_reference_carryover"] = False
        override["progressive_subset"] = (
            window._progressive_subset_panel.to_preset_value()
        )
        override["confidence_temporal_integration"] = (
            window._temporal_integration_panel.to_preset_value()
        )
        window._batch_panel._override_preset = override
        assert "progressive_subset" not in (
            window._batch_panel._resolve_params().extra
        )
        batch_extra = window._batch_panel._resolve_extra_preset()
        assert batch_extra is not None
        assert batch_extra["progressive_subset"]["enabled"] is False
        batch_temporal = batch_extra[
            "confidence_temporal_integration"
        ]["parameters"]
        assert batch_temporal["enabled"] is False
        assert batch_temporal["window_frames"] == 31
        assert batch_temporal["cutoff_hz"] == 150.0
        assert "ui_profile" not in window._preset_dict()
        assert "ui_profile" not in window._project_preset_dict()

        stored = json.loads(pref.read_text(encoding="utf-8"))
        assert stored["ui_profile"] == "standard"
        assert stored["language"] == "ja"
        assert stored["theme"] == "shinari2d"

        window._ui_profile_actions[UiProfile.RESEARCH].trigger()
        assert changed == ["standard", "research"]
        assert window._stage3_group.isHidden() is False
        assert window._act_open_stage3_result.isVisible()
        assert "progressive_subset" in window._build_current_params().extra
        assert window._preset_dict()["progressive_subset"]["enabled"] is True
        assert (
            window._preset_dict()["confidence_temporal_integration"]
            ["parameters"]["enabled"]
            is True
        )
        assert (
            window._batch_panel._resolve_params().extra
            ["progressive_subset"]["enabled"]
            is True
        )
        assert (
            window._batch_panel._resolve_extra_preset()
            ["confidence_temporal_integration"]["parameters"]["enabled"]
            is True
        )
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
        set_language(previous_language)


def test_missing_preference_defaults_to_standard_and_hides_research_features(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    monkeypatch.setattr(
        ui_profile, "_PREF_PATH", tmp_path / "missing" / "app_preferences.json",
    )
    window = MainWindow()
    try:
        extra_widget = QWidget(window)
        window._register_ui_profile_widget(
            UiFeature.CONFIDENCE_TEMPORAL_INTEGRATION, extra_widget,
        )
        assert window._ui_profile_policy.profile is UiProfile.STANDARD
        assert window._ui_profile_actions[UiProfile.STANDARD].isChecked()
        assert extra_widget.isHidden() is True
        assert window._progressive_subset_panel.isHidden() is True
        assert window._temporal_integration_panel.isHidden() is True
        assert window._combo_display_mode.findData("heatmap_temporal_p") == -1
        assert window._stage3_group.isHidden() is True
        assert not window._act_open_stage3_result.isVisible()
        assert window._popt_btn_run.isHidden() is False
        assert window._btn_optimizer_graph.isHidden() is False
        assert "研究モード" in window._stage3_start_preflight_reason()
        assert window._preset_dict()["progressive_subset"]["enabled"] is False
        assert (
            window._preset_dict()["confidence_temporal_integration"]
            ["parameters"]["enabled"]
            is False
        )
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_standard_preset_keeps_lab_values_without_applying_them(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "standard"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    window = MainWindow()
    try:
        assert window._apply_preset({
            "method": "muDIC",
            "update_reference": True,
            "global_motion_comp": True,
            "adaptive_reference": True,
            "fixed_reference_carryover": True,
            "displacement_smoothing_sigma": 3.0,
            "preprocess_static_layer": True,
            "subpixel_method": "icgn",
            "strain_source": "icgn_affine",
            "incompressibility_enabled": True,
            "incompressibility_formula": "finite",
        })

        assert window._combo_method.currentData() == "TplMatch"
        assert window._lab_method_value == "muDIC"
        assert window._combo_method.count() == 1
        assert window._chk_update_ref.isHidden()
        assert window._chk_global_motion.isHidden()
        # Standard analysis always carries over, so the choice is hidden.
        assert window._chk_carryover.isHidden()
        assert window._spin_disp_smooth.isHidden()
        assert window._chk_ghost.isHidden()
        assert window._combo_strain_source.isHidden()
        assert window._mudic_group.isHidden()
        assert window._incompressibility_group.isHidden()
        params = window._build_current_params()
        assert params.method == "TplMatch"
        assert params.update_reference is False
        assert params.global_motion_comp is False
        assert params.adaptive_reference is False
        assert params.fixed_reference_carryover is True
        assert params.displacement_smoothing_sigma == 0.0
        assert params.preprocess_static_layer is False
        assert params.strain_source == "grid"
        assert window._incompressibility_mode() is None
        standard_preset = window._preset_dict()
        assert standard_preset["method"] == "TplMatch"
        assert standard_preset["update_reference"] is False
        assert standard_preset["global_motion_comp"] is False
        assert standard_preset["fixed_reference_carryover"] is True
        assert "adaptive_reference" not in standard_preset
        assert standard_preset["displacement_smoothing_sigma"] == 0.0
        assert standard_preset["preprocess_static_layer"] is False
        assert standard_preset["strain_source"] == "grid"
        assert standard_preset["incompressibility_enabled"] is False

        window._ui_profile_actions[UiProfile.RESEARCH].trigger()
        assert [
            window._combo_method.itemData(i)
            for i in range(window._combo_method.count())
        ] == ["TplMatch", "muDIC"]
        assert not window._chk_update_ref.isHidden()
        assert not window._chk_global_motion.isHidden()
        # Restored muDIC has no carry-over operation.
        assert window._chk_carryover.isHidden()
        assert not window._spin_disp_smooth.isHidden()
        assert not window._chk_ghost.isHidden()
        assert not window._incompressibility_group.isHidden()
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("muDIC")
        )
        assert not window._mudic_group.isHidden()
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("TplMatch")
        )
        assert not window._combo_strain_source.isHidden()
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("muDIC")
        )
        params = window._build_current_params()
        assert params.method == "muDIC"
        assert params.update_reference is True
        assert params.global_motion_comp is False
        assert params.adaptive_reference is False
        assert params.fixed_reference_carryover is False
        assert params.displacement_smoothing_sigma == pytest.approx(3.0)
        assert params.preprocess_static_layer is True
        assert params.strain_source == "grid"
        assert window._chk_update_ref.isEnabled()
        assert not window._chk_global_motion.isEnabled()
        assert not window._chk_carryover.isEnabled()
        assert window._incompressibility_mode() == "finite"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_lab_method_switch_keeps_reference_strategy_and_strain_source_valid(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "research"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    window = MainWindow()
    try:
        window._combo_subpixel.setCurrentIndex(
            window._combo_subpixel.findData("icgn")
        )
        window._combo_strain_source.setCurrentIndex(
            window._combo_strain_source.findData("icgn_affine")
        )

        window._chk_update_ref.setChecked(True)
        window._chk_global_motion.setChecked(True)
        assert window._chk_update_ref.isChecked()
        assert window._chk_global_motion.isChecked()
        window._chk_carryover.setChecked(True)
        assert not window._chk_update_ref.isChecked()
        assert window._chk_global_motion.isChecked()
        assert window._chk_carryover.isChecked()

        window._combo_method.setCurrentIndex(
            window._combo_method.findData("muDIC")
        )
        assert not window._chk_global_motion.isChecked()
        assert not window._chk_carryover.isChecked()
        assert not window._chk_global_motion.isEnabled()
        assert not window._chk_carryover.isEnabled()
        assert window._chk_update_ref.isEnabled()
        window._chk_update_ref.setChecked(True)
        mudic_params = window._build_current_params()
        assert mudic_params.update_reference is True
        assert mudic_params.global_motion_comp is False
        assert mudic_params.adaptive_reference is False
        assert mudic_params.fixed_reference_carryover is False
        assert mudic_params.strain_source == "grid"

        window._combo_method.setCurrentIndex(
            window._combo_method.findData("TplMatch")
        )
        tpl_params = window._build_current_params()
        assert window._chk_global_motion.isEnabled()
        assert window._chk_carryover.isEnabled()
        assert tpl_params.update_reference
        assert tpl_params.strain_source == "grid"
        assert not window._combo_strain_source.isEnabled()
        window._chk_update_ref.setChecked(False)
        assert window._combo_strain_source.isEnabled()
        assert window._build_current_params().strain_source == "icgn_affine"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_dic_tooltips_are_user_facing_and_wrapped(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    monkeypatch.setattr(
        ui_profile, "_PREF_PATH", tmp_path / "missing" / "app_preferences.json",
    )
    previous_language = get_language()
    set_language("ja")
    window = MainWindow()
    try:
        controls = (
            window._combo_method,
            window._spin_search,
            window._chk_update_ref,
            window._chk_global_motion,
            window._chk_carryover,
            window._spin_disp_smooth,
            window._spin_strain_window,
            window._combo_analysis_strain_measure,
            window._chk_disp_reg,
            window._spin_disp_reg_wavelength,
            window._spin_disp_reg_lambda,
            window._chk_ghost,
            window._spin_n_elx,
            window._spin_bspline,
            window._spin_seed,
            window._spin_mudic_tol,
            window._spin_mudic_max_iter,
            window._spin_contact_radius,
            window._spin_factor,
            window._btn_mudic_recommend,
            window._combo_subpixel,
            window._combo_icgn_interp,
            window._combo_icgn_shape,
            window._combo_strain_source,
            window._chk_incompressibility,
            window._combo_incomp_formula,
            window._chk_ref_avg,
            window._combo_ref_source,
            window._spin_ref_start,
            window._spin_ref_end,
            window._spin_ref_step,
            window._btn_ref_preview,
            window._spin_corr_threshold,
            window._combo_corr_degree,
            window._spin_corr_window,
            window._combo_overlay_cmap,
            window._btn_export_video,
            window._edit_snapshot_dir,
            window._combo_speed,
            window._slider_speed,
            window._lbl_playback_info,
            window._combo_strain_measure,
            window._btn_export_subset_csv,
            window._batch_panel._chk_csv,
            window._batch_panel._spin_workers,
        )
        banned = (
            "商用",
            "旧プリセット",
            "frame0",
            "np.gradient",
            "ZNSSD",
            "NMT",
            "GMC",
            "cv2",
            "hard gate",
            "target",
            "pair",
            "index",
            "wall-clock",
            "WYSIWYG",
        )
        for control in controls:
            tooltip = control.toolTip()
            assert tooltip
            assert not any(term in tooltip for term in banned)
            assert max(map(len, tooltip.splitlines())) <= 72
        mudic_form = window._mudic_group.layout()
        assert mudic_form.labelForField(window._spin_seed).text() == "各軸の評価点数:"
        assert mudic_form.labelForField(window._spin_mudic_tol).text() == "収束許容差:"
        assert mudic_form.labelForField(window._spin_factor).text() == "特徴分割数:"
        assert window._btn_mudic_recommend.text() == "設定目安を計算"
        visible_mudic_text = " ".join((
            mudic_form.labelForField(window._spin_seed).text(),
            mudic_form.labelForField(window._spin_mudic_tol).text(),
            mudic_form.labelForField(window._spin_factor).text(),
            window._btn_mudic_recommend.text(),
        ))
        assert not any(term in visible_mudic_text for term in (
            "seed", "tol", "factor", "推奨",
        ))
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
        set_language(previous_language)


def test_switch_to_research_refreshes_stage3_start_controls(
    tmp_path, monkeypatch,
) -> None:
    """Switching analysis mode refreshes the spatial comparison actions."""
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "standard"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    window = MainWindow()
    try:
        reason = "研究モードへ切り替えてください"
        monkeypatch.setattr(
            window, "_stage3_start_preflight_reason",
            lambda: "" if window._is_research_preview() else reason,
        )
        window._refresh_stage3_controls()
        assert not window._stage3_btn_start.isEnabled()
        historical_notice = "保存済みのサブセット比較を表示しています"
        window._popt_status.setText(historical_notice)

        window._ui_profile_actions[UiProfile.RESEARCH].trigger()

        assert window._stage3_btn_start.isEnabled()
        assert window._stage3_btn_start.toolTip() == ""
        assert window._popt_status.text() == historical_notice
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_profile_switch_does_not_unlock_running_optimizer_controls(
    tmp_path, monkeypatch,
) -> None:
    """実行中に解析モードを変えても探索範囲の凍結を維持する。"""
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "research"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)

    class RunningStage2Worker:
        """Any object in the optimizer worker slot counts as running."""

    window = MainWindow()
    worker = RunningStage2Worker()
    window._popt_worker = worker
    try:
        window._set_popt_running_ui(True)
        window._ui_profile_actions[UiProfile.STANDARD].trigger()

        assert window._ui_profile_policy.profile is UiProfile.STANDARD
        for control in (
            window._popt_subset_min,
            window._popt_subset_max,
            window._popt_subset_step,
            window._popt_uniform_n,
        ):
            assert not control.isEnabled()
    finally:
        window._popt_worker = None
        window._set_popt_running_ui(False)
        window.close()
        window.deleteLater()
        app.processEvents()


def test_standard_profile_rejects_direct_saved_stage3_result_loads(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    monkeypatch.setattr(
        ui_profile, "_PREF_PATH", tmp_path / "missing" / "app_preferences.json",
    )
    unexpected_errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, title, _message, *args: unexpected_errors.append(title),
    )
    window = MainWindow()
    try:
        assert window._ui_profile_policy.profile is UiProfile.STANDARD

        window._load_stage3_result_path(tmp_path / "missing-stage3a.json")
        assert "研究モード" in window.statusBar().currentMessage()
        assert window._stage3_result is None
        assert unexpected_errors == []
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_switch_to_standard_is_rejected_while_research_optimizer_work_is_active(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "research"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message, *args: warnings.append((title, message)),
    )

    class ActiveWorker:
        """Any object in a Stage 3 worker slot counts as active work."""

    window = MainWindow()
    window._stage3_worker = ActiveWorker()
    try:
        window._ui_profile_actions[UiProfile.STANDARD].trigger()
        assert window._ui_profile_policy.profile is UiProfile.RESEARCH
        assert window._ui_profile_actions[UiProfile.RESEARCH].isChecked()
        assert window._stage3_group.isHidden() is False
        assert json.loads(pref.read_text(encoding="utf-8"))["ui_profile"] == (
            "research"
        )
        assert warnings
        assert "完了" in warnings[0][1] or "停止" in warnings[0][1]
    finally:
        window._stage3_worker = None
        window.close()
        window.deleteLater()
        app.processEvents()


def test_ordinary_stage2_worker_does_not_block_switch_to_standard(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    pref.write_text(
        json.dumps({"ui_profile": "research"}), encoding="utf-8",
    )
    monkeypatch.setattr(ui_profile, "_PREF_PATH", pref)

    class OrdinaryStage2Worker:
        """Any object in the optimizer worker slot counts as running."""

    window = MainWindow()
    window._popt_worker = OrdinaryStage2Worker()
    try:
        window._ui_profile_actions[UiProfile.STANDARD].trigger()
        assert window._ui_profile_policy.profile is UiProfile.STANDARD
        assert window._stage3_group.isHidden() is True
        assert window._popt_btn_run.isHidden() is False
    finally:
        window._popt_worker = None
        window.close()
        window.deleteLater()
        app.processEvents()


def test_profile_save_failure_keeps_current_policy(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    monkeypatch.setattr(
        ui_profile, "_PREF_PATH", tmp_path / "config" / "app_preferences.json",
    )
    window = MainWindow()
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message, *args: warnings.append((title, message)),
    )

    def fail_save(_profile) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr("src.gui.app_window.save_ui_profile", fail_save)
    try:
        window._ui_profile_actions[UiProfile.RESEARCH].trigger()
        assert window._ui_profile_policy.profile is UiProfile.STANDARD
        assert window._ui_profile_actions[UiProfile.STANDARD].isChecked()
        # One warning with the shared save-failure guidance, and no raw
        # exception text.
        assert warnings == [(
            tr("保存失敗"),
            user_error_message(
                OSError("simulated write failure"), context=SAVE_FILE),
        )]
        assert "simulated write failure" not in warnings[0][1]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_mudic_geometry_aid_requires_explicit_user_inputs(
    tmp_path, monkeypatch,
) -> None:
    app = _app()
    monkeypatch.setattr(
        ui_profile, "_PREF_PATH", tmp_path / "config" / "app_preferences.json",
    )
    window = MainWindow()
    try:
        assert window._spin_contact_radius.specialValueText() == "未設定"
        assert window._spin_factor.specialValueText() == "未設定"
        assert not window._btn_mudic_recommend.isEnabled()
        initial_control_points = window._spin_n_elx.value()
        window._on_mudic_recommend()
        assert window._spin_n_elx.value() == initial_control_points

        window._spin_contact_radius.setValue(80.0)
        assert not window._btn_mudic_recommend.isEnabled()
        window._spin_factor.setValue(4)
        assert window._btn_mudic_recommend.isEnabled()
        window._on_mudic_recommend()
        assert "区間幅" in window._lbl_mudic_recommend.text()

        window._spin_contact_radius.setValue(0.0)
        assert not window._btn_mudic_recommend.isEnabled()
        assert window._lbl_mudic_recommend.text() == ""
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
