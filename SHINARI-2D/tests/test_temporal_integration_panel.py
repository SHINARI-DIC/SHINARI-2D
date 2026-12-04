"""Offscreen tests for the reusable temporal-integration settings panel."""

from __future__ import annotations

import json

import pytest
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from src.core.temporal_integration import (
    ALGORITHM_VERSION,
    LEGACY_ALGORITHM_VERSIONS,
    MAX_DCT_MODE_COUNT,
    METHOD_ID,
    ConfidenceTemporalIntegrationParameters,
)
from src.gui.temporal_integration_panel import TemporalIntegrationPanel
from src.i18n import set_language
from src.i18n_catalog import EN


@pytest.fixture
def panel(app):
    set_language("ja")
    widget = TemporalIntegrationPanel()
    try:
        yield widget
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
        set_language("ja")


def _enabled(panel: TemporalIntegrationPanel) -> QCheckBox:
    return panel.findChild(QCheckBox, "temporalIntegrationEnabled")


def _window(panel: TemporalIntegrationPanel) -> QSpinBox:
    return panel.findChild(QSpinBox, "temporalIntegrationWindowFrames")


def _cutoff(panel: TemporalIntegrationPanel) -> QDoubleSpinBox:
    return panel.findChild(QDoubleSpinBox, "temporalIntegrationCutoffHz")


def _research_group(panel: TemporalIntegrationPanel) -> QGroupBox:
    return panel.findChild(QGroupBox, "temporalIntegrationResearchSettings")


def _summary(panel: TemporalIntegrationPanel) -> QLabel:
    return panel.findChild(QLabel, "temporalIntegrationSummary")


def _status(panel: TemporalIntegrationPanel) -> QLabel:
    return panel.findChild(QLabel, "temporalIntegrationStatus")


def _sampling(panel: TemporalIntegrationPanel) -> QLabel:
    return panel.findChild(QLabel, "temporalIntegrationSamplingContext")


def _diagnostics(panel: TemporalIntegrationPanel) -> QLabel:
    return panel.findChild(QLabel, "temporalIntegrationDiagnostics")


def _button(panel: TemporalIntegrationPanel) -> QPushButton:
    return panel.findChild(QPushButton, "PrimaryButton")


def test_default_is_disabled_and_does_not_claim_a_universal_recommendation(
    panel,
) -> None:
    params = panel.parameters()

    assert params == ConfidenceTemporalIntegrationParameters(
        enabled=False, window_frames=3, cutoff_hz=0.0,
    )
    assert panel.to_preset_value()["parameters"] == {
        "enabled": False, "window_frames": None, "cutoff_hz": None,
    }
    assert _enabled(panel).isChecked() is False
    assert _button(panel).isEnabled() is False
    assert _research_group(panel).isHidden() is True
    assert "時間窓: 未設定" in _summary(panel).text()
    assert "遮断周波数: 未設定" in _summary(panel).text()
    assert "共通の推奨値はありません" in _summary(panel).toolTip()
    details = panel.findChild(QWidget, "temporalIntegrationDetails")
    assert details is not None and details.isHidden()
    assert "サンプリング周波数が不明" in _sampling(panel).text()
    assert "サンプリング周波数が不明" in _button(panel).toolTip()
    assert panel.status_state() == "idle"


def test_unset_values_block_calculation_but_explicit_zero_hertz_roundtrips(
    panel,
) -> None:
    panel.set_sampling_context(2000.0, 100)
    _enabled(panel).setChecked(True)
    assert "時間窓が未設定" in _sampling(panel).text()
    _window(panel).setValue(21)
    assert "遮断周波数が未設定" in _sampling(panel).text()
    _cutoff(panel).setValue(0.0)
    assert panel.window_is_set() and panel.cutoff_is_set()
    assert _button(panel).isEnabled() is True
    assert panel.to_preset_value()["parameters"] == {
        "enabled": True, "window_frames": 21, "cutoff_hz": 0.0,
    }
    assert panel.set_from_preset({"enabled": False}) is True
    assert panel.to_preset_value()["parameters"] == {
        "enabled": False, "window_frames": None, "cutoff_hz": None,
    }
    assert _button(panel).isEnabled() is False


@pytest.mark.parametrize("negative", ["step", "typed"])
def test_negative_cutoff_snaps_to_unset_instead_of_showing_a_value(
    panel, negative,
) -> None:
    """A value between the unset marker and 0 Hz must not look like a setting."""

    _enabled(panel).setChecked(True)
    _cutoff(panel).setValue(0.5)
    if negative == "step":
        _cutoff(panel).stepBy(-1)
    else:
        _cutoff(panel).setValue(-0.25)

    assert panel.cutoff_is_set() is False
    assert _cutoff(panel).text() == _cutoff(panel).specialValueText()
    assert panel.to_preset_value()["parameters"]["cutoff_hz"] is None
    assert "遮断周波数: 未設定" in panel._summary_label.text()


def test_explanation_states_current_v3_scope_and_plain_limitations(panel) -> None:
    explanation_widget = panel.findChild(
        QLabel, "temporalIntegrationExplanation",
    )
    explanation = explanation_widget.text()
    help_text = explanation_widget.toolTip()

    assert "相関値を重みに" in explanation
    assert "急な変化が弱まることがある" in explanation
    assert "画像の照合位置は選び直さない" in help_text
    assert "誤った追跡位置を直接直す機能ではありません" in help_text
    assert "生の結果と比較" in help_text

    guard = panel.findChild(
        QLabel, "temporalIntegrationSafetyGuardDescription",
    )
    missing = panel.findChild(
        QLabel, "temporalIntegrationMissingDescription",
    )
    assert guard.text() == "生の変位から2.0 pxを超える推定値は適用しない"
    assert "固定値" in guard.toolTip()
    assert "欠測" in missing.text()
    assert "欠測を補間する機能ではありません" in missing.toolTip()


def test_enabled_button_emits_calculation_request_once(panel, app) -> None:
    calls: list[str] = []
    panel.calculate_requested.connect(lambda: calls.append("calculate"))

    panel.set_sampling_context(2000.0, 100)
    _window(panel).setValue(21)
    _cutoff(panel).setValue(200.0)
    _enabled(panel).setChecked(True)
    assert _button(panel).isEnabled() is True
    _button(panel).click()
    app.processEvents()

    assert calls == ["calculate"]


def test_research_visibility_preserves_values_and_only_toggle_changes_emit(panel) -> None:
    changes: list[str] = []
    panel.parameters_changed.connect(lambda: changes.append("changed"))
    assert panel.parameters().enabled is False
    before = panel.parameters()

    panel.set_research_mode(True)
    assert _research_group(panel).isHidden() is True
    _enabled(panel).setChecked(True)
    assert _research_group(panel).isHidden() is False
    _enabled(panel).setChecked(False)
    panel.set_research_mode(False)

    assert _research_group(panel).isHidden() is True
    assert panel.parameters() == before
    assert changes == ["changed", "changed"]


def test_research_inputs_are_validated_and_summary_retains_selected_values(panel) -> None:
    panel.set_research_mode(True)
    _window(panel).setValue(22)
    _cutoff(panel).setValue(175.5)

    # Even typed values are advanced to the next valid odd window.
    assert _window(panel).value() == 23
    panel.set_research_mode(False)
    assert panel.parameters().window_frames == 23
    assert panel.parameters().cutoff_hz == pytest.approx(175.5)
    assert "23枚" in _summary(panel).text()
    assert "175.5 Hz" in _summary(panel).text()
    assert "生の結果と比較" in panel.findChild(QLabel, "temporalIntegrationExplanation").text()
    assert "共通の推奨値はありません" in _summary(panel).toolTip()


def test_only_window_and_cutoff_are_editable_numeric_settings(panel) -> None:
    fixed = panel.findChild(QGroupBox, "temporalIntegrationFixedBehavior")

    assert fixed is not None
    assert fixed.findChildren(QSpinBox) == []
    assert fixed.findChildren(QDoubleSpinBox) == []
    assert panel.findChildren(QSpinBox) == [_window(panel)]
    assert panel.findChildren(QDoubleSpinBox) == [_cutoff(panel)]


def test_controls_and_explicit_labels_have_plain_hover_and_accessible_help(
    panel,
) -> None:
    names = (
        "temporalIntegrationEnabled",
        "temporalIntegrationWindowFrames",
        "temporalIntegrationCutoffHz",
        "PrimaryButton",
        "temporalIntegrationWindowLabel",
        "temporalIntegrationCutoffLabel",
        "temporalIntegrationInputLabel",
        "temporalIntegrationEdgeLabel",
        "temporalIntegrationMissingLabel",
        "temporalIntegrationSafetyGuardLabel",
    )
    for name in names:
        widget = panel.findChild(QWidget, name)
        assert widget is not None, name
        assert len(widget.toolTip()) >= 30, name
        assert widget.accessibleDescription() == widget.toolTip(), name
        assert widget.whatsThis() == widget.toolTip(), name

    assert "3以上の奇数" in _window(panel).toolTip()
    assert "サンプリング周波数" in _cutoff(panel).toolTip()
    assert "相関ピーク" in _enabled(panel).toolTip()
    assert "生の結果とは別の時系列推定結果" in _button(panel).toolTip()


def test_valid_sampling_context_shows_derived_facts_and_enables_calculation(
    panel,
) -> None:
    changes: list[str] = []
    panel.parameters_changed.connect(lambda: changes.append("changed"))

    _window(panel).setValue(21)
    _cutoff(panel).setValue(200.0)
    changes.clear()
    panel.set_sampling_context(2000.0, 100)
    text = _sampling(panel).text()

    assert "解析結果100枚" in text
    assert "サンプリング周波数2000 Hz" in text
    assert "0.01秒" in text
    assert "各10枚" in _sampling(panel).toolTip()
    assert "1000 Hz未満" in _sampling(panel).toolTip()
    assert "5/21個" in _sampling(panel).toolTip()
    assert "この条件で計算できます" in text
    assert changes == []

    _enabled(panel).setChecked(True)
    assert _button(panel).isEnabled() is True


def test_english_sampling_sentences_are_separated(panel) -> None:
    set_language("en")
    _window(panel).setValue(21)
    _cutoff(panel).setValue(200.0)
    panel.set_sampling_context(2000.0, 100)

    text = _sampling(panel).text()
    assert text.count("\n") == 1
    assert "Calculation is available" in text
    set_language("ja")


def test_zero_hz_cutoff_description_does_not_promise_cosine_waves(panel) -> None:
    """At 0 Hz only the constant remains, so cosine waves are conditional."""
    _window(panel).setValue(21)
    _cutoff(panel).setValue(0.0)
    panel.set_sampling_context(2000.0, 100)
    tooltip = _sampling(panel).toolTip()
    assert "1/21個" in tooltip
    assert "一定値と、あれば周波数の異なる余弦波" in tooltip

    set_language("en")
    panel.set_sampling_context(2000.0, 100)
    assert "the constant and, if any, cosine waves" in _sampling(panel).toolTip()


def test_cutoff_above_limit_reason_states_the_requirement_first(panel) -> None:
    """The reason gives the limit first and the current value second."""
    panel.set_research_mode(True)
    _window(panel).setValue(21)
    _cutoff(panel).setValue(1500.0)
    panel.set_sampling_context(2000.0, 100)
    text = _sampling(panel).text()
    assert "遮断周波数は1000 Hz未満にしてください。現在値は1500 Hzです。" in text

    set_language("en")
    panel.set_sampling_context(2000.0, 100)
    assert (
        "The cutoff must be below 1000 Hz. The current value is 1500 Hz."
        in _sampling(panel).text()
    )


@pytest.mark.parametrize(
    ("fps", "count", "window", "cutoff", "reason"),
    (
        (2000.0, 20, 21, 200.0, "時間窓21枚以上が必要"),
        (2000.0, 100, 21, 1000.0, "1000 Hz未満にしてください"),
        (2000.0, 100, 21, 999.0, "21個すべての時間成分"),
        (
            1000.0,
            200,
            131,
            245.0,
            f"計算上限{MAX_DCT_MODE_COUNT}個を超えます",
        ),
    ),
)
def test_sampling_preflight_blocks_short_nyquist_all_mode_and_mode_limit(
    panel, fps, count, window, cutoff, reason,
) -> None:
    panel.set_research_mode(True)
    _window(panel).setValue(window)
    _cutoff(panel).setValue(cutoff)
    panel.set_sampling_context(fps, count)
    _enabled(panel).setChecked(True)

    assert _button(panel).isEnabled() is False
    assert "計算不可" in _sampling(panel).text()
    assert reason in _sampling(panel).text()
    assert reason in _button(panel).toolTip()


@pytest.mark.parametrize(
    ("fps", "count", "reason"),
    (
        (0.0, 100, "サンプリング周波数が不明"),
        (float("nan"), 100, "サンプリング周波数が不明"),
        (2000.0, -1, "解析結果の枚数が未設定"),
        (True, 100, "サンプリング周波数が不明"),
        (2000.0, True, "解析結果の枚数が未設定"),
    ),
)
def test_invalid_sampling_context_fails_closed(panel, fps, count, reason) -> None:
    panel.set_sampling_context(fps, count)
    _enabled(panel).setChecked(True)

    assert _button(panel).isEnabled() is False
    assert reason in _sampling(panel).text()
    assert reason in _button(panel).toolTip()


def test_diagnostics_define_denominator_and_are_cleared_by_setting_change(
    panel,
) -> None:
    metadata = {
        "n_frames": 10,
        "total_samples": 100,
        "interior_samples": 60,
        "edge_passthrough_samples": 40,
        "integrated_samples": 50,
        "invalid_target_samples": 2,
        "insufficient_information_samples": 5,
        "large_correction_fallback_samples": 3,
        "large_correction_fallback_frames": 2,
        "maximum_proposed_correction_from_raw_px": 8.5,
    }

    assert panel.set_diagnostics(metadata) is True
    text = _diagnostics(panel).text()
    assert _diagnostics(panel).isHidden() is False
    assert "推定 50/100（測定点×画像）" in text
    assert "情報不足 5" in text
    assert "補正量>2.0 px 3（2枚）" in text
    assert "欠測 2" in text
    assert "端部 40" in text
    assert "分母は全100点時刻" in _diagnostics(panel).toolTip()
    assert "1点時刻は、1つの測定点を1枚の画像で数えた1件" in (
        _diagnostics(panel).toolTip()
    )
    assert "8.5 px" in _diagnostics(panel).toolTip()

    _cutoff(panel).setValue(175.0)
    assert _diagnostics(panel).isHidden() is True
    assert _diagnostics(panel).text() == ""


def test_malformed_diagnostics_fail_closed_and_clear_previous_text(panel) -> None:
    valid = {
        "n_frames": 2,
        "total_samples": 4,
        "interior_samples": 2,
        "edge_passthrough_samples": 2,
        "integrated_samples": 2,
        "invalid_target_samples": 0,
        "insufficient_information_samples": 0,
        "large_correction_fallback_samples": 0,
        "large_correction_fallback_frames": 0,
        "maximum_proposed_correction_from_raw_px": 0.5,
    }
    assert panel.set_diagnostics(valid) is True

    broken = dict(valid, integrated_samples=3)
    assert panel.set_diagnostics(broken) is False
    assert _diagnostics(panel).isHidden() is True
    assert _diagnostics(panel).text() == ""
    assert panel.set_diagnostics(None) is False


def test_nested_preset_is_json_roundtrip_safe(panel, app) -> None:
    _enabled(panel).setChecked(True)
    panel.set_research_mode(True)
    _window(panel).setValue(31)
    _cutoff(panel).setValue(162.75)
    expected = panel.to_preset_value()
    serialized = json.loads(json.dumps(expected))

    restored = TemporalIntegrationPanel()
    try:
        assert restored.set_from_preset(serialized) is True
        assert restored.parameters() == panel.parameters()
        assert restored.to_preset_value() == expected
        assert restored.research_mode() is False
        assert expected["method"] == METHOD_ID
        assert expected["algorithm_version"] == ALGORITHM_VERSION
        assert isinstance(expected["parameters"], dict)
    finally:
        restored.close()
        restored.deleteLater()
        app.processEvents()


def test_invalid_preset_fails_closed_without_mutating_controls(panel) -> None:
    panel.set_from_preset({
        "schema_version": 1,
        "method": METHOD_ID,
        "parameters": {
            "enabled": True,
            "window_frames": 31,
            "cutoff_hz": 150.0,
        },
    })
    _enabled(panel).setChecked(True)
    assert panel.parameters().enabled is True
    before = panel.parameters()

    assert panel.set_from_preset({
        "schema_version": 99,
        "method": METHOD_ID,
        "parameters": {},
    }) is False
    assert panel.set_from_preset({
        "schema_version": 1,
        "method": "another_method",
        "parameters": {},
    }) is False
    assert panel.set_from_preset({
        "schema_version": 1,
        "method": METHOD_ID,
        "algorithm_version": "future_incompatible_algorithm",
        "parameters": {},
    }) is False
    assert panel.set_from_preset(None) is False
    assert panel.parameters() == before


def test_legacy_flat_batch_preset_is_migrated(panel) -> None:
    assert panel.set_from_preset({
        "enabled": True,
        "window_frames": 21,
        "cutoff_hz": 200.0,
    }) is True
    assert panel.parameters() == ConfidenceTemporalIntegrationParameters(
        enabled=True,
        window_frames=21,
        cutoff_hz=200.0,
    )
    assert "parameters" in panel.to_preset_value()


@pytest.mark.parametrize("legacy", sorted(LEGACY_ALGORITHM_VERSIONS))
def test_known_nested_preset_is_migrated_to_current(panel, legacy) -> None:
    assert panel.set_from_preset({
        "schema_version": 1,
        "method": METHOD_ID,
        "algorithm_version": legacy,
        "parameters": {
            "enabled": True,
            "window_frames": 31,
            "cutoff_hz": 150.0,
        },
    }) is True

    saved = panel.to_preset_value()
    assert saved["algorithm_version"] == ALGORITHM_VERSION
    assert saved["parameters"] == {
        "enabled": True,
        "window_frames": 31,
        "cutoff_hz": 150.0,
    }


def test_non_string_algorithm_version_fails_closed(panel) -> None:
    _enabled(panel).setChecked(True)
    assert panel.parameters().enabled is True
    before = panel.parameters()

    assert panel.set_from_preset({
        "schema_version": 1,
        "method": METHOD_ID,
        "algorithm_version": ["not", "hashable"],
        "parameters": {"enabled": True},
    }) is False
    assert panel.parameters() == before


def test_malformed_individual_preset_values_use_safe_defaults(panel) -> None:
    assert panel.set_from_preset({
        "schema_version": 1,
        "method": METHOD_ID,
        "parameters": {
            "enabled": "true",
            "window_frames": 22,
            "cutoff_hz": -1.0,
        },
    }) is True

    assert panel.parameters() == ConfidenceTemporalIntegrationParameters(
        enabled=False,
        window_frames=23,
        cutoff_hz=0.0,
    )
    assert panel.to_preset_value()["parameters"]["cutoff_hz"] is None


def test_status_supports_text_counts_progress_and_button_lock(panel) -> None:
    _window(panel).setValue(21)
    _cutoff(panel).setValue(200.0)
    panel.set_sampling_context(2000.0, 100)
    _enabled(panel).setChecked(True)

    panel.set_status("running", "時間統合中", (3, 10))
    assert panel.status_state() == "running"
    assert "時間統合中" in _status(panel).text()
    assert "3/10" in _status(panel).text()
    assert _button(panel).isEnabled() is False

    panel.set_status("complete", "統合完了", 12)
    assert panel.status_state() == "success"
    assert "処理数: 12" in _status(panel).text()
    assert _button(panel).isEnabled() is True

    with pytest.raises(ValueError):
        panel.set_status("unknown")
    with pytest.raises(ValueError):
        panel.set_status("running", count=(8, 2))
    with pytest.raises(ValueError):
        panel.set_status("running", count=True)


def test_panel_uses_runtime_translation_for_research_mode_text(app) -> None:
    temporary = {
        "相関重み付き時系列推定（研究モード）": (
            "Correlation-weighted time-series estimation (Lab Mode)"
        ),
        "相関重み付き時系列推定を使用": (
            "Use correlation-weighted time-series estimation"
        ),
        "時間窓: {window} / 遮断周波数: {cutoff}": (
            "Temporal window: {window} / cutoff: {cutoff}"
        ),
        "時系列推定を計算": "Calculate time-series estimate",
    }
    previous = {key: EN.get(key) for key in temporary}
    EN.update(temporary)
    set_language("en")
    widget = TemporalIntegrationPanel()
    try:
        assert "Correlation-weighted" in widget.findChildren(QLabel)[0].text()
        assert _enabled(widget).text().startswith("Use correlation-weighted")
        assert "Temporal window: Not set / cutoff: Not set" in _summary(widget).text()
        assert _button(widget).text() == "Calculate time-series estimate"
        assert _status(widget).text() == "Status: Not calculated"
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()
        set_language("ja")
        for key, value in previous.items():
            if value is None:
                EN.pop(key, None)
            else:
                EN[key] = value
