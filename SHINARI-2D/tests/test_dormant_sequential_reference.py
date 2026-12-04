"""Sequential reference updates: always offered in research, IC-GN only with ZNCC.

The standard profile keeps a hidden sequential choice without using it; standard
analysis carries the previous solution over instead (2026-11-10).
"""
from __future__ import annotations

from dataclasses import replace
import json

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import RetiredDICMethodError, validate_active_dic_method
from src.gui.ui_profile import UiProfile


PEAK_METHODS = ("parabola", "gaussian")


def _subpixel(window, value):
    index = window._combo_subpixel.findData(value)
    assert index >= 0
    window._combo_subpixel.setCurrentIndex(index)


def _research_zncc(window, subpixel="icgn"):
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._combo_method.setCurrentIndex(window._combo_method.findData("TplMatch"))
    window._chk_update_ref.setChecked(False)
    window._chk_carryover.setChecked(False)
    _subpixel(window, subpixel)


def _sequential_icgn(window, checked=True):
    _research_zncc(window)
    window._chk_update_ref.setChecked(checked)
    assert window._build_current_params().update_reference is checked


def _dormant_in_standard(window, subpixel):
    """A sequential choice made in research, hidden in standard with a peak fit."""
    _sequential_icgn(window)
    window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    _subpixel(window, subpixel)
    assert window._combo_subpixel.currentData() == subpixel
    assert window._chk_update_ref.isChecked() and window._chk_update_ref.isHidden()


def _offered(window):
    combo = window._combo_subpixel
    return [combo.itemData(index) for index in range(combo.count())
            if combo.model().item(index).isEnabled() and not combo.view().isRowHidden(index)]


def _assert_effective(window, *, sequential=False, carry=False):
    single = window._build_current_params()
    batch = window._batch_panel._resolve_params()
    preset = window._preset_dict()
    for params in (single, batch):
        assert params.update_reference is sequential
        assert params.fixed_reference_carryover is carry
        assert params.adaptive_reference is False
    assert preset["update_reference"] is sequential
    assert preset["fixed_reference_carryover"] is carry
    assert "adaptive_reference" not in preset
    return single


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_sequential_is_offered_with_every_subpixel_method(main_window, subpixel):
    _research_zncc(main_window, subpixel)
    assert not main_window._chk_update_ref.isHidden()
    assert main_window._chk_update_ref.isEnabled()
    assert _offered(main_window) == ["parabola", "gaussian", "icgn"]
    _assert_effective(main_window)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_choosing_sequential_selects_icgn_as_its_only_subpixel_method(main_window, subpixel):
    _research_zncc(main_window, subpixel)
    main_window._chk_update_ref.setChecked(True)
    assert main_window._combo_subpixel.currentData() == "icgn"
    assert _offered(main_window) == ["icgn"]
    assert _assert_effective(main_window, sequential=True).subpixel_method == "icgn"
    # A peak fit cannot be selected while the update is chosen.
    _subpixel(main_window, subpixel)
    assert main_window._combo_subpixel.currentData() == "icgn"
    _assert_effective(main_window, sequential=True)
    main_window._chk_update_ref.setChecked(False)
    assert _offered(main_window) == ["parabola", "gaussian", "icgn"]
    assert main_window._combo_subpixel.currentData() == "icgn"
    _subpixel(main_window, subpixel)
    assert _assert_effective(main_window).subpixel_method == subpixel


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_sequential_update_and_carryover_replace_each_other(main_window, subpixel):
    _research_zncc(main_window, subpixel)
    main_window._chk_carryover.setChecked(True)
    _assert_effective(main_window, carry=True)
    main_window._chk_update_ref.setChecked(True)
    assert not main_window._chk_carryover.isChecked()
    assert main_window._combo_subpixel.currentData() == "icgn"
    _assert_effective(main_window, sequential=True)
    main_window._chk_carryover.setChecked(True)
    assert not main_window._chk_update_ref.isChecked()
    assert _offered(main_window) == ["parabola", "gaussian", "icgn"]
    _assert_effective(main_window, carry=True)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_standard_profile_keeps_the_hidden_choice_and_research_restores_it(main_window, subpixel):
    _dormant_in_standard(main_window, subpixel)
    # The standard profile does not use it, so every method stays available.
    assert _offered(main_window) == ["parabola", "gaussian", "icgn"]
    _assert_effective(main_window, carry=True)
    assert not main_window._chk_carryover.isChecked()
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._chk_update_ref.isChecked()
    assert not main_window._chk_update_ref.isHidden()
    assert main_window._combo_subpixel.currentData() == "icgn"
    assert _offered(main_window) == ["icgn"]
    _assert_effective(main_window, sequential=True)


def test_returning_to_zncc_keeps_the_sequential_update_with_icgn(main_window):
    _research_zncc(main_window, "parabola")
    main_window._combo_method.setCurrentIndex(main_window._combo_method.findData("muDIC"))
    main_window._chk_update_ref.setChecked(True)
    assert main_window._combo_subpixel.currentData() == "parabola"
    main_window._combo_method.setCurrentIndex(main_window._combo_method.findData("TplMatch"))
    assert main_window._chk_update_ref.isChecked()
    assert main_window._combo_subpixel.currentData() == "icgn"
    _assert_effective(main_window, sequential=True)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
@pytest.mark.parametrize("save_in_research", (False, True))
def test_gui_preset_saves_effective_state_and_explicit_load_replaces_it(
        main_window, tmp_path, monkeypatch, subpixel, save_in_research):
    _dormant_in_standard(main_window, subpixel)
    if save_in_research:
        main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    path = tmp_path / "reference.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: pytest.fail("preset I/O failed"))
    main_window._save_preset()
    before_load = path.read_bytes()
    saved = json.loads(before_load.decode("utf8"))
    assert saved["update_reference"] is save_in_research
    # Standard analysis saves its carry-over as the effective setting.
    assert saved["fixed_reference_carryover"] is (not save_in_research)
    assert "adaptive_reference" not in saved
    assert saved["subpixel_method"] == ("icgn" if save_in_research else subpixel)
    # Saving has no authority to discard an in-memory user selection.
    assert main_window._chk_update_ref.isChecked()
    main_window._load_preset_path(path)
    assert path.read_bytes() == before_load
    assert main_window._chk_update_ref.isChecked() is save_in_research
    assert not main_window._last_preset_legacy_reference
    _assert_effective(main_window, sequential=save_in_research,
                      carry=not save_in_research)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_loading_a_peak_fit_preset_keeps_its_method_after_a_sequential_update(
        main_window, subpixel):
    _research_zncc(main_window, subpixel)
    fixed = main_window._preset_dict()
    main_window._chk_update_ref.setChecked(True)
    assert main_window._apply_preset(fixed)
    assert not main_window._chk_update_ref.isChecked()
    assert main_window._combo_subpixel.currentData() == subpixel
    assert _offered(main_window) == ["parabola", "gaussian", "icgn"]
    _assert_effective(main_window)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_explicit_standard_preset_replaces_the_hidden_sequential_choice(main_window, subpixel):
    _dormant_in_standard(main_window, subpixel)
    replacement = main_window._preset_dict()
    assert replacement["update_reference"] is False
    assert replacement["fixed_reference_carryover"] is True
    assert main_window._apply_preset(replacement)
    assert not main_window._chk_update_ref.isChecked()
    assert main_window._chk_carryover.isChecked()
    assert not main_window._last_preset_legacy_reference
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._combo_subpixel.currentData() == subpixel
    _assert_effective(main_window, carry=True)


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_cancelled_preset_replacement_preserves_the_hidden_sequential_choice(
        main_window, monkeypatch, subpixel):
    _dormant_in_standard(main_window, subpixel)
    monkeypatch.setattr(main_window, "_prepare_preset_range", lambda _d: False)
    assert main_window._apply_preset({}) is False
    assert main_window._chk_update_ref.isChecked()
    _assert_effective(main_window, carry=True)
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    _assert_effective(main_window, sequential=True)


def test_independent_gmc_changes_keep_the_sequential_update(main_window):
    _sequential_icgn(main_window)
    for enabled in (True, False):
        main_window._chk_global_motion.setChecked(enabled)
        assert main_window._chk_update_ref.isChecked()
        params = _assert_effective(main_window, sequential=True)
        assert params.global_motion_comp is enabled


@pytest.mark.parametrize("subpixel", PEAK_METHODS)
def test_hidden_choice_cannot_bypass_the_retired_execution_guard(main_window, subpixel):
    _dormant_in_standard(main_window, subpixel)
    effective = _assert_effective(main_window, carry=True)
    validate_active_dic_method(effective)
    # Carry-over would take precedence, so the bypass attempt drops it too.
    unsupported = replace(effective, update_reference=True,
                          fixed_reference_carryover=False)
    with pytest.raises(RetiredDICMethodError) as caught:
        validate_active_dic_method(unsupported)
    assert caught.value.reason == "sequential_peak_fit"
    assert effective.update_reference is False
    assert main_window._chk_update_ref.isChecked()


@pytest.fixture
def progressive_existing_result():
    """A retained nonempty result, independent of other test modules."""
    import numpy as np
    from src.core.dic_engine import DICResult

    zeros = np.zeros((1, 1), dtype=np.float32)
    return DICResult(
        displacements=np.array([[[1.25, -0.375]]], dtype=np.float32),
        correlation=np.ones_like(zeros),
        exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=zeros.copy(), grid_y=zeros.copy(),
    )


@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("route", ["direct", "parabola", "gaussian"])
def test_progressive_sequential_conflict_explains_action_and_preserves_results(
    main_window, monkeypatch, progressive_existing_result, lang, route,
):
    import copy
    import numpy as np
    from src import i18n
    from src.gui import app_window as aw

    window = main_window
    _sequential_icgn(window)
    selected = window._build_current_params()
    if route != "direct":
        _dormant_in_standard(window, route)
        assert not window._build_current_params().update_reference
    window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    if route != "direct":
        window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert window._update_reference_enabled()
    assert window._progressive_subset_panel.configuration().enabled
    result = progressive_existing_result
    window._results = [result]
    window._current_result = result
    window._analysis_params = selected
    window._analysis_preset_snapshot = {"preserve": [1, 2, 3]}
    before_snapshot = copy.deepcopy(window._analysis_preset_snapshot)
    generation = window._results_generation
    values = result.displacements.copy()
    messages = []
    monkeypatch.setattr(i18n, "_LANG", lang)
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, text: messages.append((title, text)))
    monkeypatch.setattr(aw, "AnalysisThread", lambda *a, **k: pytest.fail("invalid settings started analysis"))

    window._start_dic_analysis()

    expected = (
        "段階的解析には固定参照が必要です。\n［逐次参照更新］をOFFにしてください。"
        if lang == "ja" else
        "Progressive analysis needs a fixed reference.\nTurn off “Incremental correlation”."
    )
    assert messages == [(i18n.tr("解析設定エラー"), expected)]
    assert window._chk_update_ref.isChecked()
    assert window._progressive_subset_panel.enabled_checkbox.isChecked()
    assert window._update_reference_enabled()
    assert len(window._results) == 1 and window._results[0] is result
    assert window._current_result is result
    np.testing.assert_array_equal(result.displacements, values)
    assert window._results_generation == generation
    assert window._analysis_params is selected
    assert window._analysis_preset_snapshot == before_snapshot
    assert not window._analysis_in_progress


# Since 1.20.0 the radius error is ProgressiveRadiusError, a ValueError that
# user_error_message names (tests/test_user_errors.py); the path is unchanged.
# The fields now keep the size step even (an odd step cannot be entered), so
# only the radius beyond the search range remains. It concerns the current
# settings, not a file, so the general context is used.
@pytest.mark.parametrize("bad_value,expected_type,expected_error", [
    ("radius_exceeds_capture", "ProgressiveRadiusError",
     "largest progressive refinement radius must not exceed search_range"),
])
def test_invalid_progressive_numbers_keep_the_existing_error_path(
    main_window, monkeypatch, progressive_existing_result, bad_value,
    expected_type, expected_error,
):
    import copy
    import numpy as np
    from src import i18n
    from src.gui import app_window as aw

    window = main_window
    _sequential_icgn(window)
    selected = window._build_current_params()
    window._progressive_subset_panel.enabled_checkbox.setChecked(True)
    panel = window._progressive_subset_panel
    panel.radius_spins[-1].setValue(window._spin_search.value() + 1)
    assert window._update_reference_enabled() and panel.configuration().enabled

    result = progressive_existing_result
    window._results = [result]
    window._current_result = result
    window._analysis_params = selected
    window._analysis_preset_snapshot = {"preserve": [1, 2, 3]}
    before_snapshot = copy.deepcopy(window._analysis_preset_snapshot)
    generation = window._results_generation
    values = result.displacements.copy()
    messages, errors = [], []
    existing_notice = "existing settings error path"

    def existing_error_message(error, *, context):
        assert isinstance(error, ValueError)
        errors.append((type(error).__name__, str(error), context))
        return existing_notice

    monkeypatch.setattr(i18n, "_LANG", "ja")
    monkeypatch.setattr(aw, "user_error_message", existing_error_message)
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda _p, title, text: messages.append((title, text)))
    monkeypatch.setattr(aw, "AnalysisThread",
                        lambda *a, **k: pytest.fail("invalid settings started analysis"))

    window._start_dic_analysis()

    assert errors == [(expected_type, expected_error, aw.ERROR_GENERAL)]
    assert messages == [(i18n.tr("解析設定エラー"), existing_notice)]
    assert window._chk_update_ref.isChecked()
    assert window._progressive_subset_panel.enabled_checkbox.isChecked()
    assert len(window._results) == 1 and window._results[0] is result
    assert window._current_result is result
    np.testing.assert_array_equal(result.displacements, values)
    assert window._results_generation == generation
    assert window._analysis_params is selected
    assert window._analysis_preset_snapshot == before_snapshot
    assert not window._analysis_in_progress
