"""Test progressive-subset detail visibility and saved-setting round trips."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.gui.progressive_subset_panel import ProgressiveSubsetPanel


K4 = "最大の局所探索半径を、［探索範囲:］以下にしてください。"


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _type(spin, text):
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    spin.interpretText()
    return spin.value()


def _radii(panel) -> list[int]:
    return [spin.value() for spin in panel.radius_spins]


def test_standard_and_research_views_keep_the_same_values() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(15)
    panel.set_research_mode(True)
    assert panel.advanced_widget.isHidden() is True
    panel.enabled_checkbox.setChecked(True)
    panel.start_subset_spin.setValue(45)
    panel.subset_step_spin.setValue(6)
    before = panel.to_preset_value()

    assert panel.advanced_widget.isHidden() is False
    panel.enabled_checkbox.setChecked(False)
    assert panel.advanced_widget.isHidden() is True
    panel.enabled_checkbox.setChecked(True)
    panel.set_research_mode(False)
    assert panel.advanced_widget.isHidden() is True
    assert panel.to_preset_value() == before
    assert panel.configuration().subset_sequence(15) == (45, 39, 33, 27, 21, 15)
    panel.close()


def test_preset_round_trip_and_disabled_default() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    assert panel.to_preset_value()["enabled"] is False
    assert "固定参照" in panel.compatibility_label.text()
    assert "IC-GN" in panel.compatibility_label.toolTip()
    assert "GPU" in panel.compatibility_label.toolTip()
    value = {
        "enabled": True,
        "start_subset_size": 35,
        "subset_step": 4,
        "refine_search_radii": [3, 7, 11],
    }
    panel.set_from_preset(value)
    assert panel.to_preset_value() == value
    panel.close()


def test_disabled_preset_round_trip_keeps_tuned_values() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    value = {
        "enabled": False,
        "start_subset_size": 51,
        "subset_step": 6,
        "refine_search_radii": [5, 10, 20],
    }

    panel.set_from_preset(value)

    assert panel.to_preset_value() == value
    panel.close()


def test_target_change_sets_an_odd_start_subset_above_target() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(41)
    assert panel.start_subset_spin.value() > 41
    assert panel.start_subset_spin.value() % 2 == 1
    panel.close()


def test_radius_inputs_show_their_full_text_with_the_product_style() -> None:
    from src.gui.styles import get_app_style

    app = _app()
    previous_style = app.styleSheet()
    app.setStyleSheet(get_app_style())
    panel = ProgressiveSubsetPanel()
    try:
        panel.set_research_mode(True)
        panel.enabled_checkbox.setChecked(True)
        panel.radius_spins[-1].setValue(200)
        panel.resize(240, 600)
        panel.show()
        app.processEvents()
        for spin in panel.radius_spins:
            assert spin.lineEdit().width() >= spin.fontMetrics().horizontalAdvance(spin.text())
    finally:
        panel.close()
        app.setStyleSheet(previous_style)


def test_summary_names_the_numeric_field_that_must_be_fixed() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(21)
    panel.enabled_checkbox.setChecked(True)

    # Values the analysis cannot use are moved at once, and the summary shows
    # the sizes that will be matched instead of an instruction.
    panel.start_subset_spin.setValue(34)
    assert panel.start_subset_spin.value() == 35
    assert panel.summary_label.text() == (
        "段階的に照合するときのサブセット: 35 → 31 → 27 → 23 → 21 px"
    )
    panel.start_subset_spin.setValue(15)
    assert panel.start_subset_spin.value() == 23
    assert "23 → 21" in panel.summary_label.text()
    panel.start_subset_spin.setValue(33)

    panel.subset_step_spin.setValue(3)
    assert panel.subset_step_spin.value() == 4
    assert "33 → 29 → 25 → 21" in panel.summary_label.text()

    for spin, value in zip(panel.radius_spins, (12, 8, 4)):
        spin.setValue(value)
    assert _radii(panel) == [12, 13, 14]
    # Lowering the first radius lowers only the limits of the others.
    for spin, value in zip(panel.radius_spins, (4, 8, 12)):
        spin.setValue(value)
    assert _radii(panel) == [4, 8, 12]

    # Only the largest radius against the main search range is left to the
    # user, because either value may be the intended one.
    panel.set_search_range(11)
    assert panel.summary_label.text() == K4
    panel.set_search_range(12)
    assert "33 → 29 → 25 → 21" in panel.summary_label.text()
    panel.radius_spins[2].setValue(30)
    assert panel.summary_label.text() == K4
    panel.radius_spins[2].setValue(12)
    assert "33 → 29 → 25 → 21" in panel.summary_label.text()
    panel.close()


def test_typed_values_are_moved_to_the_values_the_analysis_uses() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(21)
    panel.set_research_mode(True)
    panel.enabled_checkbox.setChecked(True)

    assert _type(panel.start_subset_spin, "34") == 35
    assert _type(panel.start_subset_spin, "15") == 23
    assert _type(panel.subset_step_spin, "3") == 4
    assert _type(panel.radius_spins[2], "6") == 9
    assert _radii(panel) == [4, 8, 9]
    # Raising the first radius pushes the radii below it.
    assert _type(panel.radius_spins[0], "10") == 10
    assert _radii(panel) == [10, 11, 12]
    assert panel.to_preset_value() == {
        "enabled": True,
        "start_subset_size": 23,
        "subset_step": 4,
        "refine_search_radii": [10, 11, 12],
    }
    panel.close()


def test_raised_subset_size_pushes_the_start_size_once() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    changed = []
    panel.configuration_changed.connect(lambda: changed.append(True))
    panel.set_target_subset_size(21)
    assert panel.start_subset_spin.value() == 33
    assert changed == []

    panel.set_target_subset_size(51)
    assert panel.start_subset_spin.value() == 53
    assert changed == [True]
    # Lowering the subset size only lowers the limit, not the start size.
    panel.set_target_subset_size(21)
    assert panel.start_subset_spin.value() == 53
    assert panel.start_subset_spin.floor() == 23
    assert changed == [True]
    panel.close()


def test_parity_fields_keep_their_limits_of_the_same_parity() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    for target in (9, 20, 21, 101, 201):
        panel.set_target_subset_size(target)
        start = panel.start_subset_spin
        assert start.minimum() % 2 == 1
        assert start.maximum() % 2 == 1
        assert start.floor() % 2 == 1
        assert start.value() % 2 == 1
        assert start.value() > target
    step = panel.subset_step_spin
    assert step.minimum() % 2 == 0
    assert step.maximum() % 2 == 0
    assert [spin.maximum() for spin in panel.radius_spins] == [198, 199, 200]
    # The largest first radius still leaves room for the two below it.
    panel.radius_spins[0].setValue(198)
    assert _radii(panel) == [198, 199, 200]
    panel.close()


def test_old_preset_values_are_moved_to_the_nearest_valid_values() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(21)

    panel.set_from_preset({
        "enabled": True,
        "start_subset_size": 34,
        "subset_step": 3,
        "refine_search_radii": [4, 8, 6],
    })
    assert panel.to_preset_value() == {
        "enabled": True,
        "start_subset_size": 35,
        "subset_step": 4,
        "refine_search_radii": [4, 8, 9],
    }
    assert panel.configuration().subset_sequence(21) == (35, 31, 27, 23, 21)

    panel.set_from_preset({
        "enabled": True,
        "start_subset_size": 15,
        "subset_step": 4,
        "refine_search_radii": [12, 8, 4],
    })
    assert panel.start_subset_spin.value() == 23
    assert _radii(panel) == [12, 13, 14]
    panel.close()


def test_preset_radii_are_not_raised_by_the_previous_radii() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.set_from_preset({
        "enabled": True,
        "start_subset_size": 33,
        "subset_step": 4,
        "refine_search_radii": [50, 60, 70],
    })
    assert _radii(panel) == [50, 60, 70]
    value = {
        "enabled": True,
        "start_subset_size": 33,
        "subset_step": 4,
        "refine_search_radii": [3, 7, 11],
    }
    panel.set_from_preset(value)
    assert panel.to_preset_value() == value
    # The floors follow the loaded radii again.
    assert [spin.floor() for spin in panel.radius_spins[1:]] == [4, 8]
    panel.close()


def test_even_target_is_shown_as_the_odd_size_the_analysis_uses() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.enabled_checkbox.setChecked(True)

    panel.set_target_subset_size(20)
    assert panel.summary_label.text() == (
        "段階的に照合するときのサブセット: 33 → 29 → 25 → 21 px"
    )

    # 32 is analysed as 33, so the initial subset must move above 33.
    panel.set_target_subset_size(32)
    assert panel.start_subset_spin.value() == 35
    assert "35 → 33" in panel.summary_label.text()
    assert "解析を完了できませんでした" not in panel.summary_label.text()
    panel.close()


def test_incompatible_mode_keeps_the_control_available_to_turn_it_off() -> None:
    _app()
    panel = ProgressiveSubsetPanel()
    panel.enabled_checkbox.setChecked(True)
    panel.set_compatibility(False, "fixed reference required")
    assert panel.compatibility_label.toolTip() == ""
    assert panel.enabled_checkbox.isEnabled() is True
    assert panel.enabled_checkbox.isChecked() is True
    panel.set_compatibility(True)
    assert panel.enabled_checkbox.isEnabled() is True
    assert panel.enabled_checkbox.isChecked() is True
    panel.close()
