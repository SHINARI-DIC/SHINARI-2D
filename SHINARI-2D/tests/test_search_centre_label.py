"""The sidebar states what the search radius is measured from.

The reference strategy changes the centre, and a moving centre lets accumulated
displacement pass the radius. The label must follow every way a setting can
change, including restores that block the checkbox signals.
"""
from __future__ import annotations

from PySide6.QtCore import Qt

from src.gui.ui_profile import UiProfile


def _text(window):
    return window._lbl_search_centre.text()


def _research(window):
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData("icgn"))


CARRYOVER = ["探索中心: 前の画像で求めた位置", "累積変位の上限ではありません"]
PREDICTED = ["探索中心: 全体移動からの予測位置", "累積変位の上限ではありません"]


def test_each_reference_choice_names_its_centre(main_window):
    _research(main_window)
    # Carry-over is on by default.
    assert _text(main_window).splitlines() == CARRYOVER
    main_window._chk_carryover.setChecked(False)
    assert _text(main_window) == "探索中心: 初期位置"
    main_window._chk_carryover.setChecked(True)
    assert _text(main_window).splitlines() == CARRYOVER
    main_window._chk_update_ref.setChecked(True)
    assert _text(main_window).splitlines() == [
        "探索中心: 前回の追跡位置", "累積変位の上限ではありません"]
    main_window._chk_global_motion.setChecked(True)
    assert _text(main_window).splitlines() == PREDICTED
    # Carry-over states its own centre with GMC as well: the prediction only
    # starts points that have no previous solution.
    main_window._chk_carryover.setChecked(True)
    assert not main_window._chk_update_ref.isChecked()
    assert main_window._chk_global_motion.isChecked()
    assert _text(main_window).splitlines() == CARRYOVER
    main_window._chk_carryover.setChecked(False)
    assert _text(main_window).splitlines() == PREDICTED
    main_window._chk_global_motion.setChecked(False)
    assert _text(main_window) == "探索中心: 初期位置"


def test_label_stays_within_two_lines_and_wraps_in_the_sidebar(main_window):
    _research(main_window)
    for box in (main_window._chk_carryover, main_window._chk_update_ref,
                main_window._chk_global_motion, main_window._chk_carryover):
        box.setChecked(True)
        assert len(_text(main_window).splitlines()) <= 2
    assert main_window._lbl_search_centre.wordWrap()


def test_preset_restore_updates_the_label(main_window):
    _research(main_window)
    preset = dict(main_window._preset_dict())
    preset.update(fixed_reference_carryover=True, update_reference=False,
                  global_motion_comp=False)
    main_window._apply_preset(preset)
    assert _text(main_window).splitlines() == CARRYOVER
    preset.update(global_motion_comp=True)
    main_window._apply_preset(preset)
    assert _text(main_window).splitlines() == CARRYOVER
    preset.update(fixed_reference_carryover=False)
    main_window._apply_preset(preset)
    assert _text(main_window).splitlines() == PREDICTED
    preset.update(global_motion_comp=False)
    main_window._apply_preset(preset)
    assert _text(main_window) == "探索中心: 初期位置"
    # A saved adaptive update (retired) restores as carry-over.
    preset.update(adaptive_reference=True)
    main_window._apply_preset(preset)
    assert _text(main_window).splitlines() == CARRYOVER


def test_standard_mode_ignores_hidden_research_choices(main_window):
    _research(main_window)
    main_window._chk_carryover.setChecked(False)
    main_window._chk_global_motion.setChecked(True)
    assert "予測位置" in _text(main_window)
    # Standard analysis always carries over, whatever the hidden choices are.
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert _text(main_window).splitlines() == CARRYOVER
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert "予測位置" in _text(main_window)


def test_new_window_in_standard_mode_names_the_carryover_centre(main_window):
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert _text(main_window).splitlines() == CARRYOVER


def test_label_follows_the_search_row_when_the_method_has_no_search(main_window):
    _research(main_window)
    form = main_window._param_form
    assert form.isRowVisible(main_window._lbl_search_centre)
    index = main_window._combo_method.findData("muDIC")
    assert index >= 0
    main_window._combo_method.setCurrentIndex(index)
    assert not form.isRowVisible(main_window._lbl_search_centre)
    assert not form.isRowVisible(main_window._spin_search)


def test_english_wording_is_translated(main_window, monkeypatch):
    from src.i18n_catalog import EN
    for key in ("探索中心: 初期位置",
                "探索中心: 前回の追跡位置\n累積変位の上限ではありません",
                "探索中心: 前の画像で求めた位置\n累積変位の上限ではありません",
                "探索中心: 全体移動からの予測位置\n累積変位の上限ではありません"):
        assert key in EN
        assert EN[key].startswith("Search center:")
    assert main_window._lbl_search_centre.textFormat() != Qt.TextFormat.RichText
