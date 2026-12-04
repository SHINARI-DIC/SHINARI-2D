"""Keep completed comparisons available after normal edits to GUI settings."""
from __future__ import annotations

import pytest
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase

from tests.test_simple_optimizer_gui_integration import _saved_stage2_result


def _completed_report(window):
    result = _saved_stage2_result()
    window._popt_stage2_result = result
    window._optimizer_settings_at_start = window._optimizer_settings_snapshot()
    window._btn_optimizer_graph.setEnabled(True)
    return result


@pytest.mark.parametrize('control', ['_spin_subset', '_spin_roi_x', '_spin_corr_threshold', '_popt_subset_min'])
def test_completed_report_reopens_after_setting_change(main_window, app, control):
    result = _completed_report(main_window)
    widget = getattr(main_window, control)
    old = widget.value()
    widget.setValue(old + widget.singleStep())
    app.processEvents()
    assert main_window._popt_stage2_result is result
    assert main_window._btn_optimizer_graph.isEnabled()
    main_window._show_optimizer_graph()
    dialog = main_window._simple_optimizer_report_dialog
    assert dialog.isVisible()
    notice = dialog._optimizer_settings_notice
    assert not notice.isHidden()
    assert notice._changes.count() == 1
    field, before, after = main_window._optimizer_settings_changes()[0]
    text = notice._changes.currentText()
    assert field in text and before in text and after in text
    # Returning the field to its original value clears a warning, not the report.
    widget.setValue(old)
    assert notice.isHidden()
    assert main_window._popt_stage2_result is result


def test_display_only_change_keeps_report_without_warning(main_window):
    result = _completed_report(main_window)
    main_window._spin_fps.setValue(main_window._spin_fps.value() + 1)
    main_window._show_optimizer_graph()
    assert main_window._popt_stage2_result is result
    assert main_window._optimizer_settings_changes() == ()
    assert main_window._simple_optimizer_report_dialog._optimizer_settings_notice.isHidden()


def test_preset_reference_path_only_change_updates_the_open_report(
    main_window, tmp_path,
):
    import cv2
    import numpy as np
    old_path, new_path = tmp_path / 'reference_a.tif', tmp_path / 'reference_b.tif'
    for path in (old_path, new_path):
        assert cv2.imwrite(str(path), np.zeros((32, 32), dtype=np.uint8))
    main_window._ref_source_path = str(old_path)
    main_window._chk_ref_avg.setChecked(True)
    main_window._combo_ref_source.setCurrentIndex(
        main_window._combo_ref_source.findData('file'))
    result = _completed_report(main_window)
    main_window._show_optimizer_graph()
    preset = main_window._preset_dict()
    preset['ref_source_path'] = str(new_path)
    assert main_window._apply_preset(preset)
    assert main_window._popt_stage2_result is result
    changes = main_window._optimizer_settings_changes()
    assert len(changes) == 1
    assert changes[0][1:] == (str(old_path), str(new_path))
    notice = main_window._simple_optimizer_report_dialog._optimizer_settings_notice
    assert not notice.isHidden()
    assert str(new_path) in notice._changes.currentText()


def test_all_changed_fields_are_browsable_in_two_rows(main_window, app, tmp_path):
    # Qt's Windows offscreen plugin exposes no system fonts on some hosts.
    # Register actual local fonts so the rendered check includes readable text.
    if not QFontDatabase.families():
        for path in ('C:/Windows/Fonts/meiryo.ttc', 'C:/Windows/Fonts/arial.ttf'):
            if Path(path).is_file():
                QFontDatabase.addApplicationFont(path)
        app.setFont(QFont('Meiryo', 9))
    _completed_report(main_window)
    for name in ('_spin_subset', '_spin_roi_x', '_spin_corr_threshold', '_popt_subset_min'):
        widget = getattr(main_window, name)
        widget.setValue(widget.value() + widget.singleStep())
    main_window._show_optimizer_graph()
    dialog = main_window._simple_optimizer_report_dialog
    dialog.resize(820, 620)
    app.processEvents()
    notice = dialog._optimizer_settings_notice
    assert notice.layout().count() == 2
    assert notice._changes.count() == 4
    assert dialog.size().width() == 820 and dialog.size().height() == 620
    assert dialog._overview_scroll.horizontalScrollBar().maximum() == 0
    assert notice.geometry().right() < dialog.width()
    assert dialog._save_json.mapTo(dialog, dialog._save_json.rect().bottomRight()).y() < 620
    assert dialog.grab().save(str(tmp_path / 'changed_settings_820x620.png'))


def test_running_generation_still_rejects_results_after_setting_change(main_window):
    from tests.test_gui_smoke_warning_failure import (
        _activate_optimizer_dispatch, _seed_completed_report,
    )
    _seed_completed_report(main_window)
    worker, generation = _activate_optimizer_dispatch(main_window)
    try:
        main_window._spin_subset.setValue(main_window._spin_subset.value() + 2)
        assert main_window._optimizer_run_scope_dirty
        main_window._on_popt_stage2_full_result(
            _saved_stage2_result(), worker, generation)
        main_window._on_popt_done(worker, generation)
        assert main_window._popt_stage2_result is None
        assert not main_window._btn_optimizer_graph.isEnabled()
    finally:
        main_window._popt_worker = None
        main_window._popt_active_generation = None
