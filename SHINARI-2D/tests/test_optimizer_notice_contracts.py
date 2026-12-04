"""Notice wording, observed settings, and small report windows."""
from __future__ import annotations

import ast
import inspect
import json
import textwrap

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QMessageBox, QScrollArea

from src.gui.app_window import MainWindow
from src.gui.optimizer_settings_notice import OptimizerSettingsNotice
from src.i18n import get_language, set_language
from tests.test_optimizer_report_retention import _completed_report
from tests.test_standard_carryover_gui import readable_render_font


HEADINGS = {
    "ja": "計算時から条件が変更されています",
    "en": "Settings have changed since the calculation",
}


def _ordinary_watched_controls():
    """Read the widgets connected to standard Qt change signals."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(
        MainWindow._connect_optimizer_authority_invalidation)))
    function, = tree.body
    matches = [
        node.value for node in function.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "names"
                for target in node.targets)
    ]
    value, = matches
    assert isinstance(value, ast.Tuple)
    names = []
    for item in value.elts:
        assert isinstance(item, ast.Constant) and isinstance(item.value, str)
        names.append(item.value)
    return tuple(names)


@pytest.mark.parametrize("method,weight_control", [
    ("TplMatch", "_spin_disp_reg_wavelength"), ("muDIC", "_spin_disp_reg_lambda"),
])
def test_optimizer_snapshot_and_invalidation_cover_same_controls(main_window, method, weight_control):
    from src.gui.ui_profile import UiProfile
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    main_window._combo_method.setCurrentIndex(main_window._combo_method.findData(method))
    names = _ordinary_watched_controls()
    assert len(names) == len(set(names))
    assert "_combo_icgn_shape" in names
    snapshot = main_window._optimizer_settings_snapshot()
    assert set(snapshot) == set(names) | {weight_control, "source_path", "reference_path"}
    # Both coefficient editors share the wavelength widget's weightChanged signal.
    _completed_report(main_window)
    main_window._stage2_result_current_run = True
    control = getattr(main_window, weight_control)
    control.setValue(control.value() + control.singleStep())
    assert not main_window._stage2_result_current_run
    assert main_window._optimizer_settings_changes()


def test_entering_analysis_subset_preserves_current_comparison(main_window):
    _completed_report(main_window)
    main_window._stage2_result_current_run = True
    main_window._spin_subset.setValue(main_window._spin_subset.value() + 2)
    assert main_window._stage2_result_current_run
    assert main_window._optimizer_settings_changes()
    main_window._spin_roi_x.setValue(main_window._spin_roi_x.value() + 1)
    assert not main_window._stage2_result_current_run


@pytest.mark.parametrize("language", ["ja", "en"])
def test_optimizer_notice_heading_and_change_text_are_literal(app, language):
    previous_language = get_language()
    notice = None
    try:
        set_language(language)
        notice = OptimizerSettingsNotice()
        assert notice.isHidden()
        assert notice._message.text() == HEADINGS[language]
        notice.set_changes((("Subset:", "21", "25"),))
        assert not notice.isHidden()
        assert notice.layout().count() == 2
        expected = (
            "Subset: 計算時 21 → 現在 25" if language == "ja"
            else "Subset: 21 when calculated → 25 now"
        )
        assert notice._changes.currentText() == expected
        assert notice._changes.toolTip() == expected
        assert notice._changes.itemData(0, Qt.ToolTipRole) == expected
        assert notice._changes.accessibleName() == (
            "変更した条件（計算時 → 現在）" if language == "ja"
            else "Changed settings (when calculated → now)"
        )
        notice.set_changes(())
        assert notice.isHidden()
        assert notice._message.text() == HEADINGS[language]
    finally:
        if notice is not None:
            notice.close()
            notice.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        set_language(previous_language)


def _rect_in(widget, ancestor):
    rect = widget.rect()
    rect.moveTopLeft(widget.mapTo(ancestor, rect.topLeft()))
    return rect


@pytest.mark.parametrize("language", ["ja", "en"])
def test_changed_settings_reports_fit_820_by_620(
        app, tmp_path, monkeypatch, readable_render_font, language):
    # The font fixture runs before this constructor. Constructing first can fix
    # Qt minimum sizes from missing glyphs even if a font is installed afterward.
    previous_language = get_language()
    window = dialog = None
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    try:
        set_language(language)
        window = MainWindow()
        with readable_render_font(window):
            _completed_report(window)
            for name in ("_spin_subset", "_spin_roi_x",
                         "_spin_corr_threshold", "_popt_subset_min"):
                control = getattr(window, name)
                old = control.value()
                control.setValue(old + control.singleStep())
                assert control.value() != old
            changes = window._optimizer_settings_changes()
            assert len(changes) == 4
            window._show_optimizer_graph()
            dialog = window._simple_optimizer_report_dialog
            dialog.resize(820, 620)
            dialog.show()
            app.processEvents()
            assert (dialog.width(), dialog.height()) == (820, 620)
            notice = dialog._optimizer_settings_notice
            assert notice.isVisible()
            assert notice._message.text() == HEADINGS[language]
            assert notice.layout().count() == 2
            assert notice._changes.count() == len(changes)
            assert not notice._message.wordWrap()
            assert notice._message.fontMetrics().horizontalAdvance(
                notice._message.text()) <= notice._message.contentsRect().width()
            for widget in (notice, notice._message, notice._changes):
                assert widget.isVisible()
                assert dialog.rect().contains(_rect_in(widget, dialog))
            for index, (label, before, after) in enumerate(changes):
                notice._changes.setCurrentIndex(index)
                expected = (
                    f"{label.rstrip().rstrip(':：')}: 計算時 {before} → 現在 {after}"
                    if language == "ja" else
                    f"{label.rstrip().rstrip(':：')}: {before} when calculated → {after} now"
                )
                assert notice._changes.currentText() == expected
                assert notice._changes.toolTip() == expected
            notice._changes.setCurrentIndex(0)
            scrolls = dialog.findChildren(QScrollArea)
            assert scrolls
            for scroll in scrolls:
                assert scroll.horizontalScrollBar().maximum() == 0
                scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
                app.processEvents()
                assert scroll.verticalScrollBar().value() == scroll.verticalScrollBar().maximum()
                scroll.verticalScrollBar().setValue(0)
            buttons = (dialog._save_json,)
            for button in buttons:
                assert button.isVisible()
                assert dialog.rect().contains(_rect_in(button, dialog))
            app.processEvents()
            stem = f"notice_simple_{language}"
            assert dialog.grab().save(str(tmp_path / f"{stem}.png"))
            record = {
                "language": language, "report": "simple",
                "size": [dialog.width(), dialog.height()],
                "font": dialog.font().family(), "heading": notice._message.text(),
                "changes": list(changes),
                "horizontal_scroll_maxima": [
                    scroll.horizontalScrollBar().maximum() for scroll in scrolls],
                "buttons": [
                    {"text": button.text(), "visible": button.isVisible(),
                     "enabled": button.isEnabled(),
                     "rect": list(_rect_in(button, dialog).getRect())}
                    for button in buttons],
            }
            (tmp_path / f"{stem}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        if window is not None:
            window._shell_force_close = True
            assert window.close()
            window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        set_language(previous_language)
