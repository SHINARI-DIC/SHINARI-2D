"""Enter in a number field only takes in the value; it starts no heavy work.

The graph's filter window is a dialog, and a dialog presses its default push
button on Enter. Its first button applies the filter to every result, so
typing a window length and pressing Enter started that work.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from src.core.temporal_filter import TemporalFilterParameters
from src.gui.subset_timeseries_dialog import _TimeSeriesFilterDialog


def _type(spin, text: str, key=Qt.Key_Return) -> None:
    spin.setFocus()
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, key)


def test_enter_in_a_filter_field_only_takes_in_the_value(app):
    dialog = _TimeSeriesFilterDialog()
    requested = []
    dialog.apply_all_requested.connect(requested.append)
    changed = []
    dialog.parameters_changed.connect(changed.append)
    dialog.set_parameters(TemporalFilterParameters(
        enabled=True, hampel_on=True, median_on=True))
    dialog.show()
    QTest.qWait(10)
    assert dialog._btn_apply_all.isEnabled()
    try:
        for key in (Qt.Key_Return, Qt.Key_Enter):
            _type(dialog._spin_hampel_window, "8", key)
            # The even window moved to the next odd one and reached the graph.
            assert dialog._spin_hampel_window.value() == 9
            assert changed and changed[-1].hampel_window == 9
            _type(dialog._spin_hampel_sigma, "2.5", key)
            assert dialog._spin_hampel_sigma.value() == 2.5
            assert requested == []
            assert dialog.isVisible()
        assert not any(button.isDefault() or button.autoDefault()
                       for button in dialog.findChildren(QPushButton))
        # The button itself still applies the filter, also with Enter once
        # Tab has moved the focus to it.
        dialog._btn_apply_all.click()
        assert len(requested) == 1 and requested[0].hampel_window == 9
        for key in (Qt.Key_Return, Qt.Key_Enter):
            dialog._btn_apply_all.setFocus()
            QTest.keyClick(dialog._btn_apply_all, key)
        assert len(requested) == 3
        close_button = next(button for button in dialog.findChildren(QPushButton)
                            if button is not dialog._btn_apply_all)
        close_button.setFocus()
        QTest.keyClick(close_button, Qt.Key_Return)
        assert not dialog.isVisible() and len(requested) == 3
    finally:
        dialog.close()
