"""Axis range and tick spacing fields of the subset time-series dialog.

Text that is not a number used to stay in the field while the plot kept the
previous value, and a minimum at or above the maximum was accepted. The field
now shows the value in use again, and such a minimum or maximum returns to the
previous value.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFormLayout, QLabel, QLineEdit

from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog
from src.i18n import tr


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _fields(dialog: SubsetTimeSeriesDialog, label_text: str) -> list[QLineEdit]:
    container = dialog._settings_scroll.widget()
    for form in container.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            label_item = form.itemAt(row, QFormLayout.LabelRole)
            field_item = form.itemAt(row, QFormLayout.FieldRole)
            label = label_item.widget() if label_item is not None else None
            if isinstance(label, QLabel) and label.text() == tr(label_text):
                field = field_item.widget()
                if isinstance(field, QLineEdit):
                    return [field]
                return field.findChildren(QLineEdit)
    raise AssertionError(label_text)


def _type(edit: QLineEdit, text: str) -> None:
    edit.selectAll()
    QTest.keyClicks(edit, text)
    QTest.keyClick(edit, Qt.Key_Return)


@pytest.fixture
def dialog(app):
    dialog = SubsetTimeSeriesDialog()
    settings = dialog._plot_settings
    settings.xmin = settings.xmax = settings.ymin = settings.ymax = None
    settings.xtick_step = settings.ytick_step = None
    dialog._settings_scroll.setWidget(dialog._build_settings_container())
    yield dialog
    dialog._save_timer.stop()
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("label, attrs", [
    ("X範囲", ("xmin", "xmax")),
    ("Y範囲", ("ymin", "ymax")),
])
def test_unreadable_range_text_shows_the_value_in_use(dialog, label, attrs):
    low, high = _fields(dialog, label)
    _type(low, "1,5")
    assert getattr(dialog._plot_settings, attrs[0]) is None
    assert low.text() == ""
    _type(high, "8")
    assert getattr(dialog._plot_settings, attrs[1]) == 8.0
    _type(high, "a")
    assert getattr(dialog._plot_settings, attrs[1]) == 8.0
    assert high.text() == "8.0"


@pytest.mark.parametrize("label, attrs", [
    ("X範囲", ("xmin", "xmax")),
    ("Y範囲", ("ymin", "ymax")),
])
def test_minimum_not_below_maximum_returns_to_previous(dialog, label, attrs):
    low, high = _fields(dialog, label)
    _type(low, "10")
    assert getattr(dialog._plot_settings, attrs[0]) == 10.0
    _type(high, "5")
    assert getattr(dialog._plot_settings, attrs[1]) is None
    assert high.text() == ""
    _type(high, "20")
    assert getattr(dialog._plot_settings, attrs[1]) == 20.0
    _type(low, "20")
    assert getattr(dialog._plot_settings, attrs[0]) == 10.0
    assert low.text() == "10.0"
    # An empty field still means automatic.
    low.clear()
    QTest.keyClick(low, Qt.Key_Return)
    assert getattr(dialog._plot_settings, attrs[0]) is None


@pytest.mark.parametrize("label, attr", [
    ("X目盛り間隔", "xtick_step"),
    ("Y目盛り間隔", "ytick_step"),
])
def test_unreadable_tick_spacing_shows_the_value_in_use(dialog, label, attr):
    (edit,) = _fields(dialog, label)
    _type(edit, "0.5")
    assert getattr(dialog._plot_settings, attr) == 0.5
    _type(edit, "0,5")
    assert getattr(dialog._plot_settings, attr) == 0.5
    assert edit.text() == "0.5"
