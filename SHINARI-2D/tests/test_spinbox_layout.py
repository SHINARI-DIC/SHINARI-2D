import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QSpinBox, QStyle, QStyleOptionSpinBox

from src.gui.styles import get_app_style
from src.gui.widgets import install_wheel_guard


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _spinbox_rects(spin):
    opt = QStyleOptionSpinBox()
    spin.initStyleOption(opt)
    style = spin.style()
    up = style.subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxUp, spin)
    edit = style.subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxEditField, spin)
    return up, edit


def test_spinbox_qss_keeps_button_gutter_out_of_edit_field():
    app = _app()
    spin = QSpinBox()
    # Apply the style to this widget without restyling other application widgets.
    spin.setStyleSheet(get_app_style())
    spin.setRange(0, 999)
    spin.setValue(333)
    spin.resize(140, 29)
    spin.show()
    app.processEvents()

    up, edit = _spinbox_rects(spin)
    assert edit.right() < up.left()
    assert up.width() >= 22
    assert up.left() - edit.right() - 1 >= 20
    assert edit.width() >= 70
    spin.deleteLater()


def test_wheel_guard_expands_fixed_spinbox_width_for_visible_text():
    app = _app()
    spin = QDoubleSpinBox()
    spin.setStyleSheet(get_app_style())   # Widget-local (avoids an app-wide setStyleSheet)
    spin.setRange(0.0, 1_000_000.0)
    spin.setDecimals(6)
    spin.setValue(0.333)
    spin.setFixedWidth(62)
    spin.show()
    install_wheel_guard(app)
    app.processEvents()

    _up, edit = _spinbox_rects(spin)
    text_width = spin.fontMetrics().horizontalAdvance(spin.text())
    assert spin.width() > 62
    assert edit.width() >= text_width
    spin.deleteLater()
