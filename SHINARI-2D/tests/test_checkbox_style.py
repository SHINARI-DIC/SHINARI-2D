import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QCheckBox, QStyle, QStyleOptionButton

from src.gui import theme
from src.gui.styles import get_app_style


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_checkbox_qss_defines_visible_indicator_border():
    qss = get_app_style(theme.current_theme())
    assert "QCheckBox::indicator" in qss
    assert f"border: 1px solid {theme.c('accent_dim')};" in qss
    assert "QCheckBox::indicator:checked" in qss
    assert "QCheckBox::indicator:hover" in qss


def test_checkbox_indicator_has_stable_click_target_size():
    app = _app()
    checkbox = QCheckBox("Detrend")
    checkbox.setStyleSheet(get_app_style())   # widget-local (avoid global setStyleSheet)
    checkbox.show()
    app.processEvents()

    opt = QStyleOptionButton()
    checkbox.initStyleOption(opt)
    rect = checkbox.style().subElementRect(
        QStyle.SE_CheckBoxIndicator, opt, checkbox
    )
    assert rect.width() >= 14
    assert rect.height() >= 14
    checkbox.deleteLater()


def _indicator_colour(style_sheet: str, *, checked: bool, enabled: bool) -> QColor:
    """Render a checkbox and read the middle of its indicator."""
    app = _app()
    checkbox = QCheckBox("Sequential")
    checkbox.setStyleSheet(style_sheet)
    checkbox.setChecked(checked)
    checkbox.setEnabled(enabled)
    checkbox.show()
    app.processEvents()
    opt = QStyleOptionButton()
    checkbox.initStyleOption(opt)
    rect = checkbox.style().subElementRect(QStyle.SE_CheckBoxIndicator, opt, checkbox)
    image = checkbox.grab().toImage()
    ratio = image.devicePixelRatio()
    centre = rect.center()
    colour = image.pixelColor(int(centre.x() * ratio), int(centre.y() * ratio))
    checkbox.close()
    checkbox.deleteLater()
    return colour


def _distance(a: QColor, b: QColor) -> int:
    return abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue())


@pytest.mark.parametrize("theme_id", sorted(theme.THEMES))
def test_locked_checkbox_still_shows_that_it_is_checked(theme_id):
    """Settings are locked during an analysis: checked must not read as unchecked."""
    style_sheet = get_app_style(theme.THEMES[theme_id])
    checked = _indicator_colour(style_sheet, checked=True, enabled=False)
    unchecked = _indicator_colour(style_sheet, checked=False, enabled=False)
    assert _distance(checked, unchecked) > 60
    assert checked.name().lower() == theme.THEMES[theme_id].accent_dim.lower()


@pytest.mark.parametrize("theme_id", sorted(theme.THEMES))
def test_locked_checkbox_differs_from_an_editable_one(theme_id):
    style_sheet = get_app_style(theme.THEMES[theme_id])
    locked = _indicator_colour(style_sheet, checked=False, enabled=False)
    editable = _indicator_colour(style_sheet, checked=False, enabled=True)
    assert locked != editable or theme.THEMES[theme_id].bg_pressed == theme.THEMES[theme_id].bg_base
