"""Shared Qt Style Sheets (QSS) rendered with the selected theme.

Color tokens such as ``__BG_BASE__`` are defined in ``theme.py``.
Use ``get_app_style()`` to resolve colors and arrow-image paths before
passing the returned style sheet to ``QWidget.setStyleSheet()``.
"""

from pathlib import Path
from typing import Optional

from src.gui import theme as _theme

# Light-gray arrows are used on dark themes; dark-gray variants on light themes.
# The images serve spin-box buttons and combo-box drop-down indicators.
_ASSETS = Path(__file__).resolve().parent / "assets"
_SPIN_UP_DARK = (_ASSETS / "spin_up.png").as_posix()
_SPIN_DOWN_DARK = (_ASSETS / "spin_down.png").as_posix()
_SPIN_UP_LIGHT = (_ASSETS / "spin_up_light.png").as_posix()
_SPIN_DOWN_LIGHT = (_ASSETS / "spin_down_light.png").as_posix()

QSS_TEMPLATE = """
QMainWindow {
    background-color: __BG_BASE__;
    color: __TEXT_BRIGHT__;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

QWidget {
    background-color: __BG_BASE__;
    color: __TEXT_PRIMARY__;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 14px;
}

QGroupBox {
    border: 1px solid __BORDER__;
    border-radius: 8px;
    margin-top: 2ex;
    padding: 10px;
    background-color: __BG_PANEL__;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 5px;
    color: __ACCENT_BRIGHT__;
    font-weight: bold;
}

QPushButton {
    background-color: __BG_ELEVATED__;
    color: __TEXT_BRIGHT__;
    border: 1px solid __BORDER_INPUT__;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: __BG_HOVER__;
    border-color: __ACCENT_BRIGHT__;
}

QPushButton:pressed {
    background-color: __BG_PRESSED__;
    border-color: __ACCENT_DIM__;
}

QPushButton#PrimaryButton {
    background-color: __ACCENT__;
    color: __ON_ACCENT__;
    border: None;
}

QPushButton#PrimaryButton:hover {
    background-color: __ACCENT_HOVER__;
}

QPushButton#PrimaryButton:pressed {
    background-color: __ACCENT_PRESSED__;
}

/* A locked control must look locked while its text stays readable, for example
   during an optimization. __TEXT_DISABLED__ is too faint to read a setting. */
QPushButton:disabled, QToolButton:disabled {
    color: __TEXT_MUTED__;
}

QPushButton#PrimaryButton:disabled {
    background-color: __BG_PRESSED__;
    color: __TEXT_MUTED__;
}

/* Reduced padding leaves room for glyphs in compact IconButton controls. */
QPushButton#IconButton {
    padding: 2px;
}

/* A full-width action button in a narrow step list keeps its text
   rather than 32 px of side padding. */
QPushButton#CompactActionButton {
    padding: 8px 4px;
}

QLabel {
    color: __TEXT_LABEL__;
}

QCheckBox {
    color: __TEXT_PRIMARY__;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid __ACCENT_DIM__;
    border-radius: 3px;
    background-color: __BG_BASE__;
}

QCheckBox::indicator:hover {
    border-color: __ACCENT_BRIGHT__;
    background-color: __BG_ELEVATED__;
}

QCheckBox::indicator:checked {
    border-color: __ACCENT_BRIGHT__;
    background-color: __ACCENT__;
}

QCheckBox::indicator:checked:hover {
    border-color: __ACCENT_BRIGHT2__;
    background-color: __ACCENT_HOVER__;
}

QCheckBox::indicator:disabled {
    border-color: __BORDER_INPUT__;
    background-color: __BG_PRESSED__;
}

/* A locked setting must still show its value, for example during an analysis. */
QCheckBox::indicator:checked:disabled {
    border-color: __ACCENT_DIM__;
    background-color: __ACCENT_DIM__;
}

QCheckBox:disabled {
    color: __TEXT_MUTED__;
}

QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: __BG_ELEVATED__;
    color: __TEXT_BRIGHT__;
    border: 1px solid __BORDER_INPUT__;
    border-radius: 4px;
    padding: 4px 8px;
    selection-background-color: __ACCENT__;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: __ACCENT_BRIGHT__;
}

QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    color: __TEXT_MUTED__;
}

/* Reserve a 24px right inset for the 22px spin-button column.
   Both buttons are positioned at the right border. */
QSpinBox, QDoubleSpinBox {
    padding: 4px 24px 4px 8px;
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    background-color: __BG_HOVER__;
    border-left: 1px solid __BORDER_INPUT__;
    border-bottom: 1px solid __BORDER_INPUT__;
    border-top-right-radius: 4px;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    background-color: __BG_HOVER__;
    border-left: 1px solid __BORDER_INPUT__;
    border-bottom-right-radius: 4px;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: __SPIN_HOVER__;
}

QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {
    background-color: __ACCENT__;
}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("__SPIN_UP__");
    width: 10px;
    height: 10px;
}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("__SPIN_DOWN__");
    width: 10px;
    height: 10px;
}

QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled,
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {
    image: none;
}

/* Use the same down-arrow asset for combo-box indicators. */
QComboBox::drop-down {
    subcontrol-origin: border;
    subcontrol-position: center right;
    width: 22px;
    background-color: __BG_HOVER__;
    border-left: 1px solid __BORDER_INPUT__;
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}

QComboBox::down-arrow {
    image: url("__SPIN_DOWN__");
    width: 10px;
    height: 10px;
}

QComboBox::down-arrow:disabled {
    image: none;
}

/* Separate panes with a 4px handle; use the theme's accent color on hover. */
QSplitter::handle {
    background-color: __BG_SPLITTER__;
}
QSplitter::handle:horizontal {
    width: 4px;
}
QSplitter::handle:vertical {
    height: 4px;
}
QSplitter::handle:hover {
    background-color: __ACCENT_BRIGHT__;
}
QSplitter::handle:pressed {
    background-color: __ACCENT__;
}

QSlider::groove:horizontal {
    border: 1px solid __BORDER_INPUT__;
    height: 6px;
    background: __BG_ELEVATED__;
    margin: 2px 0;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: __ACCENT_BRIGHT__;
    border: 2px solid __BG_PANEL__;
    width: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QSlider::handle:horizontal:hover {
    background: __ACCENT_BRIGHT2__;
}

QProgressBar {
    border: 1px solid __BORDER_INPUT__;
    border-radius: 4px;
    text-align: center;
    background-color: __BG_PANEL__;
    color: __TEXT_BRIGHT__;
}

QProgressBar::chunk {
    background-color: __ACCENT__;
    border-radius: 3px;
}

QMenuBar {
    background-color: __BG_PANEL__;
    color: __TEXT_PRIMARY__;
    border-bottom: 1px solid __BORDER__;
    padding: 2px 4px;
    spacing: 4px;
    font-size: 13px;
}

QMenuBar::item {
    background: transparent;
    color: __TEXT_PRIMARY__;
    padding: 6px 12px;
    border-radius: 4px;
}

QMenuBar::item:selected {
    background-color: __BG_ELEVATED__;
    color: __ACCENT_BRIGHT__;
}

QMenuBar::item:pressed {
    background-color: __ACCENT__;
    color: __ON_ACCENT__;
}

QMenu {
    background-color: __BG_PANEL__;
    color: __TEXT_PRIMARY__;
    border: 1px solid __BORDER__;
    padding: 4px;
}

QMenu::item {
    background: transparent;
    color: __TEXT_PRIMARY__;
    padding: 6px 24px;
    border-radius: 3px;
}

QMenu::item:selected {
    background-color: __ACCENT__;
    color: __ON_ACCENT__;
}

QMenu::item:disabled {
    color: __TEXT_DISABLED__;
}

QMenu::separator {
    height: 1px;
    background: __BORDER__;
    margin: 4px 8px;
}

QStatusBar {
    background-color: __BG_PRESSED__;
    color: __TEXT_STATUS__;
    border-top: 1px solid __BORDER__;
    font-size: 11px;
}

QStatusBar QLabel {
    color: __TEXT_STATUS__;
    padding: 2px 6px;
}

QToolTip {
    background-color: __BG_ELEVATED__;
    color: __TEXT_PRIMARY__;
    border: 1px solid __ACCENT_BRIGHT__;
    padding: 4px 6px;
}

QTabWidget::pane {
    border: 1px solid __BORDER__;
    background-color: __BG_PANEL__;
}

QTabBar::tab {
    background-color: __BG_TAB__;
    color: __TEXT_TAB__;
    padding: 6px 14px;
    border: 1px solid __BORDER__;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}

QTabBar::tab:selected {
    background-color: __ACCENT__;
    color: __ON_ACCENT__;
}

QTabBar::tab:hover:!selected {
    background-color: __BG_HOVER__;
}

QScrollBar:vertical {
    background: __BG_PRESSED__;
    width: 10px;
    border: none;
}

QScrollBar::handle:vertical {
    background: __BORDER_INPUT__;
    border-radius: 5px;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background: __ACCENT_BRIGHT__;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background: __BG_PRESSED__;
    height: 10px;
    border: none;
}

QScrollBar::handle:horizontal {
    background: __BORDER_INPUT__;
    border-radius: 5px;
    min-width: 20px;
}

QScrollBar::handle:horizontal:hover {
    background: __ACCENT_BRIGHT__;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
"""


def get_app_style(theme: Optional["_theme.Theme"] = None) -> str:
    """Return the QSS rendered for the current theme (or a given theme)."""
    resolved = theme or _theme.current_theme()
    qss = _theme.render_qss(QSS_TEMPLATE, resolved)
    # Use absolute, forward-slash paths for the selected arrow variants.
    spin_up, spin_down = (
        (_SPIN_UP_DARK, _SPIN_DOWN_DARK) if resolved.dark
        else (_SPIN_UP_LIGHT, _SPIN_DOWN_LIGHT)
    )
    return qss.replace("__SPIN_UP__", spin_up).replace("__SPIN_DOWN__", spin_down)
