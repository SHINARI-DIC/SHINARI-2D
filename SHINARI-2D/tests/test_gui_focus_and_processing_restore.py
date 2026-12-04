"""Focused controls retain Space and minimized processing windows reopen."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QWidget
import pytest


@pytest.mark.parametrize("kind", ["checkbox", "button", "text"])
def test_focused_control_keeps_space_and_viewport_keeps_playback(main_window, app, kind):
    activated = []
    shortcuts = [s for s in main_window.findChildren(QShortcut) if s.key().toString() == "Space"]
    assert len(shortcuts) == 1
    shortcuts[0].activated.disconnect()
    shortcuts[0].activated.connect(lambda: activated.append("playback"))
    controls = {"checkbox": QCheckBox, "button": QPushButton, "text": QLineEdit}
    control = controls[kind](main_window)
    clicked = []
    if kind == "button":
        control.clicked.connect(lambda: clicked.append(True))
    control.show()
    main_window.show()
    control.setFocus()
    app.processEvents()
    assert app.focusWidget() is control
    QTest.keyClick(control, Qt.Key_Space)
    app.processEvents()
    assert activated == []
    if kind == "checkbox":
        assert control.isChecked()
    elif kind == "button":
        assert clicked == [True]
    else:
        assert control.text() == " "
    main_window._viewport.setFocus()
    app.processEvents()
    QTest.keyClick(main_window._viewport, Qt.Key_Space)
    app.processEvents()
    assert activated == ["playback"]


def test_existing_minimized_processing_window_is_restored(main_window, app, monkeypatch):
    panel = main_window._imaging_panel
    window = QWidget()
    monkeypatch.setattr(panel, "_aip_window", window)
    try:
        window.showMinimized()
        app.processEvents()
        assert window.isMinimized()
        panel.launch_aip_window()
        app.processEvents()
        assert not window.isMinimized()
        assert window.isVisible()
    finally:
        window.close()
