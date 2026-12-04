"""Check saved-preset toolbar placement with an empty or populated preset directory.

The saved-preset button remains in the toolbar, and the open-file button
is visible and unobstructed in the tested window layout.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QToolBar, QToolButton  # noqa: E402

from src.gui.preprocess.main_window import MainWindow  # noqa: E402


def _toolbar_and_buttons(window: MainWindow):
    toolbar = window.findChild(QToolBar)
    assert toolbar is not None
    saved_buttons = [
        button for button in window.findChildren(QToolButton)
        if button.text() == "保存済み ▾"
    ]
    assert len(saved_buttons) == 1
    open_file = next(
        action for action in toolbar.actions() if action.text() == "ファイルを開く…"
    )
    return toolbar, saved_buttons[0], toolbar.widgetForAction(open_file)


@pytest.mark.parametrize("with_presets", [False, True], ids=["empty", "with-presets"])
def test_saved_preset_button_sits_in_toolbar_without_overlapping_open_file(
    app, tmp_path, monkeypatch, with_presets,
):
    presets = tmp_path / "presets" / "preprocess"
    presets.mkdir(parents=True)
    if with_presets:
        (presets / "example.json").write_text(
            '{"schema_version": "1.0", "steps": []}', encoding="utf-8"
        )
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", presets)

    window = MainWindow()
    try:
        window.show()
        app.processEvents()
        toolbar, saved_button, open_file = _toolbar_and_buttons(window)

        assert saved_button.isVisible()
        assert toolbar.isAncestorOf(saved_button)
        menu_items = [(a.text(), a.isEnabled()) for a in saved_button.menu().actions()]
        if with_presets:
            assert menu_items == [("example", True)]
        else:
            assert menu_items == [("(保存済みの設定なし)", False)]

        assert open_file is not None and open_file.isVisible()
        center = open_file.mapTo(window, open_file.rect().center())
        hit = window.childAt(center)
        assert hit is open_file or open_file.isAncestorOf(hit)
        assert not saved_button.geometry().intersects(open_file.geometry())
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
