"""Test batch action layout stability and sidebar wrapping event handling."""

from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QPushButton, QStyle, QStyleOptionButton

from src.core.dic_engine import DICParameters
from src import i18n
from src.gui.app_window import MainWindow, _SidebarTextWrapFilter
from src.gui.batch_panel import BatchAnalysisPanel
from src.gui.styles import get_app_style
from src.i18n import get_language, set_language, tr


@pytest.fixture
def private_preferences(monkeypatch, tmp_path):
    from src.gui import plot_export, theme, ui_profile

    preference_path = tmp_path / 'app_preferences.json'
    for module in (i18n, plot_export, theme, ui_profile):
        monkeypatch.setattr(module, '_PREF_PATH', preference_path)


@pytest.fixture
def styled_app(app, private_preferences):
    old_style = app.styleSheet()
    old_language = get_language()
    font_ids = []
    # Load available Windows fonts to supply text metrics for offscreen tests.
    for file in ('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/meiryo.ttc'):
        if Path(file).is_file():
            font_id = QFontDatabase.addApplicationFont(file)
            if font_id >= 0:
                font_ids.append(font_id)
    app.setStyleSheet(get_app_style())
    yield app
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    set_language(old_language)
    app.setStyleSheet(old_style)
    for font_id in font_ids:
        QFontDatabase.removeApplicationFont(font_id)


def _settle(app, button, count=16):
    samples = []
    for _ in range(count):
        app.processEvents(QEventLoop.AllEvents, 10)
        samples.append((button.text(), button.geometry().getRect(), button.minimumHeight()))
    assert len(set(samples[-8:])) == 1
    return samples[-1]


def _assert_text_fits(button):
    option = QStyleOptionButton()
    button.initStyleOption(option)
    rect = button.style().subElementRect(QStyle.SE_PushButtonContents, option, button)
    lines = button.text().splitlines()
    assert max(button.fontMetrics().horizontalAdvance(line) for line in lines) <= rect.width() + 1
    assert button.fontMetrics().lineSpacing() * len(lines) <= rect.height() + 6


@pytest.mark.parametrize('language', ['ja', 'en'])
def test_batch_button_and_status_stay_separate_and_settle_during_repeated_resizes(styled_app, language):
    app = styled_app
    set_language(language)
    panel = BatchAnalysisPanel(params_provider=DICParameters)
    scroll = MainWindow._wrap_in_scroll(panel)
    button = panel._btn_run
    button.setEnabled(True)
    scroll.show()
    try:
        # Repeat narrow and wide sizes to check wrapping and layout stability.
        for width in (240, 280, 320, 400, 600, 320, 280, 240) * 3:
            scroll.resize(width, 740)
            _settle(app, button)
            _assert_text_fits(button)
            assert button.geometry().bottom() < panel._lbl_status.geometry().top()
            assert panel._lbl_status.geometry().bottom() < panel._progress.geometry().top()
            assert scroll.horizontalScrollBar().maximum() == 0
            if language == 'ja':
                assert button.text() == tr('一括解析開始')
        # Status length must not compete with the action's horizontal space.
        previous_width = button.width()
        panel._lbl_status.setText('A long progress message with a descriptive input filename ' * 4)
        _settle(app, button)
        assert button.width() == previous_width
        _assert_text_fits(button)
        assert panel._lbl_status.wordWrap()
        for label in ('一括解析停止', '処理中…', '一括解析開始'):
            button.setText(tr(label))
            button.setEnabled(not button.isEnabled())
            _settle(app, button)
            _assert_text_fits(button)
        scroll.resize(600, 740)
        _settle(app, button)
        assert button.text() == tr('一括解析開始')
    finally:
        scroll.close()
        scroll.deleteLater()
        app.processEvents()


def test_sidebar_resize_events_are_deferred_and_coalesced(app, monkeypatch):
    button = QPushButton('Action')
    wrapper = _SidebarTextWrapFilter(button)
    calls = []
    monkeypatch.setattr(wrapper, '_rewrap', lambda widget: calls.append(widget))
    for _ in range(20):
        wrapper.eventFilter(button, QEvent(QEvent.Resize))
    assert calls == []
    assert button.property("sidebarTextWrapQueued") is True
    app.processEvents()
    assert calls == [button]
    assert not button.property('sidebarTextWrapQueued')
    button.deleteLater()
    app.processEvents()


def test_sidebar_queued_wrap_is_cancelled_when_control_is_destroyed(app, monkeypatch):
    button = QPushButton('Action')
    wrapper = _SidebarTextWrapFilter()
    calls = []
    monkeypatch.setattr(wrapper, '_rewrap', lambda widget: calls.append(widget))
    wrapper.eventFilter(button, QEvent(QEvent.Resize))
    callback_errors = []
    import sys
    monkeypatch.setattr(sys, "excepthook", lambda *args: callback_errors.append(args))
    shiboken6.delete(button)
    for _ in range(4):
        app.processEvents()
    assert callback_errors == []
    assert calls == []


def test_sidebar_guard_blocks_synchronous_reentry_and_clears_after_failure(app, monkeypatch):
    button = QPushButton('Action')
    wrapper = _SidebarTextWrapFilter(button)
    calls = []

    def reenter(widget):
        calls.append(widget)
        wrapper._rewrap(widget)
        raise ValueError('synthetic layout failure')

    monkeypatch.setattr(wrapper, '_rewrap_once', reenter)
    with pytest.raises(ValueError, match='synthetic'):
        wrapper._rewrap(button)
    assert calls == [button]
    assert not button.property('sidebarTextWrapInProgress')
    button.deleteLater()
    app.processEvents()


def test_sidebar_settled_wrap_does_not_write_the_same_minimum_height(app, monkeypatch):
    button = QPushButton('An action label that requires multiple lines')
    button.resize(120, 60)
    wrapper = _SidebarTextWrapFilter(button)
    wrapper.track(button)
    _settle(app, button)
    updates = []
    monkeypatch.setattr(button, 'setMinimumHeight', lambda height: updates.append(height))
    for _ in range(20):
        wrapper._rewrap(button)
    assert updates == []
    button.deleteLater()
    app.processEvents()
