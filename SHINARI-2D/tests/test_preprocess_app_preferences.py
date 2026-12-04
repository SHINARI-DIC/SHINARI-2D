"""Check saved language, theme, translator presence and startup source order
for the standalone image-processing window.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import preprocess_app  # noqa: E402

import src.main as main_module  # noqa: E402
from src import i18n  # noqa: E402
from src.gui import theme  # noqa: E402
from src.gui.styles import get_app_style  # noqa: E402


@pytest.fixture
def saved_preferences(app, tmp_path, monkeypatch):
    """Point both preference readers at a scratch file and restore afterwards."""

    pref = tmp_path / "app_preferences.json"
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    previous_language = i18n.get_language()
    previous_theme = theme.current_theme().id
    previous_style = app.styleSheet()
    previous_name = app.applicationName()
    windows = []

    def write(**values):
        pref.write_text(json.dumps(values), encoding="utf-8")
        return windows

    yield write

    for window in windows:
        window.close()
        window.deleteLater()
    app.processEvents()
    translator = main_module._QT_BASE_TRANSLATOR
    if translator is not None:
        app.removeTranslator(translator)
        main_module._QT_BASE_TRANSLATOR = None
    i18n.set_language(previous_language)
    theme.set_theme(previous_theme)
    app.setStyleSheet(previous_style)
    app.setApplicationName(previous_name)


def test_saved_english_and_theme_reach_the_standalone_window(app, saved_preferences):
    other_theme = next(tid for tid in theme.THEMES if tid != theme.DEFAULT_THEME_ID)
    windows = saved_preferences(language="en", theme=other_theme)
    i18n.set_language("ja")
    theme.set_theme(theme.DEFAULT_THEME_ID)

    window = preprocess_app.create_window(app)
    windows.append(window)

    assert i18n.get_language() == "en"
    assert window.windowTitle() == "Image processing — preview and adjustment"
    assert theme.current_theme().id == other_theme
    # The application stylesheet matches the saved theme.
    assert app.styleSheet() == get_app_style()
    assert app.styleSheet() != get_app_style(theme.THEMES[theme.DEFAULT_THEME_ID])
    # English needs no Japanese translation of Qt's standard buttons.
    assert main_module._QT_BASE_TRANSLATOR is None


def test_saved_japanese_leaves_a_qt_base_translator_installed(
    app, saved_preferences,
):
    windows = saved_preferences(language="ja")
    i18n.set_language("en")

    window = preprocess_app.create_window(app)
    windows.append(window)

    assert i18n.get_language() == "ja"
    assert window.windowTitle() == "画像処理 — プレビューと調整"
    assert theme.current_theme().id == theme.DEFAULT_THEME_ID
    # Japanese preferences leave a Qt base translator installed.
    assert main_module._QT_BASE_TRANSLATOR is not None


def test_main_source_uses_create_window_after_preference_setup():
    """Check source order in create_window() and direct calls in main()."""

    source = (_ROOT / "scripts" / "preprocess_app.py").read_text(encoding="utf-8")
    create = source[source.index("def create_window("):source.index("def main(")]
    main_body = source[source.index("def main("):]
    assert (
        create.index("apply_saved_ui_preferences(app)")
        < create.index("app.setStyleSheet(get_app_style())")
        < create.index("return MainWindow()")
    )
    assert "win = create_window(app)" in main_body
    assert "MainWindow()" not in main_body
    assert "setStyleSheet" not in main_body
