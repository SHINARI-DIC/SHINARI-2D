"""Display disk preferences and their compact, translated settings control."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QFormLayout

from src import i18n
from src.gui import display_cache_ui


@pytest.fixture
def readable_settings_app(app):
    """Give offscreen Qt real Japanese/English metrics instead of missing glyphs."""
    previous = QFont(app.font())
    registered = []
    try:
        for filename in ("segoeui.ttf", "meiryo.ttc"):
            path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
            if path.is_file():
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id >= 0:
                    registered.append(font_id)
        if "Meiryo" in QFontDatabase.families():
            app.setFont(QFont("Meiryo", 9))
        assert all(QFontMetrics(app.font()).inFontUcs4(ord(c)) for c in "表示用ディスクDisplay disk")
        yield app
    finally:
        app.setFont(previous)
        for font_id in reversed(registered):
            QFontDatabase.removeApplicationFont(font_id)


@pytest.mark.parametrize("contents", [
    None, "{broken", "[]", "null", "1", "{}",
    *[json.dumps({"display_cache_disk_mib": value})
      for value in (-1, 65537, 1.5, "20480", None, True, [], {})],
])
def test_invalid_or_missing_disk_preference_uses_default(tmp_path, contents):
    path = tmp_path / "app_preferences.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    assert display_cache_ui.load_disk_limit(path) == 20480


@pytest.mark.parametrize("value", [0, 1, 2048, 20480, 65536])
def test_disk_preference_roundtrip_preserves_other_settings(tmp_path, value):
    path = tmp_path / "config" / "app_preferences.json"
    path.parent.mkdir()
    existing = {"language": "en", "theme": "dark", "display_cache_memory_mib": 512}
    path.write_text(json.dumps(existing), encoding="utf-8")

    display_cache_ui.save_disk_limit(value, path)

    assert display_cache_ui.load_disk_limit(path) == value
    assert json.loads(path.read_text(encoding="utf-8")) == {
        **existing, "display_cache_disk_mib": value}
    assert list(path.parent.iterdir()) == [path]


def test_disk_preference_can_create_missing_settings_folder(tmp_path):
    path = tmp_path / "config" / "app_preferences.json"
    display_cache_ui.save_disk_limit(0, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"display_cache_disk_mib": 0}


@pytest.mark.parametrize("value", [-1, 65537, 1.5, "2048", None, True])
def test_saving_invalid_disk_limit_leaves_preferences_unchanged(tmp_path, value):
    path = tmp_path / "app_preferences.json"
    original = b'{"language":"ja","display_cache_disk_mib":1024}'
    path.write_bytes(original)
    with pytest.raises(ValueError, match="display disk limit"):
        display_cache_ui.save_disk_limit(value, path)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("contents", ["{broken", "[]", "null"])
def test_saving_disk_limit_does_not_overwrite_invalid_preferences(tmp_path, contents):
    path = tmp_path / "app_preferences.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        display_cache_ui.save_disk_limit(2048, path)
    assert path.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize("language", ["ja", "en"])
def test_display_disk_control_loads_saves_and_fits_settings_dialog(readable_settings_app, monkeypatch, language):
    from src.gui.app_window import MainWindow

    app = readable_settings_app
    monkeypatch.setattr(i18n, "_LANG", language)
    display_cache_ui.save_memory_limit(512)
    display_cache_ui.save_disk_limit(1024)
    window = MainWindow()
    try:
        spin = window._spin_display_cache_disk
        form = window._display_settings_form
        memory_row, _ = form.getWidgetPosition(window._spin_display_cache_memory)
        disk_row, disk_role = form.getWidgetPosition(spin)
        assert disk_row == memory_row + 1 and disk_role == QFormLayout.FieldRole
        label = form.labelForField(spin)
        assert label.text() == i18n.tr("表示用ディスク:")
        assert spin.value() == 1024
        assert (spin.minimum(), spin.maximum(), spin.singleStep()) == (0, 65536, 256)
        assert spin.suffix() == " MiB"
        assert "20480 MiB" in spin.toolTip() and "20 GiB" in spin.toolTip()
        assert len(spin.toolTip().splitlines()) <= 2

        spin.setValue(0)
        spin.editingFinished.emit()
        assert spin.text() == i18n.tr("残さない（0 MiB）")
        assert display_cache_ui.load_disk_limit() == 0
        assert display_cache_ui.load_memory_limit() == 512

        window._open_display_settings()
        dialog = window._display_settings_dialog
        assert dialog.minimumSizeHint().width() <= 820
        assert dialog.minimumSizeHint().height() <= 620
        dialog.resize(820, 620)
        app.processEvents()
        assert spin.isVisible() and label.isVisible()
        for widget in (spin, label, window._spin_display_cache_memory):
            top_left = widget.mapTo(dialog, widget.rect().topLeft())
            bottom_right = widget.mapTo(dialog, widget.rect().bottomRight())
            assert dialog.rect().contains(top_left)
            assert dialog.rect().contains(bottom_right)
        assert label.width() >= label.fontMetrics().horizontalAdvance(label.text())
    finally:
        window._shell_force_close = True
        assert window.close()


def test_disk_preference_write_failure_is_explained_without_raw_exception(main_window, monkeypatch):
    def fail(_value):
        raise OSError("internal English error")

    monkeypatch.setattr(display_cache_ui, "save_disk_limit", fail)
    main_window._spin_display_cache_disk.setValue(1024)
    main_window._save_display_cache_disk()
    assert main_window.statusBar().currentMessage() == i18n.tr(
        "表示用ディスクの設定を保存できませんでした。保存先の空き容量と権限を確認してください。")
    assert "internal English error" not in main_window.statusBar().currentMessage()


def test_a_changed_limit_applies_at_once_and_keeps_copies_after_close(main_window):
    """Raising the limit, then closing the tab, keeps copies within the new limit."""
    display_cache_ui.save_disk_limit(1)
    window = main_window
    service = window._new_display_preparation_service("projectA.dicproj")
    root = service._store.cache_root
    policy = service._store._cache_policy
    assert policy.limit_bytes == 1024 ** 2
    (root / "copies.npy").write_bytes(b"x" * (2 * 1024 ** 2))
    spin = window._spin_display_cache_disk
    spin.setValue(4)
    spin.editingFinished.emit()
    assert display_cache_ui.load_disk_limit() == 4
    assert policy.limit_bytes == 4 * 1024 ** 2
    service.close()
    window._shell_force_close = True
    assert window.close()
    gc.collect()
    assert policy.wait_idle(10)
    policy.cleanup()
    assert (root / "copies.npy").exists()


def test_two_windows_do_not_write_back_each_others_old_values(app):
    from src.gui.app_window import MainWindow

    first, second = MainWindow(), MainWindow()
    try:
        second._open_display_settings()             # open before the change
        first._open_display_settings()
        first._spin_display_cache_disk.setValue(8192)
        first._spin_display_cache_disk.editingFinished.emit()
        first._spin_display_cache_memory.setValue(1024)
        first._spin_display_cache_memory.editingFinished.emit()
        assert display_cache_ui.load_disk_limit() == 8192
        assert display_cache_ui.load_memory_limit() == 1024
        # Leaving the stale fields unchanged saves nothing.
        second._spin_display_cache_disk.editingFinished.emit()
        second._spin_display_cache_memory.editingFinished.emit()
        assert display_cache_ui.load_disk_limit() == 8192
        assert display_cache_ui.load_memory_limit() == 1024
        # Opening the settings again shows the saved values without saving.
        second._open_display_settings()
        assert second._spin_display_cache_disk.value() == 8192
        assert second._spin_display_cache_memory.value() == 1024
        second._spin_display_cache_disk.setValue(2048)
        second._spin_display_cache_disk.editingFinished.emit()
        assert display_cache_ui.load_disk_limit() == 2048
        assert display_cache_ui.load_memory_limit() == 1024
    finally:
        for window in (first, second):
            window._shell_force_close = True
            assert window.close()
