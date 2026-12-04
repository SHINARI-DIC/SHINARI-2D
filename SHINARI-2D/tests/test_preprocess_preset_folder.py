"""Test image-processing preset folders and saved-settings labels.

File dialogs start in the Presets folder of User_Analysis_Output or the folder
used last. The Saved lists show that folder together with presets/preprocess.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog  # noqa: E402

from src.core import imaging  # noqa: E402
from src.gui import save_locations  # noqa: E402
from src.gui.imaging_panel import ImagingPanel  # noqa: E402
from src.gui.preprocess.batch_dialog import BatchDialog  # noqa: E402
from src.gui.preprocess.main_window import MainWindow  # noqa: E402
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import GaussianBlurStep  # noqa: E402


def _recording_dialog(calls: list, result: str):
    def dialog(_parent, _caption, directory, _filter=""):
        calls.append((directory, Path(directory).is_dir()))
        return result, ""
    return dialog


def _bundled(tmp_path: Path) -> Path:
    folder = tmp_path / "SHINARI-2D" / "presets" / "preprocess"
    folder.mkdir(parents=True)
    return folder


def _write_pipeline(path: Path, *steps) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ProcessingPipeline(steps=list(steps)).to_json(), encoding="utf-8")
    return path


def test_window_saves_and_opens_in_the_presets_folder(app, tmp_path, monkeypatch):
    bundled = tmp_path / "SHINARI-2D" / "presets" / "preprocess"
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", bundled)
    presets = save_locations.default_dir("presets")
    window = MainWindow()
    try:
        saves: list = []
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            _recording_dialog(saves, str(presets / "my_settings.json")),
        )
        window._on_save_preset()
        assert saves == [(str(presets), True)]
        assert (presets / "my_settings.json").is_file()
        assert not bundled.exists()

        # The Saved menu rescans the folder when it opens.
        window._builtin_menu.aboutToShow.emit()
        assert [action.text() for action in window._builtin_menu.actions()] == [
            "my_settings"
        ]

        shutil.rmtree(presets)
        opens: list = []
        monkeypatch.setattr(QFileDialog, "getOpenFileName", _recording_dialog(opens, ""))
        window._on_load_preset()
        assert opens == [(str(presets), True)]

        window._builtin_menu.aboutToShow.emit()
        assert [
            (action.text(), action.isEnabled())
            for action in window._builtin_menu.actions()
        ] == [("(保存済みの設定なし)", False)]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_window_remembers_the_folder_of_a_saved_preset(app, tmp_path, monkeypatch):
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", _bundled(tmp_path))
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    window = MainWindow()
    try:
        saves: list = []
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            _recording_dialog(saves, str(chosen / "elsewhere.json")),
        )
        window._on_save_preset()
        window._on_save_preset()
        assert saves[-1] == (str(chosen), True)
        opens: list = []
        monkeypatch.setattr(QFileDialog, "getOpenFileName", _recording_dialog(opens, ""))
        window._on_load_preset()
        assert opens == [(str(chosen), True)]
        # A preset saved in a folder of the user's own choice is offered too.
        window._builtin_menu.aboutToShow.emit()
        assert [action.text() for action in window._builtin_menu.actions()] == ["elsewhere"]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_loading_from_the_bundled_folder_does_not_move_the_save_folder(
    app, tmp_path, monkeypatch,
):
    bundled = _bundled(tmp_path)
    preset = _write_pipeline(bundled / "bundled.json")
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", bundled)
    window = MainWindow()
    try:
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_args: (str(preset), ""))
        window._on_load_preset()
        assert save_locations.current_dir("presets") == save_locations.default_dir("presets")
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_batch_dialog_opens_in_the_presets_folder(app, monkeypatch):
    # No presets folder next to the application or in the working folder.
    monkeypatch.setattr(BatchDialog, "_find_builtin_presets_dir", staticmethod(lambda: None))
    dialog = BatchDialog(ProcessingPipeline(steps=[]))
    try:
        opens: list = []
        monkeypatch.setattr(QFileDialog, "getOpenFileName", _recording_dialog(opens, ""))
        dialog._on_load_preset_file()
        assert opens == [(str(save_locations.default_dir("presets")), True)]
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_every_saved_list_shows_both_folders_and_prefers_the_user_file(
    app, tmp_path, monkeypatch,
):
    bundled = _bundled(tmp_path)
    _write_pipeline(bundled / "bundled_only.json")
    same_bundled = _write_pipeline(bundled / "Same.json")
    before = same_bundled.read_bytes()
    presets = save_locations.default_dir("presets")
    _write_pipeline(presets / "user_only.json")
    same_user = _write_pipeline(presets / "same.json", GaussianBlurStep(sigma=3.0))
    # Other kinds of presets share the folder; only image-processing ones are listed.
    (presets / "analysis.json").write_text(
        json.dumps({"method": "ZNCC", "subset_size": 21, "step_size": 5}), encoding="utf-8")
    (presets / "broken.json").write_text("{ broken", encoding="utf-8")

    expected = ["bundled_only", "same", "user_only"]
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", bundled)
    monkeypatch.setattr(imaging, "PRESETS_DIR", bundled)
    monkeypatch.setattr(
        BatchDialog, "_find_builtin_presets_dir", staticmethod(lambda: bundled))
    window = MainWindow()
    panel = ImagingPanel()
    dialog = BatchDialog(ProcessingPipeline(steps=[]))
    try:
        for menu in (window._builtin_menu, panel._builtin_menu):
            menu.aboutToShow.emit()
            assert [action.text() for action in menu.actions()] == expected
        combo = dialog._builtin_combo
        assert [combo.itemText(i) for i in range(1, combo.count())] == expected
        assert combo.itemData(combo.findText("same")) == str(same_user)

        # Choosing the shared name loads the user's file and changes neither file.
        next(a for a in window._builtin_menu.actions() if a.text() == "same").trigger()
        assert len(window.pipeline_panel.pipeline.steps) == 1
        next(a for a in panel._builtin_menu.actions() if a.text() == "same").trigger()
        assert json.loads(panel.pipeline_json())["steps"][0]["name"] == "gaussian_blur"
        assert same_bundled.read_bytes() == before
        assert same_user.is_file()
    finally:
        dialog.close()
        dialog.deleteLater()
        panel.close()
        panel.deleteLater()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_imaging_panel_saves_and_opens_in_the_presets_folder(app, tmp_path, monkeypatch):
    bundled = _bundled(tmp_path)
    before = sorted(bundled.iterdir())
    monkeypatch.setattr(imaging, "PRESETS_DIR", bundled)
    presets = save_locations.default_dir("presets")
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    panel = ImagingPanel()
    try:
        saves: list = []
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            _recording_dialog(saves, str(chosen / "panel.json")),
        )
        panel._on_save_preset()
        assert saves == [(str(presets), True)]
        assert (chosen / "panel.json").is_file()
        assert sorted(bundled.iterdir()) == before
        # The menu follows the save, and the next dialogs start in that folder.
        assert [action.text() for action in panel._builtin_menu.actions()] == ["panel"]
        opens: list = []
        monkeypatch.setattr(QFileDialog, "getOpenFileName", _recording_dialog(opens, ""))
        panel._on_load_preset()
        assert opens == [(str(chosen), True)]
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


SAVED_SETTINGS_TOOLTIP = (
    "一覧から保存済みの画像処理設定を選んで読み込みます。"
)


def test_saved_settings_are_not_called_built_in(app, tmp_path, monkeypatch):
    """Check saved-settings labels, tooltips, translations, and loading."""
    from PySide6.QtWidgets import QLabel, QToolButton

    from src.i18n_catalog import EN

    presets = tmp_path / "presets" / "preprocess"
    presets.mkdir(parents=True)
    (presets / "my_settings.json").write_text(
        ProcessingPipeline(steps=[]).to_json(), encoding="utf-8"
    )
    monkeypatch.setattr(MainWindow, "DEFAULT_PRESETS_DIR", presets)
    monkeypatch.setattr(
        BatchDialog, "_find_builtin_presets_dir", staticmethod(lambda: presets)
    )
    window = MainWindow()
    dialog = BatchDialog(ProcessingPipeline(steps=[]))
    try:
        [button] = [
            b for b in window.findChildren(QToolButton) if b.text() == "保存済み ▾"
        ]
        assert EN["保存済み ▾"] == "Saved ▾"
        assert not any(
            "組み込み" in key or "Built-in" in key or "Built-in" in value
            for key, value in EN.items() if "保存済み" in key
        )
        assert button.toolTip() == SAVED_SETTINGS_TOOLTIP
        assert EN[SAVED_SETTINGS_TOOLTIP] == (
            "Select and load saved image-processing settings from the list."
        )

        labels = [label.text() for label in dialog.findChildren(QLabel)]
        assert "保存済みの設定:" in labels
        assert not any("内蔵" in text for text in labels)
        combo = dialog._builtin_combo
        assert combo.itemText(0) == "— 保存済みの設定を選択 —"
        assert combo.toolTip() == SAVED_SETTINGS_TOOLTIP
        combo.setCurrentIndex(combo.findText("my_settings"))
        assert "保存済みの設定を読み込みました: my_settings" in dialog.log_view.toPlainText()
        assert "保存済みの設定: my_settings" in dialog._preset_label.text()
        assert EN["保存済みの設定:"] == "Saved settings:"
        assert EN["保存済みの設定を読み込みました: {name}"] == "Loaded saved settings: {name}"
        assert not any("内蔵" in key or "Built-in settings" in value for key, value in EN.items() if "保存済み" in key)
    finally:
        dialog.close()
        dialog.deleteLater()
        window.close()
        window.deleteLater()
        app.processEvents()
