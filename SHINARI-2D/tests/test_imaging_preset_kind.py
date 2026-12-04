"""Each preset loader refuses the other kind of preset by name.

The Presets folder holds analysis presets and image-processing presets. An
analysis preset chosen in the image-processing tab used to empty the steps
and report success; the main window named an image-processing preset only as
an unreadable file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.gui.preprocess.main_window import MainWindow as PreprocessWindow
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import GaussianBlurStep
from src.i18n import tr

NOT_IMAGE_PRESET = tr(
    "このファイルは画像処理プリセットではないため、読み込みませんでした。\n"
    "解析プリセットは［実行］タブの［プリセット読込］で読み込みます。"
)
NOT_ANALYSIS_PRESET = tr(
    "このファイルは解析プリセットではないため、読み込みませんでした。\n"
    "画像処理プリセットは［画像処理］タブの［プリセット読込…］で読み込みます。"
)


def _record(monkeypatch) -> list:
    rows: list[tuple[str, str, str]] = []

    def _box(kind):
        def _show(*args, **_kwargs):
            rows.append((kind, str(args[1]), str(args[2])))
            return QMessageBox.Ok
        return _show

    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, _box(kind))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    return rows


def _steps(panel) -> list:
    return [step.get("name") for step in json.loads(panel.pipeline_json())["steps"]]


def _image_preset(path: Path) -> Path:
    path.write_text(ProcessingPipeline(steps=[GaussianBlurStep()]).to_json(),
                    encoding="utf-8")
    return path


def test_imaging_tab_refuses_an_analysis_preset(main_window, tmp_path, monkeypatch):
    w = main_window
    panel = w._imaging_panel
    rows = _record(monkeypatch)
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(w._preset_dict()), encoding="utf-8")
    target = {"open": analysis}
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(target["open"]), ""))
    pp = panel._pipeline_panel
    pp._add_combo.setCurrentIndex(0)
    pp._add_btn.click()
    panel.set_stage_enabled(True)
    before, enabled, status = _steps(panel), panel.stage_enabled(), panel._lbl_status.text()
    assert before

    panel._btn_preset_load.click()
    assert rows == [("warning", tr("プリセット読込エラー"), NOT_IMAGE_PRESET)]
    assert _steps(panel) == before
    assert panel.stage_enabled() == enabled
    assert panel._lbl_status.text() == status

    rows.clear()
    target["open"] = _image_preset(tmp_path / "imaging.json")
    panel._btn_preset_load.click()
    assert not [row for row in rows if row[0] in ("warning", "critical")]
    assert len(_steps(panel)) == 1
    assert "imaging.json" in panel._lbl_status.text()


def test_main_window_names_an_image_processing_preset(main_window, tmp_path, monkeypatch):
    w = main_window
    rows = _record(monkeypatch)
    w._spin_step.setValue(9)
    w._load_preset_path(_image_preset(tmp_path / "imaging.json"))
    assert rows == [("warning", tr("形式エラー"), NOT_ANALYSIS_PRESET)]
    assert w._spin_step.value() == 9


def test_preprocess_window_refuses_an_analysis_preset(app, main_window, tmp_path, monkeypatch):
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(main_window._preset_dict()), encoding="utf-8")
    rows = _record(monkeypatch)
    window = PreprocessWindow()
    try:
        window.pipeline_panel.set_pipeline(
            ProcessingPipeline(steps=[GaussianBlurStep()]))
        before = window.pipeline_panel.pipeline.to_json()
        window.statusBar().clearMessage()
        window._load_preset_file(analysis)
        assert rows == [("warning", tr("プリセット読込エラー"), NOT_IMAGE_PRESET)]
        assert window.pipeline_panel.pipeline.to_json() == before
        assert window.statusBar().currentMessage() == ""

        rows.clear()
        window._load_preset_file(_image_preset(tmp_path / "imaging.json"))
        assert not [row for row in rows if row[0] in ("warning", "critical")]
        assert len(window.pipeline_panel.pipeline.steps) == 1
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
