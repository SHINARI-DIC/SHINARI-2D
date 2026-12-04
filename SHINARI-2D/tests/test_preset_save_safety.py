"""A failed preset overwrite must preserve the user's previous settings."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.gui import save_locations
from src.gui.app_window import MainWindow as AnalysisWindow
from src.gui.imaging_panel import ImagingPanel
from src.gui.preprocess.main_window import MainWindow as PreprocessWindow
from src.preprocess.pipeline import ProcessingPipeline


def _save_action(kind, folder, messages):
    status = SimpleNamespace(showMessage=lambda *args: messages.append(args[0]))
    if kind == "analysis":
        context = SimpleNamespace(
            _is_busy=lambda: False,
            _begin_io_busy=lambda *_: None,
            _end_io_busy=lambda: None,
            _preset_dict=lambda: {"subset_size": 31, "label": "保存する条件"},
            _commit_pending_input=lambda: None,
            statusBar=lambda: status,
            findChild=lambda *_args, **_kwargs: None,
        )
        return lambda: AnalysisWindow._save_preset(context)
    if kind == "preprocess":
        context = SimpleNamespace(
            DEFAULT_PRESETS_DIR=folder,
            pipeline_panel=SimpleNamespace(pipeline=ProcessingPipeline(steps=[])),
            statusBar=lambda: status,
        )
        return lambda: PreprocessWindow._on_save_preset(context)
    context = SimpleNamespace(
        _presets_dir=lambda: folder,
        pipeline_json=lambda: ProcessingPipeline(steps=[]).to_json(),
        set_status_text=messages.append,
        # A successful save refreshes the Saved menu.
        _rebuild_builtin_menu=lambda: None,
    )
    return lambda: ImagingPanel._on_save_preset(context)


@pytest.mark.parametrize("kind", ["analysis", "preprocess", "imaging"])
@pytest.mark.parametrize("existing", [True, False])
def test_preset_write_failure_preserves_previous_file_and_allows_retry(
    tmp_path, monkeypatch, kind, existing,
):
    final = tmp_path / "preset.json"
    previous = b'{"previous": "user settings"}'
    if existing:
        final.write_bytes(previous)
    messages, errors = [], []
    save = _save_action(kind, tmp_path, messages)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(final), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, body: errors.append(body))
    original_open = Path.open

    class FailingWrite:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.stream.close()

        def write(self, text):
            self.stream.write(text[:4])
            self.stream.flush()
            raise OSError(28, "injected full disk")

    def interrupted_open(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if mode == "w" and path.parent == tmp_path:
            return FailingWrite(stream)
        return stream

    with monkeypatch.context() as failure:
        failure.setattr(Path, "open", interrupted_open)
        save()
    assert len(errors) == 1
    assert "injected" not in str(errors[0])
    assert messages == []
    if existing:
        assert final.read_bytes() == previous
    else:
        assert not final.exists()

    assert not list(tmp_path.glob("*.bak"))
    assert not list(tmp_path.glob(".shinari-export-*"))
    if kind != "analysis":
        # The folder of a file that was not written is not worth reopening.
        assert save_locations.current_dir("presets") == save_locations.default_dir("presets")

    # Failure must release the directory lock, allowing an ordinary retry.
    save()
    assert len(errors) == 1
    assert len(messages) == 1
    if kind != "analysis":
        assert save_locations.current_dir("presets") == tmp_path
    saved = json.loads(final.read_text(encoding="utf-8"))
    if kind == "analysis":
        assert saved == {"subset_size": 31, "label": "保存する条件"}
    else:
        assert saved == ProcessingPipeline(steps=[]).to_dict()
    assert not list(tmp_path.glob(".shinari-export-*.tmp*"))
    assert not list(tmp_path.glob(".shinari-export-journal-*"))
    assert not list(tmp_path.glob("*.bak"))
