"""Tests for preprocessing export cancellation, replacement, and output preservation."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt

from src.gui.preprocess import main_window as module
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import BCAdjustStep


class _FileAviWriter:
    """Exercise file ownership without depending on an installed AVI codec."""

    def __init__(self, path, **_kwargs):
        self.path = Path(path)
        self.path.write_bytes(b"new-avi")

    def write_frame(self, idx, _frame):
        with self.path.open("ab") as stream:
            stream.write(bytes([idx]))

    def close(self):
        pass


def _export(tmp_path, monkeypatch, mode, *, existing=True):
    source = tmp_path / "source.tif"
    frames = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    tifffile.imwrite(source, frames, photometric="minisblack")
    output = tmp_path / "output"
    output.mkdir()
    # The both mode exercises separate TIFF and AVI destination folders.
    video_parent = tmp_path / "videos"
    video_parent.mkdir()
    kwargs = {}
    if mode in ("tiff", "both"):
        kwargs["out_tiff"] = output / "result.tif"
    if mode in ("avi", "both"):
        kwargs["out_avi"] = video_parent / "result.avi"
    if mode == "tiff_folder":
        kwargs["out_tiff_folder"] = output / "frames"
    old = {}
    if existing:
        for kind, path in kwargs.items():
            if kind == "out_tiff_folder":
                path.mkdir()
                # A previous longer sequence must not leave a stale tail.
                for index in range(4):
                    frame = path / f"Img{index:06d}.tif"
                    frame.write_bytes(b"previous-frame")
                    old[frame] = frame.read_bytes()
            else:
                path.write_bytes(b"previous-output")
                old[path] = path.read_bytes()
    monkeypatch.setattr(module, "AviStackWriter", _FileAviWriter)
    worker = module.ExportThread(
        pipeline=ProcessingPipeline(steps=[BCAdjustStep()]),
        stack=ImageStack.from_path(str(source)), ref_slice=0,
        mode=mode, **kwargs,
    )
    events = []
    worker.done.connect(lambda *_: events.append("done"), Qt.DirectConnection)
    worker.cancelled.connect(lambda: events.append("cancelled"), Qt.DirectConnection)
    worker.failed.connect(lambda message: events.append(message), Qt.DirectConnection)
    return worker, kwargs, old, events


@pytest.mark.parametrize("mode", ["tiff", "avi", "both", "tiff_folder"])
@pytest.mark.parametrize("existing", [False, True])
def test_cancel_discards_partial_outputs_and_preserves_previous_set(
    tmp_path, monkeypatch, mode, existing,
):
    worker, outputs, old, events = _export(
        tmp_path, monkeypatch, mode, existing=existing,
    )
    worker.frame_progress.connect(lambda *_: worker.cancel(), Qt.DirectConnection)
    worker.run()
    assert events == ["cancelled"]
    for path, content in old.items():
        assert path.read_bytes() == content
    if not existing:
        assert not any(path.exists() for path in outputs.values())
    assert not list(tmp_path.rglob(".shinari-output-transaction-*"))


@pytest.mark.parametrize("mode", ["tiff", "avi", "both", "tiff_folder"])
def test_success_exports_expected_frames_and_removes_staging(tmp_path, monkeypatch, mode):
    worker, outputs, old, events = _export(tmp_path, monkeypatch, mode)
    worker.run()
    assert events == ["done"]
    if "out_tiff" in outputs:
        assert tifffile.imread(outputs["out_tiff"]).shape == (3, 8, 8)
    if "out_avi" in outputs:
        assert outputs["out_avi"].read_bytes() == b"new-avi\x00\x01\x02"
    if "out_tiff_folder" in outputs:
        frames = sorted(outputs["out_tiff_folder"].iterdir())
        assert len(frames) == 3
        assert all(tifffile.imread(path).shape == (8, 8) for path in frames)
    assert not list(tmp_path.rglob(".shinari-output-transaction-*"))


@pytest.mark.parametrize("failure", ["write", "close", "publish"])
def test_failure_in_second_output_preserves_both_previous_generations(
    tmp_path, monkeypatch, failure,
):
    worker, _outputs, old, events = _export(tmp_path, monkeypatch, "both")
    if failure in ("write", "close"):
        def fail(*_args):
            raise OSError("injected full disk")
        monkeypatch.setattr(
            _FileAviWriter, "write_frame" if failure == "write" else "close", fail,
        )
    else:
        import src.preprocess.output_transaction as transaction_module
        promote = transaction_module._rename_without_overwrite

        published = []
        def fail_second(source, destination):
            if destination.suffix == ".avi":
                raise OSError("injected publication failure")
            promote(source, destination)
            published.append(destination)
        monkeypatch.setattr(transaction_module, "_rename_without_overwrite", fail_second)
    worker.run()
    assert len(events) == 1 and events[0] not in ("done", "cancelled")
    if failure == "publish":
        assert published and any(path.suffix == ".tif" for path in published)
    for path, content in old.items():
        assert path.read_bytes() == content
    assert not list(tmp_path.rglob(".shinari-output-transaction-*"))


def test_output_folder_preserves_unrelated_file(tmp_path, monkeypatch):
    worker, outputs, old, events = _export(tmp_path, monkeypatch, "tiff_folder")
    note = outputs["out_tiff_folder"] / "notes.txt"
    note.write_text("user notes", encoding="utf-8")
    worker.run()
    assert len(events) == 1 and "空のフォルダ" in events[0]
    assert note.read_text(encoding="utf-8") == "user notes"
    for path, content in old.items():
        assert path.read_bytes() == content


def test_worker_rejects_replacing_source_parent(tmp_path, monkeypatch):
    worker, _outputs, _old, events = _export(tmp_path, monkeypatch, "tiff_folder")
    original = (tmp_path / "source.tif").read_bytes()
    worker.out_tiff_folder = tmp_path
    worker.run()
    assert len(events) == 1 and "元画像を保護" in events[0]
    assert (tmp_path / "source.tif").read_bytes() == original


def test_unrelated_file_added_during_export_is_not_deleted(tmp_path, monkeypatch):
    worker, outputs, old, events = _export(tmp_path, monkeypatch, "tiff_folder")
    note = outputs["out_tiff_folder"] / "notes.txt"
    worker.frame_progress.connect(
        lambda *_: note.write_text("user notes", encoding="utf-8"), Qt.DirectConnection,
    )
    worker.run()
    assert len(events) == 1 and "空のフォルダ" in events[0]
    assert note.read_text(encoding="utf-8") == "user notes"
    for path, content in old.items():
        assert path.read_bytes() == content


def test_cancel_on_last_frame_does_not_report_success_or_replace_outputs(tmp_path, monkeypatch):
    worker, _outputs, old, events = _export(tmp_path, monkeypatch, "both")
    worker.frame_progress.connect(
        lambda current, total: worker.cancel() if current == total else None,
        Qt.DirectConnection,
    )
    worker.run()
    assert events == ["cancelled"]
    for path, content in old.items():
        assert path.read_bytes() == content
