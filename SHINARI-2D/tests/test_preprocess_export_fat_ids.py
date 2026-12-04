"""Image-processing exports on volumes whose file IDs change when an entry moves.

The emulation and its limits are described in
``tests/test_preprocess_output_transaction_fat_ids.py``.  These cases run the
export window's worker and the serial batch engine end to end: they must
finish without a failure message, and a real conflict must show its own
guidance.
"""

from __future__ import annotations

import logging
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt

import src.preprocess.output_transaction as tx
from src.gui.preprocess import main_window as window_module
from src.gui.preprocess.batch_dialog import batch_failure_message, batch_result_note
from src.gui.user_errors import output_changed_message
from src.i18n import tr
from src.preprocess.batch import ERROR_OUTPUT_CHANGED, BatchTask, run_batch
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import BCAdjustStep
from tests.test_preprocess_output_transaction_fat_ids import (
    MODES,
    install_emulation,
    require_stable_ids,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import preprocess_batch as batch_cli  # noqa: E402


FRAMES = 3
SIZE = 32
PREVIOUS = b"previous-output"
FOREIGN = b"written by another program at the same name"
CASES = ("tiff_new", "folder_new", "tiff_and_avi", "tiff_overwrite", "folder_overwrite")
_TX_LOGGER = "src.preprocess.output_transaction"


def _environment(tmp_path: Path, monkeypatch, mode: str):
    drive = tmp_path / "drive"  # stands for the external drive
    drive.mkdir()
    emulation = None
    if mode != "none":
        emulation = install_emulation(drive, mode, monkeypatch)
    else:
        require_stable_ids(drive)
    source = drive / "input" / "source.tif"
    source.parent.mkdir()
    rng = np.random.default_rng(0)
    data = rng.random((FRAMES, SIZE, SIZE), dtype=np.float32) * 1000.0
    tifffile.imwrite(source, data, photometric="minisblack")
    out = drive / "out"
    out.mkdir()
    return emulation, source, out


def _outputs(case: str, out: Path) -> tuple[str, dict]:
    if case in ("tiff_new", "tiff_overwrite"):
        return "tiff", {"out_tiff": out / "result.tif"}
    if case == "tiff_and_avi":
        return "both", {"out_tiff": out / "result.tif", "out_avi": out / "result.avi"}
    return "tiff_folder", {"out_tiff_folder": out / "frames"}


def _prepare_previous(case: str, outputs: dict) -> None:
    if case == "tiff_overwrite":
        outputs["out_tiff"].write_bytes(PREVIOUS)
    if case == "folder_overwrite":
        folder = outputs["out_tiff_folder"]
        folder.mkdir()
        for index in range(5):
            tifffile.imwrite(folder / f"Img{index:06d}.tif", np.zeros((4, 4), np.uint16))


def _run_export(source: Path, mode: str, outputs: dict):
    worker = window_module.ExportThread(
        pipeline=ProcessingPipeline(steps=[BCAdjustStep()]),
        stack=ImageStack.from_path(str(source)), ref_slice=0,
        mode=mode, **outputs,
    )
    events: list[tuple] = []
    worker.done.connect(lambda *_: events.append(("done",)), Qt.DirectConnection)
    worker.cancelled.connect(lambda: events.append(("cancelled",)), Qt.DirectConnection)
    worker.failed.connect(lambda text: events.append(("failed", text)), Qt.DirectConnection)
    worker.frame_progress.connect(
        lambda cur, total: events.append(("frame", cur, total)), Qt.DirectConnection)
    worker.pipeline_progress.connect(
        lambda cur, total, name: events.append(("stage", name)), Qt.DirectConnection)
    try:
        worker.run()
    finally:
        worker.stack.close()
    return events


def _final_events(events: list[tuple]) -> list[tuple]:
    return [event for event in events if event[0] in ("done", "cancelled", "failed")]


def _recovered(out: Path) -> list[str]:
    return sorted(path.name for path in out.glob("*.recovered*"))


def _workspaces(out: Path) -> list[str]:
    return sorted(path.name for path in out.glob(".shinari-output-transaction-*"))


def _replace_after_rename(monkeypatch, target: str) -> None:
    real = tx._rename_without_overwrite

    def wrapper(source, destination):
        real(source, destination)
        if Path(destination).name == target:
            Path(destination).unlink()
            Path(destination).write_bytes(FOREIGN)

    monkeypatch.setattr(tx, "_rename_without_overwrite", wrapper)


# -------------------------------------------------------------------- export


@pytest.mark.parametrize("mode", MODES + ("none",))
@pytest.mark.parametrize("case", CASES)
def test_export_finishes_without_failure(app, tmp_path, monkeypatch, caplog, case, mode):
    caplog.set_level(logging.INFO, logger=_TX_LOGGER)
    emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    export_mode, outputs = _outputs(case, out)
    _prepare_previous(case, outputs)

    events = _run_export(source, export_mode, outputs)

    assert _final_events(events) == [("done",)], events
    frames = [event for event in events if event[0] == "frame"]
    assert frames and frames[-1][1:] == (FRAMES, FRAMES)
    if "out_tiff" in outputs:
        assert tifffile.imread(outputs["out_tiff"]).shape == (FRAMES, SIZE, SIZE)
    if "out_avi" in outputs:
        assert outputs["out_avi"].stat().st_size > 0
    if "out_tiff_folder" in outputs:
        folder = outputs["out_tiff_folder"]
        names = sorted(path.name for path in folder.iterdir())
        assert names == [f"Img{index:06d}.tif" for index in range(FRAMES)]
        assert tifffile.imread(folder / names[0]).shape == (SIZE, SIZE)
    assert _recovered(out) == []
    assert _workspaces(out) == []
    warnings = [r for r in caplog.records
                if r.name == _TX_LOGGER and r.levelno >= logging.WARNING]
    assert warnings == []
    size_and_time = any("uses size and time" in r.getMessage() for r in caplog.records)
    if emulation is not None:
        assert emulation.calls > 0
        assert size_and_time
    else:
        assert not size_and_time


# ------------------------------------------------------------------ batch


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("overwrite", [False, True], ids=["new", "overwrite"])
def test_serial_batch_finishes_without_failure(app, tmp_path, monkeypatch, mode, overwrite):
    _emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    task = BatchTask(name="run_01", input_path=source, output_tiff=out / "run_01.tif")
    if overwrite:
        task.output_tiff.write_bytes(PREVIOUS)

    results = run_batch(
        ProcessingPipeline(steps=[BCAdjustStep()]), [task], overwrite=overwrite,
    )

    assert results[0].status == "ok", results[0].message
    assert tifffile.imread(task.output_tiff).shape == (FRAMES, SIZE, SIZE)
    assert _recovered(out) == []
    assert _workspaces(out) == []


# ------------------------------------------------------------- real conflict


@pytest.mark.parametrize("mode", ("location", "none"))
def test_export_names_a_real_conflict(app, tmp_path, monkeypatch, mode):
    _emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    outputs = {"out_tiff": out / "result.tif"}
    outputs["out_tiff"].write_bytes(PREVIOUS)
    _replace_after_rename(monkeypatch, "result.tif")

    events = _run_export(source, "tiff", outputs)

    message = output_changed_message()
    assert _final_events(events) == [("failed", message)]
    assert message.count("\n") == 1
    assert outputs["out_tiff"].read_bytes() == FOREIGN
    assert (out / "result.tif.recovered").read_bytes() == PREVIOUS
    assert _workspaces(out) == []


@pytest.mark.parametrize("mode", ("location", "none"))
def test_batch_names_a_real_conflict(app, tmp_path, monkeypatch, mode):
    _emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    task = BatchTask(name="run_01", input_path=source, output_tiff=out / "run_01.tif")
    task.output_tiff.write_bytes(PREVIOUS)
    _replace_after_rename(monkeypatch, "run_01.tif")

    results = run_batch(
        ProcessingPipeline(steps=[BCAdjustStep()]), [task], overwrite=True,
    )

    result = results[0]
    assert result.status == "failed"
    assert result.error_kind == ERROR_OUTPUT_CHANGED
    assert batch_result_note(result) == output_changed_message()
    assert batch_failure_message(ERROR_OUTPUT_CHANGED) == output_changed_message()
    assert task.output_tiff.read_bytes() == FOREIGN
    assert (out / "run_01.tif.recovered").read_bytes() == PREVIOUS
    assert _workspaces(out) == []


@pytest.mark.parametrize("mode", ("location", "none"))
def test_command_names_a_real_conflict_in_english(app, tmp_path, monkeypatch, capsys, mode):
    _emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    preset = tmp_path / "pipeline.json"
    preset.write_text(ProcessingPipeline(steps=[BCAdjustStep()]).to_json(), encoding="utf-8")
    output = out / "source_edited_tif.tif"
    output.write_bytes(PREVIOUS)
    _replace_after_rename(monkeypatch, output.name)

    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        code = batch_cli.main([
            "--preset", str(preset), "--inputs", str(source),
            "--output-dir", str(out), "--no-avi", "--overwrite",
        ])
    finally:
        signal.signal(signal.SIGINT, interrupt_handler)
    printed = capsys.readouterr().out

    assert code == 1
    assert "failed=1" in printed
    assert printed.count(
        "Another process changed an output with the same name in the destination"
    ) == 1
    assert output.read_bytes() == FOREIGN
    assert (out / "source_edited_tif.tif.recovered").read_bytes() == PREVIOUS
    assert _workspaces(out) == []


# ----------------------------------------------- label after 100 % of frames


@pytest.mark.parametrize("mode", ("location", "none"))
def test_finalizing_label_follows_the_last_frame(app, tmp_path, monkeypatch, mode):
    _emulation, source, out = _environment(tmp_path, monkeypatch, mode)
    events = _run_export(source, "tiff", {"out_tiff": out / "result.tif"})

    label = ("stage", tr("出力を保存先へ確定中…"))
    assert label in events
    position = events.index(label)
    last_frame = max(i for i, event in enumerate(events) if event[0] == "frame")
    done = events.index(("done",))
    assert last_frame < position < done
    assert [event for event in events[position:] if event[0] == "stage"] == [label]
