"""Regression tests for preprocessing output-path failure diagnostics.

Check the staging-length estimate, selected exception classifications, batch
results, export messages, and translation. Most cases inject failures; two
Windows-only cases exercise exports when the long-path registry flag is off.
The diagnostic estimate does not establish writability or prove the cause of
an export failure.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt

from src.gui.preprocess import batch_dialog as dialog_module
from src.gui.preprocess import main_window as window_module
from src.gui.preprocess.batch_dialog import BatchThread, output_path_too_long_message
from src.i18n import get_language, set_language, tr
from src.preprocess import batch as batch_module
from src.preprocess import output_transaction as transaction_module
from src.preprocess.batch import (
    ERROR_OUTPUT_PATH_TOO_LONG,
    BatchResult,
    BatchTask,
    discover_from_paths,
    run_batch,
)
from src.preprocess.output_transaction import (
    OutputTransactionConflictError,
    is_windows_path_length_failure,
    staging_paths_exceed_windows_limit,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import BCAdjustStep, GaussianBlurStep


PATH_MESSAGE = (
    "保存先のパスが長すぎるため、書き出せませんでした。\n"
    "書き出し中は一時フォルダの分だけ長くなります。短いパスのフォルダを選んでください。"
)
REAL_LIMIT = pytest.mark.skipif(
    os.name != "nt" or transaction_module.windows_long_paths_enabled(),
    reason="needs Windows with long-path support turned off",
)




@pytest.fixture(autouse=True)
def _restore_process_runtime_settings():
    """Restore settings changed by worker helpers and CLI signal registration."""
    import cv2
    import os
    import signal
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

def _final_path_of_length(base: Path, length: int, suffix: str = ".tif") -> Path:
    base = Path(os.path.abspath(base))
    stem_length = length - len(str(base)) - 1 - len(suffix)
    assert stem_length > 0
    path = base / ("p" * stem_length + suffix)
    assert len(str(path)) == length
    return path


def _long_paths(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(transaction_module, "windows_long_paths_enabled", lambda: enabled)


# ------------------------------------------------------------------ estimate


def test_estimate_marks_the_first_final_length_whose_temporary_path_is_too_long(
    tmp_path, monkeypatch,
):
    _long_paths(monkeypatch, False)
    # The first staged entry adds 70 characters to the final path.
    # The diagnostic estimate uses a legacy threshold of 259 characters.
    assert not staging_paths_exceed_windows_limit([_final_path_of_length(tmp_path, 189)])
    assert staging_paths_exceed_windows_limit([_final_path_of_length(tmp_path, 190)])
    # Replacing an existing output first moves it to the backup entry, which is
    # 3 characters longer than the staged one.
    replaced_ok = _final_path_of_length(tmp_path, 186)
    replaced_long = _final_path_of_length(tmp_path, 187)
    for existing in (replaced_ok, replaced_long):
        existing.write_bytes(b"previous output")
    assert not staging_paths_exceed_windows_limit([replaced_ok])
    assert staging_paths_exceed_windows_limit([replaced_long])
    # A TIFF-folder output also needs 14 characters for its frame files.
    folder_175 = _final_path_of_length(tmp_path, 175, "")
    folder_176 = _final_path_of_length(tmp_path, 176, "")
    assert not staging_paths_exceed_windows_limit([folder_175], [folder_175])
    assert staging_paths_exceed_windows_limit([folder_176], [folder_176])
    assert staging_paths_exceed_windows_limit([
        tmp_path / "short.tif",
        _final_path_of_length(tmp_path, 230, ".avi"),
    ])

    _long_paths(monkeypatch, True)
    assert not staging_paths_exceed_windows_limit([_final_path_of_length(tmp_path, 230)])


def test_failure_classification_respects_other_named_causes(tmp_path, monkeypatch):
    _long_paths(monkeypatch, False)
    long_final = [_final_path_of_length(tmp_path, 220)]
    short_final = [tmp_path / "short.tif"]

    not_found = FileNotFoundError(errno.ENOENT, "not found", str(long_final[0]))
    assert is_windows_path_length_failure(not_found, long_final)
    # AVI writers report an unopened file as RuntimeError without an errno.
    assert is_windows_path_length_failure(RuntimeError("Cannot open VideoWriter"), long_final)
    assert not is_windows_path_length_failure(not_found, short_final)

    for code in (errno.ENOSPC, errno.EACCES, errno.EROFS):
        assert not is_windows_path_length_failure(OSError(code, "other cause"), long_final)
    try:
        try:
            raise OSError(errno.ENOSPC, "disk full")
        except OSError as inner:
            raise RuntimeError("write failed") from inner
    except RuntimeError as chained:
        assert not is_windows_path_length_failure(chained, long_final)


def test_failures_during_processing_keep_their_own_cause(tmp_path, monkeypatch):
    # A 189-character file output is within the staging-length threshold
    # (259 characters), so these exceptions are not classified as path length.
    _long_paths(monkeypatch, False)
    within_threshold_file = [_final_path_of_length(tmp_path, 189)]
    for error in (
        MemoryError(),
        ValueError("step failed"),
        FileNotFoundError(errno.ENOENT, "input missing"),
        RuntimeError("Cannot open VideoWriter"),
    ):
        assert not is_windows_path_length_failure(error, within_threshold_file)

    # These exception types remain unclassified even when the staging-length
    # estimate exceeds the threshold.
    long_file = [_final_path_of_length(tmp_path, 220)]
    for error in (MemoryError(), ValueError("step failed"), NotImplementedError()):
        assert not is_windows_path_length_failure(error, long_file)

    # A 189-character TIFF folder is too long once its frame files are added.
    folder = _final_path_of_length(tmp_path, 189, "")
    not_found = FileNotFoundError(errno.ENOENT, "path not found", str(folder))
    assert is_windows_path_length_failure(not_found, [folder], [folder])
    assert not is_windows_path_length_failure(MemoryError(), [folder], [folder])


def test_output_changed_by_another_process_is_not_a_path_length_failure(
    tmp_path, monkeypatch,
):
    _long_paths(monkeypatch, False)
    long_file = [_final_path_of_length(tmp_path, 220)]
    assert is_windows_path_length_failure(RuntimeError("write failed"), long_file)

    changed = OutputTransactionConflictError(
        "Published output identity verification failed"
    )
    assert not is_windows_path_length_failure(changed, long_file)
    try:
        try:
            raise FileExistsError(errno.EEXIST, "exists", str(long_file[0]))
        except FileExistsError as inner:
            raise OutputTransactionConflictError(
                "Output appeared during publication"
            ) from inner
    except OutputTransactionConflictError as wrapped:
        assert not is_windows_path_length_failure(wrapped, long_file)
        try:
            raise RuntimeError("commit failed") from wrapped
        except RuntimeError as outer:
            assert not is_windows_path_length_failure(outer, long_file)


# ------------------------------------------------------------ batch engine


def _write_series(root: Path) -> Path:
    folder = root / "series_a" / "tif"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(3):
        tifffile.imwrite(
            str(folder / f"Img{index:06d}.tif"),
            rng.uniform(1.0, 8.0, size=(6, 6)).astype(np.float32),
        )
    return folder


def _deep_folder(base: Path, length: int) -> Path:
    folder = Path(os.path.abspath(base))
    while len(str(folder)) < length:
        folder = folder / ("d" * max(1, min(40, length - len(str(folder)) - 1)))
    folder.mkdir(parents=True)
    return folder


def test_batch_failure_carries_the_path_kind_to_serial_and_parallel_results(
    tmp_path, monkeypatch,
):
    _long_paths(monkeypatch, False)
    task = BatchTask(
        name="series_a",
        input_path=tmp_path / "input.tif",
        output_tiff=_final_path_of_length(tmp_path / "out", 220),
    )
    tifffile.imwrite(str(task.input_path), np.ones((2, 6, 6), dtype=np.float32))
    (tmp_path / "out").mkdir()

    class _UnopenableTiff:
        def __init__(self, path, *args, **kwargs):
            raise FileNotFoundError(errno.ENOENT, "path not found", str(path))

    monkeypatch.setattr(batch_module, "TiffStackWriter", _UnopenableTiff)
    pipeline = ProcessingPipeline(steps=[GaussianBlurStep()])
    [result] = run_batch(pipeline, [task])
    assert result.status == "failed"
    assert result.error_kind == ERROR_OUTPUT_PATH_TOO_LONG

    as_dict = batch_module._run_one_task_in_subprocess(
        pipeline.to_json(),
        {"name": task.name, "input_path": str(task.input_path),
         "output_tiff": str(task.output_tiff), "output_avi": None,
         "output_tiff_folder": None, "ref_slice": None},
        False, 1.0, 1,
    )
    assert as_dict["status"] == "failed"
    assert as_dict["error_kind"] == ERROR_OUTPUT_PATH_TOO_LONG

    # A short destination with the same writer failure is not relabelled.
    short = BatchTask(
        name="short", input_path=task.input_path, output_tiff=tmp_path / "s.tif"
    )
    [other] = run_batch(pipeline, [short])
    assert other.status == "failed"
    assert other.error_kind is None


class _UnopenableWriter:
    def __init__(self, path, *args, **kwargs):
        raise FileNotFoundError(errno.ENOENT, "path not found", str(path))


def test_batch_classification_distinguishes_path_and_memory_failures(tmp_path, monkeypatch):
    _long_paths(monkeypatch, False)
    source = tmp_path / "input.tif"
    tifffile.imwrite(str(source), np.ones((2, 6, 6), dtype=np.float32))
    out = tmp_path / "out"
    out.mkdir()
    pipeline = ProcessingPipeline(steps=[GaussianBlurStep()])

    # A 189-character TIFF folder has no room for its frame files.
    with monkeypatch.context() as patched:
        patched.setattr(batch_module, "TiffFolderWriter", _UnopenableWriter)
        [folder_result] = run_batch(pipeline, [BatchTask(
            name="folder", input_path=source,
            output_tiff_folder=_final_path_of_length(out, 189, ""),
        )])
    assert folder_result.status == "failed"
    assert folder_result.error_kind == ERROR_OUTPUT_PATH_TOO_LONG

    # Running out of memory while a 189-character file is written keeps its
    # own cause instead of asking for a shorter folder.
    def out_of_memory(*_args, **_kwargs):
        raise MemoryError()

    monkeypatch.setattr(ProcessingPipeline, "apply_streaming", out_of_memory)
    [file_result] = run_batch(pipeline, [BatchTask(
        name="file", input_path=source, output_tiff=_final_path_of_length(out, 189),
    )])
    assert file_result.status == "failed"
    assert file_result.error_kind is None
    assert "MemoryError" in file_result.message
    assert not list(out.glob("*.tif"))


@REAL_LIMIT
def test_real_long_destination_reports_path_kind_without_tiff_or_avi_outputs(tmp_path):
    source = _write_series(tmp_path / "input")
    # The final directory is below the legacy directory threshold; the
    # temporary workspace makes the output paths exceed the estimate.
    out_dir = _deep_folder(tmp_path / "out", 200)
    tasks = discover_from_paths(
        [source], out_dir, include_tiff=True, include_avi=True,
    )
    [result] = run_batch(
        ProcessingPipeline(steps=[GaussianBlurStep(), BCAdjustStep()]), tasks, fps=30.0,
    )
    assert result.status == "failed"
    assert result.error_kind == ERROR_OUTPUT_PATH_TOO_LONG
    assert not any(path.suffix in {".tif", ".avi"} for path in out_dir.iterdir())


# ------------------------------------------------------------------- GUI


def test_batch_dialog_log_names_the_path_problem(app, tmp_path, monkeypatch):
    task = BatchTask(name="series_a", input_path=tmp_path / "in")
    results = [
        BatchResult(task=task, status="failed", message="output transaction: ...",
                    error_kind=ERROR_OUTPUT_PATH_TOO_LONG),
        BatchResult(task=task, status="failed", message="TypeError: other"),
    ]

    def fake_run_batch(_pipeline, _tasks, **kwargs):
        for result in results:
            kwargs["on_task_done"](result)
        return results

    monkeypatch.setattr(dialog_module, "run_batch", fake_run_batch)
    thread = BatchThread(
        ProcessingPipeline(steps=[]), [task], overwrite=False, fps=30.0, log_path=None,
    )
    lines: list[str] = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    thread.run()

    assert PATH_MESSAGE in lines[0]
    assert "予期しない問題" not in lines[0]
    assert "予期しない問題" in lines[1]
    assert all("output transaction" not in line for line in lines)


def _export_thread(tmp_path, out_tiff: Optional[Path], **outputs):
    # One source per worker: an open ImageStack keeps its file in use.
    source = tmp_path / f"source_{len(list(tmp_path.glob('source_*.tif')))}.tif"
    tifffile.imwrite(source, np.ones((2, 6, 6), dtype=np.float32), photometric="minisblack")
    worker = window_module.ExportThread(
        pipeline=ProcessingPipeline(steps=[GaussianBlurStep()]),
        stack=ImageStack.from_path(str(source)), ref_slice=0,
        **({"mode": "tiff", "out_tiff": out_tiff} | outputs),
    )
    events: list[str] = []
    worker.failed.connect(events.append, Qt.DirectConnection)
    worker.done.connect(lambda *_: events.append("done"), Qt.DirectConnection)
    return worker, events


def test_single_export_names_the_path_problem(app, tmp_path, monkeypatch):
    _long_paths(monkeypatch, False)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    long_final = _final_path_of_length(out_dir, 220)

    class _UnopenableTiff:
        def __init__(self, path, *args, **kwargs):
            raise FileNotFoundError(errno.ENOENT, "path not found", str(path))

    monkeypatch.setattr(window_module, "TiffStackWriter", _UnopenableTiff)
    worker, events = _export_thread(tmp_path, long_final)
    worker.run()
    assert events == [PATH_MESSAGE]

    # The same failure on a short path keeps the ordinary guidance.
    worker, events = _export_thread(tmp_path, out_dir / "short.tif")
    worker.run()
    assert len(events) == 1 and events[0] != PATH_MESSAGE
    assert "見つかりません" in events[0]


def test_single_export_counts_the_frame_files_of_a_tiff_folder(app, tmp_path, monkeypatch):
    _long_paths(monkeypatch, False)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    folder = _final_path_of_length(out_dir, 189, "")
    monkeypatch.setattr(window_module, "TiffFolderWriter", _UnopenableWriter)

    worker, events = _export_thread(
        tmp_path, None, mode="tiff_folder", out_tiff_folder=folder,
    )
    worker.run()
    assert events == [PATH_MESSAGE]

    # The same length is within the estimate for a single file; ordinary guidance stays.
    monkeypatch.setattr(window_module, "TiffStackWriter", _UnopenableWriter)
    worker, events = _export_thread(tmp_path, _final_path_of_length(out_dir, 189))
    worker.run()
    assert len(events) == 1 and events[0] != PATH_MESSAGE
    assert "見つかりません" in events[0]


@REAL_LIMIT
def test_real_long_single_export_names_the_path_problem(app, tmp_path):
    out_dir = _deep_folder(tmp_path / "out", 200)
    worker, events = _export_thread(tmp_path, out_dir / "result_edited_tif.tif")
    worker.run()
    assert events == [output_path_too_long_message()]
    assert not list(out_dir.glob("*.tif"))


def test_path_message_is_translated():
    previous = get_language()
    try:
        set_language("en")
        assert tr(PATH_MESSAGE) == (
            "The output path is too long, so the output was not written.\n"
            "A temporary folder makes it longer during export; "
            "choose a folder with a shorter path."
        )
    finally:
        set_language(previous)
