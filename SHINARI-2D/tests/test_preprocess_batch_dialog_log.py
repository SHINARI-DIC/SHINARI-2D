"""Check localized batch status messages and separate diagnostic log records."""

from __future__ import annotations

import logging
import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402

from src.gui.preprocess.batch_dialog import BatchThread, batch_result_note  # noqa: E402
from src.i18n import get_language, set_language, tr  # noqa: E402
from src.preprocess.batch import BatchResult, BatchTask  # noqa: E402
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import GaussianBlurStep  # noqa: E402

SKIP_NOTE = "出力は既にあります。作り直すには［既存出力を上書き］にチェックを入れて、もう一度実行してください。"
CANCEL_NOTE = "途中までの出力は破棄しました。"
DIAGNOSTIC_KEYWORDS = re.compile(r"wrote|exist|discarded|cancel", re.IGNORECASE)
KANA_OR_CJK_CHARACTER = re.compile(r"[぀-ヿ一-鿿]")


@pytest.fixture
def language():
    previous = get_language()
    yield set_language
    set_language(previous)


def _task(tmp_path, frames: int = 3) -> BatchTask:
    folder = tmp_path / "in" / "series_a"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(frames):
        tifffile.imwrite(
            str(folder / f"Img{index:06d}.tif"),
            rng.uniform(1.0, 8.0, size=(8, 8)).astype(np.float32),
        )
    return BatchTask(
        name="series_a", input_path=folder,
        output_tiff_folder=tmp_path / "out" / "series_a",
    )


def _run(task: BatchTask, *, cancel_after_first_frame: bool = False) -> list[str]:
    thread = BatchThread(
        ProcessingPipeline(steps=[GaussianBlurStep()]), [task],
        overwrite=False, fps=30.0, log_path=None,
    )
    lines: list[str] = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    if cancel_after_first_frame:
        thread.frame_progress.connect(
            lambda _i, _cur, _total: thread.cancel(), Qt.DirectConnection
        )
    thread.run()
    return [line for line in lines if line.startswith("series_a:")]


def test_japanese_statuses_exclude_diagnostic_keywords(app, tmp_path, language, caplog):
    language("ja")
    task = _task(tmp_path)
    caplog.set_level(logging.INFO, logger="src.gui.preprocess.batch_dialog")

    [done] = _run(task)
    assert done == done.rstrip()
    assert done.startswith("series_a: 完了（") and done.endswith("3枚）")
    # The English record stays available in the internal log.
    assert "wrote 3 frames" in caplog.text

    [skipped] = _run(task)
    assert skipped.startswith("series_a: スキップ（")
    assert skipped.endswith(SKIP_NOTE)
    for line in (done, skipped):
        assert DIAGNOSTIC_KEYWORDS.search(line) is None
    assert "no outputs require writing" in caplog.text


def test_cancelled_series_says_its_partial_output_was_discarded(app, tmp_path, language):
    language("ja")
    task = _task(tmp_path, frames=4)

    [cancelled] = _run(task, cancel_after_first_frame=True)
    assert cancelled.startswith("series_a: 中止（")
    assert cancelled.endswith(CANCEL_NOTE)
    assert DIAGNOSTIC_KEYWORDS.search(cancelled) is None
    assert not (tmp_path / "out" / "series_a").exists()

    # A cancelled result with no written frames has no supplementary note.
    cancelled_without_frames = BatchResult(task=task, status="cancelled", message="not started (cancelled)")
    assert batch_result_note(cancelled_without_frames) == ""


def test_english_statuses_exclude_kana_and_cjk_characters(app, tmp_path, language):
    language("en")
    task = _task(tmp_path)

    [done] = _run(task)
    [skipped] = _run(task)
    assert done.startswith("series_a: Done (") and done.endswith("frames: 3)")
    assert skipped.endswith(
        "Outputs already exist. To recreate them, select “Overwrite existing output” and run again."
    )
    for line in (done, skipped):
        assert KANA_OR_CJK_CHARACTER.search(line) is None
    # The note quotes the checkbox in the dialog.
    assert tr("既存出力を上書き") == "Overwrite existing output"
    assert tr(CANCEL_NOTE) == "Partial output was discarded."
