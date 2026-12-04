"""The batch job table's FPS cell accepts only a finite number of 0 or more.

Text such as "30fps" used to fall back silently to the previous FPS, and a
negative FPS was saved as it was.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QLineEdit, QStyleOptionViewItem,
)

from src.gui import batch_panel
from src.gui.batch_panel import BatchAnalysisPanel, BatchJob


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _panel(tmp_path, fps: float) -> BatchAnalysisPanel:
    panel = BatchAnalysisPanel(params_provider=lambda: None)  # type: ignore[arg-type]
    job = BatchJob(path=tmp_path / "frames", fps=fps, start_frame=0,
                   end_frame=4, step=1, n_source_frames=4)
    panel._jobs = [job]
    panel._append_row(job)
    return panel


def _type_in_fps_cell(panel: BatchAnalysisPanel, text: str) -> None:
    """Edit the cell through its delegate, as the table does when typing."""
    table = panel._table
    index = table.model().index(0, batch_panel._COL_FPS)
    delegate = table.itemDelegateForIndex(index)
    editor = delegate.createEditor(table.viewport(), QStyleOptionViewItem(), index)
    delegate.setEditorData(editor, index)
    line = editor.lineEdit() if isinstance(editor, QAbstractSpinBox) else editor
    assert isinstance(line, QLineEdit)
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    delegate.setModelData(editor, table.model(), index)
    editor.deleteLater()


@pytest.mark.parametrize("before, typed, expected", [
    (0.0, "30fps", 30.0),
    (0.0, "30 Hz", 30.0),
    # A negative FPS cannot stay: the cell shows the minimum, 0 (not set).
    (25.0, "-30", 0.0),
    (0.0, "12.5", 12.5),
])
def test_typed_fps_reaches_the_job(app, tmp_path, before, typed, expected):
    panel = _panel(tmp_path, before)
    _type_in_fps_cell(panel, typed)
    fps = panel._row_to_job(0).fps
    assert math.isfinite(fps) and fps >= 0.0
    assert fps == pytest.approx(expected)
    panel.deleteLater()


def test_existing_fps_is_kept_until_edited(app, tmp_path):
    panel = _panel(tmp_path, 29.97)
    assert panel._row_to_job(0).fps == pytest.approx(29.97)
    panel.deleteLater()
