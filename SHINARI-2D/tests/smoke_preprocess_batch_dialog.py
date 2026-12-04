"""Smoke test for the image-preprocessing batch dialog.

Scans two synthetic TIFF series and checks completion statuses, TIFF/AVI
file creation, and completion labels in the active language.

Included in ``scripts/run_tests.ps1 -Smoke``. Direct execution needs a
separate Python process with ``QT_QPA_PLATFORM=offscreen``.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tifffile

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import (  # noqa: E402
    BCAdjustStep,
    I0CorrectionStep,
    OutlierRemovalStep,
)
from src.gui.preprocess.batch_dialog import BatchDialog  # noqa: E402
from src.i18n import tr  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="batchdlg_smoke_") as temporary:
        return _run(Path(temporary))


def _run(tmp: Path) -> int:
    bg_path = tmp / "background.tif"
    tifffile.imwrite(str(bg_path), np.full((6, 6), 2.0, dtype=np.float32))

    for series_name in ("series_a", "series_b"):
        seq = tmp / "group_a" / series_name / "tif"
        seq.mkdir(parents=True)
        for i in range(3):
            tifffile.imwrite(
                str(seq / f"Img{i:06d}.tif"),
                np.full((6, 6), 4.0, dtype=np.float32),
            )

    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(radius=1, threshold=1.0, which="Bright"),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=0),
        ]
    )

    app = QApplication(sys.argv)
    def fail_modal(_parent, title, message, *_args, **_kwargs):
        raise AssertionError(f"unexpected modal: {title}: {message}")
    QMessageBox.warning = fail_modal
    QMessageBox.critical = fail_modal
    completed_batches = []
    worker_errors = []

    class ObservedBatchDialog(BatchDialog):
        def _on_batch_finished(self, results: list) -> None:
            # Capture results through the slot connected before the worker starts.
            completed_batches.append(list(results))
            super()._on_batch_finished(results)

        def _on_batch_failed(self, message: str) -> None:
            # This unattended check must fail instead of opening a modal error.
            worker_errors.append(message)

    dlg = ObservedBatchDialog(pipeline)

    # Set the input root and first-level group filter
    dlg.input_root_edit.setText(str(tmp))
    dlg.group_edit.setText("group_a")
    dlg.series_filter_edit.setText("series_")
    dlg.overwrite_box.setChecked(True)
    # Use one worker so cancellation stays within this test process.
    dlg.workers_spin.setValue(1)

    # Match the synthetic root/group/series/tif folder layout.
    dlg.discovery_combo.setCurrentIndex(1)
    # Use single-file TIFF and AVI outputs for the three-level layout.
    dlg.write_tiff_box.setChecked(True)
    dlg.write_avi_box.setChecked(True)
    dlg.write_tfolder_box.setChecked(False)

    # Run scan
    dlg._on_scan()
    n_tasks = len(dlg._tasks)
    print(f"Scanned: {n_tasks} tasks")
    assert n_tasks == 2, f"expected 2 tasks, got {n_tasks}"

    # Start the batch worker.
    dlg._on_run()

    # Poll completion against a five-second deadline.
    deadline = time.monotonic() + 5.0
    completion = {"timed_out": False}

    def check():
        if time.monotonic() >= deadline:
            completion["timed_out"] = True
            print("timeout waiting for batch")
            # Bypass close-confirmation dialogs on timeout.
            app.exit(1)
        elif (
            dlg._thread is not None
            and not dlg._thread.isRunning()
            and (completed_batches or worker_errors)
        ):
            app.quit()

    timer = QTimer()
    timer.timeout.connect(check)
    timer.start(100)

    dlg.show()
    ret = app.exec()
    timer.stop()

    if dlg._thread is not None and dlg._thread.isRunning():
        dlg._thread.cancel()
        # Cleanup cannot extend the success deadline. If it cannot finish,
        # fail this test process without destroying a still-running QThread.
        if not dlg._thread.wait(3000):
            print("batch worker did not stop after cancellation", file=sys.stderr)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)

    assert not completion["timed_out"], "timeout waiting for batch"
    assert ret == 0, f"event loop failed: {ret}"
    assert not worker_errors, worker_errors
    assert dlg._thread is not None and not dlg._thread.isRunning()
    assert len(completed_batches) == 1, completed_batches
    result_statuses = [result.status for result in completed_batches[0]]
    print(f"Batch result statuses: {result_statuses}")
    assert result_statuses == ["ok"] * n_tasks, result_statuses
    result_tasks = sorted(
        (result.task for result in completed_batches[0]), key=lambda task: task.name
    )
    assert result_tasks == sorted(dlg._tasks, key=lambda task: task.name), result_tasks

    # Check that each series produced both output files.
    for series_name in ("series_a", "series_b"):
        out_dir = tmp / "group_a" / series_name
        tif_out = out_dir / f"{series_name}_edited_tif.tif"
        avi_out = out_dir / f"{series_name}_edited.avi"
        assert tif_out.exists(), tif_out
        assert avi_out.exists(), avi_out

    # Check the completion labels in the active language.
    statuses = []
    for i in range(dlg.task_table.rowCount()):
        item = dlg.task_table.item(i, 1)
        statuses.append(item.text() if item else "?")
    print(f"Task statuses: {statuses}")
    assert statuses == [tr("完了")] * n_tasks, statuses

    dlg.close()
    print(f"BatchDialog smoke test OK (exit={ret})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
