"""Test preprocessing export intensity bounds, destination checks, and shutdown.

The AVI writer test captures the display bounds after fixed-pattern removal.
GUI tests cover export preconditions and cooperative worker shutdown.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
import tifffile

from src.preprocess.stack_io import ImageStack
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import FixedPatternRemovalStep, BCAdjustStep


def _make_contaminated_stack(path, n=8, h=32, w=32):
    """Write out a stack that has a bright fixed-contamination stripe inside the ROI."""
    rng = np.random.default_rng(3)
    base = np.tile(np.linspace(100, 140, w, dtype=np.float32), (h, 1))
    fixed = np.zeros((h, w), np.float32)
    fixed[:, 10:14] = 400.0  # fixed contamination (common to every frame)
    stack = np.empty((n, h, w), np.float32)
    for i in range(n):
        stack[i] = base + fixed + rng.normal(0, 2.0, size=(h, w)).astype(np.float32)
    tifffile.imwrite(str(path), stack, photometric="minisblack")


def test_export_avi_uses_fp_aware_bc(app, tmp_path, monkeypatch):
    """AVI display bounds include fixed-pattern removal before range measurement.
    Confirm the AVI writer is created with the BC measured after contamination removal.

    The synthetic stripe makes the uncorrected display range more than three
    times as wide, separating it from the range passed to the writer.
    """
    import src.gui.preprocess.main_window as mw

    stack_path = tmp_path / "stack.tif"
    _make_contaminated_stack(stack_path)
    img = ImageStack.from_path(str(stack_path))

    roi = dict(roi_x=4, roi_y=4, roi_width=20, roi_height=20)
    pipeline = ProcessingPipeline(steps=[
        FixedPatternRemovalStep(mode="subtract", n_sample_frames=8, **roi),
        BCAdjustStep(ref_slice=2, **roi),
    ])

    # Correct order (same as the preview): measure_fixed_pattern -> measure_bc
    ctx_ref = {"ref_slice": 2}
    ctx_ref = pipeline.measure_fixed_pattern(img, ctx_ref)
    ctx_ref = pipeline.measure_bc(img, ctx_ref)
    fp_aware_min, fp_aware_max = ctx_ref["bc_min"], ctx_ref["bc_max"]

    # Wrong order (contamination not removed): measure_bc only
    ctx_naive = pipeline.measure_bc(img, {"ref_slice": 2})
    naive_min, naive_max = ctx_naive["bc_min"], ctx_naive["bc_max"]
    # The uncorrected range must exceed three times the corrected range.
    assert (naive_max - naive_min) > 3.0 * (fp_aware_max - fp_aware_min)

    # Capture writer arguments and stage placeholder bytes without encoding video.
    captured = {}

    class _FakeAvi:
        def __init__(self, path, fps=2000.0, bc_min=0.0, bc_max=0.0):
            # The transaction must receive a real completed staged file.
            Path(path).write_bytes(b"complete-fake-video")
            captured["bc_min"] = float(bc_min)
            captured["bc_max"] = float(bc_max)
            captured["frames"] = 0

        def write_frame(self, idx, frame_float):
            captured["frames"] += 1

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(mw, "AviStackWriter", _FakeAvi)

    thread = mw.ExportThread(
        pipeline=pipeline,
        stack=img,
        ref_slice=2,
        mode="avi",
        out_avi=tmp_path / "out.avi",
        fps=2000.0,
    )
    completed = []
    errors = []
    thread.done.connect(lambda *_: completed.append(True))
    thread.failed.connect(errors.append)
    thread.run()  # synchronous run (no event loop needed)
    assert completed == [True] and errors == []

    # The AVI writer should be created with the FP-aware bc
    assert "bc_min" in captured, "AviStackWriter was not created"
    assert captured["frames"] == img.n_frames
    assert abs(captured["bc_min"] - fp_aware_min) < 1e-3
    assert abs(captured["bc_max"] - fp_aware_max) < 1e-3
    # Distinguish the captured maximum from the uncorrected maximum.
    assert abs(captured["bc_max"] - naive_max) > 1.0


@pytest.mark.parametrize("with_disabled_step", [False, True], ids=["missing", "disabled"])
def test_export_avi_requires_bc_step(app, tmp_path, monkeypatch, with_disabled_step):
    """AVI output without an enabled BCAdjustStep fails with a clear error.

    A disabled step in the pipeline does not count; the guidance asks to add
    or enable one.
    """
    import src.gui.preprocess.main_window as mw
    from src.preprocess.steps import GaussianBlurStep

    stack_path = tmp_path / "stack.tif"
    _make_contaminated_stack(stack_path, n=4)
    img = ImageStack.from_path(str(stack_path))

    steps = [GaussianBlurStep(sigma=1.0)]
    if with_disabled_step:
        steps.append(BCAdjustStep(enabled=False))
    pipeline = ProcessingPipeline(steps=steps)

    errors = []
    thread = mw.ExportThread(
        pipeline=pipeline, stack=img, ref_slice=0,
        mode="avi", out_avi=tmp_path / "out.avi", fps=2000.0,
    )
    thread.failed.connect(lambda m: errors.append(m))
    thread.run()
    assert errors == [
        "動画の書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
        "処理パイプラインに追加するか有効にして、もう一度実行してください。"
    ]


def test_export_does_not_open_destination_dialog_while_preview_owns_stack(
    app, monkeypatch,
):
    """Export checks both source and destination ownership while preview completion
    is awaiting its finished signal."""
    import src.gui.preprocess.main_window as mw

    win = mw.MainWindow()
    win._preview_timer.stop()
    dialogs = []
    warnings = []
    try:
        win.stack = object()
        with monkeypatch.context() as patch:
            patch.setattr(win, "_preview_worker", object())
            patch.setattr(
                mw.QFileDialog,
                "getSaveFileName",
                lambda *_args, **_kwargs: dialogs.append(True),
            )
            patch.setattr(
                mw.QMessageBox,
                "warning",
                lambda _parent, title, message: warnings.append(
                    (title, message)
                ),
            )

            win._on_export("tiff")

        assert dialogs == []
        assert warnings == [
            ("書き出し", "プレビュー処理が完了してから書き出してください。")
        ]
        assert win._export_thread is None
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_single_shot_export_refuses_destination_inside_loaded_input(
    app, monkeypatch, tmp_path,
):
    """The single-shot export must refuse the loaded source as destination.

    Choosing the loaded input folder for TIFF-folder export must be rejected
    before an export worker is created.
    """
    import src.gui.preprocess.main_window as mw

    source_dir = tmp_path / "input_frames"
    source_dir.mkdir()

    class _StackStub:
        source = str(source_dir)
        n_frames = 1

    win = mw.MainWindow()
    win._preview_timer.stop()
    warnings = []
    try:
        win.stack = _StackStub()
        with monkeypatch.context() as patch:
            patch.setattr(
                mw.QFileDialog,
                "getExistingDirectory",
                lambda *_args, **_kwargs: str(source_dir),
            )
            patch.setattr(
                mw.QMessageBox,
                "warning",
                lambda _parent, title, message: warnings.append(
                    (title, message)
                ),
            )

            win._on_export("tiff_folder")

        assert len(warnings) == 1
        assert warnings[0][0] == "書き出し"
        assert "重なっています" in warnings[0][1]
        assert win._export_thread is None
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_close_requests_export_cancel_and_rejects_while_thread_is_running(
    app, monkeypatch,
):
    """A timed-out cooperative stop must leave both window and QThread owned."""
    import threading

    from PySide6.QtCore import QThread

    import src.gui.preprocess.main_window as mw

    class _BlockingExportThread(QThread):
        def __init__(self) -> None:
            super().__init__()
            self.running_event = threading.Event()
            self.release_event = threading.Event()
            self.cancel_requested = threading.Event()
            self.wait_calls = []

        def run(self) -> None:  # type: ignore[override]
            self.running_event.set()
            self.release_event.wait(timeout=10.0)

        def cancel(self) -> None:
            self.cancel_requested.set()

        def wait(self, timeout_ms: int = -1) -> bool:  # type: ignore[override]
            self.wait_calls.append(timeout_ms)
            if timeout_ms == 5000 and self.isRunning():
                return False
            return super().wait(timeout_ms)

        def finish_for_cleanup(self) -> bool:
            self.release_event.set()
            return super().wait(2000)

    win = mw.MainWindow()
    win._preview_timer.stop()
    worker = _BlockingExportThread()
    worker.start()
    try:
        assert worker.running_event.wait(timeout=2.0)
        assert worker.isRunning()
        win.show()
        app.processEvents()

        with monkeypatch.context() as patch:
            patch.setattr(win, "_export_thread", worker)

            assert win.close() is False
            app.processEvents()

            assert worker.cancel_requested.is_set()
            assert worker.wait_calls == [5000]
            assert worker.isRunning()
            assert win._export_thread is worker
            assert win.isVisible()
            assert win._preview_closing is False
            assert "書き出しを停止中" in win.statusBar().currentMessage()
    finally:
        stopped = worker.finish_for_cleanup()
        win.close()
        assert stopped, "test export QThread did not stop"
        win.deleteLater()
        app.processEvents()


def test_close_accepts_only_after_export_cooperative_stop(app, monkeypatch):
    """The accepted branch must observe the export QThread fully stopped."""
    import threading

    from PySide6.QtCore import QThread

    import src.gui.preprocess.main_window as mw

    class _CooperativeExportThread(QThread):
        def __init__(self) -> None:
            super().__init__()
            self.running_event = threading.Event()
            self.cancel_requested = threading.Event()

        def run(self) -> None:  # type: ignore[override]
            self.running_event.set()
            self.cancel_requested.wait(timeout=10.0)

        def cancel(self) -> None:
            self.cancel_requested.set()

        def finish_for_cleanup(self) -> bool:
            self.cancel_requested.set()
            return super().wait(2000)

    win = mw.MainWindow()
    win._preview_timer.stop()
    worker = _CooperativeExportThread()
    worker.start()
    try:
        assert worker.running_event.wait(timeout=2.0)
        assert worker.isRunning()
        win.show()
        app.processEvents()

        with monkeypatch.context() as patch:
            patch.setattr(win, "_export_thread", worker)

            assert win.close() is True

            assert worker.cancel_requested.is_set()
            assert not worker.isRunning()
            assert win._export_thread is None
            assert not win.isVisible()
    finally:
        stopped = worker.finish_for_cleanup()
        win.close()
        assert stopped, "test export QThread did not stop"
        win.deleteLater()
        app.processEvents()


def test_export_completion_callbacks_do_not_show_modals_while_closing(
    app, monkeypatch,
):
    """Queued export outcomes must not open a modal during window teardown."""
    import src.gui.preprocess.main_window as mw

    win = mw.MainWindow()
    win._preview_timer.stop()
    modal_calls = []
    win.statusBar().showMessage("closing sentinel")
    try:
        def record_modal(*args, **kwargs):
            modal_calls.append((args, kwargs))

        with monkeypatch.context() as patch:
            patch.setattr(win, "_preview_closing", True)
            for method_name in ("information", "critical", "warning", "question"):
                patch.setattr(mw.QMessageBox, method_name, record_modal)

            win._on_export_done("out.tif", {})
            win._on_export_failed("must stay silent during close")
            win._on_export_cancelled()

            assert modal_calls == []
            assert win.statusBar().currentMessage() == "closing sentinel"
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
