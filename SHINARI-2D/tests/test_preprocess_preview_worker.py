"""Regression tests for preview computation and worker lifecycle.

Direct calls to ``PreviewWorker.run()`` check frame computation, source
snapshots, and failure payloads. Handler tests check stale-result rejection,
worker ownership, and preview/export coordination. Separate tests start a
real ``QThread`` to check event-loop activity, the delayed busy indicator,
and window closure during a slow preview.
"""

from __future__ import annotations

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

from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    GaussianBlurStep,
    I0CorrectionStep,
    TemporalAverageStep,
)


def _make_stack_and_pipeline(tmp_path: Path):
    bg = np.full((10, 10), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    stack = np.full((4, 10, 10), 4.0, dtype=np.float32)
    stack[2, 3, 3] = 20.0  # a distinctive pixel so equality checks are meaningful
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack, photometric="minisblack")

    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=5, roi_height=5, ref_slice=1),
        ]
    )
    return stack_path, pipeline


def _make_window(app, tmp_path: Path):
    import src.gui.preprocess.main_window as mw

    stack_path, pipeline = _make_stack_and_pipeline(tmp_path)
    win = mw.MainWindow()
    win.pipeline_panel.set_pipeline(pipeline)
    win._load_source(str(stack_path))
    return mw, win, pipeline


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("size", [(820, 620), (1500, 850)])
def test_histogram_toggle_returns_space_without_changing_images(
    app, monkeypatch, language, size,
):
    from src import i18n
    from src.gui.preprocess.main_window import MainWindow
    from src.gui.styles import get_app_style

    monkeypatch.setattr(i18n, "_LANG", language)
    win = MainWindow()
    win._preview_timer.stop()
    win.setStyleSheet(get_app_style())
    win.resize(*size)
    try:
        win.show()
        frame = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
        win._on_preview_ready(frame, {"_preview_before_frame": frame})
        app.processEvents()
        menu_action = win.menuBar().actions()[0]
        toggle = menu_action.menu().actions()[0]
        assert menu_action.text() == ("表示" if language == "ja" else "View")
        assert toggle.text() == (
            "ヒストグラムを表示" if language == "ja" else "Show histogram"
        )
        assert not toggle.isChecked()
        assert win.histogram.isHidden()
        assert win.size().width() == size[0]
        assert win.size().height() == size[1]
        assert win.menuBar().actionGeometry(menu_action).right() < size[0]
        views = (win.preview.view_before, win.preview.view_after)
        expanded_heights = [view.viewport().height() for view in views]
        images = [view._pixmap_item.pixmap().toImage() for view in views]
        pipeline_json = win.pipeline_panel.pipeline.to_json()
        generation = win._preview_generation

        for _ in range(2):
            toggle.trigger()
            app.processEvents()
            assert win.histogram.isVisible()
            assert all(view.viewport().height() < height
                       for view, height in zip(views, expanded_heights))
            toggle.trigger()
            app.processEvents()
            assert win.histogram.isHidden()
            assert [view.viewport().height() for view in views] == expanded_heights
            assert [view._pixmap_item.pixmap().toImage() for view in views] == images
            assert win.pipeline_panel.pipeline.to_json() == pipeline_json
            assert win._preview_generation == generation
            assert not win._preview_timer.isActive()
    finally:
        win.close()
        win.deleteLater()


def test_histogram_shows_latest_processed_frame_after_hidden_update(app, tmp_path):
    mw, win, pipeline = _make_window(app, tmp_path)
    win._preview_timer.stop()
    try:
        win.show()
        for idx in (0, 2):
            win.preview.set_current_index(idx)
            win._preview_timer.stop()
            worker = mw.PreviewWorker(
                win, ProcessingPipeline.from_json(pipeline.to_json()), idx,
                generation=win._preview_generation,
            )
            results = []
            worker.result_ready.connect(lambda after, ctx: results.append((after, ctx)))
            worker.run()
            assert len(results) == 1
            after, ctx = results[0]
            win._on_preview_ready(after, ctx)
            assert win.histogram.isHidden()

        menu_action = win.menuBar().actions()[0]
        toggle = menu_action.menu().actions()[0]
        toggle.trigger()
        app.processEvents()
        assert win.histogram.isVisible()
        counts, edges = np.histogram(after, bins=win.histogram.NBINS)
        np.testing.assert_array_equal(win.histogram._counts, counts)
        np.testing.assert_array_equal(win.histogram._edges, edges)
        assert win.histogram._bc_min == ctx["bc_min"]
        assert win.histogram._bc_max == ctx["bc_max"]
        assert not win._preview_timer.isActive()
    finally:
        win.close()
        win.deleteLater()


def test_preview_worker_matches_direct_pipeline_computation(app, tmp_path):
    """Compare worker output with direct I0 correction and brightness adjustment."""
    mw, win, pipeline = _make_window(app, tmp_path)
    try:
        idx = 2
        snapshot = ProcessingPipeline.from_json(pipeline.to_json())

        # Expected: build ctx the same way PreviewWorker does, inline.
        ref_processed = win._compute_ref_for_bc(pipeline)
        expected_ctx: dict = {}
        if ref_processed is not None:
            expected_ctx["ref_slice_data"] = ref_processed
        expected_after = pipeline.apply_single(win.stack.get_frame(idx), expected_ctx)

        worker = mw.PreviewWorker(win, snapshot, idx)
        results = []
        worker.result_ready.connect(lambda after, ctx: results.append((after, ctx)))
        failures = []
        worker.failed.connect(lambda msg: failures.append(msg))
        worker.run()  # synchronous: exercises PreviewWorker.run() directly

        assert not failures, f"PreviewWorker failed: {failures}"
        assert len(results) == 1
        after, ctx = results[0]
        np.testing.assert_allclose(after, expected_after)
        assert ctx.get("bc_min") == pytest.approx(expected_ctx.get("bc_min"))
        assert ctx.get("bc_max") == pytest.approx(expected_ctx.get("bc_max"))
    finally:
        win.close()
        win.deleteLater()


def test_preview_worker_carries_before_frame_for_gui_thread_display(app, tmp_path):
    """ctx['_preview_before_frame'] lets the GUI-thread result handler render
    the raw ("before") frame without its own get_frame() call -- get_frame()
    must stay confined to the worker thread (_VideoProvider is not safe
    to read from two threads at once)."""
    mw, win, pipeline = _make_window(app, tmp_path)
    try:
        idx = 2
        expected_raw = win.stack.get_frame(idx)
        snapshot = ProcessingPipeline.from_json(pipeline.to_json())

        worker = mw.PreviewWorker(win, snapshot, idx)
        results = []
        worker.result_ready.connect(lambda after, ctx: results.append((after, ctx)))
        worker.run()

        assert len(results) == 1
        _after, ctx = results[0]
        assert "_preview_before_frame" in ctx
        np.testing.assert_array_equal(ctx["_preview_before_frame"], expected_raw)
    finally:
        win.close()
        win.deleteLater()


def test_fixed_pattern_preview_emits_controlled_failure_payload(
    app, tmp_path, monkeypatch,
):
    mw, win, _pipeline = _make_window(app, tmp_path)
    pipeline = ProcessingPipeline(steps=[
        FixedPatternRemovalStep(
            roi_x=0, roi_y=0, roi_width=4, roi_height=4,
            mode="subtract", n_sample_frames=4,
        ),
    ])

    def fail_measurement(*_args, **_kwargs):
        raise OSError(r"C:\private\fixed-pattern-detail")

    monkeypatch.setattr(
        pipeline, "measure_fixed_pattern", fail_measurement)
    failures = []
    worker = mw.PreviewWorker(win, pipeline, 0)
    worker.failed.connect(failures.append)
    try:
        worker.run()
        assert failures == [
            "固定パターンを測定できませんでした。\n"
            "入力画像と固定パターン除去の設定を確認してください。"
        ]
        assert "private" not in failures[0]
    finally:
        win.close()
        win.deleteLater()


def test_clahe_preview_failure_is_not_silently_replaced_with_default_range(
    app, tmp_path, monkeypatch,
):
    mw, win, _pipeline = _make_window(app, tmp_path)
    pipeline = ProcessingPipeline(steps=[CLAHEStep()])

    def fail_measurement(*_args, **_kwargs):
        raise OSError(r"C:\private\clahe-detail")

    monkeypatch.setattr(pipeline, "measure_clahe_range", fail_measurement)
    try:
        with pytest.raises(mw._PreviewMeasurementError) as caught:
            win._get_or_compute_clahe_range(pipeline)
        message = str(caught.value)
        assert "コントラスト調整範囲を測定できませんでした" in message
        assert "private" not in message
    finally:
        win.close()
        win.deleteLater()


_FP_ROI = dict(roi_x=6, roi_y=6, roi_width=12, roi_height=12)


def _make_fixed_pattern_window(tmp_path: Path):
    """Open a noisy six-frame sequence with stationary defects inside ``_FP_ROI``."""
    import src.gui.preprocess.main_window as mw

    rng = np.random.default_rng(20261001)
    frames, height, width = 6, 24, 24
    ramp = np.linspace(0.0, 6.0, width, dtype=np.float32)[None, None, :]
    stack = (
        100.0 + ramp + rng.normal(0.0, 0.5, size=(frames, height, width))
    ).astype(np.float32)
    stack[:, 10, 10] += 30.0
    stack[:, 13, 14] += 4.0
    stack[:, 8, 15] -= 3.0
    stack_path = tmp_path / "fixed_pattern.tif"
    tifffile.imwrite(str(stack_path), stack, photometric="minisblack")

    win = mw.MainWindow()
    win._load_source(str(stack_path))
    # Keep the debounce timer from starting a second, threaded preview.
    win._preview_timer.stop()
    return mw, win


def _fixed_pattern_step(mode: str) -> FixedPatternRemovalStep:
    return FixedPatternRemovalStep(
        mode=mode,
        n_sample_frames=6,
        baseline_mode="local_median",
        local_median_size=9,
        threshold_sigma=3.0,
        threshold_dilate=1,
        **_FP_ROI,
    )


def _preview_frame(mw, win, pipeline: ProcessingPipeline, idx: int):
    """Run one preview synchronously from a snapshot, as the window does."""
    snapshot = ProcessingPipeline.from_json(pipeline.to_json())
    worker = mw.PreviewWorker(win, snapshot, idx, stack=win.stack)
    worker.run()
    assert worker.terminal_outcome is not None
    kind, payload = worker.terminal_outcome
    assert kind == "ready", payload
    after, ctx = payload
    return after, ctx


def _exported_frames(pipeline: ProcessingPipeline, stack):
    """Process the sequence through the export path; return frames and context."""
    snapshot = ProcessingPipeline.from_json(pipeline.to_json())
    frames: dict = {}

    def keep(index, out, _ctx):
        frames[index] = np.array(out, copy=True)

    run = (
        snapshot.apply_streaming_with_temporal
        if snapshot.has_temporal_step()
        else snapshot.apply_streaming
    )
    ctx = run(stack, {}, on_frame=keep)
    return frames, ctx


def _set_step(index: int, name: str, value):
    def change(pipeline: ProcessingPipeline) -> None:
        setattr(pipeline.steps[index], name, value)

    return change


@pytest.mark.parametrize(
    "change",
    [
        _set_step(1, "baseline_mode", "global"),
        _set_step(1, "local_median_size", 3),
        _set_step(1, "threshold_sigma", 0.0),
        _set_step(1, "threshold_dilate", 0),
        _set_step(0, "sigma", 2.0),
        _set_step(0, "enabled", False),
    ],
    ids=[
        "baseline",
        "local-median-window",
        "threshold",
        "dilation",
        "preceding-step-setting",
        "preceding-step-disabled",
    ],
)
def test_subtract_preview_follows_every_setting_that_changes_the_map(
    app, tmp_path, change,
):
    """A cached subtraction map must not outlive the settings it was made from."""
    mw, win = _make_fixed_pattern_window(tmp_path)
    try:
        pipeline = ProcessingPipeline(
            steps=[GaussianBlurStep(sigma=0.6), _fixed_pattern_step("subtract")]
        )
        idx = 2
        first, _ = _preview_frame(mw, win, pipeline, idx)
        np.testing.assert_allclose(
            first, _exported_frames(pipeline, win.stack)[0][idx], rtol=0, atol=1e-5
        )

        change(pipeline)
        second, _ = _preview_frame(mw, win, pipeline, idx)
        exported = _exported_frames(pipeline, win.stack)[0][idx]

        assert not np.allclose(exported, first, rtol=0, atol=1e-3), (
            "the changed setting must alter the exported frame for this check"
        )
        np.testing.assert_allclose(second, exported, rtol=0, atol=1e-5)
    finally:
        win.close()
        win.deleteLater()


def test_fixed_pattern_preview_measures_again_only_when_its_inputs_change(
    app, tmp_path, monkeypatch,
):
    """Frame changes and the fill radius reuse the measurement; detection does not."""
    mw, win = _make_fixed_pattern_window(tmp_path)
    try:
        measured = []
        original = ProcessingPipeline.measure_fixed_pattern

        def counting(self, *args, **kwargs):
            measured.append(True)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(ProcessingPipeline, "measure_fixed_pattern", counting)
        step = _fixed_pattern_step("auto_inpaint")
        pipeline = ProcessingPipeline(
            steps=[step, BCAdjustStep(ref_slice=1, **_FP_ROI)]
        )

        _preview_frame(mw, win, pipeline, 0)
        assert len(measured) == 1
        _preview_frame(mw, win, pipeline, 3)
        step.inpaint_radius = 5.0
        pipeline.steps[1].roi_width = 8
        _preview_frame(mw, win, pipeline, 3)
        assert len(measured) == 1

        step.threshold_dilate = 2
        _preview_frame(mw, win, pipeline, 3)
        assert len(measured) == 2
    finally:
        win.close()
        win.deleteLater()


def test_subtract_preview_does_not_reuse_the_map_of_another_source(app, tmp_path):
    """A second source of the same size gets its own subtraction map."""
    from src.preprocess.stack_io import ImageStack

    mw, win = _make_fixed_pattern_window(tmp_path)
    try:
        pipeline = ProcessingPipeline(steps=[_fixed_pattern_step("subtract")])
        idx = 2
        _preview_frame(mw, win, pipeline, idx)

        shifted = np.stack(
            [win.stack.get_frame(i) for i in range(win.stack.n_frames)]
        ).copy()
        shifted[:, 10, 10] -= 30.0
        shifted[:, 15, 9] += 25.0
        win.stack = ImageStack(shifted, source="")
        second, _ = _preview_frame(mw, win, pipeline, idx)

        np.testing.assert_allclose(
            second, _exported_frames(pipeline, win.stack)[0][idx], rtol=0, atol=1e-5
        )
    finally:
        win.close()
        win.deleteLater()


def test_auto_detect_preview_fills_only_the_detected_pixels_like_export(
    app, tmp_path,
):
    """Automatic detection must use the measured mask, not the whole region."""
    mw, win = _make_fixed_pattern_window(tmp_path)
    try:
        step = _fixed_pattern_step("auto_inpaint")
        pipeline = ProcessingPipeline(steps=[step])
        idx = 2
        raw = win.stack.get_frame(idx)

        after, _ = _preview_frame(mw, win, pipeline, idx)
        exported = _exported_frames(pipeline, win.stack)[0][idx]
        whole_region = step.apply(np.array(raw, copy=True), {})

        assert not np.allclose(exported, whole_region, rtol=0, atol=1e-3), (
            "export must differ from whole-region filling for this check"
        )
        np.testing.assert_allclose(after, exported, rtol=0, atol=1e-5)
        changed = int(np.count_nonzero(np.abs(after - raw) > 0.1))
        assert 0 < changed < 40, changed

        # Detection settings also reach the preview.
        step.threshold_sigma = 0.0
        refilled, _ = _preview_frame(mw, win, pipeline, idx)
        np.testing.assert_allclose(
            refilled,
            _exported_frames(pipeline, win.stack)[0][idx],
            rtol=0,
            atol=1e-5,
        )
        assert int(np.count_nonzero(np.abs(refilled - raw) > 0.1)) > changed
    finally:
        win.close()
        win.deleteLater()


@pytest.mark.parametrize("mode", ["subtract", "auto_inpaint"])
@pytest.mark.parametrize(
    "later_steps",
    [
        lambda: [TemporalAverageStep(n_frames=3)],
        lambda: [CLAHEStep(), BCAdjustStep(ref_slice=1, **_FP_ROI)],
        lambda: [
            TemporalAverageStep(n_frames=3),
            CLAHEStep(),
            BCAdjustStep(ref_slice=1, **_FP_ROI),
        ],
    ],
    ids=["temporal-average", "contrast-and-range", "all-later-steps"],
)
def test_fixed_pattern_preview_matches_export_through_later_steps(
    app, tmp_path, mode, later_steps,
):
    """Neighbor frames, the CLAHE range and the reference use the same state."""
    mw, win = _make_fixed_pattern_window(tmp_path)
    try:
        pipeline = ProcessingPipeline(
            steps=[_fixed_pattern_step(mode), *later_steps()]
        )
        idx = 2
        after, ctx = _preview_frame(mw, win, pipeline, idx)
        frames, exported_ctx = _exported_frames(pipeline, win.stack)

        np.testing.assert_allclose(after, frames[idx], rtol=0, atol=1e-4)
        for key in ("bc_min", "bc_max"):
            if key in exported_ctx:
                assert ctx[key] == pytest.approx(exported_ctx[key], abs=1e-4)
    finally:
        win.close()
        win.deleteLater()


def test_preview_worker_uses_frozen_stack_snapshot(app):
    """Opening another source mid-run must not mix its frames into the worker."""
    import src.gui.preprocess.main_window as mw

    class _RecordingStack:
        n_frames = 2
        width = 8
        height = 8

        def __init__(self, value: float):
            self.value = value
            self.calls = []

        def get_frame(self, idx):
            self.calls.append(idx)
            return np.full((8, 8), self.value + idx, dtype=np.float32)

    old_stack = _RecordingStack(4.0)
    new_stack = _RecordingStack(40.0)
    pipeline = ProcessingPipeline(
        [BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=1)]
    )
    win = mw.MainWindow()
    try:
        win._preview_timer.stop()
        win.stack = old_stack
        worker = mw.PreviewWorker(
            win, pipeline, 0, stack=old_stack, generation=7
        )
        win.stack = new_stack
        results = []
        worker.result_ready.connect(lambda after, ctx: results.append((after, ctx)))

        worker.run()

        assert results
        assert old_stack.calls, "the frozen source was never read"
        assert new_stack.calls == [], "frames from the replacement source were mixed in"
        assert results[0][1]["_preview_generation"] == 7
        assert results[0][1]["_preview_stack_snapshot"] is old_stack
    finally:
        win.close()
        win.deleteLater()


def test_update_preview_now_defers_instead_of_double_starting(
    app, tmp_path, monkeypatch,
):
    """While a PreviewWorker is running, _update_preview_now must not start a
    second one (that could let an older/slower run's result overwrite a
    newer one) -- it only sets the stale flag for the running worker's
    completion handler to pick up."""
    mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        class _FakeRunningWorker:
            def isRunning(self) -> bool:
                return True

        sentinel = _FakeRunningWorker()
        with monkeypatch.context() as patch:
            patch.setattr(win, "_preview_worker", sentinel)
            patch.setattr(win, "_preview_stale", False)

            win._update_preview_now()

            assert win._preview_stale is True
            assert win._preview_worker is sentinel, (
                "a second worker must not be started while one is running"
            )
    finally:
        win.close()
        win.deleteLater()


def test_preview_owner_is_retained_until_finished_then_stale_restarts(
    app, tmp_path, monkeypatch,
):
    """A queued result must not release QThread ownership before finished."""
    mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        class _FinishedWorker:
            terminal_outcome = None

        calls = []
        monkeypatch.setattr(win, "_start_preview_worker", lambda: calls.append(1))
        worker = _FinishedWorker()
        win._preview_worker = worker
        win._preview_stale = True

        dummy_after = np.zeros((4, 4), dtype=np.float32)
        win._on_preview_ready(dummy_after, {})

        assert win._preview_worker is worker
        assert calls == []

        win._on_preview_worker_finished(worker)

        assert win._preview_worker is None
        assert calls == [1], "a stale request must restart the worker exactly once"
    finally:
        win.close()
        win.deleteLater()


def test_preview_ready_does_not_restart_when_not_stale(app, tmp_path, monkeypatch):
    mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        class _FinishedWorker:
            terminal_outcome = None

        calls = []
        monkeypatch.setattr(win, "_start_preview_worker", lambda: calls.append(1))
        worker = _FinishedWorker()
        win._preview_worker = worker
        win._preview_stale = False

        dummy_after = np.zeros((4, 4), dtype=np.float32)
        win._on_preview_ready(dummy_after, {})

        assert win._preview_worker is worker
        assert calls == []

        win._on_preview_worker_finished(worker)

        assert win._preview_worker is None
        assert calls == []
    finally:
        win.close()
        win.deleteLater()


def test_preview_ready_discards_obsolete_generation(app, tmp_path, monkeypatch):
    """An old source/pipeline generation must never be painted before restart."""
    mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        old_stack = win.stack
        replacement_stack = object()
        win.stack = replacement_stack
        win._preview_generation = 12
        class _FinishedWorker:
            terminal_outcome = None

        worker = _FinishedWorker()
        win._preview_worker = worker
        painted = []
        restarted = []
        monkeypatch.setattr(
            win.preview, "set_after_image", lambda image: painted.append(image)
        )
        monkeypatch.setattr(win, "_start_preview_worker", lambda: restarted.append(1))

        win._on_preview_ready(
            np.ones((4, 4), dtype=np.float32),
            {
                "_preview_generation": 11,
                "_preview_stack_snapshot": old_stack,
                "_preview_before_frame": np.ones((4, 4), dtype=np.float32),
            },
        )

        assert painted == []
        assert restarted == []
        assert win._preview_worker is worker
        assert win._preview_stale is True

        win._on_preview_worker_finished(worker)

        assert restarted == [1]
        assert win._preview_worker is None
    finally:
        win.close()
        win.deleteLater()


def test_old_preview_finished_cannot_clear_newer_owner(
    app, tmp_path, monkeypatch,
):
    """A delayed finished callback from an old worker must be identity-safe."""
    _mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        class _FinishedWorker:
            terminal_outcome = None

            def isRunning(self):
                return False

        old_worker = _FinishedWorker()
        new_worker = _FinishedWorker()
        restarted = []
        monkeypatch.setattr(
            win, "_start_preview_worker", lambda: restarted.append(True)
        )
        win._preview_worker = new_worker
        win._preview_stale = True

        win._on_preview_worker_finished(old_worker)

        assert win._preview_worker is new_worker
        assert restarted == []
    finally:
        win.close()
        win.deleteLater()


def test_preview_waits_while_export_owns_image_stack(
    app, tmp_path, monkeypatch,
):
    """Preview and export must never read one ImageStack concurrently."""
    _mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        export_owner = object()
        started = []
        monkeypatch.setattr(
            win, "_start_preview_worker", lambda: started.append(True)
        )
        win._export_thread = export_owner
        win._preview_stale = False

        win._update_preview_now()

        assert started == []
        assert win._preview_stale is True

        win._on_export_thread_finished(export_owner)

        assert win._export_thread is None
        assert started == [True]
    finally:
        win.close()
        win.deleteLater()


def test_preview_worker_real_thread_keeps_gui_responsive_and_shows_overlay(
    app, tmp_path, monkeypatch,
):
    """A slow preview on a real background thread keeps the GUI responsive.

    A subtract-mode FixedPatternRemoval pipeline is slowed by a monkeypatched
    sleep, not by image size or frame count (which would make CI flaky), so
    the background QThread run reliably crosses the 200 ms busy-overlay
    threshold. The GUI event loop is pumped throughout to check that its
    timer keeps firing during the delay.
    """
    import time

    from src.preprocess.steps import FixedPatternRemovalStep
    from PySide6.QtCore import QTimer

    import src.gui.preprocess.main_window as mw

    T, H, W = 10, 8, 8
    rng = np.random.default_rng(20260807)
    stack = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    stack_path = tmp_path / "slow_stack.tif"
    tifffile.imwrite(str(stack_path), stack, photometric="minisblack")

    slow_pipeline = ProcessingPipeline(steps=[
        FixedPatternRemovalStep(
            roi_x=0, roi_y=0, roi_width=4, roi_height=4,
            mode="subtract", n_sample_frames=8,
        ),
    ])

    # Delay map estimation so the worker crosses the busy-indicator threshold.
    # Patching apply() would delay only the final preview frame, rather than
    # the map-estimation stage exercised here.
    original_estimate = FixedPatternRemovalStep.estimate_contam_map

    def slow_estimate(self, samples, roi_mask):
        time.sleep(0.5)
        return original_estimate(self, samples, roi_mask)

    monkeypatch.setattr(
        FixedPatternRemovalStep, "estimate_contam_map", slow_estimate
    )

    from src.preprocess.stack_io import ImageStack

    win = mw.MainWindow()
    try:
        win.pipeline_panel.set_pipeline(slow_pipeline)
        win.stack = ImageStack.from_path(str(stack_path))
        win.preview.set_total_frames(win.stack.n_frames)
        win.preview.set_current_index(0)

        # set_pipeline()/set_current_index() above (and MainWindow.__init__)
        # queue a 120 ms debounce timer via _schedule_preview(). It cannot
        # have fired yet because no processEvents() has run, so stopping it
        # leaves exactly the one PreviewWorker run started below. A second,
        # timer-triggered run would make the "worker finished / overlay
        # hidden" assertions below flaky.
        win._preview_timer.stop()

        win._preview_stale = False
        win._start_preview_worker()

        worker = win._preview_worker
        assert worker is not None
        assert win._preview_busy_timer.isActive()

        tick_counter = {"n": 0}
        ticker = QTimer(win)
        ticker.setInterval(5)
        ticker.timeout.connect(
            lambda: tick_counter.__setitem__("n", tick_counter["n"] + 1)
        )
        ticker.start()

        overlay_seen_active = False
        deadline = time.monotonic() + 5.0
        while worker.isRunning() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
            if win._preview_busy.is_active():
                overlay_seen_active = True
        ticker.stop()

        assert not worker.isRunning(), "worker did not finish within the test deadline"
        assert tick_counter["n"] >= 5, (
            "the GUI event loop must keep ticking while PreviewWorker runs in "
            "the background (a GUI-thread freeze would starve this timer)"
        )
        assert overlay_seen_active, (
            "the 200 ms delayed busy overlay must appear for a run this slow"
        )

        # Process queued completion handling and check that it clears the overlay.
        for _ in range(20):
            app.processEvents()
        assert win._preview_busy.is_active() is False
        assert win._preview_worker is None
    finally:
        win.close()
        win.deleteLater()


def test_busy_overlay_only_shown_while_worker_still_running(
    app, tmp_path, monkeypatch,
):
    """The 200 ms delayed busy overlay must not appear once the worker has
    already finished by the time the timer fires."""
    mw, win, _pipeline = _make_window(app, tmp_path)
    try:
        class _FakeWorker:
            def __init__(self, running: bool) -> None:
                self._running = running

            def isRunning(self) -> bool:
                return self._running

        with monkeypatch.context() as patch:
            patch.setattr(win, "_preview_worker", _FakeWorker(running=False))
            win._show_preview_busy_overlay()
            assert win._preview_busy.is_active() is False

            patch.setattr(win, "_preview_worker", _FakeWorker(running=True))
            win._show_preview_busy_overlay()
            assert win._preview_busy.is_active() is True
            win._preview_busy.hide_busy()
    finally:
        win.close()
        win.deleteLater()


def test_close_waits_for_running_preview_worker(app):
    """Closing the window waits for the slow preview worker to finish."""
    import time

    import src.gui.preprocess.main_window as mw

    class _SlowStack:
        n_frames = 1
        width = 8
        height = 8

        def get_frame(self, _idx):
            time.sleep(0.15)
            return np.ones((8, 8), dtype=np.float32)

    win = mw.MainWindow()
    win._preview_timer.stop()
    win.pipeline_panel.set_pipeline(ProcessingPipeline([]))
    win._preview_timer.stop()
    win.stack = _SlowStack()
    win.preview.set_total_frames(1)
    win._start_preview_worker()
    worker = win._preview_worker
    assert worker is not None and worker.isRunning()

    win.close()

    assert not worker.isRunning()
    assert win._preview_worker is None
    assert win._preview_closing is True
    win.deleteLater()


def test_preview_completion_is_quiet_while_window_is_closing(app, monkeypatch):
    """Queued preview success/failure signals must be harmless during close.

    A worker can finish while ``closeEvent`` is waiting.  Its queued callback
    must neither repaint/restart work nor open a modal dialog that would hang
    the offscreen close path.
    """
    import src.gui.preprocess.main_window as mw

    win = mw.MainWindow()
    win._preview_timer.stop()
    modal_calls = []
    painted = []
    restarted = []
    win.statusBar().showMessage("closing sentinel")
    try:
        def record_modal(*args, **kwargs):
            modal_calls.append((args, kwargs))

        with monkeypatch.context() as patch:
            patch.setattr(win, "_preview_closing", True)
            patch.setattr(win, "_preview_worker", object())
            patch.setattr(
                win.preview, "set_before_image", lambda image: painted.append(image)
            )
            patch.setattr(
                win.preview, "set_after_image", lambda image: painted.append(image)
            )
            patch.setattr(
                win.histogram,
                "set_data",
                lambda *args, **kwargs: painted.append((args, kwargs)),
            )
            patch.setattr(
                win, "_start_preview_worker", lambda: restarted.append(True)
            )
            for method_name in ("information", "critical", "warning", "question"):
                patch.setattr(mw.QMessageBox, method_name, record_modal)

            win._on_preview_ready(
                np.ones((4, 4), dtype=np.float32),
                {"_preview_before_frame": np.ones((4, 4), dtype=np.float32)},
            )
            win._on_preview_failed("must stay silent during close")

            assert modal_calls == []
            assert painted == []
            assert restarted == []
            assert win.statusBar().currentMessage() == "closing sentinel"
    finally:
        win.close()
        win.deleteLater()


def test_embedded_preprocessor_emits_closed_only_after_accepted_close(
    app, monkeypatch,
):
    """A rejected editor close must keep the ImagingPanel ownership link."""
    import src.gui.imaging_panel as imaging_panel

    class _TimeoutExport:
        def __init__(self) -> None:
            self.cancel_calls = 0
            self.wait_calls = []

        def isRunning(self) -> bool:
            return True

        def cancel(self) -> None:
            self.cancel_calls += 1

        def wait(self, timeout_ms: int) -> bool:
            self.wait_calls.append(timeout_ms)
            return False

    panel = imaging_panel.ImagingPanel()
    win = None
    try:
        panel.launch_aip_window()
        win = panel._aip_window
        assert win is not None
        emitted_payloads = []
        win.window_closed.connect(emitted_payloads.append)
        timeout_export = _TimeoutExport()

        win.show()
        app.processEvents()
        with monkeypatch.context() as patch:
            patch.setattr(win, "_export_thread", timeout_export)

            assert win.close() is False
            app.processEvents()

            assert timeout_export.cancel_calls == 1
            assert timeout_export.wait_calls == [5000]
            assert emitted_payloads == []
            assert panel._aip_window is win
            assert win.isVisible()

        assert win.close() is True
        app.processEvents()
        assert len(emitted_payloads) == 1
        assert panel._aip_window is None
    finally:
        if win is not None:
            win.close()
            win.deleteLater()
        panel.close()
        panel.deleteLater()
        app.processEvents()
