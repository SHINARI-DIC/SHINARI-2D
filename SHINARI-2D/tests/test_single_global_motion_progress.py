"""Stage progress through the single-analysis worker and its actual GUI wiring."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from src.core import global_motion_sequence, gpu_execution, parallel_batch, static_layer
from src.core.analysis_input import AnalysisInputPlan
from src.core.dic_engine import DICParameters
from src.core.reference_builder import ReferenceFrameConfig
from src.gui import app_window as module
from src.gui.app_window import AnalysisThread
from src.i18n import tr
from tests.test_standard_carryover_gui import readable_render_font


class _Loader:
    def __init__(self, count=4, *, reported=None, exact=True):
        self.images = [np.full((8, 8), i, np.uint8) for i in range(count)]
        self.reported = count if reported is None else reported
        self.frame_count_is_exact = exact
        # Every product loader names its input; starting an analysis reads it
        # to warm the display preparation for that input (none exists here).
        self.source_path = Path("synthetic-input-not-on-disk.tif")

    def frames(self):
        return iter(self.images)

    def get_frame(self, index):
        return self.images[index]

    def total_frames(self):
        return self.reported

    def close(self):
        pass


@pytest.fixture
def case(app, monkeypatch):
    """Tiny deterministic collaborators; exercise the real run/finish control flow."""
    def make(*, custom=False, route="sequential", gmc=True, count=None,
             reported=None, exact=True, preparation=((1, 4), (2, 4), (4, 4))):
        loader = _Loader(count if count is not None else (3 if custom else 4),
                         reported=reported, exact=exact)
        config = ReferenceFrameConfig(enabled=True, n_frames=1) if custom else None
        thread = AnalysisThread(loader, DICParameters(global_motion_comp=gmc),
                                ref_config=config)
        thread._frame_count_min_ms = 0
        thread._frame_ready_min_ms = 0
        state = SimpleNamespace(
            thread=thread, loader=loader, progress=[], counts=[], done=[], errors=[],
            preparation=[], processing=[], pool_transforms=[], repair_progress=[],
            events=[], engines=[], stop_at=None, stop_prepare_at=None, repair_error=False,
        )
        products = [SimpleNamespace(index=i, payload=np.array([i], np.float32))
                    for i in range(len(loader.images))]
        state.products = products
        thread.progress.connect(state.progress.append)
        thread.progress.connect(lambda pct: state.events.append(("progress", pct)))
        thread.frame_count.connect(lambda cur, total: state.counts.append((cur, total)))
        thread.analysis_done.connect(state.done.append)
        thread.analysis_done.connect(lambda done: state.events.append(("done", done)))
        thread.error.connect(state.errors.append)
        monkeypatch.setattr(module, "plan_analysis_input_for_loader", lambda *_:
                            AnalysisInputPlan("native", (), "uint8", None, ("uint8",)))
        monkeypatch.setattr(thread, "_maybe_estimate_static_layer", lambda: None)
        monkeypatch.setattr(module, "build_reference_from_config", lambda *_a, **_k:
                            np.zeros((8, 8), np.uint8) if custom else None)
        monkeypatch.setattr(gpu_execution, "plan_gpu_execution", lambda *_a, **_k:
                            gpu_execution.GPUExecutionPlan("cpu", "cpu", ""))
        monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k:
                            route != "sequential")

        def prepare(*_args, **kwargs):
            assert gmc, "GMC OFF must not prepare tracking"
            assert kwargs["start_index"] == (0 if custom else 1)
            for done, total in preparation:
                kwargs["progress_cb"](done, total)
                state.preparation.append((state.progress[-1], len(thread.results),
                                          list(state.counts)))
                if done == state.stop_prepare_at:
                    thread.stop()
                    # Also cover stop arriving at the final callback: no next
                    # tracker iteration is available to raise cancellation.
                    if (done, total) != preparation[-1]:
                        raise global_motion_sequence.GlobalMotionPreparationCancelled()
            return [np.full((2, 3), i, np.float64) for i in range(loader.reported)]

        monkeypatch.setattr(global_motion_sequence, "prepare_global_motion", prepare)

        class Engine:
            def __init__(self, _params):
                state.engines.append(self)

            def set_reference_image(self, _frame, _roi):
                pass

            def process_frame(self, frame, **kwargs):
                index = int(frame[0, 0])
                if gmc:
                    assert np.array_equal(kwargs["global_motion_transform"],
                                          np.full((2, 3), index, np.float64))
                else:
                    assert kwargs == {}
                state.processing.append(index)
                if index == state.stop_at:
                    thread.stop()
                return products[index]

            def close(self):
                pass

        monkeypatch.setattr(module, "DICEngine", Engine)

        def chunks(_ref, _roi, _params, frames, **kwargs):
            images = list(frames)
            if gmc:
                matrices = kwargs["global_motion_transforms"]
                assert len(matrices) == loader.reported - (0 if custom else 1)
                state.pool_transforms.extend(matrices)
                for frame, matrix in zip(images, matrices):
                    assert np.array_equal(matrix, np.full((2, 3), int(frame[0, 0])))
            else:
                assert "global_motion_transforms" not in kwargs
            if route == "fallback":
                yield 0, images[:2], [products[int(frame[0, 0])] for frame in images[:2]]
                raise RuntimeError("simulated pool failure after two results")
            for index, frame in enumerate(images):
                yield index, [frame], [products[int(frame[0, 0])]]

        monkeypatch.setattr(parallel_batch, "iter_chunk_results", chunks)

        def repair(*_args, **_kwargs):
            state.repair_progress.append(list(state.progress))
            if state.repair_error:
                raise RuntimeError("simulated post-processing failure")

        monkeypatch.setattr(static_layer, "apply_ghost_cell_repair", repair)
        return state

    return make


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("route", ["sequential", "parallel"])
def test_preparation_and_dic_share_monotonic_progress(case, custom, route):
    state = case(custom=custom, route=route)
    state.thread.run()
    assert state.errors == [] and state.done == [True]
    assert state.progress == [12, 25, 50, 50, 66, 82, 99, 100]
    first = 0 if custom else 1
    total = 3 if custom else 4
    # Frame counts retain the reference convention, not invented DIC work.
    assert state.preparation == [(pct, 0, [(first, total)]) for pct in (12, 25, 50)]
    assert state.counts == [(i, total) for i in range(first, total + 1)]
    assert state.thread.results == state.products[first:]
    assert state.thread.execution_meta["processed_frames"] == 3
    assert state.repair_progress[0][-1] == 99
    assert state.events[-2:] == [("progress", 100), ("done", True)]


@pytest.mark.parametrize("custom", [False, True])
def test_pool_retry_keeps_display_progress_without_duplicating_results(case, custom):
    state = case(custom=custom, route="fallback")
    state.thread.run()
    assert state.errors == [] and state.done == [True]
    assert state.progress == [12, 25, 50, 50, 82, 82, 82, 99, 100]
    first = 0 if custom else 1
    assert state.processing == list(range(first, len(state.products)))
    assert state.thread.results == state.products[first:]
    assert state.thread.execution_meta["processed_frames"] == 3
    assert state.thread.cpu_parallel_plan["fallback_to_sequential"] is True
    # Recomputed results restart at one; max-percent must not falsify counts.
    assert state.counts[1:3] == [(first + 2, first + 3), (first + 1, first + 3)]


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("route", ["sequential", "parallel", "fallback"])
def test_gmc_off_preserves_existing_percent_and_processing(case, custom, route):
    state = case(custom=custom, route=route, gmc=False)
    state.thread.run()
    ordinary = [33, 66, 100] if custom else [50, 75, 100]
    expected = [ordinary[1], *ordinary] if route == "fallback" else ordinary
    assert state.progress == expected
    assert state.preparation == []
    assert state.errors == [] and state.done == [True]
    assert state.thread.results == state.products[0 if custom else 1:]


@pytest.mark.parametrize("reference_stage", ["process", "cache", "already", "disabled"])
@pytest.mark.parametrize("gmc", [False, True])
def test_separate_reference_only_reserves_ten_percent_when_processed(
    case, monkeypatch, tmp_path, reference_stage, gmc,
):
    state = case(custom=True, gmc=gmc)
    thread = state.thread
    raw, output = tmp_path / "reference", tmp_path / "processed"
    thread._reference_pipeline_json = "{}"
    thread._ref_config = ReferenceFrameConfig(
        enabled=reference_stage != "disabled", source_path=str(raw), use_range=True)
    calls = []

    def resolve(*_args, **_kwargs):
        calls.append("resolve")
        return raw, reference_stage == "already"

    def imaging(source, pipeline, out_dir, **kwargs):
        calls.append("run")
        assert source == raw and pipeline == "{}" and out_dir == output
        assert kwargs["use_cache"] is True
        if reference_stage == "process":
            kwargs["progress_cb"](1, 2)
            kwargs["progress_cb"](2, 2)
        return module.imaging.ImagingResult(
            ok=True, out_dir=output, n_frames=2, from_cache=reference_stage == "cache")

    monkeypatch.setattr(module.imaging, "resolve_imaging_input", resolve)
    monkeypatch.setattr(module.imaging, "imaging_output_dir", lambda *_: output)
    monkeypatch.setattr(module.imaging, "run_imaging", imaging)
    thread.run()
    assert state.errors == [] and state.done == [True]
    if not gmc:
        assert state.progress == ([50, 100] if reference_stage == "process" else []) + [33, 66, 100]
    elif reference_stage == "process":
        assert state.progress == [5, 10, 10, 20, 30, 50, 50, 66, 82, 99, 100]
    else:
        assert state.progress == [12, 25, 50, 50, 66, 82, 99, 100]
    assert calls == ({"process": ["resolve", "run"], "cache": ["resolve", "run"],
                      "already": ["resolve"], "disabled": []}[reference_stage])
    assert thread._ref_config.source_path == str(
        output if reference_stage in ("process", "cache") else raw)


@pytest.mark.parametrize("stop_at", [2, 4])
def test_stop_during_preparation_does_not_start_dic_or_report_success(case, stop_at):
    state = case()
    state.stop_prepare_at = stop_at
    state.thread.run()
    assert state.errors == [] and state.done == [False]
    assert state.thread.results == [] and state.engines == []
    assert state.counts == [(1, 4)]
    assert state.progress[-1] == (25 if stop_at == 2 else 50)
    assert 100 not in state.progress


def test_stop_during_dic_retains_only_completed_results(case):
    state = case()
    state.stop_at = 2
    state.thread.run()
    assert state.errors == [] and state.done == [False]
    assert state.thread.results == state.products[1:2]
    assert state.thread.execution_meta["processed_frames"] == 1
    assert state.progress[-1] == 66 and 100 not in state.progress


def test_postprocessing_failure_never_emits_success_percent(case):
    state = case()
    state.repair_error = True
    state.thread.run()
    assert state.errors and state.done == []
    assert state.progress[-1] == 99 and 100 not in state.progress
    assert state.thread.results == []


@pytest.mark.parametrize("count,reported,exact,completed", [
    (1, 1, True, False), (3, 5, True, False), (3, 5, False, True),
])
def test_empty_target_and_estimated_counts_keep_completion_contract(
    case, count, reported, exact, completed,
):
    state = case(count=count, reported=reported, exact=exact, preparation=((0, 0),))
    state.thread.run()
    assert state.progress[:2] == [0, 50]
    assert state.progress == sorted(state.progress)
    if completed:
        assert state.done == [True] and state.errors == []
        assert state.progress[-1] == 100
        assert state.thread.execution_meta["processed_frames"] == 2
    else:
        assert state.errors and state.done == []
        assert state.thread.results == [] and 100 not in state.progress


@pytest.fixture
def started_window(main_window, monkeypatch):
    window = main_window
    loader = _Loader()
    monkeypatch.setattr(window, "_loader", loader)
    monkeypatch.setattr(AnalysisThread, "start", lambda _self: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)

    def start(gmc=True):
        params = DICParameters(global_motion_comp=gmc)
        monkeypatch.setattr(window, "_build_current_params", lambda: params)
        window._start_dic_analysis()
        assert isinstance(window._thread, AnalysisThread)
        return window, window._thread

    yield start
    window._thread = None
    window._analysis_in_progress = False
    window._busy.hide_busy()


def test_actual_gui_connections_share_preparation_percent_and_keep_real_frame_text(
    started_window,
):
    window, worker = started_window()
    for pct in (12, 25, 50, 66, 99):
        worker.progress.emit(pct)
        assert window._progress.value() == window._busy._bar.value() == pct
        current = 1 if pct <= 50 else 2
        worker.frame_count.emit(current, 4)
        assert window._progress.value() == window._busy._bar.value() == pct
        frame_text = tr("フレーム {current} / {total}").format(current=current, total=4)
        assert window._lbl_frame_count.text() == window._busy._sub_label.text() == frame_text
        worker.status.emit("preparation status")
        assert window._progress.value() == window._busy._bar.value() == pct
        assert window._busy._sub_label.text() == "preparation status"


def test_replaced_worker_cannot_change_percent_frame_text_or_status(started_window):
    window, current = started_window()
    old = AnalysisThread(_Loader(), DICParameters(global_motion_comp=True))
    old.progress.connect(window._on_analysis_progress)
    old.frame_count.connect(window._on_frame_count)
    old.status.connect(window._on_analysis_status)
    current.progress.emit(25)
    current.frame_count.emit(1, 4)
    before = (window._progress.value(), window._busy._bar.value(),
              window._lbl_frame_count.text(), window._busy._sub_label.text())
    old.progress.emit(90)
    old.frame_count.emit(9, 10)
    old.status.emit("old worker")
    assert (window._progress.value(), window._busy._bar.value(),
            window._lbl_frame_count.text(), window._busy._sub_label.text()) == before


@pytest.mark.parametrize("gmc", [False, True])
def test_cancelled_gui_preserves_only_gmc_display_progress(started_window, gmc):
    window, worker = started_window(gmc)
    worker.progress.emit(25)
    worker.analysis_done.emit(False)
    assert window._progress.value() == (25 if gmc else 0)


def test_gmc_off_keeps_overlay_driven_by_frame_count(started_window):
    window, worker = started_window(False)
    worker.progress.emit(75)
    assert window._progress.value() == 75 and window._busy._bar.value() == 0
    worker.frame_count.emit(1, 3)
    assert window._progress.value() == 75 and window._busy._bar.value() == 33


def test_preparation_progress_is_visible_at_820_by_620(
    readable_render_font, app, tmp_path, monkeypatch,
):
    # Register the real font before constructing widgets, so their initial
    # minimum-size hints use the same metrics as the rendered screen.
    window = module.MainWindow()
    try:
        monkeypatch.setattr(window, "_loader", _Loader())
        monkeypatch.setattr(AnalysisThread, "start", lambda _self: None)
        monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
        monkeypatch.setattr(window, "_build_current_params", lambda:
                            DICParameters(global_motion_comp=True))
        window._start_dic_analysis()
        worker = window._thread
        assert isinstance(worker, AnalysisThread)
        tabs = window._tabs_panel
        run_index = next(i for i in range(tabs.count())
                         if tabs.tabText(i) == tr("実行"))
        tabs.setCurrentIndex(run_index)
        with readable_render_font(window):
            window.resize(820, 620)
            window.show()
            app.processEvents()
            worker.frame_count.emit(1, 4)
            worker.progress.emit(25)
            app.processEvents()
            assert window.size().width() == 820 and window.size().height() == 620
            assert window._progress.value() == window._busy._bar.value() == 25
            assert window._busy._bar.isVisible() and window._progress.isVisible()
            assert window._busy._card.geometry().right() <= window._busy.width()
            assert window._busy._card.geometry().bottom() <= window._busy.height()
            assert window.grab().save(str(tmp_path / "single_gmc_progress_820x620.png"))
    finally:
        window._thread = None
        window._analysis_in_progress = False
        window._busy.hide_busy()
        window._shell_force_close = True
        assert window.close()
        window.deleteLater()
        app.processEvents()
