"""GMC preparation is visible without inventing completed DIC frames.

The runtime routes use small real image files but replace image
tracking and DIC with recorded values; no numerical solver is needed here.
"""
from __future__ import annotations

from pathlib import Path
import queue
import threading

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QTableWidgetItem

from src.core import dic_engine, global_motion_sequence, parallel_batch
from src.core.dic_engine import DICParameters, DICResult
from src.gui import batch_panel as bp
from src.i18n import tr


def _result(value):
    zeros = np.zeros((2, 2), dtype=np.float64)
    return DICResult(
        displacements=np.full((2, 2, 2), value, dtype=np.float64),
        correlation=np.full((2, 2), .875, dtype=np.float64),
        exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=zeros.copy(), grid_y=zeros.copy(),
    )


def _params(gmc=True):
    return DICParameters(
        subset_size=15, step_size=16, search_range=5, n_workers=1,
        global_motion_comp=gmc,
        extra={"gpu_execution": {"schema_version": 1, "mode": "cpu"}},
    )


def _budget():
    return {"cpu_budget": 1, "concurrent_jobs": 1, "frame_workers": 1,
            "subset_threads": 1, "memory_budget_bytes": 512 * 1024**2}


def _worker(tmp_path, gmc=True, counts=(3,)):
    jobs = [bp.BatchJob(
        tmp_path / f"source{index}", fps=20., start_frame=0,
        end_frame=count + 1, step=1, n_source_frames=count + 1,
    ) for index, count in enumerate(counts)]
    return bp.BatchAnalysisThread(
        jobs, _params(gmc), tmp_path / "out", export_strain=False,
        export_displacement=False, max_workers=1,
    )


@pytest.fixture
def recorded_routes(tmp_path, monkeypatch):
    source = tmp_path / "source0"
    source.mkdir()
    for index in range(4):
        assert cv2.imwrite(str(source / f"{index:03}.png"),
                           np.full((64, 64), index, dtype=np.uint8))
    transforms = [np.array([[1., 0., index * 7.], [0., 1., -index * 2.]])
                  for index in range(4)]
    state = {"prep_calls": [], "process": [], "closed": 0,
             "preparation_steps": [(1, 4), (2, 4), (4, 4)],
             "on_preparation": lambda _done: None,
             "on_frame": lambda _value: None, "transforms": transforms}

    def prepare(loader, reference, roi, mode, **kwargs):
        state["prep_calls"].append((loader, reference.copy(), roi, mode, kwargs))
        for done, total in state["preparation_steps"]:
            callback = kwargs.get("progress_cb")
            if callback is not None:
                callback(done, total)
            state["on_preparation"](done)
            if kwargs["is_cancelled"]():
                raise global_motion_sequence.GlobalMotionPreparationCancelled("stop")
        return transforms

    class Engine:
        def __init__(self, params):
            self.params = params

        def set_reference_image(self, image, roi=None):
            pass

        def process_frame(self, frame, **kwargs):
            value = int(frame.flat[0])
            state["process"].append((value, kwargs.get("global_motion_transform")))
            state["on_frame"](value)
            return _result(value)

        def close(self):
            state["closed"] += 1

    monkeypatch.setattr(global_motion_sequence, "prepare_global_motion", prepare)
    monkeypatch.setattr(dic_engine, "DICEngine", Engine)
    monkeypatch.setattr(bp, "DICEngine", Engine)
    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_k: _budget())
    return source, state


def _child(source, output, progress_queue, *, gmc=True, cancel_event=None):
    return bp._run_one_job_in_subprocess(
        {"path": str(source), "n_source_frames": 4, "start_frame": 0,
         "end_frame": 4, "step": 1, "fps": 20., "output_basename": "run"},
        bp._params_to_picklable_dict(_params(gmc)), str(output), None,
        False, False, None, 1, progress_queue=progress_queue,
        cancel_event=cancel_event, cpu_budget=_budget(),
    )


def _drain(q):
    values = []
    while not q.empty():
        values.append(q.get_nowait())
    return values


@pytest.mark.parametrize("gmc", [False, True])
def test_serial_routes_report_preparation_then_dic_without_changing_results(
    app, tmp_path, monkeypatch, recorded_routes, gmc,
):
    _source, state = recorded_routes
    worker = _worker(tmp_path, gmc)
    progress, saves, errors = [], [], []
    worker.job_progress.connect(lambda index, pct: progress.append((index, pct)))
    worker.job_error.connect(lambda index, message: errors.append((index, message)))
    original_save = bp.ProjectFile.save

    def save(*args, **kwargs):
        saves.append((list(progress), kwargs["results"]))
        return original_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker._run_serial()
    assert errors == []
    assert len(saves) == 1
    before_save, results = saves[0]
    expected = [12, 25, 50, 66, 82, 99] if gmc else [33, 66, 100]
    assert before_save == [(0, value) for value in expected]
    assert progress == [(0, value) for value in [*expected, 100]]
    assert worker._processed_frames_by_job == {0: 3}
    assert len(state["prep_calls"]) == int(gmc)
    assert [item[0] for item in state["process"]] == [1, 2, 3]
    assert state["closed"] == 1
    for index, result in enumerate(results, 1):
        assert result.displacements.tobytes() == _result(index).displacements.tobytes()
        assert result.correlation.tobytes() == _result(index).correlation.tobytes()
        if gmc:
            assert state["process"][index - 1][1] is state["transforms"][index]
        else:
            assert state["process"][index - 1][1] is None


@pytest.mark.parametrize("gmc", [False, True])
def test_child_four_tuple_preserves_real_counts_and_parent_uses_gmc_percentage_only(
    app, tmp_path, recorded_routes, gmc,
):
    source, state = recorded_routes
    q = queue.Queue()
    outcome = _child(source, tmp_path / "child", q, gmc=gmc)
    assert outcome["status"] == "ok", outcome["message"]
    events = _drain(q)
    expected = ([(0, 12, 0, 3), (0, 25, 0, 3), (0, 50, 0, 3),
                 (0, 66, 1, 3), (0, 82, 2, 3), (0, 99, 3, 3)] if gmc else
                [(0, 33, 1, 3), (0, 66, 2, 3), (0, 99, 3, 3)])
    assert events == expected
    assert [item[0] for item in state["process"]] == [1, 2, 3]
    worker = _worker(tmp_path, gmc)
    seen = []
    worker.job_progress.connect(lambda _index, pct: seen.append(pct))
    for event in events:
        q.put(event)
        worker._drain_progress(q)
        assert worker._processed_frames_by_job[0] == event[2]
    assert seen == ([12, 25, 50, 66, 82, 99] if gmc else [33, 66, 100])


def test_dense_preparation_reports_distinct_percentages_without_queue_flood(
    app, tmp_path, recorded_routes,
):
    source, state = recorded_routes
    state["preparation_steps"] = [(value, 1000) for value in range(1, 1001)]
    q = queue.Queue()
    outcome = _child(source, tmp_path / "dense", q)
    assert outcome["status"] == "ok", outcome["message"]
    events = _drain(q)
    prepass = [item for item in events if item[2] == 0]
    assert [item[1] for item in prepass] == list(range(51))
    assert len(events) == 54
    assert len(state["prep_calls"]) == 1
    assert [item[0] for item in state["process"]] == [1, 2, 3]


@pytest.mark.parametrize("route", ["serial", "child"])
@pytest.mark.parametrize("stage", ["preparation", "dic"])
def test_stop_keeps_actual_counts_and_publishes_no_project(
    app, tmp_path, recorded_routes, route, stage,
):
    source, state = recorded_routes
    worker = _worker(tmp_path)
    cancelled = threading.Event()
    q = queue.Queue()

    def stop():
        worker.stop()
        cancelled.set()

    state["on_preparation"] = lambda value: stop() if stage == "preparation" and value == 2 else None
    state["on_frame"] = lambda value: stop() if stage == "dic" and value == 2 else None
    progress = []
    worker.job_progress.connect(lambda _index, pct: progress.append(pct))
    expected_count = 0 if stage == "preparation" else 1
    if route == "serial":
        worker._run_serial()
        assert worker._terminal_cancelled
        assert worker._terminal_processed_frames == expected_count
    else:
        outcome = _child(source, tmp_path / "child_stop", q, cancel_event=cancelled)
        assert outcome["status"] == "cancelled", outcome["message"]
        assert outcome["n_frames"] == expected_count
        assert outcome["project_dir"] == ""
        worker._drain_progress(q)
    assert worker._processed_frames_by_job == {0: expected_count}
    assert progress == ([12, 25] if stage == "preparation" else [12, 25, 50, 66])
    assert not list(tmp_path.rglob("*.dicproj"))
    assert len(state["prep_calls"]) == 1
    assert [item[0] for item in state["process"]] == ([] if stage == "preparation" else [1, 2])


def test_queue_interleaving_and_delayed_updates_do_not_rewind_gmc_display(app, tmp_path):
    worker = _worker(tmp_path, counts=(3, 7))
    seen = []
    worker.job_progress.connect(lambda index, pct: seen.append((index, pct)))
    q = queue.Queue()
    for item in [(0, 25, 0, 3), (1, 40, 0, 7), (0, 66, 1, 3), (0, 12, 0, 3)]:
        q.put(item)
    worker._drain_progress(q)
    assert seen == [(0, 25), (1, 40), (0, 66), (0, 66)]
    assert worker._processed_frames_by_job == {0: 1, 1: 0}
    assert worker._expected_frames_by_job == {0: 3, 1: 7}
    worker._report_job_progress(0, 3, 3)  # normal successful terminal path
    q.put((0, 99, 3, 3))
    worker._drain_progress(q)
    assert seen[-2:] == [(0, 100), (0, 100)]


def test_legacy_two_tuple_and_gpu_retry_reset_keep_existing_contract(app, tmp_path):
    worker = _worker(tmp_path, gmc=False, counts=(100,))
    seen = []
    worker.job_progress.connect(lambda index, pct: seen.append((index, pct)))
    q = queue.Queue()
    q.put((0, 42))
    worker._drain_progress(q)
    assert seen == [(0, 42)]
    assert worker._processed_frames_by_job == {0: 0}
    worker._report_job_progress(0, 80, 100)
    worker._report_job_progress(0, 0, 100, reset_current_attempt=True)
    worker._report_job_progress(0, 5, 100)
    assert seen[-3:] == [(0, 80), (0, 0), (0, 5)]
    assert worker._processed_frames_by_job == {0: 5}
    assert worker._display_percent_by_job == {}


def test_successful_short_video_can_finish_without_forging_expected_frame_count(app, tmp_path):
    worker = _worker(tmp_path, counts=(100,))
    seen = []
    worker.job_progress.connect(lambda _index, pct: seen.append(pct))
    worker._report_job_progress(0, 50, 100, display_pct=74)
    # The parent's successful future carries actual decoded frames and an
    # explicit terminal percentage, rather than treating 50/100 as unfinished.
    worker._report_job_progress(0, 50, 100, display_pct=100)
    assert seen == [74, 100]
    assert worker._processed_frames_by_job == {0: 50}
    assert worker._expected_frames_by_job == {0: 100}


@pytest.mark.parametrize("start_at", [0, 1])
@pytest.mark.parametrize("parallel", [False, True])
def test_preparation_callback_does_not_change_transform_selection_or_result_order(
    app, tmp_path, monkeypatch, recorded_routes, start_at, parallel,
):
    source, state = recorded_routes
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: parallel)
    captured = []

    def chunks(ref, roi, params, frames, **kwargs):
        captured.append(kwargs["global_motion_transforms"])
        values = list(frames)
        yield 0, values, [_result(int(frame.flat[0])) for frame in values]

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", chunks)
    loader = bp.ImageLoader.from_folder(str(source))
    progress = []
    before = [item.tobytes() for item in state["transforms"]]
    try:
        values = list(loader.frames())
        results = list(bp._iter_cpu_batch_results(
            values[0], None, _params(), iter(values[start_at:]),
            expected=4-start_at, start_at=start_at, job_start=0, job_step=1,
            source=source, is_cancelled=lambda: False,
            budget={**_budget(), "frame_workers": 2}, loader=loader,
            preparation_progress_cb=lambda done, total: progress.append((done, total)),
        ))
    finally:
        loader.close()
    assert progress == [(1, 4), (2, 4), (4, 4)]
    assert len(state["prep_calls"]) == 1
    assert state["prep_calls"][0][4]["start_index"] == start_at
    assert [float(result.displacements[0, 0, 0]) for result in results] == list(range(start_at, 4))
    routed = captured[0] if parallel else [item[1] for item in state["process"]]
    assert len(routed) == 4-start_at
    for actual, original in zip(routed, state["transforms"][start_at:]):
        assert actual is original
    assert [item.tobytes() for item in state["transforms"]] == before


def _panel(tmp_path, counts=(3, 7), *, gmc=True):
    panel = bp.BatchAnalysisPanel(params_provider=lambda: _params(False))
    panel._gmc_progress = gmc  # captured run state differs from the current form
    panel._jobs = [bp.BatchJob(Path(f"job{index}.avi"), fps=20., start_frame=0,
                              end_frame=count+1, step=1, n_source_frames=count+1)
                   for index, count in enumerate(counts)]
    panel._row_map = list(range(len(counts)))
    panel._table.setRowCount(len(counts))
    for index in panel._row_map:
        panel._table.setItem(index, bp._COL_STATUS, QTableWidgetItem(tr("待機")))
    panel._frames_per_job = list(counts)
    panel._total_frames = sum(counts)
    panel._job_pct = {}
    panel._job_terminal_states = {}
    panel._is_parallel = False
    panel._edit_output.setText(str(tmp_path))
    return panel


def test_overall_gmc_progress_is_weighted_but_does_not_claim_prepared_frames_as_dic(app, tmp_path):
    panel = _panel(tmp_path)
    try:
        panel._on_job_progress(0, 50)
        assert panel._progress.value() == 15  # 3 of 10 weighted frames at half progress
        panel._on_job_progress(1, 50)
        assert panel._progress.value() == 50
        assert panel._progress.format() == tr("全体 {pct}% — DIC {done}/{total} フレーム").format(pct=50, done=0, total=10)
        panel._on_job_progress(0, 25)
        assert panel._progress.value() == 50
    finally:
        panel.close()


@pytest.mark.parametrize("gmc", [False, True])
def test_cancelled_terminal_preserves_display_only_for_gmc_and_reports_real_counts(
    app, tmp_path, monkeypatch, gmc,
):
    messages = []
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_args: messages.append(_args[-1]))
    panel = _panel(tmp_path, gmc=gmc)
    panel._job_pct = {0: 100, 1: 25}
    panel._job_terminal_states = {0: "finished"}
    panel._update_overall_progress()
    try:
        panel._on_all_finished(
            1, 2, cancelled=True, processed_frames=3, total_frames=10,
            processed_by_job={0: 3, 1: 0}, expected_by_job={0: 3, 1: 7},
            display_by_job={0: 100, 1: 50},
        )
        assert panel._progress.value() == (65 if gmc else 30)
        assert panel._job_pct == ({0: 100, 1: 50} if gmc else {0: 100, 1: 0})
        assert panel._table.item(1, bp._COL_STATUS).text() == tr("停止")
        assert "3 / 10" in messages[0]
        if gmc:
            assert panel._progress.format() == tr("全体 {pct}% — DIC {done}/{total} フレーム").format(pct=65, done=3, total=10)
        else:
            assert "3/10" in panel._progress.format().replace(" ", "")
    finally:
        panel.close()


def test_zero_target_stopped_and_unstarted_jobs_do_not_become_complete(app, tmp_path, monkeypatch):
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_args: None)
    panel = _panel(tmp_path, counts=(0, 0))
    panel._job_pct = {0: 25}
    panel._completed_count = 1  # a stopped row already delivered its terminal signal
    try:
        panel._on_all_finished(
            0, 2, cancelled=True, processed_frames=0, total_frames=0,
            processed_by_job={0: 0, 1: 0}, expected_by_job={0: 0, 1: 0},
            display_by_job={0: 25},
        )
        assert panel._job_pct == {0: 25, 1: 0}
        assert panel._progress.value() == 12
        assert panel._job_terminal_states == {0: "stopped", 1: "stopped"}
    finally:
        panel.close()


def test_worker_release_transports_last_phase_progress_before_rejecting_late_signals(
    app, tmp_path, monkeypatch,
):
    messages = []
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_args: messages.append(_args[-1]))
    panel = _panel(tmp_path, counts=(3,))
    worker = _worker(tmp_path)
    panel._thread = worker
    panel._thread_terminal_summary = None
    worker._report_job_progress(0, 0, 3, display_pct=40)
    worker._stop = True
    worker._emit_all_finished(0, 1)
    try:
        assert panel._finalize_thread(worker)
        assert panel._thread is None
        assert panel._progress.value() == 40
        assert panel._job_pct == {0: 40}
        assert "0 / 3" in messages[0]
        worker.job_progress.connect(panel._on_job_progress)
        worker.job_progress.emit(0, 10)
        assert panel._progress.value() == 40
    finally:
        panel._thread = None
        panel.close()


def test_successful_job_terminal_reaches_one_hundred(app, tmp_path):
    panel = _panel(tmp_path, counts=(3,))
    try:
        panel._on_job_progress(0, 99)
        assert panel._progress.value() == 99
        panel._on_job_finished(0, str(tmp_path / "saved.dicproj"))
        assert panel._job_pct == {0: 100}
        assert panel._progress.value() == 100
        assert panel._job_terminal_states == {0: "finished"}
    finally:
        panel.close()


@pytest.mark.parametrize("gmc", [False, True])
@pytest.mark.parametrize("state", ["running", "stopped", "finished"])
def test_overall_text_keeps_real_frame_counts_through_all_three_states(
        app, tmp_path, monkeypatch, gmc, state):
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_a, **_k: None)
    panel = _panel(tmp_path, gmc=gmc)
    worker = _worker(tmp_path, gmc, counts=(3, 7))
    panel._thread = worker
    panel._thread_terminal_summary = None
    worker.job_progress.connect(panel._on_job_progress)
    try:
        # GMC preparation contributes to %, but never to DIC's done count.
        worker._report_job_progress(0, 3, 3, display_pct=100 if gmc else None)
        worker._report_job_progress(1, 0, 7, display_pct=50 if gmc else None)
        if state == "finished":
            worker._report_job_progress(1, 7, 7, display_pct=100 if gmc else None)
        if state != "running":
            worker._stop = state == "stopped"
            worker._emit_all_finished(1 if worker._stop else 2, 2)
            assert panel._finalize_thread(worker)
            assert panel._thread is None
        done = 10 if state == "finished" else 3
        percent = 100 if state == "finished" else (65 if gmc else 30)
        expected = (f"全体 {percent}% — DIC {done}/10 フレーム" if gmc
                    else f"全体 {percent}% — {done}/10 フレーム")
        assert panel._progress.value() == percent
        assert panel._progress.format() == expected
        assert worker._processed_frames_by_job == {0: 3, 1: 7 if state == "finished" else 0}
    finally:
        panel._thread = None
        panel.close()
        worker.deleteLater()
        panel.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("state", ["stopped", "finished"])
def test_gmc_terminal_text_uses_captured_actual_counts_after_owner_release(
        app, tmp_path, monkeypatch, state):
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_a, **_k: None)
    panel = _panel(tmp_path, counts=(10,), gmc=True)
    worker = _worker(tmp_path, True, counts=(10,))
    panel._thread = worker
    panel._thread_terminal_summary = None
    # The actual decoded range is shorter than the initial estimate.
    worker._report_job_progress(0, 2, 4, display_pct=75)
    panel._job_pct = {0: 75}
    worker._stop = state == "stopped"
    worker._emit_all_finished(0, 1)
    try:
        assert panel._finalize_thread(worker)
        assert panel._thread is None
        expected_pct = 75 if worker._stop else 100
        assert panel._progress.value() == expected_pct
        assert panel._progress.format() == f"全体 {expected_pct}% — DIC 2/4 フレーム"
    finally:
        panel._thread = None
        panel.close()
        worker.deleteLater()
        panel.deleteLater()
        app.processEvents()


def test_gmc_live_counts_use_updated_worker_denominator_without_changing_phase_percent(app, tmp_path):
    panel = _panel(tmp_path, counts=(10,), gmc=True)
    worker = _worker(tmp_path, True, counts=(10,))
    panel._thread = worker
    panel._thread_terminal_summary = None
    worker.job_progress.connect(panel._on_job_progress)
    try:
        worker._report_job_progress(0, 2, 4, display_pct=75)
        assert panel._progress.value() == 75
        assert panel._progress.format() == "全体 75% — DIC 2/4 フレーム"
        # A discarded attempt can reset actual counts while phase % stays monotonic.
        worker._report_job_progress(0, 0, 4, reset_current_attempt=True, display_pct=50)
        assert panel._progress.value() == 75
        assert panel._progress.format() == "全体 75% — DIC 0/4 フレーム"
    finally:
        panel._thread = None
        panel.close()
        worker.deleteLater()
        panel.deleteLater()
        app.processEvents()



def _fx00_gpu_entry_case(app, tmp_path, monkeypatch, recorded_routes, *,
                         route, custom, reference_mode, gmc=True, cancel=False, retry=False):
    from src.core import gpu_execution
    from src.core.global_motion import GlobalMotionEstimate
    from src.core.reference_builder import ReferenceFrameConfig
    from src.gui import app_window as aw

    source, state = recorded_routes
    for index in range(4, 7):
        assert cv2.imwrite(str(source / f"{index:03}.png"),
                           np.full((64, 64), index, dtype=np.uint8))
    if reference_mode != "fixed":
        state["transforms"][:] = [GlobalMotionEstimate(value, accepted=index != 2)
                                  for index, value in enumerate(state["transforms"])]
    params = _params(gmc)
    requested_mode = "auto" if retry else "required"
    params.extra = {"gpu_execution": {"schema_version": 1, "mode": requested_mode}}
    params.adaptive_reference = reference_mode == "adaptive"
    params.update_reference = reference_mode == "sequential"
    config = ReferenceFrameConfig(enabled=True, n_frames=1) if custom else None
    start_at = 0 if custom else 1
    events, executions, errors, terminals = [], [], [], []
    retry_routes = []

    def retry_chunks(_reference, _roi, _params, frames, **kwargs):
        selected = list(frames)
        retry_routes.append((selected, kwargs.get("global_motion_transforms")))
        yield 0, selected, [_result(int(frame.flat[0])) for frame in selected]

    def plan(_params, _reference, _roi, count, **_kwargs):
        return gpu_execution.GPUExecutionPlan(
            requested_mode=requested_mode, backend="gpu", reason="stub GPU",
            reason_code="gpu_preflight_ready", frame_count=count,
            fused_threads=512, runtime_python="stub-python",
        )

    def execute(_params, _reference, _roi, frames_factory, count, **kwargs):
        call = {"prepared": kwargs.get("prepared_global_motion"),
                "progress_before_dic": list(events), "frames": [], "dic_progress": []}
        executions.append(call)
        callback = kwargs["progress_cb"]
        callback(0, count)
        call["dic_progress"].append(events[-1])
        results = []
        for done, frame in enumerate(frames_factory(), 1):
            value = int(frame.flat[0])
            call["frames"].append(value)
            results.append(_result(value))
            callback(done, count)
            call["dic_progress"].append(events[-1])
        if retry:
            assert callable(kwargs.get("cpu_retry_runner"))
            event_start = len(events)
            results = list(kwargs["cpu_retry_runner"]())
            call["dic_progress"].extend(events[event_start:])
        return gpu_execution.GPUExecutionOutcome(results, {
            "actual_backend": "cpu" if retry else "gpu", "cpu_fallback": retry,
            "processed_frames": len(results), "completed": True,
        })

    monkeypatch.setattr(gpu_execution, "plan_gpu_execution", plan)
    monkeypatch.setattr(gpu_execution, "execute_frame_sequence", execute)
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: retry)
    if retry:
        monkeypatch.setattr(parallel_batch, "iter_chunk_results", retry_chunks)
        monkeypatch.setattr(bp, "_batch_cpu_budget",
                            lambda *_a, **_k: {**_budget(), "frame_workers": 2})
    if route == "single":
        loader = bp.ImageLoader.from_folder(str(source), start=0, end=7, step=2)
        worker = aw.AnalysisThread(loader, params, ref_config=config)
        worker.progress.connect(events.append)
        worker.error.connect(errors.append)
        worker.analysis_done.connect(terminals.append)
        run = worker.run
    else:
        loader = None
        job = bp.BatchJob(source, fps=20., start_frame=0, end_frame=7, step=2,
                          n_source_frames=7)
        worker = bp.BatchAnalysisThread([job], params, tmp_path / "gpu_out",
            export_strain=False, export_displacement=False, ref_config=config,
            max_workers=1)
        worker.job_progress.connect(lambda _index, pct: events.append(pct))
        worker.job_error.connect(lambda _index, message: errors.append(message))
        run = worker._run_serial
    if cancel:
        state["on_preparation"] = lambda done: worker.stop() if done == 2 else None
    try:
        run()
        assert len(state["prep_calls"]) == int(gmc), "GPU entry skipped dense GMC preparation"
        expected_errors = [tr("停止されました")] if cancel and route == "batch" else []
        assert errors == expected_errors
        if cancel:
            assert executions == []
            assert state["process"] == []
            assert not list(tmp_path.rglob("*.dicproj"))
            if route == "single":
                assert terminals == [False]
                assert worker._all_results == []
            else:
                assert worker._terminal_cancelled
                assert worker._processed_frames_by_job == {0: 0}
            assert events and max(events) <= 50
            return
        assert len(executions) == 1
        call = executions[0]
        assert call["frames"] == [0, 2, 4, 6][start_at:]
        if gmc:
            prep_loader, _, _, _, options = state["prep_calls"][0]
            assert prep_loader.step == 2
            assert options["start_index"] == start_at
            assert options.get("include_status", False) is (reference_mode != "fixed")
            expected_motion = state["transforms"][start_at:]
            assert len(call["prepared"]) == len(expected_motion)
            for actual, expected in zip(call["prepared"], expected_motion):
                assert actual is expected
            assert call["progress_before_dic"]
            assert all(0 <= value <= 50 for value in call["progress_before_dic"])
            assert call["progress_before_dic"][-1] == 50
            assert all(50 <= value <= 100 for value in call["dic_progress"])
            assert call["dic_progress"][0] == 50
        else:
            assert call["prepared"] is None
            assert call["progress_before_dic"] == []
        if retry:
            assert len(retry_routes) == 1
            retry_frames, retry_motion = retry_routes[0]
            assert [int(frame.flat[0]) for frame in retry_frames] == call["frames"]
            assert len(retry_motion) == len(call["prepared"])
            for actual, prepared in zip(retry_motion, call["prepared"]):
                assert actual is prepared
        assert events[-1] == 100
        if route == "single":
            assert terminals == [True]
            assert worker.results_first_rel_idx == start_at
        else:
            assert worker._processed_frames_by_job == {0: 4 - start_at}
    finally:
        if loader is not None:
            loader.close()
        worker.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("route", ["single", "batch"])
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("reference_mode", ["fixed", "adaptive", "sequential"])
def test_fx00_gpu_entries_prepare_strided_motion_before_dic_and_preserve_status(
    app, tmp_path, monkeypatch, recorded_routes, route, custom, reference_mode,
):
    _fx00_gpu_entry_case(app, tmp_path, monkeypatch, recorded_routes,
        route=route, custom=custom, reference_mode=reference_mode)


@pytest.mark.parametrize("route", ["single", "batch"])
@pytest.mark.parametrize("custom", [False, True])
def test_fx00_gpu_entries_without_gmc_preserve_frame_order_and_skip_preparation(
    app, tmp_path, monkeypatch, recorded_routes, route, custom,
):
    _fx00_gpu_entry_case(app, tmp_path, monkeypatch, recorded_routes,
        route=route, custom=custom, reference_mode="fixed", gmc=False)


@pytest.mark.parametrize("route", ["single", "batch"])
def test_fx00_cancel_in_gpu_preparation_publishes_no_dic_results(
    app, tmp_path, monkeypatch, recorded_routes, route,
):
    _fx00_gpu_entry_case(app, tmp_path, monkeypatch, recorded_routes,
        route=route, custom=False, reference_mode="adaptive", cancel=True)



@pytest.mark.parametrize("route", ["single", "batch"])
@pytest.mark.parametrize("custom", [False, True])
def test_fx00_gpu_entries_reuse_prepared_column_for_dedicated_cpu_retry(
    app, tmp_path, monkeypatch, recorded_routes, route, custom,
):
    _fx00_gpu_entry_case(app, tmp_path, monkeypatch, recorded_routes,
        route=route, custom=custom, reference_mode="fixed", retry=True)



@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("done,total,success", [
    (2, 4, 0),       # Failed after some DIC frames, shorter than initial estimate.
    (4, 4, 1),       # All decoded frames completed, initial estimate was ten.
    (0, 4, 0),       # Failure before the first completed frame.
    (0, 0, 0),       # An explicit empty target must not reuse the estimate.
])
def test_gmc_off_terminal_uses_released_worker_counts(
        app, tmp_path, monkeypatch, language, done, total, success):
    from src import i18n

    monkeypatch.setattr(i18n, "_LANG", language)
    messages = []
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_a: messages.append(_a[-1]))
    panel = _panel(tmp_path, counts=(10,), gmc=False)
    worker = _worker(tmp_path, False, counts=(10,))
    panel._thread = worker
    panel._thread_terminal_summary = None
    worker._report_job_progress(0, done, total)
    worker._emit_all_finished(success, 1)
    try:
        assert panel._finalize_thread(worker)
        assert panel._thread is None
        assert panel._progress.value() == 100
        assert panel._progress.format() == tr(
            "全体 {pct}% — {done}/{total} フレーム"
        ).format(pct=100, done=done, total=total)
        assert panel._lbl_status.text() == tr(
            "完了: {n_success}/{n_total} 件成功"
        ).format(n_success=success, n_total=1)
        assert worker._terminal_processed_frames == done
        assert worker._terminal_expected_frames == total
        assert len(messages) == 1
    finally:
        panel._thread = None
        panel.close()
        worker.deleteLater()
        panel.deleteLater()
        app.processEvents()
