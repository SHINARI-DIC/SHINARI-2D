"""Reference tracking keeps its numerical work and bounded CPU scheduling in Batch."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
import queue
import threading

import cv2
import numpy as np
import pytest

from src.core import dic_engine
from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader
from src.gui import batch_panel as bp


def _budget(threads=4):
    return {"cpu_budget": 8, "concurrent_jobs": 2, "frame_workers": 3,
            "subset_threads": threads, "memory_budget_bytes": 256 * 1024**2}


def _equal_fields(actual, expected):
    assert vars(actual).keys() == vars(expected).keys()
    for name, value in vars(actual).items():
        np.testing.assert_equal(value, getattr(expected, name), err_msg=name)


@pytest.mark.parametrize("reference,method", [
    ("sequential", "icgn"), ("adaptive", "parabola"), ("adaptive", "gaussian"),
])
@pytest.mark.parametrize("gmc", [False, True])
def test_reference_batch_threads_preserve_all_results_and_frame_order(
    monkeypatch, tmp_path, reference, method, gmc,
):
    """81 points exercise the threaded path, including the GMC preparation route."""
    from src.core.global_motion_sequence import prepare_global_motion

    cv2.setNumThreads(1)
    rng = np.random.default_rng(202610211)
    ref = cv2.GaussianBlur(rng.integers(20, 235, (200, 200), np.uint8), (5, 5), .7)
    frames = [cv2.warpAffine(ref, np.float64([[1, 0, dx], [0, 1, dy]]),
                            (200, 200), flags=cv2.INTER_CUBIC)
              for dx, dy in ((.18, .07), (.41, .16), (.68, .28))]
    source = tmp_path / "frames"
    source.mkdir()
    for index, frame in enumerate([ref, *frames]):
        assert cv2.imwrite(str(source / f"{index:03}.png"), frame)
    params = DICParameters(
        subset_size=21, step_size=12, search_range=8, n_workers=4,
        update_reference=reference == "sequential",
        adaptive_reference=reference == "adaptive",
        subpixel_method=method, global_motion_comp=gmc,
    )
    roi = (40, 40, 120, 120)
    loader = ImageLoader.from_folder(str(source))
    direct = DICEngine(replace(params, n_workers=1))
    plans = []
    try:
        transforms = (prepare_global_motion(
            loader, ref, roi, "legacy_uint8", params=params,
            start_index=1, include_status=True,
        )[1:] if gmc else None)
        direct.set_reference_image(ref, roi)
        expected = [direct.process_frame(frame, **(
            {"global_motion_transform": transforms[index]}
            if transforms is not None else {}))
            for index, frame in enumerate(frames)]
        batch = list(bp._iter_cpu_batch_results(
            ref, roi, params, iter(frames), expected=len(frames), start_at=1,
            job_start=0, job_step=1, source=source, is_cancelled=lambda: False,
            budget=_budget(), loader=loader, plan_cb=plans.append,
        ))
        assert plans[0]["subset_threads"] == 4
        assert plans[0]["reduction_reason"] == "reference_dependency"
        assert len(batch) == len(expected) == 3
        for actual, one in zip(batch, expected):
            assert actual.correlation.size >= 54
            _equal_fields(actual, one)
        assert np.nanmedian(batch[-1].u) > np.nanmedian(batch[0].u) + .3
    finally:
        direct.close()
        loader.close()


@pytest.mark.parametrize("requested,ceiling", [(0, 2), (0, 32), (1, 4), (3, 8), (9, 4)])
def test_batch_preserves_worker_request_and_passes_the_job_limits(
    monkeypatch, requested, ceiling,
):
    monkeypatch.setattr(dic_engine, "_auto_n_workers", lambda: 6)
    params = DICParameters(update_reference=True, subpixel_method="icgn", n_workers=requested)
    observed, plans = [], []

    class Engine:
        def __init__(self, supplied):
            observed.append(supplied.n_workers)
        def set_cpu_execution_context(self, **context):
            observed.append(context)
        def set_reference_image(self, *_a, **_kw):
            pass
        def process_frame(self, frame):
            return frame
        def close(self):
            observed.append("closed")

    frame = np.zeros((64, 64), np.uint8)
    actual = list(bp._iter_cpu_batch_results(
        frame, None, params, [frame], expected=1, start_at=1,
        job_start=0, job_step=1, source=Path("input"),
        is_cancelled=lambda: False, budget=_budget(ceiling),
        engine_factory=Engine, plan_cb=plans.append,
    ))
    expected = dic_engine.resolve_subset_workers(params, worker_limit=ceiling)
    # Point processes use the child budget (3), independently of the legacy
    # thread ceiling, which is deliberately different in every case above.
    assert observed == [requested, {
        "frame_count": 1, "worker_limit": 3,
        "memory_budget_bytes": _budget(ceiling)["memory_budget_bytes"],
    }, "closed"]
    assert plans[0]["subset_threads"] == expected
    assert len(actual) == 1
    assert 1 <= expected <= ceiling
    if requested > 0:
        assert expected <= requested


@pytest.mark.parametrize("requested", [0, 1, 3, 9])
def test_outer_job_transport_preserves_the_subset_thread_request(
    app, monkeypatch, tmp_path, requested,
):
    """Each child resolves its budget; submission must not increase a user limit."""
    payloads = []

    class Manager:
        def Queue(self):
            return queue.Queue()
        def Event(self):
            return threading.Event()
        def shutdown(self):
            pass

    class Executor:
        def __init__(self, max_workers):
            assert max_workers == 2
        def submit(self, _fn, _job, params, *_a, **kwargs):
            payloads.append((params, kwargs["cpu_budget"]))
            future = Future()
            future.set_result({"status": "ok", "project_dir": "saved.dicproj",
                               "n_frames": 3, "expected_frames": 3})
            return future
        def shutdown(self, **_kwargs):
            pass

    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_kw: _budget())
    monkeypatch.setattr(bp.multiprocessing, "Manager", Manager)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", Executor)
    params = DICParameters(update_reference=True, subpixel_method="icgn", n_workers=requested)
    jobs = [bp.BatchJob(tmp_path / f"input-{i}.avi", fps=20., start_frame=0,
                       end_frame=4, step=1, n_source_frames=4) for i in range(2)]
    worker = bp.BatchAnalysisThread(jobs, params, tmp_path / "out", max_workers=2)
    worker._run_parallel()
    assert worker._terminal_summary == (2, 2)
    assert len(payloads) == 2
    for payload, budget in payloads:
        assert payload["n_workers"] == requested
        assert payload["update_reference"] is True
        assert budget["subset_threads"] == 4


def test_batch_active_signal_tracks_only_the_owned_generation(
    app, tmp_path, monkeypatch,
):
    events = []

    class HeldThread(bp.BatchAnalysisThread):
        def start(self):
            events.append(("start", panel.is_running()))

    monkeypatch.setattr(bp, "BatchAnalysisThread", HeldThread)
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_a, **_kw: None)
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters)
    panel.execution_active_changed.connect(
        lambda active: events.append((active, panel.is_running())))
    job = bp.BatchJob(tmp_path / "input.avi", fps=20., start_frame=0,
                      end_frame=4, step=1, n_source_frames=4)
    panel._jobs = [job]
    panel._append_row(job)
    panel._edit_output.setText(str(tmp_path / "out"))
    panel._edit_csv.clear()
    try:
        panel._toggle_batch()
        current = panel._thread
        assert events == [(True, True), ("start", True)]
        old = HeldThread([], DICParameters(), tmp_path / "old")
        assert panel._finalize_thread(old) is False
        assert events == [(True, True), ("start", True)]
        panel._record_thread_all_finished(current, 1, 1)
        assert panel._finalize_thread(current) is True
        assert events[-1] == (False, False)
        assert panel._finalize_thread(current) is False
        assert events.count((False, False)) == 1
    finally:
        panel._thread = None
        panel.close()


def test_refused_batch_does_not_suspend_background_work(app, monkeypatch):
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters, busy_provider=lambda: True)
    monkeypatch.setattr(bp.QMessageBox, "information", lambda *_a, **_kw: None)
    events = []
    panel.execution_active_changed.connect(events.append)
    try:
        panel._toggle_batch()
        assert panel._thread is None
        assert events == []
    finally:
        panel.close()


def test_failed_batch_thread_start_releases_the_background_work_pause(
    app, tmp_path, monkeypatch,
):
    class FailedThread(bp.BatchAnalysisThread):
        def start(self):
            raise RuntimeError("injected start failure")

    monkeypatch.setattr(bp, "BatchAnalysisThread", FailedThread)
    monkeypatch.setattr(bp.QMessageBox, "warning", lambda *_a, **_kw: None)
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters)
    events = []
    panel.execution_active_changed.connect(events.append)
    job = bp.BatchJob(tmp_path / "input.avi", fps=20., start_frame=0,
                      end_frame=4, step=1, n_source_frames=4)
    panel._jobs = [job]
    panel._append_row(job)
    panel._edit_output.setText(str(tmp_path / "out"))
    panel._edit_csv.clear()
    try:
        panel._toggle_batch()
        assert panel._thread is None
        assert events == [True, False]
        assert panel._btn_run.text() == "一括解析開始"
        assert panel._path_grp.isEnabled()
    finally:
        panel.close()
