"""CPU point scheduling through GUI and batch owners, without spawning workers.

Numerical/spawn coverage belongs to the core executor tests. These probes use
the real entry, result collection and project writer with a small fake engine
so they can assert the request, budgets and final execution provenance.
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import gpu_execution as ge, hardware
from src.core.dic_engine import DICEngine, DICParameters, DICResult
from src.core.io_handler import ImageLoader, ProjectFile
from src.gui import app_window as aw, batch_panel as bp


def _result(value):
    field = np.zeros((2, 2), dtype=np.float32)
    return DICResult(
        displacements=np.full((2, 2, 2), value, dtype=np.float32),
        correlation=np.ones_like(field), exx=field.copy(), eyy=field.copy(),
        exy=field.copy(), grid_x=field.copy(), grid_y=field.copy(),
    )


def _params(reference, requested=0, mode="cpu"):
    return DICParameters(
        subset_size=15, step_size=8, search_range=6, subpixel_method="icgn",
        update_reference=reference == "sequential",
        fixed_reference_carryover=reference == "carryover", n_workers=requested,
        extra={"gpu_execution": {"schema_version": 1, "mode": mode,
                                  "auto_min_point_frames": 0}},
    )


def _source(tmp_path):
    source = tmp_path / "frames"
    source.mkdir()
    rng = np.random.default_rng(20261026)
    reference = rng.integers(0, 256, (64, 72), dtype=np.uint8)
    for index in range(4):
        assert cv2.imwrite(str(source / f"{index:03}.png"), np.roll(reference, index, axis=1))
    return source


def _install_engine(monkeypatch, *, fallback=True):
    created = []

    class Engine:
        def __init__(self, params):
            self.params = params
            self.context = None
            self.count = 0
            self.closed = False
            self.execution_record = {}
            created.append(self)

        def set_cpu_execution_context(self, **context):
            self.context = context
            self.execution_record = {"cpu_point_parallel": {
                "mode": "process", "planned_workers": 4,
                "actual_mode": "processes", "actual_workers": 4,
                "requested_workers": self.params.n_workers,
                "reduction_reason": "none",
            }}

        def set_reference_image(self, *_args, **_kwargs):
            pass

        def set_cancellation_check(self, check):
            self.cancel = check

        def process_frame(self, frame, **_kwargs):
            self.count += 1
            # A plan can change during execution; save the final plan rather
            # than the optimistic startup record.
            if self.context is not None:
                record = self.execution_record["cpu_point_parallel"]
                record["processed_frames"] = self.count
                if fallback:
                    record.update(
                        mode="thread", planned_workers=2,
                        actual_mode="threads", actual_workers=2,
                        reduction_reason="startup_failed",
                    )
            return _result(self.count)

        def close(self):
            self.closed = True
            if self.execution_record:
                self.execution_record["cpu_point_parallel"]["closed"] = True

    monkeypatch.setattr(aw, "DICEngine", Engine)
    monkeypatch.setattr(bp, "DICEngine", Engine)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(hardware, "detect_cached", lambda: SimpleNamespace(
        frame_process_workers=lambda: 8, subset_thread_workers=lambda: 6))
    return created, Engine


@pytest.mark.parametrize("reference", ["carryover", "sequential"])
@pytest.mark.parametrize("requested", [0, 1, 9])
def test_single_and_one_batch_job_share_context_and_save_final_cpu_record(
        app, tmp_path, monkeypatch, reference, requested):
    source = _source(tmp_path)
    created, _ = _install_engine(monkeypatch)
    params = _params(reference, requested)
    loader = ImageLoader.from_folder(str(source))
    single = aw.AnalysisThread(loader, params)
    errors, completed, completed_records = [], [], []
    single.error.connect(errors.append)
    single.analysis_done.connect(completed.append)
    single.analysis_done.connect(lambda _ok: completed_records.append(
        dict(single.execution_meta.get("cpu_point_parallel", {}))))
    try:
        single.run()
    finally:
        loader.close()
    assert errors == [] and completed == [True]
    assert len(single.results) == 3
    single_engine = created[-1]

    saved = []
    original_save = ProjectFile.save

    def save(*args, **kwargs):
        saved.append(kwargs["preset"]["gpu_execution_meta"])
        return original_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker = bp.BatchAnalysisThread(
        [bp.BatchJob(source, fps=20., start_frame=0, end_frame=4, step=1, n_source_frames=4)],
        _params(reference, requested), tmp_path / "out",
        export_strain=False, export_displacement=False,
    )
    worker.job_error.connect(lambda _index, message: errors.append(message))
    worker._run_serial()
    assert errors == [] and len(saved) == 1
    batch_engine = created[-1]
    expected_context = {"frame_count": 3, "worker_limit": 8,
                        "memory_budget_bytes": int(8 * 1024**3 * .70)}
    assert single_engine.context == batch_engine.context == expected_context
    assert single_engine.params.n_workers == batch_engine.params.n_workers == requested
    assert single_engine.closed and batch_engine.closed
    assert completed_records[0]["closed"] is True
    for meta in (single.execution_meta, saved[0]):
        assert meta["actual_backend"] == "cpu"
        assert meta["provider_record"] == {}
        record = meta["cpu_point_parallel"]
        assert record["closed"] is True
        assert record["requested_workers"] == requested
        assert record["mode"] == "thread" and record["processed_frames"] == 3
        assert record["reduction_reason"] == "startup_failed"
    assert saved[0]["cpu_point_parallel"] == saved[0]["cpu_frame_parallel"]["cpu_point_parallel"]
    assert saved[0]["cpu_frame_parallel"]["subset_threads"] == 2
    # Captured project metadata must be detached from later engine updates.
    batch_engine.execution_record["cpu_point_parallel"]["processed_frames"] = 99
    assert saved[0]["cpu_point_parallel"]["processed_frames"] == 3


@pytest.mark.parametrize("reference", ["carryover", "sequential"])
def test_each_outer_job_keeps_auto_request_and_uses_its_own_budget(
        app, tmp_path, monkeypatch, reference):
    created, Engine = _install_engine(monkeypatch, fallback=False)
    frame = np.zeros((64, 72), np.uint8)
    plans = []
    budget = {"cpu_budget": 8, "concurrent_jobs": 2, "frame_workers": 3,
              "subset_threads": 4, "memory_budget_bytes": 2 * 1024**3}
    params = _params(reference)
    for job in range(2):
        results = list(bp._iter_cpu_batch_results(
            frame, None, params, [frame, frame], expected=2, start_at=1,
            job_start=0, job_step=1, source=tmp_path / f"job{job}",
            is_cancelled=lambda: False, budget=budget,
            plan_cb=plans.append, engine_factory=Engine,
        ))
        assert len(results) == 2
        assert created[-1].params.n_workers == 0
        assert created[-1].context == {"frame_count": 2, "worker_limit": 3,
                                      "memory_budget_bytes": 2 * 1024**3}
        assert created[-1].closed
    assert plans[-1]["cpu_point_parallel"]["processed_frames"] == 2
    assert plans[-1]["cpu_point_parallel"]["actual_mode"] == "processes"
    assert plans[-1]["subset_threads"] == 0
    assert params.n_workers == 0


@pytest.mark.parametrize("reference", ["carryover", "sequential"])
def test_real_engine_short_sequence_keeps_the_batch_thread_ceiling(
        tmp_path, monkeypatch, reference):
    """An opted-in small job stays on threads, with the runtime cap intact."""
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(hardware, "detect_cached", lambda: SimpleNamespace(
        frame_process_workers=lambda: 8, subset_thread_workers=lambda: 6))
    rng = np.random.default_rng(20261026)
    image = rng.integers(0, 256, (80, 88), dtype=np.uint8)
    frames = [np.roll(image, index, axis=1) for index in (1, 2, 3)]
    params = _params(reference, requested=9)
    plans, engines = [], []

    def engine_factory(supplied):
        engine = DICEngine(supplied)
        engines.append(engine)
        return engine

    results = list(bp._iter_cpu_batch_results(
        image, None, params, frames, expected=3, start_at=1,
        job_start=0, job_step=1, source=tmp_path / "input",
        is_cancelled=lambda: False,
        budget={"frame_workers": 2, "subset_threads": 2,
                "memory_budget_bytes": 2 * 1024**3},
        plan_cb=plans.append, engine_factory=engine_factory,
    ))
    assert len(results) == 3
    assert engines[0].params.n_workers == 9
    point_plan = plans[-1]["cpu_point_parallel"]
    assert point_plan["actual_mode"] == "threads"
    assert point_plan["actual_workers"] == 2
    assert point_plan["worker_limit"] == 2
    assert point_plan["reason"] == "short_sequence"
    assert engines[0]._backend._pool is None


def test_single_point_cancellation_keeps_only_completed_frames_without_error(
        app, tmp_path, monkeypatch):
    from src.core.cpu_point_execution import CPUPointCancelled

    source = _source(tmp_path)
    created, Engine = _install_engine(monkeypatch)
    loader = ImageLoader.from_folder(str(source))
    worker = aw.AnalysisThread(loader, _params("carryover"))
    worker._frame_ready_min_ms = 10 ** 9
    worker._frame_count_min_ms = 10 ** 9
    original_process = Engine.process_frame
    processed_inputs, shown, counts = [], [], []

    def process(engine, frame, **kwargs):
        if engine.count == 2:
            worker.stop()
            raise CPUPointCancelled("cancelled incomplete point batch")
        processed_inputs.append(frame.copy())
        return original_process(engine, frame, **kwargs)

    monkeypatch.setattr(Engine, "process_frame", process)
    errors, completed = [], []
    worker.error.connect(errors.append)
    worker.analysis_done.connect(completed.append)
    worker.frame_ready.connect(lambda frame, result: shown.append((frame.copy(), result)))
    worker.frame_count.connect(lambda current, total: counts.append((current, total)))
    try:
        worker.run()
        expected_image = aw.loader_display_image(loader, processed_inputs[-1], worker.input_plan.mode)
    finally:
        loader.close()
    assert errors == [] and completed == [False]
    assert len(worker.results) == 2
    assert worker.execution_meta["processed_frames"] == 2
    assert shown[-1][1] is worker.results[-1]
    np.testing.assert_array_equal(shown[-1][0], expected_image)
    assert counts[-1] == (3, 4)
    assert worker.execution_meta["completed"] is False
    assert created[-1].closed


@pytest.mark.parametrize("entry", ["single", "batch"])
def test_gpu_failure_restarts_with_cpu_point_context_and_cpu_provenance(
        app, tmp_path, monkeypatch, entry):
    source = _source(tmp_path)
    created, _ = _install_engine(monkeypatch)
    params = _params("carryover", mode="auto")
    plan = ge.GPUExecutionPlan(
        requested_mode="auto", backend="gpu", reason="ready",
        reason_code="gpu_preflight_ready", frame_count=3,
        runtime_python="stub-qualified-python",
    )

    class GPU:
        execution_record = {"device": "test-gpu"}
        def set_reference_image(self, *_args, **_kwargs):
            pass
        def process_frame(self, *_args, **_kwargs):
            raise RuntimeError("injected GPU failure")
        def close(self):
            pass

    real_execute = ge.execute_frame_sequence
    def execute(*args, **kwargs):
        kwargs["gpu_engine_factory"] = lambda *_a, **_k: GPU()
        return real_execute(*args, **kwargs)
    monkeypatch.setattr(ge, "execute_frame_sequence", execute)
    monkeypatch.setattr(ge, "plan_gpu_execution", lambda *_a, **_k: plan)
    errors, saved = [], []
    if entry == "single":
        loader = ImageLoader.from_folder(str(source))
        worker = aw.AnalysisThread(loader, params)
        worker.error.connect(errors.append)
        try:
            worker.run()
        finally:
            loader.close()
        meta = worker.execution_meta
        assert len(worker.results) == 3
    else:
        real_save = ProjectFile.save
        def save(*args, **kwargs):
            saved.append(kwargs["preset"]["gpu_execution_meta"])
            return real_save(*args, **kwargs)
        monkeypatch.setattr(bp.ProjectFile, "save", save)
        worker = bp.BatchAnalysisThread(
            [bp.BatchJob(source, fps=20., start_frame=0, end_frame=4, step=1, n_source_frames=4)],
            params, tmp_path / "out", export_strain=False, export_displacement=False)
        worker._execution_preview_plan = plan
        worker.job_error.connect(lambda _index, message: errors.append(message))
        worker._run_serial()
        assert len(saved) == 1, errors
        meta = saved[0]
    assert errors == []
    assert created[-1].context["frame_count"] == 3
    assert created[-1].context["worker_limit"] == 8
    assert created[-1].params.n_workers == 0
    assert created[-1].closed
    assert meta["actual_backend"] == "cpu" and meta["cpu_fallback"]
    assert meta["cpu_point_parallel"]["processed_frames"] == 3
    assert "cpu_point_parallel" not in meta["provider_record"]
