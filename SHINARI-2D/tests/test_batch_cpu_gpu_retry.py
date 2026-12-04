"""Batch GPU failures restart the whole job through the bounded CPU frame runner."""
from pathlib import Path

import numpy as np
import pytest

from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters, DICResult
from src.gui import batch_panel as bp


def result(value):
    field = np.zeros((2, 2), dtype=np.float32)
    return DICResult(displacements=np.full((2, 2, 2), value, dtype=np.float32),
                     correlation=np.ones_like(field), exx=field.copy(), eyy=field.copy(),
                     exy=field.copy(), grid_x=field.copy(), grid_y=field.copy())


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("retry", ["success", "cancel", "pool_failed"])
def test_batch_gpu_failure_uses_complete_ordered_cpu_retry(app, tmp_path, monkeypatch, mode, retry):
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "2")
    source = tmp_path / "source"
    source.mkdir()
    frames = [np.full((64, 64), index, dtype=np.uint8) for index in range(4)]
    calls, saved, progress, errors = [], [], [], []

    class Loader:
        frame_count_is_exact = True
        def total_frames(self):
            return len(frames)
        def frames(self):
            calls.append("frames")
            return iter(frame.copy() for frame in frames)
        def close(self):
            pass

    class GPUEngine:
        execution_record = {}
        def __init__(self):
            self.count = 0
        def set_reference_image(self, *_args, **_kwargs):
            pass
        def process_frame(self, frame):
            self.count += 1
            if self.count == 2:
                raise RuntimeError("GPU failed after one private result")
            return result(101)
        def close(self):
            pass

    class CPUEngine:
        def __init__(self, params):
            assert 1 <= params.n_workers <= 2
        def set_reference_image(self, *_args, **_kwargs):
            pass
        def process_frame(self, frame):
            calls.append(("serial", int(frame.flat[0])))
            return result(int(frame.flat[0]))
        def close(self):
            pass

    params = DICParameters(
        subset_size=21, step_size=20, search_range=12,
        extra={"gpu_execution": {"schema_version": 1, "mode": mode,
                                 "auto_min_point_frames": 0}},
    )
    worker = bp.BatchAnalysisThread(
        [bp.BatchJob(source, fps=20., start_frame=0, end_frame=4, step=1, n_source_frames=4)],
        params, tmp_path / "out", export_strain=False, export_displacement=False,
    )
    plan = ge.GPUExecutionPlan(requested_mode=mode, backend="gpu", reason="ready",
                               reason_code="gpu_preflight_ready", frame_count=3,
                               runtime_python="stub-qualified-python")
    worker._execution_preview_plan = plan
    monkeypatch.setattr(bp.ImageLoader, "from_folder", lambda *_a, **_k: Loader())
    monkeypatch.setattr(bp, "maybe_estimate_static_layer", lambda *_a, **_k: None)
    monkeypatch.setattr(bp, "DICEngine", CPUEngine)
    monkeypatch.setattr(ge, "plan_gpu_execution", lambda *_a, **_k: plan)
    real_execute = ge.execute_frame_sequence

    def execute(*args, **kwargs):
        kwargs["gpu_engine_factory"] = lambda *_a, **_k: GPUEngine()
        return real_execute(*args, **kwargs)

    monkeypatch.setattr(ge, "execute_frame_sequence", execute)

    def cpu_frames(ref, roi, p, frame_iter, **kwargs):
        calls.append("parallel_retry")
        assert kwargs["budget"]["frame_workers"] == 2
        kwargs["plan_cb"]({"mode": "process", "planned_workers": 2})
        for index, frame in enumerate(frame_iter):
            calls.append(("parallel", int(frame.flat[0])))
            yield result(int(frame.flat[0]))
            if retry == "cancel":
                worker._stop = True
                return
            if retry == "pool_failed" and index == 0:
                raise OSError("injected CPU pool failure")

    monkeypatch.setattr(bp, "_iter_cpu_batch_results", cpu_frames)
    real_save = bp.ProjectFile.save

    def save(*args, **kwargs):
        saved.append(([float(r.displacements[0, 0, 0]) for r in kwargs["results"]],
                      kwargs["preset"]["gpu_execution_meta"]))
        return real_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker.job_progress.connect(lambda index, percent: progress.append(percent))
    worker.job_error.connect(lambda index, message: errors.append(message))
    worker._run_serial()

    if mode == "required" or retry == "cancel":
        assert saved == []
        assert not list((tmp_path / "out").rglob("*.dicproj"))
        if mode == "required":
            assert "parallel_retry" not in calls
        else:
            assert worker._terminal_cancelled
        return

    assert not errors, errors
    assert len(saved) == 1
    values, meta = saved[0]
    assert values == [1, 2, 3]  # no private GPU 101 or incomplete CPU prefix survives
    assert meta["cpu_fallback"] and meta["discarded_gpu_frames"] == 1
    assert meta["actual_backend"] == "cpu" and meta["completed"]
    frame_plan = meta["cpu_frame_parallel"]
    assert frame_plan["batch_budget"]["cpu_budget"] == 2
    if retry == "success":
        assert [("parallel", 1), ("parallel", 2), ("parallel", 3)] == [
            call for call in calls if isinstance(call, tuple) and call[0] == "parallel"]
        assert frame_plan["mode"] == "process"
        assert not any(isinstance(call, tuple) and call[0] == "serial" for call in calls)
        assert progress.count(33) >= 2  # discarded GPU attempt plus CPU restart
    else:
        assert frame_plan["mode"] == "sequential" and frame_plan["fallback_to_sequential"]
        assert frame_plan["attempted_frame_plan"]["planned_workers"] == 2
        assert [call for call in calls if isinstance(call, tuple) and call[0] == "serial"] == [
            ("serial", 1), ("serial", 2), ("serial", 3)]
