"""Bounded CPU Batch frame processes, ordering, and publication contracts."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import threading

import cv2
import numpy as np
import pytest

from src.core import hardware, parallel_batch
from src.core.dic_engine import DICEngine, DICParameters
from src.gui import batch_panel as bp


@pytest.fixture(autouse=True)
def bounded_runtime(monkeypatch):
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    cv2.setNumThreads(1)


def sequence():
    rng = np.random.default_rng(20261013)
    ref = cv2.GaussianBlur(rng.integers(0, 256, (80, 88), dtype=np.uint8), (3, 3), 0.5)
    frames = [cv2.warpAffine(ref, np.float32([[1, 0, dx], [0, 1, dy]]),
                            (88, 80), flags=cv2.INTER_CUBIC)
              for dx, dy in ((0.2, -0.3), (0.7, 0.2), (-0.4, 0.5))]
    return ref, frames


def budget():
    return {"cpu_budget": 2, "concurrent_jobs": 1, "frame_workers": 2,
            "subset_threads": 1, "memory_budget_bytes": 2 * 1024 ** 3}


def consume(ref, frames, params, *, stop=lambda: False, plans=None):
    return list(bp._iter_cpu_batch_results(
        ref, (10, 10, 64, 60), params, iter(frames),
        expected=len(frames), start_at=1, job_start=4, job_step=2,
        source=Path("contract-source"), is_cancelled=stop,
        budget=budget(), plan_cb=(plans.append if plans is not None else None),
    ))


def assert_same_value(left, right, name):
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype, name
        assert left.shape == right.shape, name
        assert left.tobytes() == right.tobytes(), name
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), name
        for key in left:
            assert_same_value(left[key], right[key], f"{name}.{key}")
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right), name
        for index, item in enumerate(left):
            assert_same_value(item, right[index], f"{name}[{index}]")
    else:
        assert left == right, name


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("progressive", [False, True])
def test_batch_frame_process_parity_all_fields(monkeypatch, progressive, dtype):
    # Use just three tiny targets to exercise real spawn without a large run.
    # This contract requires process execution, independent of host free RAM.
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)
    ref, frames = sequence()
    if dtype != np.uint8:
        # Retain sub-8bit intensity values in the native-input path.
        ref = ref.astype(dtype) * dtype(16)
        frames = [frame.astype(dtype) * dtype(16) for frame in frames]
    extra = ({"progressive_subset": {"enabled": True, "start_subset_size": 25,
              "subset_step": 4, "refine_search_radii": [2, 4]}} if progressive else {})
    if dtype != np.uint8:
        extra["intensity_mode"] = "native"
    params = DICParameters(subset_size=15, step_size=16, search_range=5,
                           subpixel_method="icgn", n_workers=1, extra=extra)
    engine = DICEngine(replace(params, n_workers=1))
    try:
        engine.set_reference_image(ref, roi=(10, 10, 64, 60))
        sequential = [engine.process_frame(frame) for frame in frames]
    finally:
        engine.close()
    plans = []
    parallel = consume(ref, frames, params, plans=plans)
    assert plans[0]["mode"] == "process"
    assert plans[0]["planned_workers"] == 2
    assert plans[0]["retained_results_reserve_bytes"] > 0
    assert plans[0]["budget_bytes"] <= (budget()["memory_budget_bytes"]
                                        - plans[0]["retained_results_reserve_bytes"])
    assert len(parallel) == len(sequential) == 3
    for actual, expected in zip(parallel, sequential):
        assert vars(actual).keys() == vars(expected).keys()
        for name, left in vars(actual).items():
            right = getattr(expected, name)
            assert_same_value(left, right, name)
    if progressive:
        assert parallel[0].progressive_diagnostics is not None
        assert parallel[0].progressive_subset_size is not None


def test_batch_job_and_frame_budget_share_one_allowance(monkeypatch):
    monkeypatch.setattr(hardware, "detect_cached",
                        lambda: SimpleNamespace(frame_process_workers=lambda: 16))
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    split = bp._batch_cpu_budget(2, subprocess_jobs=True)
    single = bp._batch_cpu_budget()
    assert 2 * (split["frame_workers"] + 1) <= split["cpu_budget"]
    assert split["frame_workers"] == 7
    assert single["frame_workers"] == 16
    assert split["memory_budget_bytes"] * 2 < single["memory_budget_bytes"]
    plan = hardware.plan_frame_memory(
        frame_bytes=80 * 88, pixels=80 * 88, grid_points=16,
        requested_workers=16, memory_budget_bytes=512 * 1024 ** 2)
    assert plan.workers == 1
    assert plan.budget_bytes == 512 * 1024 ** 2
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 1024 ** 3)
    low_memory = bp._batch_cpu_budget(8, subprocess_jobs=True)
    assert low_memory["concurrent_jobs"] == 1
    assert low_memory["memory_budget_bytes"] == 0


@pytest.mark.parametrize("dependent", ["update_reference", "adaptive_reference"])
def test_dependent_batch_references_keep_sequential_order(monkeypatch, dependent):
    ref, frames = sequence()
    params = DICParameters(subset_size=15, step_size=16, search_range=5,
                           subpixel_method="icgn" if dependent == "update_reference" else "parabola",
                           **{dependent: True})
    monkeypatch.setattr(parallel_batch, "should_use_parallel",
                        lambda p, n: not (p.update_reference or p.adaptive_reference))
    monkeypatch.setattr(parallel_batch, "iter_chunk_results",
                        lambda *_a, **_k: pytest.fail("dependent frame pool started"))
    plans = []
    results = consume(ref, frames, params, plans=plans)
    assert len(results) == 3
    assert plans[0]["mode"] == "sequential"
    assert plans[0]["reduction_reason"] == "reference_dependency"


def write_source(tmp_path):
    ref, frames = sequence()
    source = tmp_path / "frames"
    source.mkdir()
    for index, image in enumerate([ref, *frames]):
        assert cv2.imwrite(str(source / f"{index:03d}.png"), image)
    return source


def run_job(source, output, **kwargs):
    return bp._run_one_job_in_subprocess(
        {"path": str(source), "n_source_frames": 4, "start_frame": 0,
         "end_frame": 4, "step": 1, "fps": 20., "output_basename": "contract"},
        {"subset_size": 15, "step_size": 16, "search_range": 5},
        str(output), None, False, False, None, 1, cpu_budget=budget(), **kwargs)


@pytest.mark.parametrize("failure", ["cancel", "worker"])
def test_cancel_publishes_no_project_and_worker_failure_restarts_once(monkeypatch, tmp_path, failure):
    from copy import deepcopy
    from concurrent.futures.process import BrokenProcessPool
    import queue

    source = write_source(tmp_path)
    output = tmp_path / "out"
    cancel = threading.Event()
    if failure == "cancel":
        def interrupted(*_args, **_kwargs):
            yield object()
            cancel.set()
        monkeypatch.setattr(bp, "_iter_cpu_batch_results", interrupted)
        outcome = run_job(source, output, cancel_event=cancel)
        assert outcome["status"] == "cancelled"
        assert outcome["project_dir"] == ""
        assert not list(output.rglob("*.dicproj"))
        return

    captures = []
    real_save = bp.ProjectFile.save
    def capture(*args, **kwargs):
        captures.append(deepcopy(kwargs["results"]))
        return real_save(*args, **kwargs)
    monkeypatch.setattr(bp.ProjectFile, "save", capture)
    baseline = run_job(source, tmp_path / "baseline")
    assert baseline["status"] == "ok", baseline["message"]
    calls = []
    def broken_pool(_ref, _roi, _params, frames, **kwargs):
        calls.append(1)
        kwargs["plan_cb"]({"mode": "process", "planned_workers": 2,
                           "requested_workers": 2})
        yield 0, [next(iter(frames))], [object()]
        raise BrokenProcessPool("frame worker failed")
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_: True)
    monkeypatch.setattr(parallel_batch, "iter_chunk_results", broken_pool)
    progress = queue.Queue()
    outcome = run_job(source, output, cancel_event=cancel, progress_queue=progress)
    assert outcome["status"] == "ok", outcome["message"]
    assert len(calls) == 1
    assert Path(outcome["project_dir"]).is_file()
    assert len(list(output.rglob("*.dicproj"))) == 1
    assert len(captures) == 2 and len(captures[0]) == len(captures[1]) == 3
    for actual, expected in zip(captures[1], captures[0]):
        assert vars(actual).keys() == vars(expected).keys()
        for name, left in vars(actual).items():
            assert_same_value(left, getattr(expected, name), name)
    messages = []
    while not progress.empty():
        payload = progress.get_nowait()
        if len(payload) == 3 and payload[0] == "job_status":
            messages.append(payload[2])
    assert messages == [bp.tr("並列での解析に失敗したため、最初から1枚ずつ解析し直します。")]

def test_successful_batch_records_frame_budget_and_progress(monkeypatch, tmp_path):
    source = write_source(tmp_path)
    output = tmp_path / "out"
    metadata = []
    real_save = bp.ProjectFile.save

    def capture(*args, **kwargs):
        metadata.append(kwargs["preset"]["gpu_execution_meta"])
        return real_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", capture)
    import queue
    progress = queue.Queue()
    outcome = run_job(source, output, progress_queue=progress)
    assert outcome["status"] == "ok", outcome["message"]
    assert Path(outcome["project_dir"]).is_file()
    frame_meta = metadata[0]["cpu_frame_parallel"]
    assert frame_meta["mode"] == "sequential"  # the ordinary small-input policy
    assert frame_meta["batch_budget"]["cpu_budget"] == 2
    done = []
    while not progress.empty():
        done.append(progress.get()[2])
    assert done == [1, 2, 3]


def test_pool_reclaims_pending_work_after_input_error(monkeypatch):
    from concurrent.futures import Future
    ref, frames = sequence()
    # Reach the mocked pool instead of silently choosing the low-RAM branch.
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    pools = []

    class Pool:
        def __init__(self, **_kwargs):
            self.futures = []
            self.terminated = False
            pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, *_args):
            future = Future()
            self.futures.append(future)
            return future

        def terminate_workers(self):
            self.terminated = True

    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", Pool)

    def broken_input():
        yield frames[0]
        raise ValueError("bad frame dimensions")

    with pytest.raises(ValueError, match="bad frame dimensions"):
        list(parallel_batch.iter_chunk_results(
            ref, None, DICParameters(subset_size=15, step_size=16),
            broken_input(), n_procs=2, chunk=1, memory_budget_bytes=2 * 1024 ** 3))
    assert pools[0].terminated
    assert all(f.cancelled() for f in pools[0].futures)


def test_frame_worker_limits_loaded_blas_threads():
    from threadpoolctl import threadpool_info, threadpool_limits

    # Exercise native limits after NumPy/SciPy have already loaded their DLLs.
    # Two threads is enough to prove the limit changes; no large BLAS work.
    np.ones((2, 2)) @ np.ones((2, 2))
    with threadpool_limits(limits=2, user_api="blas"):
        before = [entry for entry in threadpool_info() if entry["user_api"] == "blas"]
        assert before and all(entry["num_threads"] == 2 for entry in before)
        ref_image, _frames = sequence()
        try:
            parallel_batch._init_worker(
                ref_image, None, DICParameters(subset_size=15, step_size=16, use_gpu=True))
            assert parallel_batch._WORKER["eng"].params.use_gpu is False
            assert parallel_batch._WORKER["eng"].params.n_workers == 1
            after = [entry for entry in threadpool_info() if entry["user_api"] == "blas"]
            assert after and all(entry["num_threads"] == 1 for entry in after)
        finally:
            engine = parallel_batch._WORKER.pop("eng", None)
            if engine is not None:
                engine.close()
            limiter = parallel_batch._WORKER.pop("native_thread_limit", None)
            if limiter is not None:
                limiter.restore_original_limits()


def test_outer_memory_reduction_updates_gui_before_serial_delegation(app, tmp_path, monkeypatch):
    jobs = [bp.BatchJob(path=tmp_path / str(index), fps=20., start_frame=0,
                        end_frame=4, step=1, n_source_frames=4) for index in range(2)]
    worker = bp.BatchAnalysisThread(jobs, DICParameters(), tmp_path / "out", max_workers=2)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 0)
    announced, delegated = [], []
    worker.execution_plan_ready.connect(lambda count, gpu, reason: announced.append((count, gpu)))
    monkeypatch.setattr(worker, "_run_serial", lambda **kwargs: delegated.append(kwargs))
    monkeypatch.setattr(bp.multiprocessing, "Manager", lambda: pytest.fail("memory-capped job spawned a manager"))
    worker._run_parallel()
    assert announced == [(1, False)]
    assert delegated[0]["job_indices"] == [0, 1]
