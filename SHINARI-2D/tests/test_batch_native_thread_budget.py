"""Native CPU budgets inside real, reusable outer Batch worker processes."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from src.core import hardware, parallel_batch
from src.core.dic_engine import DICEngine
from src.gui import batch_panel as bp


_NATIVE_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_CPU_PLAN = {"requested_mode": "cpu", "backend": "cpu", "reason": "CPU only",
             "reason_code": "cpu_requested"}


def _blas_threads():
    return [(entry["prefix"], entry["num_threads"])
            for entry in threadpool_info() if entry["user_api"] == "blas"]


def _probe_outer_job(source, output, mode, failure=False):
    """Run an actual job and inspect limits where its engine processes frames."""
    from scipy import linalg

    # Load both NumPy's and SciPy's BLAS before taking the restoration snapshot.
    linalg.det(np.eye(2))
    # Simulate an existing native-thread preference and libraries loaded before
    # the job begins. A reused process must restore these after every outcome.
    previous_env = {name: os.environ.get(name) for name in _NATIVE_ENV}
    for name in _NATIVE_ENV:
        os.environ[name] = "2"
    original_process = DICEngine.process_frame
    original_iter = bp._iter_cpu_batch_results
    observed, plans = [], []

    def process_frame(engine, frame):
        observed.append({"blas": _blas_threads(),
                         "environment": {name: os.environ.get(name) for name in _NATIVE_ENV},
                         "subset_threads": engine.params.n_workers})
        if failure:
            raise RuntimeError("injected frame error")
        return original_process(engine, frame)

    def iter_results(*args, **kwargs):
        original_plan = kwargs.get("plan_cb")

        def record_plan(plan):
            plans.append(plan)
            if original_plan is not None:
                original_plan(plan)

        kwargs["plan_cb"] = record_plan
        return original_iter(*args, **kwargs)

    params = {"subset_size": 15, "step_size": 16, "search_range": 5,
              "n_workers": 1, "update_reference": mode == "dependent_reference",
              "subpixel_method": "icgn" if mode == "dependent_reference" else "parabola"}
    budget = {"cpu_budget": 3, "concurrent_jobs": 1, "frame_workers": 2,
              "subset_threads": 2,
              "memory_budget_bytes": 0 if mode == "memory_demoted" else 2 * 1024 ** 3}
    try:
        with threadpool_limits(limits=2):
            before = _blas_threads()
            with patch.object(DICEngine, "process_frame", process_frame), \
                    patch.object(bp, "_iter_cpu_batch_results", iter_results), \
                    patch.object(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3):
                if mode == "memory_demoted":
                    with patch.object(parallel_batch, "should_use_parallel", lambda *_: True):
                        result = _run_probe_job(source, output, params, budget)
                else:
                    result = _run_probe_job(source, output, params, budget)
            after = _blas_threads()
            restored_env = {name: os.environ.get(name) for name in _NATIVE_ENV}
        return {"before": before, "observed": observed, "after": after,
                "restored_env": restored_env, "plans": plans, "result": result}
    finally:
        for name, value in previous_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_probe_job(source, output, params, budget):
    return bp._run_one_job_in_subprocess(
        {"path": source, "n_source_frames": 4, "start_frame": 0,
         "end_frame": 4, "step": 1, "fps": 20., "output_basename": "native-budget"},
        params, output, None, False, False, None, 1,
        parent_execution_plan=_CPU_PLAN, cpu_budget=budget,
    )


@pytest.mark.parametrize("mode", ["short_sequence", "dependent_reference", "memory_demoted"])
def test_outer_job_limits_loaded_native_threads_and_restores_them(tmp_path, mode):
    source = tmp_path / "frames"
    source.mkdir()
    rng = np.random.default_rng(20261013)
    image = rng.integers(0, 256, (80, 88), dtype=np.uint8)
    for index in range(4):
        assert cv2.imwrite(str(source / f"{index:03d}.png"), np.roll(image, index, axis=1))
    parent_threads = _blas_threads()
    parent_env = {name: os.environ.get(name) for name in _NATIVE_ENV}
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        # Reuse the same child for success and error to exercise job lifetime.
        for failure in (False, True):
            output = tmp_path / ("failed" if failure else "ok")
            probe = pool.submit(_probe_outer_job, str(source), str(output), mode, failure).result(timeout=60)
            assert probe["before"] and all(count == 2 for _, count in probe["before"])
            assert probe["after"] == probe["before"]
            assert probe["restored_env"] == {name: "2" for name in _NATIVE_ENV}
            assert probe["observed"]
            for sample in probe["observed"]:
                assert sample["blas"] and all(count == 1 for _, count in sample["blas"])
                assert sample["environment"] == {name: "1" for name in _NATIVE_ENV}
                assert sample["subset_threads"] == 1
            assert probe["plans"][0]["mode"] == "sequential"
            if mode == "memory_demoted":
                assert probe["plans"][0]["reduction_reason"] == "memory"
            elif mode == "dependent_reference":
                assert probe["plans"][0]["reduction_reason"] == "reference_dependency"
            assert probe["result"]["status"] == ("failed" if failure else "ok")
            if failure:
                assert probe["result"]["project_dir"] == ""
                assert not list(output.rglob("*.dicproj"))
            else:
                assert Path(probe["result"]["project_dir"]).is_file()
    assert _blas_threads() == parent_threads
    assert {name: os.environ.get(name) for name in _NATIVE_ENV} == parent_env
