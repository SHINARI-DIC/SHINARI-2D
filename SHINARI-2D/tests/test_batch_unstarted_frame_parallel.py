"""Job-pool failure does not retire healthy per-input frame parallelism.

Use real tiny input/save routes with recorded DIC and completed fake Futures.
No native process failure, CUDA device, or long video is required.
"""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from copy import deepcopy
from pathlib import Path
import queue
import threading

import pytest

from src import i18n
from src.core import parallel_batch
from src.gui import batch_panel as bp
from tests.test_batch_frame_processes import budget
from tests.test_batch_pool_retry import bounded_runtime, same_results
from tests.test_global_motion_batch_progress import recorded_routes, _params, _result


def _case(app, tmp_path, monkeypatch, recorded_routes, *, phase, gmc=False,
          stop_during_cleanup=False, blocked_retry=False, frame_failure=False,
          frame_workers=2):
    source0, state = recorded_routes
    count = 4 if phase == "mixed" else 3
    sources = [source0]
    for index in range(1, count):
        source = tmp_path / f"source{index}"
        source.mkdir()
        for image in source0.iterdir():
            (source / image.name).write_bytes(image.read_bytes())
        sources.append(source)
    worker = bp.BatchAnalysisThread([
        bp.BatchJob(source, fps=20., start_frame=0, end_frame=4, step=1, n_source_frames=4)
        for source in sources
    ], _params(gmc), tmp_path / "out", max_workers=2,
       export_strain=False, export_displacement=False)
    events, calls, chunks, saved, errors, statuses, terminal, notices = [], [], [], {}, [], [], [], []
    progress_q = queue.Queue()
    completed = bp._compute_dicproj_path(worker._save_root, worker._output_basenames[0])
    preserved = {}
    if phase in {"submit_later", "mixed"}:
        completed.parent.mkdir(parents=True, exist_ok=True)
        completed.write_bytes(b"previous completed output")
        preserved[completed] = completed.read_bytes()
    if blocked_retry:
        blocked = bp._compute_dicproj_path(worker._save_root, worker._output_basenames[1])
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_bytes(b"unacknowledged saved output")
        preserved[blocked] = blocked.read_bytes()

    class Manager:
        def __init__(self):
            if phase == "manager":
                raise OSError("manager unavailable")
            events.append(("manager_created", None))

        def Queue(self):
            if phase == "queue":
                raise OSError("queue unavailable")
            return progress_q

        def Event(self):
            if phase == "event":
                raise OSError("event unavailable")
            return threading.Event()

        def shutdown(self):
            events.append(("manager_shutdown", None))
            if stop_during_cleanup:
                worker.stop()

    class Pool:
        def __init__(self, **_kwargs):
            if phase == "executor":
                raise OSError("executor unavailable")
            self.index = 0
            events.append(("executor_created", None))

        def submit(self, _function, *_args, **_kwargs):
            index = self.index
            if ((phase == "submit_first" and index == 0)
                    or (phase == "submit_later" and index == 1)
                    or (phase == "mixed" and index == 2)):
                raise OSError("submission unavailable")
            self.index += 1
            future = Future()
            if phase == "mixed" and index == 1:
                progress_q.put((1, 66, 2, 3))
                future.set_exception(BrokenProcessPool("started child stopped"))
            else:
                assert index == 0
                future.set_result({"status": "ok", "project_dir": str(completed),
                                   "n_frames": 3, "expected_frames": 3})
            return future

        def shutdown(self, **kwargs):
            assert kwargs == {"wait": True, "cancel_futures": True}
            events.append(("executor_shutdown", None))
            if phase == "mixed":
                # A late prefix must still be discarded before the retry.
                progress_q.put((1, 66, 2, 3))
            if stop_during_cleanup:
                worker.stop()

    def cpu_budget(*_args, **kwargs):
        result = {**budget(), "frame_workers": frame_workers}
        if kwargs.get("subprocess_jobs"):
            result["concurrent_jobs"] = 2
        if kwargs.get("standalone_job"):
            result["standalone_job"] = True
        return result

    original_collect = bp._collect_cpu_batch_results
    current = {}

    def collect(*args, **kwargs):
        index = sources.index(Path(kwargs["source"]))
        current["index"] = index
        events.append(("collect", index))
        calls.append((index, dict(kwargs["budget"])))
        return original_collect(*args, **kwargs)

    def frame_chunks(_ref, _roi, _params, frames, **kwargs):
        index = current["index"]
        chunks.append((index, kwargs["n_procs"]))
        kwargs["plan_cb"]({"schema_version": 1, "mode": "process",
                            "requested_workers": kwargs["n_procs"],
                            "planned_workers": kwargs["n_procs"],
                            "fallback_to_sequential": False})
        images = list(frames)
        if frame_failure:
            yield 0, images[:1], [_result(99)]
            raise BrokenProcessPool("inner frame pool failed")
        yield 0, images, [_result(int(image.flat[0])) for image in images]

    original_save = bp.ProjectFile.save

    def save(*args, **kwargs):
        index = sources.index(Path(kwargs["source_path"]))
        assert index not in saved, "one publication per recovered input"
        saved[index] = {"results": deepcopy(kwargs["results"]),
                        "preset": deepcopy(kwargs["preset"])}
        return original_save(*args, **kwargs)

    monkeypatch.setattr(bp.multiprocessing, "Manager", Manager)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(bp, "wait", lambda pending, **_k: (set(pending), set()))
    monkeypatch.setattr(bp, "_batch_cpu_budget", cpu_budget)
    monkeypatch.setattr(bp, "_collect_cpu_batch_results", collect)
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: True)
    monkeypatch.setattr(parallel_batch, "iter_chunk_results", frame_chunks)
    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker.job_error.connect(lambda i, text: errors.append((i, text)))
    worker.job_status.connect(lambda i, text: statuses.append((i, text)))
    worker.job_finished.connect(lambda i, _path: events.append(("finished", i)))
    worker.all_finished.connect(lambda *args: terminal.append(args))
    worker.execution_plan_ready.connect(lambda *args: notices.append(args))
    worker._run_parallel()
    return {"worker": worker, "events": events, "calls": calls, "chunks": chunks,
            "saved": saved, "errors": errors, "statuses": statuses, "terminal": terminal,
            "notices": notices, "preserved": preserved, "state": state}


def _assert_saved_arrays(case):
    for record in case["saved"].values():
        same_results(record["results"], [_result(i) for i in (1, 2, 3)])
    for path, original in case["preserved"].items():
        assert path.read_bytes() == original


def _assert_cleanup_before_collection(case):
    events = case["events"]
    first = next(i for i, event in enumerate(events) if event[0] == "collect")
    if ("manager_created", None) in events:
        assert events.index(("manager_shutdown", None)) < first
    if ("executor_created", None) in events:
        assert events.index(("executor_shutdown", None)) < first
    assert case["worker"]._pending_futures == []
    assert case["worker"]._parallel_cancel_event is None


@pytest.mark.parametrize("phase", ["manager", "queue", "event", "executor",
                                   "submit_first", "submit_later"])
def test_unstarted_inputs_keep_frame_parallel_after_job_pool_failure(
        app, tmp_path, monkeypatch, recorded_routes, phase):
    case = _case(app, tmp_path, monkeypatch, recorded_routes, phase=phase)
    recovered = [1, 2] if phase == "submit_later" else [0, 1, 2]
    assert [(index, limits["frame_workers"]) for index, limits in case["calls"]] == [
        (index, 2) for index in recovered]
    assert case["chunks"] == [(index, 2) for index in recovered]
    assert list(case["saved"]) == recovered
    assert case["errors"] == [] and case["terminal"] == [(3, 3)]
    assert case["worker"]._terminal_processed_frames == 9
    for record in case["saved"].values():
        plan = record["preset"]["gpu_execution_meta"]["cpu_frame_parallel"]
        assert plan["planned_workers"] == 2 and plan["mode"] == "process"
        assert plan["fallback_to_sequential"] is False
        assert "retry_scope" not in plan and plan.get("reduction_reason") != "pool_failed"
    assert not any("解析し直" in text or "Restart" in text for _, text in case["statuses"])
    _assert_cleanup_before_collection(case)
    _assert_saved_arrays(case)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("gmc", [False, True])
def test_mixed_started_failure_and_unsubmitted_inputs_use_per_job_frame_plans(
        app, tmp_path, monkeypatch, recorded_routes, language, gmc):
    monkeypatch.setattr(i18n, "_LANG", language)
    case = _case(app, tmp_path, monkeypatch, recorded_routes, phase="mixed", gmc=gmc)
    assert [(i, limits["frame_workers"]) for i, limits in case["calls"]] == [(1, 1), (2, 2), (3, 2)]
    assert case["chunks"] == [(2, 2), (3, 2)]
    assert case["terminal"] == [(4, 4)] and case["errors"] == []
    assert case["worker"]._terminal_processed_frames == 12
    assert case["events"].count(("finished", 0)) == 1
    retry_message = i18n.tr("並列での解析に失敗したため、最初から1枚ずつ解析し直します。")
    assert [(i, text) for i, text in case["statuses"] if text == retry_message] == [(1, retry_message)]
    for index, record in case["saved"].items():
        plan = record["preset"]["gpu_execution_meta"]["cpu_frame_parallel"]
        if index == 1:
            assert plan["planned_workers"] == 1
            assert plan["fallback_to_sequential"] is True
            assert plan["reduction_reason"] == "pool_failed" and plan["retry_scope"] == "job"
        else:
            assert plan["planned_workers"] == 2 and plan["fallback_to_sequential"] is False
            assert "retry_scope" not in plan and plan.get("reduction_reason") != "pool_failed"
    _assert_cleanup_before_collection(case)
    _assert_saved_arrays(case)


@pytest.mark.parametrize("phase", ["queue", "executor", "submit_later", "mixed"])
def test_stop_during_job_pool_cleanup_does_not_start_recovery(
        app, tmp_path, monkeypatch, recorded_routes, phase):
    case = _case(app, tmp_path, monkeypatch, recorded_routes,
                 phase=phase, stop_during_cleanup=True)
    assert case["calls"] == case["chunks"] == [] and case["saved"] == {}
    assert len(case["terminal"]) == 1 and case["worker"]._terminal_cancelled
    for path, before in case["preserved"].items():
        assert path.read_bytes() == before


def test_unacknowledged_started_output_stays_blocked_while_unsubmitted_inputs_continue(
        app, tmp_path, monkeypatch, recorded_routes):
    case = _case(app, tmp_path, monkeypatch, recorded_routes,
                 phase="mixed", blocked_retry=True)
    assert [(i, limits["frame_workers"]) for i, limits in case["calls"]] == [(2, 2), (3, 2)]
    assert case["chunks"] == [(2, 2), (3, 2)]
    assert case["terminal"] == [(3, 4)]
    assert [i for i, _ in case["errors"]] == [1]
    assert case["worker"]._processed_frames_by_job[1] == 0
    _assert_saved_arrays(case)


def test_unstarted_input_keeps_normal_low_resource_frame_limit(
        app, tmp_path, monkeypatch, recorded_routes):
    case = _case(app, tmp_path, monkeypatch, recorded_routes,
                 phase="executor", frame_workers=1)
    assert [(i, limits["frame_workers"]) for i, limits in case["calls"]] == [(0, 1), (1, 1), (2, 1)]
    assert case["chunks"] == [] and case["terminal"] == [(3, 3)]
    for record in case["saved"].values():
        plan = record["preset"]["gpu_execution_meta"]["cpu_frame_parallel"]
        assert "retry_scope" not in plan and plan.get("reduction_reason") != "pool_failed"
    assert case["statuses"] == []
    _assert_saved_arrays(case)


def test_unstarted_input_keeps_existing_one_time_inner_frame_pool_recovery(
        app, tmp_path, monkeypatch, recorded_routes):
    case = _case(app, tmp_path, monkeypatch, recorded_routes,
                 phase="executor", frame_failure=True)
    assert case["chunks"] == [(0, 2), (1, 2), (2, 2)]
    assert case["terminal"] == [(3, 3)] and case["errors"] == []
    assert len(case["statuses"]) == 3
    for record in case["saved"].values():
        plan = record["preset"]["gpu_execution_meta"]["cpu_frame_parallel"]
        assert plan["planned_workers"] == 1 and plan["fallback_to_sequential"] is True
        assert plan["attempted_frame_plan"]["discarded_frames"] == 1
        assert "retry_scope" not in plan
    _assert_saved_arrays(case)
