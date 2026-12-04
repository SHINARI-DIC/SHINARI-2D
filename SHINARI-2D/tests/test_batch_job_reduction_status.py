"""Explain outer job reductions without changing scheduling."""
from concurrent.futures import Future
import logging
import queue
import threading
from types import SimpleNamespace

import pytest

from src import i18n
from src.core import hardware
from src.core.dic_engine import DICParameters
from src.gui import batch_panel as bp
from src.i18n import tr


def _hardware(monkeypatch, cpu, available_gib):
    monkeypatch.setattr(hardware, "detect_cached", lambda: SimpleNamespace(
        frame_process_workers=lambda: cpu))
    monkeypatch.setattr(hardware, "available_memory_bytes",
                        lambda: int(available_gib*1024**3))


@pytest.mark.parametrize("cpu,available_gib,requested", [
    (8, 4, 4), (2, 16, 4), (2, 4, 4), (8, 0, 8), (8, 1, 8), (8, 16, 4),
])
def test_observing_job_limits_keeps_every_existing_budget_field(
        monkeypatch, cpu, available_gib, requested):
    _hardware(monkeypatch, cpu, available_gib)
    expected = bp._batch_cpu_budget(requested, subprocess_jobs=True)
    limits = []
    actual = bp._batch_cpu_budget(requested, subprocess_jobs=True, limits_cb=limits.append)
    assert actual == expected
    assert len(limits) == 1
    limit = limits[0]
    assert limit["requested_jobs"] == requested
    assert limit["cpu_jobs"] == cpu
    assert limit["memory_known"] is (available_gib > 0)
    assert actual["concurrent_jobs"] == min(requested, cpu, limit["memory_jobs"])
    assert "standalone_job" not in actual
    if available_gib == 1:
        assert actual["concurrent_jobs"] == 1
        assert actual["memory_budget_bytes"] == 0


def _fake_outer_pool(monkeypatch):
    state = {"workers": [], "submitted": [], "shutdown": [], "manager_shutdown": 0}

    class Manager:
        def Queue(self):
            return queue.Queue()

        def Event(self):
            return threading.Event()

        def shutdown(self):
            state["manager_shutdown"] += 1

    class Executor:
        def __init__(self, max_workers):
            state["workers"].append(max_workers)

        def submit(self, function, *args, **kwargs):
            state["submitted"].append((function, args, kwargs))
            future = Future()
            future.set_result({
                "status": "ok", "project_dir": "recorded.dicproj",
                "n_frames": 3, "expected_frames": 3,
                "actual_backend": "cpu", "device_reason": "CPU test plan",
            })
            return future

        def shutdown(self, **kwargs):
            state["shutdown"].append(kwargs)

    monkeypatch.setattr(bp.multiprocessing, "Manager", Manager)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", Executor)
    return state


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("cpu,available_gib,requested,inputs,actual,causes", [
    (8, 4, 4, 4, 2, ("memory",)),
    (2, 16, 4, 4, 2, ("cpu",)),
    (2, 4, 4, 4, 2, ("cpu", "memory")),
    (3, 4, 4, 4, 2, ("memory",)),
    (8, 16, 4, 4, 4, ()),
    (8, 16, 4, 2, 2, ()),
    (8, 4, 8, 4, 2, ("memory",)),
    (8, 0, 4, 4, 1, ("unknown",)),
    (8, 1, 8, 8, 1, ("memory",)),
    (1, 16, 4, 4, 1, ("cpu",)),
])
def test_outer_reduction_reaches_gui_tooltip_with_the_real_reason_and_count(
        app, tmp_path, monkeypatch, caplog, language, cpu, available_gib,
        requested, inputs, actual, causes):
    monkeypatch.setattr(i18n, "_LANG", language)
    _hardware(monkeypatch, cpu, available_gib)
    pool = _fake_outer_pool(monkeypatch)
    params = DICParameters(extra={"gpu_execution": {"schema_version": 1, "mode": "cpu"}})
    jobs = [bp.BatchJob(tmp_path / f"input{index}", fps=20., start_frame=0,
                        end_frame=4, step=1, n_source_frames=4) for index in range(inputs)]
    worker = bp.BatchAnalysisThread(jobs, params, tmp_path / "out", max_workers=requested)
    panel = bp.BatchAnalysisPanel(params_provider=lambda: params)
    delegated, announcements, warnings = [], [], []
    monkeypatch.setattr(worker, "_run_serial", lambda **kwargs: delegated.append(kwargs))
    caplog.set_level(logging.INFO, logger=bp.__name__)
    try:
        panel._jobs = jobs
        panel._table.setRowCount(0)
        for job in jobs:
            panel._append_row(job)
        panel._row_map = list(range(inputs))
        panel._thread = worker
        panel._thread_terminal_summary = None
        worker.execution_plan_ready.connect(panel._on_execution_plan_ready)
        worker.job_started.connect(panel._on_job_started)
        worker.execution_plan_ready.connect(lambda *args: announcements.append(args))
        worker.job_warning.connect(lambda *args: warnings.append(args))
        original_reason = tr("CPUのみの指定です。")
        worker.execution_plan_ready.emit(requested, False, original_reason)
        announcements.clear()
        worker._run_parallel()

        tooltip = panel._lbl_status.toolTip()
        if causes:
            assert len(announcements) == 1
            assert announcements[0][:2] == (actual, False)
            assert announcements[0][2] == tooltip
            device_reason, reduction = tooltip.split("\n")
            assert device_reason == original_reason
            assert str(requested) in reduction and str(actual) in reduction
            if language == "ja":
                assert "設定" in reduction and "実行" in reduction
                assert ("CPU" in reduction) is ("cpu" in causes)
                assert ("空きメモリ" in reduction) is ("memory" in causes or "unknown" in causes)
                assert ("確認できません" in reduction) is ("unknown" in causes)
                assert ("対象 4" in reduction) is (requested > inputs)
            else:
                assert "Concurrent jobs:" in reduction
                assert f"requested {requested}" in reduction and f"actual {actual}" in reduction
                assert ("CPU" in reduction) is ("cpu" in causes)
                assert ("free memory" in reduction) is ("memory" in causes or "unknown" in causes)
                assert ("could not be determined" in reduction) is ("unknown" in causes)
                assert ("inputs 4" in reduction) is (requested > inputs)
            assert any(tooltip in record.getMessage() for record in caplog.records)
        else:
            assert tooltip == original_reason
            assert len(announcements) == int(actual != requested)
        assert warnings == [] and panel._warning_count == 0
        assert panel._is_parallel is (actual >= 2 and inputs >= 2)
        if actual == 1:
            assert pool["workers"] == []
            assert len(delegated) == 1
            assert delegated[0]["job_indices"] == list(range(inputs))
            assert delegated[0]["initial_cpu_plan"].reason == original_reason
        else:
            assert delegated == []
            assert pool["workers"] == [actual]
            assert len(pool["submitted"]) == inputs
            for _function, args, kwargs in pool["submitted"]:
                parent_plan = next(value for value in args if isinstance(value, dict)
                                   and "requested_mode" in value)
                assert parent_plan["reason"] == original_reason
                assert kwargs["cpu_budget"]["concurrent_jobs"] == actual
            assert pool["shutdown"] == [{"wait": True, "cancel_futures": True}]
            assert pool["manager_shutdown"] == 1
    finally:
        panel._thread = None
        panel.close()
        panel.deleteLater()
        worker.deleteLater()
        app.processEvents()


def test_reduction_tooltip_rejects_old_workers_and_terminal_owner(app, tmp_path):
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters)
    current = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "current")
    old = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "old")
    try:
        panel._row_map = [0, 1, 2, 3]
        panel._thread = current
        panel._thread_terminal_summary = None
        current.execution_plan_ready.connect(panel._on_execution_plan_ready)
        old.execution_plan_ready.connect(panel._on_execution_plan_ready)
        current.execution_plan_ready.emit(2, False, "requested 4 → actual 2 (free memory)")
        before = panel._lbl_status.text(), panel._lbl_status.toolTip(), panel._is_parallel
        old.execution_plan_ready.emit(1, False, "old reduction")
        assert (panel._lbl_status.text(), panel._lbl_status.toolTip(), panel._is_parallel) == before
        panel._thread_terminal_summary = (4, 4)
        current.execution_plan_ready.emit(1, False, "late reduction")
        assert (panel._lbl_status.text(), panel._lbl_status.toolTip(), panel._is_parallel) == before
        assert panel._warning_count == 0
    finally:
        panel._thread = None
        panel.close()
        panel.deleteLater()
        current.deleteLater()
        old.deleteLater()
        app.processEvents()



def test_next_batch_replaces_both_tooltip_reasons(app, tmp_path):
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters)
    first = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "first")
    second = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "second")
    try:
        panel._row_map = [0, 1]
        panel._thread_terminal_summary = None
        for worker in (first, second):
            worker.execution_plan_ready.connect(panel._on_execution_plan_ready)
        panel._thread = first
        first.execution_plan_ready.emit(1, False, "CPU device reason\nresource reduction")
        assert panel._lbl_status.toolTip() == "CPU device reason\nresource reduction"
        panel._thread = second
        second.execution_plan_ready.emit(2, False, "next device reason")
        assert panel._lbl_status.toolTip() == "next device reason"
        assert panel._warning_count == 0
    finally:
        panel._thread = None
        panel.close()
        panel.deleteLater()
        first.deleteLater()
        second.deleteLater()
        app.processEvents()
