"""GUI serial batch jobs share the standalone memory policy."""
from types import SimpleNamespace

import numpy as np
import pytest

from src import i18n
from src.core import hardware, parallel_batch
from src.core.dic_engine import DICParameters
from src.gui import batch_panel as bp
from tests.test_global_motion_batch_progress import _result


def _hardware(monkeypatch, available, workers=21):
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: available)
    monkeypatch.setattr(hardware, "detect_cached", lambda: SimpleNamespace(
        frame_process_workers=lambda: workers))


@pytest.mark.parametrize("available_gib", [0, 2.5, 8, 16])
def test_gui_serial_uses_standalone_allowance_without_changing_outer_budget(
        monkeypatch, available_gib):
    available = int(available_gib * 1024**3)
    _hardware(monkeypatch, available, workers=16)
    serial = bp._batch_cpu_budget(standalone_job=True)
    standalone = hardware.plan_frame_memory(
        frame_bytes=80*88, pixels=80*88, grid_points=16, requested_workers=16)
    assert serial["memory_budget_bytes"] == standalone.budget_bytes
    assert serial["frame_workers"] == serial["subset_threads"] == 16
    assert serial["standalone_job"] is True
    old = bp._batch_cpu_budget()
    assert old["memory_budget_bytes"] == max(0, standalone.budget_bytes - 512*1024**2)
    assert old.get("standalone_job", False) is False
    assert "standalone_job" not in old
    outer = bp._batch_cpu_budget(2, subprocess_jobs=True)
    jobs = min(2, max(1, standalone.budget_bytes // 1024**3))
    assert outer["concurrent_jobs"] == jobs
    assert outer["frame_workers"] == 16 // jobs - 1
    assert outer["memory_budget_bytes"] == max(
        0, standalone.budget_bytes // jobs - 512*1024**2)
    assert outer.get("standalone_job", False) is False
    assert "standalone_job" not in outer


def _capture_pool(monkeypatch, budget, *, plan=None, status=None):
    recorded, plans = [], []

    def chunks(ref, roi, params, frames, **kwargs):
        recorded.append(kwargs)
        kwargs["plan_cb"](plan or {
            "mode": "process", "planned_workers": 2,
            "reduction_reason": "none", "budget_bytes": kwargs["memory_budget_bytes"],
        })
        yield 0, [], []

    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a: True)
    monkeypatch.setattr(parallel_batch, "iter_chunk_results", chunks)
    list(bp._iter_cpu_batch_results(
        SimpleNamespace(shape=(800, 1280)), (90, 270, 1100, 450),
        DICParameters(subset_size=9, step_size=5, subpixel_method="icgn"), iter(()),
        expected=3000, start_at=1, job_start=0, job_step=1, source="planning-only",
        is_cancelled=lambda: False, budget=budget, plan_cb=plans.append,
        status_cb=status,
    ))
    return recorded[0], plans[0]


@pytest.mark.parametrize("kind", ["gui_serial", "outer", "legacy_custom"])
def test_only_gui_serial_removes_retained_reserve_and_uses_standalone_buffers(
        monkeypatch, kind):
    _hardware(monkeypatch, 16*1024**3)
    budget = bp._batch_cpu_budget(
        standalone_job=kind == "gui_serial", subprocess_jobs=kind == "outer")
    if kind == "legacy_custom":
        budget.pop("standalone_job", None)
    call, plan = _capture_pool(monkeypatch, budget)
    reserve = 0 if kind == "gui_serial" else 3000*(19491*256+4096)
    assert plan["retained_results_reserve_bytes"] == reserve
    assert call["memory_budget_bytes"] == max(0, budget["memory_budget_bytes"]-reserve)
    assert (call["chunk"], call["max_inflight"]) == (
        (8, 0) if kind == "gui_serial" else (2, budget["frame_workers"]+1))


@pytest.mark.parametrize("available_gib,expected_workers", [(8, 7), (16, 14)])
def test_long_dense_gui_serial_plan_matches_standalone_workers(
        monkeypatch, available_gib, expected_workers):
    _hardware(monkeypatch, available_gib*1024**3)
    budget = bp._batch_cpu_budget(standalone_job=True)
    call, _plan = _capture_pool(monkeypatch, budget)
    common = dict(frame_bytes=800*1280*4, pixels=800*1280, grid_points=19491,
                  requested_workers=21, reference_cache_bytes=94336440)
    standalone = hardware.plan_frame_memory(**common)
    actual = hardware.plan_frame_memory(
        **common, chunk=call["chunk"], max_inflight=call["max_inflight"],
        memory_budget_bytes=call["memory_budget_bytes"])
    assert actual == standalone
    assert actual.workers == expected_workers


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("reason,workers,notice", [
    ("memory", 1, True), ("memory_unknown", 1, True),
    ("memory", 2, False), ("reference_dependency", 1, False),
    ("short_sequence_or_cpu_budget", 1, False),
])
def test_memory_notice_is_one_line_and_does_not_claim_unknown_memory_is_low(
        monkeypatch, language, reason, workers, notice):
    monkeypatch.setattr(i18n, "_LANG", language)
    message = bp._batch_frame_memory_status({
        "planned_workers": workers, "reduction_reason": reason})
    assert bool(message) is notice
    assert "\n" not in message
    if not notice:
        return
    if language == "en":
        assert ("could not be determined" in message) is (reason == "memory_unknown")
        assert ("Not enough free memory" in message) is (reason == "memory")
    else:
        assert ("確認できない" in message) is (reason == "memory_unknown")
        assert ("足りない" in message) is (reason == "memory")


def test_memory_plan_is_preserved_while_notifying_the_serial_caller(monkeypatch):
    _hardware(monkeypatch, 2*1024**3)
    notices = []
    _, plan = _capture_pool(
        monkeypatch, bp._batch_cpu_budget(standalone_job=True),
        plan={"mode": "sequential", "planned_workers": 1,
              "reduction_reason": "memory", "budget_bytes": 1024**3},
        status=notices.append)
    assert plan["reduction_reason"] == "memory"
    assert plan["retained_results_reserve_bytes"] == 0
    assert len(notices) == 1 and notices[0]


def test_gui_serial_entry_saves_results_and_budget_without_warning(
        app, tmp_path, monkeypatch):
    _hardware(monkeypatch, 8*1024**3)
    source = tmp_path / "source"
    source.mkdir()
    frames = [np.full((64, 64), i, dtype=np.uint8) for i in range(4)]

    class Loader:
        frame_count_is_exact = True

        def total_frames(self):
            return 4

        def frames(self):
            return iter(frame.copy() for frame in frames)

        def close(self):
            pass

    monkeypatch.setattr(bp.ImageLoader, "from_folder", lambda *_a, **_k: Loader())
    monkeypatch.setattr(bp, "maybe_estimate_static_layer", lambda *_a, **_k: None)
    observed, saved, warnings, notices, errors = [], [], [], [], []

    def results(ref, roi, params, frame_iter, **kwargs):
        observed.append(kwargs["budget"])
        plan = {"mode": "sequential", "planned_workers": 1, "reduction_reason": "memory"}
        kwargs["plan_cb"](plan)
        kwargs["status_cb"](bp._batch_frame_memory_status(plan))
        for frame in frame_iter:
            yield _result(int(frame.flat[0]))

    monkeypatch.setattr(bp, "_iter_cpu_batch_results", results)
    original_save = bp.ProjectFile.save

    def save(*args, **kwargs):
        saved.append((kwargs["results"], kwargs["preset"]["gpu_execution_meta"]))
        return original_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker = bp.BatchAnalysisThread(
        [bp.BatchJob(source, fps=20., start_frame=0, end_frame=4, step=1, n_source_frames=4)],
        DICParameters(extra={"gpu_execution": {"schema_version": 1, "mode": "cpu"}}),
        tmp_path / "out", export_strain=False, export_displacement=False)
    worker.job_status.connect(lambda index, message: notices.append((index, message)))
    worker.job_warning.connect(lambda index, message: warnings.append((index, message)))
    worker.job_error.connect(lambda index, message: errors.append((index, message)))
    worker._run_serial()
    assert errors == [] and warnings == []
    assert len(notices) == len(saved) == 1
    assert observed[0]["standalone_job"] is True
    assert [float(result.displacements[0, 0, 0]) for result in saved[0][0]] == [1, 2, 3]
    meta = saved[0][1]["cpu_frame_parallel"]
    assert meta["reduction_reason"] == "memory"
    assert meta["batch_budget"]["standalone_job"] is True
    assert len(list((tmp_path / "out").rglob("*.dicproj"))) == 1


def test_scheduling_status_rejects_old_workers_and_never_counts_as_warning(app, tmp_path):
    panel = bp.BatchAnalysisPanel(params_provider=DICParameters)
    current = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "current")
    old = bp.BatchAnalysisThread([], DICParameters(), tmp_path / "old")
    try:
        panel._thread = current
        panel._thread_terminal_summary = None
        panel._job_terminal_states = {}
        current.job_status.connect(panel._on_job_status)
        old.job_status.connect(panel._on_job_status)
        before_count, before_warnings = panel._warning_count, dict(panel._job_warnings)
        current.job_status.emit(0, "memory scheduling notice")
        assert "memory scheduling notice" in panel._lbl_status.text()
        before = panel._lbl_status.text()
        old.job_status.emit(0, "stale")
        assert panel._lbl_status.text() == before
        for terminal in ("finished", "error", "stopped"):
            panel._job_terminal_states[0] = terminal
            current.job_status.emit(0, "late")
            assert panel._lbl_status.text() == before
        assert panel._warning_count == before_count
        assert panel._job_warnings == before_warnings
    finally:
        panel._thread = None
        panel.close()
        panel.deleteLater()
        current.deleteLater()
        old.deleteLater()
        app.processEvents()
