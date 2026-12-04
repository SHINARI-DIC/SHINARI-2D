"""Check reference controls, preset restoration, and batch execution scheduling.

GPU availability is stubbed; synthetic images exercise loading and export.
"""

import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader, ResultExporter
from src.gui.app_window import MainWindow, METHOD_LABELS, OVERLAY_LABELS

@pytest.fixture
def sample_folder(tmp_path):
    rng = np.random.default_rng(42)
    base = (rng.random((96, 96)) * 255).astype(np.uint8)
    for i in range(6):
        M = np.float32([[1, 0, i * 0.5], [0, 1, i * 0.3]])
        img = cv2.warpAffine(base, M, (96, 96))
        cv2.imwrite(str(tmp_path / f"frame_{i:03d}.png"), img)
    return tmp_path


# ----------------------------------------------------------
# Batch scheduling and stop handling.
# ----------------------------------------------------------

@pytest.fixture
def gpu_runtime_candidate(monkeypatch):
    """Supply a synthetic runtime candidate only to scheduling tests that request it."""
    import sys
    from pathlib import Path
    from src.core import gpu_execution

    runtime = Path(sys.executable)
    assert runtime.is_file()
    monkeypatch.setattr(gpu_execution, "_runtime_candidates", lambda _root: [runtime])
    return runtime


def test_batch_worker_picklable():
    """Check that the batch worker function round-trips through pickle."""
    import pickle
    from src.gui.batch_panel import _run_one_job_in_subprocess
    # the function itself is picklable (a top-level module function)
    data = pickle.dumps(_run_one_job_in_subprocess)
    assert len(data) > 0
    # round-trip
    fn = pickle.loads(data)
    assert callable(fn)


def test_batch_thread_accepts_max_workers():
    """BatchAnalysisThread accepts a max_workers parameter."""
    from src.gui.batch_panel import BatchAnalysisThread
    import inspect
    sig = inspect.signature(BatchAnalysisThread.__init__)
    assert 'max_workers' in sig.parameters
    # The default is one worker.
    assert sig.parameters['max_workers'].default == 1


def test_batch_auto_keeps_cpu_parallelism_when_gpu_runtime_is_unavailable(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUPreflightStatus
    from src.gui.batch_panel import BatchAnalysisThread

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
        }},
    )
    probe_calls = []

    def unavailable(_params):
        probe_calls.append(True)
        return GPUPreflightStatus(
            False, gpu_execution.gpu_reason_body("gpu_probe_failed", {}),
            reason_key="gpu_probe_failed",
        )

    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        unavailable,
    )

    thread = BatchAnalysisThread([], params, tmp_path, max_workers=8)
    assert probe_calls == []
    plan = thread._resolve_execution_schedule()
    assert probe_calls == [True]
    assert plan.reason_key == "gpu_probe_failed"
    assert thread._max_workers == 8
    assert thread._gpu_candidate_serial is False


def test_batch_auto_serializes_jobs_only_when_gpu_may_start(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUPreflightStatus
    from src.gui.batch_panel import BatchAnalysisThread

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
                "auto_min_point_frames": 0,
        }},
    )
    probe_calls = []

    def available(_params):
        probe_calls.append(True)
        return GPUPreflightStatus(
            True, "ready", runtime_python="fake-python"
        )

    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        available,
    )

    thread = BatchAnalysisThread([], params, tmp_path, max_workers=8)
    assert thread._max_workers == 8
    assert thread._gpu_candidate_serial is False
    assert probe_calls == []
    thread._resolve_execution_schedule()
    assert probe_calls == [True]
    assert thread._max_workers == 1
    assert thread._gpu_candidate_serial is True


def test_batch_auto_keeps_parallelism_for_stubbed_small_jobs(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob

    params = DICParameters(
        subset_size=21,
        step_size=10,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 150_000,
        }},
    )
    jobs = [
        BatchJob(tmp_path / f"small-{index}.avi", 30.0, 0, 60, 1, 60)
        for index in range(2)
    ]
    thread = BatchAnalysisThread(jobs, params, tmp_path, max_workers=8)
    monkeypatch.setattr(
        thread,
        "_schedule_reference_for_job",
        lambda _job: np.zeros((500, 500), dtype=np.uint8),
    )
    monkeypatch.setattr(
        gpu_execution,
        "probe_gpu_runtime",
        lambda *_args, **_kwargs: pytest.fail(
            "small jobs must select CPU before a live GPU probe"
        ),
    )

    plan = thread._resolve_execution_schedule()

    assert plan.backend == "cpu"
    assert plan.reason_code == "auto_small_workload"
    assert thread._max_workers == 8
    assert thread._gpu_candidate_serial is False


def test_batch_auto_serializes_stubbed_mixed_workloads_with_available_gpu_probe(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUPreflightStatus
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob

    params = DICParameters(
        subset_size=21,
        step_size=10,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 150_000,
        }},
    )
    jobs = [
        BatchJob(tmp_path / "small.avi", 30.0, 0, 60, 1, 60),
        BatchJob(tmp_path / "large.avi", 30.0, 0, 60, 1, 60),
    ]
    thread = BatchAnalysisThread(jobs, params, tmp_path, max_workers=8)
    monkeypatch.setattr(
        thread,
        "_schedule_reference_for_job",
        lambda job: np.zeros(
            (500, 500) if job.path.name == "small.avi" else (1000, 1000),
            dtype=np.uint8,
        ),
    )
    probe_calls = []

    def available(_params):
        probe_calls.append(True)
        return GPUPreflightStatus(
            True, "ready", runtime_python="fake-python"
        )

    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", available)

    plan = thread._resolve_execution_schedule()

    assert plan.backend == "gpu"
    assert probe_calls == [True]
    assert thread._max_workers == 1
    assert thread._gpu_candidate_serial is True


def test_batch_averaged_reference_keeps_cpu_parallelism_when_gpu_probe_is_unavailable(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUPreflightStatus
    from src.core.reference_builder import ReferenceFrameConfig
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
        }},
    )
    jobs = [BatchJob(tmp_path / "averaged.avi", 30.0, 0, 200, 1, 200)]
    thread = BatchAnalysisThread(
        jobs,
        params,
        tmp_path,
        max_workers=8,
        ref_config=ReferenceFrameConfig(enabled=True, n_frames=2),
    )
    monkeypatch.setattr(
        thread, "_schedule_reference_for_job",
        lambda _job: np.zeros((1024, 1024), dtype=np.uint8),
    )
    references = []
    actual_plan = gpu_execution.plan_gpu_execution

    def capture_plan(params, reference, *args, **kwargs):
        references.append((reference.dtype, reference.shape))
        return actual_plan(params, reference, *args, **kwargs)

    monkeypatch.setattr(gpu_execution, "plan_gpu_execution", capture_plan)
    probe_calls = []

    def unavailable(_params):
        probe_calls.append(True)
        return GPUPreflightStatus(
            False, gpu_execution.gpu_reason_body("gpu_probe_failed", {}),
            reason_key="gpu_probe_failed",
        )

    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", unavailable)
    plan = thread._resolve_execution_schedule()

    # This float32 preview is supported; CPU selection follows the failed
    # runtime probe, not an obsolete averaged-reference dtype rejection.
    assert references == [(np.dtype(np.float32), (1024, 1024))]
    assert probe_calls == [True]
    assert plan.backend == "cpu"
    assert plan.reason_code == "preflight_unavailable"
    assert plan.reason_key == "gpu_probe_failed"
    assert thread._max_workers == 8
    assert thread._gpu_candidate_serial is False


def test_batch_slow_gpu_preflight_runs_off_the_gui_thread(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    import threading
    import time
    from PySide6.QtCore import QTimer
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUPreflightStatus
    from src.gui.batch_panel import BatchAnalysisThread

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 0,
        }},
    )
    entered = threading.Event()
    release = threading.Event()

    def slow_probe(_params):
        entered.set()
        release.wait(2.0)
        return GPUPreflightStatus(
            False, gpu_execution.gpu_reason_body("gpu_probe_failed", {}),
            reason_key="gpu_probe_failed",
        )

    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", slow_probe)
    thread = BatchAnalysisThread([], params, tmp_path, max_workers=8)
    heartbeats = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: heartbeats.append(time.monotonic()))
    timer.start()
    try:
        thread.start()

        deadline = time.monotonic() + 1.0
        while not entered.is_set() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert entered.is_set()
        heartbeat_deadline = time.monotonic() + 0.25
        while len(heartbeats) < 3 and time.monotonic() < heartbeat_deadline:
            app.processEvents()
            time.sleep(0.005)
        release.set()
        assert thread.wait(5_000)
        app.processEvents()
        timer.stop()

        assert len(heartbeats) >= 3
    finally:
        release.set()
        stopped = thread.wait(5_000)
        timer.stop()
        assert stopped, "preflight worker did not stop during cleanup"


def test_single_analysis_stop_during_gpu_preflight_is_not_an_error(
    app, monkeypatch,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUExecutionCancelledError
    from src.gui.app_window import AnalysisThread

    class _Loader:
        frame_count_is_exact = True

        def total_frames(self):
            return 2

        def frames(self):
            frame = np.zeros((64, 64), dtype=np.uint8)
            return iter((frame.copy(), frame.copy()))

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 0,
        }},
    )
    thread = AnalysisThread(_Loader(), params)
    monkeypatch.setattr(
        thread,
        "_maybe_estimate_static_layer",
        lambda: None,
    )

    def cancel_during_plan(*_args, **kwargs):
        callback = kwargs["is_cancelled"]
        thread.stop()
        assert callback() is True
        raise GPUExecutionCancelledError("stop")

    monkeypatch.setattr(
        gpu_execution,
        "plan_gpu_execution",
        cancel_during_plan,
    )
    completed = []
    errors = []
    thread.analysis_done.connect(completed.append)
    thread.error.connect(errors.append)

    thread.run()

    assert completed == [False]
    assert errors == []


def test_batch_stop_during_gpu_preflight_is_not_an_error(
    app, tmp_path, monkeypatch, gpu_runtime_candidate,
):
    from src.core import gpu_execution
    from src.core.gpu_execution import GPUExecutionCancelledError
    from src.gui.batch_panel import BatchAnalysisThread

    params = DICParameters(
        subset_size=21,
        search_range=12,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
            "auto_min_point_frames": 0,
        }},
    )
    thread = BatchAnalysisThread([], params, tmp_path, max_workers=4)

    def cancel_probe(_params, *, is_cancelled=None):
        thread.stop()
        assert is_cancelled is not None and is_cancelled() is True
        raise GPUExecutionCancelledError("stop")

    monkeypatch.setattr(gpu_execution, "probe_gpu_runtime", cancel_probe)
    errors = []
    thread.job_error.connect(lambda index, message: errors.append((index, message)))

    thread.run()

    assert errors == []
    assert thread._terminal_summary == (0, 0)
    assert thread._terminal_cancelled is True


# ----------------------------------------------------------
# basic structure
# ----------------------------------------------------------

def test_window_creates(main_window):
    assert main_window.windowTitle() == "SHINARI-2D"


def test_method_labels_consistent(main_window):
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    items = [main_window._combo_method.itemText(i)
             for i in range(main_window._combo_method.count())]
    assert set(items) == set(METHOD_LABELS.keys())


def test_overlay_labels_consistent(main_window):
    items = [main_window._combo_overlay.itemText(i)
             for i in range(main_window._combo_overlay.count())]
    assert set(items) == set(OVERLAY_LABELS.keys())


def test_run_disabled_until_load(main_window):
    assert not main_window._btn_run.isEnabled()
    assert not main_window._popt_btn_run.isEnabled()


def test_export_disabled_initially(main_window):
    assert not main_window._btn_export_subset_csv.isEnabled()


def test_menu_bar_has_file_menu(main_window):
    menus = [main_window.menuBar().actions()[i].text()
             for i in range(main_window.menuBar().actions().__len__())]
    assert any("ファイル" in m for m in menus)


# ----------------------------------------------------------
# behavior after loading
# ----------------------------------------------------------

def test_load_folder_enables_run(main_window, sample_folder):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    assert main_window._btn_run.isEnabled()
    assert main_window._popt_btn_run.isEnabled()
    # The loader reports all six generated frames.
    assert main_window._loader.total_frames() == 6


def test_frame_range_filter(main_window, sample_folder):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_frame_start.setValue(1)
    main_window._spin_frame_end.setValue(4)
    main_window._spin_frame_step.setValue(1)
    main_window._on_range_changed()
    assert main_window._loader.total_frames() == 3  # 1,2,3


def test_roi_widgets_disabled_when_unchecked(main_window):
    assert not main_window._chk_roi.isChecked()
    for w in main_window._roi_widgets:
        assert not w.isEnabled()


def test_roi_widgets_enable_when_checked(main_window):
    main_window._chk_roi.setChecked(True)
    for w in main_window._roi_widgets:
        assert w.isEnabled()


def test_method_change_toggles_mudic_panel(main_window):
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    # Check explicit child state: a hidden top-level window makes isVisible()
    # false even when the group itself was incorrectly left visible.
    tpl_idx = main_window._combo_method.findData("TplMatch")
    assert tpl_idx >= 0
    main_window._combo_method.setCurrentIndex(tpl_idx)
    assert main_window._mudic_group.isHidden()
    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    # selecting muDIC sets the panel's visibility (checked directly via the property)
    # look up the index for the internal method=muDIC from the label
    mudic_idx = next(i for i, (label, m) in enumerate(METHOD_LABELS.items())
                     if m == "muDIC")
    main_window._combo_method.setCurrentIndex(mudic_idx)
    assert not main_window._mudic_group.isHidden()
    assert main_window._spin_subset.isHidden()
    assert main_window._spin_step.isHidden()
    main_window._spin_seed.setValue(15)
    assert main_window._build_current_params().mudic_seed == 15
    # the search_range row and the subpixel group are TplMatch-only, so they're hidden for muDIC
    # (isVisible can't be used offscreen -> use isHidden to judge a row's display state)
    assert main_window._spin_search.isHidden()
    assert main_window._subpixel_group.isHidden()
    # switching back to TplMatch restores it
    tpl_idx = next(i for i, (label, m) in enumerate(METHOD_LABELS.items())
                   if m == "TplMatch")
    main_window._combo_method.setCurrentIndex(tpl_idx)
    assert main_window._mudic_group.isHidden()
    assert not main_window._spin_subset.isHidden() and main_window._spin_subset.value() == 33
    assert not main_window._spin_step.isHidden() and main_window._spin_step.value() == 7
    assert not main_window._spin_search.isHidden()
    assert not main_window._subpixel_group.isHidden()


def test_reference_default_is_fixed_global(main_window):
    """Check the fixed-reference default and fallback for a preset without the key."""
    assert main_window._chk_update_ref.isChecked() is False
    assert main_window._build_current_params().update_reference is False
    # Use a supported sequential setting so the missing-key load must clear it.
    from src.gui.ui_profile import UiProfile
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    main_window._chk_update_ref.setChecked(True)
    assert main_window._build_current_params().update_reference is True
    main_window._apply_preset({})
    assert main_window._chk_update_ref.isChecked() is False


def test_build_current_params_reflects_inputs(main_window):
    main_window._spin_subset.setValue(31)
    main_window._spin_step.setValue(8)
    main_window._spin_search.setValue(20)
    main_window._chk_update_ref.setChecked(False)
    p = main_window._build_current_params()
    assert p.subset_size == 31
    assert p.step_size == 8
    assert p.search_range == 20
    assert p.update_reference is False


def test_gpu_execution_mode_is_explicit_and_round_trips(main_window):
    """Check the automatic GPU mode default and required-mode preset roundtrip."""
    assert main_window._combo_gpu_execution.currentData() == "auto"
    params = main_window._build_current_params()
    assert params.use_gpu is False
    assert params.extra["gpu_execution"] == {
        "schema_version": 1,
        "mode": "auto",
        "numerical_mode": "fast",
        "fused_threads": 512,
    }

    required_index = main_window._combo_gpu_execution.findData("required")
    main_window._combo_gpu_execution.setCurrentIndex(required_index)
    preset = main_window._preset_dict()
    assert preset["gpu_execution_mode"] == "required"

    main_window._combo_gpu_execution.setCurrentIndex(0)
    main_window._apply_preset(preset)
    assert main_window._combo_gpu_execution.currentData() == "required"


def test_legacy_preset_keeps_historical_cpu_execution(main_window):
    """A preset without a GPU mode selects CPU execution."""
    main_window._combo_gpu_execution.setCurrentIndex(0)
    main_window._apply_preset({"method": "TplMatch", "subset_size": 21})
    assert main_window._combo_gpu_execution.currentData() == "cpu"
    assert main_window._build_current_params().extra["gpu_execution"]["mode"] == "cpu"


def test_unknown_saved_gpu_mode_fails_closed_to_cpu(main_window):
    main_window._apply_preset({
        "method": "TplMatch",
        "gpu_execution_mode": "future-unknown-mode",
    })
    assert main_window._combo_gpu_execution.currentData() == "cpu"


# ----------------------------------------------------------
# Reference-frame creation UI (range mode: separate source / independent range).
# ----------------------------------------------------------

def test_ref_custom_widgets_exist(main_window):
    """Check reference controls, initial disabled states, and same-source selection."""
    assert hasattr(main_window, "_chk_ref_avg")
    assert hasattr(main_window, "_combo_ref_source")
    assert hasattr(main_window, "_btn_ref_source")
    assert hasattr(main_window, "_spin_ref_start")
    assert hasattr(main_window, "_spin_ref_end")
    assert hasattr(main_window, "_spin_ref_step")
    assert hasattr(main_window, "_btn_ref_preview")
    assert hasattr(main_window, "_lbl_ref_snr")
    # OFF by default
    assert not main_window._chk_ref_avg.isChecked()
    # related widgets are disabled by default
    assert not main_window._combo_ref_source.isEnabled()
    assert not main_window._spin_ref_start.isEnabled()
    assert not main_window._spin_ref_end.isEnabled()
    assert not main_window._spin_ref_step.isEnabled()
    assert not main_window._btn_ref_preview.isEnabled()
    # the reference source defaults to "same as analysis data"
    assert main_window._combo_ref_source.currentData() == "same"


def test_ref_custom_toggle_enables_inputs(main_window, sample_folder):
    """Checking it ON enables the related widgets (preview is available for the same source)."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._chk_ref_avg.setChecked(True)
    assert main_window._combo_ref_source.isEnabled()
    assert main_window._spin_ref_start.isEnabled()
    assert main_window._spin_ref_end.isEnabled()
    assert main_window._spin_ref_step.isEnabled()
    # preview is available with "same as analysis data" + a loader present
    assert main_window._btn_ref_preview.isEnabled()
    # the separate-source-selection button is disabled in "same" mode
    assert not main_window._btn_ref_source.isEnabled()


def test_ref_snr_label_updates_from_range(main_window):
    """The count is visible, while an ideal-noise factor is qualified as theory."""
    main_window._chk_ref_avg.setChecked(True)
    main_window._spin_ref_start.setValue(0)
    main_window._spin_ref_end.setValue(25)   # 25 frames, 0 to 24
    main_window._spin_ref_step.setValue(1)
    txt = main_window._lbl_ref_snr.text()
    assert "25" in txt          # frame count
    assert "未測定" in txt
    tooltip = main_window._lbl_ref_snr.toolTip()
    assert "静止" in tooltip
    assert "5.00" in tooltip  # √25, conditional theoretical factor
    assert "実際の改善量は測定していません" in tooltip


def test_ref_separate_source_button_enabled(main_window):
    """Choosing a separate file/folder as the reference source enables the selection button."""
    main_window._chk_ref_avg.setChecked(True)
    idx = main_window._combo_ref_source.findData("folder")
    main_window._combo_ref_source.setCurrentIndex(idx)
    assert main_window._btn_ref_source.isEnabled()
    # preview is unavailable without a selected path
    assert not main_window._btn_ref_preview.isEnabled()


def test_current_ref_config_reflects_inputs(main_window):
    """_current_ref_config() reflects the current UI values in range mode."""
    main_window._chk_ref_avg.setChecked(True)
    # default "same as analysis data"
    main_window._spin_ref_start.setValue(10)
    main_window._spin_ref_end.setValue(60)
    main_window._spin_ref_step.setValue(2)
    c = main_window._current_ref_config()
    assert c.enabled is True
    assert c.use_range is True
    assert c.source_path is None      # same source as the analysis
    assert c.ref_start == 10
    assert c.ref_end == 60
    assert c.ref_step == 2


def test_current_ref_config_end_sentinel(main_window):
    """An end of -1 (through the last frame) becomes ref_end=None."""
    main_window._chk_ref_avg.setChecked(True)
    main_window._spin_ref_end.setValue(-1)
    c = main_window._current_ref_config()
    assert c.ref_end is None


def test_ref_custom_preset_roundtrip(main_window, tmp_path, monkeypatch):
    """The range-mode reference settings round-trip through preset save/load."""
    main_window._chk_ref_avg.setChecked(True)
    main_window._spin_ref_start.setValue(5)
    main_window._spin_ref_end.setValue(55)
    main_window._spin_ref_step.setValue(1)

    save_path = tmp_path / "ref_preset.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **kw: (str(save_path), ""))
    main_window._save_preset()
    d = json.loads(save_path.read_text(encoding="utf-8"))
    assert d["ref_custom_enabled"] is True
    assert d["ref_source_mode"] == "same"
    assert d["ref_start"] == 5
    assert d["ref_end"] == 55
    assert d["ref_step"] == 1
    # backward compat: legacy batch-oriented keys default to enabled=False
    assert d["ref_avg_enabled"] is False

    # change the values and restore on load
    main_window._chk_ref_avg.setChecked(False)
    main_window._spin_ref_start.setValue(0)
    main_window._spin_ref_end.setValue(-1)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **kw: (str(save_path), ""))
    main_window._load_preset()
    assert main_window._chk_ref_avg.isChecked() is True
    assert main_window._spin_ref_start.value() == 5
    assert main_window._spin_ref_end.value() == 55
    c = main_window._current_ref_config()
    assert c.use_range is True and c.ref_start == 5 and c.ref_end == 55


def test_legacy_ref_avg_preset_migrates_to_range(main_window):
    """A legacy offset-averaging preset (ref_avg_*) migrates to absolute range mode.

    Old: frame_start=500, step=1, offset=0, n=10 -> analysis-relative 0..9 = absolute 500..509.
    New: absolute range [500:510:1] of the same source.
    """
    old_preset = {
        "frame_start": 500,
        "frame_end": 2500,
        "frame_step": 1,
        "ref_avg_enabled": True,
        "ref_avg_n_frames": 10,
        "ref_avg_start_offset": 0,
    }
    main_window._apply_preset(old_preset)
    assert main_window._chk_ref_avg.isChecked() is True
    assert main_window._combo_ref_source.currentData() == "same"
    assert main_window._spin_ref_start.value() == 500
    assert main_window._spin_ref_end.value() == 510
    assert main_window._spin_ref_step.value() == 1
    c = main_window._current_ref_config()
    assert c.use_range is True and c.source_path is None
    assert c.ref_start == 500 and c.ref_end == 510


# ----------------------------------------------------------
# preset save/load
# ----------------------------------------------------------

def test_preset_save_and_load_roundtrip(main_window, tmp_path, monkeypatch):
    main_window._spin_subset.setValue(35)
    main_window._spin_step.setValue(6)
    main_window._spin_search.setValue(25)
    main_window._spin_fps.setValue(2000.0)
    main_window._spin_scale.setValue(0.05)
    main_window._chk_roi.setChecked(True)
    main_window._spin_roi_x.setValue(10)
    main_window._spin_roi_y.setValue(20)

    save_path = tmp_path / "preset.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **kw: (str(save_path), ""))
    main_window._save_preset()
    assert save_path.exists()
    d = json.loads(save_path.read_text(encoding="utf-8"))
    assert d["subset_size"] == 35
    assert d["fps"] == 2000.0
    assert d["roi_enabled"] is True

    # does it restore correctly after changing to a different value and reloading
    main_window._spin_subset.setValue(11)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **kw: (str(save_path), ""))
    main_window._load_preset()
    assert main_window._spin_subset.value() == 35
    assert main_window._spin_fps.value() == 2000.0


# ----------------------------------------------------------
# export
# ----------------------------------------------------------

def test_export_with_metadata(tmp_path):
    """ResultExporter records params, fps, and scale in a JSON sidecar."""
    from src.core.io_handler import ResultExporter
    rng = np.random.default_rng(0)
    ref = (rng.random((128, 128)) * 255).astype(np.uint8)
    M = np.float32([[1, 0, 2], [0, 1, 1]])
    cur = cv2.warpAffine(ref, M, (128, 128))

    engine = DICEngine(DICParameters(subset_size=21, step_size=20, search_range=15))
    engine.set_reference_image(ref)
    results = [engine.process_frame(cur)]
    params = DICParameters(subset_size=21, step_size=20, search_range=15)

    exporter = ResultExporter(str(tmp_path))
    csv_path = exporter.to_csv(results, fps=2000.0, scale_mm_per_px=0.05)
    npz_path = exporter.to_numpy(results, params=params, fps=2000.0, scale_mm_per_px=0.05)

    assert csv_path.exists()
    assert npz_path.exists()
    sidecar = npz_path.with_suffix(".json")
    assert sidecar.exists()
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["fps"] == 2000.0
    assert meta["scale_mm_per_px"] == 0.05
    assert meta["subset_size"] == 21

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "time_s" in csv_text
    assert "mean_u_mm" in csv_text


def test_npz_per_frame_grid(tmp_path):
    """When update_reference=True, grid_x/y are saved stacked per frame."""
    from src.core.io_handler import ResultExporter
    rng = np.random.default_rng(0)
    ref = (rng.random((96, 96)) * 255).astype(np.uint8)
    engine = DICEngine(DICParameters(subset_size=21, step_size=20, search_range=15,
                                      update_reference=True, subpixel_method="icgn"))
    engine.set_reference_image(ref)
    results = []
    for sx in (1, 2, 3):
        M = np.float32([[1, 0, sx], [0, 1, 0]])
        results.append(engine.process_frame(cv2.warpAffine(ref, M, (96, 96))))

    exporter = ResultExporter(str(tmp_path))
    npz_path = exporter.to_numpy(results)
    data = np.load(str(npz_path))
    # grid_x should be (n_frames, rows, cols)
    assert data["grid_x"].ndim == 3
    assert data["grid_x"].shape[0] == 3
