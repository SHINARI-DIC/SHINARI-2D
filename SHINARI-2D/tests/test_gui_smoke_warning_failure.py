"""
Test GUI warnings, optimizer state, playback, and display using synthetic inputs.

Worker stubs isolate signal handling; selected tests run analysis on generated
images. See scripts/run_tests.ps1 for the test execution procedure.
"""

import os
import time
from types import SimpleNamespace
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtWidgets import QMessageBox

from src import i18n
from src.core.dic_engine import DICEngine, DICResult
from src.core.io_handler import ImageLoader
from src.gui.app_window import MainWindow
from tests.test_simple_optimizer_gui_integration import _saved_stage2_result


pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _isolate_ui_profile_preference(monkeypatch, tmp_path):
    """Keep standard-default GUI checks independent of user preferences."""
    from src.gui import ui_profile

    monkeypatch.setattr(
        ui_profile,
        "_PREF_PATH",
        tmp_path / "config" / "app_preferences.json",
    )


def _seed_completed_report(main_window):
    result = _saved_stage2_result()
    main_window._popt_stage2_result = result
    main_window._optimizer_run_scope_dirty = False
    main_window._btn_optimizer_graph.setEnabled(True)
    return result


class _OptimizerDispatchWorker:
    """Small worker identity used to exercise generation-gated GUI slots."""

    def __init__(self, *, running: bool = True) -> None:
        self.running = running
        self.stopped = False
        self.deleted = False

    def isRunning(self):
        return self.running

    def stop(self):
        self.stopped = True

    def wait(self, _timeout_ms=None):
        self.running = False
        return True

    def deleteLater(self):
        self.deleted = True


def _activate_optimizer_dispatch(main_window, *, running: bool = True):
    main_window._popt_generation_counter += 1
    generation = main_window._popt_generation_counter
    worker = _OptimizerDispatchWorker(running=running)
    main_window._popt_worker = worker
    main_window._popt_active_generation = generation
    main_window._optimizer_run_scope_dirty = False
    return worker, generation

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
# warning / failure paths
# ----------------------------------------------------------

def test_optimization_warns_without_loader(main_window, monkeypatch):
    called = {}
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *a, **kw: called.setdefault("warned", True))
    main_window._loader = None
    main_window._toggle_practical_opt()
    assert called.get("warned")


def test_export_warns_without_results(main_window, monkeypatch):
    called = {}
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *a, **kw: called.setdefault("ok", True))
    main_window._thread = None
    main_window._export_subset_csv()
    assert called.get("ok")


def test_optimizer_legacy_coverage_error_uses_current_rule_guidance(
    main_window, monkeypatch,
):
    """A legacy English exception must use the current recommendation rule."""

    worker, generation = _activate_optimizer_dispatch(
        main_window, running=False,
    )
    critical_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args, **kwargs: critical_calls.append((args, kwargs)),
    )

    main_window._on_popt_error(
        "no subset analyzed every planned point; "
        "expand the subset range and retry",
        worker,
        generation,
    )

    expected = (
        "現在の推奨条件を満たす候補がありません。\n"
        "サブセット上限を大きくして、もう一度比較してください。"
    )
    assert len(critical_calls) == 1
    assert critical_calls[0][0][2] == expected
    assert "no subset analyzed" not in main_window._popt_status.text()
    assert "全予定点" not in main_window._popt_status.text()
    assert expected in main_window._popt_status.text()

    main_window._on_popt_finished(worker, generation)


def test_close_event_with_no_threads_accepts(main_window):
    """closeEvent accepts when no thread is running."""
    assert main_window.close() is True


@pytest.mark.parametrize("widget_name", (
    "_spin_frame_step",
    "_spin_roi_x",
    "_spin_ref_start",
    "_popt_subset_min",
    "_spin_step",
    "_spin_corr_threshold",
))
def test_selected_run_controls_preserve_completed_optimizer_report(
    main_window, app, widget_name,
):
    result = _seed_completed_report(main_window)
    widget = getattr(main_window, widget_name)
    value = widget.value()
    step = widget.singleStep()
    changed = value + step if value + step <= widget.maximum() else value - step
    widget.setValue(changed)
    app.processEvents()

    assert main_window._popt_stage2_result is result
    assert main_window._btn_optimizer_graph.isEnabled() is True


def test_signal_blocked_roi_pick_preserves_completed_optimizer_report(
    main_window,
):
    result = _seed_completed_report(main_window)
    main_window._image_size = (100, 120)

    main_window._on_roi_picked_from_view(5, 6, 70, 60)

    assert main_window._popt_stage2_result is result
    assert main_window._btn_optimizer_graph.isEnabled() is True


@pytest.mark.parametrize("preset_format", ("current", "legacy"))
def test_preset_reference_path_boundary_preserves_completed_report(
    main_window, preset_format,
):
    result = _seed_completed_report(main_window)
    main_window._ref_source_path = "old-reference-path"
    preset = dict(main_window._preset_dict())
    if preset_format == "current":
        preset["ref_source_path"] = "new-reference-path"
    else:
        for name in (
            "ref_custom_enabled", "ref_source_mode", "ref_source_path",
            "ref_start", "ref_end", "ref_step",
        ):
            preset.pop(name, None)
        preset.update({
            "ref_avg_enabled": False,
            "ref_avg_n_frames": 10,
            "ref_avg_start_offset": 0,
        })

    main_window._apply_preset(preset)

    assert main_window._popt_stage2_result is result
    assert main_window._btn_optimizer_graph.isEnabled() is True
    expected = "new-reference-path" if preset_format == "current" else None
    assert main_window._ref_source_path == expected


def test_project_load_start_clears_old_optimizer_report(
    main_window, monkeypatch,
):
    from src.gui import app_window as module

    class _Signal:
        def connect(self, _callback):
            return None

    class _LoadWorker:
        def __init__(self, *_args, **_kwargs):
            self.loaded = _Signal()
            self.failed = _Signal()
            self.finished = _Signal()
            self.progress = _Signal()
            self.started = False

        def start(self):
            self.started = True

        def isRunning(self):
            return False

    monkeypatch.setattr(module, "_ProjectLoadWorker", _LoadWorker)
    monkeypatch.setattr(main_window, "_begin_io_busy", lambda *_args: None)
    _seed_completed_report(main_window)

    main_window._load_project_path("replacement.dicproj")

    assert main_window._popt_stage2_result is None
    assert main_window._btn_optimizer_graph.isEnabled() is False
    assert main_window._io_thread.started is True
    main_window._io_thread = None


@pytest.mark.parametrize("mutation", ("preset", "roi"))
def test_running_scope_mutation_poisons_and_discards_entire_generation(
    main_window, mutation,
):
    _seed_completed_report(main_window)
    worker, generation = _activate_optimizer_dispatch(main_window)
    if mutation == "preset":
        main_window._apply_preset(dict(main_window._preset_dict()))
    else:
        main_window._image_size = (100, 120)
        main_window._on_roi_picked_from_view(5, 6, 70, 60)

    assert main_window._optimizer_run_scope_dirty is True
    assert main_window._popt_stage2_result is None

    # Late signals from the invalidated worker cannot restore its results.
    main_window._on_popt_staged_report(object(), worker, generation)
    main_window._on_popt_stage2_full_result(
        _saved_stage2_result(), worker, generation)
    main_window._on_popt_done(worker, generation)
    worker.running = False
    assert main_window._popt_stage2_result is None
    assert getattr(main_window, "_popt_staged_report", None) is None
    assert main_window._btn_optimizer_graph.isEnabled() is False
    main_window._on_popt_finished(worker, generation)
    assert main_window._popt_worker is None


def test_window_invalidation_rejects_all_late_optimizer_signals(
    main_window, monkeypatch,
):
    """isRunning=False is still active until identity-checked finished."""
    _seed_completed_report(main_window)
    worker, generation = _activate_optimizer_dispatch(
        main_window, running=False)
    critical_calls = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda *args, **kwargs: critical_calls.append((args, kwargs)),
    )

    main_window._invalidate_optimizer_authority()
    assert main_window._optimizer_run_scope_dirty is True
    assert main_window._popt_worker is worker
    assert main_window._is_busy() is True

    # Every payload dispatch from this invalidated generation is ignored, even
    # though the thread body has already returned.
    main_window._on_popt_progress(99, 100, worker, generation)
    main_window._on_popt_phase("subset_sweep", "subset=9", worker, generation)
    main_window._on_popt_staged_report(object(), worker, generation)
    main_window._on_popt_stage2_full_result(
        _saved_stage2_result(), worker, generation)
    main_window._on_popt_done(worker, generation)
    main_window._on_popt_error("late error", worker, generation)

    assert main_window._popt_stage2_result is None
    assert getattr(main_window, "_popt_staged_report", None) is None
    assert main_window._btn_optimizer_graph.isEnabled() is False
    assert main_window._popt_progress.value() != 99
    assert critical_calls == []

    # Only the current finished signal may release the pending worker and UI,
    # and doing so must not revive the invalidated generation.
    main_window._on_popt_finished(worker, generation)
    assert worker.deleted is True
    assert main_window._popt_worker is None
    assert main_window._popt_active_generation is None
    assert main_window._popt_stage2_result is None


def test_terminal_optimizer_window_refuses_rerun_and_all_load_boundaries(
    main_window, tmp_path, monkeypatch,
):
    worker, generation = _activate_optimizer_dispatch(
        main_window, running=False)
    initial_counter = main_window._popt_generation_counter
    preset_path = tmp_path / "preset.json"
    preset_path.write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        main_window, "_apply_preset",
        lambda value: calls.append(("preset", value)),
    )
    monkeypatch.setattr(
        main_window, "_build_loader_from_inputs",
        lambda path: calls.append(("media", path)),
    )
    monkeypatch.setattr(
        main_window, "_begin_io_busy",
        lambda *args: calls.append(("project", args)),
    )

    main_window._toggle_practical_opt()
    main_window._load_preset_path(preset_path)
    main_window._load_project_path(str(tmp_path / "replacement.dicproj"))
    main_window._load_media_path(tmp_path)

    assert calls == []
    assert main_window._popt_worker is worker
    assert main_window._popt_active_generation == generation
    assert main_window._popt_generation_counter == initial_counter

    main_window._on_popt_finished(worker, generation)
    assert main_window._popt_worker is None


def test_stale_optimizer_signals_and_finished_cannot_mutate_new_generation(
    main_window, monkeypatch,
):
    """Old queued dispatches cannot cross into a later worker generation."""
    old_worker, old_generation = _activate_optimizer_dispatch(main_window)
    old_worker.running = False
    main_window._on_popt_finished(old_worker, old_generation)
    assert main_window._popt_worker is None

    new_worker, new_generation = _activate_optimizer_dispatch(main_window)
    assert new_generation > old_generation
    main_window._set_popt_running_ui(True)
    main_window._popt_btn_run.setText("new generation active")
    new_report = object()
    main_window._on_popt_staged_report(
        new_report, new_worker, new_generation)
    main_window._popt_progress.setRange(0, 10)
    main_window._popt_progress.setValue(2)
    status_before = main_window._popt_status.text()
    critical_calls = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda *args, **kwargs: critical_calls.append((args, kwargs)),
    )

    main_window._on_popt_progress(
        10, 10, old_worker, old_generation)
    main_window._on_popt_phase(
        "subset_sweep", "subset=9", old_worker, old_generation)
    main_window._on_popt_staged_report(
        object(), old_worker, old_generation)
    main_window._on_popt_stage2_full_result(
        _saved_stage2_result(), old_worker, old_generation)
    main_window._on_popt_done(old_worker, old_generation)
    main_window._on_popt_error(
        "old error", old_worker, old_generation)
    main_window._on_popt_finished(old_worker, old_generation)

    assert main_window._popt_worker is new_worker
    assert main_window._popt_active_generation == new_generation
    assert main_window._popt_staged_report is new_report
    assert main_window._popt_stage2_result is None
    assert main_window._popt_progress.value() == 2
    assert main_window._popt_status.text() == status_before
    assert main_window._popt_btn_run.text() == "new generation active"
    assert critical_calls == []
    assert main_window._tabs_panel.isTabEnabled(1) is True
    assert main_window._spin_frame_start.isEnabled() is False

    # The current generation still dispatches normally and is the only one
    # that runs the final cleanup and re-enables the controls.
    main_window._on_popt_progress(
        3, 10, new_worker, new_generation)
    assert main_window._popt_progress.value() == 3
    new_worker.running = False
    main_window._on_popt_finished(new_worker, new_generation)
    assert new_worker.deleted is True
    assert main_window._popt_worker is None
    assert main_window._popt_active_generation is None
    assert main_window._spin_frame_start.isEnabled() is True


def test_preset_file_load_is_refused_while_optimizer_runs(
    main_window, tmp_path, monkeypatch,
):
    class _Running:
        def isRunning(self):
            return True

    path = tmp_path / "preset.json"
    path.write_text("{}", encoding="utf-8")
    called = []
    monkeypatch.setattr(
        main_window, "_apply_preset", lambda value: called.append(value))
    main_window._popt_worker = _Running()

    main_window._load_preset_path(path)

    assert called == []
    main_window._popt_worker = None


def test_imageloader_get_frame_random_access(sample_folder):
    loader = ImageLoader.from_folder(str(sample_folder))
    n = loader.total_frames()
    assert n >= 5
    # fetched in order
    f0 = loader.get_frame(0)
    f3 = loader.get_frame(3)
    assert f0 is not None and f3 is not None
    assert f0.shape == f3.shape
    # out of range
    assert loader.get_frame(-1) is None
    assert loader.get_frame(n + 5) is None
    # different indices are different frames (the synthetic data is a translation)
    assert not np.array_equal(f0, f3)
    loader.close()


def test_imageloader_with_range_get_frame(sample_folder):
    """The range setting is also reflected in get_frame."""
    loader = ImageLoader(str(sample_folder), start=2, end=5, step=1)
    assert loader.total_frames() == 3  # frames 2,3,4
    f = loader.get_frame(0)  # -> original index 2
    assert f is not None
    loader.close()


def test_playback_controller_basic(sample_folder, app):
    """Basic PlaybackController behavior: setting the index / stepping / toggling playback."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    assert pc.total() == 6
    pc.set_index(2)
    assert pc.index() == 2
    pc.step(1)
    assert pc.index() == 3
    pc.step(-2)
    assert pc.index() == 1
    pc.set_index(99)  # clamped
    assert pc.index() == 5
    pc.set_index(-99)
    assert pc.index() == 0
    assert not pc.is_playing()
    pc.play()
    assert pc.is_playing()
    pc.pause()
    assert not pc.is_playing()
    loader.close()


def test_playback_controller_speed_skip(sample_folder):
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    pc.set_speed(2.0)
    assert pc.speed() == 2.0
    pc.set_skip(5)
    assert pc.skip() == 5
    pc.set_speed(0.001)  # Free input is not silently clamped.
    assert pc.speed() == 0.001
    loader.close()


def test_playback_controller_effective_step_within_cap(sample_folder, app):
    """The requested skip is used when the playback rate stays within its cap."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    pc.set_fps_target(30.0)
    pc.set_speed(1.0)
    pc.set_skip(1)
    pc.play()
    # target_rate = 30 x 1 x 1 = 30 fps, at or below MAX_TICK_FPS=60 -> step=1
    assert pc.effective_step() == 1
    pc.pause()
    loader.close()


def test_playback_controller_effective_step_auto_increased_when_capped(
    sample_folder, app
):
    """When target_rate (= fps x speed x skip) exceeds MAX_TICK_FPS,
    effective_step is increased automatically, bringing the effective playback rate closer to target."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    # scenario 1: high-fps source + speed=1 -> target=2000fps > 60 cap
    pc.set_fps_target(2000.0)
    pc.set_speed(1.0)
    pc.set_skip(1)
    pc.play()
    # effective_step ≈ round(2000 / 60) = 33
    assert pc.effective_step() >= 30
    assert pc.effective_step() <= 35
    pc.pause()
    # scenario 2: with speed=10, target=20000fps -> step ~ 333
    pc.set_speed(10.0)
    pc.play()
    assert pc.effective_step() >= 300
    assert pc.effective_step() <= 350
    pc.pause()
    loader.close()


def test_playback_controller_effective_step_is_current_while_stopped(
    sample_folder, app
):
    """The step shown beside the playback settings must not wait for playback."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    assert not pc.is_playing()
    pc.set_fps_target(2000.0)
    pc.set_speed(1.0)
    pc.set_skip(1)
    assert 30 <= pc.effective_step() <= 35
    pc.set_fps_target(30.0)
    assert pc.effective_step() == 1
    assert not pc.is_playing()
    loader.close()


def test_playback_controller_predicted_duration(sample_folder, app):
    """Nominal sequence duration follows frame count, source FPS, and speed."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    n = pc.total()
    # speed=1, skip=1, fps=2000 → wall-clock = n/2000
    pc.set_fps_target(2000.0)
    pc.set_speed(1.0)
    pc.set_skip(1)
    expected = n / 2000.0
    assert abs(pc.predicted_duration_sec() - expected) < 0.001
    # speed=0.4 -> 2.5x longer
    pc.set_speed(0.4)
    expected_slow = n / (2000.0 * 0.4)
    assert abs(pc.predicted_duration_sec() - expected_slow) < 0.001
    loader.close()


def test_playback_controller_effective_out_fps(sample_folder, app):
    """Effective output rate uses the same calculation as video export."""
    from src.gui.widgets import PlaybackController
    from src.core.video_exporter import compute_playback_rate
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    pc.set_fps_target(2000.0)
    pc.set_speed(0.4)
    pc.set_skip(1)
    rate = compute_playback_rate(
        base_fps=2000.0, speed_multiplier=0.4, skip=1, max_rate_fps=60.0
    )
    assert pc.effective_out_fps() == rate["out_fps"]
    loader.close()


def test_playback_controller_speed_increases_computed_frame_step(sample_folder, app):
    """A tenfold speed increase raises the computed frame step by about tenfold."""
    from src.gui.widgets import PlaybackController
    loader = ImageLoader.from_folder(str(sample_folder))
    pc = PlaybackController(loader)
    pc.set_fps_target(2000.0)
    pc.set_skip(1)
    # effective_step changes by roughly 10x between speed=1 and speed=10
    pc.set_speed(1.0)
    pc.play()
    step_at_1x = pc.effective_step()
    pc.pause()
    pc.set_speed(10.0)
    pc.play()
    step_at_10x = pc.effective_step()
    pc.pause()
    # step also grows by roughly 8-12x for a 10x speed increase (including integer rounding error)
    ratio = step_at_10x / max(1, step_at_1x)
    assert 8.0 <= ratio <= 12.0, (
        f"speed=1 → step={step_at_1x}, speed=10 → step={step_at_10x}, "
        f"ratio={ratio} expected ≈10"
    )
    loader.close()


def test_main_window_playback_wired(main_window, sample_folder, app):
    """Loading via the loader enables the playback UI, and slider operation updates the frame."""
    from PySide6.QtTest import QTest

    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    assert main_window._playback is not None
    assert main_window._slider_frame.isEnabled()
    assert main_window._btn_play.isEnabled()
    assert main_window._slider_frame.maximum() == main_window._loader.total_frames() - 1

    # slider operation -> display frame updates
    delivered_indices = []
    main_window._playback.frame_changed.connect(
        lambda index, _frame: delivered_indices.append(index))
    main_window._slider_frame.setValue(3)
    # The background loader publishes asynchronously. Check the completed frame,
    # not the counter before the requested image has reached the GUI thread.
    deadline = time.monotonic() + 5.0
    while 3 not in delivered_indices and time.monotonic() < deadline:
        QTest.qWait(5)
    assert 3 in delivered_indices
    assert main_window._playback.index() == 3
    # frame counter display
    assert "フレーム 3" in main_window._lbl_playback_pos.text()


def test_main_window_step_buttons(main_window, sample_folder, app):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._pb_set_index(2)
    main_window._pb_step(+1)
    assert main_window._playback.index() == 3
    main_window._pb_step(-2)
    assert main_window._playback.index() == 1
    main_window._pb_to_end()
    assert main_window._playback.index() == 5


def test_main_window_speed_combo(main_window, sample_folder, app):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._combo_speed.setCurrentText("2.0x")
    assert main_window._playback.speed() == 2.0
    main_window._combo_speed.setCurrentText("0.25x")
    assert main_window._playback.speed() == 0.25


def test_busy_overlay_show_hide(main_window, app):
    """BusyOverlay show/progress-update/hide (logical state)."""
    bo = main_window._busy
    assert bo is not None
    bo.show_busy("テスト中…", percent=0, sub="開始")
    app.processEvents()
    assert bo.is_active()
    bo.update_progress(50, sub="50% 進行中")
    app.processEvents()
    bo.hide_busy()
    app.processEvents()
    assert not bo.is_active()


def test_busy_overlay_indeterminate(main_window, app):
    bo = main_window._busy
    bo.show_busy_indeterminate("不確定処理…")
    app.processEvents()
    assert bo.is_active()
    bo.hide_busy()
    assert not bo.is_active()


def test_roi_pick_button_exists(main_window):
    assert main_window._btn_roi_pick is not None
    assert main_window._btn_roi_pick.text() == "矩形選択"
    assert main_window._btn_roi_full is not None


def test_roi_picked_from_view(main_window, sample_folder, app):
    """The spinbox updates when ROI coordinates arrive from ZoomGraphicsView."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    # simulate: rectangle selection completed
    main_window._on_roi_picked_from_view(10, 20, 50, 40)
    assert main_window._spin_roi_x.value() == 10
    assert main_window._spin_roi_y.value() == 20
    assert main_window._spin_roi_w.value() == 50
    assert main_window._spin_roi_h.value() == 40
    assert main_window._chk_roi.isChecked() is False  # the auto-check happens via _start_roi_pick


def test_roi_full_image_button(main_window, sample_folder, app):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._set_roi_full_image()
    h, w = main_window._image_size
    assert main_window._chk_roi.isChecked() is True
    assert main_window._spin_roi_w.value() == w
    assert main_window._spin_roi_h.value() == h


def test_project_roi_equal_to_startup_size_is_not_replaced(
    main_window, monkeypatch, app,
):
    frame = np.zeros((700, 800), dtype=np.uint8)
    main_window._apply_preset({
        "roi_enabled": True,
        "roi": [0, 0, 640, 480],
    })
    main_window._loader = SimpleNamespace(
        first_frame=lambda: frame, close=lambda: None,
    )
    monkeypatch.setattr(main_window, "_update_display", lambda: None)

    main_window._preview_first_frame()

    assert main_window._spin_roi_w.value() == 640
    assert main_window._spin_roi_h.value() == 480


def test_roi_select_mode_toggles_drag_mode(main_window, sample_folder, app):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._start_roi_pick()
    assert main_window._viewport.is_roi_select_mode()
    # release
    main_window._viewport.set_roi_select_mode(False)
    assert not main_window._viewport.is_roi_select_mode()


def test_practical_opt_default_subset_sweep_config(main_window):
    from src.core.optimizer_stage12 import Stage12Config
    from src.core.optimizer_stage12_settings import SubsetComparisonSettings

    config = main_window._build_practical_opt_config()

    # v1.5.7 aligned the optimizer lower bound with the 9 px analysis limit.
    assert config == SubsetComparisonSettings(
        subset_min=9, subset_max=49, subset_step=2, uniform_n_frames=64)
    sizes = Stage12Config(
        subset_min=config.subset_min, subset_max=config.subset_max,
        subset_step=config.subset_step).subset_sizes()
    assert sizes == tuple(range(9, 50, 2))


def test_practical_opt_uses_frame_step_and_current_params(
    main_window, sample_folder, monkeypatch,
):
    from src.gui import app_window as aw
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()

    class _FakeSignal:
        def connect(self, slot):
            self.slot = slot

    captured = {}

    class _FakeWorker:
        def __init__(
            self, loader, roi, config, parent=None, base_params=None,
            fps=0.0, checkpoint_root=None,
        ):
            captured.update(
                loader=loader,
                roi=roi,
                config=config,
                parent=parent,
                base_params=base_params,
                fps=fps,
                checkpoint_root=checkpoint_root,
            )
            for name in (
                "progress", "done", "phase", "staged_report", "error",
                "stage2_full_result", "stage2_no_recommendation_result",
                "finished",
            ):
                setattr(self, name, _FakeSignal())

        def isRunning(self):
            return False

        def start(self):
            captured["started"] = True

        def stop(self):
            pass

    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_frame_start.setValue(1)
    main_window._spin_frame_end.setValue(6)
    main_window._spin_frame_step.setValue(3)
    main_window._spin_disp_smooth.setValue(1.25)
    main_window._chk_correction.setChecked(True)
    main_window._spin_corr_threshold.setValue(3.25)
    loader = main_window._loader

    def _with_range(*, start, end, step):
        captured["range"] = (start, end, step)
        return loader

    monkeypatch.setattr(loader, "with_range", _with_range)
    monkeypatch.setattr(aw, "_PracticalOptWorker", _FakeWorker)

    main_window._toggle_practical_opt()
    assert captured["range"] == (1, 6, 3)
    assert captured["base_params"].displacement_smoothing_sigma == pytest.approx(1.25)
    assert captured["base_params"].step_size == main_window._spin_step.value()
    assert captured["checkpoint_root"].name == "resume"
    assert captured["started"] is True
    assert main_window._popt_progress.minimum() == 0
    assert main_window._popt_progress.maximum() == 0
    assert main_window._tabs_panel.isTabEnabled(1) is True
    assert main_window._tabs_panel.isTabEnabled(2) is True
    assert main_window._spin_frame_start.isEnabled() is False
    assert main_window._spin_subset.isEnabled() is False
    assert main_window._popt_btn_run.isEnabled() is True
    worker = main_window._popt_worker
    generation = main_window._popt_active_generation
    assert worker is not None and generation is not None
    main_window._on_popt_finished(worker, generation)
    assert main_window._spin_frame_start.isEnabled() is True
    assert main_window._spin_subset.isEnabled() is True


def test_practical_opt_worker_closes_scoped_loader(app, monkeypatch):
    from src.core import optimizer_stage12
    from src.core.optimizer_stage12_settings import SubsetComparisonSettings
    from src.gui.app_window import _PracticalOptWorker

    class _Loader:
        closed = False

        def close(self):
            self.closed = True

    class _FailingOptimizer:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            raise RuntimeError("synthetic comparison failure")

    monkeypatch.setattr(optimizer_stage12, "Stage12Optimizer", _FailingOptimizer)
    loader = _Loader()
    worker = _PracticalOptWorker(loader, None, SubsetComparisonSettings())
    errors = []
    worker.error.connect(errors.append)
    worker.run()
    assert loader.closed is True
    assert len(errors) == 1


def test_cancelled_practical_opt_never_displays_recommendation(main_window):
    worker, generation = _activate_optimizer_dispatch(main_window)
    main_window._popt_stage2_result = _saved_stage2_result()
    main_window._popt_cancel_requested = True
    main_window._on_popt_done(worker, generation)
    assert main_window._popt_stage2_result is None
    # Nothing was saved before the stop, so the status says only that.
    assert main_window._popt_status.text() == i18n.tr(
        "最適化を停止しました。再利用できる途中結果はまだ保存されていません。"
    )
    worker.running = False
    main_window._on_popt_finished(worker, generation)
    assert main_window._btn_optimizer_graph.isEnabled() is False


def test_cancelled_practical_opt_with_saved_progress_says_it_is_not_recommended(
        main_window):
    worker, generation = _activate_optimizer_dispatch(main_window)
    main_window._popt_stage2_result = _saved_stage2_result()
    main_window._popt_cancel_requested = True
    main_window._popt_checkpoint_saved_pairs = 128
    main_window._popt_checkpoint_saved_chunks = 2
    main_window._on_popt_done(worker, generation)
    assert main_window._popt_stage2_result is None
    assert main_window._popt_status.text() == i18n.tr(
        "最適化を停止しました。途中結果は推奨していません。"
        "完了済みの {pairs} 画像組（{chunks}区間）は、"
        "入力画像と設定が同じ場合だけ次回に再利用します。"
    ).format(pairs=128, chunks=2)
    worker.running = False
    main_window._on_popt_finished(worker, generation)
    assert main_window._btn_optimizer_graph.isEnabled() is False


def test_media_replacement_is_rejected_while_optimizer_runs(
    main_window, tmp_path, monkeypatch,
):
    class _Running:
        def isRunning(self):
            return True

    called = {}
    main_window._popt_worker = _Running()
    monkeypatch.setattr(
        main_window, "_build_loader_from_inputs",
        lambda path: called.setdefault("built", path),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._load_media_path(tmp_path)
    assert "built" not in called
    main_window._popt_worker = None


def test_optimization_runs_in_thread(
        main_window, sample_folder, app, monkeypatch, tmp_path_factory):
    """A no-recommendation comparison stays inspectable and non-applicable."""

    from pathlib import Path

    from src.core import simple_optimizer_stage2 as stage2
    from src.gui import app_window

    # The window saves the finished comparison report (and its resume records)
    # under <app folder>/output/simple_optimizer.  Send both to a temporary
    # folder so this test leaves nothing in the output folder of the
    # installation that runs it.
    redirected_root = tmp_path_factory.mktemp("app-output")
    real_workspace_output_path = app_window._workspace_output_path
    monkeypatch.setattr(
        app_window,
        "_workspace_output_path",
        lambda _project_root, *parts: real_workspace_output_path(
            redirected_root, *parts),
    )
    real_report_dir = (
        Path(app_window.__file__).resolve().parents[2]
        / "output" / "simple_optimizer")
    real_reports_before = set(real_report_dir.glob(f"{sample_folder.name}_*"))

    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_step.setValue(20)
    # Keep the preliminary image work small.  The full-recording stage and its
    # plateau contract have dedicated tests; this GUI test verifies threading
    # and delivery of the preliminary diagnostic report.
    main_window._popt_subset_min.setValue(11)
    main_window._popt_subset_max.setValue(11)
    main_window._popt_subset_step.setValue(4)
    main_window._popt_uniform_n.setValue(5)
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, _title, message: errors.append(str(message)),
    )
    monkeypatch.setattr(
        stage2, "run_stage2_full_recording", lambda *_args, **_kwargs: object())

    main_window._toggle_practical_opt()
    assert main_window._popt_worker is not None
    main_window._popt_worker.wait(20000)
    # QThread.wait() only waits for the worker thread.  Its queued GUI signals
    # can still be pending, so drain the event queue until the finished slot
    # releases the worker instead of assuming one processEvents() call is
    # sufficient on every machine.
    deadline = time.monotonic() + 2.0
    while main_window._popt_worker is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not errors, errors
    report = main_window._popt_staged_report
    assert report is not None
    assert tuple(report.subset_results)
    # A completed comparison with no provisional recommendation is still a
    # result: the user may inspect every measured subset, but cannot apply one
    # as a recommendation or advance to the next optimization stage.
    assert main_window._btn_optimizer_graph.isEnabled()
    assert main_window._btn_optimizer_graph.text() == "比較結果を見る"
    assert "推奨なし" in main_window._popt_status.text()
    # The auto-saved report went to the temporary folder, and nothing new
    # appeared in the real output folder.
    saved = sorted(
        path for path in (redirected_root / "output" / "simple_optimizer").glob(
            f"{sample_folder.name}_*")
        if (path / "result.json").is_file())
    assert len(saved) == 1, saved
    assert main_window._popt_stage2_bundle_dir == saved[0]
    assert set(real_report_dir.glob(f"{sample_folder.name}_*")) == (
        real_reports_before)


def test_render_stride_auto_uses_subset_to_grid_ratio(main_window, app):
    """Automatic drawing stride follows the rounded subset-to-grid spacing ratio."""
    # computed from the GUI values while no analysis is running
    main_window._spin_subset.setValue(21)
    main_window._spin_step.setValue(5)
    main_window._spin_render_stride.setValue(0)
    s = main_window._render_stride()
    assert s == round(21 / 5), f"expected stride={round(21/5)}, got {s}"

    # a different combination
    main_window._spin_subset.setValue(41)
    main_window._spin_step.setValue(20)
    s = main_window._render_stride()
    assert s == round(41 / 20)

    # manual override takes priority
    main_window._spin_render_stride.setValue(7)
    assert main_window._render_stride() == 7


def test_only_moving_subsets_filter_present(main_window):
    """UI for the moving-subsets-only filter is provided."""
    assert hasattr(main_window, "_chk_only_moving")
    assert hasattr(main_window, "_spin_move_threshold")
    assert main_window._chk_only_moving.isChecked() is False  # OFF by default
    assert main_window._spin_move_threshold.value() == 1.0


def test_icon_present_and_loadable():
    """The app icon loads in Qt, preferring the multi-resolution ICO file."""
    from pathlib import Path
    from PySide6.QtGui import QIcon
    from src.main import ICON_PATH

    repo_root = Path(__file__).resolve().parent.parent
    ico, png = repo_root / "icon.ico", repo_root / "icon.png"
    # priority: icon.ico if present, otherwise icon.png
    expected = ico if ico.exists() else png
    assert ICON_PATH == expected, f"unexpected icon path: {ICON_PATH}"
    assert ICON_PATH.exists(), "the application icon is missing from the repository root"
    assert png.exists(), "icon.png がリポジトリ直下に存在しない（フォールバック用）"
    icon = QIcon(str(ICON_PATH))
    assert not icon.isNull(), "QIcon がアイコンを読み込めない"
    assert len(icon.availableSizes()) >= 1


def test_iter_all_subset_indices_covers_full_grid():
    """The index iterator yields every cell in a 20-by-200 grid.
    """
    from src.gui.app_window import MainWindow
    pairs = list(MainWindow._iter_all_subset_indices(20, 200))
    assert len(pairs) == 20 * 200, "全セルが yield されない"
    # reaches the edge
    assert (0, 0) in pairs
    assert (19, 199) in pairs




def test_grid_sigma_reduces_coarsely_sampled_bump_peak_more():
    """At sigma=5 grid cells, a sampled Gaussian bump loses more peak amplitude
    with 20-pixel spacing than with 5-pixel spacing.
    """
    from src.core.dic_engine import smooth_field_preserve_gradient

    width_px = 600
    center_px = width_px // 2

    def _sampled_bump(step_px):
        x = np.arange(0, width_px, step_px, dtype=np.float64)
        profile = 15.0 * np.exp(
            -((x - center_px) ** 2) / (2.0 * 25.0 ** 2)
        )
        return np.repeat(profile.astype(np.float32)[None, :], 20, axis=0)

    fine = smooth_field_preserve_gradient(_sampled_bump(5), sigma=5.0)
    coarse = smooth_field_preserve_gradient(_sampled_bump(20), sigma=5.0)

    assert np.all(np.isfinite(fine))
    assert np.all(np.isfinite(coarse))
    peak_fine = float(np.max(fine))
    peak_coarse = float(np.max(coarse))
    assert 10.0 < peak_fine < 11.5
    assert 3.0 < peak_coarse < 4.5
    assert peak_coarse < 0.5 * peak_fine


def test_subpixel_tplmatch_detects_subpixel_shift():
    """Whether TplMatch can pick up a sub-pixel shift."""
    rng = np.random.default_rng(0)
    ref = (rng.random((128, 128)) * 255).astype(np.uint8)
    # create a 0.5 px shift with warpAffine
    M = np.float32([[1, 0, 0.5], [0, 1, 0.3]])
    cur = cv2.warpAffine(ref, M, (128, 128))
    from src.core.dic_engine import DICEngine, DICParameters
    eng = DICEngine(DICParameters(subset_size=21, step_size=20, search_range=10,
                                   method='TplMatch'))
    eng.set_reference_image(ref)
    res = eng.process_frame(cur)
    u_med = float(np.nanmedian(res.u))
    v_med = float(np.nanmedian(res.v))
    # with integers only, the result can only be 0 or 1. once sub-pixel, it approaches ~0.5
    assert 0.2 < u_med < 0.9, f'u median {u_med} should be near 0.5'
    assert 0.05 < v_med < 0.6, f'v median {v_med} should be near 0.3'




def test_colorbar_range_boxes_are_always_enabled(main_window):
    """The min/max boxes take a typed range for the shown field at any time."""
    assert main_window._spin_cbar_min.isEnabled()
    assert main_window._spin_cbar_max.isEnabled()


def test_field_range_persists_across_frames(main_window, sample_folder, app, monkeypatch):
    """The field's range comes from all results, so switching the frame keeps it."""
    from PySide6.QtTest import QTest

    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()
    assert main_window._selected_display_mode() == "heatmap_raw"
    key = main_window._selected_overlay_key()
    results = main_window._active_results()
    expected = main_window._resolve_overlay_range(getattr(results[0], key), key)
    assert expected is not None

    # move to different frames with the slider
    for frame in (2, 4):
        main_window._slider_frame.setValue(frame)
        deadline = time.monotonic() + 5.0
        while ((main_window._presented_frame_index != frame
                or main_window._pending_playback_display is not None)
               and time.monotonic() < deadline):
            QTest.qWait(5)
        assert main_window._presented_frame_index == frame
        # The boxes show five decimals.
        shown = (main_window._spin_cbar_min.value(), main_window._spin_cbar_max.value())
        assert shown == pytest.approx(expected, abs=1e-5), "the range must not follow the frame"
        assert main_window._color_limit_overrides == {}


def test_sidebar_uses_tabs(main_window):
    """The sidebar is a QTabWidget with six named tabs."""
    from PySide6.QtWidgets import QTabWidget
    assert hasattr(main_window, "_tabs_panel")
    assert isinstance(main_window._tabs_panel, QTabWidget)
    assert main_window._tabs_panel.count() == 6
    titles = [main_window._tabs_panel.tabText(i)
              for i in range(main_window._tabs_panel.count())]
    assert "画像処理" in titles
    assert "入力" in titles
    assert "解析設定" in titles
    assert "最適化" in titles
    assert "実行" in titles
    assert "ヘルプ" in titles
    # the imaging tab is leftmost (left of Input)
    assert titles[0] == "画像処理"
    assert titles[1] == "入力"


def test_sidebar_tab_bar_fits_within_allowed_maximum_width(main_window, app):
    """The tab bar can fit within the sidebar's maximum width; current-width overflow is not checked."""
    main_window.show()
    app.processEvents()
    tabbar = main_window._tabs_panel.tabBar()
    sidebar = main_window._tabs_panel.parentWidget()
    assert tabbar.sizeHint().width() <= sidebar.maximumWidth()


def test_frame_update_keeps_the_result_link_current(main_window, sample_folder, app, monkeypatch):
    """Frame/result-link display updates without an exception at three indices."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(8)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()
    # draws without raising at an arbitrary playback position
    for idx in range(min(3, main_window._loader.total_frames())):
        main_window._playback._index = -1  # force a re-emit
        main_window._playback.set_index(idx)
        app.processEvents()


def test_status_shows_analyzed_subset_size(main_window, sample_folder, app, monkeypatch):
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(8)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    txt = main_window._lbl_status_backend.text()
    assert "サブセット 15px" in txt
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()


def test_mudic_start_status_uses_mesh_settings(main_window, sample_folder, app, monkeypatch):
    from src.core.dic_engine import DICParameters
    from src.gui.app_window import AnalysisThread

    w = main_window
    w._loader = ImageLoader.from_folder(str(sample_folder))
    w._post_load()
    params = DICParameters(method="muDIC", n_elements_x=6, n_elements_y=7,
                           b_spline_order=2, mudic_seed=9, subset_size=33)
    monkeypatch.setattr(w, "_build_current_params", lambda **kw: params)
    # This test reads the launch status without requiring the optional solver.
    monkeypatch.setattr(AnalysisThread, "run", lambda self: self.analysis_done.emit(False))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    w._start_dic_analysis()
    text = w._lbl_status_backend.text()
    assert "muDIC" in text and "制御点 6×7" in text and "B-spline 2次" in text
    assert "各軸の評価点数 9" in text and "サブセット" not in text and "探索幅" not in text
    assert w._thread.wait(15000)
    app.processEvents()


def test_help_dialog_simple_and_detailed(main_window, app):
    main_window._show_help(initial="simple")
    assert main_window._help_dialog is not None
    assert main_window._help_dialog._tabs.currentIndex() == 0
    main_window._help_dialog.show_tab("detailed")
    assert main_window._help_dialog._tabs.currentIndex() == 1
    main_window._help_dialog.close()


def test_help_buttons_exist(main_window):
    assert main_window._btn_help_simple is not None
    assert main_window._btn_help_detailed is not None
    assert main_window._btn_help_simple.text() == "簡易マニュアル"
    assert main_window._btn_help_detailed.text() == "詳細マニュアル"


def test_help_text_constants_have_content():
    from src.gui.help_text import SIMPLE_MANUAL, DETAILED_MANUAL
    # the simple manual contains the key keywords
    assert "解析開始" in SIMPLE_MANUAL
    assert "サブセット" in SIMPLE_MANUAL
    # The manual explains the saved project format.
    assert "プロジェクト" in SIMPLE_MANUAL
    assert ".dicproj" in DETAILED_MANUAL
    assert "プロジェクト保存" in DETAILED_MANUAL
    # The manual identifies the subset-center marker.
    assert "サブセット中心" in DETAILED_MANUAL
    # The manual distinguishes raw and corrected display modes.
    # a two-mode layout: "tracked position" (raw DIC) and "corrected" (after the post-processing pipeline)
    assert "追跡位置" in DETAILED_MANUAL
    assert "補正後" in DETAILED_MANUAL
    # The user manual must identify the implemented detector rather than presenting
    # it as the published Universal Median Test itself.
    assert "<b>近傍中央値判定</b>" in DETAILED_MANUAL
    assert "Universal Median TestまたはNormalized Median Testそのものではありません" in DETAILED_MANUAL
    assert "局所多項式" in DETAILED_MANUAL
    # Match complete h2 headings so incidental body text cannot satisfy the check.
    for section in [
        "<h2>目次</h2>",
        "<h2>1. 概要</h2>",
        "<h2>2. 入力データ</h2>",
        "<h2>3. 範囲・スケール</h2>",
        "<h2>4. 参照画像の作成</h2>",
        "<h2>5. 解析範囲（ROI）</h2>",
        "<h2>6. DIC パラメータ</h2>",
        "<h2>7. サブピクセル補間</h2>",
        "<h2>8. muDIC パラメータ<b>【研究モード限定】</b></h2>",
        "<h2>9. 最適化</h2>",
        "<h2>10. 実行</h2>",
        "<h2>11. 出力</h2>",
        "<h2>12. 保存の使い分け</h2>",
        "<h2>13. 表示モード</h2>",
        "<h2>14. 相関しきい値と色分け</h2>",
        "<h2>15. 後処理 / 補正</h2>",
        "<h2>16. 時系列フィルタ</h2>",
        "<h2>17. 相関重み付き時系列推定<b>【研究モード限定】</b></h2>",
        "<h2>18. 非圧縮仮定モード<b>【研究モード限定】</b></h2>",
        "<h2>19. カラーバー</h2>",
        "<h2>20. ズームと表示設定</h2>",
        "<h2>21. 最適化結果</h2>",
        "<h2>22. ステータスバーとメニュー</h2>",
        "<h2>23. 解析前の画像処理</h2>",
        "<h2>24. 一括解析</h2>",
        "<h2>25. 計算装置</h2>",
        "<h2>26. 設定メニュー</h2>",
        "<h2>27. キーボードとマウスの操作</h2>",
        "<h2>28. ログファイル</h2>",
        "<h2>29. 解析条件の決め方</h2>",
        "<h2>30. トラブルシューティング</h2>",
        "<h2>31. 解析方法名の対応</h2>",
        "<h2 id=\"gui-labels\">付録A: 画面の表示名</h2>",
        "<h2>付録B: 用語集</h2>",
    ]:
        assert section in DETAILED_MANUAL, f"missing section: {section}"


def test_display_modes_present(main_window):
    from src.gui.app_window import DISPLAY_MODES
    values = [main_window._combo_display_mode.itemData(i)
              for i in range(main_window._combo_display_mode.count())]
    expected = {
        value for value in DISPLAY_MODES.values()
        if value not in {
            "heatmap_temporal_p", "heatmap_corrected",
            "subset_corrected", "heatmap_filtered",
        }
    }
    assert set(values) == expected


def test_colorbar_widget_initial_state(main_window):
    cb = main_window._colorbar
    assert cb is not None
    cb.set_range(-0.1, 0.2, "Exx")
    assert cb._enabled is True
    cb.clear()
    assert cb._enabled is False


def test_quality_threshold_slider_updates_its_field(main_window):
    main_window._slider_quality.setValue(73)
    assert main_window._spin_quality.value() == pytest.approx(0.73)


def test_quality_color_function(main_window):
    """Quality color map: low correlation is red, high correlation trends green."""
    main_window._slider_quality.setValue(50)
    bad = main_window._quality_color(0.10)
    good = main_window._quality_color(0.95)
    # BGR: red has B<G<R, green has a large G
    assert bad[2] > bad[1]      # the red channel dominates
    assert good[1] >= good[2]   # the green channel >= the red channel


def test_quality_summary_counts_only_finite_values_as_threshold_passing(main_window):
    """Non-finite imported values remain failures and cannot distort the mean."""
    shape = (2, 2)
    zeros = np.zeros(shape, dtype=float)
    grid_x, grid_y = np.meshgrid(
        np.arange(shape[1], dtype=float),
        np.arange(shape[0], dtype=float),
    )
    result = DICResult(
        displacements=np.zeros(shape + (2,), dtype=float),
        correlation=np.array([[0.75, np.nan], [np.inf, -np.inf]], dtype=float),
        exx=zeros.copy(),
        eyy=zeros.copy(),
        exy=zeros.copy(),
        grid_x=grid_x,
        grid_y=grid_y,
    )
    previous_language = i18n.get_language()
    try:
        i18n.set_language("ja")
        main_window._slider_quality.setValue(50)
        main_window._update_quality_summary(result)
        summary = main_window._lbl_quality_summary.text()
    finally:
        i18n.set_language(previous_language)

    assert "1 / 4 (25.0%)" in summary
    assert "平均 0.7500" in summary
    assert "inf" not in summary.lower()


def test_visualization_with_synthetic_result(main_window, app, sample_folder, monkeypatch):
    """Generates real DIC results from synthetic data and confirms drawing does not fail in any display mode."""
    from src.gui.app_window import DISPLAY_MODES
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(10)

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread is not None
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()
    assert main_window._current_result is not None
    assert main_window._reference_frame is not None
    assert main_window._analysis_params is not None

    # no exception is raised in any display mode
    for idx in range(main_window._combo_display_mode.count()):
        main_window._combo_display_mode.setCurrentIndex(idx)
        app.processEvents()

    # The correlation summary updates when the display threshold changes without
    # calling the points generically "good".
    main_window._slider_quality.setValue(0)
    assert "相関: しきい値以上" in main_window._lbl_quality_summary.text()
    assert "良" not in main_window._lbl_quality_summary.text()

    # vector-scale change
    main_window._spin_vector_scale.setValue(5.0)
    app.processEvents()

    # drawing-density change
    main_window._spin_render_stride.setValue(3)
    app.processEvents()

    # whether the colorbar is enabled (in modes including heatmaps)
    # The raw heatmap is a selectable display mode.
    heatmap_index = main_window._combo_display_mode.findData("heatmap_raw")
    assert heatmap_index >= 0
    main_window._combo_display_mode.setCurrentIndex(heatmap_index)
    app.processEvents()
    assert main_window._colorbar._enabled is True


def test_analysis_completes_with_synthetic_folder(main_window, sample_folder, monkeypatch, app):
    """Asynchronous analysis produces at least one result from the generated folder."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    # parameters
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(10)

    # suppress the information dialog
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)

    main_window._toggle_analysis()
    assert main_window._thread is not None
    # wait for the thread to finish
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()
    assert len(main_window._thread.results) >= 1
