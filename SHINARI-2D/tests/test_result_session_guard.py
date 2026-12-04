"""GUI regression tests for input replacement, project loading, and unsaved state."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectData, ProjectFile
from src.i18n import tr


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_sequence(folder: Path, value: int) -> None:
    folder.mkdir()
    for index in range(4):
        image = np.full((24, 32), value + index, dtype=np.uint8)
        assert cv2.imwrite(str(folder / f"frame{index}.png"), image)


def _result(value: float = 1.0) -> DICResult:
    grid_x, grid_y = np.meshgrid(
        np.array([8.0, 16.0]), np.array([8.0, 16.0]))
    shape = grid_x.shape
    return DICResult(
        displacements=np.zeros(shape + (2,), dtype=np.float32),
        correlation=np.ones(shape, dtype=np.float32),
        exx=np.full(shape, value, dtype=np.float32),
        eyy=np.zeros(shape, dtype=np.float32),
        exy=np.zeros(shape, dtype=np.float32),
        grid_x=grid_x,
        grid_y=grid_y,
        backend="test",
    )


def _install_results(window, *, generation: int = 10, saved=None) -> DICResult:
    result = _result()
    window._thread = None
    window._results = [result]
    window._current_result = result
    window._results_generation = generation
    window._saved_results_generation = saved
    window._saved_project_fingerprint = (
        window._current_project_fingerprint()
        if saved is not None
        else None
    )
    for button in (
        window._btn_export_subset_csv,
        window._btn_save_project,
        window._btn_save_project_inplace,
    ):
        button.setEnabled(True)
    return result


def _raise_correction_failure(*_args, **_kwargs):
    raise OSError(r"C:\private\raw-python-detail")


def _finish_io_events(window, app) -> None:
    worker = window._io_thread
    if worker is not None:
        assert worker.wait(5000)
    deadline = time.monotonic() + 15
    while window._io_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    request = window._project_load_request
    service = window._display_preparation_service
    assert window._io_thread is None, str({
        "message": window._busy._sub_label.text(),
        "preparing": getattr(request, "preparing", None),
        "series": [(item[0], len(item[1]), item[2] is not None, item[3])
                   for item in getattr(request, "preparation_series", ())],
        "correction": (window._corrected_worker.queue.completed_count
                       if window._corrected_worker is not None else None),
        "strain": (window._strain_cache_worker.queue.completed_count
                   if window._strain_cache_worker is not None else None),
        "components": [worker.queue.completed_count
                       for worker in window._display_components_workers],
        "service": service.statistics if service is not None else None,
    })


def test_forced_correction_failure_returns_to_explicit_raw_mode(
    main_window, monkeypatch,
):
    from src.core import correction

    main_window._chk_correction.setChecked(True)
    raw = _install_results(main_window)
    monkeypatch.setattr(
        correction, "apply_correction_to_result", _raise_correction_failure)
    corrected_index = main_window._combo_display_mode.findData(
        "heatmap_corrected")
    with QSignalBlocker(main_window._combo_display_mode):
        main_window._combo_display_mode.setCurrentIndex(corrected_index)

    assert main_window._force_correct_result(raw) is raw
    assert main_window._combo_display_mode.currentData() == "heatmap_raw"
    message = main_window.statusBar().currentMessage()
    assert "未補正表示へ戻しました" in message
    assert "private" not in message


def test_optional_correction_failure_disables_the_failed_pipeline(
    main_window, monkeypatch,
):
    from src.core import correction

    raw = _install_results(main_window)
    monkeypatch.setattr(
        correction, "apply_correction_to_result", _raise_correction_failure)
    main_window._chk_correction.setChecked(True)

    assert main_window._maybe_correct_result(raw) is raw
    assert main_window._chk_correction.isChecked() is False
    message = main_window.statusBar().currentMessage()
    assert "未補正表示へ戻しました" in message
    assert "raw-python-detail" not in message


def test_new_input_cancellation_preserves_session_and_acceptance_clears_it(
    main_window, monkeypatch, tmp_path,
):
    first, second = tmp_path / "first", tmp_path / "second"
    _write_sequence(first, 10)
    _write_sequence(second, 80)
    window = main_window
    window._load_media_path(first)
    old_loader = window._loader
    old_result = _install_results(window)

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: False)
    window._load_media_path(second)
    assert window._loader is old_loader
    assert window._active_results() == [old_result]

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: True)
    window._load_media_path(second)
    assert window._loader is not old_loader
    assert window._loader.source_path == second
    assert window._active_results() == []
    assert window._current_result is None
    assert not window._btn_export_subset_csv.isEnabled()
    assert not window._btn_save_project.isEnabled()
    assert window._current_project_path is None


def test_range_cancel_restores_controls_and_acceptance_invalidates_results(
    main_window, monkeypatch, tmp_path,
):
    source = tmp_path / "frames"
    _write_sequence(source, 20)
    window = main_window
    window._load_media_path(source)
    old_result = _install_results(window)
    window._current_project_path = str(tmp_path / "existing.dicproj")

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: False)
    window._spin_frame_step.setValue(2)
    assert window._spin_frame_step.value() == 1
    assert window._loader.step == 1
    assert window._active_results() == [old_result]

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: True)
    window._spin_frame_step.setValue(2)
    assert window._loader.step == 2
    assert window._active_results() == []
    assert window._current_result is None
    # Keep the project destination after a range edit invalidates its results.
    assert window._current_project_path == str(tmp_path / "existing.dicproj")


def test_preset_range_and_subset_changes_are_cancelled_or_applied_together(
        main_window, monkeypatch, tmp_path):
    source = tmp_path / "preset_frames"
    _write_sequence(source, 30)
    window = main_window
    window._load_media_path(source)
    old_result = _install_results(window)
    old_subset = window._spin_subset.value()
    preset = dict(window._preset_dict())
    preset["frame_step"] = 2
    preset["subset_size"] = old_subset + 2
    confirmations = []

    monkeypatch.setattr(
        window,
        "_confirm_replace_results",
        lambda: confirmations.append(True) and False,
    )
    assert window._apply_preset(preset) is False
    assert confirmations == [True]
    assert window._loader.step == 1
    assert window._spin_frame_step.value() == 1
    assert window._spin_subset.value() == old_subset
    assert window._active_results() == [old_result]

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: True)
    assert window._apply_preset(preset) is True
    assert window._loader.step == 2
    assert window._spin_frame_step.value() == 2
    assert window._spin_subset.value() == old_subset + 2
    assert window._active_results() == []


def test_preset_range_failure_keeps_the_range_and_hides_system_details(
    main_window, monkeypatch, tmp_path,
):
    source = tmp_path / "preset_error_frames"
    _write_sequence(source, 30)
    window = main_window
    window._load_media_path(source)
    old_loader = window._loader
    old_step = window._spin_step.value()
    preset = dict(window._preset_dict())
    preset["frame_step"] = 2
    preset["step_size"] = old_step + 1
    # Construct a synthetic profile path to check that messages omit it.
    private_path = "\\".join(("C:", "Users", "researcher", "private", "frames"))
    shown = []

    def _fail_with_range(**_kwargs):
        raise PermissionError(13, "Access is denied", private_path)

    monkeypatch.setattr(old_loader, "with_range", _fail_with_range)
    for kind in ("warning", "critical"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            staticmethod(lambda _parent, title, message: shown.append(
                (title, message)
            )),
        )

    # The range stays as it was; the other settings are still applied, and
    # the load notice names the range, without the path or the exception.
    assert window._apply_preset(preset) is True
    assert shown == []
    assert window._loader is old_loader
    assert window._spin_frame_step.value() == 1
    assert window._spin_step.value() == old_step + 1
    notice = window._last_preset_range_notice
    assert notice == tr(
        "［範囲・スケール］の範囲は、開いている入力に合わないため変えていません。")
    assert private_path not in notice
    assert "Access is denied" not in notice
    assert "PermissionError" not in notice


def test_saved_path_does_not_hide_a_new_unsaved_generation(
    main_window, tmp_path,
):
    window = main_window
    _install_results(window, generation=4, saved=4)
    window._current_project_path = str(tmp_path / "project.dicproj")
    assert not window._has_unsaved_results()

    window._results_generation = 5
    assert window._has_unsaved_results()

    window._on_project_saved(tmp_path / "project.dicproj")
    assert window._saved_results_generation == 5
    assert not window._has_unsaved_results()


def test_saved_project_detects_persisted_setting_changes(main_window):
    window = main_window
    _install_results(window, generation=8, saved=8)
    original_scale = window._spin_scale.value()
    window._saved_project_fingerprint = (
        window._current_project_fingerprint()
    )
    assert not window._has_unsaved_results()

    window._spin_scale.setValue(original_scale + 0.25)
    assert window._results_generation == 8
    assert window._has_unsaved_results()

    window._spin_scale.setValue(original_scale)
    assert not window._has_unsaved_results()


def test_new_valid_temporal_cache_does_not_warn_about_unsaved_results(
    main_window, monkeypatch,
):
    window = main_window
    result = _install_results(window, generation=6, saved=6)
    monkeypatch.setattr(window, "_tfilter_cache_valid", lambda: False)
    window._saved_project_fingerprint = (
        window._current_project_fingerprint()
    )
    assert not window._has_unsaved_results()

    window._tfilter_cache = [result]
    monkeypatch.setattr(window, "_tfilter_cache_valid", lambda: True)
    assert not window._has_unsaved_results()
    assert window._unsaved_change_summary() == ""


def test_new_valid_temporal_integration_cache_does_not_warn_about_unsaved_results(
    main_window, monkeypatch,
):
    window = main_window
    result = _install_results(window, generation=7, saved=7)
    # Temporal results are project state only when both settings are explicit.
    window._temporal_integration_panel._window_spin.setValue(21)
    window._temporal_integration_panel._cutoff_spin.setValue(200.0)
    monkeypatch.setattr(
        window, "_temporal_integration_cache_valid", lambda: False
    )
    window._saved_project_fingerprint = (
        window._current_project_fingerprint()
    )
    assert not window._has_unsaved_results()

    window._temporal_integration_cache = [result]
    monkeypatch.setattr(
        window, "_temporal_integration_cache_valid", lambda: True
    )
    assert not window._has_unsaved_results()
    assert window._unsaved_change_summary() == ""


def test_uncomparable_project_state_is_never_treated_as_saved(
    main_window, monkeypatch,
):
    window = main_window
    _install_results(window, generation=9, saved=9)
    assert not window._has_unsaved_results()

    monkeypatch.setattr(window, "_current_project_fingerprint", lambda: None)
    assert window._has_unsaved_results()
    assert "保存状態を確認できません" in window._unsaved_change_summary()


def test_close_summary_distinguishes_analysis_from_recomputable_settings(
    main_window, monkeypatch,
):
    window = main_window
    _install_results(window, generation=9, saved=9)
    window.show()
    with QSignalBlocker(window._combo_strain_measure):
        window._combo_strain_measure.setCurrentIndex(1)
    with QSignalBlocker(window._spin_corr_threshold):
        window._spin_corr_threshold.setValue(3.0)
    messages = []
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda _parent, _title, message, *_args: (
            messages.append(message) or QMessageBox.No),
    )
    assert not window._confirm_discard_unsaved()
    assert "解析結果は保存済み" in messages[-1]
    assert "設定を選び直せば、保存済みの解析結果から再計算できます。" in messages[-1]
    assert "補正" in messages[-1]
    assert "ひずみの計算方法" in messages[-1]
    assert "未保存の設定:" in messages[-1]

    window._results_generation = 10
    assert not window._confirm_discard_unsaved()
    assert "解析結果が未保存" in messages[-1]
    assert "解析結果は保存済み" not in messages[-1]


def test_display_selection_alone_does_not_mark_saved_analysis_unsaved(main_window):
    window = main_window
    _install_results(window, generation=9, saved=9)
    saved_fingerprint = window._saved_project_fingerprint
    with QSignalBlocker(window._combo_overlay_cmap):
        window._combo_overlay_cmap.setCurrentIndex(1)
    assert window._current_project_fingerprint() != saved_fingerprint
    assert not window._has_unsaved_results()
    # Save serialization still includes the user's presentation preference.
    assert window._project_preset_dict()["overlay_colormap"] == (
        window._combo_overlay_cmap.currentData())


def test_graph_pin_edits_close_silently_and_roundtrip_on_save(
    main_window, app, monkeypatch, tmp_path,
):
    window = main_window
    _install_results(window, generation=9, saved=9)
    window.show()
    window._refresh_subset_picking()
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.No)
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: QMessageBox.Ok)
    window._on_subset_right_clicked(0, 0)
    assert window._viewport.pins() == [(0, 0)]
    assert window._confirm_discard_unsaved()

    path = str(tmp_path / "graph-pin.dicproj")
    window._save_project_to(path)
    _finish_io_events(window, app)
    assert window._viewport.move_pinned(0, 1)
    assert window._confirm_discard_unsaved()
    window._viewport.clear_pinned_subset()
    assert window._confirm_discard_unsaved()

    assert window._load_project_path(path)
    _finish_io_events(window, app)
    assert window._viewport.pins() == [(0, 0)]


def test_close_summary_identifies_scale_without_claiming_analysis_is_unsaved(
    main_window,
):
    window = main_window
    _install_results(window, generation=9, saved=9)
    window._spin_scale.setValue(window._spin_scale.value() + 0.5)
    summary = window._unsaved_change_summary()
    assert "解析結果は保存済み" in summary
    assert "未保存の設定: スケール" in summary


def test_setting_changed_while_save_runs_remains_unsaved(
    main_window, tmp_path,
):
    from src.gui.app_window import _ProjectSaveWorker

    window = main_window
    result = _install_results(window, generation=11)
    saved_preset = window._project_preset_dict()
    worker = _ProjectSaveWorker(
        path=str(tmp_path / "snapshot.dicproj"),
        preset=saved_preset,
        results=[result],
        source_path="",
        source_mode="",
        generation=11,
    )
    window._io_thread = worker
    window._spin_scale.setValue(window._spin_scale.value() + 0.5)

    window._on_project_saved(tmp_path / "snapshot.dicproj")

    assert window._saved_results_generation == 11
    assert window._saved_project_fingerprint is not None
    assert window._has_unsaved_results()
    window._io_thread = None


def test_stale_save_completion_cannot_mark_new_results_saved(
    main_window, tmp_path,
):
    from src.gui.app_window import _ProjectSaveWorker

    window = main_window
    old_result = _install_results(window, generation=4)
    worker = _ProjectSaveWorker(
        path=str(tmp_path / "old.dicproj"), preset={},
        results=[old_result], source_path="", source_mode="", generation=4,
    )
    window._io_thread = worker
    window._results = [_result(2.0)]
    window._results_generation = 5

    window._on_project_saved(tmp_path / "old.dicproj")

    assert window._saved_results_generation == 4
    assert window._saved_project_fingerprint is not None
    assert window._has_unsaved_results()
    window._io_thread = None


def test_cancelled_project_open_preserves_current_loader_and_results(
    main_window, monkeypatch, tmp_path,
):
    source = tmp_path / "frames_for_project_cancel"
    _write_sequence(source, 30)
    window = main_window
    window._load_media_path(source)
    old_loader = window._loader
    old_result = _install_results(window)
    monkeypatch.setattr(window, "_confirm_replace_results", lambda: False)

    window._load_project_path(str(tmp_path / "replacement.dicproj"))

    assert window._io_thread is None
    assert window._loader is old_loader
    assert window._active_results() == [old_result]


def test_failed_project_open_preserves_current_loader_and_results(
    main_window, app, monkeypatch, tmp_path,
):
    source = tmp_path / "frames_for_project_failure"
    _write_sequence(source, 45)
    window = main_window
    window._load_media_path(source)
    old_loader = window._loader
    old_result = _install_results(window, saved=10)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    window._load_project_path(str(tmp_path / "does_not_exist.dicproj"))
    worker = window._io_thread
    assert worker is not None and worker.wait(5000)
    for _ in range(5):
        app.processEvents()

    assert window._loader is old_loader
    assert window._active_results() == [old_result]


def test_project_load_success_notifies_once_after_gui_restore(
    main_window, app, monkeypatch, tmp_path,
):
    window = main_window
    path = ProjectFile.save(
        str(tmp_path / "success.dicproj"),
        preset=window._preset_dict(),
        results=[_result()],
    )
    token = object()
    events = []
    window.project_load_finished.connect(
        lambda *values: events.append(values)
    )
    assert window._load_project_path(
        str(path), completion_token=token
    ) is True
    assert events == []
    _finish_io_events(window, app)

    assert len(events) == 1
    assert events[0][0] is token
    assert events[0][1] == os.path.normcase(os.path.abspath(path))
    assert events[0][2] is True
    assert len(window._results) == 1


def test_bundled_logo_load_restores_results_settings_and_current_frame(
    main_window, app, monkeypatch,
):
    window = main_window
    sample = REPO_ROOT / "samples" / "SHINARI-Logo-2D.dicproj"
    token = object()
    events = []
    window.project_load_finished.connect(
        lambda *values: events.append(values)
    )
    assert window._load_project_path(
        str(sample),
        bind_save_path=False,
        completion_token=token,
    ) is True
    _finish_io_events(window, app)

    assert events == [(
        token,
        os.path.normcase(os.path.abspath(sample)),
        True,
    )]
    assert len(window._results) == 10
    assert window._strain_source_value() == "grid"
    assert window._analysis_params is not None
    assert window._analysis_params.strain_source == "grid"
    # Successful project opening includes asynchronous screen preparation.
    # Keep the explicit presentation assertion as part of the restored sample.
    deadline = time.monotonic() + 15
    while (window._current_result is None or window._pending_playback_display is not None
           or getattr(window._playback, "_background_pending", False)):
        assert time.monotonic() < deadline, "loaded sample was never presented"
        QTest.qWait(10)
    assert window._current_frame is not None
    assert window._current_result is not None
    assert window._current_project_path is None


def test_project_load_failure_notifies_once_even_after_thread_finished(
    main_window, app, monkeypatch, tmp_path,
):
    window = main_window
    token = object()
    events = []
    window.project_load_finished.connect(
        lambda *values: events.append(values)
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    missing = tmp_path / "missing.dicproj"

    assert window._load_project_path(
        str(missing), completion_token=token
    ) is True
    _finish_io_events(window, app)
    for _ in range(5):
        app.processEvents()

    assert events == [(
        token,
        os.path.normcase(os.path.abspath(missing)),
        False,
    )]


def test_project_load_gui_apply_exception_is_a_failed_terminal_result(
    main_window, app, monkeypatch, tmp_path,
):
    window = main_window
    old_source = tmp_path / "old-source"
    _write_sequence(old_source, 25)
    window._load_media_path(old_source)
    old_loader = window._loader
    old_result = _install_results(window, generation=17, saved=17)
    old_saved_fingerprint = window._saved_project_fingerprint
    path = ProjectFile.save(
        str(tmp_path / "gui-failure.dicproj"),
        preset=window._preset_dict(),
        results=[_result()],
    )
    token = object()
    events = []
    window.project_load_finished.connect(
        lambda *values: events.append(values)
    )
    monkeypatch.setattr(
        window, "_apply_preset", lambda _preset: (_ for _ in ()).throw(
            RuntimeError("test GUI restore failure")
        ),
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    assert window._load_project_path(
        str(path), completion_token=token
    ) is True
    _finish_io_events(window, app)

    assert events == [(
        token,
        os.path.normcase(os.path.abspath(path)),
        False,
    )]
    assert window._loader is old_loader
    assert window._active_results() == [old_result]
    assert window._current_result is old_result
    assert window._saved_results_generation == 17
    assert window._saved_project_fingerprint == old_saved_fingerprint


def test_project_load_rejection_and_worker_creation_failure_settle_once(
    main_window, monkeypatch, tmp_path,
):
    import src.gui.app_window as app_window_module

    window = main_window
    events = []
    window.project_load_finished.connect(
        lambda *values: events.append(values)
    )
    rejected = tmp_path / "rejected.dicproj"
    rejected_token = object()
    monkeypatch.setattr(window, "_confirm_replace_results", lambda: False)
    assert window._load_project_path(
        str(rejected), completion_token=rejected_token
    ) is False
    assert events == [(
        rejected_token,
        os.path.normcase(os.path.abspath(rejected)),
        False,
    )]

    monkeypatch.setattr(window, "_confirm_replace_results", lambda: True)

    def fail_worker(*_args, **_kwargs):
        raise RuntimeError("test worker creation failure")

    monkeypatch.setattr(app_window_module, "_ProjectLoadWorker", fail_worker)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    failed = tmp_path / "worker-failure.dicproj"
    failed_token = object()
    assert window._load_project_path(
        str(failed), completion_token=failed_token
    ) is False
    assert events[-1] == (
        failed_token,
        os.path.normcase(os.path.abspath(failed)),
        False,
    )
    assert len(events) == 2
    assert window._io_thread is None
    assert window._project_load_request is None
    assert not window._is_busy()


def test_background_selection_without_numpy_truth_value(
    main_window,
):
    window = main_window
    window._current_frame = np.full((12, 16), 7, dtype=np.uint8)
    window._reference_frame = None
    window._current_result = None

    composed = window._compose_display_image(update_side_panels=False)
    assert composed is not None
    assert composed.shape == (12, 16, 3)


def test_results_only_project_replaces_an_old_background(
    main_window, monkeypatch, tmp_path,
):
    source = tmp_path / "old_frames"
    _write_sequence(source, 120)
    window = main_window
    window._load_media_path(source)
    stale_current = window._current_frame
    stale_reference = window._reference_frame
    assert stale_current is not None and stale_reference is not None

    result = _result()
    data = ProjectData(
        preset=window._preset_dict(),
        results=[result],
        source_path=str(tmp_path / "missing.avi"),
    )
    window._loading_project_path = str(tmp_path / "result_only.dicproj")
    monkeypatch.setattr(
        window, "_request_raw_finite_strain_cache", lambda *args: None)
    monkeypatch.setattr(
        window, "_prewarm_corrected_results_cache", lambda *args: None)

    window._on_project_loaded(data)

    assert window._reference_frame is None
    assert window._current_frame is not stale_current
    assert window._current_frame is not stale_reference
    assert np.count_nonzero(window._current_frame) == 0
    assert window._current_result is result
    assert window._saved_results_generation == window._results_generation
    assert not window._has_unsaved_results()


def test_incomplete_project_restore_preserves_previous_saved_session(
        main_window, monkeypatch, tmp_path):
    """An incomplete settings restore must keep the previous project intact."""
    window = main_window
    source = tmp_path / "preserved_source"
    _write_sequence(source, 90)
    window._load_media_path(source)
    old_playback = window._playback
    old_provider = old_playback._background_provider
    old_result = _install_results(window, generation=23, saved=23)
    old_saved_fingerprint = window._saved_project_fingerprint
    preset = window._preset_dict()
    preset["imaging"] = {
        "enabled": True,
        "pipeline": {"schema_version": "future", "steps": []},
    }
    data = ProjectData(
        preset=preset,
        results=[_result()],
        source_path="",
    )
    window._loading_project_path = str(tmp_path / "degraded.dicproj")
    monkeypatch.setattr(
        window, "_request_raw_finite_strain_cache", lambda *args: None)
    monkeypatch.setattr(
        window, "_prewarm_corrected_results_cache", lambda *args: None)
    warnings = []
    criticals = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(
            (str(title), str(message))
        ),
    )
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, title, message: criticals.append(
            (str(title), str(message))
        ),
    )

    window._on_project_loaded(data)

    assert window._imaging_panel.stage_enabled() is False
    # One message with the reason, not the preset warning and then another.
    assert warnings == []
    assert criticals == [(
        "エラー",
        "このプロジェクトの画像処理の設定を、この版では復元できません。\n"
        "結果と画像の位置がずれるおそれがあるため、読み込みを中止しました。",
    )]
    assert window._active_results() == [old_result]
    assert window._current_result is old_result
    assert window._saved_results_generation == 23
    assert window._saved_project_fingerprint == old_saved_fingerprint
    assert window._playback is old_playback
    assert old_playback._background_provider is old_provider
    assert not old_provider.statistics["closed"]
    assert not window._has_unsaved_results()


def test_committed_project_rejects_old_background_and_queued_seek(
        main_window, monkeypatch, tmp_path):
    """An old decoder completion cannot acquire the new result generation."""
    from src.gui.background_frame_cache import BackgroundFrameEvent

    window = main_window
    source = tmp_path / "previous_source"
    _write_sequence(source, 100)
    window._load_media_path(source)
    _install_results(window)
    old_playback = window._playback
    provider = old_playback._background_provider
    old_playback.set_index(1, emit=False)
    event = BackgroundFrameEvent(provider.session, provider.current_request_id,
                                 1, np.full((24, 32), 101, dtype=np.uint8))
    assert provider.is_current(event)
    window._pending_frame_seek = (old_playback, 2)
    new_result = _result(2.0)
    data = ProjectData(preset=window._preset_dict(), results=[new_result],
                       source_path=str(tmp_path / "missing_source"))
    arrived = []
    old_playback.frame_changed.connect(lambda *args: arrived.append(args))

    def source_resolution(*args):
        # This runs after result replacement, before the source-loading event
        # pump. Simulate a pending worker event and the old coalesced seek.
        assert window._results == [new_result]
        assert window._playback is None
        assert old_playback._background_provider is None
        old_playback._on_background_ready(event)
        window._flush_pending_frame_seek()
        assert not arrived
        assert window._current_frame is None
        return None

    monkeypatch.setattr(window, "_resolve_source_path", source_resolution)
    failures = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: failures.append(args))
    monkeypatch.setattr(window, "_prewarm_corrected_results_cache", lambda: None)
    monkeypatch.setattr(window, "_request_raw_finite_strain_cache", lambda *args: None)
    window._loading_project_path = str(tmp_path / "replacement.dicproj")
    window._on_project_loaded(data)
    assert not failures
    assert not arrived
    assert window._current_result is new_result
    assert not np.any(window._current_frame)


def test_template_project_load_does_not_bind_overwrite_destination(
    main_window, monkeypatch, tmp_path,
):
    window = main_window
    result = _result()
    data = ProjectData(
        preset=window._preset_dict(),
        results=[result],
        source_path="",
    )
    template = tmp_path / "bundled_sample.dicproj"
    window._loading_project_path = str(template)
    window._loading_project_bind_save_path = False
    monkeypatch.setattr(
        window, "_request_raw_finite_strain_cache", lambda *args: None)
    monkeypatch.setattr(
        window, "_prewarm_corrected_results_cache", lambda *args: None)

    window._on_project_loaded(data)

    assert window._current_project_path is None
    assert window._saved_results_generation == window._results_generation
    assert window._saved_project_fingerprint is not None
    assert not window._has_unsaved_results()
