from __future__ import annotations

import os
import json
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import cv2
from PySide6.QtWidgets import QApplication, QMessageBox, QStyle

from src.core.dic_engine import (
    DICResult,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
)
from src.gui.app_window import MainWindow
from src.gui.ui_profile import UiProfile, UiProfilePolicy
from src.core import imaging
from src.core.io_handler import ImageLoader, ProjectData
from src.core.temporal_integration import (
    ALGORITHM_VERSION,
    LEGACY_ALGORITHM_VERSIONS,
)
from src.i18n import get_language, set_language, tr


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _result(value: float = 0.0, *, correlation=None) -> DICResult:
    shape = (2, 2)
    zeros = np.zeros(shape, dtype=float)
    gx, gy = np.meshgrid(np.arange(2, dtype=float), np.arange(2, dtype=float))
    corr = np.ones(shape, dtype=float) if correlation is None else correlation
    return DICResult(
        displacements=np.zeros(shape + (2,), dtype=float),
        correlation=np.asarray(corr, dtype=float),
        exx=np.full(shape, value, dtype=float),
        eyy=zeros.copy(), exy=zeros.copy(), grid_x=gx, grid_y=gy,
    )


def _select_combo_data(combo, value: str) -> None:
    index = combo.findData(value)
    assert index >= 0
    blocked = combo.blockSignals(True)
    try:
        combo.setCurrentIndex(index)
    finally:
        combo.blockSignals(blocked)


def _enable_research_preview(window: MainWindow) -> None:
    """Enable research-only controls without writing the real app preference."""

    window._ui_profile_policy = UiProfilePolicy(UiProfile.RESEARCH)
    window._apply_ui_profile_visibility()


def _finite_stretch_result(stored_exx: float) -> DICResult:
    """One frame for an exact x stretch of 1.2, stored in a finite measure."""
    result = _result(stored_exx)
    shape = result.exx.shape
    result.affine_dudx = np.full(shape, 0.2, dtype=float)
    result.affine_dudy = np.zeros(shape, dtype=float)
    result.affine_dvdx = np.zeros(shape, dtype=float)
    result.affine_dvdy = np.zeros(shape, dtype=float)
    result.strain_from_affine = True
    return result


def test_filtered_display_converts_absolute_frame_to_relative_index(qapp):
    window = MainWindow()
    raw = _result(1.0)
    filtered0, filtered1 = _result(10.0), _result(20.0)
    window._thread = None
    window._results = [raw, _result(2.0)]
    window._results_first_rel_idx = 1
    window._results_generation = 1
    window._spin_frame_start.setValue(100)
    window._spin_frame_step.setValue(2)
    window._slider_frame.setRange(100, 104)
    window._slider_frame.setValue(102)  # relative frame 1 -> filtered result 0
    window._tfilter_cache = [filtered0, filtered1]
    window._tfilter_cache_key = window._tfilter_cache_key_now()

    assert window._select_result_for_mode_base(raw, "heatmap_filtered") is filtered0
    window.close()


def test_tfilter_key_covers_every_worker_postprocess_input(qapp):
    window = MainWindow()
    _enable_research_preview(window)
    window._results = [_result()]
    original = window._tfilter_cache_key_now()

    window._spin_disp_smooth.setValue(1.25)
    assert window._tfilter_cache_key_now() != original
    original = window._tfilter_cache_key_now()
    window._spin_strain_window.setValue(5)
    assert window._tfilter_cache_key_now() != original
    original = window._tfilter_cache_key_now()
    window._chk_disp_reg.setChecked(True)
    window._spin_disp_reg_wavelength.setValue(120.0)
    assert window._tfilter_cache_key_now() != original
    original = window._tfilter_cache_key_now()
    window._result_strain_measure_value = STRAIN_MEASURE_TRUE
    assert window._tfilter_cache_key_now() != original
    window.close()


def test_stale_filtered_mode_uses_a_distinct_finite_strain_identity(
        main_window, monkeypatch):
    raw = _result(0.0)
    filtered = _result(1.0)
    corrected_fallback = _result(2.0)
    main_window._tfilter_cache_key = ("old-filter",)

    monkeypatch.setattr(main_window, "_tfilter_cache_valid", lambda: True)
    filtered_identity = main_window._strain_cache_identity_for_mode(
        raw, filtered, "heatmap_filtered")

    monkeypatch.setattr(main_window, "_tfilter_cache_valid", lambda: False)
    fallback_identity = main_window._strain_cache_identity_for_mode(
        raw, corrected_fallback, "heatmap_filtered")

    assert filtered_identity != fallback_identity
    assert filtered_identity[3] is True
    assert fallback_identity[3] is False
    assert fallback_identity[4] is None


@pytest.mark.parametrize("control,value", [
    ("_spin_fps", 1234.0),
    ("_spin_disp_smooth", 1.25),
    ("_spin_strain_window", 5),
    ("_spin_disp_reg_wavelength", 120.0),
])
def test_tfilter_dependency_change_updates_applied_status(qapp, control, value):
    window = MainWindow()
    _enable_research_preview(window)
    window._results = [_result()]
    if control == "_spin_disp_reg_wavelength":
        window._chk_disp_reg.setChecked(True)
    window._tfilter_cache = [_result(3.0)]
    window._tfilter_cache_key = window._tfilter_cache_key_now()
    window._lbl_tfilter_status.setText("applied")

    getattr(window, control).setValue(value)

    assert not window._tfilter_cache_valid()
    assert "再計算" in window._lbl_tfilter_status.text()
    window.close()


def test_correction_change_updates_tfilter_applied_status(qapp):
    window = MainWindow()
    window._results = [_result()]
    window._tfilter_cache = [_result(3.0)]
    window._tfilter_cache_key = window._tfilter_cache_key_now()
    window._lbl_tfilter_status.setText("applied")

    window._chk_correction.setChecked(not window._chk_correction.isChecked())

    assert not window._tfilter_cache_valid()
    assert "再計算" in window._lbl_tfilter_status.text()
    window.close()


def test_frequency_filter_without_fps_is_rejected(qapp, monkeypatch):
    window = MainWindow()
    window._results = [_result(), _result(), _result()]
    window._spin_fps.setValue(0.0)
    window._chk_tf_lp.setChecked(True)
    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *args, **kwargs: warnings.append(args[2]),
    )

    window._on_tfilter_apply_clicked()

    assert warnings == ["ローパスフィルタには正のFPSが必要です。入力タブでFPSを設定してから再計算してください。"]
    assert window._tfilter_worker is None
    window.close()


def test_strain_recompute_parameter_refreshes_all_dependent_views(
        qapp, monkeypatch):
    window = MainWindow()
    window._results = [_result()]
    calls = []
    monkeypatch.setattr(
        window, "_request_raw_finite_strain_cache",
        lambda *args: calls.append("finite"),
    )
    monkeypatch.setattr(
        window, "_on_tfilter_changed",
        lambda *args: calls.append("tfilter"),
    )

    window._on_strain_recompute_parameters_changed()

    assert calls == ["finite", "tfilter"]
    window.close()


def test_busy_display_refresh_is_applied_after_busy_clears(monkeypatch):
    calls = []
    owner = SimpleNamespace(
        _dependent_display_refresh_scheduled=True,
        _dependent_display_refresh_pending=True,
        _dependent_display_refresh_mark_tfilter=True,
        _dependent_display_refresh_request_finite=True,
        _closing=False,
        _is_busy=lambda: False,
        _refresh_dependent_display_state=lambda **kwargs: calls.append(kwargs),
    )

    MainWindow._run_deferred_dependent_display_refresh(owner)

    assert calls == [{
        "mark_tfilter_stale": True,
        "request_finite_cache": True,
    }]
    assert owner._dependent_display_refresh_pending is False
    assert owner._dependent_display_refresh_scheduled is False


def test_busy_display_refresh_poll_does_not_redraw(monkeypatch):
    calls = []
    callback = lambda: None
    owner = SimpleNamespace(
        _dependent_display_refresh_scheduled=True,
        _dependent_display_refresh_pending=True,
        _dependent_display_refresh_mark_tfilter=True,
        _dependent_display_refresh_request_finite=True,
        _closing=False,
        _is_busy=lambda: True,
        _run_deferred_dependent_display_refresh=callback,
        _defer_dependent_display_refresh=lambda **kwargs: calls.append(
            ("defer", kwargs)),
    )
    timers = []
    monkeypatch.setattr(
        "src.gui.app_window.QTimer",
        SimpleNamespace(
            singleShot=lambda delay, fn: timers.append((delay, fn))),
    )

    MainWindow._run_deferred_dependent_display_refresh(owner)

    assert calls == []
    assert timers == [(100, callback)]
    assert owner._dependent_display_refresh_pending is True
    assert owner._dependent_display_refresh_scheduled is True


def test_tfilter_saved_provenance_covers_worker_context_and_fails_closed(qapp):
    window = MainWindow()
    _enable_research_preview(window)
    window._results = [_result()]
    saved = {"worker_context": window._tfilter_provenance_now()}

    assert window._tfilter_provenance_matches(saved)
    assert not window._tfilter_provenance_matches({})

    window._spin_disp_smooth.setValue(1.25)
    assert not window._tfilter_provenance_matches(saved)
    window.close()


def test_temporal_saved_provenance_requires_current_algorithm(qapp):
    window = MainWindow()
    current = {
        "algorithm_version": ALGORITHM_VERSION,
        "worker_context": window._temporal_integration_provenance_now(),
    }

    assert window._temporal_integration_provenance_matches(current)
    assert not window._temporal_integration_provenance_matches({
        "worker_context": current["worker_context"],
    })
    for legacy in LEGACY_ALGORITHM_VERSIONS:
        assert not window._temporal_integration_provenance_matches({
            "algorithm_version": legacy,
            "worker_context": current["worker_context"],
        })
    assert not window._temporal_integration_provenance_matches({
        "algorithm_version": "future_unknown",
        "worker_context": current["worker_context"],
    })
    window.close()


def test_project_save_snapshot_contains_complete_tfilter_provenance(
        qapp, monkeypatch, tmp_path):
    window = MainWindow()
    window._results = [_result()]
    window._tfilter_cache = [_result(3.0)]
    window._tfilter_cache_key = window._tfilter_cache_key_now()
    launched = []
    monkeypatch.setattr(
        window, "_launch_project_save",
        lambda snapshot, cached: launched.append((snapshot, cached)),
    )

    window._save_project_to(str(tmp_path / "with-filter.dicproj"))

    assert launched
    metadata = launched[0][0].tfilter_meta
    assert metadata["worker_context"] == window._tfilter_provenance_now()
    window.close()


def test_project_save_uses_analysis_reference_not_later_preview(
        qapp, monkeypatch, tmp_path):
    window = MainWindow()
    window._results = [_result()]
    window._analysis_reference_frame = np.full(
        (16, 16, 3), 150, dtype=np.float32)
    # A later preview may replace the display reference; it did not produce
    # the stored DIC results and must never be persisted as their reference.
    window._reference_frame = np.full((16, 16, 3), 10, dtype=np.uint8)
    launched = []
    monkeypatch.setattr(
        window, "_launch_project_save",
        lambda snapshot, cached: launched.append(snapshot),
    )

    window._save_project_to(str(tmp_path / "reference.dicproj"))

    assert launched
    assert launched[0].reference_frame.dtype == np.float32
    np.testing.assert_array_equal(launched[0].reference_frame, 150.0)
    window.close()


def test_reference_preview_uses_preprocessed_cache_without_switching_live_source(
        qapp, monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    processed = tmp_path / "raw_preprocessed_test"
    raw.mkdir()
    processed.mkdir()
    for index in range(2):
        cv2.imwrite(
            str(raw / f"frame{index}.png"),
            np.full((16, 16, 3), 10 + index, dtype=np.uint8),
        )
        cv2.imwrite(
            str(processed / f"frame{index}.png"),
            np.full((16, 16, 3), 200 + index, dtype=np.uint8),
        )

    window = MainWindow()
    window._loader = ImageLoader(str(raw), start=0, end=None, step=1)
    window._chk_ref_avg.setChecked(True)
    window._combo_ref_source.setCurrentIndex(
        window._combo_ref_source.findData("same"))
    window._spin_ref_start.setValue(0)
    window._spin_ref_end.setValue(2)
    window._spin_ref_step.setValue(1)
    monkeypatch.setattr(window._imaging_panel, "stage_enabled", lambda: True)
    monkeypatch.setattr(window._imaging_panel, "has_enabled_steps", lambda: True)
    pipeline_json = json.dumps({"schema_version": "1.0", "steps": [
        {"name": "gaussian_blur", "enabled": True,
         "params": {"sigma": 1.0, "truncate": 3.0}},
    ]})
    (processed / imaging.MANIFEST_NAME).write_text(json.dumps({
        "version": 1, "completed": True, "source": str(raw.resolve()),
        "pipeline_sha256": "0" * 64, "n_frames": 2,
    }), encoding="utf-8")
    monkeypatch.setattr(window._imaging_panel, "pipeline_json", lambda: pipeline_json)
    monkeypatch.setattr(imaging, "resolve_raw_source", lambda path: raw)
    monkeypatch.setattr(
        imaging, "imaging_output_dir",
        lambda source, pipeline_json: processed,
    )
    # Cache integrity is tested separately; this checks worker-to-preview reuse.
    monkeypatch.setattr(imaging, "is_cache_valid", lambda *args, **kwargs: True)
    displayed = []
    monkeypatch.setattr(
        window, "_on_frame_ready",
        lambda frame, result: displayed.append(np.array(frame, copy=True)),
    )

    cached_results = []
    original_run = imaging.run_imaging

    def observe_run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        cached_results.append(result)
        return result

    monkeypatch.setattr(imaging, "run_imaging", observe_run)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    worker = None
    try:
        window._preview_averaged_reference()
        worker = window._imaging_thread
        assert worker is not None
        assert worker.wait(60000), "reference preview worker did not finish"
        qapp.processEvents()

        assert not errors
        assert len(cached_results) == 1 and cached_results[0].from_cache
        assert len(displayed) == 1
        # Display conversion truncates the 200.5 float average to uint8.
        assert float(displayed[0].mean()) == pytest.approx(200.0, abs=0.1)
        assert window._loader.source_path == raw
        assert window._reference_preview_request is None
        assert window._imaging_thread is None
    finally:
        if worker is not None and worker.isRunning():
            worker.stop()
            assert worker.wait(60000), "reference preview worker could not stop"
        qapp.processEvents()
        window._shell_force_close = True
        assert window.close()


def test_project_load_prefers_bundled_reference_after_source_preview(
        qapp, monkeypatch, tmp_path):
    source = tmp_path / "analysis"
    source.mkdir()
    for index, value in enumerate((10, 20)):
        cv2.imwrite(str(source / f"frame{index}.png"),
                    np.full((16, 16, 3), value, dtype=np.uint8))
    window = MainWindow()
    preset = window._preset_dict()
    preset.update({
        "ref_custom_enabled": True, "ref_source_mode": "folder",
        "ref_source_path": str(tmp_path / "deleted-reference-source"),
        "ref_start": 0, "ref_end": 2, "ref_step": 1,
    })
    window._loading_project_path = str(tmp_path / "project.dicproj")
    monkeypatch.setattr(window, "_request_raw_finite_strain_cache",
                        lambda *args: None)
    monkeypatch.setattr(window, "_prewarm_corrected_results_cache",
                        lambda *args: None)
    reference = np.full((16, 16, 3), 150, dtype=np.float32)

    window._on_project_loaded(ProjectData(
        preset=preset, results=[_result()], source_path=str(source),
        source_mode="folder", reference_frame=reference,
    ))

    assert window._reference_frame.dtype == np.float32
    np.testing.assert_array_equal(window._reference_frame, reference)
    np.testing.assert_array_equal(window._analysis_reference_frame, reference)
    window.close()


def test_old_standard_project_keeps_first_source_frame_as_reference(
        qapp, monkeypatch, tmp_path):
    source = tmp_path / "old-standard-analysis"
    source.mkdir()
    for index, value in enumerate((10, 20)):
        cv2.imwrite(str(source / f"frame{index}.png"),
                    np.full((16, 16, 3), value, dtype=np.uint8))
    window = MainWindow()
    window._loading_project_path = str(tmp_path / "old.dicproj")
    monkeypatch.setattr(window, "_request_raw_finite_strain_cache",
                        lambda *args: None)
    monkeypatch.setattr(window, "_prewarm_corrected_results_cache",
                        lambda *args: None)

    window._on_project_loaded(ProjectData(
        preset=window._preset_dict(), results=[_result()],
        source_path=str(source), source_mode="folder", reference_frame=None,
    ))

    assert window._reference_frame.dtype == np.uint8
    np.testing.assert_array_equal(window._reference_frame, 10)
    window.close()


def test_tfilter_completion_for_changed_controls_is_discarded(qapp):
    window = MainWindow()
    _enable_research_preview(window)
    raw, filtered = _result(), _result(5.0)
    window._results = [raw]
    start_key = window._tfilter_cache_key_now()
    window._tfilter_request_key = start_key
    window._spin_disp_smooth.setValue(2.0)

    window._on_tfilter_computed([filtered], start_key)

    # A result of settings no longer current belongs to none of them.
    assert window._tfilter_cache is None
    assert not window._tfilter_cache_valid()
    assert "再計算" in window._lbl_tfilter_status.text()
    window.close()


def test_tfilter_worker_commits_the_captured_key(qapp):
    window = MainWindow()
    window._results = [_result(float(i)) for i in range(3)]
    window._chk_tf_ma.setChecked(True)

    window._on_tfilter_apply_clicked()
    worker = window._tfilter_worker
    # The calculation runs beside the user's work.
    assert window._io_thread is None and not window._is_busy()
    assert worker is not None
    assert worker.wait(5000)
    for _ in range(5):
        qapp.processEvents()

    assert window._tfilter_cache is not None
    assert window._tfilter_cache_valid()
    window.close()


def test_subset_dialog_prefers_full_result_then_keeps_a_live_preview(qapp):
    """Use cached filtered results, then provide a preview after invalidation."""
    window = MainWindow()
    raw = [_result(1.0), _result(2.0), _result(3.0)]
    filtered = [_result(101.0), _result(102.0), _result(103.0)]
    window._results = raw
    window._results_generation = 1
    window._chk_tf_ma.setChecked(True)
    window._spin_tf_ma_w.setValue(2)
    window._tfilter_cache = filtered
    window._tfilter_cache_key = window._tfilter_cache_key_now()
    window._ensure_subset_dialog()
    window._viewport.set_single_pin(0, 0)
    window._update_subset_dialog(0, 0, sync_field=True)

    dialog = window._subset_ts_dialog
    assert dialog is not None
    np.testing.assert_allclose(
        dialog._filtered_series(0, 0, "exx"), [101.0, 102.0, 103.0]
    )
    window._tfilter_cache_key = ("stale",)
    window._update_subset_dialog(0, 0)
    assert dialog._filtered_results is None
    assert dialog._filtered_series(0, 0, "exx") is not None
    assert "プレビュー中" in dialog._lbl_filter_state.text()
    window.close()


def test_range_change_preserves_legacy_folder_order(qapp, monkeypatch, tmp_path):
    source = tmp_path / "legacy-range-order"
    source.mkdir()
    for name, value in (("frame1.png", 1), ("frame2.png", 2),
                        ("frame10.png", 10)):
        cv2.imwrite(
            str(source / name),
            np.full((16, 16, 3), value, dtype=np.uint8),
        )
    window = MainWindow()
    window._loader = ImageLoader(str(source), folder_order="lexical")
    window._restore_range_controls((1, None, 1))
    monkeypatch.setattr(window, "_preview_first_frame", lambda: None)

    window._on_range_changed()

    assert window._loader.folder_order == "lexical"
    assert [path.name for path in window._loader._sorted_image_files()] == [
        "frame1.png", "frame10.png", "frame2.png",
    ]
    window.close()


def test_old_preset_range_change_preserves_existing_pins_and_folder_order(
        qapp, monkeypatch, tmp_path):
    source = tmp_path / "legacy-preset-order"
    source.mkdir()
    for name, value in (("frame1.png", 1), ("frame2.png", 2),
                        ("frame10.png", 10)):
        cv2.imwrite(
            str(source / name),
            np.full((16, 16, 3), value, dtype=np.uint8),
        )
    window = MainWindow()
    window._loader = ImageLoader(str(source), folder_order="lexical")
    window._restore_range_controls((0, None, 1))
    window._viewport.set_pins([(1, 1), (2, 3)], active=1)
    preset = window._preset_dict()
    preset.pop("subset_pins", None)
    preset.pop("subset_active_pin", None)
    preset.update({"frame_start": 1, "frame_end": -1, "frame_step": 1})
    monkeypatch.setattr(window, "_preview_first_frame", lambda: None)

    assert window._apply_preset(preset) is True

    assert window._loader.folder_order == "lexical"
    assert window._viewport.pins() == [(1, 1), (2, 3)]
    assert window._viewport.active_pin_index() == 1
    window.close()


def test_separate_reference_preview_works_before_analysis_input_is_loaded(
        qapp, monkeypatch, tmp_path):
    reference = tmp_path / "standalone-reference"
    reference.mkdir()
    for index, value in enumerate((40, 60)):
        cv2.imwrite(
            str(reference / f"frame{index}.png"),
            np.full((16, 16, 3), value, dtype=np.uint8),
        )
    window = MainWindow()
    window._chk_ref_avg.setChecked(True)
    _select_combo_data(window._combo_ref_source, "folder")
    window._ref_source_path = str(reference)
    window._spin_ref_start.setValue(0)
    window._spin_ref_end.setValue(2)
    displayed = []
    warnings = []
    monkeypatch.setattr(
        window, "_on_frame_ready",
        lambda frame, result: displayed.append(np.array(frame, copy=True)),
    )
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *args, **kwargs: warnings.append(args[2]),
    )

    window._preview_averaged_reference()

    assert warnings == []
    assert len(displayed) == 1
    assert float(displayed[0].mean()) == pytest.approx(50.0)
    assert window._loader is None
    window.close()


def test_preprocessed_reference_preview_requests_analysis_input_instead_of_asserting(
        qapp, monkeypatch, tmp_path):
    reference = tmp_path / "preprocessed-reference"
    reference.mkdir()
    cv2.imwrite(
        str(reference / "frame0.png"),
        np.full((16, 16, 3), 80, dtype=np.uint8),
    )
    window = MainWindow()
    window._chk_ref_avg.setChecked(True)
    _select_combo_data(window._combo_ref_source, "folder")
    window._ref_source_path = str(reference)
    monkeypatch.setattr(window._imaging_panel, "stage_enabled", lambda: True)
    monkeypatch.setattr(
        window._imaging_panel, "has_enabled_steps", lambda: True)
    messages = []
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda *args, **kwargs: messages.append(args[2]),
    )

    window._preview_averaged_reference()

    assert messages == ["先に入力データを読み込んでください。"]
    assert window._reference_preview_request is None
    assert window._imaging_thread is None
    window.close()


def test_right_clicking_another_subset_preserves_graph_field_and_view(qapp):
    """Moving a pin must not reapply the main heatmap field to an open graph."""
    window = MainWindow()
    window._thread = None
    window._results = [_result(1.0), _result(2.0)]

    window._on_subset_right_clicked(0, 0)
    dialog = window._subset_ts_dialog
    assert dialog is not None
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("u"))
    dialog._zoom_xlim = (1.1, 1.8)
    dialog._zoom_ylim = (-0.25, 0.25)

    window._on_subset_right_clicked(1, 1)

    assert dialog._field == "u"
    assert dialog._combo_field.currentData() == "u"
    assert dialog._zoom_xlim == (1.1, 1.8)
    assert dialog._zoom_ylim == (-0.25, 0.25)
    window.close()


def test_close_cancels_and_waits_for_silent_corrected_prewarm(qapp):
    """Check cancellation and waiting when closing with a silent correction worker."""
    calls = []

    class Worker:
        running = True

        def isRunning(self):
            return self.running

        def cancel(self):
            calls.append("cancel")

        def wait(self, timeout):
            calls.append(("wait", timeout))
            self.running = False
            return True

    window = MainWindow()
    window._corrected_worker = Worker()
    window._corrected_worker_silent = True

    assert window.close() is True
    assert calls == ["cancel", ("wait", 5000)]


def test_corrected_worker_never_blocks_other_gui_actions(main_window):
    """A correction cache worker remains background work for either old flag."""
    class Worker:
        @staticmethod
        def isRunning():
            return True

    window = main_window
    try:
        window._corrected_worker = Worker()
        window._corrected_worker_silent = True
        assert window._is_busy() is False
        window._corrected_worker_silent = False
        assert window._is_busy() is False
    finally:
        window._corrected_worker = None


@pytest.mark.parametrize("overlay_active", [False, True])
def test_corrected_cache_never_shows_or_hides_busy_overlay(
        main_window, monkeypatch, overlay_active):
    class Busy:
        def __init__(self):
            self.active = overlay_active
            self.shown = []
            self.updated = []
            self.hidden = 0

        def is_active(self):
            return self.active

        def show_busy(self, *args, **kwargs):
            self.shown.append((args, kwargs))
            self.active = True

        def hide_busy(self):
            self.hidden += 1
            self.active = False

        def update_progress(self, *args, **kwargs):
            self.updated.append((args, kwargs))

    class Worker:
        @staticmethod
        def isRunning():
            return True

        @staticmethod
        def deleteLater():
            pass

    window = main_window
    busy = Busy()
    monkeypatch.setattr(window, "_busy", busy)
    raw = [_result(), _result(1.0)]
    window._results = raw
    key = window._corrected_dialog_cache_key(raw)
    worker = Worker()
    try:
        window._corrected_worker = worker
        window._corrected_worker_key = key
        window._corrected_worker_silent = False
        window._corrected_worker_busy_shown = False
        assert window._get_corrected_results_for_dialog(raw) is None
        window._on_current_corrected_results_ready(worker, key, raw)
        window._on_current_corrected_worker_finished(worker)
        assert busy.shown == []
        assert busy.updated == []
        assert busy.hidden == 0
        assert busy.active == overlay_active
    finally:
        window._corrected_worker = None
        window._corrected_worker_key = None


def test_busy_display_change_redraws_the_shown_frame_immediately(
        qapp, monkeypatch):
    """Redraw the shown frame at once; the all-frame work waits for busy to clear."""
    window = MainWindow()
    redraws = []
    window._dependent_display_refresh_scheduled = True
    monkeypatch.setattr(window, "_update_display", lambda: redraws.append(True))

    window._defer_dependent_display_refresh(request_finite_cache=True)

    assert redraws == [True]
    assert window._dependent_display_refresh_pending
    assert window._dependent_display_refresh_request_finite
    window._dependent_display_refresh_pending = False
    window.close()


def test_dynamic_field_translation_and_finite_field_set(qapp):
    previous = get_language()
    set_language("en")
    window = MainWindow()
    try:
        _enable_research_preview(window)
        window._chk_incompressibility.setChecked(True)
        linear = window._combo_incomp_formula.findData("linear")
        window._combo_incomp_formula.setCurrentIndex(linear)
        window._refresh_overlay_combo()
        assert window._combo_overlay.findText("Correlation") >= 0
        assert window._combo_overlay.findData("gamma_eq") >= 0

        # With a narrow selector, the popup minimum width must cover each label
        # plus the scrollbar without widening the selector itself.
        window._combo_overlay.setFixedWidth(60)
        window._refresh_overlay_combo()
        popup_view = window._combo_overlay.view()
        longest_text = max(
            popup_view.fontMetrics().horizontalAdvance(
                window._combo_overlay.itemText(i))
            for i in range(window._combo_overlay.count())
        )
        scrollbar_width = window._combo_overlay.style().pixelMetric(
            QStyle.PixelMetric.PM_ScrollBarExtent,
            None,
            window._combo_overlay,
        )
        assert popup_view.minimumWidth() >= longest_text + scrollbar_width
        assert window._combo_overlay.width() == 60

        finite = window._combo_incomp_formula.findData("finite")
        window._combo_incomp_formula.setCurrentIndex(finite)
        window._refresh_overlay_combo()
        assert window._combo_overlay.findData("ezz_finite") >= 0
        assert window._combo_overlay.findData("gamma_eq") == -1
    finally:
        window.close()
        set_language(previous)


def test_analysis_terminal_states_and_unavailable_quality(qapp, monkeypatch):
    window = MainWindow()
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    window._thread = SimpleNamespace(
        results=[], results_first_rel_idx=1, isRunning=lambda: False
    )
    window._lbl_status_backend.setText("Analyzing")
    window._on_analysis_done(False)
    assert "Analyzing" not in window._lbl_status_backend.text()

    window._lbl_status_backend.setText("Analyzing")
    window._on_error("failure")
    assert "Analyzing" not in window._lbl_status_backend.text()

    result = _result(correlation=np.full((2, 2), np.nan))
    window._analysis_params = SimpleNamespace(method="muDIC")
    window._update_quality_summary(result)
    assert window._lbl_quality_summary.text() == tr(
        "相関: このmuDIC解析結果には点ごとの相関値がありません")
    assert window._quality_color(np.nan, unavailable=True) == (208, 64, 255)
    assert window._quality_color(np.nan) == (0, 0, 220)
    window._thread = None
    window.close()


def test_analysis_lock_covers_advanced_and_reference_controls(qapp):
    window = MainWindow()
    advanced = (
        window._chk_global_motion, window._chk_carryover,
        window._spin_disp_smooth, window._spin_strain_window,
        window._chk_disp_reg, window._chk_ghost,
        window._combo_subpixel, window._combo_icgn_interp,
        window._combo_icgn_shape,
        window._combo_strain_source, window._spin_mudic_tol,
        window._spin_mudic_max_iter,
        window._chk_ref_avg, window._combo_ref_source,
        window._spin_ref_start, window._spin_ref_end, window._spin_ref_step,
    )

    window._set_param_widgets_enabled(False)
    assert all(not widget.isEnabled() for widget in advanced)

    window._set_param_widgets_enabled(True)
    assert window._chk_ref_avg.isEnabled()
    assert not window._combo_ref_source.isEnabled()  # custom reference is OFF
    assert not window._spin_disp_reg_wavelength.isEnabled()  # regularization is OFF
    window.close()


def test_project_provenance_uses_analysis_start_snapshot(qapp):
    window = MainWindow()
    window._spin_subset.setValue(21)
    window._spin_frame_start.setValue(10)
    window._chk_ref_avg.setChecked(True)
    window._spin_ref_start.setValue(3)
    window._analysis_params = window._build_current_params()
    window._analysis_preset_snapshot = window._preset_dict()

    # Simulate later UI edits; saved results must retain the settings captured
    # when analysis started.
    window._spin_subset.setValue(51)
    window._spin_frame_start.setValue(20)
    window._spin_ref_start.setValue(7)

    preset = window._project_preset_dict()
    assert preset["subset_size"] == 21
    assert preset["frame_start"] == 10
    assert preset["ref_start"] == 3
    window.close()


def test_temporal_filter_does_not_report_unselected_or_too_short_as_applied(
        qapp, monkeypatch):
    window = MainWindow()
    messages = []
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda _parent, _title, message, *args: messages.append(str(message)),
    )
    window._results = [_result()]

    window._on_tfilter_apply_clicked()
    assert "選択されていません" in messages[-1]
    assert window._tfilter_worker is None

    window._chk_tf_ma.setChecked(True)
    window._on_tfilter_apply_clicked()
    assert "3フレーム以上" in messages[-1]
    assert window._tfilter_worker is None
    window._results = []
    window.close()


@pytest.mark.parametrize(
    ("stored_measure", "stored_exx"),
    [
        (STRAIN_MEASURE_GREEN_LAGRANGE, 0.22),
        (STRAIN_MEASURE_TRUE, np.log(1.2)),
    ],
    ids=("green-lagrange", "true"),
)
def test_stored_finite_strain_converts_to_engineering_in_graph(
        main_window, stored_measure, stored_exx):
    """A 1.2 stretch gives engineering strain 0.2 for the display and graphs."""
    _select_combo_data(main_window._combo_strain_measure,
                       STRAIN_MEASURE_ENGINEERING)
    _select_combo_data(main_window._combo_display_mode, "heatmap_raw")
    _select_combo_data(main_window._combo_overlay, "exx")
    main_window._thread = None
    main_window._results_generation += 1
    main_window._result_strain_measure_value = stored_measure
    main_window._clear_strain_measure_cache()
    stored = _finite_stretch_result(stored_exx)
    main_window._results = [stored]

    converted = main_window._apply_strain_measure(stored)
    assert converted is not None
    np.testing.assert_allclose(converted.exx, 0.2, rtol=0.0, atol=1e-12)

    graph_results = main_window._apply_measure_to_results_for_dialog(
        main_window._results)
    assert graph_results is not None
    np.testing.assert_allclose(
        graph_results[0].exx, 0.2, rtol=0.0, atol=1e-12)


def test_display_mode_change_refreshes_open_subset_dialog(
        main_window, monkeypatch):
    calls = []
    monkeypatch.setattr(
        main_window, "_update_display", lambda: calls.append("display"))
    monkeypatch.setattr(
        main_window, "_refresh_subset_dialog_if_open",
        lambda: calls.append("dialog"),
    )

    main_window._on_display_mode_changed()

    assert calls == ["display", "dialog"]


@pytest.mark.parametrize("corrected", [False, True])
def test_filtered_mode_draws_its_source_while_the_result_is_stale(
        main_window, monkeypatch, corrected):
    # Enough results for the filter to be calculated.
    main_window._results = [_result(float(index)) for index in range(3)]
    main_window._chk_tf_median.setChecked(True)
    main_window._chk_correction.setChecked(corrected)
    main_window._tfilter_cache = [_result(1.0)]
    main_window._tfilter_cache_key = main_window._tfilter_cache_key_now()
    main_window._sync_profile_display_modes(refresh_views=False)
    combo = main_window._combo_display_mode
    combo.blockSignals(True)
    combo.setCurrentIndex(combo.findData("heatmap_filtered"))
    combo.blockSignals(False)
    monkeypatch.setattr(
        main_window, "_tfilter_cache_valid", lambda: False)
    calls = []
    monkeypatch.setattr(
        main_window, "_sync_temporal_filter_visibility", lambda: None)
    monkeypatch.setattr(
        main_window, "_update_display", lambda: calls.append("display"))
    monkeypatch.setattr(
        main_window, "_refresh_subset_dialog_if_open",
        lambda: calls.append("dialog"),
    )

    main_window.statusBar().clearMessage()

    main_window._on_tfilter_changed()

    # The view stays (its result is calculated again in the background) and
    # draws its source meanwhile; nothing reports a return.
    expected = "heatmap_corrected" if corrected else "heatmap_raw"
    assert combo.currentData() == "heatmap_filtered"
    assert main_window._selected_display_mode() == expected
    assert calls == ["display", "dialog"]
    assert main_window.statusBar().currentMessage() == ""


def test_tfilter_invalidation_updates_mode_but_restore_can_defer_it(
        main_window):
    main_window._chk_correction.setChecked(True)
    main_window._chk_tf_median.setChecked(True)
    combo = main_window._combo_display_mode
    main_window._tfilter_cache = [_result(1.0)]
    main_window._tfilter_cache_key = main_window._tfilter_cache_key_now()
    main_window._sync_profile_display_modes(refresh_views=False)
    _select_combo_data(combo, "heatmap_filtered")

    main_window._invalidate_tfilter_cache(preserve_display_choice=True)

    assert combo.currentData() == "heatmap_filtered"
    main_window._tfilter_cache = [_result(2.0)]
    main_window._tfilter_cache_key = main_window._tfilter_cache_key_now()
    assert main_window._return_filtered_display_to_corrected() is False
    assert combo.currentData() == "heatmap_filtered"

    main_window._invalidate_tfilter_cache()
    assert combo.currentData() == "heatmap_corrected"
    assert combo.findData("heatmap_filtered") == -1


def test_standard_profile_refreshes_dialog_after_temporal_mode_is_removed(
        main_window, monkeypatch):
    _enable_research_preview(main_window)
    monkeypatch.setattr(
        main_window, "_temporal_integration_cache_valid", lambda: True)
    main_window._sync_profile_display_modes(refresh_views=False)
    _select_combo_data(main_window._combo_display_mode, "heatmap_temporal_p")
    calls = []
    monkeypatch.setattr(
        main_window, "_update_display", lambda: calls.append("display"))
    monkeypatch.setattr(
        main_window, "_refresh_subset_dialog_if_open",
        lambda: calls.append("dialog"),
    )

    main_window._ui_profile_policy = UiProfilePolicy(UiProfile.STANDARD)
    main_window._apply_ui_profile_visibility()

    assert main_window._combo_display_mode.currentData() == "heatmap_raw"
    assert calls == ["display", "dialog"]


def test_active_pin_survives_refresh_and_pruning(main_window):
    view = main_window._viewport
    gy, gx = np.indices((3, 3))
    view.set_pins([(2, 2), (0, 0), (1, 1)], active=1)
    view.set_subset_picking_enabled(True, gx, gy)
    assert view.pinned_subset() == (0, 0)
    view.set_subset_picking_enabled(True, gx[:2, :2], gy[:2, :2])
    assert view.active_pin_index() == 0
    assert view.pinned_subset() == (0, 0)


def test_dragged_roi_intersects_image_before_setting_width_and_height(main_window):
    main_window._image_size = (80, 120)
    main_window._on_roi_picked_from_view(-10, -15, 60, 50)
    controls = (main_window._spin_roi_x, main_window._spin_roi_y,
                main_window._spin_roi_w, main_window._spin_roi_h)
    assert tuple(control.value() for control in controls) == (0, 0, 50, 35)
    main_window._on_roi_picked_from_view(-20, -20, 8, 8)
    assert tuple(control.value() for control in controls) == (0, 0, 50, 35)


def test_subset_nearest_point_ignores_nan_centres(main_window):
    view = main_window._viewport
    gx = np.array([[np.nan, 10.0], [20.0, np.nan]])
    gy = np.array([[np.nan, 5.0], [5.0, np.nan]])
    view.set_subset_picking_enabled(True, gx, gy)
    pos = SimpleNamespace(x=lambda: 9.0, y=lambda: 5.0)

    assert view._nearest_subset(pos) == (0, 1)

    view.set_subset_picking_enabled(
        True, np.full((1, 2), np.nan), np.full((1, 2), np.nan))
    assert view._nearest_subset(pos) is None


def test_subset_picking_uses_the_geometry_currently_drawn(
        main_window, monkeypatch):
    raw = _result()
    shown = _result()
    shown.grid_x = shown.grid_x + 25.0
    shown.grid_y = shown.grid_y + 15.0
    main_window._thread = None
    main_window._results = [raw]
    main_window._current_result = raw
    monkeypatch.setattr(
        main_window, "_selected_display_mode", lambda: "heatmap_corrected")
    monkeypatch.setattr(
        main_window, "_select_result_for_mode", lambda _result, _mode: shown)

    main_window._refresh_subset_picking()

    np.testing.assert_array_equal(
        main_window._viewport._subset_centers_x, shown.grid_x)
    np.testing.assert_array_equal(
        main_window._viewport._subset_centers_y, shown.grid_y)


def test_progressive_subset_reasons_use_english_separator(main_window):
    _enable_research_preview(main_window)
    method_index = main_window._combo_method.findData("muDIC")
    assert method_index >= 0
    main_window._combo_method.setCurrentIndex(method_index)
    main_window._chk_update_ref.setChecked(True)
    previous_language = get_language()
    set_language("en")
    try:
        main_window._sync_progressive_subset_compatibility()
        message = main_window._progressive_subset_panel.compatibility_label.text()
        assert message.startswith(tr("現在の解析条件では使用できません: {reason}").format(reason=""))
        assert "; " in message and "、" not in message
    finally:
        set_language(previous_language)


def test_progressive_icgn_compatibility_tracks_strain_source_signal(main_window):
    _enable_research_preview(main_window)
    label = main_window._progressive_subset_panel.compatibility_label
    method_index = main_window._combo_method.findData("TplMatch")
    subpixel_index = main_window._combo_subpixel.findData("icgn")
    grid_index = main_window._combo_strain_source.findData("grid")
    affine_index = main_window._combo_strain_source.findData("icgn_affine")
    assert min(method_index, subpixel_index, grid_index, affine_index) >= 0
    main_window._combo_method.setCurrentIndex(method_index)
    main_window._chk_update_ref.setChecked(False)
    main_window._chk_global_motion.setChecked(False)
    main_window._chk_carryover.setChecked(False)
    main_window._combo_strain_source.setCurrentIndex(grid_index)
    main_window._combo_subpixel.setCurrentIndex(subpixel_index)
    main_window._sync_progressive_subset_compatibility()

    assert label.text() == tr("ZNCC・固定参照で使用できます。")

    # currentIndexChanged is wired directly to compatibility refresh.
    main_window._combo_strain_source.setCurrentIndex(affine_index)
    assert "格子微分" in label.text()
    assert label.toolTip() == ""


def _progressive_carryover_controls(window) -> None:
    _enable_research_preview(window)
    window._combo_method.setCurrentIndex(window._combo_method.findData("TplMatch"))
    window._chk_update_ref.setChecked(False)
    window._chk_global_motion.setChecked(False)
    window._combo_strain_source.setCurrentIndex(window._combo_strain_source.findData("grid"))
    window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData("icgn"))
    window._chk_carryover.setChecked(True)
    assert window._carryover_enabled()


def test_progressive_subset_is_available_with_incremental_initial_guess(main_window):
    panel = main_window._progressive_subset_panel
    _progressive_carryover_controls(main_window)
    panel.enabled_checkbox.setChecked(False)
    assert panel.compatibility_label.text() == tr("ZNCC・固定参照で使用できます。")
    panel.enabled_checkbox.setChecked(True)
    # Since 1.25.0 the combination may also run on the GPU: the label is the
    # ordinary one and the tooltip explains the combined matching.
    assert panel.compatibility_label.text() == tr("ZNCC・固定参照で使用できます。")
    assert panel.compatibility_label.toolTip() == tr(
        "IC-GNでは毎フレーム全点、放物線・ガウスでは前の解がない点や探索に失敗した点だけを、大きいサブセットから順に照合します。\n"
        "GPUは、対応条件を満たし、このPCでの動作確認に合格した場合に使えます。"
    )


def test_start_runs_progressive_subset_with_incremental_initial_guess(
        main_window, monkeypatch):
    from src.gui import app_window as window_module

    _progressive_carryover_controls(main_window)
    main_window._spin_search.setValue(12)
    panel = main_window._progressive_subset_panel
    panel.enabled_checkbox.setChecked(True)
    assert panel.configuration().enabled
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_k: warnings.append(args))
    created = []

    class _Signal:
        def connect(self, _slot):
            pass

    class _Worker:
        def __init__(self, _loader, params, **_kwargs):
            created.append(params)
            for name in ("progress", "frame_count", "frame_ready", "status",
                         "input_notice", "cpu_parallel_planned",
                         "analysis_done", "error", "finished"):
                setattr(self, name, _Signal())

        def start(self):
            pass

        def isRunning(self):
            return False

    monkeypatch.setattr(window_module, "AnalysisThread", _Worker)
    try:
        main_window._start_dic_analysis()
    finally:
        main_window._thread = None
        main_window._analysis_in_progress = False
        main_window._set_param_widgets_enabled(True)
        if main_window._busy is not None:
            main_window._busy.hide_busy()

    assert warnings == []
    assert len(created) == 1
    params = created[0]
    assert params.fixed_reference_carryover and not params.update_reference
    assert params.extra["progressive_subset"]["enabled"] is True
    assert params.subpixel_method == "icgn" and params.strain_source == "grid"


def test_temporal_status_recovers_when_settings_return_to_cached_values(
        main_window):
    main_window._thread = None
    main_window._results = [_result() for _ in range(25)]
    main_window._spin_fps.setValue(2000.0)
    panel = main_window._temporal_integration_panel
    # Both fields start unset; supply explicit settings before building the cache.
    panel._window_spin.setValue(21)
    panel._cutoff_spin.setValue(200.0)
    main_window._temporal_integration_cache = list(main_window._results)
    main_window._temporal_integration_cache_key = (
        main_window._temporal_integration_cache_key_now()
    )
    main_window._temporal_integration_meta = {}
    original_cutoff = panel._cutoff_spin.value()

    panel._cutoff_spin.setValue(original_cutoff - 10.0)
    assert panel.status_state() == "warning"
    assert not main_window._temporal_integration_cache_valid()

    panel._cutoff_spin.setValue(original_cutoff)
    assert main_window._temporal_integration_cache_valid()
    assert panel.status_state() == "success"
    assert "再計算" not in panel._status_label.text()


def test_stale_temporal_result_refreshes_open_subset_dialog(
        main_window, monkeypatch):
    calls = []
    panel = SimpleNamespace(
        set_status=lambda *args: calls.append("status"),
        clear_diagnostics=lambda: calls.append("clear"),
        set_diagnostics=lambda *_args: calls.append("diagnostics"),
    )
    monkeypatch.setattr(main_window, "_temporal_integration_panel", panel)
    monkeypatch.setattr(main_window, "_temporal_integration_cache", [object()])
    monkeypatch.setattr(
        main_window, "_temporal_integration_cache_valid", lambda: False)
    monkeypatch.setattr(
        main_window, "_sync_temporal_integration_input_context", lambda: None)
    monkeypatch.setattr(
        main_window, "_return_temporal_display_to_raw",
        lambda: calls.append("raw"),
    )
    monkeypatch.setattr(
        main_window, "_update_display", lambda: calls.append("display"))
    monkeypatch.setattr(
        main_window, "_refresh_subset_dialog_if_open",
        lambda: calls.append("dialog"),
    )

    main_window._on_temporal_integration_parameters_changed()

    assert calls[-3:] == ["raw", "display", "dialog"]


def test_preset_path_load_is_blocked_while_busy(main_window, monkeypatch):
    monkeypatch.setattr(main_window, "_is_busy", lambda: True)
    monkeypatch.setattr(
        main_window,
        "_begin_io_busy",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("preset I/O must not start while busy")),
    )

    main_window._load_preset_path("unused.json")

    assert "処理中はプリセットを読み込めません" in (
        main_window.statusBar().currentMessage())


def test_stage3_preflight_rejects_an_unrelated_running_feature(
        main_window, monkeypatch):
    monkeypatch.setattr(main_window, "_is_research_preview", lambda: True)
    monkeypatch.setattr(main_window, "_is_busy", lambda: True)
    main_window._stage3_worker = None
    main_window._popt_worker = None

    assert "別の処理" in main_window._stage3_start_preflight_reason()


def test_stage3_cleanup_does_not_reenable_optimizer_during_another_run(
        main_window, monkeypatch):
    monkeypatch.setattr(main_window, "_is_busy", lambda: True)
    main_window._loader = SimpleNamespace(
        start=0, step=1, total_frames=lambda: 10, close=lambda: None)
    main_window._popt_btn_run.setEnabled(True)

    main_window._set_stage3_running_ui(False)
    assert main_window._popt_btn_run.isEnabled() is False


def test_playback_uses_source_fps_divided_by_frame_step_and_keeps_step_one(
        main_window):
    main_window._spin_fps.setValue(1000.0)
    main_window._loader = SimpleNamespace(
        start=0, step=5, total_frames=lambda: 100, close=lambda: None)

    main_window._setup_playback(100)
    playback = main_window._playback
    assert playback is not None
    playback.set_speed(1.0)
    playback.set_skip(1)
    assert playback._fps_target == pytest.approx(200.0)
    assert playback.predicted_duration_sec() == pytest.approx(0.5)

    main_window._on_input_fps_changed(500.0)
    assert playback._fps_target == pytest.approx(100.0)
    # Calling the handler directly updates playback without changing the spinbox.
    assert main_window._spin_fps.value() == pytest.approx(1000.0)

    main_window._loader.step = 1
    main_window._setup_playback(100)
    playback = main_window._playback
    assert playback is not None
    playback.set_speed(1.0)
    playback.set_skip(1)
    assert playback._fps_target == pytest.approx(1000.0)
    assert playback.predicted_duration_sec() == pytest.approx(0.1)
