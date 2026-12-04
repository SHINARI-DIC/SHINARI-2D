"""Check display framing, source-frame numbering, and result-series alignment.

Synthetic image folders and result arrays exercise the GUI and export paths.
"""

import json
import os
import time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from src import i18n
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


def _move_and_wait_for_frame(window, move, index, timeout=5.0):
    """Run ``move`` and wait until the requested frame reaches the GUI thread.

    The background loader publishes frames asynchronously, so the slider and
    label are checked after the requested image has been delivered.
    """
    delivered = []

    def record(delivered_index, _frame):
        delivered.append(delivered_index)

    window._playback.frame_changed.connect(record)
    try:
        move()
        deadline = time.monotonic() + timeout
        while index not in delivered and time.monotonic() < deadline:
            QTest.qWait(5)
    finally:
        window._playback.frame_changed.disconnect(record)
    assert index in delivered


def _wait_until_displayed(window, timeout=10.0):
    """Wait until no display request is waiting for prepared values."""
    deadline = time.monotonic() + timeout
    while (window._pending_playback_display is not None
           and time.monotonic() < deadline):
        QTest.qWait(5)
    assert window._pending_playback_display is None


# ----------------------------------------------------------
# Display update on analysis completion and automatic region zoom.
# ----------------------------------------------------------

def test_fit_to_rect_zooms_into_roi(main_window):
    """Confirms ZoomGraphicsView.fit_to_rect zooms to the given rectangle."""
    # load a dummy image
    img = np.zeros((320, 1280, 3), dtype=np.uint8)
    from PySide6.QtGui import QImage
    qimg = QImage(img.data, 1280, 320, 1280 * 3, QImage.Format_RGB888).copy()
    main_window._viewport.set_image(qimg)
    # scale at fit-to-whole
    full_scale = main_window._viewport._scale
    # fit to a 400x110 ROI
    main_window._viewport.fit_to_rect(400, 105, 400, 110, padding_ratio=0.25)
    roi_scale = main_window._viewport._scale
    # zooming into the ROI should be a larger scale than the whole-image view
    assert roi_scale > full_scale, (
        f"ROI fit should zoom in: roi={roi_scale} vs full={full_scale}"
    )
    # A system ROI auto-zoom is tracked separately from a manual zoom: it must
    # not set _user_zoomed (which would freeze the view against the next
    # analysis re-fit), but it still keeps the framing across set_image.
    assert main_window._viewport._auto_zoomed is True
    assert main_window._viewport._user_zoomed is False
    main_window._viewport.set_image(qimg)   # a frame change must not snap back
    assert main_window._viewport._scale > full_scale


def test_main_view_wheel_without_vertical_delta_does_not_zoom(main_window):
    """A horizontal-only or zero-delta wheel event must not zoom the main view."""
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QImage, QWheelEvent

    view = main_window._viewport
    image = QImage(64, 48, QImage.Format_Grayscale8)
    image.fill(128)
    view.set_image(image)

    def wheel(dx, dy):
        position = QPointF(10.0, 10.0)
        return QWheelEvent(
            position, view.mapToGlobal(position.toPoint()), QPoint(0, 0),
            QPoint(dx, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)

    start_scale = view._scale
    view.wheelEvent(wheel(0, 120))
    zoomed_scale = view._scale
    assert zoomed_scale == pytest.approx(start_scale * view._ZOOM_IN)
    assert view._user_zoomed is True

    for dx, dy in ((120, 0), (-120, 0), (0, 0)):
        event = wheel(dx, dy)
        view.wheelEvent(event)
        assert not event.isAccepted()
    assert view._scale == pytest.approx(zoomed_scale)

    view.wheelEvent(wheel(0, -120))
    assert view._scale == pytest.approx(start_scale)


def test_playback_slider_uses_absolute_frame_numbers(main_window, sample_folder):
    """Check zero-based source-frame indices in the slider and label.

    With an analysis range start>0, the slider's min/max become start..start+N-1, and the
    label shows "Frame {absolute}" too. The internal PlaybackController keeps running on a
    0-based relative index, but slider operation and display stay consistent using absolute
    values.
    """
    # The label text under test ("Frame N / M") is the English wording, so the
    # active language must be switched to English before it is generated
    previous = i18n.get_language()
    try:
        i18n.set_language("en")

        # load with start=2, end=6 (= 4 frames) out of the 6 samples
        main_window._loader = ImageLoader.from_folder(
            str(sample_folder), start=2, end=6,
        )
        main_window._spin_frame_start.setValue(2)
        main_window._spin_frame_end.setValue(6)
        main_window._post_load()

        # the slider operates on absolute values
        assert main_window._slider_frame.minimum() == 2
        assert main_window._slider_frame.maximum() == 5      # 2 + 4 - 1
        assert main_window._slider_frame.value() == 2        # initial value = start
        assert "Frame 2 / 5" in main_window._lbl_playback_pos.text()
        # the PlaybackController stays 0-based relative internally
        assert main_window._playback is not None
        assert main_window._playback.total() == 4
        assert main_window._playback.index() == 0
        assert main_window._playback_offset() == 2

        # jumping via the relative index -> the slider displays the absolute value
        _move_and_wait_for_frame(
            main_window, lambda: main_window._pb_set_index(2), 2)  # relative 2 = absolute 4
        assert main_window._slider_frame.value() == 4
        assert "Frame 4 / 5" in main_window._lbl_playback_pos.text()
        assert main_window._playback.index() == 2

        # moving the slider directly (absolute value) -> the PlaybackController converts it to relative
        _move_and_wait_for_frame(
            main_window, lambda: main_window._slider_frame.setValue(5), 3)
        assert main_window._playback.index() == 3   # relative = 5 - 2
    finally:
        i18n.set_language(previous)


# ----------------------------------------------------------
# Frame-range offset handling.
# ----------------------------------------------------------

def test_playback_abs_frame_accounts_for_step(main_window, sample_folder):
    """With step>1, confirms the slider range/label/_abs_frame correctly reflect the
    source-frame index = start + idx*step."""
    # The label text under test ("Frame N / M") is the English wording, so the
    # active language must be switched to English before it is generated
    previous = i18n.get_language()
    try:
        i18n.set_language("en")

        # start=0, end=6, step=2 out of 6 frames -> total=3 (physical 0,2,4)
        main_window._loader = ImageLoader.from_folder(
            str(sample_folder), start=0, end=6, step=2,
        )
        main_window._spin_frame_start.setValue(0)
        main_window._spin_frame_end.setValue(6)
        main_window._spin_frame_step.setValue(2)
        main_window._post_load()

        assert main_window._playback_step() == 2
        assert main_window._playback.total() == 3
        # _abs_frame reflects the step multiplier
        assert main_window._abs_frame(0) == 0
        assert main_window._abs_frame(1) == 2
        assert main_window._abs_frame(2) == 4
        # the slider range is [0, (3-1)*2] = [0, 4], unit move = step
        assert main_window._slider_frame.minimum() == 0
        assert main_window._slider_frame.maximum() == 4
        assert main_window._slider_frame.singleStep() == 2

        # relative 1 -> displays physical frame 2
        _move_and_wait_for_frame(main_window, lambda: main_window._pb_set_index(1), 1)
        assert main_window._slider_frame.value() == 2
        assert "Frame 2 / 4" in main_window._lbl_playback_pos.text()

        # moving the slider to absolute 4 -> relative = round((4-0)/2) = 2
        _move_and_wait_for_frame(
            main_window, lambda: main_window._slider_frame.setValue(4), 2)
        assert main_window._playback.index() == 2
    finally:
        i18n.set_language(previous)


def test_lookup_result_offset_standard_and_averaging(main_window):
    """_lookup_result_for_index follows the first result's relative frame index.

    Standard (first=1): results[k] <-> relative frame k+1; idx=0 is the reference, None.
    Averaged (first=0): results[k] <-> relative frame k; idx=0 also has a result.
    """
    main_window._thread = None
    main_window._results = ["r0", "r1", "r2", "r3"]

    # standard mode
    main_window._results_first_rel_idx = 1
    assert main_window._lookup_result_for_index(0) is None      # reference frame
    assert main_window._lookup_result_for_index(1) == "r0"
    assert main_window._lookup_result_for_index(4) == "r3"
    assert main_window._lookup_result_for_index(5) is None      # out of range

    # reference-averaging mode (the first frame has a result too)
    main_window._results_first_rel_idx = 0
    assert main_window._lookup_result_for_index(0) == "r0"      # a result at the very first frame!
    assert main_window._lookup_result_for_index(3) == "r3"
    assert main_window._lookup_result_for_index(4) is None      # out of range


def test_analysis_thread_sets_first_rel_idx(sample_folder, app):
    """AnalysisThread sets the first result's relative frame index.

    Standard=1 (the first frame is consumed as the reference, len=total-1);
    reference-averaged=0 (every frame is analyzed, len=total).
    """
    from src.gui.app_window import AnalysisThread
    from src.core.reference_builder import ReferenceFrameConfig

    params = DICParameters(
        subset_size=21, step_size=20, search_range=10, update_reference=False,
    )

    loader = ImageLoader.from_folder(str(sample_folder))
    th = AnalysisThread(loader, params)
    th.run()
    assert th.results_first_rel_idx == 1
    assert len(th._all_results) == loader.total_frames() - 1

    loader2 = ImageLoader.from_folder(str(sample_folder))
    cfg = ReferenceFrameConfig(enabled=True, n_frames=2, start_offset=0)
    th2 = AnalysisThread(loader2, params, ref_config=cfg)
    th2.run()
    assert th2.results_first_rel_idx == 0
    assert len(th2._all_results) == loader2.total_frames()


def test_analysis_thread_range_reference_separate_source(tmp_path, app):
    """Analyzes every frame with a range-mode reference (separate source / independent range).

    Uses a same-size reference from a folder different from the analysis one; confirms first_rel_idx=0 and the result count equals the total frame count.
    """
    from src.gui.app_window import AnalysisThread
    from src.core.reference_builder import ReferenceFrameConfig

    ana = tmp_path / "ana"; ref = tmp_path / "ref"
    ana.mkdir(); ref.mkdir()
    rng = np.random.default_rng(7)
    base = (rng.random((96, 96)) * 255).astype(np.uint8)
    for i in range(8):
        cv2.imwrite(str(ana / f"f{i:03d}.png"), base)
    for i in range(4):
        cv2.imwrite(str(ref / f"r{i:03d}.png"), base)

    params = DICParameters(
        subset_size=21, step_size=15, search_range=8, update_reference=False,
    )
    loader = ImageLoader.from_folder(str(ana))
    cfg = ReferenceFrameConfig(
        enabled=True, use_range=True, source_path=str(ref),
        ref_start=0, ref_end=4, ref_step=1,
    )
    th = AnalysisThread(loader, params, ref_config=cfg)
    errs = []
    th.error.connect(lambda m: errs.append(m))
    th.run()
    assert not errs
    assert th.results_first_rel_idx == 0
    assert len(th._all_results) == loader.total_frames()


def test_analysis_thread_range_reference_size_mismatch(tmp_path, app):
    """Emits a clear error and aborts when the reference source size differs from the analysis."""
    from src.gui.app_window import AnalysisThread
    from src.core.reference_builder import ReferenceFrameConfig

    ana = tmp_path / "ana"; ref = tmp_path / "ref"
    ana.mkdir(); ref.mkdir()
    rng = np.random.default_rng(11)
    for i in range(6):
        cv2.imwrite(str(ana / f"f{i:03d}.png"),
                    (rng.random((96, 96)) * 255).astype(np.uint8))
    for i in range(3):
        cv2.imwrite(str(ref / f"r{i:03d}.png"),
                    (rng.random((128, 128)) * 255).astype(np.uint8))

    params = DICParameters(
        subset_size=21, step_size=15, search_range=8, update_reference=False,
    )
    loader = ImageLoader.from_folder(str(ana))
    cfg = ReferenceFrameConfig(
        enabled=True, use_range=True, source_path=str(ref),
        ref_start=0, ref_end=3, ref_step=1,
    )
    th = AnalysisThread(loader, params, ref_config=cfg)
    errs = []
    th.error.connect(lambda m: errs.append(m))
    th.run()
    assert len(th._all_results) == 0
    assert errs and "一致しません" in errs[0]


def test_subset_dialog_xaxis_uses_step_and_first_rel_idx(app):
    """Confirms the subset time-series dialog's X axis equals
    frame_offset + (k + first_rel_idx) * frame_step."""
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog
    from src.core.dic_engine import DICResult

    def mk(val):
        g = np.zeros((2, 2), np.float32)
        return DICResult(
            displacements=np.zeros((2, 2, 2), np.float32),
            correlation=np.ones((2, 2), np.float32),
            exx=np.full((2, 2), float(val), np.float32),
            eyy=g.copy(), exy=g.copy(), grid_x=g.copy(), grid_y=g.copy(),
        )

    dlg = SubsetTimeSeriesDialog()
    results = [mk(i) for i in range(4)]
    # step=3, first_rel_idx=0, offset=2 → [2, 5, 8, 11]
    dlg.update_subset(
        results=results, row=0, col=0, field="exx", fps=None,
        frame_offset=2, base_label="Raw", frame_step=3, first_rel_idx=0,
    )
    xs = list(dlg._ax.lines[0].get_xdata())
    assert xs == [2.0, 5.0, 8.0, 11.0]

    # standard (step=1, first=1, offset=10) -> [11, 12, 13, 14] (legacy compatible)
    dlg.update_subset(
        results=results, row=0, col=0, field="exx", fps=None,
        frame_offset=10, base_label="Raw", frame_step=1, first_rel_idx=1,
    )
    xs2 = list(dlg._ax.lines[0].get_xdata())
    assert xs2 == [11.0, 12.0, 13.0, 14.0]
    dlg.close()


def test_subset_picking_toggles_with_display_mode(
    main_window, sample_folder, monkeypatch, app,
):
    """Check picking flags in heatmap, subset, and vector modes and after clearing results.
    """
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(10)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    for _ in range(10):
        app.processEvents()
    assert len(main_window._results) >= 1

    from src.gui.app_window import DISPLAY_MODES

    # Picking stays on in heatmap mode for the hover-value display.
    # Each check waits for the asynchronously prepared frame to be shown.
    idx = list(DISPLAY_MODES.values()).index("heatmap_raw")
    main_window._combo_display_mode.setCurrentIndex(idx)
    _wait_until_displayed(main_window)
    assert main_window._viewport._subset_picking_enabled is True

    # subset_after mode -> picking ON
    idx = list(DISPLAY_MODES.values()).index("subset_after")
    main_window._combo_display_mode.setCurrentIndex(idx)
    _wait_until_displayed(main_window)
    assert main_window._viewport._subset_picking_enabled is True
    assert main_window._viewport._subset_centers_x is not None

    # picking ON in vectors mode too
    idx = list(DISPLAY_MODES.values()).index("vectors")
    main_window._combo_display_mode.setCurrentIndex(idx)
    _wait_until_displayed(main_window)
    assert main_window._viewport._subset_picking_enabled is True

    # disabled once the results are cleared (no display request is pending,
    # so the refresh is not deferred to a later presentation)
    main_window._current_result = None
    main_window._results = []
    main_window._refresh_subset_picking()
    assert main_window._viewport._subset_picking_enabled is False


def test_subset_timeseries_dialog_opens_and_updates_on_filter(
    main_window, sample_folder, monkeypatch, app,
):
    """Right-click opens the dialog; enabling the temporal filter updates it immediately."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(10)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    for _ in range(10):
        app.processEvents()
    assert len(main_window._results) >= 1

    # switch to subset_after
    from src.gui.app_window import DISPLAY_MODES
    idx = list(DISPLAY_MODES.values()).index("subset_after")
    main_window._combo_display_mode.setCurrentIndex(idx)
    main_window._update_display()
    app.processEvents()

    # equivalent to a right-click
    rows, cols = main_window._viewport._subset_centers_x.shape
    row, col = min(1, rows - 1), min(1, cols - 1)
    main_window._on_subset_right_clicked(row, col)
    app.processEvents()
    assert main_window._subset_ts_dialog is not None
    assert main_window._viewport.selected_subset() == (row, col)

    # confirm update_filter is called with the filter ON
    # (the dialog's internal _filter_params gets updated)
    main_window._chk_tf_median.setChecked(True)
    main_window._spin_tf_median_w.setValue(3)
    main_window._on_tfilter_changed()
    app.processEvents()
    fp = main_window._subset_ts_dialog._filter_params
    assert fp is not None and fp.median_on is True

    # the reference is released when the dialog is closed
    main_window._subset_ts_dialog.close()
    app.processEvents()
    assert main_window._subset_ts_dialog is None


def test_subset_dialog_switches_label_in_corrected_mode(
    main_window, sample_folder, monkeypatch, app,
):
    """Opening the dialog in subset_corrected mode sets base_label to "Corrected"."""
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    main_window._spin_search.setValue(10)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    main_window._toggle_analysis()
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    for _ in range(10):
        app.processEvents()
    assert len(main_window._results) >= 1

    # subset_after -> confirm base_label=Raw
    idx = main_window._combo_display_mode.findData("subset_after")
    assert idx >= 0
    main_window._combo_display_mode.setCurrentIndex(idx)
    main_window._update_display()
    app.processEvents()
    rows, cols = main_window._viewport._subset_centers_x.shape
    r, c = min(1, rows - 1), min(1, cols - 1)
    main_window._on_subset_right_clicked(r, c)
    app.processEvents()
    assert main_window._subset_ts_dialog._base_label == "Raw"
    assert main_window._subset_ts_dialog._chk_raw.text() == "元データ"

    # Enable correction explicitly; choosing a display no longer changes it.
    main_window._chk_correction.setChecked(True)
    # switch to subset_corrected -> right-click the same subset again -> base_label=Corrected
    idx = main_window._combo_display_mode.findData("subset_corrected")
    assert idx >= 0
    main_window._combo_display_mode.setCurrentIndex(idx)
    main_window._update_display()
    app.processEvents()
    main_window._on_subset_right_clicked(r, c)
    app.processEvents()

    # Wait for the correction worker and queued completion before checking
    # the corrected label and cache. Keep the event loop running: after a
    # displayed frame is ready the worker waits until the GUI has shown it.
    worker = getattr(main_window, "_corrected_worker", None)
    deadline = time.monotonic() + 15.0
    while (worker is not None and worker.isRunning()
           and time.monotonic() < deadline):
        QTest.qWait(5)
    assert worker is None or worker.wait(1000)
    for _ in range(10):
        app.processEvents()
    assert main_window._subset_ts_dialog._base_label == "Corrected"
    assert main_window._subset_ts_dialog._chk_raw.text() == "補正後"
    assert getattr(main_window, "_subset_dialog_corrected_cache", None) is not None
    cached = main_window._subset_dialog_corrected_cache[1]
    assert len(cached) == len(main_window._results)


def test_apply_to_1d_series_matches_volume_pipeline():
    """Confirms the 1D wrapper returns the same result as the volume function."""
    from src.core.temporal_filter import (
        TemporalFilterParameters,
        apply_to_1d_series,
        _apply_filters_to_volume,
    )
    rng = np.random.default_rng(0)
    series = rng.standard_normal(80).astype(np.float64)
    # inject a spike
    series[20] += 5.0
    series[55] -= 4.0

    params = TemporalFilterParameters(
        enabled=True, hampel_on=True, hampel_window=5, hampel_n_sigma=2.0,
        median_on=True, median_window=3,
    )
    out_1d = apply_to_1d_series(series, params, fps=100.0)
    out_3d = _apply_filters_to_volume(series.reshape(-1, 1, 1), params, 100.0).ravel()
    np.testing.assert_allclose(out_1d, out_3d, atol=1e-9)

    # filter disabled -> returned unchanged (a copy)
    params_off = TemporalFilterParameters(enabled=False)
    out_off = apply_to_1d_series(series, params_off, fps=100.0)
    np.testing.assert_array_equal(out_off, series)
    # it's a copy, so the original array is not mutated
    assert out_off is not series


def test_analysis_done_auto_fits_small_roi(
    main_window, sample_folder, monkeypatch, app,
):
    """Check auto-zoom flags and a displayed result after analyzing the 40x40 ROI.
    """
    main_window._loader = ImageLoader.from_folder(str(sample_folder))
    main_window._post_load()
    # the sample is 96x96, so set a 40x40 ROI smaller than half the image area
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(8)
    main_window._spin_search.setValue(5)
    main_window._chk_roi.setChecked(True)
    main_window._spin_roi_x.setValue(20)
    main_window._spin_roi_y.setValue(20)
    main_window._spin_roi_w.setValue(40)
    main_window._spin_roi_h.setValue(40)

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)

    main_window._toggle_analysis()
    assert main_window._thread is not None
    assert main_window._thread.wait(15000), "analysis worker did not finish within 15 seconds"
    app.processEvents()
    # spin the event loop a few times until Qt picks up the thread-finished signal
    for _ in range(10):
        app.processEvents()
    assert len(main_window._thread.results) >= 1
    # the display updates on analysis completion and auto-zooms to the ROI
    # (against a 96x96 sample, a 40x40 ROI is under half -> triggers auto-zoom).
    # This is a system auto-zoom, tracked as _auto_zoomed (not _user_zoomed), so
    # a subsequent analysis can still re-fit to a new ROI.
    assert main_window._viewport._auto_zoomed is True
    assert main_window._viewport._user_zoomed is False
    # _current_result is also reliably updated to the last result
    assert main_window._current_result is not None


def test_subset_csv_export_state_raw_vs_corrected(app, tmp_path):
    """Compare CSV bytes from raw and corrected states using synthetic results."""
    from src.core.dic_engine import DICResult
    from src.core.correction import CorrectionParameters
    from src.gui.app_window import _SubsetCsvExportWorker

    rows = cols = 5
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    res = []
    for _t in range(3):
        u = (0.1 * xx).astype(np.float32)
        v = (0.05 * yy).astype(np.float32)
        v[0, 2] += 8.0  # a single outlier on the surface layer
        res.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=np.zeros((rows, cols), np.float32),
            eyy=np.zeros((rows, cols), np.float32),
            exy=np.zeros((rows, cols), np.float32),
            grid_x=(xx + u), grid_y=(yy + v), backend="t",
        ))
    cp = CorrectionParameters(enabled=False, outlier_threshold=2.0,
                              polyfit_window=2, polyfit_degree=2)

    def _run(state, name):
        p = tmp_path / name
        w = _SubsetCsvExportWorker(
            out_path=str(p), results=res, mode="displacement", type_label="変位",
            correction_params=cp, step_size=16, displacement_smoothing_sigma=2.0,
            export_state=state,
        )
        w.run()
        return p.read_bytes()

    raw_bytes = _run("raw", "raw.csv")
    cor_bytes = _run("corrected", "cor.csv")
    # The two export states produce different CSV bytes for this input.
    assert raw_bytes != cor_bytes


def test_subset_csv_export_worker_rejects_bad_state(app, tmp_path):
    """The constructor rejects an invalid export_state value."""
    import pytest as _pytest
    from src.gui.app_window import _SubsetCsvExportWorker
    with _pytest.raises(ValueError, match="export_state"):
        _SubsetCsvExportWorker(out_path=str(tmp_path / "x.csv"), results=[],
                                export_state="bogus")


def test_output_filter_checkbox_exists(main_window):
    """A toggle for applying the post-analysis filter output exists."""
    assert hasattr(main_window, "_chk_tf_apply_output")
    assert main_window._chk_tf_apply_output.isChecked() is False


def test_output_filter_preset_roundtrip(main_window):
    """The tf_apply_on_output setting round-trips through the preset."""
    main_window._chk_tf_apply_output.setChecked(True)
    d = main_window._preset_dict()
    assert d.get("tf_apply_on_output") is True
    main_window._chk_tf_apply_output.setChecked(False)
    main_window._apply_preset(d)
    assert main_window._chk_tf_apply_output.isChecked() is True


