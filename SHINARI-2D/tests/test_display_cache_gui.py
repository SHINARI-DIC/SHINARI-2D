"""Actual GUI adapters use one child and preserve rendering/export contracts."""
from __future__ import annotations

import dataclasses
import json
import os
import time

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtTest import QTest

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import DICParameters, DICResult, recompute_result_strain_measure
from src.gui.display_cache_ui import attach_components, component, load_memory_limit, save_memory_limit
from src.gui.display_preparation import DISPLAY_COMPONENTS, DisplayPreparationService


def _result(i):
    y, x = np.indices((6, 7), dtype=np.float64)
    x, y = x * 10 + 20, y * 10 + 20
    u, v = (.02*x + .002*y + .1*i).astype(np.float32), (-.01*y).astype(np.float32)
    u[3, 3] += 8
    return DICResult(displacements=np.stack((u, v), -1), correlation=x.astype(np.float32)*0+.95,
                     exx=x*0+.02, eyy=y*0-.01, exy=x*0+.001,
                     grid_x=x+u, grid_y=y+v, backend="test")


def _until(predicate, timeout=20):
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        QTest.qWait(5)
    assert predicate()


def _prepare(w):
    w._results = [_result(i) for i in range(6)]
    w._results_first_rel_idx = 0
    w._analysis_params = DICParameters(step_size=10)
    w._current_result = w._results[3]
    w._current_frame = np.arange(120*140, dtype=np.uint8).reshape(120, 140)
    w._reference_frame = w._current_frame
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
    return w._results


def _select_derived_field(w, key="e1"):
    """Draw a derived field: only then are the derived components prepared."""
    with QSignalBlocker(w._combo_overlay):
        w._combo_overlay.setCurrentIndex(w._combo_overlay.findData(key))
    assert w._selected_overlay_key() == key


def _bytes_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def _one_child_per_used_lane(service):
    """Every adapter shares the service's children: no lane restarted its child."""
    stats = service.statistics
    assert 1 <= stats["child_starts"] <= service.lane_count
    assert all(lane["child_starts"] <= 1 for lane in stats["lanes"])


def test_real_process_warms_current_first_and_keeps_gui_responsive(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    order = []
    original = w._on_display_components_ready
    monkeypatch.setattr(w, "_on_display_components_ready", lambda worker, payload: (
        order.append(payload[0]), original(worker, payload)))
    ticks = []
    timer = QTimer(w)
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    _select_derived_field(w)
    w._prewarm_display_components()
    _until(lambda: all(hasattr(r, "_prepared_display_components") for r in raw))
    timer.stop()
    service = w._display_preparation_service
    # The current frame is taken first; with one lane per speculative taker
    # it completes among the first ``speculative_lanes`` frames.
    assert any(item is raw[3] for item in order[:service.speculative_lanes])
    assert ticks
    assert service.child_pid not in (None, os.getpid())
    _one_child_per_used_lane(service)
    for result in raw:
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))


def test_correction_and_finite_adapters_share_process_and_export_pixels(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    params = dataclasses.replace(w._correction_params(), enabled=True)
    settings = dict(displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
                    strain_window=w._spin_strain_window.value(),
                    disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure())
    reference = [apply_correction_to_result(r, params, w._render_step_size(), **settings) for r in raw]
    sig = w._strain_measure_params()
    finite = [recompute_result_strain_measure(r, "green_lagrange", step=sig[0],
              displacement_smoothing_sigma=sig[1], strain_window=sig[2],
              disp_reg_lambda=sig[3], source_measure=w._result_strain_measure()) for r in raw]

    def forbidden(*args, **kwargs):
        raise AssertionError("numerical preparation ran in the GUI process")

    monkeypatch.setattr("src.core.correction.apply_correction_to_result", forbidden)
    monkeypatch.setattr("src.gui.app_window.recompute_result_strain_measure", forbidden)
    w._prewarm_corrected_results_cache()
    w._request_finite_strain_series_cache(raw, "green_lagrange", sig)
    _until(lambda: w._subset_dialog_corrected_cache is not None
           and w._cached_finite_strain_results(raw, "green_lagrange", sig) is not None)
    actual = w._subset_dialog_corrected_cache[1]
    converted = w._cached_finite_strain_results(raw, "green_lagrange", sig)
    for result, expected, changed, finite_expected in zip(actual, reference, converted, finite):
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(result, name), getattr(expected, name))
            _bytes_equal(component(changed, name), getattr(finite_expected, name))
    _one_child_per_used_lane(w._display_preparation_service)
    for mode in ("heatmap_raw", "heatmap_corrected"):
        with QSignalBlocker(w._combo_display_mode):
            w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData(mode))
        for name in ("exx", "e1", "theta_p", "correlation", "u"):
            monkeypatch.setattr(w, "_selected_overlay_key", lambda key=name: key)
            exported = w._compose_display_image(False)
            shown = w._compose_display_image(True)
            _bytes_equal(shown, exported)


@pytest.mark.parametrize("measure", ["green_lagrange", "true"])
def test_completed_correction_primes_changed_measure_for_all_frames(
        main_window, monkeypatch, measure):
    w = main_window
    raw = _prepare(w)
    # A corrected view is offered only with correction (or a temporal filter) on.
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(True)
    w._sync_profile_display_modes(refresh_views=False)
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(
            w._combo_display_mode.findData("heatmap_corrected"))
    assert w._selected_display_mode() == "heatmap_corrected"
    assert w._strain_measure() == w._result_strain_measure() == "engineering"
    assert w._subset_ts_dialog is None
    w._prewarm_corrected_results_cache()
    _until(lambda: w._subset_dialog_corrected_cache is not None
           and w._corrected_worker is None)
    corrected = w._subset_dialog_corrected_cache[1]
    sig = w._strain_measure_params()
    expected = [recompute_result_strain_measure(
        result, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
        strain_window=sig[2], disp_reg_lambda=sig[3], source_measure="engineering")
        for result in corrected]

    def forbidden(*args, **kwargs):
        raise AssertionError("numerical preparation ran in the GUI process")

    monkeypatch.setattr("src.core.correction.apply_correction_to_result", forbidden)
    monkeypatch.setattr("src.gui.app_window.recompute_result_strain_measure", forbidden)
    # Use the normal selection signal; no seek, graph or color range may
    # request the other frames on behalf of the measure-change handler.
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    _until(lambda: w._cached_finite_strain_results(corrected, measure, sig) is not None
           and w._pending_playback_display is None)
    assert w._current_result is raw[3]
    assert w._subset_dialog_corrected_cache[1] is corrected
    converted = w._cached_finite_strain_results(corrected, measure, sig)
    for result, reference in zip(converted, expected):
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(result, name), getattr(reference, name))


def test_replacement_retires_old_process_without_losing_retained_views(main_window):
    w = main_window
    raw = _prepare(w)
    _select_derived_field(w)
    w._prewarm_display_components()
    _until(lambda: hasattr(raw[3], "_prepared_display_components"))
    retained = component(raw[3], "e1")
    expected = retained.copy()
    old = w._display_preparation_service
    w._results_generation += 1
    w._clear_strain_measure_cache()
    w._results = [_result(20)]
    w._current_result = w._results[0]
    w._prewarm_display_components()
    _until(lambda: hasattr(w._results[0], "_prepared_display_components"))
    assert w._display_preparation_service is not old
    _bytes_equal(retained, expected)
    _bytes_equal(component(w._results[0], "u"), w._results[0].u)


def test_geometry_rebase_retains_strain_components_and_current_displacement(main_window):
    base = _result(0)
    other = _result(4)
    attach_components(other, {name: getattr(other, name) for name in DISPLAY_COMPONENTS})
    rebound = main_window._finite_strain_on_base_geometry(base, other)
    assert rebound.displacements is base.displacements
    assert component(rebound, "e1") is component(other, "e1")
    _bytes_equal(component(rebound, "u"), base.u)


def test_results_without_source_prepare_changed_settings_off_gui(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    w._current_frame = None  # A project can restore just its reference image.
    assert w._playback is None
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("green_lagrange"))
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_corrected"))

    def forbidden(*args, **kwargs):
        raise AssertionError("results-only display calculated on GUI process")

    monkeypatch.setattr("src.core.correction.apply_correction_to_result", forbidden)
    monkeypatch.setattr("src.gui.app_window.recompute_result_strain_measure", forbidden)
    w._update_display()
    assert w._pending_playback_display is not None
    _until(lambda: w._pending_playback_display is None and w._presented_frame_index == 3)
    assert w._current_result is raw[3]
    assert w._display_preparation_service.child_pid not in (None, os.getpid())
    assert "3 / 5" in w._lbl_playback_pos.text()


def test_close_preparation_stops_frames_in_flight_instead_of_waiting(main_window, monkeypatch):
    # Closing cancels the series workers; a cancelled frame normally lets its
    # child finish (a settings change keeps the children). Before a close
    # nothing in flight is worth that wait: the children are stopped, so the
    # preparation returns at once even for a large grid.
    from src.core.correction import CorrectionParameters
    from tests.test_display_preparation_lanes import _slow_result
    w = main_window
    raw = [_slow_result(index, n=1500) for index in range(2)]   # about two seconds a frame
    w._results = raw
    w._results_first_rel_idx = 0
    w._analysis_params = DICParameters(step_size=5)
    w._current_result = raw[0]
    slow = CorrectionParameters(enabled=True, mode="all_points", polyfit_window=2, polyfit_degree=2)
    monkeypatch.setattr(w, "_correction_params", lambda: slow)
    service = w._get_display_preparation_service()
    w._start_corrected_results_worker(raw, w._corrected_dialog_cache_key(raw), silent=True)
    worker = w._corrected_worker
    assert worker is not None and worker.isRunning()
    _until(lambda: any(lane["active_phase"] == "computing" for lane in service.statistics["lanes"]),
           timeout=60)
    QTest.qWait(300)
    started = time.monotonic()
    assert w._prepare_close_caches()
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"close preparation waited {elapsed:.2f}s for frames in flight"
    assert not worker.isRunning() and w._pending_playback_display is None
    stats = service.statistics
    assert stats["requests_completed"] == 0
    assert all(lane["active_request_id"] is None for lane in stats["lanes"])
    # The service itself stays open until the window closes.
    assert stats["warmup_status"] != "closed"
    _until(lambda: w._corrected_worker is None)


def test_memory_preference_preserves_other_app_settings(tmp_path):
    path = tmp_path / "app_preferences.json"
    path.write_text(json.dumps({"language": "en", "theme": "dark"}), encoding="utf-8")
    save_memory_limit(512, path)
    assert load_memory_limit(path) == 512
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "language": "en", "theme": "dark", "display_cache_memory_mib": 512}
    save_memory_limit(0, path)
    assert load_memory_limit(path) == 0


def test_hover_and_point_graph_read_prepared_component_without_recalculating(main_window, monkeypatch):
    from src.gui.subset_timeseries_dialog import _extract_base
    w = main_window
    raw = _prepare(w)
    for result in raw:
        attach_components(result, {name: getattr(result, name) for name in DISPLAY_COMPONENTS})
    expected = np.asarray([component(r, "e1")[2, 3] for r in raw])

    def forbidden(_self):
        raise AssertionError("prepared principal strain was recalculated")

    monkeypatch.setattr(DICResult, "e1", property(forbidden))
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "e1")
    w._show_hover_values(2, 3)
    assert "=" in w.statusBar().currentMessage()
    _bytes_equal(_extract_base(raw, 2, 3, "e1"), expected)


def test_corrected_series_is_converted_only_for_a_corrected_view(main_window, monkeypatch):
    """Without correction or filtering no corrected view can be chosen: a measure
    change converts the series the raw view draws, not the corrected one kept
    ready in the background. Turning correction on converts it then."""
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(False)
    assert not w._corrected_display_choices_available()
    w._prewarm_corrected_results_cache()
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    corrected = w._subset_dialog_corrected_cache[1]
    converted = []
    real_prepare = DisplayPreparationService.prepare

    def counting_prepare(service, result, **kwargs):
        if kwargs.get("operation") == "strain":
            converted.append(id(result))
        return real_prepare(service, result, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", counting_prepare)
    measure = "green_lagrange"
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    _until(lambda: w._cached_finite_strain_results(raw, measure, sig) is not None
           and w._strain_cache_worker is None)
    corrected_ids = {id(result) for result in corrected}
    assert converted and not corrected_ids & set(converted)
    assert w._cached_finite_strain_results(corrected, measure, sig) is None
    # Switching the measure away and back reuses the raw series.
    before = len(converted)
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("engineering"))
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    _until(lambda: w._strain_cache_worker is None)
    assert len(converted) == before
    # A corrected series completing after the measure change (as when the
    # measure is changed right after an analysis) is not converted either.
    w._subset_dialog_corrected_cache = None
    before = len(converted)
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData("true"))
    _until(lambda: w._subset_dialog_corrected_cache is not None
           and w._corrected_worker is None and w._strain_cache_worker is None
           and not w._pending_strain_cache_requests)
    replacement = w._subset_dialog_corrected_cache[1]
    assert replacement is not corrected and len(converted) > before
    assert not {id(result) for result in replacement} & set(converted[before:])
    assert w._cached_finite_strain_results(replacement, "true", sig) is None
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    _until(lambda: w._strain_cache_worker is None)
    # Turning correction on offers the corrected views; their series is converted now.
    w._chk_correction.setChecked(True)
    assert w._corrected_display_choices_available()
    _until(lambda: w._subset_dialog_corrected_cache is not None
           and w._cached_finite_strain_results(
               w._subset_dialog_corrected_cache[1], measure, sig) is not None
           and w._strain_cache_worker is None)


def _record_conversions(monkeypatch, raw, corrected):
    """Record each strain conversion sent to the children, in order.

    Each entry is ("R", id) for a frame of the raw series or ("C", id) for a
    frame of the corrected series.
    """
    labels = {id(result): "R" for result in raw}
    labels.update((id(result), "C") for result in corrected)
    order = []
    real_prepare = DisplayPreparationService.prepare

    def counting_prepare(service, result, **kwargs):
        if kwargs.get("operation") == "strain":
            order.append((labels.get(id(result), "?"), id(result)))
        return real_prepare(service, result, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", counting_prepare)
    return order


def _assert_direct_conversion(w, series, measure, sig):
    """The cached conversion of ``series`` equals the direct calculation bit for bit."""
    converted = w._cached_finite_strain_results(series, measure, sig)
    assert converted is not None
    for result, base in zip(converted, series):
        reference = recompute_result_strain_measure(
            base, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
            strain_window=sig[2], disp_reg_lambda=sig[3], source_measure="engineering")
        for name in DISPLAY_COMPONENTS:
            _bytes_equal(component(result, name), getattr(reference, name))


@pytest.mark.parametrize("view,first", [("heatmap_raw", "R"), ("heatmap_corrected", "C")])
def test_measure_change_converts_the_series_of_the_view_first(main_window, view, first,
                                                            monkeypatch):
    """With correction on, a measure change converts the raw and the corrected
    series, one series at a time. The series the view draws comes first: the
    raw one for an uncorrected view, the corrected one for a corrected view."""
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(False)
    w._chk_correction.setChecked(True)         # its own signal prepares the series
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData(view))
    assert w._selected_display_mode() == view
    assert w._display_needs_correction() is (first == "C")
    corrected = w._subset_dialog_corrected_cache[1]
    order = _record_conversions(monkeypatch, raw, corrected)
    measure = "green_lagrange"
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    _until(lambda: w._cached_finite_strain_results(raw, measure, sig) is not None
           and w._cached_finite_strain_results(corrected, measure, sig) is not None
           and w._strain_cache_worker is None and w._pending_playback_display is None)
    other = "C" if first == "R" else "R"
    # The viewed series is complete before the other one starts; each frame
    # is converted once.
    assert [label for label, _ in order] == [first] * 6 + [other] * 6
    assert len({frame for _, frame in order}) == 12
    assert w._subset_dialog_corrected_cache[1] is corrected
    _assert_direct_conversion(w, raw, measure, sig)
    _assert_direct_conversion(w, corrected, measure, sig)


@pytest.mark.parametrize("offer", ["correction", "display_mode"])
def test_an_offered_corrected_view_converts_its_series_once(main_window, monkeypatch, offer):
    """Turning correction on offers the corrected views: their series is
    converted then, once per frame, even when a corrected view is chosen
    meanwhile. Choosing a corrected view requests the series too."""
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(False)
    assert not w._corrected_display_choices_available()
    w._prewarm_corrected_results_cache()
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    corrected = w._subset_dialog_corrected_cache[1]
    order = _record_conversions(monkeypatch, raw, corrected)
    measure = "green_lagrange"
    w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    _until(lambda: w._cached_finite_strain_results(raw, measure, sig) is not None
           and w._strain_cache_worker is None)
    assert [label for label, _ in order] == ["R"] * 6
    del order[:]
    if offer == "correction":
        w._chk_correction.setChecked(True)     # through the checkbox's own signal
        # The corrected series' conversion starts at once.
        assert w._strain_cache_worker is not None
        assert w._strain_cache_worker_request[1] == tuple(id(result) for result in corrected)
    else:
        # Offered without the correction handler: choosing the view requests it.
        with QSignalBlocker(w._chk_correction):
            w._chk_correction.setChecked(True)
        w._sync_profile_display_modes(refresh_views=False)
    assert w._corrected_display_choices_available()
    w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_corrected"))
    assert w._selected_display_mode() == "heatmap_corrected"
    _until(lambda: w._cached_finite_strain_results(corrected, measure, sig) is not None
           and w._strain_cache_worker is None and w._pending_playback_display is None)
    assert sorted(frame for _, frame in order) == sorted(id(result) for result in corrected)
    assert {label for label, _ in order} == {"C"}
    _assert_direct_conversion(w, corrected, measure, sig)
