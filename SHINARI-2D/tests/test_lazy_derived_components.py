"""Derived display components are prepared only while the view draws one of them.

A result stores u, v, exx, eyy, exy and correlation. Its derived components
(principal strains e1/e2, principal angle theta_p, thickness strains ezz and
ezz_finite, equivalent shear gamma_eq) are properties calculated from those.
The display preparation process can compute them ahead for a whole series;
that happens only while the view draws one of them from that series. Opening
a project or finishing an analysis prepares none for a stored field,
selecting a derived field starts the drawn series at the displayed frame, and
selecting a stored field again, or a view that draws other frames, stops it.
Every reader -- the screen image, the value range and hover value, the colour
range from the results, the point time series, the CSV files and the video
frames -- gives the same bytes with and without the preparation.
The corrected series' own order is tested in tests/test_display_prewarm_order.py;
the derived components of the corrected and converted series (since v1.13.2
also prepared only while drawn) in tests/test_lazy_corrected_derived.py.
"""
from __future__ import annotations

import dataclasses
import threading

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtTest import QTest

from src.core.dic_engine import recompute_result_strain_measure
from src.core.io_handler import ResultExporter
from src.gui.display_cache_ui import DERIVED_COMPONENTS, attach_components, component
from src.gui.display_preparation import (
    DISPLAY_COMPONENTS, _RESULT_COMPONENTS, DisplayPreparationService,
)
from src.gui.subset_timeseries_dialog import _extract_series
from tests.test_display_cache_gui import _bytes_equal, _prepare, _result, _until

# The window tests run with three preparation lanes and with one (tests/conftest.py).
DISPLAY_LANE_COUNTS = (3, 1)


def _select_field(window, key):
    """Select a field through the combo's own signal, as the user does."""
    index = window._combo_overlay.findData(key)
    assert index >= 0, key
    window._combo_overlay.setCurrentIndex(index)
    assert window._selected_overlay_key() == key


def _select_mode(window, mode):
    with QSignalBlocker(window._combo_display_mode):
        window._combo_display_mode.setCurrentIndex(window._combo_display_mode.findData(mode))
    assert window._selected_display_mode() == mode


def _switch_mode(window, mode):
    """Select a display mode through the combo's own signal, as the user does."""
    index = window._combo_display_mode.findData(mode)
    assert index >= 0, mode
    window._combo_display_mode.setCurrentIndex(index)
    assert window._selected_display_mode() == mode


def _hold_all_but(frame):
    """A ``hold`` for _counting_prepare: only ``frame``'s components complete until released."""
    release = threading.Event()

    def hold(result, kwargs):
        if kwargs.get("operation", "identity") != "identity" or result is frame:
            return
        cancelled = kwargs.get("is_cancelled")
        while not release.wait(0.01):
            if cancelled is not None and cancelled():
                return              # the real call then reports the cancellation

    return hold, release


def _counting_prepare(monkeypatch, hold=None):
    """Record (operation, result) of every service request; ``hold`` may block one first."""
    calls = []
    real = DisplayPreparationService.prepare

    def prepare(service, result, **kwargs):
        calls.append((kwargs.get("operation", "identity"), result))
        if hold is not None:
            hold(result, kwargs)
        return real(service, result, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", prepare)
    return calls


def _identity(calls):
    return [result for operation, result in calls if operation == "identity"]


def _has_derived(result):
    values = getattr(result, "_prepared_display_components", None)
    return values is not None and all(name in values for name in DERIVED_COMPONENTS)


def _with_and_without(results, service):
    """Shallow copies of the frames: bare ones, and ones with prepared components."""
    bare = [dataclasses.replace(result) for result in results]
    prepared = []
    for result in results:
        copy = dataclasses.replace(result)
        attach_components(copy, service.prepare(copy, operation="identity").components)
        prepared.append(copy)
    assert all(_has_derived(result) for result in prepared)
    assert not any(hasattr(result, "_prepared_display_components") for result in bare)
    return bare, prepared


# ---------------------------------------------------------------------------
# When the preparation starts and stops
# ---------------------------------------------------------------------------

def test_derived_components_are_the_prepared_components_a_result_does_not_store():
    assert set(DERIVED_COMPONENTS) == set(DISPLAY_COMPONENTS) - set(_RESULT_COMPONENTS)
    assert len(DERIVED_COMPONENTS) == len(set(DERIVED_COMPONENTS))


def test_prewarm_prepares_no_derived_components_for_a_stored_field(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    assert w._selected_overlay_key() == "exx"
    calls = _counting_prepare(monkeypatch)
    w._prewarm_corrected_results_cache()
    assert not w._display_prewarm_deferred
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    assert [operation for operation, _ in calls] == ["correction"] * len(raw)
    for index in (0, 5, 2):          # moving and redrawing ask for none either
        w._current_result = raw[index]
        w._update_display()
        assert w._pending_playback_display is None
    QTest.qWait(50)
    assert not _identity(calls) and not w._display_components_workers
    assert not any(hasattr(result, "_prepared_display_components") for result in raw)


def test_derived_field_prepares_the_drawn_series_from_the_displayed_frame(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    w._prewarm_corrected_results_cache()
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    order = []
    original = w._on_display_components_ready
    monkeypatch.setattr(w, "_on_display_components_ready", lambda worker, payload: (
        order.append(payload[0]), original(worker, payload)))
    calls = _counting_prepare(monkeypatch)
    _select_field(w, "e1")
    assert len(w._display_components_workers) == 1
    # The view does not wait for them: the frame is drawn from its properties.
    assert w._pending_playback_display is None
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    service = w._display_preparation_service
    assert any(item is raw[3] for item in order[:service.speculative_lanes])
    assert sorted(map(id, _identity(calls))) == sorted(map(id, raw))   # each frame once
    for result in raw:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))
    # Another derived field, and returning to the view, start nothing new.
    _select_field(w, "theta_p")
    _select_field(w, "exx")
    _select_field(w, "e2")
    QTest.qWait(50)
    assert not w._display_components_workers and len(_identity(calls)) == len(raw)


def test_stored_field_stops_the_derived_preparation_and_returning_continues(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    release = threading.Event()

    def hold(result, kwargs):
        # Only the displayed frame completes until released.
        if kwargs.get("operation", "identity") != "identity" or result is raw[3]:
            return
        cancelled = kwargs.get("is_cancelled")
        while not release.wait(0.01):
            if cancelled is not None and cancelled():
                return              # the real call then reports the cancellation

    calls = _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(raw[3]))
        worker = w._display_components_workers[0]
        _select_field(w, "exx")
        assert worker.isInterruptionRequested()
        _until(lambda: not w._display_components_workers)
        assert not any(_has_derived(result) for result in raw if result is not raw[3])
        stopped_at = len(_identity(calls))
        QTest.qWait(50)
        assert len(_identity(calls)) == stopped_at        # nothing more after the stop
    finally:
        release.set()
    assert _has_derived(raw[3])
    _select_field(w, "theta_p")
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    # The completed frame is not prepared again.
    assert sum(1 for result in _identity(calls) if result is raw[3]) == 1
    for result in raw:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))


def _select_measure(window, measure):
    """Select a strain measure through the combo's own signal, as the user does."""
    index = window._combo_strain_measure.findData(measure)
    assert index >= 0, measure
    window._combo_strain_measure.setCurrentIndex(index)
    assert window._strain_measure() == measure


@pytest.mark.parametrize("leave_by", ["display_mode", "strain_measure"])
def test_a_view_drawing_other_frames_stops_the_derived_preparation(
        main_window, monkeypatch, leave_by):
    """Raw heat map of e1, then a view of other frames: the corrected or the converted ones."""
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(True)
    w._sync_profile_display_modes(refresh_views=False)
    stored = w._strain_measure()
    hold, release = _hold_all_but(raw[3])
    calls = _counting_prepare(monkeypatch, hold)

    def raw_identity():
        return [result for result in _identity(calls) if any(result is item for item in raw)]

    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(raw[3]))
        (worker,) = w._display_components_workers
        # Another view of the same raw frames keeps preparing them.
        _switch_mode(w, "subset_after")
        _switch_mode(w, "heatmap_raw")
        assert w._display_components_workers == [worker]
        assert not worker.isInterruptionRequested()
        if leave_by == "display_mode":
            _switch_mode(w, "heatmap_corrected")
        else:
            _select_measure(w, "green_lagrange")
            assert w._strain_recompute_required()
        assert worker.isInterruptionRequested()
        # No other worker prepares the raw frames; the frames drawn now are
        # prepared once their series is complete (test_lazy_corrected_derived).
        assert all(other.isInterruptionRequested() or other._results[0] is not raw[0]
                   for other in w._display_components_workers)
        _until(lambda: worker not in w._display_components_workers)
        stopped_at = len(raw_identity())
        QTest.qWait(50)
        assert len(raw_identity()) == stopped_at          # nothing more after the stop
    finally:
        release.set()
    assert not any(_has_derived(result) for result in raw if result is not raw[3])
    if leave_by == "display_mode":
        _switch_mode(w, "heatmap_raw")
    else:
        _select_measure(w, stored)
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    # Returning continues: the completed frame is not prepared again.
    assert sum(1 for result in _identity(calls) if result is raw[3]) == 1
    for result in raw:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))


@pytest.mark.parametrize("leave_by", ["display_mode", "filter_setting"])
def test_leaving_the_filtered_view_prepares_the_frames_drawn_instead(
        main_window, monkeypatch, leave_by):
    """Filtered heat map of e1, then the raw frames: chosen, or after a stale filter result."""
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(False)
    for name in ("_chk_tf_hampel", "_chk_tf_median", "_chk_tf_ma", "_chk_tf_lp"):
        getattr(w, name).setChecked(name == "_chk_tf_median")
    w._spin_tf_median_w.setValue(3)
    filtered = [_result(10 + index) for index in range(len(raw))]
    w._on_tfilter_computed(filtered, request_key=w._tfilter_cache_key_now())
    assert w._tfilter_cache_valid()
    _switch_mode(w, "heatmap_filtered")
    hold, release = _hold_all_but(filtered[3])
    _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(filtered[3]))
        (worker,) = w._display_components_workers
        assert worker._results[0] is filtered[0]
        if leave_by == "display_mode":
            _switch_mode(w, "heatmap_raw")
        else:
            # The filter result no longer matches its settings, so the view
            # draws the unfiltered frames (correction is off) until the new
            # result is calculated in the background. That calculation is held
            # back here (test_filtered_view_background.py covers it), so the
            # frames drawn meanwhile stay the raw ones.
            monkeypatch.setattr(w, "_start_tfilter_computation", lambda **_k: None)
            w._spin_tf_median_w.setValue(5)
            assert w._combo_display_mode.currentData() == "heatmap_filtered"
            assert w._selected_display_mode() == "heatmap_raw"
        assert worker.isInterruptionRequested()
        running = [other for other in w._display_components_workers
                   if not other.isInterruptionRequested()]
        assert len(running) == 1 and running[0]._results[0] is raw[0]
    finally:
        release.set()
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    assert not any(_has_derived(result) for result in filtered if result is not filtered[3])
    for result in raw:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))


def _same_objects(first, second):
    return len(first) == len(second) and all(a is b for a, b in zip(first, second))


def test_derived_field_prepares_the_series_the_view_draws(main_window, monkeypatch):
    from src.core.correction import CorrectionParameters
    w = main_window
    raw = _prepare(w)
    filtered = [_result(10 + index) for index in range(len(raw))]
    corrected = [_result(30 + index) for index in range(len(raw))]
    w._tfilter_cache = filtered
    mode, field, valid, recompute, correction_on = (
        ["heatmap_raw"], ["e1"], [False], [False], [False])
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode[0])
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: field[0])
    monkeypatch.setattr(w, "_tfilter_cache_valid", lambda: valid[0])
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *args: recompute[0])
    monkeypatch.setattr(w, "_correction_params",
                        lambda: CorrectionParameters(enabled=correction_on[0]))
    measure, sig = w._strain_measure(), w._strain_measure_params()
    # Complete conversions of each base series: the raw one restored from the
    # project, the others of this session.
    recompute[0] = True
    for series_of, persistent in ((raw, True), (filtered, False), (corrected, False)):
        assert w._seed_finite_strain_series_cache(
            series_of, [_result(50 + index) for index in range(len(raw))],
            measure, sig, persistent=persistent)
    converted = {id(base): w._cached_finite_strain_results(base, measure, sig)
                 for base in (raw, filtered, corrected)}
    recompute[0] = False
    series = w._view_derived_component_series
    for name in DERIVED_COMPONENTS:
        field[0] = name
        (drawn,) = series()
        assert drawn is raw, name
    for mode[0] in ("subset_after", "vectors"):
        assert series()[0] is raw
    mode[0] = "heatmap_filtered"
    assert series()[0] is raw        # no valid filter result: the raw frames are drawn
    valid[0] = True
    assert series()[0] is filtered
    correction_on[0] = True          # vectors follow the correction checkbox
    for mode[0] in ("heatmap_corrected", "subset_corrected", "vectors"):
        # The corrected series is drawn only once it is complete.
        assert series() == [], mode[0]
        w._subset_dialog_corrected_cache = (w._corrected_dialog_cache_key(raw), corrected)
        assert series()[0] is corrected, mode[0]
        w._subset_dialog_corrected_cache = (w._corrected_dialog_cache_key(raw), corrected[:-1])
        assert series() == [], mode[0]
        w._subset_dialog_corrected_cache = None
    w._subset_dialog_corrected_cache = (w._corrected_dialog_cache_key(raw), corrected)
    recompute[0] = True              # another measure: the converted frames drawn
    for mode[0], base in (("heatmap_corrected", corrected), ("heatmap_raw", raw),
                          ("heatmap_filtered", filtered)):
        (drawn,) = series()
        assert _same_objects(drawn, converted[id(base)]), mode[0]
    # An incomplete conversion is not drawn as a series yet.
    del w._strain_measure_cache[(w._strain_result_identity(filtered[-1]), measure, sig)]
    assert series() == []
    recompute[0] = False
    # The temporal estimate calculates them from its results' properties.
    mode[0] = "heatmap_temporal_p"
    assert series() == []
    mode[0] = "heatmap_raw"
    for field[0] in ("exx", "eyy", "exy", "u", "v", "correlation"):
        assert series() == [], field[0]


def test_corrected_view_of_a_derived_field_prepares_the_corrected_series_not_the_raw_one(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    with QSignalBlocker(w._chk_correction):
        w._chk_correction.setChecked(True)
    w._sync_profile_display_modes(refresh_views=False)
    _select_mode(w, "heatmap_corrected")
    calls = _counting_prepare(monkeypatch)
    _select_field(w, "e1")
    w._prewarm_corrected_results_cache()
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None
           and w._pending_playback_display is None)
    corrected = w._subset_dialog_corrected_cache[1]
    _until(lambda: all(_has_derived(result) for result in corrected)
           and not w._display_components_workers)
    # Each corrected frame once, no raw frame.
    assert sorted(map(id, _identity(calls))) == sorted(map(id, corrected))
    for result in corrected:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))
    assert not any(hasattr(result, "_prepared_display_components") for result in raw)


@pytest.mark.parametrize("field", ["exx", "e1", "ezz_finite"])
def test_restored_converted_frames_draw_without_waiting(main_window, monkeypatch, field):
    w = main_window
    raw = _prepare(w)
    measure = "green_lagrange"
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    assert w._strain_recompute_required(measure, sig)
    converted = [recompute_result_strain_measure(
        result, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
        strain_window=sig[2], disp_reg_lambda=sig[3],
        source_measure=w._result_strain_measure()) for result in raw]
    assert all(value.inplane_jacobian is not None for value in converted)
    assert w._seed_finite_strain_series_cache(raw, converted, measure, sig, persistent=True)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: field)
    calls = _counting_prepare(monkeypatch)
    assert w._prepare_playback_result(raw[3]) is True
    assert not calls and not w._display_components_workers
    shown = w._select_result_for_mode(raw[3], "heatmap_raw")
    for name in DISPLAY_COMPONENTS:
        _bytes_equal(component(shown, name), getattr(converted[3], name))


def test_restored_legacy_thickness_strain_still_waits_for_its_preparation(main_window, monkeypatch):
    """Without the stored determinant ezz_finite rebuilds the gradients: kept off the GUI."""
    w = main_window
    raw = _prepare(w)
    measure = "green_lagrange"
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    converted = [dataclasses.replace(recompute_result_strain_measure(
        result, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
        strain_window=sig[2], disp_reg_lambda=sig[3],
        source_measure=w._result_strain_measure()), inplane_jacobian=None) for result in raw]
    assert w._seed_finite_strain_series_cache(raw, converted, measure, sig, persistent=True)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "ezz_finite")
    value = w._loaded_strain_cache[(w._strain_result_identity(raw[3]), measure, sig)]
    assert value.inplane_jacobian is None
    assert w._prepare_playback_result(raw[3]) is False
    assert w._display_components_workers
    _until(lambda: _has_derived(value) and not w._display_components_workers)
    _bytes_equal(component(value, "ezz_finite"), value.ezz_finite)
    assert w._prepare_playback_result(raw[3]) is True


def test_the_view_series_does_not_stop_the_frame_the_display_waits_for(main_window, monkeypatch):
    """Stopping a series no longer drawn leaves the display's own one-frame request alone."""
    w = main_window
    raw = _prepare(w)
    measure = "green_lagrange"
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    converted = [dataclasses.replace(recompute_result_strain_measure(
        result, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
        strain_window=sig[2], disp_reg_lambda=sig[3],
        source_measure=w._result_strain_measure()), inplane_jacobian=None) for result in raw]
    assert w._seed_finite_strain_series_cache(raw, converted, measure, sig, persistent=True)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "ezz_finite")
    value = w._loaded_strain_cache[(w._strain_result_identity(raw[3]), measure, sig)]
    hold, release = _hold_all_but(None)
    _counting_prepare(monkeypatch, hold)
    try:
        assert w._prepare_playback_result(raw[3]) is False
        (waited,) = w._display_components_workers
        assert len(waited._results) == 1 and waited._results[0] is value
        # What a display-mode change, a filter change or the prewarm runs: the
        # view draws the restored conversions, a series of its own.
        w._prepare_view_derived_components()
        assert not waited.isInterruptionRequested()
        series = [worker for worker in w._display_components_workers if worker is not waited]
        assert len(series) == 1 and len(series[0]._results) == len(raw)
    finally:
        release.set()
    _until(lambda: _has_derived(value) and not w._display_components_workers)
    assert w._prepare_playback_result(raw[3]) is True


@pytest.mark.parametrize("field", ["exx", "e1"])
def test_opened_project_prepares_derived_components_only_for_a_derived_field(
        main_window, monkeypatch, tmp_path, field):
    from tests.test_project_view_preparation import _assert_open, _observe_open, _saved_project
    w = main_window
    path, original = _saved_project(w, tmp_path, field=field)
    calls = _counting_prepare(monkeypatch)
    token, events, errors = _observe_open(w, monkeypatch, path)
    _assert_open(w, path, token, events, errors)
    assert w._selected_overlay_key() == field
    _until(lambda: w._subset_dialog_corrected_cache is not None and w._corrected_worker is None)
    if field == "exx":
        QTest.qWait(100)
        assert not _identity(calls) and not w._display_components_workers
        assert not any(hasattr(result, "_prepared_display_components") for result in w._results)
        return
    _until(lambda: all(_has_derived(result) for result in w._results)
           and not w._display_components_workers)
    for result, expected in zip(w._results, original):
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(expected, name))


# ---------------------------------------------------------------------------
# Every reader gives the same bytes with and without the preparation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["heatmap_raw", "vectors", "subset_after"])
def test_screen_value_range_and_hover_are_the_same_with_and_without_preparation(
        main_window, monkeypatch, tmp_path, mode):
    w = main_window
    raw = _prepare(w)
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode)
    service = DisplayPreparationService(tmp_path / "identity", lanes=1)
    try:
        bare, prepared = _with_and_without(raw, service)
        for name in DERIVED_COMPONENTS:
            monkeypatch.setattr(w, "_selected_overlay_key", lambda key=name: key)
            seen = []
            for series in (bare, prepared):
                w._results = series
                frames = []
                for index in (0, 3, 5):
                    w._current_result = series[index]
                    image = w._compose_display_image(True)
                    w._show_hover_values(2, 3)
                    frames.append((image, w._lbl_stats.text(),
                                   w.statusBar().currentMessage()))
                seen.append(frames)
            for (image_a, stats_a, hover_a), (image_b, stats_b, hover_b) in zip(*seen):
                _bytes_equal(image_a, image_b)
                assert stats_a == stats_b and hover_a == hover_b
    finally:
        service.close()


def test_colour_range_from_the_results_is_the_same_with_and_without_preparation(
        main_window, tmp_path):
    w = main_window
    raw = _prepare(w)
    service = DisplayPreparationService(tmp_path / "identity", lanes=1)
    try:
        bare, prepared = _with_and_without(raw, service)
        for name in DERIVED_COMPONENTS:
            ranges = []
            for series in (bare, prepared):
                w._results = series
                # A new generation, so the range is read from this series.
                w._results_generation += 1
                ranges.append(w._data_color_limits(name, component(series[-1], name)))
            assert ranges[0] is not None and ranges[0] == ranges[1], name
    finally:
        service.close()


def test_point_time_series_is_the_same_with_and_without_preparation(tmp_path):
    raw = [_result(index) for index in range(6)]
    with DisplayPreparationService(tmp_path / "identity", lanes=1) as service:
        bare, prepared = _with_and_without(raw, service)
        for name in DISPLAY_COMPONENTS:
            for row, col in ((0, 0), (2, 3), (5, 6)):
                _bytes_equal(_extract_series(bare, row, col, name),
                             _extract_series(prepared, row, col, name))


def test_csv_files_are_the_same_with_and_without_preparation(tmp_path):
    raw = [_result(index) for index in range(6)]
    writers = {
        "stats_linear": lambda exporter, series: exporter.to_csv(
            series, filename="stats_linear.csv", incompressibility="linear"),
        "stats_finite": lambda exporter, series: exporter.to_csv(
            series, filename="stats_finite.csv", incompressibility="finite"),
        "components": lambda exporter, series: exporter.to_subset_components_csv(
            series, ResultExporter.SUBSET_COMPONENTS, filename="components.csv"),
        "strain": lambda exporter, series: exporter.to_subset_strain_csv(
            series, filename="strain.csv"),
    }
    with DisplayPreparationService(tmp_path / "identity", lanes=1) as service:
        bare, prepared = _with_and_without(raw, service)
        for name, write in writers.items():
            outputs = []
            for label, series in (("bare", bare), ("prepared", prepared)):
                folder = tmp_path / label
                folder.mkdir(exist_ok=True)
                outputs.append(write(ResultExporter(str(folder)), series).read_bytes())
            assert outputs[0] and outputs[0] == outputs[1], name


@pytest.mark.parametrize("field", ["e1", "theta_p", "gamma_eq", "ezz_finite"])
def test_video_frames_are_the_same_with_and_without_preparation(
        main_window, monkeypatch, tmp_path, field):
    from tests.test_video_export_prepared import _export, _install, _same
    w = main_window
    _install(w, monkeypatch, tmp_path, mode="heatmap_raw")
    # The incompressible fields are offered only in that mode; draw them directly.
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: field)
    bare_frames, _summary = _export(w)
    service = DisplayPreparationService(tmp_path / "identity", lanes=1)
    try:
        for result in w._results:
            attach_components(result, service.prepare(result, operation="identity").components)
        prepared_frames, _summary = _export(w)
    finally:
        service.close()
    assert len(bare_frames) == 13 and _same(bare_frames, prepared_frames)
    # The export calculated the field itself; it started no preparation.
    assert not w._display_components_workers
