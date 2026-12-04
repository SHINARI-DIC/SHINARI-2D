"""Derived components of the corrected and converted series are prepared only while drawn.

Since v1.13.2 the display preparation of the corrected series (the correction,
and the strain conversion that may follow it) makes only the stored
components (u, v, exx, eyy, exy, correlation) and the corrected result
itself. The derived ones (principal strains e1/e2, principal angle theta_p,
thickness strains ezz and ezz_finite, equivalent shear gamma_eq) are
prepared, as for the raw series since v1.12.7, by the identity operation and
only while the view draws one of them from that series: from the displayed
frame outwards, stopped by a stored field or by a view of other frames, and
continued where it stopped. Until then the view calculates a frame's field
from the corrected result's own properties, so it never waits for them.

Checked here:
* a stored field, or a raw view, prepares no derived component of the
  corrected series; a corrected view of a derived field prepares the
  complete corrected (or converted corrected) series once, displayed frame
  first, without the display waiting;
* stopping and continuing, and the display modes the program selects
  itself (the correction fallback, the mode list rebuilt when correction is
  turned off), which also review the raw series' preparation;
* every reader -- screen image, value range and hover value, point time
  series, the CSV files and the video frames -- gives the same bytes with and
  without the corrected frames' derived components (the colour range reads
  the raw series only, see tests/test_lazy_derived_components.py);
* the derived components prepared from a corrected or converted frame equal
  the values the correction and conversion published until v1.13.1 (the
  same properties of the same result), and a copy of the earlier format
  under the current identity is computed again, not misread.
The raw series is covered by tests/test_lazy_derived_components.py.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json

import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtTest import QTest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import recompute_result_strain_measure
from src.core.io_handler import ResultExporter
from src.gui.display_cache_ui import DERIVED_COMPONENTS, attach_components, component
from src.gui.display_preparation import (
    _PROTOCOL, _RESULT_COMPONENTS, DisplayPreparationService,
)
from src.gui.subset_timeseries_dialog import _extract_series
from tests.test_display_cache_gui import _bytes_equal, _prepare, _result, _until
from tests.test_lazy_derived_components import (
    _counting_prepare, _has_derived, _hold_all_but, _identity, _select_field,
    _switch_mode,
)

# The window tests run with three preparation lanes and with one (tests/conftest.py).
DISPLAY_LANE_COUNTS = (3, 1)


def _correction_on(window):
    with QSignalBlocker(window._chk_correction):
        window._chk_correction.setChecked(True)
    window._sync_profile_display_modes(refresh_views=False)


def _corrected(window):
    """The complete corrected series of the current settings, or None."""
    results = window._active_results()
    cached = window._subset_dialog_corrected_cache
    if (cached is None or cached[0] != window._corrected_dialog_cache_key(results)
            or len(cached[1]) != len(results)):
        return None
    return cached[1]


def _complete_corrected(window):
    """Prepare the corrected series (a stored field is selected: no derived components)."""
    window._prewarm_corrected_results_cache()
    _until(lambda: _corrected(window) is not None and window._corrected_worker is None)
    return _corrected(window)


def _stored_only(result):
    values = getattr(result, "_prepared_display_components", None)
    return values is not None and set(values) == set(_RESULT_COMPONENTS)


def _workers_for(window, series):
    return [worker for worker in window._display_components_workers
            if not worker.isInterruptionRequested()
            and window._components_worker_has_series(worker, series)]


def _same_derived_values(series):
    for result in series:
        for name in DERIVED_COMPONENTS:
            _bytes_equal(component(result, name), getattr(result, name))


# ---------------------------------------------------------------------------
# What the corrected series prepares, and when
# ---------------------------------------------------------------------------

def test_corrected_series_of_a_stored_field_prepares_no_derived_components(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    calls = _counting_prepare(monkeypatch)
    corrected = _complete_corrected(w)
    assert [operation for operation, _ in calls] == ["correction"] * len(raw)
    for index in (0, 5, 2):          # moving and redrawing ask for none either
        w._current_result = raw[index]
        w._update_display()
        assert w._pending_playback_display is None
    QTest.qWait(50)
    assert not _identity(calls) and not w._display_components_workers
    # Each corrected frame carries its stored components only.
    assert all(_stored_only(result) for result in corrected)
    assert not any(hasattr(result, "_prepared_display_components") for result in raw)


def test_raw_view_of_a_derived_field_prepares_no_corrected_components(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    calls = _counting_prepare(monkeypatch)
    _select_field(w, "e1")
    corrected = _complete_corrected(w)
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    assert sorted(map(id, _identity(calls))) == sorted(map(id, raw))
    assert not any(_has_derived(result) for result in corrected
                   if not any(result is item for item in raw))


def test_corrected_view_prepares_from_the_displayed_frame_without_waiting(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    corrected = _complete_corrected(w)
    order = []
    original = w._on_display_components_ready
    monkeypatch.setattr(w, "_on_display_components_ready", lambda worker, payload: (
        order.append(payload[0]), original(worker, payload)))
    calls = _counting_prepare(monkeypatch)
    _select_field(w, "e1")
    assert len(_workers_for(w, corrected)) == 1
    # The view does not wait: the corrected frame is drawn from its properties.
    assert w._pending_playback_display is None
    assert w._prepare_playback_result(raw[3]) is True
    _until(lambda: all(_has_derived(result) for result in corrected)
           and not w._display_components_workers)
    service = w._display_preparation_service
    # The displayed frame (index 3) is among the first ones taken.
    assert any(item is corrected[3] for item in order[:service.speculative_lanes])
    assert sorted(map(id, _identity(calls))) == sorted(map(id, corrected))   # each once
    assert not [operation for operation, _ in calls if operation != "identity"]
    _same_derived_values(corrected)
    # Another derived field, and a stored one and back, start nothing new.
    _select_field(w, "theta_p")
    _select_field(w, "exx")
    _select_field(w, "e2")
    QTest.qWait(50)
    assert not w._display_components_workers and len(_identity(calls)) == len(corrected)


def test_stored_field_stops_the_corrected_preparation_and_returning_continues(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    corrected = _complete_corrected(w)
    hold, release = _hold_all_but(corrected[3])
    calls = _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(corrected[3]))
        (worker,) = w._display_components_workers
        _select_field(w, "exx")
        assert worker.isInterruptionRequested()
        _until(lambda: not w._display_components_workers)
        stopped_at = len(_identity(calls))
        QTest.qWait(50)
        assert len(_identity(calls)) == stopped_at        # nothing more after the stop
    finally:
        release.set()
    assert not any(_has_derived(result) for result in corrected if result is not corrected[3])
    _select_field(w, "e2")
    _until(lambda: all(_has_derived(result) for result in corrected)
           and not w._display_components_workers)
    # The completed frame is not prepared again; no raw frame is prepared.
    assert sum(1 for result in _identity(calls) if result is corrected[3]) == 1
    assert not any(_has_derived(result) for result in raw)
    _same_derived_values(corrected)


def test_returning_before_a_stopped_worker_is_released_continues_the_preparation(
        main_window, monkeypatch):
    """A stopped worker whose thread has finished, still listed until its finished slot runs."""
    import time
    w = main_window
    _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    corrected = _complete_corrected(w)
    hold, release = _hold_all_but(corrected[3])
    calls = _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(corrected[3]))
        (worker,) = w._display_components_workers
        _select_field(w, "exx")
        # Let the thread finish without processing events: the window still lists it.
        deadline = time.monotonic() + 20
        while not worker.isFinished():
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert w._display_components_workers == [worker]
        assert worker.isInterruptionRequested()
        _select_field(w, "e2")
        (running,) = _workers_for(w, corrected)
        assert running is not worker
    finally:
        release.set()
    _until(lambda: all(_has_derived(result) for result in corrected)
           and not w._display_components_workers)
    assert sum(1 for result in _identity(calls) if result is corrected[3]) == 1
    _same_derived_values(corrected)


def test_raw_view_stops_the_corrected_preparation_and_the_corrected_view_continues(
        main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    corrected = _complete_corrected(w)
    hold, release = _hold_all_but(corrected[3])
    calls = _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(corrected[3]))
        (worker,) = w._display_components_workers
        _switch_mode(w, "heatmap_raw")
        assert worker.isInterruptionRequested()
        assert len(_workers_for(w, raw)) == 1          # the raw frames drawn now
        _until(lambda: worker not in w._display_components_workers)
    finally:
        release.set()
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    assert not any(_has_derived(result) for result in corrected
                   if result is not corrected[3] and not any(result is item for item in raw))
    _switch_mode(w, "heatmap_corrected")
    _until(lambda: all(_has_derived(result) for result in corrected)
           and not w._display_components_workers)
    assert sum(1 for result in _identity(calls) if result is corrected[3]) == 1
    _same_derived_values(corrected)
    _same_derived_values(raw)


def test_converted_corrected_series_is_prepared_once_complete(main_window, monkeypatch):
    """Another strain measure: the corrected series converted, then its derived components."""
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    measure = "green_lagrange"
    assert measure != w._result_strain_measure()
    with QSignalBlocker(w._combo_strain_measure):
        w._combo_strain_measure.setCurrentIndex(w._combo_strain_measure.findData(measure))
    sig = w._strain_measure_params()
    assert w._strain_recompute_required(measure, sig)
    calls = _counting_prepare(monkeypatch)
    _select_field(w, "e1")
    w._prewarm_corrected_results_cache()
    _until(lambda: _corrected(w) is not None
           and w._cached_finite_strain_results(_corrected(w), measure, sig) is not None)
    converted = w._cached_finite_strain_results(_corrected(w), measure, sig)
    _until(lambda: all(_has_derived(result) for result in converted)
           and not w._display_components_workers)
    # Only the converted corrected frames, each once: neither the raw nor the
    # corrected frames of the analysis measure are drawn.
    assert sorted(map(id, _identity(calls))) == sorted(map(id, converted))
    assert all(_stored_only(result) or not hasattr(result, "_prepared_display_components")
               for result in _corrected(w))
    assert not any(hasattr(result, "_prepared_display_components") for result in raw)
    _same_derived_values(converted)


# ---------------------------------------------------------------------------
# Display modes the program selects itself
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start", ["heatmap_corrected", "heatmap_filtered"])
def test_correction_fallback_moves_the_preparation_to_the_raw_frames(
        main_window, monkeypatch, start):
    """A failed correction selects the raw view: what was drawn stops, the raw frames start."""
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    if start == "heatmap_corrected":
        _switch_mode(w, start)
        drawn = _complete_corrected(w)
    else:
        for name in ("_chk_tf_hampel", "_chk_tf_median", "_chk_tf_ma", "_chk_tf_lp"):
            getattr(w, name).setChecked(name == "_chk_tf_median")
        w._spin_tf_median_w.setValue(3)
        drawn = [_result(10 + index) for index in range(len(raw))]
        w._on_tfilter_computed(drawn, request_key=w._tfilter_cache_key_now())
        assert w._tfilter_cache_valid()
        _switch_mode(w, start)
    hold, release = _hold_all_but(drawn[3])
    _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(drawn[3]))
        (worker,) = w._display_components_workers
        w._show_correction_fallback(forced=True)
        assert w._selected_display_mode() == "heatmap_raw"
        # The redraw that follows the fallback stops it; a stopped worker may
        # already have finished and been released.
        _until(lambda: worker not in w._display_components_workers
               or worker.isInterruptionRequested())
        _until(lambda: len(_workers_for(w, raw)) == 1)
    finally:
        release.set()
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    assert not any(_has_derived(result) for result in drawn
                   if result is not drawn[3] and not any(result is item for item in raw))
    _same_derived_values(raw)


def test_turning_correction_off_moves_the_preparation_to_the_raw_frames(main_window, monkeypatch):
    """The display-mode list rebuilt without the corrected modes selects the raw view."""
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    _switch_mode(w, "heatmap_corrected")
    corrected = _complete_corrected(w)
    hold, release = _hold_all_but(corrected[3])
    _counting_prepare(monkeypatch, hold)
    try:
        _select_field(w, "e1")
        _until(lambda: _has_derived(corrected[3]))
        (worker,) = w._display_components_workers
        with QSignalBlocker(w._chk_correction):
            w._chk_correction.setChecked(False)
        w._sync_profile_display_modes(refresh_views=False)
        assert w._selected_display_mode() == "heatmap_raw"
        assert worker.isInterruptionRequested()
        assert len(_workers_for(w, raw)) == 1
    finally:
        release.set()
    _until(lambda: all(_has_derived(result) for result in raw)
           and not w._display_components_workers)
    _same_derived_values(raw)


def test_a_mode_list_that_keeps_the_mode_reviews_nothing(main_window, monkeypatch):
    w = main_window
    _prepare(w)
    _correction_on(w)
    reviews = []
    monkeypatch.setattr(w, "_prepare_view_derived_components", lambda: reviews.append(1))
    w._sync_profile_display_modes(refresh_views=False)
    assert w._selected_display_mode() == "heatmap_raw" and not reviews


# ---------------------------------------------------------------------------
# Every reader gives the same bytes with and without the corrected frames'
# derived components
# ---------------------------------------------------------------------------

def _bare_and_prepared(series, service):
    """Shallow copies: bare ones, and ones carrying their identity-prepared components."""
    bare = [replace(result) for result in series]
    prepared = []
    for result in series:
        copy = replace(result)
        attach_components(copy, service.prepare(copy, operation="identity").components)
        prepared.append(copy)
    assert all(_has_derived(result) for result in prepared)
    assert not any(hasattr(result, "_prepared_display_components") for result in bare)
    return bare, prepared


def _install_corrected(window, series):
    key = window._corrected_dialog_cache_key(window._active_results())
    window._subset_dialog_corrected_cache = (key, series)
    window._display_corrected_series = None
    window._display_corrected_frame = None


@pytest.mark.parametrize("mode", ["heatmap_corrected", "subset_corrected", "vectors"])
def test_screen_value_range_and_hover_are_the_same_with_and_without_preparation(
        main_window, monkeypatch, tmp_path, mode):
    w = main_window
    raw = _prepare(w)
    _correction_on(w)
    corrected = _complete_corrected(w)
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode)
    # Keep the bare copies bare: no preparation starts while they are drawn.
    monkeypatch.setattr(w, "_prepare_view_derived_components", lambda: None)
    service = DisplayPreparationService(tmp_path / "identity", lanes=1)
    try:
        bare, prepared = _bare_and_prepared(corrected, service)
        for name in DERIVED_COMPONENTS:
            monkeypatch.setattr(w, "_selected_overlay_key", lambda key=name: key)
            seen = []
            for series in (bare, prepared):
                _install_corrected(w, series)
                frames = []
                for index in (0, 3, 5):
                    w._current_result = raw[index]
                    assert w._select_result_for_mode(raw[index], mode) is series[index]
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
    assert not any(hasattr(result, "_prepared_display_components") for result in bare)


def _corrected_series(tmp_path, count=6):
    """Corrected frames as the display prepares them, and the same frames bare and prepared."""
    raw = [_result(index) for index in range(count)]
    params = CorrectionParameters(enabled=True)
    settings = dict(correction_params=asdict(params), step_size=10)
    service = DisplayPreparationService(tmp_path / "prepare", lanes=1)
    corrected = [service.prepare(result, operation="correction", settings=settings).result
                 for result in raw]
    return service, corrected


def test_point_time_series_is_the_same_with_and_without_preparation(tmp_path):
    service, corrected = _corrected_series(tmp_path)
    with service:
        bare, prepared = _bare_and_prepared(corrected, service)
        for name in DERIVED_COMPONENTS:
            for row, col in ((0, 0), (2, 3), (5, 6)):
                _bytes_equal(_extract_series(bare, row, col, name),
                             _extract_series(prepared, row, col, name))


def test_csv_files_are_the_same_with_and_without_preparation(tmp_path):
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
    service, corrected = _corrected_series(tmp_path)
    with service:
        bare, prepared = _bare_and_prepared(corrected, service)
        for name, write in writers.items():
            outputs = []
            for label, series in (("bare", bare), ("prepared", prepared)):
                folder = tmp_path / label
                folder.mkdir(exist_ok=True)
                outputs.append(write(ResultExporter(str(folder)), series).read_bytes())
            assert outputs[0] and outputs[0] == outputs[1], name


@pytest.mark.parametrize("field", ["e1", "theta_p", "gamma_eq", "ezz_finite"])
@pytest.mark.parametrize("measure", ["engineering", "true"],
                         ids=["stored-measure", "converted-measure"])
def test_video_frames_are_the_same_with_and_without_preparation(
        main_window, monkeypatch, tmp_path, field, measure):
    """The corrected (and converted) frames the export draws, bare and with their components."""
    from src.gui import export_reuse
    from tests.test_video_export_prepared import _export, _install, _same
    w = main_window
    _install(w, monkeypatch, tmp_path, mode="heatmap_corrected", measure=measure)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: field)
    # The synchronous reference: no prepared value is reused.
    monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
    reference, summary = _export(w)
    assert summary is None and len(reference) == 13
    monkeypatch.undo()

    def run(with_components):
        _install(w, monkeypatch, tmp_path, mode="heatmap_corrected", measure=measure)
        monkeypatch.setattr(w, "_selected_overlay_key", lambda: field)
        real = DisplayPreparationService.prepare

        def prepare(service, result, **kwargs):
            prepared = real(service, result, **kwargs)
            if with_components and kwargs.get("operation") in ("correction", "strain"):
                # As until v1.13.1: the frame carries its derived components.
                derived = real(service, prepared.result, operation="identity")
                attach_components(prepared.result, derived.components)
            return prepared

        monkeypatch.setattr(DisplayPreparationService, "prepare", prepare)
        frames, summary = _export(w)
        assert summary is not None and summary["error"] is None
        assert summary["installed_corrections"] == 12
        monkeypatch.undo()
        return frames

    assert _same(run(False), reference)
    assert _same(run(True), reference)


# ---------------------------------------------------------------------------
# Values and copies
# ---------------------------------------------------------------------------

POST = dict(displacement_smoothing_sigma=0.4, strain_window=3, disp_reg_lambda=0.2)


@pytest.mark.parametrize("operation", ["correction", "strain"])
def test_prepared_derived_components_equal_the_values_published_until_v1_13_1(
        tmp_path, operation):
    """Until v1.13.1 the child published getattr(result, name) of the corrected/converted result."""
    from tests.test_display_preparation_process import _result as _process_result
    raw = [_process_result(index, affine=affine) for index in range(3) for affine in (False, True)]
    if operation == "correction":
        params = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)
        settings = dict(correction_params=asdict(params), step_size=5, measure="true", **POST)
        expected = [apply_correction_to_result(r, params, 5, measure="true", **POST) for r in raw]
    else:
        settings = dict(measure="true", step=5, source_measure="engineering",
                        force_recompute=True, **POST)
        expected = [recompute_result_strain_measure(r, **settings) for r in raw]
    with DisplayPreparationService(tmp_path / "cache", memory_budget_bytes=0) as service:
        for source, reference in zip(raw, expected):
            prepared = service.prepare(source, operation=operation, settings=settings)
            assert set(prepared.components) == set(_RESULT_COMPONENTS)
            derived = service.prepare(prepared.result, operation="identity")
            for name in DERIVED_COMPONENTS:
                _bytes_equal(derived.components[name], getattr(reference, name))


@pytest.mark.parametrize("operation", ["correction", "strain"])
@pytest.mark.parametrize("earlier", ["v1_13_1_components", "protocol_5"])
def test_a_copy_of_the_earlier_format_is_computed_again(tmp_path, operation, earlier):
    """A record under the current identity with the earlier metadata is a miss and is replaced."""
    from tests.test_display_preparation_process import _result as _process_result
    from tests.test_display_preparation_process import _same_prepared
    raw = _process_result(1)
    if operation == "correction":
        params = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)
        settings = dict(correction_params=asdict(params), step_size=5, **POST)
        expected = apply_correction_to_result(raw, params, 5, **POST)
    else:
        settings = dict(measure="true", step=5, source_measure="engineering",
                        force_recompute=True, **POST)
        expected = recompute_result_strain_measure(raw, **settings)
    root = tmp_path / "cache"
    with DisplayPreparationService(root, memory_budget_bytes=0) as first:
        first.prepare(raw, operation=operation, settings=settings)
        assert first.wait_persisted(timeout=30)
    (path,) = root.glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["metadata"]["components"] == {}
    if earlier == "protocol_5":
        record["metadata"]["protocol"] = 5
    else:
        # The derived components the correction and the conversion published
        # until v1.13.1, here pointing at stored arrays of the record.
        name = next(iter(record["arrays"]))
        record["metadata"]["components"] = {key: name for key in DERIVED_COMPONENTS}
    path.write_text(json.dumps(record), encoding="utf-8")
    with DisplayPreparationService(root, memory_budget_bytes=0) as second:
        again = second.prepare(replace(raw), operation=operation, settings=settings)
        assert second.statistics["cache_hits"] == 0
        assert second.child_pid is not None                    # calculated again
        _same_prepared(again, expected, operation)
        assert second.wait_persisted(timeout=30)
    (path,) = root.glob("*.json")
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    assert rewritten["metadata"]["components"] == {}
    assert rewritten["metadata"]["protocol"] == _PROTOCOL
    with DisplayPreparationService(root, memory_budget_bytes=0) as third:
        reused = third.prepare(replace(raw), operation=operation, settings=settings)
        assert third.statistics["cache_hits"] == 1 and third.child_pid is None
        _same_prepared(reused, expected, operation)
