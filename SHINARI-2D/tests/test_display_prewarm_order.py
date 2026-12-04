"""The corrected series never waits for the raw series' derived components.

Derived components (principal strains and angle, thickness strain, equivalent
shear) are prepared only while the selected field is one of them
(tests/test_lazy_derived_components.py). With a stored field none are
prepared; with a derived field their preparation and the corrected series run
side by side. In the initial raw view the corrected series still waits for the
background images near the displayed frame
(tests/test_background_focus_neighbourhood.py). Explicit graph requests and
other display modes keep their previous paths.
"""
from dataclasses import fields, replace
import threading

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker

from src.core.correction import apply_correction_to_result
from src.gui.display_preparation import DisplayPreparationService
from tests.test_corrected_prewarm import _synth_results, _process_until, _wait_corrected_worker

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


def _raw_view(window, monkeypatch):
    raw = _synth_results(n=3)
    window._results = raw
    window._current_result = raw[1]
    monkeypatch.setattr(window, "_selected_display_mode", lambda: "heatmap_raw")
    monkeypatch.setattr(window, "_strain_recompute_required", lambda *args: False)
    return raw


def _select_field(window, key):
    with QSignalBlocker(window._combo_overlay):
        window._combo_overlay.setCurrentIndex(window._combo_overlay.findData(key))
    assert window._selected_overlay_key() == key


def _prepared(result):
    """Whether the frame carries its derived components (not only the stored ones)."""
    from src.gui.display_cache_ui import has_derived_components
    return has_derived_components(result)


@pytest.mark.parametrize("field", ["exx", "e1"])
@pytest.mark.parametrize("explicit_graph", [False, True])
def test_corrected_series_does_not_wait_for_derived_components(
        main_window, app, monkeypatch, field, explicit_graph):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    _select_field(w, field)
    held, release = threading.Event(), threading.Event()
    operations = []
    original = DisplayPreparationService.prepare

    def observed(service, result, **kwargs):
        operation = kwargs.get("operation", "identity")
        operations.append(operation)
        if operation == "identity":
            # Every derived-component frame waits until the corrected series is done.
            held.set()
            cancelled = kwargs.get("is_cancelled")
            while not release.wait(0.01):
                if cancelled is not None and cancelled():
                    break
        return original(service, result, **kwargs)

    monkeypatch.setattr(DisplayPreparationService, "prepare", observed)
    try:
        if explicit_graph:
            assert w._get_corrected_results_for_dialog(raw) is None
        w._prewarm_corrected_results_cache()
        assert not w._display_prewarm_deferred
        if field == "e1":
            _process_until(app, held.is_set)
        _wait_corrected_worker(w, app)
        assert w._subset_dialog_corrected_cache is not None
        assert operations.count("correction") == len(raw)
        # The derived components were still held (or never asked for).
        assert not any(_prepared(r) for r in raw)
        if field == "exx":
            assert "identity" not in operations and not w._display_components_workers
    finally:
        release.set()
    if field == "e1":
        _process_until(app, lambda: all(_prepared(r) for r in raw)
                       and not w._display_components_workers, timeout_s=15)
        assert operations.count("identity") == len(raw)
    params = replace(w._correction_params(), enabled=True)
    expected = [apply_correction_to_result(
        r, params, w._render_step_size(),
        displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
        strain_window=int(w._spin_strain_window.value()),
        disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure())
        for r in raw]
    for actual, oracle in zip(w._subset_dialog_corrected_cache[1], expected):
        for item in fields(actual):
            a, b = getattr(actual, item.name), getattr(oracle, item.name)
            if isinstance(a, np.ndarray):
                assert a.dtype == b.dtype and a.shape == b.shape
                assert a.tobytes() == b.tobytes(), item.name
            else:
                assert a == b, item.name


def test_unready_derived_components_never_defer_the_corrected_series(main_window, monkeypatch):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    _select_field(w, "e1")
    mode, recompute = ["heatmap_raw"], [False]
    prepared, starts = [], []
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode[0])
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *args: recompute[0])
    monkeypatch.setattr(w, "_prepare_display_components",
                        lambda results, **kwargs: prepared.append(results) or False)
    monkeypatch.setattr(w, "_start_corrected_results_worker",
                        lambda *args, **kwargs: starts.append(args[1]))
    w._prewarm_corrected_results_cache()
    assert prepared == [raw] and len(starts) == 1 and not w._display_prewarm_deferred
    w._results_generation += 1
    w._results = _synth_results()
    mode[0] = "heatmap_corrected"
    w._prewarm_corrected_results_cache()
    # The corrected view draws the corrected series, still being prepared:
    # nothing to prepare until it is complete, and no raw preparation.
    assert len(prepared) == 1 and len(starts) == 2 and not w._display_prewarm_deferred
    mode[0], recompute[0] = "heatmap_raw", True
    w._prewarm_corrected_results_cache()
    # Another measure without a complete conversion: nothing to prepare here.
    assert len(prepared) == 1 and len(starts) == 3 and not w._display_prewarm_deferred
    assert starts[-1] == w._corrected_dialog_cache_key(w._active_results())


def test_prewarm_prepares_the_drawn_series_and_uses_latest_settings(main_window, monkeypatch):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    filtered = _synth_results(n=2)
    converted = _synth_results(n=1)
    w._tfilter_cache = filtered
    w._loaded_strain_cache = {"saved": converted[0]}
    monkeypatch.setattr(w, "_tfilter_cache_valid", lambda: True)
    prepared, starts = [], []
    reg = [w._disp_reg_lambda_value()]
    monkeypatch.setattr(w, "_disp_reg_lambda_value", lambda: reg[0])
    monkeypatch.setattr(w, "_prepare_display_components",
                        lambda results, **kwargs: prepared.append(results))
    monkeypatch.setattr(w, "_start_corrected_results_worker",
                        lambda results, key, **kwargs: starts.append(key))

    original_key = w._corrected_dialog_cache_key(raw)
    w._prewarm_corrected_results_cache()
    # A stored field: no series is prepared, the corrected series starts.
    assert prepared == [] and starts == [original_key]
    _select_field(w, "e1")
    reg[0] += 0.5
    w._prewarm_corrected_results_cache()
    # The raw view draws the raw series, not the filtered or converted ones.
    assert prepared == [raw]
    assert starts[-1] == w._corrected_dialog_cache_key(raw) != original_key
    assert not w._display_prewarm_deferred


@pytest.mark.parametrize("start_error", [False, True])
def test_derived_component_failure_does_not_hold_the_corrected_series(
        main_window, monkeypatch, start_error):
    w = main_window
    raw = _raw_view(w, monkeypatch)
    _select_field(w, "e1")
    starts, attempts = [], []
    if start_error:
        def prepare(*args, **kwargs):
            attempts.append(1)
            raise RuntimeError("controlled thread startup failure")
        monkeypatch.setattr(w, "_prepare_display_components", prepare)
    else:
        w._display_components_failed.update(id(r) for r in raw)
    monkeypatch.setattr(w, "_start_corrected_results_worker",
                        lambda *args, **kwargs: starts.append(args[1]))
    w._prewarm_corrected_results_cache()
    assert starts and not w._display_prewarm_deferred
    assert all(id(r) in w._display_components_failed for r in raw)
    assert not w._display_components_workers
    assert attempts == ([1] if start_error else [])
