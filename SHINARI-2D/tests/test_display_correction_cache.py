"""Reuse spatial correction for painting and picking without changing results."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker

from src.core.correction import apply_correction_to_result
from src.core.dic_engine import DICParameters, DICResult


def _result(offset=0.0):
    x, y = np.meshgrid(np.arange(7)*10.0+20, np.arange(6)*10.0+20)
    u = .02*x + offset
    v = -.01*y
    u[3, 3] += 8
    return DICResult(
        displacements=np.stack((u, v), axis=-1),
        correlation=np.full(x.shape, .95), exx=x*0, eyy=x*0, exy=x*0,
        grid_x=x+u, grid_y=y+v, backend="test",
    )


def _prepare(w):
    w._chk_correction.setChecked(True)
    w._results = [_result(), _result(.5)]
    w._current_result = w._results[0]
    w._current_frame = np.zeros((120, 140, 3), np.uint8)
    w._analysis_params = DICParameters(step_size=10)
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(
            w._combo_display_mode.findData("heatmap_corrected"))
    return w._results


def _direct(w, raw):
    return apply_correction_to_result(
        raw, dataclasses.replace(w._correction_params(), enabled=True),
        w._render_step_size(),
        displacement_smoothing_sigma=w._displacement_smoothing_sigma_value(),
        strain_window=w._spin_strain_window.value(),
        disp_reg_lambda=w._disp_reg_lambda_value(), measure=w._result_strain_measure(),
    )


def test_one_correction_serves_picking_painting_and_hover(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)[0]
    expected = _direct(w, raw)
    calls = []

    def count(*args, **kwargs):
        calls.append(args[0])
        return apply_correction_to_result(*args, **kwargs)

    monkeypatch.setattr("src.core.correction.apply_correction_to_result", count)
    # A synchronous caller may already have prepared this one display frame.
    # Painting and hover must reuse it. Cold asynchronous preparation is
    # covered by test_display_cache_gui, including results without playback.
    w._correct_result_for_display(raw)
    w._update_display()
    w._show_hover_values(3, 3)
    w._update_display()
    assert len(calls) == 1
    actual = w._force_correct_result(raw)
    for name in ("displacements", "grid_x", "grid_y", "exx", "eyy", "exy"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    pixels = w._compose_display_image(False)
    monkeypatch.setattr(w, "_force_correct_result", lambda r: _direct(w, r))
    np.testing.assert_array_equal(pixels, w._compose_display_image(False))


def test_completed_series_serves_arbitrary_frame_order(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    corrected = [_direct(w, r) for r in raw]
    key = w._corrected_dialog_cache_key(raw)
    w._subset_dialog_corrected_cache = (key, corrected)

    def forbidden(*args, **kwargs):
        raise AssertionError("a completed series must not be recalculated")

    monkeypatch.setattr("src.core.correction.apply_correction_to_result", forbidden)
    for i in (1, 0, 1, 0):
        assert w._correct_result_for_display(raw[i]) is corrected[i]


@pytest.mark.parametrize("change", ["generation", "threshold", "window", "degree", "sigma", "strain_window", "regularization", "measure"])
def test_changed_settings_never_use_old_completed_or_single_frame(
        main_window, monkeypatch, change):
    w = main_window
    raw = _prepare(w)
    first = w._correct_result_for_display(raw[0])
    w._subset_dialog_corrected_cache = (
        w._corrected_dialog_cache_key(raw), [first, _direct(w, raw[1])])
    assert w._correct_result_for_display(raw[0]) is first
    if change == "generation":
        w._results_generation += 1
    elif change in ("threshold", "window", "degree"):
        cp = w._correction_params()
        field, value = {"threshold": ("outlier_threshold", 3.5),
                        "window": ("polyfit_window", 3),
                        "degree": ("polyfit_degree", 1)}[change]
        monkeypatch.setattr(w, "_correction_params", lambda: dataclasses.replace(cp, **{field: value}))
    elif change == "sigma":
        monkeypatch.setattr(w, "_displacement_smoothing_sigma_value", lambda: 2.0)
    elif change == "strain_window":
        with QSignalBlocker(w._spin_strain_window):
            w._spin_strain_window.setValue(w._spin_strain_window.value()+2)
    elif change == "regularization":
        monkeypatch.setattr(w, "_disp_reg_lambda_value", lambda: 37.0)
    else:
        w._result_strain_measure_value = "green_lagrange"
    got = w._correct_result_for_display(raw[0])
    assert got is not first
    expected = _direct(w, raw[0])
    np.testing.assert_array_equal(got.displacements, expected.displacements)
    np.testing.assert_array_equal(got.exx, expected.exx)


def test_distinct_frame_and_replaced_project_cannot_hit_old_cache(main_window):
    w = main_window
    raw = _prepare(w)
    first = w._correct_result_for_display(raw[0])
    second = w._correct_result_for_display(raw[1])
    assert first is not second
    assert w._display_corrected_frame[1] is raw[1]
    # The memo has one entry, rather than retaining every visited frame.
    assert w._correct_result_for_display(raw[0]) is not first
    w._clear_strain_measure_cache()
    assert w._display_corrected_frame is None
    assert w._display_corrected_series is None


def test_off_returns_raw_even_with_ready_corrected_cache(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w)
    cp = dataclasses.replace(w._correction_params(), enabled=False)
    monkeypatch.setattr(w, "_correction_params", lambda: cp)
    w._subset_dialog_corrected_cache = (
        w._corrected_dialog_cache_key(raw), [_direct(w, r) for r in raw])
    assert w._maybe_correct_result(raw[0]) is raw[0]
    assert w._force_correct_result(raw[0]) is w._subset_dialog_corrected_cache[1][0]


def test_same_shape_unrelated_frame_does_not_reuse_completed_entry(main_window):
    w = main_window
    raw = _prepare(w)
    corrected = [_direct(w, r) for r in raw]
    w._subset_dialog_corrected_cache = (w._corrected_dialog_cache_key(raw), corrected)
    assert w._correct_result_for_display(raw[0]) is corrected[0]
    unrelated = _result(4.0)
    got = w._correct_result_for_display(unrelated)
    np.testing.assert_array_equal(got.displacements, _direct(w, unrelated).displacements)
    assert got is not corrected[0]
