"""Principal-axis averages and previews respect 180-degree periodicity."""
from __future__ import annotations
import numpy as np
import pytest
from src import i18n
from src.core.dic_engine import DICResult
from src.core.temporal_filter import TemporalFilterParameters, apply_to_1d_series
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog


def _stats(window, monkeypatch, values, key="theta_p"):
    monkeypatch.setattr(i18n, "_LANG", "ja")
    monkeypatch.setattr(window, "_selected_overlay_key", lambda: key)
    monkeypatch.setattr(window, "_stats_data_clipped", lambda *_: False)
    window._update_stats_label(np.asarray(values))
    return window._lbl_stats.text()


def _results(angles):
    x, y = np.meshgrid(np.arange(2.), np.arange(2.))
    results = []
    for angle in angles:
        radians2 = np.deg2rad(2 * angle)
        c = np.full(x.shape, np.cos(radians2))
        s = np.full(x.shape, np.sin(radians2))
        results.append(DICResult(np.zeros(x.shape + (2,)), np.ones_like(x), c, -c, s, x, y))
    return results


def test_stats_mean_is_axial_and_extrema_unchanged(main_window, monkeypatch):
    text = _stats(main_window, monkeypatch, [89.5, -89.5] * 4)
    assert text in ("値域: 最小=-89.5  平均=90  最大=89.5", "値域: 最小=-89.5  平均=-90  最大=89.5")


def test_stats_case_a_matches_independent_complex_mean(main_window, monkeypatch):
    y = np.arange(92., 165., 8.)
    values = np.degrees(.5 * np.arctan2(.00004 * (y - 130), .003 - .012))
    mean = np.angle(np.mean(np.exp(2j * np.deg2rad(values))), deg=True) / 2
    text = _stats(main_window, monkeypatch, values)
    assert text == f"値域: 最小={values.min():.4g}  平均={mean:.4g}  最大={values.max():.4g}"


@pytest.mark.parametrize("key", ["exx", "u"])
def test_scalar_stats_keep_arithmetic_mean(main_window, monkeypatch, key):
    assert _stats(main_window, monkeypatch, [-2., 1., 7.], key) == "値域: 最小=-2  平均=2  最大=7"


def test_undefined_axial_mean_has_reason_and_clears_it(main_window, monkeypatch):
    assert _stats(main_window, monkeypatch, [0., 90.]) == "値域: 最小=0  平均=—  最大=90"
    assert main_window._lbl_stats.toolTip() == "主軸の向きが打ち消し合うため、平均方向を定められません。"
    _stats(main_window, monkeypatch, [1., 2.], "exx")
    assert main_window._lbl_stats.toolTip() == ""


def test_preview_remains_near_vertical_axis(app):
    dialog = SubsetTimeSeriesDialog()
    try:
        results = _results([89., -89.] * 6)
        dialog.update_subset(results, 0, 0, field="theta_p", fps=100.)
        dialog.update_filter(TemporalFilterParameters(enabled=True, moving_avg_on=True, moving_avg_window=3), fps=100., filtered_results=None)
        actual = dialog._filtered_series(0, 0, "theta_p")
        assert actual is not None and dialog._chk_filtered.isEnabled()
        assert np.max(np.abs((actual - 90 + 90) % 180 - 90)) <= 2.
    finally:
        dialog.close()


def test_scalar_preview_is_byte_identical_to_existing_filter(app):
    dialog = SubsetTimeSeriesDialog()
    try:
        results = _results([0., 20., 40., 60., 80.])
        params = TemporalFilterParameters(enabled=True, moving_avg_on=True, moving_avg_window=3)
        dialog.update_subset(results, 0, 0, field="exx", fps=100.)
        dialog.update_filter(params, fps=100., filtered_results=None)
        source = np.asarray([r.exx[0, 0] for r in results])
        expected = apply_to_1d_series(source, params, 100., guard_dc=True)
        actual = dialog._filtered_series(0, 0, "exx")
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
    finally:
        dialog.close()


def test_full_field_angle_results_take_priority_unchanged(app):
    dialog = SubsetTimeSeriesDialog()
    try:
        source = _results([89., -89.] * 3)
        full = _results([10., 20., 30., 40., 50., 60.])
        params = TemporalFilterParameters(enabled=True, moving_avg_on=True, moving_avg_window=3)
        dialog.update_subset(source, 0, 0, field="theta_p", fps=100.)
        dialog.update_filter(params, fps=100., filtered_results=full)
        expected = np.asarray([r.theta_p[0, 0] for r in full])
        actual = dialog._filtered_series(0, 0, "theta_p")
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
    finally:
        dialog.close()
