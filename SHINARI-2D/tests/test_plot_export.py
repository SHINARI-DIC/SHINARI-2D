"""
Tests for time-series plot settings, rendering, and subset-dialog state.

Checks cover raw/filtered display modes, selected line and text properties,
nonempty PNG output, selected persisted settings, and per-subset extraction.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from src.gui import plot_export as pe
from src.gui.plot_export import (
    TimeSeriesPlotSettings,
    load_plot_settings,
    rc_context,
    render_timeseries,
    save_plot_settings,
    strain_scale_and_ylabel,
)


def test_strain_scale_and_ylabel():
    assert strain_scale_and_ylabel("Strain εx", "—", "ε")[0] == 1.0
    assert strain_scale_and_ylabel("Strain εx", "—", "µε")[0] == 1.0e6
    assert strain_scale_and_ylabel("Strain εx", "—", "%")[0] == 100.0
    # Non-strain fields (pixel/deg) ignore strain_unit
    sc, yl = strain_scale_and_ylabel("Disp u", "pixel", "µε")
    assert sc == 1.0 and "pixel" in yl
    sc2, yl2 = strain_scale_and_ylabel("Angle θ_p", "°", "%")
    assert sc2 == 1.0 and "°" in yl2


def test_render_timeseries_each_mode():
    x = np.arange(50, dtype=float)
    raw = np.sin(x / 5.0) * 0.01
    s = TimeSeriesPlotSettings()
    for show_raw, show_filt in [(True, False), (False, True), (True, True)]:
        fig = Figure()
        ax = fig.add_subplot(111)
        with rc_context(s):
            plotted = render_timeseries(
                ax, x=x, x_label="t",
                raw_series=(raw if show_raw else None), base_label="Raw",
                filtered_series=(raw * 0.5 if show_filt else None),
                field_label="Normal Strain εx", field_unit="—", settings=s,
            )
        assert plotted is True


def test_tick_step_applies_multiplelocator():
    """Specifying xtick_step / ytick_step makes MultipleLocator the major
    locator, with the tick interval set to that value. Left as None (the
    default), it is not applied."""
    from matplotlib.ticker import MultipleLocator
    x = np.arange(50, dtype=float)
    raw = np.sin(x / 5.0) * 0.05

    # explicitly specified
    s = TimeSeriesPlotSettings(xtick_step=10.0, ytick_step=0.02)
    fig = Figure(); ax = fig.add_subplot(111)
    with rc_context(s):
        render_timeseries(ax, x=x, x_label="t", raw_series=raw, base_label="Raw",
                          filtered_series=None, field_label="εx", field_unit="—",
                          settings=s)
    assert isinstance(ax.xaxis.get_major_locator(), MultipleLocator)
    assert isinstance(ax.yaxis.get_major_locator(), MultipleLocator)
    # Check the intervals returned by the locator.
    xs = ax.xaxis.get_major_locator().tick_values(0.0, 100.0)
    assert np.isclose(xs[1] - xs[0], 10.0)
    ys = ax.yaxis.get_major_locator().tick_values(0.0, 0.1)
    assert np.isclose(ys[1] - ys[0], 0.02)

    # The default x-axis locator is not a MultipleLocator.
    s0 = TimeSeriesPlotSettings()
    fig0 = Figure(); ax0 = fig0.add_subplot(111)
    with rc_context(s0):
        render_timeseries(ax0, x=x, x_label="t", raw_series=raw, base_label="Raw",
                          filtered_series=None, field_label="εx", field_unit="—",
                          settings=s0)
    assert not isinstance(ax0.xaxis.get_major_locator(), MultipleLocator)


def test_render_timeseries_series_list_multi():
    """series_list can overlay multiple series, each with its own color and label."""
    x = np.arange(40, dtype=float)
    s = TimeSeriesPlotSettings()
    fig = Figure(); ax = fig.add_subplot(111)
    series_list = [
        {"data": np.sin(x / 5) * 0.01, "color": "#e23b3b", "label": "(2,3)"},
        {"data": np.cos(x / 5) * 0.01, "color": "#3b6fe2", "label": "(4,5)"},
        {"data": np.sin(x / 8) * 0.01, "color": "#36b04a", "label": "(6,7)"},
    ]
    with rc_context(s):
        plotted = render_timeseries(
            ax, x=x, x_label="t", raw_series=None, filtered_series=None,
            field_label="εx", field_unit="—", settings=s, series_list=series_list)
    assert plotted is True
    lines = ax.get_lines()
    assert len(lines) == 3
    from matplotlib.colors import to_hex
    got = [to_hex(ln.get_color()) for ln in lines]
    assert got == ["#e23b3b", "#3b6fe2", "#36b04a"]
    labels = [ln.get_label() for ln in lines]
    assert labels == ["(2,3)", "(4,5)", "(6,7)"]


def test_pin_palette_hex_and_bgr_match():
    """The marker color (BGR) and the line color (hex) are derived from the same color."""
    from src.gui.plot_export import pin_color_hex, pin_color_bgr, PIN_PALETTE_HEX
    assert pin_color_hex(0) == "#e23b3b"
    # hex #e23b3b = RGB(226,59,59) -> BGR(59,59,226)
    assert pin_color_bgr(0) == (59, 59, 226)
    n = len(PIN_PALETTE_HEX)
    assert pin_color_hex(n) == pin_color_hex(0)
    assert pin_color_bgr(n + 1) == pin_color_bgr(1)


def test_title_and_label_font_applied():
    """Check title and label font families, selected sizes, and title weight.

    DejaVu Serif is bundled with Matplotlib and used as the selected font.
    """
    x = np.arange(20, dtype=float)
    s = TimeSeriesPlotSettings(font_family="DejaVu Serif", show_title=True,
                               title_text="T", title_fontsize=28,
                               label_fontsize=15, bold=True)
    fig = Figure()
    ax = fig.add_subplot(111)
    with rc_context(s):
        render_timeseries(ax, x=x, x_label="Time", raw_series=x, base_label="Raw",
                          filtered_series=None, field_label="Strain", field_unit="—",
                          settings=s)
    assert ax.title.get_fontname() == "DejaVu Serif"
    assert ax.xaxis.label.get_fontname() == "DejaVu Serif"
    assert ax.yaxis.label.get_fontname() == "DejaVu Serif"
    assert ax.title.get_fontfamily() == ["DejaVu Serif", "Yu Gothic", "Meiryo"]
    assert ax.xaxis.label.get_fontfamily() == ["DejaVu Serif", "Yu Gothic", "Meiryo"]
    assert ax.yaxis.label.get_fontfamily() == ["DejaVu Serif", "Yu Gothic", "Meiryo"]
    assert ax.title.get_fontsize() == 28
    assert ax.xaxis.label.get_fontsize() == 15
    assert ax.title.get_fontweight() == "bold"


def test_savefig_png(tmp_path):
    x = np.arange(30, dtype=float)
    raw = np.cos(x / 4.0)
    s = TimeSeriesPlotSettings(figsize_w_cm=12.0, figsize_h_cm=8.0, dpi=100)
    fig = Figure(figsize=(s.figsize_w_cm / 2.54, s.figsize_h_cm / 2.54), dpi=s.dpi)
    ax = fig.add_subplot(111)
    with rc_context(s):
        render_timeseries(
            ax, x=x, x_label="Movie frame", raw_series=raw, base_label="Raw",
            filtered_series=None, field_label="Displacement u", field_unit="pixel",
            settings=s,
        )
    out = tmp_path / "ts.png"
    with rc_context(s):
        fig.savefig(str(out), dpi=s.dpi, bbox_inches="tight")
    assert out.exists() and out.stat().st_size > 0


def test_settings_roundtrip(tmp_path, monkeypatch):
    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(pe, "_PREF_PATH", pref)
    s = TimeSeriesPlotSettings(
        font_family="Meiryo", dpi=150, strain_unit="µε",
        ymin=-1.0, ymax=2.0, bold=True, legend_loc="upper right",
    )
    save_plot_settings(s)
    loaded = load_plot_settings()
    assert loaded.font_family == "Meiryo"
    assert loaded.dpi == 150
    assert loaded.strain_unit == "µε"
    assert loaded.ymin == -1.0 and loaded.ymax == 2.0
    assert loaded.bold is True
    assert loaded.legend_loc == "upper right"


def test_extract_series_derived_matches_property():
    """Check selected extracted fields against DICResult at one subset.

    The comparison uses twelve synthetic result frames.
    """
    from src.core.dic_engine import DICResult
    from src.gui.subset_timeseries_dialog import _extract_series

    rng = np.random.default_rng(3)
    res = []
    for _ in range(12):
        exx = rng.normal(0, 0.02, (5, 6))
        eyy = rng.normal(0, 0.02, (5, 6))
        exy = rng.normal(0, 0.02, (5, 6))
        gx, gy = np.meshgrid(np.arange(6), np.arange(5))
        res.append(DICResult(np.zeros((5, 6, 2)), np.ones((5, 6)), exx, eyy, exy,
                             gx.astype(float), gy.astype(float)))
    r0, c0 = 2, 3
    for field in ("e1", "e2", "theta_p", "gamma_eq", "ezz", "ezz_finite", "exx", "exy"):
        fast = _extract_series(res, r0, c0, field)
        ref = np.array([getattr(r, field)[r0, c0] for r in res])
        assert np.allclose(fast, ref, equal_nan=True), field


def test_dialog_field_preserved_on_filter_update():
    """Check field preservation for field=None and explicit field updates."""
    from PySide6.QtWidgets import QApplication
    from src.core.dic_engine import DICResult
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841

    def _mk(t):
        exx = np.full((3, 3), 0.001 * t)
        eyy = np.full((3, 3), -0.0005 * t)
        exy = np.full((3, 3), 0.0002 * t)
        gx, gy = np.meshgrid(np.arange(3), np.arange(3))
        return DICResult(np.zeros((3, 3, 2)), np.ones((3, 3)), exx, eyy, exy,
                         gx.astype(float), gy.astype(float))

    res = [_mk(t) for t in range(8)]
    dlg = SubsetTimeSeriesDialog()
    dlg.update_subset(res, 1, 1, field="eyy", fps=2000.0)
    assert dlg._field == "eyy"
    # Simulate a field selection in the dialog.
    dlg._field = "exy"
    # equivalent to a filter change (re-update with field=None) -> field preserved
    dlg.update_subset(res, 1, 1, field=None, fps=2000.0)
    assert dlg._field == "exy"
    # equivalent to a main-field change (field specified) -> follows it
    dlg.update_subset(res, 1, 1, field="e1", fps=2000.0)
    assert dlg._field == "e1"
    dlg.close()


def test_dialog_finite_measure_hides_engineering_only_fields_and_keeps_user_fps():
    from PySide6.QtWidgets import QApplication
    from src.core.dic_engine import DICResult
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    z = np.zeros((2, 2), dtype=float)
    gx, gy = np.meshgrid(np.arange(2), np.arange(2))
    result = DICResult(
        np.zeros((2, 2, 2)), np.ones((2, 2)), z, z, z,
        gx.astype(float), gy.astype(float),
    )
    dlg = SubsetTimeSeriesDialog()
    dlg.update_subset(
        [result], 0, 0, field="gamma_eq", fps=2000.0,
        strain_measure="engineering",
        incompressibility_fields=("ezz", "gamma_eq"),
    )
    assert dlg._field == "gamma_eq"
    assert dlg._combo_field.findData("gamma_eq") >= 0

    dlg._spin_fps.setValue(123.0)
    dlg.update_filter(None, fps=2000.0, redraw=False)
    dlg.update_subset(
        [result], 0, 0, field=None, fps=2000.0,
        strain_measure="green_lagrange",
    )

    assert dlg._fps == 123.0
    assert dlg._spin_fps.value() == 123.0
    assert dlg._field == "exx"
    for field in ("gamma_eq", "ezz", "ezz_finite"):
        assert dlg._combo_field.findData(field) == -1
    dlg.close()


def test_settings_save_preserves_other_keys(tmp_path, monkeypatch):
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True, exist_ok=True)
    pref.write_text(json.dumps({"language": "en", "timeseries_plot": {"dpi": 99}}),
                    encoding="utf-8")
    monkeypatch.setattr(pe, "_PREF_PATH", pref)
    save_plot_settings(TimeSeriesPlotSettings(dpi=222))
    data = json.loads(pref.read_text(encoding="utf-8"))
    assert data["language"] == "en"               # language setting is preserved
    assert data["timeseries_plot"]["dpi"] == 222   # overwritten


def test_load_settings_ignores_entry_that_is_not_an_object(tmp_path, monkeypatch):
    """A saved entry that is not a JSON object gives the default settings."""
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pe, "_PREF_PATH", pref)
    for entry in (None, [], [1, 2], "text", 5, True):
        pref.write_text(json.dumps({"timeseries_plot": entry}), encoding="utf-8")
        assert load_plot_settings() == TimeSeriesPlotSettings()
