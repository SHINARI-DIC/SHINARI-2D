"""
test_timeseries_zoom.py
=======================
Regression tests for rectangle zoom, wheel zoom, and plot-marker
display on the time-series graph.

Covers:
  * Interactive zoom (_zoom_xlim/_zoom_ylim) is applied to the axes after _redraw
  * Plot markers appear once the in-view frame count drops to or below the
    threshold, and stay off for the 400-frame full view
  * _reset_zoom / double-click restores the full view
  * The wheel narrows the zoom range
  * Ctrl+drag (press -> release) commits a rectangle zoom
  * Separate export axes omit interactive zoom and markers (_render_into)
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.core.dic_engine import DICResult
from src.core.dic_engine import (
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
)
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog


def _mk_results(n=100):
    res = []
    for t in range(n):
        exx = np.full((3, 3), 0.001 * t)
        eyy = np.full((3, 3), -0.0005 * t)
        exy = np.full((3, 3), 0.0002 * t)
        gx, gy = np.meshgrid(np.arange(3), np.arange(3))
        res.append(DICResult(np.zeros((3, 3, 2)), np.ones((3, 3)), exx, eyy, exy,
                             gx.astype(float), gy.astype(float)))
    return res


class _Evt:
    """Minimal stub for a matplotlib MouseEvent."""

    def __init__(self, ax, xdata=0.0, ydata=0.0, button=1, dblclick=False, step=0):
        self.inaxes = ax
        self.xdata = xdata
        self.ydata = ydata
        self.button = button
        self.dblclick = dblclick
        self.step = step


def _mk_dialog(n=100):
    dlg = SubsetTimeSeriesDialog()
    # Zoom behavior must not depend on the user's persisted export preset.
    dlg._plot_settings.strain_unit = "ε"
    dlg._plot_settings.swap_axes = False
    dlg._plot_settings.invert_x = False
    dlg._plot_settings.invert_y = False
    dlg._plot_settings.xmin = None
    dlg._plot_settings.xmax = None
    dlg._plot_settings.ymin = None
    dlg._plot_settings.ymax = None
    # Frame axis (no fps): x = 1..n
    dlg.update_subset(_mk_results(n), 1, 1, field="exx", fps=None,
                      frame_offset=0, frame_step=1, first_rel_idx=1)
    return dlg


def test_zoom_applies_to_axes(app):
    """_zoom_xlim/_zoom_ylim are reflected in the axis range after _redraw."""
    dlg = _mk_dialog()
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._zoom_ylim = (-0.01, 0.01)
    dlg._redraw()
    x0, x1 = dlg._ax.get_xlim()
    assert np.isclose(x0, 10.0) and np.isclose(x1, 30.0)
    y0, y1 = dlg._ax.get_ylim()
    assert np.isclose(y0, -0.01) and np.isclose(y1, 0.01)
    dlg.close()


def test_markers_toggle_with_zoom(app):
    """No markers in the full view (many frames); markers appear once zoom reduces the point count."""
    dlg = _mk_dialog(n=400)
    dlg._redraw()
    line = dlg._ax.get_lines()[0]
    assert line.get_marker() in ("None", None, "")   # 400 points > threshold 200 -> line only
    # Narrow to ~21 points in view -> markers appear
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._redraw()
    assert dlg._ax.get_lines()[0].get_marker() == "o"
    dlg.close()


def test_markers_show_at_moderate_zoom(app):
    """Markers appear with 151 visible frames, below the 200-frame threshold."""
    dlg = _mk_dialog(n=400)
    dlg._zoom_xlim = (50.0, 200.0)   # Frames 50 through 200: 151 visible points
    dlg._redraw()
    assert dlg._ax.get_lines()[0].get_marker() == "o"
    dlg.close()


def test_reset_zoom(app):
    """_reset_zoom restores the full view and markers disappear."""
    dlg = _mk_dialog(n=400)
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._redraw()
    assert dlg._ax.get_lines()[0].get_marker() == "o"
    dlg._reset_zoom()
    assert dlg._zoom_xlim is None and dlg._zoom_ylim is None
    assert dlg._ax.get_lines()[0].get_marker() in ("None", None, "")
    dlg.close()


def test_field_change_resets_transient_view_but_keeps_export_ranges(app):
    """Switching from strain to displacement starts from an automatic live view."""
    dlg = _mk_dialog()
    dlg._plot_settings.xmin = 3.0
    dlg._plot_settings.xmax = 80.0
    dlg._plot_settings.ymin = -2.0
    dlg._plot_settings.ymax = 2.0
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._zoom_ylim = (-0.01, 0.01)

    dlg._combo_field.setCurrentIndex(dlg._combo_field.findData("u"))

    assert dlg._field == "u"
    assert dlg._zoom_xlim is None and dlg._zoom_ylim is None
    assert (dlg._plot_settings.xmin, dlg._plot_settings.xmax) == (3.0, 80.0)
    assert (dlg._plot_settings.ymin, dlg._plot_settings.ymax) == (-2.0, 2.0)
    dlg.close()


@pytest.mark.parametrize("multiple", [False, True])
def test_main_window_field_sync_resets_view_and_unit_controls(app, multiple):
    """A synchronized quantity change must behave like the dialog combo."""
    dlg = _mk_dialog()
    dlg._plot_settings.xmin = 3.0
    dlg._plot_settings.xmax = 80.0
    dlg._plot_settings.ymin = -2.0
    dlg._plot_settings.ymax = 2.0
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._zoom_ylim = (-0.01, 0.01)

    if multiple:
        dlg.update_subsets(
            _mk_results(), [(1, 1), (2, 2)], ["#0088ff", "#ff8800"],
            field="u",
        )
    else:
        dlg.update_subset(_mk_results(), 1, 1, field="u")

    assert dlg._field == "u"
    assert dlg._zoom_xlim is None and dlg._zoom_ylim is None
    assert dlg._lbl_unit.isHidden() and dlg._combo_unit.isHidden()
    assert (dlg._plot_settings.xmin, dlg._plot_settings.xmax) == (3.0, 80.0)
    assert (dlg._plot_settings.ymin, dlg._plot_settings.ymax) == (-2.0, 2.0)
    dlg.close()


def test_measure_sync_resets_view_and_replaces_engineering_only_field(app):
    """Changing strain definition resets zoom and removes invalid components."""
    dlg = _mk_dialog()
    assert dlg._combo_field.findData("ezz") < 0
    dlg.update_subset(_mk_results(), 1, 1, incompressibility_fields=("ezz", "gamma_eq"))
    assert dlg._combo_field.findData("ezz_finite") < 0
    ezz_idx = dlg._combo_field.findData("ezz")
    assert ezz_idx >= 0
    dlg._combo_field.setCurrentIndex(ezz_idx)
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._zoom_ylim = (-0.01, 0.01)

    dlg.update_subset(
        _mk_results(), 1, 1, field=None, strain_measure="green_lagrange",
    )

    assert dlg._field == "exx"
    assert dlg._combo_field.findData("ezz") < 0
    assert dlg._zoom_xlim is None and dlg._zoom_ylim is None
    dlg.close()


@pytest.mark.parametrize(
    ("measure", "expected_ui", "expected_plot"),
    [
        ("engineering", "工学ひずみ", "Small strain"),
        (
            STRAIN_MEASURE_GREEN_LAGRANGE,
            "Green–Lagrangeひずみ",
            "Green-Lagrange strain",
        ),
        (
            STRAIN_MEASURE_TRUE,
            "真ひずみ（Hencky）",
            "True strain (Hencky)",
        ),
    ],
)
def test_strain_definition_is_visible_in_live_and_export_axis(
    app, measure, expected_ui, expected_plot,
):
    """Live and export axes label the selected strain definition."""
    dlg = _mk_dialog()
    dlg.update_subset(
        _mk_results(), 1, 1, field="exx", strain_measure=measure,
    )

    assert expected_ui in dlg.windowTitle()
    assert expected_plot in dlg._ax.get_ylabel()
    assert "field = exx" not in dlg._lbl_info.text()

    fig = Figure()
    ax = fig.add_subplot(111)
    assert dlg._render_into(ax, "exx")
    assert expected_plot in ax.get_ylabel()
    fig.clear()
    dlg.close()


def test_displacement_graph_does_not_claim_a_strain_definition(app):
    dlg = _mk_dialog()
    dlg.update_subset(
        _mk_results(), 1, 1, field="u",
        strain_measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    assert dlg.windowTitle() == "サブセット時系列"
    assert "strain" not in dlg._ax.get_ylabel().lower()
    assert "field = u" not in dlg._lbl_info.text()
    dlg.close()


def test_reset_view_range_button_restores_automatic_live_view(app):
    dlg = _mk_dialog()
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._zoom_ylim = (-0.01, 0.01)

    dlg._btn_reset_view_range.click()

    assert dlg._zoom_xlim is None and dlg._zoom_ylim is None
    dlg.close()


def test_timeseries_tooltips_use_current_unnumbered_section_names(app):
    dlg = _mk_dialog()

    assert "7. エクスポート" not in dlg._btn_open_dir.toolTip()
    assert "出力 / 保存" in dlg._btn_open_dir.toolTip()
    assert "\n" in dlg._btn_open_dir.toolTip()
    assert "\n" in dlg._canvas.toolTip()

    dlg.close()


def test_scroll_zoom_narrows(app):
    """Wheel (up) narrows the zoom range relative to the current one."""
    dlg = _mk_dialog()
    dlg._redraw()
    span0 = abs(dlg._ax.get_xlim()[1] - dlg._ax.get_xlim()[0])
    dlg._on_canvas_scroll(_Evt(dlg._ax, xdata=50.0, ydata=0.0, step=1))
    assert dlg._zoom_xlim is not None
    span1 = abs(dlg._zoom_xlim[1] - dlg._zoom_xlim[0])
    assert span1 < span0
    dlg.close()


def test_ctrl_drag_zoom(app, monkeypatch):
    """Ctrl+drag (press -> release) commits a rectangle zoom."""
    dlg = _mk_dialog()
    dlg._redraw()
    # Pin keyboardModifiers to Ctrl held down
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.ControlModifier))
    dlg._on_canvas_press(_Evt(dlg._ax, xdata=20.0, ydata=-0.005, button=1))
    assert dlg._drag_start == (20.0, -0.005)
    assert dlg._rubber is not None
    dlg._on_canvas_motion(_Evt(dlg._ax, xdata=60.0, ydata=0.005, button=1))
    dlg._on_canvas_release(_Evt(dlg._ax, xdata=60.0, ydata=0.005, button=1))
    assert dlg._drag_start is None
    assert dlg._rubber is None
    assert dlg._zoom_xlim == (20.0, 60.0)
    assert np.isclose(dlg._ax.get_xlim()[0], 20.0)
    dlg.close()


def test_single_axis_horizontal_zoom(app, monkeypatch):
    """Wide horizontal drag (time-window zoom): zooms X only, leaves Y untouched (None)."""
    dlg = _mk_dialog()
    dlg._redraw()
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.ControlModifier))
    dlg._on_canvas_press(_Evt(dlg._ax, xdata=20.0, ydata=0.05, button=1))
    dlg._on_canvas_release(_Evt(dlg._ax, xdata=60.0, ydata=0.05001, button=1))  # dy≈0
    assert dlg._zoom_xlim == (20.0, 60.0)
    assert dlg._zoom_ylim is None    # Y did not move -> no zoom
    dlg.close()


def test_single_axis_vertical_zoom(app, monkeypatch):
    """Tall vertical drag (value-band zoom): zooms Y only, leaves X untouched (None)."""
    dlg = _mk_dialog()
    dlg._redraw()
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.ControlModifier))
    dlg._on_canvas_press(_Evt(dlg._ax, xdata=50.0, ydata=0.02, button=1))
    dlg._on_canvas_release(_Evt(dlg._ax, xdata=50.0001, ydata=0.08, button=1))  # dx≈0
    assert dlg._zoom_ylim == (0.02, 0.08)
    assert dlg._zoom_xlim is None
    dlg.close()


def test_zoom_preserves_inverted_axis(app):
    """Redrawing with a Y zoom range preserves the descending axis direction."""
    dlg = _mk_dialog()
    dlg._plot_settings.invert_y = True
    dlg._zoom_ylim = (0.02, 0.06)
    dlg._redraw()
    y0, y1 = dlg._ax.get_ylim()
    assert y0 > y1, f"Inversion was not preserved: ylim=({y0},{y1})"
    dlg.close()


def test_wheel_zoom_keeps_inverted_axes_on_every_step(app):
    """Repeated wheel zoom must not flip an inverted axis back and forth."""
    dlg = _mk_dialog()
    dlg._plot_settings.invert_x = True
    dlg._plot_settings.invert_y = True
    dlg._redraw()
    for _ in range(3):
        x0, x1 = dlg._ax.get_xlim()
        y0, y1 = dlg._ax.get_ylim()
        dlg._on_canvas_scroll(_Evt(
            dlg._ax, xdata=(x0 + x1) / 2.0, ydata=(y0 + y1) / 2.0, step=1))
        assert dlg._zoom_xlim[0] < dlg._zoom_xlim[1]
        assert dlg._zoom_ylim[0] < dlg._zoom_ylim[1]
        x0, x1 = dlg._ax.get_xlim()
        y0, y1 = dlg._ax.get_ylim()
        assert x0 > x1, f"X inversion was lost: xlim=({x0},{x1})"
        assert y0 > y1, f"Y inversion was lost: ylim=({y0},{y1})"
    dlg.close()


def test_escape_closes_the_dialog_and_notifies_the_owner(app):
    """Esc without zoom dismisses the dialog through the close notification."""
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtCore import QEvent

    dlg = _mk_dialog()
    dlg.show()
    app.processEvents()
    notifications = []
    dlg.closed.connect(lambda: notifications.append(True))
    dlg.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    app.processEvents()
    assert notifications == [True]
    assert not dlg.isVisible()


def test_double_click_resets(app, monkeypatch):
    """Double-click (without Ctrl) clears the zoom."""
    dlg = _mk_dialog()
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._redraw()
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.NoModifier))
    dlg._on_canvas_press(_Evt(dlg._ax, xdata=15.0, ydata=0.0, button=1, dblclick=True))
    assert dlg._zoom_xlim is None
    dlg.close()


def test_export_path_has_no_zoom_or_markers(app):
    """Separate export axes omit interactive zoom and markers (_render_into)."""
    dlg = _mk_dialog(n=100)
    dlg._zoom_xlim = (10.0, 30.0)
    dlg._redraw()   # Live display has zoom + markers
    # _render_into on a separate export ax has no markers and no zoom
    fig = Figure()
    ax2 = fig.add_subplot(111)
    ok = dlg._render_into(ax2, dlg._field)
    assert ok
    assert ax2.get_lines()[0].get_marker() in ("None", None, "")
    # The export ax uses the full (configured/auto) range, not the zoom range (10,30)
    assert abs(ax2.get_xlim()[1] - ax2.get_xlim()[0]) > 30.0
    fig.clear()
    dlg.close()
