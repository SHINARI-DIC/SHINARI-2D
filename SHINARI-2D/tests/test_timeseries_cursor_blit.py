"""Cursor-only painting must match the complete graph pixel for pixel."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog


def _results(count=40):
    x, y = np.meshgrid(np.arange(3, dtype=float), np.arange(3, dtype=float))
    output = []
    for index in range(count):
        value = .02 * np.sin(index / 7) + .001 * x
        output.append(DICResult(
            displacements=np.stack((value, value * 2), axis=-1),
            correlation=np.full(x.shape, .9), exx=value,
            eyy=-value, exy=value * .3, grid_x=x, grid_y=y,
        ))
    return output


def _draw_until_layout_settles(dialog, tolerance=1e-6, limit=12):
    """Draw until tight_layout moves the axes by less than ``tolerance`` px.

    The figure recomputes tight_layout on every draw, and after the labels
    change each pass moves the axes only part of the way. Changing from the
    exx label to the two-line eyy label with mathtext left a movement of
    0.0002 px after two draws, which still changed the antialiasing of the
    curve, so a fixed number of draws is not enough.
    """
    previous = None
    for _ in range(limit):
        dialog._canvas.draw()
        bounds = np.asarray(dialog._ax.bbox.bounds, dtype=float)
        if previous is not None and np.max(np.abs(bounds - previous)) < tolerance:
            return
        previous = bounds
    raise AssertionError("tight_layout kept moving the axes")


@pytest.fixture
def graph(app):
    dialog = SubsetTimeSeriesDialog()
    dialog._plot_settings.legend_loc = "upper right"
    dialog._plot_settings.x_axis_mode = "frame"
    dialog.update_subset(_results(), 1, 1, field="exx")
    dialog.set_current_frame(6)
    _draw_until_layout_settles(dialog)
    yield dialog
    dialog.close()
    dialog.deleteLater()


def _pixels(dialog):
    return np.asarray(dialog._canvas.buffer_rgba()).copy()


def _assert_full_draw_matches(dialog, monkeypatch):
    incremental = _pixels(dialog)
    with monkeypatch.context() as patch:
        patch.setattr(dialog, "_cursor_blit_supported", lambda: False)
        dialog._canvas.draw()
        np.testing.assert_array_equal(incremental, _pixels(dialog))
    dialog._canvas.draw()


@pytest.mark.parametrize("swap,fps", [(False, None), (True, None), (False, 1000), (True, 1000)])
def test_cursor_moves_without_redrawing_curves_and_matches_full_draw(
        graph, monkeypatch, swap, fps):
    graph._plot_settings.swap_axes = swap
    graph._plot_settings.x_axis_mode = "time" if fps else "frame"
    graph.update_subset(_results(), 1, 1, field="exx", fps=fps)
    _draw_until_layout_settles(graph)
    background = graph._cursor_background
    assert background is not None
    redraws = []
    monkeypatch.setattr(graph._canvas, "draw_idle", lambda: redraws.append(True))

    for frame in (12, 25, 3, -10, 80):
        graph.set_current_frame(frame)
        assert not redraws
        assert graph._cursor_background is background
        _assert_full_draw_matches(graph, monkeypatch)
        background = graph._cursor_background


def test_new_curve_or_style_cannot_reuse_old_background(graph, monkeypatch):
    graph._plot_settings.line_color_raw = "black"
    graph._plot_settings.show_grid = False
    graph.update_subset(_results(24), 2, 1, field="eyy")
    assert graph._cursor_background is None
    _draw_until_layout_settles(graph)
    graph.set_current_frame(13)
    _assert_full_draw_matches(graph, monkeypatch)


def test_axis_limit_change_invalidates_background_before_next_frame(graph, monkeypatch):
    graph._ax.set_xlim(8, 26)
    requested = []
    monkeypatch.setattr(graph._canvas, "draw_idle", lambda: requested.append(True))
    graph.set_current_frame(15)
    assert requested == [True]
    assert graph._cursor_background is None
    _draw_until_layout_settles(graph)
    graph.set_current_frame(18)
    _assert_full_draw_matches(graph, monkeypatch)


def test_zoom_and_resize_regenerate_complete_background(graph, monkeypatch):
    graph._on_canvas_scroll(SimpleNamespace(
        inaxes=graph._ax, xdata=18.0, ydata=0.0, step=1))
    assert graph._cursor_background is None
    _draw_until_layout_settles(graph)
    graph.set_current_frame(17)
    _assert_full_draw_matches(graph, monkeypatch)
    graph._plot_settings.figsize_w_cm = 15
    graph._plot_settings.figsize_h_cm = 9
    graph._fit_preview_to_viewport()
    assert graph._cursor_background is None
    _draw_until_layout_settles(graph)
    graph.set_current_frame(19)
    _assert_full_draw_matches(graph, monkeypatch)


def test_moving_best_legend_requests_full_redraw(graph, monkeypatch):
    graph._plot_settings.legend_loc = "best"
    graph._redraw()
    graph._ax.set_ylim(-.1, .1)
    _draw_until_layout_settles(graph)
    redraws = []
    monkeypatch.setattr(graph._canvas, "draw_idle", lambda: redraws.append(True))
    for frame in range(1, 41):
        graph.set_current_frame(frame)
        if redraws:
            break
    assert redraws, "the best legend must move away from an intersecting cursor"
    assert graph._cursor_background is None
    graph._canvas.draw()
    _assert_full_draw_matches(graph, monkeypatch)


@pytest.mark.parametrize("foreground", ["rubber", "same_zorder", "second_axes"])
def test_foreground_layers_use_exact_full_draw(graph, monkeypatch, foreground):
    if foreground == "rubber":
        graph._begin_rubber(8, -.01)
        graph._update_rubber(22, .015)
    elif foreground == "same_zorder":
        graph._ax.axhline(.005, color="black", linewidth=3, zorder=10)
    else:
        extra = graph._figure.add_axes([.4, .4, .25, .25])
        extra.plot([0, 1], [0, 1])
    graph._canvas.draw()
    assert graph._cursor_background is None
    assert not graph._cursor_line.get_animated()
    requested = []
    monkeypatch.setattr(graph._canvas, "draw_idle", lambda: requested.append(True))
    graph.set_current_frame(15)
    assert requested == [True]
    graph._canvas.draw()
    _assert_full_draw_matches(graph, monkeypatch)


def test_multi_pin_curves_and_legend_match_full_draw(graph, monkeypatch):
    graph.update_subsets(
        results=_results(), subsets=[(0, 0), (2, 2)],
        colors=["red", "blue"], field="exx")
    _draw_until_layout_settles(graph)
    graph.set_current_frame(21)
    _assert_full_draw_matches(graph, monkeypatch)


def test_none_cursor_removes_old_line_and_export_never_contains_cursor(
        graph, tmp_path, monkeypatch):
    graph._plot_settings.dpi = 72
    before, after = tmp_path / "before.png", tmp_path / "after.png"
    assert graph._export_one("exx", str(before))
    graph.set_current_frame(27)
    assert graph._export_one("exx", str(after))
    assert before.read_bytes() == after.read_bytes()
    graph.set_current_frame(None)
    assert graph._cursor_line is None
    assert graph._cursor_background is None
    graph._canvas.draw()
    _assert_full_draw_matches(graph, monkeypatch)
