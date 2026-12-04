"""Regression tests for time-series graph cursor and frame selection.

Checks cursor coordinates in source-frame and time-axis modes, redraw and
swapped-axis placement, graph-click frame selection, and playback-index rounding
and clamping with the default frame offset and step.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog


def _mk_results(n=8):
    """A simple synthetic DICResult sequence (exx/eyy/exy vary linearly with time)."""
    res = []
    for t in range(n):
        exx = np.full((3, 3), 0.001 * t)
        eyy = np.full((3, 3), -0.0005 * t)
        exy = np.full((3, 3), 0.0002 * t)
        gx, gy = np.meshgrid(np.arange(3), np.arange(3))
        res.append(DICResult(np.zeros((3, 3, 2)), np.ones((3, 3)), exx, eyy, exy,
                             gx.astype(float), gy.astype(float)))
    return res


class _FakeMouseEvent:
    """Minimal stub for a matplotlib MouseEvent (used by _on_canvas_press / _event_to_abs_frame)."""

    def __init__(self, ax, xdata, ydata=0.0, button=1):
        self.inaxes = ax
        self.xdata = xdata
        self.ydata = ydata
        self.button = button


@pytest.fixture(autouse=True)
def _close_created_dialogs(monkeypatch):
    from shiboken6 import isValid
    created = []
    original = SubsetTimeSeriesDialog.__init__
    def tracked_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self)
    monkeypatch.setattr(SubsetTimeSeriesDialog, "__init__", tracked_init)
    yield
    for dialog in reversed(created):
        if isValid(dialog):
            dialog.close()
            dialog.deleteLater()


def test_cursor_frame_mode_position(app):
    """Without capture FPS, the cursor uses the source video frame number."""
    dlg = SubsetTimeSeriesDialog()
    # Offset 100 and step 2 do not change the source frame number 140 passed to set_current_frame.
    dlg.update_subset(_mk_results(), 1, 1, field="exx", fps=None,
                      frame_offset=100, frame_step=2, first_rel_idx=1)
    dlg.set_current_frame(140)
    assert dlg._cursor_line is not None
    assert dlg._cursor_line.axes is dlg._ax
    assert np.isclose(dlg._cursor_line.get_xdata()[0], 140.0)
    dlg.close()


def test_cursor_time_mode_position(app):
    """Time-axis coordinates are seconds from source frame zero: frame / FPS."""
    dlg = SubsetTimeSeriesDialog()
    dlg._plot_settings.x_axis_mode = "time"
    dlg.update_subset(_mk_results(), 1, 1, field="exx", fps=1000.0,
                      frame_offset=0, frame_step=1, first_rel_idx=1)
    dlg.set_current_frame(250)
    assert dlg._cursor_line is not None
    assert np.isclose(dlg._cursor_line.get_xdata()[0], 0.25)
    dlg.close()


def test_cursor_survives_redraw(app):
    """The cursor is regenerated even after _redraw (_ax.clear wipes all artists)."""
    dlg = SubsetTimeSeriesDialog()
    dlg.update_subset(_mk_results(), 1, 1, field="exx", fps=None)
    dlg.set_current_frame(5)
    first = dlg._cursor_line
    assert first is not None
    dlg._redraw()   # _ax.clear() -> redraw
    assert dlg._cursor_line is not None
    assert dlg._cursor_line.axes is dlg._ax
    assert np.isclose(dlg._cursor_line.get_xdata()[0], 5.0)
    dlg.close()


def test_cursor_swap_axes_uses_hline(app):
    """Swapped axes place the source-frame cursor on the vertical coordinate."""
    dlg = SubsetTimeSeriesDialog()
    dlg._plot_settings.swap_axes = True
    dlg.update_subset(_mk_results(), 1, 1, field="exx", fps=None)
    dlg.set_current_frame(4)
    assert dlg._cursor_line is not None
    assert getattr(dlg._cursor_line, "_shinari_swap") is True
    assert np.isclose(dlg._cursor_line.get_ydata()[0], 4.0)
    dlg.close()


def test_graph_click_emits_frame_selected(app):
    """A left click on the graph emits frame_selected(video absolute frame)."""
    dlg = SubsetTimeSeriesDialog()
    dlg.update_subset(_mk_results(), 1, 1, field="exx", fps=None)
    captured = []
    dlg.frame_selected.connect(lambda v: captured.append(v))
    dlg._on_canvas_press(_FakeMouseEvent(dlg._ax, xdata=3.0, button=1))
    assert captured == [3.0]
    # Clicks outside the axes are ignored
    captured.clear()
    dlg._on_canvas_press(_FakeMouseEvent(None, xdata=3.0, button=1))
    assert captured == []
    dlg.close()


def test_seek_to_abs_frame_mapping(app):
    """Default playback mapping rounds frame numbers and clamps index bounds."""
    from src.gui.app_window import MainWindow

    w = MainWindow()
    try:
        class _StubPlayback:
            def __init__(self, total):
                self._total = total
                self.index_set = None
                self._playing = False

            def total(self):
                return self._total

            def is_playing(self):
                return self._playing

            def pause(self):
                self._playing = False

            def set_index(self, idx):
                self.index_set = idx

            def index(self):
                return 0

        stub = _StubPlayback(total=10)
        w._playback = stub
        # offset=0, step=1 (default when there is no loader) -> rel = round(abs)
        w._seek_to_abs_frame(3.4)
        assert stub.index_set == 3
        w._seek_to_abs_frame(100.0)   # clamp to the upper bound
        assert stub.index_set == 9
        w._seek_to_abs_frame(-5.0)    # clamp to the lower bound
        assert stub.index_set == 0
    finally:
        w.close()
