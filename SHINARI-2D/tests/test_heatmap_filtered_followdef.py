"""Test deformation-following overlay coordinates and temporal-filter caching.

Rendering uses synthetic DIC results. Cache checks cover clearing the worker
reference and changing the result generation.
"""
from __future__ import annotations
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from src.core.dic_engine import DICResult

# The main_window fixture (tests/conftest.py) closes the window at teardown.


def _result(u_val, gx0=60, gy0=60, step=20, rows=3, cols=3):
    """Build tracked grid coordinates and separate horizontal displacement in pixels."""
    xs = gx0 + np.arange(cols) * step
    ys = gy0 + np.arange(rows) * step
    gx, gy = np.meshgrid(xs.astype(float), ys.astype(float))
    u = np.full((rows, cols), float(u_val))
    v = np.zeros((rows, cols))
    disp = np.stack([u, v], axis=-1)
    z = np.zeros((rows, cols))
    return DICResult(displacements=disp, correlation=np.ones((rows, cols)),
                     exx=np.full((rows, cols), 0.02), eyy=z.copy(), exy=z.copy(),
                     grid_x=gx, grid_y=gy)


def test_followdef_renders_at_filtered_result_grid_coordinates(main_window):
    """Render the filtered result at its tracked grid coordinates."""
    w = main_window
    # grid_x is already the post-deformation position 100,120,140. u=40 is the
    # reference-to-current displacement (must not be added).
    raw = _result(u_val=40.0, gx0=200, gy0=80, step=20)
    w._current_result = raw
    # A synthetic filtered result keeps the tracked positions despite zero displacement.
    filtered = _result(u_val=0.0, gx0=100, gy0=80, step=20)

    display = np.zeros((240, 360, 3), dtype=np.uint8)
    norm = np.full((3, 3), 200, dtype=np.uint8)
    w._blend_overlay_deformed(display, norm, filtered, alpha=1.0)

    xs = np.where((display.sum(axis=2) > 0).any(axis=0))[0]
    assert xs.size > 0, "Nothing was drawn"
    xmin, xmax = int(xs.min()), int(xs.max())
    # The rendered horizontal extent should follow the tracked grid, 100..140 px.
    assert 95 <= xmin <= 112, f"xmin={xmin} (should be near grid_x start = 100)"
    assert 132 <= xmax <= 150, f"xmax={xmax} (should be near grid_x end = 140)"


def test_followdef_renders_passed_result_without_current_result(main_window):
    """Render the passed-in result when no current result is stored."""
    w = main_window
    w._current_result = None
    res = _result(u_val=0.0, gx0=80, gy0=70, step=20)
    display = np.zeros((240, 360, 3), dtype=np.uint8)
    norm = np.full((3, 3), 200, dtype=np.uint8)
    w._blend_overlay_deformed(display, norm, res, alpha=1.0)
    assert (display.sum(axis=2) > 0).any(), "the passed result must produce a visible heatmap"


def _grid_result(val, R=8, C=10):
    z = np.zeros((R, C))
    gx, gy = np.meshgrid(np.arange(C) * 9.0, np.arange(R) * 9.0)
    return DICResult(np.zeros((R, C, 2)), np.ones((R, C)),
                     np.full((R, C), val), z.copy(), z.copy(), gx, gy)


def test_tfilter_cache_survives_thread_clear(main_window):
    """Keep the cache valid after clearing the worker; invalidate it for new results."""
    from src.core import temporal_filter as TF

    results = [_grid_result(0.01 * t) for t in range(40)]
    w = main_window
    w._results_first_rel_idx = 1
    w._spin_fps.setValue(2000)
    w._chk_tf_hampel.setChecked(True)

    class _FakeThread:
        def __init__(self, r):
            self.results = r
            self.results_first_rel_idx = 1

    w._thread = _FakeThread(results)
    w._results = list(results)            # id(thread.results) != id(self._results)
    w._results_generation = 1
    filt = TF.apply_temporal_filter(results, w._temporal_filter_params(), fps=2000.0)
    w._tfilter_cache = filt
    w._tfilter_cache_key = w._tfilter_cache_key_now()
    assert w._tfilter_cache_valid() is True

    w._thread = None
    assert w._tfilter_cache_valid() is True, \
        "clearing the worker must keep the current result cache valid"

    w._results_generation += 1
    assert w._tfilter_cache_valid() is False
