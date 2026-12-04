"""Check the nominal virtual strain gauge (VSG) width against the engine.

The impulse cases use complete interior grids without regularization. They
check the local stencil support, not measured spatial resolution or boundary
and missing-data behavior.
"""

import numpy as np
import pytest

from src.core.dic_engine import strain_fields_from_displacement
from src.core.optimizer_postprocess import nominal_strain_gauge_width_px


@pytest.mark.parametrize("sigma", [0.0, 0.5, 1.0, 1.0625, 1.1875, 2.0])
@pytest.mark.parametrize("window", [1, 3, 5])
def test_nominal_span_matches_actual_interior_impulse_response(sigma, window):
    """The outermost nonzero derivative responses determine the stencil span."""
    field = np.zeros((101, 101), dtype=np.float32)
    field[50, 50] = 1.0
    exx, _eyy, _exy = strain_fields_from_displacement(
        field, np.zeros_like(field), 10,
        displacement_smoothing_sigma=sigma, strain_window=window)
    columns = np.flatnonzero(exx[50] != 0.0)
    measured_span = (int(columns[-1]) - int(columns[0])) * 10
    assert nominal_strain_gauge_width_px(21, 10, window, sigma) == (
        21 + measured_span)


@pytest.mark.parametrize("window,sigma,expected", [
    (1, 0.0, 41.0), (3, 0.0, 41.0), (5, 0.0, 61.0),
    (1, 1.0, 121.0), (3, 1.0, 121.0), (5, 1.0, 141.0),
])
def test_documented_nominal_widths(window, sigma, expected):
    assert nominal_strain_gauge_width_px(21, 10, window, sigma) == expected


def test_even_window_entry_rounds_up_to_odd_window():
    assert nominal_strain_gauge_width_px(21, 10, 4, 0) == 61.0
