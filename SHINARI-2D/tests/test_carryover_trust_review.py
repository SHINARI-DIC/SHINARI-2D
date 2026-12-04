"""Trust review of the combined path (progressive matching with carry-over and IC-GN).

The review is the last check of an image in the combined path. A solution that
does not continue the point's own previous solution (it hopped, or the point
returns from a failure) is kept only when at least three anchored, trusted and
continuing 8-neighbours predict it within CARRY_TRUST_CONFIRM px; otherwise it
is withdrawn. It stops grid points on a weakly textured band from hopping
between near-equal peaks of their templates.

Most tests call the review directly on a grid whose solutions are set by hand
(displacements in px, zero gradients unless stated). The last ones run the
combined path on an analytic texture: clean motion must lose no point, and the
carry-over records of the paths without the review keep their keys.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import (
    CARRY_FAILED, CARRY_FROM_PROGRESSIVE, CARRY_TRUST_CONFIRM, CARRY_TRUST_HOP, DICEngine,
)
from tests.carryover_progressive_support import (
    _carry_params, _combined_params, analytic_image, analytic_texture, analytic_truth, motion,
)

FRESH = 1          # start kind: the point's own previous solution
BORROWED = 2       # start kind: taken from a neighbour (the point had no solution)
STEP = (0.05, -0.03)


@pytest.fixture
def grid():
    """Backend with the reference grid of the combined path (8 x 8 points)."""
    engine = DICEngine(_combined_params("icgn", step=14))
    try:
        engine.set_reference_image(analytic_image(analytic_texture(202611131), motion()),
                                   (40, 40, 120, 120))
        backend = engine._backend
        rows, cols = backend._grid_shape
        assert rows >= 6 and cols >= 6
        yield backend
    finally:
        engine.close()


def _state(backend, step=STEP, znc=0.99):
    """Every point continues: own start at 0 px, solution ``step`` px from it."""
    n = len(backend._poi0)
    warp = np.zeros((n, 6))
    warp[:, :2] = step
    return {
        "init": np.zeros((n, 2)),
        "source": np.full(n, FRESH, dtype=np.int64),
        "ok": np.ones(n, dtype=bool),
        "warp": warp,
        "znc": np.full(n, znc),
        "kind": np.full(n, CARRY_FROM_PROGRESSIVE, dtype=np.int8),
        "displacements": warp[:, :2].astype(np.float32),
        "new_poi": backend._poi0.astype(np.float64) + warp[:, :2],
        "scores": np.full(n, znc),
    }


def _move(state, points, du, dv=0.0):
    for i in points:
        state["warp"][i, :2] += (du, dv)
        state["displacements"][i] += np.float32((du, dv))
        state["new_poi"][i] += (du, dv)


def _index(backend, row, col):
    return row * backend._grid_shape[1] + col


def _inner(backend):
    rows, cols = backend._grid_shape
    return _index(backend, rows // 2, cols // 2)


def _anchored(backend, value=True):
    backend._carry_anchor = np.full(len(backend._poi0), value, dtype=bool)


def _assert_withdrawn(backend, state, points):
    points = list(points)
    assert not state["ok"][points].any()
    assert (state["kind"][points] == CARRY_FAILED).all()
    assert np.isnan(state["warp"][points]).all()
    assert np.isnan(state["displacements"][points]).all()
    assert (state["znc"][points] == 0).all() and (state["scores"][points] == 0).all()
    np.testing.assert_array_equal(state["new_poi"][points], backend._poi[points])
    assert not backend._carry_anchor[points].any()


def test_continuing_solutions_are_kept_and_stay_anchored(grid):
    state = _state(grid)
    before = {key: value.copy() for key, value in state.items()}
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 0
    for key in before:
        np.testing.assert_array_equal(state[key], before[key])
    assert grid._carry_anchor.all()


def test_a_hop_that_no_anchor_confirms_is_withdrawn(grid):
    # One texture period off, as points on a weakly textured band hop.
    state = _state(grid)
    i = _inner(grid)
    _move(state, [i], 4.0)
    others = np.arange(len(state["ok"])) != i
    before = state["warp"].copy()
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 1
    _assert_withdrawn(grid, state, [i])
    np.testing.assert_array_equal(state["warp"][others], before[others])
    assert state["ok"][others].all() and grid._carry_anchor[others].all()


def test_a_step_within_the_hop_limit_is_kept(grid):
    state = _state(grid)
    i = _inner(grid)
    _move(state, [i], CARRY_TRUST_HOP - 0.1)
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 0
    assert state["ok"][i] and grid._carry_anchor[i]


def test_a_fast_motion_of_the_whole_grid_is_kept(grid):
    # Every point moves 5 px in one image: each step matches its neighbours'.
    state = _state(grid, step=(4.0, -3.0))
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 0
    assert state["ok"].all() and grid._carry_anchor.all()


def test_a_point_whose_anchors_confirm_its_value_is_kept(grid):
    # Its own start lags 4 px behind, but the new value agrees with its neighbours.
    state = _state(grid)
    i = _inner(grid)
    state["init"][i, 0] -= 4.0
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 0
    assert state["ok"][i] and grid._carry_anchor[i]


def test_the_anchors_predict_through_their_gradients(grid):
    # A stretch, u = 0.2 (x - mean x), reached gradually (this image adds 0.05 px
    # everywhere) and carried as a gradient by every solution. At the left edge
    # the neighbours lie on one side, so their values alone would place the
    # point 2.8 px off; their gradients place it exactly.
    state = _state(grid)
    x = grid._poi0[:, 0].astype(np.float64)
    state["warp"][:, 0] = 0.2 * (x - x.mean())
    state["warp"][:, 2] = 0.2
    state["init"][:, 0] = state["warp"][:, 0] - STEP[0]
    state["displacements"][:] = state["warp"][:, :2]
    state["new_poi"] = grid._poi0.astype(np.float64) + state["warp"][:, :2]
    row = grid._grid_shape[0] // 2
    i = _index(grid, row, 0)
    neighbours = [_index(grid, row + dr, dc) for dr in (-1, 0, 1) for dc in (0, 1) if dr or dc]
    assert abs(np.median(state["warp"][neighbours, 0]) - state["warp"][i, 0]) > CARRY_TRUST_CONFIRM
    state["init"][i, 0] -= 8.0           # not continuous, so its neighbours must confirm it
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 0
    assert state["ok"].all() and grid._carry_anchor[i]


def test_a_row_of_neighbours_that_hops_together_is_withdrawn(grid):
    # Three neighbouring points of the top row hop by one period together; the
    # reference step comes from the anchored points around them.
    state = _state(grid)
    row = [_index(grid, 0, col) for col in (1, 2, 3)]
    _move(state, row, 7.0)
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 3
    _assert_withdrawn(grid, state, row)
    assert state["ok"].sum() == len(state["ok"]) - 3


def test_a_low_correlation_patch_that_moves_together_is_withdrawn(grid):
    # Untrusted points neither set the reference step nor confirm one another.
    state = _state(grid)
    rows, cols = grid._grid_shape
    r0, c0 = rows // 2, cols // 2
    patch = [_index(grid, r, c) for r in (r0 - 1, r0, r0 + 1) for c in (c0 - 1, c0, c0 + 1)]
    _move(state, patch, 4.0)
    state["znc"][patch] = state["scores"][patch] = 0.80   # below the median 0.99 minus 0.1
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 9
    _assert_withdrawn(grid, state, patch)


def test_a_returning_point_is_kept_only_where_the_anchors_agree(grid):
    state = _state(grid)
    rows, cols = grid._grid_shape
    agree, disagree = _index(grid, 2, 2), _index(grid, rows - 3, cols - 3)
    state["source"][[agree, disagree]] = BORROWED
    _move(state, [disagree], 5.0)
    _anchored(grid)
    assert grid._carryover_trust_review(**state) == 1
    assert state["ok"][agree] and grid._carry_anchor[agree]
    _assert_withdrawn(grid, state, [disagree])


def test_the_first_image_uses_trusted_points_in_place_of_anchors(grid):
    # No point has a carried solution yet; the trusted points confirm one another.
    state = _state(grid)
    state["source"][:] = 0
    outlier = _inner(grid)
    _move(state, [outlier], 5.0)
    _anchored(grid, False)
    assert grid._carryover_trust_review(**state) == 1
    _assert_withdrawn(grid, state, [outlier])
    others = np.arange(len(state["ok"])) != outlier
    assert grid._carry_anchor[others].all()


def test_in_the_first_image_a_point_too_few_neighbours_can_judge_keeps_its_value(grid):
    # A corner has three neighbours; with one of them failed, two cannot judge it.
    state = _state(grid)
    state["source"][:] = 0
    rows, cols = grid._grid_shape
    corner, failed = _index(grid, rows - 1, cols - 1), _index(grid, rows - 2, cols - 2)
    state["ok"][failed] = False
    state["warp"][failed] = np.nan
    state["displacements"][failed] = np.nan
    state["znc"][failed] = state["scores"][failed] = 0.0
    state["kind"][failed] = CARRY_FAILED
    _anchored(grid, False)
    assert grid._carryover_trust_review(**state) == 0
    assert state["ok"][corner] and not grid._carry_anchor[corner]
    judged = state["ok"].copy()
    judged[corner] = False
    assert grid._carry_anchor[judged].all()


def test_clean_motion_loses_no_point_in_the_combined_path():
    texture = analytic_texture(202611132)
    motions = [motion(rotation_deg=1.0 * k, shift=(.8 * k, -.5 * k)) for k in range(1, 6)]
    engine = DICEngine(_combined_params("icgn", search=6, radii=(2, 4, 6), step=14))
    try:
        engine.set_reference_image(analytic_image(texture, motion()), (50, 50, 100, 100))
        backend = engine._backend
        points = backend._poi0.astype(np.float64)
        for k, mapping in enumerate(motions, start=1):
            result = engine.process_frame(analytic_image(texture, mapping))
            diagnostics = backend.last_carryover_diagnostics
            if k > 1:
                assert diagnostics["trust_withdrawn"] == 0
            d = result.displacements.reshape(-1, 2).astype(np.float64)
            assert np.isfinite(d).all()
            assert np.abs(d - analytic_truth(points, mapping)).max() < 0.1
    finally:
        engine.close()


@pytest.mark.parametrize("params", [_carry_params("icgn", search=3), _combined_params("parabola")],
                         ids=["carryover_icgn", "combined_peak_fit"])
def test_paths_without_the_review_keep_their_record_keys(params):
    texture = analytic_texture(202611133)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(analytic_image(texture, motion()), (50, 50, 100, 100))
        for k in (1, 2, 3):
            engine.process_frame(analytic_image(texture, motion(shift=(.6 * k, .3 * k))))
        assert engine._backend.last_carryover_diagnostics is not None
        assert "trust_withdrawn" not in engine._backend.last_carryover_diagnostics
    finally:
        engine.close()
