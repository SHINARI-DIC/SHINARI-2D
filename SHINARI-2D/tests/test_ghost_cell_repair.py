"""Test displacement-cell identification and repair on constructed result series.

A ghost cell is selected for repair when a fixed-pattern candidate overlaps
its tracked subset, correlation has a local deficit, and displacement is
an outlier under the neighborhood normalized median test (NMT) or is
non-finite. These cases use
a pooled median-absolute-deviation (MAD) scale and a dimensionless
standardized correlation-deficit threshold Z>=3.

Tests cover frame-local selection, local polynomial replacement, selected
snapshotted array preservation and unchanged unselected cells,
reference-grid consistency, rollback, and diagnostics.
Displacements and image coordinates are in pixels; strains are dimensionless.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICResult, DICParameters, strain_fields_from_displacement
from src.core.static_layer import (
    GHOST_CELL_REPAIR_DIAGNOSTICS_KEY,
    _identify_ghost_cells_per_frame,
    apply_ghost_cell_repair,
    repair_ghost_cells,
)

ROWS, COLS = 12, 16
STEP = 9
SUBSET = 17
X0, Y0 = 50, 40          # reference-grid origin (image coordinates)
H, W = 200, 260           # image size

GHOST_CELL = (2, 5)       # candidate overlap, correlation dip, displacement anomaly
LOWTEX_CELL = (7, 10)     # synthetic control: correlation dip without a candidate
RIM_CELL = (9, 3)         # synthetic control: candidate with normal correlation


def _grids():
    jj, ii = np.meshgrid(np.arange(COLS), np.arange(ROWS))
    gx = (X0 + jj * STEP).astype(np.float32)
    gy = (Y0 + ii * STEP).astype(np.float32)
    return gx, gy


def _make_result(u_field, v_field, corr, params):
    gx0, gy0 = _grids()
    disp = np.stack([u_field, v_field], axis=-1).astype(np.float32)
    exx, eyy, exy = strain_fields_from_displacement(
        u_field, v_field, STEP,
        displacement_smoothing_sigma=params.displacement_smoothing_sigma,
        strain_window=params.strain_window,
        disp_reg_lambda=params.disp_reg_lambda,
    )
    return DICResult(
        displacements=disp,
        correlation=corr.astype(np.float32),
        exx=exx.astype(np.float32), eyy=eyy.astype(np.float32), exy=exy.astype(np.float32),
        grid_x=(gx0 + u_field).astype(np.float32),
        grid_y=(gy0 + v_field).astype(np.float32),
    )


def _candidates():
    """Image-coordinate candidates overlap the upper part of the tracked subsets."""
    cand = np.zeros((H, W), bool)
    gx0, gy0 = _grids()
    for (r, c) in (GHOST_CELL, RIM_CELL):
        cx, cy = int(gx0[r, c]), int(gy0[r, c])
        cand[cy - 8:cy - 2, cx - 5:cx + 6] = True   # contamination overlapping the upper part of the subset
    return cand


def _make_dataset(params, n_frames=4):
    """Construct noisy linear displacements with selected anomalies and correlation dips."""
    gx0, gy0 = _grids()
    rng = np.random.default_rng(3)
    results = []
    for t in range(1, n_frames + 1):
        # Prescribed linear displacement field
        u = 0.5 * t + 0.002 * t * (gx0 - X0)
        v = 0.2 * t + 0.001 * t * (gy0 - Y0)
        u = u + rng.normal(0, 0.01, u.shape)   # Gaussian displacement noise with standard deviation 0.01 px
        v = v + rng.normal(0, 0.01, v.shape)
        corr = np.full((ROWS, COLS), 0.96) + rng.normal(0, 0.003, (ROWS, COLS))
        # Contaminated cell: displacement is disturbed, correlation dips
        r, c = GHOST_CELL
        u[r, c] += 0.8; v[r, c] -= 0.6
        corr[r, c] = 0.90
        # Low-texture cell: only correlation dips (no candidate)
        r, c = LOWTEX_CELL
        corr[r, c] = 0.90
        # Rim cell: has a candidate but correlation is normal
        results.append(_make_result(u.astype(np.float32), v.astype(np.float32),
                                    corr, params))
    return results


def _make_crossing_dataset(params, events=None, shifts=(0.0, 30.0, 60.0)):
    """Rigidly translate the tracked grid; ``events[t]`` plants frame-local damage."""
    events = events or {}
    results = []
    for t, shift in enumerate(shifts):
        u = np.full((ROWS, COLS), float(shift), dtype=np.float32)
        v = np.full((ROWS, COLS), 0.25 * t, dtype=np.float32)
        corr = np.full((ROWS, COLS), 0.96, dtype=np.float32)
        for cell in events.get(t, ()):
            u[cell] += 0.8
            v[cell] -= 0.6
            corr[cell] = 0.86
        results.append(_make_result(u, v, corr, params))
    return results


def _candidate_points(results, frame_cells):
    cand = np.zeros((H, W), bool)
    for frame_index, cell in frame_cells:
        result = results[frame_index]
        cx = int(np.rint(result.grid_x[cell]))
        cy = int(np.rint(result.grid_y[cell]))
        assert 0 <= cx < W and 0 <= cy < H
        cand[cy, cx] = True
    return cand


def _set_cell_displacement(result, cell, u, v):
    """Change one estimate while preserving its canonical reference-grid position."""
    old_u = float(result.u[cell])
    old_v = float(result.v[cell])
    ref_x = float(result.grid_x[cell]) - old_u
    ref_y = float(result.grid_y[cell]) - old_v
    result.displacements[cell + (0,)] = u
    result.displacements[cell + (1,)] = v
    if np.isfinite(u):
        result.grid_x[cell] = ref_x + float(u)
    else:
        result.grid_x[cell] = ref_x
    if np.isfinite(v):
        result.grid_y[cell] = ref_y + float(v)
    else:
        result.grid_y[cell] = ref_y


def _snapshot_result(result):
    snapshot = {
        name: getattr(result, name).copy()
        for name in ("displacements", "correlation", "grid_x", "grid_y",
                     "exx", "eyy", "exy")
    }
    for name in ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
        value = getattr(result, name)
        if value is not None:
            snapshot[name] = value.copy()
    return snapshot


def _assert_result_matches_snapshot(result, snapshot):
    for name, expected in snapshot.items():
        np.testing.assert_array_equal(getattr(result, name), expected)


def _identified_union(results, candidates, subset_size, **kwargs):
    """Union over frames of the per-frame masks that apply_ghost_cell_repair repairs."""
    return np.any(
        _identify_ghost_cells_per_frame(results, candidates, subset_size, **kwargs),
        axis=0,
    )


class TestIdentify:
    def test_cooccurrence_only(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_dataset(p)
        ghost = _identified_union(results, _candidates(), SUBSET, z_thresh=3.0)
        assert ghost[GHOST_CELL], "a cell satisfying all three conditions should be flagged as a ghost"
        assert not ghost[LOWTEX_CELL], "a correlation dip without a candidate must not be flagged"
        assert not ghost[RIM_CELL], "a candidate with normal correlation must not be flagged"
        assert ghost.sum() <= 3   # bound the total flagged cells in this dataset

    def test_candidate_correlation_and_displacement_conditions_are_all_required(self):
        """Check a selected cell and controls lacking each required observation."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        target = (2, 5)
        no_candidate = (7, 10)
        no_correlation_deficit = (9, 3)
        no_displacement_outlier = (5, 8)
        results = _make_crossing_dataset(
            p, shifts=(0.0, 0.0, 0.0, 0.0),
        )
        for result in results:
            for cell in (target, no_candidate, no_correlation_deficit):
                _set_cell_displacement(result, cell, 0.9, -0.7)
            result.correlation[target] = 0.84
            result.correlation[no_candidate] = 0.84
            result.correlation[no_displacement_outlier] = 0.84

        candidates = _candidate_points(
            results,
            tuple(
                (frame_index, cell)
                for frame_index in range(len(results))
                for cell in (
                    target, no_correlation_deficit, no_displacement_outlier,
                )
            ),
        )
        ghost = _identified_union(
            results, candidates, SUBSET, z_thresh=3.0,
        )

        assert ghost[target]
        assert not ghost[no_candidate]
        assert not ghost[no_correlation_deficit]
        assert not ghost[no_displacement_outlier]

    def test_overlap_uses_each_frames_tracked_detector_position(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, {1: (GHOST_CELL,)})

        at_current = _candidate_points(results, ((1, GHOST_CELL),))
        ghost = _identified_union(results, at_current, SUBSET, z_thresh=3.0)
        assert ghost[GHOST_CELL]

        # The same material cell's old reference position is 30 px away and does
        # not co-occur with its frame-1 correlation deficit.
        at_reference = np.zeros((H, W), bool)
        gx0, gy0 = _grids()
        at_reference[int(gy0[GHOST_CELL]), int(gx0[GHOST_CELL])] = True
        ghost_ref = _identified_union(
            results, at_reference, SUBSET, z_thresh=3.0,
        )
        assert not ghost_ref[GHOST_CELL]

    def test_consistent_displacement_and_nan_correlation_are_not_flagged(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, shifts=(0.0, 0.0, 0.0))
        edge = (0, 0)
        nan_cell = (1, 1)
        for result in results:
            result.correlation[edge] = 0.80
            result.correlation[nan_cell] = np.nan
            result.grid_x[edge] = 0.0
            result.grid_y[edge] = 0.0
        candidates = np.zeros((H, W), bool)
        candidates[0, 0] = True
        cx = int(np.rint(results[0].grid_x[nan_cell]))
        cy = int(np.rint(results[0].grid_y[nan_cell]))
        candidates[cy, cx] = True

        ghost = _identified_union(results, candidates, SUBSET, z_thresh=3.0)
        assert not ghost[edge]
        assert not ghost[nan_cell]

    def test_nan_displacement_is_flagged_when_nmt_returns_false(
        self, monkeypatch,
    ):
        """Flag the NaN-displacement cell when the NMT mask is forced to false."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        cell = GHOST_CELL
        results = _make_crossing_dataset(
            p, shifts=(0.0, 0.0, 0.0, 0.0),
        )
        for result in results:
            _set_cell_displacement(result, cell, np.nan, np.nan)
            result.correlation[cell] = 0.84
        candidates = _candidate_points(
            results, tuple((index, cell) for index in range(len(results))),
        )

        monkeypatch.setattr(
            "src.core.correction.detect_outliers_nmt",
            lambda u, v: np.zeros(np.asarray(u).shape, dtype=bool),
        )
        ghost = _identified_union(
            results, candidates, SUBSET, z_thresh=3.0,
        )
        assert ghost[cell]


class TestRepair:
    def test_repair_replaces_ghost_and_preserves_others(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_dataset(p)
        ghost = np.zeros((ROWS, COLS), bool)
        ghost[GHOST_CELL] = True
        r0 = results[0]
        u_before = r0.u.copy(); exx_before = r0.exx.copy()
        gx_before = r0.grid_x.copy()
        bad_values = [float(result.u[GHOST_CELL]) for result in results]
        repair_ghost_cells(results, ghost, p)
        r, c = GHOST_CELL
        # Check the repaired u against the local unselected-cell median (within 0.1 px).
        nbr = np.median(r0.u[max(0, r-2):r+3, max(0, c-2):c+3][~ghost[max(0, r-2):r+3, max(0, c-2):c+3]])
        assert abs(float(r0.u[r, c]) - float(nbr)) < 0.1
        # Check unselected u values for exact array equality.
        keep = ~ghost
        np.testing.assert_array_equal(r0.u[keep], u_before[keep])
        # Invariant grid = ref + u (ref should be identical before and after repair)
        ref_before = gx_before - u_before
        np.testing.assert_allclose(np.asarray(r0.ref_x), ref_before, atol=1e-4)
        # Check exx for exact equality in the selected far-field block.
        far = np.zeros((ROWS, COLS), bool); far[8:, 8:] = True
        np.testing.assert_array_equal(r0.exx[far], exx_before[far])
        # A supplied 2-D mask selects the same cell in every frame.
        for result, bad in zip(results, bad_values):
            assert abs(float(result.u[GHOST_CELL]) - bad) > 0.5

    def test_repair_preserves_runtime_affine_source_outside_selected_cells(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_dataset(p)
        for result in results:
            result.exx.fill(0.123)
            result.eyy.fill(0.0)
            result.exy.fill(0.0)
            result.affine_dudx = np.full_like(result.exx, 0.123)
            result.affine_dudy = np.zeros_like(result.exx)
            result.affine_dvdx = np.zeros_like(result.exx)
            result.affine_dvdy = np.zeros_like(result.exx)
            result.strain_from_affine = True
        ghost = np.zeros((ROWS, COLS), bool)
        ghost[GHOST_CELL] = True

        before = [_snapshot_result(result) for result in results]
        repair_ghost_cells(results, ghost, p)

        for result, snapshot in zip(results, before):
            assert result.strain_from_affine is True
            keep = ~ghost
            np.testing.assert_array_equal(
                result.affine_dudx[keep], snapshot["affine_dudx"][keep],
            )
            np.testing.assert_array_equal(result.exx[keep], snapshot["exx"][keep])
            assert result.u[GHOST_CELL] != snapshot["displacements"][..., 0][GHOST_CELL]

    def test_boundary_fit_excludes_an_unselected_nmt_outlier_neighbor(self):
        """A separate gross outlier must not drive a boundary extrapolation."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, shifts=(20.0,))
        result = results[0]
        target = (0, 0)
        bad_neighbor = (0, 1)
        _set_cell_displacement(result, target, -1.0, 0.0)
        _set_cell_displacement(result, bad_neighbor, -100.0, 0.0)
        ghost = np.zeros((ROWS, COLS), dtype=bool)
        ghost[target] = True

        repair_ghost_cells(results, ghost, p)

        assert abs(float(result.u[target]) - 20.0) < 1e-6
        assert float(result.u[bad_neighbor]) == -100.0

    def test_boundary_fit_excludes_a_v_only_unselected_nmt_outlier_neighbor(self):
        """NMT exclusion applies when only the vertical component is abnormal."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, shifts=(20.0,))
        result = results[0]
        target = (0, 0)
        bad_neighbor = (0, 1)
        _set_cell_displacement(result, target, 20.0, -1.0)
        _set_cell_displacement(result, bad_neighbor, 20.0, -100.0)
        ghost = np.zeros((ROWS, COLS), dtype=bool)
        ghost[target] = True

        repair_ghost_cells(results, ghost, p)

        assert abs(float(result.v[target])) < 1e-6
        assert float(result.u[target]) == 20.0
        assert float(result.v[bad_neighbor]) == -100.0

    def test_boundary_fit_excludes_an_unselected_nan_neighbor_even_without_nmt(
        self, monkeypatch,
    ):
        """Finite-neighbor filtering is explicit rather than an NMT side effect."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, shifts=(20.0,))
        result = results[0]
        target = (0, 0)
        nan_neighbor = (0, 1)
        _set_cell_displacement(result, target, -1.0, 0.0)
        _set_cell_displacement(result, nan_neighbor, np.nan, 0.0)
        ghost = np.zeros((ROWS, COLS), dtype=bool)
        ghost[target] = True
        monkeypatch.setattr(
            "src.core.correction.detect_outliers_nmt",
            lambda u, v: np.zeros(np.asarray(u).shape, dtype=bool),
        )

        repair_ghost_cells(results, ghost, p)

        assert abs(float(result.u[target]) - 20.0) < 1e-6
        assert np.isnan(result.u[nan_neighbor])
        assert float(result.v[nan_neighbor]) == 0.0

    def test_no_valid_fit_neighbors_preserves_snapshotted_arrays(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_crossing_dataset(p, shifts=(20.0,))
        before = _snapshot_result(results[0])
        ghost = np.ones((ROWS, COLS), dtype=bool)

        repair_ghost_cells(results, ghost, p)

        _assert_result_matches_snapshot(results[0], before)

    def test_second_frame_strain_failure_preserves_snapshotted_arrays(self, monkeypatch):
        """A second-frame strain failure preserves the snapshotted result arrays."""
        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        results = _make_dataset(p)
        before = [_snapshot_result(result) for result in results]
        ghost = np.zeros((ROWS, COLS), bool)
        ghost[GHOST_CELL] = True

        import src.core.dic_engine as dic_engine
        real_strain = dic_engine.strain_fields_and_jacobian_from_displacement
        calls = 0

        def fail_on_second_frame(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected second-frame strain failure")
            return real_strain(*args, **kwargs)

        monkeypatch.setattr(
            dic_engine, "strain_fields_and_jacobian_from_displacement",
            fail_on_second_frame,
        )
        with pytest.raises(RuntimeError, match="second-frame"):
            repair_ghost_cells(results, ghost, p)

        assert calls == 2
        for result, snapshot in zip(results, before):
            _assert_result_matches_snapshot(result, snapshot)

    def test_second_result_assignment_failure_rolls_back_first_result(self):
        """A result-2 assignment failure restores the snapshotted arrays in both results."""

        class AssignmentProbe:
            def __init__(self, target, *, fail_once_on_grid_x=False):
                object.__setattr__(self, "_target", target)
                object.__setattr__(self, "_fail_once_on_grid_x", fail_once_on_grid_x)
                object.__setattr__(self, "_failed", False)
                object.__setattr__(self, "assignments", [])

            def __getattr__(self, name):
                return getattr(self._target, name)

            def __setattr__(self, name, value):
                if name.startswith("_") or name == "assignments":
                    object.__setattr__(self, name, value)
                    return
                self.assignments.append(name)
                if (
                    name == "grid_x"
                    and self._fail_once_on_grid_x
                    and not self._failed
                ):
                    object.__setattr__(self, "_failed", True)
                    raise RuntimeError("injected second-result assignment failure")
                setattr(self._target, name, value)

        p = DICParameters(subset_size=SUBSET, step_size=STEP)
        raw_results = _make_dataset(p, n_frames=2)
        results = [
            AssignmentProbe(raw_results[0]),
            AssignmentProbe(raw_results[1], fail_once_on_grid_x=True),
        ]
        before = [_snapshot_result(result) for result in results]
        ghost = np.zeros((ROWS, COLS), dtype=bool)
        ghost[GHOST_CELL] = True

        with pytest.raises(RuntimeError, match="second-result assignment"):
            repair_ghost_cells(results, ghost, p)

        assert results[1]._failed is True
        # grid_x was assigned once during commit and once during rollback on result 1.
        assert results[0].assignments.count("grid_x") == 2
        for result, snapshot in zip(results, before):
            _assert_result_matches_snapshot(result, snapshot)


class TestApply:
    def _params_with_candidates(self, on=True, cand=True):
        p = DICParameters(subset_size=SUBSET, step_size=STEP,
                          preprocess_static_layer=on)
        if cand:
            p.extra["static_layer_candidates"] = _candidates()
        return p

    def test_disabled_skips_repair_and_records_status(self):
        p = self._params_with_candidates(on=False)
        results = _make_dataset(p)
        assert apply_ghost_cell_repair(results, p) is None
        assert p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]["status"] == "skipped_disabled"

    def test_missing_candidates_skips_repair_and_records_status(self):
        p = self._params_with_candidates(on=True, cand=False)
        results = _make_dataset(p)
        assert apply_ghost_cell_repair(results, p) is None
        assert p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]["status"] == "skipped_missing_candidates"

    def test_insufficient_frames_skips_repair_and_records_status(self):
        p = self._params_with_candidates()
        results = _make_dataset(p, n_frames=2)
        assert apply_ghost_cell_repair(results, p) is None
        assert p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]["status"] == "skipped_insufficient_frames"

    def test_apply_identifies_and_changes_constructed_ghost_cell(self):
        p = self._params_with_candidates()
        results = _make_dataset(p)
        for result in results:
            result.progressive_subset_size = np.full(
                (ROWS, COLS), 17, dtype=np.uint32
            )
        u_bad = float(results[0].u[GHOST_CELL])
        ghost = apply_ghost_cell_repair(results, p)
        assert ghost is not None and ghost[GHOST_CELL]
        diagnostics = p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]
        assert diagnostics["version"] == 2
        assert diagnostics["status"] == "repaired"
        assert diagnostics["repair_attempted"] is True
        assert diagnostics["repair_applied"] is True
        assert diagnostics["identified_frame_cells"] > 0
        assert diagnostics["actually_changed_frame_cells"] > 0
        u_fixed = float(results[0].u[GHOST_CELL])
        assert abs(u_fixed - u_bad) > 0.5   # the selected u changed by more than 0.5 px
        assert results[0].progressive_subset_size[GHOST_CELL] == 0
        untouched = (0, 0) if GHOST_CELL != (0, 0) else (0, 1)
        assert results[0].progressive_subset_size[untouched] == 17

    def test_apply_recovers_constructed_nan_displacement(self):
        p = DICParameters(
            subset_size=SUBSET, step_size=STEP,
            preprocess_static_layer=True,
        )
        results = _make_crossing_dataset(
            p, shifts=(0.0, 0.0, 0.0, 0.0),
        )
        for result in results:
            _set_cell_displacement(result, GHOST_CELL, np.nan, np.nan)
            result.correlation[GHOST_CELL] = 0.84
        p.extra["static_layer_candidates"] = _candidate_points(
            results,
            tuple((index, GHOST_CELL) for index in range(len(results))),
        )

        union = apply_ghost_cell_repair(results, p)

        assert union is not None and union[GHOST_CELL]
        gx0, gy0 = _grids()
        for result in results:
            assert np.isfinite(result.u[GHOST_CELL])
            assert np.isfinite(result.v[GHOST_CELL])
            np.testing.assert_allclose(result.grid_x, gx0 + result.u, atol=1e-6)
            np.testing.assert_allclose(result.grid_y, gy0 + result.v, atol=1e-6)
            expected_strain = strain_fields_from_displacement(
                result.u, result.v, STEP,
                displacement_smoothing_sigma=p.displacement_smoothing_sigma,
                strain_window=p.strain_window,
                disp_reg_lambda=p.disp_reg_lambda,
            )
            for actual, expected in zip(
                (result.exx, result.eyy, result.exy), expected_strain,
            ):
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        diagnostics = p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]
        assert diagnostics["status"] == "repaired"
        assert diagnostics["identified_frame_cells"] == len(results)
        assert diagnostics["identified_union_cells"] == 1
        assert diagnostics["actually_changed_frame_cells"] == len(results)
        assert diagnostics["repair_attempted"] is True
        assert diagnostics["repair_applied"] is True

    def test_correct_displacement_is_not_replaced_only_for_low_correlation(self):
        p = DICParameters(
            subset_size=SUBSET, step_size=STEP,
            preprocess_static_layer=True,
        )
        results = _make_crossing_dataset(
            p, shifts=(0.0, 0.0, 0.0, 0.0),
        )
        for result in results:
            result.correlation[GHOST_CELL] = 0.84
        p.extra["static_layer_candidates"] = _candidate_points(
            results,
            tuple((index, GHOST_CELL) for index in range(len(results))),
        )
        before = [_snapshot_result(result) for result in results]

        assert apply_ghost_cell_repair(results, p) is None

        assert p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]["status"] == (
            "no_intervention"
        )
        for result, snapshot in zip(results, before):
            _assert_result_matches_snapshot(result, snapshot)

    def test_identified_cells_with_no_valid_neighbors_are_reported_as_no_change(
        self, monkeypatch,
    ):
        """Attempted repair and actual changes remain distinct in diagnostics."""
        p = self._params_with_candidates()
        results = _make_dataset(p)
        before = [_snapshot_result(result) for result in results]
        all_cells = np.ones((len(results), ROWS, COLS), dtype=bool)
        monkeypatch.setattr(
            "src.core.static_layer._identify_ghost_cells_per_frame",
            lambda *_args, **_kwargs: all_cells.copy(),
        )

        union = apply_ghost_cell_repair(results, p)

        assert union is not None and np.all(union)
        diagnostics = p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]
        assert diagnostics["version"] == 2
        assert diagnostics["status"] == "identified_no_change"
        assert diagnostics["repair_attempted"] is True
        assert diagnostics["repair_applied"] is False
        assert diagnostics["identified_frame_cells"] == int(all_cells.sum())
        assert diagnostics["identified_union_cells"] == ROWS * COLS
        assert diagnostics["actually_changed_frame_cells"] == 0
        for result, snapshot in zip(results, before):
            _assert_result_matches_snapshot(result, snapshot)

    def test_one_frame_crossing_repairs_only_that_frame(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP,
                          preprocess_static_layer=True)
        results = _make_crossing_dataset(p, {1: (GHOST_CELL,)})
        p.extra["static_layer_candidates"] = _candidate_points(
            results, ((1, GHOST_CELL),),
        )
        before = [_snapshot_result(result) for result in results]
        u_bad = float(results[1].u[GHOST_CELL])

        union = apply_ghost_cell_repair(results, p)

        assert union is not None and union[GHOST_CELL]
        assert abs(float(results[1].u[GHOST_CELL]) - u_bad) > 0.5
        _assert_result_matches_snapshot(results[0], before[0])
        _assert_result_matches_snapshot(results[2], before[2])
        keep = np.ones((ROWS, COLS), bool)
        keep[GHOST_CELL] = False
        np.testing.assert_array_equal(
            results[1].u[keep], before[1]["displacements"][..., 0][keep],
        )

    def test_different_cells_in_different_frames_are_not_union_repaired(self):
        cell_a = (3, 3)
        cell_b = (8, 12)
        p = DICParameters(subset_size=SUBSET, step_size=STEP,
                          preprocess_static_layer=True)
        results = _make_crossing_dataset(
            p, {1: (cell_a,), 2: (cell_b,)},
            shifts=(0.0, 25.0, 50.0, 75.0),
        )
        p.extra["static_layer_candidates"] = _candidate_points(
            results, ((1, cell_a), (2, cell_b)),
        )
        before = [_snapshot_result(result) for result in results]

        union = apply_ghost_cell_repair(results, p)

        assert union is not None and union[cell_a] and union[cell_b]
        assert int(union.sum()) == 2
        assert results[1].u[cell_a] != before[1]["displacements"][..., 0][cell_a]
        assert results[2].u[cell_b] != before[2]["displacements"][..., 0][cell_b]
        assert results[1].u[cell_b] == before[1]["displacements"][..., 0][cell_b]
        assert results[2].u[cell_a] == before[2]["displacements"][..., 0][cell_a]
        _assert_result_matches_snapshot(results[0], before[0])
        _assert_result_matches_snapshot(results[3], before[3])

    def test_icgn_affine_repairs_only_selected_cells(self):
        p = DICParameters(subset_size=SUBSET, step_size=STEP,
                          preprocess_static_layer=True,
                          strain_source="icgn_affine")
        results = _make_crossing_dataset(p, {1: (GHOST_CELL,)})
        p.extra["static_layer_candidates"] = _candidate_points(
            results, ((1, GHOST_CELL),),
        )
        for index, result in enumerate(results):
            result.exx.fill(0.123 + index)
            result.eyy.fill(-0.234 - index)
            result.exy.fill(0.345 + index)
            result.affine_dudx = result.exx.astype(np.float64).copy()
            result.affine_dudy = np.zeros((ROWS, COLS), dtype=np.float64)
            result.affine_dvdx = np.zeros((ROWS, COLS), dtype=np.float64)
            result.affine_dvdy = result.eyy.astype(np.float64).copy()
            result.strain_from_affine = True
        before = [_snapshot_result(result) for result in results]

        ghost = apply_ghost_cell_repair(results, p)

        assert ghost is not None and ghost[GHOST_CELL]
        assert p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]["status"] == "repaired"
        for index, (result, snapshot) in enumerate(zip(results, before)):
            selected = np.zeros((ROWS, COLS), dtype=bool)
            if index == 1:
                selected[GHOST_CELL] = True
            keep = ~selected
            assert result.strain_from_affine is True
            np.testing.assert_array_equal(
                result.affine_dudx[keep], snapshot["affine_dudx"][keep],
            )
            np.testing.assert_array_equal(result.exx[keep], snapshot["exx"][keep])

    def test_internal_failure_is_distinct_from_legitimate_noop(self, monkeypatch):
        p = self._params_with_candidates()
        results = _make_dataset(p)
        before = [_snapshot_result(result) for result in results]

        def fail_repair(*_args, **_kwargs):
            raise RuntimeError("injected repair failure")

        monkeypatch.setattr("src.core.static_layer.repair_ghost_cells", fail_repair)
        assert apply_ghost_cell_repair(results, p) is None

        diagnostics = p.extra[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY]
        assert diagnostics["status"] == "failed"
        assert diagnostics["failure_reason"] == "repair_exception"
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["repair_attempted"] is True
        assert diagnostics["repair_applied"] is False
        assert diagnostics["identified_frame_cells"] > 0
        assert diagnostics["identified_union_cells"] > 0
        for result, snapshot in zip(results, before):
            _assert_result_matches_snapshot(result, snapshot)
