from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

SUITE_ROOT = Path(__file__).resolve().parents[1]
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import challenge1_core as core
import run_challenge1 as runner
import score_challenge1 as scorer


def _real_official_plan_for_filename_tests() -> list[dict[str, object]]:
    catalog = core.load_source_catalog(core.CATALOG_PATH)
    sample16_count = int(core.CASE_SPECS["sample16"].expected_tiffs)
    return core.build_official_plan(catalog, [0.0] * sample16_count)


def _synthetic_grid_contract(
    image_shape: tuple[int, int],
    subset_size: int,
    step_size: int,
    product_x: np.ndarray,
    product_y: np.ndarray,
    *,
    search_range: int,
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, object]:
    xx, yy = np.meshgrid(
        np.asarray(product_x, dtype=np.float64),
        np.asarray(product_y, dtype=np.float64),
    )
    points = np.column_stack((xx.ravel(), yy.ravel()))
    return runner._planned_grid_contract(
        image_shape,
        subset_size,
        step_size,
        product_grid_shape=xx.shape,
        product_reference_points=points,
        roi=roi,
        search_range=search_range,
        method="TplMatch",
        backend_name="synthetic",
    )


def _with_official_entry(
    frame_plan: dict[str, object],
    entry: dict[str, object],
) -> dict[str, object]:
    return {
        **frame_plan,
        "planned_reference_source_frame_plan_id": frame_plan.get(
            "planned_reference_source_frame_plan_id",
            frame_plan["frame_plan_id"],
        ),
        "official_entry": {
            key: value for key, value in entry.items() if key != "local_path"
        },
    }


def _raw_integrity_fixture(
    run_dir: Path,
    *,
    record_digest: bool = True,
    observed_input_sha256: str = "a" * 64,
    input_entry_reference_policy: str = "fixed",
    analysis_reference_policy: str = "fixed",
) -> tuple[
    dict[str, object],
    dict[str, dict[str, object]],
    dict[int, dict[str, object]],
    Path,
    str,
]:
    """Create one internally consistent current-schema frame for integrity checks."""

    contract = _synthetic_grid_contract(
        (7, 7),
        3,
        2,
        np.array([1, 3, 5]),
        np.array([1, 3, 5]),
        search_range=0,
    )
    contract["support_id"] = "sample1"
    entry = {
        "job_index": 0,
        "set_name": "sample1",
        "frame_ordinal": 0,
        "member_path": "sample1/reference.tif",
        "archive_name": "Sample1.zip",
        "archive_relative_path": "challenge_1/Sample1.zip",
        "archive_sha256": "c" * 64,
        "archive_bytes": 123,
        "expected_shape": [7, 7],
        "expected_dtype": "uint8",
        "expected_pixel_sha256": "a" * 64,
        "is_reference_image": True,
        "quantitatively_scored": False,
        "reference_policy": input_entry_reference_policy,
    }
    frame_plan = _with_official_entry({
        "frame_plan_id": "frame-000",
        "job_index": 0,
        "set_name": "sample1",
        "frame_ordinal": 0,
        "member_path": "sample1/reference.tif",
        "expected_pixel_sha256": "a" * 64,
        "raw_npz": "raw/frame.npz",
        "profile_json": "profiles/frame.json",
        "frame_record_json": "frames/frame.json",
        "support_id": "sample1",
    }, entry)
    plan_sha256 = "0" * 64
    record = runner._new_execution_record(
        entry,
        {
            "reference_policy": analysis_reference_policy,
            "update_reference": analysis_reference_policy == "sequential",
            "subset_size": 3,
            "step_size": 2,
        },
        contract,
        None,
        plan_sha256,
        frame_plan,
    )
    raw_path = run_dir / str(frame_plan["raw_npz"])
    digest = runner._write_npz_new(raw_path, {"u": np.arange(9).reshape(3, 3)})
    coverage = runner._coverage_accounting(9, 9, 9)
    record.update(
        execution_status="success",
        image_identity={
            "matches_catalog": True,
            "observed_shape": [7, 7],
            "observed_dtype": "uint8",
            "analysis_shape": [7, 7],
            "observed_pixel_sha256": observed_input_sha256,
            "archive_relative_path": "challenge_1/Sample1.zip",
            "archive_sha256": "c" * 64,
            "member_path": "sample1/reference.tif",
        },
        raw_npz=str(frame_plan["raw_npz"]),
        raw_npz_sha256=digest if record_digest else None,
        profile_json=str(frame_plan["profile_json"]),
        product_reference_coordinate_sha256=contract["product_grid"][
            "reference_coordinate_sha256"
        ],
        **coverage,
        planned_subset_point_count=9,
        valid_subset_point_count=9,
        failed_subset_point_count=0,
    )
    runner._write_json_new(run_dir / str(frame_plan["frame_record_json"]), record)
    return (
        record,
        {"sample1": contract},
        {0: frame_plan},
        raw_path,
        digest,
    )


def _write_completion_gate_start(run_dir: Path) -> dict[str, object]:
    start = {
        "schema": scorer.RUN_SCHEMA,
        "run_id": "completion-gate-run",
        "evidence_stage": "development_pilot",
        "profile": "smoke",
        "settings_preset": "common",
        "campaign_plan": "challenge1_plan.json",
        "campaign_plan_schema": scorer.PLAN_SCHEMA,
        "campaign_plan_sha256": "0" * 64,
        "code_files": [],
        "input_contract": {"official_inputs": "frozen-at-start"},
        "complete_official_plan": [],
    }
    runner._write_json_new(run_dir / "run_manifest_start.json", start)
    return start


def _write_completion_gate_final(
    run_dir: Path,
    start: dict[str, object],
    *,
    input_contract_at_completion: dict[str, object] | None = None,
    stable_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    final = {
        **{key: value for key, value in start.items() if key != "complete_official_plan"},
        "completed_utc": "2026-08-24T00:00:00+00:00",
        "elapsed_wall_seconds": 1.0,
        "git_at_completion": {},
        "code_files_at_completion": [],
        "code_unchanged_during_run": True,
        "code_files_changed_during_run": [],
        "input_contract_at_completion": (
            dict(start["input_contract"])
            if input_contract_at_completion is None
            else input_contract_at_completion
        ),
        "input_contract_unchanged_during_run": True,
        "completion": {
            "campaign_plan_sha256": start["campaign_plan_sha256"],
            "scoring_completed": True,
            "score_summary": "score_summary.json",
            "publication_final_integrity_valid": None,
        },
    }
    if stable_overrides:
        final.update(stable_overrides)
    runner._write_json_new(run_dir / "run_manifest.json", final)
    return final




def test_sample14_truth_parser_keeps_grid_and_imputes_isolated_missing_cell() -> None:
    rows = [["metadata"], ["X", "L1 u", "L1 exx", "L3 u", "L3 exx", "L5 u", "L5 exx"]]
    for index in range(101):
        x = 5.0 * index
        rows.append(
            [
                x,
                math.sin(x),
                0.001 * x,
                math.cos(x),
                None if index == 40 else 0.002 * x,
                0.1 * math.sin(x),
                0.003 * x,
            ]
        )
    truth = core.parse_sample14_truth_rows(rows)
    assert truth["L3"]["x_px"].shape == (101,)
    assert int(truth["L3"]["imputed_exx_count"]) == 1
    assert truth["L3"]["exx"][40] == 0.002 * 200.0


def test_sample16_stage_truth_parser_reads_exactly_eleven_positions() -> None:
    rows = [
        ["This is the commanded stage position"],
        ["Stage Position (pixels)", "Your Avg. u (pixels)", "Bias Error (pixels)"],
        *[[0.1 * index, None, None] for index in range(11)],
    ]
    values = core.parse_sample16_stage_rows(rows)
    np.testing.assert_allclose(values, np.arange(11) * 0.1)


def test_case_specific_image_coordinate_signs_are_not_applied_globally() -> None:
    assert core._uniform_truth("sample1", "trxy_s2_20.tif") == (1.0, -1.0)
    assert core._uniform_truth("sample2", "trs2_b8_20.tif") == (1.0, -1.0)
    assert core._uniform_truth("sample3", "Sample3-002 X0.20 Y0.20 N2 C0 R0.tif") == (
        0.2,
        0.2,
    )


def test_rescore_rebuilds_sample16_negative_u_and_sample11b_truth() -> None:
    # A nonzero initial stage position prevents this regression from passing
    # if the implementation incorrectly uses -stage_i instead of
    # -(stage_i-stage_0).
    truths = {"sample16_stage_px": 2.5 + np.arange(11, dtype=float) * 0.1}
    sample16 = core.corrected_scoring_metadata(
        {
            "set_name": "sample16",
            "member_path": "Sample16/50pix-test1-0050_0-Dec-Avg 00050.tif",
            "frame_ordinal": 10,
            "is_reference_image": False,
            "truth_u_px": 1.0,
            "truth_v_px": 0.0,
            "scientific_role": "known_uniform_translation",
            "quantitatively_scored": True,
        },
        truths,
    )
    assert sample16["truth_u_px"] == pytest.approx(-1.0)
    assert sample16["truth_v_px"] == 0.0
    sample11b = core.corrected_scoring_metadata(
        {
            "set_name": "sample11b",
            "member_path": "Sample11b/Sample 11b Tri-0.5.tif",
            "frame_ordinal": 4,
            "is_reference_image": False,
            "scientific_role": "truth_unavailable_profile_diagnostic",
            "quantitatively_scored": False,
        },
        truths,
    )
    assert sample11b["quantitatively_scored"] is True
    assert sample11b["truth_triangle_amplitude_px"] == 0.5
    assert sample11b["truth_strain_plateau_abs"] == pytest.approx(0.5 / 256.0)


def test_sample16_truth_is_relative_to_the_nonzero_reference_stage() -> None:
    stages = np.array([2.5, 2.75, 3.0], dtype=np.float64)
    metadata = core._frame_truth_metadata(
        core.CASE_SPECS["sample16"],
        "Sample16/50pix-test1-0010_0-Dec-Avg 00010.tif",
        2,
        stages,
    )
    assert metadata["truth_u_px"] == pytest.approx(-0.5)
    assert metadata["truth_v_px"] == 0.0


def test_failure_remains_in_official_rmse_denominator() -> None:
    metrics = core.error_metrics(np.array([2.0, np.nan]), 0.0)
    assert metrics["planned_point_count"] == 2
    assert metrics["valid_point_count"] == 1
    assert metrics["failed_point_count"] == 1
    assert metrics["valid_fraction"] == 0.5
    assert metrics["rmse_valid_points"] == 2.0
    assert metrics["rmse_official_planned_denominator"] == math.sqrt(2.0)


def test_sample14_official_region_has_exactly_39000_planned_points() -> None:
    x_values = np.arange(50.0, 2000.0, 5.0)
    y_values = np.arange(50.0, 550.0, 5.0)
    ref_x, ref_y = np.meshgrid(x_values, y_values)
    zeros = np.zeros_like(ref_x)
    raw = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "u": zeros,
        "v": zeros,
        "correlation": np.ones_like(ref_x),
        "exx": zeros,
        "eyy": zeros,
        "exy": zeros,
    }
    truth = {"x_px": x_values, "u_px": np.zeros_like(x_values), "exx": np.zeros_like(x_values)}
    scored = core.score_sample14(raw, {"truth_level": "L5"}, truth)
    assert scored["displacement_u"]["planned_point_count"] == 39000
    assert scored["strain_exx"]["planned_point_count"] == 39000
    assert scored["official_region_px"] == {"x": [50, 1995], "y": [50, 545]}






def test_sample11b_perfect_triangle_recovers_displacement_and_strain_truth() -> None:
    x, y = np.meshgrid(np.arange(20.0, 501.0, 20.0), np.arange(20.0, 501.0, 20.0))
    amplitude = 0.5
    u = amplitude * np.clip(1.0 - np.abs(x - 256.0) / 256.0, 0.0, 1.0)
    exx = np.where(x < 256.0, amplitude / 256.0, -amplitude / 256.0)
    raw = {
        "ref_x": x,
        "ref_y": y,
        "u": u,
        "v": np.zeros_like(x),
        "exx": exx,
        "eyy": np.zeros_like(x),
        "exy": np.zeros_like(x),
        "correlation": np.ones_like(x),
    }
    scored = core.score_sample11b_triangle(
        raw,
        {
            "truth_triangle_amplitude_px": amplitude,
            "truth_triangle_center_x_px": 256.0,
            "truth_triangle_half_width_px": 256.0,
            "truth_strain_plateau_abs": amplitude / 256.0,
        },
    )
    assert scored["displacement_u"]["rmse_official_planned_denominator"] == 0.0
    assert scored["strain_exx_step_including_filter_rolloff"][
        "rmse_official_planned_denominator"
    ] == 0.0


def test_sample16_primary_mean_and_boundary_gross_errors_remain_visible() -> None:
    x, y = np.meshgrid(np.array([20.0, 25.0, 30.0]), np.array([20.0, 25.0]))
    u = np.full_like(x, -1.0)
    u[0, 0] = -0.5
    raw = {
        "ref_x": x,
        "ref_y": y,
        "u": u,
        "v": np.zeros_like(x),
        "exx": np.zeros_like(x),
        "eyy": np.zeros_like(x),
        "exy": np.zeros_like(x),
        "correlation": np.ones_like(x),
    }
    scored = core.score_sample16(
        raw,
        {"truth_u_px": -1.0, "truth_v_px": 0.0, "expected_shape": [60, 60]},
        subset_size=41,
    )
    assert scored["primary_mean_horizontal_u"]["measured_mean_u_px"] == pytest.approx(
        -5.5 / 6.0
    )
    assert scored["all_output_pointwise_diagnostic"]["gross_error_count"] == 1
    assert scored["commanded_support_boundary_diagnostic"][
        "planned_boundary_at_risk_count"
    ] == 2


def test_sample16_primary_u_does_not_depend_on_vertical_diagnostic_validity() -> None:
    raw = {
        "ref_x": np.array([[20.0, 25.0]]),
        "ref_y": np.array([[20.0, 20.0]]),
        "u": np.array([[-1.0, -0.8]]),
        "v": np.array([[0.0, np.nan]]),
        "exx": np.zeros((1, 2)),
        "eyy": np.zeros((1, 2)),
        "exy": np.zeros((1, 2)),
        "correlation": np.ones((1, 2)),
    }
    diagnostics = core._base_diagnostics(raw)
    assert diagnostics["valid_point_count"] == 1
    scored = core.score_sample16(
        raw,
        {"truth_u_px": -1.0, "truth_v_px": 0.0, "expected_shape": [60, 60]},
        subset_size=41,
    )
    assert scored["primary_mean_horizontal_u"]["valid_point_count"] == 2
    assert scored["primary_mean_horizontal_u"]["measured_mean_u_px"] == pytest.approx(-0.9)
    assert scored["vertical_zero_motion_diagnostic"]["valid_point_count"] == 1


def test_condition_fit_preset_uses_configured_set_overrides() -> None:
    protocol = core.load_json(core.PROTOCOL_PATH)
    _, settings = runner._settings_by_set(
        protocol,
        "official_condition_fit_v1",
        {"sample8", "sample10", "sample12", "sample13", "sample17"},
        "full",
        0,
    )
    assert settings["sample8"]["search_range"] == 70
    assert settings["sample8"]["step_size"] == 20
    assert settings["sample8"]["reference_policy"] == "fixed"
    assert settings["sample10"]["search_range"] == 40
    assert settings["sample10"]["step_size"] == 20
    assert settings["sample12"]["reference_policy"] == "fixed"
    assert settings["sample13"]["reference_policy"] == "sequential"
    assert settings["sample17"]["reference_policy"] == "fixed"
    _, shape_settings = runner._settings_by_set(
        protocol,
        "official_condition_fit_v1",
        {"sample3b", "sample11b"},
        "pilot",
        0,
    )
    assert shape_settings["sample3b"]["step_size"] == 5
    assert shape_settings["sample11b"]["step_size"] == 5


def test_original_presets_record_the_default_first_order_shape_function() -> None:
    """Keep the originally published settings available for reproduction."""
    from src.core.dic_engine import DICParameters

    protocol = core.load_json(core.PROTOCOL_PATH)
    for preset_name in ("common", "official_condition_fit_v1"):
        for profile in runner.PROFILES:
            _, settings_by_set = runner._settings_by_set(
                protocol, preset_name, set(core.CASE_SPECS), profile, 0
            )
            assert {row["icgn_shape"] for row in settings_by_set.values()} == {"affine"}
    settings = runner._settings("full", 0)
    explicit = DICParameters(**settings)
    implicit = DICParameters(
        **{key: value for key, value in settings.items() if key != "icgn_shape"}
    )
    assert explicit.icgn_shape == "affine"
    assert explicit == implicit


def test_runner_records_the_options_it_leaves_at_the_product_defaults() -> None:
    from src.core.dic_engine import DICParameters, params_strain_measure
    from src.core.progressive_dic import progressive_subset_config_from_params

    settings = runner._settings("full", 0)
    stated = ("fixed_reference_carryover", "global_motion_comp", "adaptive_reference")
    assert all(settings[key] is False for key in stated)
    implicit = DICParameters(
        **{key: value for key, value in settings.items() if key not in stated}
    )
    assert DICParameters(**settings) == implicit

    protocol = core.load_json(core.PROTOCOL_PATH)
    for preset_name in protocol["analysis_presets"]:
        _, settings_by_set = runner._settings_by_set(
            protocol, preset_name, set(core.CASE_SPECS), "full", 0
        )
        for row in settings_by_set.values():
            params = DICParameters(
                **{key: row[key] for key in settings},
                update_reference=row["update_reference"],
                extra={"strain_measure": row["strain_measure"]},
            )
            assert row["strain_measure"] == "engineering"
            assert params_strain_measure(params) == params_strain_measure(implicit)
            assert row["progressive_subset"] is False
            assert not progressive_subset_config_from_params(params).enabled
            assert row["nmt_enabled"] is False


def test_precision_preset_keeps_official_full_field_centers_and_other_sets() -> None:
    from src.core.dic_engine import DICParameters

    protocol = core.load_json(core.PROTOCOL_PATH)
    cases = set(core.CASE_SPECS)
    _, common = runner._settings_by_set(protocol, "common", cases, "full", 1)
    _, selected = runner._settings_by_set(protocol, "precision_full_field_v1", cases, "full", 1)
    for case in cases - {"sample14", "sample15"}:
        assert selected[case] == common[case]
    for case, subset, window, regularization, shape, last_center in (
        ("sample14", 87, 3, 5.0, (589, 2049), (1995, 545)),
        ("sample15", 35, 3, 0.2, (1000, 2000), (1925, 940)),
    ):
        settings = selected[case]
        params = DICParameters(**{k: settings[k] for k in runner._settings("full", 1)})
        assert (params.icgn_shape, params.subset_size, params.step_size) == ("quadratic", subset, 5)
        assert (params.strain_source, params.strain_window, params.disp_reg_lambda) == (
            "grid", window, regularization
        )
        assert settings["reference_policy"] == "fixed"
        offset = settings.get("roi_offset_px", 0)
        assert offset == (2 if case == "sample14" else 3)
        assert params.search_range == (20 if case == "sample14" else 12)
        for length, last in zip(reversed(shape), last_center):
            centers = range(offset + subset // 2, length - subset // 2, params.step_size)
            assert 50 in centers
            assert last in centers


def test_partial_selection_uses_effective_preset_reference_policy() -> None:
    full_plan = [
        {
            "job_index": index,
            "set_name": set_name,
            "frame_ordinal": ordinal,
        }
        for index, (set_name, ordinal) in enumerate(
            (
                ("sample8", 0),
                ("sample8", 1),
                ("sample8", 2),
                ("sample1", 0),
                ("sample1", 1),
                ("sample1", 2),
            )
        )
    ]

    # The validation suite's general Sample8 setting is sequential, but the
    # configured condition-fit preset uses a fixed reference. Partial smoke
    # selection is therefore allowed under the effective analysis setting.
    selected = runner._select_plan(
        full_plan,
        {"sample8"},
        2,
        {"sample8": "fixed"},
    )
    assert len(selected) == 2

    # Conversely, an effective sequential override must prevent partial
    # selection even when the validation suite's general setting is fixed.
    with pytest.raises(ValueError, match="sample1 is sequential"):
        runner._select_plan(
            full_plan,
            {"sample1"},
            2,
            {"sample1": "sequential"},
        )


def test_frame_plan_freezes_fixed_and_sequential_reference_sources() -> None:
    def entries(set_name: str, start_job: int) -> list[dict[str, object]]:
        return [
            {
                "job_index": start_job + ordinal,
                "set_name": set_name,
                "frame_ordinal": ordinal,
                "member_path": f"{set_name}/frame-{ordinal}.tif",
                "expected_pixel_sha256": f"{start_job + ordinal:064x}",
                "expected_shape": [7, 7],
                "expected_dtype": "uint8",
                "is_reference_image": ordinal == 0,
            }
            for ordinal in range(3)
        ]

    frames = runner._freeze_frame_plans(
        [*entries("sample1", 0), *entries("sample13", 10)],
        {
            "sample1": {"reference_policy": "fixed"},
            "sample13": {"reference_policy": "sequential"},
        },
    )
    by_set = {
        set_name: [
            frame
            for frame in frames
            if frame["set_name"] == set_name
        ]
        for set_name in ("sample1", "sample13")
    }
    assert [
        frame["planned_reference_source_frame_plan_id"]
        for frame in by_set["sample1"]
    ] == ["frame-000", "frame-000", "frame-000"]
    assert [
        frame["planned_reference_source_frame_plan_id"]
        for frame in by_set["sample13"]
    ] == ["frame-010", "frame-010", "frame-011"]


@pytest.mark.parametrize(
    ("image_shape", "subset_size", "step_size", "roi"),
    [
        ((73, 91), 41, 7, None),
        ((73, 91), 40, 7, (5, 8, 70, 50)),
        ((512, 512), 41, 20, None),
    ],
)
def test_dynamic_backend_probe_matches_actual_product_grid(
    image_shape: tuple[int, int],
    subset_size: int,
    step_size: int,
    roi: tuple[int, int, int, int] | None,
) -> None:
    """Compare the probe with the current engine for the parameterized grids."""

    from src.core.dic_engine import DICEngine, DICParameters

    params = DICParameters(
        method="TplMatch",
        subset_size=subset_size,
        step_size=step_size,
        search_range=15,
        use_gpu=False,
        n_workers=1,
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(np.zeros(image_shape, dtype=np.uint8), roi=roi)
        contract = runner._contract_from_engine(
            engine,
            image_shape=image_shape,
            subset_size=subset_size,
            step_size=step_size,
            search_range=15,
            method="TplMatch",
            roi=roi,
        )
        assert list(engine._backend._grid_shape) == contract["product_grid_shape"]
        assert int(engine._backend._poi0.shape[0]) == contract[
            "product_subset_point_count"
        ]
        assert contract["product_subset_point_count"] == contract[
            "nominal_requested_subset_point_count"
        ]
        assert contract["image_edge_preexcluded_subset_point_count"] == 0
        start_x, start_y = contract["product_grid"]["start_xy"]
        stop_x, stop_y = contract["product_grid"]["stop_exclusive_xy"]
        expected_x = np.arange(start_x, stop_x, step_size)
        expected_y = np.arange(start_y, stop_y, step_size)
        expected_xx, expected_yy = np.meshgrid(expected_x, expected_y)
        expected_poi = np.column_stack(
            (expected_xx.ravel(), expected_yy.ravel())
        )
        np.testing.assert_array_equal(engine._backend._poi0, expected_poi)
        assert params.subset_size == contract["effective_subset_size"]
    finally:
        engine.close()


def test_search_zero_makes_nominal_and_product_grids_identical() -> None:
    contract = _synthetic_grid_contract(
        (80, 90),
        17,
        10,
        np.arange(8, 82, 10),
        np.arange(8, 72, 10),
        search_range=0,
    )
    assert contract["nominal_requested_subset_point_count"] == 56
    assert contract["product_subset_point_count"] == 56
    assert contract["image_edge_preexcluded_subset_point_count"] == 0
    assert contract["common_coordinate_subset_point_count"] == 56
    assert contract["grid_phase_delta_xy"] == [0, 0]
    assert contract["grid_phase_modulo_step_xy"] == [0, 0]
    assert contract["coordinate_relation"] == "identical"
    assert contract["same_subset_coordinates"] is True


def test_image_edge_exclusion_remains_in_nominal_requested_denominator() -> None:
    """Synthetic reduced-grid coverage counts absent edge points as unavailable."""

    contract = _synthetic_grid_contract(
        (80, 90),
        17,
        10,
        np.arange(20, 70, 10),
        np.arange(20, 60, 10),
        search_range=12,
    )
    coverage = runner._coverage_accounting(
        contract["nominal_requested_subset_point_count"],
        contract["product_subset_point_count"],
        contract["product_subset_point_count"],
    )
    assert contract["nominal_requested_subset_point_count"] == 56
    assert contract["product_subset_point_count"] == 20
    assert coverage["image_edge_preexcluded_subset_point_count"] == 36
    assert coverage["product_invalid_subset_point_count"] == 0
    assert coverage["finite_subset_point_count"] == 20
    assert coverage["unavailable_subset_point_count"] == 36
    assert coverage["requested_range_finite_density"] == pytest.approx(20 / 56)
    assert coverage["geometric_retention_ratio"] == pytest.approx(20 / 56)
    assert coverage["product_grid_success_ratio"] == pytest.approx(1.0)
    assert contract["common_coordinate_subset_point_count"] == 0
    assert contract["grid_phase_delta_xy"] == [12, 12]
    assert contract["grid_phase_modulo_step_xy"] == [2, 2]
    assert contract["coordinate_relation"] == "different_grid_phase"
    assert contract["same_subset_coordinates"] is False


def test_full_grid_edge_nan_policy_counts_edges_as_product_invalid() -> None:
    """Current full-grid policy keeps edge NaNs in the product denominator."""

    contract = _synthetic_grid_contract(
        (80, 90),
        17,
        10,
        np.arange(8, 82, 10),
        np.arange(8, 72, 10),
        search_range=12,
    )
    coverage = runner._coverage_accounting(
        contract["nominal_requested_subset_point_count"],
        contract["product_subset_point_count"],
        finite_count=42,
    )
    assert coverage["nominal_requested_subset_point_count"] == 56
    assert coverage["product_subset_point_count"] == 56
    assert coverage["image_edge_preexcluded_subset_point_count"] == 0
    assert coverage["product_invalid_subset_point_count"] == 14
    assert coverage["finite_subset_point_count"] == 42
    assert coverage["unavailable_subset_point_count"] == 14
    assert coverage["requested_range_finite_density"] == pytest.approx(0.75)
    assert coverage["geometric_retention_ratio"] == 1.0
    assert coverage["product_grid_success_ratio"] == pytest.approx(0.75)


def test_raw_integrity_uses_product_grid_count_not_nominal_request() -> None:
    contract = _synthetic_grid_contract(
        (80, 90),
        17,
        10,
        np.arange(20, 70, 10),
        np.arange(20, 60, 10),
        search_range=12,
    )
    entry = {
        "job_index": 0,
        "set_name": "sample1",
        "frame_ordinal": 0,
        "member_path": "sample1/reference.tif",
        "expected_pixel_sha256": "a" * 64,
        "is_reference_image": True,
        "quantitatively_scored": False,
    }
    frame_plan = _with_official_entry(
        {
            "frame_plan_id": "frame-000",
            "job_index": 0,
            "set_name": "sample1",
            "frame_ordinal": 0,
            "member_path": "sample1/reference.tif",
            "expected_pixel_sha256": "a" * 64,
            "raw_npz": "raw/frame.npz",
            "profile_json": "profiles/frame.json",
            "frame_record_json": "frames/frame.json",
            "support_id": "sample1",
        },
        entry,
    )
    record = runner._new_execution_record(
        entry,
        {"reference_policy": "fixed", "subset_size": 17, "step_size": 10},
        contract,
        None,
        "0" * 64,
        frame_plan,
    )
    product = contract["product_subset_point_count"]
    nominal = contract["nominal_requested_subset_point_count"]
    coverage = runner._coverage_accounting(nominal, product, product)
    record.update(
        execution_status="success",
        **coverage,
        planned_subset_point_count=nominal,
        valid_subset_point_count=product,
        failed_subset_point_count=nominal - product,
        product_reference_coordinate_sha256=contract["product_grid"][
            "reference_coordinate_sha256"
        ],
    )
    product_x = np.asarray(contract["product_grid"]["x_coordinates_px"], float)
    product_y = np.asarray(contract["product_grid"]["y_coordinates_px"], float)
    ref_x, ref_y = np.meshgrid(product_x, product_y)
    raw = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "u": np.zeros(tuple(contract["product_grid_shape"]), dtype=float),
        "v": np.zeros(tuple(contract["product_grid_shape"]), dtype=float),
    }
    checked = scorer._validated_frame_coverage(record, raw, contract)
    assert checked["product_subset_point_count"] == product
    assert checked["nominal_requested_subset_point_count"] == nominal
    assert checked["requested_range_finite_density"] == pytest.approx(product / nominal)

    nominal_shaped_raw = {
        "ref_x": np.zeros(tuple(contract["nominal_requested_grid_shape"]), dtype=float),
        "ref_y": np.zeros(tuple(contract["nominal_requested_grid_shape"]), dtype=float),
        "u": np.zeros(tuple(contract["nominal_requested_grid_shape"]), dtype=float),
        "v": np.zeros(tuple(contract["nominal_requested_grid_shape"]), dtype=float),
    }
    with pytest.raises(ValueError, match="raw u/v shape"):
        scorer._validated_frame_coverage(record, nominal_shaped_raw, contract)


def test_raw_coordinates_cannot_be_reinterpreted_against_another_product_grid() -> None:
    contract = _synthetic_grid_contract(
        (80, 90),
        17,
        10,
        np.arange(8, 82, 10),
        np.arange(8, 72, 10),
        search_range=12,
    )
    entry = {
        "job_index": 0,
        "set_name": "sample1",
        "frame_ordinal": 0,
        "member_path": "sample1/reference.tif",
        "expected_pixel_sha256": "a" * 64,
        "is_reference_image": True,
        "quantitatively_scored": False,
    }
    frame_plan = _with_official_entry(
        {
            "frame_plan_id": "frame-000",
            "job_index": 0,
            "set_name": "sample1",
            "frame_ordinal": 0,
            "member_path": "sample1/reference.tif",
            "expected_pixel_sha256": "a" * 64,
            "raw_npz": "raw/frame.npz",
            "profile_json": "profiles/frame.json",
            "frame_record_json": "frames/frame.json",
            "support_id": "sample1",
        },
        entry,
    )
    record = runner._new_execution_record(
        entry,
        {"reference_policy": "fixed", "subset_size": 17, "step_size": 10},
        contract,
        None,
        "0" * 64,
        frame_plan,
    )
    product_x = np.asarray(contract["product_grid"]["x_coordinates_px"], float)
    product_y = np.asarray(contract["product_grid"]["y_coordinates_px"], float)
    ref_x, ref_y = np.meshgrid(product_x, product_y)
    raw = {
        "ref_x": ref_x.copy(),
        "ref_y": ref_y,
        "u": np.zeros(ref_x.shape),
        "v": np.zeros(ref_x.shape),
    }
    coverage = runner._coverage_accounting(ref_x.size, ref_x.size, ref_x.size)
    record.update(
        execution_status="success",
        product_reference_coordinate_sha256=contract["product_grid"][
            "reference_coordinate_sha256"
        ],
        **coverage,
        planned_subset_point_count=ref_x.size,
        valid_subset_point_count=ref_x.size,
        failed_subset_point_count=0,
    )
    raw["ref_x"][0, 0] += 1.0
    with pytest.raises(ValueError, match="coordinate hash differs"):
        scorer._validated_frame_coverage(record, raw, contract)


@pytest.mark.parametrize("reference_policy", ["fixed", "sequential"])
def test_set_initialization_failure_records_every_planned_frame_and_point(
    reference_policy: str,
) -> None:
    entries = [
        {
            "job_index": index,
            "set_name": "sample8",
            "frame_ordinal": index,
            "member_path": f"sample8/frame-{index}.tif",
            "expected_pixel_sha256": f"{index:064x}",
            "is_reference_image": index == 0,
            "quantitatively_scored": index > 0,
        }
        for index in range(4)
    ]
    contract = _synthetic_grid_contract(
        (512, 512),
        41,
        20,
        np.arange(20, 492, 20),
        np.arange(20, 492, 20),
        search_range=20,
    )
    frame_plans = {
        index: _with_official_entry(
            {
                "frame_plan_id": f"frame-{index:03d}",
                "job_index": index,
                "set_name": "sample8",
                "frame_ordinal": index,
                "member_path": f"sample8/frame-{index}.tif",
                "expected_pixel_sha256": f"{index:064x}",
                "raw_npz": f"raw/frame-{index}.npz",
                "profile_json": f"profiles/frame-{index}.json",
                "frame_record_json": f"frames/frame-{index}.json",
                "support_id": "sample8",
            },
            entries[index],
        )
        for index in range(4)
    }
    records = runner._failed_set_initialization_records(
        entries,
        {
            "reference_policy": reference_policy,
            "update_reference": reference_policy == "sequential",
            "subset_size": 41,
            "step_size": 20,
        },
        contract,
        None,
        {
            "execution_failure_scope": "entire_set_initialization",
            "execution_failure_stage": "set_reference",
            "error_type": "RuntimeError",
            "error_message": "synthetic startup failure",
            "traceback": "synthetic shared initialization traceback",
            "group_initialization_wall_seconds": 0.25,
        },
        "0" * 64,
        frame_plans,
    )
    assert len(records) == len(entries)
    assert all(record["execution_status"] == "failed" for record in records)
    assert all(record["valid_subset_point_count"] == 0 for record in records)
    assert all(record["finite_subset_point_count"] == 0 for record in records)
    assert all(
        record["product_invalid_subset_point_count"]
        == contract["product_subset_point_count"]
        for record in records
    )
    assert all(
        record["image_edge_preexcluded_subset_point_count"]
        == contract["image_edge_preexcluded_subset_point_count"]
        for record in records
    )
    assert all(
        record["unavailable_subset_point_count"]
        == contract["nominal_requested_subset_point_count"]
        for record in records
    )
    assert all(record["requested_range_finite_density"] == 0.0 for record in records)
    assert all(record["product_grid_success_ratio"] == 0.0 for record in records)
    assert all(
        record["failed_subset_point_count"]
        == record["planned_subset_point_count"]
        == contract["nominal_requested_subset_point_count"]
        for record in records
    )
    assert all(record["raw_npz"] is None for record in records)
    initialization = scorer._verify_set_initialization_failure_contract(
        records
    )
    assert initialization["set_count_with_initialization_failure"] == 1
    if reference_policy == "sequential":
        history = scorer._verify_sequential_reference_history(
            records,
            {"sample8": {"reference_policy": "sequential"}},
        )
        assert history["sequential_set_count"] == 1
        assert history["set_count_with_reference_history_break"] == 1

    impossible = json.loads(json.dumps(records))
    impossible[0]["execution_status"] = "success"
    with pytest.raises(ValueError, match="must cover every planned frame"):
        scorer._verify_set_initialization_failure_contract(
            impossible
        )

    inconsistent = json.loads(json.dumps(records))
    inconsistent[-1]["error_message"] = "different initialization failure"
    with pytest.raises(ValueError, match="one identical failure record"):
        scorer._verify_set_initialization_failure_contract(
            inconsistent
        )


@pytest.mark.parametrize(
    "failure_stage",
    [
        "engine_initialization",
        "set_reference",
        "process_frame_or_output_capture",
        "fixed_process_frame_or_output_capture",
    ],
)
def test_runner_preserves_set_failures_and_continues_to_next_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    plan: list[dict[str, object]] = []
    for job_index, (set_name, ordinal) in enumerate(
        (("sample1", 0), ("sample1", 1), ("sample2", 0), ("sample2", 1))
    ):
        member_name = (
            f"trxy_s2_{ordinal:02d}.tif"
            if set_name == "sample1"
            else f"trs2_b8_{ordinal:02d}.tif"
        )
        plan.append(
            {
                "job_index": job_index,
                "set_name": set_name,
                "set_kind": "uniform",
                "reference_policy": "fixed",
                "frame_ordinal": ordinal,
                "member_path": f"{set_name}/{member_name}",
                "archive_name": f"{set_name}.zip",
                "archive_relative_path": f"challenge_1/{set_name}.zip",
                "archive_sha256": "b" * 64,
                "archive_bytes": 123,
                "expected_shape": [101, 101],
                "expected_dtype": "uint8",
                "expected_pixel_sha256": "a" * 64,
                "is_reference_image": ordinal == 0,
                "scientific_role": (
                    "reference_self_check"
                    if ordinal == 0
                    else "known_uniform_translation"
                ),
                "quantitatively_scored": ordinal == 1,
                "truth_u_px": 0.0,
                "truth_v_px": 0.0,
            }
        )

    sequential_process_failure = failure_stage == "process_frame_or_output_capture"
    fixed_process_failure = (
        failure_stage == "fixed_process_frame_or_output_capture"
    )
    set_overrides = (
        {"sample1": {"reference_policy": "sequential"}}
        if sequential_process_failure
        else {}
    )
    protocol = {
        "analysis_presets": {"common": {"set_overrides": set_overrides}},
        "published_participant_bands": {
            "source": {},
            "sample14_l5": {},
            "sample15_k250": {},
        },
    }
    original_load_json = core.load_json

    def fake_load_json(path: Path) -> dict[str, object]:
        if Path(path) == core.PROTOCOL_PATH:
            return protocol
        if Path(path) == core.CATALOG_PATH:
            return {}
        return original_load_json(Path(path))

    truth_identity = {
        "planned_truth_assets": 4,
        "valid_truth_assets": 4,
        "missing_truth_assets": 0,
        "invalid_truth_assets": 0,
        "complete": True,
        "assets": [],
    }

    monkeypatch.setattr(core, "load_json", fake_load_json)
    monkeypatch.setattr(core, "load_source_catalog", lambda _path=core.CATALOG_PATH: {})
    monkeypatch.setattr(
        core,
        "load_official_truth_with_identity",
        lambda _root, _catalog: (
            {"sample16_stage_px": [0.0]},
            truth_identity,
        ),
    )
    monkeypatch.setattr(core, "build_official_plan", lambda _catalog, _stages: plan)
    monkeypatch.setattr(runner, "_archive_verification", lambda _catalog, _root: [])
    monkeypatch.setattr(runner, "_file_provenance", lambda _paths: [])
    monkeypatch.setattr(runner, "_environment_provenance", lambda: {})
    monkeypatch.setattr(
        runner,
        "_git_provenance",
        lambda: {
            "head": "0" * 40,
            "head_command_ok": True,
            "repository_dirty": True,
        },
    )
    monkeypatch.setattr(
        runner,
        "_load_verified_image",
        lambda _entry, _root: (
            np.zeros((101, 101), dtype=np.uint8),
            {
                "matches_catalog": True,
                "observed_shape": [101, 101],
                "observed_dtype": "uint8",
                "analysis_shape": [101, 101],
                "observed_pixel_sha256": "a" * 64,
                "archive_relative_path": _entry["archive_relative_path"],
                "archive_sha256": _entry["archive_sha256"],
                "member_path": _entry["member_path"],
            },
        ),
    )

    class FakeParameters:
        received: list[dict[str, object]] = []

        def __init__(self, **kwargs: object) -> None:
            type(self).received.append(dict(kwargs))
            self.__dict__.update(kwargs)

    class FakeEngine:
        attempts = 0
        process_attempts: list[int] = []

        def __init__(self, _params: object) -> None:
            type(self).attempts += 1
            self.attempt_number = type(self).attempts
            self.frame_call_count = 0
            if self.attempt_number == 3 and failure_stage == "engine_initialization":
                raise RuntimeError("synthetic first-set engine failure")
            self._backend = SimpleNamespace(
                _poi0=np.array(
                    [
                        [20.0, 20.0],
                        [60.0, 20.0],
                        [20.0, 60.0],
                        [60.0, 60.0],
                    ],
                    dtype=np.float64,
                ),
                _grid_shape=(2, 2),
            )
            self.backend_name = "fake"

        def set_reference_image(self, _image: np.ndarray, roi: object = None) -> None:
            assert roi is None
            if self.attempt_number == 3 and failure_stage == "set_reference":
                raise RuntimeError("synthetic first-set reference failure")

        def process_frame(self, _image: np.ndarray) -> SimpleNamespace:
            self.frame_call_count += 1
            type(self).process_attempts.append(self.attempt_number)
            if (
                self.attempt_number == 3
                and self.frame_call_count == 1
                and (sequential_process_failure or fixed_process_failure)
            ):
                raise RuntimeError("synthetic frame failure")
            value = np.zeros((2, 2), dtype=np.float64)
            return SimpleNamespace(
                u=value,
                v=value,
                correlation=np.ones_like(value),
                exx=value,
                eyy=value,
                exy=value,
            )

        def close(self) -> None:
            return None

    import src.core.dic_engine as product_dic

    monkeypatch.setattr(product_dic, "DICParameters", FakeParameters)
    monkeypatch.setattr(product_dic, "DICEngine", FakeEngine)

    run_dir = runner.run(
        SimpleNamespace(
            evidence_stage="development_pilot",
            profile="smoke",
            sets=None,
            max_frames_per_set=None,
            n_workers=1,
            settings_preset="common",
            dry_run=False,
            output_root=str(tmp_path / "runs"),
            run_id="group-failure-continuation",
            label=None,
        )
    )
    execution = json.loads((run_dir / "execution_index.json").read_text(encoding="utf-8"))
    campaign_plan = json.loads(
        (run_dir / "challenge1_plan.json").read_text(encoding="utf-8")
    )
    start_manifest = json.loads(
        (run_dir / "run_manifest_start.json").read_text(encoding="utf-8")
    )
    assert campaign_plan["settings_by_set"] == start_manifest["settings_by_set"]
    assert all(
        record["analysis_settings"]
        == campaign_plan["settings_by_set"][record["set_name"]]
        for record in execution["records"]
    )
    # The support probe and every analysis engine received the recorded
    # first-order shape function.
    assert FakeParameters.received
    assert all(kwargs["icgn_shape"] == "affine" for kwargs in FakeParameters.received)
    assert all(
        record["analysis_settings"]["icgn_shape"] == "affine"
        for record in execution["records"]
    )
    assert all(
        record["planned_reference_source_frame_plan_id"]
        == "frame-000"
        for record in execution["records"]
        if record["set_name"] == "sample1"
    )
    sample1 = [record for record in execution["records"] if record["set_name"] == "sample1"]
    sample2 = [record for record in execution["records"] if record["set_name"] == "sample2"]
    assert len(sample1) == 2
    if fixed_process_failure:
        assert [record["execution_status"] for record in sample1] == [
            "failed",
            "success",
        ]
        assert sample1[0]["execution_failure_stage"] == (
            "process_frame_or_output_capture"
        )
        assert FakeEngine.process_attempts == [3, 3, 4, 4]
    else:
        assert all(record["execution_status"] == "failed" for record in sample1)
    if sequential_process_failure:
        assert [record["execution_failure_stage"] for record in sample1] == [
            "process_frame_or_output_capture",
            "sequential_reference_history_broken_before_execution",
        ]
        assert sample1[0]["reference_history_status"] == (
            "broken_by_frame_execution_failure"
        )
        assert sample1[1]["reference_history_status"] == (
            "not_executed_after_prior_sequential_failure"
        )
        assert sample1[1]["reference_history_break_frame_plan_id"] == "frame-000"
        assert sample1[1]["reference_history_break_job_index"] == 0
        assert sample1[1]["wall_seconds"] == 0.0
        assert FakeEngine.process_attempts == [3, 4, 4]
    elif not fixed_process_failure:
        assert all(
            record["execution_failure_stage"] == failure_stage
            for record in sample1
        )
        assert FakeEngine.process_attempts == [4, 4]
    assert [record["valid_subset_point_count"] for record in sample1] == (
        [0, 4] if fixed_process_failure else [0, 0]
    )
    assert all(record["nominal_requested_subset_point_count"] == 4 for record in sample1)
    assert all(record["product_subset_point_count"] == 4 for record in sample1)
    assert all(
        record["image_edge_preexcluded_subset_point_count"] == 0
        for record in sample1
    )
    assert [record["product_invalid_subset_point_count"] for record in sample1] == (
        [4, 0] if fixed_process_failure else [4, 4]
    )
    assert [record["unavailable_subset_point_count"] for record in sample1] == (
        [4, 0] if fixed_process_failure else [4, 4]
    )
    assert len(sample2) == 2
    assert all(record["execution_status"] == "success" for record in sample2)
    assert all(record["finite_subset_point_count"] == 4 for record in sample2)
    assert all(record["product_invalid_subset_point_count"] == 0 for record in sample2)
    assert all(record["requested_range_finite_density"] == 1.0 for record in sample2)
    assert all(record["geometric_retention_ratio"] == 1.0 for record in sample2)
    assert all(record["product_grid_success_ratio"] == 1.0 for record in sample2)
    assert execution["nominal_requested_subset_point_count"] == 16
    assert execution["product_subset_point_count"] == 16
    assert execution["image_edge_preexcluded_subset_point_count"] == 0
    expected_invalid = 4 if fixed_process_failure else 8
    expected_finite = 12 if fixed_process_failure else 8
    assert execution["product_invalid_subset_point_count"] == expected_invalid
    assert execution["finite_subset_point_count"] == expected_finite
    assert execution["unavailable_subset_point_count"] == expected_invalid
    score = json.loads((run_dir / "score_summary.json").read_text(encoding="utf-8"))
    assert score["completion"]["failed_accuracy_condition_count"] == (
        0 if fixed_process_failure else 1
    )
    assert score["completion"]["coverage"][
        "nominal_requested_subset_point_count"
    ] == 16
    assert score["completion"]["coverage"]["product_subset_point_count"] == 16
    assert score["completion"]["coverage"]["finite_subset_point_count"] == (
        expected_finite
    )
    assert score["completion"]["coverage"]["unavailable_subset_point_count"] == (
        expected_invalid
    )
    if fixed_process_failure:
        assert score["failed_accuracy_conditions"] == []
    else:
        assert score["failed_accuracy_conditions"][0]["set_name"] == "sample1"
        assert score["failed_accuracy_conditions"][0]["rmse"] is None
    history_verification = score["scoring_provenance"][
        "sequential_reference_history_verification"
    ]
    if sequential_process_failure:
        assert history_verification == {
            "sequential_set_count": 1,
            "set_count_with_reference_history_break": 1,
            "not_executed_after_reference_history_break_count": 1,
            "successful_frame_after_reference_history_break_count": 0,
            "policy": "no frame is executed after a sequential-reference failure",
        }
    else:
        assert history_verification["sequential_set_count"] == 0
    assert score["scoring_provenance"]["completion_manifest_verification"] == {
        "mode": "runner_internal_before_write_once_completion_manifest",
        "completion_manifest_required": False,
        "completion_contract_verified": False,
    }

    completed_rescore_path = scorer.score_run_directory(
        run_dir,
        f"score_summary_completed_{failure_stage}.json",
        asset_root=core.OFFICIAL_ROOT,
    )
    completed_rescore = json.loads(
        completed_rescore_path.read_text(encoding="utf-8")
    )
    completion_verification = completed_rescore["scoring_provenance"][
        "completion_manifest_verification"
    ]
    assert completion_verification["completion_contract_verified"] is True
    assert completion_verification["completion_manifest_required"] is True


def test_process_frame_failure_preserves_precomputed_point_denominator() -> None:
    contract = _synthetic_grid_contract(
        (512, 512),
        41,
        20,
        np.arange(40, 480, 20),
        np.arange(40, 480, 20),
        search_range=20,
    )
    entry = {
        "job_index": 1,
        "set_name": "sample1",
        "frame_ordinal": 1,
        "member_path": "sample1/deformed.tif",
        "expected_pixel_sha256": "a" * 64,
        "is_reference_image": False,
        "quantitatively_scored": True,
    }
    frame_plan = _with_official_entry(
        {
            "frame_plan_id": "frame-001",
            "job_index": 1,
            "set_name": "sample1",
            "frame_ordinal": 1,
            "member_path": "sample1/deformed.tif",
            "expected_pixel_sha256": "a" * 64,
            "raw_npz": "raw/frame.npz",
            "profile_json": "profiles/frame.json",
            "frame_record_json": "frames/frame.json",
            "support_id": "sample1",
        },
        entry,
    )
    record = runner._new_execution_record(
        entry,
        {"reference_policy": "fixed", "subset_size": 41, "step_size": 20},
        contract,
        None,
        "0" * 64,
        frame_plan,
    )
    record.update(
        execution_status="failed",
        execution_failure_scope="single_frame",
        execution_failure_stage="process_frame_or_output_capture",
    )
    assert record["planned_subset_point_count"] == contract[
        "nominal_requested_subset_point_count"
    ]
    assert record["valid_subset_point_count"] == 0
    assert record["finite_subset_point_count"] == 0
    assert record["product_invalid_subset_point_count"] == contract[
        "product_subset_point_count"
    ]
    assert record["image_edge_preexcluded_subset_point_count"] == contract[
        "image_edge_preexcluded_subset_point_count"
    ]
    assert record["unavailable_subset_point_count"] == contract[
        "nominal_requested_subset_point_count"
    ]
    assert record["failed_subset_point_count"] == record[
        "planned_subset_point_count"
    ]
    scored = core.score_frame(
        None,
        {
            **record,
            "set_kind": "uniform",
            "truth_u_px": 0.1,
            "truth_v_px": 0.0,
        },
        {},
        subset_size=41,
    )
    assert scored["score"] is None


def test_raw_npz_short_temporary_name_handles_longest_real_catalog_stem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _real_official_plan_for_filename_tests()
    assert len(plan) == 251
    entry = max(plan, key=lambda row: len(runner._safe_stem(row)))
    stem = runner._safe_stem(entry)
    assert stem in {
        "075_sample5_002_Sample5-001_X0.10_Y0.10_N2_C100_R20",
        "077_sample5_004_Sample5-003_X0.30_Y0.30_N2_C150_R10",
        "079_sample5_006_Sample5-005_X0.50_Y0.50_N2_C150_R10",
        "083_sample5_010_Sample5-009_X0.90_Y0.90_N2_C100_R10",
    }
    raw_path = tmp_path / "raw" / f"{stem}.npz"
    arrays = {"u": np.arange(12, dtype=np.float64).reshape(3, 4)}
    observed_temporaries: list[Path] = []
    original_temporary_path = runner._raw_npz_temporary_path

    def short_temporary(path: Path) -> Path:
        temporary = original_temporary_path(
            path,
            process_id=4_294_967_295,
            token="abcdefgh",
        )
        observed_temporaries.append(temporary)
        return temporary

    monkeypatch.setattr(runner, "_raw_npz_temporary_path", short_temporary)

    digest = runner._write_npz_new(raw_path, arrays)

    assert observed_temporaries == [raw_path.parent / ".tmp-4294967295-abcdefgh"]
    assert stem not in observed_temporaries[0].name
    assert digest == core.sha256_file(raw_path)
    with np.load(raw_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["u"], arrays["u"])
    assert list(raw_path.parent.glob(".tmp-*")) == []
    original_digest = core.sha256_file(raw_path)
    with pytest.raises(FileExistsError):
        runner._write_npz_new(raw_path, arrays)
    assert core.sha256_file(raw_path) == original_digest


def test_raw_npz_temporary_collision_stops_without_deleting_foreign_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_path = tmp_path / "raw" / "official-long-final-name.npz"
    collision = raw_path.parent / ".tmp-123-abcdefgh"
    collision.parent.mkdir(parents=True)
    collision.write_bytes(b"owned-by-another-writer")
    monkeypatch.setattr(
        runner,
        "_raw_npz_temporary_path",
        lambda _path: collision,
    )

    with pytest.raises(FileExistsError):
        runner._write_npz_new(
            raw_path,
            {"u": np.arange(4, dtype=np.float64)},
        )

    assert collision.read_bytes() == b"owned-by-another-writer"
    assert not raw_path.exists()


def test_raw_npz_hash_is_recorded_after_write_and_verified_before_scoring(
    tmp_path: Path,
) -> None:
    record, supports, frame_plans, raw_path, digest = _raw_integrity_fixture(
        tmp_path
    )
    assert digest == core.sha256_file(raw_path)
    result = scorer._verify_all_raw_files(
        tmp_path,
        [record],
        campaign_plan_sha256="0" * 64,
        supports=supports,
        frame_plans=frame_plans,
        settings_by_set={"sample1": record["analysis_settings"]},
    )
    assert result["verified_raw_file_count"] == 1


def test_raw_integrity_gate_rejects_unrecorded_and_modified_archives(
    tmp_path: Path,
) -> None:
    missing_dir = tmp_path / "missing-digest"
    base, supports, frame_plans, _, _ = _raw_integrity_fixture(
        missing_dir, record_digest=False
    )
    with pytest.raises(ValueError, match="missing or malformed"):
        scorer._verify_all_raw_files(
            missing_dir,
            [base],
            campaign_plan_sha256="0" * 64,
            supports=supports,
            frame_plans=frame_plans,
            settings_by_set={"sample1": base["analysis_settings"]},
        )

    modified_dir = tmp_path / "modified-archive"
    record, supports, frame_plans, raw_path, _ = _raw_integrity_fixture(
        modified_dir
    )
    with raw_path.open("ab") as stream:
        stream.write(b"changed-after-capture")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        scorer._verify_all_raw_files(
            modified_dir,
            [record],
            campaign_plan_sha256="0" * 64,
            supports=supports,
            frame_plans=frame_plans,
            settings_by_set={"sample1": record["analysis_settings"]},
        )


def test_current_c1_scorer_rejects_legacy_run_before_support_reinterpretation(
    tmp_path: Path,
) -> None:
    runner._write_json_new(
        tmp_path / "run_manifest_start.json",
        {"schema": "shinari/idics-challenge-1-run/3"},
    )
    runner._write_json_new(
        tmp_path / "execution_index.json",
        {"schema": "shinari/idics-challenge-1-execution-index/3"},
    )
    with pytest.raises(ValueError, match="legacy or unknown Challenge 1 run schema"):
        scorer.score_run_directory(tmp_path)


def test_standalone_c1_scorer_rejects_run_without_completion_manifest(
    tmp_path: Path,
) -> None:
    _write_completion_gate_start(tmp_path)

    with pytest.raises(ValueError, match="run_manifest.json is required"):
        scorer.score_run_directory(tmp_path)


def test_standalone_c1_scorer_rejects_tampered_completion_manifest(
    tmp_path: Path,
) -> None:
    start = _write_completion_gate_start(tmp_path)
    _write_completion_gate_final(
        tmp_path,
        start,
        stable_overrides={"run_id": "tampered-run-id"},
    )

    with pytest.raises(ValueError, match="changed start field: run_id"):
        scorer.score_run_directory(tmp_path)


def test_standalone_c1_scorer_rejects_completion_input_contract_mismatch(
    tmp_path: Path,
) -> None:
    start = _write_completion_gate_start(tmp_path)
    _write_completion_gate_final(
        tmp_path,
        start,
        input_contract_at_completion={"official_inputs": "changed-at-completion"},
    )

    with pytest.raises(ValueError, match="completion input contract differs"):
        scorer.score_run_directory(tmp_path)


def test_successful_raw_cannot_be_rebound_to_a_different_input_image(
    tmp_path: Path,
) -> None:
    record, supports, frame_plans, _, _ = _raw_integrity_fixture(
        tmp_path,
        observed_input_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="input identity differs from campaign plan"):
        scorer._verify_all_raw_files(
            tmp_path,
            [record],
            campaign_plan_sha256="0" * 64,
            supports=supports,
            frame_plans=frame_plans,
            settings_by_set={"sample1": record["analysis_settings"]},
        )


def test_raw_integrity_accepts_official_sequential_input_with_fixed_analysis(
    tmp_path: Path,
) -> None:
    """Sample8-style input metadata must not override the frozen preset."""

    record, supports, frame_plans, _, _ = _raw_integrity_fixture(
        tmp_path,
        input_entry_reference_policy="sequential",
        analysis_reference_policy="fixed",
    )
    assert frame_plans[0]["official_entry"]["reference_policy"] == "sequential"
    assert record["reference_policy"] == "fixed"
    assert record["analysis_settings"]["update_reference"] is False

    result = scorer._verify_all_raw_files(
        tmp_path,
        [record],
        campaign_plan_sha256="0" * 64,
        supports=supports,
        frame_plans=frame_plans,
        settings_by_set={"sample1": record["analysis_settings"]},
    )

    assert result["verified_raw_file_count"] == 1


@pytest.mark.parametrize(
    ("field", "tampered_value", "message"),
    [
        ("analysis_settings", {"reference_policy": "sequential"}, "analysis settings"),
        ("reference_policy", "sequential", "reference policy"),
        (
            "planned_reference_source_frame_plan_id",
            "frame-999",
            "planned reference source",
        ),
    ],
)
def test_raw_integrity_rejects_analysis_setting_tamper(
    tmp_path: Path,
    field: str,
    tampered_value: object,
    message: str,
) -> None:
    record, supports, frame_plans, _, _ = _raw_integrity_fixture(tmp_path)
    frozen_settings = dict(record["analysis_settings"])
    record[field] = tampered_value
    frame_record_path = tmp_path / str(frame_plans[0]["frame_record_json"])
    frame_record_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        scorer._verify_all_raw_files(
            tmp_path,
            [record],
            campaign_plan_sha256="0" * 64,
            supports=supports,
            frame_plans=frame_plans,
            settings_by_set={"sample1": frozen_settings},
        )


def test_start_manifest_analysis_settings_must_match_campaign_plan() -> None:
    frozen = {
        "sample8": {
            "reference_policy": "fixed",
            "update_reference": False,
            "search_range": 70,
        }
    }
    scorer._require_start_settings_match_plan(
        {"settings_by_set": frozen},
        frozen,
    )

    changed = json.loads(json.dumps(frozen))
    changed["sample8"]["search_range"] = 20
    with pytest.raises(ValueError, match="start manifest and campaign plan"):
        scorer._require_start_settings_match_plan(
            {"settings_by_set": changed},
            frozen,
        )


def test_scorer_rejects_success_after_sequential_reference_failure() -> None:
    records = [
        {
            "set_name": "sample13",
            "frame_ordinal": 0,
            "job_index": 0,
            "frame_plan_id": "frame-000",
            "execution_status": "success",
            "reference_history_status": "advanced_as_planned",
        },
        {
            "set_name": "sample13",
            "frame_ordinal": 1,
            "job_index": 1,
            "frame_plan_id": "frame-001",
            "execution_status": "failed",
            "execution_failure_scope": "single_frame",
            "execution_failure_stage": "process_frame_or_output_capture",
            "reference_history_status": "broken_by_frame_execution_failure",
        },
        {
            "set_name": "sample13",
            "frame_ordinal": 2,
            "job_index": 2,
            "frame_plan_id": "frame-002",
            "execution_status": "success",
            "reference_history_status": "advanced_as_planned",
        },
    ]

    with pytest.raises(ValueError, match="successful frame appears after"):
        scorer._verify_sequential_reference_history(
            records,
            {"sample13": {"reference_policy": "sequential"}},
        )

    # The same success/failure sequence is valid for a fixed reference because
    # a failed frame cannot change the initial reference used by later frames.
    fixed = scorer._verify_sequential_reference_history(
        records,
        {"sample13": {"reference_policy": "fixed"}},
    )
    assert fixed["sequential_set_count"] == 0


@pytest.mark.parametrize(
    ("field", "tampered_value"),
    [
        ("execution_failure_scope", "single_frame"),
        ("execution_failure_stage", "process_frame_or_output_capture"),
        ("reference_history_status", "advanced_as_planned"),
        ("reference_history_break_frame_plan_id", "frame-999"),
        ("reference_history_break_job_index", 999),
    ],
)
def test_scorer_rejects_tampered_sequential_nonexecution_record(
    field: str,
    tampered_value: object,
) -> None:
    records = [
        {
            "set_name": "sample13",
            "frame_ordinal": 0,
            "job_index": 0,
            "frame_plan_id": "frame-000",
            "execution_status": "success",
            "reference_history_status": "advanced_as_planned",
        },
        {
            "set_name": "sample13",
            "frame_ordinal": 1,
            "job_index": 1,
            "frame_plan_id": "frame-001",
            "execution_status": "failed",
            "execution_failure_scope": "single_frame",
            "execution_failure_stage": "process_frame_or_output_capture",
            "reference_history_status": "broken_by_frame_execution_failure",
        },
        {
            "set_name": "sample13",
            "frame_ordinal": 2,
            "job_index": 2,
            "frame_plan_id": "frame-002",
            "execution_status": "failed",
            "execution_failure_scope": (
                "remaining_set_after_sequential_reference_failure"
            ),
            "execution_failure_stage": (
                "sequential_reference_history_broken_before_execution"
            ),
            "reference_history_status": (
                "not_executed_after_prior_sequential_failure"
            ),
            "reference_history_break_frame_plan_id": "frame-001",
            "reference_history_break_job_index": 1,
        },
    ]
    valid = scorer._verify_sequential_reference_history(
        records,
        {"sample13": {"reference_policy": "sequential"}},
    )
    assert valid["not_executed_after_reference_history_break_count"] == 1

    tampered = json.loads(json.dumps(records))
    tampered[-1][field] = tampered_value
    with pytest.raises(ValueError, match="explicit non-execution"):
        scorer._verify_sequential_reference_history(
            tampered,
            {"sample13": {"reference_policy": "sequential"}},
        )


@pytest.mark.parametrize(
    "metadata",
    [
        {"set_name": "sample14", "truth_level": "L5"},
        {"set_name": "sample15", "truth_k": 250},
    ],
)
def test_participant_band_is_hidden_for_step20_and_shown_for_step5(
    metadata: dict[str, object],
) -> None:
    protocol = core.load_json(core.PROTOCOL_PATH)
    step20 = {"analysis_settings": {"step_size": 20}}
    scorer._attach_participant_band_if_applicable(step20, metadata, protocol)
    assert step20["published_participant_comparison"]["status"] == (
        "comparison_not_applicable"
    )
    assert "published_participant_descriptive_band" not in step20

    step5 = {"analysis_settings": {"step_size": 5}}
    scorer._attach_participant_band_if_applicable(step5, metadata, protocol)
    assert step5["published_participant_comparison"]["status"] == (
        "applicable_descriptive_context_only"
    )
    assert "published_participant_descriptive_band" in step5

    wrong_condition = {
        "set_name": metadata["set_name"],
        **(
            {"truth_level": "L3"}
            if metadata["set_name"] == "sample14"
            else {"truth_k": 100}
        ),
    }
    no_band = {"analysis_settings": {"step_size": 5}}
    scorer._attach_participant_band_if_applicable(no_band, wrong_condition, protocol)
    assert "published_participant_comparison" not in no_band
    assert "published_participant_descriptive_band" not in no_band


def test_rigid_fit_recovers_cartesian_rotation_and_residual() -> None:
    x, y = np.meshgrid(np.linspace(40, 460, 6), np.linspace(50, 450, 5))
    source = np.column_stack([x.ravel(), -y.ravel()])
    angle = math.radians(7.0)
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    translation = np.array([3.25, -1.75])
    target = source @ rotation.T + translation
    u = (target[:, 0] - source[:, 0]).reshape(x.shape)
    v = -(target[:, 1] - source[:, 1]).reshape(y.shape)
    fitted = core.rigid_fit_reference_to_tracked(x, y, u, v)
    assert fitted["rotation_deg_cartesian"] == pytest.approx(7.0, abs=1e-10)
    assert fitted["translation_x_px"] == pytest.approx(3.25, abs=1e-10)
    assert fitted["translation_y_cartesian_px"] == pytest.approx(-1.75, abs=1e-10)
    assert fitted["residual_rmse_valid_px"] < 1e-10


def test_official_rotation_metric_uses_per_subset_equation_and_sample_sd() -> None:
    ref_x, ref_y = np.meshgrid(
        np.array([246.0, 256.0, 266.0]),
        np.array([246.0, 256.0, 266.0]),
    )
    radius = np.hypot(ref_x - 256.0, ref_y - 256.0)
    truth_angle = 10.0
    u = np.tan(np.radians(truth_angle)) * radius
    v = np.zeros_like(u)
    # One noncentral missing result must stay in the planned angle denominator.
    u[0, 0] = np.nan
    raw = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "u": u,
        "v": v,
        "exx": np.zeros_like(u),
        "eyy": np.zeros_like(u),
        "exy": np.zeros_like(u),
        "correlation": np.ones_like(u),
    }
    scored = core.score_rotation(raw, {"truth_rotation_deg": truth_angle})
    official = scored["official_pointwise_angle"]
    assert scored["metric_family"] == "official_pointwise_rotation_angle"
    assert official["planned_point_count"] == 8
    assert official["valid_point_count"] == 7
    assert official["failed_point_count"] == 1
    assert official["undefined_center_point_count"] == 1
    assert official["angle_error_mean_deg"] == pytest.approx(0.0, abs=1e-12)
    assert official["angle_error_sample_standard_deviation_deg"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert "auxiliary_rigid_transform_fit" in scored

    # All-zero errors cannot tell ddof=1 from ddof=0, so perturb valid points.
    perturbed = u.copy()
    perturbed[1, 2] += 0.4
    perturbed[2, 1] -= 0.3
    perturbed[2, 2] += 0.2
    scored = core.score_rotation(
        {**raw, "u": perturbed}, {"truth_rotation_deg": truth_angle}
    )
    official = scored["official_pointwise_angle"]
    valid = (radius > 0.0) & np.isfinite(perturbed)
    errors = (
        np.degrees(np.arctan2(np.abs(perturbed[valid]), radius[valid])) - truth_angle
    )
    assert official["valid_point_count"] == 7
    assert errors.size == 7
    assert np.std(errors, ddof=1) > 1e-3
    assert official["angle_error_sample_standard_deviation_deg"] == pytest.approx(
        np.std(errors, ddof=1), rel=1e-12
    )
    assert official["angle_error_sample_standard_deviation_deg"] != pytest.approx(
        np.std(errors, ddof=0), rel=1e-6
    )






def test_sample15_pchip_lagrange_conversion_matches_linear_analytic_solution() -> None:
    y = np.arange(0.0, 1001.0)
    slope = 0.02
    v_euler = slope * y
    converted = core.euler_to_lagrange_pchip(y, v_euler)
    expected = slope * y / (1.0 - slope)
    np.testing.assert_allclose(converted["v_px"], expected, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(converted["eyy"][10:], slope, atol=1e-12, rtol=0.0)


def test_frozen_catalog_plans_all_19_sets_251_tiffs_and_232_comparisons() -> None:
    catalog = core.load_source_catalog()
    plan = core.build_official_plan(catalog, np.linspace(0.0, 1.0, 11))
    assert len(plan) == 251
    assert len({entry["set_name"] for entry in plan}) == 19
    assert sum(bool(entry["is_reference_image"]) for entry in plan) == 19
    assert sum(not bool(entry["is_reference_image"]) for entry in plan) == 232
    mixed = next(entry for entry in plan if "Half01 02" in entry["member_path"])
    assert mixed["scientific_role"] == "undocumented_mixed_step_diagnostic"
    assert mixed["quantitatively_scored"] is False
    official_steps = [
        entry
        for entry in plan
        if entry["set_name"] == "sample3b" and entry["quantitatively_scored"]
    ]
    assert len(official_steps) == 5
    triangles = [
        entry
        for entry in plan
        if entry["set_name"] == "sample11b" and entry["quantitatively_scored"]
    ]
    assert len(triangles) == 5


def test_actual_official_plan_member_loads_directly_from_zip_without_extracted_path() -> None:
    """A real catalog member must load without any frozen extracted-file path."""

    catalog = core.load_source_catalog()
    required_inputs = [
        core.resolved_asset_path(
            core.OFFICIAL_ROOT,
            asset.get("relative_path", asset.get("source_archive_relative_path")),
        )
        for asset in catalog["auxiliary_truth_assets"]
    ]
    sample1_archive = next(
        asset["relative_archive_path"]
        for asset in catalog["assets"]
        if asset["set_id"] == "challenge_1_0_sample1"
    )
    required_inputs.append(core.resolved_asset_path(core.OFFICIAL_ROOT, sample1_archive))
    if not any(path.exists() for path in required_inputs):
        pytest.skip("official iDICs inputs were not downloaded; see the validation README")
    truths, truth_identity = core.load_official_truth_with_identity(
        core.OFFICIAL_ROOT, catalog
    )
    assert truth_identity["complete"] is True
    assert truth_identity["valid_truth_assets"] == 4
    plan = core.build_official_plan(catalog, truths["sample16_stage_px"])
    entry = next(item for item in plan if item["set_name"] == "sample1")
    assert "local_path" not in entry
    assert entry["archive_relative_path"] == "challenge_1/Sample1.zip"

    image, identity = runner._load_verified_image(entry, core.OFFICIAL_ROOT)

    assert list(image.shape) == entry["expected_shape"]
    assert str(image.dtype) == entry["expected_dtype"]
    assert identity["matches_catalog"] is True
    assert identity["archive_relative_path"] == entry["archive_relative_path"]
    assert identity["archive_sha256"] == entry["archive_sha256"]
    assert identity["member_path"] == entry["member_path"]


def test_official_tiff_loader_rejects_wrong_asset_root(tmp_path: Path) -> None:
    catalog = core.load_source_catalog()
    plan = core.build_official_plan(catalog, np.linspace(0.0, 1.0, 11))

    with pytest.raises(FileNotFoundError, match="source archive is missing"):
        runner._load_verified_image(plan[0], tmp_path)


def test_official_tiff_loader_rejects_missing_exact_zip_member(tmp_path: Path) -> None:
    archive_path = tmp_path / "challenge_1" / "Sample1.zip"
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("sample1/wrong-name.tif", b"not the requested member")
    entry = {
        "set_name": "sample1",
        "archive_relative_path": "challenge_1/Sample1.zip",
        "archive_sha256": "0" * 64,
        "member_path": "sample1/reference.tif",
        "expected_shape": [4, 4],
        "expected_dtype": "uint8",
        "expected_pixel_sha256": core.pixel_sha256(
            np.zeros((4, 4), dtype=np.uint8)
        ),
    }

    with pytest.raises(ValueError, match="member is missing or duplicated"):
        runner._load_verified_image(entry, tmp_path)


def test_official_tiff_loader_rejects_tampered_decoded_member(tmp_path: Path) -> None:
    expected_image = np.zeros((4, 4), dtype=np.uint8)
    tampered_image = np.ones((4, 4), dtype=np.uint8)
    payload = io.BytesIO()
    tifffile.imwrite(payload, tampered_image)
    archive_path = tmp_path / "challenge_1" / "Sample1.zip"
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("sample1/reference.tif", payload.getvalue())
    entry = {
        "set_name": "sample1",
        "archive_relative_path": "challenge_1/Sample1.zip",
        "archive_sha256": "0" * 64,
        "member_path": "sample1/reference.tif",
        "expected_shape": [4, 4],
        "expected_dtype": "uint8",
        "expected_pixel_sha256": core.pixel_sha256(expected_image),
    }

    with pytest.raises(ValueError, match="decoded TIFF identity mismatch"):
        runner._load_verified_image(entry, tmp_path)


def test_missing_profile_columns_do_not_emit_all_nan_warnings():
    import warnings
    raw = {name: np.array([[np.nan, 1.0], [np.nan, 3.0]])
           for name in ("ref_x", "ref_y", "u", "v", "exx", "eyy", "exy", "correlation")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        profiles = core.make_profiles(raw)
    assert profiles["by_x"]["median_u"] == [None, 2.0]


def test_git_provenance_records_unavailable_executable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git is unavailable")
    monkeypatch.setattr(runner.subprocess, "run", unavailable)
    record = runner._git_provenance()
    assert record["head_command_ok"] is False
    with pytest.raises(RuntimeError, match="readable Git"):
        runner._require_publication_final_git(record)


@pytest.fixture
def public_git_checkout(tmp_path, monkeypatch):
    """Use Git's actual relative path handling without making a commit."""
    if shutil.which("git") is None:
        pytest.skip("Git is required for the checkout-layout test")
    outer = tmp_path / "release"
    product = outer / "SHINARI-2D"
    paths = ("setup.bat", "INSTALL.txt", "SHINARI-2D/SOURCE_COMMIT",
             "SHINARI-2D/PUBLIC_EXPORT_MANIFEST.json",
             "SHINARI-2D/src/core/dic_engine.py")
    for name in paths:
        path = outer / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(outer)], check=True)
    subprocess.run(["git", "-C", str(outer), "add", "--", *paths], check=True)
    monkeypatch.setattr(core, "REPO_ROOT", product)
    return outer, product


def test_git_root_accepts_flat_and_tracked_public_layout(public_git_checkout):
    outer, product = public_git_checkout
    assert runner._supported_git_root(product)
    assert runner._supported_git_root(outer)
    assert not runner._supported_git_root(outer.parent)


def test_git_root_rejects_untracked_extracted_product(public_git_checkout):
    outer, product = public_git_checkout
    subprocess.run(["git", "-C", str(outer), "rm", "--cached", "--quiet", "--",
                    "SHINARI-2D/SOURCE_COMMIT"], check=True)
    assert (product / "SOURCE_COMMIT").is_file()
    assert not runner._supported_git_root(outer)


def test_git_root_rejects_incomplete_delivery(public_git_checkout):
    outer, product = public_git_checkout
    (outer / "setup.bat").unlink()
    assert not runner._supported_git_root(outer)


@pytest.mark.parametrize("dirty", [False, True])
def test_public_git_provenance_preserves_clean_gate(public_git_checkout, monkeypatch, dirty):
    outer, _ = public_git_checkout
    actual_command = runner._run_command

    def command(arguments):
        if arguments == ["git", "rev-parse", "HEAD"]:
            return 0, "a" * 40
        if arguments[:2] == ["git", "status"]:
            return 0, " M SHINARI-2D/src/core/dic_engine.py" if dirty else ""
        if arguments[:2] == ["git", "diff"]:
            return 0, "changed" if dirty else ""
        return actual_command(arguments)

    monkeypatch.setattr(runner, "_run_command", command)
    record = runner._git_provenance()
    assert record["head"] == "a" * 40
    assert record["repository_dirty"] is dirty
    assert record["numerical_core_dirty"] is dirty
    if dirty:
        with pytest.raises(RuntimeError, match="clean Git worktree"):
            runner._require_publication_final_git(record)
    else:
        runner._require_publication_final_git(record)
