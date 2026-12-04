from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import Polynomial


HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
if str(SUITE) not in sys.path:
    sys.path.insert(0, str(SUITE))

from challenge2_definition import (
    STARS,
    SUBSET_SIZES,
    fixed_settings,
    freeze_job_evaluation_support,
    horizontal_evaluation_support,
    nominal_horizontal_support,
    planned_jobs,
)
from run_challenge2 import (
    _dic_parameters,
    _freeze_jobs_with_product_support,
    _planned_jobs_with_workers,
    central_row_roi,
)
import score_challenge2 as c2_scorer
from score_challenge2 import (
    PAIR_SCHEMA,
    PLAN_SCHEMA,
    RawContractError,
    RUN_SUMMARY_SCHEMA,
    _failed_pair_row,
    _load_raw_pair,
    array_sha256,
    first_upward_crossing,
    independent_grid5_central_green_lagrange_eyy,
    period_from_paper_x,
    score_campaign,
    score_raw_pair,
    sha256_file,
    star_summaries,
)
from src.core.dic_engine import DICEngine


def test_full_definition_has_all_six_stars_six_subsets_and_pairs() -> None:
    jobs = planned_jobs()
    assert len(jobs) == 36
    assert {job["star"] for job in jobs} == set(range(1, 7))
    assert {job["subset_size"] for job in jobs} == set(SUBSET_SIZES)
    assert sum(len(job["pairs"]) for job in jobs) == 60
    for job in jobs:
        nominal = nominal_horizontal_support(
            STARS[int(job["star"])],
            int(job["subset_size"]),
        )
        assert job["planned_point_count_per_pair"] == nominal[
            "nominal_roi_subset_point_count_per_pair"
        ]
        assert job["product_support_status"] == (
            "must_be_measured_from_product_backend_before_plan_write"
        )
        assert "evaluation_support" not in job


def test_full_c2_nominal_denominator_and_dynamic_product_support_reconcile() -> None:
    jobs = _planned_jobs_with_workers(
        tuple(STARS),
        SUBSET_SIZES,
        "grid5",
        0,
    )
    _freeze_jobs_with_product_support(
        jobs,
        {
            star_number: np.zeros(STARS[star_number].expected_shape, dtype=np.uint8)
            for star_number in STARS
        },
    )
    nominal = sum(
        job["planned_point_count_per_pair"] * len(job["pairs"]) for job in jobs
    )
    product_grid = sum(
        job["product_grid_point_count_per_pair"] * len(job["pairs"])
        for job in jobs
    )
    preexcluded = sum(
        job["evaluation_support"][
            "preanalysis_image_edge_excluded_point_count_per_pair"
        ]
        * len(job["pairs"])
        for job in jobs
    )
    assert nominal == 166_020
    assert nominal == product_grid + preexcluded
    assert all(
        job["product_support_probe"]["measured_before_target_analysis"] is True
        for job in jobs
    )


def test_planned_jobs_preserves_requested_star_priority_order() -> None:
    jobs = planned_jobs(stars=(5, 6, 3), subsets=(29,))
    assert [job["star"] for job in jobs] == [5, 6, 3]


def test_requested_worker_count_is_written_into_every_c2_job() -> None:
    jobs = _planned_jobs_with_workers((1, 2), (9, 19), "grid5", 3)
    assert len(jobs) == 4
    assert {job["settings"]["n_workers"] for job in jobs} == {3}

    with pytest.raises(ValueError, match="zero or positive"):
        _planned_jobs_with_workers((1,), (9,), "grid5", -1)


def test_product_support_probe_records_the_resolved_worker_count() -> None:
    jobs = _planned_jobs_with_workers((1,), (9,), "grid5", 3)
    _freeze_jobs_with_product_support(
        jobs,
        {1: np.zeros(STARS[1].expected_shape, dtype=np.uint8)},
    )
    # The backend resolves an explicit request to itself; the probe records
    # that count, not the backend's unresolved default.
    assert jobs[0]["product_support_probe"]["resolved_worker_count"] == 3


@pytest.mark.parametrize("star_number", (1, 5))
@pytest.mark.parametrize("subset_size", SUBSET_SIZES)
def test_short_and_long_stars_match_backend_product_support_for_every_subset(
    star_number: int,
    subset_size: int,
) -> None:
    star = STARS[star_number]
    settings = fixed_settings(star, subset_size, "grid5")
    roi, requested_rows = central_row_roi(star, subset_size, "grid5")
    engine = DICEngine(_dic_parameters(settings))
    try:
        engine.set_reference_image(np.zeros(star.expected_shape, dtype=np.uint8), roi=roi)
        backend = engine._backend
        poi = np.asarray(backend._poi0, dtype=np.float64).reshape(
            requested_rows,
            backend._grid_shape[1],
            2,
        )
        support = horizontal_evaluation_support(
            star,
            subset_size,
            settings,
            poi[2, :, 0],
        )
        nominal_columns = star.width_px - subset_size + 1
        expected_columns = int(backend._grid_shape[1])
        assert requested_rows == 5
        assert backend._grid_shape == (5, expected_columns)
        assert support["nominal_roi_subset_point_count_per_pair"] == nominal_columns
        assert support["product_grid_point_count_per_pair"] == expected_columns
        assert nominal_columns == expected_columns + support[
            "preanalysis_image_edge_excluded_point_count_per_pair"
        ]
        assert support["support_freeze_source"]
        assert np.array_equal(poi[:, 0, 1], np.arange(248, 253, dtype=np.float32))
        assert np.all(poi[2, :, 1] == 250)
        assert poi[2, 0, 0] == support["evaluated_first_x_px"]
        assert poi[2, -1, 0] == support["evaluated_last_x_px"]
    finally:
        engine.close()


def test_official_period_equation_endpoints_and_denominator() -> None:
    short = period_from_paper_x(
        np.array([1.0, 1999.0, 2000.0]), width_px=2000, period_max_px=150.0
    )
    long = period_from_paper_x(
        np.array([1.0, 4000.0, 4001.0]), width_px=4000, period_max_px=300.0
    )
    assert short == pytest.approx([10.07, 149.93, 150.0])
    assert long == pytest.approx([10.0, 299.9275, 300.0])
    assert STARS[1].as_record()["period_equation"] == "10+(150-10)/2000*paper_x"
    assert STARS[5].as_record()["period_equation"] == "10+(300-10)/4000*(paper_x-1)"
    assert STARS[1].as_record()["period_min_px"] == pytest.approx(10.07)
    assert STARS[5].as_record()["period_min_px"] == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("star_number", "exact_mei", "expected_mean"),
    (
        (
            2,
            [0.97613243589648, 0.636837951256731, 0.590412976430875],
            0.7344611211946953,
        ),
        (
            4,
            [
                0.00222796649191633,
                0.000154557123708069,
                0.0000685551017286384,
                0.0000277717014280389,
            ],
            0.0000836279756215821,
        ),
    ),
)
def test_official_summary_uses_three_lowest_when_at_least_three_are_exact(
    star_number: int,
    exact_mei: list[float],
    expected_mean: float,
) -> None:
    rows = []
    for index, subset_size in enumerate(SUBSET_SIZES):
        has_exact = index < len(exact_mei)
        rows.append(
            {
                "star": star_number,
                "subset_size": subset_size,
                "job_metric_valid": True,
                "exact_l10_observed": has_exact,
                "spatial_resolution_status": (
                    "exact_upward_crossing_observed"
                    if has_exact
                    else "right_censored_beyond_measured_period_range"
                ),
                "mei_status": "exact" if has_exact else "not_estimable",
                "mei": exact_mei[index] if has_exact else None,
                "gross_error_count": 0,
                "raw_gross_error_count": 0,
            }
        )
    summary = star_summaries(rows)[0]
    assert summary["official_mean_three_lowest_mei_valid"] is True
    assert summary["official_mean_three_lowest_mei"] == pytest.approx(expected_mean)


def test_first_upward_crossing_returns_first_not_later_crossing() -> None:
    # Three roots at 20, 40, 60; the slope is positive at 20 and 60.
    fit = Polynomial.fromroots([20.0, 40.0, 60.0]) * 1.0e-5
    assert first_upward_crossing(
        fit, threshold=0.0, lower=10.0, upper=70.0
    ) == pytest.approx(20.0, abs=1.0e-8)


def test_independent_grid5_green_lagrange_eyy_for_linear_fields() -> None:
    rows = np.arange(-2, 3, dtype=np.float64)[:, None]
    u = np.tile(0.02 * rows, (1, 11))
    v = np.tile(0.04 * rows, (1, 11))
    derived = independent_grid5_central_green_lagrange_eyy(u, v)
    expected = 0.5 * (0.02**2 + 1.04**2 - 1.0)
    # The product intentionally differentiates float32-equivalent displacement.
    assert derived == pytest.approx(np.full(11, expected), abs=2.0e-9)


def _fixture_product_x(
    star_number: int,
    subset_size: int,
    *,
    edge_columns: int = 4,
) -> range:
    star = STARS[star_number]
    half = subset_size // 2
    return range(
        half + edge_columns,
        star.width_px - half - edge_columns,
    )


def _fixture_jobs(
    *,
    stars: tuple[int, ...],
    subsets: tuple[int, ...],
    strain_profile: str = "affine",
    edge_columns: int = 4,
) -> list[dict]:
    jobs = planned_jobs(
        stars=stars,
        subsets=subsets,
        strain_profile=strain_profile,
    )
    for job in jobs:
        freeze_job_evaluation_support(
            job,
            _fixture_product_x(
                int(job["star"]),
                int(job["subset_size"]),
                edge_columns=edge_columns,
            ),
        )
        rows = 5 if strain_profile == "grid5" else 1
        job["product_support_probe"] = {
            "backend": "fixture",
            "grid_shape": [rows, job["product_grid_point_count_per_pair"]],
            "analysis_rows": rows,
            "coordinate_source": "opencv_backend._poi0",
            "measured_before_target_analysis": True,
            "resolved_worker_count": 1,
        }
    return jobs


def _current_plan(jobs: list[dict]) -> dict:
    nominal = sum(
        job["planned_point_count_per_pair"] * len(job["pairs"]) for job in jobs
    )
    product = sum(
        job["product_grid_point_count_per_pair"] * len(job["pairs"])
        for job in jobs
    )
    catalog = json.loads((SUITE / "source_catalog.json").read_text(encoding="utf-8"))
    catalog_by_set = {row["set_id"]: row for row in catalog["assets"]}
    selected_stars = sorted({int(job["star"]) for job in jobs})
    archives = {}
    member_records = {}
    for star_number in selected_stars:
        star = STARS[star_number]
        asset = catalog_by_set[star.set_id]
        archives[str(star_number)] = {
            "path": str(SUITE / "work" / asset["relative_archive_path"]),
            "bytes": asset["archive_bytes"],
            "sha256": asset["archive_sha256"],
        }
        catalog_members = {row["path"]: row for row in asset["members"]}
        roles = {
            "reference": star.reference_member,
            "deformed": star.deformed_member,
        }
        if star.noise_member is not None:
            roles["noise_floor"] = star.noise_member
        member_records[str(star_number)] = {
            role: {
                "member": catalog_members[name]["path"],
                "decoded_shape": catalog_members[name]["shape"],
                "decoded_dtype": catalog_members[name]["dtype"],
                "decoded_pixel_sha256": catalog_members[name]["pixel_sha256"],
            }
            for role, name in roles.items()
        }
    return {
        "schema": PLAN_SCHEMA,
        "evidence_stage": "development_pilot",
        "environment": {},
        "official_input_archives": archives,
        "official_input_members": member_records,
        "full_official_star_selection": False,
        "full_official_subset_selection": False,
        "point_support_accounting": {
            "nominal_roi_subset_point_count": nominal,
            "product_grid_point_count": product,
            "preanalysis_image_edge_excluded_point_count": nominal - product,
        },
        "jobs": jobs,
    }


def _write_campaign_summary(
    run_dir: Path,
    plan: dict,
    *,
    failed_pairs: set[tuple[str, str]] | None = None,
) -> None:
    failed_pairs = failed_pairs or set()
    records = [
        {
            "job_id": str(job["job_id"]),
            "pair": str(pair),
            "status": (
                "failed"
                if (str(job["job_id"]), str(pair)) in failed_pairs
                else "completed"
            ),
        }
        for job in plan["jobs"]
        for pair in job["pairs"]
    ]
    summary = {
        "schema": RUN_SUMMARY_SCHEMA,
        "evidence_stage": plan["evidence_stage"],
        "campaign_plan_sha256": sha256_file(run_dir / "campaign_plan.json"),
        "planned_job_count": len(plan["jobs"]),
        "planned_pair_count": len(records),
        "completed_pair_count": sum(row["status"] == "completed" for row in records),
        "failed_pair_count": sum(row["status"] == "failed" for row in records),
        "point_support_accounting": plan["point_support_accounting"],
        "pair_records": records,
    }
    (run_dir / "campaign_run_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )


def _fake_pair(star_number: int = 1, subset_size: int = 29):
    star = STARS[star_number]
    settings = fixed_settings(star, subset_size)
    support = horizontal_evaluation_support(
        star,
        subset_size,
        settings,
        _fixture_product_x(star_number, subset_size),
    )
    ref_x = np.arange(
        support["evaluated_first_x_px"],
        support["evaluated_last_x_px"] + 1,
        dtype=np.float64,
    )[None, :]
    ref_y = np.full_like(ref_x, star.height_px // 2)
    period = period_from_paper_x(
        ref_x + 1.0, width_px=star.width_px, period_max_px=star.period_max_px
    )
    v = np.clip((period - 20.0) / 200.0, 0.0, star.true_amplitude)
    arrays = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "tracked_x": ref_x.copy(),
        "tracked_y": ref_y + v,
        "u": np.zeros_like(ref_x),
        "v": v,
        "correlation_zncc": np.ones_like(ref_x),
        "eyy": np.zeros_like(ref_x),
        "affine_dvdy": np.zeros_like(ref_x),
    }
    record = {
        "schema": PAIR_SCHEMA,
        "settings": settings,
        "planned_point_count": support[
            "nominal_roi_subset_point_count_per_pair"
        ],
        "product_grid_point_count": support["product_grid_point_count_per_pair"],
        "evaluation_support": support,
        "analysis": {
            "coordinate_source": "opencv_backend._poi0",
            "truth_period_coordinate": "ref_x_plus_one_not_tracked_x",
            "strain_from_affine": star.quantity == "strain",
        },
    }
    return record, arrays


def _fake_current_grid5_strain_pair(
    subset_size: int = 29,
    *,
    star_number: int = 3,
):
    star = STARS[star_number]
    settings = fixed_settings(star, subset_size, "grid5")
    support = horizontal_evaluation_support(
        star,
        subset_size,
        settings,
        _fixture_product_x(star_number, subset_size),
    )
    x = np.arange(
        support["evaluated_first_x_px"],
        support["evaluated_last_x_px"] + 1,
        dtype=np.float64,
    )
    ref_x_grid5 = np.tile(x, (5, 1))
    ref_y_grid5 = np.tile(np.arange(248, 253, dtype=np.float64)[:, None], (1, x.size))
    row_offset = np.arange(-2, 3, dtype=np.float64)[:, None]
    ideal_u_grid5 = np.tile(0.002 * row_offset, (1, x.size))
    ideal_v_grid5 = np.tile(0.02 * row_offset, (1, x.size))
    u_grid5 = ideal_u_grid5.astype(np.float32).astype(np.float64)
    v_grid5 = ideal_v_grid5.astype(np.float32).astype(np.float64)
    tracked_x_grid5 = (ref_x_grid5 + ideal_u_grid5).astype(
        np.float32
    ).astype(np.float64)
    tracked_y_grid5 = (ref_y_grid5 + ideal_v_grid5).astype(
        np.float32
    ).astype(np.float64)
    eyy = independent_grid5_central_green_lagrange_eyy(u_grid5, v_grid5)[None, :]
    arrays = {
        "ref_x": ref_x_grid5[2:3, :],
        "ref_y": ref_y_grid5[2:3, :],
        "tracked_x": tracked_x_grid5[2:3, :],
        "tracked_y": tracked_y_grid5[2:3, :],
        "u": u_grid5[2:3, :],
        "v": v_grid5[2:3, :],
        "correlation_zncc": np.ones((1, x.size), dtype=np.float64),
        "eyy": eyy,
        "affine_dvdy": np.full((1, x.size), np.nan, dtype=np.float64),
        "u_nmt": u_grid5[2:3, :].copy(),
        "v_nmt": v_grid5[2:3, :].copy(),
        "eyy_nmt": eyy.copy(),
        "nmt_outlier_mask": np.zeros((1, x.size), dtype=np.uint8),
        "ref_x_grid5": ref_x_grid5,
        "ref_y_grid5": ref_y_grid5,
        "tracked_x_grid5": tracked_x_grid5,
        "tracked_y_grid5": tracked_y_grid5,
        "u_grid5": u_grid5,
        "v_grid5": v_grid5,
        "correlation_zncc_grid5": np.ones((5, x.size), dtype=np.float64),
        "u_nmt_grid5": u_grid5.copy(),
        "v_nmt_grid5": v_grid5.copy(),
        "nmt_outlier_mask_grid5": np.zeros((5, x.size), dtype=np.uint8),
    }
    record = {
        "schema": PAIR_SCHEMA,
        "settings": settings,
        "planned_point_count": support[
            "nominal_roi_subset_point_count_per_pair"
        ],
        "product_grid_point_count": support["product_grid_point_count_per_pair"],
        "evaluation_support": support,
        "analysis": {
            "coordinate_source": "opencv_backend._poi0",
            "truth_period_coordinate": "ref_x_plus_one_not_tracked_x",
            "strain_from_affine": False,
            "analysis_grid_rows": 5,
            "saved_central_grid_row": 2,
            "roi_xywh": [0, 234, star.width_px, 33],
            "nmt_applied": True,
            "full_grid_displacement_saved": True,
            "full_grid_saved_row_count": 5,
        },
    }
    return record, arrays


def test_current_grid5_contract_rederives_raw_and_nmt_central_eyy() -> None:
    record, arrays = _fake_current_grid5_strain_pair()
    row = score_raw_pair(
        record,
        arrays,
        star_number=3,
        subset_size=29,
        pair="deformed",
    )
    audit = row["grid5_storage_and_strain_audit"]
    assert audit["full_five_row_storage_available"] is True
    assert audit["strain_rederivation_verified"] is True
    assert audit["raw_eyy_max_abs_difference"] == pytest.approx(0.0, abs=1.0e-12)
    assert audit["nmt_eyy_max_abs_difference"] == pytest.approx(0.0, abs=1.0e-12)


def test_current_score_schema_records_float32_coordinate_contract() -> None:
    assert c2_scorer.SCORE_SCHEMA == "shinari/idics-challenge2-score/5"


def test_grid5_coordinate_contract_accepts_long_image_float32_rounding() -> None:
    reference = np.array([[3001.0]], dtype=np.float64)
    ideal_displacement = np.array([[-0.493042]], dtype=np.float64)
    saved_displacement = ideal_displacement.astype(np.float32).astype(np.float64)
    saved_tracked = (reference + ideal_displacement).astype(np.float32).astype(
        np.float64
    )
    reconstruction_difference_px = float(
        np.abs(saved_tracked - (reference + saved_displacement))[0, 0]
    )

    # At x > 2048 px, separate float32 rounding of tracked coordinates
    # and displacement can produce a reconstruction residual above 0.0001 px.
    assert reconstruction_difference_px > 1.0e-4
    c2_scorer._validate_float32_coordinate_reconstruction(
        saved_tracked,
        reference,
        saved_displacement,
        axis_name="x",
    )


@pytest.mark.parametrize(
    ("ideal_displacement_value", "expected_residual_sign"),
    [(-0.00006, 1.0), (0.00012, -1.0)],
)
def test_grid5_coordinate_contract_accepts_both_rounding_sides_at_2048(
    ideal_displacement_value: float,
    expected_residual_sign: float,
) -> None:
    reference = np.array([[2048.0]], dtype=np.float64)
    ideal_displacement = np.array(
        [[ideal_displacement_value]], dtype=np.float64
    )
    saved_displacement = ideal_displacement.astype(np.float32).astype(np.float64)
    saved_tracked = (reference + ideal_displacement).astype(np.float32).astype(
        np.float64
    )
    residual = float((saved_tracked - (reference + saved_displacement))[0, 0])

    assert saved_tracked[0, 0] == 2048.0
    assert residual * expected_residual_sign > 0.0
    c2_scorer._validate_float32_coordinate_reconstruction(
        saved_tracked,
        reference,
        saved_displacement,
        axis_name="x",
    )


def test_grid5_coordinate_contract_rejects_impossible_2048_boundary_pair() -> None:
    reference = np.array([[2048.0]], dtype=np.float64)
    saved_tracked = np.array([[2048.0]], dtype=np.float64)
    saved_displacement = np.array([[-0.0001220703125]], dtype=np.float64)

    with pytest.raises(
        RawContractError,
        match="tracked x differs from reference plus displacement",
    ):
        c2_scorer._validate_float32_coordinate_reconstruction(
            saved_tracked,
            reference,
            saved_displacement,
            axis_name="x",
        )


def test_grid5_coordinate_contract_rejects_incompatible_ties_to_even() -> None:
    reference = np.array([[5.0]], dtype=np.float64)
    saved_tracked = np.array(
        [[np.float32(2.818688)]], dtype=np.float64
    )
    saved_displacement = np.array(
        [[np.float32(-2.1813118)]], dtype=np.float64
    )
    tracked32 = np.float32(saved_tracked[0, 0])
    displacement32 = np.float32(saved_displacement[0, 0])
    difference = abs(
        float(saved_tracked[0, 0] - (reference[0, 0] + saved_displacement[0, 0]))
    )
    rounding_only_limit = 0.5 * (
        float(np.nextafter(tracked32, np.float32(np.inf)) - tracked32)
        + float(
            displacement32
            - np.nextafter(displacement32, np.float32(-np.inf))
        )
    )

    # The two rounding cells touch at one value, but that tie rounds to the
    # preceding displacement rather than to saved_displacement.
    assert difference == rounding_only_limit
    with pytest.raises(
        RawContractError,
        match="tracked x differs from reference plus displacement",
    ):
        c2_scorer._validate_float32_coordinate_reconstruction(
            saved_tracked,
            reference,
            saved_displacement,
            axis_name="x",
        )


def test_grid5_coordinate_contract_accepts_compatible_ties_to_even() -> None:
    tracked32 = np.float32(3.0)
    displacement32 = np.float32(1.0)
    tracked_touch = 0.5 * (
        float(tracked32)
        + float(np.nextafter(tracked32, np.float32(np.inf)))
    )
    displacement_touch = 0.5 * (
        float(np.nextafter(displacement32, np.float32(-np.inf)))
        + float(displacement32)
    )
    reference = np.array(
        [[tracked_touch - displacement_touch]], dtype=np.float64
    )
    saved_tracked = np.array([[tracked32]], dtype=np.float64)
    saved_displacement = np.array([[displacement32]], dtype=np.float64)
    difference = abs(
        float(saved_tracked[0, 0] - (reference[0, 0] + saved_displacement[0, 0]))
    )
    rounding_only_limit = 0.5 * (
        float(np.nextafter(tracked32, np.float32(np.inf)) - tracked32)
        + float(
            displacement32
            - np.nextafter(displacement32, np.float32(-np.inf))
        )
    )

    # Both stored float32 values have an even low bit, so their shared
    # midpoint rounds back to both recorded outputs.
    assert difference == rounding_only_limit
    c2_scorer._validate_float32_coordinate_reconstruction(
        saved_tracked,
        reference,
        saved_displacement,
        axis_name="x",
    )


def test_grid5_coordinate_contract_accepts_exact_overlap_near_margin() -> None:
    reference = np.array([[2048.0]], dtype=np.float64)
    saved_tracked = np.array([[2048.0]], dtype=np.float64)
    saved_displacement = np.array([[-0.00006103515625]], dtype=np.float64)
    tracked32 = np.float32(saved_tracked[0, 0])
    displacement32 = np.float32(saved_displacement[0, 0])
    reconstructed = reference[0, 0] + saved_displacement[0, 0]
    difference = abs(float(saved_tracked[0, 0] - reconstructed))
    rounding_only_limit = 0.5 * (
        float(
            tracked32
            - np.nextafter(tracked32, np.float32(-np.inf))
        )
        + float(np.nextafter(displacement32, np.float32(np.inf)) - displacement32)
    )
    boundary_comparison_margin = (
        4.0
        * np.finfo(np.float64).eps
        * max(1.0, abs(reconstructed), abs(float(saved_tracked[0, 0])))
    )

    # Exact rational endpoints have a positive overlap even though ordinary
    # float64 arithmetic places it within the addition-error margin.
    assert (
        0.0
        < rounding_only_limit - difference
        <= boundary_comparison_margin
    )
    c2_scorer._validate_float32_coordinate_reconstruction(
        saved_tracked,
        reference,
        saved_displacement,
        axis_name="x",
    )


def test_grid5_coordinate_contract_skips_unmeasured_points_without_warnings() -> None:
    reference = np.array([[3001.0, 3002.0]], dtype=np.float64)
    ideal_displacement = np.array([[np.nan, -0.493042]], dtype=np.float64)
    saved_displacement = ideal_displacement.astype(np.float32).astype(np.float64)
    saved_tracked = (reference + ideal_displacement).astype(np.float32).astype(
        np.float64
    )

    with np.errstate(all="raise"):
        c2_scorer._validate_float32_coordinate_reconstruction(
            saved_tracked,
            reference,
            saved_displacement,
            axis_name="x",
        )


@pytest.mark.parametrize(
    ("field", "infinite_value"),
    [
        ("tracked", np.inf),
        ("tracked", -np.inf),
        ("displacement", np.inf),
        ("displacement", -np.inf),
    ],
)
def test_grid5_coordinate_contract_rejects_infinity_without_warnings(
    field: str,
    infinite_value: float,
) -> None:
    reference = np.array([[2048.0]], dtype=np.float64)
    saved_tracked = np.array([[2048.0]], dtype=np.float64)
    saved_displacement = np.array([[0.0]], dtype=np.float64)
    if field == "tracked":
        saved_tracked[0, 0] = infinite_value
    else:
        saved_displacement[0, 0] = infinite_value

    with np.errstate(all="raise"), pytest.raises(
        RawContractError,
        match="contains infinity",
    ):
        c2_scorer._validate_float32_coordinate_reconstruction(
            saved_tracked,
            reference,
            saved_displacement,
            axis_name="x",
        )


def test_grid5_coordinate_contract_rejects_non_float32_expanded_value() -> None:
    reference = np.array([[3001.0]], dtype=np.float64)
    ideal_displacement = np.array([[-0.493042]], dtype=np.float64)
    saved_displacement = ideal_displacement.astype(np.float32).astype(np.float64)
    saved_tracked = (reference + ideal_displacement).astype(np.float32).astype(
        np.float64
    )
    non_product_tracked = saved_tracked + 1.0e-8

    with pytest.raises(RawContractError, match="exact float32-expanded"):
        c2_scorer._validate_float32_coordinate_reconstruction(
            non_product_tracked,
            reference,
            saved_displacement,
            axis_name="x",
        )


@pytest.mark.parametrize(
    ("axis_name", "reference_value"),
    [("x", 3001.0), ("y", 250.0)],
)
def test_grid5_coordinate_contract_rejects_true_coordinate_mismatch(
    axis_name: str,
    reference_value: float,
) -> None:
    reference = np.array([[reference_value]], dtype=np.float64)
    ideal_displacement = np.array([[-0.493042]], dtype=np.float64)
    saved_displacement = ideal_displacement.astype(np.float32).astype(np.float64)
    saved_tracked = (reference + ideal_displacement).astype(np.float32)
    tampered_tracked = (saved_tracked + np.float32(0.01)).astype(np.float64)

    with pytest.raises(
        RawContractError,
        match=f"tracked {axis_name} differs from reference plus displacement",
    ):
        c2_scorer._validate_float32_coordinate_reconstruction(
            tampered_tracked,
            reference,
            saved_displacement,
            axis_name=axis_name,
        )


def test_current_grid5_contract_rejects_saved_eyy_not_derived_from_u_v() -> None:
    record, arrays = _fake_current_grid5_strain_pair()
    arrays["eyy"][0, 100] += 1.0e-3
    with pytest.raises(RawContractError, match="re-derived raw grid5 Eyy differs"):
        score_raw_pair(
            record,
            arrays,
            star_number=3,
            subset_size=29,
            pair="deformed",
        )


def test_legacy_grid5_central_only_record_is_scored_with_explicit_constraint() -> None:
    record, arrays = _fake_current_grid5_strain_pair()
    record["schema"] = "shinari/idics-challenge2-raw-pair/1"
    for name in tuple(arrays):
        if name.endswith("_grid5"):
            arrays.pop(name)
    row = score_raw_pair(
        record,
        arrays,
        star_number=3,
        subset_size=29,
        pair="deformed",
    )
    audit = row["grid5_storage_and_strain_audit"]
    assert audit["full_five_row_storage_available"] is False
    assert audit["strain_rederivation_verified"] is False
    assert "legacy raw schema" in audit["development_pilot_reproducibility_constraint"]


def test_scorer_rejects_tracked_grid_as_truth_coordinate() -> None:
    record, arrays = _fake_pair()
    record["analysis"]["coordinate_source"] = "DICResult.grid_x"
    with pytest.raises(RawContractError, match="backend _poi0"):
        score_raw_pair(
            record,
            arrays,
            star_number=1,
            subset_size=29,
            pair="deformed",
        )


def test_completed_pair_with_missing_raw_is_process_failure(tmp_path: Path) -> None:
    jobs = _fixture_jobs(stars=(2,), subsets=(29,))
    plan = _current_plan(jobs)
    plan_path = tmp_path / "campaign_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = sha256_file(plan_path)
    _write_campaign_summary(tmp_path, plan)
    record, arrays = _fake_pair(star_number=2, subset_size=29)

    def fake_loader(path, observed_plan_sha, job, pair):
        assert observed_plan_sha == plan_sha
        if pair == "noise_floor":
            raise RawContractError("intentionally missing noise pair")
        return record, arrays

    with pytest.raises(RawContractError, match="missing noise pair"):
        score_campaign(tmp_path, raw_loader=fake_loader)


def test_completed_pair_with_tampered_raw_is_process_failure(tmp_path: Path) -> None:
    jobs = _fixture_jobs(stars=(1,), subsets=(29,))
    plan = _current_plan(jobs)
    plan_path = tmp_path / "campaign_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = sha256_file(plan_path)
    _write_campaign_summary(tmp_path, plan)

    def fake_loader(path, observed_plan_sha, job, pair):
        assert observed_plan_sha == plan_sha
        raise RawContractError("raw NPZ file SHA-256 differs")

    with pytest.raises(RawContractError, match="SHA-256 differs"):
        score_campaign(tmp_path, raw_loader=fake_loader)


def test_runner_recorded_failed_pair_remains_in_pair_and_point_denominators(
    tmp_path: Path,
) -> None:
    jobs = _fixture_jobs(stars=(1,), subsets=(29,))
    plan = _current_plan(jobs)
    plan_path = tmp_path / "campaign_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = sha256_file(plan_path)
    job = jobs[0]
    failed_key = (str(job["job_id"]), "deformed")
    _write_campaign_summary(tmp_path, plan, failed_pairs={failed_key})
    member_identities = plan["official_input_members"]["1"]
    raw_record = {
        "schema": PAIR_SCHEMA,
        "campaign_plan_sha256": plan_sha,
        "job_id": job["job_id"],
        "star": 1,
        "pair": "deformed",
        "subset_size": 29,
        "planned_point_count": job["planned_point_count_per_pair"],
        "product_grid_point_count": job["product_grid_point_count_per_pair"],
        "evaluation_support": job["evaluation_support"],
        "settings": job["settings"],
        "environment": plan["environment"],
        "official_archive": plan["official_input_archives"]["1"],
        "inputs": {
            "reference": member_identities["reference"],
            "target": member_identities["deformed"],
        },
        "status": "failed",
        "failure": {
            "exception_type": "RuntimeError",
            "message": "product analysis failed",
            "traceback": "fixture traceback",
        },
    }
    record_path = tmp_path / "raw" / job["job_id"] / "deformed" / "record.json"
    record_path.parent.mkdir(parents=True)
    record_path.write_text(json.dumps(raw_record), encoding="utf-8")

    score = score_campaign(tmp_path)
    planned_points_per_pair = STARS[1].width_px - 29 + 1
    product_grid_points_per_pair = planned_points_per_pair - 8
    assert score["denominators"]["planned_pair_count"] == 1
    assert score["denominators"]["planned_point_count"] == planned_points_per_pair
    assert score["denominators"]["product_grid_point_count"] == (
        product_grid_points_per_pair
    )
    assert score["denominators"][
        "preanalysis_image_edge_excluded_point_count"
    ] == 8
    assert score["outcomes"]["failed_pair_metric_count"] == 1
    failed_row = score["pair_metrics"][0]
    assert failed_row["valid_point_count"] == 0
    assert failed_row["failed_point_count"] == planned_points_per_pair
    assert score["outcomes"]["failed_point_count"] == planned_points_per_pair
    assert len(score["pair_metrics"]) == 1


def test_grid5_campaign_selects_raw_and_nmt_fields_for_separate_profiles(
    tmp_path: Path,
) -> None:
    jobs = _fixture_jobs(
        stars=(5,),
        subsets=(29,),
        strain_profile="grid5",
    )
    plan = _current_plan(jobs)
    plan_path = tmp_path / "campaign_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = sha256_file(plan_path)
    _write_campaign_summary(tmp_path, plan)
    record, arrays = _fake_pair(star_number=5, subset_size=29)
    record["settings"] = jobs[0]["settings"]
    record["analysis"].update(
        {
            "nmt_applied": True,
            "analysis_grid_rows": 5,
            "saved_central_grid_row": 2,
            "roi_xywh": [0, 234, 4000, 33],
        }
    )
    arrays["u_nmt"] = arrays["u"].copy()
    arrays["v_nmt"] = arrays["v"] + 0.01
    arrays["eyy_nmt"] = arrays["eyy"].copy()
    arrays["nmt_outlier_mask"] = np.zeros_like(arrays["u"], dtype=bool)

    def fake_loader(path, observed_plan_sha, job, pair):
        assert observed_plan_sha == plan_sha
        return record, arrays

    score = score_campaign(tmp_path, raw_loader=fake_loader)
    assert score["default_scoring_profile"] == "gui_default_correction_off"
    assert score["available_scoring_profiles"] == [
        "gui_default_correction_off",
        "user_enabled_nmt_correction",
    ]
    assert score["pair_metrics"][0]["selected_field"] == "v"
    default_profile = score["profile_scores"]["gui_default_correction_off"]
    assert default_profile["correction_checkbox_gui_default"] is True
    assert default_profile["entire_analysis_profile_is_product_default"] is False
    assert (
        score["profile_scores"]["user_enabled_nmt_correction"]["pair_metrics"][0][
            "selected_field"
        ]
        == "v_nmt"
    )


def test_low_zncc_and_nan_points_stay_in_point_denominator() -> None:
    record, arrays = _fake_pair()
    arrays["correlation_zncc"][0, 0] = 0.49
    arrays["v"][0, 1] = np.nan
    row = score_raw_pair(
        record,
        arrays,
        star_number=1,
        subset_size=29,
        pair="deformed",
    )
    assert row["planned_point_count"] == arrays["v"].size + 8
    assert row["product_grid_point_count"] == arrays["v"].size
    assert row["preanalysis_image_edge_excluded_point_count"] == 8
    assert row["postanalysis_invalid_point_count"] == 2
    assert row["failed_point_count"] == 10
    assert row["valid_point_count"] + row["failed_point_count"] == row["planned_point_count"]


def test_l10_fit_value_error_remains_a_scientific_metric_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record, arrays = _fake_pair(star_number=1, subset_size=29)

    def fail_fit(*args, **kwargs):
        raise ValueError("fixture numerical fit failure")

    monkeypatch.setattr(Polynomial, "fit", fail_fit)
    row = score_raw_pair(
        record,
        arrays,
        star_number=1,
        subset_size=29,
        pair="deformed",
    )

    assert row["metric_valid"] is False
    assert row["valid_point_count"] > 0
    assert row["metric_failure"] == "ValueError: fixture numerical fit failure"


def test_fixture_product_support_deficit_remains_in_nominal_point_denominator() -> None:
    record, arrays = _fake_pair(star_number=1, subset_size=29)
    row = score_raw_pair(
        record,
        arrays,
        star_number=1,
        subset_size=29,
        pair="deformed",
    )
    assert row["nominal_roi_subset_point_count"] == 1972
    assert row["product_grid_point_count"] == 1964
    assert row["preanalysis_image_edge_excluded_point_count"] == 8
    assert row["postanalysis_invalid_point_count"] == 0
    assert row["valid_point_count"] == 1964
    assert row["failed_point_count"] == 8
    assert row["product_grid_valid_fraction"] == 1.0
    assert row["valid_fraction"] == pytest.approx(1964 / 1972)


@pytest.mark.parametrize("tampered_field", ("support", "product_count"))
def test_current_raw_support_and_product_counts_are_tamper_evident(
    tampered_field: str,
) -> None:
    record, arrays = _fake_pair(star_number=1, subset_size=29)
    record = copy.deepcopy(record)
    if tampered_field == "support":
        record["evaluation_support"][
            "product_grid_point_count_per_pair"
        ] += 1
    else:
        record["product_grid_point_count"] += 1

    with pytest.raises(RawContractError):
        score_raw_pair(
            record,
            arrays,
            star_number=1,
            subset_size=29,
            pair="deformed",
        )


def test_legacy_raw_without_support_keeps_its_original_full_coordinates() -> None:
    star_number = 1
    subset_size = 29
    record, current_arrays = _fake_pair(
        star_number=star_number,
        subset_size=subset_size,
    )
    record["schema"] = "shinari/idics-challenge2-raw-pair/2"
    record.pop("evaluation_support")
    record.pop("product_grid_point_count")

    star = STARS[star_number]
    half = subset_size // 2
    ref_x = np.arange(half, star.width_px - half, dtype=np.float64)[None, :]
    ref_y = np.full_like(ref_x, star.height_px // 2)
    period = period_from_paper_x(
        ref_x + 1.0,
        width_px=star.width_px,
        period_max_px=star.period_max_px,
    )
    v = np.clip((period - 20.0) / 200.0, 0.0, star.true_amplitude)
    legacy_arrays = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "tracked_x": ref_x.copy(),
        "tracked_y": ref_y + v,
        "u": np.zeros_like(ref_x),
        "v": v,
        "correlation_zncc": np.ones_like(ref_x),
        "eyy": np.zeros_like(ref_x),
        "affine_dvdy": np.zeros_like(ref_x),
    }
    row = score_raw_pair(
        record,
        legacy_arrays,
        star_number=star_number,
        subset_size=subset_size,
        pair="deformed",
    )
    assert row["planned_point_count"] == 1972
    assert row["product_grid_point_count"] == 1972
    assert row["preanalysis_image_edge_excluded_point_count"] == 0

    with pytest.raises(RawContractError, match="reference x coordinates"):
        score_raw_pair(
            record,
            current_arrays,
            star_number=star_number,
            subset_size=subset_size,
            pair="deformed",
        )


def test_whole_pair_failure_preserves_nominal_product_preexcluded_identity() -> None:
    job = _fixture_jobs(
        stars=(1,),
        subsets=(29,),
        strain_profile="grid5",
    )[0]
    row = _failed_pair_row(job, "deformed", "synthetic whole-pair failure")

    assert row["planned_point_count"] == 1972
    assert row["product_grid_point_count"] == 1964
    assert row["preanalysis_image_edge_excluded_point_count"] == 8
    assert row["postanalysis_invalid_point_count"] == 1964
    assert row["valid_point_count"] == 0
    assert row["failed_point_count"] == 1972
    assert row["planned_point_count"] == (
        row["preanalysis_image_edge_excluded_point_count"]
        + row["postanalysis_invalid_point_count"]
    )


def _write_current_raw_fixture(
    root: Path,
) -> tuple[Path, str, dict, dict, dict[str, np.ndarray]]:
    pair = "deformed"
    job = _fixture_jobs(stars=(1,), subsets=(29,))[0]
    plan = _current_plan([job])
    record, arrays = _fake_pair(star_number=1, subset_size=29)
    plan_sha = "a" * 64
    environment = {"fixture": "environment"}
    official_archive = plan["official_input_archives"]["1"]
    official_members = plan["official_input_members"]["1"]
    pair_dir = root / "raw" / job["job_id"] / pair
    pair_dir.mkdir(parents=True)
    field_path = pair_dir / "field.npz"
    np.savez_compressed(field_path, **arrays)
    record.update(
        {
            "campaign_plan_sha256": plan_sha,
            "job_id": job["job_id"],
            "star": 1,
            "pair": pair,
            "subset_size": 29,
            "status": "completed",
            "environment": environment,
            "official_archive": official_archive,
            "inputs": {
                "reference": dict(official_members["reference"]),
                "target": dict(official_members["deformed"]),
            },
            "field_file": str(field_path.resolve()),
            "field_file_sha256": sha256_file(field_path),
            "array_sha256": {
                name: array_sha256(value) for name, value in arrays.items()
            },
        }
    )
    record["analysis"]["grid_shape"] = [
        1,
        job["product_grid_point_count_per_pair"],
    ]
    record["analysis"]["backend"] = job["product_support_probe"]["backend"]
    record_path = pair_dir / "record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    scoring_job = {
        **job,
        "_campaign_plan_schema": PLAN_SCHEMA,
        "_campaign_environment": environment,
        "_official_archive": official_archive,
        "_official_members": official_members,
    }
    return record_path, plan_sha, scoring_job, record, arrays


def test_current_plan_rejects_legacy_raw_pair_even_if_fields_look_compatible(
    tmp_path: Path,
) -> None:
    record_path, plan_sha, job, record, _ = _write_current_raw_fixture(tmp_path)
    record["schema"] = "shinari/idics-challenge2-raw-pair/3"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RawContractError, match="cannot contain a legacy"):
        _load_raw_pair(record_path, plan_sha, job, "deformed")


def test_legacy_plan_rejects_current_raw_pair_even_if_fields_look_compatible(
    tmp_path: Path,
) -> None:
    record_path, plan_sha, job, _, _ = _write_current_raw_fixture(tmp_path)
    job["_campaign_plan_schema"] = "shinari/idics-challenge2-campaign-plan/2"

    with pytest.raises(RawContractError, match="cannot contain a current"):
        _load_raw_pair(record_path, plan_sha, job, "deformed")


def test_current_raw_field_must_be_the_write_once_npz_beside_record(
    tmp_path: Path,
) -> None:
    record_path, plan_sha, job, record, arrays = _write_current_raw_fixture(tmp_path)
    outside = tmp_path / "outside.npz"
    np.savez_compressed(outside, **arrays)
    record["field_file"] = str(outside.resolve())
    record["field_file_sha256"] = sha256_file(outside)
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RawContractError, match="beside its record"):
        _load_raw_pair(record_path, plan_sha, job, "deformed")


@pytest.mark.parametrize(
    "tamper",
    ("environment", "target", "target_pixel_hash", "probe_shape"),
)
def test_current_raw_environment_input_and_support_probe_must_match_plan(
    tmp_path: Path,
    tamper: str,
) -> None:
    record_path, plan_sha, job, record, _ = _write_current_raw_fixture(tmp_path)
    if tamper == "environment":
        record["environment"] = {"fixture": "changed"}
        expected = "environment differs"
    elif tamper == "target":
        record["inputs"]["target"]["member"] = "wrong.tif"
        expected = "target member differs"
    elif tamper == "target_pixel_hash":
        record["inputs"]["target"]["decoded_pixel_sha256"] = "0" * 64
        expected = "target input identity differs"
    else:
        job["product_support_probe"]["grid_shape"][1] -= 1
        expected = "grid shape differs"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RawContractError, match=expected):
        _load_raw_pair(record_path, plan_sha, job, "deformed")


def test_current_raw_backend_must_match_frozen_product_support_probe(
    tmp_path: Path,
) -> None:
    record_path, plan_sha, job, record, _ = _write_current_raw_fixture(tmp_path)
    record["analysis"]["backend"] = "changed-backend"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RawContractError, match="backend differs"):
        _load_raw_pair(record_path, plan_sha, job, "deformed")


def test_legacy_raw3_support_is_read_from_saved_coordinates_not_current_policy() -> None:
    record, arrays = _fake_pair(star_number=1, subset_size=29)
    record["schema"] = "shinari/idics-challenge2-raw-pair/3"
    legacy_support = {
        key: record["evaluation_support"][key]
        for key in (
            "nominal_roi_subset_point_count_per_pair",
            "evaluated_first_x_px",
            "evaluated_last_x_px",
            "product_grid_point_count_per_pair",
            "preanalysis_image_edge_excluded_point_count_per_pair",
        )
    }
    record["evaluation_support"] = legacy_support

    row = score_raw_pair(
        record,
        arrays,
        star_number=1,
        subset_size=29,
        pair="deformed",
    )
    assert row["product_grid_point_count"] == arrays["ref_x"].size
    assert row["preanalysis_image_edge_excluded_point_count"] == 8


def test_scientific_metric_failures_do_not_become_scorer_process_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "denominators": {
            "planned_job_count": 36,
            "planned_pair_count": 60,
            "planned_point_count": 166_020,
        },
        "outcomes": {
            "valid_job_metric_count": 35,
            "failed_job_metric_count": 1,
            "valid_pair_metric_count": 59,
            "failed_pair_metric_count": 1,
            "valid_point_count": 165_900,
        },
    }
    monkeypatch.setattr(
        c2_scorer,
        "score_campaign",
        lambda run_dir, output_path=None: payload,
    )

    assert c2_scorer.main([str(tmp_path)]) == 0


def test_failed_grid5_strain_pair_is_not_legacy_storage():
    job = next(j for j in planned_jobs(strain_profile="grid5") if STARS[j["star"]].quantity == "strain")
    row = _failed_pair_row(job, "deformed", "analysis failed")
    audit = row["grid5_storage_and_strain_audit"]
    assert audit["strain_rederivation_verified"] is None
    assert audit["failure_message"] == "analysis failed"
    assert "development_pilot_reproducibility_constraint" not in audit


def test_json_writer_rejects_nonstandard_nonfinite_json(tmp_path):
    with pytest.raises(ValueError, match="JSON compliant"):
        c2_scorer.write_json_new(tmp_path / "invalid.json", {"mei": float("inf")})


@pytest.mark.parametrize("strain_profile", ("affine", "grid5"))
def test_every_job_requests_the_protocol_quadratic_shape_function(strain_profile):
    # The 2026-11-12 protocol revision analyzes every star and subset size with
    # the second-order IC-GN shape function (see the re-evaluation guide).
    jobs = planned_jobs(strain_profile=strain_profile)
    assert len(jobs) == len(STARS) * len(SUBSET_SIZES)
    for job in jobs:
        assert job["settings"]["icgn_shape"] == "quadratic"
        assert _dic_parameters(job["settings"]).icgn_shape == "quadratic"
