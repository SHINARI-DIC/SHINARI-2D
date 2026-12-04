#!/usr/bin/env python3
"""Summarize saved SHINARI results for the iDICs Challenge 2.0 images.

L10 is the spatial period at the first upward crossing of 90% amplitude
recovery by a degree-12 polynomial fit. MEI (metrological efficiency indicator)
combines noise spread with L10, using different formulas for displacement and
strain.
The dataset and assessment method are described by Reu et al. (2022),
https://doi.org/10.1007/s11340-021-00806-6; the MEI was proposed by Grediac
and Sur (2014), https://doi.org/10.1111/str.12070.
Valid points must have finite values and ZNCC (zero-mean normalized
cross-correlation) >= 0.5. This threshold and nominal-point accounting are
SHINARI evaluation choices.
Metric availability and record consistency do not indicate an accuracy pass.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.polynomial import Polynomial


HERE = Path(__file__).resolve().parent
import sys

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from challenge2_definition import (  # noqa: E402
    PAIR_NOISE,
    PAIR_SPATIAL,
    POLYNOMIAL_DEGREE,
    STARS,
    ZNCC_MIN_INCLUSIVE,
    nominal_horizontal_support,
    validate_horizontal_evaluation_support,
)


SCORE_SCHEMA = "shinari/idics-challenge2-score/5"
PAIR_SCHEMA = "shinari/idics-challenge2-raw-pair/4"
LEGACY_PAIR_SCHEMA = "shinari/idics-challenge2-raw-pair/1"
LEGACY_PAIR_SCHEMA_V2 = "shinari/idics-challenge2-raw-pair/2"
LEGACY_PAIR_SCHEMA_V3 = "shinari/idics-challenge2-raw-pair/3"
SUPPORTED_PAIR_SCHEMAS = (
    LEGACY_PAIR_SCHEMA,
    LEGACY_PAIR_SCHEMA_V2,
    LEGACY_PAIR_SCHEMA_V3,
    PAIR_SCHEMA,
)
FULL_GRID_PAIR_SCHEMAS = (LEGACY_PAIR_SCHEMA_V3, PAIR_SCHEMA)
PLAN_SCHEMA = "shinari/idics-challenge2-campaign-plan/3"
LEGACY_PLAN_SCHEMA = "shinari/idics-challenge2-campaign-plan/1"
LEGACY_PLAN_SCHEMA_V2 = "shinari/idics-challenge2-campaign-plan/2"
SUPPORTED_PLAN_SCHEMAS = (LEGACY_PLAN_SCHEMA, LEGACY_PLAN_SCHEMA_V2, PLAN_SCHEMA)
RUN_SUMMARY_SCHEMA = "shinari/idics-challenge2-run-summary/2"
LEGACY_RUN_SUMMARY_SCHEMA = "shinari/idics-challenge2-run-summary/1"
SUPPORTED_RUN_SUMMARY_SCHEMAS = (LEGACY_RUN_SUMMARY_SCHEMA, RUN_SUMMARY_SCHEMA)
PROFILE_GUI_DEFAULT = "gui_default_correction_off"
PROFILE_USER_NMT = "user_enabled_nmt_correction"


class RawContractError(ValueError):
    """A raw result does not match the planned coordinates or settings."""


class RecordedAnalysisFailure(Exception):
    """The runner wrote a valid, explicit failure record for one planned pair."""


class NoUpwardCrossing(ValueError):
    """The fitted response does not cross the cutoff inside measured support."""


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def period_from_paper_x(
    paper_x: np.ndarray | float,
    *,
    width_px: int,
    period_max_px: float,
) -> np.ndarray:
    """Return the official local period for the one-based paper coordinate.

    Challenge 2 uses two similar-looking definitions.  The Star 1--4
    footnote applies ``x`` directly, whereas Eq. (1) for Star 5/6 applies
    ``x - 1``.  Keeping the distinction here prevents an off-by-one shift in
    the short-image scores while retaining the published long-image metric.
    """

    x = np.asarray(paper_x, dtype=np.float64)
    definition = (int(width_px), float(period_max_px))
    if definition == (2000, 150.0):
        coordinate_term = x
    elif definition == (4000, 300.0):
        coordinate_term = x - 1.0
    else:
        raise ValueError(f"unsupported official period definition: {definition}")
    return 10.0 + ((float(period_max_px) - 10.0) / int(width_px)) * coordinate_term


def first_upward_crossing(
    fit: Polynomial,
    *,
    threshold: float,
    lower: float,
    upper: float,
    grid_size: int = 200_001,
) -> float:
    """Return the first low-to-high threshold crossing in the fitted curve."""

    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("invalid crossing interval")
    grid = np.linspace(lower, upper, int(grid_size), dtype=np.float64)
    residual = np.asarray(fit(grid), dtype=np.float64) - float(threshold)
    if not np.all(np.isfinite(residual)):
        raise ValueError("polynomial returned non-finite values")
    brackets = np.flatnonzero((residual[:-1] < 0.0) & (residual[1:] >= 0.0))
    if brackets.size == 0:
        raise NoUpwardCrossing("no upward cutoff crossing")
    index = int(brackets[0])
    left = float(grid[index])
    right = float(grid[index + 1])
    for _ in range(60):
        middle = 0.5 * (left + right)
        if float(fit(middle)) < threshold:
            left = middle
        else:
            right = middle
    crossing = 0.5 * (left + right)
    slope = float(fit.deriv()(crossing))
    if not math.isfinite(slope) or slope <= 0.0:
        raise ValueError("selected cutoff is not upward")
    return crossing


def _expected_reference_x(
    record: dict[str, Any], *, star_number: int, subset_size: int
) -> np.ndarray:
    star = STARS[star_number]
    declared = record.get("evaluation_support")
    raw_schema = record.get("schema")
    if declared is None:
        if record.get("schema") == PAIR_SCHEMA:
            raise RawContractError("current raw record lacks evaluation-support metadata")
        # Raw schemas 1 and 2 predate the image-edge search support record.
        # They stay readable as development-pilot results and keep their
        # original full geometric center coordinates.
        half = subset_size // 2
        return np.arange(half, star.width_px - half, dtype=np.float64)
    if not isinstance(declared, dict):
        raise RawContractError("evaluation-support metadata is not an object")
    settings = record.get("settings")
    if not isinstance(settings, dict):
        raise RawContractError("settings metadata is missing")
    if raw_schema == PAIR_SCHEMA:
        try:
            expected_support = validate_horizontal_evaluation_support(
                star,
                subset_size,
                settings,
                declared,
            )
        except ValueError as exc:
            raise RawContractError(str(exc)) from exc
        first = int(expected_support["evaluated_first_x_px"])
        last = int(expected_support["evaluated_last_x_px"])
    else:
        # Legacy schemas retain the coordinates they actually saved.  Do not
        # reinterpret their old support record through the current product
        # policy or the current support schema.
        nominal = nominal_horizontal_support(star, subset_size)
        try:
            first = int(declared["evaluated_first_x_px"])
            last = int(declared["evaluated_last_x_px"])
            product_count = int(declared["product_grid_point_count_per_pair"])
            planned_count = int(record.get("planned_point_count", product_count))
        except (KeyError, TypeError, ValueError) as exc:
            raise RawContractError("legacy support record is incomplete") from exc
        if product_count != last - first + 1:
            raise RawContractError("legacy support count differs from saved coordinate span")
        if planned_count != nominal["nominal_roi_subset_point_count_per_pair"]:
            raise RawContractError("legacy nominal denominator differs from image geometry")
        if first < nominal["geometric_subset_center_first_x_px"] or last > nominal[
            "geometric_subset_center_last_x_px"
        ]:
            raise RawContractError("legacy product support extends outside nominal geometry")
    return np.arange(first, last + 1, dtype=np.float64)


def _validate_coordinates(
    record: dict[str, Any],
    arrays: dict[str, np.ndarray],
    *,
    star_number: int,
    subset_size: int,
) -> None:
    analysis = record.get("analysis")
    if not isinstance(analysis, dict):
        raise RawContractError("analysis metadata is missing")
    if analysis.get("coordinate_source") != "opencv_backend._poi0":
        raise RawContractError("reference coordinate was not saved from backend _poi0")
    if analysis.get("truth_period_coordinate") != "ref_x_plus_one_not_tracked_x":
        raise RawContractError("truth-period coordinate contract differs")
    star = STARS[star_number]
    expected_x = _expected_reference_x(
        record, star_number=star_number, subset_size=subset_size
    )[None, :]
    expected_y = np.full(expected_x.shape, star.height_px // 2, dtype=np.float64)
    if not np.array_equal(arrays["ref_x"], expected_x):
        raise RawContractError("backend reference x coordinates differ from ordinary ROI")
    if not np.array_equal(arrays["ref_y"], expected_y):
        raise RawContractError("backend reference y coordinates differ from central row")


def independent_grid5_central_green_lagrange_eyy(
    u_grid5: np.ndarray,
    v_grid5: np.ndarray,
) -> np.ndarray:
    """Independently derive central-row Green--Lagrange Eyy from five rows.

    This does not call the product strain implementation.  It
    fits the same declared 5x5 local plane to the saved displacement samples,
    including finite-value masking and shortened x-edge windows, then applies
    the Green--Lagrange definition directly.
    """

    u = np.asarray(u_grid5, dtype=np.float32).astype(np.float64)
    v = np.asarray(v_grid5, dtype=np.float32).astype(np.float64)
    if u.ndim != 2 or u.shape != v.shape or u.shape[0] != 5:
        raise RawContractError("independent grid5 strain requires matching 5xN u/v")
    columns = u.shape[1]

    def central_dy(field: np.ndarray) -> np.ndarray:
        gradient = np.full(columns, np.nan, dtype=np.float64)
        for column in range(columns):
            first = max(0, column - 2)
            last = min(columns, column + 3)
            x_offsets = np.arange(first - column, last - column, dtype=np.float64)
            y_offsets = np.arange(-2, 3, dtype=np.float64)
            xi, eta = np.meshgrid(x_offsets, y_offsets)
            values = field[:, first:last]
            valid = np.isfinite(values)
            if np.count_nonzero(valid) < 3:
                continue
            design = np.column_stack(
                (
                    np.ones(np.count_nonzero(valid), dtype=np.float64),
                    xi[valid],
                    eta[valid],
                )
            )
            gram = design.T @ design
            if abs(float(np.linalg.det(gram))) <= 0.5:
                continue
            coefficients = np.linalg.solve(gram, design.T @ values[valid])
            gradient[column] = coefficients[2]
        return gradient

    du_dy = central_dy(u)
    dv_dy = central_dy(v)
    return 0.5 * (du_dy * du_dy + (1.0 + dv_dy) ** 2 - 1.0)


def _max_abs_finite_difference(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]))) if np.any(finite) else 0.0


def _float32_rounding_cells_share_candidate(
    tracked: np.float32,
    reference: np.float64,
    displacement: np.float32,
) -> bool:
    """Return whether both round-to-nearest-even cells share one real value."""

    tracked_previous = np.nextafter(tracked, np.float32(-np.inf))
    tracked_next = np.nextafter(tracked, np.float32(np.inf))
    displacement_previous = np.nextafter(displacement, np.float32(-np.inf))
    displacement_next = np.nextafter(displacement, np.float32(np.inf))
    if not all(
        np.isfinite(value)
        for value in (
            tracked_previous,
            tracked_next,
            displacement_previous,
            displacement_next,
        )
    ):
        return False

    def exact(value: np.float32 | np.float64) -> Fraction:
        return Fraction.from_float(float(value))

    tracked_exact = exact(tracked)
    reference_exact = exact(reference)
    displacement_exact = exact(displacement)
    tracked_lower = (
        exact(tracked_previous) + tracked_exact
    ) / 2 - reference_exact
    tracked_upper = (
        tracked_exact + exact(tracked_next)
    ) / 2 - reference_exact
    displacement_lower = (
        exact(displacement_previous) + displacement_exact
    ) / 2
    displacement_upper = (
        displacement_exact + exact(displacement_next)
    ) / 2
    common_lower = max(tracked_lower, displacement_lower)
    common_upper = min(tracked_upper, displacement_upper)
    if common_lower > common_upper:
        return False
    candidate = (common_lower + common_upper) / 2
    tracked_candidate = candidate + reference_exact

    def belongs_to_round_to_nearest_even_cell(
        value: Fraction,
        lower: Fraction,
        upper: Fraction,
        target: np.float32,
    ) -> bool:
        if lower < value < upper:
            return True
        if value != lower and value != upper:
            return False
        return int(target.view(np.uint32)) % 2 == 0

    return belongs_to_round_to_nearest_even_cell(
        candidate,
        displacement_lower,
        displacement_upper,
        displacement,
    ) and belongs_to_round_to_nearest_even_cell(
        tracked_candidate,
        tracked_lower + reference_exact,
        tracked_upper + reference_exact,
        tracked,
    )


def _validate_float32_coordinate_reconstruction(
    tracked: np.ndarray,
    reference: np.ndarray,
    displacement: np.ndarray,
    *,
    axis_name: str,
) -> None:
    """Check tracked = reference + displacement within float32 rounding only.

    The OpenCV backend independently writes the tracked coordinate and the
    displacement to float32 arrays.  The runner widens those exact values to
    float64 for storage.  The allowed residual uses the half-interval on the
    actual rounding side of each output; this matters at asymmetric power-of-two
    boundaries.  The small float64 term covers only the addition performed
    here, not product error.
    """

    tracked64 = np.asarray(tracked, dtype=np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)
    displacement64 = np.asarray(displacement, dtype=np.float64)
    if not (
        tracked64.shape == reference64.shape == displacement64.shape
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} coordinate shapes differ"
        )
    if (
        np.any(np.isinf(tracked64))
        or np.any(np.isinf(reference64))
        or np.any(np.isinf(displacement64))
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} coordinate contains infinity"
        )
    measured = ~np.isnan(displacement64)
    if not np.any(measured):
        return
    tracked_finite = tracked64[measured]
    reference_finite = reference64[measured]
    displacement_finite = displacement64[measured]
    if not (
        np.all(np.isfinite(tracked_finite))
        and np.all(np.isfinite(reference_finite))
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} differs from reference plus displacement"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        tracked32 = tracked_finite.astype(np.float32)
        displacement32 = displacement_finite.astype(np.float32)
    if (
        not np.all(np.isfinite(tracked32))
        or not np.all(np.isfinite(displacement32))
        or not np.array_equal(tracked32.astype(np.float64), tracked_finite)
        or not np.array_equal(
            displacement32.astype(np.float64), displacement_finite
        )
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} or displacement is not an "
            "exact float32-expanded product value"
        )

    reconstructed = reference_finite + displacement_finite
    difference = np.abs(tracked_finite - reconstructed)
    residual = tracked_finite - reconstructed
    residual_nonnegative = residual >= 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        tracked_previous = np.nextafter(
            tracked32, np.float32(-np.inf)
        ).astype(np.float64)
        tracked_next = np.nextafter(
            tracked32, np.float32(np.inf)
        ).astype(np.float64)
        displacement_previous = np.nextafter(
            displacement32, np.float32(-np.inf)
        ).astype(np.float64)
        displacement_next = np.nextafter(
            displacement32, np.float32(np.inf)
        ).astype(np.float64)
    tracked_rounding_interval = np.where(
        residual_nonnegative,
        tracked_finite - tracked_previous,
        tracked_next - tracked_finite,
    )
    displacement_rounding_interval = np.where(
        residual_nonnegative,
        displacement_next - displacement_finite,
        displacement_finite - displacement_previous,
    )
    if not (
        np.all(np.isfinite(tracked_rounding_interval))
        and np.all(np.isfinite(displacement_rounding_interval))
        and np.all(tracked_rounding_interval > 0.0)
        and np.all(displacement_rounding_interval > 0.0)
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} has no finite float32 rounding bound"
        )
    float64_addition_margin = (
        4.0
        * np.finfo(np.float64).eps
        * np.maximum(1.0, np.abs(reconstructed))
    )
    boundary_comparison_margin = (
        4.0
        * np.finfo(np.float64).eps
        * np.maximum.reduce(
            (
                np.ones_like(reconstructed),
                np.abs(reconstructed),
                np.abs(tracked_finite),
            )
        )
    )
    rounding_only_limit = (
        0.5 * tracked_rounding_interval
        + 0.5 * displacement_rounding_interval
    )
    near_rounding_boundary = (
        np.abs(difference - rounding_only_limit)
        <= boundary_comparison_margin
    )
    boundary_candidate_invalid = any(
        not _float32_rounding_cells_share_candidate(
            tracked32[index],
            reference_finite[index],
            displacement32[index],
        )
        for index in np.flatnonzero(near_rounding_boundary)
    )
    outside_rounding_limit = difference > (
        rounding_only_limit + float64_addition_margin
    )
    if boundary_candidate_invalid or np.any(
        outside_rounding_limit & ~near_rounding_boundary
    ):
        raise RawContractError(
            f"saved grid5 tracked {axis_name} differs from reference plus displacement"
        )


def grid5_storage_and_strain_audit(
    record: dict[str, Any],
    arrays: dict[str, np.ndarray],
    *,
    star_number: int,
    subset_size: int,
) -> dict[str, Any]:
    """Validate full five-row storage and independently reproduce central Eyy."""

    star = STARS[star_number]
    applicable = star.quantity == "strain"
    full_names = {
        "ref_x_grid5",
        "ref_y_grid5",
        "tracked_x_grid5",
        "tracked_y_grid5",
        "u_grid5",
        "v_grid5",
        "correlation_zncc_grid5",
    }
    if not full_names.issubset(arrays):
        return {
            "full_five_row_storage_available": False,
            "strain_rederivation_applicable": applicable,
            "strain_rederivation_verified": False if applicable else None,
            "development_pilot_reproducibility_constraint": (
                "legacy raw schema saved only the central row; central strain cannot be independently re-derived from this run"
                if applicable
                else "legacy raw schema saved only the central row"
            ),
        }

    expected_x_row = _expected_reference_x(
        record, star_number=star_number, subset_size=subset_size
    )
    expected_points = int(expected_x_row.size)
    expected_x = np.tile(expected_x_row, (5, 1))
    expected_y = np.tile(
        np.arange(248, 253, dtype=np.float64)[:, None], (1, expected_points)
    )
    if not np.array_equal(arrays["ref_x_grid5"], expected_x):
        raise RawContractError("saved grid5 backend reference x coordinates differ")
    if not np.array_equal(arrays["ref_y_grid5"], expected_y):
        raise RawContractError("saved grid5 backend reference y coordinates differ")
    central_pairs = (
        ("ref_x", "ref_x_grid5"),
        ("ref_y", "ref_y_grid5"),
        ("tracked_x", "tracked_x_grid5"),
        ("tracked_y", "tracked_y_grid5"),
        ("u", "u_grid5"),
        ("v", "v_grid5"),
        ("correlation_zncc", "correlation_zncc_grid5"),
    )
    for central_name, full_name in central_pairs:
        if not np.array_equal(
            arrays[central_name], arrays[full_name][2:3, :], equal_nan=True
        ):
            raise RawContractError(
                f"saved central {central_name} differs from {full_name} row 2"
            )
    _validate_float32_coordinate_reconstruction(
        arrays["tracked_x_grid5"],
        arrays["ref_x_grid5"],
        arrays["u_grid5"],
        axis_name="x",
    )
    _validate_float32_coordinate_reconstruction(
        arrays["tracked_y_grid5"],
        arrays["ref_y_grid5"],
        arrays["v_grid5"],
        axis_name="y",
    )

    audit: dict[str, Any] = {
        "full_five_row_storage_available": True,
        "strain_rederivation_applicable": applicable,
        "strain_rederivation_verified": None,
        "development_pilot_reproducibility_constraint": None,
    }
    if not applicable:
        return audit

    derived_raw = independent_grid5_central_green_lagrange_eyy(
        arrays["u_grid5"], arrays["v_grid5"]
    )
    saved_raw = np.asarray(arrays["eyy"], dtype=np.float64).ravel()
    if not np.allclose(derived_raw, saved_raw, rtol=1.0e-10, atol=1.0e-12, equal_nan=True):
        raise RawContractError("independently re-derived raw grid5 Eyy differs from saved Eyy")
    audit.update(
        {
            "strain_rederivation_verified": True,
            "raw_eyy_max_abs_difference": _max_abs_finite_difference(
                derived_raw, saved_raw
            ),
            "independent_definition": (
                "5x5 finite-value least-squares planes over saved float32-equivalent u/v; central Green-Lagrange Eyy"
            ),
        }
    )

    nmt_full_names = {"u_nmt_grid5", "v_nmt_grid5", "nmt_outlier_mask_grid5"}
    if record["settings"].get("nmt_enabled") is True:
        if not nmt_full_names.issubset(arrays):
            raise RawContractError("NMT-enabled grid5 record lacks full corrected u/v")
        if not np.array_equal(
            arrays["u_nmt"], arrays["u_nmt_grid5"][2:3, :], equal_nan=True
        ) or not np.array_equal(
            arrays["v_nmt"], arrays["v_nmt_grid5"][2:3, :], equal_nan=True
        ):
            raise RawContractError("saved central NMT u/v differs from full grid row 2")
        derived_nmt = independent_grid5_central_green_lagrange_eyy(
            arrays["u_nmt_grid5"], arrays["v_nmt_grid5"]
        )
        saved_nmt = np.asarray(arrays["eyy_nmt"], dtype=np.float64).ravel()
        if not np.allclose(
            derived_nmt, saved_nmt, rtol=1.0e-10, atol=1.0e-12, equal_nan=True
        ):
            raise RawContractError(
                "independently re-derived NMT grid5 Eyy differs from saved Eyy"
            )
        audit["nmt_eyy_max_abs_difference"] = _max_abs_finite_difference(
            derived_nmt, saved_nmt
        )
    return audit


def _point_record(
    arrays: dict[str, np.ndarray],
    selected: np.ndarray,
    zncc: np.ndarray,
    index: int,
) -> dict[str, Any]:
    return {
        "flat_index": int(index),
        "ref_x_px": float(np.asarray(arrays["ref_x"]).ravel()[index]),
        "ref_y_px": float(np.asarray(arrays["ref_y"]).ravel()[index]),
        "value": float(selected[index]),
        "zncc": float(zncc[index]),
    }


def gross_error_audit(
    arrays: dict[str, np.ndarray],
    selected: np.ndarray,
    zncc: np.ndarray,
    valid: np.ndarray,
    *,
    selected_field: str,
    true_amplitude: float,
) -> dict[str, Any]:
    """Record valid estimates outside the known synthetic amplitude range.

    The amplitude bound identifies overshoot; the SHINARI gross-error threshold
    is twice that amplitude. Neither flag identifies the cause of an error.
    This diagnostic is not an official iDICs metric, and flagged valid points
    remain in the fit and denominator.
    """

    physical = valid & (np.abs(selected) > true_amplitude)
    gross_bound = 2.0 * true_amplitude
    gross = valid & (np.abs(selected) > gross_bound)
    physical_indices = np.flatnonzero(physical)
    gross_indices = np.flatnonzero(gross)
    physical_order = physical_indices[
        np.argsort(-np.abs(selected[physical_indices]))
    ]
    gross_order = gross_indices[np.argsort(-np.abs(selected[gross_indices]))]
    return {
        "selected_field": selected_field,
        "known_true_absolute_bound": float(true_amplitude),
        "known_true_range": [-float(true_amplitude), float(true_amplitude)],
        "physical_bound_violation_count": int(physical_indices.size),
        "largest_physical_bound_violations": [
            _point_record(arrays, selected, zncc, int(index))
            for index in physical_order[:10]
        ],
        "gross_error_diagnostic_absolute_bound": float(gross_bound),
        "gross_error_definition": (
            "valid point with abs(estimate) greater than twice the known synthetic amplitude"
        ),
        "gross_error_count": int(gross_indices.size),
        "gross_error_points": [
            _point_record(arrays, selected, zncc, int(index))
            for index in gross_order
        ],
        "official_idics_metric": False,
        "removed_from_fit_or_denominator": False,
    }


def _load_campaign_pair_statuses(
    run_dir: Path,
    plan: dict[str, Any],
    plan_sha256: str,
) -> dict[tuple[str, str], str]:
    """Load the runner's completed/failed status for every pair."""

    summary_path = run_dir / "campaign_run_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RawContractError("campaign run summary is missing") from exc
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RawContractError("campaign run summary cannot be read") from exc

    plan_schema = plan.get("schema")
    expected_summary_schema = (
        RUN_SUMMARY_SCHEMA
        if plan_schema == PLAN_SCHEMA
        else LEGACY_RUN_SUMMARY_SCHEMA
    )
    if summary.get("schema") != expected_summary_schema:
        raise RawContractError("campaign run summary schema differs from the plan generation")
    if summary.get("campaign_plan_sha256") != plan_sha256:
        raise RawContractError("campaign run summary refers to a different campaign plan")
    if (
        plan.get("evidence_stage") is not None
        and summary.get("evidence_stage") != plan.get("evidence_stage")
    ):
        raise RawContractError("campaign run summary evidence stage differs from plan")

    expected_keys = [
        (str(job["job_id"]), str(pair))
        for job in plan["jobs"]
        for pair in job["pairs"]
    ]
    if len(set(expected_keys)) != len(expected_keys):
        raise RawContractError("campaign plan contains duplicate pair identities")
    if summary.get("planned_job_count") != len(plan["jobs"]):
        raise RawContractError("campaign run summary planned job count differs from plan")
    if summary.get("planned_pair_count") != len(expected_keys):
        raise RawContractError("campaign run summary planned pair count differs from plan")
    if plan_schema == PLAN_SCHEMA and summary.get(
        "point_support_accounting"
    ) != plan.get("point_support_accounting"):
        raise RawContractError("campaign run summary point support differs from plan")

    pair_records = summary.get("pair_records")
    if not isinstance(pair_records, list):
        raise RawContractError("campaign run summary pair records are missing")
    statuses: dict[tuple[str, str], str] = {}
    for row in pair_records:
        if not isinstance(row, dict):
            raise RawContractError("campaign run summary pair record is malformed")
        key = (str(row.get("job_id")), str(row.get("pair")))
        status = row.get("status")
        if key in statuses:
            raise RawContractError("campaign run summary contains a duplicate pair record")
        if status not in {"completed", "failed"}:
            raise RawContractError("campaign run summary pair status is invalid")
        statuses[key] = status
    if set(statuses) != set(expected_keys):
        raise RawContractError("campaign run summary pair identities differ from plan")
    completed = sum(status == "completed" for status in statuses.values())
    failed = sum(status == "failed" for status in statuses.values())
    if summary.get("completed_pair_count") != completed:
        raise RawContractError("campaign run summary completed pair count is inconsistent")
    if summary.get("failed_pair_count") != failed:
        raise RawContractError("campaign run summary failed pair count is inconsistent")
    return statuses


def _load_raw_pair(
    record_path: Path,
    plan_sha256: str,
    job: dict[str, Any],
    pair: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RawContractError("raw pair record is missing") from exc
    raw_schema = record.get("schema")
    if raw_schema not in SUPPORTED_PAIR_SCHEMAS:
        raise RawContractError("raw pair schema differs")
    if (
        job.get("_campaign_plan_schema") == PLAN_SCHEMA
        and raw_schema != PAIR_SCHEMA
    ):
        raise RawContractError("current campaign plan cannot contain a legacy raw pair")
    if (
        job.get("_campaign_plan_schema") != PLAN_SCHEMA
        and raw_schema == PAIR_SCHEMA
    ):
        raise RawContractError("legacy campaign plan cannot contain a current raw pair")
    if record.get("campaign_plan_sha256") != plan_sha256:
        raise RawContractError("raw pair refers to a different campaign plan")
    for key, expected in (
        ("job_id", job["job_id"]),
        ("star", job["star"]),
        ("pair", pair),
        ("subset_size", job["subset_size"]),
        ("planned_point_count", job["planned_point_count_per_pair"]),
        ("settings", job["settings"]),
    ):
        if record.get(key) != expected:
            raise RawContractError(f"raw pair {key} differs from plan")
    if record.get("product_grid_point_count") != job.get(
        "product_grid_point_count_per_pair"
    ):
        raise RawContractError("raw pair product-grid point count differs from plan")
    if record.get("evaluation_support") != job.get("evaluation_support"):
        raise RawContractError("raw pair evaluation support differs from plan")
    if job.get("_campaign_plan_schema") == PLAN_SCHEMA:
        if record.get("environment") != job.get("_campaign_environment"):
            raise RawContractError("raw pair environment differs from campaign plan")
        if record.get("official_archive") != job.get("_official_archive"):
            raise RawContractError("raw pair official archive differs from campaign plan")
        expected_reference = STARS[int(job["star"])].reference_member
        expected_target = (
            STARS[int(job["star"])].deformed_member
            if pair == PAIR_SPATIAL
            else STARS[int(job["star"])].noise_member
        )
        inputs = record.get("inputs")
        if not isinstance(inputs, dict):
            raise RawContractError("raw pair input identity is missing")
        if inputs.get("reference", {}).get("member") != expected_reference:
            raise RawContractError("raw pair reference member differs from plan")
        if inputs.get("target", {}).get("member") != expected_target:
            raise RawContractError("raw pair target member differs from plan")
        expected_members = job.get("_official_members")
        if not isinstance(expected_members, dict):
            raise RawContractError("campaign plan input member identities are missing")
        for role, plan_role in (("reference", "reference"), ("target", pair)):
            expected_identity = expected_members.get(plan_role)
            observed_identity = inputs.get(role)
            if not isinstance(expected_identity, dict) or not isinstance(
                observed_identity, dict
            ):
                raise RawContractError(f"raw pair {role} input identity is incomplete")
            projected = {
                key: observed_identity.get(key) for key in expected_identity
            }
            if projected != expected_identity:
                raise RawContractError(f"raw pair {role} input identity differs from plan")
    status = record.get("status")
    if status == "failed":
        failure = record.get("failure")
        if not isinstance(failure, dict):
            raise RawContractError("failed raw pair lacks a failure record")
        exception_type = failure.get("exception_type")
        message = failure.get("message")
        if not isinstance(exception_type, str) or not exception_type:
            raise RawContractError("failed raw pair lacks an exception type")
        if not isinstance(message, str):
            raise RawContractError("failed raw pair lacks an exception message")
        raise RecordedAnalysisFailure(f"{exception_type}: {message}")
    if status != "completed":
        raise RawContractError("raw pair completion status is invalid")
    if job.get("_campaign_plan_schema") == PLAN_SCHEMA:
        probe = job.get("product_support_probe")
        analysis = record.get("analysis")
        if not isinstance(probe, dict) or not isinstance(analysis, dict):
            raise RawContractError("current raw product support evidence is missing")
        if probe.get("measured_before_target_analysis") is not True:
            raise RawContractError("product support was not frozen before target analysis")
        if probe.get("coordinate_source") != "opencv_backend._poi0":
            raise RawContractError("product support probe coordinate source differs")
        if not isinstance(probe.get("backend"), str) or not probe.get("backend"):
            raise RawContractError("product support probe backend is missing")
        if analysis.get("backend") != probe.get("backend"):
            raise RawContractError("raw product backend differs from frozen support probe")
        if analysis.get("grid_shape") != probe.get("grid_shape"):
            raise RawContractError("raw product grid shape differs from frozen support probe")
    field_path = Path(record.get("field_file", "")).resolve()
    expected_field_path = (record_path.parent / "field.npz").resolve()
    if field_path != expected_field_path:
        raise RawContractError("raw NPZ path is not the write-once field beside its record")
    if not field_path.is_file():
        raise RawContractError("raw NPZ field is missing")
    if sha256_file(field_path) != record.get("field_file_sha256"):
        raise RawContractError("raw NPZ file SHA-256 differs")
    base_names = {
        "ref_x",
        "ref_y",
        "tracked_x",
        "tracked_y",
        "u",
        "v",
        "correlation_zncc",
        "eyy",
        "affine_dvdy",
    }
    nmt_names = {"u_nmt", "v_nmt", "eyy_nmt", "nmt_outlier_mask"}
    expected_names = (
        base_names | nmt_names if job["settings"].get("nmt_enabled") else base_names
    )
    grid5_names = {
        "ref_x_grid5",
        "ref_y_grid5",
        "tracked_x_grid5",
        "tracked_y_grid5",
        "u_grid5",
        "v_grid5",
        "correlation_zncc_grid5",
    }
    grid5_nmt_names = {"u_nmt_grid5", "v_nmt_grid5", "nmt_outlier_mask_grid5"}
    is_grid5 = job["settings"].get("strain_profile") == "grid5"
    if raw_schema in FULL_GRID_PAIR_SCHEMAS and is_grid5:
        expected_names |= grid5_names
        if job["settings"].get("nmt_enabled"):
            expected_names |= grid5_nmt_names
        analysis = record.get("analysis", {})
        if analysis.get("full_grid_displacement_saved") is not True:
            raise RawContractError("current grid5 raw record did not declare full-grid storage")
        if analysis.get("full_grid_saved_row_count") != 5:
            raise RawContractError("current grid5 raw record did not save five rows")
    with np.load(field_path, allow_pickle=False) as archive:
        if set(archive.files) != expected_names:
            raise RawContractError("raw NPZ array names differ")
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    expected_points = int(
        job.get(
            "product_grid_point_count_per_pair",
            job["planned_point_count_per_pair"],
        )
    )
    for name, value in arrays.items():
        expected_shape = (5, expected_points) if name.endswith("_grid5") else (1, expected_points)
        if value.shape != expected_shape:
            raise RawContractError(f"raw array {name} has the wrong shape")
    observed_hashes = {name: array_sha256(value) for name, value in arrays.items()}
    if observed_hashes != record.get("array_sha256"):
        raise RawContractError("raw array SHA-256 values differ")
    return record, arrays


def score_raw_pair(
    record: dict[str, Any],
    arrays: dict[str, np.ndarray],
    *,
    star_number: int,
    subset_size: int,
    pair: str,
    use_nmt_corrected_values: bool = False,
) -> dict[str, Any]:
    star = STARS[star_number]
    _validate_coordinates(
        record,
        arrays,
        star_number=star_number,
        subset_size=subset_size,
    )
    settings = record["settings"]
    if settings.get("icgn_fallback") != "nan" or settings.get("icgn_seed_retry") is not True:
        raise RawContractError("IC-GN failure/retry settings differ")
    if settings.get("icgn_interp") != "bspline5":
        raise RawContractError("IC-GN interpolation is not bspline5")
    nmt_arrays_available = settings.get("nmt_enabled", False) is True
    if nmt_arrays_available:
        if record["analysis"].get("nmt_applied") is not True:
            raise RawContractError("planned NMT correction was not applied")
        if settings.get("nmt_mode") != "outliers_only":
            raise RawContractError("NMT mode differs from outliers-only validation profile")
    if use_nmt_corrected_values and not nmt_arrays_available:
        raise RawContractError("NMT-corrected scoring requested but corrected arrays are absent")
    strain_profile = settings.get("strain_profile", "affine")
    if star.quantity == "strain":
        if settings.get("strain_measure") != "green_lagrange":
            raise RawContractError("strain Star did not request Green-Lagrange strain")
        if strain_profile == "affine":
            if settings.get("strain_source") != "icgn_affine":
                raise RawContractError("affine profile did not request IC-GN affine strain")
            if record["analysis"].get("strain_from_affine") is not True:
                raise RawContractError("strain result fell back from IC-GN affine strain")
            if record["analysis"].get("analysis_grid_rows", 1) != 1:
                raise RawContractError("affine profile did not use one analysis row")
        elif strain_profile == "grid5":
            if settings.get("strain_source") != "grid":
                raise RawContractError("grid5 profile did not request grid strain")
            if settings.get("strain_window") != 5:
                raise RawContractError("grid5 profile did not request a five-point strain window")
            if record["analysis"].get("strain_from_affine") is not False:
                raise RawContractError("grid5 profile unexpectedly used affine strain")
            if record["analysis"].get("analysis_grid_rows") != 5:
                raise RawContractError("grid5 profile did not analyze five grid rows")
            if record["analysis"].get("saved_central_grid_row") != 2:
                raise RawContractError("grid5 profile did not save the central grid row")
            roi = record["analysis"].get("roi_xywh")
            if not isinstance(roi, list) or len(roi) != 4 or roi[3] != subset_size + 4:
                raise RawContractError("grid5 ROI height does not produce five analysis rows")
        else:
            raise RawContractError(f"unknown strain profile: {strain_profile}")

    grid5_audit = (
        grid5_storage_and_strain_audit(
            record,
            arrays,
            star_number=star_number,
            subset_size=subset_size,
        )
        if strain_profile == "grid5"
        else None
    )

    raw_selected_field = star.selected_field
    selected_field = (
        f"{raw_selected_field}_nmt"
        if use_nmt_corrected_values
        else raw_selected_field
    )
    selected = np.asarray(arrays[selected_field], dtype=np.float64).ravel()
    raw_selected = np.asarray(arrays[raw_selected_field], dtype=np.float64).ravel()
    u = np.asarray(arrays["u"], dtype=np.float64).ravel()
    v = np.asarray(arrays["v"], dtype=np.float64).ravel()
    zncc = np.asarray(arrays["correlation_zncc"], dtype=np.float64).ravel()
    valid = (
        np.isfinite(selected)
        & np.isfinite(u)
        & np.isfinite(v)
        & np.isfinite(zncc)
        & (zncc >= ZNCC_MIN_INCLUSIVE)
    )
    product_grid_points = int(valid.size)
    declared_product_grid_points = int(
        record.get("product_grid_point_count", product_grid_points)
    )
    if declared_product_grid_points != product_grid_points:
        raise RawContractError("saved product-grid point count differs from arrays")
    planned_points = int(record.get("planned_point_count", product_grid_points))
    if planned_points < product_grid_points:
        raise RawContractError("nominal point denominator is smaller than product grid")
    preanalysis_excluded_points = planned_points - product_grid_points
    support = record.get("evaluation_support")
    if support is not None:
        if int(support["nominal_roi_subset_point_count_per_pair"]) != planned_points:
            raise RawContractError("nominal point denominator differs from evaluation support")
        if int(support["product_grid_point_count_per_pair"]) != product_grid_points:
            raise RawContractError("product-grid denominator differs from evaluation support")
        if (
            int(support["preanalysis_image_edge_excluded_point_count_per_pair"])
            != preanalysis_excluded_points
        ):
            raise RawContractError("preanalysis exclusion count differs from evaluation support")
    valid_points = int(np.count_nonzero(valid))
    postanalysis_invalid_points = product_grid_points - valid_points
    row: dict[str, Any] = {
        "star": star_number,
        "subset_size": subset_size,
        "pair": pair,
        "selected_field": selected_field,
        "raw_selected_field": raw_selected_field,
        "planned_point_count": planned_points,
        "nominal_roi_subset_point_count": planned_points,
        "product_grid_point_count": product_grid_points,
        "preanalysis_image_edge_excluded_point_count": preanalysis_excluded_points,
        "postanalysis_invalid_point_count": postanalysis_invalid_points,
        "valid_point_count": valid_points,
        "failed_point_count": planned_points - valid_points,
        "valid_fraction": valid_points / planned_points,
        "product_grid_valid_fraction": (
            valid_points / product_grid_points if product_grid_points else 0.0
        ),
        "failure_definition": (
            "image-edge search exclusions plus non-finite selected field/u/v/ZNCC "
            "or ZNCC below 0.5 remain in the nominal ROI/subset point denominator"
        ),
        "metric_valid": False,
        "metric_failure": None,
        "spatial_resolution_status": None,
        "gross_error_audit": None,
        "raw_gross_error_audit": None,
        "grid5_storage_and_strain_audit": grid5_audit,
        "scoring_profile": (
            PROFILE_USER_NMT
            if use_nmt_corrected_values
            else PROFILE_GUI_DEFAULT
        ),
        "uses_nmt_corrected_values": use_nmt_corrected_values,
        "nmt_arrays_available": nmt_arrays_available,
        "nmt_saved_central_outlier_count": (
            int(np.count_nonzero(arrays["nmt_outlier_mask"]))
            if nmt_arrays_available
            else 0
        ),
    }
    minimum = 2 if pair == PAIR_NOISE else POLYNOMIAL_DEGREE + 1
    if valid_points < minimum:
        row["metric_failure"] = f"only {valid_points} valid points; at least {minimum} required"
        return row

    values = selected[valid]
    if pair == PAIR_NOISE:
        row.update(
            {
                "metric_valid": True,
                "noise_mean": float(np.mean(values)),
                "noise_sample_std_ddof1": float(np.std(values, ddof=1)),
                "noise_population_std_ddof0_sensitivity": float(np.std(values, ddof=0)),
            }
        )
        return row

    row["gross_error_audit"] = gross_error_audit(
        arrays,
        selected,
        zncc,
        valid,
        selected_field=selected_field,
        true_amplitude=star.true_amplitude,
    )
    if use_nmt_corrected_values:
        raw_valid = (
            np.isfinite(raw_selected)
            & np.isfinite(u)
            & np.isfinite(v)
            & np.isfinite(zncc)
            & (zncc >= ZNCC_MIN_INCLUSIVE)
        )
        row["raw_gross_error_audit"] = gross_error_audit(
            arrays,
            raw_selected,
            zncc,
            raw_valid,
            selected_field=raw_selected_field,
            true_amplitude=star.true_amplitude,
        )

    ref_x = np.asarray(arrays["ref_x"], dtype=np.float64).ravel()[valid]
    paper_x = ref_x + 1.0
    period = period_from_paper_x(
        paper_x, width_px=star.width_px, period_max_px=star.period_max_px
    )
    try:
        fit = Polynomial.fit(period, values, deg=POLYNOMIAL_DEGREE)
        fitted = np.asarray(fit(period), dtype=np.float64)
        residual = values - fitted
        max_residual_index = int(np.argmax(np.abs(residual)))
        max_residual_point = {
            "ref_x_px": float(ref_x[max_residual_index]),
            "paper_x_px": float(paper_x[max_residual_index]),
            "period_px": float(period[max_residual_index]),
            "measured_value": float(values[max_residual_index]),
            "fitted_value": float(fitted[max_residual_index]),
            "residual": float(residual[max_residual_index]),
            "zncc": float(zncc[valid][max_residual_index]),
        }
        crossing = first_upward_crossing(
            fit,
            threshold=star.cutoff_amplitude,
            lower=float(np.min(period)),
            upper=float(np.max(period)),
        )
    except NoUpwardCrossing:
        dense_period = np.linspace(
            float(np.min(period)), float(np.max(period)), 200_001, dtype=np.float64
        )
        dense_response = np.asarray(fit(dense_period), dtype=np.float64)
        common = {
            "metric_valid": True,
            "true_amplitude": star.true_amplitude,
            "cutoff_amplitude_90_percent": star.cutoff_amplitude,
            "period_range_px": [float(np.min(period)), float(np.max(period))],
            "l10_px": None,
            "polynomial_degree": POLYNOMIAL_DEGREE,
            "fit_rmse": float(np.sqrt(np.mean(residual * residual))),
            "fit_max_abs_residual": float(np.max(np.abs(residual))),
            "fit_max_abs_residual_point": max_residual_point,
        }
        if np.all(dense_response < star.cutoff_amplitude):
            row.update(
                {
                    **common,
                    "spatial_resolution_status": "right_censored_beyond_measured_period_range",
                    "l10_lower_bound_px": float(np.max(period)),
                }
            )
            return row
        if np.all(dense_response >= star.cutoff_amplitude):
            row.update(
                {
                    **common,
                    "spatial_resolution_status": "left_censored_below_measured_period_range",
                    "l10_upper_bound_px": float(np.min(period)),
                }
            )
            return row
        row["metric_failure"] = (
            "no upward crossing although the fit spans both sides of the cutoff"
        )
        return row
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        row["metric_failure"] = f"{type(exc).__name__}: {exc}"
        return row
    row.update(
        {
            "metric_valid": True,
            "true_amplitude": star.true_amplitude,
            "cutoff_amplitude_90_percent": star.cutoff_amplitude,
            "period_range_px": [float(np.min(period)), float(np.max(period))],
            "l10_px": float(crossing),
            "spatial_resolution_status": "exact_upward_crossing_observed",
            "polynomial_degree": POLYNOMIAL_DEGREE,
            "fit_rmse": float(np.sqrt(np.mean(residual * residual))),
            "fit_max_abs_residual": float(np.max(np.abs(residual))),
            "fit_max_abs_residual_point": max_residual_point,
        }
    )
    return row


def _failed_pair_row(
    job: dict[str, Any],
    pair: str,
    message: str,
    *,
    use_nmt_corrected_values: bool = False,
) -> dict[str, Any]:
    planned = int(job["planned_point_count_per_pair"])
    product_grid = int(job.get("product_grid_point_count_per_pair", planned))
    preanalysis_excluded = planned - product_grid
    star = STARS[int(job["star"])]
    return {
        "star": int(job["star"]),
        "subset_size": int(job["subset_size"]),
        "pair": pair,
        "selected_field": (
            f"{star.selected_field}_nmt"
            if use_nmt_corrected_values
            else star.selected_field
        ),
        "scoring_profile": (
            PROFILE_USER_NMT
            if use_nmt_corrected_values
            else PROFILE_GUI_DEFAULT
        ),
        "uses_nmt_corrected_values": use_nmt_corrected_values,
        "planned_point_count": planned,
        "nominal_roi_subset_point_count": planned,
        "product_grid_point_count": product_grid,
        "preanalysis_image_edge_excluded_point_count": preanalysis_excluded,
        "postanalysis_invalid_point_count": product_grid,
        "valid_point_count": 0,
        "failed_point_count": planned,
        "valid_fraction": 0.0,
        "product_grid_valid_fraction": 0.0,
        "metric_valid": False,
        "metric_failure": message,
        "grid5_storage_and_strain_audit": (
            {
                "full_five_row_storage_available": False,
                "strain_rederivation_applicable": True,
                "strain_rederivation_verified": None,
                "failure_message": message,
            }
            if star.quantity == "strain"
            and job["settings"].get("strain_profile") == "grid5"
            else None
        ),
    }


def _score_job(job: dict[str, Any], pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
    star = STARS[int(job["star"])]
    by_pair = {row["pair"]: row for row in pair_rows}
    spatial = by_pair[PAIR_SPATIAL]
    result: dict[str, Any] = {
        "job_id": job["job_id"],
        "star": star.star,
        "subset_size": int(job["subset_size"]),
        "quantity": star.quantity,
        "scoring_profile": spatial.get("scoring_profile", PROFILE_GUI_DEFAULT),
        "selected_field": spatial.get("selected_field"),
        "planned_pair_count": len(job["pairs"]),
        "nominal_roi_subset_point_count_per_pair": int(
            job["planned_point_count_per_pair"]
        ),
        "product_grid_point_count_per_pair": int(
            job.get(
                "product_grid_point_count_per_pair",
                job["planned_point_count_per_pair"],
            )
        ),
        "preanalysis_image_edge_excluded_point_count_per_pair": int(
            job["planned_point_count_per_pair"]
            - job.get(
                "product_grid_point_count_per_pair",
                job["planned_point_count_per_pair"],
            )
        ),
        "valid_point_count_all_pairs": sum(
            int(row["valid_point_count"]) for row in pair_rows
        ),
        "postanalysis_invalid_point_count_all_pairs": sum(
            int(row["postanalysis_invalid_point_count"]) for row in pair_rows
        ),
        "valid_pair_metric_count": sum(row["metric_valid"] for row in pair_rows),
        "failed_pair_metric_count": sum(not row["metric_valid"] for row in pair_rows),
        "job_metric_valid": False,
        "exact_l10_observed": False,
        "spatial_resolution_status": spatial.get("spatial_resolution_status"),
        "l10_px": spatial.get("l10_px"),
        "noise_sample_std_ddof1": None,
        "mei": None,
        "mei_formula": None,
        "mei_status": "not_applicable_noise_free_star",
        "failure_codes": [],
        "gross_error_count": int(
            (spatial.get("gross_error_audit") or {}).get("gross_error_count", 0)
        ),
        "raw_gross_error_count": int(
            (spatial.get("raw_gross_error_audit") or {}).get("gross_error_count", 0)
        ),
    }
    if not spatial["metric_valid"]:
        result["failure_codes"].append("spatial_metric_invalid")
    result["exact_l10_observed"] = (
        spatial.get("spatial_resolution_status")
        == "exact_upward_crossing_observed"
    )
    if not star.noisy:
        result["job_metric_valid"] = bool(spatial["metric_valid"])
        return result

    noise = by_pair[PAIR_NOISE]
    if not noise["metric_valid"]:
        result["failure_codes"].append("noise_metric_invalid")
    if not (spatial["metric_valid"] and noise["metric_valid"]):
        result["mei_status"] = "not_estimable_required_pair_invalid"
        return result
    if spatial.get("l10_px") is None:
        result.update(
            {
                "job_metric_valid": True,
                "noise_sample_std_ddof1": float(noise["noise_sample_std_ddof1"]),
                "mei_status": (
                    "not_estimable_spatial_resolution_"
                    + str(spatial.get("spatial_resolution_status"))
                ),
            }
        )
        return result
    noise_value = float(noise["noise_sample_std_ddof1"])
    l10 = float(spatial["l10_px"])
    if star.quantity == "displacement":
        mei = noise_value * l10
        formula = "noise_sample_std_ddof1*l10"
    else:
        mei = noise_value * noise_value * l10
        formula = "noise_sample_std_ddof1^2*l10"
    result.update(
        {
            "job_metric_valid": math.isfinite(mei),
            "noise_sample_std_ddof1": noise_value,
            "mei": float(mei),
            "mei_formula": formula,
            "mei_status": "exact",
        }
    )
    if not result["job_metric_valid"]:
        result["failure_codes"].append("mei_nonfinite")
        result["mei"] = None
        result["mei_status"] = "unavailable_nonfinite"
    return result


def star_summaries(job_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for star_number in sorted({int(row["star"]) for row in job_rows}):
        star = STARS[star_number]
        rows = sorted(
            (row for row in job_rows if int(row["star"]) == star_number),
            key=lambda row: int(row["subset_size"]),
        )
        exact_mei = [
            row for row in rows
            if row.get("mei_status") == "exact" and row.get("mei") is not None
        ]
        all_six_present = {int(row["subset_size"]) for row in rows} == {
            9, 19, 29, 39, 49, 59
        }
        official_summary_valid = star.noisy and len(exact_mei) >= 3
        selected: list[dict[str, Any]] = []
        if official_summary_valid:
            selected = sorted(
                exact_mei,
                key=lambda row: (float(row["mei"]), int(row["subset_size"])),
            )[:3]
        selected_subsets = [int(row["subset_size"]) for row in selected]
        gross_subsets = [
            int(row["subset_size"])
            for row in rows
            if int(row.get("gross_error_count", 0)) > 0
        ]
        raw_gross_subsets = [
            int(row["subset_size"])
            for row in rows
            if int(row.get("raw_gross_error_count", 0)) > 0
        ]
        summaries.append(
            {
                "star": star_number,
                "quantity": star.quantity,
                "planned_subset_count": len(rows),
                "valid_job_count": sum(bool(row["job_metric_valid"]) for row in rows),
                "exact_l10_count": sum(bool(row["exact_l10_observed"]) for row in rows),
                "right_censored_l10_count": sum(
                    row.get("spatial_resolution_status")
                    == "right_censored_beyond_measured_period_range"
                    for row in rows
                ),
                "left_censored_l10_count": sum(
                    row.get("spatial_resolution_status") == "left_censored_below_measured_period_range"
                    for row in rows
                ),
                "exact_mei_count": len(exact_mei),
                "mei_direction": "lower_is_better",
                "official_code_summary_definition": (
                    "arithmetic mean of the three lowest exact MEI values when at least three planned settings have exact MEI"
                ),
                "official_code_summary_denominator": 3,
                "official_mean_three_lowest_mei_valid": official_summary_valid,
                "official_mean_three_lowest_mei": (
                    float(np.mean([float(row["mei"]) for row in selected]))
                    if selected
                    else None
                ),
                "official_three_selected_subsets": selected_subsets or None,
                "official_three_selected_mei": (
                    [float(row["mei"]) for row in selected] if selected else None
                ),
                "official_summary_unavailable_reason": (
                    None
                    if official_summary_valid
                    else "noise_free_star_spatial_only"
                    if not star.noisy
                    else "at_least_three_exact_mei_values_are_required"
                ),
                "all_six_official_subset_sizes_present": all_six_present,
                "gross_error_subsets": gross_subsets,
                "raw_gross_error_subsets": raw_gross_subsets,
                "gross_error_subset_selected_in_official_three": bool(
                    set(gross_subsets) & set(selected_subsets)
                ),
                "gross_error_subsets_not_selected_in_official_three": sorted(
                    set(gross_subsets) - set(selected_subsets)
                ),
                "subset_results": [
                    {
                        key: row.get(key)
                        for key in (
                            "subset_size",
                            "nominal_roi_subset_point_count_per_pair",
                            "product_grid_point_count_per_pair",
                            "preanalysis_image_edge_excluded_point_count_per_pair",
                            "valid_point_count_all_pairs",
                            "postanalysis_invalid_point_count_all_pairs",
                            "job_metric_valid",
                            "exact_l10_observed",
                            "spatial_resolution_status",
                            "l10_px",
                            "noise_sample_std_ddof1",
                            "mei",
                            "mei_status",
                            "gross_error_count",
                            "raw_gross_error_count",
                        )
                    }
                    for row in rows
                ],
            }
        )
    return summaries


def _aggregate_profile_score(
    plan: dict[str, Any],
    pair_rows: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    *,
    profile_id: str,
) -> dict[str, Any]:
    """Aggregate one declared post-processing choice over the same denominator."""

    planned_pair_count = sum(len(job["pairs"]) for job in plan["jobs"])
    planned_point_count = sum(row["planned_point_count"] for row in pair_rows)
    product_grid_point_count = sum(
        row["product_grid_point_count"] for row in pair_rows
    )
    preanalysis_excluded_point_count = sum(
        row["preanalysis_image_edge_excluded_point_count"] for row in pair_rows
    )
    postanalysis_invalid_point_count = sum(
        row["postanalysis_invalid_point_count"] for row in pair_rows
    )
    valid_point_count = sum(row["valid_point_count"] for row in pair_rows)
    if planned_point_count != product_grid_point_count + preanalysis_excluded_point_count:
        raise RawContractError("nominal point denominator does not reconcile with product grid")
    if product_grid_point_count != valid_point_count + postanalysis_invalid_point_count:
        raise RawContractError("product-grid denominator does not reconcile with valid/invalid points")
    summaries = star_summaries(jobs)
    strain_grid5_audits = [
        row.get("grid5_storage_and_strain_audit")
        for row in pair_rows
        if (row.get("grid5_storage_and_strain_audit") or {}).get(
            "strain_rederivation_applicable"
        )
        is True
    ]
    verified_strain_pairs = sum(
        audit.get("strain_rederivation_verified") is True
        for audit in strain_grid5_audits
    )
    unavailable_strain_pairs = sum(
        audit.get("full_five_row_storage_available") is False
        and not audit.get("failure_message")
        for audit in strain_grid5_audits
    )
    failed_strain_pairs = sum(bool(audit.get("failure_message")) for audit in strain_grid5_audits)
    return {
        "profile_id": profile_id,
        "correction_checkbox_gui_default": profile_id == PROFILE_GUI_DEFAULT,
        "entire_analysis_profile_is_product_default": False,
        "post_processing_interpretation": (
            "correction checkbox off; saved uncorrected product displacement and strain from the campaign's selected strain profile"
            if profile_id == PROFILE_GUI_DEFAULT
            else "same DIC result after the user enables the neighborhood-median outlier correction"
        ),
        "denominators": {
            "planned_job_count": len(plan["jobs"]),
            "planned_pair_count": planned_pair_count,
            "planned_point_count": planned_point_count,
            "nominal_roi_subset_point_count": planned_point_count,
            "product_grid_point_count": product_grid_point_count,
            "preanalysis_image_edge_excluded_point_count": preanalysis_excluded_point_count,
            "point_counting_scope": (
                "scored central row across image pairs; when grid5 is used, five stored rows support "
                "strain derivation and are not five independent MEI points"
            ),
            "point_denominator_identity": (
                "nominal_roi_subset = product_grid + preanalysis_image_edge_excluded"
            ),
        },
        "outcomes": {
            "valid_job_metric_count": sum(job["job_metric_valid"] for job in jobs),
            "failed_job_metric_count": sum(not job["job_metric_valid"] for job in jobs),
            "valid_pair_metric_count": sum(row["metric_valid"] for row in pair_rows),
            "failed_pair_metric_count": sum(not row["metric_valid"] for row in pair_rows),
            "exact_spatial_crossing_count": sum(
                row.get("spatial_resolution_status")
                == "exact_upward_crossing_observed"
                for row in pair_rows
            ),
            "right_censored_spatial_count": sum(
                row.get("spatial_resolution_status")
                == "right_censored_beyond_measured_period_range"
                for row in pair_rows
            ),
            "left_censored_spatial_count": sum(
                row.get("spatial_resolution_status") == "left_censored_below_measured_period_range"
                for row in pair_rows
            ),
            "pairs_with_one_or_more_failed_points": sum(
                row["failed_point_count"] > 0 for row in pair_rows
            ),
            "pairs_with_preanalysis_image_edge_exclusions": sum(
                row["preanalysis_image_edge_excluded_point_count"] > 0
                for row in pair_rows
            ),
            "pairs_with_postanalysis_invalid_points": sum(
                row["postanalysis_invalid_point_count"] > 0 for row in pair_rows
            ),
            "valid_point_count": valid_point_count,
            "postanalysis_invalid_point_count": postanalysis_invalid_point_count,
            "failed_point_count": planned_point_count - valid_point_count,
            "valid_point_fraction": (
                valid_point_count / planned_point_count if planned_point_count else 0.0
            ),
            "gross_error_point_count": sum(
                int((row.get("gross_error_audit") or {}).get("gross_error_count", 0))
                for row in pair_rows
            ),
            "raw_gross_error_point_count": sum(
                int((row.get("raw_gross_error_audit") or {}).get("gross_error_count", 0))
                for row in pair_rows
            ),
            "grid5_strain_pair_count": len(strain_grid5_audits),
            "grid5_strain_pair_independently_rederived_count": verified_strain_pairs,
            "grid5_strain_pair_rederivation_unavailable_count": unavailable_strain_pairs,
            "grid5_strain_pair_analysis_failed_count": failed_strain_pairs,
        },
        "reproducibility_constraints": (
            [
                {
                    "code": "legacy_grid5_central_row_only",
                    "affected_strain_pair_count": unavailable_strain_pairs,
                    "meaning": (
                        "this legacy development pilot saved only central-row u/v, so its saved central Eyy cannot be independently re-derived; raw schemas 3 and 4 store all five rows"
                    ),
                    "raw_reanalysis_required_to_remove_constraint": True,
                }
            ]
            if unavailable_strain_pairs
            else []
        ),
        "pair_metrics": pair_rows,
        "job_metrics": jobs,
        "star_summaries": summaries,
    }


def _validate_current_campaign_plan_support(plan: dict[str, Any]) -> None:
    """Reject a current plan that did not record the actual product support."""

    if plan.get("schema") != PLAN_SCHEMA:
        return
    nominal_total = 0
    product_total = 0
    preexcluded_total = 0
    for job in plan.get("jobs", []):
        star = STARS[int(job["star"])]
        subset_size = int(job["subset_size"])
        settings = job["settings"]
        support = job.get("evaluation_support")
        if not isinstance(support, dict):
            raise RawContractError("current campaign job lacks frozen product support")
        try:
            validate_horizontal_evaluation_support(
                star,
                subset_size,
                settings,
                support,
            )
        except ValueError as exc:
            raise RawContractError(str(exc)) from exc
        nominal = nominal_horizontal_support(star, subset_size)[
            "nominal_roi_subset_point_count_per_pair"
        ]
        product = int(support["product_grid_point_count_per_pair"])
        preexcluded = int(
            support["preanalysis_image_edge_excluded_point_count_per_pair"]
        )
        if int(job.get("planned_point_count_per_pair", -1)) != nominal:
            raise RawContractError("current campaign nominal job denominator differs")
        if int(job.get("product_grid_point_count_per_pair", -1)) != product:
            raise RawContractError("current campaign product-grid job denominator differs")
        if nominal != product + preexcluded:
            raise RawContractError("current campaign job support does not reconcile")
        probe = job.get("product_support_probe")
        expected_rows = 5 if settings.get("strain_profile") == "grid5" else 1
        if not isinstance(probe, dict):
            raise RawContractError("current campaign job lacks a product support probe")
        if probe.get("measured_before_target_analysis") is not True:
            raise RawContractError("current campaign support was not frozen before analysis")
        if probe.get("coordinate_source") != "opencv_backend._poi0":
            raise RawContractError("current campaign support probe coordinate source differs")
        if not isinstance(probe.get("backend"), str) or not probe.get("backend"):
            raise RawContractError("current campaign support probe backend is missing")
        if probe.get("grid_shape") != [expected_rows, product]:
            raise RawContractError("current campaign support probe shape differs")
        try:
            resolved_workers = int(probe["resolved_worker_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RawContractError("current campaign resolved worker count is missing") from exc
        if resolved_workers <= 0:
            raise RawContractError("current campaign resolved worker count is not positive")
        pair_count = len(job["pairs"])
        nominal_total += nominal * pair_count
        product_total += product * pair_count
        preexcluded_total += preexcluded * pair_count

    accounting = plan.get("point_support_accounting")
    if not isinstance(accounting, dict):
        raise RawContractError("current campaign lacks point-support accounting")
    observed = (
        int(accounting.get("nominal_roi_subset_point_count", -1)),
        int(accounting.get("product_grid_point_count", -1)),
        int(accounting.get("preanalysis_image_edge_excluded_point_count", -1)),
    )
    if observed != (nominal_total, product_total, preexcluded_total):
        raise RawContractError("current campaign point-support totals differ from jobs")
    if nominal_total != product_total + preexcluded_total:
        raise RawContractError("current campaign point-support totals do not reconcile")
    if (
        plan.get("full_official_star_selection") is True
        and plan.get("full_official_subset_selection") is True
        and nominal_total != 166_020
    ):
        raise RawContractError("full official nominal point denominator is not 166020")
    if not isinstance(plan.get("environment"), dict):
        raise RawContractError("current campaign environment is missing")
    archives = plan.get("official_input_archives")
    if not isinstance(archives, dict):
        raise RawContractError("current campaign official archive identities are missing")
    member_records = plan.get("official_input_members")
    if not isinstance(member_records, dict):
        raise RawContractError("current campaign official member identities are missing")
    catalog = json.loads((HERE / "source_catalog.json").read_text(encoding="utf-8"))
    catalog_by_set = {row["set_id"]: row for row in catalog["assets"]}
    selected_stars = {int(job["star"]) for job in plan.get("jobs", [])}
    if set(archives) != {str(value) for value in selected_stars}:
        raise RawContractError("current campaign archive identity keys differ from jobs")
    if set(member_records) != {str(value) for value in selected_stars}:
        raise RawContractError("current campaign member identity keys differ from jobs")
    for star_number in selected_stars:
        star = STARS[star_number]
        asset = catalog_by_set[star.set_id]
        archive = archives[str(star_number)]
        if int(archive.get("bytes", -1)) != int(asset["archive_bytes"]):
            raise RawContractError("current campaign archive byte count differs from catalog")
        if archive.get("sha256") != asset["archive_sha256"]:
            raise RawContractError("current campaign archive hash differs from catalog")
        catalog_members = {row["path"]: row for row in asset["members"]}
        expected_roles: dict[str, str] = {
            "reference": star.reference_member,
            PAIR_SPATIAL: star.deformed_member,
        }
        if star.noise_member is not None:
            expected_roles[PAIR_NOISE] = star.noise_member
        expected_member_records = {}
        for role, member_name in expected_roles.items():
            member = catalog_members[member_name]
            expected_member_records[role] = {
                "member": member["path"],
                "decoded_shape": member["shape"],
                "decoded_dtype": member["dtype"],
                "decoded_pixel_sha256": member["pixel_sha256"],
            }
        if member_records[str(star_number)] != expected_member_records:
            raise RawContractError("current campaign member identities differ from catalog")


def score_campaign(
    run_dir: Path,
    *,
    output_path: Path | None = None,
    raw_loader: Callable[
        [Path, str, dict[str, Any], str],
        tuple[dict[str, Any], dict[str, np.ndarray]],
    ] = _load_raw_pair,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    plan_path = run_dir / "campaign_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("schema") not in SUPPORTED_PLAN_SCHEMAS:
        raise RawContractError("campaign plan schema differs")
    _validate_current_campaign_plan_support(plan)
    plan_sha256 = sha256_file(plan_path)
    pair_statuses = _load_campaign_pair_statuses(run_dir, plan, plan_sha256)
    profile_specs: list[tuple[str, bool]] = [(PROFILE_GUI_DEFAULT, False)]
    if plan["jobs"] and all(
        job["settings"].get("nmt_enabled") is True for job in plan["jobs"]
    ):
        profile_specs.append((PROFILE_USER_NMT, True))
    pair_rows_by_profile: dict[str, list[dict[str, Any]]] = {
        profile_id: [] for profile_id, _ in profile_specs
    }
    jobs_by_profile: dict[str, list[dict[str, Any]]] = {
        profile_id: [] for profile_id, _ in profile_specs
    }
    for job in plan["jobs"]:
        scoring_job = {
            **job,
            "_campaign_plan_schema": plan.get("schema"),
            "_campaign_environment": plan.get("environment"),
            "_official_archive": plan.get("official_input_archives", {}).get(
                str(job["star"])
            ),
            "_official_members": plan.get("official_input_members", {}).get(
                str(job["star"])
            ),
        }
        current_rows_by_profile: dict[str, list[dict[str, Any]]] = {
            profile_id: [] for profile_id, _ in profile_specs
        }
        for pair in job["pairs"]:
            record_path = run_dir / "raw" / job["job_id"] / pair / "record.json"
            expected_runner_status = pair_statuses[(str(job["job_id"]), str(pair))]
            try:
                record, arrays = raw_loader(
                    record_path,
                    plan_sha256,
                    scoring_job,
                    pair,
                )
            except RecordedAnalysisFailure as exc:
                if expected_runner_status != "failed":
                    raise RawContractError(
                        "raw pair failure record contradicts completed campaign summary"
                    ) from exc
                record = None
                arrays = None
                load_error = f"{type(exc).__name__}: {exc}"
            else:
                if expected_runner_status != "completed":
                    raise RawContractError(
                        "completed raw pair contradicts failed campaign summary"
                    )
                load_error = None
            for profile_id, use_nmt_corrected_values in profile_specs:
                if load_error is not None:
                    row = _failed_pair_row(
                        scoring_job,
                        pair,
                        load_error,
                        use_nmt_corrected_values=use_nmt_corrected_values,
                    )
                else:
                    row = score_raw_pair(
                        record,
                        arrays,
                        star_number=int(scoring_job["star"]),
                        subset_size=int(scoring_job["subset_size"]),
                        pair=pair,
                        use_nmt_corrected_values=use_nmt_corrected_values,
                    )
                pair_rows_by_profile[profile_id].append(row)
                current_rows_by_profile[profile_id].append(row)
        for profile_id, _ in profile_specs:
            jobs_by_profile[profile_id].append(
                _score_job(scoring_job, current_rows_by_profile[profile_id])
            )

    profile_scores = {
        profile_id: _aggregate_profile_score(
            plan,
            pair_rows_by_profile[profile_id],
            jobs_by_profile[profile_id],
            profile_id=profile_id,
        )
        for profile_id, _ in profile_specs
    }
    default_score = profile_scores[PROFILE_GUI_DEFAULT]
    payload = {
        "schema": SCORE_SCHEMA,
        "evidence_stage": plan.get(
            "evidence_stage", "development_pilot_not_publication_final"
        ),
        "campaign_plan_sha256": plan_sha256,
        "supported_plan_schemas": list(SUPPORTED_PLAN_SCHEMAS),
        "supported_raw_pair_schemas": list(SUPPORTED_PAIR_SCHEMAS),
        "supported_run_summary_schemas": list(SUPPORTED_RUN_SUMMARY_SCHEMAS),
        "official_representative_mei_rule": (
            "if at least three planned settings have exact MEI, take the arithmetic mean of the three lowest; lower is better"
        ),
        "scoring_source_sha256": {
            "challenge2_definition.py": sha256_file(HERE / "challenge2_definition.py"),
            "score_challenge2.py": sha256_file(Path(__file__).resolve()),
            "source_catalog.json": sha256_file(HERE / "source_catalog.json"),
        },
        "selection": {
            "full_official_star_selection": plan["full_official_star_selection"],
            "full_official_subset_selection": plan["full_official_subset_selection"],
        },
        "period_definitions": {
            "stars_1_to_4": "10+(150-10)/2000*x_paper",
            "stars_5_and_6": "10+(300-10)/4000*(x_paper-1)",
            "x_paper": "zero-based reference-coordinate x saved from backend _poi0, plus one to obtain the paper coordinate",
        },
        "default_postprocessing_scoring_profile": PROFILE_GUI_DEFAULT,
        "default_scoring_profile": PROFILE_GUI_DEFAULT,
        "available_scoring_profiles": [profile_id for profile_id, _ in profile_specs],
        "profile_scores": profile_scores,
        "profile_interpretation": {
            PROFILE_GUI_DEFAULT: (
                "product GUI correction checkbox is off by default; uncorrected displacement and strain from the campaign's selected strain profile"
            ),
            PROFILE_USER_NMT: (
                "optional result when the user enables the neighborhood-median outlier correction"
            ),
        },
        # Top-level metrics use the correction-off profile. Optional corrected
        # metrics remain available in the separate profile_scores entry.
        "denominators": default_score["denominators"],
        "outcomes": default_score["outcomes"],
        "pair_metrics": default_score["pair_metrics"],
        "job_metrics": default_score["job_metrics"],
        "star_summaries": default_score["star_summaries"],
        "reproducibility_constraints": default_score["reproducibility_constraints"],
        "top_level_metrics_profile": PROFILE_GUI_DEFAULT,
        "claim_limit": (
            "official benchmark description only; correction-off and user-enabled NMT "
            "results are distinct; image-edge search exclusions and failed points/pairs/jobs "
            "remain in the planned nominal denominator"
        ),
    }
    if output_path is not None:
        write_json_new(output_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or (args.run_dir / "challenge2_score.json")
    try:
        payload = score_campaign(args.run_dir, output_path=output)
    except (RawContractError, FileExistsError, OSError, json.JSONDecodeError) as exc:
        remedy = "choose a different --output" if isinstance(exc, FileExistsError) else "check the saved run files and input paths"
        print(f"Cannot score the run: {exc}. Next: {remedy}.", file=sys.stderr)
        return 2
    outcomes = payload["outcomes"]
    denominators = payload["denominators"]
    print(
        "Challenge 2.0 score: "
        f"jobs {outcomes['valid_job_metric_count']}/{denominators['planned_job_count']} valid; "
        f"pairs {outcomes['valid_pair_metric_count']}/{denominators['planned_pair_count']} valid; "
        f"points {outcomes['valid_point_count']}/{denominators['planned_point_count']} valid"
    )
    print(output.resolve())
    # A failed metric is a scientific outcome, not a scorer error. It stays in
    # the saved denominators and the final summary. A RawContractError is caught
    # above and returns exit code 2.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
