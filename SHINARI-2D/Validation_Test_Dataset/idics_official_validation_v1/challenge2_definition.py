"""SHINARI analysis settings for the six official iDICs Challenge 2.0 stars.

The official images remain in their downloaded ZIP archives.  This module
defines asset paths, fixed SHINARI settings, and evaluation support records.
It does not redistribute image data.

The dataset and assessment method are described by Reu et al. (2022),
https://doi.org/10.1007/s11340-021-00806-6.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "shinari/idics-challenge2-analysis-definition/4"
SUBSET_SIZES = (9, 19, 29, 39, 49, 59)
PAIR_SPATIAL = "deformed"
PAIR_NOISE = "noise_floor"
ZNCC_MIN_INCLUSIVE = 0.5
POLYNOMIAL_DEGREE = 12
STRAIN_PROFILES = ("affine", "grid5")
# IC-GN shape function for every star and subset size. Changed from
# "affine" (first order) to "quadratic" (second order) on 2026-11-12, after
# development runs on the Star 5 and Star 6 images. The Challenge 2 MEI
# rewards spatial resolution: over the six subset sizes, the mean of the three
# lowest first-order Star 5 displacement MEI values was 0.594 px^2, and the
# second-order function reached 0.345 px^2. The re-evaluation guide
# (PUBLIC_REPRODUCTION.md, published as README.md) records the change,
# including the values that got worse.
ICGN_SHAPE = "quadratic"


@dataclass(frozen=True)
class StarDefinition:
    star: int
    set_id: str
    archive_relative_path: str
    reference_member: str
    deformed_member: str
    noise_member: str | None
    width_px: int
    height_px: int
    quantity: str
    true_amplitude: float
    period_max_px: float

    @property
    def noisy(self) -> bool:
        return self.noise_member is not None

    @property
    def expected_shape(self) -> tuple[int, int]:
        return (self.height_px, self.width_px)

    @property
    def pairs(self) -> tuple[str, ...]:
        if self.noisy:
            return (PAIR_SPATIAL, PAIR_NOISE)
        return (PAIR_SPATIAL,)

    @property
    def selected_field(self) -> str:
        return "v" if self.quantity == "displacement" else "eyy"

    @property
    def cutoff_amplitude(self) -> float:
        return 0.9 * self.true_amplitude

    def as_record(self) -> dict[str, Any]:
        record = asdict(self)
        is_short_star = self.width_px == 2000
        coordinate_term = "paper_x" if is_short_star else "(paper_x-1)"
        period_at_first_paper_x = (
            10.0 + (self.period_max_px - 10.0) / self.width_px
            if is_short_star
            else 10.0
        )
        record.update(
            {
                "noisy": self.noisy,
                "pairs": list(self.pairs),
                "selected_field": self.selected_field,
                "cutoff_amplitude": self.cutoff_amplitude,
                "period_min_px": period_at_first_paper_x,
                "period_at_paper_x_1_px": period_at_first_paper_x,
                "period_equation": (
                    f"10+({self.period_max_px:g}-10)/{self.width_px}*{coordinate_term}"
                ),
            }
        )
        return record


STARS: dict[int, StarDefinition] = {
    1: StarDefinition(
        1,
        "challenge_2_0_star1nonoise",
        "challenge_2/Star1NoNoise.zip",
        "Star1NoNoise/DIC_Challenge_Wave_Reference_NoiseFree.tif",
        "Star1NoNoise/DIC_Challenge_Wave_Deformed_NoiseFree.tif",
        None,
        2000,
        501,
        "displacement",
        0.5,
        150.0,
    ),
    2: StarDefinition(
        2,
        "challenge_2_0_star2noise",
        "challenge_2/Star2Noise.zip",
        "Star2Noise/DIC_Challenge_Wave_Reference_Noisy.tif",
        "Star2Noise/DIC_Challenge_Wave_Deformed_Noisy.tif",
        "Star2Noise/DIC_Challenge_Wave_Noisy2.tif",
        2000,
        501,
        "displacement",
        0.5,
        150.0,
    ),
    3: StarDefinition(
        3,
        "challenge_2_0_star3nonoisestrain",
        "challenge_2/Star3NoNoiseStrain.zip",
        "Star3NoNoiseStrain/DIC_Challenge_Wave_Reference_Strain.tif",
        "Star3NoNoiseStrain/DIC_Challenge_Wave_Deformed_Strain.tif",
        None,
        2000,
        501,
        "strain",
        0.05,
        150.0,
    ),
    4: StarDefinition(
        4,
        "challenge_2_0_star4noisestrain",
        "challenge_2/Star4NoiseStrain.zip",
        "Star4NoiseStrain/DIC_Challenge_Wave_Reference_Strain_Noise.tif",
        "Star4NoiseStrain/DIC_Challenge_Wave_Deformed_Strain_Noise.tif",
        "Star4NoiseStrain/DIC_Challenge_Wave_Strain_Noise2.tif",
        2000,
        501,
        "strain",
        0.05,
        150.0,
    ),
    5: StarDefinition(
        5,
        "challenge_2_0_star5largenoisy",
        "challenge_2/Star5LargeNoisy.zip",
        "Star5LargeNoisy/DIC_Challenge_Star_Noise_Ref.tif",
        "Star5LargeNoisy/DIC_Challenge_Star_Noise_Def.tif",
        "Star5LargeNoisy/DIC_Challenge_Star_Noise.tif",
        4000,
        501,
        "displacement",
        0.5,
        300.0,
    ),
    6: StarDefinition(
        6,
        "challenge_2_0_star6strainnoisy",
        "challenge_2/Star6StrainNoisy.zip",
        "Star6StrainNoisy/DIC_Challenge_Star_Strain_Noise_Ref.tif",
        "Star6StrainNoisy/DIC_Challenge_Star_Strain_Noise_Def.tif",
        "Star6StrainNoisy/DIC_Challenge_Star_Strain_Noise.tif",
        4000,
        501,
        "strain",
        0.05,
        300.0,
    ),
}


def fixed_settings(
    star: StarDefinition,
    subset_size: int,
    strain_profile: str = "affine",
) -> dict[str, Any]:
    """Return the fixed SHINARI settings for one star/subset job."""

    if subset_size not in SUBSET_SIZES:
        raise ValueError(f"unsupported subset size: {subset_size}")
    if strain_profile not in STRAIN_PROFILES:
        raise ValueError(f"unsupported strain profile: {strain_profile}")
    use_grid5 = strain_profile == "grid5"
    return {
        "method": "TplMatch",
        "reference_policy": "fixed",
        "subset_size": subset_size,
        "step_size": 1,
        "search_range": 4,
        "subpixel_method": "icgn",
        "icgn_shape": ICGN_SHAPE,
        "icgn_max_iter": 50,
        "icgn_conv_tol": 1.0e-4,
        "icgn_reject_zncc": ZNCC_MIN_INCLUSIVE,
        "icgn_interp": "bspline5",
        "icgn_fallback": "nan",
        "icgn_seed_retry": True,
        "icgn_seed_retry_max_dev": 2.0,
        "strain_profile": strain_profile,
        "strain_source": "grid" if use_grid5 else (
            "icgn_affine" if star.quantity == "strain" else "grid"
        ),
        "strain_measure": "green_lagrange",
        "update_reference": False,
        "global_motion_comp": False,
        "adaptive_reference": False,
        "progressive_subset": False,
        "displacement_smoothing_sigma": 0.0,
        "strain_window": 5 if use_grid5 else 1,
        "disp_reg_lambda": 0.0,
        "preprocess_blur_sigma": 0.0,
        "preprocess_clahe": False,
        "preprocess_static_layer": False,
        "nmt_enabled": use_grid5,
        "nmt_outlier_threshold": 2.0,
        "nmt_epsilon_px": 0.1,
        "nmt_polyfit_window": 2,
        "nmt_polyfit_degree": 2,
        "nmt_mode": "outliers_only",
        "n_workers": 0,
        "use_gpu": False,
    }


def nominal_horizontal_support(
    star: StarDefinition,
    subset_size: int,
) -> dict[str, int]:
    """Return the nominal SHINARI evaluation count at one-pixel spacing.

    This geometry is independent of how a particular product build handles a
    search window at the physical image edge.
    """

    half = subset_size // 2
    first = half
    last = star.width_px - half - 1
    count = last - first + 1
    if count <= 0:
        raise ValueError("subset leaves no nominal horizontal evaluation points")
    return {
        "geometric_subset_center_first_x_px": first,
        "geometric_subset_center_last_x_px": last,
        "nominal_roi_subset_point_count_per_pair": count,
    }


def _coordinate_sha256(coordinates: tuple[int, ...]) -> str:
    payload = ",".join(str(value) for value in coordinates).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def horizontal_evaluation_support(
    star: StarDefinition,
    subset_size: int,
    settings: dict[str, Any],
    product_x_coordinates: Iterable[float | int],
) -> dict[str, Any]:
    """Freeze the actual product grid without predicting its edge policy.

    POI (point of interest) denotes a subset center.

    The caller must obtain ``product_x_coordinates`` from the product backend
    after reference setup and before any target image is analyzed. The nominal
    SHINARI denominator counts all centers whose subsets fit inside the image;
    the measured grid records any additional exclusions by the product backend.
    """

    nominal = nominal_horizontal_support(star, subset_size)
    geometric_first = nominal["geometric_subset_center_first_x_px"]
    geometric_last = nominal["geometric_subset_center_last_x_px"]
    geometric_count = nominal["nominal_roi_subset_point_count_per_pair"]
    values = tuple(float(value) for value in product_x_coordinates)
    if not values:
        raise ValueError("product backend returned no horizontal evaluation points")
    if any(not value.is_integer() for value in values):
        raise ValueError("product backend x coordinates are not integer pixel centers")
    coordinates = tuple(int(value) for value in values)
    expected_contiguous = tuple(range(coordinates[0], coordinates[-1] + 1))
    if coordinates != expected_contiguous:
        raise ValueError("product backend x coordinates are not contiguous at one-pixel spacing")
    evaluated_first = coordinates[0]
    evaluated_last = coordinates[-1]
    if evaluated_first < geometric_first or evaluated_last > geometric_last:
        raise ValueError("product backend grid extends outside the nominal subset domain")
    evaluated_count = len(coordinates)
    left_excluded = evaluated_first - geometric_first
    right_excluded = geometric_last - evaluated_last
    preexcluded = geometric_count - evaluated_count
    if preexcluded != left_excluded + right_excluded:
        raise ValueError("product-grid and nominal support counts do not reconcile")
    return {
        "counting_scope": (
            "one scored central-row point per x coordinate and image pair; the five "
            "stored analysis rows support strain derivation, not five independent MEI points"
        ),
        "geometric_subset_center_first_x_px": geometric_first,
        "geometric_subset_center_last_x_px": geometric_last,
        "nominal_roi_subset_point_count_per_pair": geometric_count,
        "evaluated_first_x_px": evaluated_first,
        "evaluated_last_x_px": evaluated_last,
        "product_grid_point_count_per_pair": evaluated_count,
        "product_grid_x_coordinate_sha256": _coordinate_sha256(coordinates),
        "preanalysis_left_excluded_point_count_per_pair": left_excluded,
        "preanalysis_right_excluded_point_count_per_pair": right_excluded,
        "preanalysis_image_edge_excluded_point_count_per_pair": preexcluded,
        "product_grid_policy_observed": (
            "full_nominal_subset_grid"
            if preexcluded == 0
            else "product_backend_reduced_nominal_grid"
        ),
        "support_freeze_source": (
            "product DIC backend reference POI grid measured before target analysis"
        ),
        "declared_search_range_px": int(settings.get("search_range", 0)),
        "exclusion_reason": (
            "nominal centers not generated by the product backend during the "
            "pre-analysis support probe remain failed points in the nominal denominator"
        ),
    }


def validate_horizontal_evaluation_support(
    star: StarDefinition,
    subset_size: int,
    settings: dict[str, Any],
    support: dict[str, Any],
) -> dict[str, Any]:
    """Validate a frozen support record without assuming a product edge policy."""

    try:
        first = int(support["evaluated_first_x_px"])
        last = int(support["evaluated_last_x_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("frozen product support lacks valid endpoint coordinates") from exc
    expected = horizontal_evaluation_support(
        star,
        subset_size,
        settings,
        range(first, last + 1),
    )
    if support != expected:
        raise ValueError("frozen product support is internally inconsistent")
    return expected


def freeze_job_evaluation_support(
    job: dict[str, Any],
    product_x_coordinates: Iterable[float | int],
) -> dict[str, Any]:
    """Attach one measured product support to an unresolved planned job."""

    star = STARS[int(job["star"])]
    support = horizontal_evaluation_support(
        star,
        int(job["subset_size"]),
        job["settings"],
        product_x_coordinates,
    )
    job["product_grid_point_count_per_pair"] = support[
        "product_grid_point_count_per_pair"
    ]
    job["evaluation_support"] = support
    job.pop("product_support_status", None)
    return job


def planned_jobs(
    stars: Iterable[int] = STARS,
    subsets: Iterable[int] = SUBSET_SIZES,
    strain_profile: str = "affine",
) -> list[dict[str, Any]]:
    """Build selected jobs and their nominal counts without reading results."""

    star_numbers = tuple(int(value) for value in stars)
    subset_sizes = tuple(int(value) for value in subsets)
    if not star_numbers or not subset_sizes:
        raise ValueError("at least one star and one subset are required")
    unknown_stars = sorted(set(star_numbers) - set(STARS))
    unknown_subsets = sorted(set(subset_sizes) - set(SUBSET_SIZES))
    if unknown_stars:
        raise ValueError(f"unsupported stars: {unknown_stars}")
    if unknown_subsets:
        raise ValueError(f"unsupported subsets: {unknown_subsets}")
    if strain_profile not in STRAIN_PROFILES:
        raise ValueError(f"unsupported strain profile: {strain_profile}")
    if len(set(star_numbers)) != len(star_numbers):
        raise ValueError("duplicate star selection")
    if len(set(subset_sizes)) != len(subset_sizes):
        raise ValueError("duplicate subset selection")

    jobs: list[dict[str, Any]] = []
    # Preserve the caller's star order and sort subset sizes within each star.
    # Duplicate and unsupported selections were rejected above.
    for star_number in star_numbers:
        star = STARS[star_number]
        for subset_size in sorted(subset_sizes):
            settings = fixed_settings(star, subset_size, strain_profile)
            nominal = nominal_horizontal_support(star, subset_size)
            jobs.append(
                {
                    "job_id": f"star{star_number}_subset{subset_size:03d}",
                    "star": star_number,
                    "subset_size": subset_size,
                    "planned_point_count_per_pair": nominal[
                        "nominal_roi_subset_point_count_per_pair"
                    ],
                    "product_support_status": (
                        "must_be_measured_from_product_backend_before_plan_write"
                    ),
                    "pairs": list(star.pairs),
                    "settings": settings,
                }
            )
    return jobs


def default_asset_root() -> Path:
    return Path(__file__).resolve().parent / "work" / "official_downloads"


def default_runs_root() -> Path:
    return Path(__file__).resolve().parent / "work" / "runs"
