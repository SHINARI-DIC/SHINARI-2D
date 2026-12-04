#!/usr/bin/env python3
"""Export one completed publication-final run as image-free public result files.

The original run record is not modified.  This step formats recorded results
for publication; it does not rescore them, change the analysis conditions,
rerun DIC, or export development-mode runs.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

import run_official_validation as campaign
from score_challenge2 import PROFILE_GUI_DEFAULT as UNCORRECTED_SCORING_PROFILE


SCHEMA = "shinari/idics-public-results/1"
PUBLIC_C1_COMMON = "c1-common-setting"
PUBLIC_C1_STAGE_NAMES = {
    campaign.STAGE_C1_COMMON: PUBLIC_C1_COMMON,
    campaign.STAGE_C1_CONDITION: campaign.STAGE_C1_CONDITION,
    campaign.STAGE_C1_DENSITY: campaign.STAGE_C1_DENSITY,
}
OUTPUT_FILES = frozenset({
    "summary.json", "settings.json", "provenance.json", "README.md",
    "DATA_DICTIONARY.md", "sample1.dicproj",
})
SETTING_KEYS = frozenset("""
method subset_size step_size search_range subpixel_method icgn_interp icgn_shape
icgn_max_iter icgn_conv_tol icgn_reject_zncc icgn_fallback icgn_seed_retry
icgn_seed_retry_max_dev strain_source strain_window displacement_smoothing_sigma
disp_reg_lambda preprocess_blur_sigma preprocess_clahe preprocess_static_layer
use_gpu n_workers update_reference reference_policy fixed_reference_carryover
adaptive_reference global_motion_comp progressive_subset strain_measure strain_profile
nmt_enabled nmt_epsilon_px nmt_mode nmt_outlier_threshold nmt_polyfit_degree nmt_polyfit_window
""".split())
COVERAGE_KEYS = frozenset("""
planned_tiff_count success_tiff_count failed_tiff_count planned_comparison_count
success_comparison_count failed_comparison_count quantitative_condition_count
successfully_scored_quantitative_condition_count failed_quantitative_condition_count
nominal_requested_subset_point_count product_subset_point_count
image_edge_preexcluded_subset_point_count product_invalid_subset_point_count
finite_subset_point_count unavailable_subset_point_count requested_range_finite_density
geometric_retention_ratio product_grid_success_ratio
""".split())
METRIC_SCALARS = frozenset("""
planned_point_count valid_point_count failed_point_count valid_fraction mean_bias
standard_deviation rmse_valid_points rmse_official_planned_denominator max_abs_error
vector_valid_point_count vector_failed_point_count
vector_rmse_official_planned_denominator_px recovered_vertical_step_px step_bias_px
planned_plateau_point_count valid_plateau_point_count failed_plateau_point_count
plateau_valid_fraction top_v_standard_deviation_px bottom_v_standard_deviation_px
mean_error_deg sample_standard_deviation_deg mean_measured_angle_deg
planned_angle_point_count valid_angle_point_count failed_angle_point_count
undefined_center_point_count vector_displacement_rmse_official_planned_denominator_px_supplementary
measured_mean_exx undefined_center_line_excluded_count official_planned_point_count
within_point_count percent failed_points_count_as_outside
mean_u_px mean_bias_px standard_deviation_u_px standard_deviation_px
mean_v_px max_abs_bias mean_line_standard_deviation mean_noise
measured_mean_u_px measured_median_u_px field_standard_deviation_px
measured_angle_mean_deg angle_error_mean_deg angle_error_sample_standard_deviation_deg
standard_deviation_ddof planned_line_count_for_noise valid_line_count_for_noise
missing_line_count_for_noise mean_within_line_standard_deviation
planned_line_count_for_bias valid_line_count_for_bias missing_line_count_for_bias
max_abs_line_mean_bias gross_error_threshold_px gross_error_count gross_error_fraction_of_planned
planned_boundary_at_risk_count valid_boundary_at_risk_count gross_error_count_at_boundary
max_abs_u_error_at_boundary_px
""".split())
METRIC_GROUPS = frozenset("""
u v exx eyy exy displacement_u displacement_v strain_exx strain_eyy
displacement_u_line displacement_v_line strain_exx_line strain_eyy_line
official_pointwise_angle displacement_u_supplementary displacement_v_supplementary
vertical_zero_motion strain_exx_step_including_filter_rolloff
left_positive_strain_plateau right_negative_strain_plateau
primary_mean_horizontal_u vertical_zero_motion_diagnostic all_output_pointwise_diagnostic
commanded_support_boundary_diagnostic displacement_within_0_05_px
strain_within_10_percent_full_range
interior_u
""".split())


def _format_public_number(
    value: float, significant_digits: int = 3, *, keep_trailing_zeros: bool = True
) -> str:
    """Format a compact value, writing magnitudes below 1 without e-notation.

    Values of magnitude 1 or larger keep the general format, so a value whose integer
    part has more digits than ``significant_digits`` stays in e-notation (1000 gives
    ``1e+03`` at three digits).

    Measured values keep trailing zeros, so every value in a table or range shows
    the same number of significant digits (71.0, not 71; 0.000680, not 0.00068).
    Exact design values, such as a known rotation angle or a fixed threshold, pass
    ``keep_trailing_zeros=False`` and stay in their shortest form (10, 0.1).
    """

    if value == 0:
        return "0"
    text = f"{value:.{significant_digits}g}"
    if "e" in text.lower():
        if abs(value) >= 1.0:
            return text
        decimal_places = max(
            0,
            significant_digits - 1 - math.floor(math.log10(abs(value))),
        )
        text = f"{value:.{decimal_places}f}"
        return text if keep_trailing_zeros else text.rstrip("0").rstrip(".")
    if keep_trailing_zeros:
        return f"{value:#.{significant_digits}g}".rstrip(".")
    return text


C2_JOB_KEYS = frozenset("""
job_id star subset_size quantity selected_field scoring_profile job_metric_valid
planned_pair_count valid_pair_metric_count failed_pair_metric_count
nominal_roi_subset_point_count_per_pair product_grid_point_count_per_pair
preanalysis_image_edge_excluded_point_count_per_pair
postanalysis_invalid_point_count_all_pairs valid_point_count_all_pairs
exact_l10_observed l10_px spatial_resolution_status noise_sample_std_ddof1 mei
mei_status gross_error_count
""".split())
C2_PAIR_KEYS = frozenset("""
star subset_size pair metric_valid selected_field scoring_profile
nominal_roi_subset_point_count product_grid_point_count
preanalysis_image_edge_excluded_point_count postanalysis_invalid_point_count
valid_point_count failed_point_count valid_fraction l10_px spatial_resolution_status
fit_rmse fit_max_abs_residual noise_sample_std_ddof1 true_amplitude
""".split())
C2_STAR_KEYS = frozenset("""
star quantity planned_subset_count valid_job_count exact_l10_count
right_censored_l10_count left_censored_l10_count exact_mei_count official_mean_three_lowest_mei
official_mean_three_lowest_mei_valid official_summary_unavailable_reason
gross_error_subset_selected_in_official_three
""".split())
LABEL = re.compile(r"[A-Za-z0-9_. -]{1,160}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
LOCAL_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|file://|(?:^|\s)/(?:Users|home|tmp|mnt|var|private)/)")


class PublicExportError(ValueError):
    """The source run or the public output fails a requirement for export."""


# Fixed parameters that a start record can name as chosen after earlier results
# were viewed, with the name the result report gives each one. The report never
# quotes the recorded note: it can cite internal documents.
SELECTION_AFTER_RESULTS_PARAMETERS = {
    "challenge2_icgn_shape": "the Challenge 2 IC-GN shape function",
}
SELECTION_NOTE_MAX_CHARS = 2000


def _recorded_selection_timing(start: Mapping[str, Any]) -> tuple[bool | None, str | None]:
    """Read when the run's fixed settings were chosen, from its start record.

    Returns the recorded flag and its note. A run that records no flag gives
    (None, None), as exports did before the start record carried this
    statement. The note is published as recorded, so it must be one printable
    line without a local absolute path.
    """

    fixed = start.get("fixed_parameters")
    if not isinstance(fixed, Mapping) or "selection_after_viewing_results" not in fixed:
        return None, None
    selected = fixed["selection_after_viewing_results"]
    if not isinstance(selected, bool):
        raise PublicExportError("the recorded selection timing must be true or false")
    note = fixed.get("selection_after_viewing_results_detail")
    if note is None:
        return selected, None
    if (
        not isinstance(note, str) or not note.strip()
        or len(note) > SELECTION_NOTE_MAX_CHARS or not note.isprintable()
        or LOCAL_PATH.search(note)
    ):
        raise PublicExportError(
            "the recorded selection note must be one printable line without a local path"
        )
    return selected, note


# Section of the re-evaluation guide that describes how the Challenge 2 shape
# function was compared; the report links to it when it names that choice.
SHAPE_FUNCTION_GUIDE_ANCHOR = "challenge-2-shape-function"


def _selection_after_results_sentence(note: Any, reevaluation_guide: str | None = None) -> str:
    """Report sentence for a run that chose some settings after viewing results.

    It names only the recognized parameters that the note mentions and leaves
    the note itself in settings.json. When it names the Challenge 2 shape
    function and a re-evaluation guide link is given, it also points to the
    guide's section on that comparison.
    """

    if not isinstance(note, str):
        return (
            "The recorded plan says at least one setting was chosen after earlier "
            "results had been viewed, without naming it."
        )
    named = [
        name for key, name in SELECTION_AFTER_RESULTS_PARAMETERS.items()
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])", note)
    ]
    subject = (
        " and ".join(named) + (" was" if len(named) == 1 else " were")
        if named else "at least one setting was"
    )
    sentence = (
        f"The recorded plan says {subject} chosen after earlier results had been "
        "viewed; settings.json keeps the full recorded note "
        "(`parameters_selected_after_observing_results_detail`)"
    )
    guide = reevaluation_guide.partition("#")[0] if isinstance(reevaluation_guide, str) else ""
    if SELECTION_AFTER_RESULTS_PARAMETERS["challenge2_icgn_shape"] in named and guide:
        sentence += (
            f", and the [re-evaluation guide]({guide}#{SHAPE_FUNCTION_GUIDE_ANCHOR}) "
            "describes the comparison"
        )
    return sentence + "."


def _recorded_correction_state(
    challenge1_settings: Mapping[str, Any],
    challenge2_score: Mapping[str, Any],
    challenge2_settings: Mapping[str, Any] | None = None,
) -> tuple[bool | None, bool | None]:
    """Read from the run record whether outlier correction entered the scores.

    Returns ``(correction_enabled, optional_correction_arrays_are_not_the_published_scoring_view)``.
    Correction is stated as off only when every Challenge 1 condition records
    ``nmt_enabled`` as false and every published Challenge 2 score, including
    the star summaries, records the uncorrected scoring profile; the result is
    then ``(False, True)``: no published score used corrected values, whether
    or not a Challenge 2 condition also computed optional corrected arrays
    (each condition's ``nmt_enabled`` records that). A Challenge 1 design whose
    conditions cannot be read (not a non-empty mapping) leaves the state
    unestablished. Otherwise both values are None, never a guess.
    ``challenge2_settings`` is accepted for callers that still pass it and does
    not change the result.
    """

    designs = list(challenge1_settings.values())
    if not designs or not all(isinstance(design, Mapping) and design for design in designs):
        return None, None
    c1_rows = [row for design in designs for row in design.values()]
    c1_off = bool(c1_rows) and all(
        isinstance(row, Mapping) and row.get("nmt_enabled") is False for row in c1_rows
    )
    scored_rows = [
        *challenge2_score.get("job_metrics", []), *challenge2_score.get("pair_metrics", []),
    ]
    c2_uncorrected = (
        challenge2_score.get("top_level_metrics_profile") == UNCORRECTED_SCORING_PROFILE
        and bool(scored_rows)
        and all(
            isinstance(row, Mapping) and row.get("scoring_profile") == UNCORRECTED_SCORING_PROFILE
            for row in scored_rows
        )
    )
    if not (c1_off and c2_uncorrected):
        return None, None
    return False, True


# Challenge 2 fields that the scoring reads along the central image row, with
# the name the report gives each one.
SCORED_FIELD_NAMES = {"v": "vertical displacement", "eyy": "vertical normal strain"}


def _scored_fields_by_star(summary: Any) -> dict[str, list[str]] | None:
    """Group the Challenge 2 stars by the field their scores read.

    Every condition and pair row must record ``selected_field`` as one of
    ``SCORED_FIELD_NAMES`` and each star must read a single field; otherwise
    None, so that no field is named that the record does not show.
    """

    c2 = summary.get("challenge2") if isinstance(summary, Mapping) else None
    if not isinstance(c2, Mapping):
        return None
    rows = [*(c2.get("conditions") or []), *(c2.get("pairs") or [])]
    if not rows:
        return None
    fields_by_star: dict[int, set[str]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            return None
        star, field = row.get("star"), row.get("selected_field")
        if not isinstance(star, int) or isinstance(star, bool) or field not in SCORED_FIELD_NAMES:
            return None
        fields_by_star.setdefault(star, set()).add(field)
    if any(len(fields) != 1 for fields in fields_by_star.values()):
        return None
    grouped: dict[str, list[str]] = {}
    for star, fields in sorted(fields_by_star.items()):
        grouped.setdefault(next(iter(fields)), []).append(f"star{star}")
    return {field: grouped[field] for field in SCORED_FIELD_NAMES if field in grouped}


def _scored_fields_match_star_quantities(summary: Any) -> bool:
    """Whether the record pairs every displacement star with ``v`` and every strain star with ``eyy``.

    The quantity of each star is read from the star summaries and the
    condition rows, which must agree; the field from ``_scored_fields_by_star``.
    Only then may the data dictionary name the field by the kind of star.
    """

    fields = _scored_fields_by_star(summary)
    if fields is None:
        return False
    c2 = summary["challenge2"]
    quantities: dict[str, set[Any]] = {}
    for row in [*(c2.get("stars") or []), *(c2.get("conditions") or [])]:
        if not isinstance(row, Mapping):
            return False
        star = row.get("star")
        if not isinstance(star, int) or isinstance(star, bool):
            return False
        quantities.setdefault(f"star{star}", set()).add(row.get("quantity"))
    expected = {"v": "displacement", "eyy": "strain"}
    return all(
        quantities.get(name) == {expected[field]}
        for field, names in fields.items() for name in names
    )


def _relative_link(value: str) -> str:
    """Accept a re-evaluation guide link only as a relative POSIX path.

    A colon anywhere (a drive or a URL scheme such as ``mailto:``), percent
    encoding, a home-directory ``~``, and characters that end a Markdown link
    are rejected.
    """

    if (
        not isinstance(value, str) or not value or "\\" in value
        or ":" in value or "%" in value or value.startswith(("/", "~"))
        or LOCAL_PATH.search(value)
        or any(ch.isspace() or ch in "()<>" or ord(ch) < 32 for ch in value)
    ):
        raise PublicExportError(
            "the re-evaluation guide link must be a relative path with forward slashes"
        )
    return value


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise PublicExportError("non-finite public scalar; missing values must be null")
        return value
    if isinstance(value, str) and LABEL.fullmatch(value):
        return value
    raise PublicExportError("a public scalar contains an unsupported value or local path")


def _pick(row: Mapping[str, Any], keys: frozenset[str]) -> dict[str, Any]:
    return {key: _scalar(row[key]) for key in sorted(keys) if key in row}


def _relative_name(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise PublicExportError("expected an official relative member name")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or any(ord(c) < 32 for c in value):
        raise PublicExportError("unsafe relative member name")
    return value


def _metrics(score: Any) -> dict[str, Any] | None:
    if score is None:
        return None
    if not isinstance(score, Mapping):
        raise PublicExportError("metric summary is not an object")
    output = _pick(score, METRIC_SCALARS | {"metric_family"})
    for key in sorted(METRIC_GROUPS):
        if isinstance(score.get(key), Mapping):
            output[key] = _metrics(score[key])
    # No truth values, fitted series, raw points, errors, or arbitrary new keys.
    return output


def _child(run_root: Path, stage: str) -> tuple[Path, dict[str, Any]]:
    record = campaign.load_json(campaign.stage_complete_path(run_root, stage))
    path = campaign.resolve_run_artifact(run_root, record["child"], "sealed child")
    return path, record


def read_verified_campaign(run_root: Path) -> dict[str, Any]:
    """Check that the run is a complete publication-final run that passes the
    stage-record, semantic, and file-seal checks, then load its scores."""
    start = campaign.load_json(run_root / "run_manifest_start.json")
    if start.get("mode") != "publication-final":
        raise PublicExportError("development evidence cannot be exported as publication-final")
    final = campaign.verify_final_summary(run_root, start, "publication-final")
    if (final.get("status") != "complete"
            or final.get("publication_final_integrity_valid") is not True
            or final.get("official_groups", {}).get("processed") != 25):
        raise PublicExportError("the complete, integrity-valid 25-group run is required")
    scores = {}
    children = {}
    for stage in (campaign.STAGE_C1_COMMON, campaign.STAGE_C1_CONDITION,
                  campaign.STAGE_C1_DENSITY):
        child, _ = _child(run_root, stage)
        manifest = campaign.load_json(child / "run_manifest.json")
        score_path = campaign.require_artifact_below(
            child / manifest["completion"]["score_summary"], child, "Challenge 1 score")
        scores[stage] = campaign.load_json(score_path)
        children[stage] = child
    child, record = _child(run_root, campaign.STAGE_C2_GRID5)
    c2_score_path = campaign.require_artifact_below(
        campaign.resolve_run_artifact(run_root, record["details"]["score"], "Challenge 2 score"),
        child, "Challenge 2 score")
    return {"start": start, "final": final, "c1": scores, "children": children,
            "c2": campaign.load_json(c2_score_path),
            "c2_plan": campaign.load_json(child / "campaign_plan.json")}


def _c1_public(score: Mapping[str, Any]) -> dict[str, Any]:
    groups = []
    for row in score["set_summaries"]:
        groups.append(_pick(row, COVERAGE_KEYS | {"set_name", "set_kind", "reference_policy"}))
    frames = []
    for row in score["frame_scores"]:
        frame = _pick(row, COVERAGE_KEYS | {
            "set_name", "frame_ordinal", "is_reference_image", "execution_status",
            "scoring_status", "accuracy_condition_status", "quantitatively_scored",
        })
        frame["official_image"] = _relative_name(row["member_path"])
        frame["metrics"] = _metrics(row.get("score"))
        # Exception text can contain local filenames. Publish a stable category;
        # causes are reviewed in the narrative, never copied from raw tracebacks.
        frame["failure_category"] = (
            "analysis_failed" if row.get("execution_status") != "success" else
            "score_failed" if row.get("scoring_status") == "failed" else
            "no_pointwise_truth" if (not row.get("is_reference_image")
                                     and not row.get("quantitatively_scored")) else None
        )
        frames.append(frame)
    return {"groups": groups, "frames": frames}


def build_public_payloads(data: Mapping[str, Any], run_root: Path) -> dict[str, dict[str, Any]]:
    c1 = {
        PUBLIC_C1_STAGE_NAMES[stage]: _c1_public(score)
        for stage, score in data["c1"].items()
    }
    common_groups = c1[PUBLIC_C1_COMMON]["groups"]
    if {row["set_name"] for row in common_groups} != set(campaign.C1_ALL_SETS):
        raise PublicExportError("all 19 Challenge 1 groups must remain in the public summary")
    c2 = data["c2"]
    stars = [_pick(row, C2_STAR_KEYS) for row in c2["star_summaries"]]
    jobs = [_pick(row, C2_JOB_KEYS) for row in c2["job_metrics"]]
    pairs = [_pick(row, C2_PAIR_KEYS) for row in c2["pair_metrics"]]
    if ({row["star"] for row in stars} != set(campaign.C2_STARS)
            or len(jobs) != 36 or len(pairs) != 60):
        raise PublicExportError("all 6 stars, 36 conditions, and 60 pairs are required")
    for original, projected in zip(c2["pair_metrics"], pairs):
        projected["failure_category"] = "metric_unavailable" if original.get("metric_failure") else None
    settings = {}
    for stage, score in data["c1"].items():
        settings[PUBLIC_C1_STAGE_NAMES[stage]] = {
            _scalar(name): _pick(values, SETTING_KEYS)
            for name, values in score["settings_by_set"].items()
        }
    final = data["final"]
    summary = {
        "schema": SCHEMA, "evidence_stage": "publication_final",
        "official_groups": _pick(final["official_groups"], frozenset({
            "planned", "present", "valid_inputs", "processed", "unprocessed"})),
        "challenge1": c1,
        "challenge2": {"stars": stars, "conditions": jobs, "pairs": pairs},
        "sample1_project": {"status": "not_created_yet"},
        "scope": {
            "numerical_accuracy_is_not_execution_success": True,
            "failed_conditions_are_retained": True,
            "participant_distribution_is_not_a_pass_threshold": True,
            "sample14_spatial_resolution_not_validated": True,
            "gui_setup_preprocessing_and_batch_not_proved_by_this_campaign": True,
        },
    }
    start = data["start"]
    environment = dict(start["environment"])
    environment["python_version"] = str(environment["python_version"]).split()[0]
    provenance = {
        "schema": "shinari/idics-public-provenance/1",
        "analysis_commit": _scalar(start["git"]["head"]),
        "environment": _pick(environment, frozenset({
            "shinari_version", "python_version", "numpy_version", "opencv_version",
            "scipy_version", "tifffile_version", "python", "numpy", "opencv", "scipy", "tifffile",
        })),
        "original_final_summary_sha256": campaign.sha256_file(run_root / campaign.FINAL_SUMMARY_NAME),
        "original_final_seal_sha256": campaign.sha256_file(run_root / campaign.FINAL_SUMMARY_SEAL_NAME),
        "source_files": [
            {"name": _relative_name(record["path"]), "sha256": _digest(record["sha256"])}
            for record in start["source_files"]
        ],
        "exporter_sha256": campaign.sha256_file(Path(__file__)),
        "original_campaign_is_not_modified": True,
        "full_execution_record_included": False,
    }
    # The correction view and the selection timing are read from this sealed
    # run's own records; neither is inferred from the projected numbers.
    selected_after_results, selection_note = _recorded_selection_timing(start)
    c2_settings = {
        _scalar(job["job_id"]): _pick(job["settings"], SETTING_KEYS)
        for job in data["c2_plan"]["jobs"]
    }
    correction_enabled, optional_arrays_not_scored = _recorded_correction_state(settings, c2)
    public_settings = {
        "schema": "shinari/idics-public-settings/1", "challenge1": settings,
        "challenge2_stars": list(campaign.C2_STARS),
        "challenge2_subsets_px": list(campaign.C2_SUBSETS),
        "challenge2_settings_by_condition": c2_settings,
        "challenge2_strain_profile": "grid5",
        "correction_enabled": correction_enabled,
        "optional_correction_arrays_are_not_the_published_scoring_view": (
            optional_arrays_not_scored
        ),
        "parameters_selected_after_observing_results": selected_after_results,
        "official_input_catalog_sha256": _analysis_time_sha256(start, "source_catalog.json"),
        "challenge1_protocol_sha256": _analysis_time_sha256(start, "challenge1_protocol.json"),
    }
    if selection_note is not None:
        public_settings["parameters_selected_after_observing_results_detail"] = selection_note
    return {"summary.json": summary, "settings.json": public_settings,
            "provenance.json": provenance}


def _digest(value: Any) -> str:
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise PublicExportError("invalid source fingerprint")
    return value


def _analysis_time_sha256(start: Mapping[str, Any], name: str) -> str:
    """Return the analysis-time SHA-256 of a suite file.

    The run's ``source_files`` records (the ones copied to provenance.json)
    name each file by its repository-relative POSIX path.  When the run
    recorded this file, that fingerprint is used; only a run without such a
    record falls back to hashing the file beside this exporter now.
    """

    try:
        key = (campaign.HERE.resolve() / name).relative_to(
            campaign.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        key = None
    if key is not None:
        for record in start["source_files"]:
            if record["path"] == key:
                return _digest(record["sha256"])
    return campaign.sha256_file(campaign.HERE / name)


def write_sample1_project(data: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Package the fixed Sample 1 condition; never select a better-looking case."""
    if str(campaign.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(campaign.REPO_ROOT))
    from src.core.dic_engine import DICResult
    from src.core.io_handler import ProjectFile
    from src.gui.batch_panel import _build_dicproj_preset

    score = data["c1"][campaign.STAGE_C1_COMMON]
    all_rows = [row for row in score["frame_scores"] if row["set_name"] == "sample1"]
    rows = sorted((row for row in all_rows if not row["is_reference_image"]),
                  key=lambda row: row["frame_ordinal"])
    reference_rows = [row for row in all_rows if row["is_reference_image"]]
    if (len(all_rows) != 21 or [row["frame_ordinal"] for row in rows] != list(range(1, 21))
            or len(reference_rows) != 1
            or any(row["execution_status"] != "success" for row in rows)):
        return {"status": "omitted_incomplete_sample1", "fixed_condition": "sample1_common"}
    child = data["children"][campaign.STAGE_C1_COMMON]
    results = []
    for row in rows:
        raw_path = campaign.require_artifact_below(
            child / _relative_name(row["raw_npz"]), child, "Sample 1 numerical result")
        if campaign.sha256_file(raw_path) != _digest(row["raw_npz_sha256"]):
            raise PublicExportError("Sample 1 numerical result changed after verification")
        with np.load(raw_path, allow_pickle=False) as raw:
            fields = {key: np.array(raw[key], dtype=np.float64, copy=True)
                      for key in ("ref_x", "ref_y", "u", "v", "correlation", "exx", "eyy", "exy")}
        u, v = fields["u"], fields["v"]
        results.append(DICResult(
            displacements=np.stack((u, v), axis=-1), correlation=fields["correlation"],
            exx=fields["exx"], eyy=fields["eyy"], exy=fields["exy"],
            grid_x=fields["ref_x"] + np.where(np.isfinite(u), u, 0.0),
            grid_y=fields["ref_y"] + np.where(np.isfinite(v), v, 0.0), backend="OpenCV/TplMatch"))
    sample1_settings = _pick(score["settings_by_set"]["sample1"], SETTING_KEYS)
    # Use the strain definition that the run recorded for Sample 1; a run that
    # records none keeps the engine default.
    recorded_measure = sample1_settings.get("strain_measure")
    strain_measure = (
        recorded_measure if isinstance(recorded_measure, str) and recorded_measure
        else "engineering"
    )
    preset = _build_dicproj_preset(
        params_dict=sample1_settings,
        # The ordinary project format includes reference image 0 in its
        # half-open source range; saved result k belongs to source image k+1.
        job_dict={"fps": 0.0, "start_frame": 0, "end_frame": 21, "step": 1},
        extra_preset={"strain_measure": strain_measure, "correction_enabled": False})
    preset.update({"source_file_order": "natural", "analysis_strain_measure": strain_measure})
    output = directory / "sample1.dicproj"
    ProjectFile.save(str(output), preset=preset, results=results,
                     source_path="Sample1", source_mode="folder", reference_frame=None)
    with zipfile.ZipFile(output) as archive:
        if set(archive.namelist()) != {"project.json", "results.npz"}:
            raise PublicExportError("unexpected or image-bearing project member")
        metadata = json.loads(archive.read("project.json"))
        _audit_public_strings(metadata)
        with np.load(io.BytesIO(archive.read("results.npz")), allow_pickle=False) as numeric:
            if set(numeric.files) != {"u", "v", "exx", "eyy", "exy", "correlation", "grid_x", "grid_y"}:
                raise PublicExportError("unexpected project array")
            if any(numeric[name].dtype != np.dtype(np.float64) for name in numeric.files):
                raise PublicExportError("unexpected project numeric dtype")
    restored = ProjectFile.load(str(output))
    if restored.reference_frame is not None or len(restored.results) != len(results):
        raise PublicExportError("image-free project failed its read-back contract")
    for expected, observed in zip(results, restored.results):
        for name in ("u", "v", "exx", "eyy", "exy", "correlation", "grid_x", "grid_y"):
            expected_field = np.asarray(getattr(expected, name))
            observed_field = np.asarray(getattr(observed, name))
            if (expected_field.dtype != observed_field.dtype
                    or not np.array_equal(expected_field, observed_field, equal_nan=True)):
                raise PublicExportError("project numerical read-back differs")
    return {"status": "included_without_images", "file": output.name,
            "fixed_condition": "sample1_common", "result_frame_count": len(results),
            "official_archive": "Sample1.zip",
            "official_images": [_relative_name(row["member_path"]) for row in (*reference_rows, *rows)],
            "source_relative_folder": "Sample1", "reference_image_embedded": False,
            "numerical_storage": "product project format; float64 result fields",
            "tracked_grid_reconstructed_from_reference_grid_and_finite_displacement": True}


def _audit_public_strings(value: Any) -> None:
    if isinstance(value, str):
        if LOCAL_PATH.search(value):
            raise PublicExportError("local absolute path in public output")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _audit_public_strings(key)
            _audit_public_strings(item)
    elif isinstance(value, list):
        for item in value:
            _audit_public_strings(item)


def render_readme(
    summary: Mapping[str, Any],
    *,
    provenance: Mapping[str, Any] | None = None,
    presentation_version: str | None = None,
    settings: Mapping[str, Any] | None = None,
    reevaluation_guide: str = "../README.md",
) -> str:
    """Render a reader-facing technical report without changing recorded results.

    The report states only the analysis version recorded in ``provenance``;
    ``presentation_version`` is accepted so callers can pass the release that
    renders the report, and does not change the text.
    """

    challenge1 = summary.get("challenge1", {})
    common_stage = challenge1.get(PUBLIC_C1_COMMON, {})
    condition_stage = challenge1.get(campaign.STAGE_C1_CONDITION, {})
    density_stage = challenge1.get(campaign.STAGE_C1_DENSITY, {})
    common_groups = list(common_stage.get("groups", []))
    condition_groups = list(condition_stage.get("groups", []))
    density_groups = list(density_stage.get("groups", []))
    common_frames = list(common_stage.get("frames", []))
    condition_frames = list(condition_stage.get("frames", []))
    density_frames = list(density_stage.get("frames", []))
    c2 = summary.get("challenge2", {})
    stars = list(c2.get("stars", []))
    conditions = list(c2.get("conditions", []))
    pairs = list(c2.get("pairs", []))

    def finite(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def integer(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    def fmt(value: Any, digits: int = 3, *, exact: bool = False) -> str:
        if not finite(value):
            return "not available"
        return _format_public_number(float(value), digits, keep_trailing_zeros=not exact)

    def fmt_count(value: Any) -> str:
        return f"{int(value):,}" if integer(value) else "not available"

    def rows_for(rows: list[Any], name: str) -> list[Mapping[str, Any]]:
        return [row for row in rows if isinstance(row, Mapping)
                and row.get("set_name") == name and row.get("is_reference_image") is False]

    def complete_declared_rows(
        groups: list[Any], rows: list[Any], name: str
    ) -> list[Mapping[str, Any]]:
        """Return an image series only when every declared target row is present."""

        group_rows = [
            row for row in groups
            if isinstance(row, Mapping) and row.get("set_name") == name
        ]
        selected = rows_for(rows, name)
        if len(group_rows) != 1 or not integer(group_rows[0].get("planned_comparison_count")):
            return []
        planned = int(group_rows[0]["planned_comparison_count"])
        ordinals = [row.get("frame_ordinal") for row in selected]
        if (
            len(selected) != planned
            or any(not integer(value) for value in ordinals)
            or sorted(int(value) for value in ordinals) != list(range(1, planned + 1))
        ):
            return []
        return sorted(selected, key=lambda row: int(row["frame_ordinal"]))

    def nested(row: Mapping[str, Any], *keys: str) -> Any:
        value: Any = row
        for key in keys:
            if not isinstance(value, Mapping):
                return None
            value = value.get(key)
        return value

    def values(rows: list[Mapping[str, Any]], *keys: str) -> list[float]:
        return [float(value) for row in rows if finite(value := nested(row, *keys))]

    def complete_values(rows: list[Mapping[str, Any]], *keys: str) -> list[float]:
        """Return a series only when every target row supplies the finite measure."""

        found = values(rows, *keys)
        return found if rows and len(found) == len(rows) else []

    def value_range(rows: list[Mapping[str, Any]], *keys: str) -> str:
        found = complete_values(rows, *keys)
        if not found:
            return "not available"
        return f"{fmt(min(found))}–{fmt(max(found))}"

    def with_unit(value: str, unit: str) -> str:
        return value if value == "not available" else f"{value} {unit}"

    def sum_field(rows: list[Mapping[str, Any]], key: str) -> int | None:
        found = [row.get(key) for row in rows]
        if not found or any(not integer(value) for value in found):
            return None
        return sum(int(value) for value in found)

    def coverage(rows: list[Mapping[str, Any]]) -> tuple[int | None, int | None, float | None]:
        valid = sum_field(rows, "finite_subset_point_count")
        planned = sum_field(rows, "nominal_requested_subset_point_count")
        ratio = valid / planned if valid is not None and planned else None
        return valid, planned, ratio

    def metric_coverage(rows: list[Mapping[str, Any]], component: str) -> tuple[int | None, int | None]:
        planned_values = [nested(row, "metrics", component, "planned_point_count") for row in rows]
        valid_values = [nested(row, "metrics", component, "valid_point_count") for row in rows]
        if (not planned_values or len(planned_values) != len(rows)
                or any(not integer(value) for value in planned_values + valid_values)):
            return None, None
        return sum(int(value) for value in valid_values), sum(int(value) for value in planned_values)

    def vector_coverage(rows: list[Mapping[str, Any]]) -> tuple[int | None, int | None]:
        valid_values = [nested(row, "metrics", "vector_valid_point_count") for row in rows]
        failed_values = [nested(row, "metrics", "vector_failed_point_count") for row in rows]
        if (not valid_values or len(valid_values) != len(rows)
                or any(not integer(value) for value in valid_values + failed_values)):
            return None, None
        valid = sum(int(value) for value in valid_values)
        return valid, valid + sum(int(value) for value in failed_values)

    def pair_coverage(role: str) -> tuple[int | None, int | None]:
        selected = [row for row in pairs if isinstance(row, Mapping) and row.get("pair") == role]
        valid = [row.get("valid_point_count") for row in selected]
        planned = [row.get("nominal_roi_subset_point_count") for row in selected]
        if not selected or any(not integer(value) for value in valid + planned):
            return None, None
        return sum(int(value) for value in valid), sum(int(value) for value in planned)

    def percent(value: Any) -> str:
        return f"{100.0 * float(value):.2f}%" if finite(value) else "not available"

    def star_row(number: int) -> Mapping[str, Any]:
        found = [
            row for row in stars
            if isinstance(row, Mapping) and row.get("star") == number
        ]
        return found[0] if len(found) == 1 else {}

    declared_c2_subsets: set[int] | None = None
    if isinstance(settings, Mapping) and "challenge2_subsets_px" in settings:
        recorded_subsets = settings.get("challenge2_subsets_px")
        declared_c2_subsets = (
            {int(value) for value in recorded_subsets}
            if isinstance(recorded_subsets, list)
            and recorded_subsets
            and all(integer(value) for value in recorded_subsets)
            and len(set(recorded_subsets)) == len(recorded_subsets)
            else set()
        )

    def condition_rows_for_star(number: int) -> list[Mapping[str, Any]]:
        declared_star = star_row(number)
        planned = declared_star.get("planned_subset_count")
        selected = [
            row for row in conditions
            if isinstance(row, Mapping) and row.get("star") == number
        ]
        subsets = [row.get("subset_size") for row in selected]
        if (
            not integer(planned) or not selected or len(selected) != int(planned)
            or any(not integer(value) for value in subsets)
            or len(set(subsets)) != len(subsets)
            or (
                declared_c2_subsets is not None
                and (not declared_c2_subsets or set(int(value) for value in subsets) != declared_c2_subsets)
            )
        ):
            return []
        return sorted(selected, key=lambda row: int(row["subset_size"]))

    c2_star_numbers = [
        row.get("star") for row in stars if isinstance(row, Mapping)
    ]
    c2_conditions_complete = (
        bool(c2_star_numbers)
        and len(c2_star_numbers) == len(stars)
        and all(integer(value) for value in c2_star_numbers)
        and len(set(c2_star_numbers)) == len(c2_star_numbers)
        and set(c2_star_numbers) == set(campaign.C2_STARS)
        and all(isinstance(row, Mapping) for row in conditions)
        and sum(
            len(condition_rows_for_star(int(number))) for number in c2_star_numbers
        ) == len(conditions)
    )

    def selected_mei_subset_values(number: int) -> list[int]:
        candidates = []
        declared = condition_rows_for_star(number)
        if not declared:
            return []
        for row in declared:
            if not finite(row.get("mei")):
                continue
            if row.get("mei_status") != "exact":
                continue
            subset = row.get("subset_size")
            if not integer(subset):
                continue
            candidates.append((float(row["mei"]), int(subset)))
        if len(candidates) < 3:
            return []
        selected = sorted(candidates)[:3]
        recorded = star_row(number).get("official_mean_three_lowest_mei")
        calculated = sum(value for value, _ in selected) / 3.0
        if not finite(recorded) or not math.isclose(
            float(recorded), calculated, rel_tol=1e-12, abs_tol=1e-15
        ):
            return []
        return [subset for _, subset in selected]

    def recorded_mei(number: int) -> str:
        value = star_row(number).get("official_mean_three_lowest_mei")
        return fmt(value) if selected_mei_subset_values(number) else "not available"

    def valid_mei_settings(number: int) -> str:
        declared = condition_rows_for_star(number)
        aggregate = star_row(number)
        planned = aggregate.get("planned_subset_count")
        recorded_exact = aggregate.get("exact_mei_count")
        if not declared or not integer(planned) or not integer(recorded_exact):
            return "not available"
        observed_exact = sum(
            row.get("mei_status") == "exact" and finite(row.get("mei"))
            for row in declared
        )
        if len(declared) != int(planned) or observed_exact != int(recorded_exact):
            return "not available"
        return f"{fmt_count(observed_exact)} / {fmt_count(planned)}"

    sample1 = complete_declared_rows(common_groups, common_frames, "sample1")
    sample2 = complete_declared_rows(common_groups, common_frames, "sample2")
    sample8 = complete_declared_rows(common_groups, common_frames, "sample8")
    sample13 = complete_declared_rows(common_groups, common_frames, "sample13")
    sample13_fit = complete_declared_rows(condition_groups, condition_frames, "sample13")
    sample14 = complete_declared_rows(density_groups, density_frames, "sample14")
    sample15 = complete_declared_rows(density_groups, density_frames, "sample15")
    sample16 = complete_declared_rows(density_groups, density_frames, "sample16")

    sample1_vector = complete_values(sample1, "metrics", "vector_rmse_official_planned_denominator_px")
    sample2_vector = complete_values(sample2, "metrics", "vector_rmse_official_planned_denominator_px")
    sample1_valid, sample1_planned = vector_coverage(sample1)
    sample2_valid, sample2_planned = vector_coverage(sample2)
    s13_valid, s13_planned, s13_ratio = coverage(sample13)
    s13_fit_valid, s13_fit_planned, s13_fit_ratio = coverage(sample13_fit)
    sample3b = complete_declared_rows(common_groups, common_frames, "sample3b")
    sample11b = complete_declared_rows(common_groups, common_frames, "sample11b")
    sample3b_scored = [row for row in sample3b if row.get("quantitatively_scored") is True]
    sample3b_step_bias = complete_values(sample3b_scored, "metrics", "step_bias_px")
    sample3b_plateau_valid = complete_values(
        sample3b_scored, "metrics", "valid_plateau_point_count"
    )
    sample3b_plateau_planned = complete_values(
        sample3b_scored, "metrics", "planned_plateau_point_count"
    )
    sample14_displacement_coverage = metric_coverage(sample14, "displacement_u")
    sample14_strain_coverage = metric_coverage(sample14, "strain_exx")
    sample15_displacement_coverage = metric_coverage(sample15, "displacement_v")
    sample15_strain_coverage = metric_coverage(sample15, "strain_eyy")
    sample11b_displacement_coverage = metric_coverage(sample11b, "displacement_u")
    sample11b_strain_coverage = metric_coverage(
        sample11b, "strain_exx_step_including_filter_rolloff"
    )

    def component_coverage_text(
        displacement: tuple[int | None, int | None], strain: tuple[int | None, int | None],
    ) -> str:
        """Table suffix with the valid / planned counts of the two scored components."""

        if any(value is None for value in (*displacement, *strain)):
            return ""
        if displacement == strain:
            return f"; valid {fmt_count(displacement[0])} / {fmt_count(displacement[1])} point-comparisons"
        return (
            f"; valid {fmt_count(displacement[0])} / {fmt_count(displacement[1])} (displacement) and "
            f"{fmt_count(strain[0])} / {fmt_count(strain[1])} (strain) point-comparisons"
        )

    def rotation_summary(rows: list[Mapping[str, Any]]) -> tuple[Any, Any, Any, Any, Any]:
        if not rows:
            return None, None, None, None, None
        candidates = []
        for row in rows:
            angle = nested(row, "metrics", "official_pointwise_angle")
            if not isinstance(angle, Mapping):
                continue
            measured = angle.get("measured_angle_mean_deg")
            error = angle.get("angle_error_mean_deg")
            if not (
                finite(measured) and finite(error)
                and finite(angle.get("angle_error_sample_standard_deviation_deg"))
                and integer(angle.get("valid_point_count"))
                and integer(angle.get("planned_point_count"))
            ):
                return None, None, None, None, None
            candidates.append((abs(float(measured) - float(error)), row))
        if len(candidates) != len(rows):
            return None, None, None, None, None
        known_angle, row = max(candidates, key=lambda item: item[0])
        angle = nested(row, "metrics", "official_pointwise_angle")
        if not isinstance(angle, Mapping):
            return None, None, None, None, None
        return (known_angle, angle.get("angle_error_mean_deg"),
                angle.get("angle_error_sample_standard_deviation_deg"),
                angle.get("valid_point_count"), angle.get("planned_point_count"))

    rot8 = rotation_summary(sample8)
    # A point at distance r from the center of an exact rigid rotation theta
    # moves by the chord 2*r*sin(theta/2), so the per-point angle formula
    # atan(|d|/r) returns atan(2*sin(theta/2)) even with error-free displacement.
    rotation_formula_note = (
        "The rotation score uses the official per-point angle formula atan(|d|/r) (displacement "
        "magnitude |d|, distance r from the rotation center), which for an exact rigid rotation θ "
        "returns atan(2·sin(θ/2)) rather than θ. "
    )
    rot8_formula_offset: float | None = None
    if finite(rot8[0]) and finite(rot8[1]):
        rot8_formula_offset = math.degrees(
            math.atan(2.0 * math.sin(math.radians(float(rot8[0])) / 2.0))
        ) - float(rot8[0])
        rotation_formula_note += (
            f"At {fmt(rot8[0], exact=True)}° this formula offset is {fmt(rot8_formula_offset)}° and is "
            "not DIC error; the recorded mean angle error differs from it by "
            f"{fmt(float(rot8[1]) - rot8_formula_offset)}°."
        )
    else:
        rotation_formula_note += (
            "This formula offset grows with θ and is not DIC error."
        )
    sample16_bias = complete_values(sample16, "metrics", "primary_mean_horizontal_u", "mean_bias_px")
    sample16_gross = complete_values(sample16, "metrics", "all_output_pointwise_diagnostic", "gross_error_count")
    sample16_gross_thresholds = complete_values(
        sample16, "metrics", "all_output_pointwise_diagnostic", "gross_error_threshold_px"
    )
    sample16_valid_values = [
        nested(row, "metrics", "primary_mean_horizontal_u", "valid_point_count")
        for row in sample16
    ]
    sample16_planned_values = [
        nested(row, "metrics", "primary_mean_horizontal_u", "planned_point_count")
        for row in sample16
    ]
    sample16_valid = (
        sum(int(value) for value in sample16_valid_values)
        if sample16_valid_values and all(integer(value) for value in sample16_valid_values) else None
    )
    sample16_planned = (
        sum(int(value) for value in sample16_planned_values)
        if sample16_planned_values and all(integer(value) for value in sample16_planned_values) else None
    )

    quantitative_c1 = sum_field(common_groups, "quantitative_condition_count")
    scored_c1 = sum_field(common_groups, "successfully_scored_quantitative_condition_count")
    unavailable_c1 = (
        quantitative_c1 - scored_c1
        if quantitative_c1 is not None and scored_c1 is not None and quantitative_c1 >= scored_c1
        else None
    )
    exact_counts = [row.get("exact_l10_count") for row in stars if isinstance(row, Mapping)]
    bound_counts = [row.get("right_censored_l10_count") for row in stars if isinstance(row, Mapping)]
    planned_counts = [row.get("planned_subset_count") for row in stars if isinstance(row, Mapping)]
    c2_counts_valid = (
        len(stars) == 6
        and all(integer(value) for value in exact_counts + bound_counts + planned_counts)
        and all(int(exact) + int(bound) <= int(planned)
                for exact, bound, planned in zip(exact_counts, bound_counts, planned_counts))
    )
    c2_exact = sum(int(value) for value in exact_counts) if c2_counts_valid else None
    c2_bound = sum(int(value) for value in bound_counts) if c2_counts_valid else None
    c2_planned = sum(int(value) for value in planned_counts) if c2_counts_valid else None
    c2_unavailable = c2_planned - c2_exact - c2_bound if c2_counts_valid else None
    c2_condition_rows = [row for row in conditions if isinstance(row, Mapping)]
    c2_gross_values = [row.get("gross_error_count") for row in c2_condition_rows]
    c2_gross_complete = (
        c2_conditions_complete
        and len(c2_condition_rows) == len(conditions)
        and all(integer(value) for value in c2_gross_values)
    )
    c2_gross = (
        sum(int(value) for value in c2_gross_values)
        if c2_gross_complete else None
    )
    c2_deformed_valid, c2_deformed_planned = pair_coverage("deformed")
    c2_noise_valid, c2_noise_planned = pair_coverage("noise_floor")
    c2_deformed_unavailable = (
        c2_deformed_planned - c2_deformed_valid
        if (integer(c2_deformed_planned) and integer(c2_deformed_valid)
            and c2_deformed_planned >= c2_deformed_valid)
        else None
    )

    def endpoint_rows(number: int) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        available = condition_rows_for_star(number)
        if not available:
            return {}, {}
        return (
            min(available, key=lambda row: int(row["subset_size"])),
            max(available, key=lambda row: int(row["subset_size"])),
        )

    star5_min, star5_max = endpoint_rows(5)
    star6_min, star6_max = endpoint_rows(6)

    def l10_cell(row: Mapping[str, Any]) -> str:
        status = row.get("spatial_resolution_status")
        value = row.get("l10_px")
        if status in ("exact", "exact_upward_crossing_observed") and finite(value):
            return f"{fmt(value)} px"
        if status in ("right_censored", "right_censored_beyond_measured_period_range"):
            return f"> {fmt(value, exact=True)} px (lower bound)" if finite(value) else "beyond tested range (lower bound only)"
        return "not available"

    def all_sizes_tradeoff_text() -> str:
        selected = [condition_rows_for_star(number) for number in (5, 6)]
        if any(not rows for rows in selected):
            return (
                "At least one field lacks rows for all six subset sizes, so no trend across "
                "sizes is claimed."
            )
        for rows in selected:
            if any(
                row.get("spatial_resolution_status") not in (
                    "exact", "exact_upward_crossing_observed"
                )
                or not finite(row.get("l10_px"))
                or not finite(row.get("noise_sample_std_ddof1"))
                for row in rows
            ):
                return (
                    "At least one row lacks an exact recovery period or noise value, so no trend "
                    "across sizes is claimed."
                )
        # Neighbouring sizes (a < b) whose L10 did not lengthen or whose noise did
        # not fall are exceptions to the trend; they are named in the text only
        # when there are at most two, in each field the least noisy size and the
        # size with the shortest L10 differ, and every other pair of sizes,
        # including pairs that are not neighbours, follows the trend strictly.
        # Otherwise a reversal between sizes that are not neighbours would go
        # unnamed while the text implies that only the named pairs break it.
        exceptions: list[str] = []
        minima_overlap = False
        unnamed_reversal = False
        for number, rows in zip((5, 6), selected):
            sizes = [int(row["subset_size"]) for row in rows]
            l10_values = [float(row["l10_px"]) for row in rows]
            noise_values = [float(row["noise_sample_std_ddof1"]) for row in rows]
            least_noisy = {size for size, value in zip(sizes, noise_values) if value == min(noise_values)}
            shortest_l10 = {size for size, value in zip(sizes, l10_values) if value == min(l10_values)}
            if least_noisy & shortest_l10:
                minima_overlap = True
            noise_unit = " px" if number == 5 else ""
            for first in range(len(rows)):
                for second in range(first + 2, len(rows)):
                    if (l10_values[second] <= l10_values[first]
                            or noise_values[second] >= noise_values[first]):
                        unnamed_reversal = True
            for index in range(len(rows) - 1):
                small, large = sizes[index], sizes[index + 1]
                if l10_values[index + 1] <= l10_values[index]:
                    exceptions.append(
                        f"in Star {number} the 90% recovery period at {large} px "
                        f"({fmt(l10_values[index + 1])} px) was not longer than at {small} px "
                        f"({fmt(l10_values[index])} px)"
                    )
                if noise_values[index + 1] >= noise_values[index]:
                    exceptions.append(
                        f"in Star {number} the noise-floor spread at {large} px "
                        f"({fmt(noise_values[index + 1])}{noise_unit}) was not lower than at {small} px "
                        f"({fmt(noise_values[index])}{noise_unit})"
                    )
        closing = (
            "This observation applies only to these two benchmark fields and does not define a "
            "universally optimal subset size."
        )
        if not exceptions:
            return (
                "Across all six tested subset sizes in Star 5 and Star 6 (whose spatial-period range extends to 300 px), each larger "
                "subset gave lower noise-floor spread and a longer 90% recovery period. Consequently, "
                "no tested size was both the least noisy and the best at recovering fine spatial detail. "
                f"{closing}"
            )
        if len(exceptions) <= 2 and not minima_overlap and not unnamed_reversal:
            return (
                "Across the six tested subset sizes in Star 5 and Star 6 (whose spatial-period range extends to 300 px), "
                "larger subsets gave lower noise-floor spread and a longer 90% recovery period, except that "
                f"{' and that '.join(exceptions)}. In neither field was one tested size both the least noisy "
                f"and the best at recovering fine spatial detail. {closing}"
            )
        return (
            "The rows do not show one monotonic trend across all six sizes in both fields, "
            "so the comparison of the smallest and largest subsets should not be generalized."
        )

    all_sizes_tradeoff = all_sizes_tradeoff_text()

    analysis_version = None
    if isinstance(provenance, Mapping):
        environment = provenance.get("environment")
        if isinstance(environment, Mapping) and isinstance(environment.get("shinari_version"), str):
            analysis_version = environment["shinari_version"].strip()
    analysis_software = (
        f"SHINARI-2D {analysis_version}" if analysis_version else "the recorded SHINARI-2D version"
    )
    report_title = (
        f"# Numerical performance of SHINARI-2D {analysis_version} on the public iDICs benchmark"
        if analysis_version else
        "# Numerical performance of SHINARI-2D on the public iDICs benchmark"
    )

    def distinct_setting_values(rows: list[Any], key: str) -> list[Any]:
        if not rows or any(
            not isinstance(row, Mapping) or key not in row
            or not isinstance(row[key], (str, int, float, bool))
            for row in rows
        ):
            return []
        values_found = {
            row[key] for row in rows
        }
        return sorted(
            values_found,
            key=lambda value: (
                0, float(value)
            ) if isinstance(value, (int, float)) and not isinstance(value, bool) else (
                1, str(value)
            ),
        )

    def setting_values(rows: list[Any], key: str, *, unit: str = "") -> str:
        found = distinct_setting_values(rows, key)
        if not found:
            return "not available"
        rendered = []
        for value in found:
            if isinstance(value, bool):
                rendered.append("on" if value else "off")
            else:
                rendered.append(f"{value}{unit}")
        return ", ".join(rendered)

    def sequential_series(settings_by_series: Any) -> list[str] | None:
        """Return series analyzed with a sequential reference, or None if unknown."""

        if not isinstance(settings_by_series, Mapping) or not settings_by_series:
            return None
        policies = {
            str(name): row.get("reference_policy") if isinstance(row, Mapping) else None
            for name, row in settings_by_series.items()
        }
        if any(value not in ("fixed", "sequential") for value in policies.values()):
            return None
        return [name for name, value in policies.items() if value == "sequential"]

    def series_order(name: str) -> tuple[int, str]:
        match = re.fullmatch(r"sample(\d+)(\w*)", name)
        return (int(match.group(1)), match.group(2)) if match else (10**9, name)

    def series_label(names: list[str]) -> str:
        """Render ["sample9", "sample13"] as "Samples 9 and 13"."""

        numbers = [name.removeprefix("sample") for name in sorted(names, key=series_order)]
        if len(numbers) == 1:
            return "Sample " + numbers[0]
        if len(numbers) == 2:
            return f"Samples {numbers[0]} and {numbers[1]}"
        return "Samples " + ", ".join(numbers[:-1]) + f", and {numbers[-1]}"

    def star_label(names: list[str]) -> str:
        """Render ["star3", "star4"] as "Stars 3 and 4"."""

        numbers = sorted({
            int(match.group(1)) if (match := re.fullmatch(r"star(\d+)", name)) else name
            for name in names
        }, key=lambda value: (0, value) if isinstance(value, int) else (1, str(value)))
        words = [str(value) for value in numbers]
        if len(words) == 1:
            return "Star " + words[0]
        return "Stars " + join_words(words, "and")

    def join_words(words: list[str], conjunction: str) -> str:
        if len(words) <= 2:
            return f" {conjunction} ".join(words)
        return ", ".join(words[:-1]) + f", {conjunction} {words[-1]}"

    common_settings: Mapping[str, Any] = {}
    condition_settings: Mapping[str, Any] = {}
    density_settings: Mapping[str, Any] = {}
    if isinstance(settings, Mapping):
        c1_settings = settings.get("challenge1")
        common_settings = c1_settings.get(PUBLIC_C1_COMMON, {}) if isinstance(c1_settings, Mapping) else {}
        common_values = list(common_settings.values()) if isinstance(common_settings, Mapping) else []
        condition_settings = c1_settings.get(campaign.STAGE_C1_CONDITION, {}) if isinstance(c1_settings, Mapping) else {}
        condition_values = list(condition_settings.values()) if isinstance(condition_settings, Mapping) else []
        density_settings = c1_settings.get(campaign.STAGE_C1_DENSITY, {}) if isinstance(c1_settings, Mapping) else {}
        density_values = list(density_settings.values()) if isinstance(density_settings, Mapping) else []
        c2_subsets = settings.get("challenge2_subsets_px")
        subset_text = ", ".join(str(value) for value in c2_subsets) if isinstance(c2_subsets, list) else "not available"
        c2_settings_by_condition = settings.get("challenge2_settings_by_condition")
        c2_values = list(c2_settings_by_condition.values()) if isinstance(c2_settings_by_condition, Mapping) else []
        all_setting_rows = common_values + condition_values + density_values + c2_values
        interpolation_names = {
            "bspline5": "fifth-order B-spline",
        }
        method_names = {"TplMatch": "template matching"}
        subpixel_names = {"icgn": "inverse-compositional Gauss–Newton (IC-GN)"}

    # Each Challenge 1 setting row is named by its image series and qualified
    # by its design; each Challenge 2 row by its star and qualified by its
    # subset size. A qualifier is shown only where one name has rows whose
    # recorded values differ, so that a sentence never assigns two states to
    # the same plain name.
    c1_qualified_rows = [
        (str(name), qualifier, row)
        for qualifier, design in (
            ("common setting", common_settings),
            ("condition-specific setting", condition_settings),
            ("dense grid", density_settings),
        )
        if isinstance(design, Mapping)
        for name, row in design.items()
    ]
    c1_named_rows = [(name, row) for name, _, row in c1_qualified_rows]
    c2_qualified_rows = []
    c2_by_condition = settings.get("challenge2_settings_by_condition") if isinstance(settings, Mapping) else None
    if isinstance(c2_by_condition, Mapping):
        for job_id, row in c2_by_condition.items():
            match = re.match(r"(star\d+)_subset0*(\d+)$", str(job_id))
            star = re.match(r"(star\d+)_", str(job_id))
            c2_qualified_rows.append((
                star.group(1) if star else str(job_id),
                f"{match.group(2)} px subset" if match else str(job_id),
                row,
            ))

    def keyed_values(
        qualified_rows: list[tuple[str, str, Any]], extract: Any,
    ) -> list[tuple[tuple[str, str | None, int], Any]]:
        """Pair each name, or each name and qualifier where its values differ, with a value."""

        by_name: dict[str, list[tuple[str, int, Any]]] = {}
        for index, (name, qualifier, row) in enumerate(qualified_rows):
            by_name.setdefault(name, []).append((qualifier, index, extract(row)))
        keyed = []
        for name, entries in by_name.items():
            values = [value for _, _, value in entries]
            if all(value == values[0] and type(value) is type(values[0]) for value in values):
                keyed.append(((name, None, entries[0][1]), values[0]))
            else:
                keyed.extend(((name, qualifier, index), value) for qualifier, index, value in entries)
        return keyed

    def entry_label(entries: list[tuple[str, str | None, int]], base_label: Any) -> str:
        plain = [name for name, qualifier, _ in entries if qualifier is None]
        qualified = sorted(
            (index, name, qualifier) for name, qualifier, index in entries if qualifier is not None
        )
        parts = ([base_label(plain)] if plain else []) + [
            f"{base_label([name])} ({qualifier})" for _, name, qualifier in qualified
        ]
        return join_words(parts, "and")

    # Names follow the strain-measure labels of the application's English
    # interface. A value the application does not define is not named.
    strain_names = {
        "engineering": "small strain",
        "green_lagrange": "Green–Lagrange strain",
        "true": "true (logarithmic) strain",
    }

    def recorded_strain(row: Any) -> str | None:
        value = row.get("strain_measure") if isinstance(row, Mapping) else None
        return value if isinstance(value, str) and value in strain_names else None

    def strain_statement(
        challenge: int, qualified_rows: list[tuple[str, str, Any]], base_label: Any,
    ) -> str:
        """State the recorded strain definition of one challenge, per series if mixed."""

        groups: dict[str | None, list[tuple[str, str | None, int]]] = {}
        for entry, value in keyed_values(qualified_rows, recorded_strain):
            groups.setdefault(value, []).append(entry)
        recorded = {key: entries for key, entries in groups.items() if key is not None}
        if not recorded:
            return f"This run does not record the Challenge {challenge} strain definition."
        if len(recorded) == 1 and None not in groups:
            return f"Challenge {challenge} strain is {strain_names[next(iter(recorded))]}."
        parts = [
            f"{strain_names[measure]} for {entry_label(entries, base_label)}"
            for measure, entries in sorted(recorded.items())
        ]
        sentence = f"Challenge {challenge} strain is " + join_words(parts, "and")
        if None in groups:
            sentence += (
                f"; the strain definition is not recorded for {entry_label(groups[None], base_label)}"
            )
        return sentence + "."

    def option_state(row: Any, key: str) -> bool | None:
        value = row.get(key) if isinstance(row, Mapping) else None
        if isinstance(value, Mapping):
            value = value.get("enabled")
        return value if isinstance(value, bool) else None

    # Options the application offers that a challenge may leave unused, named
    # as the application's interface names them. The retired adaptive
    # reference stays in settings.json and is not described. The Challenge 2
    # procedure (run_challenge2._dic_parameters) does not pass Incremental
    # initial guess, so the engine default (off) applies and its settings have
    # no entry for it. When no Challenge 2 condition has an entry for the
    # option (the key is absent from every row), its on/off state is not
    # stated for Challenge 2, and one sentence says that the procedure does
    # not use it; when any Challenge 2 condition has the key, whatever its
    # value, Challenge 2 states it exactly as Challenge 1 does.
    c1_option_names = (
        ("fixed_reference_carryover", "**Incremental initial guess**"),
        ("global_motion_comp", "**Global motion prediction**"),
        ("progressive_subset", "**Use progressive analysis**"),
    )
    c2_records_carryover = any(
        isinstance(row, Mapping) and "fixed_reference_carryover" in row for _, _, row in c2_qualified_rows
    )
    c2_option_names = c1_option_names if c2_records_carryover else c1_option_names[1:]

    def option_statements(
        challenge: int, qualified_rows: list[tuple[str, str, Any]],
        names: tuple[tuple[str, str], ...], base_label: Any,
    ) -> list[str]:
        """State which recorded options were on, off, or unrecorded in one challenge."""

        lead = f"In Challenge {challenge}, "
        options_off, options_unrecorded, option_sentences = [], [], []
        for key, option in names:
            states = keyed_values(qualified_rows, lambda row, key=key: option_state(row, key))
            enabled = [entry for entry, state in states if state is True]
            disabled = [entry for entry, state in states if state is False]
            unrecorded = [entry for entry, state in states if state is None]
            if not states or (not enabled and not disabled):
                options_unrecorded.append(option)
            elif not enabled and not unrecorded:
                options_off.append(option)
            elif not disabled and not unrecorded:
                option_sentences.append(f"{lead}{option} was on for every condition.")
            elif not unrecorded:
                option_sentences.append(
                    f"{lead}{option} was on for {entry_label(enabled, base_label)} "
                    "and off for the other conditions."
                )
            else:
                parts = []
                if enabled:
                    parts.append(f"{option} was on for {entry_label(enabled, base_label)}")
                parts.append(
                    ("the settings do not record it" if enabled else f"the settings do not record {option}")
                    + f" for {entry_label(unrecorded, base_label)}"
                )
                if disabled:
                    parts.append("it was off for the other conditions")
                option_sentences.append(lead + "; ".join(parts) + ".")
        if options_off:
            option_sentences.insert(
                0, f"{lead}{join_words(options_off, 'and')} "
                + ("was" if len(options_off) == 1 else "were") + " off for every condition."
            )
        if options_unrecorded:
            option_sentences.append(
                f"The Challenge {challenge} settings do not record whether "
                f"{join_words(options_unrecorded, 'or')} was used."
            )
        return option_sentences

    c1_option_sentences = option_statements(1, c1_qualified_rows, c1_option_names, series_label)
    if c1_option_sentences:
        # Incremental initial guess is told apart from sequential update only
        # where the common setting records a sequential series, the same
        # condition under which the report explains sequential update.
        carryover_meaning = (
            "**Incremental initial guess** keeps the reference image fixed, starts each image's "
            "search from the previous image's solution, and compares each point's motion with that "
            "of the surrounding points"
        )
        c1_option_sentences.append(
            carryover_meaning + (
                "; it is a different option from sequential update."
                if sequential_series(common_settings) else "."
            )
        )
    c2_option_sentences = option_statements(2, c2_qualified_rows, c2_option_names, star_label)
    if not c2_records_carryover and any(isinstance(row, Mapping) for row in pairs):
        c2_option_sentences.append(
            "The Challenge 2 procedure does not use **Incremental initial guess**, and its settings "
            "have no entry for that option."
        )
    options_text = " ".join(c1_option_sentences + c2_option_sentences)
    # The condition-specific design is described by comparing each of its
    # series with the same series in the common setting. Only the keys below
    # have a wording; any other changed key, a missing common row, or a key
    # recorded on one side only leaves the general sentence. Worker count,
    # GPU use, and the reference flag that follows reference_policy are not
    # compared.
    condition_compare_ignored = frozenset({"n_workers", "use_gpu", "update_reference"})
    condition_change_order = (
        "reference_policy", "subset_size", "step_size", "search_range", "icgn_shape", "strain_window",
    )

    def condition_change_phrase(key: str, before: Any, after: Any) -> str | None:
        if key == "reference_policy":
            return {
                ("sequential", "fixed"): "fixed reference",
                ("fixed", "sequential"): "sequential update",
            }.get((before, after))
        if key == "icgn_shape":
            return {
                "affine": "first-order shape function", "quadratic": "second-order shape function",
            }.get(after) if isinstance(after, str) else None
        if not integer(after) or after <= 0:
            return None
        if key == "search_range":
            return f"search radius {after} px"
        if key == "step_size":
            return f"output spacing {after} px"
        if key == "subset_size":
            return f"subset {after} px"
        if key == "strain_window":
            return f"strain window {after} × {after} grid points"
        return None

    def condition_specific_line() -> str:
        general = (
            "- **Challenge 1 condition-specific setting:** the recorded protocol assigns settings per "
            "series; [settings.json](settings.json) gives each series' values."
        )
        if (
            not isinstance(condition_settings, Mapping) or not condition_settings
            or not isinstance(common_settings, Mapping)
        ):
            return general
        groups: dict[tuple[str, ...], list[str]] = {}
        for name, row in condition_settings.items():
            base = common_settings.get(name)
            if not isinstance(row, Mapping) or not isinstance(base, Mapping):
                return general
            keys = (set(row) | set(base)) - condition_compare_ignored
            if any(key not in row or key not in base for key in keys):
                return general
            changed = [
                key for key in keys
                if row[key] != base[key] or isinstance(row[key], bool) != isinstance(base[key], bool)
            ]
            if any(key not in condition_change_order for key in changed):
                return general
            phrases = []
            for key in sorted(changed, key=condition_change_order.index):
                phrase = condition_change_phrase(key, base[key], row[key])
                if phrase is None:
                    return general
                phrases.append(phrase)
            groups.setdefault(tuple(phrases), []).append(str(name))
        parts = [
            (f"{join_words(list(phrases), 'and')} for " if phrases else "no change for ")
            + series_label(names)
            for phrases, names in sorted(
                groups.items(), key=lambda item: min(series_order(name) for name in item[1])
            )
        ]
        return (
            "- **Challenge 1 condition-specific setting:** the recorded protocol changes the common "
            "setting per series: " + "; ".join(parts) + ". Other settings equal the common setting."
        )

    def dense_grid_line() -> str:
        """Describe the dense-grid design, comparing it with the common setting as recorded.

        "Other settings equal the common setting" is added only when the
        settings record exactly Samples 14, 15, and 16 for this design, each
        differs from the same series in the common setting only in
        ``step_size`` (compared as in the condition-specific line), and that
        spacing is one positive value.
        """

        general = (
            "- **Challenge 1 dense-grid setting:** output spacing 5 px for Samples 14–16; Samples 14–15 "
            "are scored on the official 5 px truth grid."
        )
        if (
            not isinstance(density_settings, Mapping)
            or set(map(str, density_settings)) != {"sample14", "sample15", "sample16"}
            or not isinstance(common_settings, Mapping)
        ):
            return general
        spacings = set()
        for name, row in density_settings.items():
            base = common_settings.get(name)
            if not isinstance(row, Mapping) or not isinstance(base, Mapping):
                return general
            keys = (set(row) | set(base)) - condition_compare_ignored
            if any(key not in row or key not in base for key in keys):
                return general
            changed = [
                key for key in keys
                if row[key] != base[key] or isinstance(row[key], bool) != isinstance(base[key], bool)
            ]
            if changed != ["step_size"] or not integer(row["step_size"]) or row["step_size"] <= 0:
                return general
            spacings.add(int(row["step_size"]))
        if len(spacings) != 1:
            return general
        return (
            f"- **Challenge 1 dense-grid setting:** output spacing {spacings.pop()} px for Samples 14–16; "
            "other settings equal the common setting. Samples 14–15 are scored on the official 5 px "
            "truth grid."
        )

    # Number of series that the condition-specific design analyzed, read from
    # the settings when supplied and otherwise from the result groups.
    def recorded_series(design_settings: Any, groups: list[Any]) -> set[str]:
        if isinstance(design_settings, Mapping) and design_settings:
            return {str(name) for name in design_settings}
        return {
            row["set_name"] for row in groups
            if isinstance(row, Mapping) and isinstance(row.get("set_name"), str)
        }

    condition_series = recorded_series(condition_settings, condition_groups)
    common_series = recorded_series(common_settings, common_groups)
    if not condition_series:
        condition_scope = "for selected series"
    elif condition_series <= common_series:
        condition_scope = f"for {len(condition_series)} of those series"
    else:
        condition_scope = f"for {len(condition_series)} series"

    def star_quantity_sentence() -> str:
        """Name the displacement, strain, and noise-free stars from the star summaries."""

        by_quantity: dict[str, list[str]] = {}
        noise_free: list[str] = []
        if not stars:
            return ""
        for row in stars:
            if (
                not isinstance(row, Mapping) or not integer(row.get("star"))
                or row.get("quantity") not in ("displacement", "strain")
            ):
                return ""
            name = f"star{int(row['star'])}"
            by_quantity.setdefault(row["quantity"], []).append(name)
            if row.get("official_summary_unavailable_reason") == "noise_free_star_spatial_only":
                noise_free.append(name)

        def verb(names: list[str], one: str, many: str) -> str:
            return one if len(set(names)) == 1 else many

        parts = [
            f"{star_label(by_quantity[quantity])} "
            + verb(by_quantity[quantity], f"is a {quantity} field", f"are {quantity} fields")
            for quantity in ("displacement", "strain") if quantity in by_quantity
        ]
        sentence = " " + " and ".join(parts)
        if noise_free:
            sentence += f"; {star_label(noise_free)} {verb(noise_free, 'is', 'are')} noise-free"
        return sentence + "."

    # The analysis-side ZNCC rejection is stated only when every Challenge 1
    # and Challenge 2 condition records the same threshold and no fallback value.
    c2_setting_rows = [row for _, _, row in c2_qualified_rows]
    zncc_rows = [row for _, row in c1_named_rows] + c2_setting_rows
    zncc_thresholds = [
        row.get("icgn_reject_zncc") if isinstance(row, Mapping) else None for row in zncc_rows
    ]
    analysis_zncc_recorded = (
        bool(c1_named_rows) and bool(c2_setting_rows)
        and all(isinstance(row, Mapping) and row.get("icgn_fallback") == "nan" for row in zncc_rows)
        and all(finite(value) for value in zncc_thresholds)
        and len({float(value) for value in zncc_thresholds}) == 1
    )
    if analysis_zncc_recorded:
        # One threshold when the analysis threshold equals the scoring one (0.5).
        threshold_choice = (
            "this threshold is a SHINARI-2D choice." if float(zncc_thresholds[0]) == 0.5
            else "both thresholds are SHINARI-2D choices."
        )
        validity_text = (
            "A point is valid when the values being scored are finite. With the recorded analysis settings, "
            "a point for which the analysis accepts no match has no value (`icgn_fallback = \"nan\"`); "
            "among its acceptance checks, the final zero-mean normalized cross-correlation (ZNCC) must be "
            f"at least {fmt(zncc_thresholds[0], exact=True)} (`icgn_reject_zncc`). Challenge 2 "
            f"scoring also requires finite `u` and `v` and ZNCC of at least 0.5; {threshold_choice}"
        )
    else:
        validity_text = (
            "A point is valid when the values being scored are finite; in this evaluation of Challenge 2 "
            "it must also have finite `u` and `v` and zero-mean normalized cross-correlation (ZNCC) of "
            "at least 0.5, a SHINARI-2D choice."
        )
    scored_fields = _scored_fields_by_star(summary)
    if scored_fields is None:
        l10_values_text = "using central-row measured values"
    else:
        l10_values_text = "using measured values along the central image row (" + "; ".join(
            f"{SCORED_FIELD_NAMES[field]} `{field}` for {star_label(names)}"
            for field, names in scored_fields.items()
        ) + ")"

    # Product facts compared with this benchmark. Standard Mode's Incremental
    # initial guess is compared only when the record shows that every
    # fixed-reference result was independent of the other images; the
    # application's default shape function only when every Challenge 2
    # condition records the second-order function.
    c2_all_second_order = bool(c2_setting_rows) and all(
        isinstance(row, Mapping) and row.get("icgn_shape") == "quadratic" for row in c2_setting_rows
    )
    # A fixed-reference result is independent of the other images only when
    # the record shows that no option carried a previous image's solution or
    # motion into the search: no Incremental initial guess, no global motion
    # prediction, and no adaptive reference. The Standard Mode comparison is
    # made only for template matching, the method to which it applies.
    fixed_reference_rows = [
        row for _, row in c1_named_rows
        if isinstance(row, Mapping) and row.get("reference_policy") == "fixed"
    ]
    fixed_reference_independent = bool(fixed_reference_rows) and all(
        row.get("method") == "TplMatch"
        and row.get("fixed_reference_carryover") is False
        and row.get("global_motion_comp") is False
        and row.get("adaptive_reference") is False
        for row in fixed_reference_rows
    )

    def display_sample(name: Any) -> str:
        if isinstance(name, str) and name.startswith("sample"):
            return "Sample " + name.removeprefix("sample")
        return str(name)

    unavailable_by_set: dict[str, int] = {}
    unavailable_rows = []
    for row in common_frames:
        if not isinstance(row, Mapping) or row.get("is_reference_image") is not False:
            continue
        if row.get("quantitatively_scored") is not True or row.get("scoring_status") == "success":
            continue
        unavailable_rows.append(row)
        name = row.get("set_name")
        if isinstance(name, str):
            unavailable_by_set[name] = unavailable_by_set.get(name, 0) + 1
    def planned_targets(name: str) -> int | None:
        found = [
            row.get("planned_comparison_count") for row in common_groups
            if isinstance(row, Mapping) and row.get("set_name") == name
        ]
        return int(found[0]) if len(found) == 1 and integer(found[0]) else None

    # "all N target images of" is stated only where the record shows that the
    # unavailable count of a series equals its planned target images.
    every_target_unavailable = bool(unavailable_by_set) and all(
        planned_targets(name) == count for name, count in unavailable_by_set.items()
    )
    def all_targets_phrase(index: int, name: str, count: int) -> str:
        if count == 1:
            return (
                f"the only target image of {display_sample(name)}" if index == 0
                else f"the only one of {display_sample(name)}"
            )
        return (
            f"all {count} target images of {display_sample(name)}" if index == 0
            else f"all {count} of {display_sample(name)}"
        )

    if every_target_unavailable:
        unavailable_breakdown = join_words([
            all_targets_phrase(index, name, count)
            for index, (name, count) in enumerate(sorted(unavailable_by_set.items()))
        ], "and")
    else:
        unavailable_breakdown = " and ".join(
            f"{count} for {display_sample(name)}"
            for name, count in sorted(unavailable_by_set.items())
        ) or "no group breakdown available"
    # The per-series breakdown, and any cause after it, is written only when the
    # unavailable frames add up to the unavailable count of the group records.
    breakdown_matches_count = (
        bool(unavailable_by_set) and integer(unavailable_c1)
        and sum(unavailable_by_set.values()) == unavailable_c1
    )
    unavailable_count_text = (
        f"{fmt_count(unavailable_c1)} were unavailable ({unavailable_breakdown})."
        if breakdown_matches_count else f"{fmt_count(unavailable_c1)} were unavailable."
    )
    def recorded_step(design: Any, name: str) -> int | None:
        row = design.get(name) if isinstance(design, Mapping) else None
        value = row.get("step_size") if isinstance(row, Mapping) else None
        return int(value) if integer(value) and value > 0 else None

    def scored_by_dense_grid(name: str) -> bool:
        rows = complete_declared_rows(density_groups, density_frames, name)
        truth_rows = [row for row in rows if row.get("quantitatively_scored") is True]
        return bool(truth_rows) and all(row.get("scoring_status") == "success" for row in truth_rows)

    # The output-grid cause is stated only when the record shows it: every
    # unavailable score belongs to a completed analysis of a series that the
    # dense-grid design scored, and the common setting used a coarser spacing
    # than that design (a coarser grid cannot contain every point of a finer one).
    grid_steps = [
        (recorded_step(common_settings, name), recorded_step(density_settings, name))
        for name in sorted(unavailable_by_set)
    ]
    grid_cause_recorded = (
        breakdown_matches_count
        and bool(unavailable_rows)
        and all(
            isinstance(row.get("set_name"), str) and row.get("execution_status") == "success"
            for row in unavailable_rows
        )
        and all(scored_by_dense_grid(name) for name in unavailable_by_set)
        and all(common is not None and dense is not None and common > dense
                for common, dense in grid_steps)
    )
    if grid_cause_recorded:
        common_spacing = ", ".join(str(value) for value in sorted({common for common, _ in grid_steps}))
        dense_spacings = sorted({dense for _, dense in grid_steps})
        dense_spacing = ", ".join(str(value) for value in dense_spacings)
        # The official evaluation grid has 5 px spacing by protocol; it is named
        # that way only when the dense-grid design recorded exactly that spacing.
        official_grid = (
            "the official 5 px evaluation grid" if dense_spacings == [5] else
            f"the official evaluation grid ({dense_spacing} px spacing in the dense-grid design)"
        )
        unavailable_explanation = (
            f"These analyses ran to completion, but the common-setting output grid ({common_spacing} px "
            f"spacing) did not cover {official_grid}."
        )
    elif (breakdown_matches_count and unavailable_rows
          and all(row.get("execution_status") == "success" for row in unavailable_rows)):
        unavailable_explanation = (
            "The image analyses completed, but the requested numerical scores were unavailable; consult each "
            "row's status and the recorded settings in the machine-readable files before assigning a cause."
        )
    else:
        unavailable_explanation = (
            "The unavailable rows and their execution states remain in summary.json; this report does not infer a "
            "cause that is absent from the supplied record."
        )

    sample1_result = fmt(max(sample1_vector)) + " px" if sample1_vector else "not available"
    sample2_result = fmt(max(sample2_vector)) + " px" if sample2_vector else "not available"
    sample1_coverage_result = (
        f"{fmt_count(sample1_valid)} / {fmt_count(sample1_planned)}"
        if sample1_valid is not None and sample1_planned is not None else "not available"
    )
    sample2_coverage_result = (
        f"{fmt_count(sample2_valid)} / {fmt_count(sample2_planned)}"
        if sample2_valid is not None and sample2_planned is not None else "not available"
    )
    sample3b_step_result = (
        f"{len(sample3b_scored)} steps with known truth values; maximum absolute step bias "
        f"{fmt(max(abs(value) for value in sample3b_step_bias))} px; valid "
        f"{fmt_count(int(sum(sample3b_plateau_valid)))} / {fmt_count(int(sum(sample3b_plateau_planned)))} plateau points"
        if (sample3b_scored and len(sample3b_step_bias) == len(sample3b_scored)
            and len(sample3b_plateau_valid) == len(sample3b_scored)
            and len(sample3b_plateau_planned) == len(sample3b_scored))
        else "not available"
    )
    # The other truth-free common-setting series are read from the record:
    # every common-setting group whose quantitative_condition_count is 0,
    # except Sample 13 (stated in its own sentence), in sample order. If the
    # groups cannot be read, Samples 10 and 11 are named as before.
    recorded_common_groups = common_stage.get("groups") if isinstance(common_stage, Mapping) else None
    if isinstance(recorded_common_groups, list) and all(
        isinstance(row, Mapping) and isinstance(row.get("set_name"), str)
        and isinstance(row.get("quantitative_condition_count"), int)
        and not isinstance(row.get("quantitative_condition_count"), bool)
        for row in recorded_common_groups
    ):
        truth_free_names = sorted({
            row["set_name"] for row in recorded_common_groups
            if row["quantitative_condition_count"] == 0 and row["set_name"] != "sample13"
        }, key=series_order)
    else:
        truth_free_names = ["sample10", "sample11"]
    truth_free_examples = []
    for name in truth_free_names:
        rows = complete_declared_rows(common_groups, common_frames, name)
        valid, planned, ratio = coverage(rows)
        text = (f"{fmt_count(valid)} / {fmt_count(planned)} ({percent(ratio)})"
                if valid is not None and planned is not None else "not available")
        truth_free_examples.append(f"Sample {name[6:]}: {text}")
    truth_free_text = (
        f"Other truth-free common-setting results: {'; '.join(truth_free_examples)} planned "
        "point-comparisons; these counts do not identify the cause of missing results."
        if truth_free_examples else "These counts do not identify the cause of missing results."
    )
    sample13_common = (
        f"{fmt_count(s13_valid)} / {fmt_count(s13_planned)} ({percent(s13_ratio)})"
        if s13_valid is not None and s13_planned is not None else "not available"
    )
    sample13_fit_text = (
        f"{fmt_count(s13_fit_valid)} / {fmt_count(s13_fit_planned)} ({percent(s13_fit_ratio)})"
        if s13_fit_valid is not None and s13_fit_planned is not None else "not available"
    )
    sample16_bias_text = (
        f"was {fmt(min(abs(value) for value in sample16_bias))}–"
        f"{fmt(max(abs(value) for value in sample16_bias))} px across the "
        f"{fmt_count(len(sample16))} target images"
        if sample16_bias else "was not available"
    )
    sample16_gross_total = int(sum(sample16_gross)) if sample16_gross else None
    sample16_gross_fraction = (
        100.0 * sample16_gross_total / sample16_planned
        if (integer(sample16_gross_total) and integer(sample16_planned) and sample16_planned > 0)
        else None
    )
    sample16_gross_fraction_text = (
        f"{sample16_gross_fraction:.2f}%"
        if sample16_gross_fraction is not None else "percentage not available"
    )
    sample16_gross_threshold = (
        f"{fmt(sample16_gross_thresholds[0], exact=True)} px"
        if sample16_gross_thresholds
        and len(set(sample16_gross_thresholds)) == 1
        else "the recorded per-row threshold"
    )
    sample11b_displacement_rmse = value_range(
        sample11b, "metrics", "displacement_u", "rmse_official_planned_denominator"
    )
    sample11b_strain_rmse = value_range(
        sample11b, "metrics", "strain_exx_step_including_filter_rolloff",
        "rmse_official_planned_denominator"
    )
    sample14_displacement_rmse = value_range(
        sample14, "metrics", "displacement_u", "rmse_official_planned_denominator"
    )
    sample14_strain_rmse = value_range(
        sample14, "metrics", "strain_exx", "rmse_official_planned_denominator"
    )
    sample15_displacement_rmse = value_range(
        sample15, "metrics", "displacement_v", "rmse_official_planned_denominator"
    )
    sample15_strain_rmse = value_range(
        sample15, "metrics", "strain_eyy", "rmse_official_planned_denominator"
    )
    density_design_scored = (
        all(value != "not available" for value in (
            sample14_displacement_rmse, sample14_strain_rmse,
            sample15_displacement_rmse, sample15_strain_rmse,
        ))
        and all(value is not None for value in (
            *sample14_displacement_coverage, *sample14_strain_coverage,
            *sample15_displacement_coverage, *sample15_strain_coverage,
        ))
    )
    # The dense-grid follow-up is written only when the per-series breakdown is
    # written and every series in it was scored by the dense-grid design.
    unavailable_series_dense_scored = breakdown_matches_count and all(
        scored_by_dense_grid(name) for name in unavailable_by_set
    )
    if not unavailable_series_dense_scored:
        density_followup = ""
    elif density_design_scored:
        density_followup = (
            "The dense-grid design scored those cases separately; its results do not replace the unavailable "
            "common-setting scores."
        )
    else:
        density_followup = (
            "The dense-grid design is reported separately, but the supplied public result files do not contain every "
            "result needed to describe it as scored; consult its rows and status fields. Its results do not replace "
            "the unavailable common-setting scores."
        )
    # With no unavailable comparison, the count ends that part of the paragraph.
    if unavailable_c1 == 0:
        unavailable_explanation = ""
        density_followup = ""
    common_limits_text = " ".join(
        part for part in (unavailable_count_text, unavailable_explanation, density_followup) if part
    )
    if c2_gross_complete:
        if integer(c2_deformed_planned) and c2_deformed_planned > 0:
            c2_gross_percent = 100.0 * c2_gross / c2_deformed_planned
            if c2_deformed_unavailable is None:
                unavailable_estimate_en = "the number of unavailable estimates is not available."
            elif c2_deformed_unavailable == 0:
                unavailable_estimate_en = "no estimate was unavailable."
            else:
                unavailable_estimate_en = (
                    "the one unavailable estimate was counted separately."
                    if c2_deformed_unavailable == 1 else
                    f"the {fmt_count(c2_deformed_unavailable)} unavailable estimates were counted separately."
                )
            c2_gross_abstract_en = (
                f"A SHINARI-2D large-value diagnostic, which is not an official iDICs metric, flagged {fmt_count(c2_gross)} of "
                f"{fmt_count(c2_deformed_planned)} planned central-row points in the deformed images "
                f"({c2_gross_percent:.5f}%) "
                f"as exceeding twice the known amplitude; {unavailable_estimate_en}"
            )
        else:
            c2_gross_abstract_en = (
                f"A SHINARI-2D large-value diagnostic, which is not an official iDICs metric, flagged {fmt_count(c2_gross)} "
                "estimates, but the "
                "planned-point denominator was unavailable."
            )
    else:
        c2_gross_abstract_en = (
            "The large-value diagnostic count could not be totaled because at least one declared condition "
            "lacked the count."
        )

    c2_counts_known = all(
        integer(value)
        for value in (c2_deformed_valid, c2_deformed_planned, c2_noise_valid, c2_noise_planned)
    )
    c2_valid_sentence_en = (
        f"In Challenge 2, {fmt_count(c2_deformed_valid)} of {fmt_count(c2_deformed_planned)} planned central-row "
        f"points in the deformed images and {fmt_count(c2_noise_valid)} of {fmt_count(c2_noise_planned)} in the "
        "undeformed noise-floor images were valid."
        if c2_counts_known else
        "In Challenge 2, the valid-point counts were not available."
    )

    if isinstance(settings, Mapping):
        if settings.get("correction_enabled") is False:
            scoring_sentence = (
                "Published scores use uncorrected displacement and strain; optional "
                "outlier-corrected values were not used."
            )
        elif settings.get("correction_enabled") is True:
            scoring_sentence = "Published scores: corrected displacement."
        else:
            scoring_sentence = "Published scores: whether correction was applied is not available."
        common_sequential = sequential_series(common_settings)

        def sequential_loss_record_consistent() -> bool:
            """Return whether the record agrees that a lost point stays lost.

            In every Challenge 1 design, each series recorded with a sequential
            reference must have frame rows (ordered by frame_ordinal, reference
            row included) whose integer finite_subset_point_count never
            increases, and at least one such series must have two or more rows.
            A sequential series without frame rows in that design, or one whose
            settings record adaptive_reference as True (the engine keeps a lost
            point lost only when the retired adaptive reference is off), gives
            False.
            """

            compared = False
            for design_settings, design_frames in (
                (common_settings, common_frames),
                (condition_settings, condition_frames),
                (density_settings, density_frames),
            ):
                if not isinstance(design_settings, Mapping):
                    continue
                for name, row in design_settings.items():
                    if not (isinstance(row, Mapping) and row.get("reference_policy") == "sequential"):
                        continue
                    if row.get("adaptive_reference") is True:
                        return False
                    series_rows = [
                        frame for frame in design_frames
                        if isinstance(frame, Mapping) and frame.get("set_name") == name
                    ]
                    if not series_rows:
                        return False
                    if not all(integer(frame.get("frame_ordinal")) for frame in series_rows):
                        return False
                    counts = [
                        frame.get("finite_subset_point_count")
                        for frame in sorted(series_rows, key=lambda frame: frame["frame_ordinal"])
                    ]
                    if not all(integer(count) for count in counts):
                        return False
                    if any(later > earlier for earlier, later in zip(counts, counts[1:])):
                        return False
                    compared = compared or len(counts) >= 2
            return compared

        if common_sequential is None:
            common_reference = "Reference image: see settings.json."
        elif common_sequential:
            common_reference = (
                "Reference image: fixed, or the preceding image (sequential update) for "
                f"{series_label(common_sequential)}; the recorded protocol assigns the choice per series. "
                "Sequential update still reports displacement from the first image of the series, "
                "accumulated across reference updates"
                + ("; a point that has no value in one image has none in the later images of that series."
                   if sequential_loss_record_consistent() else ".")
                + " In the application, sequential update is "
                "**Incremental correlation**, available only in Lab Mode."
            )
        else:
            common_reference = "Reference image: fixed for every series."
        matching_methods = [
            method_names.get(str(value), str(value))
            for value in distinct_setting_values(all_setting_rows, "method")
        ]
        matching_subpixel = [
            subpixel_names.get(str(value), str(value))
            for value in distinct_setting_values(all_setting_rows, "subpixel_method")
        ]
        matching_interp = [
            interpolation_names.get(str(value), str(value))
            for value in distinct_setting_values(all_setting_rows, "icgn_interp")
        ]
        if len(matching_methods) == len(matching_subpixel) == len(matching_interp) == 1:
            matching_text = (
                f"Every design used {matching_methods[0]} with {matching_subpixel[0]} "
                f"subpixel refinement and {matching_interp[0]} interpolation."
            )
        else:
            matching_text = "Matching methods differ between conditions; see settings.json."
        # The shape function is stated per challenge right after the sentence
        # above, so that a second-order Challenge 2 is not read as applying to
        # every design. Runs recorded before the 2026-11-12 protocol revision
        # state no shape function, and their text stays unchanged.
        shape_names = {
            "affine": "first-order (affine)", "quadratic": "second-order (quadratic)",
        }
        c1_shapes = distinct_setting_values(
            common_values + condition_values + density_values, "icgn_shape"
        )
        c2_shapes = distinct_setting_values(c2_values, "icgn_shape")

        def shape_clause(found: list[Any], challenge: int) -> str:
            names = [shape_names.get(str(value), str(value)) for value in found]
            if len(names) > 1:
                return " or ".join(names) + f" in Challenge {challenge}, depending on the condition"
            return names[0] + (
                " in every Challenge 1 design" if challenge == 1 else " in Challenge 2"
            )

        if len(c1_shapes) == 1 and c1_shapes == c2_shapes:
            shape_sentence = (
                " The IC-GN shape function was "
                f"{shape_names.get(str(c1_shapes[0]), str(c1_shapes[0]))} in every design."
            )
        elif c1_shapes and c2_shapes:
            shape_sentence = (
                f" The IC-GN shape function was {shape_clause(c1_shapes, 1)} "
                f"and {shape_clause(c2_shapes, 2)}."
            )
        elif c2_shapes:
            shape_sentence = (
                f" The IC-GN shape function was {shape_clause(c2_shapes, 2)}; "
                "the Challenge 1 settings do not record it."
            )
        elif c1_shapes:
            shape_sentence = (
                f" The IC-GN shape function was {shape_clause(c1_shapes, 1)}; "
                "the Challenge 2 settings do not record it."
            )
        else:
            shape_sentence = ""
        matching_text += shape_sentence
        # The strain-gradient window is stated from the recorded settings.
        strain_sources = distinct_setting_values(all_setting_rows, "strain_source")
        strain_windows = distinct_setting_values(all_setting_rows, "strain_window")
        if (
            strain_sources == ["grid"] and len(strain_windows) == 1
            and integer(strain_windows[0]) and strain_windows[0] > 0
        ):
            window = strain_windows[0]
            matching_text += (
                " The recorded strain settings use output-grid gradients over a "
                f"{window} × {window} grid-point window in every design."
            )
        elif any(
            isinstance(row, Mapping) and ("strain_source" in row or "strain_window" in row)
            for row in all_setting_rows
        ):
            matching_text += (
                " The strain-gradient settings differ between conditions or are not recorded for every "
                "condition; see `strain_source` and `strain_window` in settings.json."
            )
        else:
            matching_text += " The strain-gradient settings are not recorded."
        design_lines = [
            f"- **Challenge 1 common setting:** subset {setting_values(common_values, 'subset_size', unit=' px')}, "
            f"output spacing {setting_values(common_values, 'step_size', unit=' px')}, "
            f"search radius {setting_values(common_values, 'search_range', unit=' px')} per axis. "
            + common_reference,
            condition_specific_line(),
            dense_grid_line(),
            f"- **Challenge 2:** subset sizes {subset_text} px; output spacing "
            f"{setting_values(c2_values, 'step_size', unit=' px')}; search radius "
            f"{setting_values(c2_values, 'search_range', unit=' px')} per axis. "
            "Each star was analyzed at all six sizes." + star_quantity_sentence(),
            "",
            matching_text,
            "",
            options_text,
            "",
            f"Processing: Gaussian blur {setting_values(all_setting_rows, 'preprocess_blur_sigma', unit=' px')}; "
            f"local contrast enhancement {setting_values(all_setting_rows, 'preprocess_clahe')}; "
            f"static artifact removal {setting_values(all_setting_rows, 'preprocess_static_layer')}; "
            f"GPU analysis {setting_values(all_setting_rows, 'use_gpu')}. {scoring_sentence} "
            "Recorded parameters are in [settings.json](settings.json).",
            "",
        ]
        selected_after_results = settings.get("parameters_selected_after_observing_results")
        if selected_after_results is False:
            design_lines.append(
                "The recorded plan says the settings were fixed before the results were viewed; "
                "that timing cannot be independently verified from this package."
            )
        elif selected_after_results is True:
            design_lines.append(_selection_after_results_sentence(
                settings.get("parameters_selected_after_observing_results_detail"),
                reevaluation_guide,
            ))
    else:
        design_lines = ["Settings were not supplied to this renderer; see [settings.json](settings.json)."]

    c1_result_rows = [
        f"| Low-noise translation, Sample 1 | Common setting | maximum vector RMSE {sample1_result}; "
        f"valid {sample1_coverage_result} point-comparisons |",
        f"| High-noise, low-contrast translation, Sample 2 | Common setting | maximum vector RMSE {sample2_result}; "
        f"valid {sample2_coverage_result} point-comparisons |",
        f"| Rotation, Sample 8 ({fmt(rot8[0], exact=True)}° known) | Common setting | point-mean angle error at the stated target angle (measured minus known) "
        f"{fmt(rot8[1])}°"
        + (
            f", where an exact {fmt(rot8[0], exact=True)}° rotation would score {fmt(rot8_formula_offset)}° "
            "under the official angle formula (see below)"
            if rot8_formula_offset is not None else ""
        )
        + f"; valid {fmt_count(rot8[3])} / {fmt_count(rot8[4])} points |",
        f"| Displacement step, Sample 3b | Common setting | {sample3b_step_result} |",
        f"| Strain sign change, Sample 11b | Common setting | horizontal displacement RMSE "
        f"{with_unit(sample11b_displacement_rmse, 'px')}; horizontal strain RMSE "
        f"{sample11b_strain_rmse}"
        f"{component_coverage_text(sample11b_displacement_coverage, sample11b_strain_coverage)} |",
        f"| Known sinusoidal field, Sample 14 | Dense grid | horizontal displacement RMSE "
        f"{with_unit(sample14_displacement_rmse, 'px')}; horizontal strain RMSE "
        f"{sample14_strain_rmse}"
        f"{component_coverage_text(sample14_displacement_coverage, sample14_strain_coverage)} |",
        f"| Known gradient field, Sample 15 | Dense grid | vertical displacement RMSE "
        f"{with_unit(sample15_displacement_rmse, 'px')}; vertical strain RMSE "
        f"{sample15_strain_rmse}"
        f"{component_coverage_text(sample15_displacement_coverage, sample15_strain_coverage)} |",
    ]
    c2_endpoint_rows = [
        f"| Displacement, Star 5 | {fmt_count(star5_min.get('subset_size')) + ' px' if integer(star5_min.get('subset_size')) else 'not available'} | "
        f"{l10_cell(star5_min)} | {with_unit(fmt(star5_min.get('noise_sample_std_ddof1')), 'px')} |",
        f"| Displacement, Star 5 | {fmt_count(star5_max.get('subset_size')) + ' px' if integer(star5_max.get('subset_size')) else 'not available'} | "
        f"{l10_cell(star5_max)} | {with_unit(fmt(star5_max.get('noise_sample_std_ddof1')), 'px')} |",
        f"| Strain, Star 6 | {fmt_count(star6_min.get('subset_size')) + ' px' if integer(star6_min.get('subset_size')) else 'not available'} | "
        f"{l10_cell(star6_min)} | {with_unit(fmt(star6_min.get('noise_sample_std_ddof1')), '(dimensionless)')} |",
        f"| Strain, Star 6 | {fmt_count(star6_max.get('subset_size')) + ' px' if integer(star6_max.get('subset_size')) else 'not available'} | "
        f"{l10_cell(star6_max)} | {with_unit(fmt(star6_max.get('noise_sample_std_ddof1')), '(dimensionless)')} |",
    ]
    sample1_project = summary.get("sample1_project")
    sample1_project_status = sample1_project.get("status") if isinstance(sample1_project, Mapping) else None
    if sample1_project_status == "included_without_images":
        worked_example_text = (
            "[sample1.dicproj](sample1.dicproj) is an image-free numerical worked example of the Sample 1 "
            "results under the common setting. Opened without the images, the application offers "
            "**Show results only**, which shows, plays, and exports these results without a background image. "
            "To display the results over the images, place the separately obtained official images in "
            "a folder named Sample1 beside the project; its first image is the reference."
        )
    elif sample1_project_status == "omitted_incomplete_sample1":
        worked_example_text = (
            "The Sample 1 worked example (common setting) is not included because the recorded series "
            "was incomplete."
        )
    else:
        worked_example_text = "No Sample 1 worked example is available in this export; see `sample1_project` in summary.json."
    # The worked example carries the Sample 1 point arrays unchanged, so the
    # statement that raw point arrays are not included excepts it when present.
    raw_arrays_sentence = (
        "Raw point arrays (other than those in the Sample 1 worked example below) and the full execution "
        "record are not included."
        if sample1_project_status == "included_without_images" else
        "Raw point arrays and the full execution record are not included."
    )

    if isinstance(settings, Mapping):
        strain_text = (
            "Strain is dimensionless. Challenge 1 strain errors compare saved strain arrays with the "
            "official commanded strain fields. "
            + strain_statement(1, c1_qualified_rows, series_label) + " "
            + strain_statement(2, c2_qualified_rows, star_label)
        )
    else:
        strain_text = "Strain is dimensionless; see settings.json for recorded strain definitions."
    scope = summary.get("scope")
    if isinstance(scope, Mapping) and scope.get("sample14_spatial_resolution_not_validated") is True:
        sample14_text = (
            "Sample 14 spatial resolution is withheld. For the anonymized participant code “Code A”, the values "
            "published in Table 6 of reference [1] differ from the values obtained by applying the procedure of "
            "the officially distributed analysis script to that participant's submitted results. It is therefore "
            "unclear which of the two a newly calculated value should be compared with, and this evaluation "
            "reports none rather than choose. The submitted results used for this recomputation are not bundled "
            "here, so the disagreement cannot be checked from this package."
        )
    else:
        sample14_text = "No Sample 14 spatial-resolution value is inferred from the supplied record."
    standard_mode_sentences = []
    if fixed_reference_independent:
        standard_mode_sentences.append(
            "The application's Standard Mode (the default) always uses **Incremental initial guess**; "
            "this benchmark did not, so each Challenge 1 fixed-reference result matches one target "
            "image to the reference independently of the other images. The effect of that difference "
            "on the scores was not measured."
        )
    if c2_all_second_order:
        standard_mode_sentences.append(
            "The application's default **Shape function:** setting is **First order**; Challenge 2 "
            "used **Second order**."
        )
    standard_mode_text = [" ".join(standard_mode_sentences), ""] if standard_mode_sentences else []
    lines = [
        report_title, "",
        f"{analysis_software} was evaluated on the International Digital Image Correlation Society (iDICs) "
        "2D DIC Challenges 1.0 and 2.0 [1, 2]. Source images are available from [iDICs](https://idics.org/challenge/); "
        "they are not redistributed here. This report highlights selected results; "
        "[summary.json](summary.json) contains every released result row.", "",
        "- [Design](#design)",
        "- [How to read the results](#how-to-read-the-results)",
        "- [Results](#results)",
        "- [Limits and re-evaluation](#limits-and-re-evaluation)",
        "- [References](#references)", "",
        "## Design", "",
        "This SHINARI-2D evaluation uses three separate designs for Challenge 1: one common numerical setting for 19 image series, a protocol-defined "
        f"condition-specific setting {condition_scope}, and a dense-grid setting for Samples 14–16. "
        "Challenge 2 covers six star fields and six subset sizes. Results from different designs are not merged.", "",
        *design_lines, "",
        "## How to read the results", "",
        "- Displacement and spatial periods are in image pixels (px); rotation is in degrees. "
        + strain_text,
        "- Smaller root-mean-square error (RMSE) is better. Every RMSE in this report sums squared errors "
        "over valid points but divides by planned points, so missing points add no squared-error term; "
        "read each RMSE with its coverage. Applying this denominator outside Samples 14–15 is a SHINARI-2D "
        "convention. Vector RMSE is sqrt(sum(u error² + v error²) / N_planned), summed over points where "
        "both components are valid. A maximum or a range in the Challenge 1 table "
        "is taken over the target images of the series.",
        "- Coverage is valid / planned point-comparisons; one grid point in 20 target images counts 20 times. "
        f"{validity_text} Higher coverage means fewer missing results, not necessarily greater accuracy.",
        "- The 90% recovery period (L10) is where a fixed degree-12 polynomial fit first recovers 90% of the imposed "
        f"amplitude as spatial period increases, {l10_values_text} versus spatial period "
        "as in the procedure of reference [2]. Smaller is better; a crossing beyond the tested range "
        "is a lower bound. Noise-floor spread is the sample standard deviation (denominator N_valid−1) of "
        "the same quantity along the same row of the undeformed image pair.",
        "- Metrological efficiency indicator (MEI), Eq. (3) of reference [2], is noise-floor spread × L10 for "
        "displacement (px²), or squared noise-floor spread × L10 for strain (strain²·px). Smaller is better "
        "only within the same quantity and image group. "
        "The group value averages the three lowest exact MEIs (L10 determined within the tested range), as "
        "reference [2] does for each code; bound-only and unavailable values are omitted.", "",
        "## Results", "",
        "### Challenge 1", "",
        "| Case | Design | Recorded result |", "|---|---|---|",
        *c1_result_rows, "",
        rotation_formula_note, "",
        f"Sample 13, an experimental laser-weld tensile sequence, yielded finite displacement at "
        f"{sample13_common} planned point-comparisons under the common setting and "
        f"{sample13_fit_text} under the condition-specific setting. No pointwise truth is available, "
        f"so this is a coverage comparison, not an accuracy comparison. {truth_free_text}", "",
        f"Sample 16 used the separate dense grid: {fmt_count(sample16_valid)} / "
        f"{fmt_count(sample16_planned)} point-comparisons were valid. Its absolute field-mean horizontal "
        f"displacement bias {sample16_bias_text}. A SHINARI-2D diagnostic counted "
        f"{fmt_count(sample16_gross_total)} valid points ({sample16_gross_fraction_text} of planned point-comparisons) "
        "whose horizontal displacement differed from the commanded stage displacement by more than "
        f"{sample16_gross_threshold}; missing points were counted separately.", "",
        "### Challenge 2", "",
        f"{c2_valid_sentence_en} The rows below give the smallest and largest tested subset for two "
        "fields; all six subset rows per group are in summary.json.", "",
        "| Field | Subset | L10 | Noise-floor spread |", "|---|---:|---:|---:|",
        *c2_endpoint_rows, "",
        all_sizes_tradeoff, "",
        "| Noisy group | Mean of three lowest exact MEIs | Subset conditions with exact MEI / planned |",
        "|---|---:|---:|",
        f"| Displacement, Star 2 | {with_unit(recorded_mei(2), 'px²')} | {valid_mei_settings(2)} |",
        f"| Displacement, Star 5 | {with_unit(recorded_mei(5), 'px²')} | {valid_mei_settings(5)} |",
        f"| Strain, Star 4 | {with_unit(recorded_mei(4), 'strain²·px')} | {valid_mei_settings(4)} |",
        f"| Strain, Star 6 | {with_unit(recorded_mei(6), 'strain²·px')} | {valid_mei_settings(6)} |", "",
        f"{fmt_count(c2_exact)} of {fmt_count(c2_planned)} subset conditions gave an L10 within the "
        f"tested period range; {fmt_count(c2_bound)} gave only a lower bound; "
        f"{fmt_count(c2_unavailable)} were unavailable.", "",
        "## Limits and re-evaluation", "",
        f"Under the Challenge 1 common setting, {fmt_count(scored_c1)} / "
        f"{fmt_count(quantitative_c1)} target-image comparisons with known truth values were scored; "
        f"{common_limits_text}", "",
        f"{c2_gross_abstract_en} Flagged valid points remain in the fit and valid count.", "",
        *standard_mode_text,
        sample14_text, "",
        "Experimental sequences without pointwise truth show coverage only. The scores are descriptive "
        "point estimates without confidence intervals; grid points and frames are repeated observations, "
        "not independent specimens. No numerical pass/fail threshold was set, and this benchmark does "
        "not test installation, the graphical interface, or batch operation.", "",
        f"Scores were calculated with {analysis_software}; see [provenance.json](provenance.json) "
        "for the analysis version and source fingerprints.", "",
        f"Use the [re-evaluation guide]({reevaluation_guide}) with separately obtained official images. "
        "A new run evaluates the release it is run on and writes its own records; it does not recreate "
        f"the files in this folder byte for byte. {raw_arrays_sentence} "
        "See [settings.json](settings.json) for the recorded settings and "
        "[DATA_DICTIONARY.md](DATA_DICTIONARY.md) for units, status, and missing-value rules.", "",
        worked_example_text, "",
        "## References", "",
        "1. Reu, P. L., Toussaint, E., Jones, E., et al. “DIC Challenge: Developing Images and Guidelines "
        "for Evaluating Accuracy and Resolution of 2D Analyses.” *Experimental Mechanics* 58, "
        "1067–1099 (2018). [doi:10.1007/s11340-017-0349-0](https://doi.org/10.1007/s11340-017-0349-0).",
        "2. Reu, P. L., Blaysat, B., Andó, E., et al. “DIC Challenge 2.0: Developing Images and Guidelines "
        "for Evaluating Accuracy and Resolution of 2D Analyses: Focus on the Metrological Efficiency "
        "Indicator.” *Experimental Mechanics* 62, 639–654 (2022). "
        "[doi:10.1007/s11340-021-00806-6](https://doi.org/10.1007/s11340-021-00806-6).", "",
    ]
    return "\n".join(lines)


def render_data_dictionary(
    *, provenance: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    summary: Mapping[str, Any] | None = None,
) -> str:
    """Explain the public result files without duplicating the JSON schema.

    The text is the same for every run except two statements. The Challenge 2
    strain definition is named only when every Challenge 2 condition in
    ``settings`` records it as Green–Lagrange strain; otherwise the reader is
    referred to the result report, which states what the run recorded. The
    Challenge 2 scored fields are named only when ``summary`` records ``v``
    for every displacement star and ``eyy`` for every strain star (see
    ``_scored_fields_match_star_quantities``).
    """

    c2_rows = settings.get("challenge2_settings_by_condition") if isinstance(settings, Mapping) else None
    c2_green_lagrange = isinstance(c2_rows, Mapping) and bool(c2_rows) and all(
        isinstance(row, Mapping) and row.get("strain_measure") == "green_lagrange"
        for row in c2_rows.values()
    )
    c2_strain_rule = (
        "Challenge 2 uses Green–Lagrange strain." if c2_green_lagrange
        else "The result report states the recorded Challenge 2 strain definition."
    )
    c2_strain_name = "Green–Lagrange strain" if c2_green_lagrange else "strain"
    c2_scored_field = (
        "the scored field (`selected_field`: `v` for displacement stars, `eyy` for strain stars)"
        if _scored_fields_match_star_quantities(summary) else "the selected field"
    )
    text = """# Reading the SHINARI-2D result files for the public iDICs benchmark

The [result report](README.md) gives the main findings. Use this page to interpret `summary.json`, `settings.json`, `provenance.json`, and the numerical worked example `sample1.dicproj` when included. These files contain recorded analysis results, not a certification or a pass/fail judgment. The JSON layout and analysis designs are SHINARI-2D conventions; the report cites the iDICs methods used.

- [Common rules](#common-rules)
- [Challenge 1 results](#challenge-1-results)
- [Challenge 2 results](#challenge-2-results)
- [Settings and provenance](#settings-and-provenance)
- [Worked project](#worked-project)

## Common rules

- Displacement and spatial distance are in image pixels (px), rotation in
  degrees, and strain is dimensionless. `u` is positive to the right; `v` is
  positive downward. `exx` and `eyy` are normal strain, and `exy` is tensor
  shear strain. Challenge 1 compares saved strain arrays with official commanded strain fields.
  `strain_measure` in settings.json gives a condition's strain definition when the run recorded it. @@C2_STRAIN_RULE@@
- A result row can describe a reference image, a reference-to-target image
  comparison, an image series, an image pair, or a subset condition. Check the
  row role and design before comparing values.
- Missing measurements are not zero. A field may be absent because it is
  inapplicable or could not be computed; JSON `null` also means no numerical
  value was recorded. Read the row role, status, and counts to distinguish them.
  In a worked project, a point is unavailable when `u` or `v` is non-finite.
- For a planned-denominator root-mean-square error (RMSE), only valid squared errors enter the
  numerator, while **all planned points** remain in the denominator. A low
  error with poor coverage can mislead; always read the valid and planned
  counts together. Smaller error and higher coverage are preferable.
- `schema` identifies the versioned JSON layout. `scope` flags interpretive
  limits; `evidence_stage = publication_final` denotes an integrity-checked
  evaluation run, not accuracy certification.

`official_groups` counts image groups: `present` means input available, `processed` counts groups only when the required design has no unexecuted images/pairs, and `valid_inputs` counts groups whose input archive matched the input catalog (size, SHA-256, file names, and decoded image content). These counts do not establish accuracy.

## Challenge 1 results

`summary.json → challenge1` keeps three designs separate:

| Key | Design |
|---|---|
| `c1-common-setting` | One numerical setting for all 19 image series; the recorded protocol assigns a fixed or sequential reference to each series (`reference_policy`). |
| `c1-condition-fit` | Settings assigned per series in the recorded protocol for selected series; `challenge1_protocol.json` states their purpose and selection rule under `official_condition_fit_v1`. |
| `c1-official-density` | A 5 px grid for Samples 14–16; Samples 14–15 use official pointwise truth grids, whereas Sample 16 uses official commanded stage positions. |

Each design has `groups` (series summaries) and `frames` (reference image
or target comparison). The reference row has `is_reference_image = true`.
It is excluded from truth-error scoring, but group-level requested and finite
point counts include it. `metrics = null` means no numerical score is reported
for that frame. Check `quantitatively_scored` to see whether truth was assigned
and `scoring_status` to see whether scoring succeeded; a truth-assigned frame
can still have `metrics = null` when scoring fails. `failure_category` names the first of these that applies: `analysis_failed` (the image's analysis did not complete), `score_failed` (its scoring failed), `no_pointwise_truth` (a target image without truth values; not a failure). It is `null` when none applies.

| Field or family | Reading rule |
|---|---|
| `planned_comparison_count`, `success_comparison_count`, `failed_comparison_count` | Target images, excluding the reference. Failed = planned − successful; execution success does not establish accuracy. |
| `quantitative_condition_count`, `successfully_scored_quantitative_condition_count` | Comparisons with assigned truth, and those whose score was computed. A processed image can lack a score. |
| `nominal_requested_subset_point_count`, `product_subset_point_count`, `finite_subset_point_count` | Requested points, points on the output grid, and points with finite `u` and `v`, respectively. Requested minus output-grid points are edge exclusions; output-grid minus finite points are invalid output points. For a series without truth values, the report's coverage divides the sum of finite points by the sum of nominal requested points over the target-image rows (`is_reference_image = false`). |
| `requested_range_finite_density` | Finite points divided by nominal requested points, given for each frame row and each group row; higher is better. The denominator includes missing points. A group value includes the reference row, so it can differ from the report's target-image coverage. |
| `valid_fraction` in a `metrics` component | `valid_point_count` divided by `planned_point_count` for that component; higher is better. This denominator can differ from the frame's nominal requested points. In the report's Challenge 1 table, the valid / planned counts of an RMSE row are the scored component's `valid_point_count` and `planned_point_count` summed over the target images; for vector RMSE they are `vector_valid_point_count` and that count plus `vector_failed_point_count`. |
| `rmse_official_planned_denominator` | `sqrt(sum(valid error²) / N_planned)`. Missing points add no squared-error term; read with coverage. Unit follows the measured quantity. Applying this denominator outside Samples 14–15 is a SHINARI-2D convention. |
| `rmse_valid_points` | `sqrt(sum(valid error²) / N_valid)`; unlike the planned-denominator RMSE, only finite measurements enter the denominator. |
| `mean_bias`, `standard_deviation` | Mean measured-minus-truth error and spread among valid points. Bias nearer zero and smaller spread are better; component-error spread uses the population denominator. |
| `measured_angle_mean_deg`, `angle_error_mean_deg`, `angle_error_sample_standard_deviation_deg` | Each valid point's angle is `atan(hypot(u, v) / r)`, with `r` the distance from the rotation center. Rotation angle mean and point-mean angle error (measured minus known) use `valid_point_count`; angle-error sample spread uses `valid_point_count − 1`. All are in degrees; `null` when too few valid points. For an exact rigid rotation θ the formula returns atan(2·sin(θ/2)), so the mean angle error includes the offset atan(2·sin(θ/2)) − θ (about -0.112° at 10°, -0.0142° at 5°); that offset belongs to the formula and is not a measurement error. |
| `step_bias_px` | Recovered displacement step in Sample 3b (mean `v` on the plateau lower in the image minus mean `v` on the plateau higher in the image) minus the known step. The transition band is excluded; this does not measure transition width. |
| `standard_deviation_ddof`, `mean_within_line_standard_deviation`, `max_abs_line_mean_bias` | Line spread uses divisor `N_valid_in_line − standard_deviation_ddof`. Mean within-line spread averages `valid_line_count_for_noise` computable lines (px or strain); maximum absolute line bias is the largest absolute line-mean bias among the `valid_line_count_for_bias` lines whose coordinate lies in the range used for bias (x from 50 to 1995 px in Sample 14, y from 50 to 945 px in Sample 15, ends included), not an average across lines. The mean and the maximum are `null` if no line is computable. |
| `primary_mean_horizontal_u` for Sample 16 | `mean_bias_px` is `measured_mean_u_px` (the mean measured `u` over valid points) minus the commanded stage displacement expressed as image `u`. The report gives the range of the absolute value of `mean_bias_px` over the target images as the Sample 16 bias. |
| `gross_error_count` for Sample 16 | Valid points whose absolute horizontal displacement error exceeds its recorded threshold. `gross_error_fraction_of_planned` divides this count by all planned points (the planned-point denominator); invalid points are not counted as gross errors and are reported separately. This SHINARI-2D diagnostic is not a pass/fail metric. |

The `metric_family` value identifies which truth and quantity a frame uses:
uniform translation, displacement step, rotation, Sample 11b strain change,
Sample 14 or 15 pointwise fields, or Sample 16 stage-mean displacement.
Check the corresponding `metrics` object for the measured component and
valid/planned counts. In `summary.json`, the `scope` flag
`sample14_spatial_resolution_not_validated` identifies runs for which Sample 14
spatial resolution is not validated; see the result report for any recorded reason. The known values of Challenge 1 (for example a commanded translation, step, or rotation angle) are not exported; where a `metrics` object gives a measured value and its error, the known value is the measured value minus the error.

## Challenge 2 results

`summary.json → challenge2` has `pairs` (deformed or undeformed noise-floor
images), `conditions` (one star and subset size), and `stars` (group summaries).
Stars 1, 2, and 5 measure displacement; Stars 3, 4, and 6 measure
@@C2_STRAIN_NAME@@. The noise-free Stars 1 and 3 have no metrological
efficiency indicator (MEI). For this evaluation, a valid point requires finite
`u`, `v`, @@C2_SCORED_FIELD@@ and
zero-mean normalized cross-correlation (ZNCC), with ZNCC ≥ 0.5. This threshold
is a SHINARI-2D choice; excluded and invalid points remain in the planned count.

| Field | Reading rule |
|---|---|
| `metric_valid`, `job_metric_valid` | True means the required metric calculations for the pair or condition completed with enough valid points (at least 13 in a deformed pair, one per coefficient of the degree-12 fit, and at least 2 in a noise-floor pair). False means too few valid points or a failed calculation; for a pair, `failure_category` is then `metric_unavailable`. Neither flag means that an L10 crossing was found or that an accuracy threshold was passed. |
| `l10_px`, `spatial_resolution_status` | L10 is the spatial period (px) at the first upward crossing of 90% amplitude recovery by a fixed degree-12 polynomial fit; smaller means finer recoverable detail. Read the status table below to distinguish exact, bound-only, and unavailable values. Bound values are not exported. In `pairs`, the `l10_px` key is present only when the status is not `null`. The row of a pair whose analysis failed has neither key; all other noise-floor rows have `spatial_resolution_status = null`. |

| Status | `l10_px` | Interpretation |
|---|---|---|
| `exact_upward_crossing_observed` | Measured crossing | Within the tested period range |
| `right_censored_beyond_measured_period_range` | `null` | Lower bound beyond the range |
| `left_censored_below_measured_period_range` | `null` | Upper bound below the range |
| `null` | `null` in `conditions`; no `l10_px` key in `pairs` | No crossing estimate |

| Field | Reading rule |
|---|---|
| `fit_rmse` | RMSE of valid central-row estimates about the degree-12 polynomial fit, not pointwise error from truth. Unit follows displacement or strain. |
| `noise_sample_std_ddof1` | Noise-floor sample spread among valid central-row points; divisor `N_valid − 1`; smaller is better. |
| `mei`, `mei_status` | Noise-floor spread × L10 for displacement (px²), squared noise-floor spread × L10 for strain (strain²·px). Compare only within one quantity and image group. Requires an exact L10; bound-only and noise-free cases have no exact MEI. |
| `gross_error_count` in `conditions` | SHINARI-2D diagnostic, not an official iDICs metric: valid estimates in that condition's deformed pair whose absolute value exceeds twice `true_amplitude` (given in the deformed pair's `pairs` row). For a rate, divide by that pair's planned central-row points (`nominal_roi_subset_point_count`); invalid estimates are not counted as gross errors and are reported separately. |
| `valid_job_count`, `exact_mei_count` | Computable conditions and conditions with `mei_status = exact`, each out of `planned_subset_count`. These are completeness counts, not accuracy-pass counts. |
| `official_mean_three_lowest_mei` | Mean of the three lowest exact MEIs, denominator 3; smaller is better within one group. The aggregation procedure is documented in [the result report](README.md#how-to-read-the-results); the word `official` in the key name does not imply certification. `official_mean_three_lowest_mei_valid` requires at least three exact values; otherwise the mean is `null`. Failed and bound-only settings receive neither zero nor a penalty. |

## Settings and provenance

`settings.json` records parameters for each design and condition. A search
radius `search_range` of r searches initial template-center offsets from `−r` through `+r` px
on each image axis before subpixel refinement; a point whose correlation peak lies on the edge of that range has no value, except where the image border cuts the search window short. `icgn_fallback = "nan"`
means that a point whose subpixel refinement is not accepted has no value (no substitute estimate is used); `icgn_reject_zncc` is the lowest final ZNCC that is accepted. A false value of
`parameters_selected_after_observing_results` records that the settings were
declared before analysis; this package cannot independently verify that timing. A true value records that at least one setting was chosen after earlier results had been viewed; `parameters_selected_after_observing_results_detail`, when present, gives the run's recorded note on what was chosen. `null` means that this package does not state when the settings were chosen.
Subset size and `step_size` are in pixels; `strain_source = grid` uses output-grid gradients, and `strain_window` counts grid points per window axis. `preprocess_static_layer` enables **Static artifact removal**. `icgn_shape` is the IC-GN shape function: `affine` is first order and `quadratic` is second order. In `summary.json`, Challenge 2 `pairs` and `conditions` with `scoring_profile = gui_default_correction_off` were scored from uncorrected values; the name does not mean that every analysis parameter was at its application default.
`strain_measure` is the strain definition: `engineering` (small strain), `green_lagrange`, or `true` (logarithmic). `fixed_reference_carryover` (**Incremental initial guess**: with a fixed reference, each image's search starts from the previous image's solution, and each point's motion is compared with that of the surrounding points), `global_motion_comp` (**Global motion prediction**), and `progressive_subset` (**Use progressive analysis**) are true only when that option was used. `update_reference` is true where `reference_policy` is `sequential` (**Incremental correlation**). `adaptive_reference` is a retired option kept as recorded.
An `nmt_enabled` setting allows optional outlier-corrected values (neighborhood-median outlier check) to be computed; false means that the condition computed none. `correction_enabled = false` together with `optional_correction_arrays_are_not_the_published_scoring_view = true` records that every published score was calculated from uncorrected values, whether or not a condition also computed optional corrected values; `null` means that the run record does not establish it.

`challenge1_protocol_sha256` and `official_input_catalog_sha256` are the
SHA-256 hashes of the analysis-time `challenge1_protocol.json` and
`source_catalog.json`. A copy of either file matches its recorded hash only if it is byte-identical to the analysis-time file; analysis-time copies are not bundled separately with these results.

`provenance.json` gives the analysis version, environment, source-file
SHA-256 fingerprints, and original-run identifiers. `analysis_commit` is the commit of the source tree in which the analysis ran; it identifies that tree and need not exist in the public repository. `exporter_sha256`
identifies the exporter (`export_public_results.py`) that wrote the JSON; a later version can render the
Markdown without recalculating those results. Exporting left the original
run record unchanged (`original_campaign_is_not_modified`), and the full
execution record is not included (`full_execution_record_included` is false).
Historical source hashes describe analysis-time files and need not match a
later public checkout.

## Worked project

Check `summary.json → sample1_project → status` before opening the example.
`included_without_images` means `sample1.dicproj` holds the Sample 1 results of the
Challenge 1 common setting; the exporter always packages this case and does not select it by its results.
`omitted_incomplete_sample1` means it was not provided because that series was incomplete.
When included, `result_frame_count` gives the stored target-frame count, and `official_images` lists the official image file names: the reference image first, then the target images in `frame_ordinal` order. The reference image is not embedded;
separately obtained images can be placed in a `Sample1` folder beside the project.

For numerical use, require both `u` and `v` to be finite. Other arrays can hold
finite values at unavailable positions, and strain values there can look like valid ones; those values are **not measurements**.
Read valid/planned counts for this run from the Sample 1 common-setting `frames`
rows in `summary.json`, excluding the reference row.
"""
    return (
        text.replace("@@C2_STRAIN_RULE@@", c2_strain_rule)
        .replace("@@C2_STRAIN_NAME@@", c2_strain_name)
        .replace("@@C2_SCORED_FIELD@@", c2_scored_field)
    )


def export_public_results(
    run_root: Path,
    output: Path,
    *,
    presentation_version: str | None = None,
    reevaluation_guide: str | None = None,
) -> Path:
    """Write the six public files to a new folder below the work area.

    ``reevaluation_guide``, when given, is the README link to the
    re-evaluation guide, used as written (for example ``../README.md`` for
    files that will sit one level below that guide). Otherwise the link is
    the relative path from the output folder to this suite's guide.
    """

    guide_override = None if reevaluation_guide is None else _relative_link(reevaluation_guide)
    run_root = run_root.resolve()
    output = campaign.require_below_work(output, "public output")
    for protected in (run_root, campaign.DEFAULT_ASSET_ROOT, campaign.DEFAULT_PARTICIPANT_ROOT):
        if campaign.paths_overlap(output, protected):
            raise PublicExportError("public output must not overlap source evidence or inputs")
    if output.exists():
        raise FileExistsError("public output already exists; use a new destination")
    data = read_verified_campaign(run_root)
    payloads = build_public_payloads(data, run_root)
    for payload in payloads.values():
        _audit_public_strings(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / (".idics-public-" + uuid.uuid4().hex)
    staging.mkdir()
    # On failure the uniquely named staging folder is retained for diagnosis;
    # existing outputs and the source run record are never deleted or replaced.
    payloads["summary.json"]["sample1_project"] = write_sample1_project(data, staging)
    for name, payload in payloads.items():
        _audit_public_strings(payload)
        campaign.write_json_new(staging / name, payload)
    displayed_version = (
        presentation_version.strip()
        if isinstance(presentation_version, str) and presentation_version.strip()
        else campaign.product_version()
    )
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", displayed_version) is None:
        raise PublicExportError("presentation version must use MAJOR.MINOR.PATCH")
    if guide_override is not None:
        guide_link = guide_override
    else:
        guide = campaign.HERE / "PUBLIC_REPRODUCTION.md"
        if not guide.is_file():
            guide = campaign.HERE / "README.md"
        guide_link = Path(os.path.relpath(guide, output)).as_posix()
    with (staging / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render_readme(
            payloads["summary.json"],
            provenance=payloads["provenance.json"],
            presentation_version=displayed_version,
            settings=payloads["settings.json"],
            reevaluation_guide=guide_link,
        ))
    with (staging / "DATA_DICTIONARY.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render_data_dictionary(
            provenance=payloads["provenance.json"], settings=payloads["settings.json"],
            summary=payloads["summary.json"],
        ))
    if not {item.name for item in staging.iterdir()} <= OUTPUT_FILES:
        raise PublicExportError("unexpected public export file")
    # Verify the source seals again after reading the raw Sample 1 arrays, so
    # that nothing is published if the run record changed during the export.
    read_verified_campaign(run_root)
    if output.exists():
        raise FileExistsError("public output appeared during export")
    os.rename(staging, output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reevaluation-guide", metavar="RELATIVE_LINK",
        help="README link to the re-evaluation guide, used as written; a relative path "
             "with forward slashes, for example ../README.md. By default, the path from "
             "the output folder to this suite's guide.",
    )
    args = parser.parse_args(argv)
    export_public_results(args.run_root, args.output, reevaluation_guide=args.reevaluation_guide)
    print("Public numerical export complete; no input images were copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
