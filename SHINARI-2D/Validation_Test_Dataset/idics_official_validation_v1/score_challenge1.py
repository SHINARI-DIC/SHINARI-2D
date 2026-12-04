#!/usr/bin/env python3
"""Score a write-once Challenge 1.0 run from its saved product fields.

The dataset and assessment method are described by Reu et al. (2018),
https://doi.org/10.1007/s11340-017-0349-0; the scoring is implemented in
``challenge1_core``. Supply a saved run directory; scores are written without
overwriting existing outputs. On another computer, use --asset-root to locate
the separately obtained official inputs instead of recorded absolute paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import challenge1_core as core


SCORE_SCHEMA = "shinari/idics-challenge-1-score/7"
PLAN_SCHEMA = "shinari/idics-challenge-1-campaign-plan/3"
RUN_SCHEMA = "shinari/idics-challenge-1-run/5"
EXECUTION_INDEX_SCHEMA = "shinari/idics-challenge-1-execution-index/5"
FRAME_SCHEMA = "shinari/idics-challenge-1-frame/3"

_COMPLETION_ONLY_KEYS = {
    "completed_utc",
    "elapsed_wall_seconds",
    "git_at_completion",
    "code_files_at_completion",
    "code_unchanged_during_run",
    "code_files_changed_during_run",
    "input_contract_at_completion",
    "input_contract_unchanged_during_run",
    "completion",
}


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(core.json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _load_raw(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"ref_x", "ref_y", "u", "v", "correlation", "exx", "eyy", "exy"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"raw result is missing arrays: {sorted(missing)}")
        return {name: np.asarray(archive[name]).copy() for name in required}


def _canonical_mapping_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        core.json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_completion_manifest(
    run_dir: Path,
    start_manifest: Mapping[str, Any],
    *,
    runner_pre_final: bool,
) -> dict[str, Any]:
    """Require a write-once completion record except during runner-internal scoring."""

    completion_path = run_dir / "run_manifest.json"
    if runner_pre_final:
        if completion_path.exists():
            raise ValueError(
                "runner pre-final scoring is invalid after a completion manifest exists"
            )
        return {
            "mode": "runner_internal_before_write_once_completion_manifest",
            "completion_manifest_required": False,
            "completion_contract_verified": False,
        }
    if not completion_path.is_file():
        raise ValueError(
            "Challenge 1 run is incomplete: run_manifest.json is required for standalone scoring"
        )
    final_manifest = core.load_json(completion_path)
    if final_manifest.get("schema") != RUN_SCHEMA:
        raise ValueError("Challenge 1 completion manifest has an unknown schema")

    expected_keys = (
        set(start_manifest) - {"complete_official_plan"}
    ) | _COMPLETION_ONLY_KEYS
    if set(final_manifest) != expected_keys:
        raise ValueError(
            "Challenge 1 completion manifest fields differ from the write-once contract"
        )
    for key, expected in start_manifest.items():
        if key == "complete_official_plan":
            continue
        if final_manifest.get(key) != expected:
            raise ValueError(
                f"Challenge 1 completion manifest changed start field: {key}"
            )

    completed_utc = final_manifest.get("completed_utc")
    elapsed = final_manifest.get("elapsed_wall_seconds")
    if not isinstance(completed_utc, str) or not completed_utc:
        raise ValueError("Challenge 1 completion timestamp is missing")
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
        raise ValueError("Challenge 1 completion elapsed time is invalid")
    if final_manifest.get("code_unchanged_during_run") is not True:
        raise ValueError("Challenge 1 product/scoring code changed during the run")
    if final_manifest.get("code_files_changed_during_run") != []:
        raise ValueError("Challenge 1 completion code-change list is not empty")
    if final_manifest.get("code_files_at_completion") != start_manifest.get("code_files"):
        raise ValueError("Challenge 1 completion code identities differ from run start")

    start_input = start_manifest.get("input_contract")
    completion_input = final_manifest.get("input_contract_at_completion")
    if not isinstance(start_input, dict) or not isinstance(completion_input, dict):
        raise ValueError("Challenge 1 start or completion input contract is missing")
    if final_manifest.get("input_contract_unchanged_during_run") is not True:
        raise ValueError("Challenge 1 official input contract changed during the run")
    if _canonical_mapping_sha256(start_input) != _canonical_mapping_sha256(
        completion_input
    ):
        raise ValueError(
            "Challenge 1 completion input contract differs from the start contract"
        )

    completion = final_manifest.get("completion")
    if not isinstance(completion, dict):
        raise ValueError("Challenge 1 completion summary is missing")
    if completion.get("campaign_plan_sha256") != start_manifest.get(
        "campaign_plan_sha256"
    ):
        raise ValueError("Challenge 1 completion plan identity differs from run start")
    if completion.get("scoring_completed") is not True:
        raise ValueError("Challenge 1 original runner scoring did not complete")
    if not isinstance(completion.get("score_summary"), str) or not completion.get(
        "score_summary"
    ):
        raise ValueError("Challenge 1 completion manifest lacks its original score path")
    if (
        start_manifest.get("evidence_stage") == "publication_final"
        and completion.get("publication_final_integrity_valid") is not True
    ):
        raise ValueError("Challenge 1 publication-final integrity contract is invalid")

    return {
        "mode": "completed_write_once_run",
        "completion_manifest_required": True,
        "completion_contract_verified": True,
        "completion_manifest": "run_manifest.json",
        "completion_manifest_sha256": core.sha256_file(completion_path),
        "input_contract_sha256": _canonical_mapping_sha256(start_input),
    }


def _validate_campaign_plan(
    plan: Mapping[str, Any],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[int, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
]:
    """Validate saved Challenge 1 grid geometry and reference plans."""

    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(
            "Unsupported Challenge 1 plan schema; create a new run with the current runner before "
            "scoring"
        )
    if plan.get("product_support_is_inferred_from_search_range") is not False:
        raise ValueError("campaign product support was inferred instead of measured")
    supports_value = plan.get("supports")
    frames_value = plan.get("frames")
    if not isinstance(supports_value, dict) or not isinstance(frames_value, list):
        raise ValueError("current Challenge 1 plan lacks supports or frames")
    supports: dict[str, Mapping[str, Any]] = {}
    for support_id, raw_support in supports_value.items():
        if not isinstance(raw_support, dict) or raw_support.get("support_id") != support_id:
            raise ValueError("campaign support identifier is inconsistent")
        image_height, image_width = (
            int(value) for value in raw_support["image_shape"]
        )
        if image_height <= 0 or image_width <= 0:
            raise ValueError("campaign image shape is not positive")
        requested_subset = int(raw_support["requested_subset_size"])
        effective_subset = int(raw_support["effective_subset_size"])
        step = int(raw_support["step_size"])
        expected_effective_subset = (
            requested_subset if requested_subset % 2 else requested_subset + 1
        )
        if requested_subset <= 0 or effective_subset != expected_effective_subset:
            raise ValueError("campaign effective subset size is inconsistent")
        if step <= 0:
            raise ValueError("campaign step size is not positive")
        half = effective_subset // 2
        roi = raw_support.get("roi_xywh")
        if roi is None:
            rx, ry, rw, rh = 0, 0, image_width, image_height
        else:
            rx, ry, rw, rh = (int(value) for value in roi)
            if rw <= 0 or rh <= 0:
                raise ValueError("campaign ROI dimensions are not positive")
        nominal_start_x = max(half, rx + half)
        nominal_stop_x = min(image_width - half, rx + rw - half)
        nominal_start_y = max(half, ry + half)
        nominal_stop_y = min(image_height - half, ry + rh - half)
        nominal_x = np.arange(
            nominal_start_x,
            nominal_stop_x,
            step,
            dtype=np.float64,
        )
        nominal_y = np.arange(
            nominal_start_y,
            nominal_stop_y,
            step,
            dtype=np.float64,
        )
        nominal_count = int(nominal_x.size * nominal_y.size)
        if list(raw_support["nominal_requested_grid_shape"]) != [
            int(nominal_y.size),
            int(nominal_x.size),
        ]:
            raise ValueError("frozen nominal grid shape is inconsistent")
        if int(raw_support["nominal_requested_subset_point_count"]) != nominal_count:
            raise ValueError("frozen nominal denominator is inconsistent")
        nominal = raw_support.get("nominal_requested_grid")
        if not isinstance(nominal, dict) or (
            list(nominal.get("start_xy", [])),
            list(nominal.get("stop_exclusive_xy", [])),
            list(nominal.get("grid_shape", [])),
            int(nominal.get("subset_point_count", -1)),
        ) != (
            [nominal_start_x, nominal_start_y],
            [nominal_stop_x, nominal_stop_y],
            [int(nominal_y.size), int(nominal_x.size)],
            nominal_count,
        ):
            raise ValueError("frozen nominal grid details are inconsistent")

        product = raw_support.get("product_grid")
        if not isinstance(product, dict):
            raise ValueError("campaign support lacks a product grid")
        product_shape = tuple(int(value) for value in raw_support["product_grid_shape"])
        product_x = np.asarray(product["x_coordinates_px"], dtype=np.float64)
        product_y = np.asarray(product["y_coordinates_px"], dtype=np.float64)
        if (
            product_x.ndim != 1
            or product_y.ndim != 1
            or product_x.size == 0
            or product_y.size == 0
            or not np.all(np.isfinite(product_x))
            or not np.all(np.isfinite(product_y))
            or not np.array_equal(product_x, np.rint(product_x))
            or not np.array_equal(product_y, np.rint(product_y))
        ):
            raise ValueError("frozen product axes are not finite integer pixel centers")
        if product_shape != (int(product_y.size), int(product_x.size)):
            raise ValueError("frozen product axes disagree with product grid shape")
        if product_x.size > 1 and not np.all(np.diff(product_x) == step):
            raise ValueError("frozen product x coordinates use the wrong step")
        if product_y.size > 1 and not np.all(np.diff(product_y) == step):
            raise ValueError("frozen product y coordinates use the wrong step")
        if (
            float(product_x[0]) < nominal_start_x
            or float(product_x[-1]) >= nominal_stop_x
            or float(product_y[0]) < nominal_start_y
            or float(product_y[-1]) >= nominal_stop_y
        ):
            raise ValueError("frozen product grid extends outside the nominal subset domain")
        product_xx, product_yy = np.meshgrid(product_x, product_y)
        product_hash = core.coordinate_sha256(product_xx, product_yy)
        if product_hash != product.get("reference_coordinate_sha256"):
            raise ValueError("frozen product coordinate hash is inconsistent")
        product_count = int(product_x.size * product_y.size)
        if int(raw_support["product_subset_point_count"]) != product_count:
            raise ValueError("frozen product denominator is inconsistent")
        if (
            list(product.get("start_xy", [])),
            list(product.get("stop_exclusive_xy", [])),
            list(product.get("grid_shape", [])),
            int(product.get("subset_point_count", -1)),
        ) != (
            [int(product_x[0]), int(product_y[0])],
            [int(product_x[-1]) + step, int(product_y[-1]) + step],
            list(product_shape),
            product_count,
        ):
            raise ValueError("frozen product grid details are inconsistent")
        if not 0 < product_count <= nominal_count:
            raise ValueError("frozen product denominator is outside the nominal count")
        preexcluded = nominal_count - product_count
        if int(raw_support["image_edge_preexcluded_subset_point_count"]) != preexcluded:
            raise ValueError("frozen preanalysis count deficit is inconsistent")
        common_count = int(
            np.intersect1d(nominal_x, product_x).size
            * np.intersect1d(nominal_y, product_y).size
        )
        if int(raw_support["common_coordinate_subset_point_count"]) != common_count:
            raise ValueError("frozen nominal/product coordinate overlap is inconsistent")
        phase_delta = [
            int(product_x[0] - nominal_x[0]),
            int(product_y[0] - nominal_y[0]),
        ]
        phase_modulo = [int(value % step) for value in phase_delta]
        same_coordinates = bool(
            product_shape == (int(nominal_y.size), int(nominal_x.size))
            and np.array_equal(product_x, nominal_x)
            and np.array_equal(product_y, nominal_y)
        )
        relation = (
            "identical"
            if same_coordinates
            else (
                "same_phase_reduced_support"
                if phase_modulo == [0, 0]
                else "different_grid_phase"
            )
        )
        if (
            int(raw_support["nominal_only_coordinate_subset_point_count"])
            != nominal_count - common_count
            or int(raw_support["product_only_coordinate_subset_point_count"])
            != product_count - common_count
            or list(raw_support["grid_phase_delta_xy"]) != phase_delta
            or list(raw_support["grid_phase_modulo_step_xy"]) != phase_modulo
            or bool(raw_support["same_subset_coordinates"]) != same_coordinates
            or raw_support["coordinate_relation"] != relation
        ):
            raise ValueError("frozen nominal/product coordinate relationship is inconsistent")
        if (
            list(raw_support.get("grid_shape", [])) != list(product_shape)
            or int(raw_support.get("planned_subset_point_count", -1)) != nominal_count
        ):
            raise ValueError("frozen compatibility aliases are inconsistent")
        if raw_support.get("product_support_measured_before_target_analysis") is not True:
            raise ValueError("product support was not frozen before target analysis")
        if not isinstance(raw_support.get("product_support_backend"), str) or not str(
            raw_support["product_support_backend"]
        ):
            raise ValueError("campaign product backend identity is missing")
        reference = raw_support.get("reference_input_contract")
        if not isinstance(reference, dict) or reference.get(
            "expected_pixel_sha256"
        ) != reference.get("observed_pixel_sha256"):
            raise ValueError("support probe reference input identity is inconsistent")
        if re.fullmatch(
            r"[0-9a-f]{64}", str(reference.get("expected_pixel_sha256", ""))
        ) is None or (
            reference.get("matches_catalog") is not True
            or list(reference.get("expected_shape", []))
            != list(reference.get("observed_shape", []))
            or reference.get("expected_dtype") != reference.get("observed_dtype")
            or list(reference.get("analysis_shape", []))
            != [image_height, image_width]
            or not isinstance(reference.get("archive_relative_path"), str)
            or re.fullmatch(
                r"[0-9a-f]{64}", str(reference.get("archive_sha256", ""))
            )
            is None
            or not isinstance(reference.get("member_path"), str)
        ):
            raise ValueError("support probe reference hash or analysis shape is inconsistent")
        supports[str(support_id)] = raw_support

    settings_value = plan.get("settings_by_set")
    if not isinstance(settings_value, dict) or set(settings_value) != set(supports):
        raise ValueError(
            "campaign analysis settings are missing or differ from frozen supports"
        )
    settings_by_set: dict[str, Mapping[str, Any]] = {}
    for set_name, support in supports.items():
        raw_settings = settings_value.get(set_name)
        if not isinstance(raw_settings, dict):
            raise ValueError(f"campaign analysis settings for {set_name} are not an object")
        reference_policy = raw_settings.get("reference_policy")
        if reference_policy not in {"fixed", "sequential"}:
            raise ValueError(
                f"campaign analysis reference policy for {set_name} is invalid"
            )
        expected_update_reference = reference_policy == "sequential"
        if raw_settings.get("update_reference") is not expected_update_reference:
            raise ValueError(
                f"campaign analysis reference update setting for {set_name} is inconsistent"
            )
        expected_support_settings = {
            "subset_size": int(support["requested_subset_size"]),
            "step_size": int(support["step_size"]),
            "search_range": int(support["search_range"]),
            "method": str(support["method"]),
        }
        for key, expected_value in expected_support_settings.items():
            if raw_settings.get(key) != expected_value:
                raise ValueError(
                    f"campaign analysis setting {key} for {set_name} "
                    "differs from its frozen support"
                )
        settings_by_set[set_name] = raw_settings

    frames: dict[int, Mapping[str, Any]] = {}
    used_paths: set[str] = set()
    used_frame_plan_ids: set[str] = set()
    for frame in frames_value:
        if not isinstance(frame, dict):
            raise ValueError("campaign frame plan is not an object")
        job_index = int(frame["job_index"])
        if job_index in frames:
            raise ValueError("campaign frame plan has a duplicate job index")
        if frame.get("support_id") not in supports:
            raise ValueError("campaign frame refers to an unknown support")
        if frame.get("set_name") != frame.get("support_id"):
            raise ValueError("campaign frame set differs from its frozen support")
        official_entry = frame.get("official_entry")
        if not isinstance(official_entry, dict):
            raise ValueError("campaign frame lacks its frozen official entry")
        for key in ("job_index", "set_name", "frame_ordinal", "member_path"):
            if official_entry.get(key) != frame.get(key):
                raise ValueError(f"campaign official entry {key} is inconsistent")
        frame_plan_id = str(frame.get("frame_plan_id", ""))
        if frame_plan_id != f"frame-{job_index:03d}" or frame_plan_id in used_frame_plan_ids:
            raise ValueError("campaign frame plan identifier is inconsistent or duplicated")
        used_frame_plan_ids.add(frame_plan_id)
        expected_hash = str(frame.get("expected_pixel_sha256", ""))
        if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError("campaign frame input pixel hash is malformed")
        if official_entry.get("expected_pixel_sha256") != expected_hash:
            raise ValueError("campaign official entry input hash is inconsistent")
        for field, prefix, suffix in (
            ("raw_npz", "raw/", ".npz"),
            ("profile_json", "profiles/", ".json"),
            ("frame_record_json", "frames/", ".json"),
        ):
            relative = str(frame.get(field, "")).replace("\\", "/")
            if not relative.startswith(prefix) or not relative.endswith(suffix):
                raise ValueError(f"campaign frame {field} is outside its fixed directory")
            canonical_relative = relative.casefold()
            if canonical_relative in used_paths or ".." in Path(relative).parts:
                raise ValueError("campaign frame output path is duplicated or unsafe")
            used_paths.add(canonical_relative)
        frames[job_index] = frame
    if len(frames) != int(plan.get("selected_frame_count", -1)):
        raise ValueError("campaign selected frame count differs from frame plan")
    if set(supports) != {str(frame["support_id"]) for frame in frames.values()}:
        raise ValueError("campaign contains unused or missing product supports")
    frames_by_set: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for frame in frames.values():
        frames_by_set[str(frame["set_name"])].append(frame)
    for set_name, set_frames in frames_by_set.items():
        ordered = sorted(set_frames, key=lambda item: int(item["frame_ordinal"]))
        if len({int(frame["frame_ordinal"]) for frame in ordered}) != len(ordered):
            raise ValueError("campaign frame ordinals are duplicated within a set")
        references = [
            frame
            for frame in ordered
            if bool(frame["official_entry"].get("is_reference_image"))
        ]
        if len(references) != 1:
            raise ValueError("campaign set must contain exactly one initial reference frame")
        initial_reference_id = str(references[0]["frame_plan_id"])
        policy = settings_by_set[set_name]["reference_policy"]
        if policy == "sequential" and ordered[0] is not references[0]:
            raise ValueError("campaign sequential set does not start at its reference frame")
        for index, frame in enumerate(ordered):
            expected_source = (
                initial_reference_id
                if policy == "fixed"
                else str((frame if index == 0 else ordered[index - 1])["frame_plan_id"])
            )
            if frame.get("planned_reference_source_frame_plan_id") != expected_source:
                raise ValueError("campaign planned reference source is inconsistent")
    comparison_count = sum(
        not bool(frame["official_entry"].get("is_reference_image"))
        for frame in frames.values()
    )
    if comparison_count != int(plan.get("selected_comparison_count", -1)):
        raise ValueError("campaign selected comparison count differs from frame plan")

    nominal_total = sum(
        int(supports[str(frame["support_id"])][
            "nominal_requested_subset_point_count"
        ])
        for frame in frames.values()
    )
    product_total = sum(
        int(supports[str(frame["support_id"])]["product_subset_point_count"])
        for frame in frames.values()
    )
    accounting = plan.get("coverage_accounting")
    if not isinstance(accounting, dict) or (
        int(accounting.get("nominal_requested_subset_point_count", -1)),
        int(accounting.get("product_subset_point_count", -1)),
        int(accounting.get("image_edge_preexcluded_subset_point_count", -1)),
    ) != (nominal_total, product_total, nominal_total - product_total):
        raise ValueError("campaign coverage totals differ from frozen frame supports")
    fixed = plan.get("official_fixed_scoring_denominators")
    if fixed != {
        "sample14_official_region_point_count": 39_000,
        "sample15_official_region_point_count": 67_304,
    }:
        raise ValueError("official Sample 14/15 fixed denominators differ")
    return supports, frames, settings_by_set


def _require_start_settings_match_plan(
    start_manifest: Mapping[str, Any],
    settings_by_set: Mapping[str, Mapping[str, Any]],
) -> None:
    """Require the analysis settings in the start manifest to equal those in the campaign plan."""

    start_settings = start_manifest.get("settings_by_set")
    if not isinstance(start_settings, dict) or start_settings != settings_by_set:
        raise ValueError(
            "Challenge 1 analysis settings differ between the start manifest "
            "and campaign plan"
        )


def _verify_set_initialization_failure_contract(
    records: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require one set-level initialization failure to cover its whole set."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("set_name"))].append(record)
    failed_set_count = 0
    for set_name, set_records in grouped.items():
        initialization_records = [
            record
            for record in set_records
            if record.get("execution_failure_scope")
            == "entire_set_initialization"
        ]
        if not initialization_records:
            continue
        required_failure_fields = (
            "execution_failure_stage",
            "error_type",
            "error_message",
            "traceback",
            "group_initialization_wall_seconds",
        )
        first_initialization = initialization_records[0]
        if (
            len(initialization_records) != len(set_records)
            or any(
                record.get("execution_status") != "failed"
                or record.get("execution_failure_scope")
                != "entire_set_initialization"
                or record.get("wall_seconds") != 0.0
                for record in set_records
            )
            or any(field not in first_initialization for field in required_failure_fields)
            or any(
                any(
                    record.get(field) != first_initialization.get(field)
                    for field in required_failure_fields
                )
                for record in set_records
            )
        ):
            raise ValueError(
                f"{set_name}: set-initialization failure must cover every "
                "planned frame with one identical failure record"
            )
        failed_set_count += 1
    return {
        "set_count_with_initialization_failure": failed_set_count,
        "successful_frame_in_initialization_failed_set_count": 0,
        "policy": (
            "one initialization failure covers every planned frame in its set"
        ),
    }


def _verify_sequential_reference_history(
    records: list[Mapping[str, Any]],
    settings_by_set: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Reject any result that continued after a sequential-reference break."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("set_name"))].append(record)
    sequential_set_count = 0
    broken_set_count = 0
    skipped_frame_count = 0
    for set_name, set_records in grouped.items():
        settings = settings_by_set.get(set_name)
        if not isinstance(settings, Mapping) or settings.get(
            "reference_policy"
        ) != "sequential":
            continue
        sequential_set_count += 1
        ordered = sorted(set_records, key=lambda item: int(item["frame_ordinal"]))
        if all(
            record.get("execution_failure_scope") == "entire_set_initialization"
            for record in ordered
        ):
            broken_set_count += 1
            continue

        first_failure: Mapping[str, Any] | None = None
        for record in ordered:
            status = record.get("execution_status")
            if status not in {"success", "failed"}:
                raise ValueError(
                    f"{set_name}: sequential frame has an unknown execution status"
                )
            if first_failure is None:
                if status == "success":
                    if record.get("reference_history_status") != "advanced_as_planned":
                        raise ValueError(
                            f"{set_name}: successful sequential frame lacks its "
                            "reference-history confirmation"
                        )
                    continue
                first_failure = record
                broken_set_count += 1
                if (
                    record.get("execution_failure_scope") != "single_frame"
                    or record.get("execution_failure_stage")
                    != "process_frame_or_output_capture"
                    or record.get("reference_history_status")
                    != "broken_by_frame_execution_failure"
                ):
                    raise ValueError(
                        f"{set_name}: first sequential frame execution failure "
                        "does not record the reference-history break"
                    )
                continue

            if status == "success":
                raise ValueError(
                    f"{set_name}: successful frame appears after the first "
                    "sequential-reference failure"
                )
            if (
                record.get("execution_failure_scope")
                != "remaining_set_after_sequential_reference_failure"
                or record.get("execution_failure_stage")
                != "sequential_reference_history_broken_before_execution"
                or record.get("reference_history_status")
                != "not_executed_after_prior_sequential_failure"
                or record.get("reference_history_break_frame_plan_id")
                != first_failure.get("frame_plan_id")
                or record.get("reference_history_break_job_index")
                != first_failure.get("job_index")
            ):
                raise ValueError(
                    f"{set_name}: frame after a sequential-reference failure "
                    "is not recorded as an explicit non-execution"
                )
            skipped_frame_count += 1
    return {
        "sequential_set_count": sequential_set_count,
        "set_count_with_reference_history_break": broken_set_count,
        "not_executed_after_reference_history_break_count": skipped_frame_count,
        "successful_frame_after_reference_history_break_count": 0,
        "policy": "no frame is executed after a sequential-reference failure",
    }


def _verify_all_raw_files(
    run_dir: Path,
    records: list[Mapping[str, Any]],
    *,
    campaign_plan_sha256: str,
    supports: Mapping[str, Mapping[str, Any]],
    frame_plans: Mapping[int, Mapping[str, Any]],
    settings_by_set: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify every recorded raw archive before any scientific score is run.

    Runs without post-write SHA-256 digests are rejected. Computing and
    appending hashes later would prove only the
    files' current state, not that the scorer received the archives originally
    produced by the captured run.
    """

    root = run_dir.resolve()
    errors: list[str] = []
    seen_paths: set[str] = set()
    verified_count = 0
    for record in records:
        label = (
            f"{record.get('set_name', '?')}/frame-{record.get('frame_ordinal', '?')}"
        )
        if record.get("schema") != FRAME_SCHEMA:
            errors.append(f"{label}: legacy or unknown frame schema is not accepted")
            continue
        if record.get("campaign_plan_sha256") != campaign_plan_sha256:
            errors.append(f"{label}: frame refers to a different campaign plan")
            continue
        try:
            frame_plan = frame_plans[int(record["job_index"])]
            support = supports[str(frame_plan["support_id"])]
        except (KeyError, TypeError, ValueError):
            errors.append(f"{label}: frame is absent from the frozen campaign plan")
            continue
        for key in ("job_index", "set_name", "frame_ordinal", "member_path"):
            if record.get(key) != frame_plan.get(key):
                errors.append(f"{label}: frame {key} differs from campaign plan")
        if record.get("frame_plan_id") != frame_plan.get("frame_plan_id"):
            errors.append(f"{label}: frame plan identifier differs")
        if record.get("planned_reference_source_frame_plan_id") != frame_plan.get(
            "planned_reference_source_frame_plan_id"
        ):
            errors.append(f"{label}: frame planned reference source differs")
        official_entry = frame_plan.get("official_entry")
        if not isinstance(official_entry, dict):
            errors.append(f"{label}: frame plan lacks its frozen official entry")
        else:
            for key, expected_value in official_entry.items():
                # reference_policy is a setting assigned by this validation
                # suite, not part of the image identity.  The actual fixed or
                # sequential choice is checked against settings_by_set below.
                if key == "reference_policy":
                    continue
                if record.get(key) != expected_value:
                    errors.append(f"{label}: frame official field {key} differs from campaign plan")
        set_name = str(frame_plan.get("support_id"))
        expected_settings = settings_by_set.get(set_name)
        if not isinstance(expected_settings, Mapping):
            errors.append(f"{label}: frame set lacks frozen analysis settings")
        else:
            if record.get("analysis_settings") != expected_settings:
                errors.append(f"{label}: frame analysis settings differ from campaign plan")
            if record.get("reference_policy") != expected_settings.get(
                "reference_policy"
            ):
                errors.append(
                    f"{label}: frame reference policy differs from campaign plan"
                )
        if record.get("planned_grid_contract") != support:
            errors.append(f"{label}: frame support differs from campaign plan")
        if record.get("expected_raw_npz") != frame_plan.get("raw_npz"):
            errors.append(f"{label}: expected raw path differs from campaign plan")
        if record.get("expected_profile_json") != frame_plan.get("profile_json"):
            errors.append(f"{label}: expected profile path differs from campaign plan")
        if record.get("frame_record_json") != frame_plan.get("frame_record_json"):
            errors.append(f"{label}: frame record path differs from campaign plan")
        frame_record_path = (root / str(frame_plan["frame_record_json"])).resolve()
        try:
            frame_record_path.relative_to(root)
        except ValueError:
            errors.append(f"{label}: frame record path escapes the run directory")
        else:
            if not frame_record_path.is_file():
                errors.append(f"{label}: write-once frame record is missing")
            else:
                try:
                    stored_frame = json.loads(frame_record_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{label}: frame record cannot be read: {exc}")
                else:
                    if stored_frame != record:
                        errors.append(f"{label}: frame record differs from execution index")
        relative = record.get("raw_npz")
        expected = record.get("raw_npz_sha256")
        if record.get("execution_status") != "success":
            if relative is not None or expected is not None:
                errors.append(f"{label}: failed execution must not claim a raw archive")
            continue
        identity = record.get("image_identity")
        official_entry = frame_plan["official_entry"]
        if (
            not isinstance(identity, dict)
            or identity.get("matches_catalog") is not True
            or identity.get("observed_pixel_sha256")
            != frame_plan.get("expected_pixel_sha256")
            or list(identity.get("observed_shape", []))
            != list(official_entry.get("expected_shape", []))
            or identity.get("observed_dtype") != official_entry.get("expected_dtype")
            or list(identity.get("analysis_shape", []))
            != list(support.get("image_shape", []))
            or identity.get("archive_relative_path")
            != official_entry.get("archive_relative_path")
            or identity.get("archive_sha256") != official_entry.get("archive_sha256")
            or identity.get("member_path") != official_entry.get("member_path")
        ):
            errors.append(
                f"{label}: successful frame input identity differs from campaign plan"
            )
            continue
        if not isinstance(relative, str) or not relative:
            errors.append(f"{label}: successful execution has no raw_npz path")
            continue
        if relative.replace("\\", "/") != str(frame_plan["raw_npz"]):
            errors.append(f"{label}: raw_npz path differs from campaign plan")
            continue
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            errors.append(f"{label}: raw_npz_sha256 is missing or malformed")
            continue
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            errors.append(f"{label}: raw_npz escapes the write-once run directory")
            continue
        canonical = str(path).casefold()
        if canonical in seen_paths:
            errors.append(f"{label}: raw_npz path is duplicated")
            continue
        seen_paths.add(canonical)
        if not path.is_file():
            errors.append(f"{label}: raw_npz file is missing")
            continue
        observed = core.sha256_file(path)
        if observed != expected:
            errors.append(
                f"{label}: raw_npz SHA-256 mismatch "
                f"(expected={expected}, observed={observed})"
            )
            continue
        verified_count += 1
    if errors:
        preview = "; ".join(errors[:8])
        if len(errors) > 8:
            preview += f"; ... and {len(errors) - 8} more"
        raise ValueError(
            "raw integrity verification failed before scoring; no score was produced: "
            + preview
        )
    return {
        "algorithm": "SHA-256",
        "verification_timing": "all recorded raw files verified before scoring",
        "successful_execution_count": sum(
            record.get("execution_status") == "success" for record in records
        ),
        "verified_raw_file_count": verified_count,
        "missing_or_mismatched_count": 0,
        "legacy_unrecorded_hashes_are_accepted": False,
    }


def _coverage_accounting(
    nominal_requested_count: int,
    product_count: int,
    finite_count: int,
) -> dict[str, Any]:
    """Recompute requested-grid and product-grid coverage from integer counts."""

    nominal = int(nominal_requested_count)
    product = int(product_count)
    finite = int(finite_count)
    if not 0 <= finite <= product <= nominal:
        raise ValueError(
            "coverage counts must satisfy 0 <= finite <= product <= nominal"
        )
    preexcluded = nominal - product
    product_invalid = product - finite
    unavailable = preexcluded + product_invalid
    return {
        "nominal_requested_subset_point_count": nominal,
        "product_subset_point_count": product,
        "image_edge_preexcluded_subset_point_count": preexcluded,
        "product_invalid_subset_point_count": product_invalid,
        "finite_subset_point_count": finite,
        "unavailable_subset_point_count": unavailable,
        "requested_range_finite_density": (
            float(finite / nominal) if nominal else None
        ),
        "geometric_retention_ratio": (
            float(product / nominal) if nominal else None
        ),
        "product_grid_success_ratio": (
            float(finite / product) if product else None
        ),
        "ratio_direction": "larger_is_better",
    }


def _validated_frame_coverage(
    execution: Mapping[str, Any],
    raw: Mapping[str, np.ndarray] | None,
    frozen_support: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify stored coverage and raw shape against the product denominator."""

    if execution.get("planned_grid_contract") != frozen_support:
        raise ValueError("frame support differs from the frozen campaign plan")
    nominal = int(frozen_support["nominal_requested_subset_point_count"])
    product = int(frozen_support["product_subset_point_count"])
    if execution.get("execution_status") == "success":
        if raw is None:
            raise ValueError("successful execution has no raw product fields")
        expected_shape = tuple(
            int(value) for value in frozen_support["product_grid_shape"]
        )
        if tuple(raw["u"].shape) != expected_shape or tuple(raw["v"].shape) != expected_shape:
            raise ValueError(
                "raw u/v shape disagrees with the recorded product grid: "
                f"expected={expected_shape}, u={raw['u'].shape}, v={raw['v'].shape}"
            )
        if int(raw["u"].size) != product:
            raise ValueError(
                "raw point count disagrees with product_subset_point_count: "
                f"expected={product}, observed={raw['u'].size}"
            )
        if tuple(raw["ref_x"].shape) != expected_shape or tuple(
            raw["ref_y"].shape
        ) != expected_shape:
            raise ValueError("raw reference coordinate shape differs from product support")
        coordinate_hash = core.coordinate_sha256(raw["ref_x"], raw["ref_y"])
        expected_coordinate_hash = frozen_support["product_grid"][
            "reference_coordinate_sha256"
        ]
        if coordinate_hash != expected_coordinate_hash:
            raise ValueError("raw reference coordinate hash differs from campaign plan")
        if execution.get("product_reference_coordinate_sha256") != coordinate_hash:
            raise ValueError("frame reference coordinate hash differs from raw arrays")
        finite = int(
            (
                np.isfinite(np.asarray(raw["u"], dtype=float))
                & np.isfinite(np.asarray(raw["v"], dtype=float))
            ).sum()
        )
    else:
        if raw is not None:
            raise ValueError("failed execution unexpectedly has raw product fields")
        finite = 0

    expected = _coverage_accounting(nominal, product, finite)
    for key in (
        "nominal_requested_subset_point_count",
        "product_subset_point_count",
        "image_edge_preexcluded_subset_point_count",
        "product_invalid_subset_point_count",
        "finite_subset_point_count",
        "unavailable_subset_point_count",
    ):
        if int(execution[key]) != int(expected[key]):
            raise ValueError(
                f"recorded {key} disagrees with raw/product geometry: "
                f"expected={expected[key]}, recorded={execution[key]}"
            )
    for key in (
        "requested_range_finite_density",
        "geometric_retention_ratio",
        "product_grid_success_ratio",
    ):
        observed = execution.get(key)
        calculated = expected[key]
        if observed is None or calculated is None:
            if observed is not None or calculated is not None:
                raise ValueError(f"recorded {key} has the wrong zero-denominator value")
        elif not math.isclose(
            float(observed), float(calculated), rel_tol=0.0, abs_tol=1e-15
        ):
            raise ValueError(
                f"recorded {key} disagrees with counts: "
                f"expected={calculated}, recorded={observed}"
            )
    if int(execution["planned_subset_point_count"]) != nominal:
        raise ValueError("planned_subset_point_count must alias the nominal request")
    if int(execution["valid_subset_point_count"]) != finite:
        raise ValueError("valid_subset_point_count must alias finite points")
    if int(execution["failed_subset_point_count"]) != expected[
        "unavailable_subset_point_count"
    ]:
        raise ValueError("failed_subset_point_count must alias all unavailable points")
    return expected


def _aggregate_coverage(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    nominal = sum(
        int(record["nominal_requested_subset_point_count"]) for record in records
    )
    product = sum(int(record["product_subset_point_count"]) for record in records)
    finite = sum(int(record["finite_subset_point_count"]) for record in records)
    aggregate = _coverage_accounting(nominal, product, finite)
    for key in (
        "image_edge_preexcluded_subset_point_count",
        "product_invalid_subset_point_count",
        "unavailable_subset_point_count",
    ):
        observed = sum(int(record[key]) for record in records)
        if observed != int(aggregate[key]):
            raise ValueError(
                f"aggregate {key} disagrees with frame scores: "
                f"expected={aggregate[key]}, observed={observed}"
            )
    return aggregate


def _validate_execution_index_aggregates(
    execution_index: Mapping[str, Any],
    records: list[Mapping[str, Any]],
    comparisons: list[Mapping[str, Any]],
    all_coverage: Mapping[str, Any],
    comparison_coverage: Mapping[str, Any],
) -> None:
    """Reject execution-index aggregates inconsistent with validated frame records."""

    def assert_coverage(
        observed: Mapping[str, Any],
        expected: Mapping[str, Any],
        label: str,
    ) -> None:
        for key, expected_value in expected.items():
            observed_value = observed.get(key)
            if isinstance(expected_value, float):
                if not isinstance(observed_value, (int, float)) or not math.isclose(
                    float(observed_value), expected_value, rel_tol=0.0, abs_tol=1e-15
                ):
                    raise ValueError(f"execution index {label} {key} is inconsistent")
            elif observed_value != expected_value:
                raise ValueError(f"execution index {label} {key} is inconsistent")

    assert_coverage(execution_index, all_coverage, "coverage")
    recorded_comparison = execution_index.get("comparison_coverage")
    if not isinstance(recorded_comparison, dict):
        raise ValueError("execution index comparison coverage is missing")
    assert_coverage(recorded_comparison, comparison_coverage, "comparison coverage")

    success = sum(record.get("execution_status") == "success" for record in records)
    comparison_success = sum(
        record.get("execution_status") == "success" for record in comparisons
    )
    expected_counts = {
        "planned_job_count": len(records),
        "success_job_count": success,
        "failure_job_count": len(records) - success,
        "planned_comparison_count": len(comparisons),
        "success_comparison_count": comparison_success,
        "failure_comparison_count": len(comparisons) - comparison_success,
        "planned_subset_point_count": all_coverage[
            "nominal_requested_subset_point_count"
        ],
        "valid_subset_point_count": all_coverage["finite_subset_point_count"],
        "failed_subset_point_count": all_coverage["unavailable_subset_point_count"],
        "planned_comparison_subset_point_count": comparison_coverage[
            "nominal_requested_subset_point_count"
        ],
        "valid_comparison_subset_point_count": comparison_coverage[
            "finite_subset_point_count"
        ],
        "failed_comparison_subset_point_count": comparison_coverage[
            "unavailable_subset_point_count"
        ],
    }
    for key, expected_value in expected_counts.items():
        if execution_index.get(key) != expected_value:
            raise ValueError(f"execution index {key} is inconsistent")


def _unscored_reason(record: Mapping[str, Any]) -> str | None:
    if record.get("execution_status") != "success":
        return "Product DIC execution failed; the frame remains in the planned denominator."
    role = str(record.get("scientific_role", ""))
    if role == "reference_self_check":
        return "Reference TIFF was processed as a zero-motion self-check, not as one of the 232 comparisons."
    if role == "undocumented_mixed_step_diagnostic":
        return (
            "The official overview documents five Sample3b step magnitudes but does not define the mixed "
            "'Half01 02' truth field; it is executed and saved without a numerical truth value."
        )
    if role == "truth_unavailable_profile_diagnostic":
        return (
            "The official package supplies no per-point numerical truth for this frame; full displacement/strain "
            "profiles and validity diagnostics are retained without an accuracy pass."
        )
    if role == "truth_unavailable_completion_continuity_diagnostic":
        return (
            "This experimental/diagnostic sequence has no official per-point truth; completion, valid fraction, "
            "spatial continuity, and frame-to-frame continuity are reported only."
        )
    return None


def _temporal_diagnostics(
    previous: Mapping[str, np.ndarray] | None,
    current: Mapping[str, np.ndarray] | None,
) -> dict[str, Any] | None:
    if previous is None or current is None:
        return None
    if previous["u"].shape != current["u"].shape:
        return {"available": False, "reason": "grid shape changed between frames"}
    du = np.asarray(current["u"], float) - np.asarray(previous["u"], float)
    dv = np.asarray(current["v"], float) - np.asarray(previous["v"], float)
    valid = np.isfinite(du) & np.isfinite(dv)
    planned_n = int(du.size)
    increments = np.hypot(du[valid], dv[valid])
    valid_count = int(valid.sum())
    product_success = float(valid.mean()) if planned_n else None
    return {
        "available": bool(valid.any()),
        "denominator_scope": "product grid shared by both adjacent frames",
        "product_grid_point_count": planned_n,
        "finite_increment_point_count": valid_count,
        "product_grid_success_ratio": product_success,
        "ratio_direction": "larger_is_better",
        # Compatibility aliases for the product grid.
        "planned_point_count": planned_n,
        "valid_point_count": valid_count,
        "failed_point_count": planned_n - valid_count,
        "valid_fraction": product_success,
        "median_vector_increment_px": float(np.median(increments)) if increments.size else None,
        "p95_vector_increment_px": float(np.percentile(increments, 95)) if increments.size else None,
        "median_u_increment_px": float(np.median(du[valid])) if valid.any() else None,
        "median_v_increment_px": float(np.median(dv[valid])) if valid.any() else None,
    }


def _set_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    success = [record for record in records if record["execution_status"] == "success"]
    comparisons = [record for record in records if not record["is_reference_image"]]
    quantitative = [record for record in records if record.get("quantitatively_scored")]
    quantitative_scored = [
        record
        for record in quantitative
        if record.get("scoring_status") == "success" and record.get("score") is not None
    ]
    coverage = _aggregate_coverage(records)
    requested_densities = [
        float(record["requested_range_finite_density"])
        for record in records
        if record.get("requested_range_finite_density") is not None
    ]
    geometric_retentions = [
        float(record["geometric_retention_ratio"])
        for record in records
        if record.get("geometric_retention_ratio") is not None
    ]
    product_successes = [
        float(record["product_grid_success_ratio"])
        for record in records
        if record.get("product_grid_success_ratio") is not None
    ]
    return {
        "set_name": records[0]["set_name"],
        "set_kind": records[0]["set_kind"],
        "reference_policy": records[0]["reference_policy"],
        "planned_tiff_count": len(records),
        "success_tiff_count": len(success),
        "failed_tiff_count": len(records) - len(success),
        "planned_comparison_count": len(comparisons),
        "success_comparison_count": sum(r["execution_status"] == "success" for r in comparisons),
        "failed_comparison_count": sum(r["execution_status"] != "success" for r in comparisons),
        "quantitative_condition_count": len(quantitative),
        "successfully_scored_quantitative_condition_count": len(quantitative_scored),
        "failed_quantitative_condition_count": len(quantitative) - len(quantitative_scored),
        **coverage,
        "minimum_frame_requested_range_finite_density": (
            min(requested_densities) if requested_densities else None
        ),
        "median_frame_requested_range_finite_density": (
            float(np.median(requested_densities))
            if requested_densities
            else None
        ),
        "minimum_frame_geometric_retention_ratio": (
            min(geometric_retentions) if geometric_retentions else None
        ),
        "minimum_frame_product_grid_success_ratio": (
            min(product_successes) if product_successes else None
        ),
        # Compatibility aliases use the nominal requested grid denominator.
        "planned_subset_point_count": coverage[
            "nominal_requested_subset_point_count"
        ],
        "valid_subset_point_count": coverage["finite_subset_point_count"],
        "failed_subset_point_count": coverage[
            "unavailable_subset_point_count"
        ],
        "minimum_frame_valid_fraction": (
            min(requested_densities) if requested_densities else None
        ),
        "median_frame_valid_fraction": (
            float(np.median(requested_densities))
            if requested_densities
            else None
        ),
        "all_planned_tiffs_executed_successfully": len(success) == len(records),
    }


def _attach_participant_band_if_applicable(
    record: dict[str, Any],
    scoring_metadata: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> None:
    """Attach published ranges only for their matching 5-pixel condition."""

    band = core.participant_band_for(scoring_metadata, protocol)
    if band is None:
        return
    set_name = str(scoring_metadata["set_name"])
    observed_step = int(record["analysis_settings"]["step_size"])
    comparison = {
        "required_step_size_px": 5,
        "observed_step_size_px": observed_step,
        "required_official_condition": (
            "Sample14 L5" if set_name == "sample14" else "Sample15 K250"
        ),
    }
    if observed_step == 5:
        comparison.update(
            status="applicable_descriptive_context_only",
            pass_fail=False,
        )
        record["published_participant_descriptive_band"] = band
        record["published_band_is_pass_fail"] = False
    else:
        comparison.update(
            status="comparison_not_applicable",
            reason=(
                "published participant ranges are shown only for the official 5-pixel "
                "output grid and the named L5/K250 condition"
            ),
        )
    record["published_participant_comparison"] = comparison


def score_run_directory(
    run_dir: Path,
    output_name: str = "score_summary.json",
    *,
    asset_root: Path | None = None,
    _runner_pre_final: bool = False,
) -> Path:
    run_dir = Path(run_dir).resolve()
    start_manifest = core.load_json(run_dir / "run_manifest_start.json")
    if start_manifest.get("schema") != RUN_SCHEMA:
        raise ValueError(
            "legacy or unknown Challenge 1 run schema cannot be rescored as current evidence"
        )
    completion_manifest_verification = _verify_completion_manifest(
        run_dir,
        start_manifest,
        runner_pre_final=_runner_pre_final,
    )
    execution_index = core.load_json(run_dir / "execution_index.json")
    if execution_index.get("schema") != EXECUTION_INDEX_SCHEMA:
        raise ValueError(
            "legacy or unknown Challenge 1 execution index cannot be mixed with a current plan"
        )
    if start_manifest.get("campaign_plan_schema") != PLAN_SCHEMA or execution_index.get(
        "campaign_plan_schema"
    ) != PLAN_SCHEMA:
        raise ValueError("Challenge 1 campaign plan schema differs across run artifacts")
    if start_manifest.get("campaign_plan") != "challenge1_plan.json" or execution_index.get(
        "campaign_plan"
    ) != "challenge1_plan.json":
        raise ValueError("Challenge 1 campaign plan path differs from the current contract")
    plan_path = run_dir / "challenge1_plan.json"
    plan = core.load_json(plan_path)
    campaign_plan_sha256 = core.sha256_file(plan_path)
    if start_manifest.get("campaign_plan_sha256") != campaign_plan_sha256 or execution_index.get(
        "campaign_plan_sha256"
    ) != campaign_plan_sha256:
        raise ValueError("Challenge 1 campaign plan hash differs across run artifacts")
    if plan.get("run_id") != start_manifest.get("run_id") or plan.get(
        "run_id"
    ) != execution_index.get("run_id"):
        raise ValueError("Challenge 1 campaign run identifiers differ")
    if plan.get("evidence_stage") != start_manifest.get("evidence_stage"):
        raise ValueError("Challenge 1 campaign evidence stages differ")
    supports, frame_plans, settings_by_set = _validate_campaign_plan(plan)
    _require_start_settings_match_plan(start_manifest, settings_by_set)
    records = execution_index.get("records")
    if not isinstance(records, list):
        raise ValueError("Challenge 1 execution records are missing")
    record_indices = [int(record["job_index"]) for record in records]
    if len(record_indices) != len(set(record_indices)) or set(record_indices) != set(
        frame_plans
    ):
        raise ValueError("Challenge 1 execution index does not contain every planned frame once")
    set_initialization_failures = _verify_set_initialization_failure_contract(
        records
    )
    sequential_reference_history = _verify_sequential_reference_history(
        records,
        settings_by_set,
    )
    raw_integrity = _verify_all_raw_files(
        run_dir,
        records,
        campaign_plan_sha256=campaign_plan_sha256,
        supports=supports,
        frame_plans=frame_plans,
        settings_by_set=settings_by_set,
    )
    input_contract = start_manifest.get("input_contract")
    if not isinstance(input_contract, dict):
        raise ValueError("Challenge 1 run lacks its frozen input contract")
    observed_catalog_sha256 = core.sha256_file(core.CATALOG_PATH)
    if input_contract.get("source_catalog_sha256") != observed_catalog_sha256:
        raise ValueError("current source catalog differs from the captured run")
    if input_contract.get("protocol_sha256") != core.sha256_file(core.PROTOCOL_PATH):
        raise ValueError("current Challenge 1 protocol differs from the captured run")
    if asset_root is None:
        recorded_root = start_manifest.get("asset_root") or input_contract.get("asset_root")
        scoring_asset_root = (
            Path(str(recorded_root)) if recorded_root else core.OFFICIAL_ROOT
        ).resolve()
    else:
        scoring_asset_root = Path(asset_root).resolve()
    catalog = core.load_source_catalog(core.CATALOG_PATH)
    truths, truth_asset_identity = core.load_official_truth_with_identity(
        scoring_asset_root, catalog
    )
    if input_contract.get("truth_assets") != truth_asset_identity:
        raise ValueError("current official truth assets differ from the captured run")
    protocol = core.load_json(core.PROTOCOL_PATH)

    frame_scores: list[dict[str, Any]] = []
    previous_raw_by_set: dict[str, dict[str, np.ndarray]] = {}
    l5_raw: dict[str, np.ndarray] | None = None
    l5_step_size: int | None = None
    for execution in records:
        scoring_metadata = core.corrected_scoring_metadata(execution, truths)
        record = dict(scoring_metadata)
        original_truth_metadata = {
            key: value
            for key, value in execution.items()
            if key.startswith("truth_")
            or key in {"scientific_role", "quantitatively_scored", "paper_primary_case"}
        }
        corrected_truth_metadata = {
            key: value
            for key, value in scoring_metadata.items()
            if key.startswith("truth_")
            or key in {"scientific_role", "quantitatively_scored", "paper_primary_case"}
        }
        if original_truth_metadata != corrected_truth_metadata:
            record["immutable_execution_truth_metadata"] = original_truth_metadata
            record["truth_metadata_corrected_during_rescore"] = True
        raw: dict[str, np.ndarray] | None = None
        if execution.get("execution_status") == "success" and execution.get("raw_npz"):
            raw = _load_raw(run_dir / str(execution["raw_npz"]))
        # This checks consistency, not accuracy.  The raw array must match the
        # frozen product grid, while failed and coverage counts keep using
        # the nominal user request.
        frame_plan = frame_plans[int(execution["job_index"])]
        frozen_support = supports[str(frame_plan["support_id"])]
        coverage = _validated_frame_coverage(execution, raw, frozen_support)
        record.update(coverage)
        set_name = str(execution["set_name"])
        record["temporal_diagnostics"] = _temporal_diagnostics(
            previous_raw_by_set.get(set_name), raw
        )
        # A failed frame breaks adjacency; do not compare across the gap.
        previous_raw_by_set[set_name] = raw
        try:
            subset_size = int(execution["analysis_settings"]["subset_size"])
            scored = core.score_frame(raw, scoring_metadata, truths, subset_size)
            record.update(scored)
            if record.get("diagnostics") is not None:
                diagnostics = dict(record["diagnostics"])
                if int(diagnostics["planned_point_count"]) != int(
                    coverage["product_subset_point_count"]
                ):
                    raise ValueError(
                        "core diagnostics denominator disagrees with the product grid"
                    )
                if int(diagnostics["valid_point_count"]) != int(
                    coverage["finite_subset_point_count"]
                ):
                    raise ValueError(
                        "core diagnostics finite count disagrees with raw coverage"
                    )
                diagnostics.update(
                    denominator_scope="product grid returned by DICEngine",
                    product_grid_point_count=coverage[
                        "product_subset_point_count"
                    ],
                    finite_subset_point_count=coverage[
                        "finite_subset_point_count"
                    ],
                    product_invalid_subset_point_count=coverage[
                        "product_invalid_subset_point_count"
                    ],
                    product_grid_success_ratio=coverage[
                        "product_grid_success_ratio"
                    ],
                    ratio_direction="larger_is_better",
                    legacy_aliases={
                        "planned_point_count": "product_grid_point_count",
                        "valid_point_count": "finite_subset_point_count",
                        "failed_point_count": (
                            "product_invalid_subset_point_count"
                        ),
                        "valid_fraction": "product_grid_success_ratio",
                    },
                )
                record["diagnostics"] = diagnostics
            if record.get("score") is not None and set_name in {
                "sample14",
                "sample15",
            }:
                fixed_key = (
                    "sample14_official_region_point_count"
                    if set_name == "sample14"
                    else "sample15_official_region_point_count"
                )
                fixed_count = int(
                    plan["official_fixed_scoring_denominators"][fixed_key]
                )
                observed_count = int(record["score"]["official_planned_point_count"])
                if observed_count != fixed_count:
                    raise ValueError(
                        f"{set_name} product coordinates do not cover the fixed official "
                        f"denominator: expected={fixed_count}, observed={observed_count}"
                    )
            if raw is None:
                record["scoring_status"] = "not_computed_execution_failure"
                record["accuracy_condition_status"] = (
                    "failed_execution_rmse_not_computed"
                    if record.get("quantitatively_scored")
                    else "failed_execution_diagnostic_not_computed"
                )
            elif record.get("quantitatively_scored"):
                record["scoring_status"] = "success"
                record["accuracy_condition_status"] = "computed"
            else:
                record["scoring_status"] = "success"
                record["accuracy_condition_status"] = "not_applicable_no_numerical_truth"
            record["unscored_reason"] = _unscored_reason(record)
        except Exception as exc:
            record.update(
                scoring_status="failed",
                accuracy_condition_status="failed_scoring_rmse_not_computed",
                diagnostics=None,
                score=None,
                scoring_error={
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
                unscored_reason="Scoring failed; the executed frame remains in all denominators.",
            )
        _attach_participant_band_if_applicable(record, scoring_metadata, protocol)
        if (
            raw is not None
            and set_name == "sample14"
            and str(scoring_metadata.get("truth_level")) == "L5"
        ):
            l5_raw = raw
            l5_step_size = int(execution["analysis_settings"]["step_size"])
        # Do not duplicate full traceback/local path content from execution
        # records in the scientific score file.
        record.pop("traceback", None)
        record.pop("reference_identity", None)
        frame_scores.append(record)

    sample14_resolution: dict[str, Any] | None = None
    if l5_raw is not None and l5_step_size == 5:
        try:
            sample14_resolution = core.sample14_spatial_resolution(
                l5_raw, truths["sample14_matlab_l5"]
            )
            sample14_resolution["published_participant_descriptive_band"] = dict(
                protocol["published_participant_bands"]["sample14_l5"]
            )
            sample14_resolution["published_band_is_pass_fail"] = False
        except Exception as exc:
            sample14_resolution = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
    elif l5_raw is not None:
        sample14_resolution = {
            "status": "comparison_not_applicable",
            "required_step_size_px": 5,
            "observed_step_size_px": l5_step_size,
            "reason": (
                "Sample14 spatial-resolution and participant comparisons require the official "
                "5-pixel output grid; no participant range is displayed for this run"
            ),
        }

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in frame_scores:
        grouped[str(record["set_name"])].append(record)
    set_summaries = [_set_summary(grouped[name]) for name in sorted(grouped)]
    planned = len(frame_scores)
    success = sum(record["execution_status"] == "success" for record in frame_scores)
    comparisons = [record for record in frame_scores if not record["is_reference_image"]]
    quantitative = [record for record in frame_scores if record.get("quantitatively_scored")]
    scoring_failures = [record for record in frame_scores if record.get("scoring_status") == "failed"]
    failed_accuracy_conditions = [
        {
            "set_name": record["set_name"],
            "frame_ordinal": record["frame_ordinal"],
            "member_path": record["member_path"],
            "accuracy_condition_status": record.get("accuracy_condition_status"),
            "execution_failure_stage": record.get("execution_failure_stage"),
            "error_type": record.get("error_type"),
            "error_message": record.get("error_message"),
            "nominal_requested_subset_point_count": record[
                "nominal_requested_subset_point_count"
            ],
            "product_subset_point_count": record["product_subset_point_count"],
            "image_edge_preexcluded_subset_point_count": record[
                "image_edge_preexcluded_subset_point_count"
            ],
            "product_invalid_subset_point_count": record[
                "product_invalid_subset_point_count"
            ],
            "finite_subset_point_count": record["finite_subset_point_count"],
            "unavailable_subset_point_count": record[
                "unavailable_subset_point_count"
            ],
            "requested_range_finite_density": record[
                "requested_range_finite_density"
            ],
            "geometric_retention_ratio": record["geometric_retention_ratio"],
            "product_grid_success_ratio": record["product_grid_success_ratio"],
            "planned_subset_point_count": record["planned_subset_point_count"],
            "valid_subset_point_count": record["valid_subset_point_count"],
            "failed_subset_point_count": record["failed_subset_point_count"],
            "rmse": None,
        }
        for record in quantitative
        if record.get("accuracy_condition_status")
        in {"failed_execution_rmse_not_computed", "failed_scoring_rmse_not_computed"}
    ]
    all_coverage = _aggregate_coverage(frame_scores)
    comparison_coverage = _aggregate_coverage(comparisons)
    _validate_execution_index_aggregates(
        execution_index,
        frame_scores,
        comparisons,
        all_coverage,
        comparison_coverage,
    )
    output = {
        "schema": SCORE_SCHEMA,
        "run_id": start_manifest["run_id"],
        "campaign_plan_sha256": campaign_plan_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        # Preserve the raw run's declared evidence class.  Rescoring an old
        # development run must never promote it to publication-final evidence.
        "evidence_stage": start_manifest.get("evidence_stage", "development_pilot"),
        "challenge": "1.0",
        "profile": start_manifest["profile"],
        # Keep the historical key for readers of schema version 1 while also
        # exposing the actual per-set contract used by condition-fit runs.
        "settings": start_manifest["settings_common"],
        "settings_common": start_manifest["settings_common"],
        "settings_by_set": start_manifest.get("settings_by_set", {}),
        "scoring_provenance": {
            "score_schema": SCORE_SCHEMA,
            "campaign_plan_schema": PLAN_SCHEMA,
            "campaign_plan_sha256": campaign_plan_sha256,
            "legacy_raw_is_accepted_as_current_evidence": False,
            "source_run_manifest_sha256": core.sha256_file(run_dir / "run_manifest_start.json"),
            "completion_manifest_verification": completion_manifest_verification,
            "source_execution_index_sha256": core.sha256_file(run_dir / "execution_index.json"),
            "challenge1_core_sha256": core.sha256_file(core.HERE / "challenge1_core.py"),
            "score_challenge1_sha256": core.sha256_file(Path(__file__).resolve()),
            "protocol_sha256": core.sha256_file(core.PROTOCOL_PATH),
            "source_catalog_sha256": observed_catalog_sha256,
            "asset_root_at_scoring": str(scoring_asset_root),
            "truth_asset_identity": truth_asset_identity,
            "raw_files_are_immutable_and_not_rewritten": True,
            "raw_integrity_verification": raw_integrity,
            "sequential_reference_history_verification": (
                sequential_reference_history
            ),
            "set_initialization_failure_verification": (
                set_initialization_failures
            ),
        },
        "metric_definitions": {
            "nominal_requested_subset_point_count": (
                "subset centers requested by ROI, effective subset size, and step only; "
                "this is the user-request and failure denominator"
            ),
            "product_subset_point_count": (
                "subset centers actually generated by the measured backend support; "
                "raw product array shapes and point counts must match this denominator"
            ),
            "image_edge_preexcluded_subset_point_count": (
                "nominal requested count minus measured product-grid count before target "
                "analysis; zero under a full-grid edge-NaN backend; smaller is better"
            ),
            "product_invalid_subset_point_count": (
                "product-grid centers where returned u or v is not finite; smaller is better"
            ),
            "unavailable_subset_point_count": (
                "preanalysis product-support deficit plus product-grid invalid centers; a failed frame "
                "has every nominal requested center unavailable; smaller is better"
            ),
            "requested_range_finite_density": (
                "finite u and v centers divided by nominal requested centers; larger is better"
            ),
            "geometric_retention_ratio": (
                "product-grid centers divided by nominal requested centers; larger is better"
            ),
            "product_grid_success_ratio": (
                "finite u and v centers divided by product-grid centers; larger is better"
            ),
            "valid_fraction": (
                "legacy name inside per-frame diagnostics for product_grid_success_ratio; "
                "the denominator is the product grid; larger is better"
            ),
            "mean_bias": "mean measured-minus-truth error over finite points; absolute value closer to zero is better",
            "standard_deviation": "population standard deviation over finite errors; smaller is better",
            "rmse_valid_points": "root-mean-square error over finite points only; smaller is better",
            "rmse_official_planned_denominator": (
                "RMSE = sqrt(sum of finite squared errors / planned point count in the scoring region), "
                "following the denominator convention in the distributed Sample15_rmse.m; missing "
                "counts are reported separately. Use outside Samples 14–15 is a SHINARI convention."
            ),
            "threshold_percentages": (
                "points inside the stated error limit divided by every planned point; missing/NaN points count outside"
            ),
            "published_participant_descriptive_band": (
                "minimum-to-maximum values in the cited paper tables; displayed only at step=5 for "
                "Sample14 L5 or Sample15 K250, and used as context rather than a pass/fail threshold"
            ),
            "rotation_angle_error": (
                "Samples 8/9 use the official per-subset atan(hypot(u,v)/"
                "hypot(x-256,y-256)) angle; mean error and sample standard deviation are smaller "
                "when closer to zero"
            ),
            "official_line_cut_noise": (
                "mean of the within-line standard deviations over every reported orthogonal line; smaller is better"
            ),
        },
        "completion": {
            "planned_tiff_count": planned,
            "success_tiff_count": success,
            "failed_tiff_count": planned - success,
            "planned_comparison_count": len(comparisons),
            "success_comparison_count": sum(
                record["execution_status"] == "success" for record in comparisons
            ),
            "failed_comparison_count": sum(
                record["execution_status"] != "success" for record in comparisons
            ),
            "coverage": all_coverage,
            "comparison_coverage": comparison_coverage,
            # Compatibility aliases use the nominal requested denominator.
            "planned_subset_point_count": all_coverage[
                "nominal_requested_subset_point_count"
            ],
            "valid_subset_point_count": all_coverage[
                "finite_subset_point_count"
            ],
            "failed_subset_point_count": all_coverage[
                "unavailable_subset_point_count"
            ],
            "planned_comparison_subset_point_count": comparison_coverage[
                "nominal_requested_subset_point_count"
            ],
            "valid_comparison_subset_point_count": comparison_coverage[
                "finite_subset_point_count"
            ],
            "failed_comparison_subset_point_count": comparison_coverage[
                "unavailable_subset_point_count"
            ],
            "quantitative_condition_count": len(quantitative),
            "successful_quantitative_score_count": sum(
                record.get("scoring_status") == "success" and record.get("score") is not None
                for record in quantitative
            ),
            "scoring_failure_count": len(scoring_failures),
            "failed_accuracy_condition_count": len(failed_accuracy_conditions),
            "all_19_sets_selected": len(grouped) == core.EXPECTED_SET_COUNT,
            "all_251_tiffs_selected": planned == core.EXPECTED_TIFF_COUNT,
            "all_232_comparisons_selected": len(comparisons) == 232,
            "execution_status_counts": dict(Counter(r["execution_status"] for r in frame_scores)),
        },
        "scientific_scope": {
            "execution_success_is_not_accuracy_pass": True,
            "truth_free_sets_are_not_accuracy_scored": True,
            "participant_bands_are_not_pass_fail": True,
            "coverage_uses_two_denominators": (
                "The nominal ROI/subset/step request remains the coverage and failure "
                "denominator whether the backend pre-excludes edge centers or keeps them and "
                "returns NaN. Raw arrays and finite-point RMSE use actual product coordinates."
            ),
            "nominal_and_product_coordinates_may_differ": (
                "A backend policy may shift the first subset center relative to the nominal "
                "lattice. Each frame records both starts, their phase difference, and the exact "
                "common-coordinate count; counts alone do not imply matched coordinates."
            ),
            "rotation_center": (
                "Samples 8/9 use the official image center (256,256) px from primary-paper Appendix A.5; "
                "the per-subset angle equation is primary, while displacement error and a whole-field rigid fit "
                "are supplementary diagnostics. A center point at r=0 is outside the equation's domain, and "
                "missing displacements are counted and not imputed."
            ),
            "sample3b_mixed_image": (
                "'Half01 02' is executed but remains unscored because the official overview documents only five "
                "step magnitudes and does not define this mixed truth field."
            ),
            "sample11b_triangle": (
                "all five Tri-A frames are scored against u=A*(1-|x-256|/256) and exx=+/-A/256, "
                "as documented by the primary-paper Figure 28 and its caption"
            ),
            "sample16_coordinate_and_primary_metric": (
                "positive stage travel maps to negative horizontal image displacement u; the full-field mean u "
                "is primary, while lens-distortion spread and boundary gross errors are separate diagnostics"
            ),
            "sample14_spatial_resolution": (
                "unverified: the LabVIEW results in primary-paper Table 6 and the distributed MATLAB "
                "Code A regression disagree; this diagnostic does not establish validated spatial "
                "resolution or define acceptance thresholds"
            ),
        },
        "published_participant_band_source": protocol["published_participant_bands"]["source"],
        "sample14_l5_spatial_resolution": sample14_resolution,
        "failed_accuracy_conditions": failed_accuracy_conditions,
        "set_summaries": set_summaries,
        "frame_scores": frame_scores,
    }
    output_path = run_dir / output_name
    _write_json_new(output_path, output)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--output-name",
        help="write-once filename; default uses score_summary.json or a timestamped rescore name",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help=(
            "root containing the official Challenge 1 archives and standalone truth file; "
            "defaults to the root captured by the run"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if args.output_name:
        output_name = args.output_name
    elif not (run_dir / "score_summary.json").exists():
        output_name = "score_summary.json"
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_name = f"score_summary_rescore_{stamp}.json"
    path = score_run_directory(
        run_dir,
        output_name,
        asset_root=args.asset_root,
    )
    print(path)
