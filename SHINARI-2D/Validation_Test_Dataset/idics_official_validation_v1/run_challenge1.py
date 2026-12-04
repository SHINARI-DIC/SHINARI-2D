#!/usr/bin/env python3
"""Run official iDICs Challenge 1.0 TIFFs through the SHINARI DICEngine.

Examples
--------
For complete prerequisites and reproduction commands, see the bundled README.md.

Common-setting run with 20 px grid spacing over all 19 sets and 251 TIFFs::

    python run_challenge1.py --profile pilot

Run with 5 px grid spacing for selected sets (here Samples 14, 15 and 16)::

    python run_challenge1.py --profile full --sets sample14,sample15,sample16

Run over all Challenge 1.0 TIFFs with additional Git integrity checks::

    python run_challenge1.py --evidence-stage publication_final --profile full

Profiles and presets are SHINARI choices, not prescribed Challenge settings.
The default development_pilot stage permits a modified checkout.
The publication_final stage requires a readable HEAD and a clean worktree at
startup, then checks that HEAD, captured code, and inputs are unchanged at
completion. These integrity checks do not establish accuracy or certification.

Every run directory is write-once. A failed frame remains in the planned
denominator. Fixed-reference sets continue; sequential-reference sets record
their remaining frames as not executed and continue at the next set.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import scipy
import tifffile

import challenge1_core as core


RUN_SCHEMA = "shinari/idics-challenge-1-run/5"
EXECUTION_INDEX_SCHEMA = "shinari/idics-challenge-1-execution-index/5"
PLAN_SCHEMA = "shinari/idics-challenge-1-campaign-plan/3"
FRAME_SCHEMA = "shinari/idics-challenge-1-frame/3"
PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "step_size": 40,
        "purpose": "SHINARI profile with default 40 px spacing; selected preset may override it by set",
    },
    "pilot": {
        "step_size": 20,
        "purpose": "SHINARI profile with default 20 px spacing; selected preset may override it by set",
    },
    "full": {"step_size": 5, "purpose": "SHINARI profile with default 5 px spacing; selected preset may override it by set"},
}
CODE_PATHS = (
    "src/core/dic_engine.py",
    "src/core/progressive_dic.py",
    "src/core/correction.py",
)
EVIDENCE_STAGES = ("development_pilot", "publication_final")


def _run_command(arguments: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            arguments, cwd=core.REPO_ROOT, text=True, encoding="utf-8",
            errors="replace", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    return completed.returncode, completed.stdout.rstrip("\r\n")



def _supported_git_root(root: Path) -> bool:
    """Accept the flat source checkout or the tracked public delivery layout."""

    product = core.REPO_ROOT.resolve()
    root = root.resolve()
    if root == product:
        return True
    # Do not inherit an arbitrary ancestor repository for an extracted ZIP.
    # The public checkout deliberately puts its product one level below Git.
    if product.name != "SHINARI-2D" or root != product.parent:
        return False
    required = ("SOURCE_COMMIT", "PUBLIC_EXPORT_MANIFEST.json", "src/core/dic_engine.py")
    if not all((product / name).is_file() for name in required):
        return False
    if not all((root / name).is_file() for name in ("setup.bat", "INSTALL.txt")):
        return False
    tracked_code, _ = _run_command(
        ["git", "ls-files", "--error-unmatch", "--", *required,
         "../setup.bat", "../INSTALL.txt"]
    )
    return tracked_code == 0


def _git_provenance() -> dict[str, Any]:
    root_code, root = _run_command(["git", "rev-parse", "--show-toplevel"])
    if root_code != 0 or not _supported_git_root(Path(root)):
        return {"head": None, "head_command_ok": False, "repository_dirty": None,
                "repository_status_porcelain": None, "numerical_core_dirty": None,
                "numerical_core_status_porcelain": None, "numerical_core_diff_sha256": None,
                "provenance_error": "Git is unavailable or the checkout layout is unsupported"}
    head_code, head = _run_command(["git", "rev-parse", "HEAD"])
    status_code, status = _run_command(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"]
    )
    diff_code, diff = _run_command(["git", "diff", "--binary", "HEAD", "--", *CODE_PATHS])
    core_status_code, core_status = _run_command(
        ["git", "status", "--porcelain=v1", "--", *CODE_PATHS]
    )
    return {
        "head": head if head_code == 0 else None,
        "head_command_ok": head_code == 0,
        "repository_dirty": bool(status) if status_code == 0 else None,
        "repository_status_porcelain": status.splitlines() if status_code == 0 else None,
        "numerical_core_dirty": bool(core_status) if core_status_code == 0 else None,
        "numerical_core_status_porcelain": (
            core_status.splitlines() if core_status_code == 0 else None
        ),
        "numerical_core_diff_sha256": (
            hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff_code == 0 else None
        ),
    }


def _file_provenance(relative_paths: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in relative_paths:
        path = core.REPO_ROOT / relative
        records.append(
            {
                "relative_path": relative,
                "exists": path.is_file(),
                "bytes": path.stat().st_size if path.is_file() else None,
                "sha256": core.sha256_file(path) if path.is_file() else None,
            }
        )
    return records


def _environment_provenance() -> dict[str, Any]:
    version_tree = ast.parse(
        (core.REPO_ROOT / "src" / "version.py").read_text(encoding="utf-8")
    )
    product_version: str | None = None
    for node in version_tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets):
            product_version = str(ast.literal_eval(node.value))
            break
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "tifffile": tifffile.__version__,
        "shinari_version": product_version,
    }


def _require_publication_final_git(git_record: Mapping[str, Any]) -> None:
    """Reject a publication-final run unless one clean commit identifies it."""

    if not git_record.get("head_command_ok") or not git_record.get("head"):
        raise RuntimeError("publication_final requires a readable Git HEAD commit")
    if git_record.get("repository_dirty") is not False:
        raise RuntimeError(
            "publication_final requires a clean Git worktree, including no untracked files"
        )


def _publication_git_unchanged(
    start: Mapping[str, Any], end: Mapping[str, Any]
) -> bool:
    return bool(
        start.get("head")
        and start.get("head") == end.get("head")
        and end.get("repository_dirty") is False
    )


def _write_json_new(path: Path, value: Mapping[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(core.json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _raw_npz_temporary_path(
    final_path: Path,
    *,
    process_id: int | None = None,
    token: str | None = None,
) -> Path:
    """Return the short same-directory temporary path used for one raw NPZ."""

    resolved_process_id = os.getpid() if process_id is None else int(process_id)
    resolved_token = uuid.uuid4().hex[:8] if token is None else str(token)
    return final_path.parent / f".tmp-{resolved_process_id}-{resolved_token}"


def _write_npz_new(path: Path, raw: Mapping[str, np.ndarray]) -> str:
    """Atomically create one raw archive and return its post-write SHA-256.

    The digest is calculated only after the compressed archive has been
    completely written, flushed, and closed.  The verified bytes are then
    moved atomically to the final write-once name, so a partial archive is
    never exposed under the recorded ``raw_npz`` path.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    # The official TIFF-derived final name can be long.  Keep the temporary
    # basename short while retaining the same-directory atomic publication.
    partial = _raw_npz_temporary_path(path)
    partial_created = False
    try:
        with partial.open("xb") as stream:
            partial_created = True
            np.savez_compressed(stream, **raw)
            stream.flush()
            os.fsync(stream.fileno())
        digest = core.sha256_file(partial)
        # The final path was checked above and every run directory is owned by
        # this single process.  os.replace keeps readers from seeing a partial
        # zip container if writing is interrupted.
        os.replace(partial, path)
    finally:
        # An exclusive-create collision belongs to another writer.  Remove
        # only a temporary file that this call successfully created.
        if partial_created and partial.exists():
            partial.unlink()
    return digest


def _analysis_image_shape(entry: Mapping[str, Any]) -> tuple[int, int]:
    """Return the two-dimensional image shape actually passed to DICEngine."""

    shape = tuple(int(value) for value in entry["expected_shape"])
    if len(shape) < 2:
        raise ValueError(f"expected image shape must have at least two axes: {shape}")
    height, width = shape[0], shape[1]
    if entry.get("set_name") == "sample14":
        width = min(width, 2048)
    return height, width


def _planned_grid_contract(
    image_shape: tuple[int, int],
    subset_size: int,
    step_size: int,
    *,
    product_grid_shape: tuple[int, int] | list[int],
    product_reference_points: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    search_range: int = 0,
    method: str = "TplMatch",
    backend_name: str | None = None,
) -> dict[str, Any]:
    """Freeze nominal geometry and an actually observed product POI grid.

    The nominal lattice is independent of the product's search-edge policy.
    The product lattice must come from ``DICEngine`` after reference setup and
    before any target frame is analyzed; it is never predicted from
    ``search_range``.
    """

    height, width = (int(image_shape[0]), int(image_shape[1]))
    effective_subset = int(subset_size)
    step = int(step_size)
    search = int(search_range)
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive: {(height, width)}")
    if effective_subset <= 0:
        raise ValueError("subset_size must be positive")
    if effective_subset % 2 == 0:
        effective_subset += 1
    if step <= 0:
        raise ValueError("step_size must be positive")
    if search < 0:
        raise ValueError("search_range must be non-negative")
    if roi is None:
        rx, ry, rw, rh = 0, 0, width, height
    else:
        rx, ry, rw, rh = (int(value) for value in roi)
        if rw <= 0 or rh <= 0:
            raise ValueError(f"ROI dimensions must be positive: {roi}")

    half = effective_subset // 2
    def axis(start: int, stop: int) -> np.ndarray:
        if start >= stop:
            return np.empty(0, dtype=np.int64)
        return np.arange(start, stop, step, dtype=np.int64)

    nominal_start_y = max(half, ry + half)
    nominal_stop_y = min(height - half, ry + rh - half)
    nominal_start_x = max(half, rx + half)
    nominal_stop_x = min(width - half, rx + rw - half)
    nominal_y = axis(nominal_start_y, nominal_stop_y)
    nominal_x = axis(nominal_start_x, nominal_stop_x)
    nominal_shape = (int(nominal_y.size), int(nominal_x.size))
    product_shape = tuple(int(value) for value in product_grid_shape)
    if len(product_shape) != 2 or product_shape[0] <= 0 or product_shape[1] <= 0:
        raise ValueError(f"product grid shape must be two positive axes: {product_shape}")
    points = np.asarray(product_reference_points, dtype=np.float64)
    expected_point_shape = (product_shape[0] * product_shape[1], 2)
    if points.shape != expected_point_shape:
        raise ValueError(
            "product reference POI shape disagrees with its grid shape: "
            f"expected={expected_point_shape}, observed={points.shape}"
        )
    grid = points.reshape(product_shape[0], product_shape[1], 2)
    product_x = grid[0, :, 0]
    product_y = grid[:, 0, 1]
    if not np.all(np.isfinite(grid)):
        raise ValueError("product reference coordinates must be finite")
    if not np.all(grid[:, :, 0] == product_x[None, :]):
        raise ValueError("product reference x coordinates are not a Cartesian grid")
    if not np.all(grid[:, :, 1] == product_y[:, None]):
        raise ValueError("product reference y coordinates are not a Cartesian grid")
    if not np.array_equal(product_x, np.rint(product_x)) or not np.array_equal(
        product_y, np.rint(product_y)
    ):
        raise ValueError("product reference coordinates are not integer pixel centers")
    if product_x.size > 1 and not np.all(np.diff(product_x) == step):
        raise ValueError("product reference x coordinates do not use the requested step")
    if product_y.size > 1 and not np.all(np.diff(product_y) == step):
        raise ValueError("product reference y coordinates do not use the requested step")
    if (
        float(product_x[0]) < nominal_start_x
        or float(product_x[-1]) >= nominal_stop_x
        or float(product_y[0]) < nominal_start_y
        or float(product_y[-1]) >= nominal_stop_y
    ):
        raise ValueError("product reference grid extends outside the nominal subset domain")
    nominal_count = int(nominal_shape[0] * nominal_shape[1])
    product_count = int(product_shape[0] * product_shape[1])
    if product_count > nominal_count:
        raise AssertionError("product grid cannot exceed the nominal requested grid")
    common_x = int(np.intersect1d(nominal_x, product_x).size)
    common_y = int(np.intersect1d(nominal_y, product_y).size)
    common_count = int(common_x * common_y)
    phase_delta_x = int(product_x[0] - nominal_x[0])
    phase_delta_y = int(product_y[0] - nominal_y[0])
    phase_modulo_x = (
        int(phase_delta_x % step) if phase_delta_x is not None else None
    )
    phase_modulo_y = (
        int(phase_delta_y % step) if phase_delta_y is not None else None
    )
    same_coordinates = bool(
        nominal_shape == product_shape
        and np.array_equal(nominal_x, product_x)
        and np.array_equal(nominal_y, product_y)
    )
    if same_coordinates:
        coordinate_relation = "identical"
    elif phase_modulo_x == 0 and phase_modulo_y == 0:
        coordinate_relation = "same_phase_reduced_support"
    else:
        coordinate_relation = "different_grid_phase"
    return {
        "image_shape": [height, width],
        "roi_xywh": None if roi is None else [rx, ry, rw, rh],
        "requested_subset_size": int(subset_size),
        "effective_subset_size": effective_subset,
        "step_size": step,
        "method": str(method),
        "search_range": search,
        "nominal_requested_grid": {
            "start_xy": [nominal_start_x, nominal_start_y],
            "stop_exclusive_xy": [nominal_stop_x, nominal_stop_y],
            "grid_shape": list(nominal_shape),
            "subset_point_count": nominal_count,
            "basis": "ROI + effective subset size + step only",
        },
        "product_grid": {
            "start_xy": [int(product_x[0]), int(product_y[0])],
            "stop_exclusive_xy": [
                int(product_x[-1]) + step,
                int(product_y[-1]) + step,
            ],
            "grid_shape": list(product_shape),
            "subset_point_count": product_count,
            "x_coordinates_px": [int(value) for value in product_x],
            "y_coordinates_px": [int(value) for value in product_y],
            "reference_coordinate_sha256": core.coordinate_sha256(
                grid[:, :, 0], grid[:, :, 1]
            ),
            "basis": "actual product backend reference POI grid frozen before frame analysis",
        },
        "nominal_requested_grid_shape": list(nominal_shape),
        "nominal_requested_subset_point_count": nominal_count,
        "product_grid_shape": list(product_shape),
        "product_subset_point_count": product_count,
        "image_edge_preexcluded_subset_point_count": (
            nominal_count - product_count
        ),
        "common_coordinate_subset_point_count": common_count,
        "nominal_only_coordinate_subset_point_count": nominal_count - common_count,
        "product_only_coordinate_subset_point_count": product_count - common_count,
        "grid_phase_delta_xy": [phase_delta_x, phase_delta_y],
        "grid_phase_modulo_step_xy": [phase_modulo_x, phase_modulo_y],
        "coordinate_relation": coordinate_relation,
        "same_subset_coordinates": same_coordinates,
        "product_support_source": "DICEngine backend _poi0 measured before target analysis",
        "product_support_backend": backend_name,
        "product_support_measured_before_target_analysis": True,
        # Old field names kept for compatibility; legacy_aliases names the field
        # each one copies.  Failure and coverage denominators use the nominal
        # request; raw-array integrity uses the product grid below.
        "grid_shape": list(product_shape),
        "planned_subset_point_count": nominal_count,
        "legacy_aliases": {
            "grid_shape": "product_grid_shape",
            "planned_subset_point_count": (
                "nominal_requested_subset_point_count"
            ),
        },
        "basis": (
            "two precomputed denominators: nominal user-requested ROI lattice and "
            "actual run-specific product lattice measured before target analysis"
        ),
    }


def _coverage_accounting(
    nominal_requested_count: int,
    product_count: int,
    finite_count: int,
) -> dict[str, Any]:
    """Return coverage counts and ratios against the nominal and product-grid denominators.

    All three ratios are larger-is-better.  A frame failure supplies
    ``finite_count=0``; product-grid invalid points and any preanalysis support
    deficit then remain unavailable in the nominal requested denominator.
    """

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


def _new_execution_record(
    entry: Mapping[str, Any],
    set_contract: Mapping[str, Any],
    grid_contract: Mapping[str, Any],
    reference_identity: Mapping[str, Any] | None,
    campaign_plan_sha256: str,
    frame_plan: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_entry = frame_plan.get("official_entry")
    observed_entry = {
        key: value for key, value in entry.items() if key != "local_path"
    }
    if not isinstance(frozen_entry, dict) or observed_entry != frozen_entry:
        raise ValueError("selected official entry differs from the frozen frame plan")
    for key in ("job_index", "set_name", "frame_ordinal", "member_path"):
        if entry[key] != frame_plan[key]:
            raise ValueError(f"frame plan {key} differs from selected official entry")
    if str(entry["expected_pixel_sha256"]) != str(
        frame_plan["expected_pixel_sha256"]
    ):
        raise ValueError("frame plan input pixel hash differs from official entry")
    nominal = int(grid_contract["nominal_requested_subset_point_count"])
    product = int(grid_contract["product_subset_point_count"])
    coverage = _coverage_accounting(nominal, product, 0)
    return {
        "schema": FRAME_SCHEMA,
        "campaign_plan_sha256": campaign_plan_sha256,
        "frame_plan_id": frame_plan["frame_plan_id"],
        "planned_reference_source_frame_plan_id": frame_plan[
            "planned_reference_source_frame_plan_id"
        ],
        **{key: value for key, value in entry.items() if key != "local_path"},
        "reference_policy": set_contract["reference_policy"],
        "analysis_settings": dict(set_contract),
        "planned_grid_contract": dict(grid_contract),
        "nominal_requested_grid_shape": list(
            grid_contract["nominal_requested_grid_shape"]
        ),
        "product_grid_shape": list(grid_contract["product_grid_shape"]),
        **coverage,
        # Compatibility aliases: both failure aliases use the nominal request
        # as the denominator, and raw integrity never reads these names.
        "planned_grid_shape": list(grid_contract["nominal_requested_grid_shape"]),
        "planned_subset_point_count": nominal,
        "valid_subset_point_count": 0,
        "failed_subset_point_count": nominal,
        "expected_raw_npz": frame_plan["raw_npz"],
        "expected_profile_json": frame_plan["profile_json"],
        "frame_record_json": frame_plan["frame_record_json"],
        "raw_npz": None,
        "raw_npz_sha256": None,
        "product_reference_coordinate_sha256": None,
        "profile_json": None,
        "execution_status": "failed",
        "reference_identity": (
            None if reference_identity is None else dict(reference_identity)
        ),
        "reference_identity_semantics": (
            "initial set reference image loaded before the first frame; "
            "the planned per-frame reference source is recorded separately"
        ),
    }


def _failed_set_initialization_records(
    entries: list[Mapping[str, Any]],
    set_contract: Mapping[str, Any],
    grid_contract: Mapping[str, Any],
    reference_identity: Mapping[str, Any] | None,
    initialization_error: Mapping[str, Any],
    campaign_plan_sha256: str,
    frame_plans: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Materialize every scheduled frame after a set-level startup failure."""

    records: list[dict[str, Any]] = []
    for entry in entries:
        record = _new_execution_record(
            entry,
            set_contract,
            grid_contract,
            reference_identity,
            campaign_plan_sha256,
            frame_plans[int(entry["job_index"])],
        )
        record.update(initialization_error)
        record["wall_seconds"] = 0.0
        records.append(record)
    return records


def _aggregate_coverage(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum frame coverage without hiding product-side support deficits."""

    nominal = sum(
        int(record["nominal_requested_subset_point_count"])
        for record in records
    )
    product = sum(int(record["product_subset_point_count"]) for record in records)
    finite = sum(int(record["finite_subset_point_count"]) for record in records)
    aggregate = _coverage_accounting(nominal, product, finite)
    # The identities are checked again from recorded component counts so a
    # partially written or hand-edited index cannot conceal an exclusion.
    for key in (
        "image_edge_preexcluded_subset_point_count",
        "product_invalid_subset_point_count",
        "unavailable_subset_point_count",
    ):
        observed = sum(int(record[key]) for record in records)
        if observed != int(aggregate[key]):
            raise ValueError(
                f"aggregate {key} disagrees with frame records: "
                f"expected={aggregate[key]}, observed={observed}"
            )
    return aggregate


def _contract_from_engine(
    engine: Any,
    *,
    image_shape: tuple[int, int],
    subset_size: int,
    step_size: int,
    search_range: int,
    method: str,
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    backend = engine._backend
    poi0 = getattr(backend, "_poi0", None)
    grid_shape = getattr(backend, "_grid_shape", None)
    if poi0 is None or grid_shape is None:
        raise RuntimeError("product backend did not expose its reference POI grid")
    return _planned_grid_contract(
        image_shape,
        subset_size,
        step_size,
        product_grid_shape=tuple(int(value) for value in grid_shape),
        product_reference_points=np.asarray(poi0, dtype=np.float64),
        roi=roi,
        search_range=search_range,
        method=method,
        backend_name=engine.backend_name,
    )


def _assert_engine_matches_frozen_support(
    engine: Any,
    frozen: Mapping[str, Any],
) -> None:
    backend = engine._backend
    poi0 = getattr(backend, "_poi0", None)
    grid_shape = getattr(backend, "_grid_shape", None)
    if poi0 is None or grid_shape is None:
        raise RuntimeError("product backend did not expose its reference POI grid")
    observed_shape = [int(value) for value in grid_shape]
    expected_shape = list(frozen["product_grid_shape"])
    if observed_shape != expected_shape:
        raise RuntimeError(
            "product grid shape changed after campaign support was frozen: "
            f"expected={expected_shape}, observed={observed_shape}"
        )
    points = np.asarray(poi0, dtype=np.float64).reshape(
        observed_shape[0], observed_shape[1], 2
    )
    observed_hash = core.coordinate_sha256(points[:, :, 0], points[:, :, 1])
    expected_hash = str(frozen["product_grid"]["reference_coordinate_sha256"])
    if observed_hash != expected_hash:
        raise RuntimeError(
            "product reference coordinates changed after campaign support was frozen"
        )
    if engine.backend_name != frozen.get("product_support_backend"):
        raise RuntimeError("product backend changed after campaign support was frozen")


def _frame_plan(
    entry: Mapping[str, Any],
    planned_reference_source_frame_plan_id: str | None = None,
) -> dict[str, Any]:
    stem = _safe_stem(entry)
    frame_plan_id = f"frame-{int(entry['job_index']):03d}"
    official_entry = {
        key: value for key, value in entry.items() if key != "local_path"
    }
    return {
        "frame_plan_id": frame_plan_id,
        "planned_reference_source_frame_plan_id": (
            frame_plan_id
            if planned_reference_source_frame_plan_id is None
            else planned_reference_source_frame_plan_id
        ),
        "job_index": int(entry["job_index"]),
        "set_name": str(entry["set_name"]),
        "frame_ordinal": int(entry["frame_ordinal"]),
        "member_path": str(entry["member_path"]),
        "expected_pixel_sha256": str(entry["expected_pixel_sha256"]),
        "expected_shape": list(entry["expected_shape"]),
        "expected_dtype": str(entry["expected_dtype"]),
        "raw_npz": f"raw/{stem}.npz",
        "profile_json": f"profiles/{stem}.json",
        "frame_record_json": f"frames/{stem}.json",
        "support_id": str(entry["set_name"]),
        "official_entry": official_entry,
    }


def _freeze_frame_plans(
    selected_plan: list[dict[str, Any]],
    settings_by_set: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Record the exact source frame used as reference for every analysis."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_plan:
        grouped[str(entry["set_name"])].append(entry)
    frames: list[dict[str, Any]] = []
    for set_name in sorted(grouped):
        entries = sorted(grouped[set_name], key=lambda item: int(item["frame_ordinal"]))
        reference_entries = [
            entry for entry in entries if bool(entry.get("is_reference_image"))
        ]
        if len(reference_entries) != 1:
            raise ValueError(
                f"{set_name} must include exactly one initial reference frame"
            )
        initial_reference = reference_entries[0]
        initial_reference_id = f"frame-{int(initial_reference['job_index']):03d}"
        reference_policy = settings_by_set[set_name]["reference_policy"]
        if reference_policy == "sequential" and entries[0] is not initial_reference:
            raise ValueError(
                f"{set_name} sequential analysis must start from its reference frame"
            )
        for index, entry in enumerate(entries):
            if reference_policy == "fixed":
                source_id = initial_reference_id
            elif reference_policy == "sequential":
                source_entry = entry if index == 0 else entries[index - 1]
                source_id = f"frame-{int(source_entry['job_index']):03d}"
            else:
                raise ValueError(
                    f"{set_name} has invalid effective reference policy {reference_policy!r}"
                )
            frames.append(_frame_plan(entry, source_id))
    return sorted(frames, key=lambda frame: int(frame["job_index"]))


def _freeze_campaign_plan(
    *,
    run_id: str,
    evidence_stage: str,
    selected_plan: list[dict[str, Any]],
    full_plan: list[dict[str, Any]],
    settings_common: Mapping[str, Any],
    settings_by_set: Mapping[str, Mapping[str, Any]],
    asset_root: Path,
    DICEngine: Any,
    DICParameters: Any,
) -> dict[str, Any]:
    """Probe every selected set before any target frame is processed."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_plan:
        grouped[str(entry["set_name"])].append(entry)
    support_by_set: dict[str, dict[str, Any]] = {}
    for set_name in sorted(grouped):
        set_contract = settings_by_set[set_name]
        dic_settings = {
            key: value for key, value in set_contract.items() if key in settings_common
        }
        reference_entry = next(
            entry
            for entry in full_plan
            if entry["set_name"] == set_name and entry["is_reference_image"]
        )
        reference_image, reference_identity = _load_verified_image(
            reference_entry, asset_root
        )
        params = DICParameters(
            **dic_settings,
            update_reference=bool(set_contract["update_reference"]),
            extra={"strain_measure": str(set_contract["strain_measure"])},
        )
        engine = DICEngine(params)
        try:
            height, width = reference_image.shape[:2]
            offset = set_contract.get("roi_offset_px", 0)
            roi = (offset, offset, width - offset, height - offset) if offset else None
            engine.set_reference_image(reference_image, roi=roi)
            support = _contract_from_engine(
                engine,
                image_shape=tuple(int(value) for value in reference_image.shape[:2]),
                subset_size=int(dic_settings["subset_size"]),
                step_size=int(dic_settings["step_size"]),
                search_range=int(dic_settings["search_range"]),
                method=str(dic_settings["method"]),
                roi=roi,
            )
        finally:
            engine.close()
        support["support_id"] = set_name
        support["reference_input_contract"] = {
            "job_index": int(reference_entry["job_index"]),
            "expected_shape": list(reference_entry["expected_shape"]),
            "expected_dtype": str(reference_entry["expected_dtype"]),
            "expected_pixel_sha256": str(reference_entry["expected_pixel_sha256"]),
            "observed_shape": reference_identity["observed_shape"],
            "observed_dtype": reference_identity["observed_dtype"],
            "observed_pixel_sha256": reference_identity["observed_pixel_sha256"],
            "analysis_shape": reference_identity["analysis_shape"],
            "matches_catalog": reference_identity["matches_catalog"],
            "archive_relative_path": reference_identity["archive_relative_path"],
            "archive_sha256": reference_identity["archive_sha256"],
            "member_path": reference_identity["member_path"],
        }
        support_by_set[set_name] = support

    frames = _freeze_frame_plans(selected_plan, settings_by_set)
    nominal_total = sum(
        int(support_by_set[str(entry["set_name"])][
            "nominal_requested_subset_point_count"
        ])
        for entry in selected_plan
    )
    product_total = sum(
        int(support_by_set[str(entry["set_name"])]["product_subset_point_count"])
        for entry in selected_plan
    )
    return {
        "schema": PLAN_SCHEMA,
        "run_id": run_id,
        "evidence_stage": evidence_stage,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "support_freeze_timing": (
            "all selected-set product reference grids measured before any target frame analysis"
        ),
        "product_support_is_inferred_from_search_range": False,
        "official_input_contract": {
            "full_set_count": core.EXPECTED_SET_COUNT,
            "full_tiff_count": core.EXPECTED_TIFF_COUNT,
            "full_comparison_count": 232,
        },
        "official_fixed_scoring_denominators": {
            "sample14_official_region_point_count": 39_000,
            "sample15_official_region_point_count": 67_304,
        },
        "selected_frame_count": len(frames),
        "selected_comparison_count": sum(
            not bool(entry["is_reference_image"]) for entry in selected_plan
        ),
        "coverage_accounting": {
            "nominal_requested_subset_point_count": nominal_total,
            "product_subset_point_count": product_total,
            "image_edge_preexcluded_subset_point_count": nominal_total - product_total,
            "identity": "nominal = product + preanalysis count deficit",
        },
        # These SHINARI settings are recorded separately from each frozen
        # input entry. The suite's default reference policy and a SHINARI
        # preset's effective policy can differ for the same sequence; neither
        # policy is a reference method prescribed by the Challenge.
        "settings_by_set": {
            set_name: dict(settings_by_set[set_name])
            for set_name in sorted(grouped)
        },
        "supports": support_by_set,
        "frames": frames,
    }


def _safe_stem(entry: Mapping[str, Any]) -> str:
    basename = Path(str(entry["member_path"])).stem
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", basename).strip("_")[:80]
    return f"{int(entry['job_index']):03d}_{entry['set_name']}_{int(entry['frame_ordinal']):03d}_{safe}"


def _settings(profile: str, n_workers: int) -> dict[str, Any]:
    return {
        "method": "TplMatch",
        "subset_size": 41,
        "step_size": int(PROFILES[profile]["step_size"]),
        "search_range": 20,
        "subpixel_method": "icgn",
        "icgn_interp": "bspline5",
        # First-order IC-GN warp, the product default. Stated explicitly so
        # that the run records it; Challenge 2 uses the second-order warp.
        "icgn_shape": "affine",
        "icgn_max_iter": 20,
        "icgn_conv_tol": 0.01,
        "icgn_reject_zncc": 0.5,
        "icgn_fallback": "nan",
        "icgn_seed_retry": True,
        "icgn_seed_retry_max_dev": 2.0,
        "strain_source": "grid",
        "strain_window": 5,
        "displacement_smoothing_sigma": 0.0,
        "disp_reg_lambda": 0.0,
        # Product defaults that this benchmark leaves unchanged. Stated
        # explicitly so that the run records them.
        "fixed_reference_carryover": False,
        "global_motion_comp": False,
        "adaptive_reference": False,
        "preprocess_blur_sigma": 0.0,
        "preprocess_clahe": False,
        "preprocess_static_layer": False,
        "use_gpu": False,
        "n_workers": int(n_workers),
    }


def _settings_by_set(
    protocol: Mapping[str, Any],
    preset_name: str,
    set_names: set[str],
    profile: str,
    n_workers: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    common = _settings(profile, n_workers)
    presets = protocol.get("analysis_presets", {})
    if preset_name not in presets:
        raise ValueError(
            f"unknown settings preset {preset_name!r}; available={sorted(presets)}"
        )
    preset = dict(presets[preset_name])
    overrides = dict(preset.get("set_overrides", {}))
    integer_overrides = {"step_size", "search_range", "subset_size", "strain_window"}
    mode_overrides = {"icgn_shape": {"affine", "quadratic"}, "strain_source": {"grid", "icgn_affine"}}
    allowed_overrides = integer_overrides | mode_overrides.keys() | {"disp_reg_lambda"}
    settings_by_set: dict[str, dict[str, Any]] = {}
    for set_name in sorted(set_names):
        override = dict(overrides.get(set_name, {}))
        unknown = set(override) - allowed_overrides - {"reference_policy", "basis", "roi_offset_px"}
        if unknown:
            raise ValueError(f"{preset_name}/{set_name} has unknown setting keys: {sorted(unknown)}")
        dic_settings = dict(common)
        for key in integer_overrides:
            if key in override:
                dic_settings[key] = int(override[key])
        if "disp_reg_lambda" in override:
            dic_settings["disp_reg_lambda"] = float(override["disp_reg_lambda"])
        for key, choices in mode_overrides.items():
            if key in override:
                if override[key] not in choices:
                    raise ValueError(f"{preset_name}/{set_name}: invalid {key}={override[key]!r}")
                dic_settings[key] = override[key]
        reference_policy = str(
            override.get("reference_policy", core.CASE_SPECS[set_name].reference_policy)
        )
        if reference_policy not in {"fixed", "sequential"}:
            raise ValueError(f"{preset_name}/{set_name}: invalid reference_policy={reference_policy!r}")
        settings_by_set[set_name] = {
            **dic_settings,
            "update_reference": reference_policy == "sequential",
            "reference_policy": reference_policy,
            # Engineering strain is the product default. The runner passes
            # it to the engine so that the run records the measure it used.
            "strain_measure": "engineering",
            # This runner configures no progressive analysis and never
            # calls outlier correction.
            "progressive_subset": False,
            "nmt_enabled": False,
            "a_priori_basis": override.get(
                "basis", "common-setting profile; no set-specific override"
            ),
        }
        if "roi_offset_px" in override:
            settings_by_set[set_name]["roi_offset_px"] = int(override["roi_offset_px"])
    return preset, settings_by_set


def _archive_verification(
    catalog: Mapping[str, Any], asset_root: Path
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for asset in core.challenge1_catalog_assets(catalog):
        path = core.resolved_asset_path(
            asset_root, str(asset["relative_archive_path"])
        )
        if not path.is_file():
            raise FileNotFoundError(f"official archive is missing: {path}")
        observed = core.sha256_file(path)
        expected = str(asset["archive_sha256"])
        record = {
            "set_id": str(asset["set_id"]),
            "archive_name": str(asset["archive_name"]),
            "relative_path": str(asset["relative_archive_path"]),
            "expected_bytes": int(asset["archive_bytes"]),
            "observed_bytes": path.stat().st_size,
            "expected_sha256": expected,
            "observed_sha256": observed,
            "matches_catalog": observed == expected and path.stat().st_size == int(asset["archive_bytes"]),
        }
        if not record["matches_catalog"]:
            raise ValueError(f"official archive identity mismatch: {path}")
        records.append(record)
    return sorted(records, key=lambda record: record["archive_name"].casefold())


def _input_contract(
    archives: list[dict[str, Any]],
    truth_assets: Mapping[str, Any],
    asset_root: Path,
) -> dict[str, Any]:
    return {
        "asset_root": str(Path(asset_root).resolve()),
        "source_catalog_sha256": core.sha256_file(core.CATALOG_PATH),
        "protocol_sha256": core.sha256_file(core.PROTOCOL_PATH),
        "truth_assets": dict(truth_assets),
        "archives": archives,
    }


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        core.json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _select_plan(
    full_plan: list[dict[str, Any]],
    set_names: set[str] | None,
    max_frames_per_set: int | None,
    reference_policy_by_set: Mapping[str, str],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in full_plan:
        if set_names is None or str(entry["set_name"]) in set_names:
            grouped[str(entry["set_name"])].append(entry)
    if set_names is not None and set(grouped) != set_names:
        raise ValueError(
            f"unknown or missing sets: requested={sorted(set_names)}, available={sorted(grouped)}"
        )
    selected: list[dict[str, Any]] = []
    for set_name in sorted(grouped, key=lambda value: (len(value), value)):
        entries = grouped[set_name]
        if max_frames_per_set is None or max_frames_per_set >= len(entries):
            selected.extend(entries)
            continue
        reference_policy = reference_policy_by_set.get(set_name)
        if reference_policy not in {"fixed", "sequential"}:
            raise ValueError(
                f"{set_name} has no valid effective analysis reference policy"
            )
        if reference_policy == "sequential":
            raise ValueError(
                f"{set_name} is sequential; partial frame selection would change its reference history"
            )
        if max_frames_per_set < 1:
            raise ValueError("max_frames_per_set must be positive")
        indices = sorted(
            set(np.rint(np.linspace(0, len(entries) - 1, max_frames_per_set)).astype(int).tolist())
        )
        selected.extend(entries[index] for index in indices)
    return sorted(selected, key=lambda entry: int(entry["job_index"]))


def _load_verified_image(
    entry: Mapping[str, Any], asset_root: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    archive_path = core.resolved_asset_path(
        asset_root, str(entry["archive_relative_path"])
    )
    if not archive_path.is_file():
        raise FileNotFoundError(f"official TIFF source archive is missing: {archive_path}")
    member_path = str(entry["member_path"])
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            matching = [
                info for info in archive.infolist() if info.filename == member_path
            ]
            if len(matching) != 1:
                raise ValueError(
                    "official TIFF member is missing or duplicated: "
                    f"{member_path!r} in {archive_path}"
                )
            payload = archive.read(matching[0])
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ValueError(f"official TIFF archive cannot be read: {archive_path}") from exc
    image = np.asarray(tifffile.imread(io.BytesIO(payload)))
    observed_shape = list(image.shape)
    observed_dtype = str(image.dtype)
    observed_hash = core.pixel_sha256(image)
    matches = (
        observed_shape == list(entry["expected_shape"])
        and observed_dtype == str(entry["expected_dtype"])
        and observed_hash == str(entry["expected_pixel_sha256"])
    )
    identity = {
        "observed_shape": observed_shape,
        "observed_dtype": observed_dtype,
        "observed_pixel_sha256": observed_hash,
        "archive_relative_path": str(entry["archive_relative_path"]),
        "archive_sha256": str(entry["archive_sha256"]),
        "member_path": member_path,
        "matches_catalog": matches,
    }
    if not matches:
        raise ValueError(
            "decoded TIFF identity mismatch: "
            f"{entry['archive_relative_path']}!{member_path}"
        )
    # The Sample14 TIFF container has 2049 columns, whereas the official
    # analysis and the primary paper use the first 2048 columns.  Verify
    # the complete official TIFF hash first, then apply the declared analysis
    # width identically to reference and deformed images.
    analysis_image = image[:, :2048] if entry.get("set_name") == "sample14" else image
    identity["analysis_shape"] = list(analysis_image.shape)
    identity["analysis_crop"] = (
        "first 2048 columns per official Sample14 analysis basis"
        if entry.get("set_name") == "sample14"
        else None
    )
    return np.ascontiguousarray(analysis_image), identity


def _raw_result(engine: Any, result: Any) -> dict[str, np.ndarray]:
    poi0 = getattr(engine._backend, "_poi0", None)  # the reference coordinates are required
    if poi0 is None:
        raise RuntimeError("product backend did not expose the reference point grid (_poi0)")
    shape = tuple(np.asarray(result.u).shape)
    poi0 = np.asarray(poi0, dtype=np.float64).reshape(shape[0], shape[1], 2)
    return {
        "ref_x": poi0[..., 0].copy(),
        "ref_y": poi0[..., 1].copy(),
        "u": np.asarray(result.u, dtype=np.float64).copy(),
        "v": np.asarray(result.v, dtype=np.float64).copy(),
        "correlation": np.asarray(result.correlation, dtype=np.float64).copy(),
        "exx": np.asarray(result.exx, dtype=np.float64).copy(),
        "eyy": np.asarray(result.eyy, dtype=np.float64).copy(),
        "exy": np.asarray(result.exy, dtype=np.float64).copy(),
    }


def _new_run_id(profile: str, label: str | None) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clean_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label or "").strip("_")
    pieces = [timestamp, profile]
    if clean_label:
        pieces.append(clean_label[:40])
    pieces.append(uuid.uuid4().hex[:8])
    return "_".join(pieces)


def run(args: argparse.Namespace) -> Path:
    evidence_stage = str(getattr(args, "evidence_stage", "development_pilot"))
    if evidence_stage not in EVIDENCE_STAGES:
        raise ValueError(f"unknown evidence stage: {evidence_stage!r}")
    git_at_start = _git_provenance()
    if evidence_stage == "publication_final":
        _require_publication_final_git(git_at_start)

    asset_root_value = getattr(args, "asset_root", None)
    asset_root = (
        core.OFFICIAL_ROOT
        if asset_root_value in {None, ""}
        else Path(str(asset_root_value))
    ).resolve()
    catalog = core.load_source_catalog(core.CATALOG_PATH)
    protocol = core.load_json(core.PROTOCOL_PATH)
    truths, truth_asset_identity = core.load_official_truth_with_identity(
        asset_root, catalog
    )
    full_plan = core.build_official_plan(catalog, truths["sample16_stage_px"])
    requested_sets = (
        {value.strip().casefold() for value in args.sets.split(",") if value.strip()}
        if args.sets
        else None
    )
    if args.profile == "full" and args.max_frames_per_set is not None:
        raise ValueError("the full profile cannot omit TIFFs within a selected set")
    settings = _settings(args.profile, args.n_workers)
    available_set_names = {str(entry["set_name"]) for entry in full_plan}
    selected_set_names = (
        available_set_names if requested_sets is None else set(requested_sets)
    )
    if not selected_set_names or not selected_set_names.issubset(available_set_names):
        raise ValueError(
            "unknown or missing sets: "
            f"requested={sorted(selected_set_names)}, "
            f"available={sorted(available_set_names)}"
        )
    preset, settings_by_set = _settings_by_set(
        protocol,
        args.settings_preset,
        selected_set_names,
        args.profile,
        args.n_workers,
    )
    selected_plan = _select_plan(
        full_plan,
        requested_sets,
        args.max_frames_per_set,
        {
            set_name: str(set_contract["reference_policy"])
            for set_name, set_contract in settings_by_set.items()
        },
    )
    if not selected_plan:
        raise ValueError("no TIFFs were selected")

    archives = _archive_verification(catalog, asset_root)

    dry_summary = {
        "evidence_stage": evidence_stage,
        "profile": args.profile,
        "profile_purpose": PROFILES[args.profile]["purpose"],
        "official_set_count": len({entry["set_name"] for entry in full_plan}),
        "official_tiff_count": len(full_plan),
        "official_reference_count": sum(bool(entry["is_reference_image"]) for entry in full_plan),
        "official_comparison_count": sum(not bool(entry["is_reference_image"]) for entry in full_plan),
        "selected_set_count": len({entry["set_name"] for entry in selected_plan}),
        "selected_tiff_count": len(selected_plan),
        "selected_comparison_count": sum(not bool(entry["is_reference_image"]) for entry in selected_plan),
        "settings_preset": args.settings_preset,
        "settings_preset_purpose": preset.get("purpose"),
        "settings_selection_rule": preset.get("selection_rule"),
        "settings": settings,
        "settings_by_set": settings_by_set,
    }
    if args.dry_run:
        print(json.dumps(dry_summary, ensure_ascii=False, indent=2))
        return Path()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or _new_run_id(args.profile, args.label)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("run_id may contain only letters, numbers, dot, underscore, and hyphen")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=False, exist_ok=False)

    if str(core.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(core.REPO_ROOT))
    from src.core.dic_engine import DICEngine, DICParameters

    campaign_plan = _freeze_campaign_plan(
        run_id=run_id,
        evidence_stage=evidence_stage,
        selected_plan=selected_plan,
        full_plan=full_plan,
        settings_common=settings,
        settings_by_set=settings_by_set,
        asset_root=asset_root,
        DICEngine=DICEngine,
        DICParameters=DICParameters,
    )
    campaign_plan_path = run_dir / "challenge1_plan.json"
    _write_json_new(campaign_plan_path, campaign_plan)
    campaign_plan_sha256 = core.sha256_file(campaign_plan_path)
    support_by_set = {
        str(key): dict(value)
        for key, value in campaign_plan["supports"].items()
    }
    frame_plans = {
        int(frame["job_index"]): dict(frame) for frame in campaign_plan["frames"]
    }

    start_time = datetime.now(timezone.utc)
    code_relative = [
        *CODE_PATHS,
        str(Path(__file__).resolve().relative_to(core.REPO_ROOT)).replace("\\", "/"),
        str((core.HERE / "challenge1_core.py").relative_to(core.REPO_ROOT)).replace("\\", "/"),
        str((core.HERE / "score_challenge1.py").relative_to(core.REPO_ROOT)).replace("\\", "/"),
        str((core.HERE / "verify_assets.py").relative_to(core.REPO_ROOT)).replace("\\", "/"),
        str(core.PROTOCOL_PATH.relative_to(core.REPO_ROOT)).replace("\\", "/"),
    ]
    start_manifest = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "challenge": "1.0",
        "evidence_stage": evidence_stage,
        "started_utc": start_time.isoformat(),
        "profile": args.profile,
        "asset_root": str(asset_root),
        "profile_purpose": PROFILES[args.profile]["purpose"],
        "settings_preset": args.settings_preset,
        "settings_preset_purpose": preset.get("purpose"),
        "settings_selection_rule": preset.get("selection_rule"),
        "product_code_modified_by_this_suite": False,
        "git": git_at_start,
        "environment": _environment_provenance(),
        "code_files": _file_provenance(code_relative),
        "input_contract": _input_contract(
            archives, truth_asset_identity, asset_root
        ),
        "counts": dry_summary,
        "settings_common": settings,
        "settings_by_set": settings_by_set,
        "campaign_plan": "challenge1_plan.json",
        "campaign_plan_schema": PLAN_SCHEMA,
        "campaign_plan_sha256": campaign_plan_sha256,
        "complete_official_plan": full_plan,
        "selected_job_indices": [int(entry["job_index"]) for entry in selected_plan],
        "write_policy": "write-once run directory; existing files are never overwritten",
        "raw_integrity_contract": (
            "every successful frame records SHA-256 after its NPZ is completely written; "
            "the scorer refuses every run with a missing or mismatched digest"
        ),
    }
    _write_json_new(run_dir / "run_manifest_start.json", start_manifest)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_plan:
        grouped[str(entry["set_name"])].append(entry)

    execution_records: list[dict[str, Any]] = []
    overall_index = 0
    run_wall_start = time.perf_counter()
    for set_name in sorted(grouped, key=lambda value: (len(value), value)):
        entries = grouped[set_name]
        set_contract = settings_by_set[set_name]
        dic_settings = {
            key: value
            for key, value in set_contract.items()
            if key in settings
        }
        reference_entry = next(
            entry
            for entry in full_plan
            if entry["set_name"] == set_name and entry["is_reference_image"]
        )
        grid_contract = support_by_set[set_name]
        engine: Any | None = None
        reference_identity: dict[str, Any] | None = None
        initialization_error: dict[str, Any] | None = None
        initialization_stage = "reference_image_load"
        initialization_start = time.perf_counter()
        try:
            reference_image, reference_identity = _load_verified_image(
                reference_entry, asset_root
            )
            initialization_stage = "parameter_initialization"
            params = DICParameters(
                **dic_settings,
                update_reference=bool(set_contract["update_reference"]),
                extra={"strain_measure": str(set_contract["strain_measure"])},
            )
            initialization_stage = "engine_initialization"
            engine = DICEngine(params)
            initialization_stage = "set_reference"
            roi = grid_contract["roi_xywh"]
            engine.set_reference_image(reference_image, roi=tuple(roi) if roi else None)
            initialization_stage = "frozen_product_support_check"
            _assert_engine_matches_frozen_support(engine, grid_contract)
        except Exception as exc:
            initialization_error = {
                "execution_failure_scope": "entire_set_initialization",
                "execution_failure_stage": initialization_stage,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
                "group_initialization_wall_seconds": (
                    time.perf_counter() - initialization_start
                ),
            }

        if initialization_error is not None:
            failed_records = _failed_set_initialization_records(
                entries,
                set_contract,
                grid_contract,
                reference_identity,
                initialization_error,
                campaign_plan_sha256,
                frame_plans,
            )
            for entry, record in zip(entries, failed_records, strict=True):
                overall_index += 1
                stem = _safe_stem(entry)
                record_path = run_dir / frame_plans[int(entry["job_index"])][
                    "frame_record_json"
                ]
                _write_json_new(record_path, record)
                execution_records.append(record)
                print(
                    f"[{overall_index:03d}/{len(selected_plan):03d}] {set_name} "
                    f"{Path(str(entry['member_path'])).name}: failed "
                    f"during {initialization_stage} finite=0/"
                    f"{grid_contract['nominal_requested_subset_point_count']} requested "
                    f"(product_grid={grid_contract['product_subset_point_count']})",
                    flush=True,
                )
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    print(
                        f"warning: {set_name} engine cleanup also failed after initialization failure",
                        flush=True,
                    )
            continue

        assert engine is not None
        sequential_history_break: dict[str, Any] | None = None
        try:
            for entry in entries:
                overall_index += 1
                stem = _safe_stem(entry)
                record = _new_execution_record(
                    entry,
                    set_contract,
                    grid_contract,
                    reference_identity,
                    campaign_plan_sha256,
                    frame_plans[int(entry["job_index"])],
                )
                frame_start = time.perf_counter()
                if sequential_history_break is not None:
                    record.update(
                        execution_status="failed",
                        execution_failure_scope=(
                            "remaining_set_after_sequential_reference_failure"
                        ),
                        execution_failure_stage=(
                            "sequential_reference_history_broken_before_execution"
                        ),
                        error_type="SequentialReferenceHistoryBroken",
                        error_message=(
                            "frame was not executed because an earlier frame failure "
                            "made the sequential reference history unverifiable"
                        ),
                        reference_history_status=(
                            "not_executed_after_prior_sequential_failure"
                        ),
                        reference_history_break_frame_plan_id=(
                            sequential_history_break["frame_plan_id"]
                        ),
                        reference_history_break_job_index=(
                            sequential_history_break["job_index"]
                        ),
                    )
                    record["wall_seconds"] = 0.0
                else:
                    try:
                        image, identity = _load_verified_image(entry, asset_root)
                        result = engine.process_frame(image)
                        raw = _raw_result(engine, result)
                        observed_grid_shape = list(raw["u"].shape)
                        product_grid_shape = list(grid_contract["product_grid_shape"])
                        if observed_grid_shape != product_grid_shape:
                            raise RuntimeError(
                                "product result grid disagrees with the frozen product grid: "
                                f"expected={product_grid_shape}, observed={observed_grid_shape}"
                            )
                        product_point_count = int(
                            grid_contract["product_subset_point_count"]
                        )
                        if int(raw["u"].size) != product_point_count:
                            raise RuntimeError(
                                "product raw point count disagrees with its grid contract: "
                                f"expected={product_point_count}, observed={raw['u'].size}"
                            )
                        observed_coordinate_sha256 = core.coordinate_sha256(
                            raw["ref_x"], raw["ref_y"]
                        )
                        expected_coordinate_sha256 = str(
                            grid_contract["product_grid"][
                                "reference_coordinate_sha256"
                            ]
                        )
                        if observed_coordinate_sha256 != expected_coordinate_sha256:
                            raise RuntimeError(
                                "raw reference coordinates differ from frozen campaign support"
                            )
                        frame_plan = frame_plans[int(entry["job_index"])]
                        if identity["observed_pixel_sha256"] != frame_plan[
                            "expected_pixel_sha256"
                        ]:
                            raise RuntimeError(
                                "loaded input pixel hash differs from frozen frame plan"
                            )
                        raw_path = run_dir / frame_plan["raw_npz"]
                        profile_path = run_dir / frame_plan["profile_json"]
                        _write_json_new(profile_path, core.make_profiles(raw))
                        raw_sha256 = _write_npz_new(raw_path, raw)
                        valid_point_count = int(
                            (np.isfinite(raw["u"]) & np.isfinite(raw["v"])).sum()
                        )
                        nominal_point_count = int(
                            grid_contract["nominal_requested_subset_point_count"]
                        )
                        coverage = _coverage_accounting(
                            nominal_point_count,
                            product_point_count,
                            valid_point_count,
                        )
                        record.update(
                            execution_status="success",
                            image_identity=identity,
                            raw_npz=str(raw_path.relative_to(run_dir)).replace("\\", "/"),
                            raw_npz_sha256=raw_sha256,
                            profile_json=str(profile_path.relative_to(run_dir)).replace("\\", "/"),
                            backend_name=engine.backend_name,
                            grid_shape=observed_grid_shape,
                            product_reference_coordinate_sha256=(
                                observed_coordinate_sha256
                            ),
                            **coverage,
                            planned_subset_point_count=nominal_point_count,
                            valid_subset_point_count=valid_point_count,
                            failed_subset_point_count=(
                                nominal_point_count - valid_point_count
                            ),
                        )
                        if set_contract["reference_policy"] == "sequential":
                            record["reference_history_status"] = "advanced_as_planned"
                    except Exception as exc:  # preserve failure in denominator
                        record.update(
                            execution_status="failed",
                            execution_failure_scope="single_frame",
                            execution_failure_stage="process_frame_or_output_capture",
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            traceback=traceback.format_exc(),
                        )
                        if set_contract["reference_policy"] == "sequential":
                            record["reference_history_status"] = (
                                "broken_by_frame_execution_failure"
                            )
                            sequential_history_break = {
                                "frame_plan_id": record["frame_plan_id"],
                                "job_index": int(record["job_index"]),
                            }
                    record["wall_seconds"] = time.perf_counter() - frame_start
                record_path = run_dir / frame_plans[int(entry["job_index"])][
                    "frame_record_json"
                ]
                _write_json_new(record_path, record)
                execution_records.append(record)
                finite = int(record.get("finite_subset_point_count", 0))
                nominal = int(record.get("nominal_requested_subset_point_count", 0))
                product = int(record.get("product_subset_point_count", 0))
                valid_text = (
                    f" finite={finite}/{nominal} requested"
                    f" ({finite}/{product} product)"
                    if nominal
                    else ""
                )
                print(
                    f"[{overall_index:03d}/{len(selected_plan):03d}] {set_name} "
                    f"{Path(str(entry['member_path'])).name}: {record['execution_status']} "
                    f"{record['wall_seconds']:.2f}s{valid_text}",
                    flush=True,
                )
        finally:
            try:
                engine.close()
            except Exception:
                print(f"warning: {set_name} engine cleanup failed", flush=True)

    success_count = sum(record["execution_status"] == "success" for record in execution_records)
    failure_count = len(execution_records) - success_count
    comparison_records = [record for record in execution_records if not record["is_reference_image"]]
    comparison_success = sum(record["execution_status"] == "success" for record in comparison_records)
    all_coverage = _aggregate_coverage(execution_records)
    comparison_coverage = _aggregate_coverage(comparison_records)
    planned_coverage = campaign_plan["coverage_accounting"]
    for key in (
        "nominal_requested_subset_point_count",
        "product_subset_point_count",
        "image_edge_preexcluded_subset_point_count",
    ):
        if int(all_coverage[key]) != int(planned_coverage[key]):
            raise RuntimeError(
                f"execution coverage {key} differs from frozen campaign plan"
            )
    execution_index = {
        "schema": EXECUTION_INDEX_SCHEMA,
        "run_id": run_id,
        "campaign_plan": "challenge1_plan.json",
        "campaign_plan_schema": PLAN_SCHEMA,
        "campaign_plan_sha256": campaign_plan_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "planned_job_count": len(selected_plan),
        "success_job_count": success_count,
        "failure_job_count": failure_count,
        "planned_comparison_count": len(comparison_records),
        "success_comparison_count": comparison_success,
        "failure_comparison_count": len(comparison_records) - comparison_success,
        "coverage_metric_definitions": {
            "requested_range_finite_density": (
                "finite subset centers divided by the nominal ROI/subset/step request; "
                "larger is better"
            ),
            "geometric_retention_ratio": (
                "product-grid centers divided by the nominal request; larger is better"
            ),
            "product_grid_success_ratio": (
                "finite subset centers divided by product-grid centers; larger is better"
            ),
            "image_edge_preexcluded_subset_point_count": (
                "nominal requested count minus the measured product-grid count before target "
                "analysis; zero when the backend keeps edge points and returns failures as NaN"
            ),
            "product_invalid_subset_point_count": (
                "product-grid centers whose returned u or v displacement is not finite"
            ),
            "unavailable_subset_point_count": (
                "preanalysis product-support deficit plus product-grid invalid centers"
            ),
        },
        **all_coverage,
        "comparison_coverage": comparison_coverage,
        # Compatibility aliases use the nominal user request.  Raw
        # integrity is checked against product_subset_point_count above.
        "planned_subset_point_count": all_coverage[
            "nominal_requested_subset_point_count"
        ],
        "valid_subset_point_count": all_coverage["finite_subset_point_count"],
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
        "records": execution_records,
    }
    _write_json_new(run_dir / "execution_index.json", execution_index)

    scoring_error: dict[str, str] | None = None
    score_path: str | None = None
    try:
        from score_challenge1 import score_run_directory

        score_output = score_run_directory(
            run_dir,
            asset_root=asset_root,
            _runner_pre_final=True,
        )
        score_path = str(score_output.relative_to(run_dir)).replace("\\", "/")
    except Exception as exc:
        scoring_error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    end_time = datetime.now(timezone.utc)
    end_code_files = _file_provenance(code_relative)
    start_hashes = {record["relative_path"]: record["sha256"] for record in start_manifest["code_files"]}
    end_hashes = {record["relative_path"]: record["sha256"] for record in end_code_files}
    changed_during_run = sorted(
        path for path in set(start_hashes) | set(end_hashes) if start_hashes.get(path) != end_hashes.get(path)
    )
    _, truth_identity_at_completion = core.load_official_truth_with_identity(
        asset_root, catalog
    )
    input_contract_at_completion = _input_contract(
        _archive_verification(catalog, asset_root),
        truth_identity_at_completion,
        asset_root,
    )
    input_contract_unchanged = (
        _canonical_sha256(start_manifest["input_contract"])
        == _canonical_sha256(input_contract_at_completion)
    )
    git_at_completion = _git_provenance()
    publication_final_integrity_valid: bool | None = (
        None
        if evidence_stage != "publication_final"
        else bool(
            not changed_during_run
            and input_contract_unchanged
            and _publication_git_unchanged(git_at_start, git_at_completion)
        )
    )
    final_manifest = {
        **{key: value for key, value in start_manifest.items() if key not in {"complete_official_plan"}},
        "completed_utc": end_time.isoformat(),
        "elapsed_wall_seconds": time.perf_counter() - run_wall_start,
        "git_at_completion": git_at_completion,
        "code_files_at_completion": end_code_files,
        "code_unchanged_during_run": not changed_during_run,
        "code_files_changed_during_run": changed_during_run,
        "input_contract_at_completion": input_contract_at_completion,
        "input_contract_unchanged_during_run": input_contract_unchanged,
        "completion": {
            "planned_job_count": len(selected_plan),
            "success_job_count": success_count,
            "failure_job_count": failure_count,
            "planned_comparison_count": len(comparison_records),
            "success_comparison_count": comparison_success,
            "failure_comparison_count": len(comparison_records) - comparison_success,
            "coverage": all_coverage,
            "comparison_coverage": comparison_coverage,
            "campaign_plan_sha256": campaign_plan_sha256,
            "planned_subset_point_count": execution_index["planned_subset_point_count"],
            "valid_subset_point_count": execution_index["valid_subset_point_count"],
            "failed_subset_point_count": execution_index["failed_subset_point_count"],
            "planned_comparison_subset_point_count": execution_index[
                "planned_comparison_subset_point_count"
            ],
            "valid_comparison_subset_point_count": execution_index[
                "valid_comparison_subset_point_count"
            ],
            "failed_comparison_subset_point_count": execution_index[
                "failed_comparison_subset_point_count"
            ],
            "status_counts": dict(Counter(record["execution_status"] for record in execution_records)),
            "scoring_completed": scoring_error is None,
            "reproducibility_status": (
                "single_captured_code_state" if not changed_during_run else "invalid_mixed_code_state"
            ),
            "score_summary": score_path,
            "scoring_error": scoring_error,
            "publication_final_integrity_valid": publication_final_integrity_valid,
        },
    }
    _write_json_new(run_dir / "run_manifest.json", final_manifest)
    print(f"run_dir={run_dir}", flush=True)
    print(
        f"completed: success={success_count}/{len(selected_plan)}, "
        f"comparisons={comparison_success}/{len(comparison_records)}, "
        f"elapsed={final_manifest['elapsed_wall_seconds']:.1f}s",
        flush=True,
    )
    if scoring_error is not None:
        raise RuntimeError(f"raw execution completed but scoring failed: {scoring_error['message']}")
    if evidence_stage == "publication_final" and not publication_final_integrity_valid:
        raise RuntimeError(
            "publication_final became invalid because Git or captured source hashes changed"
        )
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--profile", choices=sorted(PROFILES), default="pilot")
    parser.add_argument(
        "--evidence-stage",
        choices=EVIDENCE_STAGES,
        default="development_pilot",
        help="publication_final additionally requires one clean, unchanged Git commit",
    )
    parser.add_argument(
        "--settings-preset",
        default="common",
        help="SHINARI analysis preset; see the bundled protocol for the settings selected for each image set",
    )
    parser.add_argument(
        "--sets",
        help="comma-separated subset of sample1..sample17 (3b and 11b included); default is all 19 sets",
    )
    parser.add_argument(
        "--max-frames-per-set",
        type=int,
        help="limit TIFFs per selected set; fixed-reference sets are sampled evenly, sequential sets cannot be subsampled, and the full profile rejects this option",
    )
    parser.add_argument("--n-workers", type=int, default=0, help="0 uses product hardware auto-detection")
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=core.OFFICIAL_ROOT,
        help=(
            "root containing challenge_1 official ZIPs and standalone truth files; "
            "TIFF/XLSX/MAT members are read directly from verified archives"
        ),
    )
    parser.add_argument(
        "--output-root",
        default=str(core.HERE / "work" / "runs"),
        help="write-once run directories are created here",
    )
    parser.add_argument("--run-id", help="explicit unique output directory name")
    parser.add_argument("--label", help="short label embedded in an automatically generated run id")
    parser.add_argument("--dry-run", action="store_true", help="verify inputs and print counts without DIC")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
