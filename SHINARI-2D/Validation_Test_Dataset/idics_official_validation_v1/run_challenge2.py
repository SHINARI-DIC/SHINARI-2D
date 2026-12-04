#!/usr/bin/env python3
"""Run SHINARI DIC on the official iDICs Challenge 2.0 star images.

Settings and nominal evaluation counts are SHINARI choices defined in
``challenge2_definition.py``. Selected star/subset/pairs are declared before
analysis in ``campaign_plan.json``; outputs are written once below ``work/runs``.
Pair-analysis failures receive records and remain in the planned count.
Input verification errors stop the run. ``publication_final`` requires a clean
Git commit; ``development_pilot`` is the default evidence stage.
"""

from __future__ import annotations

import argparse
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
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
import scipy
import tifffile


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from challenge2_definition import (  # noqa: E402
    PAIR_NOISE,
    PAIR_SPATIAL,
    SCHEMA_VERSION,
    STARS,
    STRAIN_PROFILES,
    SUBSET_SIZES,
    StarDefinition,
    default_asset_root,
    default_runs_root,
    freeze_job_evaluation_support,
    horizontal_evaluation_support,
    planned_jobs,
    validate_horizontal_evaluation_support,
)
from src.core.dic_engine import DICEngine, DICParameters  # noqa: E402
from src.core.correction import (  # noqa: E402
    CorrectionParameters,
    apply_correction_to_result,
    detect_outliers_nmt,
)
from src.version import __version__ as SHINARI_VERSION  # noqa: E402
from verify_assets import load_catalog, pixel_sha256, sha256_file  # noqa: E402


PLAN_SCHEMA = "shinari/idics-challenge2-campaign-plan/3"
PAIR_SCHEMA = "shinari/idics-challenge2-raw-pair/4"
SUMMARY_SCHEMA = "shinari/idics-challenge2-run-summary/2"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
EVIDENCE_STAGES = ("development_pilot", "publication_final")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _write_npz_new(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _git_value(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def environment_record(evidence_stage: str = "development_pilot") -> dict[str, Any]:
    status = _git_value("status", "--porcelain=v1")
    tracked_diff = _git_value("diff", "--binary", "HEAD", "--")
    source_paths = (
        REPO_ROOT / "src" / "core" / "dic_engine.py",
        REPO_ROOT / "src" / "core" / "correction.py",
        REPO_ROOT / "src" / "core" / "progressive_dic.py",
        REPO_ROOT / "src" / "version.py",
    )
    validation_paths = (
        HERE / "challenge2_definition.py",
        HERE / "run_challenge2.py",
        HERE / "score_challenge2.py",
    )
    return {
        "evidence_stage": evidence_stage,
        "captured_utc": _utc_now(),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "opencv_version": cv2.__version__,
        "tifffile_version": tifffile.__version__,
        "shinari_version": SHINARI_VERSION,
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_status_readable": status is not None,
        "git_dirty": bool(status) if status is not None else None,
        "git_status_sha256": (
            _sha256_bytes(status.encode("utf-8")) if status is not None else None
        ),
        "git_tracked_diff_readable": tracked_diff is not None,
        "git_tracked_diff_sha256": (
            _sha256_bytes(tracked_diff.encode("utf-8"))
            if tracked_diff is not None
            else None
        ),
        "analysis_source_sha256": {
            str(path.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_file(path)
            for path in source_paths
        },
        "validation_source_sha256": {
            path.name: sha256_file(path) for path in validation_paths
        },
        "source_catalog_sha256": sha256_file(HERE / "source_catalog.json"),
    }


def _require_publication_final_git(environment: dict[str, Any]) -> None:
    if not environment.get("git_commit"):
        raise RuntimeError("publication_final requires a readable Git HEAD commit")
    if not environment.get("git_status_readable"):
        raise RuntimeError("publication_final requires a readable Git status")
    if environment.get("git_dirty") is not False:
        raise RuntimeError(
            "publication_final requires a clean Git worktree, including no untracked files"
        )


def _catalog_star_assets(asset_root: Path) -> dict[int, dict[str, Any]]:
    catalog = load_catalog(HERE / "source_catalog.json")
    by_set_id = {asset["set_id"]: asset for asset in catalog["assets"]}
    result: dict[int, dict[str, Any]] = {}
    for number, star in STARS.items():
        asset = by_set_id.get(star.set_id)
        if asset is None:
            raise RuntimeError(f"source catalog has no entry for Star {number}")
        if asset["relative_archive_path"] != star.archive_relative_path:
            raise RuntimeError(f"Star {number} archive path differs from source catalog")
        archive = asset_root.joinpath(*PurePosixPath(star.archive_relative_path).parts)
        if not archive.is_file():
            raise FileNotFoundError(f"official Star {number} archive is missing: {archive}")
        if archive.stat().st_size != asset["archive_bytes"]:
            raise RuntimeError(f"official Star {number} archive byte count differs")
        if sha256_file(archive) != asset["archive_sha256"]:
            raise RuntimeError(f"official Star {number} archive SHA-256 differs")
        result[number] = {"catalog": asset, "archive": archive.resolve()}
    return result


def _official_archive_records(
    star_assets: dict[int, dict[str, Any]], stars: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    return {
        str(number): {
            "path": str(star_assets[number]["archive"]),
            "bytes": star_assets[number]["catalog"]["archive_bytes"],
            "sha256": star_assets[number]["catalog"]["archive_sha256"],
        }
        for number in stars
    }


def _official_member_records(
    star_assets: dict[int, dict[str, Any]], stars: tuple[int, ...]
) -> dict[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for number in stars:
        star = STARS[number]
        asset = star_assets[number]["catalog"]
        members: dict[str, dict[str, Any]] = {}
        for pair, member_name in (
            ("reference", star.reference_member),
            (PAIR_SPATIAL, star.deformed_member),
            (PAIR_NOISE, star.noise_member),
        ):
            if member_name is None:
                continue
            member = _member_catalog(asset, member_name)
            members[pair] = {
                "member": member["path"],
                "decoded_shape": member["shape"],
                "decoded_dtype": member["dtype"],
                "decoded_pixel_sha256": member["pixel_sha256"],
            }
        records[str(number)] = members
    return records


def _planned_jobs_with_workers(
    stars: tuple[int, ...],
    subsets: tuple[int, ...],
    strain_profile: str,
    n_workers: int,
) -> list[dict[str, Any]]:
    if n_workers < 0:
        raise ValueError("n-workers must be zero or positive")
    jobs = planned_jobs(stars, subsets, strain_profile)
    for job in jobs:
        job["settings"] = {**job["settings"], "n_workers": int(n_workers)}
    return jobs


def _freeze_jobs_with_product_support(
    jobs: list[dict[str, Any]],
    reference_images: dict[int, np.ndarray],
) -> list[dict[str, Any]]:
    """Measure each reference grid before analyzing targets.

    POI (point of interest) denotes a subset center. Nominal counts follow the
    SHINARI evaluation geometry; product-grid exclusions are recorded separately.
    """

    for job in jobs:
        star = STARS[int(job["star"])]
        subset_size = int(job["subset_size"])
        settings = job["settings"]
        reference = reference_images[star.star]
        roi, analysis_rows = central_row_roi(
            star,
            subset_size,
            settings.get("strain_profile", "affine"),
        )
        engine = DICEngine(_dic_parameters(settings))
        try:
            engine.set_reference_image(reference, roi=roi)
            backend = engine._backend
            poi0 = getattr(backend, "_poi0", None)
            grid_shape = getattr(backend, "_grid_shape", None)
            if poi0 is None or grid_shape is None:
                raise RuntimeError(
                    "product backend did not expose its reference POI grid during support freeze"
                )
            observed_shape = tuple(int(value) for value in grid_shape)
            if len(observed_shape) != 2 or observed_shape[0] != analysis_rows:
                raise RuntimeError(
                    "product support probe returned an unexpected row count: "
                    f"{observed_shape}"
                )
            points = np.asarray(poi0, dtype=np.float64)
            expected_shape = (analysis_rows * observed_shape[1], 2)
            if points.shape != expected_shape:
                raise RuntimeError(
                    "product support probe POI array shape differs: "
                    f"{points.shape}, expected {expected_shape}"
                )
            grid = points.reshape(analysis_rows, observed_shape[1], 2)
            central_x = grid[analysis_rows // 2, :, 0]
            if not np.all(grid[:, :, 0] == central_x[None, :]):
                raise RuntimeError("product support probe x coordinates differ between rows")
            freeze_job_evaluation_support(job, central_x)
            if int(job["planned_point_count_per_pair"]) != int(
                job["evaluation_support"][
                    "nominal_roi_subset_point_count_per_pair"
                ]
            ):
                raise RuntimeError("nominal denominator changed during product support freeze")
            job["product_support_probe"] = {
                "backend": engine.backend_name,
                "grid_shape": list(observed_shape),
                "analysis_rows": analysis_rows,
                "coordinate_source": "opencv_backend._poi0",
                "measured_before_target_analysis": True,
                "resolved_worker_count": int(backend._resolve_workers()),
            }
        finally:
            engine.close()
    return jobs


def _member_catalog(asset: dict[str, Any], member_name: str) -> dict[str, Any]:
    matches = [member for member in asset["members"] if member["path"] == member_name]
    if len(matches) != 1 or matches[0].get("kind") != "tiff":
        raise RuntimeError(f"TIFF member is not uniquely catalogued: {member_name}")
    return matches[0]


def load_official_image(
    archive: Path,
    asset: dict[str, Any],
    member_name: str,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    member = _member_catalog(asset, member_name)
    with zipfile.ZipFile(archive, "r") as zipped:
        payload = zipped.read(member_name)
    image = tifffile.imread(io.BytesIO(payload))
    if image.shape != expected_shape:
        raise RuntimeError(
            f"decoded image shape differs for {member_name}: {image.shape}"
        )
    if list(image.shape) != member["shape"] or str(image.dtype) != member["dtype"]:
        raise RuntimeError(f"decoded image shape/dtype differs from catalog: {member_name}")
    observed_pixel_sha = pixel_sha256(image)
    if observed_pixel_sha != member["pixel_sha256"]:
        raise RuntimeError(f"decoded image pixel SHA-256 differs: {member_name}")
    return image, {
        "archive_path": str(archive),
        "archive_sha256": asset["archive_sha256"],
        "member": member_name,
        "member_uncompressed_bytes": len(payload),
        "member_bytes_sha256": _sha256_bytes(payload),
        "decoded_shape": list(image.shape),
        "decoded_dtype": str(image.dtype),
        "decoded_pixel_sha256": observed_pixel_sha,
    }


def _dic_parameters(settings: dict[str, Any]) -> DICParameters:
    return DICParameters(
        method=settings["method"],
        subset_size=settings["subset_size"],
        step_size=settings["step_size"],
        search_range=settings["search_range"],
        update_reference=settings["update_reference"],
        global_motion_comp=settings["global_motion_comp"],
        adaptive_reference=settings["adaptive_reference"],
        subpixel_method=settings["subpixel_method"],
        icgn_shape=settings["icgn_shape"],
        icgn_max_iter=settings["icgn_max_iter"],
        icgn_conv_tol=settings["icgn_conv_tol"],
        icgn_reject_zncc=settings["icgn_reject_zncc"],
        icgn_interp=settings["icgn_interp"],
        icgn_fallback=settings["icgn_fallback"],
        icgn_seed_retry=settings["icgn_seed_retry"],
        icgn_seed_retry_max_dev=settings["icgn_seed_retry_max_dev"],
        strain_source=settings["strain_source"],
        displacement_smoothing_sigma=settings["displacement_smoothing_sigma"],
        strain_window=settings["strain_window"],
        disp_reg_lambda=settings["disp_reg_lambda"],
        preprocess_blur_sigma=settings["preprocess_blur_sigma"],
        preprocess_clahe=settings["preprocess_clahe"],
        preprocess_static_layer=settings["preprocess_static_layer"],
        n_workers=settings["n_workers"],
        use_gpu=settings["use_gpu"],
        extra={"strain_measure": settings["strain_measure"]},
    )


def _pair_member(star: StarDefinition, pair: str) -> str:
    if pair == PAIR_SPATIAL:
        return star.deformed_member
    if pair == PAIR_NOISE and star.noise_member is not None:
        return star.noise_member
    raise ValueError(f"Star {star.star} has no planned pair {pair!r}")


def central_row_roi(
    star: StarDefinition,
    subset_size: int,
    strain_profile: str,
) -> tuple[tuple[int, int, int, int], int]:
    """Return the region of interest (ROI) and its number of subset-center rows.

    The affine profile uses one row. The grid5 profile uses five rows to support
    strain differentiation; the central row supplies the scored values.
    """

    use_grid5 = strain_profile == "grid5"
    analysis_rows = 5 if use_grid5 else 1
    half = subset_size // 2
    center_y = star.height_px // 2
    first_analysis_y = center_y - analysis_rows // 2
    roi = (
        0,
        first_analysis_y - half,
        star.width_px,
        subset_size + analysis_rows - 1,
    )
    return roi, analysis_rows


def analyze_pair(
    star: StarDefinition,
    pair: str,
    subset_size: int,
    settings: dict[str, Any],
    evaluation_support: dict[str, Any],
    reference: np.ndarray,
    target: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    roi, analysis_rows = central_row_roi(
        star, subset_size, settings.get("strain_profile", "affine")
    )
    engine = DICEngine(_dic_parameters(settings))
    try:
        started = time.perf_counter()
        engine.set_reference_image(reference, roi=roi)
        backend = engine._backend
        poi0 = getattr(backend, "_poi0", None)
        grid_shape = getattr(backend, "_grid_shape", None)
        if poi0 is None or grid_shape is None:
            raise RuntimeError("product backend did not expose its reference POI grid")
        support = validate_horizontal_evaluation_support(
            star,
            subset_size,
            settings,
            evaluation_support,
        )
        expected_points = int(support["product_grid_point_count_per_pair"])
        if tuple(grid_shape) != (analysis_rows, expected_points):
            raise RuntimeError(
                "ordinary ROI produced grid "
                f"{grid_shape}, expected {(analysis_rows, expected_points)}"
            )
        reference_points = np.asarray(poi0, dtype=np.float64)
        if reference_points.shape != (analysis_rows * expected_points, 2):
            raise RuntimeError(f"backend _poi0 shape differs: {reference_points.shape}")
        observed_reference_grid = reference_points.reshape(
            analysis_rows, expected_points, 2
        )
        observed_support = horizontal_evaluation_support(
            star,
            subset_size,
            settings,
            observed_reference_grid[analysis_rows // 2, :, 0],
        )
        if observed_support != support:
            raise RuntimeError(
                "product reference grid changed after campaign support was frozen"
            )
        result = engine.process_frame(target)
        corrected_result = None
        nmt_mask = None
        if settings.get("nmt_enabled"):
            correction_params = CorrectionParameters(
                enabled=True,
                outlier_threshold=settings["nmt_outlier_threshold"],
                epsilon_px=settings["nmt_epsilon_px"],
                polyfit_window=settings["nmt_polyfit_window"],
                polyfit_degree=settings["nmt_polyfit_degree"],
                mode=settings["nmt_mode"],
            )
            nmt_mask = detect_outliers_nmt(
                result.u,
                result.v,
                threshold=correction_params.outlier_threshold,
                epsilon=correction_params.epsilon_px,
            )
            corrected_result = apply_correction_to_result(
                result,
                correction_params,
                step_size=settings["step_size"],
                displacement_smoothing_sigma=settings[
                    "displacement_smoothing_sigma"
                ],
                strain_window=settings["strain_window"],
                disp_reg_lambda=settings["disp_reg_lambda"],
                measure=settings["strain_measure"],
            )
        elapsed = time.perf_counter() - started
        middle = analysis_rows // 2
        ref_grid = observed_reference_grid
        ref_x = ref_grid[middle : middle + 1, :, 0]
        ref_y = ref_grid[middle : middle + 1, :, 1]
        def central_row(value: np.ndarray) -> np.ndarray:
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (analysis_rows, expected_points):
                raise RuntimeError(f"product result shape differs: {array.shape}")
            return array[middle : middle + 1, :]

        def full_grid(value: np.ndarray) -> np.ndarray:
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (analysis_rows, expected_points):
                raise RuntimeError(f"product result shape differs: {array.shape}")
            return array

        arrays = {
            "ref_x": ref_x,
            "ref_y": ref_y,
            "tracked_x": central_row(result.grid_x),
            "tracked_y": central_row(result.grid_y),
            "u": central_row(result.u),
            "v": central_row(result.v),
            "correlation_zncc": central_row(result.correlation),
            "eyy": central_row(result.eyy),
        }
        if analysis_rows == 5:
            arrays.update(
                {
                    "ref_x_grid5": ref_grid[:, :, 0],
                    "ref_y_grid5": ref_grid[:, :, 1],
                    "tracked_x_grid5": full_grid(result.grid_x),
                    "tracked_y_grid5": full_grid(result.grid_y),
                    "u_grid5": full_grid(result.u),
                    "v_grid5": full_grid(result.v),
                    "correlation_zncc_grid5": full_grid(result.correlation),
                }
            )
        if result.affine_dvdy is None:
            arrays["affine_dvdy"] = np.full_like(arrays["eyy"], np.nan)
        else:
            arrays["affine_dvdy"] = central_row(result.affine_dvdy)
        if corrected_result is not None and nmt_mask is not None:
            arrays.update(
                {
                    "u_nmt": central_row(corrected_result.u),
                    "v_nmt": central_row(corrected_result.v),
                    "eyy_nmt": central_row(corrected_result.eyy),
                    "nmt_outlier_mask": central_row(nmt_mask).astype(np.uint8),
                }
            )
            if analysis_rows == 5:
                arrays.update(
                    {
                        "u_nmt_grid5": full_grid(corrected_result.u),
                        "v_nmt_grid5": full_grid(corrected_result.v),
                        "nmt_outlier_mask_grid5": full_grid(nmt_mask).astype(np.uint8),
                    }
                )
        for name, value in arrays.items():
            expected_shape = (
                (analysis_rows, expected_points)
                if name.endswith("_grid5")
                else (1, expected_points)
            )
            if value.shape != expected_shape:
                raise RuntimeError(f"product result {name} shape differs: {value.shape}")
        if (star.quantity == "strain" and settings["strain_profile"] == "affine"
                and not result.strain_from_affine):
            raise RuntimeError(
                "strain Star did not return IC-GN affine-source strain"
            )
        if (star.quantity == "strain" and settings["strain_profile"] == "grid5"
                and result.strain_from_affine):
            raise RuntimeError("grid5 strain unexpectedly came from IC-GN affine gradients")
        return arrays, {
            "roi_xywh": list(roi),
            "analysis_grid_rows": analysis_rows,
            "saved_central_grid_row": middle,
            "backend": engine.backend_name,
            "coordinate_source": "opencv_backend._poi0",
            "truth_period_coordinate": "ref_x_plus_one_not_tracked_x",
            "grid_shape": list(grid_shape),
            "nominal_roi_subset_point_count": int(
                support["nominal_roi_subset_point_count_per_pair"]
            ),
            "product_grid_point_count": expected_points,
            "preanalysis_image_edge_excluded_point_count": int(
                support[
                    "preanalysis_image_edge_excluded_point_count_per_pair"
                ]
            ),
            "elapsed_seconds": elapsed,
            "resolved_worker_count": int(getattr(backend, "_n_workers", 1)),
            "strain_from_affine": bool(result.strain_from_affine),
            "nmt_applied": corrected_result is not None,
            "full_grid_displacement_saved": analysis_rows == 5,
            "full_grid_saved_row_count": analysis_rows if analysis_rows == 5 else 0,
            "nmt_total_outlier_count": (
                int(np.count_nonzero(nmt_mask)) if nmt_mask is not None else 0
            ),
            "nmt_saved_central_outlier_count": (
                int(np.count_nonzero(arrays["nmt_outlier_mask"]))
                if "nmt_outlier_mask" in arrays
                else 0
            ),
        }
    finally:
        engine.close()


def run_pair(
    run_dir: Path,
    plan_sha256: str,
    environment: dict[str, Any],
    asset_info: dict[str, Any],
    star: StarDefinition,
    job: dict[str, Any],
    pair: str,
    reference: np.ndarray,
    reference_record: dict[str, Any],
    target: np.ndarray,
    target_record: dict[str, Any],
) -> dict[str, Any]:
    pair_dir = run_dir / "raw" / job["job_id"] / pair
    record_path = pair_dir / "record.json"
    array_path = pair_dir / "field.npz"
    if record_path.exists() or array_path.exists():
        raise FileExistsError(f"write-once pair output already exists: {pair_dir}")
    base_record: dict[str, Any] = {
        "schema": PAIR_SCHEMA,
        "campaign_plan_sha256": plan_sha256,
        "job_id": job["job_id"],
        "star": star.star,
        "quantity": star.quantity,
        "pair": pair,
        "subset_size": job["subset_size"],
        "planned_point_count": job["planned_point_count_per_pair"],
        "product_grid_point_count": job["product_grid_point_count_per_pair"],
        "evaluation_support": job["evaluation_support"],
        "settings": job["settings"],
        "environment": environment,
        "official_archive": {
            "path": str(asset_info["archive"]),
            "sha256": asset_info["catalog"]["archive_sha256"],
            "bytes": asset_info["catalog"]["archive_bytes"],
        },
        "inputs": {"reference": reference_record, "target": target_record},
    }
    try:
        arrays, analysis = analyze_pair(
            star,
            pair,
            int(job["subset_size"]),
            job["settings"],
            job["evaluation_support"],
            reference,
            target,
        )
        _write_npz_new(array_path, arrays)
        record = {
            **base_record,
            "status": "completed",
            "completed_utc": _utc_now(),
            "analysis": analysis,
            "field_file": str(array_path.resolve()),
            "field_file_sha256": sha256_file(array_path),
            "array_sha256": {
                name: _array_sha256(value) for name, value in arrays.items()
            },
        }
    except Exception as exc:
        record = {
            **base_record,
            "status": "failed",
            "completed_utc": _utc_now(),
            "failure": {
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }
    _write_json_new(record_path, record)
    return record


def run_campaign(
    *,
    asset_root: Path,
    runs_root: Path,
    run_id: str,
    stars: tuple[int, ...],
    subsets: tuple[int, ...],
    strain_profile: str,
    evidence_stage: str = "development_pilot",
    n_workers: int = 0,
) -> Path:
    if evidence_stage not in EVIDENCE_STAGES:
        raise ValueError(f"unknown evidence stage: {evidence_stage!r}")
    if RUN_ID_RE.fullmatch(run_id) is None:
        raise ValueError("run-id must use 1-80 ASCII letters, digits, dot, underscore, or hyphen")
    environment = environment_record(evidence_stage)
    if evidence_stage == "publication_final":
        _require_publication_final_git(environment)
    run_dir = (runs_root / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    star_assets = _catalog_star_assets(asset_root.resolve())
    reference_inputs: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
    for star_number in stars:
        star = STARS[star_number]
        info = star_assets[star.star]
        reference_inputs[star.star] = load_official_image(
            info["archive"],
            info["catalog"],
            star.reference_member,
            star.expected_shape,
        )
    jobs = _planned_jobs_with_workers(stars, subsets, strain_profile, n_workers)
    _freeze_jobs_with_product_support(
        jobs,
        {number: value[0] for number, value in reference_inputs.items()},
    )
    plan = {
        "schema": PLAN_SCHEMA,
        "definition_schema": SCHEMA_VERSION,
        "evidence_stage": evidence_stage,
        "created_utc": _utc_now(),
        "run_id": run_id,
        "run_directory": str(run_dir),
        "asset_root": str(asset_root.resolve()),
        "environment": environment,
        "selected_stars": list(stars),
        "selected_subsets": list(subsets),
        "strain_profile": strain_profile,
        "requested_worker_count": int(n_workers),
        "worker_count_interpretation": "0 requests product hardware auto-detection; each raw pair records the resolved count",
        "strain_evidence_classification": (
            "publication_primary_candidate_standard_grid_differentiation"
            if strain_profile == "grid5"
            else "research_preview_icgn_affine_source"
        ),
        "full_official_star_selection": set(stars) == set(STARS),
        "full_official_subset_selection": set(subsets) == set(SUBSET_SIZES),
        "planned_job_count": len(jobs),
        "planned_pair_count": sum(len(job["pairs"]) for job in jobs),
        "planned_point_count": sum(
            job["planned_point_count_per_pair"] * len(job["pairs"])
            for job in jobs
        ),
        "point_support_accounting": {
            "counting_scope": (
                "scored central row across image pairs; five stored rows are used "
                "for strain derivation and are not five independent MEI points"
            ),
            "nominal_roi_subset_point_count": sum(
                job["evaluation_support"][
                    "nominal_roi_subset_point_count_per_pair"
                ]
                * len(job["pairs"])
                for job in jobs
            ),
            "product_grid_point_count": sum(
                job["product_grid_point_count_per_pair"] * len(job["pairs"])
                for job in jobs
            ),
            "preanalysis_image_edge_excluded_point_count": sum(
                job["evaluation_support"][
                    "preanalysis_image_edge_excluded_point_count_per_pair"
                ]
                * len(job["pairs"])
                for job in jobs
            ),
            "exclusion_reason": (
                "any nominal centers absent from the product grid measured before "
                "target analysis stay in the nominal denominator and are never "
                "counted as valid DIC points"
            ),
            "support_policy": (
                "product grid measured from backend reference POIs before target "
                "analysis; no search-margin count is predicted by the validator"
            ),
        },
        "stars": {str(number): STARS[number].as_record() for number in stars},
        "official_input_archives": _official_archive_records(star_assets, stars),
        "official_input_members": _official_member_records(star_assets, stars),
        "jobs": jobs,
    }
    plan_path = run_dir / "campaign_plan.json"
    _write_json_new(plan_path, plan)
    plan_sha256 = sha256_file(plan_path)

    records: list[dict[str, Any]] = []
    campaign_started = time.perf_counter()
    for job in jobs:
        star = STARS[int(job["star"])]
        info = star_assets[star.star]
        reference, reference_record = reference_inputs[star.star]
        for pair in job["pairs"]:
            target_member = _pair_member(star, pair)
            target, target_record = load_official_image(
                info["archive"],
                info["catalog"],
                target_member,
                star.expected_shape,
            )
            print(
                f"RUN {job['job_id']} {pair}: nominal "
                f"{job['planned_point_count_per_pair']} points; product grid "
                f"{job['product_grid_point_count_per_pair']}; image-edge exclusions "
                f"{job['evaluation_support']['preanalysis_image_edge_excluded_point_count_per_pair']}",
                flush=True,
            )
            record = run_pair(
                run_dir,
                plan_sha256,
                environment,
                info,
                star,
                job,
                pair,
                reference,
                reference_record,
                target,
                target_record,
            )
            records.append(record)
            print(
                f"  {record['status']}"
                + (
                    f" in {record['analysis']['elapsed_seconds']:.3f} s"
                    if record["status"] == "completed"
                    else f": {record['failure']['message']}"
                ),
                flush=True,
            )

    completed = sum(record["status"] == "completed" for record in records)
    end_environment = environment_record(evidence_stage)
    input_verification_error: str | None = None
    try:
        end_star_assets = _catalog_star_assets(asset_root.resolve())
        official_inputs_at_completion = _official_archive_records(end_star_assets, stars)
        official_inputs_unchanged = (
            official_inputs_at_completion == plan["official_input_archives"]
        )
    except Exception as exc:
        official_inputs_at_completion = None
        official_inputs_unchanged = False
        input_verification_error = f"{type(exc).__name__}: {exc}"
    analysis_source_unchanged = (
        environment["analysis_source_sha256"]
        == end_environment["analysis_source_sha256"]
    )
    validation_source_unchanged = (
        environment["validation_source_sha256"]
        == end_environment["validation_source_sha256"]
    )
    git_commit_unchanged = (
        environment.get("git_commit") == end_environment.get("git_commit")
        and (environment.get("git_commit") is not None or evidence_stage == "development_pilot")
    )
    tracked_diff_unchanged = (
        environment.get("git_tracked_diff_readable") is True
        and end_environment.get("git_tracked_diff_readable") is True
        and environment.get("git_tracked_diff_sha256")
        == end_environment.get("git_tracked_diff_sha256")
    )
    campaign_state_unchanged = bool(
        analysis_source_unchanged
        and validation_source_unchanged
        and git_commit_unchanged
        and (tracked_diff_unchanged or (
            evidence_stage == "development_pilot"
            and environment.get("git_tracked_diff_readable") is False
            and end_environment.get("git_tracked_diff_readable") is False
        ))
    )
    publication_final_integrity_valid: bool | None = (
        None
        if evidence_stage != "publication_final"
        else bool(
            analysis_source_unchanged
            and validation_source_unchanged
            and git_commit_unchanged
            and tracked_diff_unchanged
            and official_inputs_unchanged
            and environment.get("source_catalog_sha256")
            == end_environment.get("source_catalog_sha256")
            and environment.get("git_commit") == end_environment.get("git_commit")
            and end_environment.get("git_dirty") is False
        )
    )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "evidence_stage": evidence_stage,
        "campaign_plan_sha256": plan_sha256,
        "strain_profile": strain_profile,
        "strain_evidence_classification": plan[
            "strain_evidence_classification"
        ],
        "analysis_start_environment": environment,
        "analysis_end_environment": end_environment,
        "analysis_source_unchanged_during_run": analysis_source_unchanged,
        "validation_source_unchanged_during_run": validation_source_unchanged,
        "git_commit_unchanged_during_run": git_commit_unchanged,
        "tracked_diff_unchanged_during_run": tracked_diff_unchanged,
        "campaign_state_unchanged_during_run": campaign_state_unchanged,
        "publication_final_integrity_valid": publication_final_integrity_valid,
        "official_inputs_at_completion": official_inputs_at_completion,
        "official_inputs_unchanged_during_run": official_inputs_unchanged,
        "official_input_verification_error": input_verification_error,
        "completed_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - campaign_started,
        "planned_job_count": len(jobs),
        "planned_pair_count": plan["planned_pair_count"],
        "point_support_accounting": plan["point_support_accounting"],
        "completed_pair_count": completed,
        "failed_pair_count": len(records) - completed,
        "pair_records": [
            {
                "job_id": record["job_id"],
                "pair": record["pair"],
                "status": record["status"],
                "resolved_worker_count": (
                    record.get("analysis", {}).get("resolved_worker_count")
                    if record["status"] == "completed"
                    else None
                ),
            }
            for record in records
        ],
    }
    _write_json_new(run_dir / "campaign_run_summary.json", summary)
    print(
        f"Campaign complete: {completed}/{len(records)} pairs completed; {run_dir}",
        flush=True,
    )
    if not campaign_state_unchanged:
        raise RuntimeError(
            "campaign became invalid because Git HEAD, the tracked diff, or captured "
            "source hashes changed during analysis"
        )
    if evidence_stage == "publication_final" and not publication_final_integrity_valid:
        raise RuntimeError(
            "publication_final became invalid because Git or captured source hashes changed"
        )
    return run_dir


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("selection must not be empty")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=default_asset_root())
    parser.add_argument("--runs-root", type=Path, default=default_runs_root())
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("challenge2-%Y%m%d-%H%M%S"),
    )
    parser.add_argument("--stars", type=_parse_csv_ints, default=tuple(STARS))
    parser.add_argument("--subsets", type=_parse_csv_ints, default=SUBSET_SIZES)
    parser.add_argument(
        "--strain-profile",
        choices=STRAIN_PROFILES,
        default="affine",
        help="affine: strain from subset shape-function gradients; grid5: strain from displacement gradients across five stored rows",
    )
    parser.add_argument(
        "--evidence-stage",
        choices=EVIDENCE_STAGES,
        default="development_pilot",
        help="publication_final additionally requires one clean, unchanged Git commit",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=0,
        help="0 uses product hardware auto-detection; resolved counts are recorded per pair",
    )
    args = parser.parse_args(argv)
    run_campaign(
        asset_root=args.asset_root,
        runs_root=args.runs_root,
        run_id=args.run_id,
        stars=args.stars,
        subsets=args.subsets,
        strain_profile=args.strain_profile,
        evidence_stage=args.evidence_stage,
        n_workers=args.n_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
