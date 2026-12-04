"""Run the GPU-required setup check of known displacements for the Windows launcher.

A reference and two images shifted by known fractional displacements are
analysed on the GPU with the usual analysis route (fixed reference with the
incremental initial guess, which the GUI enables by default, and IC-GN
bspline5 with a 9 px subset and a 45 px search range).
Every frame must meet the limits of GPU_INSTALLATION_CHECK, which the product
applies again when it reads the record.

qualify_product.ps1 holds the installation lock and publishes the completed
record. This child writes only to its staging path. The existing installation
record stays available to other processes throughout the check.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.gpu_qualification import record_product_qualification as recorder
from scripts.gpu_selfcheck import _validate_gpu_metadata
from scripts.verify_runtime import gpu_installation_images
from src.core.dic_engine import DICParameters
from src.core.gpu_execution import (
    GPU_INSTALLATION_CHECK,
    _qualification_manifest_path,
    _qualified_product_snapshot,
    execute_frame_sequence,
    gpu_capability_key,
    gpu_installation_frame_failures,
)


def installation_parameters() -> DICParameters:
    """The usual analysis route for float32 images, required on the GPU."""
    check = GPU_INSTALLATION_CHECK
    return DICParameters(
        method="TplMatch", subset_size=check.subset_size, step_size=check.step_size,
        search_range=check.search_range, update_reference=False,
        fixed_reference_carryover=True, n_workers=1, subpixel_method="icgn",
        icgn_interp="bspline5", icgn_shape="affine", icgn_fallback="nan",
        extra={"intensity_mode": "native",
               "gpu_execution": {"schema_version": 1, "mode": "required"}},
    )


def frame_statistics(result, true_u: float, true_v: float) -> dict:
    """Valid points, median components and vector-error percentiles of one frame."""
    u = np.asarray(result.u, dtype=np.float64)
    v = np.asarray(result.v, dtype=np.float64)
    valid = np.isfinite(u) & np.isfinite(v)
    if not valid.any():
        raise ValueError("変位を測定できた点がありません / No measured displacement")
    error = np.hypot(u[valid] - true_u, v[valid] - true_v)
    return {
        "true_u_px": true_u, "true_v_px": true_v,
        "valid_points": int(valid.sum()),
        "median_u_px": float(np.median(u[valid])),
        "median_v_px": float(np.median(v[valid])),
        "p95_error_px": float(np.percentile(error, 95)),
        "max_error_px": float(np.max(error)),
    }


def measure_installation() -> dict:
    """Analyse the setup fixture on the GPU and return the record's measurement."""
    check = GPU_INSTALLATION_CHECK
    reference, targets = gpu_installation_images(check.shifts_px, size=check.image_size)
    params = installation_parameters()
    outcome = execute_frame_sequence(
        params, reference, check.roi, lambda: iter(targets), len(targets),
    )
    metadata = outcome.execution_meta
    failures = _validate_gpu_metadata(metadata, icgn_interpolation="bspline5")
    provider = metadata.get("provider_record") or {}
    stateful = provider.get("stateful")
    carryover = provider.get("carryover")
    if not metadata.get("capability_key") == gpu_capability_key(params) == check.capability_key:
        failures.append("the analysis did not use the incremental initial guess route")
    if not (isinstance(stateful, dict) and stateful.get("mode") == "carryover"):
        failures.append("the GPU worker did not run the incremental initial guess session")
    if not (isinstance(carryover, dict) and carryover.get("frames") == len(targets)):
        failures.append("the incremental initial guess did not process every frame")
    if failures:
        raise RuntimeError("GPU実行記録の確認に失敗しました / GPU execution check failed: " + ", ".join(failures))
    if len(outcome.results) != len(targets):
        raise ValueError("GPU解析の結果をすべて取得できませんでした / Missing GPU results")
    frames = []
    for index, (result, (true_u, true_v)) in enumerate(zip(outcome.results, check.shifts_px)):
        if np.asarray(result.u).size != check.points:
            raise ValueError("GPU解析の測定点の数が想定と異なります / Unexpected number of points")
        frame = frame_statistics(result, true_u, true_v)
        reasons = gpu_installation_frame_failures(frame, index)
        if reasons:
            raise ValueError("既知の移動を測定できませんでした / Known displacement not recovered: "
                             + "; ".join(reasons))
        frames.append(frame)
    return {
        "fixture": check.fixture, "frames": len(frames), "points": check.points,
        "frame_results": frames, "capability_key": metadata["capability_key"],
        "stateful_mode": stateful["mode"],
        "actual_backend": metadata["actual_backend"], "completed": metadata["completed"],
        "cpu_fallback": metadata["cpu_fallback"],
        "actual_device": provider["last_actual_device"],
        "icgn_device": provider["icgn"]["actual_device"],
    }


def check_installation(staged_record: Path) -> int:
    destination = _qualification_manifest_path()
    if staged_record != destination.parent / "installation-candidate.json":
        raise ValueError("expected a separate staging file next to the installation record")
    previous, _ = _qualified_product_snapshot(ROOT)
    token = secrets.token_hex(16)
    saved = {key: os.environ.get(key) for key in
             ("SHINARI_GPU_QUALIFICATION", "SHINARI_GPU_QUALIFICATION_SELFTEST")}
    try:
        # Only this process and its worker use the private candidate.
        os.environ["SHINARI_GPU_QUALIFICATION"] = str(staged_record)
        candidate = recorder.create_installation_candidate(token)
        if (previous and previous["passed"]
                and previous["runtime_fingerprint"] == candidate["runtime_fingerprint"]):
            # Retain an existing full check, including method-specific failures.
            print("現在のGPU確認記録を使用します / Reusing the current GPU check")
            return 3
        os.environ["SHINARI_GPU_QUALIFICATION_SELFTEST"] = token
        measurement = measure_installation()
        final = recorder.make_installation_record(candidate, token, measurement)
        recorder._write_manifest(final)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    for index, frame in enumerate(measurement["frame_results"], start=1):
        print(
            f"GPU動作確認 / GPU check {index}: {measurement['actual_device']}, "
            f"{frame['valid_points']}/{measurement['points']} points, "
            f"u={frame['median_u_px']:.3f} px (true {frame['true_u_px']}), "
            f"v={frame['median_v_px']:.3f} px (true {frame['true_v_px']}), "
            f"95th-percentile error {frame['p95_error_px']:.3f} px"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged-record", required=True, type=Path)
    args = parser.parse_args()
    try:
        return check_installation(args.staged_record)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"GPU動作確認エラー / GPU check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
