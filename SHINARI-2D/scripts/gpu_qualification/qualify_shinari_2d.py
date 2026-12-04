"""Run the real SHINARI-2D DICEngine around the external GPU ZNCC worker.

Run this script with SHINARI-2D's product Python.  The product process has
no Torch/CuPy dependency; all CUDA work happens in the separate
product-managed GPU runtime through shared memory.

Run this standalone comparison after GPU setup. Two fixed synthetic
translation cases check CPU/GPU agreement, project save/load, rejection after a
worker crash, and synchronous/pipelined agreement. The tolerances are project
acceptance criteria for these cases, not a DIC standard, absolute measurement
accuracy, a speed requirement, or a guarantee for other images/settings/GPUs.

``--icgn`` runs the fixed-reference IC-GN scenarios instead (interpolation
bspline3/bspline5 x strain_source grid/icgn_affine x preprocessing off/on,
icgn_fallback="nan", neighbour seed retry on) with the limits in
``ICGN_LIMITS``. Rejected IC-GN points are allowed but must be the same points
on CPU and GPU. The default output is shinari_2d_core_integration_icgn.json
(parabola/Gaussian: shinari_2d_core_integration_fast.json).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

SHINARI_ROOT = Path(__file__).resolve().parents[2]
GPU_WORKER_SOURCE_ROOT = SHINARI_ROOT / "src" / "gpu_worker"
QUALIFICATION_WORK_ROOT = (
    Path(os.environ["LOCALAPPDATA"]) / "SHINARI-2D" / "gpu" / "qualification-work"
    if os.environ.get("LOCALAPPDATA", "").strip()
    else SHINARI_ROOT / "work" / "gpu_qualification"
)


def _force_sys_path_front(*roots: Path) -> None:
    def path_key(value: str) -> str:
        return os.path.normcase(os.path.realpath(os.path.abspath(value)))

    canonical = [str(root.resolve()) for root in roots]
    canonical_keys = {path_key(path) for path in canonical}
    caller_counts: dict[str, int] = {}
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            key = path_key(entry)
            caller_counts[key] = caller_counts.get(key, 0) + 1
    retained = []
    for entry in sys.path:
        if not entry:
            continue
        key = path_key(entry)
        if key in canonical_keys:
            continue
        if caller_counts.get(key, 0) > 0:
            caller_counts[key] -= 1
            continue
        retained.append(entry)
    sys.path[:] = [*canonical, *retained]


_force_sys_path_front(SHINARI_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.gpu.provider import (  # noqa: E402
    GPUWorkerExecutionError,
    GPUWorkerProtocolError,
    Shinari2DIntegrationError,
    create_accelerated_engine,
    execution_record,
    process_frames_pipelined,
    provider_for_engine,
    requires_sequential_product_loop,
)
from src.core.dic_engine import DICEngine, DICParameters  # noqa: E402
from src.core.io_handler import ProjectFile  # noqa: E402


def speckle(size: int, seed: int = 203) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((size, size), dtype=np.float64)
    count = size * size // 22
    image[
        rng.integers(0, size, count),
        rng.integers(0, size, count),
    ] = rng.uniform(70.0, 255.0, count)
    image = cv2.GaussianBlur(image, (0, 0), 1.05)
    return np.asarray(image / image.max() * 255.0, dtype=np.uint8)


RESULT_ARRAY_FIELDS = (
    "displacements", "correlation", "exx", "eyy", "exy",
    "grid_x", "grid_y", "inplane_jacobian",
)
AFFINE_FIELDS = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")
# (interpolation, strain_source, preprocessing) of the IC-GN scenarios.
ICGN_SCENARIOS = tuple(
    (interpolation, strain_source, preprocess)
    for interpolation in ("bspline3", "bspline5")
    for strain_source in ("grid", "icgn_affine")
    for preprocess in (False, True)
)
# IC-GN project limits (not a DIC standard): displacement in px, all others
# dimensionless. The p99 limit applies to each frame's 99th percentile.
ICGN_LIMITS = {
    "max_displacement_abs_diff_px": 3.0e-2,
    "p99_displacement_abs_diff_px": 1.5e-2,
    "max_affine_abs_diff": 4.0e-3,
    "max_correlation_abs_diff": 2.0e-3,
    "max_strain_abs_diff": 8.0e-3,
    "max_inplane_jacobian_abs_diff": 8.0e-3,
}


def _finite_max_abs(left: np.ndarray, right: np.ndarray) -> float | None:
    """Maximum over common finite entries; None means no defined comparison."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return None
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.max(np.abs(a[mask] - b[mask])))
    return value if np.isfinite(value) else None


def _maximum_defined(values) -> float | None:
    values = list(values)
    return max(values) if values and all(value is not None for value in values) else None


def compare_results(cpu, gpu, *, reference_grid_tolerance_px: float = 0.0) -> dict:
    """Check all fields on this nondegenerate, fully usable synthetic grid.

    An unusable point has any missing/nonfinite field in either result; a field
    with the wrong shape makes every grid point unusable. Error maxima describe
    only paired finite entries, but any unusable point prevents acceptance.
    """
    arrays = {
        side: {name: np.asarray(getattr(result, name, None), dtype=np.float64)
               for name in RESULT_ARRAY_FIELDS}
        for side, result in (("cpu", cpu), ("gpu", gpu))
    }
    shape = arrays["cpu"]["correlation"].shape
    grid_valid = len(shape) == 2 and all(size > 0 for size in shape)
    points = int(np.prod(shape)) if grid_valid else 0
    usable = np.ones(shape if grid_valid else (0, 0), dtype=bool)
    shapes_valid = grid_valid
    finite_equal = True
    field_unusable = {"cpu": {}, "gpu": {}}
    for name in RESULT_ARRAY_FIELDS:
        expected_shape = (*shape, 2) if name == "displacements" else shape
        masks = []
        for side in ("cpu", "gpu"):
            array = arrays[side][name]
            valid_shape = grid_valid and array.shape == expected_shape
            shapes_valid = shapes_valid and valid_shape
            finite = np.isfinite(array)
            masks.append(finite)
            field_usable = (
                np.all(finite, axis=-1) if name == "displacements" else finite
            ) if valid_shape else np.zeros_like(usable)
            usable &= field_usable
            field_unusable[side][name] = points - int(np.count_nonzero(field_usable))
        finite_equal = finite_equal and np.array_equal(*masks)
    geometry_equal = False
    if shapes_valid:
        geometry_equal = all(
            np.shape(getattr(cpu, name)) == shape
            and np.shape(getattr(gpu, name)) == shape
            and np.all(np.isfinite(getattr(cpu, name)))
            and np.all(np.isfinite(getattr(gpu, name)))
            and np.allclose(getattr(cpu, name), getattr(gpu, name),
                            rtol=0.0, atol=reference_grid_tolerance_px)
            for name in ("ref_x", "ref_y")
        )
    return {
        "points": points,
        "field_shapes_valid": bool(shapes_valid),
        "unusable_points": points - int(np.count_nonzero(usable)),
        "field_unusable_points": field_unusable,
        "all_points_usable": bool(shapes_valid and points and np.all(usable)),
        "finite_masks_equal": bool(finite_equal),
        "geometry_equal": bool(geometry_equal),
        "reference_grid_tolerance_px": reference_grid_tolerance_px,
        "backend_equal": cpu.backend == gpu.backend == "OpenCV/TplMatch",
        "max_displacement_abs_diff_px": _finite_max_abs(
            cpu.displacements, gpu.displacements
        ),
        "max_correlation_abs_diff": _finite_max_abs(
            cpu.correlation, gpu.correlation
        ),
        "max_strain_abs_diff": _maximum_defined((
            _finite_max_abs(cpu.exx, gpu.exx),
            _finite_max_abs(cpu.eyy, gpu.eyy),
            _finite_max_abs(cpu.exy, gpu.exy),
        )),
    }


def _finite_or_none(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(float(value)) else None


def _icgn_record_ok(record: dict, interpolation: str) -> bool:
    """The worker refined the frame with CUDA IC-GN and this interpolation."""
    icgn = record.get("icgn") if isinstance(record, dict) else None
    return bool(
        isinstance(icgn, dict)
        and record.get("last_subpixel_method") == "icgn"
        and icgn.get("interpolation") == interpolation
        and str(icgn.get("actual_device", "")).startswith("cuda:")
    )


def compare_icgn_results(
    cpu, gpu, *, reference_grid_tolerance_px: float = 0.0,
) -> dict:
    """Compare one IC-GN frame; rejected points must coincide.

    Every field (RESULT_ARRAY_FIELDS and the four affine gradients) must have
    the grid shape on both sides and identical finite masks. The displacement
    difference at a jointly accepted point is max(abs(du), abs(dv)) in px;
    the other maxima use jointly finite entries and are None when undefined.
    """
    shape = np.shape(getattr(cpu, "correlation", None))
    grid_valid = len(shape) == 2 and all(size > 0 for size in shape)
    points = int(np.prod(shape)) if grid_valid else 0
    shapes_valid = grid_valid
    masks_equal = True
    for name in (*RESULT_ARRAY_FIELDS, *AFFINE_FIELDS):
        expected_shape = (*shape, 2) if name == "displacements" else shape
        left, right = getattr(cpu, name, None), getattr(gpu, name, None)
        if left is None or right is None:
            shapes_valid = masks_equal = False
            continue
        a = np.asarray(left, dtype=np.float64)
        b = np.asarray(right, dtype=np.float64)
        if not grid_valid or a.shape != expected_shape or b.shape != expected_shape:
            shapes_valid = masks_equal = False
            continue
        masks_equal = masks_equal and bool(
            np.array_equal(np.isfinite(a), np.isfinite(b))
        )
    accepted = {"cpu": 0, "gpu": 0}
    displacement_max = displacement_p99 = None
    geometry_equal = False
    if shapes_valid:
        cpu_uv = np.asarray(cpu.displacements, dtype=np.float64)
        gpu_uv = np.asarray(gpu.displacements, dtype=np.float64)
        cpu_ok = np.all(np.isfinite(cpu_uv), axis=-1)
        gpu_ok = np.all(np.isfinite(gpu_uv), axis=-1)
        accepted = {
            "cpu": int(np.count_nonzero(cpu_ok)),
            "gpu": int(np.count_nonzero(gpu_ok)),
        }
        joint = cpu_ok & gpu_ok
        if np.any(joint):
            with np.errstate(over="ignore", invalid="ignore"):
                delta = np.max(np.abs(cpu_uv[joint] - gpu_uv[joint]), axis=-1)
            if np.all(np.isfinite(delta)):
                displacement_max = float(np.max(delta))
                displacement_p99 = float(np.percentile(delta, 99.0))
        geometry_equal = all(
            np.shape(getattr(cpu, name)) == shape
            and np.shape(getattr(gpu, name)) == shape
            and np.array_equal(
                np.isfinite(getattr(cpu, name)), np.isfinite(getattr(gpu, name))
            )
            and np.allclose(getattr(cpu, name), getattr(gpu, name),
                            rtol=0.0, atol=reference_grid_tolerance_px,
                            equal_nan=True)
            for name in ("ref_x", "ref_y")
        )
    return {
        "points": points,
        "field_shapes_valid": bool(shapes_valid),
        "finite_masks_equal": bool(masks_equal),
        "accepted_points": accepted,
        "geometry_equal": bool(geometry_equal),
        "reference_grid_tolerance_px": reference_grid_tolerance_px,
        "backend_equal": getattr(cpu, "backend", None)
        == getattr(gpu, "backend", None) == "OpenCV/TplMatch",
        "max_displacement_abs_diff_px": displacement_max,
        "p99_displacement_abs_diff_px": displacement_p99,
        "max_correlation_abs_diff": _finite_max_abs(
            getattr(cpu, "correlation", None), getattr(gpu, "correlation", None)
        ),
        "max_strain_abs_diff": _maximum_defined(
            _finite_max_abs(getattr(cpu, name, None), getattr(gpu, name, None))
            for name in ("exx", "eyy", "exy")
        ),
        "max_inplane_jacobian_abs_diff": _finite_max_abs(
            getattr(cpu, "inplane_jacobian", None),
            getattr(gpu, "inplane_jacobian", None),
        ),
        "max_affine_abs_diff": _maximum_defined(
            _finite_max_abs(getattr(cpu, name, None), getattr(gpu, name, None))
            for name in AFFINE_FIELDS
        ),
    }


def _scenario_common(
    subpixel_method: str,
    preprocess: bool,
    *,
    icgn_interp: str | None = None,
    strain_source: str = "grid",
) -> dict:
    """DICParameters fields shared by the CPU and GPU engines of a scenario."""
    common = dict(
        method="TplMatch",
        subset_size=21,
        step_size=10,
        search_range=12,
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        subpixel_method=subpixel_method,
        icgn_interp="bspline5",
        n_workers=8,
        use_gpu=False,
        preprocess_blur_sigma=0.75 if preprocess else 0.0,
        preprocess_clahe=bool(preprocess),
        preprocess_clahe_clip=2.0,
        preprocess_clahe_tile=8,
    )
    if subpixel_method == "icgn":
        common.update(
            icgn_interp=str(icgn_interp),
            icgn_fallback="nan",
            icgn_seed_retry=True,
            strain_source=strain_source,
        )
    return common


def _run_scenario(
    reference: np.ndarray,
    frames: list[np.ndarray],
    *,
    subpixel_method: str,
    preprocess: bool,
    icgn_interp: str | None = None,
    strain_source: str = "grid",
) -> tuple[dict, list]:
    if not frames:
        raise ValueError("scenario requires at least one frame")
    icgn = subpixel_method == "icgn"
    common = _scenario_common(
        subpixel_method, preprocess,
        icgn_interp=icgn_interp, strain_source=strain_source,
    )
    cpu_params = DICParameters(**common)
    gpu_params = DICParameters(**common)
    roi = (0, 0, reference.shape[1], reference.shape[0])
    cpu_engine = DICEngine(cpu_params)
    gpu_engine = None
    cpu_results = []
    gpu_results = []
    cpu_samples = []
    gpu_samples = []
    frame_records = []
    try:
        gpu_engine = create_accelerated_engine(
            gpu_params,
            frame_count=len(frames),
            numerical_mode="fast",
            fused_threads=512,
            timeout_s=120.0,
            project_root=str(SHINARI_ROOT),
        )
        cpu_engine.set_reference_image(reference, roi)
        gpu_engine.set_reference_image(reference, roi)
        if not requires_sequential_product_loop(gpu_engine):
            raise RuntimeError("GPU bridge did not disable product frame ProcessPool")
        for frame in frames:
            start = time.perf_counter()
            cpu_results.append(cpu_engine.process_frame(frame))
            cpu_samples.append((time.perf_counter() - start) * 1000.0)
            start = time.perf_counter()
            gpu_results.append(gpu_engine.process_frame(frame))
            gpu_samples.append((time.perf_counter() - start) * 1000.0)
            frame_records.append(execution_record(gpu_engine))
        # Tracked coordinates and displacement are float32. Recovering the
        # reference grid by subtraction can differ by rounding at image scale.
        grid_tolerance = float(2 * np.spacing(np.float32(max(reference.shape))))
        if icgn:
            comparisons = [
                compare_icgn_results(
                    cpu, gpu, reference_grid_tolerance_px=grid_tolerance
                )
                for cpu, gpu in zip(cpu_results, gpu_results)
            ]
            return _icgn_scenario_report(
                cpu_params, gpu_params, comparisons, gpu_results,
                cpu_samples, gpu_samples, frame_records,
                icgn_interp=str(icgn_interp), strain_source=strain_source,
                preprocess=preprocess,
            ), gpu_results
        comparisons = [
            compare_results(cpu, gpu, reference_grid_tolerance_px=grid_tolerance)
            for cpu, gpu in zip(cpu_results, gpu_results)
        ]
        record = frame_records[-1]
        combined = {
            "subpixel_method": subpixel_method,
            "preprocess_enabled": preprocess,
            "parameters": asdict(cpu_params),
            "frames": len(frames),
            "grid_shape": list(gpu_results[0].correlation.shape),
            "points": int(gpu_results[0].correlation.size),
            "frame_comparisons": comparisons,
            "all_points_usable": all(item["all_points_usable"] for item in comparisons),
            "unusable_point_frames": sum(item["unusable_points"] for item in comparisons),
            "point_frames": sum(item["points"] for item in comparisons),
            "finite_masks_equal": all(
                item["finite_masks_equal"] for item in comparisons
            ),
            "geometry_equal": all(item["geometry_equal"] for item in comparisons),
            "backend_equal": all(item["backend_equal"] for item in comparisons),
            "max_displacement_abs_diff_px": _maximum_defined(
                item["max_displacement_abs_diff_px"] for item in comparisons
            ),
            "max_correlation_abs_diff": _maximum_defined(
                item["max_correlation_abs_diff"] for item in comparisons
            ),
            "max_strain_abs_diff": _maximum_defined(
                item["max_strain_abs_diff"] for item in comparisons
            ),
            "cpu_frame_ms": cpu_samples,
            "gpu_frame_ms": gpu_samples,
            "gpu_actual_device": record.get("last_actual_device", ""),
            "gpu_algorithm": record.get("last_algorithm", ""),
            "gpu_numerical_mode": record.get("numerical_mode", ""),
            "gpu_cpu_verified_subsets": int(
                record.get("last_cpu_verified_subsets", -1)
            ),
            "worker_execution_record": record,
            "gpu_frame_records": frame_records,
            "all_frames_cuda": all(
                str(item.get("last_actual_device", "")).startswith("cuda:")
                and "+opencv-cpu" not in str(item.get("last_actual_device", ""))
                and item.get("numerical_mode") == "fast"
                and item.get("last_cpu_verified_subsets") == 0
                and item.get("processed_frames") == index
                for index, item in enumerate(frame_records, start=1)
            ),
        }
        combined["passed"] = bool(
            combined["all_points_usable"]
            and combined["finite_masks_equal"]
            and combined["geometry_equal"]
            and combined["backend_equal"]
            and all(
                combined[name] is not None and combined[name] <= limit
                for name, limit in (("max_displacement_abs_diff_px", 5.0e-3),
                                    ("max_correlation_abs_diff", 2.0e-3),
                                    ("max_strain_abs_diff", 5.0e-3))
            )
            and combined["all_frames_cuda"]
            and gpu_params.use_gpu is False
        )
        return combined, gpu_results
    finally:
        try:
            if gpu_engine is not None:
                gpu_engine.close()
        finally:
            cpu_engine.close()


def _icgn_scenario_report(
    cpu_params: DICParameters,
    gpu_params: DICParameters,
    comparisons: list[dict],
    gpu_results: list,
    cpu_samples: list[float],
    gpu_samples: list[float],
    frame_records: list[dict],
    *,
    icgn_interp: str,
    strain_source: str,
    preprocess: bool,
) -> dict:
    """Summarize one IC-GN scenario and apply ``ICGN_LIMITS``."""
    record = frame_records[-1]
    combined = {
        "subpixel_method": "icgn",
        "icgn_interp": icgn_interp,
        "strain_source": strain_source,
        "preprocess_enabled": preprocess,
        "parameters": asdict(cpu_params),
        "frames": len(comparisons),
        "grid_shape": list(np.shape(gpu_results[0].correlation)),
        "points": int(np.size(gpu_results[0].correlation)),
        "frame_comparisons": comparisons,
        "field_shapes_valid": all(
            item["field_shapes_valid"] for item in comparisons
        ),
        "finite_masks_equal": all(
            item["finite_masks_equal"] for item in comparisons
        ),
        "accepted_point_frames": {
            side: sum(item["accepted_points"][side] for item in comparisons)
            for side in ("cpu", "gpu")
        },
        "point_frames": sum(item["points"] for item in comparisons),
        "geometry_equal": all(item["geometry_equal"] for item in comparisons),
        "backend_equal": all(item["backend_equal"] for item in comparisons),
        **{
            name: _maximum_defined(item[name] for item in comparisons)
            for name in ICGN_LIMITS
        },
        "cpu_frame_ms": cpu_samples,
        "gpu_frame_ms": gpu_samples,
        "gpu_icgn_kernel_ms": [
            _finite_or_none(
                item["icgn"].get("kernel_ms")
                if isinstance(item.get("icgn"), dict) else None
            )
            for item in frame_records
        ],
        "gpu_actual_device": record.get("last_actual_device", ""),
        "gpu_algorithm": record.get("last_algorithm", ""),
        "gpu_numerical_mode": record.get("numerical_mode", ""),
        "gpu_cpu_verified_subsets": int(
            record.get("last_cpu_verified_subsets", -1)
        ),
        "worker_execution_record": record,
        "gpu_frame_records": frame_records,
        "all_frames_cuda": all(
            str(item.get("last_actual_device", "")).startswith("cuda:")
            and "+opencv-cpu" not in str(item.get("last_actual_device", ""))
            and item.get("numerical_mode") == "fast"
            and item.get("last_cpu_verified_subsets") == 0
            and item.get("processed_frames") == index
            and _icgn_record_ok(item, icgn_interp)
            for index, item in enumerate(frame_records, start=1)
        ),
    }
    combined["passed"] = bool(
        combined["field_shapes_valid"]
        and combined["finite_masks_equal"]
        and combined["accepted_point_frames"]["cpu"] > 0
        and combined["geometry_equal"]
        and combined["backend_equal"]
        and all(
            combined[name] is not None and combined[name] <= limit
            for name, limit in ICGN_LIMITS.items()
        )
        and combined["all_frames_cuda"]
        and gpu_params.use_gpu is False
    )
    return combined


def _icgn_pipeline_qualification(
    reference: np.ndarray,
    frames: list[np.ndarray],
    expected_results: list,
    params: DICParameters,
    icgn_interp: str,
) -> dict:
    """Pipelined IC-GN results must equal the synchronous ones exactly."""
    engine = create_accelerated_engine(
        params,
        frame_count=len(frames),
        numerical_mode="fast",
        fused_threads=512,
        timeout_s=120.0,
        project_root=str(SHINARI_ROOT),
    )
    try:
        engine.set_reference_image(
            reference, (0, 0, reference.shape[1], reference.shape[0])
        )
        started = time.perf_counter()
        actual = process_frames_pipelined(engine, frames)
        wall_ms = (time.perf_counter() - started) * 1000.0
        record = execution_record(engine)
    finally:
        engine.close()
    arrays_equal = len(actual) == len(expected_results)
    for left, right in zip(expected_results, actual):
        for name in (*RESULT_ARRAY_FIELDS, *AFFINE_FIELDS):
            a, b = getattr(left, name, None), getattr(right, name, None)
            if a is None or b is None:
                arrays_equal &= a is None and b is None
            else:
                arrays_equal &= bool(np.array_equal(a, b, equal_nan=True))
    accepted_present = bool(actual) and all(
        np.any(np.all(np.isfinite(np.asarray(item.displacements)), axis=-1))
        for item in actual
    )
    icgn_execution = _icgn_record_ok(record, icgn_interp)
    return {
        "frames": len(actual),
        "wall_ms": wall_ms,
        "arrays_equal_to_synchronous_gpu": bool(arrays_equal),
        "accepted_points_present": bool(accepted_present),
        "actual_device": record.get("last_actual_device", ""),
        "processed_frames": int(record.get("processed_frames", -1)),
        "icgn_execution": bool(icgn_execution),
        "passed": bool(
            arrays_equal
            and accepted_present
            and icgn_execution
            and len(frames) > 0
            and len(actual) == len(frames)
            and str(record.get("last_actual_device", "")).startswith("cuda:")
            and "+opencv-cpu" not in str(record.get("last_actual_device", ""))
            and record.get("last_cpu_verified_subsets") == 0
            and record.get("numerical_mode") == "fast"
            and int(record.get("processed_frames", -1)) == len(frames)
        ),
    }


def _run_icgn_suite(
    args: argparse.Namespace,
    reference: np.ndarray,
    frames: list[np.ndarray],
) -> int:
    """Run ``ICGN_SCENARIOS`` plus project, fault and pipeline checks."""
    scenarios = []
    saved_results = None
    for interpolation, strain_source, preprocess in ICGN_SCENARIOS:
        scenario, product_results = _run_scenario(
            reference,
            frames,
            subpixel_method="icgn",
            preprocess=preprocess,
            icgn_interp=interpolation,
            strain_source=strain_source,
        )
        scenarios.append(scenario)
        if saved_results is None:
            saved_results = product_results
    assert saved_results is not None
    first_interp, first_strain, first_preprocess = ICGN_SCENARIOS[0]
    first_params = DICParameters(**_scenario_common(
        "icgn", first_preprocess,
        icgn_interp=first_interp, strain_source=first_strain,
    ))
    roundtrip = _project_roundtrip(
        saved_results, scenarios[0]["worker_execution_record"]
    )
    fault_injection = _fault_injection(
        reference, frames[0],
        params=DICParameters(**_scenario_common(
            "icgn", first_preprocess,
            icgn_interp=first_interp, strain_source=first_strain,
        )),
    )
    pipeline = _icgn_pipeline_qualification(
        reference, frames, saved_results, first_params, first_interp
    )
    passed = bool(
        all(item["passed"] for item in scenarios)
        and roundtrip["saved"]
        and roundtrip["arrays_equal"]
        and roundtrip["restored_backend_matches_product_schema"]
        and roundtrip["execution_meta_equal"]
        and fault_injection["passed"]
        and pipeline["passed"]
    )
    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "subpixel_method": "icgn",
        "product_root": str(SHINARI_ROOT),
        "gpu_worker_source_root": str(GPU_WORKER_SOURCE_ROOT),
        "product_python": sys.executable,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scope": "Fixed synthetic CPU/GPU IC-GN integration checks; not general DIC accuracy or speed certification.",
        "fixture": {
            "seed": 203, "image_size_px": [args.size, args.size],
            "frames": args.frames, "subset_size_px": 21, "step_size_px": 10,
            "search_range_px": 12,
            "translation_px": [[3.15 + 0.11 * i, 2.35 + 0.09 * i]
                               for i in range(args.frames)],
            "resampling": "OpenCV INTER_CUBIC with BORDER_REFLECT",
            "scenarios": [
                {"icgn_interp": interpolation, "strain_source": strain_source,
                 "preprocess_enabled": preprocess}
                for interpolation, strain_source, preprocess in ICGN_SCENARIOS
            ],
        },
        "acceptance_limits": dict(ICGN_LIMITS),
        "metric_definitions": {
            "accept_mask": "IC-GN rejects points (NaN displacement) on both paths alike: every field, including the four affine gradients, must have the grid shape and the same finite mask on CPU and GPU; at least one CPU point must be accepted.",
            "max_displacement_abs_diff_px": "Maximum over jointly accepted points and frames of max(abs(du), abs(dv)), px; <=0.03.",
            "p99_displacement_abs_diff_px": "Largest per-frame 99th percentile of that difference, px; <=0.015.",
            "max_affine_abs_diff": "Maximum absolute CPU/GPU difference of du/dx, du/dy, dv/dx, dv/dy over jointly finite entries and frames, dimensionless; <=0.004.",
            "max_correlation_abs_diff": "Maximum absolute CPU/GPU ZNCC difference over jointly finite points and frames, dimensionless; <=0.002.",
            "max_strain_abs_diff": "Maximum absolute CPU/GPU difference over exx/eyy/exy, jointly finite points and frames, dimensionless; <=0.008.",
            "max_inplane_jacobian_abs_diff": "Maximum absolute CPU/GPU in-plane deformation-gradient determinant difference, dimensionless; <=0.008.",
            "missing_values": "Undefined maxima (no jointly finite entries or a missing field) are null and fail.",
            "frame_ms": "Wall time for each synchronous process_frame call, ms; includes the first frame, excludes setup. CPU runs before GPU. No timing acceptance threshold.",
            "gpu_icgn_kernel_ms": "Worker-reported CUDA time of the IC-GN refinement per frame (execution record icgn.kernel_ms), ms; informational.",
            "pipeline_wall_ms": "Wall time for the whole pipelined batch, ms; excludes engine/reference setup.",
        },
        "scenarios": scenarios,
        "project_roundtrip": roundtrip,
        "fault_injection": fault_injection,
        "pipeline": pipeline,
        "passed": passed,
    }
    output = args.output or (
        QUALIFICATION_WORK_ROOT / "shinari_2d_core_integration_icgn.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(serialized, encoding="utf-8")
    print(serialized)
    print(f"report: {output}")
    return 0 if passed else 1


def _project_roundtrip(results: list, record: dict) -> dict:
    temp_root = QUALIFICATION_WORK_ROOT
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="shinari-product-roundtrip-", dir=temp_root
    ) as temp_dir:
        path = Path(temp_dir) / "gpu-integration.dicproj"
        preset = {
            "method": "TplMatch",
            "subset_size": 21,
            "step_size": 10,
            "search_range": 12,
            "execution_meta": record,
        }
        saved = ProjectFile.save(str(path), preset=preset, results=results)
        restored = ProjectFile.load(str(saved))
        arrays_equal = len(restored.results) == len(results)
        restored_backends = []
        for expected, actual in zip(results, restored.results):
            for name in RESULT_ARRAY_FIELDS:
                left = getattr(expected, name)
                right = getattr(actual, name)
                arrays_equal &= bool(np.array_equal(left, right, equal_nan=True))
            restored_backends.append(actual.backend)
        # ProjectFile rebuilds DICResult.backend from the saved preset method
        # ("TplMatch") and does not keep the live engine label
        # ("OpenCV/TplMatch").  This is checked separately from the exact
        # numeric-array round trip.
        backend_schema_ok = all(
            value == preset["method"] for value in restored_backends
        )
        return {
            "saved": saved.exists(),
            "result_count": len(restored.results),
            "arrays_equal": bool(arrays_equal),
            "restored_backends": restored_backends,
            "restored_backend_matches_product_schema": backend_schema_ok,
            "execution_meta_equal": (
                restored.preset.get("execution_meta") == record
            ),
        }


def _fault_injection(
    reference: np.ndarray,
    frame: np.ndarray,
    *,
    params: DICParameters | None = None,
) -> dict:
    """A terminated worker must reject the frame and the following one.

    ``params`` defaults to the parabola configuration; the IC-GN suite passes
    its own (also with eight CPU workers).
    """
    params = params if params is not None else DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=10,
        search_range=12,
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        subpixel_method="parabola",
        icgn_interp="bspline5",
        n_workers=8,
        use_gpu=False,
    )
    engine = create_accelerated_engine(
        params,
        frame_count=1,
        numerical_mode="fast",
        timeout_s=30.0,
        project_root=str(SHINARI_ROOT),
    )
    first_rejected = second_rejected = False
    try:
        engine.set_reference_image(
            reference, (0, 0, reference.shape[1], reference.shape[0])
        )
        client = provider_for_engine(engine).worker_client
        process = client._process
        process.terminate()
        process.wait(timeout=10.0)
        try:
            engine.process_frame(frame)
        except (
            Shinari2DIntegrationError,
            GPUWorkerProtocolError,
            GPUWorkerExecutionError,
        ):
            first_rejected = True
        try:
            engine.process_frame(frame)
        except (
            Shinari2DIntegrationError,
            GPUWorkerProtocolError,
            GPUWorkerExecutionError,
        ):
            second_rejected = True
    finally:
        engine.close()
    return {
        "worker_crash_result_rejected": first_rejected,
        "poisoned_attempt_rejected_again": second_rejected,
        "explicit_provider_registered": requires_sequential_product_loop(engine),
        "caller_params_unchanged": params.use_gpu is False and params.n_workers == 8,
        "passed": bool(
            first_rejected
            and second_rejected
            and requires_sequential_product_loop(engine)
            and params.use_gpu is False
            and params.n_workers == 8
        ),
    }


def _pipeline_qualification(
    reference: np.ndarray,
    frames: list[np.ndarray],
    expected_results: list,
) -> dict:
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=10,
        search_range=12,
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        subpixel_method="parabola",
        icgn_interp="bspline5",
        n_workers=8,
        use_gpu=False,
    )
    engine = create_accelerated_engine(
        params,
        frame_count=len(frames),
        numerical_mode="fast",
        timeout_s=120.0,
        project_root=str(SHINARI_ROOT),
    )
    try:
        engine.set_reference_image(
            reference, (0, 0, reference.shape[1], reference.shape[0])
        )
        started = time.perf_counter()
        actual = process_frames_pipelined(engine, frames)
        wall_ms = (time.perf_counter() - started) * 1000.0
        record = execution_record(engine)
    finally:
        engine.close()
    arrays_equal = len(actual) == len(expected_results)
    all_points_usable = all(
        compare_results(left, right)["all_points_usable"]
        for left, right in zip(expected_results, actual)
    )
    for left, right in zip(expected_results, actual):
        for name in RESULT_ARRAY_FIELDS:
            arrays_equal &= bool(
                np.array_equal(
                    getattr(left, name), getattr(right, name), equal_nan=True
                )
            )
    return {
        "frames": len(actual),
        "wall_ms": wall_ms,
        "arrays_equal_to_synchronous_gpu": bool(arrays_equal),
        "all_points_usable": bool(all_points_usable),
        "actual_device": record.get("last_actual_device", ""),
        "processed_frames": int(record.get("processed_frames", -1)),
        "passed": bool(
            arrays_equal
            and all_points_usable
            and len(frames) > 0
            and len(actual) == len(frames)
            and str(record.get("last_actual_device", "")).startswith("cuda:")
            and "+opencv-cpu" not in str(record.get("last_actual_device", ""))
            and record.get("last_cpu_verified_subsets") == 0
            and record.get("numerical_mode") == "fast"
            and int(record.get("processed_frames", -1)) == len(frames)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=384,
                        help="square image side in pixels (>=96; default: 384)")
    parser.add_argument("--frames", type=int, default=3,
                        help="translated images per scenario (>=1; default: 3)")
    parser.add_argument("--output", type=Path,
                        help="JSON report path; overwrites an existing file")
    parser.add_argument(
        "--icgn", action="store_true",
        help="run the IC-GN scenarios instead of parabola/Gaussian "
             "(default output: shinari_2d_core_integration_icgn.json)",
    )
    args = parser.parse_args()
    if args.size < 96 or args.frames < 1:
        parser.error("size must be >=96 and frames must be positive")

    reference = speckle(args.size)
    frames = []
    for index in range(args.frames):
        transform = np.float32(
            [[1.0, 0.0, 3.15 + 0.11 * index],
             [0.0, 1.0, 2.35 + 0.09 * index]]
        )
        frames.append(cv2.warpAffine(
            reference,
            transform,
            (args.size, args.size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        ))
    if args.icgn:
        return _run_icgn_suite(args, reference, frames)

    scenarios = []
    saved_results = None
    for method, preprocess in (("parabola", False), ("gaussian", True)):
        scenario, product_results = _run_scenario(
            reference,
            frames,
            subpixel_method=method,
            preprocess=preprocess,
        )
        scenarios.append(scenario)
        if saved_results is None:
            saved_results = product_results
    assert saved_results is not None
    roundtrip = _project_roundtrip(
        saved_results, scenarios[0]["worker_execution_record"]
    )
    fault_injection = _fault_injection(reference, frames[0])
    pipeline = _pipeline_qualification(reference, frames, saved_results)
    passed = bool(
        all(item["passed"] for item in scenarios)
        and roundtrip["saved"]
        and roundtrip["arrays_equal"]
        and roundtrip["restored_backend_matches_product_schema"]
        and roundtrip["execution_meta_equal"]
        and fault_injection["passed"]
        and pipeline["passed"]
    )
    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "product_root": str(SHINARI_ROOT),
        "gpu_worker_source_root": str(GPU_WORKER_SOURCE_ROOT),
        "product_python": sys.executable,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scope": "Fixed synthetic CPU/GPU integration checks; not general DIC accuracy or speed certification.",
        "fixture": {
            "seed": 203, "image_size_px": [args.size, args.size],
            "frames": args.frames, "subset_size_px": 21, "step_size_px": 10,
            "search_range_px": 12,
            "translation_px": [[3.15 + 0.11 * i, 2.35 + 0.09 * i]
                               for i in range(args.frames)],
            "resampling": "OpenCV INTER_CUBIC with BORDER_REFLECT",
        },
        "metric_definitions": {
            "max_displacement_abs_diff_px": "Maximum absolute CPU/GPU difference over u/v components and frames, px; <=0.005. Smaller is closer.",
            "max_correlation_abs_diff": "Maximum absolute CPU/GPU ZNCC difference over points and frames, dimensionless; <=0.002. ZNCC is zero-mean normalized cross-correlation.",
            "max_strain_abs_diff": "Maximum absolute CPU/GPU difference over exx/eyy/exy, points and frames, dimensionless; <=0.005. exy is tensor shear.",
            "missing_values": "Any missing/nonfinite field, wrong field shape or empty grid fails. Maxima use common finite entries; undefined maxima are null and fail.",
            "unusable_point_frames": "Number of grid-point/frame pairs with any unusable field on either path; point_frames is the total denominator, with failures retained. Must be zero.",
            "jacobian": "In-plane deformation-gradient determinant; must be finite and correctly shaped. No CPU/GPU Jacobian error threshold is asserted.",
            "frame_ms": "Wall time for each synchronous process_frame call, ms; includes the first frame, excludes setup. CPU runs before GPU. No timing acceptance threshold.",
            "pipeline_wall_ms": "Wall time for the whole pipelined batch, ms; excludes engine/reference setup.",
        },
        "scenarios": scenarios,
        "project_roundtrip": roundtrip,
        "fault_injection": fault_injection,
        "pipeline": pipeline,
        "passed": passed,
    }
    output = args.output or (
        QUALIFICATION_WORK_ROOT / "shinari_2d_core_integration_fast.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(serialized, encoding="utf-8")
    print(serialized)
    print(f"report: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
