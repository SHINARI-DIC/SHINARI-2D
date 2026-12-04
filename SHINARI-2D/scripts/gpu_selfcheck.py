"""Check CPU/GPU agreement through SHINARI-2D's isolated CUDA product path.

In single-case mode, synthetic speckle images with integer translations exercise
the same explicit execution policy used by the GUI. These comparisons measure
CPU/GPU agreement; accuracy against the known translations is not evaluated.
The configured tolerances apply to this fixture, and timings include
product-path overhead. ``--matrix`` also evaluates errors against known deformations.

An unavailable GPU, a CPU fallback, a stale isolated runtime, or an unqualified
worker is a failure. Within a qualification session this script writes an
individual self-check report. The full qualification procedure is required
to create the final qualification record.

``--subpixel icgn`` checks the IC-GN path (``--icgn-interp``) with its own
default limits (``TOLERANCE_DEFAULTS``) and also compares the four affine
displacement gradients when the results carry them.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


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


_force_sys_path_front(_ROOT)

import cv2  # noqa: E402

from src.core.dic_engine import DICEngine, DICParameters  # noqa: E402
from src.core.gpu_execution import (  # noqa: E402
    GPUExecutionError,
    _current_product_environment,
    _expected_runtime_identity,
    _product_integration_hash,
    _qualified_runtime_fingerprint,
    _read_qualification_payload,
    _validate_qualification_manifest_shape,
    execute_frame_sequence,
    create_gpu_engine,
    plan_gpu_execution,
)


def _speckle(height: int, width: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), np.float64)
    image[
        rng.integers(0, height, height * width // 25),
        rng.integers(0, width, height * width // 25),
    ] = 255.0
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    return (blurred / blurred.max() * 255).astype(np.uint8)


def _parameters(args: argparse.Namespace, mode: str) -> DICParameters:
    icgn_options = (
        {
            "icgn_interp": str(args.icgn_interp),
            "icgn_fallback": "nan",
            "icgn_seed_retry": True,
        }
        if str(args.subpixel) == "icgn"
        else {"icgn_interp": "bspline5"}
    )
    return DICParameters(
        method="TplMatch",
        subset_size=int(args.subset),
        step_size=int(args.step),
        search_range=int(args.search),
        update_reference=False,
        n_workers=0,
        subpixel_method=str(args.subpixel),
        use_gpu=False,
        extra={
            "gpu_execution": {
                "schema_version": 1,
                "mode": mode,
                "numerical_mode": "fast",
                "fused_threads": int(args.fused_threads),
            },
        },
        **icgn_options,
    )


def _run_product_path(
    reference: np.ndarray,
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
    params: DICParameters,
):
    started = time.perf_counter()
    outcome = execute_frame_sequence(
        params,
        reference,
        roi,
        lambda: iter(frames),
        len(frames),
    )
    return outcome, time.perf_counter() - started


def _validate_gpu_metadata(
    metadata: dict, *, icgn_interpolation: str | None = None,
    icgn_shape: str = "affine",
) -> list[str]:
    """Check sequence status and the retained final provider record.

    The product provider checks each frame's execution record during the sequence.
    With ``icgn_interpolation`` the final frame must also have been refined by
    CUDA IC-GN with that interpolation and the shape function ``icgn_shape``
    (a record without the shape is affine).
    """
    failures: list[str] = []
    if metadata.get("planned_backend") != "gpu":
        failures.append("the product did not plan the GPU backend")
    if metadata.get("actual_backend") != "gpu":
        failures.append("the completed result was not produced by the GPU")
    if metadata.get("gpu_attempted") is not True:
        failures.append("the isolated GPU worker was not attempted")
    if metadata.get("cpu_fallback") is not False:
        failures.append("the attempt switched to the CPU")
    if metadata.get("completed") is not True:
        failures.append("the GPU sequence did not complete")
    record = metadata.get("provider_record")
    if not isinstance(record, dict):
        failures.append("the GPU provider record is missing")
        return failures
    if record.get("selected_backend") != "cuda-fused":
        failures.append("the qualified CUDA fused backend was not selected")
    if record.get("image_edge_policy") != "one_sided":
        failures.append("the worker image-edge policy differs from this product")
    if record.get("fused_qualified") is not True:
        failures.append("the CUDA fused configuration is not qualified")
    if not str(record.get("last_actual_device", "")).startswith("cuda:"):
        failures.append("the final frame did not run on a CUDA device")
    if record.get("last_algorithm") != "cupy-fused-shared":
        failures.append("the qualified fused algorithm did not produce the frame")
    if int(record.get("last_cpu_verified_subsets", -1)) != 0:
        failures.append("the GPU frame mixed CPU subset verification")
    if icgn_interpolation is not None:
        icgn = record.get("icgn")
        if record.get("last_subpixel_method") != "icgn":
            failures.append("the final frame was not refined with IC-GN")
        if not isinstance(icgn, dict):
            failures.append("the GPU provider record has no IC-GN section")
        else:
            if icgn.get("interpolation") != icgn_interpolation:
                failures.append(
                    "the IC-GN interpolation differs from the requested one"
                )
            if icgn.get("shape", "affine") != icgn_shape:
                failures.append(
                    "the IC-GN shape function differs from the requested one"
                )
            if not str(icgn.get("actual_device", "")).startswith("cuda:"):
                failures.append("the IC-GN refinement did not run on CUDA")
    return failures


AFFINE_FIELDS = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")


def _affine_differences(
    cpu_results, gpu_results,
) -> tuple[list[str], float, bool]:
    """Compare the four affine displacement gradients (dimensionless).

    Returns failures, the maximum absolute difference over paired finite
    entries pooled across fields and frames (infinity if none), and whether
    any frame carried the gradients on both sides. A field present on only
    one side, or with differing shapes or finite masks, is a failure.
    """
    failures: list[str] = []
    differences: list[np.ndarray] = []
    compared = False
    if len(cpu_results) != len(gpu_results):
        return ["CPU and GPU frame counts differ"], float("inf"), False
    for index, (cpu_result, gpu_result) in enumerate(
        zip(cpu_results, gpu_results)
    ):
        for field_name in AFFINE_FIELDS:
            cpu_value = getattr(cpu_result, field_name, None)
            gpu_value = getattr(gpu_result, field_name, None)
            if cpu_value is None and gpu_value is None:
                continue
            if cpu_value is None or gpu_value is None:
                failures.append(
                    f"frame {index}: {field_name} is present on one side only"
                )
                continue
            compared = True
            cpu_array = np.asarray(cpu_value, dtype=np.float64)
            gpu_array = np.asarray(gpu_value, dtype=np.float64)
            if cpu_array.shape != gpu_array.shape:
                failures.append(f"frame {index}: {field_name} shapes differ")
                continue
            mask = np.isfinite(cpu_array)
            if not np.array_equal(mask, np.isfinite(gpu_array)):
                failures.append(
                    f"frame {index}: {field_name} validity masks differ"
                )
                continue
            differences.append(np.abs(cpu_array[mask] - gpu_array[mask]))
    values = (
        np.concatenate(differences) if differences
        else np.empty(0, dtype=np.float64)
    )
    if compared and values.size == 0:
        failures.append("no paired finite affine gradient values to compare")
    maximum = float(np.max(values)) if values.size else float("inf")
    return failures, maximum, compared


def _icgn_timing_metrics(record: object) -> dict:
    """Return the final frame's IC-GN CUDA times (ms) the worker reported.

    ``icgn.kernel_ms`` (refinement kernels) and ``icgn.prefilter_ms`` (B-spline
    prefilter) are copied only when present as finite numbers.
    """
    icgn = record.get("icgn") if isinstance(record, dict) else None
    if not isinstance(icgn, dict):
        return {}
    timings = {}
    for source, target in (
        ("kernel_ms", "gpu_icgn_kernel_ms"),
        ("prefilter_ms", "gpu_icgn_prefilter_ms"),
    ):
        value = icgn.get(source)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(float(value))
        ):
            timings[target] = float(value)
    return timings


def _numeric_differences(
    cpu_results, gpu_results,
) -> tuple[
    list[str], float, float, float, float, float, float, bool, bool, float, float,
]:
    """Summarize absolute differences over paired finite entries.

    Displacement statistics use u/v components in pixels, with one sample per
    finite component per frame. The outlier fraction uses that same denominator.
    Correlation, strain (exx, eyy, tensor shear exy), and the in-plane deformation
    gradient determinant are dimensionless. Their differences are pooled across
    frames, with all three strain components pooled for the strain maximum.
    Tracked grid coordinates (grid_x, grid_y) are the reference grid plus the
    displacement, stored as float32; their absolute differences are pooled in
    pixels and judged with the maximum displacement limit, because a single
    float32 rounding step of the coordinate (about 6e-5 px at 1000 px) is
    expected whenever CPU and GPU scores are not bit-identical.
    Smaller differences indicate closer CPU/GPU agreement. Common non-finite
    entries are omitted from the statistics; missing-output rates are not measured.
    """
    failures: list[str] = []
    displacement_differences: list[np.ndarray] = []
    correlation_differences: list[np.ndarray] = []
    strain_differences: list[np.ndarray] = []
    jacobian_differences: list[np.ndarray] = []
    grid_differences: list[np.ndarray] = []
    jacobian_shapes_equal = True
    jacobian_finite_masks_equal = True
    if len(cpu_results) != len(gpu_results):
        return (
            ["CPU and GPU frame counts differ"],
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
            False,
            False,
            float("inf"),
            float("inf"),
        )
    for index, (cpu_result, gpu_result) in enumerate(
        zip(cpu_results, gpu_results)
    ):
        cpu_jacobian_value = getattr(cpu_result, "inplane_jacobian", None)
        gpu_jacobian_value = getattr(gpu_result, "inplane_jacobian", None)
        if cpu_jacobian_value is None or gpu_jacobian_value is None:
            jacobian_shapes_equal = False
            jacobian_finite_masks_equal = False
            failures.append(
                f"frame {index}: in-plane Jacobian is missing"
            )
        else:
            cpu_jacobian = np.asarray(
                cpu_jacobian_value, dtype=np.float64
            )
            gpu_jacobian = np.asarray(
                gpu_jacobian_value, dtype=np.float64
            )
            if cpu_jacobian.shape != gpu_jacobian.shape:
                jacobian_shapes_equal = False
                jacobian_finite_masks_equal = False
                failures.append(
                    f"frame {index}: in-plane Jacobian shapes differ"
                )
            else:
                jacobian_mask = np.isfinite(cpu_jacobian)
                if not np.array_equal(
                    jacobian_mask, np.isfinite(gpu_jacobian)
                ):
                    jacobian_finite_masks_equal = False
                    failures.append(
                        f"frame {index}: in-plane Jacobian validity "
                        "masks differ"
                    )
                else:
                    difference = np.abs(
                        cpu_jacobian[jacobian_mask]
                        - gpu_jacobian[jacobian_mask]
                    )
                    if difference.size:
                        jacobian_differences.append(difference)
                    else:
                        failures.append(
                            f"frame {index}: in-plane Jacobian has no "
                            "finite values"
                        )
        cpu_displacement = np.asarray(cpu_result.displacements)
        gpu_displacement = np.asarray(gpu_result.displacements)
        cpu_correlation = np.asarray(cpu_result.correlation)
        gpu_correlation = np.asarray(gpu_result.correlation)
        if cpu_displacement.shape != gpu_displacement.shape:
            failures.append(f"frame {index}: displacement shapes differ")
            continue
        if cpu_correlation.shape != gpu_correlation.shape:
            failures.append(f"frame {index}: correlation shapes differ")
            continue
        displacement_mask = np.isfinite(cpu_displacement)
        correlation_mask = np.isfinite(cpu_correlation)
        if not np.array_equal(
            displacement_mask, np.isfinite(gpu_displacement)
        ):
            failures.append(f"frame {index}: displacement validity masks differ")
        else:
            displacement_differences.append(np.abs(
                cpu_displacement[displacement_mask]
                - gpu_displacement[displacement_mask]
            ))
        if not np.array_equal(
            correlation_mask, np.isfinite(gpu_correlation)
        ):
            failures.append(f"frame {index}: correlation validity masks differ")
        else:
            correlation_differences.append(np.abs(
                cpu_correlation[correlation_mask]
                - gpu_correlation[correlation_mask]
            ))
        for field_name in ("grid_x", "grid_y"):
            cpu_grid = np.asarray(getattr(cpu_result, field_name), dtype=np.float64)
            gpu_grid = np.asarray(getattr(gpu_result, field_name), dtype=np.float64)
            if cpu_grid.shape != gpu_grid.shape:
                failures.append(f"frame {index}: {field_name} shapes differ")
                continue
            grid_mask = np.isfinite(cpu_grid)
            if not np.array_equal(grid_mask, np.isfinite(gpu_grid)):
                failures.append(
                    f"frame {index}: {field_name} validity masks differ"
                )
            else:
                grid_differences.append(np.abs(
                    cpu_grid[grid_mask] - gpu_grid[grid_mask]
                ))
        for field_name in ("exx", "eyy", "exy"):
            cpu_strain = np.asarray(getattr(cpu_result, field_name))
            gpu_strain = np.asarray(getattr(gpu_result, field_name))
            if cpu_strain.shape != gpu_strain.shape:
                failures.append(
                    f"frame {index}: {field_name} shapes differ"
                )
                continue
            strain_mask = np.isfinite(cpu_strain)
            if not np.array_equal(strain_mask, np.isfinite(gpu_strain)):
                failures.append(
                    f"frame {index}: {field_name} validity masks differ"
                )
            else:
                strain_differences.append(np.abs(
                    cpu_strain[strain_mask] - gpu_strain[strain_mask]
                ))
    def pooled(differences: list[np.ndarray], name: str) -> np.ndarray:
        values = (
            np.concatenate(differences)
            if differences
            else np.empty(0, dtype=np.float64)
        )
        if values.size == 0:
            failures.append(f"no paired finite {name} values to compare")
        return values

    def percentile99(values: np.ndarray) -> float:
        return float(np.quantile(values, 0.99)) if values.size else float("inf")

    def maximum(values: np.ndarray) -> float:
        return float(np.max(values)) if values.size else float("inf")

    displacement = pooled(displacement_differences, "displacement")
    correlation = pooled(correlation_differences, "correlation")
    strain = pooled(strain_differences, "strain")
    grid = pooled(grid_differences, "tracked grid")
    jacobian = (
        np.concatenate(jacobian_differences)
        if jacobian_differences
        else np.empty(0, dtype=np.float64)
    )
    return (
        failures,
        percentile99(displacement),
        maximum(displacement),
        float(np.mean(displacement > DISPLACEMENT_OUTLIER_THRESHOLD_PX)) if displacement.size else 1.0,
        percentile99(correlation),
        maximum(correlation),
        maximum(strain),
        jacobian_shapes_equal,
        jacobian_finite_masks_equal,
        maximum(jacobian),
        maximum(grid),
    )


DISPLACEMENT_OUTLIER_THRESHOLD_PX = 5e-3
# Default limits per subpixel method (project policy for this fixture):
# displacement and tracked-grid limits in px, the outlier fraction 0-1, all
# others dimensionless. IC-GN reports but does not limit the 0.005 px outlier
# fraction (None) and adds the affine-gradient limit.
TOLERANCE_DEFAULTS = {
    "zncc": {
        "p99_atol": 1e-3,
        "max_atol": 0.2,
        "outlier_fraction_atol": 1e-4,
        "correlation_p99_atol": 2e-3,
        "correlation_max_atol": 2e-3,
        "strain_max_atol": 5e-3,
        "jacobian_max_atol": 5e-3,
        "affine_max_atol": None,
    },
    "icgn": {
        "p99_atol": 1.5e-2,
        "max_atol": 3e-2,
        "outlier_fraction_atol": None,
        "correlation_p99_atol": 2e-3,
        "correlation_max_atol": 2e-3,
        "strain_max_atol": 8e-3,
        "jacobian_max_atol": 8e-3,
        "affine_max_atol": 4e-3,
    },
}


def _resolve_tolerances(args: argparse.Namespace) -> None:
    """Fill limits not given on the command line from the method defaults."""
    defaults = TOLERANCE_DEFAULTS[
        "icgn" if str(args.subpixel) == "icgn" else "zncc"
    ]
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)


MATRIX_CASES = (
    ("C01", "parabola", "A", "uint8", 21, 30, 10),
    ("C02", "parabola", "B", "uint8", 9, 45, 5),
    ("C03", "parabola", "A", "uint8", 41, 20, 10),
    ("C04", "gaussian", "A", "uint8", 21, 12, 10),
    ("C05", "gaussian", "A", "uint8", 17, 50, 5),
    ("C06", "icgn:bspline3", "A", "uint8", 21, 30, 10),
    ("C07", "icgn:bspline3", "A", "uint8", 17, 50, 5),
    ("C08", "icgn:bspline5", "A", "uint8", 21, 30, 10),
    ("C09", "icgn:bspline5", "B", "uint8", 9, 45, 5),
    ("C10", "parabola", "A", "float32", 21, 30, 10),
    ("C11", "parabola", "A", "uint16", 17, 50, 5),
    ("C12", "gaussian", "A", "uint16", 21, 12, 10),
    ("C13", "gaussian", "B", "float32", 9, 45, 5),
    ("C14", "icgn:bspline3", "A", "uint16", 21, 30, 10),
    ("C15", "icgn:bspline3", "A", "float32", 17, 50, 5),
    ("C16", "icgn:bspline5", "A", "float32", 21, 30, 10),
    ("C17", "icgn:bspline5", "B", "float32", 9, 45, 5),
    ("C18", "icgn:bspline5", "A", "float32", 41, 20, 10),
    ("C19", "icgn:bspline5", "Q", "float32", 9, 45, 5),
)


def _matrix_images():
    from tests.icgn_truth_support import TruthCase, TruthImageGenerator, standard_cases

    images = {}
    for name, generator in (
        ("A", TruthImageGenerator((512, 512), seed=20261006)),
        ("B", TruthImageGenerator(
            (384, 384), seed=20261006, density=0.10, sigma_range=(0.8, 1.3),
        )),
    ):
        translation = TruthCase.make_translation(0.25, 0.25)
        affine = next(case for case in standard_cases(generator.shape) if case.name == "affine")
        first = generator.current_float(translation)
        second = generator.current_float(affine)
        images[name] = {
            "reference": generator.reference_float,
            "frames": [first, second, first, second],
            "truth": [translation, affine, translation, affine],
        }
    from tests.icgn_candidate_support import make_wrong_peak_pair, wrong_peak_centers
    reference, _, _ = make_wrong_peak_pair(())
    centers = wrong_peak_centers(reference)
    reference, current, _ = make_wrong_peak_pair(centers, dtype="float64")
    truth = TruthCase.make_translation(0.45, 0.37)
    images["Q"] = {"reference": reference, "frames": [current, current],
                   "truth": [truth, truth], "wrong_peak_centers": centers}
    return images


def _matrix_cases(images):
    converted = {}
    cases = []
    for case_id, capability, image_name, dtype, subset, search, step in MATRIX_CASES:
        if (image_name, dtype) not in converted:
            source = images[image_name]
            maximum = float(source["reference"].max())

            def convert(value):
                if dtype == "uint8":
                    return np.clip(np.rint(20 + 215 * value / maximum), 0, 255).astype(np.uint8)
                if dtype == "uint16":
                    return np.clip(np.rint(320 + 3440 * value / maximum), 0, 65535).astype(np.uint16)
                return np.float32(2.6 + 0.4 * value / maximum)

            frames = [convert(value) for value in source["frames"][:2]]
            converted[image_name, dtype] = (
                convert(source["reference"]), frames if image_name == "Q" else [*frames, *frames], source["truth"],
            )
        reference, frames, truth = converted[image_name, dtype]
        height, width = reference.shape
        cases.append({
            "case_id": case_id, "capability": capability,
            "image": image_name, "dtype": dtype,
            "subset": subset, "search": search, "step": step,
            "subpixel": capability.split(":")[0],
            "icgn_interp": capability.split(":")[1] if ":" in capability else "bspline5",
            "reference": reference, "frames": frames, "truth": truth,
            "roi": (60, 60, 264, 264) if image_name == "Q" else (20, 20, width - 40, height - 40),
            **({"wrong_peak_centers": images["Q"]["wrong_peak_centers"]} if image_name == "Q" else {}),
        })
    return cases


def _matrix_parameters(case, mode):
    extra = {"gpu_execution": {
        "schema_version": 1, "mode": mode,
        "numerical_mode": "fast", "fused_threads": 512,
    }}
    if case["dtype"] != "uint8":
        extra["intensity_mode"] = "native"
    return DICParameters(
        method="TplMatch", n_workers=1, subset_size=case["subset"],
        search_range=case["search"], step_size=case["step"],
        subpixel_method=case["subpixel"], icgn_interp=case["icgn_interp"],
        icgn_shape=case.get("icgn_shape", "affine"),
        extra=extra,
    )


def _candidate_capture(gpu=False):
    """Capture each completed product frame's switched-set identity."""
    from src.gpu_worker.shinari_gpu_zncc.icgn_reference import candidate_switch_fingerprint

    engines, fingerprints = [], []

    def factory(params, frame_count=None, **kwargs):
        engine = create_gpu_engine(params, frame_count, **kwargs) if gpu else DICEngine(params)
        engines.append(engine)
        return engine

    def progress(completed, total):
        if completed == 0:
            return
        engine = engines[-1]
        if gpu:
            icgn = engine.execution_record.get("icgn", {})
            fingerprint = icgn.get("candidate_switch_fingerprint")
            fingerprints.append(dict(fingerprint) if isinstance(fingerprint, dict) else None)
        else:
            diagnostics = engine.last_icgn_candidate_diagnostics
            fingerprints.append(candidate_switch_fingerprint(diagnostics["state"])
                                if isinstance(diagnostics, dict) else None)
    return factory, progress, fingerprints


def _matrix_cpu_result(case):
    if case["case_id"] == "C19":
        factory, progress, fingerprints = _candidate_capture()
        started = time.perf_counter()
        outcome = execute_frame_sequence(
            _matrix_parameters(case, "cpu"), case["reference"], case["roi"],
            lambda: iter(case["frames"]), len(case["frames"]),
            engine_factory=factory, progress_cb=progress,
        )
        outcome.execution_meta["candidate_switch_frames"] = fingerprints
        return outcome, time.perf_counter() - started
    return _run_product_path(
        case["reference"], case["frames"], case["roi"],
        _matrix_parameters(case, "cpu"),
    )


def _matrix_gpu_result(case, plan):
    """Reuse one live probe; still validate each case's static prerequisites."""
    params = _matrix_parameters(case, "required")
    started = time.perf_counter()
    if "probe_failure" in plan:
        raise plan["probe_failure"]
    try:
        current_plan = plan_gpu_execution(
            params, case["reference"], case["roi"], len(case["frames"]),
            prevalidated_gpu_plan=plan.get("validated"),
        )
    except Exception as exc:
        if "validated" not in plan:
            plan["probe_failure"] = exc
        raise
    plan["validated"] = current_plan
    capture = {}
    fingerprints = None
    if case["case_id"] == "C19":
        factory, progress, fingerprints = _candidate_capture(gpu=True)
        capture = {"gpu_engine_factory": factory, "progress_cb": progress}
    outcome = execute_frame_sequence(
        params, case["reference"], case["roi"],
        lambda: iter(case["frames"]), len(case["frames"]), prevalidated_plan=current_plan,
        **capture,
    )
    if fingerprints is not None:
        outcome.execution_meta["candidate_switch_frames"] = fingerprints
    return outcome, time.perf_counter() - started


def _matrix_truth_rmse(case, cpu_results, gpu_results):
    cpu_errors, gpu_errors = [], []
    if len(cpu_results) != len(case["frames"]) or len(gpu_results) != len(case["frames"]):
        return None, None, 0
    point_count = 0
    for truth, cpu, gpu in zip(case["truth"], cpu_results, gpu_results):
        left = np.asarray(cpu.displacements, dtype=np.float64)
        right = np.asarray(gpu.displacements, dtype=np.float64)
        if left.shape != right.shape:
            return None, None, 0
        mask = np.isfinite(left).all(axis=-1) & np.isfinite(right).all(axis=-1)
        # TruthCase is a field on the reference scene. DICResult.grid_x/y
        # track the displaced points, so use one common reference grid.
        u, v = truth.displacement(cpu.ref_x, cpu.ref_y)
        expected = np.stack((u, v), axis=-1)
        mask &= np.isfinite(expected).all(axis=-1)
        if case["case_id"] == "C19":
            from tests.icgn_candidate_support import wrong_peak_neighborhood_mask
            mask &= ~wrong_peak_neighborhood_mask(cpu.ref_x, cpu.ref_y, case["wrong_peak_centers"])
        point_count += int(mask.sum())
        cpu_errors.append((left[mask] - expected[mask]).ravel())
        gpu_errors.append((right[mask] - expected[mask]).ravel())
    if not point_count:
        return None, None, 0
    return (
        float(np.sqrt(np.mean(np.concatenate(cpu_errors) ** 2))),
        float(np.sqrt(np.mean(np.concatenate(gpu_errors) ** 2))),
        point_count,
    )


def _matrix_repeated_arrays_equal(results):
    if len(results) not in (2, 4):
        return False
    half = len(results) // 2
    for first, second in zip(results[:half], results[half:]):
        first_arrays = {key: value for key, value in vars(first).items() if isinstance(value, np.ndarray)}
        second_arrays = {key: value for key, value in vars(second).items() if isinstance(value, np.ndarray)}
        if not first_arrays or first_arrays.keys() != second_arrays.keys():
            return False
        for key, left in first_arrays.items():
            right = second_arrays[key]
            if left.shape != right.shape or left.dtype != right.dtype or left.tobytes() != right.tobytes():
                return False
    return True


def _matrix_metrics(case, cpu, gpu, cpu_seconds, gpu_seconds):
    icgn = case["subpixel"] == "icgn"
    failures = _validate_gpu_metadata(
        gpu.execution_meta, icgn_interpolation=case["icgn_interp"] if icgn else None,
    )
    values = _numeric_differences(cpu.results, gpu.results)
    numeric_failures, p99, maximum, outliers, corr_p99, corr_max, strain_max, jac_shape, jac_mask, jac_max, grid_max = values
    failures.extend(numeric_failures)
    affine_failures, affine_max, affine_compared = _affine_differences(cpu.results, gpu.results)
    if icgn:
        failures.extend(affine_failures)
        if not affine_compared:
            failures.append("the IC-GN results carry no affine gradients")
    limits = TOLERANCE_DEFAULTS["icgn" if icgn else "zncc"]
    for value, limit, message in (
        (p99, limits["p99_atol"], "99th-percentile displacement difference exceeds the limit"),
        (maximum, limits["max_atol"], "maximum displacement difference exceeds the limit"),
        (grid_max, limits["max_atol"], "maximum tracked grid-coordinate difference exceeds the limit"),
        (outliers, limits["outlier_fraction_atol"], "fraction of displacement differences above 0.005 px exceeds the limit"),
        (corr_p99, limits["correlation_p99_atol"], "99th-percentile correlation difference exceeds the limit"),
        (corr_max, limits["correlation_max_atol"], "maximum correlation difference exceeds the limit"),
        (strain_max, limits["strain_max_atol"], "maximum strain difference exceeds the limit"),
        (jac_max, limits["jacobian_max_atol"], "maximum in-plane Jacobian difference exceeds the limit"),
        (affine_max, limits["affine_max_atol"], "maximum affine gradient difference exceeds the limit"),
    ):
        if limit is not None and (not np.isfinite(value) or value > limit):
            failures.append(message)
    truth_cpu, truth_gpu, points = _matrix_truth_rmse(case, cpu.results, gpu.results)
    if not points or truth_gpu > truth_cpu * 1.02:
        failures.append("GPU truth RMSE exceeds 1.02 times the CPU truth RMSE")
    if not points or truth_gpu > (0.02 if icgn else 0.10):
        failures.append("GPU truth RMSE exceeds the limit")
    repeated = _matrix_repeated_arrays_equal(gpu.results)
    if not repeated:
        failures.append("repeated frames differ between the first and the second pass")
    metrics = {
        "cpu_seconds": cpu_seconds, "gpu_seconds": gpu_seconds,
        "speedup": cpu_seconds / gpu_seconds if gpu_seconds > 0.0 else 0.0,
        "truth_rmse_cpu_px": truth_cpu, "truth_rmse_gpu_px": truth_gpu,
        "paired_valid_points": points,
        "p99_displacement_difference_px": p99,
        "max_displacement_difference_px": maximum,
        "displacement_outlier_fraction": outliers,
        "p99_correlation_difference": corr_p99,
        "max_correlation_difference": corr_max,
        "max_strain_difference": strain_max,
        "inplane_jacobian_shapes_equal": jac_shape,
        "inplane_jacobian_finite_masks_equal": jac_mask,
        "max_inplane_jacobian_difference": jac_max,
        "max_grid_difference_px": grid_max,
        "affine_gradients_compared": affine_compared,
        "max_affine_gradient_difference": affine_max if affine_compared else None,
        "valid_point_sets_equal": not numeric_failures and (not icgn or not affine_failures),
        "planned_backend": gpu.execution_meta.get("planned_backend"),
        "actual_backend": gpu.execution_meta.get("actual_backend"),
        "cpu_fallback": gpu.execution_meta.get("cpu_fallback"),
        "gpu_metadata_valid": not _validate_gpu_metadata(
            gpu.execution_meta, icgn_interpolation=case["icgn_interp"] if icgn else None,
        ),
        "repeated_frames_equal": repeated,
    }
    if case["case_id"] == "C19":
        left = cpu.execution_meta.get("candidate_switch_frames", [])
        right = gpu.execution_meta.get("candidate_switch_frames", [])
        paired = (len(left) == len(right) == len(case["frames"])
                  and all(isinstance(a, dict) and isinstance(b, dict) and a == b
                          for a, b in zip(left, right)))
        exercised = paired and all(type(a.get("count")) is int and a["count"] >= 6 for a in left)
        metrics.update(candidate_switch_frames_cpu=left, candidate_switch_frames_gpu=right,
                       candidate_switch_sets_equal=paired, candidate_switch_exercised=exercised)
        if not paired:
            failures.append("CPU and GPU candidate-switch sets differ")
        if not exercised:
            failures.append("C19 must switch at least six points in each frame")
    # Missing comparison values are explicit JSON null, never nonfinite JSON.
    metrics = {key: None if isinstance(value, float) and not np.isfinite(value) else value for key, value in metrics.items()}
    return failures, metrics


def _matrix_identity(token):
    candidate = _read_qualification_payload()
    if (
        _validate_qualification_manifest_shape(candidate) != "candidate"
        or candidate.get("candidate_token") != token
        or os.environ.get("SHINARI_GPU_QUALIFICATION_SELFTEST", "") != token
    ):
        raise ValueError("the qualification candidate does not match this session")
    runtime = _qualified_runtime_fingerprint(candidate)
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("the qualification candidate runtime identity is unavailable")
    return {
        "qualification_session": token,
        "product_integration_hash": _product_integration_hash(_ROOT),
        "worker_identity": _expected_runtime_identity(_ROOT),
        "product_environment": _current_product_environment(),
        "runtime_fingerprint": runtime,
    }


def _matrix_directory(path):
    explicit = os.environ.get("SHINARI_GPU_QUALIFICATION_REPORTS", "").strip()
    if explicit:
        root = Path(explicit).expanduser().resolve()
    elif os.environ.get("LOCALAPPDATA", "").strip():
        root = (Path(os.environ["LOCALAPPDATA"]) / "SHINARI-2D" / "gpu" / "qualification-reports").resolve()
    else:
        root = (_ROOT / "work" / "gpu_qualification").resolve()
    destination = path.absolute()
    destination.relative_to(root)
    _matrix_reject_links(destination, root)
    destination.resolve().relative_to(root)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _matrix_reject_links(path, root):
    current = path
    while True:
        if current.exists() or current.is_symlink():
            info = current.lstat()
            if current.is_symlink() or int(getattr(info, "st_file_attributes", 0)) & 0x400:
                raise ValueError("qualification report path contains a link/reparse point")
        if current == root:
            break
        if current.parent == current:
            raise ValueError("qualification report path escaped its root")
        current = current.parent


def _matrix_write_report(directory, report):
    destination = directory / ("case_" + report["case_id"] + ".json")
    _matrix_reject_links(destination, directory)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", delete=False,
            dir=directory, prefix=f".{destination.name}.", suffix=".tmp",
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_matrix(args):
    try:
        directory = _matrix_directory(args.output_dir)
        identity = _matrix_identity(args.qualification_session)
        cases = _matrix_cases(_matrix_images())
    except Exception as exc:
        print(f"[FAIL] matrix preparation: {type(exc).__name__}: {exc}")
        return 2
    plan = {}
    for case in cases:
        metrics = {
            "cpu_seconds": 0.0, "gpu_seconds": 0.0, "speedup": 0.0,
            "truth_rmse_cpu_px": 0.0, "truth_rmse_gpu_px": 0.0,
        }
        points = 0
        metadata = {}
        try:
            cpu, cpu_seconds = _matrix_cpu_result(case)
            metrics["cpu_seconds"] = cpu_seconds
            points = int(cpu.results[0].correlation.size) if cpu.results else 0
            gpu, gpu_seconds = _matrix_gpu_result(case, plan)
            metadata = gpu.execution_meta
            metrics["gpu_seconds"] = gpu_seconds
            failures, metrics = _matrix_metrics(case, cpu, gpu, cpu_seconds, gpu_seconds)
        except Exception as exc:
            failures = [type(exc).__name__]
        metadata = metadata if isinstance(metadata, dict) else {}
        record = metadata.get("provider_record", {})
        record = record if isinstance(record, dict) else {}
        icgn_record = record.get("icgn", {})
        icgn_record = icgn_record if isinstance(icgn_record, dict) else {}
        report = {
            "schema_version": 1, "case_id": case["case_id"],
            "capability": case["capability"], "passed": not failures,
            "failures": failures, "metrics": metrics,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **identity,
            "actual_device": str(record.get("last_actual_device", "")),
            "actual_algorithm": str(record.get("last_algorithm", "")),
            "image_edge_policy": str(record.get("image_edge_policy", "")),
            "cpu_fallback": metadata.get("cpu_fallback"),
            "actual_subpixel_method": str(record.get("last_subpixel_method", "")),
            "actual_icgn_interpolation": str(icgn_record.get("interpolation", "")),
            "case": {
                **{key: case[key] for key in (
                    "image", "dtype", "subset", "search", "step", "subpixel", "icgn_interp",
                )},
                "points": points, "frames": len(case["frames"]), "fused_threads": 512,
                "displacement_outlier_threshold_px": DISPLACEMENT_OUTLIER_THRESHOLD_PX,
            },
        }
        try:
            _matrix_write_report(directory, report)
        except Exception as exc:
            print(f"[FAIL] matrix report: {type(exc).__name__}: {exc}")
            return 2
        print(f"{case['case_id']}: {'PASS' if report['passed'] else 'FAIL'}")
    return 0



PROGRESSIVE_CASES = (
    ("P01", "progressive:parabola"),
    ("P02", "progressive:gaussian"),
    ("P03", "progressive:icgn:bspline3"),
    ("P04", "progressive:icgn:bspline5"),
    # The final IC-GN with the quadratic shape function, on curved frames.
    ("P05", "progressive:quadratic:icgn:bspline3"),
    ("P06", "progressive:quadratic:icgn:bspline5"),
    # The final IC-GN at four intermediate sizes of one analysis: the largest
    # appears first, the smaller ones in a later frame, and the largest is
    # used again after them (P09 and P10 on curved frames).
    ("P07", "progressive:icgn:bspline3"),
    ("P08", "progressive:icgn:bspline5"),
    ("P09", "progressive:quadratic:icgn:bspline3"),
    ("P10", "progressive:quadratic:icgn:bspline5"),
)
PROGRESSIVE_FIXTURES = {"affine": "progressive-edge-retention-v1",
                        "quadratic": "progressive-edge-retention-quadratic-v1"}
# Cases with their own scene (_progressive_session_order_reference). Up to
# 1.24.0 every CUDA IC-GN session of one analysis shared one kernel function
# and set its dynamic shared-memory limit only when it was made, so a session
# made later for a smaller size lowered the limit below a larger session's
# need, and the next launch of that larger session failed.
PROGRESSIVE_SESSION_ORDER_CASES = ("P07", "P08", "P09", "P10")
PROGRESSIVE_SESSION_ORDER_FIXTURES = {"affine": "progressive-session-order-v1",
                                      "quadratic": "progressive-session-order-quadratic-v1"}
# Measurement point (x, y) of that scene -> side (px) of the square of one
# constant value centred on it. The stage whose subset fits inside the square
# fails as reference_subset_is_flat, so in a frame with a small translation
# the point keeps the next larger size: 33, 29, 25 and 21. In a frame with a
# 13.2 px translation every inner point keeps 33, because the 4 px local
# search of the next stage would leave the 15 px capture range.
PROGRESSIVE_SESSION_ORDER_FLAT = {(39, 39): 29, (103, 39): 25, (71, 71): 21, (39, 103): 17}
# Second derivatives (d2u/dx2, d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2;
# 1/px) of the quadratic fixture's displacement about the image centre: at
# most about 1.4 px at the image corners and 0.07 px at the edge of a 33 px
# subset, so the chain's stages and the edge fallback stay those of the
# affine fixture while the second-order terms are far from zero.
PROGRESSIVE_QUADRATIC_SECOND = (3.0e-4, -1.0e-4, 2.0e-4, -2.0e-4, 1.0e-4, -3.0e-4)
PROGRESSIVE_CONFIG = {
    "enabled": True, "start_subset_size": 33, "subset_step": 4,
    "refine_search_radii": [4, 8, 12],
}
PROGRESSIVE_METRIC_LIMITS = {
    "zncc": {"p99_displacement_difference_px": 1e-3,
             "max_displacement_difference_px": 0.2,
             "displacement_outlier_fraction": 1e-4,
             "p99_correlation_difference": 2e-3,
             "max_correlation_difference": 2e-3,
             "max_strain_difference": 5e-3,
             "max_inplane_jacobian_difference": 5e-3,
             "max_grid_difference_px": 0.2},
    "icgn": {"p99_displacement_difference_px": 1.5e-2,
             "max_displacement_difference_px": 3e-2,
             "p99_correlation_difference": 2e-3,
             "max_correlation_difference": 2e-3,
             "max_strain_difference": 8e-3,
             "max_inplane_jacobian_difference": 8e-3,
             "max_grid_difference_px": 3e-2},
}
PROGRESSIVE_REQUIRED_FLAGS = (
    "numeric_masks_equal", "selected_subset_sizes_equal", "diagnostics_equal",
    "cuda_stages_proven", "repeated_frames_equal", "target_stage_exercised",
    "edge_fallback_exercised", "retained_larger_exercised",
    "low_texture_cpu_parity", "grid_strain_only",
)
# P07-P10: the same CPU/GPU agreement, and the session order really occurred
# (see _progressive_session_order). They have no low-texture frame.
PROGRESSIVE_SESSION_ORDER_REQUIRED_FLAGS = (
    "numeric_masks_equal", "selected_subset_sizes_equal", "diagnostics_equal",
    "cuda_stages_proven", "repeated_frames_equal", "target_stage_exercised",
    "retained_larger_exercised", "icgn_session_order_exercised", "grid_strain_only",
)


def _progressive_required_flags(case):
    """The flags that must all be true for this progressive case to pass."""
    if case["case_id"] in PROGRESSIVE_SESSION_ORDER_CASES:
        return PROGRESSIVE_SESSION_ORDER_REQUIRED_FLAGS
    return PROGRESSIVE_REQUIRED_FLAGS


def _progressive_case_record(case):
    """The fixed conditions that a progressive report states (and the recorder expects).

    The result is a new dict each time; it shares no list with PROGRESSIVE_CONFIG.
    """
    return {"fixture": case["fixture"], "frames": len(case["frames"]),
            "dtype": case["dtype"], "subset": case["subset"], "search": case["search"],
            "step": case["step"], "subpixel": case["subpixel"],
            "icgn_interp": case["icgn_interp"], "icgn_shape": case["icgn_shape"],
            "progressive": {key: list(value) if isinstance(value, list) else value
                            for key, value in PROGRESSIVE_CONFIG.items()}}


def _progressive_session_order(results, target):
    """Replay the CUDA IC-GN sessions of a progressive analysis from its sizes.

    The worker (progressive_backend.ProgressiveZNCCSession) makes the session
    of the target size when it starts and the session of an intermediate size
    the first time a point keeps that size; in every frame it refines the
    retained points size by size in ascending order. ``results`` are the
    product results of the frames in order; ``progressive_subset_size`` holds
    each point's kept size (0 for a failed point). Up to 1.24.0 each new
    session set the shared kernel's dynamic shared-memory limit to its own
    need, which grows with the size, so a launch of a size larger than the
    session made last failed. The returned count is that of such launches.
    """
    created = [int(target)]
    launches = 0
    for result in results:
        sizes = getattr(result, "progressive_subset_size", None)
        if sizes is None:
            continue
        for size in sorted({int(value) for value in np.asarray(sizes).ravel() if int(value) > 0}):
            if size not in created:
                created.append(size)
            elif size > created[-1]:
                launches += 1
    return {"icgn_session_creation_order": created,
            "intermediate_subset_sizes": sorted(created[1:]),
            "larger_session_launches_after_smaller_creation": launches}


def _progressive_session_order_exercised(order):
    """At least two intermediate sizes, a smaller one made after a larger one,
    and a later launch of a size larger than the session made last."""
    made = order["icgn_session_creation_order"][1:]
    return bool(
        len(order["intermediate_subset_sizes"]) >= 2
        and any(later < earlier for index, earlier in enumerate(made) for later in made[index + 1:])
        and order["larger_session_launches_after_smaller_creation"] > 0)


def _curved_frame(reference, shift, second):
    """``reference`` moved by ``shift`` plus a quadratic field about the image centre.

    u(x, y) = shift_x + uxx dx^2/2 + uxy dx dy + uyy dy^2/2 (likewise v) with
    (dx, dy) from the image centre; the inverse map is found by fixed-point
    iteration, then resampled with cubic interpolation and reflected borders.
    """
    height, width = reference.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    uxx, uxy, uyy, vxx, vxy, vyy = second
    x, y = xx.copy(), yy.copy()
    for _ in range(40):
        dx, dy = x - cx, y - cy
        u = shift[0] + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy
        v = shift[1] + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy
        x, y = xx - u, yy - v
    return cv2.remap(reference, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def _progressive_session_order_reference():
    """160 x 160 uint8 speckle with the squares of PROGRESSIVE_SESSION_ORDER_FLAT.

    The grid step of 32 px keeps every square out of the 33 px subsets of the
    other points. The squares hold the rounded image mean, which the 8-bit
    intensity normalization subtracts (the ROI is the whole image), so they
    become exactly zero: OpenCV's statistics of a constant 29 px float32
    template with any other value carry roundoff variance, and the GPU
    matcher refuses such a reference (validate_constant_template_statistics).
    """
    from src.core.dic_engine import INTENSITY_STAGE_AFTER_PREPROCESS, compute_intensity_normalization

    rng = np.random.default_rng(20261112)
    image = cv2.GaussianBlur(rng.normal(size=(160, 160)), (0, 0), 0.8)
    reference = np.rint(20 + 215 * (image - image.min()) / np.ptp(image)).astype(np.uint8)
    flat = np.zeros(reference.shape, dtype=bool)
    for (x, y), side in PROGRESSIVE_SESSION_ORDER_FLAT.items():
        half = side // 2
        flat[y - half:y + half + 1, x - half:x + half + 1] = True
    value = int(np.rint(reference[~flat].mean()))
    reference[flat] = value
    norm = compute_intensity_normalization(
        reference.astype(np.float32), None, integer_source=True, source_dtype="uint8",
        stage=INTENSITY_STAGE_AFTER_PREPROCESS)
    if norm.offset != value:
        raise AssertionError("the constant squares do not normalize to zero")
    return reference


def _progressive_cases():
    """Small independent scenes exercising target, edge fallback and retention.

    P05 and P06 (quadratic shape) use the same reference and translations
    with the curved field PROGRESSIVE_QUADRATIC_SECOND added. P07-P10 use
    _progressive_session_order_reference with the large translation first:
    frame 1 keeps the inner points at 33, frame 2 keeps them at 33, 29, 25,
    21 or the target 15, so that frame makes the sessions 21, 25 and 29 after
    33 and then launches 33 again; frames 3 and 4 repeat 1 and 2.
    """
    rng = np.random.default_rng(20261013)
    image = cv2.GaussianBlur(rng.normal(size=(128, 128)), (0, 0), 0.8)
    reference = np.rint(20 + 215 * (image - image.min()) / np.ptp(image)).astype(np.uint8)
    shifts = ((0.35, -0.25), (13.2, -0.25))

    def translated(image, shift_list):
        height, width = image.shape
        return [cv2.warpAffine(image, np.float32([[1, 0, u], [0, 1, v]]),
                               (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT_101)
                for u, v in shift_list]

    frames = translated(reference, shifts)
    curved = [_curved_frame(reference, shift, PROGRESSIVE_QUADRATIC_SECOND) for shift in shifts]
    order_reference = _progressive_session_order_reference()
    order_shifts = shifts[::-1]
    order_frames = translated(order_reference, order_shifts)
    order_curved = [_curved_frame(order_reference, shift, PROGRESSIVE_QUADRATIC_SECOND)
                    for shift in order_shifts]
    cases = []
    for name, capability in PROGRESSIVE_CASES:
        method = capability.removeprefix("progressive:")
        shape = "quadratic" if method.startswith("quadratic:") else "affine"
        method = method.removeprefix("quadratic:")
        if name in PROGRESSIVE_SESSION_ORDER_CASES:
            scene, pair = order_reference, order_curved if shape == "quadratic" else order_frames
            step, fixture = 32, PROGRESSIVE_SESSION_ORDER_FIXTURES[shape]
        else:
            scene, pair = reference, curved if shape == "quadratic" else frames
            step, fixture = 16, PROGRESSIVE_FIXTURES[shape]
        height, width = scene.shape
        cases.append({"case_id": name, "capability": capability,
                      "reference": scene, "frames": pair + pair,
                      "roi": (0, 0, width, height), "dtype": "uint8", "subset": 15,
                      "search": 15, "step": step,
                      "subpixel": method.split(":")[0],
                      "icgn_interp": method.split(":")[-1] if "icgn:" in method else "bspline5",
                      "icgn_shape": shape, "fixture": fixture})
    return cases


def _progressive_parameters(case, mode):
    params = _matrix_parameters(case, mode)
    params.extra["progressive_subset"] = dict(PROGRESSIVE_CONFIG)
    params.icgn_seed_retry = False
    return params


def _progressive_cuda_proven(metadata, case):
    if not isinstance(metadata, dict):
        return False
    if any(metadata.get(key) != value for key, value in (
        ("planned_backend", "gpu"), ("actual_backend", "gpu"),
        ("gpu_attempted", True), ("cpu_fallback", False), ("completed", True),
    )):
        return False
    record = metadata.get("provider_record", {})
    if not isinstance(record, dict):
        return False
    progress = record.get("progressive", {})
    if not isinstance(progress, dict):
        return False
    stages = progress.get("stages", [])
    icgn = record.get("icgn", {})
    kernel_ms = record.get("last_kernel_ms")
    return bool(
        str(record.get("last_actual_device", "")).startswith("cuda:")
        and "+" not in str(record.get("last_actual_device", ""))
        and record.get("last_cpu_verified_subsets") == 0
        and record.get("image_edge_policy") == "one_sided"
        and type(kernel_ms) in (int, float) and np.isfinite(kernel_ms) and kernel_ms > 0
        and record.get("last_subpixel_method") == case["subpixel"]
        and record.get("last_algorithm") in ("cupy-fused-shared", "cupy-fused-global")
        and (case["subpixel"] != "icgn" or (
            isinstance(icgn, dict) and icgn.get("interpolation") == case["icgn_interp"]
            and icgn.get("shape", "affine") == case.get("icgn_shape", "affine")
            and str(icgn.get("actual_device", "")).startswith("cuda:")
            and "+" not in str(icgn.get("actual_device", ""))))
        and progress.get("numerical_device") == "cuda"
        and progress.get("row_status_semantics") == "progressive-match-v1"
        and progress.get("config") == {"subset_sequence": [33, 29, 25, 21, 17, 15],
                                     "refine_search_radii": [4, 8, 12]}
        and isinstance(stages, list) and len(stages) == 6
        and all(isinstance(stage, dict) for stage in stages)
        and [stage.get("subset_size") for stage in stages] == [33, 29, 25, 21, 17, 15]
        and all(type(stage.get("accepted_count")) is int for stage in stages)
    )


def _progressive_unsafe_inputs(case):
    unsafe = {**case, "dtype": "float32"}
    params = _progressive_parameters(unsafe, "required")
    reference = case["reference"].astype(np.float32) / np.float32(85) - np.float32(1.5)
    # Positive tiny variance exercises the existing texture guard; an exactly
    # constant window can have nonpositive rounded variance and follows a
    # different established kernel policy.
    flat = reference.copy()
    nearflat = (2.8 + np.random.default_rng(20261014).normal(0, 0.003, (60, 60))).astype(np.float32)
    # A local low-texture patch keeps its mean distinct from the complete
    # search-window mean. A full-frame offset disappears in the CUDA kernel's
    # common-mean subtraction and does not exercise this guard.
    flat[34:94, 34:94] = nearflat
    return reference, flat, params


def _progressive_unsafe_evidence(case):
    import hashlib
    from src.core.dic_engine import compute_intensity_normalization, apply_intensity_normalization
    reference, current, _params = _progressive_unsafe_inputs(case)
    norm = compute_intensity_normalization(reference, case["roi"], integer_source=False,
                                          source_dtype="float32", stage="before_preprocess")
    normalized = apply_intensity_normalization(current, norm).astype(np.float64)
    # S33/R15 at (71,71): common mean over the 63x63 search region, then
    # variance of the central 33x33 candidate. This is fixture evidence,
    # not a replacement for the CUDA arithmetic/guard result.
    patch = normalized[40:103, 40:103]
    window = normalized[55:88, 55:88]
    offset = float(patch.mean())
    q = window - offset
    variance = float(np.var(q))
    sum_square_mean = float(np.mean(q * q))
    return {"fixture_id": "local-nearflat-v1", "region_xywh": [34, 34, 60, 60],
            "reference_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
            "current_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
            "normalization_offset": norm.offset, "normalization_scale_log2": norm.scale_log2,
            "search_common_mean": offset, "candidate_mean_minus_search_mean": float(q.mean()),
            "candidate_variance": variance, "candidate_sum_square_mean": sum_square_mean,
            "relative_variance": variance / sum_square_mean,
            "existing_guard_fraction": 1e-4}


def _progressive_low_texture_passed(metrics, case):
    """Use the same numerical limits for the difficult low-variance frame."""
    if not isinstance(metrics, dict):
        return False
    limits = PROGRESSIVE_METRIC_LIMITS["icgn" if case["subpixel"] == "icgn" else "zncc"]
    return bool(
        all(metrics.get(key) is True for key in (
            "numeric_masks_equal", "selected_subset_sizes_equal", "diagnostics_equal", "cuda_stages_proven"))
        and all(type(metrics.get(key)) in (int, float) and np.isfinite(metrics[key])
                and 0 <= metrics[key] <= limit for key, limit in limits.items()))


def _progressive_low_texture_metrics(case):
    """CPU and required GPU must complete the former GPU-only rejection case."""
    from dataclasses import replace
    reference, flat, params = _progressive_unsafe_inputs(case)
    cpu_params = replace(params, extra={**params.extra, "gpu_execution": {"mode": "cpu"}})
    cpu, _ = _run_product_path(reference, [flat], case["roi"], cpu_params)
    gpu, _ = _run_product_path(reference, [flat], case["roi"], params)
    numeric, p99, maximum, outliers, cp99, cmax, strain, jshape, jmask, jac, grid = _numeric_differences(cpu.results, gpu.results)
    pairs = list(zip(cpu.results, gpu.results))
    return {
        "p99_displacement_difference_px": p99, "max_displacement_difference_px": maximum,
        "displacement_outlier_fraction": outliers,
        "p99_correlation_difference": cp99, "max_correlation_difference": cmax,
        "max_strain_difference": strain, "max_inplane_jacobian_difference": jac,
        "max_grid_difference_px": grid, "numeric_masks_equal": not numeric and jshape and jmask,
        "selected_subset_sizes_equal": len(pairs) == 1 and all(
            np.array_equal(a.progressive_subset_size, b.progressive_subset_size) for a, b in pairs),
        "diagnostics_equal": len(pairs) == 1 and all(
            a.progressive_diagnostics == b.progressive_diagnostics for a, b in pairs),
        "cuda_stages_proven": _progressive_cuda_proven(gpu.execution_meta, case),
    }


def _progressive_metrics(case, cpu, gpu, seconds_cpu, seconds_gpu, low_texture):
    """Compare the four frames; ``low_texture`` is unused for P07-P10."""
    values = _numeric_differences(cpu.results, gpu.results)
    numeric, p99, maximum, outliers, cp99, cmax, strain, jshape, jmask, jac, grid = values
    pairs = list(zip(cpu.results, gpu.results))
    sizes_equal = len(pairs) == 4 and all(
        a.progressive_subset_size is not None and b.progressive_subset_size is not None
        and np.array_equal(a.progressive_subset_size, b.progressive_subset_size) for a, b in pairs)
    diag_equal = len(pairs) == 4 and all(a.progressive_diagnostics == b.progressive_diagnostics for a, b in pairs)
    diagnostics = [r.progressive_diagnostics or {} for r in cpu.results]
    metrics = {
        "cpu_seconds": seconds_cpu, "gpu_seconds": seconds_gpu,
        "p99_displacement_difference_px": p99, "max_displacement_difference_px": maximum,
        "displacement_outlier_fraction": outliers, "p99_correlation_difference": cp99,
        "max_correlation_difference": cmax, "max_strain_difference": strain,
        "max_inplane_jacobian_difference": jac, "max_grid_difference_px": grid,
        "numeric_masks_equal": not numeric and jshape and jmask,
        "selected_subset_sizes_equal": sizes_equal, "diagnostics_equal": diag_equal,
        "cuda_stages_proven": _progressive_cuda_proven(gpu.execution_meta, case),
        "repeated_frames_equal": _matrix_repeated_arrays_equal(gpu.results),
        "target_stage_exercised": any(d.get("target_subset_success_count", 0) > 0 for d in diagnostics),
        "edge_fallback_exercised": any(d.get("single_pass_fallback_count", 0) > 0 for d in diagnostics),
        "retained_larger_exercised": any(d.get("intermediate_subset_return_count", 0) > 0 for d in diagnostics),
    }
    if case["case_id"] in PROGRESSIVE_SESSION_ORDER_CASES:
        # The sizes the GPU kept, frame by frame (equal to the CPU's when
        # selected_subset_sizes_equal holds).
        order = _progressive_session_order(gpu.results, case["subset"])
        metrics.update(order)
        metrics["icgn_session_order_exercised"] = _progressive_session_order_exercised(order)
    else:
        metrics["low_texture_cpu_parity"] = low_texture
    metrics["grid_strain_only"] = all(
        getattr(r, field, None) is None for r in gpu.results for field in AFFINE_FIELDS)
    limits = PROGRESSIVE_METRIC_LIMITS["icgn" if case["subpixel"] == "icgn" else "zncc"]
    failures = list(numeric)
    failures.extend(key for key in _progressive_required_flags(case) if metrics[key] is not True)
    failures.extend(key for key, limit in limits.items() if not np.isfinite(metrics[key]) or metrics[key] > limit)
    return failures, {key: None if isinstance(value, float) and not np.isfinite(value) else value
                      for key, value in metrics.items()}


def _run_progressive_matrix(args):
    try:
        directory = _matrix_directory(args.output_dir)
        identity = _matrix_identity(args.qualification_session)
        cases = _progressive_cases()
    except Exception as exc:
        print(f"[FAIL] progressive preparation: {type(exc).__name__}: {exc}")
        return 2
    for case in cases:
        order_case = case["case_id"] in PROGRESSIVE_SESSION_ORDER_CASES
        metrics, record, low_texture = {}, {}, {}
        try:
            cpu, cpu_s = _run_product_path(case["reference"], case["frames"], case["roi"],
                                         _progressive_parameters(case, "cpu"))
            gpu, gpu_s = _run_product_path(case["reference"], case["frames"], case["roi"],
                                         _progressive_parameters(case, "required"))
            record = gpu.execution_meta.get("provider_record", {})
            low_texture_passed = None
            if not order_case:
                low_texture = _progressive_low_texture_metrics(case)
                low_texture_passed = _progressive_low_texture_passed(low_texture, case)
            failures, metrics = _progressive_metrics(case, cpu, gpu, cpu_s, gpu_s, low_texture_passed)
        except Exception as exc:
            failures = [type(exc).__name__ + ": " + str(exc)]
        report = {"schema_version": 1, "case_id": case["case_id"],
                  "capability": case["capability"], "passed": not failures,
                  "failures": failures, "metrics": metrics,
                  "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **identity,
                  "case": _progressive_case_record(case),
                  "provider_record": record}
        if not order_case:
            report["low_texture_fixture"] = _progressive_unsafe_evidence(case)
            report["low_texture_metrics"] = {
                key: None if isinstance(value, float) and not np.isfinite(value) else value
                for key, value in low_texture.items()
            }
        _matrix_write_report(directory, report)
        print(f"{case['case_id']}: {'PASS' if report['passed'] else 'FAIL'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check CPU/GPU agreement through the isolated CUDA product path "
            "on synthetic speckle images with integer translations in single-case mode. "
            "Accuracy against the known translations is not evaluated in that mode; "
            "--matrix also evaluates errors against known deformations. This is not "
            "the final qualification. Each single-case limit applies to an absolute "
            "CPU/GPU difference over paired finite entries; entries that are "
            "non-finite in both results are omitted, and a difference in "
            "which entries are finite is a failure. An unavailable GPU or a "
            "CPU fallback is also a failure. The final qualification record "
            "applies its own fixed limits regardless of these options."
        ),
    )
    parser.add_argument(
        "--size", type=int, default=1000, help="image side length, px"
    )
    parser.add_argument("--subset", type=int, default=21, help="subset size, px")
    parser.add_argument("--step", type=int, default=10, help="grid step, px")
    parser.add_argument("--search", type=int, default=12, help="search range, px")
    parser.add_argument(
        "--frames", type=int, default=6,
        help="number of frames, each shifted by integer pixels",
    )
    parser.add_argument(
        "--subpixel", choices=["parabola", "gaussian", "icgn"],
        default="parabola",
        help="subpixel method: parabola or Gaussian peak fitting, or IC-GN",
    )
    parser.add_argument(
        "--icgn-interp", choices=["bspline3", "bspline5"],
        default="bspline5",
        help="IC-GN interpolation of the current frame (with --subpixel icgn)",
    )
    parser.add_argument(
        "--fused-threads", type=int, choices=[512], default=512,
        help="threads per block of the CUDA fused kernel",
    )
    parser.add_argument(
        "--p99-atol", type=float, default=None,
        help="limit on the 99th-percentile displacement difference, px "
             "(default: 0.001; IC-GN: 0.015)",
    )
    parser.add_argument(
        "--max-atol", type=float, default=None,
        help="limit on the maximum displacement difference and on the "
             "maximum tracked grid-coordinate difference, px "
             "(default: 0.2; IC-GN: 0.03)",
    )
    parser.add_argument(
        "--outlier-fraction-atol", type=float, default=None,
        help="limit on the fraction (0-1) of paired finite u/v displacement "
             "differences above the fixed 0.005 px (default: 0.0001; "
             "IC-GN: reported without a limit)",
    )
    parser.add_argument(
        "--correlation-p99-atol", type=float, default=None,
        help="limit on the 99th-percentile correlation difference, "
             "dimensionless (default: 0.002)",
    )
    parser.add_argument(
        "--correlation-max-atol", type=float, default=None,
        help="limit on the maximum correlation difference, dimensionless "
             "(default: 0.002)",
    )
    parser.add_argument(
        "--strain-max-atol", type=float, default=None,
        help="limit on the maximum difference over exx, eyy, and exy, "
             "dimensionless (default: 0.005; IC-GN: 0.008)",
    )
    parser.add_argument(
        "--jacobian-max-atol", type=float, default=None,
        help="limit on the maximum in-plane deformation-gradient determinant "
             "difference, dimensionless (default: 0.005; IC-GN: 0.008)",
    )
    parser.add_argument(
        "--affine-max-atol", type=float, default=None,
        help="limit on the maximum difference of the affine displacement "
             "gradients du/dx, du/dy, dv/dx and dv/dy when both results "
             "carry them, dimensionless (default: IC-GN 0.004; otherwise "
             "not limited)",
    )
    parser.add_argument(
        "--output", type=Path,
        help="write an individual self-check report here; the path must be "
             "inside the product GPU report directory and is given together "
             "with --qualification-session",
    )
    parser.add_argument(
        "--qualification-session", default="",
        help="32-character lowercase hexadecimal session token, given "
             "together with --output",
    )
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--progressive-matrix", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--matrix" in raw_args or "--progressive-matrix" in raw_args:
        tolerance_options = {"--" + name.replace("_", "-") for name in TOLERANCE_DEFAULTS["zncc"]}
        if any(value.split("=", 1)[0] in tolerance_options for value in raw_args):
            parser.error("matrix mode does not accept tolerance arguments")
        # These values belong only to the single-case mode. Even an old choice
        # must not change (or reject) the fixed matrix's configuration.
        single_options = {
            "--size", "--subset", "--step", "--search", "--frames",
            "--subpixel", "--icgn-interp", "--fused-threads", "--output",
        }
        retained = []
        index = 0
        while index < len(raw_args):
            value = raw_args[index]
            if value.split("=", 1)[0] in single_options:
                index += 1 if "=" in value else 2
            else:
                retained.append(value)
                index += 1
        raw_args = retained
    args = parser.parse_args(raw_args)
    if args.matrix or args.progressive_matrix:
        if args.matrix and args.progressive_matrix:
            parser.error("choose one matrix mode")
        if any(getattr(args, name) is not None for name in TOLERANCE_DEFAULTS["zncc"]):
            parser.error("matrix mode does not accept tolerance arguments")
        token = args.qualification_session
        if args.output_dir is None or len(token) != 32 or any(value not in "0123456789abcdef" for value in token):
            parser.error("matrix mode requires output-dir and a lowercase hexadecimal qualification-session")
        return _run_progressive_matrix(args) if args.progressive_matrix else _run_matrix(args)
    _resolve_tolerances(args)
    icgn = str(args.subpixel) == "icgn"

    if args.frames < 1 or args.size < 1 or args.step < 1:
        parser.error("size, step, and frames must be positive")
    if bool(args.output) != bool(args.qualification_session):
        parser.error(
            "output and qualification-session must be supplied together"
        )

    qualification_context = None
    if args.output:
        token = str(args.qualification_session)
        if len(token) != 32 or any(
            character not in "0123456789abcdef" for character in token
        ):
            parser.error(
                "qualification-session must be lowercase hexadecimal"
            )
        qualification_context = {
            "qualification_session": token,
            "product_integration_hash": _product_integration_hash(_ROOT),
            "worker_identity": _expected_runtime_identity(_ROOT),
            "product_environment": _current_product_environment(),
            "runtime_fingerprint": _qualified_runtime_fingerprint(),
        }

    def finish(
        exit_code: int,
        *,
        failures: list[str],
        metrics: dict | None = None,
        execution_metadata: dict | None = None,
    ) -> int:
        if args.output:
            explicit_reports = os.environ.get(
                "SHINARI_GPU_QUALIFICATION_REPORTS", ""
            ).strip()
            if explicit_reports:
                results_root = Path(explicit_reports).expanduser().resolve()
            elif os.environ.get("LOCALAPPDATA", "").strip():
                results_root = (
                    Path(os.environ["LOCALAPPDATA"])
                    / "SHINARI-2D"
                    / "gpu"
                    / "qualification-reports"
                ).resolve()
            else:
                results_root = (
                    _ROOT / "work" / "gpu_qualification"
                ).resolve()
            destination = args.output.resolve()
            try:
                destination.relative_to(results_root)
            except ValueError as exc:
                raise ValueError(
                    "qualification self-check output must be inside the "
                    "product GPU report directory"
                ) from exc
            destination.parent.mkdir(parents=True, exist_ok=True)
            metadata = dict(execution_metadata or {})
            record = metadata.get("provider_record")
            if not isinstance(record, dict):
                record = {}
            case = {
                "displacement_outlier_threshold_px": DISPLACEMENT_OUTLIER_THRESHOLD_PX,
                "size": int(args.size),
                "frames": int(args.frames),
                "subset": int(args.subset),
                "step": int(args.step),
                "search": int(args.search),
                "subpixel": str(args.subpixel),
                "fused_threads": int(args.fused_threads),
            }
            if icgn:
                case["icgn_interp"] = str(args.icgn_interp)
            report = {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "passed": exit_code == 0 and not failures,
                **dict(qualification_context or {}),
                "case": case,
                "failures": list(failures),
                "metrics": dict(metrics or {}),
                "actual_device": str(record.get("last_actual_device", "")),
                "actual_algorithm": str(record.get("last_algorithm", "")),
                "cpu_fallback": metadata.get("cpu_fallback"),
            }
            if icgn:
                icgn_record = record.get("icgn")
                report["actual_subpixel_method"] = str(
                    record.get("last_subpixel_method", "")
                )
                report["actual_icgn_interpolation"] = str(
                    icgn_record.get("interpolation", "")
                    if isinstance(icgn_record, dict) else ""
                )
            temporary = destination.with_name(
                f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
            )
            temporary.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, destination)
            print(f"report: {destination}")
        return int(exit_code)

    print("=== SHINARI-2D isolated GPU connection check (not qualification) ===")
    height = width = int(args.size)
    reference = _speckle(height, width, seed=0)
    frames = [
        np.roll(np.roll(reference, 3 + index, axis=1), 2 + index, axis=0)
        for index in range(args.frames)
    ]
    margin = args.subset + args.search + 5
    roi = (margin, margin, width - 2 * margin, height - 2 * margin)
    if roi[2] <= 0 or roi[3] <= 0:
        parser.error("image size is too small for the subset/search configuration")

    print(
        f"image={height}x{width} subset={args.subset} step={args.step} "
        f"search={args.search} frames={args.frames} subpixel={args.subpixel}"
        + (f" icgn_interp={args.icgn_interp}" if icgn else "")
    )
    try:
        cpu_outcome, cpu_seconds = _run_product_path(
            reference, frames, roi, _parameters(args, "cpu")
        )
        gpu_outcome, gpu_seconds = _run_product_path(
            reference, frames, roi, _parameters(args, "required")
        )
    except (GPUExecutionError, RuntimeError, ValueError) as exc:
        message = (
            "isolated GPU product path did not complete: "
            f"{type(exc).__name__}: {exc}"
        )
        print("[FAIL] " + message)
        return finish(2, failures=[message])

    failures = _validate_gpu_metadata(
        gpu_outcome.execution_meta,
        icgn_interpolation=str(args.icgn_interp) if icgn else None,
    )
    (
        numeric_failures,
        p99_displacement,
        max_displacement,
        displacement_outlier_fraction,
        p99_correlation,
        max_correlation,
        max_strain,
        jacobian_shapes_equal,
        jacobian_finite_masks_equal,
        max_jacobian,
        max_grid,
    ) = _numeric_differences(cpu_outcome.results, gpu_outcome.results)
    failures.extend(numeric_failures)
    affine_failures, max_affine, affine_compared = _affine_differences(
        cpu_outcome.results, gpu_outcome.results
    )
    if icgn or affine_compared:
        failures.extend(affine_failures)
    if icgn and not affine_compared:
        failures.append("the IC-GN results carry no affine gradients")
    if (
        args.affine_max_atol is not None
        and affine_compared
        and max_affine > args.affine_max_atol
    ):
        failures.append("maximum affine gradient difference exceeds the limit")
    if p99_displacement > args.p99_atol:
        failures.append(
            "99th-percentile displacement difference exceeds the limit"
        )
    if max_displacement > args.max_atol:
        failures.append("maximum displacement difference exceeds the limit")
    if max_grid > args.max_atol:
        failures.append(
            "maximum tracked grid-coordinate difference exceeds the limit"
        )
    if (
        args.outlier_fraction_atol is not None
        and displacement_outlier_fraction > args.outlier_fraction_atol
    ):
        failures.append(
            "fraction of displacement differences above 0.005 px exceeds the limit"
        )
    if p99_correlation > args.correlation_p99_atol:
        failures.append(
            "99th-percentile correlation difference exceeds the limit"
        )
    if max_correlation > args.correlation_max_atol:
        failures.append("maximum correlation difference exceeds the limit")
    if max_strain > args.strain_max_atol:
        failures.append("maximum strain difference exceeds the limit")
    if max_jacobian > args.jacobian_max_atol:
        failures.append(
            "maximum in-plane Jacobian difference exceeds the limit"
        )

    speedup = cpu_seconds / max(gpu_seconds, 1e-9)
    print(
        f"CPU={cpu_seconds * 1000:.1f} ms "
        f"GPU={gpu_seconds * 1000:.1f} ms speedup={speedup:.2f}x"
    )
    print(
        "differences: "
        f"displacement p99={p99_displacement:.6g} px, "
        f"max={max_displacement:.6g} px, "
        f">{DISPLACEMENT_OUTLIER_THRESHOLD_PX:g}px fraction={displacement_outlier_fraction:.6g}, "
        f"correlation p99={p99_correlation:.6g}, "
        f"max={max_correlation:.6g}, strain max={max_strain:.6g}, "
        f"in-plane Jacobian max={max_jacobian:.6g}, "
        f"tracked grid max={max_grid:.6g} px"
    )
    record = gpu_outcome.execution_meta.get("provider_record", {})
    print(
        "provider: "
        f"backend={record.get('selected_backend', '')}, "
        f"device={record.get('last_actual_device', '')}, "
        f"algorithm={record.get('last_algorithm', '')}"
    )
    metrics = {
        "cpu_seconds": cpu_seconds,
        "gpu_seconds": gpu_seconds,
        "speedup": speedup,
        "p99_displacement_difference_px": p99_displacement,
        "max_displacement_difference_px": max_displacement,
        "displacement_outlier_fraction": displacement_outlier_fraction,
        "p99_correlation_difference": p99_correlation,
        "max_correlation_difference": max_correlation,
        "max_strain_difference": max_strain,
        "inplane_jacobian_shapes_equal": jacobian_shapes_equal,
        "inplane_jacobian_finite_masks_equal": (
            jacobian_finite_masks_equal
        ),
        "max_inplane_jacobian_difference": max_jacobian,
        "max_grid_difference_px": max_grid,
    }
    if icgn or affine_compared:
        metrics["affine_gradients_compared"] = affine_compared
        metrics["max_affine_gradient_difference"] = max_affine
        print(f"affine gradient max difference={max_affine:.6g}")
    metrics.update(_icgn_timing_metrics(record))
    if failures:
        print("[FAIL] " + "; ".join(failures))
        return finish(
            1,
            failures=failures,
            metrics=metrics,
            execution_metadata=gpu_outcome.execution_meta,
        )
    print(
        "[OK] the current product path passed the connection check. "
        "Run the full qualification suite before enabling it by default."
    )
    return finish(
        0,
        failures=[],
        metrics=metrics,
        execution_metadata=gpu_outcome.execution_meta,
    )


if __name__ == "__main__":
    raise SystemExit(main())
