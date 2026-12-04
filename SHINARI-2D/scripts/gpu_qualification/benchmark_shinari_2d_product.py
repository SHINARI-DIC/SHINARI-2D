"""Compare CPU/GPU DICEngine results and timing for one synthetic fixture.

Run audit_wide_fast_math.py first, then pass its JSON with --math-audit.
The default fixture is a 2048-square image, a 17-pixel subset, 5-pixel step,
and 50-pixel search range. All frames repeat the same fixed-reference pair.
Acceptance limits are project policy for
this fixture, not a DIC standard or a performance guarantee for other inputs.

``--subpixel icgn`` runs the same fixture with fixed-reference IC-GN
(``--icgn-interp``, icgn_fallback="nan", neighbour seed retry on,
strain_source="icgn_affine") on every CPU candidate and on the GPU, and
applies the IC-GN limits in ``ICGN_LIMITS``: equal accept masks (finite
displacement and correlation masks), displacement max/p99, affine gradients,
correlation, strains and Jacobian, and the truth-RMSE ratio. Timings and
pipeline speedup over the fastest CPU IC-GN candidate are reported only.
Without --output, the parabola report is written to
shinari_2d_product_wide_fast.json and an IC-GN report to
shinari_2d_product_wide_icgn_<interp>.json, both in work/gpu_qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

SHINARI_ROOT = Path(__file__).resolve().parents[2]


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
    create_accelerated_engine,
    execution_record,
    process_frames_pipelined,
    provider_for_engine,
)
from src.core.dic_engine import DICEngine, DICParameters  # noqa: E402


def _speckle(size: int, seed: int = 1551) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(115.0, 34.0, (size, size))
    raw = cv2.GaussianBlur(raw, (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


DEFAULT_CPU_WORKERS = (1, 2, 4, 8, 16)
AFFINE_FIELDS = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")
STRAIN_FIELDS = ("exx", "eyy", "exy")
# IC-GN project limits for this fixture (not a DIC standard): displacement in
# px; affine gradients, correlation, strains and Jacobian dimensionless.
ICGN_LIMITS = {
    "max_displacement_abs_diff_px": 3.0e-2,
    "max_p99_displacement_abs_diff_px": 1.5e-2,
    "max_affine_gradient_abs_diff": 4.0e-3,
    "max_correlation_abs_diff": 2.0e-3,
    "max_strain_abs_diff": 8.0e-3,
    "max_inplane_jacobian_abs_diff": 8.0e-3,
    "max_gpu_to_cpu_truth_rmse_ratio": 1.02,
}


def _max_finite_diff(left, right) -> float | None:
    a = np.asarray(left)
    b = np.asarray(right)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[mask] - b[mask]))) if np.any(mask) else None


def _fields_max_diff(left, right, names) -> float | None:
    """Largest paired-finite difference over the fields; None if any field
    is missing, differs in shape or has no paired finite entry."""
    values = []
    for name in names:
        a, b = getattr(left, name, None), getattr(right, name, None)
        if a is None or b is None or np.shape(a) != np.shape(b):
            return None
        value = _max_finite_diff(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        if value is None:
            return None
        values.append(value)
    return max(values) if values else None


def _finite_masks_match(left, right, names) -> bool:
    """Every field is present on both sides with equal shape and finite mask."""
    for name in names:
        a, b = getattr(left, name, None), getattr(right, name, None)
        if a is None or b is None or np.shape(a) != np.shape(b):
            return False
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            return False
    return True


def _finite_ms(value) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
        else None
    )


def _icgn_record_ok(record: dict, interpolation: str) -> bool:
    """The worker refined the frame with CUDA IC-GN and this interpolation."""
    icgn = record.get("icgn") if isinstance(record, dict) else None
    return bool(
        isinstance(icgn, dict)
        and record.get("last_subpixel_method") == "icgn"
        and icgn.get("interpolation") == interpolation
        and str(icgn.get("actual_device", "")).startswith("cuda:")
    )


def _arrays_equal(left, right, *, include_affine: bool = False) -> bool:
    """Exact repeatability for the same image, including derivative NaN masks.

    ``include_affine`` also compares the IC-GN affine gradients.
    """
    for name in (
        "displacements", "correlation", "exx", "eyy", "exy",
        "grid_x", "grid_y", "ref_x", "ref_y", "inplane_jacobian",
    ):
        a, b = getattr(left, name), getattr(right, name)
        if a is None or b is None:
            if a is not b:
                return False
        elif not np.array_equal(a, b, equal_nan=True):
            return False
    if include_affine:
        for name in AFFINE_FIELDS:
            a, b = getattr(left, name, None), getattr(right, name, None)
            if a is None or b is None:
                if a is not b:
                    return False
            elif not np.array_equal(a, b, equal_nan=True):
                return False
    return True


def _usable_points(result) -> np.ndarray:
    """This textured template-matching fixture requires finite u, v and ZNCC.

    DICResult encodes unavailable displacement as NaN. Its general contract
    permits derivative NaNs, but this fixture separately requires finite
    grid-derived fields via _derived_unusable_counts.
    """
    return (
        np.all(np.isfinite(result.displacements), axis=-1)
        & np.isfinite(result.correlation)
    )


def _derived_unusable_counts(result) -> dict[str, int]:
    """Report unavailable strains/Jacobian for this finite, regular-grid fixture."""
    return {
        name: (
            int(result.correlation.size)
            if np.shape(getattr(result, name)) != np.shape(result.correlation)
            else int(np.count_nonzero(~np.isfinite(getattr(result, name))))
        )
        for name in ("exx", "eyy", "exy", "inplane_jacobian")
    }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"math audit contains a non-standard JSON number: {value}")


def _params(
    workers: int, subpixel: str = "parabola", icgn_interp: str = "bspline5",
) -> DICParameters:
    icgn_options = (
        {
            "icgn_interp": icgn_interp,
            "icgn_fallback": "nan",
            "icgn_seed_retry": True,
            "strain_source": "icgn_affine",
        }
        if subpixel == "icgn"
        else {"icgn_interp": "bspline5"}
    )
    return DICParameters(
        method="TplMatch",
        subset_size=17,
        step_size=5,
        search_range=50,
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        subpixel_method=subpixel,
        n_workers=workers,
        use_gpu=False,
        **icgn_options,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=2048, help="square image side in pixels")
    parser.add_argument("--repeats", type=int, default=3, help="identical frames per synchronous engine")
    parser.add_argument(
        "--pipeline-frames",
        type=int,
        default=None,
        help="frames used for the overlapped GPU/CPU pipeline (default: repeats)",
    )
    parser.add_argument(
        "--cpu-workers", type=int, nargs="+", default=list(DEFAULT_CPU_WORKERS)
    )
    parser.add_argument(
        "--subpixel", choices=("parabola", "gaussian", "icgn"),
        default="parabola",
        help="subpixel method of every CPU candidate and the GPU engine",
    )
    parser.add_argument(
        "--icgn-interp", choices=("bspline3", "bspline5"),
        default="bspline5",
        help="IC-GN interpolation (with --subpixel icgn)",
    )
    parser.add_argument("--math-audit", type=Path, help="JSON from audit_wide_fast_math.py for matching geometry")
    parser.add_argument("--output", type=Path, help="JSON destination (overwritten if it exists)")
    args = parser.parse_args()
    icgn = args.subpixel == "icgn"
    icgn_interp = str(args.icgn_interp)
    if args.size < 256 or args.repeats < 2:
        raise ValueError("size must be >=256 and repeats must be >=2")
    pipeline_frames = (
        args.repeats if args.pipeline_frames is None else args.pipeline_frames
    )
    if pipeline_frames < 2:
        raise ValueError("pipeline-frames must be >=2")
    if any(workers < 1 for workers in args.cpu_workers):
        raise ValueError("cpu worker counts must be positive")
    math_audit_path = args.math_audit or (
        SHINARI_ROOT / "work" / "gpu_qualification" / "wide_fast_float64_audit.json"
    )
    if not math_audit_path.is_file():
        raise RuntimeError(
            "run scripts/gpu_qualification/audit_wide_fast_math.py "
            "before the product benchmark"
        )
    math_audit_bytes = math_audit_path.read_bytes()
    math_audit = json.loads(
        math_audit_bytes.decode("utf-8"), parse_constant=_reject_json_constant
    )
    if not isinstance(math_audit, dict) or (
        math_audit.get("schema_version") != 1
        or math_audit.get("image_size") != [args.size, args.size]
        or math_audit.get("subset_size") != 17
        or math_audit.get("step_size") != 5
        or math_audit.get("search_range") != 50
    ):
        raise RuntimeError("float64 math audit does not match benchmark geometry/schema")

    reference = _speckle(args.size)
    current = cv2.warpAffine(
        reference,
        np.float32([[1.0, 0.0, 0.51], [0.0, 1.0, 0.47]]),
        (args.size, args.size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    roi = (0, 0, args.size, args.size)

    cpu_runs = []
    best_cpu_result = None
    best_cpu_median = float("inf")
    best_cpu_samples: list[float] = []
    for workers in args.cpu_workers:
        engine = DICEngine(_params(workers, args.subpixel, icgn_interp))
        samples = []
        result = None
        first_result = None
        repeats_equal = True
        all_points_usable = True
        derived_fields_usable = True
        try:
            init_start = time.perf_counter()
            engine.set_reference_image(reference, roi)
            init_ms = (time.perf_counter() - init_start) * 1000.0
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = engine.process_frame(current)
                samples.append((time.perf_counter() - start) * 1000.0)
                all_points_usable &= bool(np.all(_usable_points(result)))
                derived_fields_usable &= not any(_derived_unusable_counts(result).values())
                if first_result is None:
                    first_result = result
                else:
                    repeats_equal &= _arrays_equal(
                        first_result, result, include_affine=icgn
                    )
        finally:
            engine.close()
        median_ms = statistics.median(samples)
        cpu_runs.append(
            {
                "workers": workers,
                "reference_init_ms": init_ms,
                "frame_ms": samples,
                "median_frame_ms": median_ms,
                "all_points_usable": all_points_usable,
                "repeat_arrays_equal": repeats_equal,
                "derived_fields_usable": derived_fields_usable,
            }
        )
        if median_ms < best_cpu_median:
            best_cpu_median = median_ms
            best_cpu_result = result
            best_cpu_samples = list(samples)

    gpu_engine = create_accelerated_engine(
        _params(1, args.subpixel, icgn_interp),
        frame_count=args.repeats,
        numerical_mode="fast",
        fused_threads=512,
        timeout_s=180.0,
        project_root=str(SHINARI_ROOT),
    )
    try:
        init_start = time.perf_counter()
        gpu_engine.set_reference_image(reference, roi)
        gpu_init_ms = (time.perf_counter() - init_start) * 1000.0
        provider = provider_for_engine(gpu_engine)
        client = provider.worker_client
        original_match = client.match
        provider_call_name = (
            "match_rows" if hasattr(provider, "match_rows") else "match"
        )
        original_tuple_provider = getattr(provider, provider_call_name)
    except BaseException:
        gpu_engine.close()
        raise
    client_match_ms = []
    tuple_provider_ms = []

    def _timed_match(*call_args, **call_kwargs):
        started = time.perf_counter()
        try:
            return original_match(*call_args, **call_kwargs)
        finally:
            client_match_ms.append((time.perf_counter() - started) * 1000.0)

    def _timed_tuple_provider(*call_args, **call_kwargs):
        started = time.perf_counter()
        try:
            return original_tuple_provider(*call_args, **call_kwargs)
        finally:
            tuple_provider_ms.append((time.perf_counter() - started) * 1000.0)

    client.match = _timed_match
    setattr(provider, provider_call_name, _timed_tuple_provider)
    gpu_samples = []
    gpu_results = []
    gpu_kernel_ms = []
    gpu_icgn_kernel_ms = []
    gpu_icgn_prefilter_ms = []
    gpu_frames_icgn = True
    try:
        for _ in range(args.repeats):
            start = time.perf_counter()
            gpu_results.append(gpu_engine.process_frame(current))
            gpu_samples.append((time.perf_counter() - start) * 1000.0)
            frame_record = execution_record(gpu_engine)
            kernel_ms = frame_record.get("last_kernel_ms")
            gpu_kernel_ms.append(
                float(kernel_ms)
                if isinstance(kernel_ms, (int, float))
                and not isinstance(kernel_ms, bool)
                and np.isfinite(float(kernel_ms))
                else None
            )
            if icgn:
                icgn_record = frame_record.get("icgn")
                if not isinstance(icgn_record, dict):
                    icgn_record = {}
                gpu_icgn_kernel_ms.append(_finite_ms(icgn_record.get("kernel_ms")))
                gpu_icgn_prefilter_ms.append(
                    _finite_ms(icgn_record.get("prefilter_ms"))
                )
                gpu_frames_icgn &= _icgn_record_ok(frame_record, icgn_interp)
        record = execution_record(gpu_engine)
    finally:
        gpu_engine.close()

    gpu_median = statistics.median(gpu_samples)
    gpu_warm_median = statistics.median(gpu_samples[1:])
    gpu_result = gpu_results[-1]
    gpu_repeats_equal = all(
        _arrays_equal(gpu_result, item, include_affine=icgn)
        for item in gpu_results
    )

    pipeline_engine = create_accelerated_engine(
        _params(1, args.subpixel, icgn_interp),
        frame_count=pipeline_frames,
        numerical_mode="fast",
        fused_threads=512,
        timeout_s=180.0,
        project_root=str(SHINARI_ROOT),
    )
    try:
        pipeline_init_start = time.perf_counter()
        pipeline_engine.set_reference_image(reference, roi)
        pipeline_init_ms = (time.perf_counter() - pipeline_init_start) * 1000.0
        pipeline_start = time.perf_counter()
        pipeline_results = process_frames_pipelined(
            pipeline_engine, [current] * pipeline_frames
        )
        pipeline_wall_ms = (time.perf_counter() - pipeline_start) * 1000.0
        pipeline_record = execution_record(pipeline_engine)
    finally:
        pipeline_engine.close()
    pipeline_arrays_equal = len(pipeline_results) == pipeline_frames and all(
        _arrays_equal(gpu_result, item, include_affine=icgn)
        for item in pipeline_results
    )
    if (
        np.shape(best_cpu_result.displacements) != np.shape(gpu_result.displacements)
        or np.shape(best_cpu_result.correlation) != np.shape(gpu_result.correlation)
    ):
        raise RuntimeError("CPU/GPU result geometry differs")
    # DICResult stores tracked coordinates/displacements in float32. Its
    # reference-coordinate property subtracts them; bound the two roundings
    # using the float32 spacing at the image extent.
    reference_grid_tolerance_px = float(2 * np.spacing(np.float32(args.size)))
    reference_grids_equal = all(
        # ref_x/ref_y recover grid coordinates by subtracting displacement
        # from tracked coordinates; allow only that subtraction's roundoff.
        # IC-GN rejections are NaN on both sides (the IC-GN report requires
        # equal accept masks).
        np.allclose(getattr(best_cpu_result, name), getattr(gpu_result, name),
                    rtol=0.0, atol=reference_grid_tolerance_px,
                    **({"equal_nan": True} if icgn else {}))
        for name in ("ref_x", "ref_y")
    )
    usable = _usable_points(best_cpu_result) & _usable_points(gpu_result)
    unusable_points = int(usable.size - np.count_nonzero(usable))
    displacement_delta = np.full(usable.shape, np.nan)
    cpu_displacements = np.asarray(best_cpu_result.displacements, dtype=np.float64)
    gpu_displacements = np.asarray(gpu_result.displacements, dtype=np.float64)
    displacement_delta[usable] = np.max(
        np.abs(cpu_displacements[usable] - gpu_displacements[usable]),
        axis=-1,
    )
    finite_delta = displacement_delta[np.isfinite(displacement_delta)]
    if math_audit.get("points") != int(gpu_result.correlation.size):
        raise RuntimeError("float64 math audit does not match benchmark geometry")
    max_index = (
        np.unravel_index(int(np.nanargmax(displacement_delta)), displacement_delta.shape)
        if finite_delta.size else None
    )
    truth = np.asarray([0.51, 0.47], dtype=np.float64)
    cpu_truth_error = cpu_displacements[usable] - truth
    gpu_truth_error = gpu_displacements[usable] - truth
    cpu_truth_rmse = float(np.sqrt(np.mean(cpu_truth_error ** 2))) if usable.any() else None
    gpu_truth_rmse = float(np.sqrt(np.mean(gpu_truth_error ** 2))) if usable.any() else None
    masks_equal = bool(
        np.array_equal(
            np.isfinite(best_cpu_result.displacements),
            np.isfinite(gpu_result.displacements),
        )
        and np.array_equal(
            np.isfinite(best_cpu_result.correlation),
            np.isfinite(gpu_result.correlation),
        )
    )
    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "scope": (
            "One synthetic DICEngine case, single-engine fixed-reference; "
            "not general measurement-accuracy or performance validation."
        ),
        "case": {
            "seed": 1551,
            "translation_xy_px": truth.tolist(),
            "warp_interpolation": "OpenCV INTER_CUBIC",
            "warp_border": "OpenCV BORDER_REFLECT",
            "subpixel_method": args.subpixel,
            "gpu_threads_per_block": 512,
        },
        "metric_definition": (
            "Geometry and displacements use pixels. At each jointly usable point, "
            "displacement difference is max(abs(cpu_u-gpu_u), abs(cpu_v-gpu_v)); "
            "p99 is its 99th percentile with linear interpolation. Displacement "
            "max/p99 and root-mean-square error (RMSE) summarize jointly usable "
            "points (null if none). RMSE is "
            "sqrt(sum((u-0.51)^2+(v-0.47)^2)/(2*usable_points)); smaller is better. "
            "Zero-mean normalized cross-correlation (ZNCC) and its difference are "
            "dimensionless; its max difference uses jointly finite correlation "
            "entries (null if none). "
            "Any nonfinite displacement/correlation fails this fixture. Tail counts "
            "include unusable points and use all points as denominator. CPU/GPU "
            "metrics compare the last synchronous results for the fastest tested "
            "CPU candidate; exact repeatability is required for every candidate "
            "and every GPU/pipeline frame. The dimensionless grid-derived strains "
            "and in-plane deformation-gradient determinant (Jacobian) must also "
            "cover the same grid and be finite; missing or wrongly shaped fields "
            "count as unusable at all points. Their CPU/GPU error is not bounded "
            "by this displacement/correlation gate."
        ),
        "timing_definition": (
            "Times are milliseconds; speedups are dimensionless CPU/GPU ratios, "
            "larger is faster. The baseline is the smallest median over the listed "
            "CPU worker counts; it includes the first frame and excludes reference "
            "initialization. GPU warm median omits its first frame. Pipeline time "
            "is measured wall time including fill/drain divided by requested frames; "
            "initialization is separate. Nested timing differences estimate tuple "
            "and result/strain overhead. 'pipeline_asymptotic' is an ideal overlap "
            "estimate from synchronous warm medians, not measured throughput; "
            "speedup is displayed only and is not used for acceptance."
        ),
        "acceptance_policy": {
            "basis": "Project limits for this fixture, not a DIC standard.",
            "max_p99_displacement_abs_diff_px": 1.0e-3,
            "tail_displacement_abs_diff_px": 5.0e-3,
            "max_tail_fraction_of_all_points": 1.0e-4,
            "max_correlation_abs_diff": 2.0e-3,
            "max_gpu_to_cpu_truth_rmse_ratio": 1.02,
            "max_displacement_compatibility_is_diagnostic_only": True,
            "reference_grid_tolerance_px": reference_grid_tolerance_px,
        },
        "image_size": [args.size, args.size],
        "subset_size": 17,
        "step_size": 5,
        "search_range": 50,
        "points": int(gpu_result.correlation.size),
        "usable_points": int(np.count_nonzero(usable)),
        "unusable_points": unusable_points,
        "derived_field_unusable_points": {
            "cpu": _derived_unusable_counts(best_cpu_result),
            "gpu": _derived_unusable_counts(gpu_result),
        },
        "repeats": args.repeats,
        "pipeline_frames": pipeline_frames,
        "cpu_candidates": cpu_runs,
        "best_cpu_median_frame_ms": best_cpu_median,
        "gpu_reference_and_worker_init_ms": gpu_init_ms,
        "gpu_frame_ms": gpu_samples,
        "gpu_client_match_ms": client_match_ms,
        "gpu_kernel_ms_definition": (
            "Worker-reported CUDA event time of the matching kernel per "
            "synchronous frame, in milliseconds; null if not reported. "
            "Excludes transfers, subpixel refinement and inter-process work."
        ),
        "gpu_kernel_ms": gpu_kernel_ms,
        "gpu_tuple_provider_ms": tuple_provider_ms,
        "gpu_tuple_materialization_ms_definition": (
            "Provider array call (match_rows) time minus client call time, in "
            "milliseconds: result validation and execution-record checks. "
            "The field name is retained for existing report readers."
        ),
        "gpu_tuple_materialization_ms": [
            total - match
            for total, match in zip(tuple_provider_ms, client_match_ms)
        ],
        "gpu_product_result_and_strain_ms": [
            total - provider
            for total, provider in zip(gpu_samples, tuple_provider_ms)
        ],
        "gpu_median_frame_ms": gpu_median,
        "gpu_warm_median_frame_ms": gpu_warm_median,
        "warm_speedup_vs_best_cpu": best_cpu_median / gpu_warm_median,
        "pipeline_reference_and_worker_init_ms": pipeline_init_ms,
        "pipeline_wall_ms": pipeline_wall_ms,
        "pipeline_average_frame_ms": pipeline_wall_ms / pipeline_frames,
        "pipeline_speedup_vs_best_cpu": (
            best_cpu_median / (pipeline_wall_ms / pipeline_frames)
        ),
        "pipeline_asymptotic_frame_ms": max(
            statistics.median(client_match_ms[1:]),
            statistics.median(
                [
                    total - provider
                    for total, provider in zip(gpu_samples[1:], tuple_provider_ms[1:])
                ]
            ),
        ),
        "pipeline_arrays_equal_to_synchronous_gpu": pipeline_arrays_equal,
        "synchronous_gpu_repeat_arrays_equal": gpu_repeats_equal,
        "pipeline_actual_device": pipeline_record.get("last_actual_device", ""),
        "finite_masks_equal": masks_equal,
        "reference_grids_equal": reference_grids_equal,
        "max_displacement_abs_diff_px": float(np.max(finite_delta)) if finite_delta.size else None,
        "p99_displacement_abs_diff_px": float(
            np.percentile(finite_delta, 99.0)
        ) if finite_delta.size else None,
        "points_displacement_diff_gt_0_005": int(
            np.count_nonzero(finite_delta > 5.0e-3) + unusable_points
        ),
        "points_displacement_diff_gt_0_05": int(
            np.count_nonzero(finite_delta > 5.0e-2) + unusable_points
        ),
        "max_diff_grid_index": [int(i) for i in max_index] if max_index else None,
        "max_diff_reference_xy": [
            float(gpu_result.ref_x[max_index]),
            float(gpu_result.ref_y[max_index]),
        ] if max_index else None,
        "max_diff_cpu_uv": best_cpu_result.displacements[max_index].tolist() if max_index else None,
        "max_diff_gpu_uv": gpu_result.displacements[max_index].tolist() if max_index else None,
        "max_diff_cpu_gpu_correlation": [
            float(best_cpu_result.correlation[max_index]),
            float(gpu_result.correlation[max_index]),
        ] if max_index else None,
        "max_correlation_abs_diff": _max_finite_diff(
            best_cpu_result.correlation, gpu_result.correlation
        ),
        "independent_float64_math_audit": {
            "path": str(math_audit_path),
            "sha256": hashlib.sha256(math_audit_bytes).hexdigest(),
            "integer_peak_mismatches": math_audit["integer_peak_mismatches"],
            "float64_gpu_matches": math_audit["float64_gpu_matches"],
            "float64_cpu_matches": math_audit["float64_cpu_matches"],
            "float64_neither_matches": math_audit["float64_neither_matches"],
            "passed": math_audit.get("passed") is True,
        },
        "synthetic_truth_cpu_rmse_px_per_component": cpu_truth_rmse,
        "synthetic_truth_gpu_rmse_px_per_component": gpu_truth_rmse,
        "actual_device": record.get("last_actual_device", ""),
        "algorithm": record.get("last_algorithm", ""),
        "cpu_verified_subsets": int(record.get("last_cpu_verified_subsets", -1)),
    }
    report["pipeline_asymptotic_speedup_vs_best_cpu"] = (
        best_cpu_median / report["pipeline_asymptotic_frame_ms"]
    )
    if icgn:
        return _finish_icgn_report(
            args, report, best_cpu_result, gpu_result, cpu_runs,
            usable=usable, masks_equal=masks_equal,
            reference_grids_equal=reference_grids_equal,
            gpu_repeats_equal=gpu_repeats_equal,
            gpu_frames_icgn=gpu_frames_icgn,
            pipeline_record=pipeline_record,
            math_audit=math_audit,
            cpu_truth_rmse=cpu_truth_rmse, gpu_truth_rmse=gpu_truth_rmse,
            gpu_icgn_kernel_ms=gpu_icgn_kernel_ms,
            gpu_icgn_prefilter_ms=gpu_icgn_prefilter_ms,
            cpu_icgn_frame_ms=best_cpu_samples,
        )
    report["opencv_max_displacement_compatibility_gate_passed"] = bool(
        unusable_points == 0
        and report["max_displacement_abs_diff_px"] is not None
        and report["max_displacement_abs_diff_px"] <= 5.0e-3
    )
    numerical_checks = {
        "finite_masks_equal": bool(masks_equal),
        "reference_grids_equal": bool(reference_grids_equal),
        "points_present": report["points"] > 0,
        "all_points_usable": unusable_points == 0,
        "cpu_results_usable_and_repeatable": all(
            run["all_points_usable"] and run["repeat_arrays_equal"]
            and run["derived_fields_usable"] for run in cpu_runs
        ),
        "gpu_derived_fields_usable": not any(report["derived_field_unusable_points"]["gpu"].values()),
        "gpu_results_repeatable": bool(gpu_repeats_equal),
        "displacement_p99": report["p99_displacement_abs_diff_px"] is not None
            and report["p99_displacement_abs_diff_px"] <= 1.0e-3,
        "displacement_outlier_fraction": report["points_displacement_diff_gt_0_005"]
            / max(1, int(report["points"])) <= 1.0e-4,
        "correlation_difference": report["max_correlation_abs_diff"] is not None
            and report["max_correlation_abs_diff"] <= 2.0e-3,
        "wide_search_math": math_audit.get("passed") is True,
        "known_translation_rmse": gpu_truth_rmse is not None and cpu_truth_rmse is not None
            and gpu_truth_rmse <= cpu_truth_rmse * 1.02,
    }
    report["fast_numerical_gate_passed"] = all(numerical_checks.values())
    execution_checks = {
        "cuda_execution": str(report["actual_device"]).startswith("cuda:"),
        "no_cpu_verification": report["cpu_verified_subsets"] == 0,
        "pipeline_results_equal": bool(report["pipeline_arrays_equal_to_synchronous_gpu"]),
        "pipeline_cuda_execution": str(report["pipeline_actual_device"]).startswith("cuda:"),
    }
    report["speed"] = {
        "pipeline_speedup_vs_best_cpu": report["pipeline_speedup_vs_best_cpu"],
    }
    report["qualification_checks"] = {**numerical_checks, **execution_checks}
    report["failed_checks"] = [
        name for name, passed in report["qualification_checks"].items() if not passed
    ]
    report["passed"] = not report["failed_checks"]
    output = args.output or (
        SHINARI_ROOT
        / "work"
        / "gpu_qualification"
        / (
            "shinari_2d_product_wide_gaussian.json"
            if args.subpixel == "gaussian"
            else "shinari_2d_product_wide_fast.json"
        )
    )
    return _write_report(report, output)


def _write_report(report: dict, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    output.write_text(report_json, encoding="utf-8")
    print(report_json)
    print(f"report: {output}")
    return 0 if report["passed"] else 1


def _finish_icgn_report(
    args: argparse.Namespace,
    report: dict,
    cpu_result,
    gpu_result,
    cpu_runs: list,
    *,
    usable: np.ndarray,
    masks_equal: bool,
    reference_grids_equal: bool,
    gpu_repeats_equal: bool,
    gpu_frames_icgn: bool,
    pipeline_record: dict,
    math_audit: dict,
    cpu_truth_rmse: float | None,
    gpu_truth_rmse: float | None,
    gpu_icgn_kernel_ms: list,
    gpu_icgn_prefilter_ms: list,
    cpu_icgn_frame_ms: list,
) -> int:
    """Apply the IC-GN limits (``ICGN_LIMITS``) and write the IC-GN report."""
    interpolation = str(args.icgn_interp)
    limits = ICGN_LIMITS
    report["case"].update({
        "icgn_interp": interpolation,
        "icgn_fallback": "nan",
        "icgn_seed_retry": True,
        "strain_source": "icgn_affine",
    })
    report["metric_definition"] = (
        "Geometry and displacements use pixels. Accepted IC-GN points have "
        "finite u, v and the finite masks of displacement and correlation "
        "(the accept masks) must be equal on CPU and GPU; rejected points are "
        "NaN in displacement on both. At each jointly accepted point the "
        "displacement difference is max(abs(cpu_u-gpu_u), abs(cpu_v-gpu_v)); "
        "p99 is its 99th percentile with linear interpolation. Affine "
        "gradients (affine_dudx, affine_dudy, affine_dvdx, affine_dvdy), "
        "correlation (ZNCC), strains (exx, eyy, exy) and the in-plane "
        "deformation-gradient determinant (Jacobian) are dimensionless; their "
        "maxima use jointly finite entries, require equal finite masks, and "
        "are null (failing) when a field is missing or has no paired entry. "
        "RMSE is sqrt(sum((u-0.51)^2+(v-0.47)^2)/(2*accepted_points)) over "
        "jointly accepted points. CPU/GPU metrics compare the last synchronous "
        "results of the fastest CPU candidate; exact repeatability (including "
        "the affine gradients) is required for every candidate and every "
        "GPU/pipeline frame."
    )
    report["acceptance_policy"] = {
        "basis": "Project limits for this IC-GN fixture, not a DIC standard.",
        **limits,
        "required_cpu_worker_counts": list(DEFAULT_CPU_WORKERS),
        "reference_grid_tolerance_px": report["acceptance_policy"][
            "reference_grid_tolerance_px"
        ],
    }
    affine_max = _fields_max_diff(cpu_result, gpu_result, AFFINE_FIELDS)
    strain_max = _fields_max_diff(cpu_result, gpu_result, STRAIN_FIELDS)
    jacobian_max = _fields_max_diff(
        cpu_result, gpu_result, ("inplane_jacobian",)
    )
    derived_masks_equal = _finite_masks_match(
        cpu_result, gpu_result, (*STRAIN_FIELDS, "inplane_jacobian")
    )
    affine_masks_equal = _finite_masks_match(
        cpu_result, gpu_result, AFFINE_FIELDS
    )
    report.update({
        "subpixel_method": "icgn",
        "icgn_interp": interpolation,
        "accepted_points": {
            "cpu": int(np.count_nonzero(_usable_points(cpu_result))),
            "gpu": int(np.count_nonzero(_usable_points(gpu_result))),
            "joint": int(np.count_nonzero(usable)),
        },
        "affine_max_abs_diff": affine_max,
        "strain_max_abs_diff": strain_max,
        "jacobian_max_abs_diff": jacobian_max,
        "gpu_icgn_kernel_ms_definition": (
            "Worker-reported CUDA event time of the IC-GN refinement kernels "
            "(first pass and neighbour retry rounds) per synchronous frame, "
            "in milliseconds, from execution record icgn.kernel_ms; null if "
            "not reported. gpu_icgn_prefilter_ms is icgn.prefilter_ms (B-spline "
            "prefilter, bspline3/bspline5). cpu_icgn_frame_ms is the per-frame "
            "wall time of the fastest CPU IC-GN candidate."
        ),
        "gpu_icgn_kernel_ms": list(gpu_icgn_kernel_ms),
        "gpu_icgn_prefilter_ms": list(gpu_icgn_prefilter_ms),
        "cpu_icgn_frame_ms": list(cpu_icgn_frame_ms),
        "cpu_worker_counts": [int(value) for value in args.cpu_workers],
        "pipeline_icgn_interpolation": (
            pipeline_record.get("icgn", {}).get("interpolation", "")
            if isinstance(pipeline_record.get("icgn"), dict) else ""
        ),
    })

    def within(name: str, value: float | None) -> bool:
        return value is not None and value <= limits[name]

    numerical_checks = {
        "finite_masks_equal": bool(masks_equal),
        "derived_finite_masks_equal": bool(derived_masks_equal),
        "affine_finite_masks_equal": bool(affine_masks_equal),
        "reference_grids_equal": bool(reference_grids_equal),
        "points_present": report["points"] > 0,
        "accepted_points_present": report["usable_points"] > 0,
        "cpu_results_repeatable": all(
            run["repeat_arrays_equal"] for run in cpu_runs
        ),
        "gpu_results_repeatable": bool(gpu_repeats_equal),
        "displacement_max": within(
            "max_displacement_abs_diff_px",
            report["max_displacement_abs_diff_px"],
        ),
        "displacement_p99": within(
            "max_p99_displacement_abs_diff_px",
            report["p99_displacement_abs_diff_px"],
        ),
        "affine_gradient_difference": within(
            "max_affine_gradient_abs_diff", affine_max
        ),
        "correlation_difference": within(
            "max_correlation_abs_diff", report["max_correlation_abs_diff"]
        ),
        "strain_difference": within("max_strain_abs_diff", strain_max),
        "jacobian_difference": within(
            "max_inplane_jacobian_abs_diff", jacobian_max
        ),
        "wide_search_math": math_audit.get("passed") is True,
        "known_translation_rmse": gpu_truth_rmse is not None
            and cpu_truth_rmse is not None
            and gpu_truth_rmse
            <= cpu_truth_rmse * limits["max_gpu_to_cpu_truth_rmse_ratio"],
    }
    report["fast_numerical_gate_passed"] = all(numerical_checks.values())
    execution_checks = {
        "cuda_execution": str(report["actual_device"]).startswith("cuda:"),
        "no_cpu_verification": report["cpu_verified_subsets"] == 0,
        "icgn_cuda_execution": bool(gpu_frames_icgn),
        "pipeline_results_equal": bool(
            report["pipeline_arrays_equal_to_synchronous_gpu"]
        ),
        "pipeline_cuda_execution": str(
            report["pipeline_actual_device"]
        ).startswith("cuda:"),
        "pipeline_icgn_execution": _icgn_record_ok(
            pipeline_record, interpolation
        ),
        "cpu_baseline_worker_counts": sorted(
            int(value) for value in args.cpu_workers
        ) == sorted(DEFAULT_CPU_WORKERS),
    }
    report["speed"] = {
        "pipeline_speedup_vs_best_cpu": report["pipeline_speedup_vs_best_cpu"],
    }
    report["qualification_checks"] = {**numerical_checks, **execution_checks}
    report["failed_checks"] = [
        name for name, passed in report["qualification_checks"].items()
        if not passed
    ]
    report["passed"] = not report["failed_checks"]
    output = args.output or (
        SHINARI_ROOT
        / "work"
        / "gpu_qualification"
        / f"shinari_2d_product_wide_icgn_{interpolation}.json"
    )
    return _write_report(report, output)


if __name__ == "__main__":
    raise SystemExit(main())
