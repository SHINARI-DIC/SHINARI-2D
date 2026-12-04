"""Check the GPU wide-search kernel against OpenCV and a float64 ZNCC reference.

This is one fixed synthetic regression case in ``qualify_product.ps1``. Run it
with the isolated GPU Python environment prepared by setup. It creates its own
images, needs no measurement data, and writes a JSON report.
It does not establish measurement accuracy or qualify other image conditions.

ZNCC is zero-mean normalized cross-correlation. The float64 calculation below
recomputes differing integer peaks with more precision; it is not an exact
arithmetic oracle or ground-truth subpixel displacement. The limits are this
project's acceptance policy for this fixture, not a published DIC standard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

PRODUCT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PRODUCT_ROOT / "src" / "gpu_worker"

# Keep these fixture-specific limits visible in both the code and the report.
MAX_INTEGER_PEAK_MISMATCHES = 16
MAX_P99_DISPLACEMENT_DIFF_PX = 1.0e-3
TAIL_DISPLACEMENT_DIFF_PX = 5.0e-3
MAX_TAIL_FRACTION = 1.0e-4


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


_force_sys_path_front(SOURCE_ROOT)

import cv2
import numpy as np

from shinari_gpu_zncc.contracts import ZNCCGeometry
from shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
from shinari_gpu_zncc.fused_backend import CupyFusedZNCCMatcher, FusedZNCCOptions
from shinari_gpu_zncc.reference import displacements_from_compact


def worker_float32_constants(image_u8):
    """Return the offset and the power-of-two exponent that the product engine would use."""
    offset = float(np.rint(image_u8.mean(dtype=np.float64)))
    std = float(image_u8.std(dtype=np.float64))
    exponent = int(np.floor(np.log2(64.0 / std))) if std > 0.0 else 0
    return offset, exponent


def to_worker_float32(image_u8, constants=None):
    """Mean-centre a uint8 image and scale it by a power of two, as the product engine does."""
    offset, exponent = worker_float32_constants(image_u8) if constants is None else constants
    return (image_u8.astype(np.float32) - np.float32(offset)) * np.float32(2.0 ** exponent)


def _speckle(size: int = 2048, seed: int = 1551) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(115.0, 34.0, (size, size))
    raw = cv2.GaussianBlur(raw, (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _centers(size: int, subset_size: int = 17, step: int = 5) -> np.ndarray:
    half = subset_size // 2
    xs = np.arange(half, size - half, step, dtype=np.float64)
    ys = np.arange(half, size - half, step, dtype=np.float64)
    return np.asarray([(x, y) for y in ys for x in xs], dtype=np.float64)


def _exact_peak(
    reference: np.ndarray,
    current: np.ndarray,
    center: np.ndarray,
    geometry: ZNCCGeometry,
) -> tuple[int, int]:
    """Return the float64 ZNCC maximum in full-search coordinates.

    Uses the mean-subtracted normalized correlation definition documented at
    https://docs.opencv.org/4.13.0/df/dfb/group__imgproc__object.html
    (TM_CCOEFF_NORMED). Equal maxima choose the first row-major position.
    """
    half = geometry.half
    ss = geometry.subset_size
    sr = geometry.search_range
    tx, ty = (int(round(float(center[0]))), int(round(float(center[1]))))
    template = np.asarray(
        reference[ty-half:ty+half+1, tx-half:tx+half+1], dtype=np.float64
    )
    theoretical_x0 = tx - half - sr
    theoretical_y0 = ty - half - sr
    sx0 = max(0, theoretical_x0)
    sy0 = max(0, theoretical_y0)
    sx1 = min(current.shape[1], tx + half + sr + 1)
    sy1 = min(current.shape[0], ty + half + sr + 1)
    search = np.asarray(current[sy0:sy1, sx0:sx1], dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(search, (ss, ss))
    template_zm = template - np.mean(template)
    template_energy = float(np.sum(template_zm * template_zm))
    sums = np.sum(windows, axis=(-2, -1), dtype=np.float64)
    sums_sq = np.sum(windows * windows, axis=(-2, -1), dtype=np.float64)
    n = float(ss * ss)
    energy = np.maximum(sums_sq - sums * sums / n, 0.0)
    numerator = np.einsum(
        "yxij,ij->yx", windows, template_zm, dtype=np.float64, optimize=True
    )
    denominator = np.sqrt(energy * template_energy)
    response = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )
    local_y, local_x = np.unravel_index(int(np.argmax(response)), response.shape)
    theoretical_peak_x = int(local_x) + (sx0 - theoretical_x0)
    theoretical_peak_y = int(local_y) + (sy0 - theoretical_y0)
    return theoretical_peak_x, theoretical_peak_y


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON report path (overwritten)")
    args = parser.parse_args()
    reference = _speckle()
    current = cv2.warpAffine(
        reference,
        np.float32([[1.0, 0.0, 0.51], [0.0, 1.0, 0.47]]),
        reference.shape[::-1],
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    constants = worker_float32_constants(reference)
    reference = to_worker_float32(reference, constants)
    current = to_worker_float32(current, constants)
    geometry = ZNCCGeometry(17, 50)
    centers = _centers(reference.shape[0])
    # A per-process cap permits qualification alongside a live product without
    # changing any per-subset calculation or acceptance threshold.
    cpu_workers = min(8, max(1, int(os.environ.get("SHINARI_QUALIFICATION_CPU_WORKERS", "8"))))
    started = time.perf_counter()
    with OpenCVCPUZNCCMatcher(
        reference, centers, geometry, n_workers=cpu_workers
    ) as cpu_matcher:
        cpu = cpu_matcher.match(current)
    cpu_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    with CupyFusedZNCCMatcher(
        reference,
        centers,
        geometry,
        options=FusedZNCCOptions(
            threads_per_block=512,
            verify_ambiguous_with_opencv=False,
        ),
    ) as gpu_matcher:
        gpu = gpu_matcher.match(current)
    gpu_ms = (time.perf_counter() - started) * 1000.0

    cpu_u, cpu_v = displacements_from_compact(cpu, geometry, "parabola")
    gpu_u, gpu_v = displacements_from_compact(gpu, geometry, "parabola")
    with np.errstate(invalid="ignore", over="ignore"):
        displacement_delta = np.maximum(np.abs(cpu_u - gpu_u), np.abs(cpu_v - gpu_v))
    comparable = (
        cpu.valid & gpu.valid
        & np.isfinite(cpu_u) & np.isfinite(cpu_v)
        & np.isfinite(gpu_u) & np.isfinite(gpu_v)
        & np.isfinite(displacement_delta)
    )
    usable_delta = displacement_delta[comparable]
    unusable_points = int(np.count_nonzero(~comparable))
    mismatch = (cpu.peak_x != gpu.peak_x) | (cpu.peak_y != gpu.peak_y)
    mismatch_indices = np.flatnonzero(mismatch)
    gpu_exact = cpu_exact = neither = 0
    details = []
    # Once the mismatch limit is exceeded the case already fails. Bound the
    # expensive float64 work even if a faulty GPU disagrees at every point.
    audit_indices = mismatch_indices[comparable[mismatch_indices]][
        :MAX_INTEGER_PEAK_MISMATCHES
    ]
    for raw_index in audit_indices:
        index = int(raw_index)
        exact = _exact_peak(reference, current, centers[index], geometry)
        cpu_peak = (int(cpu.peak_x[index]), int(cpu.peak_y[index]))
        gpu_peak = (int(gpu.peak_x[index]), int(gpu.peak_y[index]))
        if exact == gpu_peak:
            winner = "gpu"
            gpu_exact += 1
        elif exact == cpu_peak:
            winner = "cpu"
            cpu_exact += 1
        else:
            winner = "neither"
            neither += 1
        details.append(
            {
                "index": index,
                "center_xy": centers[index].tolist(),
                "cpu_peak_xy": list(cpu_peak),
                "gpu_peak_xy": list(gpu_peak),
                "float64_peak_xy": list(exact),
                "float64_winner": winner,
            }
        )

    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image_size": list(reference.shape),
        "input_dtype": "float32",
        "subset_size": geometry.subset_size,
        "step_size": 5,
        "search_range": geometry.search_range,
        "points": len(centers),
        "usable_points": int(usable_delta.size),
        "unusable_points": unusable_points,
        "case": {
            "seed": 1551,
            "translation_xy_px": [0.51, 0.47],
            "warp_interpolation": "OpenCV INTER_CUBIC",
            "warp_border": "OpenCV BORDER_REFLECT",
            "subpixel_method": "parabola",
            "gpu_threads_per_block": 512,
            "cpu_workers": cpu_workers,
        },
        "scope": "One synthetic regression case; not measurement-accuracy validation.",
        "metric_definition": (
            "At each point, max(abs(cpu_u-gpu_u), abs(cpu_v-gpu_v)) in pixels; "
            "smaller is closer. All image and geometry lengths are in pixels. "
            "p99 is the 99th percentile with linear interpolation. "
            "Max and p99 summarize usable points only (null "
            "if none); any invalid or nonfinite point fails the case. The tail "
            "count includes unusable points and its denominator is all points. "
            "float64 counts concern only audited integer-peak disagreements, "
            "not ground-truth displacement. Timings include initialization and "
            "one match, without warmup; they are not a steady-state speedup."
        ),
        "acceptance_policy": {
            "basis": "Project regression limits for this fixed fixture, not a DIC standard.",
            "max_integer_peak_mismatches": MAX_INTEGER_PEAK_MISMATCHES,
            "max_p99_displacement_abs_diff_px": MAX_P99_DISPLACEMENT_DIFF_PX,
            "tail_displacement_abs_diff_px": TAIL_DISPLACEMENT_DIFF_PX,
            "max_tail_fraction_of_all_points": MAX_TAIL_FRACTION,
            "float64_requirement": (
                "Zero differing integer peaks satisfy this check; otherwise GPU must match "
                "the float64 reference at more differing peaks than CPU, "
                "and every differing peak must match one of them."
            ),
        },
        "cpu_ms": cpu_ms,
        "gpu_init_and_match_ms": gpu_ms,
        "integer_peak_mismatches": len(mismatch_indices),
        "float64_gpu_matches": gpu_exact,
        "float64_cpu_matches": cpu_exact,
        "float64_neither_matches": neither,
        "float64_audited_points": len(details),
        "float64_audit_complete": len(details) == len(mismatch_indices),
        "max_displacement_abs_diff_px": (
            float(np.max(usable_delta)) if usable_delta.size else None
        ),
        "p99_displacement_abs_diff_px": float(
            np.percentile(usable_delta, 99.0)
        ) if usable_delta.size else None,
        "points_displacement_diff_gt_0_005": int(
            np.count_nonzero(usable_delta > TAIL_DISPLACEMENT_DIFF_PX)
            + unusable_points
        ),
        "actual_device": gpu.actual_device,
        "algorithm": gpu.algorithm,
        "cpu_verified_subsets": gpu.cpu_verified_subsets,
        "details": details,
    }
    report["checks"] = {
        "all_points_usable": len(centers) > 0 and unusable_points == 0,
        "integer_mismatch_limit": len(mismatch_indices) <= MAX_INTEGER_PEAK_MISMATCHES,
        "float64_audit_complete": report["float64_audit_complete"],
        "float64_reference_agreement": (
            (len(mismatch_indices) == 0 or gpu_exact > cpu_exact) and neither == 0
        ),
        "p99_displacement_limit": (
            report["p99_displacement_abs_diff_px"] is not None
            and report["p99_displacement_abs_diff_px"] <= MAX_P99_DISPLACEMENT_DIFF_PX
        ),
        "tail_fraction_limit": (
            len(centers) > 0
            and report["points_displacement_diff_gt_0_005"] / len(centers)
            <= MAX_TAIL_FRACTION
        ),
        "cuda_device": str(gpu.actual_device).startswith("cuda:"),
        "no_cpu_peak_verification": gpu.cpu_verified_subsets == 0,
    }
    report["passed"] = all(report["checks"].values())
    output = args.output or (
        PRODUCT_ROOT / "work" / "gpu_qualification" / "wide_fast_float64_audit.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    output.write_text(report_json, encoding="utf-8")
    print(report_json)
    print(f"report: {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
