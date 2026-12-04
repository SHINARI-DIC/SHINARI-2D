"""Report CUDA repeatability and memory use for one synthetic image pair.

Run in the isolated GPU environment created by setup, normally through
qualify_product.ps1. The fixture uses seed 77 and a nominal translation of
3.25 pixels horizontally and 2.5 pixels vertically, with cubic resampling and
reflected boundaries. Every repetition uses the same pair.

The pass flag checks repeated result bytes after warmup, reported CUDA use,
and at most 1 MiB (1,048,576 bytes) of growth in the matcher's live memory pool.
That threshold is a project regression tolerance. This check alone does not
establish displacement accuracy, numerical validity, or stability on other
images. The two memory endpoints do not measure transient peaks, cached free
blocks, other GPU allocations, or host memory.

Times are milliseconds per measured match; setup and the digest calculation
are excluded. No speed threshold is applied. The fast mode requires zero
reported CPU ambiguity verification; opencv-compatible mode permits it.
The JSON output is written to --output, or work/gpu_qualification by default.
An existing destination is replaced. A failed run must not reuse an older report.

``--subpixel icgn`` repeats the worker-side IC-GN pipeline instead: the fused
ZNCC match, ``icgn_backend.FixedReferenceICGNSession`` (``--icgn-interp``,
``--icgn-shape`` affine or quadratic, worker default threads) and
``icgn_reference.run_fixed_reference_icgn`` with the neighbour retry, ending
in the (N, 12) result rows. Every measured frame
must reproduce the warm-up digest of the compact ZNCC result and the rows
exactly, at least one subset must be accepted, and the summed live-memory
growth of the matcher and IC-GN pools must stay within 1 MiB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

PRODUCT_ROOT = Path(__file__).resolve().parents[2]
SRC = PRODUCT_ROOT / "src" / "gpu_worker"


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


_force_sys_path_front(SRC)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shinari_gpu_zncc.capability import probe_cuda  # noqa: E402
from shinari_gpu_zncc.contracts import ZNCCGeometry  # noqa: E402
from shinari_gpu_zncc.fused_backend import (  # noqa: E402
    CupyFusedZNCCMatcher,
    FusedZNCCOptions,
)
from shinari_gpu_zncc.icgn_backend import (  # noqa: E402
    FixedReferenceICGNSession,
)
from shinari_gpu_zncc.icgn_reference import (  # noqa: E402
    STATUS_NAMES,
    ICGNSettings,
    grid_shape_from_centers,
    rows_from_result,
    run_fixed_reference_icgn,
)
from shinari_gpu_zncc.reference import (  # noqa: E402
    displacements_from_compact,
    rounded_centers,
)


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


def speckle(size: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((size, size), dtype=np.float64)
    count = size * size // 24
    image[rng.integers(0, size, count), rng.integers(0, size, count)] = rng.uniform(
        80, 255, count
    )
    image = cv2.GaussianBlur(image, (0, 0), 1.05)
    return np.asarray(image / image.max() * 255, dtype=np.uint8)


def dense_icgn_speckle(size: int, seed: int = 77) -> np.ndarray:
    """Deterministic textured repeatability input without sparse flat windows.

    The original sparse, quantized fixture remains ``speckle``. At S9/R45 it
    triggers the established CUDA low-texture rejection, so it is a negative
    guard fixture rather than a valid input for repeated IC-GN calculations.
    Accuracy is assessed by the separate known-truth qualification matrix.
    """
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), 1.05)
    return np.rint(20 + 215 * (image - image.min()) / np.ptp(image)).astype(np.uint8)


def centers_for(size: int, geometry: ZNCCGeometry, step: int) -> np.ndarray:
    """Place subset centers on an interior grid; size and step are in pixels."""
    margin = geometry.half + geometry.search_range + 2
    return np.asarray(
        [[x, y] for y in range(margin, size - margin, step)
         for x in range(margin, size - margin, step)],
        dtype=np.float64,
    )


def result_digest(result, geometry: ZNCCGeometry) -> str:
    """Hash compact values and displacements, including any invalid-value bytes."""
    u, v = displacements_from_compact(result, geometry, "parabola")
    digest = hashlib.sha256()
    for array in (result.peak_x, result.peak_y, result.score, result.cross, u, v):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def icgn_digest(compact, rows: np.ndarray, geometry: ZNCCGeometry) -> str:
    """Hash the compact ZNCC result and the (N, 12) IC-GN rows, NaN bytes included."""
    digest = hashlib.sha256(result_digest(compact, geometry).encode("ascii"))
    digest.update(np.ascontiguousarray(rows, dtype=np.float64).view(np.uint8))
    return digest.hexdigest()


def _icgn_soak(
    args: argparse.Namespace,
    capability,
    geometry: ZNCCGeometry,
    centers: np.ndarray,
    reference: np.ndarray,
    current: np.ndarray,
    matcher,
) -> int:
    """Repeat the worker-side IC-GN frame pipeline and write the report."""
    settings = ICGNSettings(interpolation=str(args.icgn_interp), shape=str(args.icgn_shape))
    grid_shape = grid_shape_from_centers(centers)
    center_x, center_y = rounded_centers(centers)
    session = FixedReferenceICGNSession(
        reference, center_x, center_y, geometry.subset_size, settings,
        device_index=0,
    )
    try:
        def run_frame():
            compact = matcher.match(current)
            prepared = session.prepare_frame(current)
            frame = run_fixed_reference_icgn(
                compact, geometry, centers, session.precomp, prepared,
                current.shape, settings, refine=session.refine_batch,
                grid_shape=grid_shape,
            )
            rows = rows_from_result(
                frame, centers, session.precomp.center_x,
                session.precomp.center_y,
            )
            return compact, frame, rows

        for _ in range(args.warmup):
            warm_compact, warm_frame, warm_rows = run_frame()
        expected_digest = icgn_digest(warm_compact, warm_rows, geometry)
        rows_sha256 = hashlib.sha256(
            np.ascontiguousarray(warm_rows, dtype=np.float64).view(np.uint8)
        ).hexdigest()
        # Live allocations in both pools only; cached free blocks are not counted.
        warm_matcher_bytes = int(matcher.memory_pool.used_bytes())
        warm_icgn_bytes = int(session.memory_pool.used_bytes())
        samples: list[float] = []
        kernel_samples: list[float] = []
        icgn_kernel_samples: list[float] = []
        prefilter_samples: list[float] = []
        verified_samples: list[int] = []
        actual_devices: list[str] = []
        exact_repeat = True
        compact, frame, rows = warm_compact, warm_frame, warm_rows
        for _ in range(args.frames):
            start = time.perf_counter()
            compact, frame, rows = run_frame()
            samples.append(time.perf_counter() - start)
            kernel_samples.append(compact.kernel_ms)
            icgn_kernel_samples.append(float(session.last_kernel_ms))
            prefilter_samples.append(
                float(getattr(session, "last_prefilter_ms", 0.0))
            )
            verified_samples.append(int(compact.cpu_verified_subsets))
            actual_devices.append(compact.actual_device)
            exact_repeat &= icgn_digest(compact, rows, geometry) == expected_digest
            exact_repeat &= compact.actual_device.startswith("cuda")
        end_matcher_bytes = int(matcher.memory_pool.used_bytes())
        end_icgn_bytes = int(session.memory_pool.used_bytes())
        icgn_actual_device = f"cuda:{int(session.device_index)}"
        icgn_algorithm = str(getattr(session, "algorithm", ""))
        threads = int(getattr(session, "threads", 0))
    finally:
        session.close()
    status = np.asarray(frame.status)
    accepted_count = int(np.count_nonzero(frame.accepted))
    memory_growth = (
        (end_matcher_bytes - warm_matcher_bytes)
        + (end_icgn_bytes - warm_icgn_bytes)
    )
    pure_gpu = bool(
        max(verified_samples) == 0
        and all("+opencv-cpu" not in device for device in actual_devices)
        and icgn_actual_device.startswith("cuda:")
    )
    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "capability": asdict(capability),
        "source_sha256": source_sha256(),
        "numerical_mode": args.numerical_mode,
        "subpixel_method": "icgn",
        "icgn_interp": settings.interpolation,
        "icgn_shape": settings.shape,
        "case": {
            "image": [args.size, args.size],
            "subset_size": args.subset,
            "search_range": args.search,
            "step": args.step,
            "subsets": int(len(centers)),
            "grid_shape": [int(value) for value in grid_shape],
            "warmup_frames": args.warmup,
            "measured_frames": args.frames,
            "icgn_settings": asdict(settings),
            "icgn_threads_per_block": threads,
            "fixture_id": "dense-speckle-icgn-v1",
            "fixture_seed": 77,
            "nominal_translation_xy_px": [3.25, 2.5],
        },
        "algorithm": compact.algorithm,
        "icgn_algorithm": icgn_algorithm,
        "actual_device": compact.actual_device,
        "icgn_actual_device": icgn_actual_device,
        "actual_devices_seen": sorted(set(actual_devices)),
        "actual_cuda_frames": sum(
            device.startswith("cuda") for device in actual_devices
        ),
        "exact_repeat": bool(exact_repeat),
        "result_sha256": expected_digest,
        "rows_sha256": rows_sha256,
        "accepted_count": accepted_count,
        "status_counts": {
            name: int(np.count_nonzero(status == code))
            for code, name in sorted(STATUS_NAMES.items())
        },
        "retry_rounds": int(frame.retry_rounds),
        "rescued": int(frame.rescued),
        "wall_median_ms": statistics.median(samples) * 1000.0,
        "wall_p95_ms": float(np.percentile(samples, 95) * 1000.0),
        "kernel_median_ms": statistics.median(kernel_samples),
        "kernel_p95_ms": float(np.percentile(kernel_samples, 95)),
        "icgn_kernel_median_ms": statistics.median(icgn_kernel_samples),
        "icgn_kernel_p95_ms": float(np.percentile(icgn_kernel_samples, 95)),
        "icgn_prefilter_median_ms": statistics.median(prefilter_samples),
        "cpu_verified_subsets_min": min(verified_samples),
        "cpu_verified_subsets_max": max(verified_samples),
        "cpu_verified_fraction_max": max(verified_samples) / max(1, len(centers)),
        "warm_allocated_bytes": warm_matcher_bytes + warm_icgn_bytes,
        "end_allocated_bytes": end_matcher_bytes + end_icgn_bytes,
        "matcher_memory_growth_bytes": end_matcher_bytes - warm_matcher_bytes,
        "icgn_memory_growth_bytes": end_icgn_bytes - warm_icgn_bytes,
        "memory_growth_bytes": memory_growth,
        "pure_gpu_proven": pure_gpu,
        "passed": bool(
            exact_repeat
            and accepted_count > 0
            and memory_growth <= 1024 ** 2
            and (args.numerical_mode != "fast" or pure_gpu)
        ),
    }
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = (
            PRODUCT_ROOT / "work" / "gpu_qualification"
            / f"cuda_soak_icgn_{settings.shape}_{settings.interpolation}_{stamp}.json"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report: {output}")
    return 0 if report["passed"] else 1


def source_sha256() -> str:
    """Hash worker Python paths and bytes on disk; this script is not included."""
    digest = hashlib.sha256()
    for path in sorted(SRC.rglob("*.py")):
        digest.update(path.relative_to(SRC).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--subset", type=int, default=17)
    parser.add_argument("--search", type=int, default=50)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--threads", type=int, default=512)
    parser.add_argument(
        "--numerical-mode",
        choices=("fast", "opencv-compatible"),
        default="fast",
    )
    parser.add_argument(
        "--subpixel",
        choices=("parabola", "icgn"),
        default="parabola",
        help="parabola: fused ZNCC match only; icgn: worker IC-GN pipeline",
    )
    parser.add_argument(
        "--icgn-interp",
        choices=("bspline3", "bspline5"),
        default="bspline5",
    )
    parser.add_argument(
        "--icgn-shape",
        choices=("affine", "quadratic"),
        default="affine",
        help="IC-GN shape function (with --subpixel icgn)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 1:
        raise ValueError("frames and warmup must be positive")

    capability = probe_cuda()
    if not capability.available:
        print("[FAIL] CUDA unavailable; soak cannot fall back to CPU")
        return 2
    geometry = ZNCCGeometry(args.subset, args.search)
    reference = dense_icgn_speckle(args.size) if args.subpixel == "icgn" else speckle(args.size)
    centers = centers_for(args.size, geometry, args.step)
    matrix = np.float32([[1, 0, 3.25], [0, 1, 2.5]])
    current = cv2.warpAffine(
        reference, matrix, (args.size, args.size),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    constants = worker_float32_constants(reference)
    reference = to_worker_float32(reference, constants)
    current = to_worker_float32(current, constants)
    matcher = CupyFusedZNCCMatcher(
        reference, centers, geometry,
        options=FusedZNCCOptions(
            threads_per_block=args.threads,
            verify_ambiguous_with_opencv=(
                args.numerical_mode == "opencv-compatible"
            ),
        ),
    )
    if args.subpixel == "icgn":
        try:
            return _icgn_soak(
                args, capability, geometry, centers, reference, current, matcher
            )
        finally:
            matcher.close()
    for _ in range(args.warmup):
        warm_result = matcher.match(current)
    expected_digest = result_digest(warm_result, geometry)
    # Live allocations in this pool only; cached free blocks are not counted.
    warm_bytes = int(matcher.memory_pool.used_bytes())
    samples: list[float] = []
    kernel_samples: list[float] = []
    verified_samples: list[int] = []
    actual_devices: list[str] = []
    exact_repeat = True
    for _ in range(args.frames):
        start = time.perf_counter()
        result = matcher.match(current)
        samples.append(time.perf_counter() - start)
        kernel_samples.append(result.kernel_ms)
        verified_samples.append(int(result.cpu_verified_subsets))
        actual_devices.append(result.actual_device)
        exact_repeat &= result_digest(result, geometry) == expected_digest
        exact_repeat &= result.actual_device.startswith("cuda")
    end_bytes = int(matcher.memory_pool.used_bytes())
    memory_growth = end_bytes - warm_bytes
    report = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "capability": asdict(capability),
        "source_sha256": source_sha256(),
        "numerical_mode": args.numerical_mode,
        "case": {
            "image": [args.size, args.size],
            "subset_size": args.subset,
            "search_range": args.search,
            "step": args.step,
            "subsets": int(len(centers)),
            "warmup_frames": args.warmup,
            "measured_frames": args.frames,
        },
        "algorithm": result.algorithm,
        "actual_device": result.actual_device,
        "actual_devices_seen": sorted(set(actual_devices)),
        "actual_cuda_frames": sum(
            device.startswith("cuda") for device in actual_devices
        ),
        "exact_repeat": bool(exact_repeat),
        "result_sha256": expected_digest,
        "wall_median_ms": statistics.median(samples) * 1000.0,
        "wall_p95_ms": float(np.percentile(samples, 95) * 1000.0),
        "kernel_median_ms": statistics.median(kernel_samples),
        "kernel_p95_ms": float(np.percentile(kernel_samples, 95)),
        "cpu_verified_subsets_min": min(verified_samples),
        "cpu_verified_subsets_max": max(verified_samples),
        # Largest verified count in one measured match / requested subsets.
        "cpu_verified_fraction_max": max(verified_samples) / max(1, len(centers)),
        "ambiguity_tolerance": float(result.ambiguity_tolerance),
        "cross_verification_threshold": float(
            result.cross_verification_threshold
        ),
        "cpu_verifier_workers": int(result.cpu_verifier_workers),
        "warm_allocated_bytes": warm_bytes,
        "end_allocated_bytes": end_bytes,
        "memory_growth_bytes": memory_growth,
        # This describes observed execution, independently of mode exemptions.
        "pure_gpu_proven": bool(
            max(verified_samples) == 0
            and all("+opencv-cpu" not in device for device in actual_devices)
        ),
        "passed": bool(
            exact_repeat
            and memory_growth <= 1024 ** 2
            and (
                args.numerical_mode != "fast"
                or (
                    max(verified_samples) == 0
                    and all(
                        "+opencv-cpu" not in device
                        for device in actual_devices
                    )
                )
            )
        ),
    }
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = (
            PRODUCT_ROOT / "work" / "gpu_qualification" / f"cuda_soak_{stamp}.json"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report: {output}")
    matcher.close()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
