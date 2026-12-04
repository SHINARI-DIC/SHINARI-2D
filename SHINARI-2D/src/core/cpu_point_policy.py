"""Bound persistent point processes for explicitly scheduled CPU analyses.

These are conservative scheduling heuristics, not accuracy settings. The
ordinary engine remains unchanged unless its caller supplies a series context.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any

from src.core import hardware


def is_cpu_point_candidate(params) -> bool:
    """Whether this is the stateful CPU IC-GN route covered by this policy."""
    return bool(
        params.method == "TplMatch"
        and params.subpixel_method == "icgn"
        and (params.adaptive_reference or params.update_reference
             or getattr(params, "fixed_reference_carryover", False))
    )  # The legacy use_gpu flag does not select a device; the caller does.


def standalone_cpu_budget() -> dict[str, int]:
    """Use the same current CPU/RAM allowance for single and one-job batch."""
    available = hardware.available_memory_bytes()
    return {
        "worker_limit": max(1, int(hardware.detect_cached().frame_process_workers())),
        "memory_budget_bytes": max(0, min(int(available * .70), available - 1024 ** 3)),
        "available_bytes": available,
    }


@dataclass(frozen=True)
class CpuPointPlan:
    mode: str
    workers: int
    reason: str
    requested_workers: int
    worker_limit: int
    frame_count: int | None
    point_count: int
    estimated_bytes: int
    memory_budget_bytes: int
    available_bytes: int

    def to_record(self) -> dict[str, Any]:
        return {"schema_version": 1, **asdict(self)}


def plan_cpu_point_execution(
    params, *, frame_count: int | None, point_count: int,
    image_shape: tuple, image_itemsize: int = 4,
    worker_limit: int | None = None, memory_budget_bytes: int | None = None,
) -> CpuPointPlan:
    """Choose a measured-size process plan without exceeding caller budgets.

    Native libraries use one thread per child. Counts of 2/4/8 are bounded by
    the original user request, the job's CPU share, point work and live RAM.
    Unknown/short sequences retain threads; no implicit optimizer parallelism.
    """
    # Local import avoids a module cycle with the engine's execution hook.
    from src.core.dic_engine import resolve_subset_workers

    budget = standalone_cpu_budget()
    cpu_limit = budget["worker_limit"]
    if worker_limit is not None:
        cpu_limit = min(cpu_limit, max(1, int(worker_limit)))
    memory = budget["memory_budget_bytes"]
    if memory_budget_bytes is not None:
        memory = min(memory, max(0, int(memory_budget_bytes)))
    requested = int(params.n_workers)
    threads = resolve_subset_workers(params, worker_limit=cpu_limit)
    points = max(0, int(point_count))
    count = None if frame_count is None else max(0, int(frame_count))

    def result(mode: str, workers: int, reason: str, estimate: int = 0) -> CpuPointPlan:
        return CpuPointPlan(mode, workers, reason, requested, cpu_limit, count,
                            points, estimate, memory, budget["available_bytes"])

    if not is_cpu_point_candidate(params):
        return result("threads", threads, "unsupported_route")
    if count is None:
        return result("threads", threads, "unknown_sequence_length")
    if count < 16:
        return result("threads", threads, "short_sequence")
    # An equal number of tiny subsets is less work. Use a 25-pixel subset
    # equivalent to avoid spawning for a small amount of point computation.
    equivalent_points = points * max(1, int(params.subset_size)) ** 2 / 25 ** 2
    if points < 32 or equivalent_points < 128:
        return result("threads", threads, "small_point_workload")
    # Normal Windows startup almost consumed the gain for 228 points / 16
    # sequential frames; 32 frames amortized it. Keep this small, short route
    # on threads rather than treating a near-equal timing as a useful speedup.
    if params.update_reference and equivalent_points < 256 and count < 32:
        return result("threads", threads, "short_small_sequential")
    progressive = (params.extra or {}).get("progressive_subset", {})
    if isinstance(progressive, dict) and progressive.get("enabled", False):
        return result("threads", threads, "progressive_not_covered")

    pixels = max(0, int(image_shape[0])) * max(0, int(image_shape[1]))
    # Full-image spline coefficients must retain their original boundary
    # conditions. A sparse ROI in a huge image can make ordinary copies cost
    # more than the point work, so leave that case on the existing route.
    if pixels > points * max(1, int(params.subset_size)) ** 2 * 8:
        return result("threads", threads, "large_image_sparse_points")
    limit = min(8, cpu_limit)
    if requested > 0:
        limit = min(limit, requested)
    else:
        try:
            environment_limit = int(os.environ.get("SHINARI_SUBSET_WORKERS", "0"))
        except (TypeError, ValueError):
            environment_limit = 0
        if environment_limit > 0:
            limit = min(limit, environment_limit)
    if limit < 2:
        return result("threads", threads, "cpu_budget")

    # Measured 715-point children used about 100 MiB each. Reserve 256 MiB
    # before images, spline/temporary arrays and the total sharded cache.
    # Sequential matching also reads the previous full reference image, and
    # carry-over matching the fixed reference image.
    itemsize = max(1, int(image_itemsize))
    image_copies = 2 if (params.update_reference or getattr(
        params, "fixed_reference_carryover", False)) else 1
    per_worker = 256 * 1024 ** 2 + pixels * (image_copies * itemsize + 8 + 24)
    cache = hardware.icgn_reference_cache_bytes(
        points, int(params.subset_size), str(getattr(params, "icgn_shape", "affine")))
    parent_transfer = pixels * (image_copies * itemsize + 8) * 2
    for workers in (8, 4, 2):
        if workers > limit or equivalent_points < workers * 64:
            continue
        estimate = workers * per_worker + cache * 2 + parent_transfer
        if estimate <= memory:
            return result("processes", workers, "stateful_point_parallel", estimate)
    return result("threads", threads, "memory_or_point_budget")
