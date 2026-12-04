"""Estimate CPU parallelism and memory budgets for DIC analysis.

HardwareProfile supplies separate limits for batches of independent inputs,
frame processes, and subset threads. The defaults are scheduling heuristics;
they do not predict throughput. psutil is imported lazily for CPU and memory queries.
Missing core counts use fallback values; unknown total RAM leaves the batch
limit CPU-based. Frame processing separately checks available RAM.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Hardware detection with fallback values
# ------------------------------------------------------------------
def _safe_logical_cores() -> int:
    try:
        n = os.cpu_count()
        return int(n) if n and n > 0 else 1
    except Exception:
        return 1


def _safe_physical_cores(logical: int) -> int:
    """Return reported physical cores, or half the logical count (at least one)."""
    try:
        import psutil  # Lazy import: absence does not fail import time
        p = psutil.cpu_count(logical=False)
        if p and p > 0:
            return int(p)
    except Exception:
        pass
    # The fallback assumes two logical processors per physical core.
    # It is a scheduling estimate, not a measurement of the CPU topology.
    return max(1, logical // 2) if logical >= 2 else 1


def _safe_ram_gb() -> float:
    """Return total RAM in GB (10**9 bytes), or zero if detection fails."""
    try:
        import psutil
        return float(psutil.virtual_memory().total) / 1e9
    except Exception:
        return 0.0


def available_memory_bytes() -> int:
    """Return available physical memory in bytes, or zero if unknown.

    Read the current value because memory use changes during analysis.
    """
    try:
        import psutil
        return max(0, int(psutil.virtual_memory().available))
    except Exception:
        return 0


def limit_native_threads():
    """Keep this worker process's numerical libraries on one thread.

    Process-pool workers already supply the parallelism. Return the
    threadpoolctl limiter, which the caller keeps for the process lifetime.
    """
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    # Spawn imports NumPy before the initializer. Limit already-loaded BLAS
    # libraries too; threadpoolctl is a required product dependency.
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)


def icgn_reference_cache_bytes(grid_points: int, subset_size: int,
                               shape: str = "affine") -> int:
    """Estimate reference-cache bytes for inverse compositional Gauss-Newton.

    Include the stored arrays and an allowance for Python objects.
    ``shape`` is the IC-GN shape function (DICParameters.icgn_shape).
    """
    pixels = max(0, int(subset_size)) ** 2
    if shape == "quadratic":
        # Fifteen float64 values per matched pixel (xi, eta, twelve SD
        # channels, f_zm) and a 12x12 inverse Hessian (1152 bytes instead of 288).
        return max(0, int(grid_points)) * (120 * pixels + 2176)
    # Nine float64 values per matched pixel (xi, eta, six SD channels, f_zm); IC-GN
    # matches all subset_size x subset_size pixels.
    return max(0, int(grid_points)) * (72 * pixels + 1312)


def icgn_reference_cache_limit_bytes() -> int:
    """Return the smaller of 256 MiB and 10% of available RAM."""
    return min(256 * 1024 ** 2, available_memory_bytes() // 10)


@dataclass(frozen=True)
class FrameMemoryPlan:
    """Process count, frames per chunk, and maximum outstanding chunks.

    ``estimated_bytes`` is the estimated memory for parallel execution;
    zero marks sequential execution, not zero memory use. ``budget_bytes``
    is the memory allowance used to select the plan. Outstanding chunks
    include both running and queued work.
    """

    workers: int
    chunk: int
    max_inflight: int
    estimated_bytes: int
    budget_bytes: int
    available_bytes: int = 0


def plan_frame_memory(
    *, frame_bytes: int, pixels: int, grid_points: int,
    requested_workers: int, chunk: int = 8, max_inflight: int = 0,
    reference_cache_bytes: int = 0, memory_budget_bytes: int | None = None,
) -> FrameMemoryPlan:
    """Select frame parallelism using an estimate of memory consumption.

    The estimate includes interpreter/library overhead, working images,
    point fields, reference caches, and input/result buffers. The default budget
    is the smaller of 70% of available RAM and available RAM minus 1 GiB,
    with a minimum of zero. If supplied, memory_budget_bytes further caps it.
    It does not cover future growth of results retained by the caller.
    Worker and chunk requests are upper bounds. If RAM is unknown or no
    parallel plan fits, select sequential execution in the calling process.
    """
    available = available_memory_bytes()
    budget = max(0, min(int(available * 0.70), available - 1024 ** 3))
    if memory_budget_bytes is not None:
        # Batch jobs share one parent allowance; each pool gets only its share.
        budget = min(budget, max(0, int(memory_budget_bytes)))
    requested_workers = min(64, max(1, int(requested_workers)))
    chunk = min(8, max(1, int(chunk)))
    result_bytes = max(0, int(grid_points)) * 128
    worker_bytes = (
        512 * 1024 ** 2 + int(frame_bytes) + int(pixels) * 24
        + int(grid_points) * 256 + max(0, int(reference_cache_bytes))
    )

    def estimate(workers: int, size: int, inflight: int) -> int:
        # Two spare parent chunks cover the just-yielded preview/result and
        # serialization buffers while the submission window is refilled.
        return (
            workers * worker_bytes
            + (inflight + 2) * size * (2 * frame_bytes + 2 * result_bytes)
            + workers * size * (frame_bytes + result_bytes)
        )

    for size in range(chunk, 0, -1):
        for workers in range(requested_workers, 1, -1):
            desired = (min(workers + 2, max(1, int(max_inflight)))
                       if max_inflight else workers + 2)
            for inflight in range(desired, 0, -1):
                # Do not spawn processes for slots the window cannot feed.
                active_workers = min(workers, inflight)
                if active_workers < 2:
                    continue
                needed = estimate(active_workers, size, inflight)
                if needed <= budget:
                    return FrameMemoryPlan(active_workers, size, inflight, needed, budget,
                                           available)
    return FrameMemoryPlan(1, 1, 1, 0, budget, available)


# ------------------------------------------------------------------
# Hardware profile
# ------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareProfile:
    """CPU and total-memory snapshot used to estimate parallelism.

    Attributes
    ----------
    logical_cores : int
        Logical processors reported by os.cpu_count, or one if unknown.
    physical_cores : int
        Physical cores reported by psutil, or half the logical count
        (minimum one) if unknown.
    ram_gb : float
        Total RAM in GB (10**9 bytes). Zero means unknown; batch job
        limits then use the CPU count alone.
    """

    logical_cores: int
    physical_cores: int
    ram_gb: float

    # -- Detection ---------------------------------------------------
    @classmethod
    def detect(cls) -> "HardwareProfile":
        """Read a fresh CPU and total-memory snapshot."""
        lg = _safe_logical_cores()
        ph = _safe_physical_cores(lg)
        ram = _safe_ram_gb()
        prof = cls(
            logical_cores=max(1, lg),
            physical_cores=max(1, min(ph, lg)),  # guarantee physical <= logical
            ram_gb=max(0.0, ram),
        )
        logger.info(
            "HardwareProfile: logical=%d physical=%d ram=%.1fGB",
            prof.logical_cores, prof.physical_cores, prof.ram_gb,
        )
        return prof

    # -- Batch job parallelism (independent inputs) -------------------
    def batch_job_workers(
        self,
        per_job_gb: float = 2.0,
        reserve_cores: int = 1,
        reserve_gb: float = 4.0,
        hard_max: int = 64,
    ) -> int:
        """Estimate concurrent jobs for batches of independent inputs.

        Use the smaller CPU and total-RAM budgets, with a minimum of one.
        Unknown RAM uses the CPU budget alone. ``SHINARI_PER_JOB_GB`` sets
        the per-job memory estimate. A positive ``SHINARI_MAX_JOBS``
        overrides both budgets, subject to ``hard_max``.

        Parameters
        ----------
        per_job_gb : float
            Estimated peak RAM per job in GB, including retained results.
        reserve_cores : int
            Physical cores subtracted from the CPU budget.
        reserve_gb : float
            RAM in GB subtracted from the memory budget.
        hard_max : int
            Maximum job count; must be at least one.
        """
        # Apply the memory estimate override with a minimum of 0.25 GB.
        per_job_gb = _env_float("SHINARI_PER_JOB_GB", per_job_gb)
        per_job_gb = max(0.25, per_job_gb)

        # CPU cap: physical cores - reserve. Minimum 1.
        cpu_cap = max(1, self.physical_cores - max(0, reserve_cores))

        # RAM cap: (total RAM - reserve) / per job. CPU only if RAM unknown (0).
        if self.ram_gb > 0.0:
            ram_cap = int((self.ram_gb - reserve_gb) / per_job_gb)
            ram_cap = max(1, ram_cap)
        else:
            ram_cap = cpu_cap

        rec = max(1, min(cpu_cap, ram_cap, hard_max))

        # An explicit job count replaces the CPU/RAM estimate.
        forced = _env_int("SHINARI_MAX_JOBS", 0)
        if forced > 0:
            rec = max(1, min(forced, hard_max))
        return rec

    # -- Frame-level process parallelism (one input sequence) ----------
    def frame_process_workers(self, hard_max: int = 64) -> int:
        """CPU ceiling for fixed-reference frame process parallelism.

        Default to 90% of logical processors, rounded down and bounded by
        one and ``hard_max``. ``SHINARI_FRAME_WORKERS`` overrides this count.
        The frame-processing caller also applies ``plan_frame_memory``
        using available RAM, including when the count is overridden.
        """
        forced = _env_int("SHINARI_FRAME_WORKERS", 0)
        if forced > 0:
            return max(1, min(forced, hard_max))
        return max(1, min(hard_max, int(self.logical_cores * 0.9) or 1))

    # -- Subset-level thread parallelism (within a single engine) ------
    def subset_thread_workers(self, hard_max: int = 16) -> int:
        """Estimate the number of subset threads within one DIC engine.

        Default to 75% of logical processors, rounded down and bounded by
        one and ``hard_max``. ``SHINARI_SUBSET_WORKERS`` overrides this count.
        Throughput depends on the workload and CPU; this is a heuristic.
        """
        forced = _env_int("SHINARI_SUBSET_WORKERS", 0)
        if forced > 0:
            return max(1, min(forced, hard_max))
        return max(1, min(hard_max, int(self.logical_cores * 0.75) or 1))


# ------------------------------------------------------------------
# Environment variable parsing with defaults
# ------------------------------------------------------------------
def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------
# Cached CPU and total-memory snapshot
# ------------------------------------------------------------------
@lru_cache(maxsize=1)
def detect_cached() -> HardwareProfile:
    """Return the cached profile; use HardwareProfile.detect for a fresh one."""
    return HardwareProfile.detect()
