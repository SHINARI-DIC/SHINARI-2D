"""Estimate preprocessing worker counts from CPU cores and total RAM.

The policy is derived from ``src.core.hardware`` with separate environment
settings. The batch GUI and CLI (with ``--max-workers auto``) use
``batch_job_workers()``. The frame and subset methods provide estimates for
Python callers; the preprocessing batch runner does not use those methods.

These heuristics do not measure task memory use, available RAM, or optimal
throughput. Unknown RAM omits the memory limit; an unknown physical-core count
is estimated from logical processors. Memory quantities use decimal GB
(10**9 bytes). Worker-count methods expect ``hard_max >= 1``.

Optional environment variables:
  - SHINARI_PREPROCESS_MAX_JOBS: positive job count overriding CPU/RAM budgets,
    bounded by ``hard_max``.
  - SHINARI_PREPROCESS_PER_JOB_GB: estimated peak RAM per job, in GB.
  - SHINARI_PREPROCESS_FRAME_WORKERS: frame-process count override.
  - SHINARI_PREPROCESS_SUBSET_WORKERS: subset-thread count override.

Legacy ``AIP_*`` names listed in ``_LEGACY_ENV_NAMES`` remain supported.
A nonblank ``SHINARI_PREPROCESS_*`` value takes precedence, even if invalid;
a missing or blank value allows the corresponding legacy value to be used.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)

_LEGACY_ENV_NAMES = {
    "SHINARI_PREPROCESS_MAX_JOBS": "AIP_MAX_JOBS",
    "SHINARI_PREPROCESS_PER_JOB_GB": "AIP_PER_JOB_GB",
    "SHINARI_PREPROCESS_FRAME_WORKERS": "AIP_FRAME_WORKERS",
    "SHINARI_PREPROCESS_SUBSET_WORKERS": "AIP_SUBSET_WORKERS",
}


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
    """Return the reported physical-core count, or estimate half the logical count."""
    try:
        import psutil  # Required at installation; detection errors use the fallback below.
        p = psutil.cpu_count(logical=False)
        if p and p > 0:
            return int(p)
    except Exception:
        pass
    # This fallback assumes about two logical processors per physical core.
    # It does not account for every CPU topology or process affinity limit.
    return max(1, logical // 2) if logical >= 2 else 1


def _safe_ram_gb() -> float:
    """Return total RAM in decimal GB, or 0.0 when detection fails."""
    try:
        import psutil
        return float(psutil.virtual_memory().total) / 1e9
    except Exception:
        return 0.0


# ------------------------------------------------------------------
# Hardware profile
# ------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareProfile:
    """Hardware counts used to estimate concurrency.

    Attributes
    ----------
    logical_cores : int
        Logical processor count from ``os.cpu_count()``, or one if unknown.
    physical_cores : int
        Reported physical cores, or ``max(1, logical_cores // 2)`` if unknown.
    ram_gb : float
        Total physical RAM in decimal GB; zero disables the batch RAM limit.
    """

    logical_cores: int
    physical_cores: int
    ram_gb: float

    # -- Detection ---------------------------------------------------
    @classmethod
    def detect(cls) -> "HardwareProfile":
        lg = _safe_logical_cores()
        ph = _safe_physical_cores(lg)
        ram = _safe_ram_gb()
        prof = cls(
            logical_cores=max(1, lg),
            physical_cores=max(1, min(ph, lg)),  # Clamp the stored count to 1..lg.
            ram_gb=max(0.0, ram),
        )
        logger.info(
            "HardwareProfile: logical=%d physical=%d ram=%.1fGB",
            prof.logical_cores, prof.physical_cores, prof.ram_gb,
        )
        return prof

    # -- Batch job parallelism (independent videos/folders) ---------
    def batch_job_workers(
        self,
        per_job_gb: float = 2.0,
        reserve_cores: int = 1,
        reserve_gb: float = 4.0,
        hard_max: int = 64,
    ) -> int:
        """Estimate concurrent jobs for independent input sequences.

        Use the smaller CPU and total-RAM budgets, with a minimum of one.
        Unknown RAM uses the CPU budget alone. ``SHINARI_PREPROCESS_PER_JOB_GB``
        sets the memory estimate. A positive ``SHINARI_PREPROCESS_MAX_JOBS``
        overrides both budgets, subject to ``hard_max``.

        Parameters
        ----------
        per_job_gb : float
            Estimated peak RAM per job in GB; 2.0 is a default, not a measured bound.
        reserve_cores : int
            Physical cores subtracted from the CPU budget.
        reserve_gb : float
            RAM in GB subtracted from the memory budget; no memory is reserved.
        hard_max : int
            Maximum job count; must be at least one.
        """
        # Apply the memory estimate override with a minimum of 0.25 GB.
        per_job_gb = _env_float("SHINARI_PREPROCESS_PER_JOB_GB", per_job_gb)
        per_job_gb = max(0.25, per_job_gb)

        # CPU cap: physical cores - reserve. Minimum 1.
        cpu_cap = max(1, self.physical_cores - max(0, reserve_cores))

        # RAM cap: (total RAM - reserve) / per job. If RAM is unknown (0), use CPU only.
        if self.ram_gb > 0.0:
            ram_cap = int((self.ram_gb - reserve_gb) / per_job_gb)
            ram_cap = max(1, ram_cap)
        else:
            ram_cap = cpu_cap

        rec = max(1, min(cpu_cap, ram_cap, hard_max))

        # Force override via environment variable (honor an explicit user value; 1..hard_max)
        forced = _env_int("SHINARI_PREPROCESS_MAX_JOBS", 0)
        if forced > 0:
            rec = max(1, min(forced, hard_max))
        return rec

    # -- Frame-level process parallelism (single video) -------------
    def frame_process_workers(self, hard_max: int = 64) -> int:
        """Estimate a process count for fixed-reference frame processing.

        Use 90% of logical processors, rounded down and bounded by one and
        ``hard_max``. A positive ``SHINARI_PREPROCESS_FRAME_WORKERS`` overrides
        this estimate. No RAM limit is applied.
        """
        forced = _env_int("SHINARI_PREPROCESS_FRAME_WORKERS", 0)
        if forced > 0:
            return max(1, min(forced, hard_max))
        return max(1, min(hard_max, int(self.logical_cores * 0.9) or 1))

    # -- Subset / inner thread parallelism (within one engine) -------
    def subset_thread_workers(self, hard_max: int = 16) -> int:
        """Estimate a thread count for processing subsets within one engine.

        Use 75% of logical processors, rounded down and bounded by one and
        ``hard_max`` (default 16). A positive
        ``SHINARI_PREPROCESS_SUBSET_WORKERS`` overrides this estimate.
        Throughput depends on the workload and CPU.
        """
        forced = _env_int("SHINARI_PREPROCESS_SUBSET_WORKERS", 0)
        if forced > 0:
            return max(1, min(forced, hard_max))
        return max(1, min(hard_max, int(self.logical_cores * 0.75) or 1))


# ------------------------------------------------------------------
# Environment variable parsing with defaults
# ------------------------------------------------------------------
def _env_value(name: str) -> str:
    """Return the nonblank current value, otherwise its legacy fallback."""
    raw = os.environ.get(name, "").strip()
    if raw:
        return raw
    legacy_name = _LEGACY_ENV_NAMES.get(name)
    if legacy_name:
        return os.environ.get(legacy_name, "").strip()
    return ""


def _env_int(name: str, default: int) -> int:
    raw = _env_value(name)
    if not raw:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_value(name)
    if not raw:
        return default
    try:
        value = float(raw)
        return value if math.isfinite(value) and value > 0 else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------
# Cached hardware detection
# ------------------------------------------------------------------
@lru_cache(maxsize=1)
def detect_cached() -> HardwareProfile:
    """Reuse the cached hardware profile.

    Call ``HardwareProfile.detect()`` directly for a fresh reading.
    """
    return HardwareProfile.detect()
