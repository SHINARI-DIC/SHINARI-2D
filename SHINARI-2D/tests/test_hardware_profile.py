"""Test hardware detection, worker-count estimates, and environment overrides.

Detection checks use the current host and a simulated missing psutil import.
Worker-count checks use constructed CPU/RAM profiles; they do not measure
throughput or memory consumption during analysis.
"""
from __future__ import annotations

import os

import pytest

from src.core.hardware import HardwareProfile, detect_cached


@pytest.fixture(autouse=True)
def _clear_worker_count_overrides(monkeypatch):
    """Remove inherited worker-count overrides; each test sets what it needs."""
    for name in (
        "SHINARI_MAX_JOBS", "SHINARI_PER_JOB_GB",
        "SHINARI_FRAME_WORKERS", "SHINARI_SUBSET_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------
# Detection value bounds and missing-dependency fallback
# ------------------------------------------------------------------
def test_detect_returns_nonnegative_memory_and_bounded_core_counts():
    hw = HardwareProfile.detect()
    assert hw.logical_cores >= 1
    assert hw.physical_cores >= 1
    assert hw.physical_cores <= hw.logical_cores  # physical <= logical
    assert hw.ram_gb >= 0.0


def test_detect_cached_returns_same():
    a = detect_cached()
    b = detect_cached()
    assert a is b


def test_psutil_missing_falls_back(monkeypatch):
    """A simulated missing psutil import gives positive core counts and unknown RAM."""
    import builtins
    real_import = builtins.__import__

    def _no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("simulated: psutil not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    hw = HardwareProfile.detect()
    assert hw.logical_cores >= 1
    assert hw.physical_cores >= 1
    # RAM detection fails -> 0.0 (unknown)
    assert hw.ram_gb == 0.0
    # Even with RAM unknown, the job count is still >= 1 based on CPU
    assert hw.batch_job_workers() >= 1


# ------------------------------------------------------------------
# Scaling of the batch-job parallelism ceiling
# ------------------------------------------------------------------
def test_batch_jobs_one_core_one_gb_returns_one():
    # Construct a profile with one core and 1 GB total RAM.
    hw = HardwareProfile(logical_cores=1, physical_cores=1, ram_gb=1.0)
    assert hw.batch_job_workers() == 1


def test_batch_jobs_low_ram_is_ram_gated():
    """With little RAM, the RAM budget becomes the bottleneck rather than physical cores."""
    # 16 cores but 8GB RAM: (8-4)/2 = 2 jobs
    hw = HardwareProfile(logical_cores=32, physical_cores=16, ram_gb=8.0)
    assert hw.batch_job_workers(per_job_gb=2.0, reserve_gb=4.0) == 2


def test_batch_jobs_high_ram_is_cpu_gated():
    """With ample RAM, physical cores (minus the reserve) become the bottleneck."""
    # Constructed 24-core, 128 GB profile: the CPU budget permits 24-1=23 jobs.
    hw = HardwareProfile(logical_cores=32, physical_cores=24, ram_gb=128.0)
    assert hw.batch_job_workers(per_job_gb=2.0, reserve_cores=1, reserve_gb=4.0) == 23


def test_batch_jobs_respects_hard_max():
    hw = HardwareProfile(logical_cores=256, physical_cores=128, ram_gb=1024.0)
    assert hw.batch_job_workers(hard_max=64) == 64


def test_batch_jobs_env_override(monkeypatch):
    hw = HardwareProfile(logical_cores=32, physical_cores=24, ram_gb=128.0)
    monkeypatch.setenv("SHINARI_MAX_JOBS", "4")
    assert hw.batch_job_workers() == 4
    # Does not exceed hard_max
    monkeypatch.setenv("SHINARI_MAX_JOBS", "9999")
    assert hw.batch_job_workers(hard_max=64) == 64
    # Invalid values are ignored (no exception raised)
    monkeypatch.setenv("SHINARI_MAX_JOBS", "abc")
    assert hw.batch_job_workers() == 23


def test_batch_jobs_per_job_gb_env(monkeypatch):
    hw = HardwareProfile(logical_cores=32, physical_cores=24, ram_gb=128.0)
    # Estimating 30GB per job: (128-4)/30 = 4, RAM-bound
    monkeypatch.setenv("SHINARI_PER_JOB_GB", "30")
    assert hw.batch_job_workers(reserve_gb=4.0) == 4


# ------------------------------------------------------------------
# Frame-process and subset-thread count formulas
# ------------------------------------------------------------------
@pytest.mark.parametrize("logical", [4, 8, 16, 24, 32])
def test_frame_workers_uses_ninety_percent_for_selected_core_counts(logical):
    """Selected logical-core counts return floor(0.9*n), with a minimum of one."""
    hw = HardwareProfile(logical_cores=logical, physical_cores=max(1, logical // 2), ram_gb=64.0)
    expected = max(1, min(64, int(logical * 0.9)))
    assert hw.frame_process_workers() == expected


def test_frame_workers_sixty_four_cores_returns_fifty_seven():
    """A constructed 64-core profile returns floor(0.9*64)=57 frame processes."""
    hw = HardwareProfile(logical_cores=64, physical_cores=64, ram_gb=512.0)
    # The default cap of 64 permits the computed count of 57.
    assert hw.frame_process_workers() == 57


@pytest.mark.parametrize("logical", [4, 8, 16, 24, 32, 64])
def test_subset_workers_uses_seventy_five_percent_with_sixteen_cap(logical):
    """Selected core counts return floor(0.75*n), bounded by one and sixteen."""
    hw = HardwareProfile(logical_cores=logical, physical_cores=max(1, logical // 2), ram_gb=64.0)
    expected = max(1, min(16, int(logical * 0.75)))
    assert hw.subset_thread_workers() == expected


def test_frame_and_subset_env_override(monkeypatch):
    hw = HardwareProfile(logical_cores=32, physical_cores=24, ram_gb=128.0)
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "5")
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", "3")
    assert hw.frame_process_workers() == 5
    assert hw.subset_thread_workers() == 3
