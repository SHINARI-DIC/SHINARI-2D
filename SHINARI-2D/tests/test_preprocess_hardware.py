"""Tests for preprocessing hardware detection and worker-count estimates.

Cover default worker counts, missing psutil, CPU/total-RAM budget examples,
and current and legacy environment-variable overrides.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))



import builtins

import pytest

from src.preprocess.hardware import HardwareProfile, detect_cached


_HARDWARE_ENV_NAMES = (
    "SHINARI_PREPROCESS_MAX_JOBS",
    "SHINARI_PREPROCESS_PER_JOB_GB",
    "SHINARI_PREPROCESS_FRAME_WORKERS",
    "SHINARI_PREPROCESS_SUBSET_WORKERS",
    "AIP_MAX_JOBS",
    "AIP_PER_JOB_GB",
    "AIP_FRAME_WORKERS",
    "AIP_SUBSET_WORKERS",
)


@pytest.fixture(autouse=True)
def _clear_hardware_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep machine-level overrides from leaking into deterministic tests."""
    for name in _HARDWARE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


# ============================================================
# Detected profile bounds
# ============================================================

def test_detect_returns_bounded_profile() -> None:
    p = HardwareProfile.detect()
    assert p.logical_cores >= 1
    assert p.physical_cores >= 1
    assert p.physical_cores <= p.logical_cores  # physical <= logical
    assert p.ram_gb >= 0.0


def test_default_worker_counts_are_positive() -> None:
    p = HardwareProfile.detect()
    assert p.batch_job_workers() >= 1
    assert p.frame_process_workers() >= 1
    assert p.subset_thread_workers() >= 1


def test_detect_cached_returns_same_instance() -> None:
    assert detect_cached() is detect_cached()


# ============================================================
# Detection fallback when psutil cannot be imported
# ============================================================

def test_detect_survives_without_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable psutil uses estimated cores and marks total RAM as unknown."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("simulated: psutil not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    p = HardwareProfile.detect()
    assert p.logical_cores >= 1
    assert p.physical_cores >= 1
    assert p.physical_cores <= p.logical_cores
    assert p.ram_gb == 0.0  # No psutil -> RAM unknown = 0.0
    # Even with the RAM gate disabled, the worker count is still at least 1 via the CPU budget.
    assert p.batch_job_workers() >= 1


# ============================================================
# Smaller CPU and total-RAM budgets
# ============================================================

def test_batch_job_workers_respects_cpu_and_ram_budget() -> None:
    # 16 physical cores and 128 GB total RAM -> CPU budget (16-1=15).
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.batch_job_workers(per_job_gb=2.0, reserve_cores=1, reserve_gb=4.0) == 15

    # 8 GB total RAM -> the memory budget governs: (8-4)/2 = 2.
    p2 = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=8.0)
    assert p2.batch_job_workers(per_job_gb=2.0, reserve_cores=1, reserve_gb=4.0) == 2

    # RAM unknown (0.0) -> CPU budget only
    p3 = HardwareProfile(logical_cores=8, physical_cores=4, ram_gb=0.0)
    assert p3.batch_job_workers(reserve_cores=1) == 3


def test_batch_job_workers_returns_one_for_low_resource_profile() -> None:
    """One physical core and 2 GB total RAM give one job with default settings."""
    p = HardwareProfile(logical_cores=1, physical_cores=1, ram_gb=2.0)
    assert p.batch_job_workers() == 1


# ============================================================
# Environment-variable overrides
# ============================================================

def test_env_max_jobs_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "3")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.batch_job_workers() == 3


def test_env_max_jobs_clamped_to_hard_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "9999")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.batch_job_workers(hard_max=64) == 64


def test_env_invalid_value_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "not-a-number")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    # Invalid values are ignored -> falls back to auto-computation (CPU budget 15)
    assert p.batch_job_workers() == 15


def test_env_frame_and_subset_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_FRAME_WORKERS", "7")
    monkeypatch.setenv("SHINARI_PREPROCESS_SUBSET_WORKERS", "5")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.frame_process_workers() == 7
    assert p.subset_thread_workers() == 5


def test_env_per_job_gb_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """A larger per-job estimate reduces the RAM-limited parallelism."""
    monkeypatch.setenv("SHINARI_PREPROCESS_PER_JOB_GB", "10.0")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=64.0)
    # (64-4)/10 = 6 is the RAM limit, which is < the CPU limit of 15 -> 6
    assert p.batch_job_workers(reserve_cores=1, reserve_gb=4.0) == 6


def test_legacy_environment_names_remain_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIP_MAX_JOBS", "4")
    monkeypatch.setenv("AIP_PER_JOB_GB", "10.0")
    monkeypatch.setenv("AIP_FRAME_WORKERS", "7")
    monkeypatch.setenv("AIP_SUBSET_WORKERS", "5")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=64.0)
    assert p.batch_job_workers(reserve_cores=1, reserve_gb=4.0) == 4
    monkeypatch.delenv("AIP_MAX_JOBS")
    assert p.batch_job_workers(reserve_cores=1, reserve_gb=4.0) == 6
    assert p.frame_process_workers() == 7
    assert p.subset_thread_workers() == 5


def test_official_environment_names_take_priority_over_legacy_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "3")
    monkeypatch.setenv("AIP_MAX_JOBS", "9")
    monkeypatch.setenv("SHINARI_PREPROCESS_PER_JOB_GB", "20.0")
    monkeypatch.setenv("AIP_PER_JOB_GB", "2.0")
    monkeypatch.setenv("SHINARI_PREPROCESS_FRAME_WORKERS", "6")
    monkeypatch.setenv("AIP_FRAME_WORKERS", "12")
    monkeypatch.setenv("SHINARI_PREPROCESS_SUBSET_WORKERS", "4")
    monkeypatch.setenv("AIP_SUBSET_WORKERS", "10")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=64.0)
    assert p.batch_job_workers(reserve_cores=1, reserve_gb=4.0) == 3
    monkeypatch.delenv("SHINARI_PREPROCESS_MAX_JOBS")
    monkeypatch.delenv("AIP_MAX_JOBS")
    assert p.batch_job_workers(reserve_cores=1, reserve_gb=4.0) == 3
    assert p.frame_process_workers() == 6
    assert p.subset_thread_workers() == 4


def test_empty_official_environment_value_uses_legacy_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "   ")
    monkeypatch.setenv("AIP_MAX_JOBS", "2")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.batch_job_workers() == 2


def test_invalid_official_value_does_not_fall_through_to_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHINARI_PREPROCESS_MAX_JOBS", "invalid")
    monkeypatch.setenv("AIP_MAX_JOBS", "2")
    p = HardwareProfile(logical_cores=24, physical_cores=16, ram_gb=128.0)
    assert p.batch_job_workers() == 15
