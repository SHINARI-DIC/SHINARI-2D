"""Small reference kernels use bounded auto threads without overriding explicit choices."""
from __future__ import annotations

import pytest

from src.core import dic_engine, hardware
from src.core.dic_engine import DICParameters, OpenCVBackend, resolve_subset_workers


@pytest.fixture(autouse=True)
def machine_policy(monkeypatch):
    monkeypatch.delenv("SHINARI_SUBSET_WORKERS", raising=False)
    monkeypatch.setattr(hardware, "detect_cached", lambda: hardware.HardwareProfile(
        logical_cores=24, physical_cores=16, ram_gb=16.,
    ))


@pytest.mark.parametrize("reference,subpixel,search,expected", [
    ("sequential", "icgn", 30, 2),
    ("sequential", "icgn", 100, 2),
    ("adaptive", "icgn", 30, 2),
    ("adaptive", "icgn", 100, 2),
    ("adaptive", "parabola", 30, 16),
    ("adaptive", "gaussian", 100, 16),
    ("fixed", "parabola", 30, 16),
    ("fixed", "gaussian", 30, 16),
    ("fixed", "icgn", 30, 16),
])
def test_automatic_reference_workers_follow_measured_workloads(reference, subpixel, search, expected):
    params = DICParameters(update_reference=reference == "sequential",
                           adaptive_reference=reference == "adaptive",
                           subpixel_method=subpixel, search_range=search)
    assert resolve_subset_workers(params) == expected


@pytest.mark.parametrize("requested", [1, 3, 17])
@pytest.mark.parametrize("environment", ["", "5"])
def test_explicit_point_count_wins_over_both_automatic_policies(monkeypatch, requested, environment):
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", environment)
    params = DICParameters(update_reference=True, subpixel_method="icgn", n_workers=requested)
    assert resolve_subset_workers(params) == requested
    assert resolve_subset_workers(params, worker_limit=2) == min(requested, 2)


@pytest.mark.parametrize("environment", ["3", " 5 ", "32"])
def test_positive_environment_override_preserves_hardware_override_semantics(monkeypatch, environment):
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", environment)
    params = DICParameters(update_reference=True, subpixel_method="icgn")
    expected = hardware.detect_cached().subset_thread_workers()
    assert resolve_subset_workers(params) == expected
    assert resolve_subset_workers(params, worker_limit=2) == min(expected, 2)


@pytest.mark.parametrize("environment", ["", "invalid", "0", "-2", "1.5"])
def test_unset_or_invalid_environment_keeps_the_measured_automatic_policy(monkeypatch, environment):
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", environment)
    assert resolve_subset_workers(DICParameters(update_reference=True, subpixel_method="icgn")) == 2


def test_automatic_ceiling_does_not_increase_a_small_machine_or_batch_budget(monkeypatch):
    monkeypatch.setattr(dic_engine, "_auto_n_workers", lambda: 1)
    params = DICParameters(adaptive_reference=True, subpixel_method="icgn")
    assert resolve_subset_workers(params) == 1
    assert resolve_subset_workers(params, worker_limit=8) == 1
    monkeypatch.setattr(dic_engine, "_auto_n_workers", lambda: 16)
    assert resolve_subset_workers(params, worker_limit=1) == 1




@pytest.mark.parametrize("values", [
    {},
    {"update_reference": True, "subpixel_method": "icgn"},
    {"adaptive_reference": True, "subpixel_method": "parabola"},
    {"adaptive_reference": True, "subpixel_method": "icgn"},
])
def test_explicit_single_worker_keeps_other_native_thread_paths_unchanged(monkeypatch, values):
    calls = []
    monkeypatch.setattr(dic_engine.cv2, "setNumThreads", calls.append)
    backend = OpenCVBackend(DICParameters(n_workers=1, **values))
    try:
        assert backend._get_pool() is None
        assert calls == []
    finally:
        backend.close()
