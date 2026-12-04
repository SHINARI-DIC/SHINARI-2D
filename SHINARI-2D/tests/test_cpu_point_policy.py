"""Budget boundaries are separate from numerical point-worker validation."""
from dataclasses import replace

import pytest

from src.core import cpu_point_policy as policy
from src.core.dic_engine import DICParameters
from src.core.hardware import HardwareProfile


@pytest.fixture
def roomy(monkeypatch):
    monkeypatch.setattr(policy.hardware, "available_memory_bytes", lambda: 32 * 1024 ** 3)
    monkeypatch.setattr(policy.hardware, "detect_cached", lambda: HardwareProfile(32, 24, 128.))
    monkeypatch.delenv("SHINARI_SUBSET_WORKERS", raising=False)
    return DICParameters(method="TplMatch", subpixel_method="icgn", subset_size=25,
                         adaptive_reference=True, n_workers=0)


def plan(params, **kwargs):
    return policy.plan_cpu_point_execution(params, **{
        "frame_count": 600, "point_count": 715,
        "image_shape": (600, 800), "image_itemsize": 4, **kwargs,
    })


def test_same_single_and_one_job_budget(roomy):
    budget = policy.standalone_cpu_budget()
    a = plan(roomy)
    b = plan(roomy, worker_limit=budget["worker_limit"],
             memory_budget_bytes=budget["memory_budget_bytes"])
    assert a == b
    assert (a.mode, a.workers) == ("processes", 8)
    record = a.to_record()
    record["workers"] = 99
    assert a.workers == 8


@pytest.mark.parametrize("requested,limit,maximum", [(1, 8, 1), (2, 8, 2), (3, 8, 3), (16, 3, 3), (0, 1, 1)])
def test_never_increases_explicit_or_job_limit(roomy, requested, limit, maximum):
    p = plan(replace(roomy, n_workers=requested), worker_limit=limit)
    assert p.workers <= maximum
    assert p.requested_workers == requested


def test_environment_override_is_upper_bound(roomy, monkeypatch):
    monkeypatch.setenv("SHINARI_SUBSET_WORKERS", "2")
    assert plan(roomy).workers == 2


@pytest.mark.parametrize("kwargs,reason", [
    ({"frame_count": 3}, "short_sequence"),
    ({"frame_count": None}, "unknown_sequence_length"),
    ({"point_count": 24}, "small_point_workload"),
    ({"image_shape": (5000, 5000)}, "large_image_sparse_points"),
    ({"memory_budget_bytes": 0}, "memory_or_point_budget"),
])
def test_conservative_fallback(roomy, kwargs, reason):
    p = plan(roomy, **kwargs)
    assert (p.mode, p.workers, p.reason) == ("threads", 2, reason)


def test_memory_count_is_reduced_not_budget_bypassed(roomy):
    p = plan(roomy, memory_budget_bytes=1250 * 1024 ** 2)
    assert (p.mode, p.workers) == ("processes", 4)
    assert p.estimated_bytes <= p.memory_budget_bytes


def test_zero_available_memory_preserves_threads(roomy, monkeypatch):
    monkeypatch.setattr(policy.hardware, "available_memory_bytes", lambda: 0)
    assert plan(roomy).mode == "threads"


@pytest.mark.parametrize("changes", [
    {"adaptive_reference": False},
    {"subpixel_method": "parabola"}, {"method": "muDIC"},
])
def test_other_routes_remain_outside_process_scope(roomy, changes):
    assert plan(replace(roomy, **changes)).mode == "threads"


def test_sequential_is_covered(roomy):
    p = plan(replace(roomy, adaptive_reference=False, update_reference=True))
    assert (p.mode, p.workers) == ("processes", 8)


@pytest.mark.parametrize("frames,points,mode,workers", [
    (16, 228, "threads", 2), (31, 228, "threads", 2),
    (32, 228, "processes", 2), (16, 715, "processes", 8),
])
def test_small_sequential_startup_must_be_amortized(roomy, frames, points, mode, workers):
    p = plan(replace(roomy, adaptive_reference=False, update_reference=True),
             frame_count=frames, point_count=points)
    assert (p.mode, p.workers) == (mode, workers)
    if mode == "threads":
        assert p.reason == "short_small_sequential"


def test_measured_small_adaptive_route_keeps_processes(roomy):
    p = plan(roomy, frame_count=16, point_count=228)
    assert (p.mode, p.workers) == ("processes", 2)


def test_legacy_gpu_flag_does_not_override_selected_cpu_route(roomy):
    assert plan(replace(roomy, use_gpu=True)).mode == "processes"
