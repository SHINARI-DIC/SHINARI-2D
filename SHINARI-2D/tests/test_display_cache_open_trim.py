"""An open project's cache group keeps only what is in use once it exceeds the limit.

Changing the correction settings while a project stays open adds one copy of
the corrected series per setting to the same group. When the group alone
exceeds the disk limit, cleanup deletes what no frame uses: copies of earlier
sessions first, then this session's series of older settings. The current
series, queued writes and frames being computed stay, and their values do not
change. Below the limit nothing is deleted.
"""
from __future__ import annotations

import gc
import os
import threading

import numpy as np
import pytest

from src.gui.display_cache_policy import DisplayCachePolicy
from src.gui.display_cache_store import DisplayCacheStore

SPEC = {"value": {"dtype": "<f8", "shape": (4, 5)}}
FRAMES = 4


def _root(tmp_path):
    return tmp_path / "output" / "view_0123456789abcdef" / "display_cache"


def _policy(tmp_path, monkeypatch, limit=1 << 40):
    policy = DisplayCachePolicy(tmp_path / "output", limit)
    # Synchronous cleanup in the test; scheduling has its own tests.
    monkeypatch.setattr(policy, "request_cleanup", lambda: None)
    return policy


def _values(settings, frame):
    return np.full((4, 5), frame + 0.25, np.float64) * (1 + len(settings))


def _publish(store, series, settings):
    for frame in range(FRAMES):
        allocations = store.allocate_frame(series, frame, FRAMES, SPEC,
                                           result_digest=f"r{frame}", settings_digest=settings)
        allocations["value"].array[:] = _values(settings, frame)
        store.commit_frame(series, frame, metadata={"frame": frame})
        for allocation in allocations.values():
            allocation.close()


def _views(store, settings):
    found = [store.lookup_frame(result_digest=f"r{frame}", settings_digest=settings)
             for frame in range(FRAMES)]
    return [None if item is None else item[0]["value"] for item in found]


def _records(root, settings):
    from src.gui.display_cache_store import _read_record
    return [path for path in root.glob("f*.json")
            if (_read_record(path) or {}).get("settings_digest") == settings]


def _files(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


@pytest.mark.parametrize("budget", [0, 1 << 20], ids=["disk-slabs", "memory-slabs"])
def test_over_the_limit_only_the_current_settings_remain(tmp_path, monkeypatch, budget):
    root = _root(tmp_path)
    policy = _policy(tmp_path, monkeypatch)
    store = DisplayCacheStore(root, ram_budget_bytes=budget, cache_policy=policy)
    try:
        for series, settings in (("first", "a"), ("second", "b"), ("third", "c")):
            _publish(store, series, settings)
        assert store.wait_persisted(10)
        current = _views(store, "c")
        expected = [view.copy() for view in current]
        gc.collect()
        assert all(len(_records(root, settings)) == FRAMES for settings in "abc")

        # Within the limit nothing is deleted.
        before = _files(root)
        result = policy.cleanup()
        assert _files(root) == before and result.get("trimmed_bytes", 0) == 0

        policy.limit_bytes = 1
        result = policy.cleanup()
        assert root.exists()
        assert not _records(root, "a") and not _records(root, "b")
        assert len(_records(root, "c")) == FRAMES
        assert result["trimmed_bytes"] > 0 and result["removed_groups"] == 0
        # Only the current series' slab folder is left.
        assert len([path for path in root.iterdir() if path.is_dir()]) == 1
        for view, values in zip(current, expected):
            assert view.tobytes() == values.tobytes()
        assert _views(store, "a") == [None] * FRAMES

        # A deleted series is prepared again when it is needed.
        _publish(store, "first", "a")
        for frame, view in enumerate(_views(store, "a")):
            assert view.tobytes() == _values("a", frame).tobytes()
        assert store.wait_persisted(10)
    finally:
        store.close()
    # The kept copies stay reusable in the next session, CRC checked.
    with DisplayCacheStore(root, cache_policy=policy) as reopened:
        for frame, view in enumerate(_views(reopened, "c")):
            assert view.tobytes() == _values("c", frame).tobytes()


def test_queued_writes_and_frames_being_computed_are_kept(tmp_path, monkeypatch):
    root = _root(tmp_path)
    policy = _policy(tmp_path, monkeypatch, limit=1)
    store = DisplayCacheStore(root, ram_budget_bytes=1 << 20, cache_policy=policy)
    gate = threading.Event()
    gate.set()
    original = store._persist_frame

    def gated(*args):
        assert gate.wait(20)
        return original(*args)

    monkeypatch.setattr(store, "_persist_frame", gated)
    try:
        _publish(store, "old", "a")
        assert store.wait_persisted(10)
        gate.clear()
        _publish(store, "queued", "b")
        store.allocate_frame("computing", 0, FRAMES, SPEC,
                             result_digest="r0", settings_digest="c")
        policy.cleanup()
        assert not _records(root, "a")
        assert set(store._series) == {"queued", "computing"}
        gate.set()
        assert store.wait_persisted(10)
        assert len(_records(root, "b")) == FRAMES
        policy.cleanup()
        # Written now and unused: removed. The frame being computed stays.
        assert not _records(root, "b")
        assert set(store._series) == {"computing"}
        assert store.abort_frame("computing", 0)
    finally:
        gate.set()
        store.close()


@pytest.mark.skipif(os.name != "nt", reason="other processes' locks are told apart on Windows only")
def test_earlier_sessions_unused_copies_go_first(tmp_path, monkeypatch):
    root = _root(tmp_path)
    policy = _policy(tmp_path, monkeypatch)
    with DisplayCacheStore(root, ram_budget_bytes=0, cache_policy=policy) as earlier:
        _publish(earlier, "unused", "p")
        _publish(earlier, "reused", "q")
        assert earlier.wait_persisted(10)
    gc.collect()
    store = DisplayCacheStore(root, ram_budget_bytes=0, cache_policy=policy)
    try:
        reused = _views(store, "q")
        assert all(view is not None for view in reused)
        _publish(store, "old-settings", "d")
        _publish(store, "current", "c")
        assert store.wait_persisted(10)
        current = _views(store, "c")
        gc.collect()
        unused_bytes = sum(path.stat().st_size for path in _records(root, "p"))
        from src.gui.display_cache_store import _read_record
        slab = root / _read_record(_records(root, "p")[0])["arrays"]["value"]["path"]
        unused_bytes += slab.stat().st_size
        # Just enough excess for the earlier session's unused copy.
        total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        policy.limit_bytes = total - unused_bytes
        result = policy.cleanup()
        assert not _records(root, "p") and not slab.exists()
        assert len(_records(root, "q")) == FRAMES   # its frames are displayed
        assert len(_records(root, "d")) == FRAMES   # this session's, newer
        assert result["trimmed_bytes"] == unused_bytes
        policy.limit_bytes = 1
        policy.cleanup()
        assert not _records(root, "d")
        assert len(_records(root, "q")) == FRAMES and len(_records(root, "c")) == FRAMES
        for frame, (old, new) in enumerate(zip(reused, current)):
            assert old.tobytes() == _values("q", frame).tobytes()
            assert new.tobytes() == _values("c", frame).tobytes()
    finally:
        store.close()


def test_correction_changed_three_times_keeps_the_current_copies(tmp_path, monkeypatch):
    """The real preparation service: three correction settings, one series each."""
    from dataclasses import asdict
    from src.core.correction import CorrectionParameters, apply_correction_to_result
    from src.gui.display_preparation import DisplayPreparationService
    from tests.test_display_preparation_process import POST, _result, _same_prepared

    root = _root(tmp_path)
    policy = _policy(tmp_path, monkeypatch)
    raws = [_result(index) for index in range(3)]

    def settings_for(window):
        params = CorrectionParameters(enabled=True, polyfit_window=window, polyfit_degree=1)
        return params, dict(correction_params=asdict(params), step_size=5,
                            measure="green_lagrange", **POST)

    def prepare(service, window):
        _params, settings = settings_for(window)
        return [service.prepare(raw, operation="correction", settings=settings,
                                series_key="corrected", frame_index=index, frame_count=len(raws))
                for index, raw in enumerate(raws)]

    service = DisplayPreparationService(root, memory_budget_bytes=0, cache_policy=policy)
    try:
        for window in (2, 3, 4):
            # The view moves on to the new setting; the earlier values are dropped.
            current = prepare(service, window)
        gc.collect()
        assert service.wait_persisted(10)
        assert len(list(root.glob("f*.json"))) == 3 * len(raws)
        policy.limit_bytes = 1
        result = policy.cleanup()
        assert len(list(root.glob("f*.json"))) == len(raws)
        assert result["trimmed_bytes"] > 0
        params, _settings = settings_for(4)
        for prepared, raw in zip(current, raws):
            _same_prepared(prepared, apply_correction_to_result(
                raw, params, 5, measure="green_lagrange", **POST), "correction")
        hits = service.statistics["cache_hits"]
        again = prepare(service, 2)
        assert service.statistics["cache_hits"] == hits   # computed again
        params, _settings = settings_for(2)
        for prepared, raw in zip(again, raws):
            _same_prepared(prepared, apply_correction_to_result(
                raw, params, 5, measure="green_lagrange", **POST), "correction")
    finally:
        service.close()
