"""Eviction, cross-process ownership and the display-only deletion boundary."""
from __future__ import annotations

import gc
import logging
import os
from pathlib import Path, PureWindowsPath
import stat
import subprocess
import sys
import threading
import time
import uuid

import pytest

from src.gui import display_cache_policy as module
from src.gui.display_cache_policy import CachePolicyBusy, DisplayCachePolicy, get_cache_policy


def _group(output, number, size=64, used=1):
    name = "display" if number == "fallback" else f"view_{number:016x}"
    root = output / name / "display_cache"
    root.mkdir(parents=True)
    (root / "values.npy").write_bytes(b"x" * size)
    marker = root.parent / ".used"
    marker.touch()
    os.utime(marker, ns=(used, used))
    return root


def _quiet_policy(output, cap, monkeypatch):
    policy = DisplayCachePolicy(output, cap)
    # Deterministic synchronous assertions; dedicated tests cover scheduling.
    monkeypatch.setattr(policy, "request_cleanup", lambda: None)
    return policy


def test_oldest_first_preserves_siblings_and_fallback_is_included(tmp_path, monkeypatch):
    output = tmp_path / "output"
    old = _group(output, 1, used=10)
    recent = _group(output, 2, used=30)
    fallback = _group(output, "fallback", used=20)
    sibling = old.parent / "scientific.csv"
    sibling.write_text("keep me", encoding="utf-8")
    unrelated = output / "view_000000000000000G" / "display_cache"
    unrelated.mkdir(parents=True)
    (unrelated / "keep.npy").write_bytes(b"not a known group")
    policy = _quiet_policy(output, 64, monkeypatch)
    result = policy.cleanup()
    assert result["total_bytes"] == 192
    assert result["removed_bytes"] == 128 and result["remaining_bytes"] == 64
    assert not old.exists() and not fallback.exists() and recent.exists()
    assert sibling.read_text(encoding="utf-8") == "keep me"
    assert unrelated.exists()
    assert (old.parent / ".used").exists()  # stable lock identity survives deletion


def test_reuse_and_lease_finish_make_old_group_recent(tmp_path, monkeypatch):
    output = tmp_path / "output"
    old = _group(output, 1, used=10)
    other = _group(output, 2, used=20)
    policy = _quiet_policy(output, 64, monkeypatch)
    lease = policy.acquire(old)
    assert (old.parent / ".used").stat().st_mtime_ns > 20
    os.utime(old.parent / ".used", ns=(1, 1))
    lease.touch()
    assert (old.parent / ".used").stat().st_mtime_ns > 20
    del lease
    gc.collect()
    result = policy.cleanup()
    assert old.exists() and not other.exists()
    assert result["remaining_bytes"] == 64


def test_legacy_group_uses_its_cache_mtime(tmp_path, monkeypatch):
    output = tmp_path / "output"
    old = _group(output, 1)
    (old.parent / ".used").unlink()
    os.utime(old, ns=(10, 10))
    recent = _group(output, 2, used=20)
    result = _quiet_policy(output, 64, monkeypatch).cleanup()
    assert not old.exists() and recent.exists()
    assert result["removed_groups"] == 1


def test_all_live_leases_pin_group_across_policy_instances(tmp_path, monkeypatch):
    output = tmp_path / "output"
    active = _group(output, 1)
    inactive = _group(output, 2)
    first = _quiet_policy(output, 0, monkeypatch)
    second = _quiet_policy(output, 0, monkeypatch)
    lease = first.acquire(active)
    retained_mapping = [lease]  # same object held by a view after its store closes
    another_tab = second.acquire(active)
    del lease
    gc.collect()
    result = second.cleanup()
    assert active.exists() and not inactive.exists()
    assert result["protected_bytes"] == 64 and result["remaining_bytes"] == 64
    retained_mapping.clear()
    gc.collect()
    assert second.cleanup()["protected_groups"] == 1
    del another_tab
    gc.collect()
    assert second.cleanup()["remaining_bytes"] == 0
    assert not active.exists()


@pytest.mark.parametrize("terminate", [False, True], ids=["release", "process-exit"])
def test_other_process_lock_protects_group_and_os_releases_it(tmp_path, monkeypatch, terminate):
    output = tmp_path / "output"
    root = _group(output, 1)
    script = """
import gc, sys
from src.gui.display_cache_policy import DisplayCachePolicy
p = DisplayCachePolicy(sys.argv[1], 1 << 30)
lease = p.acquire(sys.argv[2])
print('ready', flush=True)
sys.stdin.readline()
del lease
gc.collect()
p.wait_idle(5)
"""
    child = subprocess.Popen([sys.executable, "-B", "-c", script, str(output), str(root)],
                             cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        policy = _quiet_policy(output, 0, monkeypatch)
        result = policy.cleanup()
        assert result["protected_bytes"] == 64 and root.exists()
        if terminate:
            child.terminate()
            child.communicate(timeout=10)
        else:
            _, errors = child.communicate("release\n", timeout=10)
            assert child.returncode == 0, errors
        assert policy.cleanup()["remaining_bytes"] == 0
        assert not root.exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)


def test_partial_files_and_orphan_slabs_count_at_zero_cap(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1, size=10)
    (root / "f_record.json.deadbeef.tmp").write_bytes(b"x" * 13)
    session = root / "s0123456789abcdef"
    session.mkdir()
    (session / "g000.npy").write_bytes(b"x" * 99)
    result = _quiet_policy(output, 0, monkeypatch).cleanup()
    assert result["total_bytes"] == result["removed_bytes"] == 122
    assert result["remaining_bytes"] == 0 and not root.exists()


def test_deletion_failure_logs_and_continues_to_another_group(tmp_path, monkeypatch, caplog):
    output = tmp_path / "output"
    blocked = _group(output, 1, used=1)
    other = _group(output, 2, used=2)
    policy = _quiet_policy(output, 0, monkeypatch)
    original = policy._remove

    def remove(path):
        if path == blocked:
            raise PermissionError("a file is busy")
        return original(path)

    monkeypatch.setattr(policy, "_remove", remove)
    result = policy.cleanup()
    assert blocked.exists() and not other.exists()
    assert result["failed_groups"] == 1 and result["remaining_bytes"] == 64
    assert "Could not remove display cache" in caplog.text


@pytest.mark.parametrize("relative", ["../outside/display_cache", "nested/view_0000000000000001/display_cache",
                                      "view_0000000000000001/elsewhere", "view_ABCDEF0000000001/display_cache"])
def test_acquire_rejects_paths_outside_exact_allowed_layout(tmp_path, relative):
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        DisplayCachePolicy(output, 0).acquire(output / relative)
    assert not output.exists()


def test_nested_reparse_point_skips_entire_group_without_partial_deletion(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    innocent = root / "a.bin"
    innocent.write_bytes(b"keep")
    trap = root / "junction"
    trap.mkdir()
    target = trap / "external.bin"
    target.write_bytes(b"must remain")
    original = module._is_reparse

    def reparse(info):
        return info.st_ino == trap.lstat().st_ino or original(info)

    monkeypatch.setattr(module, "_is_reparse", reparse)
    result = _quiet_policy(output, 0, monkeypatch).cleanup()
    assert result["skipped_groups"] == 1 and result["removed_bytes"] == 0
    assert innocent.exists() and target.read_bytes() == b"must remain"


def test_real_directory_link_is_not_followed(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "data.csv"
    sentinel.write_text("scientific data", encoding="utf-8")
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        # Windows junction creation needs no Developer Mode/symlink privilege.
        # cmd prints in the console code page (cp932 on Japanese Windows), so
        # keep bytes and decode only a failure's message for the assertion.
        completed = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                                   capture_output=True)
        assert completed.returncode == 0, completed.stderr.decode("oem", "replace")
    try:
        result = _quiet_policy(output, 0, monkeypatch).cleanup()
        assert result["skipped_groups"] == 1 and root.exists()
        assert sentinel.read_text(encoding="utf-8") == "scientific data"
    finally:
        # Delete only this fixture's link itself, never traverse its target.
        if link.is_symlink():
            link.unlink()
        else:
            os.rmdir(link)


def test_deletion_race_blocks_only_target_group_and_retains_marker_identity(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = _quiet_policy(output, 0, monkeypatch)
    entered, finish = threading.Event(), threading.Event()
    original = policy._remove
    marker_identity = (root.parent / ".used").stat().st_ino

    def paused_remove(path):
        entered.set()
        assert finish.wait(5)
        return original(path)

    monkeypatch.setattr(policy, "_remove", paused_remove)
    worker = threading.Thread(target=policy.cleanup)
    worker.start()
    try:
        assert entered.wait(5)
        with pytest.raises(CachePolicyBusy):
            policy.acquire(root)
        other = output / "view_0000000000000002" / "display_cache"
        lease = policy.acquire(other)
        finish.set()
        worker.join(5)
        assert not worker.is_alive() and not root.exists()
        restored = policy.acquire(root)
        assert (root.parent / ".used").stat().st_ino == marker_identity
        del restored, lease
    finally:
        finish.set()
        worker.join(5)


def test_finish_touches_marker_before_releasing_os_lock(tmp_path, monkeypatch):
    root = _group(tmp_path / "output", 1)
    policy = _quiet_policy(tmp_path / "output", 0, monkeypatch)
    lease = policy.acquire(root)
    held_lock = lease._lock
    os.utime(root.parent / ".used", ns=(1, 1))
    original = module._FileLock.close
    observed = []

    def close(lock):
        if lock is held_lock and lock.fd >= 0:
            observed.append((root.parent / ".used").stat().st_mtime_ns > 1)
            with pytest.raises(CachePolicyBusy):
                module._FileLock(root.parent / ".used", group=True)
        original(lock)

    monkeypatch.setattr(module._FileLock, "close", close)
    del lease
    gc.collect()
    assert observed == [True]
    assert policy.cleanup()["remaining_bytes"] == 0


def test_existing_marker_acquire_does_not_wait_for_other_groups_coordinator(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = _quiet_policy(output, 0, monkeypatch)
    with policy._coordination_lock():
        lease = policy.acquire(root)
        assert root.exists()
    del lease
    assert policy.cleanup()["remaining_bytes"] == 0


def test_requests_are_nonblocking_and_coalesce(tmp_path, monkeypatch):
    policy = DisplayCachePolicy(tmp_path / "output", 0)
    entered, finish = threading.Event(), threading.Event()
    calls = []

    def cleanup():
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            assert finish.wait(5)
        return {}

    monkeypatch.setattr(policy, "cleanup", cleanup)
    policy.request_cleanup()
    try:
        assert entered.wait(5)
        for _ in range(50):
            policy.request_cleanup()
        assert not policy.wait_idle(0.01)
        finish.set()
        assert policy.wait_idle(5)
        assert len(calls) == 2
    finally:
        finish.set()
        policy.wait_idle(5)


def test_final_reference_requests_cleanup_and_shared_policy_updates_limit(tmp_path):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = get_cache_policy(output, 100)
    assert get_cache_policy(output, 100) is policy
    lease = policy.acquire(root)
    assert get_cache_policy(output, 0) is policy
    assert policy.wait_idle(5) and root.exists()
    del lease
    gc.collect()
    assert policy.wait_idle(5) and not root.exists()


def test_generated_paths_fit_product_length_contract(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = _quiet_policy(output, 0, monkeypatch)
    temporary = policy.acquire_temporary()
    lease = policy.acquire(root)
    policy.cleanup()
    boundary_root = PureWindowsPath("C:/" + "根" * 97)
    assert len(str(boundary_root).encode("utf-16-le")) // 2 == 100
    for path in output.rglob("*"):
        relative = "\\output\\" + str(path.relative_to(output))
        units = len(relative.encode("utf-16-le")) // 2
        assert units <= 120
        full_path = str(boundary_root) + relative
        assert len(full_path.encode("utf-16-le")) // 2 <= 220
    del lease, temporary


def test_temporary_fallback_rejects_reparse_output(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    policy = DisplayCachePolicy(output, 0)
    original = module._is_reparse
    inode = output.lstat().st_ino
    monkeypatch.setattr(module, "_is_reparse", lambda info: info.st_ino == inode or original(info))
    with pytest.raises(OSError, match="reparse"):
        policy.acquire_temporary()


def test_temporary_claim_bypasses_coordinator_and_still_pins_eligible_group(tmp_path, monkeypatch):
    output = tmp_path / "output"
    policy = _quiet_policy(output, 0, monkeypatch)
    with policy._coordination_lock():
        lease = policy.acquire_temporary()
    root = lease.cache_root
    assert root.parent.parent == output and root.name == "display_cache"
    assert module._GROUP_NAME.fullmatch(root.parent.name)
    (root / "unfinished.npy").write_bytes(b"x" * 73)
    assert policy.cleanup()["protected_bytes"] == 73
    del lease
    gc.collect()
    result = policy.cleanup()
    assert result["total_bytes"] == result["removed_bytes"] == 73
    assert not root.exists() and (root.parent / ".used").exists()


def test_temporary_group_never_reuses_an_existing_uuid_directory(tmp_path, monkeypatch):
    output = tmp_path / "output"
    original_uuid = uuid.UUID("1234567890abcdef" * 2)
    new_uuid = uuid.UUID("abcdef1234567890" * 2)
    original = _group(output, int(original_uuid.hex[:16], 16))
    sentinel = original / "values.npy"
    values = iter([original_uuid, new_uuid, new_uuid])  # collision, new group, usage byte
    monkeypatch.setattr(module.uuid, "uuid4", lambda: next(values))
    policy = _quiet_policy(output, 0, monkeypatch)
    lease = policy.acquire_temporary()
    assert lease.cache_root != original
    assert sentinel.read_bytes() == b"x" * 64
    del lease


def test_crashed_temporary_work_is_counted_and_evicted_at_next_cleanup(tmp_path, monkeypatch):
    output = tmp_path / "output"
    script = """
import sys
from src.gui.display_cache_policy import DisplayCachePolicy
p = DisplayCachePolicy(sys.argv[1], 1 << 30)
lease = p.acquire_temporary()
(lease.cache_root / 'incomplete.npy').write_bytes(b'x' * 79)
print(lease.cache_root, flush=True)
sys.stdin.readline()
"""
    child = subprocess.Popen([sys.executable, "-B", "-c", script, str(output)],
                             cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        root = Path(child.stdout.readline().strip())
        assert root.parent.parent == output and root.exists()
        policy = _quiet_policy(output, 0, monkeypatch)
        assert policy.cleanup()["protected_bytes"] == 79
        child.terminate()
        child.communicate(timeout=10)
        result = policy.cleanup()
        assert result["total_bytes"] == result["removed_bytes"] == 79
        assert result["remaining_bytes"] == 0 and not root.exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)


def test_within_the_limit_cleanup_takes_no_lock_that_could_redirect_an_opening_project(
        tmp_path, monkeypatch):
    output = tmp_path / "output"
    for number in (1, 2, 3):
        _group(output, number, used=number)
    policy = _quiet_policy(output, 1 << 20, monkeypatch)
    taken = []
    group_lock, coordination_lock = policy._group_lock, policy._coordination_lock
    monkeypatch.setattr(policy, "_group_lock",
                        lambda root, shared: taken.append(root) or group_lock(root, shared=shared))
    monkeypatch.setattr(policy, "_coordination_lock",
                        lambda: taken.append("coordination") or coordination_lock())
    result = policy.cleanup()
    assert taken == []
    assert result["total_bytes"] == result["remaining_bytes"] == 192
    assert result["protected_groups"] == result["removed_groups"] == 0


def test_failed_cleanup_thread_start_is_logged_and_the_next_request_retries(
        tmp_path, monkeypatch, caplog):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = DisplayCachePolicy(output, 0)
    original = threading.Thread.start
    failures = [RuntimeError("can't start new thread")]

    def start(thread):
        if thread.name == "display-cache-cleanup" and failures:
            raise failures.pop()
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    with caplog.at_level(logging.WARNING):
        policy.request_cleanup()   # never raises into a caller's finalizer
    assert policy._thread is None
    assert "Could not start display cache cleanup" in caplog.text
    assert root.exists()
    policy.request_cleanup()
    assert policy.wait_idle(5) and not root.exists()


def test_cleanup_that_met_another_process_runs_again_a_few_times(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    monkeypatch.setattr(module, "_BUSY_RETRY_DELAY_S", 0.05)
    policy = DisplayCachePolicy(output, 0)
    other = module._FileLock(output / ".dc_clean")   # another process is cleaning
    runs, finish_other = [], []
    original = policy.cleanup

    def cleanup():
        result = original()
        runs.append(result["busy"])
        if result["busy"] and finish_other:
            other.close()                            # the other cleanup ends
        return result

    monkeypatch.setattr(policy, "cleanup", cleanup)
    try:
        policy.request_cleanup()
        assert policy.wait_idle(5)
        assert runs == [True] * (1 + module._BUSY_RETRIES) and root.exists()
        runs.clear()
        finish_other.append(True)
        policy.request_cleanup()
        assert policy.wait_idle(5)
        assert runs == [True, False] and not root.exists()
    finally:
        other.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows read-only attribute")
def test_read_only_entries_inside_a_cache_are_removed_but_nothing_outside(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1, size=10)
    folder = root / "s0123456789abcdef"
    folder.mkdir()
    (folder / "g000.npy").write_bytes(b"x" * 20)
    outside = tmp_path / "outside.csv"
    outside.write_text("scientific data", encoding="utf-8")
    read_only = [folder / "g000.npy", folder, root / "values.npy", root, outside]
    for path in read_only:
        os.chmod(path, stat.S_IREAD)
        assert os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    try:
        result = _quiet_policy(output, 0, monkeypatch).cleanup()
        assert result["failed_groups"] == 0
        assert result["removed_bytes"] == 30 and not root.exists()
        assert outside.read_text(encoding="utf-8") == "scientific data"
        assert os.lstat(outside).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    finally:
        for path in read_only:
            if path.exists():
                os.chmod(path, stat.S_IWRITE)


def test_size_scan_builds_no_path_per_file(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1, size=3)
    for number in range(200):
        (root / f"f{number:024x}.json").write_bytes(b"y" * 5)
    policy = _quiet_policy(output, 1 << 30, monkeypatch)
    real, made = module.Path, []

    def counting(*parts):
        made.append(parts)
        return real(*parts)

    monkeypatch.setattr(module, "Path", counting)
    assert policy.cleanup()["total_bytes"] == 3 + 200 * 5
    # One per group and folder, never one per file (fewer objects for the
    # garbage collector, which stops the GUI thread too).
    assert len(made) < 10


def test_explicit_release_frees_the_group_while_objects_live_on(tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = _quiet_policy(output, 0, monkeypatch)
    lease = policy.acquire(root)
    retained = [lease]                     # e.g. a closed window's leftover array
    assert policy.cleanup()["protected_groups"] == 1
    lease.release()
    lease.release()                        # repeated calls do nothing
    assert lease.released and not module._LOCAL_ACTIVE.get(module._key(root))
    result = policy.cleanup()
    assert result["removed_groups"] == 1 and not root.exists()
    del lease
    retained.clear()
    gc.collect()                           # finalization after release is quiet


def test_momentarily_busy_claim_is_retried_before_temporary_storage(tmp_path, monkeypatch):
    """Another process's ownership probe locks the group's marker for a moment."""
    output = tmp_path / "output"
    root = _group(output, 1)
    policy = _quiet_policy(output, 0, monkeypatch)
    monkeypatch.setattr(module, "_CLAIM_RETRY_DELAY_S", 0.001)
    original, calls = policy._group_lock, []

    def momentarily_busy(path, *, shared):
        calls.append(shared)
        if len(calls) <= 2:
            raise CachePolicyBusy("another process is checking this group")
        return original(path, shared=shared)

    monkeypatch.setattr(policy, "_group_lock", momentarily_busy)
    lease = policy.acquire(root)
    assert calls == [True] * 3
    assert module._LOCAL_ACTIVE.get(module._key(root)) == 1
    lease.release()

    def deleting(path, *, shared):
        calls.append(shared)
        raise CachePolicyBusy("another process is deleting this group")

    calls.clear()
    monkeypatch.setattr(policy, "_group_lock", deleting)
    started = time.monotonic()
    with pytest.raises(CachePolicyBusy):
        policy.acquire(root)
    assert len(calls) == module._CLAIM_RETRIES + 1 >= 3
    assert time.monotonic() - started < 1.0          # never a long wait when opening


def test_exit_while_cleanup_holds_the_process_lock_neither_hangs_nor_keeps_locks(tmp_path):
    """A cleanup frozen at exit keeps its locks; finalization must not wait for them.

    The child's cleanup is held inside the process-wide guard while the
    interpreter exits, and a usage claim is released only in finalization
    (as a displayed result's arrays are). Before the fix the exit waited for
    the guard for good: the window gone, the process and its locks left.
    """
    output = tmp_path / "output"
    held = _group(output, 1, used=20)
    other = _group(output, 2, used=10)
    script = """
import gc, sys, threading, time
from src.gui import display_cache_policy as module
policy = module.DisplayCachePolicy(sys.argv[1], 0)
lease = policy.acquire(sys.argv[2])
# Like a displayed result's arrays: garbage in a reference cycle that only
# the interpreter's final collection frees, after daemon threads froze.
gc.disable()
cycle = [lease]
cycle.append(cycle)
del cycle, lease
inside = threading.Event()
original = module.DisplayCachePolicy._coordination_lock

def stalled(self):
    inside.set()
    time.sleep(60)                           # holds _LOCAL_GUARD meanwhile
    return original(self)

module.DisplayCachePolicy._coordination_lock = stalled
policy.request_cleanup()
assert inside.wait(20)
print('ready', flush=True)
sys.exit(0)
"""
    child = subprocess.Popen([sys.executable, "-B", "-c", script, str(output), str(held)],
                             cwd=Path(__file__).resolve().parents[1],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        started = time.monotonic()
        _, errors = child.communicate(timeout=30)
        assert child.returncode == 0, errors
        # The exit waits briefly for the cleanup (module._EXIT_WAIT_S), not for it to end.
        assert time.monotonic() - started < 20
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
    # Nothing of the child's is left locked: another process cleans up at once.
    policy = DisplayCachePolicy(output, 0)
    result = policy.cleanup()
    assert not result["busy"] and result["removed_groups"] == 2
    assert not held.exists() and not other.exists()


def test_cleanup_stops_at_exit_between_files_and_later_requests_start_nothing(
        tmp_path, monkeypatch):
    output = tmp_path / "output"
    root = _group(output, 1)
    for number in range(4):
        (root / f"part{number}.npy").write_bytes(b"y" * 8)
    policy = _quiet_policy(output, 0, monkeypatch)
    stopping = threading.Event()
    monkeypatch.setattr(module, "_STOPPING", stopping)
    original, deleted = module.unlink_checked, []

    def deleting(path):
        deleted.append(path)
        stopping.set()                       # the exit begins after this file
        return original(path)

    monkeypatch.setattr(module, "unlink_checked", deleting)
    result = policy.cleanup()
    assert result["stopped"] and len(deleted) == 1
    assert len([path for path in root.iterdir()]) == 4      # the rest waits for the next start
    requested = DisplayCachePolicy(output, 0)
    requested.request_cleanup()
    assert requested._thread is None
    stopping.clear()
    monkeypatch.setattr(module, "unlink_checked", original)
    assert requested.cleanup()["remaining_bytes"] == 0 and not root.exists()


def test_exit_hook_ends_a_waiting_cleanup_thread_at_once(tmp_path, monkeypatch):
    """A thread waiting to retry after another process's cleanup ends at the exit."""
    import weakref
    output = tmp_path / "output"
    _group(output, 1)
    monkeypatch.setattr(module, "_STOPPING", threading.Event())
    monkeypatch.setattr(module, "_EVERY_POLICY", weakref.WeakSet())
    monkeypatch.setattr(module, "_BUSY_RETRY_DELAY_S", 30.0)
    policy = DisplayCachePolicy(output, 0)
    runs = []

    def busy():
        runs.append(1)
        return {"busy": True}

    monkeypatch.setattr(policy, "cleanup", busy)
    policy.request_cleanup()
    deadline = time.monotonic() + 10
    while not runs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert runs
    started = time.monotonic()
    module._stop_cleanup_at_exit(timeout=5)
    assert time.monotonic() - started < 2
    assert policy._thread is None and len(runs) == 1
