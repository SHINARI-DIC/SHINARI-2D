"""Bound reusable display copies without touching scientific result files.

Only ``view_<16 lowercase hex>/display_cache`` and ``display/display_cache``
directly below the configured output directory are eligible. A small, permanent
``.used`` file outside each cache subtree is both its last-use marker and its
cross-process usage lock. It must not be removed: replacing a locked file could
leave another process holding a lock on the old inode.

Keep one UsageLease referenced by the store and every live mapping. Dropping the
last reference, including array views and queued writes, makes a group eligible
for eviction; :meth:`UsageLease.release` gives the claim up explicitly (a closed
window). Views of such a group that this process still holds (say in a pending
event) keep it from being deleted here; the last of them requests cleanup again.
Cleanup runs only when requested at application/preparation/close boundaries;
this module has no Qt or per-frame hooks.

A group that this process has open is never evicted as a whole. When it alone
exceeds the limit, cleanup asks the open stores of that group to delete what no
frame uses: copies left by earlier sessions first, then this session's series
of older settings (see ``display_cache_store.trim_open_group``).

At interpreter exit, cleanup stops at its next file or group (an ``atexit``
hook, before daemon threads are frozen): a frozen thread would keep the locks
it holds, and a claim released later in finalization takes none of them.
"""
from __future__ import annotations

import atexit
import errno
import logging
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
import uuid
import weakref

if os.name == "nt":
    import msvcrt
else:
    import fcntl


logger = logging.getLogger(__name__)
_GROUP_NAME = re.compile(r"view_[0-9a-f]{16}\Z")
_LOCK_SPAN = (1 << 31) - 1
_LOCAL_GUARD = threading.RLock()
_LOCAL_ACTIVE: dict[str, int] = {}
# Usage-lock bytes held by this process per group; any other locked byte
# belongs to another process (Windows byte-range locks).
_LOCAL_BYTES: dict[str, set[int]] = {}
# Open stores of this process per cache directory, for in-group trimming.
_LOCAL_STORES: dict[str, weakref.WeakSet] = {}
_POLICIES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_POLICIES_GUARD = threading.Lock()
# Every policy of this process, shared or not, for the exit hook. A running
# cleanup thread keeps its policy alive. Its own lock: get_cache_policy
# creates policies while holding _POLICIES_GUARD.
_EVERY_POLICY: weakref.WeakSet = weakref.WeakSet()
_EVERY_POLICY_GUARD = threading.Lock()
# Another process held the output-wide cleanup lock: run again after this
# delay, at most this many times (a new request runs at once).
_BUSY_RETRY_DELAY_S = 2.0
_BUSY_RETRIES = 3
# A claim that met another process's momentary lock (its ownership probe or
# a short delete decision) is tried again this often before the caller falls
# back to temporary storage: at most about 60 ms, so opening never stalls.
_CLAIM_RETRIES = 3
_CLAIM_RETRY_DELAY_S = 0.02
# Set at interpreter exit: no cleanup starts any more and a running one stops
# at its next file or group. The exit waits at most this long for it.
_STOPPING = threading.Event()
_EXIT_WAIT_S = 2.0


class CachePolicyBusy(OSError):
    """A nonblocking usage claim failed; use a nonpersistent work directory."""


class _CleanupStopped(Exception):
    """The interpreter is exiting; what is left waits for the next start."""


def check_cleanup_stop() -> None:
    """Called between files and groups of a cleanup (also the store's trimming)."""
    if _STOPPING.is_set():
        raise _CleanupStopped()


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _is_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _plain_path(path: Path, *, missing_ok: bool = False) -> None:
    """Reject a link/reparse point anywhere in an existing path's ancestry."""
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if missing_ok:
                continue
            raise
        if _is_reparse(info):
            raise OSError(f"Display cache path contains a link or reparse point: {part}")
    if _key(path.resolve(strict=False)) != _key(path):
        raise OSError(f"Display cache path resolves outside its lexical location: {path}")


def plain_path(path: Path | str) -> None:
    """Public form of the ancestry check, for the store's trimming."""
    _plain_path(Path(path))


def _has_local_views(root: Path) -> bool:
    """Whether this process still has a view of a file of this group."""
    from src.gui import display_cache_store
    return display_cache_store.has_live_views_under(root)


def _clear_readonly(path, info: os.stat_result) -> bool:
    """Clear Windows' read-only attribute of a checked plain file or folder.

    Folders copied or synchronized by other tools can carry it; deletion then
    fails with a permission error. Only callers inside a checked cache subtree
    use this, and never on a link or reparse point.
    """
    readonly = getattr(stat, "FILE_ATTRIBUTE_READONLY", 0x1)
    if _is_reparse(info) or not getattr(info, "st_file_attributes", 0) & readonly:
        return False
    if os.chmod in os.supports_follow_symlinks:
        os.chmod(path, stat.S_IWRITE, follow_symlinks=False)
    else:
        os.chmod(path, stat.S_IWRITE)
    return True


def unlink_checked(path) -> int:
    """Delete one regular file of a checked cache folder; return its size."""
    info = os.lstat(path)
    if _is_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise OSError(f"Display cache file changed while removing: {path}")
    try:
        os.unlink(path)
    except PermissionError:
        if not _clear_readonly(path, info):
            raise
        os.unlink(path)
    return info.st_size


def rmdir_checked(path) -> None:
    """Remove one empty checked cache folder, clearing a read-only attribute."""
    try:
        os.rmdir(path)
    except PermissionError:
        info = os.lstat(path)
        if not stat.S_ISDIR(info.st_mode) or not _clear_readonly(path, info):
            raise
        os.rmdir(path)


class _FileLock:
    """Nonblocking locks; Windows usage locks each claim a different byte.

    The cleanup lock covers every possible usage byte. POSIX flock provides
    shared locks directly and, unlike process-scoped record locks, closing one
    descriptor does not release another live lease's lock.
    """

    def __init__(self, path: Path, *, shared: bool = False, group: bool = False):
        _plain_path(path, missing_ok=True)
        self.path = path
        self.fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0)
                          | getattr(os, "O_NOFOLLOW", 0), 0o600)
        self.start = 1 + uuid.uuid4().int % (_LOCK_SPAN - 1) if shared else (1 if group else 0)
        self.length = 1 if shared or not group else _LOCK_SPAN
        try:
            if os.name == "nt":
                os.lseek(self.fd, self.start, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, self.length)
            else:
                fcntl.flock(self.fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self.fd)
            self.fd = -1
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise CachePolicyBusy(f"Display cache lock is in use: {path}") from exc
            raise

    def close(self) -> None:
        fd, self.fd = self.fd, -1
        if fd < 0:
            return
        try:
            if os.name == "nt":
                os.lseek(fd, self.start, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, self.length)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class UsageLease:
    """Hold this object through the final mapping/view/persister reference.

    Closing a store does not release it: arrays which still reference a
    mapping from that store keep their group in use. :meth:`release` gives
    the claim up explicitly, for a closed window whose objects may outlive
    it. Values handed out stay valid even then: this process's cleanup
    leaves a group alone while it still has views of it, Windows cannot
    delete a mapped file, and on POSIX a deleted file stays mapped.
    """

    def __init__(self, policy: DisplayCachePolicy, cache_root: Path, lock: _FileLock):
        self.policy = policy
        self.cache_root = cache_root
        self._lock = lock
        self._key = _key(cache_root)
        with _LOCAL_GUARD:
            _LOCAL_ACTIVE[self._key] = _LOCAL_ACTIVE.get(self._key, 0) + 1
            _LOCAL_BYTES.setdefault(self._key, set()).add(lock.start)

    @property
    def released(self) -> bool:
        return getattr(self, "_lock", None) is None

    def touch(self) -> None:
        """Record reuse without scanning the cache or starting cleanup."""
        lock = getattr(self, "_lock", None)
        if lock is not None:
            self._touch(lock.path)

    def _touch(self, marker: Path) -> None:
        try:
            _plain_path(marker)
            os.utime(marker, None)
        except OSError:
            logger.warning("Could not update display cache last-use marker: %s", self.cache_root,
                           exc_info=True)

    def release(self) -> None:
        """Give up this claim now; later calls and finalization do nothing."""
        if sys.is_finalizing():
            self._release_at_exit()
            return
        with _LOCAL_GUARD:
            lock = getattr(self, "_lock", None)
            if lock is None:
                return
            self._lock = None
        try:
            # Touch while the OS lock is still held: cleanup may proceed as
            # soon as it is released, and must observe this last-use time.
            self._touch(lock.path)
        finally:
            with _LOCAL_GUARD:
                remaining = _LOCAL_ACTIVE.get(self._key, 1) - 1
                if remaining > 0:
                    _LOCAL_ACTIVE[self._key] = remaining
                else:
                    _LOCAL_ACTIVE.pop(self._key, None)
                held = _LOCAL_BYTES.get(self._key)
                if held is not None:
                    held.discard(lock.start)
                    if not held:
                        _LOCAL_BYTES.pop(self._key, None)
                lock.close()
        if not sys.is_finalizing():
            self.policy.request_cleanup()

    def _release_at_exit(self) -> None:
        """Interpreter finalization: touch the marker and drop the OS lock only.

        A daemon thread frozen there keeps every lock it held, so waiting for
        _LOCAL_GUARD could hang the exit for good (the window gone, the process
        and its locks left). Nothing runs afterwards: no bookkeeping, no cleanup.
        """
        lock, self._lock = getattr(self, "_lock", None), None
        if lock is None:
            return
        try:
            self._touch(lock.path)
        finally:
            lock.close()

    def __del__(self):
        try:
            self.release()
        except Exception:
            logger.warning("Could not release display cache usage: %s",
                           getattr(self, "cache_root", None), exc_info=True)


class DisplayCachePolicy:
    def __init__(self, output_root: Path | str, limit_bytes: int):
        self.output_root = Path(os.path.abspath(os.fspath(output_root)))
        self._limit_bytes = max(0, int(limit_bytes))
        self._state = threading.Condition()
        self._thread: threading.Thread | None = None
        self._pending = False
        self.last_result: dict = {}
        with _EVERY_POLICY_GUARD:
            _EVERY_POLICY.add(self)          # for the exit hook (held weakly)

    @property
    def limit_bytes(self) -> int:
        with self._state:
            return self._limit_bytes

    @limit_bytes.setter
    def limit_bytes(self, value: int) -> None:
        value = max(0, int(value))
        with self._state:
            changed = value != self._limit_bytes
            self._limit_bytes = value
        if changed:
            self.request_cleanup()

    def _cache_root(self, cache_root: Path | str) -> Path:
        root = Path(os.path.abspath(os.fspath(cache_root)))
        if (_key(root.parent.parent) != _key(self.output_root)
                or root.name != "display_cache"
                or not (root.parent.name == "display" or _GROUP_NAME.fullmatch(root.parent.name))):
            raise ValueError(f"Not an eligible display cache directory: {root}")
        _plain_path(root, missing_ok=True)
        return root

    def _coordination_lock(self) -> _FileLock:
        _plain_path(self.output_root, missing_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)
        return _FileLock(self.output_root / ".dc_lock")

    def register_store(self, store) -> None:
        """Remember an open store of this process for trimming its group.

        Held weakly; a closed store reports nothing to trim.
        """
        key = _key(store.cache_root)
        with _LOCAL_GUARD:
            _LOCAL_STORES.setdefault(key, weakref.WeakSet()).add(store)

    def acquire_temporary(self) -> UsageLease:
        """Claim a fresh, nonpersistent work group which cleanup can recover.

        Create the cache subtree only after its permanent usage lock is held.
        Before that point cleanup sees no cache; afterwards it sees an active
        group. A new unique group therefore needs no output coordination lock.
        Callers must disable persistent lookup/writes for the returned group.
        """
        _plain_path(self.output_root, missing_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)
        _plain_path(self.output_root)
        for _ in range(10):
            group = self.output_root / ("view_" + uuid.uuid4().hex[:16])
            try:
                group.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            with _LOCAL_GUARD:
                return self._claim(self._cache_root(group / "display_cache"))
        raise OSError("Could not allocate a unique display cache working group")

    def _group_lock(self, root: Path, *, shared: bool) -> _FileLock:
        marker = root.parent / ".used"
        _plain_path(marker, missing_ok=True)
        existed = marker.exists()
        fallback = None if existed else (root.stat().st_mtime_ns if root.exists() else time.time_ns())
        lock = _FileLock(marker, shared=shared, group=True)
        if not existed:
            # Lock-file creation must not make an unused legacy group newest.
            try:
                os.utime(marker, ns=(fallback, fallback))
            except Exception:
                lock.close()
                raise
        return lock

    def _claim(self, root: Path) -> UsageLease:
        lock = self._group_lock(root, shared=True)
        try:
            root.mkdir(exist_ok=True)
            lease = UsageLease(self, root, lock)
        except Exception:
            lock.close()
            raise
        lease.touch()
        return lease

    def acquire(self, cache_root: Path | str) -> UsageLease:
        """Claim a group before opening any cache files, waiting very little.

        Another process locks a group's marker for a moment while it checks
        who uses the group (see ``_used_only_here``), so a busy claim is
        tried again a few times (``_CLAIM_RETRIES``) before it fails. On
        CachePolicyBusy/OSError, callers may acquire_temporary() and disable
        persistent lookup/writes for that unrelated, uniquely named group.
        """
        root = self._cache_root(cache_root)
        retries = _CLAIM_RETRIES
        while True:
            try:
                return self._acquire_once(root)
            except CachePolicyBusy:
                if retries <= 0:
                    raise
                retries -= 1
            # Outside _LOCAL_GUARD: this process's cleanup is never held up.
            time.sleep(_CLAIM_RETRY_DELAY_S)

    def _acquire_once(self, root: Path) -> UsageLease:
        with _LOCAL_GUARD:
            # A permanent marker is never replaced by this policy. Its group
            # lock alone therefore closes the acquire/delete race. This fast
            # path avoids losing a warm cache just because another project's
            # short initial-claim mutex is occupied.
            marker = root.parent / ".used"
            _plain_path(marker, missing_ok=True)
            if marker.exists():
                return self._claim(root)
            with self._coordination_lock():
                root = self._cache_root(root)
                root.parent.mkdir(parents=True, exist_ok=True)
                return self._claim(root)

    def request_cleanup(self) -> None:
        """Coalesce requests into one background worker (plus one pending run).

        Never raises: if no thread can be started, the request stays pending
        and the next request tries again. Does nothing once the interpreter
        exits (the next start cleans up).
        """
        with self._state:
            if _STOPPING.is_set():
                return
            self._pending = True
            if self._thread is not None:
                self._state.notify_all()
                return
            thread = threading.Thread(target=self._run, name="display-cache-cleanup", daemon=True)
            self._thread = thread
            try:
                thread.start()
            except Exception:
                self._thread = None
                logger.warning("Could not start display cache cleanup", exc_info=True)

    def _run(self) -> None:
        busy_runs = 0
        while True:
            with self._state:
                if not self._pending and 0 < busy_runs <= _BUSY_RETRIES:
                    # Another process was cleaning the same output. Its
                    # cleanup saw this process's groups as in use, so run
                    # again shortly (a new request runs at once).
                    deadline = time.monotonic() + _BUSY_RETRY_DELAY_S
                    while not self._pending and not _STOPPING.is_set():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._state.wait(remaining)
                    self._pending = True
                if not self._pending or _STOPPING.is_set():
                    self._thread = None
                    self._state.notify_all()
                    return
                self._pending = False
            try:
                result = self.cleanup()
            except Exception:
                logger.warning("Display cache cleanup failed", exc_info=True)
                result = {}
            busy_runs = busy_runs + 1 if result.get("busy") else 0

    def wait_idle(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0, timeout)
        with self._state:
            while self._thread is not None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._state.wait(remaining)
        return True

    @staticmethod
    def _last_used(root: Path) -> int:
        marker = root.parent / ".used"
        _plain_path(marker, missing_ok=True)
        try:
            return marker.stat().st_mtime_ns
        except FileNotFoundError:
            return root.stat().st_mtime_ns

    def _scan_size(self, root: Path) -> int:
        """Total size of every file (incomplete ones too), without following links.

        Only sizes are summed: no list of the (possibly ~10,000) files is
        built, so the scan allocates little while the GUI runs.
        """
        self._cache_root(root)
        size = 0
        pending = [root]
        while pending:
            check_cleanup_stop()
            directory = pending.pop()
            _plain_path(directory)
            with os.scandir(directory) as entries:
                for entry in entries:
                    info = entry.stat(follow_symlinks=False)
                    if _is_reparse(info):
                        raise OSError(f"Display cache contains a link or reparse point: {entry.path}")
                    if stat.S_ISREG(info.st_mode):
                        size += info.st_size
                    elif stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    else:
                        raise OSError(f"Display cache contains a special file: {entry.path}")
        return size

    def _inventory(self, root: Path) -> tuple[int, list[Path], list[Path]]:
        """List all contents for deletion, including incomplete files, without following links."""
        self._cache_root(root)
        files, directories = [], []
        size = 0
        pending = [root]
        while pending:
            check_cleanup_stop()
            directory = pending.pop()
            _plain_path(directory)
            with os.scandir(directory) as entries:
                for entry in entries:
                    info = entry.stat(follow_symlinks=False)
                    if _is_reparse(info):
                        raise OSError(f"Display cache contains a link or reparse point: {entry.path}")
                    path = Path(entry.path)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode):
                        files.append(path)
                        size += info.st_size
                    else:
                        raise OSError(f"Display cache contains a special file: {path}")
            directories.append(directory)
        return size, files, directories

    def _remove(self, root: Path) -> int:
        """Delete a fully checked cache subtree while holding its exclusive lock."""
        size, files, directories = self._inventory(root)
        # Never use a recursive deletion API that might traverse a replacement
        # junction. Check ancestors once per directory, not once per frame's
        # record; the group lock excludes all cooperating writers throughout.
        by_directory: dict[Path, list[Path]] = {}
        for path in files:
            by_directory.setdefault(path.parent, []).append(path)
        for directory in reversed(directories):
            _plain_path(directory)
            for path in by_directory.get(directory, ()):
                # Stopping part way is safe: slabs go before the records
                # naming them, and a record without its slab is computed again.
                check_cleanup_stop()
                unlink_checked(path)
            _plain_path(directory)
            rmdir_checked(directory)
        return size

    def _used_only_here(self, root: Path) -> bool:
        """Whether no other process holds a usage lock of this group.

        Windows locks every byte this process does not hold, for a moment.
        Elsewhere (shared flock) the holders cannot be told apart, so this
        answers False and earlier sessions' copies are left alone.
        """
        if os.name != "nt":
            return False
        marker = root.parent / ".used"
        with _LOCAL_GUARD:
            own = sorted(_LOCAL_BYTES.get(_key(root), ()))
            try:
                _plain_path(marker)
                fd = os.open(marker, os.O_RDWR | getattr(os, "O_BINARY", 0))
            except OSError:
                return False
            locked = []
            try:
                start = 1
                for boundary in (*own, _LOCK_SPAN + 1):
                    if boundary > start:
                        os.lseek(fd, start, os.SEEK_SET)
                        try:
                            msvcrt.locking(fd, msvcrt.LK_NBLCK, boundary - start)
                        except OSError:
                            return False
                        locked.append((start, boundary - start))
                    start = boundary + 1
                return True
            finally:
                # Unlock before releasing the guard: a local claim must never
                # meet these probe locks.
                try:
                    for offset, length in locked:
                        os.lseek(fd, offset, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, length)
                finally:
                    os.close(fd)

    def _trim_open_groups(self, candidates: list, result: dict) -> None:
        """Trim each group this process has open that alone exceeds the limit."""
        limit = result["limit_bytes"]
        for item in candidates:
            _used, key, root, size = item
            if size <= limit:
                continue
            with _LOCAL_GUARD:
                active = _LOCAL_ACTIVE.get(key, 0)
                stores = [store for store in list(_LOCAL_STORES.get(key, ()))
                          if not store.closed]
            if not active:
                continue
            check_cleanup_stop()
            try:
                from src.gui import display_cache_store
                freed = display_cache_store.trim_open_group(
                    root, stores, size - limit, previous_sessions=self._used_only_here(root))
            except _CleanupStopped:
                raise
            except Exception:
                logger.warning("Could not trim an open display cache: %s", root, exc_info=True)
                continue
            freed = min(int(freed), size)
            if freed:
                item[3] = size - freed
                result["remaining_bytes"] -= freed
                result["removed_bytes"] += freed
                result["trimmed_bytes"] += freed

    def cleanup(self) -> dict:
        """Synchronously enforce the cap; return known sizes and retained groups.

        Active groups may exceed the cap. Unsafe/unreadable groups are skipped;
        their unknown sizes are not silently counted as a successful cap check.
        """
        result = dict(limit_bytes=self.limit_bytes, total_bytes=0, removed_bytes=0,
                      remaining_bytes=0, protected_bytes=0, removed_groups=0,
                      protected_groups=0, skipped_groups=0, failed_groups=0,
                      trimmed_bytes=0, busy=False, stopped=False)
        try:
            self._cleanup(result)
        except _CleanupStopped:
            result["stopped"] = True
        self.last_result = result
        return result

    def _cleanup(self, result: dict) -> None:
        try:
            _plain_path(self.output_root, missing_ok=True)
            if not self.output_root.exists():
                return
            # Separate from .dc_lock: scanning never holds the short acquire /
            # delete-decision mutex, so opening another project stays immediate.
            guard = _FileLock(self.output_root / ".dc_clean")
        except CachePolicyBusy:
            result["busy"] = True
            return
        except OSError:
            logger.warning("Could not inspect display cache output directory: %s", self.output_root,
                           exc_info=True)
            result["skipped_groups"] += 1
            return
        with guard:
            candidates = []
            for group in self.output_root.iterdir():
                check_cleanup_stop()
                if group.name != "display" and not _GROUP_NAME.fullmatch(group.name):
                    continue
                root = group / "display_cache"
                try:
                    self._cache_root(root)
                    if not root.exists():
                        continue
                    size = self._scan_size(root)
                    used = self._last_used(root)
                except OSError:
                    result["skipped_groups"] += 1
                    logger.warning("Skipping unsafe or unreadable display cache: %s", root, exc_info=True)
                    continue
                candidates.append([used, _key(root), root, size])
                result["total_bytes"] += size
            result["remaining_bytes"] = result["total_bytes"]
            self._trim_open_groups(candidates, result)
            while candidates:
                check_cleanup_stop()
                if result["remaining_bytes"] <= result["limit_bytes"]:
                    # Within the limit: take no group lock at all, so a group
                    # being opened meanwhile is never sent to temporary storage.
                    break
                candidates.sort(key=lambda item: (item[0], item[1]))
                used, _, root, size = candidates.pop(0)
                lock = None
                try:
                    with _LOCAL_GUARD, self._coordination_lock():
                        self._cache_root(root)
                        if _LOCAL_ACTIVE.get(_key(root), 0):
                            raise CachePolicyBusy("Display cache has live local mappings")
                        if _has_local_views(root):
                            # A closed window's values outlive its claim
                            # (for example in a pending event): deleting now
                            # would stop part way at a mapped file. The last
                            # of them requests cleanup again.
                            raise CachePolicyBusy("Display cache has live local views")
                        lock = self._group_lock(root, shared=False)
                    # New acquisition can only fail for this particular group
                    # while deletion runs; all other groups remain accessible.
                    current_use = self._last_used(root)
                    if current_use > used and candidates and current_use > candidates[0][0]:
                        candidates.append([current_use, _key(root), root, size])
                        continue
                    if result["remaining_bytes"] <= result["limit_bytes"]:
                        continue
                    removed = self._remove(root)
                    result["removed_bytes"] += removed
                    result["remaining_bytes"] -= size
                    result["removed_groups"] += 1
                except CachePolicyBusy:
                    result["protected_bytes"] += size
                    result["protected_groups"] += 1
                except OSError:
                    result["failed_groups"] += 1
                    logger.warning("Could not remove display cache: %s", root, exc_info=True)
                    # A failed unlink may already have removed other files.
                    try:
                        remaining = self._scan_size(root)
                        result["remaining_bytes"] += remaining - size
                        result["removed_bytes"] += max(0, size - remaining)
                    except OSError:
                        pass
                finally:
                    if lock is not None:
                        lock.close()


def get_cache_policy(output_root: Path | str, limit_bytes: int) -> DisplayCachePolicy:
    """Share one configurable policy per output directory within this process."""
    key = _key(Path(output_root))
    with _POLICIES_GUARD:
        policy = _POLICIES.get(key)
        if policy is None:
            policy = DisplayCachePolicy(output_root, limit_bytes)
            _POLICIES[key] = policy
        else:
            policy.limit_bytes = limit_bytes
        return policy


def _stop_cleanup_at_exit(timeout: float | None = None) -> None:
    """At interpreter exit, stop cleanup before daemon threads are frozen.

    A cleanup frozen part way would keep the output's cleanup lock and the
    locks of this process; a claim released later in finalization would
    wait for them for good. Cleanup checks the flag between files and
    groups, so it ends within one file operation; the exit waits at most
    ``timeout`` seconds in all. Requests after this do nothing.
    """
    _STOPPING.set()
    deadline = time.monotonic() + (_EXIT_WAIT_S if timeout is None else float(timeout))
    with _EVERY_POLICY_GUARD:
        policies = list(_EVERY_POLICY)
    for policy in policies:
        with policy._state:
            policy._state.notify_all()      # ends a retry wait at once
        policy.wait_idle(max(0.0, deadline - time.monotonic()))


atexit.register(_stop_cleanup_at_exit)
