"""Stage preprocessing outputs and recover interrupted replacements.

An OutputTransaction groups paths in one parent directory. Callers write to
temporary paths; existing outputs are backed up before the new files take
their final names. A journal records the phase for later recovery. Renames
happen separately, so other readers can observe an incomplete set during commit.

OutputTransactionGroup coordinates separate parent directories. Locks coordinate
participating writers only. Recovery depends on readable journals, available
backups, and successful file operations; conflicts may leave ``.recovered`` files.
File data and journals are flushed, while directory syncing is best effort.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil
import stat
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_WORKSPACE_PREFIX = ".shinari-output-transaction-"
_WORKSPACE_RE = re.compile(r"^\.shinari-output-transaction-([0-9a-f]{32})$")
_PARENT_LOCK_NAME = ".shinari-output-transactions.lock"
_TRANSACTION_LOCK_NAME = "transaction.lock"
_JOURNAL_NAME = "transaction.json"
_JOURNAL_TEMP_RE = re.compile(
    r"^(?:\." + re.escape(_JOURNAL_NAME)
    + r"\.[0-9a-f]{32}|\.j-[0-9a-f]{8})\.tmp$"
)
_NEW_DIR_NAME = "new"
_BACKUP_DIR_NAME = "backup"

# Conservative legacy Win32 path thresholds for failure diagnostics.
# Transaction paths include extra directories and can exceed these thresholds
# even when the final path is short enough. Registry opt-in alone does not
# establish long-path support in every application or output backend.
_WINDOWS_MAX_FILE_PATH = 259
_WINDOWS_MAX_DIRECTORY_PATH = 247
# Room for the files that a directory output writes into its staged path
# (``TiffFolderWriter`` writes ``Img000000.tif`` and so on).  File outputs do
# not need it.
_STAGED_CHILD_ALLOWANCE = len("\\Img000000.tif")
# OSError numbers that name a cause other than the path length.
_NON_LENGTH_ERRNOS = frozenset(
    code
    for code in (
        errno.ENOSPC,
        getattr(errno, "EDQUOT", None),
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
    )
    if code is not None
)
# Microsoft documents that NTFS keeps one file ID until the file is deleted.
# ReFS has persistent 128-bit IDs. On every other Windows file system (FAT,
# FAT32, exFAT, UDF, unknown) the ID can depend on where the entry is stored,
# so a rename into another folder can give the same file a new ID.
_STABLE_FILE_ID_FILESYSTEMS = frozenset({"NTFS", "REFS"})
# FAT keeps the modification time in 2 s steps and exFAT in 10 ms steps.
_ATTRIBUTE_MTIME_TOLERANCE_NS = 2_000_000_000


class OutputTransactionError(RuntimeError):
    """Base error for output setup, replacement, and recovery failures."""


class OutputTransactionRecoveryError(OutputTransactionError):
    """Raised when a journal or recovery path fails validation or inspection."""


class OutputTransactionConflictError(OutputTransactionError):
    """Another process changed an output path while the export was running."""


@dataclass(frozen=True)
class RecoveryResult:
    """One transaction found by :func:`recover_output_transactions`.

    ``action`` is ``"rolled_back"``, ``"cleaned_committed"``,
    ``"discarded_unstarted"``, or ``"skipped_active"``. These describe the recovery
    branch; conflicts and deferred workspace cleanup are reported in the log.
    """

    transaction_id: str
    action: str


def _path_key(path: Path) -> str:
    text = os.path.abspath(os.fspath(path))
    if os.name == "nt":
        # Path.resolve() can return the extended-length form of a folder to one
        # writer and the plain form to another. Both name the same folder.
        if text[:8].upper() == "\\\\?\\UNC\\":
            text = "\\\\" + text[8:]
        elif text.startswith("\\\\?\\"):
            text = text[4:]
    return os.path.normcase(text)


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _is_reparse_point(st: os.stat_result) -> bool:
    attributes = int(getattr(st, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return bool(attributes & reparse_flag)


def _identity(path: Path) -> dict[str, Any]:
    """Read filesystem identity metadata; reject links and reparse points."""

    try:
        st = path.lstat()
    except FileNotFoundError as exc:
        raise OutputTransactionError(f"Output path disappeared: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
        raise OutputTransactionError(
            f"Symbolic links and reparse points are not valid outputs: {path}"
        )
    if stat.S_ISREG(st.st_mode):
        kind = "file"
    elif stat.S_ISDIR(st.st_mode):
        kind = "directory"
    else:
        raise OutputTransactionError(
            f"Only regular files and directories can be transaction outputs: {path}"
        )
    return {
        "kind": kind,
        "device": int(st.st_dev),
        "inode": int(st.st_ino),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def _filesystem_name(directory: Path) -> str | None:
    """File system name of the Windows volume that holds ``directory``.

    Return None outside Windows or when the volume cannot be queried.
    """

    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        # A private instance: argtypes set on the shared ctypes.windll object
        # would change every other caller in the process.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_volume_path = kernel32.GetVolumePathNameW
        get_volume_path.argtypes = (
            wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
        )
        get_volume_path.restype = wintypes.BOOL
        get_volume_information = kernel32.GetVolumeInformationW
        get_volume_information.argtypes = (
            wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD,
        )
        get_volume_information.restype = wintypes.BOOL
        root = ctypes.create_unicode_buffer(32768)
        if not get_volume_path(os.fspath(directory), root, len(root)):
            return None
        name = ctypes.create_unicode_buffer(261)
        if not get_volume_information(
            root.value, None, 0, None, None, None, name, len(name)
        ):
            return None
        return name.value or None
    except (OSError, AttributeError, ValueError, TypeError):
        return None


def _file_ids_are_stable(directory: Path) -> bool:
    """Report whether file IDs on ``directory``'s volume survive a rename.

    Unknown answers count as unstable: trusting a changing ID reports a
    finished export as failed, while not trusting a stable one only makes the
    identity check rely on size and modification time.
    """

    if os.name != "nt":
        return True
    name = _filesystem_name(directory)
    stable = name is not None and name.upper() in _STABLE_FILE_ID_FILESYSTEMS
    if not stable:
        logger.info(
            "Output identity uses size and time on this volume "
            "(file system: %s): %s",
            name or "unknown",
            directory,
        )
    return stable


def _identity_matches(
    path: Path,
    expected: dict[str, Any] | None,
    *,
    stable_ids: bool,
    check_time: bool = True,
) -> bool:
    """Report whether ``path`` is still the recorded entry, without reading contents.

    With ``stable_ids`` the device and file ID decide. Otherwise the kind, the
    size of a file, and (with ``check_time``) the modification time within
    the FAT time step decide; a directory size is file-system bookkeeping and
    changes with its contents.
    """

    if expected is None or not _lexists(path):
        return False
    try:
        actual = _identity(path)
    except OutputTransactionError:
        return False
    if actual["kind"] != expected.get("kind"):
        return False
    expected_inode = int(expected.get("inode", 0))
    actual_inode = int(actual.get("inode", 0))
    if stable_ids and expected_inode and actual_inode:
        return (
            int(actual["device"]) == int(expected.get("device", -1))
            and actual_inode == expected_inode
        )
    # The file ID is no evidence on this volume: compare values that a rename
    # does not change.
    if actual["kind"] == "file" and int(actual["size"]) != int(
        expected.get("size", -1)
    ):
        return False
    if not check_time:
        return True
    expected_mtime = int(expected.get("mtime_ns", -(1 << 62)))
    return (
        abs(int(actual["mtime_ns"]) - expected_mtime)
        <= _ATTRIBUTE_MTIME_TOLERANCE_NS
    )


def _fsync_file(path: Path) -> None:
    # Open read/write for Windows CRT flush compatibility.
    flags = os.O_RDWR | int(getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(path: Path) -> None:
    """Best-effort directory sync (opening directories is unsupported on Windows)."""

    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        try:
            os.fsync(fd)
        except OSError:
            pass
    finally:
        os.close(fd)


def _fsync_output(path: Path) -> None:
    info = _identity(path)
    if info["kind"] == "file":
        _fsync_file(path)
        return
    for root, directories, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in files:
            child = root_path / name
            child_info = _identity(child)
            if child_info["kind"] != "file":
                raise OutputTransactionError(
                    f"Unexpected non-file inside staged output directory: {child}"
                )
            _fsync_file(child)
        for name in directories:
            _identity(root_path / name)
        _fsync_directory(root_path)


class _FileLock:
    """Coordinate writers via a lock file: one byte on Windows, flock on POSIX."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: Any | None = None

    def acquire(self, *, blocking: bool, timeout: float = 30.0) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size == 0:
                try:
                    os.write(fd, b"\0")
                    os.fsync(fd)
                except PermissionError:
                    # Another writer created the byte and already holds its
                    # lock. Wait for that lock below instead of failing.
                    pass
            file_obj = os.fdopen(fd, "r+b", buffering=0)
        except BaseException:
            os.close(fd)
            raise
        self._file = file_obj

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                self._lock_once()
                return True
            except OSError:
                if not blocking or time.monotonic() >= deadline:
                    self.release(unlock=False)
                    if blocking:
                        raise OutputTransactionError(
                            f"Timed out waiting for output transaction lock: {self.path}"
                        )
                    return False
                time.sleep(0.05)

    def _lock_once(self) -> None:
        assert self._file is not None
        self._file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def release(self, *, unlock: bool = True) -> None:
        file_obj = self._file
        self._file = None
        if file_obj is None:
            return
        try:
            if unlock:
                file_obj.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(file_obj.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file_obj.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            file_obj.close()


@contextmanager
def _parent_guard(parent: Path) -> Iterator[None]:
    lock = _FileLock(parent / _PARENT_LOCK_NAME)
    lock.acquire(blocking=True)
    try:
        yield
    finally:
        lock.release()


def _write_journal(workspace: Path, data: dict[str, Any]) -> None:
    # A short journal temporary name limits extra path length on Windows.
    temporary = workspace / f".j-{uuid.uuid4().hex[:8]}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, workspace / _JOURNAL_NAME)
        _fsync_directory(workspace)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _load_journal(workspace: Path) -> dict[str, Any]:
    journal = workspace / _JOURNAL_NAME
    try:
        with journal.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise OutputTransactionRecoveryError(
            f"Cannot read output transaction journal: {journal}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise OutputTransactionRecoveryError(
            f"Output transaction journal is not an object: {journal}"
        )
    return value


def _validate_journal(
    parent: Path,
    workspace: Path,
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    match = _WORKSPACE_RE.fullmatch(workspace.name)
    if match is None:
        raise OutputTransactionRecoveryError(
            f"Invalid output transaction workspace name: {workspace}"
        )
    version = data.get("schema_version")
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise OutputTransactionRecoveryError(
            f"Unsupported output transaction journal version: {workspace}"
        )
    transaction_id = data.get("transaction_id")
    if transaction_id != match.group(1):
        raise OutputTransactionRecoveryError(
            f"Output transaction ID does not match its workspace: {workspace}"
        )
    if _path_key(Path(str(data.get("parent", "")))) != _path_key(parent):
        raise OutputTransactionRecoveryError(
            f"Output transaction journal names a different parent: {workspace}"
        )
    phase = data.get("phase")
    if phase not in {"writing", "backing_up", "promoting", "committed"}:
        raise OutputTransactionRecoveryError(
            f"Output transaction journal has an invalid phase: {workspace}"
        )
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise OutputTransactionRecoveryError(
            f"Output transaction journal has no outputs: {workspace}"
        )
    seen_names: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise OutputTransactionRecoveryError(
                f"Invalid output transaction entry {index}: {workspace}"
            )
        final_name = entry.get("final_name")
        stage_name = entry.get("stage_name")
        backup_name = entry.get("backup_name")
        expected_stage = f"{_NEW_DIR_NAME}/{index:04d}-{final_name}"
        expected_backup = f"{_BACKUP_DIR_NAME}/{index:04d}-{final_name}"
        if (
            not isinstance(final_name, str)
            or not final_name
            or Path(final_name).name != final_name
            or final_name in seen_names
            or stage_name != expected_stage
            or backup_name != expected_backup
        ):
            raise OutputTransactionRecoveryError(
                f"Unsafe output transaction entry {index}: {workspace}"
            )
        seen_names.add(final_name)
        had_original = entry.get("had_original")
        if not isinstance(had_original, bool):
            raise OutputTransactionRecoveryError(
                f"Invalid original-output flag in entry {index}: {workspace}"
            )
        if had_original and not isinstance(entry.get("original_identity"), dict):
            raise OutputTransactionRecoveryError(
                f"Missing original identity in entry {index}: {workspace}"
            )
        if not had_original and entry.get("original_identity") is not None:
            raise OutputTransactionRecoveryError(
                f"Unexpected original identity in entry {index}: {workspace}"
            )
        for identity_key in ("original_identity", "staged_identity"):
            identity = entry.get(identity_key)
            if identity is None:
                continue
            if (
                not isinstance(identity, dict)
                or identity.get("kind") not in ("file", "directory")
                or any(type(identity.get(key)) is not int
                       for key in ("device", "inode", "size", "mtime_ns"))
            ):
                raise OutputTransactionRecoveryError(
                    f"Invalid output identity in entry {index}: {workspace}"
                )
        staged_identity = entry.get("staged_identity")
        if phase != "writing" and not isinstance(staged_identity, dict):
            raise OutputTransactionRecoveryError(
                f"Missing staged identity in entry {index}: {workspace}"
            )
    return entries


def _clear_readonly(path: Path) -> None:
    """Try to make an output writable for cleanup, including read-only backups."""

    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass


def _force_remove_tree(path: Path) -> None:
    def _clear_and_retry(function: Any, target: Any, exc: BaseException) -> None:
        del exc
        _clear_readonly(Path(target))
        function(target)

    shutil.rmtree(path, onexc=_clear_and_retry)


def _remove_owned_path(
    path: Path, expected: dict[str, Any], *, stable_ids: bool
) -> None:
    if not _identity_matches(path, expected, stable_ids=stable_ids):
        raise OutputTransactionRecoveryError(
            f"Refusing to remove a path not owned by this transaction: {path}"
        )
    if expected.get("kind") == "directory":
        _force_remove_tree(path)
    else:
        _clear_readonly(path)
        path.unlink()


def _rename_without_overwrite(source: Path, destination: Path) -> None:
    if _lexists(destination):
        raise FileExistsError(f"Output appeared during transaction: {destination}")
    if os.name == "nt" or source.is_dir():
        # On Windows os.rename fails when destination exists.  Directory rename
        # on POSIX is protected from cooperating writers by the parent lock.
        os.rename(source, destination)
        return
    # A hard link gives regular files no-overwrite publication on POSIX too.
    os.link(source, destination)
    source.unlink()


def _is_plain_directory(path: Path) -> bool:
    """Report whether ``path`` is a directory, not a link or reparse point."""

    try:
        return _identity(path)["kind"] == "directory"
    except OutputTransactionError:
        return False


def _cleanup_workspace(workspace: Path) -> None:
    match = _WORKSPACE_RE.fullmatch(workspace.name)
    if match is None or workspace.parent == workspace:
        raise OutputTransactionRecoveryError(
            f"Refusing to remove an invalid transaction workspace: {workspace}"
        )
    if _lexists(workspace):
        workspace_info = _identity(workspace)
        if workspace_info["kind"] != "directory":
            raise OutputTransactionRecoveryError(
                f"Transaction workspace is not a real directory: {workspace}"
            )
        _force_remove_tree(workspace)


def _quarantine_path(parent: Path, final_name: str) -> Path:
    base = f"{final_name}.recovered"
    candidate = parent / base
    index = 1
    while _lexists(candidate):
        index += 1
        candidate = parent / f"{base}-{index}"
    return candidate


def _rollback_entries(
    parent: Path,
    workspace: Path,
    entries: Sequence[dict[str, Any]],
    *,
    stable_ids: bool,
) -> None:
    """Attempt restoration entry by entry, retaining conflicting backups separately.

    When identity checks reject the backup or final path, move the backup to a
    visible ``.recovered`` name and continue. Logged conflicts may leave originals
    unrestored; an unhandled file-operation error can stop the remaining work.
    ``stable_ids`` selects how :func:`_identity_matches` compares entries.
    """

    conflicts: list[str] = []

    def _preserve(backup: Path, final_name: str, reason: str) -> None:
        quarantine = _quarantine_path(parent, final_name)
        os.rename(backup, quarantine)
        conflicts.append(
            f"{parent / final_name}: {reason}; the previous output was "
            f"preserved as {quarantine.name}"
        )

    for entry in reversed(entries):
        final = parent / str(entry["final_name"])
        stage = workspace / str(entry["stage_name"])
        backup = workspace / str(entry["backup_name"])
        had_original = bool(entry["had_original"])
        original_identity = entry.get("original_identity")
        staged_identity = entry.get("staged_identity")

        if _lexists(backup):
            if not _identity_matches(
                backup, original_identity, stable_ids=stable_ids
            ):
                # Retain an unrecognized backup under a separate visible name.
                _preserve(backup, str(entry["final_name"]), "backup changed")
                continue
            if _lexists(final):
                # While the staged output is still in the workspace, this
                # transaction did not publish the final path.  Without this
                # check, a foreign file of the same size and time would count
                # as ours on volumes compared by size and time.
                if not _lexists(stage) and _identity_matches(
                    final, staged_identity, stable_ids=stable_ids
                ):
                    try:
                        _remove_owned_path(
                            final, staged_identity, stable_ids=stable_ids
                        )
                    except OSError as exc:
                        _preserve(
                            backup,
                            str(entry["final_name"]),
                            f"could not remove the staged output ({exc})",
                        )
                        continue
                else:
                    # A foreign file appeared at the final name.  Leave it.
                    _preserve(
                        backup,
                        str(entry["final_name"]),
                        "the final path was changed by another process",
                    )
                    continue
            os.rename(backup, final)
            continue

        if had_original:
            if _lexists(final) and _identity_matches(
                final, original_identity, stable_ids=stable_ids
            ):
                # Never moved, or already restored by an earlier recovery.
                continue
            conflicts.append(
                f"{final}: the original output and its backup are both "
                "unavailable"
            )
            continue

        if _lexists(final):
            if _lexists(stage):
                # No promotion happened for this entry; preserve a path created
                # by another process rather than claiming it as ours.
                continue
            if _identity_matches(final, staged_identity, stable_ids=stable_ids):
                try:
                    _remove_owned_path(
                        final, staged_identity, stable_ids=stable_ids
                    )
                except OSError as exc:
                    conflicts.append(f"{final}: {exc}")
            else:
                conflicts.append(
                    f"{final}: a foreign file was left in place"
                )

    _fsync_directory(parent)
    if conflicts:
        logger.warning(
            "Output rollback finished with conflicts: %s",
            "; ".join(conflicts),
        )


def _validate_orphan_workspace(workspace: Path) -> None:
    allowed = {
        _TRANSACTION_LOCK_NAME,
        _NEW_DIR_NAME,
        _BACKUP_DIR_NAME,
    }
    try:
        names = {entry.name for entry in workspace.iterdir()}
    except OSError as exc:
        raise OutputTransactionRecoveryError(
            f"Cannot inspect incomplete transaction workspace: {workspace}: {exc}"
        ) from exc
    unexpected = {
        name
        for name in names
        if name not in allowed and _JOURNAL_TEMP_RE.fullmatch(name) is None
    }
    if unexpected:
        raise OutputTransactionRecoveryError(
            f"Transaction workspace has no journal and contains unexpected files: {workspace}"
        )


def _recover_under_parent_lock(
    parent: Path, *, stable_ids: bool
) -> list[RecoveryResult]:
    results: list[RecoveryResult] = []
    for workspace in sorted(parent.iterdir(), key=lambda value: value.name):
        match = _WORKSPACE_RE.fullmatch(workspace.name)
        if match is None:
            continue
        try:
            workspace_info = _identity(workspace)
        except OutputTransactionError as exc:
            raise OutputTransactionRecoveryError(str(exc)) from exc
        if workspace_info["kind"] != "directory":
            raise OutputTransactionRecoveryError(
                f"Transaction workspace name is occupied by a non-directory: {workspace}"
            )

        transaction_lock = _FileLock(workspace / _TRANSACTION_LOCK_NAME)
        if not transaction_lock.acquire(blocking=False):
            results.append(RecoveryResult(match.group(1), "skipped_active"))
            continue

        cleanup = False
        action = ""
        try:
            journal = workspace / _JOURNAL_NAME
            if not journal.is_file():
                _validate_orphan_workspace(workspace)
                cleanup = True
                action = "discarded_unstarted"
            else:
                data = _load_journal(workspace)
                entries = _validate_journal(parent, workspace, data)
                if data["phase"] == "committed":
                    for entry in entries:
                        final = parent / str(entry["final_name"])
                        if not _identity_matches(
                            final,
                            entry.get("staged_identity"),
                            stable_ids=stable_ids,
                        ):
                            # A committed journal keeps the current final paths;
                            # later changes do not trigger restoration of backups.
                            logger.warning(
                                "Committed output was changed after "
                                "publication; discarding its private backup: "
                                "%s",
                                final,
                            )
                    cleanup = True
                    action = "cleaned_committed"
                elif data["phase"] == "writing":
                    cleanup = True
                    action = "discarded_unstarted"
                else:
                    _rollback_entries(
                        parent, workspace, entries, stable_ids=stable_ids
                    )
                    cleanup = True
                    action = "rolled_back"
        finally:
            transaction_lock.release()
        if cleanup:
            try:
                _cleanup_workspace(workspace)
            except OSError as exc:
                # Retry leftover workspace cleanup on a later recovery call.
                logger.warning(
                    "Transaction workspace cleanup deferred: %s: %s",
                    workspace,
                    exc,
                )
            results.append(RecoveryResult(match.group(1), action))
    return results


def recover_output_transactions(parent: Path) -> list[RecoveryResult]:
    """Recover interrupted output transactions found directly under ``parent``.

    Discard uncommitted staging, attempt rollback of interrupted replacements,
    and clean backups for journals marked committed. Transactions whose lock
    cannot be acquired are skipped. Conflicts may leave ``.recovered`` files;
    invalid journals or file-operation errors can prevent recovery.
    """

    parent = Path(parent)
    if not parent.exists():
        return []
    if not parent.is_dir():
        raise OutputTransactionError(f"Output parent is not a directory: {parent}")
    parent = parent.resolve(strict=True)
    stable_ids = _file_ids_are_stable(parent)
    with _parent_guard(parent):
        return _recover_under_parent_lock(parent, stable_ids=stable_ids)


def windows_long_paths_enabled() -> bool:
    """Read Windows' LongPathsEnabled flag; return True on other platforms.

    An unreadable setting returns False. This does not check application opt-in
    or long-path support in an output library.
    """

    if os.name != "nt":
        return True
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            value, _value_type = winreg.QueryValueEx(key, "LongPathsEnabled")
    except OSError:
        return False
    return value == 1


def _normalized_path_key(path: Path | str) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def staging_paths_exceed_windows_limit(
    final_paths: Iterable[Path], directory_outputs: Iterable[Path] = ()
) -> bool:
    """Estimate whether temporary output paths exceed legacy Windows thresholds.

    Count workspace and staged names, plus backups when outputs already exist.
    ``directory_outputs`` also reserve room for ``Img000000.tif``. Return False
    when the registry flag is enabled or outside Windows. This heuristic helps
    explain an existing failure; it does not establish that a path is writable.
    """

    if windows_long_paths_enabled():
        return False
    directories = {_normalized_path_key(path) for path in directory_outputs}
    workspace_name = f"{_WORKSPACE_PREFIX}{'0' * 32}"
    for index, final_path in enumerate(final_paths):
        final = Path(os.path.abspath(os.fspath(final_path)))
        workspace = final.parent / workspace_name
        entry = f"{index:04d}-{final.name}"
        staged = workspace / _NEW_DIR_NAME / entry
        backup = workspace / _BACKUP_DIR_NAME / entry
        child_allowance = (
            _STAGED_CHILD_ALLOWANCE
            if _normalized_path_key(final) in directories
            else 0
        )
        if (
            len(str(workspace / _BACKUP_DIR_NAME)) > _WINDOWS_MAX_DIRECTORY_PATH
            or len(str(staged)) + child_allowance > _WINDOWS_MAX_FILE_PATH
            or (_lexists(final) and len(str(backup)) > _WINDOWS_MAX_FILE_PATH)
        ):
            return True
    return False


def is_windows_path_length_failure(
    error: BaseException,
    final_paths: Iterable[Path],
    directory_outputs: Iterable[Path] = (),
) -> bool:
    """Classify a failed export using path length and its exception chain.

    Require an over-threshold staging estimate and an OSError or RuntimeError
    in the chain. Reject capacity/permission errnos in ``_NON_LENGTH_ERRNOS``,
    and do not count NotImplementedError or RecursionError as RuntimeError
    candidates. A wrapped exception can still qualify through its cause or
    context. This is a diagnostic heuristic, not proof that path length caused
    the failure.
    """

    seen: set[int] = set()
    current: BaseException | None = error
    path_kind = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OutputTransactionConflictError):
            # The cause is known: another process changed an output path.
            return False
        if isinstance(current, OSError):
            if current.errno in _NON_LENGTH_ERRNOS:
                return False
            path_kind = True
        elif isinstance(current, RuntimeError) and not isinstance(
            current, (NotImplementedError, RecursionError)
        ):
            path_kind = True
        current = current.__cause__ or current.__context__
    if not path_kind:
        return False
    return staging_paths_exceed_windows_limit(final_paths, directory_outputs)


class OutputTransaction:
    """Stage and replace files/directories sharing one parent, with a recovery journal.

    Write complete outputs to :meth:`staged_path`, then call :meth:`commit`.
    Context exit calls :meth:`abort` for an unfinalized transaction, including on
    exceptions. After process termination, the next constructor in that parent
    or :func:`recover_output_transactions` attempts recovery from the journal.
    """

    def __init__(self, final_paths: Iterable[Path]) -> None:
        finals = [Path(path) for path in final_paths]
        if not finals:
            raise OutputTransactionError("An output transaction needs at least one path")

        raw_parents = [path.parent.resolve(strict=False) for path in finals]
        parent_key = _path_key(raw_parents[0])
        if any(_path_key(value) != parent_key for value in raw_parents[1:]):
            formatted = ", ".join(str(path) for path in finals)
            raise OutputTransactionError(
                "All outputs in one transaction must have the same parent directory: "
                + formatted
            )
        parent = raw_parents[0]
        parent.mkdir(parents=True, exist_ok=True)
        parent = parent.resolve(strict=True)
        # Ask once per transaction: an external drive letter can name another
        # medium later, so the answer is not cached.
        self._stable_ids = _file_ids_are_stable(parent)
        normalized = [parent / path.name for path in finals]

        seen: set[str] = set()
        for final in normalized:
            key = _path_key(final)
            if key in seen:
                raise OutputTransactionError(f"Duplicate final output path: {final}")
            seen.add(key)
            if final.name == _PARENT_LOCK_NAME or final.name.startswith(_WORKSPACE_PREFIX):
                raise OutputTransactionError(
                    f"Output name is reserved for transaction recovery: {final}"
                )

        self.parent = parent
        self.final_paths = tuple(normalized)
        self.transaction_id = uuid.uuid4().hex
        self.workspace = parent / f"{_WORKSPACE_PREFIX}{self.transaction_id}"
        self._transaction_lock: _FileLock | None = None
        self._closed = False
        self._committed = False
        self._data: dict[str, Any] = {}
        self._stage_by_final: dict[str, Path] = {}

        with _parent_guard(parent):
            _recover_under_parent_lock(parent, stable_ids=self._stable_ids)
            self.workspace.mkdir()
            (self.workspace / _NEW_DIR_NAME).mkdir()
            (self.workspace / _BACKUP_DIR_NAME).mkdir()
            transaction_lock = _FileLock(self.workspace / _TRANSACTION_LOCK_NAME)
            transaction_lock.acquire(blocking=True)
            self._transaction_lock = transaction_lock
            try:
                entries: list[dict[str, Any]] = []
                for index, final in enumerate(self.final_paths):
                    if _lexists(final):
                        original_identity = _identity(final)
                        had_original = True
                    else:
                        original_identity = None
                        had_original = False
                    stage_name = f"{_NEW_DIR_NAME}/{index:04d}-{final.name}"
                    backup_name = f"{_BACKUP_DIR_NAME}/{index:04d}-{final.name}"
                    entries.append(
                        {
                            "final_name": final.name,
                            "stage_name": stage_name,
                            "backup_name": backup_name,
                            "had_original": had_original,
                            "original_identity": original_identity,
                            "staged_identity": None,
                        }
                    )
                    self._stage_by_final[_path_key(final)] = self.workspace / stage_name
                self._data = {
                    "schema_version": _SCHEMA_VERSION,
                    "transaction_id": self.transaction_id,
                    "parent": str(parent),
                    "phase": "writing",
                    "entries": entries,
                }
                _write_journal(self.workspace, self._data)
            except BaseException:
                transaction_lock.release()
                self._transaction_lock = None
                _cleanup_workspace(self.workspace)
                self._closed = True
                raise

    @property
    def is_committed(self) -> bool:
        return self._committed

    def staged_path(self, final_path: Path) -> Path:
        """Return the private path where ``final_path`` must be fully written."""

        final = self.parent / Path(final_path).name
        try:
            return self._stage_by_final[_path_key(final)]
        except KeyError as exc:
            raise OutputTransactionError(
                f"Path is not part of this output transaction: {final_path}"
            ) from exc

    def _set_phase(self, phase: str) -> None:
        self._data["phase"] = phase
        _write_journal(self.workspace, self._data)

    def _verify_originals_unchanged(self) -> None:
        for entry in self._data["entries"]:
            final = self.parent / str(entry["final_name"])
            if entry["had_original"]:
                if not _identity_matches(
                    final,
                    entry["original_identity"],
                    stable_ids=self._stable_ids,
                ):
                    raise OutputTransactionConflictError(
                        f"Existing output changed while the replacement was built: {final}"
                    )
            elif _lexists(final):
                raise OutputTransactionConflictError(
                    f"Output appeared while the replacement was built: {final}"
                )

    def _prepare_staged_outputs(self) -> None:
        for entry in self._data["entries"]:
            stage = self.workspace / str(entry["stage_name"])
            if not _lexists(stage):
                raise OutputTransactionError(
                    f"A staged output is missing and the transaction cannot commit: {stage}"
                )
            _fsync_output(stage)
            entry["staged_identity"] = _identity(stage)

    def _release_lock(self) -> None:
        if self._transaction_lock is not None:
            self._transaction_lock.release()
            self._transaction_lock = None

    def commit(self) -> None:
        """Publish and finalize staged outputs, attempting rollback if publication fails."""

        self.publish_pending()
        self.finalize()

    def publish_pending(self) -> None:
        """Publish while retaining originals until :meth:`finalize`.

        An unfinalized context attempts rollback on exit. The journal is already
        marked committed, so recovery after process termination keeps these new
        outputs. Separate parent directories are recovered independently.
        """

        if self._closed:
            if self._committed:
                return
            raise OutputTransactionError("Output transaction is already closed")
        if self._committed:
            return
        try:
            self._prepare_staged_outputs()
            with _parent_guard(self.parent):
                self._verify_originals_unchanged()
                self._set_phase("backing_up")
                for entry in self._data["entries"]:
                    if not entry["had_original"]:
                        continue
                    final = self.parent / str(entry["final_name"])
                    backup = self.workspace / str(entry["backup_name"])
                    os.replace(final, backup)
                _fsync_directory(self.parent)

                self._set_phase("promoting")
                for entry in self._data["entries"]:
                    stage = self.workspace / str(entry["stage_name"])
                    final = self.parent / str(entry["final_name"])
                    try:
                        _rename_without_overwrite(stage, final)
                    except FileExistsError as exc:
                        raise OutputTransactionConflictError(
                            f"Output appeared during publication: {final}"
                        ) from exc
                _fsync_directory(self.parent)
                for entry in self._data["entries"]:
                    final = self.parent / str(entry["final_name"])
                    # The rename above just succeeded under the parent lock and
                    # does not overwrite, so only a replacement right after it
                    # remains to detect.  The time is not compared: a FAT-type
                    # volume can round it when the entry moves.
                    if not _identity_matches(
                        final,
                        entry["staged_identity"],
                        stable_ids=self._stable_ids,
                        check_time=False,
                    ):
                        raise OutputTransactionConflictError(
                            f"Published output identity verification failed: {final}"
                        )
                self._set_phase("committed")
                self._committed = True
        except BaseException as original:
            if not self._committed:
                try:
                    self.abort()
                except Exception as recovery_error:
                    if hasattr(original, "add_note"):
                        original.add_note(
                            "Automatic output rollback also failed: "
                            f"{type(recovery_error).__name__}: {recovery_error}"
                        )
            raise

    def finalize(self) -> None:
        """Accept a pending publication and release its retained originals."""

        if self._closed and self._committed:
            return
        if self._closed or not self._committed:
            raise OutputTransactionError("No pending publication to finalize")
        self._closed = True
        deferred: Exception | None = None
        try:
            # The transaction lock is still held, so recovery by another writer
            # skips this workspace while the retained originals are deleted.
            # Other writers do not wait on the parent lock for that deletion.
            # An unexpected workspace layout is left to _cleanup_workspace.
            backup = self.workspace / _BACKUP_DIR_NAME
            if _is_plain_directory(self.workspace) and _is_plain_directory(backup):
                _force_remove_tree(backup)
            # Recovery lists the workspaces under the parent lock. Removing this
            # one under the same lock keeps it from vanishing during that scan.
            parent_lock = _FileLock(self.parent / _PARENT_LOCK_NAME)
            try:
                parent_lock.acquire(blocking=True)
            except OutputTransactionError as lock_error:
                deferred = lock_error
            else:
                try:
                    self._release_lock()
                    _cleanup_workspace(self.workspace)
                finally:
                    parent_lock.release()
        except OSError as cleanup_error:
            deferred = cleanup_error
        finally:
            self._release_lock()
        if deferred is not None:
            # The committed journal directs later recovery to keep new outputs
            # and retry backup cleanup.
            logger.warning(
                "Committed workspace cleanup deferred: %s: %s",
                self.workspace, deferred,
            )

    def abort(self) -> None:
        """Discard staging or attempt to restore outputs, then clean the workspace."""

        if self._closed:
            return
        with _parent_guard(self.parent):
            phase = self._data.get("phase", "writing")
            if phase == "committed":
                # publish_pending retains backups for rollback until finalize.
                self._set_phase("promoting")
                self._committed = False
                phase = "promoting"
            if phase in {"backing_up", "promoting"}:
                _rollback_entries(
                    self.parent,
                    self.workspace,
                    self._data["entries"],
                    stable_ids=self._stable_ids,
                )
            self._closed = True
            self._release_lock()
            _cleanup_workspace(self.workspace)

    def __enter__(self) -> OutputTransaction:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        if not self._closed:
            try:
                self.abort()
            except Exception as cleanup_error:
                if exc is not None and hasattr(exc, "add_note"):
                    exc.add_note(
                        "Output transaction cleanup failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
                elif exc is None:
                    raise
        return False


class OutputTransactionGroup:
    """Coordinate output transactions across parent directories.

    Retain backups until all publications succeed; failures trigger rollback
    attempts. A forced exit can leave parents in different phases. Recovery
    handles each parent separately, with the limits of OutputTransaction.
    """

    def __init__(self, final_paths: Iterable[Path]) -> None:
        grouped: dict[str, list[Path]] = {}
        for path in final_paths:
            final = Path(path)
            grouped.setdefault(_path_key(final.parent.resolve()), []).append(final)
        if not grouped:
            raise OutputTransactionError("An output group needs at least one path")
        self._transactions: list[OutputTransaction] = []
        self._by_final: dict[str, OutputTransaction] = {}
        try:
            for paths in grouped.values():
                transaction = OutputTransaction(paths)
                self._transactions.append(transaction)
                for path in paths:
                    self._by_final[_path_key(path.resolve())] = transaction
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def staged_path(self, final_path: Path) -> Path:
        final = Path(final_path)
        return self._by_final[_path_key(final.resolve())].staged_path(final)

    def commit(self) -> None:
        try:
            for transaction in self._transactions:
                transaction.publish_pending()
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise
        for transaction in self._transactions:
            transaction.finalize()

    def __enter__(self) -> OutputTransactionGroup:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        first_error: Exception | None = None
        for transaction in reversed(self._transactions):
            try:
                transaction.__exit__(exc_type, exc, traceback)
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            if exc is None:
                raise first_error
            exc.add_note(f"Output group rollback failed: {first_error}")
        return False


__all__ = [
    "OutputTransaction",
    "OutputTransactionGroup",
    "OutputTransactionConflictError",
    "OutputTransactionError",
    "OutputTransactionRecoveryError",
    "RecoveryResult",
    "recover_output_transactions",
]
