"""
Load image sequences and save DIC results and projects.

ImageLoader reads videos, image folders, and multi-page TIFF files.
ResultExporter writes CSV statistics and NumPy field arrays. ProjectFile
saves settings, results, and an optional reference image in a .dicproj ZIP.
"""

from __future__ import annotations

import copy
import csv
import errno
import hashlib
import io as _io
import json
import logging
import math
import os
import re
import stat
import struct
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from src.i18n import tr

import cv2
import numpy as np

from .dic_engine import DICParameters, DICResult, INTENSITY_STAGE_NONE, to_native_float32
from .input_errors import ImagePageReadError, ImagingUserError
from .project_read_storage import (
    ProjectLoadCancelled, ProjectReadStorage, replace_with_posix_semantics,
)

try:
    import tifffile as _tifffile  # type: ignore
except ImportError:  # pragma: no cover
    _tifffile = None  # type: ignore

logger = logging.getLogger(__name__)


# Older projects may use "displacement" for strain derived from the
# displacement grid. Accept that exact alias without reinterpreting unknown
# strain-source values.
_PROJECT_STRAIN_SOURCES = frozenset({"grid", "icgn_affine"})
_PROJECT_STRAIN_SOURCE_ALIASES = {"displacement": "grid"}


def _normalized_project_preset(raw_preset: Any) -> Dict[str, Any]:
    """Return a top-level copy of a project preset; never raise.

    A preset that is not a mapping is returned as ``{}`` (ProjectData then
    reports ``preset_readable=False``), so that the results are still opened;
    the main window reads every setting key by key and names what it could
    not use.  Only the exact legacy alias ``displacement`` of
    ``strain_source`` is migrated; any other value is kept as stored, so the
    main window can name it instead of silently reinterpreting it.  A missing
    ``strain_source`` predates the setting and stays missing.
    """

    if not isinstance(raw_preset, dict):
        logger.warning(
            "Project analysis settings are not a mapping (%s); opening the "
            "results with substitute settings",
            type(raw_preset).__name__,
        )
        return {}
    preset = dict(raw_preset)
    source = preset.get("strain_source")
    if isinstance(source, str) and source not in _PROJECT_STRAIN_SOURCES:
        replacement = _PROJECT_STRAIN_SOURCE_ALIASES.get(source)
        if replacement is not None:
            preset["strain_source"] = replacement
            logger.warning(
                "Migrated legacy project strain_source=%r to %r",
                source,
                replacement,
            )
    return preset


ANALYSIS_INPUT_NATIVE = "native"
ANALYSIS_INPUT_LEGACY_UINT8 = "legacy_uint8"
HIGH_BIT_DTYPE_NAMES = ("uint16", "float32", "float64")


def is_acceptable_video_frame_count_shortfall(
    actual: int,
    expected: int,
) -> bool:
    """Return whether an estimated video count is short by one or more frames while at least one result exists."""

    actual_count = int(actual)
    expected_count = int(expected)
    return (
        actual_count > 0
        and expected_count - actual_count >= 1
    )


def video_frame_count_shortfall_warning(actual: int, expected: int) -> str:
    """Explain that a video ended before its advertised frame count.

    Container metadata is only an estimate for compressed video.  Callers use
    this warning only after the decoder reaches its natural end and the shared
    shortfall rule accepts the contiguous decoded prefix.
    """

    return tr(
        "動画から読み込めた解析画像は{actual}枚で、予定の{expected}枚より{missing}枚少なくなりました。\n"
        "読み込めた先頭からの連続範囲を結果として確定しました。動画ファイルが途中で終わっていないか、最終フレーム番号を確認してください。"
    ).format(actual=int(actual), expected=int(expected), missing=int(expected) - int(actual))


def _create_project_temp_path(out_path: Path) -> Path:
    """Create a unique sibling temp file for one atomic project save."""
    fd, temp_name = tempfile.mkstemp(
        prefix=".shinari-project-",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    os.close(fd)
    return Path(temp_name)


def _replace_project_file(source: Path, target: Path) -> None:
    """Move a completed project archive over ``target`` atomically.

    An open large project maps its stored arrays from the file (read-only,
    with delete sharing). Windows refuses ``os.replace`` onto that file with
    "access denied"; only then a POSIX-semantics rename is tried, which
    replaces the name at once while the open mappings keep reading the
    previous file until they are released. If that also fails, the original
    error is raised and both files are left as they were.
    """
    try:
        os.replace(source, target)
    except PermissionError as exc:
        if (getattr(exc, "winerror", None) != 5
                or not replace_with_posix_semantics(source, target)):
            raise


_AtomicFileWriter = Callable[[Path], None]


@dataclass(frozen=True)
class ExportDestinationSnapshot:
    """Exact state of one planned export destination at confirmation time."""

    path: Path
    exists: bool
    size: Optional[int] = None
    sha256: Optional[str] = None


class ExportDestinationChangedError(RuntimeError):
    """A destination no longer matches the state approved by the user."""


class ExportRecoveryRequiredError(RuntimeError):
    """Automatic rollback stopped while recoverable files remain protected."""

_EXPORT_LOCK_NAME = ".shinari-export.lock"
_EXPORT_JOURNAL_VERSION = 1
_EXPORT_JOURNAL_NAME_RE = re.compile(
    r"^\.shinari-export-journal-(?P<id>[0-9a-f]{32})\.json$"
)
_EXPORT_LOCKS_GUARD = threading.Lock()
_EXPORT_LOCKS: Dict[str, threading.Lock] = {}


def _create_export_work_path(
    out_path: Path,
    *,
    suffix: str,
    transaction_id: str,
) -> Path:
    """Create a unique sibling work file for an export transaction."""

    if re.fullmatch(r"[0-9a-f]{32}", transaction_id) is None:
        raise ValueError("invalid export transaction identity")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".shinari-export-{transaction_id}-",
        suffix=suffix,
        dir=str(out_path.parent),
    )
    os.close(fd)
    return Path(temp_name)


def _remove_export_work_file(path: Path) -> None:
    """Best-effort cleanup for a temporary export file."""

    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        logger.warning("Could not remove export work file: %s", path)


def _export_entry_exists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _is_regular_export_file(path: Path) -> bool:
    """Return whether an existing entry is a non-reparse regular file."""

    try:
        info = Path(path).lstat()
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode) or Path(path).is_symlink():
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    attributes = int(getattr(info, "st_file_attributes", 0))
    return not bool(reparse_flag and attributes & reparse_flag)


def _export_file_fingerprint(path: Path) -> tuple[int, str]:
    if not _is_regular_export_file(path):
        raise OSError(f"export work path is not a regular file: {path}")
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def snapshot_export_destinations(
    paths: Tuple[Path, ...],
) -> Tuple[ExportDestinationSnapshot, ...]:
    """Capture existence and content for every destination before confirmation."""

    snapshots: List[ExportDestinationSnapshot] = []
    seen: set[str] = set()
    for raw_path in paths:
        source = Path(raw_path)
        target = source.parent.resolve() / source.name
        identity = os.path.normcase(str(target))
        if identity in seen:
            raise ValueError(f"duplicate export destination: {target}")
        seen.add(identity)
        exists = _export_entry_exists(target)
        if not exists:
            snapshots.append(ExportDestinationSnapshot(target, False))
            continue
        if not _is_regular_export_file(target):
            raise ValueError(
                tr("書き出し先には通常ファイルだけを指定できます: {path}").format(
                    path=str(target)
                )
            )
        size, sha256 = _export_file_fingerprint(target)
        snapshots.append(ExportDestinationSnapshot(
            target,
            True,
            size=size,
            sha256=sha256,
        ))
    return tuple(snapshots)


# Match the finite wait of the Windows preprocessing lock; callers can retry.
_EXPORT_LOCK_TIMEOUT_SECONDS = 10.0


@contextmanager
def _bounded_export_process_lock(lock: threading.Lock) -> Iterator[None]:
    if not lock.acquire(timeout=_EXPORT_LOCK_TIMEOUT_SECONDS):
        raise TimeoutError(tr("保存先を別の処理が使用しています。その処理の終了後に書き出し直してください。"))
    try:
        yield
    finally:
        lock.release()


@contextmanager
def _export_directory_lock(directory: Path) -> Iterator[None]:
    """Serialize every SHINARI export transaction in one destination folder."""

    directory = Path(directory).resolve()
    key = os.path.normcase(str(directory))
    with _EXPORT_LOCKS_GUARD:
        process_lock = _EXPORT_LOCKS.setdefault(key, threading.Lock())
    with _bounded_export_process_lock(process_lock):
        lock_path = directory / _EXPORT_LOCK_NAME
        if _export_entry_exists(lock_path) and not _is_regular_export_file(lock_path):
            raise OSError(f"export lock path is not a regular file: {lock_path}")
        with lock_path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                deadline = time.monotonic() + _EXPORT_LOCK_TIMEOUT_SECONDS
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (
                            errno.EACCES,
                            errno.EAGAIN,
                            errno.EDEADLK,
                        ):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(tr("保存先を別の処理が使用しています。その処理の終了後に書き出し直してください。")) from exc
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - POSIX file locking
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_export_journal(path: Path, payload: Dict[str, Any]) -> None:
    transaction_id = str(payload.get("transaction_id", ""))
    temp_path = _create_export_work_path(
        path,
        suffix=".journal.tmp",
        transaction_id=transaction_id,
    )
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            _flush_and_sync(stream)
        # Retry only this closed temporary journal under the existing lock.
        # Never replay writers or retry target/backup generation changes.
        retry_delays = (0.05, 0.10, 0.20)
        for attempt in range(len(retry_delays) + 1):
            try:
                os.replace(temp_path, path)
                break
            except OSError as exc:
                if (os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33)
                        or attempt == len(retry_delays)):
                    raise
                logger.warning(
                    "Retrying export journal replacement: retry=%d/%d winerror=%s phase=%s",
                    attempt + 1, len(retry_delays), getattr(exc, "winerror", None),
                    payload.get("phase", "unknown"),
                )
                time.sleep(retry_delays[attempt])
    finally:
        _remove_export_work_file(temp_path)


def _validated_export_journal(path: Path, directory: Path) -> Dict[str, Any]:
    match = _EXPORT_JOURNAL_NAME_RE.fullmatch(path.name)
    if match is None or not _is_regular_export_file(path):
        raise ValueError(f"invalid export journal entry: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid export journal payload: {path}")
    if payload.get("version") != _EXPORT_JOURNAL_VERSION:
        raise ValueError(f"unsupported export journal version: {path}")
    if payload.get("transaction_id") != match.group("id"):
        raise ValueError(f"export journal identity mismatch: {path}")
    if payload.get("phase") not in ("prepared", "committed"):
        raise ValueError(f"invalid export journal phase: {path}")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"empty export journal: {path}")

    transaction_id = match.group("id")
    work_prefix = f".shinari-export-{transaction_id}-"
    directory_key = os.path.normcase(str(Path(directory).resolve()))
    target_keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid export journal record: {path}")
        target_text = entry.get("target")
        if not isinstance(target_text, str):
            raise ValueError(f"invalid export journal target: {path}")
        target = Path(target_text)
        if (
            not target.is_absolute()
            or os.path.normcase(str(target.parent.resolve())) != directory_key
        ):
            raise ValueError(f"export journal escapes destination folder: {path}")
        target_key = os.path.normcase(str(target))
        if target_key in target_keys:
            raise ValueError(f"duplicate export journal target: {path}")
        target_keys.add(target_key)
        if not isinstance(entry.get("originally_present"), bool):
            raise ValueError(f"invalid export journal state: {path}")
        if not isinstance(entry.get("writes_file"), bool):
            raise ValueError(f"invalid export journal operation: {path}")
        for field_name, suffix in (("staged", ".tmp"), ("backup", ".bak")):
            work_text = entry.get(field_name)
            if work_text is None:
                continue
            if not isinstance(work_text, str):
                raise ValueError(f"invalid export journal work path: {path}")
            work_path = Path(work_text)
            valid_suffixes = (suffix,)
            if field_name == "staged" and target.suffix:
                # Newer transactions preserve the destination extension after
                # the .tmp marker so codec-backed writers (notably OpenCV AVI)
                # can select the correct container.  Accept the legacy .tmp
                # form as well so an interrupted older export remains
                # recoverable after upgrading.
                valid_suffixes = (suffix, f"{suffix}{target.suffix}")
            if (
                not work_path.is_absolute()
                or os.path.normcase(str(work_path.parent.resolve()))
                != directory_key
                or not work_path.name.startswith(work_prefix)
                or not work_path.name.endswith(valid_suffixes)
            ):
                raise ValueError(f"unsafe export journal work path: {path}")
        if entry["writes_file"]:
            size = entry.get("staged_bytes")
            digest = entry.get("staged_sha256")
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size < 0
                or not isinstance(digest, str)
                or len(digest) != 64
            ):
                raise ValueError(f"invalid staged fingerprint: {path}")
        if entry["originally_present"]:
            size = entry.get("original_bytes")
            digest = entry.get("original_sha256")
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size < 0
                or not isinstance(digest, str)
                or len(digest) != 64
            ):
                raise ValueError(f"invalid original fingerprint: {path}")
    return payload


def _rollback_export_journal_entries(entries: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for entry in reversed(entries):
        target = Path(str(entry["target"]))
        backup_text = entry.get("backup")
        backup = Path(str(backup_text)) if backup_text else None
        try:
            if bool(entry["originally_present"]):
                if backup is not None and _export_entry_exists(backup):
                    if _export_entry_exists(target):
                        if not bool(entry["writes_file"]):
                            raise OSError(
                                f"unexpected export target appeared: {target}"
                            )
                        if not _is_regular_export_file(target):
                            raise OSError(
                                f"recovery target is not a regular file: {target}"
                            )
                        fingerprint = _export_file_fingerprint(target)
                        expected = (
                            int(entry["staged_bytes"]),
                            str(entry["staged_sha256"]),
                        )
                        if fingerprint != expected:
                            raise OSError(
                                f"export target changed outside transaction: {target}"
                            )
                        # Remove only content matching this transaction's
                        # staged file before restoring its backup.
                        target.unlink()
                    os.replace(backup, target)
                elif not _export_entry_exists(target):
                    raise OSError(
                        "original export and recovery backup are missing: "
                        f"{target}"
                    )
            elif _export_entry_exists(target):
                if not bool(entry["writes_file"]):
                    raise OSError(f"unexpected export target appeared: {target}")
                if not _is_regular_export_file(target):
                    raise OSError(f"unexpected non-file export target: {target}")
                fingerprint = _export_file_fingerprint(target)
                expected = (
                    int(entry["staged_bytes"]),
                    str(entry["staged_sha256"]),
                )
                if fingerprint != expected:
                    raise OSError(
                        f"export target changed outside transaction: {target}"
                    )
                target.unlink()
        except BaseException as rollback_error:
            errors.append(f"{target}: {rollback_error}")
    return errors


def _cleanup_export_journal_work(entries: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for entry in entries:
        for field_name in ("staged", "backup"):
            work_text = entry.get(field_name)
            if not work_text:
                continue
            work_path = Path(str(work_text))
            if not _export_entry_exists(work_path):
                continue
            if not _is_regular_export_file(work_path):
                errors.append(f"{work_path}: work path is not a regular file")
                continue
            try:
                work_path.unlink()
            except PermissionError:
                # Backups retain the original's read-only attribute.
                # Clear it on this work file and retry cleanup once.
                try:
                    os.chmod(work_path, stat.S_IWRITE)
                    work_path.unlink()
                except OSError as exc:
                    errors.append(f"{work_path}: {exc}")
            except OSError as exc:
                errors.append(f"{work_path}: {exc}")
    return errors


def _recover_export_journals(directory: Path) -> None:
    for journal_path in sorted(
        Path(directory).glob(".shinari-export-journal-*.json")
    ):
        try:
            payload = _validated_export_journal(journal_path, directory)
            entries = payload["entries"]
            errors: List[str] = []
            if payload["phase"] == "prepared":
                errors.extend(_rollback_export_journal_entries(entries))
                if errors:
                    # A backup may be the only remaining copy of the user's
                    # pre-export data.  Keep every work file and the journal so
                    # a later retry or manual recovery still has that copy.
                    raise OSError("; ".join(errors))
            cleanup_errors = _cleanup_export_journal_work(entries)
            if cleanup_errors:
                if payload["phase"] == "prepared":
                    raise OSError("; ".join(cleanup_errors))
                # The export is complete. Retain its cleanup record for
                # the next attempt and allow further exports to proceed.
                logger.warning(
                    "Committed export cleanup remains recoverable: %s",
                    "; ".join(cleanup_errors),
                )
                continue
            try:
                journal_path.unlink()
            except OSError as exc:
                if payload["phase"] == "prepared":
                    raise
                logger.warning(
                    "Committed export journal removal deferred: %s: %s",
                    journal_path,
                    exc,
                )
        except ExportRecoveryRequiredError:
            raise
        except Exception as exc:
            raise ExportRecoveryRequiredError(tr(
                "書き出し前の状態へ自動復元できませんでした。\n"
                "保存先の復旧用ファイルを残し、一時フォルダのshinari/shinari.logを添えて報告してください。"
            )) from exc


def _atomic_write_file_set(
    operations: List[Tuple[Path, Optional[_AtomicFileWriter]]],
    *,
    expected_existing_paths: Optional[Tuple[Path, ...]] = None,
    expected_destination_snapshots: Optional[
        Tuple[ExportDestinationSnapshot, ...]
    ] = None,
) -> None:
    """Commit one or more sibling-staged files as one recoverable set.

    Each writer receives a unique temporary path in the destination directory.
    A ``None`` writer means that the destination must be absent after a
    successful commit (used to remove a stale JSON sidecar). All writers finish
    before destinations are replaced in sequence. Existing files are kept as
    sibling backups until the set is committed. If replacement fails, rollback
    is attempted; failed recovery retains work files and raises
    ExportRecoveryRequiredError. The set is not replaced in one filesystem
    operation.

    Writers must close their file handles before returning. ResultExporter
    also flushes and syncs each staged file before replacement.
    """

    if not operations:
        return

    normalized: List[Tuple[Path, Optional[_AtomicFileWriter]]] = []
    seen: set[str] = set()
    for raw_target, writer in operations:
        raw_path = Path(raw_target)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        target = raw_path.parent.resolve() / raw_path.name
        identity = os.path.normcase(str(target))
        if identity in seen:
            raise ValueError(f"duplicate export destination: {target}")
        seen.add(identity)
        normalized.append((target, writer))

    if (
        expected_existing_paths is not None
        and expected_destination_snapshots is not None
    ):
        raise ValueError("export destinations have two expected-state sources")

    expected_existing: Optional[set[str]] = None
    if expected_existing_paths is not None:
        expected_existing = set()
        for raw_expected in expected_existing_paths:
            expected_path = Path(raw_expected)
            expected_target = (
                expected_path.parent.resolve() / expected_path.name
            )
            expected_existing.add(os.path.normcase(str(expected_target)))
        if not expected_existing <= seen:
            raise ValueError("expected export destination is outside the file set")

    expected_states: Optional[
        Dict[str, Tuple[bool, Optional[int], Optional[str]]]
    ] = None
    if expected_destination_snapshots is not None:
        expected_states = {}
        for snapshot in expected_destination_snapshots:
            expected_path = Path(snapshot.path)
            expected_target = (
                expected_path.parent.resolve() / expected_path.name
            )
            identity = os.path.normcase(str(expected_target))
            if identity in expected_states:
                raise ValueError(f"duplicate export destination: {expected_target}")
            if bool(snapshot.exists):
                size = snapshot.size
                sha256 = snapshot.sha256
                if (
                    not isinstance(size, int)
                    or size < 0
                    or not isinstance(sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
                ):
                    raise ValueError("invalid existing export destination snapshot")
                expected_states[identity] = (True, size, sha256)
            else:
                if snapshot.size is not None or snapshot.sha256 is not None:
                    raise ValueError("invalid absent export destination snapshot")
                expected_states[identity] = (False, None, None)
        if set(expected_states) != seen:
            raise ValueError("export destination snapshot does not cover the file set")

    parents = {os.path.normcase(str(target.parent)) for target, _ in normalized}
    if len(parents) != 1:
        raise ValueError(
            tr("複数ファイルの書き出し先は同じフォルダ内に指定してください。")
        )
    directory = normalized[0][0].parent

    with _export_directory_lock(directory):
        _recover_export_journals(directory)
        if expected_existing is not None:
            actual_existing = {
                os.path.normcase(str(target))
                for target, _writer in normalized
                if _export_entry_exists(target)
            }
            if actual_existing != expected_existing:
                raise ExportDestinationChangedError(tr(
                    "保存確認後に書き出し先の状態が変わりました。\n"
                    "既存ファイルを確認して、もう一度保存してください。"
                ))
        if expected_states is not None:
            for target, _writer in normalized:
                identity = os.path.normcase(str(target))
                expected = expected_states[identity]
                if expected[0]:
                    unchanged = (
                        _is_regular_export_file(target)
                        and _export_file_fingerprint(target)
                        == (int(expected[1]), str(expected[2]))
                    )
                else:
                    unchanged = not _export_entry_exists(target)
                if not unchanged:
                    raise ExportDestinationChangedError(tr(
                        "保存確認後に書き出し先の状態が変わりました。\n"
                        "既存ファイルを確認して、もう一度保存してください。"
                    ))
        for target, _writer in normalized:
            if _export_entry_exists(target) and not _is_regular_export_file(target):
                raise ValueError(
                    tr("書き出し先には通常ファイルだけを指定できます: {path}").format(
                        path=str(target)
                    )
                )

        # Snapshot every destination before invoking any writer. A writer may
        # spend minutes compressing one file, so discovering the next target
        # only after that would allow an externally synchronized file to be
        # mistaken for an approved pre-existing destination.
        initial_states: Dict[
            str, Tuple[bool, Optional[int], Optional[str]]
        ] = dict(expected_states or {})
        if expected_states is None:
            for target, _writer in normalized:
                identity = os.path.normcase(str(target))
                originally_present = _export_entry_exists(target)
                original_size: Optional[int] = None
                original_sha256: Optional[str] = None
                if originally_present:
                    original_size, original_sha256 = _export_file_fingerprint(target)
                initial_states[identity] = (
                    originally_present,
                    original_size,
                    original_sha256,
                )

        transaction_id = uuid.uuid4().hex
        journal_path = directory / (
            f".shinari-export-journal-{transaction_id}.json"
        )
        entries: List[Dict[str, Any]] = []
        journal_written = False
        replacement_started = False
        committed = False
        try:
            for target, writer in normalized:
                identity = os.path.normcase(str(target))
                (
                    originally_present,
                    original_size,
                    original_sha256,
                ) = initial_states[identity]
                entry: Dict[str, Any] = {
                    "target": str(target),
                    "staged": None,
                    "backup": None,
                    "originally_present": originally_present,
                    "writes_file": writer is not None,
                    "staged_bytes": None,
                    "staged_sha256": None,
                    "original_bytes": original_size,
                    "original_sha256": original_sha256,
                }
                entries.append(entry)
                if writer is not None:
                    staged_path = _create_export_work_path(
                        target,
                        # Keep the real extension last.  OpenCV chooses its
                        # output container from the trailing suffix and cannot
                        # open a plain ``*.tmp`` path for AVI output.
                        suffix=f".tmp{target.suffix}" if target.suffix else ".tmp",
                        transaction_id=transaction_id,
                    )
                    entry["staged"] = str(staged_path)
                    writer(staged_path)
                    staged_size, staged_sha256 = _export_file_fingerprint(
                        staged_path
                    )
                    entry["staged_bytes"] = staged_size
                    entry["staged_sha256"] = staged_sha256
                if originally_present:
                    backup_path = _create_export_work_path(
                        target,
                        suffix=".bak",
                        transaction_id=transaction_id,
                    )
                    entry["backup"] = str(backup_path)
                    backup_path.unlink()

            # Recheck the complete approved generation after every staged
            # writer finishes, but before changing even one destination.
            for entry in entries:
                target = Path(entry["target"])
                if bool(entry["originally_present"]):
                    expected = (
                        int(entry["original_bytes"]),
                        str(entry["original_sha256"]),
                    )
                    unchanged = (
                        _is_regular_export_file(target)
                        and _export_file_fingerprint(target) == expected
                    )
                else:
                    unchanged = not _export_entry_exists(target)
                if not unchanged:
                    raise ExportDestinationChangedError(tr(
                        "保存確認後に書き出し先の状態が変わりました。\n"
                        "既存ファイルを確認して、もう一度保存してください。"
                    ))

            journal = {
                "version": _EXPORT_JOURNAL_VERSION,
                "transaction_id": transaction_id,
                "phase": "prepared",
                "entries": entries,
            }
            _write_export_journal(journal_path, journal)
            journal_written = True

            for entry in entries:
                backup_text = entry["backup"]
                if backup_text is not None:
                    target = Path(entry["target"])
                    backup = Path(backup_text)
                    expected = (
                        int(entry["original_bytes"]),
                        str(entry["original_sha256"]),
                    )
                    if (
                        not _is_regular_export_file(target)
                        or _export_file_fingerprint(target) != expected
                    ):
                        raise OSError(
                            f"export destination changed before commit: {target}"
                        )
                    replacement_started = True
                    os.replace(target, backup)
                    if _export_file_fingerprint(backup) != expected:
                        raise OSError(
                            f"export destination changed during commit: {target}"
                        )

            for entry in entries:
                staged_text = entry["staged"]
                if staged_text is not None:
                    target = Path(entry["target"])
                    if _export_entry_exists(target):
                        raise OSError(
                            f"unexpected export destination appeared: {target}"
                        )
                    replacement_started = True
                    os.replace(Path(staged_text), target)

            for entry in entries:
                target = Path(entry["target"])
                staged_text = entry["staged"]
                if staged_text is None:
                    if _export_entry_exists(target):
                        raise OSError(
                            f"unexpected export destination appeared: {target}"
                        )
                    continue
                expected = (
                    int(entry["staged_bytes"]),
                    str(entry["staged_sha256"]),
                )
                if (
                    not _is_regular_export_file(target)
                    or _export_file_fingerprint(target) != expected
                ):
                    raise OSError(
                        f"export destination changed during commit: {target}"
                    )

            journal["phase"] = "committed"
            _write_export_journal(journal_path, journal)
            committed = True
        except BaseException as original_error:
            rollback_errors = (
                _rollback_export_journal_entries(entries)
                if replacement_started
                else []
            )
            if not rollback_errors:
                cleanup_errors = _cleanup_export_journal_work(entries)
                rollback_errors.extend(cleanup_errors)
            if journal_written and not rollback_errors:
                _remove_export_work_file(journal_path)
            if rollback_errors:
                details = "; ".join(rollback_errors)
                logger.error(
                    "Export rollback retained recovery files: %s",
                    details,
                )
                raise ExportRecoveryRequiredError(tr(
                    "保存先の状態が変わったため、書き出し前の状態へ自動復元できませんでした。\n"
                    "復旧用ファイルは保護されています。保存先を操作せず、ログを添えて報告してください。"
                )) from original_error
            raise
        finally:
            if committed:
                cleanup_errors = _cleanup_export_journal_work(entries)
                if cleanup_errors:
                    logger.warning(
                        "Committed export cleanup remains recoverable: %s",
                        "; ".join(cleanup_errors),
                    )
                else:
                    _remove_export_work_file(journal_path)
            elif not journal_written:
                _cleanup_export_journal_work(entries)


def atomic_write_file_set(
    operations: List[Tuple[Path, Optional[_AtomicFileWriter]]],
    *,
    expected_existing_paths: Optional[Tuple[Path, ...]] = None,
    expected_destination_snapshots: Optional[
        Tuple[ExportDestinationSnapshot, ...]
    ] = None,
) -> None:
    """Export a set of files with journaling and rollback support.

    GUI flows use this wrapper when they need progress-aware writers while
    retaining the same journal, rollback, and interrupted-run recovery used by
    CSV/NPZ exports.
    """

    _atomic_write_file_set(
        operations,
        expected_existing_paths=expected_existing_paths,
        expected_destination_snapshots=expected_destination_snapshots,
    )


def _flush_and_sync(stream: Any) -> None:
    """Flush a completed export stream to the operating system before swap."""

    stream.flush()
    os.fsync(stream.fileno())


def atomic_write_text(
    path: Union[str, Path],
    text: str,
    *,
    expected_destination_snapshots: Optional[Tuple[ExportDestinationSnapshot, ...]] = None,
) -> None:
    """Save UTF-8 settings through the same recoverable export boundary."""

    def write_staged(staged: Path) -> None:
        with staged.open("w", encoding="utf-8") as stream:
            stream.write(text)
            _flush_and_sync(stream)

    atomic_write_file_set(
        [(Path(path), write_staged)],
        expected_destination_snapshots=expected_destination_snapshots,
    )


def _natural_filename_key(path: Path) -> tuple:
    """Sort filenames with numeric groups compared as integers.

    Plain lexical sorting places ``frame10`` before ``frame2``.  Image
    sequences are routinely exported without zero padding, so numeric chunks
    must be compared as integers while still producing a total ordering for
    mixed names.
    """
    chunks = re.split(r"(\d+)", path.name.casefold())
    tagged = tuple(
        (1, int(chunk), len(chunk)) if chunk.isdecimal() else (0, chunk)
        for chunk in chunks
    )
    return tagged, path.name.casefold()


def _use_tifffile_streaming() -> bool:
    """Use tifffile when installed and enabled (the default).

    Set SHINARI_USE_TIFFFILE=0 to use OpenCV's page reader instead. Packed
    TIFF samples that OpenCV decodes, here or in an image folder, are then
    shifted back to their stored values.
    """
    import os
    if _tifffile is None:
        return False
    val = os.environ.get("SHINARI_USE_TIFFFILE", "1").strip()
    return val not in ("0", "false", "False", "FALSE", "no", "off")


def _opencv_opens_by_name(path) -> bool:
    """Return whether OpenCV's file-name readers can open ``path``.

    OpenCV hands the name to the narrow-character C runtime. On Windows that
    runtime reads it in the ANSI code page while Python supplies UTF-8, so a
    folder or file name with any character outside ASCII is reported as
    missing although the file exists. ASCII is identical in both encodings.
    """
    return os.fspath(path).isascii()


def _imread_any_path(path, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """Decode one image file, with ``cv2.imread`` results for every path.

    The bytes are read through Python's Unicode file API and decoded in
    memory, so names in any language work. As with ``cv2.imread``, a file
    that cannot be opened, is empty, or cannot be decoded gives None.
    """
    try:
        data = np.fromfile(os.fspath(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        # imdecode raises on an empty buffer where imread returns None.
        return None
    try:
        return cv2.imdecode(data, flags)
    except cv2.error as exc:
        if exc.code == cv2.Error.StsNoMem:
            raise MemoryError("image decoder could not allocate memory") from exc
        return None


def _tiff_directory_count(path) -> Optional[int]:
    """Count TIFF pages from the directory chain without decoding pixels.

    Handles classic TIFF and BigTIFF in either byte order. Returns None when
    the file cannot be opened or is not a TIFF. A chain that loops or runs
    past the end of the file ends the count at the last complete directory.
    """
    try:
        with open(path, "rb") as stream:
            header = stream.read(16)
            if header[:2] == b"II":
                order = "little"
            elif header[:2] == b"MM":
                order = "big"
            else:
                return None
            magic = int.from_bytes(header[2:4], order)
            if magic == 42 and len(header) >= 8:
                count_size, entry_size, offset_size = 2, 12, 4
                offset = int.from_bytes(header[4:8], order)
            elif (magic == 43 and len(header) == 16
                    and int.from_bytes(header[4:6], order) == 8):
                count_size, entry_size, offset_size = 8, 20, 8
                offset = int.from_bytes(header[8:16], order)
            else:
                return None
            pages = 0
            visited = set()
            while offset and offset not in visited:
                visited.add(offset)
                try:
                    stream.seek(offset)
                    raw = stream.read(count_size)
                    if len(raw) != count_size:
                        break
                    entries = int.from_bytes(raw, order)
                    stream.seek(offset + count_size + entries * entry_size)
                    raw = stream.read(offset_size)
                except (OSError, OverflowError, ValueError):
                    break
                if len(raw) != offset_size:
                    break
                pages += 1
                offset = int.from_bytes(raw, order)
            return pages
    except OSError:
        return None


def _page_count_any_path(path) -> int:
    """``cv2.imcount`` for a path OpenCV cannot open by name.

    TIFF pages come from the directory chain, so the stack is never decoded.
    Any other still image is one frame when it decodes and zero otherwise.
    """
    pages = _tiff_directory_count(path)
    if pages is not None:
        return pages
    return 0 if _imread_any_path(path) is None else 1


def _decode_page_any_path(path, page_idx: int) -> Tuple[bool, Any]:
    """``cv2.imreadmulti(path, page_idx, 1)`` for a path OpenCV cannot open by name.

    The file is memory-mapped instead of read whole, so decoding one page of
    a large stack touches only that page's bytes.
    """
    if page_idx < 0:
        return False, []
    try:
        data = np.memmap(os.fspath(path), dtype=np.uint8, mode="r")
    except (OSError, ValueError):
        # Missing or locked file; an empty file cannot be mapped.
        return False, []
    try:
        return cv2.imdecodemulti(
            data, cv2.IMREAD_UNCHANGED, range=(page_idx, page_idx + 1),
        )
    finally:
        # Drop the mapping now: Windows keeps a mapped file locked.
        del data


# A TIFF can store unsigned samples of 9 to 15 bits packed together, such as
# four 10-bit pixels in five bytes. OpenCV returns such a single-channel page
# multiplied by 2 ** (16 - bits) (64 for 10 bits, 16 for 12, 4 for 14) and
# cannot decode 9, 11, 13 or 15 bits. tifffile returns the stored values, as
# the image-processing window and multi-page TIFF input already do.
_TIFF_SUFFIXES = (".tif", ".tiff")
_PACKED_TIFF_BITS = range(9, 16)
# MinIsWhite and MinIsBlack only. The samples of a palette page are colour
# table indices, not intensities, so such a page is not read as packed and
# keeps the OpenCV decoder.
_PACKED_TIFF_PHOTOMETRIC = (0, 1)
# Bits per sample whose tifffile decoding failure was already logged as a
# warning; one per process is enough for a folder of many files.
_PACKED_FALLBACK_WARNED: set = set()


def _packed_tiff_page_bits(page) -> Optional[int]:
    """Return the bits per sample of a packed single-channel TIFF page, else None."""
    try:
        bits = int(page.bitspersample)
        unsigned = int(page.sampleformat) == 1
        single = int(page.samplesperpixel) == 1
        photometric = int(page.photometric)
        plane = len(tuple(page.shape)) == 2
    except Exception:
        return None
    if (unsigned and single and plane and photometric in _PACKED_TIFF_PHOTOMETRIC
            and bits in _PACKED_TIFF_BITS):
        return bits
    return None


def _packed_tiff_bits(path, page_idx: int = 0, tiff=None) -> Optional[int]:
    """Return the bits per sample when page ``page_idx`` of ``path`` is packed.

    Only the page's tags are read, from ``tiff`` (an open tifffile.TiffFile
    of ``path``) when one is given. Without tifffile, or for a page whose
    tags it cannot read, the result is None and the page keeps OpenCV's values.
    """
    if _tifffile is None or Path(path).suffix.lower() not in _TIFF_SUFFIXES:
        return None
    try:
        if tiff is not None:
            return _packed_tiff_page_bits(tiff.pages[int(page_idx)])
        with _tifffile.TiffFile(os.fspath(path)) as tf:
            return _packed_tiff_page_bits(tf.pages[int(page_idx)])
    except MemoryError:
        raise
    except Exception:
        return None


def _open_tiff_tags(path):
    """Open ``path`` with tifffile to read page tags, or return None."""
    if _tifffile is None or Path(path).suffix.lower() not in _TIFF_SUFFIXES:
        return None
    try:
        return _tifffile.TiffFile(os.fspath(path))
    except MemoryError:
        raise
    except Exception:
        return None


def _opencv_packed_values(image: Optional[np.ndarray], bits: int, source) -> Optional[np.ndarray]:
    """Return the stored values from OpenCV's decode of a packed TIFF page.

    OpenCV moves each sample into the top bits of a 16-bit value. Shift it
    back only when the low bits of every pixel are clear. Any other result
    comes from a decoder that behaves differently, so the stored values are
    unknown and reading stops instead of passing a scaled image on.
    """
    if image is None:
        return None
    shift = 16 - int(bits)
    if (image.dtype != np.uint16 or image.ndim != 2
            or np.any(image & np.uint16((1 << shift) - 1))):
        logger.error(
            "OpenCV did not return the %d-bit TIFF samples in the top bits: %s "
            "(dtype %s, shape %s)", int(bits), source, image.dtype, image.shape,
        )
        raise ImagingUserError(tr(
            "{bits} bitのTIFF画像を元の値で読めないため、読み込みを止めました。\n"
            "アプリを閉じて setup.bat を実行し、起動し直してください。"
        ).format(bits=int(bits)))
    return np.right_shift(image, np.uint16(shift))


def _needs_imagecodecs(exc: BaseException) -> bool:
    """Whether tifffile could not decode because imagecodecs is missing.

    The same test as the image-processing window's reader (stack_io).
    """
    message = str(exc)
    return "imagecodecs" in message or "packints_decode" in message


def _decode_packed_folder_file(path) -> Optional[np.ndarray]:
    """Decode one file of a folder whose first TIFF holds packed samples.

    A TIFF whose first page is packed is read with tifffile. Only that page is
    read, as OpenCV reads only the first page of a folder file. Other files
    keep the OpenCV decoder. When tifffile cannot decode the page (without
    imagecodecs) or is switched off, OpenCV's scaled values are shifted back.
    When imagecodecs is missing and OpenCV cannot decode the page either
    (9, 11, 13 or 15 bits), reading stops with the setup.bat guidance that
    the image-processing window gives.
    """
    if _tifffile is None or Path(path).suffix.lower() not in _TIFF_SUFFIXES:
        return _imread_any_path(path)
    bits = None
    decoder_missing = False
    try:
        with _tifffile.TiffFile(os.fspath(path)) as tf:
            page = tf.pages[0]
            bits = _packed_tiff_page_bits(page)
            if bits is not None and _use_tifffile_streaming():
                return np.ascontiguousarray(page.asarray(), dtype=np.uint16)
    except MemoryError:
        raise
    except Exception as exc:
        if bits is not None:
            decoder_missing = _needs_imagecodecs(exc)
            level = logging.DEBUG if bits in _PACKED_FALLBACK_WARNED else logging.WARNING
            _PACKED_FALLBACK_WARNED.add(bits)
            logger.log(
                level, "tifffile could not decode the %d-bit TIFF %s; using OpenCV: %s",
                bits, path, exc,
            )
    if bits is None:
        # Not a packed page, or tags tifffile cannot read: OpenCV as before.
        return _imread_any_path(path)
    image = _imread_any_path(path)
    if image is None and decoder_missing:
        # The cause is known, so name it instead of an unreadable file.
        logger.error(
            "Neither tifffile without imagecodecs nor OpenCV decodes the %d-bit TIFF %s",
            bits, path,
        )
        raise ImagingUserError(tr(
            "画像の展開に必要な部品がありません。\n"
            "アプリを閉じて setup.bat を実行し、起動し直してください。"
        ))
    return _opencv_packed_values(image, bits, path)


# ============================================================
# Image loading
# ============================================================

class AnalysisFrameDtypeError(ValueError):
    """A selected frame has a different pixel type from the first frame."""

    def __init__(self, index: int, expected_dtype: str, found_dtype: str):
        self.index = index
        self.expected_dtype = expected_dtype
        self.found_dtype = found_dtype
        super().__init__(
            f"frame {index} has dtype {found_dtype}; expected {expected_dtype}"
        )


def _intensity_channels(image: np.ndarray) -> np.ndarray:
    """Exclude opacity from intensity statistics and replacement."""
    if image.ndim == 3 and image.shape[-1] == 4:
        return image[..., :3]
    return image


def native_analysis_array(decoded: np.ndarray, *, region=None) -> np.ndarray:
    """Keep original intensities, rounding only the supported wider types."""
    if decoded.dtype in (np.uint16, np.float64):
        return (to_native_float32(decoded) if region is None
                else to_native_float32(decoded, region=region))
    return decoded


def legacy_uint8_from_decoded(
    decoded: np.ndarray, lower: float, upper: float, source_dtype=None,
) -> np.ndarray:
    """Apply the legacy display mapping, with a separate opacity scale."""
    color = _intensity_channels(decoded)
    # Own one float32 scratch array. Keep the original arithmetic order and
    # rounding, while avoiding a full image allocation at each operation.
    scaled = color.astype(np.float32)
    if np.result_type(scaled, lower, upper - lower) == scaled.dtype:
        scaled -= lower
        scaled /= (upper - lower)
        scaled *= 255.0
    else:
        # Explicit wider NumPy scalars retain their original promotion rules.
        scaled = (scaled - lower) / (upper - lower) * 255.0
    np.clip(scaled, 0, 255, out=scaled)
    np.nan_to_num(scaled, copy=False, nan=0.0, posinf=255.0, neginf=0.0)
    color8 = scaled.astype(np.uint8)
    if color is decoded:
        return color8
    alpha = decoded[..., 3]
    dtype = np.dtype(source_dtype) if source_dtype is not None else decoded.dtype
    alpha_scaled = alpha.astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        alpha_scaled /= float(np.iinfo(dtype).max)
    alpha_scaled *= 255.0
    np.clip(alpha_scaled, 0, 255, out=alpha_scaled)
    np.nan_to_num(alpha_scaled, copy=False, nan=0.0, posinf=255.0, neginf=0.0)
    alpha8 = alpha_scaled.astype(np.uint8)
    return np.concatenate((color8, alpha8[..., None]), axis=-1)


def replace_nonfinite(
    native: np.ndarray, lower: float, upper: float,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Replace nonfinite intensities in a copy; retain alpha unchanged."""
    if not np.issubdtype(native.dtype, np.floating):
        return native, (0, 0, 0)
    color = _intensity_channels(native)
    masks = (np.isnan(color), np.isposinf(color), np.isneginf(color))
    counts = tuple(int(np.count_nonzero(mask)) for mask in masks)
    if not any(counts):
        return native, counts
    result = native.copy()
    replaced = _intensity_channels(result)
    for mask, value in zip(masks, (lower, upper, lower)):
        replaced[mask] = np.float32(value)
    return result, counts


class ImageLoader:
    """
    Read frames from a video, image folder, or multi-page TIFF as NumPy arrays.

    Frame ranges use zero-based indices and an exclusive end. Folder input
    supports TIFF, PNG, JPEG, and BMP, ordered by numeric filename groups by
    default. Colour frames use BGR or BGRA channel order.

    Usage::

        # Video file
        loader = ImageLoader.from_video("path/to/video.avi")

        # TIF sequence folder
        loader = ImageLoader.from_folder(
            "path/to/tif/",
            start=0, end=100, step=1
        )

        try:
            for frame in loader.frames():
                ...  # process one NumPy array
        finally:
            loader.close()
    """

    _VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}
    _IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

    def __init__(
        self,
        source_path: str,
        start: int = 0,
        end: Optional[int] = None,
        step: int = 1,
        folder_order: str = "natural",
    ) -> None:
        self._path = Path(source_path)
        self._imaging_cache_lease: Optional[Path | int] = None
        self.start = start
        self.end = end
        self.step = step
        if folder_order not in ("natural", "lexical"):
            raise ValueError(f"unsupported folder_order: {folder_order}")
        self._folder_order = folder_order
        try:
            from .imaging import acquire_imaging_cache_lease
            self._imaging_cache_lease = acquire_imaging_cache_lease(self._path)
            self._mode: str = self._detect_mode()
        except Exception:
            self._release_imaging_cache_lease()
            raise
        # Cache for random access
        self._video_cap: Optional["cv2.VideoCapture"] = None
        self._files_cache: Optional[List[Path]] = None
        # Bits per sample of a packed TIFF folder, read once by packed_tiff_bits().
        self._packed_bits: Optional[int] = None
        self._packed_bits_known = False
        # Shared intensity range for uint16/float input converted to uint8.
        # Use embedded display limits or estimate from the first high-bit-depth
        # frame read, then reuse the range for subsequent frames.
        self._float_display_range: Optional[Tuple[float, float]] = None
        self._float_display_source: Optional[str] = None
        self._source_dtype = None
        self._nonfinite_by_index: Dict[int, Tuple[int, int, int]] = {}
        self._reference_nonfinite_records = {}
        self._reference_nonfinite_metadata = None
        self._native_dtype_stop: Optional[Dict[str, Any]] = None
        self._analysis_intensity_region = None

    @property
    def analysis_intensity_region(self):
        """Spatial support of this analysis, independent of display limits."""
        return self._analysis_intensity_region

    def set_analysis_intensity_region(self, region) -> None:
        self._analysis_intensity_region = None if region is None else tuple(region)

    @property
    def source_path(self) -> Path:
        """Path of the input source (video file / folder / multi-page TIFF)."""
        return self._path

    @property
    def folder_order(self) -> str:
        """Filename ordering used for folder-backed frame sequences."""
        return self._folder_order

    @property
    def frame_count_is_exact(self) -> bool:
        """Whether :meth:`total_frames` is an exact count for this source.

        OpenCV obtains a video's count from container metadata, which can be
        larger than the number of frames the decoder can actually return.
        Folder and multi-page counts enumerate files or pages. Their count
        is exact, but it does not guarantee that each image can be decoded.
        """

        return self._mode != "video"

    @staticmethod
    def folder_order_for_project(version: str, recorded: object = None) -> str:
        """Resolve folder order for current and pre-natural-sort projects."""
        explicit = str(recorded or "").strip().lower()
        if explicit in ("natural", "lexical"):
            return explicit
        numbers = [int(value) for value in re.findall(r"\d+", str(version or ""))]
        return "natural" if tuple((numbers + [0, 0])[:2]) >= (1, 8) else "lexical"

    def close(self) -> None:
        """Release cached resources (VideoCapture etc.)."""
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
        self._video_raw_count = None
        self._video_next_frame = None
        self._video_frame_cache = {}
        self._video_source_signature = None
        self._files_cache = None
        self._packed_bits = None
        self._packed_bits_known = False
        self._release_imaging_cache_lease()

    def _release_imaging_cache_lease(self) -> None:
        lease = getattr(self, "_imaging_cache_lease", None)
        if lease is None:
            return
        self._imaging_cache_lease = None
        try:
            from .imaging import release_imaging_cache_lease
            release_imaging_cache_lease(lease)
        except Exception:
            logger.warning(
                "画像前処理キャッシュの使用印を解放できませんでした: %s",
                lease,
                exc_info=True,
            )

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def from_video(cls, path: str, start: int = 0, end: Optional[int] = None, step: int = 1) -> "ImageLoader":
        return cls(path, start=start, end=end, step=step)

    @classmethod
    def from_folder(cls, folder: str, start: int = 0, end: Optional[int] = None, step: int = 1) -> "ImageLoader":
        return cls(folder, start=start, end=end, step=step)

    def _detect_mode(self) -> str:
        if self._path.is_dir():
            return "folder"
        if self._path.suffix.lower() in self._VIDEO_EXTENSIONS:
            return "video"
        if self._path.suffix.lower() in self._IMAGE_EXTENSIONS:
            return "multipage_tif"
        raise ValueError(tr('未対応の入力: {_path}').format(_path=self._path))

    def _sorted_image_files(self) -> List[Path]:
        """Return image files in the folder sorted by filename (cached)."""
        if self._files_cache is None:
            files: List[Path] = []
            for ext in self._IMAGE_EXTENSIONS:
                files.extend(self._path.glob(f"*{ext}"))
                files.extend(self._path.glob(f"*{ext.upper()}"))
            unique = set(files)
            self._files_cache = (
                sorted(unique, key=_natural_filename_key)
                if self._folder_order == "natural"
                else sorted(unique)
            )
        return self._files_cache

    def packed_tiff_bits(self) -> Optional[int]:
        """Bits per sample of a packed TIFF folder, otherwise None.

        A folder is decided by its first TIFF in file order; the tags are read
        once per loader. OpenCV returns such samples multiplied by
        2 ** (16 - bits), so the folder's packed files are read with tifffile,
        or OpenCV's values are shifted back. Other inputs give None: the pages
        of a multi-page TIFF are decided one by one by their own tags.
        """
        if not getattr(self, "_packed_bits_known", False):
            bits = None
            if self._mode == "folder":
                first = next((path for path in self._sorted_image_files()
                              if path.suffix.lower() in _TIFF_SUFFIXES), None)
                if first is not None:
                    bits = _packed_tiff_bits(first)
            self._packed_bits = bits
            self._packed_bits_known = True
        return self._packed_bits

    def _decode_folder_file(self, path: Path) -> Optional[np.ndarray]:
        """Decode one folder image with the reader its folder needs."""
        if self.packed_tiff_bits() is None:
            return _imread_any_path(path)
        return _decode_packed_folder_file(path)

    def _opencv_multipage_page(self, page_idx: int, tiff=None) -> np.ndarray:
        """Decode exactly one page, including on the alternate-codec path.

        OpenCV's values of a packed page are shifted back. Each page is
        decided by its own tags, as a stack can mix packed and ordinary pages
        and tifffile returns the stored values of both. ``tiff`` is an open
        tifffile.TiffFile of the stack to read the tags from, if one is open.
        """
        try:
            if _opencv_opens_by_name(self._path):
                ret, images = cv2.imreadmulti(
                    str(self._path), int(page_idx), 1, flags=cv2.IMREAD_UNCHANGED,
                )
            else:
                ret, images = _decode_page_any_path(self._path, int(page_idx))
        except cv2.error as exc:
            if exc.code == cv2.Error.StsNoMem:
                raise MemoryError("TIFF page decoder could not allocate memory") from exc
            raise ImagePageReadError(page_idx + 1, str(self._path)) from exc
        if not ret or len(images) != 1:
            raise ImagePageReadError(page_idx + 1, str(self._path))
        bits = _packed_tiff_bits(self._path, page_idx, tiff)
        if bits is None:
            return images[0]
        return _opencv_packed_values(images[0], bits, self._path)

    @staticmethod
    def _tiff_page_image(page) -> np.ndarray:
        """Expose stored RGB(A) pixels in the same BGR(A) order as OpenCV."""
        image = page.asarray()
        photometric = str(getattr(
            getattr(page, "photometric", None), "name", getattr(page, "photometric", ""),
        )).upper()
        if (photometric == "RGB" and image.ndim == 3
                and image.shape[-1] in (3, 4)):
            order = (2, 1, 0) if image.shape[-1] == 3 else (2, 1, 0, 3)
            image = np.ascontiguousarray(image[..., order])
        return image

    def _opencv_page_count(self) -> int:
        """Count pages on the OpenCV route without decoding a page stack."""
        if _opencv_opens_by_name(self._path):
            return int(cv2.imcount(str(self._path), flags=cv2.IMREAD_UNCHANGED))
        return _page_count_any_path(self._path)

    def _multipage_total_frames(self) -> int:
        """Get only the page count without loading everything."""
        if _use_tifffile_streaming() and self._path.suffix.lower() in (".tif", ".tiff"):
            try:
                with _tifffile.TiffFile(str(self._path)) as tf:
                    return len(tf.pages)
            except MemoryError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to get page count via tifffile, falling back to cv2: %s", exc
                )
        # Count metadata only; obtaining a count must never decode the stack.
        return self._opencv_page_count()

    def _get_multipage_page(self, page_idx: int) -> Optional[np.ndarray]:
        """Read one page and expose the same BGR(A) order as OpenCV.

        ``tifffile`` returns colour TIFF pages in stored RGB(A) order, while
        folder and video inputs are decoded by OpenCV as BGR(A).  Normalizing
        the TIFF path here gives display and analysis a consistent channel
        order across these input types.
        """
        if _use_tifffile_streaming() and self._path.suffix.lower() in (".tif", ".tiff"):
            try:
                with _tifffile.TiffFile(str(self._path)) as tf:
                    if 0 <= page_idx < len(tf.pages):
                        return self._tiff_page_image(tf.pages[page_idx])
                    return None
            except MemoryError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to read page %d via tifffile, falling back to cv2: %s",
                    page_idx, exc,
                )
        return self._opencv_multipage_page(page_idx)

    def _get_video_cap(self) -> "cv2.VideoCapture":
        # A reused loader must not return old pixels after an ordinary input
        # replacement.  Metadata is cheap to inspect and does not decode a
        # frame.  A newly constructed loader and close() also start afresh.
        try:
            status = self._path.stat()
            signature = (str(self._path), status.st_dev, status.st_ino,
                         status.st_size, status.st_mtime_ns)
        except OSError:
            signature = (str(self._path), None)
        if (self._video_cap is not None
                and signature != getattr(self, "_video_source_signature", None)):
            self._video_cap.release()
            self._video_cap = None
        if self._video_cap is None:
            self._video_cap = cv2.VideoCapture(str(self._path))
            self._video_source_signature = signature
            self._video_raw_count = None
            self._video_next_frame = None
            self._video_frame_cache = {}
        return self._video_cap

    def _normalize_dtype(self, img: np.ndarray) -> np.ndarray:
        """Normalize to a uint8 form usable by display and DIC.

        - uint16 / float32 / float64: use the embedded display range, or the
          1st-99th percentiles of the first high-bit-depth frame read. Reuse
          that scale for later frames and clip values outside it to 0-255.
        - uint8 / other: return as-is.
        """
        if img is None:
            return img
        if img.dtype == np.uint16 or img.dtype in (np.float32, np.float64):
            lo, hi = self._get_float_display_range(_intensity_channels(img))
            return legacy_uint8_from_decoded(img, lo, hi)
        return img

    def _get_float_display_range(
        self, sample_frame: np.ndarray
    ) -> Tuple[float, float]:
        """Determine the display range used to convert high-bit-depth input to uint8.

        Priority order:
        1. Brightness/contrast limits embedded by Image Preprocessing.
        2. Otherwise, the 1st-99th percentiles of ``sample_frame``.
        Either way the result is cached and the same scale is applied to all frames.
        """
        if self._float_display_range is not None:
            return self._float_display_range

        # 1) Embedded range (Image Preprocessing round-trip)
        embedded = self._read_embedded_display_range()
        if embedded is not None:
            self._float_display_range = embedded
            self._float_display_source = "embedded_display_range"
            logger.info(
                "ImageLoader: using embedded display range %.4g-%.4g "
                "(matches Image Preprocessing preview)", embedded[0], embedded[1],
            )
            return embedded

        # 2) Fallback: percentile
        flat = sample_frame.astype(np.float32).ravel()
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            logger.warning(
                "ImageLoader: high-bit-depth sample has no finite pixels; "
                "using the safe display range 0-1"
            )
            self._float_display_range = (0.0, 1.0)
            self._float_display_source = "no_finite_pixels_fallback"
            return self._float_display_range
        lo = float(np.percentile(flat, 1.0))
        hi = float(np.percentile(flat, 99.0))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            hi = lo + 1e-6
        self._float_display_range = (lo, hi)
        self._float_display_source = "first_read_frame_percentiles_1_99"
        logger.info(
            "ImageLoader: high-bit-depth input detected. Converting to uint8 with display "
            "scale %.4g-%.4g (percentile)", lo, hi,
        )
        return self._float_display_range

    def source_dtype_name(self) -> Optional[str]:
        """Return the decoded pixel type of the first selected frame."""
        if self._mode == "video":
            return "uint8"
        if self._source_dtype is None:
            first = self._decode_frame(0)
            if first is None:
                return None
            self._source_dtype = first.dtype
        return str(self._source_dtype)

    def sequence_dtype_names(self) -> Tuple[Optional[str], ...]:
        """Sample the first, middle and last selected frames without mapping."""
        if self._mode == "video":
            return ("uint8",)
        n = self.total_frames()
        indices = sorted({0, (n - 1) // 2, n - 1}) if n > 0 else []
        names = []
        for index in indices:
            frame = self._decode_frame(index)
            names.append(None if frame is None else str(frame.dtype))
        return tuple(names)

    def ensure_display_range(self) -> Optional[Tuple[float, float]]:
        """Establish a display range from the first selected high-bit frame."""
        if self._float_display_range is not None:
            return self._float_display_range
        first = self._decode_frame(0)
        if first is None or str(first.dtype) not in HIGH_BIT_DTYPE_NAMES:
            return None
        return self._get_float_display_range(_intensity_channels(first))

    def _native_frame(self, decoded: np.ndarray, index: int) -> np.ndarray:
        if str(decoded.dtype) not in HIGH_BIT_DTYPE_NAMES:
            return decoded
        region = self.analysis_intensity_region
        native = (native_analysis_array(decoded) if region is None
                  else native_analysis_array(decoded, region=region))
        color = _intensity_channels(native)
        if not np.isfinite(color).all():
            limits = self.ensure_display_range()
            if limits is None:
                limits = self._get_float_display_range(color)
            native, counts = replace_nonfinite(native, *limits)
            self._nonfinite_by_index[index] = counts
        native = np.ascontiguousarray(native)
        native.flags.writeable = False
        return native

    def get_analysis_frame(self, index: int, *, mode: str) -> Optional[np.ndarray]:
        """Read original intensities or the legacy display-mapped image."""
        if mode not in (ANALYSIS_INPUT_NATIVE, ANALYSIS_INPUT_LEGACY_UINT8):
            raise ValueError(f"unsupported analysis input mode: {mode}")
        if mode == ANALYSIS_INPUT_LEGACY_UINT8 or self._mode == "video":
            return self.get_frame(index)
        decoded = self._decode_frame(index)
        if decoded is None:
            return None
        expected = self.source_dtype_name()
        if expected is not None and str(decoded.dtype) != expected:
            raise AnalysisFrameDtypeError(index, expected, str(decoded.dtype))
        return self._native_frame(decoded, index)

    def analysis_frames(self, *, mode: str) -> Iterator[np.ndarray]:
        """Yield analysis frames, stopping before a changed source pixel type."""
        if mode not in (ANALYSIS_INPUT_NATIVE, ANALYSIS_INPUT_LEGACY_UINT8):
            raise ValueError(f"unsupported analysis input mode: {mode}")
        self._native_dtype_stop = None
        self._nonfinite_by_index = {}
        if mode == ANALYSIS_INPUT_LEGACY_UINT8 or self._mode == "video":
            self.clear_reference_nonfinite()
            yield from self.frames()
            return
        expected = self.source_dtype_name()
        for index, decoded in enumerate(self._iter_decoded()):
            if expected is not None and str(decoded.dtype) != expected:
                self._native_dtype_stop = {
                    "frame_index": index, "expected_dtype": expected,
                    "found_dtype": str(decoded.dtype),
                }
                return
            yield self._native_frame(decoded, index)

    def native_dtype_stop(self) -> Optional[Dict[str, Any]]:
        """Return an independent record of a sequence's pixel-type stop."""
        return None if self._native_dtype_stop is None else dict(self._native_dtype_stop)

    def display_image(self, frame: np.ndarray, *, mode: str) -> np.ndarray:
        if frame.dtype == np.uint8:
            return frame
        if (mode == ANALYSIS_INPUT_NATIVE
                and self.source_dtype_name() in HIGH_BIT_DTYPE_NAMES
                and frame.dtype == np.float32):
            lower, upper = self.ensure_display_range()
            return legacy_uint8_from_decoded(
                frame, lower, upper, source_dtype=self.source_dtype_name(),
            )
        return frame

    def count_nonfinite(self, index: int) -> int:
        decoded = self._decode_frame(index)
        if decoded is None or not np.issubdtype(decoded.dtype, np.floating):
            return 0
        return int(np.count_nonzero(~np.isfinite(_intensity_channels(decoded))))


    def clear_reference_nonfinite(self) -> None:
        """Discard the prior reference snapshot before a new reference build."""
        self._reference_nonfinite_records = {}
        self._reference_nonfinite_metadata = None

    def reset_analysis_input_tracking(self) -> None:
        """Start a run without carrying input observations from an earlier run."""
        self._nonfinite_by_index = {}
        self._native_dtype_stop = None
        self.clear_reference_nonfinite()

    def _nonfinite_source_key(self, index: int):
        return (
            self.source_path.resolve(strict=False),
            int(self.start) + int(index) * max(int(self.step), 1),
        )

    def retain_reference_nonfinite(self, source: "ImageLoader", indices) -> None:
        """Retain actually read reference pixels, independently of iteration."""
        self.clear_reference_nonfinite()
        selected = {
            source._nonfinite_source_key(index): tuple(counts)
            for index, counts in source._nonfinite_by_index.items()
            if index in indices and any(counts)
        }
        if not selected:
            return
        self._reference_nonfinite_records = selected
        limits = source._float_display_range
        self._reference_nonfinite_metadata = {
            "source": (
                "analysis_source" if source.source_path.resolve(strict=False)
                == self.source_path.resolve(strict=False) else "separate_reference"
            ),
            "source_dtype": source.source_dtype_name() or "unknown",
            "source_frame_indices": sorted(key[1] for key in selected),
            "nonfinite_replaced_pixels": self.reference_nonfinite_pixel_counts(),
            "nonfinite_replacement_values": (
                {"nan": float(limits[0]), "positive_infinity": float(limits[1]),
                 "negative_infinity": float(limits[0])}
                if limits is not None else None
            ),
        }

    def reference_nonfinite_pixel_counts(
        self, *, exclude_analysis_first: bool = False,
    ) -> Dict[str, int]:
        """Count reference pixels; optionally omit an already-notified first input."""
        first = self._nonfinite_source_key(0) if exclude_analysis_first else None
        counts = [
            value for key, value in self._reference_nonfinite_records.items()
            if key != first
        ]
        return {
            "nan": sum(c[0] for c in counts),
            "positive_infinity": sum(c[1] for c in counts),
            "negative_infinity": sum(c[2] for c in counts),
            "frames": len(counts),
        }

    def nonfinite_pixel_counts(self) -> Dict[str, int]:
        records = dict(self._reference_nonfinite_records)
        records.update({self._nonfinite_source_key(i): tuple(c)
                        for i, c in self._nonfinite_by_index.items()})
        counts = list(records.values())
        return {
            "nan": sum(c[0] for c in counts),
            "positive_infinity": sum(c[1] for c in counts),
            "negative_infinity": sum(c[2] for c in counts),
            "frames": sum(any(c) for c in counts),
        }

    def analysis_input_metadata(
        self, *, mode: str, reason_codes: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Describe analysis values separately from their display mapping."""
        source_dtype = self.source_dtype_name() or "unknown"
        high_bit = source_dtype in HIGH_BIT_DTYPE_NAMES
        native = mode == ANALYSIS_INPUT_NATIVE
        if high_bit:
            self.ensure_display_range()
        counts = self.nonfinite_pixel_counts()
        limits = self._float_display_range
        display_range = None
        replacements = None
        if limits is not None:
            lower, upper = (float(v) for v in limits)
            display_range = {
                "lower_intensity": lower, "upper_intensity": upper,
                "range_source": self._float_display_source or "unrecorded",
                "used_for": "analysis_and_display" if high_bit and not native else "display_only",
            }
            if counts["nan"] + counts["positive_infinity"] + counts["negative_infinity"]:
                replacements = {
                    "nan": lower, "positive_infinity": upper,
                    "negative_infinity": lower,
                }
        mapping = "identity"
        if native:
            mapping = {
                "uint16": "uint16_to_float32_exact",
                "float64": "float64_to_float32_nearest",
            }.get(source_dtype, "identity")
        elif high_bit:
            mapping = "display_range_to_uint8_truncate"
        metadata = {
            "schema": "shinari/intensity-conversion/2",
            "analysis_input_mode": mode,
            "legacy_reason_codes": [] if native else list(reason_codes),
            "source_dtype": source_dtype,
            "analysis_dtype": ("float32" if native else "uint8") if high_bit else source_dtype,
            "analysis_value_mapping": mapping,
            "nonfinite_replaced_pixels": counts,
            "nonfinite_replacement_values": replacements,
            "engine_intensity_offset": 0.0,
            "engine_intensity_scale": 1.0,
            "engine_intensity_stage": INTENSITY_STAGE_NONE,
            "display_range": display_range,
            "dtype_change_stop": self.native_dtype_stop(),
            "bright_outlier_scan": None,
        }
        if native and self._reference_nonfinite_metadata is not None:
            metadata["reference_nonfinite_replacements"] = copy.deepcopy(
                self._reference_nonfinite_metadata)
            if metadata["nonfinite_replacement_values"] is None:
                metadata["nonfinite_replacement_values"] = copy.deepcopy(
                    self._reference_nonfinite_metadata["nonfinite_replacement_values"])
        if high_bit and not native and limits is not None:
            metadata.update({
                key: value for key, value in self.high_bit_display_metadata().items()
                if key != "schema"
            })
        return metadata

    def high_bit_display_metadata(self) -> Optional[Dict[str, Any]]:
        """Describe the intensity conversion actually used, without reading a frame.

        Return None until a uint16/float frame has established a range. The
        bounds describe colour/intensity channels; alpha uses its dtype range.
        This record does not change the conversion or supply a new range.
        """
        if self._float_display_range is None:
            return None
        lo, hi = self._float_display_range
        return {
            "schema": "shinari/intensity-conversion/1",
            "lower_intensity": float(lo),
            "upper_intensity": float(hi),
            "range_source": self._float_display_source or "unrecorded",
            "output_dtype": "uint8",
            "mapping": "clip((I-lower)/(upper-lower)*255,0,255); truncate",
            "nonfinite_output": {"nan": 0, "positive_infinity": 255, "negative_infinity": 0},
        }

    def inherit_high_bit_display_range(self, source: "ImageLoader") -> None:
        """Use ``source``'s uint16/float intensity scale for this loader.

        A custom reference may use a separate loader. Reusing the analysis
        loader's range keeps its uint8 conversion consistent with the target
        images. Read that loader's first selected frame if needed to establish
        the range. uint8 input requires no scaling.
        """
        if self._float_display_range is not None:
            return
        if source._float_display_range is None:
            source.get_frame(0)
        if source._float_display_range is not None:
            self._float_display_range = tuple(source._float_display_range)
            self._float_display_source = source._float_display_source

    def _read_embedded_display_range(self) -> Optional[Tuple[float, float]]:
        """Read the display range embedded by Image Preprocessing.

        The integrated TiffStackWriter / TiffFolderWriter write
        ``{"shinari_display_min":lo,"shinari_display_max":hi}`` into the ImageDescription of
        the first page (or of each file, for a folder). The ImageJ-style ``min=``/``max=``
        form is also interpreted as a fallback. Returns None if not found / tifffile is
        unavailable / reading fails (the caller then falls back to percentile).
        """
        if _tifffile is None:
            return None
        try:
            if self._mode == "folder":
                files = self._sorted_image_files()
                if not files:
                    return None
                # File of the analysis start frame (SHINARI-2D reads relative 0 = files[start] first)
                fi = self.start if 0 <= self.start < len(files) else 0
                target = str(files[fi])
            elif self._mode == "multipage_tif":
                target = str(self._path)
            else:
                return None
            with _tifffile.TiffFile(target) as tf:
                rng = self._parse_display_range(getattr(tf.pages[0], "description", None))
                if rng is not None:
                    return rng
                ij = getattr(tf, "imagej_metadata", None)
                if isinstance(ij, dict) and "min" in ij and "max" in ij:
                    lo, hi = float(ij["min"]), float(ij["max"])
                    if hi > lo:
                        return (lo, hi)
        except Exception as exc:  # read failure is not fatal
            logger.debug("Failed to read embedded display range (%s): %s", self._path, exc)
        return None

    @staticmethod
    def _parse_display_range(desc) -> Optional[Tuple[float, float]]:
        """Extract the display range from an ImageDescription string."""
        if not desc or not isinstance(desc, str):
            return None
        # 1) SHINARI-2D JSON format.
        #    Retain the older key prefix for existing TIFF files.
        #    New files use the "shinari_" keys.
        try:
            d = json.loads(desc)
            if isinstance(d, dict):
                lo = d.get("shinari_display_min")
                hi = d.get("shinari_display_max")
                if lo is None or hi is None:
                    legacy_prefix = "sidic"  # Prefix written by pre-release TIFF exporters.
                    lo = d.get(f"{legacy_prefix}_display_min")
                    hi = d.get(f"{legacy_prefix}_display_max")
                if lo is not None and hi is not None and float(hi) > float(lo):
                    return (float(lo), float(hi))
        except (ValueError, TypeError):
            pass
        # 2) ImageJ format (min=.. / max=.. lines)
        import re
        m_lo = re.search(r"min=([-\d.eE+]+)", desc)
        m_hi = re.search(r"max=([-\d.eE+]+)", desc)
        if m_lo and m_hi:
            try:
                lo = float(m_lo.group(1)); hi = float(m_hi.group(1))
                if hi > lo:
                    return (lo, hi)
            except ValueError:
                pass
        return None

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """Read a selected frame with the legacy display intensity mapping."""
        image = self._decode_frame(index)
        if self._mode == "video" or image is None:
            return image
        return self._normalize_dtype(image)

    def _decode_frame(self, index: int) -> Optional[np.ndarray]:
        """Randomly access the index-th frame (accounting for range/step).

        index is 0-based and must be less than `total_frames()`. VideoCapture is
        cached for video sources.
        """
        if index < 0:
            return None
        total = self.total_frames()
        if index >= total:
            return None

        if self._mode == "video":
            abs_idx = self.start + index * max(self.step, 1)
            cap = self._get_video_cap()
            cache = self._video_frame_cache
            if abs_idx in cache:
                frame = cache.pop(abs_idx)
                cache[abs_idx] = frame
                # Display and analysis callers may modify the returned array.
                # Cache storage never shares their writable pixels.
                return frame.copy()

            # Skip a seek only when both our last successful read and the
            # decoder's reported position identify this exact next frame.
            sequential = False
            if self._video_next_frame == abs_idx:
                try:
                    sequential = cap.get(cv2.CAP_PROP_POS_FRAMES) == abs_idx
                except cv2.error:
                    pass
            if not sequential:
                cap.set(cv2.CAP_PROP_POS_FRAMES, abs_idx)
            ret, frame = cap.read()
            try:
                at_next = cap.get(cv2.CAP_PROP_POS_FRAMES) == abs_idx + 1
            except cv2.error:
                at_next = False
            if sequential and (not ret or not at_next):
                # Preserve the established seek/read route when a decoder
                # cannot continue reliably or stops reporting its position.
                cap.set(cv2.CAP_PROP_POS_FRAMES, abs_idx)
                ret, frame = cap.read()
                try:
                    at_next = cap.get(cv2.CAP_PROP_POS_FRAMES) == abs_idx + 1
                except cv2.error:
                    at_next = False
            self._video_next_frame = abs_idx + 1 if ret and at_next else None
            if ret and frame is not None:
                # Two recent frames cover redraws and short back-and-forth
                # navigation without expanding a video in memory.  Large
                # frames exceeding the byte budget bypass the cache.
                budget = 16 * 1024 * 1024
                if frame.nbytes <= budget:
                    while cache and (len(cache) >= 2 or
                            sum(item.nbytes for item in cache.values()) + frame.nbytes > budget):
                        cache.pop(next(iter(cache)))
                    cache[abs_idx] = frame.copy()
            return frame if ret else None

        if self._mode == "folder":
            files = self._sorted_image_files()
            end = self.end if self.end is not None else len(files)
            sub = files[self.start:end:max(self.step, 1)]
            if 0 <= index < len(sub):
                return self._decode_folder_file(sub[index])
            return None

        # multipage_tif (streaming page read)
        raw_n = self._multipage_total_frames()
        end = self.end if self.end is not None else raw_n
        end = min(end, raw_n)
        step = max(self.step, 1)
        page_idx = self.start + index * step
        if page_idx < self.start or page_idx >= end:
            return None
        img = self._get_multipage_page(page_idx)
        return img

    def total_frames(self) -> int:
        """Count selected frames; video counts are metadata estimates."""
        if self._mode == "video":
            cap = self._get_video_cap()
            if self._video_raw_count is None:
                self._video_raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            raw = self._video_raw_count
        elif self._mode == "folder":
            raw = len(self._sorted_image_files())
        else:
            # Read the page count without decoding the image stack.
            raw = self._multipage_total_frames()

        end = self.end if self.end is not None else raw
        end = min(end, raw)
        if end <= self.start:
            return 0
        step = max(self.step, 1)
        return (end - self.start + step - 1) // step

    def selected_source_files(self) -> Tuple[Path, ...]:
        """Return the physical files whose bytes define the selected input.

        Folder inputs expose only the ordered files inside the active
        start/end/step range.  Video and multi-page TIFF inputs expose their
        single container because individual frames cannot be hashed from the
        container without decoding or relying on format-specific offsets.
        The returned paths are read-only provenance inputs; callers must not
        mutate them.
        """

        if self._mode == "folder":
            files = self._sorted_image_files()
            end = self.end if self.end is not None else len(files)
            end = min(int(end), len(files))
            return tuple(
                path.resolve()
                for path in files[
                    max(0, int(self.start)):end:max(1, int(self.step))
                ]
            )
        return (self._path.resolve(),)

    def raw_total_frames(self) -> int:
        """Count all source frames; video counts are metadata estimates."""
        if self._mode == "multipage_tif":
            return self._multipage_total_frames()
        if self._mode == "video":
            cap = cv2.VideoCapture(str(self._path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            return n
        if self._mode == "folder":
            return len(self._sorted_image_files())
        return 0

    @property
    def mode(self) -> str:
        """Load mode ('video' | 'folder' | 'multipage_tif')."""
        return self._mode

    def with_range(
        self,
        start: int = 0,
        end: Optional[int] = None,
        step: int = 1,
    ) -> "ImageLoader":
        """Return a new loader for the same source but with a different range."""
        loader = ImageLoader(
            str(self._path), start=start, end=end, step=step,
            folder_order=self._folder_order,
        )
        loader.set_analysis_intensity_region(self.analysis_intensity_region)
        return loader

    def frames(self) -> Iterator[np.ndarray]:
        """Yield frames within the selected range in sequence."""
        for image in self._iter_decoded():
            yield image if self._mode == "video" else self._normalize_dtype(image)

    def _iter_decoded(self) -> Iterator[np.ndarray]:
        """Decode selected frames without changing their pixel intensities."""
        if self._mode == "video":
            yield from self._iter_video()
        elif self._mode == "folder":
            yield from self._iter_folder_decoded()
        else:
            yield from self._iter_multipage_decoded()

    def _iter_video(self) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(str(self._path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            end = self.end if self.end is not None else total
            # Treat step < 1 as 1, as get_frame() and total_frames() do.
            step = max(self.step, 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start)
            idx = self.start
            while idx < end:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
                idx += step
                if step > 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        finally:
            # Also runs when the caller stops early or closes the generator.
            cap.release()

    def _iter_folder(self) -> Iterator[np.ndarray]:
        for image in self._iter_folder_decoded():
            yield self._normalize_dtype(image)

    def _iter_folder_decoded(self) -> Iterator[np.ndarray]:
        files = self._sorted_image_files()
        end = self.end if self.end is not None else len(files)
        for path in files[self.start:end:max(self.step, 1)]:
            img = self._decode_folder_file(path)
            if img is None:
                # Report the unreadable file instead of silently changing
                # the selected sequence and its frame numbering. The reader
                # cannot tell a moved or locked file from a damaged or
                # unsupported one, so the message names no single cause.
                raise IOError(tr(
                    "画像を読み込めませんでした: {path}\n"
                    "ファイルの場所・アクセス権・画像形式を確認してください。"
                ).format(path=path))
            yield img

    def _iter_multipage(self) -> Iterator[np.ndarray]:
        for image in self._iter_multipage_decoded():
            yield self._normalize_dtype(image)

    def _iter_multipage_decoded(self) -> Iterator[np.ndarray]:
        """Read selected pages individually with tifffile or OpenCV.

        Neither path loads the complete image stack into a list.
        """
        tf = None
        if _use_tifffile_streaming():
            try:
                tf = _tifffile.TiffFile(str(self._path))
            except MemoryError:
                raise
            except Exception as exc:
                logger.warning("TIFF reader unavailable; using bounded page decoder: %s", exc)
        if tf is not None:
            with tf:
                raw_n = len(tf.pages)
                end = min(self.end if self.end is not None else raw_n, raw_n)
                for index in range(self.start, end, max(self.step, 1)):
                    try:
                        image = self._tiff_page_image(tf.pages[index])
                    except MemoryError:
                        # Retrying an allocation failure with another decoder
                        # can turn a recoverable error into system-wide paging.
                        raise
                    except Exception as exc:
                        logger.warning("TIFF page %d needs alternate decoder: %s", index, exc)
                        image = self._opencv_multipage_page(index, tf)
                    # A later page failure must not repeat frames already
                    # yielded to the caller.
                    yield image
            return
        raw_n = self._opencv_page_count()
        end = min(self.end if self.end is not None else raw_n, raw_n)
        # One open file supplies the tags of each page in turn; opening the
        # stack for every page would walk its page chain from the start.
        tags = _open_tiff_tags(self._path)
        try:
            for index in range(self.start, end, max(self.step, 1)):
                yield self._opencv_multipage_page(index, tags)
        finally:
            if tags is not None:
                tags.close()

    def load_frames_list(self) -> List[np.ndarray]:
        """Return all frames as a list (mind memory usage)."""
        return list(self.frames())

    def first_frame(self) -> Optional[np.ndarray]:
        """Return only the first frame (for obtaining a reference image)."""
        for frame in self.frames():
            return frame
        return None

    def get_video_metadata(self) -> "VideoMetadata":
        """
        Return the selected frame count, frame rate, and image dimensions.

        Video properties come from OpenCV metadata. For image input, FPS is
        None and dimensions come from the first selected frame. The batch
        analysis tab uses these values as initial settings.
        """
        n_frames = self.total_frames()
        fps: Optional[float] = None
        width = height = 0

        if self._mode == "video":
            cap = cv2.VideoCapture(str(self._path))
            try:
                fps_val = cap.get(cv2.CAP_PROP_FPS)
                fps = float(fps_val) if fps_val and fps_val > 0 else None
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
        else:
            first = self.first_frame()
            if first is not None:
                if first.ndim == 2:
                    height, width = first.shape
                else:
                    height, width = first.shape[:2]

        return VideoMetadata(
            n_frames=n_frames,
            fps=fps,
            width=width,
            height=height,
            source_type=self._mode,
        )


def read_analysis_frame(loader, index: int, mode: str):
    reader = getattr(loader, "get_analysis_frame", None)
    return reader(index, mode=mode) if callable(reader) else loader.get_frame(index)


def iter_analysis_frames(loader, mode: str):
    reader = getattr(loader, "analysis_frames", None)
    return reader(mode=mode) if callable(reader) else loader.frames()


def loader_source_dtype_name(loader):
    reader = getattr(loader, "source_dtype_name", None)
    return reader() if callable(reader) else None


def loader_sequence_dtype_names(loader):
    reader = getattr(loader, "sequence_dtype_names", None)
    return reader() if callable(reader) else ()


def loader_display_image(loader, frame, mode: str):
    converter = getattr(loader, "display_image", None)
    return converter(frame, mode=mode) if callable(converter) else frame


def loader_native_dtype_stop(loader):
    reader = getattr(loader, "native_dtype_stop", None)
    return reader() if callable(reader) else None


def probe_source_dtype_name(
    path, start: int = 0, *, folder_order: str = "natural",
) -> Optional[str]:
    loader = None
    try:
        loader = ImageLoader(
            str(path), start=start, end=start + 1, folder_order=folder_order,
        )
        return loader.source_dtype_name()
    except Exception:
        return None
    finally:
        if loader is not None:
            loader.close()


@dataclass
class VideoMetadata:
    """Return value of ImageLoader.get_video_metadata()."""

    n_frames: int
    fps: Optional[float]            # None if it could not be obtained
    width: int
    height: int
    source_type: str                # "video" | "folder" | "multipage_tif"


def load_test_frames(folder: str, n: int = 10, step: int = 1) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Load a reference and following frames from the first n + 1 folder images.

    Apply ``step`` before choosing the first loaded image as the reference.
    With step=1 and enough input images, n target frames are returned.

    Returns
    -------
    (ref_frame, test_frames)
    """
    loader = ImageLoader.from_folder(folder, start=0, end=n + 1, step=step)
    try:
        frames = loader.load_frames_list()
    finally:
        loader.close()
    if len(frames) < 2:
        raise ValueError(tr("フレームが 2 枚以上必要です。"))
    return frames[0], frames[1:]


# ============================================================
# Result export
# ============================================================

# ndarray.tolist() converts these dtypes to the Python floats that NumPy also
# formats when a scalar of the array meets an f-string.
_SUBSET_CSV_FLOAT_DTYPES = frozenset(
    np.dtype(name) for name in ("float16", "float32", "float64"))


def _plain_csv_field(text: str) -> bool:
    """Whether csv.writer's minimal quoting leaves ``text`` unquoted."""
    return not ("," in text or '"' in text or "\r" in text or "\n" in text)


class _SubsetCsvRowWriter:
    """Write subset CSV data rows exactly as ``csv.writer`` did, faster.

    Each row used to pass ``[*prefix, *(f"{v:.8f}" for v in values)]`` to
    ``csv.writer(stream, lineterminator="\\r\\n")``, formatting every value
    separately. For a one-dimensional float16/32/64 array one C-level ``%``
    operation per row produces the same text:

    * A NumPy floating scalar is formatted through its Python ``float`` value,
      and ``ndarray.tolist()`` returns exactly those floats.
    * ``"%.8f" % x`` and ``format(x, ".8f")`` share CPython's conversion,
      including ``nan``, ``inf``, ``-inf`` and ``-0.00000000``.
    * These fields hold no delimiter, quote or line break, so minimal quoting
      never quoted them; the short prefix is checked instead of assumed.

    Any other row is passed to ``csv.writer`` as before. The rows are ASCII,
    which cp932 encodes unchanged, so they bypass the text encoder; text
    written before this writer is flushed first so the byte order is kept.
    """

    def __init__(self, stream: Any) -> None:
        stream.flush()
        self._stream = stream
        self._raw = getattr(stream, "buffer", None)
        self._count = -1
        self._format = ""

    def write(self, prefix: List[str], values: np.ndarray) -> None:
        if (values.ndim == 1 and values.dtype in _SUBSET_CSV_FLOAT_DTYPES
                and all(_plain_csv_field(field) for field in prefix)):
            if values.size != self._count:
                self._count = values.size
                self._format = ",".join(("%.8f",) * self._count)
            line = ",".join(prefix)
            if self._count:
                line += "," + self._format % tuple(values.tolist())
            line += "\r\n"
        else:
            text = _io.StringIO()
            csv.writer(text, lineterminator="\r\n").writerow(
                prefix + [f"{value:.8f}" for value in values])
            line = text.getvalue()
        if self._raw is not None and line.isascii():
            self._raw.write(line.encode("ascii"))
        else:
            self._stream.write(line)
            self._stream.flush()


@dataclass(frozen=True)
class ResultExportContext:
    """Immutable provenance for one general CSV/NPZ result export.

    ``first_rel_idx`` is 1 for the standard reference (the first analysis
    frame is consumed as the reference) and 0 for every custom reference
    (all frames in the selected range are analysis targets).
    """

    source_frame_start: int = 0
    source_frame_step: int = 1
    first_rel_idx: int = 1
    strain_measure: str = "engineering"
    analysis_strain_measure: str = "engineering"
    analysis_strain_source: str = "grid"
    export_strain_source: str = "grid_displacement"
    postprocess_state: str = "raw"
    effective_strain_parameters: Optional[Dict[str, Any]] = None
    analysis_preset: Optional[Dict[str, Any]] = None
    export_correction: Optional[Dict[str, Any]] = None
    image_correction: Optional[List[Dict[str, Any]]] = None

    def source_frames(self, count: int) -> np.ndarray:
        """Return zero-based absolute source-frame indices for result rows."""
        step = max(1, int(self.source_frame_step))
        rel = np.arange(max(0, int(count)), dtype=np.int64)
        return (
            int(self.source_frame_start)
            + (rel + int(self.first_rel_idx)) * step
        )


class ResultExporter:
    """
    Saves DIC analysis results in various formats.

    Usage::

        exporter = ResultExporter(output_dir="results/")
        exporter.to_csv([result1, result2, ...])
        exporter.to_numpy([result1, result2, ...], "results.npz")
    """

    def __init__(self, output_dir: str = ".") -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write_csv_file(
        out_path: Path,
        results: List[DICResult],
        *,
        fps: Optional[float],
        scale_mm_per_px: Optional[float],
        incompressibility: Optional[str],
        export_context: Optional[ResultExportContext],
    ) -> None:
        """Write one complete CSV to a staging path and sync it to disk."""

        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["frame"]
            if fps is not None and fps > 0:
                header.append("time_s")
            header += ["mean_exx", "std_exx", "mean_eyy", "std_eyy",
                       "mean_exy", "std_exy", "mean_u_px", "std_u_px",
                       "mean_v_px", "std_v_px", "mean_corr"]
            if scale_mm_per_px is not None and scale_mm_per_px > 0:
                header += ["mean_u_mm", "mean_v_mm"]
            if incompressibility in ("linear", "finite"):
                header += ["mean_ezz", "std_ezz"]
            if export_context is not None:
                header += [
                    "source_frame", "source_time_s",
                    "strain_measure", "strain_source",
                ]
            writer.writerow(header)

            source_frames = (
                export_context.source_frames(len(results))
                if export_context is not None else None
            )
            for i, r in enumerate(results):
                row: List[Any] = [i]
                if fps is not None and fps > 0:
                    frame_step = (
                        max(1, int(export_context.source_frame_step))
                        if export_context is not None else 1
                    )
                    row.append(i * frame_step / float(fps))
                mean_u_px = float(np.nanmean(r.u))
                mean_v_px = float(np.nanmean(r.v))
                row += [
                    float(np.nanmean(r.exx)), float(np.nanstd(r.exx)),
                    float(np.nanmean(r.eyy)), float(np.nanstd(r.eyy)),
                    float(np.nanmean(r.exy)), float(np.nanstd(r.exy)),
                    mean_u_px, float(np.nanstd(r.u)),
                    mean_v_px, float(np.nanstd(r.v)),
                    float(np.nanmean(r.correlation)),
                ]
                if scale_mm_per_px is not None and scale_mm_per_px > 0:
                    row += [mean_u_px * scale_mm_per_px, mean_v_px * scale_mm_per_px]
                if incompressibility in ("linear", "finite"):
                    ezz = r.ezz_finite if incompressibility == "finite" else r.ezz
                    row += [float(np.nanmean(ezz)), float(np.nanstd(ezz))]
                if export_context is not None and source_frames is not None:
                    source_frame = int(source_frames[i])
                    source_time: Any = ""
                    if fps is not None and fps > 0:
                        source_time = source_frame / float(fps)
                    row += [
                        source_frame,
                        source_time,
                        export_context.strain_measure,
                        export_context.export_strain_source,
                    ]
                writer.writerow(row)
            _flush_and_sync(f)

    @staticmethod
    def _build_numpy_payload_and_metadata(
        results: List[DICResult],
        *,
        params: Optional[DICParameters],
        fps: Optional[float],
        scale_mm_per_px: Optional[float],
        incompressibility: Optional[str],
        export_context: Optional[ResultExportContext],
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """Prepare NPZ arrays and optional JSON metadata for export."""

        def _stack(attr: str) -> np.ndarray:
            return np.stack([getattr(r, attr) for r in results], axis=0)

        save_kwargs: Dict[str, Any] = {
            "exx": _stack("exx"),
            "eyy": _stack("eyy"),
            "exy": _stack("exy"),
            "u": np.stack([r.u for r in results], axis=0),
            "v": np.stack([r.v for r in results], axis=0),
            "correlation": _stack("correlation"),
            "grid_x": _stack("grid_x"),
            "grid_y": _stack("grid_y"),
        }
        correction_sources = [
            _valid_correction_source(
                getattr(result, "correction_source", None), result.u.shape,
            )
            for result in results
        ]
        has_correction_source = any(value is not None for value in correction_sources)
        if has_correction_source:
            save_kwargs["correction_source_present"] = np.asarray(
                [value is not None for value in correction_sources], dtype=np.bool_,
            )
            save_kwargs["correction_source"] = np.stack([
                value if value is not None else np.zeros(result.u.shape, dtype=np.uint8)
                for result, value in zip(results, correction_sources)
            ], axis=0)
        if incompressibility in ("linear", "finite"):
            attr = "ezz_finite" if incompressibility == "finite" else "ezz"
            save_kwargs["ezz"] = _stack(attr)
        if export_context is not None:
            source_frames = export_context.source_frames(len(results))
            save_kwargs["source_frame"] = source_frames
            if fps is not None and fps > 0:
                save_kwargs["source_time_s"] = (
                    source_frames.astype(float) / float(fps)
                )

        if params is None and export_context is None and not has_correction_source:
            return save_kwargs, None

        meta: Dict[str, Any] = {}
        if has_correction_source:
            meta["correction_provenance"] = {
                "source_array": "correction_source",
                "presence_array": "correction_source_present",
                "source_codes": {
                    "0": "original_measurement", "1": "image_rematch",
                    "2": "polynomial_estimate", "3": "unrecovered",
                },
                "absent_frame_semantics": (
                    "Unknown provenance; zero-filled source entries are placeholders "
                    "when correction_source_present is false."
                ),
                "correlation_meaning": "input_image_measurement_quality",
                "correlation_is_polynomial_output_quality": False,
                "temporal_processing_semantics": (
                    "Source codes and correlation describe the input measurements, "
                    "not the quality of a temporally processed output."
                ),
            }
        if params is not None:
            meta.update({
                "method": params.method,
                "subset_size": int(params.subset_size),
                "step_size": int(params.step_size),
                "search_range": int(params.search_range),
                "update_reference": bool(params.update_reference),
                "n_elements_x": int(params.n_elements_x),
                "n_elements_y": int(params.n_elements_y),
                "b_spline_order": int(params.b_spline_order),
                "mudic_seed": int(params.mudic_seed),
            })
        if fps is not None:
            meta["fps"] = float(fps)
        if scale_mm_per_px is not None:
            meta["scale_mm_per_px"] = float(scale_mm_per_px)
        if incompressibility in ("linear", "finite"):
            meta["incompressibility_mode"] = incompressibility
        if export_context is not None:
            meta["frame_mapping"] = {
                "index_base": 0,
                "source_frame_start": int(export_context.source_frame_start),
                "source_frame_step": max(1, int(export_context.source_frame_step)),
                "first_rel_idx": int(export_context.first_rel_idx),
            }
            meta["strain"] = {
                "measure": export_context.strain_measure,
                "analysis_measure": export_context.analysis_strain_measure,
                "analysis_source": export_context.analysis_strain_source,
                "export_source": export_context.export_strain_source,
                "postprocess_state": export_context.postprocess_state,
                "effective_parameters": copy.deepcopy(
                    export_context.effective_strain_parameters or {}
                ),
            }
            meta["analysis_preset"] = copy.deepcopy(
                export_context.analysis_preset or {}
            )
            if export_context.export_correction is not None:
                meta["export_correction"] = copy.deepcopy(export_context.export_correction)
            if export_context.image_correction is not None:
                meta["image_correction"] = copy.deepcopy(export_context.image_correction)
        return save_kwargs, meta

    @staticmethod
    def _write_numpy_file(out_path: Path, payload: Dict[str, Any]) -> None:
        """Write one complete compressed NumPy archive to a staging path."""

        with out_path.open("wb") as f:
            np.savez_compressed(f, **payload)
            _flush_and_sync(f)

    @staticmethod
    def _write_json_file(out_path: Path, metadata: Dict[str, Any]) -> None:
        """Write one complete UTF-8 metadata document to a staging path."""

        with out_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(metadata, ensure_ascii=False, indent=2))
            _flush_and_sync(f)

    def to_csv(
        self,
        results: List[DICResult],
        filename: str = "dic_results.csv",
        fps: Optional[float] = None,
        scale_mm_per_px: Optional[float] = None,
        incompressibility: Optional[str] = None,
        export_context: Optional[ResultExportContext] = None,
    ) -> Path:
        """
        Saves per-frame statistics (mean and standard deviation) to a CSV.
        Use to_numpy() for the detailed full-grid values. Each field is
        reduced separately with np.nanmean/np.nanstd (ddof=0): NaNs are
        excluded, and an all-NaN field remains NaN. Standard deviation describes
        spatial variation across the field, not measurement uncertainty.
        Strains are dimensionless; exy is tensor shear, and u/v are in pixels.

        Parameters
        ----------
        fps, scale_mm_per_px : positive values add time (s) / displacement (mm).
        incompressibility : ``None`` to omit output.
            ``"linear"`` / ``"finite"`` adds the mean/std of ε_zz under the
            incompressibility assumption as the ``mean_ezz`` / ``std_ezz`` columns.
            ``"linear"`` is the linear approximation ``-(ε_xx + ε_yy)``,
            ``"finite"`` is the finite engineering thickness strain
            ``1/det(F_2D) - 1`` using all four in-plane displacement gradients.
        """
        out_path = self._out / filename
        _atomic_write_file_set([(
            out_path,
            lambda temp_path: self._write_csv_file(
                temp_path,
                results,
                fps=fps,
                scale_mm_per_px=scale_mm_per_px,
                incompressibility=incompressibility,
                export_context=export_context,
            ),
        )])
        logger.info("CSV saved: %s", out_path)
        return out_path

    def to_numpy(
        self,
        results: List[DICResult],
        filename: str = "dic_results.npz",
        params: Optional[DICParameters] = None,
        fps: Optional[float] = None,
        scale_mm_per_px: Optional[float] = None,
        incompressibility: Optional[str] = None,
        export_context: Optional[ResultExportContext] = None,
    ) -> Path:
        """
        Saves the field data of all frames to a .npz (compressed NumPy) file.

        When update_reference=True the grid coordinates change per frame, so
        grid_x / grid_y are also saved as a per-frame stack.
        A separate JSON file is written when params or export_context is
        supplied, or when correction provenance is present. In the latter case
        the NPZ includes correction_source (uint8) and its per-frame presence
        mask; JSON defines the codes and explains that correlation describes
        the input image measurement, not polynomial output quality.
        It includes fps and scale_mm_per_px when provided; either
        scalar alone does not create metadata. A previous JSON sidecar is
        removed when no metadata is written.

        When ``incompressibility`` is ``"linear"`` / ``"finite"``, the ``ezz`` key
        is additionally saved as a per-frame stack (through-thickness strain under
        the incompressibility assumption). When a JSON sidecar is written,
        it also records ``incompressibility_mode``.
        """
        out_path = self._out / filename
        sidecar = out_path.with_suffix(".json")
        payload, metadata = self._build_numpy_payload_and_metadata(
            results,
            params=params,
            fps=fps,
            scale_mm_per_px=scale_mm_per_px,
            incompressibility=incompressibility,
            export_context=export_context,
        )
        metadata_writer: Optional[_AtomicFileWriter] = None
        if metadata is not None:
            metadata_writer = lambda temp_path: self._write_json_file(
                temp_path, metadata
            )
        _atomic_write_file_set([
            (
                out_path,
                lambda temp_path: self._write_numpy_file(temp_path, payload),
            ),
            (sidecar, metadata_writer),
        ])

        if metadata is not None:
            logger.info("Metadata saved: %s", sidecar)

        logger.info("NumPy saved: %s", out_path)
        return out_path

    def to_csv_and_numpy(
        self,
        results: List[DICResult],
        *,
        csv_filename: str = "dic_results.csv",
        npz_filename: str = "dic_results.npz",
        params: Optional[DICParameters] = None,
        fps: Optional[float] = None,
        scale_mm_per_px: Optional[float] = None,
        incompressibility: Optional[str] = None,
        export_context: Optional[ResultExportContext] = None,
        expected_existing_paths: Optional[Tuple[Path, ...]] = None,
        expected_destination_snapshots: Optional[
            Tuple[ExportDestinationSnapshot, ...]
        ] = None,
    ) -> Tuple[Path, Path]:
        """Save CSV, NPZ, and its optional JSON sidecar with rollback support."""

        csv_path = self._out / csv_filename
        npz_path = self._out / npz_filename
        sidecar = npz_path.with_suffix(".json")
        payload, metadata = self._build_numpy_payload_and_metadata(
            results,
            params=params,
            fps=fps,
            scale_mm_per_px=scale_mm_per_px,
            incompressibility=incompressibility,
            export_context=export_context,
        )
        metadata_writer: Optional[_AtomicFileWriter] = None
        if metadata is not None:
            metadata_writer = lambda temp_path: self._write_json_file(
                temp_path, metadata
            )

        _atomic_write_file_set(
            [
                (
                    csv_path,
                    lambda temp_path: self._write_csv_file(
                        temp_path,
                        results,
                        fps=fps,
                        scale_mm_per_px=scale_mm_per_px,
                        incompressibility=incompressibility,
                        export_context=export_context,
                    ),
                ),
                (
                    npz_path,
                    lambda temp_path: self._write_numpy_file(temp_path, payload),
                ),
                (sidecar, metadata_writer),
            ],
            expected_existing_paths=expected_existing_paths,
            expected_destination_snapshots=expected_destination_snapshots,
        )

        logger.info("CSV saved: %s", csv_path)
        logger.info("NumPy saved: %s", npz_path)
        if metadata is not None:
            logger.info("Metadata saved: %s", sidecar)
        return csv_path, npz_path

    # ----------------------------------------------------------
    # Per-subset time-series CSV layout
    # ----------------------------------------------------------

    @staticmethod
    def _subset_strain_block(r: DICResult) -> np.ndarray:
        """Return the 7-value vector for each subset from a single-frame DICResult.

        Order: row-major (top-left, moving right, then next row) flatten.
        The 7 columns for each subset are [εx, εy, εxy, ε1, ε2, γ1, φ].

        εxy is tensor shear. ε1 and ε2 are eigenvalues of the supplied
        symmetric strain tensor; no strain-measure conversion is performed::
            ε1 = (εx+εy)/2 + sqrt(((εx-εy)/2)^2 + εxy^2)
            ε2 = (εx+εy)/2 - sqrt(((εx-εy)/2)^2 + εxy^2)
            γ1 = ε1 - ε2 (= 2 * the sqrt term)
            φ  = 0.5 * arctan2(2εxy, εx - εy)  [rad]
        """
        exx = r.exx.ravel()
        eyy = r.eyy.ravel()
        exy = r.exy.ravel()
        mean = (exx + eyy) / 2.0
        diff = (exx - eyy) / 2.0
        disc = np.sqrt(diff * diff + exy * exy)
        e1 = mean + disc
        e2 = mean - disc
        gmax = e1 - e2
        phi = 0.5 * np.arctan2(2.0 * exy, exx - eyy)
        # Concatenate the 7 columns per subset (preserving row-major flatten order)
        return np.column_stack([exx, eyy, exy, e1, e2, gmax, phi]).ravel()

    SUBSET_COMPONENTS = (
        "u", "v", "exx", "eyy", "exy", "e1", "e2", "gamma_max", "theta_p", "correlation",
    )
    SUBSET_STRAIN_COMPONENTS = SUBSET_COMPONENTS[2:9]
    # Offered only while the incompressibility assumption applies to the results.
    SUBSET_INCOMPRESSIBILITY_COMPONENTS = ("ezz", "ezz_finite", "gamma_eq")
    SUBSET_ALL_COMPONENTS = (
        *SUBSET_COMPONENTS[:9], *SUBSET_INCOMPRESSIBILITY_COMPONENTS, *SUBSET_COMPONENTS[9:],
    )
    SUBSET_STRAIN_KEYS = (*SUBSET_STRAIN_COMPONENTS, *SUBSET_INCOMPRESSIBILITY_COMPONENTS)

    def to_subset_components_csv(
        self,
        results: List[DICResult],
        components,
        filename: str = "dic_results_subset_components.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "工学ひずみ",
        first_rel_idx: int = 1,
        export_state: str = "raw",
        strain_measure: str = "engineering",
    ) -> Path:
        """Write selected result fields without changing their values or units.

        Columns keep the established row-major subset order and old component
        names. The two legacy writers retain their original 1.3.6.0 format.
        """
        requested = set(components)
        if not requested or requested.difference(self.SUBSET_ALL_COMPONENTS):
            raise ValueError("Select one or more supported subset CSV components")
        ordered = tuple(key for key in self.SUBSET_ALL_COMPONENTS if key in requested)
        if export_state not in ("raw", "corrected", "filtered", "temporal_estimate"):
            raise ValueError("Unsupported subset CSV export state")
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))
        rows, cols = results[0].exx.shape
        n_subsets = rows * cols
        has_strain = any(key in self.SUBSET_STRAIN_KEYS for key in ordered)
        uses_strain_block = any(key in self.SUBSET_STRAIN_COMPONENTS for key in ordered)
        if type_label == "工学ひずみ" and not has_strain:
            type_label = ("変位" if requested <= {"u", "v"} else
                          "相関係数" if requested == {"correlation"} else "成分選択")
        unit = ("pixel" if requested <= {"u", "v"} else
                "strain" if requested <= set(self.SUBSET_STRAIN_KEYS) else "mixed")
        names = dict(zip(self.SUBSET_ALL_COMPONENTS, (
            "u(pixel)", "v(pixel)", "縦ひずみ成分εx", "縦ひずみ成分εy",
            "せん断ひずみ成分εxy", "主ひずみε1", "主ひずみε2",
            "最大せん断ひずみγ1", "ひずみ方向φ", "奥行き方向ひずみ成分εzz",
            "奥行き方向ひずみ成分εzz(有限)", "等価せん断ひずみγeq", "相関係数",
        )))
        units = {key: ("pixel" if key in ("u", "v") else
                       "rad" if key == "theta_p" else
                       "1" if key == "correlation" else "strain") for key in ordered}
        if movie_total_frame is None:
            movie_total_frame = movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
        header = ["Serial No", "Strain Frame", "Movie Frame"]
        header += [f"{names[key]}[行={row};列={col}]"
                   for row in range(rows) for col in range(cols) for key in ordered]
        out_path = self._out / filename

        def write(temp_path: Path) -> None:
            with temp_path.open("w", encoding="cp932", errors="replace", newline="") as stream:
                stream.write("SHINARI-2D-SUBSET-CSV\r\n")
                stream.write("Version,1.4.0.0\r\n")
                stream.write(f"Type,{type_label}\r\nUnit,{unit}\r\n")
                stream.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                stream.write(f"Movie Base Frame,{movie_base_frame}\r\nSubset Count,{n_subsets}\r\n")
                stream.write(f"Components,{';'.join(ordered)}\r\nExport State,{export_state}\r\n")
                stream.write("Component Units," + ";".join(f"{key}={units[key]}" for key in ordered) + "\r\n")
                if has_strain:
                    stream.write(f"Strain Measure,{strain_measure}\r\n")
                stream.write("\r\n")
                writer = csv.writer(stream, lineterminator="\r\n")
                writer.writerow(header)
                reference_frame = movie_base_frame if first_rel_idx != 0 else 0
                writer.writerow(["1", "1", str(reference_frame)] + [
                    "nan" if key == "correlation" else "0.00000000"
                    for _ in range(n_subsets) for key in ordered])
                rows_out = _SubsetCsvRowWriter(stream)
                for index, result in enumerate(results):
                    # Reuse the exact historical strain arithmetic, including rad phi.
                    strain = (self._subset_strain_block(result).reshape(n_subsets, 7)
                              if uses_strain_block else None)
                    fields = []
                    for key in ordered:
                        if key in self.SUBSET_STRAIN_COMPONENTS:
                            fields.append(strain[:, self.SUBSET_STRAIN_COMPONENTS.index(key)])
                        else:
                            fields.append(np.asarray(getattr(result, key)).ravel())
                    values = np.column_stack(fields).ravel()
                    movie_frame = movie_base_frame + (index + first_rel_idx) * movie_frame_step
                    rows_out.write([str(index + 2), str(index + 2), str(movie_frame)], values)
                _flush_and_sync(stream)
        _atomic_write_file_set([(out_path, write)])
        return out_path


    def to_subset_strain_csv(
        self,
        results: List[DICResult],
        filename: str = "dic_results_subset_strain.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "工学ひずみ",
        version: str = "1.3.6.0",
        first_rel_idx: int = 1,
    ) -> Path:
        """Write per-subset strain values as a time-series CSV.

        The file starts with an identification row ("SHINARI-2D-SUBSET-CSV")
        and a "Version" row (the CSV layout version). It then uses a metadata
        header, seven columns per subset, cp932 encoding, and CRLF line
        endings. Column names identify the component and zero-based grid row/column,
        matching the GUI. Subsets follow row-major grid order.
        Dimensionless strains and principal-axis angles in radians are written
        from the supplied DICResult. The exporter does not convert the strain
        measure; type_label must describe the supplied values.

        Parameters
        ----------
        results : List[DICResult]
            Analysis frames. A separate zero-valued reference row is prepended.
        filename : str
            Output filename relative to the export directory.
        movie_base_frame : int
            One-based source frame at the start of the selected range.
        movie_frame_step : int
            Interval between selected source frames.
        movie_total_frame : int or None
            Value for the "Movie Total Frame" header. If omitted, use the last
            result's source index:
            movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step.
        type_label : str
            Strain-measure label, for example "工学ひずみ" or "対数ひずみ".
            A character that cp932 cannot represent is written as "?"
            without a warning.
        version : str
            CSV format label, default "1.3.6.0"; not the SHINARI version.
        first_rel_idx : int
            1 when the first selected frame is the reference; 0 for a custom
            reference. The custom reference row uses source frame 0 as a marker.

        Returns
        -------
        Path
            The written file.
        """
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))

        out_path = self._out / filename
        rows, cols = results[0].exx.shape
        n_subsets = rows * cols
        # results[i] corresponds to source video frame
        # movie_base_frame + (i + first_rel_idx)*step.
        # first_rel_idx=1 excludes the first selected frame used as reference.
        # first_rel_idx=0 includes that frame when a custom reference is used.
        if movie_total_frame is None:
            movie_total_frame = (
                movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
            )

        # Build column names (7 columns per subset, expanded across N subsets)
        suffix_per_subset = (
            "縦ひずみ成分εx",
            "縦ひずみ成分εy",
            "せん断ひずみ成分εxy",
            "主ひずみε1",
            "主ひずみε2",
            "最大せん断ひずみγ1",
            "ひずみ方向φ",
        )
        header_cols: List[str] = ["Serial No", "Strain Frame", "Movie Frame"]
        for row in range(rows):
            for col in range(cols):
                for s in suffix_per_subset:
                    header_cols.append(f"{s}[行={row};列={col}]")

        def _write_staged_csv(temp_path: Path) -> None:
            # Characters unavailable in cp932 are replaced with "?".
            with temp_path.open(
                "w", encoding="cp932", errors="replace", newline=""
            ) as f:
                # Meta header (CRLF written explicitly)
                f.write("SHINARI-2D-SUBSET-CSV\r\n")
                f.write(f"Version,{version}\r\n")
                f.write(f"Type,{type_label}\r\n")
                f.write("Unit,strain\r\n")
                f.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                f.write(f"Movie Base Frame,{movie_base_frame}\r\n")
                f.write(f"Subset Count,{n_subsets}\r\n")
                f.write("\r\n")

                writer = csv.writer(f, lineterminator="\r\n")
                writer.writerow(header_cols)

                # Row 1: reference frame (all zero). A custom reference does
                # not correspond to any single source-movie frame, so 0 is an
                # explicit synthetic sentinel.
                reference_movie_frame = (
                    movie_base_frame if first_rel_idx != 0 else 0
                )
                ref_row: List[str] = ["1", "1", str(reference_movie_frame)]
                ref_row.extend(["0.00000000"] * (7 * n_subsets))
                writer.writerow(ref_row)

                # Row 2 onward: write out results in order.
                rows_out = _SubsetCsvRowWriter(f)
                for i, r in enumerate(results):
                    serial = i + 2
                    strain_frame = i + 2
                    movie_frame = (
                        movie_base_frame
                        + (i + first_rel_idx) * movie_frame_step
                    )
                    vec = self._subset_strain_block(r)
                    rows_out.write([str(serial), str(strain_frame), str(movie_frame)], vec)
                _flush_and_sync(f)

        _atomic_write_file_set([(out_path, _write_staged_csv)])

        logger.info(
            "Subset strain CSV saved: %s (subset=%d, frames=%d, type=%s)",
            out_path, n_subsets, len(results) + 1, type_label,
        )
        return out_path

    def to_subset_displacement_csv(
        self,
        results: List[DICResult],
        filename: str = "dic_results_subset_displacement.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "変位",
        version: str = "1.3.6.0",
        first_rel_idx: int = 1,
    ) -> Path:
        """Write per-subset displacement as a time-series CSV.

        The identification and Version rows match to_subset_strain_csv().
        Each subset has u(pixel)[行=row;列=col] and v(pixel)[行=row;列=col]
        columns, using zero-based grid indices matching the GUI in row-major
        order. Values are copied from DICResult.u/v without unit conversion.
        The Type and Unit rows default to "変位" and "pixel". A type_label
        character that cp932 cannot represent is written as "?". Frame mapping,
        the prepended zero reference row, cp932 encoding, and CRLF line endings
        follow to_subset_strain_csv().
        """
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))

        out_path = self._out / filename
        rows, cols = results[0].u.shape
        n_subsets = rows * cols
        # results[i] -> source video frame movie_base_frame + (i + first_rel_idx)*step
        # Use the same reference-frame convention as the strain exporter.
        if movie_total_frame is None:
            movie_total_frame = (
                movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
            )

        # Alternate 2 columns (u, v) per subset
        header_cols: List[str] = ["Serial No", "Strain Frame", "Movie Frame"]
        for row in range(rows):
            for col in range(cols):
                header_cols.append(f"u(pixel)[行={row};列={col}]")
                header_cols.append(f"v(pixel)[行={row};列={col}]")

        def _write_staged_displacement_csv(temp_path: Path) -> None:
            with temp_path.open(
                "w", encoding="cp932", errors="replace", newline=""
            ) as f:
                f.write("SHINARI-2D-SUBSET-CSV\r\n")
                f.write(f"Version,{version}\r\n")
                f.write(f"Type,{type_label}\r\n")
                f.write("Unit,pixel\r\n")
                f.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                f.write(f"Movie Base Frame,{movie_base_frame}\r\n")
                f.write(f"Subset Count,{n_subsets}\r\n")
                f.write("\r\n")

                writer = csv.writer(f, lineterminator="\r\n")
                writer.writerow(header_cols)

                # A custom/averaged reference is synthetic with respect to the
                # analysis movie; keep it distinct from results[0].
                reference_movie_frame = (
                    movie_base_frame if first_rel_idx != 0 else 0
                )
                ref_row: List[str] = ["1", "1", str(reference_movie_frame)]
                ref_row.extend(["0.00000000"] * (2 * n_subsets))
                writer.writerow(ref_row)

                # Row 2 onward: expand each frame's (u, v) across subsets.
                rows_out = _SubsetCsvRowWriter(f)
                for i, r in enumerate(results):
                    serial = i + 2
                    strain_frame = i + 2
                    movie_frame = (
                        movie_base_frame
                        + (i + first_rel_idx) * movie_frame_step
                    )
                    u_flat = r.u.ravel()
                    v_flat = r.v.ravel()
                    # Interleaved array u, v, u, v, ...
                    interleaved = np.empty(2 * n_subsets, dtype=np.float64)
                    interleaved[0::2] = u_flat
                    interleaved[1::2] = v_flat
                    rows_out.write([str(serial), str(strain_frame), str(movie_frame)],
                                   interleaved)
                _flush_and_sync(f)

        _atomic_write_file_set([(out_path, _write_staged_displacement_csv)])

        logger.info(
            "Subset displacement CSV saved: %s (subset=%d, frames=%d)",
            out_path, n_subsets, len(results) + 1,
        )
        return out_path


# ============================================================
# Project file (.dicproj)
# ============================================================

@dataclass
class ProjectData:
    """Return value of `ProjectFile.load()`."""

    preset: Dict[str, Any] = field(default_factory=dict)
    results: List[DICResult] = field(default_factory=list)
    source_path: str = ""
    source_mode: str = ""
    n_frames: int = 0
    created_at: str = ""
    version: str = ""
    # Time-domain-filtered results. Stored numeric fields use float32:
    # strain, displacement, tracked grid coordinates, the in-plane Jacobian,
    # and (when present) the four local affine-gradient fields.  Keeping the
    # complete state prevents a reload from mixing filtered strain with raw
    # displacement or from losing the strain source used by IC-GN.
    # An instant-display cache for the heatmap (post-filter) mode.
    # Empty list if not saved (the user then needs to recompute the filter).
    tfilter_results: List[DICResult] = field(default_factory=list)
    tfilter_meta: Dict[str, Any] = field(default_factory=dict)
    # Why a saved filter result was not used. "legacy_strain_only" means
    # the old strain-only format lacks displacement and tracked-grid
    # coordinates. "correction_output_policy_changed" means the known
    # producer binding differs only in correction-output policy.
    tfilter_restore_issue: str = ""
    # Correlation-confidence temporal-integration results.  This is a derived
    # state with different meaning from the ordinary temporal filter, so it is
    # kept in a separate member with separate provenance metadata.
    temporal_integration_results: List[DICResult] = field(default_factory=list)
    temporal_integration_meta: Dict[str, Any] = field(default_factory=dict)
    # Persistence cache for finite strain (Green-Lagrange / true strain).
    # exx/eyy/exy and inplane_jacobian, float32. A cache to avoid recomputation
    # when reopening in raw display mode.
    # Empty list if not saved (recomputed on measure switch).
    strain_results: List[DICResult] = field(default_factory=list)
    strain_meta: Dict[str, Any] = field(default_factory=dict)
    # Image used as the DIC reference, when bundled in the project.
    # None keeps old projects backward-compatible.
    reference_frame: Optional[np.ndarray] = None
    analysis_reference_frame: Optional[np.ndarray] = None
    # Runtime restore explanation only; appended to preserve positional fields.
    temporal_integration_restore_issue: str = ""
    # Runtime only: False when the stored analysis settings were not a
    # mapping and ``preset`` is therefore empty.
    preset_readable: bool = True
    # Optional compact summary of source frame numbering and spot TIFF
    # ImageDescription provenance captured at save time.
    source_frame_provenance: Optional[Dict[str, Any]] = None
    # Runtime only, not a dataclass field (never compared or saved): with
    # ``ProjectFile.load(..., deferred_check=True)``, the CRC-32 check of the
    # arrays mapped from the file (project_read_storage.StoredArrayCheck), or
    # None when nothing was mapped. Whoever takes it starts or closes it.
    stored_array_check = None


# Inner result arrays are stored uncompressed (v1.13+): reading a project then
# maps them straight from the file instead of inflating them (deflate saved
# only about a tenth). The reference image keeps its compressed member.
PROJECT_ARRAY_COMPRESSION = zipfile.ZIP_STORED
# Each stored NPY member starts on this file-offset multiple. NPY headers are
# padded to 64 bytes, so the array data is aligned for every NumPy dtype.
_NPY_MEMBER_ALIGNMENT = 64
# ZIP extra block that pads a local header (the ID and layout Android's
# zipalign uses: 2-byte alignment, then zeros). Readers skip unknown blocks.
_ALIGNMENT_EXTRA_ID = 0xD935
_ALIGNMENT_EXTRA_MIN = 6
# Local header bytes besides name and padding: the fixed part and the forced
# ZIP64 extra block (ID, size, two 8-byte sizes).
_LOCAL_HEADER_FIXED = zipfile.sizeFileHeader + 20


@contextmanager
def _project_npz_member(archive: zipfile.ZipFile, name: str, *, compression=None):
    """Stream an NPZ directly into its stored project member.

    The outer member is stored, not compressed twice. ZIP data descriptors and
    ZIP64 allow both archives to be written without seeking or buffering their
    contents; existing ZipFile/NumPy readers support these standard features.
    Inner arrays use ``compression`` (default ``PROJECT_ARRAY_COMPRESSION``).
    """
    member = zipfile.ZipInfo(name)
    member.compress_type = zipfile.ZIP_STORED
    if compression is None:
        compression = PROJECT_ARRAY_COMPRESSION
    with archive.open(member, "w", force_zip64=True) as stream:
        # The outer local header is written: the inner archive starts here.
        data_start = archive.fp.tell()
        with zipfile.ZipFile(stream, "w", compression) as npz:
            npz.shinari_data_start = data_start
            yield npz


def _open_project_npy(npz, name):
    """Open one NPY member for writing; stored data starts on an aligned offset.

    The padding is a ZIP extra block in the local header, so the member's
    bytes themselves are unchanged.
    """
    member = zipfile.ZipInfo(name)
    member.compress_type = npz.compression
    member.compress_level = npz.compresslevel
    start = getattr(npz, "shinari_data_start", None)
    if npz.compression == zipfile.ZIP_STORED and start is not None:
        offset = (start + npz.fp.tell() + _LOCAL_HEADER_FIXED
                  + len(name.encode("utf-8")))
        padding = -offset % _NPY_MEMBER_ALIGNMENT
        if 0 < padding < _ALIGNMENT_EXTRA_MIN:
            padding += _NPY_MEMBER_ALIGNMENT
        if padding:
            member.extra = (struct.pack("<HHH", _ALIGNMENT_EXTRA_ID, padding - 4,
                                        _NPY_MEMBER_ALIGNMENT)
                            + bytes(padding - _ALIGNMENT_EXTRA_MIN))
    return npz.open(member, "w", force_zip64=True)


def _write_project_npy(npz, name, shape, dtype, arrays):
    """Write a C-order NPY array using at most a 1 MiB conversion buffer.

    ``arrays`` supplies consecutive pieces of the declared array (usually one
    frame each). No all-time array or full compressed payload is allocated.
    Buffered iteration handles strided/Fortran inputs and dtype conversion.
    """
    dtype = np.dtype(dtype)
    if dtype.hasobject:
        raise ValueError(f"project array {name} must not contain Python objects")
    with _open_project_npy(npz, name + ".npy") as stream:
        np.lib.format.write_array_header_2_0(stream, {
            "descr": np.lib.format.dtype_to_descr(dtype),
            "fortran_order": False,
            "shape": tuple(shape),
        })
        for array in arrays:
            with np.nditer(
                array, flags=["external_loop", "buffered", "zerosize_ok"],
                op_flags=["readonly"], op_dtypes=[dtype], casting="unsafe",
                order="C", buffersize=max(1, (1024 * 1024) // dtype.itemsize),
            ) as chunks:
                for chunk in chunks:
                    stream.write(chunk.tobytes(order="C"))


def _write_project_result_field(npz, name, results, *, dtype=None,
                                fill_missing=False):
    """Preserve np.stack's shape/type rules without constructing that stack."""
    frame_shape = None
    field_dtypes = set()
    for result in results:
        value = getattr(result, name)
        if value is None and fill_missing:
            shape = result.exx.shape
            value_dtype = np.dtype(dtype if dtype is not None else np.float64)
        else:
            value = np.asarray(value)
            shape, value_dtype = value.shape, value.dtype
        if frame_shape is None:
            frame_shape = shape
        elif shape != frame_shape:
            raise ValueError(f"project array {name} has inconsistent frame shapes")
        if value_dtype.hasobject:
            raise ValueError(f"project array {name} must not contain Python objects")
        field_dtypes.add(value_dtype)
    # Promotion across all original dtypes is not always equivalent to repeated
    # pairwise promotion (for example int8/uint8/float16).
    storage_dtype = np.dtype(
        dtype if dtype is not None else np.result_type(*field_dtypes)
    )

    def frames():
        for result in results:
            value = getattr(result, name)
            if value is None and fill_missing:
                # A broadcast view supplies NaNs without allocating even one
                # full missing frame; the NPY writer converts bounded chunks.
                value = np.broadcast_to(
                    np.asarray(np.nan, dtype=storage_dtype), frame_shape,
                )
            yield value

    _write_project_npy(
        npz, name, (len(results), *frame_shape), storage_dtype, frames(),
    )


def _write_project_affine_fields(npz, results, names, *, dtype=None):
    for name in names:
        _write_project_result_field(
            npz, name, results, dtype=dtype, fill_missing=True,
        )
    _write_project_npy(
        npz, "strain_from_affine", (len(results),), np.bool_,
        (np.asarray(
            bool(getattr(result, "strain_from_affine", False))
            and all(getattr(result, name, None) is not None for name in names),
            dtype=np.bool_,
        ) for result in results),
    )


_REMATCH_ARRAYS = {
    "point_index": (np.dtype("int64"), ()),
    "candidate_uv": (np.dtype("float64"), (2,)),
    "candidate_corr": (np.dtype("float64"), ()),
    "candidate_affine": (np.dtype("float64"), (4,)),
    "candidate_rank": (np.dtype("uint8"), ()),
    "score_gain": (np.dtype("float64"), ()),
    "separated_gap": (np.dtype("float64"), ()),
}

_REMATCH_V2_ARRAYS = {
    **{name: value for name, value in _REMATCH_ARRAYS.items()
       if name not in ("candidate_rank", "separated_gap")},
    "candidate_rank": (np.dtype("int32"), ()),
    "candidate_slot": (np.dtype("uint8"), ()),
    "seed_kind": (np.dtype("uint8"), ()),
    "seed_uv": (np.dtype("float64"), (2,)),
}

_REMATCH_V3_ARRAYS = {
    **{name: value for name, value in _REMATCH_ARRAYS.items()
       if name not in ("score_gain", "separated_gap")},
    "original_corr": (np.dtype("float64"), ()),
    "original_valid": (np.dtype("uint8"), ()),
}
_REMATCH_V3_PROCESSED_ARRAYS = {
    "processed_index": (np.dtype("int64"), ()),
    "reference_xy": (np.dtype("float64"), (2,)),
}


def _rematch_array_specs(schema):
    return {1: _REMATCH_ARRAYS, 2: _REMATCH_V2_ARRAYS,
            3: _REMATCH_V3_ARRAYS}[schema]


def _update_evidence_digest(digest, evidence):
    """Cover all candidate arrays and settings with unambiguous typed bytes."""
    for name in sorted(evidence):
        digest.update(name.encode("utf-8") + b"\0")
        value = evidence[name]
        if isinstance(value, np.ndarray):
            canonical = np.ascontiguousarray(value)
            header = [canonical.dtype.str, list(canonical.shape)]
            digest.update(json.dumps(header, separators=(",", ":")).encode("ascii") + b"\0")
            digest.update(canonical.tobytes(order="C"))
        else:
            digest.update(json.dumps(
                value, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            ).encode("utf-8") + b"\0")


def _rematch_evidence_digest(evidence):
    digest = hashlib.sha256(b"shinari/rematch-evidence/3\0")
    _update_evidence_digest(digest, evidence)
    return digest.hexdigest()


def _valid_correction_source(value, shape):
    """Do not reinterpret unknown provenance codes or lossy numeric casts."""
    if value is None:
        return None
    array = np.asarray(value)
    if (array.dtype != np.dtype("uint8") or array.shape != tuple(shape)
            or np.any(array > 3)):
        raise ValueError("invalid correction-source shape, dtype, or code")
    return array


def _write_correction_sources(npz, results, *, force=False):
    sources = [
        _valid_correction_source(getattr(r, "correction_source", None), r.u.shape)
        for r in results
    ]
    if not force and not any(value is not None for value in sources):
        return
    shape = results[0].u.shape
    if any(r.u.shape != shape for r in results):
        raise ValueError("correction-source frame grids do not match")
    _write_project_npy(
        npz, "correction_source_present", (len(results),), np.bool_,
        (np.asarray(value is not None, dtype=np.bool_) for value in sources),
    )
    _write_project_npy(
        npz, "correction_source", (len(results), *shape), np.uint8,
        (value if value is not None else np.broadcast_to(
            np.uint8(0), shape) for value in sources),
    )


def _read_correction_sources(data, shape, *, required=False):
    if "correction_source" not in data.files:
        if required or "correction_source_present" in data.files:
            raise ValueError("correction-source presence without values")
        return [None] * shape[0]
    array = _valid_correction_source(data["correction_source"], shape)
    present = np.asarray(data["correction_source_present"])
    if present.dtype != np.dtype("bool") or present.shape != (shape[0],):
        raise ValueError("invalid correction-source presence mask")
    return [array[i] if present[i] else None for i in range(shape[0])]


def _project_rematch_evidence(results):
    """Validate optional evidence without modifying any raw result."""
    from .correlation_rematch import validate_evidence
    evidence = []
    for result in results:
        value = getattr(result, "rematch_evidence", None)
        if value is not None and not validate_evidence(value, result):
            logger.warning("Discarding stale/invalid rematch evidence at save")
            value = None
        evidence.append(value)
    return evidence


def _write_rematch_evidence(npz, evidence, *, schema=1):
    arrays = _rematch_array_specs(schema)
    counts = [len(value["point_index"]) if value is not None else 0
              for value in evidence]
    offsets = np.empty(len(evidence) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    _write_project_npy(npz, "frame_offsets", offsets.shape, offsets.dtype, (offsets,))
    _write_project_npy(
        npz, "frame_present", (len(evidence),), np.bool_,
        (np.asarray(value is not None, dtype=np.bool_) for value in evidence),
    )
    _write_project_npy(
        npz, "source_digest", (len(evidence), 32), np.uint8,
        (np.frombuffer(bytes.fromhex(value["source_digest"]), dtype=np.uint8)
         if value is not None else np.zeros(32, dtype=np.uint8)
         for value in evidence),
    )
    for name, (dtype, tail) in arrays.items():
        _write_project_npy(
            npz, name, (int(offsets[-1]), *tail), dtype,
            (value[name] for value in evidence if value is not None),
        )
    if schema == 3:
        counts = [len(value["processed_index"]) if value is not None else 0
                  for value in evidence]
        processed_offsets = np.empty(len(evidence) + 1, dtype=np.int64)
        processed_offsets[0] = 0
        np.cumsum(counts, out=processed_offsets[1:])
        _write_project_npy(npz, "processed_offsets", processed_offsets.shape,
                           processed_offsets.dtype, (processed_offsets,))
        for name, (dtype, tail) in _REMATCH_V3_PROCESSED_ARRAYS.items():
            _write_project_npy(
                npz, name, (int(processed_offsets[-1]), *tail), dtype,
                (value[name] for value in evidence if value is not None),
            )


def _bounded_rematch_payload(zf, member, frames, arrays, maximum_rows, *,
                             processed_arrays=None, maximum_processed=0):
    """Check sparse bounds before NumPy allocates from untrusted NPY headers."""
    row_bytes = sum(dtype.itemsize * int(np.prod(tail or (1,)))
                    for dtype, tail in arrays.values())
    processed_arrays = processed_arrays or {}
    processed_bytes = sum(dtype.itemsize * int(np.prod(tail or (1,)))
                          for dtype, tail in processed_arrays.values())
    maximum_bytes = (65536 + maximum_rows * row_bytes + frames * 41 + 8
                     + maximum_processed * processed_bytes
                     + (8 * (frames + 1) if processed_arrays else 0))
    if zf.getinfo(member).file_size > maximum_bytes:
        raise ValueError("rematch payload exceeds sparse storage bound")
    payload = zf.read(member)
    headers = {
        "frame_present": (np.dtype("bool"), (frames,)),
        "frame_offsets": (np.dtype("int64"), (frames + 1,)),
        "source_digest": (np.dtype("uint8"), (frames, 32)),
    }
    if processed_arrays:
        headers["processed_offsets"] = (np.dtype("int64"), (frames + 1,))
    with zipfile.ZipFile(_io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        if (len({info.filename for info in entries}) != len(entries)
                or {info.filename for info in entries}
                != {name + ".npy" for name in (*headers, *arrays, *processed_arrays)}
                or sum(info.file_size for info in entries) > maximum_bytes):
            raise ValueError("rematch inner archive exceeds sparse storage bound")
        for name in (*headers, *arrays, *processed_arrays):
            with archive.open(name + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("unsupported rematch NPY header")
                if name in headers:
                    expected_dtype, expected_shape = headers[name]
                    valid_shape = shape == expected_shape
                else:
                    specs = processed_arrays if name in processed_arrays else arrays
                    limit = maximum_processed if name in processed_arrays else maximum_rows
                    expected_dtype, tail = specs[name]
                    valid_shape = (len(shape) == 1 + len(tail)
                                   and shape[1:] == tail
                                   and type(shape[0]) is int
                                   and 0 <= shape[0] <= limit)
                if dtype != expected_dtype or not valid_shape or fortran:
                    raise ValueError("invalid rematch candidate header shape/dtype")
                expected_bytes = dtype.itemsize * math.prod(shape)
                if archive.getinfo(name + ".npy").file_size - stream.tell() != expected_bytes:
                    raise ValueError("invalid rematch NPY payload length")
    return payload


def _read_rematch_evidence(zf, member, meta, results, *, schema=1,
                           claimed_frames=None):
    """A damaged optional member must never make the raw analysis unreadable."""
    from .correlation_rematch import validate_evidence
    valid = True
    try:
        if not isinstance(meta, dict):
            raise ValueError("invalid rematch metadata")
        frames_meta = meta["frames"]
        if (type(meta.get("schema")) is not int or meta["schema"] != schema
                or not isinstance(frames_meta, list)
                or len(frames_meta) != len(results)):
            raise ValueError("invalid rematch metadata schema/frame count")
        array_specs = _rematch_array_specs(schema)
        point_counts = np.asarray([result.correlation.size for result in results], dtype=np.int64)
        row_limits = (point_counts if schema == 3 else
                      np.minimum(point_counts, 128) * (5 if schema == 2 else 1))
        maximum_rows = int(sum(int(count) for count in row_limits))
        processed_specs = _REMATCH_V3_PROCESSED_ARRAYS if schema == 3 else {}
        payload = _bounded_rematch_payload(
            zf, member, len(results), array_specs, maximum_rows,
            processed_arrays=processed_specs,
            maximum_processed=int(sum(int(count) for count in point_counts)),
        )
        with np.load(_io.BytesIO(payload), allow_pickle=False) as data:
            present = np.asarray(data["frame_present"])
            offsets = np.asarray(data["frame_offsets"])
            digests = np.asarray(data["source_digest"])
            n = len(results)
            if (present.dtype != np.dtype("bool") or present.shape != (n,)
                    or offsets.dtype != np.dtype("int64")
                    or offsets.shape != (n + 1,)
                    or offsets[0] != 0 or np.any(offsets < 0)
                    or np.any(offsets > maximum_rows)
                    or np.any(np.diff(offsets) < 0)
                    or np.any(np.diff(offsets) > row_limits)
                    or digests.dtype != np.dtype("uint8")
                    or digests.shape != (n, 32)
                    or np.any(np.diff(offsets)[~present] != 0)):
                raise ValueError("invalid rematch presence, offsets, or digest")
            arrays = {}
            for name, (dtype, tail) in array_specs.items():
                array = np.asarray(data[name])
                if array.dtype != dtype or array.shape != (int(offsets[-1]), *tail):
                    raise ValueError("invalid rematch candidate shape/dtype")
                arrays[name] = array
            processed_offsets = None
            processed_arrays = {}
            if schema == 3:
                processed_offsets = np.asarray(data["processed_offsets"])
                if (processed_offsets.dtype != np.dtype("int64")
                        or processed_offsets.shape != (n + 1,)
                        or processed_offsets[0] != 0
                        or np.any(processed_offsets < 0)
                        or np.any(processed_offsets > int(point_counts.sum()))
                        or np.any(np.diff(processed_offsets) < 0)
                        or np.any(np.diff(processed_offsets) > point_counts)
                        or np.any(np.diff(processed_offsets)[~present] != 0)):
                    raise ValueError("invalid rematch processed offsets")
                for name, (dtype, tail) in processed_specs.items():
                    array = np.asarray(data[name])
                    if array.dtype != dtype or array.shape != (int(processed_offsets[-1]), *tail):
                        raise ValueError("invalid rematch processed shape/dtype")
                    processed_arrays[name] = array
        if claimed_frames is None:
            claimed_frames = set()
        for i, result in enumerate(results):
            if not present[i]:
                if frames_meta[i] is not None or np.any(digests[i]):
                    raise ValueError("absent rematch frame has metadata or source digest")
                continue
            try:
                if i in claimed_frames:
                    result.rematch_evidence = None
                    raise ValueError("conflicting rematch members for one frame")
                claimed_frames.add(i)
                frame_meta = frames_meta[i]
                value = {
                    "schema": schema,
                    "source_digest": digests[i].tobytes().hex(),
                    "grid_shape": frame_meta["grid_shape"],
                    "metadata": frame_meta["metadata"],
                    **{name: array[offsets[i]:offsets[i + 1]]
                       for name, array in arrays.items()},
                }
                if schema == 3:
                    value.update({
                        name: array[processed_offsets[i]:processed_offsets[i + 1]]
                        for name, array in processed_arrays.items()
                    })
                    if frame_meta.get("evidence_digest") != _rematch_evidence_digest(value):
                        raise ValueError("rematch evidence checksum mismatch")
                if not validate_evidence(value, result):
                    raise ValueError("invalid/stale rematch frame evidence")
                if getattr(result, "rematch_evidence", None) is not None:
                    raise ValueError("conflicting rematch members for one frame")
                result.rematch_evidence = value
            except MemoryError:
                raise
            except Exception as exc:
                valid = False
                logger.warning("Discarding rematch frame %d: %s", i, exc)
        return valid
    except MemoryError:
        raise
    except Exception as exc:
        logger.warning("Discarding optional rematch evidence: %s", exc)
        return False


def _cache_needs_rematch_state(cache, raw, evidence):
    if not cache:
        return False
    return (any(value is not None for value in evidence)
            or any(getattr(r, "rematch_evidence", None) is not None for r in (raw or ()))
            or any(getattr(r, "correction_source", None) is not None for r in cache)
            or (bool(raw) and len(cache) == len(raw) and any(
                not np.array_equal(a.correlation, b.correlation, equal_nan=True)
                for a, b in zip(cache, raw))))


def rematch_cache_provenance(results, *, required=False):
    """Bind a newly computed cache to its ordered raw/evidence inputs.

    This describes the producer's input; saving an old cache must never create
    this record on its behalf. Plain raw-only caches retain their old context.
    Candidate evidence and derived correction output have separate policies;
    neither is a reverse certificate for a previously computed cache.
    """
    from .correlation_rematch import POLICY_ID, source_digest
    from .correction import CORRECTION_OUTPUT_POLICY_ID

    if not required and not any(
            getattr(result, "rematch_evidence", None) is not None
            or getattr(result, "correction_source", None) is not None
            for result in results):
        return None
    digest = hashlib.sha256(b"shinari/rematch-cache-input/1\0")
    digest.update(str(len(results)).encode("ascii") + b"\0")
    for result in results:
        digest.update(bytes.fromhex(source_digest(result)))
        digest.update(bytes([bool(getattr(result, "strain_from_affine", False))]))
        source = getattr(result, "correction_source", None)
        digest.update(b"none\0" if source is None else
                      np.asarray(source, dtype=np.uint8).tobytes(order="C"))
        evidence = getattr(result, "rematch_evidence", None)
        if evidence is None:
            digest.update(b"no-evidence\0")
            continue
        _update_evidence_digest(digest, evidence)
    return {"binding_schema": 1, "policy_id": POLICY_ID,
            "correction_output_policy_id": CORRECTION_OUTPUT_POLICY_ID,
            "input_digest": digest.hexdigest()}


def _rematch_cache_provenance_matches(metadata, expected):
    """Missing historical provenance cannot authorize a current-policy cache."""
    context = metadata.get("worker_context")
    return (isinstance(context, dict)
            and context.get("rematch_input") == expected)


def _rematch_cache_correction_policy_changed(metadata, expected):
    """Identify only a known policy-only mismatch, without reading a rejected cache.

    This explains the existing rejection; it is not a cache-integrity diagnosis
    and never authorizes reuse of old derived values.
    """
    context = metadata.get("worker_context")
    stored = context.get("rematch_input") if isinstance(context, dict) else None
    key = "correction_output_policy_id"
    if not isinstance(stored, dict) or not isinstance(expected, dict) or key not in expected:
        return False
    return (stored.get(key) != expected[key]
            and {name: value for name, value in stored.items() if name != key}
            == {name: value for name, value in expected.items() if name != key})


def _spot_tiff_description_summary(tif_path: Path, page_indices: Sequence[int] = (0,)) -> List[Dict[str, Any]]:
    """Read TIFF ImageDescription JSON on selected pages without decoding pixel data."""
    out: List[Dict[str, Any]] = []
    try:
        import tifffile  # type: ignore

        with tifffile.TiffFile(str(tif_path)) as tif:
            n_pages = len(tif.pages)
            for idx in page_indices:
                if not (0 <= idx < n_pages):
                    continue
                raw = tif.pages[idx].description or ""
                if not raw:
                    continue
                try:
                    desc = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if isinstance(desc, dict):
                    item: Dict[str, Any] = {"name": tif_path.name}
                    if len(page_indices) > 1:
                        item["page"] = int(idx)
                    for key in ("method", "source_TIFF", "phase", "source_name", "temporal_first", "temporal_last"):
                        if key in desc:
                            item[key] = desc[key]
                    if len(item) > 1:
                        out.append(item)
    except Exception:
        return []
    return out


def _build_source_frame_provenance(source_path: str, source_mode: str) -> Optional[Dict[str, Any]]:
    """Build compact RLE filename & spot TIFF metadata provenance without reading pixels."""
    if not source_path:
        return None
    p = Path(source_path)
    try:
        if not p.exists():
            return None
        if p.is_dir():
            exts = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg")
            files = sorted(
                (f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts),
                key=_natural_filename_key,
            )
            if not files:
                return None
            runs: List[Dict[str, Any]] = []
            non_integer_flagged = False
            pat = re.compile(r"^(.*?)(\d+)(\.[^.]+)$")
            for f in files:
                m = pat.fullmatch(f.name)
                if m is None:
                    non_integer_flagged = True
                    runs.append({"non_integer_name": f.name})
                    continue
                prefix, digits_str, suffix = m.group(1), m.group(2), m.group(3)
                digits = len(digits_str)
                val = int(digits_str)
                if (
                    runs
                    and "prefix" in runs[-1]
                    and runs[-1]["prefix"] == prefix
                    and runs[-1]["suffix"] == suffix
                    and runs[-1]["digits"] == digits
                    and runs[-1]["start"] + runs[-1]["count"] == val
                ):
                    runs[-1]["count"] += 1
                else:
                    runs.append({
                        "prefix": prefix,
                        "suffix": suffix,
                        "digits": digits,
                        "start": val,
                        "count": 1,
                    })
            n_files = len(files)
            sample_positions = sorted({0, n_files // 4, n_files // 2, (3 * n_files) // 4, n_files - 1})
            spots: List[Dict[str, Any]] = []
            for pos in sample_positions[:5]:
                if files[pos].suffix.lower() in (".tif", ".tiff"):
                    spots.extend(_spot_tiff_description_summary(files[pos]))
            prov: Dict[str, Any] = {
                "schema": 1,
                "source_mode": str(source_mode or "folder"),
                "n_files": n_files,
                "runs": runs,
                "has_non_integer_names": non_integer_flagged,
            }
            if spots:
                prov["spot_tiff_descriptions"] = spots
            pm_file = p / ".shinari_preprocess_manifest.json"
            if pm_file.is_file():
                try:
                    pm = json.loads(pm_file.read_text(encoding="utf-8"))
                    if isinstance(pm, dict) and pm.get("recipe_id"):
                        prov["preprocess_recipe_id"] = str(pm["recipe_id"])
                except Exception:
                    pass
            return prov
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
            import tifffile  # type: ignore

            with tifffile.TiffFile(str(p)) as tif:
                n_pages = len(tif.pages)
            sample_pages = sorted({0, n_pages // 4, n_pages // 2, (3 * n_pages) // 4, max(0, n_pages - 1)}) if n_pages else []
            spots = _spot_tiff_description_summary(p, sample_pages[:5]) if sample_pages else []
            prov = {
                "schema": 1,
                "source_mode": str(source_mode or "multipage_tif"),
                "n_pages": n_pages,
            }
            if spots:
                prov["spot_tiff_descriptions"] = spots
            return prov
    except Exception:
        return None
    return None


class ProjectFile:
    """
    Saves/restores a project in `.dicproj` format (a zip archive).

    A single `.dicproj` bundles the following::

        project.dicproj
        ├── project.json   : metadata + GUI preset dict + tfilter_meta
        ├── results.npz    : full-frame results (optional)
        ├── rematch.npz / rematch_v2.npz / rematch_v3.npz : bounded sparse image-rematching evidence of schema 1 / 2 / 3 (optional)
        ├── tfilter.npz    : consistent time-domain-filtered result state (optional)
        ├── temporal_p.npz : complete correlation-confidence temporal state (optional)
        ├── tfilter_rematch.npz / temporal_p_rematch.npz : caches with input quality
        ├── strain.npz     : finite strain and in-plane Jacobian (optional, float32)
        └── reference.npz  : exact analysis reference image (optional)

    Structure of `project.json`::

        {
          "version": "1.10",
          "source_path": "path/to/video.avi",
          "source_mode": "video" | "folder" | "multipage_tif",
          "created_at": "2026-04-27T16:00:00",
          "n_frames": 100,
          "preset": {
              ...analysis settings...,
              "display_view": {    # optional; older projects have none
                  "color_limit_overrides": {    # the ranges the user typed
                      "exx": [min, max]         # older views have none
                  },
                  # Before 1.15.1: "color_range_mode" and "color_range" too;
                  # a "manual" range is read as the shown field's.
                  "opacity_percent": 60,
                  "correlation_threshold": 0.5,
                  "frame": 10      # absolute source frame number
              }
          },
          "tfilter_meta": {
              ...cache-validity keys...,
              "numeric_dtype": "float32",
              "float32_fields": [...the fields actually stored...],
              "boolean_fields": ["strain_from_affine"] or []
          },
          "temporal_integration_meta": { ...integration settings... },
          "strain_meta": { "measure":..., "params_key":[...], ... },
          "rematch_meta" / "rematch_v2_meta" / "rematch_v3_meta":
              { "schema": 1 / 2 / 3, "frames": [...] }   # optional
        }

    `version` identifies the project-file format, not the product release.
    The writer stores every `.npz` member uncompressed in the outer ZIP. Since
    v1.13 the NPY arrays inside them are stored too, each starting on a
    64-byte file offset, so a large project is mapped without inflating
    (`reference.npz` keeps deflated arrays). Older projects with deflated
    outer members or deflated arrays are read as before.
    `results.npz` contains u/v/exx/eyy/exy/correlation/grid_x/grid_y and,
    when available, four local analytical-gradient fields (IC-GN affine or
    muDIC B-spline; legacy names start with `affine_`) plus a per-frame
    `strain_from_affine` flag. Progressive matching results may additionally
    contain `progressive_subset_size`, the per-point subset side length that
    supplied the returned displacement.  Preserving those optional fields is
    required so changing strain measure or reopening a project does not
    silently lose the result provenance.

    Array shapes below use T frames and an H-row by W-column subset grid.
    `inplane_jacobian` is the determinant of the in-plane deformation gradient.
    `tfilter.npz` holds a consistent result state after time-domain filtering::
        - exx, eyy, exy, u, v, grid_x, grid_y, inplane_jacobian
          (each (T, H, W) float32)
        - when local affine gradients are available: affine_dudx,
          affine_dudy, affine_dvdx, affine_dvdy (float32) and the per-frame
          strain_from_affine flag (bool)
        - stores the absolute post-filter values, not a diff from the original results
        - legacy caches omit correlation and reuse the raw image-match quality
        - caches associated with rematching use the new *_rematch.npz names,
          retain their input correlation without downcasting, and store uint8
          correction_source plus a per-frame presence mask. Old readers ignore
          these caches instead of mixing their values with raw correlation
        - legacy caches containing only exx/eyy/exy are discarded on load.
          Combining those fields with raw displacement/grid data would give a
          physically inconsistent result and is therefore not a safe fallback

    `strain.npz` is an instant-display cache of the finite strain (selected
    measure)::
        - exx, eyy, exy, inplane_jacobian (each (T, H, W) float32), derived
          from the raw displacement or saved local displacement gradients
        - saved to avoid recomputation on reopen. Validity is determined GUI-side
          by matching project.json's strain_meta (measure + params_key) against the
          current GUI values
        - raw arrays in results.npz retain their common NumPy field dtype;
          their storage is not restricted to float32
        - correction/filter display modes use their own derived state

    Usage::

        ProjectFile.save("my.dicproj", preset=preset_dict, results=res_list,
                         tfilter_results=cache_list,
                         tfilter_meta={"params_key": (...)},
                         source_path=str(loader.source_path), source_mode=loader.mode)
        data = ProjectFile.load("my.dicproj")
        # data.preset, data.results, data.source_path
        # data.tfilter_results, data.tfilter_meta
    """

    EXTENSION = ".dicproj"
    VERSION = "1.10"   # Project-file format version; not the product version.

    PROJECT_NAME = "project.json"
    RESULTS_NAME = "results.npz"
    TFILTER_NAME = "tfilter.npz"
    TEMPORAL_INTEGRATION_NAME = "temporal_p.npz"
    REMATCH_NAME = "rematch.npz"
    REMATCH_V2_NAME = "rematch_v2.npz"
    REMATCH_V3_NAME = "rematch_v3.npz"
    TFILTER_REMATCH_NAME = "tfilter_rematch.npz"
    TEMPORAL_INTEGRATION_REMATCH_NAME = "temporal_p_rematch.npz"
    STRAIN_NAME = "strain.npz"    # Optional float32 strain and Jacobian cache.
    REFERENCE_NAME = "reference.npz"  # exact analysis reference (optional)

    # Filter-cache field names are also recorded in project.json/tfilter_meta
    # so readers can inspect the schema without opening the NumPy archive.
    TFILTER_BASE_FLOAT32_FIELDS = (
        "exx", "eyy", "exy", "u", "v", "grid_x", "grid_y",
        "inplane_jacobian",
    )
    TFILTER_AFFINE_FLOAT32_FIELDS = (
        "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
    )

    @classmethod
    def save(
        cls,
        path: str,
        *,
        preset: Dict[str, Any],
        results: Optional[List[DICResult]] = None,
        tfilter_results: Optional[List[DICResult]] = None,
        tfilter_meta: Optional[Dict[str, Any]] = None,
        temporal_integration_results: Optional[List[DICResult]] = None,
        temporal_integration_meta: Optional[Dict[str, Any]] = None,
        strain_results: Optional[List[DICResult]] = None,
        strain_meta: Optional[Dict[str, Any]] = None,
        source_path: str = "",
        source_mode: str = "",
        reference_frame: Optional[np.ndarray] = None,
        analysis_reference_frame: Optional[np.ndarray] = None,
    ) -> Path:
        """Write the project to a `.dicproj` zip and return the written path.

        Parameters
        ----------
        tfilter_results : List[DICResult] or None
            Cache of time-domain-filtered results. If given, bundled as
            ``tfilter.npz`` (or ``tfilter_rematch.npz`` when input quality and
            provenance must be preserved), with these fields stored in float32:
            strain, displacement, tracked grid coordinates, in-plane Jacobian,
            and optional local affine gradients. If None, not bundled (the user
            will need to recompute on the next load).
        tfilter_meta : dict or None
            Metadata used to validate the cache on restore (e.g. a hash of the
            filter parameters). Saved in the ``tfilter_meta`` field of
            ``project.json``.
        temporal_integration_results : List[DICResult] or None
            Results obtained by combining multiple times with correlation
            confidence. They are stored independently from the ordinary filter
            as ``temporal_p.npz``, or ``temporal_p_rematch.npz`` when input-match
            quality/provenance must be preserved. Only legacy caches reuse raw
            correlation; new caches retain the actual integration input quality.
        temporal_integration_meta : dict or None
            Processing metadata, including the time window, cutoff frequency,
            and confidence-weighting model, saved with the integration result.
        strain_results : List[DICResult] or None
            Full-frame cache of the finite strain (selected measure). If given,
            bundled as ``strain.npz`` with exx/eyy/exy and the in-plane
            Jacobian in float32. If None, the cache is not bundled.
        strain_meta : dict or None
            Metadata used to validate the finite-strain cache (``measure`` and
            ``params_key`` etc.). Saved in the ``strain_meta`` field of
            ``project.json``.
        """
        out_path = Path(path)
        if out_path.suffix.lower() != cls.EXTENSION:
            out_path = Path(str(out_path) + cls.EXTENSION)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if temporal_integration_results:
            if not results:
                raise ValueError(
                    "temporal integration cache requires raw results for "
                    "correlation provenance"
                )
            if len(temporal_integration_results) != len(results):
                raise ValueError(
                    "temporal integration frame count must match raw results"
                )
            for index, (raw, integrated) in enumerate(zip(
                    results, temporal_integration_results)):
                if integrated.strain_from_affine:
                    raise ValueError(f"temporal integration requires grid strain at frame {index}")
                raw_shape = np.asarray(raw.u).shape
                integrated_fields = (
                    integrated.u, integrated.v,
                    integrated.exx, integrated.eyy, integrated.exy,
                    integrated.grid_x, integrated.grid_y,
                )
                if any(np.asarray(field).shape != raw_shape
                       for field in integrated_fields):
                    raise ValueError(
                        "temporal integration grid shape does not match raw "
                        f"results at frame {index}"
                    )

        affine_names = cls.TFILTER_AFFINE_FLOAT32_FIELDS
        tfilter_has_affine = bool(tfilter_results) and any(
            getattr(r, name, None) is not None
            for r in (tfilter_results or ()) for name in affine_names
        )
        rematch_evidence = _project_rematch_evidence(results or ())
        rematch_v1 = [value if value is not None and value["schema"] == 1
                      else None for value in rematch_evidence]
        rematch_v2 = [value if value is not None and value["schema"] == 2
                      else None for value in rematch_evidence]
        rematch_v3 = [value if value is not None and value["schema"] == 3
                      else None for value in rematch_evidence]
        tfilter_rematch = _cache_needs_rematch_state(
            tfilter_results, results, rematch_evidence,
        )
        p_rematch = _cache_needs_rematch_state(
            temporal_integration_results, results, rematch_evidence,
        )
        tfilter_member = (cls.TFILTER_REMATCH_NAME if tfilter_rematch
                          else cls.TFILTER_NAME)
        p_member = (cls.TEMPORAL_INTEGRATION_REMATCH_NAME if p_rematch
                    else cls.TEMPORAL_INTEGRATION_NAME)

        meta_payload: Dict[str, Any] = {
            "version": cls.VERSION,
            "source_path": str(source_path or ""),
            "source_mode": str(source_mode or ""),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "n_frames": len(results) if results else 0,
            "preset": dict(preset),
        }
        source_prov = _build_source_frame_provenance(str(source_path or ""), str(source_mode or ""))
        if source_prov is not None:
            meta_payload["source_frame_provenance"] = source_prov
        if any(value is not None for value in rematch_evidence):
            # Keep a schema1 marker even for newer-schema-only projects. Old readers
            # use this key to reject quality-less legacy temporal caches; None
            # frames are a presence guard, never fabricated schema1 candidates.
            meta_payload["rematch_meta"] = {
                "schema": 1,
                "frames": [
                    {"grid_shape": list(value["grid_shape"]),
                     "metadata": value["metadata"]}
                    if value is not None else None
                    for value in rematch_v1
                ],
            }
        if any(value is not None for value in rematch_v2):
            meta_payload["rematch_v2_meta"] = {
                "schema": 2,
                "frames": [
                    {"grid_shape": list(value["grid_shape"]),
                     "metadata": value["metadata"]}
                    if value is not None else None
                    for value in rematch_v2
                ],
            }
        if any(value is not None for value in rematch_v3):
            meta_payload["rematch_v3_meta"] = {
                "schema": 3,
                "frames": [
                    {"grid_shape": list(value["grid_shape"]),
                     "metadata": value["metadata"],
                     "evidence_digest": _rematch_evidence_digest(value)}
                    if value is not None else None
                    for value in rematch_v3
                ],
            }
        if tfilter_results:
            # Keep the caller-provided validity keys, then add keys describing
            # the payload actually written.  Without filtered results,
            # tfilter_meta is not written.
            cache_meta = dict(_json_serializable(tfilter_meta or {}))
            # Remove pre-v1.5 summary keys that described the obsolete
            # strain-only float16 cache.  Leaving them beside the new schema
            # would make project.json internally contradictory.
            cache_meta.pop("fields", None)
            cache_meta.pop("dtype", None)
            float32_fields = list(cls.TFILTER_BASE_FLOAT32_FIELDS)
            boolean_fields: List[str] = []
            if tfilter_has_affine:
                float32_fields.extend(cls.TFILTER_AFFINE_FLOAT32_FIELDS)
                boolean_fields.append("strain_from_affine")
            cache_meta.update({
                "storage_schema": "complete_result_state_v1.5",
                "numeric_dtype": "float32",
                "float32_fields": float32_fields,
                "boolean_fields": boolean_fields,
                "stored_fields": float32_fields + boolean_fields,
                "correlation_source": cls.RESULTS_NAME,
            })
            if tfilter_rematch:
                cache_meta.update({
                    "storage_schema": "complete_result_state_rematch_v1",
                    "correlation_source": tfilter_member,
                    "correlation_dtype": str(np.result_type(*[
                        np.asarray(r.correlation).dtype for r in tfilter_results
                    ])),
                    "uint8_fields": ["correction_source"],
                    "boolean_fields": boolean_fields + ["correction_source_present"],
                    "stored_fields": cache_meta["stored_fields"] + [
                        "correlation", "correction_source",
                        "correction_source_present",
                    ],
                })
            meta_payload["tfilter_meta"] = cache_meta
            meta_payload["tfilter_n_frames"] = (
                len(tfilter_results) if tfilter_results else 0
            )
        if temporal_integration_results:
            p_meta = dict(_json_serializable(temporal_integration_meta or {}))
            p_meta.update({
                "strain_source": "grid",
                "storage_schema": "complete_result_state_v1",
                "numeric_dtype": "float32",
                "stored_fields": [
                    "exx", "eyy", "exy", "u", "v", "grid_x", "grid_y",
                    "inplane_jacobian", "inplane_jacobian_present",
                ],
                "correlation_source": cls.RESULTS_NAME,
            })
            if p_rematch:
                p_meta.update({
                    "storage_schema": "complete_result_state_rematch_v1",
                    "correlation_source": p_member,
                    "correlation_dtype": str(np.result_type(*[
                        np.asarray(r.correlation).dtype
                        for r in temporal_integration_results
                    ])),
                    "uint8_fields": ["correction_source"],
                    "boolean_fields": ["inplane_jacobian_present", "correction_source_present"],
                    "stored_fields": p_meta["stored_fields"] + [
                        "correlation", "correction_source",
                        "correction_source_present",
                    ],
                })
            meta_payload["temporal_integration_meta"] = p_meta
            meta_payload["temporal_integration_n_frames"] = len(
                temporal_integration_results
            )
        if strain_meta is not None:
            # Finite-strain cache metadata (measure + params_key etc.)
            meta_payload["strain_meta"] = _json_serializable(strain_meta)
            meta_payload["strain_n_frames"] = (
                len(strain_results) if strain_results else 0
            )

        # Write and close a unique sibling ZIP before replacing the target.
        # A write failure leaves the existing project untouched. Nested NPZ
        # members are streamed in chunks without duplicating the full series.
        tmp_path = _create_project_temp_path(out_path)
        try:
            with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    cls.PROJECT_NAME,
                    json.dumps(meta_payload, ensure_ascii=False, indent=2),
                )

                if analysis_reference_frame is not None and reference_frame is None:
                    raise ValueError("analysis_reference_frame requires reference_frame")
                if reference_frame is not None:
                    reference = np.asarray(reference_frame)
                    if (reference.ndim not in (2, 3) or reference.size == 0
                            or reference.dtype.hasobject):
                        raise ValueError(
                            "reference_frame must be a non-empty numeric 2-D or 3-D array"
                        )
                    analysis_reference = None
                    if analysis_reference_frame is not None:
                        analysis_reference = np.asarray(analysis_reference_frame)
                        if (analysis_reference.ndim not in (2, 3)
                                or analysis_reference.size == 0
                                or analysis_reference.dtype.hasobject):
                            raise ValueError(
                                "analysis_reference_frame must be a non-empty numeric 2-D or 3-D array"
                            )
                        if analysis_reference.shape[:2] != reference.shape[:2]:
                            raise ValueError("analysis and display reference sizes differ")
                    # A small image: its deflated member is kept as before.
                    with _project_npz_member(
                            zf, cls.REFERENCE_NAME,
                            compression=zipfile.ZIP_DEFLATED) as npz:
                        _write_project_npy(
                            npz, "reference_frame", reference.shape,
                            reference.dtype, (reference,),
                        )
                        if analysis_reference is not None:
                            _write_project_npy(
                                npz, "analysis_reference_frame", analysis_reference.shape,
                                analysis_reference.dtype, (analysis_reference,),
                            )

                if results:
                    subset_maps = [
                        getattr(r, "progressive_subset_size", None)
                        for r in results
                    ]
                    if any(value is not None for value in subset_maps):
                        if not all(value is not None for value in subset_maps):
                            raise ValueError(
                                "progressive_subset_size must be present on every "
                                "result frame or absent from all frames"
                            )
                        max_subset_size = np.iinfo(np.uint32).max
                        for result, value in zip(results, subset_maps):
                            subset_map = np.asarray(value)
                            if subset_map.shape != result.u.shape:
                                raise ValueError(
                                    "progressive_subset_size shape must match the "
                                    "result grid"
                                )
                            if not np.issubdtype(subset_map.dtype, np.integer):
                                raise ValueError(
                                    "progressive_subset_size must contain integers"
                                )
                            if (
                                np.any(subset_map < 0)
                                or np.any(subset_map > max_subset_size)
                            ):
                                raise ValueError(
                                    "progressive_subset_size is outside the uint32 range"
                                )
                    with _project_npz_member(zf, cls.RESULTS_NAME) as npz:
                        for name in (
                            "u", "v", "exx", "eyy", "exy", "correlation",
                            "grid_x", "grid_y",
                        ):
                            _write_project_result_field(npz, name, results)
                        _write_correction_sources(npz, results)
                        if any(value is not None for value in subset_maps):
                            _write_project_result_field(
                                npz, "progressive_subset_size", results,
                                dtype=np.uint32,
                            )
                        if any(r.inplane_jacobian is not None for r in results):
                            _write_project_result_field(
                                npz, "inplane_jacobian", results,
                                fill_missing=True,
                            )
                        if any(
                            getattr(r, name, None) is not None
                            for r in results for name in affine_names
                        ):
                            # Mixed/partial provenance retains NaN placeholders.
                            _write_project_affine_fields(npz, results, affine_names)

                if any(value is not None for value in rematch_v1):
                    with _project_npz_member(zf, cls.REMATCH_NAME) as npz:
                        _write_rematch_evidence(npz, rematch_v1)
                if any(value is not None for value in rematch_v2):
                    with _project_npz_member(zf, cls.REMATCH_V2_NAME) as npz:
                        _write_rematch_evidence(npz, rematch_v2, schema=2)
                if any(value is not None for value in rematch_v3):
                    with _project_npz_member(zf, cls.REMATCH_V3_NAME) as npz:
                        _write_rematch_evidence(npz, rematch_v3, schema=3)

                # Store filtered numeric fields as float32, including local
                # gradients needed to recompute a different strain measure.
                if tfilter_results:
                    with _project_npz_member(zf, tfilter_member) as npz:
                        for name in cls.TFILTER_BASE_FLOAT32_FIELDS:
                            _write_project_result_field(
                                npz, name, tfilter_results, dtype=np.float32,
                                fill_missing=(name == "inplane_jacobian"),
                            )
                        if tfilter_has_affine:
                            _write_project_affine_fields(
                                npz, tfilter_results, affine_names,
                                dtype=np.float32,
                            )
                        if tfilter_rematch:
                            _write_project_result_field(
                                npz, "correlation", tfilter_results,
                            )
                            _write_correction_sources(npz, tfilter_results, force=True)
                    logger.info(
                        "tfilter cache saved: frames=%d, numeric state=float32",
                        len(tfilter_results),
                    )

                # Correlation-confidence temporal integration has different
                # semantics and provenance from the ordinary temporal filter.
                # Keep it in an independent archive member so older readers do
                # not mistake it for a normal filtered result.
                if temporal_integration_results:
                    with _project_npz_member(
                        zf, p_member,
                    ) as npz:
                        for name in cls.TFILTER_BASE_FLOAT32_FIELDS:
                            _write_project_result_field(
                                npz, name, temporal_integration_results,
                                dtype=np.float32,
                                fill_missing=(name == "inplane_jacobian"),
                            )
                        _write_project_npy(
                            npz, "inplane_jacobian_present",
                            (len(temporal_integration_results),), np.bool_,
                            (np.asarray(r.inplane_jacobian is not None, dtype=np.bool_)
                             for r in temporal_integration_results),
                        )
                        if p_rematch:
                            _write_project_result_field(
                                npz, "correlation", temporal_integration_results,
                            )
                            _write_correction_sources(
                                npz, temporal_integration_results, force=True,
                            )
                    logger.info(
                        "temporal integration cache saved: frames=%d",
                        len(temporal_integration_results),
                    )

                # Save finite strain (selected measure) as float32 (avoids
                # recomputation for raw display)
                if strain_results:
                    with _project_npz_member(zf, cls.STRAIN_NAME) as npz:
                        for name in ("exx", "eyy", "exy", "inplane_jacobian"):
                            _write_project_result_field(
                                npz, name, strain_results, dtype=np.float32,
                                fill_missing=(name == "inplane_jacobian"),
                            )
                    logger.info(
                        "strain cache saved: frames=%d, dtype=float32, measure=%s",
                        len(strain_results),
                        (strain_meta or {}).get("measure", "?"),
                    )
            _replace_project_file(tmp_path, out_path)   # atomic, only on success
        except BaseException:
            # Clean up the temp file on failure (the existing out_path is left intact)
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

        logger.info(
            "Project saved: %s (frames=%d, tfilter=%s, "
            "temporal_integration=%s, strain=%s)",
            out_path,
            len(results) if results else 0,
            "yes" if tfilter_results else "no",
            "yes" if temporal_integration_results else "no",
            "yes" if strain_results else "no",
        )
        return out_path

    @classmethod
    def load(cls, path: str, *, progress=None, is_cancelled=None,
             cache_root=None, deferred_check=False) -> ProjectData:
        """Load a project, optionally reporting actual per-stage progress.

        ``progress(done, total, stage)`` counts bytes or restored frames in the
        named stage. Large arrays are read-only views mapped from the project
        file when stored uncompressed (v1.13+), otherwise private writable
        mappings of decoded copies; the interleaved displacements and converted
        dtypes are always private. Array views retain their mappings
        independently of this returned ProjectData object.
        Mapped arrays are not checked against their CRC-32 while loading. With
        ``deferred_check`` the returned ``stored_array_check`` does that later
        (see ProjectData); the caller must start or close it.
        Loading raises ProjectLoadCancelled once ``is_cancelled()`` returns True.
        """
        try:
            return cls._load_with_storage(path, progress=progress,
                                          is_cancelled=is_cancelled,
                                          cache_root=cache_root,
                                          deferred_check=deferred_check)
        except BaseException as exc:
            # A GUI may retain the exception/traceback. Release abandoned local
            # array views before propagating it so Windows can remove mappings.
            traceback.clear_frames(exc.__traceback__)
            raise

    @classmethod
    def _load_with_storage(cls, path, *, progress=None, is_cancelled=None,
                           cache_root=None, deferred_check=False):
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(tr('プロジェクトファイルが見つかりません: {in_path}').format(in_path=in_path))

        with zipfile.ZipFile(in_path, "r") as zf, ProjectReadStorage(
                zf, progress=progress, is_cancelled=is_cancelled,
                cache_root=cache_root, deferred_check=deferred_check) as storage:
            names = set(zf.namelist())

            if cls.PROJECT_NAME not in names:
                raise ValueError(
                    tr('{PROJECT_NAME} が同梱されていない不正な .dicproj です: {in_path}').format(PROJECT_NAME=cls.PROJECT_NAME, in_path=in_path)
                )

            meta = json.loads(zf.read(cls.PROJECT_NAME).decode("utf-8"))
            if not isinstance(meta, dict):
                raise ValueError(tr(
                    "プロジェクトの基本情報を読み取れません。\n"
                    "対応するファイルを選び直すか、元データから作り直してください。"
                ))
            # Normalize the small JSON boundary before expanding results.npz,
            # so that every downstream consumer sees the same narrowly
            # migrated preset. Bad settings never refuse the results here.
            meta = dict(meta)
            preset_readable = isinstance(meta.get("preset", {}), dict)
            meta["preset"] = _normalized_project_preset(
                meta.get("preset", {})
            )

            # Members are requested below in this order; a large project
            # copies the later ones while the earlier ones are decoded.
            tfilter_member = (cls.TFILTER_REMATCH_NAME
                              if cls.TFILTER_REMATCH_NAME in names else cls.TFILTER_NAME)
            tfilter_rematch = tfilter_member == cls.TFILTER_REMATCH_NAME
            p_member = (cls.TEMPORAL_INTEGRATION_REMATCH_NAME
                        if cls.TEMPORAL_INTEGRATION_REMATCH_NAME in names
                        else cls.TEMPORAL_INTEGRATION_NAME)
            p_rematch = p_member == cls.TEMPORAL_INTEGRATION_REMATCH_NAME
            storage.prefetch(zf, [member for member in (
                cls.REFERENCE_NAME, cls.RESULTS_NAME, tfilter_member, p_member,
                cls.STRAIN_NAME) if member in names])

            reference_frame: Optional[np.ndarray] = None
            analysis_reference_frame: Optional[np.ndarray] = None
            if cls.REFERENCE_NAME in names:
                try:
                    with storage.npz(zf, cls.REFERENCE_NAME) as reference_data:
                        for key in ("reference_frame", "analysis_reference_frame"):
                            if key == "analysis_reference_frame" and key not in reference_data:
                                continue
                            try:
                                candidate = np.asarray(reference_data[key])
                                if (candidate.ndim not in (2, 3) or candidate.size == 0
                                        or candidate.dtype.hasobject):
                                    raise ValueError(
                                        "invalid bundled reference-frame shape or dtype"
                                    )
                                if key == "reference_frame":
                                    reference_frame = candidate if storage.mapped else candidate.copy()
                                else:
                                    analysis_reference_frame = candidate if storage.mapped else candidate.copy()
                            except ProjectLoadCancelled:
                                raise
                            except Exception as exc:
                                logger.warning("Failed to restore bundled %s: %s", key, exc)
                except ProjectLoadCancelled:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Failed to restore bundled reference frame: %s", exc
                    )

            results: List[DICResult] = []
            raw_correction_integrity = True
            if cls.RESULTS_NAME in names:
                # Read each NPZ array once. Large projects retain mapped views
                # instead of an archive-sized byte buffer and resident arrays.
                with storage.npz(zf, cls.RESULTS_NAME) as data:
                    u_all = np.asarray(data["u"])
                    v_all = np.asarray(data["v"])
                    exx_all = np.asarray(data["exx"])
                    eyy_all = np.asarray(data["eyy"])
                    exy_all = np.asarray(data["exy"])
                    corr_all = np.asarray(data["correlation"])
                    try:
                        correction_sources = _read_correction_sources(data, u_all.shape)
                    except MemoryError:
                        raise
                    except Exception as exc:
                        logger.warning("Discarding invalid correction provenance: %s", exc)
                        raw_correction_integrity = False
                        correction_sources = [None] * u_all.shape[0]
                    grid_x_all = np.asarray(data["grid_x"])
                    grid_y_all = np.asarray(data["grid_y"])
                    progressive_subset_all = None
                    if "progressive_subset_size" in data.files:
                        try:
                            candidate = np.asarray(data["progressive_subset_size"])
                            valid_integer = np.issubdtype(
                                candidate.dtype, np.integer
                            )
                            valid_range = bool(
                                valid_integer
                                and storage.uint32_range_valid(candidate)
                            )
                            if candidate.shape != u_all.shape or not valid_range:
                                raise ValueError(
                                    "shape, integer type, or value range does not match"
                                )
                            progressive_subset_all = storage.cast(
                                candidate, np.uint32, copy=False
                            )
                        except ProjectLoadCancelled:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "Project progressive subset-size provenance is "
                                "invalid; discarding: %s", exc
                            )
                    jacobian_all = (
                        np.asarray(data["inplane_jacobian"])
                        if "inplane_jacobian" in data.files else None
                    )
                    if (jacobian_all is not None
                            and jacobian_all.shape != u_all.shape):
                        logger.warning(
                            "Project in-plane Jacobian shape does not match; discarding"
                        )
                        jacobian_all = None
                    affine_names = (
                        "affine_dudx", "affine_dudy",
                        "affine_dvdx", "affine_dvdy",
                    )
                    affine_all = None
                    if all(name in data.files for name in affine_names):
                        candidate = tuple(np.asarray(data[name]) for name in affine_names)
                        if all(arr.shape == u_all.shape for arr in candidate):
                            affine_all = candidate
                        else:
                            logger.warning(
                                "Project affine-gradient shapes do not match displacement; "
                                "discarding optional affine provenance"
                            )
                    if "strain_from_affine" in data.files:
                        affine_flags = np.asarray(
                            data["strain_from_affine"], dtype=np.bool_
                        ).reshape(-1)
                    else:
                        affine_flags = np.zeros(u_all.shape[0], dtype=np.bool_)

                backend_name = str(meta.get("preset", {}).get("method", ""))
                n = int(u_all.shape[0])
                displacements_all = storage.displacements(u_all, v_all)
                for i in range(n):
                    storage.report(i, n, "restore:" + cls.RESULTS_NAME)
                    has_affine = affine_all is not None and i < affine_flags.size
                    results.append(DICResult(
                        displacements=(displacements_all[i] if displacements_all is not None
                                       else np.stack([u_all[i], v_all[i]], axis=-1)),
                        correlation=corr_all[i],
                        exx=exx_all[i],
                        eyy=eyy_all[i],
                        exy=exy_all[i],
                        grid_x=grid_x_all[i],
                        grid_y=grid_y_all[i],
                        backend=backend_name,
                        affine_dudx=affine_all[0][i] if has_affine else None,
                        affine_dudy=affine_all[1][i] if has_affine else None,
                        affine_dvdx=affine_all[2][i] if has_affine else None,
                        affine_dvdy=affine_all[3][i] if has_affine else None,
                        strain_from_affine=(
                            bool(affine_flags[i]) if has_affine else False
                        ),
                        inplane_jacobian=(
                            jacobian_all[i] if jacobian_all is not None else None
                        ),
                        progressive_subset_size=(
                            progressive_subset_all[i]
                            if progressive_subset_all is not None else None
                        ),
                        correction_source=correction_sources[i],
                    ))
                storage.report(n, n, "restore:" + cls.RESULTS_NAME)

            rematch_integrity = raw_correction_integrity
            claimed_frames = set()
            for schema, member, metadata_name in (
                    (1, cls.REMATCH_NAME, "rematch_meta"),
                    (2, cls.REMATCH_V2_NAME, "rematch_v2_meta"),
                    (3, cls.REMATCH_V3_NAME, "rematch_v3_meta")):
                storage.check()
                if member in names and results:
                    member_valid = _read_rematch_evidence(
                        zf, member, meta.get(metadata_name), results,
                        schema=schema, claimed_frames=claimed_frames,
                    )
                    rematch_integrity = rematch_integrity and member_valid
                elif metadata_name in meta:
                    # A schema1 all-None sentinel is intentionally written for
                    # newer evidence; any other missing member is incomplete.
                    sentinel = {"schema": 1, "frames": [None] * len(results)}
                    if schema != 1 or meta[metadata_name] != sentinel:
                        rematch_integrity = False
            # Even damaged new evidence cannot justify rebinding an old
            # quality-less cache to a potentially different input match.
            raw_has_rematch = (cls.REMATCH_NAME in names
                               or cls.REMATCH_V2_NAME in names
                               or cls.REMATCH_V3_NAME in names
                               or "rematch_meta" in meta
                               or "rematch_v2_meta" in meta
                               or "rematch_v3_meta" in meta)
            rematch_cache_input = (
                rematch_cache_provenance(results, required=True)
                if results and (raw_has_rematch
                    or cls.TFILTER_REMATCH_NAME in names
                    or cls.TEMPORAL_INTEGRATION_REMATCH_NAME in names)
                else None
            )

            tfilter_restore_issue = ""
            # Restore the tfilter cache
            tfilter_results: List[DICResult] = []
            tfilter_meta = dict(meta.get("tfilter_meta", {}))
            if (tfilter_member in names and results and rematch_integrity
                    and tfilter_rematch
                    and _rematch_cache_correction_policy_changed(
                        tfilter_meta, rematch_cache_input)):
                tfilter_restore_issue = "correction_output_policy_changed"
            if (tfilter_member in names and results
                    and rematch_integrity
                    and (not raw_has_rematch or tfilter_rematch)
                    and (not tfilter_rematch or _rematch_cache_provenance_matches(
                        tfilter_meta, rematch_cache_input))):
                try:
                    with storage.npz(zf, tfilter_member) as tdata:
                        required_state = {"u", "v", "grid_x", "grid_y"}
                        missing_state = sorted(required_state.difference(tdata.files))
                        if missing_state:
                            if (set(missing_state) == {"grid_x", "grid_y", "u", "v"}
                                    and tdata.files
                                    and set(tdata.files) <= {"exx", "eyy", "exy"}):
                                tfilter_restore_issue = "legacy_strain_only"
                            raise ValueError(
                                "legacy/incomplete tfilter cache lacks consistent "
                                f"displacement/grid state: {', '.join(missing_state)}"
                            )
                        # Upcast compact strain and normalize all restored state
                        # to float32, matching the cache's documented precision.
                        exx_t = storage.cast(tdata["exx"], np.float32)
                        eyy_t = storage.cast(tdata["eyy"], np.float32)
                        exy_t = storage.cast(tdata["exy"], np.float32)
                        u_t = storage.cast(tdata["u"], np.float32)
                        v_t = storage.cast(tdata["v"], np.float32)
                        grid_x_t = storage.cast(tdata["grid_x"], np.float32)
                        grid_y_t = storage.cast(tdata["grid_y"], np.float32)
                        corr_t = np.asarray(tdata["correlation"]) if tfilter_rematch else None
                        source_t = (_read_correction_sources(tdata, u_t.shape, required=True)
                                    if tfilter_rematch else [None] * len(results))
                        if (tfilter_rematch and (corr_t.shape != u_t.shape
                                or not np.issubdtype(corr_t.dtype, np.floating))):
                            raise ValueError("invalid filtered correlation state")
                        jacobian_t = (
                            storage.cast(tdata["inplane_jacobian"], np.float32)
                            if "inplane_jacobian" in tdata.files else None
                        )
                        affine_names = (
                            "affine_dudx", "affine_dudy",
                            "affine_dvdx", "affine_dvdy",
                        )
                        affine_present = [
                            name in tdata.files for name in affine_names
                        ]
                        if any(affine_present) and not all(affine_present):
                            raise ValueError(
                                "incomplete filtered affine-gradient state"
                            )
                        t_affine_all = (
                            tuple(storage.cast(tdata[name], np.float32)
                                  for name in affine_names)
                            if all(affine_present) else None
                        )
                        t_affine_flags = (
                            np.asarray(tdata["strain_from_affine"], dtype=np.bool_)
                            .reshape(-1)
                            if "strain_from_affine" in tdata.files
                            else None
                        )
                    n_t = int(exx_t.shape[0])
                    tfilter_arrays = (
                        eyy_t, exy_t, u_t, v_t, grid_x_t, grid_y_t,
                    )
                    shapes_match = all(
                        arr.shape == exx_t.shape for arr in tfilter_arrays
                    )
                    raw_shapes_match = all(
                        r.exx.shape == exx_t.shape[1:] for r in results
                    )
                    raw_needs_affine = any(
                        bool(getattr(r, "strain_from_affine", False))
                        for r in results
                    )
                    affine_state_valid = (
                        not raw_needs_affine
                        or (
                            t_affine_all is not None
                            and t_affine_flags is not None
                            and t_affine_flags.size == n_t
                            and all(arr.shape == exx_t.shape
                                    for arr in t_affine_all)
                            and bool(np.all(t_affine_flags))
                        )
                    )
                    if (n_t == len(results) and shapes_match and raw_shapes_match
                            and affine_state_valid):
                        backend_name = str(meta.get("preset", {}).get("method", ""))
                        displacements_t = storage.displacements(u_t, v_t)
                        for i, r in enumerate(results):
                            storage.report(i, n_t, "restore:" + tfilter_member)
                            has_t_affine = (
                                t_affine_all is not None
                                and t_affine_flags is not None
                                and i < t_affine_flags.size
                                and bool(t_affine_flags[i])
                            )
                            # New caches retain the input image-match quality;
                            # legacy caches predate image-based peak recovery.
                            tfilter_results.append(DICResult(
                                displacements=(displacements_t[i] if displacements_t is not None
                                               else np.stack([u_t[i], v_t[i]], axis=-1)),
                                correlation=corr_t[i] if tfilter_rematch else r.correlation,
                                exx=exx_t[i],
                                eyy=eyy_t[i],
                                exy=exy_t[i],
                                grid_x=grid_x_t[i],
                                grid_y=grid_y_t[i],
                                backend=(backend_name or "") + "+tfilter",
                                affine_dudx=(t_affine_all[0][i]
                                             if has_t_affine else None),
                                affine_dudy=(t_affine_all[1][i]
                                             if has_t_affine else None),
                                affine_dvdx=(t_affine_all[2][i]
                                             if has_t_affine else None),
                                affine_dvdy=(t_affine_all[3][i]
                                             if has_t_affine else None),
                                strain_from_affine=has_t_affine,
                                inplane_jacobian=(
                                    jacobian_t[i]
                                    if jacobian_t is not None
                                    and jacobian_t.shape == exx_t.shape
                                    else None
                                ),
                                correction_source=source_t[i],
                            ))
                        storage.report(n_t, n_t, "restore:" + tfilter_member)
                        logger.info(
                            "tfilter cache restored: frames=%d", n_t
                        )
                    else:
                        logger.warning(
                            "tfilter cache shape/frame mismatch (cache=%s, results=%d), "
                            "discarding", exx_t.shape, len(results)
                        )
                except ProjectLoadCancelled:
                    raise
                except Exception as exc:
                    tfilter_results = []
                    logger.warning("Failed to restore tfilter cache: %s", exc)
            if not tfilter_results:
                # Metadata without a usable cache must not make a legacy or
                # malformed archive appear to contain filtered result state.
                tfilter_meta = {}

            # Restore temporal integration independently from ordinary
            # filtering, preserving input-match quality in the new schema.
            temporal_integration_results: List[DICResult] = []
            temporal_integration_meta = dict(
                meta.get("temporal_integration_meta", {})
            )
            temporal_integration_restore_issue = ""
            if (p_member in names and results and rematch_integrity and p_rematch
                    and _rematch_cache_correction_policy_changed(
                        temporal_integration_meta, rematch_cache_input)):
                temporal_integration_restore_issue = "correction_output_policy_changed"
            if (p_member in names and temporal_integration_meta.get("strain_source") != "grid"
                    and any(r.strain_from_affine for r in results)):
                # Earlier archives could contain affine strain at the edges,
                # without the gradients needed to convert its strain measure.
                temporal_integration_restore_issue = "mixed_strain_sources"
            if (p_member in names and results and not temporal_integration_restore_issue
                    and rematch_integrity
                    and (not raw_has_rematch or p_rematch)
                    and (not p_rematch or _rematch_cache_provenance_matches(
                        temporal_integration_meta, rematch_cache_input))):
                try:
                    with storage.npz(zf, p_member) as pdata:
                        required = {
                            "exx", "eyy", "exy", "u", "v",
                            "grid_x", "grid_y",
                        }
                        missing = sorted(required.difference(pdata.files))
                        if missing:
                            raise ValueError(
                                "incomplete temporal integration state: "
                                + ", ".join(missing)
                            )
                        p_arrays = {
                            name: storage.cast(pdata[name], np.float32, copy=False)
                            for name in required
                        }
                        corr_p = np.asarray(pdata["correlation"]) if p_rematch else None
                        source_p = (_read_correction_sources(pdata, p_arrays["u"].shape, required=True)
                                    if p_rematch else [None] * len(results))
                        if (p_rematch and (corr_p.shape != p_arrays["u"].shape
                                or not np.issubdtype(corr_p.dtype, np.floating))):
                            raise ValueError("invalid integrated correlation state")
                        jacobian_p = (
                            storage.cast(
                                pdata["inplane_jacobian"], np.float32, copy=False
                            )
                            if "inplane_jacobian" in pdata.files else None
                        )
                        jacobian_present_p = (
                            np.asarray(
                                pdata["inplane_jacobian_present"],
                                dtype=np.bool_,
                            ).reshape(-1)
                            if "inplane_jacobian_present" in pdata.files
                            else None
                        )
                    u_p = p_arrays["u"]
                    expected_shape = (
                        len(results), *np.asarray(results[0].u).shape
                    )
                    if u_p.shape != expected_shape:
                        raise ValueError(
                            "temporal integration frame/grid shape does not "
                            f"match raw results: {u_p.shape} != {expected_shape}"
                        )
                    if any(arr.shape != expected_shape
                           for arr in p_arrays.values()):
                        raise ValueError(
                            "temporal integration fields have inconsistent shapes"
                        )
                    if (jacobian_p is not None
                            and jacobian_p.shape != expected_shape):
                        raise ValueError(
                            "temporal integration Jacobian shape is inconsistent"
                        )
                    if jacobian_p is None:
                        jacobian_present_p = np.zeros(
                            len(results), dtype=np.bool_
                        )
                    elif jacobian_present_p is None:
                        # Compatibility with archives written before the
                        # per-frame presence mask was introduced.  Those
                        # archives used an all-NaN array as the placeholder for
                        # ``None``; restore that semantic instead of treating
                        # the placeholder as a real Jacobian.
                        jacobian_present_p = np.empty(len(results), dtype=np.bool_)
                        for i in range(len(results)):
                            storage.check()
                            jacobian_present_p[i] = not np.all(np.isnan(jacobian_p[i]))
                    if jacobian_present_p.shape != (len(results),):
                        raise ValueError(
                            "temporal integration Jacobian presence mask is "
                            "inconsistent"
                        )
                    backend_name = str(
                        meta.get("preset", {}).get("method", "")
                    )
                    displacements_p = storage.displacements(p_arrays["u"], p_arrays["v"])
                    for i, raw in enumerate(results):
                        storage.report(i, len(results), "restore:" + p_member)
                        temporal_integration_results.append(DICResult(
                            displacements=(displacements_p[i] if displacements_p is not None
                                           else np.stack([p_arrays["u"][i], p_arrays["v"][i]], axis=-1)),
                            correlation=corr_p[i] if p_rematch else raw.correlation,
                            exx=p_arrays["exx"][i],
                            eyy=p_arrays["eyy"][i],
                            exy=p_arrays["exy"][i],
                            grid_x=p_arrays["grid_x"][i],
                            grid_y=p_arrays["grid_y"][i],
                            backend=(backend_name or "") + "+temporal_p",
                            inplane_jacobian=(
                                jacobian_p[i]
                                if jacobian_p is not None
                                and bool(jacobian_present_p[i]) else None
                            ),
                            correction_source=source_p[i],
                        ))
                    storage.report(len(results), len(results), "restore:" + p_member)
                    logger.info(
                        "temporal integration cache restored: frames=%d",
                        len(temporal_integration_results),
                    )
                except ProjectLoadCancelled:
                    raise
                except Exception as exc:
                    temporal_integration_results = []
                    logger.warning(
                        "Failed to restore temporal integration cache: %s", exc
                    )
            if not temporal_integration_results:
                # Missing or invalid payload must not appear active from stale
                # metadata alone.
                temporal_integration_meta = {}

            # Restore the finite-strain cache (float32, only when frame counts
            # match; fails gracefully otherwise)
            strain_results: List[DICResult] = []
            strain_meta = dict(meta.get("strain_meta", {}))
            if cls.STRAIN_NAME in names and results:
                try:
                    with storage.npz(zf, cls.STRAIN_NAME) as sdata:
                        exx_s = storage.cast(sdata["exx"], np.float32)
                        eyy_s = storage.cast(sdata["eyy"], np.float32)
                        exy_s = storage.cast(sdata["exy"], np.float32)
                        jacobian_s = (
                            storage.cast(sdata["inplane_jacobian"], np.float32)
                            if "inplane_jacobian" in sdata.files else None
                        )
                    n_s = int(exx_s.shape[0])
                    if n_s == len(results):
                        backend_name = str(meta.get("preset", {}).get("method", ""))
                        for i, r in enumerate(results):
                            storage.report(i, n_s, "restore:" + cls.STRAIN_NAME)
                            # Restore cached strain and, when available, the
                            # in-plane Jacobian; retain the raw tracking fields.
                            strain_results.append(DICResult(
                                displacements=r.displacements,
                                correlation=r.correlation,
                                exx=exx_s[i],
                                eyy=eyy_s[i],
                                exy=exy_s[i],
                                grid_x=r.grid_x,
                                grid_y=r.grid_y,
                                backend=(backend_name or "") + "+strain",
                                affine_dudx=r.affine_dudx,
                                affine_dudy=r.affine_dudy,
                                affine_dvdx=r.affine_dvdx,
                                affine_dvdy=r.affine_dvdy,
                                strain_from_affine=getattr(
                                    r, "strain_from_affine", False
                                ),
                                rematch_evidence=r.rematch_evidence,
                                correction_source=r.correction_source,
                                inplane_jacobian=(
                                    jacobian_s[i]
                                    if jacobian_s is not None
                                    and jacobian_s.shape == exx_s.shape
                                    else r.inplane_jacobian
                                ),
                            ))
                        storage.report(n_s, n_s, "restore:" + cls.STRAIN_NAME)
                        logger.info("strain cache restored: frames=%d", n_s)
                    else:
                        logger.warning(
                            "strain cache frame count %d does not match results %d, "
                            "discarding", n_s, len(results)
                        )
                except ProjectLoadCancelled:
                    raise
                except Exception as exc:
                    logger.warning("Failed to restore strain cache: %s", exc)
            if not strain_results:
                # Metadata without a usable payload must not make a missing,
                # malformed or frame-mismatched cache look active in the GUI.
                strain_meta = {}
            stored_array_check = storage.take_stored_array_check()

        data = ProjectData(
            preset=dict(meta.get("preset", {})),
            results=results,
            source_path=str(meta.get("source_path", "")),
            source_mode=str(meta.get("source_mode", "")),
            n_frames=int(meta.get("n_frames", len(results))),
            created_at=str(meta.get("created_at", "")),
            version=str(meta.get("version", "")),
            tfilter_results=tfilter_results,
            tfilter_meta=tfilter_meta,
            tfilter_restore_issue=tfilter_restore_issue,
            temporal_integration_results=temporal_integration_results,
            temporal_integration_meta=temporal_integration_meta,
            temporal_integration_restore_issue=temporal_integration_restore_issue,
            strain_results=strain_results,
            strain_meta=strain_meta,
            reference_frame=reference_frame,
            analysis_reference_frame=analysis_reference_frame,
            preset_readable=preset_readable,
            source_frame_provenance=(
                dict(meta["source_frame_provenance"])
                if isinstance(meta.get("source_frame_provenance"), dict)
                else None
            ),
        )
        data.stored_array_check = stored_array_check
        logger.info(
            "Project loaded: %s (frames=%d, version=%s, tfilter=%s, "
            "temporal_integration=%s, strain=%s)",
            in_path, len(results), data.version,
            f"{len(tfilter_results)} frames" if tfilter_results else "none",
            (f"{len(temporal_integration_results)} frames"
             if temporal_integration_results else "none"),
            f"{len(strain_results)} frames" if strain_results else "none",
        )
        return data


def _json_serializable(obj: Any) -> Any:
    """Convert supported NumPy values and nested containers to built-in types."""
    if isinstance(obj, dict):
        return {str(k): _json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_serializable(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
