"""Preprocess image sequences for digital image correlation (DIC).

This module connects ``src.preprocess`` to analysis without importing Qt.
It writes numbered TIFFs (float32, or 16-bit integers when the I0 correction
step asks for them), stores the measured brightness and contrast (BC) range in
their metadata, and reuses outputs after checking the source, pipeline
settings, pixel type, and output-file inventory against ``manifest.json``.

By default, output folders are ``<stem>_preprocessed_<digest>`` beside the source.
Each run writes to a unique staging folder and promotes it on success.
``aip`` in the folder-name patterns is the former output suffix (Auto Image
Processing, the earlier name of image preprocessing).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from src.core.input_errors import ImagingUserError
from src.i18n import tr

logger = logging.getLogger(__name__)

# Repository root (src/core/imaging.py -> parents[2]).
_REPO_ROOT = Path(__file__).resolve().parents[2]
#: Presets that come with the product. Earlier versions also saved here.
PRESETS_DIR = _REPO_ROOT / "presets" / "preprocess"

#: Cache metadata; image-folder loaders ignore this non-image file.
MANIFEST_NAME = "manifest.json"
VERIFIED_STAT_NAME = "verified_stat.json"

_MANIFEST_VERSION = 2
_OWNED_MANIFEST_VERSIONS = frozenset((1, _MANIFEST_VERSION))
_OUTPUT_INVENTORY_VERSION = 1

# Hash all input bytes to detect content changes even when file size and
# modification time stay unchanged.
_SOURCE_SIGNATURE_VERSION = 3
_SOURCE_IMAGE_EXTENSIONS = frozenset(
    (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg")
)

# Multiple analysis tabs can preprocess the same source at the same time.  Each
# worker writes to its own staging directory; promotion to a shared completed
# cache is serialized per destination inside this process.
_PROMOTION_LOCKS_GUARD = threading.Lock()
_PROMOTION_LOCKS: Dict[str, threading.Lock] = {}
_ACTIVE_CACHE_DIRS_GUARD = threading.Lock()
_ACTIVE_CACHE_DIRS: Dict[str, int] = {}

# A staging directory left by a hard process termination can never be
# promoted or reused. Leave recent directories alone (another SHINARI
# process may still own them), then remove only the exact worker-generated
# name after one day and after confirming that the owner process is gone.
_STALE_STAGING_MIN_AGE_SEC = 24 * 60 * 60
_COMPLETED_CACHE_GRACE_SEC = 24 * 60 * 60
_COMPLETED_CACHE_KEEP = 3

_IMAGING_STAGING_NAME_RE = re.compile(
    r"^.+_(?:preprocessed|aip)(?:_[0-9a-f]{12})?"
    r"\.part\.[1-9]\d*(?:\.[1-9]\d*)?\.[0-9a-f]{32}$"
)
_IMAGING_TOMBSTONE_NAME_RE = re.compile(
    r"^.+_(?:preprocessed|aip)_[0-9a-f]{12}"
    r"\.delete\.[1-9]\d*\.[0-9a-f]{32}$"
)
_IMAGING_LEASE_NAME_RE = re.compile(
    r"^\.lease\.(?P<pid>[1-9]\d*)\.[0-9a-f]{32}$"
)


def _promotion_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(str(Path(path).resolve()))
    with _PROMOTION_LOCKS_GUARD:
        return _PROMOTION_LOCKS.setdefault(key, threading.Lock())


def _cache_path_key(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


@contextmanager
def _source_cache_guard(source: Path, directory: Path) -> Iterator[None]:
    """Serialize cache leasing and eviction across SHINARI processes."""
    # Producers record a resolved source. Keep the lock next to the output,
    # including for explicit destinations and folders moved to another PC.
    digest = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]
    lock_path = directory / f".shinari_preprocess_lock_{digest}.lck"
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover - POSIX file-locking branch
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _process_is_running(pid: int) -> bool:
    """Best-effort, non-destructive check for a staging-directory owner."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_information = 0x1000
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(
                process_query_limited_information, False, int(pid)
            )
            if handle:
                kernel32.CloseHandle(handle)
                return True
            # Access denied still means that a process with this PID exists.
            return ctypes.get_last_error() == 5
        except Exception:
            # A failed liveness check must not authorize deletion.
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def cleanup_stale_imaging_staging(
    source: Path,
    *,
    min_age_seconds: float = _STALE_STAGING_MIN_AGE_SEC,
    now: Optional[float] = None,
) -> list[Path]:
    """Remove abandoned preprocessing staging directories for ``source``.

    Completed caches and staging directories with the former ``_aip`` name
    remain untouched. Only abandoned ``_preprocessed`` staging directories
    created by this module are eligible, and a live owner PID protects them.
    """
    source = Path(source).resolve()
    stem = source.name if source.is_dir() else source.stem
    name_pattern = re.compile(
        rf"^{re.escape(stem)}_preprocessed(?:_[0-9a-f]{{12}})?"
        r"\.part\.(?P<pid>[1-9]\d*)(?:\.[1-9]\d*)?\.[0-9a-f]{32}$"
    )
    current_time = time.time() if now is None else float(now)
    removed: list[Path] = []

    try:
        candidates = list(source.parent.iterdir())
    except OSError:
        return removed

    for candidate in candidates:
        match = name_pattern.fullmatch(candidate.name)
        if match is None or not candidate.is_dir():
            continue
        try:
            age_seconds = current_time - candidate.stat().st_mtime
        except OSError:
            continue
        if age_seconds < max(0.0, float(min_age_seconds)):
            continue
        if _process_is_running(int(match.group("pid"))):
            continue
        try:
            shutil.rmtree(candidate, ignore_errors=False)
        except OSError:
            logger.warning(
                "imaging: abandoned staging directory could not be removed: %s",
                candidate,
                exc_info=True,
            )
            continue
        removed.append(candidate)
        logger.info("imaging: removed abandoned staging directory: %s", candidate)
    return removed


# ------------------------------------------------------------------
# Preprocessing imports
# ------------------------------------------------------------------

def load_pipeline_from_json(pipeline_json: str):
    """Build a ``ProcessingPipeline`` from a pipeline JSON string."""
    from src.preprocess.pipeline import ProcessingPipeline

    return ProcessingPipeline.from_json(pipeline_json)


def has_enabled_steps(pipeline_json: str) -> bool:
    """Whether at least one enabled step is present.

    If none is, the GUI warns and does not start preprocessing.
    """
    try:
        d = json.loads(pipeline_json)
    except (ValueError, TypeError):
        return False
    steps = d.get("steps") if isinstance(d, dict) else None
    if not isinstance(steps, list):
        return False
    return any(
        isinstance(s, dict) and bool(s.get("enabled", True)) for s in steps
    )


# ------------------------------------------------------------------
# Cache signature
# ------------------------------------------------------------------

def pipeline_sha256(pipeline_json: str) -> str:
    """Hash normalized settings and, for affected pipelines, their calculation contract."""
    try:
        canonical = json.dumps(json.loads(pipeline_json), sort_keys=True, ensure_ascii=False)
    except (ValueError, TypeError):
        canonical = str(pipeline_json)
    composed = False
    window_provenance = False
    try:
        pipeline = load_pipeline_from_json(pipeline_json)
        composed = pipeline.requires_composed_sequence()
        if not composed:
            # 1.28.0 wrote wrong source names and records for this combination
            # on the ring-buffer path; mark it so those cached folders are rebuilt.
            enabled_names = {step.name for step in pipeline.steps if step.enabled}
            window_provenance = (
                "fixed_uint16_encoding" in enabled_names
                and "temporal_average" in enabled_names
            )
    except (ValueError, TypeError, KeyError, AttributeError):
        composed = False
        window_provenance = False
    if composed:
        canonical += "\nshinari-composed-preprocessing/1"
    if window_provenance:
        canonical += "\nshinari-window-provenance/1"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_INTEGER_OUTPUT_COUNT_KEYS = (
    "background_invalid_pixels", "clipped_pixels", "clipped_frames",
)


def requested_output_dtype(pipeline_json: str) -> str:
    """Return the cache pixel type that the settings request: "uint16" or "float32".

    Reads the JSON without building the processing steps, so a cache check
    does not start processing.
    """
    try:
        data = json.loads(pipeline_json)
    except (ValueError, TypeError):
        return "float32"
    from src.preprocess.integer_output import pipeline_dict_output_dtype

    return pipeline_dict_output_dtype(data)


def integer_output_from_manifest(manifest: object) -> Optional[Dict[str, Any]]:
    """Return a cache's 16-bit integer fields, or None for float32 or invalid records.

    The fields are ``output_dtype``, ``value_scale``, ``background_max``,
    ``background_invalid_pixels`` (per frame), ``clipped_pixels`` and
    ``clipped_frames``; analysis notices read the pixel counts from here
    whether the cache was just written or reused.
    """
    if not isinstance(manifest, dict) or manifest.get("output_dtype") != "uint16":
        return None
    scale = manifest.get("value_scale")
    background_max = manifest.get("background_max")
    if (isinstance(scale, bool) or not isinstance(scale, int) or scale < 1
            or isinstance(background_max, bool)
            or not isinstance(background_max, (int, float))):
        return None
    record: Dict[str, Any] = {
        "output_dtype": "uint16",
        "value_scale": scale,
        "background_max": float(background_max),
    }
    for key in _INTEGER_OUTPUT_COUNT_KEYS:
        value = manifest.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        record[key] = value
    return record


def fixed_uint16_from_manifest(manifest: object) -> Optional[Dict[str, Any]]:
    """Return a cache's fixed-scale OD uint16 fields, or None if absent/invalid."""
    if (
        not isinstance(manifest, dict)
        or manifest.get("output_dtype") != "uint16"
        or manifest.get("fixed_uint16_encoding") is not True
    ):
        return None
    offset = manifest.get("fixed_offset")
    scale = manifest.get("fixed_scale")
    if (
        isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or not (offset == offset)
        or isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or float(scale) <= 0.0
    ):
        return None
    record: Dict[str, Any] = {
        "output_dtype": "uint16",
        "fixed_uint16_encoding": True,
        "fixed_offset": float(offset),
        "fixed_scale": float(scale),
    }
    summary = manifest.get("fixed_summary")
    if isinstance(summary, dict):
        record["fixed_summary"] = dict(summary)
    return record


def is_preprocessed_od_folder(path: Path) -> bool:
    """Return whether ``path`` appears to be an already OD-preprocessed TIFF folder.

    Used by GUIs to inform the user and discourage redundant preprocessing.
    """
    folder = Path(path)
    if not folder.is_dir():
        return False
    if (folder / "common_phase_to_files.tsv").is_file():
        return True
    pm_path = folder / ".shinari_preprocess_manifest.json"
    if pm_path.is_file():
        try:
            data = json.loads(pm_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and (
                str(data.get("recipe_id", "")).startswith("common16")
                or "fixed_offset" in data
                or data.get("offset") is not None
            ):
                return True
        except Exception:
            pass
    manifest = read_manifest(folder)
    if fixed_uint16_from_manifest(manifest) is not None:
        return True
    try:
        tifs = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
        )
    except OSError:
        return False
    if not tifs:
        return False
    try:
        import tifffile  # type: ignore

        with tifffile.TiffFile(str(tifs[0])) as tif:
            if not tif.pages:
                return False
            desc = tif.pages[0].description or ""
        if not desc:
            return False
        info = json.loads(desc)
        if isinstance(info, dict):
            method = str(info.get("method", ""))
            formula = str(info.get("formula", ""))
            if method.startswith("common16") or formula.startswith("S=(code-"):
                return True
    except Exception:
        return False
    return False


def _output_dtype_matches(manifest: Dict[str, Any], pipeline_json: str) -> bool:
    """Whether a cache holds the requested pixel type.

    A cache without ``output_dtype`` is float32. An older version that does
    not know ``save_uint16`` can write float32 under the same settings hash,
    so a uint16 request needs a complete uint16 record matching either
    I0 integer output or fixed-scale OD uint16 encoding.
    """
    requested = requested_output_dtype(pipeline_json)
    recorded = manifest.get("output_dtype", "float32")
    if recorded != requested:
        return False
    if requested != "uint16":
        return True
    try:
        data = json.loads(pipeline_json)
    except (ValueError, TypeError):
        return False
    from src.preprocess.steps.fixed_uint16_encoding import fixed_uint16_requested

    if fixed_uint16_requested(data):
        return fixed_uint16_from_manifest(manifest) is not None
    return integer_output_from_manifest(manifest) is not None


class ImagingCancelledError(Exception):
    """Internal cooperative cancellation; never means a cache mismatch."""


def _check_cancel(cancel: Optional[Callable[[], bool]]) -> None:
    if cancel is not None and cancel():
        raise ImagingCancelledError()


def _full_file_sha256(path: Path, *, cancel: Optional[Callable[[], bool]] = None) -> tuple[int, int, str]:
    """Return byte size, modification time in ns, and a content digest.

    SHA-256 covers a SHINARI format prefix, the byte size, and all file bytes.
    The digest therefore differs from a plain file SHA-256 checksum.
    """
    _check_cancel(cancel)
    path = Path(path)
    before = path.stat()
    size = int(before.st_size)
    mtime_ns = int(before.st_mtime_ns)
    ctime_ns = int(before.st_ctime_ns)
    digest = hashlib.sha256()
    digest.update(b"SHINARI-source-content-v3\0")
    digest.update(size.to_bytes(8, byteorder="big", signed=False))

    with path.open("rb") as stream:
        while True:
            _check_cancel(cancel)
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)

    _check_cancel(cancel)
    after = path.stat()
    if (
        int(after.st_size) != size
        or int(after.st_mtime_ns) != mtime_ns
        or int(after.st_ctime_ns) != ctime_ns
    ):
        raise OSError(f"source file changed while calculating signature: {path}")
    return size, mtime_ns, digest.hexdigest()


def _i0_dependency_snapshot(
    pipeline_json: str,
    *,
    full_content: bool = False,
    cancel: Optional[Callable[[], bool]] = None,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return active background dependency content and stat records.

    Covers both enabled ``i0_correction`` and ``optical_density`` steps
    (including folder-sliced background sequences). Content records omit time
    so unchanged backgrounds survive a timestamp touch. No active background
    step returns ``(None, None)``, preserving older caches.
    """
    from src.preprocess.background_loader import select_background_files
    from src.preprocess.steps.base import BackgroundImageMissingError

    _check_cancel(cancel)
    data = json.loads(pipeline_json)
    paths: Dict[str, Path] = {}
    for step in data.get("steps", []):
        if not isinstance(step, dict) or not bool(step.get("enabled", True)):
            continue
        name = step.get("name")
        params = step.get("params") or {}
        if name == "i0_correction":
            value = params.get("bg_path", "")
            if not value:
                raise BackgroundImageMissingError("Select a background image for I0 correction")
            raw_path = Path(value)
            if raw_path.exists() and raw_path.is_dir():
                selected, _, _, _ = select_background_files(raw_path, step_name="i0_correction")
                for fp in selected:
                    resolved = fp.resolve()
                    paths[_cache_path_key(resolved)] = resolved
            else:
                path = raw_path.resolve()
                paths[_cache_path_key(path)] = path
        elif name == "optical_density":
            value = params.get("bg_path", "")
            if not value:
                raise BackgroundImageMissingError(
                    "Select a background file or folder for Optical density (OD)",
                    step_name="optical_density",
                )
            raw_path = Path(value)
            if not raw_path.exists():
                raise BackgroundImageMissingError(
                    f"Background image or folder not found: {raw_path}",
                    step_name="optical_density",
                )
            if raw_path.is_dir():
                selected, _, _, _ = select_background_files(
                    raw_path,
                    start_1based=int(params.get("bg_start_1based", 1)),
                    end_1based=int(params.get("bg_end_1based", 0)),
                    step=int(params.get("bg_step", 1)),
                    step_name="optical_density",
                )
                for fp in selected:
                    resolved = fp.resolve()
                    paths[_cache_path_key(resolved)] = resolved
            else:
                resolved = raw_path.resolve()
                paths[_cache_path_key(resolved)] = resolved
    if not paths:
        return None, None
    content, statistics = [], []
    for key, path in sorted(paths.items()):
        _check_cancel(cancel)
        try:
            if full_content:
                size, mtime_ns, digest = _full_file_sha256(path, cancel=cancel)
                content.append({"path": key, "bytes": size, "content_sha256": digest})
            else:
                stat = path.stat()
                size, mtime_ns = int(stat.st_size), int(stat.st_mtime_ns)
        except FileNotFoundError as exc:
            raise BackgroundImageMissingError(f"Background image not found: {path}") from exc
        statistics.append({"path": key, "bytes": size, "mtime_ns": mtime_ns})
    return ({"version": 1, "files": content} if full_content else None,
            {"version": 1, "files": statistics})


def source_signature(source: Path, *, cancel: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Return file metadata and content digests for an input file or folder.

    Folder signatures cover supported image files directly inside the folder,
    including their names, sizes, modification times, and content digests.
    """
    _check_cancel(cancel)
    source = Path(source)
    if source.is_dir():
        files = tuple(
            path for path in sorted(source.iterdir(), key=lambda item: item.name)
            if path.suffix.lower() in _SOURCE_IMAGE_EXTENSIONS and path.is_file()
        )
        total = 0
        latest_mtime_ns = 0
        content = hashlib.sha256()
        content.update(b"SHINARI-source-folder-v3\0")
        for path in files:
            size, mtime_ns, file_digest = _full_file_sha256(path, cancel=cancel)
            record = json.dumps(
                [path.name, size, mtime_ns, file_digest],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            content.update(len(record).to_bytes(8, byteorder="big", signed=False))
            content.update(record)
            total += size
            latest_mtime_ns = max(latest_mtime_ns, mtime_ns)

        files_after = tuple(
            path.name
            for path in sorted(source.iterdir(), key=lambda item: item.name)
            if path.suffix.lower() in _SOURCE_IMAGE_EXTENSIONS and path.is_file()
        )
        if files_after != tuple(path.name for path in files):
            raise OSError("source folder changed while calculating signature")
        return {
            "kind": "folder",
            "signature_version": _SOURCE_SIGNATURE_VERSION,
            "content_scheme": "sha256-full-every-file-v1",
            "n_files": len(files),
            "total_bytes": total,
            "mtime": latest_mtime_ns / 1_000_000_000,
            "mtime_ns": latest_mtime_ns,
            "content_sha256": content.hexdigest(),
        }

    size, mtime_ns, content_sha256 = _full_file_sha256(source, cancel=cancel)
    return {
        "kind": "file",
        "signature_version": _SOURCE_SIGNATURE_VERSION,
        "content_scheme": "sha256-full-file-v1",
        "bytes": size,
        "mtime": mtime_ns / 1_000_000_000,
        "mtime_ns": mtime_ns,
        "content_sha256": content_sha256,
    }


def imaging_output_dir(source: Path, pipeline_json: Optional[str] = None) -> Path:
    """Return the sibling cache folder for a source and preprocessing pipeline.

    The folder-name digest includes the resolved source path and, when
    supplied, the pipeline settings. File contents do not affect this name;
    :func:`is_cache_valid` checks them before reuse. Different source paths or
    settings receive separate cache folders.
    """
    source = Path(source)
    stem = source.name if source.is_dir() else source.stem
    source_identity = os.path.normcase(str(source.resolve()))
    if pipeline_json is None:
        digest_input = f"{source_identity}\0".encode("utf-8")
    else:
        digest_input = (
            f"{source_identity}\0{pipeline_sha256(pipeline_json)}"
        ).encode("utf-8")
    suffix = f"_{hashlib.sha256(digest_input).hexdigest()[:12]}"
    return source.parent / f"{stem}_preprocessed{suffix}"


def read_manifest(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Read manifest JSON, or return ``None`` if unreadable or invalid JSON.

    Non-object JSON is not a SHINARI manifest and returns None; callers
    validate the fields required by their own operation.
    """
    p = Path(out_dir) / MANIFEST_NAME
    try:
        value = json.loads(p.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _manifest_owned_by_source(
    manifest: object,
    source: Path,
) -> bool:
    """Check completed-cache metadata and its recorded source path.

    Version 1 identifies a cache for replacement but lacks the output-file
    inventory required for reuse.
    """

    if not isinstance(manifest, dict):
        return False
    if manifest.get("version") not in _OWNED_MANIFEST_VERSIONS:
        return False
    if manifest.get("completed") is not True:
        return False
    recorded_source = manifest.get("source")
    if not isinstance(recorded_source, str):
        return False
    if not isinstance(manifest.get("pipeline_sha256"), str):
        return False
    try:
        return (Path(recorded_source) == source
                or _cache_path_key(Path(recorded_source)) == _cache_path_key(source))
    except OSError:
        return False


def _path_is_link_or_junction(path: Path) -> bool:
    path = Path(path)
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    return bool(callable(is_junction) and is_junction(path))


def _paths_overlap(first: Path, second: Path) -> bool:
    first = Path(first).resolve()
    second = Path(second).resolve()
    return first == second or first in second.parents or second in first.parents


def _destination_is_owned_cache(source: Path, out_dir: Path) -> bool:
    out_dir = Path(out_dir)
    if _path_is_link_or_junction(out_dir) or not out_dir.is_dir():
        return False
    manifest = read_manifest(out_dir)
    return (_manifest_owned_by_source(manifest, source)
            and _at_cache_location(manifest, out_dir))


def _at_cache_location(manifest: Dict[str, Any], directory: Path) -> bool:
    # Older manifests did not record their output location. Keep their lease
    # protection, including for caches written to an explicit destination.
    recorded = manifest.get("output_location_sha256")
    return recorded is None or recorded == _cache_location_digest(directory)


def _cache_location_digest(directory: Path) -> str:
    return hashlib.sha256(_cache_path_key(directory).encode("utf-8")).hexdigest()


def _cache_image_files(directory: Path) -> tuple[Path, ...]:
    return tuple(
        path
        for path in sorted(Path(directory).iterdir(), key=lambda item: item.name)
        if path.suffix.lower() in _SOURCE_IMAGE_EXTENSIONS
    )


def _build_output_inventory(directory: Path, *, cancel: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Build the exact full-content inventory for a completed TIFF cache."""

    _check_cancel(cancel)
    records: list[Dict[str, Any]] = []
    for path in _cache_image_files(directory):
        if (
            path.suffix.lower() not in (".tif", ".tiff")
            or _path_is_link_or_junction(path)
            or not path.is_file()
        ):
            raise OSError(f"unexpected cache image entry: {path}")
        size, _mtime_ns, content_sha256 = _full_file_sha256(path, cancel=cancel)
        records.append({
            "name": path.name,
            "bytes": size,
            "content_sha256": content_sha256,
        })
    return {
        "version": _OUTPUT_INVENTORY_VERSION,
        "content_scheme": "sha256-full-file-v1",
        "files": records,
    }


def _output_inventory_matches(out_dir: Path, manifest: Dict[str, Any], *, cancel: Optional[Callable[[], bool]] = None) -> bool:
    _check_cancel(cancel)
    inventory = manifest.get("output_inventory")
    if not isinstance(inventory, dict):
        return False
    if inventory.get("version") != _OUTPUT_INVENTORY_VERSION:
        return False
    if inventory.get("content_scheme") != "sha256-full-file-v1":
        return False
    records = inventory.get("files")
    if not isinstance(records, list) or not records:
        return False
    n_frames = manifest.get("n_frames")
    if isinstance(n_frames, bool) or not isinstance(n_frames, int):
        return False
    if n_frames != len(records):
        return False

    names: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            return False
        name = record.get("name")
        size = record.get("bytes")
        content_sha256 = record.get("content_sha256")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or Path(name).suffix.lower() not in (".tif", ".tiff")
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or not isinstance(content_sha256, str)
            or len(content_sha256) != 64
        ):
            return False
        names.append(name)
    if len(set(names)) != len(names):
        return False

    try:
        actual = _cache_image_files(out_dir)
    except OSError:
        return False
    if tuple(path.name for path in actual) != tuple(names):
        return False
    for path, record in zip(actual, records):
        if _path_is_link_or_junction(path) or not path.is_file():
            return False
        try:
            size, _mtime_ns, content_sha256 = _full_file_sha256(path, cancel=cancel)
        except OSError:
            return False
        if size != record["bytes"] or content_sha256 != record["content_sha256"]:
            return False
    return True


def _protect_windows_directory(cache_dir: Path) -> int:
    """Hold an existing folder against rename/deletion without writing to it."""
    import _winapi

    share_read_write = 0x1 | 0x2
    open_directory = 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS
    list_directory = 0x1  # A metadata-only handle does not enforce delete sharing.
    return _winapi.CreateFile(str(cache_dir), list_directory, share_read_write, 0,
                              _winapi.OPEN_EXISTING, open_directory, 0)


def acquire_imaging_cache_lease(cache_dir: Path) -> Optional[Path | int]:
    """Mark a completed preprocessing cache as in use by this process.

    Lease creation and cache eviction share a cross-process lock. A successful
    lease protects the cache from this module's cleanup until release.
    Non-cache folders, and processed folders that were copied or moved away
    from the location recorded in their manifest, return None.
    A lease-creation failure raises ImagingUserError so owned caches are never
    read without eviction protection.
    """
    cache_dir = Path(cache_dir).resolve()
    manifest = read_manifest(cache_dir)
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("source"), str
    ):
        return None
    source = Path(manifest["source"])
    if not _at_cache_location(manifest, cache_dir) or not _manifest_owned_by_source(manifest, source):
        return None
    try:
        if (os.name == "nt" and "output_location_sha256" not in manifest
                and cache_dir.parent != source.parent):
            # A legacy output may be a personal copy or an explicitly placed
            # live cache. Protect both without changing the imported folder.
            return _protect_windows_directory(cache_dir)
        with _source_cache_guard(source, cache_dir.parent):
            current = read_manifest(cache_dir)
            if not _manifest_owned_by_source(current, source):
                return None
            lease = cache_dir / f".lease.{os.getpid()}.{uuid.uuid4().hex}"
            lease.write_text(
                json.dumps({"pid": os.getpid(), "source": str(source)}),
                encoding="utf-8",
            )
    except OSError as exc:
        if os.name == "nt" and isinstance(exc, PermissionError):
            try:
                return _protect_windows_directory(cache_dir)
            except OSError:
                pass
        logger.warning(
            "imaging: cache lease could not be created: %s",
            cache_dir,
            exc_info=True,
        )
        raise ImagingUserError(tr("処理済み画像を保護できません。別の処理の終了後に再実行してください。")) from exc
    key = _cache_path_key(cache_dir)
    with _ACTIVE_CACHE_DIRS_GUARD:
        _ACTIVE_CACHE_DIRS[key] = _ACTIVE_CACHE_DIRS.get(key, 0) + 1
    return lease


def release_imaging_cache_lease(lease: Optional[Path | int]) -> None:
    """Release a lease returned by :func:`acquire_imaging_cache_lease`."""
    if lease is None:
        return
    if isinstance(lease, int):
        import _winapi

        _winapi.CloseHandle(lease)
        return
    lease = Path(lease)
    key = _cache_path_key(lease.parent)
    with _ACTIVE_CACHE_DIRS_GUARD:
        count = _ACTIVE_CACHE_DIRS.get(key, 0)
        if count <= 1:
            _ACTIVE_CACHE_DIRS.pop(key, None)
        else:
            _ACTIVE_CACHE_DIRS[key] = count - 1
    try:
        lease.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "imaging: cache lease could not be released: %s",
            lease,
            exc_info=True,
        )


def _has_live_imaging_cache_lease(cache_dir: Path) -> bool:
    key = _cache_path_key(cache_dir)
    with _ACTIVE_CACHE_DIRS_GUARD:
        if _ACTIVE_CACHE_DIRS.get(key, 0) > 0:
            return True
    try:
        leases = list(Path(cache_dir).iterdir())
    except OSError:
        return True
    for lease in leases:
        match = _IMAGING_LEASE_NAME_RE.fullmatch(lease.name)
        if match is None or not lease.is_file():
            continue
        if _process_is_running(int(match.group("pid"))):
            return True
        try:
            lease.unlink(missing_ok=True)
        except OSError:
            return True
    return False


def cleanup_old_imaging_caches(
    source: Path,
    *,
    keep: tuple[Path, ...] = (),
    max_completed: int = _COMPLETED_CACHE_KEEP,
    min_age_seconds: float = _COMPLETED_CACHE_GRACE_SEC,
    now: Optional[float] = None,
) -> list[Path]:
    """Remove old, unused pipeline-specific caches for one source.

    Folders in ``keep``, the newest ``max_completed`` caches, caches younger
    than the grace period, and caches with a live loader lease are preserved.
    Only matching SHINARI names and completed-cache metadata are eligible.
    """
    source = Path(source).resolve()
    stem = source.name if source.is_dir() else source.stem
    completed_name = re.compile(
        rf"^{re.escape(stem)}_preprocessed_[0-9a-f]{{12}}$"
    )
    tombstone_name = re.compile(
        rf"^{re.escape(stem)}_preprocessed_[0-9a-f]{{12}}"
        r"\.delete\.[1-9]\d*\.[0-9a-f]{32}$"
    )
    protected = {_cache_path_key(path) for path in keep}
    current_time = time.time() if now is None else float(now)
    removed: list[Path] = []

    try:
        with _source_cache_guard(source, source.parent):
            entries = list(source.parent.iterdir())
            # A tombstone is a cache renamed before deletion. Resume interrupted
            # deletions only when both the name and cache metadata match.
            for entry in entries:
                if (
                    tombstone_name.fullmatch(entry.name)
                    and entry.is_dir()
                    and not _path_is_link_or_junction(entry)
                    and _manifest_owned_by_source(read_manifest(entry), source)
                ):
                    try:
                        shutil.rmtree(entry, ignore_errors=False)
                    except OSError:
                        logger.warning(
                            "imaging: cache tombstone could not be removed: %s",
                            entry,
                            exc_info=True,
                        )

            candidates: list[tuple[float, Path]] = []
            for entry in source.parent.iterdir():
                if (
                    not completed_name.fullmatch(entry.name)
                    or not entry.is_dir()
                    or _path_is_link_or_junction(entry)
                ):
                    continue
                manifest = read_manifest(entry)
                if not _manifest_owned_by_source(manifest, source) or not _at_cache_location(manifest, entry):
                    continue
                try:
                    modified = float(entry.stat().st_mtime)
                except OSError:
                    continue
                candidates.append((modified, entry))

            candidates.sort(key=lambda item: item[0], reverse=True)
            newest = {
                _cache_path_key(path)
                for _modified, path in candidates[:max(0, int(max_completed))]
            }
            for modified, candidate in candidates:
                key = _cache_path_key(candidate)
                if key in protected or key in newest:
                    continue
                if current_time - modified < max(0.0, float(min_age_seconds)):
                    continue
                if _has_live_imaging_cache_lease(candidate):
                    continue
                tombstone = candidate.with_name(
                    f"{candidate.name}.delete.{os.getpid()}.{uuid.uuid4().hex}"
                )
                try:
                    os.replace(candidate, tombstone)
                    shutil.rmtree(tombstone, ignore_errors=False)
                except OSError:
                    logger.warning(
                        "imaging: old cache could not be removed: %s",
                        candidate,
                        exc_info=True,
                    )
                    continue
                removed.append(candidate)
                logger.info("imaging: removed old unused cache: %s", candidate)
    except OSError:
        # Cleanup is opportunistic. A read-only source folder must not turn an
        # otherwise valid cache hit or preprocessing result into a failure.
        logger.warning(
            "imaging: old-cache cleanup could not acquire its guard: %s",
            source,
            exc_info=True,
        )
    return removed


def is_imaging_work_directory(path: Path) -> bool:
    """Return whether ``path`` is an integrated-preprocessing output.

    Batch TIF discovery must not treat either a completed cache or an active
    staging directory as a new raw-image sequence. Completed folders are
    identified from their manifest rather than from their user-facing name.
    Staging folders with either the current or former name remain excluded.
    """
    path = Path(path)
    if not path.is_dir():
        return False
    manifest = read_manifest(path)
    if isinstance(manifest, dict) and isinstance(manifest.get("source"), str):
        try:
            if _manifest_owned_by_source(
                manifest, Path(str(manifest["source"]))
            ):
                return True
        except OSError:
            pass
    return (
        _IMAGING_STAGING_NAME_RE.fullmatch(path.name) is not None
        or _IMAGING_TOMBSTONE_NAME_RE.fullmatch(path.name) is not None
    )


def resolve_raw_source(path: Path) -> Path:
    """Return a completed output's recorded original input when it exists.

    Otherwise return ``path`` unchanged: for an ordinary folder, for an
    unfinished output, when the recorded original input is missing, and when
    the processed folder is no longer at the location recorded in its manifest
    (it was copied or moved). A copied or moved folder is treated as its own
    input even if the original input still exists at the recorded location.
    This resolves paths for display or protection; it does not decide whether a
    processed folder can be analyzed.
    Call :func:`resolve_imaging_input` before running a preprocessing pipeline.
    """
    path = Path(path)
    if not path.is_dir():
        return path
    m = read_manifest(path)
    if not isinstance(m, dict) or not m.get("completed") or not _at_cache_location(m, path):
        return path
    src = m.get("source")
    if isinstance(src, str) and src and Path(src).exists():
        return Path(src)
    return path


class OrphanedImagingOutputError(ValueError):
    """Reject a completed output that cannot be verified without its input.

    ``reason`` is ``"pipeline"`` for different settings, or ``"inventory"`` for
    missing or mismatched output-file metadata, including version 1 manifests.
    """

    REASON_PIPELINE = "pipeline"
    REASON_INVENTORY = "inventory"

    def __init__(self, path: Path, reason: str = REASON_PIPELINE) -> None:
        self.path = Path(path)
        self.reason = str(reason)
        detail = (
            "does not match its recorded output inventory"
            if self.reason == self.REASON_INVENTORY
            else "was made with different settings"
        )
        super().__init__(
            "completed image-processing output without its original input "
            f"{detail}: {self.path}"
        )


def _is_completed_imaging_manifest(manifest: object) -> bool:
    return (
        isinstance(manifest, dict)
        and manifest.get("version") in _OWNED_MANIFEST_VERSIONS
        and manifest.get("completed") is True
        and isinstance(manifest.get("pipeline_sha256"), str)
    )


def _stat_signature(path: Path) -> tuple[int, str]:
    """Hash immediate image names, sizes, and times without reading images."""
    path = Path(path)
    files = sorted(
        (p for p in path.iterdir()
         if p.suffix.lower() in _SOURCE_IMAGE_EXTENSIONS and p.is_file()),
        key=lambda p: p.name,
    ) if path.is_dir() else [path]
    rows = []
    for file in files:
        stat = file.stat()
        rows.append([file.name, stat.st_size, stat.st_mtime_ns])
    data = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return len(rows), hashlib.sha256(data.encode("utf-8")).hexdigest()


def _output_stat_matches(out_dir: Path, output_stat: Dict[str, Any]) -> bool:
    """Match output statistics while preserving the full check's entry guards."""
    rows = []
    for path in _cache_image_files(out_dir):
        if _path_is_link_or_junction(path) or not path.is_file():
            return False
        stat = path.stat()
        rows.append([path.name, stat.st_size, stat.st_mtime_ns])
    data = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return (len(rows) == output_stat["n_files"]
            and hashlib.sha256(data.encode("utf-8")).hexdigest() == output_stat["stat_sha256"])


def _read_verified_stat(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Read a valid record bound to the exact current manifest bytes."""
    try:
        out_dir = Path(out_dir)
        record = json.loads((out_dir / VERIFIED_STAT_NAME).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
            return None
        digest = hashlib.sha256((out_dir / MANIFEST_NAME).read_bytes()).hexdigest()
        if record.get("manifest_sha256") != digest:
            return None
        for key in ("source", "output"):
            value = record.get(key)
            if (not isinstance(value, dict)
                    or type(value.get("n_files")) is not int
                    or not isinstance(value.get("stat_sha256"), str)
                    or len(value["stat_sha256"]) != 64):
                return None
        return record
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def _write_verified_stat(
    out_dir: Path, source_stat: tuple[int, str],
    *, dependency_stat: Optional[Dict[str, Any]] = None,
    verified_output_stat: Optional[Dict[str, Any]] = None,
) -> None:
    """Best-effort atomic record; failure never invalidates a verified cache."""
    temporary = None
    try:
        out_dir = Path(out_dir)
        if verified_output_stat is None:
            output_stat = _stat_signature(out_dir)
            verified_output_stat = {"n_files": output_stat[0], "stat_sha256": output_stat[1]}
        record = {
            "version": 1,
            "manifest_sha256": hashlib.sha256((out_dir / MANIFEST_NAME).read_bytes()).hexdigest(),
            "source": {"n_files": source_stat[0], "stat_sha256": source_stat[1]},
            "output": verified_output_stat,
        }
        if dependency_stat is not None:
            record["dependency_stat"] = dependency_stat
        # The staging directory already has a long unique suffix. Keep this
        # exclusive temporary name shorter than the final record, while
        # retaining a same-directory atomic replacement for concurrent writers.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=out_dir,
            prefix=".vs-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, indent=2)
        os.replace(temporary, out_dir / VERIFIED_STAT_NAME)
    except OSError:
        logger.warning("imaging: could not record verified file statistics: %s", out_dir)
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass


def is_cache_valid_quick(
    source: Path, pipeline_json: str, out_dir: Path,
    *, cancel: Optional[Callable[[], bool]] = None,
) -> bool:
    """Use stats, hashing only I0 backgrounds when their stats have changed."""
    try:
        source = Path(source).resolve()
        out_dir = Path(out_dir)
        manifest = read_manifest(out_dir)
        if (not isinstance(manifest, dict)
                or manifest.get("version") != _MANIFEST_VERSION
                or not _manifest_owned_by_source(manifest, source)
                or manifest.get("pipeline_sha256") != pipeline_sha256(pipeline_json)
                or not _output_dtype_matches(manifest, pipeline_json)
                or not out_dir.is_dir()
                or _path_is_link_or_junction(out_dir)):
            return False
        record = _read_verified_stat(out_dir)
        if record is None:
            return False
        source_stat = _stat_signature(source)
        if (source_stat != (record["source"]["n_files"], record["source"]["stat_sha256"])
                or not _output_stat_matches(out_dir, record["output"])):
            return False
        _, dependency_stat = _i0_dependency_snapshot(pipeline_json, cancel=cancel)
        if dependency_stat is None:
            return True
        if manifest.get("dependency_sig") is None:
            return False
        if record.get("dependency_stat") == dependency_stat:
            return True
        # Do not fall through to hashing the entire source and output merely
        # because a background was touched (for example by synchronization).
        dependency_sig, dependency_stat = _i0_dependency_snapshot(
            pipeline_json, full_content=True, cancel=cancel)
        if manifest.get("dependency_sig") != dependency_sig:
            return False
        # Carry forward the output stats that were already verified. Do not
        # certify a new output state merely while refreshing the background.
        _write_verified_stat(out_dir, source_stat, dependency_stat=dependency_stat,
                             verified_output_stat=record["output"])
        return True
    except OSError:
        return False


def resolve_imaging_input(path: Path, pipeline_json: str, *, verify_inventory: bool = True, cancel: Optional[Callable[[], bool]] = None) -> tuple[Path, bool]:
    """Return ``(source, already_processed)`` for an analysis input.

    Ordinary inputs, and completed outputs at their recorded location whose
    original input exists, return ``(original_input, False)`` for
    preprocessing or cache reuse.
    A completed output whose original input is missing, or one that was copied
    or moved away from its recorded location (even when the original input
    still exists), returns ``(path, True)`` only when the current pipeline
    settings and output-file inventory match; the caller can then analyze it
    without preprocessing again. It is never switched back to the original
    input.

    Otherwise (for example, different settings for a copied folder) raise
    :class:`OrphanedImagingOutputError` with ``reason`` set to
    ``"pipeline"`` or ``"inventory"``. Inventory checks cover file count,
    names, sizes, and content digests. ``verify_inventory=False`` is for
    preliminary UI metadata only; full validation is required before adoption.
    Version 1 manifests lack this inventory
    and cannot verify an output that is handled without its original input.
    """
    _check_cancel(cancel)
    path = Path(path)
    raw = resolve_raw_source(path)
    if raw != path or not path.is_dir():
        return raw, False
    manifest = read_manifest(path)
    if not _is_completed_imaging_manifest(manifest):
        return path, False
    assert isinstance(manifest, dict)
    if manifest["pipeline_sha256"] != pipeline_sha256(pipeline_json):
        raise OrphanedImagingOutputError(
            path, OrphanedImagingOutputError.REASON_PIPELINE)
    if _path_is_link_or_junction(path):
        raise OrphanedImagingOutputError(
            path, OrphanedImagingOutputError.REASON_INVENTORY)
    if verify_inventory:
        record = _read_verified_stat(path)
        try:
            stat_matches = record is not None and _output_stat_matches(path, record["output"])
        except OSError:
            stat_matches = False
        _check_cancel(cancel)
        if not stat_matches:
            if not _output_inventory_matches(path, manifest, cancel=cancel):
                raise OrphanedImagingOutputError(
                    path, OrphanedImagingOutputError.REASON_INVENTORY)
            _check_cancel(cancel)
            if _at_cache_location(manifest, path) and (
                "output_location_sha256" in manifest or path.resolve().parent == Path(manifest["source"]).parent
            ):
                _write_verified_stat(path, (0, "0" * 64))
    return path, True


def is_cache_valid(
    source: Path,
    pipeline_json: str,
    out_dir: Path,
    *,
    source_sig: Optional[Dict[str, Any]] = None,
    dependency_sig: Optional[Dict[str, Any]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> bool:
    """Check completed output metadata, source signature, and file inventory.

    Cancellation raises ImagingCancelledError instead of reporting a mismatch.
    """
    _check_cancel(cancel)
    m = read_manifest(out_dir)
    source = Path(source).resolve()
    if (
        not isinstance(m, dict)
        or m.get("version") != _MANIFEST_VERSION
        or not _manifest_owned_by_source(m, source)
    ):
        return False
    if m.get("pipeline_sha256") != pipeline_sha256(pipeline_json):
        return False
    if not _output_dtype_matches(m, pipeline_json):
        return False
    try:
        current_dependency_sig = dependency_sig
        if current_dependency_sig is None:
            current_dependency_sig, _ = _i0_dependency_snapshot(
                pipeline_json, full_content=True, cancel=cancel)
        if current_dependency_sig is not None and m.get("dependency_sig") != current_dependency_sig:
            return False
        current_source_sig = (
            source_signature(source, cancel=cancel) if source_sig is None else source_sig
        )
        if m.get("source_sig") != current_source_sig:
            return False
    except OSError:
        return False
    out = Path(out_dir)
    if (
        not out.is_dir()
        or _path_is_link_or_junction(out)
        or not _output_inventory_matches(out, m, cancel=cancel)
    ):
        return False
    return True


# ------------------------------------------------------------------
# Execution
# ------------------------------------------------------------------

def _foreign_output_folder_error(out_dir: Path) -> ImagingUserError:
    """Guidance when the output folder beside the input is not a SHINARI-2D cache."""

    return ImagingUserError(tr(
        "画像処理の出力先「{name}」は、SHINARI-2Dが作成したフォルダではないため上書きできません。\n"
        "そのフォルダを移動するか名前を変えてから、もう一度実行してください。"
    ).format(name=Path(out_dir).name))


@dataclass
class ImagingResult:
    """Result of ``run_imaging``."""

    ok: bool
    out_dir: Optional[Path] = None
    n_frames: int = 0
    cancelled: bool = False
    from_cache: bool = False
    message: str = ""
    elapsed_sec: float = 0.0
    context: Dict[str, Any] = field(default_factory=dict)
    # The exception behind a failure, for a specific user message (for
    # example a step area outside the images).  ``message`` stays the log text.
    error: Optional[BaseException] = None
    # For a 16-bit integer cache, written now or reused, the manifest fields
    # from integer_output_from_manifest(); None for float32.
    integer_output: Optional[Dict[str, Any]] = None


def run_imaging(
    source: Path,
    pipeline_json: str,
    out_dir: Optional[Path] = None,
    *,
    use_cache: bool = True,
    full_content: bool = False,
    cancel: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> ImagingResult:
    """Preprocess all source frames and write a numbered TIFF folder.

    The TIFFs are float32, or 16-bit integers when the I0 correction step
    sets ``save_uint16``; ``ImagingResult.integer_output`` then holds the
    scale and the unrecoverable pixel counts from the manifest.

    Parameters
    ----------
    source
        A video file, image-sequence folder, or multipage TIFF.
    pipeline_json
        A JSON string compatible with ``ProcessingPipeline.to_json()``.
    out_dir
        The output folder; defaults to ``imaging_output_dir(source, pipeline_json)``.
        Its name depends on the source path and pipeline settings.
    use_cache
        If True, reuse completed output when its manifest, current source
        signature, and output-file inventory match.
    full_content
        If True, verify all image bytes even when the statistics record matches.
        Normal reuse cannot detect content changes with identical size and time.
    cancel
        ``() -> bool``. Checked between 1 MiB hash reads and image frames.
        Cancellation discards staging output and preserves completed caches.
    progress_cb
        ``(processed, total) -> None``.
    status_cb
        ``(text) -> None`` for displaying the current phase.
    """
    start = time.monotonic()
    source = Path(source).resolve()
    if out_dir is None:
        # Include the source path and settings to separate concurrent analyses.
        out_dir = imaging_output_dir(source, pipeline_json)
    raw_out_dir = Path(out_dir)
    out_dir = raw_out_dir.parent.resolve() / raw_out_dir.name

    if not source.exists():
        return ImagingResult(
            ok=False,
            message=tr("ソースが見つかりません: {path}").format(path=str(source)),
            error=FileNotFoundError(str(source)),
        )

    if not has_enabled_steps(pipeline_json):
        return ImagingResult(ok=False, message=tr("有効な処理ステップがありません。"))

    if _paths_overlap(source, out_dir):
        return ImagingResult(
            ok=False,
            out_dir=out_dir,
            message=tr("出力フォルダの確定に失敗: {msg}").format(
                msg=tr(
                    "入力と出力フォルダは同じ場所または親子関係にできません。"
                )
            ),
            elapsed_sec=time.monotonic() - start,
        )
    if os.path.lexists(out_dir) and not _destination_is_owned_cache(
        source, out_dir
    ):
        return ImagingResult(
            ok=False,
            out_dir=out_dir,
            message=tr("出力フォルダの確定に失敗: {msg}").format(
                msg=tr(
                    "出力先は既存の画像処理キャッシュではないため、上書きできません。"
                )
            ),
            elapsed_sec=time.monotonic() - start,
            error=_foreign_output_folder_error(out_dir),
        )

    try:
        stat_before = _stat_signature(source)
        # Resolve missing active backgrounds before any cache hit can succeed.
        _, dependency_stat_before = _i0_dependency_snapshot(pipeline_json, cancel=cancel)
        _check_cancel(cancel)
        if use_cache and not full_content and is_cache_valid_quick(
                source, pipeline_json, out_dir, cancel=cancel):
            _check_cancel(cancel)
            cleanup_stale_imaging_staging(source)
            m = read_manifest(out_dir) or {}
            logger.info("imaging: キャッシュ一致のため再処理をスキップ: %s", out_dir)
            cleanup_old_imaging_caches(source, keep=(out_dir,))
            return ImagingResult(
                ok=True, out_dir=out_dir, n_frames=int(m.get("n_frames", 0)),
                from_cache=True, message=tr("キャッシュを再利用しました。"),
                elapsed_sec=time.monotonic() - start,
                integer_output=integer_output_from_manifest(m),
            )
        if status_cb:
            status_cb(tr("入力画像の内容を確認中…"))
        dependency_sig_before, dependency_stat_before = _i0_dependency_snapshot(
            pipeline_json, full_content=True, cancel=cancel)
        source_sig_before = source_signature(source, cancel=cancel)
    except ImagingCancelledError:
        return ImagingResult(ok=False, cancelled=True, n_frames=0,
                             message=tr("画像処理をキャンセルしました。"),
                             elapsed_sec=time.monotonic() - start)
    except (OSError, ValueError) as exc:
        return ImagingResult(
            ok=False,
            message=tr("読み込み失敗: {msg}").format(
                msg=f"{type(exc).__name__}: {exc}"
            ),
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )

    # Hard termination bypasses the worker's normal finally/exception cleanup.
    # Reclaim only old, verifiably abandoned staging directories; completed
    # caches remain untouched because another tab may be using them.
    cleanup_stale_imaging_staging(source)

    try:
        if status_cb:
            status_cb(tr("処理済み画像の内容を確認中…"))
        cache_valid = use_cache and is_cache_valid(
            source, pipeline_json, out_dir, source_sig=source_sig_before,
            dependency_sig=dependency_sig_before, cancel=cancel)
        _check_cancel(cancel)
        if cache_valid:
            _write_verified_stat(out_dir, stat_before, dependency_stat=dependency_stat_before)
    except ImagingCancelledError:
        return ImagingResult(ok=False, cancelled=True, message=tr("画像処理をキャンセルしました。"),
                             elapsed_sec=time.monotonic() - start)
    if cache_valid:
        m = read_manifest(out_dir) or {}
        logger.info("imaging: キャッシュ一致のため再処理をスキップ: %s", out_dir)
        cleanup_old_imaging_caches(source, keep=(out_dir,))
        return ImagingResult(
            ok=True, out_dir=out_dir, n_frames=int(m.get("n_frames", 0)),
            from_cache=True, message=tr("キャッシュを再利用しました。"),
            elapsed_sec=time.monotonic() - start,
            integer_output=integer_output_from_manifest(m),
        )

    if cancel is None:
        cancel = lambda: False  # noqa: E731

    try:
        from src.preprocess.exporters import TiffFolderWriter
        from src.preprocess.integer_output import (
            integer_input_frames,
            integer_output_record,
            plan_for_stack,
        )
        from src.preprocess.stack_io import ImageStack
        from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
        from src.preprocess.steps.optical_density import OpticalDensityStep

        pipeline = load_pipeline_from_json(pipeline_json)
    except Exception as exc:
        logger.exception("imaging: 前処理エンジン初期化に失敗")
        return ImagingResult(
            ok=False, message=f"{type(exc).__name__}: {exc}", error=exc)

    if status_cb:
        status_cb(tr("入力を読み込み中…"))
    try:
        stack = ImageStack.from_path(str(source))
    except Exception as exc:
        return ImagingResult(
            ok=False,
            message=tr("読み込み失敗: {msg}").format(
                msg=f"{type(exc).__name__}: {exc}"),
            error=exc,
        )

    # 16-bit integer output (I0 or fixed-scale OD): check settings, background,
    # and codecs before writing frames.
    try:
        fixed_plan = resolve_fixed_uint16_plan(pipeline, require_codec=True)
        for step in pipeline.steps:
            if isinstance(step, OpticalDensityStep) and step.enabled:
                step.background_snapshot(force_reload=True)
        integer_plan = None if fixed_plan is not None else plan_for_stack(pipeline, stack)
    except Exception as exc:
        stack.close()
        logger.warning("imaging: 16-bit integer output is unavailable: %s", exc)
        return ImagingResult(
            ok=False, message=f"{type(exc).__name__}: {exc}",
            elapsed_sec=time.monotonic() - start, error=exc,
        )
    frames = integer_input_frames(stack, integer_plan)

    # Each worker writes to a unique staging directory to isolate partial output.
    # The UUID isolates threads; retain the PID for abandoned-folder cleanup.
    part_dir = out_dir.with_name(
        f"{out_dir.name}.part.{os.getpid()}.{uuid.uuid4().hex}"
    )

    n_written = 0
    ctx: Dict[str, Any] = {}
    try:
        writer = TiffFolderWriter(part_dir)
        if fixed_plan is not None:
            writer.set_fixed_uint16_output(fixed_plan)
        else:
            writer.set_integer_output(integer_plan)
    except OSError as exc:
        # The staging folder is created beside the input.  A read-only or
        # full location, or a path that is too long, must be reported like
        # every other failure instead of escaping from the worker thread.
        stack.close()
        logger.exception("imaging: 出力先の作業フォルダを作成できません")
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(
            ok=False,
            message=tr(
                "処理済み画像の出力先を作成できません。\n"
                "入力と同じ場所への書込み権限、空き容量、パスの長さを確認してください。"
            ),
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )
    except BaseException:
        stack.close()
        raise
    try:
        if status_cb:
            status_cb(tr("画像処理を準備中…"))

        range_applied = {"done": False}

        def on_frame(idx: int, out_frame, _ctx: Dict[str, Any]) -> None:
            nonlocal n_written
            # Use the measured brightness/contrast range for every output TIFF.
            if not range_applied["done"]:
                bcm, bcx = _ctx.get("bc_min"), _ctx.get("bc_max")
                if bcm is not None and bcx is not None:
                    writer.set_display_range(float(bcm), float(bcx))
                range_applied["done"] = True
                if status_cb:
                    status_cb(tr("画像処理を書き出し中…"))
            writer.write_frame(idx, out_frame, frame_ctx=_ctx)
            n_written = idx + 1

        if pipeline.has_temporal_step():
            ctx = pipeline.apply_streaming_with_temporal(
                frames, ctx, on_frame=on_frame, cancel=cancel, progress_cb=progress_cb
            )
        else:
            ctx = pipeline.apply_streaming(
                frames, ctx, on_frame=on_frame, cancel=cancel, progress_cb=progress_cb
            )
    except Exception as exc:
        logger.exception("imaging: 処理中に失敗")
        writer.close()
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(
            ok=False, n_frames=n_written,
            message=f"{type(exc).__name__}: {exc}",
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )
    finally:
        try:
            writer.close()
        finally:
            stack.close()

    if ctx.get("_cancelled"):
        shutil.rmtree(part_dir, ignore_errors=True)
        logger.info("imaging: キャンセルにより部分出力 (%d frames) を破棄", n_written)
        return ImagingResult(
            ok=False, cancelled=True, n_frames=n_written,
            message=tr("キャンセルされました（部分出力は破棄）。"),
            elapsed_sec=time.monotonic() - start,
        )

    try:
        if status_cb:
            status_cb(tr("入力画像の変更を確認中…"))
        source_sig_after = source_signature(source, cancel=cancel)
        dependency_sig_after, dependency_stat_after = _i0_dependency_snapshot(
            pipeline_json, full_content=True, cancel=cancel)
    except ImagingCancelledError:
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(ok=False, cancelled=True, n_frames=n_written,
                             message=tr("画像処理をキャンセルしました。"),
                             elapsed_sec=time.monotonic() - start)
    except (OSError, ValueError) as exc:
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(
            ok=False,
            n_frames=n_written,
            message=tr("読み込み失敗: {msg}").format(
                msg=f"{type(exc).__name__}: {exc}"
            ),
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )
    stat_changed = False
    if source_sig_after == source_sig_before:
        try:
            stat_changed = _stat_signature(source) != stat_before
        except OSError:
            stat_changed = True
    if (source_sig_after != source_sig_before or stat_changed
            or dependency_sig_after != dependency_sig_before
            or dependency_stat_after != dependency_stat_before):
        shutil.rmtree(part_dir, ignore_errors=True)
        logger.warning("imaging: input changed while preprocessing: %s", source)
        return ImagingResult(
            ok=False,
            n_frames=n_written,
            message=tr("読み込み失敗: {msg}").format(
                msg=tr("画像処理画面で設定と入力を読み込み直してください。")
            ),
            elapsed_sec=time.monotonic() - start,
            error=ImagingUserError(tr(
                "画像処理の途中で入力が変わったため、出力を破棄しました。\n"
                "入力を開き直してから、もう一度実行してください。"
            )),
        )

    try:
        if status_cb:
            status_cb(tr("書き出した画像の内容を確認中…"))
        output_inventory = _build_output_inventory(part_dir, cancel=cancel)
        output_records = output_inventory["files"]
        if len(output_records) != n_written or not output_records:
            raise OSError(
                f"cache output count mismatch: wrote={n_written}, "
                f"inventory={len(output_records)}"
            )
    except ImagingCancelledError:
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(ok=False, cancelled=True, n_frames=n_written,
                             message=tr("画像処理をキャンセルしました。"),
                             elapsed_sec=time.monotonic() - start)
    except OSError as exc:
        logger.exception("imaging: completed output inventory validation failed")
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(
            ok=False,
            out_dir=out_dir,
            n_frames=n_written,
            message=tr("出力フォルダの確定に失敗: {msg}").format(
                msg=tr("処理済み画像の一覧を検証できませんでした。")
            ),
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )

    from src.version import __version__

    manifest = {
        "version": _MANIFEST_VERSION,
        "application_version": __version__,
        "completed": True,
        "source": str(source),
        "output_location_sha256": _cache_location_digest(out_dir),
        "source_sig": source_sig_after,
        "pipeline_sha256": pipeline_sha256(pipeline_json),
        "pipeline": json.loads(pipeline_json),
        "n_frames": len(output_records),
        "output_inventory": output_inventory,
        "bc_min": ctx.get("bc_min"),
        "bc_max": ctx.get("bc_max"),
        "created": datetime.now(timezone.utc).isoformat(),
        "output_dtype": "float32",
    }
    if fixed_plan is not None:
        manifest.update({
            "output_dtype": "uint16",
            "fixed_uint16_encoding": True,
            "fixed_offset": float(fixed_plan.offset),
            "fixed_scale": float(fixed_plan.scale),
            "fixed_summary": writer.fixed_manifest_summary(),
        })
    elif integer_plan is not None:
        # The background's content digest is already in dependency_sig.
        manifest.update(integer_output_record(integer_plan, writer))

    if dependency_sig_after is not None:
        manifest["dependency_sig"] = dependency_sig_after

    # Write metadata before promoting the completed staging folder.
    try:
        _check_cancel(cancel)
        (part_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _check_cancel(cancel)
        _write_verified_stat(part_dir, stat_before, dependency_stat=dependency_stat_after)
        old_cache_tombstone: Optional[Path] = None
        with _promotion_lock(out_dir):
            # Use the lease-creation lock while checking and replacing caches.
            with _source_cache_guard(source, out_dir.parent):
                # Another same-pipeline worker may have completed while this
                # worker was processing. Reuse that complete result.
                if use_cache and is_cache_valid(
                    source,
                    pipeline_json,
                    out_dir,
                    source_sig=source_sig_after,
                    dependency_sig=dependency_sig_after,
                    cancel=cancel,
                ):
                    shutil.rmtree(part_dir, ignore_errors=True)
                    existing = read_manifest(out_dir) or {}
                    return ImagingResult(
                        ok=True,
                        out_dir=out_dir,
                        n_frames=int(existing.get("n_frames", n_written)),
                        from_cache=True,
                        message=tr("キャッシュを再利用しました。"),
                        elapsed_sec=time.monotonic() - start,
                        integer_output=integer_output_from_manifest(existing),
                    )
                _check_cancel(cancel)
                if os.path.lexists(out_dir):
                    if not _destination_is_owned_cache(source, out_dir):
                        shutil.rmtree(part_dir, ignore_errors=True)
                        return ImagingResult(
                            ok=False,
                            out_dir=out_dir,
                            n_frames=n_written,
                            message=tr(
                                "出力フォルダの確定に失敗: {msg}"
                            ).format(
                                msg=tr(
                                    "出力先は既存の画像処理キャッシュではないため、上書きできません。"
                                )
                            ),
                            elapsed_sec=time.monotonic() - start,
                            error=_foreign_output_folder_error(out_dir),
                        )
                    if _has_live_imaging_cache_lease(out_dir):
                        shutil.rmtree(part_dir, ignore_errors=True)
                        return ImagingResult(
                            ok=False,
                            out_dir=out_dir,
                            n_frames=n_written,
                            message=tr("出力フォルダの確定に失敗: {msg}").format(
                                msg=tr(
                                    "別の処理が実行中です。完了してから再度実行してください。"
                                )
                            ),
                            elapsed_sec=time.monotonic() - start,
                            error=ImagingUserError(tr(
                                "同じ画像処理の出力を別の処理が使用中のため、作り直せません。\n"
                                "その処理が終わってから、もう一度実行してください。"
                            )),
                        )
                    old_cache_tombstone = out_dir.with_name(
                        f"{out_dir.name}.delete.{os.getpid()}.{uuid.uuid4().hex}"
                    )
                    os.replace(out_dir, old_cache_tombstone)
                try:
                    os.replace(part_dir, out_dir)
                except OSError:
                    if (
                        old_cache_tombstone is not None
                        and old_cache_tombstone.exists()
                        and not out_dir.exists()
                    ):
                        os.replace(old_cache_tombstone, out_dir)
                    raise
        if old_cache_tombstone is not None:
            try:
                shutil.rmtree(old_cache_tombstone, ignore_errors=False)
            except OSError:
                logger.warning(
                    "imaging: replaced cache tombstone could not be removed: %s",
                    old_cache_tombstone,
                    exc_info=True,
                )
    except ImagingCancelledError:
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(ok=False, cancelled=True, n_frames=n_written,
                             message=tr("画像処理をキャンセルしました。"),
                             elapsed_sec=time.monotonic() - start)
    except OSError as exc:
        shutil.rmtree(part_dir, ignore_errors=True)
        return ImagingResult(
            ok=False, n_frames=n_written,
            message=tr("出力フォルダの確定に失敗: {msg}").format(msg=str(exc)),
            elapsed_sec=time.monotonic() - start,
            error=exc,
        )

    cleanup_old_imaging_caches(source, keep=(out_dir,))
    logger.info("imaging: 完了 %d frames → %s (%.1fs)", n_written, out_dir, time.monotonic() - start)
    return ImagingResult(
        ok=True, out_dir=out_dir, n_frames=len(output_records),
        message=tr("{n} フレームを処理しました。").format(
            n=len(output_records)
        ),
        elapsed_sec=time.monotonic() - start,
        context={k: v for k, v in ctx.items() if isinstance(v, (int, float, str, bool))},
        integer_output=integer_output_from_manifest(manifest),
    )
