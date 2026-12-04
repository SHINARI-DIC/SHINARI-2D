"""Checkpoints for the simple optimizer's survey of all selected frames.

This survey, called Stage 2, compares each target frame with both the first
frame and its immediate predecessor. Checkpoints retain pair summaries and
point counts, without full DIC grids. Each JSON record includes a content hash
and the hash of the caller-supplied calculation configuration. Input files are
hashed separately and recorded in an input manifest.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import uuid
from typing import Any, Callable, Mapping, Optional, Sequence

from .optimizer_survey import PairSurveyEvidence


STAGE2_CALCULATION_CONTRACT_VERSION = "stage2-full-recording/4"
DEFAULT_STAGE2_CHECKPOINT_CHUNK_SIZE = 64
_MANIFEST_SCHEMA = "shinari/simple-optimizer-input-manifest/1"
_CONTRACT_SCHEMA = "shinari/simple-optimizer-run-contract/1"
_CHUNK_SCHEMA = "shinari/simple-optimizer-checkpoint-chunk/1"
_COMPLETION_SCHEMA = "shinari/simple-optimizer-checkpoint-completion/1"
_MAX_JSON_BYTES = 16 * 1024 * 1024
_HASH_BLOCK_BYTES = 4 * 1024 * 1024
_HASH_THREADS = 8
_HASH_WAIT_SECONDS = 0.05
_CHUNK_NAME =re.compile(r"^chunk_(\d{6,})_(\d{6,})$")
_RUN_NAME_LENGTH = 20

PhaseCallback = Callable[[str, str], None]
CancelCallback = Callable[[], bool]


class Stage2ResumeError(RuntimeError):
    """Base class for checkpoint preparation and validation failures."""


class Stage2ResumeCancelled(Stage2ResumeError):
    """Raised when cancellation is requested while hashing the input."""


class Stage2ResumeCheckpointError(Stage2ResumeError):
    """Raised when a stored checkpoint is incomplete or fails validation."""


class Stage2ResumePathTooLongError(Stage2ResumeError):
    """A generated checkpoint path would exceed Windows' normal path limit."""

    def __init__(self, path: Path, length: int) -> None:
        self.path = path
        self.path_length = length
        super().__init__(
            f"checkpoint file path needs {length} UTF-16 units; maximum is 259")


def longest_stage2_checkpoint_path(
    root: Path, *, max_target_index: int = 999999,
    run_name: Optional[str] = None,
) -> Path:
    """Include published and temporary files for a new or selected legacy run."""
    root = Path(os.path.abspath(os.fspath(root)))
    run = root / (run_name if run_name is not None else "0" * _RUN_NAME_LENGTH)
    temporary = ".tmp-" + "0" * 12
    last = max(1, int(max_target_index))
    # Format widths are minima, so recordings beyond six digits need more room.
    chunk = f"chunk_{last:06d}_{last:06d}"
    candidates = (
        root / temporary / "input_manifest.json",
        root / temporary / "contract.json",
        run / "input_manifest.json",
        run / "contract.json",
        run / "chunks" / temporary / "record.json",
        run / "chunks" / chunk / "record.json",
        run / temporary / "record.json",
        run / "completion" / "record.json",
    )
    return max(candidates, key=lambda path: len(str(path).encode("utf-16-le")))


def validate_stage2_checkpoint_path(
    root: Path, *, max_target_index: int = 999999,
    run_name: Optional[str] = None,
) -> None:
    """Reject overlong Windows paths before hashing input or writing chunks."""
    if os.name != "nt":
        return
    path = longest_stage2_checkpoint_path(
        root, max_target_index=max_target_index, run_name=run_name)
    length = len(str(path).encode("utf-16-le")) // 2
    if length >= 260:  # MAX_PATH includes the terminating NUL.
        raise Stage2ResumePathTooLongError(path, length)


@dataclass(frozen=True)
class Stage2InputFileIdentity:
    """File order, content hash, and filesystem metadata used for resuming."""

    order: int
    label: str
    absolute_path: str
    size_bytes: int
    mtime_ns: int
    sha256: str

    def content_payload(self) -> dict[str, Any]:
        return {
            "order": int(self.order),
            "label": str(self.label),
            "size_bytes": int(self.size_bytes),
            "sha256": str(self.sha256),
        }

    def manifest_payload(self) -> dict[str, Any]:
        return {
            **self.content_payload(),
            "absolute_path": str(self.absolute_path),
            "mtime_ns": int(self.mtime_ns),
        }


@dataclass(frozen=True)
class Stage2InputIdentity:
    """Selected frame range and content hashes of its physical input files."""

    source_path: str
    source_mode: str
    analysis_start: int
    analysis_end: int
    analysis_step: int
    frame_count: int
    files: tuple[Stage2InputFileIdentity, ...]
    content_sha256: str
    total_size_bytes: int

    def content_payload(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_mode": self.source_mode,
            "analysis_start": self.analysis_start,
            "analysis_end": self.analysis_end,
            "analysis_step": self.analysis_step,
            "frame_count": self.frame_count,
            "file_count": len(self.files),
            "total_size_bytes": self.total_size_bytes,
            "content_sha256": self.content_sha256,
            "files": [item.content_payload() for item in self.files],
        }

    def manifest_payload(self) -> dict[str, Any]:
        return {
            **self.content_payload(),
            "files": [item.manifest_payload() for item in self.files],
        }

    def verify_metadata_unchanged(self) -> None:
        """Reject missing files or changes to their sizes or modification times."""

        for item in self.files:
            path = Path(item.absolute_path)
            try:
                stat = path.stat()
            except OSError as exc:
                raise Stage2ResumeError(
                    f"input disappeared during analysis: {path}") from exc
            if int(stat.st_size) != item.size_bytes or int(stat.st_mtime_ns) != item.mtime_ns:
                raise Stage2ResumeError(
                    f"input changed during analysis: {path}")

    def verify_range_matches_loader(self, loader: object) -> None:
        """Reject another source or range, without listing the selected files."""

        source = Path(str(getattr(loader, "source_path", ""))).resolve()
        mode = str(getattr(loader, "mode", "unknown") or "unknown")
        start = int(getattr(loader, "start", 0))
        step = max(1, int(getattr(loader, "step", 1)))
        frame_count = int(loader.total_frames())
        raw_end = getattr(loader, "end", None)
        end = int(raw_end) if raw_end is not None else start + frame_count * step
        if (
                str(source) != self.source_path
                or mode != self.source_mode
                or start != self.analysis_start
                or end != self.analysis_end
                or step != self.analysis_step
                or frame_count != self.frame_count):
            raise Stage2ResumeError(
                "input identity does not describe the current loader selection")

    def verify_matches_loader(self, loader: object) -> None:
        """Reject using this identity with another source or selected range."""

        self.verify_range_matches_loader(loader)
        selected_paths = tuple(str(path) for path in _selected_source_files(loader))
        identity_paths = tuple(item.absolute_path for item in self.files)
        if selected_paths != identity_paths:
            raise Stage2ResumeError(
                "input identity does not describe the current loader selection")
        self.verify_metadata_unchanged()


@dataclass(frozen=True)
class Stage2CheckpointRecord:
    """Pair summaries for one target, using the first and preceding frames."""

    target_index: int
    fixed_pair: PairSurveyEvidence
    adjacent_pair: PairSurveyEvidence
    fixed_point_count: int
    fixed_valid_point_count: int
    adjacent_point_count: int
    adjacent_valid_point_count: int


@dataclass(frozen=True)
class LoadedStage2Checkpoints:
    """Saved records, accumulated elapsed time, and hashes of their chunks."""

    records: tuple[Stage2CheckpointRecord, ...]
    elapsed_seconds: float
    chunk_sha256: tuple[str, ...]


@dataclass(frozen=True)
class PublishedStage2Checkpoint:
    """Content hash and elapsed time of a chunk stored on disk."""

    self_sha256: str
    elapsed_seconds: float


def canonical_sha256(value: Any) -> str:
    """Hash sorted-key, compact UTF-8 JSON, rejecting non-finite numbers."""

    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _json_ready(value: Any) -> Any:
    """Convert structured values to JSON types, using null for non-finite floats."""

    if dataclasses.is_dataclass(value):
        return _json_ready(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _cancelled(cancel_cb: Optional[CancelCallback]) -> bool:
    return bool(cancel_cb is not None and cancel_cb())


def _hash_file(path: Path, cancel_cb: Optional[CancelCallback]) -> tuple[int, int, str]:
    try:
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                if _cancelled(cancel_cb):
                    raise Stage2ResumeCancelled(
                        "input fingerprinting was cancelled")
                block = stream.read(_HASH_BLOCK_BYTES)
                if not block:
                    break
                digest.update(block)
        after = path.stat()
    except Stage2ResumeCancelled:
        raise
    except OSError as exc:
        raise Stage2ResumeError(f"could not hash input file: {path}") from exc
    if (
        int(before.st_size) != int(after.st_size)
        or int(before.st_mtime_ns) != int(after.st_mtime_ns)
    ):
        raise Stage2ResumeError(f"input changed while it was being hashed: {path}")
    return int(after.st_size), int(after.st_mtime_ns), digest.hexdigest()


def _hash_files(
    paths: Sequence[Path],
    cancel_cb: Optional[CancelCallback],
) -> list[tuple[int, int, str]]:
    """Hash files on up to eight threads, returning results in input order.

    ``cancel_cb`` stays on the calling thread. Results are taken in order, so
    the error raised is the one a file-by-file loop would have reached first.
    """

    workers = min(_HASH_THREADS, len(paths), os.cpu_count() or 1)
    results: list[tuple[int, int, str]] = []
    if workers <= 1:
        for path in paths:
            if _cancelled(cancel_cb):
                raise Stage2ResumeCancelled("input fingerprinting was cancelled")
            results.append(_hash_file(path, cancel_cb))
        return results

    stop = threading.Event()
    pending: deque[Future] = deque()

    def take_oldest() -> None:
        future = pending.popleft()
        while not future.done():
            if _cancelled(cancel_cb):
                raise Stage2ResumeCancelled("input fingerprinting was cancelled")
            wait((future,), timeout=_HASH_WAIT_SECONDS)
        results.append(future.result())

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="optimizer-hash",
    ) as pool:
        try:
            for path in paths:
                if _cancelled(cancel_cb):
                    raise Stage2ResumeCancelled(
                        "input fingerprinting was cancelled")
                pending.append(pool.submit(_hash_file, path, stop.is_set))
                while len(pending) >= 2 * workers:
                    take_oldest()
            while pending:
                take_oldest()
        except BaseException:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return results


def _selected_source_files(loader: object) -> tuple[Path, ...]:
    provider = getattr(loader, "selected_source_files", None)
    if callable(provider):
        paths = tuple(Path(path).resolve() for path in provider())
    else:
        source = Path(str(getattr(loader, "source_path", ""))).resolve()
        paths = (source,) if source.is_file() else ()
    if not paths:
        raise Stage2ResumeError(
            "the loader did not expose any selected physical input files")
    if len(set(paths)) != len(paths):
        raise Stage2ResumeError("the selected input file inventory is not unique")
    return paths


def fingerprint_stage2_input(
    loader: object,
    *,
    phase_cb: Optional[PhaseCallback] = None,
    cancel_cb: Optional[CancelCallback] = None,
) -> Stage2InputIdentity:
    """Hash each selected physical input file in the order provided by the loader."""

    if phase_cb is not None:
        phase_cb("input_fingerprint", "hashing every selected input file")
    source = Path(str(getattr(loader, "source_path", ""))).resolve()
    mode = str(getattr(loader, "mode", "unknown") or "unknown")
    start = int(getattr(loader, "start", 0))
    step = max(1, int(getattr(loader, "step", 1)))
    frame_count = int(loader.total_frames())
    raw_end = getattr(loader, "end", None)
    end = int(raw_end) if raw_end is not None else start + frame_count * step
    paths = _selected_source_files(loader)
    if mode == "folder" and len(paths) != frame_count:
        raise Stage2ResumeError(
            "selected folder file count does not match the loader frame count")
    files = []
    total_size = 0
    hashes = _hash_files(paths, cancel_cb)
    for order, (path, (size, mtime_ns, digest)) in enumerate(zip(paths, hashes)):
        try:
            label = path.relative_to(source).as_posix() if mode == "folder" else path.name
        except ValueError:
            label = path.name
        files.append(Stage2InputFileIdentity(
            order=order,
            label=label,
            absolute_path=str(path),
            size_bytes=size,
            mtime_ns=mtime_ns,
            sha256=digest,
        ))
        total_size += size
    content_basis = {
        "source_mode": mode,
        "analysis_start": start,
        "analysis_end": end,
        "analysis_step": step,
        "frame_count": frame_count,
        "files": [item.content_payload() for item in files],
    }
    return Stage2InputIdentity(
        source_path=str(source),
        source_mode=mode,
        analysis_start=start,
        analysis_end=end,
        analysis_step=step,
        frame_count=frame_count,
        files=tuple(files),
        content_sha256=canonical_sha256(content_basis),
        total_size_bytes=total_size,
    )


def _reject_nonfinite_json(value: str):
    raise Stage2ResumeCheckpointError(
        f"non-finite JSON value is not allowed: {value}")


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise Stage2ResumeCheckpointError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_redirecting_path(path: Path) -> bool:
    """Return whether a path is a symlink or Windows directory junction."""

    try:
        is_junction = getattr(path, "is_junction", None)
        return bool(
            path.is_symlink()
            or (callable(is_junction) and is_junction())
        )
    except OSError as exc:
        raise Stage2ResumeCheckpointError(
            f"could not inspect checkpoint path: {path}") from exc


def _reject_redirecting_path(path: Path, *, name: str) -> None:
    if _is_redirecting_path(path):
        raise Stage2ResumeCheckpointError(
            f"{name} must not be a symbolic link or directory junction")


def _reject_redirecting_components(path: Path, *, name: str) -> None:
    """Reject symbolic links or junctions in a path and its existing ancestors."""

    absolute = Path(os.path.abspath(os.fspath(path)))
    for component in (absolute, *absolute.parents):
        _reject_redirecting_path(component, name=name)


def _require_resolved_within(path: Path, parent: Path, *, name: str) -> None:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=False))
    except (OSError, ValueError) as exc:
        raise Stage2ResumeCheckpointError(
            f"{name} resolves outside its checkpoint parent") from exc


def _read_json(path: Path) -> Any:
    _reject_redirecting_components(path, name="checkpoint JSON")
    try:
        size = path.stat().st_size
        if size > _MAX_JSON_BYTES:
            raise Stage2ResumeCheckpointError(
                f"checkpoint JSON is larger than 16 MiB: {path}")
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite_json,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except Stage2ResumeCheckpointError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise Stage2ResumeCheckpointError(
            f"could not read checkpoint JSON: {path}") from exc


def _envelope(schema: str, contract_sha256: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    base = {
        "schema": str(schema),
        "contract_sha256": str(contract_sha256),
        "payload": _json_ready(dict(payload)),
    }
    return {**base, "self_sha256": canonical_sha256(base)}


def _unwrap(
    value: Any,
    *,
    schema: str,
    contract_sha256: str,
    name: str,
) -> tuple[Mapping[str, Any], str]:
    if not isinstance(value, Mapping) or set(value) != {
            "schema", "contract_sha256", "payload", "self_sha256"}:
        raise Stage2ResumeCheckpointError(f"{name} envelope fields are invalid")
    if value["schema"] != schema:
        raise Stage2ResumeCheckpointError(f"{name} schema is unsupported")
    if value["contract_sha256"] != contract_sha256:
        raise Stage2ResumeCheckpointError(f"{name} contract hash does not match")
    self_hash = value["self_sha256"]
    if not _valid_sha256(self_hash):
        raise Stage2ResumeCheckpointError(f"{name} self hash is invalid")
    base = {
        "schema": value["schema"],
        "contract_sha256": value["contract_sha256"],
        "payload": value["payload"],
    }
    if canonical_sha256(base) != self_hash:
        raise Stage2ResumeCheckpointError(f"{name} self hash does not match")
    if not isinstance(value["payload"], Mapping):
        raise Stage2ResumeCheckpointError(f"{name} payload must be an object")
    return value["payload"], str(self_hash)


def _valid_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _write_json_file(path: Path, value: Mapping[str, Any]) -> None:
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_directory(final_path: Path, files: Mapping[str, Mapping[str, Any]]) -> None:
    parent = final_path.parent
    _reject_redirecting_components(
        parent, name="checkpoint parent directory")
    parent.mkdir(parents=True, exist_ok=True)
    _reject_redirecting_components(
        parent, name="checkpoint parent directory")
    _require_resolved_within(
        final_path, parent, name="published checkpoint directory")
    _reject_redirecting_components(
        final_path, name="published checkpoint directory")
    # Use a short temporary name to limit path length on Windows;
    # the final directory name may already contain a 64-character hash.
    temporary = parent / f".tmp-{uuid.uuid4().hex[:12]}"
    try:
        temporary.mkdir()
        for name, payload in files.items():
            _write_json_file(temporary / name, payload)
        os.rename(temporary, final_path)
    except FileExistsError:
        # Another writer created the destination. The caller validates its
        # contents before reusing it.
        pass
    except OSError:
        if final_path.exists():
            pass
        else:
            raise
    finally:
        if temporary.exists():
            # Check for redirection or escape from the parent before cleanup.
            try:
                _reject_redirecting_components(
                    temporary, name="temporary checkpoint directory")
            except Stage2ResumeCheckpointError:
                pass
            else:
                try:
                    _require_resolved_within(
                        temporary, parent,
                        name="temporary checkpoint directory")
                except Stage2ResumeCheckpointError:
                    pass
                else:
                    shutil.rmtree(temporary, ignore_errors=True)


def _pair_payload(pair: PairSurveyEvidence) -> dict[str, Any]:
    payload = dataclasses.asdict(pair)
    payload.pop("tiles", None)
    return _json_ready(payload)


_PAIR_FIELDS = (
    "reference_index", "target_index", "coverage", "median_zncc",
    "edge_fraction", "classification", "classification_reason",
    "affine_components", "residual_median_px", "residual_support_fraction",
    "local_residual_threshold_px", "rigid_null_residual_p95_px",
    "evidence_state", "motion_median_px", "motion_p95_px",
)


def _strict_int(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise Stage2ResumeCheckpointError(f"{name} is not a valid integer")
    return int(value)


def _finite_or_nan(value: Any, name: str) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Stage2ResumeCheckpointError(f"{name} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise Stage2ResumeCheckpointError(f"{name} is not finite")
    return result


def _pair_from_payload(value: Any, *, name: str) -> PairSurveyEvidence:
    if not isinstance(value, Mapping) or set(value) != set(_PAIR_FIELDS):
        raise Stage2ResumeCheckpointError(f"{name} fields are invalid")
    affine = value["affine_components"]
    if not isinstance(affine, list):
        raise Stage2ResumeCheckpointError(f"{name}.affine_components is invalid")
    affine_values = tuple(
        _finite_or_nan(item, f"{name}.affine_components") for item in affine)
    classification = value["classification"]
    if not isinstance(classification, str) or classification not in {
            "global_rigid", "uniaxial", "local", "mixed", "unknown"}:
        raise Stage2ResumeCheckpointError(f"{name}.classification is invalid")
    for text_key in ("classification_reason", "evidence_state"):
        if not isinstance(value[text_key], str):
            raise Stage2ResumeCheckpointError(f"{name}.{text_key} is invalid")
    if value["evidence_state"] not in {
            "qc_invalid", "neutral", "active_classified", "active_ambiguous"}:
        raise Stage2ResumeCheckpointError(f"{name}.evidence_state is invalid")
    coverage = _finite_or_nan(value["coverage"], f"{name}.coverage")
    edge_fraction = _finite_or_nan(
        value["edge_fraction"], f"{name}.edge_fraction")
    for bounded, bounded_name in (
        (coverage, "coverage"), (edge_fraction, "edge_fraction"),
    ):
        if not 0.0 <= bounded <= 1.0:
            raise Stage2ResumeCheckpointError(
                f"{name}.{bounded_name} is outside [0, 1]")
    return PairSurveyEvidence(
        reference_index=_strict_int(
            value["reference_index"], f"{name}.reference_index"),
        target_index=_strict_int(
            value["target_index"], f"{name}.target_index", 1),
        tiles=(),
        coverage=coverage,
        median_zncc=_finite_or_nan(value["median_zncc"], f"{name}.median_zncc"),
        edge_fraction=edge_fraction,
        classification=classification,
        classification_reason=str(value["classification_reason"]),
        affine_components=affine_values,
        residual_median_px=_finite_or_nan(
            value["residual_median_px"], f"{name}.residual_median_px"),
        residual_support_fraction=_finite_or_nan(
            value["residual_support_fraction"],
            f"{name}.residual_support_fraction"),
        local_residual_threshold_px=_finite_or_nan(
            value["local_residual_threshold_px"],
            f"{name}.local_residual_threshold_px"),
        rigid_null_residual_p95_px=_finite_or_nan(
            value["rigid_null_residual_p95_px"],
            f"{name}.rigid_null_residual_p95_px"),
        evidence_state=str(value["evidence_state"]),
        motion_median_px=_finite_or_nan(
            value["motion_median_px"], f"{name}.motion_median_px"),
        motion_p95_px=_finite_or_nan(
            value["motion_p95_px"], f"{name}.motion_p95_px"),
    )


def _record_payload(record: Stage2CheckpointRecord) -> dict[str, Any]:
    return {
        "target_index": record.target_index,
        "fixed_pair": _pair_payload(record.fixed_pair),
        "adjacent_pair": _pair_payload(record.adjacent_pair),
        "fixed_point_count": record.fixed_point_count,
        "fixed_valid_point_count": record.fixed_valid_point_count,
        "adjacent_point_count": record.adjacent_point_count,
        "adjacent_valid_point_count": record.adjacent_valid_point_count,
    }


def _record_from_payload(value: Any, *, expected_target: int) -> Stage2CheckpointRecord:
    fields = {
        "target_index", "fixed_pair", "adjacent_pair", "fixed_point_count",
        "fixed_valid_point_count", "adjacent_point_count",
        "adjacent_valid_point_count",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise Stage2ResumeCheckpointError("checkpoint record fields are invalid")
    target = _strict_int(value["target_index"], "target_index", 1)
    if target != expected_target:
        raise Stage2ResumeCheckpointError("checkpoint target order is not contiguous")
    fixed = _pair_from_payload(value["fixed_pair"], name="fixed_pair")
    adjacent = _pair_from_payload(value["adjacent_pair"], name="adjacent_pair")
    if fixed.reference_index != 0 or fixed.target_index != target:
        raise Stage2ResumeCheckpointError("fixed-reference pair identity is invalid")
    if adjacent.reference_index != target - 1 or adjacent.target_index != target:
        raise Stage2ResumeCheckpointError("adjacent-reference pair identity is invalid")
    fixed_points = _strict_int(value["fixed_point_count"], "fixed_point_count")
    fixed_valid = _strict_int(
        value["fixed_valid_point_count"], "fixed_valid_point_count")
    adjacent_points = _strict_int(
        value["adjacent_point_count"], "adjacent_point_count")
    adjacent_valid = _strict_int(
        value["adjacent_valid_point_count"], "adjacent_valid_point_count")
    if fixed_valid > fixed_points or adjacent_valid > adjacent_points:
        raise Stage2ResumeCheckpointError("checkpoint valid-point count is impossible")
    return Stage2CheckpointRecord(
        target_index=target,
        fixed_pair=fixed,
        adjacent_pair=adjacent,
        fixed_point_count=fixed_points,
        fixed_valid_point_count=fixed_valid,
        adjacent_point_count=adjacent_points,
        adjacent_valid_point_count=adjacent_valid,
    )


class Stage2ResumeStore:
    """Create or validate checkpoint storage for one input and configuration.

    The caller supplies calculation_contract: the settings that identify the
    calculation. A short hash prefix names new run directories; full hashes
    in every saved envelope prevent reusing a colliding prefix. Legacy run
    directories retain their full hash names and remain resumable.
    """

    def __init__(
        self,
        root: Path,
        identity: Stage2InputIdentity,
        calculation_contract: Mapping[str, Any],
        *,
        chunk_size: int = DEFAULT_STAGE2_CHECKPOINT_CHUNK_SIZE,
    ) -> None:
        # Preserve the lexical location long enough to reject a link or
        # junction at the configured root instead of silently following it.
        self.root = Path(os.path.abspath(os.fspath(root)))
        _reject_redirecting_components(self.root, name="checkpoint root")
        self.identity = identity
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError("checkpoint chunk size must be positive")
        contract = _json_ready(dict(calculation_contract))
        if not isinstance(contract, Mapping):
            raise ValueError("calculation contract must be an object")
        self.contract_payload = dict(contract)
        self.contract_sha256 = canonical_sha256(self.contract_payload)
        legacy_run = self.root / self.contract_sha256
        # Do not rename existing checkpoints or restart a partially completed
        # legacy run. lexists also preserves fail-closed handling of a broken
        # redirect at the legacy name, rather than silently ignoring it.
        self.run_dir = (
            legacy_run if os.path.lexists(legacy_run)
            else self.root / self.contract_sha256[:_RUN_NAME_LENGTH])
        validate_stage2_checkpoint_path(
            self.root, max_target_index=max(1, identity.frame_count - 1),
            run_name=self.run_dir.name)
        self.chunks_dir = self.run_dir / "chunks"
        self._prepare_run_directory()

    def _prepare_run_directory(self) -> None:
        _require_resolved_within(
            self.run_dir, self.root, name="checkpoint run directory")
        _reject_redirecting_components(
            self.run_dir, name="checkpoint run directory")
        manifest = _envelope(
            _MANIFEST_SCHEMA, self.contract_sha256,
            self.identity.manifest_payload())
        contract = _envelope(
            _CONTRACT_SCHEMA, self.contract_sha256,
            self.contract_payload)
        if not self.run_dir.exists():
            _publish_directory(self.run_dir, {
                "input_manifest.json": manifest,
                "contract.json": contract,
            })
        _reject_redirecting_components(
            self.run_dir, name="checkpoint run directory")
        if not self.run_dir.is_dir():
            raise Stage2ResumeCheckpointError(
                "checkpoint run path is not a directory")
        _require_resolved_within(
            self.chunks_dir, self.run_dir, name="checkpoint chunks directory")
        _reject_redirecting_components(
            self.chunks_dir, name="checkpoint chunks directory")
        allowed = {
            "input_manifest.json", "contract.json", "chunks", "completion",
        }
        for path in self.run_dir.iterdir():
            if path.name.startswith(".") and ".tmp-" in path.name:
                continue
            _require_resolved_within(
                path, self.run_dir, name="published run entry")
            _reject_redirecting_components(
                path, name="published run entry")
            if path.name not in allowed:
                raise Stage2ResumeCheckpointError(
                    f"unexpected published run entry: {path.name}")
        saved_contract, _ = _unwrap(
            _read_json(self.run_dir / "contract.json"),
            schema=_CONTRACT_SCHEMA,
            contract_sha256=self.contract_sha256,
            name="contract",
        )
        if dict(saved_contract) != self.contract_payload:
            raise Stage2ResumeCheckpointError(
                "checkpoint contract content does not match")
        saved_manifest, _ = _unwrap(
            _read_json(self.run_dir / "input_manifest.json"),
            schema=_MANIFEST_SCHEMA,
            contract_sha256=self.contract_sha256,
            name="input manifest",
        )
        if _manifest_content_projection(saved_manifest) != self.identity.content_payload():
            raise Stage2ResumeCheckpointError(
                "checkpoint input manifest does not match the current input bytes")
        if (self.run_dir / "completion").exists() and not self.chunks_dir.exists():
            raise Stage2ResumeCheckpointError(
                "checkpoint completion exists without a chunks directory")
        # Create the chunks directory only after validating the saved header.
        self.chunks_dir.mkdir(exist_ok=True)
        _reject_redirecting_components(
            self.chunks_dir, name="checkpoint chunks directory")

    def _published_chunk_snapshot(self) -> tuple[str, ...]:
        _reject_redirecting_components(
            self.chunks_dir, name="checkpoint chunks directory")
        return tuple(sorted(
            path.name
            for path in self.chunks_dir.iterdir()
            if not (path.name.startswith(".") and ".tmp-" in path.name)
        ))

    def load(self, *, expected_pair_count: int) -> LoadedStage2Checkpoints:
        """Load saved chunks; retry once if the chunk directory entries change."""

        for attempt in range(2):
            before = self._published_chunk_snapshot()
            try:
                loaded = self._load_once(expected_pair_count=expected_pair_count)
            except Stage2ResumeCheckpointError:
                after = self._published_chunk_snapshot()
                if attempt == 0 and after != before:
                    continue
                raise
            after = self._published_chunk_snapshot()
            if after == before:
                return loaded
        raise Stage2ResumeCheckpointError(
            "checkpoint chunks changed repeatedly while they were being validated")

    def _load_once(self, *, expected_pair_count: int) -> LoadedStage2Checkpoints:
        expected_pairs = int(expected_pair_count)
        if expected_pairs < 1:
            raise ValueError("expected pair count must be positive")
        entries = []
        for path in self.chunks_dir.iterdir():
            if path.name.startswith(".") and ".tmp-" in path.name:
                continue
            _require_resolved_within(
                path, self.chunks_dir, name="checkpoint chunk")
            _reject_redirecting_components(path, name="checkpoint chunk")
            match = _CHUNK_NAME.fullmatch(path.name)
            if match is None or not path.is_dir():
                raise Stage2ResumeCheckpointError(
                    f"unexpected published checkpoint entry: {path.name}")
            entries.append((int(match.group(1)), int(match.group(2)), path))
        entries.sort()
        records = []
        elapsed = 0.0
        hashes = []
        expected_start = 1
        for start, end, path in entries:
            if start != expected_start:
                raise Stage2ResumeCheckpointError(
                    "published checkpoint chunks are not contiguous")
            expected_end = min(start + self.chunk_size - 1, expected_pairs)
            if end != expected_end:
                raise Stage2ResumeCheckpointError(
                    "published checkpoint chunk boundary is invalid")
            _validate_record_directory(path, name=path.name)
            payload, self_hash = _unwrap(
                _read_json(path / "record.json"),
                schema=_CHUNK_SCHEMA,
                contract_sha256=self.contract_sha256,
                name=path.name,
            )
            if set(payload) != {
                    "start_target", "end_target", "elapsed_seconds", "records"}:
                raise Stage2ResumeCheckpointError(
                    f"{path.name} payload fields are invalid")
            payload_start = _strict_int(
                payload["start_target"], f"{path.name}.start_target", minimum=1)
            payload_end = _strict_int(
                payload["end_target"], f"{path.name}.end_target", minimum=1)
            if payload_start != start or payload_end != end:
                raise Stage2ResumeCheckpointError(
                    f"{path.name} payload boundary does not match its directory")
            raw_records = payload["records"]
            if not isinstance(raw_records, list) or len(raw_records) != end - start + 1:
                raise Stage2ResumeCheckpointError(
                    f"{path.name} record count is invalid")
            if payload["elapsed_seconds"] is None:
                raise Stage2ResumeCheckpointError(
                    f"{path.name} elapsed time is missing")
            chunk_elapsed = _finite_or_nan(
                payload["elapsed_seconds"], f"{path.name}.elapsed_seconds")
            if chunk_elapsed < 0.0:
                raise Stage2ResumeCheckpointError(
                    f"{path.name} elapsed time is negative")
            for offset, raw_record in enumerate(raw_records):
                records.append(_record_from_payload(
                    raw_record, expected_target=start + offset))
            elapsed += chunk_elapsed
            hashes.append(self_hash)
            expected_start = end + 1
        if len(records) > expected_pairs:
            raise Stage2ResumeCheckpointError(
                "checkpoint contains more pairs than the input")
        completion = self.run_dir / "completion"
        if completion.exists():
            _require_resolved_within(
                completion, self.run_dir, name="checkpoint completion")
            _reject_redirecting_components(
                completion, name="checkpoint completion")
            if not completion.is_dir():
                raise Stage2ResumeCheckpointError(
                    "checkpoint completion entry is not a directory")
            _validate_record_directory(completion, name="completion")
            payload, _ = _unwrap(
                _read_json(completion / "record.json"),
                schema=_COMPLETION_SCHEMA,
                contract_sha256=self.contract_sha256,
                name="completion",
            )
            if set(payload) != {"pair_count", "chunk_count", "chunk_sha256"}:
                raise Stage2ResumeCheckpointError(
                    "checkpoint completion fields are invalid")
            completion_pairs = _strict_int(
                payload["pair_count"], "completion.pair_count", minimum=1)
            completion_chunks = _strict_int(
                payload["chunk_count"], "completion.chunk_count", minimum=1)
            completion_hashes = payload["chunk_sha256"]
            if (
                    not isinstance(completion_hashes, list)
                    or any(not _valid_sha256(value) for value in completion_hashes)):
                raise Stage2ResumeCheckpointError(
                    "checkpoint completion hash list is invalid")
            if (
                completion_pairs != expected_pairs
                or completion_chunks != len(hashes)
                or completion_hashes != hashes
                or len(records) != expected_pairs
            ):
                raise Stage2ResumeCheckpointError(
                    "checkpoint completion record does not match its chunks")
        return LoadedStage2Checkpoints(
            records=tuple(records),
            elapsed_seconds=float(elapsed),
            chunk_sha256=tuple(hashes),
        )

    def publish_chunk(
        self,
        records: Sequence[Stage2CheckpointRecord],
        *,
        elapsed_seconds: float,
        expected_pair_count: int,
    ) -> PublishedStage2Checkpoint:
        """Save one complete chunk, or reuse an existing chunk with matching records."""

        values = tuple(records)
        if not values:
            raise ValueError("cannot publish an empty checkpoint chunk")
        start = int(values[0].target_index)
        end = int(values[-1].target_index)
        expected_end = min(start + self.chunk_size - 1, int(expected_pair_count))
        if start != ((start - 1) // self.chunk_size) * self.chunk_size + 1:
            raise Stage2ResumeCheckpointError(
                "checkpoint chunk does not start at a configured boundary")
        if end != expected_end or len(values) != end - start + 1:
            raise Stage2ResumeCheckpointError(
                "checkpoint chunk is incomplete or has the wrong boundary")
        raw_records = [_record_payload(item) for item in values]
        for offset, raw in enumerate(raw_records):
            _record_from_payload(raw, expected_target=start + offset)
        elapsed = float(elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("checkpoint elapsed time must be finite and non-negative")
        envelope = _envelope(
            _CHUNK_SCHEMA,
            self.contract_sha256,
            {
                "start_target": start,
                "end_target": end,
                "elapsed_seconds": elapsed,
                "records": raw_records,
            },
        )
        final_path = self.chunks_dir / f"chunk_{start:06d}_{end:06d}"
        _require_resolved_within(
            final_path, self.chunks_dir, name="checkpoint chunk")
        _reject_redirecting_components(final_path, name="checkpoint chunk")
        if not final_path.exists():
            _publish_directory(final_path, {"record.json": envelope})
        _validate_record_directory(final_path, name=final_path.name)
        payload, self_hash = _unwrap(
            _read_json(final_path / "record.json"),
            schema=_CHUNK_SCHEMA,
            contract_sha256=self.contract_sha256,
            name=final_path.name,
        )
        if set(payload) != {
                "start_target", "end_target", "elapsed_seconds", "records"}:
            raise Stage2ResumeCheckpointError(
                "an existing checkpoint chunk has invalid fields")
        payload_start = _strict_int(
            payload["start_target"], f"{final_path.name}.start_target", minimum=1)
        payload_end = _strict_int(
            payload["end_target"], f"{final_path.name}.end_target", minimum=1)
        if payload["elapsed_seconds"] is None:
            raise Stage2ResumeCheckpointError(
                "an existing checkpoint chunk has no elapsed time")
        payload_elapsed = _finite_or_nan(
            payload["elapsed_seconds"], f"{final_path.name}.elapsed_seconds")
        if payload_elapsed < 0.0:
            raise Stage2ResumeCheckpointError(
                "an existing checkpoint chunk has negative elapsed time")
        # Concurrent runs may produce matching pair records with different
        # elapsed times. Reuse the first stored duration and hash only when
        # the chunk boundaries and pair records match.
        if (
                payload_start != start
                or payload_end != end
                or payload["records"] != raw_records):
            raise Stage2ResumeCheckpointError(
                "an existing checkpoint chunk has different content")
        return PublishedStage2Checkpoint(
            self_sha256=self_hash,
            elapsed_seconds=float(payload_elapsed),
        )

    def publish_completion(self, chunk_sha256: Sequence[str], pair_count: int) -> None:
        """Save a completion record with the supplied pair count and chunk hashes."""

        hashes = tuple(str(value) for value in chunk_sha256)
        if not hashes or any(not _valid_sha256(value) for value in hashes):
            raise Stage2ResumeCheckpointError(
                "completion record has invalid checkpoint hashes")
        envelope = _envelope(
            _COMPLETION_SCHEMA,
            self.contract_sha256,
            {
                "pair_count": int(pair_count),
                "chunk_count": len(hashes),
                "chunk_sha256": list(hashes),
            },
        )
        final_path = self.run_dir / "completion"
        _require_resolved_within(
            final_path, self.run_dir, name="checkpoint completion")
        _reject_redirecting_components(
            final_path, name="checkpoint completion")
        if not final_path.exists():
            _publish_directory(final_path, {"record.json": envelope})
        _validate_record_directory(final_path, name="completion")
        payload, _ = _unwrap(
            _read_json(final_path / "record.json"),
            schema=_COMPLETION_SCHEMA,
            contract_sha256=self.contract_sha256,
            name="completion",
        )
        if payload != envelope["payload"]:
            raise Stage2ResumeCheckpointError(
                "existing completion record does not match the chunks")


def _manifest_content_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "source_path", "source_mode", "analysis_start", "analysis_end",
        "analysis_step", "frame_count", "file_count", "total_size_bytes",
        "content_sha256", "files",
    }
    if set(value) != required or not isinstance(value["files"], list):
        raise Stage2ResumeCheckpointError("input manifest fields are invalid")
    files = []
    for raw in value["files"]:
        if not isinstance(raw, Mapping) or set(raw) != {
                "order", "label", "absolute_path", "size_bytes", "mtime_ns",
                "sha256"}:
            raise Stage2ResumeCheckpointError("input manifest file fields are invalid")
        if not _valid_sha256(raw["sha256"]):
            raise Stage2ResumeCheckpointError("input manifest file hash is invalid")
        files.append({
            "order": raw["order"],
            "label": raw["label"],
            "size_bytes": raw["size_bytes"],
            "sha256": raw["sha256"],
        })
    return {
        key: value[key]
        for key in (
            "source_path", "source_mode", "analysis_start", "analysis_end",
            "analysis_step", "frame_count", "file_count", "total_size_bytes",
            "content_sha256",
        )
    } | {"files": files}


def _validate_record_directory(path: Path, *, name: str) -> None:
    _reject_redirecting_components(path, name=name)
    if not path.is_dir():
        raise Stage2ResumeCheckpointError(f"{name} is not a directory")
    for child in path.iterdir():
        if child.name.startswith(".") and ".tmp-" in child.name:
            continue
        _require_resolved_within(child, path, name=f"entry in {name}")
        _reject_redirecting_components(child, name=f"entry in {name}")
        if child.name != "record.json" or not child.is_file():
            raise Stage2ResumeCheckpointError(
                f"unexpected published entry in {name}: {child.name}")


__all__ = [
    "DEFAULT_STAGE2_CHECKPOINT_CHUNK_SIZE",
    "LoadedStage2Checkpoints",
    "PublishedStage2Checkpoint",
    "STAGE2_CALCULATION_CONTRACT_VERSION",
    "Stage2CheckpointRecord",
    "Stage2InputIdentity",
    "Stage2ResumeCancelled",
    "Stage2ResumeCheckpointError",
    "Stage2ResumeError",
    "Stage2ResumeStore",
    "canonical_sha256",
    "fingerprint_stage2_input",
]
