"""NumPy client for the SHINARI GPU worker process.

Control messages use length-prefixed JSON; image and result arrays are exchanged
through shared memory. CUDA runs in a separate Python environment.

Sessions initialized with ``subpixel_method="icgn"`` or with progressive subset
reduction exchange ``(N, 12)`` rows
(``ICGN_ROW_COLUMNS``); other parabola/gaussian sessions exchange ``(N, 6)`` rows.
A stateful session returns 14-column rows.
A stateful carry-over session writes the reference part of its state once at
init; each match and update then copies only the per-frame arrays
(stateful_protocol.CARRY_PER_FRAME_KEYS) and checks the worker's ACK of them.
The ``icgn`` object's ``shape`` ("affine" or "quadratic") selects the IC-GN
shape function; a quadratic stateful session exchanges twelve-value start
warps and 20-column rows (stateful_protocol.QUADRATIC_ROW_COLUMNS).
A carry-over session without global motion compensation may also be
progressive (worker 0.14.0): its matches go through
match_progressive_carryover, which also returns each point's chain record
from the ``chain`` shared array.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import BinaryIO, Callable, Mapping

import numpy as np


PROTOCOL_VERSION = "shinari-gpu-zncc-ipc/3"
_MAX_CONTROL_BYTES = 1024 * 1024
_HEADER = struct.Struct(">I")
_MAX_RETAINED_FAILURE_LOGS = 10
_CONTROL_POLL_INTERVAL_S = 0.1
_PROCESS_STOP_GRACE_S = 1.0
DEFAULT_INITIALIZATION_TIMEOUT_S = 300.0
SUBPIXEL_METHODS = ("parabola", "gaussian", "icgn")
ICGN_INTERPOLATIONS = ("bspline3", "bspline5")
# IC-GN shape functions (worker ``icgn_reference.SHAPES``).
ICGN_SHAPES = ("affine", "quadratic")
# Columns of the IC-GN result rows (worker ``icgn_reference.ROW_COLUMNS``).
ICGN_ROW_COLUMNS = (
    "index", "u", "v", "center_x", "center_y", "zncc",
    "du_dx", "du_dy", "dv_dx", "dv_dy", "status", "iterations",
)
ICGN_ROW_WIDTH = len(ICGN_ROW_COLUMNS)
# Worker 0.14.5 added WARP_FOLDED (10) and MOVED_FROM_START (11), both rejections.
ICGN_STATUS_MAX = 11
_LEGACY_ROW_WIDTH = 6
_MAX_ICGN_ITERATIONS = 1000
_ICGN_CONFIG_KEYS = frozenset(
    {
        "interpolation",
        "max_iter",
        "conv_tol",
        "reject_zncc",
        "seed_retry",
        "seed_retry_max_dev",
        "candidate_switch",
        "candidate_trigger_delta",
        "candidate_min_zncc",
        "candidate_min_gain",
        "candidate_limit",
        "candidate_exclusion_radius",
        "grid_rows",
        "grid_cols",
        "shape",
    }
)


class GPUWorkerProtocolError(RuntimeError):
    """Worker startup, communication, or response validation failed."""

    def __init__(self, *args, worker_error_type: str = "", worker_error_code: str = "",
                 worker_error_detail: dict | None = None) -> None:
        super().__init__(*args)
        self.worker_error_type = str(worker_error_type)
        self.worker_error_code = str(worker_error_code)
        self.worker_error_detail = dict(worker_error_detail or {})


class GPUWorkerRuntimeMismatchError(GPUWorkerProtocolError):
    """Worker identity or runtime fingerprint is invalid or unexpected."""


class GPUWorkerExecutionError(RuntimeError):
    """GPU execution is unavailable or failed; partial results must be discarded."""

    def __init__(self, *args, worker_error_type: str = "", worker_error_code: str = "",
                 worker_error_detail: dict | None = None) -> None:
        super().__init__(*args)
        self.worker_error_type = str(worker_error_type)
        self.worker_error_code = str(worker_error_code)
        self.worker_error_detail = dict(worker_error_detail or {})


class GPUWorkerCancelledError(RuntimeError):
    """Cancellation was requested, or the cancellation callback failed."""


_RUNTIME_IDENTITY_KEYS = frozenset(
    {
        "schema_version",
        "package",
        "version",
        "build_id",
        "qualification_id",
        "source_hash",
    }
)


def _require_identity_shape(value: object, *, source: str) -> dict:
    if not isinstance(value, Mapping):
        raise GPUWorkerRuntimeMismatchError(
            f"{source} runtime identity is missing or is not an object"
        )
    identity = dict(value)
    if set(identity) != _RUNTIME_IDENTITY_KEYS:
        missing = sorted(_RUNTIME_IDENTITY_KEYS - set(identity))
        extra = sorted(set(identity) - _RUNTIME_IDENTITY_KEYS)
        raise GPUWorkerRuntimeMismatchError(
            f"{source} runtime identity fields differ; missing={missing}, extra={extra}"
        )
    if isinstance(identity["schema_version"], bool) or not isinstance(
        identity["schema_version"], int
    ):
        raise GPUWorkerRuntimeMismatchError(
            f"{source} runtime identity schema_version must be an integer"
        )
    for key in (
        "package", "version", "build_id", "qualification_id", "source_hash",
    ):
        if not isinstance(identity[key], str) or not identity[key]:
            raise GPUWorkerRuntimeMismatchError(
                f"{source} runtime identity {key} must be a non-empty string"
            )
    source_hash = identity["source_hash"]
    if len(source_hash) != 64 or any(
        character not in "0123456789abcdef" for character in source_hash
    ):
        raise GPUWorkerRuntimeMismatchError(
            f"{source} runtime identity source_hash must be lowercase SHA-256"
        )
    return identity


def _load_expected_runtime_identity(project_root: Path) -> dict:
    identity_path = (
        project_root
        / "src"
        / "gpu_worker"
        / "shinari_gpu_zncc"
        / "identity.py"
    ).resolve()
    if not identity_path.is_file():
        raise GPUWorkerRuntimeMismatchError(
            f"expected runtime identity source is missing: {identity_path}"
        )
    try:
        tree = ast.parse(
            identity_path.read_text(encoding="utf-8"),
            filename=str(identity_path),
        )
        names = {
            "IDENTITY_SCHEMA_VERSION": "schema_version",
            "PACKAGE_ID": "package",
            "PACKAGE_VERSION": "version",
            "BUILD_ID": "build_id",
            "QUALIFICATION_ID": "qualification_id",
        }
        value = {}
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if node.value is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names:
                    value[names[target.id]] = ast.literal_eval(node.value)
        if set(value) != set(names.values()):
            raise ValueError("identity constants are incomplete")
        package_root = identity_path.parent
        digest = hashlib.sha256()
        sources = sorted(package_root.rglob("*.py"))
        if not sources:
            raise ValueError("worker package source is missing")
        for source_path in sources:
            relative = source_path.relative_to(package_root).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(source_path.read_bytes())
            digest.update(b"\0")
        value["source_hash"] = digest.hexdigest()
    except Exception as exc:
        raise GPUWorkerRuntimeMismatchError(
            f"cannot load expected runtime identity: {type(exc).__name__}: {exc}"
        ) from exc
    return _require_identity_shape(value, source="expected")


def _validate_runtime_identity(actual: object, expected: Mapping) -> None:
    actual_identity = _require_identity_shape(actual, source="worker")
    expected_identity = _require_identity_shape(expected, source="expected")
    if actual_identity != expected_identity:
        differences = [
            key
            for key in sorted(_RUNTIME_IDENTITY_KEYS)
            if actual_identity[key] != expected_identity[key]
        ]
        raise GPUWorkerRuntimeMismatchError(
            "GPU worker runtime identity mismatch in: " + ", ".join(differences)
        )


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("GPU worker control pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_message(stream: BinaryIO) -> dict:
    size = _HEADER.unpack(_read_exact(stream, _HEADER.size))[0]
    if size < 2 or size > _MAX_CONTROL_BYTES:
        raise GPUWorkerProtocolError(f"invalid GPU worker message size: {size}")
    try:
        value = json.loads(_read_exact(stream, size).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GPUWorkerProtocolError(f"invalid GPU worker JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise GPUWorkerProtocolError("GPU worker response must be a JSON object")
    return value


def _write_message(stream: BinaryIO, value: dict) -> None:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise GPUWorkerProtocolError(f"request is not JSON serializable: {exc}") from exc
    if len(payload) > _MAX_CONTROL_BYTES:
        raise GPUWorkerProtocolError("GPU worker request is too large")
    message = memoryview(_HEADER.pack(len(payload)) + payload)
    while message:
        written = stream.write(message)
        if written is None or written <= 0:
            raise GPUWorkerProtocolError("GPU worker control pipe could not send the request")
        message = message[written:]
    stream.flush()


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _normalize_icgn_config(icgn: object, subset_count: int) -> dict:
    """Return the JSON ``icgn`` init object, validated like the worker does."""
    if not isinstance(icgn, Mapping):
        raise ValueError("icgn settings must be a mapping for subpixel_method icgn")
    keys = set(icgn)
    if keys != _ICGN_CONFIG_KEYS:
        raise ValueError(
            "icgn settings fields differ; missing="
            f"{sorted(_ICGN_CONFIG_KEYS - keys)}, extra={sorted(keys - _ICGN_CONFIG_KEYS)}"
        )
    interpolation = icgn["interpolation"]
    if not isinstance(interpolation, str) or interpolation not in ICGN_INTERPOLATIONS:
        raise ValueError(
            "icgn interpolation must be one of " + ", ".join(ICGN_INTERPOLATIONS)
        )
    max_iter = ShinariGPUWorkerClient._positive_int(icgn["max_iter"], "icgn max_iter")
    if max_iter > _MAX_ICGN_ITERATIONS:
        raise ValueError(f"icgn max_iter must be at most {_MAX_ICGN_ITERATIONS}")
    conv_tol = _finite_float(icgn["conv_tol"], "icgn conv_tol")
    if conv_tol <= 0.0:
        raise ValueError("icgn conv_tol must be positive")
    reject_zncc = _finite_float(icgn["reject_zncc"], "icgn reject_zncc")
    if not -1.0 <= reject_zncc <= 1.0:
        raise ValueError("icgn reject_zncc must be within [-1, 1]")
    seed_retry = icgn["seed_retry"]
    if not isinstance(seed_retry, (bool, np.bool_)):
        raise ValueError("icgn seed_retry must be a boolean")
    max_dev = _finite_float(icgn["seed_retry_max_dev"], "icgn seed_retry_max_dev")
    if max_dev < 0.0:
        raise ValueError("icgn seed_retry_max_dev must be non-negative")
    candidate_switch = icgn["candidate_switch"]
    if not isinstance(candidate_switch, (bool, np.bool_)):
        raise ValueError("icgn candidate_switch must be a boolean")
    candidate = {"candidate_switch": bool(candidate_switch)}
    for name, low, high in (("candidate_trigger_delta", 0.0, 2.0),
                            ("candidate_min_zncc", -1.0, 1.0),
                            ("candidate_min_gain", 0.0, 2.0)):
        value = _finite_float(icgn[name], "icgn " + name)
        if not low <= value <= high:
            raise ValueError(f"icgn {name} must be within [{low}, {high}]")
        candidate[name] = value
    for name, low in (("candidate_limit", 2), ("candidate_exclusion_radius", 1)):
        value = ShinariGPUWorkerClient._positive_int(icgn[name], "icgn " + name)
        if not low <= value <= 10:
            raise ValueError(f"icgn {name} must be within [{low}, 10]")
        candidate[name] = value
    grid_rows = ShinariGPUWorkerClient._positive_int(icgn["grid_rows"], "icgn grid_rows")
    grid_cols = ShinariGPUWorkerClient._positive_int(icgn["grid_cols"], "icgn grid_cols")
    if grid_rows * grid_cols != int(subset_count):
        raise ValueError("icgn grid_rows * grid_cols must equal the number of centers")
    shape = icgn["shape"]
    if not isinstance(shape, str) or shape not in ICGN_SHAPES:
        raise ValueError("icgn shape must be one of " + ", ".join(ICGN_SHAPES))
    return {
        "interpolation": interpolation,
        "max_iter": max_iter,
        "conv_tol": conv_tol,
        "reject_zncc": reject_zncc,
        "seed_retry": bool(seed_retry),
        "seed_retry_max_dev": max_dev,
        **candidate,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "shape": shape,
    }


def _subpixel_configuration(
    subpixel_method: object, icgn: object, subset_count: int
) -> tuple[str, dict | None]:
    """Validate the session's subpixel method and its ``icgn`` object."""
    if not isinstance(subpixel_method, str) or subpixel_method not in SUBPIXEL_METHODS:
        raise ValueError("subpixel_method must be parabola, gaussian or icgn")
    if subpixel_method != "icgn":
        if icgn is not None:
            raise ValueError("icgn settings require subpixel_method icgn")
        return subpixel_method, None
    return subpixel_method, _normalize_icgn_config(icgn, subset_count)


class ShinariGPUWorkerClient:
    """Manage a GPU worker process and its shared image buffers.

    Construction starts the worker and checks its runtime identity. ``reference``
    is a non-empty 2D finite float32 image. ``centers`` is a finite
    (N, 2) array of (x, y) image coordinates, with N > 0.

    Use a context manager or call :meth:`close` to release the process and buffers.
    ``timeout_s`` limits ordinary control replies. ``initialization_timeout_s``
    separately bounds session preparation, including first-use CUDA compilation;
    it also applies to the init phase of :meth:`reinitialize`. Both waits poll
    cancellation and detect control-pipe failure without waiting for the deadline.
    Overlapping calls to :meth:`match` or :meth:`reinitialize` are rejected.

    ``subpixel_method`` fixes the row format at initialization: parabola and
    gaussian sessions return ``(N, 6)`` rows (either method may be matched), or
    ``(N, 12)`` rows with progressive subset reduction, which accepts only the
    method given at initialization. An ``icgn`` session needs ``icgn`` with
    exactly the keys of ``_ICGN_CONFIG_KEYS`` and returns ``(N, 12)`` rows.
    A stateful session is matched with ``match_stateful`` (or
    ``match_progressive_carryover``), not ``match``, and returns 14-column rows
    (20 with the quadratic IC-GN shape).
    """

    # Defaults of the configured row format (also seen by bare instances).
    _row_width = _LEGACY_ROW_WIDTH
    _subpixel_method = "parabola"
    _icgn_config: dict | None = None
    _initialization_timeout_s = DEFAULT_INITIALIZATION_TIMEOUT_S
    # Carry-over sessions: the reference part written at init (frozen copies),
    # the caller's arrays known to equal it, and its digest.
    _carry_static: dict | None = None
    _carry_static_known: dict | None = None
    _carry_static_digest: str | None = None
    # Width of a stateful session's start warps: 12 for a quadratic IC-GN.
    _stateful_warp_width = 6
    # A progressive carry-over session: its progressive configuration and the
    # shared chain record (stateful_protocol.CHAIN_COLUMNS); None otherwise.
    _progressive_config: dict | None = None
    _chain_view: np.ndarray | None = None

    def __init__(
        self,
        reference,
        centers,
        *,
        subset_size,
        search_range,
        numerical_mode="fast",
        frame_count=1,
        fused_threads=512,
        timeout_s=60.0,
        initialization_timeout_s=DEFAULT_INITIALIZATION_TIMEOUT_S,
        project_root=None,
        expected_runtime_fingerprint=None,
        cancellation_check: Callable[[], bool] | None = None,
        subpixel_method="parabola",
        icgn=None,
        progressive=None,
        image_edge_policy="one_sided",
        stateful=None,
    ) -> None:
        self._project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self._timeout_s = float(timeout_s)
        if not np.isfinite(self._timeout_s) or self._timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self._initialization_timeout_s = float(initialization_timeout_s)
        if (not np.isfinite(self._initialization_timeout_s)
                or self._initialization_timeout_s <= 0):
            raise ValueError("initialization_timeout_s must be finite and positive")
        self._call_lock = threading.Lock()
        self._cancellation_check = cancellation_check
        self._response_queue: queue.Queue = queue.Queue()
        self._request_id = 0
        self._process: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_handle = None
        self._stderr_log_path: Path | None = None
        self._retain_stderr_log = False
        self._owned_shm: dict[str, shared_memory.SharedMemory] = {}
        self._all_shm_names: list[str] = []
        self._current_view: np.ndarray | None = None
        self._output_view: np.ndarray | None = None
        self._state_views: dict[str, np.ndarray] = {}
        self._stateful_metadata: dict | None = None
        self._reference_shape: tuple[int, int] | None = None
        self._reference_dtype: np.dtype | None = None
        self._subset_count = 0
        self._execution_record: dict = {}
        self._handshake: dict = {}
        self._closed = False
        self._poisoned = False
        self._poison_type: type[RuntimeError] = GPUWorkerProtocolError
        self._poison_detail = ""
        self._expected_runtime_identity = _load_expected_runtime_identity(
            self._project_root
        )
        self._expected_runtime_fingerprint = (
            dict(expected_runtime_fingerprint)
            if isinstance(expected_runtime_fingerprint, Mapping)
            and expected_runtime_fingerprint
            else None
        )

        try:
            prepared_reference, prepared_centers = self._validate_init_inputs(
                reference, centers
            )
            subset_size = self._positive_int(subset_size, "subset_size")
            search_range = self._nonnegative_int(search_range, "search_range")
            frame_count = self._positive_int(frame_count, "frame_count")
            fused_threads = self._positive_int(fused_threads, "fused_threads")
            if fused_threads not in (128, 256, 512, 1024):
                raise ValueError(
                    "fused_threads must be 128, 256, 512, or 1024"
                )
            if numerical_mode not in ("fast", "opencv_compatible"):
                raise ValueError(
                    "numerical_mode must be fast or opencv_compatible"
                )
            subpixel_method, icgn_config = _subpixel_configuration(
                subpixel_method, icgn, len(prepared_centers)
            )
            from src.gpu_worker.shinari_gpu_zncc.adapter import require_image_edge_policy
            image_edge_policy = require_image_edge_policy(image_edge_policy)

            self._reference_shape = prepared_reference.shape
            self._reference_dtype = prepared_reference.dtype
            self._subset_count = len(prepared_centers)
            self._start_worker()
            self._handshake = self._request(
                "handshake",
                {
                    "client": {
                        "python": sys.version.split()[0],
                        "numpy": np.__version__,
                    },
                    "expected_runtime_fingerprint": (
                        copy.deepcopy(self._expected_runtime_fingerprint)
                    ),
                },
            )
            _validate_runtime_identity(
                self._handshake.get("runtime_identity"),
                self._expected_runtime_identity,
            )
            capability = self._handshake.get("capability")
            if not isinstance(capability, dict) or not capability.get("available"):
                detail = capability if isinstance(capability, dict) else self._handshake
                raise GPUWorkerExecutionError(
                    f"CUDA is unavailable in the GPU worker: {detail}"
                )
            if self._expected_runtime_fingerprint is not None:
                actual_fingerprint = self._handshake.get(
                    "runtime_fingerprint"
                )
                if actual_fingerprint != self._expected_runtime_fingerprint:
                    raise GPUWorkerRuntimeMismatchError(
                        "GPU worker runtime fingerprint differs from the "
                        "product qualification record"
                    )

            self._initialize_shared_session(
                prepared_reference,
                prepared_centers,
                subset_size=subset_size,
                search_range=search_range,
                numerical_mode=numerical_mode,
                frame_count=frame_count,
                fused_threads=fused_threads,
                subpixel_method=subpixel_method,
                icgn_config=icgn_config,
                progressive=progressive,
                image_edge_policy=image_edge_policy,
                stateful=stateful,
            )
        except Exception:
            self._retain_stderr_log = True
            self._abort_and_cleanup()
            raise

    @staticmethod
    def _positive_int(value, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a positive integer")
        converted = int(value)
        if converted < 1:
            raise ValueError(f"{name} must be a positive integer")
        return converted

    @staticmethod
    def _nonnegative_int(value, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a non-negative integer")
        converted = int(value)
        if converted < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return converted

    @staticmethod
    def _validate_init_inputs(reference, centers) -> tuple[np.ndarray, np.ndarray]:
        reference_array = np.asarray(reference)
        if reference_array.ndim != 2 or min(reference_array.shape, default=0) < 1:
            raise ValueError("reference must be a non-empty 2D array")
        if reference_array.dtype != np.dtype(np.float32):
            raise TypeError("reference dtype must be float32")
        reference_array = np.array(reference_array, copy=True, order="C")
        centers_array = np.asarray(centers)
        if centers_array.ndim != 2 or centers_array.shape[1:] != (2,) or len(centers_array) < 1:
            raise ValueError("centers must have non-empty shape (N, 2)")
        centers_array = np.array(
            centers_array, dtype=np.float64, copy=True, order="C"
        )
        if not np.all(np.isfinite(centers_array)):
            raise ValueError("centers must contain only finite values")
        return reference_array, centers_array

    def _initialize_shared_session(
        self,
        prepared_reference: np.ndarray,
        prepared_centers: np.ndarray,
        *,
        subset_size: int,
        search_range: int,
        numerical_mode: str,
        frame_count: int,
        fused_threads: int,
        subpixel_method: str = "parabola",
        icgn_config: dict | None = None,
        progressive: dict | None = None,
        image_edge_policy: str = "one_sided",
        stateful: dict | None = None,
    ) -> None:
        from src.gpu_worker.shinari_gpu_zncc.adapter import require_image_edge_policy
        image_edge_policy = require_image_edge_policy(image_edge_policy)
        from src.gpu_worker.shinari_gpu_zncc.progressive_backend import normalize_progressive_config
        from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
        progressive = normalize_progressive_config(progressive, subset_size, search_range)
        stateful_metadata = None
        if stateful is not None:
            stateful_metadata = protocol.validate_metadata(stateful["metadata"], "init")
            # Progressive reduction combines with the carry-over alone (worker
            # 0.14.0); checked before any shared buffer is created.
            if progressive is not None and (stateful_metadata["mode"] != "carryover"
                                            or stateful_metadata["global_motion_comp"]):
                raise ValueError("progressive search combines only with the carry-over "
                                 "mode without global motion compensation")
        self._reference_shape = prepared_reference.shape
        self._reference_dtype = prepared_reference.dtype
        self._subset_count = len(prepared_centers)
        self._subpixel_method = subpixel_method
        self._icgn_config = copy.deepcopy(icgn_config)
        self._stateful_metadata = None
        self._state_views = {}
        self._progressive_config = None
        self._chain_view = None
        self._clear_carry_static()
        self._stateful_subset_size = subset_size
        # A quadratic IC-GN stateful session: 12-value starts, 20-column rows.
        self._stateful_warp_width = protocol.warp_width_for(
            subpixel_method, (icgn_config or {}).get("shape", "affine"))
        self._row_width = (
            protocol.row_width_for(self._stateful_warp_width) if stateful is not None
            else ICGN_ROW_WIDTH if subpixel_method == "icgn" or progressive is not None
            else _LEGACY_ROW_WIDTH
        )
        reference_desc = self._create_shared_array(
            "reference", prepared_reference.shape, prepared_reference.dtype
        )
        centers_desc = self._create_shared_array(
            "centers", prepared_centers.shape, np.dtype(np.float64)
        )
        current_desc = self._create_shared_array(
            "current", prepared_reference.shape, prepared_reference.dtype
        )
        output_desc = self._create_shared_array(
            "output", (self._subset_count, self._row_width), np.dtype(np.float64)
        )
        reference_view = np.ndarray(
            prepared_reference.shape,
            dtype=prepared_reference.dtype,
            buffer=self._owned_shm["reference"].buf,
        )
        centers_view = np.ndarray(
            prepared_centers.shape,
            dtype=np.float64,
            buffer=self._owned_shm["centers"].buf,
        )
        np.copyto(reference_view, prepared_reference, casting="no")
        np.copyto(centers_view, prepared_centers, casting="no")
        self._current_view = np.ndarray(
            prepared_reference.shape,
            dtype=prepared_reference.dtype,
            buffer=self._owned_shm["current"].buf,
        )
        self._output_view = np.ndarray(
            (self._subset_count, self._row_width),
            dtype=np.float64,
            buffer=self._owned_shm["output"].buf,
        )
        self._output_view.fill(np.nan)
        self._output_view[:, 0] = -1.0
        init_body = {
            "image_shape": list(prepared_reference.shape),
            "image_dtype": prepared_reference.dtype.str,
            "subset_count": self._subset_count,
            "subset_size": subset_size,
            "search_range": search_range,
            "numerical_mode": numerical_mode,
            "frame_count": frame_count,
            "fused_threads": fused_threads,
            "subpixel_method": subpixel_method,
            "image_edge_policy": image_edge_policy,
            "shared_memory": {
                "reference": reference_desc,
                "centers": centers_desc,
                "current": current_desc,
                "output": output_desc,
            },
        }
        if subpixel_method == "icgn":
            init_body["icgn"] = copy.deepcopy(icgn_config)
        if progressive is not None:
            init_body["progressive"] = copy.deepcopy(progressive)
        expected_ack = None
        if stateful is not None:
            metadata = stateful_metadata
            arrays = protocol.validate_state_arrays(stateful["arrays"], self._subset_count, subset_size,
                                                    self._stateful_warp_width)
            for key, (dtype, shape) in protocol.array_specs(self._subset_count, subset_size,
                                                            self._stateful_warp_width).items():
                init_body["shared_memory"][key] = self._create_shared_array(key, shape, dtype)
                self._state_views[key] = np.ndarray(shape, dtype=dtype, buffer=self._owned_shm[key].buf)
                np.copyto(self._state_views[key], arrays[key], casting="no")
            if progressive is not None:
                # The worker writes each point's chain record here with every
                # match; CHAIN_UNSET left in it fails the match.
                dtype, shape = protocol.chain_record_spec(self._subset_count)
                init_body["shared_memory"]["chain"] = self._create_shared_array("chain", shape, dtype)
                self._chain_view = np.ndarray(shape, dtype=dtype, buffer=self._owned_shm["chain"].buf)
                self._chain_view.fill(protocol.CHAIN_UNSET)
                self._progressive_config = copy.deepcopy(progressive)
            init_body["stateful"] = metadata
            expected_ack = protocol.state_ack(metadata, self._state_views)
            self._stateful_metadata = metadata
            if metadata["mode"] == "carryover":
                self._register_carry_static(arrays)
        try:
            result = self._request("init", init_body)
            if expected_ack is not None:
                self._validate_stateful_ack(result, expected_ack)
            record = result.get("execution_record")
            if not isinstance(record, dict):
                raise GPUWorkerProtocolError(
                    "GPU worker init response has no execution record"
                )
            self._execution_record = copy.deepcopy(record)
        finally:
            reference_view = None
            centers_view = None
            self._release_shared("reference")
            self._release_shared("centers")

    def _runtime_python(self) -> Path:
        candidates: list[Path] = []
        configured = os.environ.get("SHINARI_GPU_RUNTIME", "").strip()
        if configured:
            candidates.append(Path(configured).expanduser())

        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(
                Path(local_app_data) / "SHINARI-2D" / "gpu" / "venv"
            )

        executable_parts = (
            ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
        )
        checked: list[str] = []
        seen: set[str] = set()
        for venv_root in candidates:
            candidate = venv_root.joinpath(*executable_parts).resolve()
            key = os.path.normcase(str(candidate))
            if key in seen:
                continue
            seen.add(key)
            checked.append(str(candidate))
            if candidate.is_file():
                return candidate
        raise GPUWorkerProtocolError(
            "SHINARI GPU runtime Python was not found. Checked: "
            + "; ".join(checked)
        )

    def _start_worker(self) -> None:
        runtime_python = self._runtime_python()
        log_directory = self._worker_log_directory()
        log_directory.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix="shinari_gpu_worker_",
            suffix=".log",
            dir=log_directory,
            delete=False,
        )
        self._stderr_log_path = Path(self._stderr_handle.name).resolve()
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        environment["PYTHONNOUSERSITE"] = "1"
        environment["PYTHONUTF8"] = "1"
        creationflags = 0
        if os.name == "nt":
            creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self._process = subprocess.Popen(
                [
                    str(runtime_python),
                    "-I",
                    "-u",
                    "-m",
                    "shinari_gpu_zncc.worker",
                ],
                cwd=str(self._project_root),
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_handle,
                bufsize=0,
                creationflags=creationflags,
            )
        except Exception as exc:
            raise GPUWorkerProtocolError(f"failed to start GPU worker: {exc}") from exc
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name=f"shinari-gpu-worker-reader-{self._process.pid}",
            daemon=True,
        )
        self._reader_thread.start()

    @staticmethod
    def _worker_log_directory() -> Path:
        """Return the GPU log path under LOCALAPPDATA or the temporary directory."""

        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = (
            Path(local_app_data).expanduser()
            if local_app_data
            else Path(tempfile.gettempdir())
        )
        return (base / "SHINARI-2D" / "gpu" / "logs").resolve()

    def _reader_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self._response_queue.put(("error", GPUWorkerProtocolError("worker stdout is absent")))
            return
        try:
            while True:
                self._response_queue.put(("message", _read_message(process.stdout)))
        except EOFError as exc:
            self._response_queue.put(("eof", exc))
        except BaseException as exc:
            self._response_queue.put(("error", exc))

    def _cancel_requested(self) -> bool:
        """Return True when the product asked to stop (a failing check counts too)."""
        check = self._cancellation_check
        if check is None:
            return False
        try:
            return bool(check())
        except BaseException:
            return True

    def _raise_if_cancelled(self) -> None:
        check = self._cancellation_check
        if check is None:
            return
        try:
            cancelled = bool(check())
        except BaseException as exc:
            raise GPUWorkerCancelledError(
                "GPU worker call was cancelled by the product"
            ) from exc
        if cancelled:
            raise GPUWorkerCancelledError(
                "GPU worker call was cancelled by the product"
            )

    def _request(self, command: str, body: dict) -> dict:
        self._raise_if_cancelled()
        process = self._process
        if process is None or process.stdin is None:
            raise GPUWorkerProtocolError("GPU worker is not running")
        self._request_id += 1
        request_id = self._request_id
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "command": command,
            **body,
        }
        try:
            _write_message(process.stdin, request)
        except (OSError, ValueError, GPUWorkerProtocolError) as exc:
            raise GPUWorkerProtocolError(
                f"failed to send {command} request to GPU worker: {exc}"
            ) from exc
        # A progressive session compiles several subset/radius kernels on its
        # first use. Give only this preparation a separate, finite allowance;
        # do not lengthen frame, handshake, reset or shutdown failure detection.
        timeout_s = (self._initialization_timeout_s if command == "init"
                     else self._timeout_s)
        deadline = time.monotonic() + timeout_s
        while True:
            self._raise_if_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GPUWorkerProtocolError(
                    f"GPU worker timed out after {timeout_s:g}s during {command}"
                )
            try:
                event, value = self._response_queue.get(
                    timeout=min(_CONTROL_POLL_INTERVAL_S, remaining)
                )
                break
            except queue.Empty:
                continue
        if event != "message":
            return_code = process.poll()
            raise GPUWorkerProtocolError(
                f"GPU worker exited or broke its control pipe during {command}; "
                f"returncode={return_code}, detail={value}; log={self._stderr_log_path}"
            )
        response = value
        if response.get("protocol_version") != PROTOCOL_VERSION:
            raise GPUWorkerProtocolError("GPU worker response protocol version mismatch")
        if response.get("request_id") != request_id:
            raise GPUWorkerProtocolError(
                f"GPU worker response id mismatch: expected {request_id}, "
                f"got {response.get('request_id')!r}"
            )
        if response.get("ok") is not True:
            error = response.get("error")
            if not isinstance(error, dict):
                raise GPUWorkerProtocolError("GPU worker returned a malformed error")
            failure_record = response.get("execution_record")
            if isinstance(failure_record, dict):
                self._execution_record = copy.deepcopy(failure_record)
            detail = (
                f"{error.get('type', 'WorkerError')}: "
                f"{error.get('message', '')}; log={self._stderr_log_path}"
            )
            worker_fields = dict(
                worker_error_type=str(error.get("type", "")),
                worker_error_code=str(error.get("code", "") or ""),
                worker_error_detail=(dict(error["detail"])
                                     if isinstance(error.get("detail"), dict) else {}),
            )
            if error.get("kind") == "execution":
                raise GPUWorkerExecutionError(detail, **worker_fields)
            raise GPUWorkerProtocolError(detail, **worker_fields)
        result = response.get("result")
        if not isinstance(result, dict):
            raise GPUWorkerProtocolError("GPU worker returned a malformed result")
        return result

    def _create_shared_array(
        self, key: str, shape: tuple[int, ...], dtype: np.dtype
    ) -> dict:
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self._owned_shm[key] = shm
        self._all_shm_names.append(shm.name)
        return {
            "name": shm.name,
            "shape": list(shape),
            "dtype": dtype.str,
            "nbytes": nbytes,
        }

    def _release_shared(self, key: str) -> None:
        shm = self._owned_shm.pop(key, None)
        if shm is None:
            return
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def _cleanup_shared_memory(self) -> None:
        self._current_view = None
        self._output_view = None
        self._state_views = {}
        self._chain_view = None
        self._clear_carry_static()
        for key in list(self._owned_shm):
            try:
                self._release_shared(key)
            except Exception:
                pass

    def _stop_process(self) -> None:
        process = self._process
        if process is not None:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=_PROCESS_STOP_GRACE_S)
                except Exception:
                    try:
                        process.kill()
                        process.wait(timeout=_PROCESS_STOP_GRACE_S)
                    except Exception:
                        pass
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        self._process = process
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None

    def _abort_and_cleanup(self) -> None:
        self._stop_process()
        self._cleanup_shared_memory()
        self._finalize_stderr_log()

    def _poison(self, exc: RuntimeError) -> None:
        self._poisoned = True
        self._poison_type = type(exc)
        self._poison_detail = str(exc)
        self._retain_stderr_log = True
        self._abort_and_cleanup()

    def _finalize_stderr_log(self) -> None:
        """Remove unneeded logs and attempt to limit retained worker logs."""

        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None
        path = self._stderr_log_path
        if path is None:
            return
        try:
            if (
                not self._retain_stderr_log
                or not path.is_file()
                or path.stat().st_size == 0
            ):
                if path.is_file():
                    path.unlink()
                return
        except OSError:
            return

        try:
            candidates = sorted(
                path.parent.glob("shinari_gpu_worker_*.log"),
                key=lambda item: item.stat().st_mtime_ns,
                reverse=True,
            )
        except OSError:
            return
        for obsolete in candidates[_MAX_RETAINED_FAILURE_LOGS:]:
            try:
                obsolete.unlink()
            except OSError:
                pass

    def _require_usable(self) -> None:
        if self._poisoned:
            raise self._poison_type(
                "GPU worker client is unusable after an earlier failure; "
                f"create a new client and restart the sequence. Cause: {self._poison_detail}"
            )
        if self._closed:
            raise GPUWorkerProtocolError("GPU worker client is closed")

    def reinitialize(
        self,
        reference,
        centers,
        *,
        subset_size,
        search_range,
        numerical_mode="fast",
        frame_count=1,
        fused_threads=512,
        subpixel_method="parabola",
        icgn=None,
        progressive=None,
        image_edge_policy="one_sided",
    ) -> dict:
        """Replace the reference session while keeping the worker process running.

        The worker acknowledges reset before this client releases the old buffers.
        Input validation, reset, or initialization failures close the worker and
        make this client unusable. Create a new client before restarting a sequence.
        """

        self._require_usable()
        if not self._call_lock.acquire(blocking=False):
            raise GPUWorkerProtocolError("another GPU worker call is already active")
        try:
            try:
                prepared_reference, prepared_centers = self._validate_init_inputs(
                    reference, centers
                )
                subset_size = self._positive_int(subset_size, "subset_size")
                search_range = self._nonnegative_int(search_range, "search_range")
                frame_count = self._positive_int(frame_count, "frame_count")
                fused_threads = self._positive_int(fused_threads, "fused_threads")
                if fused_threads not in (128, 256, 512, 1024):
                    raise ValueError(
                        "fused_threads must be 128, 256, 512, or 1024"
                    )
                if numerical_mode not in ("fast", "opencv_compatible"):
                    raise ValueError(
                        "numerical_mode must be fast or opencv_compatible"
                    )
                subpixel_method, icgn_config = _subpixel_configuration(
                    subpixel_method, icgn, len(prepared_centers)
                )
                from src.gpu_worker.shinari_gpu_zncc.adapter import require_image_edge_policy
                image_edge_policy = require_image_edge_policy(image_edge_policy)
                reset = self._request("reset", {})
                if reset.get("reset") is not True:
                    raise GPUWorkerProtocolError(
                        "GPU worker did not acknowledge session reset"
                    )
                self._cleanup_shared_memory()
                self._initialize_shared_session(
                    prepared_reference,
                    prepared_centers,
                    subset_size=subset_size,
                    search_range=search_range,
                    numerical_mode=numerical_mode,
                    frame_count=frame_count,
                    fused_threads=fused_threads,
                    subpixel_method=subpixel_method,
                    icgn_config=icgn_config,
                    progressive=progressive,
                    image_edge_policy=image_edge_policy,
                )
                return copy.deepcopy(self._execution_record)
            except (
                GPUWorkerCancelledError,
                GPUWorkerProtocolError,
                GPUWorkerExecutionError,
            ) as exc:
                self._poison(exc)
                raise
            except Exception as exc:
                wrapped = GPUWorkerProtocolError(
                    f"unexpected worker reinitialization failure: "
                    f"{type(exc).__name__}: {exc}"
                )
                self._poison(wrapped)
                raise wrapped from exc
        finally:
            self._call_lock.release()

    @staticmethod
    def _validate_stateful_ack(result, expected):
        ack = result.get("stateful_ack")
        if (not isinstance(ack, dict) or set(ack) != set(expected)
                or any(type(ack[k]) is not type(v) or ack[k] != v
                       for k, v in expected.items())):
            raise GPUWorkerProtocolError("GPU state ACK differs from the CPU-submitted state")

    def _clear_carry_static(self) -> None:
        self._carry_static = None
        self._carry_static_known = None
        self._carry_static_digest = None

    def _register_carry_static(self, arrays) -> None:
        """Keep the reference part of a carry-over state written at init.

        Later calls transfer only the per-frame arrays. A caller array that is
        frozen (stateful_protocol.is_frozen) is known by identity; any other
        array is compared byte for byte with the frozen copy on every call.
        """
        from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
        static = {key: arrays[key] for key in protocol.CARRY_STATIC_KEYS}
        self._carry_static = protocol.freeze_arrays(static)
        self._carry_static_known = {key: value for key, value in static.items()
                                    if protocol.is_frozen(value)}
        self._carry_static_digest = protocol.carry_static_digest(self._carry_static)

    def _carry_frame_input(self, state):
        """The per-frame arrays of a carry-over call; ValueError for invalid input.

        The reference part must equal the one written at init: the worker
        keeps its own copy and acknowledges every call against its digest.
        """
        from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
        if not isinstance(state, Mapping) or set(state) != set(protocol.ARRAY_KEYS):
            raise ValueError("state arrays must have exactly the declared keys")
        known = self._carry_static_known
        for key, frozen in self._carry_static.items():
            value = state[key]
            if known.get(key) is value:
                continue
            if not (isinstance(value, np.ndarray) and value.dtype == frozen.dtype
                    and value.shape == frozen.shape and value.tobytes() == frozen.tobytes()):
                raise ValueError(f"carry-over reference state {key} changed after initialization")
            if protocol.is_frozen(value):
                known[key] = value
        per = protocol.carry_frame_arrays(state, self._subset_count, copy=False,
                                          warp_width=self._stateful_warp_width)
        return protocol.validate_carry_frame(per, self._carry_static)

    def _stateful_call(self, kind, state, metadata, current=None, *, chain=False):
        """One stateful match or update; ``chain``: a match of a progressive session.

        A progressive carry-over match returns ``(rows, record, chain
        record)``; any other match ``(rows, record)`` and an update the record.
        """
        from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
        self._require_usable()
        if self._stateful_metadata is None:
            raise ValueError("this client has no stateful session")
        progressive = self._progressive_config is not None
        if kind == "match" and bool(chain) != progressive:
            # The chain record of a progressive session is never dropped.
            raise ValueError("a progressive carry-over session matches through "
                             "match_progressive_carryover" if progressive
                             else "this stateful session has no progressive chain record")
        # Invalid caller input is a ValueError, not a GPU failure eligible for
        # a hidden CPU retry. Validate before any shared buffer is changed.
        metadata = protocol.validate_metadata(metadata, kind)
        carry = self._carry_static is not None
        if carry:
            # Carry-over: the reference part was written at init; only the
            # per-frame arrays are copied and acknowledged.
            arrays = self._carry_frame_input(state)
        else:
            arrays = protocol.validate_state_arrays(state, self._subset_count, self._stateful_subset_size,
                                                    self._stateful_warp_width)
        if current is not None:
            current = np.asarray(current)
            if current.shape != self._reference_shape or current.dtype != self._reference_dtype:
                raise ValueError("current image must match reference shape and dtype")
        if not self._call_lock.acquire(blocking=False):
            raise GPUWorkerProtocolError("another GPU worker call is already active")
        try:
            try:
                if not self._state_views or self._output_view is None:
                    raise GPUWorkerProtocolError("stateful shared buffers are unavailable")
                if carry:
                    views = {key: self._state_views[key] for key in protocol.CARRY_PER_FRAME_KEYS}
                    for key, view in views.items():
                        np.copyto(view, arrays[key], casting="no")
                    expected = protocol.carry_frame_ack(metadata, views, self._carry_static_digest)
                else:
                    for key, view in self._state_views.items():
                        np.copyto(view, arrays[key], casting="no")
                    expected = protocol.state_ack(metadata, self._state_views)
                if current is not None:
                    np.copyto(self._current_view, current, casting="no")
                    self._output_view.fill(np.nan)
                    self._output_view[:, 0] = -1
                if kind == "match" and chain:
                    if self._chain_view is None:
                        raise GPUWorkerProtocolError("progressive chain buffer is unavailable")
                    self._chain_view.fill(protocol.CHAIN_UNSET)
                result = self._request(kind + "_stateful", {"stateful": metadata})
                self._validate_stateful_ack(result, expected)
                record = result.get("execution_record")
                if not isinstance(record, dict):
                    raise GPUWorkerProtocolError("stateful reply has no execution record")
                self._execution_record = copy.deepcopy(record)
                if kind == "match":
                    if result.get("row_count") != self._subset_count:
                        raise GPUWorkerProtocolError("stateful output row count mismatch")
                    rows = np.array(self._output_view, dtype=np.float64, copy=True, order="C")
                    if not np.array_equal(rows[:, 0], np.arange(self._subset_count)):
                        raise GPUWorkerProtocolError("stateful output point IDs differ")
                    if chain:
                        record_chain = np.array(self._chain_view, copy=True, order="C")
                        config = self._progressive_config
                        try:
                            protocol.validate_chain_record(
                                record_chain, self._subset_count, config["subset_sequence"],
                                config["refine_search_radii"],
                                icgn=self._subpixel_method == "icgn")
                        except ValueError as exc:
                            raise GPUWorkerProtocolError(
                                f"GPU worker returned an invalid chain record: {exc}") from exc
                        return rows, copy.deepcopy(record), record_chain
                    return rows, copy.deepcopy(record)
                return copy.deepcopy(record)
            except (GPUWorkerCancelledError, GPUWorkerProtocolError, GPUWorkerExecutionError) as exc:
                self._poison(exc)
                raise
            except Exception as exc:
                wrapped = GPUWorkerProtocolError(
                    f"unexpected stateful worker failure: {type(exc).__name__}: {exc}")
                self._poison(wrapped)
                raise wrapped from exc
        finally:
            self._call_lock.release()

    def _stateful_header(self, frame_index):
        self._require_usable()
        if self._stateful_metadata is None:
            raise ValueError("this client has no stateful session")
        return {key: self._stateful_metadata[key]
                for key in ("schema_version", "session_id", "signature")} | {"frame_index": frame_index}

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        metadata = self._stateful_header(frame_index) | {"state_epoch": state_epoch}
        return self._stateful_call("match", state, metadata, current)

    def match_progressive_carryover(self, current, *, state, frame_index, state_epoch):
        """Match one image of a progressive carry-over session.

        Returns ``(rows, record, chain)``: the stateful rows (carry kinds 0-6),
        the execution record, and the int32 ``(N, 6)`` chain record of every
        point (stateful_protocol.CHAIN_COLUMNS), which must pass
        stateful_protocol.validate_chain_record. Other sessions use
        match_stateful.
        """
        metadata = self._stateful_header(frame_index) | {"state_epoch": state_epoch}
        return self._stateful_call("match", state, metadata, current, chain=True)

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        metadata = self._stateful_header(frame_index) | {"from_epoch": from_epoch, "to_epoch": to_epoch}
        return self._stateful_call("update", state, metadata)

    def match(self, current, *, subpixel_method="parabola") -> tuple[np.ndarray, dict]:
        """Return result rows and an execution record for one current image.

        The image must match the reference shape and dtype. Rows are copied into
        a float64 (N, 6) array for a parabola or gaussian session without progressive
        reduction: index, u, v, center_x, center_y, correlation.
        Displacements and tracked center coordinates are in image pixels. A row
        with index -1 is invalid and its other values are NaN. The execution
        record is also copied. Validation or worker failures during processing
        make the client unusable.

        An ``icgn`` session requires ``subpixel_method="icgn"`` and returns
        ``(N, 12)`` rows (``ICGN_ROW_COLUMNS``): every row keeps its index;
        accepted rows (status 0 or 1) are finite in columns 1..9, rejected
        rows are NaN there; status and iterations are integers.

        A progressive session returns the same 12-column rows for parabola and
        gaussian and accepts only the method given at initialization. A stateful
        session is refused by the worker; use ``match_stateful``.
        """
        self._require_usable()
        if not self._call_lock.acquire(blocking=False):
            raise GPUWorkerProtocolError("another GPU worker call is already active")
        try:
            try:
                current_array = np.asarray(current)
                if (
                    current_array.shape != self._reference_shape
                    or current_array.dtype != self._reference_dtype
                ):
                    raise GPUWorkerProtocolError(
                        "current image must exactly match the reference shape and dtype"
                    )
                if self._subpixel_method == "icgn":
                    if subpixel_method != "icgn":
                        raise GPUWorkerProtocolError(
                            "subpixel_method must be icgn for this IC-GN session"
                        )
                elif subpixel_method not in ("parabola", "gaussian"):
                    raise GPUWorkerProtocolError(
                        "subpixel_method must be parabola or gaussian"
                    )
                if self._current_view is None or self._output_view is None:
                    raise GPUWorkerProtocolError("shared image buffers are unavailable")
                np.copyto(self._current_view, current_array, casting="no")
                self._output_view.fill(np.nan)
                self._output_view[:, 0] = -1.0
                result = self._request(
                    "match", {"subpixel_method": subpixel_method}
                )
                if result.get("row_count") != self._subset_count:
                    raise GPUWorkerProtocolError("GPU worker output row count mismatch")
                rows = np.array(self._output_view, dtype=np.float64, copy=True, order="C")
                self._validate_rows(rows)
                if self._row_width == ICGN_ROW_WIDTH:
                    self._validate_icgn_accepted_count(rows, result)
                record = result.get("execution_record")
                if not isinstance(record, dict):
                    raise GPUWorkerProtocolError(
                        "GPU worker match response has no execution record"
                    )
                self._execution_record = copy.deepcopy(record)
                return rows, copy.deepcopy(self._execution_record)
            except (
                GPUWorkerCancelledError,
                GPUWorkerProtocolError,
                GPUWorkerExecutionError,
            ) as exc:
                self._poison(exc)
                raise
            except Exception as exc:
                wrapped = GPUWorkerProtocolError(
                    f"unexpected GPU worker client failure: {type(exc).__name__}: {exc}"
                )
                self._poison(wrapped)
                raise wrapped from exc
        finally:
            self._call_lock.release()

    def _validate_rows(self, rows: np.ndarray) -> None:
        if rows.shape != (self._subset_count, self._row_width):
            raise GPUWorkerProtocolError("GPU worker output shape mismatch")
        if self._row_width == ICGN_ROW_WIDTH:
            self._validate_icgn_rows(rows)
            return
        indices = rows[:, 0]
        expected = np.arange(self._subset_count, dtype=np.float64)
        valid = indices != -1.0
        if np.any(valid & (indices != expected)):
            raise GPUWorkerProtocolError("GPU worker output contains an invalid row index")
        if np.any(~valid & ~np.isnan(rows[:, 1:]).all(axis=1)):
            raise GPUWorkerProtocolError("invalid GPU worker rows must contain NaN payloads")
        if np.any(~np.isfinite(rows[valid, 1:])):
            raise GPUWorkerProtocolError("valid GPU worker rows must be finite")

    def _validate_icgn_rows(self, rows: np.ndarray) -> None:
        """Check the 12-column IC-GN rows described in :meth:`match`."""
        expected = np.arange(self._subset_count, dtype=np.float64)
        if not np.array_equal(rows[:, 0], expected):
            raise GPUWorkerProtocolError("GPU worker output contains an invalid row index")
        status = rows[:, ICGN_ROW_COLUMNS.index("status")]
        if not np.all(np.isfinite(status)) or np.any(status != np.floor(status)):
            raise GPUWorkerProtocolError("GPU worker IC-GN status must be an integer code")
        if np.any((status < 0.0) | (status > float(ICGN_STATUS_MAX))):
            raise GPUWorkerProtocolError("GPU worker IC-GN status is outside 0..11")
        iterations = rows[:, ICGN_ROW_COLUMNS.index("iterations")]
        if (
            not np.all(np.isfinite(iterations))
            or np.any(iterations != np.floor(iterations))
            or np.any(iterations < 0.0)
        ):
            raise GPUWorkerProtocolError(
                "GPU worker IC-GN iterations must be non-negative integers"
            )
        config = self._icgn_config
        if config is not None and np.any(iterations > float(config["max_iter"])):
            raise GPUWorkerProtocolError("GPU worker IC-GN iterations exceed max_iter")
        accepted = (status == 0.0) | (status == 1.0)
        payload = rows[:, 1:10]
        if np.any(~np.isfinite(payload[accepted])):
            raise GPUWorkerProtocolError("accepted GPU worker IC-GN rows must be finite")
        if np.any(~np.isnan(payload[~accepted])):
            raise GPUWorkerProtocolError(
                "rejected GPU worker IC-GN rows must contain NaN payloads"
            )

    @staticmethod
    def _validate_icgn_accepted_count(rows: np.ndarray, result: dict) -> None:
        status = rows[:, ICGN_ROW_COLUMNS.index("status")]
        accepted_count = int(np.count_nonzero((status == 0.0) | (status == 1.0)))
        reported = result.get("accepted_count")
        if (
            isinstance(reported, bool)
            or not isinstance(reported, int)
            or reported != accepted_count
        ):
            raise GPUWorkerProtocolError(
                "GPU worker IC-GN accepted count does not match its rows"
            )

    @property
    def execution_record(self) -> dict:
        """Return a copy of the latest execution metadata received from the worker."""
        return copy.deepcopy(self._execution_record)

    @property
    def stderr_log_path(self) -> Path | None:
        """Return the assigned log path; cleanup may already have removed the file."""
        return self._stderr_log_path

    @property
    def shared_memory_names(self) -> tuple[str, ...]:
        """Return all shared-memory names created, including released blocks."""
        return tuple(self._all_shm_names)

    def close(self) -> None:
        """Request worker shutdown and release its process and shared buffers.

        After the product asked to stop, the worker is stopped and its shared
        buffers released without a close request; stopping is not a failure,
        so the client is not poisoned and the worker log is not kept.
        """
        if self._closed:
            return
        if self._poisoned:
            self._closed = True
            self._abort_and_cleanup()
            return
        with self._call_lock:
            if self._cancel_requested():
                self._closed = True
                self._abort_and_cleanup()
                return
            try:
                self._request("close", {})
                process = self._process
                if process is not None:
                    try:
                        process.wait(timeout=min(self._timeout_s, 5.0))
                    except subprocess.TimeoutExpired as exc:
                        raise GPUWorkerProtocolError(
                            "GPU worker did not exit after close"
                        ) from exc
            except (
                GPUWorkerCancelledError,
                GPUWorkerProtocolError,
                GPUWorkerExecutionError,
            ) as exc:
                self._poison(exc)
                self._closed = True
                raise
            finally:
                self._stop_process()
                self._cleanup_shared_memory()
                self._finalize_stderr_log()
        self._closed = True

    def __enter__(self) -> "ShinariGPUWorkerClient":
        self._require_usable()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self._abort_and_cleanup()
        except Exception:
            pass
