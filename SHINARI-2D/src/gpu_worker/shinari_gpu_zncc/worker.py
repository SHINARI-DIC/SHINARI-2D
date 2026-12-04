"""Local GPU worker for zero-mean normalized cross-correlation (ZNCC).

Binary stdin/stdout carry UTF-8 JSON objects with a four-byte, big-endian
unsigned payload length (at most 1 MiB). Diagnostics go to stderr.
Images, centers, and results use shared memory owned by the parent process;
the worker only attaches to and closes those buffers.

handshake checks identity and capability; init creates a matching session;
match processes a frame; match_stateful and update_stateful run the stateful
session described below; reset releases that session; close ends the worker.
Any command error ends the worker: status 2 is a protocol violation, 3 is an
execution failure, and 4 is an unexpected outer failure. EOF or close returns 0.

init carries ``subpixel_method`` (parabola, gaussian or icgn); icgn also
carries an ``icgn`` settings object. A stateless icgn session (and every
stateless progressive session) uses a ``(N, 12)`` output array with the
columns of ``icgn_reference.ROW_COLUMNS`` instead of ``(N, 6)``; a stateful
session writes ``(N, 14)`` rows (``stateful_protocol.ROW_COLUMNS``). The
settings object's ``shape`` ("affine" or "quadratic") selects the IC-GN shape
function; a quadratic stateful session exchanges ``(N, 12)`` start warps and
``(N, 20)`` rows (``stateful_protocol``).

A stateful init in the carry-over mode without global motion compensation
may also carry ``progressive`` (worker 0.14.0): the session then runs each
point's progressive chain (progressive_carryover_backend), and every
match_stateful also writes one int32 chain record row per point
(``stateful_protocol.CHAIN_COLUMNS``) into the ``chain`` shared array.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import struct
import sys
import traceback
from dataclasses import asdict
from multiprocessing import shared_memory
from typing import BinaryIO, Mapping

import numpy as np

from .adapter import ZNCCIntegrationMode
from .capability import CapabilityReport, probe_cuda
from .errors import ZNCCError, ZNCCExecutionError, failure_code
from .execution import AdaptiveZNCCSession, ExecutionMode, NumericalMode
from .fused_backend import FusedZNCCOptions
from .icgn_reference import (
    ICGNSettings,
    INTERPOLATIONS,
    ROW_WIDTH as ICGN_ROW_WIDTH,
    SHAPES as ICGN_SHAPES,
)
from .identity import PACKAGE_ID, runtime_identity


PROTOCOL_VERSION = "shinari-gpu-zncc-ipc/3"
_MAX_CONTROL_BYTES = 1024 * 1024
_HEADER = struct.Struct(">I")
SUBPIXEL_METHODS = ("parabola", "gaussian", "icgn")
_LEGACY_ROW_WIDTH = 6
_MAX_ICGN_ITERATIONS = 1000
_ICGN_REQUEST_KEYS = frozenset(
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


class _ProtocolViolation(ValueError):
    pass


def _runtime_fingerprint(capability: CapabilityReport) -> dict:
    """Collect runtime versions and GPU identity for client-side comparison.

    A handshake requests these fields via ``expected_runtime_fingerprint``.
    The handshake also probes CUDA when no fingerprint is requested.
    """

    import cv2
    import cupy as cp

    fields = asdict(capability)
    device_index = int(fields.get("device_index", -1))
    pci_bus_id = str(
        cp.cuda.runtime.deviceGetPCIBusId(device_index)
    ).strip().lower()
    gpu_uuid = str(fields.get("gpu_uuid", "")).strip().lower()
    if gpu_uuid:
        identity_kind = "uuid"
        physical_identity = gpu_uuid
    elif pci_bus_id:
        identity_kind = "pci_bus_id"
        physical_identity = pci_bus_id
    else:
        raise RuntimeError("GPU physical identity is unavailable")
    return {
        "runtime_python": sys.executable,
        "python": str(fields.get("python", "")),
        "numpy": str(np.__version__),
        "opencv": str(cv2.__version__),
        "cupy": str(cp.__version__),
        "cuda_driver": int(cp.cuda.runtime.driverGetVersion()),
        "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
        "device_index": device_index,
        "device_name": str(fields.get("device_name", "")),
        "gpu_uuid": gpu_uuid,
        "gpu_pci_bus_id": pci_bus_id,
        "gpu_identity_kind": identity_kind,
        "gpu_physical_identity": physical_identity,
        "compute_capability": str(fields.get("compute_capability", "")),
        "total_vram_bytes": int(fields.get("total_vram_bytes", 0)),
    }


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("control pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_message(stream: BinaryIO) -> dict:
    size = _HEADER.unpack(_read_exact(stream, _HEADER.size))[0]
    if size < 2 or size > _MAX_CONTROL_BYTES:
        raise _ProtocolViolation(f"invalid control message size: {size}")
    try:
        value = json.loads(_read_exact(stream, size).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _ProtocolViolation(f"invalid JSON control message: {exc}") from exc
    if not isinstance(value, dict):
        raise _ProtocolViolation("control message must be a JSON object")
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
        raise _ProtocolViolation(f"response is not JSON serializable: {exc}") from exc
    if len(payload) > _MAX_CONTROL_BYTES:
        raise _ProtocolViolation("control response is too large")
    stream.write(_HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def _require_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _ProtocolViolation(f"{name} must be an integer >= {minimum}")
    return value


def _require_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ProtocolViolation(f"{name} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise _ProtocolViolation(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise _ProtocolViolation(f"{name} must be a finite number")
    return converted


def _parse_subpixel_request(
    request: Mapping, subset_count: int
) -> tuple[str, ICGNSettings | None, tuple[int, int] | None]:
    """Validate ``subpixel_method`` and the ``icgn`` object of an init request.

    Returns ``(method, settings, (grid_rows, grid_cols))``; the last two are
    None unless the method is icgn.  The icgn object must contain exactly the
    protocol keys, and ``grid_rows * grid_cols`` must equal ``subset_count``.
    """
    method = request.get("subpixel_method")
    if not isinstance(method, str) or method not in SUBPIXEL_METHODS:
        raise _ProtocolViolation("subpixel_method must be parabola, gaussian or icgn")
    icgn = request.get("icgn")
    if method != "icgn":
        if icgn is not None:
            raise _ProtocolViolation("icgn settings require subpixel_method icgn")
        return method, None, None
    if not isinstance(icgn, dict):
        raise _ProtocolViolation("icgn must be an object")
    keys = set(icgn)
    if keys != _ICGN_REQUEST_KEYS:
        raise _ProtocolViolation(
            "icgn fields differ; missing="
            f"{sorted(_ICGN_REQUEST_KEYS - keys)}, extra={sorted(keys - _ICGN_REQUEST_KEYS)}"
        )
    interpolation = icgn["interpolation"]
    if not isinstance(interpolation, str) or interpolation not in INTERPOLATIONS:
        raise _ProtocolViolation(
            "icgn.interpolation must be one of " + ", ".join(INTERPOLATIONS)
        )
    max_iter = _require_int(icgn["max_iter"], "icgn.max_iter", minimum=1)
    if max_iter > _MAX_ICGN_ITERATIONS:
        raise _ProtocolViolation(
            f"icgn.max_iter must be at most {_MAX_ICGN_ITERATIONS}"
        )
    conv_tol = _require_float(icgn["conv_tol"], "icgn.conv_tol")
    if conv_tol <= 0.0:
        raise _ProtocolViolation("icgn.conv_tol must be positive")
    reject_zncc = _require_float(icgn["reject_zncc"], "icgn.reject_zncc")
    if not -1.0 <= reject_zncc <= 1.0:
        raise _ProtocolViolation("icgn.reject_zncc must be within [-1, 1]")
    seed_retry = icgn["seed_retry"]
    if not isinstance(seed_retry, bool):
        raise _ProtocolViolation("icgn.seed_retry must be a boolean")
    max_dev = _require_float(icgn["seed_retry_max_dev"], "icgn.seed_retry_max_dev")
    if max_dev < 0.0:
        raise _ProtocolViolation("icgn.seed_retry_max_dev must be non-negative")
    candidate_switch = icgn["candidate_switch"]
    if not isinstance(candidate_switch, bool):
        raise _ProtocolViolation("icgn.candidate_switch must be a boolean")
    candidate = {"candidate_switch": candidate_switch}
    for name, low, high in (("candidate_trigger_delta", 0.0, 2.0),
                            ("candidate_min_zncc", -1.0, 1.0),
                            ("candidate_min_gain", 0.0, 2.0)):
        value = _require_float(icgn[name], "icgn." + name)
        if not low <= value <= high:
            raise _ProtocolViolation(f"icgn.{name} must be within [{low}, {high}]")
        candidate[name] = value
    for name, low in (("candidate_limit", 2), ("candidate_exclusion_radius", 1)):
        value = _require_int(icgn[name], "icgn." + name, minimum=low)
        if value > 10:
            raise _ProtocolViolation(f"icgn.{name} must be at most 10")
        candidate[name] = value
    grid_rows = _require_int(icgn["grid_rows"], "icgn.grid_rows", minimum=1)
    grid_cols = _require_int(icgn["grid_cols"], "icgn.grid_cols", minimum=1)
    if grid_rows * grid_cols != subset_count:
        raise _ProtocolViolation("icgn grid_rows * grid_cols must equal subset_count")
    shape = icgn["shape"]
    if not isinstance(shape, str) or shape not in ICGN_SHAPES:
        raise _ProtocolViolation("icgn.shape must be one of " + ", ".join(ICGN_SHAPES))
    try:
        settings = ICGNSettings(
            interpolation=interpolation,
            max_iter=max_iter,
            conv_tol=conv_tol,
            reject_zncc=reject_zncc,
            seed_retry=seed_retry,
            seed_retry_max_dev=max_dev,
            shape=shape,
            **candidate,
        )
    except ValueError as exc:
        raise _ProtocolViolation(f"icgn settings are invalid: {exc}") from exc
    return method, settings, (grid_rows, grid_cols)


def _require_descriptor(
    value: object,
    name: str,
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype,
) -> dict:
    if not isinstance(value, dict):
        raise _ProtocolViolation(f"{name} descriptor must be an object")
    shm_name = value.get("name")
    shape = value.get("shape")
    dtype_text = value.get("dtype")
    nbytes = value.get("nbytes")
    if not isinstance(shm_name, str) or not shm_name:
        raise _ProtocolViolation(f"{name}.name must be a non-empty string")
    if not isinstance(shape, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in shape
    ):
        raise _ProtocolViolation(f"{name}.shape must be an integer list")
    try:
        dtype = np.dtype(dtype_text)
    except (TypeError, ValueError) as exc:
        raise _ProtocolViolation(f"{name}.dtype is invalid") from exc
    shape_tuple = tuple(shape)
    if shape_tuple != expected_shape:
        raise _ProtocolViolation(
            f"{name} shape mismatch: expected {expected_shape}, got {shape_tuple}"
        )
    if dtype != expected_dtype:
        raise _ProtocolViolation(
            f"{name} dtype mismatch: expected {expected_dtype}, got {dtype}"
        )
    expected_nbytes = int(np.prod(expected_shape, dtype=np.int64)) * dtype.itemsize
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes != expected_nbytes:
        raise _ProtocolViolation(
            f"{name} nbytes mismatch: expected {expected_nbytes}, got {nbytes!r}"
        )
    return {
        "name": shm_name,
        "shape": shape_tuple,
        "dtype": dtype,
        "nbytes": expected_nbytes,
    }


def _attach_array(descriptor: dict, label: str) -> tuple[shared_memory.SharedMemory, np.ndarray]:
    try:
        shm = shared_memory.SharedMemory(
            name=descriptor["name"], create=False, track=False
        )
    except Exception as exc:
        raise _ProtocolViolation(f"cannot open {label} shared memory: {exc}") from exc
    # Page-aligned mappings can exceed the requested logical buffer size.
    # Reject mappings smaller than the validated array extent.
    if shm.size < descriptor["nbytes"]:
        shm.close()
        raise _ProtocolViolation(
            f"{label} shared memory is undersized: expected at least "
            f"{descriptor['nbytes']}, got {shm.size}"
        )
    array = np.ndarray(
        descriptor["shape"], dtype=descriptor["dtype"], buffer=shm.buf
    )
    return shm, array


class _WorkerState:
    def __init__(self) -> None:
        self.handshake_complete = False
        self.capability: CapabilityReport | None = None
        self.session: AdaptiveZNCCSession | None = None
        self.current_shm: shared_memory.SharedMemory | None = None
        self.output_shm: shared_memory.SharedMemory | None = None
        self.current: np.ndarray | None = None
        self.output: np.ndarray | None = None
        self.reference_shape: tuple[int, int] | None = None
        self.reference_dtype: np.dtype | None = None
        self.subset_count = 0
        self.subpixel_method: str | None = None
        self.row_width = _LEGACY_ROW_WIDTH
        self.stateful_arrays: dict[str, np.ndarray] = {}
        self.stateful_shms: list[shared_memory.SharedMemory] = []
        # The chain record of a progressive carry-over session (else None).
        self.chain: np.ndarray | None = None

    def reset(self) -> None:
        """Release matching state while preserving handshake state."""
        if self.session is not None:
            try:
                self.session.close()
            except Exception:
                logging.exception("failed to close accelerator session")
                if self.stateful_arrays:
                    # A failed fence can still own device pointers. Keep the
                    # session and fail the command; _serve exits this worker.
                    # Never ACK reset and initialize another stateful session
                    # in a CUDA context whose cleanup has not completed.
                    raise
            self.session = None
        self.current = None
        self.output = None
        self.stateful_arrays.clear()
        self.chain = None
        for shm in self.stateful_shms:
            try:
                shm.close()
            except Exception:
                logging.exception("failed to close stateful shared memory")
        self.stateful_shms.clear()
        for name in ("current_shm", "output_shm"):
            shm = getattr(self, name)
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    logging.exception("failed to close %s", name)
                setattr(self, name, None)
        self.reference_shape = None
        self.reference_dtype = None
        self.subset_count = 0
        self.subpixel_method = None
        self.row_width = _LEGACY_ROW_WIDTH

    def close(self) -> None:
        self.reset()

    def _record(self) -> dict:
        if self.session is None:
            raise _ProtocolViolation("accelerator session is not initialized")
        record = self.session.execution_record()
        record["worker_pid"] = os.getpid()
        record["protocol_version"] = PROTOCOL_VERSION
        record["runtime_identity"] = runtime_identity()
        return record

    def handshake(self, request: dict) -> dict:
        if self.handshake_complete:
            raise _ProtocolViolation("handshake was already completed")
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise _ProtocolViolation(
                "protocol version mismatch: "
                f"expected {PROTOCOL_VERSION!r}, got "
                f"{request.get('protocol_version')!r}"
            )
        self.capability = probe_cuda()
        expected_fingerprint = request.get("expected_runtime_fingerprint")
        if expected_fingerprint is not None and not (
            isinstance(expected_fingerprint, Mapping)
            and bool(expected_fingerprint)
        ):
            raise _ProtocolViolation(
                "expected_runtime_fingerprint must be a non-empty object or null"
            )
        runtime_fingerprint = (
            _runtime_fingerprint(self.capability)
            if expected_fingerprint is not None and self.capability.available
            else None
        )
        self.handshake_complete = True
        response = {
            "protocol_version": PROTOCOL_VERSION,
            "worker_pid": os.getpid(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "package": PACKAGE_ID,
            "runtime_identity": runtime_identity(),
            "capability": asdict(self.capability),
        }
        if runtime_fingerprint is not None:
            response["runtime_fingerprint"] = runtime_fingerprint
        return response

    def initialize(self, request: dict) -> dict:
        if not self.handshake_complete:
            raise _ProtocolViolation("handshake is required before init")
        if self.session is not None:
            raise _ProtocolViolation("accelerator session is already initialized")
        if self.capability is None:
            raise _ProtocolViolation("CUDA capability was not probed")

        image_shape_value = request.get("image_shape")
        if not isinstance(image_shape_value, list) or len(image_shape_value) != 2:
            raise _ProtocolViolation("image_shape must be [height, width]")
        image_shape = tuple(
            _require_int(item, f"image_shape[{index}]", minimum=1)
            for index, item in enumerate(image_shape_value)
        )
        try:
            image_dtype = np.dtype(request.get("image_dtype"))
        except (TypeError, ValueError) as exc:
            raise _ProtocolViolation("image_dtype is invalid") from exc
        if image_dtype != np.dtype(np.float32):
            raise _ProtocolViolation("image_dtype must be float32")
        subset_count = _require_int(request.get("subset_count"), "subset_count", minimum=1)
        subpixel_method, icgn_settings, icgn_grid_shape = _parse_subpixel_request(
            request, subset_count
        )
        if request.get("stateful") is not None:
            return self._initialize_stateful(request, image_shape, image_dtype,
                subset_count, subpixel_method, icgn_settings, icgn_grid_shape)
        from .adapter import require_image_edge_policy
        try:
            image_edge_policy = require_image_edge_policy(request.get("image_edge_policy", "one_sided"))
        except ValueError as exc:
            raise _ProtocolViolation(str(exc)) from exc
        from .progressive_backend import ProgressiveZNCCSession, normalize_progressive_config
        progressive = (normalize_progressive_config(request.get("progressive"),
            _require_int(request.get("subset_size"), "subset_size", minimum=1),
            _require_int(request.get("search_range"), "search_range", minimum=0))
            if request.get("progressive") is not None else None)
        row_width = (
            ICGN_ROW_WIDTH if subpixel_method == "icgn" or progressive is not None else _LEGACY_ROW_WIDTH
        )

        descriptors = request.get("shared_memory")
        if not isinstance(descriptors, dict):
            raise _ProtocolViolation("shared_memory must be an object")
        reference_desc = _require_descriptor(
            descriptors.get("reference"),
            "reference",
            expected_shape=image_shape,
            expected_dtype=image_dtype,
        )
        centers_desc = _require_descriptor(
            descriptors.get("centers"),
            "centers",
            expected_shape=(subset_count, 2),
            expected_dtype=np.dtype(np.float64),
        )
        current_desc = _require_descriptor(
            descriptors.get("current"),
            "current",
            expected_shape=image_shape,
            expected_dtype=image_dtype,
        )
        output_desc = _require_descriptor(
            descriptors.get("output"),
            "output",
            expected_shape=(subset_count, row_width),
            expected_dtype=np.dtype(np.float64),
        )

        reference_shm = centers_shm = None
        current_shm = output_shm = None
        reference_view = centers_view = current_view = output_view = None
        try:
            reference_shm, reference_view = _attach_array(reference_desc, "reference")
            centers_shm, centers_view = _attach_array(centers_desc, "centers")
            current_shm, current_view = _attach_array(current_desc, "current")
            output_shm, output_view = _attach_array(output_desc, "output")
            reference = np.array(reference_view, copy=True, order="C")
            centers = np.array(centers_view, dtype=np.float64, copy=True, order="C")

            numerical_mode = NumericalMode(request.get("numerical_mode", "fast"))
            fused_threads = _require_int(
                request.get("fused_threads"), "fused_threads", minimum=1
            )
            session_class = ProgressiveZNCCSession if progressive is not None else AdaptiveZNCCSession
            progressive_arguments = {"progressive": progressive} if progressive is not None else {}
            session = session_class(
                reference,
                centers,
                subset_size=_require_int(
                    request.get("subset_size"), "subset_size", minimum=1
                ),
                search_range=_require_int(
                    request.get("search_range"), "search_range", minimum=0
                ),
                integration_mode=ZNCCIntegrationMode(),
                execution_mode=ExecutionMode.ACCELERATED,
                numerical_mode=numerical_mode,
                capability=self.capability,
                frame_count=_require_int(
                    request.get("frame_count"), "frame_count", minimum=1
                ),
                fused_options=FusedZNCCOptions(threads_per_block=fused_threads),
                subpixel_method=subpixel_method,
                icgn_settings=icgn_settings,
                icgn_grid_shape=icgn_grid_shape,
                image_edge_policy=image_edge_policy,
                **progressive_arguments,
            )
            self.session = session
            self.current_shm = current_shm
            self.output_shm = output_shm
            self.current = current_view
            self.output = output_view
            self.reference_shape = image_shape
            self.reference_dtype = image_dtype
            self.subset_count = subset_count
            self.subpixel_method = subpixel_method
            self.row_width = row_width
            current_shm = output_shm = None
            current_view = output_view = None
            return {"execution_record": self._record()}
        finally:
            reference_view = None
            centers_view = None
            if reference_shm is not None:
                reference_shm.close()
            if centers_shm is not None:
                centers_shm.close()
            if current_shm is not None:
                current_view = None
                current_shm.close()
            if output_shm is not None:
                output_view = None
                output_shm.close()

    def _initialize_stateful(self, request, image_shape, image_dtype,
                             subset_count, subpixel_method, icgn_settings, icgn_grid_shape):
        from .stateful_backend import StatefulZNCCSession
        from .stateful_protocol import (array_specs, chain_record_spec, row_width_for,
                                        validate_metadata, validate_state_arrays, freeze_arrays,
                                        state_ack, warp_width_for)
        if request.get("numerical_mode", "fast") != "fast":
            raise _ProtocolViolation("stateful matching requires fast mode")
        metadata = validate_metadata(request["stateful"], "init")
        ss = _require_int(request.get("subset_size"), "subset_size", minimum=3)
        search_range = _require_int(request.get("search_range"), "search_range", minimum=0)
        progressive = None
        if request.get("progressive") is not None:
            # Progressive reduction combines with the carry-over alone (worker
            # 0.14.0); the CPU refuses it with reference updates and GMC.
            if metadata["mode"] != "carryover" or metadata["global_motion_comp"]:
                raise _ProtocolViolation("progressive search combines only with the carry-over "
                                         "mode without global motion compensation")
            from .progressive_backend import normalize_progressive_config
            try:
                progressive = normalize_progressive_config(request["progressive"], ss,
                                                           search_range)
            except ValueError as exc:
                raise _ProtocolViolation(str(exc)) from exc
        descriptors = request.get("shared_memory")
        if not isinstance(descriptors, dict):
            raise _ProtocolViolation("shared_memory must be an object")
        # A quadratic IC-GN session carries twelve-value starts and 20-column rows.
        warp_width = warp_width_for(
            subpixel_method, icgn_settings.shape if icgn_settings is not None else "affine")
        row_width = row_width_for(warp_width)
        specs = {**array_specs(subset_count, ss, warp_width),
                 "reference": (image_dtype, image_shape),
                 "centers": (np.dtype("float64"), (subset_count, 2)),
                 "current": (image_dtype, image_shape),
                 "output": (np.dtype("float64"), (subset_count, row_width))}
        if progressive is not None:
            specs["chain"] = chain_record_spec(subset_count)
        attached, views = {}, {}
        session = None
        try:
            for key, (dtype, shape) in specs.items():
                descriptor = _require_descriptor(descriptors.get(key), key,
                    expected_shape=shape, expected_dtype=dtype)
                attached[key], views[key] = _attach_array(descriptor, key)
            state_views = {k: views[k] for k in array_specs(subset_count, ss, warp_width)}
            snapshot = freeze_arrays(validate_state_arrays(state_views, subset_count, ss,
                                                           warp_width))
            session_class, extra = StatefulZNCCSession, {}
            if progressive is not None:
                # Imported only for this session; the other stateful sessions do not need it.
                from .progressive_carryover_backend import ProgressiveCarryoverSession
                session_class, extra = ProgressiveCarryoverSession, {"progressive": progressive}
            session = session_class(np.array(views["reference"], copy=True),
                np.array(views["centers"], copy=True), subset_size=ss,
                search_range=search_range,
                metadata=metadata, arrays=snapshot, subpixel_method=subpixel_method,
                icgn_settings=icgn_settings, icgn_grid_shape=icgn_grid_shape,
                fused_options=FusedZNCCOptions(threads_per_block=_require_int(
                    request.get("fused_threads"), "fused_threads", minimum=1)),
                image_edge_policy=request.get("image_edge_policy", "one_sided"), capability=self.capability,
                **extra)
            self.session = session
            self.current, self.output = views["current"], views["output"]
            self.current_shm, self.output_shm = attached.pop("current"), attached.pop("output")
            self.stateful_arrays = state_views
            self.stateful_shms = [attached.pop(k) for k in state_views]
            if progressive is not None:
                self.chain = views["chain"]
                self.stateful_shms.append(attached.pop("chain"))
            self.reference_shape, self.reference_dtype = image_shape, image_dtype
            self.subset_count, self.subpixel_method, self.row_width = subset_count, subpixel_method, row_width
            return {"execution_record": self._record(), "stateful_ack": state_ack(metadata, snapshot)}
        finally:
            views.clear()
            for shm in attached.values():
                shm.close()

    def match_stateful(self, request):
        if not self.stateful_arrays or self.session is None:
            raise _ProtocolViolation("stateful init is required")
        rows, ack = self.session.match(self.current, request.get("stateful"), self.stateful_arrays)
        if rows.shape != self.output.shape:
            raise ZNCCExecutionError("stateful output shape mismatch")
        chain = None
        if self.chain is not None:
            # The session rebuilds its chain record with every match.
            chain = getattr(self.session, "last_chain", None)
            if (not isinstance(chain, np.ndarray) or chain.shape != self.chain.shape
                    or chain.dtype != self.chain.dtype):
                raise ZNCCExecutionError("progressive chain record shape mismatch")
        np.copyto(self.output, rows, casting="no")
        if chain is not None:
            np.copyto(self.chain, chain, casting="no")
        return {"row_count": self.subset_count,
                "valid_count": int(np.count_nonzero(rows[:, 1])),
                "execution_record": self._record(), "stateful_ack": ack}

    def update_stateful(self, request):
        if not self.stateful_arrays or self.session is None:
            raise _ProtocolViolation("stateful init is required")
        ack = self.session.update(request.get("stateful"), self.stateful_arrays)
        return {"execution_record": self._record(), "stateful_ack": ack}

    def match(self, request: dict) -> dict:
        if self.stateful_arrays:
            raise _ProtocolViolation("stateful session requires match_stateful")
        if self.session is None or self.current is None or self.output is None:
            raise _ProtocolViolation("init is required before match")
        subpixel_method = request.get("subpixel_method", "parabola")
        if hasattr(self.session, "progressive_config"):
            if subpixel_method != self.subpixel_method:
                raise _ProtocolViolation("progressive subpixel_method differs from initialization")
            return self._match_icgn(subpixel_method=subpixel_method)
        if self.subpixel_method == "icgn":
            if subpixel_method != "icgn":
                raise _ProtocolViolation("subpixel_method must be icgn for this session")
            return self._match_icgn()
        if subpixel_method not in ("parabola", "gaussian"):
            raise _ProtocolViolation("subpixel_method must be parabola or gaussian")

        frame = self.session.process_frame(
            self.current, subpixel_method=subpixel_method
        )
        output = self.output
        # Columns: input-center index, u, v, matched x, matched y, ZNCC score.
        # Displacements and coordinates are in pixels (x rightward, y downward).
        # Invalid rows keep index -1 and NaN in the remaining columns.
        output.fill(np.nan)
        output[:, 0] = -1.0
        valid_indices = np.flatnonzero(frame.valid)
        if valid_indices.size:
            output[valid_indices, 0] = valid_indices.astype(np.float64, copy=False)
            output[valid_indices, 1] = frame.u[valid_indices]
            output[valid_indices, 2] = frame.v[valid_indices]
            output[valid_indices, 3] = frame.center_x[valid_indices]
            output[valid_indices, 4] = frame.center_y[valid_indices]
            output[valid_indices, 5] = frame.correlation[valid_indices]
        return {
            "row_count": self.subset_count,
            "valid_count": int(valid_indices.size),
            "execution_record": self._record(),
        }

    def _match_icgn(self, *, subpixel_method="icgn") -> dict:
        """Run one IC-GN frame and write the ``(N, 12)`` rows to the output array.

        The session performs the integer ZNCC search, ``prepare_frame``,
        ``icgn_reference.run_fixed_reference_icgn`` with the session's refine
        and ``rows_from_result``.  Every row carries its index; rejected rows
        hold NaN in columns 1..9 and their status code in column 10.
        """
        if self.session is None or self.current is None or self.output is None:
            raise _ProtocolViolation("init is required before match")
        frame = self.session.process_frame(self.current, subpixel_method=subpixel_method)
        rows = np.asarray(frame.rows, dtype=np.float64)
        output = self.output
        if rows.shape != output.shape:
            raise ZNCCExecutionError(
                f"IC-GN rows shape {rows.shape} differs from the output {output.shape}"
            )
        output.fill(np.nan)
        np.copyto(output, rows, casting="no")
        return {
            "row_count": self.subset_count,
            "valid_count": int(np.count_nonzero(frame.compact.valid)),
            "accepted_count": int(frame.accepted_count),
            "execution_record": self._record(),
        }


def _success(request_id: object, result: dict) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "ok": True,
        "result": result,
    }


def _failure(
    request_id: object,
    kind: str,
    exc: BaseException,
    execution_record: dict | None = None,
) -> dict:
    response = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "ok": False,
        "error": {
            "kind": kind,
            "type": type(exc).__name__,
            "message": str(exc),
            "code": failure_code(exc),
            "detail": dict(getattr(exc, "detail", {}) or {}),
        },
    }
    if execution_record is not None:
        response["execution_record"] = execution_record
    return response


def _serve(stdin: BinaryIO, stdout: BinaryIO) -> int:
    state = _WorkerState()
    try:
        while True:
            try:
                request = _read_message(stdin)
            except EOFError:
                return 0
            except _ProtocolViolation as exc:
                logging.exception("malformed control request")
                _write_message(stdout, _failure(None, "protocol", exc))
                return 2

            request_id = request.get("request_id")
            command = request.get("command")
            try:
                if request.get("protocol_version") != PROTOCOL_VERSION:
                    raise _ProtocolViolation("protocol_version is missing or mismatched")
                if isinstance(request_id, bool) or not isinstance(request_id, int):
                    raise _ProtocolViolation("request_id must be an integer")
                if command == "handshake":
                    result = state.handshake(request)
                elif command == "init":
                    result = state.initialize(request)
                elif command == "match":
                    result = state.match(request)
                elif command == "match_stateful":
                    result = state.match_stateful(request)
                elif command == "update_stateful":
                    result = state.update_stateful(request)
                elif command == "reset":
                    state.reset()
                    result = {"reset": True}
                elif command == "close":
                    _write_message(stdout, _success(request_id, {"closed": True}))
                    return 0
                else:
                    raise _ProtocolViolation(f"unknown command: {command!r}")
                _write_message(stdout, _success(request_id, result))
            except _ProtocolViolation as exc:
                logging.exception("protocol request failed: %s", command)
                _write_message(stdout, _failure(request_id, "protocol", exc))
                return 2
            except (ZNCCError, MemoryError) as exc:
                logging.exception("accelerator request failed: %s", command)
                record = state._record() if state.session is not None else None
                _write_message(
                    stdout,
                    _failure(request_id, "execution", exc, record),
                )
                return 3
            except Exception as exc:
                logging.exception("unexpected accelerator failure: %s", command)
                record = state._record() if state.session is not None else None
                _write_message(
                    stdout,
                    _failure(request_id, "execution", exc, record),
                )
                return 3
    finally:
        state.close()


def main() -> int:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(process)d %(message)s",
    )
    try:
        return _serve(sys.stdin.buffer, sys.stdout.buffer)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
