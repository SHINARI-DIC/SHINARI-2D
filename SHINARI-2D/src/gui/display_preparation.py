"""Qt-independent, frame-at-a-time display preparation in reusable children.

Only small control trees cross the pipe. The parent owns every input/output
mapping; the child calls the existing numerical functions without changing
their arithmetic. Completed results reconnect unchanged fields to the caller's
original DICResult, so geometry and provenance retain their existing lifetime.

The service owns up to ``lanes`` child processes ("lanes"). Each lane has one
parent thread and one child; the lanes share a single request queue. Priority
requests (the frame the viewer waits for) are always assigned first, and with
two or more lanes the last lane is a reserve that only takes priority
requests, so a display request never waits for the speculative series.
Every lane runs the same child code with the same single-thread limits, so the
prepared bytes do not depend on the lane count.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
import copy
import functools
import hashlib
import heapq
import multiprocessing as mp
import os
from pathlib import Path
import struct
import threading
import time
import traceback
import uuid
import weakref
from typing import Any, Callable

import numpy as np

from src.gui.display_cache_store import AttachedArrays, DisplayCacheStore, write_arrays


DISPLAY_COMPONENTS = (
    "u", "v", "exx", "eyy", "exy", "e1", "e2", "theta_p", "correlation",
    "ezz", "ezz_finite", "gamma_eq",
)
# These values already belong to the assembled result. In particular u/v are
# views of displacements, including after correction, so publishing them again
# would duplicate a whole displacement series. Reconnect read-only views after
# changed fields have been assembled rather than copying them as components.
_RESULT_COMPONENTS = ("u", "v", "exx", "eyy", "exy", "correlation")
# The other display components are calculated from a result's properties
# (principal strains and angle, thickness strains, equivalent shear). Only the
# "identity" operation computes and publishes them, for a series whose view
# draws one of them; the correction and the strain conversion publish the
# changed result alone (_component_names).
DERIVED_COMPONENTS = tuple(name for name in DISPLAY_COMPONENTS if name not in _RESULT_COMPONENTS)
# 6: the correction and the strain conversion no longer publish the derived
# components, so their records (and every record of protocol 5) are not
# reused: the protocol is part of each record's settings digest.
_PROTOCOL = 6


def _component_names(operation):
    """The derived components an operation publishes besides its changed fields."""
    return DERIVED_COMPONENTS if operation == "identity" else ()

# Lane planning. A child holds the numerical imports (about 100 MiB on
# Windows) plus the working set of one in-flight request. Lanes may use at
# most half of the free memory that remains after a fixed headroom and the
# display cache's own RAM budget, and at most one speculative lane per three
# physical cores (eight at most), so the GUI, the analysis pool and other
# applications keep their share of the machine. A large grid's series is
# prepared nearly in proportion to the lane count (measured up to six
# speculative lanes); the correction and strain series pause while an
# analysis or a batch run owns the CPU.
LANE_CHILD_BYTES = 100 * 1024 ** 2
DEFAULT_LANE_SCRATCH_BYTES = 64 * 1024 ** 2
LANE_MEMORY_HEADROOM_BYTES = 256 * 1024 ** 2
LANE_MEMORY_SHARE = 0.5
PHYSICAL_CORES_PER_SPECULATIVE_LANE = 3
MAX_SPECULATIVE_LANES = 8
# Development and test override of the planned lane count (an integer). It is
# not a user setting: the manual does not mention it, and the product never
# sets it. GUI tests fix it so their timing does not depend on the machine.
LANE_COUNT_ENV = "SHINARI_DISPLAY_LANES"
MAX_LOOKAHEAD = 8
# A cancelled request lets its child finish the current frame instead of being
# killed, unless the child stays silent longer than this.
ABANDON_TIMEOUT_S = 30.0
# An idle lane re-reads the request queue at least this often; requests,
# promotions, pauses and closing notify it at once.
LANE_IDLE_WAIT_S = 0.05


class DisplayPreparationError(RuntimeError):
    """A preparation process or an unchanged numerical function failed."""


class DisplayPreparationCancelled(DisplayPreparationError):
    """Only this request was cancelled; completed views remain valid."""


class DisplayPreparationClosed(DisplayPreparationError):
    """The project-owned preparation service has been closed."""


class _ChildReportedError(DisplayPreparationError):
    """The child finished the request with an exception and is idle again."""


@dataclass(frozen=True)
class PreparedResult:
    result: Any
    components: dict[str, np.ndarray]
    cache_key: str


@dataclass(frozen=True)
class LanePlan:
    """How many child processes a service owns and how many may speculate."""
    lanes: int
    speculative: int

    @property
    def reserve(self) -> int:
        return self.lanes - self.speculative

    @property
    def lookahead(self) -> int:
        """Frames to prepare ahead of a moving view (about two per lane)."""
        return lookahead_count(self.speculative)


def lookahead_count(speculative_lanes: int) -> int:
    return max(2, min(MAX_LOOKAHEAD, 2 * max(1, int(speculative_lanes))))


def _lane_plan_from_count(count: int) -> LanePlan:
    count = max(1, int(count))
    return LanePlan(count, count - 1 if count >= 2 else 1)


def plan_display_lanes(physical_cores: int | None = None,
                       available_memory_bytes: int | None = None,
                       scratch_bytes: int = DEFAULT_LANE_SCRATCH_BYTES,
                       override: int | str | None = None,
                       store_budget_bytes: int | None = None) -> LanePlan:
    """Decide the lane count from the CPU and the currently free memory.

    One speculative lane per ``PHYSICAL_CORES_PER_SPECULATIVE_LANE`` physical
    cores (at least one, at most ``MAX_SPECULATIVE_LANES``), plus one reserve
    lane for priority requests when the machine has two or more cores. The
    total is then limited so that ``LANE_MEMORY_SHARE`` of the free memory
    that remains after ``LANE_MEMORY_HEADROOM_BYTES`` and the display cache's
    RAM budget (``store_budget_bytes``; by default the store's own rule, a
    quarter of the free memory up to 4 GiB) covers every child and one
    in-flight request per lane. The cache budget is counted because a long
    series fills it while the lanes are busy. A single lane serves both kinds
    of request.

    With 24 physical cores and enough free memory this gives eight
    speculative lanes and the reserve; with 16 cores five and the reserve.

    Two lanes (one speculative, one reserve) prepare a series no faster than
    one lane; the reserve is kept anyway because a display request then
    starts at once instead of waiting for the speculative frame in flight
    (seconds for a large grid), and while the view moves both lanes work:
    the frames ahead of the view on the speculative lane, the viewed frame
    on the reserve.

    ``override`` (or the environment variable ``SHINARI_DISPLAY_LANES``, a
    development and test override that is not a user setting) fixes the total.
    """
    if override is None:
        override = os.environ.get(LANE_COUNT_ENV)
    if override not in (None, ""):
        try:
            return _lane_plan_from_count(int(override))
        except (TypeError, ValueError):
            pass
    if physical_cores is None:
        from src.core.hardware import _safe_logical_cores, _safe_physical_cores
        physical_cores = _safe_physical_cores(_safe_logical_cores())
    cores = max(1, int(physical_cores))
    speculative = max(1, min(MAX_SPECULATIVE_LANES, cores // PHYSICAL_CORES_PER_SPECULATIVE_LANE))
    total = speculative + (1 if cores >= 2 else 0)
    if available_memory_bytes is None:
        from src.core.hardware import available_memory_bytes as _available
        available_memory_bytes = _available()
    available = max(0, int(available_memory_bytes))
    if store_budget_bytes is None:
        from src.gui.display_cache_store import default_ram_budget_bytes
        store_budget_bytes = default_ram_budget_bytes(available)
    reserved = LANE_MEMORY_HEADROOM_BYTES + max(0, int(store_budget_bytes))
    usable = max(0, available - reserved) * LANE_MEMORY_SHARE
    per_lane = LANE_CHILD_BYTES + max(0, int(scratch_bytes))
    by_memory = int(usable // per_lane)
    return _lane_plan_from_count(min(total, by_memory))


def _hash_array_bytes(digest, value):
    """Feed the C-order bytes of one array, preceded by their length.

    A contiguous array is fed as one buffer (hashlib releases the GIL for it);
    a strided view is fed in bounded chunks. Both produce the same stream.
    """
    digest.update(struct.pack("<Q", value.nbytes))
    if not value.size:
        return
    if value.ndim == 0:
        digest.update(value.tobytes(order="C"))
    elif value.flags.c_contiguous:
        digest.update(memoryview(value).cast("B"))
    else:
        for chunk in np.nditer(value, flags=["external_loop", "buffered", "zerosize_ok"],
                               op_flags=["readonly"], order="C",
                               buffersize=max(1, 65536 // value.dtype.itemsize)):
            digest.update(chunk.tobytes(order="C"))


def _hash_value(digest, value):
    """Hash exact values, including array dtype/shape/bytes, one frame at a time."""
    def token(data):
        digest.update(struct.pack("<Q", len(data)))
        digest.update(data)

    if isinstance(value, np.ndarray):
        token(b"array")
        token(value.dtype.str.encode("ascii"))
        _hash_value(digest, value.shape)
        if value.dtype.hasobject:
            raise TypeError("Display result arrays must have numerical dtypes")
        _hash_array_bytes(digest, value)
    elif isinstance(value, np.generic):
        token(b"numpy-scalar")
        token(value.dtype.str.encode("ascii"))
        token(value.tobytes())
    elif is_dataclass(value) and not isinstance(value, type):
        token(type(value).__qualname__.encode("utf-8"))
        for field in fields(value):
            _hash_value(digest, field.name)
            _hash_value(digest, getattr(value, field.name))
    elif isinstance(value, dict):
        token(b"dict")
        # Insertion order is part of the metadata representation. It cannot
        # accidentally make different content share a persistent identity.
        _hash_value(digest, len(value))
        for key, item in value.items():
            _hash_value(digest, key)
            _hash_value(digest, item)
    elif isinstance(value, (tuple, list)):
        token(b"tuple" if isinstance(value, tuple) else b"list")
        _hash_value(digest, len(value))
        for item in value:
            _hash_value(digest, item)
    elif value is None:
        token(b"none")
    elif isinstance(value, bool):
        token(b"true" if value else b"false")
    elif isinstance(value, int):
        token(b"int" + str(value).encode("ascii"))
    elif isinstance(value, float):
        token(b"float" + struct.pack("<d", value))
    elif isinstance(value, str):
        token(b"str" + value.encode("utf-8"))
    elif isinstance(value, bytes):
        token(b"bytes" + value)
    else:
        raise TypeError(f"Unsupported display metadata type: {type(value).__name__}")


def _digest(value):
    digest = hashlib.sha256()
    _hash_value(digest, value)
    return digest.hexdigest()


# Remembered input digests. Every request hashes all fields of its input
# frame (its persistent identity), and a settings change requests the same
# result objects again: for a small grid that hashing was a fifth of the
# parent's per-frame work, and the lanes' parent threads queue for the GIL
# while they hash. A digest is reused only for the very object it was
# computed for (held weakly, so it is checked by identity, never by an id
# that a later object may reuse), and only while each field still holds the
# same object as then. Arrays are never written in place after a result is
# handed out: the only in-place write in the product, the ghost-cell repair,
# runs before the analysis publishes its results and also replaces the
# strain and position fields, which this check detects. The entry goes away
# with its result and holds the field arrays only weakly.
_RESULT_DIGESTS: dict = {}


def _field_token(value):
    # An array is held weakly: a replaced field's old array is not kept.
    return weakref.ref(value) if isinstance(value, np.ndarray) else value


def _token_holds(token, value):
    if isinstance(token, weakref.ref):
        # A dead reference must not match a field that now holds None.
        target = token()
        return target is not None and target is value
    return token is value


def _forget_result_digest(key, reference):
    entry = _RESULT_DIGESTS.get(key)
    if entry is not None and entry[0] is reference:
        _RESULT_DIGESTS.pop(key, None)


def _result_digest(result, field_values):
    """``_digest(field_values)``, reused for the same unchanged result object."""
    key = id(result)
    values = tuple(field_values.values())
    entry = _RESULT_DIGESTS.get(key)
    if (entry is not None and entry[0]() is result and len(entry[1]) == len(values)
            and all(_token_holds(token, value) for token, value in zip(entry[1], values))):
        return entry[2]
    value_digest = _digest(field_values)
    try:
        reference = weakref.ref(result, functools.partial(_forget_result_digest, key))
    except TypeError:
        return value_digest
    # Plain dictionary operations are atomic under the GIL; a lookup always
    # confirms the object itself, so a race only costs a recomputation.
    _RESULT_DIGESTS[key] = (reference, tuple(_field_token(value) for value in values),
                            value_digest)
    return value_digest


def _encode(value, array):
    if isinstance(value, np.ndarray):
        return {"t": "array", "v": array(value)}
    if isinstance(value, np.generic):
        return {"t": "scalar", "dtype": value.dtype.str, "v": value.tobytes().hex()}
    if isinstance(value, dict):
        return {"t": "dict", "v": [[_encode(k, array), _encode(v, array)] for k, v in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"t": "tuple" if isinstance(value, tuple) else "list", "v": [_encode(v, array) for v in value]}
    if isinstance(value, bytes):
        return {"t": "bytes", "v": value.hex()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"t": "value", "v": value}
    raise TypeError(f"Unsupported display metadata type: {type(value).__name__}")


def _decode(value, array):
    kind = value["t"]
    if kind == "array":
        return array(value["v"])
    if kind == "scalar":
        return np.frombuffer(bytes.fromhex(value["v"]), dtype=value["dtype"])[0]
    if kind == "bytes":
        return bytes.fromhex(value["v"])
    if kind == "dict":
        return {_decode(k, array): _decode(v, array) for k, v in value["v"]}
    if kind == "tuple":
        return tuple(_decode(v, array) for v in value["v"])
    if kind == "list":
        return [_decode(v, array) for v in value["v"]]
    return value["v"]


def _array_bytes(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_array_bytes(k) + _array_bytes(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_array_bytes(v) for v in value)
    return 0


def _normal_settings(settings):
    # Settings are small captured values, unlike the retained result series.
    output = copy.deepcopy(dict(settings or {}))
    for key in ("params", "correction_params"):
        value = output.get(key)
        if is_dataclass(value) and not isinstance(value, type):
            output[key] = {f.name: getattr(value, f.name) for f in fields(value)}
    return output


def _identity_component_input_fields(field_values):
    """Transfer only the fields read by identity's six derived properties.

    e1/e2/theta_p/ezz/gamma_eq use the three stored in-plane strains.
    ezz_finite first uses the stored Jacobian, then complete analytical
    gradients when strain_from_affine is true, otherwise displacement and
    tracked coordinates to recover the reference-grid gradients. Keep those
    legacy fallbacks exact, including partially missing analytical gradients.

    The child returns the identical temporary DICResult for this operation:
    omitted fields therefore cannot become changed fields. The parent retains
    the complete original result and reconnects its stored components there.
    Persistent identity still hashes every original field before this helper.
    """
    required = {"exx", "eyy", "exy", "inplane_jacobian", "strain_from_affine"}
    if field_values["inplane_jacobian"] is None:
        affine = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")
        if field_values["strain_from_affine"] and all(
                field_values[name] is not None for name in affine):
            required.update(affine)
        else:
            required.update(("displacements", "grid_x", "grid_y"))
    return {name: value if name in required else None
            for name, value in field_values.items()}


def _calculate(result, operation, settings):
    if operation == "identity":
        return result
    if operation == "correction":
        from src.core.correction import CorrectionParameters, apply_correction_to_result
        params = settings.get("params", settings.get("correction_params", {}))
        return apply_correction_to_result(
            result, CorrectionParameters(**params),
            step_size=settings.get("step_size", settings.get("step", 1)),
            displacement_smoothing_sigma=settings.get("displacement_smoothing_sigma", 0.0),
            strain_window=settings.get("strain_window", 1),
            disp_reg_lambda=settings.get("disp_reg_lambda", 0.0),
            measure=settings.get("measure", "engineering"),
        )
    if operation == "strain":
        from src.core.dic_engine import recompute_result_strain_measure
        return recompute_result_strain_measure(
            result, settings.get("measure", "engineering"),
            step=settings.get("step", settings.get("step_size", 1)),
            displacement_smoothing_sigma=settings.get("displacement_smoothing_sigma", 0.0),
            strain_window=settings.get("strain_window", 1),
            disp_reg_lambda=settings.get("disp_reg_lambda", 0.0),
            source_measure=settings.get("source_measure", "engineering"),
            force_recompute=settings.get("force_recompute", False),
        )
    raise ValueError(f"Unknown display preparation operation: {operation}")


def _child_frame(connection, request):
    """Keep all numerical arrays out of messages in both directions."""
    from src.core.dic_engine import DICResult
    inputs = {}
    input_handles = []
    raw = result = None
    arrays, values = {}, {}
    abandoned = False
    try:
        # The inputs share one staging segment, the outputs one slab per
        # dtype: each segment is mapped once, not once per array.
        attached = AttachedArrays(request["inputs"], writable=False)
        input_handles.append(attached)
        inputs.update(attached.arrays)
        values = {name: _decode(tree, inputs.__getitem__) for name, tree in request["fields"].items()}
        raw = DICResult(**values)
        result = _calculate(raw, request["operation"], request["settings"])
        aliases = {}

        def output_array(value):
            identity = id(value)
            if identity not in aliases:
                key = "a" + str(len(arrays))
                aliases[identity] = key
                arrays[key] = value
            return aliases[identity]

        changes = {}
        for field in fields(raw):
            value = getattr(result, field.name)
            if value is not getattr(raw, field.name):
                changes[field.name] = _encode(value, output_array)
        # A corrected or converted frame's derived components are prepared
        # later, by the identity operation, while a view draws one of them.
        components = {name: output_array(getattr(result, name))
                      for name in _component_names(request["operation"])}
        specs = {name: {"dtype": value.dtype.str, "shape": tuple(value.shape)} for name, value in arrays.items()}
        metadata = {"changes": changes, "components": components, "protocol": _PROTOCOL,
                    "result_components": list(_RESULT_COMPONENTS)}
        connection.send({"kind": "plan", "request_id": request["request_id"], "specs": specs, "metadata": metadata})
        publication = connection.recv()
        if publication.get("request_id") != request["request_id"]:
            raise RuntimeError("Unexpected display publication request")
        if publication.get("kind") == "abandon":
            # The parent cancelled this frame; release everything without
            # publishing. The child stays usable for the next request.
            abandoned = True
        elif publication.get("kind") != "publish":
            raise RuntimeError("Unexpected display publication request")
        else:
            # Each output slab is mapped once for all its arrays.
            write_arrays(publication["outputs"], arrays)
    finally:
        # Parent allocations can be released only after this acknowledgement.
        raw = result = None
        inputs.clear()
        values.clear()
        arrays.clear()
        for attached in input_handles:
            attached.close()
    connection.send({"kind": "done", "request_id": request["request_id"], "abandoned": abandoned})


def _warmup_result():
    """A small synthetic frame with a gap and outliers for the child's warm-up."""
    from src.core.dic_engine import DICResult
    yy, xx = np.indices((12, 12), dtype=np.float64)
    x, y = 20 + 5 * xx, 30 + 5 * yy
    u = .02 * x + .005 * y
    v = -.004 * x - .012 * y
    u[4, 5] += 6        # outliers that the correction reclassifies
    v[7, 3] -= 5
    u[0, 0] = v[0, 0] = np.nan
    zero = np.zeros((12, 12))
    return DICResult(displacements=np.stack((u, v), axis=-1), correlation=np.full((12, 12), .95),
                     exx=zero, eyy=zero.copy(), exy=zero.copy(),
                     grid_x=x + np.where(np.isfinite(u), u, 0),
                     grid_y=y + np.where(np.isfinite(v), v, 0), backend="warmup")


def _warm_child_numerics():
    """Run each operation once on a synthetic frame and discard the result.

    The correction and strain paths import SciPy modules and initialise
    native routines on their first call (several hundred milliseconds), which
    otherwise lands on the first display request served by a fresh child.
    The same functions with the same settings produce the same bytes
    afterwards, so prepared values do not depend on this warm-up. Any
    failure here is ignored: a real request reports its own error.
    """
    import warnings
    try:
        from dataclasses import asdict
        from src.core import correlation_rematch  # noqa: F401  (SciPy ndimage)
        from src.core.correction import CorrectionParameters
        settings = dict(displacement_smoothing_sigma=.4, strain_window=3, disp_reg_lambda=.2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _calculate(_warmup_result(), "correction", dict(
                params=asdict(CorrectionParameters(enabled=True)), step_size=5,
                measure="engineering", **settings))
            _calculate(_warmup_result(), "strain", dict(
                measure="true", step=5, source_measure="engineering",
                force_recompute=True, **settings))
    except BaseException:
        pass


def _child_main(connection):
    # Native libraries should not steal the analysis process pool's CPU budget.
    from src.core import dic_engine, correction  # noqa: F401
    import cv2
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        try:
            # A process handle alone does not mean its numerical imports are
            # ready. Acknowledge only after imports, native limits and the
            # first-call warm-up finish, so startup overlaps project loading
            # instead of the first display request.
            _warm_child_numerics()
            connection.send({"kind": "ready", "protocol": _PROTOCOL})
            while True:
                request = connection.recv()
                if request.get("kind") == "close":
                    return
                if request.get("kind") != "prepare":
                    raise RuntimeError("Unknown display preparation message")
                try:
                    _child_frame(connection, request)
                except BaseException as exc:
                    connection.send({"kind": "error", "request_id": request["request_id"],
                                     "error_type": type(exc).__name__, "error": str(exc),
                                     "traceback": traceback.format_exc()})
        except (EOFError, BrokenPipeError, OSError):
            pass
        finally:
            connection.close()


@dataclass
class _Request:
    number: int
    result: Any
    operation: str
    settings: dict
    series_key: Any
    frame_index: int
    frame_count: int
    priority: bool
    cancelled: threading.Event
    done: threading.Event
    priority_check: Callable[[], bool] | None = None
    value: PreparedResult | None = None
    error: BaseException | None = None
    # Set with cancellation when the frame is not worth finishing: the child
    # computing it is stopped instead of being let abandon the frame.
    discard: bool = False

    def is_priority(self):
        """Static priority, or a request promoted after it was queued.

        A series item that the viewer starts waiting for while it is already
        queued speculatively is promoted in place instead of being queued a
        second time. The check is cheap and is evaluated under the service
        lock; a failing check counts as speculative.
        """
        if self.priority:
            return True
        check = self.priority_check
        if check is None:
            return False
        try:
            promoted = bool(check())
        except BaseException:
            return False
        if promoted:
            self.priority = True
        return promoted


class _Lane:
    """One parent thread and the child process it owns."""

    def __init__(self, index, reserve):
        self.index = index
        self.reserve = reserve
        self.process = None
        self.connection = None
        self.thread = None
        self.active = None
        self.phase = "idle"
        self.ready = False
        self.warmup_status = "idle"
        self.warmup_error = None
        self.warmup_pending = False
        self.child_starts = 0
        self.requests_completed = 0

    def status(self):
        process = self.process
        return dict(index=self.index, reserve=self.reserve,
                    child_pid=process.pid if process is not None else None,
                    child_ready=self.ready, warmup_status=self.warmup_status,
                    warmup_error=self.warmup_error, child_starts=self.child_starts,
                    requests_completed=self.requests_completed,
                    active_request_id=self.active.number if self.active is not None else None,
                    active_phase=self.phase)


class DisplayPreparationService:
    """Project-owned service. Call :meth:`prepare` from a QThread adapter.

    ``series_key`` is a parent-session token, never a persistent cache key.
    Persistent identity uses the entire frame's numeric/metadata content and
    captured calculation settings, plus the implementation fingerprint.

    ``lanes`` is a count or a :class:`LanePlan`. With one lane the service
    behaves as a single reusable child. With more, requests are assigned to
    idle lanes in priority-then-arrival order; the last lane takes priority
    requests only. While paused, at most one lane runs and only priority
    requests start.
    """

    def __init__(self, cache_root, memory_budget_bytes=None, lanes=1, *,
                 persist=True, cache_policy=None):
        self._store = DisplayCacheStore(cache_root, ram_budget_bytes=memory_budget_bytes,
                                        persist=persist, cache_policy=cache_policy)
        self._condition = threading.Condition()
        self._process_lock = threading.Lock()
        self._series_lock = threading.Lock()
        self._pending = []
        self._closed = False
        self._paused = False
        self._counter = 0
        self._implementation_hash = None
        self._series = {}
        self._local = threading.local()
        plan = lanes if isinstance(lanes, LanePlan) else _lane_plan_from_count(lanes)
        if not 1 <= plan.speculative <= plan.lanes:
            raise ValueError("Display preparation lane plan is inconsistent")
        self._plan = plan
        self._lanes = [_Lane(index, reserve=index >= plan.speculative) for index in range(plan.lanes)]
        self._live_lanes = len(self._lanes)
        self._statistics = dict(requests_started=0, requests_completed=0, cache_hits=0)
        for lane in self._lanes:
            lane.thread = threading.Thread(
                target=self._lane_main, args=(lane,),
                name=f"display-preparation-{lane.index}", daemon=True)
        # Retained for callers that identified the single broker thread.
        self._thread = self._lanes[0].thread
        for lane in self._lanes:
            lane.thread.start()

    # ---- lane layout ----

    @property
    def lane_plan(self):
        return self._plan

    @property
    def lane_count(self):
        return self._plan.lanes

    @property
    def speculative_lanes(self):
        """Lanes that may take speculative (non-priority) requests."""
        return self._plan.speculative

    @property
    def reserve_lanes(self):
        return self._plan.reserve

    @property
    def lookahead_count(self):
        return self._plan.lookahead

    def _first_process(self):
        # Lanes start their children on first use, so the first lane with a
        # child stands for "the" child of callers written for one lane.
        return next((lane.process for lane in self._lanes if lane.process is not None), None)

    @property
    def child_pid(self):
        """The pid of the first lane that owns a child (all lanes: ``statistics``)."""
        with self._process_lock:
            process = self._first_process()
            return process.pid if process is not None else None

    @property
    def worker_process(self):
        """The first owned multiprocessing.Process, for lifecycle diagnostics."""
        with self._process_lock:
            return self._first_process()

    @property
    def worker_processes(self):
        """Every lane's owned process (None where a lane has no child)."""
        with self._process_lock:
            return [lane.process for lane in self._lanes]

    @property
    def statistics(self):
        with self._condition:
            result = dict(self._statistics)
            lanes = [lane.status() for lane in self._lanes]
        first = next((lane for lane in lanes if lane["child_pid"] is not None), lanes[0])
        active = next((lane for lane in lanes if lane["active_request_id"] is not None), first)
        statuses = [lane["warmup_status"] for lane in lanes]
        if self._closed:
            warmup = "closed"
        else:
            warmup = next((state for state in ("failed", "starting", "requested", "ready")
                           if state in statuses), "idle")
        result.update(
            child_starts=sum(lane["child_starts"] for lane in lanes),
            child_pid=first["child_pid"],
            child_ready=any(lane["child_ready"] for lane in lanes),
            lanes_ready=sum(1 for lane in lanes if lane["child_ready"]),
            warmup_status=warmup,
            warmup_error=next((lane["warmup_error"] for lane in lanes
                               if lane["warmup_error"] is not None), None),
            active_request_id=active["active_request_id"],
            active_phase=active["active_phase"],
            active_lanes=sum(1 for lane in lanes if lane["active_request_id"] is not None),
            lane_count=self._plan.lanes, speculative_lanes=self._plan.speculative,
            lanes=lanes,
        )
        result["storage"] = {name: getattr(self._store, name) for name in (
            "ram_budget_bytes", "ram_allocated_bytes", "scratch_reserved_bytes",
            "ram_used_bytes", "estimated_peak_bytes", "persist_failures",
            "persist_skipped",
        )}
        return result

    # ---- control ----

    def set_paused(self, paused=True):
        """Pause speculative work while analysis owns the CPU; priority may run."""
        with self._condition:
            self._paused = bool(paused)
            self._condition.notify_all()

    def warmup(self, *, all_lanes=False):
        """Request asynchronous imports, without preparing a result or any arrays.

        Eligible frame requests take precedence. Bootstrap is permitted while
        speculative calculation is paused, so loading/analysis can hide startup.
        Repeated calls share the same children; ``child_ready`` confirms that
        at least one lane is ready and ``lanes_ready`` counts them.

        By default only the first speculative lane and the reserve lanes
        start their children (the lanes a first display request and its
        lookahead use), so a project load or analysis start is not joined by
        every child at once; the other speculative lanes start on their first
        request. ``all_lanes`` starts every lane, for tests and diagnostics.
        """
        with self._condition:
            if self._closed:
                raise DisplayPreparationClosed("Display preparation service is closed")
            for lane in self._lanes:
                if not (all_lanes or lane.reserve or lane.index == 0):
                    continue
                lane.warmup_pending = True
                if not lane.ready:
                    lane.warmup_status = "requested"
            self._condition.notify_all()

    @property
    def cache_usage(self):
        return self._store.cache_usage

    def request_cache_cleanup(self):
        self._store.request_cleanup()

    def release_cache_usage(self):
        """Give up the usage claim once queued records are written (closed window)."""
        self._store.release_usage()

    def wait_persisted(self, timeout=None):
        """Wait until every prepared frame so far has its cache record on disk.

        Prepared values are returned before their persistent record is
        written (the store's persister thread writes it), and ``close``
        does not wait for the records; tests and diagnostics that read the
        records, or reopen the cache in this process, call this first (it
        also works after ``close``). Returns False only on timeout; frames
        left unpersisted are counted in ``statistics["storage"]``.
        """
        return self._store.wait_persisted(timeout)

    def notify_promotion(self):
        """Re-evaluate queued requests now: one may have become a priority.

        A series worker calls this when the viewer attaches its token to an
        item the service already holds (``_Request.priority_check``), so the
        reserve lane picks it up at once instead of at its next periodic wake.
        """
        with self._condition:
            self._condition.notify_all()

    def discard_in_flight(self):
        """Cancel every request now; children computing one are stopped, not awaited.

        For the owner's close preparation: a cancelled request normally lets
        its child finish and abandon the frame (so a settings change keeps the
        children), but no frame being computed is worth waiting for when the
        window closes. The service stays open; a lane restarts its child on
        its next request. Callers cancel their workers first, so no request
        of theirs is queued after this call.
        """
        with self._condition:
            for lane in self._lanes:
                request = lane.active
                if request is not None:
                    request.discard = True
                    request.cancelled.set()
            for _, _, pending in self._pending:
                pending.error = DisplayPreparationCancelled("Display preparation was cancelled")
                pending.done.set()
            self._pending.clear()
            self._condition.notify_all()

    def prepare(self, result, *, operation="identity", settings=None, series_key=None,
                frame_index=0, frame_count=1, is_cancelled: Callable[[], bool] | None = None,
                priority=False, priority_check: Callable[[], bool] | None = None):
        """Prepare one frame and wait for it; ``priority_check`` may promote it later."""
        if is_cancelled is not None and is_cancelled():
            raise DisplayPreparationCancelled("Display preparation was cancelled")
        with self._condition:
            if self._closed:
                raise DisplayPreparationClosed("Display preparation service is closed")
            self._counter += 1
            request = _Request(self._counter, result, operation, _normal_settings(settings), series_key,
                               int(frame_index), int(frame_count), bool(priority),
                               threading.Event(), threading.Event(), priority_check)
            heapq.heappush(self._pending, (not priority, request.number, request))
            self._condition.notify_all()
        while not request.done.wait(0.02):
            try:
                cancelled = is_cancelled is not None and is_cancelled()
            except BaseException:
                self._cancel_request(request)
                # Wait for ownership release before letting an adapter finish.
                request.done.wait()
                raise
            if cancelled:
                self._cancel_request(request)
        if request.error is not None:
            raise request.error
        return request.value

    def _cancel_request(self, request):
        with self._condition:
            request.cancelled.set()
            for index, entry in enumerate(self._pending):
                if entry[2] is request:
                    # An unstarted request owns no staging or child work.
                    # Finish it now even if bootstrap/another frame is busy;
                    # only active requests must await lane cleanup.
                    self._pending.pop(index)
                    heapq.heapify(self._pending)
                    request.error = (
                        DisplayPreparationClosed("Display preparation service is closed")
                        if self._closed else
                        DisplayPreparationCancelled("Display preparation was cancelled"))
                    request.done.set()
                    break
            self._condition.notify_all()

    def close(self, *, wait=True):
        """Retire this project; ``wait=False`` never joins on the GUI thread."""
        with self._condition:
            self._closed = True
            for lane in self._lanes:
                if lane.active is not None:
                    lane.active.cancelled.set()
            self._condition.notify_all()
        current = threading.current_thread()
        if wait and all(lane.thread is not current for lane in self._lanes):
            for lane in self._lanes:
                lane.thread.join()

    shutdown = close

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    # ---- lane threads ----

    def _current_lane(self):
        return self._local.lane

    def _check(self, request):
        if self._closed:
            raise DisplayPreparationClosed("Display preparation service is closed")
        if request.cancelled.is_set():
            raise DisplayPreparationCancelled("Display preparation was cancelled")

    def _phase(self, phase, lane=None):
        lane = lane if lane is not None else self._current_lane()
        with self._condition:
            lane.phase = phase

    def _fail_pending_closed(self):
        for _, _, pending in self._pending:
            pending.error = DisplayPreparationClosed("Display preparation service is closed")
            pending.done.set()
        self._pending.clear()

    def _pick(self, lane):
        """Pop the request this lane should run next, under the condition lock.

        Cancelled requests finish on any lane at once. Otherwise the earliest
        priority request wins, then (on a speculative lane that is not
        paused) the earliest speculative one. While paused only one lane may
        run at a time.
        """
        pending = self._pending
        if not pending:
            return None
        for index, entry in enumerate(pending):
            if entry[2].cancelled.is_set():
                pending.pop(index)
                heapq.heapify(pending)
                return entry[2]
        if self._paused and any(other.active is not None for other in self._lanes):
            return None
        speculative_allowed = not lane.reserve and not self._paused
        if speculative_allowed and not lane.ready and any(
                other is not lane and other.ready and not other.reserve
                and other.active is None and other.phase == "idle" for other in self._lanes):
            # A lane without a child starts one only when every ready
            # speculative lane is busy: an idle ready lane takes this request
            # at once, instead of it waiting for a child to start.
            speculative_allowed = False
        best = None
        for index, entry in enumerate(pending):
            request = entry[2]
            priority = request.is_priority()
            if not priority and not speculative_allowed:
                continue
            key = (not priority, request.number)
            if best is None or key < best[0]:
                best = (key, index)
        if best is None:
            return None
        request = pending.pop(best[1])[2]
        heapq.heapify(pending)
        return request

    def _lane_main(self, lane):
        self._local.lane = lane
        try:
            while True:
                warm = False
                with self._condition:
                    while True:
                        if self._closed:
                            self._fail_pending_closed()
                            return
                        request = self._pick(lane)
                        if request is not None:
                            break
                        if lane.warmup_pending:
                            lane.warmup_pending = False
                            lane.phase = "warming"
                            warm = True
                            break
                        self._condition.wait(LANE_IDLE_WAIT_S)
                    if request is not None:
                        lane.active = request
                        lane.phase = "staging"
                        self._statistics["requests_started"] += 1
                        # A lane without a child deferred to this one; let it
                        # re-read the queue now that this lane is busy.
                        self._condition.notify_all()
                if warm:
                    try:
                        self._start_child(None, lane)
                    except BaseException:
                        # Optional prewarming must not kill the lane. The
                        # status records failure; a real request may restart.
                        pass
                    finally:
                        self._phase("idle", lane)
                    continue
                try:
                    self._check(request)
                    request.value = self._execute(lane, request)
                    self._check(request)
                    with self._condition:
                        self._statistics["requests_completed"] += 1
                        lane.requests_completed += 1
                except BaseException as exc:
                    request.error = exc
                finally:
                    with self._condition:
                        lane.active = None
                        lane.phase = "idle"
                        self._condition.notify_all()
                    request.done.set()
        finally:
            self._stop_child(lane)
            with self._condition:
                self._live_lanes -= 1
                last = self._live_lanes == 0
            if last:
                # close() joins the lanes on the GUI thread: the store's
                # queued cache records are written afterwards, by its
                # persister (see wait_persisted), never waited for here.
                self._store.close(wait=False)

    # ---- child lifecycle ----

    def _start_child(self, request=None, lane=None):
        lane = lane if lane is not None else self._current_lane()
        self._check_startup(request)
        with self._process_lock:
            if lane.process is not None and lane.process.is_alive():
                return
        self._stop_child(lane)
        with self._condition:
            lane.warmup_status, lane.warmup_error = "starting", None
        context = mp.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(target=_child_main, args=(child,),
                                  name=f"SHINARI-display-{lane.index}", daemon=True)
        try:
            process.start()
            child.close()
            with self._process_lock:
                lane.connection = parent
                lane.process = process
            with self._condition:
                lane.child_starts += 1
            self._wait_child_ready(request)
            self._check_startup(request)
            with self._condition:
                lane.ready, lane.warmup_status = True, "ready"
        except BaseException as exc:
            self._stop_child(lane)
            parent.close()
            child.close()
            # start() can fail after creating its OS process but before the
            # handle was installed above. Retain ownership even in that case.
            if process.pid is not None and process is not lane.process:
                if process.is_alive():
                    process.terminate()
                process.join()
            with self._condition:
                lane.warmup_status = ("closed" if self._closed else "idle"
                                      if isinstance(exc, DisplayPreparationCancelled) else "failed")
                lane.warmup_error = (None if self._closed or isinstance(exc, DisplayPreparationCancelled)
                                     else str(exc))
            raise

    def _check_startup(self, request):
        if request is not None:
            self._check(request)
        elif self._closed:
            raise DisplayPreparationClosed("Display preparation service is closed")

    def _wait_child_ready(self, request):
        lane = self._current_lane()
        while True:
            self._check_startup(request)
            if lane.connection.poll(0.02):
                try:
                    response = lane.connection.recv()
                except (EOFError, OSError) as exc:
                    raise DisplayPreparationError("Display preparation child exited during startup") from exc
                if response != {"kind": "ready", "protocol": _PROTOCOL}:
                    raise DisplayPreparationError("Display preparation startup response differs")
                if not lane.process.is_alive():
                    raise DisplayPreparationError("Display preparation child exited during startup")
                return
            if not lane.process.is_alive():
                raise DisplayPreparationError("Display preparation child exited during startup")

    def _stop_child(self, lane=None):
        lane = lane if lane is not None else self._current_lane()
        with self._process_lock:
            process, connection = lane.process, lane.connection
            lane.process = lane.connection = None
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        if connection is not None:
            connection.close()
        with self._condition:
            lane.ready = False
            if self._closed:
                lane.warmup_status = "closed"
            elif lane.warmup_status != "failed":
                lane.warmup_status = "idle"

    def _receive(self, lane, request):
        while True:
            self._check(request)
            if lane.connection.poll(0.02):
                try:
                    response = lane.connection.recv()
                except (EOFError, OSError) as exc:
                    raise DisplayPreparationError("Display preparation child exited") from exc
                if response.get("request_id") != request.number:
                    raise DisplayPreparationError("Display preparation response identity differs")
                if response.get("kind") == "error":
                    error = _ChildReportedError(response["error_type"] + ": " + response["error"])
                    error.child_traceback = response.get("traceback", "")
                    raise error
                return response
            if not lane.process.is_alive():
                raise DisplayPreparationError("Display preparation child exited")

    def _receive_settling(self, lane, request):
        """Wait for this request's next message while the cancelled frame settles.

        Closing the service or discarding the request ends the wait at once
        (the caller then stops the child), so neither ``close()`` nor the
        owner's close preparation waits for a large frame to finish.
        """
        deadline = time.monotonic() + ABANDON_TIMEOUT_S
        while True:
            if self._closed or request.discard:
                raise DisplayPreparationClosed("Display preparation service is closed")
            if lane.connection.poll(0.02):
                response = lane.connection.recv()
                if response.get("request_id") != request.number:
                    raise DisplayPreparationError("Display preparation response identity differs")
                return response
            if not lane.process.is_alive() or time.monotonic() > deadline:
                raise DisplayPreparationError("Display preparation child exited")

    def _settle_child(self, lane, request, state, exc):
        """After a failed request, leave the child idle; return False to stop it.

        A cancelled or parent-side failure lets the child finish the frame it
        is computing and abandon it unpublished, so a settings change does not
        cost every lane a restart. Child death, protocol faults, a closed
        service and a discarded request stop the child.
        """
        if isinstance(exc, _ChildReportedError):
            return True
        if (self._closed or request.discard
                or isinstance(exc, (EOFError, BrokenPipeError, OSError, DisplayPreparationClosed))
                or (isinstance(exc, DisplayPreparationError)
                    and not isinstance(exc, DisplayPreparationCancelled))):
            return False
        if not state["sent"] or state["done"]:
            return True
        with self._process_lock:
            process, connection = lane.process, lane.connection
        if process is None or connection is None or not process.is_alive():
            return False
        self._phase("settling", lane)
        try:
            if not state["planned"]:
                response = self._receive_settling(lane, request)
                if response.get("kind") == "error":
                    return True
                if response.get("kind") != "plan":
                    return False
            if not state["published"]:
                connection.send({"kind": "abandon", "request_id": request.number})
            response = self._receive_settling(lane, request)
            return response.get("kind") in ("done", "error")
        except BaseException:
            return False

    def _code_hash(self):
        with self._series_lock:
            if self._implementation_hash is None:
                digest = hashlib.sha256()
                root = Path(__file__).resolve().parents[1]
                # Every module whose code shapes a prepared value: correction uses
                # the rematch evidence checks, strain conversion lives in dic_engine.
                for name in ("gui/display_preparation.py", "gui/display_cache_store.py",
                             "core/dic_engine.py", "core/correction.py",
                             "core/correlation_rematch.py"):
                    digest.update(name.encode("ascii"))
                    digest.update((root / name).read_bytes())
                self._implementation_hash = digest.hexdigest()
            return self._implementation_hash

    def _series_id(self, request, settings_digest, result_digest):
        key = request.series_key
        try:
            hash(key)
            token = ("value", key)
        except TypeError:
            token = ("identity", id(key))
        token = (token, settings_digest, request.frame_count)
        with self._series_lock:
            record = self._series.get(token)
            if record is None or (request.frame_index in record["frames"]
                                  and record["frames"][request.frame_index] != result_digest):
                record = {"id": uuid.uuid4().hex, "frames": {}, "owner": key}
                self._series[token] = record
            record["frames"][request.frame_index] = result_digest
            return record["id"]

    @staticmethod
    def _assemble(raw, arrays, metadata, cache_key, operation):
        if metadata.get("protocol") != _PROTOCOL:
            raise DisplayPreparationError("Display preparation metadata protocol differs")
        if metadata.get("result_components") != list(_RESULT_COMPONENTS):
            raise DisplayPreparationError("Unknown retained display components")
        if set(metadata["components"]) != set(_component_names(operation)):
            raise DisplayPreparationError("Display component metadata differs")
        changes = {name: _decode(tree, arrays.__getitem__) for name, tree in metadata["changes"].items()}
        result = replace(raw, **changes) if changes else raw
        components = {name: arrays[key] for name, key in metadata["components"].items()}
        for name in _RESULT_COMPONENTS:
            # A view is read-only without changing the scientific array's own
            # write flag. Its base retains the original allocation/mapping,
            # even after the result, service or project-load owner is released.
            view = getattr(result, name).view()
            view.flags.writeable = False
            components[name] = view
        return PreparedResult(result, components, cache_key)

    def _execute(self, lane, request):
        self._phase("staging", lane)
        field_values = {f.name: getattr(request.result, f.name) for f in fields(request.result)}
        with self._store.reserve_scratch(65536):
            result_digest = _result_digest(request.result, field_values)
            settings_digest = _digest({"operation": request.operation, "settings": request.settings,
                                       "protocol": _PROTOCOL, "implementation": self._code_hash()})
        cache_key = _digest((result_digest, settings_digest))
        self._check(request)
        cached = self._store.lookup_frame(result_digest=result_digest, settings_digest=settings_digest)
        if cached is not None:
            arrays, metadata = cached
            try:
                prepared = self._assemble(request.result, arrays, metadata, cache_key,
                                          request.operation)
            except (DisplayPreparationError, KeyError, TypeError, AttributeError):
                # A record of another format under this identity (the protocol
                # and the code are part of it, so normally none exists) is a
                # miss: the frame is computed again and its record replaced.
                del arrays
                self._store.forget_frame(result_digest=result_digest,
                                         settings_digest=settings_digest)
            else:
                with self._condition:
                    self._statistics["cache_hits"] += 1
                return prepared
            cached = None
        series_id = self._series_id(request, settings_digest, result_digest)
        # Reserve a conservative per-frame working estimate before input/output
        # allocation. A budget below this unavoidable working set moves storage
        # to disk; it does not pretend the existing numerical functions use no RAM.
        point_count = int(request.result.exx.size)
        scratch_bytes = max(65536, 16 * _array_bytes(field_values) + point_count * 1024)
        scratch = self._store.reserve_scratch(scratch_bytes)
        staged_arrays, input_aliases = {}, {}
        staged = None
        allocations = None
        state = dict(sent=False, planned=False, published=False, done=False)
        try:
            def stage(value):
                self._check(request)
                identity = id(value)
                if identity not in input_aliases:
                    key = "i" + str(len(staged_arrays))
                    input_aliases[identity] = key
                    staged_arrays[key] = value
                return input_aliases[identity]

            transferred = (_identity_component_input_fields(field_values)
                           if request.operation == "identity" else field_values)
            encoded = {name: _encode(value, stage) for name, value in transferred.items()}
            self._check(request)
            # One segment for all inputs: one allocation here, one mapping in
            # the child, and no per-array disk file once the cache budget is
            # spent.
            staged = self._store.stage_block(staged_arrays)
            staged_arrays.clear()
            self._check(request)
            self._start_child(request, lane)
            self._phase("computing", lane)
            lane.connection.send({"kind": "prepare", "request_id": request.number,
                "operation": request.operation, "settings": request.settings, "fields": encoded,
                "inputs": staged.descriptors})
            state["sent"] = True
            response = self._receive(lane, request)
            if response.get("kind") != "plan":
                raise DisplayPreparationError("Display preparation output plan is missing")
            state["planned"] = True
            self._check(request)
            self._phase("publishing", lane)
            allocations = self._store.allocate_frame(series_id, request.frame_index, request.frame_count,
                response["specs"], result_digest=result_digest, settings_digest=settings_digest)
            self._check(request)
            lane.connection.send({"kind": "publish", "request_id": request.number,
                                  "outputs": {name: item.descriptor for name, item in allocations.items()}})
            state["published"] = True
            done = self._receive(lane, request)
            if done.get("kind") != "done":
                raise DisplayPreparationError("Display preparation did not finish publication")
            state["done"] = True
            self._check(request)
            # Views taken with the commit: the series is in use from the
            # moment it is published, so trimming cannot remove it first.
            arrays = self._store.commit_and_get_frame(series_id, request.frame_index,
                                                      metadata=response["metadata"])
            return self._assemble(request.result, arrays, response["metadata"], cache_key,
                                  request.operation)
        except BaseException as exc:
            # Let only this lane's child settle (or stop it) before releasing
            # its staging mappings. Previously completed outputs and the other
            # lanes' requests are intact.
            if not self._settle_child(lane, request, state, exc):
                self._stop_child(lane)
            if allocations is not None:
                for allocation in allocations.values():
                    allocation.close()
                self._store.abort_frame(series_id, request.frame_index)
            if isinstance(exc, (EOFError, BrokenPipeError, OSError)):
                raise DisplayPreparationError("Display preparation child communication failed") from exc
            raise
        finally:
            if allocations is not None:
                for allocation in allocations.values():
                    allocation.close()
            if staged is not None:
                staged.close()
            scratch.close()
