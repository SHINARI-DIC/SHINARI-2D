"""Select CPU/CUDA backends for zero-mean normalized cross-correlation (ZNCC)."""

from __future__ import annotations

import platform
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np

from .adapter import (
    ShinariZNCCAdapter,
    ShinariZNCCFrame,
    ZNCCIntegrationMode,
    require_image_edge_policy,
)
from .capability import CapabilityReport, probe_cuda
from .contracts import CompactZNCCResult, ZNCCGeometry
from .errors import (
    CUDAUnavailableError,
    UnsupportedWorkloadError,
    ZNCCCapacityError,
    ZNCCExecutionError,
    ZNCCInitializationError,
)
from .fused_backend import (
    FusedZNCCOptions,
    MIN_QUALIFIED_AMBIGUITY_TOLERANCE,
    MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD,
    is_fused_configuration_qualified,
)
from .icgn_reference import (
    ICGNFrameResult,
    ICGNSettings,
    ROW_WIDTH as ICGN_ROW_WIDTH,
    RefineResult,
    ReferencePrecomp,
    STATUS_ACCEPTED_CONVERGED,
    STATUS_ACCEPTED_MAX_ITER,
    STATUS_NAMES,
    candidate_switch_fingerprint,
    grid_shape_from_centers,
    prepare_current,
    prepare_reference,
    refine_batch as reference_refine_batch,
    rows_from_result,
    run_fixed_reference_icgn,
)
from .reference import rounded_centers
from .opencv_policy import integer_candidates


SUBPIXEL_METHODS = ("parabola", "gaussian", "icgn")
_REJECTED_STATUS_NAMES = tuple(
    name
    for code, name in sorted(STATUS_NAMES.items())
    if code not in (STATUS_ACCEPTED_CONVERGED, STATUS_ACCEPTED_MAX_ITER)
)


class ExecutionMode(str, Enum):
    """Backend policy: require CPU, select automatically, or require CUDA."""

    COMPATIBILITY = "compatibility"
    AUTO = "auto"
    ACCELERATED = "accelerated"


class NumericalMode(str, Enum):
    """Choose the CUDA peak-verification policy.

    FAST skips OpenCV peak recalculation. OPENCV_COMPATIBLE enables OpenCV
    recalculation for peaks selected by ambiguity and neighboring correlation
    thresholds. Other CUDA peaks are retained. CPU selection uses the CPU
    implementation.
    """

    FAST = "fast"
    OPENCV_COMPATIBLE = "opencv_compatible"


@dataclass(frozen=True)
class ExecutionDecision:
    """Backend choice and the inputs used to make it.

    ``workload_units`` is a dimensionless size indicator per frame:
    subset_count * response_size**2 * subset_size**2. Selection uses subset
    and frame counts directly. ``fused_qualified`` records the configuration
    allow-list check; ``fused_kernel_cached`` is supplied by the caller.
    """

    requested_mode: str
    numerical_mode: str
    selected_backend: str
    reason_code: str
    workload_units: int
    subset_count: int
    response_size: int
    frame_count: int
    input_dtype: str
    fused_qualified: bool
    fused_kernel_cached: bool
    fused_ambiguity_tolerance: float
    fused_cross_verification_threshold: float

    def to_dict(self) -> dict:
        """Return all decision fields as a dictionary."""
        return asdict(self)


def fused_shared_bytes(geometry: ZNCCGeometry, threads: int = 256) -> int:
    """Return shared-memory bytes per block with OpenCV verification enabled."""
    return int(
        (geometry.patch_size ** 2 + geometry.subset_size ** 2 + threads) * 4
        + threads * 12 + 8
    )


def plan_execution(
    mode: ExecutionMode | str,
    capability: CapabilityReport,
    *,
    numerical_mode: NumericalMode | str = NumericalMode.FAST,
    subset_count: int,
    geometry: ZNCCGeometry,
    fused_available: bool = True,
    input_dtype: object = "unknown",
    frame_count: int = 1,
    fused_threads: int = 256,
    fused_ambiguity_tolerance: float = 5.0e-4,
    fused_cross_verification_threshold: float = 1.0e-3,
    fused_kernel_cached: bool = False,
    conservative_shared_limit: int = 96 * 1024,
) -> ExecutionDecision:
    """Choose a backend from the supplied device and workload information.

    COMPATIBILITY selects CPU. ACCELERATED requires an available CUDA backend
    with supported settings and sufficient reduction shared memory. Large
    patches use the bounded global workspace selected by the CUDA backend.
    AUTO uses
    CUDA only when those checks pass, the caller reports a cached kernel,
    and the job has at least 32 frames and 256 subsets; otherwise it uses CPU.
    It does not probe hardware, allocate GPU memory, or measure runtime speed.
    """
    requested = ExecutionMode(mode)
    numerical = NumericalMode(numerical_mode)
    n = max(0, int(subset_count))
    frames = max(1, int(frame_count))
    work = int(n * geometry.response_size ** 2 * geometry.subset_size ** 2)
    try:
        dtype_name = np.dtype(input_dtype).name
    except Exception:
        dtype_name = "unknown"
    # Check the input dtype and the threads per block. The CUDA constructor
    # selects shared patch storage or the bounded global workspace.
    # User-selected OpenCV verification thresholds apply only in OPENCV_COMPATIBLE mode.
    qualification_ambiguity_tolerance = (
        fused_ambiguity_tolerance
        if numerical is NumericalMode.OPENCV_COMPATIBLE
        else MIN_QUALIFIED_AMBIGUITY_TOLERANCE
    )
    qualification_cross_verification_threshold = (
        fused_cross_verification_threshold
        if numerical is NumericalMode.OPENCV_COMPATIBLE
        else MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD
    )
    fused_qualified = is_fused_configuration_qualified(
        geometry,
        dtype_name,
        fused_threads,
        qualification_ambiguity_tolerance,
        qualification_cross_verification_threshold,
    )
    base = {
        "requested_mode": requested.value,
        "numerical_mode": numerical.value,
        "workload_units": work,
        "subset_count": n,
        "response_size": geometry.response_size,
        "frame_count": frames,
        "input_dtype": dtype_name,
        "fused_qualified": fused_qualified,
        "fused_kernel_cached": bool(fused_kernel_cached),
        "fused_ambiguity_tolerance": float(fused_ambiguity_tolerance),
        "fused_cross_verification_threshold": float(
            fused_cross_verification_threshold
        ),
    }
    if requested is ExecutionMode.COMPATIBILITY:
        return ExecutionDecision(
            selected_backend="cpu", reason_code="compatibility_forced", **base
        )
    if not capability.available:
        if requested is ExecutionMode.ACCELERATED:
            raise CUDAUnavailableError(
                f"{capability.reason_code}: {capability.detail}"
            )
        return ExecutionDecision(
            selected_backend="cpu",
            reason_code=f"cuda_unavailable:{capability.reason_code}",
            **base,
        )

    # The global-patch path keeps only the reduction arrays and two flags in
    # shared memory. Retain a guard for that fixed minimum; geometry itself
    # is no longer a shared-memory eligibility constraint. Initialization
    # checks actual device limits and performs a real launch before use.
    reduction_bytes = int(fused_threads) * 16 + 8
    fused_fits = min(fused_shared_bytes(geometry, fused_threads),
                     reduction_bytes) <= conservative_shared_limit
    if requested is ExecutionMode.ACCELERATED:
        if not fused_available:
            raise CUDAUnavailableError("CuPy fused CUDA backend is unavailable")
        if not fused_fits:
            raise ZNCCCapacityError(
                "CuPy fused CUDA reduction exceeds the shared-memory limit"
            )
        if not fused_qualified:
            raise UnsupportedWorkloadError(
                "The input dtype, geometry, or kernel settings are outside the "
                "supported CuPy fused configurations"
            )
        return ExecutionDecision(
            selected_backend="cuda-fused", reason_code="accelerated_forced", **base
        )

    # Auto uses fixed subset and frame counts after the configuration checks.
    if (
        fused_available
        and fused_fits
        and fused_qualified
        and fused_kernel_cached
        and frames >= 32
        and n >= 256
    ):
        return ExecutionDecision(
            selected_backend="cuda-fused",
            reason_code="auto_qualified_cached_long_run",
            **base,
        )
    if n >= 256:
        return ExecutionDecision(
            selected_backend="cpu", reason_code="auto_cpu_workload_policy", **base
        )
    return ExecutionDecision(
        selected_backend="cpu", reason_code="auto_tiny_workload", **base
    )


class NumpyICGNSession:
    """NumPy IC-GN session with the interface of ``icgn_backend.FixedReferenceICGNSession``.

    The arithmetic is ``icgn_reference`` (``prepare_reference``,
    ``prepare_current``, ``refine_batch``); ``sampling_backend`` is passed to
    both sampling functions.  Used only by CPU-selected sessions and tests;
    a CUDA-selected ``AdaptiveZNCCSession`` refuses it.  The invariants
    follow ``settings.shape`` (affine or quadratic).
    """

    algorithm = "numpy-reference-affine-icgn-fp64"
    actual_device = "cpu"

    def __init__(
        self,
        reference: np.ndarray,
        center_x: np.ndarray,
        center_y: np.ndarray,
        subset_size: int,
        settings: ICGNSettings,
        *,
        sampling_backend: str = "auto",
    ) -> None:
        if not isinstance(settings, ICGNSettings):
            raise TypeError("settings must be ICGNSettings")
        ref = np.asarray(reference)
        if ref.ndim != 2 or ref.size == 0:
            raise ValueError("reference must be a non-empty 2D image")
        if not np.all(np.isfinite(np.asarray(ref, dtype=np.float64))):
            raise ValueError("reference must contain only finite values")
        if sampling_backend not in ("auto", "emulation", "opencv"):
            raise ValueError("sampling_backend must be auto, emulation or opencv")
        self.settings = settings
        self.subset_size = int(subset_size)
        self.image_shape = tuple(int(v) for v in ref.shape)
        self.sampling_backend = sampling_backend
        if settings.shape == "quadratic":
            self.algorithm = "numpy-reference-quadratic-icgn-fp64"
        self.precomp: ReferencePrecomp = prepare_reference(
            ref, center_x, center_y, self.subset_size, shape=settings.shape
        )
        self.last_kernel_ms = 0.0
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("IC-GN session is closed")

    def prepare_frame(self, current: np.ndarray) -> np.ndarray:
        """Return the sampling input of one frame and reset ``last_kernel_ms``."""
        self._require_open()
        image = np.asarray(current)
        if image.shape != self.image_shape:
            raise ValueError("current must match the reference shape")
        self.last_kernel_ms = 0.0
        return prepare_current(
            image, self.settings.interpolation, backend=self.sampling_backend
        )

    def refine_batch(
        self,
        prepared: Any,
        image_shape: tuple[int, int],
        settings: ICGNSettings,
        precomp: ReferencePrecomp,
        rows: np.ndarray,
        origin_x: np.ndarray,
        origin_y: np.ndarray,
        initial_p: np.ndarray,
        seed_valid: np.ndarray,
        *,
        backend: str = "auto",
    ) -> RefineResult:
        """Run ``icgn_reference.refine_batch`` with the session's sampling backend.

        ``backend`` is accepted for interface compatibility and ignored.
        ``last_kernel_ms`` accumulates the wall time of the calls.
        """
        self._require_open()
        if tuple(int(v) for v in image_shape) != self.image_shape:
            raise ValueError("image_shape does not match the session")
        if settings != self.settings:
            raise ValueError("settings changed after session creation")
        if precomp is not self.precomp:
            raise ValueError("precomp does not belong to this session")
        started = time.perf_counter()
        result = reference_refine_batch(
            prepared, image_shape, settings, precomp, rows,
            origin_x, origin_y, initial_p, seed_valid,
            backend=self.sampling_backend,
        )
        self.last_kernel_ms += (time.perf_counter() - started) * 1000.0
        return result

    def close(self) -> None:
        self._closed = True


@dataclass(frozen=True)
class ShinariICGNFrame:
    """One IC-GN frame: ``rows`` is the read-only ``(N, 12)`` float64 matrix.

    Columns follow ``icgn_reference.ROW_COLUMNS``; ``compact`` is the integer
    ZNCC result that seeded the solver and ``result`` the per-subset outcome.
    ``kernel_ms`` is the IC-GN refinement time reported by the session.
    """

    rows: np.ndarray
    compact: CompactZNCCResult
    result: ICGNFrameResult
    kernel_ms: float

    def __post_init__(self) -> None:
        rows = np.array(self.rows, dtype=np.float64, copy=True, order="C")
        n = int(np.asarray(self.compact.valid).size)
        if rows.shape != (n, ICGN_ROW_WIDTH):
            raise ValueError("IC-GN rows must have shape (N, 12)")
        rows.flags.writeable = False
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "kernel_ms", float(self.kernel_ms))

    @property
    def accepted(self) -> np.ndarray:
        return self.result.accepted

    @property
    def accepted_count(self) -> int:
        return int(np.count_nonzero(self.result.accepted))


def _resolve_icgn_grid_shape(
    centers: np.ndarray,
    grid_shape: tuple[int, int] | None,
    settings: ICGNSettings,
) -> tuple[int, int] | None:
    n = len(np.asarray(centers))
    if grid_shape is None:
        if not settings.seed_retry:
            return None
        return grid_shape_from_centers(np.asarray(centers, dtype=np.float64))
    values = tuple(grid_shape)
    if len(values) != 2 or any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1
        for v in values
    ):
        raise ValueError("icgn_grid_shape must be two positive integers")
    rows, cols = (int(v) for v in values)
    if rows * cols != n:
        raise ValueError("icgn_grid_shape does not match the number of centres")
    return rows, cols


class AdaptiveZNCCSession:
    """Select a backend at initialization and use it for the session.

    Auto can retry on CPU for CUDA availability, capacity, unsupported workload,
    or initialization errors raised while creating the backend. After frame
    processing starts, failures are recorded and re-raised. A failed CUDA
    session rejects further frames. To retry on CPU, callers must create a
    new session and process the complete job.
    numerical_mode overrides fused_options.verify_ambiguous_with_opencv.

    ``subpixel_method="icgn"`` adds a fixed-reference IC-GN session
    (``icgn_settings``, default ``ICGNSettings()``; ``icgn_grid_shape``
    ``(rows, cols)`` of the row-major centre grid, inferred when omitted and
    the neighbour retry is enabled).  A CPU-selected session refines with
    ``NumpyICGNSession``; a CUDA-selected one only with
    ``icgn_backend.FixedReferenceICGNSession`` and never with NumPy.
    Such a session processes ``subpixel_method="icgn"`` frames only and
    returns ``ShinariICGNFrame``; other sessions accept parabola/gaussian.
    """

    def __init__(
        self,
        reference: np.ndarray,
        centers: np.ndarray,
        *,
        subset_size: int,
        search_range: int,
        integration_mode: ZNCCIntegrationMode,
        execution_mode: ExecutionMode | str = ExecutionMode.COMPATIBILITY,
        numerical_mode: NumericalMode | str = NumericalMode.FAST,
        cpu_workers: int = 0,
        fused_options: FusedZNCCOptions | None = None,
        capability: CapabilityReport | None = None,
        frame_count: int = 1,
        fused_kernel_cached: bool = False,
        subpixel_method: str = "parabola",
        icgn_settings: ICGNSettings | None = None,
        icgn_grid_shape: tuple[int, int] | None = None,
        image_edge_policy: str = "one_sided",
    ) -> None:
        integration_mode.require_supported()
        geometry = ZNCCGeometry(subset_size, search_range)
        self.geometry = geometry
        self.image_edge_policy = require_image_edge_policy(image_edge_policy)
        if subpixel_method not in SUBPIXEL_METHODS:
            raise ValueError("subpixel_method must be parabola, gaussian or icgn")
        self.subpixel_method = str(subpixel_method)
        self.icgn_session: Any = None
        if self.subpixel_method == "icgn":
            settings = icgn_settings if icgn_settings is not None else ICGNSettings()
            if not isinstance(settings, ICGNSettings):
                raise TypeError("icgn_settings must be ICGNSettings")
            self.icgn_settings: ICGNSettings | None = settings
            self.icgn_grid_shape = _resolve_icgn_grid_shape(
                centers, icgn_grid_shape, settings
            )
        else:
            if icgn_settings is not None or icgn_grid_shape is not None:
                raise ValueError(
                    "icgn_settings and icgn_grid_shape require subpixel_method='icgn'"
                )
            self.icgn_settings = None
            self.icgn_grid_shape = None
        requested = ExecutionMode(execution_mode)
        self.numerical_mode = NumericalMode(numerical_mode)
        selected_fused_options = fused_options or FusedZNCCOptions()
        if capability is not None:
            if (capability.available and requested is not ExecutionMode.COMPATIBILITY
                    and capability.device_index != selected_fused_options.device_index):
                raise ValueError("capability device must match fused_options.device_index")
            self.capability = capability
        elif requested is ExecutionMode.COMPATIBILITY:
            # Compatibility mode does not initialize CuPy or a CUDA driver.
            self.capability = CapabilityReport(
                available=False,
                reason_code="probe_skipped",
                detail="Compatibility mode does not probe CUDA",
                python=platform.python_version(),
                platform=platform.platform(),
            )
        else:
            self.capability = probe_cuda(selected_fused_options.device_index)
        self.decision = plan_execution(
            requested,
            self.capability,
            numerical_mode=self.numerical_mode,
            subset_count=len(np.asarray(centers)),
            geometry=geometry,
            input_dtype=np.asarray(reference).dtype,
            frame_count=frame_count,
            fused_threads=selected_fused_options.threads_per_block,
            fused_ambiguity_tolerance=(
                selected_fused_options.ambiguity_tolerance
            ),
            fused_cross_verification_threshold=(
                selected_fused_options.cross_verification_threshold
            ),
            fused_kernel_cached=fused_kernel_cached,
        )
        self.preflight_fallback_reason = ""
        try:
            self.adapter, self.icgn_session = self._make_backends(
                reference, centers, integration_mode, cpu_workers,
                fused_options,
            )
        except (
            CUDAUnavailableError,
            UnsupportedWorkloadError,
            ZNCCCapacityError,
            ZNCCInitializationError,
        ) as exc:
            if (
                requested is not ExecutionMode.AUTO
                or not self.decision.selected_backend.startswith("cuda-")
            ):
                raise
            self.preflight_fallback_reason = (
                f"{self.decision.selected_backend}: {type(exc).__name__}: {exc}"
            )
            self.decision = replace(
                self.decision,
                selected_backend="cpu",
                reason_code="auto_gpu_preflight_rejected",
            )
            self.adapter, self.icgn_session = self._make_backends(
                reference, centers, integration_mode, cpu_workers, fused_options,
            )
        self._failed = False
        self.attempt_id = uuid.uuid4().hex
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.status = "ready"
        self.processed_frames = 0
        self.failure_reason = ""
        self.last_actual_device = ""
        self.last_algorithm = ""
        self.last_cpu_verified_subsets = 0
        self.last_kernel_ms = 0.0
        self.last_ambiguity_tolerance = 0.0
        self.last_cross_verification_threshold = 0.0
        self.last_subpixel_method = ""
        self.last_icgn_accepted_count = 0
        self.last_icgn_rejected_counts = {name: 0 for name in _REJECTED_STATUS_NAMES}
        self.last_icgn_retry_rounds = 0
        self.last_icgn_rescued = 0
        self.last_icgn_kernel_ms = 0.0
        self.last_icgn_candidate_triggered = 0
        self.last_icgn_candidate_switched = 0
        self.last_icgn_candidate_fingerprint = candidate_switch_fingerprint(
            np.zeros(len(self.adapter.centers), dtype=np.int8)
        )

    def _make_backends(
        self,
        reference,
        centers,
        integration_mode,
        cpu_workers,
        fused_options,
    ) -> tuple[ShinariZNCCAdapter, Any]:
        if self.icgn_settings is not None and self.icgn_settings.candidate_switch:
            # The engine's conditioned float32 image is the candidate-search source.
            self.candidate_reference = np.array(reference, copy=True, order="C")
            self.candidate_reference.flags.writeable = False
        adapter = self._make_adapter(
            reference, centers, integration_mode, cpu_workers, fused_options,
        )
        if self.subpixel_method != "icgn":
            return adapter, None
        try:
            icgn_session = self._make_icgn_session(
                reference, adapter.centers, fused_options
            )
        except BaseException:
            try:
                adapter.close()
            except Exception:
                pass
            raise
        return adapter, icgn_session

    def _make_icgn_session(self, reference, centers, fused_options) -> Any:
        settings = self.icgn_settings
        if settings is None:
            raise ZNCCInitializationError("IC-GN settings are missing")
        center_x, center_y = rounded_centers(centers)
        if self.decision.selected_backend == "cpu":
            return NumpyICGNSession(
                reference, center_x, center_y, self.geometry.subset_size, settings
            )
        # A CUDA-selected session refines on CUDA or not at all.
        try:
            from .icgn_backend import FixedReferenceICGNSession
        except Exception as exc:
            raise CUDAUnavailableError(
                f"CUDA IC-GN backend is unavailable: {type(exc).__name__}: {exc}"
            ) from exc
        options = fused_options or FusedZNCCOptions()
        try:
            session = FixedReferenceICGNSession(
                reference, center_x, center_y, self.geometry.subset_size, settings,
                device_index=options.device_index,
            )
        except NotImplementedError as exc:
            raise UnsupportedWorkloadError(
                f"CUDA IC-GN does not support this configuration: {exc}"
            ) from exc
        return session

    def _icgn_actual_device(self) -> str:
        session = self.icgn_session
        if session is None:
            return ""
        if isinstance(session, NumpyICGNSession):
            return NumpyICGNSession.actual_device
        return f"cuda:{int(getattr(session, 'device_index', -1))}"

    def _make_adapter(
        self,
        reference,
        centers,
        integration_mode,
        cpu_workers,
        fused_options,
    ) -> ShinariZNCCAdapter:
        selected = self.decision.selected_backend
        if selected == "cpu":
            return ShinariZNCCAdapter(
                reference, centers,
                subset_size=self.geometry.subset_size,
                search_range=self.geometry.search_range,
                mode=integration_mode,
                backend="cpu",
                cpu_workers=cpu_workers,
                track_outside_max=bool(self.icgn_settings and self.icgn_settings.candidate_switch),
                image_edge_policy=self.image_edge_policy,
            )
        selected_options = fused_options or FusedZNCCOptions()
        verify_with_opencv = (
            self.numerical_mode is NumericalMode.OPENCV_COMPATIBLE
        )
        selected_options = replace(
            selected_options,
            verify_ambiguous_with_opencv=verify_with_opencv,
            track_outside_max=bool(self.icgn_settings and self.icgn_settings.candidate_switch),
        )
        if verify_with_opencv and (
            selected_options.ambiguity_tolerance
            < MIN_QUALIFIED_AMBIGUITY_TOLERANCE
            or selected_options.cross_verification_threshold
            < MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD
        ):
            raise UnsupportedWorkloadError(
                "OpenCV verification thresholds are below the supported "
                "minimum; use the default thresholds or run the complete job on CPU"
            )
        return ShinariZNCCAdapter(
            reference, centers,
            subset_size=self.geometry.subset_size,
            search_range=self.geometry.search_range,
            mode=integration_mode,
            backend="cuda",
            cuda_engine="fused",
            fused_options=selected_options,
            image_edge_policy=self.image_edge_policy,
        )

    def process_frame(
        self, current: np.ndarray, *, subpixel_method: str = "parabola"
    ) -> ShinariZNCCFrame | ShinariICGNFrame:
        """Process one frame and record its metadata or the reason for failure.

        Returns ``ShinariICGNFrame`` for ``subpixel_method="icgn"`` (IC-GN
        sessions only), otherwise ``ShinariZNCCFrame``.
        """
        if self._failed:
            raise ZNCCExecutionError(
                "This CUDA session cannot continue after a processing failure; "
                "discard its results and restart the complete job on CPU"
            )
        if self.subpixel_method == "icgn":
            if subpixel_method != "icgn":
                raise ValueError("an IC-GN session processes subpixel_method='icgn' only")
        elif subpixel_method == "icgn":
            raise ValueError("subpixel_method='icgn' requires a session created for IC-GN")
        try:
            if subpixel_method == "icgn":
                frame = self._process_icgn_frame(current)
            else:
                frame = self.adapter.process_frame(
                    current, subpixel_method=subpixel_method
                )
        except Exception as exc:
            self.status = "failed"
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            if self.decision.selected_backend.startswith("cuda-"):
                self._failed = True
            raise
        self.processed_frames += 1
        self.status = "running"
        self.failure_reason = ""
        self.last_actual_device = frame.compact.actual_device
        self.last_algorithm = frame.compact.algorithm
        self.last_cpu_verified_subsets = frame.compact.cpu_verified_subsets
        # CUDA event time of the matching kernel, or the CPU matching loop.
        self.last_kernel_ms = float(frame.compact.kernel_ms)
        self.last_ambiguity_tolerance = frame.compact.ambiguity_tolerance
        self.last_cross_verification_threshold = (
            frame.compact.cross_verification_threshold
        )
        self.last_subpixel_method = str(subpixel_method)
        if isinstance(frame, ShinariICGNFrame):
            status = np.asarray(frame.result.status)
            self.last_icgn_accepted_count = frame.accepted_count
            self.last_icgn_rejected_counts = {
                name: int(np.count_nonzero(status == code))
                for code, name in sorted(STATUS_NAMES.items())
                if name in _REJECTED_STATUS_NAMES
            }
            self.last_icgn_retry_rounds = int(frame.result.retry_rounds)
            self.last_icgn_rescued = int(frame.result.rescued)
            self.last_icgn_kernel_ms = float(frame.kernel_ms)
            self.last_icgn_candidate_triggered = int(frame.result.candidate_triggered)
            self.last_icgn_candidate_switched = int(frame.result.candidate_switched)
            self.last_icgn_candidate_fingerprint = candidate_switch_fingerprint(frame.result.candidate_state)
        return frame

    def _process_icgn_frame(self, current: np.ndarray) -> ShinariICGNFrame:
        """Integer ZNCC search, then IC-GN first pass and neighbour retry."""
        session = self.icgn_session
        settings = self.icgn_settings
        if session is None or settings is None:
            raise ZNCCExecutionError("IC-GN session is not initialized")
        if self.decision.selected_backend.startswith("cuda-") and isinstance(
            session, NumpyICGNSession
        ):
            raise ZNCCExecutionError(
                "a CUDA session must not compute IC-GN with the NumPy reference"
            )
        image = np.asarray(current)
        compact = self.adapter.matcher.match(image)
        prepared = session.prepare_frame(image)
        precomp = session.precomp
        candidate_fn = None
        if settings.candidate_switch:
            candidate_fn = lambda rows: integer_candidates(
                self.candidate_reference, image, self.adapter.centers, self.geometry,
                rows, compact.peak_x, compact.peak_y, compact.response_bounds,
                limit=settings.candidate_limit, exclusion_radius=settings.candidate_exclusion_radius,
            )
        result = run_fixed_reference_icgn(
            compact, self.geometry, self.adapter.centers, precomp, prepared,
            image.shape, settings, refine=session.refine_batch,
            grid_shape=self.icgn_grid_shape, candidate_fn=candidate_fn,
        )
        rows = rows_from_result(
            result, self.adapter.centers, precomp.center_x, precomp.center_y
        )
        return ShinariICGNFrame(
            rows=rows, compact=compact, result=result,
            kernel_ms=float(session.last_kernel_ms),
        )

    def _icgn_record(self) -> dict | None:
        settings = self.icgn_settings
        if self.subpixel_method != "icgn" or settings is None:
            return None
        session = self.icgn_session
        return {
            "interpolation": settings.interpolation,
            # Shape function of the refinement (the provider checks it).
            "shape": settings.shape,
            "accepted_count": self.last_icgn_accepted_count,
            "rejected_counts": dict(self.last_icgn_rejected_counts),
            "retry_rounds": self.last_icgn_retry_rounds,
            "rescued": self.last_icgn_rescued,
            "candidate_switch": bool(settings.candidate_switch),
            "candidate_triggered": self.last_icgn_candidate_triggered,
            "candidate_switched": self.last_icgn_candidate_switched,
            "candidate_switch_fingerprint": dict(self.last_icgn_candidate_fingerprint),
            "kernel_ms": self.last_icgn_kernel_ms,
            # B-spline coefficient prefilter time of the last frame (CUDA
            # session, bspline3 and bspline5); 0.0 when the session has none.
            "prefilter_ms": float(getattr(session, "last_prefilter_ms", 0.0) or 0.0),
            "algorithm": str(getattr(session, "algorithm", "")),
            "actual_device": self._icgn_actual_device(),
            "settings": {
                "interpolation": settings.interpolation,
                "shape": settings.shape,
                "max_iter": int(settings.max_iter),
                "conv_tol": float(settings.conv_tol),
                "reject_zncc": float(settings.reject_zncc),
                "seed_retry": bool(settings.seed_retry),
                "seed_retry_max_dev": float(settings.seed_retry_max_dev),
                "seed_retry_max_rounds": int(settings.seed_retry_max_rounds),
                "grid_shape": (
                    list(self.icgn_grid_shape)
                    if self.icgn_grid_shape is not None
                    else None
                ),
            },
        }

    def execution_record(self) -> dict:
        """Return selection, status, and metadata from the latest successful frame.

        ``session_failed`` marks a CUDA session that rejects further frames.
        ``processed_frames`` counts successful calls; ``last_*`` fields retain
        their defaults until the first successful frame.  ``icgn`` is None
        unless the session was created for IC-GN; its counters describe the
        latest IC-GN frame.
        """
        return {
            **self.decision.to_dict(),
            "capability": asdict(self.capability),
            "preflight_fallback_reason": self.preflight_fallback_reason,
            "selected_engine": self.adapter.selected_engine,
            "session_failed": self._failed,
            "attempt_id": self.attempt_id,
            "created_at": self.created_at,
            "status": self.status,
            "processed_frames": self.processed_frames,
            "failure_reason": self.failure_reason,
            "last_actual_device": self.last_actual_device,
            "last_algorithm": self.last_algorithm,
            "last_cpu_verified_subsets": self.last_cpu_verified_subsets,
            "last_kernel_ms": self.last_kernel_ms,
            "nonfinite_preprocessing": dict(getattr(self.adapter.matcher,
                "last_nonfinite_preprocessing", {})),
            "last_ambiguity_tolerance": self.last_ambiguity_tolerance,
            "last_cross_verification_threshold": (
                self.last_cross_verification_threshold
            ),
            "subpixel_method": self.subpixel_method,
            "last_subpixel_method": self.last_subpixel_method,
            "image_edge_policy": self.image_edge_policy,
            "icgn": self._icgn_record(),
        }

    def close(self) -> None:
        """Release backend resources and preserve an existing failure status."""
        try:
            self.adapter.close()
        finally:
            if self.icgn_session is not None:
                self.icgn_session.close()
        if self.status != "failed":
            self.status = "closed"

    def __enter__(self) -> "AdaptiveZNCCSession":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
