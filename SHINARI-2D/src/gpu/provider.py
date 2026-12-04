"""Connect the DIC engine to a separate CUDA ZNCC worker process.

The main process builds images, the region of interest, and the subset grid;
it also preprocesses images, computes strain, and constructs DICResult.
The worker performs zero-mean normalized cross-correlation (ZNCC) matching
and subpixel refinement by the parabola, Gaussian, or IC-GN method.

Each result is (index, u, v, center_x, center_y, correlation), in subset-index
order. Displacements and refined centre coordinates are in pixels, with x
rightward and y downward. The DIC engine uses these centres to form the
displacement field. ``match_rows`` returns the complete result as one
``(N, 6)`` float64 array, which the engine stores without per-point Python
work; ``match`` iterates the same array as tuples.

The stateless fixed-reference path returns these six- or twelve-column rows.
Reference updates, GMC, the fixed-reference carry-over, and fixed IC-GN with
parabolic fallback (without progressive reduction) use a separate
stateful path: the CPU supplies point IDs, template generations and tracking
state, and acknowledges each completed update before the next match.
Names containing 'qualified' refer to its configuration and runtime checks;
they do not imply a general guarantee of measurement accuracy. A failed
worker call raises an exception; sequence retry policy belongs to the caller.

With ``subpixel_method="icgn"`` (qualified settings only, see
``_require_supported``) the worker runs fixed-reference IC-GN with the shape
function ``icgn_shape`` (affine or quadratic) and
``match_rows`` returns an ``(N, 12)`` float64 array with the columns
``ICGN_ROW_COLUMNS``: every row keeps its index; accepted rows (status 0 or
1) are finite in columns 1..9 and carry the four displacement gradients at
the subset centre; rejected
rows are NaN there and keep their integer status code and iteration count.
A quadratic stateful session's rows have 20 columns: columns 14-19 hold the
accepted warp's six second derivatives (zero for a peak fit, NaN without a
solution).
Progressive subset reduction combined with the carry-over (no reference
update, no GMC) runs each point's chain in the worker:
``match_progressive_carryover`` returns the carry-over rows, whose kinds 5
and 6 mark chain results, and each point's chain record.
IC-GN is refused for any interpolation whose SciPy sampling in this process differs from the GPU reproduction (``sampling_probe``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from src.i18n import tr

from src.core.dic_engine import (
    DICEngine, DICParameters, ICGN_CANDIDATE_TRIGGER_DELTA,
    ICGN_CANDIDATE_MIN_ZNCC, ICGN_CANDIDATE_MIN_GAIN,
    ICGN_CANDIDATE_LIMIT, ICGN_CANDIDATE_EXCLUSION_RADIUS,
)
from src.core.progressive_dic import progressive_subset_config_from_params
from src.core.gpu_execution import GPUSequenceDataError

from . import sampling_probe
from .device_lock import GPUDeviceBusyError, GPUDeviceLease
from .worker_client import (
    DEFAULT_INITIALIZATION_TIMEOUT_S,
    GPUWorkerExecutionError,
    GPUWorkerProtocolError,
    GPUWorkerRuntimeMismatchError,
    ICGN_ROW_COLUMNS,
    ICGN_ROW_WIDTH,
    ICGN_STATUS_MAX,
    ShinariGPUWorkerClient,
)


# Supported IC-GN settings (subpixel_method="icgn").
QUALIFIED_ICGN_INTERPOLATIONS = ("bspline3", "bspline5")
QUALIFIED_ICGN_SHAPES = ("affine", "quadratic")
PRODUCT_IMAGE_EDGE_POLICY = "one_sided"
# Columns of a stateful row and, for the quadratic shape, its second derivatives.
_STATEFUL_ROW_WIDTH = 14
_STATEFUL_SECOND_ORDER = slice(14, 20)


class Shinari2DIntegrationError(RuntimeError):
    """A GPU result or session did not meet the provider's interface checks."""


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    converted = int(value)
    if converted < 1:
        raise ValueError(f"{name} must be a positive integer")
    return converted


def _progressive_enabled(params: DICParameters) -> bool:
    return bool(progressive_subset_config_from_params(params).enabled)


def _stateful_enabled(params: DICParameters) -> bool:
    return bool(params.update_reference or params.adaptive_reference or params.global_motion_comp
                or getattr(params, "fixed_reference_carryover", False)
                or (params.subpixel_method == "icgn" and params.icgn_fallback == "parabola"
                    and not _progressive_enabled(params)))


def _carryover_only(params: DICParameters) -> bool:
    """The carry-over without a reference update and without GMC."""
    return bool(getattr(params, "fixed_reference_carryover", False)
                and not (params.update_reference or params.adaptive_reference
                         or params.global_motion_comp))


def _progressive_carryover_enabled(params: DICParameters) -> bool:
    """Progressive reduction combined with the carry-over (the worker's combined session)."""
    return _carryover_only(params) and _progressive_enabled(params)


def _require_supported(
    params: DICParameters,
    *,
    numerical_mode: str = "fast",
    fused_threads: int = 512,
) -> None:
    """Reject settings outside this provider's supported configuration set."""
    failures: list[str] = []
    icgn = params.subpixel_method == "icgn"
    if params.method != "TplMatch":
        failures.append("method must be TplMatch")
    if icgn:
        icgn_failures = _icgn_failures(params)
        failures.extend(icgn_failures)
        if not icgn_failures:
            failures.extend(_icgn_sampling_failures(str(params.icgn_interp)))
    elif params.subpixel_method not in ("parabola", "gaussian"):
        failures.append("subpixel_method must be parabola or gaussian")
    try:
        config = progressive_subset_config_from_params(params)
        if config.enabled:
            # The carry-over keeps the reference fixed: its combined session
            # runs the chain (match_progressive_carryover).
            if _stateful_enabled(params) and not _carryover_only(params):
                failures.append("progressive subset requires fixed reference without GMC")
            config.subset_sequence(int(params.subset_size))
            if icgn and str(params.strain_source) != "grid":
                failures.append("progressive IC-GN requires grid strain")
    except Exception as exc:
        failures.append(f"progressive subset configuration is invalid: {exc}")
    if numerical_mode != "fast":
        failures.append("numerical_mode must be fast")
    if int(fused_threads) != 512:
        failures.append("fused_threads must be 512")
    if failures:
        raise ValueError(
            "unsupported SHINARI-2D qualified GPU workload: "
            + "; ".join(failures)
        )


def _icgn_failures(params: DICParameters) -> list[str]:
    """Return the reasons the IC-GN settings are outside the qualified set."""
    failures: list[str] = []
    if getattr(params, "icgn_interp", None) not in QUALIFIED_ICGN_INTERPOLATIONS:
        failures.append("icgn_interp must be bspline3 or bspline5")
    if getattr(params, "icgn_shape", "affine") not in QUALIFIED_ICGN_SHAPES:
        failures.append("icgn_shape must be affine or quadratic")
    if getattr(params, "icgn_fallback", None) not in ("nan", "parabola"):
        failures.append("icgn_fallback is unsupported for this route")
    max_iter = getattr(params, "icgn_max_iter", None)
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or not 1 <= int(max_iter) <= 1000
    ):
        failures.append("icgn_max_iter must be an integer within [1, 1000]")
    tol = _float_or_nan(getattr(params, "icgn_conv_tol", None))
    if not np.isfinite(tol) or tol <= 0.0:
        failures.append("icgn_conv_tol must be finite and positive")
    zncc = _float_or_nan(getattr(params, "icgn_reject_zncc", None))
    if not np.isfinite(zncc) or not -1.0 <= zncc <= 1.0:
        failures.append("icgn_reject_zncc must be finite and within [-1, 1]")
    if not isinstance(getattr(params, "icgn_seed_retry", None), (bool, np.bool_)):
        failures.append("icgn_seed_retry must be a boolean")
    max_dev = _float_or_nan(getattr(params, "icgn_seed_retry_max_dev", None))
    if not np.isfinite(max_dev) or max_dev < 0.0:
        failures.append("icgn_seed_retry_max_dev must be finite and non-negative")
    return failures


def _icgn_sampling_failures(interpolation: str) -> list[str]:
    """Return a failure unless this process's SciPy sampler equals the GPU one."""
    try:
        truth = sampling_probe.probe_sampling_truth()
        if truth.supports(interpolation):
            return []
        summary = truth.summary()
    except Exception as exc:
        summary = f"probe failed: {type(exc).__name__}: {exc}"
    return [
        f"this machine's SciPy {interpolation} sampling does not match "
        f"the GPU reproduction ({summary})"
    ]




def _float_or_nan(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def _parameter_signature(params: DICParameters) -> tuple[Any, ...]:
    signature: tuple[Any, ...] = (
        params.method,
        int(params.subset_size),
        int(params.search_range),
        params.subpixel_method,
        bool(params.update_reference),
        bool(params.global_motion_comp),
        bool(params.adaptive_reference),
        bool(getattr(params, "fixed_reference_carryover", False)),
        float(params.adaptive_update_threshold),
        float(params.adaptive_min_correlation),
        int(params.adaptive_max_fail),
        getattr(params, "strain_source", "grid"),
        tuple(sorted((key, tuple(value) if isinstance(value, list) else value)
            for key, value in progressive_subset_config_from_params(params).to_extra_value().items())),
    )
    if params.subpixel_method == "icgn":
        signature += (
            params.icgn_interp,
            params.icgn_fallback,
            params.icgn_max_iter,
            params.icgn_conv_tol,
            params.icgn_reject_zncc,
            bool(params.icgn_seed_retry),
            params.icgn_seed_retry_max_dev,
            _icgn_shape(params),
        )
    return signature


def _icgn_shape(params: DICParameters) -> str:
    """The IC-GN shape function of ``params`` ("affine" before it existed)."""
    return str(getattr(params, "icgn_shape", "affine"))


def _stateful_row_width(params: DICParameters) -> int:
    """Width of a stateful row: 20 for a quadratic IC-GN session, otherwise 14."""
    if params.subpixel_method == "icgn" and _icgn_shape(params) == "quadratic":
        return _STATEFUL_SECOND_ORDER.stop
    return _STATEFUL_ROW_WIDTH


def _icgn_worker_settings(
    params: DICParameters, subset_centers: np.ndarray
) -> dict[str, Any]:
    """Return the worker ``icgn`` init object; the grid is inferred from the centres."""
    from src.gpu_worker.shinari_gpu_zncc.icgn_reference import grid_shape_from_centers

    grid_rows, grid_cols = grid_shape_from_centers(
        np.asarray(subset_centers, dtype=np.float64)
    )
    return {
        "interpolation": str(params.icgn_interp),
        "max_iter": int(params.icgn_max_iter),
        "conv_tol": float(params.icgn_conv_tol),
        "reject_zncc": float(params.icgn_reject_zncc),
        "seed_retry": bool(params.icgn_seed_retry) and not _progressive_enabled(params) and not _stateful_enabled(params),
        "seed_retry_max_dev": float(params.icgn_seed_retry_max_dev),
        "candidate_switch": (str(params.icgn_interp) == "bspline5")
            and bool(params.icgn_seed_retry) and not _progressive_enabled(params) and not _stateful_enabled(params),
        "candidate_trigger_delta": ICGN_CANDIDATE_TRIGGER_DELTA,
        "candidate_min_zncc": ICGN_CANDIDATE_MIN_ZNCC,
        "candidate_min_gain": ICGN_CANDIDATE_MIN_GAIN,
        "candidate_limit": ICGN_CANDIDATE_LIMIT,
        "candidate_exclusion_radius": ICGN_CANDIDATE_EXCLUSION_RADIUS,
        "grid_rows": int(grid_rows),
        "grid_cols": int(grid_cols),
        "shape": _icgn_shape(params),
    }


def _icgn_row_failure(matrix: np.ndarray, max_iter: int) -> str:
    """Return why a ``(N, 12)`` IC-GN matrix is malformed, or ``""``."""
    status = matrix[:, ICGN_ROW_COLUMNS.index("status")]
    iterations = matrix[:, ICGN_ROW_COLUMNS.index("iterations")]
    if not np.all(np.isfinite(status)) or np.any(status != np.floor(status)):
        return "GPU IC-GN status is not an integer code"
    if np.any((status < 0.0) | (status > float(ICGN_STATUS_MAX))):
        return "GPU IC-GN status is outside 0..11"
    if (
        not np.all(np.isfinite(iterations))
        or np.any(iterations != np.floor(iterations))
        or np.any(iterations < 0.0)
        or np.any(iterations > float(max_iter))
    ):
        return "GPU IC-GN iteration count is invalid"
    accepted = (status == 0.0) | (status == 1.0)
    payload = matrix[:, 1:10]
    if np.any(~np.isfinite(payload[accepted])):
        return "GPU returned a non-finite accepted IC-GN row"
    if np.any(~np.isnan(payload[~accepted])):
        return "GPU returned values in a rejected IC-GN row"
    return ""


class Shinari2DZNCCProvider:
    """Manage one reference-grid session in a separate GPU worker process.

    Call initialize before matching and close when the session is no longer
    needed. Images passed to initialize and match must already be preprocessed
    grayscale float32 arrays; prepare_current_for_gpu handles raw current frames
    for the pipelined helpers.
    cancellation_check may run on a background prefetch thread; it must read
    thread-safe state and avoid UI operations.
    Stateless sessions return six-column rows from ``match_rows`` (twelve with
    IC-GN or progressive reduction). Stateful
    sessions use ``match_stateful`` and ``update_stateful`` with explicit epochs.
    """

    # The provider can run IC-GN (subpixel_method="icgn") and then returns
    # the four affine displacement gradients in columns 6..9 of match_rows.
    supports_icgn = True
    # IC-GN with the quadratic shape function (icgn_shape="quadratic"):
    # every IC-GN route, stateful rows with the six second
    # derivatives in columns 14-19.
    supports_icgn_quadratic = True
    supports_stateful = True
    # Stateful sessions can match a fixed reference from each point's
    # previous solution (mode "carryover").
    supports_carryover = True
    supports_progressive = True
    # Progressive reduction combined with the carry-over (no GMC):
    # match_progressive_carryover returns rows with the kinds 1-6 and each
    # point's chain record (worker 0.14.0).
    supports_progressive_carryover = True
    provides_affine_gradients = True

    def __init__(
        self,
        *,
        frame_count: int,
        numerical_mode: str = "fast",
        fused_threads: int = 512,
        timeout_s: float = 60.0,
        initialization_timeout_s: float = DEFAULT_INITIALIZATION_TIMEOUT_S,
        project_root: str | None = None,
        expected_runtime_fingerprint: Mapping[str, Any] | None = None,
        device_lock_path: str | None = None,
        device_lease_factory: Callable[..., GPUDeviceLease] = GPUDeviceLease,
        worker_client_factory: Callable[..., ShinariGPUWorkerClient] = (
            ShinariGPUWorkerClient
        ),
        cancellation_check: Callable[[], bool] | None = None,
    ) -> None:
        self._frame_count = _positive_int(frame_count, "frame_count")
        self._numerical_mode = str(numerical_mode)
        self._fused_threads = _positive_int(fused_threads, "fused_threads")
        self._timeout_s = float(timeout_s)
        if not np.isfinite(self._timeout_s) or self._timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self._initialization_timeout_s = float(initialization_timeout_s)
        if (not np.isfinite(self._initialization_timeout_s)
                or self._initialization_timeout_s <= 0):
            raise ValueError("initialization_timeout_s must be finite and positive")
        self._project_root = project_root
        self._expected_runtime_fingerprint = (
            dict(expected_runtime_fingerprint)
            if expected_runtime_fingerprint is not None
            else None
        )
        self._device_lock_path = device_lock_path
        self._device_lease_factory = device_lease_factory
        self._worker_client_factory = worker_client_factory
        self._cancellation_check = cancellation_check
        self._device_lease: GPUDeviceLease | None = None
        self._gpu_client: ShinariGPUWorkerClient | None = None
        self._params: DICParameters | None = None
        self._parameter_snapshot: tuple[Any, ...] | None = None
        self._reference_shape: tuple[int, int] | None = None
        self._reference_dtype: np.dtype | None = None
        self._frame_preparer: Callable[[np.ndarray], np.ndarray] | None = None
        self._subset_count = 0
        self._last_execution_record: dict[str, Any] = {}
        self._prefetched_rows: np.ndarray | None = None
        self._prefetched_record: dict[str, Any] | None = None
        self._stateful_metadata: dict[str, Any] | None = None

    @staticmethod
    def _require_initial_record(record: dict[str, Any]) -> None:
        failures: list[str] = []
        if record.get("selected_backend") != "cuda-fused":
            failures.append("selected_backend is not cuda-fused")
        if record.get("selected_engine") != "fused":
            failures.append("selected_engine is not fused")
        if record.get("fused_qualified") is not True:
            failures.append("fused configuration is not qualified")
        if record.get("numerical_mode") != "fast":
            failures.append("worker numerical mode is not fast")
        if record.get("input_dtype") != "float32":
            failures.append("worker input dtype is not float32")
        if record.get("image_edge_policy") != PRODUCT_IMAGE_EDGE_POLICY:
            failures.append("worker image-edge policy differs from the product")
        if failures:
            raise Shinari2DIntegrationError(
                "GPU worker rejected by the product qualification checks: "
                + "; ".join(failures)
            )

    @staticmethod
    def _icgn_record_failures(
        record: dict[str, Any], interpolation: str, shape: str = "affine",
    ) -> list[str]:
        failures: list[str] = []
        icgn = record.get("icgn")
        if not isinstance(icgn, dict):
            return ["worker record has no IC-GN section"]
        if icgn.get("interpolation") != interpolation:
            failures.append("worker IC-GN interpolation differs from the settings")
        # A record without the shape comes from an affine-only refinement.
        if icgn.get("shape", "affine") != shape:
            failures.append("worker IC-GN shape function differs from the settings")
        if not str(icgn.get("actual_device", "")).startswith("cuda:"):
            failures.append("IC-GN refinement was not executed on CUDA")
        return failures

    @classmethod
    def _require_frame_record(
        cls,
        record: dict[str, Any],
        *,
        icgn_interpolation: str | None = None,
        icgn_shape: str = "affine",
    ) -> None:
        cls._require_initial_record(record)
        failures: list[str] = []
        if not str(record.get("last_actual_device", "")).startswith("cuda:"):
            failures.append("frame was not executed on CUDA")
        if record.get("last_algorithm") not in ("cupy-fused-shared", "cupy-fused-global"):
            failures.append("frame algorithm is not the qualified fused kernel")
        if int(record.get("last_cpu_verified_subsets", -1)) != 0:
            failures.append("frame mixed CPU verification into the GPU result")
        if record.get("session_failed") is not False:
            failures.append("worker session is marked failed")
        if icgn_interpolation is not None:
            if record.get("last_subpixel_method") != "icgn":
                failures.append("frame was not refined with IC-GN")
            failures.extend(cls._icgn_record_failures(record, icgn_interpolation, icgn_shape))
        if failures:
            raise Shinari2DIntegrationError(
                "GPU frame rejected by the product qualification checks: "
                + "; ".join(failures)
            )

    def initialize(
        self,
        reference_image: np.ndarray,
        subset_centers: np.ndarray,
        params: DICParameters,
        *,
        stateful_state: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Acquire the device lease and initialize a reference-grid session.

        reference_image is a preprocessed 2-D float32 image. subset_centers contains
        (x, y) image coordinates in pixels. The supported DIC settings are checked
        here and before matching; an existing session is closed before replacement.
        """
        _require_supported(
            params,
            numerical_mode=self._numerical_mode,
            fused_threads=self._fused_threads,
        )
        reference = np.asarray(reference_image)
        if reference.ndim != 2 or min(reference.shape, default=0) < 1:
            raise ValueError("qualified GPU reference must be a non-empty 2D image")
        if reference.dtype != np.dtype(np.float32):
            raise ValueError("qualified GPU reference dtype must be float32")

        icgn_settings = (
            _icgn_worker_settings(params, subset_centers)
            if params.subpixel_method == "icgn"
            else None
        )
        config = progressive_subset_config_from_params(params)
        progressive_arguments = ({"progressive": {
            "subset_sequence": list(config.subset_sequence(int(params.subset_size))),
            "refine_search_radii": list(config.refine_search_radii),
        }} if config.enabled else {})

        stateful_arguments = {}
        if _stateful_enabled(params):
            if stateful_state is None:
                raise ValueError("stateful GPU mode requires the CPU reference state")
            metadata = {
                "schema_version": 1, "session_id": uuid.uuid4().hex,
                "signature": hashlib.sha256(json.dumps(_parameter_signature(params),
                    separators=(",", ":")).encode("utf-8")).hexdigest(),
                "mode": ("adaptive" if params.adaptive_reference else
                         "sequential" if params.update_reference else
                         "carryover" if getattr(params, "fixed_reference_carryover", False)
                         else "fixed"),
                "global_motion_comp": bool(params.global_motion_comp),
                "frame_index": 0, "state_epoch": 0,
                "icgn_fallback": str(params.icgn_fallback),
            }
            stateful_arguments["stateful"] = {"metadata": metadata, "arrays": stateful_state}
        elif stateful_state is not None:
            raise ValueError("fixed GPU mode does not accept mutable reference state")
        self.close()
        lease = self._device_lease_factory(self._device_lock_path)
        lease.acquire()
        try:
            client = self._worker_client_factory(
                reference,
                subset_centers,
                subset_size=int(params.subset_size),
                search_range=int(params.search_range),
                numerical_mode=self._numerical_mode,
                frame_count=self._frame_count,
                fused_threads=self._fused_threads,
                timeout_s=self._timeout_s,
                initialization_timeout_s=self._initialization_timeout_s,
                project_root=self._project_root,
                expected_runtime_fingerprint=(
                    copy.deepcopy(self._expected_runtime_fingerprint)
                ),
                cancellation_check=self._cancellation_check,
                subpixel_method=str(params.subpixel_method),
                icgn=icgn_settings,
                image_edge_policy=PRODUCT_IMAGE_EDGE_POLICY,
                **progressive_arguments,
                **stateful_arguments,
            )
            try:
                initial_record = dict(client.execution_record)
                self._require_initial_record(initial_record)
                if stateful_arguments:
                    self._require_stateful_record(initial_record, metadata, 0, 0)
                if stateful_arguments and progressive_arguments:
                    self._require_progressive_carryover_record(initial_record, params)
                if icgn_settings is not None:
                    icgn_failures = self._icgn_record_failures(
                        initial_record, icgn_settings["interpolation"], icgn_settings["shape"]
                    )
                    if icgn_failures:
                        raise Shinari2DIntegrationError(
                            "GPU worker rejected by the product qualification checks: "
                            + "; ".join(icgn_failures)
                        )
            except BaseException:
                try:
                    client.close()
                finally:
                    raise
        except BaseException:
            lease.close()
            raise
        self._device_lease = lease
        self._gpu_client = client
        self._params = params
        self._parameter_snapshot = _parameter_signature(params)
        self._reference_shape = tuple(int(value) for value in reference.shape)
        self._reference_dtype = reference.dtype
        self._subset_count = len(np.asarray(subset_centers))
        self._last_execution_record = copy.deepcopy(initial_record)
        self._stateful_metadata = (copy.deepcopy(metadata) if stateful_arguments else None)

    def _require_ready(self) -> tuple[ShinariGPUWorkerClient, DICParameters]:
        if self._gpu_client is None or self._params is None:
            raise Shinari2DIntegrationError("GPU provider is not initialized")
        _require_supported(
            self._params,
            numerical_mode=self._numerical_mode,
            fused_threads=self._fused_threads,
        )
        if _parameter_signature(self._params) != self._parameter_snapshot:
            raise Shinari2DIntegrationError(
                "DIC parameters changed after GPU worker initialization"
            )
        return self._gpu_client, self._params

    def _validated_rows(
        self,
        rows: np.ndarray,
        record: dict[str, Any],
    ) -> np.ndarray:
        matrix = np.asarray(rows, dtype=np.float64)
        params = self._params
        icgn = params is not None and params.subpixel_method == "icgn"
        progressive = params is not None and _progressive_enabled(params)
        expected_shape = (self._subset_count, ICGN_ROW_WIDTH if icgn or progressive else 6)
        if matrix.shape != expected_shape:
            raise Shinari2DIntegrationError(
                f"GPU tuple matrix shape mismatch: {matrix.shape} != {expected_shape}"
            )
        expected_indices = np.arange(self._subset_count, dtype=np.float64)
        if not np.array_equal(matrix[:, 0], expected_indices):
            raise Shinari2DIntegrationError(
                "GPU tuple order or validity differs from the SHINARI grid"
            )
        if icgn or progressive:
            failure = _icgn_row_failure(matrix, int(params.icgn_max_iter))
            if failure:
                raise Shinari2DIntegrationError(failure)
            self._require_frame_record(
                record, icgn_interpolation=str(params.icgn_interp) if icgn else None,
                icgn_shape=_icgn_shape(params),
            )
        else:
            if not np.all(np.isfinite(matrix[:, 1:])):
                raise Shinari2DIntegrationError(
                    "GPU returned a non-finite qualified tuple"
                )
            self._require_frame_record(record)
        if progressive:
            meta = record.get("progressive")
            config = progressive_subset_config_from_params(params)
            expected_config = {"subset_sequence": list(config.subset_sequence(int(params.subset_size))),
                               "refine_search_radii": list(config.refine_search_radii)}
            if (not isinstance(meta, dict) or meta.get("numerical_device") != "cuda"
                    or meta.get("config") != expected_config
                    or meta.get("row_status_semantics") != "progressive-match-v1"):
                raise Shinari2DIntegrationError("GPU progressive execution record is invalid")
            sizes = meta.get("selected_subset_sizes")
            if (not isinstance(sizes, list) or len(sizes) != self._subset_count
                    or any(type(size) is not int or size not in (0, *expected_config["subset_sequence"])
                           for size in sizes) or not isinstance(meta.get("diagnostics"), dict)):
                raise Shinari2DIntegrationError("GPU progressive outcome metadata is invalid")
        self._last_execution_record = copy.deepcopy(record)
        return matrix

    @staticmethod
    def _tuple_iterator(rows: np.ndarray):
        return (
            (
                int(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            for row in rows
        )

    def match_stateful(self, current_image, *, state, frame_index, state_epoch):
        """Match one CPU-described state without changing its reference policy."""
        client, params = self._require_ready()
        if not _stateful_enabled(params):
            raise ValueError("this GPU session has no mutable reference state")
        if _progressive_carryover_enabled(params):
            # Its chain record must not be dropped.
            raise ValueError("a progressive carry-over GPU session matches through "
                             "match_progressive_carryover")
        current = np.asarray(current_image)
        if current.shape != self._reference_shape or current.dtype != self._reference_dtype:
            raise GPUSequenceDataError(tr("解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。"))
        rows, record = client.match_stateful(current, state=state,
            frame_index=frame_index, state_epoch=state_epoch)
        matrix = self._validated_stateful_matrix(rows, record, state, frame_index,
                                                 state_epoch, params)
        self._last_execution_record = copy.deepcopy(record)
        matrix.flags.writeable = False
        return matrix

    def match_progressive_carryover(self, current_image, *, state, frame_index, state_epoch):
        """Match one carry-over image with each point's progressive chain.

        The worker runs the order of the product's
        _match_progressive_carryover_point. Returns ``(rows, chain)``, both
        read-only: the stateful rows, whose column 5 holds the carry kinds 1-6
        of a solution (5 and 6 from the chain), and the int32 ``(N, 6)`` chain
        record (stateful_protocol.CHAIN_COLUMNS), checked against the rows
        and against the execution record's ``progressive`` section.
        """
        client, params = self._require_ready()
        if not _progressive_carryover_enabled(params):
            raise ValueError("this GPU session has no progressive carry-over")
        current = np.asarray(current_image)
        if current.shape != self._reference_shape or current.dtype != self._reference_dtype:
            raise GPUSequenceDataError(tr("解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。"))
        rows, record, chain = client.match_progressive_carryover(
            current, state=state, frame_index=frame_index, state_epoch=state_epoch)
        matrix = self._validated_stateful_matrix(rows, record, state, frame_index,
                                                 state_epoch, params)
        values = self._validated_chain(chain, matrix, record, params)
        self._last_execution_record = copy.deepcopy(record)
        matrix.flags.writeable = False
        values.flags.writeable = False
        return matrix, values

    @staticmethod
    def _progressive_wire_config(params: DICParameters) -> dict[str, list[int]]:
        """The worker's progressive configuration of ``params`` (as sent at init)."""
        config = progressive_subset_config_from_params(params)
        return {"subset_sequence": [int(v) for v in config.subset_sequence(int(params.subset_size))],
                "refine_search_radii": [int(v) for v in config.refine_search_radii]}

    @classmethod
    def _require_progressive_carryover_record(cls, record, params, chain=None):
        """The ``progressive`` section of a combined session's execution record.

        It must name the configuration sent at init, the CUDA device, the
        row semantics and the template source of worker 0.14.0
        (progressive_carryover_backend.ROW_STATUS_SEMANTICS and
        TEMPLATE_SOURCE: the worker's CUDA kernel warps the templates with
        Keys' cubic kernel in float64); after a match (``chain``) it also
        counts the points whose chain ran.
        """
        meta = record.get("progressive")
        valid = (isinstance(meta, dict) and meta.get("numerical_device") == "cuda"
                 and meta.get("config") == cls._progressive_wire_config(params)
                 and meta.get("row_status_semantics") == "progressive-carryover-v1"
                 and meta.get("template_source") == "cuda-keys-f64")
        if valid and chain is not None:
            count = meta.get("chain_point_count")
            valid = (type(count) is int and count == int(np.count_nonzero(chain[:, 0]))
                     and isinstance(meta.get("stages"), list))
        if not valid:
            raise Shinari2DIntegrationError("GPU progressive carry-over execution record is invalid")

    def _validated_chain(self, chain, matrix, record, params):
        """Check a combined session's chain record against its rows and record."""
        from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
        values = np.asarray(chain)
        config = self._progressive_wire_config(params)
        icgn = params.subpixel_method == "icgn"
        try:
            protocol.validate_chain_record(values, self._subset_count, config["subset_sequence"],
                                           config["refine_search_radii"], icgn=icgn)
            protocol.validate_chain_rows(matrix, values, icgn=icgn,
                                         icgn_fallback=str(params.icgn_fallback))
        except ValueError as exc:
            raise Shinari2DIntegrationError(
                f"GPU progressive carry-over chain record is invalid: {exc}") from exc
        self._require_progressive_carryover_record(record, params, values)
        return values

    def _validated_stateful_matrix(self, rows, record, state, frame_index, state_epoch, params):
        """Check the rows and execution record of one stateful match; the float64 matrix.

        A carry-over row's column 5 holds how it was obtained: 0 for a failed
        point, 1-4 for a solution, and also 5-6 with progressive reduction.
        """
        matrix = np.asarray(rows)
        width = _stateful_row_width(params)
        if (matrix.dtype != np.dtype(np.float64) or matrix.shape != (self._subset_count, width)
                or not np.array_equal(matrix[:, 0], np.arange(self._subset_count))
                or not np.all(np.isin(matrix[:, 1], (0., 1.)))):
            raise Shinari2DIntegrationError("GPU stateful result schema/order is invalid")
        if width > _STATEFUL_ROW_WIDTH:
            # The second derivatives accompany every accepted warp and only it:
            # all six finite with finite displacement and gradients on a found
            # row, otherwise all NaN.
            second = matrix[:, _STATEFUL_SECOND_ORDER]
            finite_second = np.all(np.isfinite(second), axis=1)
            accepted_warp = ((matrix[:, 1] == 1)
                             & np.all(np.isfinite(matrix[:, 6:12]), axis=1))
            if (np.any(np.isinf(second))
                    or np.any(finite_second != accepted_warp)
                    or np.any(~finite_second & ~np.all(np.isnan(second), axis=1))):
                raise Shinari2DIntegrationError("GPU stateful second derivatives are invalid")
        found = matrix[:, 1] == 1
        finite = np.all(np.isfinite(matrix[:, 2:4]), axis=1)
        if (np.any(np.isfinite(matrix[:, 2]) != np.isfinite(matrix[:, 3]))
                or np.any(np.isinf(matrix[:, 2:6]))
                or np.any(found & finite & ~np.isfinite(matrix[:, 4]))
                or np.any((state["active"] == 0) & found)
                or (params.adaptive_reference and np.any(found & ~finite))
                or (params.adaptive_reference and np.any(found & ~np.isfinite(matrix[:, 5])))):
            raise Shinari2DIntegrationError("GPU stateful result contains an invalid point")
        if getattr(params, "fixed_reference_carryover", False):
            # Column 5 holds how each row was obtained: 0 for a failed point,
            # 1-4 for a solution with finite displacement and gradients, and
            # with progressive reduction also 5-6 (the chain's results).
            kinds = matrix[:, 5]
            solved_kinds = ((1., 2., 3., 4., 5., 6.) if _progressive_carryover_enabled(params)
                            else (1., 2., 3., 4.))
            if (np.any(found & ~np.all(np.isfinite(matrix[:, 2:12]), axis=1))
                    or np.any(found & ~np.isin(kinds, solved_kinds))
                    or np.any(~found & (kinds != 0.))):
                raise Shinari2DIntegrationError("GPU carry-over result contains an invalid point")
        status, iterations = matrix[:, 12], matrix[:, 13]
        if (not np.all(np.isfinite(status)) or np.any(status != np.floor(status))
                or np.any(status < 0) or np.any(status > ICGN_STATUS_MAX)
                or not np.all(np.isfinite(iterations))
                or np.any(iterations != np.floor(iterations)) or np.any(iterations < 0)
                or np.any(iterations > int(params.icgn_max_iter))):
            raise Shinari2DIntegrationError("GPU stateful solver status is invalid")
        self._require_frame_record(dict(record), icgn_interpolation=(
            str(params.icgn_interp) if params.subpixel_method == "icgn" else None),
            icgn_shape=_icgn_shape(params))
        self._require_stateful_record(record, self._stateful_metadata, frame_index, state_epoch)
        return matrix

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        client, params = self._require_ready()
        if not _stateful_enabled(params):
            raise ValueError("this GPU session has no mutable reference state")
        record = client.update_stateful(state=state, frame_index=frame_index,
            from_epoch=from_epoch, to_epoch=to_epoch)
        self._require_stateful_record(record, self._stateful_metadata, frame_index + 1, to_epoch)
        self._last_execution_record = copy.deepcopy(record)

    @staticmethod
    def _require_stateful_record(record, metadata, frame_index, state_epoch):
        actual = record.get("stateful")
        expected = {key: metadata[key] for key in
                    ("schema_version", "session_id", "signature", "mode")}
        expected.update(frame_index=frame_index, state_epoch=state_epoch)
        if (not isinstance(actual, dict) or any(type(actual.get(k)) is not type(v)
                or actual.get(k) != v for k, v in expected.items())):
            raise Shinari2DIntegrationError("GPU execution record belongs to another state")

    def match_rows(
        self,
        current_image: np.ndarray,
        *,
        subpixel_method: str,
    ) -> np.ndarray:
        """Return the validated ``(N, 6)`` float64 result array for every subset.

        Columns are index, u, v, center_x, center_y and correlation in
        subset-index order; the array is read-only. current_image must be
        preprocessed, with the reference shape and float32 dtype. The worker
        applies subpixel_method to refine displacement and centre coordinates.
        Missing, reordered, or non-finite rows and invalid execution records
        raise an exception; no incomplete array is returned.
        With IC-GN or progressive subset reduction the array is ``(N, 12)``
        (``ICGN_ROW_COLUMNS``) and rejected
        subsets are NaN rows carrying their status code.
        """
        client, params = self._require_ready()
        if subpixel_method != params.subpixel_method:
            raise Shinari2DIntegrationError(
                "product/provider subpixel method changed after initialization"
            )
        current = np.asarray(current_image)
        if current.shape != self._reference_shape or current.dtype != self._reference_dtype:
            raise GPUSequenceDataError(
                tr("解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。")
            )
        if self._prefetched_rows is None:
            rows, record = client.match(
                current, subpixel_method=str(subpixel_method)
            )
        else:
            rows = self._prefetched_rows
            record = self._prefetched_record or {}
            self._prefetched_rows = None
            self._prefetched_record = None
        matrix = self._validated_rows(rows, dict(record))
        matrix.flags.writeable = False
        return matrix

    def match(
        self,
        current_image: np.ndarray,
        *,
        subpixel_method: str,
    ):
        """Return (index, u, v, center_x, center_y, correlation) for every subset.

        This iterates the array returned by ``match_rows``; the DIC engine
        prefers ``match_rows`` and stores that array directly. IC-GN results
        are available only through ``match_rows``.
        """
        if self._params is not None and self._params.subpixel_method == "icgn":
            raise Shinari2DIntegrationError(
                "GPU IC-GN results are available only through match_rows"
            )
        return self._tuple_iterator(
            self.match_rows(current_image, subpixel_method=subpixel_method)
        )

    def set_frame_preparer(self, preparer) -> None:
        if not callable(preparer):
            raise TypeError("frame preparer must be callable")
        self._frame_preparer = preparer

    def prepare_current_for_gpu(self, image: np.ndarray) -> np.ndarray:
        """Return a current frame prepared by the connected DIC engine.

        The engine converts the frame to grayscale and applies the DIC preprocessing
        and the shared intensity transform. The result must have the reference shape
        and dtype (float32).
        """
        _client, _params = self._require_ready()
        if self._frame_preparer is None:
            raise Shinari2DIntegrationError("engine frame preparation is not connected")
        prepared = self._frame_preparer(np.asarray(image))
        if prepared.shape != self._reference_shape or prepared.dtype != self._reference_dtype:
            raise GPUSequenceDataError(
                tr("解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。")
            )
        return prepared

    def prefetch_frame(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Preprocess and match one frame for later DIC result construction.

        Return the validated result matrix (six columns, twelve for IC-GN or
        progressive reduction) and
        a detached execution record. This call waits for the worker;
        process_frames_pipelined runs it in a background thread.
        """
        client, params = self._require_ready()
        if _stateful_enabled(params):
            raise ValueError("stateful GPU matching cannot prefetch the next frame")
        prepared = self.prepare_current_for_gpu(image)
        rows, record = client.match(
            prepared, subpixel_method=str(params.subpixel_method)
        )
        matrix = self._validated_rows(rows, dict(record))
        return matrix, copy.deepcopy(record)

    def process_prefetched_frame(
        self,
        engine: DICEngine,
        image: np.ndarray,
        rows: np.ndarray,
        record: dict[str, Any],
    ):
        """Construct a DIC result using previously matched rows for this image.

        Pass the rows and record returned by prefetch_frame for the same image,
        using an engine connected to this provider. Pending rows are cleared on
        success or failure.
        """
        if self._prefetched_rows is not None:
            raise Shinari2DIntegrationError("a prefetched frame is already pending")
        self._prefetched_rows = np.asarray(rows, dtype=np.float64)
        self._prefetched_record = copy.deepcopy(record)
        try:
            return engine.process_frame(image)
        finally:
            self._prefetched_rows = None
            self._prefetched_record = None

    @property
    def execution_record(self) -> dict[str, Any]:
        """Return a detached copy of the latest worker execution record."""
        return copy.deepcopy(self._last_execution_record)

    @property
    def worker_client(self) -> ShinariGPUWorkerClient:
        """Return the active client after checking the session and DIC settings."""
        client, _params = self._require_ready()
        return client

    def close(self) -> None:
        """Close the worker, release its device lease, and clear session state."""
        client = self._gpu_client
        lease = self._device_lease
        self._gpu_client = None
        self._device_lease = None
        self._params = None
        self._parameter_snapshot = None
        self._reference_shape = None
        self._reference_dtype = None
        self._subset_count = 0
        self._prefetched_rows = None
        self._prefetched_record = None
        self._stateful_metadata = None
        try:
            if client is not None:
                client.close()
        finally:
            if lease is not None:
                lease.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_ENGINE_PROVIDERS: weakref.WeakKeyDictionary[
    DICEngine, Shinari2DZNCCProvider
] = weakref.WeakKeyDictionary()
_ENGINE_PROVIDERS_LOCK = threading.RLock()


def _register_provider(
    engine: DICEngine, provider: Shinari2DZNCCProvider
) -> None:
    with _ENGINE_PROVIDERS_LOCK:
        _ENGINE_PROVIDERS[engine] = provider


def provider_for_engine(engine: DICEngine) -> Shinari2DZNCCProvider:
    """Return the provider registered by create_accelerated_engine.

    Raise TypeError for an engine not registered by that factory.
    """
    with _ENGINE_PROVIDERS_LOCK:
        provider = _ENGINE_PROVIDERS.get(engine)
    if provider is None:
        raise TypeError("engine is not connected to the SHINARI GPU provider")
    return provider


def create_accelerated_engine(
    params: DICParameters,
    *,
    frame_count: int,
    numerical_mode: str = "fast",
    fused_threads: int = 512,
    timeout_s: float = 60.0,
    initialization_timeout_s: float = DEFAULT_INITIALIZATION_TIMEOUT_S,
    project_root: str | None = None,
    device_lock_path: str | None = None,
    device_lease_factory: Callable[..., GPUDeviceLease] = GPUDeviceLease,
    worker_client_factory: Callable[..., ShinariGPUWorkerClient] = (
        ShinariGPUWorkerClient
    ),
    cancellation_check: Callable[[], bool] | None = None,
) -> DICEngine:
    """Create an engine connected to this GPU provider.

    The worker starts when the engine's reference image is set. Call
    engine.close() to release the worker and device lease after analysis.
    The returned engine is registered for this module's pipelined helpers.
    This factory serves benchmarks and GPU configuration checks; it does not
    validate a product qualification fingerprint. Product analyses use
    core.gpu_execution.create_gpu_engine.
    """
    _require_supported(
        params,
        numerical_mode=numerical_mode,
        fused_threads=fused_threads,
    )
    runtime_params = replace(params, use_gpu=False, n_workers=1)
    provider = Shinari2DZNCCProvider(
        frame_count=frame_count,
        numerical_mode=numerical_mode,
        fused_threads=fused_threads,
        timeout_s=timeout_s,
        initialization_timeout_s=initialization_timeout_s,
        project_root=project_root,
        device_lock_path=device_lock_path,
        device_lease_factory=device_lease_factory,
        worker_client_factory=worker_client_factory,
        cancellation_check=cancellation_check,
    )
    engine = DICEngine(
        runtime_params,
        zncc_provider=provider,
    )
    _register_provider(engine, provider)
    return engine


def execution_record(engine: DICEngine) -> dict[str, Any]:
    """Return a detached copy of the latest worker execution record."""
    return provider_for_engine(engine).execution_record


def requires_sequential_product_loop(engine: DICEngine) -> bool:
    """Return whether this module registered the engine for sequential use.

    Such engines should bypass a frame process pool; their provider owns
    one persistent worker session.
    """
    with _ENGINE_PROVIDERS_LOCK:
        return engine in _ENGINE_PROVIDERS


def process_frames_pipelined(
    engine: DICEngine,
    frames: Iterable[np.ndarray],
) -> list:
    """Overlap independent fixed-reference frames; serialize stateful frames.

    Use an engine created by create_accelerated_engine with its reference
    already set. Input frames remain in their original order. Results are
    returned only after every frame succeeds; failure raises without returning
    a partial list. The caller remains responsible for closing the engine.
    """
    provider = provider_for_engine(engine)
    _client, params = provider._require_ready()
    if _stateful_enabled(params):
        return [engine.process_frame(image) for image in frames]
    iterator = iter(frames)
    try:
        current_image = next(iterator)
    except StopIteration:
        return []
    results = []
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="shinari-gpu-prefetch"
    ) as pool:
        current_future = pool.submit(provider.prefetch_frame, current_image)
        while True:
            rows, record = current_future.result()
            try:
                next_image = next(iterator)
            except StopIteration:
                next_image = None
                next_future = None
            else:
                next_future = pool.submit(provider.prefetch_frame, next_image)
            results.append(
                provider.process_prefetched_frame(
                    engine, current_image, rows, record
                )
            )
            if next_future is None:
                break
            current_image = next_image
            current_future = next_future
    return results


__all__ = [
    "GPUWorkerExecutionError",
    "GPUWorkerProtocolError",
    "GPUWorkerRuntimeMismatchError",
    "GPUDeviceBusyError",
    "GPUDeviceLease",
    "ICGN_ROW_COLUMNS",
    "QUALIFIED_ICGN_INTERPOLATIONS",
    "Shinari2DIntegrationError",
    "Shinari2DZNCCProvider",
    "create_accelerated_engine",
    "execution_record",
    "process_frames_pipelined",
    "provider_for_engine",
    "requires_sequential_product_loop",
]
