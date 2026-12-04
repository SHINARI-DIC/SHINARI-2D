"""All-or-nothing GPU execution policy for 2D DIC.

This module selects CPU or GPU correlation for a complete image sequence.
The GPU worker computes zero-mean normalized cross-correlation (ZNCC) matches;
``DICEngine`` handles preprocessing and strain on the CPU. Results are
returned after the sequence passes its completion checks.
GPU qualification records describe the local checks performed by setup.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
import hashlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import tomllib
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.core.dic_engine import DICEngine, DICParameters, DICResult
from src.core.global_motion import GlobalMotionEstimate
from src.core.io_handler import (
    is_acceptable_video_frame_count_shortfall,
    video_frame_count_shortfall_warning,
)
from src.core.progressive_dic import progressive_subset_config_from_params
from src.i18n import tr


logger = logging.getLogger(__name__)

GPU_EXECUTION_EXTRA_KEY = "gpu_execution"
GPU_EXECUTION_SCHEMA_VERSION = 1
GPU_MODES = frozenset({"cpu", "auto", "required"})
# Estimated subset count times frame count; an automatic-selection heuristic.
_DEFAULT_AUTO_MIN_POINT_FRAMES = 150_000
# Initial CUDA/module loading can be slow even when the GPU is usable.  Keep
# cancellation responsive while allowing startup to finish before deciding.
_PREFLIGHT_TIMEOUT_S = 120.0
_PREFLIGHT_CACHE_TTL_S = 60.0
_PREFLIGHT_CACHE: Dict[tuple, tuple[float, "GPUPreflightStatus"]] = {}
_PREFLIGHT_CACHE_LOCK = threading.Lock()
_PROVIDER_IMPORT_LOCK = threading.Lock()
_QUALIFICATION_SCHEMA_VERSION = 10
_INSTALLATION_SCHEMA_VERSION = 11
_QUALIFICATION_SELFTEST_ENV = "SHINARI_GPU_QUALIFICATION_SELFTEST"
GPU_FUSED_THREADS = 512
GPU_SHARED_MEMORY_LIMIT_BYTES = 98304
GPU_INPUT_DTYPES = ("uint8", "uint16", "float32", "float64")


@dataclass(frozen=True)
class GPUInstallationCheck:
    """The setup GPU check and the limits its installation record must meet.

    check_installation.py analyses a reference and two images shifted by
    ``shifts_px`` (verify_runtime.gpu_installation_images) on the GPU with the
    usual analysis route: a fixed reference with the incremental initial guess
    (capability ``capability_key``), IC-GN bspline5 with the affine shape,
    a subset of 9 px and a search range of 45 px. Displacement u is +x and
    v is +y. In every frame, at least ``min_valid_fraction`` of the points
    must be valid, each median component must differ from the shift by less
    than ``max_median_error_px``, and the 95th percentile of the vector error
    must be below ``max_p95_error_px``. These are installation tolerances for
    this noise-free fixture, not a general accuracy specification.
    """

    fixture: str
    image_size: int
    shifts_px: Tuple[Tuple[float, float], ...]
    roi: Tuple[int, int, int, int]
    subset_size: int
    step_size: int
    search_range: int
    points: int
    capability_key: str
    min_valid_fraction: float
    max_median_error_px: float
    max_p95_error_px: float


GPU_INSTALLATION_CHECK = GPUInstallationCheck(
    fixture="carryover_subpixel_float32_v1",
    image_size=256,
    shifts_px=((4.3, 2.6), (8.6, 5.2)),
    roi=(32, 32, 192, 192),
    subset_size=9,
    step_size=10,
    search_range=45,
    points=361,
    capability_key="carryover:icgn:bspline5",
    min_valid_fraction=0.95,
    max_median_error_px=0.05,
    max_p95_error_px=0.1,
)
_INSTALLATION_FRAME_FIELDS = frozenset({
    "true_u_px", "true_v_px", "valid_points", "median_u_px", "median_v_px",
    "p95_error_px", "max_error_px",
})


def gpu_installation_frame_failures(frame: Mapping[str, Any], frame_index: int) -> List[str]:
    """Return why one frame of the setup GPU check fails its limits (empty when it passes)."""
    check = GPU_INSTALLATION_CHECK
    true_u, true_v = check.shifts_px[frame_index]
    label = f"frame {frame_index + 1}"
    failures: List[str] = []
    if frame["true_u_px"] != true_u or frame["true_v_px"] != true_v:
        failures.append(f"{label}: the true displacement differs from the fixture")
    valid = frame["valid_points"]
    if type(valid) is not int or not 0 <= valid <= check.points:
        failures.append(f"{label}: the valid point count is invalid")
    elif valid < check.min_valid_fraction * check.points:
        failures.append(f"{label}: {valid}/{check.points} valid points")
    for key, truth in (("median_u_px", true_u), ("median_v_px", true_v)):
        measured = frame[key]
        if not _qualification_number(measured):
            failures.append(f"{label}: {key} is not a finite number")
        elif abs(measured - truth) >= check.max_median_error_px:
            failures.append(f"{label}: {key}={measured:.4f} px, expected {truth} px")
    p95, largest = frame["p95_error_px"], frame["max_error_px"]
    if not (_qualification_number(p95) and _qualification_number(largest) and p95 <= largest):
        failures.append(f"{label}: the error percentiles are invalid")
    elif p95 >= check.max_p95_error_px:
        failures.append(f"{label}: 95th-percentile error {p95:.4f} px")
    return failures


# IC-GN settings covered by the qualification (subpixel_method="icgn").
_QUALIFIED_ICGN_INTERPOLATIONS = ("bspline3", "bspline5")
_ICGN_MAX_ITER_LIMIT = 1000
_GPU_BASE_METHODS = ("parabola", "gaussian", "icgn:bspline3", "icgn:bspline5")
_GPU_STATEFUL_KEYS = (
    *("fixed:gmc:" + method for method in _GPU_BASE_METHODS),
    *("adaptive:" + method for method in _GPU_BASE_METHODS),
    *("adaptive:gmc:" + method for method in _GPU_BASE_METHODS),
    "sequential:icgn:bspline3", "sequential:icgn:bspline5",
    "sequential:gmc:icgn:bspline3", "sequential:gmc:icgn:bspline5",
    # Fixed reference matched from each point's previous solution (schema 8).
    *("carryover:" + method for method in _GPU_BASE_METHODS),
    *("carryover:gmc:" + method for method in _GPU_BASE_METHODS),
)
# Progressive analysis with the incremental initial guess (schema 10):
# "progressive:carryover:" before each base method. Each key has its own case
# (Q01-Q06); like a stateful key, it needs the state-safety cases, and it also
# needs the progressive key and the carry-over key of the same solver
# (_qualification_expected_capabilities).
_PROGRESSIVE_CARRYOVER_PREFIX = "progressive:carryover:"
_GPU_PROGRESSIVE_CARRYOVER_KEYS = tuple(
    _PROGRESSIVE_CARRYOVER_PREFIX + method for method in _GPU_BASE_METHODS)
# IC-GN with the quadratic shape function (icgn_shape="quadratic", schema 9):
# "quadratic:" just before "icgn:" in each of the 20 IC-GN keys. A quadratic
# key also needs its affine key (the same key without "quadratic:") and, unless
# it is one, the fixed-reference quadratic key of its interpolation
# (_qualification_expected_capabilities).
_QUADRATIC_PREFIX = "quadratic:"
_GPU_QUADRATIC_BASE_METHODS = tuple(
    method.replace("icgn:", _QUADRATIC_PREFIX + "icgn:")
    for method in _GPU_BASE_METHODS if method.startswith("icgn:"))
_GPU_QUADRATIC_STATEFUL_KEYS = tuple(
    key.replace("icgn:", _QUADRATIC_PREFIX + "icgn:")
    for key in _GPU_STATEFUL_KEYS if "icgn:" in key)
_GPU_QUADRATIC_PROGRESSIVE_KEYS = tuple(
    "progressive:" + method for method in _GPU_QUADRATIC_BASE_METHODS)
_GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS = tuple(
    _PROGRESSIVE_CARRYOVER_PREFIX + method for method in _GPU_QUADRATIC_BASE_METHODS)
_GPU_QUADRATIC_KEYS = (*_GPU_QUADRATIC_BASE_METHODS, *_GPU_QUADRATIC_PROGRESSIVE_KEYS,
                       *_GPU_QUADRATIC_STATEFUL_KEYS, *_GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS)
# The derivation reads the keys in this order, so each key follows every key
# it depends on (the combination keys follow the stateful keys, and their
# quadratic keys follow the other quadratic keys).
GPU_CAPABILITY_KEYS = (*_GPU_BASE_METHODS,
    *("progressive:" + method for method in _GPU_BASE_METHODS), *_GPU_STATEFUL_KEYS,
    *_GPU_PROGRESSIVE_CARRYOVER_KEYS, *_GPU_QUADRATIC_KEYS)
_QUALIFICATION_MATRIX_CASES = tuple(f"C{number:02d}" for number in range(1, 20))
# P07-P10 (1.24.1) use IC-GN sessions of several sizes in one analysis, a
# smaller size first appearing after a larger one; each covers the same key
# as P03-P06.
_QUALIFICATION_PROGRESSIVE_CASES = tuple(f"P{number:02d}" for number in range(1, 11))
_QUALIFICATION_STATEFUL_CASES = tuple(f"X{number:02d}" for number in range(1, 29))
# Reference-mode cases of the quadratic keys, on a curved displacement field.
_QUALIFICATION_QUADRATIC_CASES = tuple(f"X{number:02d}" for number in range(29, 45))
# The quadratic kernels' device-global storage and rejected-point handling
# have their own cases, required only by the quadratic keys, so that a
# quadratic failure leaves the affine keys alone.
_QUALIFICATION_QUADRATIC_EXTENSION_CASES = ("E-capacity-quadratic", "E-fallback-quadratic")
_QUALIFICATION_EXTENSION_CASES = (("E-dtype", "E-capacity", "E-fallback")
                                  + _QUALIFICATION_QUADRATIC_EXTENSION_CASES)
_QUALIFICATION_STATE_SAFETY_CASES = ("stateful_transitions", "stateful_long")
_QUALIFICATION_SOAK_CASES = ("L-parabola", "L-icgn", "L-icgn-quadratic")
# Progressive analysis with the incremental initial guess (schema 10,
# scripts/gpu_qualification/qualify_progressive_carryover.py): one case per
# combination key, in the order of its four affine and two quadratic keys.
_QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES = tuple(f"Q{number:02d}" for number in range(1, 7))
_QUALIFICATION_EXTRA_CASES = (("K",) + _QUALIFICATION_SOAK_CASES
    + _QUALIFICATION_PROGRESSIVE_CASES + _QUALIFICATION_STATEFUL_CASES
    + _QUALIFICATION_QUADRATIC_CASES
    + _QUALIFICATION_EXTENSION_CASES + _QUALIFICATION_STATE_SAFETY_CASES
    + _QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES)
_QUALIFICATION_CASE_CAPABILITY = {
    "C01": "parabola", "C02": "parabola", "C03": "parabola", "C10": "parabola", "C11": "parabola",
    "C04": "gaussian", "C05": "gaussian", "C12": "gaussian", "C13": "gaussian",
    "C06": "icgn:bspline3", "C07": "icgn:bspline3", "C14": "icgn:bspline3", "C15": "icgn:bspline3",
    "C08": "icgn:bspline5", "C09": "icgn:bspline5", "C16": "icgn:bspline5", "C17": "icgn:bspline5",
    "C18": "icgn:bspline5", "C19": "icgn:bspline5",
    "P01": "progressive:parabola", "P02": "progressive:gaussian",
    "P03": "progressive:icgn:bspline3", "P04": "progressive:icgn:bspline5",
    "P05": "progressive:quadratic:icgn:bspline3", "P06": "progressive:quadratic:icgn:bspline5",
    "P07": "progressive:icgn:bspline3", "P08": "progressive:icgn:bspline5",
    "P09": "progressive:quadratic:icgn:bspline3", "P10": "progressive:quadratic:icgn:bspline5",
    **dict(zip(_QUALIFICATION_STATEFUL_CASES, (*_GPU_BASE_METHODS, *_GPU_STATEFUL_KEYS))),
    **dict(zip(_QUALIFICATION_QUADRATIC_CASES,
               (*_GPU_QUADRATIC_BASE_METHODS, *_GPU_QUADRATIC_STATEFUL_KEYS))),
    **dict(zip(_QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES,
               (*_GPU_PROGRESSIVE_CARRYOVER_KEYS, *_GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS))),
}
_QUALIFICATION_SOAK_CASE = {
    "parabola": "L-parabola", "gaussian": "L-parabola",
    "icgn:bspline3": "L-icgn", "icgn:bspline5": "L-icgn",
    "progressive:parabola": "L-parabola", "progressive:gaussian": "L-parabola",
    "progressive:icgn:bspline3": "L-icgn", "progressive:icgn:bspline5": "L-icgn",
    **{key: "L-icgn" if "icgn:" in key else "L-parabola"
       for key in (*_GPU_STATEFUL_KEYS, *_GPU_PROGRESSIVE_CARRYOVER_KEYS)},
    **{key: "L-icgn-quadratic" for key in _GPU_QUADRATIC_KEYS},
}
_RUNTIME_FINGERPRINT_STRING_FIELDS = frozenset({
    "runtime_python",
    "python",
    "numpy",
    "opencv",
    "cupy",
    "device_name",
    "gpu_uuid",
    "gpu_pci_bus_id",
    "gpu_identity_kind",
    "gpu_physical_identity",
    "compute_capability",
})
_RUNTIME_FINGERPRINT_INTEGER_FIELDS = frozenset({
    "cuda_driver",
    "cuda_runtime",
    "device_index",
    "total_vram_bytes",
})
_REQUIRED_PRODUCT_ENVIRONMENT_FIELDS = frozenset({
    "python_executable",
    "python",
    "numpy",
    "opencv",
})
# Added after schema-4 records were first written; older records omit it.
_OPTIONAL_PRODUCT_ENVIRONMENT_FIELDS = frozenset({"scipy"})
_QUALIFICATION_COMMON_FIELDS = frozenset({
    "schema_version",
    "passed",
    "candidate",
    "created_at",
    "qualification_started_at_ns",
    "product_integration_hash",
    "worker_identity",
    "product_environment",
    "runtime_fingerprint",
    "capabilities",
    "cases",
    "speed",
    "duration_s",
})
_QUALIFICATION_FINAL_FIELDS = (
    _QUALIFICATION_COMMON_FIELDS | {"qualification_session_sha256"}
)
_QUALIFICATION_CANDIDATE_FIELDS = (
    _QUALIFICATION_COMMON_FIELDS | {"candidate_token"}
)
_INSTALLATION_FIELDS = (
    (_QUALIFICATION_FINAL_FIELDS - {"cases", "speed"}) | {"check_type", "measurement"}
)
# Files whose bytes can change a GPU result or the decision to use the GPU.
# The worker package (every .py under src/gpu_worker/shinari_gpu_zncc) is bound
# separately through worker_identity.source_hash.  Version, GUI, setup and
# qualification-tool files are deliberately not listed.
_PRODUCT_QUALIFICATION_FILES = (
    "src/core/dic_engine.py",
    # The processes of the GPU carry-over review's CPU re-solves (1.21.0).
    "src/core/carryover_review.py",
    "src/core/progressive_dic.py",
    "src/core/global_motion.py",
    "src/core/gpu_execution.py",
    "src/gpu/__init__.py",
    "src/gpu/device_lock.py",
    "src/gpu/provider.py",
    "src/gpu/worker_client.py",
    "src/gpu/sampling_probe.py",
    "src/gpu_worker/pyproject.toml",
    "src/gpu_worker/requirements-gpu.lock",
)


class GPUExecutionError(RuntimeError):
    """Base class for user-facing GPU execution failures."""

    def __init__(
        self,
        message: str,
        *,
        execution_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.execution_meta = dict(execution_meta or {})


class GPUConfigurationError(GPUExecutionError):
    """The explicit execution policy is malformed."""


class GPURequiredUnavailableError(GPUExecutionError):
    """GPU-required mode cannot begin under the current conditions."""


class GPUExecutionCancelledError(GPUExecutionError):
    """The caller cancelled the sequence."""


class GPUSequenceDataError(GPUExecutionError):
    """The decoded input contradicts the planned frame sequence.

    Frame-count and frame-shape mismatches are data-integrity failures of the
    input, not device failures.  An automatic CPU rerun would re-read the same
    input and fail for the same reason, so callers must not treat this error
    as grounds to retry on, or permanently demote to, another device.
    """


def _raise_if_cancelled(
    is_cancelled: Optional[Callable[[], bool]],
) -> None:
    if is_cancelled is not None and bool(is_cancelled()):
        raise GPUExecutionCancelledError(tr("解析を中止しました。"))


@dataclass(frozen=True)
class GPUPreflightStatus:
    """Immutable availability result and GPU installation paths."""

    available: bool
    reason: str
    runtime_python: str = ""
    project_root: str = ""
    reason_key: str = ""
    reason_detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GPUExecutionPlan:
    """Device decision made before any result frame is published."""

    requested_mode: str
    backend: str
    reason: str
    reason_code: str = ""
    frame_count: int = 0
    fused_threads: int = 512
    runtime_python: str = ""

    reason_key: str = ""
    reason_detail: Mapping[str, Any] = field(default_factory=dict)

@dataclass
class GPUExecutionOutcome:
    """Complete sequence results and device execution metadata."""

    results: List[DICResult]
    execution_meta: Dict[str, Any] = field(default_factory=dict)


def gpu_reason_kind(key: str) -> str:
    return {'cpu_requested': 'info', 'setting_method': 'caution', 'setting_update_reference': 'caution', 'setting_global_motion': 'caution', 'setting_adaptive_reference': 'caution', 'setting_progressive': 'caution', 'setting_progressive_carryover': 'caution', 'setting_subpixel': 'caution', 'setting_icgn_interp': 'caution', 'setting_icgn_fallback': 'caution', 'setting_icgn_values': 'caution', 'setting_numerical_mode': 'caution', 'input_dtype': 'caution', 'input_shape': 'caution', 'geometry': 'caution', 'no_frames': 'caution', 'small_workload': 'info', 'gpu_runtime_missing': 'info', 'gpu_program_incomplete': 'caution', 'qualification_missing': 'caution', 'product_updated_restart': 'caution', 'qualification_mismatch': 'caution', 'capability_missing': 'caution', 'sampling_mismatch': 'caution', 'gpu_probe_timeout': 'caution', 'gpu_probe_failed': 'caution', 'gpu_environment_changed': 'caution', 'gpu_busy': 'caution', 'gpu_runtime_mismatch': 'failure', 'low_texture_frame': 'caution', 'constant_template_roundoff': 'caution', 'gpu_capacity': 'caution', 'gpu_memory': 'caution', 'gpu_start_failed': 'failure', 'gpu_failed_midrun': 'failure', 'batch_gpu_failure': 'caution'}.get(key, "")


def gpu_capability_key(params: DICParameters) -> str:
    progressive = progressive_subset_config_from_params(params).enabled
    if progressive and params.fixed_reference_carryover:
        # Its own key: neither single feature's key stands for the
        # combination, although the combination key also needs both.
        prefix = _PROGRESSIVE_CARRYOVER_PREFIX
    elif progressive:
        prefix = "progressive:"
    elif params.adaptive_reference:
        prefix = "adaptive:gmc:" if params.global_motion_comp else "adaptive:"
    elif params.update_reference:
        prefix = "sequential:gmc:" if params.global_motion_comp else "sequential:"
    elif params.fixed_reference_carryover:
        prefix = "carryover:gmc:" if params.global_motion_comp else "carryover:"
    else:
        prefix = "fixed:gmc:" if params.global_motion_comp else ""
    if params.subpixel_method in ("parabola", "gaussian"):
        return prefix + params.subpixel_method
    if params.subpixel_method == "icgn":
        if str(getattr(params, "icgn_shape", "affine")) == "quadratic":
            prefix += _QUADRATIC_PREFIX
        return prefix + "icgn:" + str(params.icgn_interp)
    return ""


def gpu_capability_label(capability: str) -> str:
    for prefix, label in (("progressive:", tr("段階的解析")),
                          ("fixed:", tr("固定参照")),
                          ("adaptive:", tr("適応参照更新")),
                          ("sequential:", tr("逐次参照更新")),
                          ("carryover:", tr("逐次初期値更新")),
                          ("gmc:", tr("大域動き補償")),
                          (_QUADRATIC_PREFIX, tr("二次形状関数"))):
        if capability.startswith(prefix):
            return label + " / " + gpu_capability_label(capability[len(prefix):])
    return {"parabola": tr("放物線"), "gaussian": tr("ガウス"), "icgn:bspline3": "IC-GN bspline3", "icgn:bspline5": "IC-GN bspline5"}.get(capability, capability)


def gpu_reason_body(key: str, detail: Mapping[str, Any]) -> str:
    values = dict(detail)
    if key == "geometry":
        values.update(S=detail["subset_size"], R=detail["search_range"], Rmax=detail["max_search_range"])
    if key == "capability_missing":
        values["capability"] = gpu_capability_label(str(detail["capability"]))
    if key == 'cpu_requested':
        return tr('CPUのみが指定されています。GPUの検出や起動は行いません。').format(**values)
    if key == 'setting_method':
        return tr('解析方法「{method}」はGPUの対象外です。').format(**values)
    if key == 'setting_update_reference':
        return tr('［逐次参照更新］はGPUの対象外です。').format(**values)
    if key == 'setting_global_motion':
        return tr('［大域動き補償］はGPUの対象外です。').format(**values)
    if key == 'setting_adaptive_reference':
        return tr('［適応参照更新］はGPUの対象外です。').format(**values)
    if key == 'setting_progressive':
        return tr('段階的解析は参照更新・大域動き補償と併用できません。').format(**values)
    if key == 'setting_progressive_carryover':
        # No longer planned: the combination has its own capability key. Kept
        # so that execution records of 1.20.0 to 1.24.1 still show the reason.
        return tr('段階的解析と［逐次初期値更新］の併用はGPUの対象外です。').format(**values)
    if key == 'setting_subpixel':
        return tr('選択した補間方法はGPUの対象外です。').format(**values)
    if key == 'setting_icgn_interp':
        return tr('IC-GN 補間「{interp}」はGPUの対象外です。').format(**values)
    if key == 'setting_icgn_fallback':
        return tr('IC-GNの棄却点の処理設定が無効です。').format(**values)
    if key == 'setting_icgn_values':
        return tr('IC-GNの詳細設定の値が範囲の外です。').format(**values)
    if key == 'setting_numerical_mode':
        return tr('選択したGPU計算方式には対応していません。').format(**values)
    if key == 'input_dtype':
        return tr('この画像の型（{dtype}）はGPUの対象外です。').format(**values)
    if key == 'input_shape':
        return tr('参照画像の配列の形に対応していません。').format(**values)
    if key == 'geometry':
        if detail["max_search_range"] >= 0:
            return tr('サブセット{S} px・探索範囲{R} pxはGPUの作業領域に収まりません。\n探索範囲を{Rmax} px以下にするとGPUを使えます。').format(**values)
        return tr('サブセット{S} px・探索範囲{R} pxはGPUの作業領域に収まりません。\nサブセットを105 px以下にするとGPUを使えます。').format(**values)
    if key == 'no_frames':
        return tr('解析する画像がありません。').format(**values)
    if key == 'small_workload':
        return tr('解析量が小さく、GPUの起動時間の方が長くなる見込みです。').format(**values)
    if key == 'gpu_runtime_missing':
        return tr('このPCにはGPU用の実行環境がありません。').format(**values)
    if key == 'gpu_program_incomplete':
        return tr('GPU用プログラムが不完全です。\nSHINARI-2Dを閉じて setup.bat を実行してください。').format(**values)
    if key == 'qualification_missing':
        return tr('このPCはGPUの確認が済んでいません。\nSHINARI-2Dを閉じて setup.bat を実行すると確認します。').format(**values)
    if key == 'product_updated_restart':
        return tr('起動後に製品が更新されました。\nSHINARI-2Dを再起動するとGPUを使えます。').format(**values)
    if key == 'qualification_mismatch':
        return tr('GPUの確認記録がこの版と一致しません。\nSHINARI-2Dを閉じて setup.bat を実行すると確認し直します。').format(**values)
    if key == 'capability_missing':
        return tr('このPCのGPU確認で次が不合格です: {capability}\nsetup.bat の表示で結果を確かめてください。').format(**values)
    if key == 'sampling_mismatch':
        return tr('このPCではIC-GN 補間「{interp}」のCPUとGPUの計算が一致しません。').format(**values)
    if key == 'gpu_probe_timeout':
        return tr('GPUの起動確認が2分以内に終わりませんでした。\n時間をおいて再試行するか、CPUを明示して解析してください。').format(**values)
    if key == 'gpu_probe_failed':
        return tr('GPU用の実行環境を確認できません。\nSHINARI-2Dを閉じて setup.bat を実行してください。').format(**values)
    if key == 'gpu_environment_changed':
        return tr('GPUまたはGPU用の実行環境が確認時と違います。\nSHINARI-2Dを閉じて setup.bat を実行してください。').format(**values)
    if key == 'gpu_busy':
        return tr('ほかのSHINARIの解析がGPUを使用中です。\n終了後に再実行してください。').format(**values)
    if key == 'gpu_runtime_mismatch':
        return tr('GPU用の実行環境の版が製品と一致しません。\nSHINARI-2Dを閉じて setup.bat を実行してください。').format(**values)
    if key == 'low_texture_frame':
        return tr('{frame}枚目に模様の弱い探索窓がありました。\n解析範囲から無地の部分を外すとGPUで完走しやすくなります。').format(**values)
    if key == 'constant_template_roundoff':
        return tr('{frame}枚目に模様のない比較領域がありました。\n解析範囲または参照画像を見直してください。').format(**values)
    if key == 'gpu_capacity':
        return tr('このGPUの作業領域にサブセットと探索範囲が収まりません。').format(**values)
    if key == 'gpu_memory':
        return tr('GPUのメモリが足りません。\n点数を減らす（間隔を広げる）か、サブセットを小さくしてください。').format(**values)
    if key == 'gpu_start_failed':
        return tr('GPUの計算を開始できませんでした。\n続く場合は setup.bat を実行し、ログを添えて報告してください。').format(**values)
    if key == 'gpu_failed_midrun':
        return tr('GPUの計算が{frame}枚目で失敗しました。\n続く場合はログを添えて報告してください。').format(**values)
    if key == 'batch_gpu_failure':
        return tr('先の件でGPUが故障と判定されたため、残りはCPUで実行します。').format(**values)
    return ""


def gpu_reason_text(key: str, detail: Mapping[str, Any]) -> str:
    body = gpu_reason_body(key, detail)
    if not body:
        return ""
    if key in ('cpu_requested', 'no_frames'):
        return body
    if key in ('low_texture_frame', 'constant_template_roundoff', 'gpu_failed_midrun'):
        return tr("GPUの結果を破棄してCPUで解析: {reason}").format(reason=body)
    return tr("CPUで解析: {reason}").format(reason=body)


def _execution_settings(params: DICParameters) -> Mapping[str, Any]:
    raw = params.extra.get(GPU_EXECUTION_EXTRA_KEY)
    if raw is None:
        # Reproducibility for old presets/projects: the automatic policy is
        # opt-in through an explicit versioned mapping.  The old use_gpu
        # field has no effect.
        return {}
    if not isinstance(raw, Mapping):
        raise GPUConfigurationError(
            tr("計算装置の設定を読み取れません。設定を選び直してください。")
        )
    schema = raw.get("schema_version", GPU_EXECUTION_SCHEMA_VERSION)
    if schema != GPU_EXECUTION_SCHEMA_VERSION:
        raise GPUConfigurationError(
            tr("計算装置の設定形式がこの版に対応していません。設定を選び直してください。")
        )
    return raw


def _parse_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in GPU_MODES:
        raise GPUConfigurationError(
            tr("計算装置の指定が不正です。自動、CPUのみ、GPU必須から選んでください。")
        )
    return mode


def get_mode(params: DICParameters) -> str:
    """Return ``cpu``, ``auto`` or ``required`` from explicit versioned data.

    A missing mapping means CPU.  The ``params.use_gpu`` field is kept only
    so that old settings still load; it is never read here.
    """

    settings = _execution_settings(params)
    if not settings:
        return "cpu"
    return _parse_mode(settings.get("mode", "cpu"))


def gpu_shared_memory_bytes(subset_size: int, search_range: int) -> int:
    """Return the fused worker shared-memory requirement in bytes."""
    S, R = int(subset_size), int(search_range)
    return ((S + 2 * R) ** 2 + S ** 2 + 512) * 4 + 512 * 12 + 8


def gpu_max_search_range(subset_size: int) -> int:
    """Return the largest non-negative search range fitting the GPU limit."""
    S = int(subset_size)
    if gpu_shared_memory_bytes(S, 0) > GPU_SHARED_MEMORY_LIMIT_BYTES:
        return -1
    R = 0
    while gpu_shared_memory_bytes(S, R + 1) <= GPU_SHARED_MEMORY_LIMIT_BYTES:
        R += 1
    return R


def _fused_threads(params: DICParameters) -> int:
    return GPU_FUSED_THREADS


def _project_root(params: DICParameters) -> Path:
    # Load GPU code from this installation. Accepting a source path from a
    # saved project or preset would allow that file to select executable code.
    settings = _execution_settings(params)
    if settings.get("project_root"):
        logger.warning("GPU project_root from analysis settings was ignored")
    return Path(__file__).resolve().parents[2]


def _runtime_candidates(project_root: Path) -> List[Path]:
    roots: List[Path] = []
    configured = os.environ.get("SHINARI_GPU_RUNTIME", "").strip()
    if configured:
        roots.append(Path(configured).expanduser())
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        roots.append(Path(local_app_data) / "SHINARI-2D" / "gpu" / "venv")
    # Virtual environments contain installation-specific absolute paths.
    # Use the local setup environment or the explicit SHINARI_GPU_RUNTIME
    # override, rather than searching for an environment copied with the app.
    executable_parts = (
        ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    )
    candidates: List[Path] = []
    seen = set()
    for root in roots:
        candidate = root.joinpath(*executable_parts).resolve()
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)
    return candidates


def _normalized_module_path(value: object) -> str:
    if not isinstance(value, (str, os.PathLike)):
        return ""
    try:
        return os.path.normcase(str(Path(value).resolve()))
    except (OSError, RuntimeError, ValueError):
        return ""


def _require_canonical_module(
    name: str,
    *,
    expected_file: Optional[Path] = None,
    expected_package_root: Optional[Path] = None,
) -> None:
    module = sys.modules.get(name)
    if module is None:
        return
    if not isinstance(module, type(sys)):
        raise ImportError(f"non-canonical GPU provider module is loaded: {name}")
    namespace = vars(module)
    if expected_file is not None:
        actual_file = _normalized_module_path(namespace.get("__file__"))
        if actual_file != _normalized_module_path(expected_file):
            raise ImportError(
                f"non-canonical GPU provider module is loaded: {name}"
            )
    if expected_package_root is not None:
        package_path = namespace.get("__path__")
        try:
            actual_roots = {
                _normalized_module_path(entry) for entry in package_path
            }
        except TypeError as exc:
            raise ImportError(
                f"non-canonical GPU provider package is loaded: {name}"
            ) from exc
        expected_root = _normalized_module_path(expected_package_root)
        if actual_roots != {expected_root}:
            raise ImportError(
                f"non-canonical GPU provider package is loaded: {name}"
            )


def _load_provider_class():
    provider_root = (Path(__file__).resolve().parents[1] / "gpu").resolve()
    expected_modules = {
        "src.gpu": (
            provider_root / "__init__.py", provider_root,
        ),
        "src.gpu.provider": (
            provider_root / "provider.py", None,
        ),
        "src.gpu.worker_client": (
            provider_root / "worker_client.py", None,
        ),
        "src.gpu.device_lock": (
            provider_root / "device_lock.py", None,
        ),
        "src.gpu.sampling_probe": (
            provider_root / "sampling_probe.py", None,
        ),
    }
    with _PROVIDER_IMPORT_LOCK:
        for name, (expected_file, expected_root) in expected_modules.items():
            _require_canonical_module(
                name,
                expected_file=expected_file,
                expected_package_root=expected_root,
            )
        module = importlib.import_module("src.gpu.provider")
        for name, (expected_file, expected_root) in expected_modules.items():
            _require_canonical_module(
                name,
                expected_file=expected_file,
                expected_package_root=expected_root,
            )
    provider_class = getattr(module, "Shinari2DZNCCProvider", None)
    if provider_class is None:
        raise ImportError(
            "GPU bridge does not export Shinari2DZNCCProvider"
        )
    return provider_class


def _expected_runtime_identity(project_root: Path) -> Dict[str, Any]:
    identity_source = (
        project_root
        / "src"
        / "gpu_worker"
        / "shinari_gpu_zncc"
        / "identity.py"
    ).resolve()
    package_root = identity_source.parent
    tree = ast.parse(
        identity_source.read_text(encoding="utf-8"),
        filename=str(identity_source),
    )
    constant_names = {
        "IDENTITY_SCHEMA_VERSION": "schema_version",
        "PACKAGE_ID": "package",
        "PACKAGE_VERSION": "version",
        "BUILD_ID": "build_id",
        "QUALIFICATION_ID": "qualification_id",
    }
    values: Dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value_node = node.value
        if value_node is None:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id in constant_names:
                values[constant_names[target.id]] = ast.literal_eval(value_node)
    if set(values) != set(constant_names.values()):
        raise RuntimeError("GPU runtime identity constants are incomplete")
    if isinstance(values["schema_version"], bool) or not isinstance(
        values["schema_version"], int
    ):
        raise RuntimeError("GPU runtime identity schema is invalid")
    for key in ("package", "version", "build_id", "qualification_id"):
        if not isinstance(values[key], str) or not values[key]:
            raise RuntimeError(f"GPU runtime identity {key} is invalid")
    digest = hashlib.sha256()
    sources = sorted(package_root.rglob("*.py"))
    if not sources:
        raise RuntimeError("GPU runtime package source is missing")
    for source in sources:
        relative = source.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    values["source_hash"] = digest.hexdigest()
    return values


def _installation_source_bytes(source: Path) -> bytes:
    """Bind executable content and packaging requirements across public exports."""
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if source.name != "pyproject.toml":
        return data
    config = tomllib.loads(data.decode("utf-8"))
    project = config["project"]
    for key in ("authors", "maintainers", "license", "license-files", "urls",
                "description", "readme", "classifiers", "keywords"):
        project.pop(key, None)
    return json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _product_integration_hash(
    product_root: Optional[Path] = None, *, installation: bool = False,
) -> str:
    """Bind installed integration files; full qualification retains its exact-byte hash."""

    root = (
        Path(product_root).resolve()
        if product_root is not None
        else Path(__file__).resolve().parents[2]
    )
    digest = hashlib.sha256()
    for relative_text in _PRODUCT_QUALIFICATION_FILES:
        relative = Path(relative_text)
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("GPU qualification source escaped product root") from exc
        if not source.is_file():
            raise FileNotFoundError(source)
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(_installation_source_bytes(source) if installation else source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


# Bind a long-running product process to the exact on-disk integration source
# it imported. GPU use later rechecks the disk and qualification record against
# this one-time startup snapshot; ordinary CPU analyses do not recompute it.
# An incomplete optional GPU bundle must not prevent CPU-only product startup.
def _capture_product_integration_hash() -> Optional[str]:
    try:
        return _product_integration_hash()
    except Exception as exc:
        logger.info(
            "GPU integration startup snapshot is unavailable: %s", exc
        )
        return None


_LOADED_PRODUCT_INTEGRATION_HASH = _capture_product_integration_hash()


def _scipy_version() -> str:
    try:
        import scipy
    except Exception:
        return ""
    return str(getattr(scipy, "__version__", ""))


def _current_product_environment() -> Dict[str, str]:
    """Return stable product-runtime fields covered by GPU qualification.

    ``scipy`` is ``""`` when SciPy is missing.  Records written before the
    field existed omit it and are compared without it
    (``_product_environment_matches``).
    """

    import cv2

    return {
        "python_executable": os.path.normcase(
            str(Path(sys.executable).resolve())
        ),
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "opencv": str(cv2.__version__),
        "scipy": _scipy_version(),
    }


def _product_environment_matches(recorded: object) -> bool:
    """Compare a recorded product environment with this process."""

    if not isinstance(recorded, dict):
        return False
    current = _current_product_environment()
    for key in _OPTIONAL_PRODUCT_ENVIRONMENT_FIELDS:
        if key not in recorded:
            current.pop(key, None)
    return recorded == current


def _qualification_manifest_path() -> Path:
    explicit = os.environ.get("SHINARI_GPU_QUALIFICATION", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (
            Path(local_app_data)
            / "SHINARI-2D"
            / "gpu"
            / "qualification.json"
        ).resolve()
    return Path("qualification.json").resolve()


def _read_qualification_payload() -> Dict[str, Any]:
    payload = json.loads(
        _qualification_manifest_path().read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise ValueError("GPU qualification manifest is not an object")
    return dict(payload)


def _is_lowercase_hex(value: object, *, length: int) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == int(length)
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_worker_identity_shape(value: object) -> None:
    required = {
        "schema_version",
        "package",
        "version",
        "build_id",
        "qualification_id",
        "source_hash",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("GPU qualification worker identity is incomplete")
    if isinstance(value["schema_version"], bool) or not isinstance(
        value["schema_version"], int
    ):
        raise ValueError("GPU qualification worker identity schema is invalid")
    for key in ("package", "version", "build_id", "qualification_id"):
        if not isinstance(value[key], str) or not value[key]:
            raise ValueError(
                f"GPU qualification worker identity {key} is invalid"
            )
    if not _is_lowercase_hex(value["source_hash"], length=64):
        raise ValueError("GPU qualification worker source hash is invalid")


def _validate_product_environment_shape(value: object) -> None:
    required = _REQUIRED_PRODUCT_ENVIRONMENT_FIELDS
    optional = _OPTIONAL_PRODUCT_ENVIRONMENT_FIELDS
    if not isinstance(value, dict) or not required <= set(value) <= required | optional:
        raise ValueError("GPU qualification product environment is incomplete")
    if any(not isinstance(value[key], str) or not value[key] for key in required):
        raise ValueError("GPU qualification product environment is invalid")
    if any(not isinstance(value[key], str) for key in optional & set(value)):
        raise ValueError("GPU qualification product environment is invalid")


def _validate_runtime_fingerprint_shape(value: object) -> None:
    required = (
        _RUNTIME_FINGERPRINT_STRING_FIELDS
        | _RUNTIME_FINGERPRINT_INTEGER_FIELDS
    )
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("GPU qualification runtime fingerprint is incomplete")
    for key in _RUNTIME_FINGERPRINT_STRING_FIELDS:
        if not isinstance(value[key], str) or (
            key != "gpu_uuid" and not value[key]
        ):
            raise ValueError(
                f"GPU qualification runtime fingerprint {key} is invalid"
            )
    for key in _RUNTIME_FINGERPRINT_INTEGER_FIELDS:
        if isinstance(value[key], bool) or not isinstance(value[key], int):
            raise ValueError(
                f"GPU qualification runtime fingerprint {key} is invalid"
            )
    if value["cuda_driver"] <= 0 or value["cuda_runtime"] <= 0:
        raise ValueError("GPU qualification CUDA version is invalid")
    if value["device_index"] < 0 or value["total_vram_bytes"] <= 0:
        raise ValueError("GPU qualification CUDA device is invalid")
    gpu_uuid = value["gpu_uuid"]
    pci_bus_id = value["gpu_pci_bus_id"]
    identity_kind = value["gpu_identity_kind"]
    physical_identity = value["gpu_physical_identity"]
    if identity_kind not in {"uuid", "pci_bus_id"}:
        raise ValueError("GPU qualification identity kind is invalid")
    if not pci_bus_id:
        raise ValueError("GPU qualification PCI bus identity is missing")
    if gpu_uuid:
        if identity_kind != "uuid" or physical_identity != gpu_uuid:
            raise ValueError("GPU qualification UUID identity is inconsistent")
    elif (
        identity_kind != "pci_bus_id"
        or physical_identity != pci_bus_id
    ):
        raise ValueError("GPU qualification PCI identity is inconsistent")


def _qualification_covers(payload: Mapping[str, Any], params: DICParameters) -> bool:
    """Check only the selected method in an already validated record."""
    capabilities = payload.get("capabilities")
    key = gpu_capability_key(params)
    return bool(isinstance(capabilities, dict) and key and capabilities.get(key) is True)


def _qualification_number(value: object, *, positive: bool = False) -> bool:
    """JSON numbers must be finite; bool is not a numeric measurement."""
    if type(value) not in (int, float):
        return False
    try:
        return bool(math.isfinite(value) and (value > 0 if positive else value >= 0))
    except (OverflowError, ValueError):
        return False


def _qualification_expected_capabilities(cases: Mapping[str, Any]) -> Dict[str, bool]:
    """Derive capabilities only from complete, independently checked evidence."""
    derived = {}
    for capability in GPU_CAPABILITY_KEYS:
        required = [name for name, key in _QUALIFICATION_CASE_CAPABILITY.items()
                    if key == capability]
        required += ["K", _QUALIFICATION_SOAK_CASE[capability], "E-dtype", "E-capacity"]
        if "icgn:" in capability:
            required.append("E-fallback")
        if _QUADRATIC_PREFIX in capability:
            required.extend(_QUALIFICATION_QUADRATIC_EXTENSION_CASES)
        # Ordinary IC-GN's parabolic rejection handling also uses stateful
        # matching, so the whole advertised IC-GN capability needs this proof.
        # The combination keys carry the carry-over state as well.
        if (capability in _GPU_STATEFUL_KEYS or "icgn:" in capability
                or capability.startswith(_PROGRESSIVE_CARRYOVER_PREFIX)):
            required.extend(_QUALIFICATION_STATE_SAFETY_CASES)
        passed = bool(required and all(cases[name]["passed"] for name in required))
        if capability not in _GPU_BASE_METHODS:
            base = next(method for method in _GPU_BASE_METHODS if capability.endswith(method))
            passed = passed and derived[base]
        if capability.startswith(_PROGRESSIVE_CARRYOVER_PREFIX):
            # Both single features of the same solver; a quadratic key needs
            # the quadratic progressive and carry-over keys.
            solver = capability[len(_PROGRESSIVE_CARRYOVER_PREFIX):]
            passed = passed and derived["progressive:" + solver] and derived["carryover:" + solver]
        if _QUADRATIC_PREFIX in capability:
            # The same route with the affine shape, and the fixed-reference
            # quadratic refinement of this interpolation.
            passed = passed and derived[capability.replace(_QUADRATIC_PREFIX, "")]
            quadratic_base = next(method for method in _GPU_QUADRATIC_BASE_METHODS
                                  if capability.endswith(method))
            if capability != quadratic_base:
                passed = passed and derived[quadratic_base]
        derived[capability] = passed
    return derived


def _validate_capability_evidence(payload: Mapping[str, Any], *, candidate: bool) -> None:
    capabilities = payload["capabilities"]
    if not isinstance(capabilities, dict) or set(capabilities) != set(GPU_CAPABILITY_KEYS):
        raise ValueError("GPU qualification capability keys are incomplete")
    if any(type(value) is not bool for value in capabilities.values()):
        raise ValueError("GPU qualification capability values are invalid")
    cases, speed, duration = payload["cases"], payload["speed"], payload["duration_s"]
    if candidate:
        if not all(capabilities.values()) or type(cases) is not dict or cases != {} or type(speed) is not dict or speed != {}:
            raise ValueError("GPU qualification candidate contains completed evidence")
        if not _qualification_number(duration) or duration != 0:
            raise ValueError("GPU qualification candidate duration is invalid")
        return
    if not isinstance(cases, dict) or set(cases) != set(_QUALIFICATION_MATRIX_CASES) | set(_QUALIFICATION_EXTRA_CASES):
        raise ValueError("GPU qualification case set is incomplete")
    for name, record in cases.items():
        if not isinstance(record, dict) or set(record) != {"sha256", "passed"} or not _is_lowercase_hex(record["sha256"], length=64) or type(record["passed"]) is not bool:
            raise ValueError(f"GPU qualification case record is invalid: {name}")
    if not isinstance(speed, dict) or set(speed) != set(_QUALIFICATION_MATRIX_CASES):
        raise ValueError("GPU qualification speed set is incomplete")
    for name, record in speed.items():
        if not isinstance(record, dict) or set(record) != {"cpu_s", "gpu_s", "ratio"} or not all(_qualification_number(value) for value in record.values()):
            raise ValueError(f"GPU qualification speed record is invalid: {name}")
    if not _qualification_number(duration, positive=True):
        raise ValueError("GPU qualification duration is invalid")
    for capability, expected in _qualification_expected_capabilities(cases).items():
        if capabilities[capability] is not expected:
            raise ValueError("GPU qualification capability does not match its cases")
    if not any(capabilities.values()):
        raise ValueError("GPU qualification record covers no method")


def _validate_installation_evidence(payload: Mapping[str, Any]) -> None:
    """Validate one on-device DIC result. The available modes come from the product."""
    capabilities = payload["capabilities"]
    if (not isinstance(capabilities, dict) or set(capabilities) != set(GPU_CAPABILITY_KEYS)
            or any(value is not True for value in capabilities.values())):
        raise ValueError("GPU installation record has inconsistent product capabilities")
    if payload["check_type"] != "installation" or not _qualification_number(payload["duration_s"], positive=True):
        raise ValueError("GPU installation record is incomplete")
    check = GPU_INSTALLATION_CHECK
    result = payload["measurement"]
    expected_fields = {
        "fixture", "frames", "points", "frame_results", "capability_key", "stateful_mode",
        "actual_backend", "cpu_fallback", "completed", "actual_device", "icgn_device",
    }
    if not isinstance(result, dict) or set(result) != expected_fields:
        raise ValueError("GPU installation measurement is incomplete")
    frames = result["frame_results"]
    if not (result["fixture"] == check.fixture
            and type(result["frames"]) is int and result["frames"] == len(check.shifts_px)
            and type(result["points"]) is int and result["points"] == check.points
            and result["capability_key"] == check.capability_key
            and result["stateful_mode"] == "carryover"
            and isinstance(frames, list) and len(frames) == len(check.shifts_px)
            and all(isinstance(frame, dict) and set(frame) == _INSTALLATION_FRAME_FIELDS
                    for frame in frames)):
        raise ValueError("GPU installation measurement does not describe the setup fixture")
    device = f"cuda:{payload['runtime_fingerprint']['device_index']}"
    if not (result["actual_backend"] == "gpu" and result["cpu_fallback"] is False
            and result["completed"] is True and result["actual_device"] == device
            and result["icgn_device"] == device):
        raise ValueError("GPU installation DIC did not complete on the selected device")
    failures = [message for index, frame in enumerate(frames)
                for message in gpu_installation_frame_failures(frame, index)]
    if failures:
        raise ValueError("GPU installation DIC did not recover the test displacements: "
                         + "; ".join(failures))


def _validate_qualification_manifest_shape(payload: object) -> str:
    """Validate a complete final or guarded-candidate qualification record."""

    if not isinstance(payload, dict):
        raise ValueError("GPU qualification manifest is not an object")
    final_record = bool(
        payload.get("passed") is True
        and payload.get("candidate") is False
    )
    candidate_record = bool(
        payload.get("passed") is False
        and payload.get("candidate") is True
    )
    if final_record == candidate_record:
        raise ValueError("GPU qualification record state is invalid")
    schema = payload.get("schema_version")
    if type(schema) is not int or schema not in (_QUALIFICATION_SCHEMA_VERSION, _INSTALLATION_SCHEMA_VERSION):
        raise ValueError("GPU qualification manifest schema is invalid")
    installation = schema == _INSTALLATION_SCHEMA_VERSION
    if installation:
        if not final_record:
            raise ValueError("GPU installation record must be final")
        expected_fields = _INSTALLATION_FIELDS
    else:
        expected_fields = _QUALIFICATION_FINAL_FIELDS if final_record else _QUALIFICATION_CANDIDATE_FIELDS
    if set(payload) != expected_fields:
        raise ValueError("GPU qualification manifest fields are incomplete")
    if not isinstance(payload["created_at"], str) or not payload["created_at"]:
        raise ValueError("GPU qualification creation time is invalid")
    started_at_ns = payload["qualification_started_at_ns"]
    if (
        isinstance(started_at_ns, bool)
        or not isinstance(started_at_ns, int)
        or started_at_ns <= 0
    ):
        raise ValueError("GPU qualification start time is invalid")
    if not _is_lowercase_hex(payload["product_integration_hash"], length=64):
        raise ValueError("GPU qualification product hash is invalid")
    _validate_worker_identity_shape(payload["worker_identity"])
    _validate_product_environment_shape(payload["product_environment"])
    _validate_runtime_fingerprint_shape(payload["runtime_fingerprint"])
    if installation:
        _validate_installation_evidence(payload)
    else:
        _validate_capability_evidence(payload, candidate=candidate_record)
    if final_record:
        if not _is_lowercase_hex(
            payload["qualification_session_sha256"], length=64
        ):
            raise ValueError("GPU qualification session hash is invalid")
        return "final"
    if not _is_lowercase_hex(payload["candidate_token"], length=32):
        raise ValueError("GPU qualification candidate token is invalid")
    return "candidate"


def _qualified_runtime_fingerprint(
    payload: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload = (
        dict(payload)
        if payload is not None
        else _read_qualification_payload()
    )
    _validate_qualification_manifest_shape(payload)
    fingerprint = payload.get("runtime_fingerprint")
    if not isinstance(fingerprint, dict) or not fingerprint:
        raise ValueError("GPU qualification runtime fingerprint is missing")
    return dict(fingerprint)


def _validate_product_qualification(project_root: Path, *, payload=None, params=None):
    """Return validation success and one reason key/detail pair."""
    if _LOADED_PRODUCT_INTEGRATION_HASH is None:
        return False, ("gpu_program_incomplete", {})
    try:
        expected_product_hash = _product_integration_hash(project_root)
    except Exception:
        return False, ("gpu_program_incomplete", {})
    if payload is None and not _qualification_manifest_path().is_file():
        return False, ("qualification_missing", {})
    if expected_product_hash != _LOADED_PRODUCT_INTEGRATION_HASH:
        return False, ("product_updated_restart", {})
    try:
        checked = dict(payload) if payload is not None else _read_qualification_payload()
        kind = _validate_qualification_manifest_shape(checked)
        if checked.get("check_type") == "installation":
            expected_product_hash = _product_integration_hash(project_root, installation=True)
        authorized = kind == "final" or (kind == "candidate" and os.environ.get(_QUALIFICATION_SELFTEST_ENV, "") == str(checked.get("candidate_token", "")))
        valid = (authorized and checked.get("worker_identity") == _expected_runtime_identity(project_root)
                 and checked.get("product_integration_hash") == expected_product_hash
                 and _product_environment_matches(checked.get("product_environment"))
                 and isinstance(checked.get("runtime_fingerprint"), dict)
                 and bool(checked.get("runtime_fingerprint")))
    except Exception as exc:
        logger.info("GPU qualification manifest is invalid: %s", exc)
        valid = False
    if not valid:
        return False, ("qualification_mismatch", {})
    if params is not None and not _qualification_covers(checked, params):
        return False, ("capability_missing", {"capability": gpu_capability_key(params)})
    return True, ("", {})


def _qualified_product_snapshot(project_root: Path, params=None):
    """Read and validate one immutable manifest snapshot for engine startup."""
    if _LOADED_PRODUCT_INTEGRATION_HASH is None:
        return None, ("gpu_program_incomplete", {})
    try:
        current_hash = _product_integration_hash(project_root)
    except Exception:
        return None, ("gpu_program_incomplete", {})
    if not _qualification_manifest_path().is_file():
        return None, ("qualification_missing", {})
    if current_hash != _LOADED_PRODUCT_INTEGRATION_HASH:
        return None, ("product_updated_restart", {})
    try:
        payload = _read_qualification_payload()
    except Exception:
        return None, ("qualification_mismatch", {})
    valid, reason = _validate_product_qualification(project_root, payload=payload, params=params)
    return (payload if valid else None), reason


def _runtime_probe_cache_key(
    runtime_python: Path, project_root: Path,
) -> tuple:
    identity_source = (
        project_root
        / "src"
        / "gpu_worker"
        / "shinari_gpu_zncc"
        / "identity.py"
    ).resolve()
    python_stat = runtime_python.stat()
    identity_stat = identity_source.stat()
    qualification_stat = _qualification_manifest_path().stat()
    return (
        os.path.normcase(str(runtime_python.resolve())),
        int(python_stat.st_mtime_ns),
        int(python_stat.st_size),
        int(identity_stat.st_mtime_ns),
        int(identity_stat.st_size),
        int(qualification_stat.st_mtime_ns),
        int(qualification_stat.st_size),
    )


def _collect_runtime_probe_payload(
    runtime_python: Path,
    project_root: Path,
    *,
    timeout_s: float = _PREFLIGHT_TIMEOUT_S,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Start the installed runtime and return its stable live GPU fingerprint."""

    probe_script = (
        "import json; "
        "import cupy as cp; "
        "from shinari_gpu_zncc.capability import probe_cuda; "
        "from shinari_gpu_zncc.identity import runtime_identity; "
        "from shinari_gpu_zncc.worker import _runtime_fingerprint; "
        "assert int(cp.arange(10).sum().get()) == 45; "
        "r=probe_cuda(); c=json.loads(r.to_json()); "
        "fp=_runtime_fingerprint(r); "
        "print(json.dumps({'identity':runtime_identity(),'capability':c,"
        "'runtime_fingerprint':fp},sort_keys=True))"
    )
    creation_flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    )
    command = [str(runtime_python), "-I", "-c", probe_script]
    _raise_if_cancelled(is_cancelled)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creation_flags,
    )
    deadline = time.monotonic() + float(timeout_s)
    try:
        while True:
            _raise_if_cancelled(is_cancelled)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, float(timeout_s))
            try:
                stdout, stderr = process.communicate(
                    timeout=min(0.1, remaining)
                )
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if process.poll() is None:
            try:
                process.terminate()
                process.communicate(timeout=0.5)
            except Exception:
                try:
                    process.kill()
                    process.communicate(timeout=0.5)
                except Exception:
                    pass
        raise
    lines = [line for line in stdout.splitlines() if line.strip()]
    if process.returncode != 0:
        raise RuntimeError(
            f"probe exited {process.returncode}: {stderr[-500:]}"
        )
    payload = json.loads(lines[-1]) if lines else None
    if not isinstance(payload, dict):
        raise RuntimeError("GPU runtime probe did not return an object")
    expected_identity = _expected_runtime_identity(project_root)
    if payload.get("identity") != expected_identity:
        raise RuntimeError("GPU runtime identity differs from product source")
    capability = payload.get("capability")
    if not isinstance(capability, dict) or not bool(capability.get("available")):
        raise RuntimeError(f"GPU capability is unavailable: {capability!r}")
    fingerprint = payload.get("runtime_fingerprint")
    if not isinstance(fingerprint, dict) or not fingerprint:
        raise RuntimeError("GPU runtime fingerprint is missing")
    return dict(payload)


def _probe_runtime_candidate(
    runtime_python: Path,
    project_root: Path,
    *,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> GPUPreflightStatus:
    """Verify the installed build and live CUDA capability out of process."""

    try:
        cache_key = _runtime_probe_cache_key(runtime_python, project_root)
    except OSError as exc:
        logger.info("GPU preflight source stat failed: %s", exc)
        return GPUPreflightStatus(
            False,
            gpu_reason_body("gpu_probe_failed", {}),
            reason_key="gpu_probe_failed",
            runtime_python=str(runtime_python),
            project_root=str(project_root),
        )

    now = time.monotonic()
    with _PREFLIGHT_CACHE_LOCK:
        cached = _PREFLIGHT_CACHE.get(cache_key)
        if (
            cached is not None
            and not cached[1].available
            and cached[1].reason_key != "gpu_probe_timeout"
            and now - cached[0] <= _PREFLIGHT_CACHE_TTL_S
        ):
            return cached[1]

    try:
        payload = _collect_runtime_probe_payload(
            runtime_python,
            project_root,
            is_cancelled=is_cancelled,
        )
    except GPUExecutionCancelledError:
        raise
    except subprocess.TimeoutExpired as exc:
        logger.info("GPU capability preflight timed out: %s", exc)
        status = GPUPreflightStatus(
            False,
            gpu_reason_body("gpu_probe_timeout", {}),
            reason_key="gpu_probe_timeout",
            runtime_python=str(runtime_python),
            project_root=str(project_root),
        )
    except Exception as exc:
        logger.info("GPU capability preflight could not start: %s", exc)
        status = GPUPreflightStatus(
            False,
            gpu_reason_body("gpu_probe_failed", {}),
            reason_key="gpu_probe_failed",
            runtime_python=str(runtime_python),
            project_root=str(project_root),
        )
    else:
        try:
            actual_fingerprint = payload.get("runtime_fingerprint")
            expected_fingerprint = _qualified_runtime_fingerprint()
            if actual_fingerprint != expected_fingerprint:
                status = GPUPreflightStatus(
                    False,
                    gpu_reason_body("gpu_environment_changed", {}),
                    reason_key="gpu_environment_changed",
                    runtime_python=str(runtime_python),
                    project_root=str(project_root),
                )
            else:
                status = GPUPreflightStatus(
                    True,
                    tr("GPU用の実行環境とGPUを確認しました。"),
                    runtime_python=str(runtime_python),
                    project_root=str(project_root),
                )
        except Exception as exc:
            logger.info("GPU capability preflight response invalid: %s", exc)
            status = GPUPreflightStatus(
                False,
                gpu_reason_body("gpu_probe_failed", {}),
                reason_key="gpu_probe_failed",
                runtime_python=str(runtime_python),
                project_root=str(project_root),
            )

    with _PREFLIGHT_CACHE_LOCK:
        # Bound the cache as setup updates create new keys.
        if len(_PREFLIGHT_CACHE) >= 16:
            _PREFLIGHT_CACHE.clear()
        if status.reason_key == "gpu_probe_timeout":
            # A transient slow start must not prevent an immediate user retry.
            _PREFLIGHT_CACHE.pop(cache_key, None)
        else:
            _PREFLIGHT_CACHE[cache_key] = (now, status)
    return status


def _static_gpu_status(params: DICParameters, *, require_capability=True) -> GPUPreflightStatus:
    project_root = _project_root(params)
    candidates = [p for p in _runtime_candidates(project_root) if p.is_file()]
    def failure(key, detail=None):
        detail = {} if detail is None else detail
        return GPUPreflightStatus(False, gpu_reason_body(key, detail), project_root=str(project_root), reason_key=key, reason_detail=detail)
    if not candidates:
        return failure("gpu_runtime_missing")
    if not (project_root / "src/gpu/provider.py").is_file() or _LOADED_PRODUCT_INTEGRATION_HASH is None:
        return failure("gpu_program_incomplete")
    valid, reason = _validate_product_qualification(project_root, params=params if require_capability else None)
    if not valid:
        return failure(*reason)
    try:
        _load_provider_class()
    except Exception as exc:
        logger.info("GPU provider import preflight failed: %s", exc)
        return failure("gpu_program_incomplete")
    if require_capability and params.subpixel_method == "icgn" and not _icgn_sampling_matches(params.icgn_interp):
        return failure("sampling_mismatch", {"interp": str(params.icgn_interp)})
    return GPUPreflightStatus(True, tr("GPU用の実行環境とGPUを確認しました。"), runtime_python=str(candidates[0]), project_root=str(project_root))


def probe_gpu_runtime(params: DICParameters, *, is_cancelled=None, require_capability=True) -> GPUPreflightStatus:
    _raise_if_cancelled(is_cancelled)
    status = _static_gpu_status(params, require_capability=require_capability)
    if not status.available:
        return status
    return _probe_runtime_candidate(Path(status.runtime_python), _project_root(params), is_cancelled=is_cancelled)


def _probe_gpu_runtime_with_cancellation(
    params: DICParameters,
    is_cancelled: Optional[Callable[[], bool]],
) -> GPUPreflightStatus:
    try:
        return probe_gpu_runtime(
            params,
            is_cancelled=is_cancelled,
        )
    except TypeError as exc:
        # Support injected probes with the signature probe(params).
        message = str(exc)
        if "is_cancelled" not in message or "unexpected" not in message:
            raise
        return probe_gpu_runtime(params)





def _icgn_sampling_matches(interpolation: str) -> bool:
    """Return whether this process's SciPy sampler equals the GPU one.

    The GPU IC-GN reproduces ``remap_emulation`` bit for bit; the probe
    (``src.gpu.sampling_probe``) checks that the product's own SciPy
    produce the same samples.  Any failure counts as a mismatch.
    """

    try:
        from src.gpu import sampling_probe

        truth = sampling_probe.probe_sampling_truth()
        return bool(truth.supports(interpolation))
    except Exception as exc:
        logger.info("GPU IC-GN sampling probe failed: %s", exc)
        return False


def _unsupported_setting_reasons(
    params: DICParameters,
    reference: np.ndarray,
    frame_count: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Return ordered setting keys and details, without inspecting qualification."""
    reasons: List[Tuple[str, Dict[str, Any]]] = []
    if params.method != "TplMatch":
        reasons.append(("setting_method", {"method": str(params.method)}))
    progressive_config = progressive_subset_config_from_params(params)
    # These combinations are invalid for the CPU algorithm as well. They must
    # not become available merely because the GPU accepts reference updates.
    # With the incremental initial guess alone, progressive analysis is decided
    # by its own capability key (gpu_capability_key).
    if progressive_config.enabled and (params.update_reference or params.adaptive_reference
                                      or params.global_motion_comp):
        reasons.append(("setting_progressive", {}))
    if params.update_reference and params.subpixel_method != "icgn":
        reasons.append(("setting_subpixel", {}))
    if params.subpixel_method not in ("parabola", "gaussian", "icgn"):
        reasons.append(("setting_subpixel", {}))
    if params.subpixel_method == "icgn":
        if params.icgn_interp not in _QUALIFIED_ICGN_INTERPOLATIONS:
            reasons.append(("setting_icgn_interp", {"interp": str(params.icgn_interp)}))
        if params.icgn_fallback not in ("nan", "parabola"):
            reasons.append(("setting_icgn_fallback", {}))

        def number(value: Any) -> float:
            if isinstance(value, (bool, np.bool_)):
                return math.nan
            try:
                return float(value)
            except (TypeError, ValueError, OverflowError):
                return math.nan

        max_iter = params.icgn_max_iter
        tol = number(params.icgn_conv_tol)
        zncc = number(params.icgn_reject_zncc)
        max_dev = number(params.icgn_seed_retry_max_dev)
        if not (
            not isinstance(max_iter, (bool, np.bool_))
            and isinstance(max_iter, (int, np.integer))
            and 1 <= int(max_iter) <= _ICGN_MAX_ITER_LIMIT
            and math.isfinite(tol) and tol > 0.0
            and math.isfinite(zncc) and -1.0 <= zncc <= 1.0
            and isinstance(params.icgn_seed_retry, (bool, np.bool_))
            and math.isfinite(max_dev) and max_dev >= 0.0
            and str(getattr(params, "icgn_shape", "affine")) in ("affine", "quadratic")
        ):
            reasons.append(("setting_icgn_values", {}))
    if str(_execution_settings(params).get("numerical_mode", "fast")) != "fast":
        reasons.append(("setting_numerical_mode", {}))
    image = np.asarray(reference)
    if str(image.dtype) not in GPU_INPUT_DTYPES:
        reasons.append(("input_dtype", {"dtype": str(image.dtype)}))
    if image.ndim not in (2, 3):
        reasons.append(("input_shape", {}))
    # Large windows use bounded batches of device-global workspace. Shared
    # memory sizing remains available for diagnostics, not as a CPU fallback.
    if isinstance(frame_count, (bool, np.bool_)) or not isinstance(frame_count, (int, np.integer)) or int(frame_count) < 1:
        reasons.append(("no_frames", {}))
    return reasons


def _icgn_sampling_reasons(params: DICParameters) -> List[Tuple[str, Dict[str, Any]]]:
    if params.subpixel_method == "icgn" and not _icgn_sampling_matches(params.icgn_interp):
        return [("sampling_mismatch", {"interp": str(params.icgn_interp)})]
    return []


def _unsupported_reasons(params: DICParameters, reference: np.ndarray, frame_count: int) -> List[Tuple[str, Dict[str, Any]]]:
    reasons = _unsupported_setting_reasons(params, reference, frame_count)
    return reasons if reasons else _icgn_sampling_reasons(params)





def _estimated_subset_count(
    params: DICParameters,
    reference: np.ndarray,
    roi,
) -> int:
    image = np.asarray(reference)
    if image.ndim not in (2, 3):
        return 0
    height, width = image.shape[:2]
    try:
        rx, ry, rw, rh = roi if roi is not None else (0, 0, width, height)
        rx, ry, rw, rh = (int(rx), int(ry), int(rw), int(rh))
        half = int(params.subset_size) // 2
        step = int(params.step_size)
    except (TypeError, ValueError, OverflowError):
        return 0
    if step < 1:
        return 0
    start_y = max(half, ry + half)
    end_y = min(height - half, ry + rh - half)
    start_x = max(half, rx + half)
    end_x = min(width - half, rx + rw - half)
    if start_y >= end_y or start_x >= end_x:
        return 0
    rows = (end_y - start_y + step - 1) // step
    columns = (end_x - start_x + step - 1) // step
    return max(0, int(rows * columns))


def _auto_min_point_frames(params: DICParameters) -> int:
    raw = _execution_settings(params).get(
        "auto_min_point_frames", _DEFAULT_AUTO_MIN_POINT_FRAMES
    )
    if isinstance(raw, bool):
        return _DEFAULT_AUTO_MIN_POINT_FRAMES
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return _DEFAULT_AUTO_MIN_POINT_FRAMES
    return max(0, value)


def plan_gpu_execution(
    params: DICParameters,
    reference: np.ndarray,
    roi,
    frame_count: int,
    mode: Optional[str] = None,
    *,
    prevalidated_gpu_plan: Optional[GPUExecutionPlan] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> GPUExecutionPlan:
    """Choose CPU or GPU without constructing an analysis engine.

    ``roi`` is the analysis rectangle (x, y, width, height) in pixels, or
    ``None`` for the full image. It sets the subset-count estimate used by
    automatic mode; ``DICEngine`` validates the actual analysis grid.
    """

    _raise_if_cancelled(is_cancelled)
    requested = get_mode(params) if mode is None else _parse_mode(mode)
    threads = _fused_threads(params)
    count = int(frame_count) if not isinstance(frame_count, bool) else 0
    if requested == "cpu":
        return GPUExecutionPlan(
            requested_mode=requested,
            backend="cpu",
            reason=gpu_reason_body("cpu_requested", {}),
            reason_key="cpu_requested",
            reason_code="cpu_requested",
            frame_count=count,
            fused_threads=threads,
        )

    if requested == "auto" and not any(p.is_file() for p in _runtime_candidates(_project_root(params))):
        return GPUExecutionPlan(requested, "cpu", gpu_reason_text("gpu_runtime_missing", {}), reason_code="preflight_unavailable", frame_count=count, fused_threads=threads, reason_key="gpu_runtime_missing")
    unsupported = _unsupported_setting_reasons(params, reference, frame_count)
    if unsupported:
        key, detail = unsupported[0]
        detail = {**detail, "all_keys": [key for key, _ in unsupported]}
        if requested == "required":
            raise GPURequiredUnavailableError(tr("{reason} GPU必須のため解析を開始しません。").format(reason=gpu_reason_body(key, detail)), execution_meta={"plan_reason_key": key, "plan_reason_detail": detail})
        return GPUExecutionPlan(requested, "cpu", gpu_reason_text(key, detail), reason_code="unsupported_configuration", frame_count=count, fused_threads=threads, reason_key=key, reason_detail=detail)

    if requested == "auto":
        point_frames = _estimated_subset_count(
            params, reference, roi
        ) * max(0, count)
        minimum = _auto_min_point_frames(params)
        if point_frames < minimum:
            return GPUExecutionPlan(
                requested_mode=requested,
                backend="cpu",
                reason=gpu_reason_text("small_workload", {}),
                reason_key="small_workload",
                reason_code="auto_small_workload",
                frame_count=count,
                fused_threads=threads,
            )

    if prevalidated_gpu_plan is None:
        preflight = _probe_gpu_runtime_with_cancellation(
            params,
            is_cancelled,
        )
    else:
        # Batch scheduling performs one live device probe before deciding
        # between CPU process parallelism and exclusive GPU ownership.  A real
        # job still reaches every static/configuration/workload check above,
        # then may reuse only that successful availability result.  Engine
        # construction revalidates the qualification record and the worker
        # performs its own runtime-fingerprint handshake.
        candidate = prevalidated_gpu_plan
        if (
            not isinstance(candidate, GPUExecutionPlan)
            or candidate.requested_mode != requested
            or candidate.backend != "gpu"
            or candidate.reason_code != "gpu_preflight_ready"
            or candidate.fused_threads != threads
            or not isinstance(candidate.runtime_python, str)
            or not candidate.runtime_python
        ):
            raise GPUConfigurationError(
                tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度解析を開始し、続く場合はログを添えて報告してください。"
                )
            )
        preflight = _static_gpu_status(params)
        if preflight.available:
            preflight = replace(preflight, runtime_python=candidate.runtime_python)
    if not preflight.available:
        key, detail = preflight.reason_key, dict(preflight.reason_detail)
        if key == "gpu_probe_timeout":
            # A slow availability check is not proof that GPU calculation is
            # impossible.  Do not silently turn a long GPU job into a CPU job.
            error_type = GPURequiredUnavailableError if requested == "required" else GPUExecutionError
            raise error_type(gpu_reason_body(key, detail), execution_meta={
                "plan_reason_key": key, "plan_reason_detail": detail,
            })
        if requested == "required":
            raise GPURequiredUnavailableError(tr("{reason} GPU必須のため解析を開始しません。").format(reason=gpu_reason_body(key, detail)), execution_meta={"plan_reason_key": key, "plan_reason_detail": detail})
        return GPUExecutionPlan(requested, "cpu", gpu_reason_text(key, detail), reason_code="preflight_unavailable", frame_count=count, fused_threads=threads, reason_key=key, reason_detail=detail)
    return GPUExecutionPlan(
        requested_mode=requested,
        backend="gpu",
        reason=tr("対応条件とGPU用の実行環境を確認しました。"),
        reason_code="gpu_preflight_ready",
        frame_count=count,
        fused_threads=threads,
        runtime_python=preflight.runtime_python,
    )


def _cpu_parameters(params: DICParameters) -> DICParameters:
    """Clone parameters and clear the unused ``use_gpu`` compatibility field."""

    return replace(
        params,
        use_gpu=False,
        extra=dict(params.extra),
    )


def create_gpu_engine(
    params: DICParameters,
    frame_count: int,
    *,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> DICEngine:
    """Create a product engine backed by the bundled isolated GPU provider."""

    settings = _execution_settings(params)
    project_root = _project_root(params)
    qualification_payload, qualification_reason = _qualified_product_snapshot(
        project_root, params
    )
    if qualification_payload is None:
        raise GPURequiredUnavailableError(gpu_reason_body(*qualification_reason), execution_meta={"plan_reason_key": qualification_reason[0], "plan_reason_detail": qualification_reason[1]})
    expected_runtime_fingerprint = _qualified_runtime_fingerprint(
        qualification_payload
    )
    provider_class = _load_provider_class()
    timeout = settings.get("timeout_s", 60.0)
    try:
        timeout_s = float(timeout)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GPUConfigurationError(
            tr("GPUの待ち時間設定が不正です。")
        ) from exc
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise GPUConfigurationError(tr("GPUの待ち時間設定が不正です。"))
    provider = provider_class(
        frame_count=int(frame_count),
        numerical_mode=str(settings.get("numerical_mode", "fast")),
        fused_threads=_fused_threads(params),
        timeout_s=timeout_s,
        project_root=project_root,
        expected_runtime_fingerprint=expected_runtime_fingerprint,
        cancellation_check=is_cancelled,
    )
    return DICEngine(
        _cpu_parameters(params),
        zncc_provider=provider,
    )


def _new_cpu_engine(
    engine_factory: Callable[..., DICEngine],
    params: DICParameters,
) -> DICEngine:
    return engine_factory(_cpu_parameters(params))


def _new_gpu_engine(
    gpu_engine_factory: Callable[..., DICEngine],
    params: DICParameters,
    frame_count: int,
    is_cancelled: Optional[Callable[[], bool]],
) -> DICEngine:
    try:
        return gpu_engine_factory(
            params,
            int(frame_count),
            is_cancelled=is_cancelled,
        )
    except TypeError as exc:
        # Support injected factories with the signature factory(params, count).
        message = str(exc)
        if "is_cancelled" not in message or "unexpected" not in message:
            raise
        return gpu_engine_factory(params, int(frame_count))


def _close_cpu_engine(engine: Optional[DICEngine], meta: Dict[str, Any]) -> None:
    """Release CPU resources without replacing completed results or the primary error."""
    try:
        _close_engine(engine)
    except Exception as exc:
        meta["cpu_cleanup_failure_type"] = type(exc).__name__
        meta["cleanup_warning"] = tr("解析は完了しましたが、CPUの終了処理に失敗しました。アプリを再起動してください。")
        logger.warning("CPU resource cleanup failed: %s", exc, exc_info=True)


def _close_engine(engine: Optional[DICEngine]) -> None:
    if engine is not None:
        engine.close()


def _run_complete_sequence(
    engine: DICEngine,
    reference: np.ndarray,
    roi,
    frames_factory: Callable[[], Iterable[np.ndarray]],
    frame_count: int,
    is_cancelled: Optional[Callable[[], bool]],
    progress_cb: Optional[Callable[[int, int], None]],
    result_sink: Optional[List[DICResult]] = None,
    report_initial_progress: bool = True,
    allow_short_sequence: bool = False,
    prepared_global_motion: Optional[Sequence[np.ndarray | GlobalMotionEstimate]] = None,
) -> List[DICResult]:
    from .cpu_point_execution import CPUPointCancelled

    if is_cancelled is not None and is_cancelled():
        raise GPUExecutionCancelledError(tr("解析を中止しました。"))
    set_cancel = getattr(engine, "set_cancellation_check", None)
    if callable(set_cancel):
        set_cancel(is_cancelled)
    engine.set_reference_image(reference, roi)
    results: List[DICResult] = result_sink if result_sink is not None else []
    results.clear()
    if progress_cb is not None and report_initial_progress:
        progress_cb(0, frame_count)
    for frame in frames_factory():
        if is_cancelled is not None and is_cancelled():
            raise GPUExecutionCancelledError(tr("解析を中止しました。"))
        if len(results) >= frame_count:
            raise GPUSequenceDataError(
                tr("解析画像の数が予定より多いため、結果を確定できません。")
            )
        if prepared_global_motion is not None and len(results) >= len(prepared_global_motion):
            raise GPUSequenceDataError(
                tr("解析画像の数が予定と一致しないため、結果を確定できません。")
            )
        try:
            result = engine.process_frame(frame, **(
                {"global_motion_transform": prepared_global_motion[len(results)]}
                if prepared_global_motion is not None else {}))
        except CPUPointCancelled as exc:
            # CPU workers can observe a stop inside a frame after automatic
            # GPU fallback. Preserve cancellation instead of classifying it as
            # a CPU computation failure; other InterruptedErrors stay distinct.
            raise GPUExecutionCancelledError(tr("解析を中止しました。")) from exc
        # A stop request can arrive while a long CPU/GPU frame call is still
        # running.  Do not publish that just-finished frame after cancellation.
        if is_cancelled is not None and is_cancelled():
            raise GPUExecutionCancelledError(tr("解析を中止しました。"))
        results.append(result)
        # Keep the current result owned only by the private sequence list.
        # If the next frame raises, its traceback must not retain a second
        # reference after that list is discarded for an automatic CPU retry.
        del result
        if progress_cb is not None:
            progress_cb(len(results), frame_count)
    if is_cancelled is not None and is_cancelled():
        raise GPUExecutionCancelledError(tr("解析を中止しました。"))
    actual_count = len(results)
    short_video_prefix = bool(allow_short_sequence) and (
        is_acceptable_video_frame_count_shortfall(actual_count, frame_count)
    )
    if actual_count != frame_count and not short_video_prefix:
        raise GPUSequenceDataError(
            tr("解析画像の数が予定と一致しないため、結果を確定できません。")
        )
    return results


def _fallback_reason(exc: BaseException, discarded: int):
    chain = []
    current = exc
    for _ in range(8):
        if current is None or any(current is old for old in chain):
            break
        chain.append(current)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    if any(type(e).__name__ == "GPUDeviceBusyError" for e in chain):
        return "gpu_busy", {}
    if any(type(e).__name__ == "GPUWorkerRuntimeMismatchError" for e in chain):
        return "gpu_runtime_mismatch", {}
    if isinstance(exc, GPURequiredUnavailableError) and exc.execution_meta.get("plan_reason_key"):
        return exc.execution_meta["plan_reason_key"], dict(exc.execution_meta.get("plan_reason_detail", {}))
    if any(getattr(e, "worker_error_code", None) == "low_texture_frame" for e in chain):
        return "low_texture_frame", {"frame": discarded + 1}
    if any(getattr(e, "worker_error_code", None) == "constant_template_roundoff" for e in chain):
        return "constant_template_roundoff", {"frame": discarded + 1}
    if any(getattr(e, "worker_error_type", None) == "ZNCCCapacityError" for e in chain):
        return "gpu_capacity", {}
    if any(getattr(e, "worker_error_code", None) == "out_of_memory" or "OutOfMemoryError" in str(e) for e in chain):
        return "gpu_memory", {}
    return ("gpu_start_failed", {}) if discarded == 0 else ("gpu_failed_midrun", {"frame": discarded + 1})


def _base_execution_meta(plan: GPUExecutionPlan, params: DICParameters) -> Dict[str, Any]:
    return {
        "schema_version": GPU_EXECUTION_SCHEMA_VERSION,
        "requested_mode": plan.requested_mode,
        "planned_backend": plan.backend,
        "actual_backend": None,
        "plan_reason": plan.reason,
        "plan_reason_key": plan.reason_key,
        "plan_reason_detail": dict(plan.reason_detail),
        "fallback_reason_key": "",
        "fallback_reason_detail": {},
        "capability_key": gpu_capability_key(params),
        "reason_code": plan.reason_code,
        "frame_count": plan.frame_count,
        "processed_frames": 0,
        "gpu_attempted": False,
        "cpu_fallback": False,
        "discarded_gpu_frames": 0,
        "partial_results_published": False,
        "completed": False,
        "provider_record": {},
    }


def _mark_sequence_completed(
    meta: Dict[str, Any],
    results: List[DICResult],
    expected: int,
    *,
    allow_short_sequence: bool,
) -> None:
    """Record an exact completion or an accepted video shortfall of one or more frames."""

    actual = len(results)
    if actual != int(expected) and not (
        bool(allow_short_sequence)
        and is_acceptable_video_frame_count_shortfall(actual, expected)
    ):
        raise GPUSequenceDataError(
            tr("解析画像の数が予定と一致しないため、結果を確定できません。")
        )
    meta.update({
        "processed_frames": actual,
        "completed": True,
        "frame_count_is_estimate": bool(allow_short_sequence),
        "frame_count_shortfall": max(0, int(expected) - actual),
    })
    if actual < int(expected):
        meta["partial_results_published"] = True
        meta["frame_count_warning"] = video_frame_count_shortfall_warning(
            actual, expected
        )


def _validate_prevalidated_plan(
    plan: GPUExecutionPlan,
    params: DICParameters,
    reference: np.ndarray,
    roi,
    frame_count: int,
) -> GPUExecutionPlan:
    """Recheck a caller-resolved plan without repeating the live GPU probe.

    GUI orchestration resolves the plan immediately before execution so it can
    choose CPU process parallelism or exclusive GPU ownership.  Reusing that
    immutable plan avoids starting the isolated CUDA probe twice for one
    logical attempt.  Safety-relevant inputs are still checked here, while
    ``create_gpu_engine`` revalidates the qualification record and the worker
    performs its own runtime-fingerprint handshake.
    """

    if not isinstance(plan, GPUExecutionPlan):
        raise GPUConfigurationError(
            tr(
                "計算装置の準備を完了できませんでした。\n"
                "もう一度解析を開始し、続く場合はログを添えて報告してください。"
            )
        )
    count = int(frame_count) if not isinstance(frame_count, bool) else 0
    if (
        plan.requested_mode != get_mode(params)
        or plan.backend not in {"cpu", "gpu"}
        or plan.frame_count != count
        or plan.fused_threads != _fused_threads(params)
        or (plan.requested_mode == "cpu" and plan.backend != "cpu")
        or (plan.requested_mode == "required" and plan.backend != "gpu")
    ):
        raise GPUConfigurationError(
            tr(
                "計算装置の準備を完了できませんでした。\n"
                "もう一度解析を開始し、続く場合はログを添えて報告してください。"
            )
        )
    if plan.backend == "gpu":
        unsupported = _unsupported_reasons(params, reference, frame_count)
        if unsupported:
            raise GPUConfigurationError(
                tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度解析を開始し、続く場合はログを添えて報告してください。"
                )
            )
        if plan.requested_mode == "auto":
            point_frames = _estimated_subset_count(
                params, reference, roi
            ) * max(0, count)
            if point_frames < _auto_min_point_frames(params):
                raise GPUConfigurationError(
                    tr("解析量が変わったため、計算装置をもう一度選び直します。解析を再開してください。")
                )
        if not isinstance(plan.runtime_python, str) or not plan.runtime_python:
            raise GPUConfigurationError(
                tr(
                    "計算装置の準備を完了できませんでした。\n"
                    "もう一度解析を開始し、続く場合はログを添えて報告してください。"
                )
            )
    return plan


def execute_frame_sequence(
    params: DICParameters,
    reference: np.ndarray,
    roi,
    frames_factory: Callable[[], Iterable[np.ndarray]],
    frame_count: int,
    is_cancelled: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    phase_cb: Optional[Callable[[str], None]] = None,
    engine_factory: Callable[..., DICEngine] = DICEngine,
    gpu_engine_factory: Callable[[DICParameters, int], DICEngine] = create_gpu_engine,
    cpu_retry_runner: Optional[Callable[[], Iterable[DICResult]]] = None,
    prevalidated_plan: Optional[GPUExecutionPlan] = None,
    allow_short_sequence: bool = False,
    prepared_global_motion: Optional[Sequence[np.ndarray | GlobalMotionEstimate]] = None,
) -> GPUExecutionOutcome:
    """Execute a complete sequence under cpu/auto/required policy.

    Automatic mode discards unfinished GPU results and retries from the
    first frame on the CPU. It uses ``cpu_retry_runner`` when supplied;
    otherwise, or if that runner fails, it creates a CPU engine and calls
    ``frames_factory`` again. Cancellation and ``GPUSequenceDataError`` stop
    the analysis without a CPU retry. GPU-required mode never switches devices.

    ``frames_factory`` must return a fresh iterable starting at the first
    frame on every call. ``cpu_retry_runner`` must return that same complete
    sequence of results. A GPU cleanup failure after sequence completion is
    recorded as a warning while retaining the results. With
    ``allow_short_sequence=True``, natural exhaustion one or more frames before
    an estimated video count is accepted when at least one result exists.

    ``prepared_global_motion`` follows the analysis targets from
    ``frames_factory``: element zero belongs to its first returned frame, with
    the ordinary reference image already excluded. Keep this sequence reusable
    for CPU retries, preserving GlobalMotionEstimate acceptance states. Its
    length may be shorter than an estimated video count; every decoded target
    must still have a matching estimate. A supplied ``cpu_retry_runner`` must
    reuse these same estimates in the same target order.
    """

    plan = (
        plan_gpu_execution(
            params,
            reference,
            roi,
            frame_count,
            is_cancelled=is_cancelled,
        )
        if prevalidated_plan is None
        else _validate_prevalidated_plan(
            prevalidated_plan, params, reference, roi, frame_count
        )
    )
    if is_cancelled is not None and is_cancelled():
        raise GPUExecutionCancelledError(tr("解析を中止しました。"))
    meta = _base_execution_meta(plan, params)

    if plan.backend == "cpu":
        cpu_engine: Optional[DICEngine] = None
        try:
            cpu_engine = _new_cpu_engine(engine_factory, params)
            results = _run_complete_sequence(
                cpu_engine,
                reference,
                roi,
                frames_factory,
                int(frame_count),
                is_cancelled,
                progress_cb,
                allow_short_sequence=allow_short_sequence,
                **({"prepared_global_motion": prepared_global_motion}
                   if prepared_global_motion is not None else {}),
            )
            _close_cpu_engine(cpu_engine, meta)
            cpu_engine = None
        except GPUExecutionCancelledError:
            raise
        except Exception as cpu_exc:
            meta.update({
                "actual_backend": "cpu",
                "processed_frames": 0,
                "completed": False,
                "cpu_failure_type": type(cpu_exc).__name__,
            })
            raise GPUExecutionError(
                tr(
                    "CPUで解析を完了できませんでした。入力と解析設定を確認してください。"
                ),
                execution_meta=meta,
            ) from cpu_exc
        finally:
            if cpu_engine is not None:
                _close_cpu_engine(cpu_engine, meta)
        meta["actual_backend"] = "cpu"
        _mark_sequence_completed(
            meta,
            results,
            int(frame_count),
            allow_short_sequence=allow_short_sequence,
        )
        return GPUExecutionOutcome(results=results, execution_meta=meta)

    gpu_engine: Optional[DICEngine] = None
    gpu_results: List[DICResult] = []
    gpu_failed = False
    meta["gpu_attempted"] = True
    try:
        gpu_engine = _new_gpu_engine(
            gpu_engine_factory,
            params,
            int(frame_count),
            is_cancelled,
        )
        gpu_results = _run_complete_sequence(
            gpu_engine,
            reference,
            roi,
            frames_factory,
            int(frame_count),
            is_cancelled,
            progress_cb,
            gpu_results,
            allow_short_sequence=allow_short_sequence,
            **({"prepared_global_motion": prepared_global_motion}
               if prepared_global_motion is not None else {}),
        )
    except GPUExecutionCancelledError:
        if gpu_engine is not None:
            try:
                _close_engine(gpu_engine)
            except Exception as close_exc:
                # A cleanup failure must not turn a user cancellation into an
                # ordinary GPU error or trigger automatic CPU execution.
                logger.warning(
                    "GPU engine cleanup failed after cancellation: %s",
                    close_exc,
                )
        raise
    except Exception as exc:
        if (
            type(exc).__name__ == "GPUWorkerCancelledError"
            or (is_cancelled is not None and bool(is_cancelled()))
        ):
            if progress_cb is not None:
                progress_cb(0, int(frame_count))
            if gpu_engine is not None:
                try:
                    _close_engine(gpu_engine)
                except Exception as close_exc:
                    logger.warning(
                        "GPU engine cleanup failed after cancellation: %s",
                        close_exc,
                    )
            raise GPUExecutionCancelledError(
                tr("解析を中止しました。")
            ) from exc
        if gpu_engine is not None:
            try:
                meta["provider_record"] = dict(
                    getattr(gpu_engine, "execution_record", {}) or {}
                )
            except Exception:
                meta["provider_record"] = {}
            try:
                _close_engine(gpu_engine)
            except Exception as close_exc:
                logger.warning("GPU engine cleanup also failed: %s", close_exc)
        discarded_gpu_frames = len(gpu_results)
        meta["discarded_gpu_frames"] = discarded_gpu_frames
        if (
            isinstance(exc, GPUSequenceDataError)
        ):
            # The decoded input does not match the planned sequence, so a
            # CPU rerun from frame zero would fail the same way.  In both
            # automatic and required modes, re-raise the data error without
            # recording a GPU device failure or falling back to the CPU.
            meta["actual_backend"] = "gpu"
            meta["data_failure_type"] = type(exc).__name__
            gpu_results.clear()
            exc.execution_meta = {**meta, **exc.execution_meta}
            raise
        meta["gpu_failure_type"] = type(exc).__name__
        runtime_mismatch = (
            type(exc).__name__ == "GPUWorkerRuntimeMismatchError"
        )
        if plan.requested_mode == "required":
            meta["actual_backend"] = "gpu"
            if runtime_mismatch:
                required_reason = tr(
                    "GPU用実行環境の版が製品と一致しません。setup.batを再実行してください。"
                )
            elif isinstance(exc, GPURequiredUnavailableError):
                required_reason = str(exc)
            else:
                reason_key, reason_detail = _fallback_reason(
                    exc, discarded_gpu_frames
                )
                reason_body = gpu_reason_body(reason_key, reason_detail)
                required_reason = (
                    tr("GPU必須のため停止: {reason}").format(reason=reason_body)
                    if reason_body
                    else tr(
                        "GPUで解析を完了できませんでした。GPU必須のためCPUへ切り替えません。"
                    )
                )
            raise GPUExecutionError(
                required_reason,
                execution_meta=meta,
            ) from exc

        logger.warning(
            "Explicit GPU sequence failed; discarding %d frame(s): %s",
            discarded_gpu_frames,
            exc,
        )
        # Automatic mode records only the failure type and user-facing reason;
        # it does not expose the exception.  Break the traceback reference now
        # so the failed sequence frame cannot retain its last large result.
        exc.__traceback__ = None
        # Release the failed attempt before allocating a full CPU result
        # sequence.  A late GPU failure must not nearly double peak result
        # memory during the frame-zero retry.
        gpu_results.clear()
        meta["cpu_fallback"] = True
        key, detail = _fallback_reason(exc, discarded_gpu_frames)
        meta["fallback_reason_key"] = key
        meta["fallback_reason_detail"] = detail
        meta["fallback_reason"] = gpu_reason_text(key, detail)
        gpu_failed = True
    else:
        # The sequence has completed. A worker-shutdown failure is reported
        # separately so completed results remain available without a CPU rerun.
        try:
            meta["provider_record"] = dict(
                getattr(gpu_engine, "execution_record", {}) or {}
            )
        except Exception as record_exc:
            logger.warning(
                "GPU execution record could not be collected: %s",
                record_exc,
            )
            meta["provider_record"] = {}
            meta["gpu_record_failure_type"] = type(record_exc).__name__
        try:
            _close_engine(gpu_engine)
        except Exception as close_exc:
            logger.warning(
                "GPU engine cleanup failed after completed sequence: %s",
                close_exc,
            )
            meta["gpu_cleanup_failure_type"] = type(close_exc).__name__
            meta["cleanup_warning"] = tr(
                "GPUでの解析結果は正常に確定しましたが、GPUワーカーの終了処理で問題が発生しました。次の解析ではGPUを再起動します。"
            )
        finally:
            gpu_engine = None

    if gpu_failed:
        # Run outside the exception handler.  Otherwise the caught exception's
        # traceback retains _run_complete_sequence locals, including the last
        # large GPU result, even after the public result list is cleared.
        # Reset the progress to zero before checking a pending stop. If
        # the user cancels at the same instant as the GPU failure, discarded
        # GPU frames must not remain as the final displayed progress.
        if progress_cb is not None:
            progress_cb(0, int(frame_count))
        if is_cancelled is not None and is_cancelled():
            raise GPUExecutionCancelledError(tr("解析を中止しました。"))
        if phase_cb is not None:
            phase_cb(
                tr("GPU結果を破棄し、CPUで先頭から再実行中です…")
                if int(meta.get("discarded_gpu_frames", 0)) > 0
                else tr("GPUを利用できなかったため、CPUで解析を開始します…")
            )
        cpu_engine = None
        try:
            if cpu_retry_runner is not None:
                try:
                    cpu_results = list(cpu_retry_runner())
                except GPUExecutionCancelledError:
                    raise
                except Exception as parallel_exc:
                    logger.warning(
                        "Parallel CPU retry failed; switching to sequential CPU: %s",
                        parallel_exc,
                    )
                    meta["cpu_parallel_retry_failure_type"] = type(
                        parallel_exc
                    ).__name__
                    if phase_cb is not None:
                        phase_cb(tr(
                            "CPUの並列実行を開始できなかったため、逐次実行へ切り替えます…"
                        ))
                    if progress_cb is not None:
                        progress_cb(0, int(frame_count))
                    cpu_engine = _new_cpu_engine(engine_factory, params)
                    cpu_results = _run_complete_sequence(
                        cpu_engine,
                        reference,
                        roi,
                        frames_factory,
                        int(frame_count),
                        is_cancelled,
                        progress_cb,
                        report_initial_progress=False,
                        allow_short_sequence=allow_short_sequence,
                        **({"prepared_global_motion": prepared_global_motion}
                           if prepared_global_motion is not None else {}),
                    )
                    _close_cpu_engine(cpu_engine, meta)
                    cpu_engine = None
            else:
                cpu_engine = _new_cpu_engine(engine_factory, params)
                cpu_results = _run_complete_sequence(
                    cpu_engine,
                    reference,
                    roi,
                    frames_factory,
                    int(frame_count),
                    is_cancelled,
                    progress_cb,
                    report_initial_progress=False,
                    allow_short_sequence=allow_short_sequence,
                    **({"prepared_global_motion": prepared_global_motion}
                       if prepared_global_motion is not None else {}),
                )
                _close_cpu_engine(cpu_engine, meta)
                cpu_engine = None
            actual_count = len(cpu_results)
            short_video_prefix = bool(allow_short_sequence) and (
                is_acceptable_video_frame_count_shortfall(
                    actual_count, frame_count
                )
            )
            if actual_count != int(frame_count) and not short_video_prefix:
                raise GPUExecutionError(tr(
                    "解析画像の数が予定と一致しないため、結果を確定できません。"
                ))
        except GPUExecutionCancelledError:
            raise
        except Exception as cpu_exc:
            meta.update({
                "actual_backend": "cpu",
                "processed_frames": 0,
                "completed": False,
                "cpu_failure_type": type(cpu_exc).__name__,
            })
            raise GPUExecutionError(
                tr(
                    "GPU失敗後のCPU再実行も完了できませんでした。入力と解析設定を確認してください。"
                ),
                execution_meta=meta,
            ) from cpu_exc
        finally:
            if cpu_engine is not None:
                _close_cpu_engine(cpu_engine, meta)
        meta["actual_backend"] = "cpu"
        _mark_sequence_completed(
            meta,
            cpu_results,
            int(frame_count),
            allow_short_sequence=allow_short_sequence,
        )
        return GPUExecutionOutcome(results=cpu_results, execution_meta=meta)

    meta["actual_backend"] = "gpu"
    _mark_sequence_completed(
        meta,
        gpu_results,
        int(frame_count),
        allow_short_sequence=allow_short_sequence,
    )
    return GPUExecutionOutcome(results=gpu_results, execution_meta=meta)


__all__ = [
    "gpu_reason_kind", "gpu_reason_body", "gpu_reason_text",
    "gpu_capability_key", "gpu_capability_label",
    "GPUConfigurationError",
    "GPUExecutionCancelledError",
    "GPUExecutionError",
    "GPUExecutionOutcome",
    "GPUExecutionPlan",
    "GPUPreflightStatus",
    "GPURequiredUnavailableError",
    "GPUSequenceDataError",
    "create_gpu_engine",
    "execute_frame_sequence",
    "get_mode",
    "plan_gpu_execution",
    "probe_gpu_runtime",
]
