"""Create a current-source GPU qualification record after a guarded run.

Candidate creation binds the one-time session to the installed sources and
runtime. Finalization combines nineteen truth-based product comparisons, one
integer-peak audit, three repeatability checks, ten progressive comparisons
(four of them with IC-GN at several intermediate sizes, a smaller size first
appearing after a larger one),
forty-four reference-mode cases, five input/geometry/rejection groups (two
of them for the quadratic shape function only),
state-transition/protocol checks, a long stateful comparison and six
comparisons of progressive analysis combined with the incremental initial
guess (qualify_progressive_carryover.py) into ninety reports and fifty-six
capabilities distinguished by reference mode, GMC, estimator and IC-GN shape
function (affine or quadratic).
Missing evidence fails its case; malformed or stale evidence aborts publication.
Speed is reported only and is never a qualification condition.

Use qualify_product.ps1 to hold the exclusive lock, run the producers, and
remove obsolete or failed records. This CLI validates their evidence; it does
not execute the GPU tests itself. The record covers only those synthetic
cases, installed sources, software environment, and GPU device. It is not a
general measurement-accuracy guarantee or a signed attestation. At finalization
the recorder hashes each report it reads. The product later checks the source,
environment and device identity stored in the record.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import time


PRODUCT_ROOT = Path(__file__).resolve().parents[2]


def _force_sys_path_front(*roots: Path) -> None:
    def path_key(value: str) -> str:
        return os.path.normcase(os.path.realpath(os.path.abspath(value)))

    canonical = [str(root.resolve()) for root in roots]
    canonical_keys = {path_key(path) for path in canonical}
    caller_counts: dict[str, int] = {}
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            key = path_key(entry)
            caller_counts[key] = caller_counts.get(key, 0) + 1
    retained = []
    for entry in sys.path:
        if not entry:
            continue
        key = path_key(entry)
        if key in canonical_keys:
            continue
        if caller_counts.get(key, 0) > 0:
            caller_counts[key] -= 1
            continue
        retained.append(entry)
    sys.path[:] = [*canonical, *retained]


_force_sys_path_front(PRODUCT_ROOT)

from src.core.gpu_execution import (  # noqa: E402
    GPU_CAPABILITY_KEYS,
    _INSTALLATION_SCHEMA_VERSION,
    _QUALIFICATION_MATRIX_CASES,
    _QUALIFICATION_EXTRA_CASES,
    _QUALIFICATION_PROGRESSIVE_CASES,
    _QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES,
    _QUALIFICATION_QUADRATIC_CASES,
    _QUALIFICATION_STATEFUL_CASES,
    _QUALIFICATION_EXTENSION_CASES,
    _QUALIFICATION_STATE_SAFETY_CASES,
    _QUALIFICATION_CASE_CAPABILITY,
    _QUALIFICATION_SOAK_CASE,
    _collect_runtime_probe_payload,
    _current_product_environment,
    _expected_runtime_identity,
    _product_integration_hash,
    _qualification_manifest_path,
    _runtime_candidates,
    _validate_qualification_manifest_shape,
    _qualification_expected_capabilities,
)


MAX_REPORT_BYTES = 32 * 1024 * 1024
QUALIFICATION_SCHEMA_VERSION = 10
REPORT_SCHEMA_VERSION = 1
MAX_SOAK_MEMORY_GROWTH_BYTES = 1024 ** 2
MAX_INPLANE_JACOBIAN_DIFFERENCE = 5.0e-3
# Fixed qualification limits from gpu_selfcheck.py, not user-overridden CLI
# tolerances: displacement is in pixels; fractions/correlation/strain are
# dimensionless. Missing/nonfinite metrics fail, rather than being omitted.
SELFCHECK_METRIC_LIMITS = {
    "p99_displacement_difference_px": 1.0e-3,
    "max_displacement_difference_px": 0.2,
    "displacement_outlier_fraction": 1.0e-4,
    "p99_correlation_difference": 2.0e-3,
    "max_correlation_difference": 2.0e-3,
    "max_strain_difference": 5.0e-3,
    "max_inplane_jacobian_difference": MAX_INPLANE_JACOBIAN_DIFFERENCE,
}
# Fixed IC-GN limits from gpu_selfcheck.py (project policy, same units as
# above); affine gradients are dimensionless displacement derivatives.
ICGN_SELFCHECK_METRIC_LIMITS = {
    "p99_displacement_difference_px": 1.5e-2,
    "max_displacement_difference_px": 3.0e-2,
    "p99_correlation_difference": 2.0e-3,
    "max_correlation_difference": 2.0e-3,
    "max_strain_difference": 8.0e-3,
    "max_inplane_jacobian_difference": 8.0e-3,
    "max_affine_gradient_difference": 4.0e-3,
}
REQUIRED_CASE_IDS = (*_QUALIFICATION_MATRIX_CASES, *_QUALIFICATION_EXTRA_CASES)
REQUIRED_REPORT_NAMES = {f"case_{name}.json" for name in REQUIRED_CASE_IDS}
ICGN_SOAK_REPORT = "case_L-icgn.json"
# IC-GN repeatability reports and the shape function each one must use.
ICGN_SOAK_SHAPES = {"case_L-icgn.json": "affine", "case_L-icgn-quadratic.json": "quadratic"}
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _require_session_token(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(
            "qualification session token must be lowercase hexadecimal"
        )
    return value


def _finite_number(value: object, *, minimum: float, maximum: float) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and minimum <= value <= maximum
    except OverflowError:
        return False


def _cuda_device(value: object) -> bool:
    # Reject mixed CPU verification labels and incomplete CUDA device names.
    return bool(
        isinstance(value, str)
        and value.startswith("cuda:")
        and value[5:]
        and all(character in "0123456789" for character in value[5:])
    )


def _identity_matches(value: object, expected: object) -> bool:
    """Compare identity fields without equating JSON booleans and numbers."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _identity_matches(value[key], item) for key, item in expected.items()
        )
    return value == expected


def _read_json_object(path: Path) -> tuple[dict, bytes]:
    """Read one bounded JSON object without ambiguous/nonfinite evidence."""

    def reject_constant(value: str) -> None:
        raise ValueError(f"qualification JSON contains a nonfinite number: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            reject_constant(value)
        return number

    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"qualification JSON contains a duplicate key: {key}")
            result[key] = value
        return result

    with path.open("rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"qualification JSON is not a regular file: {path.name}")
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError(f"qualification JSON is too large: {path.name}")
    payload = json.loads(
        raw.decode("utf-8"), parse_constant=reject_constant,
        parse_float=finite_float, object_pairs_hook=unique_object,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"qualification JSON is not an object: {path.name}")
    return payload, raw


def _reject_link_components(path: Path, root: Path) -> None:
    resolved_root = root.resolve()
    unresolved = path.absolute()
    try:
        unresolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"qualification path is outside results: {path}"
        ) from exc
    current = unresolved
    while True:
        if current.exists() or current.is_symlink():
            info = current.lstat()
            file_attributes = int(
                getattr(info, "st_file_attributes", 0)
            )
            reparse_flag = int(
                getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
            if current.is_symlink() or (
                reparse_flag and file_attributes & reparse_flag
            ):
                raise ValueError(
                    "qualification path contains a link/reparse point: "
                    f"{current}"
                )
        if current == resolved_root:
            break
        parent = current.parent
        if parent == current:
            raise ValueError(f"qualification path escaped results: {path}")
        current = parent


def _qualification_reports_root() -> Path:
    explicit = os.environ.get("SHINARI_GPU_QUALIFICATION_REPORTS", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (
            Path(local_app_data)
            / "SHINARI-2D"
            / "gpu"
            / "qualification-reports"
        ).resolve()
    return (PRODUCT_ROOT / "work" / "gpu_qualification").resolve()


def _read_json_report(
    path: Path, *, started_at_ns: int,
) -> tuple[dict, str, str]:
    results_root = _qualification_reports_root()
    _reject_link_components(path, results_root)
    resolved = path.resolve(strict=True)
    relative = resolved.relative_to(results_root)
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"qualification report is not a regular file: {relative}")
    if info.st_mtime_ns < int(started_at_ns):
        raise ValueError(f"qualification report is stale: {relative}")
    if info.st_size > MAX_REPORT_BYTES:
        raise ValueError(f"qualification report is too large: {relative}")
    payload, raw = _read_json_object(resolved)
    return payload, hashlib.sha256(raw).hexdigest(), relative.as_posix()


def _validate_primary_report(name: str, payload: dict) -> None:
    """Retain the audit/soak GPU evidence gates; speed is not a gate."""
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != REPORT_SCHEMA_VERSION
        or payload.get("passed") is not True
        or not isinstance(payload.get("created_at"), str)
        or not payload["created_at"].strip()
    ):
        raise ValueError(f"qualification report did not pass: {name}")
    if name == "case_K.json":
        valid = (
            _cuda_device(payload.get("actual_device"))
            and type(payload.get("points")) is int
            and payload["points"] > 0
            and type(payload.get("float64_neither_matches")) is int
            and payload["float64_neither_matches"] == 0
        )
    elif name in ("case_L-parabola.json", *ICGN_SOAK_SHAPES):
        memory_growth = payload.get("memory_growth_bytes")
        valid = (
            _cuda_device(payload.get("actual_device"))
            and type(payload.get("actual_cuda_frames")) is int
            and payload["actual_cuda_frames"] == 100
            and payload.get("numerical_mode") == "fast"
            and payload.get("pure_gpu_proven") is True
            and payload.get("exact_repeat") is True
            and isinstance(memory_growth, int)
            and not isinstance(memory_growth, bool)
            and memory_growth <= MAX_SOAK_MEMORY_GROWTH_BYTES
        )
        if name in ICGN_SOAK_SHAPES:
            valid = valid and (
                _cuda_device(payload.get("icgn_actual_device"))
                and payload.get("subpixel_method") == "icgn"
                and payload.get("icgn_interp") == "bspline5"
                and payload.get("icgn_shape") == ICGN_SOAK_SHAPES[name]
                and isinstance(payload.get("case"), dict)
                and payload["case"].get("fixture_id") == "dense-speckle-icgn-v1"
                and payload["case"].get("fixture_seed") == 77
            )
    else:
        valid = False
    if not valid:
        raise ValueError(f"qualification report lacks required GPU evidence: {name}")


def _primary_report_passed(name, payload):
    # A real failed run is evidence of failure, unlike a malformed report.
    if (
        type(payload.get("schema_version")) is not int
        or payload["schema_version"] != REPORT_SCHEMA_VERSION
        or type(payload.get("passed")) is not bool
        or not isinstance(payload.get("created_at"), str)
        or not payload["created_at"].strip()
        or not isinstance(payload.get("actual_device"), str)
    ):
        raise ValueError(f"qualification report shape is invalid: {name}")
    if name == "case_K.json":
        valid_shape = all(type(payload.get(key)) is int and payload[key] >= 0 for key in ("points", "float64_neither_matches"))
    else:
        valid_shape = (
            type(payload.get("actual_cuda_frames")) is int
            and payload["actual_cuda_frames"] >= 0
            and type(payload.get("memory_growth_bytes")) is int
            and isinstance(payload.get("numerical_mode"), str)
            and type(payload.get("pure_gpu_proven")) is bool
            and type(payload.get("exact_repeat")) is bool
        )
        if name in ICGN_SOAK_SHAPES:
            valid_shape = valid_shape and all(isinstance(payload.get(key), str) for key in ("icgn_actual_device", "subpixel_method", "icgn_interp", "icgn_shape"))
    if not valid_shape:
        raise ValueError(f"qualification report shape is invalid: {name}")
    try:
        _validate_primary_report(name, payload)
    except ValueError:
        return False
    return True


def _validate_matrix_metrics_shape(metrics, failures, passed, case_id):
    # A worker exception has only the two truth values plus optional timing
    # values. Ordinary failed comparisons still carry every measured quantity.
    # Timing is diagnostic only; absent or invalid timing values become zeros.
    timing_keys = {"cpu_seconds", "gpu_seconds", "speedup"}
    truth_keys = {"truth_rmse_cpu_px", "truth_rmse_gpu_px"}
    exception_report = (
        passed is False and len(failures) == 1 and failures[0].isidentifier()
        and set(metrics) <= timing_keys | truth_keys
    )
    if exception_report:
        valid = truth_keys <= set(metrics) and all(
            _finite_number(metrics[key], minimum=0.0, maximum=0.0)
            for key in truth_keys
        )
    else:
        numeric_keys = {
            "p99_displacement_difference_px", "max_displacement_difference_px",
            "displacement_outlier_fraction", "p99_correlation_difference",
            "max_correlation_difference", "max_strain_difference",
            "max_inplane_jacobian_difference", "max_grid_difference_px",
            "max_affine_gradient_difference", *truth_keys,
        }
        boolean_keys = {
            "inplane_jacobian_shapes_equal", "inplane_jacobian_finite_masks_equal",
            "affine_gradients_compared", "valid_point_sets_equal",
            "gpu_metadata_valid", "repeated_frames_equal",
        }
        required = numeric_keys | boolean_keys | {
            "paired_valid_points", "planned_backend", "actual_backend", "cpu_fallback",
        }
        valid = required <= set(metrics)
        if valid:
            valid = (
                all(metrics[key] is None or _finite_number(metrics[key], minimum=0.0, maximum=math.inf) for key in numeric_keys)
                and all(type(metrics[key]) is bool for key in boolean_keys)
                and type(metrics["paired_valid_points"]) is int
                and metrics["paired_valid_points"] >= 0
                and all(metrics[key] is None or isinstance(metrics[key], str) for key in ("planned_backend", "actual_backend"))
                and (metrics["cpu_fallback"] is None or type(metrics["cpu_fallback"]) is bool)
            )
    if not valid:
        raise ValueError(f"matrix report metrics shape is invalid: {case_id}")


def _matrix_report_passed(case_id, payload, candidate, token):
    from scripts.gpu_selfcheck import MATRIX_CASES

    definition = next(row for row in MATRIX_CASES if row[0] == case_id)
    _, capability, image, dtype, subset, search, step = definition
    subpixel, _, interpolation = capability.partition(":")
    interpolation = interpolation or "bspline5"
    expected_case = {
        "image": image, "dtype": dtype, "subset": subset, "search": search,
        "step": step, "subpixel": subpixel, "icgn_interp": interpolation,
        "frames": 2 if case_id == "C19" else 4, "fused_threads": 512,
        "displacement_outlier_threshold_px": 5.0e-3,
    }
    case, metrics, failures = payload.get("case"), payload.get("metrics"), payload.get("failures")
    valid = (
        type(payload.get("schema_version")) is int
        and payload["schema_version"] == REPORT_SCHEMA_VERSION
        and payload.get("case_id") == case_id
        and payload.get("capability") == capability
        and type(payload.get("passed")) is bool
        and isinstance(payload.get("created_at"), str) and bool(payload["created_at"].strip())
        and payload.get("qualification_session") == token
        and all(_identity_matches(payload.get(key), candidate.get(key)) for key in (
            "product_integration_hash", "worker_identity", "product_environment", "runtime_fingerprint",
        ))
        and isinstance(case, dict)
        and all(_identity_matches(case.get(key), value) for key, value in expected_case.items())
        and type(case.get("points")) is int and case["points"] >= 0
        and isinstance(metrics, dict)
        and isinstance(failures, list) and all(isinstance(value, str) and value for value in failures)
        and payload["passed"] == (not failures)
    )
    if not valid:
        raise ValueError(f"matrix report shape or identity is invalid: {case_id}")
    _validate_matrix_metrics_shape(metrics, failures, payload["passed"], case_id)
    icgn = subpixel == "icgn"
    limits = ICGN_SELFCHECK_METRIC_LIMITS if icgn else SELFCHECK_METRIC_LIMITS
    truth_cpu, truth_gpu = metrics.get("truth_rmse_cpu_px"), metrics.get("truth_rmse_gpu_px")
    recomputed = bool(
        _cuda_device(payload.get("actual_device"))
        and payload.get("actual_algorithm") == "cupy-fused-shared"
        and payload.get("image_edge_policy") == "one_sided"
        and payload.get("cpu_fallback") is False
        and (not icgn or (
            payload.get("actual_subpixel_method") == "icgn"
            and payload.get("actual_icgn_interpolation") == interpolation
        ))
        and all(_finite_number(metrics.get(key), minimum=0.0, maximum=limit) for key, limit in limits.items())
        and _finite_number(metrics.get("max_grid_difference_px"), minimum=0.0, maximum=limits["max_displacement_difference_px"])
        and metrics.get("inplane_jacobian_shapes_equal") is True
        and metrics.get("inplane_jacobian_finite_masks_equal") is True
        and metrics.get("valid_point_sets_equal") is True
        and metrics.get("planned_backend") == "gpu"
        and metrics.get("actual_backend") == "gpu"
        and metrics.get("cpu_fallback") is False
        and metrics.get("gpu_metadata_valid") is True
        and metrics.get("repeated_frames_equal") is True
        and (not icgn or metrics.get("affine_gradients_compared") is True)
        and type(metrics.get("paired_valid_points")) is int and metrics["paired_valid_points"] > 0
        and _finite_number(truth_cpu, minimum=0.0, maximum=math.inf)
        and _finite_number(truth_gpu, minimum=0.0, maximum=0.02 if icgn else 0.10)
        and truth_gpu <= truth_cpu * 1.02
    )
    if case_id == "C19":
        # Recompute set equality from the frame identities, not boolean claims.
        left = metrics.get("candidate_switch_frames_cpu")
        right = metrics.get("candidate_switch_frames_gpu")
        def valid_fingerprint(value):
            return (isinstance(value, dict)
                    and set(value) == {"point_count", "count", "sha256"}
                    and type(value["point_count"]) is int and value["point_count"] == case["points"]
                    and type(value["count"]) is int and 6 <= value["count"] <= value["point_count"]
                    and isinstance(value["sha256"], str) and len(value["sha256"]) == 64
                    and all(c in "0123456789abcdef" for c in value["sha256"]))
        candidate_pass = (isinstance(left, list) and isinstance(right, list)
                          and len(left) == len(right) == 2
                          and all(valid_fingerprint(a) and valid_fingerprint(b) and a == b
                                  for a, b in zip(left, right)))
        recomputed = bool(recomputed and candidate_pass
                          and metrics.get("candidate_switch_sets_equal") is True
                          and metrics.get("candidate_switch_exercised") is True)
    if payload["passed"] is not recomputed:
        raise ValueError(f"matrix report pass flag disagrees with fixed limits: {case_id}")
    return recomputed


def _session_order_evidence(metrics, target):
    """P07-P10: the replayed IC-GN session order shows the case's purpose.

    The order starts with the target size, holds each size once and makes a
    smaller intermediate size after a larger one; at least one later launch
    asked for more than the session made last (see gpu_selfcheck's
    _progressive_session_order).
    """
    order = metrics.get("icgn_session_creation_order")
    intermediate = metrics.get("intermediate_subset_sizes")
    launches = metrics.get("larger_session_launches_after_smaller_creation")
    if not (isinstance(order, list) and order and all(type(size) is int for size in order)
            and isinstance(intermediate, list) and type(launches) is int):
        return False
    made = order[1:]
    return bool(
        order[0] == target and len(set(order)) == len(order)
        and intermediate == sorted(made) and len(intermediate) >= 2
        and any(later < earlier for index, earlier in enumerate(made) for later in made[index + 1:])
        and launches >= 1)


@functools.lru_cache(maxsize=1)
def _progressive_fixture_cases():
    """The progressive fixtures by case ID, built once: they are deterministic,
    and finalization reads them for every progressive report."""
    from scripts.gpu_selfcheck import _progressive_cases
    return {case["case_id"]: case for case in _progressive_cases()}


def _progressive_report_passed(case_id, payload, candidate, token):
    from scripts.gpu_selfcheck import (
        PROGRESSIVE_CASES, PROGRESSIVE_METRIC_LIMITS, PROGRESSIVE_SESSION_ORDER_CASES,
        _progressive_case_record, _progressive_cuda_proven, _progressive_required_flags,
        _progressive_unsafe_evidence, _progressive_low_texture_passed,
    )
    capability = dict(PROGRESSIVE_CASES)[case_id]
    method = capability.removeprefix("progressive:")
    shape = "quadratic" if method.startswith("quadratic:") else "affine"
    method = method.removeprefix("quadratic:")
    subpixel = method.split(":")[0]
    interpolation = method.split(":")[-1] if "icgn:" in method else "bspline5"
    fixture = _progressive_fixture_cases()[case_id]
    expected = _progressive_case_record(fixture)
    order_case = case_id in PROGRESSIVE_SESSION_ORDER_CASES
    if (
        (expected["subpixel"], expected["icgn_interp"], expected["icgn_shape"]) != (subpixel, interpolation, shape)
        or (expected["frames"], expected["dtype"], expected["subset"], expected["search"]) != (4, "uint8", 15, 15)
        or expected["step"] != (32 if order_case else 16)
    ):
        raise ValueError(f"progressive fixture differs from its capability: {case_id}")
    unsafe = None if order_case else _progressive_unsafe_evidence(fixture)
    metrics, failures = payload.get("metrics"), payload.get("failures")
    if not (
        type(payload.get("schema_version")) is int and payload["schema_version"] == REPORT_SCHEMA_VERSION
        and payload.get("case_id") == case_id and payload.get("capability") == capability
        and type(payload.get("passed")) is bool
        and isinstance(payload.get("created_at"), str) and payload["created_at"].strip()
        and payload.get("qualification_session") == token
        and all(_identity_matches(payload.get(key), candidate.get(key)) for key in (
            "product_integration_hash", "worker_identity", "product_environment", "runtime_fingerprint"))
        and _identity_matches(payload.get("case"), expected)
        and (("low_texture_fixture" not in payload and "low_texture_metrics" not in payload) if order_case
             else _identity_matches(payload.get("low_texture_fixture"), unsafe))
        and isinstance(metrics, dict) and isinstance(failures, list)
        and all(isinstance(value, str) and value for value in failures)
        and payload["passed"] == (not failures)
    ):
        raise ValueError(f"progressive report shape or identity is invalid: {case_id}")
    limits = PROGRESSIVE_METRIC_LIMITS["icgn" if subpixel == "icgn" else "zncc"]
    metadata = {"planned_backend": "gpu", "actual_backend": "gpu", "gpu_attempted": True,
                "cpu_fallback": False, "completed": True,
                "provider_record": payload.get("provider_record")}
    passed = bool(
        all(metrics.get(key) is True for key in _progressive_required_flags(fixture))
        and all(_finite_number(metrics.get(key), minimum=0.0, maximum=limit)
                for key, limit in limits.items())
        and all(_finite_number(metrics.get(key), minimum=0.0, maximum=math.inf)
                for key in ("cpu_seconds", "gpu_seconds"))
        and _progressive_cuda_proven(metadata, expected)
        and (_session_order_evidence(metrics, expected["subset"]) if order_case else (
            _progressive_low_texture_passed(payload.get("low_texture_metrics"), expected)
            and 0 < unsafe["relative_variance"] < unsafe["existing_guard_fraction"]))
    )
    if payload["passed"] is not passed:
        raise ValueError(f"progressive report pass flag disagrees with fixed limits: {case_id}")
    return passed


def _extension_report_passed(case_id, payload, candidate, token):
    from scripts.gpu_qualification.extension_contract import case_spec, metrics_pass, variant_uses_icgn, expected_frame_validity
    expected = case_spec(case_id)
    metrics, failures = payload.get("metrics"), payload.get("failures")
    if not (
        type(payload.get("schema_version")) is int and payload["schema_version"] == REPORT_SCHEMA_VERSION
        and payload.get("case_id") == case_id and type(payload.get("passed")) is bool
        and isinstance(payload.get("created_at"), str) and payload["created_at"].strip()
        and payload.get("qualification_session") == token
        and all(_identity_matches(payload.get(key), candidate.get(key)) for key in (
            "product_integration_hash", "worker_identity", "product_environment", "runtime_fingerprint"))
        and _identity_matches(payload.get("case"), expected)
        and isinstance(failures, list) and all(isinstance(v, str) and v for v in failures)
        and payload["passed"] == (not failures)
    ):
        raise ValueError(f"extension report shape or identity is invalid: {case_id}")
    variants = payload.get("variants")
    expected_names = expected.get("variants", [expected.get("capability")])
    if not isinstance(variants, list) or [v.get("name") for v in variants if isinstance(v, dict)] != expected_names:
        raise ValueError(f"extension report variants are incomplete: {case_id}")
    if any(v.get("icgn") is not variant_uses_icgn(case_id, v["name"]) for v in variants):
        raise ValueError(f"extension report solver differs from fixed fixture: {case_id}")
    passed = all(metrics_pass(v.get("metrics"), icgn=v["icgn"],
        expected_valid_frames=expected_frame_validity(case_id, v['name'])) for v in variants)
    for variant in variants:
        record = variant.get("provider_record", {})
        if case_id.startswith('E-fallback') and variant['name'].startswith('adaptive'):
            passed = passed and (variant['metrics'].get('final_lost_count') == 16
                                 and variant['metrics'].get('final_fail_max') == 3)
        passed = passed and bool(
            type(variant.get("icgn")) is bool
            and _cuda_device(record.get("last_actual_device"))
            and record.get("last_cpu_verified_subsets") == 0
            and record.get("selected_backend") == "cuda-fused"
            and record.get("image_edge_policy") == "one_sided"
        )
    if payload["passed"] is not bool(passed):
        raise ValueError(f"extension report pass flag disagrees with fixed limits: {case_id}")
    return bool(passed)


def _progressive_carryover_report_passed(case_id, payload, candidate, token):
    """Q01-Q06: progressive analysis combined with the incremental initial guess.

    The fixed case (case_spec), the variants and the identity must match;
    the pass flag is recomputed from every variant's agreement flags, limits,
    counts and final CUDA record, and from the paths the case must exercise
    (qualify_progressive_carryover.report_passes).
    """
    from scripts.gpu_qualification.qualify_progressive_carryover import case_spec, report_passes
    expected = case_spec(case_id)
    failures = payload.get("failures")
    if not (
        type(payload.get("schema_version")) is int and payload["schema_version"] == REPORT_SCHEMA_VERSION
        and payload.get("case_id") == case_id and payload.get("capability") == expected["capability"]
        and type(payload.get("passed")) is bool
        and isinstance(payload.get("created_at"), str) and payload["created_at"].strip()
        and payload.get("qualification_session") == token
        and all(_identity_matches(payload.get(key), candidate.get(key)) for key in (
            "product_integration_hash", "worker_identity", "product_environment", "runtime_fingerprint"))
        and _identity_matches(payload.get("case"), expected)
        and isinstance(payload.get("metrics"), dict)
        and isinstance(failures, list) and all(isinstance(value, str) and value for value in failures)
        and payload["passed"] == (not failures)
    ):
        raise ValueError(f"progressive carry-over report shape or identity is invalid: {case_id}")
    variants = payload.get("variants")
    if not isinstance(variants, list) or [
            variant.get("name") if isinstance(variant, dict) else None for variant in variants
    ] != expected["variants"]:
        raise ValueError(f"progressive carry-over report variants are incomplete: {case_id}")
    passed = report_passes(case_id, variants)
    if payload["passed"] is not passed:
        raise ValueError(f"progressive carry-over report pass flag disagrees with fixed limits: {case_id}")
    return passed


def _report_speed(payload):
    metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}
    if not isinstance(metrics, dict) or not all(
        _finite_number(metrics.get(key), minimum=0.0, maximum=math.inf)
        for key in ("cpu_seconds", "gpu_seconds", "speedup")
    ):
        return {"cpu_s": 0.0, "gpu_s": 0.0, "ratio": 0.0}
    return {key: float(metrics[source]) for key, source in (
        ("cpu_s", "cpu_seconds"), ("gpu_s", "gpu_seconds"), ("ratio", "speedup"),
    )}


def _read_case_reports(paths, *, candidate, token):
    expected_names = {f"case_{name}.json" for name in REQUIRED_CASE_IDS}
    if paths:
        if len(paths) != len(expected_names) or {path.name for path in paths} != expected_names:
            raise ValueError("qualification report set differs from the fixed matrix")
        by_name = {path.name: path for path in paths}
    else:
        by_name = {name: _qualification_reports_root() / name for name in expected_names}
    cases, speed = {}, {}
    for case_id in REQUIRED_CASE_IDS:
        path = by_name[f"case_{case_id}.json"]
        # Check lexical ancestry and links before treating a missing file as
        # a failed case (including broken links and unsafe parent directories).
        _reject_link_components(path, _qualification_reports_root())
        payload = None
        try:
            payload, digest, _relative = _read_json_report(
                path, started_at_ns=candidate["qualification_started_at_ns"],
            )
        except FileNotFoundError:
            digest, passed = EMPTY_SHA256, False
        else:
            if case_id in _QUALIFICATION_STATE_SAFETY_CASES:
                from scripts.gpu_qualification.qualification_stateful_contract import validate_stateful_report
                passed = validate_stateful_report(case_id, payload, candidate, token)
            elif case_id in _QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES:
                passed = _progressive_carryover_report_passed(case_id, payload, candidate, token)
            else:
                passed = _extension_report_passed(case_id, payload, candidate, token) if case_id in (*_QUALIFICATION_STATEFUL_CASES, *_QUALIFICATION_QUADRATIC_CASES, *_QUALIFICATION_EXTENSION_CASES) else (
                _progressive_report_passed(case_id, payload, candidate, token) if case_id in _QUALIFICATION_PROGRESSIVE_CASES else (
                _matrix_report_passed(case_id, payload, candidate, token)
                if case_id in _QUALIFICATION_MATRIX_CASES
                else _primary_report_passed(path.name, payload)
            ))
        cases[case_id] = {"sha256": digest, "passed": passed}
        if case_id in _QUALIFICATION_MATRIX_CASES:
            speed[case_id] = _report_speed(payload)
    return cases, speed


def _derive_capabilities(cases):
    return _qualification_expected_capabilities(cases)



def _live_runtime_fingerprint() -> dict:
    candidates = [
        candidate
        for candidate in _runtime_candidates(PRODUCT_ROOT)
        if candidate.is_file()
    ]
    if not candidates:
        raise RuntimeError("the isolated GPU runtime is missing")
    payload = _collect_runtime_probe_payload(candidates[0], PRODUCT_ROOT)
    return dict(payload["runtime_fingerprint"])


def _source_fingerprint() -> dict:
    return {
        "product_integration_hash": _product_integration_hash(PRODUCT_ROOT),
        "worker_identity": _expected_runtime_identity(PRODUCT_ROOT),
        "product_environment": _current_product_environment(),
    }


def _write_manifest(payload: dict) -> None:
    _validate_qualification_manifest_shape(payload)
    serialized = json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n"
    destination = _qualification_manifest_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", delete=False,
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
        ) as stream:
            temporary = Path(stream.name)
            stream.write(serialized)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _candidate_record(token: str, started_at_ns: int, source: dict) -> dict:
    _require_session_token(token)
    if type(started_at_ns) is not int or started_at_ns <= 0 or started_at_ns > time.time_ns():
        raise ValueError("qualification start time is invalid")
    return {
        "schema_version": QUALIFICATION_SCHEMA_VERSION,
        "passed": False, "candidate": True, "candidate_token": token,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "qualification_started_at_ns": started_at_ns,
        **source, "runtime_fingerprint": _live_runtime_fingerprint(),
        "capabilities": {key: True for key in GPU_CAPABILITY_KEYS},
        "cases": {}, "speed": {}, "duration_s": 0.0,
    }


def create_installation_candidate(token: str) -> dict:
    """Prepare the private, one-session candidate for the installation image pair."""
    started_at_ns = time.time_ns()
    candidate = _candidate_record(token, started_at_ns, _source_fingerprint())
    _write_manifest(candidate)
    return candidate


def _create_candidate(args: argparse.Namespace) -> int:
    source = _source_fingerprint()
    if source["product_integration_hash"] != args.expected_product_hash:
        raise RuntimeError("product source changed during qualification")
    if source["worker_identity"].get("source_hash") != args.expected_worker_source_hash:
        raise RuntimeError("GPU worker source changed during qualification")
    manifest = _candidate_record(args.candidate_token, args.started_at_ns, source)
    _write_manifest(manifest)
    print(f"candidate qualification record: {_qualification_manifest_path()}")
    return 0


def _checked_candidate(token: str) -> dict:
    _require_session_token(token)
    candidate, _raw = _read_json_object(_qualification_manifest_path())
    record_kind = _validate_qualification_manifest_shape(candidate)
    if not (
        record_kind == "candidate"
        and candidate.get("candidate_token") == token
        and candidate["qualification_started_at_ns"] <= time.time_ns()
    ):
        raise ValueError("candidate qualification record does not match this session")
    source = _source_fingerprint()
    if not all(_identity_matches(source[key], candidate.get(key)) for key in (
        "product_integration_hash", "worker_identity", "product_environment",
    )):
        raise RuntimeError("product or worker source changed during qualification")
    runtime_fingerprint = _live_runtime_fingerprint()
    if not _identity_matches(runtime_fingerprint, candidate.get("runtime_fingerprint")):
        raise RuntimeError("GPU runtime or device changed during qualification")
    return candidate


def _completed_record(candidate: dict, token: str) -> dict:
    final = dict(candidate)
    final.pop("candidate_token")
    final.update({
        "passed": True, "candidate": False,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_s": (time.time_ns() - candidate["qualification_started_at_ns"]) / 1e9,
        "qualification_session_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
    })
    return final


def make_installation_record(candidate: dict, token: str, measurement: dict) -> dict:
    """Finalize one real translation measured in the current guarded GPU session."""
    installed_hash = _product_integration_hash(PRODUCT_ROOT, installation=True)
    if not _identity_matches(candidate, _checked_candidate(token)):
        raise ValueError("GPU installation candidate changed during the image check")
    final = _completed_record(candidate, token)
    del final["cases"], final["speed"]
    final.update(
        schema_version=_INSTALLATION_SCHEMA_VERSION,
        check_type="installation",
        measurement=dict(measurement),
        product_integration_hash=installed_hash,
    )
    _validate_qualification_manifest_shape(final)
    return final


def _finalize(args: argparse.Namespace) -> int:
    token = args.finalize_token
    candidate = _checked_candidate(token)
    cases, speed = _read_case_reports(
        list(args.report) + list(args.selfcheck_report), candidate=candidate, token=token,
    )
    capabilities = _derive_capabilities(cases)
    if not any(capabilities.values()):
        raise ValueError("no GPU method passed the qualification cases")
    final = _completed_record(candidate, token)
    final.update(capabilities=capabilities, cases=cases, speed=speed)
    _write_manifest(final)
    print(f"qualification record: {_qualification_manifest_path()}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-source-fingerprint", action="store_true")
    mode.add_argument("--candidate-token")
    mode.add_argument("--finalize-token")
    parser.add_argument("--started-at-ns", type=int)
    parser.add_argument("--expected-product-hash")
    parser.add_argument("--expected-worker-source-hash")
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--selfcheck-report", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    try:
        if args.print_source_fingerprint:
            print(json.dumps(_source_fingerprint(), ensure_ascii=False, sort_keys=True))
            return 0
        if args.candidate_token:
            if any(value is None for value in (
                args.started_at_ns, args.expected_product_hash, args.expected_worker_source_hash,
            )):
                parser.error("candidate creation requires start time and source hashes")
            return _create_candidate(args)
        return _finalize(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"qualification record rejected: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
