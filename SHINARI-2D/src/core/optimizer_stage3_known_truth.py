"""Known-truth comparison for Stage 3 of the Lab Mode optimizer.

The quick Stage 2 optimiser selects only a provisional subset
width and search range.  This module takes the next step on generated images
whose deformation is known:

* a deterministic patch is cut from the current product reference image;
* analytic translations, three wave scales and three local scales are rendered;
* four sub-pixel methods first share four guard cases, after which one method
  alone is evaluated on the remaining truth bank;
* failed or non-finite points stay in the registered denominator; and
* completed candidate/case records may be resumed from an integrity-checked
  checkpoint store.

This is a preliminary comparison on generated images (the "development" data
in the field names below).  It can produce a Pareto shortlist, but it does not
select a final setting and does not authorize Apply in the GUI.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
import uuid

import cv2
import numpy as np

from .dic_engine import (
    DICEngine,
    DICParameters,
    DICResult,
    regularize_displacement,
    smooth_field_preserve_gradient,
    strain_fields_from_displacement,
)
from .optimizer_validation import (
    CalibrationCase,
    DisplacementTruth,
    LocalContactTruth,
    add_independent_gaussian_noise,
    make_local_contact_case,
    make_sinusoidal_case,
    make_translation_case,
)
from .optimizer_postprocess import (
    DEFAULT_DISP_REG_LAMBDAS,
    DEFAULT_SMOOTHING_SIGMAS,
    DEFAULT_STRAIN_WINDOWS,
    nominal_strain_gauge_width_px,
)
from .simple_optimizer_stage2 import Stage2SimpleOptimizationResult


ProgressCallback = Callable[[int, int], None]
PhaseCallback = Callable[[str, str], None]
CancelCallback = Callable[[], bool]
EngineFactory = Callable[[DICParameters], Any]

PROTOCOL_SCHEMA = "shinari/product-stage3-known-truth-protocol/3"
RESULT_SCHEMA = "shinari/product-stage3-known-truth-result/3"
CHECKPOINT_CONTRACT_SCHEMA = "shinari/product-stage3-checkpoint-contract/3"
CHECKPOINT_RECORD_SCHEMA = "shinari/product-stage3-checkpoint-record/3"
CHECKPOINT_SELECTION_SCHEMA = "shinari/product-stage3-checkpoint-selection/3"
# The calculation contract also identifies the nominal footprint objective.
# Records of LEGACY_CALCULATION_CONTRACT_VERSION keep their 2-sigma
# approximation and their original shortlist; later contracts use the actual
# finite Gaussian stencil.  Neither width is a measured spatial resolution,
# and nonlocal regularization is excluded.
# v4 also changes the synthetic noise: both images of a noisy pair receive
# independent samples, each truth pair has its own seeds, and colour channels
# share one sample.  The two v3 contracts added noise to the deformed image
# only, so the reference noise was common to both images.  Their saved
# results stay readable, but they cannot be run or resumed any more because
# their images are no longer generated.
LEGACY_CALCULATION_CONTRACT_VERSION = "stage3a-product-known-truth-v3-2026-08-15"
FINITE_FOOTPRINT_CALCULATION_CONTRACT_VERSION = (
    "stage3a-product-known-truth-v3-finite-footprint-2026-09-27"
)
CALCULATION_CONTRACT_VERSION = (
    "stage3a-product-known-truth-v4-independent-noise-2026-10-30"
)
READ_ONLY_CALCULATION_CONTRACT_VERSIONS = (
    LEGACY_CALCULATION_CONTRACT_VERSION,
    FINITE_FOOTPRINT_CALCULATION_CONTRACT_VERSION,
)
# v4 deformed-image seed of replica r (1..3) of truth pair p (0..7):
# NOISE_SEED_PAIR_STRIDE * (p + 1) + r.
NOISE_SEED_PAIR_STRIDE = 100
# The reference seed of the same replica is the deformed seed plus this.
REFERENCE_NOISE_SEED_OFFSET = 50
MAX_JSON_BYTES = 16 * 1024 * 1024
DEVELOPMENT_STEP_SIZE_PX = 4
MAX_DEVELOPMENT_PATCH_AXIS = 256
PRIMARY_SUBPIXEL_MODE = "icgn_bspline5"
TRANSLATION_RENDERER_ID = "fourier_shift_reflect_pad"
SPLINE_RENDERER_ID = "scipy_map_coordinates_material_inverse"
SUBPIXEL_MODES = (
    "parabola",
    "gaussian",
    "icgn_bspline3",
    "icgn_bspline5",
)
SUBPIXEL_MODE_LABELS_JA = {
    "parabola": "放物線補間",
    "gaussian": "ガウス曲線補間",
    "icgn_bspline3": "反復勾配法（3次Bスプライン補間）",
    "icgn_bspline5": "反復勾配法（5次Bスプライン補間）",
}
GUARD_CASE_IDS = (
    "translation_subpixel_clean",
    "sinusoidal_short_clean",
    "sinusoidal_short_noisy_r01",
    "local_sharp_noisy_r01",
)
NOISY_REPLICA_COUNT = 3
TRUTH_PAIR_COUNT = 8
CASE_COUNT = TRUTH_PAIR_COUNT * (1 + NOISY_REPLICA_COUNT)
EXPECTED_DIC_RUN_COUNT = CASE_COUNT + (
    (len(SUBPIXEL_MODES) - 1) * len(GUARD_CASE_IDS)
)
POSTPROCESS_GRID = tuple(
    (
        f"post_s{sigma_index:02d}_w{window_index:02d}_l{lambda_index:02d}",
        float(sigma),
        int(window),
        float(lam),
    )
    for sigma_index, sigma in enumerate(DEFAULT_SMOOTHING_SIGMAS)
    for window_index, window in enumerate(DEFAULT_STRAIN_WINDOWS)
    for lambda_index, lam in enumerate(DEFAULT_DISP_REG_LAMBDAS)
)


def _is_known_calculation_contract(version: str) -> bool:
    return version == CALCULATION_CONTRACT_VERSION or (
        version in READ_ONLY_CALCULATION_CONTRACT_VERSIONS)


def _uses_independent_noise(version: str) -> bool:
    """Return whether ``version`` adds noise to both images of a pair."""
    return version not in READ_ONLY_CALCULATION_CONTRACT_VERSIONS


def _registered_noise_seed(version: str, pair_index: int, replica: int) -> int:
    """Return the deformed-image seed frozen by a calculation contract.

    The v3 contracts reused seeds 1-3 for every truth pair, giving only three
    distinct noise fields.  v4 gives every noisy case its own seed.
    """
    if replica == 0:
        return 0
    if not _uses_independent_noise(version):
        return int(replica)
    return NOISE_SEED_PAIR_STRIDE * (int(pair_index) + 1) + int(replica)


class Stage3KnownTruthError(RuntimeError):
    """Base class for Stage 3 protocol and execution failures."""


class Stage3IntegrityError(Stage3KnownTruthError):
    """Raised when a saved protocol or checkpoint fails its integrity check."""


class Stage3KnownTruthCancelled(Stage3KnownTruthError):
    """Raised after a cooperative cancellation request."""


def _json_ready(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _json_ready(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite values cannot be serialized")
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_ready(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(_canonical_bytes(tuple(int(v) for v in values.shape)))
    digest.update(b"\0")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise Stage3IntegrityError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_text(text: str, *, role: str) -> Mapping[str, Any]:
    if not isinstance(text, str):
        raise Stage3IntegrityError(f"{role} must be JSON text")
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise Stage3IntegrityError(f"{role} is larger than 16 MiB")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda token: (_ for _ in ()).throw(
                Stage3IntegrityError(
                    f"non-finite JSON number is not allowed: {token}")),
        )
    except Stage3IntegrityError:
        raise
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise Stage3IntegrityError(f"{role} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise Stage3IntegrityError(f"{role} must be a JSON object")
    return value


def _exact_keys(
    value: Mapping[str, Any],
    expected: Iterable[str],
    role: str,
    *,
    optional: Iterable[str] = (),
) -> None:
    """Require exactly ``expected``; each ``optional`` key may be absent."""

    allowed = set(optional)
    wanted = set(expected) - allowed
    actual = set(value) - allowed
    if actual != wanted:
        missing = sorted(wanted - actual)
        extra = sorted(actual - wanted)
        raise Stage3IntegrityError(
            f"{role} fields differ from the schema "
            f"(missing={missing!r}, extra={extra!r})")


def _finite(value: Any, role: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Stage3IntegrityError(f"{role} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise Stage3IntegrityError(f"{role} is outside its valid range")
    return result


def _pixel_scale(value: Any) -> float:
    scale = _finite(value, "pixel_scale_mm_per_px")
    if scale <= 0.0:
        raise Stage3IntegrityError("pixel_scale_mm_per_px must be positive")
    return scale


def _drop_unset_pixel_scale(protocol_payload: dict[str, Any]) -> None:
    """Leave the key out when unset, so older protocol hashes stay valid."""

    if protocol_payload.get("pixel_scale_mm_per_px") is None:
        protocol_payload.pop("pixel_scale_mm_per_px", None)


def _integer(value: Any, role: str, *, minimum: Optional[int] = None) -> int:
    if type(value) is not int:
        raise Stage3IntegrityError(f"{role} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise Stage3IntegrityError(f"{role} is outside its valid range")
    return result


def _boolean(value: Any, role: str) -> bool:
    if type(value) is not bool:
        raise Stage3IntegrityError(f"{role} must be true or false")
    return bool(value)


def _text(
    value: Any,
    role: str,
    *,
    allow_empty: bool = False,
    maximum_length: int = 4096,
) -> str:
    if not isinstance(value, str):
        raise Stage3IntegrityError(f"{role} must be text")
    if (not allow_empty and not value) or len(value) > maximum_length:
        raise Stage3IntegrityError(f"{role} is outside its valid length")
    return value


def _fraction(value: Any, role: str) -> float:
    result = _finite(value, role, minimum=0.0)
    if result > 1.0:
        raise Stage3IntegrityError(f"{role} must be between 0 and 1")
    return result


def _bounded_finite(
    value: Any,
    role: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    result = _finite(value, role, minimum=minimum)
    if result > maximum:
        raise Stage3IntegrityError(f"{role} is outside its valid range")
    return result


def _require_count_fraction(
    *, total: int, lost: int, fraction: float, role: str,
) -> None:
    if total < 1 or lost < 0 or lost > total:
        raise Stage3IntegrityError(f"{role} denominator is invalid")
    if not math.isclose(
            fraction, lost / total, rel_tol=0.0, abs_tol=1.0e-12):
        raise Stage3IntegrityError(f"{role} failure fraction is inconsistent")


@dataclass(frozen=True)
class Stage3CoreCandidate:
    candidate_id: str
    subset_size_px: int


@dataclass(frozen=True)
class Stage3CaseSpec:
    case_id: str
    truth_pair_id: str
    kind: str
    renderer_id: str
    interpolation_order: int
    noise_variant: bool
    noise_replica_index: int
    noise_sigma: float
    noise_seed: int
    shift_xy_px: tuple[float, float]
    amplitude_xy_px: tuple[float, float]
    period_xy_px: tuple[float, float]
    local_radius_px: float
    local_peak_strain: float


@dataclass(frozen=True)
class Stage3PrimarySelectionRule:
    """Frozen two-stage rule used to select the one full-bank DIC method."""

    preferred_mode: str
    material_difference_tolerance: float
    compare_each_guard_case: bool
    require_success_in_every_guard_case: bool
    guard_metrics: tuple[str, ...]
    short_wave_recovery_guard_case_ids: tuple[str, ...]
    short_wave_recovery_objective: str
    short_wave_recovery_material_difference_tolerance: float
    tolerance_ratio_formula: str
    preferred_acceptance_rule: str
    fallback_metric_order: tuple[str, ...]
    fallback_mode_tie_break: tuple[str, ...]


@dataclass(frozen=True)
class Stage3GuardRunSpec:
    """One of the sixteen explicitly registered guard executions."""

    candidate_id: str
    subset_size_px: int
    subpixel_mode: str
    case_id: str


@dataclass(frozen=True)
class Stage3KnownTruthProtocol:
    """Saved comparison contract: IDs bind candidate/case/postprocess records.

    Guard selection and its four selected-mode postprocess records form one
    durable save boundary. Cancellation before that boundary can repeat up to
    sixteen guard DIC calls on resume. Legacy limitation strings remain
    unchanged because they participate in protocol hashes.
    """
    calculation_contract_version: str
    stage2_result_sha256: str
    stage2_input_content_sha256: str
    stage2_run_contract_sha256: str
    stage2_input_file_count: int
    stage2_input_total_size_bytes: int
    stage2_checkpoint_run_path: str
    stage2_checkpoint_chunk_sha256: tuple[str, ...]
    source_path: str
    source_mode: str
    analysis_start: int
    analysis_end: int
    analysis_step: int
    frame_count: int
    source_roi_xywh: Optional[tuple[int, int, int, int]]
    reference_shape: tuple[int, ...]
    reference_dtype: str
    reference_sha256: str
    patch_roi_xywh: tuple[int, int, int, int]
    patch_sha256: str
    provisional_subset_size_px: int
    search_range_px: int
    comparison_step_size_px: int
    core_candidates: tuple[Stage3CoreCandidate, ...]
    subpixel_modes: tuple[str, ...]
    preferred_primary_mode: str
    primary_selection_rule: Stage3PrimarySelectionRule
    guard_case_ids: tuple[str, ...]
    guard_run_inventory: tuple[Stage3GuardRunSpec, ...]
    primary_completion_case_ids: tuple[str, ...]
    case_specs: tuple[Stage3CaseSpec, ...]
    postprocess_grid: tuple[tuple[str, float, int, float], ...]
    expected_scoring_point_counts: tuple[tuple[int, str, int], ...]
    estimated_dic_run_count: int
    estimated_postprocess_evaluation_count: int
    development_only: bool = True
    holdout_opened: bool = False
    limitations: tuple[str, ...] = (
        "one central deterministic patch does not establish generalization to other images or locations",
        "smoothing conclusions are conditional on a primary mode selected from four guard cases; other modes are not run on the remaining twenty-eight cases",
        "all four sub-pixel modes use only the one subset selected by Stage 2 with Gaussian fitting; mode-by-subset interactions and each mode's own optimal subset are not tested",
        "the four guard cases both select and display the primary mode, creating selection bias; the remaining twenty-eight cases run only that mode and do not independently prove superiority over the alternatives",
        "each deformation family uses only one renderer: Fourier translation, third-order spline waves, and fifth-order spline local deformation; no independent renderer cross-check removes possible renderer-kernel agreement effects, including the two short-wave recovery guards",
        "one central patch, one measurement-grid origin, one sinusoidal phase, one local-deformation centre, and one subset-grid phase are used; ranking changes from grid alignment or peak locking are not tested",
        "one synthetic noise magnitude is studied: four percent of patch luminance standard deviation with an integer-image floor, added independently to the reference and deformed images with one sample shared by colour channels; camera noise already in the patch is warped with the pattern and stays common to both images; three seeds per truth pair test repeatability, not noise-level dependence",
        "per-postprocess execution time is not measured separately",
        "equal sinusoidal displacement amplitudes imply larger analytic strain at shorter wavelengths",
        "until guard selection and the selected mode's four guard postprocess records are durably saved, resuming a cancelled run can repeat up to sixteen guard DIC executions",
        "there are no absolute pass thresholds, independent confirmation, opened holdout, final qualification, or Apply authorization",
        "temporal methods are outside this Stage 3A run",
    )
    # The length of one pixel, for the result screen only.  No calculation
    # reads it, so the calculation contract stays as it is.
    pixel_scale_mm_per_px: Optional[float] = None
    schema: str = PROTOCOL_SCHEMA
    protocol_sha256: str = ""

    def _payload_without_hash(self) -> dict[str, Any]:
        value = _json_ready(dataclasses.asdict(self))
        value.pop("protocol_sha256", None)
        _drop_unset_pixel_scale(value)
        return value

    def to_public_dict(self) -> dict[str, Any]:
        value = self._payload_without_hash()
        value["protocol_sha256"] = self.protocol_sha256
        return value

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(
            self.to_public_dict(), ensure_ascii=False, sort_keys=True,
            indent=int(indent), allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Stage3KnownTruthProtocol":
        return _protocol_from_mapping(_load_json_text(text, role="Stage 3 protocol"))


# Complete registered reporting variants; loaded historical text stays hashed.
_CURRENT_LIMITATIONS = Stage3KnownTruthProtocol.__dataclass_fields__["limitations"].default
_V3_NOISE_LIMITATION = (
    "one synthetic noise magnitude is studied: four percent of patch luminance standard deviation with an integer-image floor; three seeds test repeatability, not noise-level dependence"
)
# The v3 text, current until 1.13.22, with the deformed-image-only noise.
_V3_LIMITATIONS = tuple(
    _V3_NOISE_LIMITATION if item.startswith("one synthetic noise magnitude") else item
    for item in _CURRENT_LIMITATIONS
)
_LEGACY_LIMITATIONS = tuple(
    "cancellation before guard selection and the selected mode's four guard postprocess records are durably published repeats up to sixteen guard DIC executions on resume" if item == "until guard selection and the selected mode's four guard postprocess records are durably saved, resuming a cancelled run can repeat up to sixteen guard DIC executions" else item
    for item in _V3_LIMITATIONS
)


@dataclass(frozen=True)
class Stage3CaseEvaluation:
    record_id: str
    candidate_id: str
    case_id: str
    subset_size_px: int
    subpixel_method: str
    icgn_interp: str
    step_size_px: int
    search_range_px: int
    total_count: int
    lost_count: int
    failure_fraction: float
    displacement_rmse_px: float
    displacement_risk: float
    strain_rmse: float
    strain_risk: float
    short_wave_recovery: float
    elapsed_seconds: float
    execution_failed: bool
    failure_reason: str
    postprocess: tuple["Stage3PostprocessCaseEvaluation", ...]


@dataclass(frozen=True)
class Stage3PostprocessCaseEvaluation:
    postprocess_id: str
    smoothing_sigma_grid: float
    strain_window: int
    displacement_regularization: float
    total_count: int
    lost_count: int
    failure_fraction: float
    displacement_rmse_px: float
    displacement_risk: float
    strain_rmse: float
    strain_risk: float
    short_wave_recovery: float
    execution_failed: bool


@dataclass(frozen=True)
class Stage3CoreEvaluation:
    candidate_id: str
    subset_size_px: int
    subpixel_method: str
    icgn_interp: str
    step_size_px: int
    search_range_px: int
    case_count: int
    total_count: int
    lost_count: int
    failure_fraction: float
    displacement_rmse_px: float
    displacement_risk: float
    strain_rmse: float
    strain_risk: float
    short_wave_recovery: float
    elapsed_seconds: float
    failed_case_count: int


@dataclass(frozen=True)
class Stage3PostprocessEvaluation:
    """Aggregate error metrics and nominal lengths for one setting.

    ``virtual_gauge_length_px`` follows the enclosing protocol's calculation
    contract: the current finite Gaussian footprint or the historical
    2-sigma approximation.  ``regularization_length_px`` is the separate
    lambda**(1/4) * step characteristic scale, not its full influence range.
    DCT regularization may couple the whole ROI.  Neither length establishes
    measured spatial resolution.
    """

    candidate_id: str
    core_candidate_id: str
    postprocess_id: str
    smoothing_sigma_grid: float
    strain_window: int
    displacement_regularization: float
    total_count: int
    lost_count: int
    failure_fraction: float
    displacement_rmse_px: float
    displacement_risk: float
    strain_rmse: float
    strain_risk: float
    balanced_displacement_risk: float
    balanced_strain_risk: float
    balanced_failure_fraction: float
    worst_stratum_strain_risk: float
    short_wave_recovery: float
    virtual_gauge_length_px: float
    regularization_length_px: float
    failed_case_count: int


@dataclass(frozen=True)
class Stage3PostprocessStratumEvaluation:
    """Post-processing score for one truth-pair/noise-presence stratum."""

    candidate_id: str
    core_candidate_id: str
    postprocess_id: str
    truth_pair_id: str
    noise_variant: bool
    case_count: int
    total_count: int
    lost_count: int
    failure_fraction: float
    displacement_rmse_px: float
    displacement_risk: float
    strain_rmse: float
    strain_risk: float
    short_wave_recovery: float
    failed_case_count: int


@dataclass(frozen=True)
class Stage3KnownTruthResult:
    protocol: Stage3KnownTruthProtocol
    protocol_sha256: str
    stage2_result_sha256: str
    stage2_input_content_sha256: str
    stage2_run_contract_sha256: str
    stage2_input_file_count: int
    stage2_input_total_size_bytes: int
    stage2_checkpoint_run_path: str
    stage2_checkpoint_chunk_sha256: tuple[str, ...]
    source_path: str
    status: str
    technical_complete: bool
    development_usable: bool
    development_only: bool
    final_qualification: bool
    apply_authorized: bool
    holdout_opened: bool
    comparison_summary_ja: str
    selected_primary_mode: str
    primary_selection_reason: str
    subpixel_guard_consistent: bool
    warnings: tuple[str, ...]
    case_evaluations: tuple[Stage3CaseEvaluation, ...]
    core_evaluations: tuple[Stage3CoreEvaluation, ...]
    primary_full_evaluation: Optional[Stage3CoreEvaluation]
    postprocess_evaluations: tuple[Stage3PostprocessEvaluation, ...]
    postprocess_strata: tuple[Stage3PostprocessStratumEvaluation, ...]
    core_shortlist_ids: tuple[str, ...]
    postprocess_shortlist_ids: tuple[str, ...]
    case_count: int
    dic_run_count: int
    checkpoint_record_count: int
    checkpoint_reused_count: int
    elapsed_seconds: float
    limitations: tuple[str, ...]
    scientific_payload_sha256: str
    schema: str = RESULT_SCHEMA
    result_sha256: str = ""

    def _payload_without_hash(self) -> dict[str, Any]:
        value = _json_ready(dataclasses.asdict(self))
        value.pop("result_sha256", None)
        _drop_unset_pixel_scale(value["protocol"])
        return value

    def to_public_dict(self) -> dict[str, Any]:
        value = self._payload_without_hash()
        value["result_sha256"] = self.result_sha256
        return value

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(
            self.to_public_dict(), ensure_ascii=False, sort_keys=True,
            indent=int(indent), allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Stage3KnownTruthResult":
        return _result_from_mapping(_load_json_text(text, role="Stage 3 result"))


def _scientific_case_payload(record: Stage3CaseEvaluation) -> dict[str, Any]:
    payload = _json_ready(dataclasses.asdict(record))
    # Wall-clock duration and exception wording describe execution, not the
    # measured scientific outcome.  Counts, the failure flag and all metrics
    # remain in the scientific projection.
    payload.pop("elapsed_seconds", None)
    payload.pop("failure_reason", None)
    return payload


def _scientific_core_payload(record: Stage3CoreEvaluation) -> dict[str, Any]:
    payload = _json_ready(dataclasses.asdict(record))
    payload.pop("elapsed_seconds", None)
    return payload


def _scientific_result_material(
    *,
    protocol_sha256: str,
    case_evaluations: Sequence[Stage3CaseEvaluation],
    core_evaluations: Sequence[Stage3CoreEvaluation],
    primary_full_evaluation: Optional[Stage3CoreEvaluation],
    postprocess_evaluations: Sequence[Stage3PostprocessEvaluation],
    postprocess_strata: Sequence[Stage3PostprocessStratumEvaluation],
    core_shortlist_ids: Sequence[str],
    postprocess_shortlist_ids: Sequence[str],
    selected_primary_mode: str,
    primary_selection_reason: str,
    subpixel_guard_consistent: bool,
    warnings: Sequence[str],
    development_usable: bool,
) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_sha256,
        "case_evaluations": [
            _scientific_case_payload(row) for row in case_evaluations],
        "core_evaluations": [
            _scientific_core_payload(row) for row in core_evaluations],
        "primary_full_evaluation": (
            None if primary_full_evaluation is None
            else _scientific_core_payload(primary_full_evaluation)),
        "postprocess_evaluations": _json_ready(postprocess_evaluations),
        "postprocess_strata": _json_ready(postprocess_strata),
        "core_shortlist_ids": list(core_shortlist_ids),
        "postprocess_shortlist_ids": list(postprocess_shortlist_ids),
        "selected_primary_mode": selected_primary_mode,
        "primary_selection_reason": primary_selection_reason,
        "subpixel_guard_consistent": bool(subpixel_guard_consistent),
        "warnings": list(warnings),
        "development_usable": bool(development_usable),
    }


def _registered_primary_selection_rule() -> Stage3PrimarySelectionRule:
    """Return a product comparison rule, not a statistical significance test.

    The absolute tolerance is 0.01 for dimensionless risk, failure fraction,
    and recovery distance, and 0.01 px for displacement RMSE.  Dividing each
    difference by its own tolerance gives the dimensionless regret ratios.
    The preferred mode must have at least one valid point in every guard
    case before those tolerances can qualify it.
    """

    return Stage3PrimarySelectionRule(
        preferred_mode=PRIMARY_SUBPIXEL_MODE,
        material_difference_tolerance=0.01,
        compare_each_guard_case=True,
        require_success_in_every_guard_case=True,
        guard_metrics=(
            "displacement_risk",
            "failure_fraction",
            "displacement_rmse_px",
        ),
        short_wave_recovery_guard_case_ids=(
            "sinusoidal_short_clean",
            "sinusoidal_short_noisy_r01",
        ),
        short_wave_recovery_objective=(
            "abs(short_wave_recovery-1.0)"
        ),
        short_wave_recovery_material_difference_tolerance=0.01,
        tolerance_ratio_formula=(
            "max(0,value-best_for_same_guard_case_and_metric)"
            "/material_difference_tolerance"
        ),
        preferred_acceptance_rule=(
            "eligible_and_all_fourteen_tolerance_ratios_lte_one"
        ),
        fallback_metric_order=(
            "maximum_guard_metric_tolerance_ratio",
            "mean_guard_metric_tolerance_ratio",
            "fixed_mode_order",
        ),
        fallback_mode_tie_break=(
            "icgn_bspline5",
            "icgn_bspline3",
            "gaussian",
            "parabola",
        ),
    )


def _protocol_from_mapping(value: Mapping[str, Any]) -> Stage3KnownTruthProtocol:
    """Parse and independently reconstruct the complete version-3 protocol."""

    _exact_keys(
        value,
        (item.name for item in dataclasses.fields(Stage3KnownTruthProtocol)),
        "Stage 3 protocol",
        optional=("pixel_scale_mm_per_px",),
    )
    if value.get("schema") != PROTOCOL_SCHEMA:
        raise Stage3IntegrityError("unknown Stage 3 protocol schema")

    raw_candidates = value.get("core_candidates")
    raw_cases = value.get("case_specs")
    raw_grid = value.get("postprocess_grid")
    raw_expected_counts = value.get("expected_scoring_point_counts")
    raw_guard_ids = value.get("guard_case_ids")
    raw_guard_inventory = value.get("guard_run_inventory")
    raw_completion_ids = value.get("primary_completion_case_ids")
    raw_rule = value.get("primary_selection_rule")
    if not isinstance(raw_candidates, list) or len(raw_candidates) != 1:
        raise Stage3IntegrityError(
            "Stage 3 must contain exactly the Stage 2 selected subset")
    if not isinstance(raw_cases, list) or len(raw_cases) != CASE_COUNT:
        raise Stage3IntegrityError("invalid Stage 3 truth-case inventory")
    if not isinstance(raw_grid, list) or len(raw_grid) != len(POSTPROCESS_GRID):
        raise Stage3IntegrityError("invalid Stage 3 postprocess inventory")
    if (
            not isinstance(raw_expected_counts, list)
            or len(raw_expected_counts) != CASE_COUNT):
        raise Stage3IntegrityError("invalid Stage 3 scoring-point inventory")
    if not isinstance(raw_guard_ids, list) or len(raw_guard_ids) != len(GUARD_CASE_IDS):
        raise Stage3IntegrityError("invalid Stage 3 guard-case inventory")
    if (
            not isinstance(raw_guard_inventory, list)
            or len(raw_guard_inventory) != len(SUBPIXEL_MODES) * len(GUARD_CASE_IDS)):
        raise Stage3IntegrityError("invalid Stage 3 guard-run inventory")
    if (
            not isinstance(raw_completion_ids, list)
            or len(raw_completion_ids) != CASE_COUNT - len(GUARD_CASE_IDS)):
        raise Stage3IntegrityError("invalid Stage 3 primary-completion inventory")
    if not isinstance(raw_rule, Mapping):
        raise Stage3IntegrityError("invalid Stage 3 primary-selection rule")

    raw_candidate = raw_candidates[0]
    if not isinstance(raw_candidate, Mapping):
        raise Stage3IntegrityError("core_candidates[0] is invalid")
    _exact_keys(
        raw_candidate,
        ("candidate_id", "subset_size_px"),
        "core_candidates[0]",
    )
    candidate = Stage3CoreCandidate(
        candidate_id=_text(
            raw_candidate["candidate_id"],
            "core_candidates[0].candidate_id",
            maximum_length=128,
        ),
        subset_size_px=_integer(
            raw_candidate["subset_size_px"],
            "core_candidates[0].subset_size_px",
            minimum=5,
        ),
    )

    case_fields = tuple(item.name for item in dataclasses.fields(Stage3CaseSpec))
    cases: list[Stage3CaseSpec] = []
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, Mapping):
            raise Stage3IntegrityError(f"case_specs[{index}] is invalid")
        _exact_keys(raw, case_fields, f"case_specs[{index}]")
        for pair_name in ("shift_xy_px", "amplitude_xy_px", "period_xy_px"):
            if not isinstance(raw[pair_name], list) or len(raw[pair_name]) != 2:
                raise Stage3IntegrityError(
                    f"case_specs[{index}].{pair_name} is invalid")
        cases.append(Stage3CaseSpec(
            case_id=_text(
                raw["case_id"], f"case_specs[{index}].case_id",
                maximum_length=128),
            truth_pair_id=_text(
                raw["truth_pair_id"], f"case_specs[{index}].truth_pair_id",
                maximum_length=128),
            kind=_text(
                raw["kind"], f"case_specs[{index}].kind", maximum_length=64),
            renderer_id=_text(
                raw["renderer_id"], f"case_specs[{index}].renderer_id",
                maximum_length=128),
            interpolation_order=_integer(
                raw["interpolation_order"],
                f"case_specs[{index}].interpolation_order",
                minimum=0),
            noise_variant=_boolean(
                raw["noise_variant"],
                f"case_specs[{index}].noise_variant"),
            noise_replica_index=_integer(
                raw["noise_replica_index"],
                f"case_specs[{index}].noise_replica_index",
                minimum=0),
            noise_sigma=_finite(
                raw["noise_sigma"],
                f"case_specs[{index}].noise_sigma",
                minimum=0.0),
            noise_seed=_integer(
                raw["noise_seed"],
                f"case_specs[{index}].noise_seed",
                minimum=0),
            shift_xy_px=tuple(
                _finite(item, f"case_specs[{index}].shift")
                for item in raw["shift_xy_px"]),
            amplitude_xy_px=tuple(
                _finite(item, f"case_specs[{index}].amplitude")
                for item in raw["amplitude_xy_px"]),
            period_xy_px=tuple(
                _finite(
                    item, f"case_specs[{index}].period", minimum=1.0e-12)
                for item in raw["period_xy_px"]),
            local_radius_px=_finite(
                raw["local_radius_px"],
                f"case_specs[{index}].local_radius_px",
                minimum=0.0),
            local_peak_strain=_finite(
                raw["local_peak_strain"],
                f"case_specs[{index}].local_peak_strain"),
        ))

    grid: list[tuple[str, float, int, float]] = []
    for index, raw in enumerate(raw_grid):
        if not isinstance(raw, list) or len(raw) != 4:
            raise Stage3IntegrityError(f"postprocess_grid[{index}] is invalid")
        grid.append((
            _text(
                raw[0], f"postprocess_grid[{index}].id",
                maximum_length=128),
            _finite(
                raw[1], f"postprocess_grid[{index}].smoothing",
                minimum=0.0),
            _integer(
                raw[2], f"postprocess_grid[{index}].strain_window",
                minimum=1),
            _finite(
                raw[3], f"postprocess_grid[{index}].regularization",
                minimum=0.0),
        ))

    expected_counts: list[tuple[int, str, int]] = []
    for index, raw in enumerate(raw_expected_counts):
        if not isinstance(raw, list) or len(raw) != 3:
            raise Stage3IntegrityError(
                f"expected_scoring_point_counts[{index}] is invalid")
        expected_counts.append((
            _integer(raw[0], "expected subset", minimum=5),
            _text(raw[1], "expected case ID", maximum_length=128),
            _integer(raw[2], "expected scoring-point count", minimum=1),
        ))

    rule_fields = tuple(
        item.name for item in dataclasses.fields(Stage3PrimarySelectionRule))
    _exact_keys(raw_rule, rule_fields, "primary_selection_rule")
    for list_name in (
            "guard_metrics", "short_wave_recovery_guard_case_ids",
            "fallback_metric_order",
            "fallback_mode_tie_break"):
        if not isinstance(raw_rule[list_name], list):
            raise Stage3IntegrityError(
                f"primary_selection_rule.{list_name} must be a list")
    rule = Stage3PrimarySelectionRule(
        preferred_mode=_text(
            raw_rule["preferred_mode"],
            "primary_selection_rule.preferred_mode",
            maximum_length=64),
        material_difference_tolerance=_finite(
            raw_rule["material_difference_tolerance"],
            "primary_selection_rule.material_difference_tolerance",
            minimum=1.0e-12),
        compare_each_guard_case=_boolean(
            raw_rule["compare_each_guard_case"],
            "primary_selection_rule.compare_each_guard_case"),
        require_success_in_every_guard_case=_boolean(
            raw_rule["require_success_in_every_guard_case"],
            "primary_selection_rule.require_success_in_every_guard_case"),
        guard_metrics=tuple(_text(
            item, "primary_selection_rule guard metric",
            maximum_length=128)
            for item in raw_rule["guard_metrics"]),
        short_wave_recovery_guard_case_ids=tuple(_text(
            item, "primary_selection_rule short-wave guard case",
            maximum_length=128)
            for item in raw_rule["short_wave_recovery_guard_case_ids"]),
        short_wave_recovery_objective=_text(
            raw_rule["short_wave_recovery_objective"],
            "primary_selection_rule.short_wave_recovery_objective",
            maximum_length=256),
        short_wave_recovery_material_difference_tolerance=_finite(
            raw_rule["short_wave_recovery_material_difference_tolerance"],
            "primary_selection_rule.short_wave_recovery_material_difference_tolerance",
            minimum=1.0e-12),
        tolerance_ratio_formula=_text(
            raw_rule["tolerance_ratio_formula"],
            "primary_selection_rule.tolerance_ratio_formula",
            maximum_length=512),
        preferred_acceptance_rule=_text(
            raw_rule["preferred_acceptance_rule"],
            "primary_selection_rule.preferred_acceptance_rule",
            maximum_length=256),
        fallback_metric_order=tuple(_text(
            item, "primary_selection_rule fallback metric",
            maximum_length=128)
            for item in raw_rule["fallback_metric_order"]),
        fallback_mode_tie_break=tuple(_text(
            item, "primary_selection_rule fallback mode",
            maximum_length=64)
            for item in raw_rule["fallback_mode_tie_break"]),
    )

    guard_specs: list[Stage3GuardRunSpec] = []
    guard_fields = tuple(
        item.name for item in dataclasses.fields(Stage3GuardRunSpec))
    for index, raw in enumerate(raw_guard_inventory):
        if not isinstance(raw, Mapping):
            raise Stage3IntegrityError(
                f"guard_run_inventory[{index}] is invalid")
        _exact_keys(raw, guard_fields, f"guard_run_inventory[{index}]")
        guard_specs.append(Stage3GuardRunSpec(
            candidate_id=_text(
                raw["candidate_id"],
                f"guard_run_inventory[{index}].candidate_id",
                maximum_length=128),
            subset_size_px=_integer(
                raw["subset_size_px"],
                f"guard_run_inventory[{index}].subset_size_px",
                minimum=5),
            subpixel_mode=_text(
                raw["subpixel_mode"],
                f"guard_run_inventory[{index}].subpixel_mode",
                maximum_length=64),
            case_id=_text(
                raw["case_id"],
                f"guard_run_inventory[{index}].case_id",
                maximum_length=128),
        ))

    if not isinstance(value["reference_shape"], list) or len(
            value["reference_shape"]) not in (2, 3):
        raise Stage3IntegrityError("reference_shape is invalid")
    if not isinstance(value["patch_roi_xywh"], list) or len(
            value["patch_roi_xywh"]) != 4:
        raise Stage3IntegrityError("patch_roi_xywh is invalid")
    if value["source_roi_xywh"] is not None and (
            not isinstance(value["source_roi_xywh"], list)
            or len(value["source_roi_xywh"]) != 4):
        raise Stage3IntegrityError("source_roi_xywh is invalid")
    for list_name in (
            "subpixel_modes", "limitations",
            "stage2_checkpoint_chunk_sha256"):
        if not isinstance(value[list_name], list):
            raise Stage3IntegrityError(f"{list_name} must be a list")

    tuple_fields = {
        "reference_shape": tuple(_integer(
            item, "reference_shape", minimum=1)
            for item in value["reference_shape"]),
        "patch_roi_xywh": tuple(_integer(
            item, "patch_roi_xywh", minimum=0)
            for item in value["patch_roi_xywh"]),
        "source_roi_xywh": (
            None if value["source_roi_xywh"] is None else tuple(
                _integer(item, "source_roi_xywh", minimum=0)
                for item in value["source_roi_xywh"])),
        "core_candidates": (candidate,),
        "subpixel_modes": tuple(_text(
            item, "subpixel mode", maximum_length=64)
            for item in value["subpixel_modes"]),
        "primary_selection_rule": rule,
        "guard_case_ids": tuple(_text(
            item, "guard case ID", maximum_length=128)
            for item in raw_guard_ids),
        "guard_run_inventory": tuple(guard_specs),
        "primary_completion_case_ids": tuple(_text(
            item, "primary completion case ID", maximum_length=128)
            for item in raw_completion_ids),
        "case_specs": tuple(cases),
        "postprocess_grid": tuple(grid),
        "expected_scoring_point_counts": tuple(expected_counts),
        "limitations": tuple(_text(
            item, "Stage 3 limitation", maximum_length=2048)
            for item in value["limitations"]),
        "stage2_checkpoint_chunk_sha256": tuple(_text(
            item, "Stage 2 checkpoint SHA-256", maximum_length=64)
            for item in value["stage2_checkpoint_chunk_sha256"]),
    }
    kwargs = dict(value)
    kwargs.update(tuple_fields)
    kwargs.update({
        "calculation_contract_version": _text(
            value["calculation_contract_version"],
            "calculation_contract_version", maximum_length=128),
        "stage2_result_sha256": _text(
            value["stage2_result_sha256"], "stage2_result_sha256",
            maximum_length=64),
        "stage2_input_content_sha256": _text(
            value["stage2_input_content_sha256"],
            "stage2_input_content_sha256", maximum_length=64),
        "stage2_run_contract_sha256": _text(
            value["stage2_run_contract_sha256"],
            "stage2_run_contract_sha256", maximum_length=64),
        "stage2_input_file_count": _integer(
            value["stage2_input_file_count"], "stage2_input_file_count",
            minimum=1),
        "stage2_input_total_size_bytes": _integer(
            value["stage2_input_total_size_bytes"],
            "stage2_input_total_size_bytes", minimum=1),
        "stage2_checkpoint_run_path": _text(
            value["stage2_checkpoint_run_path"],
            "stage2_checkpoint_run_path"),
        "source_path": _text(value["source_path"], "source_path"),
        "source_mode": _text(
            value["source_mode"], "source_mode", maximum_length=128),
        "analysis_start": _integer(
            value["analysis_start"], "analysis_start", minimum=0),
        "analysis_end": _integer(
            value["analysis_end"], "analysis_end", minimum=0),
        "analysis_step": _integer(
            value["analysis_step"], "analysis_step", minimum=1),
        "frame_count": _integer(
            value["frame_count"], "frame_count", minimum=2),
        "reference_dtype": _text(
            value["reference_dtype"], "reference_dtype", maximum_length=128),
        "reference_sha256": _text(
            value["reference_sha256"], "reference_sha256",
            maximum_length=64),
        "patch_sha256": _text(
            value["patch_sha256"], "patch_sha256", maximum_length=64),
        "provisional_subset_size_px": _integer(
            value["provisional_subset_size_px"],
            "provisional_subset_size_px", minimum=5),
        "search_range_px": _integer(
            value["search_range_px"], "search_range_px", minimum=3),
        "comparison_step_size_px": _integer(
            value["comparison_step_size_px"],
            "comparison_step_size_px", minimum=1),
        "preferred_primary_mode": _text(
            value["preferred_primary_mode"],
            "preferred_primary_mode", maximum_length=64),
        "estimated_dic_run_count": _integer(
            value["estimated_dic_run_count"],
            "estimated_dic_run_count", minimum=1),
        "estimated_postprocess_evaluation_count": _integer(
            value["estimated_postprocess_evaluation_count"],
            "estimated_postprocess_evaluation_count", minimum=1),
        "development_only": _boolean(
            value["development_only"], "development_only"),
        "holdout_opened": _boolean(
            value["holdout_opened"], "holdout_opened"),
        "pixel_scale_mm_per_px": (
            _pixel_scale(value["pixel_scale_mm_per_px"])
            if "pixel_scale_mm_per_px" in value else None),
        "schema": _text(value["schema"], "schema", maximum_length=128),
        "protocol_sha256": _text(
            value["protocol_sha256"], "protocol_sha256",
            maximum_length=64),
    })
    protocol = Stage3KnownTruthProtocol(**kwargs)  # type: ignore[arg-type]

    if not _is_sha256(protocol.protocol_sha256):
        raise Stage3IntegrityError("invalid protocol SHA-256")
    if _sha256(protocol._payload_without_hash()) != protocol.protocol_sha256:
        raise Stage3IntegrityError("Stage 3 protocol self-hash mismatch")
    if not protocol.development_only or protocol.holdout_opened:
        raise Stage3IntegrityError(
            "Stage 3A protocol is not development-only "
            "or has an opened holdout")
    if not _is_known_calculation_contract(protocol.calculation_contract_version):
        raise Stage3IntegrityError(
            "unknown Stage 3 calculation contract version")
    # The noise sentence describes how the images were made, so each text
    # variant belongs to the contracts that made images that way.
    registered_limitations = (
        (_CURRENT_LIMITATIONS,)
        if _uses_independent_noise(protocol.calculation_contract_version)
        else (_V3_LIMITATIONS, _LEGACY_LIMITATIONS))
    if protocol.limitations not in registered_limitations:
        raise Stage3IntegrityError(
            "Stage 3 limitations contract changed")
    if (
            protocol.subpixel_modes != SUBPIXEL_MODES
            or protocol.preferred_primary_mode != PRIMARY_SUBPIXEL_MODE
            or protocol.primary_selection_rule
            != _registered_primary_selection_rule()):
        raise Stage3IntegrityError(
            "Stage 3 primary-selection contract changed")
    if protocol.estimated_dic_run_count != EXPECTED_DIC_RUN_COUNT:
        raise Stage3IntegrityError("Stage 3 run count is inconsistent")
    if protocol.estimated_postprocess_evaluation_count != (
            CASE_COUNT * len(POSTPROCESS_GRID)):
        raise Stage3IntegrityError(
            "Stage 3 postprocess evaluation count is inconsistent")
    if protocol.comparison_step_size_px != DEVELOPMENT_STEP_SIZE_PX:
        raise Stage3IntegrityError("Stage 3 comparison grid changed")
    selected = protocol.provisional_subset_size_px
    expected_candidate = Stage3CoreCandidate(
        f"subset_{selected}", selected)
    if (
            selected % 2 == 0
            or protocol.core_candidates != (expected_candidate,)):
        raise Stage3IntegrityError(
            "Stage 3 selected-subset contract is inconsistent")
    if protocol.postprocess_grid != POSTPROCESS_GRID:
        raise Stage3IntegrityError(
            "Stage 3 full-factorial postprocess contract changed")
    if len({item[0] for item in protocol.postprocess_grid}) != len(
            protocol.postprocess_grid):
        raise Stage3IntegrityError("Stage 3 postprocess IDs are not unique")

    try:
        reference_dtype = np.dtype(protocol.reference_dtype)
    except TypeError as exc:
        raise Stage3IntegrityError(
            "Stage 3 reference dtype is invalid") from exc
    if len(protocol.reference_shape) == 3 and protocol.reference_shape[2] not in (3, 4):
        raise Stage3IntegrityError(
            "Stage 3 reference must be grayscale, BGR, or BGRA")
    if (
            not np.issubdtype(reference_dtype, np.number)
            or np.issubdtype(reference_dtype, np.complexfloating)):
        raise Stage3IntegrityError(
            "Stage 3 reference dtype must be real numeric")
    if len(protocol.reference_shape) == 3 and reference_dtype not in (
            np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32)):
        raise Stage3IntegrityError(
            "Stage 3 colour reference dtype is unsupported by product grayscale conversion")

    if protocol.analysis_end <= protocol.analysis_start or len(range(
            protocol.analysis_start,
            protocol.analysis_end,
            protocol.analysis_step)) != protocol.frame_count:
        raise Stage3IntegrityError(
            "Stage 3 source range is inconsistent")
    reference_height, reference_width = protocol.reference_shape[:2]
    source_roi = (
        (0, 0, reference_width, reference_height)
        if protocol.source_roi_xywh is None else protocol.source_roi_xywh)
    sx, sy, sw, sh = source_roi
    px, py, pw, ph = protocol.patch_roi_xywh
    baseline_gauge = selected + 2 * protocol.comparison_step_size_px
    required_axis = 7 * baseline_gauge
    maximum_registered_axis = max(
        MAX_DEVELOPMENT_PATCH_AXIS, required_axis)
    expected_patch_width = min(sw, maximum_registered_axis)
    expected_patch_height = min(sh, maximum_registered_axis)
    expected_patch_x = sx + (sw - expected_patch_width) // 2
    expected_patch_y = sy + (sh - expected_patch_height) // 2
    if (
            sw < 1 or sh < 1
            or sx + sw > reference_width or sy + sh > reference_height
            or pw < required_axis or ph < required_axis
            or pw > maximum_registered_axis or ph > maximum_registered_axis
            or px < sx or py < sy
            or px + pw > sx + sw or py + ph > sy + sh
            or (px, py, pw, ph) != (
                expected_patch_x,
                expected_patch_y,
                expected_patch_width,
                expected_patch_height)):
        raise Stage3IntegrityError(
            "Stage 3 reference patch geometry is inconsistent")

    pair_contract = (
        ("translation_subpixel", "translation", TRANSLATION_RENDERER_ID, 0),
        ("translation_observed", "translation", TRANSLATION_RENDERER_ID, 0),
        ("sinusoidal_short", "sinusoidal", SPLINE_RENDERER_ID, 3),
        ("sinusoidal_medium", "sinusoidal", SPLINE_RENDERER_ID, 3),
        ("sinusoidal_long", "sinusoidal", SPLINE_RENDERER_ID, 3),
        ("local_sharp", "local", SPLINE_RENDERER_ID, 5),
        ("local_medium", "local", SPLINE_RENDERER_ID, 5),
        ("local_broad", "local", SPLINE_RENDERER_ID, 5),
    )
    expected_case_ids = tuple(
        (
            f"{pair_id}_clean" if replica == 0
            else f"{pair_id}_noisy_r{replica:02d}"
        )
        for pair_id, _kind, _renderer, _order in pair_contract
        for replica in range(NOISY_REPLICA_COUNT + 1)
    )
    if tuple(item.case_id for item in protocol.case_specs) != expected_case_ids:
        raise Stage3IntegrityError(
            "Stage 3 truth-bank case inventory changed")
    noisy_sigmas = {
        item.noise_sigma for item in protocol.case_specs
        if item.noise_variant
    }
    if len(noisy_sigmas) != 1 or next(iter(noisy_sigmas)) <= 0.0:
        raise Stage3IntegrityError(
            "Stage 3 noisy cases do not share one positive 4-percent level")
    registered_noise_sigma = next(iter(noisy_sigmas))
    if (
            np.issubdtype(reference_dtype, np.integer)
            and registered_noise_sigma < 1.0):
        raise Stage3IntegrityError(
            "Stage 3 integer-image noise would vanish during quantization")

    def pair_matches(
        actual: tuple[float, float],
        expected: tuple[float, float],
    ) -> bool:
        return all(math.isclose(
            left, right, rel_tol=0.0, abs_tol=1.0e-12)
            for left, right in zip(actual, expected))

    observed_shift: Optional[float] = None
    for pair_index, (pair_id, kind, renderer, order) in enumerate(pair_contract):
        group = protocol.case_specs[
            pair_index * (NOISY_REPLICA_COUNT + 1):
            (pair_index + 1) * (NOISY_REPLICA_COUNT + 1)]
        for replica, spec in enumerate(group):
            if (
                    spec.truth_pair_id != pair_id
                    or spec.kind != kind
                    or spec.renderer_id != renderer
                    or spec.interpolation_order != order
                    or spec.noise_replica_index != replica
                    or spec.noise_seed != _registered_noise_seed(
                        protocol.calculation_contract_version,
                        pair_index, replica)
                    or spec.noise_variant != (replica > 0)
                    or not math.isclose(
                        spec.noise_sigma,
                        registered_noise_sigma if replica > 0 else 0.0,
                        rel_tol=0.0, abs_tol=1.0e-12)):
                raise Stage3IntegrityError(
                    "Stage 3 truth-bank renderer/noise contract changed")
        clean = group[0]
        if any((
                item.shift_xy_px != clean.shift_xy_px
                or item.amplitude_xy_px != clean.amplitude_xy_px
                or item.period_xy_px != clean.period_xy_px
                or item.local_radius_px != clean.local_radius_px
                or item.local_peak_strain != clean.local_peak_strain)
                for item in group[1:]):
            raise Stage3IntegrityError(
                f"Stage 3 replicas differ in truth for {pair_id}")

        if pair_id == "translation_subpixel":
            valid = (
                pair_matches(clean.shift_xy_px, (0.17, -0.13))
                and pair_matches(clean.amplitude_xy_px, (0.0, 0.0))
                and pair_matches(clean.period_xy_px, (1.0, 1.0))
                and clean.local_radius_px == 0.0
                and clean.local_peak_strain == 0.0)
        elif pair_id == "translation_observed":
            observed_shift = float(clean.shift_xy_px[0])
            valid = (
                0.75 <= observed_shift
                <= max(0.75, protocol.search_range_px - 2.0)
                and math.isclose(
                    clean.shift_xy_px[1], -0.7 * observed_shift,
                    rel_tol=0.0, abs_tol=1.0e-12)
                and pair_matches(clean.amplitude_xy_px, (0.0, 0.0))
                and pair_matches(clean.period_xy_px, (1.0, 1.0))
                and clean.local_radius_px == 0.0
                and clean.local_peak_strain == 0.0)
        elif kind == "sinusoidal":
            period_multiplier = {
                "sinusoidal_short": 2.0,
                "sinusoidal_medium": 4.0,
                "sinusoidal_long": 6.0,
            }[pair_id]
            expected_period = period_multiplier * baseline_gauge
            valid = (
                pair_matches(clean.shift_xy_px, (0.23, -0.19))
                and pair_matches(clean.amplitude_xy_px, (0.15, 0.12))
                and pair_matches(
                    clean.period_xy_px,
                    (expected_period, expected_period))
                and clean.local_radius_px == 0.0
                and clean.local_peak_strain == 0.0)
        else:
            radius_multiplier = {
                "local_sharp": 1.0,
                "local_medium": 2.0,
                "local_broad": 3.0,
            }[pair_id]
            valid = (
                pair_matches(clean.shift_xy_px, (0.0, 0.0))
                and pair_matches(clean.amplitude_xy_px, (0.0, 0.0))
                and pair_matches(clean.period_xy_px, (1.0, 1.0))
                and math.isclose(
                    clean.local_radius_px,
                    radius_multiplier * baseline_gauge,
                    rel_tol=0.0, abs_tol=1.0e-12)
                and math.isclose(
                    clean.local_peak_strain, 0.005,
                    rel_tol=0.0, abs_tol=1.0e-12))
        if not valid:
            raise Stage3IntegrityError(
                "Stage 3 truth-bank parameters changed")
    if observed_shift is None:
        raise Stage3IntegrityError(
            "Stage 3 observed translation is missing")

    if protocol.guard_case_ids != GUARD_CASE_IDS:
        raise Stage3IntegrityError(
            "Stage 3 guard-case contract changed")
    expected_guard_inventory = tuple(
        Stage3GuardRunSpec(
            candidate_id=f"s{selected}_{mode}",
            subset_size_px=selected,
            subpixel_mode=mode,
            case_id=case_id,
        )
        for mode in SUBPIXEL_MODES
        for case_id in GUARD_CASE_IDS
    )
    if protocol.guard_run_inventory != expected_guard_inventory:
        raise Stage3IntegrityError(
            "Stage 3 guard-run inventory changed")
    expected_completion = tuple(
        case_id for case_id in expected_case_ids
        if case_id not in GUARD_CASE_IDS)
    if protocol.primary_completion_case_ids != expected_completion:
        raise Stage3IntegrityError(
            "Stage 3 primary-completion inventory changed")

    try:
        recalculated_counts = tuple(
            (
                selected,
                spec.case_id,
                _expected_scoring_point_count_from_spec(
                    (ph, pw),
                    selected,
                    protocol.comparison_step_size_px,
                    spec,
                ),
            )
            for spec in protocol.case_specs
        )
    except (TypeError, ValueError) as exc:
        raise Stage3IntegrityError(
            "Stage 3 scoring-point inventory could not be reconstructed") from exc
    if protocol.expected_scoring_point_counts != recalculated_counts:
        raise Stage3IntegrityError(
            "Stage 3 scoring-point inventory is inconsistent")

    for digest in (
            protocol.stage2_result_sha256,
            protocol.stage2_input_content_sha256,
            protocol.stage2_run_contract_sha256,
            protocol.reference_sha256,
            protocol.patch_sha256):
        if not _is_sha256(digest):
            raise Stage3IntegrityError(
                "Stage 3 protocol contains an invalid SHA-256")
    if (
            not protocol.stage2_checkpoint_chunk_sha256
            or not all(_is_sha256(item)
                       for item in protocol.stage2_checkpoint_chunk_sha256)):
        raise Stage3IntegrityError(
            "Stage 3 protocol checkpoint binding is invalid")
    return protocol

def _core_evaluation_from_mapping(raw: Mapping[str, Any]) -> Stage3CoreEvaluation:
    _exact_keys(raw, (item.name for item in dataclasses.fields(Stage3CoreEvaluation)),
                "core evaluation")
    total = _integer(raw["total_count"], "core.total_count", minimum=1)
    lost = _integer(raw["lost_count"], "core.lost_count", minimum=0)
    failure = _fraction(raw["failure_fraction"], "core.failure_fraction")
    _require_count_fraction(
        total=total, lost=lost, fraction=failure, role="core evaluation")
    case_count = _integer(raw["case_count"], "core.case_count", minimum=1)
    failed_cases = _integer(
        raw["failed_case_count"], "core.failed_case_count", minimum=0)
    if failed_cases > case_count:
        raise Stage3IntegrityError("core failed-case count is inconsistent")
    subset = _integer(raw["subset_size_px"], "core.subset_size_px", minimum=5)
    if subset % 2 == 0:
        raise Stage3IntegrityError("core subset size must be odd")
    return Stage3CoreEvaluation(
        candidate_id=_text(raw["candidate_id"], "core.candidate_id",
                           maximum_length=128),
        subset_size_px=subset,
        subpixel_method=_text(
            raw["subpixel_method"], "core.subpixel_method", maximum_length=64),
        icgn_interp=_text(raw["icgn_interp"], "core.icgn_interp",
                          maximum_length=64),
        step_size_px=_integer(raw["step_size_px"], "core.step_size_px", minimum=1),
        search_range_px=_integer(
            raw["search_range_px"], "core.search_range_px", minimum=1),
        case_count=case_count,
        total_count=total,
        lost_count=lost,
        failure_fraction=failure,
        displacement_rmse_px=_finite(
            raw["displacement_rmse_px"], "core.displacement_rmse_px",
            minimum=0.0),
        displacement_risk=_fraction(
            raw["displacement_risk"], "core.displacement_risk"),
        strain_rmse=_finite(raw["strain_rmse"], "core.strain_rmse", minimum=0.0),
        strain_risk=_fraction(raw["strain_risk"], "core.strain_risk"),
        short_wave_recovery=_bounded_finite(
            raw["short_wave_recovery"], "core.short_wave_recovery",
            minimum=0.0, maximum=2.0),
        elapsed_seconds=_finite(
            raw["elapsed_seconds"], "core.elapsed_seconds", minimum=0.0),
        failed_case_count=failed_cases,
    )


def _post_evaluation_from_mapping(
    raw: Mapping[str, Any],
) -> Stage3PostprocessEvaluation:
    _exact_keys(raw, (item.name for item in dataclasses.fields(
        Stage3PostprocessEvaluation)), "postprocess evaluation")
    total = _integer(raw["total_count"], "postprocess.total_count", minimum=1)
    lost = _integer(raw["lost_count"], "postprocess.lost_count", minimum=0)
    failure = _fraction(
        raw["failure_fraction"], "postprocess.failure_fraction")
    _require_count_fraction(
        total=total, lost=lost, fraction=failure, role="postprocess evaluation")
    return Stage3PostprocessEvaluation(
        candidate_id=_text(raw["candidate_id"], "postprocess.candidate_id",
                           maximum_length=256),
        core_candidate_id=_text(
            raw["core_candidate_id"], "postprocess.core_candidate_id",
            maximum_length=128),
        postprocess_id=_text(
            raw["postprocess_id"], "postprocess.postprocess_id",
            maximum_length=128),
        smoothing_sigma_grid=_finite(
            raw["smoothing_sigma_grid"], "postprocess.smoothing_sigma_grid",
            minimum=0.0),
        strain_window=_integer(
            raw["strain_window"], "postprocess.strain_window", minimum=1),
        displacement_regularization=_finite(
            raw["displacement_regularization"],
            "postprocess.displacement_regularization", minimum=0.0),
        total_count=total,
        lost_count=lost,
        failure_fraction=failure,
        displacement_rmse_px=_finite(
            raw["displacement_rmse_px"],
            "postprocess.displacement_rmse_px", minimum=0.0),
        displacement_risk=_fraction(
            raw["displacement_risk"], "postprocess.displacement_risk"),
        strain_rmse=_finite(
            raw["strain_rmse"], "postprocess.strain_rmse", minimum=0.0),
        strain_risk=_fraction(
            raw["strain_risk"], "postprocess.strain_risk"),
        balanced_displacement_risk=_fraction(
            raw["balanced_displacement_risk"],
            "postprocess.balanced_displacement_risk"),
        balanced_strain_risk=_fraction(
            raw["balanced_strain_risk"],
            "postprocess.balanced_strain_risk"),
        balanced_failure_fraction=_fraction(
            raw["balanced_failure_fraction"],
            "postprocess.balanced_failure_fraction"),
        worst_stratum_strain_risk=_fraction(
            raw["worst_stratum_strain_risk"],
            "postprocess.worst_stratum_strain_risk"),
        short_wave_recovery=_bounded_finite(
            raw["short_wave_recovery"], "postprocess.short_wave_recovery",
            minimum=0.0, maximum=2.0),
        virtual_gauge_length_px=_finite(
            raw["virtual_gauge_length_px"],
            "postprocess.virtual_gauge_length_px", minimum=0.0),
        regularization_length_px=_finite(
            raw["regularization_length_px"],
            "postprocess.regularization_length_px", minimum=0.0),
        failed_case_count=_integer(
            raw["failed_case_count"], "postprocess.failed_case_count",
            minimum=0),
    )


def _postprocess_stratum_from_mapping(
    raw: Mapping[str, Any],
) -> Stage3PostprocessStratumEvaluation:
    _exact_keys(
        raw,
        (item.name for item in dataclasses.fields(
            Stage3PostprocessStratumEvaluation)),
        "postprocess stratum",
    )
    total = _integer(
        raw["total_count"], "postprocess stratum.total_count", minimum=1)
    lost = _integer(
        raw["lost_count"], "postprocess stratum.lost_count", minimum=0)
    failure = _fraction(
        raw["failure_fraction"],
        "postprocess stratum.failure_fraction")
    _require_count_fraction(
        total=total,
        lost=lost,
        fraction=failure,
        role="postprocess stratum",
    )
    case_count = _integer(
        raw["case_count"], "postprocess stratum.case_count", minimum=1)
    failed_case_count = _integer(
        raw["failed_case_count"],
        "postprocess stratum.failed_case_count",
        minimum=0,
    )
    if failed_case_count > case_count:
        raise Stage3IntegrityError(
            "postprocess stratum failed-case count is inconsistent")
    return Stage3PostprocessStratumEvaluation(
        candidate_id=_text(
            raw["candidate_id"], "postprocess stratum.candidate_id",
            maximum_length=512),
        core_candidate_id=_text(
            raw["core_candidate_id"],
            "postprocess stratum.core_candidate_id",
            maximum_length=128),
        postprocess_id=_text(
            raw["postprocess_id"],
            "postprocess stratum.postprocess_id",
            maximum_length=128),
        truth_pair_id=_text(
            raw["truth_pair_id"],
            "postprocess stratum.truth_pair_id",
            maximum_length=128),
        noise_variant=_boolean(
            raw["noise_variant"],
            "postprocess stratum.noise_variant"),
        case_count=case_count,
        total_count=total,
        lost_count=lost,
        failure_fraction=failure,
        displacement_rmse_px=_finite(
            raw["displacement_rmse_px"],
            "postprocess stratum.displacement_rmse_px",
            minimum=0.0),
        displacement_risk=_fraction(
            raw["displacement_risk"],
            "postprocess stratum.displacement_risk"),
        strain_rmse=_finite(
            raw["strain_rmse"],
            "postprocess stratum.strain_rmse",
            minimum=0.0),
        strain_risk=_fraction(
            raw["strain_risk"],
            "postprocess stratum.strain_risk"),
        short_wave_recovery=_bounded_finite(
            raw["short_wave_recovery"],
            "postprocess stratum.short_wave_recovery",
            minimum=0.0,
            maximum=2.0),
        failed_case_count=failed_case_count,
    )


_WARNING_PRIMARY_INCOMPLETE = (
    "選ばれた主方式は、8種類の既知変形を無雑音と3回の雑音付き画像で試す計32条件のうち、少なくとも1条件で有効な計測点を得られませんでした。候補絞り込みには使用しません。"
)
_WARNING_NO_POSTPROCESS = (
    "6種類の平滑化幅、4種類のひずみ計算幅、5種類の変位正則化を組み合わせた120設定のうち、全32条件で有効な計測点を保った候補がありませんでした。候補絞り込みには使用しません。"
)
# The same two conditions as worded by versions before 1.1.7.
_WARNING_PRIMARY_INCOMPLETE_BEFORE_1_1_7 = (
    "選ばれた主方式は32条件のうち少なくとも1条件で有効な計測点を得られませんでした。候補絞り込みには使用しません。"
)
_WARNING_NO_POSTPROCESS_BEFORE_1_1_7 = (
    "120個の平滑化設定のうち、32条件すべてで有効な計測点を保った候補がありませんでした。候補絞り込みには使用しません。"
)


def _final_result_warnings(
    selection_warnings: Sequence[str],
    selected_primary_mode: str,
    primary_records: Sequence[Stage3CaseEvaluation],
    postprocess_shortlist_ids: Sequence[str],
    *,
    before_1_1_7: bool = False,
) -> tuple[str, ...]:
    """Return the warnings derived from a result state.

    ``before_1_1_7`` selects the wording written by versions before 1.1.7 for
    the same conditions, so results saved by those versions can be verified.
    """

    warnings = list(selection_warnings)
    if selected_primary_mode and not _core_has_scored_every_case(primary_records):
        warnings.append(
            _WARNING_PRIMARY_INCOMPLETE_BEFORE_1_1_7
            if before_1_1_7 else _WARNING_PRIMARY_INCOMPLETE
        )
    if selected_primary_mode and not postprocess_shortlist_ids:
        warnings.append(
            _WARNING_NO_POSTPROCESS_BEFORE_1_1_7
            if before_1_1_7 else _WARNING_NO_POSTPROCESS
        )
    return tuple(warnings)


def _comparison_summary_ja(
    selected_primary_mode: str,
    development_usable: bool,
) -> str:
    """Return the only report summary allowed for a derived result state."""

    if not selected_primary_mode:
        return (
            "4つの位置推定方式を同じ4条件（既知の変位・ひずみを与えた生成画像）で比較しましたが、"
            "すべての方式に有効点を得られない条件がありました。"
            "残りの生成画像と後処理設定の比較は実行していません。"
        )
    label = SUBPIXEL_MODE_LABELS_JA[selected_primary_mode]
    if development_usable:
        return (
            "4つの位置推定方式を同じ4条件（既知の変位・ひずみを与えた生成画像）で比較し、"
            f"{label}を主方式として選びました。この方式だけを、8種類の既知変形に無雑音画像と3回の雑音付き画像を用意した計32条件へ広げました。"
            "後処理は6種類の平滑化幅、4種類のひずみ計算幅、"
            "5種類の変位正則化を組み合わせた120設定を比較しました。"
            "生成画像での比較結果であり、実測画像での精度や設定の採用を保証しません。"
        )
    return (
        "4つの位置推定方式を同じ4条件（既知の変位・ひずみを与えた生成画像）で比較し、"
        f"{label}を主方式として選びました。この方式だけを、8種類の既知変形に無雑音画像と3回の雑音付き画像を用意した計32条件へ広げました。"
        "ただし、全32条件と120種類の後処理設定を通して有効な候補を確認できなかったため、"
        "設定の候補絞り込みには使用しません。"
    )


def _comparison_summary_ja_before_1_1_7(
    selected_primary_mode: str,
    development_usable: bool,
) -> str:
    """Summary exactly as written by versions before 1.1.7.

    Results with the same schema were written with this wording until version
    1.1.7 reworded the texts.  The conditions are unchanged, so an older result
    is accepted only when this function reproduces its summary from its data.
    """

    if not selected_primary_mode:
        return (
            "4つの位置推定方式を同じ4条件で比較しましたが、"
            "すべての方式に有効点を得られない条件がありました。"
            "誤った平滑化候補を出さないため残り28条件と平滑化比較は実行していません。"
        )
    label = SUBPIXEL_MODE_LABELS_JA[selected_primary_mode]
    if development_usable:
        return (
            "4つの位置推定方式を同じ4条件で比較し、"
            f"{label}を主方式として選び、この方式だけを32条件へ広げました。"
            "平滑化は6種類の平滑化幅、4種類のひずみ計算幅、"
            "5種類の変位正則化を組み合わせた120設定を比較しました。"
            "この結果は開発用の候補絞り込みであり、最終採用や適用許可ではありません。"
        )
    return (
        "4つの位置推定方式を同じ4条件で比較し、"
        f"{label}を主方式として選び、この方式だけを32条件へ広げました。"
        "ただし、全32条件または120個の平滑化設定を通して有効な候補を確認できなかったため、"
        "候補絞り込みには使用しません。最終採用や適用許可でもありません。"
    )


def _result_from_mapping(value: Mapping[str, Any]) -> Stage3KnownTruthResult:
    """Parse a result and independently re-derive every selection/aggregate."""

    _exact_keys(
        value,
        (item.name for item in dataclasses.fields(Stage3KnownTruthResult)),
        "Stage 3 result",
    )
    if value.get("schema") != RESULT_SCHEMA:
        raise Stage3IntegrityError("unknown Stage 3 result schema")
    raw_protocol = value.get("protocol")
    raw_cases = value.get("case_evaluations")
    raw_core = value.get("core_evaluations")
    raw_primary_full = value.get("primary_full_evaluation")
    raw_post = value.get("postprocess_evaluations")
    raw_strata = value.get("postprocess_strata")
    if not isinstance(raw_protocol, Mapping):
        raise Stage3IntegrityError("Stage 3 result protocol is invalid")
    if not isinstance(raw_cases, list) or len(raw_cases) not in (
            len(SUBPIXEL_MODES) * len(GUARD_CASE_IDS),
            EXPECTED_DIC_RUN_COUNT):
        raise Stage3IntegrityError("invalid Stage 3 case result inventory")
    if not isinstance(raw_core, list) or len(raw_core) != len(SUBPIXEL_MODES):
        raise Stage3IntegrityError("invalid Stage 3 guard aggregate inventory")
    if raw_primary_full is not None and not isinstance(raw_primary_full, Mapping):
        raise Stage3IntegrityError(
            "Stage 3 primary full aggregate is invalid")
    if not isinstance(raw_post, list) or len(raw_post) not in (
            0, len(POSTPROCESS_GRID)):
        raise Stage3IntegrityError(
            "invalid Stage 3 postprocess result inventory")
    if not isinstance(raw_strata, list) or len(raw_strata) not in (
            0, len(POSTPROCESS_GRID) * 16):
        raise Stage3IntegrityError(
            "invalid Stage 3 postprocess stratum inventory")
    if not all(isinstance(raw, Mapping) for raw in raw_cases):
        raise Stage3IntegrityError("Stage 3 case result row is invalid")
    if not all(isinstance(raw, Mapping) for raw in raw_core):
        raise Stage3IntegrityError("Stage 3 core result row is invalid")
    if not all(isinstance(raw, Mapping) for raw in raw_post):
        raise Stage3IntegrityError(
            "Stage 3 postprocess result row is invalid")
    if not all(isinstance(raw, Mapping) for raw in raw_strata):
        raise Stage3IntegrityError(
            "Stage 3 postprocess stratum row is invalid")
    for list_name in (
            "core_shortlist_ids",
            "postprocess_shortlist_ids",
            "warnings",
            "limitations",
            "stage2_checkpoint_chunk_sha256"):
        if not isinstance(value[list_name], list):
            raise Stage3IntegrityError(
                f"{list_name} must be a JSON list")

    protocol = _protocol_from_mapping(raw_protocol)
    cases = tuple(_record_from_mapping(raw) for raw in raw_cases)
    core = tuple(_core_evaluation_from_mapping(raw) for raw in raw_core)
    primary_full = (
        None if raw_primary_full is None
        else _core_evaluation_from_mapping(raw_primary_full))
    post = tuple(_post_evaluation_from_mapping(raw) for raw in raw_post)
    strata = tuple(
        _postprocess_stratum_from_mapping(raw) for raw in raw_strata)
    core_shortlist = tuple(_text(
        item, "core shortlist ID", maximum_length=128)
        for item in value["core_shortlist_ids"])
    post_shortlist = tuple(_text(
        item, "postprocess shortlist ID", maximum_length=256)
        for item in value["postprocess_shortlist_ids"])
    warnings = tuple(_text(
        item, "Stage 3 warning", maximum_length=2048)
        for item in value["warnings"])
    limitations = tuple(_text(
        item, "Stage 3 limitation", maximum_length=2048)
        for item in value["limitations"])
    checkpoint_hashes = tuple(_text(
        item, "Stage 2 checkpoint SHA-256", maximum_length=64)
        for item in value["stage2_checkpoint_chunk_sha256"])

    result = Stage3KnownTruthResult(
        protocol=protocol,
        protocol_sha256=_text(
            value["protocol_sha256"], "protocol_sha256",
            maximum_length=64),
        stage2_result_sha256=_text(
            value["stage2_result_sha256"], "stage2_result_sha256",
            maximum_length=64),
        stage2_input_content_sha256=_text(
            value["stage2_input_content_sha256"],
            "stage2_input_content_sha256", maximum_length=64),
        stage2_run_contract_sha256=_text(
            value["stage2_run_contract_sha256"],
            "stage2_run_contract_sha256", maximum_length=64),
        stage2_input_file_count=_integer(
            value["stage2_input_file_count"],
            "stage2_input_file_count", minimum=1),
        stage2_input_total_size_bytes=_integer(
            value["stage2_input_total_size_bytes"],
            "stage2_input_total_size_bytes", minimum=1),
        stage2_checkpoint_run_path=_text(
            value["stage2_checkpoint_run_path"],
            "stage2_checkpoint_run_path"),
        stage2_checkpoint_chunk_sha256=checkpoint_hashes,
        source_path=_text(value["source_path"], "source_path"),
        status=_text(value["status"], "status", maximum_length=64),
        technical_complete=_boolean(
            value["technical_complete"], "technical_complete"),
        development_usable=_boolean(
            value["development_usable"], "development_usable"),
        development_only=_boolean(
            value["development_only"], "development_only"),
        final_qualification=_boolean(
            value["final_qualification"], "final_qualification"),
        apply_authorized=_boolean(
            value["apply_authorized"], "apply_authorized"),
        holdout_opened=_boolean(
            value["holdout_opened"], "holdout_opened"),
        comparison_summary_ja=_text(
            value["comparison_summary_ja"],
            "comparison_summary_ja", maximum_length=8192),
        selected_primary_mode=_text(
            value["selected_primary_mode"],
            "selected_primary_mode",
            allow_empty=True,
            maximum_length=64),
        primary_selection_reason=_text(
            value["primary_selection_reason"],
            "primary_selection_reason",
            maximum_length=64),
        subpixel_guard_consistent=_boolean(
            value["subpixel_guard_consistent"],
            "subpixel_guard_consistent"),
        warnings=warnings,
        case_evaluations=cases,
        core_evaluations=core,
        primary_full_evaluation=primary_full,
        postprocess_evaluations=post,
        postprocess_strata=strata,
        core_shortlist_ids=core_shortlist,
        postprocess_shortlist_ids=post_shortlist,
        case_count=_integer(
            value["case_count"], "case_count", minimum=1),
        dic_run_count=_integer(
            value["dic_run_count"], "dic_run_count", minimum=1),
        checkpoint_record_count=_integer(
            value["checkpoint_record_count"],
            "checkpoint_record_count", minimum=0),
        checkpoint_reused_count=_integer(
            value["checkpoint_reused_count"],
            "checkpoint_reused_count", minimum=0),
        elapsed_seconds=_finite(
            value["elapsed_seconds"], "elapsed_seconds", minimum=0.0),
        limitations=limitations,
        scientific_payload_sha256=_text(
            value["scientific_payload_sha256"],
            "scientific_payload_sha256", maximum_length=64),
        schema=_text(value["schema"], "schema", maximum_length=128),
        result_sha256=_text(
            value["result_sha256"], "result_sha256", maximum_length=64),
    )

    if not _is_sha256(result.result_sha256):
        raise Stage3IntegrityError("invalid Stage 3 result SHA-256")
    if _sha256(result._payload_without_hash()) != result.result_sha256:
        raise Stage3IntegrityError("Stage 3 result self-hash mismatch")
    if result.status != "development_complete" or not (
            result.technical_complete
            and result.development_only
            and not result.final_qualification
            and not result.apply_authorized
            and not result.holdout_opened):
        raise Stage3IntegrityError(
            "Stage 3 result is not a complete development-only result")
    if result.primary_selection_reason not in (
            "preferred_within_tolerance",
            "minimum_regret_fallback",
            "no_eligible_mode"):
        raise Stage3IntegrityError(
            "unknown Stage 3 primary-selection reason")
    if not _is_sha256(result.scientific_payload_sha256):
        raise Stage3IntegrityError(
            "invalid scientific payload SHA-256")
    for digest in (
            result.protocol_sha256,
            result.stage2_result_sha256,
            result.stage2_input_content_sha256,
            result.stage2_run_contract_sha256):
        if not _is_sha256(digest):
            raise Stage3IntegrityError(
                "Stage 3 result provenance is invalid")
    if (
            not result.stage2_checkpoint_chunk_sha256
            or not all(_is_sha256(item)
                       for item in result.stage2_checkpoint_chunk_sha256)):
        raise Stage3IntegrityError(
            "Stage 3 checkpoint provenance is invalid")

    protocol_bindings = (
        (result.protocol_sha256, protocol.protocol_sha256),
        (result.stage2_result_sha256, protocol.stage2_result_sha256),
        (result.stage2_input_content_sha256,
         protocol.stage2_input_content_sha256),
        (result.stage2_run_contract_sha256,
         protocol.stage2_run_contract_sha256),
        (result.stage2_input_file_count,
         protocol.stage2_input_file_count),
        (result.stage2_input_total_size_bytes,
         protocol.stage2_input_total_size_bytes),
        (result.stage2_checkpoint_run_path,
         protocol.stage2_checkpoint_run_path),
        (result.stage2_checkpoint_chunk_sha256,
         protocol.stage2_checkpoint_chunk_sha256),
        (result.source_path, protocol.source_path),
        (result.limitations, protocol.limitations),
    )
    if any(left != right for left, right in protocol_bindings):
        raise Stage3IntegrityError(
            "Stage 3 result protocol binding is inconsistent")
    if result.case_count != CASE_COUNT:
        raise Stage3IntegrityError(
            "Stage 3 result truth-case count is inconsistent")
    if len(set(result.core_shortlist_ids)) != len(
            result.core_shortlist_ids):
        raise Stage3IntegrityError(
            "Stage 3 core shortlist contains duplicates")
    if len(set(result.postprocess_shortlist_ids)) != len(
            result.postprocess_shortlist_ids):
        raise Stage3IntegrityError(
            "Stage 3 postprocess shortlist contains duplicates")

    selected_subset = protocol.provisional_subset_size_px
    condition_by_candidate: dict[str, tuple[str, str, str]] = {}
    for mode in protocol.subpixel_modes:
        subpixel, interp = _mode_parameters(mode)
        condition_by_candidate[f"s{selected_subset}_{mode}"] = (
            mode, subpixel, interp)
    seen_pairs: set[tuple[str, str]] = set()
    for record in result.case_evaluations:
        _verify_record_against_protocol(protocol, record)
        condition = condition_by_candidate.get(record.candidate_id)
        if condition is None or (
                record.subpixel_method,
                record.icgn_interp) != condition[1:]:
            raise Stage3IntegrityError(
                "Stage 3 case belongs to an unknown condition")
        pair = (record.candidate_id, record.case_id)
        if pair in seen_pairs:
            raise Stage3IntegrityError(
                "Stage 3 case inventory contains duplicates")
        seen_pairs.add(pair)

    guard_pairs = {
        (f"s{selected_subset}_{mode}", case_id)
        for mode in protocol.subpixel_modes
        for case_id in protocol.guard_case_ids
    }
    guard_records = tuple(
        record for record in result.case_evaluations
        if (record.candidate_id, record.case_id) in guard_pairs)
    (
        selected_mode,
        selection_reason,
        preferred_consistent,
        selection_warnings,
        recomputed_core,
    ) = _select_primary_mode(protocol, guard_records)
    if (
            result.selected_primary_mode != selected_mode
            or result.primary_selection_reason != selection_reason
            or result.subpixel_guard_consistent != preferred_consistent
            or result.core_evaluations != recomputed_core):
        raise Stage3IntegrityError(
            "Stage 3 primary selection is inconsistent")

    expected_pairs = set(guard_pairs)
    selected_candidate_id = (
        f"s{selected_subset}_{selected_mode}"
        if selected_mode else "")
    if selected_mode:
        expected_pairs.update(
            (selected_candidate_id, case_id)
            for case_id in protocol.primary_completion_case_ids)
    if seen_pairs != expected_pairs:
        raise Stage3IntegrityError(
            "Stage 3 dynamic execution inventory is incomplete")
    expected_dic_count = (
        EXPECTED_DIC_RUN_COUNT if selected_mode
        else len(guard_pairs))
    if (
            result.dic_run_count != expected_dic_count
            or result.dic_run_count != len(result.case_evaluations)):
        raise Stage3IntegrityError(
            "Stage 3 result DIC run count is inconsistent")

    for record in result.case_evaluations:
        expected_post_count = (
            len(POSTPROCESS_GRID)
            if selected_mode
            and record.candidate_id == selected_candidate_id
            else 0)
        if len(record.postprocess) != expected_post_count:
            raise Stage3IntegrityError(
                "Stage 3 postprocess was evaluated outside the selected primary mode")

    primary_records = tuple(
        record for record in result.case_evaluations
        if selected_mode
        and record.candidate_id == selected_candidate_id)
    recomputed_primary_full = (
        _aggregate_core(primary_records)
        if selected_mode else None)
    if result.primary_full_evaluation != recomputed_primary_full:
        raise Stage3IntegrityError(
            "Stage 3 primary full-bank aggregate is inconsistent")
    if any(row.case_count != len(GUARD_CASE_IDS) for row in recomputed_core):
        raise Stage3IntegrityError(
            "Stage 3 guard aggregate denominator is inconsistent")
    if recomputed_primary_full is not None and (
            recomputed_primary_full.case_count != CASE_COUNT):
        raise Stage3IntegrityError(
            "Stage 3 primary full-bank case count is inconsistent")

    case_specs = {
        spec.case_id: spec for spec in protocol.case_specs
    }
    if selected_mode:
        recomputed_post, recomputed_strata = _aggregate_post(
            recomputed_primary_full, primary_records, case_specs,
            calculation_contract_version=protocol.calculation_contract_version)
    else:
        recomputed_post, recomputed_strata = (), ()
    if (
            result.postprocess_evaluations != recomputed_post
            or result.postprocess_strata != recomputed_strata):
        raise Stage3IntegrityError(
            "Stage 3 postprocess aggregate is inconsistent")

    eligible_guard_ids = {
        f"s{selected_subset}_{mode}"
        for mode in protocol.subpixel_modes
        if _core_has_scored_every_case(tuple(
            record for record in guard_records
            if record.candidate_id == f"s{selected_subset}_{mode}"))
    }
    eligible_core = tuple(
        row for row in recomputed_core
        if row.candidate_id in eligible_guard_ids)
    expected_core_shortlist = tuple(
        row.candidate_id
        for row in diagnostic_pareto_shortlist(eligible_core))
    expected_post_shortlist = tuple(
        row.candidate_id
        for row in diagnostic_pareto_shortlist(tuple(
            row for row in recomputed_post
            if _postprocess_has_scored_every_case(
                primary_records, row.postprocess_id))))
    if (
            result.core_shortlist_ids != expected_core_shortlist
            or result.postprocess_shortlist_ids
            != expected_post_shortlist):
        raise Stage3IntegrityError(
            "Stage 3 shortlist is inconsistent")

    expected_usable = bool(
        selected_mode
        and _core_has_scored_every_case(primary_records)
        and expected_post_shortlist)
    if result.development_usable != expected_usable:
        raise Stage3IntegrityError(
            "Stage 3 development usability is inconsistent")
    # The texts are derived from the verified data.  A result written by a
    # version before 1.1.7 used an older wording for the same conditions; it
    # is accepted only when both texts match that one wording, so no check is
    # weakened.  The saved texts stay unchanged because the hashes below
    # cover them; no screen or report shows these two fields (reports are
    # rebuilt from the numeric data by the current code).
    accepted_texts = {
        (
            _comparison_summary_ja(selected_mode, expected_usable),
            _final_result_warnings(
                selection_warnings,
                selected_mode,
                primary_records,
                expected_post_shortlist,
            ),
        ),
        (
            _comparison_summary_ja_before_1_1_7(
                selected_mode, expected_usable),
            _final_result_warnings(
                selection_warnings,
                selected_mode,
                primary_records,
                expected_post_shortlist,
                before_1_1_7=True,
            ),
        ),
    }
    if result.comparison_summary_ja not in {
            summary for summary, _warnings in accepted_texts}:
        raise Stage3IntegrityError(
            "Stage 3 comparison summary is inconsistent")
    if (result.comparison_summary_ja, result.warnings) not in accepted_texts:
        raise Stage3IntegrityError(
            "Stage 3 warning inventory is inconsistent")

    if not (
            0 <= result.checkpoint_reused_count
            <= result.checkpoint_record_count
            <= result.dic_run_count):
        raise Stage3IntegrityError(
            "Stage 3 checkpoint accounting is inconsistent")
    if result.checkpoint_record_count not in (
            0, result.dic_run_count):
        raise Stage3IntegrityError(
            "Stage 3 checkpoint publication is incomplete")

    scientific_material = _scientific_result_material(
        protocol_sha256=result.protocol_sha256,
        case_evaluations=result.case_evaluations,
        core_evaluations=result.core_evaluations,
        primary_full_evaluation=result.primary_full_evaluation,
        postprocess_evaluations=result.postprocess_evaluations,
        postprocess_strata=result.postprocess_strata,
        core_shortlist_ids=result.core_shortlist_ids,
        postprocess_shortlist_ids=result.postprocess_shortlist_ids,
        selected_primary_mode=result.selected_primary_mode,
        primary_selection_reason=result.primary_selection_reason,
        subpixel_guard_consistent=result.subpixel_guard_consistent,
        warnings=result.warnings,
        development_usable=result.development_usable,
    )
    if _sha256(scientific_material) != result.scientific_payload_sha256:
        raise Stage3IntegrityError(
            "Stage 3 scientific payload hash mismatch")
    return result

def _normalise_roi(
    roi: Optional[tuple[int, int, int, int]], shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    height, width = shape
    if roi is None:
        return (0, 0, width, height)
    if len(roi) != 4:
        raise Stage3KnownTruthError("ROI must contain x, y, width and height")
    values = tuple(int(v) for v in roi)
    if any(float(raw) != parsed for raw, parsed in zip(roi, values)):
        raise Stage3KnownTruthError("ROI values must be integers")
    x, y, w, h = values
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise Stage3KnownTruthError("ROI is outside the reference image")
    return values


def _stage2_motion_p95(result: Stage2SimpleOptimizationResult) -> float:
    values = []
    for summary in (result.fixed_reference, result.adjacent_reference):
        mapping = getattr(summary, "motion_p95_px", {})
        if isinstance(mapping, Mapping):
            for key in ("p95", "maximum", "median"):
                raw = mapping.get(key)
                if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                    values.append(abs(float(raw)))
                    break
    return max(values, default=0.75)


def _case_specs(
    result: Stage2SimpleOptimizationResult,
    patch: np.ndarray,
    patch_shape: tuple[int, int],
    subset_size_px: int,
    calculation_contract_version: str,
) -> tuple[Stage3CaseSpec, ...]:
    height, width = patch_shape
    selected = int(subset_size_px)
    search = int(result.search_range_px)
    observed = min(max(0.75, _stage2_motion_p95(result)), max(0.75, search - 2.0))
    baseline_gauge = float(selected + 2 * DEVELOPMENT_STEP_SIZE_PX)
    if min(width, height) < 7.0 * baseline_gauge:
        raise Stage3KnownTruthError(
            "reference patch is shorter than seven baseline gauge lengths")
    intensity = _dic_luminance(patch)
    intensity_span = float(np.max(intensity) - np.min(intensity))
    intensity_scale = max(1.0, float(np.max(np.abs(intensity))))
    if (
            not math.isfinite(intensity_span)
            or intensity_span <= np.finfo(np.float64).eps * intensity_scale * 16.0):
        raise Stage3KnownTruthError("reference patch has no usable intensity variation")
    intensity_std = float(np.std(intensity)) if intensity.size else 0.0
    if not math.isfinite(intensity_std) or intensity_std <= 0.0:
        raise Stage3KnownTruthError("reference patch has no usable intensity variation")
    noise_floor = 1.0 if np.issubdtype(patch.dtype, np.integer) else np.finfo(
        np.float32).eps
    noise_sigma = max(noise_floor, 0.04 * intensity_std)
    base = (
        ("translation_subpixel", "translation", TRANSLATION_RENDERER_ID, 0,
         (0.17, -0.13), (0.0, 0.0), (1.0, 1.0), 0.0, 0.0),
        ("translation_observed", "translation", TRANSLATION_RENDERER_ID, 0,
         (observed, -0.7 * observed), (0.0, 0.0), (1.0, 1.0), 0.0, 0.0),
        ("sinusoidal_short", "sinusoidal", SPLINE_RENDERER_ID, 3,
         (0.23, -0.19), (0.15, 0.12),
         (2.0 * baseline_gauge, 2.0 * baseline_gauge), 0.0, 0.0),
        ("sinusoidal_medium", "sinusoidal", SPLINE_RENDERER_ID, 3,
         (0.23, -0.19), (0.15, 0.12),
         (4.0 * baseline_gauge, 4.0 * baseline_gauge), 0.0, 0.0),
        ("sinusoidal_long", "sinusoidal", SPLINE_RENDERER_ID, 3,
         (0.23, -0.19), (0.15, 0.12),
         (6.0 * baseline_gauge, 6.0 * baseline_gauge), 0.0, 0.0),
        ("local_sharp", "local", SPLINE_RENDERER_ID, 5,
         (0.0, 0.0), (0.0, 0.0), (1.0, 1.0),
         1.0 * baseline_gauge, 0.005),
        ("local_medium", "local", SPLINE_RENDERER_ID, 5,
         (0.0, 0.0), (0.0, 0.0), (1.0, 1.0),
         2.0 * baseline_gauge, 0.005),
        ("local_broad", "local", SPLINE_RENDERER_ID, 5,
         (0.0, 0.0), (0.0, 0.0), (1.0, 1.0),
         3.0 * baseline_gauge, 0.005),
    )
    specs: list[Stage3CaseSpec] = []
    for pair_index, (pair_id, kind, renderer_id, interpolation_order, shift,
                     amplitude, period, local_radius, peak_strain) in enumerate(base):
        for replica_index in range(0, NOISY_REPLICA_COUNT + 1):
            noisy = replica_index > 0
            specs.append(Stage3CaseSpec(
                case_id=(
                    f"{pair_id}_noisy_r{replica_index:02d}"
                    if noisy else f"{pair_id}_clean"),
                truth_pair_id=pair_id,
                kind=kind,
                renderer_id=renderer_id,
                interpolation_order=int(interpolation_order),
                noise_variant=noisy,
                noise_replica_index=replica_index,
                noise_sigma=noise_sigma if noisy else 0.0,
                noise_seed=_registered_noise_seed(
                    calculation_contract_version, pair_index, replica_index),
                shift_xy_px=shift,
                amplitude_xy_px=amplitude,
                period_xy_px=period,
                local_radius_px=local_radius,
                local_peak_strain=peak_strain,
            ))
    return tuple(specs)


def _dic_luminance(image: np.ndarray) -> np.ndarray:
    """Return the spatial luminance used to judge whether DIC texture exists.

    Product DIC converts BGR/BGRA images to grayscale before matching.  The
    alpha channel and constant differences between colour channels therefore
    cannot count as spatial texture here either.
    """

    values = np.asarray(image)
    if values.ndim == 2:
        return np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] not in (3, 4):
        raise Stage3KnownTruthError(
            "reference image must be grayscale, BGR, or BGRA")
    try:
        gray = cv2.cvtColor(values, cv2.COLOR_BGR2GRAY)
    except cv2.error as exc:
        raise Stage3KnownTruthError(
            "reference colour dtype is unsupported by product grayscale conversion") from exc
    return np.asarray(gray, dtype=np.float64)


def _expected_scoring_point_count_from_spec(
    patch_shape: tuple[int, int],
    subset_size_px: int,
    step_size_px: int,
    spec: Stage3CaseSpec,
) -> int:
    """Reconstruct the registered denominator without trusting saved counts."""

    ref_x, ref_y = _registered_scoring_grid(
        patch_shape, subset_size_px, step_size_px)
    if spec.kind != "local":
        count = int(ref_x.size)
    else:
        count = int(_registered_strain_norms(
            patch_shape, ref_x, ref_y, spec).size)
    if count < 1:
        raise ValueError("registered scoring mask is empty")
    return count


def _registered_scoring_grid(
    patch_shape: tuple[int, int],
    subset_size_px: int,
    step_size_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the registered scoring points in patch coordinates."""

    height, width = (int(value) for value in patch_shape)
    subset = int(subset_size_px)
    step = int(step_size_px)
    if height < 1 or width < 1 or subset < 5 or subset % 2 == 0 or step < 1:
        raise ValueError("invalid registered scoring geometry")
    half = subset // 2
    xs = np.arange(half, width - half, step, dtype=np.float64)
    ys = np.arange(half, height - half, step, dtype=np.float64)
    if xs.size == 0 or ys.size == 0:
        raise ValueError("registered scoring grid is empty")
    ref_x, ref_y = np.meshgrid(xs, ys)
    return ref_x, ref_y


def _registered_strain_norms(
    patch_shape: tuple[int, int],
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    spec: Stage3CaseSpec,
) -> np.ndarray:
    """Return the true strain norm at every point the score counts.

    A local case keeps only the points of its registered 5% signal mask.
    """

    height, width = (int(value) for value in patch_shape)
    local = spec.kind == "local"
    truth = (
        LocalContactTruth(
            center=(0.5 * float(width - 1), 0.5 * float(height - 1)),
            radius=float(spec.local_radius_px),
            peak_strain=float(spec.local_peak_strain),
        )
        if local else DisplacementTruth(
            offset=tuple(float(value) for value in spec.shift_xy_px),
            amplitude=tuple(float(value) for value in spec.amplitude_xy_px),
            origin=(0.0, 0.0),
            period=tuple(float(value) for value in spec.period_xy_px),
        )
    )
    exx, eyy, exy = truth.engineering_strain(ref_x, ref_y)
    magnitude = np.sqrt(exx * exx + eyy * eyy + 2.0 * exy * exy)
    keep = np.isfinite(magnitude)
    if local:
        keep &= magnitude >= abs(float(spec.local_peak_strain)) * 0.05
    return magnitude[keep]


def registered_truth_strain_summary(
    patch_shape: tuple[int, int],
    subset_size_px: int,
    step_size_px: int,
    spec: Stage3CaseSpec,
) -> tuple[float, float]:
    """Return the largest true strain and the strain-error denominator.

    Results do not store the denominator, so the report recomputes it from the
    analytic truth, on the same points and with the same rule as _score_fields.
    The largest strain is the maximum of the field itself, which can lie
    between grid points.  In a wave, norm^2 = (a^2 + b^2) * (cos cos)^2 +
    (c^2 / 2) * (sin sin)^2, and the two squared factors add up to at most one.
    """

    ref_x, ref_y = _registered_scoring_grid(
        patch_shape, subset_size_px, step_size_px)
    magnitude = _registered_strain_norms(patch_shape, ref_x, ref_y, spec)
    if magnitude.size == 0:
        raise ValueError("registered scoring mask is empty")
    if spec.kind == "local":
        peak = abs(float(spec.local_peak_strain))
    else:
        amplitude_x, amplitude_y = (float(v) for v in spec.amplitude_xy_px)
        kx, ky = (2.0 * math.pi / float(v) for v in spec.period_xy_px)
        peak = max(
            math.hypot(amplitude_x * kx, amplitude_y * ky),
            abs(amplitude_x * ky + amplitude_y * kx) / math.sqrt(2.0),
        )
    return peak, max(1.0e-5, float(np.percentile(magnitude, 95.0)))


def build_stage3_known_truth_protocol(
    stage2_result: Stage2SimpleOptimizationResult,
    reference_image: np.ndarray,
    roi: Optional[tuple[int, int, int, int]] = None,
    *,
    subset_size_px: Optional[int] = None,
    pixel_scale_mm_per_px: Optional[float] = None,
) -> Stage3KnownTruthProtocol:
    """Freeze a deterministic known-truth comparison before results.

    ``subset_size_px`` may select any subset that was actually evaluated by
    the validated real-image comparison.  Omitting it preserves the
    automatically recommended subset.  The override is recorded in the
    protocol and never mutates the upstream result.

    ``pixel_scale_mm_per_px`` is recorded for the result screen and changes no
    calculation.
    """

    if pixel_scale_mm_per_px is not None:
        pixel_scale_mm_per_px = _pixel_scale(pixel_scale_mm_per_px)
    if not isinstance(stage2_result, Stage2SimpleOptimizationResult):
        raise Stage3KnownTruthError("a validated Stage 2 result is required")
    # Re-run the complete Stage 2 public-schema validation.  Checking only
    # its three pass flags would accept a dataclass whose selected subset no
    # longer agrees with its plateau/candidate evidence.
    try:
        stage2_result = Stage2SimpleOptimizationResult.from_json(
            stage2_result.to_json())
    except (TypeError, ValueError) as exc:
        raise Stage3KnownTruthError(
            "Stage 2 result failed its strict self-consistency check") from exc
    if not (
        stage2_result.step2_passed
        and stage2_result.technical_complete
        and stage2_result.scientific_usable_for_stage3_design
    ):
        raise Stage3KnownTruthError("Stage 2 is not complete and usable for Stage 3")
    if not _is_sha256(stage2_result.input_content_sha256):
        raise Stage3KnownTruthError("Stage 2 input content SHA-256 is missing")
    if not _is_sha256(stage2_result.run_contract_sha256):
        raise Stage3KnownTruthError("Stage 2 run contract SHA-256 is missing")
    if int(stage2_result.input_file_count) < 1:
        raise Stage3KnownTruthError("Stage 2 input file inventory is missing")
    if int(stage2_result.input_total_size_bytes) < 1:
        raise Stage3KnownTruthError("Stage 2 input size is missing")
    if not str(stage2_result.checkpoint_run_path):
        raise Stage3KnownTruthError("Stage 2 checkpoint provenance is missing")
    if not stage2_result.checkpoint_chunk_sha256 or not all(
            _is_sha256(value) for value in stage2_result.checkpoint_chunk_sha256):
        raise Stage3KnownTruthError("Stage 2 checkpoint hashes are missing")
    if int(stage2_result.search_range_px) < 3:
        raise Stage3KnownTruthError(
            "Stage 2 search range is too small for the Stage 3 truth bank")

    stage2_roi = (
        None if stage2_result.roi_xywh is None
        else tuple(int(v) for v in stage2_result.roi_xywh)
    )
    requested_roi = None if roi is None else tuple(int(v) for v in roi)
    if requested_roi != stage2_roi:
        raise Stage3KnownTruthError(
            "Stage 3 ROI differs from the ROI validated by Stage 2")

    reference = np.asarray(reference_image)
    if (
            reference.ndim not in (2, 3)
            or (reference.ndim == 3 and reference.shape[2] not in (3, 4))
            or reference.shape[0] < 2
            or reference.shape[1] < 2):
        raise Stage3KnownTruthError("reference image geometry is invalid")
    if (
            not np.issubdtype(reference.dtype, np.number)
            or np.issubdtype(reference.dtype, np.complexfloating)
            or not np.all(np.isfinite(reference))):
        raise Stage3KnownTruthError("reference image must contain finite numeric pixels")
    source_roi = _normalise_roi(roi, reference.shape[:2])
    x, y, width, height = source_roi
    recommended_subset = int(stage2_result.selected_subset_size_px)
    selected_subset = (
        recommended_subset
        if subset_size_px is None else int(subset_size_px)
    )
    if selected_subset < 5 or selected_subset % 2 == 0:
        raise Stage3KnownTruthError(
            "selected subset must be odd and at least 5")
    evaluated_subsets = {
        int(candidate.subset_size_px)
        for candidate in stage2_result.candidates
    }
    if selected_subset not in evaluated_subsets:
        raise Stage3KnownTruthError(
            "selected subset was not evaluated by the real-image comparison")
    baseline_gauge = selected_subset + 2 * DEVELOPMENT_STEP_SIZE_PX
    required_axis = 7 * baseline_gauge
    preferred_axis = max(MAX_DEVELOPMENT_PATCH_AXIS, required_axis)
    patch_width = min(width, preferred_axis)
    patch_height = min(height, preferred_axis)
    patch_x = x + (width - patch_width) // 2
    patch_y = y + (height - patch_height) // 2
    patch_roi = (patch_x, patch_y, patch_width, patch_height)
    if patch_width < required_axis or patch_height < required_axis:
        raise Stage3KnownTruthError(
            "reference ROI is shorter than seven baseline gauge lengths")
    patch = np.ascontiguousarray(reference[
        patch_y:patch_y + patch_height, patch_x:patch_x + patch_width])
    cases = _case_specs(
        stage2_result,
        patch,
        patch.shape[:2],
        selected_subset,
        CALCULATION_CONTRACT_VERSION,
    )
    stage2_payload = stage2_result.to_public_dict()
    stage2_hash = str(stage2_payload.get("result_sha256", ""))
    if not _is_sha256(stage2_hash):
        raise Stage3KnownTruthError("Stage 2 result self-hash is invalid")
    candidates = (Stage3CoreCandidate(
        f"subset_{selected_subset}", selected_subset),)
    expected_counts = tuple(
        (
            candidate.subset_size_px,
            spec.case_id,
            _expected_scoring_point_count_from_spec(
                patch.shape[:2],
                candidate.subset_size_px,
                DEVELOPMENT_STEP_SIZE_PX,
                spec,
            ),
        )
        for candidate in candidates
        for spec in cases
    )
    case_ids = tuple(spec.case_id for spec in cases)
    if not all(case_id in case_ids for case_id in GUARD_CASE_IDS):
        raise Stage3KnownTruthError(
            "registered guard case is missing from the truth bank")
    guard_inventory = tuple(
        Stage3GuardRunSpec(
            candidate_id=f"s{selected_subset}_{mode}",
            subset_size_px=selected_subset,
            subpixel_mode=mode,
            case_id=case_id,
        )
        for mode in SUBPIXEL_MODES
        for case_id in GUARD_CASE_IDS
    )
    selection_rule = _registered_primary_selection_rule()
    protocol = Stage3KnownTruthProtocol(
        calculation_contract_version=CALCULATION_CONTRACT_VERSION,
        stage2_result_sha256=stage2_hash,
        stage2_input_content_sha256=stage2_result.input_content_sha256,
        stage2_run_contract_sha256=stage2_result.run_contract_sha256,
        stage2_input_file_count=int(stage2_result.input_file_count),
        stage2_input_total_size_bytes=int(stage2_result.input_total_size_bytes),
        stage2_checkpoint_run_path=str(stage2_result.checkpoint_run_path),
        stage2_checkpoint_chunk_sha256=tuple(
            stage2_result.checkpoint_chunk_sha256),
        source_path=str(stage2_result.source_path),
        source_mode=str(stage2_result.source_mode),
        analysis_start=int(stage2_result.analysis_start),
        analysis_end=int(stage2_result.analysis_end),
        analysis_step=int(stage2_result.analysis_step),
        frame_count=int(stage2_result.frame_count),
        source_roi_xywh=(None if roi is None else source_roi),
        reference_shape=tuple(int(v) for v in reference.shape),
        reference_dtype=str(reference.dtype),
        reference_sha256=_array_sha256(reference),
        patch_roi_xywh=patch_roi,
        patch_sha256=_array_sha256(patch),
        provisional_subset_size_px=selected_subset,
        search_range_px=int(stage2_result.search_range_px),
        comparison_step_size_px=DEVELOPMENT_STEP_SIZE_PX,
        core_candidates=candidates,
        subpixel_modes=SUBPIXEL_MODES,
        preferred_primary_mode=PRIMARY_SUBPIXEL_MODE,
        primary_selection_rule=selection_rule,
        guard_case_ids=GUARD_CASE_IDS,
        guard_run_inventory=guard_inventory,
        primary_completion_case_ids=tuple(
            case_id for case_id in case_ids if case_id not in GUARD_CASE_IDS),
        case_specs=cases,
        postprocess_grid=POSTPROCESS_GRID,
        expected_scoring_point_counts=expected_counts,
        estimated_dic_run_count=EXPECTED_DIC_RUN_COUNT,
        estimated_postprocess_evaluation_count=(
            len(cases) * len(POSTPROCESS_GRID)),
        pixel_scale_mm_per_px=pixel_scale_mm_per_px,
    )
    return replace(protocol, protocol_sha256=_sha256(protocol._payload_without_hash()))


def _reference_patch(
    protocol: Stage3KnownTruthProtocol, reference_image: np.ndarray,
) -> np.ndarray:
    reference = np.asarray(reference_image)
    if tuple(reference.shape) != protocol.reference_shape:
        raise Stage3IntegrityError("Stage 3 reference shape changed")
    if str(reference.dtype) != protocol.reference_dtype:
        raise Stage3IntegrityError("Stage 3 reference dtype changed")
    if _array_sha256(reference) != protocol.reference_sha256:
        raise Stage3IntegrityError("Stage 3 reference pixels changed")
    x, y, width, height = protocol.patch_roi_xywh
    patch = np.ascontiguousarray(reference[y:y + height, x:x + width])
    if patch.shape[0] != height or patch.shape[1] != width:
        raise Stage3IntegrityError("Stage 3 patch is outside the reference")
    if _array_sha256(patch) != protocol.patch_sha256:
        raise Stage3IntegrityError("Stage 3 reference patch changed")
    return patch


def generate_stage3_known_truth_cases(
    protocol: Stage3KnownTruthProtocol,
    reference_image: np.ndarray,
) -> tuple[CalibrationCase, ...]:
    """Render every pre-registered clean/noisy known-truth case.

    A noisy case adds independent samples of the same standard deviation to
    the reference (seed ``noise_seed + REFERENCE_NOISE_SEED_OFFSET``) and to
    the deformed image (``noise_seed``), one sample shared by colour channels.
    Only the current contract is rendered; older contracts are read-only.
    """

    protocol = Stage3KnownTruthProtocol.from_json(protocol.to_json())
    _require_runnable_contract(protocol)
    patch = _reference_patch(protocol, reference_image)
    local_roi = (0, 0, patch.shape[1], patch.shape[0])
    cases: list[CalibrationCase] = []
    for spec in protocol.case_specs:
        if spec.kind == "translation":
            if (
                    spec.renderer_id != TRANSLATION_RENDERER_ID
                    or spec.interpolation_order != 0):
                raise Stage3IntegrityError(
                    "translation renderer differs from the frozen Fourier contract")
            clean = make_translation_case(
                patch, local_roi, shift=spec.shift_xy_px)
        elif spec.kind == "sinusoidal":
            if (
                    spec.renderer_id != SPLINE_RENDERER_ID
                    or spec.interpolation_order != 3):
                raise Stage3IntegrityError(
                    "sinusoidal renderer differs from the frozen spline contract")
            clean = make_sinusoidal_case(
                patch,
                local_roi,
                offset=spec.shift_xy_px,
                amplitude=spec.amplitude_xy_px,
                period=spec.period_xy_px,
                interpolation_order=spec.interpolation_order,
            )
        elif spec.kind == "local":
            if (
                    spec.renderer_id != SPLINE_RENDERER_ID
                    or spec.interpolation_order != 5):
                raise Stage3IntegrityError(
                    "local renderer differs from the frozen spline contract")
            clean = make_local_contact_case(
                patch,
                local_roi,
                radius=spec.local_radius_px,
                peak_strain=spec.local_peak_strain,
                signal_fraction=0.05,
                interpolation_order=spec.interpolation_order,
                name=spec.truth_pair_id,
            )
        else:
            raise Stage3IntegrityError(f"unknown Stage 3 case kind: {spec.kind}")
        clean = replace(
            clean,
            name=spec.case_id if not spec.noise_variant else spec.truth_pair_id,
        )
        if spec.noise_variant:
            case = add_independent_gaussian_noise(
                clean,
                spec.noise_sigma,
                seed=spec.noise_seed,
                name=spec.case_id,
                reference_seed=spec.noise_seed + REFERENCE_NOISE_SEED_OFFSET,
                shared_colour_noise=True,
            )
            if (
                    np.array_equal(
                        _dic_luminance(clean.deformed),
                        _dic_luminance(case.deformed))
                    or np.array_equal(
                        _dic_luminance(clean.reference),
                        _dic_luminance(case.reference))):
                raise Stage3IntegrityError(
                    "registered Stage 3 noise vanished after image quantization")
        else:
            case = clean
        cases.append(case)
    return tuple(cases)


def _require_runnable_contract(protocol: Stage3KnownTruthProtocol) -> None:
    """Reject running or resuming a saved comparison from an old contract."""
    if protocol.calculation_contract_version != CALCULATION_CONTRACT_VERSION:
        raise Stage3IntegrityError(
            "Stage 3A comparisons from an older calculation contract can be "
            "read but not run or resumed; start a new comparison")


def _mode_parameters(mode: str) -> tuple[str, str]:
    if mode == "parabola":
        return "parabola", "bspline5"
    if mode == "gaussian":
        return "gaussian", "bspline5"
    if mode == "icgn_bspline3":
        return "icgn", "bspline3"
    if mode == "icgn_bspline5":
        return "icgn", "bspline5"
    raise Stage3IntegrityError(f"unknown subpixel mode: {mode}")


def _safe_reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:400]}"


def _failed_postprocess_rows(
    *,
    expected_point_count: int,
    search_range_px: int,
    postprocess_grid: Sequence[tuple[str, float, int, float]],
) -> tuple[Stage3PostprocessCaseEvaluation, ...]:
    expected = max(1, int(expected_point_count))
    return tuple(Stage3PostprocessCaseEvaluation(
        postprocess_id=post_id,
        smoothing_sigma_grid=float(sigma),
        strain_window=int(window),
        displacement_regularization=float(lam),
        total_count=expected,
        lost_count=expected,
        failure_fraction=1.0,
        displacement_rmse_px=float(max(1, search_range_px)),
        displacement_risk=1.0,
        strain_rmse=1.0,
        strain_risk=1.0,
        short_wave_recovery=0.0,
        execution_failed=True,
    ) for post_id, sigma, window, lam in postprocess_grid)


def _score_fields(
    result: DICResult,
    case: CalibrationCase,
    *,
    displacement_fields: Optional[tuple[np.ndarray, np.ndarray]] = None,
    strain_fields: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> tuple[int, int, float, float, float, float, float, float]:
    """Score the declared points with product-specific, bounded error indices.

    Displacement error is the Euclidean vector norm in pixels; strain error
    is the Frobenius norm of the dimensionless engineering strain tensor
    (``exy`` is tensor shear, hence its squared contribution has weight two).
    Each risk is mean(min(error / scale, 1)) over all declared points, with
    non-finite predictions counted as one.  Smaller is better.  The scale
    is the truth-norm 95th percentile (NumPy's default linear percentile),
    floored at 0.05 px for displacement and 1e-5 for strain.  These are
    comparison conventions, not standard uncertainty or confidence bounds.

    RMSE uses only points with finite displacement and all strain components;
    it must be read with lost_count/total_count.  With no valid point, the
    case-level placeholder is the corresponding scale.  Engine failures use
    the separate placeholders in _failed_case_record; neither is measured
    RMSE.  Aggregated RMSE weights only valid points and defaults to 1 if
    none exist, while risk always keeps failures in its denominator.

    Recovery is the centered least-squares projection of measured on true
    displacement, clipped to [0, 2]; one is ideal, and fewer than three
    valid points or negligible truth variance gives zero.  Only the short
    sinusoid contributes to the aggregated short_wave_recovery objective;
    this one-frequency coefficient is not a modulation transfer function.
    """

    if displacement_fields is None:
        u = np.asarray(result.u, dtype=np.float64)
        v = np.asarray(result.v, dtype=np.float64)
    else:
        u, v = (
            np.asarray(value, dtype=np.float64)
            for value in displacement_fields)
    ref_x = np.asarray(result.ref_x, dtype=np.float64)
    ref_y = np.asarray(result.ref_y, dtype=np.float64)
    if not (u.shape == v.shape == ref_x.shape == ref_y.shape) or u.size == 0:
        raise ValueError("DIC result arrays have incompatible geometry")
    if strain_fields is None:
        fields = (
            np.asarray(result.exx, dtype=np.float64),
            np.asarray(result.eyy, dtype=np.float64),
            np.asarray(result.exy, dtype=np.float64),
        )
    else:
        fields = tuple(np.asarray(value, dtype=np.float64) for value in strain_fields)
    if any(value.shape != u.shape for value in fields):
        raise ValueError("DIC strain arrays have incompatible geometry")
    x0, y0, width, height = case.roi
    finite_coords = np.isfinite(ref_x) & np.isfinite(ref_y)
    in_roi = (
        finite_coords
        & (ref_x >= x0) & (ref_x < x0 + width)
        & (ref_y >= y0) & (ref_y < y0 + height)
    )
    declared = np.asarray(case.evaluation_mask(ref_x, ref_y), dtype=bool)
    selected = (in_roi & declared) | ~finite_coords
    total = int(np.count_nonzero(selected))
    if total <= 0:
        raise ValueError("DIC result has no registered scoring points")
    true_u, true_v = case.displacement_at(ref_x, ref_y)
    true_strain = case.strain_at(ref_x, ref_y)
    finite = selected & finite_coords & np.isfinite(u) & np.isfinite(v)
    for predicted, truth in zip(fields, true_strain):
        finite &= np.isfinite(predicted) & np.isfinite(truth)
    lost = selected & ~finite
    lost_count = int(np.count_nonzero(lost))
    failure = float(lost_count / total)

    truth_mag = np.hypot(true_u, true_v)
    disp_scale_values = truth_mag[selected & np.isfinite(truth_mag)]
    disp_scale = max(
        0.05,
        float(np.percentile(disp_scale_values, 95.0))
        if disp_scale_values.size else 0.05,
    )
    disp_error = np.hypot(u - true_u, v - true_v)
    disp_risk_values = np.ones(u.shape, dtype=np.float64)
    disp_risk_values[finite] = np.clip(disp_error[finite] / disp_scale, 0.0, 1.0)
    displacement_risk = float(np.mean(disp_risk_values[selected]))
    displacement_rmse = (
        float(np.sqrt(np.mean(np.square(disp_error[finite]))))
        if np.any(finite) else disp_scale
    )

    true_exx, true_eyy, true_exy = (
        np.asarray(value, dtype=np.float64) for value in true_strain)
    pred_exx, pred_eyy, pred_exy = fields
    strain_truth_mag = np.sqrt(
        true_exx * true_exx + true_eyy * true_eyy
        + 2.0 * true_exy * true_exy)
    strain_error_mag = np.sqrt(
        (pred_exx - true_exx) ** 2 + (pred_eyy - true_eyy) ** 2
        + 2.0 * (pred_exy - true_exy) ** 2)
    strain_scale_values = strain_truth_mag[
        selected & np.isfinite(strain_truth_mag)]
    strain_scale = max(
        1.0e-5,
        float(np.percentile(strain_scale_values, 95.0))
        if strain_scale_values.size else 1.0e-5,
    )
    strain_risk_values = np.ones(u.shape, dtype=np.float64)
    strain_risk_values[finite] = np.clip(
        strain_error_mag[finite] / strain_scale, 0.0, 1.0)
    strain_risk = float(np.mean(strain_risk_values[selected]))
    strain_rmse = (
        float(np.sqrt(np.mean(np.square(strain_error_mag[finite]))))
        if np.any(finite) else strain_scale
    )

    spatial = finite.copy()
    # Fewer than three finite points (or a truth field with effectively no
    # spatial variance) cannot support an amplitude regression.  Treat that
    # as no demonstrated recovery, never as a perfect 100% recovery.
    recovery = 0.0
    if np.count_nonzero(spatial) >= 3:
        truth_vectors = np.column_stack((true_u[spatial], true_v[spatial]))
        measured_vectors = np.column_stack((u[spatial], v[spatial]))
        truth_vectors -= np.mean(truth_vectors, axis=0, keepdims=True)
        measured_vectors -= np.mean(measured_vectors, axis=0, keepdims=True)
        denominator = float(np.sum(truth_vectors * truth_vectors))
        if denominator > 1.0e-15:
            recovery = float(np.clip(
                np.sum(measured_vectors * truth_vectors) / denominator,
                0.0,
                2.0,
            ))
    return (
        total, lost_count, failure, displacement_rmse, displacement_risk,
        strain_rmse, strain_risk, recovery,
    )


def _failed_case_record(
    record_id: str,
    candidate_id: str,
    case_id: str,
    subset: int,
    subpixel: str,
    interp: str,
    step: int,
    search: int,
    elapsed: float,
    reason: str,
    expected_point_count: int,
    postprocess_grid: Sequence[tuple[str, float, int, float]] = POSTPROCESS_GRID,
) -> Stage3CaseEvaluation:
    # Every point that the frozen grid should have produced remains in the
    # denominator.  A whole-case engine failure must not count less than a
    # partially successful case merely because no result array was returned.
    expected = max(1, int(expected_point_count))
    post = _failed_postprocess_rows(
        expected_point_count=expected,
        search_range_px=search,
        postprocess_grid=postprocess_grid,
    )
    return Stage3CaseEvaluation(
        record_id=record_id,
        candidate_id=candidate_id,
        case_id=case_id,
        subset_size_px=subset,
        subpixel_method=subpixel,
        icgn_interp=interp,
        step_size_px=step,
        search_range_px=search,
        total_count=expected,
        lost_count=expected,
        failure_fraction=1.0,
        displacement_rmse_px=float(max(1, search)),
        displacement_risk=1.0,
        strain_rmse=1.0,
        strain_risk=1.0,
        short_wave_recovery=0.0,
        elapsed_seconds=max(0.0, float(elapsed)),
        execution_failed=True,
        failure_reason=str(reason),
        postprocess=post,
    )


def _expected_grid_coordinates(
    case: CalibrationCase, subset: int, step: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = np.asarray(case.reference).shape[:2]
    x0, y0, roi_width, roi_height = (int(v) for v in case.roi)
    half = int(subset) // 2
    x_start = max(half, x0 + half)
    x_stop = min(width - half, x0 + roi_width - half)
    y_start = max(half, y0 + half)
    y_stop = min(height - half, y0 + roi_height - half)
    if x_stop <= x_start or y_stop <= y_start:
        raise ValueError("registered Stage 3 grid is empty")
    xs = np.arange(x_start, x_stop, int(step), dtype=np.float64)
    ys = np.arange(y_start, y_stop, int(step), dtype=np.float64)
    return np.meshgrid(xs, ys)


def _expected_grid_point_count(
    case: CalibrationCase, subset: int, step: int,
) -> int:
    ref_x, ref_y = _expected_grid_coordinates(case, subset, step)
    declared = np.asarray(case.evaluation_mask(ref_x, ref_y), dtype=bool)
    if declared.shape != ref_x.shape:
        raise ValueError("known-truth evaluation mask has incompatible geometry")
    return max(1, int(np.count_nonzero(declared)))


def _verify_product_grid(
    result: DICResult,
    case: CalibrationCase,
    *,
    subset: int,
    step: int,
) -> None:
    expected_x, expected_y = _expected_grid_coordinates(case, subset, step)
    actual_x = np.asarray(result.ref_x, dtype=np.float64)
    actual_y = np.asarray(result.ref_y, dtype=np.float64)
    if actual_x.shape != expected_x.shape or actual_y.shape != expected_y.shape:
        raise ValueError("product DIC returned an incomplete registered grid")
    # Product results commonly store tracked coordinates and displacement in
    # float32. Reconstructing the reference grid as ``tracked - displacement``
    # can therefore differ from an exact integer coordinate by several ULPs
    # even when the engine returned the registered grid. Scale the tolerance
    # to eight float32 ULPs at the image-coordinate magnitude; a reordered or
    # shifted grid still differs by orders of magnitude more (the step is at
    # least one pixel).
    image_height, image_width = np.asarray(case.reference).shape[:2]
    coordinate_tolerance = max(
        1.0e-6,
        8.0 * float(np.finfo(np.float32).eps)
        * float(max(1, image_width, image_height)),
    )
    if (
            not np.all(np.isfinite(actual_x))
            or not np.all(np.isfinite(actual_y))
            or not np.allclose(
                actual_x, expected_x,
                rtol=0.0, atol=coordinate_tolerance)
            or not np.allclose(
                actual_y, expected_y,
                rtol=0.0, atol=coordinate_tolerance)):
        raise ValueError("product DIC returned a different registered grid")


def _evaluate_postprocess_rows(
    result: DICResult,
    case: CalibrationCase,
    *,
    step: int,
    search: int,
    cancel_cb: Optional[CancelCallback],
    postprocess_grid: Sequence[tuple[str, float, int, float]],
) -> tuple[Stage3PostprocessCaseEvaluation, ...]:
    """Evaluate the frozen full-factorial grid without another DIC solve."""

    baseline_metrics = _score_fields(result, case)
    output: list[Stage3PostprocessCaseEvaluation] = []
    # The registered grid visits all windows for one sigma before moving to
    # the next. Keep only that sigma's prefixes, bounded to one case.
    cached_sigma = None
    smoothed = None
    processed = {}
    for post_id, sigma, window, lam in postprocess_grid:
        if cancel_cb is not None and cancel_cb():
            raise Stage3KnownTruthCancelled(
                "Stage 3 comparison was cancelled")
        try:
            sigma_value, lambda_value = float(sigma), float(lam)
            if cached_sigma != sigma_value:
                cached_sigma = sigma_value
                smoothed = None
                processed.clear()
            if smoothed is None:
                smoothed = (
                    smooth_field_preserve_gradient(
                        np.asarray(result.u, dtype=np.float32), sigma_value),
                    smooth_field_preserve_gradient(
                        np.asarray(result.v, dtype=np.float32), sigma_value),
                )
            if lambda_value not in processed:
                processed_u, processed_v = smoothed
                if lambda_value > 0.0:
                    processed_u = regularize_displacement(processed_u, lambda_value)
                    processed_v = regularize_displacement(processed_v, lambda_value)
                processed[lambda_value] = (processed_u, processed_v)
            processed_u, processed_v = processed[lambda_value]
            fields = strain_fields_from_displacement(
                processed_u,
                processed_v,
                float(step),
                displacement_smoothing_sigma=0.0,
                strain_window=int(window),
                disp_reg_lambda=0.0,
            )
            metrics = _score_fields(
                result,
                case,
                displacement_fields=(processed_u, processed_v),
                strain_fields=fields,
            )
            output.append(Stage3PostprocessCaseEvaluation(
                postprocess_id=post_id,
                smoothing_sigma_grid=float(sigma),
                strain_window=int(window),
                displacement_regularization=float(lam),
                total_count=int(metrics[0]),
                lost_count=int(metrics[1]),
                failure_fraction=float(metrics[2]),
                displacement_rmse_px=float(metrics[3]),
                displacement_risk=float(metrics[4]),
                strain_rmse=float(metrics[5]),
                strain_risk=float(metrics[6]),
                short_wave_recovery=float(metrics[7]),
                execution_failed=False,
            ))
        except Stage3KnownTruthCancelled:
            raise
        except Exception:
            # A transient error applies to this row only; retry its prefix for
            # later rows instead of spreading the failure through the cache.
            cached_sigma = None
            smoothed = None
            processed.clear()
            output.extend(_failed_postprocess_rows(
                expected_point_count=int(baseline_metrics[0]),
                search_range_px=search,
                postprocess_grid=((post_id, sigma, window, lam),),
            ))
    return tuple(output)


def _run_one_case(
    *,
    record_id: str,
    candidate_id: str,
    case: CalibrationCase,
    subset: int,
    mode: str,
    step: int,
    search: int,
    engine_factory: EngineFactory,
    cancel_cb: Optional[CancelCallback],
    postprocess_grid: tuple[tuple[str, float, int, float], ...],
    retained_result_cb: Optional[Callable[[DICResult], None]] = None,
) -> Stage3CaseEvaluation:
    subpixel, interp = _mode_parameters(mode)
    params = DICParameters(
        method="TplMatch",
        subset_size=int(subset),
        step_size=int(step),
        search_range=int(search),
        update_reference=False,
        subpixel_method=subpixel,
        icgn_interp=interp,
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        disp_reg_lambda=0.0,
        n_workers=1,
        use_gpu=False,
    )
    started = time.perf_counter()
    engine = None
    try:
        engine = engine_factory(params)
        set_cancel = getattr(engine, "set_cancellation_check", None)
        if callable(set_cancel):
            set_cancel(cancel_cb)
        engine.set_reference_image(case.reference, case.roi)
        result = engine.process_frame(case.deformed)
        _verify_product_grid(result, case, subset=subset, step=step)
        if cancel_cb is not None and cancel_cb():
            raise Stage3KnownTruthCancelled("Stage 3 comparison was cancelled")
        metrics = _score_fields(result, case)
        if retained_result_cb is not None:
            retained_result_cb(result)
        post_rows = _evaluate_postprocess_rows(
            result,
            case,
            step=step,
            search=search,
            cancel_cb=cancel_cb,
            postprocess_grid=postprocess_grid,
        )
        elapsed = time.perf_counter() - started
        return Stage3CaseEvaluation(
            record_id=record_id,
            candidate_id=candidate_id,
            case_id=case.name,
            subset_size_px=subset,
            subpixel_method=subpixel,
            icgn_interp=interp,
            step_size_px=step,
            search_range_px=search,
            total_count=metrics[0],
            lost_count=metrics[1],
            failure_fraction=metrics[2],
            displacement_rmse_px=metrics[3],
            displacement_risk=metrics[4],
            strain_rmse=metrics[5],
            strain_risk=metrics[6],
            short_wave_recovery=metrics[7],
            elapsed_seconds=float(max(0.0, elapsed)),
            execution_failed=False,
            failure_reason="",
            postprocess=post_rows,
        )
    except Stage3KnownTruthCancelled:
        raise
    except (MemoryError, OSError, AttributeError, TypeError):
        # Resource and programming failures must not become reusable scientific failures.
        raise
    except Exception as exc:
        return _failed_case_record(
            record_id, candidate_id, case.name, subset, subpixel, interp,
            step, search, time.perf_counter() - started, _safe_reason(exc),
            _expected_grid_point_count(case, subset, step),
            postprocess_grid)
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                # Closing failure must not turn a completed scientific record
                # into a different metric.  The engine instance is discarded.
                pass


def _mean(values: Iterable[float], default: float = 1.0) -> float:
    rows = [float(value) for value in values]
    return float(sum(rows) / len(rows)) if rows else float(default)


def _weighted_mean(
    values_and_weights: Iterable[tuple[float, int]],
    default: float = 1.0,
) -> float:
    rows = [(float(value), max(0, int(weight)))
            for value, weight in values_and_weights]
    denominator = sum(weight for _value, weight in rows)
    if denominator <= 0:
        return float(default)
    return float(sum(value * weight for value, weight in rows) / denominator)


def _weighted_rms(
    values_and_weights: Iterable[tuple[float, int]],
    default: float = 1.0,
) -> float:
    rows = [(float(value), max(0, int(weight)))
            for value, weight in values_and_weights]
    denominator = sum(weight for _value, weight in rows)
    if denominator <= 0:
        return float(default)
    return float(math.sqrt(
        sum(value * value * weight for value, weight in rows) / denominator))


def _aggregate_core(records: Sequence[Stage3CaseEvaluation]) -> Stage3CoreEvaluation:
    first = records[0]
    total = sum(row.total_count for row in records)
    lost = sum(row.lost_count for row in records)
    return Stage3CoreEvaluation(
        candidate_id=first.candidate_id,
        subset_size_px=first.subset_size_px,
        subpixel_method=first.subpixel_method,
        icgn_interp=first.icgn_interp,
        step_size_px=first.step_size_px,
        search_range_px=first.search_range_px,
        case_count=len(records),
        total_count=total,
        lost_count=lost,
        failure_fraction=float(lost / total) if total else 1.0,
        displacement_rmse_px=_weighted_rms(
            (row.displacement_rmse_px, row.total_count - row.lost_count)
            for row in records),
        displacement_risk=_weighted_mean(
            (row.displacement_risk, row.total_count) for row in records),
        strain_rmse=_weighted_rms(
            (row.strain_rmse, row.total_count - row.lost_count)
            for row in records),
        strain_risk=_weighted_mean(
            (row.strain_risk, row.total_count) for row in records),
        short_wave_recovery=_weighted_mean(
            ((row.short_wave_recovery, row.total_count - row.lost_count)
             for row in records
             if row.case_id.startswith("sinusoidal_short_")),
            default=0.0),
        elapsed_seconds=sum(row.elapsed_seconds for row in records),
        failed_case_count=sum(
            1 for row in records
            if row.execution_failed or row.lost_count >= row.total_count),
    )


def _select_primary_mode(
    protocol: Stage3KnownTruthProtocol,
    guard_records: Sequence[Stage3CaseEvaluation],
) -> tuple[
    str,
    str,
    bool,
    tuple[str, ...],
    tuple[Stage3CoreEvaluation, ...],
]:
    """Re-derive tolerance-based preference or minimum-regret selection.

    This deterministic comparison does not establish statistical non-inferiority.
    """

    selected_subset = protocol.provisional_subset_size_px
    expected_pairs = {
        (f"s{selected_subset}_{mode}", case_id)
        for mode in protocol.subpixel_modes
        for case_id in protocol.guard_case_ids
    }
    actual_pairs = {
        (record.candidate_id, record.case_id)
        for record in guard_records
    }
    if len(guard_records) != len(expected_pairs) or actual_pairs != expected_pairs:
        raise Stage3IntegrityError(
            "Stage 3 guard result inventory is incomplete")
    grouped: dict[str, list[Stage3CaseEvaluation]] = {}
    for mode in protocol.subpixel_modes:
        candidate_id = f"s{selected_subset}_{mode}"
        by_case = {
            record.case_id: record
            for record in guard_records
            if record.candidate_id == candidate_id
        }
        grouped[mode] = [by_case[case_id] for case_id in protocol.guard_case_ids]
    core = tuple(
        _aggregate_core(grouped[mode])
        for mode in protocol.subpixel_modes
    )
    eligible_modes = tuple(
        mode for mode in protocol.subpixel_modes
        if _core_has_scored_every_case(grouped[mode])
    )
    if not eligible_modes:
        return (
            "",
            "no_eligible_mode",
            False,
            (
                "4方式すべてで、4つの安全確認条件のうち少なくとも1条件に有効な計測点がありませんでした。平滑化比較は実行していません。",
            ),
            core,
        )

    tolerance = protocol.primary_selection_rule.material_difference_tolerance
    metrics = protocol.primary_selection_rule.guard_metrics
    best_by_cell: dict[tuple[str, str], float] = {}
    for case_id in protocol.guard_case_ids:
        for metric in metrics:
            best_by_cell[(case_id, metric)] = min(
                float(getattr(next(
                    record for record in grouped[mode]
                    if record.case_id == case_id), metric))
                for mode in eligible_modes
            )
    recovery_case_ids = (
        protocol.primary_selection_rule.short_wave_recovery_guard_case_ids)
    if any(case_id not in protocol.guard_case_ids
           for case_id in recovery_case_ids):
        raise Stage3IntegrityError(
            "short-wave recovery guard is outside the guard inventory")
    best_recovery_distance = {
        case_id: min(
            abs(float(next(
                record for record in grouped[mode]
                if record.case_id == case_id
            ).short_wave_recovery) - 1.0)
            for mode in eligible_modes
        )
        for case_id in recovery_case_ids
    }

    ratios_by_mode: dict[str, tuple[float, ...]] = {}
    for mode in eligible_modes:
        values: list[float] = []
        for case_id in protocol.guard_case_ids:
            record = next(
                row for row in grouped[mode] if row.case_id == case_id)
            for metric in metrics:
                difference = max(
                    0.0,
                    float(getattr(record, metric))
                    - best_by_cell[(case_id, metric)],
                )
                values.append(difference / tolerance)
        recovery_tolerance = (
            protocol.primary_selection_rule
            .short_wave_recovery_material_difference_tolerance)
        for case_id in recovery_case_ids:
            record = next(
                row for row in grouped[mode] if row.case_id == case_id)
            recovery_distance = abs(
                float(record.short_wave_recovery) - 1.0)
            difference = max(
                0.0,
                recovery_distance - best_recovery_distance[case_id],
            )
            values.append(difference / recovery_tolerance)
        if len(values) != 14:
            raise Stage3IntegrityError(
                "Stage 3 guard selection did not produce fourteen cells")
        ratios_by_mode[mode] = tuple(values)

    preferred = protocol.preferred_primary_mode
    preferred_consistent = (
        preferred in eligible_modes
        and all(value <= 1.0 + 1.0e-12
                for value in ratios_by_mode[preferred])
    )
    if preferred_consistent:
        return (
            preferred,
            "preferred_within_tolerance",
            True,
            (),
            core,
        )

    tie_order = {
        mode: index
        for index, mode in enumerate(
            protocol.primary_selection_rule.fallback_mode_tie_break)
    }
    selected = min(
        eligible_modes,
        key=lambda mode: (
            max(ratios_by_mode[mode]),
            _mean(ratios_by_mode[mode], default=float("inf")),
            tie_order[mode],
        ),
    )
    if protocol.calculation_contract_version == LEGACY_CALCULATION_CONTRACT_VERSION:
        # Exact historical wording is hashed in results and selection files.
        # It cannot distinguish an ineligible preferred mode from one that
        # exceeded tolerance; readers use the numeric records for that detail.
        warning = (
            "事前優先の反復勾配法B-spline5補間は、4つの安全確認条件を個別に比べた結果、"
            "最良方式との差が許容差0.01を超えました。最大悪化を最小にする方式を主方式として選びました。"
        )
    elif preferred not in eligible_modes:
        warning = (
            "5次Bスプライン補間の反復勾配法は、比較条件の少なくとも1つで有効な計測点を得られませんでした。"
            "全条件で有効点を得た方式の中から、最大悪化を最小にする方式を選びました。"
        )
    else:
        warning = (
            "5次Bスプライン補間の反復勾配法は、少なくとも1つの比較指標で最良方式との差が事前の許容差を超えました。"
            "許容差で正規化した最大悪化を最小にする方式を選びました。"
        )
    return (
        selected,
        "minimum_regret_fallback",
        False,
        (warning,),
        core,
    )


def _aggregate_post(
    core: Stage3CoreEvaluation,
    records: Sequence[Stage3CaseEvaluation],
    case_specs: Mapping[str, Stage3CaseSpec],
    *,
    calculation_contract_version: str = CALCULATION_CONTRACT_VERSION,
) -> tuple[
    tuple[Stage3PostprocessEvaluation, ...],
    tuple[Stage3PostprocessStratumEvaluation, ...],
]:
    """Aggregate settings over the eight truth pairs, each clean and noisy.

    Within each stratum, risk uses all points and RMSE only valid points.
    Balanced risks weight the sixteen strata equally, so the three noisy
    replicas together carry the same weight as one clean case.  The nominal
    footprint follows the saved calculation contract, which can change the
    Pareto shortlist without changing any displacement or strain errors.
    """

    if not _is_known_calculation_contract(calculation_contract_version):
        raise Stage3IntegrityError("unknown Stage 3 calculation contract version")

    if not records:
        return (), ()
    pair_order = (
        "translation_subpixel",
        "translation_observed",
        "sinusoidal_short",
        "sinusoidal_medium",
        "sinusoidal_long",
        "local_sharp",
        "local_medium",
        "local_broad",
    )
    output: list[Stage3PostprocessEvaluation] = []
    strata_output: list[Stage3PostprocessStratumEvaluation] = []
    for post_id, sigma, window, lam in POSTPROCESS_GRID:
        post_strata: list[Stage3PostprocessStratumEvaluation] = []
        for truth_pair_id in pair_order:
            for noise_variant in (False, True):
                matching_records = [
                    record for record in records
                    if case_specs[record.case_id].truth_pair_id == truth_pair_id
                    and case_specs[record.case_id].noise_variant == noise_variant
                ]
                expected_case_count = (
                    NOISY_REPLICA_COUNT if noise_variant else 1)
                if len(matching_records) != expected_case_count:
                    raise Stage3IntegrityError(
                        "Stage 3 postprocess stratum case inventory is incomplete")
                case_rows: list[Stage3PostprocessCaseEvaluation] = []
                for record in matching_records:
                    matches = [
                        row for row in record.postprocess
                        if row.postprocess_id == post_id
                    ]
                    if len(matches) != 1:
                        raise Stage3IntegrityError(
                            "Stage 3 postprocess case inventory is incomplete")
                    case_rows.append(matches[0])
                total = sum(row.total_count for row in case_rows)
                lost = sum(row.lost_count for row in case_rows)
                failed_count = sum(
                    1 for row in case_rows
                    if row.execution_failed
                    or row.lost_count >= row.total_count)
                stratum = Stage3PostprocessStratumEvaluation(
                    candidate_id=(
                        f"{core.candidate_id}__{post_id}__"
                        f"{truth_pair_id}__"
                        f"{'noisy' if noise_variant else 'clean'}"),
                    core_candidate_id=core.candidate_id,
                    postprocess_id=post_id,
                    truth_pair_id=truth_pair_id,
                    noise_variant=noise_variant,
                    case_count=len(case_rows),
                    total_count=total,
                    lost_count=lost,
                    failure_fraction=(
                        float(lost / total) if total else 1.0),
                    displacement_rmse_px=_weighted_rms(
                        (
                            row.displacement_rmse_px,
                            row.total_count - row.lost_count,
                        )
                        for row in case_rows),
                    displacement_risk=_weighted_mean(
                        (row.displacement_risk, row.total_count)
                        for row in case_rows),
                    strain_rmse=_weighted_rms(
                        (
                            row.strain_rmse,
                            row.total_count - row.lost_count,
                        )
                        for row in case_rows),
                    strain_risk=_weighted_mean(
                        (row.strain_risk, row.total_count)
                        for row in case_rows),
                    short_wave_recovery=(
                        _weighted_mean(
                            ((
                                row.short_wave_recovery,
                                row.total_count - row.lost_count,
                            )
                            for row in case_rows),
                            default=0.0,
                        )
                        if truth_pair_id == "sinusoidal_short"
                        else 0.0
                    ),
                    failed_case_count=failed_count,
                )
                post_strata.append(stratum)
                strata_output.append(stratum)

        case_rows = [
            row
            for record in records
            for row in record.postprocess
            if row.postprocess_id == post_id
        ]
        if len(case_rows) != CASE_COUNT or len(post_strata) != 16:
            raise Stage3IntegrityError(
                "Stage 3 postprocess aggregate inventory is incomplete")
        total = sum(row.total_count for row in case_rows)
        lost = sum(row.lost_count for row in case_rows)
        if calculation_contract_version == LEGACY_CALCULATION_CONTRACT_VERSION:
            # Preserve the historical objective and its derived shortlist.
            gauge = (
                core.subset_size_px
                + 2.0 * float(sigma) * core.step_size_px
                + (max(3, int(window)) - 1) * core.step_size_px
            )
        else:
            gauge = nominal_strain_gauge_width_px(
                core.subset_size_px, core.step_size_px,
                int(window), float(sigma))
        regularization_length = (
            float(lam) ** 0.25 * core.step_size_px
            if float(lam) > 0.0 else 0.0
        )
        output.append(Stage3PostprocessEvaluation(
            candidate_id=f"{core.candidate_id}__{post_id}",
            core_candidate_id=core.candidate_id,
            postprocess_id=post_id,
            smoothing_sigma_grid=float(sigma),
            strain_window=int(window),
            displacement_regularization=float(lam),
            total_count=total,
            lost_count=lost,
            failure_fraction=float(lost / total) if total else 1.0,
            displacement_rmse_px=_weighted_rms(
                (
                    row.displacement_rmse_px,
                    row.total_count - row.lost_count,
                )
                for row in case_rows),
            displacement_risk=_weighted_mean(
                (row.displacement_risk, row.total_count)
                for row in case_rows),
            strain_rmse=_weighted_rms(
                (
                    row.strain_rmse,
                    row.total_count - row.lost_count,
                )
                for row in case_rows),
            strain_risk=_weighted_mean(
                (row.strain_risk, row.total_count)
                for row in case_rows),
            balanced_displacement_risk=_mean(
                (row.displacement_risk for row in post_strata)),
            balanced_strain_risk=_mean(
                (row.strain_risk for row in post_strata)),
            balanced_failure_fraction=_mean(
                (row.failure_fraction for row in post_strata)),
            worst_stratum_strain_risk=max(
                row.strain_risk for row in post_strata),
            short_wave_recovery=_mean(
                (
                    row.short_wave_recovery
                    for row in post_strata
                    if row.truth_pair_id == "sinusoidal_short"
                ),
                default=0.0,
            ),
            virtual_gauge_length_px=float(gauge),
            regularization_length_px=float(regularization_length),
            failed_case_count=sum(
                1 for row in case_rows
                if row.execution_failed
                or row.lost_count >= row.total_count),
        ))
    return tuple(output), tuple(strata_output)

def _core_has_scored_every_case(
    records: Sequence[Stage3CaseEvaluation],
) -> bool:
    return bool(records) and all(
        not row.execution_failed and row.lost_count < row.total_count
        for row in records
    )


def _postprocess_has_scored_every_case(
    records: Sequence[Stage3CaseEvaluation],
    postprocess_id: str,
) -> bool:
    if not records:
        return False
    for record in records:
        matches = tuple(
            row for row in record.postprocess
            if row.postprocess_id == postprocess_id)
        if len(matches) != 1 or matches[0].execution_failed or (
                matches[0].lost_count >= matches[0].total_count):
            return False
    return True


def diagnostic_pareto_shortlist(
    evaluations: Sequence[Any],
) -> tuple[Any, ...]:
    """Return a deterministic, diagnostic Pareto frontier.

    No absolute acceptance threshold is applied here.  Smaller normalized
    equally weighted displacement risk, equally weighted strain risk,
    worst-stratum strain risk, failure fraction, distance from 100 %
    short-wave recovery, nominal footprint and regularization length are
    favourable. Before product adoption, a result on this frontier still
    requires independent confirmation on a holdout that this comparison has
    not opened.
    """

    rows = tuple(
        row for row in evaluations
        if int(getattr(row, "total_count", 0)) > 0
        and int(getattr(row, "lost_count", 0))
        < int(getattr(row, "total_count", 0))
        and float(getattr(row, "failure_fraction", 1.0)) < 1.0
        and int(getattr(row, "failed_case_count", 0)) == 0
    )
    if not rows:
        return ()

    def objectives(row: Any) -> tuple[float, ...]:
        footprint = float(getattr(
            row, "subset_size_px",
            getattr(row, "virtual_gauge_length_px", 1.0e9)))
        return (
            float(getattr(
                row, "balanced_displacement_risk",
                getattr(row, "displacement_risk", 1.0))),
            float(getattr(
                row, "balanced_strain_risk",
                getattr(row, "strain_risk", 1.0))),
            float(getattr(
                row, "worst_stratum_strain_risk",
                getattr(row, "strain_risk", 1.0))),
            float(getattr(
                row, "balanced_failure_fraction",
                getattr(row, "failure_fraction", 1.0))),
            abs(float(getattr(row, "short_wave_recovery", 0.0)) - 1.0),
            footprint,
            float(getattr(row, "regularization_length_px", 0.0)),
        )

    frontier = []
    for candidate in rows:
        current = objectives(candidate)
        dominated = False
        for comparator in rows:
            if comparator is candidate:
                continue
            other = objectives(comparator)
            if all(left <= right for left, right in zip(other, current)) and any(
                    left < right for left, right in zip(other, current)):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return tuple(sorted(
        frontier,
        key=lambda row: str(getattr(row, "candidate_id", "")),
    ))


def _path_is_redirect(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise Stage3IntegrityError(f"could not inspect checkpoint path: {path}") from exc
    attributes = int(getattr(metadata, "st_file_attributes", 0) or 0)
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    junction = getattr(path, "is_junction", None)
    return bool(
        stat.S_ISLNK(metadata.st_mode)
        or (attributes & reparse)
        or (callable(junction) and junction())
    )


def _lexical_components(path: Path) -> tuple[Path, ...]:
    absolute = Path(os.path.abspath(os.fspath(path)))
    components = []
    current = absolute
    while True:
        components.append(current)
        if current.parent == current:
            break
        current = current.parent
    return tuple(reversed(components))


def _reject_redirects(path: Path, role: str) -> None:
    for component in _lexical_components(path):
        # lstat inside _path_is_redirect also catches a broken symlink, for
        # which Path.exists() would misleadingly return False.
        if _path_is_redirect(component):
            raise Stage3IntegrityError(f"{role} contains a symlink or junction")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _reject_redirects(path.parent, "checkpoint path")
    text = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2,
        allow_nan=False) + "\n"
    # Keep the temporary leaf short enough for ordinary Windows path limits;
    # the full scientific identity remains inside the self-hashed envelope.
    temporary = path.parent / f".{path.stem[:16]}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Both operations publish a complete file without replacing a
            # concurrent winner. Windows rename also works on exFAT/FAT32.
            if os.name == "nt":
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        except FileExistsError as exc:
            raise Stage3IntegrityError(
                f"checkpoint already exists: {path}") from exc
        except OSError as exc:
            raise Stage3IntegrityError(
                f"could not atomically publish checkpoint: {path}") from exc
    finally:
        if temporary.exists() and not _path_is_redirect(temporary):
            try:
                temporary.unlink()
            except OSError:
                pass


def _record_payload(record: Stage3CaseEvaluation) -> dict[str, Any]:
    return _json_ready(dataclasses.asdict(record))


def _postprocess_case_from_mapping(
    raw: Mapping[str, Any], *, index: int,
) -> Stage3PostprocessCaseEvaluation:
    role = f"checkpoint postprocess[{index}]"
    _exact_keys(raw, (item.name for item in dataclasses.fields(
        Stage3PostprocessCaseEvaluation)), role)
    total = _integer(raw["total_count"], f"{role}.total_count", minimum=1)
    lost = _integer(raw["lost_count"], f"{role}.lost_count", minimum=0)
    failure = _fraction(raw["failure_fraction"], f"{role}.failure_fraction")
    _require_count_fraction(
        total=total, lost=lost, fraction=failure, role=role)
    return Stage3PostprocessCaseEvaluation(
        postprocess_id=_text(
            raw["postprocess_id"], f"{role}.postprocess_id", maximum_length=128),
        smoothing_sigma_grid=_finite(
            raw["smoothing_sigma_grid"], f"{role}.smoothing_sigma_grid",
            minimum=0.0),
        strain_window=_integer(
            raw["strain_window"], f"{role}.strain_window", minimum=1),
        displacement_regularization=_finite(
            raw["displacement_regularization"],
            f"{role}.displacement_regularization", minimum=0.0),
        total_count=total,
        lost_count=lost,
        failure_fraction=failure,
        displacement_rmse_px=_finite(
            raw["displacement_rmse_px"], f"{role}.displacement_rmse_px",
            minimum=0.0),
        displacement_risk=_fraction(
            raw["displacement_risk"], f"{role}.displacement_risk"),
        strain_rmse=_finite(
            raw["strain_rmse"], f"{role}.strain_rmse", minimum=0.0),
        strain_risk=_fraction(raw["strain_risk"], f"{role}.strain_risk"),
        short_wave_recovery=_bounded_finite(
            raw["short_wave_recovery"], f"{role}.short_wave_recovery",
            minimum=0.0, maximum=2.0),
        execution_failed=_boolean(
            raw["execution_failed"], f"{role}.execution_failed"),
    )


def _record_from_mapping(value: Mapping[str, Any]) -> Stage3CaseEvaluation:
    fields = tuple(item.name for item in dataclasses.fields(Stage3CaseEvaluation))
    _exact_keys(value, fields, "Stage 3 checkpoint record payload")
    raw_post = value.get("postprocess")
    if (
            not isinstance(raw_post, list)
            or len(raw_post) not in (0, len(POSTPROCESS_GRID))):
        raise Stage3IntegrityError("checkpoint postprocess inventory is invalid")
    post = tuple(
        _postprocess_case_from_mapping(raw, index=index)
        for index, raw in enumerate(raw_post)
        if isinstance(raw, Mapping)
    )
    if len(post) != len(raw_post):
        raise Stage3IntegrityError("checkpoint postprocess row is invalid")
    total = _integer(value["total_count"], "record.total_count", minimum=1)
    lost = _integer(value["lost_count"], "record.lost_count", minimum=0)
    failure = _fraction(value["failure_fraction"], "record.failure_fraction")
    _require_count_fraction(
        total=total, lost=lost, fraction=failure, role="checkpoint record")
    subset = _integer(value["subset_size_px"], "record.subset_size_px", minimum=5)
    if subset % 2 == 0:
        raise Stage3IntegrityError("record subset size must be odd")
    record = Stage3CaseEvaluation(
        record_id=_text(value["record_id"], "record.record_id", maximum_length=64),
        candidate_id=_text(
            value["candidate_id"], "record.candidate_id", maximum_length=128),
        case_id=_text(value["case_id"], "record.case_id", maximum_length=128),
        subset_size_px=subset,
        subpixel_method=_text(
            value["subpixel_method"], "record.subpixel_method", maximum_length=64),
        icgn_interp=_text(
            value["icgn_interp"], "record.icgn_interp", maximum_length=64),
        step_size_px=_integer(
            value["step_size_px"], "record.step_size_px", minimum=1),
        search_range_px=_integer(
            value["search_range_px"], "record.search_range_px", minimum=1),
        total_count=total,
        lost_count=lost,
        failure_fraction=failure,
        displacement_rmse_px=_finite(
            value["displacement_rmse_px"], "record.displacement_rmse_px",
            minimum=0.0),
        displacement_risk=_fraction(
            value["displacement_risk"], "record.displacement_risk"),
        strain_rmse=_finite(
            value["strain_rmse"], "record.strain_rmse", minimum=0.0),
        strain_risk=_fraction(value["strain_risk"], "record.strain_risk"),
        short_wave_recovery=_bounded_finite(
            value["short_wave_recovery"], "record.short_wave_recovery",
            minimum=0.0, maximum=2.0),
        elapsed_seconds=_finite(
            value["elapsed_seconds"], "record.elapsed_seconds", minimum=0.0),
        execution_failed=_boolean(
            value["execution_failed"], "record.execution_failed"),
        failure_reason=_text(
            value["failure_reason"], "record.failure_reason",
            allow_empty=True, maximum_length=512),
        postprocess=post,
    )
    if not _is_sha256(record.record_id):
        raise Stage3IntegrityError("checkpoint record ID is invalid")
    if record.execution_failed and record.lost_count != record.total_count:
        raise Stage3IntegrityError("failed checkpoint record did not lose every point")
    if any(row.total_count != record.total_count for row in record.postprocess):
        raise Stage3IntegrityError("checkpoint postprocess denominator changed")
    actual_grid = tuple(
        (row.postprocess_id, row.smoothing_sigma_grid, row.strain_window,
         row.displacement_regularization)
        for row in record.postprocess)
    if actual_grid not in ((), POSTPROCESS_GRID):
        raise Stage3IntegrityError("checkpoint postprocess contract changed")
    if any(
            row.execution_failed and row.lost_count != row.total_count
            for row in record.postprocess):
        raise Stage3IntegrityError(
            "failed checkpoint postprocess did not lose every point")
    return record


def _verify_record_against_protocol(
    protocol: Stage3KnownTruthProtocol,
    record: Stage3CaseEvaluation,
) -> None:
    """Bind a parsed case record to its frozen condition and denominator."""

    expected_conditions: dict[str, tuple[int, str, str]] = {}
    for candidate in protocol.core_candidates:
        for mode in protocol.subpixel_modes:
            subpixel, interp = _mode_parameters(mode)
            expected_conditions[f"s{candidate.subset_size_px}_{mode}"] = (
                candidate.subset_size_px, subpixel, interp)
    condition = expected_conditions.get(record.candidate_id)
    if condition is None or (
            record.subset_size_px,
            record.subpixel_method,
            record.icgn_interp) != condition:
        raise Stage3IntegrityError(
            "Stage 3 checkpoint record belongs to an unknown condition")
    expected_cases = {item.case_id for item in protocol.case_specs}
    if (
            record.case_id not in expected_cases
            or record.step_size_px != protocol.comparison_step_size_px
            or record.search_range_px != protocol.search_range_px):
        raise Stage3IntegrityError(
            "Stage 3 checkpoint record contract is inconsistent")
    expected_record_id = hashlib.sha256(_canonical_bytes({
        "protocol_sha256": protocol.protocol_sha256,
        "candidate_id": record.candidate_id,
        "case_id": record.case_id,
    })).hexdigest()
    if record.record_id != expected_record_id:
        raise Stage3IntegrityError(
            "Stage 3 checkpoint record identity is inconsistent")
    count_map = {
        (subset, case_id): count
        for subset, case_id, count in protocol.expected_scoring_point_counts
    }
    expected_count = count_map.get((record.subset_size_px, record.case_id))
    if expected_count is None or record.total_count != expected_count:
        raise Stage3IntegrityError(
            "Stage 3 checkpoint record denominator is inconsistent")
    if any(row.total_count != expected_count for row in record.postprocess):
        raise Stage3IntegrityError(
            "Stage 3 checkpoint postprocess denominator is inconsistent")


def _checkpoint_selection_payload(
    protocol: Stage3KnownTruthProtocol,
    guard_records: Sequence[Stage3CaseEvaluation],
) -> dict[str, Any]:
    (
        selected_mode,
        selection_reason,
        preferred_consistent,
        selection_warnings,
        _core,
    ) = _select_primary_mode(protocol, guard_records)
    record_by_pair = {
        (record.candidate_id, record.case_id): record
        for record in guard_records
    }
    ordered = tuple(
        record_by_pair[(spec.candidate_id, spec.case_id)]
        for spec in protocol.guard_run_inventory
    )
    selected_candidate_id = (
        f"s{protocol.provisional_subset_size_px}_{selected_mode}"
        if selected_mode else "")
    for record in ordered:
        _verify_record_against_protocol(protocol, record)
        expected_post_count = (
            len(POSTPROCESS_GRID)
            if selected_mode
            and record.candidate_id == selected_candidate_id
            else 0)
        if len(record.postprocess) != expected_post_count:
            raise Stage3IntegrityError(
                "checkpoint guard records do not match the selected primary mode")
    return {
        "schema": CHECKPOINT_SELECTION_SCHEMA,
        "protocol_sha256": protocol.protocol_sha256,
        "selected_primary_mode": selected_mode,
        "primary_selection_reason": selection_reason,
        "subpixel_guard_consistent": preferred_consistent,
        "warnings": list(selection_warnings),
        "guard_record_ids": [record.record_id for record in ordered],
        "guard_scientific_sha256": [
            _sha256(_scientific_case_payload(record))
            for record in ordered
        ],
    }


class Stage3CheckpointStore:
    """Integrity-checked, non-overwriting candidate/case checkpoint store."""

    def __init__(self, root: Path, *, allowed_root: Path) -> None:
        self.root = Path(os.path.abspath(os.fspath(root)))
        self.allowed_root = Path(os.path.abspath(os.fspath(allowed_root)))
        try:
            self.root.relative_to(self.allowed_root)
        except ValueError as exc:
            raise Stage3IntegrityError(
                "Stage 3 checkpoint root is outside the allowed output root") from exc
        _reject_redirects(self.allowed_root, "allowed output root")
        _reject_redirects(self.root, "checkpoint root")

    def _run_dir(self, protocol_sha256: str) -> Path:
        if not _is_sha256(protocol_sha256):
            raise Stage3IntegrityError("invalid checkpoint protocol hash")
        return self.root / protocol_sha256[:20]

    def _record_path(self, protocol_sha256: str, record_id: str) -> Path:
        if not _is_sha256(record_id):
            raise Stage3IntegrityError("invalid checkpoint record hash")
        return self._run_dir(protocol_sha256) / "records" / f"r_{record_id[:32]}.json"

    def _selection_path(self, protocol_sha256: str) -> Path:
        return self._run_dir(protocol_sha256) / "selection.json"

    def prepare(self, protocol: Stage3KnownTruthProtocol) -> None:
        protocol = Stage3KnownTruthProtocol.from_json(protocol.to_json())
        _reject_redirects(self.allowed_root, "allowed output root")
        _reject_redirects(self.root, "checkpoint root")
        self.allowed_root.mkdir(parents=True, exist_ok=True)
        _reject_redirects(self.allowed_root, "allowed output root")
        self.root.mkdir(parents=True, exist_ok=True)
        run_dir = self._run_dir(protocol.protocol_sha256)
        _reject_redirects(run_dir, "checkpoint run")
        run_dir.mkdir(exist_ok=True)
        contract = run_dir / "contract.json"
        payload = {
            "schema": CHECKPOINT_CONTRACT_SCHEMA,
            "protocol_sha256": protocol.protocol_sha256,
            "protocol": protocol.to_public_dict(),
        }
        envelope = {"payload": payload, "self_sha256": _sha256(payload)}
        if contract.exists():
            existing = _load_json_path(contract, role="Stage 3 checkpoint contract")
            if existing != envelope:
                raise Stage3IntegrityError("Stage 3 checkpoint contract is corrupt")
        else:
            try:
                _atomic_json(contract, envelope)
            except Stage3IntegrityError:
                # Another process may have published the same immutable
                # contract after our existence check.  Adopt it only after a
                # complete equality check; a different or corrupt contract
                # remains a hard failure.
                if not contract.exists():
                    raise
                existing = _load_json_path(
                    contract, role="Stage 3 checkpoint contract")
                if existing != envelope:
                    raise Stage3IntegrityError(
                        "Stage 3 checkpoint contract is corrupt")
        records = run_dir / "records"
        _reject_redirects(records, "checkpoint records")
        records.mkdir(exist_ok=True)

    def publish_selection(
        self,
        protocol: Stage3KnownTruthProtocol,
        guard_records: Sequence[Stage3CaseEvaluation],
    ) -> Mapping[str, Any]:
        """Publish or adopt the immutable, independently re-derived decision."""

        self.prepare(protocol)
        payload = _checkpoint_selection_payload(protocol, guard_records)
        envelope = {
            "payload": payload,
            "self_sha256": _sha256(payload),
        }
        path = self._selection_path(protocol.protocol_sha256)
        if path.exists():
            existing = _load_json_path(
                path, role="Stage 3 checkpoint selection")
            if existing != envelope:
                raise Stage3IntegrityError(
                    "Stage 3 checkpoint selection differs")
            return payload
        try:
            _atomic_json(path, envelope)
        except Stage3IntegrityError:
            if path.exists():
                existing = _load_json_path(
                    path, role="Stage 3 checkpoint selection")
                if existing == envelope:
                    return payload
            raise
        return payload

    def load(
        self, protocol: Stage3KnownTruthProtocol, record_id: str,
    ) -> Optional[Stage3CaseEvaluation]:
        self.prepare(protocol)
        path = self._record_path(protocol.protocol_sha256, record_id)
        if not path.exists():
            return None
        envelope = _load_json_path(path, role="Stage 3 checkpoint record")
        _exact_keys(envelope, ("schema", "protocol_sha256", "record_id", "payload", "self_sha256"),
                    "Stage 3 checkpoint envelope")
        if envelope["schema"] != CHECKPOINT_RECORD_SCHEMA:
            raise Stage3IntegrityError("unknown checkpoint record schema")
        if envelope["protocol_sha256"] != protocol.protocol_sha256:
            raise Stage3IntegrityError("checkpoint protocol binding changed")
        if envelope["record_id"] != record_id:
            raise Stage3IntegrityError("checkpoint record identity changed")
        material = {
            "schema": envelope["schema"],
            "protocol_sha256": envelope["protocol_sha256"],
            "record_id": envelope["record_id"],
            "payload": envelope["payload"],
        }
        if not _is_sha256(envelope["self_sha256"]) or _sha256(material) != envelope["self_sha256"]:
            raise Stage3IntegrityError("checkpoint record self-hash mismatch")
        if not isinstance(envelope["payload"], Mapping):
            raise Stage3IntegrityError("checkpoint record payload is invalid")
        record = _record_from_mapping(envelope["payload"])
        if record.record_id != record_id:
            raise Stage3IntegrityError("checkpoint payload identity changed")
        _verify_record_against_protocol(protocol, record)
        return record

    def publish(
        self,
        protocol: Stage3KnownTruthProtocol,
        record: Stage3CaseEvaluation,
    ) -> Stage3CaseEvaluation:
        self.prepare(protocol)
        record = _record_from_mapping(_record_payload(record))
        _verify_record_against_protocol(protocol, record)
        path = self._record_path(protocol.protocol_sha256, record.record_id)
        payload = _record_payload(record)
        material = {
            "schema": CHECKPOINT_RECORD_SCHEMA,
            "protocol_sha256": protocol.protocol_sha256,
            "record_id": record.record_id,
            "payload": payload,
        }
        envelope = {**material, "self_sha256": _sha256(material)}
        if path.exists():
            existing = self.load(protocol, record.record_id)
            if (
                    existing is None
                    or _scientific_case_payload(existing)
                    != _scientific_case_payload(record)):
                raise Stage3IntegrityError("an existing checkpoint record differs")
            return existing
        try:
            _atomic_json(path, envelope)
        except Stage3IntegrityError:
            if path.exists():
                existing = self.load(protocol, record.record_id)
                if (
                        existing is not None
                        and _scientific_case_payload(existing)
                        == _scientific_case_payload(record)):
                    return existing
            raise
        return record


def _load_json_path(path: Path, *, role: str) -> Mapping[str, Any]:
    _reject_redirects(path, role)
    try:
        size = path.stat().st_size
        if size > MAX_JSON_BYTES:
            raise Stage3IntegrityError(f"{role} is larger than 16 MiB")
        return _load_json_text(path.read_text(encoding="utf-8"), role=role)
    except Stage3IntegrityError:
        raise
    except (OSError, UnicodeError) as exc:
        raise Stage3IntegrityError(f"could not read {role}") from exc


def _verify_stage2_binding(
    protocol: Stage3KnownTruthProtocol,
    result: Stage2SimpleOptimizationResult,
) -> None:
    if not isinstance(result, Stage2SimpleOptimizationResult):
        raise Stage3IntegrityError("Stage 2 result type changed")
    payload = result.to_public_dict()
    if payload.get("result_sha256") != protocol.stage2_result_sha256:
        raise Stage3IntegrityError("Stage 2 result changed after protocol freeze")
    if (
        result.input_content_sha256 != protocol.stage2_input_content_sha256
        or result.run_contract_sha256 != protocol.stage2_run_contract_sha256
        or int(result.input_file_count) != protocol.stage2_input_file_count
        or int(result.input_total_size_bytes) != protocol.stage2_input_total_size_bytes
        or str(result.checkpoint_run_path) != protocol.stage2_checkpoint_run_path
        or tuple(result.checkpoint_chunk_sha256)
        != protocol.stage2_checkpoint_chunk_sha256
    ):
        raise Stage3IntegrityError("Stage 2 provenance changed after protocol freeze")


def run_stage3_known_truth(
    protocol: Stage3KnownTruthProtocol,
    stage2_result: Stage2SimpleOptimizationResult,
    reference_image: np.ndarray,
    *,
    progress_cb: Optional[ProgressCallback] = None,
    phase_cb: Optional[PhaseCallback] = None,
    cancel_cb: Optional[CancelCallback] = None,
    checkpoint_store: Optional[Stage3CheckpointStore] = None,
    engine_factory: EngineFactory = DICEngine,
) -> Stage3KnownTruthResult:
    """Run the frozen two-stage, at-most-44-solve product comparison.

    Only the current independent-noise contract runs or resumes.  Saved
    results of older contracts stay readable with their historical footprint
    and selection wording, but their images are no longer generated.
    """

    protocol = Stage3KnownTruthProtocol.from_json(protocol.to_json())
    _require_runnable_contract(protocol)
    _verify_stage2_binding(protocol, stage2_result)
    expected_protocol = build_stage3_known_truth_protocol(
        stage2_result,
        reference_image,
        roi=protocol.source_roi_xywh,
        subset_size_px=protocol.provisional_subset_size_px,
        pixel_scale_mm_per_px=protocol.pixel_scale_mm_per_px,
    )
    # from_json already required an exact registered complete text variant.
    expected_protocol = replace(expected_protocol, limitations=protocol.limitations)
    expected_protocol = replace(
        expected_protocol, protocol_sha256=_sha256(expected_protocol._payload_without_hash()))
    if expected_protocol.to_public_dict() != protocol.to_public_dict():
        raise Stage3IntegrityError(
            "Stage 3 protocol differs from the deterministic product protocol")
    if cancel_cb is not None and cancel_cb():
        raise Stage3KnownTruthCancelled(
            "Stage 3 comparison was cancelled")
    if phase_cb is not None:
        phase_cb(
            "known_truth_generation",
            "既知の変位とひずみを持つ32条件の画像を生成しています。",
        )
    cases = generate_stage3_known_truth_cases(
        protocol, reference_image)
    if len(cases) != CASE_COUNT:
        raise Stage3IntegrityError(
            "generated Stage 3 case count changed")
    case_by_id = {case.name: case for case in cases}
    if tuple(case_by_id) != tuple(
            spec.case_id for spec in protocol.case_specs):
        raise Stage3IntegrityError(
            "generated Stage 3 case identity changed")
    if checkpoint_store is not None:
        checkpoint_store.prepare(protocol)

    estimated_total = protocol.estimated_dic_run_count
    completed = 0
    reused = 0
    started = time.perf_counter()
    guard_records: list[Stage3CaseEvaluation] = []
    retained_results: dict[str, DICResult] = {}
    fresh_guard_ids: set[str] = set()
    if progress_cb is not None:
        progress_cb(0, estimated_total)
    if phase_cb is not None:
        phase_cb(
            "subpixel_guard",
            "主方式を選ぶための4条件で、4つの位置推定方式を比較しています（製品の位置計算16回）。",
        )

    # Selection precedes immutable publication.  If cancellation occurs here,
    # the at-most-sixteen freshly computed guard solves are deliberately
    # repeated on resume so a core-only record can never block later
    # publication of the selected method's postprocess rows.
    for run_spec in protocol.guard_run_inventory:
        if cancel_cb is not None and cancel_cb():
            raise Stage3KnownTruthCancelled(
                "Stage 3 comparison was cancelled")
        record_id = hashlib.sha256(_canonical_bytes({
            "protocol_sha256": protocol.protocol_sha256,
            "candidate_id": run_spec.candidate_id,
            "case_id": run_spec.case_id,
        })).hexdigest()
        record = (
            checkpoint_store.load(protocol, record_id)
            if checkpoint_store is not None else None)
        if record is None:
            captured: list[DICResult] = []
            record = _run_one_case(
                record_id=record_id,
                candidate_id=run_spec.candidate_id,
                case=case_by_id[run_spec.case_id],
                subset=run_spec.subset_size_px,
                mode=run_spec.subpixel_mode,
                step=protocol.comparison_step_size_px,
                search=protocol.search_range_px,
                engine_factory=engine_factory,
                cancel_cb=cancel_cb,
                postprocess_grid=(),
                retained_result_cb=captured.append,
            )
            fresh_guard_ids.add(record_id)
            if captured:
                retained_results[record_id] = captured[0]
        else:
            reused += 1
        _verify_record_against_protocol(protocol, record)
        if (
                record.candidate_id != run_spec.candidate_id
                or record.case_id != run_spec.case_id
                or record.subset_size_px != run_spec.subset_size_px):
            raise Stage3IntegrityError(
                "checkpoint guard record belongs to another condition")
        guard_records.append(record)
        completed += 1
        if progress_cb is not None:
            progress_cb(completed, estimated_total)

    (
        selected_mode,
        selection_reason,
        preferred_consistent,
        selection_warnings,
        core,
    ) = _select_primary_mode(protocol, guard_records)
    selected_candidate_id = (
        f"s{protocol.provisional_subset_size_px}_{selected_mode}"
        if selected_mode else "")
    if phase_cb is not None:
        if selected_mode:
            phase_cb(
                "primary_selected",
                "4条件の比較から主方式「"
                f"{SUBPIXEL_MODE_LABELS_JA[selected_mode]}」を選び、"
                "32条件での後処理設定の比較を準備しています。",
            )
        else:
            phase_cb(
                "guard_stopped",
                "4方式すべてで、4条件のうち少なくとも1条件に有効な計測点がなかったため、後処理設定の比較を行わず終了します。",
            )

    finalized_guard_records: list[Stage3CaseEvaluation] = []
    for record in guard_records:
        should_have_post = bool(
            selected_mode
            and record.candidate_id == selected_candidate_id)
        if should_have_post:
            if len(record.postprocess) == len(POSTPROCESS_GRID):
                finalized = record
            elif not record.postprocess and record.record_id in retained_results:
                post_rows = _evaluate_postprocess_rows(
                    retained_results[record.record_id],
                    case_by_id[record.case_id],
                    step=protocol.comparison_step_size_px,
                    search=protocol.search_range_px,
                    cancel_cb=cancel_cb,
                    postprocess_grid=protocol.postprocess_grid,
                )
                finalized = replace(record, postprocess=post_rows)
            else:
                raise Stage3IntegrityError(
                    "selected guard checkpoint lacks its registered postprocess rows")
        else:
            if record.postprocess:
                raise Stage3IntegrityError(
                    "non-primary guard checkpoint contains postprocess rows")
            finalized = record
        finalized_guard_records.append(finalized)

    published_guard_records: list[Stage3CaseEvaluation] = []
    for record in finalized_guard_records:
        if cancel_cb is not None and cancel_cb():
            raise Stage3KnownTruthCancelled(
                "Stage 3 comparison was cancelled")
        finalized = (
            checkpoint_store.publish(protocol, record)
            if checkpoint_store is not None
            and record.record_id in fresh_guard_ids
            else record)
        published_guard_records.append(finalized)
    guard_records = published_guard_records
    # A competing publisher may have supplied identical scientific values
    # with different elapsed times.  Selection never uses elapsed time, but
    # the saved core aggregates must describe the records actually adopted.
    core = _select_primary_mode(protocol, guard_records)[4]
    if checkpoint_store is not None:
        checkpoint_store.publish_selection(protocol, guard_records)

    records: list[Stage3CaseEvaluation] = list(guard_records)
    if selected_mode:
        if phase_cb is not None:
            phase_cb(
                "primary_full_bank",
                "選んだ主方式だけで残り28条件を解析し、各条件で120通りの後処理設定を比較しています。",
            )
        for case_id in protocol.primary_completion_case_ids:
            if cancel_cb is not None and cancel_cb():
                raise Stage3KnownTruthCancelled(
                    "Stage 3 comparison was cancelled")
            record_id = hashlib.sha256(_canonical_bytes({
                "protocol_sha256": protocol.protocol_sha256,
                "candidate_id": selected_candidate_id,
                "case_id": case_id,
            })).hexdigest()
            record = (
                checkpoint_store.load(protocol, record_id)
                if checkpoint_store is not None else None)
            if record is None:
                record = _run_one_case(
                    record_id=record_id,
                    candidate_id=selected_candidate_id,
                    case=case_by_id[case_id],
                    subset=protocol.provisional_subset_size_px,
                    mode=selected_mode,
                    step=protocol.comparison_step_size_px,
                    search=protocol.search_range_px,
                    engine_factory=engine_factory,
                    cancel_cb=cancel_cb,
                    postprocess_grid=protocol.postprocess_grid,
                )
                if cancel_cb is not None and cancel_cb():
                    raise Stage3KnownTruthCancelled(
                        "Stage 3 comparison was cancelled")
                if checkpoint_store is not None:
                    record = checkpoint_store.publish(protocol, record)
            else:
                reused += 1
            _verify_record_against_protocol(protocol, record)
            if (
                    record.candidate_id != selected_candidate_id
                    or record.case_id != case_id
                    or len(record.postprocess) != len(POSTPROCESS_GRID)):
                raise Stage3IntegrityError(
                    "checkpoint primary record belongs to another condition")
            records.append(record)
            completed += 1
            if progress_cb is not None:
                progress_cb(completed, estimated_total)
    elif progress_cb is not None:
        # Before selection the final denominator was unknowable.
        progress_cb(completed, completed)

    expected_completed = (
        EXPECTED_DIC_RUN_COUNT if selected_mode
        else len(protocol.guard_run_inventory))
    if completed != expected_completed or len(records) != expected_completed:
        raise Stage3IntegrityError(
            "Stage 3 comparison inventory is incomplete")
    if cancel_cb is not None and cancel_cb():
        raise Stage3KnownTruthCancelled(
            "Stage 3 comparison was cancelled")
    if phase_cb is not None:
        phase_cb(
            "aggregation",
            "失敗点を分母に残し、変形種類とノイズ有無の16層を等しい重みで集計しています。",
        )

    eligible_guard_ids = {
        row.candidate_id for row in core
        if _core_has_scored_every_case(tuple(
            record for record in guard_records
            if record.candidate_id == row.candidate_id))
    }
    eligible_core = tuple(
        row for row in core
        if row.candidate_id in eligible_guard_ids)
    core_shortlist = diagnostic_pareto_shortlist(eligible_core)

    primary_records = tuple(
        record for record in records
        if selected_mode
        and record.candidate_id == selected_candidate_id)
    primary_full = (
        _aggregate_core(primary_records)
        if selected_mode else None)
    if selected_mode and len(primary_records) != CASE_COUNT:
        raise Stage3IntegrityError(
            "Stage 3 primary full-bank inventory is incomplete")
    case_specs = {
        spec.case_id: spec for spec in protocol.case_specs
    }
    if selected_mode:
        post, strata = _aggregate_post(
            primary_full, primary_records, case_specs,
            calculation_contract_version=protocol.calculation_contract_version)
        post_shortlist = diagnostic_pareto_shortlist(tuple(
            row for row in post
            if _postprocess_has_scored_every_case(
                primary_records, row.postprocess_id)))
    else:
        post, strata, post_shortlist = (), (), ()

    development_usable = bool(
        selected_mode
        and _core_has_scored_every_case(primary_records)
        and post_shortlist)
    post_shortlist_ids = tuple(
        row.candidate_id for row in post_shortlist)
    warnings = _final_result_warnings(
        selection_warnings,
        selected_mode,
        primary_records,
        post_shortlist_ids,
    )
    if cancel_cb is not None and cancel_cb():
        raise Stage3KnownTruthCancelled(
            "Stage 3 comparison was cancelled")

    comparison_summary = _comparison_summary_ja(
        selected_mode, development_usable)

    scientific_material = _scientific_result_material(
        protocol_sha256=protocol.protocol_sha256,
        case_evaluations=records,
        core_evaluations=core,
        primary_full_evaluation=primary_full,
        postprocess_evaluations=post,
        postprocess_strata=strata,
        core_shortlist_ids=tuple(
            row.candidate_id for row in core_shortlist),
        postprocess_shortlist_ids=post_shortlist_ids,
        selected_primary_mode=selected_mode,
        primary_selection_reason=selection_reason,
        subpixel_guard_consistent=preferred_consistent,
        warnings=warnings,
        development_usable=development_usable,
    )
    result = Stage3KnownTruthResult(
        protocol=protocol,
        protocol_sha256=protocol.protocol_sha256,
        stage2_result_sha256=protocol.stage2_result_sha256,
        stage2_input_content_sha256=protocol.stage2_input_content_sha256,
        stage2_run_contract_sha256=protocol.stage2_run_contract_sha256,
        stage2_input_file_count=protocol.stage2_input_file_count,
        stage2_input_total_size_bytes=protocol.stage2_input_total_size_bytes,
        stage2_checkpoint_run_path=protocol.stage2_checkpoint_run_path,
        stage2_checkpoint_chunk_sha256=(
            protocol.stage2_checkpoint_chunk_sha256),
        source_path=protocol.source_path,
        status="development_complete",
        technical_complete=True,
        development_usable=development_usable,
        development_only=True,
        final_qualification=False,
        apply_authorized=False,
        holdout_opened=False,
        comparison_summary_ja=comparison_summary,
        selected_primary_mode=selected_mode,
        primary_selection_reason=selection_reason,
        subpixel_guard_consistent=preferred_consistent,
        warnings=warnings,
        case_evaluations=tuple(records),
        core_evaluations=core,
        primary_full_evaluation=primary_full,
        postprocess_evaluations=post,
        postprocess_strata=strata,
        core_shortlist_ids=tuple(
            row.candidate_id for row in core_shortlist),
        postprocess_shortlist_ids=post_shortlist_ids,
        case_count=CASE_COUNT,
        dic_run_count=completed,
        checkpoint_record_count=(
            completed if checkpoint_store is not None else 0),
        checkpoint_reused_count=reused,
        elapsed_seconds=float(max(
            0.0, time.perf_counter() - started)),
        limitations=protocol.limitations,
        scientific_payload_sha256=_sha256(scientific_material),
    )
    result = replace(
        result,
        result_sha256=_sha256(result._payload_without_hash()),
    )
    return Stage3KnownTruthResult.from_json(result.to_json())


__all__ = [
    "DICEngine",
    "Stage3CaseEvaluation",
    "Stage3CaseSpec",
    "Stage3CheckpointStore",
    "Stage3CoreCandidate",
    "Stage3CoreEvaluation",
    "Stage3GuardRunSpec",
    "Stage3IntegrityError",
    "Stage3KnownTruthCancelled",
    "Stage3KnownTruthError",
    "Stage3KnownTruthProtocol",
    "Stage3KnownTruthResult",
    "Stage3PrimarySelectionRule",
    "Stage3PostprocessEvaluation",
    "Stage3PostprocessStratumEvaluation",
    "build_stage3_known_truth_protocol",
    "diagnostic_pareto_shortlist",
    "generate_stage3_known_truth_cases",
    "registered_truth_strain_summary",
    "run_stage3_known_truth",
]
