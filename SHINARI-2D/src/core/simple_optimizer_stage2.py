"""Subset selection and full-sequence checks for the quick optimizer.

Stage 2 selects a provisional subset from the comparison produced by
:mod:`optimizer_stage12`, retaining that comparison's search radius and grid
spacing. Selection first chooses the smallest candidate that passed the
search-radius checks and has all planned points valid; if none qualifies, it
applies the ratio criteria in :func:`_select_provisional_subset`.
The selected subset is then evaluated over all selected frames in two modes:

* fixed reference -- the first selected frame against every later selected frame;
* adjacent reference -- each selected frame against its selected predecessor.

Template matching, Gaussian peak interpolation and zero displacement smoothing
provide a common baseline for these checks. Later optimizer comparisons assess
the remaining analysis settings.
"""

from __future__ import annotations

from collections import deque
from contextlib import closing
import dataclasses
from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Deque, Iterator, Mapping, NoReturn, Optional, Sequence

import numpy as np

from . import optimizer_parallel
from .dic_engine import DICEngine, DICParameters
from .hardware import limit_native_threads
from .optimizer_input import OptimizerFrameSource
from .optimizer_parallel import (
    LoaderReopenSpec,
    OptimizerPoolCancelled,
    OptimizerPoolFailure,
    OptimizerProcessPlan,
    OptimizerProcessPool,
)
from .optimizer_stage12 import stage12_baseline_params
from .optimizer_stage2_full_recording import (
    _COMPLETE_SELECTION_REASONS,
    ValidPointCandidate,
    ValidPointPlateauCandidateEvidence,
    ValidPointPlateauSelection,
    dic_result_to_pair_evidence,
    select_complete_valid_point_candidate,
    select_valid_point_plateau,
)
from .optimizer_survey import (
    CoarseSurveyConfig,
    PairSurveyEvidence,
    classify_survey,
)
from .simple_optimizer_resume import Stage2CheckpointRecord

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]
PhaseCallback = Callable[[str, str], None]
CancelCallback = Callable[[], bool]

# Target frames in one worker task. Each task reads one extra frame for its
# adjacent reference, so shorter tasks would waste more reads.
_PROCESS_TASK_MIN_FRAMES = 4
_PROCESS_TASK_MAX_FRAMES = 16
_WORKER: dict[str, Any] = {}

_RESOLVED_STATES = frozenset(("neutral", "active_classified"))
_MAX_SAVED_CANDIDATES = 256
_MINIMUM_PROVISIONAL_VALID_POINT_RATIO = 0.99
_MAXIMUM_PROVISIONAL_GAP_TO_BEST_LARGER_RATIO = 0.005
_REQUIRED_LARGER_RESOLVED_COMPARATORS = 2


class Stage2SimpleOptimizationError(RuntimeError):
    """Raised when Stage 2 input is invalid or a comparison cannot be completed."""


class Stage2SimpleOptimizationCancelled(Stage2SimpleOptimizationError):
    """Raised after an explicit user cancellation request."""


@dataclass(frozen=True)
class Stage2CandidateEvidence:
    """Point counts and search-radius checks for one preliminary subset.

    ``valid_point_ratio`` is valid points divided by all expected points,
    including failed points in the denominator. Subset size is in pixels.
    """

    subset_size_px: int
    valid_point_count: int
    expected_point_count: int
    valid_point_ratio: float
    search_resolved: bool
    search_resolution_reason: str


@dataclass(frozen=True)
class Stage2ModeSummary:
    """Summary over all selected image pairs for one reference mode.

    Valid-point fractions use all evaluated points; resolved-pair fractions
    use all image pairs. Resolved pairs have below-threshold motion (``neutral``)
    or a motion classification (``active_classified``). The winning vote fraction
    follows :func:`classify_survey`. Motion is in pixels; gradients and strains
    are dimensionless. Summary quantiles use finite values only.
    """

    mode: str
    classification: str
    classification_reason: str
    winning_vote_fraction: float
    pair_count: int
    point_count: int
    valid_point_count: int
    valid_point_fraction: float
    resolved_pair_count: int
    resolved_pair_fraction: float
    maximum_consecutive_unresolved_pairs: int
    state_counts: Mapping[str, int]
    classification_counts: Mapping[str, int]
    motion_median_px: Mapping[str, Optional[float]]
    motion_p95_px: Mapping[str, Optional[float]]
    absolute_affine_gradient: Mapping[str, Optional[float]]
    absolute_principal_strain: Mapping[str, Optional[float]]
    local_residual_support_fraction: Mapping[str, Optional[float]]


@dataclass(frozen=True)
class Stage2SimpleOptimizationResult:
    """Full-sequence comparison and its eligibility for further optimization.

    ``scientific_usable_for_stage3_design`` requires at least 95% resolved
    adjacent pairs, at least 95% resolved pairs across either reference mode,
    and a known adjacent-mode classification. This software-specific rule
    controls eligibility for the next parameter comparison.
    """

    source_path: str
    source_mode: str
    analysis_start: int
    analysis_end: int
    analysis_step: int
    frame_count: int
    roi_xywh: Optional[tuple[int, int, int, int]]
    selected_subset_size_px: int
    comparison_step_size_px: int
    search_range_px: int
    candidates: tuple[Stage2CandidateEvidence, ...]
    plateau_selection: ValidPointPlateauSelection
    fixed_reference: Stage2ModeSummary
    adjacent_reference: Stage2ModeSummary
    union_resolved_pair_count: int
    union_resolved_pair_fraction: float
    maximum_consecutive_both_unresolved_pairs: int
    observed_active_deformation_classes: tuple[str, ...]
    reference_mode_interpretation: str
    technical_complete: bool
    scientific_usable_for_stage3_design: bool
    step2_passed: bool
    preliminary_elapsed_seconds: float
    full_recording_elapsed_seconds: float
    calculation_contract_version: str = "stage2-full-recording/4"
    input_content_sha256: str = ""
    input_file_count: int = 0
    input_total_size_bytes: int = 0
    run_contract_sha256: str = ""
    checkpoint_chunk_size: int = 0
    checkpoint_chunk_count: int = 0
    checkpoint_chunk_sha256: tuple[str, ...] = ()
    checkpoint_run_path: str = ""
    method: str = field(default="TplMatch", init=False)
    subpixel_method: str = field(default="gaussian", init=False)
    displacement_smoothing_sigma_px: float = field(default=0.0, init=False)
    time_integration: str = field(default="none", init=False)
    schema: str = field(
        default="shinari/simple-optimizer-stage2-result/2", init=False)

    def to_public_dict(self) -> dict[str, Any]:
        """Return the result fields and their SHA-256 checksum for JSON export."""

        payload = _json_ready(dataclasses.asdict(self))
        payload["result_sha256"] = _canonical_sha256(payload)
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the result as JSON text."""

        return json.dumps(
            self.to_public_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=int(indent),
            allow_nan=False,
        ) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Stage2SimpleOptimizationResult":
        """Validate and rebuild a saved, display-only Stage 2 result.

        Accept schema versions 1 and 2 after checking their fields, counts,
        selection and completion flags. Version 2 also checks the stored
        SHA-256 against the report contents.
        """

        payload = _saved_stage2_json_payload(text)
        return _stage2_result_from_public_dict(payload)


@dataclass(frozen=True)
class Stage2NoRecommendationResult:
    """Preliminary comparison in which no subset meets the selection criteria.

    Its separate schema stores the subset comparison without full-sequence
    results, allowing the comparison to be reopened before further analysis.
    """

    source_path: str
    source_mode: str
    analysis_start: int
    analysis_end: int
    analysis_step: int
    frame_count: int
    roi_xywh: Optional[tuple[int, int, int, int]]
    comparison_step_size_px: int
    search_range_px: int
    candidates: tuple[Stage2CandidateEvidence, ...]
    plateau_selection: ValidPointPlateauSelection
    preliminary_elapsed_seconds: float
    input_content_sha256: str = ""
    input_file_count: int = 0
    input_total_size_bytes: int = 0
    schema: str = field(
        default="shinari/simple-optimizer-stage2-no-recommendation/1",
        init=False,
    )

    @property
    def selected_subset_size_px(self) -> None:
        """Return None because no candidate meets the selection criteria."""

        return None

    @property
    def step2_passed(self) -> bool:
        """Report that full-recording verification was not run."""

        return False

    def to_public_dict(self) -> dict[str, Any]:
        """Return the comparison fields and their SHA-256 checksum."""

        payload = _json_ready(dataclasses.asdict(self))
        payload["result_sha256"] = _canonical_sha256(payload)
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the result as JSON text."""

        return json.dumps(
            self.to_public_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=int(indent),
            allow_nan=False,
        ) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Stage2NoRecommendationResult":
        """Validate and rebuild a saved no-recommendation comparison."""

        payload = _saved_stage2_json_payload(text)
        return _stage2_no_recommendation_from_public_dict(payload)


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
        return None
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    """Encode sorted, compact JSON for this module's content checksums."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _reject_duplicate_json_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_non_finite_json_number(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _saved_stage2_json_payload(text: str) -> Any:
    """Decode up to 16 MiB of JSON, rejecting duplicate keys and NaN/Infinity."""

    if not isinstance(text, str):
        raise ValueError("saved Stage 2 result must be JSON text")
    if len(text.encode("utf-8")) > 16 * 1024 * 1024:
        raise ValueError("saved Stage 2 result is larger than 16 MiB")
    try:
        return json.loads(
            text,
            parse_constant=_reject_non_finite_json_number,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("saved Stage 2 result is not valid JSON") from exc


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} contains a non-text key")
    return value


def _exact_keys(
    value: Mapping[str, Any], expected: Sequence[str], name: str,
) -> None:
    actual = set(value)
    wanted = set(expected)
    if actual != wanted:
        missing = ", ".join(sorted(wanted - actual)) or "none"
        extra = ", ".join(sorted(actual - wanted)) or "none"
        raise ValueError(
            f"{name} fields do not match the schema "
            f"(missing: {missing}; extra: {extra})")


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    return value


def _integer(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false")
    return bool(value)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _fraction(value: Any, name: str) -> float:
    result = _finite_number(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    return result


def _optional_finite(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    return _finite_number(value, name)


def _hex_sha256(value: Any, name: str, *, allow_empty: bool = False) -> str:
    result = _text(value, name)
    if allow_empty and result == "":
        return result
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return result


_CANDIDATE_FIELDS = (
    "subset_size_px", "valid_point_count", "expected_point_count",
    "valid_point_ratio", "search_resolved", "search_resolution_reason",
)
_PLATEAU_CANDIDATE_FIELDS = (
    "subset_size", "valid_point_ratio", "search_resolved",
    "larger_resolved_comparators", "best_larger_subset",
    "best_larger_valid_point_ratio", "gap_to_best_larger_ratio",
    "meets_minimum_valid_point_ratio", "has_required_larger_comparators",
    "within_maximum_gap", "eligible", "exclusion_reasons",
)
_PLATEAU_FIELDS = (
    "selected_subset", "minimum_valid_point_ratio",
    "maximum_gap_to_best_larger_ratio",
    "required_larger_resolved_comparators", "candidates", "reason",
)
_MODE_FIELDS = (
    "mode", "classification", "classification_reason",
    "winning_vote_fraction", "pair_count", "point_count",
    "valid_point_count", "valid_point_fraction", "resolved_pair_count",
    "resolved_pair_fraction", "maximum_consecutive_unresolved_pairs",
    "state_counts", "classification_counts", "motion_median_px",
    "motion_p95_px", "absolute_affine_gradient",
    "absolute_principal_strain", "local_residual_support_fraction",
)
_V1_RESULT_FIELDS = (
    "source_path", "source_mode", "analysis_start", "analysis_end",
    "analysis_step", "frame_count", "roi_xywh",
    "selected_subset_size_px", "comparison_step_size_px",
    "search_range_px", "candidates", "plateau_selection",
    "fixed_reference", "adjacent_reference", "union_resolved_pair_count",
    "union_resolved_pair_fraction",
    "maximum_consecutive_both_unresolved_pairs",
    "observed_active_deformation_classes", "reference_mode_interpretation",
    "technical_complete", "scientific_usable_for_stage3_design",
    "step2_passed", "preliminary_elapsed_seconds",
    "full_recording_elapsed_seconds", "method", "subpixel_method",
    "displacement_smoothing_sigma_px", "time_integration", "schema",
)
_V2_PROVENANCE_FIELDS = (
    "calculation_contract_version", "input_content_sha256",
    "input_file_count", "input_total_size_bytes", "run_contract_sha256",
    "checkpoint_chunk_size", "checkpoint_chunk_count",
    "checkpoint_chunk_sha256", "checkpoint_run_path", "result_sha256",
)
_NO_RECOMMENDATION_RESULT_FIELDS = (
    "source_path", "source_mode", "analysis_start", "analysis_end",
    "analysis_step", "frame_count", "roi_xywh",
    "comparison_step_size_px", "search_range_px", "candidates",
    "plateau_selection", "preliminary_elapsed_seconds",
    "input_content_sha256", "input_file_count", "input_total_size_bytes",
    "schema", "result_sha256",
)


def _candidate_from_dict(value: Any, index: int) -> Stage2CandidateEvidence:
    item = _mapping(value, f"candidates[{index}]")
    _exact_keys(item, _CANDIDATE_FIELDS, f"candidates[{index}]")
    total = _integer(
        item["expected_point_count"],
        f"candidates[{index}].expected_point_count", minimum=1)
    valid = _integer(
        item["valid_point_count"],
        f"candidates[{index}].valid_point_count", minimum=0)
    if valid > total:
        raise ValueError(f"candidates[{index}] has more valid than expected points")
    ratio = _fraction(
        item["valid_point_ratio"], f"candidates[{index}].valid_point_ratio")
    if not math.isclose(ratio, valid / total, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"candidates[{index}] has inconsistent valid-point ratio")
    return Stage2CandidateEvidence(
        subset_size_px=_integer(
            item["subset_size_px"], f"candidates[{index}].subset_size_px",
            minimum=1),
        valid_point_count=valid,
        expected_point_count=total,
        valid_point_ratio=ratio,
        search_resolved=_boolean(
            item["search_resolved"], f"candidates[{index}].search_resolved"),
        search_resolution_reason=_text(
            item["search_resolution_reason"],
            f"candidates[{index}].search_resolution_reason"),
    )


def _plateau_from_dict(value: Any) -> ValidPointPlateauSelection:
    item = _mapping(value, "plateau_selection")
    _exact_keys(item, _PLATEAU_FIELDS, "plateau_selection")
    raw_candidates = item["candidates"]
    if not isinstance(raw_candidates, list):
        raise ValueError("plateau_selection.candidates must be an array")
    if len(raw_candidates) > _MAX_SAVED_CANDIDATES:
        raise ValueError("plateau_selection contains too many candidates")
    evidence = []
    for index, raw in enumerate(raw_candidates):
        candidate = _mapping(raw, f"plateau_selection.candidates[{index}]")
        _exact_keys(
            candidate, _PLATEAU_CANDIDATE_FIELDS,
            f"plateau_selection.candidates[{index}]")
        raw_comparators = candidate["larger_resolved_comparators"]
        if not isinstance(raw_comparators, list):
            raise ValueError(
                f"plateau_selection.candidates[{index}]."
                "larger_resolved_comparators must be an array")
        comparators = []
        for comparator_index, raw_comparator in enumerate(raw_comparators):
            if not isinstance(raw_comparator, list) or len(raw_comparator) != 2:
                raise ValueError("plateau comparator must be [subset, ratio]")
            comparators.append((
                _integer(raw_comparator[0], "plateau comparator subset", minimum=1),
                _fraction(raw_comparator[1], "plateau comparator ratio"),
            ))
        best_subset_raw = candidate["best_larger_subset"]
        best_subset = (
            None if best_subset_raw is None else
            _integer(best_subset_raw, "best_larger_subset", minimum=1)
        )
        best_ratio = _optional_finite(
            candidate["best_larger_valid_point_ratio"],
            "best_larger_valid_point_ratio")
        gap = _optional_finite(
            candidate["gap_to_best_larger_ratio"],
            "gap_to_best_larger_ratio")
        raw_reasons = candidate["exclusion_reasons"]
        if not isinstance(raw_reasons, list) or not all(
                isinstance(reason, str) for reason in raw_reasons):
            raise ValueError("plateau exclusion_reasons must be a text array")
        evidence.append(ValidPointPlateauCandidateEvidence(
            subset_size=_integer(
                candidate["subset_size"], "plateau subset_size", minimum=1),
            valid_point_ratio=_fraction(
                candidate["valid_point_ratio"], "plateau valid_point_ratio"),
            search_resolved=_boolean(
                candidate["search_resolved"], "plateau search_resolved"),
            larger_resolved_comparators=tuple(comparators),
            best_larger_subset=best_subset,
            best_larger_valid_point_ratio=(
                float("nan") if best_ratio is None else best_ratio),
            gap_to_best_larger_ratio=(float("nan") if gap is None else gap),
            meets_minimum_valid_point_ratio=_boolean(
                candidate["meets_minimum_valid_point_ratio"],
                "plateau meets_minimum_valid_point_ratio"),
            has_required_larger_comparators=_boolean(
                candidate["has_required_larger_comparators"],
                "plateau has_required_larger_comparators"),
            within_maximum_gap=_boolean(
                candidate["within_maximum_gap"], "plateau within_maximum_gap"),
            eligible=_boolean(candidate["eligible"], "plateau eligible"),
            exclusion_reasons=tuple(raw_reasons),
        ))
    selected_raw = item["selected_subset"]
    selected = (
        None if selected_raw is None else
        _integer(selected_raw, "plateau_selection.selected_subset", minimum=1)
    )
    maximum_gap = _finite_number(
        item["maximum_gap_to_best_larger_ratio"],
        "plateau_selection.maximum_gap_to_best_larger_ratio")
    if maximum_gap < 0.0:
        raise ValueError(
            "plateau_selection.maximum_gap_to_best_larger_ratio is negative")
    return ValidPointPlateauSelection(
        selected_subset=selected,
        minimum_valid_point_ratio=_fraction(
            item["minimum_valid_point_ratio"],
            "plateau_selection.minimum_valid_point_ratio"),
        maximum_gap_to_best_larger_ratio=maximum_gap,
        required_larger_resolved_comparators=_integer(
            item["required_larger_resolved_comparators"],
            "plateau_selection.required_larger_resolved_comparators",
            minimum=1),
        candidates=tuple(evidence),
        reason=_text(item["reason"], "plateau_selection.reason"),
    )


def _count_map(value: Any, keys: Sequence[str], name: str) -> dict[str, int]:
    item = _mapping(value, name)
    _exact_keys(item, keys, name)
    return {
        key: _integer(item[key], f"{name}.{key}", minimum=0)
        for key in keys
    }


def _quantile_map(value: Any, name: str) -> dict[str, Optional[float]]:
    item = _mapping(value, name)
    keys = ("finite_count", "median", "p95", "maximum")
    _exact_keys(item, keys, name)
    finite_count = _integer(item["finite_count"], f"{name}.finite_count", minimum=0)
    result: dict[str, Optional[float]] = {"finite_count": finite_count}
    for key in ("median", "p95", "maximum"):
        result[key] = _optional_finite(item[key], f"{name}.{key}")
    if finite_count == 0 and any(result[key] is not None for key in keys[1:]):
        raise ValueError(f"{name} has values but a zero finite count")
    return result


def _mode_from_dict(value: Any, expected_mode: str) -> Stage2ModeSummary:
    item = _mapping(value, f"{expected_mode}_reference")
    _exact_keys(item, _MODE_FIELDS, f"{expected_mode}_reference")
    mode = _text(item["mode"], f"{expected_mode}_reference.mode")
    if mode != expected_mode:
        raise ValueError(f"{expected_mode}_reference has the wrong mode")
    pair_count = _integer(
        item["pair_count"], f"{expected_mode}_reference.pair_count", minimum=0)
    point_count = _integer(
        item["point_count"], f"{expected_mode}_reference.point_count", minimum=0)
    valid_count = _integer(
        item["valid_point_count"],
        f"{expected_mode}_reference.valid_point_count", minimum=0)
    resolved_count = _integer(
        item["resolved_pair_count"],
        f"{expected_mode}_reference.resolved_pair_count", minimum=0)
    if valid_count > point_count or resolved_count > pair_count:
        raise ValueError(f"{expected_mode}_reference counts are inconsistent")
    valid_fraction = _fraction(
        item["valid_point_fraction"],
        f"{expected_mode}_reference.valid_point_fraction")
    resolved_fraction = _fraction(
        item["resolved_pair_fraction"],
        f"{expected_mode}_reference.resolved_pair_fraction")
    if not math.isclose(
            valid_fraction, valid_count / max(1, point_count),
            rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"{expected_mode}_reference valid fraction is inconsistent")
    if not math.isclose(
            resolved_fraction, resolved_count / max(1, pair_count),
            rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(
            f"{expected_mode}_reference resolved fraction is inconsistent")
    state_keys = ("neutral", "active_classified", "active_ambiguous", "qc_invalid")
    class_keys = ("global_rigid", "uniaxial", "local", "mixed", "unknown")
    states = _count_map(
        item["state_counts"], state_keys,
        f"{expected_mode}_reference.state_counts")
    classes = _count_map(
        item["classification_counts"], class_keys,
        f"{expected_mode}_reference.classification_counts")
    if sum(states.values()) != pair_count or sum(classes.values()) != pair_count:
        raise ValueError(f"{expected_mode}_reference category counts are inconsistent")
    if resolved_count != states["neutral"] + states["active_classified"]:
        raise ValueError(f"{expected_mode}_reference resolved count is inconsistent")
    maximum_unresolved = _integer(
        item["maximum_consecutive_unresolved_pairs"],
        f"{expected_mode}_reference.maximum_consecutive_unresolved_pairs",
        minimum=0)
    if maximum_unresolved > pair_count:
        raise ValueError(
            f"{expected_mode}_reference unresolved run exceeds the pair count")
    classification = _text(
        item["classification"], f"{expected_mode}_reference.classification")
    if classification not in class_keys:
        raise ValueError(f"{expected_mode}_reference classification is unknown")
    return Stage2ModeSummary(
        mode=mode,
        classification=classification,
        classification_reason=_text(
            item["classification_reason"],
            f"{expected_mode}_reference.classification_reason"),
        winning_vote_fraction=_fraction(
            item["winning_vote_fraction"],
            f"{expected_mode}_reference.winning_vote_fraction"),
        pair_count=pair_count,
        point_count=point_count,
        valid_point_count=valid_count,
        valid_point_fraction=valid_fraction,
        resolved_pair_count=resolved_count,
        resolved_pair_fraction=resolved_fraction,
        maximum_consecutive_unresolved_pairs=maximum_unresolved,
        state_counts=states,
        classification_counts=classes,
        motion_median_px=_quantile_map(
            item["motion_median_px"],
            f"{expected_mode}_reference.motion_median_px"),
        motion_p95_px=_quantile_map(
            item["motion_p95_px"],
            f"{expected_mode}_reference.motion_p95_px"),
        absolute_affine_gradient=_quantile_map(
            item["absolute_affine_gradient"],
            f"{expected_mode}_reference.absolute_affine_gradient"),
        absolute_principal_strain=_quantile_map(
            item["absolute_principal_strain"],
            f"{expected_mode}_reference.absolute_principal_strain"),
        local_residual_support_fraction=_quantile_map(
            item["local_residual_support_fraction"],
            f"{expected_mode}_reference.local_residual_support_fraction"),
    )


def _stage2_result_from_public_dict(value: Any) -> Stage2SimpleOptimizationResult:
    payload = _mapping(value, "saved Stage 2 result")
    schema = _text(payload.get("schema"), "schema")
    if schema == "shinari/simple-optimizer-stage2-result/1":
        _exact_keys(payload, _V1_RESULT_FIELDS, "saved Stage 2 result")
    elif schema == "shinari/simple-optimizer-stage2-result/2":
        _exact_keys(
            payload, (*_V1_RESULT_FIELDS, *_V2_PROVENANCE_FIELDS),
            "saved Stage 2 result")
        claimed_hash = _hex_sha256(payload["result_sha256"], "result_sha256")
        unhashed = dict(payload)
        del unhashed["result_sha256"]
        if _canonical_sha256(unhashed) != claimed_hash:
            raise ValueError("saved Stage 2 result self-hash does not match")
    else:
        raise ValueError("unsupported saved Stage 2 result schema")

    if _text(payload["method"], "method") != "TplMatch":
        raise ValueError("saved Stage 2 result has an unsupported method")
    if _text(payload["subpixel_method"], "subpixel_method") != "gaussian":
        raise ValueError("saved Stage 2 result has an unsupported subpixel method")
    if _finite_number(
            payload["displacement_smoothing_sigma_px"],
            "displacement_smoothing_sigma_px") != 0.0:
        raise ValueError("saved Stage 2 result has unexpected displacement smoothing")
    if _text(payload["time_integration"], "time_integration") != "none":
        raise ValueError("saved Stage 2 result has unexpected time integration")

    raw_candidates = payload["candidates"]
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("candidates must be a non-empty array")
    if len(raw_candidates) > _MAX_SAVED_CANDIDATES:
        raise ValueError("saved Stage 2 result contains too many candidates")
    candidates = tuple(
        _candidate_from_dict(item, index)
        for index, item in enumerate(raw_candidates)
    )
    sizes = tuple(item.subset_size_px for item in candidates)
    if tuple(sorted(sizes)) != sizes or len(set(sizes)) != len(sizes):
        raise ValueError("candidate subset sizes must be unique and sorted")
    plateau = _plateau_from_dict(payload["plateau_selection"])
    selected = _integer(
        payload["selected_subset_size_px"], "selected_subset_size_px", minimum=1)
    if plateau.selected_subset != selected or selected not in set(sizes):
        raise ValueError("selected subset is inconsistent with candidate evidence")
    if tuple(item.subset_size for item in plateau.candidates) != sizes:
        raise ValueError("plateau evidence does not match candidate order")
    selection_rows = tuple(
        ValidPointCandidate(
            subset_size=item.subset_size_px,
            valid_point_ratio=item.valid_point_ratio,
            search_resolved=item.search_resolved,
            valid_point_count=item.valid_point_count,
            expected_point_count=item.expected_point_count,
        )
        for item in candidates
    )
    if plateau.reason in _COMPLETE_SELECTION_REASONS:
        rebuilt_plateau = select_complete_valid_point_candidate(selection_rows)
    else:
        # Rebuild ratio-based selections here. The branch above preserves
        # compatibility with saved selections based on complete point counts.
        rebuilt_plateau = _select_provisional_subset(selection_rows)
    if _json_ready(rebuilt_plateau) != _json_ready(plateau):
        raise ValueError("plateau evidence is internally inconsistent")
    for candidate, plateau_candidate in zip(candidates, plateau.candidates):
        if (
            candidate.valid_point_ratio != plateau_candidate.valid_point_ratio
            or candidate.search_resolved != plateau_candidate.search_resolved
        ):
            raise ValueError("candidate and plateau evidence disagree")

    frame_count = _integer(payload["frame_count"], "frame_count", minimum=2)
    fixed = _mode_from_dict(payload["fixed_reference"], "fixed")
    adjacent = _mode_from_dict(payload["adjacent_reference"], "adjacent")
    expected_pairs = frame_count - 1
    if fixed.pair_count != expected_pairs or adjacent.pair_count != expected_pairs:
        raise ValueError("saved Stage 2 result does not cover every target frame")
    union_count = _integer(
        payload["union_resolved_pair_count"],
        "union_resolved_pair_count", minimum=0)
    if union_count > expected_pairs:
        raise ValueError("union_resolved_pair_count exceeds the pair count")
    union_fraction = _fraction(
        payload["union_resolved_pair_fraction"],
        "union_resolved_pair_fraction")
    if not math.isclose(
            union_fraction, union_count / expected_pairs,
            rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("union resolved fraction is inconsistent")
    roi_raw = payload["roi_xywh"]
    if roi_raw is None:
        roi = None
    else:
        if not isinstance(roi_raw, list) or len(roi_raw) != 4:
            raise ValueError("roi_xywh must be null or [x, y, width, height]")
        roi = tuple(_integer(value, "roi_xywh value") for value in roi_raw)
        if roi[0] < 0 or roi[1] < 0 or roi[2] <= 0 or roi[3] <= 0:
            raise ValueError("roi_xywh is invalid")
    observed_raw = payload["observed_active_deformation_classes"]
    allowed_classes = {"global_rigid", "uniaxial", "local", "mixed"}
    if not isinstance(observed_raw, list) or any(
            not isinstance(item, str) or item not in allowed_classes
            for item in observed_raw):
        raise ValueError("observed deformation classes are invalid")
    observed = tuple(observed_raw)
    if tuple(sorted(set(observed))) != observed:
        raise ValueError("observed deformation classes must be unique and sorted")

    if schema.endswith("/2"):
        calculation_version = _text(
            payload["calculation_contract_version"],
            "calculation_contract_version")
        input_hash = _hex_sha256(
            payload["input_content_sha256"], "input_content_sha256",
            allow_empty=True)
        input_file_count = _integer(
            payload["input_file_count"], "input_file_count", minimum=0)
        input_size = _integer(
            payload["input_total_size_bytes"],
            "input_total_size_bytes", minimum=0)
        contract_hash = _hex_sha256(
            payload["run_contract_sha256"], "run_contract_sha256",
            allow_empty=True)
        chunk_size = _integer(
            payload["checkpoint_chunk_size"],
            "checkpoint_chunk_size", minimum=0)
        chunk_count = _integer(
            payload["checkpoint_chunk_count"],
            "checkpoint_chunk_count", minimum=0)
        raw_chunk_hashes = payload["checkpoint_chunk_sha256"]
        if not isinstance(raw_chunk_hashes, list):
            raise ValueError("checkpoint_chunk_sha256 must be an array")
        chunk_hashes = tuple(
            _hex_sha256(item, "checkpoint chunk SHA-256")
            for item in raw_chunk_hashes)
        if chunk_count != len(chunk_hashes):
            raise ValueError("checkpoint chunk count and hash list differ")
        checkpoint_path = _text(
            payload["checkpoint_run_path"], "checkpoint_run_path")
        has_provenance = bool(input_hash or contract_hash or chunk_count)
        if has_provenance and not (
                input_hash and contract_hash and input_file_count >= 1
                and input_size >= 0 and chunk_size >= 1 and chunk_count >= 1
                and checkpoint_path):
            raise ValueError("saved Stage 2 provenance is incomplete")
        if has_provenance and chunk_count != math.ceil(expected_pairs / chunk_size):
            raise ValueError("saved Stage 2 checkpoint coverage is incomplete")
    else:
        calculation_version = "stage2-full-recording/1"
        input_hash = ""
        input_file_count = 0
        input_size = 0
        contract_hash = ""
        chunk_size = 0
        chunk_count = 0
        chunk_hashes = ()
        checkpoint_path = ""

    technical_complete = _boolean(
        payload["technical_complete"], "technical_complete")
    scientific_usable = _boolean(
        payload["scientific_usable_for_stage3_design"],
        "scientific_usable_for_stage3_design")
    step2_passed = _boolean(payload["step2_passed"], "step2_passed")
    expected_scientific_usable = bool(
        adjacent.resolved_pair_fraction >= 0.95
        and union_fraction >= 0.95
        and adjacent.classification != "unknown"
    )
    if not technical_complete:
        raise ValueError("saved Stage 2 result is not technically complete")
    if scientific_usable != expected_scientific_usable:
        raise ValueError("scientific usability flag is inconsistent")
    if step2_passed != bool(technical_complete and scientific_usable):
        raise ValueError("step2_passed is inconsistent with completion flags")
    interpretation = _text(
        payload["reference_mode_interpretation"],
        "reference_mode_interpretation")
    if interpretation != _reference_mode_interpretation(
            fixed.classification, adjacent.classification):
        raise ValueError("reference-mode interpretation is inconsistent")
    preliminary_elapsed = _finite_number(
        payload["preliminary_elapsed_seconds"],
        "preliminary_elapsed_seconds")
    full_elapsed = _finite_number(
        payload["full_recording_elapsed_seconds"],
        "full_recording_elapsed_seconds")
    if preliminary_elapsed < 0.0 or full_elapsed < 0.0:
        raise ValueError("saved Stage 2 elapsed times must be non-negative")
    analysis_start = _integer(
        payload["analysis_start"], "analysis_start", minimum=0)
    analysis_end = _integer(
        payload["analysis_end"], "analysis_end", minimum=0)
    if analysis_end < analysis_start:
        raise ValueError("analysis range is reversed")
    return Stage2SimpleOptimizationResult(
        source_path=_text(payload["source_path"], "source_path"),
        source_mode=_text(payload["source_mode"], "source_mode"),
        analysis_start=analysis_start,
        analysis_end=analysis_end,
        analysis_step=_integer(
            payload["analysis_step"], "analysis_step", minimum=1),
        frame_count=frame_count,
        roi_xywh=roi,
        selected_subset_size_px=selected,
        comparison_step_size_px=_integer(
            payload["comparison_step_size_px"],
            "comparison_step_size_px", minimum=1),
        search_range_px=_integer(
            payload["search_range_px"], "search_range_px", minimum=1),
        candidates=candidates,
        plateau_selection=plateau,
        fixed_reference=fixed,
        adjacent_reference=adjacent,
        union_resolved_pair_count=union_count,
        union_resolved_pair_fraction=union_fraction,
        maximum_consecutive_both_unresolved_pairs=_integer(
            payload["maximum_consecutive_both_unresolved_pairs"],
            "maximum_consecutive_both_unresolved_pairs", minimum=0),
        observed_active_deformation_classes=observed,
        reference_mode_interpretation=interpretation,
        technical_complete=technical_complete,
        scientific_usable_for_stage3_design=scientific_usable,
        step2_passed=step2_passed,
        preliminary_elapsed_seconds=preliminary_elapsed,
        full_recording_elapsed_seconds=full_elapsed,
        calculation_contract_version=calculation_version,
        input_content_sha256=input_hash,
        input_file_count=input_file_count,
        input_total_size_bytes=input_size,
        run_contract_sha256=contract_hash,
        checkpoint_chunk_size=chunk_size,
        checkpoint_chunk_count=chunk_count,
        checkpoint_chunk_sha256=chunk_hashes,
        checkpoint_run_path=checkpoint_path,
    )


def _stage2_no_recommendation_from_public_dict(
    value: Any,
) -> Stage2NoRecommendationResult:
    """Validate the independent representative-comparison result schema."""

    payload = _mapping(value, "saved Stage 2 comparison result")
    _exact_keys(
        payload,
        _NO_RECOMMENDATION_RESULT_FIELDS,
        "saved Stage 2 comparison result",
    )
    if _text(payload["schema"], "schema") != (
            "shinari/simple-optimizer-stage2-no-recommendation/1"):
        raise ValueError("unsupported saved Stage 2 result schema")
    claimed_hash = _hex_sha256(payload["result_sha256"], "result_sha256")
    unhashed = dict(payload)
    del unhashed["result_sha256"]
    if _canonical_sha256(unhashed) != claimed_hash:
        raise ValueError("saved Stage 2 result self-hash does not match")

    raw_candidates = payload["candidates"]
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("candidates must be a non-empty array")
    if len(raw_candidates) > _MAX_SAVED_CANDIDATES:
        raise ValueError("saved Stage 2 result contains too many candidates")
    candidates = tuple(
        _candidate_from_dict(item, index)
        for index, item in enumerate(raw_candidates)
    )
    sizes = tuple(item.subset_size_px for item in candidates)
    if tuple(sorted(sizes)) != sizes or len(set(sizes)) != len(sizes):
        raise ValueError("candidate subset sizes must be unique and sorted")

    selection = _plateau_from_dict(payload["plateau_selection"])
    if selection.selected_subset is not None:
        raise ValueError(
            "no-recommendation result unexpectedly contains a selected subset")
    if tuple(item.subset_size for item in selection.candidates) != sizes:
        raise ValueError("selection evidence does not match candidate order")
    selection_rows = tuple(
        ValidPointCandidate(
            subset_size=item.subset_size_px,
            valid_point_ratio=item.valid_point_ratio,
            search_resolved=item.search_resolved,
            valid_point_count=item.valid_point_count,
            expected_point_count=item.expected_point_count,
        )
        for item in candidates
    )
    if selection.reason in _COMPLETE_SELECTION_REASONS:
        rebuilt_selection = select_complete_valid_point_candidate(selection_rows)
    else:
        rebuilt_selection = _select_provisional_subset(selection_rows)
    if _json_ready(rebuilt_selection) != _json_ready(selection):
        raise ValueError("selection evidence is internally inconsistent")
    for candidate, selection_candidate in zip(
            candidates, selection.candidates):
        if (
            candidate.valid_point_ratio
            != selection_candidate.valid_point_ratio
            or candidate.search_resolved
            != selection_candidate.search_resolved
        ):
            raise ValueError("candidate and selection evidence disagree")

    roi_raw = payload["roi_xywh"]
    if roi_raw is None:
        roi = None
    else:
        if not isinstance(roi_raw, list) or len(roi_raw) != 4:
            raise ValueError("roi_xywh must be null or [x, y, width, height]")
        roi = tuple(_integer(item, "roi_xywh value") for item in roi_raw)
        if roi[0] < 0 or roi[1] < 0 or roi[2] <= 0 or roi[3] <= 0:
            raise ValueError("roi_xywh is invalid")

    input_hash = _hex_sha256(
        payload["input_content_sha256"],
        "input_content_sha256",
        allow_empty=True,
    )
    input_file_count = _integer(
        payload["input_file_count"], "input_file_count", minimum=0)
    input_size = _integer(
        payload["input_total_size_bytes"],
        "input_total_size_bytes",
        minimum=0,
    )
    if input_hash:
        if input_file_count < 1:
            raise ValueError("saved Stage 2 input fingerprint is incomplete")
    elif input_file_count != 0 or input_size != 0:
        raise ValueError("saved Stage 2 input fingerprint is incomplete")

    preliminary_elapsed = _finite_number(
        payload["preliminary_elapsed_seconds"],
        "preliminary_elapsed_seconds",
    )
    if preliminary_elapsed < 0.0:
        raise ValueError("saved Stage 2 elapsed time must be non-negative")
    analysis_start = _integer(
        payload["analysis_start"], "analysis_start", minimum=0)
    analysis_end = _integer(
        payload["analysis_end"], "analysis_end", minimum=0)
    if analysis_end < analysis_start:
        raise ValueError("analysis range is reversed")

    return Stage2NoRecommendationResult(
        source_path=_text(payload["source_path"], "source_path"),
        source_mode=_text(payload["source_mode"], "source_mode"),
        analysis_start=analysis_start,
        analysis_end=analysis_end,
        analysis_step=_integer(
            payload["analysis_step"], "analysis_step", minimum=1),
        frame_count=_integer(
            payload["frame_count"], "frame_count", minimum=2),
        roi_xywh=roi,
        comparison_step_size_px=_integer(
            payload["comparison_step_size_px"],
            "comparison_step_size_px",
            minimum=1,
        ),
        search_range_px=_integer(
            payload["search_range_px"], "search_range_px", minimum=1),
        candidates=candidates,
        plateau_selection=selection,
        preliminary_elapsed_seconds=preliminary_elapsed,
        input_content_sha256=input_hash,
        input_file_count=input_file_count,
        input_total_size_bytes=input_size,
    )


def load_stage2_comparison_result(
    text: str,
) -> Stage2SimpleOptimizationResult | Stage2NoRecommendationResult:
    """Load a full-sequence result or a comparison without a recommendation."""

    payload = _saved_stage2_json_payload(text)
    mapped = _mapping(payload, "saved Stage 2 result")
    schema = _text(mapped.get("schema"), "schema")
    if schema in {
        "shinari/simple-optimizer-stage2-result/1",
        "shinari/simple-optimizer-stage2-result/2",
    }:
        return _stage2_result_from_public_dict(mapped)
    if schema == "shinari/simple-optimizer-stage2-no-recommendation/1":
        return _stage2_no_recommendation_from_public_dict(mapped)
    raise ValueError("unsupported saved Stage 2 result schema")


def stage12_candidate_evidence(
    report: object,
) -> tuple[tuple[Stage2CandidateEvidence, ...], ValidPointPlateauSelection]:
    """Validate preliminary point counts and select a provisional subset."""

    if bool(getattr(report, "cancelled", False)):
        raise Stage2SimpleOptimizationCancelled(
            "preliminary subset comparison was cancelled")
    rows = []
    selection_rows = []
    for item in tuple(getattr(report, "subset_results", ()) or ()):
        subset = int(getattr(item, "subset_size"))
        valid = int(getattr(item, "valid_point_count"))
        expected = int(getattr(item, "total_point_count"))
        if expected <= 0 or not 0 <= valid <= expected:
            raise Stage2SimpleOptimizationError(
                f"invalid preliminary point counts for subset {subset}")
        ratio = float(valid / expected)
        saved_ratio = float(getattr(item, "valid_point_ratio"))
        if not math.isclose(ratio, saved_ratio, rel_tol=0.0, abs_tol=1.0e-12):
            raise Stage2SimpleOptimizationError(
                f"inconsistent preliminary valid ratio for subset {subset}")
        search_resolved = bool(getattr(item, "search_resolved", False))
        rows.append(Stage2CandidateEvidence(
            subset_size_px=subset,
            valid_point_count=valid,
            expected_point_count=expected,
            valid_point_ratio=ratio,
            search_resolved=search_resolved,
            search_resolution_reason=str(getattr(
                item, "search_resolution_reason", "unknown")),
        ))
        selection_rows.append(ValidPointCandidate(
            subset_size=subset,
            valid_point_ratio=ratio,
            search_resolved=search_resolved,
            valid_point_count=valid,
            expected_point_count=expected,
        ))
    if not rows:
        raise Stage2SimpleOptimizationError(
            "preliminary subset comparison produced no candidates")
    if len({row.subset_size_px for row in rows}) != len(rows):
        raise Stage2SimpleOptimizationError(
            "preliminary subset sizes are not unique")
    selection = _select_recommended_subset(selection_rows)
    return tuple(sorted(rows, key=lambda row: row.subset_size_px)), selection


def _select_recommended_subset(
    candidates: Sequence[ValidPointCandidate],
) -> ValidPointPlateauSelection:
    complete = select_complete_valid_point_candidate(candidates)
    if complete.selected_subset is not None:
        return complete
    return _select_provisional_subset(candidates)


def _select_provisional_subset(
    candidates: Sequence[ValidPointCandidate],
) -> ValidPointPlateauSelection:
    """Select the smallest subset meeting this software's comparison criteria.

    A candidate must pass the search-radius checks, have at least 99% valid
    points among all planned points, and have at least two larger candidates
    that passed the search-radius checks. Its valid-point ratio must be within
    0.5 percentage points of the best larger candidate, or exceed that ratio.
    These thresholds select a provisional subset for full-sequence checks.
    """

    return select_valid_point_plateau(
        candidates,
        minimum_valid_point_ratio=_MINIMUM_PROVISIONAL_VALID_POINT_RATIO,
        maximum_gap_to_best_larger_ratio=(
            _MAXIMUM_PROVISIONAL_GAP_TO_BEST_LARGER_RATIO),
        required_larger_resolved_comparators=(
            _REQUIRED_LARGER_RESOLVED_COMPARATORS),
    )


def build_stage2_no_recommendation_result(
    loader: object,
    roi_xywh: Optional[tuple[int, int, int, int]],
    preliminary_report: object,
    *,
    input_identity: Optional[object] = None,
) -> Stage2NoRecommendationResult:
    """Build a saved comparison when no subset meets the selection criteria."""

    candidates, selection = stage12_candidate_evidence(preliminary_report)
    if selection.selected_subset is not None:
        raise Stage2SimpleOptimizationError(
            "preliminary comparison already contains a subset recommendation")

    frame_count = int(loader.total_frames())
    if frame_count < 2:
        raise Stage2SimpleOptimizationError(
            "representative comparison needs at least two frames")
    comparison_step = int(
        getattr(preliminary_report, "comparison_step_size", 0))
    search_range = int(getattr(preliminary_report, "search_range", 0))
    if comparison_step < 1 or search_range < 1:
        raise Stage2SimpleOptimizationError(
            "preliminary report does not contain a usable step/search range")

    if roi_xywh is None:
        roi = None
    else:
        if len(roi_xywh) != 4:
            raise Stage2SimpleOptimizationError(
                "roi_xywh must contain x, y, width and height")
        roi = tuple(int(value) for value in roi_xywh)
        if roi[0] < 0 or roi[1] < 0 or roi[2] <= 0 or roi[3] <= 0:
            raise Stage2SimpleOptimizationError("roi_xywh is invalid")

    timings = getattr(preliminary_report, "timings", None)
    elapsed = float(getattr(timings, "total_seconds", 0.0) or 0.0)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise Stage2SimpleOptimizationError(
            "preliminary comparison elapsed time is invalid")

    if input_identity is not None:
        from .simple_optimizer_resume import Stage2InputIdentity
        if not isinstance(input_identity, Stage2InputIdentity):
            raise Stage2SimpleOptimizationError(
                "input_identity has an unexpected type")
        input_identity.verify_matches_loader(loader)
        source_path = input_identity.source_path
        source_mode = input_identity.source_mode
        start = input_identity.analysis_start
        end = input_identity.analysis_end
        step = input_identity.analysis_step
        input_hash = input_identity.content_sha256
        input_file_count = len(input_identity.files)
        input_size = input_identity.total_size_bytes
    else:
        source_path = str(getattr(loader, "source_path", "") or "")
        source_mode = str(getattr(loader, "mode", "unknown") or "unknown")
        start = int(getattr(loader, "start", 0))
        step = max(1, int(getattr(loader, "step", 1)))
        raw_end = getattr(loader, "end", None)
        end = int(raw_end) if raw_end is not None else start + frame_count * step
        input_hash = ""
        input_file_count = 0
        input_size = 0

    return Stage2NoRecommendationResult(
        source_path=source_path,
        source_mode=source_mode,
        analysis_start=start,
        analysis_end=end,
        analysis_step=step,
        frame_count=frame_count,
        roi_xywh=roi,
        comparison_step_size_px=comparison_step,
        search_range_px=search_range,
        candidates=candidates,
        plateau_selection=selection,
        preliminary_elapsed_seconds=elapsed,
        input_content_sha256=input_hash,
        input_file_count=input_file_count,
        input_total_size_bytes=input_size,
    )


def _pair_state(pair: PairSurveyEvidence) -> str:
    value = str(getattr(pair, "evidence_state", ""))
    if value in {
        "qc_invalid", "neutral", "active_classified", "active_ambiguous",
    }:
        return value
    return "active_classified" if pair.classification != "unknown" else "qc_invalid"


def _max_consecutive(values: Sequence[bool]) -> int:
    longest = current = 0
    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _finite_quantiles(values: Sequence[float]) -> dict[str, Optional[float]]:
    """Summarize finite values; use None for quantiles when none are available."""

    array = np.asarray([float(value) for value in values], dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"finite_count": 0, "median": None, "p95": None, "maximum": None}
    return {
        "finite_count": int(array.size),
        "median": float(np.percentile(array, 50.0)),
        "p95": float(np.percentile(array, 95.0)),
        "maximum": float(np.max(array)),
    }


def _classification_config(
    subset_size: int,
    search_range: int,
    worker_threads: int,
) -> CoarseSurveyConfig:
    return CoarseSurveyConfig(
        tile_size=int(subset_size),
        search_radius=int(search_range),
        subpixel_method="gaussian",
        max_workers=int(worker_threads),
        max_pair_samples=0,
        min_zncc=0.60,
        rigid_null_calibration=False,
    )


def _summarize_mode(
    mode: str,
    pairs: Sequence[PairSurveyEvidence],
    *,
    expected_pair_count: int,
    point_count: int,
    valid_point_count: int,
    config: CoarseSurveyConfig,
) -> Stage2ModeSummary:
    evidence = tuple(pairs)
    if len(evidence) != int(expected_pair_count):
        raise Stage2SimpleOptimizationError(
            f"{mode} evidence does not cover every target frame")
    if point_count < 0 or not 0 <= valid_point_count <= point_count:
        raise Stage2SimpleOptimizationError(f"{mode} point counts are invalid")
    label, reason, vote = classify_survey(evidence, config)
    states = tuple(_pair_state(pair) for pair in evidence)
    resolved = tuple(state in _RESOLVED_STATES for state in states)
    classifications = {
        item: sum(pair.classification == item for pair in evidence)
        for item in ("global_rigid", "uniaxial", "local", "mixed", "unknown")
    }
    state_counts = {
        item: sum(state == item for state in states)
        for item in ("neutral", "active_classified", "active_ambiguous", "qc_invalid")
    }
    gradients = [
        pair.affine_components[index]
        for pair in evidence
        if len(pair.affine_components) >= 7
        for index in range(4)
    ]
    principal = [
        abs(pair.affine_components[index])
        for pair in evidence
        if len(pair.affine_components) >= 7
        for index in (4, 5)
    ]
    denominator = max(1, len(evidence))
    return Stage2ModeSummary(
        mode=str(mode),
        classification=str(label),
        classification_reason=str(reason),
        winning_vote_fraction=float(vote),
        pair_count=len(evidence),
        point_count=int(point_count),
        valid_point_count=int(valid_point_count),
        valid_point_fraction=float(valid_point_count / max(1, point_count)),
        resolved_pair_count=int(sum(resolved)),
        resolved_pair_fraction=float(sum(resolved) / denominator),
        maximum_consecutive_unresolved_pairs=_max_consecutive(
            tuple(not value for value in resolved)),
        state_counts=state_counts,
        classification_counts=classifications,
        motion_median_px=_finite_quantiles(tuple(
            pair.motion_median_px for pair in evidence)),
        motion_p95_px=_finite_quantiles(tuple(
            pair.motion_p95_px for pair in evidence)),
        absolute_affine_gradient=_finite_quantiles(tuple(
            abs(value) for value in gradients)),
        absolute_principal_strain=_finite_quantiles(tuple(principal)),
        local_residual_support_fraction=_finite_quantiles(tuple(
            pair.residual_support_fraction for pair in evidence)),
    )


def _reference_mode_interpretation(fixed: str, adjacent: str) -> str:
    if fixed == "unknown" and adjacent == "unknown":
        return "unresolved"
    if fixed == "unknown" or adjacent == "unknown":
        return "partially_resolved_reference_modes"
    return "reference_dependent" if fixed != adjacent else "reference_consistent"


@dataclass(frozen=True)
class _PairSettings:
    """Settings shared by every target frame of a full-image check."""

    params: DICParameters
    roi_xywh: Optional[tuple[int, int, int, int]]
    search_range: int
    survey_cfg: CoarseSurveyConfig


def _compare_target(
    settings: _PairSettings,
    fixed_engine: DICEngine,
    adjacent_engine: DICEngine,
    previous: np.ndarray,
    current: np.ndarray,
    target_index: int,
) -> Stage2CheckpointRecord:
    """Compare one target with the first frame and with its predecessor."""

    adjacent_engine.set_reference_image(previous, roi=settings.roi_xywh)
    fixed_result = fixed_engine.process_frame(current)
    adjacent_result = adjacent_engine.process_frame(current)
    fixed_pair = dic_result_to_pair_evidence(
        fixed_result,
        reference_index=0,
        target_index=target_index,
        search_range=settings.search_range,
        minimum_correlation=0.60,
        classification_config=settings.survey_cfg,
    )
    adjacent_pair = dic_result_to_pair_evidence(
        adjacent_result,
        reference_index=target_index - 1,
        target_index=target_index,
        search_range=settings.search_range,
        minimum_correlation=0.60,
        classification_config=settings.survey_cfg,
    )
    return Stage2CheckpointRecord(
        target_index=target_index,
        fixed_pair=replace(fixed_pair, tiles=()),
        adjacent_pair=replace(adjacent_pair, tiles=()),
        fixed_point_count=len(fixed_pair.tiles),
        fixed_valid_point_count=sum(
            bool(tile.valid) for tile in fixed_pair.tiles),
        adjacent_point_count=len(adjacent_pair.tiles),
        adjacent_valid_point_count=sum(
            bool(tile.valid) for tile in adjacent_pair.tiles),
    )


def _full_recording_worker_init(
    cancel_event: object,
    spec: LoaderReopenSpec,
    settings: _PairSettings,
) -> None:
    """Open the input and the two engines of one worker process."""

    _WORKER["native_thread_limit"] = limit_native_threads()
    params = replace(settings.params, n_workers=1, use_gpu=False)
    loader = optimizer_parallel.open_reopen_spec(spec)
    source = OptimizerFrameSource(loader, settings.roi_xywh)
    reference = source.engine_frame(0)
    if reference is None:
        raise Stage2SimpleOptimizationError("could not read the first frame")
    fixed_engine = DICEngine(params)
    adjacent_engine = DICEngine(params)
    fixed_engine.set_reference_image(reference, roi=settings.roi_xywh)
    _WORKER.update(
        cancel_event=cancel_event,
        loader=loader,
        source=source,
        fixed_engine=fixed_engine,
        adjacent_engine=adjacent_engine,
        settings=settings,
    )


def _full_recording_worker_task(
    first_target: int,
    stop_target: int,
) -> list[Stage2CheckpointRecord]:
    """Return the records of consecutive targets, stopping at the first failure.

    A short list tells the parent to repeat the next target on the thread
    route, where a real failure raises its ordinary error.
    """

    records: list[Stage2CheckpointRecord] = []
    try:
        source = _WORKER["source"]
        previous = source.engine_frame(first_target - 1)
        for target_index in range(first_target, stop_target):
            if _WORKER["cancel_event"].is_set():
                break
            current = source.engine_frame(target_index)
            if previous is None or current is None:
                break
            records.append(_compare_target(
                _WORKER["settings"],
                _WORKER["fixed_engine"],
                _WORKER["adjacent_engine"],
                previous,
                current,
                target_index,
            ))
            previous = current
    except Exception:
        logger.warning(
            "Full-image check worker stopped after %d of %d frames",
            len(records), stop_target - first_target, exc_info=True)
    return records


@dataclass(frozen=True)
class _ProcessRoute:
    """How worker processes run one full-image check."""

    spec: LoaderReopenSpec
    plan: OptimizerProcessPlan
    task_frames: int


def _full_recording_process_plan(
    loader: object,
    reference: object,
    settings: _PairSettings,
    pair_count: int,
    workers: int,
) -> Optional[_ProcessRoute]:
    """Return how to run ``pair_count`` targets in processes, or None for threads."""

    if workers < 2:
        return None
    spec = optimizer_parallel.loader_reopen_spec(loader)
    if spec is None:
        return None
    frame = np.asarray(reference)
    points = optimizer_parallel.grid_point_count(
        frame.shape, settings.roi_xywh,
        settings.params.subset_size, settings.params.step_size)
    matches = 2 * int(pair_count) * points
    # Two tasks per worker balance the load of a short sequence, while a
    # worker reads one extra frame per task, so tasks stay at several frames.
    task_frames = max(_PROCESS_TASK_MIN_FRAMES, min(
        _PROCESS_TASK_MAX_FRAMES, int(pair_count) // (2 * int(workers))))
    plan = optimizer_parallel.plan_optimizer_processes(
        workers,
        worker_bytes=optimizer_parallel.optimizer_worker_bytes(frame, points),
        task_count=-(-int(pair_count) // task_frames),
    )
    if matches < plan.min_matches(
            optimizer_parallel.FULL_RECORDING_PROCESS_MIN_MATCHES):
        return None
    logger.info(
        "Full-image check: %d workers (reason=%s, %d matches, "
        "available %d bytes)",
        plan.workers, plan.reason, matches, plan.available_bytes)
    return None if plan.workers < 2 else _ProcessRoute(spec, plan, task_frames)


def _process_records(
    route: _ProcessRoute,
    settings: _PairSettings,
    start_target: int,
    stop_target: int,
    cancel_cb: Optional[CancelCallback],
) -> Iterator[Stage2CheckpointRecord]:
    """Yield records in target order from worker processes.

    The generator ends early if the pool fails or a worker stops; the caller
    continues on the thread route after the last record it received.
    """

    def cancelled() -> bool:
        return cancel_cb is not None and bool(cancel_cb())

    tasks = deque(
        (first, min(first + route.task_frames, stop_target))
        for first in range(start_target, stop_target, route.task_frames)
    )
    pool: Optional[OptimizerProcessPool] = None
    completed = False
    try:
        pool = OptimizerProcessPool(
            route.plan.workers, _full_recording_worker_init,
            (route.spec, settings))
        window: Deque[tuple[Any, int, int]] = deque()
        while tasks or window:
            while tasks and len(window) < route.plan.workers + 2:
                first, stop = tasks.popleft()
                window.append((
                    pool.submit(_full_recording_worker_task, first, stop),
                    first,
                    stop,
                ))
            future, first, stop = window.popleft()
            records = pool.result(future, cancel_cb)
            for record in records:
                if cancelled():
                    raise OptimizerPoolCancelled("cancelled between records")
                yield record
            if len(records) < stop - first:
                return
        completed = True
    except OptimizerPoolFailure:
        logger.warning(
            "Full-image check processes failed; continuing on threads",
            exc_info=True)
    except OptimizerPoolCancelled as exc:
        raise Stage2SimpleOptimizationCancelled(
            "full-recording analysis was cancelled") from exc
    finally:
        if pool is not None:
            pool.close(abort=not completed)


def _thread_records(
    settings: _PairSettings,
    frame_source: OptimizerFrameSource,
    reference: np.ndarray,
    previous: np.ndarray,
    start_target: int,
    stop_target: int,
    cancel_cb: Optional[CancelCallback],
) -> Iterator[Stage2CheckpointRecord]:
    """Yield records from two engines in this process, one target at a time."""

    if start_target >= stop_target:
        return
    fixed_engine = None
    adjacent_engine = None
    try:
        fixed_engine = DICEngine(settings.params)
        adjacent_engine = DICEngine(settings.params)
        fixed_engine.set_reference_image(reference, roi=settings.roi_xywh)
        for target_index in range(start_target, stop_target):
            if cancel_cb is not None and bool(cancel_cb()):
                raise Stage2SimpleOptimizationCancelled(
                    "full-recording analysis was cancelled")
            current = frame_source.engine_frame(target_index)
            if current is None:
                raise Stage2SimpleOptimizationError(
                    f"could not read frame {target_index}")
            yield _compare_target(
                settings, fixed_engine, adjacent_engine,
                previous, current, target_index)
            previous = current
    finally:
        if fixed_engine is not None:
            fixed_engine.close()
        if adjacent_engine is not None:
            adjacent_engine.close()


def _full_recording_records(
    settings: _PairSettings,
    frame_source: OptimizerFrameSource,
    loader: object,
    reference: np.ndarray,
    previous: np.ndarray,
    start_target: int,
    stop_target: int,
    workers: int,
    cancel_cb: Optional[CancelCallback],
) -> Iterator[Stage2CheckpointRecord]:
    """Yield one record per target, in order, on either route.

    Worker processes run the long sequences they can reopen. Whatever they do
    not finish continues here in the calling process, so both routes supply
    one record sequence to the checkpoint and progress code.
    """

    next_target = start_target
    route = (
        _full_recording_process_plan(
            loader, reference, settings, stop_target - start_target, workers)
        if start_target < stop_target else None)
    if route is not None:
        with closing(_process_records(
                route, settings, start_target, stop_target, cancel_cb,
        )) as process_records:
            for record in process_records:
                next_target = record.target_index + 1
                yield record
        if next_target >= stop_target:
            return
        if next_target > start_target:
            previous = frame_source.engine_frame(next_target - 1)
            if previous is None:
                raise Stage2SimpleOptimizationError(
                    f"could not read frame {next_target - 1}")
    yield from _thread_records(
        settings, frame_source, reference, previous,
        next_target, stop_target, cancel_cb)


def run_stage2_full_recording(
    loader: object,
    roi_xywh: Optional[tuple[int, int, int, int]],
    preliminary_report: object,
    *,
    base_params: Optional[DICParameters] = None,
    worker_threads: int = 8,
    progress_cb: Optional[ProgressCallback] = None,
    phase_cb: Optional[PhaseCallback] = None,
    cancel_cb: Optional[CancelCallback] = None,
    checkpoint_root: Optional[Path] = None,
    checkpoint_chunk_size: int = 64,
    input_identity: Optional[object] = None,
) -> Stage2SimpleOptimizationResult:
    """Compare later selected frames with the first and preceding selected frames.

    The caller retains ownership of ``loader``, which supplies ``total_frames()``,
    ``get_frame(index)`` and the ``ImageLoader`` source/range attributes.
    ``roi_xywh`` is (x, y, width, height) in pixels, or None for the full image.
    Results retain pair summaries instead of displacement arrays. Progress
    callbacks receive completed and total target-frame counts.
    ``phase_cb(phase, detail)`` receives ``input_fingerprint`` (only when
    ``checkpoint_root`` is supplied without ``input_identity``),
    ``checkpoint_resume`` (when saved chunks are reused), ``full_recording``
    and ``checkpoint_saved``. For the two checkpoint phases, ``detail`` is
    ``pairs=<int>;chunks=<int>``; the other details are descriptive text.
    Cancellation raises ``Stage2SimpleOptimizationCancelled``; completed
    checkpoint chunks remain available for resuming when ``checkpoint_root``
    is supplied.
    """

    candidates, selection = stage12_candidate_evidence(preliminary_report)
    if selection.selected_subset is None:
        raise Stage2SimpleOptimizationError(
            "full-recording analysis requires a qualified subset recommendation")
    selected = int(selection.selected_subset)
    frame_count = int(loader.total_frames())
    if frame_count < 2:
        raise Stage2SimpleOptimizationError(
            "full-recording analysis needs at least two frames")
    step_size = int(getattr(preliminary_report, "comparison_step_size", 0))
    search_range = int(getattr(preliminary_report, "search_range", 0))
    if step_size < 1 or search_range < 1:
        raise Stage2SimpleOptimizationError(
            "preliminary report does not contain a usable step/search range")

    workers = max(1, min(8, int(worker_threads)))
    base = base_params or DICParameters(n_workers=workers)
    base = dataclasses.replace(base, n_workers=workers)
    frame_source = OptimizerFrameSource(loader, roi_xywh)
    base = frame_source.engine_params(base)
    params = stage12_baseline_params(
        base,
        subset_size=selected,
        step_size=step_size,
        search_range=search_range,
    )
    survey_cfg = _classification_config(selected, search_range, workers)
    expected = frame_count - 1
    resume_store = None
    active_input_identity = None
    contract_sha256 = ""
    checkpoint_hashes: list[str] = []
    loaded_elapsed = 0.0
    fixed_pairs: list[PairSurveyEvidence] = []
    adjacent_pairs: list[PairSurveyEvidence] = []
    fixed_points = fixed_valid = 0
    adjacent_points = adjacent_valid = 0
    if checkpoint_root is not None:
        from .simple_optimizer_resume import (
            STAGE2_CALCULATION_CONTRACT_VERSION,
            Stage2InputIdentity,
            Stage2ResumeCancelled,
            Stage2ResumeStore,
            fingerprint_stage2_input,
        )
        if input_identity is None:
            try:
                active_input_identity = fingerprint_stage2_input(
                    loader, phase_cb=phase_cb, cancel_cb=cancel_cb)
            except Stage2ResumeCancelled as exc:
                raise Stage2SimpleOptimizationCancelled(str(exc)) from exc
        else:
            if not isinstance(input_identity, Stage2InputIdentity):
                raise Stage2SimpleOptimizationError(
                    "input_identity has an unexpected type")
            active_input_identity = input_identity
            active_input_identity.verify_matches_loader(loader)
        calculation_contract = {
            "calculation_contract_version": (
                STAGE2_CALCULATION_CONTRACT_VERSION),
            "input": active_input_identity.content_payload(),
            "roi_xywh": (
                None if roi_xywh is None else [int(value) for value in roi_xywh]),
            "preliminary_candidates": _json_ready(candidates),
            "plateau_selection": _json_ready(selection),
            "dic_parameters": _json_ready(params),
            "classification_config": _json_ready(survey_cfg),
            "minimum_correlation": 0.60,
            "checkpoint_chunk_size": int(checkpoint_chunk_size),
        }
        resume_store = Stage2ResumeStore(
            Path(checkpoint_root),
            active_input_identity,
            calculation_contract,
            chunk_size=int(checkpoint_chunk_size),
        )
        loaded = resume_store.load(expected_pair_count=expected)
        loaded_elapsed = loaded.elapsed_seconds
        checkpoint_hashes.extend(loaded.chunk_sha256)
        for record in loaded.records:
            fixed_pairs.append(record.fixed_pair)
            adjacent_pairs.append(record.adjacent_pair)
            fixed_points += record.fixed_point_count
            fixed_valid += record.fixed_valid_point_count
            adjacent_points += record.adjacent_point_count
            adjacent_valid += record.adjacent_valid_point_count
        contract_sha256 = resume_store.contract_sha256
        if loaded.records:
            if phase_cb is not None:
                phase_cb(
                    "checkpoint_resume",
                    f"pairs={len(loaded.records)};chunks={len(loaded.chunk_sha256)}",
                )
            if progress_cb is not None:
                progress_cb(len(loaded.records), expected)

    start_target = len(fixed_pairs) + 1
    reference = frame_source.engine_frame(0)
    if reference is None:
        raise Stage2SimpleOptimizationError("could not read the first frame")
    previous = reference
    if start_target > 1 and start_target <= expected:
        previous = frame_source.engine_frame(start_target - 1)
        if previous is None:
            raise Stage2SimpleOptimizationError(
                f"could not read frame {start_target - 1}")

    current_chunk_records = []
    chunk_started = time.perf_counter()
    new_elapsed = 0.0
    if phase_cb is not None:
        phase_cb("full_recording", "fixed and adjacent full-recording analysis")
    records = _full_recording_records(
        _PairSettings(params, roi_xywh, search_range, survey_cfg),
        frame_source,
        loader,
        reference,
        previous,
        start_target,
        frame_count,
        1 if base_params is not None and base_params.n_workers == 1 else workers,
        cancel_cb,
    )
    try:
        for record in records:
            target_index = record.target_index
            fixed_points += record.fixed_point_count
            fixed_valid += record.fixed_valid_point_count
            adjacent_points += record.adjacent_point_count
            adjacent_valid += record.adjacent_valid_point_count
            fixed_pairs.append(record.fixed_pair)
            adjacent_pairs.append(record.adjacent_pair)
            if resume_store is not None:
                current_chunk_records.append(record)
            chunk_complete = bool(
                resume_store is not None
                and (
                    len(current_chunk_records) == int(checkpoint_chunk_size)
                    or target_index == expected
                )
            )
            if chunk_complete:
                if cancel_cb is not None and bool(cancel_cb()):
                    raise Stage2SimpleOptimizationCancelled(
                        "full-recording analysis was cancelled")
                # Recheck the range, sizes and modification times before saving
                # this checkpoint chunk. Listing every selected file takes far
                # longer, so that runs only at the start and before completion.
                if active_input_identity is not None:
                    active_input_identity.verify_range_matches_loader(loader)
                    active_input_identity.verify_metadata_unchanged()
                chunk_elapsed = float(time.perf_counter() - chunk_started)
                published_chunk = resume_store.publish_chunk(
                    current_chunk_records,
                    elapsed_seconds=chunk_elapsed,
                    expected_pair_count=expected,
                )
                checkpoint_hashes.append(published_chunk.self_sha256)
                # Reuse the stored chunk duration if another process saved
                # matching records first, keeping elapsed time tied to that chunk.
                new_elapsed += published_chunk.elapsed_seconds
                current_chunk_records = []
                chunk_started = time.perf_counter()
                if phase_cb is not None:
                    phase_cb(
                        "checkpoint_saved",
                        f"pairs={target_index};chunks={len(checkpoint_hashes)}",
                    )
            if progress_cb is not None:
                progress_cb(target_index, frame_count - 1)
    finally:
        records.close()
    # Check for cancellation after the last callback or a checkpoint reload.
    # Completed chunks remain available for a later run.
    if cancel_cb is not None and bool(cancel_cb()):
        raise Stage2SimpleOptimizationCancelled(
            "full-recording analysis was cancelled")
    elapsed = float(loaded_elapsed + new_elapsed)
    if resume_store is None:
        elapsed = float(time.perf_counter() - chunk_started)
    elif active_input_identity is not None:
        active_input_identity.verify_matches_loader(loader)

    fixed_summary = _summarize_mode(
        "fixed", fixed_pairs,
        expected_pair_count=expected,
        point_count=fixed_points,
        valid_point_count=fixed_valid,
        config=survey_cfg,
    )
    adjacent_summary = _summarize_mode(
        "adjacent", adjacent_pairs,
        expected_pair_count=expected,
        point_count=adjacent_points,
        valid_point_count=adjacent_valid,
        config=survey_cfg,
    )
    fixed_states = tuple(_pair_state(pair) for pair in fixed_pairs)
    adjacent_states = tuple(_pair_state(pair) for pair in adjacent_pairs)
    union = tuple(
        left in _RESOLVED_STATES or right in _RESOLVED_STATES
        for left, right in zip(fixed_states, adjacent_states)
    )
    technical_complete = bool(
        len(fixed_pairs) == expected and len(adjacent_pairs) == expected)
    union_fraction = float(sum(union) / max(1, len(union)))
    scientific_usable = bool(
        adjacent_summary.resolved_pair_fraction >= 0.95
        and union_fraction >= 0.95
        and adjacent_summary.classification != "unknown"
    )
    observed = tuple(sorted({
        pair.classification
        for pair in (*fixed_pairs, *adjacent_pairs)
        if _pair_state(pair) == "active_classified"
    }))
    if active_input_identity is not None:
        # Report the input selection recorded in the calculation contract.
        source_path = active_input_identity.source_path
        source_mode = active_input_identity.source_mode
        start = active_input_identity.analysis_start
        end = active_input_identity.analysis_end
        step = active_input_identity.analysis_step
    else:
        source_path = str(getattr(loader, "source_path", "") or "")
        source_mode = str(getattr(loader, "mode", "unknown") or "unknown")
        start = int(getattr(loader, "start", 0))
        step = max(1, int(getattr(loader, "step", 1)))
        raw_end = getattr(loader, "end", None)
        end = int(raw_end) if raw_end is not None else start + frame_count * step
    timings = getattr(preliminary_report, "timings", None)
    preliminary_elapsed = float(
        getattr(timings, "total_seconds", 0.0) or 0.0)
    # Check again for cancellation received while aggregating the summaries.
    if cancel_cb is not None and bool(cancel_cb()):
        raise Stage2SimpleOptimizationCancelled(
            "full-recording analysis was cancelled")
    if resume_store is not None:
        # Recheck input selection and file metadata before recording completion.
        if active_input_identity is not None:
            active_input_identity.verify_matches_loader(loader)
        resume_store.publish_completion(checkpoint_hashes, expected)
    return Stage2SimpleOptimizationResult(
        source_path=source_path,
        source_mode=source_mode,
        analysis_start=start,
        analysis_end=end,
        analysis_step=step,
        frame_count=frame_count,
        roi_xywh=(None if roi_xywh is None else tuple(int(v) for v in roi_xywh)),
        selected_subset_size_px=selected,
        comparison_step_size_px=step_size,
        search_range_px=search_range,
        candidates=candidates,
        plateau_selection=selection,
        fixed_reference=fixed_summary,
        adjacent_reference=adjacent_summary,
        union_resolved_pair_count=int(sum(union)),
        union_resolved_pair_fraction=union_fraction,
        maximum_consecutive_both_unresolved_pairs=_max_consecutive(
            tuple(not value for value in union)),
        observed_active_deformation_classes=observed,
        reference_mode_interpretation=_reference_mode_interpretation(
            fixed_summary.classification,
            adjacent_summary.classification,
        ),
        technical_complete=technical_complete,
        scientific_usable_for_stage3_design=scientific_usable,
        step2_passed=bool(technical_complete and scientific_usable),
        preliminary_elapsed_seconds=preliminary_elapsed,
        full_recording_elapsed_seconds=elapsed,
        calculation_contract_version="stage2-full-recording/4",
        input_content_sha256=(
            "" if active_input_identity is None
            else active_input_identity.content_sha256),
        input_file_count=(
            0 if active_input_identity is None
            else len(active_input_identity.files)),
        input_total_size_bytes=(
            0 if active_input_identity is None
            else active_input_identity.total_size_bytes),
        run_contract_sha256=contract_sha256,
        checkpoint_chunk_size=(
            0 if resume_store is None else int(checkpoint_chunk_size)),
        checkpoint_chunk_count=len(checkpoint_hashes),
        checkpoint_chunk_sha256=tuple(checkpoint_hashes),
        checkpoint_run_path=(
            "" if resume_store is None else str(resume_store.run_dir)),
    )


__all__ = [
    "Stage2CandidateEvidence",
    "Stage2ModeSummary",
    "Stage2NoRecommendationResult",
    "Stage2SimpleOptimizationCancelled",
    "Stage2SimpleOptimizationError",
    "Stage2SimpleOptimizationResult",
    "build_stage2_no_recommendation_result",
    "load_stage2_comparison_result",
    "run_stage2_full_recording",
    "stage12_candidate_evidence",
]
