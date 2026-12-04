#!/usr/bin/env python3
"""Recalculate descriptive metrics from iDICs Challenge 2 participant CSV files.

The source CSV files are read-only inputs kept below ``work/``. The report
records source fingerprints, parser coverage, failures, and derived scalars;
it does not include the submitted centerline arrays or SHINARI measurements.

MEI (metrological efficiency indicator) combines noise with L10, the spatial
period at the first upward crossing of 90% amplitude recovery.
This implementation uses recorded
CSV normalization rules and averages the three lowest valid MEI values per
code. These summaries are descriptive comparisons, not an official ranking.
The dataset and assessment method are described by Reu et al. (2022),
https://doi.org/10.1007/s11340-021-00806-6; the MEI was proposed by Grediac
and Sur (2014), https://doi.org/10.1111/str.12070.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
from numpy.polynomial import Polynomial


REPORT_SCHEMA = "shinari/idics-challenge-2-participant-mei/1"
POLYNOMIAL_DEGREE = 12
PERIOD_MIN_PX = 10.0
PERIOD_MAX_PX = 300.0
PERIOD_DENOMINATOR_PX = 4000.0
CROSSING_GRID_SIZE = 200_001
MIN_FINITE_SAMPLES = 1000


@dataclass(frozen=True)
class MeasureSpec:
    key: str
    official_folder: str
    paper_star: str
    true_amplitude: float
    noise_exponent: int
    noise_unit: str
    mei_unit: str


MEASURE_SPECS = {
    "displacement": MeasureSpec(
        key="displacement",
        official_folder="DisplacementResults_Star6",
        paper_star="Star5",
        true_amplitude=0.5,
        noise_exponent=1,
        noise_unit="px",
        mei_unit="px^2",
    ),
    "strain": MeasureSpec(
        key="strain",
        official_folder="StrainResults_Star5",
        paper_star="Star6",
        true_amplitude=0.05,
        noise_exponent=2,
        noise_unit="strain",
        mei_unit="strain^2*px",
    ),
}

CODE_IDS = tuple(
    [f"Global.{letter}" for letter in "ABCDEFG"]
    + [f"Local.Affine.{letter}" for letter in "ABCDEFGH"]
    + [f"Local.Quad.{letter}" for letter in "ABCD"]
    + [f"Misc.{letter}" for letter in "ABCDEF"]
)

ACTIVE_NAME_OVERRIDES = {
    ("displacement", "Misc.C"): "Misc.C_New.csv",
    ("strain", "Misc.C"): "Misc.CNew.csv",
    ("strain", "Local.Affine.C"): "Local.Affine.C_None.csv",
}

SUPERSEDED_NAME_OVERRIDES = {
    ("displacement", "Misc.C"): "Misc.C.csv",
    ("strain", "Misc.C"): "Misc.C.csv",
}

# ``Local.B`` is an extra official-Drive alias, not a 26th paper code.  Its
# displacement values are numerically identical to ``Local.Affine.C`` and the
# strain-side alias is the second empty ``*_None.csv`` placeholder.
DUPLICATE_ALIAS_NAMES = {
    "displacement": ("Local.Affine.C", "Local.B.csv"),
    "strain": ("Local.Affine.C", "Local.B_None.csv"),
}

DECLARED_MISSING_TOKENS = {
    "",
    "nan",
    "+nan",
    "-nan",
    "na",
    "n/a",
    "#n/a",
    "none",
}


class ParticipantCsvError(ValueError):
    """Raised when a CSV fails the supported layout or numeric-data rules."""


@dataclass(frozen=True)
class SourceSpec:
    measure: str
    code_id: str
    relative_path: str
    disposition: Literal["active", "superseded", "duplicate_alias"]


@dataclass
class ParsedTable:
    x_one_based: np.ndarray
    values: dict[int, np.ndarray]
    invalid_tokens: dict[int, int]
    pairs: list[tuple[int, int, str]]
    encoding: str
    csv_rows: int
    csv_columns: int
    data_rows: int
    analyzed_rows: int
    pixel_header_row_one_based: int
    warnings: list[dict[str, Any]]


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sources() -> tuple[SourceSpec, ...]:
    sources: list[SourceSpec] = []
    for measure, measure_spec in MEASURE_SPECS.items():
        for code_id in CODE_IDS:
            filename = ACTIVE_NAME_OVERRIDES.get((measure, code_id), f"{code_id}.csv")
            relative_path = f"{measure_spec.official_folder}/{filename}"
            sources.append(SourceSpec(measure, code_id, relative_path, "active"))
            superseded = SUPERSEDED_NAME_OVERRIDES.get((measure, code_id))
            if superseded is not None:
                sources.append(
                    SourceSpec(
                        measure,
                        code_id,
                        f"{measure_spec.official_folder}/{superseded}",
                        "superseded",
                    )
                )
        alias_code, alias_name = DUPLICATE_ALIAS_NAMES[measure]
        sources.append(
            SourceSpec(
                measure,
                alias_code,
                f"{measure_spec.official_folder}/{alias_name}",
                "duplicate_alias",
            )
        )
    return tuple(sources)


def paper_period(x_one_based: np.ndarray | Iterable[float]) -> np.ndarray:
    """Return the long-star period for the paper's one-based x coordinate."""

    x = np.asarray(x_one_based, dtype=float)
    return PERIOD_MIN_PX + (
        (PERIOD_MAX_PX - PERIOD_MIN_PX) / PERIOD_DENOMINATOR_PX
    ) * (x - 1.0)


def _decode_csv(payload: bytes) -> tuple[str, str]:
    try:
        return payload.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        try:
            return payload.decode("cp1252"), "cp1252"
        except UnicodeDecodeError as exc:
            raise ParticipantCsvError("CSV is neither UTF-8 nor Windows-1252") from exc


def _parse_numeric_token(token: str) -> tuple[float, bool]:
    stripped = token.strip()
    if stripped.casefold() in DECLARED_MISSING_TOKENS:
        return float("nan"), False
    try:
        value = float(stripped)
    except ValueError:
        return float("nan"), True
    if not math.isfinite(value):
        return float("nan"), True
    return value, False


def _kind_from_text(text: str) -> Literal["noise", "signal"] | None:
    normalized = re.sub(r"\s+", " ", text.strip().casefold())
    if "noise" in normalized:
        return "noise"
    signal_markers = ("deform", "displ", "strain", "-def", "_def")
    if any(marker in normalized for marker in signal_markers):
        return "signal"
    return None


def _clean_setting_text(text: str) -> str:
    cleaned = text.strip()
    substitutions = (
        r"(?i)v[-_ ]*noise",
        r"(?i)noise",
        r"(?i)v[-_ ]*deformed",
        r"(?i)deformed",
        r"(?i)v[-_ ]*strain",
        r"(?i)displ(?:acement)?[-_ ]*y?",
        r"(?i)v[-_ ]*disp",
        r"(?i)strain[-_ ]*y?",
        r"(?i)[-_ ]*def\b",
        r"(?i)epsyy",
        r"(?i)eyy",
        r"(?i)e22",
    )
    for pattern in substitutions:
        cleaned = re.sub(pattern, "", cleaned)
    cleaned = re.sub(r"[_|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_/|.,")
    return cleaned


def _parameter_row(label: str) -> bool:
    normalized = re.sub(r"\s+", " ", label.strip().casefold())
    return bool(
        normalized == "step"
        or normalized == "ss"
        or normalized.startswith("ss=")
        or "subset" in normalized
        or "strain window" in normalized
        or "mean element size" in normalized
        or normalized == "element"
    )


def _column_descriptor(rows: list[list[str]], pixel_row: int, column: int) -> str:
    tokens: list[str] = []
    start = max(0, pixel_row - 5)
    for row_index in range(start, pixel_row + 1):
        label = rows[row_index][0].strip()
        value = rows[row_index][column].strip()
        if not value:
            continue
        if row_index != pixel_row and not _parameter_row(label):
            continue
        cleaned = _clean_setting_text(value)
        if not cleaned:
            continue
        token = f"{label}={cleaned}" if label and label.casefold() != "pixel" else cleaned
        if token not in tokens:
            tokens.append(token)
    return " | ".join(tokens)


def _header_signature(rows: list[list[str]], pixel_row: int, column: int) -> str:
    descriptor = _column_descriptor(rows, pixel_row, column)
    return re.sub(r"[^a-z0-9.]+", "", descriptor.casefold())


def _infer_column_kinds(
    rows: list[list[str]], pixel_row: int, columns: list[int]
) -> dict[int, Literal["noise", "signal"]]:
    observed: dict[int, Literal["noise", "signal"] | None] = {}
    for column in columns:
        header_text = " ".join(row[column] for row in rows[: pixel_row + 1])
        observed[column] = _kind_from_text(header_text)

    if len(columns) % 2:
        raise ParticipantCsvError(
            f"cannot pair {len(columns)} non-separator result columns"
        )

    half = len(columns) // 2
    alternate = ["noise" if index % 2 == 0 else "signal" for index in range(len(columns))]
    grouped = ["noise"] * half + ["signal"] * half
    candidates: list[tuple[str, list[str]]] = []
    seen_patterns: set[tuple[str, ...]] = set()
    for name, pattern in (("alternate", alternate), ("grouped", grouped)):
        pattern_key = tuple(pattern)
        if pattern_key in seen_patterns:
            continue
        seen_patterns.add(pattern_key)
        if all(
            observed[column] is None or observed[column] == pattern[index]
            for index, column in enumerate(columns)
        ):
            candidates.append((name, pattern))

    if not candidates:
        detail = {column + 1: observed[column] for column in columns}
        raise ParticipantCsvError(f"result-column kind pattern is inconsistent: {detail}")
    if len(candidates) == 1:
        pattern = candidates[0][1]
    else:
        signatures = [_header_signature(rows, pixel_row, column) for column in columns]
        alternate_matches = sum(
            bool(signatures[index]) and signatures[index] == signatures[index + 1]
            for index in range(0, len(columns), 2)
        )
        grouped_matches = sum(
            bool(signatures[index]) and signatures[index] == signatures[index + half]
            for index in range(half)
        )
        if alternate_matches == grouped_matches:
            raise ParticipantCsvError(
                "ambiguous result-column layout; headers support both grouped and alternating pairs"
            )
        pattern = alternate if alternate_matches > grouped_matches else grouped

    return {column: pattern[index] for index, column in enumerate(columns)}


def _declared_missing(token: str) -> bool:
    return token.strip().casefold() in DECLARED_MISSING_TOKENS


def _prepare_coordinates(
    rows: list[list[str]],
    pixel_row: int,
    result_columns: list[int],
    warnings_out: list[dict[str, Any]],
) -> tuple[np.ndarray, list[list[str]], int]:
    data_rows = rows[pixel_row + 1 :]
    if len(data_rows) < MIN_FINITE_SAMPLES:
        raise ParticipantCsvError(
            f"too few centerline data rows: {len(data_rows)} < {MIN_FINITE_SAMPLES}"
        )

    raw_x: list[float] = []
    for offset, row in enumerate(data_rows, start=pixel_row + 2):
        try:
            value = float(row[0].strip())
        except ValueError as exc:
            raise ParticipantCsvError(f"non-numeric Pixel value on CSV row {offset}") from exc
        if not math.isfinite(value) or not value.is_integer():
            raise ParticipantCsvError(f"non-integer Pixel value on CSV row {offset}")
        raw_x.append(value)

    keep = np.ones(len(data_rows), dtype=bool)
    padding_rows: list[int] = []
    for index in range(1, len(data_rows)):
        if raw_x[index] != raw_x[index - 1]:
            continue
        current_empty = all(
            _declared_missing(data_rows[index][column]) for column in result_columns
        )
        previous_empty = all(
            _declared_missing(data_rows[index - 1][column]) for column in result_columns
        )
        if current_empty != previous_empty:
            remove_index = index if current_empty else index - 1
            keep[remove_index] = False
            padding_rows.append(remove_index + pixel_row + 2)

    if padding_rows:
        warnings_out.append(
            {
                "code": "duplicate_empty_padding_rows_removed",
                "count": len(padding_rows),
                "csv_rows_one_based": padding_rows,
            }
        )

    cleaned_rows = [row for index, row in enumerate(data_rows) if keep[index]]
    x = np.asarray([value for index, value in enumerate(raw_x) if keep[index]], dtype=float)
    expected = x[0] + np.arange(x.size, dtype=float)
    mismatch = ~np.isclose(x, expected, rtol=0.0, atol=0.0)
    mismatch_count = int(np.count_nonzero(mismatch))
    if mismatch_count:
        unique_ratio = float(np.unique(x).size / x.size)
        reconstructable = (
            float(x[0]).is_integer()
            and 3000 <= x.size <= 5000
            and expected[-1] <= PERIOD_DENOMINATOR_PX + 1.0
            # Rounded scientific-notation coordinates must remain nondecreasing.
            # Official repaired columns include starts 7 and 17; keep that origin.
            and (mismatch_count <= 5 or (
                unique_ratio < 0.9 and bool(np.all(np.diff(x) >= 0.0))))
        )
        if not reconstructable:
            raise ParticipantCsvError(
                f"Pixel coordinate is not a contiguous row sequence ({mismatch_count} mismatches)"
            )
        reason = "isolated_coordinate_typo" if mismatch_count <= 5 else "rounded_coordinate_column"
        warnings_out.append(
            {
                "code": "coordinate_reconstructed_from_row_order",
                "reason": reason,
                "mismatched_rows": mismatch_count,
                "original_unique_coordinate_ratio": unique_ratio,
                "reconstructed_start": float(expected[0]),
                "reconstructed_end": float(expected[-1]),
            }
        )
        x = expected

    indexing = "zero_based_shifted_to_one_based" if x[0] == 0.0 else "one_based_as_submitted"
    if x[0] == 0.0:
        x = x + 1.0
    if x.min() < 1.0 or x.max() > PERIOD_DENOMINATOR_PX + 1.0:
        raise ParticipantCsvError(
            f"normalized Pixel range {x.min()}..{x.max()} is outside 1..4001"
        )
    warnings_out.append(
        {
            "code": "coordinate_indexing",
            "convention": indexing,
            "normalized_start": float(x[0]),
            "normalized_end": float(x[-1]),
        }
    )
    return x, cleaned_rows, len(data_rows)


def parse_participant_csv(path: Path) -> ParsedTable:
    payload = path.read_bytes()
    if not payload:
        raise ParticipantCsvError("submission file is empty")
    text, encoding = _decode_csv(payload)
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ParticipantCsvError("CSV has no rows")
    width_counts = Counter(len(row) for row in rows)
    if len(width_counts) != 1:
        raise ParticipantCsvError(f"CSV is not rectangular: {dict(width_counts)}")
    width = next(iter(width_counts))
    if width < 3:
        raise ParticipantCsvError(f"CSV has only {width} columns")

    pixel_rows = [
        index
        for index, row in enumerate(rows)
        if row and row[0].strip().casefold() == "pixel"
    ]
    if len(pixel_rows) != 1:
        raise ParticipantCsvError(f"expected one Pixel header row, found {len(pixel_rows)}")
    pixel_row = pixel_rows[0]

    candidate_columns: list[int] = []
    for column in range(1, width):
        header_has_text = any(rows[index][column].strip() for index in range(pixel_row + 1))
        data_has_text = any(row[column].strip() for row in rows[pixel_row + 1 :])
        if header_has_text or data_has_text:
            candidate_columns.append(column)
    if not candidate_columns:
        raise ParticipantCsvError("CSV has no result columns")

    warnings_out: list[dict[str, Any]] = []
    x, data_rows, original_data_row_count = _prepare_coordinates(
        rows, pixel_row, candidate_columns, warnings_out
    )

    values: dict[int, np.ndarray] = {}
    invalid_tokens: dict[int, int] = {}
    result_columns: list[int] = []
    for column in candidate_columns:
        parsed: list[float] = []
        invalid_count = 0
        for row in data_rows:
            value, invalid = _parse_numeric_token(row[column])
            parsed.append(value)
            invalid_count += int(invalid)
        array = np.asarray(parsed, dtype=float)
        header_has_text = any(rows[index][column].strip() for index in range(pixel_row + 1))
        data_has_text = any(row[column].strip() for row in data_rows)
        if not header_has_text and not data_has_text:
            continue
        values[column] = array
        invalid_tokens[column] = invalid_count
        result_columns.append(column)

    kinds = _infer_column_kinds(rows, pixel_row, result_columns)
    noise_columns = [column for column in result_columns if kinds[column] == "noise"]
    signal_columns = [column for column in result_columns if kinds[column] == "signal"]
    if len(noise_columns) != len(signal_columns):
        raise ParticipantCsvError(
            "incomplete Noise/signal pairing: "
            f"{len(noise_columns)} noise and {len(signal_columns)} signal columns"
        )

    pairs: list[tuple[int, int, str]] = []
    for setting_index, (noise_column, signal_column) in enumerate(
        zip(noise_columns, signal_columns, strict=True), start=1
    ):
        noise_label = _column_descriptor(rows, pixel_row, noise_column)
        signal_label = _column_descriptor(rows, pixel_row, signal_column)
        noise_tokens = noise_label.split(" | ") if noise_label else []
        signal_tokens = signal_label.split(" | ") if signal_label else []
        common_tokens = [token for token in noise_tokens if token in signal_tokens]
        if common_tokens:
            label = " | ".join(common_tokens)
        elif noise_label and signal_label and noise_label != signal_label:
            warnings_out.append(
                {
                    "code": "paired_setting_headers_differ",
                    "setting_id": f"s{setting_index:03d}",
                    "noise_header": noise_label,
                    "signal_header": signal_label,
                }
            )
            label = noise_label
        else:
            label = noise_label or signal_label
        if not label:
            label = f"columns {noise_column + 1}/{signal_column + 1}"
        pairs.append((noise_column, signal_column, label))

    return ParsedTable(
        x_one_based=x,
        values=values,
        invalid_tokens=invalid_tokens,
        pairs=pairs,
        encoding=encoding,
        csv_rows=len(rows),
        csv_columns=width,
        data_rows=original_data_row_count,
        analyzed_rows=len(data_rows),
        pixel_header_row_one_based=pixel_row + 1,
        warnings=warnings_out,
    )


def upward_crossings(
    fit: Polynomial,
    *,
    lower: float,
    upper: float,
    threshold: float,
    grid_size: int = CROSSING_GRID_SIZE,
) -> list[float]:
    grid = np.linspace(lower, upper, grid_size, dtype=float)
    residual = np.asarray(fit(grid), dtype=float) - float(threshold)
    if not np.all(np.isfinite(residual)):
        raise ParticipantCsvError("non-finite polynomial evaluation")
    brackets = np.flatnonzero((residual[:-1] < 0.0) & (residual[1:] >= 0.0))
    crossings: list[float] = []
    for index in brackets:
        left = float(grid[index])
        right = float(grid[index + 1])
        for _ in range(60):
            middle = 0.5 * (left + right)
            if float(fit(middle)) < threshold:
                left = middle
            else:
                right = middle
        crossings.append(0.5 * (left + right))
    return crossings


def _infer_value_scale(table: ParsedTable, measure: MeasureSpec) -> dict[str, Any]:
    if measure.key == "displacement":
        return {
            "submitted_unit": "px",
            "multiplier_to_report_unit": 1.0,
            "high_period_signal_median_abs": None,
        }

    medians: list[float] = []
    for _, signal_column, _ in table.pairs:
        values = table.values[signal_column]
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        x = table.x_one_based[finite]
        signal = values[finite]
        cutoff = float(np.quantile(x, 0.875))
        tail = signal[x >= cutoff]
        if tail.size:
            medians.append(abs(float(np.median(tail))))
    if not medians:
        raise ParticipantCsvError("cannot infer strain unit from empty signal columns")
    plateau = float(np.median(medians))
    if plateau > 0.5:
        unit = "percent"
        scale = 0.01
    else:
        unit = "fractional_strain"
        scale = 1.0
    return {
        "submitted_unit": unit,
        "multiplier_to_report_unit": scale,
        "high_period_signal_median_abs": plateau,
        "decision_threshold": 0.5,
    }


def _score_setting(
    table: ParsedTable,
    measure: MeasureSpec,
    setting_index: int,
    noise_column: int,
    signal_column: int,
    label: str,
    scale: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "setting_id": f"s{setting_index:03d}",
        "label": label,
        "noise_csv_column_one_based": noise_column + 1,
        "signal_csv_column_one_based": signal_column + 1,
        "status": "failed",
    }
    noise = table.values[noise_column] * scale
    signal = table.values[signal_column] * scale
    noise_finite = np.isfinite(noise)
    signal_finite = np.isfinite(signal)
    result["finite_noise_samples"] = int(np.count_nonzero(noise_finite))
    result["finite_signal_samples"] = int(np.count_nonzero(signal_finite))
    result["invalid_noise_tokens"] = table.invalid_tokens[noise_column]
    result["invalid_signal_tokens"] = table.invalid_tokens[signal_column]

    if table.invalid_tokens[noise_column] or table.invalid_tokens[signal_column]:
        result["failure_code"] = "malformed_numeric_token"
        return result
    if result["finite_noise_samples"] < MIN_FINITE_SAMPLES:
        result["failure_code"] = "insufficient_finite_noise_samples"
        return result
    if result["finite_signal_samples"] < MIN_FINITE_SAMPLES:
        result["failure_code"] = "insufficient_finite_signal_samples"
        return result

    noise_values = noise[noise_finite]
    signal_values = signal[signal_finite]
    period = paper_period(table.x_one_based[signal_finite])
    rank_warning = getattr(np.exceptions, "RankWarning", RuntimeWarning)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", rank_warning)
            fit = Polynomial.fit(period, signal_values, deg=POLYNOMIAL_DEGREE)
    except (ValueError, np.linalg.LinAlgError, rank_warning) as exc:
        result["failure_code"] = "polynomial_fit_failed"
        result["failure_detail"] = str(exc)
        return result

    threshold = measure.true_amplitude * 0.9
    try:
        crossings = upward_crossings(
            fit,
            lower=float(period.min()),
            upper=float(period.max()),
            threshold=threshold,
        )
    except ParticipantCsvError as exc:
        result["failure_code"] = "polynomial_evaluation_failed"
        result["failure_detail"] = str(exc)
        return result
    if not crossings:
        result["failure_code"] = "no_upward_90_percent_crossing"
        result["fitted_signal_min"] = float(np.min(fit(period)))
        result["fitted_signal_max"] = float(np.max(fit(period)))
        return result

    l10 = float(crossings[0])
    derivative = float(fit.deriv()(l10))
    if not math.isfinite(derivative) or derivative <= 0.0:
        result["failure_code"] = "first_crossing_not_upward"
        return result
    noise_std = float(np.std(noise_values, ddof=1))
    mei = float((noise_std ** measure.noise_exponent) * l10)
    if not all(math.isfinite(value) for value in (noise_std, l10, mei)):
        result["failure_code"] = "non_finite_metric"
        return result

    fitted = np.asarray(fit(period), dtype=float)
    residual = signal_values - fitted
    result.update(
        {
            "status": "valid",
            "noise_sample_std_ddof1": noise_std,
            "l10_px": l10,
            "mei": mei,
            "upward_crossing_count": len(crossings),
            "slope_at_l10": derivative,
            "fit_rmse": float(np.sqrt(np.mean(residual * residual))),
            "period_range_px": [float(period.min()), float(period.max())],
        }
    )
    return result


def analyze_source_file(
    path: Path,
    measure: MeasureSpec,
    *,
    code_id: str,
    relative_path: str,
) -> dict[str, Any]:
    table = parse_participant_csv(path)
    scale = _infer_value_scale(table, measure)
    settings = [
        _score_setting(
            table,
            measure,
            setting_index,
            noise_column,
            signal_column,
            label,
            float(scale["multiplier_to_report_unit"]),
        )
        for setting_index, (noise_column, signal_column, label) in enumerate(
            table.pairs, start=1
        )
    ]
    valid = [setting for setting in settings if setting["status"] == "valid"]
    failed = [setting for setting in settings if setting["status"] != "valid"]
    code_result: dict[str, Any] = {
        "code_id": code_id,
        "source_path": relative_path,
        "status": "insufficient_valid_settings",
        "csv_shape": [table.csv_rows, table.csv_columns],
        "pixel_header_row_one_based": table.pixel_header_row_one_based,
        "data_rows": table.data_rows,
        "analyzed_rows": table.analyzed_rows,
        "encoding": table.encoding,
        "value_scale": scale,
        "parser_warnings": table.warnings,
        "setting_count": len(settings),
        "valid_setting_count": len(valid),
        "failed_setting_count": len(failed),
        "settings": settings,
    }
    if len(valid) >= 3:
        selected = sorted(valid, key=lambda item: (item["mei"], item["setting_id"]))[:3]
        code_result.update(
            {
                "status": "scored",
                "three_lowest_setting_ids": [item["setting_id"] for item in selected],
                "three_lowest_mei": [float(item["mei"]) for item in selected],
                "code_summary_mei": float(np.mean([item["mei"] for item in selected])),
            }
        )
    else:
        code_result["failure_code"] = "fewer_than_three_valid_settings"
    return code_result


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {
            "count": 0,
            "minimum": None,
            "q1_linear": None,
            "median": None,
            "mean": None,
            "q3_linear": None,
            "maximum": None,
            "sample_std_ddof1": None,
        }
    if not np.all(np.isfinite(array)):
        raise ValueError("distribution contains non-finite values")
    return {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "q1_linear": float(np.quantile(array, 0.25, method="linear")),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "q3_linear": float(np.quantile(array, 0.75, method="linear")),
        "maximum": float(np.max(array)),
        "sample_std_ddof1": float(np.std(array, ddof=1)) if array.size >= 2 else None,
    }


def _derived_metric_signature(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": analysis["status"],
        "settings": [
            {
                "status": setting["status"],
                "noise_sample_std_ddof1": setting.get("noise_sample_std_ddof1"),
                "l10_px": setting.get("l10_px"),
                "mei": setting.get("mei"),
                "failure_code": setting.get("failure_code"),
            }
            for setting in analysis.get("settings", [])
        ],
        "code_summary_mei": analysis.get("code_summary_mei"),
    }


def _source_identity(path: Path, source: SourceSpec) -> dict[str, Any]:
    record: dict[str, Any] = {
        "measure": source.measure,
        "code_id": source.code_id,
        "relative_path": source.relative_path,
        "disposition": source.disposition,
    }
    if not path.exists():
        record.update({"input_status": "missing_file", "bytes": None, "sha256": None})
    elif not path.is_file():
        record.update({"input_status": "not_a_regular_file", "bytes": None, "sha256": None})
    else:
        size = path.stat().st_size
        record.update(
            {
                "input_status": "present_empty" if size == 0 else "present_nonempty",
                "bytes": size,
                "sha256": sha256_file(path),
            }
        )
    return record


def analyze_results(results_root: Path) -> dict[str, Any]:
    results_root = results_root.resolve()
    source_specs = expected_sources()
    expected_paths = {source.relative_path for source in source_specs}
    observed_paths = {
        path.relative_to(results_root).as_posix()
        for path in results_root.rglob("*.csv")
        if path.is_file()
    } if results_root.exists() else set()
    unexpected_paths = sorted(observed_paths - expected_paths)

    source_records: list[dict[str, Any]] = []
    active_codes: dict[str, list[dict[str, Any]]] = {key: [] for key in MEASURE_SPECS}
    superseded_results: list[dict[str, Any]] = []
    duplicate_alias_results: list[dict[str, Any]] = []
    parser_failures: list[dict[str, Any]] = []

    for source in source_specs:
        path = results_root / Path(source.relative_path)
        identity = _source_identity(path, source)
        source_records.append(identity)
        input_status = identity["input_status"]
        expected_empty_placeholder = source.relative_path.endswith("_None.csv")
        if input_status == "present_empty" and expected_empty_placeholder:
            missing_result = {
                "code_id": source.code_id,
                "source_path": source.relative_path,
                "status": "missing_submission",
                "failure_code": "official_empty_none_placeholder",
                "setting_count": 0,
                "valid_setting_count": 0,
                "failed_setting_count": 0,
                "settings": [],
            }
            identity["parser_status"] = "not_parsed_missing_submission"
            if source.disposition == "active":
                active_codes[source.measure].append(missing_result)
            else:
                duplicate_alias_results.append(
                    {
                        "measure": source.measure,
                        "code_id": source.code_id,
                        "source_path": source.relative_path,
                        "reason": "empty official duplicate alias retained as a missing submission",
                        "analysis": missing_result,
                    }
                )
            continue
        if input_status == "present_empty":
            input_status = "unexpected_empty_file"
            identity["input_status"] = input_status
        if input_status != "present_nonempty":
            failure = {
                "measure": source.measure,
                "code_id": source.code_id,
                "source_path": source.relative_path,
                "disposition": source.disposition,
                "failure_code": input_status,
            }
            parser_failures.append(failure)
            identity["parser_status"] = "failed"
            if source.disposition == "active":
                active_codes[source.measure].append(
                    {
                        "code_id": source.code_id,
                        "source_path": source.relative_path,
                        "status": "parse_failed",
                        "failure_code": input_status,
                        "setting_count": 0,
                        "valid_setting_count": 0,
                        "failed_setting_count": 0,
                        "settings": [],
                    }
                )
            continue

        try:
            analysis = analyze_source_file(
                path,
                MEASURE_SPECS[source.measure],
                code_id=source.code_id,
                relative_path=source.relative_path,
            )
        except (OSError, csv.Error, ParticipantCsvError) as exc:
            failure = {
                "measure": source.measure,
                "code_id": source.code_id,
                "source_path": source.relative_path,
                "disposition": source.disposition,
                "failure_code": "participant_csv_parse_failed",
                "failure_detail": str(exc),
            }
            parser_failures.append(failure)
            identity["parser_status"] = "failed"
            if source.disposition == "active":
                active_codes[source.measure].append(
                    {
                        "code_id": source.code_id,
                        "source_path": source.relative_path,
                        "status": "parse_failed",
                        "failure_code": "participant_csv_parse_failed",
                        "failure_detail": str(exc),
                        "setting_count": 0,
                        "valid_setting_count": 0,
                        "failed_setting_count": 0,
                        "settings": [],
                    }
                )
            continue

        identity.update(
            {
                "parser_status": "parsed",
                "setting_count": analysis["setting_count"],
                "valid_setting_count": analysis["valid_setting_count"],
                "failed_setting_count": analysis["failed_setting_count"],
            }
        )
        if source.disposition == "active":
            active_codes[source.measure].append(analysis)
        elif source.disposition == "superseded":
            superseded_results.append(
                {
                    "measure": source.measure,
                    "code_id": source.code_id,
                    "source_path": source.relative_path,
                    "reason": "official folder also contains a later file named New; parsed for coverage but excluded from the active code distribution",
                    "analysis": analysis,
                }
            )
        else:
            duplicate_alias_results.append(
                {
                    "measure": source.measure,
                    "code_id": source.code_id,
                    "source_path": source.relative_path,
                    "reason": "official Drive duplicate alias parsed for coverage but excluded from the 25 paper-code slots",
                    "analysis": analysis,
                }
            )

    for path in unexpected_paths:
        unexpected = results_root / Path(path)
        source_records.append(
            {
                "measure": None,
                "code_id": None,
                "relative_path": path,
                "disposition": "unexpected",
                "input_status": "present_nonempty" if unexpected.stat().st_size else "present_empty",
                "bytes": unexpected.stat().st_size,
                "sha256": sha256_file(unexpected),
                "parser_status": "not_parsed_unexpected",
            }
        )

    measure_reports: dict[str, Any] = {}
    for measure_key, measure_spec in MEASURE_SPECS.items():
        codes = active_codes[measure_key]
        codes.sort(key=lambda item: CODE_IDS.index(item["code_id"]))
        scored_codes = [code for code in codes if code["status"] == "scored"]
        valid_settings = [
            setting
            for code in codes
            for setting in code.get("settings", [])
            if setting["status"] == "valid"
        ]
        status_counts = Counter(code["status"] for code in codes)
        measure_reports[measure_key] = {
            "official_drive_folder_label": measure_spec.official_folder,
            "paper_dataset": measure_spec.paper_star,
            "folder_label_is_reversed_relative_to_paper": True,
            "planned_code_slots": len(CODE_IDS),
            "code_status_counts": dict(sorted(status_counts.items())),
            "planned_settings_from_parsed_headers": sum(
                int(code.get("setting_count", 0)) for code in codes
            ),
            "valid_settings": len(valid_settings),
            "failed_settings": sum(
                int(code.get("failed_setting_count", 0)) for code in codes
            ),
            "mei_unit": measure_spec.mei_unit,
            "setting_mei_distribution": _distribution(
                setting["mei"] for setting in valid_settings
            ),
            "code_summary_distribution": _distribution(
                code["code_summary_mei"] for code in scored_codes
            ),
            "codes": codes,
        }

    for alias in duplicate_alias_results:
        active = next(
            code
            for code in active_codes[alias["measure"]]
            if code["code_id"] == alias["code_id"]
        )
        alias["derived_metrics_match_active_code"] = (
            _derived_metric_signature(alias["analysis"])
            == _derived_metric_signature(active)
        )

    status_counts = Counter(record["input_status"] for record in source_records if record["disposition"] != "unexpected")
    expected_empty_paths = {
        source.relative_path
        for source in source_specs
        if source.relative_path.endswith("_None.csv")
    }
    observed_empty_paths = {
        record["relative_path"]
        for record in source_records
        if record["disposition"] != "unexpected"
        and record["input_status"] == "present_empty"
    }
    nonempty_expected = [
        record
        for record in source_records
        if record["disposition"] != "unexpected" and record["input_status"] == "present_nonempty"
    ]
    parsed_nonempty = sum(record.get("parser_status") == "parsed" for record in nonempty_expected)
    input_contract_complete = (
        len(source_records) == len(source_specs)
        and not unexpected_paths
        and status_counts.get("missing_file", 0) == 0
        and status_counts.get("not_a_regular_file", 0) == 0
        and status_counts.get("unexpected_empty_file", 0) == 0
        and observed_empty_paths == expected_empty_paths
    )
    parser_complete = parsed_nonempty == len(nonempty_expected) and not parser_failures

    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "scope": "Official iDICs Challenge 2 participant centerline CSV metrological-efficiency reanalysis; not a SHINARI result",
        "method": {
            "centerline": "participant-submitted horizontal centerline rows",
            "long_star_period": "lambda=10+(300-10)/4000*(x-1)",
            "coordinate": "submitted zero-based full rows are shifted to one-based x; explicit coordinate repairs are recorded",
            "amplitude_curve": "numpy.polynomial.Polynomial.fit degree 12",
            "l10": "first below-to-above crossing of 90% true amplitude as period increases",
            "true_amplitude": {"displacement_px": 0.5, "strain": 0.05},
            "noise": "finite-sample standard deviation with ddof=1",
            "mei": "noise**o*l10, with o=1 for displacement and o=2 for strain; lower is better",
            "code_summary": "arithmetic mean of the three lowest valid setting-level MEI values; unavailable when fewer than three settings are valid",
            "strain_unit_normalization": "per-file high-period plateau above 0.5 is treated as percent and multiplied by 0.01; the decision and plateau are recorded",
            "distribution_quantiles": "NumPy linear quantiles; distribution standard deviation uses ddof=1",
        },
        "coverage": {
            "expected_source_files": len(source_specs),
            "expected_active_code_files": 2 * len(CODE_IDS),
            "expected_superseded_revision_files": len(SUPERSEDED_NAME_OVERRIDES),
            "expected_duplicate_alias_files": len(DUPLICATE_ALIAS_NAMES),
            "present_nonempty_source_files": status_counts.get("present_nonempty", 0),
            "present_empty_source_files": status_counts.get("present_empty", 0),
            "missing_source_files": status_counts.get("missing_file", 0),
            "unexpected_csv_files": unexpected_paths,
            "parsed_nonempty_source_files": parsed_nonempty,
            "parser_failure_count": len(parser_failures),
            "input_contract_complete": input_contract_complete,
            "parser_complete": parser_complete,
        },
        "sources": source_records,
        "parser_failures": parser_failures,
        "superseded_revisions": superseded_results,
        "duplicate_aliases": duplicate_alias_results,
        "measures": measure_reports,
        "limitations": [
            "The parser verifies and scores submitted centerline CSV values; it cannot verify how each participant generated those values.",
            "Code summaries are descriptive results for one public challenge dataset, not independent statistical replicates or a general ranking guarantee.",
            "Settings without a valid first upward 90% crossing remain failed records and are not imputed.",
            "Both empty *_None.csv source files remain explicit missing records; Local.B_None is a duplicate alias of the Local.Affine.C paper-code slot.",
            "The compact report contains fingerprints, derived scalars, and report metadata and cannot reconstruct the original centerline arrays.",
        ],
    }
    payload["source_set_sha256"] = canonical_hash(
        [
            {
                "relative_path": record["relative_path"],
                "bytes": record["bytes"],
                "sha256": record["sha256"],
            }
            for record in source_records
        ]
    )
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def write_report(path: Path, payload: dict[str, Any], results_root: Path) -> None:
    resolved_output = path.resolve()
    resolved_results = results_root.resolve()
    try:
        resolved_output.relative_to(resolved_results)
    except ValueError:
        pass
    else:
        raise ValueError("refusing to write a derived report inside the source Results tree")
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        indent=2,
    ) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8", newline="\n")


def _print_summary(payload: dict[str, Any]) -> None:
    coverage = payload["coverage"]
    print(
        "iDICs Challenge 2 participant MEI: "
        f"parsed {coverage['parsed_nonempty_source_files']}/"
        f"{coverage['present_nonempty_source_files']} non-empty source files; "
        f"parser failures {coverage['parser_failure_count']}"
    )
    for measure, report in payload["measures"].items():
        distribution = report["code_summary_distribution"]
        print(
            f"  {measure}: scored codes {distribution['count']}/{report['planned_code_slots']}, "
            f"valid settings {report['valid_settings']}/"
            f"{report['planned_settings_from_parsed_headers']}, "
            f"median code MEI {distribution['median']} {report['mei_unit']}"
        )
    print("INPUT CHECK: complete" if coverage["input_contract_complete"] and coverage["parser_complete"] else "INPUT CHECK: incomplete")


def main(argv: list[str] | None = None) -> int:
    suite_dir = Path(__file__).resolve().parent
    default_results = (
        suite_dir
        / "work"
        / "official_downloads"
        / "challenge_2_participant_results"
        / "Results"
    )
    parser = argparse.ArgumentParser(
        description="Score official iDICs Challenge 2 participant centerline CSV files.",
        epilog="Exit 0: input and parsing complete; exit 1: incomplete. Neither is an accuracy pass/fail."
    )
    parser.add_argument("--results-root", type=Path, default=default_results, help="Directory containing official participant CSV folders")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stdout-json", action="store_true")
    args = parser.parse_args(argv)

    payload = analyze_results(args.results_root)
    if args.output is not None:
        write_report(args.output, payload, args.results_root)
    if args.stdout_json:
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
    else:
        _print_summary(payload)
    coverage = payload["coverage"]
    return 0 if coverage["input_contract_complete"] and coverage["parser_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
