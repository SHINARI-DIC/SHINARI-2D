"""The combined path with the parabola or Gaussian peak fit is that of 1.22.1.

1.23.0 changed the order of progressive reduction together with the
incremental initial guess for IC-GN only (tests/test_progressive_chain_first.py).
With the parabola or Gaussian peak fit the order stays that of 1.20.0: a point
with a start keeps the carry-over search, and only the first image and failed
searches run the chain. Every output must stay as 1.22.1 (bf4ab04a) recorded
it on the shared workstation before the change, bit for bit: displacement,
correlation, strain, grid positions, the selected subset sizes, the carried
state of every point, the diagnostics and the execution record.
tests/carryover_progressive_support.py holds the inputs (PEAK_COMBINED_CASES).
"""
import json
from pathlib import Path

import pytest

from tests.carryover_progressive_support import (
    PEAK_BASE_COMMIT, PEAK_BASE_VERSION, PEAK_BASELINE_NAME, PEAK_COMBINED_CASES,
    array_identity, collect, record_identity,
)


def _baseline():
    return json.loads(Path(__file__).with_name(PEAK_BASELINE_NAME).read_text(encoding="utf-8"))


def test_the_record_covers_every_case():
    baseline = _baseline()
    assert baseline["schema_version"] == 1
    assert baseline["base_commit"] == PEAK_BASE_COMMIT
    assert baseline["version"] == PEAK_BASE_VERSION
    assert baseline["cases"] == sorted(PEAK_COMBINED_CASES)
    assert baseline["array_count"] == len(baseline["arrays"])
    assert baseline["record_count"] == len(baseline["records"])
    for key in (*baseline["arrays"], *baseline["records"]):
        assert key.split("|", 1)[0] in PEAK_COMBINED_CASES, key
    # The cases cover the chain of the first image, kept searches, failed
    # searches that run the chain, a failed first stage and an intermediate size.
    diagnostics = [record["value"] for key, record in baseline["records"].items()
                   if key.endswith("|progressive_diagnostics")]
    assert any(d["carryover_start_count"] == d["point_count"] for d in diagnostics)
    assert any(0 < d["progressive_attempt_count"] < d["point_count"] for d in diagnostics)
    assert any(d["single_pass_fallback_count"] > 0 for d in diagnostics)
    assert any(d["intermediate_subset_return_count"] > 0 for d in diagnostics)


@pytest.mark.parametrize("case", sorted(PEAK_COMBINED_CASES))
def test_combined_peak_fit_outputs_equal_the_1221_record(case):
    baseline = _baseline()
    prefix = case + "|"
    expected_arrays = {key: value for key, value in baseline["arrays"].items()
                       if key.startswith(prefix)}
    expected_records = {key: value for key, value in baseline["records"].items()
                        if key.startswith(prefix)}
    arrays, records = collect(case, PEAK_COMBINED_CASES)
    assert set(arrays) == set(expected_arrays)
    assert set(records) == set(expected_records)
    for key, value in arrays.items():
        assert array_identity(value) == expected_arrays[key], key
    for key, value in records.items():
        actual = record_identity(value)
        assert actual["value"] == expected_records[key]["value"], key
        assert actual["sha256"] == expected_records[key]["sha256"], key
