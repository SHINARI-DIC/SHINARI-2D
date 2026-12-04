"""The incremental initial guess alone and progressive reduction alone are unchanged.

1.20.0 lets the two features run together. When only one of them is on, every
output must stay as 1.18.3 (88d95854) recorded it, bit for bit: displacement,
correlation, strain, grid positions, IC-GN gradients, the selected subset
sizes, the carried state of every point, the diagnostics and the execution
record. 1.19.0 changed only the GUI and batch settings (src/core is the same
as in 1.18.3), so the record is also that of 1.19.0.
tests/carryover_progressive_support.py holds the inputs.
"""
import json
from pathlib import Path

import pytest

from tests.carryover_progressive_support import (
    BASE_COMMIT, BASE_VERSION, BASELINE_CASES, BASELINE_NAME, array_identity,
    collect, record_identity,
)


def _baseline():
    return json.loads(Path(__file__).with_name(BASELINE_NAME).read_text(encoding="utf-8"))


def test_the_record_covers_every_case():
    baseline = _baseline()
    assert baseline["schema_version"] == 1
    assert baseline["base_commit"] == BASE_COMMIT
    assert baseline["version"] == BASE_VERSION
    assert baseline["cases"] == sorted(BASELINE_CASES)
    assert baseline["array_count"] == len(baseline["arrays"])
    assert baseline["record_count"] == len(baseline["records"])
    for key in (*baseline["arrays"], *baseline["records"]):
        assert key.split("|", 1)[0] in BASELINE_CASES, key


@pytest.mark.parametrize("case", sorted(BASELINE_CASES))
def test_single_feature_outputs_equal_the_1183_record(case):
    baseline = _baseline()
    prefix = case + "|"
    expected_arrays = {key: value for key, value in baseline["arrays"].items()
                       if key.startswith(prefix)}
    expected_records = {key: value for key, value in baseline["records"].items()
                        if key.startswith(prefix)}
    arrays, records = collect(case)
    assert set(arrays) == set(expected_arrays)
    assert set(records) == set(expected_records)
    for key, value in arrays.items():
        assert array_identity(value) == expected_arrays[key], key
    for key, value in records.items():
        actual = record_identity(value)
        assert actual["value"] == expected_records[key]["value"], key
        assert actual["sha256"] == expected_records[key]["sha256"], key
