"""Correction-output policy invalidates derived caches without retiring evidence."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from src.core import correction, correlation_rematch
from src.core.correlation_rematch import source_digest, validate_evidence
from src.core.io_handler import ProjectFile, rematch_cache_provenance
from tests.test_rematch_persistence import _result_v3


def cache_result(raw, *, exx):
    """A complete derived result with one unresolved point, independent of raw."""
    result = deepcopy(raw)
    result.rematch_evidence = None
    result.correction_source = np.zeros(raw.u.shape, dtype=np.uint8)
    result.correction_source[2, 2] = 3
    result.exx[2, 2] = exx
    return result


def evidence_identical(actual, expected):
    assert actual.keys() == expected.keys()
    for name, before in expected.items():
        after = actual[name]
        if isinstance(before, np.ndarray):
            assert after.dtype == before.dtype
            assert after.shape == before.shape
            assert after.tobytes() == before.tobytes(), name
        else:
            assert after == before, name


def save_caches(tmp_path, raw, cache, binding, *, filename):
    metadata = {"worker_context": {"rematch_input": deepcopy(binding)}}
    strain = replace(raw, exx=np.full(raw.u.shape, .125, dtype=np.float32),
                     eyy=np.full(raw.u.shape, .25, dtype=np.float32),
                     exy=np.full(raw.u.shape, -.125, dtype=np.float32),
                     inplane_jacobian=np.full(raw.u.shape, 1.5, dtype=np.float32))
    return ProjectFile.save(
        str(tmp_path / filename), preset={}, results=[raw],
        tfilter_results=[cache], tfilter_meta=metadata,
        temporal_integration_results=[cache], temporal_integration_meta=metadata,
        strain_results=[strain], strain_meta={"measure": "green_lagrange"},
    )


def test_correction_policy_changes_binding_without_changing_candidate_contract(monkeypatch):
    raw = _result_v3()
    before = deepcopy(raw.rematch_evidence)
    candidate_policy = correlation_rematch.POLICY_ID
    binding = rematch_cache_provenance([raw])
    assert binding["correction_output_policy_id"] == correction.CORRECTION_OUTPUT_POLICY_ID
    assert binding["policy_id"] == candidate_policy

    monkeypatch.setattr(correction, "CORRECTION_OUTPUT_POLICY_ID", "future-correction-output")
    changed = rematch_cache_provenance([raw])

    assert changed["correction_output_policy_id"] == "future-correction-output"
    assert changed["input_digest"] == binding["input_digest"]
    assert changed["policy_id"] == binding["policy_id"]
    assert changed["binding_schema"] == binding["binding_schema"] == 1
    assert correlation_rematch.POLICY_ID == candidate_policy
    assert validate_evidence(raw.rematch_evidence, raw)
    evidence_identical(raw.rematch_evidence, before)


@pytest.mark.parametrize("old_policy", [None, "historical-correction-output"])
def test_old_correction_cache_binding_is_rejected_without_losing_raw_or_candidates(tmp_path, old_policy):
    raw = _result_v3()
    before_evidence = deepcopy(raw.rematch_evidence)
    old_binding = rematch_cache_provenance([raw])
    if old_policy is None:
        old_binding.pop("correction_output_policy_id")
    else:
        old_binding["correction_output_policy_id"] = old_policy
    # The old derived field is a payload to reject, not recompute or bless while
    # saving it. It deliberately differs from the .01 used by the fresh-cache test.
    path = save_caches(tmp_path, raw, cache_result(raw, exx=.05), old_binding,
                       filename="old_policy")
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read(ProjectFile.PROJECT_NAME))
    for name in ("tfilter_meta", "temporal_integration_meta"):
        assert metadata[name]["worker_context"]["rematch_input"] == old_binding

    loaded = ProjectFile.load(path)

    assert loaded.tfilter_results == []
    assert loaded.temporal_integration_results == []
    assert loaded.tfilter_meta == loaded.temporal_integration_meta == {}
    assert loaded.tfilter_restore_issue == "correction_output_policy_changed"
    assert loaded.temporal_integration_restore_issue == "correction_output_policy_changed"
    assert len(loaded.results) == len(loaded.strain_results) == 1
    assert source_digest(loaded.results[0]) == source_digest(raw)
    for field in ("exx", "eyy", "exy"):
        np.testing.assert_array_equal(getattr(loaded.results[0], field), getattr(raw, field))
    assert loaded.strain_meta == {"measure": "green_lagrange"}
    assert source_digest(loaded.strain_results[0]) == source_digest(raw)
    for field, expected in (("exx", .125), ("eyy", .25), ("exy", -.125),
                            ("inplane_jacobian", 1.5)):
        actual = getattr(loaded.strain_results[0], field)
        assert actual.dtype == np.dtype(np.float32)
        assert actual.shape == raw.u.shape
        assert actual.tobytes() == np.full(raw.u.shape, expected, dtype=np.float32).tobytes()
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
    evidence_identical(loaded.results[0].rematch_evidence, before_evidence)


def test_current_correction_policy_cache_roundtrips_with_unchanged_candidates(tmp_path):
    raw = _result_v3()
    before_evidence = deepcopy(raw.rematch_evidence)
    cache = cache_result(raw, exx=.01)
    binding = rematch_cache_provenance([raw])
    assert binding["correction_output_policy_id"] == correction.CORRECTION_OUTPUT_POLICY_ID
    path = save_caches(tmp_path, raw, cache, binding, filename="current_policy")

    loaded = ProjectFile.load(path)

    assert len(loaded.tfilter_results) == len(loaded.temporal_integration_results) == 1
    assert loaded.tfilter_restore_issue == ""
    assert loaded.temporal_integration_restore_issue == ""
    for restored in (loaded.tfilter_results[0], loaded.temporal_integration_results[0]):
        np.testing.assert_array_equal(restored.displacements, cache.displacements)
        np.testing.assert_array_equal(restored.exx, cache.exx)
        np.testing.assert_array_equal(restored.correlation, cache.correlation)
        np.testing.assert_array_equal(restored.correction_source, cache.correction_source)
    for metadata in (loaded.tfilter_meta, loaded.temporal_integration_meta):
        assert metadata["worker_context"]["rematch_input"] == binding
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
    evidence_identical(loaded.results[0].rematch_evidence, before_evidence)


def test_raw_only_caches_keep_existing_context_across_correction_policy_change(tmp_path, monkeypatch):
    raw = replace(_result_v3(), rematch_evidence=None, correction_source=None)
    context = {"worker_context": {"fps": 1000.}}
    assert rematch_cache_provenance([raw]) is None
    path = ProjectFile.save(
        str(tmp_path / "raw_only"), preset={}, results=[raw],
        tfilter_results=[raw], tfilter_meta=context,
        temporal_integration_results=[raw], temporal_integration_meta=context,
    )
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
    assert ProjectFile.TFILTER_NAME in names
    assert ProjectFile.TEMPORAL_INTEGRATION_NAME in names
    assert ProjectFile.TFILTER_REMATCH_NAME not in names
    assert ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME not in names

    monkeypatch.setattr(correction, "CORRECTION_OUTPUT_POLICY_ID", "future-correction-output")
    assert rematch_cache_provenance([raw]) is None
    loaded = ProjectFile.load(path)

    assert len(loaded.tfilter_results) == len(loaded.temporal_integration_results) == 1
    assert loaded.tfilter_restore_issue == ""
    assert loaded.temporal_integration_restore_issue == ""
    for metadata in (loaded.tfilter_meta, loaded.temporal_integration_meta):
        assert metadata["worker_context"] == context["worker_context"]
        assert "rematch_input" not in metadata["worker_context"]
    np.testing.assert_array_equal(loaded.results[0].displacements, raw.displacements)


def test_gui_binding_memo_tracks_correction_output_policy(monkeypatch):
    from src.gui import app_window

    raw = _result_v3()
    candidate_policy = correlation_rematch.POLICY_ID
    owner = SimpleNamespace(_results_generation=1, _active_results=lambda: [raw])
    real = app_window.rematch_cache_provenance
    calls = []

    def count(results):
        calls.append(1)
        return real(results)

    monkeypatch.setattr(app_window, "rematch_cache_provenance", count)
    get = lambda: app_window.MainWindow._rematch_cache_provenance_now(owner)
    first = get()
    assert get() == first and len(calls) == 1
    monkeypatch.setattr(correction, "CORRECTION_OUTPUT_POLICY_ID", "future-correction-output")

    second = get()

    assert len(calls) == 2
    assert second["correction_output_policy_id"] == "future-correction-output"
    assert second["input_digest"] == first["input_digest"]
    assert second["policy_id"] == first["policy_id"] == candidate_policy
    assert validate_evidence(raw.rematch_evidence, raw)
    assert get() == second and len(calls) == 2
    # Returning a mutable record must not let a consumer poison the memo.
    second["correction_output_policy_id"] = "caller-edited"
    assert get()["correction_output_policy_id"] == "future-correction-output"



@pytest.mark.parametrize("damage", ["input_digest", "policy_id", "binding_schema",
                                   "extra_binding", "missing_binding", "missing_member",
                                   "damaged_raw_evidence"])
def test_policy_notice_does_not_mask_other_known_cache_rejection(tmp_path, damage):
    raw = _result_v3()
    binding = rematch_cache_provenance([raw])
    binding.pop("correction_output_policy_id")
    path = save_caches(tmp_path, raw, cache_result(raw, exx=.05), binding, filename=damage)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    meta = json.loads(members[ProjectFile.PROJECT_NAME])
    for field in ("tfilter_meta", "temporal_integration_meta"):
        saved = meta[field]["worker_context"]["rematch_input"]
        if damage in {"input_digest", "policy_id", "binding_schema"}:
            saved[damage] = "other-input-or-policy"
        elif damage == "extra_binding":
            saved["unrecognized_future_binding"] = True
        elif damage == "missing_binding":
            meta[field]["worker_context"].pop("rematch_input")
    if damage == "missing_member":
        members.pop(ProjectFile.TFILTER_REMATCH_NAME)
        members.pop(ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME)
    elif damage == "damaged_raw_evidence":
        members[ProjectFile.REMATCH_V3_NAME] = b"invalid raw evidence"
    members[ProjectFile.PROJECT_NAME] = json.dumps(meta).encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)

    loaded = ProjectFile.load(path)

    assert loaded.tfilter_results == loaded.temporal_integration_results == []
    assert loaded.tfilter_restore_issue == loaded.temporal_integration_restore_issue == ""
    assert len(loaded.results) == len(loaded.strain_results) == 1
    assert source_digest(loaded.results[0]) == source_digest(raw)


@pytest.mark.parametrize("absent", ["tfilter", "temporal"])
def test_policy_notice_belongs_only_to_the_present_derived_cache(tmp_path, absent):
    raw = _result_v3()
    binding = rematch_cache_provenance([raw])
    binding.pop("correction_output_policy_id")
    path = save_caches(tmp_path, raw, cache_result(raw, exx=.05), binding, filename=absent)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    missing = (ProjectFile.TFILTER_REMATCH_NAME if absent == "tfilter"
               else ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME)
    members.pop(missing)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    loaded = ProjectFile.load(path)
    assert loaded.tfilter_restore_issue == ("" if absent == "tfilter"
                                            else "correction_output_policy_changed")
    assert loaded.temporal_integration_restore_issue == (
        "" if absent == "temporal" else "correction_output_policy_changed")


def test_policy_notice_does_not_read_already_rejected_cache_payloads(tmp_path, monkeypatch):
    raw = _result_v3()
    binding = rematch_cache_provenance([raw])
    binding.pop("correction_output_policy_id")
    path = save_caches(tmp_path, raw, cache_result(raw, exx=.05), binding, filename="unread")
    read_members = []
    real_read = zipfile.ZipFile.read

    def record_read(archive, name, *args, **kwargs):
        read_members.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return real_read(archive, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", record_read)
    loaded = ProjectFile.load(path)
    assert loaded.tfilter_restore_issue == "correction_output_policy_changed"
    assert loaded.temporal_integration_restore_issue == "correction_output_policy_changed"
    assert ProjectFile.TFILTER_REMATCH_NAME not in read_members
    assert ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME not in read_members
