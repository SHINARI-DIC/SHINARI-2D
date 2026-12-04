"""Display preparation reuses assembled result fields without changing values."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
import gc
import json
import warnings
import zipfile

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.project_read_storage import ProjectReadStorage
from src.gui.display_preparation import (
    _PROTOCOL, DisplayPreparationError, DisplayPreparationService, DISPLAY_COMPONENTS,
)
from tests.test_display_preparation_process import _result, _same_prepared, _same_result


RAW_COMPONENTS = ("u", "v", "exx", "eyy", "exy", "correlation")


def _typed_result(dtype):
    raw = _result()
    for field in fields(DICResult):
        value = getattr(raw, field.name)
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            setattr(raw, field.name, value.astype(dtype))
    return raw


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_identity_aliases_exact_existing_fields_and_stores_only_derived(tmp_path, dtype):
    raw = _typed_result(dtype)
    original = deepcopy(raw)
    root = tmp_path / "cache"
    with DisplayPreparationService(root, memory_budget_bytes=0) as service:
        prepared = service.prepare(raw, operation="identity")
        _same_prepared(prepared, original)
        _same_result(raw, original)
        assert prepared.result is raw
        assert set(prepared.components) == set(DISPLAY_COMPONENTS)
        for name in RAW_COMPONENTS:
            view = prepared.components[name]
            assert np.shares_memory(view, getattr(raw, name)), name
            assert not view.flags.writeable, name
            assert getattr(raw, name).flags.writeable, name
            with pytest.raises(ValueError):
                view[1, 1] = 0

        # The record is written by the store's persister thread after the
        # prepared value was returned.
        assert service.wait_persisted(timeout=30)
        records = [json.loads(path.read_text(encoding="utf-8"))
                   for path in root.glob("*.json")]
        assert len(records) == 1
        record = records[0]
        # The pipe protocol number (6 since the correction and the strain
        # conversion no longer publish the derived components) is recorded
        # with every frame.
        assert record["metadata"]["protocol"] == _PROTOCOL == 6
        assert tuple(record["metadata"]["result_components"]) == RAW_COMPONENTS
        assert set(record["metadata"]["components"]) == set(DISPLAY_COMPONENTS) - set(RAW_COMPONENTS)
        stored_bytes = sum(np.prod(item["shape"]) * np.dtype(item["dtype"]).itemsize
                           for item in record["arrays"].values())
        expected_bytes = sum(getattr(raw, name).nbytes for name in DISPLAY_COMPONENTS
                             if name not in RAW_COMPONENTS)
        assert stored_bytes == expected_bytes
        assert stored_bytes < sum(getattr(raw, name).nbytes for name in DISPLAY_COMPONENTS)


@pytest.mark.parametrize("budget", [0, 4 * 1024 ** 2])
def test_identity_reopens_derived_cache_and_aliases_fresh_raw(tmp_path, budget):
    root = tmp_path / "cache"
    raw = _typed_result(np.float32)
    with DisplayPreparationService(root, memory_budget_bytes=budget) as first:
        prepared = first.prepare(raw, operation="identity")
        key = prepared.cache_key
        # Records are written in the background; closing does not wait.
        assert first.wait_persisted(timeout=30)
    fresh = deepcopy(raw)
    with DisplayPreparationService(root, memory_budget_bytes=0) as second:
        reused = second.prepare(fresh, operation="identity")
        _same_prepared(reused, fresh)
        assert reused.cache_key == key
        assert second.statistics["cache_hits"] == 1
        assert second.child_pid is None
        assert reused.result is fresh
        for name in RAW_COMPONENTS:
            assert np.shares_memory(reused.components[name], getattr(fresh, name)), name
            assert not np.shares_memory(reused.components[name], getattr(raw, name)), name
            assert not reused.components[name].flags.writeable
            assert getattr(fresh, name).flags.writeable
        # A changed field is a new array: results are never written in place
        # once handed out, and the service may reuse the digest of an
        # unchanged result object (test_display_input_digest.py).
        fresh.exx = fresh.exx.copy()
        fresh.exx[1, 1] += np.float32(0.25)
        changed = second.prepare(fresh, operation="identity")
        _same_prepared(changed, fresh)
        assert changed.cache_key != key
        assert second.statistics["cache_hits"] == 1


def test_identity_alias_retains_project_mapping_after_service_and_raw_release(tmp_path):
    # Exercise the loader's actual array owner, rather than an ordinary NumPy
    # allocation whose base might mask a dropped project-file lease.
    archive_path = tmp_path / "empty.dicproj"
    with zipfile.ZipFile(archive_path, "w"):
        pass
    with zipfile.ZipFile(archive_path) as archive:
        storage = ProjectReadStorage(archive, cache_root=tmp_path / "pread")
        raw = _typed_result(np.float32)
        displacement = storage.allocate(raw.displacements.shape, raw.displacements.dtype)
        displacement[...] = raw.displacements
        raw = replace(raw, displacements=displacement)
        folder = storage.directory.path
        service = DisplayPreparationService(tmp_path / "cache", memory_budget_bytes=0)
        try:
            prepared = service.prepare(raw, operation="identity")
            retained = np.asarray(prepared.components["u"])[1:, 1:]
            expected = retained.copy()
        finally:
            service.close()
        storage.close()
    del prepared, displacement, raw, service, storage
    gc.collect()
    assert folder.exists()
    assert not retained.flags.writeable
    assert retained.tobytes() == expected.tobytes()
    del retained
    gc.collect()
    assert not folder.exists()


@pytest.mark.parametrize("budget", [0, 4 * 1024 ** 2], ids=["disk", "ram"])
@pytest.mark.parametrize("image_rematch", [False, True], ids=["polynomial", "image-rematch"])
def test_corrected_components_share_final_result_and_survive_reopen_and_close(
        tmp_path, budget, image_rematch):
    from src.core.correction import CorrectionParameters, apply_correction_to_result
    from tests.test_correction_rematch import attach_evidence, make_result

    raw = make_result(affine=False)
    if image_rematch:
        attach_evidence(raw)
    original = deepcopy(raw)
    params = CorrectionParameters(enabled=True)
    expected = apply_correction_to_result(raw, params, 5)
    settings = {"params": params, "step_size": 5}
    root = tmp_path / "corrected"
    with DisplayPreparationService(root, memory_budget_bytes=budget) as owner:
        prepared = owner.prepare(raw, operation="correction", settings=settings)
        _same_prepared(prepared, expected, "correction")
        _same_result(raw, original)
        assert not np.shares_memory(prepared.result.displacements, raw.displacements)
        if image_rematch:
            assert prepared.components["correlation"][4, 4] == .99
            assert prepared.components["correlation"][4, 4] != raw.correlation[4, 4]
        else:
            assert prepared.result.correlation is raw.correlation
        for name in RAW_COMPONENTS:
            view = prepared.components[name]
            assert np.shares_memory(view, getattr(prepared.result, name)), name
            assert not view.flags.writeable, name
            with pytest.raises(ValueError):
                view[1, 1] = 0
        retained = {name: np.asarray(prepared.components[name])[1:, 1:]
                    for name in RAW_COMPONENTS}
        retained_bytes = {name: view.tobytes() for name, view in retained.items()}
        assert owner.wait_persisted(timeout=30)
        record = json.loads(next(root.glob("*.json")).read_text(encoding="utf-8"))
        # Neither the stored components (views of the result) nor the derived
        # ones (prepared by the identity operation while a view draws one).
        assert record["metadata"]["components"] == {}
        # Displacement is stored once as a two-component field, without
        # additional u/v entries. Unchanged correlation has no output entry.
        changed = record["metadata"]["changes"]
        assert changed["displacements"]["v"] in record["arrays"]
        assert ("correlation" in changed) == image_rematch
        # Rematching additionally retains correlation, provenance, and four
        # updated within-subset gradients even for grid-derived strain.
        assert len(record["arrays"]) == (13 if image_rematch else 7)
    del prepared
    gc.collect()
    for name, view in retained.items():
        assert not view.flags.writeable
        assert view.tobytes() == retained_bytes[name]

    fresh = deepcopy(raw)
    with DisplayPreparationService(root, memory_budget_bytes=0) as reopened:
        reused = reopened.prepare(fresh, operation="correction", settings=settings)
        _same_prepared(reused, expected, "correction")
        assert reopened.statistics["cache_hits"] == 1
        assert reopened.child_pid is None
        for name in RAW_COMPONENTS:
            assert np.shares_memory(reused.components[name], getattr(reused.result, name))
            assert not reused.components[name].flags.writeable
        if not image_rematch:
            assert np.shares_memory(reused.components["correlation"], fresh.correlation)
            assert not np.shares_memory(reused.components["correlation"], raw.correlation)


@pytest.mark.parametrize("operation", ["identity", "correction", "strain"])
@pytest.mark.parametrize("invalid", [None, "protocol", "retained", "derived"])
def test_assembled_component_metadata_must_match_protocol(invalid, operation):
    """Only the identity operation publishes the derived components (protocol 6)."""
    raw = _result()
    derived = {name: getattr(raw, name) for name in DISPLAY_COMPONENTS
               if name not in RAW_COMPONENTS}
    published = derived if operation == "identity" else {}
    metadata = {"protocol": _PROTOCOL, "result_components": list(RAW_COMPONENTS),
                "changes": {}, "components": {name: name for name in published}}
    if invalid == "protocol":
        metadata["protocol"] = 5
    elif invalid == "retained":
        metadata["result_components"].append("grid_x")
    elif invalid == "derived":
        # One missing for identity; the protocol 5 set for the other operations.
        if operation == "identity":
            metadata["components"].pop("e1")
        else:
            metadata["components"] = {name: name for name in derived}
    if invalid is None:
        prepared = DisplayPreparationService._assemble(raw, derived, metadata, "key", operation)
        assert set(prepared.components) == set(RAW_COMPONENTS) | set(published)
        return
    with pytest.raises(DisplayPreparationError):
        DisplayPreparationService._assemble(raw, derived, metadata, "key", operation)


@pytest.fixture(scope="module")
def identity_service(tmp_path_factory):
    with DisplayPreparationService(tmp_path_factory.mktemp("identity-inputs"),
                                   memory_budget_bytes=4 * 1024 ** 2) as owner:
        yield owner


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("coordinates", ["uniform", "nonuniform", "singular", "nonfinite"])
@pytest.mark.parametrize("source", ["jacobian", "analytical", "partial", "grid", "inactive"])
def test_identity_minimal_inputs_preserve_every_legacy_thickness_path(
        identity_service, monkeypatch, dtype, coordinates, source):
    raw = _typed_result(dtype)
    yy, xx = np.indices(raw.exx.shape, dtype=np.float64)
    ref_x, ref_y = 20 + 5 * xx, 30 + 5 * yy
    if coordinates == "nonuniform":
        ref_x += .2 * xx ** 2
        ref_y += .1 * yy ** 2
    elif coordinates == "singular":
        ref_x[:, 2] = ref_x[:, 1]
        ref_y[2, :] = ref_y[1, :]
    elif coordinates == "nonfinite":
        ref_x[:, 1] = np.nan
        ref_y[1, :] = np.inf
    raw.grid_x = (ref_x + np.where(np.isfinite(raw.u), raw.u, 0)).astype(dtype)
    raw.grid_y = (ref_y + np.where(np.isfinite(raw.v), raw.v, 0)).astype(dtype)
    if source != "jacobian":
        raw.inplane_jacobian = None
    if source == "partial":
        raw.affine_dudy = None
    elif source in ("grid", "inactive"):
        raw.strain_from_affine = False
        if source == "grid":
            raw.affine_dudx = raw.affine_dudy = raw.affine_dvdx = raw.affine_dvdy = None
    original = deepcopy(raw)
    staged = []
    original_stage_block = identity_service._store.stage_block

    def observe_stage_block(arrays):
        # Every input array of the request is staged in one block.
        staged.extend(arrays.values())
        return original_stage_block(arrays)

    monkeypatch.setattr(identity_service._store, "stage_block", observe_stage_block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prepared = identity_service.prepare(raw, operation="identity")
        _same_prepared(prepared, original)
    _same_result(raw, original)
    assert prepared.result is raw
    assert identity_service.child_pid is not None
    transferred = {field.name for field in fields(DICResult)
                   if any(getattr(raw, field.name) is array for array in staged)}
    expected = {"exx", "eyy", "exy"}
    if source == "jacobian":
        expected.add("inplane_jacobian")
    elif source == "analytical":
        expected.update(("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"))
    else:
        expected.update(("displacements", "grid_x", "grid_y"))
    assert transferred == expected
    assert len(staged) == len(expected)


@pytest.mark.parametrize("changed_field", ["correlation", "displacements", "progressive_diagnostics"])
def test_identity_cache_digest_still_covers_fields_not_sent_to_child(identity_service, changed_field):
    raw = _typed_result(np.float32)
    first = identity_service.prepare(raw, operation="identity")
    changed = deepcopy(raw)
    if changed_field == "correlation":
        changed.correlation[1, 1] += np.float32(.01)
    elif changed_field == "displacements":
        changed.displacements[1, 1, 0] += np.float32(.125)
    else:
        changed.progressive_diagnostics["frame"] += 1
    original = deepcopy(changed)
    before_hits = identity_service.statistics["cache_hits"]
    prepared = identity_service.prepare(changed, operation="identity")
    assert prepared.cache_key != first.cache_key
    assert identity_service.statistics["cache_hits"] == before_hits
    _same_prepared(prepared, original)
    _same_result(changed, original)
