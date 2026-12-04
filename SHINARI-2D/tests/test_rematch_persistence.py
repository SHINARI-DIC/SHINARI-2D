"""Evidence survives project transport and is invalidated by numeric changes."""

import copy
import dataclasses
import io
import json
import zipfile

import numpy as np
import pytest

from src.core.correlation_rematch import source_digest, validate_evidence
from src.core.dic_engine import DICParameters, DICResult
from src.core.io_handler import ProjectFile, ResultExporter, rematch_cache_provenance


def _result(dtype=np.float32, *, empty=False):
    yy, xx = np.mgrid[50:100:10, 50:100:10].astype(dtype)
    uv = np.zeros(xx.shape + (2,), dtype=dtype)
    uv[2, 2] = (8, -5)
    result = DICResult(
        displacements=uv, correlation=np.full(xx.shape, .6, dtype=dtype),
        exx=np.zeros_like(xx), eyy=np.zeros_like(xx), exy=np.zeros_like(xx),
        grid_x=xx + uv[..., 0], grid_y=yy + uv[..., 1],
        affine_dudx=np.zeros_like(xx), affine_dudy=np.zeros_like(xx),
        affine_dvdx=np.zeros_like(xx), affine_dvdy=np.zeros_like(xx),
        backend="TplMatch",
    )
    n = 0 if empty else 1
    evidence = {
        "schema": 1, "source_digest": source_digest(result),
        "grid_shape": list(xx.shape),
        "metadata": {
            "backend": "cpu", "interpolation": "bspline5",
            "solver": "icgn", "seed_retry": True,
            "fallback": "nan", "fixed_reference": True,
            "max_iterations": 50, "tolerance": 1e-4,
            "reject_threshold": .5, "subset_size": 13, "search_radius": 20,
            "image_shape": [200, 200], "detector_threshold": 2.0,
            "detector_epsilon": .1, "max_points": 128,
            "eligible": n, "processed": n, "truncated": 0, "proposed": n,
        },
        "point_index": np.array([12][:n], dtype=np.int64),
        "candidate_uv": np.array([[.02, -.01]][:n], dtype=np.float64).reshape(n, 2),
        "candidate_corr": np.array([.99][:n], dtype=np.float64),
        "candidate_affine": np.zeros((n, 4), dtype=np.float64),
        "candidate_rank": np.array([2][:n], dtype=np.uint8),
        "score_gain": np.array([.99 - float(result.correlation[2, 2])][:n]),
        "separated_gap": np.array([.1][:n], dtype=np.float64),
    }
    assert validate_evidence(evidence, result)
    result.rematch_evidence = evidence
    return result


def _rewrite(path, member, change):
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    if member.endswith(".npz"):
        with np.load(io.BytesIO(entries[member]), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        change(arrays)
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        entries[member] = stream.getvalue()
    else:
        meta = json.loads(entries[member])
        change(meta)
        entries[member] = json.dumps(meta).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)


def _result_v2(dtype=np.float32, *, empty=False, candidates=2):
    from src.core.correlation_rematch import LEGACY_POLICY_ID as POLICY_ID
    result = _result(dtype, empty=empty)
    evidence = result.rematch_evidence
    evidence["schema"] = 2
    n = 0 if empty else candidates
    for name in ("point_index", "candidate_uv", "candidate_corr", "candidate_affine", "score_gain"):
        evidence[name] = np.repeat(evidence[name], candidates, axis=0)
    evidence.pop("separated_gap")
    evidence["candidate_rank"] = np.arange(1, n + 1, dtype=np.int32)
    evidence["candidate_slot"] = np.arange(n, dtype=np.uint8)
    evidence["seed_kind"] = np.full(n, 1, dtype=np.uint8)
    evidence["seed_uv"] = evidence["candidate_uv"].copy()
    evidence["metadata"].update(policy_id=POLICY_ID, max_candidates=5,
                                proposed_points=int(n > 0), proposed=n)
    if n > 1:
        evidence["seed_kind"][-1] = 3
        evidence["candidate_rank"][-1] = 0
        evidence["candidate_uv"][-1] += (.1, .2)
    assert validate_evidence(evidence, result)
    return result


def _result_v3(dtype=np.float32, *, empty=False, missing=False):
    from src.core.correlation_rematch import POLICY_ID
    from src.core.correction import detect_outliers_nmt
    result = _result(dtype)
    if missing:
        result.displacements[2, 2] = np.nan
        result.grid_x[2, 2] = result.grid_y[2, 2] = np.nan
    metadata = {key: value for key, value in result.rematch_evidence["metadata"].items()
                if key != "max_points"}
    processed = np.flatnonzero(detect_outliers_nmt(result.u, result.v).ravel())
    assert processed.tolist() == [12]
    n = 0 if empty else 1
    metadata.update(policy_id=POLICY_ID, max_candidates=3,
                    eligible=1, processed=1, proposed=n,
                    coordinate_dtypes=["f" + str(np.asarray(v).dtype.itemsize) for v in
                                       (result.displacements, result.grid_x, result.grid_y)])
    result.rematch_evidence = {
        "schema": 3, "source_digest": source_digest(result),
        "grid_shape": list(result.correlation.shape), "metadata": metadata,
        "processed_index": processed, "reference_xy": np.array([[70., 70.]]),
        "point_index": np.array([12][:n], dtype=np.int64),
        "candidate_uv": np.array([[.02, -.01]][:n], dtype=np.float64).reshape(n, 2),
        "candidate_corr": np.full(n, .99),
        "candidate_affine": np.zeros((n, 4)),
        "candidate_rank": np.full(n, 2, dtype=np.uint8),
        "original_corr": np.full(n, -1. if missing else .6),
        "original_valid": np.full(n, 0 if missing else 1, dtype=np.uint8),
    }
    assert validate_evidence(result.rematch_evidence, result)
    return result


def test_v1_v2_and_absent_frames_stream_separate_members(tmp_path, monkeypatch):
    results = [_result(), _result_v2(np.float64), _result_v2(empty=True), _result()]
    results[-1].rematch_evidence = None
    signatures = [source_digest(r) for r in results]
    before = copy.deepcopy([r.rematch_evidence for r in results])

    def reject_stack(*args, **kwargs):
        raise AssertionError("save must stream evidence without all-frame stack")

    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", reject_stack)
        path = ProjectFile.save(str(tmp_path / "mixed_schema"), preset={}, results=results)
    loaded = ProjectFile.load(str(path)).results
    assert [source_digest(r) for r in loaded] == signatures
    for original, restored, snapshot in zip(results, loaded, before):
        if snapshot is None:
            assert restored.rematch_evidence is None
            continue
        assert validate_evidence(restored.rematch_evidence, restored)
        for key, value in snapshot.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(original.rematch_evidence[key], value)
                np.testing.assert_array_equal(restored.rematch_evidence[key], value)
                assert restored.rematch_evidence[key].dtype == value.dtype
            else:
                assert original.rematch_evidence[key] == restored.rematch_evidence[key] == value
    with zipfile.ZipFile(path) as archive:
        assert ProjectFile.REMATCH_NAME in archive.namelist()
        assert ProjectFile.REMATCH_V2_NAME in archive.namelist()
        for member, offsets in [(ProjectFile.REMATCH_NAME, [0, 1, 1, 1, 1]),
                                (ProjectFile.REMATCH_V2_NAME, [0, 0, 2, 2, 2])]:
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as data:
                np.testing.assert_array_equal(data["frame_offsets"], offsets)
        with np.load(io.BytesIO(archive.read(ProjectFile.REMATCH_V2_NAME)), allow_pickle=False) as data:
            assert data["candidate_rank"].dtype == np.dtype("int32")
            np.testing.assert_array_equal(data["candidate_rank"], [1, 0])
            assert "separated_gap" not in data.files


@pytest.mark.parametrize("field,value", [
    ("candidate_slot", np.array([0, 0], dtype=np.uint8)),
    ("candidate_rank", np.array([1, 0], dtype=np.uint8)),
    ("seed_kind", np.array([1, 255], dtype=np.uint8)),
    ("seed_uv", np.full((2, 2), np.nan, dtype=np.float64)),
    ("source_digest", np.zeros((3, 32), dtype=np.uint8)),
])
def test_damaged_v2_frame_keeps_raw_and_other_schema(tmp_path, field, value):
    originals = [_result(), _result_v2(), _result_v2()]
    path = ProjectFile.save(str(tmp_path / "v2_bad"), preset={}, results=originals)
    def damage(arrays):
        if field == "source_digest":
            arrays[field][1] = 0
        elif field == "seed_uv":
            arrays[field][:2] = value
        elif field == "candidate_rank":
            arrays[field] = arrays[field].astype(value.dtype)
        else:
            arrays[field][:2] = value
    _rewrite(path, ProjectFile.REMATCH_V2_NAME, damage)
    loaded = ProjectFile.load(str(path)).results
    assert loaded[0].rematch_evidence["schema"] == 1
    assert loaded[1].rematch_evidence is None
    if field != "candidate_rank":
        assert loaded[2].rematch_evidence["schema"] == 2
    for a, b in zip(originals, loaded):
        np.testing.assert_array_equal(a.displacements, b.displacements)


def test_v2_only_marker_and_broken_member_protect_legacy_caches(tmp_path):
    raw = _result_v2()
    path = ProjectFile.save(str(tmp_path / "v2_cache"), preset={}, results=[raw],
                            tfilter_results=[raw], temporal_integration_results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {n: archive.read(n) for n in archive.namelist()}
    meta = json.loads(entries[ProjectFile.PROJECT_NAME])
    assert meta["rematch_meta"] == {"schema": 1, "frames": [None]}
    assert meta["rematch_v2_meta"]["schema"] == 2
    assert ProjectFile.REMATCH_NAME not in entries
    entries[ProjectFile.REMATCH_V2_NAME] = b"broken optional member"
    entries[ProjectFile.TFILTER_NAME] = entries.pop(ProjectFile.TFILTER_REMATCH_NAME)
    entries[ProjectFile.TEMPORAL_INTEGRATION_NAME] = entries.pop(ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME)
    with zipfile.ZipFile(path, "w") as archive:
        for n, value in entries.items(): archive.writestr(n, value)
    loaded = ProjectFile.load(str(path))
    assert loaded.results[0].rematch_evidence is None
    np.testing.assert_array_equal(loaded.results[0].displacements, raw.displacements)
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


def test_v2_large_rank_is_not_downcast(tmp_path):
    raw = _result_v2(candidates=1)
    raw.rematch_evidence["seed_kind"][0] = 2
    raw.rematch_evidence["candidate_rank"][0] = 300
    assert validate_evidence(raw.rematch_evidence, raw)
    path = ProjectFile.save(str(tmp_path / "v2_rank"), preset={}, results=[raw])
    saved = ProjectFile.load(str(path)).results[0].rematch_evidence
    assert saved["candidate_rank"].dtype == np.dtype("int32")
    assert saved["candidate_rank"][0] == 300


def test_v2_header_claiming_unbounded_rows_is_rejected_before_allocation(tmp_path, monkeypatch):
    raw = _result_v2()
    path = ProjectFile.save(str(tmp_path / "v2_header"), preset={}, results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {n: archive.read(n) for n in archive.namelist()}
    with zipfile.ZipFile(io.BytesIO(entries[ProjectFile.REMATCH_V2_NAME])) as archive:
        arrays = {n: archive.read(n) for n in archive.namelist()}
    malicious = io.BytesIO()
    np.lib.format.write_array_header_2_0(malicious, {
        "descr": "<f8", "fortran_order": False, "shape": (10**12, 2)})
    arrays["seed_uv.npy"] = malicious.getvalue()
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        for n, value in arrays.items(): archive.writestr(n, value)
    entries[ProjectFile.REMATCH_V2_NAME] = payload.getvalue()
    with zipfile.ZipFile(path, "w") as archive:
        for n, value in entries.items(): archive.writestr(n, value)
    result = ProjectFile.load(str(path)).results[0]
    assert result.rematch_evidence is None
    np.testing.assert_array_equal(result.displacements, raw.displacements)


def test_v2_640_candidate_rows_stream_and_round_trip(tmp_path, monkeypatch):
    from src.core.correlation_rematch import LEGACY_POLICY_ID as POLICY_ID
    yy, xx = np.mgrid[40:160:10, 40:160:10].astype(np.float64)
    zeros = np.zeros_like(xx)
    raw = DICResult(displacements=np.zeros(xx.shape + (2,)),
        correlation=np.full(xx.shape, .6), exx=zeros.copy(), eyy=zeros.copy(),
        exy=zeros.copy(), grid_x=xx, grid_y=yy,
        affine_dudx=zeros.copy(), affine_dudy=zeros.copy(),
        affine_dvdx=zeros.copy(), affine_dvdy=zeros.copy())
    value = _result_v2(candidates=1).rematch_evidence
    value.update(source_digest=source_digest(raw), grid_shape=list(xx.shape),
        point_index=np.repeat(np.arange(128, dtype=np.int64), 5),
        candidate_slot=np.tile(np.arange(5, dtype=np.uint8), 128),
        candidate_rank=np.tile(np.array([1, 2, 3, 300, 0], dtype=np.int32), 128),
        seed_kind=np.tile(np.array([1, 1, 1, 2, 3], dtype=np.uint8), 128),
        seed_uv=np.zeros((640, 2)), candidate_uv=np.zeros((640, 2)),
        candidate_corr=np.full(640, .99), candidate_affine=np.zeros((640, 4)),
        score_gain=np.full(640, .99 - .6))
    value["metadata"].update(policy_id=POLICY_ID, eligible=128, processed=128,
                              proposed=640, proposed_points=128)
    raw.rematch_evidence = value
    assert validate_evidence(value, raw)
    def no_stack(*args, **kwargs): raise AssertionError("streaming writer must not stack")
    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", no_stack)
        path = ProjectFile.save(str(tmp_path / "v2_limit"), preset={}, results=[raw])
    loaded = ProjectFile.load(str(path)).results[0]
    assert validate_evidence(loaded.rematch_evidence, loaded)
    for name in ("point_index", "candidate_slot", "candidate_rank", "seed_kind"):
        np.testing.assert_array_equal(loaded.rematch_evidence[name], value[name])


def test_v2_metadata_without_member_blocks_old_caches_without_losing_raw(tmp_path):
    raw = _result_v2()
    path = ProjectFile.save(str(tmp_path / "missing_v2_member"), preset={}, results=[raw],
                            tfilter_results=[raw], temporal_integration_results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {n: archive.read(n) for n in archive.namelist()}
    entries.pop(ProjectFile.REMATCH_V2_NAME)
    meta = json.loads(entries[ProjectFile.PROJECT_NAME])
    meta.pop("rematch_meta")  # New reader must recognize v2 metadata itself.
    entries[ProjectFile.PROJECT_NAME] = json.dumps(meta).encode()
    entries[ProjectFile.TFILTER_NAME] = entries.pop(ProjectFile.TFILTER_REMATCH_NAME)
    entries[ProjectFile.TEMPORAL_INTEGRATION_NAME] = entries.pop(ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME)
    with zipfile.ZipFile(path, "w") as archive:
        for n, value in entries.items(): archive.writestr(n, value)
    loaded = ProjectFile.load(str(path))
    np.testing.assert_array_equal(loaded.results[0].displacements, raw.displacements)
    assert loaded.results[0].rematch_evidence is None
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


def test_v1_v2_v3_mixed_members_preserve_attempted_and_candidate_rows(tmp_path, monkeypatch):
    results = [_result(), _result_v2(), _result_v3(missing=True),
               _result_v3(empty=True), _result()]
    results[-1].rematch_evidence = None
    before = copy.deepcopy(results)
    def no_stack(*args, **kwargs):
        raise AssertionError("saving evidence must stream individual frames")
    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", no_stack)
        path = ProjectFile.save(str(tmp_path / "three_schemas"), preset={}, results=results)
    loaded = ProjectFile.load(str(path)).results
    for original, restored in zip(before, loaded):
        assert source_digest(original) == source_digest(restored)
        expected = original.rematch_evidence
        if expected is None:
            assert restored.rematch_evidence is None
            continue
        assert validate_evidence(restored.rematch_evidence, restored)
        for key, value in expected.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(restored.rematch_evidence[key], value)
                assert restored.rematch_evidence[key].dtype == value.dtype
            else:
                assert restored.rematch_evidence[key] == value
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read(ProjectFile.PROJECT_NAME))
        assert meta["rematch_meta"]["frames"][2:] == [None, None, None]
        assert len(meta["rematch_v3_meta"]["frames"][2]["evidence_digest"]) == 64
        with np.load(io.BytesIO(archive.read(ProjectFile.REMATCH_V3_NAME)), allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["frame_offsets"], [0, 0, 0, 1, 1, 1])
            np.testing.assert_array_equal(arrays["processed_offsets"], [0, 0, 0, 1, 2, 2])
            np.testing.assert_array_equal(arrays["original_valid"], [0])


def test_v3_more_than_128_missing_points_roundtrip(tmp_path, monkeypatch):
    raw = _result_v3(missing=True)
    yy, xx = np.mgrid[40:160:10, 40:160:10].astype(np.float64)
    zeros = np.zeros_like(xx)
    evidence = raw.rematch_evidence
    raw = DICResult(displacements=np.full(xx.shape + (2,), np.nan),
        correlation=np.full(xx.shape, .6), exx=zeros.copy(), eyy=zeros.copy(),
        exy=zeros.copy(), grid_x=np.full_like(xx, np.nan), grid_y=np.full_like(yy, np.nan),
        affine_dudx=zeros.copy(), affine_dudy=zeros.copy(),
        affine_dvdx=zeros.copy(), affine_dvdy=zeros.copy())
    count = xx.size
    evidence.update(source_digest=source_digest(raw), grid_shape=list(xx.shape),
        processed_index=np.arange(count, dtype=np.int64),
        reference_xy=np.column_stack((xx.ravel(), yy.ravel())),
        point_index=np.arange(count, dtype=np.int64), candidate_uv=np.zeros((count, 2)),
        candidate_corr=np.full(count, .99), candidate_affine=np.zeros((count, 4)),
        candidate_rank=np.ones(count, dtype=np.uint8), original_corr=np.full(count, -1.),
        original_valid=np.zeros(count, dtype=np.uint8))
    evidence["metadata"].update(eligible=count, processed=count, proposed=count)
    raw.rematch_evidence = evidence
    assert validate_evidence(evidence, raw)
    def no_stack(*args, **kwargs):
        raise AssertionError("saving many attempts must stream")
    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", no_stack)
        path = ProjectFile.save(str(tmp_path / "uncapped"), preset={}, results=[raw])
    restored = ProjectFile.load(str(path)).results[0]
    assert validate_evidence(restored.rematch_evidence, restored)
    np.testing.assert_array_equal(restored.rematch_evidence["processed_index"], np.arange(144))
    assert len(restored.rematch_evidence["point_index"]) == 144


@pytest.mark.parametrize("field,value", [
    ("frame_offsets", np.array([0, 26], dtype=np.int64)),
    ("processed_offsets", np.array([0, 26], dtype=np.int64)),
    ("processed_offsets", np.array([0, -1], dtype=np.int64)),
    ("processed_offsets", np.array([0, 1], dtype=np.int32)),
    ("frame_present", np.array([1], dtype=np.uint8)),
    ("source_digest", np.zeros((1, 32), dtype=np.uint8)),
    ("processed_index", np.array([13], dtype=np.int64)),
    ("reference_xy", np.array([[71., 70.]])),
    ("candidate_corr", np.array([.98])),
    ("original_corr", np.array([.59])),
    ("original_valid", np.array([True])),
    ("original_valid", np.array([2], dtype=np.uint8)),
    ("candidate_rank", np.array([1], dtype=np.uint8)),
])
def test_v3_corruption_preserves_raw_but_invalidates_evidence_and_caches(tmp_path, field, value):
    raw = _result_v3()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "damaged_v3"), preset={}, results=[raw],
        tfilter_results=[raw], tfilter_meta=metadata,
        temporal_integration_results=[raw], temporal_integration_meta=metadata)
    _rewrite(path, ProjectFile.REMATCH_V3_NAME, lambda arrays: arrays.update({field: value}))
    loaded = ProjectFile.load(str(path))
    assert loaded.results[0].rematch_evidence is None
    assert source_digest(loaded.results[0]) == source_digest(raw)
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


@pytest.mark.parametrize("change", ["metadata", "checksum", "raw", "source", "missing", "unreadable"])
def test_v3_metadata_and_raw_identity_fail_closed(tmp_path, change):
    raw = _result_v3()
    raw.correction_source = np.zeros(raw.u.shape, dtype=np.uint8)
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "v3_identity"), preset={}, results=[raw],
        tfilter_results=[raw], tfilter_meta=metadata,
        temporal_integration_results=[raw], temporal_integration_meta=metadata)
    if change in ("metadata", "checksum"):
        def alter(meta):
            frame = meta["rematch_v3_meta"]["frames"][0]
            if change == "metadata":
                frame["metadata"]["detector_threshold"] = 2.1
            else:
                frame["evidence_digest"] = "0" * 64
        _rewrite(path, ProjectFile.PROJECT_NAME, alter)
    elif change == "raw":
        _rewrite(path, ProjectFile.RESULTS_NAME, lambda a: a["correlation"].__setitem__((0, 2, 2), .7))
    elif change == "source":
        _rewrite(path, ProjectFile.RESULTS_NAME, lambda a: a["correction_source"].__setitem__((0, 0, 0), 255))
    else:
        with zipfile.ZipFile(path) as archive:
            entries = {n: archive.read(n) for n in archive.namelist()}
        if change == "missing":
            entries.pop(ProjectFile.REMATCH_V3_NAME)
            meta = json.loads(entries[ProjectFile.PROJECT_NAME])
            meta.pop("rematch_meta")
            entries[ProjectFile.PROJECT_NAME] = json.dumps(meta).encode()
        else:
            entries[ProjectFile.REMATCH_V3_NAME] = b"broken NPZ"
        with zipfile.ZipFile(path, "w") as archive:
            for n, value in entries.items():
                archive.writestr(n, value)
    loaded = ProjectFile.load(str(path))
    assert len(loaded.results) == 1
    np.testing.assert_array_equal(loaded.results[0].displacements, raw.displacements)
    if change == "source":
        assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
        assert loaded.results[0].correction_source is None
    else:
        assert loaded.results[0].rematch_evidence is None
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


@pytest.mark.parametrize("field", ["candidate_uv", "reference_xy"])
def test_v3_header_bound_uses_actual_point_count_before_numpy_allocation(tmp_path, monkeypatch, field):
    raw = _result_v3()
    path = ProjectFile.save(str(tmp_path / "v3_header"), preset={}, results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {n: archive.read(n) for n in archive.namelist()}
    with zipfile.ZipFile(io.BytesIO(entries[ProjectFile.REMATCH_V3_NAME])) as archive:
        arrays = {n: archive.read(n) for n in archive.namelist()}
    malicious = io.BytesIO()
    np.lib.format.write_array_header_2_0(malicious, {
        "descr": "<f8", "fortran_order": False, "shape": (raw.u.size + 1, 2)})
    arrays[field + ".npy"] = malicious.getvalue()
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        for n, value in arrays.items():
            archive.writestr(n, value)
    entries[ProjectFile.REMATCH_V3_NAME] = payload.getvalue()
    with zipfile.ZipFile(path, "w") as archive:
        for n, value in entries.items():
            archive.writestr(n, value)
    real_load = np.load
    def forbid_evidence_numpy_load(stream, *args, **kwargs):
        if stream.getvalue() == payload.getvalue():
            raise AssertionError("bad headers must be rejected before np.load")
        return real_load(stream, *args, **kwargs)
    monkeypatch.setattr(np, "load", forbid_evidence_numpy_load)
    restored = ProjectFile.load(str(path)).results[0]
    assert restored.rematch_evidence is None
    assert source_digest(restored) == source_digest(raw)


def test_v3_only_legacy_reader_guard_and_damaged_frame_isolation(tmp_path):
    results = [_result_v3(), _result_v3()]
    path = ProjectFile.save(str(tmp_path / "v3_guard"), preset={}, results=results)
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read(ProjectFile.PROJECT_NAME))
        assert meta["rematch_meta"] == {"schema": 1, "frames": [None, None]}
        assert ProjectFile.REMATCH_NAME not in archive.namelist()
        assert ProjectFile.REMATCH_V2_NAME not in archive.namelist()
    _rewrite(path, ProjectFile.REMATCH_V3_NAME,
             lambda a: a["candidate_corr"].__setitem__(0, .98))
    restored = ProjectFile.load(str(path)).results
    assert restored[0].rematch_evidence is None
    assert validate_evidence(restored[1].rematch_evidence, restored[1])


@pytest.mark.parametrize("invalid_field", ["source", "presence"])
def test_invalid_absent_raw_source_cannot_match_none_cache_binding(tmp_path, invalid_field):
    raw = _result_v3()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "absent_source"), preset={}, results=[raw],
        tfilter_results=[raw], tfilter_meta=metadata,
        temporal_integration_results=[raw], temporal_integration_meta=metadata)
    def alter(arrays):
        arrays["correction_source"] = np.zeros((1,) + raw.u.shape, dtype=np.uint8)
        arrays["correction_source_present"] = np.array([False])
        if invalid_field == "source":
            arrays["correction_source"][0, 0, 0] = 255
        else:
            arrays["correction_source_present"] = np.array([0], dtype=np.uint8)
    _rewrite(path, ProjectFile.RESULTS_NAME, alter)
    loaded = ProjectFile.load(str(path))
    assert loaded.results[0].correction_source is None
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


def test_saving_stale_evidence_cannot_downgrade_its_caches_to_legacy(tmp_path):
    raw = _result_v3()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    cache = dataclasses.replace(raw, rematch_evidence=None)
    raw.rematch_evidence["source_digest"] = "0" * 64
    path = ProjectFile.save(str(tmp_path / "stale_input"), preset={}, results=[raw],
        tfilter_results=[cache], tfilter_meta=metadata,
        temporal_integration_results=[cache], temporal_integration_meta=metadata)
    with zipfile.ZipFile(path) as archive:
        assert ProjectFile.REMATCH_V3_NAME not in archive.namelist()
        assert ProjectFile.TFILTER_NAME not in archive.namelist()
        assert ProjectFile.TEMPORAL_INTEGRATION_NAME not in archive.namelist()
    loaded = ProjectFile.load(str(path))
    assert source_digest(loaded.results[0]) == source_digest(raw)
    assert loaded.results[0].rematch_evidence is None
    assert not loaded.tfilter_results and not loaded.temporal_integration_results


@pytest.mark.parametrize("member,field", [
    (ProjectFile.TFILTER_REMATCH_NAME, "tfilter_results"),
    (ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME, "temporal_integration_results"),
])
@pytest.mark.parametrize("change", ["correlation", "source", "presence"])
def test_v3_bound_caches_reject_invalid_quality_state(tmp_path, member, field, change):
    raw = _result_v3()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "bad_cache"), preset={}, results=[raw],
        **{field: [raw], field.replace("results", "meta"): metadata})
    def alter(arrays):
        if change == "correlation":
            arrays["correlation"] = arrays["correlation"].astype(np.int32)
        elif change == "source":
            arrays["correction_source"][0, 0, 0] = 255
        else:
            arrays["correction_source_present"] = np.array([1], dtype=np.uint8)
    _rewrite(path, member, alter)
    loaded = ProjectFile.load(str(path))
    assert not getattr(loaded, field)
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])


def test_mixed_dtype_and_empty_evidence_round_trip_streams(tmp_path, monkeypatch):
    results = [_result(), _result(np.float64, empty=True), _result()]
    results[2].rematch_evidence = None
    results[0].correction_source = np.arange(25, dtype=np.uint8).reshape(5, 5) % 4
    signatures = [source_digest(r) for r in results]

    def reject_stack(*args, **kwargs):
        raise AssertionError("save must stream frames without np.stack")

    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", reject_stack)
        path = ProjectFile.save(str(tmp_path / "mixed"), preset={}, results=results,
                                strain_results=results)
    loaded = ProjectFile.load(str(path))
    assert [source_digest(r) for r in loaded.results] == signatures
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
    assert validate_evidence(loaded.results[1].rematch_evidence, loaded.results[1])
    assert len(loaded.results[1].rematch_evidence["point_index"]) == 0
    assert loaded.results[2].rematch_evidence is None
    assert loaded.results[2].correction_source is None
    np.testing.assert_array_equal(loaded.results[0].correction_source,
                                  results[0].correction_source)
    assert loaded.strain_results[0].rematch_evidence is loaded.results[0].rematch_evidence
    assert loaded.strain_results[0].correction_source is loaded.results[0].correction_source
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.REMATCH_NAME)),
                     allow_pickle=False) as evidence:
            np.testing.assert_array_equal(evidence["frame_offsets"], [0, 1, 1, 1])
            np.testing.assert_array_equal(evidence["frame_present"], [True, True, False])
            assert evidence["candidate_uv"].shape == (1, 2)


@pytest.mark.parametrize("field,value", [
    ("frame_offsets", np.array([0, 129], dtype=np.int64)),
    ("frame_offsets", np.array([0, -1], dtype=np.int64)),
    ("frame_offsets", np.array([0, 1], dtype=np.int32)),
    ("frame_present", np.array([1], dtype=np.uint8)),
    ("source_digest", np.zeros((1, 32), dtype=np.uint8)),
    ("candidate_uv", np.array([[np.nan, 0.]], dtype=np.float64)),
    ("candidate_uv", np.array([[.02, -.01]], dtype=np.float32)),
    ("candidate_rank", np.array([4], dtype=np.uint8)),
    ("point_index", np.array([25], dtype=np.int64)),
    ("point_index", np.array([12], dtype=object)),
])
def test_bad_optional_evidence_never_loses_raw(tmp_path, field, value):
    original = _result()
    path = ProjectFile.save(str(tmp_path / "bad"), preset={}, results=[original])
    _rewrite(path, ProjectFile.REMATCH_NAME, lambda a: a.update({field: value}))
    loaded = ProjectFile.load(str(path))
    assert len(loaded.results) == 1
    assert loaded.results[0].rematch_evidence is None
    np.testing.assert_array_equal(loaded.results[0].displacements, original.displacements)


@pytest.mark.parametrize("metadata", [None, [], {"schema": 2, "frames": [None]}])
def test_bad_metadata_never_loses_raw(tmp_path, metadata):
    path = ProjectFile.save(str(tmp_path / "badmeta"), preset={}, results=[_result()])
    _rewrite(path, ProjectFile.PROJECT_NAME, lambda a: a.update(rematch_meta=metadata))
    assert ProjectFile.load(str(path)).results[0].rematch_evidence is None


def test_changed_raw_invalidates_evidence_at_save_and_load(tmp_path):
    result = _result()
    path = ProjectFile.save(str(tmp_path / "changed"), preset={}, results=[result])
    _rewrite(path, ProjectFile.RESULTS_NAME, lambda a: a["u"].__setitem__((0, 0, 0), 1.))
    loaded = ProjectFile.load(str(path)).results[0]
    assert loaded.u[0, 0] == 1.
    assert loaded.rematch_evidence is None
    result.u[0, 0] = 1.
    saved = ProjectFile.save(str(tmp_path / "stale"), preset={}, results=[result])
    with zipfile.ZipFile(saved) as archive:
        assert ProjectFile.REMATCH_NAME not in archive.namelist()


def test_unknown_source_is_discarded_without_losing_raw_or_evidence(tmp_path):
    result = _result()
    result.correction_source = np.zeros(result.u.shape, dtype=np.uint8)
    path = ProjectFile.save(str(tmp_path / "source"), preset={}, results=[result])
    _rewrite(path, ProjectFile.RESULTS_NAME,
             lambda a: a["correction_source"].__setitem__((0, 0, 0), 255))
    loaded = ProjectFile.load(str(path)).results[0]
    assert loaded.correction_source is None
    assert validate_evidence(loaded.rematch_evidence, loaded)


@pytest.mark.parametrize("source", [False, True])
def test_new_caches_preserve_input_correlation_and_provenance(tmp_path, source):
    raw = _result()
    correlation = raw.correlation.astype(np.float64)
    correlation[2, 2] = .999999999999
    provenance = np.ones(raw.u.shape, dtype=np.uint8) if source else None
    cache = dataclasses.replace(raw, correlation=correlation,
                                rematch_evidence=None, correction_source=provenance)
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "caches"), preset={}, results=[raw],
                            tfilter_results=[cache], tfilter_meta=metadata,
                            temporal_integration_results=[cache],
                            temporal_integration_meta=metadata)
    with zipfile.ZipFile(path) as archive:
        assert ProjectFile.TFILTER_NAME not in archive.namelist()
        assert ProjectFile.TEMPORAL_INTEGRATION_NAME not in archive.namelist()
        assert ProjectFile.TFILTER_REMATCH_NAME in archive.namelist()
        assert ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME in archive.namelist()
    loaded = ProjectFile.load(str(path))
    np.testing.assert_array_equal(loaded.results[0].correlation, raw.correlation)
    for result in (loaded.tfilter_results[0], loaded.temporal_integration_results[0]):
        np.testing.assert_array_equal(result.correlation, correlation)
        assert result.rematch_evidence is None
        if source:
            np.testing.assert_array_equal(result.correction_source, provenance)
        else:
            assert result.correction_source is None


@pytest.mark.parametrize("member,field", [
    (ProjectFile.TFILTER_REMATCH_NAME, "tfilter_results"),
    (ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME, "temporal_integration_results"),
])
@pytest.mark.parametrize("missing", ["correlation", "correction_source",
                                     "correction_source_present"])
def test_missing_new_cache_quality_discards_cache_only(tmp_path, member, field, missing):
    raw = _result()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "incomplete"), preset={}, results=[raw],
                            **{field: [raw], field.replace("results", "meta"): metadata})
    _rewrite(path, member, lambda a: a.pop(missing))
    loaded = ProjectFile.load(str(path))
    assert not getattr(loaded, field)
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])


@pytest.mark.parametrize("failure", [OSError, MemoryError, KeyboardInterrupt])
@pytest.mark.parametrize("schema", [1, 2, 3])
def test_interrupted_evidence_save_preserves_existing_project(tmp_path, monkeypatch, failure, schema):
    path = ProjectFile.save(str(tmp_path / "atomic"), preset={"before": True})
    original = path.read_bytes()
    write = zipfile._ZipWriteFile.write
    calls = 0

    def fail_write(stream, value):
        nonlocal calls
        member = {1: ProjectFile.REMATCH_NAME, 2: ProjectFile.REMATCH_V2_NAME,
                  3: ProjectFile.REMATCH_V3_NAME}[schema]
        if stream._zinfo.filename == member:
            calls += 1
            if calls == 3:
                raise failure("injected evidence write failure")
        return write(stream, value)

    monkeypatch.setattr(zipfile._ZipWriteFile, "write", fail_write)
    with pytest.raises(failure, match="injected evidence"):
        results = [{1: _result, 2: _result_v2, 3: _result_v3}[schema]()]
        ProjectFile.save(str(path), preset={}, results=results)
    assert calls >= 3
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_evidence_memory_failure_is_not_hidden_as_missing(tmp_path, monkeypatch):
    path = ProjectFile.save(str(tmp_path / "resource"), preset={}, results=[_result()])
    import src.core.correlation_rematch as rematch

    def resource_failure(*args):
        raise MemoryError("injected memory failure")

    monkeypatch.setattr(rematch, "validate_evidence", resource_failure)
    with pytest.raises(MemoryError, match="injected memory"):
        ProjectFile.load(str(path))
    with pytest.raises(MemoryError, match="injected memory"):
        ProjectFile.save(str(path), preset={}, results=[_result()])


def test_unreadable_optional_member_does_not_lose_raw(tmp_path):
    raw = _result()
    path = ProjectFile.save(str(tmp_path / "unreadable"), preset={}, results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries[ProjectFile.REMATCH_NAME] = b"not an NPZ file"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    result = ProjectFile.load(str(path)).results[0]
    assert result.rematch_evidence is None
    np.testing.assert_array_equal(result.displacements, raw.displacements)


def test_legacy_qualityless_cache_not_bound_to_new_evidence(tmp_path):
    raw = _result()
    path = ProjectFile.save(str(tmp_path / "legacycache"), preset={}, results=[raw],
                            tfilter_results=[raw], temporal_integration_results=[raw])
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries[ProjectFile.TFILTER_NAME] = entries.pop(ProjectFile.TFILTER_REMATCH_NAME)
    entries[ProjectFile.TEMPORAL_INTEGRATION_NAME] = entries.pop(ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME)
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    loaded = ProjectFile.load(str(path))
    assert not loaded.tfilter_results
    assert not loaded.temporal_integration_results
    assert loaded.results[0].rematch_evidence is not None


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_quality_cache_without_policy_binding_is_not_relabelled(tmp_path, schema):
    raw = {1: _result, 2: _result_v2, 3: _result_v3}[schema]()
    old = {"worker_context": {"fps": 1000.}, "correction_key": [True, 2., 2, 2, "outliers_only"]}
    path = ProjectFile.save(str(tmp_path / "old_cache"), preset={}, results=[raw],
                            tfilter_results=[raw], tfilter_meta=old,
                            temporal_integration_results=[raw], temporal_integration_meta=old,
                            strain_results=[raw], strain_meta={"measure": "green_lagrange"})
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read(ProjectFile.PROJECT_NAME))
    # Saving historical numeric data never manufactures current producer proof.
    assert "rematch_input" not in meta["tfilter_meta"]["worker_context"]
    assert "rematch_input" not in meta["temporal_integration_meta"]["worker_context"]
    loaded = ProjectFile.load(str(path))
    assert not loaded.tfilter_results and not loaded.temporal_integration_results
    assert loaded.tfilter_meta == {} and loaded.temporal_integration_meta == {}
    assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])
    np.testing.assert_array_equal(loaded.results[0].displacements, raw.displacements)
    assert loaded.strain_results  # Independent raw finite-strain cache survives.


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_current_bound_quality_caches_roundtrip(tmp_path, schema):
    raw = {1: _result, 2: _result_v2, 3: _result_v3}[schema]()
    binding = rematch_cache_provenance([raw])
    metadata = {"worker_context": {"rematch_input": binding}}
    path = ProjectFile.save(str(tmp_path / "bound_cache"), preset={}, results=[raw],
                            tfilter_results=[raw], tfilter_meta=metadata,
                            temporal_integration_results=[raw], temporal_integration_meta=metadata)
    loaded = ProjectFile.load(str(path))
    assert len(loaded.tfilter_results) == len(loaded.temporal_integration_results) == 1
    assert loaded.tfilter_meta["worker_context"]["rematch_input"] == binding
    assert loaded.temporal_integration_meta["worker_context"]["rematch_input"] == binding


@pytest.mark.parametrize("change", ["policy", "binding_schema", "raw", "score", "slot", "metadata", "missing_evidence"])
def test_bound_quality_cache_rejects_changed_producer_inputs(tmp_path, change):
    raw = _result_v2()
    metadata = {"worker_context": {"rematch_input": rematch_cache_provenance([raw])}}
    path = ProjectFile.save(str(tmp_path / "changed_binding"), preset={}, results=[raw],
                            tfilter_results=[raw], tfilter_meta=metadata,
                            temporal_integration_results=[raw], temporal_integration_meta=metadata)
    if change in ("policy", "binding_schema"):
        def alter_binding(meta):
            field = "policy_id" if change == "policy" else "binding_schema"
            value = "historical-correction-policy" if change == "policy" else 2
            for name in ("tfilter_meta", "temporal_integration_meta"):
                meta[name]["worker_context"]["rematch_input"][field] = value
        _rewrite(path, ProjectFile.PROJECT_NAME, alter_binding)
    elif change == "raw":
        _rewrite(path, ProjectFile.RESULTS_NAME, lambda a: a["u"].__setitem__((0, 0, 0), 1.))
    elif change == "score":
        def alter_score(arrays):
            arrays["candidate_corr"] += .001
            arrays["score_gain"] += .001
        _rewrite(path, ProjectFile.REMATCH_V2_NAME, alter_score)
    elif change == "slot":
        _rewrite(path, ProjectFile.REMATCH_V2_NAME, lambda a: a["candidate_slot"].__iadd__(1))
    elif change == "metadata":
        _rewrite(path, ProjectFile.PROJECT_NAME,
                 lambda meta: meta["rematch_v2_meta"]["frames"][0]["metadata"].update(max_iterations=51))
    else:
        with zipfile.ZipFile(path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        entries.pop(ProjectFile.REMATCH_V2_NAME)
        with zipfile.ZipFile(path, "w") as archive:
            for name, value in entries.items(): archive.writestr(name, value)
    loaded = ProjectFile.load(str(path))
    assert not loaded.tfilter_results and not loaded.temporal_integration_results
    assert len(loaded.results) == 1
    if change not in ("raw", "missing_evidence"):
        # A cache can be stale while its changed raw evidence remains readable.
        assert validate_evidence(loaded.results[0].rematch_evidence, loaded.results[0])


def test_gui_binding_is_cached_per_generation_and_live_policy(monkeypatch):
    from types import SimpleNamespace
    from src.gui import app_window
    from src.core import correlation_rematch
    raw = _result()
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
    raw.u[0, 0] = 1.
    owner._results_generation += 1  # Recognized in-place edits advance generation.
    second = get()
    assert second["input_digest"] != first["input_digest"] and len(calls) == 2
    monkeypatch.setattr(correlation_rematch, "POLICY_ID", "next-correction-policy")
    assert get()["policy_id"] == "next-correction-policy" and len(calls) == 3


def test_gui_rejects_old_context_even_when_numeric_settings_match(main_window, monkeypatch):
    from src.gui.app_window import TEMPORAL_INTEGRATION_ALGORITHM_VERSION
    window = main_window
    monkeypatch.setattr(window, "_thread", None)
    monkeypatch.setattr(window, "_results", [_result()])
    monkeypatch.setattr(window, "_results_generation", window._results_generation + 1)
    assert isinstance(hash(window._tfilter_cache_key_now()), int)
    assert isinstance(hash(window._temporal_integration_cache_key_now()), int)
    filtered = window._tfilter_provenance_now()
    integrated = window._temporal_integration_provenance_now()
    filtered.pop("rematch_input")
    integrated.pop("rematch_input")
    assert not window._tfilter_provenance_matches({"worker_context": filtered})
    assert not window._temporal_integration_provenance_matches({
        "algorithm_version": TEMPORAL_INTEGRATION_ALGORITHM_VERSION,
        "worker_context": integrated,
    })


@pytest.mark.parametrize("consistent", [False, True])
def test_temporal_filter_invalidates_evidence_and_retains_input_source(consistent):
    from src.core.temporal_filter import TemporalFilterParameters, apply_temporal_filter
    results = [_result() for _ in range(5)]
    for result in results:
        result.correction_source = np.ones((5, 5), dtype=np.uint8)
    params = TemporalFilterParameters(enabled=True, moving_avg_on=True,
                                      moving_avg_window=3)
    filtered = apply_temporal_filter(results, params, 10.,
                                    recompute_strain_from_displacement=consistent,
                                    step_size=10.)
    assert all(r.rematch_evidence is None for r in filtered)
    assert all(r.rematch_evidence is not None for r in results)
    assert all(a.correction_source is b.correction_source for a, b in zip(results, filtered))


def test_temporal_integration_invalidates_rebuilt_evidence():
    from src.core.temporal_integration import (
        ConfidenceTemporalIntegrationParameters, apply_confidence_temporal_integration,
    )
    results = [_result() for _ in range(7)]
    for i, result in enumerate(results):
        result.u[:] = .01 * (i % 2)
        result.v[:] = 0.
        result.correction_source = np.ones((5, 5), dtype=np.uint8)
    params = ConfidenceTemporalIntegrationParameters(
        enabled=True, window_frames=5, cutoff_hz=0.,
    )
    integrated, _ = apply_confidence_temporal_integration(
        results, params, effective_fps=10., step_size=10.,
    )
    changed = [(old, new) for old, new in zip(results, integrated) if old is not new]
    assert changed
    assert all(new.rematch_evidence is None for old, new in changed)
    assert all(new.correction_source is old.correction_source for old, new in changed)


def test_gui_strain_geometry_clone_retains_evidence_without_controls():
    from src.gui.app_window import MainWindow
    raw = _result()
    raw.correction_source = np.ones((5, 5), dtype=np.uint8)
    converted = dataclasses.replace(raw, correlation=raw.correlation.copy(),
                                    rematch_evidence=None, correction_source=None)
    output = MainWindow._finite_strain_on_base_geometry(raw, converted)
    assert output.rematch_evidence is raw.rematch_evidence
    assert output.correction_source is raw.correction_source


def test_ghost_repair_invalidates_success_and_restores_failed_transaction():
    from src.core.static_layer import repair_ghost_cells
    raw = _result()
    raw.correction_source = np.ones((5, 5), dtype=np.uint8)
    original = copy.deepcopy(raw)
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    params = DICParameters(step_size=10)
    repair_ghost_cells([raw], mask, params)
    assert raw.rematch_evidence is None
    assert raw.correction_source is None

    class FailsOnce:
        def __init__(self, value):
            object.__setattr__(self, "value", value)
            object.__setattr__(self, "failed", False)

        def __getattr__(self, name):
            return getattr(self.value, name)

        def __setattr__(self, name, value):
            if name == "correction_source" and not self.failed:
                object.__setattr__(self, "failed", True)
                raise RuntimeError("injected provenance assignment failure")
            setattr(self.value, name, value)

    first = copy.deepcopy(original)
    second = FailsOnce(copy.deepcopy(original))
    evidence, source = first.rematch_evidence, first.correction_source
    with pytest.raises(RuntimeError, match="injected provenance"):
        repair_ghost_cells([first, second], mask, params)
    assert first.rematch_evidence is evidence
    assert first.correction_source is source
    assert second.rematch_evidence is not None
    np.testing.assert_array_equal(first.displacements, original.displacements)
    np.testing.assert_array_equal(second.displacements, original.displacements)


@pytest.mark.parametrize("bundle", [False, True])
def test_full_grid_export_retains_correction_source_and_explains_quality(tmp_path, bundle):
    results = [_result(), _result(np.float64)]
    results[0].correction_source = np.arange(25, dtype=np.uint8).reshape(5, 5) % 4
    results[0].correlation[2, 2] = .99
    exporter = ResultExporter(str(tmp_path))
    if bundle:
        _, path = exporter.to_csv_and_numpy(results)
    else:
        path = exporter.to_numpy(results)
    with np.load(path, allow_pickle=False) as data:
        assert data["correction_source"].dtype == np.dtype("uint8")
        assert data["correction_source"].shape == (2, 5, 5)
        assert data["correction_source_present"].dtype == np.dtype("bool")
        np.testing.assert_array_equal(data["correction_source_present"], [True, False])
        np.testing.assert_array_equal(data["correction_source"][0], results[0].correction_source)
        np.testing.assert_array_equal(data["correction_source"][1], np.zeros((5, 5), dtype=np.uint8))
        np.testing.assert_array_equal(data["correlation"], np.stack([r.correlation for r in results]))
        np.testing.assert_array_equal(data["u"], np.stack([r.u for r in results]))
    # The meaning accompanies the numeric fields even with no params/context.
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    provenance = meta["correction_provenance"]
    assert provenance["source_codes"] == {
        "0": "original_measurement", "1": "image_rematch",
        "2": "polynomial_estimate", "3": "unrecovered",
    }
    assert provenance["correlation_meaning"] == "input_image_measurement_quality"
    assert provenance["correlation_is_polynomial_output_quality"] is False
    assert "Unknown provenance" in provenance["absent_frame_semantics"]
    assert results[1].correction_source is None


def test_full_grid_legacy_export_and_csv_columns_unchanged(tmp_path):
    raw = _result()
    exporter = ResultExporter(str(tmp_path / "raw"))
    raw_csv, raw_npz = exporter.to_csv_and_numpy([raw])
    assert not raw_npz.with_suffix(".json").exists()
    with np.load(raw_npz, allow_pickle=False) as data:
        assert set(data.files) == {
            "exx", "eyy", "exy", "u", "v", "correlation", "grid_x", "grid_y",
        }
    corrected = dataclasses.replace(raw, correction_source=np.ones((5, 5), dtype=np.uint8))
    new_csv, _ = ResultExporter(str(tmp_path / "corrected")).to_csv_and_numpy([corrected])
    assert new_csv.read_bytes() == raw_csv.read_bytes()


@pytest.mark.parametrize("bad_source", [
    np.full((5, 5), 255, dtype=np.uint8), np.ones((5, 5), dtype=np.float64),
])
def test_invalid_export_source_does_not_overwrite_previous_output(tmp_path, bad_source):
    result = _result()
    result.correction_source = np.ones((5, 5), dtype=np.uint8)
    exporter = ResultExporter(str(tmp_path))
    path = exporter.to_numpy([result])
    sidecar = path.with_suffix(".json")
    prior_npz, prior_json = path.read_bytes(), sidecar.read_bytes()
    result.correction_source = bad_source
    with pytest.raises(ValueError, match="correction-source"):
        exporter.to_numpy([result])
    assert path.read_bytes() == prior_npz
    assert sidecar.read_bytes() == prior_json


def test_v3_reference_rounding_bounds_survive_lossless_project_promotion(tmp_path):
    raw = _result_v3()
    # Exact reference lattice beyond 1000 px, but independent float32 rounding
    # of tracked position and displacement prevents tracked-UV being exact.
    yy, xx = np.mgrid[1010:1060:10, 1110:1160:10].astype(np.float32)
    raw.displacements[2, 2] = (8.123456, -5.987654)
    raw.grid_x = (xx + raw.u).astype(np.float32)
    raw.grid_y = (yy + raw.v).astype(np.float32)
    evidence = raw.rematch_evidence
    evidence["source_digest"] = source_digest(raw)
    evidence["metadata"]["image_shape"] = [1600, 1600]
    evidence["reference_xy"] = np.array([[1130., 1030.]], dtype=np.float64)
    assert not np.allclose(evidence["reference_xy"][0],
        [float(raw.grid_x[2, 2]) - float(raw.u[2, 2]),
         float(raw.grid_y[2, 2]) - float(raw.v[2, 2])], rtol=0, atol=1e-5)
    assert validate_evidence(evidence, raw)
    path = ProjectFile.save(str(tmp_path / "rounded_reference"), preset={}, results=[raw])
    restored = ProjectFile.load(str(path)).results[0]
    # Schema-3 transport preserves source precision. Other product consumers
    # can still promote these measurements losslessly before a later save.
    assert restored.displacements.dtype == np.float32
    assert restored.grid_x.dtype == np.float32
    assert restored.rematch_evidence["metadata"]["coordinate_dtypes"] == ["f4", "f4", "f4"]
    assert validate_evidence(restored.rematch_evidence, restored)
    from src.core.correlation_rematch import _SOURCE_FIELDS
    for name in _SOURCE_FIELDS:
        setattr(restored, name, np.asarray(getattr(restored, name), dtype=np.float64))
    assert validate_evidence(restored.rematch_evidence, restored)
    promoted_path = ProjectFile.save(str(tmp_path / "promoted_reference"), preset={}, results=[restored])
    restored = ProjectFile.load(str(promoted_path)).results[0]
    assert restored.displacements.dtype == np.float64
    assert validate_evidence(restored.rematch_evidence, restored)
    restored.rematch_evidence["reference_xy"][0, 0] += .001
    assert not validate_evidence(restored.rematch_evidence, restored)
