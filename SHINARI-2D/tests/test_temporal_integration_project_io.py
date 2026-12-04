"""相関信頼度付き時間統合キャッシュのプロジェクト入出力試験。"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile


def _results(n: int = 3, *, offset: float = 0.0) -> list[DICResult]:
    output: list[DICResult] = []
    base_x = np.tile(np.arange(4, dtype=np.float32), (3, 1))
    base_y = np.tile(np.arange(3, dtype=np.float32)[:, None], (1, 4))
    for frame in range(n):
        u = np.full((3, 4), frame + offset, dtype=np.float32)
        v = np.full((3, 4), -frame - offset, dtype=np.float32)
        output.append(DICResult(
            displacements=np.stack((u, v), axis=-1),
            correlation=np.full((3, 4), 0.8 + 0.01 * frame,
                                dtype=np.float32),
            exx=np.full((3, 4), 0.01 + offset, dtype=np.float32),
            eyy=np.full((3, 4), 0.02 + offset, dtype=np.float32),
            exy=np.full((3, 4), 0.03 + offset, dtype=np.float32),
            grid_x=base_x + u,
            grid_y=base_y + v,
            backend="OpenCV/TplMatch",
            inplane_jacobian=np.full((3, 4), 1.0 + offset,
                                     dtype=np.float32),
        ))
    return output


def _preset() -> dict[str, object]:
    return {"method": "TplMatch", "subset_size": 15, "fps": 2000.0}


def test_temporal_integration_round_trip_is_separate_from_normal_filter(tmp_path):
    raw = _results()
    integrated = _results(offset=0.25)
    meta = {
        # Arbitrary provenance values exercise persistence, not an algorithm sample.
            "algorithm_version": "scalar_dct_gls_v1",
        "window_frames": 21,
        "cutoff_hz": 200.0,
        "confidence_model": "zncc_squared_v1",
        "peak_reselection": False,
        "full_information_equivalent": False,
    }
    path = ProjectFile.save(
        str(tmp_path / "p.dicproj"),
        preset=_preset(),
        results=raw,
        temporal_integration_results=integrated,
        temporal_integration_meta=meta,
    )

    with zipfile.ZipFile(path) as archive:
        assert ProjectFile.TEMPORAL_INTEGRATION_NAME in archive.namelist()
        assert ProjectFile.TFILTER_NAME not in archive.namelist()
        project = json.loads(archive.read(ProjectFile.PROJECT_NAME))
        assert project["temporal_integration_meta"][
            "full_information_equivalent"
        ] is False

    restored = ProjectFile.load(str(path))
    assert restored.tfilter_results == []
    assert len(restored.temporal_integration_results) == len(raw)
    assert restored.temporal_integration_meta["window_frames"] == 21
    for raw_item, expected, actual in zip(
            raw, integrated, restored.temporal_integration_results):
        np.testing.assert_array_equal(actual.u, expected.u)
        np.testing.assert_array_equal(actual.v, expected.v)
        np.testing.assert_array_equal(actual.grid_x, expected.grid_x)
        np.testing.assert_array_equal(actual.exx, expected.exx)
        # 読込み時の相関値は、保存された元の解析結果から復元される。
        np.testing.assert_array_equal(actual.correlation, raw_item.correlation)


def test_temporal_integration_preserves_missing_jacobian_and_legacy_semantics(
    tmp_path,
):
    raw = _results()
    for result in raw:
        result.inplane_jacobian = None
    integrated = _results(offset=0.25)
    integrated[0].inplane_jacobian = None
    integrated[-1].inplane_jacobian = None
    expected_ezz = [result.ezz_finite.copy() for result in integrated]

    path = ProjectFile.save(
        str(tmp_path / "mixed-jacobian.dicproj"),
        preset=_preset(),
        results=raw,
        temporal_integration_results=integrated,
        temporal_integration_meta={"window_frames": 3},
    )

    with zipfile.ZipFile(path) as archive:
        temporal_payload = archive.read(ProjectFile.TEMPORAL_INTEGRATION_NAME)
        with np.load(io.BytesIO(temporal_payload)) as data:
            np.testing.assert_array_equal(
                data["inplane_jacobian_present"],
                np.asarray([False, True, False]),
            )

    restored = ProjectFile.load(str(path)).temporal_integration_results
    assert restored[0].inplane_jacobian is None
    assert restored[1].inplane_jacobian is not None
    assert restored[-1].inplane_jacobian is None
    for expected, actual in zip(expected_ezz, restored):
        np.testing.assert_allclose(actual.ezz_finite, expected, rtol=1e-6)

    # A cache without a presence mask uses NaN placeholders for missing
    # Jacobians. Loading it restores those entries as ``None``.
    legacy = tmp_path / "mixed-jacobian-legacy.dicproj"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(
            legacy, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            payload = source.read(name)
            if name == ProjectFile.TEMPORAL_INTEGRATION_NAME:
                with np.load(io.BytesIO(payload)) as data:
                    legacy_fields = {
                        key: np.asarray(data[key])
                        for key in data.files
                        if key != "inplane_jacobian_present"
                    }
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **legacy_fields)
                payload = buffer.getvalue()
            target.writestr(name, payload)

    legacy_restored = ProjectFile.load(
        str(legacy)
    ).temporal_integration_results
    assert legacy_restored[0].inplane_jacobian is None
    assert legacy_restored[1].inplane_jacobian is not None
    assert legacy_restored[-1].inplane_jacobian is None
    for expected, actual in zip(expected_ezz, legacy_restored):
        np.testing.assert_allclose(actual.ezz_finite, expected, rtol=1e-6)


def test_legacy_estimate_with_affine_input_requires_recalculation(tmp_path):
    raw = _results()
    for result in raw:
        result.strain_from_affine = True
        for field in ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
            setattr(result, field, result.exx.copy())
    path = ProjectFile.save(tmp_path / "current.dicproj", preset=_preset(),
                            results=raw, temporal_integration_results=_results())
    old_path = tmp_path / "old.dicproj"
    with zipfile.ZipFile(path) as archive, zipfile.ZipFile(old_path, "w") as legacy:
        for name in archive.namelist():
            payload = archive.read(name)
            if name == ProjectFile.PROJECT_NAME:
                metadata = json.loads(payload)
                del metadata["temporal_integration_meta"]["strain_source"]
                payload = json.dumps(metadata).encode()
            legacy.writestr(name, payload)
    restored = ProjectFile.load(old_path)
    assert restored.temporal_integration_restore_issue == "mixed_strain_sources"
    assert restored.temporal_integration_results == []
    assert all(result.strain_from_affine for result in restored.results)


def test_temporal_integration_requires_raw_results(tmp_path):
    with pytest.raises(ValueError, match="requires raw results"):
        ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_preset(),
            temporal_integration_results=_results(),
        )


def test_temporal_integration_frame_count_must_match(tmp_path):
    with pytest.raises(ValueError, match="frame count"):
        ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_preset(),
            results=_results(3),
            temporal_integration_results=_results(2, offset=0.25),
        )


def test_broken_temporal_member_is_dropped_without_losing_raw_results(tmp_path):
    raw = _results()
    path = ProjectFile.save(
        str(tmp_path / "p.dicproj"),
        preset=_preset(),
        results=raw,
        temporal_integration_results=_results(offset=0.25),
        temporal_integration_meta={"window_frames": 21},
    )
    broken = tmp_path / "broken.dicproj"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(
            broken, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            if name == ProjectFile.TEMPORAL_INTEGRATION_NAME:
                payload = io.BytesIO()
                np.savez_compressed(payload, u=np.zeros((1, 1, 1)))
                target.writestr(name, payload.getvalue())
            else:
                target.writestr(name, source.read(name))

    restored = ProjectFile.load(str(broken))
    assert len(restored.results) == len(raw)
    assert restored.temporal_integration_results == []
    assert restored.temporal_integration_meta == {}


def test_version_1_6_project_without_temporal_member_remains_compatible(tmp_path):
    raw = _results()
    current = ProjectFile.save(
        str(tmp_path / "current.dicproj"),
        preset=_preset(),
        results=raw,
    )
    legacy = tmp_path / "legacy_1_6.dicproj"
    with zipfile.ZipFile(current) as source, zipfile.ZipFile(
            legacy, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            payload = source.read(name)
            if name == ProjectFile.PROJECT_NAME:
                metadata = json.loads(payload)
                metadata["version"] = "1.6"
                # Synthetic project-format 1.6 input omits temporal-integration fields.
                metadata.pop("temporal_integration_meta", None)
                metadata.pop("temporal_integration_n_frames", None)
                payload = json.dumps(metadata).encode("utf-8")
            target.writestr(name, payload)

    restored = ProjectFile.load(str(legacy))
    assert restored.version == "1.6"
    assert len(restored.results) == len(raw)
    assert restored.temporal_integration_results == []
    assert restored.temporal_integration_meta == {}
