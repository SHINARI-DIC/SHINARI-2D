"""
test_project_io.py
==================
Round-trip verification for ProjectFile (.dicproj).
"""

import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, DICResult
from src.core.io_handler import ProjectData, ProjectFile


REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_results(n: int = 3, rows: int = 4, cols: int = 5) -> list[DICResult]:
    rng = np.random.default_rng(7)
    out = []
    for _ in range(n):
        u = rng.standard_normal((rows, cols)).astype(np.float32)
        v = rng.standard_normal((rows, cols)).astype(np.float32)
        out.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=rng.random((rows, cols)).astype(np.float32),
            exx=rng.standard_normal((rows, cols)).astype(np.float32),
            eyy=rng.standard_normal((rows, cols)).astype(np.float32),
            exy=rng.standard_normal((rows, cols)).astype(np.float32),
            grid_x=np.tile(np.arange(cols, dtype=np.float32), (rows, 1)),
            grid_y=np.tile(np.arange(rows, dtype=np.float32).reshape(-1, 1), (1, cols)),
            backend="OpenCV/TplMatch",
            inplane_jacobian=(
                0.75 + 0.5 * rng.random((rows, cols)).astype(np.float32)
            ),
        ))
    return out


def _sample_preset() -> dict:
    return {
        "method": "TplMatch",
        "subset_size": 21,
        "step_size": 10,
        "search_range": 15,
        "update_reference": True,
        "fps": 2000.0,
        "scale_mm_per_px": 0.0,
        "frame_start": 0,
        "frame_end": -1,
        "frame_step": 1,
        "roi_enabled": False,
        "roi": [0, 0, 640, 480],
    }


def _rewrite_project_metadata(path: Path, mutate) -> None:
    """Rewrite project.json in a test archive while retaining other members."""

    with zipfile.ZipFile(path, "r") as source:
        members = [(info, source.read(info.filename)) for info in source.infolist()]
    rewritten = []
    for info, payload in members:
        if info.filename == ProjectFile.PROJECT_NAME:
            metadata = json.loads(payload.decode("utf-8"))
            mutate(metadata)
            payload = json.dumps(
                metadata, ensure_ascii=False, indent=2
            ).encode("utf-8")
        rewritten.append((info, payload))
    with zipfile.ZipFile(path, "w") as destination:
        for info, payload in rewritten:
            destination.writestr(info, payload)


# ----------------------------------------------------------
# Save
# ----------------------------------------------------------

class TestProjectFileSave:
    def test_extension_auto_appended(self, tmp_path):
        out = ProjectFile.save(
            str(tmp_path / "myproj"), preset=_sample_preset()
        )
        assert out.suffix == ".dicproj"
        assert out.exists()

    def test_extension_preserved_if_present(self, tmp_path):
        out = ProjectFile.save(
            str(tmp_path / "myproj.dicproj"), preset=_sample_preset()
        )
        assert out.name == "myproj.dicproj"

    def test_creates_parent_dirs(self, tmp_path):
        deep = tmp_path / "a" / "b" / "c"
        out = ProjectFile.save(str(deep / "p.dicproj"), preset=_sample_preset())
        assert out.exists()

    def test_zip_contains_project_only_when_no_results(self, tmp_path):
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"), preset=_sample_preset()
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.PROJECT_NAME in names
        assert ProjectFile.RESULTS_NAME not in names

    def test_zip_contains_results_when_provided(self, tmp_path):
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.RESULTS_NAME in names

    def test_meta_payload_has_required_fields(self, tmp_path):
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(n=5),
            source_path=r"C:\data\video.avi",
            source_mode="video",
        )
        with zipfile.ZipFile(out) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert payload["version"] == ProjectFile.VERSION
        assert payload["source_path"] == r"C:\data\video.avi"
        assert payload["source_mode"] == "video"
        assert payload["n_frames"] == 5
        assert payload["created_at"]
        assert payload["preset"]["subset_size"] == 21


# ----------------------------------------------------------
# Round trip
# ----------------------------------------------------------

class TestProjectFileRoundtrip:
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_exact_reference_frame_roundtrip(self, tmp_path, dtype):
        reference = np.full((16, 16, 3), 150, dtype=dtype)
        path = ProjectFile.save(
            str(tmp_path / "reference.dicproj"),
            preset=_sample_preset(), reference_frame=reference,
        )
        with zipfile.ZipFile(path) as zf:
            assert ProjectFile.REFERENCE_NAME in zf.namelist()
        restored = ProjectFile.load(str(path)).reference_frame
        assert restored is not None
        assert restored.dtype == reference.dtype
        np.testing.assert_array_equal(restored, reference)

    def test_project_without_reference_loads(self, tmp_path):
        path = ProjectFile.save(
            str(tmp_path / "old-standard.dicproj"), preset=_sample_preset()
        )
        assert ProjectFile.load(str(path)).reference_frame is None

    def test_inplane_jacobian_and_finite_thickness_roundtrip(self, tmp_path):
        results = _synthetic_results(n=2)
        before = [r.ezz_finite.copy() for r in results]
        path = ProjectFile.save(
            str(tmp_path / "jacobian.dicproj"),
            preset=_sample_preset(), results=results,
        )
        loaded = ProjectFile.load(str(path)).results
        for original, expected, restored in zip(results, before, loaded, strict=True):
            np.testing.assert_array_equal(
                restored.inplane_jacobian, original.inplane_jacobian)
            np.testing.assert_allclose(restored.ezz_finite, expected, rtol=1e-6)

    def test_returns_project_data_dataclass(self, tmp_path):
        path = ProjectFile.save(str(tmp_path / "p.dicproj"), preset=_sample_preset())
        data = ProjectFile.load(str(path))
        assert isinstance(data, ProjectData)

    def test_preset_roundtrip(self, tmp_path):
        preset = _sample_preset()
        path = ProjectFile.save(str(tmp_path / "p.dicproj"), preset=preset)
        data = ProjectFile.load(str(path))
        assert data.preset == preset

    def test_source_metadata_roundtrip(self, tmp_path):
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            source_path="/some/path/video.avi",
            source_mode="video",
        )
        data = ProjectFile.load(str(path))
        assert data.source_path == "/some/path/video.avi"
        assert data.source_mode == "video"

    def test_results_roundtrip(self, tmp_path):
        original = _synthetic_results(n=4, rows=6, cols=7)
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=original,
        )
        data = ProjectFile.load(str(path))
        assert data.n_frames == len(original)
        assert len(data.results) == len(original)

        for orig, restored in zip(original, data.results):
            np.testing.assert_array_equal(orig.exx, restored.exx)
            np.testing.assert_array_equal(orig.eyy, restored.eyy)
            np.testing.assert_array_equal(orig.exy, restored.exy)
            np.testing.assert_array_equal(orig.correlation, restored.correlation)
            np.testing.assert_array_equal(orig.u, restored.u)
            np.testing.assert_array_equal(orig.v, restored.v)
            np.testing.assert_array_equal(orig.grid_x, restored.grid_x)
            np.testing.assert_array_equal(orig.grid_y, restored.grid_y)

    def test_no_results_loads_empty_list(self, tmp_path):
        path = ProjectFile.save(str(tmp_path / "p.dicproj"), preset=_sample_preset())
        data = ProjectFile.load(str(path))
        assert data.results == []
        assert data.n_frames == 0

    def test_engine_generated_results_roundtrip(self, tmp_path):
        """Verify round-trip agreement for DICEngine output from synthetic images."""
        rng = np.random.default_rng(42)
        ref = (rng.random((100, 100)) * 255).astype(np.uint8)
        cur = cv2.warpAffine(ref, np.float32([[1, 0, 2], [0, 1, 1]]), (100, 100))

        engine = DICEngine(DICParameters(subset_size=15, step_size=15, search_range=10))
        engine.set_reference_image(ref)
        results = [engine.process_frame(cur)]

        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=results,
        )
        data = ProjectFile.load(str(path))
        assert len(data.results) == 1
        np.testing.assert_array_almost_equal(data.results[0].u, results[0].u)
        np.testing.assert_array_almost_equal(data.results[0].exx, results[0].exx)


# ----------------------------------------------------------
# Error handling
# ----------------------------------------------------------

class TestProjectFileErrors:
    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ProjectFile.load(str(tmp_path / "nonexistent.dicproj"))

    def test_load_invalid_zip_without_project_json_raises(self, tmp_path):
        bad = tmp_path / "bad.dicproj"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("garbage.txt", "hello")
        with pytest.raises(ValueError, match="project.json"):
            ProjectFile.load(str(bad))

    @pytest.mark.parametrize("version", ["1.1", "1.2", "1.9"])
    @pytest.mark.parametrize(
        ("stored_value", "expected_value"),
        [
            (None, None),
            ("grid", "grid"),
            ("icgn_affine", "icgn_affine"),
            ("displacement", "grid"),
        ],
    )
    def test_strain_source_compatibility_is_exact(
        self,
        tmp_path,
        version,
        stored_value,
        expected_value,
    ):
        path = ProjectFile.save(
            str(tmp_path / f"source-{version}-{stored_value}.dicproj"),
            preset=_sample_preset(),
        )

        def mutate(metadata):
            metadata["version"] = version
            if stored_value is None:
                metadata["preset"].pop("strain_source", None)
            else:
                metadata["preset"]["strain_source"] = stored_value

        _rewrite_project_metadata(path, mutate)
        restored = ProjectFile.load(str(path))
        if expected_value is None:
            assert "strain_source" not in restored.preset
        else:
            assert restored.preset["strain_source"] == expected_value

    @pytest.mark.parametrize("version", ["1.1", "1.2", "1.9"])
    def test_unknown_strain_source_is_kept_for_the_window(self, tmp_path, version):
        # The results are still opened; the main window names the value it
        # cannot use instead of the reader refusing the whole project.
        path = ProjectFile.save(
            str(tmp_path / f"unknown-{version}.dicproj"),
            preset=_sample_preset(),
        )

        def mutate(metadata):
            metadata["version"] = version
            metadata["preset"]["strain_source"] = "future_unknown"

        _rewrite_project_metadata(path, mutate)
        restored = ProjectFile.load(str(path))
        assert restored.preset["strain_source"] == "future_unknown"
        assert restored.preset_readable is True

    @pytest.mark.parametrize("stored", [[1, 2], "broken", 5, None])
    def test_settings_that_are_not_a_mapping_open_empty(self, tmp_path, stored):
        path = ProjectFile.save(
            str(tmp_path / "not-a-mapping.dicproj"), preset=_sample_preset(),
        )

        def mutate(metadata):
            metadata["preset"] = stored

        _rewrite_project_metadata(path, mutate)
        restored = ProjectFile.load(str(path))
        assert restored.preset == {}
        assert restored.preset_readable is False

    def test_bundled_logo_is_natively_valid_and_results_are_unchanged(self):
        project_path = REPO_ROOT / "samples" / "SHINARI-Logo-2D.dicproj"
        with zipfile.ZipFile(project_path, "r") as source:
            assert source.namelist() == ["project.json", "results.npz"]
            metadata = json.loads(source.read("project.json").decode("utf-8"))
            results_digest = hashlib.sha256(
                source.read("results.npz")
            ).hexdigest()
        assert metadata["preset"]["strain_source"] == "grid"
        assert results_digest == (
            "e3f3c65c2546c5905ca232fc939113f561da8d9e69c5d5ad2e2be24d0eb6aab1"
        )

        restored = ProjectFile.load(str(project_path))
        assert restored.version == "1.2"
        assert restored.preset["strain_source"] == "grid"
        assert len(restored.results) == 10
        assert restored.source_path == "SHINARI-Logo-2D.tif"


# ----------------------------------------------------------
# Temporal filter cache save/restore
# ----------------------------------------------------------

class TestProjectFileTfilterCache:
    """Round-trip verification for the internally consistent tfilter cache."""

    def _make_tfilter_results(self, raw_results: list[DICResult]) -> list[DICResult]:
        """Build a synthetic filtered DICResult distinguishable from the raw state."""
        rng = np.random.default_rng(99)
        out = []
        for r in raw_results:
            # Make every output-changing field observably different from raw so
            # a loader that silently substitutes raw state cannot pass.
            shape = r.exx.shape
            u = (r.u * 0.75 + 0.125).astype(np.float32)
            v = (r.v * 0.50 - 0.250).astype(np.float32)
            grid_x = (r.grid_x - r.u + u).astype(np.float32)
            grid_y = (r.grid_y - r.v + v).astype(np.float32)
            out.append(DICResult(
                displacements=np.stack([u, v], axis=-1),
                correlation=r.correlation,
                exx=(r.exx * 0.9 + rng.standard_normal(shape).astype(np.float32) * 0.001),
                eyy=(r.eyy * 0.9 + rng.standard_normal(shape).astype(np.float32) * 0.001),
                exy=(r.exy * 0.9 + rng.standard_normal(shape).astype(np.float32) * 0.001),
                grid_x=grid_x,
                grid_y=grid_y,
                backend=r.backend + "+tfilter",
            ))
        return out

    def test_save_omits_tfilter_when_not_provided(self, tmp_path):
        """tfilter.npz is not included in the archive when tfilter_results is not passed."""
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.TFILTER_NAME not in names

    def test_save_includes_tfilter_when_provided(self, tmp_path):
        """tfilter.npz is included in the archive when tfilter_results is passed."""
        raw = _synthetic_results(n=4)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta={"params_key": (True, False, True, 7), "fps": 2000.0},
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.TFILTER_NAME in names

    def test_tfilter_meta_saved_in_project_json(self, tmp_path):
        raw = _synthetic_results(n=3)
        meta = {
            "params_key": [True, False, True, 7, 3.0],
            "fps": 2000.0,
            # A stale caller must not reintroduce the pre-v1.5 description.
            "fields": ["exx", "eyy", "exy"],
            "dtype": "float16",
        }
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta=meta,
        )
        with zipfile.ZipFile(out) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert "tfilter_meta" in payload
        stored_meta = payload["tfilter_meta"]
        assert stored_meta["fps"] == 2000.0
        assert stored_meta["storage_schema"] == "complete_result_state_v1.5"
        assert stored_meta["numeric_dtype"] == "float32"
        assert stored_meta["float32_fields"] == list(
            ProjectFile.TFILTER_BASE_FLOAT32_FIELDS)
        assert stored_meta["boolean_fields"] == []
        assert stored_meta["stored_fields"] == stored_meta["float32_fields"]
        assert stored_meta["correlation_source"] == ProjectFile.RESULTS_NAME
        assert "fields" not in stored_meta
        assert "dtype" not in stored_meta
        assert payload["tfilter_n_frames"] == 3

    def test_tfilter_meta_is_omitted_without_cache_payload(self, tmp_path):
        """Do not advertise a cache in project.json when no tfilter.npz exists."""
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
            tfilter_meta={"params_key": [True]},
        )
        with zipfile.ZipFile(out) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert "tfilter_meta" not in payload
        assert "tfilter_n_frames" not in payload

    def test_tfilter_roundtrip(self, tmp_path):
        """The complete float32 tfilter cache can be restored."""
        raw = _synthetic_results(n=5, rows=8, cols=10)
        tcache = self._make_tfilter_results(raw)
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=tcache,
            tfilter_meta={"params_key": [True, False, False, 5, 3.0]},
        )
        data = ProjectFile.load(str(path))
        assert len(data.tfilter_results) == len(tcache)
        for raw_result, orig, restored in zip(raw, tcache, data.tfilter_results):
            np.testing.assert_array_equal(orig.exx.astype(np.float32), restored.exx)
            np.testing.assert_array_equal(orig.eyy.astype(np.float32), restored.eyy)
            np.testing.assert_array_equal(orig.exy.astype(np.float32), restored.exy)
            np.testing.assert_array_equal(orig.u, restored.u)
            np.testing.assert_array_equal(orig.v, restored.v)
            np.testing.assert_array_equal(orig.grid_x, restored.grid_x)
            np.testing.assert_array_equal(orig.grid_y, restored.grid_y)
            np.testing.assert_array_equal(raw_result.correlation, restored.correlation)

    def test_tfilter_meta_roundtrip(self, tmp_path):
        """tfilter_meta (cache-validity metadata) can be restored."""
        raw = _synthetic_results(n=3)
        meta = {
            "params_key": [True, True, False, 7, 3.0, False, 5],
            "correction_key": [True, 2.0, 2, 2, "outliers_only"],
            "fps": 2000.0,
        }
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta=meta,
        )
        data = ProjectFile.load(str(path))
        # Allow tuple -> list conversion from the JSON round trip
        assert data.tfilter_meta["fps"] == 2000.0
        assert data.tfilter_meta["params_key"] == [True, True, False, 7, 3.0, False, 5]
        assert data.tfilter_meta["correction_key"] == [
            True, 2.0, 2, 2, "outliers_only"
        ]

    def test_tfilter_load_when_no_cache_returns_empty(self, tmp_path):
        """tfilter_results is empty for a file saved without tfilter.npz."""
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
        )
        data = ProjectFile.load(str(path))
        assert data.tfilter_results == []
        assert data.tfilter_meta == {}

    def test_tfilter_size_is_bounded_relative_to_results(self, tmp_path):
        """Complete float32 state stays near the raw-result payload size."""
        raw = _synthetic_results(n=20, rows=30, cols=40)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta={"params_key": [True]},
        )
        with zipfile.ZipFile(out) as zf:
            tinfo = zf.getinfo(ProjectFile.TFILTER_NAME)
            rinfo = zf.getinfo(ProjectFile.RESULTS_NAME)
        # Correlation is not duplicated, but the matching Jacobian is.  Keeping
        # numerical precision is more important than forcing the cache below
        # raw size; guard only against an accidental unbounded duplication.
        assert tinfo.file_size < rinfo.file_size * 1.25, (
            f"tfilter ({tinfo.file_size} B) unexpectedly exceeds "
            f"125% of results ({rinfo.file_size} B)"
        )

    def test_tfilter_dtype_in_zip_is_float32(self, tmp_path):
        """Numerical output in tfilter.npz keeps float32 precision."""
        import io as _io2
        raw = _synthetic_results(n=2)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta={"params_key": [True]},
        )
        with zipfile.ZipFile(out) as zf:
            with np.load(_io2.BytesIO(zf.read(ProjectFile.TFILTER_NAME))) as t:
                assert t["exx"].dtype == np.float32
                assert t["eyy"].dtype == np.float32
                assert t["exy"].dtype == np.float32
                assert t["u"].dtype == np.float32
                assert t["v"].dtype == np.float32
                assert t["grid_x"].dtype == np.float32
                assert t["grid_y"].dtype == np.float32
                assert t["inplane_jacobian"].dtype == np.float32
                assert set(t.files) == set(ProjectFile.TFILTER_BASE_FLOAT32_FIELDS)

    def test_tfilter_restored_dtype_is_float32(self, tmp_path):
        """Restored temporal-filter result fields have float32 dtype."""
        raw = _synthetic_results(n=3)
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            tfilter_results=self._make_tfilter_results(raw),
            tfilter_meta={"params_key": [True]},
        )
        data = ProjectFile.load(str(path))
        for r in data.tfilter_results:
            assert r.exx.dtype == np.float32
            assert r.eyy.dtype == np.float32
            assert r.exy.dtype == np.float32
            assert r.u.dtype == np.float32
            assert r.v.dtype == np.float32
            assert r.grid_x.dtype == np.float32
            assert r.grid_y.dtype == np.float32

    def test_tfilter_frame_mismatch_is_discarded(self, tmp_path):
        """tfilter is discarded when its frame count differs from results."""
        # Create unequal raw-result and cache frame counts
        bad = tmp_path / "mismatch.dicproj"
        raw = _synthetic_results(n=5)
        # Save a project with a shorter temporal-filter cache
        ProjectFile.save(
            str(bad), preset=_sample_preset(), results=raw,
            tfilter_results=self._make_tfilter_results(raw[:2]),  # only 2 frames
            tfilter_meta={"params_key": [True]},
        )
        data = ProjectFile.load(str(bad))
        # tfilter is discarded due to the frame-count mismatch
        assert data.tfilter_results == []
        # raw is restored with 5 frames
        assert len(data.results) == 5

    def test_legacy_strain_only_tfilter_is_discarded(self, tmp_path):
        """Do not combine an old strain-only cache with raw displacement/grid."""
        import io as _io2

        raw = _synthetic_results(n=3)
        tcache = self._make_tfilter_results(raw)
        out = ProjectFile.save(
            str(tmp_path / "legacy_tfilter.dicproj"),
            preset=_sample_preset(), results=raw,
            tfilter_results=tcache,
            tfilter_meta={"params_key": [True]},
        )
        legacy = _io2.BytesIO()
        np.savez_compressed(
            legacy,
            exx=np.stack([r.exx for r in tcache]).astype(np.float16),
            eyy=np.stack([r.eyy for r in tcache]).astype(np.float16),
            exy=np.stack([r.exy for r in tcache]).astype(np.float16),
        )
        with zipfile.ZipFile(out, "r") as zf:
            entries = {name: zf.read(name) for name in zf.namelist()}
        entries[ProjectFile.TFILTER_NAME] = legacy.getvalue()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, payload in entries.items():
                zf.writestr(name, payload)

        data = ProjectFile.load(str(out))
        assert data.tfilter_results == []
        assert data.tfilter_meta == {}
        assert data.tfilter_restore_issue == "legacy_strain_only"
        assert len(data.results) == len(raw)

    def test_version_is_1_10(self, tmp_path):
        """VERSION 1.10 adds optional rematching and corrected cache provenance."""
        assert ProjectFile.VERSION == "1.10"
        execution_meta = {
            "schema_version": 1,
            "requested_mode": "auto",
            "actual_backend": "cpu",
            "cpu_fallback": True,
            "partial_results_published": False,
            "completed": True,
        }
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset={
                **_sample_preset(),
                "gpu_execution_mode": "auto",
                "gpu_execution_meta": execution_meta,
            },
        )
        with zipfile.ZipFile(out) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert payload["version"] == "1.10"
        restored = ProjectFile.load(str(out))
        assert restored.preset["gpu_execution_mode"] == "auto"
        assert restored.preset["gpu_execution_meta"] == execution_meta

    def test_tfilter_affine_provenance_roundtrip(self, tmp_path):
        """Filtered IC-GN gradients survive save/load for measure switching."""
        raw = _synthetic_results(n=3)
        tcache = self._make_tfilter_results(raw)
        for index, (r, t) in enumerate(zip(raw, tcache)):
            shape = r.exx.shape
            values = (
                np.full(shape, 0.1 + 0.1 * index, np.float32),
                np.full(shape, 0.01, np.float32),
                np.full(shape, -0.02, np.float32),
                np.full(shape, 0.03, np.float32),
            )
            for obj in (r, t):
                (obj.affine_dudx, obj.affine_dudy,
                 obj.affine_dvdx, obj.affine_dvdy) = values
                obj.strain_from_affine = True
        path = ProjectFile.save(
            str(tmp_path / "affine_tfilter.dicproj"),
            preset=_sample_preset(), results=raw,
            tfilter_results=tcache, tfilter_meta={"params_key": [True]},
        )
        with zipfile.ZipFile(path) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        stored_meta = payload["tfilter_meta"]
        assert stored_meta["float32_fields"] == [
            *ProjectFile.TFILTER_BASE_FLOAT32_FIELDS,
            *ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS,
        ]
        assert stored_meta["boolean_fields"] == ["strain_from_affine"]
        assert stored_meta["stored_fields"][-1] == "strain_from_affine"
        restored = ProjectFile.load(str(path)).tfilter_results
        assert len(restored) == len(tcache)
        for expected, actual in zip(tcache, restored):
            assert actual.strain_from_affine is True
            for name in ("affine_dudx", "affine_dudy",
                         "affine_dvdx", "affine_dvdy"):
                np.testing.assert_array_equal(
                    getattr(actual, name), getattr(expected, name))

    def test_affine_strain_provenance_roundtrip(self, tmp_path):
        """IC-GN local gradients must survive save/load for measure switching."""
        result = _synthetic_results(1)[0]
        shape = result.exx.shape
        result.affine_dudx = np.full(shape, 0.03)
        result.affine_dudy = np.full(shape, 0.01)
        result.affine_dvdx = np.full(shape, -0.02)
        result.affine_dvdy = np.full(shape, 0.04)
        result.strain_from_affine = True

        out = ProjectFile.save(
            str(tmp_path / "affine.dicproj"),
            preset=_sample_preset(),
            results=[result],
        )
        restored = ProjectFile.load(str(out)).results[0]

        assert restored.strain_from_affine is True
        assert np.array_equal(restored.affine_dudx, result.affine_dudx)
        assert np.array_equal(restored.affine_dudy, result.affine_dudy)
        assert np.array_equal(restored.affine_dvdx, result.affine_dvdx)
        assert np.array_equal(restored.affine_dvdy, result.affine_dvdy)


# ----------------------------------------------------------
# Finite-strain cache (strain.npz, float32) save/restore
# ----------------------------------------------------------

class TestProjectFileStrainCache:
    """Round-trip verification for strain.npz (exx/eyy/exy and Jacobian, float32).

    Both caches store float32 fields. Unlike the temporal-filter state,
    strain.npz is a derived-measure cache of strain and in-plane Jacobian
    fields.
    """

    def _make_strain_results(self, raw_results: list[DICResult]) -> list[DICResult]:
        """Build synthetic float32 strain fields for cache serialization tests."""
        rng = np.random.default_rng(123)
        out = []
        for r in raw_results:
            shape = r.exx.shape
            out.append(DICResult(
                displacements=r.displacements,
                correlation=r.correlation,
                exx=(r.exx * 0.5 + rng.standard_normal(shape).astype(np.float32) * 0.01).astype(np.float32),
                eyy=(r.eyy * 0.5 + rng.standard_normal(shape).astype(np.float32) * 0.01).astype(np.float32),
                exy=(r.exy * 0.5 + rng.standard_normal(shape).astype(np.float32) * 0.01).astype(np.float32),
                grid_x=r.grid_x,
                grid_y=r.grid_y,
                backend=r.backend + "+strain",
            ))
        return out

    def _strain_meta(self, n_frames: int) -> dict:
        # params_key = [step, sigma, strain_window, disp_reg_lambda]
        return {
            "measure": "green_lagrange",
            "params_key": [10, 0.0, 1, 0.0],
            "n_frames": n_frames,
            "fields": ["exx", "eyy", "exy"],
            "dtype": "float32",
        }

    def test_save_omits_strain_when_not_provided(self, tmp_path):
        """strain.npz is not included in the archive when strain_results is not passed."""
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.STRAIN_NAME not in names

    def test_save_includes_strain_when_provided(self, tmp_path):
        """strain.npz is included in the archive when strain_results is passed."""
        raw = _synthetic_results(n=4)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            strain_results=self._make_strain_results(raw),
            strain_meta=self._strain_meta(4),
        )
        with zipfile.ZipFile(out) as zf:
            names = set(zf.namelist())
        assert ProjectFile.STRAIN_NAME in names

    def test_strain_meta_saved_in_project_json(self, tmp_path):
        raw = _synthetic_results(n=3)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            strain_results=self._make_strain_results(raw),
            strain_meta=self._strain_meta(3),
        )
        with zipfile.ZipFile(out) as zf:
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert "strain_meta" in payload
        assert payload["strain_meta"]["measure"] == "green_lagrange"
        assert payload["strain_meta"]["params_key"] == [10, 0.0, 1, 0.0]
        assert payload["strain_n_frames"] == 3

    def test_strain_roundtrip(self, tmp_path):
        """Restored strain components agree to six decimal places."""
        raw = _synthetic_results(n=5, rows=8, cols=10)
        scache = self._make_strain_results(raw)
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            strain_results=scache,
            strain_meta=self._strain_meta(5),
        )
        data = ProjectFile.load(str(path))
        assert len(data.strain_results) == len(scache)
        for orig, restored in zip(scache, data.strain_results):
            np.testing.assert_array_almost_equal(orig.exx, restored.exx, decimal=6)
            np.testing.assert_array_almost_equal(orig.eyy, restored.eyy, decimal=6)
            np.testing.assert_array_almost_equal(orig.exy, restored.exy, decimal=6)
        assert data.strain_meta["measure"] == "green_lagrange"

    def test_strain_dtype_in_zip_is_float32(self, tmp_path):
        """The dtype inside strain.npz is float32 (regression guard against float16)."""
        import io as _io2
        raw = _synthetic_results(n=2)
        out = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            strain_results=self._make_strain_results(raw),
            strain_meta=self._strain_meta(2),
        )
        with zipfile.ZipFile(out) as zf:
            with np.load(_io2.BytesIO(zf.read(ProjectFile.STRAIN_NAME))) as s:
                assert s["exx"].dtype == np.float32
                assert s["eyy"].dtype == np.float32
                assert s["exy"].dtype == np.float32

    def test_strain_restored_dtype_is_float32(self, tmp_path):
        raw = _synthetic_results(n=3)
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=raw,
            strain_results=self._make_strain_results(raw),
            strain_meta=self._strain_meta(3),
        )
        data = ProjectFile.load(str(path))
        for r in data.strain_results:
            assert r.exx.dtype == np.float32
            assert r.eyy.dtype == np.float32
            assert r.exy.dtype == np.float32

    def test_strain_frame_mismatch_is_discarded(self, tmp_path):
        """strain is discarded when its frame count differs from results."""
        bad = tmp_path / "mismatch.dicproj"
        raw = _synthetic_results(n=5)
        ProjectFile.save(
            str(bad), preset=_sample_preset(), results=raw,
            strain_results=self._make_strain_results(raw[:2]),   # only 2 frames
            strain_meta=self._strain_meta(2),
        )
        data = ProjectFile.load(str(bad))
        assert data.strain_results == []      # discarded due to frame-count mismatch
        assert data.strain_meta == {}
        assert len(data.results) == 5

    def test_strain_load_when_no_cache_returns_empty(self, tmp_path):
        """strain_results / strain_meta are empty for a file saved without strain.npz."""
        path = ProjectFile.save(
            str(tmp_path / "p.dicproj"),
            preset=_sample_preset(),
            results=_synthetic_results(),
        )
        data = ProjectFile.load(str(path))
        assert data.strain_results == []
        assert data.strain_meta == {}

    def test_project_without_strain_cache_loads(self, tmp_path):
        """Load a project saved without strain.npz or strain_meta."""
        raw = _synthetic_results(n=3)
        path = ProjectFile.save(
            str(tmp_path / "old.dicproj"),
            preset=_sample_preset(),
            results=raw,
        )
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            payload = json.loads(zf.read(ProjectFile.PROJECT_NAME).decode("utf-8"))
        assert ProjectFile.STRAIN_NAME not in names
        assert "strain_meta" not in payload
        # Load succeeds without raising; strain is empty and results are restored
        data = ProjectFile.load(str(path))
        assert data.strain_results == []
        assert len(data.results) == 3


# ----------------------------------------------------------
# Atomic save (temp -> os.replace)
# ----------------------------------------------------------

class TestProjectFileAtomicSave:
    """Check existing-file preservation after a simulated array-write failure."""

    def test_save_preserves_existing_file_on_array_write_failure(self, tmp_path, monkeypatch):
        path = tmp_path / "p.dicproj"
        # 1) First save normally to create the existing file
        ProjectFile.save(str(path), preset=_sample_preset(), results=_synthetic_results(n=3))
        original_bytes = path.read_bytes()

        # 2) Attempt to overwrite with different content, but raise an exception mid-save (during npz write)
        raw2 = _synthetic_results(n=5)
        import src.core.io_handler as io_mod

        def _boom(*args, **kwargs):
            raise RuntimeError("disk full (simulated)")

        monkeypatch.setattr(io_mod, "_write_project_npy", _boom)
        with pytest.raises(RuntimeError):
            ProjectFile.save(str(path), preset=_sample_preset(), results=raw2)

        # 3) The existing file is untouched (still readable with the old 3 frames)
        assert path.read_bytes() == original_bytes
        monkeypatch.undo()
        data = ProjectFile.load(str(path))
        assert len(data.results) == 3

        # 4) No leftover temp file
        assert not list(tmp_path.glob(".shinari-export-*.tmp*"))

    def test_save_overwrites_existing_file_and_removes_temp(self, tmp_path):
        """On success, the existing file is replaced with the new content and no temp file remains."""
        path = tmp_path / "p.dicproj"
        ProjectFile.save(str(path), preset=_sample_preset(), results=_synthetic_results(n=3))
        ProjectFile.save(str(path), preset=_sample_preset(), results=_synthetic_results(n=7))
        data = ProjectFile.load(str(path))
        assert len(data.results) == 7
        assert not list(tmp_path.glob(".shinari-export-*.tmp*"))


# Analysis references are optional additions to the existing reference member.
def test_reference_npz_two_arrays(tmp_path, monkeypatch):
    import io

    display = np.arange(2000, dtype=np.uint8).reshape(40, 50)
    analysis = np.linspace(2.2, 3.4, 2000, dtype=np.float32).reshape(40, 50)
    # Saving each NPY independently must retain the bounded streaming route.
    with monkeypatch.context() as patch:
        def reject_stack(*args, **kwargs):
            raise AssertionError("save must not stack the reference images")
        patch.setattr(np, "stack", reject_stack)
        path = ProjectFile.save(
            str(tmp_path / "two.dicproj"), preset={},
            reference_frame=display, analysis_reference_frame=analysis,
        )
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.REFERENCE_NAME))) as arrays:
            assert set(arrays.files) == {"reference_frame", "analysis_reference_frame"}
    data = ProjectFile.load(str(path))
    assert data.reference_frame.dtype == np.uint8
    assert data.analysis_reference_frame.dtype == np.float32
    np.testing.assert_array_equal(data.reference_frame, display)
    np.testing.assert_array_equal(data.analysis_reference_frame, analysis)


def test_reference_npz_single_array_unchanged(tmp_path):
    import io

    display = np.zeros((40, 50), dtype=np.uint8)
    path = ProjectFile.save(str(tmp_path / "single.dicproj"), preset={}, reference_frame=display)
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.REFERENCE_NAME))) as arrays:
            assert set(arrays.files) == {"reference_frame"}
    assert ProjectFile.load(str(path)).analysis_reference_frame is None


@pytest.mark.parametrize("display", [None, np.zeros((40, 50), dtype=np.uint8)])
def test_reference_npz_rejects_size_mismatch(tmp_path, display):
    path = ProjectFile.save(str(tmp_path / "existing.dicproj"), preset={"original": True})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        ProjectFile.save(
            str(path), preset={}, reference_frame=display,
            analysis_reference_frame=np.ones((40, 51), dtype=np.float32),
        )
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("invalid", [np.array(1), np.empty((0, 50)), np.ones((40, 50), dtype=object)])
def test_invalid_analysis_reference_does_not_discard_display_reference(tmp_path, invalid, caplog):
    import io

    display = np.arange(2000, dtype=np.uint8).reshape(40, 50)
    path = ProjectFile.save(str(tmp_path / "invalid.dicproj"), preset={}, reference_frame=display)
    with zipfile.ZipFile(path) as archive:
        members = [(info, archive.read(info.filename)) for info in archive.infolist()]
    replacement = io.BytesIO()
    np.savez_compressed(replacement, reference_frame=display, analysis_reference_frame=invalid)
    with zipfile.ZipFile(path, "w") as archive:
        for info, payload in members:
            archive.writestr(info, replacement.getvalue() if info.filename == ProjectFile.REFERENCE_NAME else payload)
    data = ProjectFile.load(str(path))
    np.testing.assert_array_equal(data.reference_frame, display)
    assert data.analysis_reference_frame is None
    assert "analysis_reference_frame" in caplog.text


@pytest.mark.parametrize("cache_kind", ["tfilter", "temporal_integration"])
@pytest.mark.parametrize("failure_stage", ["archive_read", "second_result"])
def test_cache_memory_error_preserves_project_and_discards_partial_cache(
    tmp_path, monkeypatch, caplog, cache_kind, failure_stage,
):
    """Optional caches must not make the saved raw analysis inaccessible."""
    import src.core.io_handler as project_io

    raw = _synthetic_results(n=3)
    cached = TestProjectFileTfilterCache()._make_tfilter_results(raw)
    path = ProjectFile.save(
        str(tmp_path / "cache_memory_error.dicproj"),
        preset=_sample_preset(), results=raw,
        tfilter_results=cached, tfilter_meta={"params_key": [True]},
        temporal_integration_results=cached,
        temporal_integration_meta={"params_key": [True]},
    )
    before = Path(path).read_bytes()
    member = (ProjectFile.TFILTER_NAME if cache_kind == "tfilter"
              else ProjectFile.TEMPORAL_INTEGRATION_NAME)
    suffix = "+tfilter" if cache_kind == "tfilter" else "+temporal_p"
    injected = []
    if failure_stage == "archive_read":
        original_read = zipfile.ZipFile.read

        def read_with_memory_error(archive, name, *args, **kwargs):
            if name == member:
                injected.append(name)
                raise MemoryError("simulated optional-cache allocation failure")
            return original_read(archive, name, *args, **kwargs)

        monkeypatch.setattr(zipfile.ZipFile, "read", read_with_memory_error)
    else:
        original_result = project_io.DICResult

        def result_with_memory_error(*args, **kwargs):
            if str(kwargs.get("backend", "")).endswith(suffix):
                injected.append(kwargs["backend"])
                if len(injected) == 2:
                    raise MemoryError("simulated partial-cache allocation failure")
            return original_result(*args, **kwargs)

        monkeypatch.setattr(project_io, "DICResult", result_with_memory_error)

    with caplog.at_level("WARNING", logger="src.core.io_handler"):
        restored = ProjectFile.load(str(path))
    assert len(injected) == (1 if failure_stage == "archive_read" else 2)
    assert len(restored.results) == len(raw)
    for expected, actual in zip(raw, restored.results):
        for field in ("displacements", "correlation", "exx", "eyy", "exy",
                      "grid_x", "grid_y", "inplane_jacobian"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert restored.preset == _sample_preset()
    assert getattr(restored, cache_kind + "_results") == []
    assert getattr(restored, cache_kind + "_meta") == {}
    other = "temporal_integration" if cache_kind == "tfilter" else "tfilter"
    assert len(getattr(restored, other + "_results")) == len(cached)
    assert getattr(restored, other + "_meta")["params_key"] == [True]
    assert restored.tfilter_restore_issue == ""
    expected_message = ("Failed to restore tfilter cache:" if cache_kind == "tfilter"
                        else "Failed to restore temporal integration cache:")
    warnings = [r for r in caplog.records if r.name == "src.core.io_handler"
                and r.getMessage().startswith(expected_message)]
    assert len(warnings) == 1
    assert "allocation failure" in warnings[0].getMessage()
    assert Path(path).read_bytes() == before
