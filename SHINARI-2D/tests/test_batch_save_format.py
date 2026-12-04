"""Test batch project saving, metadata, and output filtering."""

from __future__ import annotations

import os
from pathlib import Path

# Default to the offscreen Qt platform when no platform is configured.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest


def test_batch_video_count_tolerance_rejects_only_empty_or_excess():
    from src.gui.batch_panel import _completed_frame_count_warning

    class _EstimatedVideoLoader:
        frame_count_is_exact = False

    loader = _EstimatedVideoLoader()
    assert _completed_frame_count_warning(loader, 2, 3)
    assert _completed_frame_count_warning(loader, 1, 3)
    assert _completed_frame_count_warning(loader, 0, 1) is None
    assert _completed_frame_count_warning(loader, 0, 0) is None
    assert _completed_frame_count_warning(loader, 4, 3) is None

    class _ExactImageLoader:
        frame_count_is_exact = True

    exact_loader = _ExactImageLoader()
    assert _completed_frame_count_warning(exact_loader, 3, 3) == ""
    assert _completed_frame_count_warning(exact_loader, 2, 3) is None


# ----------------------------------------------------------
# Generate synthetic TIF sequences for batch save/load tests
# ----------------------------------------------------------

def _make_tif_folder(tmp_path: Path, n_frames: int = 4, size: int = 64) -> Path:
    """Write a sequentially numbered TIF series (`Img000000.tif` style) into a
    subfolder and return it.

    Consecutive frames are translated by 0.5 px horizontally and 0.3 px
    vertically.
    """
    folder = tmp_path / "tif_seq"
    folder.mkdir()
    rng = np.random.default_rng(123)
    base = (rng.random((size, size)) * 255).astype(np.uint8)
    for i in range(n_frames):
        M = np.float32([[1, 0, i * 0.5], [0, 1, i * 0.3]])
        img = cv2.warpAffine(base, M, (size, size))
        cv2.imwrite(str(folder / f"Img{i:06d}.tif"), img)
    return folder


def _make_mudic_translation_folder(tmp_path: Path) -> Path:
    """Write a two-frame coarse-speckle sequence with a known translation."""

    size = 300
    folder = tmp_path / "mudic_tif_seq"
    folder.mkdir()
    rng = np.random.default_rng(827)
    base = np.zeros((size, size), dtype=np.float64)
    n_dots = int(size * size / 40)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    base[ys, xs] = 255.0
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = np.rint(base / base.max() * 255.0).astype(np.uint8)
    moved = cv2.warpAffine(
        base,
        np.float32([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]]),
        (size, size),
        flags=cv2.INTER_CUBIC,
    )
    assert cv2.imwrite(str(folder / "Img000000.tif"), base)
    assert cv2.imwrite(str(folder / "Img000001.tif"), moved)
    return folder


def _make_mudic_biaxial_folder(tmp_path: Path) -> Path:
    """Write a two-frame coarse-speckle sequence with known biaxial stretch."""

    size = 300
    folder = tmp_path / "mudic_biaxial_tif_seq"
    folder.mkdir()
    rng = np.random.default_rng(828)
    base = np.zeros((size, size), dtype=np.float64)
    n_dots = int(size * size / 40)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    base[ys, xs] = 255.0
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = np.rint(base / base.max() * 255.0).astype(np.uint8)
    deformed = cv2.warpAffine(
        base,
        np.float32([[1.02, 0.0, 0.0], [0.0, 1.01, 0.0]]),
        (size, size),
        flags=cv2.INTER_CUBIC,
    )
    assert cv2.imwrite(str(folder / "Img000000.tif"), base)
    assert cv2.imwrite(str(folder / "Img000001.tif"), deformed)
    return folder


# ----------------------------------------------------------
# Regression test body
# ----------------------------------------------------------

class TestBatchSaveFormat:
    """Verify that the batch save format can be opened via the single-run path (round trip)."""

    def test_batch_output_loadable_by_projectfile(self, tmp_path):
        """The output of `_run_one_job_in_subprocess` can be opened by `ProjectFile.load`.

        """
        from src.gui.batch_panel import _run_one_job_in_subprocess
        from src.core.io_handler import ProjectFile

        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        save_root = tmp_path / "out"

        job_dict = {
            "path": str(folder),
            "n_source_frames": 4,
            "start_frame": 0,
            "end_frame": 4,
            "step": 1,
            "fps": 30.0,
        }
        # Use a subset and step that form a grid in the 64x64 input image.
        params_dict = {
            "method": "TplMatch",
            "subset_size": 15,
            "step_size": 8,
            "search_range": 5,
            "update_reference": False,
        }

        result = _run_one_job_in_subprocess(
            job_dict,
            params_dict,
            str(save_root),
            None,    # csv_root
            False,   # export_strain
            False,   # export_displacement
            None,    # ref_config_dict
            1,       # cv2_threads
        )
        assert result["status"] == "ok", f"job failed: {result.get('message')}"

        project_path = Path(result["project_dir"])
        assert project_path.exists(), f"output does not exist: {project_path}"

        # The point of this test is that it can be opened with the same
        # loader used for the single-run path.
        data = ProjectFile.load(str(project_path))
        assert data.n_frames > 0
        assert len(data.results) > 0
        # source_path / source_mode should be recorded
        assert data.source_path
        assert data.source_mode == "folder"

    def test_real_mudic_batch_round_trip_preserves_known_translation(
        self, tmp_path,
    ):
        """Run installed muDIC through batch save/load, without a fake backend."""

        pytest.importorskip("muDIC")
        from src.core.io_handler import ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        folder = _make_mudic_translation_folder(tmp_path)
        result = _run_one_job_in_subprocess(
            {
                "path": str(folder),
                "n_source_frames": 2,
                "start_frame": 0,
                "end_frame": 2,
                "step": 1,
                "fps": 30.0,
            },
            {
                "method": "muDIC",
                "n_elements_x": 6,
                "n_elements_y": 6,
                "b_spline_order": 2,
                "mudic_seed": 5,
                "mudic_max_iter": 60,
                "mudic_tol": 1.0e-7,
                "update_reference": False,
                "extra": {"strain_measure": "engineering"},
            },
            str(tmp_path / "mudic_out"),
            None,
            False,
            False,
            None,
            1,
            roi=(50, 50, 200, 200),
        )

        assert result["status"] == "ok", result.get("message")
        assert result["n_frames"] == 1
        project = ProjectFile.load(result["project_dir"])
        assert project.preset["method"] == "muDIC"
        assert project.preset["analysis_strain_measure"] == "engineering"
        assert len(project.results) == 1

        restored = project.results[0]
        interior = np.s_[1:-1, 1:-1]
        assert float(np.nanmean(restored.u[interior])) == pytest.approx(
            2.0, abs=0.15
        )
        assert float(np.nanmean(restored.v[interior])) == pytest.approx(
            1.0, abs=0.15
        )
        assert float(np.nanmean(restored.exx[interior])) == pytest.approx(
            0.0, abs=0.003
        )
        assert float(np.nanmean(restored.eyy[interior])) == pytest.approx(
            0.0, abs=0.003
        )
        assert float(np.nanmean(restored.exy[interior])) == pytest.approx(
            0.0, abs=0.003
        )
        # ProjectFile normalizes every restored backend to the persisted
        # analysis-method name; the B-spline provenance is carried separately
        # by strain_from_affine and the four analytical-gradient arrays.
        # Verify the stored engineering measure from the retained
        # displacement gradients, without tightening the image-analysis tolerance.
        du, dv = restored.affine_dudx, restored.affine_dvdy
        uy, vx = restored.affine_dudy, restored.affine_dvdx
        np.testing.assert_allclose(restored.exx, du, rtol=1e-6, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(restored.eyy, dv, rtol=1e-6, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(restored.exy, 0.5 * (uy + vx), rtol=1e-6, atol=1e-8, equal_nan=True)
        assert restored.backend == "muDIC"
        assert restored.strain_from_affine is True
        for name in (
            "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
        ):
            value = getattr(restored, name)
            assert value is not None
            assert np.asarray(value).shape == restored.u.shape

    def test_real_mudic_batch_round_trip_preserves_green_lagrange_strain(
        self, tmp_path,
    ):
        """Check saved muDIC strain values and analytical-gradient metadata."""

        pytest.importorskip("muDIC")
        from src.core.io_handler import ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        folder = _make_mudic_biaxial_folder(tmp_path)
        measure = "green_lagrange"
        result = _run_one_job_in_subprocess(
            {
                "path": str(folder),
                "n_source_frames": 2,
                "start_frame": 0,
                "end_frame": 2,
                "step": 1,
                "fps": 30.0,
            },
            {
                "method": "muDIC",
                "n_elements_x": 6,
                "n_elements_y": 6,
                "b_spline_order": 2,
                "mudic_seed": 5,
                "mudic_max_iter": 60,
                "mudic_tol": 1.0e-7,
                "update_reference": False,
                "extra": {"strain_measure": measure},
            },
            str(tmp_path / "mudic_gl_out"),
            None,
            False,
            False,
            None,
            1,
            roi=(50, 50, 200, 200),
            extra_preset={"strain_measure": measure},
        )

        assert result["status"] == "ok", result.get("message")
        project = ProjectFile.load(result["project_dir"])
        assert project.preset["analysis_strain_measure"] == measure
        assert project.preset["strain_measure"] == measure
        assert len(project.results) == 1

        restored = project.results[0]
        interior = np.s_[1:-1, 1:-1]
        assert float(np.nanmean(restored.exx[interior])) == pytest.approx(
            0.5 * (1.02 ** 2 - 1.0), abs=0.002
        )
        assert float(np.nanmean(restored.eyy[interior])) == pytest.approx(
            0.5 * (1.01 ** 2 - 1.0), abs=0.002
        )
        assert float(np.nanmean(restored.exy[interior])) == pytest.approx(
            0.0, abs=0.002
        )
        # Verify the stored measure from retained displacement gradients,
        # without tightening the image-analysis error tolerance.
        du, dv = restored.affine_dudx, restored.affine_dvdy
        uy, vx = restored.affine_dudy, restored.affine_dvdx
        np.testing.assert_allclose(restored.exx, du + 0.5 * (du**2 + vx**2), rtol=1e-6, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(restored.eyy, dv + 0.5 * (uy**2 + dv**2), rtol=1e-6, atol=1e-8, equal_nan=True)
        assert restored.backend == "muDIC"
        assert restored.strain_from_affine is True
        for name in (
            "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
        ):
            value = getattr(restored, name)
            assert value is not None
            assert np.asarray(value).shape == restored.u.shape

    def test_parallel_job_rejects_loader_shorter_than_declared(
        self, tmp_path, monkeypatch,
    ):
        from src.core.io_handler import ImageLoader, ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        folder = tmp_path / "short-sequence"
        folder.mkdir()
        rng = np.random.default_rng(44)
        frames = [
            (rng.random((64, 64)) * 255).astype(np.uint8)
            for _ in range(3)
        ]

        class _ShortLoader:
            def total_frames(self):
                return 4

            def frames(self):
                # The first frame is consumed as the reference, leaving only
                # two targets; the declared four frames imply three targets.
                return iter(frames)

        monkeypatch.setattr(
            ImageLoader, "from_folder", lambda *_args, **_kwargs: _ShortLoader()
        )
        monkeypatch.setattr(
            ProjectFile,
            "save",
            lambda *_args, **_kwargs: pytest.fail(
                "a short result sequence was published"
            ),
        )

        result = _run_one_job_in_subprocess(
            {
                "path": str(folder),
                "n_source_frames": 4,
                "start_frame": 0,
                "end_frame": 4,
                "step": 1,
                "fps": 30.0,
            },
            {
                "method": "TplMatch",
                "subset_size": 15,
                "step_size": 8,
                "search_range": 5,
                "update_reference": False,
            },
            str(tmp_path / "out"),
            None,
            False,
            False,
            None,
            1,
        )

        assert result["status"] == "failed"
        assert "解析画像の数が予定と一致しない" in result["message"]
        assert not list((tmp_path / "out").glob("*.dicproj"))

    def test_parallel_video_job_keeps_naturally_decoded_prefix(
        self, tmp_path, monkeypatch,
    ):
        from src.core.io_handler import ImageLoader, ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        video = tmp_path / "short-video.avi"
        video.write_bytes(b"test placeholder")
        rng = np.random.default_rng(45)
        frames = [
            (rng.random((64, 64)) * 255).astype(np.uint8)
            for _ in range(3)
        ]

        class _EstimatedVideoLoader:
            frame_count_is_exact = False

            def total_frames(self):
                return 4

            def frames(self):
                # Reference + two targets; metadata advertises one extra target.
                return iter(frames)

        monkeypatch.setattr(
            ImageLoader,
            "from_video",
            lambda *_args, **_kwargs: _EstimatedVideoLoader(),
        )

        result = _run_one_job_in_subprocess(
            {
                "path": str(video),
                "n_source_frames": 4,
                "start_frame": 0,
                "end_frame": 4,
                "step": 1,
                "fps": 30.0,
            },
            {
                "method": "TplMatch",
                "subset_size": 15,
                "step_size": 8,
                "search_range": 5,
                "update_reference": False,
            },
            str(tmp_path / "video-out"),
            None,
            False,
            False,
            None,
            1,
        )

        assert result["status"] == "ok", result.get("message")
        assert result["n_frames"] == 2
        assert result["expected_frames"] == 3
        assert "最終フレーム番号" in result["warning"]
        project = ProjectFile.load(result["project_dir"])
        assert len(project.results) == 2
        meta = project.preset["gpu_execution_meta"]
        assert meta["frame_count_is_estimate"] is True
        assert meta["frame_count_shortfall"] == 1
        assert meta["partial_results_published"] is True

    @pytest.mark.parametrize("stop_after_first", [False, True])
    def test_serial_video_job_keeps_naturally_decoded_prefix(
        self, tmp_path, monkeypatch, stop_after_first,
    ):
        from src.core.dic_engine import DICParameters
        from src.core.io_handler import ImageLoader, ProjectFile
        from src.gui import batch_panel

        video = tmp_path / "serial-short-video.avi"
        video.write_bytes(b"test placeholder")
        rng = np.random.default_rng(46)
        frames = [
            (rng.random((64, 64)) * 255).astype(np.uint8)
            for _ in range(3)
        ]

        class _EstimatedVideoLoader:
            frame_count_is_exact = False

            def total_frames(self):
                return 4

            def frames(self):
                return iter(frames)

        monkeypatch.setattr(
            ImageLoader,
            "from_video",
            lambda *_args, **_kwargs: _EstimatedVideoLoader(),
        )
        save_root = tmp_path / "serial-video-out"
        thread = batch_panel.BatchAnalysisThread(
            jobs=[batch_panel.BatchJob(
                path=video,
                fps=30.0,
                start_frame=0,
                end_frame=4,
                step=1,
                n_source_frames=4,
            ) for _ in range(2 if stop_after_first else 1)],
            params=DICParameters(
                method="TplMatch",
                subset_size=15,
                step_size=8,
                search_range=5,
                update_reference=False,
            ),
            save_root=save_root,
            max_workers=1,
        )
        warnings = []
        errors = []
        thread.job_warning.connect(lambda _idx, message: warnings.append(message))
        thread.job_error.connect(lambda _idx, message: errors.append(message))
        if stop_after_first:
            thread.job_finished.connect(lambda _idx, _path: thread.stop())

        thread._run_serial()

        assert errors == []
        assert len(warnings) == 1
        assert "最終フレーム番号" in warnings[0]
        outputs = list(save_root.glob("*.dicproj"))
        assert len(outputs) == 1
        project = ProjectFile.load(str(outputs[0]))
        assert len(project.results) == 2
        meta = project.preset["gpu_execution_meta"]
        assert meta["frame_count_shortfall"] == 1
        assert meta["partial_results_published"] is True
        assert thread._terminal_processed_frames == 2
        assert thread._terminal_expected_frames == (6 if stop_after_first else 3)
        assert thread._terminal_cancelled is stop_after_first
        assert thread._terminal_summary == (1, 2 if stop_after_first else 1)

    def test_serial_gpu_job_saves_large_video_shortfall_with_warning(
        self, tmp_path, monkeypatch,
    ):
        from types import SimpleNamespace

        from src.core.dic_engine import DICParameters, DICResult
        from src.core.gpu_execution import GPUExecutionPlan
        from src.core.io_handler import ImageLoader, ProjectFile
        from src.gui import batch_panel

        video = tmp_path / "serial-gpu-short-video.avi"
        video.write_bytes(b"test placeholder")
        rng = np.random.default_rng(47)
        frames = [
            (rng.random((64, 64)) * 255).astype(np.uint8)
            for _ in range(2)
        ]

        class _EstimatedVideoLoader:
            frame_count_is_exact = False

            def total_frames(self):
                return 4

            def frames(self):
                # One reference plus one target, while metadata advertises
                # three targets: two missing frames are published with a warning.
                return iter(frames)

        zeros = np.zeros((1, 1), dtype=np.float32)
        result = DICResult(
            displacements=np.zeros((1, 1, 2), dtype=np.float32),
            correlation=np.ones((1, 1), dtype=np.float32),
            exx=zeros.copy(),
            eyy=zeros.copy(),
            exy=zeros.copy(),
            grid_x=zeros.copy(),
            grid_y=zeros.copy(),
            backend="test-gpu",
        )
        plan = GPUExecutionPlan(
            requested_mode="auto",
            backend="gpu",
            reason="ready",
            reason_code="gpu_preflight_ready",
            frame_count=3,
        )
        monkeypatch.setattr(
            ImageLoader,
            "from_video",
            lambda *_args, **_kwargs: _EstimatedVideoLoader(),
        )
        monkeypatch.setattr(
            "src.core.gpu_execution.plan_gpu_execution",
            lambda *_args, **_kwargs: plan,
        )
        monkeypatch.setattr(
            "src.core.gpu_execution.execute_frame_sequence",
            lambda *_args, **_kwargs: SimpleNamespace(
                results=[result],
                execution_meta={
                    "actual_backend": "gpu",
                    "completed": True,
                    "processed_frames": 1,
                },
            ),
        )
        save_root = tmp_path / "serial-gpu-video-out"
        thread = batch_panel.BatchAnalysisThread(
            jobs=[batch_panel.BatchJob(
                path=video,
                fps=30.0,
                start_frame=0,
                end_frame=4,
                step=1,
                n_source_frames=4,
            )],
            params=DICParameters(
                method="TplMatch",
                subset_size=15,
                step_size=8,
                search_range=5,
                update_reference=False,
            ),
            save_root=save_root,
            max_workers=1,
        )
        warnings = []
        errors = []
        thread.job_warning.connect(lambda _idx, message: warnings.append(message))
        thread.job_error.connect(lambda _idx, message: errors.append(message))

        thread._run_serial()

        assert errors == []
        assert len(warnings) == 1
        assert "2枚少なく" in warnings[0]
        outputs = list(save_root.glob("*.dicproj"))
        assert len(outputs) == 1
        project = ProjectFile.load(str(outputs[0]))
        assert len(project.results) == 1
        meta = project.preset["gpu_execution_meta"]
        assert meta["frame_count_shortfall"] == 2
        assert meta["partial_results_published"] is True

    def test_batch_output_is_single_file_with_dicproj_extension(self, tmp_path):
        """Check that batch output is a file with the `.dicproj` extension."""
        from src.gui.batch_panel import _run_one_job_in_subprocess

        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        save_root = tmp_path / "out"

        result = _run_one_job_in_subprocess(
            {
                "path": str(folder),
                "n_source_frames": 4,
                "start_frame": 0,
                "end_frame": 4,
                "step": 1,
                "fps": 30.0,
            },
            {
                "method": "TplMatch",
                "subset_size": 15,
                "step_size": 8,
                "search_range": 5,
                "update_reference": False,
            },
            str(save_root),
            None, False, False, None, 1,
        )
        assert result["status"] == "ok", f"job failed: {result.get('message')}"

        project_path = Path(result["project_dir"])
        assert project_path.is_file(), (
            f"a folder output would be invalid because it cannot be opened via the single-run path: {project_path}"
        )
        assert project_path.suffix == ".dicproj"

    def test_batch_preset_contains_dic_parameters(self, tmp_path):
        """The preset inside the batch output's `project.json` contains DIC parameters.

        The single-run GUI's load path restores GUI values from the
        `preset` key, so at minimum the DIC parameters (method, subset_size,
        step_size, etc.) must be saved as part of the preset.
        """
        from src.gui.batch_panel import _run_one_job_in_subprocess
        from src.core.io_handler import ProjectFile

        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        save_root = tmp_path / "out"

        params_dict = {
            "method": "TplMatch",
            "subset_size": 15,
            "step_size": 8,
            "search_range": 5,
            "update_reference": False,
        }

        result = _run_one_job_in_subprocess(
            {
                "path": str(folder),
                "n_source_frames": 4,
                "start_frame": 0,
                "end_frame": 4,
                "step": 1,
                "fps": 30.0,
            },
            params_dict,
            str(save_root),
            None, False, False, None, 1,
        )
        assert result["status"] == "ok", f"job failed: {result.get('message')}"

        data = ProjectFile.load(str(result["project_dir"]))
        # Saved with the same preset schema as the single-run GUI
        assert data.preset.get("method") == "TplMatch"
        assert int(data.preset.get("subset_size", -1)) == 15
        assert int(data.preset.get("step_size", -1)) == 8
        # fps is taken from the job
        assert float(data.preset.get("fps", 0.0)) == pytest.approx(30.0)
        execution_meta = data.preset["gpu_execution_meta"]
        assert execution_meta["requested_mode"] == "cpu"
        assert execution_meta["actual_backend"] == "cpu"
        assert execution_meta["gpu_attempted"] is False
        assert execution_meta["completed"] is True

    def test_parent_cpu_plan_prevents_gpu_reprobe_in_each_parallel_child(
        self, tmp_path, monkeypatch,
    ):
        """Call two jobs directly with a parent CPU plan and reject replanning."""
        from src.core import gpu_execution
        from src.core.io_handler import ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        def unexpected_reprobe(*_args, **_kwargs):
            pytest.fail("a parallel child repeated the parent GPU preflight")

        monkeypatch.setattr(
            gpu_execution, "plan_gpu_execution", unexpected_reprobe,
        )
        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        params_dict = {
            "method": "TplMatch",
            "subset_size": 15,
            "step_size": 8,
            "search_range": 5,
            "update_reference": False,
            "extra": {
                "gpu_execution": {
                    "schema_version": 1,
                    "mode": "auto",
                    "numerical_mode": "fast",
                    "fused_threads": 512,
                },
            },
        }
        parent_plan = {
            "requested_mode": "auto",
            "backend": "cpu",
            "reason": "GPU runtime unavailable",
            "reason_code": "runtime_unavailable",
        }

        for index in range(2):
            result = _run_one_job_in_subprocess(
                {
                    "path": str(folder),
                    "output_basename": f"parallel_{index}",
                    "n_source_frames": 4,
                    "start_frame": 0,
                    "end_frame": 4,
                    "step": 1,
                    "fps": 30.0,
                },
                params_dict,
                str(tmp_path / "out"),
                None,
                False,
                False,
                None,
                1,
                parent_execution_plan=parent_plan,
            )
            assert result["status"] == "ok", result.get("message")
            metadata = ProjectFile.load(result["project_dir"]).preset[
                "gpu_execution_meta"
            ]
            assert metadata["requested_mode"] == "auto"
            assert metadata["planned_backend"] == "cpu"
            assert metadata["reason_code"] == "runtime_unavailable"

    def test_parallel_save_records_effective_static_layer_failure(
        self, tmp_path, monkeypatch,
    ):
        from src.core import static_layer
        from src.core.io_handler import ProjectFile
        from src.gui.batch_panel import _run_one_job_in_subprocess

        reason = "RuntimeError: injected static-layer failure"

        def fail_safely(params, _loader):
            params.preprocess_static_layer = False
            params.extra[static_layer.STATIC_LAYER_FAILURE_REASON_KEY] = reason

        monkeypatch.setattr(
            static_layer, "maybe_estimate_static_layer", fail_safely,
        )
        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        result = _run_one_job_in_subprocess(
            {
                "path": str(folder), "n_source_frames": 4,
                "start_frame": 0, "end_frame": 4, "step": 1, "fps": 30.0,
            },
            {
                "method": "TplMatch", "subset_size": 15, "step_size": 8,
                "search_range": 5, "update_reference": False,
                "preprocess_static_layer": True,
            },
            str(tmp_path / "out"), None, False, False, None, 1,
        )
        assert result["status"] == "ok", result.get("message")
        preset = ProjectFile.load(str(result["project_dir"])).preset
        assert preset["preprocess_static_layer"] is False
        assert preset[static_layer.STATIC_LAYER_FAILURE_REASON_KEY] == reason

    def test_serial_save_records_effective_static_layer_failure(
        self, tmp_path, monkeypatch,
    ):
        from src.core import static_layer
        from src.core.dic_engine import DICParameters
        from src.core.io_handler import ProjectFile
        from src.gui import batch_panel

        reason = "RuntimeError: injected serial static-layer failure"

        def fail_safely(params, _loader):
            params.preprocess_static_layer = False
            params.extra[static_layer.STATIC_LAYER_FAILURE_REASON_KEY] = reason

        monkeypatch.setattr(batch_panel, "maybe_estimate_static_layer", fail_safely)
        folder = _make_tif_folder(tmp_path, n_frames=4, size=64)
        save_root = tmp_path / "serial-out"
        thread = batch_panel.BatchAnalysisThread(
            jobs=[batch_panel.BatchJob(
                path=folder, fps=30.0, start_frame=0, end_frame=4,
                step=1, n_source_frames=4,
            )],
            params=DICParameters(
                method="TplMatch", subset_size=15, step_size=8,
                search_range=5, update_reference=False,
                preprocess_static_layer=True,
            ),
            save_root=save_root,
            max_workers=1,
        )
        thread._run_serial()

        outputs = list(save_root.glob("*.dicproj"))
        assert len(outputs) == 1
        preset = ProjectFile.load(str(outputs[0])).preset
        assert preset["preprocess_static_layer"] is False
        assert preset[static_layer.STATIC_LAYER_FAILURE_REASON_KEY] == reason


# ----------------------------------------------------------
# Apply the post-analysis filter to output (batch CSV)
# ----------------------------------------------------------

class TestBatchOutputTemporalFilter:
    def _mk_results(self, T=20, rows=5, cols=5):
        from src.core.dic_engine import DICResult
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
        out = []
        for t in range(T):
            u = (0.1 * xx).astype(np.float32)
            v = (0.05 * yy + 0.2 * t).astype(np.float32)
            if t == 10:
                v[0, 2] += 8.0  # a single-frame spike
            out.append(DICResult(
                displacements=np.stack([u, v], axis=-1),
                correlation=np.ones((rows, cols), np.float32),
                exx=np.zeros((rows, cols), np.float32),
                eyy=np.zeros((rows, cols), np.float32),
                exy=np.zeros((rows, cols), np.float32),
                grid_x=(xx + u), grid_y=(yy + v), backend="t",
            ))
        return out

    def test_apply_on_output_key_in_batch_preset_keys(self):
        from src.gui.batch_panel import _BATCH_EXTRA_PRESET_KEYS
        assert "tf_apply_on_output" in _BATCH_EXTRA_PRESET_KEYS

    def test_tfilter_params_from_preset_off_returns_none(self):
        from src.gui.batch_panel import _tfilter_params_from_preset
        # No apply_on_output key -> None
        assert _tfilter_params_from_preset({"tf_hampel_on": True}) is None
        # apply_on_output=False -> None
        assert _tfilter_params_from_preset(
            {"tf_apply_on_output": False, "tf_hampel_on": True}) is None

    def test_tfilter_params_from_preset_no_active_filter_none(self):
        from src.gui.batch_panel import _tfilter_params_from_preset
        # apply_on_output=True but no filter is enabled -> None
        assert _tfilter_params_from_preset({"tf_apply_on_output": True}) is None

    def test_tfilter_params_from_preset_on_builds(self):
        from src.gui.batch_panel import _tfilter_params_from_preset
        tp = _tfilter_params_from_preset({
            "tf_apply_on_output": True, "tf_hampel_on": True,
            "tf_hampel_window": 7, "tf_hampel_n_sigma": 3.0,
        })
        assert tp is not None and tp.hampel_on and tp.has_active_filter()

    def test_apply_tfilter_to_results_for_csv_off_is_noop(self):
        from src.gui.batch_panel import _apply_tfilter_to_results_for_csv
        res = self._mk_results()
        out = _apply_tfilter_to_results_for_csv(
            res, {"tf_apply_on_output": False}, fps=100.0,
            step_size=1, displacement_smoothing_sigma=1.0)
        assert out is res  # no-op, returned unchanged

    def test_apply_tfilter_to_results_for_csv_removes_spike(self):
        from src.gui.batch_panel import _apply_tfilter_to_results_for_csv
        res = self._mk_results()
        preset = {
            "tf_apply_on_output": True, "tf_hampel_on": True,
            "tf_hampel_window": 7, "tf_hampel_n_sigma": 3.0,
        }
        out = _apply_tfilter_to_results_for_csv(
            res, preset, fps=100.0, step_size=1, displacement_smoothing_sigma=1.0)
        # Hampel filtering lowers the injected spike at frame 10, v[0, 2].
        assert float(res[10].displacements[0, 2, 1]) > 9.0
        assert float(out[10].displacements[0, 2, 1]) < 6.0
        assert "+tfilter(disp)" in out[10].backend


    def test_frequency_filter_csv_rejects_missing_fps(self):
        from src.gui.batch_panel import _apply_tfilter_to_results_for_csv
        preset = {
            "tf_apply_on_output": True,
            "tf_lp_on": True,
            "tf_lp_hz": 10.0,
        }
        with pytest.raises(ValueError, match="FPS"):
            _apply_tfilter_to_results_for_csv(
                self._mk_results(), preset, fps=0.0, step_size=1,
                displacement_smoothing_sigma=1.0,
            )
