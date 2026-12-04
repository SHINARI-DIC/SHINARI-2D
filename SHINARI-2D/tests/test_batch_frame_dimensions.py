"""Reject inconsistent frame dimensions in batch analysis before project saving."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _frames(mismatch: str | None) -> list[np.ndarray]:
    rng = np.random.default_rng(20260826)
    base = (rng.random((64, 72)) * 255.0).astype(np.uint8)
    frames = []
    for index in range(4):
        matrix = np.float32([[1, 0, index * 0.35], [0, 1, index * -0.2]])
        frames.append(cv2.warpAffine(base, matrix, (72, 64)))
    if mismatch == "reference":
        frames[0] = frames[0][:48, :56]
    elif mismatch == "middle":
        frames[2] = frames[2][:48, :56]
    return frames


def _source(tmp_path: Path, container: str,
            mismatch: str | None) -> Path:
    frames = _frames(mismatch)
    if container == "folder":
        source = tmp_path / f"folder_{mismatch or 'uniform'}"
        source.mkdir()
        for index, frame in enumerate(frames):
            tifffile.imwrite(
                source / f"capture{index + 1}.tif", frame,
                photometric="minisblack", metadata=None)
        return source
    source = tmp_path / f"stack_{mismatch or 'uniform'}.tif"
    with tifffile.TiffWriter(source) as writer:
        for frame in frames:
            writer.write(frame, photometric="minisblack", metadata=None)
    return source


def _run(source: Path, save_root: Path) -> dict:
    from src.gui.batch_panel import _run_one_job_in_subprocess

    return _run_one_job_in_subprocess(
        {
            "path": str(source), "n_source_frames": 4,
            "start_frame": 0, "end_frame": 4, "step": 1, "fps": 10.0,
            "output_basename": "dimension_contract",
        },
        {
            "method": "TplMatch", "subset_size": 15, "step_size": 8,
            "search_range": 5, "update_reference": False,
        },
        str(save_root), None, False, False, None, 1,
    )


@pytest.mark.parametrize("container", ["folder", "multipage"])
@pytest.mark.parametrize(
    ("mismatch", "reference_size", "target_size", "frame_number"),
    [
        ("reference", "56×48", "72×64", 2),
        ("middle", "72×64", "56×48", 3),
    ],
)
def test_batch_dimension_change_stops_without_project(
        tmp_path, container, mismatch, reference_size, target_size,
        frame_number):
    """Reject sequences with a smaller first or middle frame in either container."""
    source = _source(tmp_path, container, mismatch)
    save_root = tmp_path / "out"
    result = _run(source, save_root)

    assert result["status"] == "failed"
    message = result["message"]
    assert reference_size in message
    assert target_size in message
    assert f"フレーム: {frame_number}" in message
    assert str(source) in message
    assert result["project_dir"] == ""
    assert not list(save_root.rglob("*.dicproj"))


@pytest.mark.parametrize("container", ["folder", "multipage"])
def test_batch_uniform_dimensions_still_save_project(tmp_path, container):
    """Uniform-size TIFF folders and multipage TIFFs produce a project file."""
    source = _source(tmp_path, container, None)
    save_root = tmp_path / "out"
    result = _run(source, save_root)

    assert result["status"] == "ok", result.get("message")
    project = Path(result["project_dir"])
    assert project.is_file()
    assert result["n_frames"] == 3


def test_batch_gpu_sequence_checks_dimensions_before_publication(
        app, tmp_path, monkeypatch):
    """Reject a mismatched frame before saving, using a mocked GPU executor."""
    from src.core.dic_engine import DICParameters
    from src.core.gpu_execution import GPUExecutionPlan
    from src.gui import batch_panel

    source = tmp_path / "gpu_sequence"
    source.mkdir()
    frames = _frames("middle")

    class FakeLoader:
        frame_count_is_exact = True

        def total_frames(self):
            return len(frames)

        def frames(self):
            return iter(frame.copy() for frame in frames)

        def close(self):
            return None

    plan = GPUExecutionPlan(
        requested_mode="required",
        backend="gpu",
        reason="qualified",
        reason_code="gpu_preflight_ready",
        frame_count=3,
        runtime_python="qualified-python",
    )
    job = batch_panel.BatchJob(
        path=source,
        fps=10.0,
        start_frame=0,
        end_frame=4,
        step=1,
        n_source_frames=4,
    )
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=8,
        search_range=5,
        update_reference=False,
    )
    worker = batch_panel.BatchAnalysisThread(
        [job], params, tmp_path / "out",
    )
    worker._execution_preview_plan = plan
    errors = []
    saved = []

    monkeypatch.setattr(
        batch_panel,
        "_prepare_batch_imaging_sources",
        lambda path, _ref, _extra, cancel=None: (path, None),
    )
    monkeypatch.setattr(
        batch_panel.ImageLoader,
        "from_folder",
        lambda *_args, **_kwargs: FakeLoader(),
    )
    monkeypatch.setattr(
        batch_panel,
        "maybe_estimate_static_layer",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution",
        lambda *_args, **_kwargs: plan,
    )

    def consume_sequence(_params, _reference, _roi, frames_factory,
                         *_args, **_kwargs):
        # Consume the batch frame iterator without starting a GPU worker.
        list(frames_factory())
        return SimpleNamespace(results=[object()] * 3, execution_meta={})

    monkeypatch.setattr(
        "src.core.gpu_execution.execute_frame_sequence",
        consume_sequence,
    )
    monkeypatch.setattr(
        batch_panel.ProjectFile,
        "save",
        lambda *_args, **_kwargs: saved.append(True),
    )
    worker.job_error.connect(
        lambda index, message: errors.append((index, message))
    )

    worker._run_serial()

    assert len(errors) == 1
    assert errors[0][0] == 0
    assert "72×64" in errors[0][1]
    assert "56×48" in errors[0][1]
    assert "フレーム: 3" in errors[0][1]
    assert saved == []
