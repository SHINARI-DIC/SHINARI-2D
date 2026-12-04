from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest


def _job(batch_panel, path: Path):
    return batch_panel.BatchJob(
        path=path,
        fps=30.0,
        start_frame=0,
        end_frame=2,
        step=1,
        n_source_frames=2,
    )


def test_output_basename_reservation_handles_equal_stems_and_is_stable(tmp_path):
    from src.gui import batch_panel

    jobs = [
        _job(batch_panel, tmp_path / "sample.mp4"),
        _job(batch_panel, tmp_path / "sample.avi"),
        _job(batch_panel, tmp_path / "unique.avi"),
    ]
    kwargs = dict(
        save_root=tmp_path / "projects",
        csv_root=tmp_path / "csv",
        export_strain=True,
        export_displacement=True,
    )
    names = batch_panel._allocate_output_basenames(jobs, **kwargs)
    by_input = {job.path.name: name for job, name in zip(jobs, names)}

    assert by_input == {
        "sample.mp4": "sample_mp4",
        "sample.avi": "sample_avi",
        "unique.avi": "unique",
    }
    assert len({name.casefold() for name in names}) == len(names)

    # Reversing these inputs must keep the basename assigned to each file.
    reverse_jobs = list(reversed(jobs))
    reverse_names = batch_panel._allocate_output_basenames(
        reverse_jobs, **kwargs)
    reverse_by_input = {
        job.path.name: name for job, name in zip(reverse_jobs, reverse_names)
    }
    assert reverse_by_input == by_input


def test_reservation_uses_one_suffix_space_across_project_and_csv(tmp_path):
    from src.gui import batch_panel

    save_root = tmp_path / "projects"
    csv_root = tmp_path / "csv"
    save_root.mkdir()
    csv_root.mkdir()
    (save_root / "unique.dicproj").write_bytes(b"old project")
    (csv_root / "unique_2_strain.csv").write_text(
        "old strain", encoding="utf-8")

    names = batch_panel._allocate_output_basenames(
        [_job(batch_panel, tmp_path / "unique.avi")],
        save_root,
        csv_root,
        export_strain=True,
        export_displacement=True,
    )

    # Select a basename unused by the existing project and strain CSV.
    assert names == ["unique_3"]


def _stub_child_io(monkeypatch, captured, fail_csv=False):
    """Stub the I/O and analysis of the subprocess entry point."""
    from src.core import dic_engine, io_handler, static_layer

    class FakeLoader:
        @classmethod
        def from_video(cls, *_args, **_kwargs):
            return cls()

        @classmethod
        def from_folder(cls, *_args, **_kwargs):
            return cls()

        def frames(self):
            frame = np.zeros((8, 8), dtype=np.uint8)
            return iter([frame, frame])

        def total_frames(self):
            return 2

    class FakeEngine:
        def __init__(self, _params, **_kwargs):
            pass

        def set_reference_image(self, _frame, roi=None):
            pass

        def process_frame(self, _frame):
            return object()

        def close(self):
            pass

    class FakeProjectFile:
        @classmethod
        def save(cls, path, **_kwargs):
            output = Path(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"project")
            captured["project"] = output.name
            return output

    class FakeExporter:
        def __init__(self, output_dir):
            self.output_dir = Path(output_dir)

        def to_subset_strain_csv(self, *, filename, **_kwargs):
            if fail_csv:
                raise OSError(
                    r"C:\private\experiment\strain.csv: permission denied"
                )
            captured["csv"].append(filename)
            return self.output_dir / filename

        def to_subset_displacement_csv(self, *, filename, **_kwargs):
            captured["csv"].append(filename)
            return self.output_dir / filename

        def to_subset_components_csv(self, *, filename, components, type_label,
                                     export_state, strain_measure, **_kwargs):
            captured["csv"].append(filename)
            captured["components"] = (components, type_label, export_state, strain_measure)
            return self.output_dir / filename

    monkeypatch.setattr(io_handler, "ImageLoader", FakeLoader)
    monkeypatch.setattr(io_handler, "ProjectFile", FakeProjectFile)
    monkeypatch.setattr(io_handler, "ResultExporter", FakeExporter)
    monkeypatch.setattr(dic_engine, "DICEngine", FakeEngine)
    monkeypatch.setattr(
        static_layer, "maybe_estimate_static_layer",
        lambda _params, _loader: None,
    )
    monkeypatch.setattr(
        static_layer, "apply_ghost_cell_repair",
        lambda _results, _params: None,
    )


def _run_child(batch_panel, tmp_path, *flags, **kwargs):
    return batch_panel._run_one_job_in_subprocess(
        {
            "path": str(tmp_path / "sample.mp4"),
            "output_basename": "sample_mp4",
            "n_source_frames": 2,
            "start_frame": 0,
            "end_frame": 2,
            "step": 1,
            "fps": 30.0,
        },
        {
            "method": "TplMatch",
            "subset_size": 5,
            "step_size": 2,
            "search_range": 2,
            "update_reference": False,
        },
        str(tmp_path / "projects"),
        str(tmp_path / "csv"),
        *flags,
        None,
        1,
        **kwargs,
    )


@pytest.mark.parametrize("fail_csv", [False, True], ids=["success", "csv-failure"])
def test_reserved_basename_reaches_child_project_and_reports_csv_failure(
    tmp_path, monkeypatch, fail_csv,
):
    """Call the subprocess entry point directly with stubbed I/O and analysis."""
    from src.gui import batch_panel

    captured: dict[str, object] = {"csv": []}
    _stub_child_io(monkeypatch, captured, fail_csv)
    result = _run_child(batch_panel, tmp_path, True, True)

    assert result["status"] == "ok", result.get("message")
    assert captured["project"] == "sample_mp4.dicproj"
    if fail_csv:
        assert captured["csv"] == []
        assert "CSV" in result["warning"]
        assert "解析プロジェクトは保存" in result["warning"]
        assert "permission denied" not in result["warning"]
        assert "C:\\private" not in result["warning"]
        assert "OSError" not in result["warning"]
    else:
        assert result["warning"] == ""
        assert captured["csv"] == [
            "sample_mp4_strain.csv",
            "sample_mp4_displacement.csv",
        ]


def test_child_writes_one_csv_with_the_values_chosen_in_the_panel(tmp_path, monkeypatch):
    from src.gui import batch_panel

    captured: dict[str, object] = {"csv": []}
    _stub_child_io(monkeypatch, captured)
    result = _run_child(batch_panel, tmp_path, False, False,
                        csv_components=("u", "v", "correlation"))

    assert result["status"] == "ok", result.get("message")
    assert captured["csv"] == ["sample_mp4_components.csv"]
    assert captured["components"] == (("u", "v", "correlation"), "成分選択", "raw", "engineering")


def test_project_atomic_temp_paths_are_unique_siblings(tmp_path):
    from src.core.io_handler import _create_project_temp_path

    target = tmp_path / "sample.dicproj"
    first = _create_project_temp_path(target)
    second = _create_project_temp_path(target)
    try:
        assert first != second
        assert first.parent == target.parent
        assert second.parent == target.parent
        assert first.exists() and second.exists()
        assert first.suffix == second.suffix == ".tmp"
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)
