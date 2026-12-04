import errno
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core import io_handler
import src.gui.app_window as app_window
from src.gui.app_window import MainWindow


class _Spin:
    def __init__(self, value):
        self._value = value

    def value(self):
        return self._value


def test_saved_result_mapping_wins_over_editable_live_controls():
    window = SimpleNamespace(
        _results=[object()],
        _analysis_preset_snapshot={"frame_start": 100, "frame_step": 5},
        _loader=None,
        _spin_frame_start=_Spin(900),
        _spin_frame_step=_Spin(11),
    )
    window._result_frame_mapping = lambda: MainWindow._result_frame_mapping(
        window
    )

    assert MainWindow._result_frame_mapping(window) == (100, 5)
    assert MainWindow._playback_offset(window) == 100
    assert MainWindow._playback_step(window) == 5


def test_frame_mapping_falls_back_to_loader_without_results():
    window = SimpleNamespace(
        _results=[],
        _analysis_preset_snapshot={"frame_start": 100, "frame_step": 5},
        _loader=SimpleNamespace(start=20, step=3),
        _spin_frame_start=_Spin(900),
        _spin_frame_step=_Spin(11),
    )

    assert MainWindow._result_frame_mapping(window) == (20, 3)


def test_export_conflicts_cover_project_input_and_output_pairs(tmp_path: Path):
    source_folder = tmp_path / "input_frames"
    project_path = tmp_path / "analysis.dicproj"
    reference_path = tmp_path / "reference.tif"
    window = SimpleNamespace(
        _current_project_path=project_path,
        _loader=SimpleNamespace(source_path=source_folder),
        _loaded_source_path="",
        _ref_source_path=reference_path,
    )
    protected = MainWindow._protected_export_paths(window)
    window._protected_export_paths = lambda: protected

    assert MainWindow._export_path_conflict(window, [project_path]) == (
        project_path.resolve(),
        project_path.resolve(),
    )
    nested_output = source_folder / "results.csv"
    assert MainWindow._export_path_conflict(window, [nested_output]) == (
        nested_output.resolve(),
        source_folder.resolve(),
    )
    first_output = tmp_path / "same.csv"
    assert MainWindow._export_path_conflict(
        window, [first_output, first_output]
    ) == (first_output.resolve(), first_output.resolve())
    assert MainWindow._export_path_conflict(
        window, [tmp_path / "safe" / "results.csv"]
    ) is None


def test_export_path_validates_requested_suffix_case_insensitively(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )
    window = SimpleNamespace()

    accepted = MainWindow._validated_export_path(window, "movie.AVI", ".avi")
    rejected = MainWindow._validated_export_path(window, "movie.mp4", ".avi")

    assert accepted == Path("movie.AVI")
    assert rejected is None
    assert len(warnings) == 1


def test_per_subset_csv_passes_saved_mapping_to_worker_without_source(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Capture export-worker arguments using a stub; no CSV is written."""
    captured = {}

    class _Signal:
        def connect(self, _slot):
            return None

    class _Worker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.exported = _Signal()
            self.failed = _Signal()
            self.finished = _Signal()

        def start(self):
            captured["started"] = True

    main_window._thread = None
    main_window._results = [
        SimpleNamespace(exx=np.zeros((1, 1), dtype=np.float64))
    ]
    main_window._analysis_preset_snapshot = {
        "frame_start": 100,
        "frame_step": 5,
    }
    main_window._loader = None
    main_window._spin_frame_start.setValue(900)
    main_window._spin_frame_step.setValue(11)
    main_window._results_first_rel_idx = 1
    monkeypatch.setattr(
        main_window, "_ask_subset_csv_options",
        lambda **options: ("raw", options["default_components"]),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.Yes),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(
            lambda *args, **kwargs: (str(tmp_path / "subsets.csv"), "CSV")
        ),
    )
    monkeypatch.setattr(app_window, "_SubsetCsvExportWorker", _Worker)
    monkeypatch.setattr(main_window, "_begin_io_busy", lambda *args: None)

    try:
        main_window._export_subset_csv()

        assert captured["started"] is True
        assert captured["movie_base_frame"] == 101
        assert captured["movie_frame_step"] == 5
        assert captured["movie_total_frame"] is None
    finally:
        main_window._io_thread = None


def test_rollback_replacement_denial_is_not_retried_and_retains_old_generation(
    tmp_path, monkeypatch,
):
    target = tmp_path / "result.csv"
    target.write_bytes(b"old generation")
    original_replace = io_handler.os.replace
    install_error = OSError(errno.ENOSPC, "injected output installation failure")
    rollback_error = PermissionError(errno.EACCES, "injected recovery denial")
    rollback_error.winerror = 5
    denied, sleeps = [], []

    def replace(source, destination):
        source, destination = Path(source), Path(destination)
        if destination == target and source.name.endswith(".tmp.csv"):
            raise install_error
        if destination == target and source.suffix == ".bak" and not denied:
            denied.append((source, destination))
            raise rollback_error
        return original_replace(source, destination)

    monkeypatch.setattr(io_handler.os, "replace", replace)
    monkeypatch.setattr(io_handler.time, "sleep", sleeps.append)
    with pytest.raises(io_handler.ExportRecoveryRequiredError) as caught:
        io_handler.atomic_write_file_set([
            (target, lambda path: path.write_bytes(b"new generation")),
        ])

    assert caught.value.__cause__ is install_error
    assert len(denied) == 1
    assert sleeps == []
    assert not target.exists()
    backup = denied[0][0]
    assert backup.read_bytes() == b"old generation"
    journals = list(tmp_path.glob(".shinari-export-journal-*.json"))
    assert len(journals) == 1
    payload = json.loads(journals[0].read_text(encoding="utf-8"))
    assert payload["phase"] == "prepared"
    assert Path(payload["entries"][0]["backup"]) == backup
    assert Path(payload["entries"][0]["target"]) == target
