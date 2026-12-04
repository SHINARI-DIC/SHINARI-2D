"""Custom-reference nonfinite provenance through real analysis and saving."""
from __future__ import annotations

import os
import signal
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from tests.native_input_support import write_tiff_folder
from src.core.analysis_input import nonfinite_reference_notice, nonfinite_total_warning
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader, ProjectFile
from src.core.reference_builder import ReferenceFrameConfig, build_reference_from_config
from src.gui.app_window import AnalysisThread
from src.gui import batch_panel


@pytest.fixture(autouse=True)
def _runtime_settings(app):
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    old = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt)
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _frames(count=4):
    rng = np.random.default_rng(4242)
    base = cv2.GaussianBlur(rng.normal(size=(48, 64)).astype(np.float32), (0, 0), 1.0)
    return [np.float32(3.0 + 0.1 * base) for _ in range(count)]


def _params(**changes):
    values = dict(subset_size=9, step_size=8, search_range=3)
    values.update(changes)
    return DICParameters(**values)


def _counts(nan=0, frames=0):
    return {"nan": nan, "positive_infinity": 0, "negative_infinity": 0,
            "frames": frames}


def _string_values(value):
    """Inspect stored string values without repr/json path escaping."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _string_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _string_values(child)


def _run_single(loader, config=None):
    thread = AnalysisThread(loader, _params(), ref_config=config)
    errors, done, notices = [], [], []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(done.append)
    thread.input_notice.connect(notices.append)
    thread.run()
    assert errors == []
    assert done == [True]
    return thread, notices


@pytest.mark.parametrize("route", ["single", "worker", "serial"])
@pytest.mark.parametrize("main_nan", [False, True])
def test_separate_reference_replacements_reach_notifications_and_saved_project(
    tmp_path, request, monkeypatch, route, main_nan,
):
    analysis, reference = tmp_path / "analysis", tmp_path / "reference"
    frames = _frames()
    if main_nan:
        frames[0][3, 4] = np.nan
    ref = _frames(1)
    ref[0][15, 20] = np.nan
    write_tiff_folder(analysis, frames)
    write_tiff_folder(reference, ref)
    config = ReferenceFrameConfig(enabled=True, use_range=True,
                                  source_path=str(reference), ref_start=0, ref_end=1)
    save_root = tmp_path / "saved"
    save_root.mkdir()
    if route == "single":
        window = request.getfixturevalue("main_window")
        messages = []
        for name in ("information", "warning", "critical"):
            monkeypatch.setattr(QMessageBox, name,
                                lambda _parent, title, text: messages.append(text))
        assert window._load_media_path(analysis) is not None
        thread, notices = _run_single(window._loader, config)
        assert notices.count(nonfinite_reference_notice(_counts(1, 1))) == 1
        assert np.isfinite(thread.reference_frame).all()
        monkeypatch.setattr(window, "_thread", thread)
        monkeypatch.setattr(window, "_analysis_params", thread._params)
        monkeypatch.setattr(window, "_analysis_preset_snapshot", window._preset_dict())
        window._on_analysis_done(True)
        path = ProjectFile.save(
            str(save_root / "single.dicproj"),
            preset=window._analysis_preset_snapshot,
            results=window._results,
            reference_frame=thread.reference_display_frame,
            analysis_reference_frame=thread.reference_frame,
        )
        project = ProjectFile.load(str(path))
        warning = "\n".join(messages)
    elif route == "worker":
        outcome = batch_panel._run_one_job_in_subprocess(
            {"path": str(analysis), "n_source_frames": 4, "start_frame": 0,
             "end_frame": 4, "step": 1, "fps": 30.0},
            batch_panel._params_to_picklable_dict(_params()),
            str(save_root), None, False, False, config.to_dict(), 1,
        )
        assert outcome["status"] == "ok", outcome
        project = ProjectFile.load(outcome["project_dir"])
        warning = outcome["warning"]
    else:
        job = batch_panel.BatchJob(path=analysis, fps=30.0, start_frame=0,
                                   end_frame=4, step=1, n_source_frames=4)
        thread = batch_panel.BatchAnalysisThread(
            jobs=[job], params=_params(), save_root=save_root,
            export_strain=False, export_displacement=False, ref_config=config,
        )
        errors, finished, warnings = [], [], []
        thread.job_error.connect(lambda i, text: errors.append(text))
        thread.job_finished.connect(lambda i, path: finished.append(path))
        thread.job_warning.connect(lambda i, text: warnings.append(text))
        thread._run_serial()
        assert errors == [] and len(finished) == 1
        project = ProjectFile.load(finished[0])
        warning = "\n".join(warnings)
    record = project.preset["input_intensity_conversion"]
    expected = _counts(2 if main_nan else 1, 2 if main_nan else 1)
    assert record["nonfinite_replaced_pixels"] == expected
    assert warning.count(nonfinite_total_warning(expected)) == 1
    provenance = record["reference_nonfinite_replacements"]
    assert provenance["source"] == "separate_reference"
    assert provenance["source_frame_indices"] == [0]
    assert provenance["source_dtype"] == "float32"
    assert provenance["nonfinite_replaced_pixels"] == _counts(1, 1)
    assert provenance["nonfinite_replacement_values"] == record["nonfinite_replacement_values"]
    assert set(record) == {
        "schema", "analysis_input_mode", "legacy_reason_codes", "source_dtype",
        "analysis_dtype", "analysis_value_mapping", "nonfinite_replaced_pixels",
        "nonfinite_replacement_values", "engine_intensity_offset",
        "engine_intensity_scale", "engine_intensity_stage", "display_range",
        "dtype_change_stop", "bright_outlier_scan", "reference_nonfinite_replacements",
    }
    assert set(provenance) == {
        "source", "source_dtype", "source_frame_indices",
        "nonfinite_replaced_pixels", "nonfinite_replacement_values",
    }
    for value in _string_values(record):
        assert os.path.normcase(str(reference)) not in os.path.normcase(value)
    assert len(project.results) == 4


def test_same_source_ranges_use_original_indices_without_double_count(tmp_path):
    source = tmp_path / "source"
    frames = _frames(7)
    for i in (0, 2, 4, 6):
        frames[i][15, 20] = np.nan
    write_tiff_folder(source, frames)
    loader = ImageLoader(str(source), start=2, end=7, step=2)
    config = ReferenceFrameConfig(enabled=True, use_range=True,
                                  ref_start=0, ref_end=5, ref_step=2)
    try:
        for _ in range(2):
            build_reference_from_config(loader, config, input_mode="native")
            list(loader.analysis_frames(mode="native"))
            metadata = loader.analysis_input_metadata(mode="native")
            assert metadata["nonfinite_replaced_pixels"] == _counts(4, 4)
            ref = metadata["reference_nonfinite_replacements"]
            assert ref["source"] == "analysis_source"
            assert ref["source_frame_indices"] == [0, 2, 4]
            assert ref["nonfinite_replaced_pixels"] == _counts(3, 3)
    finally:
        loader.close()


def test_count_reference_survives_partial_iteration_and_rebuild_resets(tmp_path):
    source = tmp_path / "source"
    frames = _frames()
    frames[3][15, 20] = np.nan
    write_tiff_folder(source, frames)
    loader = ImageLoader.from_folder(str(source))
    try:
        config = ReferenceFrameConfig(enabled=True, n_frames=4)
        build_reference_from_config(loader, config, input_mode="native")
        stream = loader.analysis_frames(mode="native")
        next(stream)
        stream.close()
        record = loader.analysis_input_metadata(mode="native")
        assert record["nonfinite_replaced_pixels"] == _counts(1, 1)
        assert record["reference_nonfinite_replacements"]["source_frame_indices"] == [3]
        # A later reference and cancelled input range no longer use source frame 3.
        build_reference_from_config(
            loader, ReferenceFrameConfig(enabled=True, n_frames=1),
            input_mode="native",
        )
        stream = loader.analysis_frames(mode="native")
        next(stream)
        stream.close()
        record = loader.analysis_input_metadata(mode="native")
        assert record["nonfinite_replaced_pixels"] == _counts()
        assert "reference_nonfinite_replacements" not in record
    finally:
        loader.close()


def test_new_run_and_legacy_mode_discard_reference_observations(tmp_path):
    analysis, reference = tmp_path / "analysis", tmp_path / "reference"
    write_tiff_folder(analysis, _frames())
    ref = _frames(1)
    ref[0][15, 20] = np.nan
    write_tiff_folder(reference, ref)
    loader = ImageLoader.from_folder(str(analysis))
    config = ReferenceFrameConfig(enabled=True, use_range=True,
                                  source_path=str(reference), ref_end=1)
    try:
        _run_single(loader, config)
        assert loader.nonfinite_pixel_counts() == _counts(1, 1)
        _run_single(loader)
        record = loader.analysis_input_metadata(mode="native")
        assert record["nonfinite_replaced_pixels"] == _counts()
        assert "reference_nonfinite_replacements" not in record
        assert len(record) == 14
        build_reference_from_config(loader, config, input_mode="native")
        list(loader.analysis_frames(mode="legacy_uint8"))
        record = loader.analysis_input_metadata(mode="legacy_uint8")
        assert record["nonfinite_replaced_pixels"] == _counts()
        assert "reference_nonfinite_replacements" not in record
    finally:
        loader.close()


def test_shared_first_reference_is_not_notified_twice(tmp_path):
    source = tmp_path / "source"
    frames = _frames()
    frames[0][15, 20] = np.nan
    write_tiff_folder(source, frames)
    loader = ImageLoader.from_folder(str(source))
    try:
        thread, notices = _run_single(
            loader, ReferenceFrameConfig(enabled=True, n_frames=1))
        assert len(notices) == 1
        assert loader.nonfinite_pixel_counts() == _counts(1, 1)
        metadata = loader.analysis_input_metadata(mode="native")
        metadata["reference_nonfinite_replacements"]["source_frame_indices"].append(99)
        assert loader.analysis_input_metadata(mode="native")[
            "reference_nonfinite_replacements"]["source_frame_indices"] == [0]
    finally:
        loader.close()


def test_uint8_analysis_records_the_separate_float_reference_replacement_range(tmp_path):
    analysis, reference = tmp_path / "analysis8", tmp_path / "reference_float"
    frames = [np.full((48, 64), 127, dtype=np.uint8) for _ in range(3)]
    ref = _frames(1)
    ref[0][15, 20] = np.nan
    write_tiff_folder(analysis, frames)
    write_tiff_folder(reference, ref)
    loader = ImageLoader.from_folder(str(analysis))
    try:
        config = ReferenceFrameConfig(enabled=True, use_range=True,
                                      source_path=str(reference), ref_start=0, ref_end=1)
        build_reference_from_config(loader, config, input_mode="native")
        list(loader.analysis_frames(mode="native"))
        record = loader.analysis_input_metadata(mode="native")
        assert record["display_range"] is None
        assert record["nonfinite_replaced_pixels"] == {
            "nan": 1, "positive_infinity": 0, "negative_infinity": 0, "frames": 1,
        }
        nested = record["reference_nonfinite_replacements"]
        assert nested["source"] == "separate_reference"
        assert record["nonfinite_replacement_values"] == nested["nonfinite_replacement_values"]
        assert record["nonfinite_replacement_values"] is not None
    finally:
        loader.close()


def test_run_clears_reference_record_before_separate_preprocessing_cancellation(
    tmp_path, monkeypatch,
):
    from src.gui import app_window

    analysis, reference = tmp_path / "analysis", tmp_path / "reference"
    write_tiff_folder(analysis, _frames())
    ref = _frames(1)
    ref[0][15, 20] = np.nan
    write_tiff_folder(reference, ref)
    config = ReferenceFrameConfig(
        enabled=True, use_range=True, source_path=str(reference), ref_end=1,
    )
    loader = ImageLoader.from_folder(str(analysis))
    try:
        _run_single(loader, config)
        previous = loader.analysis_input_metadata(mode="native")
        assert previous["reference_nonfinite_replacements"]["nonfinite_replaced_pixels"] == _counts(1, 1)
        cancelled = []

        def cancel_preprocessing(path, pipeline_json, **kwargs):
            cancelled.append((path, pipeline_json))
            raise app_window.imaging.ImagingCancelledError("test cancellation")

        def forbid_reference_build(*args, **kwargs):
            pytest.fail("a cancelled preprocessing step must precede reference construction")

        monkeypatch.setattr(app_window.imaging, "resolve_imaging_input", cancel_preprocessing)
        monkeypatch.setattr(app_window, "build_reference_from_config", forbid_reference_build)
        thread = AnalysisThread(
            loader, _params(), ref_config=config, reference_pipeline_json="{}",
        )
        errors, done = [], []
        thread.error.connect(errors.append)
        thread.analysis_done.connect(done.append)
        thread.run()
        assert cancelled == [(reference, "{}")]
        assert errors == []
        assert done == [False]
        assert thread.results == []
        record = loader.analysis_input_metadata(mode="native")
        assert "reference_nonfinite_replacements" not in record
        assert record["nonfinite_replaced_pixels"] == _counts()
    finally:
        loader.close()
