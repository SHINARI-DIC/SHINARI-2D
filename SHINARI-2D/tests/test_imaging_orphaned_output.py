"""Check processed image folders whose manifest source path no longer exists.
Matching settings and inventory allow reuse; mismatches stop selected analysis
and preview paths, while the image-processing editor receives no source.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

import src.gui.batch_panel as batch_module
from src.core import imaging
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader
from src.core.reference_builder import (
    ReferenceFrameConfig,
    build_reference_from_config,
)
from src.gui.app_window import AnalysisThread

_INPUT_GUIDANCE = "この入力は画像処理済みのフォルダで、元の入力を使えません。"
_REFERENCE_GUIDANCE = "参照ソースは画像処理済みのフォルダで、元の入力を使えません。"
_INVENTORY_GUIDANCE = (
    "この入力は画像処理済みのフォルダで、記録された画像と一致しないか、照合できません。"
)
_EDITOR_GUIDANCE = (
    "この入力は画像処理済みのフォルダで、元の入力を使えません。\n"
    "画像処理画面には入力を渡しませんでした。"
)


def _pipeline_json(sigma: float = 1.0) -> str:
    return json.dumps({
        "schema_version": "1.0",
        "steps": [
            {"name": "gaussian_blur", "enabled": True,
             "params": {"sigma": sigma, "truncate": 3.0}},
            {"name": "bc_adjust", "enabled": True,
             "params": {"roi_x": 0, "roi_y": 0, "roi_width": 0,
                        "roi_height": 0, "ref_slice": 0}},
        ],
    })


@pytest.fixture
def kept_folder(tmp_path):
    """Copy processed output and move the original folder within tmp_path."""
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur((rng.random((96, 96)) * 255).astype(np.uint8), (0, 0), 1.5)
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(6):
        shift = np.float32([[1, 0, i * 0.4], [0, 1, i * 0.2]])
        cv2.imwrite(str(raw / f"frame_{i:03d}.tif"), cv2.warpAffine(base, shift, (96, 96)))
    pipeline_json = _pipeline_json()
    result = imaging.run_imaging(
        raw, pipeline_json, imaging.imaging_output_dir(raw, pipeline_json))
    assert result.ok and result.out_dir is not None
    storage = tmp_path / "kept"
    storage.mkdir()
    kept = Path(shutil.copytree(result.out_dir, storage / result.out_dir.name))
    # Remove the initial processed output and move the raw folder within tmp_path.
    shutil.rmtree(result.out_dir)
    raw.rename(tmp_path / "moved_elsewhere")
    assert not Path(imaging.read_manifest(kept)["source"]).exists()
    return kept


def _frames(folder: Path) -> list[np.ndarray]:
    return [
        cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        for path in sorted(folder.glob("*.tif"))
    ]


def _siblings(folder: Path) -> set[str]:
    return {entry.name for entry in folder.parent.iterdir()}


# ----------------------------------------------------------
# core
# ----------------------------------------------------------

def test_resolve_imaging_input_uses_matching_orphan_as_is(kept_folder, tmp_path):
    # A copy may lack the optional fast-check record. Verify the image bytes
    # without recreating this file or leaving a lock in the user's copy.
    stat_file = kept_folder / imaging.VERIFIED_STAT_NAME
    stat_file.unlink(missing_ok=True)
    initial_contents = {file.name for file in kept_folder.iterdir()}
    assert imaging.acquire_imaging_cache_lease(kept_folder) is None
    source, already_processed = imaging.resolve_imaging_input(
        kept_folder, _pipeline_json())
    assert (source, already_processed) == (kept_folder, True)
    # resolve_raw_source still returns the folder itself for such an output.
    assert imaging.resolve_raw_source(kept_folder) == kept_folder
    assert {file.name for file in kept_folder.iterdir()} == initial_contents
    # Another computer may already have a different experiment at the
    # original path. A relocated output must still use its own verified pixels.
    old_raw = Path(imaging.read_manifest(kept_folder)["source"])
    old_raw.mkdir()
    assert imaging.resolve_imaging_input(kept_folder, _pipeline_json()) == (kept_folder, True)

    with pytest.raises(imaging.OrphanedImagingOutputError) as info:
        imaging.resolve_imaging_input(kept_folder, _pipeline_json(sigma=2.0))
    assert info.value.path == kept_folder


def _remove_one_image(folder: Path) -> Path:
    """Simulate an incomplete copy: the third image is missing."""
    missing = sorted(folder.glob("*.tif"))[2]
    missing.unlink()
    return missing


def test_resolve_imaging_input_refuses_orphan_that_does_not_match_its_inventory(
    kept_folder,
):
    # Remove one image and check rejection with the inventory reason.
    _remove_one_image(kept_folder)
    with pytest.raises(imaging.OrphanedImagingOutputError) as info:
        imaging.resolve_imaging_input(kept_folder, _pipeline_json())
    assert info.value.path == kept_folder
    assert info.value.reason == imaging.OrphanedImagingOutputError.REASON_INVENTORY

    # Other settings are still reported as such.
    with pytest.raises(imaging.OrphanedImagingOutputError) as info:
        imaging.resolve_imaging_input(kept_folder, _pipeline_json(sigma=2.0))
    assert info.value.reason == imaging.OrphanedImagingOutputError.REASON_PIPELINE


def test_resolve_imaging_input_refuses_orphan_without_recorded_inventory(kept_folder):
    """A version 1 manifest records no inventory, so the copy cannot be verified."""
    manifest_path = kept_folder / imaging.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = 1
    del manifest["output_inventory"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(imaging.OrphanedImagingOutputError) as info:
        imaging.resolve_imaging_input(kept_folder, _pipeline_json())
    assert info.value.reason == imaging.OrphanedImagingOutputError.REASON_INVENTORY


def test_resolve_imaging_input_keeps_ordinary_and_traceable_inputs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    image = np.zeros((32, 32), np.uint8)
    image[8:24, 8:24] = 200
    for i in range(3):
        cv2.imwrite(str(raw / f"f_{i}.tif"), image)
    pipeline_json = _pipeline_json()
    assert imaging.resolve_imaging_input(raw, pipeline_json) == (raw, False)
    result = imaging.run_imaging(raw, pipeline_json)
    assert result.ok
    # With the original input present, other settings reprocess the original.
    assert imaging.resolve_imaging_input(
        result.out_dir, _pipeline_json(sigma=2.0)) == (raw.resolve(), False)


# ----------------------------------------------------------
# single analysis
# ----------------------------------------------------------

def _wait_imaging_worker(window, app):
    worker = window._imaging_thread
    assert worker is not None
    assert worker.wait(60000)
    app.processEvents()
    assert window._imaging_thread is None
    assert len(worker._test_imaging_completions) == 1
    return worker._test_imaging_completions.pop()


def _prepare_window(main_window, folder: Path, pipeline_json: str) -> None:
    main_window._loader = ImageLoader.from_folder(str(folder))
    main_window._post_load()
    main_window._spin_subset.setValue(15)
    main_window._spin_step.setValue(20)
    panel = main_window._imaging_panel
    panel.set_pipeline_json(pipeline_json)
    panel.set_stage_enabled(True)


def test_single_analysis_uses_matching_orphan_without_reprocessing(
    main_window, kept_folder, app, monkeypatch,
):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    before_frames = _frames(kept_folder)
    before_siblings = _siblings(kept_folder)
    _prepare_window(main_window, kept_folder, _pipeline_json())

    main_window._toggle_analysis()

    assert warnings == []
    verified = _wait_imaging_worker(main_window, app)
    assert verified.ok and verified.from_cache
    assert main_window._thread is not None
    # Preparing the display cache for this run only needs the path; the
    # editor guidance must not appear.
    assert _EDITOR_GUIDANCE not in main_window._imaging_panel._lbl_status.text()
    assert (_EDITOR_GUIDANCE.replace("\n", " ")
            not in main_window.statusBar().currentMessage())
    assert main_window._loader.source_path == kept_folder
    assert main_window._thread.wait(60000)
    app.processEvents()
    assert main_window._active_results()
    assert _siblings(kept_folder) == before_siblings, "no second processed folder"
    for before, after in zip(before_frames, _frames(kept_folder)):
        np.testing.assert_array_equal(before, after)


def test_single_analysis_stops_for_orphan_made_with_other_settings(
    main_window, kept_folder, app, monkeypatch,
):
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    before_siblings = _siblings(kept_folder)
    _prepare_window(main_window, kept_folder, _pipeline_json(sigma=2.0))

    main_window._toggle_analysis()

    verified = _wait_imaging_worker(main_window, app)
    assert not verified.ok
    assert isinstance(verified.error, imaging.OrphanedImagingOutputError)
    assert verified.error.reason == imaging.OrphanedImagingOutputError.REASON_PIPELINE
    assert main_window._thread is None
    assert len(warnings) == 1
    assert warnings[0] and "Traceback" not in warnings[0]
    assert len(warnings[0].splitlines()) == 2
    assert main_window._imaging_panel._lbl_status.text() == warnings[0]
    assert _siblings(kept_folder) == before_siblings


def test_single_analysis_stops_for_orphan_that_does_not_match_its_inventory(
    main_window, kept_folder, app, monkeypatch,
):
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    _remove_one_image(kept_folder)
    before_siblings = _siblings(kept_folder)
    _prepare_window(main_window, kept_folder, _pipeline_json())

    main_window._toggle_analysis()

    verified = _wait_imaging_worker(main_window, app)
    assert not verified.ok
    assert isinstance(verified.error, imaging.OrphanedImagingOutputError)
    assert verified.error.reason == imaging.OrphanedImagingOutputError.REASON_INVENTORY
    assert main_window._thread is None, "an incomplete copy must not be analyzed"
    assert len(warnings) == 1
    assert warnings[0] and "Traceback" not in warnings[0]
    assert len(warnings[0].splitlines()) == 2
    assert main_window._imaging_panel._lbl_status.text() == warnings[0]
    assert _siblings(kept_folder) == before_siblings


# ----------------------------------------------------------
# the image-processing window opened from the Image processing tab
# ----------------------------------------------------------

def _record_editor_loads(monkeypatch) -> list[str]:
    import src.gui.preprocess.main_window as mw

    loaded: list[str] = []
    monkeypatch.setattr(
        mw.MainWindow, "_load_source",
        lambda _self, path: loaded.append(str(path)))
    return loaded


def _close_editor(panel, app) -> None:
    win = panel._aip_window
    if win is not None:
        win.close()
        app.processEvents()
    assert panel._aip_window is None


def test_image_processing_window_gets_no_input_for_orphan(
    main_window, kept_folder, app, monkeypatch,
):
    """Check that editor launch receives no source and reports status guidance."""
    loaded = _record_editor_loads(monkeypatch)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    _prepare_window(main_window, kept_folder, _pipeline_json())
    panel = main_window._imaging_panel

    assert main_window._current_source_path() is None
    panel.launch_aip_window()
    try:
        assert panel._aip_window is not None
        assert loaded == [], "the processed folder must not be loaded"
        assert warnings == [], "guidance goes to the status text, not a dialog"
        status = panel._lbl_status.text()
        assert status.startswith(_EDITOR_GUIDANCE)
        assert len(status.splitlines()) == 2
    finally:
        _close_editor(panel, app)

    # Changing settings still leaves source resolution unavailable.
    panel.set_pipeline_json(_pipeline_json(sigma=2.0))
    assert main_window._current_source_path() is None
    assert loaded == []


def test_source_path_without_announcement_leaves_the_status_text(
    main_window, kept_folder, app,
):
    _prepare_window(main_window, kept_folder, _pipeline_json())
    panel = main_window._imaging_panel
    panel.set_status_text("")
    main_window.statusBar().clearMessage()

    # Display-cache preparation asks for the path only.
    assert main_window._current_source_path(announce=False) is None
    assert panel._lbl_status.text() == ""
    assert main_window.statusBar().currentMessage() == ""

    # The default call still explains why the editor gets no input.
    assert main_window._current_source_path() is None
    assert panel._lbl_status.text().startswith(_EDITOR_GUIDANCE)


def test_image_processing_source_loads_raw_and_resolves_original_path(
    main_window, tmp_path, app, monkeypatch,
):
    loaded = _record_editor_loads(monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    image = np.zeros((32, 32), np.uint8)
    image[8:24, 8:24] = 200
    for i in range(3):
        cv2.imwrite(str(raw / f"f_{i}.tif"), image)
    pipeline_json = _pipeline_json()
    _prepare_window(main_window, raw, pipeline_json)
    panel = main_window._imaging_panel

    panel.launch_aip_window()
    try:
        assert loaded == [str(raw)]
    finally:
        _close_editor(panel, app)

    # Check original-source resolution for a processed folder with its source present.
    result = imaging.run_imaging(raw, pipeline_json)
    assert result.ok and result.out_dir is not None
    main_window._loader.close()
    main_window._loader = ImageLoader.from_folder(str(result.out_dir))
    main_window._post_load()
    assert main_window._current_source_path() == raw.resolve()


# ----------------------------------------------------------
# separate reference inside the analysis thread
# ----------------------------------------------------------

def test_separate_reference_reuses_matching_orphan_and_rejects_changed_settings(
    kept_folder, tmp_path, monkeypatch,
):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    for i in range(3):
        cv2.imwrite(str(analysis / f"a_{i}.tif"), np.full((32, 32), 50, np.uint8))

    def forbidden_run(*_args, **_kwargs):
        pytest.fail("a processed reference folder must not be processed again")

    monkeypatch.setattr(imaging, "run_imaging", forbidden_run)
    loader = ImageLoader.from_folder(str(analysis))
    try:
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(kept_folder))
        worker = AnalysisThread(
            loader, DICParameters(), ref_config=cfg,
            reference_pipeline_json=_pipeline_json(),
        )
        assert worker._preprocess_separate_reference_source()
        assert worker._ref_config.source_path == str(kept_folder)

        errors: list[str] = []
        worker = AnalysisThread(
            loader, DICParameters(), ref_config=cfg,
            reference_pipeline_json=_pipeline_json(sigma=2.0),
        )
        worker.error.connect(errors.append)
        assert not worker._preprocess_separate_reference_source()
        assert len(errors) == 1 and errors[0].startswith(_REFERENCE_GUIDANCE)
        assert len(errors[0].splitlines()) == 2
    finally:
        loader.close()


# ----------------------------------------------------------
# reference preview
# ----------------------------------------------------------

def _prepare_reference_preview(main_window, kept_folder, pipeline_json, monkeypatch):
    _prepare_window(main_window, kept_folder, pipeline_json)
    main_window._chk_ref_avg.setChecked(True)
    main_window._combo_ref_source.setCurrentIndex(
        main_window._combo_ref_source.findData("same"))
    main_window._spin_ref_start.setValue(0)
    main_window._spin_ref_end.setValue(2)
    main_window._spin_ref_step.setValue(1)
    displayed: list[np.ndarray] = []
    monkeypatch.setattr(
        main_window, "_on_frame_ready",
        lambda frame, result: displayed.append(np.array(frame, copy=True)),
    )
    return displayed


def test_reference_preview_uses_matching_orphan_as_is(
    main_window, kept_folder, app, monkeypatch,
):
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    before_siblings = _siblings(kept_folder)
    displayed = _prepare_reference_preview(
        main_window, kept_folder, _pipeline_json(), monkeypatch)

    main_window._preview_averaged_reference()

    assert warnings == []
    verified = _wait_imaging_worker(main_window, app)
    assert verified.ok and verified.from_cache
    assert main_window._reference_preview_request is None
    expected_loader = ImageLoader.from_folder(str(kept_folder))
    try:
        expected = build_reference_from_config(
            expected_loader,
            ReferenceFrameConfig(
                enabled=True, use_range=True, ref_start=0, ref_end=2, ref_step=1),
        )
    finally:
        expected_loader.close()
    assert expected is not None and displayed
    np.testing.assert_array_equal(
        displayed[-1], np.clip(expected, 0, 255).astype(np.uint8))
    assert _siblings(kept_folder) == before_siblings


def test_reference_preview_stops_for_orphan_made_with_other_settings(
    main_window, kept_folder, monkeypatch,
):
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    before_siblings = _siblings(kept_folder)
    displayed = _prepare_reference_preview(
        main_window, kept_folder, _pipeline_json(sigma=2.0), monkeypatch)

    main_window._preview_averaged_reference()

    assert main_window._imaging_thread is None
    assert main_window._reference_preview_request is None
    assert displayed == []
    assert len(warnings) == 1 and warnings[0].startswith(_INPUT_GUIDANCE)
    assert _siblings(kept_folder) == before_siblings


# ----------------------------------------------------------
# batch analysis
# ----------------------------------------------------------

def _batch_preset(pipeline_json: str) -> dict:
    return {"imaging": {"enabled": True, "pipeline": json.loads(pipeline_json)}}


def test_batch_source_reuses_matching_orphan_and_rejects_changed_settings(kept_folder, monkeypatch):
    def forbidden_run(*_args, **_kwargs):
        pytest.fail("a processed folder must not be processed again")

    monkeypatch.setattr(imaging, "run_imaging", forbidden_run)
    path, reference = batch_module._prepare_batch_imaging_sources(
        kept_folder, None, _batch_preset(_pipeline_json()))
    assert path == kept_folder.resolve() and reference is None

    with pytest.raises(batch_module._BatchInputValidationError) as info:
        batch_module._prepare_batch_imaging_sources(
            kept_folder, None, _batch_preset(_pipeline_json(sigma=2.0)))
    message = str(info.value)
    assert message.startswith(f"{kept_folder.name} は画像処理済みのフォルダで")
    assert len(message.splitlines()) == 2


def test_batch_imaging_sources_refuse_orphan_that_does_not_match_its_inventory(
    kept_folder, monkeypatch,
):
    monkeypatch.setattr(
        imaging, "run_imaging",
        lambda *a, **kw: pytest.fail("a processed folder must not be processed again"))
    _remove_one_image(kept_folder)
    with pytest.raises(batch_module._BatchInputValidationError) as info:
        batch_module._prepare_batch_imaging_sources(
            kept_folder, None, _batch_preset(_pipeline_json()))
    message = str(info.value)
    assert message.startswith(
        f"{kept_folder.name} は画像処理済みのフォルダで、記録された画像と一致しないか")
    assert len(message.splitlines()) == 2


def test_batch_run_stops_before_start_for_orphan_with_incompatible_settings(
    main_window, kept_folder, tmp_path, monkeypatch,
):
    warnings: list[str] = []
    monkeypatch.setattr(
        batch_module.QMessageBox, "warning",
        lambda _parent, _title, text, *a, **kw: warnings.append(str(text)))
    monkeypatch.setattr(
        batch_module, "BatchAnalysisThread",
        lambda *a, **kw: pytest.fail("the batch must stop before it starts"),
    )
    _prepare_window(main_window, kept_folder, _pipeline_json(sigma=2.0))
    panel = main_window._batch_panel
    job = batch_module.BatchJob(
        path=kept_folder, fps=0.0, start_frame=0, end_frame=6, step=1,
        n_source_frames=6,
    )
    panel._jobs = [job]
    panel._table.setRowCount(0)
    panel._append_row(job)
    output = tmp_path / "batch_output"
    panel._edit_output.setText(str(output))

    panel._toggle_batch()

    assert panel._thread is None
    assert len(warnings) == 1
    assert warnings[0].startswith(f"{kept_folder.name} は画像処理済みのフォルダで")
    assert panel._lbl_status.text() == warnings[0]
    assert not output.exists(), "no output folder before the run is refused"


@pytest.fixture(autouse=True)
def _observe_imaging_completion(monkeypatch):
    from src.gui.imaging_panel import ImagingThread
    from PySide6.QtCore import Qt
    original = ImagingThread.__init__
    def observed_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        completed = []
        self._test_imaging_completions = completed
        self.finished_result.connect(completed.append, Qt.DirectConnection)
    monkeypatch.setattr(ImagingThread, "__init__", observed_init)
