"""Test batch TIFF inputs, preset overrides, and progress reporting.

Synthetic TIFF files exercise scanning and selected serial job paths.
Direct GUI slot calls check settings and progress updates.
"""

import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader, ResultExporter
from src.gui.app_window import MainWindow, METHOD_LABELS, OVERLAY_LABELS


# ----------------------------------------------------------
# Batch processing supports TIFF subfolders.
# ----------------------------------------------------------

def test_batch_panel_input_mode_combo(app):
    """Check the three input-mode labels and the default selection."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    modes = [
        panel._combo_input_mode.itemText(i)
        for i in range(panel._combo_input_mode.count())
    ]
    assert len(modes) == 3   # video, sequence-folder, and multipage TIFF modes
    for extension in ("AVI", "MP4", "MOV", "MKV"):
        assert extension in modes[0]
    assert "TIF" in modes[1]
    assert "TIFF" in modes[2]
    # The video-file mode is selected by default.
    assert panel._combo_input_mode.currentIndex() == 0
    panel.deleteLater()


def test_batch_panel_tif_subfolder_scan(app, tmp_path, monkeypatch):
    """Scanning the parent folder in TIF mode turns subfolders into BatchJobs."""
    # Suppress QMessageBox (prevent the info dialog from popping up and hanging the test)
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)

    # parent/sub1/Img*.tif, parent/sub2/Img*.tif
    rng = np.random.default_rng(0)
    for sub_name in ("specimen_A_tif", "specimen_B_tif"):
        sub = tmp_path / sub_name
        sub.mkdir()
        for i in range(3):
            img = (rng.random((48, 48)) * 255).astype(np.uint8)
            cv2.imwrite(str(sub / f"Img{i:06d}.tif"), img)
    # subfolders without direct TIF files are excluded
    (tmp_path / "non_tif_folder").mkdir()

    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    # switch to TIF mode
    panel._combo_input_mode.setCurrentIndex(1)
    panel._scan_tif_subfolders(str(tmp_path))

    # only the 2 subfolders are picked up
    assert len(panel._jobs) == 2
    job_names = sorted(j.path.name for j in panel._jobs)
    assert job_names == ["specimen_A_tif", "specimen_B_tif"]
    # each job has 3 frames
    for j in panel._jobs:
        assert j.n_source_frames == 3
        assert j.path.is_dir()
    panel.deleteLater()


def test_batch_panel_tif_scan_excludes_imaging_cache_and_staging(
        app, tmp_path, monkeypatch):
    """Preprocessing outputs beside a raw sequence are not separate jobs."""
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)

    raw = tmp_path / "seq1"
    raw.mkdir()
    cv2.imwrite(str(raw / "Img000000.tif"), np.zeros((16, 16), np.uint8))

    cache = tmp_path / "seq1_preprocessed_0123456789ab"
    cache.mkdir()
    cv2.imwrite(str(cache / "Img000000.tif"), np.zeros((16, 16), np.uint8))
    (cache / "manifest.json").write_text(json.dumps({
        "version": 1,
        "completed": True,
        "source": str(raw.resolve()),
        "pipeline_sha256": "0" * 64,
    }), encoding="utf-8")

    staging = tmp_path / (
        "seq1_preprocessed_0123456789ab.part.123.456." + "a" * 32
    )
    staging.mkdir()
    cv2.imwrite(str(staging / "Img000000.tif"), np.zeros((16, 16), np.uint8))

    previous_staging = tmp_path / (
        "seq1_aip_0123456789ab.part.123.456." + "b" * 32
    )
    previous_staging.mkdir()
    cv2.imwrite(
        str(previous_staging / "Img000000.tif"), np.zeros((16, 16), np.uint8)
    )

    from src.gui.batch_panel import BatchAnalysisPanel
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._combo_input_mode.setCurrentIndex(1)
    panel._scan_tif_subfolders(str(tmp_path))

    assert [job.path.name for job in panel._jobs] == ["seq1"]
    panel.deleteLater()


def test_batch_panel_multipage_tif_scan(app, tmp_path, monkeypatch):
    """Check two multipage TIFF jobs and exclusion of the single-page file."""
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    tifffile = pytest.importorskip("tifffile")

    rng = np.random.default_rng(0)
    stack = (rng.random((5, 48, 48)) * 255).astype(np.uint8)
    # Write the stack explicitly as grayscale pages.
    tifffile.imwrite(str(tmp_path / "stack_a.tif"), stack,
                     photometric="minisblack")
    tifffile.imwrite(str(tmp_path / "stack_b.tiff"), stack[:3],
                     photometric="minisblack")
    # Include one single-page file to check its exclusion.
    tifffile.imwrite(str(tmp_path / "Img000001.tif"), stack[0],
                     photometric="minisblack")

    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._combo_input_mode.setCurrentIndex(2)
    panel._scan_multipage_tifs(str(tmp_path))

    assert len(panel._jobs) == 2
    names = sorted(j.path.name for j in panel._jobs)
    assert names == ["stack_a.tif", "stack_b.tiff"]
    frames = sorted(j.n_source_frames for j in panel._jobs)
    assert frames == [3, 5]
    for j in panel._jobs:
        assert j.path.is_file()
    panel.deleteLater()


def test_batch_serial_runs_multipage_tif_and_saves_source_mode(app, tmp_path, monkeypatch):
    """A multipage TIFF job is analyzed by the serial batch, and the .dicproj is
    saved with source_mode set to multipage_tif."""
    tifffile = pytest.importorskip("tifffile")
    import zipfile, json as _json
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    rng = np.random.default_rng(1)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    stack = np.stack([base, base, base])
    tif_path = tmp_path / "multi.tif"
    tifffile.imwrite(str(tif_path), stack, photometric="minisblack")

    save_dir = tmp_path / "out"
    job = BatchJob(path=tif_path, fps=30.0, start_frame=0, end_frame=3,
                   step=1, n_source_frames=3)
    thread = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=save_dir,
        csv_root=None,
        max_workers=1,
    )
    thread._run_serial()

    projs = list(save_dir.glob("*.dicproj"))
    assert len(projs) == 1, "expected exactly one .dicproj for the multipage TIFF job"
    with zipfile.ZipFile(projs[0]) as zf:
        meta = _json.loads(zf.read("project.json").decode("utf-8"))
    assert meta.get("source_mode") == "multipage_tif"


def test_source_mode_for_path(app):
    """Check directory classification and the listed filename extensions."""
    from src.gui.batch_panel import _source_mode_for_path
    from pathlib import Path as _P
    import tempfile, os as _os
    with tempfile.TemporaryDirectory() as d:
        assert _source_mode_for_path(_P(d)) == "folder"
    assert _source_mode_for_path(_P("x/movie.avi")) == "video"
    assert _source_mode_for_path(_P("x/movie.MP4")) == "video"
    assert _source_mode_for_path(_P("x/stack.tif")) == "multipage_tif"
    assert _source_mode_for_path(_P("x/stack.TIFF")) == "multipage_tif"


# Progress reporting

def test_batch_overall_progress_is_frame_weighted(app):
    """Check frame-weighted progress for jobs assigned 100 and 5000 frames."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    from src.gui.batch_panel import BatchJob
    from pathlib import Path as _P
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._progress.setRange(0, 100)
    job = BatchJob(path=_P("x.avi"), fps=30.0, start_frame=0, end_frame=100,
                   step=1, n_source_frames=100)
    panel._jobs = [job, job]
    panel._table.setRowCount(2)
    panel._row_map = [0, 1]
    panel._completed_count = 0
    panel._error_count = 0
    panel._frames_per_job = [100, 5000]
    panel._total_frames = 5100
    panel._job_pct = {}

    # job 0 (100 frames) at 50% -> overall ~0.98% -> 0%
    panel._on_job_progress(0, 50)
    assert panel._progress.value() <= 1
    # job 0 finished -> 100% -> overall 1%
    panel._on_job_finished(0, "x")
    assert panel._progress.value() == int(100 / 5100 * 100)
    # job 1 (5000 frames) at 50% -> overall (100+2500)/5100 = 50%
    panel._on_job_progress(1, 50)
    assert panel._progress.value() == int((100 + 2500) / 5100 * 100)
    # the frame count appears in the bar text
    assert "5100" in panel._progress.format()
    panel.deleteLater()


def test_batch_overall_progress_error_counts_frames(app):
    """A failed job's frame count is also added to overall progress as processed."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    from src.gui.batch_panel import BatchJob
    from pathlib import Path as _P
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._progress.setRange(0, 100)
    job = BatchJob(path=_P("x.avi"), fps=30.0, start_frame=0, end_frame=100,
                   step=1, n_source_frames=100)
    panel._jobs = [job, job]
    panel._row_map = [0, 1]
    panel._completed_count = 0
    panel._error_count = 0
    panel._frames_per_job = [100, 100]
    panel._total_frames = 200
    panel._job_pct = {}
    # provide 2 dummy table rows since _set_row_status fails without rows
    panel._table.setRowCount(2)
    panel._on_job_error(0, "boom")
    assert panel._progress.value() == 50
    panel.deleteLater()


def test_batch_progress_slots_weight_frame_counts_and_ignore_stale_events(app):
    """Check sequential progress-slot updates for three jobs and a stale event."""
    from src.gui.batch_panel import BatchAnalysisPanel, BatchJob
    from src.core.dic_engine import DICParameters
    from pathlib import Path as _P
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._progress.setRange(0, 100)
    job = BatchJob(path=_P("x.avi"), fps=30.0, start_frame=0, end_frame=100,
                   step=1, n_source_frames=100)
    panel._jobs = [job, job, job]
    panel._table.setRowCount(3)
    panel._row_map = [0, 1, 2]
    panel._completed_count = 0
    panel._error_count = 0
    panel._frames_per_job = [100, 100, 100]
    panel._total_frames = 300
    panel._job_pct = {}

    # Deliver partial progress events for three jobs directly to the slot.
    panel._on_job_progress(0, 30)
    panel._on_job_progress(1, 60)
    panel._on_job_progress(2, 0)
    # overall = (30+60+0)/300 = 30%
    assert panel._progress.value() == 30
    # each job progresses further
    panel._on_job_progress(0, 100 - 1)   # 99
    panel._on_job_progress(2, 51)
    # (99+60+51)/300 = 70%
    assert panel._progress.value() == 70
    # a stale progress event arriving after completion must not roll 100 back
    panel._on_job_finished(1, "x")       # job1 → 100
    panel._on_job_progress(1, 5)         # stale value (should be ignored)
    assert panel._job_pct[1] == 100
    # (99+100+51)/300 = 83%
    assert panel._progress.value() == 83
    panel.deleteLater()


def test_direct_job_runner_emits_frame_progress_events(app, tmp_path):
    """Call the job runner directly and check queued (job, percent, done, total) events."""
    import cv2
    import queue as _q
    from src.gui.batch_panel import _run_one_job_in_subprocess

    folder = tmp_path / "seq"
    folder.mkdir()
    rng = np.random.default_rng(0)
    base = (rng.random((48, 48)) * 255).astype(np.uint8)
    for i in range(8):
        cv2.imwrite(str(folder / f"Img{i:06d}.tif"), base)

    pq = _q.Queue()
    save_dir = tmp_path / "out"
    result = _run_one_job_in_subprocess(
        {"path": str(folder), "n_source_frames": 8, "start_frame": 0,
         "end_frame": 8, "step": 1, "fps": 30.0},
        {"method": "TplMatch", "subset_size": 11, "step_size": 6, "search_range": 6},
        save_root_str=str(save_dir), csv_root_str=None,
        export_strain=False, export_displacement=False, ref_config_dict=None,
        cv2_threads=1, roi=None, extra_preset=None, job_idx=3, progress_queue=pq
    )
    assert result["status"] == "ok", result.get("message")
    events = []
    while True:
        try:
            events.append(pq.get_nowait())
        except _q.Empty:
            break
    assert events, "no progress events were queued"
    assert all(j == 3 for j, _p, _done, _total in events)
    assert all(0 <= p <= 99 for _j, p, _done, _total in events)
    assert all(done <= total == 7 for _j, _p, done, total in events)


# ----------------------------------------------------------
# Batch-only preset override.
# ----------------------------------------------------------

def test_batch_panel_preset_override_ui_exists(app):
    """BatchAnalysisPanel has UI elements for the preset override."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    # the label exists; default is GUI-synced (no override)
    assert hasattr(panel, "_lbl_preset_status")
    assert "シングル解析の現在値" in panel._lbl_preset_status.text()
    assert "[" not in panel._lbl_preset_status.text()
    assert panel._override_preset is None
    panel.deleteLater()


def test_batch_panel_preset_status_has_no_brackets_after_load_and_sync(
        app, tmp_path, monkeypatch):
    """The settings label stays free of "[" after loading a file and after syncing."""
    import src.gui.batch_panel as batch_panel_module
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    # The settings are checked when the file is chosen, so the file holds a
    # method name the product writes ("TplMatch" is ZNCC).
    preset = {"method": "TplMatch", "subset_size": 33, "step_size": 10}
    preset_path = tmp_path / "batch_preset.json"
    preset_path.write_text(json.dumps(preset), encoding="utf-8")
    monkeypatch.setattr(
        batch_panel_module.QFileDialog,
        "getOpenFileName",
        lambda *_a, **_k: (str(preset_path), ""),
    )

    notices = []
    monkeypatch.setattr(
        batch_panel_module.QMessageBox,
        "information",
        lambda _parent, title, message, *_args, **_kwargs:
            notices.append((title, message)),
    )

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    try:
        # after loading a file (_on_load_batch_preset)
        panel._on_load_batch_preset()
        assert len(notices) == 1
        assert notices[0] == (
            "設定の読み込み",
            "旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n"
            "同じデータでも、結果の数値が旧版と少し変わります。",
        )
        assert panel._override_preset == preset
        loaded_text = panel._lbl_preset_status.text()
        assert loaded_text == "<b>一括解析の設定:</b> ファイル " + preset_path.name
        assert "[" not in loaded_text

        # after syncing with the single-analysis tab (_on_sync_batch_preset_with_gui)
        panel._on_sync_batch_preset_with_gui()
        assert panel._override_preset is None
        synced_text = panel._lbl_preset_status.text()
        assert "シングル解析の現在値" in synced_text
        assert "[" not in synced_text
        assert len(notices) == 1
    finally:
        panel.deleteLater()


@pytest.mark.parametrize("contents", [
    # An image-processing preset, an output style, and a preset missing a key.
    {"schema_version": "1.0", "steps": []},
    {"dpi": 300, "label_fontsize": 20},
    {"method": "ZNCC", "subset_size": 21},
])
def test_batch_panel_refuses_a_file_that_is_not_an_analysis_preset(
        app, tmp_path, monkeypatch, contents):
    """The Presets folder holds other JSON files; none of them replaces the settings."""
    import src.gui.batch_panel as batch_panel_module
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    from src.i18n_catalog import EN

    path = tmp_path / "other.json"
    path.write_text(json.dumps(contents), encoding="utf-8")
    monkeypatch.setattr(
        batch_panel_module.QFileDialog, "getOpenFileName",
        lambda *_a, **_k: (str(path), ""))
    warnings, notices = [], []
    monkeypatch.setattr(
        batch_panel_module.QMessageBox, "warning",
        lambda _parent, title, message, *_args, **_kwargs:
            warnings.append((title, message)))
    monkeypatch.setattr(
        batch_panel_module.QMessageBox, "information",
        lambda *args, **kwargs: notices.append(args))

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    previous = {"method": "ZNCC", "subset_size": 41, "step_size": 8}
    panel._override_preset = previous
    panel._override_preset_path = "previous.json"
    status = panel._lbl_preset_status.text()
    try:
        panel._on_load_batch_preset()
        assert panel._override_preset is previous
        assert panel._override_preset_path == "previous.json"
        assert panel._lbl_preset_status.text() == status
        assert notices == []
        assert len(warnings) == 1
        title, message = warnings[0]
        assert title == "形式エラー"
        assert "解析プリセットではない" in message
        assert len(message.splitlines()) == 2
        assert EN[message].splitlines()[0].startswith("This file is not an analysis preset")
    finally:
        panel.deleteLater()


def test_batch_panel_preset_override_resolves(app):
    """When an override is set, _resolve_params prefers it."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    # params_provider returns subset_size=21
    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(subset_size=21, step_size=10)
    )

    # without an override, the provider is used
    p1 = panel._resolve_params()
    assert p1.subset_size == 21

    # once an override is set, it takes priority
    panel._override_preset = {
        "method": "TplMatch",
        "subset_size": 33,
        "step_size": 7,
        "search_range": 20,
        "update_reference": False,
    }
    p2 = panel._resolve_params()
    assert p2.subset_size == 33
    assert p2.step_size == 7
    assert p2.search_range == 20
    assert p2.update_reference is False

    # sync clears the override -> falls back to the provider
    panel._on_sync_batch_preset_with_gui()
    p3 = panel._resolve_params()
    assert p3.subset_size == 21
    assert panel._override_preset is None
    panel.deleteLater()


def test_job_completion_and_error_events_update_progress_counters(app):
    """Check counters and progress after directly delivered completion/error events."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    from unittest.mock import patch

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    # Configure five jobs for direct slot calls.
    panel._row_map = [0, 1, 2, 3, 4]
    panel._jobs = []
    for i in range(5):
        # Create placeholder table rows for status updates.
        panel._table.insertRow(i)
        from PySide6.QtWidgets import QTableWidgetItem
        for col in range(panel._table.columnCount()):
            panel._table.setItem(i, col, QTableWidgetItem(""))
        from src.gui.batch_panel import BatchJob
        from pathlib import Path
        panel._jobs.append(BatchJob(
            path=Path(f"/tmp/dummy_{i}.avi"),
            fps=30.0, start_frame=0, end_frame=10,
            step=1, n_source_frames=10,
        ))
    panel._completed_count = 0
    panel._error_count = 0
    panel._progress.setRange(0, 100)
    panel._progress.setValue(0)

    # job 1 finished -> 20%
    panel._on_job_finished(0, "/tmp/p1")
    assert panel._completed_count == 1
    assert panel._progress.value() == 20

    # job 2 finished -> 40%
    panel._on_job_finished(1, "/tmp/p2")
    assert panel._completed_count == 2
    assert panel._progress.value() == 40

    # errors also count toward completed count
    panel._on_job_error(2, "boom")
    assert panel._completed_count == 3
    assert panel._error_count == 1
    assert panel._progress.value() == 60
    panel.deleteLater()


def test_job_finished_switches_progress_from_indeterminate_to_determinate(app):
    """Check that a completion-slot call changes progress range from (0,0) to (0,100)."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    panel._row_map = [0, 1, 2]
    panel._completed_count = 0
    panel._error_count = 0

    # manually reproduce indeterminate mode
    panel._progress.setRange(0, 0)
    assert panel._progress.maximum() == 0

    # put dummy widgets in the row so _set_row_status doesn't fail
    from PySide6.QtWidgets import QTableWidgetItem
    from pathlib import Path
    from src.gui.batch_panel import BatchJob
    panel._jobs = []
    for i in range(3):
        panel._table.insertRow(i)
        for col in range(panel._table.columnCount()):
            panel._table.setItem(i, col, QTableWidgetItem(""))
        panel._jobs.append(BatchJob(
            path=Path(f"/tmp/dummy_{i}.avi"),
            fps=30.0, start_frame=0, end_frame=10,
            step=1, n_source_frames=10,
        ))

    # job 1 finished -> back to determinate, 1/3 ~= 33%
    panel._on_job_finished(0, "/tmp/p1")
    assert panel._progress.maximum() == 100
    assert panel._progress.value() == 33
    panel.deleteLater()


def test_batch_preset_bad_values(app, tmp_path, monkeypatch):
    """A batch file loads every value it can read and names the others.

    The values are not limited to the fields of the main window: a subset of
    255 is analysed as saved. An item without a field whose value cannot be
    used refuses the file, with its name, and keeps the previous settings.
    """
    import src.gui.batch_panel as batch_panel_module
    from src.gui.batch_panel import (
        BatchAnalysisPanel,
        _correction_params_from_preset,
        _tfilter_params_from_preset,
    )
    from src.gui.saved_settings import field_name_for_message
    from src.i18n import tr

    base = {"method": "TplMatch", "subset_size": 255, "step_size": 10,
            "analysis_input": "native"}
    bad = dict(
        base, search_range="far", update_reference="false",
        subpixel_method="lanczos", correction_enabled=True,
        correction_threshold=0, correction_window="x",
        tf_apply_on_output=True, tf_ma_on=True, tf_ma_window="abc",
        ref_custom_enabled=True, ref_source_mode="same", ref_start="a",
        ref_end=-1, ref_step=1, roi_enabled=True, roi=[0, 0, "w"],
    )
    path = tmp_path / "batch.json"
    monkeypatch.setattr(
        batch_panel_module.QFileDialog, "getOpenFileName",
        lambda *_a, **_k: (str(path), ""))
    boxes = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(
            batch_panel_module.QMessageBox, kind,
            lambda _parent, title, message, *_a, _kind=kind, **_k:
                boxes.append((_kind, title, message)))

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    try:
        path.write_text(json.dumps(bad), encoding="utf-8")
        panel._on_load_batch_preset()
        assert [box[0] for box in boxes] == ["information"], boxes
        override = panel._override_preset
        # Kept as saved, also outside the field range.
        assert override["subset_size"] == 255
        # Unreadable values are left out; the analysis uses its defaults.
        for key in ("search_range", "update_reference", "subpixel_method",
                    "correction_window", "tf_ma_window", "ref_start"):
            assert key not in override, key
        assert override["correction_threshold"] == 1.0
        assert override["roi_enabled"] is False
        params = panel._resolve_params()
        assert params.subset_size == 255
        assert params.search_range == 15
        assert params.update_reference is False
        assert params.subpixel_method == "parabola"
        config = panel._resolve_ref_config()
        assert config is not None and config.enabled
        assert panel._resolve_roi() is None
        assert _tfilter_params_from_preset(override) is not None
        assert _correction_params_from_preset(override) is not None
        lines = boxes[0][2].split("\n")
        assert lines[:2] == tr(
            "保存されていた値のうち、次の{n}項目は使えませんでした。\n"
            "項目ごとに、理由と代わりに使う値を示します。").format(n=8).split("\n")
        expected = [
            (field_name_for_message("探索範囲:"), "far"),
            (field_name_for_message("逐次参照更新"), "false"),
            (field_name_for_message("補間方法:"), "lanczos"),
            (field_name_for_message("解析範囲（ROI）"),),
            (field_name_for_message("参照フレーム"), "a"),
            (field_name_for_message("外れ値しきい値:"), "0"),
            (field_name_for_message("周囲の広さ:"), "x"),
            (field_name_for_message("移動平均"), "abc"),
        ]
        assert len(lines) == 2 + len(expected)
        for line, parts in zip(lines[2:], expected):
            for part in parts:
                assert part in line, (line, part)

        # An item without a field: refused with its name.
        boxes.clear()
        previous = panel._override_preset
        previous_path = panel._override_preset_path
        path.write_text(json.dumps(dict(base, icgn_max_iter="many")),
                        encoding="utf-8")
        panel._on_load_batch_preset()
        assert boxes == [("warning", tr("形式エラー"), tr(
            "画面にない項目「{name}」に使えない値が入っているため、この設定は読み込みませんでした。\n"
            "この項目を消すか、本ソフトウェアで保存し直してから読み込んでください。"
        ).format(name="icgn_max_iter"))]
        assert panel._override_preset is previous
        assert panel._override_preset_path == previous_path
    finally:
        panel.deleteLater()


@pytest.mark.parametrize("changes, key, used, field", [
    ({"correction_enabled": True, "correction_window": 20},
     "correction_window", 8, "周囲の広さ:"),
    ({"correction_enabled": True, "correction_window": 0},
     "correction_window", 1, "周囲の広さ:"),
    ({"ref_custom_enabled": True, "ref_step": 0}, "ref_step", 1, "ステップ:"),
    ({"ref_custom_enabled": True, "ref_start": -1}, "ref_start", 0, "開始:"),
])
def test_batch_preset_values_beyond_the_analysis_limits(
        app, tmp_path, monkeypatch, changes, key, used, field):
    """A value beyond a limit of the analysis itself takes that limit.

    The batch keeps values outside the field ranges, but a correction window
    of 20 turned the correction off at run time with only a log line, and a
    reference step of 0 stopped the run with a message naming no value.
    """
    import src.gui.batch_panel as batch_panel_module
    from src.gui.batch_panel import BatchAnalysisPanel, _correction_params_from_preset
    from src.gui.saved_settings import field_name_for_message

    base = {"method": "TplMatch", "subset_size": 21, "step_size": 10,
            "analysis_input": "native", "ref_source_mode": "same",
            "ref_start": 0, "ref_end": -1, "ref_step": 1,
            "correction_threshold": 2.0, "correction_window": 2,
            "correction_degree": 2, "correction_mode": "outliers_only"}
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(dict(base, **changes)), encoding="utf-8")
    monkeypatch.setattr(
        batch_panel_module.QFileDialog, "getOpenFileName",
        lambda *_a, **_k: (str(path), ""))
    boxes = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(
            batch_panel_module.QMessageBox, kind,
            lambda _parent, title, message, *_a, _kind=kind, **_k:
                boxes.append((_kind, title, message)))

    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    try:
        panel._on_load_batch_preset()
        assert [box[0] for box in boxes] == ["information"], boxes
        lines = boxes[0][2].split("\n")
        assert len(lines) == 3, lines
        assert field_name_for_message(field) in lines[2]
        assert str(changes[key]) in lines[2] and str(used) in lines[2]
        override = panel._override_preset
        assert override[key] == used
        if key.startswith("correction"):
            assert _correction_params_from_preset(
                panel._resolve_extra_preset()) is not None
        else:
            config = panel._resolve_ref_config()
            assert config.enabled and config.ref_step >= 1 and config.ref_start >= 0
    finally:
        panel.deleteLater()
