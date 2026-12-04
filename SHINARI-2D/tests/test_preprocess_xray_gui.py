"""GUI and CLI integration tests for X-ray OD preprocessing recipes and diagnostics."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QFont, QFontDatabase  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QScrollArea, QWidget  # noqa: E402

import src.i18n as i18n  # noqa: E402
from scripts import preprocess_batch as batch_cli  # noqa: E402
import src.gui.app_window as app_window_module  # noqa: E402
from src.gui.preprocess.batch_dialog import BatchDialog, batch_failure_message  # noqa: E402
from src.gui.preprocess.main_window import (  # noqa: E402
    ExportThread,
    MainWindow,
    _validate_tiff_output_folder,
    _PreprocessExportValidationError,
)
from src.gui.preprocess.pipeline_panel import PipelinePanel  # noqa: E402
from src.gui.preprocess.preview_pane import PreviewPane  # noqa: E402
from src.gui.preprocess.step_panel import (  # noqa: E402
    BCAdjustEditor,
    FixedUint16EncodingEditor,
    OpticalDensityEditor,
    SpatialSelfBackgroundEditor,
    TemporalAverageEditor,
    TemporalSpikeRemovalEditor,
)
from src.gui.user_errors import _step_title, user_error_message  # noqa: E402
from src.preprocess.batch import (  # noqa: E402
    ERROR_BACKGROUND_RANGE,
    ERROR_FIXED_UINT16_COMBINATION,
    ERROR_FRAME_RANGE,
    ERROR_IMAGECODECS_UNAVAILABLE,
    BatchTask,
    run_batch,
)
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.stack_io import ImageStack  # noqa: E402
from src.preprocess.steps import (  # noqa: E402
    BCAdjustStep,
    FixedUint16EncodingStep,
    GaussianBlurStep,
    I0CorrectionStep,
    OpticalDensityStep,
    SpatialSelfBackgroundStep,
    TemporalAverageStep,
    TemporalSpikeRemovalStep,
)
from src.preprocess.steps import fixed_uint16_encoding as fixed_mod  # noqa: E402
from src.preprocess.steps.base import (  # noqa: E402
    BackgroundImageMissingError,
    BackgroundRangeError,
    FixedUint16CombinationError,
    FrameRangeError,
)


_LANGS = ("ja", "en", "fr")


def _x_ray_recipe(*, background: str = "") -> ProcessingPipeline:
    """The step order of the 100 Hz X-ray recipe, built here instead of read from a preset."""
    return ProcessingPipeline([
        TemporalSpikeRemovalStep(spatial_ksize=3, base_offset=16.0, median_divisor=32.0, polarity="bright"),
        TemporalAverageStep(n_frames=7, mode="centered", weights="gaussian", sigma_frames=0.5),
        OpticalDensityStep(bg_path=background, bg_start_1based=1, bg_end_1based=200, bg_step=1, sample_floor=1.0),
        SpatialSelfBackgroundStep(
            mode="subtract_2d_then_smooth_2d", bg_sigma=48.0, bg_ksize=385, smooth_sigma=1.2, smooth_ksize=11,
        ),
        FixedUint16EncodingStep(
            compression_mode="deflate_pred2", preserve_source_filenames=True, embed_provenance_description=True,
        ),
        BCAdjustStep(),
    ])


def _horizontal_recipe() -> ProcessingPipeline:
    """The step order of the horizontal-only recipe (uniform average, one-direction subtraction)."""
    return ProcessingPipeline([
        TemporalAverageStep(n_frames=7, mode="centered", weights="uniform"),
        OpticalDensityStep(bg_path="", bg_start_1based=1, bg_end_1based=197, bg_step=4, sample_floor=1.0),
        SpatialSelfBackgroundStep(
            mode="smooth_2d_then_subtract_x1d", bg_sigma=12.0, bg_ksize=97, smooth_sigma=3.4, smooth_ksize=0,
        ),
        FixedUint16EncodingStep(compression_mode="deflate_pred2"),
        BCAdjustStep(),
    ])


def _content_fits(panel: PipelinePanel) -> bool:
    """The step list is no wider than its visible width (no part cut off on the right)."""
    return panel._steps_container.minimumSizeHint().width() <= panel._scroll.viewport().width()


def _display_lines(label) -> int:
    """Lines a WrappingLabel shows at its current width (it inserts its own breaks)."""
    return label.text().count("\n") + 1


@pytest.fixture
def real_fonts(app):
    """Measure widths with Windows fonts: offscreen Qt otherwise draws one-width boxes."""
    registered = []
    previous = QFont(app.font())
    fonts_dir = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows") / "Fonts"
    for filename in ("meiryo.ttc", "segoeui.ttf", "segoeuib.ttf"):
        path = fonts_dir / filename
        if path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id >= 0:
                registered.append(font_id)
    families = QFontDatabase.families()
    if "Meiryo" not in families or "Segoe UI" not in families:
        for font_id in registered:
            QFontDatabase.removeApplicationFont(font_id)
        pytest.skip("Meiryo and Segoe UI are needed to measure the text")
    app.setFont(QFont("Meiryo", 9))
    try:
        yield
    finally:
        app.setFont(previous)
        for font_id in reversed(registered):
            QFontDatabase.removeApplicationFont(font_id)


def _wait_until(app, predicate, *, timeout_sec: float = 120.0) -> None:
    # Generous limit: the wait ends as soon as the worker finishes, but a shared
    # Workstation under load can take far longer than 10 s for one preview.
    deadline = time.monotonic() + timeout_sec
    while not predicate():
        app.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt worker")
        time.sleep(0.01)
    app.processEvents()


def _write_uint16_seq(folder: Path, frames: list[np.ndarray], *, start: int = 1) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for k, arr in enumerate(frames):
        tifffile.imwrite(
            str(folder / f"frame_{start + k:06d}.tif"),
            np.asarray(arr, dtype=np.uint16),
            photometric="minisblack",
        )
    return folder


@pytest.mark.parametrize("lang", ["ja", "en", "fr"])
def test_xray_recipes_and_new_editors_fit_240px_sidebar(app, real_fonts, monkeypatch, lang: str):
    monkeypatch.setattr(i18n, "_LANG", lang)
    for recipe_name, make_recipe in (("x_ray", _x_ray_recipe), ("horizontal", _horizontal_recipe)):
        pipeline = make_recipe()

        panel = PipelinePanel()
        try:
            panel.setFixedWidth(240)
            panel.resize(240, 620)
            panel.set_pipeline(pipeline)
            panel.show()
            app.processEvents()

            # Check scroll area never turns on horizontal scrollbar and editors match types
            scroll = panel.findChild(QScrollArea)
            assert scroll is not None
            assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
            # Nothing is cut off on the right (the OD buttons and the remove buttons stay visible).
            assert _content_fits(panel), (recipe_name, lang)
            if recipe_name == "x_ray":
                assert any(isinstance(ed, TemporalSpikeRemovalEditor) for ed in panel._editors)
            assert any(isinstance(ed, OpticalDensityEditor) for ed in panel._editors)
            assert any(isinstance(ed, SpatialSelfBackgroundEditor) for ed in panel._editors)
            assert any(isinstance(ed, FixedUint16EncodingEditor) for ed in panel._editors)
            tavg = next(ed for ed in panel._editors if isinstance(ed, TemporalAverageEditor))
            assert tavg.weights_combo.count() == 2

            # Trigger conflict warning when adding conflicting step after FixedUint16EncodingStep
            panel.pipeline.add_step(GaussianBlurStep())
            panel._rebuild_editors()
            panel._refresh_integer_output()
            app.processEvents()
            fixed_ed = next(ed for ed in panel._editors if isinstance(ed, FixedUint16EncodingEditor))
            assert not fixed_ed.fixed_warning.isHidden()
            assert fixed_ed.fixed_warning.text().strip()
        finally:
            panel.close()
            panel.deleteLater()
            app.processEvents()


def test_preview_worker_diagnostics_single_frame_and_batch_parity(app, tmp_path: Path):
    rng = np.random.default_rng(11)
    bg_dir = _write_uint16_seq(tmp_path / "bg", [np.full((24, 32), 500, dtype=np.uint16) for _ in range(4)])
    raw_arrs = [(400 + rng.integers(-5, 6, size=(24, 32))).astype(np.uint16) for _ in range(10)]
    raw_arrs[4][10, 12] = 980  # single bright spike at frame index 4
    raw_dir = _write_uint16_seq(tmp_path / "raw", raw_arrs)

    pipe = ProcessingPipeline([
        TemporalSpikeRemovalStep(spatial_ksize=3, base_offset=16.0, median_divisor=32.0, polarity="bright"),
        TemporalAverageStep(n_frames=5, mode="centered", weights="gaussian", sigma_frames=0.5),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=4, bg_step=1),
        SpatialSelfBackgroundStep(mode="subtract_2d_then_smooth_2d", bg_sigma=4.0, bg_ksize=11, smooth_sigma=1.0, smooth_ksize=5),
        FixedUint16EncodingStep(compression_mode="deflate_pred2", preserve_source_filenames=True),
        BCAdjustStep(),
    ])

    win = MainWindow()
    try:
        win.show()
        app.processEvents()
        # Initially no diagnostic steps -> diagnostic mode combo hidden
        assert win.preview.after_mode_combo.isVisible() is False

        win._load_source(str(raw_dir))
        win.pipeline_panel.set_pipeline(ProcessingPipeline.from_json(pipe.to_json()))
        win.preview.set_current_index(4)
        _wait_until(app, lambda: win._preview_worker is not None or not win._preview_timer.isActive())
        win._update_preview_now()
        _wait_until(app, lambda: win._preview_worker is None)

        # Both Removed low-frequency background and Spike mask are now visible
        assert win.preview.after_mode_combo.isVisible() is True
        mode_keys = [
            win.preview.after_mode_combo.itemData(i)
            for i in range(win.preview.after_mode_combo.count())
        ]
        assert mode_keys == ["after", "removed_bg", "spike_mask"]
        assert "1" in win.preview.spike_info_label.text()

        # Verify pixel-exact parity with batch output for frame 4 (1-based frame_000005.tif)
        out_batch = tmp_path / "batch_out"
        res = run_batch(pipe, [BatchTask(name="b", input_path=raw_dir, output_tiff_folder=out_batch)], fps=30.0)
        assert res[0].status == "ok"
        seq = pipe.composed_sequence(win.stack)
        after_arr, _ = seq.frame_with_meta(4)
        assert np.array_equal(after_arr.astype(np.uint16), tifffile.imread(str(out_batch / "frame_000005.tif")))

        # Disabling spatial & spike steps hides diagnostic combo again
        for s in win.pipeline_panel.pipeline.steps:
            if isinstance(s, (SpatialSelfBackgroundStep, TemporalSpikeRemovalStep)):
                s.enabled = False
        win.pipeline_panel.pipeline_changed.emit()
        assert win.preview.after_mode_combo.isVisible() is False

        # Single-frame preview shows unassessed spike state
        for s in win.pipeline_panel.pipeline.steps:
            if isinstance(s, TemporalSpikeRemovalStep):
                s.enabled = True
        single_path = tmp_path / "single.tif"
        tifffile.imwrite(str(single_path), raw_arrs[4], photometric="minisblack")
        win._load_source(str(single_path))
        win._update_preview_now()
        _wait_until(app, lambda: win._preview_worker is None)
        assert win.preview.spike_info_label.isVisible()
        assert "未評価" in win.preview.spike_info_label.text() or "Unassessed" in win.preview.spike_info_label.text() or "Non évalué" in win.preview.spike_info_label.text()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_export_thread_range_folder_validation_and_cli(app, tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(21)
    bg_dir = _write_uint16_seq(tmp_path / "bg", [np.full((24, 32), 500, dtype=np.uint16) for _ in range(4)])
    raw_dir = _write_uint16_seq(tmp_path / "raw", [rng.integers(320, 480, size=(24, 32), dtype=np.uint16) for _ in range(8)])

    pipe = ProcessingPipeline([
        TemporalSpikeRemovalStep(),
        TemporalAverageStep(n_frames=5, mode="centered", weights="gaussian", sigma_frames=0.5),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=4, bg_step=1),
        SpatialSelfBackgroundStep(mode="subtract_2d_then_smooth_2d", bg_sigma=4.0, bg_ksize=11, smooth_sigma=1.0, smooth_ksize=5),
        FixedUint16EncodingStep(compression_mode="deflate_pred2", preserve_source_filenames=True),
        BCAdjustStep(),
    ])

    out_dir = tmp_path / "gui_export"
    stack = ImageStack.from_path(str(raw_dir))
    done_payload: list = []
    err_payload: list = []
    thread = ExportThread(
        pipeline=pipe,
        stack=stack,
        ref_slice=0,
        mode="tiff_folder",
        out_tiff_folder=out_dir,
        frame_start_1based=3,
        frame_end_1based=6,
    )
    thread.done.connect(lambda p, ctx: done_payload.append((p, ctx)))
    thread.failed.connect(lambda m: err_payload.append(m))
    thread.start()
    _wait_until(app, lambda: not thread.isRunning())
    stack.close()
    assert not err_payload
    assert len(done_payload) == 1
    assert [p.name for p in sorted(out_dir.glob("*.tif"))] == [
        "frame_000003.tif", "frame_000004.tif", "frame_000005.tif", "frame_000006.tif",
    ]
    assert (out_dir / ".shinari_preprocess_manifest.json").is_file()
    _validate_tiff_output_folder(out_dir)  # must allow re-targeting same folder

    # Reject unrelated files
    (out_dir / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(_PreprocessExportValidationError):
        _validate_tiff_output_folder(out_dir)

    # CLI integration + exit code 2 validation (the settings file is written
    # here, so the test does not depend on presets outside the public files)
    preset_file = tmp_path / "x_ray_recipe.json"
    preset_file.write_text(_x_ray_recipe().to_json(), encoding="utf-8")
    cli_out = tmp_path / "cli_out"
    rc = batch_cli.main([
        "--preset", str(preset_file),
        "--inputs", str(raw_dir),
        "--output-dir", str(cli_out),
        "--tiff-folder",
        "--no-tiff",
        "--no-avi",
        "--frame-start", "3",
        "--frame-end", "5",
        "--bg-path", str(bg_dir),
        "--bg-start", "1",
        "--bg-end", "4",
        "--bg-step", "1",
    ])
    assert rc == 0
    proc_folder = cli_out / "raw_processed"
    assert [p.name for p in sorted(proc_folder.glob("*.tif"))] == [
        "frame_000003.tif", "frame_000004.tif", "frame_000005.tif",
    ]

    # Exit code 2: invalid frame range
    assert batch_cli.main([
        "--preset", str(preset_file),
        "--inputs", str(raw_dir),
        "--output-dir", str(cli_out),
        "--tiff-folder", "--no-tiff", "--no-avi",
        "--frame-start", "5", "--frame-end", "3",
    ]) == 2

    # Exit code 2: non-positive pixel in background
    bad_bg = tmp_path / "bad_bg.tif"
    tifffile.imwrite(str(bad_bg), np.zeros((24, 32), dtype=np.uint16), photometric="minisblack")
    assert batch_cli.main([
        "--preset", str(preset_file),
        "--inputs", str(raw_dir),
        "--output-dir", str(cli_out),
        "--tiff-folder", "--no-tiff", "--no-avi",
        "--bg-path", str(bad_bg),
    ]) == 2

    # Exit code 2: missing imagecodecs when deflate_pred2 requested
    monkeypatch.setattr(fixed_mod, "has_imagecodecs", lambda: False)
    assert batch_cli.main([
        "--preset", str(preset_file),
        "--inputs", str(raw_dir),
        "--output-dir", str(cli_out),
        "--tiff-folder", "--no-tiff", "--no-avi",
        "--bg-path", str(bg_dir), "--bg-end", "4",
    ]) == 2

    # Exit code 2: conflicting I0 save_uint16 + FixedUint16EncodingStep
    monkeypatch.undo()
    conflict_json = tmp_path / "conflict.json"
    conflict_json.write_text(
        ProcessingPipeline([I0CorrectionStep(save_uint16=True, bg_path=str(bg_dir / "frame_000001.tif")), FixedUint16EncodingStep()]).to_json(),
        encoding="utf-8",
    )
    assert batch_cli.main([
        "--preset", str(conflict_json),
        "--inputs", str(raw_dir),
        "--output-dir", str(cli_out),
        "--no-avi",
    ]) == 2


# ----------------------------------------------------------------------
# Step names shared by every table that shows them
# ----------------------------------------------------------------------

def _batch_summary_names(pipeline: ProcessingPipeline) -> list:
    fake = type("FakeDialog", (), {})()
    fake.pipeline = pipeline
    fake._run_pipeline = None
    return BatchDialog._format_pipeline(fake)


@pytest.mark.parametrize("lang", _LANGS)
def test_renamed_steps_use_one_name_in_menu_editor_batch_list_and_errors(app, monkeypatch, lang):
    monkeypatch.setattr(i18n, "_LANG", lang)
    blur_name = i18n.tr("ガウシアンブラー減算")
    outlier_name = i18n.tr("時間方向外れ値除去")
    panel = PipelinePanel()
    try:
        menu = [panel._add_combo.itemData(i) for i in range(panel._add_combo.count())]
        assert menu.index("ガウシアンブラー減算") == menu.index("ガウシアンブラー") + 1
        assert menu.index("時間方向外れ値除去") == menu.index("外れ値除去") + 1
        panel.set_pipeline(ProcessingPipeline([SpatialSelfBackgroundStep(), TemporalSpikeRemovalStep()]))
        assert [ed.title() for ed in panel._editors] == [blur_name, outlier_name]
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()
    lines = _batch_summary_names(
        ProcessingPipeline([SpatialSelfBackgroundStep(), TemporalSpikeRemovalStep()])
    )
    assert lines == [f"✓ {blur_name}", f"✓ {outlier_name}"]
    assert _step_title("spatial_self_background") == blur_name
    assert _step_title("temporal_spike_removal") == outlier_name


# ----------------------------------------------------------------------
# ［ガウシアンブラー減算］
# ----------------------------------------------------------------------

def test_blur_subtraction_added_from_the_menu_uses_automatic_widths(app):
    panel = PipelinePanel()
    try:
        panel._add_combo.setCurrentIndex(panel._add_combo.findData("ガウシアンブラー減算"))
        panel._on_add_clicked()
        [step] = panel.pipeline.steps
        assert isinstance(step, SpatialSelfBackgroundStep)
        assert (step.bg_ksize, step.smooth_ksize) == (0, 0)
        # Since 1.28.2 a new step does not smooth and says so on screen.
        assert (step.bg_sigma, step.smooth_sigma) == (48.0, 0.0)
        [editor] = panel._editors
        assert isinstance(editor, SpatialSelfBackgroundEditor)
        assert editor.smooth_sigma_spin.value() == 0.0
        assert editor.smooth_sigma_spin.text() == i18n.tr("平滑なし")
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_blur_subtraction_sigma_edits_return_to_the_automatic_width(app):
    step = SpatialSelfBackgroundStep(bg_sigma=48.0, bg_ksize=385, smooth_sigma=1.2, smooth_ksize=11)
    editor = SpatialSelfBackgroundEditor(step)
    try:
        # Opening the editor leaves a loaded file's widths alone.
        assert (step.bg_ksize, step.smooth_ksize) == (385, 11)
        assert editor.width_note.isHidden()
        editor.bg_sigma_spin.setValue(30.0)
        assert step.bg_sigma == 30.0
        assert (step.bg_ksize, step.smooth_ksize) == (0, 11)
        editor.smooth_sigma_spin.setValue(0.0)
        assert step.smooth_sigma == 0.0
        assert step.smooth_ksize == 0
        assert editor.smooth_sigma_spin.text() == i18n.tr("平滑なし")
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


def test_blur_subtraction_shows_a_loaded_width_only_when_it_differs(app):
    odd = SpatialSelfBackgroundEditor(SpatialSelfBackgroundStep(bg_sigma=13.0, bg_ksize=79))
    try:
        assert not odd.width_note.isHidden()
        assert "79" in odd.width_note.full_text()
        odd.bg_sigma_spin.setValue(14.0)
        assert odd.width_note.isHidden()
    finally:
        odd.close()
        odd.deleteLater()
    for params in (
        dict(mode="subtract_2d_then_smooth_2d", bg_sigma=48.0, bg_ksize=385, smooth_sigma=1.2, smooth_ksize=11),
        dict(mode="smooth_2d_then_subtract_x1d", bg_sigma=12.0, bg_ksize=97, smooth_sigma=3.4, smooth_ksize=0),
        dict(mode="subtract_2d_then_smooth_2d", bg_sigma=48.0, bg_ksize=0, smooth_sigma=0.0, smooth_ksize=0),
    ):
        editor = SpatialSelfBackgroundEditor(SpatialSelfBackgroundStep(**params))
        try:
            assert editor.width_note.isHidden(), params
        finally:
            editor.close()
            editor.deleteLater()
    app.processEvents()


@pytest.mark.parametrize("lang", _LANGS)
def test_conditional_step_notes_fit_two_lines_in_a_240px_sidebar(app, real_fonts, monkeypatch, lang):
    monkeypatch.setattr(i18n, "_LANG", lang)
    panel = PipelinePanel()
    try:
        panel.setFixedWidth(240)
        panel.resize(240, 620)
        panel.set_pipeline(ProcessingPipeline([
            OpticalDensityStep(),
            TemporalSpikeRemovalStep(),
            SpatialSelfBackgroundStep(bg_sigma=13.0, bg_ksize=79, smooth_sigma=1.2, smooth_ksize=15),
            FixedUint16EncodingStep(fail_on_clip=False),
            BCAdjustStep(),
        ]))
        panel.show()
        app.processEvents()
        assert _content_fits(panel)
        spike = next(ed for ed in panel._editors if isinstance(ed, TemporalSpikeRemovalEditor))
        blur = next(ed for ed in panel._editors if isinstance(ed, SpatialSelfBackgroundEditor))
        assert not spike.placement_note.isHidden()
        assert not blur.width_note.isHidden()
        assert "79" in blur.width_note.full_text() and "15" in blur.width_note.full_text()
        for note in (spike.placement_note, blur.width_note):
            assert _display_lines(note) <= 2, (lang, note.full_text(), note.text())
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("lang", _LANGS)
def test_od_path_field_and_measure_button_stay_readable_in_a_240px_sidebar(
    app, real_fonts, monkeypatch, lang,
):
    """With the application style, the OD path field gets the full row width
    (beside the label and the buttons it showed about 5 characters in Japanese),
    its tooltip shows the whole path, and the region buttons (［測定範囲を選択］,
    ［補正範囲を選択］) are not cut off, also beside a vertical scroll bar."""
    from src.gui.preprocess.step_panel import FixedPatternRemovalEditor
    from src.gui.styles import get_app_style
    from src.preprocess.steps import FixedPatternRemovalStep

    monkeypatch.setattr(i18n, "_LANG", lang)
    path = r"C:\Data\2026-11-20\sample_A\background_frames"
    panel = PipelinePanel()
    try:
        panel.setStyleSheet(get_app_style())
        panel.setFixedWidth(240)
        panel.resize(240, 620)
        panel.set_pipeline(ProcessingPipeline([
            OpticalDensityStep(bg_path=path), FixedPatternRemovalStep(), BCAdjustStep(),
        ]))
        panel.show()
        app.processEvents()
        assert panel._scroll.verticalScrollBar().isVisible()
        assert _content_fits(panel)
        od = next(ed for ed in panel._editors if isinstance(ed, OpticalDensityEditor))
        assert od.bg_edit.width() >= 150, (lang, od.bg_edit.width())
        viewport = panel._scroll.viewport()
        for button in (od.bg_file_button, od.bg_dir_button):
            assert button.mapTo(viewport, button.rect().topRight()).x() < viewport.width()
        assert od.bg_edit.toolTip().endswith("\n" + path)
        assert od.bg_edit.toolTip().count("\n") == 1
        for editor_type in (BCAdjustEditor, FixedPatternRemovalEditor):
            button = next(ed for ed in panel._editors if isinstance(ed, editor_type)).pick_button
            assert button.sizeHint().width() <= button.width(), (
                lang, button.text(), button.sizeHint().width(), button.width(),
            )
        od.bg_edit.setText("")
        od._on_bg_text()
        assert "\n" not in od.bg_edit.toolTip()
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# ［時間方向外れ値除去］
# ----------------------------------------------------------------------

def test_temporal_outlier_threshold_takes_decimals_and_keeps_the_polarity_keys(app):
    step = TemporalSpikeRemovalStep()
    editor = TemporalSpikeRemovalEditor(step)
    try:
        assert editor.offset_spin.decimals() == 3
        editor.offset_spin.setValue(0.05)
        assert step.base_offset == pytest.approx(0.05)
        assert [editor.pol_combo.itemData(i) for i in range(editor.pol_combo.count())] == [
            "bright", "dark", "both",
        ]
        assert [editor.pol_combo.itemText(i) for i in range(editor.pol_combo.count())] == [
            i18n.tr("明るい点"), i18n.tr("暗い点"), i18n.tr("明暗両方"),
        ]
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


def _placement_note_shown(app, steps) -> bool:
    panel = PipelinePanel()
    try:
        panel.set_pipeline(ProcessingPipeline(steps))
        app.processEvents()
        editor = next(ed for ed in panel._editors if isinstance(ed, TemporalSpikeRemovalEditor))
        return not editor.placement_note.isHidden()
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_temporal_outlier_note_appears_only_after_a_small_value_step(app):
    assert _placement_note_shown(app, [OpticalDensityStep(), TemporalSpikeRemovalStep()])
    assert _placement_note_shown(app, [I0CorrectionStep(), TemporalSpikeRemovalStep()])
    assert not _placement_note_shown(app, [TemporalSpikeRemovalStep(), OpticalDensityStep()])
    assert not _placement_note_shown(app, [SpatialSelfBackgroundStep(), TemporalSpikeRemovalStep()])
    disabled_od = OpticalDensityStep()
    disabled_od.enabled = False
    assert not _placement_note_shown(app, [disabled_od, TemporalSpikeRemovalStep()])
    disabled_spike = TemporalSpikeRemovalStep()
    disabled_spike.enabled = False
    assert not _placement_note_shown(app, [OpticalDensityStep(), disabled_spike])

    # Lowering the threshold below 1 hides the note.
    panel = PipelinePanel()
    try:
        panel.set_pipeline(ProcessingPipeline([OpticalDensityStep(), TemporalSpikeRemovalStep()]))
        editor = next(ed for ed in panel._editors if isinstance(ed, TemporalSpikeRemovalEditor))
        assert not editor.placement_note.isHidden()
        editor.offset_spin.setValue(0.05)
        assert editor.placement_note.isHidden()
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# Steps added after the fixed 16-bit encoding
# ----------------------------------------------------------------------

def test_steps_added_from_the_menu_go_before_the_fixed_16bit_encoding(app):
    panel = PipelinePanel()
    try:
        panel.set_pipeline(ProcessingPipeline([
            OpticalDensityStep(), FixedUint16EncodingStep(compression_mode="none"), BCAdjustStep(),
        ]))
        panel._add_combo.setCurrentIndex(panel._add_combo.findData("ガウシアンブラー"))
        panel._on_add_clicked()
        names = [step.name for step in panel.pipeline.steps]
        assert names == ["optical_density", "gaussian_blur", "fixed_uint16_encoding", "bc_adjust"]
        assert [ed.step.name for ed in panel._editors] == names
        layout_order = [
            panel._steps_layout.itemAt(i).widget() for i in range(panel._steps_layout.count() - 1)
        ]
        assert layout_order == panel._editors
        fixed_ed = next(ed for ed in panel._editors if isinstance(ed, FixedUint16EncodingEditor))
        assert fixed_ed.fixed_warning.isHidden()

        panel._add_combo.setCurrentIndex(panel._add_combo.findData("表示輝度範囲の測定"))
        panel._on_add_clicked()
        assert panel.pipeline.steps[-1].name == "bc_adjust"
        assert panel.pipeline.steps[-2].name == "bc_adjust"

        # Adding and removing at once leaves no deferred call on a deleted editor.
        panel._add_combo.setCurrentIndex(panel._add_combo.findData("外れ値除去"))
        panel._on_add_clicked()
        added = next(ed for ed in panel._editors if ed.step.name == "outlier_removal")
        added.remove_requested.emit()
        for _ in range(5):
            app.processEvents()
        assert all(ed.step.name != "outlier_removal" for ed in panel._editors)
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()

    plain = PipelinePanel()
    try:
        plain.set_pipeline(ProcessingPipeline([OpticalDensityStep()]))
        plain._add_combo.setCurrentIndex(plain._add_combo.findData("ガウシアンブラー"))
        plain._on_add_clicked()
        assert [step.name for step in plain.pipeline.steps] == ["optical_density", "gaussian_blur"]
    finally:
        plain.close()
        plain.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("lang", _LANGS)
def test_fixed_16bit_guidance_names_actions_the_window_offers(monkeypatch, lang):
    monkeypatch.setattr(i18n, "_LANG", lang)
    after = user_error_message(FixedUint16CombinationError(
        reason="other_step_after", conflict_step_name="gaussian_blur",
    ))
    assert after.count("\n") == 1
    assert i18n.tr("ガウシアンブラー") in after
    assert "並び替え" not in after
    codecs = user_error_message(FixedUint16CombinationError(
        reason="imagecodecs_unavailable", conflict_step_name="deflate_pred2",
    ))
    assert codecs.count("\n") == 1
    assert "deflate_pred2" not in codecs
    assert "Deflate + Predictor=2" in codecs
    for kind in (
        ERROR_FIXED_UINT16_COMBINATION, ERROR_IMAGECODECS_UNAVAILABLE,
        ERROR_BACKGROUND_RANGE, ERROR_FRAME_RANGE,
    ):
        message = batch_failure_message(kind)
        assert message.count("\n") == 1, kind
        assert "予期しない問題" not in message


# ----------------------------------------------------------------------
# Measured display range with an input open
# ----------------------------------------------------------------------

@pytest.mark.parametrize("lang", _LANGS)
@pytest.mark.parametrize("size", [(820, 620), None], ids=["820x620", "default"])
def test_measured_range_after_fixed_16bit_keeps_the_step_list_inside_the_window(
    app, real_fonts, tmp_path: Path, monkeypatch, lang, size,
):
    monkeypatch.setattr(i18n, "_LANG", lang)
    rng = np.random.default_rng(5)
    bg_dir = _write_uint16_seq(tmp_path / "bg", [np.full((24, 32), 500, dtype=np.uint16) for _ in range(4)])
    raw_dir = _write_uint16_seq(
        tmp_path / "raw", [rng.integers(320, 480, size=(24, 32), dtype=np.uint16) for _ in range(12)],
    )
    pipeline = ProcessingPipeline([
        TemporalAverageStep(n_frames=3, mode="centered", weights="uniform"),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=4, bg_step=1),
        SpatialSelfBackgroundStep(bg_sigma=4.0, smooth_sigma=1.0),
        FixedUint16EncodingStep(compression_mode="none"),
        BCAdjustStep(),
    ])
    win = MainWindow()
    try:
        if size is not None:
            win.resize(*size)
        win.show()
        app.processEvents()
        win._load_source(str(raw_dir))
        win.pipeline_panel.set_pipeline(pipeline)
        _wait_until(app, lambda: win._preview_worker is not None or not win._preview_timer.isActive())
        win._update_preview_now()
        _wait_until(app, lambda: win._preview_worker is None)
        app.processEvents()
        bc = next(ed for ed in win.pipeline_panel._editors if isinstance(ed, BCAdjustEditor))
        measured = bc.measured_label.full_text()
        assert measured != i18n.tr("測定値: 未測定")
        assert ".0000" not in measured
        assert _content_fits(win.pipeline_panel), (
            win.pipeline_panel._steps_container.minimumSizeHint().width(),
            win.pipeline_panel._scroll.viewport().width(),
        )
        # The 1-based export range is bounded by the 12 input frames.
        assert win.preview.export_start_spin.maximum() == 12
        assert win.preview.export_end_spin.maximum() == 12
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# 820 x 620 window with the display selector shown (1.28.2)
# ----------------------------------------------------------------------

def _hidden_toolbar_items(win) -> list:
    """Toolbar items pushed behind the » button (their widgets are hidden)."""
    from PySide6.QtWidgets import QToolBar

    toolbar = win.findChild(QToolBar)
    hidden = []
    for action in toolbar.actions():
        widget = toolbar.widgetForAction(action)
        if action.isSeparator() or widget is None:
            continue
        if not widget.isVisible() or widget.geometry().right() > toolbar.width():
            hidden.append(action.text() or widget.text())
    return hidden


def _styled_820_window_with_diagnostics(app, tmp_path: Path):
    """The image-processing window as SHINARI opens it (application style),
    resized to 820 x 620, with an input open and the preview measured."""
    from src.gui.styles import get_app_style

    rng = np.random.default_rng(8)
    bg_dir = _write_uint16_seq(tmp_path / "bg", [np.full((24, 32), 500, dtype=np.uint16) for _ in range(4)])
    raw_dir = _write_uint16_seq(
        tmp_path / "raw", [rng.integers(320, 480, size=(24, 32), dtype=np.uint16) for _ in range(8)],
    )
    win = MainWindow()
    win.setStyleSheet(get_app_style())
    win.resize(820, 620)
    win.show()
    app.processEvents()
    win._load_source(str(raw_dir))
    win.pipeline_panel.set_pipeline(ProcessingPipeline([
        TemporalSpikeRemovalStep(),
        TemporalAverageStep(n_frames=3, mode="centered", weights="gaussian", sigma_frames=0.5),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=4, bg_step=1),
        SpatialSelfBackgroundStep(bg_sigma=4.0, smooth_sigma=1.0),
        FixedUint16EncodingStep(compression_mode="none"),
        BCAdjustStep(),
    ]))
    _wait_until(app, lambda: win._preview_worker is not None or not win._preview_timer.isActive())
    win._update_preview_now()
    _wait_until(app, lambda: win._preview_worker is None)
    win.resize(820, 620)
    app.processEvents()
    return win


@pytest.mark.parametrize("lang", _LANGS)
def test_display_selector_keeps_the_820px_window_820px_wide(app, real_fonts, tmp_path: Path, monkeypatch, lang):
    """1.28.0-1.28.1 put ［処理後］, the display selector and ［置換: N px］ on one
    line; with an input open the window grew to 822 px (en) and 833 px (fr)
    and squeezed ［原画］ to about 55 px."""
    monkeypatch.setattr(i18n, "_LANG", lang)
    win = _styled_820_window_with_diagnostics(app, tmp_path)
    try:
        preview = win.preview
        combo = preview.after_mode_combo
        assert combo.isVisible() and preview.spike_info_label.isVisible()
        assert [combo.itemData(i) for i in range(combo.count())] == ["after", "removed_bg", "spike_mask"]
        assert win.minimumSizeHint().width() <= 820, win.minimumSizeHint().width()
        assert win.width() == 820, win.width()
        # Both images start at the same height and share the width equally.
        assert preview.view_before.y() == preview.view_after.y()
        assert abs(preview.view_before.width() - preview.view_after.width()) <= 1
        # The longest item (en: "Removed low-frequency background") does not widen the window either.
        combo.setCurrentIndex(combo.findData("removed_bg"))
        app.processEvents()
        assert win.minimumSizeHint().width() <= 820
        assert win.width() == 820
        # fr: the French toolbar has needed about 902 px since 1.27.0, so
        # ［一括処理］ goes behind » at 820 px with or without an input (a
        # separate issue).
        if lang != "fr":
            assert _hidden_toolbar_items(win) == [], (lang, _hidden_toolbar_items(win))
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_elided_display_selector_shows_the_full_item_as_its_tooltip(app, real_fonts, tmp_path: Path, monkeypatch):
    """The shortened selector text ends in "…"; the tooltip then gives the
    full item, and is empty whenever the item is shown in full."""
    monkeypatch.setattr(i18n, "_LANG", "en")
    win = _styled_820_window_with_diagnostics(app, tmp_path)
    try:
        combo = win.preview.after_mode_combo
        longest = i18n.tr("除去した低周波像")
        assert longest == "Removed low-frequency background"
        combo.setCurrentIndex(combo.findData("removed_bg"))
        app.processEvents()
        assert win.width() == 820
        assert combo._label_option().currentText != longest  # elided
        assert combo.toolTip() == longest

        # A short item fits: no tooltip.
        combo.setCurrentIndex(combo.findData("after"))
        app.processEvents()
        assert combo._label_option().currentText == combo.currentText()
        assert combo.toolTip() == ""

        # The longest item in a wide window fits too.
        combo.setCurrentIndex(combo.findData("removed_bg"))
        app.processEvents()
        assert combo.toolTip() == longest
        win.resize(1400, 620)
        app.processEvents()
        assert combo._label_option().currentText == longest
        assert combo.toolTip() == ""

        # Narrowing again restores the tooltip.
        win.resize(820, 620)
        app.processEvents()
        assert combo.toolTip() == longest
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# Processed input when analysis starts
# ----------------------------------------------------------------------

class _FakeImagingPanel:
    def __init__(self) -> None:
        self.enabled = True
        self.calls: list = []

    def stage_enabled(self) -> bool:
        return self.enabled

    def has_enabled_steps(self) -> bool:
        return True

    def set_stage_enabled(self, on: bool) -> None:
        self.calls.append(("set_stage_enabled", bool(on)))
        self.enabled = bool(on)

    def set_status_text(self, text: str) -> None:
        self.calls.append(("status", text))


class _FakeLoader:
    source_path = Path("processed")

    def total_frames(self) -> int:
        return 10


class _FakeCheck:
    def isChecked(self) -> bool:
        return False


def _fake_analysis_window(answer: str):
    calls: list = []
    panel = _FakeImagingPanel()
    fake = type("FakeWindow", (), {})()
    fake._imaging_thread = None
    fake._thread = None
    fake._loader = _FakeLoader()
    fake._imaging_panel = panel
    fake._chk_ref_avg = _FakeCheck()
    fake._commit_pending_input = lambda: None
    fake._is_busy = lambda: False
    fake._source_relink_available = lambda: False
    fake._validated_analysis_params = lambda: {}
    fake._active_results = lambda: False
    fake._analysis_input_prestart_notice = lambda: ""
    fake._ask_reprocess_processed_input = lambda: answer
    fake._start_imaging_stage = lambda: calls.append("imaging_stage")
    fake._start_dic_analysis = lambda: calls.append("dic_analysis")
    return fake, panel, calls


@pytest.mark.parametrize(
    ("answer", "expected_calls", "stage_after"),
    [
        ("no", ["dic_analysis"], False),
        ("yes", ["imaging_stage"], True),
        ("cancel", [], True),
    ],
)
def test_processed_input_answer_decides_how_analysis_starts(monkeypatch, answer, expected_calls, stage_after):
    monkeypatch.setattr(app_window_module.imaging, "is_preprocessed_od_folder", lambda _path: True)
    fake, panel, calls = _fake_analysis_window(answer)
    app_window_module.MainWindow._toggle_analysis(fake)
    assert calls == expected_calls
    assert panel.enabled is stage_after
    if answer == "no":
        assert panel.calls[0] == ("set_stage_enabled", False)
        assert panel.calls[1][0] == "status"
    else:
        assert all(call[0] != "set_stage_enabled" for call in panel.calls)


def _answer_next_message_box(app, act) -> list:
    """Run ``act(box)`` on the next modal message box; returns what it observed."""
    seen: list = []

    def attempt(tries=[0]) -> None:
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            seen.append(box.button(QMessageBox.Cancel).isVisible())
            act(box)
        elif tries[0] < 500:
            tries[0] += 1
            QTimer.singleShot(10, attempt)

    QTimer.singleShot(0, attempt)
    return seen


@pytest.mark.parametrize(
    ("act", "expected"),
    [
        (lambda box: QTest.keyClick(box, Qt.Key_Escape), "cancel"),
        (lambda box: box.button(QMessageBox.No).click(), "no"),
        (lambda box: box.button(QMessageBox.Yes).click(), "yes"),
    ],
    ids=["escape", "no", "yes"],
)
def test_processed_input_dialog_tells_escape_from_no(app, act, expected):
    parent = QWidget()
    try:
        seen = _answer_next_message_box(app, act)
        answer = app_window_module.MainWindow._ask_reprocess_processed_input(parent)
        assert answer == expected
        assert seen == [False]  # the Cancel button that receives Esc is not shown
    finally:
        parent.close()
        parent.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# Optical density and fixed 16-bit editors
# ----------------------------------------------------------------------

def test_out_of_range_option_appears_only_for_a_file_that_turned_it_off(app):
    on = FixedUint16EncodingEditor(FixedUint16EncodingStep(fail_on_clip=True))
    off_step = FixedUint16EncodingStep(fail_on_clip=False)
    off = FixedUint16EncodingEditor(off_step)
    try:
        assert on.fail_clip_box is None
        on.preserve_box.setChecked(False)
        assert on.step.fail_on_clip is True
        assert off.fail_clip_box is not None
        assert not off.fail_clip_box.isChecked()
        off.fail_clip_box.setChecked(True)
        assert off_step.fail_on_clip is True
    finally:
        for editor in (on, off):
            editor.close()
            editor.deleteLater()
        app.processEvents()


def test_od_summary_names_the_number_of_background_images(app, tmp_path: Path):
    bg_dir = _write_uint16_seq(tmp_path / "bg", [np.full((8, 8), 500, dtype=np.uint16) for _ in range(6)])
    editor = OpticalDensityEditor(
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=200, bg_step=1)
    )
    try:
        text = editor.summary_label.full_text()
        assert "6" in text
        assert text != i18n.tr("背景フォルダ範囲が無効です。")
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


# ----------------------------------------------------------------------
# Export range and background messages
# ----------------------------------------------------------------------

def test_export_range_upper_bound_follows_the_input(app):
    pane = PreviewPane()
    try:
        pane.set_total_frames(12)
        assert pane.export_start_spin.maximum() == 12
        assert pane.export_end_spin.maximum() == 12
        pane.set_total_frames(0)
        assert pane.export_start_spin.maximum() == PreviewPane._NO_INPUT_FRAME_LIMIT
        assert pane.export_end_spin.maximum() == PreviewPane._NO_INPUT_FRAME_LIMIT
    finally:
        pane.close()
        pane.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("lang", _LANGS)
def test_range_and_background_messages_give_counts_and_window_labels(monkeypatch, lang):
    monkeypatch.setattr(i18n, "_LANG", lang)
    background = user_error_message(BackgroundRangeError(total=6, start=1, end=200))
    assert background.count("\n") == 1
    assert "6" in background and "200" in background
    frames = user_error_message(FrameRangeError(start=1, end=20, total=12))
    assert frames.count("\n") == 1
    assert "12" in frames and "20" in frames
    unspecified = user_error_message(
        BackgroundImageMissingError(step_name="optical_density", unspecified=True)
    )
    missing = user_error_message(BackgroundImageMissingError(step_name="optical_density"))
    assert unspecified != missing
    for message in (unspecified, missing):
        assert message.count("\n") == 1
        assert "背景画像/フォルダ" not in message
    if lang == "ja":
        assert "［背景パス:］" in unspecified and "［背景パス:］" in missing
    # Both new exceptions can be rebuilt without arguments (process pools pickle them).
    assert BackgroundRangeError().total == 0
    assert FrameRangeError().total == 0
