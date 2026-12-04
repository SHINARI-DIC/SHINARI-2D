"""Test the screens of ［16 bit整数で保存］, the I0 correction's 16-bit integer TIFF output.

The settings panel greys the checkbox out while another step rules the option
out and names the cause while it is on; the image-processing window stops
before a destination is chosen and reports the scale and the unrestorable
pixels; the batch dialog explains each failure reason and refuses a run that
no series could complete; analysis reports the stored pixel type and the
unrestorable pixels from the cache manifest. The pixels written by the
export window, the batch and the analysis cache are compared, and the panel
is drawn with real fonts in Japanese, English and French.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

pytest.importorskip("PySide6")

from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QFileDialog,
    QMessageBox,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
)

import src.i18n as i18n  # noqa: E402
from src.core import imaging  # noqa: E402
from src.gui import theme, user_errors  # noqa: E402
from src.gui.preprocess import main_window as preprocess_window  # noqa: E402
from src.gui.preprocess.batch_dialog import (  # noqa: E402
    BatchDialog,
    BatchThread,
    batch_failure_message,
    batch_integer_output_note,
    batch_result_note,
)
from src.gui.preprocess.pipeline_panel import PipelinePanel  # noqa: E402
from src.gui.preprocess.step_panel import (  # noqa: E402
    I0CorrectionEditor,
    _wrap_label,
    integer_output_warning,
)
from src.gui.styles import get_app_style  # noqa: E402
from src.preprocess.batch import (  # noqa: E402
    INTEGER_OUTPUT_ERROR_KINDS,
    BatchResult,
    BatchTask,
    run_batch,
)
from src.preprocess.integer_output import IntegerOutputUnavailableError  # noqa: E402
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.stack_io import ImageStack  # noqa: E402
from src.preprocess.steps import (  # noqa: E402
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OutlierRemovalStep,
    TemporalAverageStep,
)

_ERR = IntegerOutputUnavailableError
_OTHER_STEPS = (
    LogTransformStep, OutlierRemovalStep, TemporalAverageStep,
    GaussianBlurStep, CLAHEStep, FixedPatternRemovalStep,
)


# ============================================================
# Helpers
# ============================================================

def _write_background(path: Path, values) -> Path:
    tifffile.imwrite(str(path), np.asarray(values, dtype=np.float32))
    return path


def _write_folder(folder: Path, frames) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        tifffile.imwrite(str(folder / f"Img{index:06d}.tif"), frame)
    return folder


def _pipeline(bg_path, *others, save: bool = True) -> ProcessingPipeline:
    return ProcessingPipeline([I0CorrectionStep(bg_path=str(bg_path), save_uint16=save), *others])


def _counting_case(tmp_path: Path, n_frames: int = 3):
    """2 background pixels per image and 1 pixel that clips in the first image.

    The unrestorable pixels total 2 * n_frames + 1.
    """
    rng = np.random.default_rng(3)
    background = rng.uniform(300.0, 1000.0, size=(12, 16)).astype(np.float32)
    background[0, 0] = 0.0
    background[0, 1] = np.nan
    background[5, 7] = 1.0  # ratio = I, far above 65535 / 1024
    frames = [rng.integers(0, 1024, size=(12, 16), dtype=np.uint16) for _ in range(n_frames)]
    frames[0][5, 7] = 900
    for frame in frames[1:]:
        frame[5, 7] = 50  # 50 * 1024 still fits
    bg_path = _write_background(tmp_path / "bg.tif", background)
    source = _write_folder(tmp_path / "raw", frames)
    return bg_path, source, frames


def _i0_editors(panel: PipelinePanel) -> list:
    return [editor for editor in panel._editors if isinstance(editor, I0CorrectionEditor)]


def _message(reason: str, step_name: str = "", background_max=None) -> str:
    return user_errors.integer_output_message(
        reason, step_name=step_name, background_max=background_max)


def _greyed_tooltip(reason: str, step_title: str = "") -> str:
    """The tooltip of the greyed-out checkbox: the cause only, as in the warning line."""
    return integer_output_warning(reason, step_title)


_INPUT_TYPE_WARNING = "グレースケールの整数の画像のときだけ使えます"


def _show_settings(win, pipeline: ProcessingPipeline) -> None:
    """Give the processing window these settings without starting a preview."""
    win.pipeline_panel.set_pipeline(pipeline)
    win._preview_timer.stop()


def _open_input(win, folder: Path) -> None:
    win._load_source(str(folder))
    win._preview_timer.stop()


@pytest.fixture
def japanese():
    previous = i18n.get_language()
    i18n.set_language("ja")
    yield
    i18n.set_language(previous)


# ============================================================
# Settings panel
# ============================================================

def test_step_panel_uint16_checkbox(app, tmp_path, japanese):
    bg = _write_background(tmp_path / "bg.tif", np.full((8, 8), 700.0))
    large = _write_background(tmp_path / "large.tif", np.full((8, 8), 20000.0))
    zero = _write_background(tmp_path / "zero.tif", np.zeros((8, 8)))
    panel = PipelinePanel()
    changes: list[bool] = []
    panel.pipeline_changed.connect(lambda: changes.append(True))
    try:
        i0 = I0CorrectionStep(bg_path=str(bg))
        panel.set_pipeline(ProcessingPipeline([i0]))
        [editor] = _i0_editors(panel)
        box, warning = editor.uint16_box, editor.uint16_warning
        usual_tooltip = box.toolTip()
        assert box.full_text() == "16 bit整数で保存"
        assert usual_tooltip.count("\n") == 1 and "16 bit整数" in usual_tooltip
        assert box.isEnabled() and not box.isChecked()
        assert not warning.isVisibleTo(editor)

        # The checkbox writes the parameter; the key appears only while it is on.
        changes.clear()
        box.click()
        assert i0.save_uint16 is True and changes
        assert i0.to_dict() == {"bg_path": str(bg), "save_uint16": True}
        box.click()
        assert i0.save_uint16 is False and "save_uint16" not in i0.to_dict()

        # Each enabled step that changes values greys the option out while it
        # is off. The tooltip names the cause only: the failure message would
        # also ask to turn off the option, which is already off.
        for factory in _OTHER_STEPS:
            other = factory()
            panel.set_pipeline(ProcessingPipeline([i0, other]))
            [editor] = _i0_editors(panel)
            other_editor = next(e for e in panel._editors if e.step is other)
            assert not editor.uint16_box.isEnabled(), factory.__name__
            tooltip = editor.uint16_box.toolTip()
            assert tooltip == _greyed_tooltip(_ERR.REASON_OTHER_STEP, other_editor.title())
            assert tooltip == f"［{other_editor.title()}］と一緒には使えません"
            assert "\n" not in tooltip
            assert _message(_ERR.REASON_OTHER_STEP, other.name).splitlines()[1] not in tooltip
            assert not editor.uint16_warning.isVisibleTo(editor)
            other.enabled = False
            panel.pipeline_changed.emit()
            assert editor.uint16_box.isEnabled(), factory.__name__
            assert editor.uint16_box.toolTip() == usual_tooltip
        # The display range measurement may be combined.
        panel.set_pipeline(ProcessingPipeline([i0, BCAdjustStep()]))
        [editor] = _i0_editors(panel)
        assert editor.uint16_box.isEnabled()

        # Switched on (for example by a preset), the option stays usable and
        # the line under it names the cause; the setting is never changed.
        i0.save_uint16 = True
        blur = GaussianBlurStep()
        panel.set_pipeline(ProcessingPipeline([i0, blur]))
        [editor] = _i0_editors(panel)
        assert editor.uint16_box.isEnabled() and editor.uint16_box.isChecked()
        assert editor.uint16_warning.isVisibleTo(editor)
        assert editor.uint16_warning.full_text() == "［ガウシアンブラー］と一緒には使えません"
        assert editor.uint16_box.toolTip() == usual_tooltip

        second = I0CorrectionStep(bg_path=str(bg))
        panel.set_pipeline(ProcessingPipeline([i0, second]))
        first_editor, second_editor = _i0_editors(panel)
        assert first_editor.uint16_warning.full_text() == "［I0 補正］が 1 つのときだけ使えます"
        assert not second_editor.uint16_box.isEnabled()
        assert second_editor.uint16_box.toolTip() == "［I0 補正］が 1 つのときだけ使えます"
        assert _message(_ERR.REASON_MULTIPLE_I0).splitlines()[1] not in (
            second_editor.uint16_box.toolTip())

        panel.set_pipeline(ProcessingPipeline([i0]))
        [editor] = _i0_editors(panel)
        for path, expected in ((large, "背景画像の値が大きすぎます"),
                               (zero, "背景画像に正の値がありません"),
                               ("", ""),  # no background yet: its own message comes later
                               (bg, "")):
            i0.bg_path = str(path)
            panel.pipeline_changed.emit()
            assert editor.uint16_warning.full_text() == expected, path
            assert editor.uint16_warning.isVisibleTo(editor) is bool(expected)
            assert editor.uint16_box.isEnabled()

        # The input type comes from the window that holds the input. A colour
        # image or a video is also refused for its channels, so the line says
        # "grayscale" as the failure message does.
        for input_format, expected in (
            ((np.dtype(np.float32), 1), _INPUT_TYPE_WARNING),
            ((np.dtype(np.uint8), 3), _INPUT_TYPE_WARNING),
            ((np.dtype(np.uint16), 3), _INPUT_TYPE_WARNING),
            ((np.dtype(np.int16), 1), _INPUT_TYPE_WARNING),
            ((np.dtype(np.uint8), 1), ""),
            ((np.dtype(np.uint16), 1), ""),
            (None, ""),
        ):
            panel.set_input_format(input_format)
            assert editor.uint16_warning.full_text() == expected, input_format
            assert editor.uint16_box.isEnabled()
        assert "グレースケールの整数の画像" in _message(_ERR.REASON_INPUT_TYPE)
        # Other causes come first, as in the checks before writing.
        panel.set_input_format((np.dtype(np.float32), 1))
        i0.bg_path = str(large)
        panel.pipeline_changed.emit()
        assert editor.uint16_warning.full_text() == "背景画像の値が大きすぎます"
        i0.bg_path = str(bg)
        panel.set_input_format(None)

        # A disabled I0 correction greys the option out with it and keeps the usual tooltip.
        editor.enabled_box.setChecked(False)
        assert not editor.uint16_box.isEnabled()
        assert editor.uint16_box.toolTip() == usual_tooltip
        assert not editor.uint16_warning.isVisibleTo(editor)
        editor.enabled_box.setChecked(True)
        assert editor.uint16_box.isEnabled()
        assert i0.save_uint16 is True
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("language", ["ja", "en", "fr"])
def test_greyed_checkbox_tooltip_names_the_cause_3lang(app, tmp_path, language):
    """The greyed-out checkbox gives the cause in one line, never the failure's second line."""
    bg = _write_background(tmp_path / "bg.tif", np.full((8, 8), 700.0))
    previous = i18n.get_language()
    i18n.set_language(language)
    panel = PipelinePanel()
    try:
        cases = [
            (ProcessingPipeline([I0CorrectionStep(bg_path=str(bg)), TemporalAverageStep()]),
             _ERR.REASON_OTHER_STEP, "temporal_average", i18n.tr("時間方向平均")),
            (ProcessingPipeline([I0CorrectionStep(bg_path=str(bg)), I0CorrectionStep(bg_path=str(bg))]),
             _ERR.REASON_MULTIPLE_I0, "", ""),
        ]
        for pipeline, reason, step_name, title in cases:
            panel.set_pipeline(pipeline)
            editors = _i0_editors(panel)
            for editor in editors:
                assert not editor.uint16_box.isEnabled(), (language, reason)
                tooltip = editor.uint16_box.toolTip()
                assert tooltip == integer_output_warning(reason, title), (language, tooltip)
                assert "\n" not in tooltip
                failure = _message(reason, step_name).splitlines()
                assert len(failure) == 2 and failure[1] not in tooltip, (language, tooltip)
                assert failure[0] != tooltip
                if language != "ja":
                    assert not any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" for c in tooltip)
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()
        i18n.set_language(previous)


def test_processing_window_passes_its_input_type_and_fits_820_by_620(app, tmp_path, japanese):
    bg = _write_background(tmp_path / "bg.tif", np.full((8, 8), 700.0))
    source = _write_folder(tmp_path / "float", [np.full((8, 8), 300.0, np.float32)] * 2)
    win = preprocess_window.MainWindow()
    try:
        win._preview_timer.stop()
        win.resize(820, 620)
        win.show()
        _show_settings(win, _pipeline(bg, BCAdjustStep()))
        _open_input(win, source)
        app.processEvents()
        assert win._input_format == (np.dtype(np.float32), 1)
        [editor] = _i0_editors(win.pipeline_panel)
        assert editor.uint16_warning.full_text() == _INPUT_TYPE_WARNING
        assert (win.width(), win.height()) == (820, 620)
        assert win.pipeline_panel._scroll.horizontalScrollBar().maximum() == 0
    finally:
        win._preview_closing = True
        win.close()
        win.deleteLater()
        app.processEvents()


# ============================================================
# Drawing with real fonts
# ============================================================

@pytest.fixture
def real_fonts(app):
    """Japanese and Latin fonts from Windows, as in the other render tests."""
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


def _render_cases(tmp_path: Path) -> dict:
    bg = _write_background(tmp_path / "bg.tif", np.full((8, 8), 700.0))
    large = _write_background(tmp_path / "large.tif", np.full((8, 8), 20000.0))
    zero = _write_background(tmp_path / "zero.tif", np.zeros((8, 8)))
    float_input = (np.dtype(np.float32), 1)
    return {
        # name: (steps, input format, expected warning reason or None, enabled)
        "other_step": ([I0CorrectionStep(bg_path=str(bg), save_uint16=True), GaussianBlurStep()],
                       None, _ERR.REASON_OTHER_STEP, True),
        "multiple_i0": ([I0CorrectionStep(bg_path=str(bg), save_uint16=True),
                         I0CorrectionStep(bg_path=str(bg))], None, _ERR.REASON_MULTIPLE_I0, True),
        "too_large": ([I0CorrectionStep(bg_path=str(large), save_uint16=True)],
                      None, _ERR.REASON_BACKGROUND_TOO_LARGE, True),
        "no_positive": ([I0CorrectionStep(bg_path=str(zero), save_uint16=True)],
                        None, _ERR.REASON_BACKGROUND_NO_POSITIVE, True),
        "input_type": ([I0CorrectionStep(bg_path=str(bg), save_uint16=True)],
                       float_input, _ERR.REASON_INPUT_TYPE, True),
        "greyed_out": ([I0CorrectionStep(bg_path=str(bg)), GaussianBlurStep()], None, None, False),
        "other_step_clahe": ([I0CorrectionStep(bg_path=str(bg), save_uint16=True), CLAHEStep()],
                             None, _ERR.REASON_OTHER_STEP, True),
    }


def _settle(app, rounds: int = 8) -> None:
    """Let a change finish its layout passes: a scroll bar that appears narrows
    the editors, which then break their labels into more lines. The editors
    that the new settings replaced are deleted, as the event loop would."""
    from PySide6.QtCore import QEvent

    for _ in range(rounds):
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.sendPostedEvents()
        app.processEvents()


def _assert_inside(widget, container) -> None:
    rect = widget.rect()
    rect.moveTopLeft(widget.mapTo(container, rect.topLeft()))
    assert container.rect().contains(rect), (widget.objectName(), rect, container.rect())


def _assert_checkbox_text_fits(box) -> None:
    option = QStyleOptionButton()
    box.initStyleOption(option)
    contents = box.style().subElementRect(QStyle.SE_CheckBoxContents, option, box)
    metrics = box.fontMetrics()
    lines = box.text().splitlines()
    assert "".join(lines).replace(" ", "") == box.full_text().replace(" ", "")
    widest = max(metrics.horizontalAdvance(line) for line in lines)
    assert widest <= contents.width() + 1, (box.text(), widest, contents.width())
    assert metrics.lineSpacing() * len(lines) <= contents.height() + 6, (box.text(), contents)


def _assert_warning_fits(label, max_lines: int = 2) -> None:
    """The label shows all of its lines: none is cut off at the side or the bottom."""
    metrics = QFontMetrics(label.font())
    bounds = metrics.boundingRect(
        QRect(0, 0, label.contentsRect().width(), 10000), int(Qt.TextWordWrap), label.text())
    assert bounds.width() <= label.contentsRect().width()
    lines = round(bounds.height() / metrics.lineSpacing())
    assert 1 <= lines <= max_lines, (label.text(), lines)
    assert bounds.height() <= label.contentsRect().height() + 1, (label.text(), label.height())
    assert "".join(label.text().splitlines()).replace(" ", "") == label.full_text().replace(" ", "")


def test_wrap_label_breaks_where_a_label_would(app, real_fonts):
    font = QFont("Meiryo", 9)
    metrics = QFontMetrics(font)
    text = "16 bit整数で保存"
    width = metrics.horizontalAdvance("16 bit整数で") + 1
    # Japanese text breaks between characters, not after "16".
    assert _wrap_label(text, font, width) == "16 bit整数で\n保存"
    assert _wrap_label(text, font, metrics.horizontalAdvance(text)) == text
    english = "Only with one “Flat-field correction (I/I0)”"
    for width in range(60, 260, 7):
        lines = _wrap_label(english, font, width).splitlines()
        assert "".join(lines).replace(" ", "") == english.replace(" ", "")
        # "(I/I0)" stays on one line when the line is wide enough for it.
        if metrics.horizontalAdvance("(I/I0)”") <= width:
            assert not any(line.endswith("/") for line in lines), (width, lines)


def _check_i0_editor(panel: PipelinePanel, reason, enabled: bool, language: str,
                     other_title: str = "", max_lines: int = 2) -> None:
    inner = panel._scroll
    assert inner.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert inner.horizontalScrollBar().maximum() == 0
    editor = _i0_editors(panel)[0]
    box, warning = editor.uint16_box, editor.uint16_warning
    _assert_inside(box, inner.viewport())
    _assert_checkbox_text_fits(box)
    _assert_inside(editor.bg_label, inner.viewport())
    _assert_warning_fits(editor.bg_label, max_lines=3)
    assert box.isEnabled() is enabled
    if reason is None:
        assert not warning.isVisibleTo(editor)
        return
    assert warning.isVisibleTo(editor)
    assert warning.full_text() == integer_output_warning(reason, other_title)
    _assert_inside(warning, inner.viewport())
    _assert_warning_fits(warning, max_lines)
    if language != "ja":
        assert not any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" for c in warning.text())


@pytest.mark.parametrize("language", ["ja", "en", "fr"])
def test_step_panel_uint16_render_3lang(app, tmp_path, monkeypatch, real_fonts, language):
    from src.gui.app_window import SIDEBAR_CLIP_FREE_WIDTH, MainWindow

    previous_language = i18n.get_language()
    previous_theme = theme.current_theme().id
    i18n.set_language(language)
    theme.set_theme("dark_blue")
    monkeypatch.setattr(MainWindow, "_restore_layout_prefs", lambda self: None)
    monkeypatch.setattr(MainWindow, "_save_layout_prefs", lambda self: None)
    cases = _render_cases(tmp_path)
    window = MainWindow()
    processing = None
    try:
        # The analysis window's sidebar at 820 x 620: as narrow as in the other
        # render tests (270 px) and at the width meant to show everything (240 px).
        window.resize(820, 620)
        window.show()
        window._tabs_panel.setCurrentIndex(0)
        app.processEvents()
        assert (window.width(), window.height()) == (820, 620)
        sidebar = window._tabs_panel.currentWidget()
        assert isinstance(sidebar, QScrollArea)
        panel = window._imaging_panel._pipeline_panel
        for side in (270, SIDEBAR_CLIP_FREE_WIDTH):
            window._main_splitter.setSizes([side, 820 - side])
            app.processEvents()
            for name, (steps, input_format, reason, enabled) in cases.items():
                if name == "other_step_clahe" and language != "ja":
                    # The French and English local-contrast editors are wider
                    # than this sidebar themselves (an older limitation).
                    continue
                window._imaging_panel.set_pipeline_json(ProcessingPipeline(steps).to_json())
                window._imaging_panel.set_input_format(input_format)
                _settle(app)
                assert sidebar.horizontalScrollBar().maximum() == 0, (side, name)
                other_title = i18n.tr("局所コントラスト調整" if name.endswith("clahe") else "ガウシアンブラー")
                # The longest step title may take a third line in the narrowest sidebar.
                max_lines = 3 if name.endswith("clahe") and side < 270 else 2
                _check_i0_editor(panel, reason, enabled, language, other_title, max_lines)
                assert window._imaging_panel.grab().save(str(tmp_path / f"sidebar{side}_{name}.png"))

        # The image-processing window at 820 x 620, with the display range step it usually has.
        processing = preprocess_window.MainWindow()
        processing.setStyleSheet(get_app_style())
        processing._preview_timer.stop()
        processing.resize(820, 620)
        processing.show()
        for name, (steps, input_format, reason, enabled) in cases.items():
            processing.pipeline_panel.set_pipeline(ProcessingPipeline([*steps, BCAdjustStep()]))
            processing.pipeline_panel.set_input_format(input_format)
            _settle(app)
            assert (processing.width(), processing.height()) == (820, 620)
            other_title = i18n.tr("局所コントラスト調整" if name.endswith("clahe") else "ガウシアンブラー")
            _check_i0_editor(processing.pipeline_panel, reason, enabled, language, other_title)
            assert processing.grab().save(str(tmp_path / f"processing_{name}.png"))
    finally:
        if processing is not None:
            processing._preview_closing = True
            processing.close()
            processing.deleteLater()
        window._shell_force_close = True
        with monkeypatch.context() as patch:
            patch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
            window.close()
        window.deleteLater()
        app.processEvents()
        i18n.set_language(previous_language)
        theme.set_theme(previous_theme)


# ============================================================
# Image-processing window: refusal and completion
# ============================================================

def test_export_done_message(app, tmp_path, monkeypatch, japanese):
    done_lines = preprocess_window.integer_output_done_lines
    record = {"value_scale": 1024, "background_name": "bg_mean.tif",
              "background_invalid_pixels": 2, "clipped_pixels": 1, "clipped_frames": 1}
    assert done_lines(record) == [
        "保存形式: 16 bit整数（保存値 ÷ 1024 ＝ 背景との比。背景: bg_mean.tif）",
        "元の値に戻せない画素: 背景が 0 以下か有限の数でない 2 個／枚、上限 65535 に収めた 1 個（1 枚）",
    ]
    assert done_lines({**record, "clipped_pixels": 0, "clipped_frames": 0})[1] == (
        "元の値に戻せない画素: 背景が 0 以下か有限の数でない 2 個／枚")
    assert done_lines({**record, "background_invalid_pixels": 0})[1] == (
        "元の値に戻せない画素: 上限 65535 に収めた 1 個（1 枚）")
    assert len(done_lines({**record, "background_invalid_pixels": 0,
                           "clipped_pixels": 0, "clipped_frames": 0})) == 1

    bg_path, source, frames = _counting_case(tmp_path)
    float_source = _write_folder(tmp_path / "float", [f.astype(np.float32) for f in frames])
    win = preprocess_window.MainWindow()
    dialogs: list[str] = []
    warnings: list[tuple[str, str]] = []
    try:
        win._preview_timer.stop()
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *_a, **_k: (dialogs.append("file"), ("", ""))[1])
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            lambda *_a, **_k: (dialogs.append("folder"), "")[1])
        monkeypatch.setattr(QMessageBox, "warning",
                            lambda _parent, title, body, *a, **k: warnings.append((title, body)))

        # Settings, background and the input's type stop a TIFF export before
        # any destination is chosen.
        _open_input(win, source)
        for pipeline, expected in (
            (_pipeline(bg_path, GaussianBlurStep()), _message(_ERR.REASON_OTHER_STEP, "gaussian_blur")),
            (_pipeline(_write_background(tmp_path / "large.tif", np.full((12, 16), 20000.0))),
             _message(_ERR.REASON_BACKGROUND_TOO_LARGE, background_max=20000.0)),
            (_pipeline(tmp_path / "missing.tif"),
             "［I0 補正］の背景画像が見つかりません。\n［背景画像］でファイルを選び直してから実行してください。"),
        ):
            _show_settings(win, pipeline)
            for mode in ("tiff", "tiff_folder", "both"):
                warnings.clear()
                win._on_export(mode)
                assert warnings == [("書き出し", expected)], mode
        _open_input(win, float_source)
        _show_settings(win, _pipeline(bg_path, BCAdjustStep()))
        warnings.clear()
        win._on_export("tiff_folder")
        assert warnings == [("書き出し", _message(_ERR.REASON_INPUT_TYPE))]
        assert dialogs == []
        assert win._export_thread is None
        # An AVI alone ignores the option and asks for its destination.
        win._on_export("avi")
        assert dialogs == ["file"] and warnings == [("書き出し", _message(_ERR.REASON_INPUT_TYPE))]

        # A completed export reports the scale, the background and the pixels.
        _open_input(win, source)
        _show_settings(win, _pipeline(bg_path, BCAdjustStep()))
        stack = ImageStack.from_path(str(source))
        thread = preprocess_window.ExportThread(
            pipeline=win.pipeline_panel.pipeline, stack=stack, ref_slice=0,
            mode="tiff_folder", out_tiff_folder=tmp_path / "out")
        done: list = []
        failed: list = []
        thread.done.connect(lambda wrote, ctx: done.append((wrote, ctx)))
        thread.failed.connect(failed.append)
        thread.run()
        stack.close()
        assert failed == [] and len(done) == 1
        wrote, ctx = done[0]
        assert ctx["_integer_output"] == {
            "output_dtype": "uint16", "value_scale": 1024,
            "background_max": pytest.approx(float(np.nanmax(tifffile.imread(str(bg_path))))),
            "background_invalid_pixels": 2, "clipped_pixels": 1, "clipped_frames": 1,
            "background_name": "bg.tif",
        }
        shown: list[tuple[str, str]] = []
        monkeypatch.setattr(QMessageBox, "information",
                            lambda _parent, title, body, *a, **k: shown.append((title, body)))
        win._on_export_done(wrote, ctx)
        assert shown == [("書き出し完了", "\n".join([
            f"出力: {wrote}",
            "保存形式: 16 bit整数（保存値 ÷ 1024 ＝ 背景との比。背景: bg.tif）",
            "元の値に戻せない画素: 背景が 0 以下か有限の数でない 2 個／枚、上限 65535 に収めた 1 個（1 枚）",
        ]))]
        # float32 output keeps the one-line message.
        shown.clear()
        win._on_export_done("out.tif", {})
        assert shown == [("書き出し完了", "出力: out.tif")]
    finally:
        win._preview_closing = True
        win.close()
        win.deleteLater()
        app.processEvents()


def test_export_thread_refuses_another_input_type_without_output(app, tmp_path, japanese):
    bg_path, source, frames = _counting_case(tmp_path)
    float_source = _write_folder(tmp_path / "float", [f.astype(np.float32) for f in frames])
    stack = ImageStack.from_path(str(float_source))
    thread = preprocess_window.ExportThread(
        pipeline=_pipeline(bg_path), stack=stack, ref_slice=0,
        mode="tiff", out_tiff=tmp_path / "out" / "stack.tif")
    failed: list[str] = []
    thread.failed.connect(failed.append)
    (tmp_path / "out").mkdir()
    try:
        thread.run()
    finally:
        stack.close()
    assert failed == [_message(_ERR.REASON_INPUT_TYPE)]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()
                  if p.name != ".shinari-output-transactions.lock") == []


# ============================================================
# Analysis start
# ============================================================

def test_analysis_start_notice(main_window, tmp_path, monkeypatch, japanese):
    from src.gui import app_window, batch_panel
    from src.gui.imaging_panel import ImagingThread, imaging_unrecoverable_pixels_notice

    window = main_window
    bg_path, source, frames = _counting_case(tmp_path)
    on_json = _pipeline(bg_path, BCAdjustStep()).to_json()
    off_json = _pipeline(bg_path, BCAdjustStep(), save=False).to_json()

    # The notice before analysis plans with the type the processing writes.
    planned: list[dict] = []
    real_plan = app_window.plan_analysis_input

    def recording_plan(**kwargs):
        planned.append(kwargs)
        return real_plan(**kwargs)

    monkeypatch.setattr(app_window, "plan_analysis_input", recording_plan)
    window._imaging_panel.set_stage_enabled(True)
    for pipeline_json, expected in ((on_json, "uint16"), (off_json, "float32")):
        assert window._imaging_panel.set_pipeline_json(pipeline_json)
        planned.clear()
        window._analysis_input_prestart_notice()
        assert len(planned) == 1
        assert planned[0]["source_dtype"] == expected
        assert planned[0]["sequence_dtypes"] == (expected,)

    # Written now or reused from the cache, the count comes from the manifest.
    expected_line = "画像処理の保存で、元の値に戻せない画素が 7 個ありました。"
    first = imaging.run_imaging(source, on_json)
    second = imaging.run_imaging(source, on_json)
    assert first.ok and not first.from_cache and second.ok and second.from_cache
    for result in (first, second):
        assert imaging_unrecoverable_pixels_notice(result.integer_output, result.n_frames) == expected_line
    off = imaging.run_imaging(source, off_json)
    assert off.ok and imaging_unrecoverable_pixels_notice(off.integer_output, off.n_frames) == ""

    started: list[bool] = []

    def fake_start():
        started.append(True)
        window._analysis_in_progress = True
        window._analysis_start_notices = []

    monkeypatch.setattr(window, "_switch_source_to_processed", lambda *_a, **_k: True)
    monkeypatch.setattr(window, "_start_dic_analysis", fake_start)
    try:
        window._apply_imaging_result(second)
        assert started == [True]
        assert window._analysis_start_notices == [expected_line]
    finally:
        window._analysis_in_progress = False

    # A processed folder opened as the input has the same manifest.
    results: list = []
    thread = ImagingThread(Path(first.out_dir), on_json)
    thread.finished_result.connect(results.append, Qt.DirectConnection)
    thread.run()
    assert results and results[0].ok and results[0].integer_output == first.integer_output

    # The batch analysis reads the same manifest for each job.
    preset = {"imaging": {"enabled": True, "pipeline": json.loads(on_json)}}
    assert batch_panel._batch_imaging_integer_notice(Path(first.out_dir), preset) == expected_line
    assert batch_panel._batch_imaging_integer_notice(Path(first.out_dir), {}) == ""

    # Settings that rule the option out stop in the image-processing failure path.
    blurred = imaging.run_imaging(source, _pipeline(bg_path, GaussianBlurStep()).to_json())
    assert not blurred.ok and isinstance(blurred.error, IntegerOutputUnavailableError)
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _p, _t, body, *a, **k: shown.append(body))
    started.clear()
    window._apply_imaging_result(blurred)
    assert shown == [_message(_ERR.REASON_OTHER_STEP, "gaussian_blur")]
    assert started == []


# ============================================================
# Batch dialog
# ============================================================

@pytest.mark.parametrize("reason, kind", sorted(INTEGER_OUTPUT_ERROR_KINDS.items()))
def test_batch_error_kinds_in_dialog(app, tmp_path, japanese, reason, kind):
    background = np.full((4, 4), 20000.0 if reason == _ERR.REASON_BACKGROUND_TOO_LARGE else 500.0)
    pipeline = _pipeline(_write_background(tmp_path / "bg.tif", background), GaussianBlurStep())
    expected = user_errors.integer_output_failure_message(kind, pipeline)
    generic = user_errors.user_error_message(RuntimeError(), context=user_errors.GENERAL)
    message = batch_failure_message(kind, pipeline)
    assert message == expected and message != generic
    assert message.count("\n") == 1 and "予期しない問題" not in message
    task = BatchTask(name="series_a", input_path=tmp_path)
    failed = BatchResult(task=task, status="failed", message="raw detail", error_kind=kind)
    assert batch_result_note(failed, pipeline) == expected


def test_batch_dialog_uint16(app, tmp_path, monkeypatch, japanese):
    bg_path, source, frames = _counting_case(tmp_path)
    series_root = tmp_path / "series"
    series_root.mkdir()
    source.rename(series_root / "series_a")
    out_dir = tmp_path / "processed"

    # A series of another pixel type fails with its guidance in the log.
    float_root = tmp_path / "float_series"
    _write_folder(float_root / "series_f", [f.astype(np.float32) for f in frames])
    pipeline = _pipeline(bg_path, BCAdjustStep())
    lines: list[str] = []
    thread = BatchThread(
        pipeline,
        [BatchTask(name="series_a", input_path=series_root / "series_a",
                   output_tiff_folder=out_dir / "series_a"),
         BatchTask(name="series_f", input_path=float_root / "series_f",
                   output_tiff_folder=out_dir / "series_f")],
        overwrite=False, fps=30.0, log_path=None,
    )
    finished: list = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    thread.finished_batch.connect(finished.append, Qt.DirectConnection)
    thread.run()
    [ok_line] = [line for line in lines if line.startswith("series_a:")]
    [failed_line] = [line for line in lines if line.startswith("series_f:")]
    assert ok_line.startswith("series_a: 完了（")
    assert ok_line.endswith("3枚）16 bit整数（倍率 1024）、戻せない画素 7 個")
    assert failed_line.endswith(_message(_ERR.REASON_INPUT_TYPE))
    assert "予期しない問題" not in "\n".join(lines)
    results = finished[0]
    ok_result = next(r for r in results if r.task.name == "series_a")
    assert batch_integer_output_note(ok_result) == "16 bit整数（倍率 1024）、戻せない画素 7 個"
    clean = BatchResult(task=ok_result.task, status="ok", value_scale=2048)
    assert batch_integer_output_note(clean) == "16 bit整数（倍率 2048）"
    assert batch_integer_output_note(BatchResult(task=ok_result.task, status="ok")) == ""

    dlg = BatchDialog(pipeline)
    warnings: list[tuple[str, str]] = []
    scans: list[bool] = []
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda _parent, title, body, *a, **k: warnings.append((title, body)))
    try:
        # The summary says which pixel type the TIFF outputs get.
        assert "✓ I0 補正（16 bit整数で保存）" in dlg._format_pipeline()
        dlg.pipeline = _pipeline(bg_path, BCAdjustStep(), save=False)
        assert "✓ I0 補正" in dlg._format_pipeline()
        assert "✓ I0 補正（16 bit整数で保存）" not in dlg._format_pipeline()

        # The completion counts the series with unrestorable pixels.
        dlg._tasks = [r.task for r in results]
        dlg._on_batch_finished(results)
        assert dlg.log_view.toPlainText().splitlines()[-1] == "元の値に戻せない画素があった系列: 1 件"

        # Reasons that apply to every series stop the run before any series.
        original_scan = dlg._scan_tasks_silently

        def recording_scan(*args, **kwargs):
            scans.append(True)
            return original_scan(*args, **kwargs)

        monkeypatch.setattr(dlg, "_scan_tasks_silently", recording_scan)
        dlg.input_root_edit.setText(str(series_root))
        dlg.tiff_dir_edit.setText(str(tmp_path / "processed_run"))
        large = _write_background(tmp_path / "large.tif", np.full((12, 16), 20000.0))
        zero = _write_background(tmp_path / "zero.tif", np.zeros((12, 16)))
        for settings, expected in (
            (_pipeline(bg_path, GaussianBlurStep()), _message(_ERR.REASON_OTHER_STEP, "gaussian_blur")),
            (_pipeline(bg_path, I0CorrectionStep(bg_path=str(bg_path))), _message(_ERR.REASON_MULTIPLE_I0)),
            (_pipeline(large), _message(_ERR.REASON_BACKGROUND_TOO_LARGE, background_max=20000.0)),
            (_pipeline(zero), _message(_ERR.REASON_BACKGROUND_NO_POSITIVE)),
        ):
            dlg.pipeline = settings
            dlg._gui_pipeline = settings
            warnings.clear()
            dlg._on_run()
            assert warnings == [("一括処理を実行", expected)]
            assert scans == [] and dlg._thread is None
        # An AVI alone ignores the option, so the run goes on to find its inputs.
        dlg.pipeline = dlg._gui_pipeline = _pipeline(bg_path, GaussianBlurStep(), BCAdjustStep())
        dlg.write_tfolder_box.setChecked(False)
        dlg.write_tiff_box.setChecked(False)
        dlg.write_avi_box.setChecked(True)
        monkeypatch.setattr(dlg, "_scan_tasks_silently",
                            lambda *a, **k: (scans.append(True), [])[1])
        warnings.clear()
        dlg._on_run()
        assert scans == [True]
        assert warnings == [("一括処理を実行", "条件に合う処理対象が見つかりません。")]
        assert not (tmp_path / "processed_run").exists()
    finally:
        dlg.close()
        dlg.deleteLater()
        app.processEvents()


# ============================================================
# Three writers, same pixels
# ============================================================

def test_three_paths_same_pixels(app, tmp_path):
    bg_path, source, frames = _counting_case(tmp_path)
    pipeline = _pipeline(bg_path, BCAdjustStep())

    def export(mode: str, **outputs) -> None:
        stack = ImageStack.from_path(str(source))
        thread = preprocess_window.ExportThread(
            pipeline=pipeline, stack=stack, ref_slice=0, mode=mode, **outputs)
        failed: list[str] = []
        thread.failed.connect(failed.append)
        try:
            thread.run()
        finally:
            stack.close()
        assert failed == []

    export("tiff_folder", out_tiff_folder=tmp_path / "export_folder")
    export("tiff", out_tiff=tmp_path / "export.tif")
    [batch] = run_batch(pipeline, [BatchTask(
        name="series", input_path=source,
        output_tiff_folder=tmp_path / "batch_folder", output_tiff=tmp_path / "batch.tif")])
    assert batch.status == "ok", batch.message
    cached = imaging.run_imaging(source, pipeline.to_json())
    assert cached.ok, cached.message

    folders = [tmp_path / "export_folder", tmp_path / "batch_folder", Path(cached.out_dir)]
    file_lists = [sorted(folder.glob("Img*.tif")) for folder in folders]
    assert [len(files) for files in file_lists] == [len(frames)] * 3
    for index in range(len(frames)):
        pages = []
        for files in file_lists:
            with tifffile.TiffFile(str(files[index])) as tif:
                page = tif.pages[0]
                pages.append((page.asarray(), json.loads(page.description), int(page.compression)))
        reference_pixels, reference_fields, _compression = pages[0]
        assert reference_pixels.dtype == np.uint16
        for pixels, fields, compression in pages[1:]:
            np.testing.assert_array_equal(pixels, reference_pixels)
            assert fields == reference_fields
            assert compression == 8
        assert reference_fields["shinari_value_scale"] == 1024

    stacks = []
    for path in (tmp_path / "export.tif", tmp_path / "batch.tif"):
        with tifffile.TiffFile(str(path)) as tif:
            assert len(tif.series) == 1
            stacks.append((tif.series[0].asarray(), json.loads(tif.pages[0].description)))
    np.testing.assert_array_equal(stacks[0][0], stacks[1][0])
    assert stacks[0][1] == stacks[1][1]
    np.testing.assert_array_equal(
        stacks[0][0], np.stack([tifffile.imread(str(p)) for p in file_lists[0]]))
