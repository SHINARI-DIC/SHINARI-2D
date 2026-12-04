"""Pending corrected display preserves exports and permits an immediate raw switch.

The imported preparation helpers control the Qt adapter seam. Child-process
calculation is tested separately; the assertions here concern the viewport
notice, completed image export and presentation state while a job is held.
The notice delay is zero here so a held job shows its notice at once; the
delay itself and the notice across consecutive frames are covered by
test_preparation_notice_stability.py.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSignalBlocker, Qt
from PySide6.QtGui import QImage, QFont, QFontDatabase, QFontMetrics, QRawFont

from src.gui import app_window
from src.gui.app_window import ZoomGraphicsView
from src.gui.plot_export import save_snapshot_dir
from src.i18n import get_language, set_language, tr
from tests.test_interactive_result_preparation import _prepare, _block_correction, _until

# Window tests run with three preparation lanes and with one (see conftest).
DISPLAY_LANE_COUNTS = (3, 1)


@pytest.fixture(autouse=True)
def _notice_without_delay():
    # A separate patcher, as in conftest: requesting ``monkeypatch`` here
    # would keep each test's own patches active while its window closes.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(app_window, "DISPLAY_NOTICE_DELAY_MS", 0)
        yield


@pytest.fixture
def notice_render_font(app):
    """Require every displayed glyph, including 算, before choosing a font."""
    previous = QFont(app.font())
    registered = []
    required = "計算中Calculating"

    def find_complete_font():
        families = QFontDatabase.families()
        preferred = ["Meiryo", "Yu Gothic UI", "Yu Gothic", "MS Gothic",
                     "Noto Sans CJK JP", previous.family()]
        for family in dict.fromkeys(preferred + families):
            if family not in families:
                continue
            font = QFont(previous)
            font.setFamily(family)
            if all(QFontMetrics(font).inFontUcs4(ord(char)) for char in required):
                return font
        return None

    try:
        font = find_complete_font()
        if font is None:
            local_font = Path(r"C:\Windows\Fonts\meiryo.ttc")
            if local_font.is_file():
                font_id = QFontDatabase.addApplicationFont(str(local_font))
                if font_id >= 0:
                    registered.append(font_id)
                font = find_complete_font()
        assert font is not None, "The notice needs every Japanese and English glyph"
        app.setFont(font)
        assert all(QFontMetrics(app.font()).inFontUcs4(ord(char)) for char in required)
        yield font
    finally:
        app.setFont(previous)
        for font_id in reversed(registered):
            assert QFontDatabase.removeApplicationFont(font_id)


def _finish_worker(w, release):
    release.set()
    _until(lambda: w._corrected_worker is None)


@pytest.mark.parametrize("mode", ["heatmap_raw", "subset_after"])
def test_raw_switch_publishes_without_releasing_correction(main_window, monkeypatch, mode):
    w = main_window
    raw = _prepare(w, monkeypatch)
    assert not w._strain_recompute_required()
    entered, release, calls = _block_correction(monkeypatch)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        assert w._viewport.preparation_message() == tr("計算中")
        assert w._current_result is raw[0] and w._presented_frame_index == 0
        with QSignalBlocker(w._combo_display_mode):
            w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData(mode))
        # No event-loop wait and no worker release: raw publication is synchronous.
        w._update_display()
        assert not release.is_set()
        assert 1 <= len(calls) <= w._display_preparation_service.lane_count  # one per lane, all held
        assert w._pending_playback_display is None
        assert w._current_result is raw[5] and w._presented_frame_index == 5
        assert w._current_frame[0, 0, 0] == 5
        # Correction is on, so the notice stays for the series still being
        # corrected; it shows that series' count, not the displayed frame's.
        assert w._viewport.preparation_message() == tr("計算中")
        bar = w._viewport._preparation_progress
        assert not bar.isHidden() and bar.maximum() == len(raw)
        assert bar.format().startswith(tr("補正: {done}/{total} 枚 (%p%)").split("{")[0])
        release.set()
        _until(lambda: w._viewport.preparation_message() == "")
        assert w._series_notice_progress() is None
    finally:
        _finish_worker(w, release)


def test_pending_notice_does_not_enter_completed_png(main_window, monkeypatch, tmp_path):
    w = main_window
    raw = _prepare(w, monkeypatch)
    expected = w._compose_display_image(False).copy()
    save_snapshot_dir(tmp_path)
    entered, release, _ = _block_correction(monkeypatch)
    try:
        w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
        _until(entered.is_set)
        w._export_view_png()
        files = list(tmp_path.glob("*.png"))
        assert len(files) == 1 and "_f0_" in files[0].name
        actual = cv2.imdecode(np.fromfile(files[0], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert actual is not None and actual.shape[0] == expected.shape[0]
        np.testing.assert_array_equal(actual[:, :expected.shape[1]], expected)
        assert w._current_result is raw[0] and w._presented_frame_index == 0
        assert w._pending_playback_display[2] == 5
        assert w._viewport.preparation_message() == tr("計算中")
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        # The notice ends with the corrected series, which may still finish
        # after the displayed frame.
        _until(lambda: w._viewport.preparation_message() == "")
        assert w._series_notice_progress() is None
    finally:
        _finish_worker(w, release)


def test_batch_pause_hides_notice_without_starting_preparation(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    running = [True]
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: running[0])
    w._viewport.set_preparation_message(tr("計算中"))
    w._on_batch_execution_active_changed(True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    assert w._corrected_worker is None
    assert w._current_result is raw[0] and w._presented_frame_index == 0
    assert w._pending_playback_display[2] == 5
    assert w._viewport.preparation_message() == ""
    entered, release, _ = _block_correction(monkeypatch)
    try:
        running[0] = False
        w._on_batch_execution_active_changed(False)
        _until(entered.is_set)
        assert w._viewport.preparation_message() == tr("計算中")
        release.set()
        _until(lambda: w._presented_frame_index == 5)
        _until(lambda: w._viewport.preparation_message() == "")
        assert w._series_notice_progress() is None
    finally:
        _finish_worker(w, release)


def test_invalidated_request_clears_notice(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    w._viewport.set_preparation_message(tr("計算中"))
    w._results_generation += 1
    w._resume_pending_playback_display()
    assert w._pending_playback_display is None
    assert w._viewport.preparation_message() == ""
    w._viewport.set_preparation_message(tr("計算中"))
    w._clear_strain_measure_cache()
    assert w._viewport.preparation_message() == ""


def test_failed_preparation_preserves_error_message(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    w._viewport.set_preparation_message(tr("計算中"))
    w._on_raw_finite_strain_cache_failed("controlled failure")
    error = w.statusBar().currentMessage()
    assert "controlled failure" in error
    assert w._viewport.preparation_message() == ""
    w._show_display_preparing(5)
    assert w._viewport.preparation_message() == ""
    assert w.statusBar().currentMessage() == error


def test_failed_correction_does_not_reappear_as_calculating(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    key = w._corrected_dialog_cache_key(w._active_results())
    w._corrected_worker_failed_key = key
    w.statusBar().showMessage("controlled correction failure")
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: False)
    # The user may select corrected again after the failure/fallback.
    w._resume_pending_playback_display()
    assert w._corrected_worker is None and w._pending_playback_display[2] == 5
    assert w._viewport.preparation_message() == ""
    assert w.statusBar().currentMessage() == "controlled correction failure"
    # A failed correction key must not hide an independent raw-strain wait.
    with QSignalBlocker(w._combo_display_mode):
        w._combo_display_mode.setCurrentIndex(w._combo_display_mode.findData("heatmap_raw"))
    w._show_display_preparing(5)
    assert w._viewport.preparation_message() == tr("計算中")


@pytest.mark.parametrize("operation", ["_on_busy_cancel", "_prepare_close_caches"])
def test_cancel_or_close_clears_notice(main_window, monkeypatch, operation):
    w = main_window
    _prepare(w, monkeypatch)
    monkeypatch.setattr(w._batch_panel, "is_running", lambda: True)
    w._on_playback_frame(5, np.full((120, 140, 3), 5, np.uint8))
    w._viewport.set_preparation_message(tr("計算中"))
    getattr(w, operation)()
    assert w._pending_playback_display is None
    assert w._viewport.preparation_message() == ""


def test_completion_between_prepare_checks_does_not_relight_notice(main_window, monkeypatch):
    w = main_window
    raw = _prepare(w, monkeypatch)
    calls = []
    def prepare(result, *, request=None):
        calls.append((result, request))
        assert len(calls) <= 2
        return len(calls) == 2
    monkeypatch.setattr(w, "_prepare_playback_result", prepare)
    w._viewport.set_preparation_message(tr("計算中"))
    w._update_display()
    assert len(calls) == 2 and all(call[0] is raw[0] for call in calls)
    assert w._pending_playback_display is None
    assert w._current_result is raw[0] and w._presented_frame_index == 0
    assert w._viewport.preparation_message() == ""


@pytest.mark.parametrize("language,expected", [("ja", "計算中"), ("en", "Calculating")])
def test_notice_is_legible_viewport_only_overlay(app, notice_render_font, tmp_path,
                                                language, expected):
    previous_language = get_language()
    view = None
    try:
        set_language(language)
        view = ZoomGraphicsView()
        view.setFont(notice_render_font)
        view._preparation_notice.setFont(notice_render_font)
        view.resize(820, 620)
        view.show()
        image = QImage(320, 240, QImage.Format_RGB888)
        image.fill(Qt.white)
        view.set_image(image)
        view.set_preparation_message(tr("計算中"))
        app.processEvents()
        label = view._preparation_notice
        assert label.text() == expected and label.isVisible()
        assert label.parent() is view.viewport()
        assert label.testAttribute(Qt.WA_TransparentForMouseEvents)
        assert view.viewport().rect().contains(label.geometry())
        metrics = QFontMetrics(label.font())
        assert all(metrics.inFontUcs4(ord(char)) for char in expected)
        # In this Qt environment the str/QChar and integer Unicode APIs
        # disagree for some BMP characters. Verify the physical glyphs too.
        raw_font = QRawFont.fromFont(label.font())
        assert raw_font.isValid()
        assert all(raw_font.supportsCharacter(ord(char)) for char in expected)
        glyphs = raw_font.glyphIndexesForString(expected)
        assert len(glyphs) == len(expected) and all(glyphs)
        rendered = label.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
        pixels = np.frombuffer(rendered.constBits(), dtype=np.uint8).reshape(
            rendered.height(), rendered.bytesPerLine())[:, :rendered.width() * 4]
        pixels = pixels.reshape(rendered.height(), rendered.width(), 4)
        assert np.any(pixels[:, :, :3] != pixels[0, 0, :3])
        assert label.width() >= metrics.horizontalAdvance(expected) + 12
        assert len(view.scene().items()) == 2
        assert view._pixmap_item.pixmap().toImage().convertToFormat(image.format()) == image
        assert view.grab().save(str(tmp_path / ("notice_" + language + ".png")))
        view.set_image(image)
        assert view.preparation_message() == "" and label.isHidden()
    finally:
        if view is not None:
            view.close()
            view.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        set_language(previous_language)
