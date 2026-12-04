"""Focused regressions for the time-series filter and plot layout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from src.core.dic_engine import DICResult
from src.core.temporal_filter import TemporalFilterParameters
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def readable_ui_font(app):
    """Offscreen Qt on Windows has no system fonts unless one is registered."""
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/meiryo.ttc"
    font_id = QFontDatabase.addApplicationFont(str(font_path)) if font_path.exists() else -1
    old_font = app.font()
    font = QFont("Meiryo", 9) if font_id >= 0 else QFont(old_font)
    app.setFont(font)
    yield font
    app.setFont(old_font)
    if font_id >= 0:
        QFontDatabase.removeApplicationFont(font_id)


def _results(values) -> list[DICResult]:
    grid_x, grid_y = np.meshgrid(np.arange(2), np.arange(2))
    out = []
    for value in values:
        field = np.full((2, 2), float(value), dtype=np.float64)
        out.append(DICResult(
            displacements=np.zeros((2, 2, 2), dtype=np.float64),
            correlation=np.full((2, 2), 0.8, dtype=np.float64),
            exx=field,
            eyy=np.zeros((2, 2), dtype=np.float64),
            exy=np.zeros((2, 2), dtype=np.float64),
            grid_x=grid_x.astype(np.float64),
            grid_y=grid_y.astype(np.float64),
        ))
    return out


def _dialog(values=(0.0, 0.0, 10.0, 0.0, 0.0)) -> SubsetTimeSeriesDialog:
    dialog = SubsetTimeSeriesDialog()
    settings = dialog._plot_settings
    settings.strain_unit = "%"
    settings.xlabel = ""
    settings.ylabel = ""
    settings.x_axis_mode = "frame"
    settings.swap_axes = False
    settings.invert_x = False
    settings.invert_y = False
    dialog.update_subset(
        _results(values), 0, 0, field="exx", fps=100.0,
        frame_offset=0, frame_step=1, first_rel_idx=1,
    )
    return dialog


def test_dimensionless_correlation_hides_unit_and_keeps_numeric_scale(app):
    dialog = _dialog((1.0, 2.0, 3.0))
    index = dialog._combo_field.findData("correlation")
    dialog._combo_field.setCurrentIndex(index)
    dialog._redraw()

    assert dialog._lbl_unit.isHidden()
    assert dialog._combo_unit.isHidden()
    np.testing.assert_allclose(dialog._ax.lines[0].get_ydata(), [0.8, 0.8, 0.8])
    assert dialog._ax.get_ylabel() == "Correlation coefficient"
    assert "%" not in dialog._ax.get_ylabel()

    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("u"))
    assert dialog._combo_unit.isHidden()
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("exx"))
    assert not dialog._combo_unit.isHidden()
    dialog.close()


def test_parameter_change_keeps_graph_and_previews_one_series(app):
    dialog = _dialog()
    dialog.update_filter(
        TemporalFilterParameters(enabled=True, median_on=True, median_window=3),
        fps=100.0,
        filtered_results=None,
    )

    filtered = dialog._filtered_series(0, 0, "exx")
    assert filtered is not None
    assert filtered[2] == pytest.approx(0.0)
    assert len(dialog._ax.lines) == 2
    assert "プレビュー中" in dialog._lbl_filter_state.text()
    assert dialog._ax.lines[1].get_label() == "フィルタプレビュー"
    assert dialog._chk_filtered.isEnabled()
    assert dialog._chk_filtered.isChecked()
    assert dialog._chk_filtered.text() == "フィルタプレビュー"
    export_axis = Figure().add_subplot(111)
    assert dialog._render_into(export_axis, "exx")
    assert export_axis.lines[1].get_label() == "フィルタプレビュー"
    dialog.close()


def test_filter_popup_separates_preview_from_full_data_application(app):
    dialog = _dialog()
    previewed = []
    applied = []
    dialog.filter_preview_changed.connect(previewed.append)
    dialog.apply_filter_to_all_requested.connect(applied.append)

    dialog.show()
    dialog._btn_timeseries_filter.click()
    app.processEvents()
    popup = dialog._filter_dialog
    assert popup is not None and popup.isVisible()
    assert popup._spin_median_window.isHidden()

    popup._chk_median.setChecked(True)
    app.processEvents()
    assert popup._spin_median_window.isVisible()
    assert previewed and previewed[-1].median_on
    assert not applied
    assert len(dialog._ax.lines) == 2

    popup._btn_apply_all.click()
    assert applied and applied[-1].median_on
    popup.close()
    dialog.close()


def test_filter_popup_windows_move_to_odd_sizes(app):
    from PySide6.QtTest import QTest

    dialog = _dialog()
    dialog.show()
    dialog._btn_timeseries_filter.click()
    app.processEvents()
    popup = dialog._filter_dialog
    popup._chk_hampel.setChecked(True)
    popup._chk_median.setChecked(True)
    for spin in (popup._spin_hampel_window, popup._spin_median_window):
        line = spin.lineEdit()
        line.selectAll()
        QTest.keyClicks(line, "8")
        QTest.keyClick(line, Qt.Key_Return)
        spin.interpretText()
        assert spin.value() == 9
        spin.stepBy(1)
        assert spin.value() == 11
    params = popup.parameters()
    assert params.hampel_window == 11 and params.median_window == 11
    popup.close()
    dialog.close()


def test_completed_full_field_result_takes_priority_over_preview(app):
    dialog = _dialog((0.0, 0.0, 10.0, 0.0, 0.0))
    full = _results((11.0, 12.0, 13.0, 14.0, 15.0))
    params = TemporalFilterParameters(enabled=True, median_on=True, median_window=3)
    dialog.update_filter(params, fps=100.0, filtered_results=full)

    np.testing.assert_allclose(
        dialog._filtered_series(0, 0, "exx"), [11, 12, 13, 14, 15])
    assert "全解析結果へ適用済み" in dialog._lbl_filter_state.text()
    assert dialog._ax.lines[1].get_label() == "フィルタ後"
    assert dialog._chk_filtered.text() == "フィルタ後"
    dialog.close()


@pytest.mark.parametrize("params", [
    None,
    TemporalFilterParameters(enabled=False, median_on=True),
    TemporalFilterParameters(enabled=True),
])
def test_filter_off_never_offers_a_checked_filtered_curve(app, params):
    dialog = _dialog()
    dialog.update_filter(params)

    assert not dialog._chk_filtered.isChecked()
    assert dialog._chk_filtered.isHidden()
    assert dialog._chk_raw.isChecked()
    assert len(dialog._ax.lines) == 1
    np.testing.assert_array_equal(
        dialog._ax.lines[0].get_ydata(), [0, 0, 1000, 0, 0])
    assert "OFF" in dialog._lbl_filter_state.text()
    # This opens the settings editor; it is not a filter-enabled toggle.
    assert dialog._btn_timeseries_filter.isEnabled()
    assert not dialog._btn_timeseries_filter.isCheckable()
    dialog.close()


def test_disabling_filter_restores_source_curve_and_reenable_previews(app):
    dialog = _dialog()
    params = TemporalFilterParameters(enabled=True, median_on=True, median_window=3)
    dialog.update_filter(params)
    dialog._chk_raw.setChecked(False)
    assert len(dialog._ax.lines) == 1
    assert dialog._ax.lines[0].get_label() == "フィルタプレビュー"

    dialog.update_filter(None)
    assert dialog._chk_raw.isChecked()
    assert not dialog._chk_filtered.isChecked()
    assert not dialog._chk_filtered.isEnabled()
    assert len(dialog._ax.lines) == 1
    np.testing.assert_array_equal(
        dialog._ax.lines[0].get_ydata(), [0, 0, 1000, 0, 0])

    dialog.update_filter(params)
    assert dialog._chk_filtered.isChecked()
    assert len(dialog._ax.lines) == 2
    # A subsequent graph refresh must preserve a user's hidden preview.
    dialog._chk_filtered.setChecked(False)
    dialog.update_filter(params)
    assert not dialog._chk_filtered.isChecked()
    assert len(dialog._ax.lines) == 1
    dialog.close()


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("preview", [False, True])
def test_initial_820_by_620_view_fits_complete_canvas_without_scroll(
        app, monkeypatch, tmp_path, readable_ui_font, language, preview):
    from src import i18n

    monkeypatch.setattr(i18n, "_LANG", language)
    dialog = _dialog(np.linspace(0.0, 1.0, 20))
    dialog.setFont(readable_ui_font)
    if preview:
        dialog.update_filter(TemporalFilterParameters(
            enabled=True, median_on=True, median_window=3))
    dialog._plot_settings.figsize_w_cm = 20.0
    dialog._plot_settings.figsize_h_cm = 12.0
    dialog.resize(820, 620)
    dialog.show()
    app.processEvents()
    dialog._fit_preview_to_viewport()
    dialog._canvas.draw()

    assert dialog.width() <= 820
    assert dialog.height() <= 620
    assert dialog._chk_filtered.isHidden() is (not preview)
    if preview:
        assert dialog._chk_filtered.geometry().right() < dialog.width()
        assert dialog._btn_reset_view_range.y() > dialog._chk_filtered.y()
    assert dialog._btn_timeseries_filter.y() == dialog._btn_reset_view_range.y()
    viewport = dialog._canvas_scroll.viewport().size()
    assert dialog._canvas.width() <= viewport.width()
    assert dialog._canvas.height() <= viewport.height()
    assert not dialog._canvas_scroll.horizontalScrollBar().isVisible()
    assert not dialog._canvas_scroll.verticalScrollBar().isVisible()
    assert dialog._settings_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert dialog._settings_scroll.horizontalScrollBar().maximum() == 0

    renderer = dialog._canvas.get_renderer()
    xlabel_box = dialog._ax.xaxis.label.get_window_extent(renderer=renderer)
    assert xlabel_box.y0 >= -1.0
    assert xlabel_box.y1 <= dialog._canvas.height() + 1.0
    assert dialog.grab().save(str(tmp_path / f"graph-{language}-{int(preview)}.png"))
    dialog.close()


def test_choice_settings_show_localized_text_and_keep_the_stored_values(app):
    from src.gui.plot_export import LEGEND_LOCS

    dialog = _dialog()
    axis = dialog._make_setting_widget("x_axis_mode", "choice", ("time", "frame"))
    assert [axis.itemText(i) for i in range(axis.count())] == ["時間", "フレーム番号"]
    assert [axis.itemData(i) for i in range(axis.count())] == ["time", "frame"]
    assert axis.currentData() == "frame"   # _dialog() starts with the frame axis
    axis.setCurrentIndex(axis.findData("time"))
    assert dialog._plot_settings.x_axis_mode == "time"

    ticks = dialog._make_setting_widget("tick_direction", "choice", ("out", "in"))
    assert [ticks.itemText(i) for i in range(ticks.count())] == ["外向き", "内向き"]
    ticks.setCurrentIndex(ticks.findData("out"))
    assert dialog._plot_settings.tick_direction == "out"

    legend = dialog._make_setting_widget("legend_loc", "choice", LEGEND_LOCS)
    assert [legend.itemData(i) for i in range(legend.count())] == list(LEGEND_LOCS)
    assert legend.itemText(legend.findData("lower center")) == "下中央"
    legend.setCurrentIndex(legend.findData("upper right"))
    assert dialog._plot_settings.legend_loc == "upper right"

    # Line-style symbols are shown as they are.
    style = dialog._make_setting_widget(
        "grid_linestyle", "choice", ("--", "-", ":", "-."))
    assert [style.itemText(i) for i in range(style.count())] == ["--", "-", ":", "-."]
    # Changing a setting starts the dialog's 500 ms save timer. Stop it so the
    # settings are not written to the preferences file after this test ends.
    dialog._save_timer.stop()
    dialog.close()


def test_component_names_are_not_the_english_axis_labels(app):
    dialog = _dialog()
    combo = dialog._combo_field
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert texts[0] == "Exx" and "相関" in texts
    assert not any("Strain" in text or "Coefficient" in text for text in texts)
    assert combo.itemData(0) == "exx"        # the internal key is unchanged
    assert dialog._lbl_info.text().endswith("— Exx")
    assert "Normal strain" in dialog._ax.get_ylabel()   # plots stay English
    dialog.close()


def test_capture_rate_field_shows_its_unit(app):
    dialog = _dialog()
    dialog._spin_fps.setValue(120.0)
    assert dialog._spin_fps.text() == "120.00 fps"
    assert dialog._spin_fps.value() == pytest.approx(120.0)
    dialog._spin_fps.setValue(0.0)
    assert dialog._spin_fps.text() == "—"
    dialog.close()


def test_capture_rate_field_keeps_two_decimals(app):
    dialog = _dialog()
    dialog._sync_source_fps(29.97)
    assert dialog._spin_fps.text() == "29.97 fps"
    assert dialog._fps == pytest.approx(29.97)
    assert dialog._spin_fps.value() == pytest.approx(29.97)
    dialog.close()


def test_unavailable_series_message_names_the_component_and_next_step(app):
    dialog = _dialog()
    dialog.update_subset(
        _results((0.0, 1.0)), 7, 9, field="exx", fps=100.0,
        frame_offset=0, frame_step=1, first_rel_idx=1,
    )
    text = dialog._lbl_info.text()
    assert "成分「Exx」" in text
    assert "行 7, 列 9" in text
    assert "選択してください" in text
    assert "'exx'" not in text and "{" not in text
    dialog.close()


# The display scaling must be chosen before the QApplication exists, so the
# window is measured in a separate process. One JSON line per state.
_HIDPI_PROBE = r'''
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import numpy as np
from PySide6.QtGui import QImage, QResizeEvent
from PySide6.QtWidgets import QApplication

from src import i18n
from src.core.dic_engine import DICResult
from src.gui import display_cache_ui, plot_export, theme, ui_profile
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

tmp = tempfile.TemporaryDirectory()
# Keep the probe off the installation's preferences file.
for module in (i18n, plot_export, theme, ui_profile, display_cache_ui):
    module._PREF_PATH = Path(tmp.name) / "app_preferences.json"
i18n._LANG = "ja"
app = QApplication.instance() or QApplication([])

gx, gy = np.meshgrid(np.arange(2), np.arange(2))
results = []
for k in range(60):
    f = np.full((2, 2), 0.01 * np.sin(k / 6.0), dtype=np.float64)
    results.append(DICResult(
        displacements=np.zeros((2, 2, 2), dtype=np.float64),
        correlation=np.full((2, 2), 0.8, dtype=np.float64),
        exx=f, eyy=np.zeros((2, 2)), exy=np.zeros((2, 2)),
        grid_x=gx.astype(np.float64), grid_y=gy.astype(np.float64)))


def pump(ms):
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.005)


def expected_canvas(d):
    # The preview fit rule: the configured size at the screen dpi, scaled
    # down to the viewport and never up.
    s = d._plot_settings
    w_in = max(0.5, s.figsize_w_cm / 2.54)
    h_in = max(0.5, s.figsize_h_cm / 2.54)
    base = max(24, d._preview_dpi)
    tw = max(1, int(round(w_in * base)))
    th = max(1, int(round(h_in * base)))
    vp = d._canvas_scroll.viewport().size()
    aw = max(120, vp.width() - 4)
    ah = max(100, vp.height() - 4)
    dpi = max(8.0, float(base) * min(1.0, aw / tw, ah / th))
    return [max(1, int(round(w_in * dpi))), max(1, int(round(h_in * dpi)))], w_in, h_in


def emit(d, tag):
    c = d._canvas
    fig = d._figure
    expected, w_in, h_in = expected_canvas(d)
    print(json.dumps({
        "tag": tag,
        "dialog": [d.width(), d.height()],
        "ratio": float(c.device_pixel_ratio),
        "qt_ratio": float(c.devicePixelRatioF()),
        "canvas": [c.width(), c.height()],
        "expected_canvas": expected,
        "figure_px": [float(fig.bbox.width), float(fig.bbox.height)],
        "dpi": float(fig.dpi),
        "original_dpi": float(getattr(fig, "_original_dpi", -1.0)),
        "w_in": w_in,
        "h_in": h_in,
    }), flush=True)


d = SubsetTimeSeriesDialog()
d._plot_settings.figsize_w_cm = 20.0
d._plot_settings.figsize_h_cm = 12.0
d.update_filter(None, fps=None, redraw=False)
d.update_subset(results, 0, 0, field="exx")
d.show()
pump(500)
emit(d, "open")
for tag, dw, dh in (("wider", 40, 0), ("narrower", -300, 0),
                    ("taller", 0, 60), ("shorter", 0, -300)):
    d.resize(d.width() + dw, d.height() + dh)
    pump(400)
    emit(d, tag)
d._plot_settings.figsize_w_cm = 16.0
d._apply_figure_size()
pump(300)
emit(d, "figure_size")
# A move to a screen with another ratio, exactly as the backend handles it,
# without a new fit by the dialog.
canvas = d._canvas
canvas._set_device_pixel_ratio(float(canvas.device_pixel_ratio) + 0.5)
canvas.resizeEvent(QResizeEvent(canvas.size(), canvas.size()))
emit(d, "moved")
d._plot_settings.figsize_w_cm = 20.0
path = os.path.join(tmp.name, "export.png")
ok = d._export_one("exx", path)
image = QImage(path)
print(json.dumps({"tag": "export", "ok": bool(ok),
                  "png": [image.width(), image.height()]}), flush=True)
d.close()
'''


def _probe_results():
    return _results([0.01 * np.sin(k / 6.0) for k in range(60)])


def _assert_figure_matches_canvas(row):
    ratio = row["ratio"]
    w, h = row["canvas"]
    tag = row["tag"]
    # I1: one figure pixel per device pixel of the canvas widget.
    assert abs(row["figure_px"][0] - w * ratio) < 1.0, row
    assert abs(row["figure_px"][1] - h * ratio) < 1.0, row
    # I2: text and lines scale with the logical preview size.
    assert abs(row["dpi"] / ratio - w / row["w_in"]) <= 0.5 / row["w_in"] + 1e-6, (tag, row)


@pytest.mark.parametrize("scale", ["1", "1.25", "1.5", "2"])
def test_preview_keeps_its_logical_size_at_every_display_scaling(
        app, monkeypatch, tmp_path, scale):
    from src import i18n

    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    for name in ("QT_SCREEN_SCALE_FACTORS", "QT_AUTO_SCREEN_SCALE_FACTOR",
                 "QT_ENABLE_HIGHDPI_SCALING", "QT_FONT_DPI"):
        env.pop(name, None)
    env.update(QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale, PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _HIDPI_PROBE, str(repo)],
        env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=180)
    assert proc.returncode == 0, proc.stderr[-3000:]
    rows = {row["tag"]: row for row in (
        json.loads(line) for line in proc.stdout.splitlines()
        if line.startswith("{"))}
    fitted = ("open", "wider", "narrower", "taller", "shorter", "figure_size")
    assert set(fitted) | {"moved", "export"} <= set(rows), proc.stdout

    for tag in fitted:
        row = rows[tag]
        # The probe really ran at the requested scaling.
        assert row["ratio"] == pytest.approx(float(scale)), row
        assert row["qt_ratio"] == pytest.approx(float(scale)), row
        _assert_figure_matches_canvas(row)
        # I3: no stale canvas size after any fit.
        assert row["canvas"] == row["expected_canvas"], row
        # I4: a later ratio change starts from the logical preview dpi.
        assert abs(row["original_dpi"] * row["ratio"] - row["dpi"]) < 1e-6, row
    # The resizes and the size setting really changed the canvas.
    assert rows["narrower"]["canvas"] != rows["open"]["canvas"]
    assert rows["shorter"]["canvas"] != rows["taller"]["canvas"]
    assert rows["figure_size"]["canvas"] != rows["shorter"]["canvas"]

    # I5: the backend's own ratio handling keeps the figure on the canvas.
    moved = rows["moved"]
    assert moved["ratio"] == pytest.approx(float(scale) + 0.5)
    _assert_figure_matches_canvas(moved)

    if scale == "1":
        # I6: unchanged at 100 % scaling.
        opened = rows["open"]
        assert opened["dialog"] == [1040, 620]
        assert opened["canvas"] == [756, 454]
        assert opened["dpi"] == pytest.approx(96.0)

    # I7: export keeps its own size, independent of the screen.
    monkeypatch.setattr(i18n, "_LANG", "ja")
    reference = SubsetTimeSeriesDialog()
    try:
        reference._plot_settings.figsize_w_cm = 20.0
        reference._plot_settings.figsize_h_cm = 12.0
        reference.update_filter(None, fps=None, redraw=False)
        reference.update_subset(_probe_results(), 0, 0, field="exx")
        path = tmp_path / "reference.png"
        assert reference._export_one("exx", str(path))
    finally:
        reference.close()
    from PySide6.QtGui import QImage
    image = QImage(str(path))
    assert rows["export"]["ok"]
    assert rows["export"]["png"] == [image.width(), image.height()]


# --- Tracking-only series when both curve boxes are cleared ---------------

_BASE_VALUES = (0.0, 0.0, 10.0, 0.0, 0.0)
_TRACKING_VALUES = (1.0, 2.0, 3.0, 4.0, 5.0)
_PREVIEW = TemporalFilterParameters(enabled=True, median_on=True, median_window=3)


def _data_lines(dialog, ax=None):
    ax = dialog._ax if ax is None else ax
    return [line for line in ax.get_lines() if line is not dialog._cursor_line]


def _legend_texts(ax):
    legend = ax.get_legend()
    return [] if legend is None else [text.get_text() for text in legend.get_texts()]


def _percent(values):
    return np.asarray(values, dtype=np.float64) * 100.0


def _graph_dialog(*, base_label="Corrected", tracking=_TRACKING_VALUES,
                  preview=False) -> SubsetTimeSeriesDialog:
    """A graph of a corrected-like base series with its tracking-only series."""
    dialog = SubsetTimeSeriesDialog()
    settings = dialog._plot_settings
    settings.strain_unit = "%"
    settings.x_axis_mode = "frame"
    settings.swap_axes = False
    settings.legend_on = True
    settings.legend_label_raw = ""
    settings.legend_label_filtered = ""
    if preview:
        dialog.update_filter(_PREVIEW, fps=100.0, redraw=False)
    dialog.update_subset(
        _results(_BASE_VALUES), 0, 0, field="exx", fps=100.0,
        base_label=base_label,
        unprocessed_results=None if tracking is None else _results(tracking),
    )
    return dialog


def test_both_boxes_off_draw_the_tracking_only_series(app):
    dialog = _graph_dialog(preview=True)
    filtered = _percent(dialog._filtered_series(0, 0, "exx"))
    lines = _data_lines(dialog)
    assert len(lines) == 2
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_BASE_VALUES))
    np.testing.assert_allclose(lines[1].get_ydata(), filtered)

    dialog._chk_raw.setChecked(False)
    lines = _data_lines(dialog)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), filtered)

    dialog._chk_filtered.setChecked(False)
    assert not dialog._chk_raw.isChecked()
    assert not dialog._chk_filtered.isChecked()
    lines = _data_lines(dialog)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_TRACKING_VALUES))
    assert _legend_texts(dialog._ax) == ["元データ"]

    dialog._chk_raw.setChecked(True)
    lines = _data_lines(dialog)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_BASE_VALUES))
    assert _legend_texts(dialog._ax) == ["補正後"]
    dialog.close()


def test_export_draws_the_tracking_only_series_like_the_live_view(app):
    dialog = _graph_dialog(preview=True)
    dialog._chk_raw.setChecked(False)
    dialog._chk_filtered.setChecked(False)
    export_axis = Figure().add_subplot(111)
    assert dialog._render_into(export_axis, "exx")
    lines = _data_lines(dialog, export_axis)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_TRACKING_VALUES))
    assert _legend_texts(export_axis) == ["元データ"]
    dialog.close()


@pytest.mark.parametrize("base_label", ["Corrected", "Confidence temporal DIC"])
def test_without_filter_the_base_box_can_be_cleared(app, base_label):
    dialog = _graph_dialog(base_label=base_label)
    assert dialog._chk_raw.isChecked()
    np.testing.assert_allclose(
        _data_lines(dialog)[0].get_ydata(), _percent(_BASE_VALUES))

    dialog._chk_raw.setChecked(False)
    for refresh in (lambda: None, dialog._redraw, lambda: dialog.update_filter(None)):
        refresh()
        assert not dialog._chk_raw.isChecked()
        lines = _data_lines(dialog)
        assert len(lines) == 1
        np.testing.assert_allclose(lines[0].get_ydata(), _percent(_TRACKING_VALUES))
        assert _legend_texts(dialog._ax) == ["元データ"]
    dialog.close()


@pytest.mark.parametrize("base_label, tracking", [
    ("Raw", _TRACKING_VALUES),
    ("Corrected", None),
    ("Corrected", (1.0, 2.0, 3.0)),
])
def test_without_tracking_only_series_the_base_box_stays_on(app, base_label, tracking):
    dialog = _graph_dialog(base_label=base_label, tracking=tracking)
    dialog._chk_raw.setChecked(False)

    assert dialog._chk_raw.isChecked()
    lines = _data_lines(dialog)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_BASE_VALUES))
    assert _legend_texts(dialog._ax) == [dialog._base_label_for_user()]
    dialog.close()


def test_turning_the_filter_off_reveals_the_base_curve(app):
    dialog = _graph_dialog(preview=True)
    dialog._chk_raw.setChecked(False)
    assert _legend_texts(dialog._ax) == ["フィルタプレビュー"]

    dialog.update_filter(None)
    assert dialog._chk_raw.isChecked()
    lines = _data_lines(dialog)
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_ydata(), _percent(_BASE_VALUES))
    dialog.close()


def _pin_results(values) -> list[DICResult]:
    """Results whose two pins (0,0) and (1,1) differ by 1.5."""
    out = _results(values)
    for result, value in zip(out, values):
        result.exx = float(value) + np.array([[0.0, 0.5], [1.0, 1.5]])
    return out


def test_two_pins_with_both_boxes_off_draw_each_tracking_only_series(app):
    dialog = SubsetTimeSeriesDialog()
    settings = dialog._plot_settings
    settings.strain_unit = "%"
    settings.x_axis_mode = "frame"
    settings.swap_axes = False
    dialog.update_filter(_PREVIEW, fps=100.0, redraw=False)
    dialog.update_subsets(
        _pin_results(_BASE_VALUES), [(0, 0), (1, 1)], ["#1f77b4", "#ff7f0e"],
        field="exx", fps=100.0, base_label="Corrected",
        unprocessed_results=_pin_results(_TRACKING_VALUES),
    )
    dialog._chk_raw.setChecked(False)
    dialog._chk_filtered.setChecked(False)

    expected = {"(0,0)": _percent(_TRACKING_VALUES),
                "(1,1)": _percent(np.asarray(_TRACKING_VALUES) + 1.5)}
    for ax in (dialog._ax, Figure().add_subplot(111)):
        if ax is not dialog._ax:
            assert dialog._render_into(ax, "exx")
        lines = _data_lines(dialog, ax)
        assert [line.get_label() for line in lines] == ["(0,0)", "(1,1)"]
        for line in lines:
            np.testing.assert_allclose(line.get_ydata(), expected[line.get_label()])
    dialog.close()


def test_closing_the_graph_drops_the_tracking_only_series(app):
    dialog = _graph_dialog()
    assert dialog._unprocessed_results is not None
    dialog.close()
    assert dialog._unprocessed_results is None
