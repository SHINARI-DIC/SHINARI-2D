"""Visibility and retained values for display-only choices."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QFormLayout, QMessageBox, QScrollArea

from src.core.dic_engine import DICResult
from src.gui.plot_export import TimeSeriesPlotSettings
from src.gui.preprocess.step_panel import make_editor
from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog
from src.gui.ui_profile import UiProfile, UiProfilePolicy
from src.i18n import get_language, set_language, tr
from src.preprocess.steps import FixedPatternRemovalStep


def _choose(combo, value):
    index = combo.findData(value)
    assert index >= 0, value
    combo.setCurrentIndex(index)
    assert combo.currentData() == value


def _assert_form_row(form, widget, top, visible):
    assert widget.isVisibleTo(top) is visible
    label = form.labelForField(widget)
    if label is not None:
        assert label.isVisibleTo(top) is visible


@pytest.fixture
def display_window(main_window, monkeypatch, app):
    window = main_window
    window._ui_profile_policy = UiProfilePolicy(UiProfile.RESEARCH)
    window._apply_ui_profile_visibility()
    window._chk_correction.setChecked(True)
    # Offer the filtered source through a real active filter setting.
    window._chk_tf_median.setChecked(True)
    # Isolate the availability of the two calculated heatmap sources. No DIC,
    # filter worker, or corrected-result worker is needed to test these controls.
    monkeypatch.setattr(window, "_tfilter_cache_valid", lambda: True)
    monkeypatch.setattr(window, "_temporal_integration_cache_valid", lambda: True)
    window._sync_profile_display_modes(refresh_views=False)
    window.resize(820, 620)
    window.show()
    window._open_display_settings()
    app.processEvents()
    yield window
    window._display_settings_dialog.close()
    app.processEvents()


@pytest.mark.parametrize(
    "mode,heatmap,centers",
    [
        ("heatmap_raw", True, False),
        ("heatmap_corrected", True, False),
        ("heatmap_filtered", True, False),
        ("heatmap_temporal_p", True, False),
        ("subset_after", False, True),
        ("subset_corrected", False, True),
        ("vectors", False, True),
    ],
)
def test_render_choices_follow_the_mode_with_settings_open(
        display_window, app, mode, heatmap, centers):
    window = display_window
    _choose(window._combo_display_mode, mode)
    app.processEvents()
    assert window._selected_display_mode() == mode
    assert window._combo_overlay.isVisibleTo(window) is heatmap
    assert window._lbl_overlay.isVisibleTo(window) is heatmap
    assert window._combo_draw_style.isVisibleTo(window) is heatmap
    assert window._lbl_draw_style.isVisibleTo(window) is heatmap
    # The color range and the opacity act on the heatmap and on nothing else.
    for widget in (
            window._lbl_cbar, window._lbl_cbar_min, window._spin_cbar_min,
            window._lbl_cbar_max, window._spin_cbar_max,
            window._lbl_opacity, window._slider_opacity, window._spin_opacity,
    ):
        assert widget.isVisibleTo(window) is heatmap
    # The threshold still colors the crosses and arrows; the strain measure
    # still sets what every output writes.
    assert window._slider_quality.isVisibleTo(window)
    assert window._spin_quality.isVisibleTo(window)
    assert window._combo_strain_measure.isVisibleTo(window)
    form = window._display_settings_form
    settings = window._display_settings_dialog
    _assert_form_row(form, window._combo_overlay_cmap, settings, heatmap)
    _assert_form_row(form, window._chk_only_moving, settings, centers)
    # The vector mode also draws subset crosses, so its movement selection is
    # intentionally available. Display changes must preserve the analysis settings.
    assert window._chk_correction.isChecked() is True
    # This change does not expand into hiding all dependent numerical fields.
    assert window._spin_vector_scale.isVisibleTo(settings)
    assert window._spin_render_stride.isVisibleTo(settings)
    assert window._spin_move_threshold.isVisibleTo(settings)


def test_initial_render_choices_match_raw_heatmap(main_window):
    window = main_window
    assert window._combo_display_mode.currentData() == "heatmap_raw"
    assert not window._combo_draw_style.isHidden()
    assert not window._lbl_draw_style.isHidden()
    assert not window._combo_overlay_cmap.isHidden()
    assert window._chk_only_moving.isHidden()


def test_hidden_render_choices_keep_values_and_preset_keys(display_window):
    window = display_window
    _choose(window._combo_draw_style, "cell_follow")
    _choose(window._combo_overlay_cmap, "viridis")
    window._chk_only_moving.setChecked(True)
    before = window._preset_dict()

    _choose(window._combo_display_mode, "vectors")
    after = window._preset_dict()
    for key in (
        "draw_style", "overlay_interpolation", "overlay_follow_deformation",
        "overlay_colormap",
    ):
        assert after[key] == before[key]
    assert after["draw_style"] == "cell_follow"
    assert after["overlay_interpolation"] == "nearest"
    assert after["overlay_follow_deformation"] == "follow"
    assert after["overlay_colormap"] == "viridis"
    assert window._chk_only_moving.isChecked()

    _choose(window._combo_display_mode, "heatmap_raw")
    assert window._combo_draw_style.currentData() == "cell_follow"
    assert window._combo_overlay_cmap.currentData() == "viridis"
    assert window._chk_only_moving.isChecked()
    assert window._chk_only_moving.isHidden()


def test_profile_rebuild_updates_choices_even_without_redrawing(display_window):
    window = display_window
    window._sync_profile_display_modes(
        refresh_views=False, preferred_mode="vectors")
    assert window._combo_display_mode.currentData() == "vectors"
    assert window._combo_draw_style.isHidden()
    assert window._combo_overlay_cmap.isHidden()
    assert not window._chk_only_moving.isHidden()
    window._sync_profile_display_modes(
        refresh_views=False, preferred_mode="heatmap_raw")
    assert not window._combo_draw_style.isHidden()
    assert not window._combo_overlay_cmap.isHidden()
    assert window._chk_only_moving.isHidden()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "mode,visible", [("auto_inpaint", False), ("subtract", True), ("inpaint", False)])
def test_fixed_pattern_baseline_initial_visibility(app, mode, visible, enabled):
    step = FixedPatternRemovalStep(
        enabled=enabled, mode=mode, baseline_mode="per_row")
    editor = make_editor(step)
    try:
        editor.show()
        app.processEvents()
        _assert_form_row(editor._params_form, editor.baseline_combo, editor, visible)
        assert editor.baseline_combo.currentData() == "per_row"
        assert step.to_dict()["baseline_mode"] == "per_row"
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


def test_fixed_pattern_mode_roundtrip_retains_the_subtraction_baseline(app):
    step = FixedPatternRemovalStep(mode="subtract", baseline_mode="global")
    editor = make_editor(step)
    try:
        editor.show()
        app.processEvents()
        _choose(editor.baseline_combo, "per_row")
        expected = step.to_dict()
        for mode, visible in (
            ("auto_inpaint", False), ("subtract", True),
            ("inpaint", False), ("subtract", True),
        ):
            _choose(editor.mode_combo, mode)
            _assert_form_row(editor._params_form, editor.baseline_combo, editor, visible)
            assert step.to_dict() == dict(expected, mode=mode)
            assert editor.baseline_combo.currentData() == "per_row"
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


def _find_form_field(dialog, label):
    matches = []
    for form in dialog.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            label_item = form.itemAt(row, QFormLayout.LabelRole)
            field_item = form.itemAt(row, QFormLayout.FieldRole)
            if label_item is None or field_item is None:
                continue
            label_widget = label_item.widget()
            if label_widget is not None and label_widget.text() == tr(label):
                matches.append((form, field_item.widget()))
    assert len(matches) == 1, (label, len(matches))
    return matches[0]


@pytest.fixture
def plot_dialog(monkeypatch, app):
    import src.gui.subset_timeseries_dialog as module

    monkeypatch.setattr(module, "load_plot_settings", TimeSeriesPlotSettings)
    dialog = SubsetTimeSeriesDialog()
    dialog.resize(820, 620)
    dialog.show()
    app.processEvents()
    yield dialog
    dialog._save_timer.stop()
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


@pytest.mark.parametrize(
    "grid,legend", [(False, False), (False, True), (True, False), (True, True)])
def test_plot_style_choices_follow_their_own_toggle(plot_dialog, grid, legend):
    dialog = plot_dialog
    _, grid_check = _find_form_field(dialog, "グリッド")
    _, legend_check = _find_form_field(dialog, "凡例")
    grid_check.setChecked(grid)
    legend_check.setChecked(legend)
    grid_form, grid_style = _find_form_field(dialog, "線種")
    legend_form, legend_loc = _find_form_field(dialog, "位置")
    _assert_form_row(grid_form, grid_style, dialog, grid)
    _assert_form_row(legend_form, legend_loc, dialog, legend)
    assert dialog._plot_settings.show_grid is grid
    assert dialog._plot_settings.legend_on is legend


def test_hidden_plot_style_values_survive_toggle_and_preset_rebuild(plot_dialog):
    dialog = plot_dialog
    _, grid_style = _find_form_field(dialog, "線種")
    _, legend_loc = _find_form_field(dialog, "位置")
    _choose(grid_style, ":")
    _choose(legend_loc, "lower left")
    expected = asdict(dialog._plot_settings)
    _, grid_check = _find_form_field(dialog, "グリッド")
    _, legend_check = _find_form_field(dialog, "凡例")
    grid_check.setChecked(False)
    legend_check.setChecked(False)
    assert asdict(dialog._plot_settings) == dict(
        expected, show_grid=False, legend_on=False)

    # Loading a style replaces the entire container: its new rows must follow
    # the loaded booleans, with the selected but inactive choices retained.
    saved = replace(dialog._plot_settings)
    dialog._apply_plot_settings_object(saved)
    for label in ("線種", "位置"):
        form, field = _find_form_field(dialog, label)
        _assert_form_row(form, field, dialog, False)
    assert asdict(dialog._plot_settings) == dict(
        expected, show_grid=False, legend_on=False)
    _, grid_check = _find_form_field(dialog, "グリッド")
    _, legend_check = _find_form_field(dialog, "凡例")
    grid_check.setChecked(True)
    legend_check.setChecked(True)
    assert asdict(dialog._plot_settings) == expected
    _, grid_style = _find_form_field(dialog, "線種")
    _, legend_loc = _find_form_field(dialog, "位置")
    assert grid_style.currentData() == ":"
    assert legend_loc.currentData() == "lower left"
    assert grid_style.isVisibleTo(dialog)
    assert legend_loc.isVisibleTo(dialog)


@pytest.mark.parametrize("multiple", [False, True])
def test_legend_position_remains_available_for_single_and_multiple_points(
        plot_dialog, multiple):
    dialog = plot_dialog
    shape = (2, 2)
    gx, gy = np.meshgrid(np.arange(2, dtype=float), np.arange(2, dtype=float))
    results = [
        DICResult(
            displacements=np.zeros(shape + (2,)), correlation=np.ones(shape),
            exx=np.full(shape, 0.01 * frame), eyy=np.zeros(shape), exy=np.zeros(shape),
            grid_x=gx, grid_y=gy,
        )
        for frame in range(3)
    ]
    if multiple:
        dialog.update_subsets(
            results, [(0, 0), (1, 1)], ["#123456", "#654321"], field="exx")
    else:
        dialog.update_subset(results, 0, 0, field="exx")
    form, location = _find_form_field(dialog, "位置")
    _assert_form_row(form, location, dialog, True)
    _choose(location, "upper right")
    assert dialog._plot_settings.legend_loc == "upper right"
    assert dialog._ax.get_legend() is not None


# Render evidence complements the behavioural tests above. It does not replace
# their value/preset checks or the existing numerical/output regression tests.
@pytest.fixture
def readable_render_font(app):
    """Install Japanese/Latin glyphs before any render fixture builds widgets.

    Follows test_standard_carryover_gui's font selection, without a
    dependency on main_window: font metrics must exist during layout creation.
    """
    previous = QFont(app.font())
    registered_ids = []

    def supported_font():
        families = QFontDatabase.families()
        preferred = ["Meiryo", "Yu Gothic UI", "Yu Gothic", "MS Gothic",
                     "Noto Sans CJK JP", previous.family()]
        for family in dict.fromkeys(preferred + families):
            if family not in families:
                continue
            font = QFont(previous)
            font.setFamily(family)
            metrics = QFontMetrics(font)
            if metrics.inFont("A") and metrics.inFont("適"):
                return font
        return None

    try:
        font = supported_font()
        if font is None:
            windows_root = Path(os.environ.get("SystemRoot") or
                                os.environ.get("WINDIR") or r"C:\Windows")
            assert windows_root.is_absolute() and not str(windows_root).startswith("\\\\")
            fonts_dir = (windows_root / "Fonts").resolve()
            for filename in ("meiryo.ttc", "segoeui.ttf"):
                path = (fonts_dir / filename).resolve()
                assert path.is_relative_to(fonts_dir)
                if not path.is_file():
                    continue
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id >= 0:
                    registered_ids.append(font_id)
                font = supported_font()
                if font is not None:
                    break
        assert font is not None, "Japanese and Latin glyphs are required for render evidence"
        app.setFont(font)
        assert QFontMetrics(app.font()).inFont("A")
        assert QFontMetrics(app.font()).inFont("適")
        yield QFont(font)
    finally:
        app.setFont(previous)
        for font_id in reversed(registered_ids):
            assert QFontDatabase.removeApplicationFont(font_id)


@pytest.fixture
def render_environment(readable_render_font, language, monkeypatch):
    previous = get_language()
    set_language(language)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    try:
        yield readable_render_font
    finally:
        set_language(previous)


def _dispose_render_widget(widget, app):
    assert widget.close()
    widget.deleteLater()
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _assert_visible_inside(widget, container):
    assert widget.isVisibleTo(container)
    rect = widget.rect()
    rect.moveTopLeft(widget.mapTo(container, rect.topLeft()))
    assert container.rect().contains(rect), (widget.objectName(), rect, container.rect())
    metrics = QFontMetrics(widget.font())
    assert metrics.inFont("A") and metrics.inFont("適")


def _assert_row_inside(form, field, container):
    _assert_visible_inside(field, container)
    label = form.labelForField(field)
    if label is not None:
        _assert_visible_inside(label, container)


def _save_render(widget, path, *, language, scope, scrolls=()):
    """Keep real dimensions and scroll bounds next to the PNG for review."""
    pixmap = widget.grab()
    assert not pixmap.isNull()
    assert pixmap.save(str(path))
    data = {
        "language": language, "scope": scope,
        "logical_size": [widget.width(), widget.height()],
        "pixel_size": [pixmap.width(), pixmap.height()],
        "device_pixel_ratio": pixmap.devicePixelRatio(),
        "font_family": widget.font().family(),
        "horizontal_scrolls": {
            name: {"minimum": scroll.horizontalScrollBar().minimum(),
                   "maximum": scroll.horizontalScrollBar().maximum(),
                   "value": scroll.horizontalScrollBar().value()}
            for name, scroll in scrolls
        },
    }
    path.with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def render_main_window(render_environment, app):
    from src.gui.app_window import MainWindow

    # render_environment -> readable_render_font has already set QApplication's
    # font. Do not replace this fixture with a dependency on main_window.
    window = MainWindow()
    window.setFont(render_environment)
    try:
        window.resize(820, 620)
        window.show()
        window._main_splitter.setSizes([270, 550])
        window._tabs_panel.setCurrentIndex(2)
        app.processEvents()
        assert (window.width(), window.height()) == (820, 620)
        yield window
    finally:
        settings = getattr(window, "_display_settings_dialog", None)
        if settings is not None:
            settings.close()
        window._shell_force_close = True
        _dispose_render_widget(window, app)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode,heatmap", [("subset_after", False), ("heatmap_raw", True)])
def test_render_main_and_display_settings_at_820_by_620(
        render_main_window, app, tmp_path, language, mode, heatmap):
    window = render_main_window
    _choose(window._combo_display_mode, mode)
    app.processEvents()
    assert window._combo_draw_style.isVisibleTo(window) is heatmap
    assert window._lbl_draw_style.isVisibleTo(window) is heatmap
    sidebar = window._tabs_panel.currentWidget()
    assert isinstance(sidebar, QScrollArea)
    assert sidebar.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert sidebar.horizontalScrollBar().maximum() == 0
    controls = window._controls_scroll
    # This existing right-side toolbar intentionally permits horizontal scroll.
    # Preserve that scope while proving each relevant choice can be reached.
    controls.ensureWidgetVisible(window._combo_display_mode)
    app.processEvents()
    _assert_visible_inside(window._combo_display_mode, controls.viewport())
    _save_render(window, tmp_path / f"main_{mode}_{language}.png",
                 language=language, scope="main window; display mode reachable",
                 scrolls=(("sidebar", sidebar), ("display_toolbar", controls)))
    if heatmap:
        controls.ensureWidgetVisible(window._combo_draw_style)
        app.processEvents()
        _assert_visible_inside(window._combo_draw_style, controls.viewport())
        _save_render(window, tmp_path / f"draw_style_{language}.png",
                     language=language, scope="main window; heatmap draw style reachable",
                     scrolls=(("sidebar", sidebar), ("display_toolbar", controls)))

    window._open_display_settings()
    settings = window._display_settings_dialog
    settings.adjustSize()
    app.processEvents()
    assert settings.width() <= 820 and settings.height() <= 620
    form = window._display_settings_form
    for field, visible in (
        (window._combo_overlay_cmap, heatmap),
        (window._chk_only_moving, not heatmap),
    ):
        _assert_form_row(form, field, settings, visible)
        if visible:
            _assert_row_inside(form, field, settings)
    _save_render(settings, tmp_path / f"display_settings_{mode}_{language}.png",
                 language=language, scope="modeless display settings; natural size")


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode,visible", [("subtract", True), ("auto_inpaint", False)])
def test_render_compact_fixed_pattern_editor(
        render_environment, app, tmp_path, language, mode, visible):
    editor = make_editor(FixedPatternRemovalStep(mode=mode, baseline_mode="per_row"))
    editor.setFont(render_environment)
    try:
        # This is the actual parameter editor, not a substitute full application
        # shell. Its 320-pixel width keeps the compact-panel constraint visible.
        editor.resize(320, 620)
        editor.show()
        app.processEvents()
        assert (editor.width(), editor.height()) == (320, 620)
        _assert_row_inside(editor._params_form, editor.mode_combo, editor)
        _assert_form_row(editor._params_form, editor.baseline_combo, editor, visible)
        if visible:
            _assert_row_inside(editor._params_form, editor.baseline_combo, editor)
        assert not editor.findChildren(QScrollArea)
        _save_render(editor, tmp_path / f"fixed_pattern_{mode}_{language}.png",
                     language=language, scope="compact fixed-pattern editor only")
    finally:
        _dispose_render_widget(editor, app)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("enabled", [False, True])
def test_render_plot_grid_and_legend_choices_at_820_by_620(
        render_environment, monkeypatch, app, tmp_path, language, enabled):
    import src.gui.subset_timeseries_dialog as module

    monkeypatch.setattr(module, "load_plot_settings", TimeSeriesPlotSettings)
    dialog = SubsetTimeSeriesDialog()
    dialog.setFont(render_environment)
    try:
        dialog.resize(820, 620)
        dialog.show()
        app.processEvents()
        assert (dialog.width(), dialog.height()) == (820, 620)
        for label in ("グリッド", "凡例"):
            _, toggle = _find_form_field(dialog, label)
            toggle.setChecked(enabled)
        app.processEvents()
        scroll = dialog._settings_scroll
        assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert scroll.horizontalScrollBar().maximum() == 0
        for name, toggle_label, choice_label in (
            ("grid", "グリッド", "線種"), ("legend", "凡例", "位置"),
        ):
            toggle_form, toggle = _find_form_field(dialog, toggle_label)
            choice_form, choice = _find_form_field(dialog, choice_label)
            _assert_form_row(choice_form, choice, dialog, enabled)
            # Scroll the actual settings area to the section being reviewed.
            scroll.ensureWidgetVisible(toggle)
            app.processEvents()
            _assert_row_inside(toggle_form, toggle, scroll.viewport())
            if enabled:
                scroll.ensureWidgetVisible(choice)
                app.processEvents()
                _assert_row_inside(choice_form, choice, scroll.viewport())
            _save_render(dialog, tmp_path / f"plot_{name}_{int(enabled)}_{language}.png",
                         language=language, scope=f"graph settings: {name}; enabled={enabled}",
                         scrolls=(("graph_settings", scroll),))
    finally:
        dialog._save_timer.stop()
        _dispose_render_widget(dialog, app)
