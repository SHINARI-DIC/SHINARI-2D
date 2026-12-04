"""The result display controls: rows, sliders, field names and offered choices."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFontMetrics

from src.core.dic_engine import DICResult
from src.gui.ui_profile import UiProfile
from src.gui.widgets import install_wheel_guard
from src.i18n import get_language, tr
from tests.test_selection_option_visibility import (
    _assert_visible_inside,
    _dispose_render_widget,
    readable_render_font,  # noqa: F401  (fixture)
    render_environment,  # noqa: F401  (fixture)
)


# (window width, window height, sidebar width)
SMALL_SIZES = [(820, 620, 270), (820, 620, 420)]
ROOMY_SIZES = [(1320, 880, 420), (1600, 900, 420)]
ALL_SIZES = ROOMY_SIZES + SMALL_SIZES


@pytest.fixture
def toolbar_window(render_environment, app):  # noqa: F811
    from src.gui.app_window import MainWindow

    install_wheel_guard(app)
    window = MainWindow()
    window.setFont(render_environment)
    try:
        window.show()
        yield window
    finally:
        window._shell_force_close = True
        _dispose_render_widget(window, app)


def _set_size(window, app, width, height, sidebar):
    window.resize(width, height)
    window._main_splitter.setSizes([sidebar, width - sidebar])
    for _ in range(4):
        app.processEvents()


def _set_viewport_width(window, app, target):
    scroll = window._controls_scroll
    for _ in range(4):
        window.resize(window.width() + target - scroll.viewport().width(), 900)
        for _ in range(3):
            app.processEvents()
    assert scroll.viewport().width() == target


def _choose(window, app, mode):
    combo = window._combo_display_mode
    combo.setCurrentIndex(combo.findData(mode))
    for _ in range(4):
        app.processEvents()


def _result():
    x, y = np.meshgrid(np.arange(5, dtype=float), np.arange(5, dtype=float))
    return DICResult(
        displacements=np.zeros((5, 5, 2)), correlation=np.ones((5, 5)),
        exx=np.zeros((5, 5)), eyy=np.zeros((5, 5)), exy=np.zeros((5, 5)),
        grid_x=x, grid_y=y)


WIDE_SIZE = (1920, 1080, 420)


def _row_of(window, widget):
    """Which display row holds the widget: 0 to 2 for rows A to C."""
    rows = (window._display_row_a, window._display_row_b, window._display_row_c)
    found = [index for index, row in enumerate(rows) if row.indexOf(widget) >= 0]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("width,height,sidebar", ALL_SIZES + [WIDE_SIZE])
def test_sliders_stay_within_their_limits_and_match_on_a_shared_row(
        toolbar_window, app, language, width, height, sidebar):
    window = toolbar_window
    _set_size(window, app, width, height, sidebar)
    opacity = window._slider_opacity.width()
    quality = window._slider_quality.width()
    assert min(opacity, quality) >= 90
    assert max(opacity, quality) <= 180
    if _row_of(window, window._slider_opacity) == _row_of(window, window._slider_quality):
        assert abs(opacity - quality) <= 1


@pytest.mark.parametrize("language", ["ja", "en"])
def test_wide_pane_keeps_the_controls_in_two_rows(toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, *WIDE_SIZE)
    assert window._display_groups_up == (True, True)
    assert window._controls_scroll.horizontalScrollBar().maximum() == 0

    def on_the_right_of(widget, anchor):
        assert widget.geometry().left() > anchor.geometry().right()
        assert abs(widget.geometry().center().y() - anchor.geometry().center().y()) <= 2

    # Opacity follows the draw style; the threshold and the settings button
    # follow the strain measure.
    on_the_right_of(window._lbl_opacity, window._combo_draw_style)
    on_the_right_of(window._spin_opacity, window._slider_opacity)
    on_the_right_of(window._slider_quality, window._combo_strain_measure)
    on_the_right_of(window._btn_display_settings, window._spin_quality)
    assert window._display_row_c.count() == 1  # Only its closing stretch


@pytest.mark.parametrize("language", ["ja", "en"])
def test_narrow_pane_gives_opacity_and_the_threshold_a_third_row(
        toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, 820, 620, 420)
    assert window._display_groups_up == (False, False)
    assert _row_of(window, window._lbl_opacity) == 2
    assert _row_of(window, window._btn_display_settings) == 2
    # Opacity leads the row, the threshold and the settings follow.
    assert window._lbl_opacity.geometry().left() <= 2
    assert (window._slider_opacity.geometry().right()
            < window._slider_quality.geometry().left()
            < window._btn_display_settings.geometry().left())


@pytest.mark.parametrize("language", ["ja", "en"])
def test_arrangement_grows_with_the_width_and_settles_at_each(
        toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, 1600, 900, 420)
    seen = []
    for width in range(820, 1500, 24):
        _set_viewport_width(window, app, width)
        settled = window._display_groups_up
        window._sync_display_rows()
        app.processEvents()
        assert window._display_groups_up == settled
        # A group joins an upper row only when that row then fits.
        assert window._controls_scroll.horizontalScrollBar().maximum() == 0 or settled == (
            False, False)
        seen.append(settled)
    # Once a group is up, a wider pane keeps it up.
    for narrower, wider in zip(seen, seen[1:]):
        assert all(w >= n for n, w in zip(narrower, wider))
    assert seen[0] == (False, False) and seen[-1] == (True, True)


@pytest.mark.parametrize("language", ["ja"])
@pytest.mark.parametrize("mode", ["subset_after", "vectors"])
def test_arrangement_stays_while_another_display_mode_is_shown(
        toolbar_window, app, language, mode):
    window = toolbar_window
    _set_size(window, app, 1600, 900, 420)
    before = window._display_groups_up
    height = window._controls_scroll.height()
    _choose(window, app, mode)
    # The color range and opacity leave, which would make room upstairs.
    assert window._display_groups_up == before
    assert window._controls_scroll.height() == height
    _choose(window, app, "heatmap_raw")
    assert window._display_groups_up == before
    assert window._controls_scroll.height() == height


@pytest.mark.parametrize("language", ["ja"])
def test_a_narrowed_pane_rearranges_in_any_display_mode(toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, *WIDE_SIZE)
    assert window._display_groups_up == (True, True)
    _choose(window, app, "subset_after")
    _set_size(window, app, 1320, 880, 420)
    assert window._display_groups_up == (False, False)
    assert window._controls_scroll.horizontalScrollBar().maximum() == 0
    _choose(window, app, "heatmap_raw")
    assert window._display_groups_up == (False, False)
    assert window._controls_scroll.horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize("language", ["ja"])
def test_rebuilt_field_list_places_the_rows_before_the_names(
        toolbar_window, monkeypatch, language):
    window = toolbar_window
    calls = []
    rows, names = window._sync_display_rows, window._sync_overlay_label_width
    monkeypatch.setattr(window, "_sync_display_rows",
                        lambda *args: (calls.append("rows"), rows())[1])
    monkeypatch.setattr(window, "_sync_overlay_label_width",
                        lambda *args: (calls.append("names"), names())[1])
    # Added fields can widen the selector, which changes what row A has room for.
    window._refresh_overlay_combo()
    assert calls[:2] == ["rows", "names"]


@pytest.mark.parametrize("language", ["ja"])
def test_opacity_field_and_slider_share_one_value_and_redraw_once(
        toolbar_window, monkeypatch, language):
    window = toolbar_window
    spin = window._spin_opacity
    draws = []
    monkeypatch.setattr(window, "_update_display", lambda: draws.append(1))
    assert not spin.keyboardTracking()
    assert (spin.minimum(), spin.maximum(), spin.suffix()) == (0, 100, " %")
    assert spin.value() == window._slider_opacity.value() == 60

    spin.setValue(35)
    assert window._slider_opacity.value() == 35
    assert draws == [1]

    window._slider_opacity.setValue(80)
    assert spin.value() == 80
    assert draws == [1, 1]

    # The value the widgets already hold starts no redraw.
    spin.setValue(80)
    window._slider_opacity.setValue(80)
    assert draws == [1, 1]
    assert window._project_display_view()["opacity_percent"] == 80


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode", ["heatmap_raw", "subset_after"])
@pytest.mark.parametrize("width,height,sidebar", ROOMY_SIZES)
def test_controls_need_no_horizontal_scroll_at_the_default_size_and_above(
        toolbar_window, app, language, mode, width, height, sidebar):
    window = toolbar_window
    _choose(window, app, mode)
    _set_size(window, app, width, height, sidebar)
    assert window._controls_scroll.horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("width,height,sidebar", SMALL_SIZES)
def test_every_control_is_reachable_at_820_by_620(
        toolbar_window, app, language, width, height, sidebar):
    window = toolbar_window
    _set_size(window, app, width, height, sidebar)
    scroll = window._controls_scroll
    for widget in (
        window._combo_display_mode, window._combo_overlay, window._combo_draw_style,
        window._spin_cbar_min, window._spin_cbar_max, window._combo_strain_measure,
        window._slider_opacity, window._spin_opacity, window._slider_quality,
        window._spin_quality, window._btn_display_settings,
    ):
        # Scrolled by hand: ensureWidgetVisible follows a spin box's text cursor,
        # not the whole field.
        left = widget.mapTo(scroll.widget(), QPoint(0, 0)).x()
        scroll.horizontalScrollBar().setValue(
            left - (scroll.viewport().width() - widget.width()) // 2)
        app.processEvents()
        _assert_visible_inside(widget, scroll.viewport())


@pytest.mark.parametrize("language", ["ja"])
def test_threshold_field_and_slider_share_one_value_and_redraw_once(
        toolbar_window, monkeypatch, language):
    window = toolbar_window
    spin = window._spin_quality
    draws = []
    monkeypatch.setattr(window, "_update_display", lambda: draws.append(1))
    assert not spin.keyboardTracking()
    assert (spin.minimum(), spin.maximum(), spin.decimals()) == (0.0, 1.0, 2)
    assert spin.singleStep() == pytest.approx(0.01)
    assert spin.toolTip() == window._slider_quality.toolTip()

    spin.setValue(0.37)
    assert window._slider_quality.value() == 37
    assert window._quality_threshold() == pytest.approx(0.37)
    assert draws == [1]

    window._slider_quality.setValue(81)
    assert spin.value() == pytest.approx(0.81)
    assert draws == [1, 1]

    # A typed value takes effect when it is committed, like the Enter key.
    spin.lineEdit().setText("0.42")
    spin.interpretText()
    assert window._slider_quality.value() == 42
    assert draws == [1, 1, 1]

    # The value the widgets already hold starts no redraw.
    spin.setValue(0.42)
    window._slider_quality.setValue(42)
    assert draws == [1, 1, 1]


@pytest.mark.parametrize("language", ["ja", "en"])
def test_field_names_follow_the_room_and_keep_the_selection(
        toolbar_window, app, monkeypatch, language):
    window = toolbar_window
    combo = window._combo_overlay
    combo.setCurrentIndex(combo.findData("exy"))
    changes = []
    combo.currentIndexChanged.connect(changes.append)
    long_name = tr("Exy（せん断ひずみ）")

    _set_size(window, app, 1600, 900, 420)
    assert window._overlay_long_labels_shown
    assert combo.currentText() == long_name
    assert combo.currentData() == "exy"
    assert combo.sizeHint().width() > 150

    _set_size(window, app, 820, 620, 420)
    assert not window._overlay_long_labels_shown
    assert combo.currentText() == "Exy"
    assert combo.currentData() == "exy"
    assert changes == []
    # The name stays available as the item's tooltip in the short form.
    assert combo.itemData(combo.currentIndex(), Qt.ToolTipRole) == long_name

    # The colorbar and status bar keep the short name in either form.
    _set_size(window, app, 1600, 900, 420)
    titles = []
    monkeypatch.setattr(
        window._colorbar, "set_range",
        lambda _low, _high, title="": titles.append(title))
    window._update_colorbar(np.array([0.0, 1.0]), "exy")
    assert titles and titles[0].splitlines()[0] == "Exy"
    assert window._overlay_short_label("exy") == "Exy"
    assert window._overlay_short_label("correlation") == tr("相関")


@pytest.mark.parametrize("language", ["ja"])
def test_field_names_do_not_alternate_around_the_switching_width(
        toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, 1600, 900, 420)
    window._overlay_long_labels_shown = True
    row_width = window._display_row_a.sizeHint().width()
    for offset in (-3, -2, -1, 0, 1, 2, 3):
        _set_viewport_width(window, app, row_width + offset)
        settled = window._overlay_long_labels_shown
        scrollbar = window._controls_scroll.horizontalScrollBar().maximum()
        window._sync_overlay_label_width()
        app.processEvents()
        assert window._overlay_long_labels_shown is settled
        assert window._controls_scroll.horizontalScrollBar().maximum() == scrollbar


class _WideAdvanceMetrics:
    """Advances wider than the painted text, as Japanese brackets have on Windows.

    The offscreen font gives equal widths. QComboBox sizes itself by boundingRect.
    """

    def __init__(self, metrics, excess):
        self._metrics = metrics
        self._excess = excess

    def boundingRect(self, text):
        return self._metrics.boundingRect(text)

    def horizontalAdvance(self, text):
        return self._metrics.horizontalAdvance(text) + (
            self._excess if "（" in text else 0)


def _settled_form(window, *, long_names):
    combo = window._combo_overlay
    for index in range(combo.count()):
        field = str(combo.itemData(index))
        combo.setItemText(index, (
            window._overlay_long_label(field) if long_names
            else window._overlay_short_label(field)))
    window._overlay_long_labels_shown = long_names
    window._sync_overlay_label_width()
    return window._overlay_long_labels_shown


@pytest.mark.parametrize("language", ["ja"])
def test_each_width_has_one_field_name_form(
        toolbar_window, app, monkeypatch, language):
    window = toolbar_window
    combo = window._combo_overlay
    _set_size(window, app, 1600, 900, 420)
    assert window._overlay_long_labels_shown
    row_width = window._display_row_a.sizeHint().width()
    monkeypatch.setattr(
        combo, "fontMetrics", lambda: _WideAdvanceMetrics(QFontMetrics(combo.font()), 8))
    forms = {}
    for offset in (-1, 0, 1, 7, 8):
        _set_viewport_width(window, app, row_width + offset)
        forms[offset] = (
            _settled_form(window, long_names=False),
            _settled_form(window, long_names=True))
    assert forms == {
        -1: (False, False), 0: (True, True), 1: (True, True),
        7: (True, True), 8: (True, True)}


@pytest.mark.parametrize("language", ["ja", "en"])
def test_closed_field_selector_names_its_field_in_either_form(
        toolbar_window, app, language):
    window = toolbar_window
    combo = window._combo_overlay
    _set_size(window, app, 820, 620, 420)
    assert not window._overlay_long_labels_shown

    combo.setCurrentIndex(combo.findData("exy"))
    assert combo.currentText() == "Exy"
    assert combo.toolTip() == tr("Exy（せん断ひずみ）")
    combo.setCurrentIndex(combo.findData("v"))
    assert combo.toolTip() == tr("V（y方向変位）")

    # The rebuilt list emits no selection signal.
    window._refresh_overlay_combo()
    assert combo.currentData() == "v"
    assert combo.toolTip() == tr("V（y方向変位）")

    _set_size(window, app, 1600, 900, 420)
    assert window._overlay_long_labels_shown
    assert combo.currentText() == combo.toolTip() == tr("V（y方向変位）")


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode", ["subset_after", "vectors"])
@pytest.mark.parametrize("width,height,sidebar", [(1320, 880, 420), (820, 620, 420)])
def test_field_selector_leaves_with_the_heatmap_and_keeps_the_row(
        toolbar_window, app, language, mode, width, height, sidebar):
    window = toolbar_window
    _set_size(window, app, width, height, sidebar)
    combo = window._combo_overlay
    combo.setCurrentIndex(combo.findData("exy"))
    display = window._combo_display_mode
    before = (display.x(), display.y(), window._display_row_a.geometry().height())
    # The rows below set the width at 820 px, so the bar may exist but not grow.
    scroll = window._controls_scroll.horizontalScrollBar()
    scroll_before = scroll.maximum()
    changes = []
    combo.currentIndexChanged.connect(changes.append)

    _choose(window, app, mode)
    assert not combo.isVisibleTo(window)
    assert not window._lbl_overlay.isVisibleTo(window)
    # The mode selector stays where it was and nothing replaces the gap.
    assert (display.x(), display.y(), window._display_row_a.geometry().height()) == before
    assert scroll.maximum() <= scroll_before
    assert window._preset_dict()["overlay_field"] == "exy"

    _choose(window, app, "heatmap_raw")
    assert combo.isVisibleTo(window)
    assert window._lbl_overlay.isVisibleTo(window)
    assert window._selected_overlay_key() == combo.currentData() == "exy"
    assert changes == []
    assert (display.x(), display.y(), window._display_row_a.geometry().height()) == before


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode", ["subset_after", "vectors"])
@pytest.mark.parametrize("width,height,sidebar", [(1320, 880, 420), (820, 620, 420)])
def test_color_range_and_opacity_leave_with_the_heatmap_and_keep_their_values(
        toolbar_window, app, language, mode, width, height, sidebar):
    window = toolbar_window
    _set_size(window, app, width, height, sidebar)
    window._spin_cbar_max.setValue(0.05)
    window._slider_opacity.setValue(70)
    scroll = window._controls_scroll.horizontalScrollBar()
    scroll_before = scroll.maximum()

    _choose(window, app, mode)
    assert not window._spin_cbar_max.isVisibleTo(window)
    assert not window._slider_opacity.isVisibleTo(window)
    assert scroll.maximum() <= scroll_before
    # What a project stores does not depend on the mode on screen.
    view = window._project_display_view()
    field = window._selected_overlay_key()
    assert view["color_limit_overrides"][field][1] == pytest.approx(0.05)
    assert view["opacity_percent"] == 70

    _choose(window, app, "heatmap_raw")
    assert window._spin_cbar_max.isVisibleTo(window)
    assert window._slider_opacity.isVisibleTo(window)
    assert window._spin_cbar_max.value() == pytest.approx(0.05)
    assert window._slider_opacity.value() == 70
    # Back in the heatmap the two bars share the row again; the layout rounds
    # an odd remainder to one of them.
    assert abs(window._slider_opacity.width() - window._slider_quality.width()) <= 1


@pytest.mark.parametrize("language", ["ja"])
def test_field_names_settle_on_the_width_when_the_selector_returns(
        toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, 820, 620, 420)
    assert not window._overlay_long_labels_shown
    _choose(window, app, "subset_after")
    # The window grows while the selector is out of the row.
    _set_size(window, app, 1600, 900, 420)
    assert not window._overlay_long_labels_shown
    _choose(window, app, "heatmap_raw")
    assert window._overlay_long_labels_shown
    combo = window._combo_overlay
    assert combo.currentText() == window._overlay_long_label(str(combo.currentData()))

    _choose(window, app, "subset_after")
    _set_size(window, app, 820, 620, 420)
    _choose(window, app, "heatmap_raw")
    assert not window._overlay_long_labels_shown
    assert combo.currentText() == window._overlay_short_label(str(combo.currentData()))


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("mode", ["subset_after", "vectors"])
def test_value_range_belongs_to_the_field_a_heatmap_draws(main_window, language, mode):
    window = main_window
    result = _result()
    result.exx[:] = 0.5
    window._results = [result]
    window._results_generation += 1
    window._current_frame = np.zeros((12, 16), dtype=np.uint8)
    window._current_result = result
    combo = window._combo_overlay
    combo.setCurrentIndex(combo.findData("exx"))

    window._compose_display_image()
    assert "0.5" in window._lbl_stats.text()
    assert window._lbl_stats.text() != tr("値域: —")

    display = window._combo_display_mode
    display.setCurrentIndex(display.findData(mode))
    window._compose_display_image()
    assert window._lbl_stats.text() == tr("値域: —")

    display.setCurrentIndex(display.findData("heatmap_raw"))
    window._compose_display_image()
    assert "0.5" in window._lbl_stats.text()


@pytest.mark.parametrize("language", ["ja"])
def test_rebuilt_field_list_keeps_the_form_and_the_selection(
        toolbar_window, app, language):
    window = toolbar_window
    _set_size(window, app, 1600, 900, 420)
    combo = window._combo_overlay
    combo.setCurrentIndex(combo.findData("v"))
    window._refresh_overlay_combo()
    assert combo.currentData() == "v"
    assert combo.currentText() == "V（y方向変位）"
    for index in range(combo.count()):
        assert combo.itemText(index) == combo.itemData(index, Qt.ToolTipRole)


def test_every_field_has_a_long_name():
    from src.gui import app_window as aw

    assert get_language() in ("ja", "en")
    fields = {
        *aw.OVERLAY_LABELS.values(), *aw.INCOMPRESSIBILITY_OVERLAY_LABELS.values()}
    assert set(aw.OVERLAY_LONG_LABELS.values()) == fields


def test_no_background_choice_remains(main_window):
    from src.gui import app_window as aw

    assert not hasattr(aw, "BG_MODES")
    assert not hasattr(main_window, "_combo_bg")
    assert not hasattr(main_window, "_selected_bg_mode")


def _frames(window):
    window._current_result = None
    window._blank_background = np.zeros((12, 16, 3), dtype=np.uint8)
    window._current_frame = window._blank_background
    window._reference_frame = np.full((12, 16), 200, dtype=np.uint8)
    return window._blank_background


def test_missing_source_uses_the_reference_image_as_background(main_window):
    blank = _frames(main_window)
    composed = main_window._compose_display_image(update_side_panels=False)
    assert composed is not None and np.all(composed == 200)
    # The frame state itself stays the blank frame for the relink path.
    assert main_window._current_frame is blank


def test_blank_background_remains_without_a_reference_image(main_window):
    _frames(main_window)
    main_window._reference_frame = None
    composed = main_window._compose_display_image(update_side_panels=False)
    assert composed is not None and not np.any(composed)


def test_closed_tab_lets_go_of_the_blank_background(main_window):
    _frames(main_window)

    main_window._release_project_values()

    assert main_window._blank_background is None
    assert main_window._current_frame is None


def test_a_real_frame_stays_the_background_with_a_reference_image(main_window):
    _frames(main_window)
    main_window._current_frame = np.full((12, 16), 90, dtype=np.uint8)
    composed = main_window._compose_display_image(update_side_panels=False)
    assert composed is not None and np.all(composed == 90)


def _values(window):
    combo = window._combo_display_mode
    return {combo.itemData(index) for index in range(combo.count())}


BASE = {"heatmap_raw", "subset_after", "vectors"}
CORRECTED = {"heatmap_corrected", "subset_corrected"}


def _prepare(window):
    window._results = [_result(), _result(), _result()]
    window._results_generation += 1


def test_standard_mode_offers_only_what_is_on(main_window):
    window = main_window
    window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert _values(window) == BASE
    window._chk_correction.setChecked(True)
    assert _values(window) == BASE | CORRECTED
    window._chk_correction.setChecked(False)
    assert _values(window) == BASE


@pytest.mark.parametrize("language,plain,before", [
    ("ja", "ヒートマップ", "ヒートマップ（補正前）"),
    ("en", "Heatmap", "Heatmap (before correction)"),
])
def test_raw_heatmap_is_named_before_correction_only_beside_a_corrected_view(
        toolbar_window, language, plain, before):
    window = toolbar_window
    combo = window._combo_display_mode

    def raw_name():
        return combo.itemText(combo.findData("heatmap_raw"))

    window._chk_correction.setChecked(False)
    assert combo.findData("heatmap_corrected") == -1
    assert raw_name() == plain
    window._chk_correction.setChecked(True)
    assert combo.findData("heatmap_corrected") >= 0
    assert raw_name() == before
    window._chk_correction.setChecked(False)
    assert raw_name() == plain


def test_lab_mode_without_a_result_offers_no_temporal_estimate(main_window):
    window = main_window
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert window._is_research_preview()
    assert "heatmap_temporal_p" not in _values(window)
    window._apply_ui_profile_from_shell(UiProfile.STANDARD)


def test_active_filter_offers_the_filtered_view_but_no_corrected_one(main_window):
    window = main_window
    _prepare(window)
    window._chk_correction.setChecked(False)
    window._chk_tf_median.setChecked(True)
    assert window._temporal_filter_params().has_active_filter()
    # Choosing it calculates the result; a calculated one is not required.
    assert _values(window) == BASE | {"heatmap_filtered"}
    window._tfilter_cache = list(window._results)
    window._tfilter_cache_key = window._tfilter_cache_key_now()
    window._sync_profile_display_modes(refresh_views=False)
    assert _values(window) == BASE | {"heatmap_filtered"}
    window._invalidate_tfilter_cache()
    assert _values(window) == BASE | {"heatmap_filtered"}
    window._chk_tf_median.setChecked(False)
    assert _values(window) == BASE
