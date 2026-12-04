import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QStyleOptionGroupBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.core.temporal_filter import TemporalFilterParameters
from src.gui import theme
from src.gui.app_window import MainWindow, SIDEBAR_CLIP_FREE_WIDTH
from src.gui.help_dialog import HelpDialog
from src.gui.styles import get_app_style
from src.gui.ui_profile import UiProfile
from src.i18n import get_language, set_language


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _fits_one_line(button: QAbstractButton) -> bool:
    """Return True when the button's full label would fit on one line at its width."""
    from src.gui.app_window import _SidebarTextWrapFilter

    full = " ".join(
        str(button.property("sidebarFullText") or button.text()).split()
    )
    return (
        button.fontMetrics().horizontalAdvance(full)
        <= _SidebarTextWrapFilter._available_width(button)
    )


def _with_main_window():
    app = _app()
    w = MainWindow()
    return app, w


def test_sidebar_responsive_helper_preserves_label_height_for_width():
    """Shrinking a wrapped label must not disable its height calculation."""

    app = _app()
    content = QWidget()
    layout = QVBoxLayout(content)
    label = QLabel("A long explanatory sentence that needs several wrapped lines.")
    label.setWordWrap(True)
    layout.addWidget(label)

    assert label.sizePolicy().hasHeightForWidth() is True
    MainWindow._make_sidebar_content_responsive(content)

    assert label.sizePolicy().hasHeightForWidth() is True
    assert label.hasHeightForWidth() is True
    assert label.heightForWidth(80) > label.fontMetrics().lineSpacing()
    content.deleteLater()
    app.processEvents()


def test_group_title_elides_in_rendered_minimum_width_without_horizontal_scroll():
    """An extremely narrow rendered sidebar must not restore an overflowing title."""

    app = _app()
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 0, 0)
    full_title = "A deliberately long sidebar group title"
    group = QGroupBox(full_title)
    layout.addWidget(group)
    scroll = MainWindow._wrap_in_scroll(content)
    scroll.resize(64, 100)
    scroll.show()
    app.processEvents()

    try:
        available_width = max(1, group.width() - 32)
        assert available_width < 48
        assert group.title() != full_title
        assert "\n" not in group.title()
        assert (
            group.fontMetrics().horizontalAdvance(group.title())
            <= available_width
        )
        assert group.toolTip() == full_title
        assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert scroll.horizontalScrollBar().maximum() == 0
        assert scroll.horizontalScrollBar().isVisible() is False
    finally:
        scroll.close()
        scroll.deleteLater()
        app.processEvents()


def test_sidebar_text_keeps_its_wrapping_when_the_scrollbar_appears():
    """The room of a later scrollbar is left from the start, in either direction."""

    app = _app()
    content = QWidget()
    layout = QVBoxLayout(content)
    group = QGroupBox("A deliberately long sidebar group title")
    group_layout = QVBoxLayout(group)
    button = QPushButton("Unbreakablewordthatmustbesplitsomewhere CSV")
    group_layout.addWidget(button)
    layout.addWidget(group)
    layout.addStretch()
    scroll = MainWindow._wrap_in_scroll(content)
    scroll.resize(200, 500)
    scroll.show()

    def settle():
        for _ in range(4):
            app.processEvents()

    def text_state():
        return button.text(), group.title(), button.width()

    try:
        settle()
        bar = scroll.verticalScrollBar()
        assert not bar.isVisible()
        text, title, wide = text_state()
        assert "\n" in text

        scroll.resize(200, 60)
        settle()
        assert bar.isVisible()
        assert button.text() == text
        assert group.title() == title
        assert button.width() == wide - bar.width()

        scroll.resize(200, 500)
        settle()
        assert not bar.isVisible()
        assert text_state() == (text, title, wide)
    finally:
        scroll.close()
        scroll.deleteLater()
        app.processEvents()


def test_manual_wraps_wide_tables_and_commands_without_horizontal_scroll():
    """Check horizontal scrollbar state for both manuals in every interface language."""

    app = _app()
    old_language = get_language()
    try:
        for language in ("ja", "en", "fr"):
            set_language(language)
            dialog = HelpDialog(initial_tab="detailed")
            dialog.resize(880, 700)
            dialog.show()
            app.processEvents()
            try:
                browsers = dialog.findChildren(QTextBrowser)
                assert len(browsers) == 2
                assert [
                    browser.horizontalScrollBar().maximum()
                    for browser in browsers
                ] == [0, 0]
                assert all(
                    browser.horizontalScrollBarPolicy()
                    == Qt.ScrollBarAlwaysOff
                    for browser in browsers
                )
                assert all(
                    browser.horizontalScrollBar().isVisible() is False
                    for browser in browsers
                )
            finally:
                dialog.close()
                dialog.deleteLater()
                app.processEvents()
    finally:
        set_language(old_language)


def test_checkbox_dependent_inputs_are_hidden_until_enabled():
    app, w = _with_main_window()
    try:
        assert w._spin_disp_reg_wavelength.isHidden() is True
        w._chk_disp_reg.setChecked(True)
        assert w._spin_disp_reg_wavelength.isHidden() is False
        assert w._spin_disp_reg_lambda.isHidden() is True
        w._chk_disp_reg.setChecked(False)
        assert w._spin_disp_reg_wavelength.isHidden() is True

        assert w._spin_corr_threshold.isHidden() is True
        assert w._combo_corr_degree.isHidden() is True
        assert w._correction_info.isHidden() is True
        assert w._combo_corr_degree.maximumWidth() <= 170
        assert w._combo_corr_mode.maximumWidth() <= 170
        w._chk_correction.setChecked(True)
        assert w._spin_corr_threshold.isHidden() is False
        assert w._combo_corr_degree.isHidden() is False
        assert w._correction_info.isHidden() is False

        # Incompressibility is intentionally available only in Lab Mode.
        w._ui_profile_actions[UiProfile.RESEARCH].trigger()
        assert w._combo_incomp_formula.isHidden() is True
        w._chk_incompressibility.setChecked(True)
        assert w._combo_incomp_formula.isHidden() is False

        assert w._combo_ref_source.isHidden() is True
        assert w._spin_ref_start.isHidden() is True
        w._chk_ref_avg.setChecked(True)
        assert w._combo_ref_source.isHidden() is False
        assert w._spin_ref_start.isHidden() is False
        assert w._btn_ref_source.isHidden() is True
        w._combo_ref_source.setCurrentIndex(w._combo_ref_source.findData("file"))
        assert w._btn_ref_source.isHidden() is False

        assert w._spin_roi_x.isHidden() is True
        assert w._btn_roi_pick.isHidden() is True
        w._chk_roi.setChecked(True)
        assert w._spin_roi_x.isHidden() is False
        assert w._btn_roi_pick.isHidden() is False

        assert w._spin_tf_median_w.isHidden() is True
        assert w._chk_tf_apply_output.isHidden() is True
        assert w._btn_tfilter_apply.isHidden() is True
        assert w._lbl_tfilter_status.isHidden() is True
        w._chk_tf_median.setChecked(True)
        assert w._spin_tf_median_w.isHidden() is False
        assert w._chk_tf_apply_output.isHidden() is False
        assert w._btn_tfilter_apply.isHidden() is False
        assert w._lbl_tfilter_status.isHidden() is False
        w._chk_tf_median.setChecked(False)
        assert w._chk_tf_apply_output.isHidden() is True
        assert w._btn_tfilter_apply.isHidden() is True
        assert w._lbl_tfilter_status.isHidden() is True

        temporal = w._temporal_integration_panel
        assert temporal._details_widget.isHidden() is True
        temporal._enabled_checkbox.setChecked(True)
        assert temporal._details_widget.isHidden() is False
        temporal._enabled_checkbox.setChecked(False)
        assert temporal._details_widget.isHidden() is True
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


def test_optimization_form_keeps_only_the_subset_range_row():
    app, w = _with_main_window()
    try:
        assert w._popt_form.rowWrapPolicy() == QFormLayout.WrapAllRows
        assert w._popt_form.rowCount() == 1
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


def test_temporal_filter_uses_one_compact_column_without_lower_panel():
    app, w = _with_main_window()
    try:
        grid = w._tfilter_filter_grid
        items = w._tfilter_filter_items

        def pos(index: int) -> tuple[int, int]:
            row, col, _row_span, _col_span = grid.getItemPosition(grid.indexOf(items[index]))
            return row, col

        assert [pos(index) for index in range(len(items))] == [
            (index, 0) for index in range(len(items))
        ]
        assert not hasattr(w, "_act_bottom_right")
        assert not hasattr(w, "_right_splitter")
        assert not hasattr(w, "_bottom_tabs")

        dic_scroll = w._tabs_panel.widget(2)
        opt_scroll = w._tabs_panel.widget(3)
        assert isinstance(dic_scroll, QScrollArea)
        assert isinstance(opt_scroll, QScrollArea)
        assert dic_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert opt_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff

        w.resize(820, 620)
        w.show()
        w._ui_profile_actions[UiProfile.RESEARCH].trigger()
        w._progressive_subset_panel.enabled_checkbox.setChecked(True)
        w._tabs_panel.setCurrentIndex(2)
        app.processEvents()
        assert dic_scroll.horizontalScrollBar().maximum() == 0
        w._tabs_panel.setCurrentIndex(3)
        app.processEvents()
        assert opt_scroll.horizontalScrollBar().maximum() == 0
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


def test_sidebar_fits_at_240_and_can_shrink_further(monkeypatch):
    """Check sidebar text bounds at 240 px and splitter resizing at selected widths."""

    app = _app()
    old_language = get_language()
    old_theme = theme.current_theme().id
    old_style = app.styleSheet()
    monkeypatch.setattr(MainWindow, "_restore_layout_prefs", lambda self: None)
    monkeypatch.setattr(MainWindow, "_save_layout_prefs", lambda self: None)

    def painted_text_size(
        button: QAbstractButton,
    ) -> tuple[int, int, int, int]:
        if isinstance(button, QPushButton):
            element = QStyle.SE_PushButtonContents
        elif isinstance(button, QCheckBox):
            element = QStyle.SE_CheckBoxContents
        else:
            return 0, 0, 0, 0
        option = QStyleOptionButton()
        button.initStyleOption(option)
        content_rect = button.style().subElementRect(element, option, button)
        lines = button.text().splitlines() or [""]
        required_width = max(
            (button.fontMetrics().horizontalAdvance(line) for line in lines),
            default=0,
        )
        required_height = button.fontMetrics().lineSpacing() * len(lines)
        return (
            required_width,
            required_height,
            content_rect.width(),
            content_rect.height(),
        )

    def collect_clipping(w: MainWindow) -> list[str]:
        problems: list[str] = []
        for page_index in range(w._tabs_panel.count()):
            w._tabs_panel.setCurrentIndex(page_index)
            app.processEvents()
            scroll = w._tabs_panel.widget(page_index)
            assert isinstance(scroll, QScrollArea)
            assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
            assert scroll.horizontalScrollBar().maximum() == 0

            content = scroll.widget()
            assert content is not None
            for form in content.findChildren(QFormLayout):
                for row in range(form.rowCount()):
                    label_item = form.itemAt(row, QFormLayout.LabelRole)
                    label = (
                        label_item.widget() if label_item is not None else None
                    )
                    if (
                        isinstance(label, QLabel)
                        and label.isVisibleTo(content)
                        and label.text().strip()
                        and label.contentsRect().width() <= 0
                    ):
                        problems.append(
                            f"form-label[{page_index}] {label.text()!r}: "
                            "paintable width is zero"
                        )
            for button in content.findChildren(QAbstractButton):
                if not button.isVisibleTo(content):
                    continue
                req_w, req_h, avail_w, avail_h = painted_text_size(button)
                has_vertical_clip = (
                    len(button.text().splitlines()) > 1
                    and req_h > avail_h + 6
                )
                if req_w > avail_w + 1 or has_vertical_clip:
                    problems.append(
                        f"button[{page_index}] {button.text()!r}: "
                        f"text {req_w}x{req_h} > content {avail_w}x{avail_h}"
                    )
            problems.extend(
                f"title[{page_index}] {group.title()!r}: {group.width()} < "
                f"{max(group.fontMetrics().horizontalAdvance(line) for line in (group.title().splitlines() or [''])) + 32}"
                for group in content.findChildren(QGroupBox)
                if group.isVisibleTo(content)
                and group.width()
                < max(
                    group.fontMetrics().horizontalAdvance(line)
                    for line in (group.title().splitlines() or [""])
                ) + 32
            )
            for group in content.findChildren(QGroupBox):
                if not group.isVisibleTo(content):
                    continue
                full_title = str(group.property("sidebarFullTitle") or "")
                if "\n" in group.title():
                    problems.append(
                        f"multiline-title[{page_index}] {group.title()!r}"
                    )
                if group.title():
                    option = QStyleOptionGroupBox()
                    group.initStyleOption(option)
                    title_rect = group.style().subControlRect(
                        QStyle.CC_GroupBox,
                        option,
                        QStyle.SC_GroupBoxLabel,
                        group,
                    )
                    if title_rect.height() < group.fontMetrics().height():
                        problems.append(
                            f"title-height[{page_index}] {group.title()!r}: "
                            f"{title_rect.height()} < "
                            f"{group.fontMetrics().height()}"
                        )
                if group.title() != full_title and group.toolTip() != full_title:
                    problems.append(
                        f"elided-title-tooltip[{page_index}] {group.title()!r}"
                    )
        return problems

    try:
        for language in ("ja", "en", "fr"):
            set_language(language)
            theme.set_theme("dark_blue")
            app.setStyleSheet(get_app_style())
            w = MainWindow()
            try:
                w.resize(1400, 900)
                w.show()
                # Check text bounds at the 240 px sidebar target.
                w._apply_layout_preferences_from_shell(
                    {"main_split": [SIDEBAR_CLIP_FREE_WIDTH, 1160]}
                )
                app.processEvents()
                assert abs(
                    w._main_splitter.sizes()[0] - SIDEBAR_CLIP_FREE_WIDTH
                ) <= 1
                clipping = collect_clipping(w)

                w._ui_profile_actions[UiProfile.RESEARCH].trigger()
                w._progressive_subset_panel.enabled_checkbox.setChecked(True)
                w._temporal_integration_panel._enabled_checkbox.setChecked(True)
                clipping.extend(collect_clipping(w))

                # Widening restores the original one-line labels.
                w._main_splitter.setSizes([600, 800])
                app.processEvents()
                wrapped_at_wide_width: list[str] = []
                for page_index in range(w._tabs_panel.count()):
                    w._tabs_panel.setCurrentIndex(page_index)
                    app.processEvents()
                    content = w._tabs_panel.widget(page_index).widget()
                    wrapped_at_wide_width.extend(
                        button.text()
                        for button in content.findChildren(QAbstractButton)
                        if button.isVisibleTo(content) and "\n" in button.text()
                        # French labels can be longer than one line even here
                        # with the wide fallback font of offscreen tests; only
                        # a wrap left over from the narrow width is a failure.
                        and (language != "fr" or _fits_one_line(button))
                    )
                    wrapped_at_wide_width.extend(
                        group.title()
                        for group in content.findChildren(QGroupBox)
                        if group.isVisibleTo(content) and "\n" in group.title()
                    )
                assert wrapped_at_wide_width == []

                # Check a 160 px width without asserting text bounds at that width.
                w._main_splitter.setSizes([160, 1240])
                app.processEvents()
                assert abs(w._main_splitter.sizes()[0] - 160) <= 1
                for page_index in range(w._tabs_panel.count()):
                    w._tabs_panel.setCurrentIndex(page_index)
                    app.processEvents()
                    narrow_scroll = w._tabs_panel.widget(page_index)
                    assert isinstance(narrow_scroll, QScrollArea)
                    assert (
                        narrow_scroll.horizontalScrollBarPolicy()
                        == Qt.ScrollBarAlwaysOff
                    )
                    assert narrow_scroll.horizontalScrollBar().maximum() == 0

                # The intentional full-collapse gesture remains available.
                w._main_splitter.setSizes([0, 1400])
                app.processEvents()
                assert w._main_splitter.sizes()[0] == 0
                w._main_splitter.setSizes(
                    [SIDEBAR_CLIP_FREE_WIDTH, 1160]
                )
                app.processEvents()
                assert abs(
                    w._main_splitter.sizes()[0] - SIDEBAR_CLIP_FREE_WIDTH
                ) <= 1
                clipping.extend(collect_clipping(w))
                assert sorted(set(clipping)) == []
            finally:
                w.close()
                w.deleteLater()
                app.processEvents()
    finally:
        set_language(old_language)
        theme.set_theme(old_theme)
        app.setStyleSheet(old_style)


def test_sidebar_uses_plain_section_names_and_analysis_tab(monkeypatch):
    """Check Japanese section titles and the absence of numbered prefixes."""

    app = _app()
    old_language = get_language()
    monkeypatch.setattr(MainWindow, "_restore_layout_prefs", lambda self: None)
    monkeypatch.setattr(MainWindow, "_save_layout_prefs", lambda self: None)
    try:
        set_language("ja")
        w = MainWindow()
        try:
            assert w._tabs_panel.tabText(2) == "解析設定"
            titles = {
                group.title()
                for page_index in range(w._tabs_panel.count())
                for group in w._tabs_panel.widget(page_index).findChildren(QGroupBox)
            }
            assert {
                "入力データ",
                "範囲・スケール",
                "参照フレーム",
                "解析範囲（ROI）",
                "DIC パラメータ",
                "サブピクセル補間",
                "後処理 / 補正",
                "最適化",
                "実行",
                "出力 / 保存",
                "ヘルプ",
            } <= titles
            retired_prefixes = (
                "1. ", "2. ", "2-bis. ", "3. ", "4. ",
                "4b. ", "4b'. ", "4c. ", "4d. ", "4e. ",
                "5. ", "6. ", "7. ", "8. ",
            )
            assert not [
                title for title in titles if title.startswith(retired_prefixes)
            ]
            batch_titles = {
                group.title()
                for group in w._batch_panel.findChildren(QGroupBox)
            }
            assert {
                "解析設定", "入力・保存先", "解析対象", "実行",
            } <= batch_titles
            assert not [
                title for title in batch_titles
                if title.startswith(retired_prefixes)
            ]
            assert w._popt_uniform_n.toolTip().count("\n") >= 3
        finally:
            w.close()
            w.deleteLater()
            app.processEvents()
    finally:
        set_language(old_language)


def test_optimizer_sidebar_shows_subset_choices_and_hides_detail_controls():
    app, w = _with_main_window()
    try:
        assert w._popt_subset_min.isHidden() is False
        assert w._popt_subset_max.isHidden() is False
        for internal in (
            w._popt_subset_step,
            w._popt_uniform_n,
        ):
            assert internal.isHidden() is True
        assert w._popt_btn_run.isHidden() is False
        assert w._btn_optimizer_graph.isHidden() is False
        visible_label_text = {
            label.text()
            for label in w._tabs_panel.widget(3).findChildren(QLabel)
            if not label.isHidden()
        }
        for retired_sidebar_explanation in (
            "サブセットの候補を実画像で比較",
            "比較が終わると、推奨値と別候補",
            "真値が既知の生成画像で",
        ):
            assert not any(
                retired_sidebar_explanation in text
                for text in visible_label_text
            )
        assert "サブセットの候補を実画像で比較" in w._popt_btn_run.toolTip()
        assert "比較が終わると" in w._btn_optimizer_graph.toolTip()
        assert "真値が既知の生成画像" in w._stage3_group.toolTip()
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


def test_graph_filter_preview_updates_controls_without_requesting_apply_all(
    monkeypatch,
):
    app, w = _with_main_window()
    try:
        full_apply_calls = []
        monkeypatch.setattr(
            w,
            "_on_tfilter_apply_clicked",
            lambda: full_apply_calls.append("applied"),
        )
        params = TemporalFilterParameters(
            enabled=True,
            median_on=True,
            median_window=9,
            moving_avg_on=True,
            moving_avg_window=7,
        )

        w._on_subset_filter_preview_changed(params)
        assert w._chk_tf_median.isChecked() is True
        assert w._spin_tf_median_w.value() == 9
        assert w._chk_tf_ma.isChecked() is True
        assert w._spin_tf_ma_w.value() == 7
        assert full_apply_calls == []

        w._on_subset_filter_apply_all_requested(params)
        assert full_apply_calls == ["applied"]
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()
