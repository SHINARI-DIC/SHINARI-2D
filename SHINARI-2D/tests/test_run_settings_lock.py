"""While a run holds the settings, the user can still read every one of them.

An optimizer run used to disable whole tabs, so nothing but the Optimization tab
could even be looked at. Now only the content of each page is disabled: the tabs
and the scroll bars keep working, the values stay readable, and nothing changes.
Runs are driven through the window's own handlers with stand-in workers, because
the lock lives entirely in those handlers.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSlider, QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
    QDoubleSpinBox, QFileDialog, QLineEdit, QMessageBox, QPushButton, QSpinBox, QStyle,
    QStyleOptionButton, QToolButton, QWidget,
)

from src import i18n
from src.gui import theme
from src.gui.app_window import OPTIMIZER_FAMILY_WORKER_SLOTS, SIDEBAR_TAB_OPTIMIZATION
from src.gui.styles import get_app_style
from src.gui.ui_profile import UiProfile
from src.i18n import tr
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import GaussianBlurStep

RUNS = ("subset", "spatial")
LOCKS = (*RUNS, "analysis")
ENDINGS = ("completed", "stopped", "failed")
STOP_BUTTON = {
    "subset": "_popt_btn_run",
    "spatial": "_stage3_btn_start",
}
GENERATION = 7
OPTIMIZER_NOTICE = "最適化中は設定を変更できません。停止は［最適化］タブです。"
ANALYSIS_NOTICE = "解析中は解析条件を変更できません"


def _pump(seconds: float = 0.05) -> None:
    app = QApplication.instance()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.002)


def _wait_for(condition, limit: float = 60.0) -> None:
    start = time.perf_counter()
    while time.perf_counter() - start < limit:
        _pump()
        if condition():
            return
    raise AssertionError("the window did not reach the expected state")


def _worker():
    return SimpleNamespace(deleteLater=lambda: None)


def _begin(window, run: str, generation: int = GENERATION):
    """Occupy the run's worker slot and enter its running state."""
    worker = _worker()
    if run == "subset":
        window._popt_worker = worker
        window._popt_active_generation = generation
        window._optimizer_run_scope_dirty = False
        window._set_popt_running_ui(True)
    else:
        window._stage3_worker = worker
        window._stage3_active_generation = generation
        window._stage3_scope_dirty = False
        window._set_stage3_running_ui(True)
    return worker


def _finished(window, run: str, worker, generation: int = GENERATION) -> None:
    handler = {
        "subset": window._on_popt_finished,
        "spatial": window._on_stage3_finished,
    }[run]
    handler(worker, generation)


def _end(window, run: str, worker, ending: str) -> None:
    """Deliver what the worker would emit for this ending, then ``finished``."""
    if run == "subset":
        window._popt_cancel_requested = ending == "stopped"
        if ending == "failed":
            window._on_popt_error("synthetic failure", worker, GENERATION)
    else:
        if ending == "stopped":
            window._on_stage3_cancelled(worker, GENERATION)
        elif ending == "failed":
            window._on_stage3_error("synthetic failure", worker, GENERATION)
    _finished(window, run, worker)


def _hold(window, lock: str):
    """Lock the settings as this kind of run does; return how to release them."""
    if lock == "analysis":
        window._set_param_widgets_enabled(False)
        return lambda: window._set_param_widgets_enabled(True)
    worker = _begin(window, lock)
    return lambda: _finished(window, lock, worker)


def _controls(window):
    return {
        name: value for name, value in vars(window).items()
        if isinstance(value, (QAbstractButton, QComboBox, QAbstractSpinBox, QAbstractSlider,
                              QLineEdit))
    }


def _state(window):
    """Every control's own state and what the user actually gets."""
    return {name: (not widget.testAttribute(Qt.WA_ForceDisabled), widget.isEnabled())
            for name, widget in _controls(window).items()}


def _clear_runs(window) -> None:
    """Empty the worker slots so a failed test cannot stall the window's close."""
    for slot in OPTIMIZER_FAMILY_WORKER_SLOTS:
        setattr(window, slot, None)


@pytest.fixture
def plain_window(main_window):
    yield main_window
    _clear_runs(main_window)


@pytest.fixture
def loaded(plain_window, tmp_path, monkeypatch):
    for name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    noise = np.random.default_rng(5).normal(128.0, 40.0, (120, 160)).astype(np.float32)
    base = cv2.GaussianBlur(noise, (0, 0), 1.3)
    for index in range(4):
        cv2.imwrite(str(tmp_path / f"f{index:03d}.png"),
                    np.clip(np.roll(base, index, axis=1), 0, 255).astype(np.uint8))
    window = plain_window
    window._load_media_path(tmp_path)
    _wait_for(lambda: window._loader is not None and not window._is_busy())
    return window


@pytest.fixture(params=["ja", "en"])
def window_in_language(request, app):
    from src.gui.app_window import MainWindow

    previous = i18n.get_language()
    i18n.set_language(request.param)
    window = MainWindow()
    try:
        yield window
    finally:
        _clear_runs(window)
        window._shell_force_close = True
        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(QMessageBox, "information", lambda *_a, **_k: None)
            assert window.close(), "main window rejected teardown"
        app.processEvents()
        i18n.set_language(previous)


def _page_holding(window, widget) -> int:
    tabs = window._tabs_panel
    return next(index for index in range(tabs.count())
                if tabs.widget(index).isAncestorOf(widget))


@pytest.mark.parametrize("run", RUNS)
def test_every_tab_opens_by_click_during_a_run(loaded, run):
    window = loaded
    window.resize(1400, 900)
    window.show()
    window._main_splitter.setSizes([700, 700])
    _pump(0.1)
    worker = _begin(window, run)
    tabs = window._tabs_panel
    bar = tabs.tabBar()
    for index in (*range(tabs.count()), 1):
        assert bar.isTabEnabled(index)
        assert bar.rect().contains(bar.tabRect(index).center())
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(index).center())
        _pump()
        assert tabs.currentIndex() == index
    _finished(window, run, worker)


@pytest.mark.parametrize("run", RUNS)
def test_settings_stay_visible_but_do_not_change_during_a_run(loaded, run):
    window = loaded
    window.show()
    _pump(0.1)
    spins = (window._spin_frame_end, window._spin_subset)
    values = [spin.value() for spin in spins]
    method = window._combo_method.currentIndex()
    pressed = []
    window._btn_run.clicked.connect(lambda: pressed.append("run"))
    window._btn_load_video.clicked.connect(lambda: pressed.append("load"))
    worker = _begin(window, run)

    for control in (*spins, window._combo_method, window._btn_run, window._btn_load_video):
        assert not control.isEnabled()
    for spin in spins:
        window._tabs_panel.setCurrentIndex(_page_holding(window, spin))
        _pump()
        assert spin.isVisible()
        QTest.keyClick(spin, Qt.Key_Up)
        spin.lineEdit().selectAll()
        QTest.keyClicks(spin.lineEdit(), "3")
    QTest.keyClick(window._combo_method, Qt.Key_Down)
    for button in (window._btn_run, window._btn_load_video):
        window._tabs_panel.setCurrentIndex(_page_holding(window, button))
        _pump()
        QTest.mouseClick(button, Qt.LeftButton)
    _pump()

    assert [spin.value() for spin in spins] == values
    assert window._combo_method.currentIndex() == method
    assert pressed == []
    _finished(window, run, worker)


@pytest.mark.parametrize("run", RUNS)
def test_stop_and_help_stay_usable_during_a_run(loaded, run):
    window = loaded
    worker = _begin(window, run)
    assert getattr(window, STOP_BUTTON[run]).isEnabled()
    assert window._btn_help_simple.isEnabled()
    assert window._btn_help_detailed.isEnabled()
    assert window._feedback_widget.can_interact()
    _finished(window, run, worker)


@pytest.mark.parametrize("attribute", ["_spin_subset", "_combo_method", "_chk_update_ref"])
@pytest.mark.parametrize("locked", [True, False], ids=["locked", "unlocked"])
def test_the_page_scrolls_with_the_wheel_over_a_control(plain_window, attribute, locked):
    window = plain_window
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window.resize(820, 620)
    window.show()
    window.activateWindow()
    control = getattr(window, attribute)
    index = _page_holding(window, control)
    window._tabs_panel.setCurrentIndex(index)
    page = window._tabs_panel.widget(index)
    _pump(0.1)
    worker = _begin(window, "subset") if locked else None
    _pump(0.1)
    page.verticalScrollBar().setValue(0)
    _pump()
    assert page.verticalScrollBar().maximum() > 0
    page.ensureWidgetVisible(control, 0, 40)
    _pump()
    start = page.verticalScrollBar().value()
    value = control.value() if isinstance(control, QAbstractSpinBox) else (
        control.currentIndex() if isinstance(control, QComboBox) else control.isChecked())

    centre = control.mapTo(window, control.rect().center())
    QTest.wheelEvent(window.windowHandle(), QPointF(centre), QPoint(0, -120))
    _pump()

    assert page.verticalScrollBar().value() > start
    after = control.value() if isinstance(control, QAbstractSpinBox) else (
        control.currentIndex() if isinstance(control, QComboBox) else control.isChecked())
    assert after == value
    if worker is not None:
        _finished(window, "subset", worker)


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("run", RUNS)
def test_each_ending_returns_every_control(loaded, run, ending):
    window = loaded
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._refresh_stage3_controls()
    assert window._spin_ref_start.testAttribute(Qt.WA_ForceDisabled)  # stays off afterwards
    before = _state(window)

    worker = _begin(window, run)
    assert not window._spin_frame_start.isEnabled()
    _end(window, run, worker, ending)

    assert _state(window) == before
    assert window._lbl_run_lock.isHidden()


@pytest.mark.parametrize("run", RUNS)
def test_a_stale_finish_does_not_unlock_a_newer_run(loaded, run):
    window = loaded
    worker = _begin(window, run, generation=GENERATION + 1)

    _finished(window, run, _worker(), GENERATION)

    assert not window._spin_frame_start.isEnabled()
    assert not window._lbl_run_lock.isHidden()
    _finished(window, run, worker, GENERATION + 1)
    assert window._spin_frame_start.isEnabled()


def test_analysis_notice_follows_the_analysis_lock(plain_window):
    window = plain_window
    window._set_param_widgets_enabled(False)
    assert window._lbl_run_lock.text() == tr(ANALYSIS_NOTICE)
    assert not window._lbl_run_lock.isHidden()
    window._set_param_widgets_enabled(True)
    assert window._lbl_run_lock.isHidden()


def _live_on_the_optimization_tab(window):
    page = window._tabs_panel.widget(SIDEBAR_TAB_OPTIMIZATION).widget()
    return [control for control in page.findChildren(QWidget)
            if isinstance(control, (QAbstractButton, QComboBox, QAbstractSpinBox, QAbstractSlider,
                                    QLineEdit))
            and control.isEnabled() and control.isVisibleTo(page)]


@pytest.mark.parametrize("run", RUNS)
def test_only_the_stop_button_works_on_the_optimization_tab(loaded, run):
    window = loaded
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._refresh_stage3_controls()
    worker = _begin(window, run)

    assert _live_on_the_optimization_tab(window) == [getattr(window, STOP_BUTTON[run])]
    _finished(window, run, worker)


@pytest.mark.parametrize("lock", LOCKS)
def test_pressing_the_current_analysis_mode_again_opens_nothing_during_a_lock(loaded, lock):
    window = loaded
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._refresh_stage3_controls()
    window._analysis_in_progress = lock == "analysis"  # The reference choices go by this.
    release = _hold(window, lock)
    before = _state(window)

    window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    _pump()

    assert _state(window) == before
    window._analysis_in_progress = False
    release()
    assert window._popt_subset_min.isEnabled()


def _roi(window):
    return window._chk_roi.isChecked(), tuple(spin.value() for spin in window._roi_spin_boxes())


def _assert_run_still_valid(window, lock: str) -> None:
    """An ROI change marks the running comparison, and its result is then dropped."""
    if lock == "subset":
        assert not window._optimizer_run_scope_dirty
    elif lock == "spatial":
        assert not window._stage3_scope_dirty


@pytest.mark.parametrize("lock", LOCKS)
def test_a_lock_ends_the_roi_selection_so_a_drag_changes_nothing(loaded, lock):
    window = loaded
    window.show()
    _pump(0.1)
    view = window._viewport
    window._start_roi_pick()
    assert view.is_roi_select_mode()
    roi = _roi(window)

    release = _hold(window, lock)

    assert not view.is_roi_select_mode()
    surface = view.viewport()
    QTest.mousePress(surface, Qt.LeftButton, pos=QPoint(20, 20))
    QTest.mouseRelease(surface, Qt.LeftButton, pos=QPoint(120, 90))
    _pump()
    assert _roi(window) == roi
    _assert_run_still_valid(window, lock)
    release()
    assert not view.is_roi_select_mode()
    assert _roi(window) == roi


@pytest.mark.parametrize("lock", LOCKS)
def test_a_drag_under_way_when_a_lock_starts_changes_nothing(loaded, lock):
    window = loaded
    window.show()
    _pump(0.1)
    view = window._viewport
    window._start_roi_pick()
    roi = _roi(window)
    surface = view.viewport()
    QTest.mousePress(surface, Qt.LeftButton, pos=QPoint(20, 20))

    release = _hold(window, lock)
    QTest.mouseRelease(surface, Qt.LeftButton, pos=QPoint(120, 90))
    _pump()

    assert _roi(window) == roi
    _assert_run_still_valid(window, lock)
    release()


def test_a_lock_leaves_the_viewport_alone_outside_roi_selection(loaded):
    window = loaded
    view = window._viewport
    drag_mode = view.dragMode()
    view.setCursor(Qt.PointingHandCursor)

    release = _hold(window, "analysis")

    assert view.dragMode() == drag_mode
    assert view.cursor().shape() == Qt.PointingHandCursor
    release()
    view.unsetCursor()


def _add_every_step(panel) -> None:
    steps = panel._pipeline_panel
    for index in range(steps._add_combo.count()):
        steps._add_combo.setCurrentIndex(index)
        steps._add_btn.click()


def _step_list_state(panel):
    steps = panel._pipeline_panel
    return (panel._chk_enabled.isEnabled(), panel._btn_preset_load.isEnabled(),
            panel._btn_builtin.isEnabled(), steps._add_combo.isEnabled(),
            steps._add_btn.isEnabled(), steps._editors[0].isEnabled())


@pytest.mark.parametrize("size", [(820, 620), (1320, 880)], ids=["small", "large"])
@pytest.mark.parametrize("lock", LOCKS)
def test_the_step_list_scrolls_to_its_last_step_and_changes_nothing(plain_window, lock, size):
    window = plain_window
    panel = window._imaging_panel
    steps = panel._pipeline_panel
    _add_every_step(panel)
    window.resize(*size)
    window.show()
    window.activateWindow()
    window._tabs_panel.setCurrentIndex(0)
    _pump(0.1)
    release = _hold(window, lock)
    _pump(0.1)
    assert not any(_step_list_state(panel))
    pipeline = panel.pipeline_json()
    enabled = panel.stage_enabled()
    bar = steps._scroll.verticalScrollBar()
    bar.setValue(0)
    assert bar.isEnabled()
    assert bar.maximum() > 0

    centre = steps._editors[0].mapTo(window, steps._editors[0].rect().center())
    QTest.wheelEvent(window.windowHandle(), QPointF(centre), QPoint(0, -120))
    _pump()
    assert bar.value() > 0

    start = bar.value()
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(bar.width() // 2, bar.height() - 4))
    _pump()
    assert bar.value() > start

    bar.setValue(bar.maximum())
    _pump()
    last = steps._editors[-1]
    assert not last.visibleRegion().isEmpty()
    QTest.mouseClick(last.enabled_box, Qt.LeftButton)
    QTest.mouseClick(last.remove_button, Qt.LeftButton)
    QTest.mouseClick(steps._add_btn, Qt.LeftButton)
    QTest.mouseClick(panel._chk_enabled, Qt.LeftButton)
    _pump()
    assert panel.pipeline_json() == pipeline
    assert panel.stage_enabled() == enabled
    assert len(steps._editors) == steps._add_combo.count()

    release()
    assert all(_step_list_state(panel))


def test_a_locked_step_does_not_offer_its_remove_button(plain_window):
    window = plain_window
    _add_every_step(window._imaging_panel)
    window._tabs_panel.setCurrentIndex(0)
    window.show()
    _pump(0.1)
    button = window._imaging_panel._pipeline_panel._editors[0].remove_button
    assert _background_colour(button) == _rgb(theme.c("status_error"))

    window._set_param_widgets_enabled(False)
    _pump()
    assert _background_colour(button) == _rgb(theme.c("bg_pressed"))

    window._set_param_widgets_enabled(True)
    _pump()
    assert _background_colour(button) == _rgb(theme.c("status_error"))


def test_the_image_processing_tab_waits_for_both_reasons_to_end(loaded):
    window = loaded
    panel = window._imaging_panel
    _add_every_step(panel)
    worker = _begin(window, "subset")
    window._set_param_widgets_enabled(False)
    assert not any(_step_list_state(panel))

    window._set_param_widgets_enabled(True)
    assert not any(_step_list_state(panel))

    window._set_param_widgets_enabled(False)
    _finished(window, "subset", worker)
    assert not any(_step_list_state(panel))

    window._set_param_widgets_enabled(True)
    assert all(_step_list_state(panel))


@pytest.fixture
def editor(plain_window):
    """The real image-processing window, opened from the panel with every step in it."""
    panel = plain_window._imaging_panel
    panel.launch_aip_window()
    _add_every_step(panel)
    yield panel._aip_window
    if panel._aip_window is not None:
        panel.set_settings_locked(False)
        assert panel._aip_window.close()


def _pipeline_with_one_blur() -> str:
    return ProcessingPipeline(steps=[GaussianBlurStep()]).to_json()


@pytest.mark.parametrize("lock", LOCKS)
def test_the_open_editor_can_be_read_but_not_edited(plain_window, editor, lock):
    window = plain_window
    steps = editor.pipeline_panel
    release = _hold(window, lock)
    _pump()

    for control in (steps._add_btn, steps._add_combo, steps._editors[0],
                    editor._btn_builtin):
        assert not control.isEnabled()
    assert not editor._act_load_preset.isEnabled()
    assert steps._scroll.verticalScrollBar().isEnabled()
    assert editor.preview.isEnabled()
    assert editor._pipeline_lock_notice.isVisible()
    editor.statusBar().showMessage("a temporary message")
    assert editor._pipeline_lock_notice.isVisible()

    release()
    for control in (steps._add_btn, steps._add_combo, steps._editors[0],
                    editor._btn_builtin):
        assert control.isEnabled()
    assert editor._act_load_preset.isEnabled()
    assert not editor._pipeline_lock_notice.isVisible()


@pytest.mark.parametrize("lock", LOCKS)
def test_a_change_that_reaches_the_panel_during_a_lock_is_undone(
        plain_window, editor, lock, tmp_path):
    # The preset dialog can already be open when the run starts.
    window = plain_window
    panel = window._imaging_panel
    preset = tmp_path / "preset.json"
    preset.write_text(_pipeline_with_one_blur(), encoding="utf-8")
    release = _hold(window, lock)
    pipeline = panel.pipeline_json()

    editor._load_preset_file(preset)

    assert panel.pipeline_json() == pipeline
    assert editor.pipeline_panel.pipeline.to_json() == pipeline
    release()
    assert panel.pipeline_json() == pipeline


def test_the_panel_follows_the_editor_again_after_a_lock(plain_window, editor, tmp_path):
    window = plain_window
    panel = window._imaging_panel
    preset = tmp_path / "preset.json"
    preset.write_text(_pipeline_with_one_blur(), encoding="utf-8")
    _hold(window, "analysis")()

    editor._load_preset_file(preset)

    assert panel.pipeline_json() == _pipeline_with_one_blur()


@pytest.mark.parametrize("lock", LOCKS)
def test_closing_the_editor_during_a_lock_keeps_the_settings(plain_window, editor, lock):
    window = plain_window
    panel = window._imaging_panel
    release = _hold(window, lock)
    pipeline = panel.pipeline_json()
    editor.pipeline_panel.blockSignals(True)
    editor.pipeline_panel.set_pipeline(ProcessingPipeline.from_json(_pipeline_with_one_blur()))
    editor.pipeline_panel.blockSignals(False)

    assert editor.close()

    assert panel._aip_window is None
    assert panel.pipeline_json() == pipeline
    release()
    assert panel.pipeline_json() == pipeline


def test_a_region_selection_under_way_is_dropped_by_a_lock(plain_window, editor):
    window = plain_window
    panel = window._imaging_panel
    target = editor.pipeline_panel.find_bc_editor()
    pipeline = panel.pipeline_json()
    editor._roi_target_editor = target
    editor.preview.set_after_roi_mode(True)
    release = _hold(window, "analysis")

    editor._on_after_roi_selected(1, 2, 30, 40)

    assert panel.pipeline_json() == pipeline
    assert target.step.roi_width != 30
    release()


def _show_panel_buttons(window) -> None:
    panel = window._imaging_panel
    window._tabs_panel.setCurrentIndex(_page_holding(window, panel._btn_launch))
    window.show()
    _pump(0.1)


@pytest.mark.parametrize("lock", LOCKS)
def test_the_editor_opens_during_a_lock_with_its_editing_held(loaded, lock):
    window = loaded
    panel = window._imaging_panel
    _show_panel_buttons(window)
    pipeline = panel.pipeline_json()
    release = _hold(window, lock)

    QTest.mouseClick(panel._btn_launch, Qt.LeftButton)
    _pump()

    editor = panel._aip_window
    assert editor is not None and editor.isVisible()
    assert not editor.pipeline_panel._add_btn.isEnabled()
    assert not editor._act_load_preset.isEnabled()
    assert not editor._btn_builtin.isEnabled()
    assert editor._pipeline_lock_notice.isVisible()
    assert panel.pipeline_json() == pipeline
    release()
    assert editor.pipeline_panel._add_btn.isEnabled()
    assert not editor._pipeline_lock_notice.isVisible()
    assert editor.close()


@pytest.mark.parametrize("lock", LOCKS)
def test_a_minimized_editor_comes_back_during_a_lock(plain_window, editor, lock):
    window = plain_window
    panel = window._imaging_panel
    _show_panel_buttons(window)
    editor.showMinimized()
    _pump()
    assert editor.isMinimized()
    release = _hold(window, lock)

    QTest.mouseClick(panel._btn_launch, Qt.LeftButton)
    _pump()

    assert panel._aip_window is editor
    assert not editor.isMinimized()
    assert editor.isVisible()
    assert editor._pipeline_lock_notice.isVisible()
    release()


@pytest.mark.parametrize("lock", LOCKS)
def test_a_preset_can_be_saved_during_a_lock(plain_window, lock, tmp_path, monkeypatch):
    window = plain_window
    panel = window._imaging_panel
    assert panel.set_pipeline_json(_pipeline_with_one_blur())
    pipeline = panel.pipeline_json()
    folder = tmp_path / "presets"
    target = folder / "saved_during_a_run.json"
    monkeypatch.setattr(panel, "_presets_dir", lambda: folder)
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *_args, **_kwargs: (str(target), "")))
    _show_panel_buttons(window)
    release = _hold(window, lock)

    QTest.mouseClick(panel._btn_preset_save, Qt.LeftButton)
    _pump()

    assert target.read_text(encoding="utf-8") == pipeline
    assert panel.pipeline_json() == pipeline
    assert not panel._btn_preset_load.isEnabled()
    assert not panel._btn_builtin.isEnabled()
    assert [action.text() for action in panel._builtin_menu.actions()] == [target.stem]
    release()
    assert panel.pipeline_json() == pipeline


@pytest.mark.parametrize("run", RUNS)
def test_notice_fits_at_820_by_620_without_horizontal_scrolling(window_in_language, run):
    window = window_in_language
    window.resize(820, 620)
    window.show()
    _pump(0.1)
    assert (window.width(), window.height()) == (820, 620)
    worker = _begin(window, run)
    _pump(0.1)

    label = window._lbl_run_lock
    tabs = window._tabs_panel
    assert label.isVisible()
    assert label.text() == tr(OPTIMIZER_NOTICE)
    for width in (window._main_splitter.sizes()[0], 240):
        window._main_splitter.setSizes([width, 820 - width])
        _pump(0.1)
        assert label.geometry().right() <= label.parentWidget().rect().right()
        assert label.geometry().bottom() < tabs.geometry().top()
        assert label.height() >= label.heightForWidth(label.width())
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            _pump(0.02)
            assert tabs.widget(index).horizontalScrollBar().maximum() == 0
    _finished(window, run, worker)


def _push(style: QWidget) -> QWidget:
    return QPushButton("HH88", style)


def _tool(style: QWidget) -> QWidget:
    button = QToolButton(style)
    button.setText("HH88")
    return button


def _primary(style: QWidget) -> QWidget:
    button = QPushButton("HH88", style)
    button.setObjectName("PrimaryButton")
    return button


def _combo(style: QWidget) -> QWidget:
    combo = QComboBox(style)
    combo.addItem("HH88")
    return combo


def _spin(style: QWidget) -> QWidget:
    spin = QSpinBox(style)
    spin.setRange(0, 8888)
    spin.setValue(8888)
    return spin


def _double_spin(style: QWidget) -> QWidget:
    spin = QDoubleSpinBox(style)
    spin.setDecimals(0)
    spin.setRange(0, 8888)
    spin.setValue(8888)
    return spin


def _line_edit(style: QWidget) -> QWidget:
    return QLineEdit("HH88", style)


def _checkbox(style: QWidget) -> QWidget:
    return QCheckBox("HH88", style)


def _pixels(widget: QWidget) -> np.ndarray:
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(image.constBits(), np.uint8).reshape(
        image.height(), image.bytesPerLine())[:, :image.width() * 3].reshape(-1, 3).astype(int)


def _background_colour(widget: QWidget) -> tuple[int, int, int]:
    colours, counts = np.unique(_pixels(widget), axis=0, return_counts=True)
    return tuple(int(v) for v in colours[int(np.argmax(counts))])


def _text_colour(widget: QWidget) -> tuple[int, int, int]:
    """Return the pixel farthest from the widget's most common colour."""
    pixels = _pixels(widget)
    distance = np.abs(pixels - np.array(_background_colour(widget))).sum(axis=1)
    return tuple(int(v) for v in pixels[int(np.argmax(distance))])


def _rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


@pytest.mark.parametrize("make", [_push, _tool, _primary, _combo, _spin, _double_spin, _line_edit,
                                  _checkbox])
@pytest.mark.parametrize("theme_id", sorted(theme.THEMES))
def test_locked_text_stays_readable_and_looks_locked(app, theme_id, make):
    """A parent lock, as a run applies it, must look the same as a locked control."""
    palette = theme.THEMES[theme_id]
    page = QWidget()
    page.resize(420, 120)
    page.setStyleSheet(
        get_app_style(palette)
        + "\nQPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QCheckBox"
          " { font-size: 44px; font-weight: bold; }\n")
    control = make(page)
    control.setGeometry(0, 0, 420, 120)
    page.show()
    app.processEvents()
    if make is not _checkbox:  # A checkbox's editable text has no fixed role colour to compare.
        assert _text_colour(control) != _rgb(palette.text_muted)

    page.setEnabled(False)
    app.processEvents()

    assert not control.testAttribute(Qt.WA_ForceDisabled)
    red, green, blue = _text_colour(control)
    expected = _rgb(palette.text_muted)
    assert max(abs(red - expected[0]), abs(green - expected[1]), abs(blue - expected[2])) <= 3
    page.close()
    page.deleteLater()


@pytest.mark.parametrize("theme_id", sorted(theme.THEMES))
def test_a_checked_box_still_reads_as_checked_under_a_locked_parent(app, theme_id):
    palette = theme.THEMES[theme_id]
    page = QWidget()
    page.setStyleSheet(get_app_style(palette))
    box = QCheckBox("Sequential", page)
    box.setChecked(True)
    page.resize(200, 40)
    page.setEnabled(False)
    page.show()
    app.processEvents()
    option = QStyleOptionButton()
    box.initStyleOption(option)
    centre = box.style().subElementRect(QStyle.SE_CheckBoxIndicator, option, box).center()
    image = box.grab().toImage()
    ratio = image.devicePixelRatio()
    colour = image.pixelColor(int(centre.x() * ratio), int(centre.y() * ratio))
    assert colour.name().lower() == palette.accent_dim.lower()
    page.close()
    page.deleteLater()


@pytest.mark.parametrize("run", RUNS)
def test_the_filter_apply_button_looks_locked_during_a_run(loaded, run):
    window = loaded
    button = window._btn_tfilter_apply
    window._chk_tf_ma.setChecked(True)
    window._tabs_panel.setCurrentIndex(_page_holding(window, button))
    window.show()
    _pump(0.1)
    assert _background_colour(button) == _rgb(theme.c("accent"))

    worker = _begin(window, run)
    _pump()

    assert not button.isEnabled()
    assert _background_colour(button) == _rgb(theme.c("bg_pressed"))
    assert _text_colour(button) == _rgb(theme.c("text_muted"))
    _finished(window, run, worker)
    _pump()
    assert _background_colour(button) == _rgb(theme.c("accent"))


@pytest.mark.parametrize("run", RUNS)
def test_incompressibility_formula_row_survives_a_lock(loaded, run):
    window = loaded
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    box = window._chk_incompressibility
    combo = window._combo_incomp_formula
    box.setChecked(True)
    assert window._incomp_form.isRowVisible(combo)
    worker = _begin(window, run)
    assert not box.isEnabled()

    window._sync_incompressibility_visibility()

    assert window._incomp_form.isRowVisible(combo)
    _finished(window, run, worker)
    assert combo.isEnabled()

    # The checkbox's own state still decides: a real disable hides the row.
    box.setEnabled(False)
    window._sync_incompressibility_visibility()
    assert not window._incomp_form.isRowVisible(combo)
    box.setEnabled(True)
    window._sync_incompressibility_visibility()
    assert window._incomp_form.isRowVisible(combo)
