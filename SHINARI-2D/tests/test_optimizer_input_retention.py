"""Keep completed optimizer reports when the normal input source changes."""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from tests.test_optimizer_report_retention import _completed_report
from tests.test_simple_optimizer_gui_integration import _saved_stage2_result


def _saved_comparison(path, folder, end):
    path.write_text(dataclasses.replace(
        _saved_stage2_result(), source_path=str(folder), source_mode="folder",
        analysis_start=0, analysis_end=end, analysis_step=1, roi_xywh=None,
    ).to_json(), encoding="utf-8")
    return path


def _image_folder(path, seed):
    path.mkdir()
    rng = np.random.default_rng(seed)
    for index in range(4):
        image = rng.integers(0, 255, (96, 96), dtype=np.uint8)
        assert cv2.imwrite(str(path / f"{index:03d}.png"), image)
    return path


def _switch_source(window, folder, switch):
    if switch == "normal":
        assert window._load_media_path(folder) is not None
    else:
        assert window._switch_source_to_processed(folder)


def _assert_source_notice(window, dialog, before, after):
    notice = dialog._optimizer_settings_notice
    assert not notice.isHidden()
    changes = window._optimizer_settings_changes()
    assert any(change[1:] == (str(before), str(after)) for change in changes)
    entries = [notice._changes.itemText(i) for i in range(notice._changes.count())]
    assert any(str(before) in entry and str(after) in entry for entry in entries)


@pytest.mark.parametrize("switch", ["normal", "processed"])
def test_completed_stage2_report_survives_source_switch_and_reopens(
    main_window, app, tmp_path, switch,
):
    first = _image_folder(tmp_path / "first", 12)
    second = _image_folder(tmp_path / "second", 13)
    assert main_window._load_media_path(first) is not None
    report = _completed_report(main_window)
    main_window._stage2_result_current_run = True
    main_window._show_optimizer_graph()
    dialog = main_window._simple_optimizer_report_dialog
    assert dialog._optimizer_settings_notice.isHidden()

    _switch_source(main_window, second, switch)
    app.processEvents()
    assert main_window._popt_stage2_result is report
    assert not main_window._stage2_result_current_run
    assert dialog.isVisible()
    _assert_source_notice(main_window, dialog, first, second)
    assert main_window._btn_optimizer_graph.isEnabled()
    dialog.close()
    main_window._btn_optimizer_graph.click()
    assert dialog.isVisible()
    _assert_source_notice(main_window, dialog, first, second)


def test_project_discard_is_not_reversed_by_post_load(main_window, tmp_path):
    first = _image_folder(tmp_path / "first", 18)
    second = _image_folder(tmp_path / "second", 19)
    assert main_window._load_media_path(first) is not None
    _completed_report(main_window)
    main_window._show_optimizer_graph()
    # _load_project_path performs this explicit discard before restoring input.
    main_window._invalidate_optimizer_authority(discard_completed=True)
    assert main_window._load_media_path(second) is not None
    assert main_window._popt_stage2_result is None
    assert not main_window._btn_optimizer_graph.isEnabled()
    assert not main_window._simple_optimizer_report_dialog.isVisible()
    assert not main_window._optimizer_settings_changes()


def test_initial_source_load_does_not_enable_an_empty_report(main_window, tmp_path):
    first = _image_folder(tmp_path / "first", 20)
    assert main_window._load_media_path(first) is not None
    assert main_window._popt_stage2_result is None
    assert not main_window._btn_optimizer_graph.isEnabled()


def test_saved_comparison_of_the_whole_input_reports_no_change(main_window, tmp_path):
    folder = _image_folder(tmp_path / "first", 24)
    assert main_window._load_media_path(folder) is not None
    assert main_window._spin_frame_end.value() == -1

    main_window._load_stage2_result_path(
        _saved_comparison(tmp_path / "result.json", folder, 4))

    assert main_window._optimizer_settings_changes() == ()
    assert main_window._simple_optimizer_report_dialog._optimizer_settings_notice.isHidden()


def test_input_opened_after_a_saved_comparison_reports_no_range_change(
        main_window, tmp_path):
    folder = _image_folder(tmp_path / "first", 25)
    main_window._load_stage2_result_path(
        _saved_comparison(tmp_path / "result.json", folder, 4))
    assert main_window._load_media_path(folder) is not None
    assert main_window._optimizer_settings_changes() == ()


def test_saved_comparison_of_a_shorter_range_still_reports_the_change(
        main_window, tmp_path):
    folder = _image_folder(tmp_path / "first", 26)
    assert main_window._load_media_path(folder) is not None

    main_window._load_stage2_result_path(
        _saved_comparison(tmp_path / "result.json", folder, 3))

    changes = main_window._optimizer_settings_changes()
    assert [change[1:] for change in changes] == [("3", "末尾まで")]
    assert not main_window._simple_optimizer_report_dialog._optimizer_settings_notice.isHidden()


def test_typing_the_frame_count_keeps_a_report_of_the_whole_input_current(
        main_window, tmp_path):
    folder = _image_folder(tmp_path / "first", 27)
    assert main_window._load_media_path(folder) is not None
    _completed_report(main_window)
    main_window._spin_frame_end.setValue(4)
    assert main_window._optimizer_settings_changes() == ()
    main_window._spin_frame_end.setValue(3)
    assert [change[1:] for change in main_window._optimizer_settings_changes()] == [
        ("末尾まで", "3")]


def test_range_change_keeps_completed_report_and_reopens(main_window, app, tmp_path):
    first = _image_folder(tmp_path / "first", 21)
    assert main_window._load_media_path(first) is not None
    report = _completed_report(main_window)
    main_window._show_optimizer_graph()
    dialog = main_window._simple_optimizer_report_dialog
    main_window._spin_frame_start.setValue(1)
    app.processEvents()
    assert main_window._loader.start == 1
    assert main_window._popt_stage2_result is report
    assert main_window._btn_optimizer_graph.isEnabled()
    assert dialog.isVisible()
    assert not dialog._optimizer_settings_notice.isHidden()
    dialog.close()
    main_window._btn_optimizer_graph.click()
    assert dialog.isVisible()
