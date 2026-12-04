"""A saved project opens showing its results as they looked when it was saved.

The tests use the product archive writer and the asynchronous GUI restore. The
results are small fixtures; these checks do not rerun image correlation.
"""
from __future__ import annotations

import copy
import shutil
import time

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from src.gui import app_window as window_module
from tests.test_project_roi_restore_previous_input import _load, windows  # noqa: F401


FRAMES = 5
VIEW = {
    "color_limit_overrides": {"eyy": [-0.02, 0.02]},
    "opacity_percent": 70, "correlation_threshold": 0.8,
}
# Everything a project now writes about the view. Older files also hold
# color_range_mode and color_range, from before ranges per field.
NEW_VIEW_KEYS = {"color_limit_overrides", "opacity_percent", "correlation_threshold", "frame"}


def _until(app, condition, message):
    deadline = time.monotonic() + 15
    while not condition():
        app.processEvents()
        assert time.monotonic() < deadline, message
        time.sleep(0.001)


def _images(folder, count=FRAMES):
    folder.mkdir(parents=True)
    base = np.random.default_rng(7).integers(20, 230, (96, 128), dtype=np.uint8)
    for index in range(count):
        assert cv2.imwrite(str(folder / f"f{index:03d}.png"), np.roll(base, index, axis=1))
    return folder


def _result(value):
    x, y = np.meshgrid(
        np.arange(10, 118, 20, dtype=np.float32), np.arange(10, 86, 20, dtype=np.float32))
    shape = x.shape
    ramp = (x - 64.0) / 54.0
    return DICResult(
        displacements=np.zeros(shape + (2,), np.float32),
        correlation=np.linspace(0.6, 1.0, x.size, dtype=np.float32).reshape(shape),
        exx=ramp * 0.01, eyy=ramp * value, exy=np.zeros(shape, np.float32),
        grid_x=x, grid_y=y, backend="test",
    )


def _show_results(window, app, source, count):
    """Leave ``window`` as an analysis of ``source`` leaves it."""
    assert window._load_media_path(source) is not None
    window._analysis_preset_snapshot = copy.deepcopy(window._preset_dict())
    window._results = [_result(0.01 * (index + 1)) for index in range(count)]
    window._results_generation += 1


def _seek(window, app, index):
    window._pb_set_index(index)
    _until(app, lambda: window._presented_frame_index == index
           and window._pending_playback_display is None, "the frame did not arrive")


def _set_view(window):
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("eyy"))
    window._spin_cbar_min.setValue(-0.02)
    window._spin_cbar_max.setValue(0.02)
    window._slider_opacity.setValue(70)
    window._spin_quality.setValue(0.8)


def _save(window, path, source, preset=None):
    path.parent.mkdir(exist_ok=True)
    return ProjectFile.save(
        str(path), preset=preset or window._project_preset_dict(), results=window._results,
        source_path=str(source), source_mode="folder",
        reference_frame=window._loader.first_frame(),
    )


def _view_controls(window):
    return (
        [window._spin_cbar_min.value(), window._spin_cbar_max.value()],
        window._slider_opacity.value(), window._spin_opacity.value(),
        window._quality_threshold(), window._spin_quality.value(),
    )


def test_reopened_project_repeats_the_view_and_the_image(windows, app, monkeypatch, tmp_path):
    create, messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    _seek(writer, app, 2)
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)

    reader = create()
    # Different from the file, as a new tab or an earlier project leaves them.
    assert _view_controls(reader) != _view_controls(writer)
    _load(reader, app, monkeypatch, path)
    _until(app, lambda: reader._presented_frame_index == 2
           and reader._pending_playback_display is None, "the saved frame did not arrive")

    assert not messages
    assert _view_controls(reader) == _view_controls(writer)
    assert reader._current_result is reader._results[1]
    assert reader._slider_frame.value() == 2
    assert reader._spin_cbar_min.isEnabled() and reader._spin_cbar_max.isEnabled()
    np.testing.assert_array_equal(
        reader._compose_display_image(update_side_panels=False),
        writer._compose_display_image(update_side_panels=False),
    )


def test_saved_frame_is_the_shown_frame_number_of_a_reduced_range(
        windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images", 7)
    assert writer._load_media_path(source) is not None
    writer._spin_frame_start.setValue(1)
    writer._spin_frame_step.setValue(2)
    _show_results(writer, app, source, 2)
    _seek(writer, app, 1)
    preset = writer._project_preset_dict()
    assert preset["display_view"]["frame"] == 3
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source, preset)

    reader = create()
    _load(reader, app, monkeypatch, path)
    _until(app, lambda: reader._presented_frame_index == 1
           and reader._pending_playback_display is None, "the saved frame did not arrive")
    assert reader._slider_frame.value() == 3
    assert reader._current_result is reader._results[0]


def test_new_files_carry_only_the_ranges_per_field(windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    _seek(writer, app, 2)
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)

    view = ProjectFile.load(str(path)).preset["display_view"]
    assert set(view) == NEW_VIEW_KEYS
    assert view["color_limit_overrides"] == {"eyy": [-0.02, 0.02]}
    assert (view["opacity_percent"], view["correlation_threshold"]) == (70, 0.8)


def _edit_two_fields(window):
    """Change the range of two fields and leave a third as the results set it."""
    _set_view(window)
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("exx"))
    window._spin_cbar_min.setValue(-0.5)
    window._spin_cbar_max.setValue(0.5)
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("eyy"))


def test_edited_ranges_return_field_by_field(windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _edit_two_fields(writer)
    preset = writer._project_preset_dict()
    assert preset["display_view"]["color_limit_overrides"] == {
        "eyy": [-0.02, 0.02], "exx": [-0.5, 0.5]}
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source, preset)

    reader = create()
    _load(reader, app, monkeypatch, path)
    assert reader._color_limit_overrides == {"eyy": (-0.02, 0.02), "exx": (-0.5, 0.5)}
    result = reader._results[-1]
    assert reader._resolve_overlay_range(result.exx, "exx") == (-0.5, 0.5)
    assert reader._resolve_overlay_range(result.eyy, "eyy") == (-0.02, 0.02)
    # A field left alone still follows the results it now has.
    assert reader._resolve_overlay_range(result.correlation, "correlation") == (0.6, 1.0)


def test_opening_a_project_replaces_the_ranges_edited_before(
        windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)

    reader = create()
    reader._spin_cbar_max.setValue(0.75)
    assert reader._color_limit_overrides
    _load(reader, app, monkeypatch, path)
    assert reader._color_limit_overrides == {}


@pytest.mark.parametrize("mode", ["manual", "auto", "global"])
def test_a_view_saved_before_ranges_per_field_returns_on_its_field(
        windows, app, monkeypatch, tmp_path, mode):
    """A typed range of an older file is the shown field's; other modes followed the results."""
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    _seek(writer, app, 2)
    preset = writer._project_preset_dict()
    view = preset["display_view"]
    # As an older version wrote it.
    del view["color_limit_overrides"]
    view.update(color_range_mode=mode, color_range=[-0.02, 0.02])
    path = _save(writer, tmp_path / "out" / "older.dicproj", source, preset)

    reader = create()
    _load(reader, app, monkeypatch, path)
    _until(app, lambda: reader._presented_frame_index == 2
           and reader._pending_playback_display is None, "the saved frame did not arrive")
    assert reader._selected_overlay_key() == "eyy"
    shown = [reader._spin_cbar_min.value(), reader._spin_cbar_max.value()]
    if mode == "manual":
        assert reader._color_limit_overrides == {"eyy": (-0.02, 0.02)}
        assert shown == [-0.02, 0.02]
    else:
        # The data range of the field drives the boxes.
        assert reader._color_limit_overrides == {}
        data_range = reader._resolve_overlay_range(reader._results[-1].eyy, "eyy")
        assert data_range != (-0.02, 0.02)
        assert shown == list(data_range)
    assert _view_controls(reader)[1:] == (70, 70, 0.8, 0.8)


def test_a_view_saved_with_both_kinds_of_range_keeps_the_ranges_per_field(
        windows, app, monkeypatch, tmp_path):
    """Files of the last version with a mode also hold the ranges per field, which win."""
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _edit_two_fields(writer)
    preset = writer._project_preset_dict()
    preset["display_view"].update(color_range_mode="manual", color_range=[-0.3, 0.3])
    path = _save(writer, tmp_path / "out" / "older.dicproj", source, preset)

    reader = create()
    _load(reader, app, monkeypatch, path)
    assert reader._color_limit_overrides == {"eyy": (-0.02, 0.02), "exx": (-0.5, 0.5)}


def test_a_damaged_view_does_not_reject_the_project(windows, app, monkeypatch, tmp_path):
    create, messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    preset = writer._project_preset_dict()
    preset["display_view"] = {
        "color_range_mode": "manual", "color_range": [0.1],
        "color_limit_overrides": [-0.5, 0.5], "opacity_percent": 200,
    }
    path = _save(writer, tmp_path / "out" / "damaged.dicproj", source, preset)

    reader = create()
    reader._slider_opacity.setValue(35)
    _load(reader, app, monkeypatch, path)
    assert not messages
    assert len(reader._results) == FRAMES - 1
    assert reader._color_limit_overrides == {}
    assert _view_controls(reader)[1:3] == (35, 35)


def test_input_without_results_records_no_frame(windows, app, tmp_path):
    create, _messages = windows
    window = create()
    assert window._load_media_path(_images(tmp_path / "images")) is not None
    assert "frame" not in window._project_display_view()


def test_project_without_a_saved_view_keeps_controls_and_opens_the_last_frame(
        windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    preset = writer._project_preset_dict()
    del preset["display_view"]
    path = _save(writer, tmp_path / "out" / "older.dicproj", source, preset)

    reader = create()
    reader._slider_opacity.setValue(35)
    before = _view_controls(reader)
    _load(reader, app, monkeypatch, path)
    _until(app, lambda: reader._presented_frame_index == FRAMES - 1,
           "the last frame did not arrive")
    after = _view_controls(reader)
    # The two limit boxes follow the field and its results, not the file.
    assert after[1:] == before[1:]
    assert reader._color_limit_overrides == {}


def test_missing_source_shows_the_saved_frame_and_keeps_it(
        windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    _seek(writer, app, 2)
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)
    writer._loader.close()
    writer._loader = None
    moved = tmp_path / "moved"
    shutil.move(str(source), str(moved))

    reader = create()
    _load(reader, app, monkeypatch, path)
    assert reader._loader is None
    assert reader._current_result is reader._results[1]
    assert _view_controls(reader)[:4] == ([-0.02, 0.02], 70, 70, 0.8)
    # Saving without the source must not lose the frame.
    assert reader._project_preset_dict()["display_view"]["frame"] == 2

    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(moved))
    reader._choose_relink_source()
    _until(app, lambda: reader._presented_frame_index == 2
           and reader._pending_playback_display is None, "the saved frame did not arrive")
    assert reader._current_result is reader._results[1]


def test_bundled_sample_view_stays_fixed(windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    _set_view(writer)
    _seek(writer, app, 2)
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)

    reader = create()
    _load(reader, app, monkeypatch, path, bind_save_path=False, bundled_sample=True)
    assert [reader._spin_cbar_min.value(), reader._spin_cbar_max.value()] == list(
        window_module.BUNDLED_SAMPLE_COLOR_RANGE)
    assert reader._slider_opacity.value() == window_module.BUNDLED_SAMPLE_OPACITY_PERCENT
    assert reader._spin_opacity.value() == window_module.BUNDLED_SAMPLE_OPACITY_PERCENT
    assert reader._restored_view_frame is None


def test_preset_carries_no_view_and_looking_around_is_not_an_unsaved_change(
        windows, app, monkeypatch, tmp_path):
    create, _messages = windows
    writer = create()
    source = _images(tmp_path / "images")
    _show_results(writer, app, source, FRAMES - 1)
    assert "display_view" not in writer._preset_dict()
    assert "display_view" in writer._project_preset_dict()
    path = _save(writer, tmp_path / "out" / "saved.dicproj", source)

    reader = create()
    _load(reader, app, monkeypatch, path)
    assert not reader._has_unsaved_results()
    _set_view(reader)
    _seek(reader, app, 1)
    assert not reader._has_unsaved_results()


@pytest.mark.parametrize("raw,expected", [
    (None, {}),
    ("view", {}),
    ({}, {}),
    (dict(VIEW, frame=6), dict(VIEW, frame=6)),
    # Older files: only a typed range is kept, for the field on screen.
    ({"color_range_mode": "manual", "color_range": [-0.02, 0.02]},
     {"color_range": [-0.02, 0.02]}),
    ({"color_range_mode": "auto", "color_range": [-0.02, 0.02]}, {}),
    ({"color_range_mode": "global", "color_range": [-0.02, 0.02]}, {}),
    ({"color_range_mode": "other", "color_range": [-0.02, 0.02]}, {}),
    ({"color_range_mode": ["manual"], "color_range": [-0.02, 0.02]}, {}),
    ({"color_range_mode": "manual"}, {}),
    ({"color_range": [-0.02, 0.02]}, {}),
    ({"color_range_mode": "manual", "color_range": [0.1]}, {}),
    ({"color_range_mode": "manual", "color_range": [float("nan"), 0.1]}, {}),
    ({"color_range_mode": "manual", "color_range": [0.1, float("inf")]}, {}),
    ({"color_range_mode": "manual", "color_range": "0.1"}, {}),
    ({"color_range_mode": "manual", "color_range": [-0.02, 0.02],
      "color_limit_overrides": {"exx": [-0.5, 0.5]}},
     {"color_limit_overrides": {"exx": [-0.5, 0.5]}}),
    ({"color_limit_overrides": {"exx": [-0.5, 0.5]}},
     {"color_limit_overrides": {"exx": [-0.5, 0.5]}}),
    ({"color_limit_overrides": {}}, {"color_limit_overrides": {}}),
    ({"color_limit_overrides": [-0.5, 0.5]}, {}),
    ({"color_limit_overrides": {"exx": [0.1], "eyy": [float("nan"), 0.1], "u": "0.1"}},
     {"color_limit_overrides": {}}),
    ({"color_limit_overrides": {"exx": [-0.5, 0.5], "eyy": [0.1, float("inf")]}},
     {"color_limit_overrides": {"exx": [-0.5, 0.5]}}),
    ({"opacity_percent": 101}, {}),
    ({"opacity_percent": True}, {}),
    ({"correlation_threshold": -0.1}, {}),
    ({"correlation_threshold": "0.5"}, {}),
    ({"frame": -1}, {}),
    ({"frame": 2.5}, {}),
    ({"frame": True}, {}),
    ({"frame": 10 ** 400}, {}),
    ({"opacity_percent": 200, "correlation_threshold": 0.25},
     {"correlation_threshold": 0.25}),
])
def test_damaged_view_entries_are_left_out(raw, expected):
    assert window_module.MainWindow._saved_display_view(raw) == expected
