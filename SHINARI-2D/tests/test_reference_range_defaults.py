"""Initial custom references use ten frames without shortening saved choices."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.io_handler import ImageLoader
from src.core.reference_builder import build_reference_from_config


def _sequence(path: Path, count: int) -> Path:
    path.mkdir()
    for index in range(count):
        assert cv2.imwrite(
            str(path / f"f{index:03d}.png"),
            np.full((8, 8), index, dtype=np.uint8),
        )
    return path


def _load(window, path, monkeypatch, *, start=0, end=None):
    window._loader = ImageLoader(str(path), start=start, end=end)
    monkeypatch.setattr(window, "_preview_first_frame", lambda: None)
    monkeypatch.setattr(window, "_setup_playback", lambda _n: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: None)
    window._post_load()
    window._chk_ref_avg.setChecked(True)


@pytest.mark.parametrize("count", [1, 7, 30])
def test_new_reference_averages_first_ten_or_available_frames(
        main_window, tmp_path, monkeypatch, count):
    window = main_window
    assert window._spin_ref_end.value() == 10
    source = _sequence(tmp_path / "source", count)
    _load(window, source, monkeypatch)
    config = window._current_ref_config()

    assert config.ref_start == 0
    assert config.ref_end == min(count, 10)
    assert config.ref_step == 1
    reference = build_reference_from_config(window._loader, config)
    np.testing.assert_array_equal(reference, (min(count, 10) - 1) / 2)


def test_initial_reference_is_independent_of_analysis_range(
        main_window, tmp_path, monkeypatch):
    source = _sequence(tmp_path / "source", 30)
    _load(main_window, source, monkeypatch, start=20, end=28)

    config = main_window._current_ref_config()
    assert (config.ref_start, config.ref_end) == (0, 10)
    np.testing.assert_array_equal(
        build_reference_from_config(main_window._loader, config), 4.5)


def test_untouched_end_tracks_start_and_step_with_at_most_ten_frames(
        main_window, tmp_path, monkeypatch):
    source = _sequence(tmp_path / "source", 30)
    _load(main_window, source, monkeypatch)
    main_window._spin_ref_start.setValue(12)
    assert main_window._spin_ref_end.value() == 22
    main_window._spin_ref_step.setValue(2)
    assert main_window._spin_ref_end.value() == 30
    config = main_window._current_ref_config()
    np.testing.assert_array_equal(
        build_reference_from_config(main_window._loader, config),
        np.mean(np.arange(12, 30, 2)),
    )
    main_window._spin_ref_start.setValue(2)
    assert main_window._spin_ref_end.value() == 22


@pytest.mark.parametrize("end", [-1, 25, 10])
def test_explicit_end_is_preserved_when_start_changes(main_window, end):
    main_window._spin_ref_end.setValue(end)
    # Entering the same displayed number is also an explicit end choice.
    main_window._spin_ref_end.editingFinished.emit()
    main_window._spin_ref_start.setValue(3)
    main_window._spin_ref_step.setValue(2)
    assert main_window._spin_ref_end.value() == end


@pytest.mark.parametrize("end", [-1, 28, 10])
def test_saved_reference_end_is_not_replaced_by_new_default(
        main_window, tmp_path, monkeypatch, end):
    main_window._apply_preset({
        "ref_custom_enabled": True,
        "ref_source_mode": "same",
        "ref_start": 0, "ref_end": end, "ref_step": 1,
    })
    source = _sequence(tmp_path / "source", 7)
    _load(main_window, source, monkeypatch)
    main_window._spin_ref_start.setValue(2)
    assert main_window._spin_ref_end.value() == end
    assert main_window._preset_dict()["ref_end"] == end


def test_old_offset_preset_keeps_selected_twenty_frame_range(main_window):
    main_window._apply_preset({
        "ref_avg_enabled": True, "ref_avg_n_frames": 20,
        "ref_avg_start_offset": 3, "frame_start": 10, "frame_step": 2,
    })
    config = main_window._current_ref_config()
    assert (config.ref_start, config.ref_end, config.ref_step) == (16, 56, 2)


@pytest.mark.parametrize("mode", ["file", "folder"])
def test_separate_source_default_uses_available_frames(
        main_window, tmp_path, monkeypatch, mode):
    source = _sequence(tmp_path / "source", 7)
    if mode == "folder":
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(source))
        expected = 7
    else:
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_a: (str(source / "f000.png"), ""))
        expected = 1
    main_window._combo_ref_source.setCurrentIndex(
        main_window._combo_ref_source.findData(mode))
    main_window._choose_ref_source()
    main_window._chk_ref_avg.setChecked(True)
    assert main_window._spin_ref_end.value() == expected
    config = main_window._current_ref_config()
    np.testing.assert_array_equal(
        build_reference_from_config(None, config), (expected - 1) / 2)


def test_reset_to_new_tab_restores_ten_frame_default(main_window):
    main_window._spin_ref_end.setValue(-1)
    main_window._restore_new_tab_settings()
    assert main_window._spin_ref_end.value() == 10
    main_window._chk_ref_avg.setChecked(True)
    main_window._spin_ref_start.setValue(5)
    assert main_window._spin_ref_end.value() == 15


def _load_range_preset_file(window, tmp_path, monkeypatch, *, enabled,
                            start=0, end=-1, step=1):
    """Read the range-format JSON used by 1.6.4 through the real load boundary."""
    preset = {
        "analysis_input": "native",
        "method": "TplMatch", "subset_size": 21, "step_size": 10,
        "ref_custom_enabled": enabled, "ref_source_mode": "same",
        "ref_source_path": "", "ref_start": start,
        "ref_end": end, "ref_step": step,
    }
    path = tmp_path / "saved_reference.json"
    path.write_text(json.dumps(preset), encoding="utf-8")
    original_bytes = path.read_bytes()
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_a, **_k: pytest.fail("preset load failed"))
    window._load_preset_path(path)
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("count,start,step,expected_end,previously_on", [
    (30, 0, 1, 10, False),
    (30, 0, 1, 10, True),
    (1, 0, 1, 1, False),
    (7, 0, 1, 7, False),
    (30, 3, 2, 23, False),
    (17, 3, 2, 17, True),
])
def test_disabled_legacy_range_json_uses_at_most_ten_frames_when_enabled(
        main_window, tmp_path, monkeypatch, count, start, step, expected_end,
        previously_on):
    source = _sequence(tmp_path / "source", count)
    _load(main_window, source, monkeypatch)
    main_window._chk_ref_avg.setChecked(previously_on)
    _load_range_preset_file(
        main_window, tmp_path, monkeypatch, enabled=False,
        start=start, end=-1, step=step)

    assert not main_window._chk_ref_avg.isChecked()
    assert main_window._spin_ref_end.value() == -1
    assert not main_window._current_ref_config().enabled
    main_window._chk_ref_avg.setChecked(True)
    config = main_window._current_ref_config()
    assert (config.ref_start, config.ref_end, config.ref_step) == (
        start, expected_end, step)
    assert main_window._spin_ref_end.value() == expected_end
    selected = np.arange(start, expected_end, step)
    assert 0 < selected.size <= 10
    np.testing.assert_array_equal(
        build_reference_from_config(main_window._loader, config),
        np.mean(selected),
    )


@pytest.mark.parametrize("end", [-1, 25])
def test_enabled_range_json_keeps_explicit_end_across_edits_and_toggle(
        main_window, tmp_path, monkeypatch, end):
    source = _sequence(tmp_path / "source", 30)
    _load(main_window, source, monkeypatch)
    _load_range_preset_file(
        main_window, tmp_path, monkeypatch, enabled=True, end=end)

    assert main_window._chk_ref_avg.isChecked()
    assert main_window._spin_ref_end.value() == end
    main_window._spin_ref_start.setValue(2)
    main_window._spin_ref_step.setValue(2)
    main_window._chk_ref_avg.setChecked(False)
    main_window._chk_ref_avg.setChecked(True)
    config = main_window._current_ref_config()
    assert (config.ref_start, config.ref_end, config.ref_step) == (
        2, None if end == -1 else end, 2)
    assert main_window._preset_dict()["ref_end"] == end
    np.testing.assert_array_equal(
        build_reference_from_config(main_window._loader, config),
        np.mean(np.arange(2, 30 if end == -1 else end, 2)),
    )


@pytest.mark.parametrize("end", [-1, 25, 10])
def test_disabled_range_json_allows_a_later_explicit_end_choice(
        main_window, tmp_path, monkeypatch, end):
    source = _sequence(tmp_path / "source", 30)
    _load(main_window, source, monkeypatch)
    _load_range_preset_file(
        main_window, tmp_path, monkeypatch, enabled=False)
    main_window._chk_ref_avg.setChecked(True)
    main_window._spin_ref_end.setValue(end)
    # The displayed default 10 is also an explicit choice after editing.
    main_window._spin_ref_end.editingFinished.emit()
    main_window._spin_ref_start.setValue(3)
    main_window._spin_ref_step.setValue(2)
    main_window._chk_ref_avg.setChecked(False)
    main_window._chk_ref_avg.setChecked(True)
    assert main_window._spin_ref_end.value() == end
    assert main_window._preset_dict()["ref_end"] == end
