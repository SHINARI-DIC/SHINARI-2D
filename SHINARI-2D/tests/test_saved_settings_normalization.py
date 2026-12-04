"""Older saved settings are moved to accepted values instead of being refused.

``normalize_saved_settings`` applies the rules of the input fields to a saved
preset. Loading such a file applies every setting, names each corrected
field in one line when the correction changes an analysis, and shows the same
values the fields would hold.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.progressive_dic import ProgressiveSubsetConfig
from src.gui.batch_panel import (
    BatchAnalysisPanel,
    dic_parameters_from_preset,
    normalize_saved_settings,
)
from src.gui.progressive_subset_panel import ProgressiveSubsetPanel
from src.gui.saved_settings import field_name_for_message
from src.gui.ui_profile import UiProfile
from src.i18n import tr

PROGRESSIVE = tr("段階的解析（研究モード）")
REFERENCE = tr("参照フレーム")
RANGE = tr("範囲・スケール")
MUDIC = tr("muDIC")
# The text a line of each corrected group names (the group, or the field).
GROUP_MARK = {
    PROGRESSIVE: PROGRESSIVE,
    REFERENCE: REFERENCE,
    RANGE: RANGE,
    MUDIC: field_name_for_message("X 制御点数:"),
}


def _progressive(start=33, step=4, radii=(4, 8, 12), enabled=True):
    return {"enabled": enabled, "start_subset_size": start,
            "subset_step": step, "refine_search_radii": list(radii)}


@pytest.mark.parametrize("preset, key, expected, groups", [
    ({"subset_size": 20}, "subset_size", 21, []),
    ({"tf_hampel_window": 8}, "tf_hampel_window", 9, []),
    ({"tf_median_window": 6}, "tf_median_window", 7, []),
    ({"subset_size": 21, "progressive_subset": _progressive(start=34)},
     "progressive_subset", _progressive(start=35), [PROGRESSIVE]),
    ({"subset_size": 21, "progressive_subset": _progressive(start=15)},
     "progressive_subset", _progressive(start=23), [PROGRESSIVE]),
    ({"subset_size": 20, "progressive_subset": _progressive(start=21)},
     "progressive_subset", _progressive(start=23), [PROGRESSIVE]),
    ({"subset_size": 21, "progressive_subset": _progressive(step=3)},
     "progressive_subset", _progressive(step=4), [PROGRESSIVE]),
    ({"subset_size": 21, "progressive_subset": _progressive(radii=(4, 8, 6))},
     "progressive_subset", _progressive(radii=(4, 8, 9)), [PROGRESSIVE]),
    ({"subset_size": 21, "progressive_subset": _progressive(radii=(12, 8, 4))},
     "progressive_subset", _progressive(radii=(12, 13, 14)), [PROGRESSIVE]),
    # OFF values are corrected too (not reset to the defaults), silently.
    ({"subset_size": 21,
      "progressive_subset": _progressive(start=34, step=3, enabled=False)},
     "progressive_subset", _progressive(start=35, step=4, enabled=False), []),
    ({"method": "muDIC", "n_elements_x": 3, "b_spline_order": 3},
     "n_elements_x", 4, [MUDIC]),
    ({"method": "TplMatch", "n_elements_y": 2, "b_spline_order": 3},
     "n_elements_y", 4, []),
    ({"ref_custom_enabled": True, "ref_start": 5, "ref_end": 3},
     "ref_end", 6, [REFERENCE]),
    ({"ref_custom_enabled": False, "ref_start": 5, "ref_end": 0},
     "ref_end", 6, []),
    ({"frame_start": 10, "frame_end": 5}, "frame_end", 11, [RANGE]),
    ({"frame_start": 10, "frame_end": 10}, "frame_end", 11, [RANGE]),
])
def test_rules(preset, key, expected, groups):
    original = copy.deepcopy(preset)
    fixed, corrected = normalize_saved_settings(preset)
    assert fixed[key] == expected
    assert corrected == groups
    assert preset == original
    again, corrected_again = normalize_saved_settings(fixed)
    assert again == fixed and corrected_again == []


@pytest.mark.parametrize("preset", [
    {"subset_size": 21, "tf_hampel_window": 7, "tf_median_window": 5,
     "progressive_subset": _progressive(),
     "method": "muDIC", "n_elements_x": 4, "n_elements_y": 10,
     "b_spline_order": 3, "ref_custom_enabled": True, "ref_start": 0,
     "ref_end": -1, "frame_start": 3, "frame_end": -1},
    {"ref_start": 0, "ref_end": 10, "frame_start": 0, "frame_end": 1},
])
def test_valid_values_are_unchanged(preset):
    fixed, corrected = normalize_saved_settings(preset)
    assert fixed == preset and corrected == []


@pytest.mark.parametrize("preset", [
    {"subset_size": "20"}, {"subset_size": 20.0}, {"subset_size": True},
    {"tf_hampel_window": "8"},
    {"progressive_subset": {"enabled": True, "start_subset_size": "34"}},
    {"progressive_subset": "on"},
    {"frame_start": "10", "frame_end": 5},
    {"ref_custom_enabled": True, "ref_start": 5, "ref_end": None},
])
def test_other_types_are_left_to_the_usual_checks(preset):
    fixed, corrected = normalize_saved_settings(preset)
    assert fixed == preset and corrected == []


def test_corrected_progressive_values_pass_the_analysis_check():
    for subset in range(9, 202, 4):
        for start in range(3, 402, 17):
            for step in range(2, 101, 7):
                fixed, _ = normalize_saved_settings({
                    "subset_size": subset,
                    "progressive_subset": _progressive(start=start, step=step),
                })
                value = fixed["progressive_subset"]
                target = fixed["subset_size"]
                config = ProgressiveSubsetConfig(
                    enabled=True,
                    start_subset_size=value["start_subset_size"],
                    subset_step=value["subset_step"],
                    refine_search_radii=tuple(value["refine_search_radii"]),
                )
                assert config.subset_sequence(target)[-1] == target


@pytest.mark.parametrize("subset, value", [
    (21, _progressive(start=34)),
    (21, _progressive(start=15, step=3)),
    (41, _progressive(start=15, radii=(12, 8, 4))),
    (21, _progressive(radii=(200, 200, 200))),
    (9, _progressive(start=1, step=101, radii=(0, 0, 0))),
])
def test_function_value_equals_the_panel_value(app, subset, value):
    fixed, _ = normalize_saved_settings({"subset_size": subset,
                                         "progressive_subset": value})
    panel = ProgressiveSubsetPanel()
    panel.set_target_subset_size(subset)
    panel.set_from_preset(fixed["progressive_subset"])
    assert panel.to_preset_value() == fixed["progressive_subset"]
    # Entering the saved values into the fields gives the same values.
    raw = ProgressiveSubsetPanel()
    raw.set_target_subset_size(subset)
    raw.enabled_checkbox.setChecked(True)
    raw.start_subset_spin.setValue(value["start_subset_size"])
    raw.subset_step_spin.setValue(value["subset_step"])
    for spin, radius in zip(raw.radius_spins, value["refine_search_radii"]):
        spin.setValue(radius)
    assert raw.to_preset_value() == fixed["progressive_subset"]
    panel.deleteLater()
    raw.deleteLater()


def _old_preset(**changes) -> dict:
    """A preset in the form older versions wrote."""
    preset = {
        "method": "TplMatch", "subset_size": 20, "step_size": 7,
        "search_range": 30, "frame_start": 0, "frame_end": -1, "frame_step": 1,
        "ref_custom_enabled": False, "ref_source_mode": "same",
        "ref_source_path": "", "ref_start": 0, "ref_end": 10, "ref_step": 1,
        "tf_hampel_window": 8, "tf_median_window": 6,
        "progressive_subset": _progressive(enabled=False),
    }
    preset.update(changes)
    return preset


OLD_FILES = {
    "even_subset_only": (_old_preset(), []),
    "progressive_start_even": (
        _old_preset(progressive_subset=_progressive(start=34)), [PROGRESSIVE]),
    "progressive_start_small": (
        _old_preset(progressive_subset=_progressive(start=15)), [PROGRESSIVE]),
    "progressive_step_odd": (
        _old_preset(progressive_subset=_progressive(step=3)), [PROGRESSIVE]),
    "progressive_radii": (
        _old_preset(progressive_subset=_progressive(radii=(4, 8, 6))), [PROGRESSIVE]),
    "mudic_control_points": (
        _old_preset(method="muDIC", n_elements_x=3, n_elements_y=3,
                    b_spline_order=3), [MUDIC]),
    "reference_on": (
        _old_preset(ref_custom_enabled=True, ref_start=5, ref_end=3), [REFERENCE]),
    "reference_off": (
        _old_preset(ref_custom_enabled=False, ref_start=5, ref_end=0), []),
    "frame_range": (_old_preset(frame_start=4, frame_end=2), [RANGE]),
}


def _load_file(window, tmp_path, monkeypatch, preset) -> list:
    path = tmp_path / "old.json"
    path.write_text(json.dumps(preset), encoding="utf-8")
    boxes: list[tuple[str, str, str]] = []

    def _box(kind):
        def _show(*args, **_kwargs):
            boxes.append((kind, str(args[1]), str(args[2])))
            return QMessageBox.Ok
        return _show

    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, _box(kind))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    window._load_preset_path(path)
    return boxes


@pytest.mark.parametrize("profile", ["research", "standard"])
@pytest.mark.parametrize("name", sorted(OLD_FILES))
def test_older_file_loads_with_corrected_values(
        main_window, tmp_path, monkeypatch, name, profile):
    w = main_window
    if profile == "research":
        w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    preset, groups = OLD_FILES[name]
    boxes = _load_file(w, tmp_path, monkeypatch, preset)
    assert not [b for b in boxes if b[0] == "critical"], boxes
    # A marker in another setting is applied too.
    assert w._spin_step.value() == 7
    fixed, expected_groups = normalize_saved_settings(preset)
    assert expected_groups == groups
    notices = [b for b in boxes if b[0] == "information"
               and "保存されていた値のうち" in b[2]]
    if groups:
        assert len(notices) == 1
        # One line per corrected field, under a header that counts them.
        block = [part for part in notices[0][2].split("\n\n")
                 if "保存されていた値のうち" in part][0]
        lines = block.split("\n")
        assert lines[:2] == tr(
            "保存されていた値のうち、次の{n}項目は使えませんでした。\n"
            "項目ごとに、理由と代わりに使う値を示します。"
        ).format(n=len(lines) - 2).split("\n")
        assert len(lines) > 2
        for group in groups:
            assert GROUP_MARK[group] in block
    else:
        assert notices == []
    # The fields hold the values of the function.
    assert w._spin_subset.value() == fixed["subset_size"] == 21
    assert w._spin_tf_hampel_w.value() == 9 and w._spin_tf_median_w.value() == 7
    assert w._spin_ref_start.value() == fixed["ref_start"]
    assert w._spin_ref_end.value() == fixed["ref_end"]
    assert w._spin_frame_end.value() == fixed["frame_end"]
    panel_value = w._progressive_subset_panel.to_preset_value()
    for key in ("start_subset_size", "subset_step", "refine_search_radii"):
        assert panel_value[key] == fixed["progressive_subset"][key]
    if "n_elements_x" in preset:
        assert w._spin_n_elx.value() == fixed["n_elements_x"]
        assert w._spin_n_ely.value() == fixed["n_elements_y"]
    dic_parameters_from_preset(preset)


def test_older_frame_range_loads_onto_images(main_window, tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from PySide6.QtTest import QTest

    w = main_window
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(8):
        assert cv2.imwrite(str(folder / f"f{index}.png"),
                           np.full((32, 32), index * 20, dtype=np.uint8))
    w._load_media_path(folder)
    QTest.qWait(50)
    boxes = _load_file(w, tmp_path, monkeypatch,
                       _old_preset(frame_start=4, frame_end=2))
    assert not [b for b in boxes if b[0] == "critical"], boxes
    assert (w._spin_frame_start.value(), w._spin_frame_end.value()) == (4, 5)
    assert (w._loader.start, w._loader.end) == (4, 5)


def test_mudic_file_with_progressive_on_builds_without_progressive():
    preset = _old_preset(method="muDIC", subset_size=21,
                         progressive_subset=_progressive(start=15))
    params = dic_parameters_from_preset(preset, include_research_features=True)
    assert params.method == "muDIC"
    progressive = params.extra.get("progressive_subset")
    assert progressive is None or progressive["enabled"] is False


def test_batch_off_reference_range_is_not_checked(app, tmp_path):
    preset = _old_preset(subset_size=21, ref_custom_enabled=False,
                         ref_start=20, ref_end=10)
    panel = BatchAnalysisPanel(params_provider=lambda: None)  # type: ignore[arg-type]
    panel._override_preset = preset
    config = panel._resolve_ref_config()
    assert config is not None and config.enabled is False
    panel.deleteLater()


def test_batch_load_uses_corrected_values(app, tmp_path, monkeypatch):
    preset = _old_preset(progressive_subset=_progressive(start=34))
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(preset), encoding="utf-8")
    infos: list[str] = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _p, _t, text: infos.append(str(text)))
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda *a, **k: pytest.fail(f"warning {a[1:]}"))
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *a, **k: pytest.fail(f"critical {a[1:]}"))
    panel = BatchAnalysisPanel(params_provider=lambda: None)  # type: ignore[arg-type]
    panel._on_load_batch_preset()
    assert panel._override_preset["subset_size"] == 21
    assert panel._override_preset["progressive_subset"]["start_subset_size"] == 35
    params = panel._resolve_params()
    assert params.subset_size == 21
    assert any(PROGRESSIVE in text for text in infos)
    panel.deleteLater()


def test_batch_leaves_the_unused_frame_range_out_of_the_notice():
    preset = {"frame_start": 10, "frame_end": 5}
    fixed, corrected = normalize_saved_settings(preset, announce_frame_range=False)
    # The value is still corrected; only the notice leaves it out.
    assert fixed["frame_end"] == 11
    assert corrected == []


def test_batch_load_does_not_name_the_frame_range(app, tmp_path, monkeypatch):
    preset = _old_preset(frame_start=10, frame_end=5)
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(preset), encoding="utf-8")
    infos: list[str] = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _p, _t, text: infos.append(str(text)))
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda *a, **k: pytest.fail(f"warning {a[1:]}"))
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *a, **k: pytest.fail(f"critical {a[1:]}"))
    panel = BatchAnalysisPanel(params_provider=lambda: None)  # type: ignore[arg-type]
    panel._on_load_batch_preset()
    assert panel._override_preset["frame_end"] == 11
    assert not any("保存されていた値のうち" in text for text in infos), infos
    panel.deleteLater()


def test_mudic_with_progressive_on_does_not_name_progressive():
    preset = {"method": "muDIC", "subset_size": 21,
              "progressive_subset": _progressive(start=34)}
    fixed, corrected = normalize_saved_settings(preset)
    assert fixed["progressive_subset"]["start_subset_size"] == 35
    assert corrected == []
