"""Check overlay style flags and motion-related GUI preset values.

A synthetic result verifies the interpolation passed to fixed-grid remapping.
"""

import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader, ResultExporter
from src.gui.app_window import MainWindow, METHOD_LABELS, OVERLAY_LABELS


# ----------------------------------------------------------
# Overlay interpolation mode switch (Cubic / Nearest).
# Check style flags, preset restoration, and fixed-grid cv2.remap arguments.
# ----------------------------------------------------------

def test_draw_style_combo_exists(main_window):
    """The draw-style selector exposes fixed/follow in smooth and cell views."""
    assert hasattr(main_window, "_combo_draw_style")
    keys = [
        main_window._combo_draw_style.itemData(i)
        for i in range(main_window._combo_draw_style.count())
    ]
    assert keys == ["smooth_fixed", "smooth_follow", "cell_fixed", "cell_follow"]
    # The default is smooth_fixed.
    assert main_window._draw_style() == "smooth_fixed"


def test_overlay_interpolation_flag_helper(main_window):
    """_overlay_interpolation_flag returns the cv2 constant matching the draw style."""
    import cv2
    combo = main_window._combo_draw_style
    combo.setCurrentIndex(combo.findData("smooth_fixed"))
    assert main_window._overlay_interpolation_flag() == cv2.INTER_CUBIC
    combo.setCurrentIndex(combo.findData("smooth_follow"))
    assert main_window._overlay_interpolation_flag() == cv2.INTER_CUBIC
    combo.setCurrentIndex(combo.findData("cell_fixed"))
    assert main_window._overlay_interpolation_flag() == cv2.INTER_NEAREST
    combo.setCurrentIndex(combo.findData("cell_follow"))
    assert main_window._overlay_interpolation_flag() == cv2.INTER_NEAREST


def test_overlay_follow_flag_helper(main_window):
    """Follow styles set the follow-deformation flag; fixed styles clear it."""
    combo = main_window._combo_draw_style
    combo.setCurrentIndex(combo.findData("cell_follow"))
    assert main_window._overlay_follow_deformation() is True
    combo.setCurrentIndex(combo.findData("smooth_follow"))
    assert main_window._overlay_follow_deformation() is True
    combo.setCurrentIndex(combo.findData("smooth_fixed"))
    assert main_window._overlay_follow_deformation() is False
    combo.setCurrentIndex(combo.findData("cell_fixed"))
    assert main_window._overlay_follow_deformation() is False


def test_draw_style_preset_roundtrip(main_window):
    """Restore draw_style and supported legacy interpolation/follow keys."""
    combo = main_window._combo_draw_style
    combo.setCurrentIndex(combo.findData("cell_follow"))
    preset = main_window._preset_dict()
    assert preset["draw_style"] == "cell_follow"
    # the legacy keys also coexist as (nearest, follow)
    assert preset["overlay_interpolation"] == "nearest"
    assert preset["overlay_follow_deformation"] == "follow"

    # change to a different state, then restore with the new key
    combo.setCurrentIndex(combo.findData("smooth_fixed"))
    main_window._apply_preset(preset)
    assert main_window._draw_style() == "cell_follow"

    # legacy preset (no draw_style, only the old 2 keys) -> restore by back-derivation
    main_window._apply_preset({"overlay_interpolation": "nearest",
                               "overlay_follow_deformation": "fixed"})
    assert main_window._draw_style() == "cell_fixed"
    # legacy preset with neither key -> fall back to smooth_fixed
    main_window._apply_preset({"subset_size": 21, "method": "TplMatch"})
    assert main_window._draw_style() == "smooth_fixed"


def test_overlay_field_preset_roundtrip(main_window):
    """Restore the selected field from a preset; missing/invalid fields select exx."""
    combo = main_window._combo_overlay
    combo.setCurrentIndex(combo.findData("e1"))
    preset = main_window._preset_dict()
    assert preset["overlay_field"] == "e1"

    combo.setCurrentIndex(combo.findData("exx"))
    main_window._apply_preset(preset)
    assert combo.currentData() == "e1"

    main_window._apply_preset({"subset_size": 21, "method": "TplMatch"})
    assert combo.currentData() == "exx"

    invalid = dict(preset, overlay_field="not-a-field")
    main_window._apply_preset(invalid)
    assert combo.currentData() == "exx"


def test_blend_overlay_uses_selected_interpolation(main_window, monkeypatch):
    """Fixed-grid remapping uses the interpolation selected by the draw style."""
    import cv2
    import numpy as np
    from src.core.dic_engine import DICResult

    captured = {}
    orig_remap = cv2.remap

    def spy(src, map_x, map_y, interpolation, *args, **kwargs):
        captured.setdefault("flags", []).append(interpolation)
        return orig_remap(src, map_x, map_y, interpolation, *args, **kwargs)

    monkeypatch.setattr("src.gui.app_window.cv2.remap", spy)

    rng = np.random.default_rng(0)
    n = 10
    gx, gy = np.meshgrid(
        np.arange(n) * 5 + 50, np.arange(n) * 5 + 50, indexing="xy"
    )
    fake = DICResult(
        displacements=np.zeros((n, n, 2), dtype=np.float32),
        correlation=np.ones((n, n), dtype=np.float32),
        exx=rng.standard_normal((n, n)).astype(np.float32) * 0.01,
        eyy=np.zeros((n, n), dtype=np.float32),
        exy=np.zeros((n, n), dtype=np.float32),
        grid_x=gx.astype(np.float32),
        grid_y=gy.astype(np.float32),
        backend="test",
    )
    display = np.zeros((200, 200, 3), dtype=np.uint8)
    combo = main_window._combo_draw_style

    # smooth (fixed) -> Cubic
    combo.setCurrentIndex(combo.findData("smooth_fixed"))
    main_window._blend_overlay(display.copy(), fake.exx, fake)
    assert captured.get("flags", [None])[0] == cv2.INTER_CUBIC, (
        f"the field remap did not receive cubic interpolation: {captured}"
    )

    # per-cell (fixed) -> Nearest
    captured.clear()
    combo.setCurrentIndex(combo.findData("cell_fixed"))
    main_window._blend_overlay(display.copy(), fake.exx, fake)
    assert captured.get("flags", [None])[0] == cv2.INTER_NEAREST, (
        f"the field remap did not receive nearest-neighbor interpolation: {captured}"
    )


def test_draw_style_in_batch_extra_keys():
    """draw_style (and its compat keys) is included in _BATCH_EXTRA_PRESET_KEYS."""
    from src.gui.batch_panel import _BATCH_EXTRA_PRESET_KEYS
    assert "draw_style" in _BATCH_EXTRA_PRESET_KEYS
    assert "overlay_interpolation" in _BATCH_EXTRA_PRESET_KEYS
    assert "overlay_follow_deformation" in _BATCH_EXTRA_PRESET_KEYS


# ----------------------------------------------------------
# Global motion compensation (global_motion_comp).
# ----------------------------------------------------------

def test_global_motion_checkbox_exists(main_window):
    """The "global motion compensation" checkbox exists and is OFF by default."""
    assert hasattr(main_window, "_chk_global_motion")
    assert main_window._chk_global_motion.isChecked() is False


def test_global_motion_propagates_to_params(main_window):
    """The checkbox propagates to _build_current_params."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    main_window._chk_global_motion.setChecked(True)
    p = main_window._build_current_params()
    assert p.global_motion_comp is True
    main_window._chk_global_motion.setChecked(False)
    assert main_window._build_current_params().global_motion_comp is False


def test_global_motion_preset_roundtrip(main_window):
    """global_motion_comp round-trips through the preset save/restore. A legacy preset (no key) is OFF."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    main_window._chk_global_motion.setChecked(True)
    d = main_window._preset_dict()
    assert d["global_motion_comp"] is True
    main_window._chk_global_motion.setChecked(False)
    main_window._apply_preset(d)
    assert main_window._chk_global_motion.isChecked() is True
    main_window._apply_preset({})  # no key -> OFF
    assert main_window._chk_global_motion.isChecked() is False


def test_global_motion_in_batch_picklable_dict():
    """global_motion_comp is included in the batch parameter dictionary."""
    from src.gui.batch_panel import _params_to_picklable_dict
    from src.core.dic_engine import DICParameters
    d = _params_to_picklable_dict(DICParameters(global_motion_comp=True))
    assert d["global_motion_comp"] is True


# ----------------------------------------------------------
# Previous-image initial guess (fixed_reference_carryover). It replaced the
# adaptive reference update checkbox; the engine keeps adaptive_reference.
# ----------------------------------------------------------

def test_carryover_checkbox_exists(main_window):
    assert hasattr(main_window, "_chk_carryover")
    # On by default since 2026-11-10.
    assert main_window._chk_carryover.isChecked() is True


def test_carryover_propagates_and_preset_roundtrip(main_window):
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    main_window._chk_carryover.setChecked(True)
    p = main_window._build_current_params()
    assert p.fixed_reference_carryover is True
    assert p.adaptive_reference is False
    d = main_window._preset_dict()
    assert d["fixed_reference_carryover"] is True
    main_window._chk_carryover.setChecked(False)
    main_window._apply_preset(d)
    assert main_window._chk_carryover.isChecked() is True
    main_window._apply_preset({})  # no key -> OFF
    assert main_window._chk_carryover.isChecked() is False


def test_adaptive_ref_in_batch_picklable_dict():
    from src.gui.batch_panel import _params_to_picklable_dict
    from src.core.dic_engine import DICParameters
    d = _params_to_picklable_dict(DICParameters(adaptive_reference=True))
    assert d["adaptive_reference"] is True
    assert "adaptive_update_threshold" in d


