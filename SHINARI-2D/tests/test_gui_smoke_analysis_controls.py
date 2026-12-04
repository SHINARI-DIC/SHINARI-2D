"""Test analysis controls and display state using synthetic result fields.

Ghost removal targets image-fixed contamination. The interpolation controls
apply to inverse compositional Gauss-Newton (IC-GN) optimization.
Each control is checked for its default, its link to the parameters, and its preset round trip.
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


def _strain_synth_results(n=4, rows=6, cols=6):
    from src.core.dic_engine import DICResult
    rng = np.random.default_rng(7)
    out = []
    for _ in range(n):
        u = rng.standard_normal((rows, cols)).astype(np.float32)
        v = rng.standard_normal((rows, cols)).astype(np.float32)
        out.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=rng.standard_normal((rows, cols)).astype(np.float32),
            eyy=rng.standard_normal((rows, cols)).astype(np.float32),
            exy=rng.standard_normal((rows, cols)).astype(np.float32),
            grid_x=np.tile(np.arange(cols, dtype=np.float32), (rows, 1)),
            grid_y=np.tile(np.arange(rows, dtype=np.float32).reshape(-1, 1), (1, cols)),
            backend="test"))
    return out


# ----------------------------------------------------------
# Preset persistence for ghost removal (preprocess_static_layer).
# ----------------------------------------------------------

def test_ghost_removal_checkbox_exists(main_window):
    assert hasattr(main_window, "_chk_ghost")
    assert main_window._chk_ghost.isChecked() is False


def test_ghost_removal_tooltip_discloses_intervention_and_validation_limit(
    main_window,
):
    tooltip = main_window._chk_ghost.toolTip()

    assert "カメラに固定された汚れや明るさのむら" in tooltip
    assert "試料の模様を変える場合があります" in tooltip
    assert "既知の変位で使用前後を比べてください" in tooltip
    assert "初期状態はOFF" in tooltip
    assert "検証300系列中2系列" not in tooltip
    assert main_window._chk_ghost.isChecked() is False


def test_ghost_removal_propagates_to_params(main_window):
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    main_window._chk_ghost.setChecked(True)
    p = main_window._build_current_params()
    assert p.preprocess_static_layer is True
    main_window._chk_ghost.setChecked(False)
    assert main_window._build_current_params().preprocess_static_layer is False


def test_ghost_removal_preset_roundtrip(main_window):
    """Check ghost-removal preset persistence; a missing key defaults to off."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    main_window._chk_ghost.setChecked(True)
    d = main_window._preset_dict()
    assert d["preprocess_static_layer"] is True
    main_window._chk_ghost.setChecked(False)
    main_window._apply_preset(d)
    assert main_window._chk_ghost.isChecked() is True
    main_window._apply_preset({})  # no key (legacy preset) -> OFF
    assert main_window._chk_ghost.isChecked() is False


# ----------------------------------------------------------
# GUI wiring for the IC-GN interpolation mode (icgn_interp).
# ----------------------------------------------------------

def test_icgn_interp_combo_exists(main_window):
    """The IC-GN interpolation combo exists and defaults to bspline5. The UI exposes two interpolation choices."""
    assert hasattr(main_window, "_combo_icgn_interp")
    combo = main_window._combo_icgn_interp
    assert combo.currentData() == "bspline5"
    datas = [combo.itemData(i) for i in range(combo.count())]
    assert datas == ["bspline5", "bspline3"]


def test_icgn_interp_propagates_to_params(main_window):
    """The combo selection propagates to _build_current_params().icgn_interp."""
    combo = main_window._combo_icgn_interp
    assert main_window._build_current_params().icgn_interp == "bspline5"
    idx = combo.findData("bspline3")
    assert idx >= 0
    combo.setCurrentIndex(idx)
    assert main_window._build_current_params().icgn_interp == "bspline3"
    combo.setCurrentIndex(combo.findData("bspline5"))
    assert main_window._build_current_params().icgn_interp == "bspline5"


def test_icgn_interp_preset_roundtrip(main_window):
    """icgn_interp round-trips through the preset. A legacy preset (no key) is bspline5."""
    combo = main_window._combo_icgn_interp
    combo.setCurrentIndex(combo.findData("bspline3"))
    d = main_window._preset_dict()
    assert d["icgn_interp"] == "bspline3"
    combo.setCurrentIndex(combo.findData("bspline5"))
    main_window._apply_preset(d)
    assert combo.currentData() == "bspline3"
    main_window._apply_preset({})  # no key (legacy preset) -> bspline5
    assert combo.currentData() == "bspline5"


def test_icgn_interp_hidden_state_follows_subpixel_method(main_window):
    """The IC-GN interpolation row is **shown** only when the subpixel method is IC-GN.

    The row is hidden rather than disabled, so offscreen tests judge its state
    via isHidden instead of isVisible."""
    combo_sp = main_window._combo_subpixel
    combo_ii = main_window._combo_icgn_interp
    assert combo_sp.currentData() == "parabola"  # default
    assert combo_ii.isHidden() is True
    combo_sp.setCurrentIndex(combo_sp.findData("icgn"))
    assert combo_ii.isHidden() is False
    combo_sp.setCurrentIndex(combo_sp.findData("gaussian"))
    assert combo_ii.isHidden() is True


# ----------------------------------------------------------
# GUI wiring for the IC-GN shape function (icgn_shape).
# ----------------------------------------------------------

def test_icgn_shape_combo_defaults_to_first_order(main_window):
    """The shape-function combo offers first and second order; first order is the default."""
    combo = main_window._combo_icgn_shape
    assert combo.currentData() == "affine"
    assert [combo.itemData(i) for i in range(combo.count())] == ["affine", "quadratic"]
    assert main_window._build_current_params().icgn_shape == "affine"
    combo.setCurrentIndex(combo.findData("quadratic"))
    assert main_window._build_current_params().icgn_shape == "quadratic"
    combo.setCurrentIndex(combo.findData("affine"))


def test_icgn_shape_preset_roundtrip_and_legacy_preset(main_window):
    """icgn_shape round-trips through the preset; a preset without the key is first order."""
    combo = main_window._combo_icgn_shape
    combo.setCurrentIndex(combo.findData("quadratic"))
    d = main_window._preset_dict()
    assert d["icgn_shape"] == "quadratic"
    combo.setCurrentIndex(combo.findData("affine"))
    main_window._apply_preset(d)
    assert combo.currentData() == "quadratic"
    main_window._apply_preset({})  # saved before the setting existed
    assert combo.currentData() == "affine"


def test_icgn_shape_row_follows_subpixel_method(main_window):
    """Like the interpolation row, the shape row is shown only for IC-GN."""
    combo_sp = main_window._combo_subpixel
    combo_shape = main_window._combo_icgn_shape
    assert combo_sp.currentData() == "parabola"
    assert combo_shape.isHidden() is True
    combo_sp.setCurrentIndex(combo_sp.findData("icgn"))
    assert combo_shape.isHidden() is False
    combo_sp.setCurrentIndex(combo_sp.findData("gaussian"))
    assert combo_shape.isHidden() is True
    combo_sp.setCurrentIndex(combo_sp.findData("parabola"))


# ----------------------------------------------------------
# GUI wiring for the strain source (strain_source).
# ----------------------------------------------------------

def test_strain_source_combo_exists(main_window):
    """The strain-source combo exists and defaults to grid. Choices are grid / icgn_affine."""
    assert hasattr(main_window, "_combo_strain_source")
    combo = main_window._combo_strain_source
    assert combo.currentData() == "grid"
    datas = [combo.itemData(i) for i in range(combo.count())]
    assert datas == ["grid", "icgn_affine"]


def test_strain_source_propagates_to_params(main_window):
    """The combo selection propagates to _build_current_params().strain_source (both paths)."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    subpixel = main_window._combo_subpixel
    subpixel.setCurrentIndex(subpixel.findData("icgn"))
    combo = main_window._combo_strain_source
    assert main_window._build_current_params().strain_source == "grid"
    idx = combo.findData("icgn_affine")
    assert idx >= 0
    combo.setCurrentIndex(idx)
    assert main_window._build_current_params().strain_source == "icgn_affine"


def test_strain_source_preset_roundtrip(main_window):
    """strain_source round-trips through the preset. A legacy preset (no key) is grid."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    subpixel = main_window._combo_subpixel
    subpixel.setCurrentIndex(subpixel.findData("icgn"))
    combo = main_window._combo_strain_source
    combo.setCurrentIndex(combo.findData("icgn_affine"))
    d = main_window._preset_dict()
    assert d["strain_source"] == "icgn_affine"
    combo.setCurrentIndex(combo.findData("grid"))
    main_window._apply_preset(d)
    assert combo.currentData() == "icgn_affine"
    main_window._apply_preset({})  # no key (legacy preset) -> grid
    assert combo.currentData() == "grid"


def test_strain_source_hidden_state_follows_subpixel_method(main_window):
    """The strain-source row is **shown** only when the subpixel method is IC-GN (judged via hidden state)."""
    from src.gui.ui_profile import UiProfile

    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    combo_sp = main_window._combo_subpixel
    combo_ss = main_window._combo_strain_source
    assert combo_sp.currentData() == "parabola"  # default
    assert combo_ss.isHidden() is True
    combo_sp.setCurrentIndex(combo_sp.findData("icgn"))
    assert combo_ss.isHidden() is False
    combo_sp.setCurrentIndex(combo_sp.findData("gaussian"))
    assert combo_ss.isHidden() is True


# ----------------------------------------------------------
# Strain-measure controls and preset persistence.
# ----------------------------------------------------------

def test_analysis_strain_measure_combo_exists_and_defaults_engineering(main_window):
    from src.core.dic_engine import STRAIN_MEASURE_ENGINEERING
    assert hasattr(main_window, "_combo_analysis_strain_measure")
    assert main_window._combo_analysis_strain_measure.currentData() == STRAIN_MEASURE_ENGINEERING


def test_analysis_strain_measure_bidirectional_sync(main_window):
    """Changing either strain-measure combo updates the other."""
    from src.core.dic_engine import (
        STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_GREEN_LAGRANGE)
    w = main_window
    ac, dc = w._combo_analysis_strain_measure, w._combo_strain_measure
    ac.setCurrentIndex(ac.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    assert dc.currentData() == STRAIN_MEASURE_GREEN_LAGRANGE
    assert w._strain_measure() == STRAIN_MEASURE_GREEN_LAGRANGE
    dc.setCurrentIndex(dc.findData(STRAIN_MEASURE_ENGINEERING))
    assert ac.currentData() == STRAIN_MEASURE_ENGINEERING


def test_analysis_strain_measure_preset_roundtrip(main_window):
    from src.core.dic_engine import (
        STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_GREEN_LAGRANGE)
    w = main_window
    ac = w._combo_analysis_strain_measure
    ac.setCurrentIndex(ac.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    d = w._preset_dict()
    assert d["strain_measure"] == STRAIN_MEASURE_GREEN_LAGRANGE
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_ENGINEERING))
    w._apply_preset(d)
    assert ac.currentData() == STRAIN_MEASURE_GREEN_LAGRANGE
    assert w._combo_strain_measure.currentData() == STRAIN_MEASURE_GREEN_LAGRANGE


# ----------------------------------------------------------
# Colorbar saturation indicator.
# ----------------------------------------------------------

def _type_cbar_range(main_window, lo, hi):
    """Types [lo, hi] into the colorbar boxes, which sets the shown field's range."""
    main_window._spin_cbar_min.setValue(lo)
    main_window._spin_cbar_max.setValue(hi)
    assert main_window._color_limit_overrides[
        main_window._selected_overlay_key()] == (lo, hi)


def test_saturation_indicator_flags_out_of_range(main_window):
    """Data outside a typed range gets a saturation warning on the range label; in-range data does not."""
    _type_cbar_range(main_window, -0.01, 0.01)
    # out of range (max=0.05 > 0.01) -> saturated
    data_out = np.array([[-0.005, 0.05], [0.0, 0.008]], dtype=np.float32)
    main_window._update_stats_label(data_out)
    assert "飽和" in main_window._lbl_stats.text() or "saturated" in main_window._lbl_stats.text()
    from src.gui import theme
    assert theme.c("status_error") in main_window._lbl_stats.styleSheet()
    # within range (all within [-0.01, 0.01]) -> not saturated
    data_in = np.array([[-0.005, 0.009], [0.0, 0.008]], dtype=np.float32)
    main_window._update_stats_label(data_in)
    assert "飽和" not in main_window._lbl_stats.text()
    assert "saturated" not in main_window._lbl_stats.text()


# ----------------------------------------------------------
# Persistence of multiple point markers.
# ----------------------------------------------------------

def test_subset_pins_preset_roundtrip(main_window):
    """Multiple pins and the active index round-trip through the preset."""
    vp = main_window._viewport
    # set_pins retains values even before the grid is initialized (out-of-range ones are pruned the next time picking is enabled)
    vp.set_pins([(1, 2), (3, 4), (0, 0)], active=1)
    d = main_window._preset_dict()
    assert d["subset_pins"] == [[1, 2], [3, 4], [0, 0]]
    assert d["subset_active_pin"] == 1
    # clear once, then restore
    vp.clear_pinned_subset()
    assert vp.pins() == []
    main_window._apply_preset(d)
    assert vp.pins() == [(1, 2), (3, 4), (0, 0)]
    assert vp.active_pin_index() == 1


def test_subset_pins_absent_key_leaves_pins(main_window):
    """A legacy preset missing subset_pins keeps valid pins on loaded results."""
    result = _strain_synth_results(n=1, rows=4, cols=4)[0]
    main_window._results = [result]
    main_window._current_result = result
    vp = main_window._viewport
    vp.set_pins([(2, 2)], active=0)
    main_window._apply_preset({})  # no subset_pins key
    assert vp.pins() == [(2, 2)]


def test_subset_pins_survive_first_project_style_preset_application(main_window):
    """Overlay signals during an initial load must not erase saved pins."""

    main_window._thread = None
    main_window._results = []
    main_window._current_result = None
    vp = main_window._viewport
    vp.clear_pinned_subset()
    exx_index = main_window._combo_overlay.findData("exx")
    u_index = main_window._combo_overlay.findData("u")
    assert exx_index >= 0 and u_index >= 0
    main_window._combo_overlay.setCurrentIndex(exx_index)
    preset = main_window._preset_dict()
    preset.update({
        "overlay_field": "u",
        "subset_pins": [[1, 2], [3, 4]],
        "subset_active_pin": 1,
    })

    assert main_window._apply_preset(preset) is True
    assert vp.pins() == [(1, 2), (3, 4)]
    assert vp.active_pin_index() == 1
