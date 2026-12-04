"""Check batch ROI selection and transfer of selected GUI preset fields.

Tests compare settings and preset dictionaries; no batch CSV is written.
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
# Batch analysis region reflects the preset.
# ----------------------------------------------------------

def test_batch_panel_roi_provider_used(app):
    """roi_provider is called and used as the ROI for the batch run."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    called = []

    def my_roi_provider():
        called.append(True)
        return (100, 200, 300, 400)

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        roi_provider=my_roi_provider,
    )
    # without an override, goes through the provider
    roi = panel._resolve_roi()
    assert called == [True]
    assert roi == (100, 200, 300, 400)
    panel.deleteLater()


def test_batch_panel_roi_none_when_no_provider(app):
    """If roi_provider is None, _resolve_roi returns None (= analyze the full image)."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(params_provider=lambda: DICParameters())
    assert panel._resolve_roi() is None
    panel.deleteLater()


def test_batch_panel_roi_from_override_preset(app):
    """Respects roi_enabled / roi from the override preset."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        # the provider returns (1,2,3,4), but the override takes priority
        roi_provider=lambda: (1, 2, 3, 4),
    )

    # roi_enabled=True
    panel._override_preset = {
        "roi_enabled": True,
        "roi": [50, 60, 200, 300],
    }
    assert panel._resolve_roi() == (50, 60, 200, 300)

    # roi_enabled=False -> None (the provider is also ignored)
    panel._override_preset = {
        "roi_enabled": False,
        "roi": [50, 60, 200, 300],
    }
    assert panel._resolve_roi() is None

    # invalid ROI (width 0) -> None
    panel._override_preset = {
        "roi_enabled": True,
        "roi": [10, 10, 0, 100],
    }
    assert panel._resolve_roi() is None
    panel.deleteLater()


def test_batch_thread_accepts_roi():
    """BatchAnalysisThread accepts a roi parameter."""
    from src.gui.batch_panel import BatchAnalysisThread
    import inspect
    sig = inspect.signature(BatchAnalysisThread.__init__)
    assert 'roi' in sig.parameters
    # The default ROI is None (full image).
    assert sig.parameters['roi'].default is None


def test_build_dicproj_preset_includes_roi():
    """_build_dicproj_preset includes roi in the preset (when saving .dicproj)."""
    from src.gui.batch_panel import _build_dicproj_preset

    # roi=None → roi_enabled=False, roi=[0,0,0,0]
    p1 = _build_dicproj_preset(
        params_dict={"method": "TplMatch", "subset_size": 21},
        job_dict={"fps": 30.0, "start_frame": 0, "end_frame": 100, "step": 1},
        roi=None,
    )
    assert p1["roi_enabled"] is False
    assert p1["roi"] == [0, 0, 0, 0]

    # roi=(x,y,w,h) -> roi_enabled=True, filled with the real values
    p2 = _build_dicproj_preset(
        params_dict={"method": "TplMatch", "subset_size": 21},
        job_dict={"fps": 30.0, "start_frame": 0, "end_frame": 100, "step": 1},
        roi=(11, 22, 333, 444),
    )
    assert p2["roi_enabled"] is True
    assert p2["roi"] == [11, 22, 333, 444]


def test_subprocess_worker_accepts_roi():
    """_run_one_job_in_subprocess's signature has a roi argument."""
    from src.gui.batch_panel import _run_one_job_in_subprocess
    import inspect
    sig = inspect.signature(_run_one_job_in_subprocess)
    assert 'roi' in sig.parameters


# ----------------------------------------------------------
# Selected GUI fields and batch preset dictionaries preserve their values.
# ----------------------------------------------------------

def test_build_current_params_propagates_selected_dic_fields(main_window):
    """Check the listed GUI parameter values in Lab Mode."""
    from src.gui.ui_profile import UiProfile

    # Lab Mode exposes the additional DIC controls used in this test.
    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    # change the standalone tab's spin values away from their defaults
    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(20)
    # Sequential-reference transport remains supported with IC-GN.
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    main_window._chk_update_ref.setChecked(True)
    main_window._spin_disp_smooth.setValue(2.5)
    main_window._spin_n_elx.setValue(15)
    main_window._spin_n_ely.setValue(12)
    main_window._spin_bspline.setValue(4)
    main_window._spin_seed.setValue(31)
    main_window._spin_mudic_tol.setValue(1e-7)
    main_window._spin_mudic_max_iter.setValue(80)

    p = main_window._build_current_params()
    assert p.subset_size == 33
    assert p.step_size == 7
    assert p.search_range == 20
    assert p.update_reference is True
    assert p.displacement_smoothing_sigma == 2.5
    assert p.n_elements_x == 15
    assert p.n_elements_y == 12
    assert p.b_spline_order == 4
    assert p.mudic_seed == 31
    assert p.mudic_tol == 1e-7
    assert p.mudic_max_iter == 80


def test_batch_panel_extra_preset_from_provider(app):
    """correction/incompressibility/temporal-filter/scale are picked up via preset_provider."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    full_preset = {
    "subset_size": 21,  # this kind of key is not included in extra
        "scale_mm_per_px": 0.123,
        "correction_enabled": True,
        "correction_threshold": 1.5,
        "correction_window": 7,
        "correction_degree": 3,
        "correction_mode": "all_points",
        "incompressibility_enabled": True,
        "incompressibility_formula": "ezz_eq_minus_exx_plus_eyy",
        "tf_detrend_on": True,
        "tf_hampel_on": True,
        "tf_hampel_window": 11,
        "tf_hampel_n_sigma": 3.5,
        "tf_median_on": False,
        "tf_median_window": 5,
        "tf_ma_on": False,
        "tf_ma_window": 5,
        "tf_hp_on": True,
        "tf_hp_hz": 1.5,
        "tf_lp_on": False,
        "tf_lp_hz": 200.0,
    }
    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        preset_provider=lambda: full_preset,
    )
    extra = panel._resolve_extra_preset()
    # subset_size, which is not part of extra, is excluded
    assert "subset_size" not in extra
    # correction keys are included
    assert extra["correction_enabled"] is True
    assert extra["correction_threshold"] == 1.5
    # incompressibility
    assert extra["incompressibility_enabled"] is True
    # temporal filter
    assert extra["tf_hampel_window"] == 11
    assert extra["tf_lp_hz"] == 200.0
    assert not {"tf_detrend_on", "tf_hp_on", "tf_hp_hz"}.intersection(extra)
    # scale
    assert extra["scale_mm_per_px"] == 0.123
    panel.deleteLater()


def test_batch_panel_extra_preset_from_override(app):
    """When an override preset is given, the override takes priority over the provider."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        preset_provider=lambda: {
            "correction_enabled": False,
            "scale_mm_per_px": 0.0,
        },
    )
    panel._override_preset = {
        "correction_enabled": True,
        "correction_threshold": 99.9,
        "scale_mm_per_px": 0.5,
    }
    extra = panel._resolve_extra_preset()
    # the override's values are adopted
    assert extra["correction_enabled"] is True
    assert extra["correction_threshold"] == 99.9
    assert extra["scale_mm_per_px"] == 0.5
    panel.deleteLater()


def test_build_dicproj_preset_with_extra_fields():
    """_build_dicproj_preset merges in extra_preset."""
    from src.gui.batch_panel import _build_dicproj_preset

    p = _build_dicproj_preset(
        params_dict={"method": "TplMatch", "subset_size": 21},
        job_dict={"fps": 30.0, "start_frame": 0, "end_frame": 100, "step": 1},
        roi=(10, 20, 100, 80),
        extra_preset={
            "scale_mm_per_px": 0.05,
            "overlay_field": "u",
            "overlay_colormap": "viridis",
            "correction_enabled": True,
            "correction_threshold": 1.0,
            "incompressibility_enabled": True,
            "tf_hampel_on": True,
            "tf_hampel_window": 9,
            "tf_hp_on": True,
            "tf_hp_hz": 2.0,
            "tf_lp_on": True,
            "tf_lp_hz": 20.0,
            # unknown keys are ignored (keys not in BATCH_EXTRA_PRESET_KEYS)
            "unknown_key": "should be ignored",
        },
    )
    # flowed in from extra
    assert p["scale_mm_per_px"] == 0.05
    assert p["overlay_field"] == "u"
    assert p["overlay_colormap"] == "viridis"
    assert p["correction_enabled"] is True
    assert p["correction_threshold"] == 1.0
    assert p["incompressibility_enabled"] is True
    assert p["tf_hampel_on"] is True
    assert p["tf_hampel_window"] == 9
    assert p["tf_lp_on"] is True
    assert p["tf_lp_hz"] == 20.0
    assert not {"tf_detrend_on", "tf_hp_on", "tf_hp_hz"}.intersection(p)
    # unknown keys are not included
    assert "unknown_key" not in p
    # ROI is correct via the argument
    assert p["roi_enabled"] is True
    assert p["roi"] == [10, 20, 100, 80]


def test_batch_thread_accepts_extra_preset():
    """BatchAnalysisThread accepts an extra_preset parameter."""
    from src.gui.batch_panel import BatchAnalysisThread
    import inspect
    sig = inspect.signature(BatchAnalysisThread.__init__)
    assert 'extra_preset' in sig.parameters
    assert sig.parameters['extra_preset'].default is None
