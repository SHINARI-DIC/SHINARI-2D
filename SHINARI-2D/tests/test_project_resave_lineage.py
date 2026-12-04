"""Resaving an older project keeps the analysis lineage it was saved with.

A project saved before an analysis setting existed has no key for it. Its
lineage must not take that setting from the current controls: the run used
the default the reader assumes for a missing key.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile
from src.gui.batch_panel import dic_parameters_from_preset
from src.gui.ui_profile import UiProfile


def _result() -> DICResult:
    grid_x, grid_y = np.meshgrid(np.arange(3, dtype=np.float32) * 6.0 + 20.0,
                                 np.arange(3, dtype=np.float32) * 6.0 + 30.0)
    zero = np.zeros((3, 3), dtype=np.float32)
    return DICResult(
        displacements=np.zeros((3, 3, 2), dtype=np.float32),
        correlation=np.full((3, 3), 0.98, dtype=np.float32),
        exx=zero.copy(), eyy=zero.copy(), exy=zero.copy(),
        grid_x=grid_x, grid_y=grid_y, backend="OpenCV/TplMatch",
    )


def test_resave_of_an_older_project_does_not_add_progressive_analysis(
    main_window, tmp_path,
):
    w = main_window
    # An older project: no progressive_subset, no icgn_shape key.
    old_preset = {"method": "TplMatch", "subset_size": 21, "step_size": 10,
                  "search_range": 15, "subpixel_method": "parabola"}
    path = ProjectFile.save(str(tmp_path / "old.dicproj"), preset=old_preset,
                            results=[_result(), _result()])
    project = ProjectFile.load(str(path))
    w._analysis_params = dic_parameters_from_preset(project.preset)
    w._analysis_preset_snapshot = project.preset
    w._results = project.results

    # The user then prepares a different next analysis without running it.
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._progressive_subset_panel.enabled_checkbox.setChecked(True)
    w._combo_icgn_shape.setCurrentIndex(w._combo_icgn_shape.findData("quadratic"))

    preset = w._project_preset_dict()
    assert "progressive_subset" not in preset
    assert "icgn_shape" not in preset
    params = dic_parameters_from_preset(preset, include_research_features=True)
    assert "progressive_subset" not in params.extra
    assert params.icgn_shape == "affine"
    # Settings the old project recorded still come from its snapshot.
    assert preset["subset_size"] == 21 and preset["method"] == "TplMatch"
    # The settings for the next analysis stay on screen.
    assert w._progressive_subset_panel.enabled_checkbox.isChecked()


def test_resave_of_a_current_project_keeps_its_recorded_settings(main_window):
    w = main_window
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._progressive_subset_panel.enabled_checkbox.setChecked(True)
    snapshot = w._preset_dict()
    w._analysis_preset_snapshot = snapshot
    w._results = [_result(), _result()]
    w._progressive_subset_panel.enabled_checkbox.setChecked(False)
    preset = w._project_preset_dict()
    assert preset["progressive_subset"] == snapshot["progressive_subset"]
    assert preset["icgn_shape"] == snapshot["icgn_shape"]
