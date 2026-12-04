"""A project saved with even Hampel/median windows keeps its filter results.

Older versions accepted even windows in these fields; the filter ran them as
the next odd window. The fields now move an even window to the next odd one,
so the saved filter result must still match the restored settings.
"""
from __future__ import annotations

import numpy as np

from src.core.io_handler import ProjectFile
from src.gui.app_window import _odd_filter_windows_key
from src.gui.ui_profile import UiProfile
from tests.test_display_correction_independence import (  # noqa: F401
    display_window, _results, _state,
)


def test_odd_filter_windows_key_moves_only_the_two_windows():
    key = (True, False, True, 8, 3.0, True, 6, True, 4, False, 1.0, False, 100.0, 4)
    assert _odd_filter_windows_key(key) == (
        True, False, True, 9, 3.0, True, 7, True, 4, False, 1.0, False, 100.0, 4)
    odd = (True, False, True, 7, 3.0, True, 5, True, 4, False, 1.0, False, 100.0, 4)
    assert _odd_filter_windows_key(odd) == odd
    assert _odd_filter_windows_key(()) == ()


def test_project_with_even_windows_restores_its_filter_results(
        display_window, tmp_path):
    window, _ = display_window
    window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    _state(window, False, True)
    results = _results()
    window._results = results
    window._results_generation += 1
    preset = window._preset_dict()
    preset["tf_hampel_window"] = 8
    preset["tf_median_window"] = 6
    saved_key = list(window._temporal_filter_params().cache_key())
    saved_key[3] = 8
    saved_key[6] = 6
    correction = window._correction_params()
    path = tmp_path / "even_windows.dicproj"
    ProjectFile.save(
        str(path), preset=preset, results=results,
        reference_frame=np.zeros((64, 64, 3), dtype=np.uint8),
        tfilter_results=_results(),
        tfilter_meta={
            "params_key": saved_key,
            "correction_key": [
                bool(correction.enabled), float(correction.outlier_threshold),
                int(correction.polyfit_window), int(correction.polyfit_degree),
                str(correction.mode),
            ],
            "worker_context": window._tfilter_provenance_now(),
        })

    window._loading_project_path = str(path)
    window._on_project_loaded(ProjectFile.load(str(path)))

    assert window._spin_tf_hampel_w.value() == 9
    assert window._spin_tf_median_w.value() == 7
    assert window._tfilter_cache is not None
    assert window._tfilter_cache_valid()
    status = window._lbl_tfilter_status.text()
    assert "適用済み" in status
    assert "再計算が必要" not in status
