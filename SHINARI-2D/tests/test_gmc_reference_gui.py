"""GMC is an independent GUI choice across supported reference strategies."""
from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea

from src.core.dic_engine import DICParameters
from src.core.io_handler import ProjectFile
from src.gui.batch_panel import (
    BatchAnalysisPanel,
    _build_dicproj_preset,
    _params_to_picklable_dict,
    dic_parameters_from_preset,
)
from src.gui.ui_profile import UiProfile


_SUPPORTED = [
    (method, reference, gmc)
    for method, references in (
        ("TplMatch", ("fixed", "sequential", "carryover")),
    )
    for reference, gmc in product(references, (False, True))
]


def _select(window, method, reference, gmc):
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._combo_method.setCurrentIndex(window._combo_method.findData(method))
    # Sequential IC-GN and fixed/carry-over peak fitting are supported.
    subpixel = "icgn" if reference == "sequential" else "parabola"
    window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData(subpixel))
    window._chk_update_ref.setChecked(reference == "sequential")
    window._chk_carryover.setChecked(reference == "carryover")
    window._chk_global_motion.setChecked(gmc)


def _assert_flags(value, reference, gmc):
    """``reference`` "adaptive" is the engine's dormant path, not a GUI choice."""
    if isinstance(value, dict):
        read = value.__getitem__
        # GUI presets no longer write the retired flag; batch projects write it OFF.
        adaptive = value.get("adaptive_reference", False)
    else:
        read = lambda key: getattr(value, key)
        adaptive = value.adaptive_reference
    assert read("update_reference") is (reference == "sequential")
    assert read("fixed_reference_carryover") is (reference == "carryover")
    assert adaptive is (reference == "adaptive")
    assert read("global_motion_comp") is gmc


@pytest.mark.parametrize("method,reference,gmc", _SUPPORTED)
def test_supported_choices_survive_gui_preset_and_batch_roundtrip(
    main_window, method, reference, gmc,
):
    _select(main_window, method, reference, gmc)
    _assert_flags(main_window._build_current_params(), reference, gmc)
    preset = main_window._preset_dict()
    _assert_flags(preset, reference, gmc)
    _select(main_window, "TplMatch", "fixed", False)
    assert main_window._apply_preset(preset)
    _assert_flags(main_window._build_current_params(), reference, gmc)
    assert main_window._build_current_params().method == method

    batch = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=preset,
        _research_features_enabled=lambda: True,
    ))
    _assert_flags(batch, reference, gmc)
    assert batch.method == method
    transferred = _params_to_picklable_dict(batch)
    _assert_flags(DICParameters(**transferred), reference, gmc)
    saved = _build_dicproj_preset(
        transferred, {"start_frame": 0, "end_frame": 3, "step": 1},
    )
    _assert_flags(saved, reference, gmc)
    _assert_flags(dic_parameters_from_preset(saved), reference, gmc)


@pytest.mark.parametrize("reference", ["sequential", "carryover"])
def test_combined_flags_survive_saved_project(main_window, tmp_path, reference):
    _select(main_window, "TplMatch", reference, True)
    path = tmp_path / "combined.dicproj"
    ProjectFile.save(
        str(path), preset=main_window._preset_dict(), results=[],
        source_path=str(tmp_path / "frames"), source_mode="folder",
        reference_frame=np.zeros((16, 16), np.uint8),
    )
    restored = ProjectFile.load(str(path))
    _select(main_window, "TplMatch", "fixed", False)
    assert main_window._apply_preset(restored.preset)
    _assert_flags(main_window._build_current_params(), reference, True)


def test_click_order_does_not_change_gmc_when_reference_changes(main_window):
    _select(main_window, "TplMatch", "fixed", True)
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    for reference in ("sequential", "carryover", "sequential"):
        control = (main_window._chk_update_ref if reference == "sequential"
                   else main_window._chk_carryover)
        control.setChecked(True)
        _assert_flags(main_window._build_current_params(), reference, True)
        main_window._chk_global_motion.setChecked(False)
        _assert_flags(main_window._build_current_params(), reference, False)
        main_window._chk_global_motion.setChecked(True)
        _assert_flags(main_window._build_current_params(), reference, True)


def test_standard_profile_keeps_carryover_while_gating_hidden_gmc(main_window):
    _select(main_window, "TplMatch", "carryover", True)
    main_window._apply_ui_profile_from_shell(UiProfile.STANDARD)
    _assert_flags(main_window._build_current_params(), "carryover", False)
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    _assert_flags(main_window._build_current_params(), "carryover", True)


@pytest.mark.parametrize("flag", ["adaptive_reference", "fixed_reference_carryover"])
def test_legacy_reference_conflict_keeps_carryover_and_independent_gmc(main_window, flag):
    main_window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert main_window._apply_preset({
        "method": "TplMatch", "update_reference": True,
        flag: True, "global_motion_comp": True,
    })
    # A saved adaptive update (retired) loads as carry-over and keeps its precedence.
    assert main_window._last_preset_legacy_adaptive is (flag == "adaptive_reference")
    _assert_flags(main_window._build_current_params(), "carryover", True)


def test_tracking_choices_are_reachable_at_820_by_620(main_window, app):
    _select(main_window, "TplMatch", "carryover", True)
    main_window._combo_subpixel.setCurrentIndex(main_window._combo_subpixel.findData("icgn"))
    main_window.resize(820, 620)
    main_window.show()
    main_window._main_splitter.setSizes([270, 550])
    main_window._tabs_panel.setCurrentIndex(2)
    app.processEvents()
    assert (main_window.width(), main_window.height()) == (820, 620)
    scroll = main_window._tabs_panel.widget(2)
    assert isinstance(scroll, QScrollArea)
    assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert scroll.horizontalScrollBar().maximum() == 0
    for control in (main_window._chk_update_ref, main_window._chk_global_motion,
                    main_window._chk_carryover):
        scroll.ensureWidgetVisible(control)
        app.processEvents()
        assert control.isVisible()
        assert control.isEnabled()
        rect = control.rect()
        rect.moveTopLeft(control.mapTo(scroll.viewport(), rect.topLeft()))
        assert scroll.viewport().rect().contains(rect)
    assert not main_window.grab().isNull()

# "adaptive" stays as the engine's dormant path; "carryover" is the GUI choice.
# Carry-over keeps a fixed reference, so its maps are requested without status.
@pytest.mark.parametrize("reference", ["sequential", "adaptive", "carryover"])
@pytest.mark.parametrize("route", ["single", "batch"])
def test_combined_entry_points_preserve_prepass_acceptance(
    app, tmp_path, monkeypatch, reference, route,
):
    """Both accepted and rejected tracking estimates reach the serial engine."""
    import cv2
    from src.core import global_motion_sequence
    from src.core.dic_engine import DICEngine
    from src.core.global_motion import GlobalMotionEstimate
    from src.core.io_handler import ImageLoader
    from src.gui import app_window
    from src.gui.batch_panel import _iter_cpu_batch_results, _prepare_batch_reference

    rng = np.random.default_rng(202610211)
    image = cv2.GaussianBlur(rng.integers(0, 256, (96, 128), np.uint8), (5, 5), 0.9)
    source = tmp_path / "frames"
    source.mkdir()
    estimates = []
    for index in range(4):
        transform = np.array([[1, 0, 3 * index], [0, 1, 0]], dtype=np.float64)
        assert cv2.imwrite(str(source / f"{index:03}.png"), cv2.warpAffine(
            image, transform, (128, 96), flags=cv2.INTER_CUBIC))
        estimates.append(GlobalMotionEstimate(transform, accepted=index != 2))

    prep_calls = []
    def prepare(*_args, **kwargs):
        prep_calls.append(kwargs)
        return estimates
    monkeypatch.setattr(global_motion_sequence, "prepare_global_motion", prepare)
    received = []
    class RecordingEngine(DICEngine):
        def process_frame(self, frame, **kwargs):
            received.append(kwargs.get("global_motion_transform"))
            return super().process_frame(frame, **kwargs)

    params = DICParameters(
        subset_size=15, step_size=22, search_range=10, n_workers=1,
        subpixel_method="icgn" if reference == "sequential" else "parabola",
        update_reference=reference == "sequential",
        adaptive_reference=reference == "adaptive",
        fixed_reference_carryover=reference == "carryover", global_motion_comp=True,
    )
    assert params.global_motion_comp
    _assert_flags(params, reference, True)
    loader = ImageLoader.from_folder(str(source))
    try:
        if route == "single":
            monkeypatch.setattr(app_window, "DICEngine", RecordingEngine)
            thread = app_window.AnalysisThread(loader, params, roi=(25, 20, 60, 55))
            errors, completed = [], []
            thread.error.connect(errors.append)
            thread.analysis_done.connect(completed.append)
            thread.run()
            assert errors == []
            assert completed == [True]
            assert len(thread.results) == 3
        else:
            ref, frames, start = _prepare_batch_reference(loader, None)
            outputs = list(_iter_cpu_batch_results(
                ref, (25, 20, 60, 55), params, frames, expected=3,
                start_at=start, job_start=0, job_step=1, source=str(source),
                is_cancelled=lambda: False, loader=loader,
                budget={"frame_workers": 2, "subset_threads": 1,
                        "memory_budget_bytes": 64 * 1024 ** 2},
                engine_factory=RecordingEngine,
            ))
            assert len(outputs) == 3
        assert len(prep_calls) == 1
        # Only reference updates must tell a held prediction from a new track.
        assert prep_calls[0].get("include_status", False) is (reference != "carryover")
        assert len(received) == 3
        assert all(actual is expected for actual, expected in zip(received, estimates[1:]))
        assert [item.accepted for item in received] == [True, False, True]
    finally:
        loader.close()
