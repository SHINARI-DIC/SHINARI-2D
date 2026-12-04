"""Test GUI restoration, strain caches, and project-save state.
Constructed project data and intercepted workers exercise settings preservation,
cache reuse, save requests, and close guards.
"""

import json
import os
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader, ResultExporter
from src.gui.app_window import MainWindow, METHOD_LABELS, OVERLAY_LABELS
from src.gui.ui_profile import UiProfile
from src.i18n import tr


# ----------------------------------------------------------
# Restored strain caches and measure selection
# ----------------------------------------------------------

def _strain_synth_results(n=4, rows=6, cols=6):
    """Construct results with fixed-seed displacement and strain arrays."""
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


def test_stored_icgn_gradients_keep_their_footprint_and_filter_cache(main_window):
    w = main_window
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    w._chk_carryover.setChecked(True)
    w._combo_subpixel.setCurrentIndex(w._combo_subpixel.findData("icgn"))
    w._combo_strain_source.setCurrentIndex(w._combo_strain_source.findData("icgn_affine"))
    raw = _strain_synth_results(n=1)[0]
    raw.strain_from_affine = True
    for name in ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy"):
        setattr(raw, name, raw.exx.copy())
    w._analysis_params = DICParameters(subset_size=31, step_size=8, subpixel_method="icgn",
                                       strain_source="icgn_affine")
    w._results = [raw]
    w._combo_strain_source.setCurrentIndex(w._combo_strain_source.findData("grid"))
    assert w._preset_dict()["strain_source"] == "grid"
    assert "31" in w._lbl_vsg.text()
    correction_key = w._corrected_dialog_cache_key(w._results)
    filter_key = w._tfilter_cache_key_now()
    integration_key = w._temporal_integration_provenance_now()
    w._spin_disp_smooth.setValue(1.5)
    w._spin_strain_window.setValue(5)
    w._chk_disp_reg.setChecked(True)
    assert w._strain_measure_params() == (8, 0, 1, 0)
    assert not w._strain_recompute_required("engineering")
    assert w._strain_recompute_required("green_lagrange")
    assert w._apply_strain_measure(raw) is raw
    assert correction_key == w._corrected_dialog_cache_key(w._results)
    assert filter_key == w._tfilter_cache_key_now()
    assert integration_key != w._temporal_integration_provenance_now()
    old = dict(w._tfilter_provenance_now(), displacement_smoothing_sigma=1.5, strain_window=5)
    assert w._tfilter_provenance_matches({"worker_context": old})
    temporal = _strain_synth_results(n=1)[0]
    assert w._strain_measure_params(temporal)[1:3] == (1.5, 5)
    w._ui_profile_actions[UiProfile.STANDARD].trigger()
    assert w._strain_measure_params() == (8, 0, 1, 0)
    assert "31" in w._lbl_vsg.text()


def test_loaded_strain_cache_takes_precedence(main_window, monkeypatch):
    """If _loaded_strain_cache has a seed, _apply_strain_measure does not recompute."""
    from src.gui import app_window as aw
    from src.core.dic_engine import DICResult, STRAIN_MEASURE_GREEN_LAGRANGE
    w = main_window
    res = _strain_synth_results(1)[0]
    idx = w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE)
    w._combo_strain_measure.setCurrentIndex(idx)
    measure = w._strain_measure()
    sig = w._strain_measure_params()
    sentinel = DICResult(
        displacements=res.displacements, correlation=res.correlation,
        exx=np.full((6, 6), 9.0, np.float32), eyy=res.eyy, exy=res.exy,
        grid_x=res.grid_x, grid_y=res.grid_y, backend="seed")
    w._loaded_strain_cache[(id(res), measure, sig)] = sentinel
    calls = []
    monkeypatch.setattr(aw, "recompute_result_strain_measure",
                        lambda *a, **k: calls.append(1))
    out = w._apply_strain_measure(res)
    assert out is sentinel
    assert calls == []


def test_finite_strain_seed_skips_recompute_after_load(main_window, monkeypatch, tmp_path):
    """Check reuse of restored strain cache during subsequent measure application."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE
    from src.core.io_handler import ProjectData
    w = main_window
    raw = _strain_synth_results(4)
    idx = w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE)
    w._combo_strain_measure.setCurrentIndex(idx)
    measure = w._strain_measure()
    sig = w._strain_measure_params()
    strain_res = [aw.recompute_result_strain_measure(
        r, measure, step=sig[0], displacement_smoothing_sigma=sig[1],
        strain_window=sig[2], disp_reg_lambda=sig[3]) for r in raw]
    data = ProjectData(
        preset=w._preset_dict(), results=raw,
        strain_results=strain_res,
        strain_meta={"measure": measure, "params_key": list(sig),
                     "n_frames": len(raw), "fields": ["exx", "eyy", "exy"],
                     "dtype": "float32"})
    w._loading_project_path = str(tmp_path / "x.dicproj")
    w._on_project_loaded(data)
    # Check measure application after ProjectData restoration.
    calls = []
    orig = aw.recompute_result_strain_measure
    monkeypatch.setattr(aw, "recompute_result_strain_measure",
                        lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    for r in w._results:
        w._apply_strain_measure(r)
    assert calls == [], "restored strain cache must avoid subsequent recomputation"


def test_finite_strain_seed_discarded_on_measure_mismatch(main_window, monkeypatch, tmp_path):
    """Check an empty restored strain cache when saved and selected measures differ."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_TRUE
    from src.core.io_handler import ProjectData
    w = main_window
    raw = _strain_synth_results(3)
    # Construct Green-Lagrange cache metadata with a logarithmic-strain preset.
    g_idx = w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE)
    w._combo_strain_measure.setCurrentIndex(g_idx)
    sig = w._strain_measure_params()
    strain_res = [aw.recompute_result_strain_measure(
        r, STRAIN_MEASURE_GREEN_LAGRANGE, step=sig[0],
        displacement_smoothing_sigma=sig[1], strain_window=sig[2],
        disp_reg_lambda=sig[3]) for r in raw]
    preset = w._preset_dict()
    preset["strain_measure"] = STRAIN_MEASURE_TRUE   # set the post-restore current value to true
    data = ProjectData(
        preset=preset, results=raw, strain_results=strain_res,
        strain_meta={"measure": STRAIN_MEASURE_GREEN_LAGRANGE, "params_key": list(sig),
                     "n_frames": len(raw)})
    w._loading_project_path = str(tmp_path / "y.dicproj")
    w._on_project_loaded(data)
    assert w._loaded_strain_cache == {}, "a measure mismatch must not seed the cache"


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        (
            {
                "method": "muDIC",
                "update_reference": True,
                "displacement_smoothing_sigma": 1.25,
                "preprocess_static_layer": True,
                "n_elements_x": 12,
                "n_elements_y": 13,
                "b_spline_order": 3,
                "analysis_strain_measure": "green_lagrange",
                "strain_measure": "engineering",
                "gpu_execution_mode": "required",
            },
            {
                "method": "muDIC",
                "update_reference": True,
                "displacement_smoothing_sigma": 1.25,
                "preprocess_static_layer": True,
                "n_elements_x": 12,
                "n_elements_y": 13,
                "strain_measure": "green_lagrange",
                "gpu_execution_mode": "required",
            },
        ),
        (
            {
                "method": "TplMatch",
                "subpixel_method": "icgn",
                "icgn_interp": "bspline5",
                "strain_source": "icgn_affine",
                "displacement_smoothing_sigma": 0.75,
                "preprocess_static_layer": True,
                "analysis_strain_measure": "true",
                "strain_measure": "engineering",
            },
            {
                "method": "TplMatch",
                "subpixel_method": "icgn",
                "icgn_interp": "bspline5",
                "strain_source": "icgn_affine",
                "displacement_smoothing_sigma": 0.75,
                "preprocess_static_layer": True,
                "strain_measure": "true",
            },
        ),
    ],
)
def test_standard_mode_project_load_preserves_saved_analysis_provenance(
    main_window, tmp_path, saved, expected,
):
    """Restore saved analysis fields while retaining the Standard UI profile."""

    from src.core.io_handler import ProjectData

    w = main_window
    w._apply_ui_profile_from_shell(UiProfile.STANDARD)
    preset = w._preset_dict()
    preset.update(saved)
    results = _strain_synth_results(1)
    data = ProjectData(preset=preset, results=results)
    w._loading_project_path = str(tmp_path / "lab-result.dicproj")

    w._on_project_loaded(data)

    # Check Standard-profile defaults for a new analysis.
    assert w._ui_profile_policy.profile is UiProfile.STANDARD
    assert w._build_current_params().method == "TplMatch"
    assert w._build_current_params().update_reference is False
    assert w._build_current_params().displacement_smoothing_sigma == 0.0
    assert w._build_current_params().preprocess_static_layer is False
    assert w._build_current_params().strain_source == "grid"

    # Check recorded analysis settings from the supplied project data.
    params = w._analysis_params
    assert params is not None
    for name, value in expected.items():
        if name == "strain_measure":
            assert params.extra.get("strain_measure") == value
        elif name == "gpu_execution_mode":
            assert params.extra["gpu_execution"]["mode"] == value
        else:
            assert getattr(params, name) == value

    resaved = w._project_preset_dict()
    assert resaved["method"] == saved["method"]
    assert resaved["preprocess_static_layer"] is True
    assert resaved["analysis_strain_measure"] == saved[
        "analysis_strain_measure"
    ]
    if saved["method"] == "muDIC":
        results[0].correlation[:] = np.nan
        w._update_quality_summary(results[0])
        assert w._lbl_quality_summary.text() == tr(
            "相関: このmuDIC解析結果には点ごとの相関値がありません")


def test_project_reopens_distinct_analysis_and_display_regularization(main_window, tmp_path):
    from src.core.io_handler import ProjectFile

    window = main_window
    analysis_lambda, display_lambda = 600.0, 37.123456789
    preset = window._preset_dict()
    preset.update(method="TplMatch", step_size=4, disp_reg_enabled=True,
                  disp_reg_lambda=analysis_lambda, post_analysis_strain_params={
                      "disp_reg_enabled": True, "disp_reg_lambda": display_lambda,
                  })
    path = tmp_path / "existing.dicproj"
    ProjectFile.save(str(path), preset=preset, results=_strain_synth_results(1))
    window._loading_project_path = str(path)
    window._on_project_loaded(ProjectFile.load(str(path)))
    assert window._analysis_strain_measure_params()[3] == analysis_lambda
    assert window._strain_measure_params()[3] == display_lambda
    restored = window._project_preset_dict()
    assert restored["disp_reg_lambda"] == analysis_lambda
    assert restored["post_analysis_strain_params"]["disp_reg_lambda"] == display_lambda


@pytest.mark.parametrize("completed_method,next_method", [("TplMatch", "muDIC"), ("muDIC", "TplMatch")])
def test_next_mesh_and_spacing_do_not_change_completed_result_regularization(
        main_window, completed_method, next_method):
    window = main_window
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert window._apply_preset({"method": completed_method, "step_size": 4,
                                 "disp_reg_enabled": True, "disp_reg_lambda": 50.0})
    window._analysis_params = window._build_current_params()
    window._results = _strain_synth_results(1)
    assert window._analysis_params.method == completed_method
    correction_key = window._corrected_dialog_cache_key(window._results)
    if completed_method == "TplMatch":
        window._spin_step.setValue(8)
    window._combo_method.setCurrentIndex(window._combo_method.findData(next_method))
    if next_method == "TplMatch":
        window._spin_step.setValue(8)
    assert window._build_current_params().method == next_method
    assert window._build_current_params().step_size == 8
    assert window._analysis_strain_measure_params()[3] == 50.0
    assert window._strain_measure_params()[3] == 50.0
    assert window._corrected_dialog_cache_key(window._results) == correction_key
    assert window._post_analysis_strain_params_preset()["disp_reg_lambda"] == 50.0


def test_standard_mode_load_retains_saved_temporal_caches(
    main_window, monkeypatch, tmp_path,
):
    """Retain constructed temporal caches across Standard/Lab Mode profile switches."""

    from src.core.io_handler import ProjectData
    from src.gui.app_window import TEMPORAL_INTEGRATION_ALGORITHM_VERSION

    w = main_window
    w._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    w._spin_disp_smooth.setValue(1.25)
    w._spin_fps.setValue(1000.0)
    w._chk_tf_ma.setChecked(True)
    temporal = w._temporal_integration_panel.to_preset_value()
    temporal["parameters"].update({
        "enabled": True, "window_frames": 21, "cutoff_hz": 200.0,
    })
    assert w._temporal_integration_panel.set_from_preset(temporal)

    preset = w._preset_dict()
    raw = _strain_synth_results(3)
    filtered = _strain_synth_results(3)
    integrated = _strain_synth_results(3)
    correction = w._correction_params()
    tfilter_meta = {
        "params_key": list(w._temporal_filter_params().cache_key()),
        "correction_key": [
            bool(correction.enabled),
            float(correction.outlier_threshold),
            int(correction.polyfit_window),
            int(correction.polyfit_degree),
            str(correction.mode),
        ],
        "worker_context": w._tfilter_provenance_now(),
    }
    temporal_meta = {
        "params_key": list(
            w._temporal_integration_panel.parameters().cache_key()
        ),
        "algorithm_version": TEMPORAL_INTEGRATION_ALGORITHM_VERSION,
        "worker_context": w._temporal_integration_provenance_now(),
    }
    data = ProjectData(
        preset=preset,
        results=raw,
        tfilter_results=filtered,
        tfilter_meta=tfilter_meta,
        temporal_integration_results=integrated,
        temporal_integration_meta=temporal_meta,
    )

    w._apply_ui_profile_from_shell(UiProfile.STANDARD)
    w._loading_project_path = str(tmp_path / "temporal-lab.dicproj")
    w._on_project_loaded(data)

    assert w._ui_profile_policy.profile is UiProfile.STANDARD
    assert w._spin_disp_smooth.value() == pytest.approx(1.25)
    assert w._tfilter_cache is not None
    assert w._temporal_integration_cache is not None
    assert w._tfilter_cache_persistence_variant() is True
    assert w._temporal_integration_cache_persistence_variant() is True
    assert "研究モード" in w._lbl_tfilter_status.text()
    assert "✓" not in w._lbl_tfilter_status.text()
    assert w._project_preset_dict()["confidence_temporal_integration"][
        "parameters"
    ]["enabled"] is True
    assert not w._has_unsaved_results()

    launched = []
    monkeypatch.setattr(
        w,
        "_launch_project_save",
        lambda snapshot, cached: launched.append((snapshot, cached)),
    )
    # Intercept the save snapshot without starting strain-cache conversion.
    monkeypatch.setattr(w, "_strain_recompute_required", lambda *args: False)
    w._save_project_to(str(tmp_path / "temporal-lab-resaved.dicproj"))
    assert len(launched) == 1
    snapshot, _ = launched[0]
    assert snapshot.tfilter_results == filtered
    assert snapshot.temporal_integration_results == integrated
    assert snapshot.tfilter_meta["worker_context"][
        "displacement_smoothing_sigma"
    ] == pytest.approx(1.25)
    assert snapshot.preset["confidence_temporal_integration"][
        "parameters"
    ]["enabled"] is True

    # Check cache validity after switching to Lab Mode.
    w._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    assert w._tfilter_cache_valid()
    assert "✓ 適用済み" in w._lbl_tfilter_status.text()
    current_temporal_key = w._temporal_integration_cache_key_now()
    assert w._temporal_integration_cache_valid(), [
        (index, saved_value, current_value)
        for index, (saved_value, current_value) in enumerate(zip(
            w._temporal_integration_cache_key,
            current_temporal_key,
        ))
        if saved_value != current_value
    ]
    assert not w._has_unsaved_results()

    w._apply_ui_profile_from_shell(UiProfile.STANDARD)
    assert "研究モード" in w._lbl_tfilter_status.text()
    assert not w._has_unsaved_results()

    w._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    w._spin_tf_ma_w.setValue(w._spin_tf_ma_w.value() + 2)
    assert w._tfilter_cache_persistence_variant() is None
    assert "再計算が必要" in w._lbl_tfilter_status.text()
    assert w._has_unsaved_results()


def test_standard_mode_preset_keeps_hidden_lab_settings_without_derived_cache(
    main_window, tmp_path,
):
    """Keep stored incompressibility and time-integration settings in the project preset."""

    from src.core.io_handler import ProjectData

    w = main_window
    w._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    w._chk_incompressibility.setChecked(True)
    temporal = w._temporal_integration_panel.to_preset_value()
    temporal["parameters"].update({
        "enabled": True, "window_frames": 21, "cutoff_hz": 200.0,
    })
    assert w._temporal_integration_panel.set_from_preset(temporal)
    preset = w._preset_dict()
    assert preset["incompressibility_enabled"] is True
    assert preset["confidence_temporal_integration"]["parameters"][
        "enabled"
    ] is True

    w._apply_ui_profile_from_shell(UiProfile.STANDARD)
    w._loading_project_path = str(tmp_path / "lab-postprocess.dicproj")
    w._on_project_loaded(ProjectData(
        preset=preset,
        results=_strain_synth_results(2),
    ))

    # Check that the current Standard-profile controls are disabled.
    assert w._incompressibility_mode() is None
    assert w._preset_dict()["incompressibility_enabled"] is False
    assert w._preset_dict()["confidence_temporal_integration"][
        "parameters"
    ]["enabled"] is False

    # Check both stored settings in the project preset without a derived cache.
    resaved = w._project_preset_dict()
    assert resaved["incompressibility_enabled"] is True
    assert resaved["confidence_temporal_integration"]["parameters"][
        "enabled"
    ] is True
    assert not w._has_unsaved_results()

    # Check that disabling the settings in Lab Mode updates the preset.
    w._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    w._chk_incompressibility.setChecked(False)
    temporal = w._temporal_integration_panel.to_preset_value()
    temporal["parameters"]["enabled"] = False
    assert w._temporal_integration_panel.set_from_preset(temporal)
    w._apply_ui_profile_from_shell(UiProfile.STANDARD)
    resaved = w._project_preset_dict()
    assert resaved["incompressibility_enabled"] is False
    assert resaved["confidence_temporal_integration"]["parameters"][
        "enabled"
    ] is False


def test_long_finite_strain_cache_survives_8192_boundary(main_window, monkeypatch):
    """Check two cache traversals beyond the previous 8192-entry eviction boundary
    using 8194 objects and stubbed strain conversion."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    idx = w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE)
    w._combo_strain_measure.setCurrentIndex(idx)
    dummy_results = [object() for _ in range(8194)]
    calls = []
    monkeypatch.setattr(
        aw, "recompute_result_strain_measure",
        lambda result, *a, **k: (calls.append(result), result)[1],
    )
    monkeypatch.setattr(
        w, "_finite_strain_on_base_geometry",
        lambda base, converted: converted,
    )

    for i, result in enumerate(dummy_results):
        w._apply_strain_measure(result, cache_identity=("frame", i))
    assert len(calls) == len(dummy_results)
    for i, result in enumerate(dummy_results):
        w._apply_strain_measure(result, cache_identity=("frame", i))
    assert len(calls) == len(dummy_results), "second traversal recomputed cached frames"
    assert len(w._strain_measure_cache) == len(dummy_results)


def test_finite_series_cache_reuses_converted_objects_with_new_jacobian(main_window):
    """Check repeated series-cache reads reuse converted results containing Jacobians."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    raw = _strain_synth_results(3, rows=3, cols=3)
    sig = w._strain_measure_params()
    converted = [
        aw.recompute_result_strain_measure(
            result,
            STRAIN_MEASURE_GREEN_LAGRANGE,
            step=sig[0],
            displacement_smoothing_sigma=sig[1],
            strain_window=sig[2],
            disp_reg_lambda=sig[3],
        )
        for result in raw
    ]
    assert all(item.inplane_jacobian is not None for item in converted)
    assert w._seed_finite_strain_series_cache(
        raw, converted, STRAIN_MEASURE_GREEN_LAGRANGE, sig)

    first = w._cached_finite_strain_results(
        raw, STRAIN_MEASURE_GREEN_LAGRANGE, sig)
    second = w._cached_finite_strain_results(
        raw, STRAIN_MEASURE_GREEN_LAGRANGE, sig)

    assert first is not None and second is not None
    assert all(a is b is c for a, b, c in zip(first, second, converted))


def test_finite_measure_selection_starts_all_frame_cache_without_gui_conversion(
    main_window, monkeypatch,
):
    """Check a cache-worker request after selecting Green-Lagrange strain."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    raw = _strain_synth_results(3, rows=2, cols=2)
    w._results = raw
    started = []
    monkeypatch.setattr(
        w, "_start_finite_strain_cache_worker",
        lambda *args: started.append(args),
    )
    monkeypatch.setattr(
        aw, "recompute_result_strain_measure",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("series converted synchronously")),
    )
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    assert started and started[0][0] is raw


@pytest.mark.parametrize("measure", ["green_lagrange", "true"])
@pytest.mark.parametrize("mode", ["subset_corrected", "heatmap_corrected"])
def test_finite_strain_corrected_id_reuse_keeps_current_tracked_grid(
    main_window, monkeypatch, measure, mode,
):
    """Corrected temporary objects may reuse an id; finite output must follow each raw frame."""
    import builtins
    from src.core.dic_engine import DICResult
    from src.gui import app_window as aw

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(measure))
    z = np.zeros((5, 5), np.float32)
    yy, xx = np.mgrid[:5, :5].astype(np.float32)
    raws = []
    for frame_no, shift in enumerate((0.0, 35.0)):
        gx = 20.0 + 10.0 * xx + shift
        gy = 25.0 + 10.0 * yy
        # Give the two frames different displacement gradients.  A stale cache
        # hit would now corrupt the finite-strain value as well as the grid.
        u = (0.16 * frame_no * xx).astype(np.float32)
        raws.append(DICResult(
            displacements=np.stack([u, z], axis=-1),
            correlation=np.ones_like(z), exx=z, eyy=z, exy=z,
            grid_x=gx, grid_y=gy, backend="raw"))

    real_id = builtins.id
    raw_ids = {real_id(result) for result in raws}

    def forced_reuse_id(obj):
        # Force a shared id for temporary results while retaining distinct raw-frame ids.
        if isinstance(obj, DICResult) and real_id(obj) not in raw_ids:
            return 777
        return real_id(obj)

    monkeypatch.setattr(aw, "id", forced_reuse_id, raising=False)
    recompute = aw.recompute_result_strain_measure
    recomputed = []
    monkeypatch.setattr(
        aw, "recompute_result_strain_measure",
        lambda result, *args, **kwargs: (
            recomputed.append(result), recompute(result, *args, **kwargs))[1],
    )
    outputs = [w._select_result_for_mode(raw, mode) for raw in raws]
    assert len(recomputed) == 2, "second frame reused another frame's finite strain"
    for raw, output in zip(raws, outputs):
        expected_base = w._select_result_for_mode_base(raw, mode)
        # Corrected geometry can legitimately differ from raw geometry because
        # it follows displacement; it must match this frame's corrected base.
        np.testing.assert_allclose(output.grid_x, expected_base.grid_x)
        np.testing.assert_allclose(output.grid_y, expected_base.grid_y)
        expected = recompute(
            expected_base, measure, step=w._strain_measure_params()[0],
            displacement_smoothing_sigma=w._strain_measure_params()[1],
            strain_window=w._strain_measure_params()[2],
            disp_reg_lambda=w._strain_measure_params()[3],
        )
        np.testing.assert_allclose(output.exx, expected.exx, equal_nan=True)
    assert not np.allclose(
        outputs[0].exx, outputs[1].exx, equal_nan=True), (
            "distinct frame gradients collapsed to one cached finite-strain value")

    if mode == "subset_corrected":
        centres = []
        monkeypatch.setattr(
            w, "_draw_cross_marker",
            lambda _display, x, y, *_args: centres.append((x, y)))
        w._draw_subsets(np.zeros((100, 100, 3), np.uint8), outputs[1])
        assert centres[0] == pytest.approx(
            (float(outputs[1].grid_x[0, 0]), float(outputs[1].grid_y[0, 0])))
    else:
        w._combo_draw_style.setCurrentIndex(
            w._combo_draw_style.findData("cell_follow"))
        seen = {}
        monkeypatch.setattr(
            w, "_blend_overlay_deformed",
            lambda _display, _norm, result, _alpha, *, valid=None,
            smooth=False: seen.update(
                grid=result.grid_x.copy(), valid=np.asarray(valid).copy(),
                smooth=bool(smooth)))
        monkeypatch.setattr(w, "_resolve_overlay_range", lambda *_: (0.0, 1.0))
        w._blend_overlay(
            np.zeros((100, 100, 3), np.uint8), outputs[1].exx, outputs[1])
        np.testing.assert_array_equal(seen["grid"], outputs[1].grid_x)
        assert seen["valid"].all()
        assert seen["smooth"] is False


def test_project_save_worker_payload_seeds_current_session(
    main_window, monkeypatch, tmp_path,
):
    """Reuse converted results from a directly run save worker with file writes stubbed."""
    from src.gui import app_window as aw
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    raw = _strain_synth_results(3, rows=3, cols=3)
    w._results = raw
    sig = w._strain_measure_params()
    monkeypatch.setattr(aw.ProjectFile, "save", lambda path, **kwargs: tmp_path / "saved.dicproj")
    worker = aw._ProjectSaveWorker(
        path=str(tmp_path / "saved.dicproj"), preset={}, results=raw,
        source_path="", source_mode="", strain_measure=w._strain_measure(),
        strain_sig=sig,
    )
    worker.run()
    assert worker.strain_results is not None
    assert len(worker.strain_results) == len(raw)

    w._io_thread = worker
    w._on_project_saved(tmp_path / "saved.dicproj")
    monkeypatch.setattr(
        aw, "recompute_result_strain_measure",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected recompute")),
    )
    assert [w._apply_strain_measure(result) for result in raw]
    cached = w._cached_finite_strain_results(raw, w._strain_measure(), sig)
    reuse_worker = aw._ProjectSaveWorker(
        path=str(tmp_path / "saved-again.dicproj"), preset={}, results=raw,
        source_path="", source_mode="", strain_measure=w._strain_measure(),
        strain_sig=sig, strain_results=cached,
    )
    reuse_worker.run()
    assert reuse_worker.strain_results is not None
    w._io_thread = None


def test_project_preserves_post_analysis_engineering_strain_definition(
    main_window, monkeypatch, tmp_path,
):
    """Preserve analysis settings while restoring post-analysis parameters and save payload."""
    from src.gui import app_window as aw
    from src.core.dic_engine import (
        DICParameters, STRAIN_MEASURE_ENGINEERING,
        recompute_result_strain_measure,
    )

    w = main_window
    raw = _strain_synth_results(2, rows=5, cols=5)
    w._results = raw
    w._result_strain_measure_value = STRAIN_MEASURE_ENGINEERING
    w._analysis_params = DICParameters(
        step_size=w._spin_step.value(), strain_window=1)
    w._analysis_preset_snapshot = w._preset_dict()
    w._analysis_preset_snapshot["strain_window"] = 1
    blocked = w._spin_strain_window.blockSignals(True)
    try:
        w._spin_strain_window.setValue(3)
    finally:
        w._spin_strain_window.blockSignals(blocked)
    sig = w._strain_measure_params()
    converted = [
        recompute_result_strain_measure(
            result, STRAIN_MEASURE_ENGINEERING, step=sig[0],
            displacement_smoothing_sigma=sig[1], strain_window=sig[2],
            disp_reg_lambda=sig[3],
            source_measure=STRAIN_MEASURE_ENGINEERING,
            force_recompute=True,
        )
        for result in raw
    ]
    assert w._seed_finite_strain_series_cache(
        raw, converted, STRAIN_MEASURE_ENGINEERING, sig)

    launched = []
    monkeypatch.setattr(
        w, "_launch_project_save",
        lambda snapshot, cached: launched.append((snapshot, cached)),
    )
    w._save_project_to(str(tmp_path / "post-analysis.dicproj"))

    assert len(launched) == 1
    snapshot, cached = launched[0]
    assert snapshot.preset["strain_window"] == 1
    assert snapshot.preset["post_analysis_strain_params"]["strain_window"] == 3
    assert cached is not None and len(cached) == len(raw)

    blocked = w._spin_strain_window.blockSignals(True)
    try:
        w._spin_strain_window.setValue(1)
    finally:
        w._spin_strain_window.blockSignals(blocked)
    w._restore_post_analysis_strain_params(snapshot.preset)
    assert w._spin_strain_window.value() == 3
    assert w._analysis_strain_measure_params()[2] == 1
    assert w._strain_recompute_required()

    saved_kwargs = {}
    monkeypatch.setattr(
        aw.ProjectFile, "save",
        lambda path, **kwargs: saved_kwargs.update(kwargs) or Path(path),
    )
    worker = aw._ProjectSaveWorker(
        path=str(tmp_path / "post-analysis.dicproj"),
        preset=snapshot.preset, results=raw,
        source_path="", source_mode="",
        strain_measure=STRAIN_MEASURE_ENGINEERING,
        strain_sig=sig, strain_results=cached,
    )
    worker.run()
    assert saved_kwargs["strain_results"] is not None
    assert saved_kwargs["strain_meta"]["measure"] == STRAIN_MEASURE_ENGINEERING


def test_overwrite_save_side_button_uses_bound_project_path(
    main_window, monkeypatch, tmp_path,
):
    w = main_window
    w._results = _strain_synth_results(1)
    target = str(tmp_path / "bound.dicproj")
    w._current_project_path = target
    seen = []
    monkeypatch.setattr(w, "_save_project_to", seen.append)
    w._btn_save_project_inplace.setEnabled(True)
    w._btn_save_project_inplace.click()
    assert seen == [target]


def test_corrected_series_requests_cache_and_keeps_stored_strain_visible(
    main_window, monkeypatch,
):
    """Keep stored strain visible while its display conversion is prepared."""
    from src.core.dic_engine import (
        STRAIN_MEASURE_GREEN_LAGRANGE, recompute_result_strain_measure,
    )
    from src.gui import app_window as aw

    w = main_window
    w._chk_correction.setChecked(True)
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    raw = _strain_synth_results(3)
    corrected = _strain_synth_results(3)
    w._results = raw
    started = []
    monkeypatch.setattr(
        w, "_start_finite_strain_cache_worker",
        lambda *args: started.append(args))
    monkeypatch.setattr(
        aw, "recompute_result_strain_measure",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("corrected series converted synchronously")))

    assert w._apply_measure_to_results_for_dialog(corrected) is None
    assert started and started[0][0] is corrected

    # The graph uses the already available strain, accurately labelled, while
    # the selected display measure is still being prepared.
    w._ensure_subset_dialog()
    combo = w._combo_display_mode
    blocked = combo.blockSignals(True)
    combo.setCurrentIndex(combo.findData("subset_corrected"))
    combo.blockSignals(blocked)
    monkeypatch.setattr(w, "_get_corrected_results_for_dialog", lambda _raw: corrected)
    w._update_subset_dialog(0, 0)
    dialog = w._subset_ts_dialog
    assert dialog._results is corrected
    assert dialog._base_label == "Corrected"
    assert dialog._strain_measure == "engineering"
    assert "Small strain" in dialog._ax.get_ylabel()

    sig = w._strain_measure_params()
    converted = [
        recompute_result_strain_measure(
            result, STRAIN_MEASURE_GREEN_LAGRANGE, step=sig[0],
            displacement_smoothing_sigma=sig[1], strain_window=sig[2],
            disp_reg_lambda=sig[3])
        for result in corrected
    ]
    assert w._seed_finite_strain_series_cache(
        corrected, converted, STRAIN_MEASURE_GREEN_LAGRANGE, sig)
    assert w._apply_measure_to_results_for_dialog(corrected) is not None
    w._update_subset_dialog(0, 0)
    assert dialog._strain_measure == STRAIN_MEASURE_GREEN_LAGRANGE
    assert "Green-Lagrange strain" in dialog._ax.get_ylabel()
    dialog.close()


def test_save_waits_for_active_finite_cache_and_reuses_snapshot(
    main_window, monkeypatch, tmp_path,
):
    """Resume an intercepted save request with its snapshot after cache population."""
    from src.core.dic_engine import (
        STRAIN_MEASURE_GREEN_LAGRANGE, recompute_result_strain_measure,
    )

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    raw = _strain_synth_results(3)
    w._results = raw
    requested = []
    launched = []
    monkeypatch.setattr(
        w, "_request_raw_finite_strain_cache",
        lambda results=None, **kwargs:
            requested.append((results, kwargs)) or False)
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: None)
    monkeypatch.setattr(
        w, "_launch_project_save",
        lambda snapshot, cached: launched.append((snapshot, cached)))

    target = str(tmp_path / "deferred.dicproj")
    w._save_project_to(target)
    snapshot = w._pending_project_save_request
    assert snapshot is not None and snapshot.path == target
    assert len(requested) == 1 and requested[0][0] is snapshot.results
    assert requested[0][1] == {
        "measure": snapshot.strain_measure,
        "sig": snapshot.strain_sig,
        "priority": True,
    }
    assert w._is_busy(), "deferred save must keep the window busy"
    assert launched == []

    converted = [
        recompute_result_strain_measure(
            result, snapshot.strain_measure, step=snapshot.strain_sig[0],
            displacement_smoothing_sigma=snapshot.strain_sig[1],
            strain_window=snapshot.strain_sig[2],
            disp_reg_lambda=snapshot.strain_sig[3])
        for result in snapshot.results
    ]
    w._seed_finite_strain_series_cache(
        snapshot.results, converted, snapshot.strain_measure,
        snapshot.strain_sig)
    w._resume_pending_project_save_if_ready()
    assert w._pending_project_save_request is None
    assert launched and launched[0][0] is snapshot
    assert len(launched[0][1]) == len(converted)
    # Rebinding converted strains to the retained raw geometry may create a
    # fresh DICResult.  Object identity is not the contract; values and the
    # exact source-frame geometry are.
    for saved, expected, base in zip(launched[0][1], converted, snapshot.results):
        np.testing.assert_allclose(saved.exx, expected.exx, equal_nan=True)
        np.testing.assert_allclose(saved.eyy, expected.eyy, equal_nan=True)
        np.testing.assert_allclose(saved.exy, expected.exy, equal_nan=True)
        assert saved.displacements is base.displacements
        assert saved.grid_x is base.grid_x
        assert saved.grid_y is base.grid_y


def test_pending_save_retries_its_snapshot_after_display_measure_changes(
    main_window, monkeypatch, tmp_path,
):
    """Retry the saved request with its original measure after the display selection changes."""
    from src.core.dic_engine import (
        STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_TRUE,
    )

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    w._results = _strain_synth_results(2)
    requested = []
    monkeypatch.setattr(
        w, "_request_raw_finite_strain_cache",
        lambda results=None, **kwargs:
            requested.append((results, kwargs)) or False)
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: None)

    w._save_project_to(str(tmp_path / "measure-snapshot.dicproj"))
    snapshot = w._pending_project_save_request
    assert snapshot is not None
    w._combo_strain_measure.blockSignals(True)
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_TRUE))
    w._combo_strain_measure.blockSignals(False)

    w._resume_pending_project_save_if_ready()

    assert len(requested) == 2
    assert requested[-1][0] is snapshot.results
    assert requested[-1][1] == {
        "measure": snapshot.strain_measure,
        "sig": snapshot.strain_sig,
        "priority": True,
    }
    w._pending_project_save_request = None


def test_save_reuses_results_already_in_selected_finite_measure(
    main_window, monkeypatch, tmp_path,
):
    """Pass supplied Green-Lagrange results to the intercepted save launch."""
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    raw = _strain_synth_results(3)
    w._results = raw
    w._result_strain_measure_value = STRAIN_MEASURE_GREEN_LAGRANGE
    w._combo_strain_measure.blockSignals(True)
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    w._combo_strain_measure.blockSignals(False)
    monkeypatch.setattr(
        w, "_analysis_strain_measure_params", w._strain_measure_params)
    monkeypatch.setattr(w, "_project_preset_dict", lambda: {"snapshot": True})
    launched = []
    monkeypatch.setattr(
        w, "_launch_project_save",
        lambda snapshot, finite: launched.append((snapshot, finite)),
    )

    w._save_project_to(str(tmp_path / "already-finite.dicproj"))

    assert w._pending_project_save_request is None
    assert len(launched) == 1
    assert launched[0][1] == raw


def test_finite_cache_failure_explicitly_cancels_deferred_save(
    main_window, monkeypatch, tmp_path,
):
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    w._results = _strain_synth_results(2)
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: None)
    monkeypatch.setattr(w, "_end_io_busy", lambda: None)
    monkeypatch.setattr(
        w, "_request_raw_finite_strain_cache", lambda *_, **__: False)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    w._save_project_to(str(tmp_path / "will-not-save.dicproj"))
    snapshot = w._pending_project_save_request
    assert snapshot is not None
    w._strain_cache_worker_request = (
        snapshot.generation, tuple(id(result) for result in snapshot.results),
        snapshot.strain_measure, snapshot.strain_sig)
    w._on_raw_finite_strain_cache_failed("synthetic failure")
    assert w._pending_project_save_request is None
    assert warnings, "save cancellation must be explicit"


@pytest.mark.parametrize("busy_kind", ["io", "pending_save"])
def test_close_rejects_active_project_io_or_pending_save(
    main_window, monkeypatch, busy_kind,
):
    from types import SimpleNamespace

    w = main_window
    try:
        if busy_kind == "io":
            w._io_thread = SimpleNamespace()
        else:
            w._pending_project_save_request = object()
        messages = []
        monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args))

        class Event:
            accepted = False
            ignored = False
            def accept(self):
                self.accepted = True
            def ignore(self):
                self.ignored = True

        event = Event()
        w.closeEvent(event)
        assert event.ignored and not event.accepted
        assert messages
        w._io_thread = None
        w._pending_project_save_request = None
    finally:
        w._io_thread = None
        w._pending_project_save_request = None


def test_close_clears_pending_finite_requests_and_prevents_restart(
    main_window, monkeypatch,
):
    w = main_window
    monkeypatch.setattr(w, "_confirm_discard_unsaved", lambda: True)
    monkeypatch.setattr(w, "_save_layout_prefs", lambda: None)
    started = []
    monkeypatch.setattr(
        w, "_start_finite_strain_cache_worker",
        lambda *args: started.append(args))
    w._pending_strain_cache_requests.append(([], "true", (1, 0.0, 1, 0.0), 1, ()))

    class Event:
        accepted = False
        ignored = False
        def accept(self):
            self.accepted = True
        def ignore(self):
            self.ignored = True

    event = Event()
    w.closeEvent(event)
    assert event.accepted and w._closing
    assert w._pending_strain_cache_requests == []
    w._pending_strain_cache_requests.append(([], "true", (1, 0.0, 1, 0.0), 1, ()))
    w._on_raw_finite_strain_cache_finished()
    assert w._pending_strain_cache_requests == []
    assert started == []


def test_close_refuses_when_finite_worker_does_not_stop(main_window, monkeypatch):
    w = main_window
    monkeypatch.setattr(w, "_confirm_discard_unsaved", lambda: True)

    class Worker:
        interrupted = False
        def isRunning(self):
            return True
        def requestInterruption(self):
            self.interrupted = True
        def wait(self, _milliseconds):
            return False

    class Event:
        accepted = False
        ignored = False
        def accept(self):
            self.accepted = True
        def ignore(self):
            self.ignored = True

    worker = Worker()
    w._strain_cache_worker = worker
    event = Event()
    w.closeEvent(event)
    assert worker.interrupted
    assert event.ignored and not event.accepted
    w._strain_cache_worker = None
    w._closing = False


def test_analysis_cache_request_waits_for_completion_and_starts_once(main_window, monkeypatch):
    """Reject cache requests during analysis and start once after its completion callback."""
    from types import SimpleNamespace
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    w = main_window
    w._combo_strain_measure.setCurrentIndex(
        w._combo_strain_measure.findData(STRAIN_MEASURE_GREEN_LAGRANGE))
    results = _strain_synth_results(2)
    started = []
    monkeypatch.setattr(
        w, "_start_finite_strain_cache_worker",
        lambda *args: started.append(args))

    w._analysis_in_progress = True
    assert not w._request_finite_strain_series_cache(results)
    assert started == []
    w._analysis_in_progress = False
    w._thread = SimpleNamespace(isRunning=lambda: True, results=results)
    assert not w._request_finite_strain_series_cache(results)
    assert started == []

    w._thread = SimpleNamespace(isRunning=lambda: False, results=results)
    w._pending_finite_cache_after_analysis = True
    w._on_analysis_thread_finished_for_finite_cache()
    assert len(started) == 1
    w._on_analysis_thread_finished_for_finite_cache()
    assert len(started) == 1


def test_main_window_busy_authority_covers_terminal_dispatch_gaps(main_window):
    """Check busy state with a non-running worker and retained ownership."""
    from types import SimpleNamespace

    non_running = SimpleNamespace(isRunning=lambda: False)
    original_thread = main_window._thread
    original_analysis = main_window._analysis_in_progress
    original_imaging = main_window._imaging_thread
    original_io = main_window._io_thread
    try:
        # AnalysisThread is retained for result access, so its explicit flag
        # owns the body-exit/queued-done gap.
        main_window._thread = non_running
        main_window._analysis_in_progress = True
        assert main_window._is_busy()

        # Imaging and I/O workers are released only by their identity-guarded
        # terminal slots, so non-None ownership remains busy.
        main_window._analysis_in_progress = False
        main_window._thread = None
        main_window._imaging_thread = non_running
        assert main_window._is_busy()

        main_window._imaging_thread = None
        main_window._io_thread = non_running
        assert main_window._is_busy()
    finally:
        main_window._thread = original_thread
        main_window._analysis_in_progress = original_analysis
        main_window._imaging_thread = original_imaging
        main_window._io_thread = original_io


# ----------------------------------------------------------
# Project save-path selection and retained source metadata
# ----------------------------------------------------------

def test_save_project_slot_accepts_bool_arg(main_window, monkeypatch):
    """Check a False checked argument reaches the save dialog."""
    w = main_window
    w._results = _strain_synth_results(2)   # has results
    seen = {}

    def fake_dialog(*a, **k):
        seen["dialog"] = True
        return ("", "")   # equivalent to cancel (do nothing afterward)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    # Pass the signal's checked=False argument directly.
    w._save_project(False)
    assert seen.get("dialog") is True


def test_save_project_inplace_uses_current_path(main_window, monkeypatch, tmp_path):
    """If _current_project_path is set, overwrite-save goes straight to that path with no dialog."""
    w = main_window
    w._results = _strain_synth_results(2)
    target = str(tmp_path / "proj.dicproj")
    w._current_project_path = target

    def boom_dialog(*a, **k):
        raise AssertionError("inplace 保存でダイアログが出た")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(boom_dialog))
    captured = {}
    monkeypatch.setattr(w, "_save_project_to", lambda p: captured.__setitem__("path", p))
    w._save_project_inplace(False)
    assert captured.get("path") == target


def test_save_project_inplace_falls_back_to_dialog_when_unbound(main_window, monkeypatch):
    """When unbound (current_path=None), overwrite-save delegates to save-as."""
    w = main_window
    w._results = _strain_synth_results(2)
    w._current_project_path = None
    seen = {}

    def fake_dialog(*a, **k):
        seen["dialog"] = True
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w._save_project_inplace(False)
    assert seen.get("dialog") is True


def test_project_saved_callback_sets_current_path(main_window, tmp_path):
    """Check the save-completion callback records its target path."""
    w = main_window
    out = tmp_path / "saved.dicproj"
    w._on_project_saved(out)
    assert w._current_project_path == str(out)


def test_source_path_retained_on_results_only_save(main_window, monkeypatch):
    """Check retained source metadata in a results-only save-worker payload."""
    from src.gui import app_window as aw
    w = main_window
    w._results = _strain_synth_results(2)
    w._loader = None
    w._loaded_source_path = r"C:\data\video.avi"
    w._loaded_source_mode = "video"
    w._chk_ghost.setChecked(True)
    w._analysis_params = w._build_current_params()
    w._analysis_params.preprocess_static_layer = False
    failure_key = "preprocess_static_layer_failure_reason"
    failure_reason = "RuntimeError: injected static-layer failure"
    w._analysis_params.extra[failure_key] = failure_reason
    captured = {}

    class _FakeSig:
        def connect(self, *a, **k):
            pass

    class _FakeWorker:
        saved = _FakeSig()
        failed = _FakeSig()
        finished = _FakeSig()

        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            pass

        def isRunning(self):   # for closeEvent's _is_busy()
            return False

    monkeypatch.setattr(aw, "_ProjectSaveWorker", _FakeWorker)
    monkeypatch.setattr(w, "_begin_io_busy", lambda *a, **k: None)
    w._save_project_to("dummy.dicproj")
    assert captured["source_path"] == r"C:\data\video.avi"
    assert captured["source_mode"] == "video"
    assert captured["preset"]["preprocess_static_layer"] is False
    assert captured["preset"][failure_key] == failure_reason
    # cleanup: clear so closeEvent doesn't touch the fake worker
    w._io_thread = None


