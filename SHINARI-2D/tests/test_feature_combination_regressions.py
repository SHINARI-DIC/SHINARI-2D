"""Test selected interactions among display, strain conversion, and result handling.

Constructed results exercise affine/grid strain sources, batch metadata,
reference-grid spacing, and GUI state.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from src.core.dic_engine import (
    DICResult,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
    recompute_result_strain_measure,
    strain_tensor_from_gradients,
)


def test_overlay_normalization_keeps_finite_anchor_rounding():
    from src.gui.app_window import _overlay_values_to_uint8

    values = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    np.testing.assert_array_equal(
        _overlay_values_to_uint8(values, -1.0, 1.0), [0, 128, 255],
    )


@pytest.mark.parametrize("follow_deformation", [False, True], ids=["fixed", "follow"])
def test_heatmap_nan_cells_are_transparent(
        main_window, monkeypatch, follow_deformation):
    import cv2

    w = main_window
    gx = np.array([[5.0, 12.0, 20.0], [5.0, 12.0, 20.0]])
    gy = np.array([[8.0, 8.0, 8.0], [16.0, 16.0, 16.0]])
    z = np.zeros_like(gx)
    result = DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones_like(gx),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=gx, grid_y=gy,
    )
    data = np.array([[0.0, 0.0, np.nan], [0.0, 0.0, np.nan]])
    background = np.array([17, 23, 31], dtype=np.uint8)
    display = np.empty((30, 30, 3), dtype=np.uint8)
    display[:] = background
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    lut[:, 0, :] = np.array([200, 100, 50], dtype=np.uint8)

    w._slider_opacity.setValue(100)
    w._current_result = result
    monkeypatch.setattr(w, "_resolve_overlay_range", lambda *_: (0.0, 1.0))
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "exx")
    monkeypatch.setattr(w, "_overlay_follow_deformation", lambda: follow_deformation)
    monkeypatch.setattr(w, "_overlay_interpolation_flag", lambda: cv2.INTER_CUBIC)
    monkeypatch.setattr(w, "_heatmap_colormap", lambda: lut)
    monkeypatch.setattr(w, "_heatmap_lut", lambda: lut[:, 0, :])
    monkeypatch.setattr(w, "_current_roi", lambda: None)

    w._blend_overlay(display, data, result)

    np.testing.assert_array_equal(display[12, 8], lut[0, 0])
    np.testing.assert_array_equal(display[12, 20], background)


# ----------------------------------------------------------------------
# Recompute selected measures from stored affine gradients when
# strain_from_affine=True; otherwise use displacement-grid gradients.
# ----------------------------------------------------------------------

def _affine_result(strain_from_affine):
    """Construct a result with different prescribed affine and grid gradients."""
    rows, cols = 8, 9
    # Prescribe spatially varying affine gradients.
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    dudx = 0.03 + 0.002 * xx
    dudy = 0.01 * np.ones_like(xx)
    dvdx = -0.008 * np.ones_like(xx)
    dvdy = -0.02 + 0.001 * yy
    exx, eyy, exy = strain_tensor_from_gradients(
        dudx, dudy, dvdx, dvdy, STRAIN_MEASURE_ENGINEERING)
    # Displacements whose GRID gradient is deliberately unrelated to the affine
    # gradients, so "converted from affine" vs "converted from grid" differ.
    u = (0.5 * xx).astype(np.float32)
    v = (0.5 * yy).astype(np.float32)
    return DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=exx, eyy=eyy, exy=exy,
        grid_x=xx.astype(np.float32), grid_y=yy.astype(np.float32),
        backend="icgn",
        affine_dudx=dudx, affine_dudy=dudy, affine_dvdx=dvdx, affine_dvdy=dvdy,
        strain_from_affine=strain_from_affine,
    ), (dudx, dudy, dvdx, dvdy)


@pytest.mark.parametrize("measure", [
    STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_TRUE,
])
def test_icgn_affine_measure_switch_uses_affine(measure):
    res, aff = _affine_result(strain_from_affine=True)
    out = recompute_result_strain_measure(
        res, measure, step=2.0, source_measure=STRAIN_MEASURE_ENGINEERING)

    from_affine = strain_tensor_from_gradients(*aff, measure)
    np.testing.assert_allclose(out.exx, from_affine[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(out.eyy, from_affine[1], rtol=1e-9, atol=1e-12)
    # And it must NOT equal the grid-derived version.
    u = res.displacements[..., 0]
    v = res.displacements[..., 1]
    from src.core.dic_engine import strain_fields_from_displacement
    grid_xx, _, _ = strain_fields_from_displacement(u, v, 2.0, measure=measure)
    assert not np.allclose(out.exx, grid_xx), (
        "affine-sourced strain must not fall back to grid differentiation")
    assert out.strain_from_affine is True


def test_affine_metadata_only_still_converts_from_grid(measure=STRAIN_MEASURE_GREEN_LAGRANGE):
    """Check grid-derived exx when affine arrays are metadata only."""
    res, _ = _affine_result(strain_from_affine=False)
    out = recompute_result_strain_measure(
        res, measure, step=2.0, source_measure=STRAIN_MEASURE_ENGINEERING)
    from src.core.dic_engine import strain_fields_from_displacement
    grid_xx, _, _ = strain_fields_from_displacement(
        res.displacements[..., 0], res.displacements[..., 1], 2.0, measure=measure)
    np.testing.assert_allclose(out.exx, grid_xx, rtol=1e-9, atol=1e-12)


# ----------------------------------------------------------------------
# Check strain-measure fields in serialized parameters and preset dictionaries.
# ----------------------------------------------------------------------

def test_batch_picklable_dict_forwards_the_measure():
    from src.core.dic_engine import DICParameters
    from src.gui.batch_panel import _params_to_picklable_dict, _subset_csv_type_label

    p = DICParameters(
        method="TplMatch", extra={"strain_measure": STRAIN_MEASURE_GREEN_LAGRANGE})
    d = _params_to_picklable_dict(p)
    assert d.get("extra", {}).get("strain_measure") == STRAIN_MEASURE_GREEN_LAGRANGE
    # And the subset CSV Type label follows the measure.
    assert _subset_csv_type_label(p) == "Green-Lagrange ひずみ"

    p_eng = DICParameters(method="TplMatch")
    assert _subset_csv_type_label(p_eng) == "工学ひずみ"


def test_batch_preset_records_analysis_measure():
    from src.gui.batch_panel import _build_dicproj_preset
    preset = _build_dicproj_preset(
        params_dict={"extra": {"strain_measure": STRAIN_MEASURE_TRUE},
                     "method": "TplMatch"},
        job_dict={"fps": 100.0, "start_frame": 0, "end_frame": 5, "step": 1},
        ref_config_dict=None,
        roi=None,
    )
    assert preset.get("analysis_strain_measure") == STRAIN_MEASURE_TRUE

    preset_eng = _build_dicproj_preset(
        params_dict={"method": "TplMatch"},
        job_dict={"fps": 100.0, "start_frame": 0, "end_frame": 5, "step": 1},
        ref_config_dict=None,
        roi=None,
    )
    assert preset_eng.get("analysis_strain_measure") == STRAIN_MEASURE_ENGINEERING


@pytest.mark.parametrize("target_measure", [
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
])
def test_mudic_batch_conversion_and_preset_keep_requested_measure(target_measure):
    """Check conversion and preset fields for a constructed muDIC-labelled result."""
    from src.core.dic_engine import DICParameters, params_strain_measure
    from src.gui.batch_panel import (
        _BATCH_EXTRA_PRESET_KEYS,
        _build_dicproj_preset,
        _convert_results_to_strain_measure,
        _subset_csv_type_label,
        _params_to_picklable_dict,
        _requested_output_strain_measure,
    )

    yy, xx = np.mgrid[0:5, 0:6].astype(np.float32)
    u = 0.10 * xx + 0.02 * xx ** 2
    v = -0.04 * yy
    from src.core.dic_engine import strain_fields_from_displacement
    exx, eyy, exy = strain_fields_from_displacement(
        u, v, step=1.0, measure=STRAIN_MEASURE_ENGINEERING)
    raw = DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.ones_like(u),
        exx=exx, eyy=eyy, exy=exy,
        grid_x=xx + u, grid_y=yy + v,
        backend="muDIC",
    )
    params = DICParameters(
        method="muDIC", n_elements_x=4, n_elements_y=4,
        b_spline_order=2, extra={"strain_measure": target_measure},
    )
    assert params_strain_measure(params) == target_measure
    assert "strain_measure" in _BATCH_EXTRA_PRESET_KEYS
    extra_preset = {"strain_measure": target_measure}
    requested = _requested_output_strain_measure(params, extra_preset)
    assert requested == target_measure

    converted = _convert_results_to_strain_measure(
        [raw],
        source_measure=STRAIN_MEASURE_ENGINEERING,
        target_measure=requested,
        step_size=1,
        displacement_smoothing_sigma=0.0,
    )[0]
    expected = recompute_result_strain_measure(
        raw, target_measure, step=1.0,
        source_measure=STRAIN_MEASURE_ENGINEERING)
    np.testing.assert_allclose(converted.exx, expected.exx)
    assert not np.allclose(converted.exx, raw.exx)
    assert _subset_csv_type_label(params, requested) == (
        "Green-Lagrange ひずみ"
        if target_measure == STRAIN_MEASURE_GREEN_LAGRANGE else "真ひずみ")

    preset = _build_dicproj_preset(
        params_dict=_params_to_picklable_dict(params),
        job_dict={"fps": 100.0, "start_frame": 0, "end_frame": 5, "step": 1},
        extra_preset=extra_preset,
    )
    assert preset["analysis_strain_measure"] == target_measure
    assert preset["strain_measure"] == target_measure


# ----------------------------------------------------------------------
# Compose a uint8 three-channel display image from a float32 reference frame.
# ----------------------------------------------------------------------

def test_float_reference_frame_does_not_crash_compose(main_window):
    w = main_window
    rows, cols = 40, 50
    # Construct a float32 reference frame with fixed-seed pixel values.
    ref = (np.random.default_rng(0).random((rows, cols)) * 255.0).astype(np.float32)
    w._reference_frame = ref
    w._current_frame = ref
    # Check the composed image type and shape.
    out = w._compose_display_image()
    assert out is not None
    assert out.dtype == np.uint8
    assert out.shape == (rows, cols, 3)


# ----------------------------------------------------------------------
# Keep pins when results exist but the current result is not ready.
# Clear pins when the result list is empty.
# ----------------------------------------------------------------------

def _pin_grid_result():
    from src.core.dic_engine import DICResult
    rows = cols = 4
    gx, gy = np.meshgrid(np.arange(cols) * 10.0, np.arange(rows) * 10.0)
    z = np.zeros((rows, cols), np.float32)
    return DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32))


def test_pins_survive_refresh_while_current_result_not_ready(main_window):
    w = main_window
    w._results = [_pin_grid_result()]
    w._current_result = None          # stored results without a current result
    w._viewport.set_pins([(1, 1), (2, 3)], active=1)
    w._refresh_subset_picking()
    assert w._viewport.pins() == [(1, 1), (2, 3)], (
        "pins must be retained when results exist and current_result is None")


def test_pins_released_when_results_truly_gone(main_window):
    w = main_window
    w._results = [_pin_grid_result()]
    w._current_result = w._results[0]
    w._refresh_subset_picking()
    w._viewport.set_pinned_subset(2, 2)
    assert w._viewport.pinned_subset() == (2, 2)
    w._results = []
    w._current_result = None
    w._refresh_subset_picking()
    assert w._viewport.pinned_subset() == (-1, -1)


# ----------------------------------------------------------------------
# ROI auto-zoom sets its own flag; reset_view clears both zoom flags.
# ----------------------------------------------------------------------

def test_roi_autozoom_uses_a_separate_flag(main_window):
    from PySide6.QtGui import QImage
    vp = main_window._viewport
    img = QImage(200, 160, QImage.Format_Grayscale8)
    img.fill(0)
    vp.set_image(img)

    vp.fit_to_rect(10, 10, 40, 40)
    assert vp._auto_zoomed is True
    assert vp._user_zoomed is False, (
        "ROI auto-zoom must leave the user-zoom flag unset")

    # Reset clears both flags.
    vp.reset_view()
    assert vp._auto_zoomed is False and vp._user_zoomed is False


# ----------------------------------------------------------------------
# Constructed muDIC-labelled results have 25 x 40 pixel reference-grid spacing.
# Check measure conversion, correction, and moving-average recomputation
# with that spacing and an unrelated configured step of 10 pixels.
# ----------------------------------------------------------------------

def _rectangular_mudic_result(translation_x=0.0):
    """Construct a muDIC-labelled result on a rectangular reference grid."""
    rows, cols = 5, 6
    ref_x = np.tile(np.arange(cols, dtype=np.float64) * 40.0, (rows, 1))
    ref_y = np.tile(
        (np.arange(rows, dtype=np.float64) * 25.0).reshape(-1, 1), (1, cols))
    u = 0.20 * ref_x + float(translation_x)
    v = -0.10 * ref_y
    return DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.ones((rows, cols), dtype=np.float64),
        exx=np.full((rows, cols), 0.20),
        eyy=np.full((rows, cols), -0.10),
        exy=np.zeros((rows, cols), dtype=np.float64),
        grid_x=ref_x + u,
        grid_y=ref_y + v,
        backend="muDIC/Global",
    )


def test_mudic_measure_recompute_uses_saved_reference_grid_spacing():
    result = _rectangular_mudic_result()
    converted = recompute_result_strain_measure(
        result,
        STRAIN_MEASURE_GREEN_LAGRANGE,
        step=10.0,  # deliberately unrelated to the 25 x 40 px muDIC grid
        source_measure=STRAIN_MEASURE_ENGINEERING,
    )
    expected = strain_tensor_from_gradients(
        np.full(result.exx.shape, 0.20), np.zeros(result.exx.shape),
        np.zeros(result.exx.shape), np.full(result.exx.shape, -0.10),
        STRAIN_MEASURE_GREEN_LAGRANGE,
    )
    np.testing.assert_allclose(converted.exx, expected[0], atol=1e-12)
    np.testing.assert_allclose(converted.eyy, expected[1], atol=1e-12)
    np.testing.assert_allclose(converted.exy, expected[2], atol=1e-12)


def test_mudic_correction_uses_saved_reference_grid_spacing():
    from src.core.correction import (
        MODE_OUTLIERS_ONLY,
        CorrectionParameters,
        apply_correction_to_result,
    )

    result = _rectangular_mudic_result()
    corrected = apply_correction_to_result(
        result,
        CorrectionParameters(
            enabled=True, outlier_threshold=999.0,
            polyfit_window=1, polyfit_degree=0, mode=MODE_OUTLIERS_ONLY,
        ),
        step_size=10,
    )
    np.testing.assert_allclose(corrected.exx, 0.20, atol=1e-6)
    np.testing.assert_allclose(corrected.eyy, -0.10, atol=1e-6)
    np.testing.assert_allclose(corrected.exy, 0.0, atol=1e-6)


def test_mudic_temporal_recompute_uses_saved_reference_grid_spacing():
    from src.core.temporal_filter import (
        TemporalFilterParameters,
        apply_temporal_filter,
    )

    results = [_rectangular_mudic_result(i * 2.0) for i in range(5)]
    # Stored strain is deliberately wrong: accepting it unchanged must fail.
    # The expected values below must come from displacement/grid recomputation.
    for result in results:
        result.exx[:] = 9.0
        result.eyy[:] = 8.0
        result.exy[:] = 7.0
    filtered = apply_temporal_filter(
        results,
        TemporalFilterParameters(
            enabled=True, moving_avg_on=True, moving_avg_window=3),
        fps=100.0,
        recompute_strain_from_displacement=True,
        step_size=10,
        measure=STRAIN_MEASURE_ENGINEERING,
    )
    assert len(filtered) == len(results) == 5
    for result in filtered:
        np.testing.assert_allclose(result.exx, 0.20, atol=1e-6)
        np.testing.assert_allclose(result.eyy, -0.10, atol=1e-6)
        np.testing.assert_allclose(result.exy, 0.0, atol=1e-6)


def test_local_subset_backend_still_uses_configured_scalar_step():
    result = _rectangular_mudic_result()
    result.backend = "OpenCV/TplMatch"
    converted = recompute_result_strain_measure(
        result,
        STRAIN_MEASURE_GREEN_LAGRANGE,
        step=10.0,
        source_measure=STRAIN_MEASURE_ENGINEERING,
    )
    # Per grid cell u changes by 8 px.  The local backend must keep the
    # configured 10 px step (du/dx=0.8), instead of inferring muDIC spacing.
    np.testing.assert_allclose(converted.exx, 1.12, atol=1e-6)
