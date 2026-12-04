"""Tests for selecting, storing and converting analysis strain measures.

The cases cover parameter defaults, selected strain fields, conversion,
post-analysis fitting settings, preset metadata and corrected results.
Analysis and display selections are checked separately.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine,
    DICParameters,
    DICResult,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
    params_strain_measure,
    recompute_result_strain_measure,
    strain_fields_from_displacement,
)


# ----------------------------------------------------------
# Synthetic speckle & deformation (same convention as test_p_strain.py)
# ----------------------------------------------------------

def make_speckle(size: int = 320, seed: int = 0, sigma: float = 2.0,
                 density: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n_dots = int(size * size / density)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = (img - img.min()) / (img.max() - img.min()) * 220.0 + 20.0
    return img.astype(np.uint8)


def deform(ref: np.ndarray, exx=0.0, eyy=0.0) -> np.ndarray:
    h, w = ref.shape
    M = np.float32([[1.0 + exx, 0.0, 0.0], [0.0, 1.0 + eyy, 0.0]])
    return cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_CUBIC)


def _run(measure=None, **kw):
    extra = {} if measure is None else {"strain_measure": measure}
    p = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=15,
        update_reference=False, n_workers=1, subpixel_method="icgn",
        extra=extra, **kw,
    )
    ref = make_speckle(seed=3)
    # A 10% axial stretch separates the two strain measures in this case.
    defimg = deform(ref, exx=0.10, eyy=-0.03)
    eng = DICEngine(p)
    try:
        eng.set_reference_image(
            ref, roi=(60, 60, ref.shape[1] - 120, ref.shape[0] - 120))
        return p, eng.process_frame(defimg)
    finally:
        eng.close()


# ----------------------------------------------------------
# Parameter accessor and fallback values
# ----------------------------------------------------------

def test_measure_defaults_to_engineering_without_the_key():
    p = DICParameters(method="TplMatch")
    assert params_strain_measure(p) == STRAIN_MEASURE_ENGINEERING


@pytest.mark.parametrize("measure", [
    STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_TRUE,
])
def test_measure_round_trips_through_extra(measure):
    p = DICParameters(method="TplMatch", extra={"strain_measure": measure})
    assert params_strain_measure(p) == measure


def test_unknown_measure_is_corrected_to_engineering():
    """An unrecognized measure selects the engineering-strain fallback."""
    p = DICParameters(method="TplMatch", extra={"strain_measure": "no_such"})
    assert params_strain_measure(p) == STRAIN_MEASURE_ENGINEERING


def test_mudic_keeps_requested_measure():
    """The parameter accessor retains a requested measure for muDIC."""
    p = DICParameters(
        method="muDIC", extra={"strain_measure": STRAIN_MEASURE_GREEN_LAGRANGE})
    assert params_strain_measure(p) == STRAIN_MEASURE_GREEN_LAGRANGE


def test_adding_the_measure_does_not_add_a_dicparameters_field():
    """The strain-measure option is stored outside the dataclass field list."""
    import dataclasses
    plain = {f.name for f in dataclasses.fields(DICParameters())}
    assert "strain_measure" not in plain


# ----------------------------------------------------------
# Strain fields stored by the analysis
# ----------------------------------------------------------

def test_analysis_stores_the_selected_measure():
    _, eng_res = _run(None)
    _, gl_res = _run(STRAIN_MEASURE_GREEN_LAGRANGE)

    finite = np.isfinite(eng_res.exx) & np.isfinite(gl_res.exx)
    assert finite.sum() > 50

    # Green-Lagrange adds the quadratic term, so at 10% stretch the stored field
    # must differ from the engineering one by a clearly measurable amount.
    diff = np.nanmean(gl_res.exx[finite] - eng_res.exx[finite])
    assert diff > 1e-3, "the analysis is still storing engineering strain"

    # And it must match what the shared strain function produces for that
    # measure from the very same displacement field.
    u = gl_res.displacements[..., 0]
    v = gl_res.displacements[..., 1]
    expect_xx, _, _ = strain_fields_from_displacement(
        u, v, 12.0, measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    np.testing.assert_allclose(
        gl_res.exx[finite], expect_xx[finite], rtol=1e-5, atol=1e-7)


def test_default_analysis_matches_explicit_engineering():
    """Omitted and explicit engineering measures produce equal strain arrays."""
    _, without_key = _run(None)
    _, explicit_eng = _run(STRAIN_MEASURE_ENGINEERING)
    np.testing.assert_array_equal(without_key.exx, explicit_eng.exx)
    np.testing.assert_array_equal(without_key.eyy, explicit_eng.eyy)
    np.testing.assert_array_equal(without_key.exy, explicit_eng.exy)


# ----------------------------------------------------------
# Conversion: source_measure decides what is a no-op
# ----------------------------------------------------------

def test_conversion_is_a_no_op_when_source_equals_target():
    _, res = _run(STRAIN_MEASURE_GREEN_LAGRANGE)
    out = recompute_result_strain_measure(
        res, STRAIN_MEASURE_GREEN_LAGRANGE, step=12.0,
        source_measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    assert out is res, "asking for the stored measure must not recompute"


def _nonlinear_displacement_result(size: int = 9) -> DICResult:
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    zeros = np.zeros_like(xx)
    u = 0.001 * xx ** 3
    return DICResult(
        displacements=np.stack([u, zeros], axis=-1),
        correlation=np.ones_like(xx),
        exx=np.gradient(u, axis=1), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=xx, grid_y=yy, backend="synthetic",
    )


def test_force_recompute_updates_same_measure_with_new_window():
    """Same-measure post-processing must not be mistaken for a no-op."""
    source = _nonlinear_displacement_result()
    assert recompute_result_strain_measure(
        source, STRAIN_MEASURE_ENGINEERING, step=1.0,
        source_measure=STRAIN_MEASURE_ENGINEERING,
    ) is source

    updated = recompute_result_strain_measure(
        source, STRAIN_MEASURE_ENGINEERING, step=1.0,
        strain_window=5,
        source_measure=STRAIN_MEASURE_ENGINEERING,
        force_recompute=True,
    )
    assert updated is not source
    assert not np.allclose(updated.exx, source.exx)
    # Sum(t**4)/sum(t**2) over offsets -2..2 equals 3.4.
    assert updated.exx[4, 4] == pytest.approx(0.001 * (3 * 4**2 + 3.4))


def test_gui_recomputes_same_measure_after_window_change(main_window):
    window = main_window
    source = _nonlinear_displacement_result()
    window._result_strain_measure_value = STRAIN_MEASURE_ENGINEERING
    window._analysis_params = DICParameters(
        step_size=int(window._spin_step.value()),
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        disp_reg_lambda=0.0,
    )
    combo = window._combo_strain_measure
    combo.setCurrentIndex(combo.findData(STRAIN_MEASURE_ENGINEERING))
    blocked = window._spin_strain_window.blockSignals(True)
    try:
        window._spin_strain_window.setValue(5)
    finally:
        window._spin_strain_window.blockSignals(blocked)

    updated = window._apply_strain_measure(source)
    assert updated is not source
    expected_center = 0.001 * (3 * 4**2 + 3.4) / window._strain_measure_params()[0]
    assert updated.exx[4, 4] == pytest.approx(expected_center)


def test_gl_stored_can_be_displayed_as_engineering():
    """A stored Green-Lagrange result is converted to engineering strain."""
    _, gl_res = _run(STRAIN_MEASURE_GREEN_LAGRANGE)
    back = recompute_result_strain_measure(
        gl_res, STRAIN_MEASURE_ENGINEERING, step=12.0,
        source_measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    assert back is not gl_res, "a GL store displayed as engineering must convert"

    _, eng_res = _run(None)
    finite = np.isfinite(back.exx) & np.isfinite(eng_res.exx)
    np.testing.assert_allclose(
        back.exx[finite], eng_res.exx[finite], rtol=1e-5, atol=1e-7)


def test_conversion_defaults_treat_stored_measure_as_engineering():
    """The default source measure is engineering strain."""
    _, eng_res = _run(None)
    assert recompute_result_strain_measure(
        eng_res, STRAIN_MEASURE_ENGINEERING, step=12.0) is eng_res
    assert recompute_result_strain_measure(
        eng_res, None, step=12.0) is eng_res


# ----------------------------------------------------------
# Backward compatibility: a project analysed by an older build
# ----------------------------------------------------------

class TestStoredMeasureFromPreset:
    """Preset metadata without an analysis measure uses engineering strain."""

    def test_missing_key_means_engineering(self):
        from src.gui.app_window import MainWindow
        assert MainWindow._stored_measure_from_preset({}) == STRAIN_MEASURE_ENGINEERING
        assert MainWindow._stored_measure_from_preset(None) == STRAIN_MEASURE_ENGINEERING

    def test_display_measure_must_not_be_mistaken_for_the_stored_one(self):
        """A display selection alone does not identify the stored strain measure."""
        from src.gui.app_window import MainWindow
        old_preset = {
            "subset_size": 31,
            "strain_measure": STRAIN_MEASURE_GREEN_LAGRANGE,   # display only
            # Analysis-measure metadata is absent.
        }
        assert MainWindow._stored_measure_from_preset(old_preset) == (
            STRAIN_MEASURE_ENGINEERING)

    def test_unknown_value_falls_back_to_engineering(self):
        from src.gui.app_window import MainWindow
        assert MainWindow._stored_measure_from_preset(
            {"analysis_strain_measure": "no_such"}) == STRAIN_MEASURE_ENGINEERING

    @pytest.mark.parametrize("measure", [
        STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_GREEN_LAGRANGE,
        STRAIN_MEASURE_TRUE,
    ])
    def test_recognized_analysis_measure_is_read_from_preset(self, measure):
        from src.gui.app_window import MainWindow
        assert MainWindow._stored_measure_from_preset(
            {"analysis_strain_measure": measure}) == measure


# ----------------------------------------------------------
# The derived pipelines must not silently change the measure
# ----------------------------------------------------------

def test_correction_keeps_the_measure_it_is_given():
    """Correction retains an explicitly requested Green-Lagrange measure."""
    from src.core.correction import CorrectionParameters, apply_correction_to_result

    _, gl_res = _run(STRAIN_MEASURE_GREEN_LAGRANGE)
    cp = CorrectionParameters(enabled=True)

    as_gl = apply_correction_to_result(
        gl_res, cp, 12, measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    as_eng = apply_correction_to_result(gl_res, cp, 12)   # default: engineering

    finite = np.isfinite(as_gl.exx) & np.isfinite(as_eng.exx)
    assert finite.sum() > 50
    # The two must differ: if they did not, the measure argument would be inert.
    assert np.nanmean(as_gl.exx[finite] - as_eng.exx[finite]) > 1e-3

    # And the GL correction must match the shared routine for that measure.
    expect_xx, _, _ = strain_fields_from_displacement(
        as_gl.displacements[..., 0], as_gl.displacements[..., 1], 12.0,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    np.testing.assert_allclose(
        as_gl.exx[finite], expect_xx[finite], rtol=1e-5, atol=1e-7)


def test_correction_default_matches_explicit_engineering():
    """Omitted and explicit engineering measures give equal corrected arrays."""
    from src.core.correction import CorrectionParameters, apply_correction_to_result

    _, eng_res = _run(None)
    cp = CorrectionParameters(enabled=True)
    a = apply_correction_to_result(eng_res, cp, 12)
    b = apply_correction_to_result(
        eng_res, cp, 12, measure=STRAIN_MEASURE_ENGINEERING)
    np.testing.assert_array_equal(a.exx, b.exx)
    np.testing.assert_array_equal(a.eyy, b.eyy)
    np.testing.assert_array_equal(a.exy, b.exy)
