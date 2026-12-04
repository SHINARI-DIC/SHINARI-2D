"""Test combinations of image loading, DIC analysis, and result post-processing."""

import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import dic_engine as de
from src.core.dic_engine import (
    DICResult,
    DICParameters,
    OpenCVBackend,
    muDICBackend,
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
    strain_tensor_from_gradients,
    strain_fields_from_displacement,
    icgn_gradient_reference_supported,
)
from src.core.io_handler import ImageLoader
from src.preprocess.stack_io import _sorted_image_files
from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.temporal_filter import (
    TemporalFilterParameters,
    apply_temporal_filter,
    apply_to_1d_series,
)


def test_unpadded_numbered_image_names_are_chronological(tmp_path: Path):
    for name in ("frame10.tif", "frame2.tif", "frame1.tif"):
        (tmp_path / name).touch()

    expected = ["frame1.tif", "frame2.tif", "frame10.tif"]
    assert [p.name for p in ImageLoader(str(tmp_path))._sorted_image_files()] == expected
    assert [p.name for p in _sorted_image_files(tmp_path)] == expected


def test_legacy_project_folder_order_remains_lexical(tmp_path: Path):
    for name in ("frame10.tif", "frame2.tif", "frame1.tif"):
        (tmp_path / name).touch()

    loader = ImageLoader(str(tmp_path), folder_order="lexical")
    assert [path.name for path in loader._sorted_image_files()] == [
        "frame1.tif", "frame10.tif", "frame2.tif",
    ]
    assert loader.with_range(start=1).folder_order == "lexical"
    assert ImageLoader.folder_order_for_project("1.2") == "lexical"
    assert ImageLoader.folder_order_for_project("1.8") == "natural"
    assert ImageLoader.folder_order_for_project("1.8", "lexical") == "lexical"


def test_uint16_low_range_keeps_useful_contrast(tmp_path: Path):
    loader = ImageLoader(str(tmp_path))
    image = np.array([[100, 200, 300, 4095]], dtype=np.uint16)
    converted = loader._normalize_dtype(image)

    assert converted.dtype == np.uint8
    assert len(np.unique(converted)) == image.size
    assert converted[0, 1] > converted[0, 0]
    assert converted[0, 2] > converted[0, 1]


def test_float_image_nan_does_not_destroy_finite_contrast(tmp_path: Path):
    loader = ImageLoader(str(tmp_path))
    image = np.array([[0.0, 1.0], [np.nan, 2.0]], dtype=np.float32)
    converted = loader._normalize_dtype(image)

    assert converted[0, 0] < converted[0, 1] < converted[1, 1]


@pytest.mark.parametrize("shape", [(1, 3), (3, 1)])
def test_narrow_valid_grid_does_not_raise(shape):
    yy, xx = np.indices(shape, dtype=np.float32)
    u = 2.0 * xx
    v = 3.0 * yy
    exx, eyy, exy = strain_fields_from_displacement(
        u, v, step=1.0, measure=STRAIN_MEASURE_ENGINEERING
    )

    assert exx.shape == shape
    assert eyy.shape == shape
    assert exy.shape == shape
    if shape[1] > 1:
        assert np.allclose(exx, 2.0)
    if shape[0] > 1:
        assert np.allclose(eyy, 3.0)


@pytest.mark.parametrize("dx,dy", [(20, -15), (-20, 15)])
def test_global_motion_estimate_is_signed_for_full_frame_roi(dx, dy, monkeypatch):
    rng = np.random.default_rng(123)
    reference = (rng.random((300, 300)) > 0.78).astype(np.uint8) * 255
    reference = cv2.GaussianBlur(reference, (0, 0), 2.2)
    current = cv2.warpAffine(
        reference, np.float32([[1, 0, dx], [0, 1, dy]]), (300, 300),
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    backend = OpenCVBackend(DICParameters(
        method="TplMatch", subset_size=31, step_size=30,
        search_range=15, global_motion_comp=True,
    ))
    backend.set_reference(reference)
    monkeypatch.setattr(
        cv2, "phaseCorrelate",
        lambda *_args, **_kwargs: pytest.fail(
            "high-confidence template match must not use phase fallback"),
    )

    estimated = backend._estimate_global_offset(current)

    assert estimated == pytest.approx((dx, dy), abs=2.0)


def test_global_motion_uses_textured_periphery_when_centre_is_flat():
    rng = np.random.default_rng(777)
    reference = np.full((300, 300), 128, dtype=np.uint8)
    reference[:, :70] = rng.integers(0, 256, (300, 70), dtype=np.uint8)
    reference[:, -70:] = rng.integers(0, 256, (300, 70), dtype=np.uint8)
    reference = cv2.GaussianBlur(reference, (0, 0), 1.2)
    dx, dy = 25, -12
    current = cv2.warpAffine(
        reference, np.float32([[1, 0, dx], [0, 1, dy]]), (300, 300),
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    backend = OpenCVBackend(DICParameters(
        method="TplMatch", subset_size=21, step_size=10,
        search_range=15, global_motion_comp=True,
    ))
    backend.set_reference(reference)

    assert backend._gm_template is not None
    assert float(np.std(backend._gm_template)) > 0.0
    assert backend._estimate_global_offset(current) == pytest.approx(
        (dx, dy), abs=2.0)


def test_global_motion_low_crop_correlation_uses_full_reference_phase_fallback(
    monkeypatch,
):
    """Check the phase fallback against a shift opposite to the stored seed."""
    rng = np.random.default_rng(808)
    reference = cv2.GaussianBlur(
        rng.integers(0, 256, (600, 800), dtype=np.uint8), (0, 0), 0.8)
    dx, dy = -42, 26
    current = cv2.warpAffine(
        reference, np.float32([[1, 0, dx], [0, 1, dy]]), (800, 600),
        borderMode=cv2.BORDER_WRAP,
    )
    backend = OpenCVBackend(DICParameters(
        method="TplMatch", subset_size=21, step_size=20,
        search_range=15, global_motion_comp=True,
    ))
    backend.set_reference(reference)
    backend._gm_last_offset = (18.0, -4.0)
    cached_reference = backend._gm_reference_ds.copy()
    assert max(cached_reference.shape) <= 512
    monkeypatch.setattr(
        cv2, "matchTemplate",
        lambda *_args, **_kwargs: np.zeros((1, 1), dtype=np.float32),
    )

    estimated = backend._estimate_global_offset(current)

    assert estimated == pytest.approx((dx, dy), abs=1.0)
    assert estimated != pytest.approx((18.0, -4.0))
    np.testing.assert_array_equal(backend._gm_reference_ds, cached_reference)


def test_global_motion_rejects_stale_seed_when_both_estimators_are_low_confidence(
    monkeypatch,
):
    rng = np.random.default_rng(809)
    reference = rng.integers(0, 256, (160, 180), dtype=np.uint8)
    backend = OpenCVBackend(DICParameters(
        method="TplMatch", subset_size=21, step_size=20,
        global_motion_comp=True,
    ))
    backend.set_reference(reference)
    backend._gm_last_offset = (24.0, 7.0)
    backend._gm_template = None
    monkeypatch.setattr(
        cv2, "matchTemplate",
        lambda *_args, **_kwargs: np.zeros((1, 1), dtype=np.float32),
    )
    monkeypatch.setattr(
        cv2, "phaseCorrelate",
        lambda *_args, **_kwargs: ((-30.0, 12.0), 0.01),
    )

    assert backend._estimate_global_offset(reference) == (0.0, 0.0)
    assert backend._gm_last_offset == (0.0, 0.0)


def test_mudic_increment_field_sampling_matches_rectilinear_grid_nodes():
    yy, xx = np.indices((4, 5), dtype=np.float64)
    grid_x = 1.1 * xx
    grid_y = yy
    increment = np.stack([0.1 * grid_x, np.zeros_like(grid_y)], axis=-1)

    sampled = muDICBackend._sample_rectilinear_field(
        increment, grid_x, grid_y, grid_x, grid_y,
    )

    assert np.allclose(sampled[..., 0], 0.11 * xx)
    assert np.allclose(sampled[..., 1], 0.0)


@pytest.mark.parametrize(
    "method, expected",
    [
        (
            "muDIC",
            {
                "update_reference": True,
                "global_motion_comp": False,
                "adaptive_reference": False,
                "strain_source": "grid",
            },
        ),
        (
            "TplMatch",
            {
                "update_reference": False,
                "global_motion_comp": True,
                "adaptive_reference": True,
                "strain_source": "grid",
            },
        ),
    ],
)
def test_backend_parameters_preserve_gmc_with_supported_reference_updates(method, expected):
    # GMC predicts search positions independently. Only unsupported methods
    # and the sequential/adaptive conflict still require normalization.
    # The adaptive reference keeps no IC-GN gradients, so the requested
    # IC-GN strain source is normalized to grid strain.
    params = DICParameters(
        method=method,
        subpixel_method="icgn",
        strain_source="icgn_affine",
        update_reference=True,
        global_motion_comp=True,
        adaptive_reference=True,
    )

    for name, value in expected.items():
        assert getattr(params, name) == value


@pytest.mark.parametrize(
    "update_reference, adaptive_reference, carryover, gmc, seed_retry, "
    "supported, constructed_source",
    [
        (False, False, False, False, True, True, "icgn_affine"),
        (False, False, False, True, True, False, "grid"),
        (False, False, False, False, False, False, "grid"),
        (False, False, True, True, False, True, "icgn_affine"),
        # Carry-over clears the reference updates while the parameters are
        # built, so the constructed settings keep the IC-GN gradients.
        (True, False, True, False, True, False, "icgn_affine"),
        (False, True, True, False, True, False, "icgn_affine"),
    ],
)
def test_icgn_gradient_strain_needs_a_reference_that_keeps_gradients(
    update_reference, adaptive_reference, carryover, gmc, seed_retry,
    supported, constructed_source,
):
    assert icgn_gradient_reference_supported(
        update_reference=update_reference,
        adaptive_reference=adaptive_reference,
        fixed_reference_carryover=carryover,
        global_motion_comp=gmc,
        icgn_seed_retry=seed_retry,
    ) is supported

    params = DICParameters(
        method="TplMatch",
        subpixel_method="icgn",
        strain_source="icgn_affine",
        update_reference=update_reference,
        adaptive_reference=adaptive_reference,
        fixed_reference_carryover=carryover,
        global_motion_comp=gmc,
        icgn_seed_retry=seed_retry,
    )
    assert params.strain_source == constructed_source
    assert (params.strain_source == "icgn_affine") is icgn_gradient_reference_supported(
        update_reference=params.update_reference,
        adaptive_reference=params.adaptive_reference,
        fixed_reference_carryover=params.fixed_reference_carryover,
        global_motion_comp=params.global_motion_comp,
        icgn_seed_retry=params.icgn_seed_retry,
    )


@pytest.mark.parametrize(
    "subpixel_method, icgn_fallback",
    [("parabola", "nan"), ("icgn", "parabola")],
)
def test_icgn_gradient_strain_needs_icgn_without_a_parabola_fallback(
    subpixel_method, icgn_fallback,
):
    params = DICParameters(
        method="TplMatch",
        subpixel_method=subpixel_method,
        icgn_fallback=icgn_fallback,
        strain_source="icgn_affine",
    )
    assert params.strain_source == "grid"


def test_mudic_full_frame_reference_avoids_out_of_bounds_error():
    pytest.importorskip("muDIC")
    rng = np.random.default_rng(9)
    reference = rng.integers(0, 256, (300, 300), dtype=np.uint8)
    reference = cv2.GaussianBlur(reference, (0, 0), 1.2)
    backend = muDICBackend(DICParameters(
        method="muDIC", n_elements_x=6, n_elements_y=6,
        b_spline_order=2, mudic_seed=4, mudic_max_iter=80,
        mudic_tol=0.01,
    ))
    backend.set_reference(reference)

    # Allow solver convergence failures, but reject out-of-bounds errors
    # when processing this full-frame reference image.
    try:
        backend.process_frame(reference.copy())
    except RuntimeError as exc:
        assert "out of bounds" not in str(exc).lower()


def _fake_mudic_backend(**parameter_overrides):
    rows, cols = 5, 6
    ref_y, ref_x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    ref_x *= 4.0
    ref_y *= 3.0
    u = 0.02 * ref_x ** 2 + 0.25 * ((-1.0) ** np.indices((rows, cols))[1])
    v = -0.015 * ref_y ** 2

    coords = np.zeros((1, 2, rows, cols, 2), dtype=np.float64)
    coords[0, 0, :, :, 0] = ref_x
    coords[0, 1, :, :, 0] = ref_y
    coords[0, 0, :, :, 1] = ref_x + u
    coords[0, 1, :, :, 1] = ref_y + v
    displacements = np.zeros_like(coords)
    displacements[0, 0, :, :, 1] = u
    displacements[0, 1, :, :, 1] = v
    native_strain = np.zeros((1, 2, 2, rows, cols, 2), dtype=np.float64)
    native_strain[0, 0, 0, :, :, 1] = 0.321
    native_strain[0, 1, 1, :, :, 1] = -0.123
    native_strain[0, 0, 1, :, :, 1] = 0.045
    deformation = np.zeros((1, 2, 2, rows, cols, 2), dtype=np.float64)
    deformation[:, 0, 0, :, :, :] = 1.0
    deformation[:, 1, 1, :, :, :] = 1.0
    deformation[0, 0, 0, :, :, 1] = 1.20
    deformation[0, 0, 1, :, :, 1] = 0.30
    deformation[0, 1, 0, :, :, 1] = -0.10
    deformation[0, 1, 1, :, :, 1] = 0.95

    class _Mesher:
        def __init__(self, **_kwargs):
            pass

        def mesh(self, *_args, **_kwargs):
            return object()

    class _DICInput:
        def __init__(self, *_args, **_kwargs):
            self.tol = None

    class _DICAnalysis:
        def __init__(self, _dic_input):
            pass

        def run(self):
            return type("Results", (), {"xnodesT": np.zeros((1, 1, 2))})()

    class _Fields:
        def __init__(self, *_args, **_kwargs):
            pass

        def coords(self):
            return coords

        def disp(self):
            return displacements

        def eng_strain(self):
            return native_strain

        def F(self):
            return deformation

    fake_module = type(
        "FakeMuDIC",
        (),
        {
            "image_stack_from_list": staticmethod(lambda images: images),
            "Mesher": _Mesher,
            "DICInput": _DICInput,
            "DICAnalysis": _DICAnalysis,
            "Fields": _Fields,
        },
    )
    params = DICParameters(
        method="muDIC",
        n_elements_x=4,
        n_elements_y=4,
        b_spline_order=2,
        **parameter_overrides,
    )
    backend = object.__new__(muDICBackend)
    backend.params = params
    backend._md = fake_module
    backend._ref = np.zeros((40, 48), dtype=np.uint8)
    backend._roi = None
    backend._initial_node_positions = None
    backend._current_node_positions = None
    return backend


@pytest.mark.parametrize("measure", [
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
])
def test_mudic_uses_common_strain_definition_from_spline_gradient(
    monkeypatch, measure,
):
    backend = _fake_mudic_backend(extra={"strain_measure": measure})
    monkeypatch.setattr(
        de, "recompute_result_strain_measure",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("default muDIC must retain its analytical gradient")
        ),
    )

    result = backend.process_frame(np.zeros((40, 48), dtype=np.uint8))

    expected = de.strain_tensor_from_gradients(0.20, 0.30, -0.10, -0.05, measure)
    np.testing.assert_allclose(result.exx, expected[0])
    np.testing.assert_allclose(result.eyy, expected[1])
    np.testing.assert_allclose(result.exy, expected[2])
    assert result.strain_from_affine is True
    np.testing.assert_allclose(result.affine_dudx, 0.20)
    np.testing.assert_allclose(result.affine_dudy, 0.30)
    np.testing.assert_allclose(result.affine_dvdx, -0.10)
    np.testing.assert_allclose(result.affine_dvdy, -0.05)
    assert not np.allclose(result.exx, 0.321)


@pytest.mark.parametrize(
    "parameter_overrides",
    [
        {"displacement_smoothing_sigma": 1.0},
        {"strain_window": 3},
        {"disp_reg_lambda": 20.0},
    ],
)
def test_mudic_applies_requested_displacement_postprocessing(
    monkeypatch, parameter_overrides,
):
    backend = _fake_mudic_backend(**parameter_overrides)
    calls = []
    original = de.recompute_result_strain_measure

    def _capture(result, measure, step, **kwargs):
        calls.append((result, measure, step, kwargs))
        return original(result, measure, step, **kwargs)

    monkeypatch.setattr(de, "recompute_result_strain_measure", _capture)

    result = backend.process_frame(np.zeros((40, 48), dtype=np.uint8))

    assert len(calls) == 1
    raw, measure, step, kwargs = calls[0]
    assert measure == STRAIN_MEASURE_ENGINEERING
    assert step == pytest.approx(backend.params.step_size)
    assert kwargs["displacement_smoothing_sigma"] == pytest.approx(
        backend.params.displacement_smoothing_sigma
    )
    assert kwargs["strain_window"] == backend.params.strain_window
    assert kwargs["disp_reg_lambda"] == pytest.approx(
        backend.params.disp_reg_lambda
    )
    assert kwargs["source_measure"] == STRAIN_MEASURE_ENGINEERING
    assert kwargs["force_recompute"] is True
    assert result is not raw
    assert not np.allclose(result.exx, 0.321)
    assert result.strain_from_affine is False


def test_mudic_internal_solver_failure_is_not_reported_as_zero_motion(monkeypatch):
    pytest.importorskip("muDIC")
    correlate_module = importlib.import_module("muDIC.solver.correlate")
    rng = np.random.default_rng(1)
    reference = (rng.random((64, 64)) * 255).astype(np.uint8)
    backend = muDICBackend(DICParameters(
        method="muDIC", subset_size=15, step_size=5,
        b_spline_order=3, n_elements_x=6, n_elements_y=6,
        mudic_seed=5, mudic_max_iter=3,
    ))
    backend.set_reference(reference, roi=(8, 8, 48, 48))

    def _forced_solver_failure(*args, **kwargs):
        raise RuntimeError("forced solver failure")

    monkeypatch.setattr(
        correlate_module, "correlate_img_to_ref_spline", _forced_solver_failure,
    )
    with pytest.raises(RuntimeError):
        backend.process_frame(reference.copy())


def test_temporal_filter_missing_sample_does_not_depress_valid_neighbours():
    params = TemporalFilterParameters(
        enabled=True, moving_avg_on=True, moving_avg_window=3
    )
    values = np.array([10.0, 10.0, np.nan, 10.0, 10.0])
    filtered = apply_to_1d_series(values, params, fps=100.0)

    assert np.isnan(filtered[2])
    assert np.allclose(filtered[[0, 1, 3, 4]], 10.0)


def test_hampel_removes_spike_on_constant_background():
    params = TemporalFilterParameters(
        enabled=True, hampel_on=True, hampel_window=7, hampel_n_sigma=3.0
    )
    values = np.array([0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0])

    filtered = apply_to_1d_series(values, params, fps=100.0)

    assert np.allclose(filtered, 0.0)


def test_short_butterworth_series_is_actually_filtered():
    params = TemporalFilterParameters(
        enabled=True, lowpass_on=True, lowpass_hz=2.0, butter_order=4
    )
    values = np.array([0.0, 1.0] * 5)

    filtered = apply_to_1d_series(values, params, fps=20.0)

    assert not np.array_equal(filtered, values)


def _affine_time_results(values):
    yy, xx = np.mgrid[0:3, 0:4].astype(np.float32)
    z = np.zeros_like(xx)
    out = []
    for value in values:
        dudx = np.full_like(xx, value, dtype=np.float64)
        dudy = np.zeros_like(dudx)
        dvdx = np.zeros_like(dudx)
        dvdy = np.zeros_like(dudx)
        exx, eyy, exy = strain_tensor_from_gradients(
            dudx, dudy, dvdx, dvdy, STRAIN_MEASURE_GREEN_LAGRANGE)
        out.append(DICResult(
            displacements=np.stack([z, z], axis=-1),
            correlation=np.ones_like(z),
            exx=exx, eyy=eyy, exy=exy,
            grid_x=xx, grid_y=yy,
            affine_dudx=dudx, affine_dudy=dudy,
            affine_dvdx=dvdx, affine_dvdy=dvdy,
            strain_from_affine=True,
        ))
    return out


def test_detrend_filter_does_not_touch_affine_gradients():
    results = _affine_time_results([0.123] * 5)
    filtered = apply_temporal_filter(
        results, TemporalFilterParameters(enabled=True, detrend_on=True),
        fps=100.0, recompute_strain_from_displacement=True,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    assert filtered is results
    assert filtered[0].strain_from_affine is True
    assert np.all(filtered[0].affine_dudx == 0.123)
    assert filtered[0].exx == pytest.approx(0.5 * ((1 + 0.123) ** 2 - 1))


def test_protected_stages_leave_filtered_affine_gradients_intact():
    results = _affine_time_results([0.123] * 5)
    filtered = apply_temporal_filter(
        results, TemporalFilterParameters(
            enabled=True, detrend_on=True,
            moving_avg_on=True, moving_avg_window=3),
        fps=100.0, recompute_strain_from_displacement=True,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    assert filtered is not results
    assert np.all(np.abs(filtered[2].affine_dudx - 0.123) < 1e-12)
    assert filtered[2].exx == pytest.approx(0.5 * ((1 + 0.123) ** 2 - 1))


def test_effective_filter_preserves_and_filters_affine_gradient_source():
    results = _affine_time_results([0.0, 0.0, 0.9, 0.0, 0.0])
    filtered = apply_temporal_filter(
        results,
        TemporalFilterParameters(
            enabled=True, moving_avg_on=True, moving_avg_window=3),
        fps=100.0, recompute_strain_from_displacement=True,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    expected_dudx = 0.3
    expected_exx = 0.5 * ((1.0 + expected_dudx) ** 2 - 1.0)
    assert filtered[2].strain_from_affine is True
    assert np.allclose(filtered[2].affine_dudx, expected_dudx)
    assert np.allclose(filtered[2].exx, expected_exx)
    assert not np.allclose(filtered[2].exx, 0.0)


def test_noop_correction_reuses_result_with_affine_strain_source():
    result = _affine_time_results([0.123])[0]
    corrected = apply_correction_to_result(
        result,
        CorrectionParameters(enabled=True, outlier_threshold=100.0),
        step_size=1,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    assert corrected is result
    assert corrected.strain_from_affine is True


def test_all_points_correction_smooths_affine_gradient_even_when_u_v_are_flat():
    yy, xx = np.mgrid[0:7, 0:7].astype(np.float64)
    zeros = np.zeros_like(xx)
    dudx = np.full_like(xx, 0.1)
    dudx[3, 3] = 10.0
    result = DICResult(
        displacements=np.stack([zeros, zeros], axis=-1),
        correlation=np.ones_like(xx),
        exx=dudx.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=xx, grid_y=yy,
        affine_dudx=dudx, affine_dudy=zeros.copy(),
        affine_dvdx=zeros.copy(), affine_dvdy=zeros.copy(),
        strain_from_affine=True,
    )

    corrected = apply_correction_to_result(
        result,
        CorrectionParameters(
            enabled=True, mode="all_points",
            outlier_threshold=100.0, polyfit_window=2, polyfit_degree=1,
        ),
        step_size=1,
    )

    assert corrected is not result
    assert corrected.strain_from_affine is True
    assert corrected.affine_dudx[3, 3] < 10.0
    assert corrected.exx[3, 3] < 10.0


def test_actual_correction_preserves_affine_gradient_source():
    result = _affine_time_results([0.1])[0]
    # Use a grid large enough for local fitting and place matching displacement
    # and affine-gradient outliers at the centre.
    yy, xx = np.mgrid[0:7, 0:7].astype(np.float32)
    z = np.zeros_like(xx)
    u = z.copy()
    u[3, 3] = 50.0
    dudx = np.full_like(xx, 0.1, dtype=np.float64)
    dudx[3, 3] = 5.0
    dudy = np.zeros_like(dudx)
    dvdx = np.zeros_like(dudx)
    dvdy = np.zeros_like(dudx)
    exx, eyy, exy = strain_tensor_from_gradients(
        dudx, dudy, dvdx, dvdy, STRAIN_MEASURE_GREEN_LAGRANGE)
    result = DICResult(
        displacements=np.stack([u, z], axis=-1),
        correlation=np.ones_like(z), exx=exx, eyy=eyy, exy=exy,
        grid_x=xx + u, grid_y=yy,
        affine_dudx=dudx, affine_dudy=dudy,
        affine_dvdx=dvdx, affine_dvdy=dvdy,
        strain_from_affine=True,
    )

    corrected = apply_correction_to_result(
        result,
        CorrectionParameters(
            enabled=True, outlier_threshold=2.0,
            polyfit_window=2, polyfit_degree=1),
        step_size=1,
        measure=STRAIN_MEASURE_GREEN_LAGRANGE,
    )

    assert corrected.strain_from_affine is True
    assert corrected.affine_dudx[3, 3] == pytest.approx(0.1, abs=1e-6)
    expected_exx = 0.5 * ((1.0 + corrected.affine_dudx) ** 2 - 1.0)
    np.testing.assert_allclose(corrected.exx, expected_exx)


def test_mudic_bspline_rejects_too_few_elements():
    with pytest.raises(ValueError, match="B-spline"):
        DICParameters(
            method="muDIC", n_elements_x=3, n_elements_y=10,
            b_spline_order=3,
        )


@pytest.mark.parametrize(
    "measure", [STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_TRUE])
def test_main_temporal_worker_preserves_measure_and_effective_fps(
        monkeypatch, measure):
    """Check strain-measure and effective-FPS arguments passed by the worker."""
    from src.core import correction, temporal_filter
    from src.gui.app_window import _TemporalFilterWorker

    captured = {}
    monkeypatch.setattr(
        correction, "apply_correction_to_result",
        lambda result, *_args, **kwargs: (
            captured.setdefault("correction_measure", kwargs["measure"]), result)[1],
    )

    def fake_filter(results, _params, **kwargs):
        captured.update(filter_kwargs=kwargs)
        return results

    monkeypatch.setattr(temporal_filter, "apply_temporal_filter", fake_filter)
    worker = _TemporalFilterWorker(
        [object()],
        TemporalFilterParameters(enabled=True, lowpass_on=True),
        correction_params=CorrectionParameters(enabled=True),
        fps=1000.0,
        frame_step=10,
        source_measure=measure,
    )

    worker.run()

    assert captured["correction_measure"] == measure
    assert captured["filter_kwargs"]["measure"] == measure
    assert captured["filter_kwargs"]["fps"] == pytest.approx(100.0)
    assert captured["filter_kwargs"]["recompute_strain_from_displacement"] is True
