"""Focused tests for scalar-confidence temporal integration."""

from __future__ import annotations

import numpy as np
import pytest

import src.core.temporal_integration as temporal_integration
from src.core.dic_engine import DICResult
from src.core.temporal_integration import (
    ALGORITHM_VERSION,
    BACKEND_TAG,
    MAX_ACCEPTED_CORRECTION_FROM_RAW_PX,
    NORMAL_EIGENVALUE_RELATIVE_TOLERANCE,
    ConfidenceTemporalIntegrationParameters,
    TemporalIntegrationCancelled,
    TemporalIntegrationResourceError,
    apply_confidence_temporal_integration,
    temporal_mode_count,
)


def _result(
    u: np.ndarray,
    *,
    v: np.ndarray | None = None,
    correlation: np.ndarray | float = 1.0,
    exx_value: float = 0.0,
    affine: bool = False,
) -> DICResult:
    u_array = np.asarray(u, dtype=np.float64)
    v_array = (
        np.zeros_like(u_array)
        if v is None else np.asarray(v, dtype=np.float64)
    )
    rows, cols = u_array.shape
    ref_x = np.tile(np.arange(cols, dtype=np.float64), (rows, 1))
    ref_y = np.tile(np.arange(rows, dtype=np.float64)[:, None], (1, cols))
    corr = np.broadcast_to(
        np.asarray(correlation, dtype=np.float64), u_array.shape,
    ).copy()
    affine_field = np.full_like(u_array, 0.25) if affine else None
    return DICResult(
        displacements=np.stack((u_array, v_array), axis=-1),
        correlation=corr,
        exx=np.full_like(u_array, exx_value),
        eyy=np.zeros_like(u_array),
        exy=np.zeros_like(u_array),
        grid_x=ref_x + np.where(np.isfinite(u_array), u_array, 0.0),
        grid_y=ref_y + np.where(np.isfinite(v_array), v_array, 0.0),
        backend="test",
        affine_dudx=affine_field,
        affine_dudy=affine_field,
        affine_dvdx=affine_field,
        affine_dvdy=affine_field,
        strain_from_affine=affine,
    )


def _constant_series(
    values: list[float],
    *,
    shape: tuple[int, int] = (2, 2),
    correlations: list[float] | None = None,
) -> list[DICResult]:
    if correlations is None:
        correlations = [1.0] * len(values)
    return [
        _result(np.full(shape, value), correlation=confidence)
        for value, confidence in zip(values, correlations, strict=True)
    ]


def _params(**kwargs) -> ConfidenceTemporalIntegrationParameters:
    values = {
        "enabled": True,
        "window_frames": 5,
        "cutoff_hz": 0.0,
        "spatial_chunk_points": 2,
        "center_chunk_size": 1,
    }
    values.update(kwargs)
    return ConfidenceTemporalIntegrationParameters(**values)


def test_parameters_and_metadata_explicitly_disclaim_full_information() -> None:
    params = _params()
    metadata = params.provenance_metadata(10.0)

    assert params.cache_key() == _params(
        spatial_chunk_points=99, center_chunk_size=77,
    ).cache_key()
    assert metadata["confidence_model"] == "clip(ZNCC, 0, 1)^2"
    assert metadata["algorithm_version"] == ALGORITHM_VERSION
    assert metadata["linear_solver"] == (
        "weighted normal equations via symmetric eigendecomposition"
    )
    assert metadata["normal_eigenvalue_relative_tolerance"] == (
        NORMAL_EIGENVALUE_RELATIVE_TOLERANCE
    )
    assert metadata["requires_full_rank_at_every_robust_iteration"] is True
    assert metadata["maximum_accepted_correction_from_raw_px"] == (
        MAX_ACCEPTED_CORRECTION_FROM_RAW_PX
    )
    assert "minimum_mode_information" not in metadata
    assert "observed_component_envelope_limit" not in metadata
    assert metadata["peak_reselection"] is False
    assert metadata["uses_full_6x6_information_matrix"] is False
    assert metadata[
        "equivalent_to_validated_full_6x6_information_method"
    ] is False


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"window_frames": 2}, ValueError),
        ({"window_frames": 4}, ValueError),
        ({"cutoff_hz": -1.0}, ValueError),
        ({"spatial_chunk_points": 0}, ValueError),
        ({"center_chunk_size": True}, ValueError),
    ],
)
def test_invalid_parameters_are_rejected(kwargs, error) -> None:
    with pytest.raises(error):
        _params(**kwargs)


def test_enabled_parameters_require_explicit_window_and_cutoff() -> None:
    with pytest.raises(ValueError, match="explicit window and cutoff"):
        ConfidenceTemporalIntegrationParameters(enabled=True)
    with pytest.raises(ValueError, match="explicit window and cutoff"):
        ConfidenceTemporalIntegrationParameters(enabled=True, window_frames=21)
    disabled = ConfidenceTemporalIntegrationParameters()
    assert disabled.window_frames == 3
    assert disabled.cutoff_hz == 0.0


def test_disabled_is_an_identity_bypass() -> None:
    results = _constant_series([0.0, 1.0, 2.0])
    params = ConfidenceTemporalIntegrationParameters(enabled=False)

    output, diagnostics = apply_confidence_temporal_integration(
        results, params, effective_fps=0.0,
    )

    assert output is results
    assert diagnostics.bypass_reason == "disabled"
    assert diagnostics.integrated_samples == 0


def test_low_confidence_spike_preserves_input_u_and_correlation_reference() -> None:
    results = _constant_series(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        correlations=[1.0, 1.0, 1.0, 0.01, 1.0, 1.0, 1.0],
    )
    raw_spike = results[3].u.copy()
    raw_correlation = results[3].correlation

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(), effective_fps=10.0,
    )

    assert np.max(np.abs(output[3].u)) < 1.0e-6
    np.testing.assert_array_equal(results[3].u, raw_spike)
    assert output[3].correlation is raw_correlation
    # A five-frame window has two untouched frames on either end.
    for index in (0, 1, 5, 6):
        assert output[index] is results[index]
    assert diagnostics.integrated_samples == 3 * 4
    assert diagnostics.edge_passthrough_samples == 4 * 4


def test_missing_target_is_preserved_and_rank_failure_uses_raw_value() -> None:
    results = _constant_series([0.0] * 7)
    # Point (0, 0): an invalid target must remain invalid even with neighbours.
    results[3].displacements[0, 0, :] = np.nan
    # Point (0, 1): four DCT modes are requested, but two zero-confidence rows
    # leave only three usable rows.  The target raw value must pass.
    results[3].displacements[0, 1, 0] = 7.0
    results[1].correlation[0, 1] = 0.0
    results[2].correlation[0, 1] = 0.0
    raw_fallback_grid_x = results[3].grid_x[0, 1].copy()
    params = _params(cutoff_hz=3.0)

    output, diagnostics = apply_confidence_temporal_integration(
        results, params, effective_fps=10.0,
    )

    assert np.isnan(output[3].u[0, 0])
    assert output[3].u[0, 1] == 7.0
    np.testing.assert_array_equal(
        output[3].grid_x[0, 1], raw_fallback_grid_x,
    )
    assert diagnostics.invalid_target_samples >= 1
    assert diagnostics.insufficient_information_samples >= 1
    assert (
        diagnostics.integrated_samples
        + diagnostics.invalid_target_samples
        + diagnostics.insufficient_information_samples
        + diagnostics.large_correction_fallback_samples
        == diagnostics.interior_samples
    )


def test_numerically_rank_deficient_fit_preserves_raw_centre_bits() -> None:
    values = [0.0] * 21
    values[10] = 4.0
    correlations = [1.0e-9] * 21
    correlations[0] = 1.0
    results = _constant_series(
        values, shape=(1, 1), correlations=correlations,
    )
    results[10].displacements[0, 0, 1] = -2.0
    raw_bits = results[10].displacements.view(np.uint64).copy()
    params = ConfidenceTemporalIntegrationParameters(
        enabled=True,
        window_frames=21,
        cutoff_hz=200.0,
        spatial_chunk_points=1,
        center_chunk_size=1,
    )

    output, diagnostics = apply_confidence_temporal_integration(
        results, params, effective_fps=1000.0,
    )

    assert output is results
    np.testing.assert_array_equal(
        output[10].displacements.view(np.uint64), raw_bits,
    )
    assert diagnostics.insufficient_information_samples == 1
    assert diagnostics.large_correction_fallback_samples == 0


def test_no_usable_confidence_returns_the_original_result_list() -> None:
    results = _constant_series([0.0] * 7)
    for result in results:
        result.correlation[:] = np.nan

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(), effective_fps=10.0,
    )

    assert output is results
    assert diagnostics.bypass_reason == "no_integrable_samples"
    assert diagnostics.integrated_samples == 0
    assert diagnostics.insufficient_information_samples == diagnostics.interior_samples


def test_near_zero_confidence_cannot_apply_more_than_two_pixel_correction() -> None:
    results = _constant_series(
        [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
        correlations=[1.0e-9] * 7,
    )
    raw = [result.displacements.copy() for result in results]
    raw_centre_bits = results[3].displacements.view(np.uint64).copy()

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(), effective_fps=10.0,
    )

    np.testing.assert_array_equal(
        output[3].displacements.view(np.uint64), raw_centre_bits,
    )
    for result, original in zip(output, raw, strict=True):
        correction = np.linalg.norm(result.displacements - original, axis=2)
        assert np.nanmax(correction) <= MAX_ACCEPTED_CORRECTION_FROM_RAW_PX
    assert diagnostics.large_correction_fallback_samples >= 4
    assert diagnostics.maximum_proposed_correction_from_raw_px > 2.0


def test_float32_fallback_bits_survive_when_neighbour_rebuilds_frame() -> None:
    results: list[DICResult] = []
    for index in range(7):
        spike = 10.0 if index == 3 else 0.0
        result = _result(
            np.asarray([[spike, 0.0]], dtype=np.float32),
            v=np.asarray([[-0.0, 0.0]], dtype=np.float32),
            correlation=np.asarray([[1.0, 1.0]], dtype=np.float32),
        )
        result.displacements = result.displacements.astype(np.float32)
        result.correlation = result.correlation.astype(np.float32)
        results.append(result)
    raw_bits = results[3].displacements[0, 0].view(np.uint32).copy()
    raw_grid_x_bits = results[3].grid_x[0, 0].view(np.uint64).copy()
    raw_grid_y_bits = results[3].grid_y[0, 0].view(np.uint64).copy()

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(spatial_chunk_points=2),
        effective_fps=10.0,
    )

    assert output[3] is not results[3]
    np.testing.assert_array_equal(
        output[3].displacements[0, 0].view(np.uint32), raw_bits,
    )
    np.testing.assert_array_equal(
        output[3].grid_x[0, 0].view(np.uint64), raw_grid_x_bits,
    )
    np.testing.assert_array_equal(
        output[3].grid_y[0, 0].view(np.uint64), raw_grid_y_bits,
    )
    assert diagnostics.large_correction_fallback_samples >= 1
    assert diagnostics.large_correction_fallback_frames >= 1
    metadata = diagnostics.to_metadata(_params())
    assert metadata["large_correction_fallback_samples"] == (
        diagnostics.large_correction_fallback_samples
    )
    assert metadata["large_correction_fallback_frames"] == (
        diagnostics.large_correction_fallback_frames
    )
    assert metadata["maximum_proposed_correction_from_raw_px"] > 2.0


@pytest.mark.parametrize(
    ("raw_centre", "expected_integrated"),
    [
        (2.0, True),
        (np.nextafter(2.0, np.inf), False),
    ],
)
def test_two_pixel_correction_boundary(raw_centre, expected_integrated) -> None:
    results = _constant_series(
        [0.0, 0.0, raw_centre, 0.0, 0.0],
        shape=(1, 1),
        correlations=[1.0, 1.0, 0.0, 1.0, 1.0],
    )

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(), effective_fps=10.0,
    )

    if expected_integrated:
        assert output[2].u[0, 0] == 0.0
        assert diagnostics.large_correction_fallback_samples == 0
    else:
        assert output[2].u[0, 0] == raw_centre
        assert diagnostics.large_correction_fallback_samples == 1


def test_all_dct_modes_returns_original_results_with_zero_working_bytes() -> None:
    results = _constant_series([0.0, 1.0, 2.0, 3.0, 4.0])

    output, diagnostics = apply_confidence_temporal_integration(
        results, _params(cutoff_hz=4.0), effective_fps=10.0,
    )

    assert temporal_mode_count(5, 10.0, 4.0) == 5
    assert output is results
    assert diagnostics.basis_mode_count == 5
    assert diagnostics.integrated_samples == 0
    assert diagnostics.estimated_output_working_bytes == 0
    assert diagnostics.bypass_reason == "all_dct_modes_raw_passthrough"


@pytest.mark.parametrize("frames,cutoff,confidence", [(7, 1.0, 1.0), (3, 0.0, 1.0),
                                                      (7, 4.0, 1.0), (7, 0.0, 0.0)])
def test_affine_input_uses_grid_strain_through_save_and_filter(tmp_path, frames, cutoff, confidence):
    from src.core.dic_engine import recompute_result_strain_measure
    from src.core.io_handler import ProjectFile
    from src.core.temporal_filter import TemporalFilterParameters, apply_temporal_filter

    x = np.tile(np.arange(4), (3, 1))
    raw = [_result(0.02 * x + index, affine=True, correlation=confidence)
           for index in range(frames)]
    estimated, _ = apply_confidence_temporal_integration(
        raw, _params(cutoff_hz=cutoff), effective_fps=10.0)
    path = ProjectFile.save(tmp_path / "strain.dicproj", preset={"method": "TplMatch"},
                            results=raw, temporal_integration_results=estimated)
    restored = ProjectFile.load(path).temporal_integration_results
    assert len(restored) == frames
    filtered = apply_temporal_filter(estimated, TemporalFilterParameters(
        enabled=True, median_on=True, median_window=3), recompute_strain_from_displacement=True)
    for before, after, filtered_frame in zip(estimated, restored, filtered):
        assert not before.strain_from_affine and before.affine_dudx is None
        assert not filtered_frame.strain_from_affine
        for frame in (before, after):
            converted = recompute_result_strain_measure(frame, "green_lagrange", step=1)
            np.testing.assert_allclose(converted.exx, 0.0202, atol=1e-6)


def test_mode_count_above_limit_is_rejected() -> None:
    results = _constant_series([0.0])
    params = ConfidenceTemporalIntegrationParameters(
        enabled=True,
        window_frames=131,
        cutoff_hz=245.0,
    )

    assert temporal_mode_count(131, 1000.0, 245.0) == 65
    with pytest.raises(TemporalIntegrationResourceError, match="65 DCT modes"):
        apply_confidence_temporal_integration(
            results, params, effective_fps=1000.0,
        )


def test_output_resource_limit_rejects_request(
    monkeypatch,
) -> None:
    results = _constant_series([0.0] * 7)
    monkeypatch.setattr(temporal_integration, "MAX_OUTPUT_WORKING_BYTES", 1)

    with pytest.raises(TemporalIntegrationResourceError, match="output working"):
        apply_confidence_temporal_integration(
            results, _params(), effective_fps=10.0,
        )


def test_rebuild_uses_integrated_uv_and_clears_inconsistent_affine_fields() -> None:
    x = np.tile(np.arange(3, dtype=np.float64), (3, 1))
    results = [
        _result(scale * x, exx_value=999.0, affine=True)
        for scale in (0.0, 1.0, 2.0, 3.0, 4.0)
    ]
    params = _params(window_frames=3, spatial_chunk_points=4)

    output, diagnostics = apply_confidence_temporal_integration(
        results,
        params,
        effective_fps=10.0,
        step_size=1.0,
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        disp_reg_lambda=0.0,
        measure="engineering",
    )

    np.testing.assert_allclose(output[2].u, 2.0 * x, atol=1.0e-12)
    np.testing.assert_allclose(output[2].exx, 2.0, atol=1.0e-12)
    np.testing.assert_allclose(output[2].grid_x, x + 2.0 * x, atol=1.0e-12)
    assert output[2].affine_dudx is None
    assert output[2].strain_from_affine is False
    assert output[2].inplane_jacobian is not None
    assert output[2].backend.endswith(BACKEND_TAG)
    assert diagnostics.rebuilt_frames == 3
    for index in (0, 4):
        assert output[index].displacements is results[index].displacements
        assert not output[index].strain_from_affine
        assert output[index].affine_dudx is None
        np.testing.assert_allclose(output[index].exx, index)
        assert results[index].strain_from_affine


def test_selected_chunk_sizes_agree_within_tolerance() -> None:
    rng = np.random.default_rng(20260815)
    results = []
    for _ in range(9):
        results.append(_result(
            rng.normal(size=(3, 4)),
            v=rng.normal(size=(3, 4)),
            correlation=rng.uniform(0.2, 1.0, size=(3, 4)),
        ))

    first, first_diagnostics = apply_confidence_temporal_integration(
        results,
        _params(spatial_chunk_points=1, center_chunk_size=1),
        effective_fps=10.0,
    )
    second, second_diagnostics = apply_confidence_temporal_integration(
        results,
        _params(spatial_chunk_points=20, center_chunk_size=20),
        effective_fps=10.0,
    )

    for first_result, second_result in zip(first, second, strict=True):
        np.testing.assert_allclose(
            first_result.displacements, second_result.displacements,
            atol=1.0e-12, rtol=0.0,
        )
    assert first_diagnostics.integrated_samples == second_diagnostics.integrated_samples
    assert first_diagnostics.insufficient_information_samples == (
        second_diagnostics.insufficient_information_samples
    )


def test_progress_is_staged_and_finishes_at_each_total() -> None:
    results = _constant_series([0.0] * 7, shape=(2, 3))
    events: list[tuple[str, int, int]] = []

    output, _ = apply_confidence_temporal_integration(
        results,
        _params(spatial_chunk_points=2, center_chunk_size=2),
        effective_fps=10.0,
        progress_callback=lambda stage, done, total: events.append(
            (stage, done, total)
        ),
    )

    assert output is not results
    assert events[0] == ("integrate", 0, 6)
    assert ("integrate", 6, 6) in events
    assert events[-1] == ("rebuild", 7, 7)
    for stage in ("integrate", "rebuild"):
        stage_events = [event for event in events if event[0] == stage]
        assert [event[1] for event in stage_events] == sorted(
            event[1] for event in stage_events
        )


def test_cancellation_preserves_input_displacements() -> None:
    results = _constant_series([0.2, 0.8, -0.3, 1.1, 0.4, -0.6, 0.9, 0.1, -0.2], shape=(2, 3))
    original_arrays = [result.displacements.copy() for result in results]
    calls = 0

    def cancel_check() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 4

    with pytest.raises(TemporalIntegrationCancelled):
        apply_confidence_temporal_integration(
            results,
            _params(spatial_chunk_points=1, center_chunk_size=1),
            effective_fps=10.0,
            cancel_check=cancel_check,
        )

    for result, expected in zip(results, original_arrays, strict=True):
        np.testing.assert_array_equal(result.displacements, expected)


def test_cutoff_must_be_below_effective_nyquist() -> None:
    results = _constant_series([0.0] * 7)
    with pytest.raises(ValueError, match="Nyquist"):
        apply_confidence_temporal_integration(
            results, _params(cutoff_hz=5.0), effective_fps=10.0,
        )
