"""Focused product tests for same-centre progressive subset matching."""

from __future__ import annotations

import pickle

import cv2
import numpy as np
import pytest

import src.core.progressive_dic as progressive_dic
import src.core.dic_engine as dic_engine_module
from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core.progressive_dic import (
    PROGRESSIVE_SUBSET_EXTRA_KEY,
    ProgressiveSubsetConfig,
    match_progressive_point,
    match_seeded_subset_with_expansion,
    progressive_subset_config_from_params,
)


def _speckle(height: int = 128, width: int = 128, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    impulses = np.zeros((height, width), dtype=np.float32)
    count = height * width // 12
    impulses[
        rng.integers(0, height, count),
        rng.integers(0, width, count),
    ] = rng.uniform(80.0, 255.0, count)
    blurred = cv2.GaussianBlur(impulses, (0, 0), 1.1)
    scaled = 15.0 + 235.0 * blurred / max(float(blurred.max()), 1.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _translate(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _enabled_extra(**overrides):
    value = {
        "enabled": True,
        "start_subset_size": 33,
        "subset_step": 4,
        "refine_search_radii": [4, 8, 12],
    }
    value.update(overrides)
    return {PROGRESSIVE_SUBSET_EXTRA_KEY: value}


def _run(
    reference: np.ndarray,
    current: np.ndarray,
    params: DICParameters,
    roi=None,
):
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, roi=roi)
        result = engine.process_frame(current)
        diagnostics = engine.last_progressive_diagnostics
        return result, diagnostics
    finally:
        engine.close()


def _assert_array_bit_identical(left: np.ndarray, right: np.ndarray) -> None:
    assert left.dtype == right.dtype
    assert left.shape == right.shape
    assert left.tobytes() == right.tobytes()


def test_config_builds_requested_sequence_and_pickle_roundtrips() -> None:
    config = ProgressiveSubsetConfig(
        enabled=True,
        start_subset_size=33,
        subset_step=4,
        refine_search_radii=(4, 8, 12),
    )
    assert config.subset_sequence(15) == (33, 29, 25, 21, 17, 15)

    params = DICParameters(
        subset_size=15,
        search_range=20,
        extra={PROGRESSIVE_SUBSET_EXTRA_KEY: config.to_extra_value()},
    )
    restored = pickle.loads(pickle.dumps(params))
    assert progressive_subset_config_from_params(restored) == config


def test_disabled_config_is_a_strict_noop_even_with_stale_numbers() -> None:
    reference = _speckle(seed=10)
    current = _translate(reference, 2.4, -1.2)
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=11,
        search_range=15,
        subpixel_method="gaussian",
        n_workers=1,
    )
    baseline, baseline_diag = _run(reference, current, DICParameters(**common))
    disabled, disabled_diag = _run(
        reference,
        current,
        DICParameters(
            **common,
            extra={
                PROGRESSIVE_SUBSET_EXTRA_KEY: {
                    "enabled": False,
                    "start_subset_size": -8,
                    "subset_step": -3,
                    "refine_search_radii": [],
                    "retired_old_key": "ignored while disabled",
                }
            },
        ),
    )

    for name in (
        "displacements", "correlation", "exx", "eyy", "exy",
        "grid_x", "grid_y", "inplane_jacobian",
    ):
        _assert_array_bit_identical(
            np.asarray(getattr(baseline, name)), np.asarray(getattr(disabled, name))
        )
    assert baseline.backend == disabled.backend == "OpenCV/TplMatch"
    assert baseline.progressive_diagnostics is None
    assert disabled.progressive_diagnostics is None
    assert baseline.progressive_subset_size is None
    assert disabled.progressive_subset_size is None
    assert baseline_diag == disabled_diag == {}


@pytest.mark.parametrize(
    "override, message",
    [
        ({"method": "muDIC"}, "method must be TplMatch"),
        ({"update_reference": True}, "update_reference must be disabled"),
        ({"adaptive_reference": True}, "adaptive_reference must be disabled"),
        ({"global_motion_comp": True}, "global_motion_comp must be disabled"),
    ],
)
def test_unsupported_modes_are_rejected_explicitly(override, message) -> None:
    values = dict(
        method="TplMatch",
        subset_size=15,
        search_range=15,
        subpixel_method="gaussian",
        extra=_enabled_extra(),
    )
    values.update(override)
    with pytest.raises(ValueError, match=message):
        DICParameters(**values)


def test_progressive_icgn_rejects_uncollected_affine_strain() -> None:
    with pytest.raises(
        ValueError,
        match="strain_source must be grid with progressive IC-GN",
    ):
        DICParameters(
            method="TplMatch",
            subset_size=15,
            search_range=15,
            subpixel_method="icgn",
            strain_source="icgn_affine",
            extra=_enabled_extra(),
        )


@pytest.mark.parametrize("selected_size", [15, 33])
def test_progressive_icgn_refines_only_the_selected_subset(
    monkeypatch, selected_size,
) -> None:
    reference = _speckle(height=128, width=128, seed=91)
    observed_shapes = []
    observed_seeds = []
    refined_shapes = []

    def selected_match(*_args, **_kwargs):
        return progressive_dic.ProgressivePointMatch(
            selected_size == 15,
            "ok" if selected_size == 15 else "subset_29:synthetic_stop",
            displacement_xy=(1.25, -0.5),
            correlation=0.77,
            selected_subset_size=selected_size,
            completed_subsets=(33, 29, 25, 21, 17, 15)
            if selected_size == 15 else (33,),
        )

    def fake_precompute(template, ring, edges):
        observed_shapes.append(tuple(template.shape))
        return ("prepared", tuple(template.shape))

    def fake_refine(
        _precomp, _current, _x0, _y0, p_init,
        _max_iter, _conv_tol, _interp,
    ):
        refined_shapes.append(_precomp[1])
        observed_seeds.append(tuple(float(value) for value in p_init))
        return (1.125, -0.625, 0.0, 0.0, 0.0, 0.0, 0.93, True)

    monkeypatch.setattr(
        dic_engine_module, "match_progressive_point", selected_match
    )
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_precompute", staticmethod(fake_precompute)
    )
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_refine", staticmethod(fake_refine)
    )
    result, diagnostics = _run(
        reference,
        reference,
        DICParameters(
            method="TplMatch",
            subset_size=15,
            step_size=15,
            search_range=15,
            subpixel_method="icgn",
            n_workers=1,
            extra=_enabled_extra(),
        ),
        roi=(32, 32, 64, 64),
    )

    np.testing.assert_allclose(result.u, 1.125)
    np.testing.assert_allclose(result.v, -0.625)
    np.testing.assert_allclose(result.correlation, 0.93)
    np.testing.assert_array_equal(
        result.progressive_subset_size,
        np.full(result.u.shape, selected_size, dtype=np.uint32),
    )
    assert (selected_size, selected_size) in observed_shapes
    assert refined_shapes and all(shape == (selected_size, selected_size) for shape in refined_shapes)
    assert observed_seeds
    assert all(seed == (1.25, 0.0, 0.0, -0.5, 0.0, 0.0)
               for seed in observed_seeds)
    assert diagnostics["icgn_refinement_attempt_count"] == result.u.size
    assert diagnostics["icgn_refinement_success_count"] == result.u.size
    assert diagnostics["icgn_refinement_retained_count"] == 0


@pytest.mark.parametrize("fallback", ["nan", "parabola"])
def test_progressive_icgn_failure_retains_the_progressive_result(
    monkeypatch, fallback,
) -> None:
    reference = _speckle(height=128, width=128, seed=92)

    def retained_match(*_args, **_kwargs):
        return progressive_dic.ProgressivePointMatch(
            False,
            "subset_29:synthetic_stop",
            displacement_xy=(1.25, -0.5),
            correlation=0.77,
            selected_subset_size=33,
            completed_subsets=(33,),
        )

    def rejected_refine(*_args, **_kwargs):
        return (9.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.1, True)

    monkeypatch.setattr(
        dic_engine_module, "match_progressive_point", retained_match
    )
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_refine", staticmethod(rejected_refine)
    )
    result, diagnostics = _run(
        reference,
        reference,
        DICParameters(
            method="TplMatch",
            subset_size=15,
            step_size=15,
            search_range=15,
            subpixel_method="icgn",
            icgn_fallback=fallback,
            n_workers=1,
            extra=_enabled_extra(),
        ),
        roi=(32, 32, 64, 64),
    )

    np.testing.assert_allclose(result.u, 1.25)
    np.testing.assert_allclose(result.v, -0.5)
    np.testing.assert_allclose(result.correlation, 0.77)
    assert diagnostics["single_pass_fallback_count"] == 0
    assert diagnostics["icgn_refinement_attempt_count"] == result.u.size
    assert diagnostics["icgn_refinement_success_count"] == 0
    assert diagnostics["icgn_refinement_retained_count"] == result.u.size


def test_progressive_icgn_does_not_enter_neighbor_seed_retry(
    monkeypatch,
) -> None:
    reference = _speckle(height=128, width=128, seed=93)
    current = _translate(reference, 0.37, -0.28)

    def forbidden_retry(*_args, **_kwargs):
        raise AssertionError("neighbor-seeded retry bypassed the progressive chain")

    monkeypatch.setattr(
        OpenCVBackend, "_icgn_seed_retry_pass", forbidden_retry
    )
    result, diagnostics = _run(
        reference,
        current,
        DICParameters(
            method="TplMatch",
            subset_size=15,
            step_size=15,
            search_range=15,
            subpixel_method="icgn",
            icgn_seed_retry=True,
            n_workers=1,
            extra=_enabled_extra(),
        ),
        roi=(32, 32, 64, 64),
    )

    assert np.isfinite(result.u).all()
    assert diagnostics["icgn_refinement_attempt_count"] == result.u.size


def test_progressive_icgn_improves_known_subpixel_translation() -> None:
    from tests.icgn_truth_support import DEFAULT_SEED, TruthCase, generate_pair

    expected_u, expected_v = 0.37, -0.28
    reference, current, _ = generate_pair(
        TruthCase.make_translation(expected_u, expected_v),
        shape=(192, 192), seed=DEFAULT_SEED,
    )
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=11,
        search_range=15,
        n_workers=1,
        extra=_enabled_extra(),
    )
    parabola, _ = _run(
        reference,
        current,
        DICParameters(**common, subpixel_method="parabola"),
        roi=(40, 40, 96, 96),
    )
    icgn, diagnostics = _run(
        reference,
        current,
        DICParameters(**common, subpixel_method="icgn"),
        roi=(40, 40, 96, 96),
    )

    parabola_error = np.hypot(
        parabola.u - expected_u, parabola.v - expected_v
    )
    icgn_error = np.hypot(icgn.u - expected_u, icgn.v - expected_v)
    assert float(np.nanmedian(icgn_error)) < 0.02
    assert float(np.nanmedian(icgn_error)) < float(
        np.nanmedian(parabola_error)
    )
    assert diagnostics["icgn_refinement_success_count"] == icgn.u.size


def test_progressive_icgn_threaded_and_serial_results_match() -> None:
    reference = _speckle(height=192, width=192, seed=102)
    current = _translate(reference, 0.37, -0.28)
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=11,
        search_range=15,
        subpixel_method="icgn",
        extra=_enabled_extra(),
    )
    serial, serial_diagnostics = _run(
        reference,
        current,
        DICParameters(**common, n_workers=1),
        roi=(40, 40, 96, 96),
    )
    threaded, threaded_diagnostics = _run(
        reference,
        current,
        DICParameters(**common, n_workers=4),
        roi=(40, 40, 96, 96),
    )

    for name in (
        "displacements", "correlation", "exx", "eyy", "exy",
        "grid_x", "grid_y", "inplane_jacobian",
    ):
        _assert_array_bit_identical(
            np.asarray(getattr(serial, name)),
            np.asarray(getattr(threaded, name)),
        )
    _assert_array_bit_identical(
        serial.progressive_subset_size,
        threaded.progressive_subset_size,
    )
    assert threaded_diagnostics == serial_diagnostics


def test_engine_revalidates_a_progressive_mapping_mutated_after_construction() -> None:
    params = DICParameters(method="muDIC", subset_size=15, search_range=15)
    params.extra[PROGRESSIVE_SUBSET_EXTRA_KEY] = _enabled_extra()[
        PROGRESSIVE_SUBSET_EXTRA_KEY
    ]
    with pytest.raises(ValueError, match="method must be TplMatch"):
        DICEngine(params)


@pytest.mark.parametrize(
    "value, message",
    [
        ({"enabled": True, "start_subset_size": 32}, "must be odd"),
        ({"enabled": True, "subset_step": 3}, "positive even"),
        ({"enabled": True, "refine_search_radii": [8, 4]}, "strictly increasing"),
        ({"enabled": True, "refine_search_radii": [4, 16]}, "search_range"),
        ({"enabled": True, "typo": 1}, "unknown"),
    ],
)
def test_invalid_progressive_schema_fails_closed(value, message) -> None:
    with pytest.raises(ValueError, match=message):
        DICParameters(
            subset_size=15,
            search_range=15,
            extra={PROGRESSIVE_SUBSET_EXTRA_KEY: value},
        )


def test_seeded_match_expands_4_to_8_when_peak_hits_first_boundary() -> None:
    reference = _speckle(seed=22)
    # Exactly four pixels places the true peak on the first local boundary;
    # the radius-eight retry must move that same peak into the interior.
    current = _translate(reference, 4.0, 0.0)
    expanded = match_seeded_subset_with_expansion(
        reference,
        current,
        (64.0, 64.0),
        (0.0, 0.0),
        subset_size=15,
        search_radii=(4, 8, 12),
        capture_radius=15,
        subpixel_method="gaussian",
        subpixel_offset=OpenCVBackend._subpixel_offset,
    )

    assert expanded.attempted_radii == (4, 8)
    assert expanded.boundary_expansion_count == 1
    assert expanded.match.success
    assert expanded.match.displacement_xy is not None
    assert expanded.match.displacement_xy[0] == pytest.approx(4.0, abs=0.2)
    assert expanded.match.displacement_xy[1] == pytest.approx(0.0, abs=0.2)


def test_boundary_expansion_schedule_reaches_12_before_accepting(monkeypatch) -> None:
    attempted = []

    def fake_match(*_args, search_radius, **_kwargs):
        attempted.append(search_radius)
        if search_radius < 12:
            return progressive_dic.SeededSubsetMatch(
                False,
                "best_peak_on_search_boundary",
                search_radius=search_radius,
            )
        return progressive_dic.SeededSubsetMatch(
            True,
            "ok",
            displacement_xy=(1.0, 2.0),
            correlation=0.9,
            search_radius=search_radius,
        )

    monkeypatch.setattr(progressive_dic, "match_seeded_subset", fake_match)
    image = np.zeros((5, 5), dtype=np.uint8)
    expanded = match_seeded_subset_with_expansion(
        image,
        image,
        (2.0, 2.0),
        (0.0, 0.0),
        subset_size=15,
        search_radii=(4, 8, 12),
        capture_radius=15,
        subpixel_method="gaussian",
        subpixel_offset=OpenCVBackend._subpixel_offset,
    )

    assert attempted == [4, 8, 12]
    assert expanded.attempted_radii == (4, 8, 12)
    assert expanded.boundary_expansion_count == 2
    assert expanded.match.success


def test_progressive_point_completes_33_to_15_at_same_center() -> None:
    reference = _speckle(seed=31)
    current = _translate(reference, 5.25, -3.4)
    match = match_progressive_point(
        reference,
        current,
        (64.0, 64.0),
        subset_sequence=(33, 29, 25, 21, 17, 15),
        capture_radius=15,
        refine_search_radii=(4, 8, 12),
        subpixel_method="gaussian",
        subpixel_offset=OpenCVBackend._subpixel_offset,
    )

    assert match.success, match.status
    assert match.selected_subset_size == 15
    assert match.completed_subsets == (33, 29, 25, 21, 17, 15)
    assert match.displacement_xy is not None
    assert match.displacement_xy[0] == pytest.approx(5.25, abs=0.35)
    assert match.displacement_xy[1] == pytest.approx(-3.4, abs=0.35)


def test_progressive_point_retains_last_success_when_smaller_stage_fails(
    monkeypatch,
) -> None:
    first = progressive_dic.SeededSubsetMatch(
        True,
        "ok",
        displacement_xy=(1.0, -2.0),
        correlation=0.81,
        search_radius=15,
    )
    staged = iter((
        progressive_dic.ExpandedSubsetMatch(
            progressive_dic.SeededSubsetMatch(
                True,
                "ok",
                displacement_xy=(1.25, -2.25),
                correlation=0.92,
                search_radius=4,
            ),
            (4,),
        ),
        progressive_dic.ExpandedSubsetMatch(
            progressive_dic.SeededSubsetMatch(
                False,
                "synthetic_stop",
                correlation=0.17,
                search_radius=4,
            ),
            (4,),
        ),
    ))

    monkeypatch.setattr(
        progressive_dic, "match_seeded_subset", lambda *_args, **_kwargs: first
    )
    monkeypatch.setattr(
        progressive_dic,
        "match_seeded_subset_with_expansion",
        lambda *_args, **_kwargs: next(staged),
    )
    image = np.zeros((64, 64), dtype=np.uint8)
    match = match_progressive_point(
        image,
        image,
        (32.0, 32.0),
        subset_sequence=(33, 29, 25, 21),
        capture_radius=15,
        refine_search_radii=(4, 8, 12),
        subpixel_method="gaussian",
        subpixel_offset=OpenCVBackend._subpixel_offset,
    )

    assert match.success is False
    assert match.status == "subset_25:synthetic_stop"
    assert match.selected_subset_size == 29
    assert match.completed_subsets == (33, 29)
    assert match.displacement_xy == (1.25, -2.25)
    assert match.correlation == pytest.approx(0.92)


def test_engine_uses_retained_larger_subset_without_ordinary_fallback(
    monkeypatch,
) -> None:
    reference = _speckle(height=96, width=96, seed=39)

    def retained_match(*_args, **_kwargs):
        return progressive_dic.ProgressivePointMatch(
            False,
            "subset_29:synthetic_stop",
            displacement_xy=(1.25, -0.5),
            correlation=0.77,
            selected_subset_size=33,
            completed_subsets=(33,),
            attempted_refine_radii=((4,),),
        )

    monkeypatch.setattr(
        dic_engine_module, "match_progressive_point", retained_match
    )
    result, diagnostics = _run(
        reference,
        reference,
        DICParameters(
            method="TplMatch",
            subset_size=15,
            step_size=15,
            search_range=15,
            subpixel_method="gaussian",
            n_workers=1,
            extra=_enabled_extra(),
        ),
    )

    np.testing.assert_allclose(result.u, 1.25)
    np.testing.assert_allclose(result.v, -0.5)
    np.testing.assert_allclose(result.correlation, 0.77)
    np.testing.assert_array_equal(
        result.progressive_subset_size,
        np.full(result.u.shape, 33, dtype=np.uint32),
    )
    assert diagnostics["target_subset_success_count"] == 0
    assert diagnostics["intermediate_subset_return_count"] == result.u.size
    assert diagnostics["progressive_success_count"] == result.u.size
    assert diagnostics["single_pass_fallback_count"] == 0


@pytest.mark.parametrize("subpixel_method", ["gaussian", "icgn"])
def test_engine_keeps_target_grid_and_exactly_falls_back_at_image_edges(
    subpixel_method,
) -> None:
    reference = _speckle(height=96, width=96, seed=44)
    current = _translate(reference, 3.0, 2.0)
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=15,
        search_range=15,
        subpixel_method=subpixel_method,
        n_workers=1,
    )
    ordinary, _ = _run(reference, current, DICParameters(**common))
    progressive, diagnostics = _run(
        reference,
        current,
        DICParameters(**common, extra=_enabled_extra()),
    )

    # Grid creation remains governed only by the target subset (15), not the
    # largest internal template (33).
    _assert_array_bit_identical(ordinary.ref_x, progressive.ref_x)
    _assert_array_bit_identical(ordinary.ref_y, progressive.ref_y)
    assert ordinary.u.shape == progressive.u.shape == (6, 6)

    # The top-left target point fits a 15-pixel subset but not the full 33-pixel search domain.
    # It therefore runs the exact pre-existing single-pass operation.
    assert progressive.u[0, 0].tobytes() == ordinary.u[0, 0].tobytes()
    assert progressive.v[0, 0].tobytes() == ordinary.v[0, 0].tobytes()
    assert (
        progressive.correlation[0, 0].tobytes()
        == ordinary.correlation[0, 0].tobytes()
    )

    assert diagnostics["point_count"] == 36
    assert diagnostics["progressive_success_count"] > 0
    assert diagnostics["single_pass_fallback_count"] > 0
    assert (
        diagnostics["progressive_success_count"]
        + diagnostics["single_pass_fallback_count"]
        == diagnostics["point_count"]
    )
    assert (
        diagnostics["single_pass_fallback_success_count"]
        + diagnostics["single_pass_fallback_failure_count"]
        == diagnostics["single_pass_fallback_count"]
    )
    assert diagnostics["fallback_reasons"]
    assert progressive.progressive_diagnostics == diagnostics
    assert progressive.progressive_subset_size is not None
    assert progressive.progressive_subset_size.dtype == np.uint32
    finite = np.isfinite(progressive.u) & np.isfinite(progressive.correlation)
    assert np.all(progressive.progressive_subset_size[finite] == 15)
    assert np.all(progressive.progressive_subset_size[~finite] == 0)
    assert progressive.backend == "OpenCV/TplMatch+ProgressiveSubset"


def test_all_point_progressive_failure_is_bit_exact_single_pass_fallback() -> None:
    # A flat S33 reference fails the progressive texture gate at every point.
    # The product result must still be exactly the pre-existing S15 operation.
    reference = np.full((96, 96), 127, dtype=np.uint8)
    current = reference.copy()
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=15,
        search_range=15,
        subpixel_method="gaussian",
        n_workers=1,
    )
    ordinary, _ = _run(reference, current, DICParameters(**common))
    progressive, diagnostics = _run(
        reference,
        current,
        DICParameters(**common, extra=_enabled_extra()),
    )

    for name in (
        "displacements", "correlation", "exx", "eyy", "exy",
        "grid_x", "grid_y", "inplane_jacobian",
    ):
        _assert_array_bit_identical(
            np.asarray(getattr(ordinary, name)), np.asarray(getattr(progressive, name))
        )
    assert diagnostics["progressive_success_count"] == 0
    assert diagnostics["single_pass_fallback_count"] == diagnostics["point_count"]
    assert sum(diagnostics["fallback_reasons"].values()) == diagnostics["point_count"]
    expected_sizes = np.where(
        np.isfinite(progressive.u) & np.isfinite(progressive.correlation),
        15,
        0,
    ).astype(np.uint32)
    np.testing.assert_array_equal(
        progressive.progressive_subset_size, expected_sizes
    )


def test_progressive_threaded_and_serial_results_match() -> None:
    reference = _speckle(height=160, width=160, seed=58)
    current = _translate(reference, 4.3, -2.2)
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=9,
        search_range=15,
        subpixel_method="gaussian",
        extra=_enabled_extra(),
    )
    serial, serial_diag = _run(
        reference, current, DICParameters(**common, n_workers=1)
    )
    threaded, threaded_diag = _run(
        reference, current, DICParameters(**common, n_workers=4)
    )

    for name in (
        "displacements", "correlation", "exx", "eyy", "exy",
        "grid_x", "grid_y", "inplane_jacobian",
    ):
        _assert_array_bit_identical(
            np.asarray(getattr(serial, name)), np.asarray(getattr(threaded, name))
        )
    assert threaded_diag == serial_diag
    _assert_array_bit_identical(
        serial.progressive_subset_size, threaded.progressive_subset_size
    )


def test_progressive_frame_process_parallel_matches_and_returns_diagnostics() -> None:
    from src.core.parallel_batch import iter_chunk_results

    reference = _speckle(height=128, width=128, seed=73)
    frames = [_translate(reference, 2.0 + index, -1.0) for index in range(3)]
    common = dict(
        method="TplMatch",
        subset_size=15,
        step_size=13,
        search_range=15,
        subpixel_method="gaussian",
        n_workers=1,
        extra=_enabled_extra(),
    )

    serial_engine = DICEngine(DICParameters(**common))
    try:
        serial_engine.set_reference_image(reference)
        serial = [serial_engine.process_frame(frame) for frame in frames]
    finally:
        serial_engine.close()
    parallel = [
        result
        for _start, _frames, chunk_results in iter_chunk_results(
            reference,
            None,
            DICParameters(**common),
            frames,
            n_procs=2,
            chunk=1,
        )
        for result in chunk_results
    ]

    assert len(parallel) == len(serial)
    for expected, actual in zip(serial, parallel):
        _assert_array_bit_identical(expected.displacements, actual.displacements)
        _assert_array_bit_identical(expected.correlation, actual.correlation)
        assert actual.progressive_diagnostics == expected.progressive_diagnostics
        assert actual.progressive_diagnostics is not None
        _assert_array_bit_identical(
            expected.progressive_subset_size, actual.progressive_subset_size
        )
