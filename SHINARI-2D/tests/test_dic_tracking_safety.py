"""Regression tests for local DIC tracking that marks unreliable matches as failed.

Synthetic images exercise search-edge rejection and image-edge tracking.
Stubbed match results exercise provider boundary checks, fallback selection,
and failure persistence during sequential-reference tracking. Matching-provider
stubs replace selected correlation outputs; missing values are represented by NaN.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


def _speckle(seed: int = 12, size: int = 112) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def _shift(image: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


@pytest.mark.parametrize("subpixel_method", ["parabola", "icgn"])
@pytest.mark.parametrize("n_workers", [1])
def test_cpu_template_peak_at_search_edge_fails_but_internal_peak_survives(
    subpixel_method,
    n_workers,
):
    reference = _speckle()
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=5,
        subpixel_method=subpixel_method,
        icgn_fallback="parabola",
        n_workers=n_workers,
    )

    internal = DICEngine(params)
    internal.set_reference_image(reference, roi=(23, 19, 66, 70))
    internal_result = internal.process_frame(_shift(reference, 2.0))
    # The first and last grid rows/columns are ROI-edge points, but the actual
    # response peaks are internal, so ROI geometry alone must not reject them.
    assert np.all(np.isfinite(internal_result.displacements))
    assert abs(float(np.nanmedian(internal_result.u)) - 2.0) < 0.15

    bounded = DICEngine(params)
    bounded.set_reference_image(reference, roi=(23, 19, 66, 70))
    bounded_result = bounded.process_frame(_shift(reference, 5.0))
    assert np.all(np.isnan(bounded_result.displacements))
    assert np.all(np.isnan(bounded_result.correlation))


def test_full_image_grid_preserves_observable_image_edge_points():
    reference = _speckle(size=128)
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=10,
        search_range=10,
        n_workers=1,
    )
    engine = DICEngine(params)
    engine.set_reference_image(reference)

    centers = engine._backend._poi
    half = params.subset_size // 2
    assert float(np.min(centers[:, 0])) == float(half)
    assert float(np.min(centers[:, 1])) == float(half)

    result = engine.process_frame(reference.copy())
    assert result.u.shape == (11, 11)
    assert np.all(np.isfinite(result.displacements))
    np.testing.assert_allclose(result.u, 0.0, atol=0.05)
    np.testing.assert_allclose(result.v, 0.0, atol=0.05)
    engine.close()


@pytest.mark.parametrize(
    "mode_kwargs",
    [
        {"adaptive_reference": True, "adaptive_max_fail": 2},
        {"update_reference": True, "subpixel_method": "icgn"},
    ],
)
def test_reference_update_modes_do_not_latch_full_image_edge_points(mode_kwargs):
    reference = _speckle(size=128)
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=10,
        search_range=10,
        n_workers=1,
        **mode_kwargs,
    )
    engine = DICEngine(params)
    engine.set_reference_image(reference)

    for _ in range(3):
        result = engine.process_frame(reference.copy())
        assert np.all(np.isfinite(result.displacements))

    backend = engine._backend
    if params.adaptive_reference:
        assert not np.any(backend._a_lost)
    else:
        assert not np.any(backend._sequential_lost)
    engine.close()


@pytest.mark.parametrize(
    ("roi", "dx", "dy"),
    [
        pytest.param((0, 18, 87, 76), 2.0, 0.0, id="left"),
        pytest.param((25, 18, 87, 76), -2.0, 0.0, id="right"),
        pytest.param((18, 0, 76, 87), 0.0, 2.0, id="top"),
        pytest.param((18, 25, 76, 87), 0.0, -2.0, id="bottom"),
    ],
)
@pytest.mark.parametrize(
    "mode_kwargs",
    [
        pytest.param(
            {"adaptive_reference": True, "adaptive_max_fail": 2},
            id="adaptive",
        ),
        pytest.param({"update_reference": True, "subpixel_method": "icgn"}, id="sequential"),
    ],
)
def test_edge_touching_explicit_roi_tracks_inward_nonzero_motion(
    mode_kwargs,
    roi,
    dx,
    dy,
):
    """Synthetic inward translations remain finite at the specified image edges."""
    reference = _speckle(size=112)
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=5,
        n_workers=1,
        **mode_kwargs,
    )
    engine = DICEngine(params)
    engine.set_reference_image(reference, roi=roi)

    try:
        for frame_number in range(1, 4):
            result = engine.process_frame(
                _shift(reference, dx * frame_number, dy * frame_number)
            )
            assert np.all(np.isfinite(result.displacements))
            assert float(np.median(result.u)) == pytest.approx(
                dx * frame_number,
                abs=0.2,
            )
            assert float(np.median(result.v)) == pytest.approx(
                dy * frame_number,
                abs=0.2,
            )

        backend = engine._backend
        if params.adaptive_reference:
            assert not np.any(backend._a_lost)
            assert not np.any(backend._a_fail)
        else:
            assert not np.any(backend._sequential_lost)
    finally:
        engine.close()


def test_icgn_boundary_failure_is_not_recovered_by_neighbor_seed(monkeypatch):
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=5,
        subpixel_method="icgn",
        icgn_fallback="nan",
        icgn_seed_retry=True,
        n_workers=1,
    )
    backend = OpenCVBackend(params)
    reference = _speckle(size=80)
    backend.set_reference(reference, roi=(20, 20, 40, 40))
    n = len(backend._poi)
    assert n >= 4

    def detail(i, tpx, tpy, *_args, **_kwargs):
        if i == 0:
            # Boundary sentinel: not successful and explicitly not retryable.
            return (i, False, False, np.nan, np.nan,
                    np.nan, np.nan, np.nan, np.nan, np.nan)
        return (i, True, True, tpx + 1.0, tpy,
                0.0, 0.0, 0.0, 0.0, 0.99)

    retry_calls = []
    monkeypatch.setattr(backend, "_tplmatch_one_icgn_detail", detail)
    monkeypatch.setattr(
        backend,
        "_icgn_seed_retry_one",
        lambda *args, **kwargs: retry_calls.append((args, kwargs)),
    )
    result = backend.process_frame(reference)
    assert np.all(np.isnan(result.displacements.reshape(-1, 2)[0]))
    assert retry_calls == []


def test_adaptive_reference_rejects_boundary_peak_but_keeps_internal_peak():
    reference = _speckle()
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=5,
        subpixel_method="parabola",
        adaptive_reference=True,
        n_workers=2,
    )
    internal = DICEngine(params)
    internal.set_reference_image(reference, roi=(23, 19, 66, 70))
    assert np.all(np.isfinite(
        internal.process_frame(_shift(reference, 2.0)).displacements
    ))

    bounded = DICEngine(params)
    bounded.set_reference_image(reference, roi=(23, 19, 66, 70))
    assert np.all(np.isnan(
        bounded.process_frame(_shift(reference, 5.0)).displacements
    ))


def test_legacy_global_offset_estimator_rejects_boundary_template_peak_and_uses_phase_fallback(
    monkeypatch,
):
    """The legacy diagnostic estimator (product GMC uses GlobalMotionTracker) rejects a stubbed boundary peak and uses the stubbed phase-correlation fallback."""
    params = DICParameters(global_motion_comp=True)
    backend = OpenCVBackend(params)
    backend._gm_template = np.ones((3, 3), dtype=np.uint8)
    backend._gm_reference_ds = _speckle(size=8).astype(np.float32)
    backend._gm_scale = 1
    backend._gm_ds_size = (8, 8)
    backend._gm_scale_xy = (1.0, 1.0)
    backend._gm_origin = (0.0, 0.0)
    backend._gm_min_corr = 0.5
    backend._gm_min_phase_response = 0.2

    response = np.zeros((5, 5), dtype=np.float32)
    response[2, 0] = 0.99
    monkeypatch.setattr(cv2, "matchTemplate", lambda *_args, **_kwargs: response)
    phase_calls = []

    def phase_fallback(*_args, **_kwargs):
        phase_calls.append(True)
        return ((1.25, -2.5), 0.9)

    monkeypatch.setattr(cv2, "phaseCorrelate", phase_fallback)
    offset = backend._estimate_global_offset(_speckle(seed=13, size=8))
    assert phase_calls == [True]
    assert offset == pytest.approx((1.25, -2.5))


class _BoundaryTupleProvider:
    def __init__(self, *, shift_first: bool = True):
        self.centers = None
        self.shift_first = bool(shift_first)

    def initialize(self, _reference, centers, _params):
        self.centers = np.asarray(centers, dtype=np.float64).copy()

    def match(self, _current, *, subpixel_method):
        assert subpixel_method == "parabola"
        assert self.centers is not None
        for index, (x, y) in enumerate(self.centers):
            matched_x = x + 4.0 if self.shift_first and index == 0 else x
            yield (index, matched_x - x, 0.0, matched_x, y, 0.99)

    def close(self):
        return None


def test_stub_provider_tuple_boundary_is_rejected():
    provider = _BoundaryTupleProvider()
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=4,
        subpixel_method="parabola",
        n_workers=1,
    )
    engine = DICEngine(params, zncc_provider=provider)
    reference = _speckle(size=96)
    engine.set_reference_image(reference, roi=(20, 20, 55, 55))
    result = engine.process_frame(reference)
    flat = result.displacements.reshape(-1, 2)
    assert np.all(np.isnan(flat[0]))
    assert np.all(np.isfinite(flat[1:]))


def test_stub_provider_tuple_accepts_zero_motion_at_physical_image_edge():
    provider = _BoundaryTupleProvider(shift_first=False)
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=12,
        search_range=4,
        subpixel_method="parabola",
        n_workers=1,
    )
    engine = DICEngine(params, zncc_provider=provider)
    reference = _speckle(size=96)
    engine.set_reference_image(reference)
    result = engine.process_frame(reference)
    assert np.all(np.isfinite(result.displacements))
    np.testing.assert_allclose(result.displacements, 0.0, atol=1e-8)
    engine.close()


def _install_tracking_stubs(monkeypatch):
    def match(i, tpx, tpy, _spx, _spy, _ref, current, *_args, **_kwargs):
        if i == 0 and int(current[0, 0]) == 1:
            return (i, np.nan, np.nan, np.nan, np.nan, np.nan)
        return (i, 1.0, 0.0, tpx + 1.0, tpy, 0.99)

    monkeypatch.setattr(OpenCVBackend, "_tplmatch_one", staticmethod(match))


@pytest.mark.parametrize("n_workers", [1])
def test_sequential_reference_keeps_lost_point_nan_until_reference_reset(
    monkeypatch,
    n_workers,
):
    _install_tracking_stubs(monkeypatch)
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=10,
        search_range=4,
        update_reference=True, subpixel_method="icgn",
        n_workers=n_workers,
    )
    reference = np.zeros((96, 96), dtype=np.uint8)
    failed_frame = reference.copy(); failed_frame[0, 0] = 1
    good_frame = reference.copy(); good_frame[0, 0] = 2
    engine = DICEngine(params)
    engine.set_reference_image(reference, roi=(18, 18, 60, 60))

    first = engine.process_frame(failed_frame)
    second = engine.process_frame(good_frame)
    assert np.all(np.isnan(first.displacements.reshape(-1, 2)[0]))
    assert np.all(np.isnan(second.displacements.reshape(-1, 2)[0]))
    assert np.all(np.isfinite(second.displacements.reshape(-1, 2)[1:]))

    engine.set_reference_image(reference, roi=(18, 18, 60, 60))
    after_reset = engine.process_frame(good_frame)
    assert np.all(np.isfinite(after_reset.displacements))


def test_fixed_reference_does_not_persist_a_prior_frame_failure(
    monkeypatch,
):
    _install_tracking_stubs(monkeypatch)
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=10,
        search_range=4,
        update_reference=False,
        n_workers=1,
    )
    reference = np.zeros((96, 96), dtype=np.uint8)
    failed_frame = reference.copy(); failed_frame[0, 0] = 1
    good_frame = reference.copy(); good_frame[0, 0] = 2
    engine = DICEngine(params)
    engine.set_reference_image(reference, roi=(18, 18, 60, 60))
    assert np.all(np.isnan(
        engine.process_frame(failed_frame).displacements.reshape(-1, 2)[0]
    ))
    assert np.all(np.isfinite(engine.process_frame(good_frame).displacements))
