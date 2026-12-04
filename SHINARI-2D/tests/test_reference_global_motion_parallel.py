"""Image-based checks of point parallelism with GMC and renewed references.

Numerical accuracy and serial/parallel equality are separate assertions.  The
continuous renderer has independent image coordinates; no DIC result is used
to create the next frame or its expected displacement.
"""
from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters
from src.core.global_motion import GlobalMotionEstimate
from tests.test_reference_global_motion_numeric import ContinuousTexture


@pytest.fixture
def engine_factory():
    engines = []

    def make(reference, mode, method="icgn", workers=2,
             roi=(65, 65, 145, 145), search=5, global_motion=True, **kwargs):
        engine = DICEngine(DICParameters(
            subset_size=31, step_size=22, search_range=search,
            update_reference=mode == "sequential",
            adaptive_reference=mode == "adaptive", global_motion_comp=global_motion,
            subpixel_method=method, icgn_interp="bspline5", icgn_fallback="nan",
            n_workers=workers, extra={"intensity_mode": "native"}, **kwargs,
        ))
        engines.append(engine)
        engine.set_reference_image(reference, roi=roi)
        return engine

    yield make
    for engine in engines:
        engine.close()


def _observe_chunk_execution(monkeypatch, engine):
    """Observe real executor jobs without replacing any image calculation."""
    pool = engine._backend._get_pool()
    assert pool is not None and pool._max_workers == 2
    original_map = pool.map
    calls, worker_names = [], []

    def observed_map(function, ranges, **kwargs):
        ranges = list(ranges)
        calls.append(ranges)

        def observed_chunk(bounds):
            worker_names.append(threading.current_thread().name)
            return function(bounds)

        return original_map(observed_chunk, ranges, **kwargs)

    monkeypatch.setattr(pool, "map", observed_map)
    return calls, worker_names


def _assert_state_equal(serial, parallel, mode):
    for name in ("_poi", "_poi0", "_gm_material_coordinates",
                 "_gm_last_transform", "_sequential_lost"):
        np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name))
    if mode == "sequential":
        np.testing.assert_array_equal(serial._ref, parallel._ref)
    else:
        for name in ("_a_pos", "_a_template_offset", "_a_fail", "_a_lost"):
            np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name))
        for left, right in zip(serial._a_tmpl, parallel._a_tmpl):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("mode,method", [
    ("sequential", "icgn"),
    ("adaptive", "parabola"), ("adaptive", "gaussian"), ("adaptive", "icgn"),
])
def test_gmc_reference_point_parallelism_matches_one_worker(
    monkeypatch, engine_factory, mode, method,
):
    texture = ContinuousTexture(shape=(260, 340), seed=202610211)
    reference = texture.image()
    # A high, valid update threshold ensures that fractional motion replaces
    # adaptive templates, so the comparison covers their per-point state too.
    serial, parallel = [
        engine_factory(reference, mode, method, workers=workers,
                       adaptive_update_threshold=.995)
        for workers in (1, 2)
    ]
    sb, pb = serial._backend, parallel._backend
    assert len(sb._poi0) == len(pb._poi0) == 36
    control = (
        engine_factory(reference, mode, method, workers=1, search=50,
                       global_motion=False, adaptive_update_threshold=.995)
        if mode == "adaptive" and method != "icgn" else None
    )
    calls, worker_names = _observe_chunk_execution(monkeypatch, parallel)
    diagnostics, updates = [], 0
    for frame_index, shift in enumerate(((12.25, -2.5), (28.5, 1.25), (37.75, 3.5))):
        image = texture.image(offset=shift)
        old_templates = list(pb._a_tmpl) if mode == "adaptive" else None
        one, two = [engine.process_frame(image) for engine in (serial, parallel)]
        assert sb._n_workers == 1 and sb._pool is None
        assert pb._n_workers == 2 and pb._pool is not None
        # A created executor alone does not prove entry into the >=32-point
        # branch. Each frame must submit chunks covering all points once.
        assert len(calls) == frame_index + 1
        covered = [i for lo, hi in calls[-1] for i in range(lo, hi)]
        assert covered == list(range(36))
        assert worker_names and all(name.startswith("dic-subset") for name in worker_names)

        np.testing.assert_array_equal(one.displacements, two.displacements)
        np.testing.assert_array_equal(one.correlation, two.correlation)
        np.testing.assert_array_equal(serial.last_search_centres, parallel.last_search_centres)
        _assert_state_equal(sb, pb, mode)
        failed = int(np.count_nonzero(~np.isfinite(two.displacements).all(axis=-1)))
        assert failed == 0
        assert np.isfinite(two.correlation).all()
        truth = np.broadcast_to(shift, two.displacements.shape)
        # Adaptive three-point interpolation retains method-dependent bias.
        # Report its truth error and compare with the ordinary search rather
        # than declaring a new precision limit for this parallelism test.
        # Here its maximum component error is 0.448 px or less, also observed
        # without GMC in baseline 834700d. Keep that control in the test.
        if control is not None:
            ordinary = control.process_frame(image)
            # Enlarging the search patch changes OpenCV's float reductions;
            # only this different-search control permits that rounding error.
            np.testing.assert_allclose(two.displacements, ordinary.displacements,
                                       atol=1e-5, rtol=0)
            np.testing.assert_allclose(two.correlation, ordinary.correlation,
                                       atol=1e-6, rtol=0)
        else:
            tolerance = .025 if method == "icgn" else .15
            np.testing.assert_allclose(two.displacements, truth, atol=tolerance, rtol=0)
        diagnostics.append({
            "frame": frame_index, "points": 36, "failed": failed,
            "max_component_error_px": float(np.max(np.abs(two.displacements - truth))),
            "parallel_max_difference_px": float(np.max(np.abs(one.displacements - two.displacements))),
        })
        if old_templates is not None:
            updates += sum(old is not new for old, new in zip(old_templates, pb._a_tmpl))
    if mode == "adaptive":
        assert updates > 0, "Actual template replacement must be exercised"
    print(json.dumps({"case": "point_parallelism", "mode": mode, "method": method,
                      "adaptive_updates": updates, "frames": diagnostics}))


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_setting_new_reference_clears_prior_gmc_and_lost_state(engine_factory, mode):
    previous_texture = ContinuousTexture(shape=(260, 340), seed=202610211)
    engine = engine_factory(previous_texture.image(), mode, adaptive_max_fail=1)
    backend = engine._backend
    first_transform = np.array([[1., 0., 12.], [0., 1., -2.]])
    # The supplied prediction differs from the actual motion. The material
    # anchors therefore acquire nonzero local residuals before the reset.
    first = engine.process_frame(previous_texture.image(offset=(12.25, -2.5)),
                                 global_motion_transform=first_transform)
    assert np.isfinite(first.displacements).all()
    assert np.max(np.abs(backend._gm_material_coordinates - backend._poi0)) > .2
    assert backend._global_motion_external_anchor is not None
    failed = engine.process_frame(np.zeros((260, 340), dtype=np.float32),
                                  global_motion_transform=GlobalMotionEstimate(first_transform, False))
    assert np.isnan(failed.displacements).all()
    lost = backend._a_lost if mode == "adaptive" else backend._sequential_lost
    assert lost.all()

    texture = ContinuousTexture(shape=(260, 340), seed=202610219)
    origin = np.array([7.5, -1.25])
    reference = texture.image(offset=origin)
    roi = (50, 50, 167, 145)  # 42 new points, unlike the old 36-point grid.
    engine.set_reference_image(reference, roi=roi)
    fresh = engine_factory(reference, mode, roi=roi, adaptive_max_fail=1)
    assert len(backend._poi0) == 42
    assert backend._global_motion_external_anchor is None
    assert backend.last_search_centres is None
    assert backend.last_global_motion_diagnostics is None
    np.testing.assert_array_equal(backend._gm_last_transform, np.eye(3)[:2])
    np.testing.assert_array_equal(backend._gm_material_coordinates, backend._poi0)
    assert not backend._sequential_lost.any()
    if mode == "adaptive":
        assert not backend._a_lost.any() and not backend._a_fail.any()
    _assert_state_equal(backend, fresh._backend, mode)

    diagnostics = []
    for shift in ((-10.5, 1.75), (-27.25, -2.5)):
        image = texture.image(offset=origin + shift)
        # Isolate reset behavior from the image-only tracker's capture limits.
        # Both engines still perform real local image matching at 42 points.
        transform = np.array([[1., 0., shift[0]], [0., 1., shift[1]]])
        reused_result, fresh_result = [
            item.process_frame(image, global_motion_transform=transform)
            for item in (engine, fresh)
        ]
        np.testing.assert_array_equal(reused_result.displacements, fresh_result.displacements)
        np.testing.assert_array_equal(reused_result.correlation, fresh_result.correlation)
        np.testing.assert_array_equal(engine.last_search_centres, fresh.last_search_centres)
        _assert_state_equal(backend, fresh._backend, mode)
        truth = np.broadcast_to(shift, reused_result.displacements.shape)
        failed = int(np.count_nonzero(~np.isfinite(reused_result.displacements).all(axis=-1)))
        assert failed == 0
        np.testing.assert_allclose(reused_result.displacements, truth, atol=.025, rtol=0)
        diagnostics.append({"points": 42, "failed": failed,
                            "max_component_error_px": float(np.max(np.abs(reused_result.displacements - truth)))})
    print(json.dumps({"case": "reference_reset", "mode": mode, "frames": diagnostics}))
