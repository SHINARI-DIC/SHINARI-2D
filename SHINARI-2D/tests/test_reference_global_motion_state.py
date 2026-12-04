"""State and coordinate invariants for GMC plus renewed references.

These tests prescribe accepted local matches to isolate state propagation.
Real-image matching and independently rendered ground truth are exercised in
test_reference_global_motion_numeric.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core.global_motion import GlobalMotionEstimate
from src.core.parallel_batch import iter_chunk_results, should_use_parallel


def _matrix(x=0., y=0., angle=0., scale=1.):
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    return np.array([[c, -s, x], [s, c, y]], dtype=np.float64)


@pytest.fixture
def engine_factory():
    engines = []
    def make(mode="sequential", method="TplMatch"):
        image = np.random.default_rng(421).integers(20, 235, (160, 180), dtype=np.uint8)
        engine = DICEngine(DICParameters(
            method=method, subset_size=21, step_size=20, search_range=15,
            subpixel_method="icgn" if mode == "sequential" else "parabola",
            global_motion_comp=True, update_reference=mode == "sequential",
            adaptive_reference=mode == "adaptive", n_workers=1))
        engine.set_reference_image(image, (40, 40, 65, 65))
        engines.append(engine)
        return engine, image
    yield make
    for engine in engines:
        engine.close()


def _local_matches(monkeypatch, engine, state, mode):
    backend = engine._backend
    if mode == "sequential":
        def match(index, tx, ty, sx, sy, *args, **kwargs):
            state.setdefault("template_centres", []).append((tx, ty))
            state.setdefault("search_centres", []).append((sx, sy))
            cx, cy = state["positions"][index]
            return index, cx-tx, cy-ty, cx, cy, 1.
        # Sequential points are matched by a shared kernel that calls the
        # class's static matcher (also used by the point-parallel route), so
        # the prescribed match replaces it on the class, not the instance.
        monkeypatch.setattr(OpenCVBackend, "_tplmatch_one", staticmethod(match))
    else:
        def adaptive(curr, displacement, scores, new_poi, half, ss, search_centres=None):
            state["search_centres"] = search_centres.copy()
            accepted = state.get("accepted", np.ones(len(new_poi), dtype=bool))
            backend._a_fail[:] = ~accepted
            backend._a_pos[accepted] = state["positions"][accepted]
            new_poi[:] = backend._a_pos
            # Preserve the old finite result on a soft failure, as the product
            # adaptive path does below T_min before its lost-point limit.
            displacement[:] = new_poi - backend._poi0
            scores[:] = np.where(accepted, 1., .1)
        monkeypatch.setattr(backend, "_match_adaptive", adaptive)


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_relative_map_preserves_local_motion_without_adding_global_twice(monkeypatch, engine_factory, mode):
    engine, image = engine_factory(mode)
    initial = engine._backend._poi0.copy()
    state = {"positions": initial + [8.25, .5]}
    _local_matches(monkeypatch, engine, state, mode)
    first = _matrix(8.)
    engine.process_frame(image, global_motion_transform=GlobalMotionEstimate(first, True))
    previous = state["positions"].astype(np.float32)
    second = _matrix(17., -3., .04, 1.03)
    # Independent homogeneous-coordinate composition, not the product helper.
    t1 = np.vstack((first, [0., 0., 1.]))
    t2 = np.vstack((second, [0., 0., 1.]))
    homogeneous = np.column_stack((previous, np.ones(len(previous))))
    predicted = (homogeneous @ (t2 @ np.linalg.inv(t1)).T)[:, :2]
    state["positions"] = predicted + [.125, -.25]
    result = engine.process_frame(image, global_motion_transform=GlobalMotionEstimate(second, True))
    np.testing.assert_allclose(engine.last_search_centres, predicted, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.displacements.reshape(-1, 2), state["positions"] - initial,
                               atol=8e-6, rtol=0)
    if mode == "sequential":
        np.testing.assert_array_equal(state["template_centres"][-len(initial):], previous)
    detached = engine.last_search_centres
    detached[:] = 0
    np.testing.assert_allclose(engine.last_search_centres, predicted, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_held_global_map_does_not_reanchor_local_success(monkeypatch, engine_factory, mode):
    engine, image = engine_factory(mode)
    backend = engine._backend
    initial = backend._poi0.copy()
    state = {"positions": initial + [8., 0.]}
    _local_matches(monkeypatch, engine, state, mode)
    engine.process_frame(image, global_motion_transform=GlobalMotionEstimate(_matrix(8.), True))
    anchor = backend._gm_material_coordinates.copy()
    state["positions"] = initial + [12., 0.]
    engine.process_frame(image, global_motion_transform=GlobalMotionEstimate(_matrix(8.), False))
    np.testing.assert_array_equal(engine.last_search_centres, initial + [8., 0.])
    np.testing.assert_array_equal(backend._gm_material_coordinates, anchor)
    state["positions"] = initial + [20., 0.]
    result = engine.process_frame(image, global_motion_transform=GlobalMotionEstimate(_matrix(20.), True))
    np.testing.assert_array_equal(engine.last_search_centres, initial + [20., 0.])
    np.testing.assert_array_equal(result.u, np.full(result.u.shape, 20.))


def test_adaptive_finite_held_displacement_does_not_count_as_success(monkeypatch, engine_factory):
    engine, image = engine_factory("adaptive")
    backend = engine._backend
    initial = backend._poi0.copy()
    state = {"positions": initial + [8., 0.]}
    _local_matches(monkeypatch, engine, state, "adaptive")
    engine.process_frame(image, global_motion_transform=_matrix(8.))
    state["positions"] = initial + [12., 0.]
    state["accepted"] = np.ones(len(initial), bool)
    state["accepted"][0] = False
    held = engine.process_frame(image, global_motion_transform=_matrix(12.))
    assert held.u.flat[0] == 8.  # finite held output is not an accepted match
    state["accepted"][:] = True
    state["positions"] = initial + [20., 0.]
    engine.process_frame(image, global_motion_transform=_matrix(20.))
    np.testing.assert_array_equal(engine.last_search_centres, initial + [20., 0.])


def test_sequential_lost_point_stays_lost_with_global_predictions(monkeypatch, engine_factory):
    engine, image = engine_factory()
    initial = engine._backend._poi0.copy()
    state = {"positions": initial.astype(float) + [8., 0.]}
    state["positions"][0] = np.nan
    _local_matches(monkeypatch, engine, state, "sequential")
    first = engine.process_frame(image, global_motion_transform=_matrix(8.))
    assert np.isnan(first.u.flat[0])
    state["positions"] = initial + [20., 0.]
    second = engine.process_frame(image, global_motion_transform=_matrix(20.))
    assert np.isnan(second.u.flat[0])
    assert np.isfinite(second.u.ravel()[1:]).all()


def test_automatic_tracking_resumes_from_last_accepted_prepass_image(monkeypatch, engine_factory):
    engine, image = engine_factory()
    backend = engine._backend
    initial = backend._poi0.copy()
    state = {"positions": initial + [8., 0.]}
    _local_matches(monkeypatch, engine, state, "sequential")
    accepted_image = image.copy()
    failed_image = np.flipud(image).copy()
    engine.process_frame(accepted_image, global_motion_transform=GlobalMotionEstimate(_matrix(8.), True))
    state["positions"] = initial + [12., 0.]
    engine.process_frame(failed_image, global_motion_transform=GlobalMotionEstimate(_matrix(8.), False))
    seen = []
    monkeypatch.setattr(backend._global_motion_tracker, "reanchor",
                        lambda anchor_image, matrix: seen.append((anchor_image.copy(), matrix.copy())))
    def update(_):
        backend._global_motion_tracker.last_diagnostics = {"accepted": True}
        return _matrix(20.)
    monkeypatch.setattr(backend._global_motion_tracker, "update", update)
    state["positions"] = initial + [20., 0.]
    engine.process_frame(image)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0][0], accepted_image)
    np.testing.assert_array_equal(seen[0][1], _matrix(8.))
    np.testing.assert_array_equal(engine.last_search_centres, initial + [20., 0.])


@pytest.mark.parametrize("mode", ["sequential", "adaptive"])
def test_combined_modes_keep_frame_dependency(engine_factory, mode):
    engine, image = engine_factory(mode)
    assert not should_use_parallel(engine.params, n_frames=300)
    with pytest.raises(ValueError, match="update_reference/adaptive_reference"):
        list(iter_chunk_results(ref=image, roi=None, params=engine.params,
                                frame_iter=[image], n_procs=2))
