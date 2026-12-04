"""Image-only GMC prediction, recovery and unchanged final DIC inputs."""
import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters
from src.core.global_motion import GlobalMotionTracker


ROI = (50, 45, 160, 125)


def _image():
    rng = np.random.default_rng(20261020)
    image = cv2.GaussianBlur(rng.random((240, 360)).astype(np.float32), (0, 0), 1.0)
    return np.rint((image - image.min()) / np.ptp(image) * 255).astype(np.uint8)


def _shift(image, dx, dy=0):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]),
                          (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def _translation(dx, dy=0):
    return np.array([[1., 0., dx], [0., 1., dy]])


@pytest.mark.parametrize("mapping", [
    lambda a: a,
    lambda a: a.astype(np.uint16) * 16,
    lambda a: (a.astype(np.float32) * 0.001 + 2.889),
    lambda a: (a.astype(np.float32) * 0.125 + 1_000_000),
])
def test_tracking_uses_reference_range_for_native_inputs(mapping):
    reference = mapping(_image())
    unchanged = reference.copy()
    tracker = GlobalMotionTracker(reference, ROI)
    for dx, dy in ((0, 0), (4, -2), (12, 3)):
        matrix = tracker.update(_shift(reference, dx, dy))
        centres = np.array([[70., 70.], [180., 150.]])
        predicted = centres @ matrix[:, :2].T + matrix[:, 2] - centres
        np.testing.assert_allclose(predicted, np.tile([dx, dy], (2, 1)), atol=0.15, rtol=0)
        assert tracker.last_diagnostics["accepted"]
    np.testing.assert_array_equal(reference, unchanged)


def test_failed_blank_frame_keeps_last_accepted_image_and_recovers():
    reference = _image()
    tracker = GlobalMotionTracker(reference, ROI)
    tracker.update(reference)
    previous_matrix = tracker.update(_shift(reference, 5))
    previous_image = tracker._previous.copy()
    previous_points = tracker._points.copy()
    held = tracker.update(np.zeros_like(reference))
    np.testing.assert_array_equal(held, previous_matrix)
    np.testing.assert_array_equal(tracker._previous, previous_image)
    np.testing.assert_array_equal(tracker._points, previous_points)
    assert tracker.last_diagnostics["fallback"]
    assert tracker.last_diagnostics["held_frames"] == 1
    recovered = tracker.update(_shift(reference, 11))
    np.testing.assert_allclose(recovered, _translation(11), atol=0.15, rtol=0)
    assert tracker.last_diagnostics["accepted"]
    assert tracker.last_diagnostics["held_frames"] == 0


def test_missing_lk_output_holds_and_does_not_replace_anchor(monkeypatch):
    reference = _image()
    tracker = GlobalMotionTracker(reference, ROI)
    previous = tracker.update(reference)
    with monkeypatch.context() as patch:
        patch.setattr(cv2, "calcOpticalFlowPyrLK", lambda *args, **kwargs: (None, None, None))
        np.testing.assert_array_equal(tracker.update(_shift(reference, 3)), previous)
        assert tracker.last_diagnostics["reason"] == "forward_tracking_failed"
    recovered = tracker.update(_shift(reference, 8))
    np.testing.assert_allclose(recovered, _translation(8), atol=0.15, rtol=0)


def test_textureless_reference_has_identity_prediction_without_exception():
    tracker = GlobalMotionTracker(np.full((100, 120), 3.0, np.float32))
    np.testing.assert_array_equal(tracker.update(np.full((100, 120), 3.1, np.float32)), _translation(0))
    assert tracker.last_diagnostics["reason"] == "insufficient_reference_features"


def test_small_image_retry_preserves_large_initial_translation():
    # A 31px LK window truncates this image's pyramid before it can resolve
    # the shift; the 9px retry must still pass the same FB/RANSAC conditions.
    from tests.test_native_intensity import _wide_pattern, _mapped, WIDE_ROI
    reference, frames = _mapped(
        _wide_pattern([(23.4, -11.7), (-17.6, 9.3)]),
        lambda image: np.float32(2.889 + 0.047 * image),
    )
    tracker = GlobalMotionTracker(reference, WIDE_ROI)
    first = tracker.update(frames[0])
    assert tracker.last_diagnostics["reason"] == "tracked_small_window"
    np.testing.assert_allclose(first[:, 2], [23.4, -11.7], atol=0.15, rtol=0)
    second = tracker.update(frames[1])
    np.testing.assert_allclose(second[:, 2], [-17.6, 9.3], atol=0.15, rtol=0)


@pytest.mark.parametrize("shift", [200, 500])
def test_distant_first_image_registration_preserves_large_translation(shift):
    rng = np.random.default_rng(1101)
    reference = cv2.GaussianBlur(rng.random((768, 1024)).astype(np.float32), (0, 0), 1.)
    reference = np.rint((reference - reference.min()) / np.ptp(reference) * 255).astype(np.uint8)
    tracker = GlobalMotionTracker(reference, (100, 150, 350, 350))
    matrix = tracker.update(_shift(reference, shift))
    np.testing.assert_allclose(matrix, _translation(shift), atol=0.15, rtol=0)
    assert tracker.last_diagnostics["accepted"]
    if shift == 200:
        assert tracker.last_diagnostics["reason"] == "tracked_small_window"
    else:
        assert tracker.last_diagnostics["reason"] == "initial_feature_registration"


def test_initial_feature_registration_is_never_used_after_tracking_started(monkeypatch):
    reference = _image()
    tracker = GlobalMotionTracker(reference, ROI)
    tracker.update(_shift(reference, 3))
    def forbidden(*args):
        raise AssertionError("Initial registration must not replace a running trajectory")
    monkeypatch.setattr(tracker, "_register_initial", forbidden)
    tracker.update(np.zeros_like(reference))
    assert tracker.last_diagnostics["fallback"]


def _engine(reference, **options):
    params = DICParameters(
        subset_size=21, step_size=35, search_range=5,
        global_motion_comp=True, n_workers=1, **options,
    )
    engine = DICEngine(params)
    engine.set_reference_image(reference, ROI)
    return engine


def test_prepared_matrices_support_reordered_frames_with_fixed_reference(monkeypatch):
    reference = _image()
    engine = _engine(reference)
    initial_reference = engine._backend._ref.copy()
    initial_grid = engine._backend._poi0.copy()
    def obsolete_estimator(*args):
        raise AssertionError("The obsolete whole-image peak estimator must not be used")
    monkeypatch.setattr(engine._backend, "_estimate_global_offset", obsolete_estimator)
    try:
        for dx in (36, 4, 51):
            result = engine.process_frame(_shift(reference, dx), global_motion_transform=_translation(dx))
            np.testing.assert_allclose(result.u, dx, atol=0.15, rtol=0)
            np.testing.assert_allclose(result.v, 0, atol=0.15, rtol=0)
            assert np.nanmin(result.correlation) > 0.99
        np.testing.assert_array_equal(engine._backend._ref, initial_reference)
        np.testing.assert_array_equal(engine._backend._poi0, initial_grid)
    finally:
        engine.close()


def test_prepared_transform_changes_search_centres_per_point(monkeypatch):
    reference = _image()
    engine = _engine(reference)
    backend = engine._backend
    matrix = cv2.getRotationMatrix2D((130., 100.), 7., 1.02)
    calls = []
    def match(index, tx, ty, sx, sy, *args):
        calls.append((tx, ty, sx, sy))
        return index, sx - tx, sy - ty, sx, sy, 1.
    monkeypatch.setattr(backend, "_tplmatch_one", match)
    try:
        result = engine.process_frame(reference, global_motion_transform=matrix)
        expected = backend._poi0 @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(np.asarray(calls)[:, :2], backend._poi0, atol=0, rtol=0)
        np.testing.assert_allclose(np.asarray(calls)[:, 2:], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result.displacements.reshape(-1, 2), expected - backend._poi0, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(backend._gm_last_transform, matrix)
    finally:
        engine.close()


def test_native_final_dic_receives_float_images_not_tracking_uint8(monkeypatch):
    reference = _image().astype(np.float32) * 0.001 + 2.889
    engine = _engine(reference, extra={"intensity_mode": "native"})
    backend = engine._backend
    original = backend._tplmatch_one
    observed = []
    def match(*args, **kwargs):
        observed.append((args[5].dtype, args[6].dtype, np.any(args[6] != np.rint(args[6]))))
        return original(*args, **kwargs)
    monkeypatch.setattr(backend, "_tplmatch_one", match)
    initial_reference = backend._ref.copy()
    try:
        result = engine.process_frame(_shift(reference, 8))
        np.testing.assert_allclose(result.u, 8, atol=0.15, rtol=0)
        assert observed and all(item == (np.float32, np.float32, True) for item in observed)
        np.testing.assert_array_equal(backend._ref, initial_reference)
    finally:
        engine.close()


def test_automatic_tracking_can_continue_after_prepared_frame():
    reference = _image()
    engine = _engine(reference)
    try:
        engine.process_frame(_shift(reference, 36), global_motion_transform=_translation(36))
        result = engine.process_frame(_shift(reference, 40))
        np.testing.assert_allclose(result.u, 40, atol=0.15, rtol=0)
        engine.set_reference_image(reference, ROI)
        result = engine.process_frame(_shift(reference, 4))
        np.testing.assert_allclose(result.u, 4, atol=0.15, rtol=0)
    finally:
        engine.close()


def test_direct_engine_tracks_moving_texture_after_static_layer_removal():
    rng = np.random.default_rng(340)
    def pattern(span):
        data = cv2.GaussianBlur(rng.random((180, 280)).astype(np.float32), (0, 0), 1.)
        return (data - data.min()) / np.ptp(data) * span
    moving, static = pattern(30), pattern(190)
    reference = moving + static
    params = DICParameters(
        subset_size=21, step_size=20, search_range=5, n_workers=1,
        global_motion_comp=True, preprocess_static_layer=True,
        extra={"static_layer": static},
    )
    roi = (60, 50, 140, 100)
    tracker = GlobalMotionTracker(reference, roi, params=params)
    engine = DICEngine(params)
    engine.set_reference_image(reference, roi)
    try:
        for dx in range(2, 21, 2):
            frame = _shift(moving, dx) + static
            prepared = tracker.update(frame)
            result = engine.process_frame(frame)
        np.testing.assert_allclose(prepared[:, 2], [20, 0], atol=0.15, rtol=0)
        np.testing.assert_array_equal(prepared, engine._backend._gm_last_transform)
        assert np.isfinite(result.displacements).all()
        np.testing.assert_allclose(result.u, 20, atol=0.15, rtol=0)
        np.testing.assert_allclose(result.v, 0, atol=0.15, rtol=0)
    finally:
        engine.close()


def test_native_blur_centres_before_filtering_in_both_tracker_and_dic():
    reference = _image().astype(np.float32) * 0.125 + 1_000_000
    params = DICParameters(
        subset_size=21, step_size=35, search_range=5, n_workers=1,
        global_motion_comp=True, preprocess_blur_sigma=0.8,
        extra={"intensity_mode": "native"},
    )
    tracker = GlobalMotionTracker(reference, ROI, params=params)
    engine = DICEngine(params)
    engine.set_reference_image(reference, ROI)
    try:
        np.testing.assert_array_equal(tracker._prepare_gray(reference), engine._backend._ref)
        frame = _shift(reference, 8)
        np.testing.assert_array_equal(tracker._prepare_gray(frame), engine._backend.prepare_matching_frame(frame))
        expected = tracker.update(frame)
        result = engine.process_frame(frame)
        np.testing.assert_array_equal(expected, engine._backend._gm_last_transform)
        np.testing.assert_allclose(result.u, 8, atol=0.15, rtol=0)
        np.testing.assert_allclose(result.v, 0, atol=0.15, rtol=0)
    finally:
        engine.close()
