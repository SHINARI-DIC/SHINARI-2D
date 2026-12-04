"""Native input normalization, precision, and legacy engine boundaries."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from src.core import dic_engine, parallel_batch
from src.core.dic_engine import DICEngine, DICParameters
from src.core.reference_builder import build_averaged_reference
from tests.native_input_support import (
    make_blobs, max_abs_diff, nan_mismatch, render_translation,
    run_engine, unit_pattern_pair,
)


ROI = (10, 10, 240, 180)
WIDE_ROI = (20, 20, 280, 200)
METHODS = [
    {"subpixel_method": "parabola"},
    {"subpixel_method": "gaussian"},
    {"subpixel_method": "icgn", "icgn_interp": "bspline3"},
    {"subpixel_method": "icgn", "icgn_interp": "bspline5"},
]
SMALL_METHODS = [
    {"subpixel_method": "parabola", "subset_size": 21},
    {"subpixel_method": "icgn", "icgn_interp": "bspline5", "subset_size": 9},
]
WIDE_SHIFTS = [(0.31, 0.12), (0.74, -0.28), (1.26, 0.41),
               (1.92, 0.87), (2.55, 1.20)]


@pytest.fixture(scope="module")
def pattern():
    return unit_pattern_pair(20261008, 260, 200, [(0.25, 0.37), (0.65, -0.21)])


def _wide_pattern(shifts):
    blobs = make_blobs(np.random.default_rng(20261011), 320, 240, margin=45)
    ref = render_translation(blobs, 320, 240, 0.0, 0.0)
    mean, std = float(ref.mean()), float(ref.std())
    return ((ref - mean) / std,
            [(render_translation(blobs, 320, 240, dx, dy) - mean) / std
             for dx, dy in shifts])


@pytest.fixture(scope="module")
def wide_pattern():
    return _wide_pattern(WIDE_SHIFTS)


def _mapped(pattern, mapping):
    ref, frames = pattern
    return mapping(ref), [mapping(frame) for frame in frames]


def _uint16(image, mean=2000, std=638):
    return np.clip(np.rint(mean + std * image), 0, 65535).astype(np.uint16)


def _uint8(image):
    return np.clip(np.rint(110 + 40 * image), 0, 255).astype(np.uint8)


def _native_params(**overrides):
    values = dict(subset_size=21, step_size=10, search_range=10, n_workers=1)
    values.update(overrides)
    values["extra"] = {"intensity_mode": "native"}
    return DICParameters(**values)


def _assert_truth(ref, frames, roi, monkeypatch, tolerance, **params):
    actual = run_engine(ref, frames, roi, native=True, **params)
    truth = run_engine(ref, frames, roi, truth=True, monkeypatch=monkeypatch, **params)
    assert len(actual) == len(truth) > 0
    differences = []
    missing = 0
    for actual_frame, truth_frame in zip(actual, truth):
        components = (*actual_frame[:2], *truth_frame[:2])
        assert all(component.shape == components[0].shape for component in components)
        joint_valid = np.logical_and.reduce([np.isfinite(component) for component in components])
        assert joint_valid.any(), "each truth comparison frame must contain finite displacement pairs"
        for actual_component, truth_component in zip(actual_frame[:2], truth_frame[:2]):
            differences.append(max_abs_diff(actual_component, truth_component))
            missing += nan_mismatch(actual_component, truth_component)
    assert max(differences) <= tolerance
    assert missing == 0
    return actual


@pytest.mark.parametrize("invalid", ["nan", "inf", "disjoint_components"])
def test_truth_comparison_rejects_frame_without_finite_displacement_pairs(monkeypatch, invalid):
    valid = (np.zeros(2), np.zeros(2), np.ones(2))
    if invalid == "disjoint_components":
        bad = (np.array([0.0, np.nan]), np.array([np.nan, 0.0]), np.ones(2))
    else:
        bad = (np.full(2, float(invalid)), np.full(2, float(invalid)), np.ones(2))
    # An earlier valid frame must not hide an empty comparison in this frame.
    monkeypatch.setattr(f"{__name__}.run_engine",
                        lambda *args, **kwargs: [valid, bad])
    with pytest.raises(AssertionError, match="finite displacement pairs"):
        _assert_truth(None, [], ROI, monkeypatch, 0.0)


@pytest.mark.parametrize("left,right", [
    ([], []),
    ([np.nan, np.inf], [np.nan, np.inf]),
    ([0.0, np.nan], [np.nan, 0.0]),
])
def test_difference_comparison_rejects_missing_finite_values(left, right):
    with pytest.raises(AssertionError, match="finite values"):
        max_abs_diff(left, right)


def _assert_displacement_bytes(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a[0].tobytes() == b[0].tobytes()
        assert a[1].tobytes() == b[1].tobytes()




@pytest.mark.parametrize("r", [1, 61, 5000])
@pytest.mark.parametrize("subset", [9, 21])
@pytest.mark.parametrize("method", METHODS)
def test_native_matches_float64_truth_float32(pattern, monkeypatch, r, subset, method):
    ref, frames = _mapped(pattern, lambda b: np.float32(b + r))
    tolerance = 0.00002 if method["subpixel_method"] == "icgn" else (0.0003 if subset == 9 else 0.00005)
    _assert_truth(ref, frames, ROI, monkeypatch, tolerance, subset_size=subset, **method)


@pytest.mark.parametrize("mean,std", [(4000, 4000), (30500, 500), (60000, 12)])
@pytest.mark.parametrize("subset", [9, 21])
@pytest.mark.parametrize("method", METHODS)
def test_native_matches_float64_truth_uint16(pattern, monkeypatch, mean, std, subset, method):
    ref, frames = _mapped(pattern, lambda b: _uint16(b, mean, std))
    tolerance = 0.00002 if method["subpixel_method"] == "icgn" else (0.0003 if subset == 9 else 0.00005)
    _assert_truth(ref, frames, ROI, monkeypatch, tolerance, subset_size=subset, **method)


def test_native_normalization_values(pattern):
    b = pattern[0]
    image = np.float32(0.047 * b + 2.889)
    integer = _uint16(b, 30500, 500)
    records = []
    for reference, roi in ((image, ROI), (integer, ROI), (image, None)):
        engine = DICEngine(_native_params())
        reference.flags.writeable = False
        before = reference.tobytes()
        try:
            engine.set_reference_image(reference, roi)
            record = engine.intensity_normalization
            assert record == dic_engine.reference_intensity_normalization(reference, roi)
            records.append(record)
            record["region_xywh"][0] = -1
            assert engine.intensity_normalization["region_xywh"][0] >= 0
            assert reference.tobytes() == before
        finally:
            engine.close()
    assert records[0]["offset"] == float(np.float32(image[10:190, 10:250].astype(np.float64).mean()))
    assert records[0]["scale_log2"] == 10
    assert records[1]["offset"] == float(np.rint(integer[10:190, 10:250].astype(np.float64).mean()))
    assert records[1]["scale_log2"] == -3
    assert dic_engine.reference_intensity_normalization(image, None)["region_xywh"] == [0, 0, 260, 200]
    for reference, expected_count in ((np.full_like(image, np.nan), 0),
                                       (np.full_like(image, 2.5), image.size)):
        norm = dic_engine.compute_intensity_normalization(
            reference, None, integer_source=False, source_dtype="float32",
            stage="before_preprocess")
        assert norm.scale_log2 == 0
        assert norm.finite_pixel_count == expected_count
        if expected_count == 0:
            assert norm.offset == 0.0
    outside = dic_engine.reference_intensity_normalization(image, (1000, 1000, 10, 10))
    assert outside == dic_engine.reference_intensity_normalization(image, None)


@pytest.mark.parametrize("subset", [9, 21])
def test_native_small_values_and_power_of_two_invariance(pattern, subset):
    options = dict(subset_size=subset, subpixel_method="icgn", icgn_interp="bspline5")
    for scale in (1e-4, 1e-6):
        ref, frames = _mapped(pattern, lambda b: np.float32((0.047 * b + 2.889) * scale))
        result = run_engine(ref, frames, ROI, native=True, **options)
        assert all(np.isfinite(component).all() for frame in result for component in frame[:2])
    results = []
    for scale in (1.0, 2 ** -13, 2 ** 10):
        ref, frames = _mapped(pattern, lambda b: np.float32(0.047 * b + 2.889) * np.float32(scale))
        results.append(run_engine(ref, frames, ROI, native=True, **options))
    _assert_displacement_bytes(results[0], results[1])
    _assert_displacement_bytes(results[0], results[2])


@pytest.mark.parametrize("subset,tolerance", [(9, 0.0005), (21, 0.00005)])
def test_native_mean_invariance(pattern, subset, tolerance):
    results = []
    for r in (1, 61):
        ref, frames = _mapped(pattern, lambda b: np.float32(b + r))
        results.append(run_engine(ref, frames, ROI, native=True, subset_size=subset))
    assert max(max_abs_diff(a, b) for left, right in zip(*results)
               for a, b in zip(left[:2], right[:2])) <= tolerance


@pytest.mark.parametrize("strategy,method", [
    ({"update_reference": True}, SMALL_METHODS[1]),
    *[(strategy, method)
      for strategy in ({"adaptive_reference": True, "adaptive_update_threshold": 0.9999},
                       {"preprocess_blur_sigma": 1.0})
      for method in SMALL_METHODS],
])
@pytest.mark.parametrize("integer", [False, True])
def test_native_reference_strategies(wide_pattern, monkeypatch, strategy, integer, method):
    mapping = _uint16 if integer else lambda b: np.float32(2.889 + 0.047 * b)
    ref, frames = _mapped(wide_pattern, mapping)
    _assert_truth(ref, frames, WIDE_ROI, monkeypatch, 0.0001, **strategy, **method)


@pytest.mark.parametrize("method", [METHODS[0], METHODS[3]])
def test_native_global_motion(method):
    shifts = [(23.4, -11.7), (-17.6, 9.3)]
    pattern = _wide_pattern(shifts)
    offsets = []
    for native, mapping in ((True, lambda b: np.float32(2.889 + 0.047 * b)),
                            (False, _uint8)):
        ref, frames = _mapped(pattern, mapping)
        params = DICParameters(subset_size=21, search_range=10, n_workers=1,
                               global_motion_comp=True, **method)
        if native:
            params.extra["intensity_mode"] = "native"
        engine = DICEngine(params)
        current_offsets = []
        errors = []
        try:
            engine.set_reference_image(ref, WIDE_ROI)
            for frame, shift in zip(frames, shifts):
                result = engine.process_frame(frame)
                current_offsets.append(engine._backend._gm_last_offset)
                if native:
                    assert np.isfinite(result.displacements).all()
                    for index, value in enumerate(shift):
                        errors.append(np.mean((result.displacements[..., index] - value) ** 2))
            if native:
                limit = 0.001 if method["subpixel_method"] == "icgn" else 0.06
                assert np.sqrt(np.mean(errors)) <= limit
        finally:
            engine.close()
        offsets.append(current_offsets)
    # Image tracking predicts continuous positions, replacing the old coarse
    # template's quantized offsets. Check the known motion rather than that
    # obsolete approximation; final native-DIC accuracy above is unchanged.
    for current_offsets in offsets:
        np.testing.assert_allclose(current_offsets, shifts, atol=0.05, rtol=0.0)
    np.testing.assert_allclose(offsets[0], offsets[1], atol=0.05, rtol=0.0)


@pytest.mark.parametrize("method", SMALL_METHODS)
def test_native_threads_and_processes(pattern, method):
    ref, frames = _mapped(pattern, lambda b: np.float32(2.889 + 0.047 * b))
    direct = run_engine(ref, frames, ROI, native=True, n_workers=1, **method)
    threaded = run_engine(ref, frames, ROI, native=True, n_workers=4, **method)
    _assert_displacement_bytes(direct, threaded)
    with ProcessPoolExecutor(max_workers=2, initializer=parallel_batch._init_worker,
                             initargs=(ref, ROI, _native_params(**method))) as pool:
        futures = [pool.submit(parallel_batch._process_chunk, (index, [frame]))
                   for index, frame in enumerate(frames)]
        process_results = []
        for future in futures:
            _, results = future.result(timeout=120)
            for result in results:
                process_results.append((result.displacements[..., 0].astype(np.float64),
                                        result.displacements[..., 1].astype(np.float64),
                                        result.correlation.astype(np.float64)))
    _assert_displacement_bytes(direct, process_results)


def test_native_averaged_reference(pattern, monkeypatch):
    rng = np.random.default_rng(5)
    ref, targets = pattern
    frames = [np.clip(np.rint(2000 + 638 * ref + rng.normal(0, 40, ref.shape)),
                      0, 65535).astype(np.uint16) for _ in range(8)]

    class Loader:
        def total_frames(self):
            return len(frames)

        def get_frame(self, index):
            return frames[index]

        def get_analysis_frame(self, index, *, mode):
            assert mode == "native"
            return frames[index].astype(np.float32)

    average = build_averaged_reference(Loader(), n_frames=8, input_mode="native")
    assert average.dtype == np.float32
    _assert_truth(average, [_uint16(b) for b in targets], ROI, monkeypatch, 0.0001)


@pytest.mark.parametrize("method", ["TplMatch", "muDIC"])
def test_uint8_reference_rejects_other_frame_types(pattern, method):
    if method == "muDIC":
        pytest.importorskip("muDIC")
    ref, frames = _mapped(pattern, _uint8)
    engine = DICEngine(DICParameters(method=method, n_workers=1))
    try:
        engine.set_reference_image(ref, ROI)
        for dtype in (np.float32, np.uint16, np.float64):
            with pytest.raises(ValueError, match=np.dtype(dtype).name):
                engine.process_frame(frames[0].astype(dtype))
    finally:
        engine.close()


def test_float32_reference_accepts_uint8_frames(pattern):
    ref, frames = _mapped(pattern, _uint8)
    average = np.mean(np.stack([ref, *frames]).astype(np.float64), axis=0).astype(np.float32)
    results = run_engine(average, frames, ROI)
    assert all(np.isfinite(component).all() for frame in results for component in frame[:2])


@pytest.mark.parametrize("settings,reason", [
    ({"preprocess_clahe": True}, "preprocess_clahe"),
    ({"preprocess_static_layer": True}, "preprocess_static_layer"),
    ({"preprocess_clahe": True, "preprocess_static_layer": True},
     "preprocess_clahe, preprocess_static_layer"),
])
def test_native_rejects_unsupported_settings(settings, reason):
    with pytest.raises(ValueError, match=reason):
        DICEngine(_native_params(**settings))


def test_native_accepts_mudic_method():
    pytest.importorskip("muDIC")
    engine = DICEngine(_native_params(method="muDIC"))
    try:
        assert engine.intensity_normalization is None
    finally:
        engine.close()


def test_native_accepts_mixed_frame_types(pattern):
    ref = np.float32(2000 + 638 * pattern[0])
    frames = [_uint16(b) for b in pattern[1]]
    integer = run_engine(ref, frames, ROI, native=True)
    floating = run_engine(ref, [f.astype(np.float32) for f in frames], ROI, native=True)
    _assert_displacement_bytes(integer, floating)


def test_mudic_receives_original_values(wide_pattern, monkeypatch):
    pytest.importorskip("muDIC")
    ref, frames = _mapped(wide_pattern, lambda b: np.float32(2.889 + 0.047 * b))
    engine = DICEngine(_native_params(method="muDIC", n_elements_x=6,
                                      n_elements_y=5, b_spline_order=3))
    received = []
    original = engine._backend._md.image_stack_from_list

    def record(images, *args, **kwargs):
        received.extend(image.copy() for image in images)
        return original(images, *args, **kwargs)

    try:
        monkeypatch.setattr(engine._backend._md, "image_stack_from_list", record)
        engine.set_reference_image(ref, WIDE_ROI)
        engine.process_frame(frames[0])
        assert len(received) == 2
        assert all(image.dtype == np.float64 for image in received)
        assert np.array_equal(received[0], ref.astype(np.float64))
        assert np.array_equal(received[1], frames[0].astype(np.float64))
    finally:
        engine.close()


def test_mudic_native_accuracy(wide_pattern):
    pytest.importorskip("muDIC")
    for mapping in (lambda b: np.float32(2.889 + 0.047 * b),
                    lambda b: _uint16(b).astype(np.float32)):
        ref, frames = _mapped(wide_pattern, mapping)
        results = run_engine(ref, frames[:2], WIDE_ROI, native=True, method="muDIC",
                             n_elements_x=6, n_elements_y=5, b_spline_order=3)
        for (u, v, _), (dx, dy) in zip(results, WIDE_SHIFTS):
            assert np.sqrt(np.nanmean((u - dx) ** 2 + (v - dy) ** 2)) <= 0.001
