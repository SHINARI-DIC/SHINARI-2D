"""Shared intensity conditioning for uint8 inputs and averaged references.

Checks cover exact source-byte preservation, reference-derived offset and
scale, independent float64 correlation, and provider agreement.
"""

import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine,
    DICParameters,
    preprocess_for_dic,
    reference_intensity_normalization,
)
from tests.native_input_support import (
    dense_pattern_pair,
    run_engine,
    to_uint8,
    unit_pattern_pair,
)


SHIFTS = [(0.25, 0.37), (0.65, -0.21)]
ROI = (10, 10, 400, 320)
METHODS = [
    pytest.param({"subpixel_method": "parabola"}, id="parabola"),
    pytest.param({"subpixel_method": "gaussian"}, id="gaussian"),
    pytest.param({"subpixel_method": "icgn", "icgn_interp": "bspline3"}, id="icgn-bspline3"),
    pytest.param({"subpixel_method": "icgn", "icgn_interp": "bspline5"}, id="icgn-bspline5"),
]
TWO_METHODS = [METHODS[0], METHODS[3]]


@pytest.fixture(scope="module")
def dense_pattern():
    return dense_pattern_pair(20261008, 420, 340, SHIFTS)


@pytest.fixture(scope="module")
def sparse_pattern():
    return unit_pattern_pair(20261008, 420, 340, SHIFTS)


def _params(**overrides):
    settings = dict(subset_size=21, step_size=10, search_range=10,
                    method="TplMatch", subpixel_method="parabola", n_workers=1)
    settings.update(overrides)
    return DICParameters(**settings)


def _mapped(pattern, mean=128, std=15):
    ref, frames = pattern
    return to_uint8(ref, mean, std), [to_uint8(f, mean, std) for f in frames]


def _averaged_reference(dense_pattern):
    ref = dense_pattern[0]
    stills = [
        np.clip(np.rint(128.0 + 15.0 * ref
                       + np.random.default_rng(seed).normal(0.0, 1.0, ref.shape)),
                0, 255).astype(np.uint8)
        for seed in (1, 2, 3)
    ]
    return np.mean(np.stack(stills).astype(np.float64), axis=0).astype(np.float32)


def _undo_transform(array, normalization):
    return (array / np.float32(2.0 ** normalization["scale_log2"])
            + np.float32(normalization["offset"]))


def _uvcorr(result):
    displacements = np.asarray(result.displacements)
    return (displacements[..., 0].astype(np.float64),
            displacements[..., 1].astype(np.float64),
            np.asarray(result.correlation).astype(np.float64))


def _pointwise_differences(actual, truth):
    """Joint-valid points; max(|du|, |dv|), counted once per point."""
    assert len(actual) == len(truth)
    values = []
    missing = 0
    mismatched = 0
    points = 0
    for a, t in zip(actual, truth):
        au, av = a[:2]
        tu, tv = t[:2]
        assert au.shape == av.shape == tu.shape == tv.shape
        valid_a = np.isfinite(au) & np.isfinite(av)
        valid_t = np.isfinite(tu) & np.isfinite(tv)
        both = valid_a & valid_t
        values.append(np.maximum(np.abs(au[both] - tu[both]),
                                 np.abs(av[both] - tv[both])))
        missing += int(np.count_nonzero(~valid_a))
        mismatched += int(np.count_nonzero(valid_a != valid_t))
        points += int(au.size)
    differences = np.concatenate(values)
    assert differences.size > 0
    return differences, missing, mismatched, points


def _assert_truth(actual, reference, frames, monkeypatch, tolerance, **params):
    truth = run_engine(reference, frames, ROI, truth=True,
                       monkeypatch=monkeypatch, **params)
    differences, missing, mismatched, points = _pointwise_differences(actual, truth)
    assert float(differences.max()) <= tolerance
    assert mismatched == 0
    return differences, missing, points


def _raw_results(reference, frames, **overrides):
    """Preserve original dtype/array bytes for T10 and T12."""
    engine = DICEngine(_params(**overrides))
    try:
        engine.set_reference_image(reference, ROI)
        return [
            (np.array(result.displacements, copy=True),
             np.array(result.correlation, copy=True))
            for result in (engine.process_frame(frame) for frame in frames)
        ]
    finally:
        engine.close()


@pytest.mark.parametrize("mean,std,offset,scale_log2", [
    (128, 15, 128.0, 2), (110, 40, 110.0, 0), (60, 12, 60.0, 2),
    (200, 5, 200.0, 3), (245, 2.5, 245.0, 4),
])
def test_uint8_normalization_values(dense_pattern, mean, std, offset, scale_log2):
    """T01: five exact integer offsets, power-of-two scales, and reversibility."""
    reference, _ = _mapped(dense_pattern, mean, std)
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, ROI)
        normalization = engine.intensity_normalization
        assert normalization["mode"] == "eight_bit_units"
        assert normalization["stage"] == "after_preprocess"
        assert normalization["source_dtype"] == "uint8"
        assert normalization["region_xywh"] == [10, 10, 400, 320]
        assert normalization["offset"] == offset
        assert normalization["scale_log2"] == scale_log2
        assert engine._backend._ref.dtype == np.float32
        assert np.array_equal(_undo_transform(engine._backend._ref, normalization),
                              reference.astype(np.float32))
    finally:
        engine.close()


@pytest.mark.parametrize("settings", [
    {"preprocess_blur_sigma": 1.0},
    {"preprocess_clahe": True},
    {"preprocess_blur_sigma": 1.0, "preprocess_clahe": True},
])
def test_uint8_preprocessed_image_is_unchanged(dense_pattern, settings):
    """T02: blur and CLAHE retain the exact uint8 pre-transform arrays."""
    reference, frames = _mapped(dense_pattern)
    params = _params(**settings)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        normalization = engine.intensity_normalization
        expected_reference = preprocess_for_dic(reference, params)
        assert expected_reference.dtype == np.uint8
        assert np.array_equal(_undo_transform(engine._backend._ref, normalization),
                              expected_reference.astype(np.float32))
        current = engine._backend.prepare_matching_frame(frames[0])
        expected_current = preprocess_for_dic(frames[0], params)
        assert np.array_equal(_undo_transform(current, normalization),
                              expected_current.astype(np.float32))
    finally:
        engine.close()


@pytest.mark.parametrize("mean,std", [(200, 5), (245, 2.5)])
@pytest.mark.parametrize("subset", [9, 21])
@pytest.mark.parametrize("method", METHODS)
def test_uint8_low_contrast_matches_float64_truth(
        dense_pattern, monkeypatch, mean, std, subset, method):
    """T03: 16 low-contrast cases against the independent float64 correlation."""
    reference, frames = _mapped(dense_pattern, mean, std)
    actual = run_engine(reference, frames, ROI, subset_size=subset, **method)
    tolerance = 0.00001 if method["subpixel_method"] == "icgn" else 0.0001
    _assert_truth(actual, reference, frames, monkeypatch, tolerance,
                  subset_size=subset, **method)


@pytest.mark.parametrize("mean,std", [(128, 15), (110, 40), (60, 12)])
@pytest.mark.parametrize("subset", [9, 21])
@pytest.mark.parametrize("method", METHODS)
def test_uint8_ordinary_contrast_matches_float64_truth(
        dense_pattern, monkeypatch, mean, std, subset, method):
    """T04: 24 ordinary-contrast cases, with no missing displacement points."""
    reference, frames = _mapped(dense_pattern, mean, std)
    actual = run_engine(reference, frames, ROI, subset_size=subset, **method)
    tolerance = 0.00001 if method["subpixel_method"] == "icgn" else 0.0001
    _, missing, _ = _assert_truth(actual, reference, frames, monkeypatch, tolerance,
                                  subset_size=subset, **method)
    assert missing == 0


def test_sparse_pattern_low_contrast_matches_float64_truth(sparse_pattern, monkeypatch):
    """T05: sparse subset-9 points are counted jointly, never per component."""
    reference, frames = _mapped(sparse_pattern, 245, 2.5)
    actual = run_engine(reference, frames, ROI, subset_size=9,
                        subpixel_method="parabola")
    differences, _, points = _assert_truth(
        actual, reference, frames, monkeypatch, 0.0003,
        subset_size=9, subpixel_method="parabola")
    assert points == 2560
    assert int(np.count_nonzero(differences > 0.001)) == 0


@pytest.mark.parametrize("method,native", [
    ("muDIC", False), ("muDIC", True),
])
def test_mudic_is_not_transformed(dense_pattern, method, native):
    """T06: backend and parent-record helper both exclude muDIC."""
    pytest.importorskip("muDIC")
    reference, frames = _mapped(dense_pattern)
    params = _params(method=method, extra={"intensity_mode": "native"} if native else {})
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        assert engine.intensity_normalization is None
        assert reference_intensity_normalization(reference, ROI, params) is None
    finally:
        engine.close()


@pytest.mark.parametrize("subset", [9, 21])
@pytest.mark.parametrize("method", TWO_METHODS)
def test_averaged_float32_reference_with_uint8_frames(
        dense_pattern, monkeypatch, subset, method):
    """T07: retain the float32 mean instead of rounding it to an integer."""
    reference = _averaged_reference(dense_pattern)
    _, frames = _mapped(dense_pattern)
    params = _params(subset_size=subset, **method)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        normalization = engine.intensity_normalization
        assert normalization["source_dtype"] == "float32"
        assert normalization["stage"] == "after_preprocess"
        assert normalization["offset"] == float(np.float32(
            reference[10:330, 10:410].astype(np.float64).mean()))
        assert normalization["scale_log2"] == 2
        actual = [_uvcorr(engine.process_frame(frame)) for frame in frames]
    finally:
        engine.close()
    tolerance = 0.00001 if method["subpixel_method"] == "icgn" else 0.0001
    _assert_truth(actual, reference, frames, monkeypatch, tolerance,
                  subset_size=subset, **method)


@pytest.mark.parametrize("scenario", ["float32_frame", "clahe_uint8"])
def test_frame_dtype_rule_uses_pre_transform_dtype(dense_pattern, scenario):
    """T08: a float32 matched reference must not bypass the uint8 input rule."""
    reference, frames = _mapped(dense_pattern)
    params = _params(preprocess_clahe=(scenario == "clahe_uint8"))
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        if scenario == "float32_frame":
            with pytest.raises(ValueError, match="float32"):
                engine.process_frame(frames[0].astype(np.float32))
        else:
            engine.process_frame(frames[0])
            expected = preprocess_for_dic(frames[0], params)
            current = engine._backend.prepare_matching_frame(frames[0])
            assert np.array_equal(_undo_transform(current, engine.intensity_normalization),
                                  expected.astype(np.float32))
            assert not np.array_equal(expected, frames[0])
    finally:
        engine.close()


@pytest.mark.parametrize("scenario", [
    "plain", "blur", "clahe", "average", "native", "ghost",
])
def test_reference_intensity_normalization_matches_engine(dense_pattern, scenario):
    """T09: use one identical DICParameters object for both entry points."""
    reference, _ = _mapped(dense_pattern)
    settings = {}
    if scenario == "blur":
        settings["preprocess_blur_sigma"] = 1.0
    elif scenario == "clahe":
        settings["preprocess_clahe"] = True
    elif scenario == "average":
        reference = _averaged_reference(dense_pattern)
    elif scenario == "native":
        reference = np.float32(2.889 + 0.047 * dense_pattern[0])
        settings["extra"] = {"intensity_mode": "native"}
    elif scenario == "ghost":
        static = np.zeros((340, 420))
        static[100:140, 150:260] = 1.0
        ghost = 22.0 * static
        reference = np.clip(reference.astype(np.float64) + ghost, 0, 255).astype(np.uint8)
        settings["preprocess_static_layer"] = True
        settings["extra"] = {"static_layer": ghost.astype(np.float32), "motion_mask": None}
    params = _params(**settings)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        normalization = engine.intensity_normalization
        assert reference_intensity_normalization(reference, ROI, params) == normalization
        if scenario == "ghost":
            assert normalization["stage"] == "after_preprocess"
            assert normalization["source_dtype"] == "uint8"
        elif scenario == "native":
            assert normalization["mode"] == "native"
            assert normalization["stage"] == "before_preprocess"
            assert reference_intensity_normalization(reference, ROI) == normalization
    finally:
        engine.close()


@pytest.mark.parametrize("method", TWO_METHODS)
def test_uint8_threads_identical(dense_pattern, method):
    """T10: compare original displacements/correlation bytes for all frames."""
    reference, frames = _mapped(dense_pattern)
    single = _raw_results(reference, frames, n_workers=1, **method)
    threaded = _raw_results(reference, frames, n_workers=4, **method)
    assert len(single) == len(threaded) == len(SHIFTS)
    for a, b in zip(single, threaded):
        assert a[0].tobytes() == b[0].tobytes()
        assert a[1].tobytes() == b[1].tobytes()


@pytest.mark.parametrize("method", TWO_METHODS)
def test_reference_and_frames_with_different_brightness(dense_pattern, monkeypatch, method):
    """T11: targets keep the reference's offset and scale despite brightness."""
    reference = to_uint8(dense_pattern[0], 40, 5)
    frames = [to_uint8(f, 200, 5) for f in dense_pattern[1]]
    engine = DICEngine(_params(subset_size=9, **method))
    try:
        engine.set_reference_image(reference, ROI)
        assert engine.intensity_normalization["offset"] == 40.0
        assert engine.intensity_normalization["scale_log2"] == 3
        actual = [_uvcorr(engine.process_frame(frame)) for frame in frames]
    finally:
        engine.close()
    tolerance = 0.00001 if method["subpixel_method"] == "icgn" else 0.0003
    _assert_truth(actual, reference, frames, monkeypatch, tolerance,
                  subset_size=9, **method)


def test_colour_uint8_input(dense_pattern):
    """T12: equal BGR channels have exactly the grayscale displacement bytes."""
    reference, frames = _mapped(dense_pattern)
    colour_reference = np.dstack([reference, reference, reference])
    colour_frames = [np.dstack([f, f, f]) for f in frames]
    engine = DICEngine(_params(subpixel_method="parabola"))
    try:
        engine.set_reference_image(colour_reference, ROI)
        assert engine.intensity_normalization["source_dtype"] == "uint8"
        assert engine.intensity_normalization["offset"] == 128.0
        assert engine.intensity_normalization["scale_log2"] == 2
        actual = [np.array(engine.process_frame(f).displacements, copy=True)
                  for f in colour_frames]
    finally:
        engine.close()
    gray = _raw_results(reference, frames, subpixel_method="parabola")
    assert len(actual) == len(gray) == len(SHIFTS)
    for a, b in zip(actual, gray):
        assert a.tobytes() == b[0].tobytes()


def test_other_dtypes_are_not_transformed(dense_pattern):
    """T13: the keyless float64 reference remains outside the shared transform."""
    reference = to_uint8(dense_pattern[0], 128, 15).astype(np.float64)
    params = _params()
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, ROI)
        assert engine.intensity_normalization is None
        assert engine._backend._ref.dtype == np.float64
        assert reference_intensity_normalization(reference, ROI, params) is None
    finally:
        engine.close()


# Provider checks share the same input-conditioning contract as the engine.
from src.gpu.provider import Shinari2DIntegrationError, Shinari2DZNCCProvider


class _Lease:
    def __init__(self, _path):
        pass

    def acquire(self):
        pass

    def close(self):
        pass


class _Client:
    seen = {}

    def __init__(self, reference, centers, **kwargs):
        _Client.seen = {"reference": np.array(reference, copy=True)}
        self.execution_record = {
            "selected_backend": "cuda-fused", "selected_engine": "fused",
            "fused_qualified": True, "numerical_mode": "fast", "input_dtype": "float32",
            "image_edge_policy": "one_sided",
        }

    def close(self):
        pass


@pytest.fixture
def provider_images():
    reference, frames = dense_pattern_pair(20261008, 256, 256, [(0.25, 0.37)])
    return to_uint8(reference, 128, 15), to_uint8(frames[0], 128, 15)


def _provider_params():
    return DICParameters(
        method="TplMatch", subset_size=17, step_size=8, search_range=50,
        update_reference=False, global_motion_comp=False, adaptive_reference=False,
        subpixel_method="parabola", n_workers=1, use_gpu=False,
    )


def _provider():
    return Shinari2DZNCCProvider(
        frame_count=1, device_lease_factory=_Lease, worker_client_factory=_Client,
    )


def test_provider_receives_float32_and_uses_engine_preparation(provider_images):
    reference, current = provider_images
    provider = _provider()
    engine = DICEngine(_provider_params(), zncc_provider=provider)
    try:
        engine.set_reference_image(reference, (0, 0, 256, 256))
        assert _Client.seen["reference"].dtype == np.float32
        assert np.array_equal(_Client.seen["reference"], engine._backend._ref)
        assert engine.intensity_normalization["stage"] == "after_preprocess"
        prepared = provider.prepare_current_for_gpu(current)
        assert prepared.dtype == np.float32
        assert np.array_equal(prepared, engine._backend.prepare_matching_frame(current))
    finally:
        engine.close()


def test_provider_rejects_wrong_dtypes(provider_images):
    from src.core.gpu_execution import GPUSequenceDataError
    from src.i18n import tr

    reference, _current = provider_images
    provider = _provider()
    engine = DICEngine(_provider_params(), zncc_provider=provider)
    try:
        engine.set_reference_image(reference, (0, 0, 256, 256))
        with pytest.raises(GPUSequenceDataError) as captured:
            list(provider.match(np.zeros((256, 256), np.uint8), subpixel_method="parabola"))
        assert str(captured.value) == tr(
            "解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。"
        )
    finally:
        engine.close()

    provider = _provider()
    try:
        with pytest.raises(ValueError, match="must be float32"):
            provider.initialize(reference,
                                np.array([[40.0, 40.0], [48.0, 40.0]]), _provider_params())
    finally:
        provider.close()
    provider = _provider()
    try:
        with pytest.raises(TypeError, match="frame preparer must be callable"):
            provider.set_frame_preparer(123)
    finally:
        provider.close()
    record = dict(_Client(None, None).execution_record)
    Shinari2DZNCCProvider._require_initial_record(record)
    with pytest.raises(Shinari2DIntegrationError, match="worker input dtype is not"):
        Shinari2DZNCCProvider._require_initial_record(dict(record, input_dtype="float64"))


def test_provider_without_engine_preparation_reports_error(provider_images):
    from src.core.gpu_execution import GPUSequenceDataError
    from src.i18n import tr

    reference, current = provider_images
    ref_in = reference.astype(np.float32)
    provider = _provider()
    try:
        provider.initialize(ref_in, np.array([[40.0, 40.0], [48.0, 40.0]]), _provider_params())
        with pytest.raises(Shinari2DIntegrationError, match="engine frame preparation is not connected"):
            provider.prepare_current_for_gpu(current)
        provider.set_frame_preparer(lambda image: np.asarray(image, dtype=np.float64))
        with pytest.raises(GPUSequenceDataError) as captured:
            provider.prepare_current_for_gpu(current)
        assert str(captured.value) == tr(
            "解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。"
        )
        fixed = np.array(ref_in, copy=True)
        provider.set_frame_preparer(lambda image: fixed)
        assert provider.prepare_current_for_gpu(current) is fixed
        provider.close()
        with pytest.raises(Shinari2DIntegrationError, match="GPU provider is not initialized"):
            provider.prepare_current_for_gpu(current)
    finally:
        provider.close()
