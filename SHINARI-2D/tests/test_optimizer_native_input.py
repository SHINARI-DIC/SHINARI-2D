from __future__ import annotations

import cv2
import numpy as np
import pytest
import tifffile

import src.core.optimizer_stage12 as stage12_module
import src.core.simple_optimizer_resume as resume_module
import src.core.simple_optimizer_stage2 as stage2_module
from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import AnalysisFrameDtypeError, ImageLoader
from src.core.optimizer_input import (
    OPTIMIZER_CHECK_TARGET_STD,
    OptimizerFrameSource,
    baseline_extra,
    optimizer_engine_factory,
    optimizer_engine_frame,
    optimizer_engine_params,
    optimizer_input_is_mixed,
    optimizer_input_is_native,
)
from src.core.optimizer_stage12 import Stage12Config, Stage12Optimizer
from src.core.simple_optimizer_stage2 import (
    run_stage2_full_recording,
    stage12_candidate_evidence,
)

ROI = (16, 16, 112, 80)


class _ArrayLoader:
    def __init__(self, frames):
        self._frames = [np.asarray(frame) for frame in frames]

    def total_frames(self):
        return len(self._frames)

    def get_frame(self, index):
        if 0 <= int(index) < len(self._frames):
            return self._frames[int(index)]
        return None


class _NativeLoader:
    def __init__(self, frames, dtype_name, display_range=None):
        self._frames = []
        for frame in frames:
            array = np.array(frame, copy=True)
            array.flags.writeable = False
            self._frames.append(array)
        self._dtype_name = dtype_name
        first = np.asarray(self._frames[0], dtype=np.float64)
        self._range = display_range or tuple(
            float(v) for v in np.percentile(first, (1.0, 99.0)))
        self.calls = {"native": 0, "display": 0}

    def total_frames(self):
        return len(self._frames)

    def source_dtype_name(self):
        return self._dtype_name

    def get_analysis_frame(self, index, *, mode):
        if mode != "native":
            return self.get_frame(index)
        self.calls["native"] += 1
        if 0 <= int(index) < len(self._frames):
            return self._frames[int(index)]
        return None

    def get_frame(self, index):
        self.calls["display"] += 1
        if not 0 <= int(index) < len(self._frames):
            return None
        low, high = self._range
        scaled = (np.asarray(self._frames[int(index)], dtype=np.float64) - low) * (
            255.0 / (high - low))
        return np.clip(scaled, 0, 255).astype(np.uint8)


class _MixedNativeLoader(_NativeLoader):
    def sequence_dtype_names(self):
        return ("float32", "uint16", "float32")


class _MidChangeLoader(_NativeLoader):
    def __init__(self, frames, dtype_name, bad_index):
        super().__init__(frames, dtype_name)
        self._bad_index = int(bad_index)

    def sequence_dtype_names(self):
        return (self._dtype_name, self._dtype_name, self._dtype_name)

    def get_analysis_frame(self, index, *, mode):
        if mode == "native" and int(index) == self._bad_index:
            raise AnalysisFrameDtypeError(int(index), self._dtype_name, "uint16")
        return super().get_analysis_frame(index, mode=mode)


class _RecordingEngine:
    records: list = []

    def __init__(self, params):
        self._engine = DICEngine(params)
        type(self).records.append(("params", dict(params.extra)))
        type(self).records.append(
            ("static_layer", bool(params.preprocess_static_layer)))

    def set_reference_image(self, image, roi=None):
        type(self).records.append(("image", image))
        return self._engine.set_reference_image(image, roi=roi)

    def process_frame(self, image):
        type(self).records.append(("image", image))
        return self._engine.process_frame(image)

    def close(self):
        return self._engine.close()

    def __getattr__(self, name):
        return getattr(self._engine, name)


@pytest.fixture(autouse=True)
def _reset_records():
    _RecordingEngine.records = []
    yield
    _RecordingEngine.records = []


def _speckle(seed=20260812, shape=(112, 144)):
    rng = np.random.default_rng(seed)
    raw = rng.normal(127.0, 50.0, shape).astype(np.float32)
    image = cv2.GaussianBlur(raw, (0, 0), 1.2)
    return np.clip(image, 0, 255).astype(np.uint8)


def _shift(image, dx, dy):
    matrix = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        image, matrix, (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )


def _uint8_frames(count=6):
    base = _speckle()
    return [_shift(base, 0.6 * i, -0.4 * i) for i in range(count)]


def _native_frames(count=6):
    base = _speckle().astype(np.float32)
    return [
        (np.float32(2.889) + np.float32(0.004) * _shift(base, 0.6 * i, -0.4 * i)
         ).astype(np.float32)
        for i in range(count)
    ]


def _mixed_frames():
    frames = _native_frames(5)
    frames[2] = np.clip(np.rint(frames[2] * 1000.0), 0, 65535).astype(np.uint16)
    return frames


def _config():
    return Stage12Config(
        subset_min=11, subset_max=15, subset_step=2, sample_frame_count=5,
        motion_extreme_frame_count=0, target_grid_points=40,
        max_search_range=20,
    )


def _summary(report):
    candidates, selection = stage12_candidate_evidence(report)
    return {
        "search_range": int(report.search_range),
        "step": int(report.comparison_step_size),
        "states": [(int(s.frame_index), str(s.reason)) for s in report.sampled_frames],
        "candidates": [
            (c.subset_size_px, c.valid_point_count, c.expected_point_count)
            for c in candidates],
        "selected": selection.selected_subset,
    }


def _layout(report):
    candidates, _selection = stage12_candidate_evidence(report)
    return {
        "search_range": int(report.search_range),
        "step": int(report.comparison_step_size),
        "states": [(int(s.frame_index), str(s.reason)) for s in report.sampled_frames],
        "candidates": [
            (c.subset_size_px, c.expected_point_count) for c in candidates],
    }


def _write_folder(folder, frames):
    folder.mkdir()
    for index, frame in enumerate(frames):
        tifffile.imwrite(str(folder / f"Img{index:06d}.tif"), frame)
    return folder


def _run_stage12(loader, roi=None, base_params=None):
    return Stage12Optimizer(
        loader, roi, _config(),
        base_params=base_params or DICParameters(n_workers=1)).run()


def test_uint8_source_uses_get_frame_arrays():
    loader = _ArrayLoader(_uint8_frames(3))
    source = OptimizerFrameSource(loader, None)
    marker = np.zeros((4, 4), np.uint8)
    assert source.native is False
    assert source.engine_frame(1) is loader.get_frame(1)
    assert source.get_frame(1) is loader.get_frame(1)
    assert source.check_image(marker) is marker
    assert source.engine_params(
        DICParameters(extra={"intensity_mode": "native", "k": 1})
    ).extra == {"k": 1}
    assert source.check_frames({1: marker}).get(1) is marker
    assert optimizer_input_is_native(loader) is False
    assert optimizer_input_is_mixed(loader) is False
    assert optimizer_engine_frame(loader, 2) is loader.get_frame(2)
    assert optimizer_engine_factory(loader) is DICEngine


def test_uint8_named_source_is_not_native():
    loader = _NativeLoader(_uint8_frames(3), "uint8")
    source = OptimizerFrameSource(loader, None)
    assert source.native is False
    assert loader.calls["native"] == 0


def test_native_source_reads_native_frames():
    frames = _native_frames()
    loader = _NativeLoader(frames, "float32")
    source = OptimizerFrameSource(loader, ROI)
    assert source.native is True
    frame = source.engine_frame(2)
    assert frame.dtype == np.float32
    assert np.array_equal(frame, frames[2])
    assert loader.calls["display"] == 0


def test_check_image_statistics():
    frames = _native_frames()
    source = OptimizerFrameSource(_NativeLoader(frames, "float32"), ROI)
    check = source.get_frame(0)
    assert check.dtype == np.float32
    assert check.ndim == 2
    region = check[16:96, 16:128].astype(np.float64)
    assert abs(float(np.mean(region))) <= 1e-3
    assert abs(float(np.std(region)) - 48.0) <= 1e-3
    reference = frames[0][16:96, 16:128].astype(np.float64)
    assert source.check_offset == float(np.mean(reference))
    assert source.check_gain == OPTIMIZER_CHECK_TARGET_STD / float(np.std(reference))
    assert OPTIMIZER_CHECK_TARGET_STD == 48.0


def test_check_image_is_unit_invariant():
    frames = _native_frames()
    variants = (
        frames,
        [f * np.float32(1024.0) for f in frames],
        [f * np.float32(2.0 ** -13) for f in frames],
        [f * np.float32(1000.0) + np.float32(500.0) for f in frames],
    )
    images = [OptimizerFrameSource(_NativeLoader(v, "float32"), ROI).get_frame(3)
              for v in variants]
    assert np.array_equal(images[1], images[0])
    assert np.array_equal(images[2], images[0])
    assert float(np.max(np.abs(images[3] - images[0]))) <= 0.05


def test_check_image_degenerate_reference():
    constant = [np.full((40, 48), 2.5, np.float32) for _ in range(2)]
    source = OptimizerFrameSource(_NativeLoader(constant, "float32", (0.0, 5.0)), None)
    assert source.check_gain == 1.0
    assert source.check_offset == 2.5
    source.get_frame(0)
    frames = _native_frames(2)
    outside = OptimizerFrameSource(_NativeLoader(frames, "float32"), (500, 500, 10, 10))
    assert outside.check_gain == 48.0 / float(np.std(frames[0].astype(np.float64)))


def test_color_native_source():
    frames = _native_frames(2)
    color_frames = [np.repeat(f[..., None], 3, axis=2) for f in frames]
    gray = OptimizerFrameSource(_NativeLoader(frames, "float32"), ROI)
    color = OptimizerFrameSource(_NativeLoader(color_frames, "float32"), ROI)
    image = color.get_frame(0)
    assert image.ndim == 2
    assert float(np.max(np.abs(image - gray.get_frame(0)))) <= 1e-3
    assert color.engine_frame(0).shape == (112, 144, 3)


def test_engine_params_and_factory():
    native = _NativeLoader(_native_frames(2), "float32")
    plain = _ArrayLoader(_uint8_frames(2))
    base = DICParameters()
    assert OptimizerFrameSource(native, None).engine_params(base).extra == {
        "intensity_mode": "native"}
    assert base.extra == {}
    engine = optimizer_engine_factory(native)(DICParameters())
    try:
        assert engine.params.extra["intensity_mode"] == "native"
    finally:
        engine.close()
    assert optimizer_engine_factory(plain) is DICEngine
    keyed = DICParameters(extra={"intensity_mode": "native"})
    assert optimizer_engine_params(keyed, False).extra == {}
    assert keyed.extra == {"intensity_mode": "native"}


def test_baseline_extra():
    assert baseline_extra(DICParameters(extra={"intensity_mode": "native", "x": 1})) == {
        "intensity_mode": "native"}
    assert baseline_extra(DICParameters(extra={"x": 1})) == {}
    assert baseline_extra(DICParameters()) == {}


def test_check_frame_view_caches_one_image():
    frames = _native_frames(3)
    source = OptimizerFrameSource(_NativeLoader(frames, "float32"), ROI)
    view = source.check_frames({1: frames[1], 2: frames[2]})
    first = view.get(1)
    assert view.get(1) is first
    view.get(2)
    again = view.get(1)
    assert again is not first
    assert np.array_equal(again, first)
    assert view.get(9) is None


def test_engine_frame_of_real_loader(tmp_path):
    native_frames = _native_frames(3)
    native_folder = _write_folder(tmp_path / "f32", native_frames)
    uint8_folder = _write_folder(tmp_path / "u8", _uint8_frames(3))
    loader = ImageLoader(str(native_folder))
    try:
        assert optimizer_input_is_native(loader) is True
        assert optimizer_input_is_mixed(loader) is False
        value = optimizer_engine_frame(loader, 1)
        assert value.dtype == np.float32
        assert np.array_equal(value, native_frames[1])
    finally:
        loader.close()
    loader = ImageLoader(str(uint8_folder))
    try:
        assert optimizer_input_is_native(loader) is False
        value = optimizer_engine_frame(loader, 1)
        assert value.dtype == np.uint8
        assert np.array_equal(value, loader.get_frame(1))
    finally:
        loader.close()


def test_uint16_engine_frame_of_real_loader(tmp_path):
    rng = np.random.default_rng(20261018)
    frames = [rng.integers(0, 65536, (112, 144), dtype=np.uint16)
              for _ in range(3)]
    frames[1][0, :3] = [0, 4095, 65535]
    folder = _write_folder(tmp_path / "u16", frames)
    loader = ImageLoader(str(folder))
    try:
        assert loader.source_dtype_name() == "uint16"
        assert optimizer_input_is_native(loader) is True
        assert optimizer_input_is_mixed(loader) is False
        value = optimizer_engine_frame(loader, 1)
        assert value.dtype == np.float32
        assert value.shape == frames[1].shape
        assert value.tobytes() == frames[1].astype(np.float32).tobytes()
    finally:
        loader.close()


def test_mixed_sequence_is_not_native():
    loader = _MixedNativeLoader(_native_frames(3), "float32")
    source = OptimizerFrameSource(loader, None)
    assert optimizer_input_is_native(loader) is False
    assert optimizer_input_is_mixed(loader) is True
    assert source.native is False
    assert source.engine_frame(1).dtype == np.uint8
    assert loader.calls["native"] == 0
    assert source.engine_params(DICParameters()).extra == {}


def test_mixed_folder_uses_get_frame(tmp_path):
    folder = _write_folder(tmp_path / "mixed", _mixed_frames())
    loader = ImageLoader(str(folder))
    try:
        assert optimizer_input_is_native(loader) is False
        assert optimizer_input_is_mixed(loader) is True
        value = optimizer_engine_frame(loader, 1)
        assert value.dtype == np.uint8
        assert np.array_equal(value, loader.get_frame(1))
    finally:
        loader.close()


def test_stage12_native_engines_receive_native_frames(monkeypatch):
    loader = _NativeLoader(_native_frames(), "float32")
    monkeypatch.setattr(stage12_module, "DICEngine", _RecordingEngine)
    _run_stage12(loader)
    params = [value for kind, value in _RecordingEngine.records if kind == "params"]
    images = [value for kind, value in _RecordingEngine.records if kind == "image"]
    assert params
    assert all(value == {"intensity_mode": "native"} for value in params)
    assert images
    assert all(value.dtype == np.float32 for value in images)
    assert all(any(value is frame for frame in loader._frames) for value in images)
    assert loader.calls["display"] == 0


def test_stage12_native_report_is_usable():
    report = _run_stage12(_NativeLoader(_native_frames(), "float32"))
    uint8_report = _run_stage12(_ArrayLoader(_uint8_frames()))
    assert int(report.motion.qc.rejected_low_texture_count) == 0
    assert all(state.reason == "usable" for state in report.sampled_frames)
    candidates, selection = stage12_candidate_evidence(report)
    assert [candidate.subset_size_px for candidate in candidates] == [11, 13, 15]
    assert all(candidate.valid_point_count >= 0.95 * candidate.expected_point_count
               for candidate in candidates)
    assert selection.selected_subset == 11
    assert _layout(report) == _layout(uint8_report)


def test_stage12_native_is_scale_invariant():
    frames = _native_frames()
    first = _run_stage12(_NativeLoader(frames, "float32"))
    scaled = _run_stage12(_NativeLoader(
        [frame * np.float32(1024.0) for frame in frames], "float32"))
    assert _summary(first) == _summary(scaled)


def test_stage12_native_ignores_display_range():
    frames = _native_frames()
    first = _NativeLoader(frames, "float32")
    second = _NativeLoader(frames, "float32", display_range=(0.0, 13.0))
    assert _summary(_run_stage12(first)) == _summary(_run_stage12(second))
    assert first.calls["display"] == 0
    assert second.calls["display"] == 0


def test_stage12_native_ignores_main_analysis_settings(monkeypatch):
    loader = _NativeLoader(_native_frames(), "float32")
    monkeypatch.setattr(stage12_module, "DICEngine", _RecordingEngine)
    _run_stage12(loader, base_params=DICParameters(
        n_workers=1, preprocess_static_layer=True))
    params = [value for kind, value in _RecordingEngine.records if kind == "params"]
    static_layers = [value for kind, value in _RecordingEngine.records if kind == "static_layer"]
    images = [value for kind, value in _RecordingEngine.records if kind == "image"]
    assert params and static_layers and images
    assert all(value == {"intensity_mode": "native"} for value in params)
    assert all(value is False for value in static_layers)
    assert all(value.dtype == np.float32 for value in images)
    assert loader.calls["display"] == 0


def test_stage12_uint8_engines_receive_get_frame_arrays(monkeypatch):
    loader = _ArrayLoader(_uint8_frames())
    monkeypatch.setattr(stage12_module, "DICEngine", _RecordingEngine)
    _run_stage12(loader)
    params = [value for kind, value in _RecordingEngine.records if kind == "params"]
    images = [value for kind, value in _RecordingEngine.records if kind == "image"]
    assert params
    assert all(value == {} for value in params)
    assert images
    assert all(any(value is frame for frame in loader._frames) for value in images)


def test_stage12_dtype_change_mid_sequence_raises_dtype_error():
    loader = _MidChangeLoader(_native_frames(), "float32", 3)
    assert optimizer_input_is_native(loader) is True
    assert optimizer_input_is_mixed(loader) is False
    with pytest.raises(AnalysisFrameDtypeError) as excinfo:
        _run_stage12(loader)
    assert excinfo.value.index == 3
    assert loader.calls["display"] == 0


def test_full_recording_native_uses_native_frames_and_key(monkeypatch):
    loader = _NativeLoader(_native_frames(), "float32")
    report = _run_stage12(loader)
    monkeypatch.setattr(stage2_module, "DICEngine", _RecordingEngine)
    loader.calls["display"] = 0
    result = run_stage2_full_recording(
        loader, None, report, base_params=DICParameters(n_workers=1), worker_threads=1)
    params = [value for kind, value in _RecordingEngine.records if kind == "params"]
    images = [value for kind, value in _RecordingEngine.records if kind == "image"]
    assert params == [{"intensity_mode": "native"}, {"intensity_mode": "native"}]
    assert images
    assert all(value.dtype == np.float32 for value in images)
    assert loader.calls["display"] == 0
    assert result.fixed_reference.valid_point_fraction >= 0.95
    assert result.adjacent_reference.valid_point_fraction >= 0.99


def test_full_recording_contract_differs_between_native_and_uint8(tmp_path, monkeypatch):
    from copy import deepcopy

    records = {}
    original_init = resume_module.Stage2ResumeStore.__init__
    for name, frames in (("f32", _native_frames()), ("u8", _uint8_frames())):
        folder = _write_folder(tmp_path / name, frames)
        loader = ImageLoader(str(folder))
        try:
            report = _run_stage12(loader)
            captured = []

            def recording_init(self, *args, **kwargs):
                contract = deepcopy(args[2])
                original_init(self, *args, **kwargs)
                captured.append((contract, self.contract_sha256))

            with monkeypatch.context() as patcher:
                patcher.setattr(resume_module.Stage2ResumeStore, "__init__", recording_init)
                run_stage2_full_recording(
                    loader, None, report, base_params=DICParameters(n_workers=1),
                    worker_threads=1, checkpoint_root=tmp_path / f"resume_{name}")
            assert len(captured) == 1
            records[name] = captured[0]
        finally:
            loader.close()
    native_contract, native_sha = records["f32"]
    uint8_contract, uint8_sha = records["u8"]
    assert native_contract["dic_parameters"]["extra"] == {"intensity_mode": "native"}
    assert uint8_contract["dic_parameters"]["extra"] == {}
    # Native-intensity comparisons require schema /4; /3 used the old input contract.
    assert native_contract["calculation_contract_version"] == "stage2-full-recording/4"
    assert uint8_contract["calculation_contract_version"] == "stage2-full-recording/4"
    assert native_sha != uint8_sha


def test_full_recording_dtype_change_mid_sequence_raises_dtype_error():
    report = _run_stage12(_NativeLoader(_native_frames(), "float32"))
    loader = _MidChangeLoader(_native_frames(), "float32", 3)
    with pytest.raises(AnalysisFrameDtypeError) as excinfo:
        run_stage2_full_recording(
            loader, None, report, base_params=DICParameters(n_workers=1), worker_threads=1)
    assert excinfo.value.index == 3
    assert loader.calls["display"] == 0
