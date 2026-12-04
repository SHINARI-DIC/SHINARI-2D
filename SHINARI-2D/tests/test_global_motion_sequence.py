"""Check dense tracking history and selected-frame transform transport."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import global_motion
from src.core.global_motion_sequence import (
    GlobalMotionPreparationCancelled, prepare_global_motion,
)
from src.core.reference_builder import ReferenceFrameConfig


class SourceLoader:
    def __init__(self, values, *, start=0, end=None, step=1, record=None):
        self.values = values
        self.start, self.end, self.step = start, len(values) if end is None else end, step
        self.source_path = "sequence"
        self.record = {"clones": [], "read": []} if record is None else record
        self.closed = False

    def total_frames(self):
        return len(range(self.start, min(self.end, len(self.values)), self.step))

    def get_frame(self, index):
        absolute = self.start + index * self.step
        if index < 0 or index >= self.total_frames():
            return None
        self.record["read"].append(absolute)
        return self.values[absolute]

    def frames(self):
        for index in range(self.total_frames()):
            frame = self.get_frame(index)
            if frame is None:
                return
            yield frame

    def with_range(self, start, end, step):
        clone = SourceLoader(self.values, start=start, end=end, step=step, record=self.record)
        self.record["clones"].append(clone)
        return clone

    def close(self):
        self.closed = True


@pytest.fixture
def recorded_tracker(monkeypatch):
    histories = []

    class Tracker:
        def __init__(self, reference, roi):
            self.origin = float(np.asarray(reference).flat[0])
            self.history = []
            histories.append(self.history)

        def update(self, image):
            value = float(np.asarray(image).flat[0])
            self.history.append(value)
            return np.array([[1., 0., value - self.origin], [0., 1., 0.]])

    monkeypatch.setattr(global_motion, "GlobalMotionTracker", Tracker)
    return histories


def values(count=12):
    return [np.full((8, 9), index, np.uint8) for index in range(count)]


def test_selected_range_and_stride_track_intervening_images_without_mutating_loader(recorded_tracker):
    source = SourceLoader(values(), start=3, end=11, step=3)
    progress = []
    matrices = prepare_global_motion(source, source.values[3], None, "native",
                                     progress_cb=lambda done, total: progress.append((done, total)))
    assert len(matrices) == 3
    np.testing.assert_array_equal([matrix[0, 2] for matrix in matrices], [0, 3, 6])
    assert recorded_tracker == [[4, 5, 6, 7, 8, 9]]
    assert source.record["read"] == list(range(3, 10))
    assert (source.start, source.end, source.step, source.closed) == (3, 11, 3, False)
    assert all(clone.closed for clone in source.record["clones"])
    assert progress[-1] == (7, 7)


@pytest.mark.parametrize("use_range", [True, False])
def test_custom_reference_bridges_from_earlier_source(recorded_tracker, use_range):
    source = SourceLoader(values(), start=4, end=11, step=2)
    config = (ReferenceFrameConfig(enabled=True, use_range=True, ref_start=1, ref_end=2)
              if use_range else ReferenceFrameConfig(enabled=True, n_frames=1, start_offset=0))
    reference = source.values[1] if use_range else source.values[4]
    matrices = prepare_global_motion(source, reference, None, "native",
                                     reference_config=config, start_index=0)
    expected_start = 1 if use_range else 4
    assert recorded_tracker == [list(range(expected_start, 11))]
    assert [matrix[0, 2] for matrix in matrices] == [i - expected_start for i in (4, 6, 8, 10)]


def test_future_reference_reaches_analysis_start_backwards(recorded_tracker):
    source = SourceLoader(values(), start=2, end=7, step=2)
    config = ReferenceFrameConfig(enabled=True, use_range=True, ref_start=8, ref_end=9)
    matrices = prepare_global_motion(source, source.values[8], None, "native",
                                     reference_config=config, start_index=0)
    assert recorded_tracker == [[8, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6]]
    assert [matrix[0, 2] for matrix in matrices] == [-6, -4, -2]
    assert all(clone.closed for clone in source.record["clones"])


def test_separate_reference_registers_first_analysis_image(recorded_tracker):
    source = SourceLoader(values(), start=4, end=8, step=2)
    config = ReferenceFrameConfig(enabled=True, use_range=True, source_path="other", ref_start=1, ref_end=2)
    matrices = prepare_global_motion(source, source.values[1], None, "native",
                                     reference_config=config, start_index=0)
    assert recorded_tracker == [[4, 5, 6]]
    assert [matrix[0, 2] for matrix in matrices] == [3, 5]


def test_cancel_discards_prepass_and_releases_only_owned_loader(recorded_tracker):
    source = SourceLoader(values())
    with pytest.raises(GlobalMotionPreparationCancelled):
        prepare_global_motion(source, source.values[0], None, "native",
                              is_cancelled=lambda: len(source.record["read"]) >= 3)
    assert not source.closed
    assert all(clone.closed for clone in source.record["clones"])


def test_tracker_failure_releases_owned_loader(monkeypatch):
    source = SourceLoader(values())
    class Tracker:
        def __init__(self, *args):
            pass
        def update(self, frame):
            raise RuntimeError("tracking failure")
    monkeypatch.setattr(global_motion, "GlobalMotionTracker", Tracker)
    with pytest.raises(RuntimeError, match="tracking failure"):
        prepare_global_motion(source, source.values[0], None, "native")
    assert all(clone.closed for clone in source.record["clones"])
    assert not source.closed


def test_video_estimated_count_preserves_only_decoded_selected_frames(recorded_tracker):
    source = SourceLoader(values(), step=2)
    original_clone = source.with_range
    def shorter_clone(*args, **kwargs):
        clone = original_clone(*args, **kwargs)
        original_read = clone.get_frame
        clone.get_frame = lambda index: None if index >= 7 else original_read(index)
        return clone
    source.with_range = shorter_clone
    matrices = prepare_global_motion(source, source.values[0], None, "native")
    assert len(matrices) == 4
    assert [matrix[0, 2] for matrix in matrices] == [0, 2, 4, 6]


def test_in_memory_loader_consumes_all_exposed_frames(recorded_tracker):
    frames = values(6)
    source = SimpleNamespace(total_frames=lambda: 6, get_frame=lambda index: frames[index])
    matrices = prepare_global_motion(source, frames[0], None, "native")
    assert recorded_tracker == [[1, 2, 3, 4, 5]]
    assert len(matrices) == 6


@pytest.mark.parametrize("custom", [False, True])
def test_single_selected_frame_keeps_reference_semantics(recorded_tracker, custom):
    source = SourceLoader(values(6), start=3, end=4)
    matrices = prepare_global_motion(source, source.values[2 if custom else 3], None,
                                     "native", start_index=0 if custom else 1)
    assert len(matrices) == 1
    assert matrices[0][0, 2] == (1 if custom else 0)
    assert recorded_tracker == ([[3]] if custom else [[]])


def test_native_image_loader_prepass_preserves_high_bit_images(tmp_path):
    from src.core.io_handler import ImageLoader
    rng = np.random.default_rng(84)
    reference = cv2.GaussianBlur(rng.uniform(30000, 45000, (120, 160)).astype(np.float32), (0, 0), 1.)
    folder = tmp_path / "native"
    folder.mkdir()
    for index in range(7):
        frame = cv2.warpAffine(reference, np.float32([[1, 0, index], [0, 1, 0]]), (160, 120))
        assert cv2.imwrite(str(folder / f"{index}.tif"), frame.astype(np.uint16))
    source = ImageLoader(str(folder), start=1, end=7, step=2)
    try:
        first = source.get_analysis_frame(0, mode="native")
        untouched = first.copy()
        matrices = prepare_global_motion(source, first, (20, 20, 100, 75), "native")
        assert len(matrices) == 3
        np.testing.assert_allclose([matrix[0, 2] for matrix in matrices], [0, 2, 4], atol=0.1)
        np.testing.assert_array_equal(first, untouched)
        assert first.dtype == np.float32
        assert source.high_bit_display_metadata() is None
        assert (source.start, source.end, source.step) == (1, 7, 2)
    finally:
        source.close()


def test_prepass_uses_ghost_removed_pattern_for_search_prediction():
    from src.core.dic_engine import DICEngine, DICParameters
    rng = np.random.default_rng(222)
    h, w = 180, 280
    moving = cv2.GaussianBlur(rng.uniform(0, 30, (h, w)).astype(np.float32), (0, 0), 1.)
    ghost = cv2.GaussianBlur(rng.uniform(0, 190, (h, w)).astype(np.float32), (0, 0), .7)
    frames = [(cv2.warpAffine(moving, np.float32([[1, 0, 2 * i], [0, 1, 0]]),
                             (w, h), borderMode=cv2.BORDER_REFLECT) + ghost).astype(np.uint8)
              for i in range(11)]
    source = SourceLoader(frames, step=2)
    roi = (30, 30, 150, 120)
    params = DICParameters(subset_size=21, step_size=20, search_range=5,
                           global_motion_comp=True, n_workers=1,
                           preprocess_static_layer=True, extra={"static_layer": ghost})
    matrices = prepare_global_motion(source, frames[0], roi, "legacy_uint8", params=params)
    assert matrices[-1][0, 2] == pytest.approx(20., abs=.1)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(frames[0], roi)
        result = engine.process_frame(frames[-1], global_motion_transform=matrices[-1])
        assert np.isfinite(result.u).all()
        assert np.max(abs(result.u - 20.)) < .3
        assert np.max(abs(result.v)) < .3
    finally:
        engine.close()
