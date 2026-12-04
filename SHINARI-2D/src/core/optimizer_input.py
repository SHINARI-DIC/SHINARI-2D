"""Separate optimizer engine inputs from fixed-reference check images."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.core.dic_engine import (
    DICEngine,
    INTENSITY_MODE_EXTRA_KEY,
    INTENSITY_MODE_NATIVE,
)
from src.core.io_handler import (
    ANALYSIS_INPUT_NATIVE,
    HIGH_BIT_DTYPE_NAMES,
    loader_sequence_dtype_names,
    loader_source_dtype_name,
)
from src.core.optimizer_motion import to_gray_f32


OPTIMIZER_CHECK_TARGET_STD = 48.0


def optimizer_input_is_native(loader) -> bool:
    if loader_source_dtype_name(loader) not in HIGH_BIT_DTYPE_NAMES:
        return False
    if not callable(getattr(loader, "get_analysis_frame", None)):
        return False
    names = [n for n in loader_sequence_dtype_names(loader) if n is not None]
    if len(set(names)) >= 2:
        return False
    return True


def optimizer_input_is_mixed(loader) -> bool:
    names = [n for n in loader_sequence_dtype_names(loader) if n is not None]
    return len(set(names)) >= 2 and any(n in HIGH_BIT_DTYPE_NAMES for n in names)


def optimizer_engine_frame(loader, index):
    if optimizer_input_is_native(loader):
        return loader.get_analysis_frame(int(index), mode=ANALYSIS_INPUT_NATIVE)
    return loader.get_frame(int(index))


def optimizer_engine_params(base, native: bool):
    extra = dict(getattr(base, "extra", None) or {})
    if native:
        extra[INTENSITY_MODE_EXTRA_KEY] = INTENSITY_MODE_NATIVE
    else:
        extra.pop(INTENSITY_MODE_EXTRA_KEY, None)
    return replace(base, extra=extra)


def optimizer_engine_factory(loader):
    if not optimizer_input_is_native(loader):
        return DICEngine

    def factory(params):
        return DICEngine(optimizer_engine_params(params, True))

    return factory


def baseline_extra(base) -> dict:
    if isinstance(base.extra, dict) and base.extra.get(INTENSITY_MODE_EXTRA_KEY) == INTENSITY_MODE_NATIVE:
        return {INTENSITY_MODE_EXTRA_KEY: INTENSITY_MODE_NATIVE}
    return {}


class OptimizerFrameSource:
    def __init__(self, loader, roi):
        self._loader = loader
        self.source_dtype = loader_source_dtype_name(loader)
        self.native = optimizer_input_is_native(loader)
        self.check_offset = 0.0
        self.check_gain = 1.0
        self.reference_std = float("nan")
        if not self.native:
            return
        first = loader.get_analysis_frame(0, mode=ANALYSIS_INPUT_NATIVE)
        if first is None:
            raise ValueError("could not load optimizer reference frame")
        gray = to_gray_f32(np.asarray(first))
        height, width = gray.shape
        if roi is None:
            x0 = y0 = 0
            x1, y1 = width, height
        else:
            x, y, w, h = (int(value) for value in roi)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + w), min(height, y + h)
            if x1 <= x0 or y1 <= y0:
                x0 = y0 = 0
                x1, y1 = width, height
        region = gray[y0:y1, x0:x1]
        values = region[np.isfinite(region)].astype(np.float64)
        if values.size >= 1:
            self.check_offset = float(np.mean(values))
            self.reference_std = float(np.std(values))
        if np.isfinite(self.reference_std) and self.reference_std > 0:
            self.check_gain = OPTIMIZER_CHECK_TARGET_STD / self.reference_std

    def total_frames(self) -> int:
        return int(self._loader.total_frames())

    def engine_frame(self, index):
        if self.native:
            return self._loader.get_analysis_frame(int(index), mode=ANALYSIS_INPUT_NATIVE)
        return self._loader.get_frame(int(index))

    def check_image(self, engine_frame):
        if engine_frame is None:
            return None
        if not self.native:
            return engine_frame
        gray = to_gray_f32(np.asarray(engine_frame))
        out = gray - np.float32(self.check_offset)
        out *= np.float32(self.check_gain)
        return out

    def get_frame(self, index):
        return self.check_image(self.engine_frame(index))

    def engine_params(self, base):
        return optimizer_engine_params(base, self.native)

    def check_frames(self, engine_frames):
        return CheckFrameView(self, engine_frames)


class CheckFrameView:
    def __init__(self, source, engine_frames):
        self._source = source
        self._engine_frames = engine_frames
        self._cached_index = None
        self._cached_image = None

    def get(self, index, default=None):
        index = int(index)
        frame = self._engine_frames.get(index)
        if frame is None:
            return default
        if not self._source.native:
            return frame
        if self._cached_index != index:
            self._cached_image = self._source.check_image(frame)
            self._cached_index = index
        return self._cached_image
