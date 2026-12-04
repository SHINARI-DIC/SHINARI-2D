"""Evaluate ordered multistage preprocessing with bounded frame caches."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Tuple
import numpy as np

from .steps.bc_adjust import BCAdjustStep
from .steps.clahe import CLAHEStep
from .steps.fixed_pattern import FixedPatternRemovalStep


class ComposedCancelled(Exception):
    pass


class ComposedSequence:
    """Evaluate each step on the result of its predecessor, for one source.

    Each stage retains at most a bounded number of frames computed from the
    sum of downstream temporal window widths so multi-stage temporal chains
    read each raw source frame at most once when evaluated sequentially.
    """

    def __init__(self, pipeline, frames, ctx=None, cancel=None, phase_progress_cb=None):
        self.frames = frames
        self.steps = [step for step in pipeline.steps if step.enabled]
        self.ctx = dict(ctx or {})
        self.cancel = cancel or (lambda: False)
        self.phase_progress_cb = phase_progress_cb
        self.states: Dict[int, Dict[str, Any]] = {}
        self.caches = [OrderedDict() for _ in range(len(self.steps) + 1)]
        # Preserve every downstream temporal window span across nested temporal
        # stages when queried sequentially: cache_limit = 1 + sum(width - 1).
        self.cache_limits = []
        n = int(frames.n_frames)
        for depth in range(len(self.steps) + 1):
            extra = sum(
                max(0, int(s.max_window_width()) - 1)
                for s in self.steps[depth:]
                if hasattr(s, "is_temporal_window_step") and s.is_temporal_window_step()
            )
            self.cache_limits.append(max(1, min(max(n, 1), 1 + extra)))
        self._prepare()

    def _check(self):
        if self.cancel():
            raise ComposedCancelled()

    def _clear(self):
        for cache in self.caches:
            cache.clear()

    def _raw_span_for(self, index: int) -> Tuple[int, int]:
        """Return 0-based half-open raw frame span ``[lo, hi)`` required for output ``index``."""
        n = int(self.frames.n_frames)
        lo, hi = int(index), int(index) + 1
        for step in reversed(self.steps):
            if hasattr(step, "is_temporal_window_step") and step.is_temporal_window_step():
                lo2 = n
                hi2 = 0
                for t in range(lo, hi):
                    a, b = step.temporal_reach(t, n)
                    lo2 = min(lo2, int(a))
                    hi2 = max(hi2, int(b))
                lo, hi = lo2, hi2
        return lo, hi

    def _evaluate_entry(self, index: int, depth: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._check()
        cache = self.caches[depth]
        if index in cache:
            entry = cache.pop(index)
            cache[index] = entry
            return entry

        n_total = int(self.frames.n_frames)
        collect_diag = bool(self.ctx.get("collect_diagnostics"))

        if depth == 0:
            value = np.array(self.frames.get_frame(index), dtype=np.float32, copy=True)
            meta: Dict[str, Any] = {}
        else:
            step = self.steps[depth - 1]
            if hasattr(step, "is_temporal_window_step") and step.is_temporal_window_step():
                start, end = step.temporal_reach(index, n_total)
                frames_by_idx: Dict[int, np.ndarray] = {}
                center_meta: Dict[str, Any] = {}
                for i in range(start, end):
                    val_i, meta_i = self._evaluate_entry(i, depth - 1)
                    frames_by_idx[i] = val_i
                    if i == index:
                        center_meta = dict(meta_i)
                local_ctx: Dict[str, Any] = dict(center_meta)
                if collect_diag:
                    local_ctx["collect_diagnostics"] = True
                value = step.apply_temporal_window(frames_by_idx, index, n_total, local_ctx)
                local_ctx.pop("collect_diagnostics", None)
                meta = local_ctx
            else:
                value, pred_meta = self._evaluate_entry(index, depth - 1)
                meta = dict(pred_meta)
                if not isinstance(step, BCAdjustStep):
                    local = dict(self.states.get(depth - 1, {}))
                    if "clahe_range" in self.ctx:
                        local["clahe_range"] = self.ctx["clahe_range"]
                    if collect_diag:
                        local["collect_diagnostics"] = True
                    value = step.apply(value, local)
                    for key in (
                        "flat_array_sha256",
                        "background_list_sha256",
                        "s_min",
                        "s_max",
                        "code_min",
                        "code_max",
                        "pixel_sha256",
                        "diag_removed_background",
                        "diag_spike_mask",
                        "diag_spike_unassessed",
                        "center_bright_spike_pixels",
                    ):
                        if key in local:
                            meta[key] = local[key]
        entry = (value, meta)
        cache[index] = entry
        if len(cache) > self.cache_limits[depth]:
            cache.popitem(last=False)
        return entry

    def _evaluate(self, index, depth):
        value, _ = self._evaluate_entry(int(index), int(depth))
        return value

    def _prepare(self):
        n = int(self.frames.n_frames)
        for index, step in enumerate(self.steps):
            self._check()
            if isinstance(step, FixedPatternRemovalStep) and step.mode in ("subtract", "auto_inpaint") and n >= 2:
                count = max(2, min(int(step.n_sample_frames), n))
                samples = []
                for i, frame_index in enumerate(np.linspace(0, n - 1, count, dtype=int)):
                    samples.append(self._evaluate(int(frame_index), index).copy())
                    if self.phase_progress_cb:
                        self.phase_progress_cb("fixed_pattern", i + 1, count)
                data = np.stack(samples)
                mask = step.make_roi_mask(tuple(data.shape[1:]))
                if step.mode == "subtract":
                    self.states[index] = {"fixed_pattern_map": step.estimate_contam_map(data, mask)}
                else:
                    self.states[index] = {"fixed_pattern_detect_mask": step.detect_contam_mask(data, mask)}
                del samples, data, mask
                self._clear()
            elif isinstance(step, CLAHEStep) and "clahe_range" not in self.ctx and n:
                count = min(int(step.RANGE_SAMPLE_FRAMES), n)
                lo, hi = np.inf, -np.inf
                for i, frame_index in enumerate(np.linspace(0, n - 1, count, dtype=int)):
                    frame = self._evaluate(int(frame_index), index)
                    lo, hi = min(lo, float(frame.min())), max(hi, float(frame.max()))
                    if self.phase_progress_cb:
                        self.phase_progress_cb("clahe_range", i + 1, count)
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    self.ctx["clahe_range"] = (lo, hi)
                self._clear()
        bc = next((step for step in self.steps if isinstance(step, BCAdjustStep)), None)
        if bc is not None:
            ref = int(self.ctx.get("ref_slice", bc.ref_slice))
            if not 0 <= ref < n:
                from .steps.base import ReferenceImageOutOfRangeError
                raise ReferenceImageOutOfRangeError(
                    "reference index is outside the input", ref_slice=ref, n_frames=n
                )
            image = self._evaluate(ref, len(self.steps))
            self.ctx["bc_min"], self.ctx["bc_max"] = bc._measure(image)
            if self.ctx["bc_max"] <= self.ctx["bc_min"]:
                self.ctx["bc_max"] = self.ctx["bc_min"] + 1e-6
            # Clear cached diagnostics measured during BC evaluation if ref != next target.
            self._clear()

    def frame_with_meta(self, index: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Evaluate frame ``index`` and return ``(float32_array, merged_meta)``."""
        idx = int(index)
        value, frame_meta = self._evaluate_entry(idx, len(self.steps))
        raw_lo, raw_hi = self._raw_span_for(idx)
        merged = dict(self.ctx)
        merged.update(frame_meta)
        merged["raw_input_first"] = raw_lo + 1
        merged["raw_input_last"] = raw_hi
        merged["source_tiff_1based"] = idx + 1
        getter = getattr(self.frames, "frame_name", None)
        if callable(getter):
            try:
                src_name = getter(idx)
                if src_name:
                    merged["source_name"] = src_name
            except Exception:
                pass
        return value, merged

    def frame(self, index):
        value, _ = self.frame_with_meta(int(index))
        return value
