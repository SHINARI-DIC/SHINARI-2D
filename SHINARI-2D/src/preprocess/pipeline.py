"""Apply ordered preprocessing steps and serialize their settings.

``ctx`` carries shared measurements and optional reference-frame data.
``apply`` processes an array in memory; ``apply_single`` processes one preview
frame using context prepared by its caller. ``measure_fixed_pattern``,
``measure_clahe_range`` and ``measure_bc`` prepare data for frame processing.
The latter records the brightness/contrast display range without scaling pixels.

``apply_streaming`` reads frames individually and passes results to ``on_frame``.
Use ``apply_streaming_with_temporal`` when temporal averaging is enabled.
The caller owns output writing and any cleanup or commit on cancellation.
``to_json`` and ``from_json`` serialize step settings for presets.
"""

from __future__ import annotations

import collections
import json
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.preprocess.steps import STEP_REGISTRY
from src.preprocess.steps.base import (
    FrameRangeError,
    ReferenceImageOutOfRangeError,
    Step,
    ensure_float32,
)
from src.preprocess.steps.bc_adjust import BCAdjustStep
from src.preprocess.steps.clahe import CLAHEStep
from src.preprocess.steps.fixed_pattern import FixedPatternRemovalStep
from src.preprocess.steps.temporal_average import TemporalAverageStep


class ProcessingPipeline:
    """An image processing pipeline represented as an ordered list of ``Step`` objects."""

    SCHEMA_VERSION = "1.0"

    def __init__(self, steps: Optional[List[Step]] = None) -> None:
        self.steps: List[Step] = list(steps) if steps else []

    # ----------------------------------------------------------
    # Apply
    # ----------------------------------------------------------

    # Input-size limit for apply() with a temporal step, measured as float32 bytes.
    APPLY_MAX_STACK_BYTES: int = 4 * 1024 ** 3  # 4 GiB

    def apply(
        self,
        stack: np.ndarray,
        ctx: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> np.ndarray:
        """Apply enabled steps in order to an in-memory array.

        The input is copied as float32; steps may allocate further full-size
        arrays. Use the streaming methods for data that should not be processed
        as a complete array. With an enabled ``TemporalAverageStep``, a 3D
        input whose estimated float32 size exceeds ``APPLY_MAX_STACK_BYTES``
        (default 4 GiB) is rejected. This guard does not measure available RAM.

        Parameters
        ----------
        stack
            A frame ``(H, W)`` or image sequence ``(T, H, W)``. The enabled
            steps must support the supplied shape.
        ctx
            Shared dictionary that steps may update. ``ref_slice`` is a
            zero-based reference-frame index used by ``BCAdjustStep``.
        progress_cb
            ``(step_index, total_steps, step_name)`` before each enabled step.
            Indices start at zero; completion reports ``(total, total, "done")``.

        Returns
        -------
        np.ndarray
            Processed float32 array.

        Raises
        ------
        MemoryError
            If the temporal-step input-size guard is exceeded. Use
            ``apply_streaming_with_temporal`` for that sequence.
        """
        ctx = ctx if ctx is not None else {}
        # Temporal averaging allocates full-stack cumulative sums on this path.
        if (
            getattr(stack, "ndim", 0) == 3
            and self.has_temporal_step()
        ):
            bytes_needed = (
                int(stack.shape[0]) * int(stack.shape[1])
                * int(stack.shape[2]) * 4  # float32
            )
            if bytes_needed > self.APPLY_MAX_STACK_BYTES:
                raise MemoryError(
                    "ProcessingPipeline.apply() rejects input whose estimated "
                    f"float32 size ({bytes_needed / 1024**3:.1f} GiB) exceeds "
                    "APPLY_MAX_STACK_BYTES when TemporalAverage is enabled.\n"
                    "Use apply_streaming_with_temporal(frames, ctx, "
                    "on_frame=writer) instead."
                )
        out = np.array(stack, dtype=np.float32, copy=True)
        active = [s for s in self.steps if s.enabled]
        total = len(active)
        for i, step in enumerate(active):
            if progress_cb:
                progress_cb(i, total, step.name)
            out = step.apply(out, ctx)
        if progress_cb:
            progress_cb(total, total, "done")
        return out

    def apply_single(
        self,
        frame: np.ndarray,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Apply enabled steps to a copy of one float32 frame.

        The caller prepares any shared measurements and temporal neighbors.
        Only the first temporal step consumes those neighbors; later temporal
        steps receive one frame without further temporal averaging.
        For a separate display reference, supply its processed 2D image as
        ``ctx["ref_slice_data"]``; ``ref_slice`` alone does not load another
        frame. ``BCAdjustStep`` records a display range without scaling pixels.
        """
        ctx = ctx if ctx is not None else {}
        out = np.array(frame, dtype=np.float32, copy=True)
        for step in self.steps:
            if not step.enabled:
                continue
            out = step.apply(out, ctx)
        return out

    # ----------------------------------------------------------
    # Streaming apply
    # ----------------------------------------------------------

    def measure_fixed_pattern(
        self,
        frames: Any,
        ctx: Optional[Dict[str, Any]] = None,
        *,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Estimate fixed-pattern state from sampled frames.

        Use the first enabled ``FixedPatternRemovalStep`` in ``subtract`` or
        ``auto_inpaint`` mode. Store a subtraction map as ``fixed_pattern_map``
        or a candidate-pixel mask as ``fixed_pattern_detect_mask`` in a shallow
        copy of ``ctx``. Without such a step or with fewer than two frames,
        return the copy without a new measurement.

        Sample ``n_sample_frames`` positions across the sequence, limited to
        2..n_frames. Apply enabled preceding steps, excluding ``BCAdjustStep``,
        to each sample before estimating the map or mask.

        ``frames`` supplies ``n_frames`` and ``get_frame(index)``.
        ``progress_cb(sampled_count, total_samples)`` runs after each sample.
        Cancellation returns the context without storing a new measurement;
        this helper does not set ``_cancelled``. A cancelling callback should
        remain true so the caller can check it after this method returns.
        """
        ctx = dict(ctx) if ctx else {}
        fp_step: Optional[FixedPatternRemovalStep] = None
        fp_idx: Optional[int] = None
        for i, s in enumerate(self.steps):
            if (
                isinstance(s, FixedPatternRemovalStep)
                and s.enabled
                and s.mode in ("subtract", "auto_inpaint")
            ):
                fp_step = s
                fp_idx = i
                break
        if fp_step is None:
            return ctx

        # Apply preceding active steps except the display-range measurement.
        pre_steps = [
            s
            for s in self.steps[: int(fp_idx)]
            if s.enabled and not isinstance(s, BCAdjustStep)
        ]

        n_total = int(getattr(frames, "n_frames", 0))
        if n_total < 2:
            return ctx
        sample_count = max(2, min(int(fp_step.n_sample_frames), n_total))
        indices = np.linspace(0, n_total - 1, sample_count, dtype=int)

        sample_processed: List[np.ndarray] = []
        for i, idx in enumerate(indices):
            if cancel and cancel():
                return ctx
            f = ensure_float32(frames.get_frame(int(idx)))
            local_ctx: Dict[str, Any] = {}
            for ps in pre_steps:
                f = ps.apply(f, local_ctx)
            sample_processed.append(f)
            if progress_cb:
                progress_cb(i + 1, len(indices))

        samples = np.stack(sample_processed, axis=0)
        roi_mask = fp_step.make_roi_mask(tuple(samples.shape[1:]))
        if fp_step.mode == "subtract":
            ctx["fixed_pattern_map"] = fp_step.estimate_contam_map(
                samples, roi_mask
            )
        elif fp_step.mode == "auto_inpaint":
            # Estimate a candidate-pixel mask from the sampled frames.
            ctx["fixed_pattern_detect_mask"] = fp_step.detect_contam_mask(
                samples, roi_mask
            )
        return ctx

    def measure_clahe_range(
        self,
        frames: Any,
        ctx: Optional[Dict[str, Any]] = None,
        *,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Estimate a shared CLAHE quantization range from sampled frames.

        For the first enabled ``CLAHEStep``, sample up to
        ``RANGE_SAMPLE_FRAMES`` positions across the sequence. Apply enabled
        preceding steps to each sample, excluding ``BCAdjustStep``. Store the
        sampled intensity minimum and maximum as ``ctx["clahe_range"]`` only
        when both are finite and the maximum exceeds the minimum. This uses
        one quantization range across frames; it does not measure every frame
        when the sequence exceeds the sample count.

        Call after ``measure_fixed_pattern`` to use its map or mask. Return a
        shallow context copy without measurement if ``clahe_range`` is already
        a key, no CLAHE step is enabled, or no frames are available.
        ``frames`` supplies ``n_frames`` and ``get_frame(index)``.
        Progress and cancellation follow ``measure_fixed_pattern``.
        """
        ctx = dict(ctx) if ctx else {}
        if "clahe_range" in ctx:
            return ctx
        clahe_idx: Optional[int] = None
        clahe_step: Optional[CLAHEStep] = None
        for i, s in enumerate(self.steps):
            if isinstance(s, CLAHEStep) and s.enabled:
                clahe_idx = i
                clahe_step = s
                break
        if clahe_step is None:
            return ctx

        n_total = int(getattr(frames, "n_frames", 0))
        if n_total < 1:
            return ctx

        pre_steps = [
            s
            for s in self.steps[: int(clahe_idx)]
            if s.enabled and not isinstance(s, BCAdjustStep)
        ]
        sample_count = min(int(clahe_step.RANGE_SAMPLE_FRAMES), n_total)
        indices = np.linspace(0, n_total - 1, sample_count, dtype=int)

        lo = np.inf
        hi = -np.inf
        for i, idx in enumerate(indices):
            if cancel and cancel():
                return ctx
            f = ensure_float32(frames.get_frame(int(idx)))
            local_ctx: Dict[str, Any] = {}
            if "fixed_pattern_map" in ctx:
                local_ctx["fixed_pattern_map"] = ctx["fixed_pattern_map"]
            if "fixed_pattern_detect_mask" in ctx:
                local_ctx["fixed_pattern_detect_mask"] = ctx[
                    "fixed_pattern_detect_mask"
                ]
            for ps in pre_steps:
                f = ps.apply(f, local_ctx)
            lo = min(lo, float(f.min()))
            hi = max(hi, float(f.max()))
            if progress_cb:
                progress_cb(i + 1, len(indices))

        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            ctx["clahe_range"] = (lo, hi)
        return ctx

    def measure_bc(
        self,
        frames: Any,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Measure display intensity bounds from the reference frame.

        Use the first enabled ``BCAdjustStep``. The zero-based reference index
        is ``ctx['ref_slice']`` when present, otherwise the step's ``ref_slice``.
        Apply all enabled non-BC steps to that frame, then use the BC step to
        measure ``bc_min`` and ``bc_max``. Existing bounds are replaced.
        The bounds use the processed image's intensity units.

        ``frames`` supplies ``n_frames`` and ``get_frame(index)``. Return a
        shallow copy of ``ctx`` with the bounds added, or unchanged contents
        if no BC step is enabled. Temporal neighbors, when needed, must be
        supplied in context; this method does not load them.
        """
        ctx = dict(ctx) if ctx else {}

        bc_step = next(
            (s for s in self.steps if isinstance(s, BCAdjustStep) and s.enabled),
            None,
        )
        if bc_step is None:
            return ctx

        ref_idx = int(ctx.get("ref_slice", bc_step.ref_slice))
        n = int(getattr(frames, "n_frames", 0))
        if n > 0 and ref_idx >= n:
            # Keep an out-of-range reference distinguishable from other errors.
            raise ReferenceImageOutOfRangeError(
                f"measure_bc: ref_slice={ref_idx} out of range [0, {n})",
                ref_slice=ref_idx,
                n_frames=n,
            )
        if ref_idx < 0:
            raise ValueError(
                f"measure_bc: ref_slice={ref_idx} out of range [0, {n})"
            )

        ref = ensure_float32(frames.get_frame(ref_idx)).copy()
        for s in self.steps:
            if not s.enabled or isinstance(s, BCAdjustStep):
                continue
            ref = s.apply(ref, ctx)

        # Supply the processed reference and clear existing display bounds.
        measure_ctx = dict(ctx)
        measure_ctx["ref_slice_data"] = ref
        measure_ctx.pop("bc_min", None)
        measure_ctx.pop("bc_max", None)
        bc_step.apply(ref, measure_ctx)

        ctx["bc_min"] = measure_ctx["bc_min"]
        ctx["bc_max"] = measure_ctx["bc_max"]
        return ctx

    def apply_per_frame(
        self,
        frame: np.ndarray,
        ctx: Dict[str, Any],
    ) -> np.ndarray:
        """Apply enabled steps to one float32 frame using prepared context.

        Only the first temporal step consumes supplied neighbors. Later temporal
        steps receive one frame without another temporal average.
        ``BCAdjustStep`` always leaves pixel values unchanged. It reuses
        ``bc_min`` and ``bc_max`` only when both exist and ``ref_slice_data``
        is absent; supplying reference data triggers a new measurement.
        """
        out = np.array(frame, dtype=np.float32, copy=True)
        for step in self.steps:
            if not step.enabled:
                continue
            out = step.apply(out, ctx)
        return out

    def requires_composed_sequence(self) -> bool:
        """Whether per-stage sequence state is needed for the selected steps."""
        temporal = fixed = 0
        context_sensitive_prefix = False
        for step in self.steps:
            if not step.enabled:
                continue
            if step.is_temporal_window_step():
                temporal += 1
                if (
                    temporal > 1
                    or not isinstance(step, TemporalAverageStep)
                    or getattr(step, "weights", "uniform") != "uniform"
                ):
                    return True
                context_sensitive_prefix = True
            elif isinstance(step, FixedPatternRemovalStep) and step.mode in ("subtract", "auto_inpaint"):
                fixed += 1
                if fixed > 1 or context_sensitive_prefix:
                    return True
            elif isinstance(step, CLAHEStep):
                if temporal:
                    return True
                context_sensitive_prefix = True
        return False

    def composed_sequence(self, frames, ctx=None, *, cancel=None, phase_progress_cb=None):
        from .composed import ComposedSequence
        return ComposedSequence(self, frames, ctx, cancel, phase_progress_cb)

    def _apply_composed(
        self,
        frames,
        ctx,
        *,
        on_frame,
        cancel,
        progress_cb,
        phase_progress_cb,
        frame_indices: Optional[Sequence[int]] = None,
    ):
        from .composed import ComposedCancelled
        try:
            sequence = self.composed_sequence(frames, ctx, cancel=cancel, phase_progress_cb=phase_progress_cb)
            n_raw = int(frames.n_frames)
            indices = list(range(n_raw) if frame_indices is None else [int(i) for i in frame_indices])
            total_out = len(indices)
            for out_pos, index in enumerate(indices):
                sequence._check()
                frame_arr, frame_meta = sequence.frame_with_meta(index)
                frame_meta["output_phase_1based"] = out_pos + 1
                on_frame(index, frame_arr, frame_meta)
                if progress_cb is not None:
                    progress_cb(out_pos + 1, total_out)
            sequence._check()
            return sequence.ctx
        except ComposedCancelled:
            result = dict(ctx or {})
            result["_cancelled"] = True
            return result

    def apply_streaming(
        self,
        frames: Any,
        ctx: Optional[Dict[str, Any]] = None,
        *,
        on_frame: Callable[[int, np.ndarray, Dict[str, Any]], None],
        cancel: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        phase_progress_cb: Optional[Callable[[str, int, int], None]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Process frames individually and pass results to ``on_frame``.

        Prepare fixed-pattern state, a sampled CLAHE range and the display
        range before processing output frames. These measurements may retain
        sample arrays, but this method does not collect output frames. For
        temporal averaging, use ``apply_streaming_with_temporal``.

        Parameters
        ----------
        frames
            An object with ``n_frames`` and ``get_frame(index)``.
        ctx
            Initial shared dictionary. ``ref_slice`` is a zero-based index.
            Measurements are added when the corresponding step is enabled.
        on_frame
            ``(index, processed_float32_frame, ctx)`` for each zero-based index.
            The caller handles writing, output commit and cleanup.
        cancel
            ``() -> bool``, checked in sampling loops and between processing
            stages and frames. Once requested, it should remain true. A
            detected cancellation sets ``_cancelled`` in the returned context.
        progress_cb
            ``(processed_count, total_frames)`` after each ``on_frame`` call;
            this does not confirm that output files have been committed.
        phase_progress_cb
            ``(phase, sampled_count, total_samples)`` for ``'fixed_pattern'``
            and ``'clahe_range'`` before the output-frame loop.

        Returns
        -------
        dict
            Context with measurements and, when cancelled, ``_cancelled``.
        """
        if self.requires_composed_sequence():
            return self._apply_composed(
                frames, ctx, on_frame=on_frame, cancel=cancel,
                progress_cb=progress_cb, phase_progress_cb=phase_progress_cb,
                frame_indices=frame_indices,
            )

        if cancel is None:
            cancel = _no_cancel

        # Measure fixed-pattern state before the display range.
        ctx = self.measure_fixed_pattern(
            frames, ctx, cancel=cancel,
            progress_cb=(
                (lambda c, t: phase_progress_cb("fixed_pattern", c, t))
                if phase_progress_cb else None
            ),
        )
        if cancel():
            ctx["_cancelled"] = True
            return ctx
        # Estimate CLAHE's common quantization range (so the BC measurement sees the post-CLAHE values)
        ctx = self.measure_clahe_range(
            frames, ctx, cancel=cancel,
            progress_cb=(
                (lambda c, t: phase_progress_cb("clahe_range", c, t))
                if phase_progress_cb else None
            ),
        )
        if cancel():
            ctx["_cancelled"] = True
            return ctx
        ctx = self.measure_bc(frames, ctx)
        if cancel():
            ctx["_cancelled"] = True
            return ctx

        n = int(frames.n_frames)
        indices = list(range(n) if frame_indices is None else [int(idx) for idx in frame_indices])
        total_out = len(indices)
        src_name_getter = getattr(frames, "frame_name", None)
        for out_pos, i in enumerate(indices):
            if cancel():
                ctx["_cancelled"] = True
                return ctx
            frame = frames.get_frame(i)
            out = self.apply_per_frame(frame, ctx)
            ctx["output_phase_1based"] = out_pos + 1
            ctx["source_tiff_1based"] = int(i) + 1
            if callable(src_name_getter):
                try:
                    src_name = src_name_getter(i)
                    if src_name:
                        ctx["source_name"] = src_name
                except Exception:
                    pass
            on_frame(i, out, ctx)
            if progress_cb is not None:
                progress_cb(out_pos + 1, total_out)
        return ctx

    # ----------------------------------------------------------
    # Streaming apply (with temporal-step support)
    # ----------------------------------------------------------

    def _split_at_temporal(
        self,
    ) -> Tuple[List[Step], Optional[TemporalAverageStep], List[Step]]:
        """Split enabled steps around the first ``TemporalAverageStep``.

        Later temporal steps remain in ``post_steps``. Disabled steps are
        excluded.
        """
        active = [s for s in self.steps if s.enabled]
        for i, s in enumerate(active):
            if isinstance(s, TemporalAverageStep):
                return active[:i], s, active[i + 1:]
        return active, None, []

    def has_temporal_step(self) -> bool:
        """Whether any enabled temporal window step is present."""
        return any(
            step.enabled and step.is_temporal_window_step() for step in self.steps
        )

    def apply_streaming_with_temporal(
        self,
        frames: Any,
        ctx: Optional[Dict[str, Any]] = None,
        *,
        on_frame: Callable[[int, np.ndarray, Dict[str, Any]], None],
        cancel: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        phase_progress_cb: Optional[Callable[[str, int, int], None]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Stream frames with temporal averaging.

        If ``requires_composed_sequence()`` is true or ``frame_indices`` is supplied,
        delegate to ``_apply_composed`` so cut boundaries evaluate full neighbors.
        """
        if self.requires_composed_sequence() or frame_indices is not None:
            return self._apply_composed(
                frames, ctx, on_frame=on_frame, cancel=cancel,
                progress_cb=progress_cb, phase_progress_cb=phase_progress_cb,
                frame_indices=frame_indices,
            )

        if cancel is None:
            cancel = _no_cancel

        pre_steps, temporal_step, post_steps = self._split_at_temporal()
        if temporal_step is None:
            return self.apply_streaming(
                frames, ctx, on_frame=on_frame, cancel=cancel,
                progress_cb=progress_cb, phase_progress_cb=phase_progress_cb,
                frame_indices=frame_indices,
            )

        n_total = int(frames.n_frames)
        temporal_step._validate()
        N = int(temporal_step.n_frames)
        half = N // 2
        lookahead = half if temporal_step.mode == "centered" else 0

        # Measure fixed-pattern state before the display range.
        ctx = self.measure_fixed_pattern(
            frames, ctx, cancel=cancel,
            progress_cb=(
                (lambda c, t: phase_progress_cb("fixed_pattern", c, t))
                if phase_progress_cb else None
            ),
        )
        if cancel():
            ctx["_cancelled"] = True
            return ctx

        # ---- Estimate CLAHE's common quantization range (also before BC) ----
        ctx = self.measure_clahe_range(
            frames, ctx, cancel=cancel,
            progress_cb=(
                (lambda c, t: phase_progress_cb("clahe_range", c, t))
                if phase_progress_cb else None
            ),
        )
        if cancel():
            ctx["_cancelled"] = True
            return ctx

        # ---- BC measurement (temporal-aware) ----
        # Apply pre_steps to neighbors, matching the reference processing
        # that measure_bc performs before reaching the temporal step.
        ctx = dict(ctx) if ctx else {}
        bc_step = next(
            (s for s in self.steps if isinstance(s, BCAdjustStep) and s.enabled),
            None,
        )
        if bc_step is not None:
            ref_idx_for_bc = int(ctx.get("ref_slice", bc_step.ref_slice))
            if 0 <= ref_idx_for_bc < n_total:
                start, stop = temporal_step._window_indices(
                    ref_idx_for_bc, n_total
                )
                neighbors: List[np.ndarray] = []
                for j in range(start, stop):
                    if j == ref_idx_for_bc:
                        continue
                    nf = ensure_float32(frames.get_frame(j))
                    pre_ctx: Dict[str, Any] = {}
                    # Reuse the fixed-pattern map, detected mask and CLAHE range
                    # when processing the neighboring frames.
                    if "fixed_pattern_map" in ctx:
                        pre_ctx["fixed_pattern_map"] = ctx["fixed_pattern_map"]
                    if "fixed_pattern_detect_mask" in ctx:
                        pre_ctx["fixed_pattern_detect_mask"] = ctx[
                            "fixed_pattern_detect_mask"
                        ]
                    if "clahe_range" in ctx:
                        pre_ctx["clahe_range"] = ctx["clahe_range"]
                    for pre in pre_steps:
                        nf = pre.apply(nf, pre_ctx)
                    neighbors.append(nf)
                if neighbors:
                    ctx["_temporal_neighbors"] = neighbors
            ctx = self.measure_bc(frames, ctx)
            ctx.pop("_temporal_neighbors", None)
        if cancel():
            ctx["_cancelled"] = True
            return ctx

        # ---- Main loop: pre -> buffer -> temporal -> post ----
        buffer: Deque[np.ndarray] = collections.deque(maxlen=N)
        buffer_start_idx = 0  # input-frame index that buffer[0] refers to
        output_idx = 0
        src_name_getter = getattr(frames, "frame_name", None)

        def _emit_one(out_t: int) -> None:
            w_start, w_stop = temporal_step._window_indices(out_t, n_total)
            offset_start = max(0, w_start - buffer_start_idx)
            offset_stop = min(len(buffer), w_stop - buffer_start_idx)
            if offset_stop <= offset_start:
                return
            window = list(buffer)[offset_start:offset_stop]
            avg = np.stack(window, axis=0).mean(axis=0).astype(
                np.float32, copy=False
            )
            # Same provenance keys as ComposedSequence.frame_with_meta, so the
            # output names and records do not depend on whether a range was given.
            ctx["temporal_first"] = w_start + 1
            ctx["temporal_last"] = w_stop
            ctx["raw_input_first"] = w_start + 1
            ctx["raw_input_last"] = w_stop
            ctx["output_phase_1based"] = out_t + 1
            ctx["source_tiff_1based"] = out_t + 1
            src_name = None
            if callable(src_name_getter):
                try:
                    src_name = src_name_getter(out_t)
                except Exception:
                    src_name = None
            if src_name:
                ctx["source_name"] = src_name
            else:
                # Never keep the previous frame's name.
                ctx.pop("source_name", None)
            for step in post_steps:
                avg = step.apply(avg, ctx)
            on_frame(out_t, avg, ctx)
            if progress_cb is not None:
                progress_cb(out_t + 1, n_total)

        for input_idx in range(n_total):
            if cancel():
                ctx["_cancelled"] = True
                return ctx

            # ---- pre stage ----
            processed = ensure_float32(frames.get_frame(input_idx)).copy()
            for step in pre_steps:
                processed = step.apply(processed, ctx)

            # ---- ring buffer update ----
            if len(buffer) == N:
                # the oldest frame gets pushed out
                buffer_start_idx += 1
            buffer.append(processed)

            # ---- emit any output that has become available ----
            while output_idx < n_total and input_idx >= output_idx + lookahead:
                if cancel():
                    ctx["_cancelled"] = True
                    return ctx
                _emit_one(output_idx)
                output_idx += 1

        # ---- remainder (boundary) ----
        while output_idx < n_total:
            if cancel():
                ctx["_cancelled"] = True
                return ctx
            _emit_one(output_idx)
            output_idx += 1

        return ctx

    # ----------------------------------------------------------
    # Serialization
    # ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "steps": [
                {"name": s.name, "enabled": s.enabled, "params": s.to_dict()}
                for s in self.steps
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProcessingPipeline":
        if not isinstance(d, dict):
            raise ValueError("Pipeline JSON root must be an object")
        # Missing schema metadata uses SCHEMA_VERSION. Reject any explicit
        # version that differs from the supported schema.
        schema_version = d.get("schema_version", cls.SCHEMA_VERSION)
        if schema_version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported pipeline schema_version: {schema_version!r}"
            )
        steps: List[Step] = []
        for entry in d.get("steps", []):
            step_name = entry["name"]
            if step_name not in STEP_REGISTRY:
                raise ValueError(
                    f"Unknown step '{step_name}'. Registered: {list(STEP_REGISTRY)}"
                )
            step_cls = STEP_REGISTRY[step_name]
            step = step_cls.from_dict(entry.get("params", {}))
            step.enabled = entry.get("enabled", True)
            steps.append(step)
        return cls(steps)

    @classmethod
    def from_json(cls, s: str) -> "ProcessingPipeline":
        return cls.from_dict(json.loads(s))

    # ----------------------------------------------------------
    # Editing
    # ----------------------------------------------------------

    def add_step(self, step: Step, index: Optional[int] = None) -> None:
        if index is None:
            self.steps.append(step)
        else:
            self.steps.insert(index, step)

    def remove_step(self, index: int) -> Step:
        return self.steps.pop(index)

    def move_step(self, src: int, dst: int) -> None:
        step = self.steps.pop(src)
        self.steps.insert(dst, step)

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, index: int) -> Step:
        return self.steps[index]


def _no_cancel() -> bool:
    return False


def resolve_frame_indices(
    n_total: int,
    frame_start_1based: int = 1,
    frame_end_1based: int = 0,
) -> range:
    """Resolve 1-based inclusive bounds (``end == 0`` -> end of stack) to 0-based range."""
    total = int(n_total)
    start = int(frame_start_1based)
    end_req = int(frame_end_1based)
    if total < 1:
        raise ValueError(f"Sequence has no frames (n_total={total}).")
    eff_end = total if end_req == 0 else end_req
    if start < 1 or eff_end < start or eff_end > total:
        raise FrameRangeError(
            f"Frame range {start}..{eff_end} is out of bounds for {total} frames.",
            start=start,
            end=end_req,
            total=total,
        )
    return range(start - 1, eff_end)
