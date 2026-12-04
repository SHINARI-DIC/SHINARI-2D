"""Prepare image-only search transforms without thinning the tracking history.

Only small 2-by-3 transforms are retained. The source loader's selection and
ownership are unchanged; a separate, closed loader reads intervening images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.io_handler import iter_analysis_frames, read_analysis_frame


class GlobalMotionPreparationCancelled(RuntimeError):
    """The image prepass was stopped before a complete trajectory was ready."""


def _check_cancel(is_cancelled):
    if is_cancelled is not None and is_cancelled():
        raise GlobalMotionPreparationCancelled("global motion preparation cancelled")


def _reference_source_index(loader, config, start_index):
    """Identify the source image nearest the chosen reference, if it is known."""
    start = int(getattr(loader, "start", 0))
    step = max(1, int(getattr(loader, "step", 1)))
    if config is None or not bool(getattr(config, "enabled", False)):
        return start if start_index == 1 else None
    if bool(getattr(config, "use_range", False)):
        source = getattr(config, "source_path", None)
        current = getattr(loader, "source_path", None)
        if source and (current is None or Path(source).resolve() != Path(current).resolve()):
            return None
        return int(config.ref_start)
    return start + int(config.start_offset) * step


def _clone_dense(loader, start, end, mode):
    clone = loader.with_range(start=int(start), end=int(end), step=1)
    try:
        inherit = getattr(clone, "inherit_high_bit_display_range", None)
        if mode == "legacy_uint8" and callable(inherit):
            inherit(loader)
        return clone
    except BaseException:
        clone.close()
        raise


def prepare_global_motion(
    loader, reference, roi, mode, *, reference_config=None, start_index=1,
    is_cancelled=None, progress_cb=None, params=None, include_status=False,
):
    """Return one reference-to-frame transform per selected analysis image.

    ``start_index`` is one for an ordinary first-image reference and zero for
    a custom reference. Index zero is present in either returned list. A video
    ending before its estimated count produces a correspondingly shorter list,
    leaving the caller's ordinary frame-count checks in charge. Cancellation
    raises instead of presenting an incomplete trajectory as complete.
    ``include_status=True`` returns GlobalMotionEstimate records for renewed
    references; the default retains the original list of 2x3 matrices.
    """
    from src.core.global_motion import GlobalMotionEstimate, GlobalMotionTracker

    _check_cancel(is_cancelled)
    count = max(0, int(loader.total_frames()))
    if count == 0:
        return []
    tracker = GlobalMotionTracker(reference, roi, **({"params": params} if params is not None else {}))
    identity = np.eye(3, dtype=np.float64)[:2]
    start = int(getattr(loader, "start", 0))
    step = max(1, int(getattr(loader, "step", 1)))
    anchor = _reference_source_index(loader, reference_config, start_index)
    transforms = []

    def append_transform(matrix, *, is_reference=False):
        value = np.asarray(matrix, dtype=np.float64).copy()
        if include_status:
            value = GlobalMotionEstimate(
                value, bool(is_reference or tracker.last_diagnostics.get("accepted", False)))
        transforms.append(value)

    if not callable(getattr(loader, "with_range", None)):
        # In-memory and immutable test/qualification loaders expose no source
        # images between selections. Consume every image they actually expose.
        for index in range(count):
            _check_cancel(is_cancelled)
            frame = read_analysis_frame(loader, index, mode)
            if frame is None:
                break
            matrix = identity.copy() if index == 0 and start_index == 1 else tracker.update(frame)
            append_transform(matrix, is_reference=(index == 0 and start_index == 1))
            if progress_cb is not None:
                progress_cb(index + 1, count)
        return transforms

    last = start + (count - 1) * step
    first = min(start, anchor) if anchor is not None else start
    last_read = max(last, anchor) if anchor is not None else last
    dense = _clone_dense(loader, first, last_read + 1, mode)
    stream = None
    try:
        # A future reference can be selected in the ordinary reference dialog.
        # Reach the analysis start backwards, then walk the analysis forward.
        bridge_reads = max(0, anchor - start + 1) if anchor is not None and anchor > start else 0
        total_reads = bridge_reads + last - first + 1
        done = 0
        if bridge_reads:
            for source_index in range(anchor, start - 1, -1):
                _check_cancel(is_cancelled)
                frame = read_analysis_frame(dense, source_index - first, mode)
                if frame is None:
                    return []
                tracker.update(frame)
                done += 1
                if progress_cb is not None:
                    progress_cb(done, total_reads)
        stream = iter(iter_analysis_frames(dense, mode))
        for source_index, frame in zip(range(first, last + 1), stream):
            _check_cancel(is_cancelled)
            if source_index == start and start_index == 1:
                matrix = identity.copy()
            else:
                matrix = tracker.update(frame)
            if source_index >= start and (source_index - start) % step == 0:
                append_transform(matrix, is_reference=(source_index == start and start_index == 1))
            done += 1
            if progress_cb is not None:
                progress_cb(done, total_reads)
        return transforms
    finally:
        try:
            if stream is not None and callable(getattr(stream, "close", None)):
                stream.close()
        finally:
            dense.close()
