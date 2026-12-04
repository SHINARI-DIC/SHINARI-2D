"""Discover and process image folders, multipage TIFFs, and videos in batches.

Each ``BatchTask`` specifies one input and its output destinations.
``run_batch`` processes tasks sequentially with frame and phase progress;
``run_batch_parallel`` uses child processes and reports task-level progress.
The CLI and GUI use the same task discovery, execution, and result records.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, Future, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.preprocess.exporters import AviStackWriter, TiffFolderWriter, TiffStackWriter
from src.preprocess.integer_output import (
    IntegerOutputUnavailableError,
    integer_input_frames,
    integer_output_record,
    plan_for_stack,
    unrecoverable_pixels,
)
from src.preprocess.output_transaction import (
    OutputTransactionConflictError,
    OutputTransactionGroup as _GroupedOutputTransactions,
    is_windows_path_length_failure,
)
from src.preprocess.pipeline import ProcessingPipeline, resolve_frame_indices
from src.preprocess.stack_io import ImageDecoderUnavailableError, ImageStack
from src.preprocess.steps.base import (
    BackgroundImageMissingError,
    BackgroundRangeError,
    BackgroundSizeMismatchError,
    FixedUint16CombinationError,
    FixedUint16RangeError,
    FrameRangeError,
    InvalidBackgroundPixelsError,
    ReferenceImageOutOfRangeError,
    RoiOutsideImageError,
)
from src.preprocess.steps.bc_adjust import BCAdjustStep
from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
from src.preprocess.steps.optical_density import OpticalDensityStep

logger = logging.getLogger(__name__)


# ============================================================
# Data
# ============================================================

@dataclass
class BatchTask:
    """A processing task for one input.

    Attributes
    ----------
    name
        A label for logging / GUI display (e.g. ``"group_A/run_01"``).
    input_path
        The input: an image folder, multipage TIFF, or video.
    output_tiff
        Destination for a multipage TIFF; omitted if ``None``. Pixels are 32-bit
        floats, or 16-bit integers when the I0 correction or FixedUint16Encoding
        step asks for it.
    output_avi
        Destination for an 8-bit review AVI; omitted if ``None``.
    output_tiff_folder
        Destination for one TIFF per frame, with the same pixel type as
        ``output_tiff``; omitted if ``None``.
    ref_slice
        Zero-based reference image index for display-range measurement.
        If set, overrides ``BCAdjustStep.ref_slice`` through the processing context.
    frame_start_1based / frame_end_1based
        Optional 1-based inclusive output range (``0`` for ``frame_end_1based``
        writes through the end of the sequence). Preceding frames remain
        accessible to temporal window steps so cut boundaries are not truncated.
    """

    name: str
    input_path: Path
    output_tiff: Optional[Path] = None
    output_avi: Optional[Path] = None
    output_tiff_folder: Optional[Path] = None
    ref_slice: Optional[int] = None
    frame_start_1based: int = 1
    frame_end_1based: int = 0


# Suspected temporary-output path length failure when Windows long paths are off.
ERROR_OUTPUT_PATH_TOO_LONG = "output_path_too_long"
# Measurement regions outside an input image, identified by processing step.
ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE = "measurement_roi_outside_image"
ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE = "fixed_pattern_roi_outside_image"
_ROI_ERROR_KINDS = {
    "bc_adjust": ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    "fixed_pattern_removal": ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE,
}
# Display-range reference index at or beyond the input sequence length.
ERROR_REFERENCE_IMAGE_OUT_OF_RANGE = "reference_image_out_of_range"
# ``BatchResult.error_kind`` for the I0/OD correction step: background shape or missing file.
ERROR_BACKGROUND_SIZE_MISMATCH = "background_size_mismatch"
ERROR_BACKGROUND_IMAGE_MISSING = "background_image_missing"
ERROR_INVALID_BACKGROUND_PIXELS = "invalid_background_pixels"
ERROR_FIXED_UINT16_OUT_OF_RANGE = "fixed_uint16_out_of_range"
ERROR_FIXED_UINT16_NONFINITE = "fixed_uint16_nonfinite"
ERROR_FIXED_UINT16_COMBINATION = "fixed_uint16_combination"
ERROR_IMAGECODECS_UNAVAILABLE = "imagecodecs_unavailable"
# The OD background-folder slice does not fit the folder, or the export frame
# range does not fit the series.
ERROR_BACKGROUND_RANGE = "background_range"
ERROR_FRAME_RANGE = "frame_range"
# Another process changed an output path with the same name in the
# destination while the outputs were being written or published.
ERROR_OUTPUT_CHANGED = "output_changed"
# The I0 correction step's 16-bit integer output cannot be used, by reason:
# another enabled step changes values, more than one I0 correction step is
# enabled, an input frame is not a one-channel uint8/uint16 image, or the
# background maximum is too large or not positive. Only the input type
# depends on the series; the GUI and CLI check the others before starting.
ERROR_INTEGER_OUTPUT_OTHER_STEP = "integer_output_other_step"
ERROR_INTEGER_OUTPUT_MULTIPLE_I0 = "integer_output_multiple_i0"
ERROR_INTEGER_OUTPUT_INPUT_TYPE = "integer_output_input_type"
ERROR_INTEGER_OUTPUT_BACKGROUND_TOO_LARGE = "integer_output_background_too_large"
ERROR_INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE = "integer_output_background_no_positive"
INTEGER_OUTPUT_ERROR_KINDS = {
    IntegerOutputUnavailableError.REASON_OTHER_STEP: ERROR_INTEGER_OUTPUT_OTHER_STEP,
    IntegerOutputUnavailableError.REASON_MULTIPLE_I0: ERROR_INTEGER_OUTPUT_MULTIPLE_I0,
    IntegerOutputUnavailableError.REASON_INPUT_TYPE: ERROR_INTEGER_OUTPUT_INPUT_TYPE,
    IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE:
        ERROR_INTEGER_OUTPUT_BACKGROUND_TOO_LARGE,
    IntegerOutputUnavailableError.REASON_BACKGROUND_NO_POSITIVE:
        ERROR_INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE,
}


def _known_error_kind(error: BaseException) -> Optional[str]:
    """Classify recognized region, reference-image, background-image, integer-output and output errors.

    Inspect the exception and its cause/context chain. Return ``None`` for
    unclassified errors. The GUI and CLI use this category for guidance.
    """

    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, IntegerOutputUnavailableError):
            return INTEGER_OUTPUT_ERROR_KINDS.get(current.reason)
        if isinstance(current, FixedUint16CombinationError):
            if current.reason == FixedUint16CombinationError.REASON_IMAGECODECS_UNAVAILABLE:
                return ERROR_IMAGECODECS_UNAVAILABLE
            return ERROR_FIXED_UINT16_COMBINATION
        if isinstance(current, FixedUint16RangeError):
            return (
                ERROR_FIXED_UINT16_NONFINITE
                if current.reason == "nonfinite"
                else ERROR_FIXED_UINT16_OUT_OF_RANGE
            )
        if isinstance(current, InvalidBackgroundPixelsError):
            return ERROR_INVALID_BACKGROUND_PIXELS
        if isinstance(current, ImageDecoderUnavailableError):
            return ERROR_IMAGECODECS_UNAVAILABLE
        if isinstance(current, RoiOutsideImageError):
            return _ROI_ERROR_KINDS.get(current.step_name)
        if isinstance(current, ReferenceImageOutOfRangeError):
            return ERROR_REFERENCE_IMAGE_OUT_OF_RANGE
        if isinstance(current, BackgroundSizeMismatchError):
            return ERROR_BACKGROUND_SIZE_MISMATCH
        if isinstance(current, BackgroundImageMissingError):
            return ERROR_BACKGROUND_IMAGE_MISSING
        if isinstance(current, BackgroundRangeError):
            return ERROR_BACKGROUND_RANGE
        if isinstance(current, FrameRangeError):
            return ERROR_FRAME_RANGE
        if isinstance(current, OutputTransactionConflictError):
            return ERROR_OUTPUT_CHANGED
        current = current.__cause__ or current.__context__
    return None


@dataclass
class BatchResult:
    """Result of one task, with elapsed wall time in seconds.

    ``n_frames_written`` counts frames written during this attempt, including
    frames later discarded on failure or cancellation. ``bc_min`` / ``bc_max``
    are display-range bounds in the processed image's intensity units.

    For a completed 16-bit integer TIFF output, ``value_scale`` is the scale S
    (stored value / S = ratio to the background); it is ``None`` for float32.
    ``background_invalid_pixels`` counts the pixels per frame whose background
    is not positive or not finite (or too close to 0 to divide by);
    ``clipped_pixels`` counts the other pixels
    limited to 65535 in all frames, and ``clipped_frames`` the frames with any.
    Neither kind can be restored to the original values.
    """

    task: BatchTask
    status: str  # "ok" | "skipped" | "failed" | "cancelled"
    message: str = ""
    elapsed_sec: float = 0.0
    n_frames_written: int = 0
    bc_min: Optional[float] = None
    bc_max: Optional[float] = None
    # A known failure cause the GUI can explain; ``None`` for other failures.
    error_kind: Optional[str] = None
    value_scale: Optional[int] = None
    background_invalid_pixels: int = 0
    clipped_pixels: int = 0
    clipped_frames: int = 0


def _canonical_path(path: Path) -> str:
    """Return a comparison key that resolves existing links and Windows case."""

    return os.path.normcase(os.path.abspath(os.fspath(Path(path).resolve(strict=False))))


def _paths_overlap(first: Path, second: Path) -> bool:
    """Whether either path is equal to, contains, or is contained by the other."""

    return _canonical_keys_overlap(_canonical_path(first), _canonical_path(second))


def _canonical_keys_overlap(first_key: str, second_key: str) -> bool:
    """Compare two keys returned by :func:`_canonical_path`."""

    try:
        common = os.path.commonpath((first_key, second_key))
    except ValueError:
        return False  # Different drives on Windows.
    return common == first_key or common == second_key


class BatchOutputOverlapError(ValueError):
    """Two batch outputs would write the same path or contain one another."""


def validate_batch_task_paths(
    tasks: Sequence[BatchTask],
    *,
    require_same_output_parent: bool = True,
) -> None:
    """Reject overlapping batch inputs and outputs after resolving their paths.

    Compare every output with every input and every other output; equality and
    both ancestor directions are rejected. If ``require_same_output_parent``
    is true, each task's outputs must also share a parent directory. The batch
    runners set it to false because grouped transactions support multiple parents.
    """

    inputs: list[tuple[BatchTask, Path]] = [
        (task, Path(task.input_path)) for task in tasks
    ]
    outputs: list[tuple[BatchTask, str, Path]] = []
    for task in tasks:
        task_outputs = [
            ("TIFF", Path(task.output_tiff)) if task.output_tiff is not None else None,
            ("AVI", Path(task.output_avi)) if task.output_avi is not None else None,
            (
                "TIFF folder",
                Path(task.output_tiff_folder),
            )
            if task.output_tiff_folder is not None
            else None,
        ]
        present = [item for item in task_outputs if item is not None]
        outputs.extend((task, label, path) for label, path in present)
        if require_same_output_parent and len(present) > 1:
            parents = {_canonical_path(path.parent) for _label, path in present}
            if len(parents) != 1:
                formatted = ", ".join(str(path) for _label, path in present)
                raise ValueError(
                    f"Task '{task.name}' has outputs in different parent directories. "
                    f"They cannot be committed as one recoverable transaction: {formatted}"
                )

    # Resolve each path once.  Resolving inside the pair loops queried the file
    # system for every combination and stalled large batches for minutes.
    input_keys = [_canonical_path(path) for _task, path in inputs]
    output_keys = [_canonical_path(path) for _task, _label, path in outputs]

    for (output_task, output_label, output_path), output_key in zip(outputs, output_keys):
        for (input_task, input_path), input_key in zip(inputs, input_keys):
            if _canonical_keys_overlap(output_key, input_key):
                raise ValueError(
                    f"Unsafe batch path overlap: {output_label} output '{output_path}' "
                    f"for task '{output_task.name}' is equal to, contains, or is "
                    f"contained by input '{input_path}' for task '{input_task.name}'."
                )

    for index, (first_task, first_label, first_path) in enumerate(outputs):
        first_key = output_keys[index]
        for offset, (second_task, second_label, second_path) in enumerate(
            outputs[index + 1 :], start=index + 1
        ):
            if _canonical_keys_overlap(first_key, output_keys[offset]):
                raise BatchOutputOverlapError(
                    f"Unsafe batch output overlap: {first_label} output '{first_path}' "
                    f"for task '{first_task.name}' and {second_label} output "
                    f"'{second_path}' for task '{second_task.name}' are equal or one "
                    "contains the other."
                )


# ============================================================
# Discovery
# ============================================================

_DEFAULT_TIFF_SUFFIX = "_edited_tif.tif"
_DEFAULT_AVI_SUFFIX = "_edited.avi"


def discover_three_level_tasks(
    root: Path,
    *,
    group_dirs: Sequence[str] = (),
    series_filter: str = "",
    output_tiff_dir: Optional[Path] = None,
    include_tiff: bool = True,
    include_avi: bool = True,
    tiff_suffix: str = _DEFAULT_TIFF_SUFFIX,
    avi_suffix: str = _DEFAULT_AVI_SUFFIX,
    skip_helpers: Sequence[str] = ("tif",),
) -> List[BatchTask]:
    """Scan ``{root}/{group}/{series}/tif/`` for TIFF sequences.

    A sequence folder must contain at least one file ending in ``.tif`` or
    ``.tiff``. File contents are read when the task runs.

    Parameters
    ----------
    root
        Parent directory containing group subdirectories.
    group_dirs
        First-level group names to target. If empty, every subdirectory
        directly under ``root`` is included.
    series_filter
        A substring required in the second-level series name. Empty matches all.
    output_tiff_dir
        A separate directory for TIFF outputs. If ``None``, TIFFs are written
        directly under each series folder. AVIs use the series folder.
    include_tiff / include_avi
        Select output types. If both are false, tasks have no output paths.
    skip_helpers
        Second-level directory names to ignore during discovery.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Batch root is not a directory: {root}")

    if not group_dirs:
        groups = [d.name for d in sorted(root.iterdir()) if d.is_dir()]
    else:
        groups = list(group_dirs)

    tasks: List[BatchTask] = []
    for group in groups:
        group_root = root / group
        if not group_root.is_dir():
            continue
        for series_dir in sorted(group_root.iterdir()):
            if not series_dir.is_dir():
                continue
            if series_dir.name in skip_helpers:
                continue
            if series_filter and series_filter not in series_dir.name:
                continue
            seq_dir = series_dir / "tif"
            if not seq_dir.is_dir():
                continue
            if not _has_any_tif(seq_dir):
                continue

            tasks.append(
                BatchTask(
                    name=f"{group}/{series_dir.name}",
                    input_path=seq_dir,
                    output_tiff=(
                        (output_tiff_dir / f"{series_dir.name}{tiff_suffix}")
                        if (include_tiff and output_tiff_dir is not None)
                        else (series_dir / f"{series_dir.name}{tiff_suffix}")
                        if include_tiff
                        else None
                    ),
                    output_avi=(
                        (series_dir / f"{series_dir.name}{avi_suffix}")
                        if include_avi
                        else None
                    ),
                )
            )
    validate_batch_task_paths(tasks, require_same_output_parent=False)
    return tasks


def discover_subfolders_with_tifs(
    root: Path,
    output_root: Path,
    *,
    name_filter: str = "",
    recursive: bool = False,
    include_tiff: bool = False,
    include_avi: bool = False,
    include_tiff_folder: bool = True,
    tiff_suffix: str = _DEFAULT_TIFF_SUFFIX,
    avi_suffix: str = _DEFAULT_AVI_SUFFIX,
    tiff_folder_suffix: str = "_processed",
) -> List[BatchTask]:
    """Create tasks for TIFF-containing folders under ``root``.

    Parameters
    ----------
    root
        Parent directory containing the TIFF subfolders.
    output_root
        Output directory. Each output is named ``<subfolder_name><suffix>``;
        nested folders use their relative path with separators replaced by ``_``.
    name_filter
        Required substring in the input folder name; empty matches all.
    recursive
        If true, scan ``root`` and all descendants. Otherwise, inspect only
        the directories directly under ``root``.
    include_tiff / include_avi / include_tiff_folder
        Select one or more output types. TIFF-folder output stores each frame
        separately; memory use still depends on the input and processing steps.
    tiff_folder_suffix
        Suffix for the output folder, for example ``_processed``.

    Returns
    -------
    list[BatchTask]
        Tasks in discovery order. Duplicate or overlapping output paths are rejected.
    """
    root = Path(root)
    output_root = Path(output_root)
    if not root.is_dir():
        raise ValueError(f"Batch root is not a directory: {root}")

    root_key = _canonical_path(root)
    output_key = _canonical_path(output_root)
    # Only a separate output subtree can be excluded from input discovery.
    prune_output = output_key != root_key and output_key.startswith(
        root_key.rstrip(os.sep) + os.sep
    )

    def is_output(path: Path) -> bool:
        if not prune_output:
            return False
        key = _canonical_path(path)
        return key == output_key or key.startswith(output_key + os.sep)

    def discovery_error(error: OSError) -> None:
        raise error

    candidates: List[Path] = []
    if recursive:
        for dirpath, dirs, files in os.walk(root, onerror=discovery_error):
            d = Path(dirpath)
            if is_output(d):
                dirs[:] = []
                continue
            dirs[:] = [name for name in dirs if not is_output(d / name)]
            if any(
                f.lower().endswith((".tif", ".tiff")) for f in files
            ):
                candidates.append(d)
    else:
        for entry in sorted(root.iterdir()):
            if not is_output(entry) and entry.is_dir() and _has_any_tif(entry):
                candidates.append(entry)

    if not (include_tiff or include_avi or include_tiff_folder):
        raise ValueError(
            "At least one of include_tiff, include_avi, and include_tiff_folder must be true."
        )

    tasks: List[BatchTask] = []
    seen_outputs: dict[Path, str] = {}
    for d in candidates:
        if name_filter and name_filter not in d.name:
            continue
        stem = d.name
        # Relative path under root for unique naming when recursive
        try:
            rel = d.relative_to(root)
            if len(rel.parts) > 1:
                stem = "_".join(rel.parts)
        except ValueError:
            pass

        tiff_path = (output_root / f"{stem}{tiff_suffix}") if include_tiff else None
        avi_path = (output_root / f"{stem}{avi_suffix}") if include_avi else None
        tfolder_path = (
            output_root / f"{stem}{tiff_folder_suffix}"
            if include_tiff_folder else None
        )

        # Collision check
        for path in (tiff_path, avi_path, tfolder_path):
            if path is None:
                continue
            prior = seen_outputs.get(path)
            if prior is not None:
                raise ValueError(
                    f"Output path collision: '{prior}' and '{d}' would both "
                    f"write to '{path}'. Rename one of the input folders."
                )
            seen_outputs[path] = str(d)

        tasks.append(
            BatchTask(
                name=stem,
                input_path=d,
                output_tiff=tiff_path,
                output_avi=avi_path,
                output_tiff_folder=tfolder_path,
            )
        )
    validate_batch_task_paths(tasks, require_same_output_parent=False)
    return tasks


def discover_from_paths(
    inputs: Iterable[Path],
    output_dir: Path,
    *,
    include_tiff: bool = True,
    include_avi: bool = True,
    tiff_suffix: str = _DEFAULT_TIFF_SUFFIX,
    avi_suffix: str = _DEFAULT_AVI_SUFFIX,
) -> List[BatchTask]:
    """Build tasks from an explicit list of inputs, skipping missing paths.

    File inputs use the filename stem. Folders named ``tif``, ``tiff``,
    ``frames``, ``img``, or ``images`` use their parent's name when available
    (e.g. ``series_01/tif/`` becomes ``series_01``); other folders use their own
    name. Duplicate or overlapping output paths raise ``ValueError``.
    """
    out = Path(output_dir)
    tasks: List[BatchTask] = []
    seen_outputs: dict[Path, str] = {}
    for p in inputs:
        p = Path(p)
        if not p.exists():
            logger.warning("discover_from_paths: skip missing %s", p)
            continue

        stem = _basename_for_output(p)

        tiff_path = (out / f"{stem}{tiff_suffix}") if include_tiff else None
        avi_path = (out / f"{stem}{avi_suffix}") if include_avi else None

        for path in (tiff_path, avi_path):
            if path is None:
                continue
            prior = seen_outputs.get(path)
            if prior is not None:
                raise ValueError(
                    f"Output path collision: both inputs '{prior}' and '{p}' would "
                    f"write to '{path}'. Make the inputs' parent folder names distinct, "
                    f"or rename one of them."
                )
            seen_outputs[path] = str(p)

        tasks.append(
            BatchTask(
                name=stem,
                input_path=p,
                output_tiff=tiff_path,
                output_avi=avi_path,
            )
        )
    validate_batch_task_paths(tasks, require_same_output_parent=False)
    return tasks


# These image-folder names use the parent name when deriving output names.
_GENERIC_FOLDER_NAMES = {"tif", "tiff", "frames", "img", "images"}


def _basename_for_output(p: Path) -> str:
    """Determine the output filename base from the input path (a heuristic to
    avoid collisions)."""
    if p.is_file():
        return p.stem
    name_lower = p.name.lower()
    if name_lower in _GENERIC_FOLDER_NAMES:
        parent = p.parent
        # Use the parent name if there is one and it is not the drive root
        if parent.name and parent != parent.parent:
            return parent.name
    return p.name


def _has_any_tif(folder: Path) -> bool:
    for entry in folder.iterdir():
        if entry.is_file() and entry.suffix.lower() in (".tif", ".tiff"):
            return True
    return False


# ============================================================
# Runner
# ============================================================

def pipeline_supports_review_avi(pipeline: ProcessingPipeline) -> bool:
    """Check for an enabled ``BCAdjustStep`` to measure the AVI display range.

    The GUI and CLI require this step before starting 8-bit review AVI export.
    This checks the setting, not the codec, output path, or input data.
    """
    return any(
        isinstance(step, BCAdjustStep) and step.enabled
        for step in pipeline.steps
    )


def pipeline_has_enabled_step(pipeline: ProcessingPipeline) -> bool:
    """Return whether ``pipeline`` has at least one enabled step.

    The GUI and CLI require one before starting image processing.
    """
    return any(step.enabled for step in pipeline.steps)


def run_batch(
    pipeline: ProcessingPipeline,
    tasks: Sequence[BatchTask],
    *,
    overwrite: bool = False,
    fps: float = 30.0,
    cancel: Optional[Callable[[], bool]] = None,
    on_overall_progress: Optional[Callable[[int, int], None]] = None,
    on_task_start: Optional[Callable[[BatchTask], None]] = None,
    on_task_done: Optional[Callable[[BatchResult], None]] = None,
    on_frame_progress: Optional[Callable[[BatchTask, int, int], None]] = None,
    on_phase_progress: Optional[Callable[[BatchTask, str, int, int], None]] = None,
    log_path: Optional[Path] = None,
) -> List[BatchResult]:
    """Execute a sequence of tasks in order.

    Parameters
    ----------
    pipeline
        Shared processing settings. Each task gets a fresh context, an initial
        display-range measurement, and the appropriate streaming method for its
        spatial or temporal steps.
    tasks
        Sequence of tasks to execute.
    overwrite
        If false, write only outputs that do not already exist. A TIFF folder
        counts as existing when it is nonempty. Skip a task only when none of
        its outputs require writing; existing output contents are not verified.
    fps
        Playback rate in frames per second for review AVI export; the input
        acquisition rate is not inferred from TIFF images.
    cancel
        ``() -> bool``, checked between tasks and during streaming. Remaining
        unstarted tasks are recorded as ``"cancelled"``.
    on_overall_progress
        ``(position, total_tasks)`` before each task, then
        ``(recorded_results, total_tasks)`` after the loop. The final count
        includes cancelled task records.
    on_task_start / on_task_done
        Called before/after a task runs; not called for unstarted cancelled tasks.
    on_frame_progress
        ``(task, frames_written, total_frames)`` after each frame is written.
        This precedes final output commit, so it does not confirm saved outputs.
    on_phase_progress
        ``(task, phase, sampled_count, total_samples)`` during measurement before
        frame output. Phase is ``'fixed_pattern'`` or ``'clahe_range'`` for fixed
        patterns or the intensity range used by local histogram equalization.
    log_path
        If given, append the batch log to this UTF-8 file.
    """
    # Grouped transactions support outputs in different parent directories.
    validate_batch_task_paths(tasks, require_same_output_parent=False)
    if cancel is None:
        cancel = _no_cancel

    log_fp = open(log_path, "a", encoding="utf-8") if log_path else None
    results: List[BatchResult] = []
    total = len(tasks)

    def _log(msg: str) -> None:
        line = f"[{_now()}] {msg}"
        logger.info(msg)
        if log_fp is not None:
            log_fp.write(line + "\n")
            log_fp.flush()

    try:
        _log(f"=== Batch start: {total} tasks ===")
        for i, task in enumerate(tasks):
            if on_overall_progress is not None:
                on_overall_progress(i, total)
            if cancel():
                _log("Batch cancelled before task " + task.name)
                # Record the remaining tasks as "cancelled"
                for remaining in tasks[i:]:
                    results.append(
                        BatchResult(
                            task=remaining,
                            status="cancelled",
                            message="not started (cancelled)",
                        )
                    )
                break
            if on_task_start is not None:
                on_task_start(task)
            _log(f"--- {task.name} ---")
            result = _run_one_task(
                pipeline,
                task,
                overwrite=overwrite,
                fps=fps,
                cancel=cancel,
                on_frame_progress=on_frame_progress,
                on_phase_progress=on_phase_progress,
                log=_log,
            )
            results.append(result)
            if on_task_done is not None:
                on_task_done(result)
        if on_overall_progress is not None:
            on_overall_progress(min(len(results), total), total)
        _log(_summary_line(results))
        _log("=== Batch end ===")
    finally:
        if log_fp is not None:
            log_fp.close()

    return results


# ============================================================
# Parallel job execution
# ============================================================

def _compute_cv2_threads(n_workers: int) -> int:
    """Choose a per-worker OpenCV thread request from the physical core count.

    Use ``max(1, physical_cores // n_workers)``. If hardware detection fails,
    use ``max(1, (os.cpu_count() or 4) // (2 * n_workers))``. These are scheduling
    heuristics: the minimum of one thread per worker can exceed the core count,
    and the returned value does not constrain every library's thread pool.
    """
    n_workers = max(1, int(n_workers))
    try:
        from src.preprocess.hardware import detect_cached
        phys = detect_cached().physical_cores
        return max(1, phys // n_workers)
    except Exception:
        cpu_n = os.cpu_count() or 4
        return max(1, cpu_n // (2 * n_workers))


def _run_one_task_in_subprocess(
    pipeline_json: str,
    task_dict: Dict[str, Any],
    overwrite: bool,
    fps: float,
    cv2_threads: int,
) -> Dict[str, Any]:
    """Reconstruct the pipeline from JSON and run one task in a child process.

    Only the result dictionary returns to the parent. This worker has no channel
    for frame progress or cancellation of a running task.
    """
    # Keep existing environment limits; request an OpenCV thread count below.
    # Environment settings may not affect libraries already initialized.
    cvt = max(1, int(cv2_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(cvt))
    os.environ.setdefault("MKL_NUM_THREADS", str(cvt))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(cvt))
    try:
        import cv2 as _cv2
        _cv2.setNumThreads(cvt)
    except Exception:
        pass

    from src.preprocess.pipeline import ProcessingPipeline as _Pipeline

    # Reconstruct BatchTask from task_dict
    task = BatchTask(
        name=task_dict["name"],
        input_path=Path(task_dict["input_path"]),
        output_tiff=Path(task_dict["output_tiff"]) if task_dict.get("output_tiff") else None,
        output_avi=Path(task_dict["output_avi"]) if task_dict.get("output_avi") else None,
        output_tiff_folder=Path(task_dict["output_tiff_folder"])
            if task_dict.get("output_tiff_folder") else None,
        ref_slice=task_dict.get("ref_slice"),
        frame_start_1based=int(task_dict.get("frame_start_1based", 1)),
        frame_end_1based=int(task_dict.get("frame_end_1based", 0)),
    )
    pipeline = _Pipeline.from_json(pipeline_json)

    # No inter-process cancellation or progress channel is provided.
    result = _run_one_task(
        pipeline, task,
        overwrite=overwrite, fps=fps,
        cancel=_no_cancel,
        on_frame_progress=None,
        log=lambda msg: None,  # Parent records each returned result and its error details.
    )

    # Return scalar result fields; the parent retains the original BatchTask.
    return {
        "name": result.task.name,
        "status": result.status,
        "message": result.message,
        "elapsed_sec": float(result.elapsed_sec),
        "n_frames_written": int(result.n_frames_written),
        "bc_min": float(result.bc_min) if result.bc_min is not None else None,
        "bc_max": float(result.bc_max) if result.bc_max is not None else None,
        "error_kind": result.error_kind,
        "value_scale": int(result.value_scale) if result.value_scale is not None else None,
        "background_invalid_pixels": int(result.background_invalid_pixels),
        "clipped_pixels": int(result.clipped_pixels),
        "clipped_frames": int(result.clipped_frames),
    }


def _defer_first_worker_interrupt(_signum, _frame):
    # The parent handles the first console interrupt and drains active work.
    # A second interrupt should still stop a worker that cannot finish.
    signal.signal(signal.SIGINT, signal.default_int_handler)


def _initialize_batch_worker():
    signal.signal(signal.SIGINT, _defer_first_worker_interrupt)


def run_batch_parallel(
    pipeline: ProcessingPipeline,
    tasks: Sequence[BatchTask],
    *,
    max_workers: int = 2,
    overwrite: bool = False,
    fps: float = 30.0,
    cancel: Optional[Callable[[], bool]] = None,
    on_overall_progress: Optional[Callable[[int, int], None]] = None,
    on_task_start: Optional[Callable[[BatchTask], None]] = None,
    on_task_done: Optional[Callable[[BatchResult], None]] = None,
    log_path: Optional[Path] = None,
) -> List[BatchResult]:
    """Execute tasks in child processes, returning results in completion order.

    Tasks write to separately validated destinations. Performance depends on
    input size, storage bandwidth, memory, and CPU availability.

    Parameters
    ----------
    max_workers
        Requested worker limit. Values below two use ``run_batch``. The parallel
        path sets an executor limit of at least two; larger limits are capped
        by the task count. OpenCV requests use ``_compute_cv2_threads``.
    cancel
        ``() -> bool``, checked during submission and as completed futures are
        collected. Pending futures are cancelled when possible. Running tasks
        finish before the executor closes. Results from tasks that could not
        be cancelled are still collected and returned.
    on_overall_progress
        ``(collected_results, total_tasks)`` after each result is collected.
    on_task_start
        Called when a task is submitted, not when its child starts processing.
    on_task_done
        Called for each collected result.

    Other arguments have the same meaning as in ``run_batch``. There are no
    per-frame or measurement-phase callbacks. Worker startup can outweigh the
    processing time for short jobs.
    """
    # Grouped transactions support outputs in different parent directories.
    validate_batch_task_paths(tasks, require_same_output_parent=False)
    if cancel is None:
        cancel = _no_cancel
    if max_workers < 2:
        # Fall back to the serial path (saves startup cost)
        return run_batch(
            pipeline, tasks,
            overwrite=overwrite, fps=fps,
            cancel=cancel,
            on_overall_progress=on_overall_progress,
            on_task_start=on_task_start,
            on_task_done=on_task_done,
            log_path=log_path,
        )

    n_total = len(tasks)
    n_workers = max(2, min(int(max_workers), n_total))
    cv2_threads = _compute_cv2_threads(n_workers)

    log_fp = open(log_path, "a", encoding="utf-8") if log_path else None
    results: List[BatchResult] = []

    def _log(msg: str) -> None:
        line = f"[{_now()}] {msg}"
        logger.info(msg)
        if log_fp is not None:
            log_fp.write(line + "\n")
            log_fp.flush()

    _log(
        f"=== Parallel batch start: {n_total} tasks × {n_workers} workers "
        f"(cv2 threads/worker = {cv2_threads}) ==="
    )

    pipeline_json = pipeline.to_json()

    def _task_to_dict(t: BatchTask) -> Dict[str, Any]:
        return {
            "name": t.name,
            "input_path": str(t.input_path),
            "output_tiff": str(t.output_tiff) if t.output_tiff else None,
            "output_avi": str(t.output_avi) if t.output_avi else None,
            "output_tiff_folder": (
                str(t.output_tiff_folder) if t.output_tiff_folder else None
            ),
            "ref_slice": t.ref_slice,
            "frame_start_1based": int(t.frame_start_1based),
            "frame_end_1based": int(t.frame_end_1based),
        }

    try:
        # The parent handles console interrupts, stops queuing work and waits
        # for running workers to finish their output transactions.
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_initialize_batch_worker) as ex:
            future_to_task: Dict[Future, BatchTask] = {}
            for t in tasks:
                if cancel():
                    break
                fut = ex.submit(
                    _run_one_task_in_subprocess,
                    pipeline_json, _task_to_dict(t),
                    overwrite, fps, cv2_threads,
                )
                future_to_task[fut] = t
                if on_task_start is not None:
                    on_task_start(t)

            n_done = 0
            cancellation_requested = False
            for fut in as_completed(future_to_task):
                if not cancellation_requested and cancel():
                    cancellation_requested = True
                    # Cancel work that has not started, then collect actual
                    # outcomes from every task already owned by a worker.
                    for f in future_to_task:
                        f.cancel()
                if fut.cancelled():
                    continue
                t = future_to_task[fut]
                try:
                    r_dict = fut.result()
                    result = BatchResult(
                        task=t,
                        status=r_dict["status"],
                        message=r_dict["message"],
                        elapsed_sec=r_dict["elapsed_sec"],
                        n_frames_written=r_dict["n_frames_written"],
                        bc_min=r_dict["bc_min"],
                        bc_max=r_dict["bc_max"],
                        error_kind=r_dict.get("error_kind"),
                        value_scale=r_dict.get("value_scale"),
                        background_invalid_pixels=int(r_dict.get("background_invalid_pixels") or 0),
                        clipped_pixels=int(r_dict.get("clipped_pixels") or 0),
                        clipped_frames=int(r_dict.get("clipped_frames") or 0),
                    )
                except Exception as exc:
                    logger.exception("Worker for task %s crashed", t.name)
                    result = BatchResult(
                        task=t, status="failed",
                        message=f"worker crash: {type(exc).__name__}: {exc}",
                    )
                results.append(result)
                _log(
                    f"  {result.task.name}: {result.status} "
                    f"({result.elapsed_sec:.1f}s, {result.n_frames_written} frames"
                    f"{_integer_output_log_suffix(result)})"
                    + (f" {result.error_kind or ''}: {result.message}"
                       if result.status != "ok" else "")
                )
                n_done += 1
                if on_overall_progress is not None:
                    on_overall_progress(n_done, n_total)
                if on_task_done is not None:
                    on_task_done(result)
        _log(_summary_line(results))
        _log("=== Parallel batch end ===")
    finally:
        if log_fp is not None:
            log_fp.close()
    return results


def _run_one_task(
    pipeline: ProcessingPipeline,
    task: BatchTask,
    *,
    overwrite: bool,
    fps: float,
    cancel: Callable[[], bool],
    on_frame_progress: Optional[Callable[[BatchTask, int, int], None]],
    on_phase_progress: Optional[Callable[[BatchTask, str, int, int], None]] = None,
    log: Callable[[str], None],
) -> BatchResult:
    start = time.monotonic()

    try:
        needs_tiff = task.output_tiff is not None and (
            overwrite or not Path(task.output_tiff).exists()
        )
        needs_avi = task.output_avi is not None and (
            overwrite or not Path(task.output_avi).exists()
        )
        # Any directory entry counts as existing output; an empty folder is written.
        needs_tfolder = task.output_tiff_folder is not None and (
            overwrite
            or not Path(task.output_tiff_folder).is_dir()
            or not any(Path(task.output_tiff_folder).iterdir())
        )

    except OSError as exc:
        return BatchResult(
            task=task, status="failed",
            message=f"Cannot inspect existing output: {type(exc).__name__}: {exc}",
            elapsed_sec=time.monotonic() - start,
        )

    if not needs_tiff and not needs_avi and not needs_tfolder:
        log(f"  skipped (no outputs require writing): {task.name}")
        return BatchResult(
            task=task,
            status="skipped",
            message="no outputs require writing",
            elapsed_sec=time.monotonic() - start,
        )

    # Load the input
    try:
        stack = ImageStack.from_path(task.input_path)
    except Exception as exc:
        log(f"  failed to load input: {exc}")
        return BatchResult(
            task=task,
            status="failed",
            message=f"load: {type(exc).__name__}: {exc}",
            elapsed_sec=time.monotonic() - start,
        )

    try:
        log(
            f"  input: {task.input_path}  ({stack.n_frames} frames, "
            f"{stack.width}x{stack.height})"
        )

        # TIFF outputs store 16-bit integers when the I0 correction step asks
        # for it; an AVI alone ignores the option. Check before writing, and
        # check each frame's stored type again when it is read.
        integer_plan = None
        fixed_plan = None
        if needs_tiff or needs_tfolder:
            try:
                fixed_plan = resolve_fixed_uint16_plan(pipeline, require_codec=True)
                integer_plan = None if fixed_plan is not None else plan_for_stack(pipeline, stack)
                for step in pipeline.steps:
                    if isinstance(step, OpticalDensityStep) and step.enabled:
                        step.background_snapshot(force_reload=True)
            except Exception as exc:
                log(f"  output check failed: {exc}")
                return BatchResult(
                    task=task,
                    status="failed",
                    message=f"output check: {type(exc).__name__}: {exc}",
                    elapsed_sec=time.monotonic() - start,
                    error_kind=_known_error_kind(exc),
                )
        else:
            try:
                for step in pipeline.steps:
                    if isinstance(step, OpticalDensityStep) and step.enabled:
                        step.background_snapshot(force_reload=True)
            except Exception as exc:
                log(f"  optical density background check failed: {exc}")
                return BatchResult(
                    task=task,
                    status="failed",
                    message=f"background check: {type(exc).__name__}: {exc}",
                    elapsed_sec=time.monotonic() - start,
                    error_kind=_known_error_kind(exc),
                )

        frame_indices = None
        if int(task.frame_start_1based) != 1 or int(task.frame_end_1based) != 0:
            try:
                frame_indices = resolve_frame_indices(
                    stack.n_frames, task.frame_start_1based, task.frame_end_1based
                )
            except Exception as exc:
                log(f"  invalid frame range: {exc}")
                return BatchResult(
                    task=task,
                    status="failed",
                    message=f"frame range: {type(exc).__name__}: {exc}",
                    elapsed_sec=time.monotonic() - start,
                    error_kind=_known_error_kind(exc),
                )

        frames = integer_input_frames(stack, integer_plan)

        # Measure the initial display intensity range.
        ctx: dict = {}
        if task.ref_slice is not None:
            ctx["ref_slice"] = int(task.ref_slice)
        try:
            ctx = pipeline.measure_bc(frames, ctx)
        except Exception as exc:
            log(f"  could not measure the display intensity range: {exc}")
            return BatchResult(
                task=task,
                status="failed",
                message=f"display intensity range measurement: {type(exc).__name__}: {exc}",
                elapsed_sec=time.monotonic() - start,
                error_kind=_known_error_kind(exc),
            )

        if cancel():
            return BatchResult(
                task=task,
                status="cancelled",
                message="cancelled before main loop",
                elapsed_sec=time.monotonic() - start,
                bc_min=ctx.get("bc_min"),
                bc_max=ctx.get("bc_max"),
            )

        if needs_avi and ("bc_min" not in ctx or "bc_max" not in ctx):
            log("  AVI export requires a measured display intensity range; enable the Display range step")
            return BatchResult(
                task=task,
                status="failed",
                message="The display intensity range required for AVI export is unavailable",
                elapsed_sec=time.monotonic() - start,
            )

        final_outputs: list[Path] = []
        # Outputs that are folders of numbered images (their file names add length).
        directory_outputs: list[Path] = []
        if needs_tiff and task.output_tiff is not None:
            final_outputs.append(Path(task.output_tiff))
        if needs_avi and task.output_avi is not None:
            final_outputs.append(Path(task.output_avi))
        if needs_tfolder and task.output_tiff_folder is not None:
            final_outputs.append(Path(task.output_tiff_folder))
            directory_outputs.append(Path(task.output_tiff_folder))

        n_frames_written = 0
        failure: Optional[str] = None
        # The exception behind ``failure``, kept to classify known causes.
        failure_exc: Optional[BaseException] = None
        cancelled = False
        tiff_range_applied = False
        # The TIFF writers, read after the transaction for the integer counts.
        tiff_w: Optional[TiffStackWriter] = None
        tfolder_w: Optional[TiffFolderWriter] = None
        try:
            # Prepare journals before opening temporary outputs. Leaving without a
            # commit aborts the writes; the transaction layer handles later recovery
            # if the process is interrupted.
            with _GroupedOutputTransactions(final_outputs) as output_transaction:
                tiff_temp: Optional[Path] = (
                    output_transaction.staged_path(task.output_tiff)
                    if needs_tiff and task.output_tiff is not None
                    else None
                )
                avi_temp: Optional[Path] = (
                    output_transaction.staged_path(task.output_avi)
                    if needs_avi and task.output_avi is not None
                    else None
                )
                tfolder_temp: Optional[Path] = (
                    output_transaction.staged_path(task.output_tiff_folder)
                    if needs_tfolder and task.output_tiff_folder is not None
                    else None
                )

                avi_w: Optional[AviStackWriter] = None
                try:
                    if tiff_temp is not None:
                        tiff_w = TiffStackWriter(tiff_temp)
                        if fixed_plan is not None:
                            tiff_w.set_fixed_uint16_output(fixed_plan)
                        else:
                            tiff_w.set_integer_output(integer_plan)
                    if tfolder_temp is not None:
                        tfolder_w = TiffFolderWriter(tfolder_temp)
                        if fixed_plan is not None:
                            tfolder_w.set_fixed_uint16_output(fixed_plan)
                        else:
                            tfolder_w.set_integer_output(integer_plan)
                    # Initialize AVI output on the first frame, using the range
                    # measured by streaming after temporal and spatial processing.

                    expected_total = len(frame_indices) if frame_indices is not None else int(stack.n_frames)

                    def on_frame(idx: int, out: np.ndarray, _ctx: dict) -> None:
                        nonlocal n_frames_written, tiff_range_applied, avi_w
                        # Use the range produced by the actual streaming pass.  Temporal
                        # and fixed-pattern steps can update it after the initial measure.
                        if not tiff_range_applied:
                            bc_min, bc_max = _ctx.get("bc_min"), _ctx.get("bc_max")
                            if bc_min is not None and bc_max is not None:
                                if tiff_w is not None:
                                    tiff_w.set_display_range(float(bc_min), float(bc_max))
                                if tfolder_w is not None:
                                    tfolder_w.set_display_range(float(bc_min), float(bc_max))
                            tiff_range_applied = True
                        if avi_temp is not None and avi_w is None:
                            bc_min, bc_max = _ctx.get("bc_min"), _ctx.get("bc_max")
                            if bc_min is None or bc_max is None:
                                # Streaming may replace the initial display range.
                                raise RuntimeError(
                                    "The display intensity range required for AVI export is unavailable"
                                )
                            avi_w = AviStackWriter(
                                avi_temp,
                                fps=fps,
                                bc_min=float(bc_min),
                                bc_max=float(bc_max),
                            )
                        if tiff_w is not None:
                            tiff_w.write_frame(idx, out, frame_ctx=_ctx)
                        if tfolder_w is not None:
                            tfolder_w.write_frame(idx, out, frame_ctx=_ctx)
                        if avi_w is not None:
                            avi_w.write_frame(idx, out)
                        n_frames_written += 1
                        if on_frame_progress is not None:
                            on_frame_progress(task, n_frames_written, expected_total)

                    phase_cb = (
                        (lambda phase, c, t: on_phase_progress(task, phase, c, t))
                        if on_phase_progress is not None else None
                    )

                    if pipeline.has_temporal_step():
                        ctx = pipeline.apply_streaming_with_temporal(
                            frames, ctx, on_frame=on_frame, cancel=cancel,
                            phase_progress_cb=phase_cb,
                            frame_indices=frame_indices,
                        )
                    else:
                        ctx = pipeline.apply_streaming(
                            frames, ctx, on_frame=on_frame, cancel=cancel,
                            phase_progress_cb=phase_cb,
                            frame_indices=frame_indices,
                        )
                except Exception as exc:
                    logger.exception("Task failed: %s", task.name)
                    failure = f"{type(exc).__name__}: {exc}"
                    failure_exc = exc
                finally:
                    for label, writer in (
                        ("TIFF", tiff_w),
                        ("TIFF folder", tfolder_w),
                        ("AVI", avi_w),
                    ):
                        if writer is None:
                            continue
                        try:
                            if writer is tiff_w:
                                writer.close(verify=(failure is None and not bool(ctx.get("_cancelled"))))
                            else:
                                writer.close()
                        except Exception as exc:
                            logger.exception("Could not close %s output for %s", label, task.name)
                            if failure is None:
                                failure = f"close {label}: {type(exc).__name__}: {exc}"
                                failure_exc = exc

                cancelled = bool(ctx.get("_cancelled"))
                if failure is None and not cancelled:
                    try:
                        output_transaction.commit()
                    except Exception as exc:
                        logger.exception("Could not commit outputs for %s", task.name)
                        failure = f"output commit: {type(exc).__name__}: {exc}"
                        failure_exc = exc
        except Exception as exc:
            logger.exception("Output transaction failed for %s", task.name)
            if failure is None:
                failure = f"output transaction: {type(exc).__name__}: {exc}"
                failure_exc = exc

        elapsed = time.monotonic() - start

        if failure is not None:
            error_kind: Optional[str] = None
            if failure_exc is not None:
                error_kind = _known_error_kind(failure_exc)
                if error_kind is None and is_windows_path_length_failure(
                    failure_exc, final_outputs, directory_outputs
                ):
                    error_kind = ERROR_OUTPUT_PATH_TOO_LONG
            if error_kind == ERROR_OUTPUT_PATH_TOO_LONG:
                log(
                    "  the temporary output path exceeds the Windows path limit "
                    "(long-path support is off); choose a shorter output folder"
                )
            log(f"  failed after writing {n_frames_written} frames: {failure}")
            return BatchResult(
                task=task,
                status="failed",
                message=failure,
                elapsed_sec=elapsed,
                n_frames_written=n_frames_written,
                bc_min=ctx.get("bc_min"),
                bc_max=ctx.get("bc_max"),
                error_kind=error_kind,
            )

        if cancelled:
            log(
                f"  cancelled after {n_frames_written}/{stack.n_frames} frames "
                f"({elapsed:.1f}s); partial output discarded"
            )
            return BatchResult(
                task=task,
                status="cancelled",
                message=f"wrote {n_frames_written} frames before cancel (discarded)",
                elapsed_sec=elapsed,
                n_frames_written=n_frames_written,
                bc_min=ctx.get("bc_min"),
                bc_max=ctx.get("bc_max"),
            )

        result = BatchResult(
            task=task,
            status="ok",
            message=f"wrote {n_frames_written} frames",
            elapsed_sec=elapsed,
            n_frames_written=n_frames_written,
            bc_min=ctx.get("bc_min"),
            bc_max=ctx.get("bc_max"),
        )
        counted_writer = tiff_w if tiff_w is not None else tfolder_w
        if fixed_plan is not None and tfolder_w is not None and task.output_tiff_folder is not None:
            summary = tfolder_w.fixed_manifest_summary()
            summary["pipeline"] = pipeline.to_dict()
            summary["source"] = str(task.input_path)
            summary["frame_start_1based"] = int(task.frame_start_1based)
            summary["frame_end_1based"] = int(task.frame_end_1based)
            manifest_dest = Path(task.output_tiff_folder) / ".shinari_preprocess_manifest.json"
            tmp_manifest = Path(task.output_tiff_folder) / f".pm-{uuid.uuid4().hex[:8]}.tmp"
            try:
                tmp_manifest.write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp_manifest, manifest_dest)
            except OSError:
                logger.warning("Could not write fixed-uint16 summary manifest", exc_info=True)
                try:
                    tmp_manifest.unlink(missing_ok=True)
                except OSError:
                    pass
        if integer_plan is not None and counted_writer is not None:
            record = integer_output_record(integer_plan, counted_writer)
            result.value_scale = record["value_scale"]
            result.background_invalid_pixels = record["background_invalid_pixels"]
            result.clipped_pixels = record["clipped_pixels"]
            result.clipped_frames = record["clipped_frames"]
        log(
            f"  ok ({n_frames_written} frames, {elapsed:.1f}s"
            f"{_integer_output_log_suffix(result)})"
        )
        return result

    finally:
        stack.close()


# ============================================================
# Helpers
# ============================================================

def _no_cancel() -> bool:
    return False


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _integer_output_log_suffix(result: BatchResult) -> str:
    """Log text for a 16-bit integer output: its scale and the unrecoverable pixels."""
    if result.value_scale is None:
        return ""
    text = f"; 16-bit integers, scale {result.value_scale}"
    if unrecoverable_pixels(
        {
            "background_invalid_pixels": result.background_invalid_pixels,
            "clipped_pixels": result.clipped_pixels,
        },
        result.n_frames_written,
    ):
        text += (
            f"; unrecoverable pixels: {result.background_invalid_pixels} per frame "
            f"(flat-field image 0 or less or not finite), {result.clipped_pixels} "
            f"clipped at 65535 in {result.clipped_frames} frames"
        )
    return text


def _summary_line(results: Sequence[BatchResult]) -> str:
    counts: dict[str, int] = {}
    total_frames = 0
    total_sec = 0.0
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        total_frames += r.n_frames_written
        total_sec += r.elapsed_sec
    parts = [f"{k}={v}" for k, v in counts.items()]
    return (
        "Summary: " + ", ".join(parts)
        + f"; processed_frames={total_frames}; summed_task_time={total_sec:.1f}s"
    )
