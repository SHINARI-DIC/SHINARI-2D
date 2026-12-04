r"""Apply one saved image-processing pipeline to several image sequences.

Save and check a pipeline in SHINARI-2D's Image Processing window first.
In the extracted folder, open the SHINARI-2D subfolder (the one containing
Start_Preprocess.bat) and run the command there in Windows PowerShell.
Use the Python environment created by setup. Another Python
installation may not have the required packages. Replace every example
path with a path on your computer. This single-line example lists tasks and
writes nothing::

    & "$env:LOCALAPPDATA\SHINARI-2D\venv\Scripts\python.exe" .\scripts\preprocess_batch.py --preset C:\analysis\my_pipeline.json --inputs C:\images\series_a.tif C:\images\series_b --output-dir C:\analysis\processed --no-avi --dry-run

Remove ``--dry-run`` to write TIFF outputs: 32-bit floating point, or 16-bit
integers when "Save as 16-bit integers" is on in the pipeline's flat-field
correction (I/I0) step. To write a review AVI too,
remove ``--no-avi`` and choose its playback rate with ``--fps``. TIFF images
do not contain a reliable capture rate that this command can infer. The AVI
also needs an enabled Display range step (the brightness/contrast range
measurement) in the saved pipeline; without it, the command stops before
processing. The command also returns exit code 2 before processing when the
pipeline file cannot be read or has no enabled step, when the pipeline or its
flat-field image does not allow 16-bit integer TIFF output that it asks for,
when the three-level root or a path given to ``--inputs`` does not exist, or
when two inputs would share one output name. A search that finds no image
sequence processes nothing and returns exit code 0. After processing starts,
the exit code is 1 when a task failed and 130 when Ctrl+C cancelled the run.
The optional three-level directory search is described in ``--help``.
"""

from __future__ import annotations

import argparse
import logging
import math
import signal
import sys
import time
from pathlib import Path

# Add the project root to the import path for direct script execution.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.preprocess.batch import (
    ERROR_BACKGROUND_IMAGE_MISSING,
    ERROR_BACKGROUND_RANGE,
    ERROR_BACKGROUND_SIZE_MISMATCH,
    ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE,
    ERROR_FIXED_UINT16_COMBINATION,
    ERROR_FIXED_UINT16_NONFINITE,
    ERROR_FIXED_UINT16_OUT_OF_RANGE,
    ERROR_FRAME_RANGE,
    ERROR_IMAGECODECS_UNAVAILABLE,
    ERROR_INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE,
    ERROR_INTEGER_OUTPUT_BACKGROUND_TOO_LARGE,
    ERROR_INTEGER_OUTPUT_INPUT_TYPE,
    ERROR_INTEGER_OUTPUT_MULTIPLE_I0,
    ERROR_INTEGER_OUTPUT_OTHER_STEP,
    ERROR_INVALID_BACKGROUND_PIXELS,
    ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    ERROR_OUTPUT_CHANGED,
    ERROR_OUTPUT_PATH_TOO_LONG,
    ERROR_REFERENCE_IMAGE_OUT_OF_RANGE,
    BatchResult,
    BatchTask,
    discover_from_paths,
    discover_three_level_tasks,
    pipeline_has_enabled_step,
    pipeline_supports_review_avi,
    run_batch,
    run_batch_parallel,
)
from src.preprocess.integer_output import (
    IntegerOutputUnavailableError,
    check_static_conditions,
    unrecoverable_pixels,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageDecoderUnavailableError
from src.preprocess.steps.base import (
    BackgroundImageMissingError,
    BackgroundRangeError,
    BackgroundSizeMismatchError,
    FixedUint16CombinationError,
    InvalidBackgroundPixelsError,
)
from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
from src.preprocess.steps.i0_correction import I0CorrectionStep
from src.preprocess.steps.optical_density import OpticalDensityStep

logger = logging.getLogger("shinari.preprocess.batch_cli")

# 130 follows the shell convention for a command stopped by Ctrl+C (128 plus
# SIGINT). Other exit codes: 0 success, 1 a task failed, 2 invalid input.
EXIT_CANCELLED = 130

# Step names as the English Image Processing window shows them.
_STEP_TITLES = {
    "i0_correction": "Flat-field correction (I/I0)",
    "optical_density": "Optical density (OD)",
    "log_transform": "Log transform",
    "outlier_removal": "Outlier removal",
    "temporal_spike_removal": "Temporal spike removal",
    "temporal_average": "Time average",
    "spatial_self_background": "Spatial self-background subtraction",
    "gaussian_blur": "Gaussian blur",
    "bc_adjust": "Display range",
    "fixed_pattern_removal": "Fixed-pattern removal",
    "clahe": "Local contrast",
    "fixed_uint16_encoding": "Fixed 16-bit OD encoding",
}
_TURN_OFF_UINT16 = (
    'turn off "Save as 16-bit integers" in the flat-field correction (I/I0) step '
    "and save the pipeline again"
)


def _integer_output_guidance(reason: str, step_name: str = "", background_max=None) -> str:
    """English guidance for an unusable 16-bit integer TIFF output."""
    if reason == IntegerOutputUnavailableError.REASON_OTHER_STEP:
        step = _STEP_TITLES.get(step_name, step_name)
        return (
            f'"Save as 16-bit integers" cannot be used together with the enabled {step} '
            f"step. Disable that step, or {_TURN_OFF_UINT16}."
        )
    if reason == IntegerOutputUnavailableError.REASON_MULTIPLE_I0:
        return (
            '"Save as 16-bit integers" can be used only when exactly one flat-field '
            "correction (I/I0) step is enabled. Keep only one, or "
            f"{_TURN_OFF_UINT16}."
        )
    if reason == IntegerOutputUnavailableError.REASON_INPUT_TYPE:
        return (
            '"Save as 16-bit integers" can be used only with grayscale integer input '
            "images (8-bit or 16-bit), and this series has other images. Process only "
            f"such series, or {_TURN_OFF_UINT16}."
        )
    if reason == IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE:
        shown = "" if background_max is None else f" ({float(background_max):g})"
        return (
            f"The maximum of the flat-field image{shown} is too large to store the ratio "
            f"as 16-bit integers; it must be 16220 or less. "
            f"{_TURN_OFF_UINT16[:1].upper()}{_TURN_OFF_UINT16[1:]}."
        )
    if reason == IntegerOutputUnavailableError.REASON_BACKGROUND_NO_POSITIVE:
        return (
            '"Save as 16-bit integers" cannot be used because the flat-field image has '
            "no positive value. Check the flat-field image of the flat-field correction "
            "(I/I0) step."
        )
    return f"16-bit integer TIFF output cannot be used ({reason})."


def _fixed_uint16_guidance(exc: FixedUint16CombinationError) -> str:
    """English guidance for an invalid Fixed 16-bit OD encoding combination or codec."""
    if exc.reason == FixedUint16CombinationError.REASON_CONFLICT_I0_UINT16:
        return (
            '"Fixed 16-bit OD encoding" cannot be combined with Flat-field correction '
            '(I/I0) "Save as 16-bit integers". Disable one of them and save the pipeline again.'
        )
    if exc.reason == FixedUint16CombinationError.REASON_OTHER_STEP_AFTER:
        step = _STEP_TITLES.get(exc.conflict_step_name, exc.conflict_step_name)
        return (
            f'"Fixed 16-bit OD encoding" cannot be followed by {step}; keep it as the '
            "final value-modifying step (only Display range may follow it)."
        )
    if exc.reason == FixedUint16CombinationError.REASON_MULTIPLE_FIXED:
        return (
            'Only one "Fixed 16-bit OD encoding" step may be enabled in a pipeline.'
        )
    if exc.reason == FixedUint16CombinationError.REASON_IMAGECODECS_UNAVAILABLE:
        mode = exc.conflict_step_name or "deflate_pred2"
        return (
            f'TIFF compression mode "{mode}" requires the imagecodecs package, '
            'which is unavailable in this environment. Set "TIFF compression" of the '
            '"Fixed 16-bit OD encoding" step to "Uncompressed" in the Image Processing '
            'window and save the pipeline again, or repair the environment with setup.bat.'
        )
    return str(exc)


_INTEGER_OUTPUT_REASONS_BY_KIND = {
    ERROR_INTEGER_OUTPUT_OTHER_STEP: IntegerOutputUnavailableError.REASON_OTHER_STEP,
    ERROR_INTEGER_OUTPUT_MULTIPLE_I0: IntegerOutputUnavailableError.REASON_MULTIPLE_I0,
    ERROR_INTEGER_OUTPUT_INPUT_TYPE: IntegerOutputUnavailableError.REASON_INPUT_TYPE,
    ERROR_INTEGER_OUTPUT_BACKGROUND_TOO_LARGE:
        IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE,
    ERROR_INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE:
        IntegerOutputUnavailableError.REASON_BACKGROUND_NO_POSITIVE,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preprocess_batch",
        description=(
            "Apply a saved SHINARI-2D image-processing pipeline to image sequences. "
            "Use --inputs for explicit paths or --three-level-root for root/group/series/tif folders. "
            "TIFF and an 8-bit review AVI are written by default. TIFF pixels are 32-bit "
            "floating point, or 16-bit integers when \"Save as 16-bit integers\" is on in the "
            "flat-field correction (I/I0) step. The AVI needs --fps "
            "and an enabled Display range step (brightness/contrast range measurement) in "
            "the pipeline; otherwise add --no-avi."
        ),
    )
    p.add_argument(
        "--preset", required=True, type=Path,
        help="Pipeline JSON saved and checked in the Image Processing window.",
    )

    # Optional three-level layout.
    p.add_argument(
        "--three-level-root", dest="input_root", type=Path,
        help="Root of {root}/{group}/{series}/tif/ folders.",
    )
    p.add_argument(
        "--group", dest="group", action="append", default=None,
        metavar="GROUP",
        help="Restrict first-level group folders; repeat for several.",
    )
    p.add_argument(
        "--filter", default="", metavar="SUBSTRING",
        help="Process only series folders whose names contain this text.",
    )
    p.add_argument(
        "--output-tiff-dir", type=Path,
        help="Separate TIFF output directory in three-level mode; AVI stays beside each series.",
    )

    # Explicit input paths.
    p.add_argument(
        "--inputs", nargs="+", type=Path,
        help="Image folders, multipage TIFFs, or videos (alternative to --three-level-root).",
    )
    p.add_argument(
        "--output-dir", type=Path,
        help="Output directory for --inputs mode.",
    )

    # Shared output and execution options.
    p.add_argument(
        "--no-tiff", action="store_true",
        help="Do not write TIFF outputs.",
    )
    p.add_argument(
        "--tiff-folder", action="store_true",
        help=(
            "Write per-frame TIFFs into <output-dir>/<series>_processed for each "
            "--inputs sequence."
        ),
    )
    p.add_argument(
        "--no-avi", action="store_true",
        help="Do not write 8-bit AVI outputs.",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing output files (default: skip).",
    )
    p.add_argument(
        "--fps", type=float, default=None,
        help="Review AVI playback rate in frames per second; required for AVI output. The TIFF capture rate is not inferred.",
    )
    p.add_argument(
        "--ref-slice", type=int, default=None,
        help="Override the zero-based reference frame for brightness/contrast adjustment.",
    )
    p.add_argument(
        "--frame-start", type=int, default=1,
        help="1-based first output frame index (preceding raw frames remain available for temporal steps; default: 1).",
    )
    p.add_argument(
        "--frame-end", type=int, default=0,
        help="1-based inclusive last output frame index; 0 writes through the end (default: 0).",
    )
    p.add_argument(
        "--bg-path", type=Path, default=None,
        help="Override the background image file or folder for Optical density / Flat-field correction steps.",
    )
    p.add_argument(
        "--bg-start", type=int, default=None,
        help="Override 1-based start index for Optical density folder background selection.",
    )
    p.add_argument(
        "--bg-end", type=int, default=None,
        help="Override 1-based end index (0 = last file) for Optical density folder background selection.",
    )
    p.add_argument(
        "--bg-step", type=int, default=None,
        help="Override sampling step for Optical density folder background selection.",
    )
    p.add_argument(
        "--log", type=Path,
        help="Append per-task log to this file; its folder must already exist.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Discover tasks and print them without executing.",
    )
    p.add_argument(
        "--max-workers", "--jobs", dest="max_workers", default=None,
        metavar="N",
        help=(
            "Number of independent image sequences to process at once; default 1. "
            "Use 'auto' to choose from CPU cores and memory. With 'auto', "
            "SHINARI_PREPROCESS_MAX_JOBS can override that estimate. "
            "Parallel processing needs at least 2 sequences and 2 workers; "
            "it reports completed sequences instead of frame-by-frame progress."
        ),
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose log output.",
    )
    return p


def _resolve_max_workers(raw: object, n_tasks: int) -> int:
    """Resolve a worker count; default to one if detection or input fails.

    ``auto`` estimates from the reported physical-core count and total RAM. An
    explicit integer selects that many workers, with a minimum of one.
    """
    if raw is None:
        return 1
    s = str(raw).strip().lower()
    if not s:
        return 1
    if s == "auto":
        try:
            from src.preprocess.hardware import detect_cached
            return max(1, detect_cached().batch_job_workers())
        except Exception:
            return 1
    try:
        return max(1, int(s))
    except (TypeError, ValueError):
        logger.warning("Invalid --max-workers value (%r); processing sequentially", raw)
        return 1


def _one_line_reason(exc: BaseException) -> str:
    """Return the first line of an exception message for a one-line report."""
    if isinstance(exc, KeyError) and exc.args:
        return f"missing key {exc.args[0]!r}"
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # An option that belongs to the other input mode would be ignored without a
    # message, so reject the combination before anything is processed.
    if args.input_root is not None and args.inputs:
        logger.error("Use either --three-level-root or --inputs, not both.")
        return 2
    if args.input_root is not None and args.output_dir is not None:
        logger.error(
            "--output-dir is only for --inputs. With --three-level-root, use "
            "--output-tiff-dir for the TIFF folder; AVI files stay beside each series."
        )
        return 2
    if args.input_root is None and (
        args.group or args.filter or args.output_tiff_dir is not None
    ):
        logger.error(
            "--group, --filter and --output-tiff-dir are only for --three-level-root."
        )
        return 2
    if args.input_root is not None and args.tiff_folder:
        logger.error(
            "--tiff-folder is only for --inputs. With --three-level-root, use "
            "--output-tiff-dir for the TIFF output folder."
        )
        return 2

    if not args.preset.exists():
        logger.error("Preset not found: %s", args.preset)
        return 2

    try:
        pipeline = ProcessingPipeline.from_json(args.preset.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # json.JSONDecodeError is a ValueError; from_dict raises ValueError for
        # an unknown step or schema version and KeyError for a step without
        # a name; a folder or an unreadable file raises OSError.
        logger.error(
            "Cannot read the pipeline file: %s (%s). Choose a pipeline JSON "
            "saved in the Image Processing window.",
            args.preset, _one_line_reason(exc),
        )
        return 2
    logger.info("Loaded preset: %s (%d steps)", args.preset, len(pipeline))

    include_tiff = not args.no_tiff
    include_tiff_folder = bool(args.tiff_folder)
    include_avi = not args.no_avi
    if not include_tiff and not include_tiff_folder and not include_avi:
        logger.error("Both --no-tiff and --no-avi specified without --tiff-folder; nothing to do.")
        return 2
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        logger.error("--fps must be a positive, finite AVI playback rate.")
        return 2
    if int(args.frame_start) < 1:
        logger.error("--frame-start must be >= 1 (got %d).", args.frame_start)
        return 2
    if int(args.frame_end) < 0:
        logger.error("--frame-end must be >= 0 (0 means last frame; got %d).", args.frame_end)
        return 2
    if int(args.frame_end) > 0 and int(args.frame_end) < int(args.frame_start):
        logger.error(
            "--frame-end (%d) must be >= --frame-start (%d).",
            args.frame_end, args.frame_start,
        )
        return 2
    if args.bg_start is not None and int(args.bg_start) < 1:
        logger.error("--bg-start must be >= 1 (got %d).", args.bg_start)
        return 2
    if args.bg_end is not None and int(args.bg_end) < 0:
        logger.error("--bg-end must be >= 0 (got %d).", args.bg_end)
        return 2
    if args.bg_step is not None and int(args.bg_step) < 1:
        logger.error("--bg-step must be >= 1 (got %d).", args.bg_step)
        return 2

    # Apply CLI background overrides onto matching enabled steps (or all matching steps if none enabled).
    if args.bg_path is not None or args.bg_start is not None or args.bg_end is not None or args.bg_step is not None:
        od_steps = [s for s in pipeline.steps if isinstance(s, OpticalDensityStep) and s.enabled]
        i0_steps = [s for s in pipeline.steps if isinstance(s, I0CorrectionStep) and s.enabled]
        if (args.bg_start is not None or args.bg_end is not None or args.bg_step is not None) and not od_steps:
            logger.error(
                "--bg-start / --bg-end / --bg-step require an enabled Optical density (OD) step."
            )
            return 2
        if args.bg_path is not None and not od_steps and not i0_steps:
            logger.error(
                "--bg-path requires an enabled Optical density (OD) or Flat-field correction (I/I0) step."
            )
            return 2
        try:
            for step in od_steps:
                if args.bg_path is not None:
                    step.bg_path = str(args.bg_path)
                if args.bg_start is not None:
                    step.bg_start_1based = int(args.bg_start)
                if args.bg_end is not None:
                    step.bg_end_1based = int(args.bg_end)
                if args.bg_step is not None:
                    step.bg_step = int(args.bg_step)
                step._validate()
                step.invalidate_cache()
            for step in i0_steps:
                if args.bg_path is not None:
                    step.bg_path = str(args.bg_path)
                    step.invalidate_cache()
        except ValueError as exc:
            logger.error("Invalid background override: %s", _one_line_reason(exc))
            return 2

    # Check every pipeline and AVI requirement before discovery so that one
    # run reports all of them instead of failing each task after its input
    # has loaded.
    ready = True
    if not pipeline_has_enabled_step(pipeline):
        logger.error(
            "The pipeline has no enabled processing step: %s. Save a pipeline "
            "with at least one enabled step in the Image Processing window.",
            args.preset,
        )
        ready = False
    if include_avi and args.fps is None:
        logger.error("AVI output requires --fps for the review video's playback rate.")
        ready = False
    if include_avi and not pipeline_supports_review_avi(pipeline):
        logger.error(
            "AVI output requires an enabled Display range step (brightness/contrast "
            "range measurement) in the pipeline; add or enable it in the Image "
            "Processing window and save the pipeline again, or use --no-avi."
        )
        ready = False
    if include_tiff or include_tiff_folder:
        # 16-bit integer TIFF output: the conditions that do not depend on the
        # input series. The AVI alone ignores the option.
        try:
            check_static_conditions(pipeline)
        except IntegerOutputUnavailableError as exc:
            logger.error(
                "%s", _integer_output_guidance(exc.reason, exc.step_name, exc.background_max)
            )
            ready = False
        except BackgroundImageMissingError:
            logger.error(
                "The flat-field image of the flat-field correction (I/I0) step was not "
                "found. Select it again in the Image Processing window and save the "
                "pipeline again."
            )
            ready = False
        except (OSError, ValueError, ImageDecoderUnavailableError) as exc:
            logger.error(
                "Cannot read the flat-field image of the flat-field correction (I/I0) "
                "step (%s). Select a readable image in the Image Processing window and "
                "save the pipeline again.",
                _one_line_reason(exc),
            )
            ready = False

        try:
            resolve_fixed_uint16_plan(pipeline, require_codec=True)
        except FixedUint16CombinationError as exc:
            logger.error("%s", _fixed_uint16_guidance(exc))
            ready = False

    # Validate Optical density step backgrounds early even for AVI-only output.
    for step in pipeline.steps:
        if isinstance(step, OpticalDensityStep) and step.enabled:
            try:
                step.background_snapshot(force_reload=True)
            except BackgroundImageMissingError:
                logger.error(
                    "The background file/folder of the Optical density (OD) step was not "
                    "found. Pass --bg-path or select it in the Image Processing window."
                )
                ready = False
            except BackgroundRangeError as exc:
                logger.error(
                    "The background folder has fewer images than the configured range "
                    "(%d images, range %d..%d). Set --bg-start and --bg-end within the folder.",
                    exc.total, exc.start, exc.end,
                )
                ready = False
            except InvalidBackgroundPixelsError as exc:
                coords = ", ".join(f"({x},{y})" for x, y in exc.sample_coords) or "unknown"
                logger.error(
                    "The Optical density (OD) background contains %d non-positive or "
                    "non-finite pixels (e.g. %s). Supply a positive detector background.",
                    exc.invalid_count, coords,
                )
                ready = False
            except (OSError, ValueError, ImageDecoderUnavailableError, BackgroundSizeMismatchError) as exc:
                logger.error(
                    "Cannot read the background for the Optical density (OD) step (%s).",
                    _one_line_reason(exc),
                )
                ready = False
    if not ready:
        return 2
    # The execution API takes a frame rate even when no AVI is requested;
    # that value is unused for TIFF-only output.
    fps = args.fps if args.fps is not None else 1.0

    # Discover input sequences and their output paths.
    tasks: list[BatchTask]
    try:
        if args.input_root is not None:
            tasks = discover_three_level_tasks(
                args.input_root,
                group_dirs=args.group or (),
                series_filter=args.filter,
                output_tiff_dir=args.output_tiff_dir,
                include_tiff=include_tiff,
                include_avi=include_avi,
            )
        elif args.inputs:
            if args.output_dir is None:
                logger.error("--inputs mode requires --output-dir")
                return 2
            # The discovery function skips a missing path with only a warning,
            # which could leave a run with fewer sequences than requested.
            missing = [str(p) for p in args.inputs if not p.exists()]
            if missing:
                logger.error(
                    "Input not found: %s. Check the path or remove it from --inputs.",
                    "; ".join(missing),
                )
                return 2
            tasks = discover_from_paths(
                args.inputs,
                args.output_dir,
                include_tiff=include_tiff,
                include_avi=include_avi,
            )
            if include_tiff_folder:
                for t in tasks:
                    folder_out = (args.output_dir / f"{t.name}_processed").resolve()
                    inp_resolved = t.input_path.resolve()
                    if folder_out == inp_resolved or folder_out.parent == inp_resolved or inp_resolved.parent == folder_out:
                        raise ValueError(
                            f"Output TIFF folder overlaps input path: {folder_out}"
                        )
                    t.output_tiff_folder = folder_out
        else:
            logger.error("Either --three-level-root or --inputs is required.")
            return 2
    except ValueError as exc:
        # A root that is not a folder, two inputs that would share one output
        # name, or an output that overlaps an input; each message is one line.
        logger.error("Cannot build the task list: %s", _one_line_reason(exc))
        return 2

    for t in tasks:
        if args.ref_slice is not None:
            t.ref_slice = int(args.ref_slice)
        t.frame_start_1based = int(args.frame_start)
        t.frame_end_1based = int(args.frame_end)

    print(f"Discovered {len(tasks)} tasks:")
    for t in tasks:
        print(f"  - {t.name}")
        print(f"      input : {t.input_path}")
        if t.output_tiff:
            print(f"      tiff  : {t.output_tiff}")
        if t.output_tiff_folder:
            print(f"      dir   : {t.output_tiff_folder}")
        if t.output_avi:
            print(f"      avi   : {t.output_avi}")
        if t.frame_start_1based != 1 or t.frame_end_1based != 0:
            end_lbl = str(t.frame_end_1based) if t.frame_end_1based > 0 else "end"
            print(f"      frames: {t.frame_start_1based}..{end_lbl}")

    if args.dry_run:
        print("[dry-run] not executing.")
        return 0

    if not tasks:
        print("No image sequences were found; nothing was processed.")
        return 0

    # Opening the log inside the batch runner would end the command with a
    # traceback, so check it here. Append mode creates the file like the run.
    if args.log is not None:
        try:
            with open(args.log, "a", encoding="utf-8"):
                pass
        except OSError as exc:
            logger.error(
                "Cannot write the log file: %s (%s). Choose a file in an "
                "existing folder that you can write to.",
                args.log, exc.strerror or type(exc).__name__,
            )
            return 2

    def on_overall(cur: int, total: int) -> None:
        print(f"[{cur}/{total}] tasks reported")

    def on_task_done(r: BatchResult) -> None:
        print(
            f"  {r.task.name}: {r.status} "
            f"({r.elapsed_sec:.1f}s, {r.n_frames_written} frames)  {r.message}"
        )
        if r.value_scale is not None:
            print(
                f"    16-bit integers: stored value / {r.value_scale} = ratio to the "
                "flat-field image"
            )
            counts = {
                "background_invalid_pixels": r.background_invalid_pixels,
                "clipped_pixels": r.clipped_pixels,
            }
            if unrecoverable_pixels(counts, r.n_frames_written):
                parts = []
                if r.background_invalid_pixels:
                    parts.append(
                        f"{r.background_invalid_pixels} per frame where the flat-field "
                        "value is 0 or less or not finite"
                    )
                if r.clipped_pixels:
                    frame_word = "frame" if r.clipped_frames == 1 else "frames"
                    parts.append(
                        f"{r.clipped_pixels} clipped at 65535 in {r.clipped_frames} "
                        f"{frame_word}"
                    )
                print(
                    "    Pixels that cannot be restored to the original values: "
                    + "; ".join(parts)
                )
        if r.error_kind in _INTEGER_OUTPUT_REASONS_BY_KIND:
            # Settings-wide reasons stop before processing; this guards the rest.
            print(
                "    "
                + _integer_output_guidance(
                    _INTEGER_OUTPUT_REASONS_BY_KIND[r.error_kind],
                    next(
                        (s.name for s in pipeline.steps if s.enabled
                         and s.name not in ("i0_correction", "bc_adjust")),
                        "",
                    ),
                )
            )
        elif r.error_kind == ERROR_OUTPUT_PATH_TOO_LONG:
            print(
                "    The output path is too long for Windows with long-path support "
                "turned off, and export adds a temporary folder to it. "
                "Choose an output folder with a shorter path."
            )
        elif r.error_kind == ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE:
            print(
                "    The Display range area extends beyond the images of this series. "
                "Set its X, Y, width, and height to 0 for the whole image, or process "
                "only series with images of the same size."
            )
        elif r.error_kind == ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE:
            print(
                "    The Fixed pattern area extends beyond the images of this series. "
                "The area is fixed in pixels, so process only series with images of "
                "the same size."
            )
        elif r.error_kind == ERROR_REFERENCE_IMAGE_OUT_OF_RANGE:
            print(
                "    The reference image number of the Display range step is equal to or "
                "larger than the number of images in this series. Use 0 or a number that "
                "every series has, in the pipeline or with --ref-slice."
            )
        elif r.error_kind == ERROR_BACKGROUND_SIZE_MISMATCH:
            print(
                "    The I0 correction background image differs in size from the images "
                "of this series. Process only series with images of the same size as "
                "the background image."
            )
        elif r.error_kind == ERROR_BACKGROUND_IMAGE_MISSING:
            print(
                "    The I0 correction background image was not found. Select it again "
                "in the Image Processing window and save the pipeline again."
            )
        elif r.error_kind == ERROR_BACKGROUND_RANGE:
            print("    The background folder has fewer images than the configured range.")
        elif r.error_kind == ERROR_FRAME_RANGE:
            print("    The frame range is outside the number of frames in the series.")
        elif r.error_kind == ERROR_OUTPUT_CHANGED:
            print(
                "    Another process changed an output with the same name in the "
                "destination during the export. Check the destination and run again. "
                "The output from before the overwrite may remain with .recovered added "
                "to its name."
            )
        elif r.error_kind == ERROR_INVALID_BACKGROUND_PIXELS:
            print(
                "    The Optical density (OD) background contains zero, negative, or "
                "non-finite pixels. Supply a strictly positive detector background."
            )
        elif r.error_kind == ERROR_FIXED_UINT16_OUT_OF_RANGE:
            print(
                "    Fixed 16-bit OD encoding produced codes outside [0, 65535]. "
                "Adjust the optical-density background or encoding scale/offset."
            )
        elif r.error_kind == ERROR_FIXED_UINT16_NONFINITE:
            print(
                "    Fixed 16-bit OD encoding received non-finite (NaN/Inf) pixels. "
                "Inspect the input images and background range."
            )
        elif r.error_kind == ERROR_FIXED_UINT16_COMBINATION:
            print(
                "    Invalid step order or combination with Fixed 16-bit OD encoding; "
                "keep it as the final value-modifying step and turn off "
                '"Save as 16-bit integers" in the flat-field correction (I/I0) step.'
            )
        elif r.error_kind == ERROR_IMAGECODECS_UNAVAILABLE:
            print(
                "    Compressed TIFF output (or codec) requires the imagecodecs package, "
                "which could not be loaded in this environment."
            )

    # Run in parallel only when both the worker count and task count exceed one.
    n_workers = min(len(tasks), _resolve_max_workers(args.max_workers, len(tasks)))
    is_parallel = n_workers >= 2 and len(tasks) >= 2

    # A first Ctrl+C requests cancellation at a task/frame boundary so the
    # execution path can clean up partial outputs and close its log. A second
    # Ctrl+C interrupts immediately if the first request cannot finish.
    _stop = {"flag": False}

    def _on_sigint(signum, frame):  # noqa: ARG001 - signal handler signature
        if _stop["flag"]:
            raise KeyboardInterrupt
        _stop["flag"] = True
        print("\n[cancel] SIGINT received; stopping after current frame/task…")
        if is_parallel:
            print(
                "[cancel] Running sequences cannot be interrupted in parallel mode; "
                "waiting for them to finish…"
            )

    signal.signal(signal.SIGINT, _on_sigint)

    # Serial processing reports progress every total // 50 frames (at least one),
    # after two seconds without an update, and at the final frame.
    _frame_progress_state = {"last_print": 0.0}

    def on_frame(task: BatchTask, cur: int, total: int) -> None:
        step = max(1, total // 50)
        now = time.monotonic()
        is_last = cur >= total
        if (
            not is_last
            and cur % step != 0
            and (now - _frame_progress_state["last_print"]) < 2.0
        ):
            return
        _frame_progress_state["last_print"] = now
        print(f"    [{task.name}] frame {cur}/{total}")

    if is_parallel:
        print(f"[parallel] {n_workers} workers × {len(tasks)} tasks")
        results = run_batch_parallel(
            pipeline, tasks,
            max_workers=n_workers,
            overwrite=args.overwrite,
            fps=fps,
            cancel=lambda: _stop["flag"],
            log_path=args.log,
            on_overall_progress=on_overall,
            on_task_done=on_task_done,
        )
    else:
        results = run_batch(
            pipeline, tasks,
            overwrite=args.overwrite,
            fps=fps,
            cancel=lambda: _stop["flag"],
            log_path=args.log,
            on_overall_progress=on_overall,
            on_task_done=on_task_done,
            on_frame_progress=on_frame,
        )

    n_ok = sum(1 for r in results if r.status == "ok")
    n_skip = sum(1 for r in results if r.status == "skipped")
    n_fail = sum(1 for r in results if r.status == "failed")
    n_cancel = sum(1 for r in results if r.status == "cancelled")
    print(
        f"Done: ok={n_ok}, skipped={n_skip}, failed={n_fail}, cancelled={n_cancel}"
        f" / total={len(results)}"
    )
    # A cancelled parallel run returns only the results collected so far, so a
    # requested task can have no result at all.
    if n_cancel > 0 or (_stop["flag"] and len(results) < len(tasks)):
        message = (
            f"[cancel] Cancelled: {len(results)} of {len(tasks)} requested tasks "
            "have a result."
        )
        if is_parallel:
            # Only a parallel run can leave a task that finished without a result.
            message += (
                " Tasks already running in parallel mode may have "
                "finished without being counted; check the output folders."
            )
        print(message)
        return EXIT_CANCELLED
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
