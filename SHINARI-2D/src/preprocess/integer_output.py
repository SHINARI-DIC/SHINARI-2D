"""Store flat-field-corrected images as 16-bit integers instead of float32.

When the I0 correction step has ``save_uint16`` set, the TIFF writers store
``Q = rint(T * S)`` as uint16, where ``T = I / B`` is the float32 ratio that
the I0 correction step produces and ``S`` is a power of two chosen from the
background image alone. For an integer input ``I``, ``rint(Q * B / S)`` gives
``I`` back at every pixel except two kinds, which are counted:

- background pixels: ``B`` is not positive or not finite, or is so close to
  0 that the float32 ratio of the largest input value (65535) overflows. The
  I0 correction gives 0 or a negative ratio there (near 0, 0 for a large
  input and a ratio far above the limit for a small one); the writers store
  0 at all of these pixels.
- clipped pixels: other pixels whose ``Q`` exceeded 65535.

The pipeline output stays ``T``; only the writers convert it. The option
applies when the I0 correction is the only enabled step that changes values
(the display range measurement may also be enabled), the background maximum
is positive and at most 16,220, and every input frame is a single-channel
uint8 or uint16 image. Otherwise :class:`IntegerOutputUnavailableError` is
raised before the outputs are written; the frame-type condition is checked
again for every frame that is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from src.preprocess.steps.bc_adjust import BCAdjustStep
from src.preprocess.steps.i0_correction import I0CorrectionStep

OUTPUT_DTYPE_FLOAT32 = "float32"
OUTPUT_DTYPE_UINT16 = "uint16"

#: The background maximum may not exceed 0.99 * 2**14, rounded down.
MAX_BACKGROUND = 16220.0
MAX_SCALE_EXPONENT = 14
# Keeps B / S <= 0.99, so float32 division errors cannot move rint(Q * B / S).
_SCALE_MARGIN = 0.99
UINT16_MAX = 65535


class IntegerOutputUnavailableError(ValueError):
    """The 16-bit integer output cannot be used with these settings or input.

    ``reason`` is one of the ``REASON_*`` codes. ``step_name`` names the
    registry name of an enabled step that cannot be combined with the option,
    ``background_max`` is the background maximum for the background reasons,
    and ``frame_index`` is the zero-based input frame for the input-type reason.
    """

    REASON_OTHER_STEP = "other_step"
    REASON_MULTIPLE_I0 = "multiple_i0"
    REASON_INPUT_TYPE = "input_type"
    REASON_BACKGROUND_TOO_LARGE = "background_too_large"
    REASON_BACKGROUND_NO_POSITIVE = "background_no_positive"
    REASONS = (
        REASON_OTHER_STEP,
        REASON_MULTIPLE_I0,
        REASON_INPUT_TYPE,
        REASON_BACKGROUND_TOO_LARGE,
        REASON_BACKGROUND_NO_POSITIVE,
    )

    # Keyword defaults keep the exception picklable: unpickling calls
    # cls(message) and then restores the attributes from __dict__.
    def __init__(
        self,
        message: str = "",
        *,
        reason: str = "",
        step_name: str = "",
        background_max: Optional[float] = None,
        frame_index: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.step_name = str(step_name)
        self.background_max = None if background_max is None else float(background_max)
        self.frame_index = None if frame_index is None else int(frame_index)


@dataclass(frozen=True, eq=False)
class IntegerOutputPlan:
    """How the writers convert ratios to 16-bit integers.

    ``scale`` is S, a power of two of at least 1. ``invalid_mask`` is True at
    the background pixels (see the module description) and is read-only;
    ``background_invalid_pixels`` counts them in one frame.
    ``background_sha256`` is the SHA-256 of the background file bytes that
    the I0 correction step divides by, and ``background_path`` the path that
    it reads.
    """

    scale: int
    background_max: float
    invalid_mask: np.ndarray
    background_invalid_pixels: int
    background_sha256: str
    background_path: str = ""


def integer_output_requested(pipeline: Any) -> bool:
    """Whether an enabled I0 correction step has ``save_uint16`` set."""
    return any(
        isinstance(step, I0CorrectionStep) and step.enabled and step.save_uint16 is True
        for step in pipeline.steps
    )


def pipeline_output_dtype(pipeline: Any) -> str:
    """Return the TIFF pixel type that the pipeline requests: "uint16" or "float32".

    This reports the request. Whether it can be met is decided by
    :func:`resolve_integer_output` when the TIFF writers are created.
    """
    return OUTPUT_DTYPE_UINT16 if integer_output_requested(pipeline) else OUTPUT_DTYPE_FLOAT32


def pipeline_dict_output_dtype(data: Any) -> str:
    """:func:`pipeline_output_dtype` for parsed pipeline JSON, without building the steps.

    Follows ``ProcessingPipeline.from_dict``: a step is enabled unless its
    ``enabled`` is false, and only a JSON true sets ``save_uint16``.
    Unlike :func:`pipeline_output_dtype`, an enabled ``fixed_uint16_encoding``
    step also gives "uint16".
    """
    steps = data.get("steps") if isinstance(data, dict) else None
    if isinstance(steps, list):
        for entry in steps:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            params = entry.get("params", {})
            if (
                isinstance(params, dict)
                and entry.get("name") == I0CorrectionStep.name
                and params.get("save_uint16") is True
            ):
                return OUTPUT_DTYPE_UINT16
            if entry.get("name") == "fixed_uint16_encoding":
                return OUTPUT_DTYPE_UINT16
    return OUTPUT_DTYPE_FLOAT32


def scale_for_background(background_max: float) -> int:
    """Return S = 2**k for the smallest k >= 0 with background_max <= 0.99 * 2**k.

    This equals k = max(0, ceil(log2(background_max / 0.99))). A maximum that
    is not positive or exceeds :data:`MAX_BACKGROUND` raises
    :class:`IntegerOutputUnavailableError`.
    """
    value = float(background_max)
    if not (value > 0.0) or not math.isfinite(value):
        raise IntegerOutputUnavailableError(
            "the background image has no positive finite value",
            reason=IntegerOutputUnavailableError.REASON_BACKGROUND_NO_POSITIVE,
        )
    if value > MAX_BACKGROUND:
        raise IntegerOutputUnavailableError(
            f"the background maximum {value:g} exceeds {MAX_BACKGROUND:g}",
            reason=IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE,
            background_max=value,
        )
    exponent = 0
    while value > _SCALE_MARGIN * float(1 << exponent):
        exponent += 1
    if exponent > MAX_SCALE_EXPONENT:  # pragma: no cover - excluded by MAX_BACKGROUND
        raise IntegerOutputUnavailableError(
            f"the background maximum {value:g} needs scale 2**{exponent}",
            reason=IntegerOutputUnavailableError.REASON_BACKGROUND_TOO_LARGE,
            background_max=value,
        )
    return 1 << exponent


def background_invalid_mask(background: np.ndarray) -> np.ndarray:
    """Return True where the I0 correction cannot give a restorable ratio.

    These are the background values that are not positive or not finite, and
    positive values so close to 0 (below about 2e-34) that 65535 divided by
    them overflows float32: there the I0 correction gives 0 for a large input.
    """
    values = np.asarray(background, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        restorable = (
            np.isfinite(values)
            & (values > 0)
            & np.isfinite(np.float32(UINT16_MAX) / values)
        )
    return ~restorable


def _plan_from_background(step: I0CorrectionStep) -> IntegerOutputPlan:
    # A missing background raises BackgroundImageMissingError here. The
    # snapshot reads the file again, so the digest and the array that the
    # I0 correction divides by come from the same bytes.
    background, digest = step.background_snapshot()
    background_max = float(np.max(background, where=np.isfinite(background), initial=-np.inf))
    scale = scale_for_background(background_max)
    invalid = background_invalid_mask(background)
    invalid.flags.writeable = False
    return IntegerOutputPlan(
        scale=int(scale),
        background_max=background_max,
        invalid_mask=invalid,
        background_invalid_pixels=int(np.count_nonzero(invalid)),
        background_sha256=digest,
        background_path=str(step.bg_path),
    )


def check_step_combination(pipeline: Any) -> I0CorrectionStep:
    """Return the one enabled I0 correction step, or raise for the enabled steps.

    Only the I0 correction and the display range measurement may be enabled,
    and exactly one I0 correction step. This reads no file and does not look
    at ``save_uint16``, so the settings panel also uses it while the option
    is off.
    """
    enabled = [step for step in pipeline.steps if step.enabled]
    for step in enabled:
        if not isinstance(step, (I0CorrectionStep, BCAdjustStep)):
            raise IntegerOutputUnavailableError(
                f"16-bit integer output cannot be combined with the enabled step {step.name!r}",
                reason=IntegerOutputUnavailableError.REASON_OTHER_STEP,
                step_name=step.name,
            )
    i0_steps = [step for step in enabled if isinstance(step, I0CorrectionStep)]
    if len(i0_steps) != 1:
        raise IntegerOutputUnavailableError(
            f"16-bit integer output needs exactly one enabled I0 correction step, not {len(i0_steps)}",
            reason=IntegerOutputUnavailableError.REASON_MULTIPLE_I0,
        )
    return i0_steps[0]


def check_static_conditions(pipeline: Any) -> Optional[IntegerOutputPlan]:
    """Check the conditions that do not depend on the input series.

    Return None when no enabled I0 correction step requests the option, and
    otherwise the plan. Raise :class:`IntegerOutputUnavailableError` when
    another enabled step changes values, when more than one I0 correction
    step is enabled, or when the background maximum is not positive or
    exceeds :data:`MAX_BACKGROUND`. A missing background image raises
    ``BackgroundImageMissingError``. The batch start check and the CLI call
    this before any series is processed.
    """
    if not integer_output_requested(pipeline):
        return None
    return _plan_from_background(check_step_combination(pipeline))


def check_input_format(dtype: Any, n_channels: int, *, frame_index: Optional[int] = None) -> None:
    """Raise unless one input frame is a single-channel uint8 or uint16 image."""
    kind = np.dtype(dtype)
    if int(n_channels) == 1 and kind.kind == "u" and kind.itemsize in (1, 2):
        return
    where = "" if frame_index is None else f" at frame {int(frame_index)}"
    raise IntegerOutputUnavailableError(
        "16-bit integer output needs single-channel uint8 or uint16 input; "
        f"found {kind.name} with {int(n_channels)} channel(s){where}",
        reason=IntegerOutputUnavailableError.REASON_INPUT_TYPE,
        frame_index=frame_index,
    )


def resolve_integer_output(
    pipeline: Any, input_dtype: Any, n_channels: int,
) -> Optional[IntegerOutputPlan]:
    """Return the plan for TIFF writers, or None to write float32.

    None means that no enabled I0 correction step requests the option. Call
    this only when TIFF writers are created; an AVI-only export ignores the
    option. ``input_dtype`` and ``n_channels`` describe the first input frame;
    wrap the frames with :func:`integer_input_frames` to check every frame.
    """
    plan = check_static_conditions(pipeline)
    if plan is None:
        return None
    check_input_format(input_dtype, n_channels, frame_index=0)
    return plan


def plan_for_stack(pipeline: Any, stack: Any) -> Optional[IntegerOutputPlan]:
    """:func:`resolve_integer_output` for an ``ImageStack``, using its first frame."""
    if not integer_output_requested(pipeline):
        return None
    dtype, channels = stack.frame_format(0)
    return resolve_integer_output(pipeline, dtype, channels)


class _IntegerInputFrames:
    """Frame source that checks each frame's stored type when it is read."""

    def __init__(self, stack: Any) -> None:
        self._stack = stack

    @property
    def n_frames(self) -> int:
        return int(self._stack.n_frames)

    def get_frame(self, idx: int) -> np.ndarray:
        frame = self._stack.get_frame(idx)
        dtype, channels = self._stack.frame_format(idx)
        check_input_format(dtype, channels, frame_index=idx)
        return frame

    def __getattr__(self, name: str) -> Any:
        stack = self.__dict__.get("_stack")
        if stack is None:
            raise AttributeError(name)
        return getattr(stack, name)


def integer_input_frames(stack: Any, plan: Optional[IntegerOutputPlan]) -> Any:
    """Return ``stack``, or a wrapper that checks every frame's type when a plan is set.

    Pass the result to the pipeline's streaming and measurement methods. A
    frame of another type raises :class:`IntegerOutputUnavailableError` when
    it is read, before it reaches the writers.
    """
    return stack if plan is None else _IntegerInputFrames(stack)


def encode_uint16(frame: np.ndarray, plan: IntegerOutputPlan) -> Tuple[np.ndarray, int]:
    """Return ``(rint(frame * scale) as uint16, clipped pixel count)``.

    Values are limited to 0..65535; negative ratios become 0. Background
    pixels are stored as 0 and counted once per frame in the plan; the other
    pixels above 65535 are counted here.
    """
    values = np.asarray(frame)
    if values.ndim != 2:
        raise ValueError(f"encode_uint16 expects a 2D frame; got shape {values.shape}")
    if values.shape != plan.invalid_mask.shape:
        raise ValueError(
            f"frame shape {values.shape} does not match the background shape "
            f"{plan.invalid_mask.shape}"
        )
    # Multiplying float32 by a power of two is exact (barring overflow, which
    # gives +inf and is clipped below).
    with np.errstate(over="ignore"):
        scaled = np.multiply(values, np.float32(plan.scale), dtype=np.float32)
    np.rint(scaled, out=scaled)
    over = scaled > float(UINT16_MAX)
    if plan.background_invalid_pixels:
        over &= ~plan.invalid_mask
        # They end at 0 anyway, except where a value near 0 gave a large finite ratio.
        scaled[plan.invalid_mask] = 0.0
    clipped = int(np.count_nonzero(over))
    # fmax also turns NaN into 0; minimum limits +inf to 65535.
    np.fmax(scaled, 0.0, out=scaled)
    np.minimum(scaled, float(UINT16_MAX), out=scaled)
    return scaled.astype(np.uint16), clipped


def integer_output_record(plan: IntegerOutputPlan, writer: Any) -> Dict[str, Any]:
    """Return the numbers that describe a finished 16-bit integer output.

    The keys are the manifest fields of the analysis cache: ``output_dtype``,
    ``value_scale``, ``background_max``, ``background_invalid_pixels`` (per
    frame), ``clipped_pixels`` and ``clipped_frames``. ``writer`` is a TIFF
    writer after its last frame.
    """
    return {
        "output_dtype": OUTPUT_DTYPE_UINT16,
        "value_scale": int(plan.scale),
        "background_max": float(plan.background_max),
        "background_invalid_pixels": int(plan.background_invalid_pixels),
        "clipped_pixels": int(writer.clipped_pixels),
        "clipped_frames": int(writer.clipped_frames),
    }


def unrecoverable_pixels(record: Mapping[str, Any], n_frames: int) -> int:
    """Total pixels that cannot be restored: background pixels in every frame plus clipped pixels."""
    return (
        int(record.get("background_invalid_pixels", 0)) * int(n_frames)
        + int(record.get("clipped_pixels", 0))
    )
