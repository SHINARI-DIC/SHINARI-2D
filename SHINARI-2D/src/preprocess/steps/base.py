"""Preprocessing step interface, array conversion, and shared exceptions.

Each step subclasses ``Step`` and provides:

- ``name``: identifier written into pipeline JSON.
- ``apply(stack, ctx)``: process a float32 frame ``(H, W)`` or image sequence
  ``(T, H, W)`` and return the same shape and dtype.
- ``to_dict() / from_dict()``: serialize and restore parameters.

``ctx`` shares reference-frame data and measurements between steps.
The pipeline uses ``enabled`` to select which steps to apply.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

import numpy as np


class RoiOutsideImageError(ValueError):
    """A selected pixel region extends beyond the input image.

    ``step_name`` optionally identifies the step by its registry name.
    """

    def __init__(self, message: str, *, step_name: str = "") -> None:
        super().__init__(message)
        self.step_name = step_name


class ReferenceImageOutOfRangeError(ValueError):
    """The display-range reference index is at or beyond the image count.

    ``ref_slice`` is zero-based; ``n_frames`` is the number of images.
    The pipeline and ``BCAdjustStep`` use a plain ``ValueError`` for negative
    reference indices.
    """

    step_name = "bc_adjust"

    # Defaults keep the exception picklable (unpickling calls cls(message)).
    def __init__(self, message: str, *, ref_slice: int = -1, n_frames: int = 0) -> None:
        super().__init__(message)
        self.ref_slice = int(ref_slice)
        self.n_frames = int(n_frames)


class BackgroundSizeMismatchError(ValueError):
    """The background image and input frame have different shapes."""

    def __init__(self, message: str = "", *, step_name: str = "i0_correction") -> None:
        super().__init__(message)
        self.step_name = str(step_name or "i0_correction")


class BackgroundImageMissingError(FileNotFoundError):
    """The background path configured for correction does not exist.

    ``unspecified`` is true when no background path was configured at all,
    as opposed to a configured path that does not exist.
    """

    def __init__(
        self,
        message: str = "",
        *,
        step_name: str = "i0_correction",
        unspecified: bool = False,
    ) -> None:
        super().__init__(message)
        self.step_name = str(step_name or "i0_correction")
        self.unspecified = bool(unspecified)


class BackgroundRangeError(ValueError):
    """The configured background-folder slice does not fit the folder.

    ``total`` is the number of image files in the folder; ``start``, ``end``
    and ``step`` are the configured 1-based inclusive slice. Keyword defaults
    keep the exception picklable (unpickling calls ``cls(message)``).
    """

    def __init__(
        self,
        message: str = "",
        *,
        total: int = 0,
        start: int = 0,
        end: int = 0,
        step: int = 1,
        step_name: str = "optical_density",
    ) -> None:
        super().__init__(message)
        self.total = int(total)
        self.start = int(start)
        self.end = int(end)
        self.step = int(step)
        self.step_name = str(step_name or "optical_density")


class FrameRangeError(ValueError):
    """The 1-based export frame range does not fit the input sequence.

    ``start`` and ``end`` are the requested 1-based values (``end`` 0 means the
    last frame); ``total`` is the number of input frames. Keyword defaults keep
    the exception picklable.
    """

    def __init__(self, message: str = "", *, start: int = 0, end: int = 0, total: int = 0) -> None:
        super().__init__(message)
        self.start = int(start)
        self.end = int(end)
        self.total = int(total)


class InvalidBackgroundPixelsError(ValueError):
    """The averaged or single background image contains non-positive or non-finite pixels."""

    def __init__(
        self,
        message: str = "",
        *,
        invalid_count: int = 0,
        sample_coords: Tuple[Tuple[int, int], ...] = (),
        step_name: str = "optical_density",
    ) -> None:
        super().__init__(message)
        self.invalid_count = int(invalid_count)
        self.sample_coords = tuple((int(x), int(y)) for x, y in sample_coords)
        self.step_name = str(step_name or "optical_density")


class FixedUint16RangeError(ValueError):
    """Encoded signed OD residual values are non-finite or outside 0..65535."""

    step_name = "fixed_uint16_encoding"

    def __init__(
        self,
        message: str = "",
        *,
        reason: str = "out_of_range",
        q_min: float = 0.0,
        q_max: float = 0.0,
        frame_index: int = -1,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        self.frame_index = int(frame_index)


class FixedUint16CombinationError(ValueError):
    """Pipeline configuration conflicts with fixed 16-bit OD encoding output."""

    REASON_OTHER_STEP_AFTER = "other_step_after"
    REASON_CONFLICT_I0_UINT16 = "conflict_i0_uint16"
    REASON_MULTIPLE_FIXED = "multiple_fixed"
    REASON_IMAGECODECS_UNAVAILABLE = "imagecodecs_unavailable"
    step_name = "fixed_uint16_encoding"

    def __init__(
        self,
        message: str = "",
        *,
        reason: str = "",
        conflict_step_name: str = "",
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.conflict_step_name = str(conflict_step_name)


@dataclass
class Step(ABC):
    """Common base class for all steps."""

    name: str = ""
    enabled: bool = True

    def is_temporal_window_step(self) -> bool:
        """Return whether this step accesses a window of neighboring frames."""
        return False

    def temporal_reach(self, t: int, n_total: int) -> Tuple[int, int]:
        """Return half-open predecessor range ``[start, stop)`` needed for frame ``t``."""
        return (int(t), int(t) + 1)

    def max_window_width(self) -> int:
        """Maximum number of predecessor frames required for any output frame."""
        return 1

    def apply_temporal_window(
        self,
        frames_by_idx: Mapping[int, np.ndarray],
        t: int,
        n_total: int,
        ctx: Dict[str, Any],
    ) -> np.ndarray:
        """Evaluate output frame ``t`` from predecessor frames keyed by index."""
        raise NotImplementedError(f"{type(self).__name__} does not implement apply_temporal_window")

    @abstractmethod
    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        """Apply the step.

        Parameters
        ----------
        stack
            ``(T, H, W)`` or ``(H, W)`` ``np.float32`` array.
        ctx
            Shared reference data and measurements. Reference-frame indices
            are zero-based.

        Returns
        -------
        Result with the same shape and dtype as ``stack``.
        """

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert parameters to a JSON-compatible dict."""

    @classmethod
    @abstractmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Step":
        """Restore from the dict produced by ``to_dict()``."""


def ensure_float32(stack: np.ndarray) -> np.ndarray:
    """Return the input if it is float32; otherwise cast it to float32."""
    if stack.dtype == np.float32:
        return stack
    return stack.astype(np.float32, copy=False)
