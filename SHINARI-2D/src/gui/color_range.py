"""Color ranges worked out from the results, one per field.

The window colors each field with these until the user types a range of
their own. They are plain functions so that a test needs no window.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# Displacements and strains are centered on zero; these two have their own scale.
NON_NEGATIVE_FIELDS = frozenset({"gamma_eq"})
# The whole of principal_angle_deg, in degrees.
THETA_P_RANGE: Tuple[float, float] = (-90.0, 90.0)

# Values read on the GUI thread for one field. A large frame already gives
# plenty of values, and each frame costs a read or a calculation, so large
# frames use fewer of them; every run still covers the whole series.
MAX_FRAMES = 32
MIN_FRAMES = 8
MAX_VALUES = 2_000_000
# A frame whose median correlation is below this has lost the specimen, and its
# meaningless values would set the whole range. This is the default correlation
# threshold of the window. A frame that still tracks always counts, however far
# it deforms: a peak in the middle of a run is what the range has to show.
_LOST_TRACK_CORRELATION = 0.5
# With no correlation to tell lost frames, one sampled frame in this many is left
# out, starting from the widest. A longer peak must stay, so this is a small share.
_FRAMES_PER_IGNORED_FRAME = 32
# The percentiles below leave out this share of a frame's values on purpose.
_EXPECTED_OUTSIDE_SHARE = 0.01

_NICE_STEPS = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
# A float32 value just above a nice one is that value, not the next step.
_NICE_TOLERANCE = 1e-6
# The range fields show five decimals, so a smaller range would read as zero.
_SMALLEST_HALF_WIDTH = 1e-5


def nice_upper_limit(value: float) -> float:
    """Round a positive value up to 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 or 10 x 10^n."""
    exponent = math.floor(math.log10(value))
    for step in _NICE_STEPS:
        limit = float(f"{step}e{exponent}")
        if limit >= value * (1.0 - _NICE_TOLERANCE):
            return limit
    return float(f"10e{exponent}")


def _frame_extent(key: str, values) -> Optional[float]:
    """Return how far one frame's values reach; None when none are finite.

    This is the 1st percentile for the correlation and the 99th percentile of
    the magnitudes for any other field, so a few wild points do not count.
    """
    values = np.asarray(values).ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    if key == "correlation":
        return float(np.percentile(finite, 1.0))
    magnitudes = np.abs(finite)
    extent = float(np.percentile(magnitudes, 99.0))
    return extent if extent > 0.0 else float(magnitudes.max())


def _range_for_extent(key: str, extent: float) -> Tuple[float, float]:
    """Return the ``(low, high)`` to show for an extent, with round ends."""
    if key == "correlation":
        # Whatever the values, the two ends never meet.
        return min(math.floor(extent * 100.0) / 100.0, 0.99), 1.0
    half_width = _SMALLEST_HALF_WIDTH
    if math.isfinite(extent) and extent > 0.0:
        half_width = max(nice_upper_limit(extent), _SMALLEST_HALF_WIDTH)
    if key in NON_NEGATIVE_FIELDS:
        return 0.0, half_width
    return -half_width, half_width


def field_color_range(key: str, values) -> Optional[Tuple[float, float]]:
    """Return ``(low, high)`` for the values of one frame; None when none are finite."""
    if key == "theta_p":
        return THETA_P_RANGE
    extent = _frame_extent(key, values)
    return None if extent is None else _range_for_extent(key, extent)


def sample_positions(count: int, frame_size: int) -> List[int]:
    """Return evenly spaced result positions, the first and the last included."""
    if count <= 0:
        return []
    frames = min(count, MAX_FRAMES, max(MIN_FRAMES, MAX_VALUES // max(1, frame_size)))
    return sorted({int(position) for position in np.linspace(0, count - 1, frames).round()})


def _thin(values: np.ndarray, limit: int) -> np.ndarray:
    """Keep at most ``limit`` values spread over the frame.

    Rows are skipped along with columns, so a frame mapped from its file reads
    only the pages of the rows that are kept.
    """
    if values.size <= limit:
        return values
    stride = int(math.ceil(math.sqrt(values.size / limit)))
    thinned = values[::stride, ::stride] if values.ndim == 2 else values
    return thinned.ravel()[::max(1, int(math.ceil(thinned.size / limit)))]


def _frame_is_tracked(correlation, limit: int) -> bool:
    """Return whether the middle of a frame's correlation values shows it still tracks."""
    if correlation is None:
        return False
    values = _thin(np.asarray(correlation), limit).ravel()
    finite = values[np.isfinite(values)]
    return finite.size > 0 and float(np.median(finite)) >= _LOST_TRACK_CORRELATION


def exceeds_data_range(limits: Tuple[float, float], finite_values) -> bool:
    """Return whether a frame leaves a range from the results by more than expected.

    Such a range gives up about 1% of a frame's values, so a frame past that is
    one the range does not cover: a short peak between the sampled frames, or a
    frame that lost the specimen.
    """
    low, high = limits
    outside = np.count_nonzero((finite_values < low) | (finite_values > high))
    return bool(outside > _EXPECTED_OUTSIDE_SHARE * np.size(finite_values))


def series_color_range(
    key: str, results: Sequence, read: Callable[[object, str], object],
) -> Optional[Tuple[float, float]]:
    """Return one field's range over a result series; None without finite values.

    ``read(result, key)`` supplies a frame's values. It may calculate them, so
    each sampled frame reads the field once and its correlation once, and
    theta_p reads nothing.
    """
    if key == "theta_p":
        return THETA_P_RANGE
    if not results:
        return None
    positions = sample_positions(len(results), int(np.size(results[0].exx)))
    limit = MAX_VALUES // len(positions)
    extents = []
    tracked = []
    for position in positions:
        result = results[position]
        values = read(result, key)
        if values is not None:
            extent = _frame_extent(key, _thin(np.asarray(values), limit))
            if extent is not None:
                extents.append(extent)
                if _frame_is_tracked(read(result, "correlation"), limit):
                    tracked.append(extent)
    if not extents:
        return None
    kept = tracked or extents
    # The widest frames come first: the lowest correlation, else the largest extent.
    kept.sort(reverse=key != "correlation")
    ignored = 0 if tracked else len(kept) // _FRAMES_PER_IGNORED_FRAME
    return _range_for_extent(key, kept[ignored])
