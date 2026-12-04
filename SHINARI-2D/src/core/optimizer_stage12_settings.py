"""Panel values read by the ordinary subset comparison (stages 1 and 2).

The optimizer panel passes only these four values to the comparison worker.
Every other comparison setting is fixed by :class:`Stage12Config`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubsetComparisonSettings:
    """Candidate subset widths in pixels and the comparison frame limit.

    Even widths are rounded up to the next odd width by the comparison.
    ``uniform_n_frames=0`` uses the default limit of 64 frames.
    """

    subset_min: int = 9
    subset_max: int = 49
    subset_step: int = 2
    uniform_n_frames: int = 64
