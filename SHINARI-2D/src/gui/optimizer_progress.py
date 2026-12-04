"""GUI-independent scaling for optimizer progress bars."""

from __future__ import annotations

from dataclasses import dataclass


PROGRESS_MAXIMUM = 10_000
PROGRESS_RUNNING_CEILING = 9_900


@dataclass
class MonotonicProgress:
    """Keep progress nondecreasing between reset() and complete().

    The default bar range is 0-10,000, with a running limit of 9,900.
    """

    maximum: int = PROGRESS_MAXIMUM
    running_ceiling: int = PROGRESS_RUNNING_CEILING
    value: int = 0

    def reset(self) -> int:
        self.value = 0
        return self.value

    def advance(self, candidate: int) -> int:
        upper = min(int(self.maximum) - 1, int(self.running_ceiling))
        bounded = min(upper, max(0, int(candidate)))
        self.value = max(int(self.value), bounded)
        return self.value

    def segment(
        self,
        current: int,
        total: int,
        *,
        start: int,
        end: int,
    ) -> int:
        """Map current/total to the [start, end] interval in bar units.

        For a nonpositive total, use start before monotonic clamping.
        """

        total = int(total)
        if total <= 0:
            return self.advance(start)
        fraction = min(1.0, max(0.0, float(current) / float(total)))
        candidate = int(round(int(start) + (int(end) - int(start)) * fraction))
        return self.advance(candidate)

    def complete(self) -> int:
        self.value = int(self.maximum)
        return self.value
