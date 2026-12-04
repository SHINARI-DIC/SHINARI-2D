"""Check numerical optimizer progress across phase updates, completion, and reset."""

from __future__ import annotations

from src.gui.optimizer_progress import (
    MonotonicProgress,
    PROGRESS_MAXIMUM,
)


def test_sequential_phase_reset_cannot_move_overall_progress_backwards():
    progress = MonotonicProgress()

    displayed = [
        progress.segment(0, 10, start=0, end=3_000),
        progress.segment(4, 10, start=0, end=3_000),
        progress.segment(10, 10, start=0, end=3_000),
        # The next internal phase has its own denominator and starts from zero.
        progress.segment(0, 200, start=3_000, end=9_900),
        progress.segment(1, 200, start=3_000, end=9_900),
        progress.segment(200, 200, start=3_000, end=9_900),
    ]

    assert displayed == sorted(displayed)
    assert all(0 <= value < PROGRESS_MAXIMUM for value in displayed)
    # A permanently frozen bar is also sorted: verify actual phase progress.
    assert displayed[0] == 0
    assert displayed[1] == 1_200
    assert displayed[2] == displayed[3] == 3_000
    assert displayed[4] > displayed[3]
    assert displayed[-1] == 9_900
    assert progress.advance(2_000) == displayed[-1]


def test_only_explicit_completion_reaches_100_percent_and_reset_starts_new_run():
    progress = MonotonicProgress()

    assert progress.advance(PROGRESS_MAXIMUM * 2) < PROGRESS_MAXIMUM
    assert progress.complete() == PROGRESS_MAXIMUM

    assert progress.reset() == 0
    assert progress.value == 0
    assert progress.segment(
        0, 50, start=0, end=9_900,
    ) < PROGRESS_MAXIMUM
