"""The optimizer's subset range fields hold odd sizes only.

An even minimum equal to an even maximum (20 to 20) left no odd candidate, and
the comparison stopped late with a generic message. A typed even size now
moves to the next odd size, as in the analysis subset field.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from src.core.optimizer_stage12 import Stage12Config


def _type(spin, text: str) -> int:
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    spin.interpretText()
    return spin.value()


def test_even_minimum_and_maximum_still_leave_a_candidate(main_window):
    w = main_window
    assert _type(w._popt_subset_min, "20") == 21
    assert _type(w._popt_subset_max, "20") == 21
    config = w._build_practical_opt_config()
    assert config.subset_max >= config.subset_min
    # The comparison builds its candidates from these values.
    stage12 = Stage12Config(subset_min=config.subset_min,
                            subset_max=config.subset_max,
                            subset_step=config.subset_step)
    assert stage12.subset_sizes() == (21,)


def test_arrows_keep_the_range_fields_odd(main_window):
    w = main_window
    for spin in (w._popt_subset_min, w._popt_subset_max):
        start = spin.value()
        assert start % 2 == 1
        spin.stepBy(1)
        assert spin.value() % 2 == 1 and spin.value() > start
        spin.setValue(40)
        assert spin.value() == 41
