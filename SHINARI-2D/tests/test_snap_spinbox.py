"""Check that the snapping integer fields hold only accepted values.

Typed values go through the real line edit (select all, type, Return, then
``interpretText``), as a user commits them; no internal state is written.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QSpinBox

from src.gui.widgets import RangeEndSpinBox, SnapSpinBox, normalized_range_end


UP = QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
DOWN = QAbstractSpinBox.StepEnabledFlag.StepDownEnabled


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _type(spin, text):
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key_Return)
    spin.interpretText()
    return spin.value()


def _wheel(spin, delta_y):
    position = QPointF(5.0, 5.0)
    event = QWheelEvent(
        position, QPointF(spin.mapToGlobal(position.toPoint())), QPoint(0, 0),
        QPoint(0, delta_y), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase,
        False,
    )
    spin.wheelEvent(event)


def _flags(spin):
    flags = spin.stepEnabled()
    return bool(flags & UP), bool(flags & DOWN)


def _odd_spin(minimum=9, maximum=201, value=21):
    spin = SnapSpinBox(1)
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    return spin


# ------------------------------------------------------------------
# SnapSpinBox
# ------------------------------------------------------------------

def test_parity_sets_the_arrow_step_and_rejects_other_values(qapp) -> None:
    assert SnapSpinBox(1).singleStep() == 2
    assert SnapSpinBox(0).singleStep() == 2
    assert SnapSpinBox().singleStep() == 1
    with pytest.raises(ValueError):
        SnapSpinBox(2)


def test_typed_even_value_becomes_the_next_odd_value(qapp) -> None:
    spin = _odd_spin()
    assert _type(spin, "20") == 21
    assert _type(spin, "34") == 35
    assert _type(spin, "35") == 35
    spin.close()


def test_typed_odd_value_becomes_the_next_even_value(qapp) -> None:
    spin = SnapSpinBox(0)
    spin.setRange(2, 100)
    spin.setValue(4)
    assert _type(spin, "3") == 4
    assert _type(spin, "7") == 8
    assert _type(spin, "6") == 6
    spin.close()


def test_set_value_snaps_with_and_without_parity(qapp) -> None:
    odd = _odd_spin()
    odd.setValue(20)
    assert odd.value() == 21
    even = SnapSpinBox(0)
    even.setRange(2, 100)
    even.setValue(5)
    assert even.value() == 6
    free = SnapSpinBox()
    free.setRange(1, 200)
    free.setValue(6)
    assert free.value() == 6
    for spin in (odd, even, free):
        spin.close()


@pytest.mark.parametrize("steps", [1, -1, 10, -10, 3])
def test_steps_keep_the_parity(qapp, steps) -> None:
    odd = _odd_spin(value=101)
    odd.stepBy(steps)
    assert odd.value() == 101 + 2 * steps
    even = SnapSpinBox(0)
    even.setRange(2, 100)
    even.setValue(50)
    even.stepBy(steps)
    assert even.value() == 50 + 2 * steps
    odd.close()
    even.close()


def test_arrow_page_and_wheel_keys_step_through_the_override(qapp) -> None:
    spin = _odd_spin(value=21)
    QTest.keyClick(spin, Qt.Key_Up)
    assert spin.value() == 23
    QTest.keyClick(spin, Qt.Key_PageUp)
    assert spin.value() == 43
    QTest.keyClick(spin, Qt.Key_Down)
    assert spin.value() == 41
    _wheel(spin, 120)
    assert spin.value() == 43
    _wheel(spin, -120)
    assert spin.value() == 41

    spin.set_floor(41)
    QTest.keyClick(spin, Qt.Key_Down)
    QTest.keyClick(spin, Qt.Key_PageDown)
    _wheel(spin, -120)
    assert spin.value() == 41
    spin.close()


def test_maximum_is_kept_and_the_parity_kept_at_the_top(qapp) -> None:
    spin = _odd_spin(value=199)
    spin.setValue(250)
    assert spin.value() == 201
    spin.setValue(200)
    assert spin.value() == 201
    assert _flags(spin) == (False, True)
    spin.stepBy(1)
    spin.stepBy(10)
    assert spin.value() == 201
    assert _type(spin, "200") == 201

    even = SnapSpinBox(0)
    even.setRange(2, 100)
    even.setValue(99)
    assert even.value() == 100
    even.setValue(101)
    assert even.value() == 100
    spin.close()
    even.close()


def test_minimum_is_kept_and_the_parity_kept_at_the_bottom(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setValue(0)
    assert spin.value() == 9
    assert _flags(spin) == (True, False)
    spin.stepBy(-1)
    assert spin.value() == 9
    spin.close()


def test_set_floor_raises_the_value_and_reports_the_move(qapp) -> None:
    spin = _odd_spin(minimum=3, maximum=401, value=33)
    moved = []
    spin.valueChanged.connect(moved.append)

    assert spin.set_floor(23) is False
    assert spin.value() == 33
    assert spin.floor() == 23
    assert spin.set_floor(43) is True
    assert spin.value() == 43
    assert moved == [43]
    # Lowering the floor does not lower the value.
    assert spin.set_floor(23) is False
    assert spin.value() == 43
    assert spin.set_floor(None) is False
    assert spin.floor() is None
    spin.close()


def test_typed_value_below_the_floor_becomes_the_floor(qapp) -> None:
    spin = _odd_spin(minimum=3, maximum=401, value=33)
    spin.set_floor(23)
    assert _type(spin, "15") == 23
    assert _type(spin, "34") == 35

    free = SnapSpinBox()
    free.setRange(1, 200)
    free.setKeyboardTracking(False)
    free.setValue(12)
    free.set_floor(9)
    assert _type(free, "6") == 9
    spin.close()
    free.close()


def test_reapplied_floor_keeps_the_text_being_typed(qapp) -> None:
    # A related field re-applies the floor on every change. With keyboard
    # tracking, "3" is first read as the floor 23; re-applying it must not
    # rewrite the text, or the next key lands inside "23".
    spin = _odd_spin(minimum=3, maximum=401, value=33)
    spin.set_floor(23)
    spin.valueChanged.connect(lambda _value: spin.set_floor(23))
    assert _type(spin, "34") == 35
    assert _type(spin, "101") == 101
    spin.close()


def test_typed_value_below_the_minimum_returns_to_the_previous_value(qapp) -> None:
    spin = _odd_spin(value=21)
    assert _type(spin, "5") == 21
    spin.close()


def test_down_arrow_is_disabled_at_the_floor(qapp) -> None:
    spin = _odd_spin(minimum=3, maximum=401, value=33)
    spin.set_floor(33)
    assert _flags(spin) == (True, False)
    spin.stepBy(-1)
    spin.stepBy(-10)
    assert spin.value() == 33
    spin.setValue(35)
    assert _flags(spin) == (True, True)
    spin.close()


def test_read_only_field_offers_no_steps(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setReadOnly(True)
    assert _flags(spin) == (False, False)
    spin.close()


def test_committed_value_signals_once_with_the_final_value(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setKeyboardTracking(False)
    emitted = []
    spin.valueChanged.connect(emitted.append)
    assert _type(spin, "34") == 35
    assert emitted == [35]

    tracking = _odd_spin(value=21)
    seen = []
    tracking.valueChanged.connect(seen.append)
    assert _type(tracking, "40") == 41
    # With keyboard tracking, every signalled value is already accepted.
    assert seen and all(value % 2 == 1 for value in seen)
    assert seen[-1] == 41
    spin.close()
    tracking.close()


def test_display_shows_the_snapped_value_after_commit(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setSuffix(" px")
    _type(spin, "20")
    assert spin.text() == "21 px"
    assert spin.lineEdit().text() == "21 px"
    spin.close()


def test_set_value_signals_once_with_the_snapped_value(qapp) -> None:
    spin = _odd_spin(value=21)
    emitted = []
    spin.valueChanged.connect(emitted.append)
    spin.setValue(30)
    spin.setValue(31)
    assert emitted == [31]
    spin.close()


# ------------------------------------------------------------------
# RangeEndSpinBox
# ------------------------------------------------------------------

def _range_pair(start=10, end=-1, maximum=100):
    start_spin = QSpinBox()
    start_spin.setRange(0, maximum)
    start_spin.setValue(start)
    end_spin = RangeEndSpinBox(start_spin)
    end_spin.setRange(-1, maximum)
    end_spin.setSpecialValueText("end")
    end_spin.setValue(end)
    return start_spin, end_spin


@pytest.mark.parametrize(
    ("start", "end", "maximum", "expected"),
    [
        (10, -1, 100, -1),
        (10, -7, 100, -1),
        (10, 20, 100, 20),
        (10, 11, 100, 11),
        (10, 10, 100, 11),
        (10, 5, 100, 11),
        (10, 0, 100, 11),
        (0, 0, 100, 1),
        (100, 50, 100, -1),
        (99, 99, 100, 100),
        (100, 150, 100, -1),
        (10, 150, 100, 100),
    ],
)
def test_normalized_range_end(start, end, maximum, expected) -> None:
    assert normalized_range_end(start, end, maximum) == expected
    # Applying the rule twice changes nothing.
    assert normalized_range_end(start, expected, maximum) == expected


def test_end_at_or_before_the_start_becomes_start_plus_one(qapp) -> None:
    start, end = _range_pair(start=10, end=20)
    end.setValue(5)
    assert end.value() == 11
    end.setValue(10)
    assert end.value() == 11
    assert _type(end, "3") == 11
    assert _type(end, "30") == 30
    start.close()
    end.close()


def test_end_keeps_to_the_last_frame(qapp) -> None:
    start, end = _range_pair(start=10, end=-1)
    assert end.value() == -1
    assert end.text() == "end"
    assert _type(end, "-1") == -1
    start.setValue(50)
    assert end.follow_start() is False
    assert end.value() == -1
    start.close()
    end.close()


def test_arrows_move_between_the_last_frame_and_numbers(qapp) -> None:
    start, end = _range_pair(start=10, end=-1)
    assert _flags(end) == (True, False)
    end.stepBy(1)
    assert end.value() == 11
    end.stepBy(-1)
    assert end.value() == -1
    QTest.keyClick(end, Qt.Key_Up)
    assert end.value() == 11
    QTest.keyClick(end, Qt.Key_Up)
    assert end.value() == 12
    QTest.keyClick(end, Qt.Key_Down)
    QTest.keyClick(end, Qt.Key_Down)
    assert end.value() == -1
    QTest.keyClick(end, Qt.Key_PageUp)
    assert end.value() == 20
    _wheel(end, -120)
    assert end.value() == 19
    start.close()
    end.close()


def test_follow_start_raises_an_end_the_start_reached(qapp) -> None:
    start, end = _range_pair(start=10, end=20)
    start.setValue(30)
    assert end.follow_start() is True
    assert end.value() == 31
    start.setValue(5)
    assert end.follow_start() is False
    assert end.value() == 31
    start.close()
    end.close()


def test_follow_start_keeps_the_text_being_typed(qapp) -> None:
    start, end = _range_pair(start=10, end=20)
    end.valueChanged.connect(lambda _value: end.follow_start())
    assert _type(end, "30") == 30
    start.close()
    end.close()


def test_end_at_the_upper_limit(qapp) -> None:
    start, end = _range_pair(start=10, end=100)
    assert _flags(end) == (False, True)
    end.stepBy(1)
    assert end.value() == 100

    start.setValue(100)
    assert end.follow_start() is True
    assert end.value() == -1
    # No number above the start exists, so the end cannot step up from -1.
    assert _flags(end) == (False, False)
    end.stepBy(1)
    assert end.value() == -1
    end.setValue(50)
    assert end.value() == -1

    start.setValue(99)
    end.setValue(99)
    assert end.value() == 100
    start.close()
    end.close()


# ------------------------------------------------------------------
# A step after typing without Enter
# ------------------------------------------------------------------

def _type_without_enter(spin, text):
    spin.show()
    spin.setFocus()
    line = spin.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, text)


def test_step_after_typed_text_signals_once_with_the_stepped_value(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setKeyboardTracking(False)
    spin.setSuffix(" px")
    emitted = []
    spin.valueChanged.connect(emitted.append)
    _type_without_enter(spin, "30")
    assert emitted == []
    QTest.keyClick(spin, Qt.Key_Up)
    # The typed 30 is taken in as 31 without a signal, then stepped once.
    assert spin.value() == 33
    assert emitted == [33]
    emitted.clear()
    QTest.keyClick(spin, Qt.Key_Up)
    assert emitted == [35]
    spin.close()


def test_step_after_unfinished_text_does_not_step(qapp) -> None:
    spin = _odd_spin(value=21)
    spin.setKeyboardTracking(False)
    emitted = []
    spin.valueChanged.connect(emitted.append)
    _type_without_enter(spin, "")
    QTest.keyClick(spin.lineEdit(), Qt.Key_Backspace)
    QTest.keyClick(spin, Qt.Key_Up)
    assert spin.value() == 21
    assert emitted == []
    spin.close()


def test_range_end_step_after_typed_text_signals_once(qapp) -> None:
    start, end = _range_pair(start=10, end=-1, maximum=1000)
    end.setKeyboardTracking(False)
    emitted = []
    end.valueChanged.connect(emitted.append)
    _type_without_enter(end, "120")
    assert emitted == []
    QTest.keyClick(end, Qt.Key_Up)
    assert end.value() == 121
    assert emitted == [121]
    emitted.clear()
    QTest.keyClick(end, Qt.Key_Down)
    assert emitted == [120]
    # Stepping from "to the last frame" still works.
    end.setValue(-1)
    emitted.clear()
    QTest.keyClick(end, Qt.Key_Up)
    assert end.value() == 11
    assert emitted == [11]
    start.close()
    end.close()
