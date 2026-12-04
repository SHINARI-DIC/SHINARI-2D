"""A refused setting at the start leaves the window idle with its results.

The reference settings used to be built after the previous results were
discarded and the busy flag was set, so an exception there left the window
"busy" until restart. The settings are now built and checked first.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from src.core.dic_engine import DICResult
from src.gui import app_window as aw
from src.gui.user_errors import GENERAL, user_error_message
from src.i18n import tr


def _frames(folder: Path, count: int = 4) -> Path:
    folder.mkdir()
    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    for index in range(count):
        assert cv2.imwrite(str(folder / f"f{index}.png"), np.roll(base, index, axis=1))
    return folder


def _result() -> DICResult:
    grid_x, grid_y = np.meshgrid(np.array([16.0, 32.0]), np.array([16.0, 32.0]))
    zero = np.zeros(grid_x.shape, dtype=np.float32)
    return DICResult(
        displacements=np.zeros(grid_x.shape + (2,), dtype=np.float32),
        correlation=np.ones(grid_x.shape, dtype=np.float32),
        exx=zero.copy(), eyy=zero.copy(), exy=zero.copy(),
        grid_x=grid_x, grid_y=grid_y, backend="test",
    )


def _refused(*_args, **_kwargs):
    raise ValueError("参照範囲の終了位置（3）は開始位置（5）より後にしてください。")


@pytest.fixture
def loaded(main_window, tmp_path):
    w = main_window
    w._load_media_path(_frames(tmp_path / "frames"))
    QTest.qWait(50)
    assert w._loader is not None
    result = _result()
    w._results = [result]
    w._current_result = result
    return w, result


def _record(monkeypatch) -> list:
    rows: list[tuple[str, str, str]] = []

    def _box(kind):
        def _show(*args, **_kwargs):
            rows.append((kind, str(args[1]), str(args[2])))
            return QMessageBox.Ok
        return _show

    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, _box(kind))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    return rows


def test_refused_reference_settings_keep_results_and_idle(
        loaded, tmp_path, monkeypatch):
    w, result = loaded
    rows = _record(monkeypatch)
    monkeypatch.setattr(w, "_current_ref_config", _refused)
    monkeypatch.setattr(aw, "AnalysisThread",
                        lambda *a, **k: pytest.fail("the analysis started"))
    generation = w._results_generation
    expected = (tr("解析設定エラー"),
                user_error_message(ValueError("x"), context=GENERAL))
    for _attempt in range(2):
        rows.clear()
        w._btn_run.click()
        assert [(kind, title, text) for kind, title, text in rows
                if kind in ("warning", "critical")] == [("warning", *expected)]
        assert w._results == [result] and w._current_result is result
        assert w._results_generation == generation
        assert not w._analysis_in_progress
        assert not w._is_busy()
    assert "ファイル" not in expected[1]
    # Loading a preset is not refused as "busy".
    path = tmp_path / "preset.json"
    path.write_text('{"method": "TplMatch", "subset_size": 21, "step_size": 6}',
                    encoding="utf-8")
    rows.clear()
    w._load_preset_path(path)
    assert w._spin_step.value() == 6
    assert not [row for row in rows if row[0] == "critical"]


def test_start_builds_the_reference_before_discarding_results(
        loaded, monkeypatch):
    """A failure after the validation still leaves the window idle."""
    w, result = loaded
    rows = _record(monkeypatch)
    calls = []

    def _second_call_refused():
        calls.append(1)
        if len(calls) > 1:
            _refused()
        return aw.ReferenceFrameConfig(enabled=False)

    monkeypatch.setattr(w, "_current_ref_config", _second_call_refused)
    monkeypatch.setattr(aw, "AnalysisThread",
                        lambda *a, **k: pytest.fail("the analysis started"))
    w._start_dic_analysis()
    assert len(calls) == 2
    assert [row[1] for row in rows if row[0] == "warning"] == [tr("解析設定エラー")]
    assert w._results == [result]
    assert not w._analysis_in_progress and not w._is_busy()


def test_preview_with_refused_reference_settings_warns(loaded, monkeypatch):
    w, _result = loaded
    rows = _record(monkeypatch)
    monkeypatch.setattr(w, "_current_ref_config", _refused)
    w._preview_averaged_reference()
    assert [(row[0], row[1]) for row in rows] == [("warning", tr("解析設定エラー"))]
    assert not w._is_busy()


def test_optimizer_with_refused_settings_warns_before_the_range_loader(
        loaded, monkeypatch):
    w, _result = loaded
    rows = _record(monkeypatch)
    monkeypatch.setattr(w, "_build_optimizer_base_params", _refused)
    loaders = []
    monkeypatch.setattr(w._loader, "with_range",
                        lambda *a, **k: loaders.append(1) or pytest.fail("loader built"))
    w._popt_btn_run.click()
    assert [(row[0], row[1]) for row in rows] == [("warning", tr("解析設定エラー"))]
    assert loaders == []
    assert w._popt_worker is None
    assert not w._is_busy()
