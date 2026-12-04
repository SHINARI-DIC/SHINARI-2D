"""Opening a project keeps its results when a saved setting cannot be read.

The results are read with the settings of their analysis; a value that cannot
be read is replaced (the grid step from the grid of the results) and named.
The fields of the next analysis take what they can hold, and the lines name
the rest. Only image-processing settings that cannot be restored still cancel
the load, with a message that gives the reason.

The projects are small fixtures written with the product archive writer and
opened through the asynchronous GUI restore; no correlation is rerun.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile

STEP = 20
RESULTS = 2
PROJECT_HEADER = (
    "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。\n"
    "表示中の結果は、解析したときの設定のまま表示します。")
SUBSTITUTES = (
    "解析したときの値を読めない項目があるため、代わりの値で結果を表示しています。\n"
    "表示や数値が解析時と違う場合があります。")
IMAGING_CANCEL = (
    "このプロジェクトの画像処理の設定を、この版では復元できません。\n"
    "結果と画像の位置がずれるおそれがあるため、読み込みを中止しました。")
IMAGING_WARNING_START = "画像処理設定を復元できなかったため"
GENERIC = "ファイルの形式または内容を解釈できませんでした。"


def _boxes(monkeypatch) -> list:
    rows: list = []

    def _box(kind):
        def _show(*args, **_kwargs):
            rows.append((kind, str(args[1]), str(args[2])))
            return QMessageBox.Ok
        return _show

    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, _box(kind))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    return rows


def _sequence(folder: Path) -> Path:
    folder.mkdir(parents=True)
    base = np.random.default_rng(1123).integers(20, 230, (128, 160), dtype=np.uint8)
    for index in range(RESULTS + 1):
        assert cv2.imwrite(str(folder / f"f{index:03d}.png"), np.roll(base, index, axis=1))
    return folder


def _result(value: float) -> DICResult:
    gx, gy = np.meshgrid(
        np.arange(30, 130, STEP, dtype=np.float32),
        np.arange(30, 100, STEP, dtype=np.float32),
    )
    shape = gx.shape
    displacement = np.zeros(shape + (2,), dtype=np.float32)
    displacement[..., 0] = value
    return DICResult(
        displacements=displacement, correlation=np.full(shape, 0.98, np.float32),
        exx=np.full(shape, value * 1e-3, np.float32), eyy=np.zeros(shape, np.float32),
        exy=np.zeros(shape, np.float32), grid_x=gx + displacement[..., 0], grid_y=gy,
        backend="TplMatch",
    )


def _rewrite_preset(path: Path, mutate) -> None:
    """Rewrite the settings in project.json, keeping the other members."""
    with zipfile.ZipFile(path, "r") as source:
        members = [(info, source.read(info.filename)) for info in source.infolist()]
    with zipfile.ZipFile(path, "w") as destination:
        for info, payload in members:
            if info.filename == ProjectFile.PROJECT_NAME:
                metadata = json.loads(payload.decode("utf-8"))
                mutate(metadata)
                payload = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
            destination.writestr(info, payload)


def _project(window, folder: Path, name: str, mutate=None, *, value: float = 1.25) -> Path:
    source = folder / "images"
    if not source.exists():
        _sequence(source)
    window._load_media_path(source)
    window._spin_subset.setValue(21)
    window._spin_step.setValue(STEP)
    window._spin_search.setValue(10)
    path = ProjectFile.save(
        str(folder / name), preset=window._project_preset_dict(),
        results=[_result(value * (index + 1)) for index in range(RESULTS)],
        source_path=str(source), source_mode="folder",
        reference_frame=window._loader.first_frame(),
    )
    if mutate is not None:
        _rewrite_preset(path, mutate)
    return Path(path)


def _set(**values):
    def mutate(metadata):
        metadata["preset"].update(values)
    return mutate


def _wait(condition, message: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        QApplication.processEvents()
        assert time.monotonic() < deadline, message
        time.sleep(0.002)


def _open(window, path: Path) -> bool:
    done: list = []

    def finished(_token, _path, success):
        done.append(success)

    window.project_load_finished.connect(finished)
    try:
        assert window._load_project_path(str(path))
        _wait(lambda: done and window._io_thread is None, "project load did not settle")
    finally:
        window.project_load_finished.disconnect(finished)
    return done == [True]


def _quiet(window, monkeypatch) -> None:
    for name in ("_request_raw_finite_strain_cache", "_prewarm_corrected_results_cache"):
        monkeypatch.setattr(window, name, lambda *args, **kwargs: None)


def _notices(rows) -> list:
    return [text for kind, _title, text in rows if kind == "information"]


def _no_error(rows) -> None:
    assert not [row for row in rows if row[0] in ("critical", "warning")], rows
    assert not any(GENERIC in text for _kind, _title, text in rows)


def _header_count(text: str) -> int:
    first = text.splitlines()[0]
    prefix, _, rest = PROJECT_HEADER.splitlines()[0].partition("{n}")
    assert first.startswith(prefix) and first.endswith(rest), text
    return int(first[len(prefix):len(first) - len(rest)])


def test_project_with_bad_settings_keeps_results(main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    path = _project(window, tmp_path, "bad.dicproj", _set(
        correction_threshold=0, subpixel_method="lanczos",
        icgn_fallback="x", strain_source="foo"))
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert len(window._results) == RESULTS
    notices = _notices(rows)
    assert len(notices) == 1
    lines = notices[0].splitlines()
    assert _header_count(notices[0]) == len(lines) - 2
    body = "\n".join(lines[2:])
    assert "lanczos" in body and "foo" in body and "外れ値しきい値" in body
    assert "icgn_fallback" not in notices[0]
    # None of these values reads the results.
    assert SUBSTITUTES not in notices[0]
    assert window._analysis_params.step_size == STEP
    # The analysis refused 0; the record keeps no value the analysis refuses.
    assert float(window._analysis_preset_snapshot["correction_threshold"]) >= 1.0
    assert "subpixel_method" not in window._analysis_preset_snapshot
    assert "strain_source" not in window._analysis_preset_snapshot


@pytest.mark.parametrize("stored", [[1, 2], "broken", 5])
def test_settings_that_are_not_a_mapping_keep_results(
        main_window, monkeypatch, tmp_path, stored):
    window = main_window
    _quiet(window, monkeypatch)

    def mutate(metadata):
        metadata["preset"] = stored

    path = _project(window, tmp_path, "notmap.dicproj", mutate)
    loaded = ProjectFile.load(str(path))
    assert loaded.preset == {} and loaded.preset_readable is False
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert len(window._results) == RESULTS
    assert _notices(rows) == [SUBSTITUTES]
    assert window._render_step_size() == STEP


def test_unknown_strain_source_is_kept_by_the_reader(tmp_path):
    path = ProjectFile.save(str(tmp_path / "s.dicproj"), preset={"strain_source": "future"})
    assert ProjectFile.load(str(path)).preset["strain_source"] == "future"


def test_unreadable_step_is_taken_from_the_grid(main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    window._spin_step.setValue(7)
    path = _project(window, tmp_path, "step.dicproj", _set(step_size="x"))
    window._spin_step.setValue(7)
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert window._render_step_size() == STEP
    assert window._analysis_params.step_size == STEP
    assert window._spin_step.value() == STEP
    assert int(window._analysis_preset_snapshot["step_size"]) == STEP
    notices = _notices(rows)
    assert len(notices) == 1
    assert SUBSTITUTES in notices[0]
    assert "グリッド間隔" in notices[0] and f"{STEP}" in notices[0]
    # The header does not say the results keep the settings of their analysis
    # while the next block says they use substitute values.
    assert PROJECT_HEADER.splitlines()[1] not in notices[0]
    assert _header_count(notices[0]) == 1


def test_refused_step_is_taken_from_the_grid_also_in_the_field(
        main_window, monkeypatch, tmp_path):
    # A grid step of 0 is a number, but the analysis refuses it: the results
    # are drawn with the grid step, and the field takes the same value
    # instead of its lower end 1 (a very heavy next analysis).
    window = main_window
    _quiet(window, monkeypatch)
    path = _project(window, tmp_path, "zero.dicproj", _set(step_size=0))
    window._spin_step.setValue(7)
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert window._render_step_size() == STEP
    assert window._analysis_params.step_size == STEP
    assert window._spin_step.value() == STEP
    notices = _notices(rows)
    assert len(notices) == 1
    assert SUBSTITUTES in notices[0]
    assert PROJECT_HEADER.splitlines()[1] not in notices[0]
    assert _header_count(notices[0]) == 1
    line = notices[0].splitlines()[1]
    assert "グリッド間隔" in line and "0" in line and f"{STEP}" in line


def test_out_of_field_range_values_keep_recorded_analysis(
        main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    path = _project(window, tmp_path, "wide.dicproj", _set(step_size=500))
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert window._analysis_params.step_size == 500
    assert window._spin_step.value() == 200
    assert window._analysis_preset_snapshot["step_size"] == 500
    notices = _notices(rows)
    assert len(notices) == 1
    assert _header_count(notices[0]) == 1
    assert "グリッド間隔" in notices[0] and "500" in notices[0]
    assert SUBSTITUTES not in notices[0]


def test_snapshot_is_untouched_without_issues(main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    path = _project(window, tmp_path, "even.dicproj", _set(subset_size=20))
    saved = ProjectFile.load(str(path)).preset
    rows = _boxes(monkeypatch)

    assert _open(window, path)

    _no_error(rows)
    assert _notices(rows) == []
    assert window._analysis_preset_snapshot == saved
    assert window._analysis_preset_snapshot["subset_size"] == 20


def test_resave_after_tolerant_load_reopens(main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    path = _project(window, tmp_path, "resave.dicproj",
                    _set(subpixel_method="lanczos", step_size="x"))
    rows = _boxes(monkeypatch)
    assert _open(window, path)
    first = _notices(rows)
    assert len(first) == 1 and SUBSTITUTES in first[0]
    before = [np.array(result.u, copy=True) for result in window._results]

    monkeypatch.setattr(window, "_strain_recompute_required", lambda *a: False)
    copy_path = tmp_path / "resaved.dicproj"
    window._save_project_to(str(copy_path))
    _wait(lambda: window._io_thread is None and copy_path.is_file(),
          "the project was not saved")
    saved = ProjectFile.load(str(copy_path))
    assert saved.preset["step_size"] == STEP
    assert "subpixel_method" not in saved.preset

    rows.clear()
    assert _open(window, copy_path)
    _no_error(rows)
    assert _notices(rows) == []
    assert window._render_step_size() == STEP
    after = [np.array(result.u, copy=True) for result in window._results]
    assert len(after) == len(before)
    for old, new in zip(before, after):
        np.testing.assert_array_equal(old, new)


def test_imaging_failure_message(main_window, monkeypatch, tmp_path):
    window = main_window
    _quiet(window, monkeypatch)
    good = _project(window, tmp_path, "good.dicproj", value=2.0)
    bad = _project(window, tmp_path, "imaging.dicproj", _set(imaging="broken"))
    rows = _boxes(monkeypatch)
    assert _open(window, good)
    kept = list(window._results)
    rows.clear()

    assert not _open(window, bad)

    assert [row for row in rows if row[0] == "critical"] == [
        ("critical", "エラー", IMAGING_CANCEL)]
    assert not any(IMAGING_WARNING_START in text for _kind, _title, text in rows)
    assert not [row for row in rows if row[0] in ("warning", "information")]
    # The previous analysis stays.
    assert len(window._results) == len(kept)
    assert all(a is b for a, b in zip(window._results, kept))
