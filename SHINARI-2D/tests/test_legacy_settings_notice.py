"""Older settings are identified without rewriting their analysis provenance."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.core.dic_engine import DICResult
from src.core.io_handler import ImageLoader, ProjectData, ProjectFile
from src.gui.batch_panel import _build_dicproj_preset
from src.i18n import tr
from tests.native_input_support import write_png_folder, write_tiff_folder


_SETTINGS_NOTICE = (
    "旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n"
    "同じデータでも、結果の数値が旧版と少し変わります。"
)


def _project_notice():
    return tr("旧版のプロジェクト: {labels}").format(
        labels=tr("8 bit変換で解析した結果"))


@pytest.fixture
def dialogs(monkeypatch):
    calls = {name: [] for name in ("information", "warning", "critical")}
    for name in calls:
        monkeypatch.setattr(
            QMessageBox, name,
            lambda _parent, title, body, *args, _name=name, **kwargs:
            calls[_name].append((title, body)),
        )
    return calls


def _old_preset(window):
    preset = window._preset_dict()
    preset.pop("analysis_input")
    return preset


def _write_preset(tmp_path, preset):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(preset), encoding="utf-8")
    return path


def _source(tmp_path, dtype=np.float32):
    folder = tmp_path / "frames"
    if dtype == np.uint8:
        frame = np.arange(48 * 64, dtype=dtype).reshape(48, 64)
        write_png_folder(folder, [frame, frame])
    else:
        frame = np.linspace(2.2, 3.4, 48 * 64, dtype=dtype).reshape(48, 64)
        write_tiff_folder(folder, [frame, frame])
    return folder


def _result():
    y, x = np.mgrid[10:34:8, 12:44:8].astype(np.float32)
    zeros = np.zeros_like(x)
    return DICResult(
        displacements=np.stack((zeros, zeros), axis=-1),
        correlation=np.ones_like(x), exx=zeros.copy(), eyy=zeros.copy(),
        exy=zeros.copy(), grid_x=x, grid_y=y,
    )


def _schema1():
    return {
        "schema": "shinari/intensity-conversion/1", "source_dtype": "float32",
        "lower_intensity": 2.2, "upper_intensity": 3.4,
    }


def _load_project(window, monkeypatch, tmp_path, preset, *, source=None,
                  results=None, reference=None, analysis_reference=None):
    path = tmp_path / "saved.dicproj"
    ProjectFile.save(
        str(path), preset=preset,
        results=[_result()] if results is None else results,
        source_path=str(source) if source is not None else "",
        source_mode="folder" if source is not None else "",
        reference_frame=reference, analysis_reference_frame=analysis_reference,
    )
    data = ProjectFile.load(str(path))
    events = _observe_project_load(window, monkeypatch)
    window._loading_project_path = str(path)
    window._on_project_loaded(data)
    assert ("finished", True) in events
    return data, events


def _observe_project_load(window, monkeypatch):
    monkeypatch.setattr(
        window, "_request_raw_finite_strain_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        window, "_prewarm_corrected_results_cache", lambda *args, **kwargs: None)
    events = []
    finish = window._finish_project_load
    show = window.statusBar().showMessage

    def record_finish(request, success):
        finish(request, success)
        events.append(("finished", success))

    def record_message(message, timeout=0):
        show(message, timeout)
        events.append((message, timeout))

    monkeypatch.setattr(window, "_finish_project_load", record_finish)
    monkeypatch.setattr(window.statusBar(), "showMessage", record_message)
    return events


def _assert_notice(dialogs):
    assert dialogs == {
        "information": [(tr("設定の読み込み"), tr(_SETTINGS_NOTICE))],
        "warning": [], "critical": [],
    }


def _assert_no_project_notice(window, dialogs):
    assert dialogs == {"information": [], "warning": [], "critical": []}
    assert tr("旧版のプロジェクト: {labels}").split("{")[0] not in (
        window.statusBar().currentMessage())


def test_old_preset_notice_once(main_window, dialogs, tmp_path):
    preset = _old_preset(main_window)
    preset["subset_size"] = 31
    path = _write_preset(tmp_path, preset)
    original = path.read_bytes()
    main_window._load_preset_path(path)
    _assert_notice(dialogs)
    assert main_window._spin_subset.value() == 31
    assert path.read_bytes() == original


def test_new_preset_no_notice(main_window, dialogs, tmp_path):
    preset = main_window._preset_dict()
    assert preset["analysis_input"] == "native"
    main_window._load_preset_path(_write_preset(tmp_path, preset))
    assert dialogs == {"information": [], "warning": [], "critical": []}


def test_old_preset_uint8_input_no_notice(main_window, dialogs, tmp_path):
    main_window._load_media_path(_source(tmp_path, np.uint8))
    assert main_window._loader.source_dtype_name() == "uint8"
    main_window._load_preset_path(_write_preset(tmp_path, _old_preset(main_window)))
    assert dialogs == {"information": [], "warning": [], "critical": []}


def test_old_preset_float32_input_notice(main_window, dialogs, tmp_path):
    main_window._load_media_path(_source(tmp_path))
    assert main_window._loader.source_dtype_name() == "float32"
    main_window._load_preset_path(_write_preset(tmp_path, _old_preset(main_window)))
    _assert_notice(dialogs)


def test_old_project_schema1_notice(main_window, monkeypatch, dialogs, tmp_path):
    preset = _old_preset(main_window)
    preset["input_intensity_conversion"] = _schema1()
    data, events = _load_project(main_window, monkeypatch, tmp_path, preset)
    assert dialogs == {"information": [], "warning": [], "critical": []}
    assert main_window.statusBar().currentMessage() == _project_notice()
    assert events[-2:] == [("finished", True), (_project_notice(), 15000)]
    assert events.count((_project_notice(), 15000)) == 1
    assert main_window._analysis_preset_snapshot == data.preset
    np.testing.assert_array_equal(main_window._results[0].exx, data.results[0].exx)


def test_new_native_project_no_notice(main_window, monkeypatch, dialogs, tmp_path):
    source = _source(tmp_path)
    loader = ImageLoader.from_folder(str(source))
    try:
        native = loader.get_analysis_frame(0, mode="native")
        display = loader.get_frame(0)
        preset = main_window._preset_dict()
        preset["input_intensity_conversion"] = loader.analysis_input_metadata(mode="native")
    finally:
        loader.close()
    data, _ = _load_project(
        main_window, monkeypatch, tmp_path, preset, source=source,
        reference=display, analysis_reference=native,
    )
    _assert_no_project_notice(main_window, dialogs)
    np.testing.assert_array_equal(main_window._reference_frame, data.reference_frame)
    np.testing.assert_array_equal(main_window._analysis_reference_frame, native)
    assert main_window._project_preset_dict()["analysis_input"] == "native"


def test_bundled_sample_no_notice(main_window, monkeypatch, dialogs):
    root = Path(__file__).resolve().parents[1]
    path = root / "samples" / "SHINARI-Logo-2D.dicproj"
    data = ProjectFile.load(str(path))
    _observe_project_load(main_window, monkeypatch)
    main_window._loading_project_path = str(path)
    main_window._loading_project_bundled_sample = True
    main_window._loading_project_bind_save_path = False
    main_window._on_project_loaded(data)
    assert main_window._bundled_sample_results_shown()
    assert len(main_window._results) == len(data.results) > 0
    _assert_no_project_notice(main_window, dialogs)


def test_batch_old_settings_notice(main_window, monkeypatch, dialogs, tmp_path):
    preset = _old_preset(main_window)
    path = _write_preset(tmp_path, preset)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    main_window._batch_panel._on_load_batch_preset()
    _assert_notice(dialogs)
    assert main_window._batch_panel._override_preset == preset


def test_resaved_old_project_keeps_no_marker(main_window, monkeypatch, dialogs, tmp_path):
    preset = _old_preset(main_window)
    preset["input_intensity_conversion"] = _schema1()
    _load_project(main_window, monkeypatch, tmp_path, preset)
    saved = main_window._project_preset_dict()
    assert "analysis_input" not in saved
    assert saved["input_intensity_conversion"] == _schema1()
    assert main_window._preset_dict()["analysis_input"] == "native"
    saved["input_intensity_conversion"]["lower_intensity"] = -999
    assert main_window._analysis_preset_snapshot["input_intensity_conversion"] == _schema1()


def test_saved_preset_loaded_by_batch_keeps_native_marker(
    main_window, monkeypatch, dialogs, tmp_path,
):
    main_window._spin_subset.setValue(31)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(19)
    expected = copy.deepcopy(main_window._preset_dict())
    path = tmp_path / "saved-settings.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    main_window._save_preset()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == expected
    assert saved["analysis_input"] == "native"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    main_window._batch_panel._on_load_batch_preset()
    assert main_window._batch_panel._override_preset == saved
    assert main_window._preset_dict() == expected
    assert dialogs == {"information": [], "warning": [], "critical": []}


def test_batch_project_preset_marks_native_without_changing_parameters():
    from src.gui.batch_panel import dic_parameters_from_preset

    preset = _build_dicproj_preset(
        {"method": "TplMatch", "subset_size": 31, "step_size": 7}, {},
    )
    assert preset["analysis_input"] == "native"
    old = dict(preset)
    old.pop("analysis_input")
    assert dic_parameters_from_preset(preset) == dic_parameters_from_preset(old)


def test_old_preset_unknown_dtype_notice(main_window, monkeypatch, dialogs, tmp_path):
    main_window._load_media_path(_source(tmp_path, np.uint8))
    monkeypatch.setattr(main_window._loader, "source_dtype_name", lambda: None)
    main_window._load_preset_path(_write_preset(tmp_path, _old_preset(main_window)))
    _assert_notice(dialogs)


@pytest.mark.parametrize("failure", ["invalid_json", "apply_cancelled"])
def test_failed_preset_has_no_legacy_notice(
    main_window, monkeypatch, dialogs, tmp_path, failure,
):
    before = main_window._preset_dict()
    path = _write_preset(tmp_path, _old_preset(main_window))
    if failure == "invalid_json":
        path.write_text("{broken", encoding="utf-8")
    else:
        monkeypatch.setattr(main_window, "_apply_preset", lambda preset: False)
    main_window._load_preset_path(path)
    assert dialogs["information"] == []
    # A file that is not JSON is refused with the reason (not a crash box).
    assert dialogs["critical"] == []
    assert dialogs["warning"] == ([(tr("読込失敗"), tr(
        "設定ファイルの形式が正しくありません。\n"
        "本ソフトウェアで保存したJSON設定ファイルを選んでください。"))]
        if failure == "invalid_json" else [])
    assert main_window._preset_dict() == before


@pytest.mark.parametrize("case,expected", [
    ("unmarked_high_bit", True), ("unmarked_uint8", False),
    ("unmarked_unknown", False), ("missing_source", False),
    ("empty_results", False), ("schema2_legacy", False),
    ("null_record", False), ("marked_high_bit", False),
    ("schema1_with_marker", True),
])
def test_project_notice_requires_saved_evidence(
    main_window, monkeypatch, dialogs, tmp_path, case, expected,
):
    preset = _old_preset(main_window)
    source = None
    results = None
    if case != "missing_source":
        dtype = np.uint8 if case in {"unmarked_uint8", "unmarked_unknown"} else np.float32
        source = _source(tmp_path, dtype)
    if case == "unmarked_unknown":
        monkeypatch.setattr(ImageLoader, "source_dtype_name", lambda self: None)
    elif case == "empty_results":
        preset["input_intensity_conversion"] = _schema1()
        results = []
    elif case == "schema2_legacy":
        preset["input_intensity_conversion"] = {
            "schema": "shinari/intensity-conversion/2",
            "analysis_input_mode": "legacy_uint8",
        }
    elif case == "null_record":
        preset["input_intensity_conversion"] = None
    elif case in {"marked_high_bit", "schema1_with_marker"}:
        preset["analysis_input"] = "native"
        if case == "schema1_with_marker":
            preset["input_intensity_conversion"] = _schema1()
    _, events = _load_project(
        main_window, monkeypatch, tmp_path, preset, source=source, results=results)
    assert dialogs == {"information": [], "warning": [], "critical": []}
    assert (main_window.statusBar().currentMessage() == _project_notice()) is expected
    assert events.count((_project_notice(), 15000)) == int(expected)


def test_failed_project_has_no_legacy_notice(main_window, monkeypatch, dialogs, tmp_path):
    preset = _old_preset(main_window)
    preset["input_intensity_conversion"] = _schema1()
    # An unreadable value no longer fails a project; image-processing
    # settings this version cannot restore still cancel the load.
    preset["imaging"] = {
        "enabled": True,
        "pipeline": {"schema_version": "future", "steps": []},
    }
    previous = main_window._preset_dict()
    data = ProjectData(preset=preset, results=[_result()])
    events = _observe_project_load(main_window, monkeypatch)
    main_window._loading_project_path = str(tmp_path / "broken.dicproj")
    main_window._on_project_loaded(data)
    assert ("finished", False) in events
    assert ("finished", True) not in events
    assert (_project_notice(), 15000) not in events
    assert len(dialogs["critical"]) == 1
    assert dialogs["information"] == []
    assert main_window._preset_dict() == previous


@pytest.mark.parametrize("contents", ["{broken", "[]"])
def test_failed_batch_settings_have_no_legacy_notice(
    main_window, monkeypatch, dialogs, tmp_path, contents,
):
    path = tmp_path / "invalid.json"
    path.write_text(contents, encoding="utf-8")
    panel = main_window._batch_panel
    original = {"analysis_input": "native", "subset_size": 31}
    panel._override_preset = original
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    panel._on_load_batch_preset()
    assert dialogs["information"] == []
    assert len(dialogs["warning"]) + len(dialogs["critical"]) == 1
    assert panel._override_preset is original
