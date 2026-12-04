"""Legacy IC-GN settings replace UI values while preserving saved result provenance."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src import i18n
from src.core.dic_engine import DICParameters, DICResult, normalize_icgn_interp
from src.gui.batch_panel import dic_parameters_from_preset
from src.i18n import tr
from tests.test_legacy_settings_notice import _load_project, _schema1

_BASE = {"method": "TplMatch", "subset_size": 21, "step_size": 10,
         "search_range": 15, "analysis_input": "native"}
_S = ("この設定のIC-GN 補間「{old}」は廃止されました。「bspline5」に置き換えました。\n"
      "同じデータでも、結果の数値が旧版と変わります。")
_A = ("旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n"
      "同じデータでも、結果の数値が旧版と少し変わります。")
_LABEL = "旧版のプロジェクト: bicubicで解析した結果"


@pytest.fixture(autouse=True)
def japanese(monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", "ja")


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


def _preset(tmp_path, **values):
    data = dict(_BASE, **values)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _expect_notice(dialogs, old):
    assert dialogs["information"] == [(tr("設定の読み込み"), tr(_S).format(old=old))]
    assert dialogs["warning"] == [] and dialogs["critical"] == []


def _results():
    y, x = np.mgrid[10:26:8, 12:28:8].astype(np.float32)
    return [DICResult(
        displacements=np.stack((np.full_like(x, 0.1 + i), np.full_like(x, 0.2 + i)), axis=-1),
        correlation=np.ones_like(x), exx=np.full_like(x, 0.003 + i),
        eyy=np.zeros_like(x), exy=np.zeros_like(x), grid_x=x, grid_y=y,
    ) for i in range(2)]


def _project(window, monkeypatch, tmp_path, *, method="icgn", interpolation="bicubic",
             results=None, legacy_input=False):
    preset = dict(_BASE, subpixel_method=method, icgn_interp=interpolation)
    if legacy_input:
        preset.pop("analysis_input")
        preset["input_intensity_conversion"] = _schema1()
    original = _results() if results is None else results
    _load_project(window, monkeypatch, tmp_path, preset, results=original)
    return original


def test_normalize_icgn_interp_values():
    for value, expected in (
        (None, ("bspline5", "bicubic")), ("bicubic", ("bspline5", "bicubic")),
        ("bilinear", ("bspline5", "bilinear")), ("bspline5", ("bspline5", None)),
        ("bspline3", ("bspline3", None)), ("nearest", ("nearest", None)),
    ):
        assert normalize_icgn_interp(value) == expected


def test_engine_default_is_bspline5():
    assert DICParameters().icgn_interp == "bspline5"



def test_combo_items_and_default(main_window):
    combo = main_window._combo_icgn_interp
    assert [combo.itemData(i) for i in range(combo.count())] == ["bspline5", "bspline3"]
    assert combo.currentData() == "bspline5"
    assert main_window._build_current_params().icgn_interp == "bspline5"


def test_preset_icgn_bicubic_is_replaced_and_notified(main_window, dialogs, tmp_path):
    main_window._load_preset_path(_preset(tmp_path, subpixel_method="icgn", icgn_interp="bicubic"))
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    _expect_notice(dialogs, "bicubic")


def test_preset_icgn_bilinear_is_replaced_and_notified(main_window, dialogs, tmp_path):
    main_window._load_preset_path(_preset(tmp_path, subpixel_method="icgn", icgn_interp="bilinear"))
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    _expect_notice(dialogs, "bilinear")


def test_preset_icgn_without_key_is_notified_as_bicubic(main_window, dialogs, tmp_path):
    main_window._load_preset_path(_preset(tmp_path, subpixel_method="icgn"))
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    _expect_notice(dialogs, "bicubic")


def test_preset_parabola_bicubic_is_replaced_silently(main_window, dialogs, tmp_path):
    main_window._load_preset_path(_preset(tmp_path, subpixel_method="parabola", icgn_interp="bicubic"))
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    assert dialogs["information"] == []


def test_preset_bspline3_is_kept_without_notice(main_window, dialogs, tmp_path):
    main_window._load_preset_path(_preset(tmp_path, subpixel_method="icgn", icgn_interp="bspline3"))
    assert main_window._combo_icgn_interp.currentData() == "bspline3"
    assert dialogs["information"] == []


def test_old_preset_shows_one_dialog_with_both_notices(main_window, dialogs, tmp_path):
    data = dict(_BASE, subpixel_method="icgn", icgn_interp="bicubic")
    data.pop("analysis_input")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main_window._loader is None
    main_window._load_preset_path(path)
    assert dialogs["information"] == [(tr("設定の読み込み"), tr(_A) + "\n\n" + tr(_S).format(old="bicubic"))]


def test_batch_dictionary_legacy_names_run_bspline5():
    for values in ({"icgn_interp": "bicubic"}, {"icgn_interp": "bilinear"}, {}):
        params = dic_parameters_from_preset(dict(_BASE, subpixel_method="icgn", **values))
        assert params.icgn_interp == "bspline5"


def test_batch_dictionary_unknown_name_still_fails():
    with pytest.raises(ValueError):
        dic_parameters_from_preset(dict(_BASE, subpixel_method="icgn", icgn_interp="nearest"))


def test_batch_settings_file_notice(main_window, monkeypatch, dialogs, tmp_path):
    path = _preset(tmp_path, subpixel_method="icgn", icgn_interp="bicubic")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    panel = main_window._batch_panel
    panel._on_load_batch_preset()
    _expect_notice(dialogs, "bicubic")
    assert panel._override_preset["icgn_interp"] == "bicubic"


def test_project_with_bicubic_opens_results_unchanged(main_window, monkeypatch, dialogs, tmp_path):
    original = _project(main_window, monkeypatch, tmp_path)
    assert len(main_window._results) == 2
    for saved, loaded in zip(original, main_window._results):
        for field in ("u", "v", "exx"):
            assert getattr(loaded, field).tobytes() == getattr(saved, field).tobytes()
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == _LABEL
    assert main_window._analysis_preset_snapshot["icgn_interp"] == "bicubic"
    assert main_window._project_preset_dict()["icgn_interp"] == "bicubic"


def test_project_with_bicubic_new_analysis_would_record_bspline5(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path)
    assert main_window._preset_dict()["icgn_interp"] == "bspline5"
    assert main_window._build_current_params().icgn_interp == "bspline5"


def test_project_with_bilinear_shows_the_same_label(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, interpolation="bilinear")
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == _LABEL


def test_project_with_parabola_and_bicubic_shows_no_label(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, method="parabola")
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    assert dialogs["information"] == []
    assert "旧版のプロジェクト" not in main_window.statusBar().currentMessage()


def test_project_without_results_shows_no_interp_label(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, results=[])
    assert main_window._combo_icgn_interp.currentData() == "bspline5"
    assert dialogs["information"] == []
    assert "旧版のプロジェクト" not in main_window.statusBar().currentMessage()


def test_project_opened_twice_shows_the_notice_each_time(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path)
    assert main_window.statusBar().currentMessage() == _LABEL
    main_window.statusBar().clearMessage()
    _project(main_window, monkeypatch, tmp_path)
    assert main_window.statusBar().currentMessage() == _LABEL
    assert dialogs["information"] == []


def test_old_project_with_bicubic_shows_one_status_line(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, legacy_input=True)
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == "旧版のプロジェクト: 8 bit変換で解析した結果、bicubicで解析した結果"


def test_interp_label_has_the_decided_english_entry():
    from src.i18n_catalog import EN
    assert EN["bicubicで解析した結果"] == "results analyzed with bicubic interpolation"


def test_bundled_sample_shows_no_interp_notice(main_window, app, monkeypatch, dialogs, tmp_path):
    from tests.test_first_run_sample import _open_real_sample_as_first_launch
    _open_real_sample_as_first_launch(main_window, app, monkeypatch, tmp_path)
    assert dialogs["information"] == []
    text = main_window.statusBar().currentMessage()
    assert "旧版のプロジェクト" not in text and "IC-GN 補間「" not in text


def test_quality_summary_has_no_interpolation_advisory(main_window):
    main_window._analysis_params = DICParameters(subpixel_method="icgn", icgn_interp="bspline5")
    result = _results()[0]
    result.displacements[...] = 0.1
    main_window._update_quality_summary(result)
    text = main_window._lbl_quality_summary.text()
    assert "⚠" not in text and "補間方法の影響" not in text
