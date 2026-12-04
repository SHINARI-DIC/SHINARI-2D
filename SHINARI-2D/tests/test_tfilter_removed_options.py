"""Removed time-series options are ignored without losing supported settings."""
from __future__ import annotations

import copy
import json
import re

import numpy as np
import pytest
from PySide6.QtWidgets import QCheckBox, QFileDialog, QLabel, QMessageBox

from src import i18n
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectData
from src.core.temporal_filter import TemporalFilterParameters, apply_temporal_filter
from src.gui.batch_panel import _tfilter_params_from_preset
from src.gui.help_text import get_help
from src.gui.subset_timeseries_dialog import _TimeSeriesFilterDialog
from src.i18n import tr
from src.i18n_catalog import EN

_REMOVED = {"tf_detrend_on", "tf_hp_on", "tf_hp_hz"}
_OLD = {
    "method": "TplMatch", "subset_size": 21, "step_size": 10, "search_range": 15,
    "analysis_input": "native", "tf_detrend_on": True, "tf_hp_on": True,
    "tf_hp_hz": 5.0, "tf_hampel_on": True, "tf_hampel_window": 9,
    "tf_ma_on": True, "tf_ma_window": 3, "tf_lp_on": True, "tf_lp_hz": 7.0,
}
_T = (
    "この設定の［線形トレンド除去］と［ハイパス］は廃止されたため、無視しました。\n"
    "変位そのもの（累積変形）を消してしまうため、時系列フィルタから外しました。"
)
_A = (
    "旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n"
    "同じデータでも、結果の数値が旧版と少し変わります。"
)
_S = (
    "この設定のIC-GN 補間「{old}」は廃止されました。「bspline5」に置き換えました。\n"
    "同じデータでも、結果の数値が旧版と変わります。"
)
_TOOLTIP = (
    "ハンペル、メディアン、移動平均、ローパスの順です。\n"
    "ローパスは、入力タブの撮影速度を解析のフレーム間隔で割ったサンプリング周波数で計算します。"
)
_FPS = "ローパスフィルタには正のFPSが必要です。入力タブでFPSを設定してから再計算してください。"
_LABEL = "旧版のプロジェクト: トレンド除去・ハイパスは不使用"
_CONSISTENT = dict(recompute_strain_from_displacement=True, step_size=1.0)


@pytest.fixture(autouse=True)
def japanese():
    # Use a local patch lifetime so language is selected before window creation.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(i18n, "_LANG", "ja")
        yield


@pytest.fixture(autouse=True)
def dialogs(_japanese_main_window, monkeypatch):
    main_window = _japanese_main_window
    calls = {name: [] for name in ("information", "warning", "critical")}
    for name in calls:
        monkeypatch.setattr(
            QMessageBox, name,
            lambda _parent, title, body, *args, _name=name, **kwargs:
            calls[_name].append((title, body)),
        )
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.No)
    yield calls
    # Close before monkeypatch restores dialog methods; conftest may close again.
    monkeypatch.setattr(main_window, "_shell_force_close", True, raising=False)
    assert main_window.close(), "window rejected teardown while dialog stubs were active"


@pytest.fixture
def _japanese_main_window(japanese, request):
    # Request the shared window only after the language fixture is active.
    return request.getfixturevalue("main_window")


def _ramp_results(n_frames, dc=0.0, rows=5, cols=5):
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    out = []
    for t in range(n_frames):
        u = 0.10 * xx
        v = 0.05 * yy + 0.2 * t + dc
        out.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols)),
            exx=np.zeros((rows, cols)), eyy=np.zeros((rows, cols)),
            exy=np.zeros((rows, cols)), grid_x=xx + u, grid_y=yy + v,
        ))
    return out


def _write_preset(tmp_path, preset, name="settings.json"):
    path = tmp_path / name
    path.write_text(json.dumps(preset), encoding="utf-8")
    return path


def _project(window, monkeypatch, tmp_path, preset, *, results=None,
             tfilter_results=None, tfilter_meta=None):
    data = ProjectData(
        preset=copy.deepcopy(preset),
        results=_ramp_results(4) if results is None else results,
        tfilter_results=[] if tfilter_results is None else tfilter_results,
        tfilter_meta={} if tfilter_meta is None else tfilter_meta,
    )
    finished = []
    finish = window._finish_project_load
    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_request_raw_finite_strain_cache", lambda *a, **k: None)
        patcher.setattr(window, "_prewarm_corrected_results_cache", lambda *a, **k: None)

        def record_finish(request, success):
            finish(request, success)
            finished.append(success)

        patcher.setattr(window, "_finish_project_load", record_finish)
        window._loading_project_path = str(tmp_path / "saved.dicproj")
        window._on_project_loaded(data)
    assert finished == [True]
    return data


def _three_notice_preset():
    preset = dict(_OLD, subpixel_method="icgn", icgn_interp="bicubic")
    preset.pop("analysis_input")
    return preset


def _three_notices():
    return tr(_A) + "\n\n" + tr(_S).format(old="bicubic") + "\n\n" + tr(_T)


def test_main_window_has_no_detrend_or_highpass_widgets(main_window):
    items = main_window._tfilter_filter_items
    assert len(items) == 4
    assert [item.findChild(QCheckBox).text() for item in items] == [
        "ハンペルフィルタ（外れ値除去）", "メディアンフィルタ（中央値）",
        "移動平均", "ローパスフィルタ（低域通過）",
    ]
    for name in ("_chk_tf_detrend", "_chk_tf_hp", "_spin_tf_hp_hz"):
        assert not hasattr(main_window, name)
    params = main_window._temporal_filter_params()
    assert params.detrend_on is False and params.highpass_on is False
    assert params.highpass_hz == 1.0
    assert params.cache_key() == (
        True, False, False, 7, 3.0, False, 5, False, 5, False, 1.0, False, 100.0, 4)


def test_filter_group_tooltip_names_only_the_remaining_filters(main_window):
    labels = [label for label in main_window.findChildren(QLabel)
              if "の順です" in label.toolTip()]
    assert len(labels) == 1
    assert labels[0].toolTip() == _TOOLTIP


def test_timeseries_filter_dialog_has_no_detrend_or_highpass_widgets(main_window):
    dialog = _TimeSeriesFilterDialog(main_window)
    try:
        dialog.set_parameters(TemporalFilterParameters(
            detrend_on=True, highpass_on=True, highpass_hz=3.0, median_on=True))
        assert len(dialog.findChildren(QCheckBox)) == 4
        for name in ("_chk_detrend", "_chk_highpass", "_spin_highpass_hz"):
            assert not hasattr(dialog, name)
        params = dialog.parameters()
        assert params.median_on is True
        assert params.detrend_on is False and params.highpass_on is False
        assert params.highpass_hz == 1.0
    finally:
        dialog.close()


def test_preset_dict_writes_no_removed_keys(main_window):
    preset = main_window._preset_dict()
    assert not _REMOVED.intersection(preset)
    assert {key for key in preset if key.startswith("tf_")} == {
        "tf_hampel_on", "tf_hampel_window", "tf_hampel_n_sigma", "tf_median_on",
        "tf_median_window", "tf_ma_on", "tf_ma_window", "tf_lp_on", "tf_lp_hz",
        "tf_apply_on_output",
    }
    assert all(key not in json.dumps(preset) for key in _REMOVED)


def test_old_preset_is_applied_without_the_removed_options(main_window, dialogs):
    assert main_window._apply_preset(dict(_OLD)) is True
    assert main_window._spin_tf_hampel_w.value() == 9
    assert main_window._spin_tf_ma_w.value() == 3
    assert main_window._spin_tf_lp_hz.value() == 7.0
    params = main_window._temporal_filter_params()
    assert params.detrend_on is False and params.highpass_on is False
    assert params.highpass_hz == 1.0
    assert main_window._last_preset_restore_degraded is False
    assert dialogs["information"] == []
    assert main_window._last_preset_tfilter_notice == tr(_T)
    # A removed numeric field must never be converted during restore.
    assert main_window._apply_preset(dict(_OLD, tf_hp_hz="not-a-number")) is True
    assert main_window._last_preset_restore_degraded is False


def test_old_preset_cache_key_equals_the_key_without_the_removed_keys(main_window):
    assert main_window._apply_preset(dict(_OLD))
    first = main_window._temporal_filter_params().cache_key()
    assert main_window._apply_preset({k: v for k, v in _OLD.items() if k not in _REMOVED})
    second = main_window._temporal_filter_params().cache_key()
    assert first == second and len(first) == 14
    assert first[1] is False and first[9] is False and first[10] == 1.0


def test_old_preset_with_both_keys_on_gives_the_same_displacement_as_off(main_window):
    results = _ramp_results(40)
    assert main_window._apply_preset(dict(_OLD))
    first = apply_temporal_filter(
        results, main_window._temporal_filter_params(), fps=100.0, **_CONSISTENT)
    assert main_window._apply_preset(dict(_OLD, tf_detrend_on=False, tf_hp_on=False))
    second = apply_temporal_filter(
        results, main_window._temporal_filter_params(), fps=100.0, **_CONSISTENT)
    assert len(first) == len(second) == 40
    for a, b in zip(first, second):
        for name in ("displacements", "exx", "eyy", "exy", "grid_x", "grid_y"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    assert float(first[-1].displacements[..., 1].mean()) > 5.0


def test_resaving_drops_the_removed_keys_from_preset_and_project(main_window, monkeypatch):
    assert main_window._apply_preset(dict(_OLD))
    snapshot = copy.deepcopy(_OLD)
    monkeypatch.setattr(main_window, "_analysis_preset_snapshot", snapshot)
    assert not _REMOVED.intersection(main_window._preset_dict())
    assert not _REMOVED.intersection(main_window._project_preset_dict())
    assert snapshot == _OLD


def test_preset_notice_only_when_a_removed_option_was_on(main_window, dialogs, tmp_path):
    base = {k: v for k, v in _OLD.items() if k not in _REMOVED}
    for index, (options, expected_count) in enumerate((
        ({"tf_detrend_on": True, "tf_hp_on": True}, 1),
        ({"tf_detrend_on": True, "tf_hp_on": False}, 1),
        ({"tf_detrend_on": False, "tf_hp_on": True}, 1),
        ({"tf_detrend_on": False, "tf_hp_on": False, "tf_hp_hz": 1.0}, 0),
        ({}, 0),
    )):
        dialogs["information"].clear()
        path = _write_preset(tmp_path, dict(base, **options), f"settings{index}.json")
        main_window._load_preset_path(path)
        expected = [(tr("設定の読み込み"), tr(_T))] if expected_count else []
        assert dialogs["information"] == expected
    assert dialogs["warning"] == [] and dialogs["critical"] == []


def test_project_load_shows_the_notice_once(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, _OLD)
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == _LABEL
    _project(main_window, monkeypatch, tmp_path, dict(_OLD, tf_detrend_on=False, tf_hp_on=False))
    assert dialogs["information"] == []
    assert "旧版のプロジェクト" not in main_window.statusBar().currentMessage()


def test_project_saved_with_a_removed_option_on_reports_a_stale_filter_cache(
    main_window, monkeypatch, tmp_path,
):
    preset = {k: v for k, v in _OLD.items() if not k.startswith("tf_")}
    preset["tf_ma_on"] = True
    results = _ramp_results(4)
    originals = [r.displacements.copy() for r in results]
    _project(main_window, monkeypatch, tmp_path, preset, results=results,
             tfilter_results=_ramp_results(4), tfilter_meta={
                 "params_key": list(TemporalFilterParameters(
                     enabled=True, detrend_on=True, moving_avg_on=True).cache_key())})
    assert "再計算が必要" in main_window._lbl_tfilter_status.text()
    assert main_window._tfilter_cache is None
    assert len(main_window._results) == 4
    for result, original in zip(main_window._results, originals):
        np.testing.assert_array_equal(result.displacements, original)


def test_batch_settings_file_ignores_the_removed_keys(main_window, monkeypatch, dialogs, tmp_path):
    # Existing helper requires output opt-in before constructing any filter.
    data = {k: v for k, v in _OLD.items() if not k.startswith("tf_")}
    data.update(tf_detrend_on=True, tf_hp_on=True, tf_hp_hz=3.0,
                tf_ma_on=True, tf_apply_on_output=True)
    path = _write_preset(tmp_path, data)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    panel = main_window._batch_panel
    panel._on_load_batch_preset()
    extra = panel._resolve_extra_preset()
    assert not _REMOVED.intersection(extra)
    params = _tfilter_params_from_preset(extra)
    assert params is not None and params.moving_avg_on is True
    assert params.detrend_on is False and params.highpass_on is False
    assert params.highpass_hz == 1.0
    assert _tfilter_params_from_preset(dict(data, tf_ma_on=False)) is None
    assert _tfilter_params_from_preset(dict(data, tf_apply_on_output=False)) is None
    assert dialogs["information"] == [(tr("設定の読み込み"), tr(_T))]
    assert panel._override_preset["tf_hp_on"] is True
    assert panel._override_preset == data


def test_fps_messages_no_longer_mention_the_highpass_filter(main_window, dialogs):
    main_window._results = _ramp_results(4)
    main_window._spin_fps.setValue(0.0)
    main_window._chk_tf_lp.setChecked(True)
    main_window._on_tfilter_apply_clicked()
    assert dialogs["warning"] == [(tr("FPS 未設定"), _FPS)]
    assert main_window._tfilter_worker is None


def test_manuals_no_longer_offer_detrend_or_highpass():
    ja, en = get_help("detailed", "ja"), get_help("detailed", "en")
    assert "<td>線形トレンド除去</td>" not in ja
    assert "<td>ハイパスフィルタ（高域通過）</td>" not in ja
    assert "<b>Remove linear trend</b>" not in en
    assert "<b>High-pass filter</b>" not in en
    for tag in ("h2", "h3"):
        assert len(re.findall(r"<" + tag + r"\b", ja)) == len(re.findall(r"<" + tag + r"\b", en))
    assert ja.count('<div class="info">') == en.count('<div class="info">')


def test_preset_with_three_notices_shows_one_dialog(main_window, dialogs, tmp_path):
    assert main_window._loader is None
    main_window._load_preset_path(_write_preset(tmp_path, _three_notice_preset()))
    assert dialogs["information"] == [(tr("設定の読み込み"), _three_notices())]


def test_project_with_two_notices_shows_one_status_line(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, dict(_OLD, subpixel_method="icgn", icgn_interp="bicubic"))
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == (
        "旧版のプロジェクト: bicubicで解析した結果、トレンド除去・ハイパスは不使用")


def test_project_without_results_still_shows_the_filter_label(main_window, monkeypatch, dialogs, tmp_path):
    _project(main_window, monkeypatch, tmp_path, _OLD, results=[])
    assert dialogs["information"] == []
    assert main_window.statusBar().currentMessage() == _LABEL


def test_filter_label_has_the_decided_english_entry():
    assert EN["トレンド除去・ハイパスは不使用"] == "detrending and high-pass filtering ignored"
    assert EN["旧版のプロジェクト: {labels}"].startswith("Older project: ")
    for label in ("8 bit変換で解析した結果", "bicubicで解析した結果"):
        assert EN[label]



def test_batch_settings_with_three_notices_show_one_dialog(main_window, monkeypatch, dialogs, tmp_path):
    path = _write_preset(tmp_path, _three_notice_preset())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    main_window._batch_panel._on_load_batch_preset()
    assert dialogs["information"] == [(tr("設定の読み込み"), _three_notices())]
