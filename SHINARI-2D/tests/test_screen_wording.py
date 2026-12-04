"""The words on screen are the words of the manual's term list.

Every tr() literal must have a catalog entry (test_i18n.py), so the catalog keys
stand for the Japanese on screen and its values for the English.
"""
from __future__ import annotations

import pytest

from src.gui import app_window as aw
from src.i18n import tr
from src.i18n_catalog import EN


@pytest.mark.parametrize("word", [
    "これまでどおり8 bit",
    "解析範囲の先頭フレーム",
    "既知信号",
    "精度は保証せず",
    "格子間隔",
    "解析点の間隔",
    "関心領域",
    "元の追跡位置",
    "元の変位へ",
    "元の結果",
    "時間統合",
    "ひずみ定義",
    "ループ範囲",
    "元結果",
    "単フレーム",
    "元変位",
    "欠損",
    "実効フレームレート",
    "旧い補正",
])
def test_replaced_japanese_word_is_off_the_screen(word):
    assert [key for key in EN if word in key] == []


@pytest.mark.parametrize("word", [
    ", as before (reason",
    "Largest true strain",
    "olor bar",
    "single-frame",
    "loop range",
    "analysis range as reference",
])
def test_replaced_english_word_is_off_the_screen(word):
    assert [key for key, value in EN.items() if word in value] == []


def test_batch_checks_name_the_sampling_frequency():
    sampling = [key for key in EN if key.startswith("{name}: ") and "サンプリング周波数" in key]
    assert len(sampling) == 2
    assert all("1秒あたり画像数" not in key for key in sampling)
    assert all("after frame sampling" not in EN[key] for key in sampling)


@pytest.mark.parametrize("key", [
    "SHINARI-2D について…",
    "名前を付けてプロジェクトを保存(.dicproj)(&A)…",
    "プロジェクト読込(.dicproj)(&O)…",
    "簡易マニュアル(&Q)…",
    "詳細マニュアル(&M)…",
])
def test_english_menus_end_like_the_other_menus(key):
    assert EN[key].endswith("…")
    assert "..." not in EN[key]


def test_one_spelling_of_colorbar():
    assert EN["カラーバー:"] == "Colorbar:"
    assert not any("Color bar" in text or "Colour bar" in text for text in EN.values())


def test_english_names_the_ground_truth_strain():
    assert EN["真値の最大ひずみ"] == "Largest ground-truth strain"


def test_reference_status_names_the_frame_range(main_window):
    main_window._chk_ref_avg.setChecked(False)
    main_window._update_ref_snr_label()
    assert main_window._lbl_ref_snr.text() == tr("OFF: フレーム範囲の先頭フレームを参照画像に使用")
    assert EN["OFF: フレーム範囲の先頭フレームを参照画像に使用"] == (
        "Off: the first frame of the frame range is used as the reference image")


def test_video_tooltip_names_only_what_can_be_set(main_window):
    tooltip = main_window._btn_export_video.toolTip()
    assert "再生倍率も反映します" in tooltip
    assert "間引き" not in tooltip


def test_neighborhood_tooltip_uses_the_field_name_for_its_unit():
    keys = [key for key in EN if key.startswith("外れ値の置換に使う周囲の広さです。")]
    assert len(keys) == 1
    assert "単位はグリッド間隔です" in keys[0]


def test_closing_names_the_estimate(main_window, monkeypatch):
    window = main_window
    window._results = [object()]
    window._saved_results_generation = window._results_generation
    window._saved_project_fingerprint = "saved"
    monkeypatch.setattr(window, "_current_project_fingerprint", lambda: "changed")
    monkeypatch.setattr(
        "src.gui.project_changes.project_setting_changes",
        lambda *_args: {"temporal_integration"})
    details = window._unsaved_single_change_details()
    assert details[1].startswith(
        tr("未保存の設定: {items}").format(items=tr("相関重み付き時系列推定")))


def test_csv_window_names_the_measure_and_the_angle(main_window):
    dialog = aw._SubsetCsvOptionsDialog(
        main_window,
        state_items=[("raw", "raw")], default_idx=0, default_components=("u", "v"),
        n_subsets=6, n_frames=2, correlation_available=True, has_rematch=False,
        strain_measure="engineering")
    try:
        assert dialog._measure.text().startswith(tr("ひずみ測度: {measure}").split("{")[0])
        assert dialog._checks["theta_p"].text() == "θ_p (rad)"
    finally:
        dialog.close()
        dialog.deleteLater()


def test_temporal_status_names_the_raw_results():
    from src.gui.temporal_integration_panel import TemporalIntegrationPanel

    panel = TemporalIntegrationPanel()
    try:
        assert panel._input_description.text() == "生の結果の横・縦変位と相関値"
        assert panel._missing_description.text() == "欠測は残し、情報不足・計算不能では生の変位を保持"
        assert panel._guard_description.text() == "生の変位から2.0 pxを超える推定値は適用しない"
    finally:
        panel.close()
        panel.deleteLater()
