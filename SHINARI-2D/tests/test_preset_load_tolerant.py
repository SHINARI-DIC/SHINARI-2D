"""Loading a preset in the main window keeps every value that can be read.

A value that cannot be used keeps the current field value (or the nearest
value the field takes) and is named in one line after loading. The whole file
is refused only when it is not an analysis preset, or when the method, the
subset size or the grid step cannot be read; each refusal names its reason,
and the fields stay as they were.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from src.gui.saved_settings import checking_failed_guidance, field_name_for_message
from src.gui.ui_profile import UiProfile
from src.i18n import tr

FORMAT_ERROR = (
    "設定ファイルの形式が正しくありません。\n"
    "本ソフトウェアで保存したJSON設定ファイルを選んでください。")
NOT_ANALYSIS_PRESET = (
    "このファイルは解析プリセットではないため、読み込みませんでした。\n"
    "画像処理プリセットは［画像処理］タブの［プリセット読込…］で読み込みます。")
CORE_UNREADABLE = (
    "［{field}］の値「{value}」を読めないため、このプリセットは読み込みませんでした。\n"
    "本ソフトウェアで保存し直したプリセットを選んでください。")
CORE_UNKNOWN_CHOICE = (
    "［{field}］の「{value}」はこの版にない選択肢のため、このプリセットは読み込みませんでした。\n"
    "新しい版で保存したプリセットは、その版で読み込んでください。")
GENERIC = (
    "ファイルの形式または内容を解釈できませんでした。\n"
    "対応するファイルを選び、破損していないか確認してください。")
HEADER = (
    "保存されていた値のうち、次の{n}項目は使えませんでした。\n"
    "項目ごとに、理由と代わりに使う値を示します。")
GROUP_OFF = "・{label} の設定は読めないため、OFFにしました。"
RANGE_KEPT = "［範囲・スケール］の範囲は、開いている入力に合わないため変えていません。"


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


def _load(window, tmp_path, monkeypatch, content, name="preset.json") -> list:
    path = tmp_path / name
    text = content if isinstance(content, str) else json.dumps(content)
    path.write_text(text, encoding="utf-8")
    rows = _boxes(monkeypatch)
    window._load_preset_path(path)
    return rows


def _notice_lines(rows) -> list:
    assert not [row for row in rows if row[0] in ("warning", "critical")], rows
    infos = [row for row in rows if row[0] == "information"]
    assert len(infos) == 1, rows
    return infos[0][2].split("\n")


def _group(name: str) -> str:
    return tr("［{field}］").format(field=field_name_for_message(name))


def test_bad_values_are_skipped_and_listed(main_window, tmp_path, monkeypatch):
    w = main_window
    w._spin_tf_ma_w.setValue(12)
    w._spin_fps.setValue(25.0)
    subpixel = w._combo_subpixel.currentData()
    preset = dict(w._preset_dict(), step_size=7, tf_ma_window="abc",
                  subpixel_method="lanczos", search_range=900, fps="fast")
    rows = _load(w, tmp_path, monkeypatch, preset)
    # A marker in another setting is applied.
    assert w._spin_step.value() == 7
    # The bad values keep the current values, or the nearest value.
    assert w._spin_tf_ma_w.value() == 12
    assert w._spin_fps.value() == 25.0
    assert w._combo_subpixel.currentData() == subpixel
    assert w._spin_search.value() == w._spin_search.maximum() == 500
    lines = _notice_lines(rows)
    assert lines[:2] == tr(HEADER).format(n=4).split("\n")
    expected = [
        (field_name_for_message("探索範囲:"), "900", "500"),
        (field_name_for_message("補間方法:"), "lanczos", tr("放物線")),
        (field_name_for_message("FPS:"), "fast", "25"),
        (field_name_for_message("移動平均"), "abc", "12"),
    ]
    assert len(lines) == 2 + len(expected)
    for line, parts in zip(lines[2:], expected):
        for part in parts:
            assert part in line, (line, part)


def _rejections(window) -> dict:
    base = window._preset_dict()
    return {
        "empty": ("", "読込失敗", tr(FORMAT_ERROR)),
        "not_a_mapping": ("[1, 2]", "読込失敗", tr(FORMAT_ERROR)),
        "image_processing_preset": (
            {"schema_version": "1.0", "steps": []}, "形式エラー",
            tr(NOT_ANALYSIS_PRESET)),
        "output_style": (
            {"dpi": 300, "label_fontsize": 20}, "形式エラー",
            tr(NOT_ANALYSIS_PRESET)),
        "subset_not_a_number": (
            dict(base, subset_size="big"), "読込失敗",
            tr(CORE_UNREADABLE).format(
                field=field_name_for_message("サブセット:"), value="big")),
        "unknown_method": (
            dict(base, method="FooDIC"), "読込失敗",
            tr(CORE_UNKNOWN_CHOICE).format(
                field=field_name_for_message("解析方法:"), value="FooDIC")),
    }


@pytest.mark.parametrize("case", [
    "empty", "not_a_mapping", "image_processing_preset", "output_style",
    "subset_not_a_number", "unknown_method",
])
def test_file_level_rejections(main_window, tmp_path, monkeypatch, case):
    w = main_window
    w._spin_step.setValue(9)
    before = w._preset_dict()
    content, title, text = _rejections(w)[case]
    rows = _load(w, tmp_path, monkeypatch, content)
    assert rows == [("warning", tr(title), text)]
    assert len(text.splitlines()) == 2
    assert w._preset_dict() == before


def test_generic_message_never_appears(main_window, tmp_path, monkeypatch):
    w = main_window
    contents = [content for content, _title, _text in _rejections(w).values()]
    contents += [
        "{not json",
        dict(w._preset_dict(), tf_ma_window="abc", subpixel_method="lanczos",
             search_range=900, fps="fast"),
        dict(w._preset_dict(), roi="x", progressive_subset="x",
             icgn_fallback="x", correction_threshold=0, strain_window=None,
             subset_pins="x", confidence_temporal_integration=[1]),
    ]
    for index, content in enumerate(contents):
        rows = _load(w, tmp_path, monkeypatch, content, name=f"p{index}.json")
        assert rows, content
        for _kind, _title, text in rows:
            assert tr(GENERIC) not in text, (content, text)


def test_unexpected_apply_failure_rolls_back(main_window, tmp_path, monkeypatch):
    w = main_window
    panel = w._progressive_subset_panel
    real = panel.set_from_preset
    calls = []

    def _fail_once(value):
        calls.append(value)
        if len(calls) == 1:
            raise RuntimeError("unexpected")
        return real(value)

    monkeypatch.setattr(panel, "set_from_preset", _fail_once)
    before = w._preset_dict()
    preset = dict(before, subset_size=41, step_size=7)
    rows = _load(w, tmp_path, monkeypatch, preset)
    assert rows == [("warning", tr("読込失敗"), checking_failed_guidance())]
    # The roll-back applied the previous settings again.
    assert len(calls) == 2
    after = w._preset_dict()
    for key in ("subset_size", "step_size", "search_range", "progressive_subset"):
        assert after[key] == before[key], key


def test_radii_of_wrong_length(main_window, tmp_path, monkeypatch):
    w = main_window
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    panel = w._progressive_subset_panel
    for spin, radius in zip(panel.radius_spins, (5, 9, 13)):
        spin.setValue(radius)
    preset = dict(w._preset_dict(), step_size=7, progressive_subset={
        "enabled": True, "start_subset_size": 33, "subset_step": 4,
        "refine_search_radii": [4, 8]})
    rows = _load(w, tmp_path, monkeypatch, preset)
    lines = _notice_lines(rows)
    assert w._spin_step.value() == 7
    value = panel.to_preset_value()
    assert value["enabled"] is True
    assert list(value["refine_search_radii"]) == [5, 9, 13]
    assert len(lines) == 3
    assert field_name_for_message("局所探索半径:") in lines[2]
    assert "[4, 8]" in lines[2] and "[5, 9, 13]" in lines[2]


def test_progressive_not_a_mapping(main_window, tmp_path, monkeypatch):
    w = main_window
    w._ui_profile_actions[UiProfile.RESEARCH].trigger()
    panel = w._progressive_subset_panel
    panel.enabled_checkbox.setChecked(True)
    preset = dict(w._preset_dict(), step_size=7, progressive_subset=5)
    rows = _load(w, tmp_path, monkeypatch, preset)
    lines = _notice_lines(rows)
    assert w._spin_step.value() == 7
    assert not panel.enabled_checkbox.isChecked()
    assert lines[2:] == [tr(GROUP_OFF).format(
        label=_group("段階的解析（研究モード）"))]


def test_roi_garbage_turns_roi_off(main_window, tmp_path, monkeypatch):
    w = main_window
    w._chk_roi.setChecked(True)
    preset = dict(w._preset_dict(), step_size=7, roi_enabled=True,
                  roi=[0, 0, "w"])
    rows = _load(w, tmp_path, monkeypatch, preset)
    lines = _notice_lines(rows)
    assert w._spin_step.value() == 7
    assert not w._chk_roi.isChecked()
    assert lines[2:] == [tr(GROUP_OFF).format(label=_group("解析範囲（ROI）"))]


def test_range_that_does_not_fit_keeps_other_settings(
        main_window, tmp_path, monkeypatch):
    import cv2
    from PySide6.QtTest import QTest

    w = main_window
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(8):
        assert cv2.imwrite(str(folder / f"f{index}.png"),
                           np.full((32, 32), index * 20, dtype=np.uint8))
    w._load_media_path(folder)
    QTest.qWait(50)
    old_loader = w._loader
    assert old_loader is not None
    private_path = "\\".join(("C:", "Users", "researcher", "private", "frames"))

    def _fail_with_range(**_kwargs):
        raise PermissionError(13, "Access is denied", private_path)

    monkeypatch.setattr(old_loader, "with_range", _fail_with_range)
    preset = dict(w._preset_dict(), frame_step=2, step_size=7)
    rows = _load(w, tmp_path, monkeypatch, preset)
    assert not [row for row in rows if row[0] in ("warning", "critical")], rows
    assert w._loader is old_loader
    assert w._spin_frame_step.value() == 1
    assert w._spin_step.value() == 7
    infos = [row for row in rows if row[0] == "information"]
    assert len(infos) == 1
    assert tr(RANGE_KEPT) in infos[0][2]
    assert private_path not in infos[0][2]
    assert "Access is denied" not in infos[0][2]


def test_more_than_ten_items(main_window, tmp_path, monkeypatch):
    w = main_window
    keys = (
        "search_range", "update_reference", "global_motion_comp",
        "fixed_reference_carryover", "displacement_smoothing_sigma",
        "strain_window", "disp_reg_enabled", "disp_reg_lambda",
        "preprocess_static_layer", "icgn_shape", "correction_enabled",
        "correction_window",
    )
    preset = dict(w._preset_dict(), step_size=7)
    preset.update({key: "x" for key in keys})
    rows = _load(w, tmp_path, monkeypatch, preset)
    lines = _notice_lines(rows)
    assert w._spin_step.value() == 7
    assert lines[:2] == tr(HEADER).format(n=12).split("\n")
    assert len(lines) == 2 + 10 + 1
    # The first ten items in the order of the fields.
    assert field_name_for_message("探索範囲:") in lines[2]
    assert field_name_for_message("形状関数:") in lines[11]
    assert lines[-1] == tr("ほか{n}項目").format(n=2)
