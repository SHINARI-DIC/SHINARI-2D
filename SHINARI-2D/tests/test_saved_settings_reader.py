"""Saved analysis settings are read key by key (src/gui/saved_settings.py).

A value that cannot be used is left out or replaced and named in one line
with the reason and the value used instead; only an unreadable method,
subset size or grid step (and, for a batch file, an item without a field)
refuses the whole file. The analysis check finds the key it refuses.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src import i18n
from src.core.temporal_integration import ALGORITHM_VERSION, METHOD_ID
from src.gui import batch_panel, saved_settings
from src.gui.saved_settings import (
    DISPLAY_KEYS,
    FIELD_SPECS,
    HIDDEN_KEYS,
    PASSED_KEYS,
    PROGRESSIVE_RADIUS_MAXIMA,
    PROGRESSIVE_SPECS,
    PROJECT_HEADER,
    SPECIAL_KEYS,
    SettingIssue,
    SettingsFileRejected,
    checked_parameters,
    field_name_for_message,
    read_saved_settings,
    settings_issue_notice,
)
from src.i18n import tr
from src.i18n_catalog import EN
from src.i18n_catalog_fr import FR

NAN = float("nan")
INF = float("inf")


def _valid() -> dict:
    """A preset of the shape MainWindow._preset_dict() saves (default fields)."""

    return {
        "analysis_input": "native",
        "method": "TplMatch",
        "gpu_execution_mode": "auto",
        "subset_size": 21,
        "step_size": 10,
        "search_range": 30,
        "update_reference": False,
        "global_motion_comp": False,
        "fixed_reference_carryover": True,
        "subpixel_method": "parabola",
        "displacement_smoothing_sigma": 0.0,
        "strain_window": 1,
        "disp_reg_enabled": False,
        "disp_reg_lambda": 50.0,
        "n_elements_x": 10,
        "n_elements_y": 10,
        "b_spline_order": 3,
        "mudic_seed": 21,
        "mudic_tol": 1e-6,
        "mudic_max_iter": 40,
        "fps": 0.0,
        "scale_mm_per_px": 0.0,
        "frame_start": 0,
        "frame_end": -1,
        "frame_step": 1,
        "roi_enabled": False,
        "roi": [0, 0, 640, 480],
        "correction_enabled": False,
        "correction_threshold": 2.0,
        "correction_window": 2,
        "correction_degree": 2,
        "correction_mode": "outliers_only",
        "incompressibility_enabled": False,
        "incompressibility_formula": "linear",
        "tf_hampel_on": False,
        "tf_hampel_window": 7,
        "tf_hampel_n_sigma": 3.0,
        "tf_median_on": False,
        "tf_median_window": 5,
        "tf_ma_on": False,
        "tf_ma_window": 5,
        "tf_lp_on": False,
        "tf_lp_hz": 100.0,
        "tf_apply_on_output": False,
        "ref_custom_enabled": False,
        "ref_source_mode": "same",
        "ref_source_path": "",
        "ref_start": 0,
        "ref_end": 10,
        "ref_step": 1,
        "ref_avg_enabled": False,
        "ref_avg_n_frames": 10,
        "ref_avg_start_offset": 0,
        "overlay_interpolation": "cubic",
        "overlay_follow_deformation": "fixed",
        "draw_style": "smooth_fixed",
        "overlay_colormap": "jet",
        "overlay_field": "exx",
        "strain_measure": "engineering",
        "preprocess_static_layer": False,
        "icgn_interp": "bspline5",
        "icgn_shape": "affine",
        "strain_source": "grid",
        "subset_pins": [[2, 3]],
        "subset_active_pin": 0,
        "imaging": {"enabled": False},
        "progressive_subset": {
            "enabled": False, "start_subset_size": 33, "subset_step": 4,
            "refine_search_radii": [4, 8, 12],
        },
        "confidence_temporal_integration": {
            "schema_version": 1, "method": METHOD_ID,
            "algorithm_version": ALGORITHM_VERSION,
            "parameters": {"enabled": False, "window_frames": None,
                           "cutoff_hz": None},
        },
    }


def _keys(issues) -> list:
    return [issue.key for issue in issues]


def _spec(key):
    return next(spec for spec in FIELD_SPECS if spec.key == key)


# ---------------------------------------------------------------------------
# A valid preset
# ---------------------------------------------------------------------------

def test_valid_preset_is_unchanged_and_silent():
    preset = _valid()
    read = read_saved_settings(preset, fallback=_valid())
    assert read.engine_preset == preset
    assert read.widget_preset == preset
    assert read.typed_preset == preset
    assert read.issues == read.widget_issues == read.widget_notice_issues == ()
    params, checked, extra = checked_parameters(read.widget_preset)
    assert checked == preset and extra == ()
    assert params.search_range == 30 and params.fixed_reference_carryover


def _messy() -> dict:
    preset = _valid()
    preset.update({
        "subset_size": 300, "step_size": "10", "search_range": "abc",
        "update_reference": "false", "subpixel_method": "lanczos",
        "tf_ma_window": "abc", "fps": NAN, "correction_threshold": 0,
        "frame_start": 10, "frame_end": 5, "strain_window": 4,
        "roi_enabled": True, "roi": [0, 0, "w"],
        "icgn_fallback": "x", "subset_pins": [[1, 2], "x", [3]],
        "progressive_subset": {"enabled": True, "start_subset_size": 33,
                               "subset_step": 3, "refine_search_radii": [4, 8],
                               "unknown": 1},
        "confidence_temporal_integration": {"enabled": True, "window_frames": 5,
                                            "cutoff_hz": 2.0, "x": 1},
    })
    return preset


def test_reader_is_idempotent_and_does_not_mutate():
    raw = _messy()
    original = copy.deepcopy(raw)
    for fallback in (None, _valid()):
        read = read_saved_settings(raw, fallback=fallback)
        assert raw.keys() == original.keys()
        assert all(raw[key] == original[key] or (
            isinstance(raw[key], float) and math.isnan(raw[key]))
            for key in raw)
        again = read_saved_settings(read.engine_preset)
        assert again.issues == ()
        assert again.engine_preset == read.engine_preset
        widget_again = read_saved_settings(read.widget_preset)
        assert widget_again.issues == widget_again.widget_issues == ()
        assert widget_again.widget_preset == read.widget_preset


# ---------------------------------------------------------------------------
# Garbage in every field
# ---------------------------------------------------------------------------

_GARBAGE = ("abc", None, [1], True, NAN, INF)


def _garbage_cases():
    for spec in FIELD_SPECS:
        if not spec.label:
            continue
        for value in _GARBAGE:
            if spec.kind == "bool" and value is True:
                continue  # a valid value
            if spec.key == "icgn_interp" and value is None:
                continue  # the retired-name migration keeps its notice
            yield pytest.param(spec.key, value, id=f"{spec.key}-{value!r}")


def _expected_kind(spec, value):
    if spec.kind == "choice" and isinstance(value, str) and not isinstance(
            spec.choices[0][0], int):
        return saved_settings.KIND_CHOICE
    return saved_settings.KIND_UNREADABLE


@pytest.mark.parametrize("key, value", list(_garbage_cases()))
def test_each_key_garbage(key, value):
    spec = _spec(key)
    # muDIC and reference fields are named only while those are used.
    base = dict(_valid(), method="muDIC", ref_custom_enabled=True)
    fallback = copy.deepcopy(base)
    if key != "method":
        fallback[key] = {"int": 7, "float": 2.5, "bool": True}.get(
            spec.kind, fallback[key])
    preset = dict(base, **{key: value})

    with_fallback = read_saved_settings(preset, fallback=fallback,
                                        reject_core=False)
    without = read_saved_settings(preset, reject_core=False)
    if key == "gpu_execution_mode":
        assert with_fallback.typed_preset[key] == "cpu"
        assert without.typed_preset[key] == "cpu"
    elif key == "icgn_interp":
        assert with_fallback.typed_preset[key] == fallback[key]
        assert without.typed_preset[key] == "bspline5"
    else:
        assert with_fallback.typed_preset[key] == fallback[key]
        assert key not in without.typed_preset

    for read in (with_fallback, without):
        issues = [issue for issue in read.issues if issue.key == key]
        assert len(issues) == 1, read.issues
        issue = issues[0]
        assert issue.kind == _expected_kind(spec, value)
        assert issue.line.startswith("・")
        assert field_name_for_message(spec.label) in issue.line
        if spec.group:
            assert field_name_for_message(spec.group) in issue.line


def test_core_keys_reject():
    with pytest.raises(SettingsFileRejected) as caught:
        read_saved_settings(dict(_valid(), subset_size="big"))
    assert caught.value.guidance == tr(
        "［{field}］の値「{value}」を読めないため、このプリセットは読み込みませんでした。\n"
        "本ソフトウェアで保存し直したプリセットを選んでください。"
    ).format(field=field_name_for_message("サブセット:"), value="big")
    with pytest.raises(SettingsFileRejected) as caught:
        read_saved_settings(dict(_valid(), method="FooDIC"))
    assert caught.value.guidance == tr(
        "［{field}］の「{value}」はこの版にない選択肢のため、"
        "このプリセットは読み込みませんでした。\n"
        "新しい版で保存したプリセットは、その版で読み込んでください。"
    ).format(field=field_name_for_message("解析方法:"), value="FooDIC")
    for value in (None, [21], True, NAN):
        with pytest.raises(SettingsFileRejected):
            read_saved_settings(dict(_valid(), step_size=value))
    # Numbers are read, also when the field cannot hold them.
    for value in (8, 300, 20, 21.0, "21"):
        read_saved_settings(dict(_valid(), subset_size=value))


def test_core_keys_do_not_reject_for_projects():
    read = read_saved_settings(
        dict(_valid(), subset_size="big", method="FooDIC", step_size=None),
        reject_core=False)
    assert {"subset_size", "method", "step_size"}.isdisjoint(read.typed_preset)
    issues = {issue.key: issue for issue in read.issues}
    assert issues["method"].kind == saved_settings.KIND_CHOICE
    assert issues["subset_size"].kind == saved_settings.KIND_UNREADABLE
    assert all(issues[key].interprets_results
               for key in ("method", "subset_size", "step_size"))


# ---------------------------------------------------------------------------
# Ranges, rules and silent corrections
# ---------------------------------------------------------------------------

def test_range_clamp_only_in_widget_preset():
    preset = dict(_valid(), subset_size=300, step_size=500, search_range=0)
    read = read_saved_settings(preset, fallback=_valid())
    # Not limited to the fields (an even size still takes the next odd one).
    assert (read.engine_preset["subset_size"], read.engine_preset["step_size"],
            read.engine_preset["search_range"]) == (301, 500, 0)
    assert (read.widget_preset["subset_size"], read.widget_preset["step_size"],
            read.widget_preset["search_range"]) == (201, 200, 1)
    assert read.issues == ()
    assert _keys(read.widget_issues) == ["subset_size", "step_size", "search_range"]
    assert {issue.kind for issue in read.widget_issues} == {saved_settings.KIND_RANGE}
    assert read.widget_issues[0].line == tr(
        "・{label} {value} は範囲（{low}〜{high}）の外です。{used} にしました。"
    ).format(label=tr("［{field}］").format(field=field_name_for_message("サブセット:")),
             value="300", low="9", high="201", used="201")
    assert read.widget_notice_issues == read.widget_issues


def test_widget_notice_uses_the_values_the_fields_hold():
    progressive = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
                   "refine_search_radii": [4, 8, 12]}
    preset = dict(_valid(), subset_size=300, progressive_subset=progressive)
    read = read_saved_settings(preset, fallback=_valid())
    # The analysis raises the start size above 300; the fields above 201.
    assert read.engine_preset["progressive_subset"]["start_subset_size"] == 303
    assert read.widget_preset["progressive_subset"]["start_subset_size"] == 203
    engine_line = next(issue for issue in read.issues
                       if issue.key == "progressive_subset.start_subset_size")
    widget_line = next(issue for issue in read.widget_notice_issues
                       if issue.key == "progressive_subset.start_subset_size")
    assert "303" in engine_line.line and "203" in widget_line.line
    assert _keys(read.widget_notice_issues) == [
        "subset_size", "progressive_subset.start_subset_size"]


def test_rounded_numbers_are_named():
    read = read_saved_settings(dict(_valid(), search_range=21.7))
    assert read.engine_preset["search_range"] == 22
    assert [(issue.key, issue.kind) for issue in read.issues] == [
        ("search_range", saved_settings.KIND_RULE)]
    assert "21.7" in read.issues[0].line and "22" in read.issues[0].line


@pytest.mark.parametrize("changes", [
    {"subset_size": 20},
    {"tf_hampel_window": 8},
    {"tf_median_window": 6},
    {"strain_window": 4},
    {"strain_window": 0},
    {"subset_size": 21.0},
    {"step_size": "10"},
    {"frame_end": -5},
    {"update_reference": 0},
    {"progressive_subset": {"enabled": False, "start_subset_size": 34,
                            "subset_step": 3, "refine_search_radii": [8, 4, 2]}},
    {"ref_custom_enabled": False, "ref_start": 5, "ref_end": 0},
    {"ref_custom_enabled": False, "ref_start": "x"},
    {"method": "TplMatch", "n_elements_x": 2},
    {"mudic_seed": "many"},
    {"overlay_colormap": 5, "draw_style": None, "subset_pins": "x",
     "subset_active_pin": "x", "strain_measure": [1]},
    {"analysis_input": "other"},
    {"ref_source_path": 5},
    {"adaptive_reference": "x"},
    {"confidence_temporal_integration": {"schema_version": 9}},
    {"roi_enabled": False, "roi": "x"},
])
def test_silent_fixes_stay_silent(changes):
    read = read_saved_settings(dict(_valid(), **changes), fallback=_valid())
    assert read.issues == ()
    assert read.widget_notice_issues == ()


def test_checkbox_strings_are_not_truthy():
    read = read_saved_settings(dict(_valid(), update_reference="false"))
    assert "update_reference" not in read.engine_preset
    assert [(issue.key, issue.kind) for issue in read.issues] == [
        ("update_reference", saved_settings.KIND_UNREADABLE)]
    read = read_saved_settings(dict(_valid(), update_reference="false"),
                               fallback=_valid())
    assert read.engine_preset["update_reference"] is False
    assert read.issues[0].line.endswith(
        tr("・{label} の値「{value}」は読めません。代わりに {used} を使います。").format(
            label=tr("［{field}］").format(field=field_name_for_message("逐次参照更新")),
            value="false", used="OFF"))


def test_groups_turned_off():
    preset = dict(_valid(), roi_enabled=True, roi=[0, 0, "w"],
                  progressive_subset=5)
    read = read_saved_settings(preset, fallback=_valid())
    assert read.engine_preset["roi_enabled"] is False
    assert read.engine_preset["roi"] == [0, 0, 640, 480]
    assert read.engine_preset["progressive_subset"]["enabled"] is False
    assert [(issue.key, issue.kind) for issue in read.issues] == [
        ("roi", saved_settings.KIND_GROUP),
        ("progressive_subset", saved_settings.KIND_GROUP)]
    on = dict(_valid()["confidence_temporal_integration"])
    on = dict(on, schema_version=9,
              parameters={"enabled": True, "window_frames": 5, "cutoff_hz": 2.0})
    read = read_saved_settings(dict(_valid(), confidence_temporal_integration=on))
    assert read.engine_preset["confidence_temporal_integration"]["parameters"][
        "enabled"] is False
    assert _keys(read.issues) == ["confidence_temporal_integration"]
    # ON without a window and cutoff keeps its own message at run time.
    unset = {"enabled": True, "window_frames": None, "cutoff_hz": None}
    read = read_saved_settings(dict(_valid(), confidence_temporal_integration=unset))
    assert read.issues == ()
    assert read.engine_preset["confidence_temporal_integration"] == unset


def test_radii_of_wrong_length_only_for_the_fields():
    progressive = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
                   "refine_search_radii": [4, 8]}
    fallback = dict(_valid(), progressive_subset=dict(
        _valid()["progressive_subset"], refine_search_radii=[5, 9, 13]))
    read = read_saved_settings(dict(_valid(), progressive_subset=progressive),
                               fallback=fallback)
    # The analysis takes any count of radii; the panel has three fields.
    assert read.engine_preset["progressive_subset"]["refine_search_radii"] == [4, 8]
    assert read.widget_preset["progressive_subset"]["refine_search_radii"] == [5, 9, 13]
    assert read.issues == ()
    assert [(issue.key, issue.kind) for issue in read.widget_issues] == [
        ("progressive_subset.refine_search_radii", saved_settings.KIND_UNREADABLE)]
    assert "[5, 9, 13]" in read.widget_issues[0].line


def test_batch_reads_without_frame_range_lines():
    preset = dict(_valid(), frame_start=10, frame_end=5, frame_step="x")
    read = read_saved_settings(preset, reject_hidden=True,
                               announce_frame_range=False)
    assert read.engine_preset["frame_end"] == 11
    assert "frame_step" not in read.engine_preset
    assert read.issues == ()
    read = read_saved_settings(preset)
    assert _keys(read.issues) == ["frame_end", "frame_step"]


def test_hidden_keys():
    preset = dict(_valid(), icgn_max_iter="many")
    read = read_saved_settings(preset)
    assert "icgn_max_iter" not in read.engine_preset and read.issues == ()
    with pytest.raises(SettingsFileRejected) as caught:
        read_saved_settings(preset, reject_hidden=True)
    assert "icgn_max_iter" in caught.value.guidance
    assert caught.value.guidance == tr(
        "画面にない項目「{name}」に使えない値が入っているため、この設定は読み込みませんでした。\n"
        "この項目を消すか、本ソフトウェアで保存し直してから読み込んでください。"
    ).format(name="icgn_max_iter")
    for key, value in (("icgn_fallback", "x"), ("rematch_outlier_epsilon", 0),
                       ("use_gpu", "yes"), ("n_workers", 1.5)):
        with pytest.raises(SettingsFileRejected):
            read_saved_settings(dict(_valid(), **{key: value}), reject_hidden=True)
    read = read_saved_settings(
        dict(_valid(), icgn_max_iter="20", icgn_fallback="parabola",
             rematch_outlier_epsilon=0.2), reject_hidden=True)
    assert read.engine_preset["icgn_max_iter"] == 20
    assert read.engine_preset["icgn_fallback"] == "parabola"


# ---------------------------------------------------------------------------
# The analysis check
# ---------------------------------------------------------------------------

def test_checked_parameters_names_the_key(monkeypatch):
    original = batch_panel.dic_parameters_from_preset

    def refuse_search_77(preset, **kwargs):
        if preset.get("search_range") == 77:
            raise ValueError("refused")
        return original(preset, **kwargs)

    monkeypatch.setattr(batch_panel, "dic_parameters_from_preset", refuse_search_77)
    params, checked, issues = checked_parameters(dict(_valid(), search_range=77))
    assert "search_range" not in checked and params.search_range == 15
    assert [(issue.key, issue.kind) for issue in issues] == [
        ("search_range", saved_settings.KIND_UNREADABLE)]
    # The value was read; the line says the analysis refuses it.
    assert issues[0].line == tr(
        "・{label} の値「{value}」は解析に使えません。代わりに {used} を使います。").format(
            label=tr("［{field}］").format(field=field_name_for_message("探索範囲:")),
            value="77", used="15")

    def refuse_hidden(preset, **kwargs):
        if preset.get("icgn_max_iter") == 5:
            raise ValueError("refused")
        return original(preset, **kwargs)

    monkeypatch.setattr(batch_panel, "dic_parameters_from_preset", refuse_hidden)
    _params, checked, issues = checked_parameters(dict(_valid(), icgn_max_iter=5))
    assert "icgn_max_iter" not in checked and issues == ()
    with pytest.raises(SettingsFileRejected) as caught:
        checked_parameters(dict(_valid(), icgn_max_iter=5), reject_hidden=True)
    assert "icgn_max_iter" in caught.value.guidance

    def refuse_together(preset, **kwargs):
        if "subset_size" in preset and "step_size" in preset:
            raise ValueError("refused")
        return original(preset, **kwargs)

    monkeypatch.setattr(batch_panel, "dic_parameters_from_preset", refuse_together)
    with pytest.raises(SettingsFileRejected) as caught:
        checked_parameters(_valid())
    assert caught.value.guidance == tr(
        "設定を確かめる途中で問題が起きたため、読み込みませんでした。\n"
        "［ヘルプ］メニューの［不具合報告・要望…］から、操作手順と表示内容を送ってください。"
    )


def test_checked_parameters_keeps_progressive_combinations():
    # A combination progressive analysis cannot run with is named when the
    # analysis starts, not refused on loading.
    progressive = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
                   "refine_search_radii": [4, 8, 12]}
    preset = dict(_valid(), global_motion_comp=True,
                  progressive_subset=progressive)
    _params, checked, issues = checked_parameters(preset)
    assert checked["progressive_subset"] == progressive and issues == ()


def test_progressive_values_of_another_type_are_read_silently():
    # 1 == True and 33.0 == 33 compare equal; the converted values must still
    # replace the saved ones, which the analysis refuses while it is on.
    saved = {"enabled": 1, "start_subset_size": 33.0, "subset_step": 4,
             "refine_search_radii": [4.0, 8.0, 12.0]}
    preset = dict(_valid(), progressive_subset=saved)
    for fallback in (None, _valid()):
        read = read_saved_settings(preset, fallback=fallback)
        assert read.issues == () and read.widget_notice_issues == ()
        for target in (read.engine_preset, read.widget_preset):
            value = target["progressive_subset"]
            assert value["enabled"] is True
            assert type(value["start_subset_size"]) is int
            assert value["start_subset_size"] == 33
            assert all(type(item) is int for item in value["refine_search_radii"])
            _params, checked, extra = checked_parameters(target)
            assert extra == ()
            assert checked["progressive_subset"]["enabled"] is True
    pins = read_saved_settings(dict(_valid(), subset_pins=[[2.0, 3]]))
    assert pins.engine_preset["subset_pins"] == [[2, 3]]
    assert type(pins.engine_preset["subset_pins"][0][0]) is int


def test_engine_preset_takes_the_limits_of_the_analysis():
    # The batch keeps values beyond the field ranges, except where the
    # analysis itself stops or turns the correction off.
    preset = dict(_valid(), correction_enabled=True, correction_window=20,
                  ref_custom_enabled=True, ref_start=-1, ref_end=-1, ref_step=0,
                  step_size=500)
    read = read_saved_settings(preset, fallback=None, reject_hidden=True,
                               announce_frame_range=False)
    engine = read.engine_preset
    assert (engine["correction_window"], engine["ref_start"],
            engine["ref_step"], engine["step_size"]) == (8, 0, 1, 500)
    assert [(issue.key, issue.kind) for issue in read.issues] == [
        ("ref_start", saved_settings.KIND_RANGE),
        ("ref_step", saved_settings.KIND_RANGE),
        ("correction_window", saved_settings.KIND_RANGE)]
    window_line = read.issues[-1].line
    assert "20" in window_line and "8" in window_line
    assert read_saved_settings(engine).issues == ()
    # An unused reference range is moved silently.
    off = read_saved_settings(dict(_valid(), ref_step=0))
    assert off.engine_preset["ref_step"] == 1 and off.issues == ()


@pytest.mark.parametrize("key", ["correction_window", "ref_start", "ref_step"])
def test_engine_preset_values_build_the_correction_and_reference(key):
    from src.core.correction import CorrectionParameters
    from src.core.reference_builder import ReferenceFrameConfig

    for value in _WILD:
        preset = dict(_valid(), correction_enabled=True,
                      ref_custom_enabled=True, **{key: value})
        engine = read_saved_settings(preset, reject_core=False).engine_preset
        CorrectionParameters(
            enabled=True,
            outlier_threshold=float(engine.get("correction_threshold", 2.0)),
            polyfit_window=int(engine.get("correction_window", 2)),
            polyfit_degree=int(engine.get("correction_degree", 2)),
            mode=str(engine.get("correction_mode", "outliers_only")))
        ReferenceFrameConfig.from_dict({
            "enabled": True, "use_range": True,
            "ref_start": int(engine.get("ref_start", 0)),
            "ref_end": int(engine.get("ref_end", -1)),
            "ref_step": int(engine.get("ref_step", 1))})


def test_roi_of_zero_size_is_not_read():
    read = read_saved_settings(dict(_valid(), roi_enabled=True, roi=[0, 0, 0, 0]),
                               fallback=_valid())
    assert read.engine_preset["roi_enabled"] is False
    assert [(issue.key, issue.kind) for issue in read.issues] == [
        ("roi", saved_settings.KIND_GROUP)]
    for roi in ([-1, 0, 10, 10], [0, 0, 10, 0]):
        assert _keys(read_saved_settings(
            dict(_valid(), roi_enabled=True, roi=roi)).issues) == ["roi"]
    off = read_saved_settings(dict(_valid(), roi=[0, 0, 0, 0]))
    assert "roi" not in off.engine_preset and off.issues == ()


_WILD = ("abc", None, [1], True, False, NAN, INF, -INF, -5, 0, 1, 2.5, 21.7,
         10 ** 9, -(10 ** 9), "", "21", {"a": 1}, 1e300)


def _all_keys():
    return ([spec.key for spec in FIELD_SPECS] + list(HIDDEN_KEYS)
            + ["roi", "progressive_subset", "confidence_temporal_integration",
               "ref_avg_enabled", "ref_avg_n_frames", "ref_avg_start_offset"])


def test_every_sanitized_preset_passes_the_engine():
    def _check(preset):
        for fallback in (None, _valid()):
            read = read_saved_settings(preset, fallback=fallback,
                                       reject_core=False)
            for target in (read.engine_preset, read.widget_preset):
                checked_parameters(target)

    for key in _all_keys():
        for value in _WILD:
            for method in ("muDIC", "TplMatch"):
                _check({**_valid(), "method": method, key: value})
    rng = random.Random(20261123)
    keys = _all_keys()
    for _ in range(200):
        preset = _valid()
        if rng.random() < 0.5:
            preset["method"] = "muDIC"
        for key in rng.sample(keys, rng.randint(1, 8)):
            preset[key] = rng.choice(_WILD)
        if rng.random() < 0.3:
            preset["progressive_subset"] = {
                "enabled": rng.choice((True, False, "x")),
                "start_subset_size": rng.choice(_WILD),
                "subset_step": rng.choice(_WILD),
                "refine_search_radii": rng.choice(
                    ([4, 8, 12], [1], [3, 2, 1], "x", [NAN, 1, 2], [])),
            }
        _check(preset)


# ---------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------

def test_notice_shows_ten_lines_and_counts_the_rest():
    issues = [SettingIssue(key=f"k{i}", kind="range", line=f"line {i}",
                           interprets_results=False) for i in range(12)]
    text = settings_issue_notice(issues)
    lines = text.split("\n")
    assert lines[:2] == tr(
        "保存されていた値のうち、次の{n}項目は使えませんでした。\n"
        "項目ごとに、理由と代わりに使う値を示します。").format(n=12).split("\n")
    assert lines[2:12] == [f"line {i}" for i in range(10)]
    assert lines[12] == tr("ほか{n}項目").format(n=2)
    assert len(lines) == 13
    project = settings_issue_notice(issues[:3], PROJECT_HEADER)
    assert project.split("\n")[:2] == tr(
        "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。\n"
        "表示中の結果は、解析したときの設定のまま表示します。").format(n=3).split("\n")
    assert len(project.split("\n")) == 5
    assert settings_issue_notice([]) == ""


@pytest.mark.parametrize("language", ["ja", "en", "fr"])
def test_issue_lines_hide_internal_names(monkeypatch, language):
    monkeypatch.setattr(i18n, "_LANG", language)
    preset = _messy()
    preset.update({"method": "muDIC", "n_elements_x": "x", "ref_custom_enabled": True,
                   "ref_source_mode": "cloud", "correction_degree": 5,
                   "icgn_shape": "cubic", "gpu_execution_mode": "tpu",
                   "mudic_tol": 1.0, "disp_reg_lambda": -1.0})
    read = read_saved_settings(preset, fallback=_valid())
    lines = [issue.line for issue in
             read.issues + read.widget_issues + read.widget_notice_issues]
    lines.append(settings_issue_notice(read.issues))
    lines.append(settings_issue_notice(read.issues, PROJECT_HEADER))
    assert len(read.widget_notice_issues) >= 10
    internal = [key for key in _all_keys() if "_" in key] + [
        "int", "float", "ValueError", "TypeError", "None"]
    for line in lines:
        assert not re.search(r"\{[a-z_]+\}", line), line
        for name in internal:
            assert not re.search(rf"(?<!\w){re.escape(name)}(?!\w)",
                                 line), (name, line)
        if language != "ja":
            assert not re.search(r"[぀-ヿ一-鿿［］]", line), line


def test_field_names_drop_the_colon_in_english_and_french(monkeypatch):
    assert field_name_for_message("サブセット:") == "サブセット:"
    monkeypatch.setattr(i18n, "_LANG", "en")
    assert field_name_for_message("サブセット:") == EN["サブセット:"].rstrip(":")
    monkeypatch.setattr(i18n, "_LANG", "fr")
    assert field_name_for_message("サブセット:") == FR["サブセット:"].rstrip(":  ")
    assert not field_name_for_message("サブセット:").endswith((" ", ":"))


# ---------------------------------------------------------------------------
# The table and the fields of the main window
# ---------------------------------------------------------------------------

_WIDGETS = {
    "method": "_combo_method",
    "gpu_execution_mode": "_combo_gpu_execution",
    "subset_size": "_spin_subset",
    "step_size": "_spin_step",
    "search_range": "_spin_search",
    "update_reference": "_chk_update_ref",
    "global_motion_comp": "_chk_global_motion",
    "fixed_reference_carryover": "_chk_carryover",
    "displacement_smoothing_sigma": "_spin_disp_smooth",
    "strain_window": "_spin_strain_window",
    "disp_reg_enabled": "_chk_disp_reg",
    "disp_reg_lambda": "_spin_disp_reg_lambda",
    "preprocess_static_layer": "_chk_ghost",
    "subpixel_method": "_combo_subpixel",
    "icgn_interp": "_combo_icgn_interp",
    "icgn_shape": "_combo_icgn_shape",
    "strain_source": "_combo_strain_source",
    "n_elements_x": "_spin_n_elx",
    "n_elements_y": "_spin_n_ely",
    "b_spline_order": "_spin_bspline",
    "mudic_seed": "_spin_seed",
    "mudic_tol": "_spin_mudic_tol",
    "mudic_max_iter": "_spin_mudic_max_iter",
    "frame_start": "_spin_frame_start",
    "frame_end": "_spin_frame_end",
    "frame_step": "_spin_frame_step",
    "fps": "_spin_fps",
    "scale_mm_per_px": "_spin_scale",
    "roi_enabled": "_chk_roi",
    "ref_custom_enabled": "_chk_ref_avg",
    "ref_source_mode": "_combo_ref_source",
    "ref_start": "_spin_ref_start",
    "ref_end": "_spin_ref_end",
    "ref_step": "_spin_ref_step",
    "correction_enabled": "_chk_correction",
    "correction_threshold": "_spin_corr_threshold",
    "correction_window": "_spin_corr_window",
    "correction_degree": "_combo_corr_degree",
    "correction_mode": "_combo_corr_mode",
    "incompressibility_enabled": "_chk_incompressibility",
    "incompressibility_formula": "_combo_incomp_formula",
    "tf_hampel_on": "_chk_tf_hampel",
    "tf_hampel_window": "_spin_tf_hampel_w",
    "tf_hampel_n_sigma": "_spin_tf_hampel_n",
    "tf_median_on": "_chk_tf_median",
    "tf_median_window": "_spin_tf_median_w",
    "tf_ma_on": "_chk_tf_ma",
    "tf_ma_window": "_spin_tf_ma_w",
    "tf_lp_on": "_chk_tf_lp",
    "tf_lp_hz": "_spin_tf_lp_hz",
    "tf_apply_on_output": "_chk_tf_apply_output",
}


def _form_label(widget):
    from PySide6.QtWidgets import QFormLayout

    parent = widget.parentWidget()
    while parent is not None:
        layout = parent.layout()
        forms = [layout] if isinstance(layout, QFormLayout) else []
        forms += [child for child in parent.findChildren(QFormLayout)]
        for form in forms:
            label = form.labelForField(widget)
            if label is not None:
                return label.text()
        parent = parent.parentWidget()
    return None


def test_table_matches_the_widgets(main_window):
    from PySide6.QtWidgets import QAbstractButton, QComboBox
    from src.gui.widgets import SnapSpinBox

    window = main_window
    assert {spec.key for spec in FIELD_SPECS if spec.label} == set(_WIDGETS)
    for spec in FIELD_SPECS:
        if not spec.label:
            continue
        widget = getattr(window, _WIDGETS[spec.key])
        for text in (spec.label, spec.group, *(t for _v, t in spec.choices),
                     *(t for _v, t in spec.shown)):
            if text:
                assert text in EN and text in FR, text
        if isinstance(widget, QAbstractButton):
            assert spec.kind == "bool", spec.key
            assert widget.text() == tr(spec.label), spec.key
            continue
        if not spec.key.startswith("tf_"):
            assert _form_label(widget) == tr(spec.label), spec.key
        if isinstance(widget, QComboBox):
            values = [widget.itemData(i) for i in range(widget.count())]
            table = [value for value, _text in spec.choices]
            if spec.key == "method":
                # muDIC is offered in the research profile only.
                table.remove("OpticalFlow")
                assert values == table[:len(values)], spec.key
                continue
            assert values == table, spec.key
            texts = [widget.itemText(i) for i in range(widget.count())]
            if spec.key != "method":
                assert texts == [tr(text) for _v, text in spec.choices], spec.key
            continue
        assert widget.minimum() == pytest.approx(spec.low), spec.key
        if spec.high is not None:
            assert widget.maximum() == pytest.approx(spec.high), spec.key
        if isinstance(widget, SnapSpinBox):
            assert widget.parity() == spec.parity, spec.key
        for special, text in spec.shown:
            assert widget.minimum() == special and widget.specialValueText() == tr(text)

    panel = window._progressive_subset_panel
    by_key = {spec.key: spec for spec in PROGRESSIVE_SPECS}
    assert panel.enabled_checkbox.text() == tr(by_key["enabled"].label)
    assert panel.title() == tr(by_key["enabled"].group)
    for key, widget in (("start_subset_size", panel.start_subset_spin),
                        ("subset_step", panel.subset_step_spin)):
        spec = by_key[key]
        assert (widget.minimum(), widget.maximum(), widget.parity()) == (
            spec.low, spec.high, spec.parity)
        assert _form_label(widget) == tr(spec.label)
    assert tuple(spin.maximum() for spin in panel.radius_spins) == PROGRESSIVE_RADIUS_MAXIMA
    assert all(spin.minimum() == 1 for spin in panel.radius_spins)
    assert _form_label(panel.radius_spins[0].parentWidget()) == tr(
        by_key["refine_search_radii"].label)

    known = ({spec.key for spec in FIELD_SPECS} | set(SPECIAL_KEYS)
             | set(DISPLAY_KEYS) | set(PASSED_KEYS))
    assert set(window._preset_dict()) <= known
    # The saved form of the current fields reads back unchanged.
    preset = window._preset_dict()
    read = read_saved_settings(preset, fallback=preset)
    assert read.widget_preset == preset and read.widget_notice_issues == ()
