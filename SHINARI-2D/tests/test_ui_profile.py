"""表示区分の可視性とアプリ設定の読込み・保存を検証する。"""

from __future__ import annotations

import json
from dataclasses import fields

import pytest

from src.gui import ui_profile
from src.gui.ui_profile import (
    DEFAULT_UI_PROFILE,
    FEATURE_PROFILE_REGISTRY,
    PREFERENCE_KEY,
    UiFeature,
    UiProfile,
    UiProfilePolicy,
    load_ui_profile,
    load_ui_profile_policy,
    has_saved_ui_profile,
    save_ui_profile,
)


def test_default_is_standard_and_research_features_are_fail_closed() -> None:
    assert DEFAULT_UI_PROFILE is UiProfile.STANDARD
    standard = UiProfilePolicy(UiProfile.STANDARD)
    research = UiProfilePolicy(UiProfile.RESEARCH)
    for feature in UiFeature:
        assert standard.is_visible(feature) is False
        assert research.is_visible(feature) is True
    assert standard.is_visible("future_unknown_feature") is False


def test_registry_contains_visibility_only() -> None:
    assert set(FEATURE_PROFILE_REGISTRY) == set(UiFeature)
    assert [field.name for field in fields(UiProfilePolicy)] == ["profile"]
    assert set(FEATURE_PROFILE_REGISTRY) == {
        UiFeature.PROGRESSIVE_SUBSET,
        UiFeature.CONFIDENCE_TEMPORAL_INTEGRATION,
        UiFeature.ADVANCED_OPTIMIZATION,
        UiFeature.ADVANCED_TRACKING,
        UiFeature.GHOST_REMOVAL,
        UiFeature.DISPLACEMENT_SMOOTHING,
        UiFeature.INCOMPRESSIBILITY,
        UiFeature.ALTERNATIVE_DIC_METHODS,
        UiFeature.ICGN_AFFINE_STRAIN,
    }


@pytest.mark.parametrize(
    "content",
    [None, "not-json", "[]", '{"ui_profile": "unknown"}', "{}"],
)
def test_invalid_preference_falls_back_to_standard(tmp_path, content) -> None:
    pref = tmp_path / "config" / "app_preferences.json"
    if content is not None:
        pref.parent.mkdir(parents=True)
        pref.write_text(content, encoding="utf-8")
    assert load_ui_profile(pref) is UiProfile.STANDARD
    assert load_ui_profile_policy(pref) == UiProfilePolicy(UiProfile.STANDARD)
    assert not has_saved_ui_profile(pref)


@pytest.mark.parametrize("value", [None, [], {}, 1, True, "unknown"])
def test_only_valid_explicit_profile_counts_as_a_choice(tmp_path, value) -> None:
    pref = tmp_path / "app_preferences.json"
    pref.write_text(json.dumps({PREFERENCE_KEY: value}), encoding="utf-8")
    assert not has_saved_ui_profile(pref)


def test_save_roundtrip_preserves_other_preferences(tmp_path) -> None:
    pref = tmp_path / "config" / "app_preferences.json"
    pref.parent.mkdir(parents=True)
    original = {
        "language": "en",
        "theme": "dark_green",
        "layout": {"main_split": [420, 920]},
        "subset_size": 33,
    }
    pref.write_text(json.dumps(original), encoding="utf-8")
    save_ui_profile(UiProfile.RESEARCH, pref)
    stored = json.loads(pref.read_text(encoding="utf-8"))
    assert stored == {**original, PREFERENCE_KEY: "research"}
    assert load_ui_profile(pref) is UiProfile.RESEARCH


def test_invalid_save_is_atomic(tmp_path) -> None:
    pref = tmp_path / "app_preferences.json"
    original = '{"language": "ja"}'
    pref.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown UI profile"):
        save_ui_profile({"profile": "research"}, pref)
    assert pref.read_text(encoding="utf-8") == original

    def fail_replace(_source, _target):
        raise OSError("simulated replace failure")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ui_profile.os, "replace", fail_replace)
    try:
        with pytest.raises(OSError, match="simulated replace failure"):
            save_ui_profile(UiProfile.RESEARCH, pref)
    finally:
        monkeypatch.undo()
    assert pref.read_text(encoding="utf-8") == original
    assert not list(pref.parent.glob(f".{pref.name}.*.tmp"))
