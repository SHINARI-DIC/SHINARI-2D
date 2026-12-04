"""標準解析・研究モードの表示区分と、機能の可視性を管理する。

表示区分はアプリ設定に保存し、解析条件、プリセット、プロジェクトとは分ける。
このモジュールは解析条件の値を変更しない。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import FrozenSet, Mapping, Optional, Union

from src.i18n import REPO_ROOT


class UiProfile(str, Enum):
    """画面機能の区分。standard は標準解析、research は Lab Mode に対応する。"""

    STANDARD = "standard"
    RESEARCH = "research"


class UiFeature(str, Enum):
    """研究モードで表示する機能の識別子。"""

    PROGRESSIVE_SUBSET = "progressive_subset"
    CONFIDENCE_TEMPORAL_INTEGRATION = "confidence_temporal_integration"
    ADVANCED_OPTIMIZATION = "advanced_optimization"
    ADVANCED_TRACKING = "advanced_tracking"
    GHOST_REMOVAL = "ghost_removal"
    DISPLACEMENT_SMOOTHING = "displacement_smoothing"
    INCOMPRESSIBILITY = "incompressibility"
    ALTERNATIVE_DIC_METHODS = "alternative_dic_methods"
    ICGN_AFFINE_STRAIN = "icgn_affine_strain"

    # 旧API名との互換用別名。保存する文字列は同じ。
    PROGRESSIVE_SUBSET_ADVANCED = "progressive_subset"
    CONFIDENCE_TEMPORAL_INTEGRATION_ADVANCED = (
        "confidence_temporal_integration"
    )


DEFAULT_UI_PROFILE = UiProfile.STANDARD
PREFERENCE_KEY = "ui_profile"
_PREF_PATH = REPO_ROOT / "config" / "app_preferences.json"

FEATURE_PROFILE_REGISTRY: Mapping[UiFeature, FrozenSet[UiProfile]] = (
    MappingProxyType({
        UiFeature.PROGRESSIVE_SUBSET: frozenset({UiProfile.RESEARCH}),
        UiFeature.CONFIDENCE_TEMPORAL_INTEGRATION: frozenset({
            UiProfile.RESEARCH,
        }),
        UiFeature.ADVANCED_OPTIMIZATION: frozenset({UiProfile.RESEARCH}),
        UiFeature.ADVANCED_TRACKING: frozenset({UiProfile.RESEARCH}),
        UiFeature.GHOST_REMOVAL: frozenset({UiProfile.RESEARCH}),
        UiFeature.DISPLACEMENT_SMOOTHING: frozenset({UiProfile.RESEARCH}),
        UiFeature.INCOMPRESSIBILITY: frozenset({UiProfile.RESEARCH}),
        UiFeature.ALTERNATIVE_DIC_METHODS: frozenset({UiProfile.RESEARCH}),
        UiFeature.ICGN_AFFINE_STRAIN: frozenset({UiProfile.RESEARCH}),
    })
)


@dataclass(frozen=True)
class UiProfilePolicy:
    """一つの表示区分に対する、研究機能の可視性判定。"""

    profile: UiProfile = DEFAULT_UI_PROFILE

    def is_visible(self, feature: Union[UiFeature, str]) -> bool:
        """登録済み機能を表示できる場合だけ ``True`` を返す。"""

        try:
            feature_id = (
                feature if isinstance(feature, UiFeature) else UiFeature(str(feature))
            )
        except (TypeError, ValueError):
            return False
        return self.profile in FEATURE_PROFILE_REGISTRY.get(
            feature_id, frozenset(),
        )


def normalize_ui_profile(value: object) -> UiProfile:
    """保存値を表示区分へ変換し、未知値は標準解析へ戻す。"""

    if isinstance(value, UiProfile):
        return value
    try:
        return UiProfile(str(value))
    except (TypeError, ValueError):
        return DEFAULT_UI_PROFILE


def load_ui_profile(path: Optional[Union[str, Path]] = None) -> UiProfile:
    """アプリ設定から表示区分を読む。欠損・破損時は標準解析にする。"""

    pref_path = Path(path) if path is not None else _PREF_PATH
    try:
        loaded = json.loads(pref_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return DEFAULT_UI_PROFILE
    if not isinstance(loaded, dict):
        return DEFAULT_UI_PROFILE
    return normalize_ui_profile(loaded.get(PREFERENCE_KEY))


def has_saved_ui_profile(path: Optional[Union[str, Path]] = None) -> bool:
    """Distinguish an explicitly selected mode from the default fallback."""
    pref_path = Path(path) if path is not None else _PREF_PATH
    try:
        loaded = json.loads(pref_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    value = loaded.get(PREFERENCE_KEY) if isinstance(loaded, dict) else None
    return isinstance(value, str) and value in {profile.value for profile in UiProfile}


def save_ui_profile(
    profile: Union[UiProfile, str],
    path: Optional[Union[str, Path]] = None,
) -> None:
    """表示区分を更新し、一時ファイルから設定ファイルへ置き換える。

    既存のJSONオブジェクトを読めた場合は、他のキーを保持する。
    欠損時だけ新規作成し、既存内容を解釈できない場合は保存を中止する。
    """

    try:
        normalized = (
            profile if isinstance(profile, UiProfile) else UiProfile(str(profile))
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown UI profile: {profile!r}") from exc

    pref_path = Path(path) if path is not None else _PREF_PATH
    data = {}
    try:
        loaded = json.loads(pref_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("preferences must be a JSON object")
        data = loaded
    except FileNotFoundError:
        data = {}
    data[PREFERENCE_KEY] = normalized.value

    pref_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=str(pref_path.parent),
        prefix=f".{pref_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(temp_name, pref_path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def load_ui_profile_policy(
    path: Optional[Union[str, Path]] = None,
) -> UiProfilePolicy:
    """保存済み表示区分に対応する方針を返す。"""

    return UiProfilePolicy(load_ui_profile(path))
