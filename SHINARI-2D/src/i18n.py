"""Text lookup for the interface languages, using Japanese source strings as keys.

The GUI loads its saved language before building the interface. A language
change from the settings menu takes effect after restarting the application.
Translate labels when building or updating widgets, after the language is set;
a string translated during module import will not change with later settings.

``tr()`` returns the source string when Japanese is active. English uses the
English catalog. French uses the French catalog and falls back to the English
one for a missing key, so that no Japanese appears on a French screen. A key
missing from every catalog of the language returns the source string.
This module has no Qt dependency.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping, TypeVar

from src.i18n_catalog import EN as _EN
from src.i18n_catalog_fr import FR as _FR

_T = TypeVar("_T")

# Installation root used for configuration files and application restart.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_PREF_PATH: Path = REPO_ROOT / "config" / "app_preferences.json"

SUPPORTED: tuple[str, ...] = ("ja", "en", "fr")
_DEFAULT = "ja"

# Catalogs searched in order for each language other than Japanese. A key
# missing from all of them returns the Japanese source.
_CATALOGS: dict[str, tuple[Mapping[str, str], ...]] = {
    "en": (_EN,),
    "fr": (_FR, _EN),
}

# Active language for tr(); application startup loads the saved preference.
_LANG = _DEFAULT


def set_language(lang: str) -> None:
    """Set the language for subsequent translations; unknown values use Japanese.

    This does not save a preference or update existing widget text.
    """
    global _LANG
    _LANG = lang if lang in SUPPORTED else _DEFAULT


def get_language() -> str:
    """Return the current active language ("ja", "en" or "fr")."""
    return _LANG


def tr(s: str) -> str:
    """Translate the Japanese source s to the active language.

    Returns the first translation found in the language's catalogs (French
    falls back to English); otherwise returns s unchanged, as it does when the
    active language is Japanese. Format values after translation, as in
    ``tr("... {x} ...").format(x=...)``, so the template remains the catalog key.
    """
    for catalog in _CATALOGS.get(_LANG, ()):
        text = catalog.get(s)
        if text is not None:
            return text
    return s


def by_language(ja: _T, en: _T, fr: _T) -> _T:
    """Return the value for the active language.

    For the few texts that do not go through tr(), such as menu entries that
    name the analysis modes. Every language is given explicitly.
    """
    if _LANG == "en":
        return en
    if _LANG == "fr":
        return fr
    return ja


def join_items(items) -> str:
    """Join translated list items into one line, skipping empty items.

    Japanese uses the ideographic comma. English uses "; " because an item may
    itself contain a comma, and starts each item in lower case; a first word
    written in capitals, such as ZNCC or IC-GN, keeps its case. French does the
    same with a no-break space before the semicolon.
    """
    parts = [str(item) for item in items if item]
    if _LANG == "en":
        return "; ".join(_lower_first_word(part) for part in parts)
    if _LANG == "fr":
        return "\u00a0; ".join(_lower_first_word(part) for part in parts)
    return "\u3001".join(parts)


def _lower_first_word(text: str) -> str:
    """Lower-case the first letter when the first word is an ordinary capitalized word."""
    first = text.split(" ", 1)[0]
    if first[:1].isupper() and (len(first) == 1 or first[1:].islower()):
        return text[:1].lower() + text[1:]
    return text


def load_preference() -> str:
    """Read the saved language; use Japanese for missing or invalid preferences."""
    try:
        data = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        lang = data.get("language", _DEFAULT) if isinstance(data, dict) else _DEFAULT
    except (OSError, ValueError):
        lang = _DEFAULT
    return lang if lang in SUPPORTED else _DEFAULT


def save_preference(lang: str) -> None:
    """Write the language preference to a temporary file, then replace the JSON file.

    Existing keys are preserved. An unreadable or invalid existing file
    raises an error and is left unchanged. A missing file is created.
    The setting is stored in config/app_preferences.json of this installation
    and is not shared with copies extracted to other folders.
    """
    lang = lang if lang in SUPPORTED else _DEFAULT
    _PREF_PATH.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    try:
        loaded = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("preferences must be a JSON object")
        data = loaded
    except FileNotFoundError:
        data = {}
    data["language"] = lang
    import tempfile
    fd, temp_name = tempfile.mkstemp(dir=_PREF_PATH.parent, prefix=".app_preferences_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(temp_name, _PREF_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
