"""UI color roles, style-sheet helpers, and saved theme preferences.

The application reads the saved theme when building the interface at startup.
Themes supply named colors for shared styles and optional accents for sidebar
sections. This module has no Qt dependency.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, fields
from html import escape
from pathlib import Path
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Theme and language preferences share config/app_preferences.json.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PREF_PATH = REPO_ROOT / "config" / "app_preferences.json"

DEFAULT_THEME_ID = "dark_blue"


# ------------------------------------------------------------------
# Theme definitions
# ------------------------------------------------------------------

@dataclass(frozen=True)
class Theme:
    """Named UI colors shared by style sheets and inline styles.

    Roles describe uses such as backgrounds, text, and status indicators;
    each theme supplies the corresponding colors.
    """

    id: str
    dark: bool

    # --- Background ---
    bg_base: str        # app outermost shell
    bg_panel: str       # panel / group box
    bg_elevated: str    # button / input field
    bg_pressed: str     # pressed state / status bar / playback bar
    bg_hover: str       # hover
    bg_tab: str         # unselected tab
    bg_alt: str         # bottom tab / table alternating row color
    bg_splitter: str    # splitter divider
    viewport_bg: str    # image viewport background

    # --- Border ---
    border: str         # base border
    border_input: str   # input field border

    # --- Text ---
    text_bright: str    # strongest emphasis
    text_primary: str   # standard
    text_label: str     # QLabel default
    text_tab: str       # tab / table
    text_status: str    # status bar
    text_muted: str     # supplementary description
    text_disabled: str  # disabled
    on_accent: str      # text on top of the accent background

    # --- Accent ---
    accent: str          # primary accent
    accent_hover: str    # PrimaryButton hover
    accent_pressed: str  # PrimaryButton pressed
    accent_dim: str      # subdued use such as pressed border
    accent_bright: str   # title / hover border / handle
    accent_bright2: str  # slider hover
    accent_soft: str     # light emphasis such as reference SNR display
    accent_pale: str     # even lighter status display
    spin_hover: str      # spin button hover

    # --- Status ---
    status_ok: str            # success
    status_ok_bright: str     # success, bright
    status_warn: str          # warning
    status_error: str         # error
    status_error_bright: str  # error, bright
    status_info: str          # info

    # --- Special ---
    overlay_dim_rgba: str    # busy-overlay background

    # Image overlays keep the same contrast across UI themes.
    marker_quality_unavailable: str = "#FF40D0"  # magenta; no pointwise quality score
    marker_outline: str = "#000000"             # cross outline over bright image pixels

    # --- Optional per-section accents ---
    # keys: imaging / input / dic / opt / run / help / batch
    section_accents: Optional[Dict[str, str]] = None

    def accent_for(self, section: str) -> str:
        """Return a section color, falling back to accent_bright if unspecified."""
        if self.section_accents:
            return self.section_accents.get(section, self.accent_bright)
        return self.accent_bright


_DARK_BLUE = Theme(
    id="dark_blue", dark=True,
    bg_base="#121212", bg_panel="#1E1E1E", bg_elevated="#2D2D2D",
    bg_pressed="#1A1A1A", bg_hover="#383838", bg_tab="#2A2A2A",
    bg_alt="#252525", bg_splitter="#3d3d3d", viewport_bg="#000000",
    border="#333333", border_input="#444444",
    text_bright="#FFFFFF", text_primary="#E0E0E0", text_label="#CCCCCC",
    text_tab="#DDDDDD", text_status="#AAAAAA", text_muted="#888888",
    text_disabled="#666666", on_accent="white",
    accent="#0078D4", accent_hover="#1084D8", accent_pressed="#006CBE",
    accent_dim="#3A90C8", accent_bright="#4DB8FF", accent_bright2="#6DCCFF",
    accent_soft="#88D0FF", accent_pale="#cde0ff", spin_hover="#4A5A66",
    status_ok="#16a34a", status_ok_bright="#3FBF5F",
    status_warn="#d97706", status_error="#c62828",
    status_error_bright="#FF6B6B", status_info="#2563eb",
    overlay_dim_rgba="rgba(10, 10, 10, 180)",
)

_LIGHT = Theme(
    id="light", dark=False,
    bg_base="#F2F3F5", bg_panel="#FAFAFB", bg_elevated="#FFFFFF",
    bg_pressed="#E3E5E8", bg_hover="#E8ECF0", bg_tab="#E2E4E8",
    bg_alt="#ECEEF1", bg_splitter="#C8CCD2", viewport_bg="#D9DCE0",
    border="#C9CDD3", border_input="#B8BDC6",
    text_bright="#101214", text_primary="#24292F", text_label="#33383F",
    text_tab="#3A3F46", text_status="#5A6068", text_muted="#6E747C",
    text_disabled="#A6ACB5", on_accent="white",
    accent="#0078D4", accent_hover="#1084D8", accent_pressed="#005FA8",
    accent_dim="#3A90C8", accent_bright="#1B7FD4", accent_bright2="#3E96DE",
    accent_soft="#2B86CC", accent_pale="#2F6BAA", spin_hover="#D7E5F2",
    status_ok="#1E8E4A", status_ok_bright="#2FA35C",
    status_warn="#C56A00", status_error="#C03434",
    status_error_bright="#D84545", status_info="#2563eb",
    overlay_dim_rgba="rgba(245, 246, 248, 190)",
)

#: Registered themes in menu order; display names are in THEME_LABELS.
THEMES: Dict[str, Theme] = {
    t.id: t for t in (_DARK_BLUE, _LIGHT)
}

#: Menu display names (tr() is applied on the GUI side; these are the Japanese
#: source strings).
THEME_LABELS: Dict[str, str] = {
    "dark_blue":  "ダークブルー（標準）",
    "light":      "ライト",
}


# ------------------------------------------------------------------
# Current theme, selected when the application starts
# ------------------------------------------------------------------

_current: Theme = THEMES[DEFAULT_THEME_ID]


def set_theme(theme_id: str) -> None:
    """Select a theme, falling back to the default for an unknown ID."""
    global _current
    _current = THEMES.get(str(theme_id), THEMES[DEFAULT_THEME_ID])


def current_theme() -> Theme:
    return _current


def c(role: str) -> str:
    """Return the current theme's color for a role (a short helper for inline styles).

    Example: ``label.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")``
    """
    return getattr(_current, role)


# ------------------------------------------------------------------
# Persistence (the "theme" key of config/app_preferences.json)
# ------------------------------------------------------------------

def load_theme_preference() -> str:
    """Read the saved theme, with a default for read/JSON errors or unknown IDs."""
    try:
        d = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_THEME_ID
    # Valid JSON that is not an object (a list, null, a number) has no theme.
    if not isinstance(d, dict):
        return DEFAULT_THEME_ID
    tid = str(d.get("theme", DEFAULT_THEME_ID))
    return tid if tid in THEMES else DEFAULT_THEME_ID


def save_theme_preference(theme_id: str) -> None:
    """Save the theme, preserving other keys from an existing JSON object.

    Write a temporary file beside the preferences file, then replace it.
    """
    data: Dict = {}
    try:
        data = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("preferences must be a JSON object")
    except FileNotFoundError:
        data = {}
    data["theme"] = str(theme_id)
    _PREF_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(_PREF_PATH.parent), prefix=".app_preferences_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, _PREF_PATH)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------
# QSS rendering
# ------------------------------------------------------------------

def qss_tokens(theme: Optional[Theme] = None) -> Dict[str, str]:
    """Map ``__FIELD__`` tokens to the theme's string fields."""
    t = theme or _current
    out: Dict[str, str] = {}
    for f in fields(Theme):
        if f.type == "str" or isinstance(getattr(t, f.name), str):
            out[f"__{f.name.upper()}__"] = getattr(t, f.name)
    return out


def render_qss(template: str, theme: Optional[Theme] = None) -> str:
    """Substitute known theme tokens, leaving unmatched text unchanged."""
    qss = template
    for token, value in qss_tokens(theme).items():
        qss = qss.replace(token, value)
    return qss


# Sidebar tab section keys (must match the tab construction order)
SECTION_KEYS: Tuple[str, ...] = ("imaging", "input", "dic", "opt", "run", "help")


def lighten(hex_color: str, factor: float = 0.2) -> str:
    """Mix #RGB or #RRGGBB channels toward white; factor must be in [0, 1]."""
    s = hex_color.lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    try:
        r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return hex_color
    mix = lambda v: int(round(v + (255 - v) * factor))  # noqa: E731
    return f"#{mix(r):02X}{mix(g):02X}{mix(b):02X}"


def darken(hex_color: str, factor: float = 0.2) -> str:
    """Mix #RGB or #RRGGBB channels toward black; factor must be in [0, 1]."""
    s = hex_color.lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    try:
        r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return hex_color
    mix = lambda v: int(round(v * (1.0 - factor)))  # noqa: E731
    return f"#{mix(r):02X}{mix(g):02X}{mix(b):02X}"


def section_accent_qss(section: str, theme: Optional[Theme] = None) -> str:
    """Return section-specific QSS for a tab's scroll wrapper.

    Return an empty string when the theme has no section accents. The
    selectors below recolor supported controls; widget-level styles can
    override these rules.
    """
    t = theme or _current
    if not t.section_accents:
        return ""
    a = t.accent_for(section)
    return (
        f"QGroupBox::title {{ color: {a}; }}\n"
        f"QPushButton#PrimaryButton {{ background-color: {a}; color: {t.bg_base}; "
        f"font-weight: bold; border: None; }}\n"
        f"QPushButton#PrimaryButton:hover {{ background-color: {lighten(a, 0.18)}; }}\n"
        f"QPushButton#PrimaryButton:pressed {{ background-color: {darken(a, 0.18)}; }}\n"
        f"QPushButton:hover {{ border-color: {a}; }}\n"
        f"QPushButton:pressed {{ border-color: {darken(a, 0.25)}; }}\n"
        f"QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {a}; }}\n"
        f"QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit "
        f"{{ selection-background-color: {a}; }}\n"
        f"QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed, "
        f"QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed "
        f"{{ background-color: {a}; }}\n"
        f"QProgressBar::chunk {{ background-color: {a}; }}\n"
        f"QSlider::handle:horizontal {{ background: {a}; }}\n"
        f"QSlider::handle:horizontal:hover {{ background: {lighten(a, 0.25)}; }}\n"
        f"QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover "
        f"{{ background: {a}; }}\n"
        f"QTableWidget {{ selection-background-color: {a}; selection-color: {t.bg_base}; }}\n"
    )


def section_tab_accents(theme: Optional[Theme] = None) -> Optional[list]:
    """Return sidebar colors in SECTION_KEYS order, or None without section accents."""
    t = theme or _current
    if not t.section_accents:
        return None
    return [t.accent_for(k) for k in SECTION_KEYS]


def mode_tab_accents(theme: Optional[Theme] = None) -> Optional[list]:
    """Return single/batch tab colors, or None without section accents."""
    t = theme or _current
    if not t.section_accents:
        return None
    return [t.accent_bright, t.accent_for("batch")]


def shinari_title_html(text: str = "SHINARI-2D", theme: Optional[Theme] = None) -> Optional[str]:
    """Color title characters by section, or return None for a plain title."""
    t = theme or _current
    if not t.section_accents:
        return None
    palette = [t.accent_for(k) for k in SECTION_KEYS]
    spans = "".join(
        f"<span style='color:{palette[i % len(palette)]}'>{escape(ch)}</span>"
        for i, ch in enumerate(text)
    )
    return spans
