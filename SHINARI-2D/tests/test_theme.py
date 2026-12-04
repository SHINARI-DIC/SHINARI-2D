"""
test_theme.py
=============
Regression tests for the theme system (src/gui/theme.py + the styles.py template).

The raw hex color check scans selected GUI source strings with explicit
file and color exceptions. Other tests check theme roles, generated Qt style
sheets (QSS), manual link colors, icon contrast, and preference persistence.

How to run:
    python -m pytest tests/test_theme.py -v
"""

import json
import re
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest

from src.gui import theme
from src.gui.styles import get_app_style

REPO = Path(__file__).resolve().parent.parent

_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


# ----------------------------------------------------------
# Theme registry soundness
# ----------------------------------------------------------

def test_all_expected_themes_registered():
    assert set(theme.THEMES) == {"dark_blue", "light"}
    assert set(theme.THEME_LABELS) == {"dark_blue", "light"}


def test_all_themes_define_all_roles():
    """Check non-empty string fields and the boolean dark flag; accents are checked separately."""
    from dataclasses import fields
    for tid, t in theme.THEMES.items():
        for f in fields(theme.Theme):
            v = getattr(t, f.name)
            if f.name in ("section_accents",):
                continue
            if f.name in ("dark",):
                assert isinstance(v, bool), f"{tid}.{f.name}"
                continue
            assert isinstance(v, str) and v, f"{tid}.{f.name} is undefined"


def test_color_roles_are_valid_colors():
    """Check that color roles match the accepted hexadecimal, rgb/rgba, or name syntax."""
    from dataclasses import fields
    ok_re = re.compile(r"^(#[0-9a-fA-F]{3,8}|rgba?\([\d\s,\.]+\)|[a-zA-Z]+)$")
    for tid, t in theme.THEMES.items():
        for f in fields(theme.Theme):
            if f.name in ("id", "dark", "section_accents"):
                continue
            v = getattr(t, f.name)
            assert ok_re.match(v), f"{tid}.{f.name} = {v!r} cannot be parsed as a color"


def test_default_theme_is_dark_blue():
    assert theme.DEFAULT_THEME_ID == "dark_blue"
    # The active theme must be registered.
    assert theme.current_theme().id in theme.THEMES


def test_set_theme_clamps_unknown_id():
    previous = theme.current_theme().id
    theme.set_theme("no_such_theme")
    try:
        assert theme.current_theme().id == theme.DEFAULT_THEME_ID
    finally:
        theme.set_theme(previous)


# ----------------------------------------------------------
# QSS rendering
# ----------------------------------------------------------

def test_qss_renders_without_leftover_tokens():
    for tid, t in theme.THEMES.items():
        qss = get_app_style(t)
        leftover = re.findall(r"__[A-Z0-9_]+__", qss)
        assert not leftover, f"{tid}: unresolved token(s) {leftover}"


def test_light_theme_qss_has_no_dark_backgrounds():
    """Check that the listed dark colors are absent from the light theme QSS."""
    qss = get_app_style(theme.THEMES["light"])
    for dark_bg in ("#121212", "#1E1E1E", "#2D2D2D", "#1A1A1A",
                    "#2A2A2A", "#252525", "#383838"):
        assert dark_bg not in qss, f"Dark color {dark_bg} left over in the light theme"


@pytest.mark.parametrize("theme_id", tuple(theme.THEMES))
@pytest.mark.parametrize("language", ("ja", "en"))
@pytest.mark.parametrize("kind", ("simple", "detailed"))
def test_help_links_use_readable_theme_colors(app, monkeypatch, theme_id, language, kind):
    """Check manual link color, underline, and at least 4.5:1 contrast against bg_panel."""
    from PySide6.QtGui import QColor, QTextDocument

    from src.gui.help_text import get_help

    selected = theme.THEMES[theme_id]
    monkeypatch.setattr(theme, "_current", selected)
    expected = QColor(selected.accent_bright if selected.dark else selected.accent_pressed)
    document = QTextDocument()
    document.setHtml(get_help(kind, language))

    links = 0
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid() and fragment.charFormat().anchorHref():
                links += 1
                assert fragment.charFormat().foreground().color() == expected
                assert fragment.charFormat().fontUnderline()
            iterator += 1
        block = block.next()
    assert links > 0

    def luminance(color):
        channels = (color.redF(), color.greenF(), color.blueF())
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                  for c in channels]
        return sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), linear))

    foreground = luminance(expected)
    background = luminance(QColor(selected.bg_panel))
    contrast = (max(foreground, background) + 0.05) / (min(foreground, background) + 0.05)
    assert contrast >= 4.5, (theme_id, contrast)


def test_help_manual_css_follows_theme():
    """Check selected manual HTML colors after changing the active theme.
    """
    from src.gui.help_text import get_help
    prev = theme.current_theme().id
    try:
        theme.set_theme("light")
        html = get_help("simple", "ja")
        for dark_bg in ("#1E1E1E", "#2A2A2A", "#1B2A35", "#322517"):
            assert dark_bg not in html, f"Dark color {dark_bg} left over in the light-theme manual"
        assert theme.THEMES["light"].bg_panel in html
        theme.set_theme("dark_blue")
        html_dark = get_help("simple", "ja")
        assert "#1E1E1E" in html_dark   # dark_blue panel color
    finally:
        theme.set_theme(prev)


def test_light_theme_spin_arrows_use_dark_variant_with_sufficient_contrast():
    """Check light-theme spin arrow paths and the fully opaque PNG fill.

    The fill must have at least 3:1 contrast against bg_hover and spin_hover,
    using the WCAG non-text contrast threshold as a reference:
    https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html
    This checks these two assets and backgrounds, not full UI conformance.
    """
    import cv2

    qss = get_app_style(theme.THEMES["light"])
    assert "spin_up_light.png" in qss and "spin_down_light.png" in qss
    # The light-theme QSS must not reference the standard arrow filenames.
    assert "spin_up.png" not in qss and "spin_down.png" not in qss

    def rel_luminance(hex_color: str) -> float:
        s = hex_color.lstrip("#")
        r, g, b = (int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

        def lin(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r, g, b = lin(r), lin(g), lin(b)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def contrast_ratio(hex_a: str, hex_b: str) -> float:
        la, lb = rel_luminance(hex_a), rel_luminance(hex_b)
        la, lb = max(la, lb), min(la, lb)
        return (la + 0.05) / (lb + 0.05)

    assets_dir = REPO / "src" / "gui" / "assets"
    t = theme.THEMES["light"]
    for name in ("spin_up_light.png", "spin_down_light.png"):
        img = cv2.imread(str(assets_dir / name), cv2.IMREAD_UNCHANGED)
        assert img is not None, f"{name} failed to load"
        assert img.shape[2] == 4, f"{name} must carry an alpha channel"
        opaque = img[img[:, :, 3] == 255]
        assert len(opaque) > 0, f"{name} has no fully-opaque pixel to sample"
        b, g, r = (int(v) for v in opaque[0][:3])
        arrow_hex = f"#{r:02X}{g:02X}{b:02X}"
        # every opaque pixel must share the same color (a flat icon, not e.g. gradient)
        assert (opaque[:, :3] == opaque[0, :3]).all(), f"{name} opaque fill is not flat"
        for role in ("bg_hover", "spin_hover"):
            ratio = contrast_ratio(arrow_hex, getattr(t, role))
            assert ratio >= 3.0, (
                f"{name} ({arrow_hex}) vs light.{role} ({getattr(t, role)}) "
                f"contrast {ratio:.2f} < 3.0"
            )


def test_light_theme_contrast_sanity():
    """Light theme: background must be light and text dark (basic contrast check)."""
    t = theme.THEMES["light"]

    def luma(hex_color):
        s = hex_color.lstrip("#")
        r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
        return 0.299 * r + 0.587 * g + 0.114 * b

    for role in ("bg_base", "bg_panel", "bg_elevated", "bg_hover", "bg_tab"):
        assert luma(getattr(t, role)) > 180, f"light.{role} is too dark"
    for role in ("text_bright", "text_primary", "text_label"):
        assert luma(getattr(t, role)) < 90, f"light.{role} is too light"
    assert not t.dark


def test_dark_theme_contrast_sanity():
    t = theme.THEMES["dark_blue"]
    assert t.dark
    s = t.bg_base.lstrip("#")
    r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
    assert (0.299 * r + 0.587 * g + 0.114 * b) < 60, "dark_blue.bg_base is too light"


def test_dark_blue_qss_contains_expected_colors_and_arrow_paths():
    """Check representative dark_blue QSS colors and resolved arrow asset paths."""
    qss = get_app_style(theme.THEMES["dark_blue"])
    # Check representative style values.
    assert "background-color: #121212;" in qss          # QMainWindow/QWidget
    assert "color: #4DB8FF;" in qss                     # QGroupBox::title
    assert "background-color: #0078D4;" in qss          # PrimaryButton / selected tab
    assert "background-color: #2D2D2D;" in qss          # buttons / input fields
    assert "border: 1px solid #333333;" in qss          # borders
    # spin box arrow icon paths are resolved
    assert "__SPIN_UP__" not in qss and "__SPIN_DOWN__" not in qss
    assert "spin_up.png" in qss and "spin_down.png" in qss


@pytest.mark.parametrize("retired", ["dark_green", "dark_red", "colorful", "blue_set"])
def test_retired_preferences_use_the_standard_theme_without_overwriting_other_settings(
        tmp_path, monkeypatch, retired):
    pref = tmp_path / "app_preferences.json"
    saved = {"theme": retired, "language": "en", "ui_profile": "research"}
    pref.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    monkeypatch.setattr(theme, "_current", theme.THEMES["light"])
    theme.set_theme(theme.load_theme_preference())
    assert theme.current_theme().id == "dark_blue"
    assert json.loads(pref.read_text(encoding="utf-8")) == saved
    theme.set_theme(retired)
    assert theme.current_theme().id == "dark_blue"


def test_lighten_darken_helpers():
    assert theme.lighten("#000000", 1.0) == "#FFFFFF"
    assert theme.darken("#FFFFFF", 1.0) == "#000000"
    assert theme.lighten("#4DB8FF", 0.0).lower() == "#4db8ff"
    # invalid input passes through unchanged (must not raise)
    assert theme.lighten("notacolor") == "notacolor"


# ----------------------------------------------------------
# Persistence
# ----------------------------------------------------------

def test_theme_preference_roundtrip(tmp_path, monkeypatch):
    pref = tmp_path / "app_preferences.json"
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    # writing the theme key must preserve existing keys
    pref.write_text(json.dumps({"language": "en"}), encoding="utf-8")
    theme.save_theme_preference("light")
    d = json.loads(pref.read_text(encoding="utf-8"))
    assert d["theme"] == "light"
    assert d["language"] == "en"          # other keys preserved
    assert theme.load_theme_preference() == "light"
    # an invalid value clamps to the default
    pref.write_text(json.dumps({"theme": "bogus"}), encoding="utf-8")
    assert theme.load_theme_preference() == theme.DEFAULT_THEME_ID
    # falls back to the default even with no file
    pref.unlink()
    assert theme.load_theme_preference() == theme.DEFAULT_THEME_ID


@pytest.mark.parametrize("content", ["[]", "null", "1", '"dark_green"', "{broken"])
def test_theme_preference_ignores_content_that_is_not_an_object(
        tmp_path, monkeypatch, content):
    """A hand-edited or damaged preferences file must not stop startup."""
    pref = tmp_path / "app_preferences.json"
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    pref.write_text(content, encoding="utf-8")
    assert theme.load_theme_preference() == theme.DEFAULT_THEME_ID


# ----------------------------------------------------------
# Raw hex color check
# ----------------------------------------------------------

# Colors intentionally exempted from theming (data-visualization layers, etc.)
_ALLOWED_HEX = {
    "plot_export.py": None,                # excluded file-wide (pen palette / default line colors)
    "theme.py": None,                      # the theme definitions themselves
    "subset_timeseries_dialog.py": {
        "#ffaa00",   # matplotlib cursor line
        "#00aaff",   # zoom rectangle
        "#fff",      # white text on the user color-swatch picker
    },
    # Manual-specific decorative colors (already dark/light-switched inside _base_css()).
    # Non-exempt color values in scanned manual strings are reported.
    "help_text.py": {
        "#FFD580", "#C8E6FF", "#1B2A35", "#E0A040", "#FFE0B0", "#322517",   # dark side
        "#7A4E00", "#E1F0FA", "#12405E", "#6B4A00", "#FBF0DC", "#C88A20",  # light side
        "#40D040", "#E0E040", "#FF4040",             # quality green/yellow/red (dark)
        "#1E8E4A", "#A08000", "#C03434",             # quality green/yellow/red (light)
    },
    # Print-only CSS deliberately uses a paper-white background, black ink,
    # and one neutral border.  These rules live under @media print and must not
    # inherit the on-screen dark/light theme.
    "simple_optimizer_report_dialog.py": {"#fff", "#000", "#777"},
    "stage3_report_dialog.py": {"#fff", "#000", "#777"},
}


def _iter_gui_sources():
    gui_dir = REPO / "src" / "gui"
    for p in sorted(gui_dir.glob("*.py")):
        yield p
    yield REPO / "src" / "main.py"


def test_no_raw_hex_colors_outside_theme():
    """Check scanned strings in src/gui/*.py and src/main.py for hex colors.

    Files and color values in the allow-list are exempt. The scan skips
    comments and strings with the triple-quote prefixes listed below.
    Non-exempt GUI colors should use theme roles through theme.c('role').
    """
    import io
    import tokenize

    violations = []
    for p in _iter_gui_sources():
        allowed = _ALLOWED_HEX.get(p.name, set())
        if allowed is None:
            continue
        text = p.read_text(encoding="utf-8")
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except tokenize.TokenError:
            violations.append(f"{p.name}: tokenize failed")
            continue
        # Scan string tokens, including f-string content where supported.
        # Triple-quote prefixes and allowed values are handled below.
        for tok in tokens:
            if tok.type not in (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)):
                continue
            s = tok.string
            # Skip strings with these triple-quote prefixes, regardless of their use.
            if tok.type == tokenize.STRING and (
                    s.startswith(('"""', "'''", 'r"""', "r'''", 'f"""', "f'''"))):
                continue
            for hexv in _HEX_RE.findall(s):
                if hexv in allowed:
                    continue
                violations.append(f"{p.name}:{tok.start[0]}: {hexv}  | {s[:80]}")
    assert not violations, (
        "Raw hex color(s) found (replace with theme.c('role')):\n"
        + "\n".join(violations)
    )
