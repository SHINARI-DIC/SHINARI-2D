"""Settings, rendering, and saved styles for DIC time-series plots.

Preview and file export share ``render_timeseries`` and the same settings.
Rendering and final dimensions can differ between preview and export.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, List, Optional

import matplotlib
from matplotlib import ticker as mticker

from src.gui.save_locations import (
    default_dir,
    ensure_default_dir,
    export_stem,
    is_documents_preset_folder,
    user_preset_folders,
)
from src.i18n import REPO_ROOT

_PREF_PATH = REPO_ROOT / "config" / "app_preferences.json"
_PREF_KEY = "timeseries_plot"

# Strain unit choices: dimensionless strain, microstrain, and percent.
STRAIN_UNITS = ("ε", "µε", "%")
# Legend location choices (matplotlib loc)
LEGEND_LOCS = (
    "best", "upper right", "upper left", "lower left", "lower right",
    "right", "center left", "center right", "lower center",
    "upper center", "center",
)
FONT_FAMILIES = ("Arial", "Times New Roman", "Meiryo", "Yu Gothic", "MS Gothic")

# Shared colors for image pins (OpenCV BGR) and plotted series (hex).
PIN_PALETTE_HEX = (
    "#e23b3b",  # red
    "#3b6fe2",  # blue
    "#36b04a",  # green
    "#e58f2a",  # orange
    "#9b59d0",  # purple
    "#16b5c4",  # cyan
    "#d83a8e",  # magenta
    "#b9a91e",  # olive/yellow
)


def pin_color_hex(i: int) -> str:
    """Return the line color for pin index i (hex, for matplotlib). Indices cycle."""
    return PIN_PALETTE_HEX[i % len(PIN_PALETTE_HEX)]


def pin_color_bgr(i: int) -> tuple:
    """Return pin_color_hex(i) as an OpenCV BGR tuple."""
    h = pin_color_hex(i)
    return (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16))


@dataclass
class TimeSeriesPlotSettings:
    """Appearance and export settings for a DIC time-series plot."""

    # Figure size / resolution (applied on export; the live Canvas fits this aspect ratio)
    figsize_w_cm: float = 20.0
    figsize_h_cm: float = 12.0
    dpi: int = 300
    # Font
    font_family: str = "Arial"
    label_fontsize: int = 12
    tick_labelsize: int = 10
    title_fontsize: int = 12
    bold: bool = False
    # Title
    show_title: bool = False
    title_text: str = ""
    # Axis labels (auto if empty: x=time/frame, y=field name + unit)
    xlabel: str = ""
    ylabel: str = ""
    # Strain unit (applied only to strain-family fields)
    strain_unit: str = "ε"
    # Grid
    show_grid: bool = True
    grid_linestyle: str = "--"
    # Lines (raw=base series, filtered=post-filter series)
    line_color_raw: str = "#1f4ea8"
    line_color_filtered: str = "#d83a3a"
    line_width_raw: float = 1.0
    line_width_filtered: float = 1.2
    # Legend
    legend_on: bool = True
    legend_label_raw: str = ""        # empty -> base_label (Raw/Corrected)
    legend_label_filtered: str = ""   # empty -> "Filtered"
    legend_loc: str = "best"
    legend_fontsize: int = 9
    # Axis range (None = auto)
    xmin: Optional[float] = None
    xmax: Optional[float] = None
    ymin: Optional[float] = None
    ymax: Optional[float] = None
    # Ticks
    tick_direction: str = "out"       # "in" / "out"
    xtick_format: str = ""            # e.g. "{x:.1f}" (empty = auto)
    ytick_format: str = ""            # e.g. "{x:.2e}" (empty = auto)
    # Major tick spacing in displayed-axis units, after strain scaling and
    # any axis swap. None or nonpositive values do not set a locator.
    xtick_step: Optional[float] = None
    ytick_step: Optional[float] = None
    # Axis configuration
    x_axis_mode: str = "time"         # "time": seconds if fps > 0, otherwise frames; "frame": frames
    swap_axes: bool = False           # True: swap value onto the x-axis and time/frame onto the y-axis
    invert_x: bool = False            # invert the positive direction of the x-axis
    invert_y: bool = False            # invert the positive direction of the y-axis (e.g. vertical displacement positive downward)


def _font_families_for(s: TimeSeriesPlotSettings) -> list[str]:
    """List the selected font followed by Japanese font fallback names."""
    families = [s.font_family]
    for fallback in ("Yu Gothic", "Meiryo"):
        if fallback not in families:
            families.append(fallback)
    return families


def _rc_params_for(s: TimeSeriesPlotSettings) -> dict:
    """Return font defaults for labels, titles, and ticks."""
    weight = "bold" if s.bold else "normal"
    # Include Japanese font fallbacks for labels such as "元データ".
    families = _font_families_for(s)
    return {
        "font.family": families,
        "font.weight": weight,
        "axes.labelsize": s.label_fontsize,
        "axes.labelweight": weight,
        "axes.titlesize": s.title_fontsize,
        "axes.titleweight": weight,
        "xtick.labelsize": s.tick_labelsize,
        "ytick.labelsize": s.tick_labelsize,
        "axes.unicode_minus": False,   # avoid missing glyphs for the Unicode minus sign
    }


def strain_scale_and_ylabel(
    field_label: str, field_unit: str, strain_unit: str
) -> tuple[float, str]:
    """Return the value scale and axis label for the requested strain unit.

    The strain choices ε/µε/% apply to fields marked by ``field_unit == "—"``.
    An empty unit denotes a dimensionless non-strain quantity such as
    correlation, which is neither scaled nor given a unit suffix.
    """
    is_strain = field_unit == "—"
    if is_strain:
        if strain_unit == "µε":
            return 1.0e6, f"{field_label}, µε"
        if strain_unit == "%":
            return 100.0, f"{field_label}, %"
        return 1.0, field_label      # dimensionless strain
    # non-strain: attach the unit as-is
    suffix = f", {field_unit}" if field_unit and field_unit != "—" else ""
    return 1.0, field_label + suffix


def render_timeseries(
    ax,
    *,
    x,
    x_label: str,
    raw_series=None,
    base_label: str = "Raw",
    filtered_series=None,
    filtered_label: str = "Filtered",
    field_label: str = "",
    field_unit: str = "—",
    settings: TimeSeriesPlotSettings,
    series_list=None,
) -> bool:
    """Draw time series on ``ax``; return True if a series was added.

    A nonempty ``series_list`` replaces raw_series and filtered_series. Entries
    require ``data`` and may specify color, label, linewidth, linestyle, or alpha.
    Use ``rc_context(settings)`` during rendering and canvas drawing or saving.
    The caller sets the figure size and DPI.
    """
    import numpy as np

    s = settings
    scale, value_label = strain_scale_and_ylabel(field_label, field_unit, s.strain_unit)
    swap = bool(s.swap_axes)

    def _plot(data, **kw):
        d = np.asarray(data, dtype=float) * scale
        # With swapped axes, plot values horizontally and time/frame vertically.
        if swap:
            ax.plot(d, x, **kw)
        else:
            ax.plot(x, d, **kw)

    plotted = False
    if series_list:
        # Multi-series mode (color/label specified per element); raw/filtered are ignored.
        for entry in series_list:
            data = entry.get("data")
            if data is None:
                continue
            _plot(
                data,
                color=entry.get("color", s.line_color_raw),
                linewidth=entry.get("linewidth", s.line_width_raw),
                linestyle=entry.get("linestyle", "-"),
                alpha=entry.get("alpha", 1.0),
                label=entry.get("label", ""),
            )
            plotted = True
    else:
        if raw_series is not None:
            _plot(raw_series, color=s.line_color_raw, linewidth=s.line_width_raw,
                  label=(s.legend_label_raw or base_label))
            plotted = True
        if filtered_series is not None:
            _plot(filtered_series, color=s.line_color_filtered,
                  linewidth=s.line_width_filtered, alpha=0.95,
                  label=(s.legend_label_filtered or filtered_label))
            plotted = True

    # Set label/title fonts explicitly for axes created before rc_context.
    # Tick font defaults are supplied by rc_context during drawing.
    weight = "bold" if s.bold else "normal"
    fp = {"fontfamily": _font_families_for(s), "fontweight": weight}
    auto_x = value_label if swap else x_label
    auto_y = x_label if swap else value_label
    ax.set_xlabel(s.xlabel or auto_x, fontsize=s.label_fontsize, **fp)
    ax.set_ylabel(s.ylabel or auto_y, fontsize=s.label_fontsize, **fp)
    if s.show_title:
        ax.set_title(s.title_text, fontsize=s.title_fontsize, **fp)

    ax.tick_params(direction=s.tick_direction)
    if s.xtick_format:
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter(s.xtick_format))
    if s.ytick_format:
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter(s.ytick_format))
    # Apply positive tick steps; otherwise leave the existing locator unchanged.
    if s.xtick_step and s.xtick_step > 0:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(float(s.xtick_step)))
    if s.ytick_step and s.ytick_step > 0:
        ax.yaxis.set_major_locator(mticker.MultipleLocator(float(s.ytick_step)))

    # Omit styling arguments when hiding the grid; they imply visible=True.
    if s.show_grid:
        ax.grid(True, linestyle=s.grid_linestyle, alpha=0.3)
    else:
        ax.grid(False)

    # Axis range (literal x/y axes; when swapped, x=value and y=time/frame correspondingly)
    if s.xmin is not None or s.xmax is not None:
        ax.set_xlim(left=s.xmin, right=s.xmax)
    if s.ymin is not None or s.ymax is not None:
        ax.set_ylim(bottom=s.ymin, top=s.ymax)
    # Reverse the displayed axis direction without changing the data values.
    if s.invert_x:
        ax.invert_xaxis()
    if s.invert_y:
        ax.invert_yaxis()

    if plotted and s.legend_on:
        ax.legend(loc=s.legend_loc, framealpha=0.9, fontsize=s.legend_fontsize)
    return plotted


def rc_context(s: TimeSeriesPlotSettings):
    """For ``with rc_context(settings): render_timeseries(...); canvas.draw()/savefig()``."""
    return matplotlib.rc_context(_rc_params_for(s))


# ----------------------------------------------------------------------
# Persistence (the "timeseries_plot" key of config/app_preferences.json; independent of the language setting)
# ----------------------------------------------------------------------

def load_plot_settings() -> TimeSeriesPlotSettings:
    """Load saved fields, ignoring unknown keys and defaulting missing ones.

    A saved entry that is not a JSON object is ignored and the defaults are used;
    field values are not validated here.
    """
    try:
        data = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        saved = data.get(_PREF_KEY, {}) if isinstance(data, dict) else {}
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    valid = {f.name for f in fields(TimeSeriesPlotSettings)}
    kwargs = {k: v for k, v in saved.items() if k in valid}
    try:
        return TimeSeriesPlotSettings(**kwargs)
    except (TypeError, ValueError):
        return TimeSeriesPlotSettings()


def save_plot_settings(settings: TimeSeriesPlotSettings) -> None:
    """Atomically save the settings to JSON (other keys are preserved)."""
    _save_pref_key(_PREF_KEY, asdict(settings))


def _save_pref_key(key: str, value) -> None:
    """Atomically update one key of app_preferences.json (other keys are preserved)."""
    _PREF_PATH.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    try:
        loaded = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("preferences must be a JSON object")
        data = loaded
    except FileNotFoundError:
        data = {}
    data[key] = value
    import os
    import tempfile
    fd, temp_name = tempfile.mkstemp(dir=_PREF_PATH.parent, prefix=".app_preferences_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(temp_name, _PREF_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


# ----------------------------------------------------------------------
# Image export folder (shared by view PNG / time-series plot PNG)
# ----------------------------------------------------------------------
# The "snapshot_dir" key of app_preferences.json. Absolute path, or relative to REPO_ROOT.
# The default when unset is the Snapshots folder of save_locations.

_SNAPSHOT_DIR_KEY = "snapshot_dir"


def configured_snapshot_dir() -> Optional[Path]:
    """Return the image export folder chosen in the application, or None."""
    try:
        data = json.loads(_PREF_PATH.read_text(encoding="utf-8"))
        raw = data.get(_SNAPSHOT_DIR_KEY, "") if isinstance(data, dict) else ""
        raw = raw.strip() if isinstance(raw, str) else ""
    except (OSError, ValueError):
        raw = ""
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return None


def load_snapshot_dir() -> Path:
    """Return the image export folder. Nothing is created (the GUI shows this path)."""
    configured = configured_snapshot_dir()
    return configured if configured is not None else default_dir("snapshots")


def prepare_snapshot_dir() -> Path:
    """Create and return the image export folder for a save.

    Raises OSError when it cannot be created. An unwritable default is replaced
    by save_locations; a folder the user chose is not.
    """
    configured = configured_snapshot_dir()
    if configured is None:
        return ensure_default_dir("snapshots")
    configured.mkdir(parents=True, exist_ok=True)
    return configured


def save_snapshot_dir(path) -> None:
    """Save the image export folder (other setting keys are preserved; atomic write)."""
    _save_pref_key(_SNAPSHOT_DIR_KEY, str(path))


def unique_export_path(directory: Path, base_name: str, ext: str = ".png") -> Path:
    """Choose an unused export path, adding _1, _2, ... on collision.

    The file is neither created nor reserved.
    """
    directory = Path(directory)
    path = directory / f"{base_name}{ext}"
    n = 1
    while path.exists():
        path = directory / f"{base_name}_{n}{ext}"
        n += 1
    return path


# ----------------------------------------------------------------------
# Named output style presets
# ----------------------------------------------------------------------
# New styles go to the Presets folder of save_locations, which an update of the
# product leaves alone. They share it with analysis and image-processing
# presets, so the file name keeps a style from replacing one of those.
# Earlier versions saved <name>.json in presets/plot_styles; those stay usable.

PLOT_PRESET_DIR = REPO_ROOT / "presets" / "plot_styles"
_PLOT_PRESET_SUFFIX = ".plot_style.json"
# The fallback below Documents includes one extra folder.
_PLOT_PRESET_NAME_UNITS = 64
_DOCUMENTS_PRESET_NAME_UNITS = 63


def _sanitize_preset_name(name: str) -> str:
    """Replace the listed punctuation and trim outer dots/spaces; default to 'preset'."""
    bad = '<>:"/\\|?*'
    cleaned = "".join((c if c not in bad else "_") for c in str(name).strip())
    cleaned = cleaned.strip(". ")
    return cleaned or "preset"


def plot_preset_name(path: Path) -> str:
    """Return the name shown for a style file, in either folder."""
    file_name = Path(path).name
    if file_name.endswith(_PLOT_PRESET_SUFFIX):
        return file_name[:-len(_PLOT_PRESET_SUFFIX)]
    return Path(path).stem


def _plot_preset_path(folder: Path, name: str) -> Path:
    cleaned = _sanitize_preset_name(name)
    stem = export_stem(cleaned, _PLOT_PRESET_NAME_UNITS)
    path = folder / f"{stem}{_PLOT_PRESET_SUFFIX}"
    if is_documents_preset_folder(folder) and not path.is_file():
        # Existing 64-unit names keep their identities on read and explicit
        # replacement. Only newly generated paths need the shorter name.
        stem = export_stem(cleaned, _DOCUMENTS_PRESET_NAME_UNITS)
        path = folder / f"{stem}{_PLOT_PRESET_SUFFIX}"
    return path


def plot_preset_target(name: str) -> Path:
    """Return the proposed path before checking the destination's writability."""
    return _plot_preset_path(default_dir("presets"), name)


def _find_plot_preset(name: str) -> Optional[Path]:
    """Return the file of a listed name: the user's folders win over the old one."""
    candidates = [_plot_preset_path(folder, name) for folder in user_preset_folders()]
    candidates.append(PLOT_PRESET_DIR / f"{_sanitize_preset_name(name)}.json")
    return next((path for path in candidates if path.is_file()), None)


def list_plot_presets() -> List[str]:
    """Return the saved preset names, sorted by name, each name once."""
    names = set()
    try:
        for folder in user_preset_folders():
            names.update(
                plot_preset_name(path) for path in folder.glob(f"*{_PLOT_PRESET_SUFFIX}"))
        names.update(path.stem for path in PLOT_PRESET_DIR.glob("*.json"))
    except OSError:
        pass
    return sorted(names)


def save_plot_preset(
    name: str, settings: TimeSeriesPlotSettings, *,
    confirm_overwrite: Optional[Callable[[Path], bool]] = None,
) -> Optional[Path]:
    """Save to the prepared folder. Return None if the user declines replacement."""
    from src.core.io_handler import atomic_write_text, snapshot_export_destinations

    folder = ensure_default_dir("presets")
    path = _plot_preset_path(folder, name)
    snapshot = snapshot_export_destinations((path,))
    if snapshot[0].exists and confirm_overwrite is not None and not confirm_overwrite(path):
        return None
    text = json.dumps(asdict(settings), ensure_ascii=False, indent=2)
    atomic_write_text(path, text, expected_destination_snapshots=snapshot)
    return path


def load_plot_preset(name: str) -> Optional[TimeSeriesPlotSettings]:
    """Read preset settings, returning None on file, JSON, or constructor errors.

    Unknown keys are ignored and missing fields use their defaults.
    Field values are passed to the settings constructor without type validation.
    """
    path = _find_plot_preset(name)
    if path is None:
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    valid = {f.name for f in fields(TimeSeriesPlotSettings)}
    kwargs = {k: v for k, v in saved.items() if k in valid}
    try:
        return TimeSeriesPlotSettings(**kwargs)
    except (TypeError, ValueError):
        return None


def delete_plot_preset(name: str) -> bool:
    """Delete the listed file of a name. Returns True if it was deleted."""
    path = _find_plot_preset(name)
    if path is None:
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False
