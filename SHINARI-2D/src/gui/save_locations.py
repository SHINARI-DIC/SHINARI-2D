"""Default save folders and the folder last used for each kind of file.

A delivered copy keeps the user's files beside the product, so an update or a
repeated setup never has to touch them::

    <extracted folder>/
        INSTALL.txt
        setup.bat
        SHINARI-2D/             the product
        User_Analysis_Output/   Snapshots, Projects, Presets, ...

Anywhere else, such as the development checkout, the folder sits inside the
product. ``setup.ps1`` repeats the layout rule of ``delivery_root`` to create
these folders; keep the two and ``FOLDER_NAMES`` in step.

Reading a default has no side effect. The folders are created only when a save
needs them: ``start_path`` right before a file dialog, ``ensure_default_dir``
before a save without a dialog. Starting the application creates nothing.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from src.i18n import REPO_ROOT

logger = logging.getLogger(__name__)

OUTPUT_FOLDER_NAME = "User_Analysis_Output"
PRODUCT_FOLDER_NAME = "SHINARI-2D"

FOLDER_NAMES: Dict[str, str] = {
    "snapshots": "Snapshots",
    "projects": "Projects",
    "presets": "Presets",
    "csv": "CSV",
    "videos": "Videos",
    "processed_images": "Processed_Images",
    "reports": "Reports",
}

# app_preferences.json key: {kind: absolute folder}.
_LAST_SAVE_DIRS_KEY = "last_save_dirs"

# The generated snapshot name stays within 120 units of the root
# with the input name cut to this length (UTF-16 units).
EXPORT_STEM_UNITS = 20

# A new project is named after its input, cut to this length (UTF-16 units),
# the same length as an output style name (_PLOT_PRESET_NAME_UNITS in plot_export.py).
PROJECT_STEM_UNITS = 64
PROJECT_FALLBACK_NAME = "shinari_project.dicproj"

# Largest file read to find out whether it is an image-processing preset.
IMAGE_PRESET_MAX_BYTES = 1024 * 1024

# Read through the module so that tests can move it away from the installation.
_PRODUCT_ROOT: Path = REPO_ROOT

# Set for the rest of this run once the usual folder turns out to be unwritable.
_replacement_base: Optional[Path] = None


def delivery_root(product_root: Optional[Path] = None) -> Optional[Path]:
    """Return the extracted folder if the product sits in the delivered layout."""
    product = Path(_PRODUCT_ROOT if product_root is None else product_root)
    if product.name.casefold() != PRODUCT_FOLDER_NAME.casefold():
        return None
    outer = product.parent
    if (outer / "setup.bat").is_file() and (outer / "INSTALL.txt").is_file():
        return outer
    return None


def _usual_base() -> Path:
    return (delivery_root() or Path(_PRODUCT_ROOT)) / OUTPUT_FOLDER_NAME


def _base() -> Path:
    return _replacement_base if _replacement_base is not None else _usual_base()


def default_dir(kind: str) -> Path:
    """Return the default folder of ``kind``. Nothing is created or checked."""
    return _base() / FOLDER_NAMES[kind]


def _documents_base() -> Optional[Path]:
    from PySide6.QtCore import QStandardPaths

    documents = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.DocumentsLocation
    )
    if not documents:
        return None
    return Path(documents) / PRODUCT_FOLDER_NAME / OUTPUT_FOLDER_NAME


def is_documents_preset_folder(folder: Path) -> bool:
    """Whether the preset folder includes the extra product name under Documents."""
    base = _documents_base()
    return base is not None and folder == base / FOLDER_NAMES["presets"]


def _prepare(folder: Path) -> Path:
    """Create ``folder`` and prove that a file can be written in it."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder):
        pass
    return folder


def ensure_default_dir(kind: str) -> Path:
    """Create and return the default folder of ``kind``.

    An unwritable location, such as an extraction under Program Files, is
    replaced by the same folders under Documents until the application closes.
    Only this default moves: a folder the user chose is never replaced.

    Raises OSError when neither location can be used; the caller reports it.
    """
    global _replacement_base
    folder = default_dir(kind)
    try:
        return _prepare(folder)
    except OSError:
        replacement = None if _replacement_base is not None else _documents_base()
        if replacement is None:
            raise
    prepared = _prepare(replacement / FOLDER_NAMES[kind])
    _replacement_base = replacement
    logger.warning("既定の保存先に書き込めないため代替先を使います: %s", folder)
    return prepared


def _last_dirs() -> Dict[str, str]:
    from src.gui import plot_export

    try:
        data = json.loads(plot_export._PREF_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entry = data.get(_LAST_SAVE_DIRS_KEY) if isinstance(data, dict) else None
    return dict(entry) if isinstance(entry, dict) else {}


def _last_dir(kind: str) -> Optional[Path]:
    """Return the folder last used for ``kind`` while it still exists."""
    raw = _last_dirs().get(kind)
    if not isinstance(raw, str) or not raw.strip():
        return None
    folder = Path(raw)
    return folder if folder.is_absolute() and folder.is_dir() else None


def remember(kind: str, path) -> None:
    """Record the folder of a file or folder the user just chose."""
    from src.gui import plot_export

    chosen = Path(path)
    folder = chosen if chosen.is_dir() else chosen.parent
    try:
        folders = _last_dirs()
        folders[kind] = os.path.abspath(folder)
        plot_export._save_pref_key(_LAST_SAVE_DIRS_KEY, folders)
    except (OSError, TypeError, ValueError):
        # The save itself is unaffected; the next dialog starts from the default.
        logger.warning("前回の保存先を記録できません", exc_info=True)


def current_dir(kind: str) -> Path:
    """Return the folder to show for ``kind``, without creating anything."""
    return _last_dir(kind) or default_dir(kind)


def user_preset_folders(*, last_used_first: bool = False) -> List[Path]:
    """List preset folders in lookup order, including earlier default locations."""
    current = default_dir("presets")
    folders = [current]
    last = _last_dir("presets")
    if last is not None and last != current:
        folders.insert(0 if last_used_first else 1, last)
    # After a restart a style saved in Documents can be opened before the
    # first save discovers that the normal destination still cannot be used.
    # Likewise keep the normal folder readable after a switch to Documents.
    other_base = _documents_base() if _replacement_base is None else _usual_base()
    if other_base is not None:
        other = other_base / FOLDER_NAMES["presets"]
        if other not in folders and other.is_dir():
            folders.append(other)
    return folders


def _json_files(folder: Path) -> List[Path]:
    try:
        return sorted(Path(folder).glob("*.json"))
    except OSError:
        return []


def is_image_preset_text(text: str) -> bool:
    """Whether JSON text has the form of an image-processing preset.

    Every image-processing preset holds a list of steps (the check of
    ``_is_image_preset``). Text that is not JSON is left to the pipeline
    check of the caller, which reports it.
    """
    try:
        data = json.loads(text)
    except ValueError:
        return True
    return isinstance(data, dict) and isinstance(data.get("steps"), list)


def _is_image_preset(path: Path) -> bool:
    """Tell an image-processing preset from the other presets in the same folder.

    The list is built on the screen thread, and the folder last used can hold
    any JSON file. A file too large to be a preset is not read.
    """
    try:
        if path.stat().st_size > IMAGE_PRESET_MAX_BYTES:
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("steps"), list)


def image_preset_files(bundled: Optional[Path]) -> List[Path]:
    """List the image-processing presets to offer, sorted by name.

    ``bundled`` is the product's presets/preprocess, which also holds what
    earlier versions saved there. When a file of the user's has the same name,
    the list points to the user's file; the other file stays where it is.
    Between the user's folders the last one used wins, so a preset saved there
    is the one listed under its name.
    """
    found: Dict[str, Path] = {}
    if bundled is not None:
        found.update((path.stem.casefold(), path) for path in _json_files(bundled))
    for folder in reversed(user_preset_folders(last_used_first=True)):
        found.update(
            (path.stem.casefold(), path)
            for path in _json_files(folder) if _is_image_preset(path)
        )
    return sorted(found.values(), key=lambda path: path.stem.casefold())


def _configured_snapshot_dir() -> Optional[Path]:
    """Return the image save folder chosen in the application, if it exists."""
    from src.gui.plot_export import configured_snapshot_dir

    folder = configured_snapshot_dir()
    return folder if folder is not None and folder.is_dir() else None


def start_path(kind: str, name: str = "") -> str:
    """Return the path a file dialog opens at: the folder, joined with ``name``.

    The folder is the last one used for ``kind``, or the default, which is
    created here so that the dialog can open inside it. If no folder can be
    prepared the result is ``name`` alone and Qt chooses the folder.
    """
    folder = _last_dir(kind)
    if folder is None and kind == "snapshots":
        folder = _configured_snapshot_dir()
    if folder is None:
        try:
            folder = ensure_default_dir(kind)
        except OSError:
            logger.warning("既定の保存先を準備できません: %s", kind, exc_info=True)
            return name
    return str(folder / name) if name else str(folder)


def prepare_default_text(kind: str, text: str) -> str:
    """Prepare the default folder if ``text`` still names it; return the text to use.

    For a folder shown in an editable field, which is only used when a run
    starts. Any other text is returned unchanged.
    """
    shown = Path(text.strip()) if text.strip() else None
    if shown not in (default_dir(kind), _usual_base() / FOLDER_NAMES[kind]):
        return text
    try:
        return str(ensure_default_dir(kind))
    except OSError:
        # The run reports the destination it cannot write to.
        logger.warning("既定の保存先を準備できません: %s", kind, exc_info=True)
        return text


def export_stem(name: str, limit: int = EXPORT_STEM_UNITS) -> str:
    """Shorten an input name for a generated file name, by UTF-16 units."""
    kept = []
    used = 0
    for char in str(name):
        used += 2 if ord(char) > 0xFFFF else 1
        if used > limit:
            break
        kept.append(char)
    return "".join(kept).rstrip(" ._-") or "view"


def project_default_name(input_name: str) -> str:
    """Return '<input name>.dicproj', or the fallback when there is no usable name."""
    if not str(input_name or "").strip(" ._-"):
        return PROJECT_FALLBACK_NAME
    return export_stem(input_name, PROJECT_STEM_UNITS) + ".dicproj"
