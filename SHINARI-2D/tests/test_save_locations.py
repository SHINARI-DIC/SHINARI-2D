"""Default save folders: where they are, what is remembered, and name lengths."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QWidget,
)

from src import i18n
from src.gui import plot_export, save_locations
from src.gui import subset_timeseries_dialog as timeseries_dialog
from src.gui.save_locations import FOLDER_NAMES, export_stem
from src.gui.save_notice import SaveNotice, dismiss_save_notice, show_save_notice
from src.gui.styles import get_app_style


REPO_ROOT = Path(__file__).resolve().parents[1]


def _units(text) -> int:
    return len(str(text).encode("utf-16-le")) // 2


def _delivered(tmp_path: Path, *, inner: str = "SHINARI-2D") -> Path:
    outer = tmp_path / "extracted"
    (outer / inner).mkdir(parents=True)
    (outer / "setup.bat").write_text("@echo off\n", encoding="ascii")
    (outer / "INSTALL.txt").write_text("guide\n", encoding="ascii")
    return outer


@pytest.fixture()
def preferences() -> Path:
    return plot_export._PREF_PATH


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def test_delivered_copy_keeps_the_folder_beside_the_product(tmp_path, monkeypatch):
    outer = _delivered(tmp_path)
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", outer / "SHINARI-2D")
    assert save_locations.delivery_root() == outer
    for kind, name in FOLDER_NAMES.items():
        assert save_locations.default_dir(kind) == outer / "User_Analysis_Output" / name


def test_product_name_is_compared_without_case(tmp_path):
    outer = _delivered(tmp_path, inner="shinari-2d")
    assert save_locations.delivery_root(outer / "shinari-2d") == outer


@pytest.mark.parametrize("missing", ["setup.bat", "INSTALL.txt"])
def test_folder_stays_inside_without_both_outer_files(tmp_path, monkeypatch, missing):
    outer = _delivered(tmp_path)
    (outer / missing).unlink()
    product = outer / "SHINARI-2D"
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", product)
    assert save_locations.delivery_root() is None
    assert save_locations.default_dir("csv") == product / "User_Analysis_Output" / "CSV"


def test_other_product_folder_name_stays_inside(tmp_path, monkeypatch):
    outer = _delivered(tmp_path, inner="SHINARI-2D_DEV")
    product = outer / "SHINARI-2D_DEV"
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", product)
    assert save_locations.default_dir("reports").parent == product / "User_Analysis_Output"


def test_kinds_match_the_folders_setup_creates():
    setup = (REPO_ROOT / "setup.ps1").read_text(encoding="utf-8-sig")
    listed = re.search(r"foreach \(\$name in @\(([^)]*'Snapshots'[^)]*)\)\)", setup)
    assert listed is not None
    assert re.findall(r"'([^']+)'", listed.group(1)) == list(FOLDER_NAMES.values())


# ---------------------------------------------------------------------------
# Side effects
# ---------------------------------------------------------------------------

def test_reading_a_default_creates_nothing():
    base = save_locations.default_dir("presets").parent
    assert save_locations.default_dir("presets") == save_locations.current_dir("presets")
    assert plot_export.load_snapshot_dir() == save_locations.default_dir("snapshots")
    assert not base.exists()


def test_building_the_main_window_creates_nothing(main_window):
    assert not save_locations.default_dir("csv").parent.exists()
    assert main_window._edit_snapshot_dir.text() == str(save_locations.default_dir("snapshots"))


def test_start_path_creates_the_folder_it_returns():
    folder = save_locations.default_dir("projects")
    assert save_locations.start_path("projects", "a.dicproj") == str(folder / "a.dicproj")
    assert folder.is_dir()
    assert save_locations.start_path("projects") == str(folder)
    assert not save_locations.default_dir("csv").exists()


# ---------------------------------------------------------------------------
# Remembered folders
# ---------------------------------------------------------------------------

def test_first_save_uses_the_default_and_the_second_the_last_folder(tmp_path):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    assert save_locations.start_path("csv", "a.csv") == str(
        save_locations.default_dir("csv") / "a.csv"
    )
    save_locations.remember("csv", chosen / "a.csv")
    assert save_locations.start_path("csv", "b.csv") == str(chosen / "b.csv")
    assert save_locations.current_dir("csv") == chosen


def test_folders_are_remembered_per_kind(tmp_path, preferences):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    save_locations.remember("projects", chosen / "a.dicproj")
    assert save_locations.start_path("presets") == str(save_locations.default_dir("presets"))
    stored = json.loads(preferences.read_text(encoding="utf-8"))
    assert stored["last_save_dirs"] == {"projects": str(chosen)}


def test_a_chosen_folder_is_remembered_as_itself(tmp_path):
    chosen = tmp_path / "frames"
    chosen.mkdir()
    save_locations.remember("processed_images", chosen)
    assert save_locations.start_path("processed_images") == str(chosen)


def test_remembering_keeps_the_other_preferences(tmp_path, preferences):
    preferences.parent.mkdir(parents=True, exist_ok=True)
    preferences.write_text('{"language": "en"}', encoding="utf-8")
    save_locations.remember("videos", tmp_path / "a.avi")
    assert json.loads(preferences.read_text(encoding="utf-8"))["language"] == "en"


def test_a_vanished_folder_falls_back_to_the_default(tmp_path):
    chosen = tmp_path / "gone"
    chosen.mkdir()
    save_locations.remember("reports", chosen / "a.html")
    chosen.rmdir()
    assert save_locations.start_path("reports") == str(save_locations.default_dir("reports"))


@pytest.mark.parametrize("content", ["not json", "[]", '{"last_save_dirs": 3}'])
def test_unreadable_preferences_fall_back_to_the_default(preferences, content):
    preferences.parent.mkdir(parents=True, exist_ok=True)
    preferences.write_text(content, encoding="utf-8")
    assert save_locations.start_path("csv") == str(save_locations.default_dir("csv"))


def test_a_failed_record_does_not_stop_the_save(tmp_path, preferences):
    preferences.parent.mkdir(parents=True, exist_ok=True)
    preferences.write_text("[]", encoding="utf-8")
    save_locations.remember("csv", tmp_path / "a.csv")
    assert preferences.read_text(encoding="utf-8") == "[]"


def test_user_preset_folders_are_the_default_and_the_last_one(tmp_path):
    default = save_locations.default_dir("presets")
    assert save_locations.user_preset_folders() == [default]
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    save_locations.remember("presets", chosen / "a.json")
    assert save_locations.user_preset_folders() == [default, chosen]
    save_locations.remember("presets", save_locations.ensure_default_dir("presets"))
    assert save_locations.user_preset_folders() == [default]


def test_image_preset_list_reads_a_missing_folder_as_empty(tmp_path):
    assert save_locations.image_preset_files(tmp_path / "missing") == []
    assert save_locations.image_preset_files(None) == []
    assert not save_locations.default_dir("presets").exists()


def test_image_preset_list_keeps_every_bundled_file(tmp_path):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    # presets/preprocess holds only what was put there for this list.
    (bundled / "old.json").write_text("{ not read here", encoding="utf-8")
    assert save_locations.image_preset_files(bundled) == [bundled / "old.json"]


def _image_preset(path: Path, *, padding: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"steps": []}' + " " * padding, encoding="utf-8")
    return path


def test_image_preset_list_prefers_the_last_folder(tmp_path):
    """A preset saved in the last folder is the one listed under its name."""
    bundled = tmp_path / "bundled"
    chosen = tmp_path / "chosen"
    _image_preset(bundled / "same.json")
    _image_preset(save_locations.default_dir("presets") / "same.json")
    saved_here = _image_preset(chosen / "same.json")
    save_locations.remember("presets", saved_here)
    assert save_locations.image_preset_files(bundled) == [saved_here]


def test_image_preset_list_keeps_the_user_file_over_the_bundled_one(tmp_path):
    bundled = tmp_path / "bundled"
    _image_preset(bundled / "same.json")
    user = _image_preset(save_locations.default_dir("presets") / "same.json")
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    save_locations.remember("presets", chosen / "a.json")
    assert save_locations.image_preset_files(bundled) == [user]


def test_other_file_in_the_last_folder_does_not_hide_a_preset(tmp_path):
    user = _image_preset(save_locations.default_dir("presets") / "same.json")
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    (chosen / "same.json").write_text('{"method": "ZNCC"}', encoding="utf-8")
    save_locations.remember("presets", chosen / "same.json")
    assert save_locations.image_preset_files(None) == [user]


def test_image_preset_list_leaves_a_large_file_unread(tmp_path, monkeypatch):
    chosen = tmp_path / "chosen"
    limit = save_locations.IMAGE_PRESET_MAX_BYTES
    head = len('{"steps": []}')
    at_limit = _image_preset(chosen / "at_limit.json", padding=limit - head)
    too_large = _image_preset(chosen / "too_large.json", padding=limit - head + 1)
    save_locations.remember("presets", chosen / "a.json")

    read = []
    real_read = Path.read_text

    def recording_read(path, *args, **kwargs):
        read.append(path.name)
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording_read)
    assert save_locations.image_preset_files(None) == [at_limit]
    assert too_large.name not in read


def test_real_analysis_preset_is_not_an_image_preset(main_window):
    folder = save_locations.ensure_default_dir("presets")
    (folder / "analysis.json").write_text(
        json.dumps(main_window._preset_dict(), ensure_ascii=False), encoding="utf-8")
    assert save_locations.image_preset_files(None) == []


def test_snapshot_dialog_prefers_the_configured_image_folder(tmp_path):
    configured = tmp_path / "images"
    configured.mkdir()
    plot_export.save_snapshot_dir(configured)
    assert save_locations.start_path("snapshots", "a.png") == str(configured / "a.png")


# ---------------------------------------------------------------------------
# Unwritable default
# ---------------------------------------------------------------------------

def _block(tmp_path: Path, monkeypatch) -> Path:
    """Make the usual location unusable: a file sits where its folder should be."""
    product = tmp_path / "product"
    product.mkdir()
    (product / "User_Analysis_Output").write_text("a file\n", encoding="ascii")
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", product)
    documents = tmp_path / "documents" / "SHINARI-2D" / "User_Analysis_Output"
    monkeypatch.setattr(save_locations, "_documents_base", lambda: documents)
    return documents


def test_unwritable_default_moves_to_documents_for_this_run(tmp_path, monkeypatch):
    documents = _block(tmp_path, monkeypatch)
    assert save_locations.start_path("csv") == str(documents / "CSV")
    # The rest of the run stays there, for every kind.
    assert save_locations.default_dir("presets") == documents / "Presets"
    assert plot_export.prepare_snapshot_dir() == documents / "Snapshots"


def test_error_is_raised_when_no_location_works(tmp_path, monkeypatch):
    _block(tmp_path, monkeypatch)
    monkeypatch.setattr(save_locations, "_documents_base", lambda: None)
    with pytest.raises(OSError):
        save_locations.ensure_default_dir("csv")
    assert save_locations.start_path("csv", "a.csv") == "a.csv"


def test_a_failed_write_probe_counts_as_unwritable(tmp_path, monkeypatch):
    documents = tmp_path / "documents"
    monkeypatch.setattr(save_locations, "_documents_base", lambda: documents)
    real = save_locations.tempfile.TemporaryFile

    def refuse_usual(*args, dir=None, **kwargs):
        if str(dir).startswith(str(save_locations._usual_base())):
            raise PermissionError(13, "denied")
        return real(*args, dir=dir, **kwargs)

    monkeypatch.setattr(save_locations.tempfile, "TemporaryFile", refuse_usual)
    assert save_locations.ensure_default_dir("videos") == documents / "Videos"


def test_a_folder_the_user_chose_is_not_replaced(tmp_path, monkeypatch):
    _block(tmp_path, monkeypatch)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file\n", encoding="ascii")
    plot_export.save_snapshot_dir(blocked / "images")
    with pytest.raises(OSError):
        plot_export.prepare_snapshot_dir()
    assert save_locations._replacement_base is None


def test_prepare_default_text_only_touches_the_default(tmp_path):
    other = str(tmp_path / "other")
    assert save_locations.prepare_default_text("projects", other) == other
    assert not (tmp_path / "other").exists()
    assert save_locations.prepare_default_text("projects", "") == ""
    shown = str(save_locations.default_dir("projects"))
    assert save_locations.prepare_default_text("projects", shown) == shown
    assert Path(shown).is_dir()


def test_prepare_default_text_shows_the_replacement(tmp_path, monkeypatch):
    documents = _block(tmp_path, monkeypatch)
    shown = str(save_locations.default_dir("csv"))
    assert save_locations.prepare_default_text("csv", shown) == str(documents / "CSV")
    # The text still names the usual folder after the switch.
    assert save_locations.prepare_default_text("csv", shown) == str(documents / "CSV")


def test_earlier_preset_folders_stay_readable_in_the_existing_priority_order(
        tmp_path, monkeypatch):
    usual = save_locations.default_dir("presets")
    docs = tmp_path / "documents"
    alternate = docs / "Presets"
    monkeypatch.setattr(save_locations, "_documents_base", lambda: docs)
    recent = tmp_path / "chosen"
    for folder, dpi in ((usual, 100), (alternate, 200), (recent, 300)):
        _image_preset(folder / "shared.json")
        (folder / "shared.plot_style.json").write_text(json.dumps({"dpi": dpi}))
    image = _image_preset(alternate / "documents-only.json")
    normal_image = _image_preset(usual / "normal-only.json")
    save_locations.remember("presets", recent)

    for replacement, expected_dpi in ((None, 100), (docs, 200)):
        monkeypatch.setattr(save_locations, "_replacement_base", replacement)
        files = save_locations.image_preset_files(None)
        assert files == [image, normal_image, recent / "shared.json"]
        assert plot_export.load_plot_preset("shared").dpi == expected_dpi


@pytest.mark.parametrize("fallback", [False, True])
def test_style_save_confirms_the_actual_existing_file_after_restart(
        app, tmp_path, monkeypatch, fallback):
    folder = (_block(tmp_path, monkeypatch) / "Presets" if fallback
              else save_locations.default_dir("presets"))
    folder.mkdir(parents=True)
    target = folder / "Paper_1.plot_style.json"
    original = b'{"dpi": 451}'
    target.write_bytes(original)
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    asked = []
    answer = QMessageBox.No

    def question(_parent, _title, message, *_):
        asked.append(message)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Paper/1", True))
    try:
        assert dialog._combo_style_preset.findData("Paper_1") >= 0
        assert plot_export.load_plot_preset("Paper_1").dpi == 451
        dialog._plot_settings.dpi = 222
        dialog._on_style_preset_save()
        assert target.read_bytes() == original
        answer = QMessageBox.Yes
        dialog._on_style_preset_save()
        assert len(asked) == 2 and all(str(target) in text for text in asked)
        assert plot_export.load_plot_preset("Paper_1").dpi == 222
    finally:
        dialog.close()
        dialog.deleteLater()


def test_style_save_conflicting_change_during_confirmation_is_preserved(
        app, tmp_path, monkeypatch):
    target = plot_export.save_plot_preset("Paper", plot_export.TimeSeriesPlotSettings())
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    newer = b'{"dpi": 476}'
    warned = []

    def edit_then_confirm(*_):
        target.write_bytes(newer)
        return QMessageBox.Yes

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Paper", True))
    monkeypatch.setattr(QMessageBox, "question", edit_then_confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(args[2]))
    try:
        dialog._on_style_preset_save()
        assert target.read_bytes() == newer
        assert len(warned) == 1
    finally:
        dialog.close()
        dialog.deleteLater()


def test_style_save_reports_an_unavailable_destination_after_name_entry(
        app, tmp_path, monkeypatch):
    _block(tmp_path, monkeypatch)
    monkeypatch.setattr(save_locations, "_documents_base", lambda: None)
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    try:
        for name, ok in (("  ", True), ("Paper", False), ("Paper", True)):
            monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (name, ok))
            dialog._on_style_preset_save()
            assert len(warnings) == int(name == "Paper" and ok)
    finally:
        dialog.close()
        dialog.deleteLater()


# ---------------------------------------------------------------------------
# Name lengths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("short", "short"),
    ("a" * 20, "a" * 20),
    ("a" * 21, "a" * 20),
    ("試験" * 15, "試験" * 10),
    ("\U0001f600" * 11, "\U0001f600" * 10),
    ("a" * 19 + "\U0001f600", "a" * 19),
    ("abc" + " " * 30, "abc"),
    ("a" * 19 + "_b", "a" * 19),
    ("...", "view"),
    ("", "view"),
])
def test_export_stem_counts_utf16_units(name, expected):
    assert export_stem(name) == expected


def test_longest_generated_names_stay_within_the_limits():
    root_units = 100
    base = Path("\\" + save_locations.OUTPUT_FOLDER_NAME)
    assert _units(f"{base}\\{FOLDER_NAMES['snapshots']}\\") == 32

    longest_snapshot = (
        f"{'あ' * save_locations.EXPORT_STEM_UNITS}_f999999_heatmap_temporal_p_correlation"
        "_20261101_235959_9999.png"
    )
    export_work = f".shinari-export-{'0' * 32}-abcdefgh.tmp"
    project_work = ".shinari-project-abcdefgh.tmp"
    journal = f".shinari-export-journal-{'0' * 32}.json"
    names = {
        "snapshots": (longest_snapshot, "timeseries_r9999_c9999_x9999_gamma_max_filtered_9999.png"),
        "csv": ("dic_results_subset_components_9999.csv", export_work, journal),
        "projects": (
            "shinari_project.dicproj",
            project_work,
            f"{'あ' * save_locations.PROJECT_STEM_UNITS}.dicproj",
        ),
        "videos": ("shinari_export.avi", export_work),
        "presets": ("shinari_preset.json", export_work + ".json", f"{'あ' * 64}.plot_style.json"),
        "reports": ("position_spatial_comparison.html", "subset_comparison_report.html"),
    }
    for kind, candidates in names.items():
        for name in candidates:
            added = _units(f"{base}\\{FOLDER_NAMES[kind]}\\{name}")
            assert added <= 120, (kind, name, added)
            assert root_units + added <= 220, (kind, name)
    # The replacement folder in Documents adds "\\SHINARI-2D".
    longest_project = save_locations.project_default_name("あ" * 200)
    documents = _units(
        f"\\{save_locations.PRODUCT_FOLDER_NAME}{base}"
        f"\\{FOLDER_NAMES['projects']}\\{longest_project}")
    assert documents <= 120
    assert root_units + documents <= 220


@pytest.mark.parametrize("name, expected", [
    ("test_01", "test_01.dicproj"),
    ("a.ome", "a.ome.dicproj"),
    ("run1.5mm", "run1.5mm.dicproj"),
    ("あ" * 70, "あ" * 64 + ".dicproj"),
    ("a" * 63 + "\U0001f600", "a" * 63 + ".dicproj"),
    ("a" * 62 + "\U0001f600", "a" * 62 + "\U0001f600.dicproj"),
    ("run_", "run.dicproj"),
    ("...", "shinari_project.dicproj"),
    (" _-", "shinari_project.dicproj"),
    ("", "shinari_project.dicproj"),
])
def test_project_default_name_counts_utf16_units(name, expected):
    assert save_locations.project_default_name(name) == expected


def test_temporary_names_in_the_length_test_match_the_writers():
    source = (REPO_ROOT / "src" / "core" / "io_handler.py").read_text(encoding="utf-8")
    assert 'prefix=".shinari-project-"' in source
    assert 'prefix=f".shinari-export-{transaction_id}-"' in source


# ---------------------------------------------------------------------------
# Save dialogs
# ---------------------------------------------------------------------------

def _capture_save(monkeypatch, result):
    seen = {}

    def fake(parent, caption, start, *args, **kwargs):
        seen["start"] = start
        return result, "selected"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake)
    return seen


def test_preset_save_starts_in_presets_and_is_remembered(main_window, monkeypatch, tmp_path):
    target = tmp_path / "chosen" / "p.json"
    target.parent.mkdir()
    seen = _capture_save(monkeypatch, str(target))
    main_window._save_preset()
    assert seen["start"] == str(
        save_locations.default_dir("presets") / "shinari_preset.json"
    )
    assert target.is_file()
    main_window._save_preset()
    assert seen["start"] == str(target.parent / "shinari_preset.json")


def test_project_save_prefers_the_current_project_path(main_window, monkeypatch, tmp_path):
    seen = _capture_save(monkeypatch, "")
    monkeypatch.setattr(main_window, "_guard_can_save", lambda: True)
    main_window._current_project_path = str(tmp_path / "bound.dicproj")
    main_window._save_project()
    assert seen["start"] == str(tmp_path / "bound.dicproj")
    main_window._current_project_path = None
    main_window._save_project()
    assert seen["start"] == str(
        save_locations.default_dir("projects") / "shinari_project.dicproj"
    )


def test_project_save_offers_the_name_of_the_input(main_window, monkeypatch, tmp_path):
    seen = _capture_save(monkeypatch, "")
    monkeypatch.setattr(main_window, "_guard_can_save", lambda: True)
    monkeypatch.setattr(main_window, "_loader", _FakeLoader(tmp_path / "test_01.avi", "video"))
    main_window._current_project_path = None
    main_window._save_project()
    assert seen["start"] == str(save_locations.default_dir("projects") / "test_01.dicproj")


class _FakeLoader:
    def __init__(self, source_path, mode):
        self.source_path = Path(source_path)
        self.mode = mode


def _processed(tmp_path, stem):
    folder = tmp_path / f"{stem}_preprocessed_3fa9c1d2e4b7"
    folder.mkdir()
    return folder


def _raise_oserror(_path):
    raise OSError("unreadable")


@pytest.mark.parametrize("case, expected", [
    ("video", "test_01.dicproj"),
    ("multipage", "a.ome.dicproj"),
    ("folder", "run1.5mm.dicproj"),
    ("processed_from_video", "test_01.dicproj"),
    ("processed_from_folder", "run1.5mm.dicproj"),
    ("processed_without_source", "test_01.dicproj"),
    ("processed_unreadable", "test_01.dicproj"),
    ("results_only_folder", "run1.5mm.dicproj"),
    ("results_only_video", "test_01.dicproj"),
    ("no_input", "shinari_project.dicproj"),
])
def test_project_default_name(main_window, monkeypatch, tmp_path, case, expected):
    from src.core import imaging

    window = main_window
    video = tmp_path / "test_01.avi"
    video.write_bytes(b"")
    folder = tmp_path / "run1.5mm"
    folder.mkdir()
    loader = None
    if case == "video":
        loader = _FakeLoader(video, "video")
    elif case == "multipage":
        loader = _FakeLoader(tmp_path / "a.ome.tif", "multipage_tif")
    elif case == "folder":
        loader = _FakeLoader(folder, "folder")
    elif case == "processed_from_video":
        loader = _FakeLoader(_processed(tmp_path, "test_01"), "folder")
        monkeypatch.setattr(imaging, "resolve_raw_source", lambda _path: video)
    elif case == "processed_from_folder":
        loader = _FakeLoader(_processed(tmp_path, "run1.5mm"), "folder")
        monkeypatch.setattr(imaging, "resolve_raw_source", lambda _path: folder)
    elif case == "processed_without_source":
        # Not a completed output at its recorded place: the real function
        # returns the folder itself.
        loader = _FakeLoader(_processed(tmp_path, "test_01"), "folder")
    elif case == "processed_unreadable":
        loader = _FakeLoader(_processed(tmp_path, "test_01"), "folder")
        monkeypatch.setattr(imaging, "resolve_raw_source", _raise_oserror)
    monkeypatch.setattr(window, "_loader", loader)
    if case == "results_only_folder":
        monkeypatch.setattr(window, "_loaded_source_path", str(tmp_path / "gone" / "run1.5mm"))
        monkeypatch.setattr(window, "_loaded_source_mode", "folder")
    elif case == "results_only_video":
        monkeypatch.setattr(window, "_loaded_source_path", str(tmp_path / "gone" / "test_01.avi"))
        monkeypatch.setattr(window, "_loaded_source_mode", "video")
    elif loader is None:
        monkeypatch.setattr(window, "_loaded_source_path", "")
        monkeypatch.setattr(window, "_loaded_source_mode", "")
    assert window._default_project_name() == expected


def _open_project(window, monkeypatch, path):
    opened = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(window, "_load_project_path", lambda chosen: opened.append(chosen))
    window._load_project()
    return opened


def test_opening_the_sample_leaves_the_project_folder_at_the_default(
        main_window, monkeypatch, preferences):
    from src.gui.app_window import BUNDLED_SAMPLE_PROJECT_PATH

    assert _open_project(main_window, monkeypatch, BUNDLED_SAMPLE_PROJECT_PATH) == [
        str(BUNDLED_SAMPLE_PROJECT_PATH)]
    assert not preferences.exists() or "last_save_dirs" not in preferences.read_text(encoding="utf-8")
    default = save_locations.default_dir("projects")
    # The save dialog and the Batch destination, whichever is used first.
    assert save_locations.current_dir("projects") == default
    assert save_locations.start_path("projects", "a.dicproj") == str(default / "a.dicproj")


def test_opening_the_sample_keeps_a_folder_the_user_chose(main_window, monkeypatch, tmp_path):
    from src.gui.app_window import BUNDLED_SAMPLE_PROJECT_PATH

    chosen = tmp_path / "work"
    chosen.mkdir()
    save_locations.remember("projects", chosen / "a.dicproj")
    _open_project(main_window, monkeypatch, BUNDLED_SAMPLE_PROJECT_PATH)
    assert save_locations.current_dir("projects") == chosen


def test_opening_a_project_of_the_user_records_its_folder(main_window, monkeypatch, tmp_path):
    project = tmp_path / "work" / "a.dicproj"
    project.parent.mkdir()
    project.write_bytes(b"")
    _open_project(main_window, monkeypatch, project)
    assert save_locations.current_dir("projects") == project.parent


def test_cancelling_a_dialog_records_nothing(main_window, monkeypatch, preferences):
    _capture_save(monkeypatch, "")
    main_window._save_preset()
    assert not preferences.exists() or "last_save_dirs" not in preferences.read_text(encoding="utf-8")


def test_batch_panel_shows_the_default_folders_without_creating_them(main_window):
    panel = main_window._batch_panel
    assert panel._edit_output.text() == str(save_locations.default_dir("projects"))
    assert panel._edit_csv.text() == str(save_locations.default_dir("csv"))
    assert not save_locations.default_dir("projects").exists()


def test_batch_folder_choice_is_remembered_for_the_next_window(main_window, monkeypatch, tmp_path):
    panel = main_window._batch_panel
    chosen = tmp_path / "batch"
    chosen.mkdir()
    seen = {}

    def fake(parent, title, start):
        seen["start"] = start
        return str(chosen)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", fake)
    panel._pick_output_folder()
    # The default did not exist, so it was created for the dialog to open in.
    assert seen["start"] == str(save_locations.default_dir("projects"))
    assert panel._edit_output.text() == str(chosen)
    assert save_locations.current_dir("projects") == chosen


# ---------------------------------------------------------------------------
# Notice
# ---------------------------------------------------------------------------

def _prepare_png_save(window, monkeypatch):
    monkeypatch.setattr(
        window, "_compose_display_image",
        lambda update_side_panels=False: np.zeros((20, 30, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(window, "_selected_display_mode", lambda: "normal")
    monkeypatch.setattr(window, "_selected_overlay_key", lambda: "exx")


def _notices(window):
    return window.findChildren(SaveNotice)


def test_image_save_shows_the_folder_and_a_new_save_updates_the_same_notice(
        main_window, monkeypatch):
    _prepare_png_save(main_window, monkeypatch)
    main_window.resize(820, 620)
    main_window.show()
    main_window._export_view_png()
    main_window._export_view_png()
    assert len(_notices(main_window)) == 1
    notice = _notices(main_window)[0]
    assert notice.isVisible()
    assert notice._timer.isActive()
    folder = save_locations.default_dir("snapshots")
    assert notice._folder == folder
    saved = sorted(folder.glob("view_*.png"))
    assert len(saved) == 2
    assert notice.toolTip() in {str(path) for path in saved}
    assert main_window.rect().contains(notice.geometry())
    assert notice.focusPolicy() == Qt.NoFocus
    assert notice._button.focusPolicy() == Qt.NoFocus


def test_notice_fits_a_small_window_and_keeps_its_place_on_resize(main_window):
    main_window.resize(820, 620)
    main_window.show()
    notice = show_save_notice(main_window, Path("C:/" + "long_folder/" * 20 + "image.png"))
    assert main_window.rect().contains(notice.geometry())
    assert notice.width() <= 440
    assert notice._location.text() != str(notice._folder)
    # The first notice of a window is the one that used to be cut at its end.
    assert notice._location.sizeHint().width() <= notice._location.width()
    main_window.resize(900, 700)
    assert main_window.rect().contains(notice.geometry())
    assert notice.geometry().right() > main_window.width() - 40


CONTROL_TYPES = (QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit)


def _shown_controls(window):
    """Each control that can be seen, with the part of the window it shows in."""
    shown = []
    for widget in window.findChildren(QWidget):
        if isinstance(widget, CONTROL_TYPES) and widget.isVisible():
            part = widget.visibleRegion().boundingRect()
            if not part.isEmpty():
                shown.append((widget, QRect(widget.mapTo(window, part.topLeft()), part.size())))
    return shown


def _pane_rect(window):
    pane = window._view_pane
    return QRect(pane.mapTo(window, QPoint(0, 0)), pane.size())


def _build_window(size):
    from src.gui.app_window import MainWindow

    window = MainWindow()
    # Keeps the window off the desktop when the real platform is used to measure.
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(*size)
    window.show()
    QApplication.processEvents()
    return window


def _close_window(window):
    window._shell_force_close = True
    assert window.close()
    window.deleteLater()


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("size", [(820, 620), (1100, 760), (1320, 880)])
def test_image_save_notice_covers_no_control(app, monkeypatch, language, size):
    monkeypatch.setattr(i18n, "_LANG", language)
    window = _build_window(size)
    try:
        _prepare_png_save(window, monkeypatch)
        controls = _shown_controls(window)
        assert controls
        window._export_view_png()
        notice = _notices(window)[0]
        assert notice.isVisible()
        assert [widget for widget, part in controls
                if part.intersects(notice.geometry())] == []
        assert _pane_rect(window).contains(notice.geometry())
    finally:
        _close_window(window)


def test_notice_keeps_the_folder_readable_in_the_smallest_window(main_window, monkeypatch):
    _prepare_png_save(main_window, monkeypatch)
    main_window.resize(820, 620)
    main_window.show()
    QApplication.processEvents()
    main_window._export_view_png()
    notice = _notices(main_window)[0]
    # The image alone leaves the path about 70 px; with the colorbar it has more.
    assert notice.width() == _pane_rect(main_window).width() - 32
    assert notice.width() > 300


def test_image_notice_follows_the_display_area(main_window, monkeypatch):
    _prepare_png_save(main_window, monkeypatch)
    main_window.resize(1100, 760)
    main_window.show()
    QApplication.processEvents()
    main_window._export_view_png()
    notice = _notices(main_window)[0]
    sizes = main_window._viewport_splitter.sizes()
    main_window._viewport_splitter.setSizes([sizes[0] - 120, sizes[1] + 120])
    QApplication.processEvents()
    assert main_window._viewport_splitter.sizes() != sizes
    assert _pane_rect(main_window).contains(notice.geometry())


def test_image_notice_stays_on_top_when_the_image_area_is_replaced(main_window, monkeypatch):
    _prepare_png_save(main_window, monkeypatch)
    main_window.resize(820, 620)
    main_window.show()
    QApplication.processEvents()
    main_window._export_view_png()
    notice = _notices(main_window)[0]
    main_window._viewport._replace_heatmap_viewport(QWidget(main_window._viewport))
    QApplication.processEvents()
    assert notice.isVisible()
    assert main_window.childAt(notice.geometry().center()) in (
        notice, notice._title, notice._location, notice._button)


def test_image_notice_keeps_clear_of_the_cancel_button(main_window, monkeypatch):
    _prepare_png_save(main_window, monkeypatch)
    main_window.resize(820, 620)
    main_window.show()
    QApplication.processEvents()
    main_window._export_view_png()
    notice = _notices(main_window)[0]
    lower = notice.geometry()
    busy = main_window._busy
    cancel = busy.cancel_button()

    def assert_clear():
        assert cancel.isVisible()
        place = QRect(cancel.mapTo(main_window, QPoint(0, 0)), cancel.size())
        assert not notice.geometry().intersects(place)
        assert _pane_rect(main_window).contains(notice.geometry())

    # A run that starts while the notice is shown, then a save during the run.
    busy.show_busy("解析中…", 10.0, sub="フレーム 1/10")
    QApplication.processEvents()
    assert_clear()
    main_window._export_view_png()
    QApplication.processEvents()
    assert_clear()
    busy.hide_busy()
    QApplication.processEvents()
    assert notice.geometry() == lower


def test_notice_widens_only_in_a_large_window(main_window):
    path = Path("C:/" + "long_folder/" * 20 + "image.png")
    main_window.resize(1320, 880)
    main_window.show()
    QApplication.processEvents()
    notice = show_save_notice(main_window, path, within=main_window._view_pane)
    assert 440 < notice.width() <= 720
    assert _pane_rect(main_window).contains(notice.geometry())
    main_window.resize(1319, 880)
    QApplication.processEvents()
    assert notice.width() == 440


def test_notice_width_follows_the_top_level_window(app):
    """A tab of the shell is a little narrower than the window it sits in."""
    outer = QWidget()
    try:
        outer.resize(1320, 880)
        host = QWidget(outer)
        host.setGeometry(4, 4, 1312, 872)
        notice = show_save_notice(host, Path("C:/" + "long_folder/" * 20 + "image.png"))
        assert notice.width() == 720
    finally:
        outer.deleteLater()


def test_notice_does_not_cover_the_status_bar(main_window):
    main_window.resize(820, 620)
    main_window.show()
    notice = show_save_notice(main_window, "C:/data/image.png")
    assert notice.geometry().bottom() < main_window.statusBar().geometry().top()


def test_failed_save_keeps_the_dialog_and_shows_no_notice(main_window, monkeypatch, tmp_path):
    _prepare_png_save(main_window, monkeypatch)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file\n", encoding="ascii")
    plot_export.save_snapshot_dir(blocked / "images")
    calls = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: calls.append(a))
    main_window._export_view_png()
    assert len(calls) == 1
    assert _notices(main_window) == []


def test_failed_save_closes_the_notice_of_the_last_save(main_window, monkeypatch, tmp_path):
    _prepare_png_save(main_window, monkeypatch)
    main_window.show()
    main_window._export_view_png()
    notice = _notices(main_window)[0]
    assert notice.isVisible()
    blocked = tmp_path / "blocked"
    blocked.write_text("a file\n", encoding="ascii")
    plot_export.save_snapshot_dir(blocked / "images")
    shown_with_error = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *a, **k: shown_with_error.append(notice.isVisible()))
    main_window._export_view_png()
    assert shown_with_error == [False]
    assert not notice._timer.isActive()


def test_failed_background_save_closes_the_notice(main_window, monkeypatch):
    main_window.show()
    notice = show_save_notice(main_window, "C:/data/image.png")
    monkeypatch.setattr(main_window, "_accept_owned_worker_signal", lambda _name: True)
    shown_with_error = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *a, **k: shown_with_error.append(notice.isVisible()))
    main_window._on_io_failed("failed")
    assert shown_with_error == [False]


def test_a_new_save_shows_a_dismissed_notice_again(main_window):
    main_window.show()
    notice = show_save_notice(main_window, "C:/data/image.png")
    dismiss_save_notice(main_window)
    assert not notice.isVisible()
    assert show_save_notice(main_window, "C:/data/b.png") is notice
    assert notice.isVisible() and notice._timer.isActive()


def test_dismissing_without_a_notice_does_nothing(main_window):
    dismiss_save_notice(main_window)
    assert _notices(main_window) == []


def test_notice_opens_the_folder_and_reports_a_failure(main_window, monkeypatch):
    notice = show_save_notice(main_window, "C:/data/image.png")
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    notice._button.click()
    assert opened == [str(Path("C:/data"))]

    def refuse(_path):
        raise OSError(5, "denied")

    calls = []
    monkeypatch.setattr(os, "startfile", refuse, raising=False)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: calls.append(a))
    notice._button.click()
    assert len(calls) == 1
    assert "denied" not in calls[0][2]


def test_notice_hides_itself(main_window):
    notice = show_save_notice(main_window, "C:/data/image.png")
    notice._timer.setInterval(1)
    notice._timer.timeout.emit()
    assert not notice.isVisible()


def _timeseries_dialog(tmp_path, monkeypatch, *, exported=True):
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    plot_export.save_snapshot_dir(tmp_path / "images")
    dialog = SubsetTimeSeriesDialog()
    dialog._results = [object()]

    def fake_export(_field, target):
        if exported:
            Path(target).write_bytes(b"png")
        return exported

    monkeypatch.setattr(dialog, "_export_one", fake_export)
    return dialog


def test_timeseries_one_click_save_shows_one_notice(app, monkeypatch, tmp_path):
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    try:
        dialog.resize(820, 620)
        dialog.show()
        dialog._on_export_current()
        dialog._on_export_current()
        assert len(_notices(dialog)) == 1
        notice = _notices(dialog)[0]
        assert notice._folder == tmp_path / "images"
        assert notice.isVisible()
        assert dialog.rect().contains(notice.geometry())
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("size", [(820, 620), (1040, 620), (1100, 760), (1320, 880)])
def test_timeseries_notice_stays_on_the_graph(app, monkeypatch, tmp_path, size):
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    # A short path: the label above the graph would otherwise widen the dialog.
    monkeypatch.setattr(timeseries_dialog, "prepare_snapshot_dir", lambda: Path("C:/d"))
    monkeypatch.setattr(
        timeseries_dialog, "unique_export_path", lambda folder, base, ext: folder / "a.png")
    monkeypatch.setattr(dialog, "_export_one", lambda _field, _target: True)
    dialog.setStyleSheet(get_app_style())  # What it inherits from the main window.
    bottom_row = (dialog._btn_open_dir, dialog._btn_export,
                  dialog._btn_export_batch, dialog._btn_export_as)

    def assert_clear():
        notice = _notices(dialog)[0]
        view = dialog._canvas_scroll
        assert QRect(view.mapTo(dialog, QPoint(0, 0)), view.size()).contains(notice.geometry())
        for button in bottom_row:
            assert dialog.childAt(button.geometry().center()) is button

    try:
        dialog.resize(*size)
        dialog.show()
        dialog._on_export_current()
        assert_clear()
        dialog.resize(size[0] + 80, size[1] + 60)
        assert_clear()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_timeseries_failed_save_shows_no_notice(app, monkeypatch, tmp_path):
    dialog = _timeseries_dialog(tmp_path, monkeypatch, exported=False)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    try:
        dialog._on_export_current()
        assert _notices(dialog) == []
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("failure", ["unavailable", "exception"])
def test_timeseries_failed_save_closes_the_last_notice(app, monkeypatch, tmp_path, failure):
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    try:
        dialog.show()
        dialog._on_export_current()
        notice = _notices(dialog)[0]
        assert notice.isVisible()

        def fail(_field, _target):
            if failure == "exception":
                raise OSError(5, "denied")
            return False

        monkeypatch.setattr(dialog, "_export_one", fail)
        shown_with_error = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **k: shown_with_error.append(notice.isVisible()))
        dialog._on_export_current()
        assert shown_with_error == [False]
    finally:
        dialog.close()
        dialog.deleteLater()


def test_timeseries_save_as_starts_in_the_image_folder_and_is_remembered(
        app, monkeypatch, tmp_path):
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    (tmp_path / "images").mkdir()
    chosen = tmp_path / "graphs" / "graph.pdf"
    chosen.parent.mkdir()
    seen = _capture_save(monkeypatch, str(chosen))
    try:
        dialog._on_export_save_as()
        assert Path(seen["start"]).parent == tmp_path / "images"
        dialog._on_export_save_as()
        assert Path(seen["start"]).parent == chosen.parent
    finally:
        dialog.close()
        dialog.deleteLater()


def test_timeseries_style_is_saved_in_the_presets_folder(app, monkeypatch, tmp_path):
    dialog = _timeseries_dialog(tmp_path, monkeypatch)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("論文用", True))
    asked = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.Yes)
    try:
        dialog._on_style_preset_save()
        path = save_locations.default_dir("presets") / "論文用.plot_style.json"
        assert path.is_file()
        assert dialog._combo_style_preset.currentData() == "論文用"
        assert asked == []
        dialog._on_style_preset_save()
        assert len(asked) == 1
        assert str(path) in asked[0][2]
    finally:
        dialog.close()
        dialog.deleteLater()
