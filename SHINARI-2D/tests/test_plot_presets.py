"""
test_plot_presets.py
====================
Tests for the persistence helpers for the image export folder
(snapshot_dir) and export style presets (the Presets folder, and
presets/plot_styles/*.json from earlier versions).

Run with:
    python -m pytest tests/test_plot_presets.py -v
"""

import json
from pathlib import Path

import pytest

import src.gui.plot_export as pe
from src.gui import save_locations
from src.gui.plot_export import (
    TimeSeriesPlotSettings,
    delete_plot_preset,
    list_plot_presets,
    load_plot_preset,
    load_snapshot_dir,
    plot_preset_name,
    plot_preset_target,
    prepare_snapshot_dir,
    save_plot_preset,
    save_snapshot_dir,
    unique_export_path,
)


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    """Isolate plot_export's persistence location to a temporary folder."""
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    monkeypatch.setattr(pe, "PLOT_PRESET_DIR", tmp_path / "presets" / "plot_styles")
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", tmp_path)
    return tmp_path


class TestSnapshotDir:
    def test_default(self, tmp_env):
        assert load_snapshot_dir() == tmp_env / "User_Analysis_Output" / "Snapshots"
        assert not (tmp_env / "User_Analysis_Output").exists()

    def test_save_and_load_absolute(self, tmp_env):
        target = tmp_env / "my_images"
        save_snapshot_dir(target)
        assert load_snapshot_dir() == target
        # The stored preference contains the absolute export path.
        data = json.loads(pe._PREF_PATH.read_text(encoding="utf-8"))
        assert data["snapshot_dir"] == str(target)

    def test_prepare_creates_the_default_folder(self, tmp_env):
        folder = prepare_snapshot_dir()
        assert folder == tmp_env / "User_Analysis_Output" / "Snapshots"
        assert folder.is_dir()

    def test_prepare_keeps_a_folder_the_user_chose(self, tmp_env):
        target = tmp_env / "chosen" / "images"
        save_snapshot_dir(target)
        assert prepare_snapshot_dir() == target
        assert target.is_dir()
        assert not (tmp_env / "User_Analysis_Output").exists()

    def test_relative_resolved_against_repo_root(self, tmp_env):
        save_snapshot_dir("rel_exports")
        assert load_snapshot_dir() == tmp_env / "rel_exports"

    def test_preserves_other_keys(self, tmp_env):
        pe._PREF_PATH.parent.mkdir(parents=True, exist_ok=True)
        pe._PREF_PATH.write_text('{"language": "en"}', encoding="utf-8")
        save_snapshot_dir(tmp_env / "x")
        data = json.loads(pe._PREF_PATH.read_text(encoding="utf-8"))
        assert data["language"] == "en"


class TestUniqueExportPath:
    def test_no_collision(self, tmp_path):
        p = unique_export_path(tmp_path, "graph")
        assert p == tmp_path / "graph.png"

    def test_collision_appends_counter(self, tmp_path):
        (tmp_path / "graph.png").write_bytes(b"x")
        (tmp_path / "graph_1.png").write_bytes(b"x")
        p = unique_export_path(tmp_path, "graph")
        assert p == tmp_path / "graph_2.png"


class TestPlotStylePresets:
    def test_roundtrip(self, tmp_env):
        s = TimeSeriesPlotSettings()
        s.dpi = 450
        s.label_fontsize = 19
        path = save_plot_preset("論文用", s)
        assert path.exists()
        assert "論文用" in list_plot_presets()
        loaded = load_plot_preset("論文用")
        assert loaded is not None
        assert loaded.dpi == 450
        assert loaded.label_fontsize == 19

    def test_tick_step_roundtrip(self, tmp_env):
        """The tick-step fields are saved and restored (default None = automatic)."""
        assert TimeSeriesPlotSettings().xtick_step is None
        assert TimeSeriesPlotSettings().ytick_step is None
        s = TimeSeriesPlotSettings()
        s.xtick_step = 0.5
        s.ytick_step = 0.02
        save_plot_preset("tick", s)
        loaded = load_plot_preset("tick")
        assert loaded.xtick_step == 0.5
        assert loaded.ytick_step == 0.02

    def test_name_sanitized(self, tmp_env):
        s = TimeSeriesPlotSettings()
        path = save_plot_preset('a/b:c*?"<>|', s)
        assert path.parent == save_locations.default_dir("presets")
        assert "/" not in path.name and ":" not in path.name
        # A whitespace-only name becomes 'preset'.
        p2 = save_plot_preset("   ", s)
        assert plot_preset_name(p2) == "preset"

    def test_missing_returns_none(self, tmp_env):
        assert load_plot_preset("存在しない") is None

    def test_unknown_keys_ignored_and_missing_defaulted(self, tmp_env):
        pe.PLOT_PRESET_DIR.mkdir(parents=True, exist_ok=True)
        (pe.PLOT_PRESET_DIR / "old.json").write_text(
            json.dumps({"dpi": 222, "no_such_field": 1}), encoding="utf-8")
        loaded = load_plot_preset("old")
        assert loaded is not None
        assert loaded.dpi == 222
        # The missing width field falls back to its default.
        assert loaded.figsize_w_cm == TimeSeriesPlotSettings().figsize_w_cm

    def test_delete(self, tmp_env):
        save_plot_preset("tmp", TimeSeriesPlotSettings())
        assert delete_plot_preset("tmp") is True
        assert "tmp" not in list_plot_presets()
        assert delete_plot_preset("tmp") is False

    def test_corrupt_json_returns_none(self, tmp_env):
        pe.PLOT_PRESET_DIR.mkdir(parents=True, exist_ok=True)
        (pe.PLOT_PRESET_DIR / "broken.json").write_text("{ broken", encoding="utf-8")
        assert load_plot_preset("broken") is None
        # The invalid JSON file is still included in the preset listing.
        assert "broken" in list_plot_presets()


class TestPlotStylePresetFolders:
    """A style is saved beside the other presets and an old one stays usable."""

    @staticmethod
    def _old_style(name, dpi):
        pe.PLOT_PRESET_DIR.mkdir(parents=True, exist_ok=True)
        path = pe.PLOT_PRESET_DIR / f"{name}.json"
        path.write_text(json.dumps({"dpi": dpi}), encoding="utf-8")
        return path

    def test_a_new_style_goes_to_the_presets_folder(self, tmp_env):
        path = save_plot_preset("論文用", TimeSeriesPlotSettings())
        assert path.parent == tmp_env / "User_Analysis_Output" / "Presets"
        assert path.name == "論文用.plot_style.json"
        assert path == plot_preset_target("論文用")
        assert not pe.PLOT_PRESET_DIR.exists()
        assert save_locations.current_dir("presets") == path.parent

    def test_listing_creates_no_folder(self, tmp_env):
        assert list_plot_presets() == []
        assert not (tmp_env / "User_Analysis_Output").exists()

    def test_an_old_style_is_listed_and_loaded(self, tmp_env):
        old = self._old_style("旧スタイル", 321)
        assert list_plot_presets() == ["旧スタイル"]
        assert load_plot_preset("旧スタイル").dpi == 321
        assert delete_plot_preset("旧スタイル") is True
        assert not old.exists()

    def test_the_user_folder_wins_over_an_old_style_of_the_same_name(self, tmp_env):
        old = self._old_style("same", 111)
        s = TimeSeriesPlotSettings()
        s.dpi = 222
        path = save_plot_preset("same", s)
        assert list_plot_presets() == ["same"]
        assert load_plot_preset("same").dpi == 222
        assert old.is_file()
        # The file on the list goes first; the old one is then offered again.
        assert delete_plot_preset("same") is True
        assert not path.exists() and old.is_file()
        assert load_plot_preset("same").dpi == 111

    def test_a_style_leaves_other_presets_of_the_same_name_alone(self, tmp_env):
        folder = save_locations.ensure_default_dir("presets")
        pipeline = folder / "same.json"
        pipeline.write_text('{"schema_version": "1.0", "steps": []}', encoding="utf-8")
        save_plot_preset("same", TimeSeriesPlotSettings())
        assert json.loads(pipeline.read_text(encoding="utf-8"))["steps"] == []
        assert list_plot_presets() == ["same"]
        assert load_plot_preset("same") is not None
        # The other kinds of presets are not offered as styles.
        (folder / "analysis.json").write_text('{"method": "ZNCC"}', encoding="utf-8")
        assert list_plot_presets() == ["same"]

    def test_the_image_preset_lists_do_not_offer_a_style(self, tmp_env):
        save_plot_preset("style", TimeSeriesPlotSettings())
        assert save_locations.image_preset_files(None) == []

    def test_a_style_saved_after_a_folder_change_stays_listed(self, tmp_env):
        chosen = tmp_env / "chosen"
        chosen.mkdir()
        path = save_plot_preset("one", TimeSeriesPlotSettings())
        save_locations.remember("presets", chosen / "image_preset.json")
        assert path.parent != chosen
        assert list_plot_presets() == ["one"]

    def test_saving_a_style_does_not_touch_the_last_folder(self, tmp_env):
        """No dialog chose the Presets folder, so the file dialogs stay where they were."""
        save_plot_preset("first", TimeSeriesPlotSettings())
        assert "last_save_dirs" not in (
            json.loads(pe._PREF_PATH.read_text(encoding="utf-8"))
            if pe._PREF_PATH.exists() else {})

        chosen = tmp_env / "chosen"
        chosen.mkdir()
        save_locations.remember("presets", chosen / "image_preset.json")
        save_plot_preset("second", TimeSeriesPlotSettings())
        assert save_locations.current_dir("presets") == chosen
        assert save_locations.start_path("presets") == str(chosen)

    def test_a_saved_style_is_the_one_loaded_beside_the_last_folder(self, tmp_env):
        """The new order of the image lists does not reach the styles."""
        chosen = tmp_env / "chosen"
        chosen.mkdir()
        (chosen / plot_preset_target("same").name).write_text(
            json.dumps({"dpi": 111}), encoding="utf-8")
        save_locations.remember("presets", chosen / "image_preset.json")
        s = TimeSeriesPlotSettings()
        s.dpi = 222
        save_plot_preset("same", s)
        assert load_plot_preset("same").dpi == 222

    @pytest.mark.parametrize("in_documents", [False, True])
    def test_longest_saved_name_and_actual_work_paths(self, tmp_env, monkeypatch, in_documents):
        from src.core import io_handler

        docs = tmp_env / "documents"
        if in_documents:
            monkeypatch.setattr(save_locations, "_documents_base",
                                lambda: docs / "SHINARI-2D" / "User_Analysis_Output")
            (tmp_env / "User_Analysis_Output").write_bytes(b"blocked")
        base = docs if in_documents else tmp_env
        observed = set()
        real_replace = io_handler.os.replace

        def record_replace(source, target):
            observed.update((Path(source), Path(target)))
            return real_replace(source, target)

        monkeypatch.setattr(io_handler.os, "replace", record_replace)
        settings = TimeSeriesPlotSettings()
        name = "あ" + "😀" * 40
        path = save_plot_preset(name, settings)
        save_plot_preset(name, settings)  # Include the backup of an existing style.
        assert plot_preset_name(path) == "あ" + "😀" * 31
        for ending in (".tmp.json", ".bak", ".journal.tmp", ".plot_style.json"):
            assert any(item.name.endswith(ending) for item in observed)
        # Japanese characters reach both exact limits of the generated stem.
        long_path = save_plot_preset("あ" * 200, settings)
        observed.add(long_path)
        assert len(plot_preset_name(long_path)) == (63 if in_documents else 64)
        for item in observed:
            relative = "\\" + str(item.relative_to(base))
            units = len(relative.encode("utf-16-le")) // 2
            assert units <= 120 and 100 + units <= 220, relative
        assert load_plot_preset("あ" * 200) is not None

    def test_existing_long_documents_name_keeps_its_own_confirmation(self, tmp_env, monkeypatch):
        documents = tmp_env / "documents" / "SHINARI-2D" / "User_Analysis_Output"
        monkeypatch.setattr(save_locations, "_documents_base", lambda: documents)
        (tmp_env / "User_Analysis_Output").write_bytes(b"blocked")
        folder = documents / "Presets"
        folder.mkdir(parents=True)
        old_name = "あ" * 64
        old_file = folder / (old_name + ".plot_style.json")
        before = b'{"dpi": 451}'
        old_file.write_bytes(before)
        assert load_plot_preset(old_name).dpi == 451
        asked = []
        settings = TimeSeriesPlotSettings(dpi=222)
        assert save_plot_preset(old_name, settings,
                                confirm_overwrite=lambda path: asked.append(path) or False) is None
        assert asked == [old_file] and old_file.read_bytes() == before
        assert save_plot_preset(old_name, settings, confirm_overwrite=lambda path: True) == old_file
        assert load_plot_preset(old_name).dpi == 222
        assert list_plot_presets() == [old_name]
