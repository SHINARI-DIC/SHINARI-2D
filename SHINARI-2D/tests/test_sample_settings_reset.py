"""Regression checks for bundled-sample settings and user input.

Image-folder input on a sample tab restores new-tab analysis settings and ROI
limits, and displays a reset notice, including when the folder is dropped.  Opening
the bundled sample from the file menu also marks it as a template.  Loading
a copied user project or a preset retains its settings for the next input.
Batch startup rejects inherited sample settings and displays guidance.
A project that fails to open leaves the displayed sample as the logo, and a
failed load of the sample leaves a user's project without the sample's field.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.main as main_module


_IGNORED_KEYS = {
    # Derived from the newly opened images or from result picking.
    "roi", "frame_end", "subset_pins", "subset_active_pin",
}

_SAMPLE_RESET_NOTICE = "サンプルの解析設定を初期値に戻しました。"
_BATCH_SAMPLE_GUIDANCE = "現在の解析設定は同梱サンプル用です。"


def _sample_path() -> Path:
    return main_module._ROOT / "samples" / "SHINARI-Logo-2D.dicproj"


def _write_sequence(
    folder: Path, count: int = 4, *, height: int = 48, width: int = 64,
) -> Path:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(3)
    base = (rng.random((height, width)) * 255).astype(np.uint8)
    for index in range(count):
        image = np.roll(base, index, axis=1)
        assert cv2.imwrite(str(folder / f"img_{index:03d}.tif"), image)
    return folder


def _wait_until_presented(window, timeout: float = 10.0) -> None:
    """Wait until the requested frame and its prepared values are on screen.

    Project I/O completes before the asynchronous background and display-value
    preparation, so the displayed result is checked after that frame is shown.
    """
    from PySide6.QtTest import QTest

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        playback = window._playback
        index = None if playback is None else playback.index()
        if (window._pending_playback_display is None
                and (index is None
                     or (window._presented_frame_index == index
                         and window._current_result
                         is window._lookup_result_for_index(index)))):
            return
        QTest.qWait(5)
    pytest.fail("the requested frame was not presented after loading")


def _finish_project_load(window, app) -> None:
    worker = window._io_thread
    assert worker is not None and worker.wait(10000)
    for _ in range(100):
        app.processEvents()
        if window._io_thread is None:
            break
    assert window._io_thread is None
    assert window._results
    _wait_until_presented(window)


def _load_project(window, app, path: Path, **kwargs) -> None:
    assert window._load_project_path(str(path), **kwargs)
    _finish_project_load(window, app)


def _load_sample(window, app) -> None:
    """Open the sample as the first launch does."""

    _load_project(
        window, app, _sample_path(),
        bind_save_path=False, bundled_sample=True,
    )


def _comparable(preset: dict) -> dict:
    return {k: v for k, v in preset.items() if k not in _IGNORED_KEYS}


def _write_project_from_sample(folder: Path, name: str, change=None) -> Path:
    """Write a user's project with the sample's results and images to ``folder``.

    ``change`` receives the stored settings and may modify them.
    """
    folder.mkdir(parents=True)
    shutil.copy2(
        _sample_path().with_suffix(".tif"), folder / "SHINARI-Logo-2D.tif"
    )
    target = folder / name
    with zipfile.ZipFile(_sample_path()) as archive:
        members = [(info.filename, archive.read(info)) for info in archive.infolist()]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for member, data in members:
            if member == "project.json" and change is not None:
                payload = json.loads(data.decode("utf-8"))
                change(payload["preset"])
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            archive.writestr(member, data)
    return target


def _settle_project_load(window, app) -> None:
    """Wait until a project load has ended, whether it succeeded or failed."""
    worker = window._io_thread
    assert worker is not None and worker.wait(10000)
    for _ in range(100):
        app.processEvents()
        if window._io_thread is None:
            break
    assert window._io_thread is None
    _wait_until_presented(window)


def _overlay_fields(window) -> list:
    combo = window._combo_overlay
    return [combo.itemData(index) for index in range(combo.count())]


def _logo_view_settings(window) -> dict:
    """Everything that makes the sample's view the logo, as shown on screen."""
    return {
        "field": window._selected_overlay_key(),
        "fields": _overlay_fields(window),
        "assumption": window._incompressibility_mode(),
        "colormap": window._combo_overlay_cmap.currentData(),
        "display": window._selected_display_mode(),
        "range":(window._spin_cbar_min.value(), window._spin_cbar_max.value()),
        "opacity": window._slider_opacity.value(),
        "frame": window._playback.index(),
        "last_result": window._current_result is window._results[-1],
    }


@pytest.fixture
def quiet_window(main_window, monkeypatch):
    monkeypatch.setattr(
        main_window, "_request_raw_finite_strain_cache", lambda *args: None
    )
    monkeypatch.setattr(
        main_window, "_prewarm_corrected_results_cache", lambda *args: None
    )
    return main_window


def test_app_window_names_the_same_sample_file_as_first_launch() -> None:
    from src.gui.app_window import BUNDLED_SAMPLE_PROJECT_PATH

    assert BUNDLED_SAMPLE_PROJECT_PATH.resolve() == (
        main_module.SAMPLE_PROJECT_PATH.resolve()
    )
    assert BUNDLED_SAMPLE_PROJECT_PATH.is_file()


def test_new_input_on_sample_tab_starts_from_new_tab_settings(
    quiet_window, app, tmp_path,
):
    window = quiet_window
    new_tab = _comparable(window._new_tab_preset)
    _load_sample(window, app)
    sample_settings = _comparable(window._preset_dict())
    changed = sorted(k for k in new_tab if new_tab[k] != sample_settings.get(k))
    # Otherwise this test could not detect a carried-over setting.
    assert changed, "the bundled sample should differ from a new tab"
    assert window._settings_from_bundled_sample is True

    messages: list[str] = []
    original_show = window.statusBar().showMessage
    window.statusBar().showMessage = (
        lambda text, *args: (messages.append(str(text)), original_show(text, *args))
    )
    try:
        loaded = window._load_media_path(_write_sequence(tmp_path / "user_images"))
    finally:
        del window.statusBar().showMessage

    assert loaded is True
    assert window._loader is not None
    assert _comparable(window._preset_dict()) == new_tab
    assert _SAMPLE_RESET_NOTICE in messages
    assert window.statusBar().currentMessage() == _SAMPLE_RESET_NOTICE
    assert window._settings_from_bundled_sample is False
    assert window._incompressibility_mode() is None
    assert window._combo_overlay.findData("ezz") == -1

    # The reset happens once; the user's next input keeps the current values.
    window._spin_subset.setValue(window._spin_subset.value() + 2)
    kept = window._spin_subset.value()
    assert window._load_media_path(
        _write_sequence(tmp_path / "second_images")
    ) is False
    assert window._spin_subset.value() == kept


def test_another_input_clears_the_sample_range_from_the_limit_boxes(
    main_window, app, tmp_path,
) -> None:
    window = main_window
    window._confirm_replace_results = lambda: True
    _load_sample(window, app)
    assert (window._spin_cbar_min.value(), window._spin_cbar_max.value()) == (-0.03, 0.03)

    assert window._load_media_path(_write_sequence(tmp_path / "images")) is not None
    app.processEvents()
    assert (window._spin_cbar_min.value(), window._spin_cbar_max.value()) == (0.0, 0.0)
    assert window._color_limit_overrides == {}
    # Showing nothing is not an edit, and a typed end keeps only what was typed.
    window._spin_cbar_max.setValue(0.5)
    assert list(window._color_limit_overrides.values()) == [(0.0, 0.5)]


def test_sample_range_ends_with_the_sample_when_its_settings_are_kept(
    main_window, app, tmp_path,
) -> None:
    window = main_window
    window._confirm_replace_results = lambda: True
    _load_sample(window, app)
    # A loaded preset or a saved sample keeps the settings for the next input.
    window._settings_from_bundled_sample = False

    assert window._load_media_path(_write_sequence(tmp_path / "images")) is not None
    app.processEvents()
    assert window._color_limit_overrides == {}
    assert (window._spin_cbar_min.value(), window._spin_cbar_max.value()) == (0.0, 0.0)


def test_roi_after_sample_matches_a_new_tab_for_an_input_larger_than_the_sample(
    quiet_window, app, tmp_path,
):
    """ROI fields support input images larger than the bundled sample."""
    from src.gui.app_window import MainWindow

    window = quiet_window
    _load_sample(window, app)
    sample_height, sample_width = window._image_size
    height, width = 600, 800
    assert height > sample_height and width > sample_width
    images = _write_sequence(tmp_path / "large_images", height=height, width=width)
    assert window._load_media_path(images) is True

    fresh = MainWindow()
    try:
        assert fresh._load_media_path(images) is False
        assert fresh._preset_dict()["roi"] == [0, 0, width, height]
        assert window._preset_dict()["roi"] == fresh._preset_dict()["roi"]
        assert _comparable(window._preset_dict()) == _comparable(fresh._preset_dict())
        # Turning the ROI on must not reveal a range limited to the sample.
        window._chk_roi.setChecked(True)
        fresh._chk_roi.setChecked(True)
        assert window._preset_dict()["roi"] == fresh._preset_dict()["roi"]
        assert [spin.maximum() for spin in window._roi_spin_boxes()] == [
            spin.maximum() for spin in fresh._roi_spin_boxes()
        ]
    finally:
        fresh._shell_force_close = True
        fresh.close()


def test_dropped_input_on_sample_tab_keeps_the_reset_notice_visible(
    quiet_window, app, tmp_path,
):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    window = quiet_window
    new_tab = _comparable(window._new_tab_preset)
    _load_sample(window, app)
    folder = _write_sequence(tmp_path / "user_images")

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(folder))])
    event = QDropEvent(
        QPointF(10.0, 10.0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier,
    )
    window.dropEvent(event)
    app.processEvents()

    assert window._loader is not None
    assert _comparable(window._preset_dict()) == new_tab
    # The last visible status line names the drop and the reset together.
    last = window.statusBar().currentMessage()
    assert "user_images" in last
    assert _SAMPLE_RESET_NOTICE in last
    assert len(last.splitlines()) == 1

    # A later drop on the user's tab reports only the drop.
    second = _write_sequence(tmp_path / "second_images")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(second))])
    window.dropEvent(QDropEvent(
        QPointF(10.0, 10.0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier,
    ))
    app.processEvents()
    last = window.statusBar().currentMessage()
    assert "second_images" in last
    assert _SAMPLE_RESET_NOTICE not in last


def test_sample_opened_from_file_menu_is_also_a_template(
    quiet_window, app, tmp_path, monkeypatch,
):
    import src.gui.app_window as app_window_module

    window = quiet_window
    new_tab = _comparable(window._new_tab_preset)
    monkeypatch.setattr(
        app_window_module.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(_sample_path()), ""),
    )

    window._load_project()
    _finish_project_load(window, app)

    assert window._settings_from_bundled_sample is True
    # The bundled sample is not bound as the save destination.
    assert window._current_project_path is None

    assert window._load_media_path(
        _write_sequence(tmp_path / "user_images")
    ) is True
    assert _comparable(window._preset_dict()) == new_tab


def test_user_project_keeps_its_settings_for_a_new_input(
    quiet_window, app, tmp_path,
):
    window = quiet_window
    # A user's copy of the sample is an ordinary project, not the template.
    copy_dir = tmp_path / "my_project"
    copy_dir.mkdir()
    for name in ("SHINARI-Logo-2D.dicproj", "SHINARI-Logo-2D.tif"):
        shutil.copy2(_sample_path().parent / name, copy_dir / name)
    user_project = copy_dir / "SHINARI-Logo-2D.dicproj"
    _load_project(window, app, user_project)
    before = _comparable(window._preset_dict())
    assert window._settings_from_bundled_sample is False
    assert window._current_project_path == str(user_project)

    assert window._load_media_path(
        _write_sequence(tmp_path / "user_images")
    ) is False

    assert window._loader is not None
    assert _comparable(window._preset_dict()) == before


def test_loaded_preset_on_sample_tab_is_kept_for_the_next_input(
    quiet_window, app, tmp_path,
):
    import json

    window = quiet_window
    _load_sample(window, app)
    preset = dict(window._new_tab_preset)
    preset["subset_size"] = int(window._new_tab_preset["subset_size"]) + 4
    preset_path = tmp_path / "mine.json"
    preset_path.write_text(json.dumps(preset), encoding="utf-8")

    window._load_preset_path(preset_path)
    assert window._settings_from_bundled_sample is False
    input_path = _write_sequence(tmp_path / "user_images")
    assert window._load_media_path(input_path) is False
    assert window._loader is not None
    assert Path(window._loader._path) == input_path

    assert window._spin_subset.value() == preset["subset_size"]


def test_batch_run_with_sample_settings_is_stopped_with_guidance(
    quiet_window, app, tmp_path, monkeypatch,
):
    import src.gui.batch_panel as batch_module

    window = quiet_window
    _load_sample(window, app)
    panel = window._batch_panel
    assert panel._override_preset is None

    warnings: list[str] = []
    monkeypatch.setattr(
        batch_module.QMessageBox,
        "warning",
        lambda _parent, _title, text, *args, **kwargs: warnings.append(str(text)),
    )
    started: list[object] = []
    monkeypatch.setattr(
        batch_module,
        "BatchAnalysisThread",
        lambda *args, **kwargs: started.append(args) or pytest.fail(
            "a batch with the sample's settings must not start"
        ),
    )

    panel._toggle_batch()

    assert started == []
    assert panel._thread is None
    assert len(warnings) == 1
    assert warnings[0].startswith(_BATCH_SAMPLE_GUIDANCE)
    assert len(warnings[0].splitlines()) <= 2
    assert "［ファイルから読込...］" in warnings[0]
    assert panel._lbl_status.text() == warnings[0]

    # A batch settings file replaces the sample's settings, so the sample
    # check no longer applies (the empty job list is reported instead).
    warnings.clear()
    panel._override_preset = dict(window._new_tab_preset)
    try:
        panel._toggle_batch()
    finally:
        panel._override_preset = None
    assert warnings and warnings[0] == "解析対象がありません。"

    # After the user's own input resets the settings, the check passes too.
    warnings.clear()
    window._load_media_path(_write_sequence(tmp_path / "user_images"))
    panel._toggle_batch()
    assert warnings and warnings[0] == "解析対象がありません。"
    assert started == []


@pytest.mark.parametrize("profile", ["standard", "research"])
def test_manual_sample_reload_restores_logo_after_display_changes(
    quiet_window, app, profile,
):
    window = quiet_window
    window._apply_ui_profile_from_shell(profile)
    _load_sample(window, app)
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData("exx"))
    window._spin_cbar_min.setValue(-0.1)
    window._spin_cbar_max.setValue(0.1)
    window._slider_opacity.setValue(5)
    # Move the display type away from the logo view, so that the reload has
    # to set it back.
    vectors = window._combo_display_mode.findData("vectors")
    assert vectors >= 0
    window._combo_display_mode.setCurrentIndex(vectors)
    assert window._selected_display_mode() == "vectors"
    _load_project(window, app, _sample_path())
    assert window._selected_overlay_key() == "ezz"
    assert window._incompressibility_mode() == "linear"
    assert window._combo_overlay_cmap.currentData() == "shinari_blue_glow"
    assert window._selected_display_mode() == "heatmap_raw"
    assert window._spin_cbar_min.value() == -0.03
    assert window._spin_cbar_max.value() == 0.03
    assert window._slider_opacity.value() == 60
    assert window._current_result is window._results[-1]
    assert window._current_project_path is None


@pytest.mark.parametrize("profile", ["standard", "research"])
def test_failed_load_of_another_project_keeps_the_sample_as_the_logo(
    quiet_window, app, tmp_path, monkeypatch, profile,
):
    """A project that cannot be opened leaves the displayed sample unchanged.

    The failed load puts the previous settings back.  In Standard analysis the
    constant-volume check box is not shown, and the sample's logo view depends
    on it, so the roll-back has to restore the check box itself.
    """
    import src.gui.app_window as window_module

    window = quiet_window
    window._apply_ui_profile_from_shell(profile)
    _load_sample(window, app)
    logo_view = _logo_view_settings(window)
    logo_image = window._compose_display_image(update_side_panels=False)
    assert logo_view["field"] == "ezz" and logo_view["assumption"] == "linear"
    sample_results = list(window._results)
    sample_loader = window._loader

    def ordinary_settings_that_cannot_be_restored(preset: dict) -> None:
        preset["overlay_field"] = "exx"
        preset["overlay_colormap"] = "jet"
        preset["incompressibility_enabled"] = False
        # The image-processing settings of this project are not readable.
        preset["imaging"] = {"enabled": "yes"}

    other = _write_project_from_sample(
        tmp_path / "other", "other.dicproj",
        ordinary_settings_that_cannot_be_restored,
    )
    errors: list[str] = []
    completions: list[bool] = []
    monkeypatch.setattr(
        window_module.QMessageBox, "warning", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        window_module.QMessageBox, "critical",
        lambda _parent, _title, text, *args, **kwargs: errors.append(str(text)),
    )
    window.project_load_finished.connect(
        lambda _token, _path, success: completions.append(success)
    )
    apply_preset = window._apply_preset
    field_after_each_apply: list[str] = []

    def apply_and_record_field(preset, **kwargs):
        applied = apply_preset(preset, **kwargs)
        field_after_each_apply.append(window._selected_overlay_key())
        return applied

    monkeypatch.setattr(window, "_apply_preset", apply_and_record_field)

    assert window._load_project_path(str(other))
    _settle_project_load(window, app)

    assert completions == [False]
    assert len(errors) == 1
    # The other project's settings were applied, then the previous ones put back.
    assert field_after_each_apply == ["exx", "ezz"]
    # The sample's results and images are still the ones on screen.
    assert len(window._results) == len(sample_results) == 10
    assert all(a is b for a, b in zip(window._results, sample_results))
    assert window._loader is sample_loader
    assert window._bundled_sample_results_shown() is True
    assert window._settings_from_bundled_sample is True
    assert window._current_project_path is None
    # ... and they are shown as before: the logo view.
    assert _logo_view_settings(window) == logo_view
    assert window._chk_incompressibility.isChecked()
    assert window._incompressibility_group.isHidden() is (profile == "standard")
    assert np.array_equal(
        window._compose_display_image(update_side_panels=False), logo_image
    )


@pytest.mark.parametrize(
    "failure", ["settings_not_restored", "after_settings_applied"]
)
def test_failed_sample_load_offers_no_thickness_strain_for_the_user_project(
    quiet_window, app, tmp_path, monkeypatch, failure,
):
    """When the sample cannot be opened, its display does not stay behind.

    The sample's settings are applied before its results replace the ones on
    screen.  If the load fails in between, the results that stay belong to
    the user's project, so Standard analysis must not list the
    thickness-direction strain for them.
    """
    import src.gui.app_window as window_module

    window = quiet_window
    assert not window._is_research_preview()
    # A user's project that stores the constant-volume setting, as a project
    # saved in Lab Mode does.  Standard analysis keeps it without using it.
    user_project = _write_project_from_sample(tmp_path / "mine", "mine.dicproj")
    _load_project(window, app, user_project)
    assert window._chk_incompressibility.isChecked()
    assert window._incompressibility_mode() is None
    assert window._selected_overlay_key() == "exx"
    user_fields = _overlay_fields(window)
    assert not {"ezz", "ezz_finite", "gamma_eq"} & set(user_fields)
    user_results = list(window._results)

    if failure == "settings_not_restored":
        # The sample's settings are applied and then reported as incomplete,
        # so the load is cancelled and the previous settings are put back.
        apply_preset = window._apply_preset
        calls: list[dict] = []

        def apply_and_report_first_as_incomplete(preset, **kwargs):
            calls.append(preset)
            applied = apply_preset(preset, **kwargs)
            return applied if len(calls) > 1 else False

        monkeypatch.setattr(
            window, "_apply_preset", apply_and_report_first_as_incomplete
        )
    else:
        # The load fails after the sample's settings were applied and before
        # its results are installed.
        def fail(*_args, **_kwargs):
            raise RuntimeError("injected failure after applying the settings")

        monkeypatch.setattr(
            window, "_restore_post_analysis_strain_params", fail
        )
    errors: list[str] = []
    completions: list[bool] = []
    monkeypatch.setattr(
        window_module.QMessageBox, "critical",
        lambda _parent, _title, text, *args, **kwargs: errors.append(str(text)),
    )
    window.project_load_finished.connect(
        lambda _token, _path, success: completions.append(success)
    )

    assert window._load_project_path(str(_sample_path()))
    _settle_project_load(window, app)

    assert completions == [False]
    assert len(errors) == 1
    # The user's results stay; they are not the stored results of the sample.
    assert len(window._results) == len(user_results) == 10
    assert all(a is b for a, b in zip(window._results, user_results))
    assert window._bundled_sample_results_shown() is False
    assert window._incompressibility_mode() is None
    assert _overlay_fields(window) == user_fields
    assert window._selected_overlay_key() == "exx"
    if failure == "settings_not_restored":
        # The roll-back also keeps the project's unused Lab Mode setting.
        assert window._chk_incompressibility.isChecked()
        assert window._current_project_path == str(user_project)


def test_user_project_replacing_sample_ends_its_display_exception(
    quiet_window, app, tmp_path,
):
    window = quiet_window
    _load_sample(window, app)
    assert window._incompressibility_mode() == "linear"
    copied = tmp_path / "mine"
    copied.mkdir()
    for name in ("SHINARI-Logo-2D.dicproj", "SHINARI-Logo-2D.tif"):
        shutil.copy2(_sample_path().parent / name, copied / name)
    _load_project(window, app, copied / "SHINARI-Logo-2D.dicproj")
    assert window._bundled_sample_results_shown() is False
    assert window._incompressibility_mode() is None
    assert window._combo_overlay.findData("ezz") == -1
    assert window._selected_overlay_key() == "exx"
    assert window._chk_incompressibility.isChecked()  # dormant, lossless project setting


@pytest.mark.parametrize("research", [True, False])
def test_sample_range_does_not_follow_into_a_project_without_a_saved_view(
    main_window, app, tmp_path, monkeypatch, research,
) -> None:
    window = main_window
    monkeypatch.setattr(window, "_is_research_preview", lambda: research)
    _load_sample(window, app)
    field = window._selected_overlay_key()
    assert window._color_limit_overrides == {field: (-0.03, 0.03)}

    def without_view(preset):
        preset.pop("display_view", None)

    target = _write_project_from_sample(tmp_path / "user", "user.dicproj", without_view)
    window._confirm_replace_results = lambda: True
    _load_project(window, app, target)
    assert not window._bundled_sample_results_shown()
    assert window._color_limit_overrides == {}
    app.processEvents()
    shown = window._selected_overlay_key()
    result = window._current_result
    limits = window._resolve_overlay_range(getattr(result, shown), shown)
    assert limits != (-0.03, 0.03)
    assert (window._spin_cbar_min.value(), window._spin_cbar_max.value()) == limits


def test_sample_save_as_keeps_user_ownership_after_reopen(
    quiet_window, app, tmp_path, monkeypatch,
):
    import src.gui.app_window as window_module
    from src.core.io_handler import ProjectFile

    window = quiet_window
    _load_sample(window, app)
    original = _sample_path().read_bytes()
    target = tmp_path / "my_logo.dicproj"
    monkeypatch.setattr(
        window_module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(target), ""),
    )
    window._save_project()
    worker = window._io_thread
    assert worker is not None and worker.wait(5000)
    for _ in range(100):
        app.processEvents()
        if window._io_thread is None:
            break
    assert window._io_thread is None
    assert target.is_file()
    assert window._current_project_path == str(target)
    assert not window._settings_from_bundled_sample
    assert _sample_path().read_bytes() == original
    saved = ProjectFile.load(str(target))
    assert saved.preset["incompressibility_enabled"] is True
    assert saved.preset["overlay_field"] == "ezz"
    # Saving keeps the current stored sample view; reopening its copy obeys
    # ordinary Standard-mode project rules, without sample privileges.
    _load_project(window, app, target)
    assert not window._bundled_sample_results_shown()
    assert window._incompressibility_mode() is None
    assert window._current_project_path == str(target)


def test_new_analysis_ends_sample_display_before_worker_starts(
    quiet_window, app, monkeypatch,
):
    import src.gui.app_window as window_module
    from src.main import _SAMPLE_REVISION

    window = quiet_window
    _load_sample(window, app)
    assert _SAMPLE_REVISION == 3
    assert window._incompressibility_mode() == "linear"
    old_generation = window._results_generation

    class Signal:
        def connect(self, _slot):
            pass

    class Worker:
        def __init__(self, *_args, **_kwargs):
            for name in ("progress", "frame_count", "frame_ready", "status",
                         "input_notice", "cpu_parallel_planned",
                         "analysis_done", "error", "finished"):
                setattr(self, name, Signal())

        def start(self):
            assert window._incompressibility_mode() is None
            assert window._combo_overlay.findData("ezz") == -1

    monkeypatch.setattr(window_module, "AnalysisThread", Worker)
    try:
        window._start_dic_analysis()
        assert window._results_generation > old_generation
        assert window._results == []
        assert window._selected_overlay_key() == "exx"
        assert not window._preset_dict()["incompressibility_enabled"]
    finally:
        window._thread = None
        window._analysis_in_progress = False
        window._end_io_busy()
