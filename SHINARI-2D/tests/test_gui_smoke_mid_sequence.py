"""Test source paths, playback offsets, overlays, controls, and serial batch saving.

Inputs are synthetic images or result fields. Some export paths are stubbed;
serial batch tests call product processing directly without starting a thread."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QSizePolicy

from src.core.dic_engine import DICParameters
from src.core.io_handler import ResultExporter
from src.gui.app_window import (
    SIDEBAR_CLIP_FREE_WIDTH,
)

@pytest.fixture
def sample_folder(tmp_path):
    rng = np.random.default_rng(42)
    base = (rng.random((96, 96)) * 255).astype(np.uint8)
    for i in range(6):
        M = np.float32([[1, 0, i * 0.5], [0, 1, i * 0.3]])
        img = cv2.warpAffine(base, M, (96, 96))
        cv2.imwrite(str(tmp_path / f"frame_{i:03d}.png"), img)
    return tmp_path


# ----------------------------------------------------------
# Save/load of mid-sequence analysis (source resolution and offset retention).
# ----------------------------------------------------------

def test_resolve_source_path_absolute_exists(main_window, tmp_path):
    """Returns the saved absolute path if it exists."""
    f = tmp_path / "vid.avi"
    f.write_bytes(b"x")
    got = main_window._resolve_source_path(str(f), str(tmp_path / "p.dicproj"))
    assert got == f


def test_resolve_source_path_next_to_project(main_window, tmp_path):
    """Even without an absolute path, look for a same-named file next to the .dicproj
    (so moving/portable-copying the project + video together still resolves)."""
    proj_dir = tmp_path / "moved"
    proj_dir.mkdir()
    (proj_dir / "vid.avi").write_bytes(b"x")
    proj = proj_dir / "p.dicproj"
    # the absolute path at save time (now points to a different, nonexistent location)
    saved = str(tmp_path / "orig" / "vid.avi")
    got = main_window._resolve_source_path(saved, str(proj))
    assert got == proj_dir / "vid.avi"


def test_resolve_source_path_missing_returns_none(main_window, tmp_path):
    got = main_window._resolve_source_path(
        str(tmp_path / "gone.avi"), str(tmp_path / "p.dicproj")
    )
    assert got is None
    assert main_window._resolve_source_path("", None) is None


def test_playback_offset_falls_back_to_frame_start_without_loader(main_window):
    """Even with the source unloaded (loader=None), use the saved frame_start as the
    display-start reference (so the start frame doesn't fall back to 0 when the source isn't found on project load)."""
    main_window._loader = None
    main_window._spin_frame_start.setValue(2000)
    main_window._spin_frame_step.setValue(3)
    assert main_window._playback_offset() == 2000
    assert main_window._playback_step() == 3
    # _abs_frame follows too
    assert main_window._abs_frame(0) == 2000
    assert main_window._abs_frame(5) == 2000 + 5 * 3


def test_blend_overlay_deformed_uses_tracked_coordinates(main_window):
    """Check rendered column bounds for tracked grid_x=70..130 px without adding u=50 px again."""
    from src.core.dic_engine import DICResult

    rows = cols = 4
    gx = np.zeros((rows, cols), np.float32)
    gy = np.zeros((rows, cols), np.float32)
    for r in range(rows):
        for c in range(cols):
            gx[r, c] = 70 + c * 20      # tracked x in {70,90,110,130}
            gy[r, c] = 20 + r * 20
    u = np.full((rows, cols), 50.0, np.float32)   # reference->current displacement (not added to positioning)
    v = np.zeros((rows, cols), np.float32)
    disp = np.stack([u, v], axis=-1)
    z = np.zeros((rows, cols), np.float32)
    result = DICResult(
        displacements=disp, correlation=np.ones((rows, cols), np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(), grid_x=gx, grid_y=gy,
    )
    main_window._current_result = result
    norm = np.full((rows, cols), 200, np.uint8)
    display = np.zeros((200, 240, 3), np.uint8)

    main_window._blend_overlay_deformed(display, norm, result, alpha=1.0)

    nz = np.any(display > 0, axis=2)
    cols_with_color = np.where(nz.any(axis=0))[0]
    assert cols_with_color.size > 0
    # color lands on grid_x={70..130} (= follows the tracked position)
    assert cols_with_color.min() >= 65
    # no double-counting toward grid_x+u (=120..180) (upper bound ~130 + cell-width margin)
    assert cols_with_color.max() <= 140, \
        f"max={cols_with_color.max()} grid_x+u の二重カウントの疑い"


def test_drag_drop_candidate_detection(main_window, tmp_path, sample_folder):
    """Check folder and selected media/project/preset extensions; reject text and missing URLs."""
    from PySide6.QtCore import QMimeData, QUrl
    from pathlib import Path as _P

    class _Ev:
        def __init__(self, paths):
            self._md = QMimeData()
            self._md.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])

        def mimeData(self):
            return self._md

    # folder -> accepted
    assert main_window._drop_candidate_path(_Ev([sample_folder])) == _P(str(sample_folder))
    # video/project/preset extensions -> accepted
    for name in ("a.avi", "b.mp4", "c.tif", "d.dicproj", "e.json"):
        p = tmp_path / name
        p.write_bytes(b"x")
        assert main_window._drop_candidate_path(_Ev([p])) == p
    # unsupported extension -> None
    bad = tmp_path / "readme.txt"
    bad.write_text("x")
    assert main_window._drop_candidate_path(_Ev([bad])) is None
    # no URL -> None
    class _NoUrl:
        def mimeData(self):
            md = QMimeData()
            return md
    assert main_window._drop_candidate_path(_NoUrl()) is None


def test_drag_drop_opens_folder_and_preset(main_window, sample_folder, tmp_path, app, monkeypatch):
    """A folder drop loads images; a preset JSON drop applies its settings."""
    import json as _json
    from PySide6.QtCore import QMimeData, QUrl, QPointF, Qt
    from PySide6.QtGui import QDropEvent

    def _drop(p):
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(p))])
        ev = QDropEvent(QPointF(10.0, 10.0), Qt.CopyAction, md,
                        Qt.LeftButton, Qt.NoModifier)
        main_window.dropEvent(ev)
        app.processEvents()

    # dropping an image folder -> builds a loader
    _drop(sample_folder)
    assert main_window._loader is not None
    assert main_window._loader.total_frames() >= 2

    # dropping a preset JSON -> subset size is applied
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    preset = {"method": "TplMatch", "subset_size": 33, "step_size": 7}
    pj = tmp_path / "drop_preset.json"
    pj.write_text(_json.dumps(preset), encoding="utf-8")
    _drop(pj)
    assert not errors
    assert main_window._spin_subset.value() == 33
    assert main_window._spin_step.value() == 7


def test_export_view_png_saves_image_with_colorbar(main_window, tmp_path, monkeypatch):
    """One-click export of the displayed PNG saves with an automatic
    name to the configured folder with no dialog; a colorbar strip is added on the right while a heatmap is shown."""
    from src.core.dic_engine import DICResult

    rows = cols = 4
    gx, gy = np.meshgrid(np.arange(cols) * 20.0 + 40.0,
                         np.arange(rows) * 20.0 + 40.0)
    z = np.full((rows, cols), 0.01, np.float32)
    result = DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=z, eyy=z.copy(), exy=z.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
    )
    frame = np.full((160, 200), 128, np.uint8)
    main_window._current_frame = frame
    main_window._current_result = result
    main_window._results = [result]

    out_dir = tmp_path / "スナップ"   # must also save to non-ASCII folders
    from src.gui.plot_export import save_snapshot_dir
    save_snapshot_dir(out_dir)
    main_window._export_view_png()
    main_window._export_view_png()   # must not overwrite on repeated saves (numbered)

    files = sorted(out_dir.glob("*.png"))
    assert len(files) == 2
    assert files[0].stat().st_size > 0
    # the auto filename includes the display mode and field
    assert "heatmap_raw" in files[0].name and "exx" in files[0].name
    import cv2 as _cv2
    img = _cv2.imdecode(np.fromfile(str(files[0]), dtype=np.uint8),
                        _cv2.IMREAD_COLOR)
    # heatmap display (default heatmap_raw) attaches a 110px colorbar strip on the right
    assert img.shape[1] == 200 + 110
    assert img.shape[0] == 160


def test_wheel_guard_blocks_wheel_and_preserves_step_controls(app):
    """Check wheel blocking, stepUp, down-arrow stepping, and repeated guard installation."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QSpinBox
    from src.gui.widgets import install_wheel_guard

    install_wheel_guard(QApplication.instance())
    sb = QSpinBox()
    sb.setRange(0, 100)
    sb.setValue(50)
    sb.show()
    app.processEvents()

    ev = QWheelEvent(
        QPointF(10, 10), QPointF(100, 100), QPoint(0, 0), QPoint(0, 120),
        Qt.NoButton, Qt.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(sb, ev)
    app.processEvents()
    assert sb.value() == 50, "ホイールで値が変わってしまっている"

    # Check stepUp and down-arrow stepping.
    sb.stepUp()
    assert sb.value() == 51
    QTest.keyClick(sb, Qt.Key_Down)
    assert sb.value() == 50
    QTest.keyClicks(sb, "7")   # Exercise text entry; its resulting value is not asserted.
    sb.deleteLater()

    # idempotent: installing it twice still leaves only one filter
    guard1 = QApplication.instance()._shinari_wheel_guard
    install_wheel_guard(QApplication.instance())
    assert QApplication.instance()._shinari_wheel_guard is guard1


def test_spinbox_buttons_are_styled_and_clickable(app):
    """Check spinbox arrow assets, button rectangles, and up/down mouse clicks."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (QSpinBox, QStyle, QStyleOptionSpinBox,
                                   QVBoxLayout, QWidget)
    from src.gui.styles import get_app_style, _ASSETS

    # the arrow icons exist (referenced by QSS url())
    app_style = get_app_style()   # theme rendering QSS
    assert (_ASSETS / "spin_up.png").exists()
    assert (_ASSETS / "spin_down.png").exists()
    assert "spin_up.png" in app_style and "spin_down.png" in app_style

    host = QWidget()
    host.setStyleSheet(app_style)
    lay = QVBoxLayout(host)
    sb = QSpinBox()
    sb.setRange(0, 100)
    sb.setValue(10)
    lay.addWidget(sb)
    host.resize(240, 60)
    host.show()
    app.processEvents()

    opt = QStyleOptionSpinBox()
    sb.initStyleOption(opt)
    up = sb.style().subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxUp, sb)
    dn = sb.style().subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxDown, sb)
    # stacked vertically on the right edge (up button on top, down button below), with sufficient hit area
    assert up.width() >= 18 and dn.width() >= 18
    assert up.height() >= 8 and dn.height() >= 8
    assert up.y() < dn.y(), f"縦並びになっていない: up={up}, down={dn}"
    assert up.right() > sb.width() - 30   # on the right edge

    QTest.mouseClick(sb, Qt.LeftButton, Qt.KeyboardModifier.NoModifier, up.center())
    assert sb.value() == 11
    QTest.mouseClick(sb, Qt.LeftButton, Qt.KeyboardModifier.NoModifier, dn.center())
    assert sb.value() == 10
    host.deleteLater()


def test_sidebar_and_viewport_layout_has_no_nested_filter_scroll(
        main_window, app):
    """Check sidebar sizing, two viewport panes, and absence of nested filter scroll areas."""
    from PySide6.QtWidgets import QScrollArea

    left = main_window._main_splitter.widget(0)
    assert left.minimumWidth() == 0
    assert left.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
    assert not hasattr(main_window, "_right_splitter")
    assert not hasattr(main_window, "_act_bottom_right")
    assert not hasattr(main_window, "_bottom_tabs")
    assert main_window._viewport_splitter.count() == 2

    # The DIC tab itself supplies the only scroll area; the filter group must
    # not add a nested scrolling surface.
    dic_scroll = main_window._tabs_panel.widget(2)
    assert isinstance(dic_scroll, QScrollArea)
    filter_host = main_window._chk_tf_lp.parentWidget()
    while filter_host is not None and filter_host is not dic_scroll:
        assert not isinstance(filter_host, QScrollArea)
        filter_host = filter_host.parentWidget()


def test_layout_flexibility_and_legacy_bottom_panel_preference_is_ignored(
        main_window, app, monkeypatch, tmp_path):
    """Check sidebar split persistence and ignoring the tested obsolete pane keys."""
    import src.gui.plot_export as pe

    # patch first to establish a baseline, so we don't pollute or depend on the real config
    monkeypatch.setattr(pe, "_PREF_PATH",
                        tmp_path / "config" / "app_preferences.json")
    main_window.resize(1400, 900)
    main_window.show()
    app.processEvents()
    main_window._reset_layout()

    # The sidebar has a large maximum width and can be collapsed.
    left = main_window._main_splitter.widget(0)
    assert left.maximumWidth() > 10000
    assert main_window._main_splitter.isCollapsible(0)
    assert not main_window._main_splitter.isCollapsible(1)

    assert not hasattr(main_window, "_act_bottom_right")
    assert not hasattr(main_window, "_right_splitter")

    # Save and restore the remaining sidebar position.
    main_window._main_splitter.setSizes([620, 780])
    main_window._save_layout_prefs()

    main_window._main_splitter.setSizes([420, 980])
    main_window._restore_layout_prefs()
    sizes = main_window._main_splitter.sizes()
    # the splitter redistributes to fit the available width, so it won't match exactly.
    # Verify it was restored to the saved wider position rather than the default.
    assert 580 < sizes[0] < 660, f"main_split が復元されていない: {sizes}"

    main_window._apply_layout_preferences_from_shell({
        "main_split": [280, 1060],
        "bottom_panel_right": True,
        "right_split_v": [300, 300],
        "right_split_h": [600, 400],
    })
    app.processEvents()
    assert abs(main_window._main_splitter.sizes()[0] - 280) <= 1
    main_window._main_splitter.setSizes([160, 1240])
    app.processEvents()
    assert abs(main_window._main_splitter.sizes()[0] - 160) <= 1
    assert SIDEBAR_CLIP_FREE_WIDTH == 240
    assert not hasattr(main_window, "_act_bottom_right")
    assert not hasattr(main_window, "_right_splitter")
    assert set(main_window._layout_preferences_payload()) == {"main_split"}

    main_window._main_splitter.setSizes([0, 1400])
    app.processEvents()
    assert main_window._main_splitter.sizes()[0] == 0

    # reset to the initial state
    main_window._reset_layout()


def test_main_defers_heavy_import_for_splash():
    """Check that app_window is not imported at src/main.py module level."""
    import ast
    from pathlib import Path as _P
    src = (_P(__file__).resolve().parent.parent / "src" / "main.py").read_text(
        encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:   # top level only (deferred imports inside main() are allowed)
        if isinstance(node, ast.ImportFrom) and "app_window" in (node.module or ""):
            raise AssertionError(
                "src/main.py のトップレベルで app_window を読み込んでいます")
        if isinstance(node, ast.Import):
            assert not any("app_window" in a.name for a in node.names)


def test_make_splash_builds_splashscreen(app):
    """_make_splash returns a splash already carrying a rendered pixmap."""
    from PySide6.QtWidgets import QSplashScreen
    import src.main as m
    splash = m._make_splash()
    try:
        assert isinstance(splash, QSplashScreen)
        assert not splash.pixmap().isNull()
        assert splash.pixmap().width() > 100
    finally:
        if m._SPLASH_MOVIE is not None:
            m._SPLASH_MOVIE.stop()
            m._SPLASH_MOVIE = None
        splash.deleteLater()


def test_make_splash_gif_follows_startup_progress(app):
    """Keep the splash movie paused and select frames from startup progress.

    The module retains the movie for progress updates. A midpoint milestone
    selects an intermediate frame, and 1.0 selects the final frame.
    """
    from PySide6.QtGui import QMovie
    import src.main as m
    assert m._SPLASH_GIF_PATH.exists(), "ローディングGIFが assets/logo に無い"
    splash = m._make_splash()
    try:
        movie = m._SPLASH_MOVIE
        assert isinstance(movie, QMovie), \
            "QMovie がモジュールレベルで保持されていない（GCでアニメが止まる）"
        assert movie.state() == QMovie.MovieState.Paused, (
            "GIF は自走せず一時停止で待機し、_splash_progress が進める設計")
        assert not splash.pixmap().isNull()
        assert splash.pixmap().width() > 100
        # The midpoint precedes the final frame selected at completion.
        import src.main as _m
        previous_splash = _m._SPLASH
        _m._SPLASH = splash
        n = movie.frameCount()
        _m._splash_progress(0.5)
        mid = movie.currentFrameNumber()
        _m._splash_progress(1.0)
        last = movie.currentFrameNumber()
        assert 0 < mid < last == n - 1, (mid, last, n)
        _m._SPLASH = previous_splash
    finally:
        if "previous_splash" in locals():
            m._SPLASH = previous_splash
        if m._SPLASH_MOVIE is not None:
            m._SPLASH_MOVIE.stop()
            m._SPLASH_MOVIE = None
        splash.deleteLater()


def test_make_splash_falls_back_to_static_icon(app, monkeypatch, tmp_path):
    """With the GIF missing, the splash still builds a static icon card."""
    from PySide6.QtWidgets import QSplashScreen
    import src.main as m
    monkeypatch.setattr(m, "_SPLASH_GIF_PATH", tmp_path / "no_such.gif")
    m._SPLASH_MOVIE = None
    splash = m._make_splash()
    try:
        assert isinstance(splash, QSplashScreen)
        assert m._SPLASH_MOVIE is None, "GIF欠落時に QMovie を作ってはいけない"
        assert not splash.pixmap().isNull()
        assert splash.pixmap().width() > 100
    finally:
        splash.deleteLater()


def test_snapshot_dir_default_and_preference(main_window, monkeypatch, tmp_path):
    """The save destination defaults to the Snapshots folder and can be changed via
    app_preferences.json. It is shared with the time-series graphs."""
    import src.gui.plot_export as pe
    from src.gui import save_locations
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    monkeypatch.setattr(save_locations, "_PRODUCT_ROOT", tmp_path)
    d = main_window._snapshot_dir()
    assert d == tmp_path / "User_Analysis_Output" / "Snapshots"
    # snapshot_dir given (relative path)
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "app_preferences.json").write_text(
        '{"snapshot_dir": "my_exports"}', encoding="utf-8")
    assert main_window._snapshot_dir() == tmp_path / "my_exports"
    # given as an absolute path
    (cfg / "app_preferences.json").write_text(
        '{"snapshot_dir": "%s"}' % str(tmp_path / "abs").replace("\\", "\\\\"),
        encoding="utf-8")
    assert main_window._snapshot_dir() == tmp_path / "abs"


def test_pick_snapshot_dir_persists_and_updates_ui(main_window, monkeypatch, tmp_path):
    """Choosing the image save destination updates preferences and the display field."""
    import src.gui.plot_export as pe
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    chosen = tmp_path / "選んだフォルダ"
    chosen.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(chosen)))
    main_window._pick_snapshot_dir()
    assert main_window._snapshot_dir() == chosen
    assert str(chosen) in main_window._edit_snapshot_dir.text()
    # cancel (empty string) leaves it unchanged
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: ""))
    main_window._pick_snapshot_dir()
    assert main_window._snapshot_dir() == chosen


def test_timeseries_dialog_style_presets_roundtrip(app, monkeypatch, tmp_path):
    """Output style presets can be saved, selected, restored, and deleted."""
    import src.gui.plot_export as pe
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    monkeypatch.setattr(pe, "PLOT_PRESET_DIR", tmp_path / "presets" / "plot_styles")

    dlg = SubsetTimeSeriesDialog()
    try:
        dlg._plot_settings.dpi = 472
        monkeypatch.setattr(QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("テスト用", True)))
        dlg._on_style_preset_save()
        assert pe.plot_preset_target("テスト用").is_file()
        # reflected in the combo and selected
        assert dlg._combo_style_preset.currentData() == "テスト用"

        # restored after changing settings and re-selecting the preset
        dlg._plot_settings.dpi = 100
        idx = dlg._combo_style_preset.findData("テスト用")
        dlg._combo_style_preset.setCurrentIndex(idx)
        dlg._on_style_preset_selected(idx)
        assert dlg._plot_settings.dpi == 472

        # delete (the confirmation dialog returns Yes)
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: QMessageBox.Yes))
        dlg._on_style_preset_delete()
        assert "テスト用" not in pe.list_plot_presets()
        assert dlg._combo_style_preset.findData("テスト用") < 0
    finally:
        dlg.close()
        dlg.deleteLater()


def test_timeseries_dialog_reports_a_style_preset_that_cannot_be_deleted(app, monkeypatch, tmp_path):
    """A failed preset deletion is reported, and the preset stays listed."""
    import src.gui.plot_export as pe
    import src.gui.subset_timeseries_dialog as dialog_module
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    monkeypatch.setattr(pe, "PLOT_PRESET_DIR", tmp_path / "presets" / "plot_styles")

    dlg = dialog_module.SubsetTimeSeriesDialog()
    try:
        pe.save_plot_preset("テスト用", dlg._plot_settings)
        dlg._reload_style_presets(select="テスト用")
        warnings = []
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: QMessageBox.Yes))
        monkeypatch.setattr(QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warnings.append(a)))
        monkeypatch.setattr(dialog_module, "delete_plot_preset", lambda name: False)
        dlg._on_style_preset_delete()
        assert len(warnings) == 1
        assert "テスト用" in warnings[0][2]
        assert dlg._combo_style_preset.findData("テスト用") >= 0
    finally:
        dlg.close()
        dlg.deleteLater()


def test_timeseries_dialog_one_click_export_uses_snapshot_dir(app, monkeypatch, tmp_path):
    """One-click export of a time-series PNG saves with a numbered name."""
    import src.gui.plot_export as pe
    from pathlib import Path as _P
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    out_dir = tmp_path / "imgs"
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json")
    pe.save_snapshot_dir(out_dir)

    dlg = SubsetTimeSeriesDialog()
    try:
        recorded = {}

        def fake_export(field, path):
            recorded["field"] = field
            recorded["path"] = path
            _P(path).write_bytes(b"png")
            return True

        dlg._results = [object()]   # non-empty puts it on the export path
        monkeypatch.setattr(dlg, "_export_one", fake_export)
        dlg._on_export_current()
        assert recorded["path"].startswith(str(out_dir))
        assert recorded["path"].endswith(".png")
        # numbered on a name collision (does not overwrite an existing file)
        dlg._on_export_current()
        assert recorded["path"].endswith("_1.png")
    finally:
        dlg.close()
        dlg.deleteLater()


def test_timeseries_single_exports_report_false_return(
        app, monkeypatch, tmp_path):
    """Both single-export routes explain a non-exception rendering failure."""
    import src.gui.plot_export as pe
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    out_dir = tmp_path / "imgs"
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json"
    )
    pe.save_snapshot_dir(out_dir)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (
            str(tmp_path / "chosen.png"), "PNG (*.png)"
        )),
    )
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(
            (str(title), str(message))
        ),
    )

    dlg = SubsetTimeSeriesDialog()
    try:
        dlg._results = [object()]
        original_info = dlg._lbl_info.text()
        monkeypatch.setattr(dlg, "_export_one", lambda _field, _path: False)

        dlg._on_export_current()
        dlg._on_export_save_as()

        expected = (
            "選択した時系列を画像にできませんでした。\n"
            "別の成分またはサブセットを選んで、もう一度出力してください。"
        )
        assert warnings == [
            ("出力不可", expected),
            ("出力不可", expected),
        ]
        assert dlg._lbl_info.text() == original_info
    finally:
        dlg.close()
        dlg.deleteLater()


def test_timeseries_batch_export_reports_partial_failure(
    app, monkeypatch, tmp_path,
):
    """A partial PNG batch export reports counts without exposing the exception."""

    import src.gui.plot_export as pe
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    out_dir = tmp_path / "imgs"
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        pe, "_PREF_PATH", tmp_path / "config" / "app_preferences.json"
    )
    pe.save_snapshot_dir(out_dir)

    warnings: list[tuple[str, str]] = []
    information: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append(
            (str(title), str(message))
        ),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, message: information.append(
            (str(title), str(message))
        ),
    )

    dlg = SubsetTimeSeriesDialog()
    try:
        dlg._results = [object()]
        monkeypatch.setattr(dlg, "_choose_fields", lambda: ["exx", "eyy", "exy"])

        def fake_export(field, _path):
            if field == "exx":
                return True
            if field == "eyy":
                return False
            raise OSError(
                r"C:\private\experiment\plot.png: permission denied"
            )

        monkeypatch.setattr(dlg, "_export_one", fake_export)
        dlg._on_export_batch()

        assert not information
        assert len(warnings) == 1
        title, message = warnings[0]
        assert "一括 PNG" in title
        assert "1 件の PNG を出力" in message
        assert "2 件は出力できませんでした" in message
        assert "permission denied" not in message
        assert "C:\\private" not in message
        assert "OSError" not in message
    finally:
        dlg.close()
        dlg.deleteLater()


def test_render_colorbar_strip_shape_and_gradient(main_window):
    """The colorbar strip is at the given height x 110px, with a gradient top and bottom."""
    strip = main_window._render_colorbar_strip(300, -0.5, 1.5, "exx")
    assert strip.shape == (300, 110, 3)
    # the top and bottom of the bar differ in color (gradient)
    assert not np.array_equal(strip[80, 20], strip[220, 20])


def test_png_colorbar_label_keeps_measure_unit_and_subset(
        main_window, monkeypatch):
    """Check field, measure, unit, and subset metadata in the colorbar label."""
    from types import SimpleNamespace
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    monkeypatch.setattr(
        main_window, "_strain_measure",
        lambda: STRAIN_MEASURE_GREEN_LAGRANGE,
    )
    main_window._analysis_params = SimpleNamespace(method="TplMatch", subset_size=21)

    strain_label = main_window._snapshot_colorbar_label("exx")
    angle_label = main_window._snapshot_colorbar_label("theta_p")

    assert strain_label.splitlines() == ["Exx", "measure=GL", "subset=21px"]
    assert angle_label.splitlines() == [
        "theta_p [deg]", "measure=GL", "subset=21px",
    ]
    strip = main_window._render_colorbar_strip(
        300, -0.5, 1.5, strain_label
    )
    assert strip.shape == (300, 110, 3)


def test_png_colorbar_label_shows_the_matched_size_of_an_even_record(
        main_window):
    """An older project recorded an even size; the analysis matched size + 1."""
    from types import SimpleNamespace

    main_window._analysis_params = SimpleNamespace(method="TplMatch", subset_size=21)
    main_window._analysis_preset_snapshot = {"method": "TplMatch", "subset_size": 20}
    label = main_window._snapshot_colorbar_label("exx")
    assert "subset=21px" in label.splitlines()
    # The saved record itself is not rewritten.
    assert main_window._analysis_preset_snapshot["subset_size"] == 20


def test_gui_colorbar_title_uses_separate_lines(main_window, monkeypatch):
    """Check separate title lines for field, strain measure, and subset size."""
    from types import SimpleNamespace
    from src.core.dic_engine import STRAIN_MEASURE_GREEN_LAGRANGE

    monkeypatch.setattr(
        main_window, "_strain_measure",
        lambda: STRAIN_MEASURE_GREEN_LAGRANGE,
    )
    main_window._analysis_params = SimpleNamespace(method="TplMatch", subset_size=21)
    main_window._update_colorbar(
        np.array([[0.0, 1.0]], dtype=np.float32), "exx"
    )

    assert main_window._colorbar._title.splitlines() == [
        main_window._combo_overlay.currentText(),
        "[Green-Lagrange]",
        "サブセット=21px",
    ]
    assert "Green-Lagrange" in main_window._colorbar.toolTip()


def test_pinned_subset_locks_graph_against_hover(main_window, app, monkeypatch):
    """Check pin retention on hover and refresh, arrow-key movement, and Escape release."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    from src.core.dic_engine import DICResult

    rows = cols = 8
    gx, gy = np.meshgrid(np.arange(cols) * 20.0 + 40.0,
                         np.arange(rows) * 20.0 + 40.0)
    z = np.zeros((rows, cols), np.float32)

    def mk():
        return DICResult(
            displacements=np.stack([z, z], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=z.copy(), eyy=z.copy(), exy=z.copy(),
            grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
        )

    results = [mk() for _ in range(4)]
    main_window._current_frame = np.full((240, 240), 100, np.uint8)
    main_window._current_result = results[-1]
    main_window._results = results
    main_window._refresh_subset_picking()
    vp = main_window._viewport

    # in the full suite a previous test may leave focus on an input widget.
    # _PinArrowFilter is specified to not steal arrows while an input widget has focus,
    # so establish a baseline here (in real use, focus moves to the view on right-click).
    fw = QApplication.focusWidget()
    if fw is not None:
        fw.clearFocus()
    app.processEvents()

    try:
        # --- right-click -> pin confirmed + dialog shown + red circle drawn ---
        main_window._on_subset_right_clicked(2, 3)
        assert vp.pinned_subset() == (2, 3)
        assert main_window._subset_ts_dialog is not None

        # Hover updates leave the pin unchanged.
        vp._selected_row, vp._selected_col = 6, 6
        main_window._on_subset_hovered(6, 6)
        assert vp.pinned_subset() == (2, 3)

        # --- redraw on filter change uses the pin's subset ---
        calls = []
        monkeypatch.setattr(
            main_window, "_update_subset_dialog",
            lambda r, c, sync_field=False: calls.append((r, c)))
        main_window._refresh_subset_dialog_if_open()
        assert calls[-1] == (2, 3), "hover(6,6) ではなくピン(2,3) を使うべき"

        # --- arrow keys: the app filter takes priority over playback shortcuts and moves the pin ---
        steps = []
        monkeypatch.setattr(main_window, "_pb_step", lambda d: steps.append(d))
        f = main_window._pin_arrow_filter
        # Direct event-filter calls represent this window receiving keyboard input.
        monkeypatch.setattr(QApplication, "activeWindow",
                            staticmethod(lambda: main_window.window()))
        ov = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key_Right, Qt.NoModifier)
        assert f.eventFilter(main_window, ov) is True
        assert ov.isAccepted()
        kp = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Right, Qt.NoModifier)
        assert f.eventFilter(main_window, kp) is True
        assert vp.pinned_subset() == (2, 4)
        assert calls[-1] == (2, 4)   # the dialog follows the pin move too
        assert steps == []           # no playback frame-move was fired

        # --- held down (auto-repeat KeyPress bursts) moves continuously ---
        for _ in range(3):
            f.eventFilter(main_window, QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key_Down, Qt.NoModifier))
        assert vp.pinned_subset() == (5, 4)

        # --- clamped at the edges (never goes out of range) ---
        for _ in range(20):
            f.eventFilter(main_window, QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key_Down, Qt.NoModifier))
        assert vp.pinned_subset() == (rows - 1, 4)

        # --- Esc (view-side fallback) releases it -> arrows go back to playback ---
        esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        vp.keyPressEvent(esc)
        assert vp.pinned_subset() == (-1, -1)
        kp2 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Right, Qt.NoModifier)
        assert f.eventFilter(main_window, kp2) is False  # the filter doesn't steal it

        # --- not stolen while an input widget has focus ---
        vp.set_pinned_subset(1, 1)
        monkeypatch.setattr(QApplication, "focusWidget",
                            staticmethod(lambda: main_window._spin_subset))
        kp3 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Right, Qt.NoModifier)
        assert f.eventFilter(main_window, kp3) is False
        assert vp.pinned_subset() == (1, 1)
    finally:
        if main_window._subset_ts_dialog is not None:
            main_window._subset_ts_dialog.close()


@pytest.fixture
def pinned_subset_for_arrow_keys(main_window, app, monkeypatch):
    """Open a real graph; close it before the Qt method patches are restored."""
    from src.core.dic_engine import DICResult

    notices = []
    for method in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QMessageBox, method,
            lambda *args, _method=method, **kwargs:
                notices.append((_method, args, kwargs)),
        )

    def choose_file(*args, **kwargs):
        notices.append(("getOpenFileName", args, kwargs))
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose_file)
    rows = cols = 8
    gx, gy = np.meshgrid(np.arange(cols) * 20.0 + 40.0,
                         np.arange(rows) * 20.0 + 40.0)
    z = np.zeros((rows, cols), np.float32)
    results = [
        DICResult(
            displacements=np.stack([z, z], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=z.copy(), eyy=z.copy(), exy=z.copy(),
            grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
        )
        for _ in range(4)
    ]
    main_window._current_frame = np.full((240, 240), 100, np.uint8)
    main_window._current_result = results[-1]
    main_window._results = results
    main_window._refresh_subset_picking()
    fw = QApplication.focusWidget()
    if fw is not None:
        fw.clearFocus()
    app.processEvents()
    monkeypatch.setattr(QApplication, "focusWidget", staticmethod(lambda: None))
    try:
        main_window._on_subset_right_clicked(2, 3)
        assert main_window._viewport.pinned_subset() == (2, 3)
        assert main_window._subset_ts_dialog is not None
        yield main_window
        assert notices == []
    finally:
        if main_window._subset_ts_dialog is not None:
            main_window._subset_ts_dialog.close()


def test_arrow_keys_move_the_pin_while_the_time_series_window_is_active(
    pinned_subset_for_arrow_keys, monkeypatch,
):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    win = pinned_subset_for_arrow_keys
    dialog = win._subset_ts_dialog
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: dialog))
    override = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key_Right, Qt.NoModifier)
    override.setAccepted(False)
    assert win._pin_arrow_filter.eventFilter(dialog, override) is True
    assert override.isAccepted()
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Right, Qt.NoModifier)
    assert win._pin_arrow_filter.eventFilter(dialog, press) is True
    assert win._viewport.pinned_subset() == (2, 4)


def test_arrow_keys_are_not_taken_for_unrelated_windows(
    pinned_subset_for_arrow_keys, monkeypatch,
):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QWidget

    win = pinned_subset_for_arrow_keys
    unrelated = QWidget()
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: unrelated))
    try:
        for event_type in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            event = QKeyEvent(event_type, Qt.Key_Right, Qt.NoModifier)
            assert win._pin_arrow_filter.eventFilter(unrelated, event) is False
        assert win._viewport.pinned_subset() == (2, 3)
    finally:
        unrelated.close()


def test_arrow_keys_stay_with_a_focused_input_in_the_time_series_window(
    pinned_subset_for_arrow_keys, monkeypatch,
):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QSpinBox

    win = pinned_subset_for_arrow_keys
    dialog = win._subset_ts_dialog
    spin = QSpinBox(dialog)
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: dialog))
    monkeypatch.setattr(QApplication, "focusWidget", staticmethod(lambda: spin))
    try:
        for event_type in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            event = QKeyEvent(event_type, Qt.Key_Right, Qt.NoModifier)
            assert win._pin_arrow_filter.eventFilter(spin, event) is False
        assert win._viewport.pinned_subset() == (2, 3)
    finally:
        spin.close()


def test_escape_does_not_clear_pins_while_the_time_series_window_is_active(
    pinned_subset_for_arrow_keys, monkeypatch,
):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    win = pinned_subset_for_arrow_keys
    dialog = win._subset_ts_dialog
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: dialog))
    escape = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    assert win._pin_arrow_filter.eventFilter(dialog, escape) is False
    assert win._viewport.pinned_subset() == (2, 3)


def test_pinned_subset_cleared_when_results_gone_and_survives_grid(main_window):
    """Pins are released when results disappear and retained on a same-shaped grid."""
    from src.core.dic_engine import DICResult
    rows = cols = 4
    gx, gy = np.meshgrid(np.arange(cols) * 10.0, np.arange(rows) * 10.0)
    z = np.zeros((rows, cols), np.float32)
    result = DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
    )
    main_window._current_result = result
    main_window._results = [result]
    main_window._refresh_subset_picking()
    vp = main_window._viewport
    vp.set_pinned_subset(2, 2)

    # re-enable picking on the same grid (equivalent to advancing a frame) -> pin retained
    main_window._refresh_subset_picking()
    assert vp.pinned_subset() == (2, 2)

    # results disappear -> pin released
    main_window._current_result = None
    main_window._results = []
    main_window._refresh_subset_picking()
    assert vp.pinned_subset() == (-1, -1)


def test_multi_pin_palette_and_active_pin_controls(main_window, app, monkeypatch):
    """Check added pins, plotted palette colors, active-pin movement, and clearing."""
    from src.core.dic_engine import DICResult
    from src.gui.plot_export import pin_color_hex
    import src.gui.plot_export as pe

    rows = cols = 8
    gx, gy = np.meshgrid(np.arange(cols) * 20.0 + 40.0,
                         np.arange(rows) * 20.0 + 40.0)
    z = np.zeros((rows, cols), np.float32)
    result = DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
    )
    main_window._current_frame = np.full((240, 240), 100, np.uint8)
    main_window._current_result = result
    main_window._results = [result]
    main_window._refresh_subset_picking()
    vp = main_window._viewport
    fw = QApplication.focusWidget()
    if fw is not None:
        fw.clearFocus()

    try:
        # a single right-click -> 1 pin
        main_window._on_subset_right_clicked(1, 1)
        assert vp.pins() == [(1, 1)]
        # equivalent to Ctrl+right-click (assumes the view already called add_pin -> done directly here)
        vp.add_pin(2, 3)
        main_window._on_subset_add_clicked(2, 3)
        vp.add_pin(4, 5)
        main_window._on_subset_add_clicked(4, 5)
        assert vp.pins() == [(1, 1), (2, 3), (4, 5)]
        assert vp.active_pin_index() == 2

        # the dialog is in multi mode, and colors match the palette
        dlg = main_window._subset_ts_dialog
        assert dlg is not None
        assert dlg._subsets == [(1, 1), (2, 3), (4, 5)]
        assert dlg._subset_colors == [pin_color_hex(0), pin_color_hex(1), pin_color_hex(2)]

        # overlay drawing: render draws multiple lines (3 lines if only raw is shown)
        dlg._show_filtered = False
        dlg._redraw()
        assert len(dlg._ax.get_lines()) == 3
        from matplotlib.colors import to_hex
        got = [to_hex(ln.get_color()) for ln in dlg._ax.get_lines()]
        assert got == [pin_color_hex(0), pin_color_hex(1), pin_color_hex(2)]

        # arrow keys only move the last (active) pin
        assert vp.move_pinned(0, 1) is True
        assert vp.pins() == [(1, 1), (2, 3), (4, 6)]
        assert vp.pins()[0] == (1, 1) and vp.pins()[1] == (2, 3)

        # Ctrl+click an existing pin -> no increase, just activates it
        vp.add_pin(1, 1)
        assert vp.pins() == [(1, 1), (2, 3), (4, 6)]
        assert vp.active_pin_index() == 0

        # Esc-equivalent clears all
        vp.clear_pinned_subset()
        assert vp.pins() == []
        assert vp.pinned_subset() == (-1, -1)
    finally:
        if main_window._subset_ts_dialog is not None:
            main_window._subset_ts_dialog.close()


def test_show_hover_values_updates_statusbar(main_window):
    """Hover values use user-facing point and field labels."""
    from src.core.dic_engine import DICResult

    rows = cols = 4
    gx, gy = np.meshgrid(np.arange(cols) * 20.0 + 50.0,
                         np.arange(rows) * 20.0 + 30.0)
    u = np.full((rows, cols), 1.25, np.float32)
    v = np.full((rows, cols), -0.5, np.float32)
    exx = np.full((rows, cols), 0.0123, np.float32)
    result = DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.full((rows, cols), 0.987, np.float32),
        exx=exx, eyy=exx.copy(), exy=exx.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
    )
    main_window._current_result = result
    main_window._results = [result]

    main_window._show_hover_values(1, 2)
    msg = main_window.statusBar().currentMessage()
    assert "観測点（行1, 列2）" in msg
    assert "U=+1.250" in msg
    assert "V=-0.500" in msg
    assert "0.987" in msg
    assert "Exx=" in msg
    assert "subset(" not in msg
    assert "exx=" not in msg


def test_subset_picking_enabled_even_in_heatmap_mode(main_window):
    """Picking (hover/right-click) is enabled in heatmap display too."""
    from src.core.dic_engine import DICResult

    rows = cols = 3
    z = np.zeros((rows, cols), np.float32)
    gx, gy = np.meshgrid(np.arange(cols) * 10.0, np.arange(rows) * 10.0)
    result = DICResult(
        displacements=np.stack([z, z], axis=-1),
        correlation=np.ones((rows, cols), np.float32),
        exx=z.copy(), eyy=z.copy(), exy=z.copy(),
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
    )
    main_window._current_result = result
    main_window._results = [result]
    # the default display mode is heatmap_raw
    assert main_window._selected_display_mode() == "heatmap_raw"
    main_window._refresh_subset_picking()
    assert main_window._viewport._subset_picking_enabled

    # disabled when there are no results
    main_window._current_result = None
    main_window._results = []
    main_window._refresh_subset_picking()
    assert not main_window._viewport._subset_picking_enabled


def test_blend_overlay_deformed_uses_displayed_result_grid(main_window):
    """Check drawing uses the passed result grid rather than the raw current-result grid."""
    from src.core.dic_engine import DICResult

    rows = cols = 4
    gx_raw = np.zeros((rows, cols), np.float32)
    gy = np.zeros((rows, cols), np.float32)
    for r in range(rows):
        for c in range(cols):
            gx_raw[r, c] = 30 + c * 20        # raw (jumped) representative x position in {30,50,70,90}
            gy[r, c] = 20 + r * 20
    z = np.zeros((rows, cols), np.float32)

    def _mk(gx):
        return DICResult(
            displacements=np.stack([z, z], axis=-1),
            correlation=np.ones((rows, cols), np.float32),
            exx=z.copy(), eyy=z.copy(), exy=z.copy(), grid_x=gx, grid_y=gy,
        )

    raw = _mk(gx_raw)
    corrected = _mk(gx_raw + 120.0)            # after correction = position with the jump undone, x in {150..210}

    main_window._current_result = raw          # set the raw (jumped) result as current
    norm = np.full((rows, cols), 200, np.uint8)
    display = np.zeros((120, 320, 3), np.uint8)

    # pass the corrected result for drawing -> positioning should use the corrected grid
    main_window._blend_overlay_deformed(display, norm, corrected, alpha=1.0)

    nz = np.any(display > 0, axis=2)
    cols_with_color = np.where(nz.any(axis=0))[0]
    assert cols_with_color.size > 0
    # color lands on the corrected grid_x={150..210} (not the raw {30..90})
    assert cols_with_color.min() >= 145, \
        f"min={cols_with_color.min()}: 生(current_result)座標で描画している疑い"
    assert cols_with_color.max() <= 215


def test_blend_overlay_fixed_vs_follow_differ(main_window, monkeypatch):
    """Check fixed and follow drawings differ for a sheared tracked grid."""
    from src.core.dic_engine import DICResult

    rows = cols = 5
    gx = np.zeros((rows, cols), np.float32)
    gy = np.zeros((rows, cols), np.float32)
    for r in range(rows):
        for c in range(cols):
            gx[r, c] = 30 + c * 15 + r * 12   # shifts right per row = a sheared, post-tracking grid
            gy[r, c] = 30 + r * 15
    u = np.full((rows, cols), 10.0, np.float32)
    v = np.zeros((rows, cols), np.float32)
    disp = np.stack([u, v], axis=-1)
    exx = np.full((rows, cols), 0.05, np.float32)
    result = DICResult(
        displacements=disp, correlation=np.ones((rows, cols), np.float32),
        exx=exx, eyy=exx.copy(), exy=exx.copy(), grid_x=gx, grid_y=gy,
    )
    main_window._current_result = result
    data = exx
    monkeypatch.setattr(main_window, "_resolve_overlay_range", lambda *a, **k: (0.0, 0.1))
    monkeypatch.setattr(main_window, "_selected_overlay_key", lambda: "exx")
    main_window._slider_opacity.setValue(100)

    combo = main_window._combo_draw_style

    combo.setCurrentIndex(combo.findData("cell_fixed"))    # fixed (per cell)
    disp_fixed = np.zeros((220, 240, 3), np.uint8)
    main_window._blend_overlay(disp_fixed, data, result)
    mask_fixed = np.any(disp_fixed > 0, axis=2)

    combo.setCurrentIndex(combo.findData("cell_follow"))   # deformation-follow
    disp_follow = np.zeros((220, 240, 3), np.uint8)
    main_window._blend_overlay(disp_follow, data, result)
    mask_follow = np.any(disp_follow > 0, axis=2)

    assert mask_fixed.any() and mask_follow.any()
    # fixed (bounding box) and follow (sheared quadrilateral) cover different pixels
    assert not np.array_equal(mask_fixed, mask_follow), \
        "fixed と follow が同一被覆（変形追従が効いていない疑い）"


def test_correction_params_from_preset_none():
    """Returns None when extra_preset is None."""
    from src.gui.batch_panel import _correction_params_from_preset
    assert _correction_params_from_preset(None) is None


def test_correction_params_from_preset_disabled():
    """Returns None when correction_enabled=False (apply is skipped)."""
    from src.gui.batch_panel import _correction_params_from_preset
    cp = _correction_params_from_preset({
        "correction_enabled": False,
        "correction_threshold": 2.0,
    })
    assert cp is None


def test_correction_params_from_preset_enabled():
    """Builds a CorrectionParameters when correction_enabled=True."""
    from src.gui.batch_panel import _correction_params_from_preset
    cp = _correction_params_from_preset({
        "correction_enabled": True,
        "correction_threshold": 2.5,
        "correction_window": 3,
        "correction_degree": 2,
        "correction_mode": "outliers_only",
    })
    assert cp is not None
    assert cp.enabled is True
    assert cp.outlier_threshold == 2.5
    assert cp.polyfit_window == 3
    assert cp.polyfit_degree == 2
    assert cp.mode == "outliers_only"


def test_apply_correction_to_results_passthrough_when_none():
    """Returns the same list unchanged (no-op) when correction_params=None."""
    from src.gui.batch_panel import _apply_correction_to_results
    fake_results = ["r0", "r1", "r2"]
    out = _apply_correction_to_results(
        fake_results, None, step_size=5, displacement_smoothing_sigma=0.0
    )
    assert out is fake_results  # returns the same object (no copy)


def test_apply_correction_to_results_passthrough_when_disabled():
    """Returns the same list unchanged when correction_params.enabled=False."""
    from src.gui.batch_panel import _apply_correction_to_results
    from src.core.correction import CorrectionParameters
    cp = CorrectionParameters(enabled=False)
    fake_results = ["r0", "r1"]
    out = _apply_correction_to_results(
        fake_results, cp, step_size=5, displacement_smoothing_sigma=0.0
    )
    assert out is fake_results


def test_batch_serial_csv_applies_correction(app, tmp_path, monkeypatch):
    """Check serial processing calls correction and creates a strain CSV."""
    import numpy as np
    import cv2
    from pathlib import Path
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for i in range(4):
        cv2.imwrite(str(seq / f"Img{i:06d}.tif"), base)

    # spy on apply_correction_to_result
    call_count = {"n": 0}
    from src.core import correction as _corr
    orig = _corr.apply_correction_to_result

    def spy(result, params, step_size, displacement_smoothing_sigma=0.0, **kw):
        call_count["n"] += 1
        return orig(result, params, step_size, displacement_smoothing_sigma, **kw)

    monkeypatch.setattr(_corr, "apply_correction_to_result", spy)
    # Correction imports occur inside the call and see the patched function.

    csv_root = tmp_path / "csv"
    save_dir = tmp_path / "out"
    job = BatchJob(
        path=seq, fps=30.0, start_frame=0, end_frame=4, step=1,
        n_source_frames=4,
    )
    thread = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=save_dir,
        csv_root=csv_root,
        export_strain=True,
        export_displacement=False,
        max_workers=1,
        roi=(10, 10, 40, 40),
        extra_preset={
            "correction_enabled": True,
            "correction_threshold": 2.0,
            "correction_window": 2,
            "correction_degree": 2,
            "correction_mode": "outliers_only",
        },
    )
    thread._run_serial()

    # the CSV file was generated
    csv_files = list(csv_root.glob("*_strain.csv"))
    assert len(csv_files) == 1, f"strain CSV が生成されていない: {csv_files}"
    # At least three correction calls are recorded for the three analyzed frames.
    assert call_count["n"] >= 3, (
        f"apply_correction_to_result が呼ばれていない (n={call_count['n']})"
    )


def test_batch_serial_csv_failure_warns_without_losing_project(
    app, tmp_path, monkeypatch,
):
    """Check CSV failure emits a warning while a saved project file remains."""

    from pathlib import Path
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(1)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for i in range(3):
        cv2.imwrite(str(seq / f"Img{i:06d}.tif"), base)

    def fail_csv(*_args, **_kwargs):
        raise OSError(
            r"C:\private\experiment\strain.csv: permission denied"
        )

    monkeypatch.setattr(ResultExporter, "to_subset_strain_csv", fail_csv)
    warnings: list[tuple[int, str]] = []
    finished: list[tuple[int, str]] = []
    thread = BatchAnalysisThread(
        jobs=[BatchJob(
            path=seq, fps=30.0, start_frame=0, end_frame=3, step=1,
            n_source_frames=3,
        )],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=tmp_path / "projects",
        csv_root=tmp_path / "csv",
        export_strain=True,
        max_workers=1,
        roi=(10, 10, 40, 40),
    )
    thread.job_warning.connect(
        lambda index, message: warnings.append((index, str(message)))
    )
    thread.job_finished.connect(
        lambda index, path: finished.append((index, str(path)))
    )

    thread._run_serial()

    assert thread._terminal_summary == (1, 1)
    assert len(finished) == 1
    assert Path(finished[0][1]).is_file()
    assert len(warnings) == 1
    warning = warnings[0][1]
    assert "CSV" in warning
    assert "解析プロジェクトは保存" in warning
    assert "permission denied" not in warning
    assert "C:\\private" not in warning
    assert "OSError" not in warning


def test_batch_serial_csv_no_correction_when_disabled(app, tmp_path, monkeypatch):
    """Check a strain CSV is created without calling disabled correction."""
    import numpy as np
    import cv2
    from pathlib import Path
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for i in range(3):
        cv2.imwrite(str(seq / f"Img{i:06d}.tif"), base)

    call_count = {"n": 0}
    from src.core import correction as _corr
    orig = _corr.apply_correction_to_result

    def spy(result, params, step_size, displacement_smoothing_sigma=0.0, **kw):
        call_count["n"] += 1
        return orig(result, params, step_size, displacement_smoothing_sigma, **kw)

    monkeypatch.setattr(_corr, "apply_correction_to_result", spy)

    csv_root = tmp_path / "csv"
    save_dir = tmp_path / "out"
    job = BatchJob(
        path=seq, fps=30.0, start_frame=0, end_frame=3, step=1,
        n_source_frames=3,
    )
    thread = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=save_dir,
        csv_root=csv_root,
        export_strain=True,
        export_displacement=False,
        max_workers=1,
        roi=(10, 10, 40, 40),
        extra_preset={
            "correction_enabled": False,
        },
    )
    thread._run_serial()

    csv_files = list(csv_root.glob("*_strain.csv"))
    assert len(csv_files) == 1
    # correction is never called
    assert call_count["n"] == 0, (
        f"correction_enabled=False なのに呼ばれた (n={call_count['n']})"
    )


def test_batch_thread_serial_passes_roi_to_engine(app, tmp_path, monkeypatch):
    """BatchAnalysisThread (serial) passes ROI to DICEngine.set_reference_image.

    End-to-end integration test: runs a job with ROI=(10,20,40,30) and confirms
    DICEngine.set_reference_image is called with the roi.
    """
    import numpy as np
    import cv2
    from pathlib import Path
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    # build a small TIF sequence
    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for i in range(3):
        cv2.imwrite(str(seq / f"Img{i:06d}.tif"), base)

    # spy on DICEngine.set_reference_image
    captured = {}
    from src.core import dic_engine as _de
    orig = _de.DICEngine.set_reference_image

    def spy(self, image, roi=None):
        captured["roi"] = roi
        # The spy covers set_reference; real processing still runs.
        return orig(self, image, roi)

    monkeypatch.setattr(_de.DICEngine, "set_reference_image", spy)

    job = BatchJob(
        path=seq, fps=30.0, start_frame=0, end_frame=3, step=1,
        n_source_frames=3,
    )
    thread = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=tmp_path / "out",
        max_workers=1,
        roi=(10, 20, 40, 30),
    )
    # Run the serial path synchronously.
    thread._run_serial()
    assert captured.get("roi") == (10, 20, 40, 30), (
        f"ROI が DICEngine に渡されていません: {captured}"
    )


def test_batch_saved_dicproj_contains_extra_preset_fields(app, tmp_path):
    """Check selected correction, incompressibility, temporal-filter, scale, and ROI fields in batch project metadata."""
    import numpy as np
    import cv2
    import zipfile
    import json
    from pathlib import Path
    from src.gui.batch_panel import BatchAnalysisThread, BatchJob
    from src.core.dic_engine import DICParameters

    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for i in range(3):
        cv2.imwrite(str(seq / f"Img{i:06d}.tif"), base)

    extra = {
        "scale_mm_per_px": 0.0125,
        "correction_enabled": True,
        "correction_threshold": 2.0,
        "correction_window": 9,
        "correction_degree": 2,
        "correction_mode": "isotropic",
        "incompressibility_enabled": True,
        "incompressibility_formula": "linear",
        "tf_hampel_on": True,
        "tf_hampel_window": 7,
        "tf_hampel_n_sigma": 3.0,
        "tf_detrend_on": True,
        "tf_hp_on": True,
        "tf_hp_hz": 5.0,
        "tf_lp_on": True,
        "tf_lp_hz": 0.5,
    }

    save_dir = tmp_path / "out"
    job = BatchJob(
        path=seq, fps=60.0, start_frame=0, end_frame=3, step=1,
        n_source_frames=3,
    )
    thread = BatchAnalysisThread(
        jobs=[job],
        params=DICParameters(subset_size=11, step_size=5, search_range=8),
        save_root=save_dir,
        max_workers=1,
        roi=(10, 20, 40, 30),
        extra_preset=extra,
    )
    thread._run_serial()

    # inspect the saved .dicproj zip
    dicproj_files = list(save_dir.glob("*.dicproj"))
    assert len(dicproj_files) == 1, (
        f"想定: 1 個の .dicproj, 実際: {dicproj_files}"
    )
    with zipfile.ZipFile(str(dicproj_files[0])) as z:
        # project.json is the standard project metadata name.
        names = z.namelist()
        candidates = [n for n in names if n.endswith(".json")]
        assert candidates, f"JSON が見つからない: {names}"
        # Read the project metadata JSON.
        json_name = next(
            (n for n in candidates if "project" in n.lower()), candidates[0]
        )
        data = json.loads(z.read(json_name).decode("utf-8"))

    # find the preset section (depends on the project.json structure)
    assert "project.json" in names
    preset = data["preset"]
    # Check the selected saved preset fields.
    assert preset.get("scale_mm_per_px") == 0.0125
    assert preset.get("correction_enabled") is True
    assert preset.get("correction_threshold") == 2.0
    assert preset.get("correction_window") == 9
    assert preset.get("incompressibility_enabled") is True
    assert preset.get("tf_hampel_on") is True
    assert preset.get("tf_hampel_window") == 7
    assert preset.get("tf_lp_on") is True
    assert preset.get("tf_lp_hz") == 0.5
    assert not {"tf_detrend_on", "tf_hp_on", "tf_hp_hz"}.intersection(preset)
    # The analysis region is saved too.
    assert preset.get("roi_enabled") is True
    assert preset.get("roi") == [10, 20, 40, 30]


def test_batch_panel_preset_override_ref_config(app):
    """Reflects the override's ref_avg_* into ReferenceFrameConfig."""
    from src.gui.batch_panel import BatchAnalysisPanel
    from src.core.dic_engine import DICParameters
    from src.core.reference_builder import ReferenceFrameConfig

    panel = BatchAnalysisPanel(
        params_provider=lambda: DICParameters(),
        ref_config_provider=lambda: ReferenceFrameConfig(
            enabled=False, n_frames=1, start_offset=0
        ),
    )
    panel._override_preset = {
        "ref_avg_enabled": True,
        "ref_avg_n_frames": 7,
        "ref_avg_start_offset": 2,
    }
    rc = panel._resolve_ref_config()
    assert rc is not None and rc.enabled is True
    assert rc.n_frames == 7
    assert rc.start_offset == 2
    panel.deleteLater()


