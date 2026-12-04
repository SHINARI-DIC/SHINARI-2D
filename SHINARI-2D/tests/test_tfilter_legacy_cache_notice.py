"""Explain discarded strain-only caches without changing filter calculations.

Small fabricated projects exercise the IO boundary. GUI tests restore three
constructed result frames and never start the temporal-filter worker.
"""

from __future__ import annotations

import io
import os
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QFileDialog, QMessageBox, QStackedWidget, QTabWidget

from src import i18n
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectData, ProjectFile
from src.gui import app_window as aw, theme
from src.gui.ui_profile import UiProfile


_STATUS_JA = (
    "ステータス: ⚠ 保存されたフィルタ結果は古い形式のため読み込みません。"
    "「全解析結果に適用」で作り直せます"
)
_TOOLTIP_JA = (
    "保存された時系列フィルタの結果は古い形式"
    "（ひずみ3成分だけで、変位と追跡格子の座標を含まない）のため、読み込みません。\n"
    "保存されていたフィルタの設定は画面に戻してあります。"
    "「全解析結果に適用」を押すと、この設定で作り直します。\n"
    "古い版とは計算方法が違うため、作り直した値は古い値と一致しないことがあります。\n"
    "上書き保存すると、古い結果はファイルから除かれます。"
)
_STATUS_EN = (
    "Status: ⚠ The saved filter result uses an older format and was not loaded. "
    "Press “Apply to all analysis results” to rebuild it"
)
_TOOLTIP_EN = (
    "The time-series filter result saved in this project uses an older format "
    "(only the three strain components, without displacement or tracked-grid coordinates) and is not loaded.\n"
    "The saved filter settings have been restored. Press “Apply to all analysis results” "
    "to rebuild the result with these settings.\n"
    "Because the older version calculated it differently, the rebuilt values may not match the old ones.\n"
    "Saving over the project removes the old result from the file."
)
_DEFAULT_JA = "ステータス: 未適用（解析結果が更新された）"


def _results(count=3):
    """Return small coherent displacement/grid states without running DIC."""
    yy, xx = np.mgrid[0:5, 0:5].astype(np.float32)
    xx *= 5.0
    yy *= 5.0
    results = []
    for index in range(count):
        u = np.full(xx.shape, 0.1 * index, dtype=np.float32)
        v = np.full(yy.shape, 0.2 * index, dtype=np.float32)
        zeros = np.zeros(xx.shape, dtype=np.float32)
        results.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones(xx.shape, dtype=np.float32),
            exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
            grid_x=xx + u, grid_y=yy + v, backend="test",
        ))
    return results


def _save_cache(tmp_path, *, raw_count=3, cache_count=3):
    return ProjectFile.save(
        str(tmp_path / "filter.dicproj"),
        preset={"method": "TplMatch", "subset_size": 21,
                "step_size": 5, "search_range": 15, "analysis_input": "native"},
        results=_results(raw_count), tfilter_results=_results(cache_count),
        tfilter_meta={"params_key": [True]},
    )


def _replace_tfilter(path, arrays):
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    with zipfile.ZipFile(path, "r") as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members[ProjectFile.TFILTER_NAME] = payload.getvalue()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)


@pytest.fixture
def window_factory(app, monkeypatch):
    """Select language before construction; keep dialog stubs until close."""
    windows = []
    blocked_workers = []
    file_dialog_calls = []
    dialogs = {name: [] for name in ("information", "warning", "critical")}
    for name in dialogs:
        monkeypatch.setattr(
            QMessageBox, name,
            lambda _parent, title, body, *args, _name=name, **kwargs:
            dialogs[_name].append((title, body)),
        )
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)

    def record_file_dialog(*args, **kwargs):
        file_dialog_calls.append((args, kwargs))
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", record_file_dialog)
    # Restore the original language only after every window has closed.
    monkeypatch.setattr(i18n, "_LANG", i18n.get_language())
    monkeypatch.setattr(aw.MainWindow, "_restore_layout_prefs", lambda self: None)
    monkeypatch.setattr(aw.MainWindow, "_save_layout_prefs", lambda self: None)
    monkeypatch.setattr(
        aw.MainWindow, "_request_raw_finite_strain_cache", lambda *a, **k: None,
    )
    monkeypatch.setattr(
        aw.MainWindow, "_prewarm_corrected_results_cache", lambda *a, **k: None,
    )

    def create(language="ja"):
        assert not windows, "one window per test keeps the global language unambiguous"
        i18n.set_language(language)
        window = aw.MainWindow()
        windows.append(window)
        return window, dialogs

    create.blocked_workers = blocked_workers
    yield create

    for window in reversed(windows):
        # The only worker permitted in these tests is the filter worker, which
        # is explicitly prevented from starting. Release it even when a status
        # assertion has failed.
        assert window._io_thread is None
        worker = window._tfilter_worker
        if worker is not None:
            assert isinstance(worker, aw._TemporalFilterWorker)
            assert worker in blocked_workers
            assert not worker.isRunning()
            window._on_tfilter_worker_finished(worker)
        monkeypatch.setattr(window, "_shell_force_close", True, raising=False)
        assert window.close(), "close while all dialog/worker patches remain active"
        # Keep the closed wrapper alive until monkeypatch restores its Python
        # attributes. The shared main_window fixture uses the same close-first
        # lifecycle; do not destroy it before monkeypatch teardown.
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    assert file_dialog_calls == [], "constructed project loading must not ask for a source file"


def _load(window, monkeypatch, tmp_path, *, issue="legacy_strain_only"):
    preset = window._preset_dict()
    preset.update(
        tf_hampel_on=True, tf_median_on=False, tf_ma_on=False, tf_lp_on=False,
        correction_enabled=False,
    )
    data = ProjectData(
        preset=preset, results=_results(), tfilter_results=[],
        tfilter_restore_issue=issue, n_frames=3,
    )
    finished = []
    finish = window._finish_project_load

    def record_finish(request, success):
        finish(request, success)
        finished.append(success)

    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_finish_project_load", record_finish)
        patcher.setattr(window, "_loading_project_path", str(tmp_path / "gui.dicproj"), raising=False)
        window._on_project_loaded(data)
    assert finished == [True], "the real restore slot must complete successfully"
    assert len(window._results) == 3
    assert window._chk_tf_hampel.isChecked()
    return data


def _assert_notice(window, *, english=False):
    label = window._lbl_tfilter_status
    assert label.text() == (_STATUS_EN if english else _STATUS_JA)
    assert label.toolTip() == (_TOOLTIP_EN if english else _TOOLTIP_JA)
    assert theme.c("status_warn") in label.styleSheet()
    assert window._tfilter_cache is None


def _reveal(widget):
    """Lay out every tab containing the status label before measuring it."""
    child, parent = widget, widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QStackedWidget):
            tabs = parent.parentWidget()
            if isinstance(tabs, QTabWidget):
                tabs.setCurrentWidget(child)
            else:
                parent.setCurrentWidget(child)
        child, parent = parent, parent.parentWidget()


def test_partial_state_cache_has_no_legacy_issue(tmp_path):
    path = _save_cache(tmp_path)
    with zipfile.ZipFile(path, "r") as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.TFILTER_NAME)),
                     allow_pickle=False) as cache:
            assert {"u", "v", "grid_x", "grid_y"} <= set(cache.files)
            arrays = {name: cache[name].copy() for name in cache.files if name != "u"}
    assert {"v", "grid_x", "grid_y"} <= set(arrays)
    _replace_tfilter(path, arrays)
    data = ProjectFile.load(str(path))
    assert data.tfilter_results == []
    assert data.tfilter_meta == {}
    assert data.tfilter_restore_issue == ""
    assert len(data.results) == 3


def test_frame_mismatch_has_no_legacy_issue(tmp_path):
    path = _save_cache(tmp_path, raw_count=5, cache_count=2)
    data = ProjectFile.load(str(path))
    assert data.tfilter_results == []
    assert data.tfilter_meta == {}
    assert data.tfilter_restore_issue == ""
    assert len(data.results) == 5


def test_legacy_cache_status_text_and_tooltip(window_factory, monkeypatch, tmp_path):
    window, dialogs = window_factory()
    _load(window, monkeypatch, tmp_path)
    _assert_notice(window)
    assert dialogs == {"information": [], "warning": [], "critical": []}


def test_invalidate_restores_default_status_and_clears_tooltip(
    window_factory, monkeypatch, tmp_path,
):
    window, _ = window_factory()
    _load(window, monkeypatch, tmp_path)
    _assert_notice(window)
    window._invalidate_tfilter_cache()
    assert window._lbl_tfilter_status.text() == _DEFAULT_JA
    assert window._lbl_tfilter_status.toolTip() == ""


def test_apply_start_clears_tooltip(window_factory, monkeypatch, tmp_path):
    window, dialogs = window_factory()
    _load(window, monkeypatch, tmp_path)
    _assert_notice(window)
    started = []

    def record_start(worker, *args, **kwargs):
        window_factory.blocked_workers.append(worker)
        started.append(worker)

    monkeypatch.setattr(aw._TemporalFilterWorker, "start", record_start)
    window._on_tfilter_apply_clicked()
    assert started == [window._tfilter_worker]
    assert not started[0].isRunning()
    assert window._lbl_tfilter_status.text() == "ステータス: 計算中…"
    assert window._lbl_tfilter_status.toolTip() == ""
    assert dialogs == {"information": [], "warning": [], "critical": []}
    # window_factory finalizes this never-started QThread before closing the
    # parent, including when one of the assertions above fails.


def test_no_issue_shows_default_text(window_factory, monkeypatch, tmp_path):
    window, _ = window_factory()
    # Start with a real legacy notice to verify that loading another project
    # clears both its text and its tooltip, not only a new label's defaults.
    _load(window, monkeypatch, tmp_path)
    _assert_notice(window)
    _load(window, monkeypatch, tmp_path, issue="")
    assert window._lbl_tfilter_status.text() == _DEFAULT_JA
    assert window._lbl_tfilter_status.toolTip() == ""
    assert window._tfilter_cache is None


def test_english_status_text(window_factory, monkeypatch, tmp_path):
    window, dialogs = window_factory("en")
    _load(window, monkeypatch, tmp_path)
    _assert_notice(window, english=True)
    assert dialogs == {"information": [], "warning": [], "critical": []}


def test_mode_toggle_and_filter_change_keep_legacy_text(
    window_factory, monkeypatch, tmp_path,
):
    window, _ = window_factory()
    _load(window, monkeypatch, tmp_path)
    for profile in (UiProfile.RESEARCH, UiProfile.STANDARD, UiProfile.RESEARCH):
        window._apply_ui_profile_from_shell(profile)
        assert window._ui_profile_policy.profile is profile
        _assert_notice(window)
        for enabled in (False, True):
            window._chk_tf_hampel.setChecked(enabled)
            _assert_notice(window)


def test_japanese_status_fits_two_lines_at_820x620(
    window_factory, monkeypatch, tmp_path, app,
):
    window, _ = window_factory()
    _load(window, monkeypatch, tmp_path)
    window.resize(820, 620)
    window.show()
    _reveal(window._lbl_tfilter_status)
    for _ in range(5):
        app.processEvents()
    label = window._lbl_tfilter_status
    _assert_notice(window)
    assert window._chk_tf_hampel.isChecked()
    assert label.isVisible()
    assert (window.width(), window.height()) == (820, 620)
    width = label.width()
    height = label.heightForWidth(width)
    line_spacing = label.fontMetrics().lineSpacing()
    assert width >= 300, (width, window._main_splitter.sizes())
    assert 0 < height <= 2 * line_spacing, (width, height, line_spacing)


def test_legacy_cache_load_to_gui_preserves_notice_without_dialog(
    window_factory, monkeypatch, tmp_path,
):
    window, dialogs = window_factory()
    preset = window._preset_dict()
    preset.update(tf_hampel_on=True, tf_median_on=False, tf_ma_on=False,
                  tf_lp_on=False, correction_enabled=False)
    raw = _results()
    path = ProjectFile.save(
        str(tmp_path / "legacy-to-gui.dicproj"), preset=preset,
        results=raw, tfilter_results=_results(), tfilter_meta={"params_key": [True]},
    )
    _replace_tfilter(path, {name: np.stack([getattr(r, name) for r in raw])
                           for name in ("exx", "eyy", "exy")})
    data = ProjectFile.load(str(path))
    assert data.tfilter_restore_issue == "legacy_strain_only"
    assert data.tfilter_results == [] and data.tfilter_meta == {}
    assert len(data.results) == 3
    finished = []
    real_finish = window._finish_project_load

    def record_finish(request, success):
        real_finish(request, success)
        finished.append(success)

    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_finish_project_load", record_finish)
        patcher.setattr(window, "_loading_project_path", str(path), raising=False)
        window._on_project_loaded(data)
    assert finished == [True]
    assert len(window._results) == 3 and window._chk_tf_hampel.isChecked()
    assert window._lbl_tfilter_status.text() == i18n.tr(_STATUS_JA)
    assert window._lbl_tfilter_status.toolTip() == i18n.tr(_TOOLTIP_JA)
    _assert_notice(window)
    assert dialogs == {"information": [], "warning": [], "critical": []}
