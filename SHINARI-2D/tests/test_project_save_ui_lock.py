"""Regression tests for the project-save input lock."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QWidget

from src.core.dic_engine import (
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
)
from src.gui.app_window import MainWindow
from src.gui.widgets import (
    acquire_project_save_ui_lock,
    release_project_save_ui_lock,
)


class _IdleProjectSaveWorker(QThread):
    saved = Signal(object)
    failed = Signal(str)

    def __init__(self, *args, parent=None, **kwargs):
        super().__init__(parent)
        self.start_called = False

    def start(self, *args, **kwargs):  # type: ignore[override]
        self.start_called = True


class _FailingProjectSaveWorker(_IdleProjectSaveWorker):
    def start(self, *args, **kwargs):  # type: ignore[override]
        raise RuntimeError("raw worker startup detail")


class _FailingFiniteStrainWorker(QThread):
    computed = Signal(object)
    progress = Signal(int, int)
    failed = Signal(str)

    def __init__(self, *args, parent=None, **kwargs):
        super().__init__(parent)

    def start(self, *args, **kwargs):  # type: ignore[override]
        raise RuntimeError("raw finite-strain startup detail")


class _ExistingFiniteStrainWorker(QThread):
    """Represent a different cache request that is about to finish."""

    def isInterruptionRequested(self):  # type: ignore[override]
        return False


def _prepare_project_save(
    window: MainWindow,
    monkeypatch,
    *,
    measure: str = STRAIN_MEASURE_ENGINEERING,
) -> object:
    payload = object()
    monkeypatch.setattr(window, "_active_results", lambda: [payload])
    monkeypatch.setattr(window, "_project_preset_dict", lambda: {})
    monkeypatch.setattr(
        window, "_tfilter_cache_persistence_variant", lambda: None)
    monkeypatch.setattr(
        window, "_temporal_integration_cache_persistence_variant", lambda: None)
    monkeypatch.setattr(window, "_strain_measure", lambda: measure)
    # The window passes the result (or use_stored_lab_values=) since 1.25.6.
    monkeypatch.setattr(
        window, "_strain_measure_params",
        lambda *args, **kwargs: (1, 0.0, 1, 0.0))
    # An unexpected error dialog would wait forever offscreen; fail instead.
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda *args: pytest.fail(f"unexpected error dialog: {args[2:]}"))
    window._loader = None
    window._analysis_reference_frame = None
    return payload


def test_lock_disables_top_level_and_rejects_stale_release(app):
    root = QMainWindow()
    child = QWidget()
    root.setCentralWidget(child)
    owner = object()
    stale_owner = object()
    try:
        assert acquire_project_save_ui_lock(child, owner)
        assert not root.isEnabled()
        assert acquire_project_save_ui_lock(child, owner)
        assert not release_project_save_ui_lock(child, stale_owner)
        assert not root.isEnabled()
        assert release_project_save_ui_lock(child, owner)
        assert root.isEnabled()

        root.setEnabled(False)
        disabled_owner = object()
        assert acquire_project_save_ui_lock(child, disabled_owner)
        assert release_project_save_ui_lock(child, disabled_owner)
        assert not root.isEnabled()
    finally:
        root.setEnabled(True)
        root.close()
        root.deleteLater()
        app.processEvents()


def test_lock_reaches_shell_and_other_project_tabs(app):
    from src.gui.shell_window import ShellWindow

    shell = ShellWindow()
    owner = object()
    try:
        first = shell.current_main_window()
        second = shell.add_project_tab()
        assert first is not None
        assert acquire_project_save_ui_lock(first, owner)
        assert not shell.isEnabled()
        assert not first.isEnabled()
        assert not second.isEnabled()
        assert release_project_save_ui_lock(first, owner)
        assert shell.isEnabled()
    finally:
        release_project_save_ui_lock(shell, owner)
        shell.setEnabled(True)
        shell.close()
        shell.deleteLater()
        app.processEvents()


def test_busy_preset_save_never_opens_destination_dialog(
    main_window, monkeypatch,
):
    try:
        main_window._io_thread = object()
        dialog_called = False

        def _unexpected_dialog(*args, **kwargs):
            nonlocal dialog_called
            dialog_called = True
            pytest.fail("busy preset save must not open a destination dialog")

        monkeypatch.setattr(QFileDialog, "getSaveFileName", _unexpected_dialog)
        main_window._save_preset()

        assert not dialog_called
        assert "完了してから" in main_window.statusBar().currentMessage()
        main_window._io_thread = None
    finally:
        main_window._io_thread = None
        main_window._pending_project_save_request = None


def test_project_save_unlocks_only_when_exact_worker_finishes(
    main_window, monkeypatch, tmp_path,
):
    import src.gui.app_window as app_window_module

    _prepare_project_save(main_window, monkeypatch)
    monkeypatch.setattr(
        main_window, "_strain_recompute_required", lambda *args: False)
    monkeypatch.setattr(
        app_window_module, "_ProjectSaveWorker", _IdleProjectSaveWorker)

    main_window._save_project_to(str(tmp_path / "project.dicproj"))
    worker = main_window._io_thread
    assert isinstance(worker, _IdleProjectSaveWorker)
    assert worker.start_called
    assert not main_window.window().isEnabled()

    main_window._end_io_busy()
    assert not main_window.window().isEnabled()
    monkeypatch.setattr(main_window, "sender", lambda: worker)
    main_window._on_io_thread_finished()
    assert main_window._io_thread is None
    assert main_window.window().isEnabled()


def test_deferred_project_save_unlocks_when_snapshot_becomes_stale(
    main_window, monkeypatch, tmp_path,
):
    _prepare_project_save(
        main_window, monkeypatch, measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    monkeypatch.setattr(
        main_window, "_strain_recompute_required", lambda *args: True)
    monkeypatch.setattr(
        main_window, "_cached_finite_strain_results", lambda *args: None)
    monkeypatch.setattr(
        main_window, "_request_raw_finite_strain_cache",
        lambda *args, **kwargs: False,
    )

    main_window._save_project_to(str(tmp_path / "deferred.dicproj"))
    assert main_window._pending_project_save_request is not None
    assert not main_window.window().isEnabled()

    main_window._results_generation += 1
    main_window._resume_pending_project_save_if_ready()
    assert main_window._pending_project_save_request is None
    assert main_window.window().isEnabled()


def test_finite_strain_worker_start_failure_restores_input(
    main_window, monkeypatch, tmp_path,
):
    import src.gui.app_window as app_window_module

    _prepare_project_save(
        main_window, monkeypatch, measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    monkeypatch.setattr(
        main_window, "_strain_recompute_required", lambda *args: True)
    monkeypatch.setattr(
        main_window, "_cached_finite_strain_results", lambda *args: None)
    monkeypatch.setattr(
        app_window_module,
        "_FiniteStrainCacheWorker",
        _FailingFiniteStrainWorker,
    )
    shown = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args: shown.append(args[2]) or QMessageBox.Ok,
    )

    main_window._save_project_to(
        str(tmp_path / "finite-start-failure.dicproj"))

    assert main_window._pending_project_save_request is None
    assert main_window._strain_cache_worker is None
    assert main_window._strain_cache_worker_request is None
    assert main_window._busy is None or not main_window._busy.is_active()
    assert main_window.window().isEnabled()
    assert shown and "raw finite-strain" not in shown[0]
    assert "［不具合報告・要望…］" in shown[0]


def test_queued_finite_strain_worker_start_failure_restores_input(
    main_window, monkeypatch, tmp_path,
):
    import src.gui.app_window as app_window_module

    _prepare_project_save(
        main_window, monkeypatch, measure=STRAIN_MEASURE_GREEN_LAGRANGE)
    monkeypatch.setattr(
        main_window, "_strain_recompute_required", lambda *args: True)
    monkeypatch.setattr(
        main_window, "_cached_finite_strain_results", lambda *args: None)
    monkeypatch.setattr(
        app_window_module,
        "_FiniteStrainCacheWorker",
        _FailingFiniteStrainWorker,
    )
    previous_worker = _ExistingFiniteStrainWorker(main_window)
    main_window._strain_cache_worker = previous_worker
    main_window._strain_cache_worker_request = (
        main_window._results_generation,
        (id(object()),),
        STRAIN_MEASURE_GREEN_LAGRANGE,
        (1, 0.0, 1, 0.0),
    )
    shown = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args: shown.append(args[2]) or QMessageBox.Ok,
    )

    main_window._save_project_to(str(tmp_path / "queued-failure.dicproj"))
    assert main_window._pending_project_save_request is not None
    assert main_window._pending_strain_cache_requests
    assert not main_window.window().isEnabled()

    monkeypatch.setattr(main_window, "sender", lambda: previous_worker)
    main_window._on_raw_finite_strain_cache_finished()

    assert main_window._pending_project_save_request is None
    assert main_window._strain_cache_worker is None
    assert main_window._strain_cache_worker_request is None
    assert not main_window._pending_strain_cache_requests
    assert main_window._busy is None or not main_window._busy.is_active()
    assert main_window.window().isEnabled()
    assert shown and "raw finite-strain" not in shown[0]
    assert "［不具合報告・要望…］" in shown[0]


def test_project_worker_start_failure_restores_input_and_hides_details(
    main_window, monkeypatch, tmp_path,
):
    import src.gui.app_window as app_window_module

    _prepare_project_save(main_window, monkeypatch)
    monkeypatch.setattr(
        main_window, "_strain_recompute_required", lambda *args: False)
    monkeypatch.setattr(
        app_window_module, "_ProjectSaveWorker", _FailingProjectSaveWorker)
    shown = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args: shown.append(args[2]) or QMessageBox.Ok,
    )

    main_window._save_project_to(str(tmp_path / "start-failure.dicproj"))

    assert main_window._io_thread is None
    assert main_window._busy is None or not main_window._busy.is_active()
    assert main_window.window().isEnabled()
    assert shown and "raw worker" not in shown[0]
    assert "保存先" in shown[0]
