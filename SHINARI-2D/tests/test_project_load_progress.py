"""Archive progress remains indeterminate until the project is ready to view."""
from PySide6.QtCore import QObject, Signal

from src.gui.app_window import _ProjectLoadWorker
from src.i18n import tr


def test_worker_reports_multi_gigabyte_progress_and_passes_cancellation(monkeypatch):
    sentinel = object()
    seen = []

    def load(path, *, progress, is_cancelled, deferred_check=False):
        assert path == "large.dicproj"
        assert not is_cancelled()
        # The window checks mapped arrays after opening (v1.13).
        assert deferred_check is True
        progress(4 * 1024 ** 3, 8 * 1024 ** 3, "read:results.npz")
        progress(8 * 1024 ** 3, 8 * 1024 ** 3, "read:results.npz")
        return sentinel

    monkeypatch.setattr("src.gui.app_window.ProjectFile.load", load)
    worker = _ProjectLoadWorker("large.dicproj")
    worker.progress.connect(lambda percent, stage: seen.append((percent, stage)))
    loaded = []
    worker.loaded.connect(loaded.append)
    worker.run()
    assert seen == [(50, "read:results.npz"), (100, "read:results.npz")]
    assert loaded == [sentinel]


def test_archive_stages_keep_spinner_and_ignore_retired_worker(main_window, monkeypatch):
    class Worker(QObject):
        progress = Signal(int, str)

    current, retired = Worker(), Worker()
    monkeypatch.setattr(main_window, "_io_thread", current)
    current.progress.connect(main_window._on_project_read_progress)
    retired.progress.connect(main_window._on_project_read_progress)
    main_window._begin_io_busy(tr("プロジェクト読込中…"))
    try:
        bar = main_window._busy._bar
        # A completed archive stage is not a ready project. Its next stage
        # may restart at zero, so these per-stage percentages must never be
        # presented as overall loading completion.
        for percent, stage, label in (
            (100, "read:results.npz", "保存データを読み込み中…"),
            (0, "decode:results.npz", "保存データを展開中…"),
            (100, "decode:results.npz", "保存データを展開中…"),
            (0, "restore:results.npz", "解析結果を復元中…"),
        ):
            current.progress.emit(percent, stage)
            assert bar.minimum() == 0 and bar.maximum() == 0
            assert not bar.isTextVisible()
            assert main_window._busy._sub_label.text() == tr(label)

        retired.progress.emit(90, "read:results.npz")
        assert bar.minimum() == 0 and bar.maximum() == 0
        assert not bar.isTextVisible()
        assert main_window._busy._sub_label.text() == tr("解析結果を復元中…")
    finally:
        main_window._end_io_busy()
        monkeypatch.setattr(main_window, "_io_thread", None)


def test_later_determinate_operation_restores_percentage_text(main_window):
    busy = main_window._busy
    try:
        busy.show_busy_indeterminate(tr("プロジェクト読込中…"))
        assert busy._bar.maximum() == 0 and not busy._bar.isTextVisible()
        busy.show_busy(tr("プロジェクト保存中…"), percent=37)
        assert busy._bar.maximum() == 100 and busy._bar.value() == 37
        assert busy._bar.isTextVisible()
        busy.show_busy_indeterminate(tr("プロジェクト読込中…"))
        assert not busy._bar.isTextVisible()
        busy.update_progress(42)
        assert busy._bar.maximum() == 100 and busy._bar.value() == 42
        assert busy._bar.isTextVisible()
    finally:
        main_window._end_io_busy()
