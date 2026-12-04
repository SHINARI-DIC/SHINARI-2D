"""Apply an image-processing pipeline to multiple TIFF image folders.

The dialog discovers direct subfolders or a ``root/group/series/tif`` layout.
It copies the selected pipeline when Run is pressed and reports background
job progress through Qt signals.  The listed steps are the steps of that
copy while a batch runs, and of the selected pipeline otherwise.  For
explicit video/file inputs, use ``scripts/preprocess_batch.py --inputs``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import os
from src.preprocess.batch import (
    ERROR_BACKGROUND_IMAGE_MISSING,
    ERROR_BACKGROUND_RANGE,
    ERROR_BACKGROUND_SIZE_MISMATCH,
    ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE,
    ERROR_FIXED_UINT16_COMBINATION,
    ERROR_FIXED_UINT16_NONFINITE,
    ERROR_FIXED_UINT16_OUT_OF_RANGE,
    ERROR_FRAME_RANGE,
    ERROR_IMAGECODECS_UNAVAILABLE,
    ERROR_INVALID_BACKGROUND_PIXELS,
    ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    ERROR_OUTPUT_CHANGED,
    ERROR_OUTPUT_PATH_TOO_LONG,
    ERROR_REFERENCE_IMAGE_OUT_OF_RANGE,
    BatchOutputOverlapError,
    BatchResult,
    BatchTask,
    discover_three_level_tasks,
    discover_subfolders_with_tifs,
    pipeline_has_enabled_step,
    pipeline_supports_review_avi,
    run_batch,
    run_batch_parallel,
)
from src.preprocess.integer_output import check_static_conditions, unrecoverable_pixels
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
from src.preprocess.steps.optical_density import OpticalDensityStep
from src.gui import save_locations, theme
from src.gui.user_errors import (
    GENERAL as ERROR_GENERAL,
    LOAD_SETTINGS as ERROR_LOAD_SETTINGS,
    OPEN_DATA as ERROR_OPEN_DATA,
    integer_output_failure_message,
    output_changed_message,
    user_error_message,
)
from src.i18n import tr

logger = logging.getLogger(__name__)

# Bundled image-processing settings relative to the application source root.
PRESETS_DIR = Path(__file__).resolve().parents[3] / "presets" / "preprocess"


def output_path_too_long_message() -> str:
    """Return guidance for an export path-length failure, including temporary paths."""
    return tr(
        "保存先のパスが長すぎるため、書き出せませんでした。\n"
        "書き出し中は一時フォルダの分だけ長くなります。短いパスのフォルダを選んでください。"
    )


def batch_failure_message(
    error_kind: Optional[str], pipeline: Optional[ProcessingPipeline] = None,
) -> str:
    """Two-line guidance for a failed batch task, chosen by its ``error_kind``.

    ``pipeline`` is the settings the batch ran with; the ［16 bit整数で保存］
    guidance takes the step name and background maximum from it.
    """

    integer_message = integer_output_failure_message(error_kind, pipeline)
    if integer_message is not None:
        return integer_message
    if error_kind == ERROR_OUTPUT_PATH_TOO_LONG:
        return output_path_too_long_message()
    if error_kind == ERROR_OUTPUT_CHANGED:
        return output_changed_message()
    if error_kind == ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE:
        return tr(
            "［表示輝度範囲の測定］の範囲が、この系列の画像からはみ出しています。\n"
            "左端・上端・幅・高さをすべて0（画像全体）にするか、同じ大きさの画像の系列だけで実行してください。"
        )
    if error_kind == ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE:
        return tr(
            "［固定パターン除去］の範囲が、この系列の画像からはみ出しています。\n"
            "範囲は画素の位置で決まるため、同じ大きさの画像の系列だけで実行してください。"
        )
    if error_kind == ERROR_REFERENCE_IMAGE_OUT_OF_RANGE:
        return tr(
            "［表示輝度範囲の測定］の［基準画像番号］が、この系列の画像の枚数以上です。\n"
            "基準画像番号を0にするか、すべての系列にある番号にしてください。"
        )
    if error_kind == ERROR_BACKGROUND_SIZE_MISMATCH:
        return tr(
            "［I0 補正］または［光学濃度（OD）］の背景画像の大きさが、この系列の画像と違います。\n"
            "背景画像と同じ大きさの画像の系列だけで実行してください。"
        )
    if error_kind == ERROR_BACKGROUND_RANGE:
        return tr(
            "［光学濃度（OD）］の背景フォルダの枚数が、設定の範囲より少ないです。\n"
            "［開始番号:］［終了番号:］をフォルダの枚数に合わせてください。"
        )
    if error_kind == ERROR_FRAME_RANGE:
        return tr(
            "［書出し範囲 (1始まり):］が、この系列の枚数を超えています。\n"
            "範囲を系列の枚数以内にするか、終了を0（末尾）にしてください。"
        )
    if error_kind == ERROR_BACKGROUND_IMAGE_MISSING:
        return tr(
            "［I0 補正］または［光学濃度（OD）］の背景画像・フォルダが見つかりません。\n"
            "背景設定でファイルまたはフォルダを選び直してから実行してください。"
        )
    if error_kind == ERROR_INVALID_BACKGROUND_PIXELS:
        return tr(
            "［光学濃度（OD）］の背景に0以下または無効な値の画素が含まれています。\n"
            "すべて正の検出器カウントを持つ背景画像・フォルダを選び直してください。"
        )
    if error_kind == ERROR_FIXED_UINT16_OUT_OF_RANGE:
        return tr(
            "［固定スケール16 bit OD保存］の量子化値が 0〜65535 の範囲を超えました。\n"
            "背景範囲・倍率・オフセット設定を確認してから再実行してください。"
        )
    if error_kind == ERROR_FIXED_UINT16_NONFINITE:
        return tr(
            "［固定スケール16 bit OD保存］に無効な値（NaN・無限大）が含まれました。\n"
            "入力画像と［光学濃度（OD）］の背景設定を確認してください。"
        )
    if error_kind == ERROR_FIXED_UINT16_COMBINATION:
        return tr(
            "［固定スケール16 bit OD保存］を使えない組合せです。\n"
            "このステップは1つだけにし、［I0 補正］の［16 bit整数で保存］をOFF、後ろは［表示輝度範囲の測定］だけにしてください。"
        )
    if error_kind == ERROR_IMAGECODECS_UNAVAILABLE:
        return tr(
            "TIFF圧縮に必要な部品（imagecodecs）を読み込めませんでした。\n"
            "［TIFF圧縮:］を［非圧縮］にするか、アプリを閉じて setup.bat で環境を修復してください。"
        )
    return user_error_message(RuntimeError(), context=ERROR_GENERAL)


def _batch_status_label(status: str) -> str:
    """Return a user-facing label for the serialized BatchResult status."""
    return {
        "ok": tr("完了"),
        "skipped": tr("スキップ"),
        "failed": tr("失敗"),
        "cancelled": tr("中止"),
    }.get(status, tr("不明"))


def batch_result_note(
    result: BatchResult, pipeline: Optional[ProcessingPipeline] = None,
) -> str:
    """Return localized failure guidance, a skipped/cancelled-task note, or the 16-bit note."""
    if result.status == "failed":
        return batch_failure_message(result.error_kind, pipeline)
    if result.status == "skipped":
        return tr("出力は既にあります。作り直すには［既存出力を上書き］にチェックを入れて、もう一度実行してください。")
    if result.status == "cancelled" and result.n_frames_written > 0:
        return tr("途中までの出力は破棄しました。")
    return batch_integer_output_note(result)


def _batch_unrecoverable_pixels(result: BatchResult) -> int:
    return unrecoverable_pixels(
        {
            "background_invalid_pixels": result.background_invalid_pixels,
            "clipped_pixels": result.clipped_pixels,
        },
        result.n_frames_written,
    )


def batch_integer_output_note(result: BatchResult) -> str:
    """Log text for a series written as 16-bit integers: its scale and unrestorable pixels."""
    if result.status != "ok" or result.value_scale is None:
        return ""
    unrecoverable = _batch_unrecoverable_pixels(result)
    if unrecoverable:
        return tr("16 bit整数（倍率 {scale}）、戻せない画素 {n} 個").format(
            scale=int(result.value_scale), n=unrecoverable,
        )
    return tr("16 bit整数（倍率 {scale}）").format(scale=int(result.value_scale))


# ============================================================
# Worker thread
# ============================================================

class BatchThread(QThread):
    """Run preprocessing jobs off the GUI thread and emit progress signals."""

    overall_progress = Signal(int, int)            # (current_task_idx, total_tasks)
    task_started = Signal(int, object)             # (task_idx, BatchTask)
    task_done = Signal(int, object)                # (task_idx, BatchResult)
    frame_progress = Signal(int, int, int)         # (task_idx, current_frame, total)
    # (task_idx, phase, sampled_count, total_samples): fixed-pattern estimation
    # or CLAHE intensity-range sampling before frame processing.  Serial mode
    # only; subprocesses do not send per-sample progress.
    phase_progress = Signal(int, str, int, int)
    log_message = Signal(str)
    finished_batch = Signal(list)                  # list[BatchResult]
    failed = Signal(str)

    def __init__(
        self,
        pipeline: ProcessingPipeline,
        tasks: List[BatchTask],
        *,
        overwrite: bool,
        fps: float,
        log_path: Optional[Path],
        max_workers: int = 1,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.tasks = tasks
        self.overwrite = overwrite
        self.fps = fps
        self.log_path = log_path
        self.max_workers = max(1, int(max_workers))
        self._cancel_flag = False

    def cancel(self) -> None:
        self._cancel_flag = True

    def run(self) -> None:  # type: ignore[override]
        try:
            # Keep a dict to resolve task_idx
            idx_map = {id(t): i for i, t in enumerate(self.tasks)}

            def cancel() -> bool:
                return self._cancel_flag

            def on_overall(cur: int, total: int) -> None:
                self.overall_progress.emit(cur, total)

            # In parallel mode run_batch_parallel calls on_task_start when it
            # submits a task, not when a worker begins it, so every queued
            # task would be shown as running.  Keep rows waiting until the
            # result arrives.
            parallel = self.max_workers >= 2 and len(self.tasks) >= 2

            def on_start(t: BatchTask) -> None:
                if parallel:
                    return
                i = idx_map.get(id(t), -1)
                self.log_message.emit(
                    tr("開始 {current}/{total}: {name}").format(
                        current=i + 1,
                        total=len(self.tasks),
                        name=t.name,
                    )
                )
                self.task_started.emit(i, t)

            def on_done(r: BatchResult) -> None:
                i = idx_map.get(id(r.task), -1)
                # Keep processing details in the diagnostic log and use
                # localized guidance in the dialog.
                if r.status == "failed":
                    logger.error(
                        "Batch task failed (%s): %s", r.task.name, r.message
                    )
                else:
                    logger.info(
                        "Batch task %s (%s): %s", r.task.name, r.status, r.message
                    )
                self.log_message.emit(
                    tr(
                        "{name}: {status}（{elapsed:.1f}秒、{frames}枚）{message}"
                    ).format(
                        name=r.task.name,
                        status=_batch_status_label(r.status),
                        elapsed=r.elapsed_sec,
                        frames=r.n_frames_written,
                        message=batch_result_note(r, self.pipeline),
                    ).rstrip()
                )
                self.task_done.emit(i, r)

            def on_frame(t: BatchTask, cur: int, total: int) -> None:
                i = idx_map.get(id(t), -1)
                self.frame_progress.emit(i, cur, total)

            def on_phase(t: BatchTask, phase: str, cur: int, total: int) -> None:
                i = idx_map.get(id(t), -1)
                self.phase_progress.emit(i, phase, cur, total)

            if parallel:
                # Parallel mode: frame_progress cannot be communicated with each
                # subprocess, so only per-task overall_progress is available
                self.log_message.emit(
                    tr("{tasks}件を、最大{workers}件ずつ同時に処理します。").format(
                        tasks=len(self.tasks),
                        workers=self.max_workers,
                    )
                )
                results = run_batch_parallel(
                    self.pipeline, self.tasks,
                    max_workers=self.max_workers,
                    overwrite=self.overwrite,
                    fps=self.fps,
                    cancel=cancel,
                    on_overall_progress=on_overall,
                    on_task_start=on_start,
                    on_task_done=on_done,
                    log_path=self.log_path,
                )
            else:
                results = run_batch(
                    self.pipeline, self.tasks,
                    overwrite=self.overwrite,
                    fps=self.fps,
                    cancel=cancel,
                    on_overall_progress=on_overall,
                    on_task_start=on_start,
                    on_task_done=on_done,
                    on_frame_progress=on_frame,
                    on_phase_progress=on_phase,
                    log_path=self.log_path,
                )
            self.finished_batch.emit(results)
        except Exception as exc:
            logger.exception("BatchThread crashed")
            self.failed.emit(user_error_message(exc, context=ERROR_GENERAL))


# ============================================================
# Dialog
# ============================================================

class BatchDialog(QDialog):
    """Batch execution dialog.

    ``pipeline_provider`` returns the processing window's current pipeline.
    The window can replace that object while this non-modal dialog is open,
    so the dialog asks again in ``refresh_from_main_window``.
    """

    def __init__(
        self,
        pipeline: ProcessingPipeline,
        parent: Optional[QWidget] = None,
        *,
        pipeline_provider: Optional[Callable[[], ProcessingPipeline]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("画像処理の一括適用"))
        self.resize(900, 820)

        # Initially share the supplied pipeline.  Loading a preset replaces only
        # this dialog's reference; Run takes a separate copy for execution.
        # The dialog follows the window while both names refer to one object.
        self._pipeline_provider = pipeline_provider
        self._gui_pipeline = pipeline   # Keep the reference (for reverting)
        self.pipeline = pipeline        # What is actually used by batch
        # The copy handed to the running worker; None while idle.
        self._run_pipeline: Optional[ProcessingPipeline] = None
        self._current_preset_label = tr("メイン画面の現在の設定")
        self._tasks: List[BatchTask] = []
        self._thread: Optional[BatchThread] = None
        self._cancel_initiated: bool = False
        self._pipeline_summary_lines: List[str] = self._format_pipeline()

        self._build_ui()
        self._update_buttons(idle=True)

    # ----------------------------------------------------------
    # UI construction
    # ----------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)

        # Scroll settings separately from the task list, log, controls, and
        # progress bars to limit the dialog's minimum height.
        top_scroll = QScrollArea()
        top_scroll.setWidgetResizable(True)
        top_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        top_scroll.setFrameShape(QScrollArea.NoFrame)
        top_container = QWidget()
        top_layout = QVBoxLayout(top_container)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self._build_preset_box())
        top_layout.addWidget(self._build_input_box())
        top_layout.addWidget(self._build_filter_box())
        top_layout.addWidget(self._build_output_box())
        top_layout.addWidget(self._build_pipeline_summary())
        top_scroll.setWidget(top_container)
        # Reserve vertical space for the task list, controls, and progress bars.
        top_scroll.setMaximumHeight(340)
        outer.addWidget(top_scroll)
        # Enable/disable the related fields to match the initial display mode
        self._on_discovery_mode_changed()

        # Scan / Run / Cancel buttons
        btn_row = QHBoxLayout()
        self.btn_scan = QPushButton(tr("入力を検索"))
        self.btn_scan.clicked.connect(self._on_scan)
        self.btn_run = QPushButton(tr("実行"))
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel = QPushButton(tr("処理を中止"))
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_close = QPushButton(tr("閉じる"))
        self.btn_close.clicked.connect(self.close)
        for b in (self.btn_scan, self.btn_run, self.btn_cancel, self.btn_close):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        outer.addLayout(btn_row)

        # Results table + log
        splitter = QSplitter(Qt.Vertical)

        self.task_table = QTableWidget(0, 5, self)
        self.task_table.setHorizontalHeaderLabels(
            [
                tr("対象"),
                tr("状態"),
                tr("画像数"),
                tr("経過時間"),
                tr("出力先"),
            ]
        )
        self.task_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.task_table.verticalHeader().setVisible(False)
        splitter.addWidget(self.task_table)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        splitter.addWidget(self.log_view)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        outer.addWidget(splitter, stretch=1)

        # Progress bars
        self.overall_bar = QProgressBar()
        self.overall_bar.setFormat(tr("全体: %v/%m 件"))
        self.frame_bar = QProgressBar()
        self.frame_bar.setFormat(tr("画像: %v/%m"))
        outer.addWidget(self.overall_bar)
        outer.addWidget(self.frame_bar)

    def _build_preset_box(self) -> QGroupBox:
        """Choose batch settings without replacing the main window's pipeline."""
        box = QGroupBox(tr("使用する設定"))
        layout = QVBoxLayout(box)

        # Display the current Preset
        self._preset_label = QLabel(
            "<b>" + tr("現在:") + f"</b> {self._current_preset_label}"
        )
        self._preset_label.setStyleSheet(f"color: {theme.c('accent_pale')};")
        self._preset_label.setWordWrap(True)
        layout.addWidget(self._preset_label)

        # Button row
        btn_row = QHBoxLayout()

        # List the settings the user saved.
        self._builtin_combo = QComboBox()
        self._builtin_combo.addItem(tr("— 保存済みの設定を選択 —"), None)
        self._builtin_combo.setToolTip(
            tr("一覧から保存済みの画像処理設定を選んで読み込みます。")
        )
        for f in save_locations.image_preset_files(self._find_builtin_presets_dir()):
            self._builtin_combo.addItem(f.stem, str(f))
        self._builtin_combo.currentIndexChanged.connect(
            self._on_builtin_preset_selected
        )
        if self._builtin_combo.count() > 1:
            btn_row.addWidget(QLabel(tr("保存済みの設定:")))
            btn_row.addWidget(self._builtin_combo, stretch=1)

        # Load from a file
        btn_load = QPushButton(tr("ファイルから読込…"))
        btn_load.setToolTip(tr("保存済みの画像処理設定を読み込みます。"))
        btn_load.clicked.connect(self._on_load_preset_file)
        btn_row.addWidget(btn_load)
        self.btn_load_preset = btn_load

        # Sync with GUI
        btn_sync = QPushButton(tr("現在の設定に戻す"))
        btn_sync.setToolTip(tr("メイン画面で現在選ばれている画像処理へ戻します。"))
        btn_sync.clicked.connect(self._on_sync_with_gui)
        btn_row.addWidget(btn_sync)
        self.btn_sync_preset = btn_sync

        layout.addLayout(btn_row)
        return box

    @staticmethod
    def _find_builtin_presets_dir() -> Optional[Path]:
        """Find the ``presets\\preprocess`` folder that holds settings earlier versions saved (*.json); usually absent."""
        candidates = [
            PRESETS_DIR,
            Path.cwd() / "presets" / "preprocess",
        ]
        for c in candidates:
            if c.is_dir():
                return c
        return None

    def _on_builtin_preset_selected(self, idx: int) -> None:
        path_str = self._builtin_combo.itemData(idx)
        if not path_str:
            return  # placeholder
        try:
            path = Path(path_str)
            text = path.read_text(encoding="utf-8")
            new_pipeline = ProcessingPipeline.from_json(text)
        except Exception as exc:
            logger.exception("Failed to load saved batch preset")
            QMessageBox.critical(
                self,
                tr("設定の読込に失敗"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return
        self.pipeline = new_pipeline
        self._current_preset_label = tr("保存済みの設定: {name}").format(
            name=self._builtin_combo.currentText()
        )
        self._refresh_pipeline_view()
        self._append_log(
            tr("保存済みの設定を読み込みました: {name}").format(
                name=self._builtin_combo.currentText()
            )
        )

    def _on_load_preset_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("画像処理設定を開く"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json);;すべてのファイル (*)"),
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8")
            new_pipeline = ProcessingPipeline.from_json(text)
        except Exception as exc:
            logger.exception("Failed to load batch preset file")
            QMessageBox.critical(
                self,
                tr("設定の読込に失敗"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return
        self.pipeline = new_pipeline
        self._current_preset_label = tr("設定ファイル: {path}").format(path=path)
        # Reset the combo to the placeholder
        self._builtin_combo.blockSignals(True)
        self._builtin_combo.setCurrentIndex(0)
        self._builtin_combo.blockSignals(False)
        self._refresh_pipeline_view()
        self._append_log(
            tr("設定ファイルを読み込みました: {path}").format(path=path)
        )

    def _on_sync_with_gui(self) -> None:
        """Revert to the main GUI's pipeline."""
        self._gui_pipeline = self._current_gui_pipeline()
        self.pipeline = self._gui_pipeline
        self._current_preset_label = tr("メイン画面の現在の設定")
        self._builtin_combo.blockSignals(True)
        self._builtin_combo.setCurrentIndex(0)
        self._builtin_combo.blockSignals(False)
        self._refresh_pipeline_view()
        self._append_log(tr("メイン画面の現在の設定へ戻しました。"))

    def _current_gui_pipeline(self) -> ProcessingPipeline:
        """Return the processing window's pipeline as it is now."""
        if self._pipeline_provider is None:
            return self._gui_pipeline
        return self._pipeline_provider()

    def refresh_from_main_window(self) -> None:
        """Follow the processing window's pipeline and redraw the step list.

        The window replaces its pipeline object when it loads a preset and
        edits it in place otherwise.  Settings loaded in this dialog are kept
        until the user restores the window's settings.
        """
        follows_window = self.pipeline is self._gui_pipeline
        self._gui_pipeline = self._current_gui_pipeline()
        if follows_window:
            self.pipeline = self._gui_pipeline
        self._refresh_pipeline_view()

    def _refresh_pipeline_view(self) -> None:
        """Redraw the Preset display label and the pipeline summary."""
        self._preset_label.setText(
            "<b>" + tr("現在:") + f"</b> {self._current_preset_label}"
        )
        self._pipeline_summary_lines = self._format_pipeline()
        # Update the existing summary label
        if hasattr(self, "_pipeline_summary_label"):
            self._pipeline_summary_label.setText(
                "\n".join(self._pipeline_summary_lines)
            )

    def _build_input_box(self) -> QGroupBox:
        box = QGroupBox(tr("入力"))
        form = QFormLayout(box)

        # Discovery mode selection
        self.discovery_combo = QComboBox()
        self.discovery_combo.addItems([
            tr("親フォルダ直下"),
            tr("3階層フォルダ"),
        ])
        self.discovery_combo.setToolTip(
            tr(
                "親フォルダ直下: 直下にある各TIFFフォルダを個別に処理します。\n"
                "3階層フォルダ: 第1階層/第2階層/tif を探します（tif は固定名）。"
            )
        )
        self.discovery_combo.currentIndexChanged.connect(self._on_discovery_mode_changed)
        form.addRow(tr("入力レイアウト:"), self.discovery_combo)

        # Explanation text (dynamically switched based on the mode)
        self._mode_hint = QLabel()
        self._mode_hint.setWordWrap(True)
        self._mode_hint.setStyleSheet(f"color: {theme.c('accent_soft')}; font-size: 11px;")
        form.addRow("", self._mode_hint)

        row = QHBoxLayout()
        self.input_root_edit = QLineEdit()
        self.input_root_edit.setPlaceholderText(
            tr("入力系列を含む親フォルダ")
        )
        row.addWidget(self.input_root_edit, stretch=1)
        browse = QPushButton("…")
        browse.setMaximumWidth(32)
        browse.setToolTip(tr("入力ルートを選択"))
        browse.setAccessibleName(tr("入力ルートを選択"))
        # Use compact padding for this narrow browse button.
        browse.setObjectName("IconButton")
        browse.clicked.connect(self._browse_input_root)
        row.addWidget(browse)
        form.addRow(tr("入力ルート:"), row)

        # Recursive-scan option for Simple mode
        self.recursive_box = QCheckBox(tr("下位フォルダもすべて検索"))
        self.recursive_box.setChecked(False)
        self.recursive_box.setToolTip(
            tr(
                "有効: 下位にあるTIFFフォルダも検索します。\n"
                "無効: 直下のフォルダだけを検索します。"
            )
        )
        form.addRow("", self.recursive_box)

        return box

    def _build_filter_box(self) -> QGroupBox:
        box = QGroupBox(tr("フォルダ絞り込み（任意）"))
        self._filter_form = QFormLayout(box)

        # For the direct-subfolder mode: partial folder-name match
        self.name_filter_edit = QLineEdit()
        self.name_filter_edit.setPlaceholderText(
            tr("例: _tif（空欄ならすべて）")
        )
        self.name_filter_edit.setToolTip(
            tr(
                "フォルダ名にこの文字列を含む対象だけ処理します。\n"
                "空欄なら、見つかったすべてのTIFFフォルダを処理します。"
            )
        )
        self._filter_row_name = self._filter_form.addRow(
            tr("フォルダ名に含む:"), self.name_filter_edit
        )

        # For the 3-level folder layout
        self.group_edit = QLineEdit()
        self.group_edit.setPlaceholderText(
            tr("例: caseA, caseB（空欄ならすべて）")
        )
        self.group_edit.setToolTip(
            tr(
                "3階層フォルダの第1階層名を、カンマ区切りで指定します。\n"
                "親フォルダ直下を選んだ場合は使用しません。"
            )
        )
        self._filter_form.addRow(tr("第1階層フォルダ (カンマ区切り):"), self.group_edit)

        self.series_filter_edit = QLineEdit()
        self.series_filter_edit.setPlaceholderText(tr("例: run_（空欄ならすべて）"))
        self.series_filter_edit.setToolTip(
            tr(
                "3階層フォルダの第2階層名に含まれる文字列で絞り込みます。\n"
                "親フォルダ直下を選んだ場合は使用しません。"
            )
        )
        self._filter_form.addRow(tr("第2階層フォルダ名に含む:"), self.series_filter_edit)

        return box

    def _set_filter_row_visible(self, widget, visible: bool) -> None:
        """Show/hide a specific widget on the QFormLayout and its label."""
        widget.setVisible(visible)
        label = self._filter_form.labelForField(widget)
        if label is not None:
            label.setVisible(visible)

    def _build_output_box(self) -> QGroupBox:
        box = QGroupBox(tr("出力先と形式"))
        layout = QVBoxLayout(box)

        # TIFF (multi-page)
        tiff_row = QHBoxLayout()
        self.write_tiff_box = QCheckBox(tr("TIFF（単一ファイル）"))
        self.write_tiff_box.setChecked(False)
        self.write_tiff_box.setToolTip(
            tr(
                "全画像を1つのファイルにまとめて保存します。\n"
                "画像ごとに確認・再処理したい場合は、連番ファイルを選んでください。"
            )
        )
        tiff_row.addWidget(self.write_tiff_box)
        tiff_row.addSpacing(20)
        tiff_row.addWidget(QLabel(tr("外部TIFF出力先:")))
        self.tiff_dir_edit = QLineEdit()
        self.tiff_dir_edit.setPlaceholderText(
            tr("3階層では空欄可（各画像系列フォルダへ保存）")
        )
        tiff_row.addWidget(self.tiff_dir_edit, stretch=1)
        b = QPushButton("…")
        b.setMaximumWidth(32)
        b.setToolTip(tr("TIFF 出力ディレクトリを選択"))
        b.setAccessibleName(tr("TIFF 出力ディレクトリを選択"))
        # Use compact padding for this narrow browse button.
        b.setObjectName("IconButton")
        b.clicked.connect(self._browse_tiff_dir)
        tiff_row.addWidget(b)
        layout.addLayout(tiff_row)

        # TIFF Folder (numbered files) -- default for large DIC datasets
        tfolder_row = QHBoxLayout()
        self.write_tfolder_box = QCheckBox(
            tr("TIFF（連番ファイル・画像相関解析向け）")
        )
        self.write_tfolder_box.setChecked(True)
        self.write_tfolder_box.setToolTip(
            tr(
                "1画像につき1つのTIFFファイルを保存します。\n"
                "［親フォルダ直下］で利用でき、出力先は上の欄と共通です。"
            )
        )
        tfolder_row.addWidget(self.write_tfolder_box)
        tfolder_row.addStretch(1)
        layout.addLayout(tfolder_row)

        # AVI
        avi_row = QHBoxLayout()
        self.write_avi_box = QCheckBox(tr("8-bit AVI（確認用）"))
        self.write_avi_box.setChecked(False)
        self.write_avi_box.setToolTip(
            tr("見た目を確認するための動画です。解析入力には使いません。")
        )
        avi_row.addWidget(self.write_avi_box)
        avi_row.addStretch(1)
        layout.addLayout(avi_row)

        # Other
        opt_row = QHBoxLayout()
        self.overwrite_box = QCheckBox(tr("既存出力を上書き"))
        self.overwrite_box.setChecked(False)
        opt_row.addWidget(self.overwrite_box)
        opt_row.addSpacing(30)
        opt_row.addWidget(QLabel(tr("確認用動画の再生速度 [枚/秒]:")))
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 100000.0)
        self.fps_spin.setValue(30.0)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setToolTip(tr(
            "出力する確認用動画の再生速度です。元画像の撮影速度は自動取得しません。"
        ))
        opt_row.addWidget(self.fps_spin)
        opt_row.addSpacing(30)
        opt_row.addWidget(QLabel(tr("ログ:")))
        self.log_dir_edit = QLineEdit()
        self.log_dir_edit.setPlaceholderText(tr("空欄なら出力しない"))
        self.log_dir_edit.setToolTip(tr("既存のログファイルには追記します。"))
        opt_row.addWidget(self.log_dir_edit, stretch=1)
        b = QPushButton("…")
        b.setMaximumWidth(32)
        b.setToolTip(tr("ログファイル"))
        b.setAccessibleName(tr("ログファイル"))
        # Use compact padding for this narrow browse button.
        b.setObjectName("IconButton")
        b.clicked.connect(self._browse_log_path)
        opt_row.addWidget(b)
        layout.addLayout(opt_row)

        # Number of parallel jobs (for high-RAM machines)
        par_row = QHBoxLayout()
        par_row.addWidget(QLabel(tr("同時処理数:")))
        self.workers_spin = QSpinBox()
        # Estimate concurrency from CPU cores and RAM.  If hardware detection
        # fails, use half the logical CPU count, bounded to 1–8 jobs.
        try:
            from src.preprocess.hardware import HardwareProfile
            _hw = HardwareProfile.detect()
            max_w = max(1, _hw.batch_job_workers())
            tip_machine = tr(
                "PCの構成から見積もった、選べる同時処理数の上限は{max_w}です。\n"
            ).format(
                max_w=max_w
            )
        except Exception:
            cpu_n = os.cpu_count() or 4
            max_w = max(1, min(8, cpu_n // 2))
            tip_machine = tr(
                "PCの構成から見積もった、選べる同時処理数の上限は{max_w}です。\n"
            ).format(
                max_w=max_w
            )
        self.workers_spin.setRange(1, max_w)
        self.workers_spin.setValue(1)
        self.workers_spin.setToolTip(
            tr(
                "複数の画像系列を別々のプロセスで同時に処理します。\n"
            )
            + tip_machine
            + tr(
                "同時処理数を増やすと使用メモリが増えます。速くなるとは限りません。\n"
                "1では順番に処理し、2以上では系列が完了するたびに進捗を更新します。"
            )
        )
        par_row.addWidget(self.workers_spin)
        par_row.addStretch()
        layout.addLayout(par_row)

        # Optional 1-based output frame range (temporal steps still read raw neighbors)
        range_row = QHBoxLayout()
        range_row.addWidget(QLabel(tr("書出し範囲 (1始まり):")))
        self.frame_start_spin = QSpinBox()
        self.frame_start_spin.setRange(1, 10_000_000)
        self.frame_start_spin.setValue(1)
        self.frame_start_spin.setToolTip(tr(
            "書き出す先頭のフレーム番号です（1始まり）。\n"
            "時間方向の処理は、範囲の外の前後のフレームも使います。"
        ))
        range_row.addWidget(self.frame_start_spin)
        range_row.addWidget(QLabel("〜"))
        self.frame_end_spin = QSpinBox()
        self.frame_end_spin.setRange(0, 10_000_000)
        self.frame_end_spin.setValue(0)
        self.frame_end_spin.setSpecialValueText(tr("末尾"))
        self.frame_end_spin.setToolTip(tr(
            "書き出す終了フレーム番号（1始まり）。0 は末尾まで書き出します。"
        ))
        range_row.addWidget(self.frame_end_spin)
        range_row.addStretch()
        layout.addLayout(range_row)

        return box

    def _build_pipeline_summary(self) -> QGroupBox:
        box = QGroupBox(tr("適用する画像処理"))
        layout = QVBoxLayout(box)
        self._pipeline_summary_label = QLabel("\n".join(self._pipeline_summary_lines))
        self._pipeline_summary_label.setStyleSheet(
            f"color: {theme.c('text_label')};"
        )
        self._pipeline_summary_label.setWordWrap(True)
        layout.addWidget(self._pipeline_summary_label)
        return box

    def _format_pipeline(self) -> List[str]:
        # Match the step titles used by StepEditor in step_panel.py.
        names = {
            "i0_correction": tr("I0 補正"),
            "optical_density": tr("光学濃度（OD）"),
            "log_transform": tr("対数変換"),
            "outlier_removal": tr("外れ値除去"),
            "temporal_spike_removal": tr("時間方向外れ値除去"),
            "temporal_average": tr("時間方向平均"),
            "spatial_self_background": tr("ガウシアンブラー減算"),
            "gaussian_blur": tr("ガウシアンブラー"),
            "bc_adjust": tr("表示輝度範囲の測定"),
            "fixed_pattern_removal": tr("固定パターン除去"),
            "clahe": tr("局所コントラスト調整"),
            "fixed_uint16_encoding": tr("固定スケール16 bit OD保存"),
        }
        # While a batch runs, list the copy that the worker is applying.
        shown = self.pipeline if self._run_pipeline is None else self._run_pipeline
        lines = []
        for step in shown.steps:
            name = names.get(step.name, tr("その他の画像処理"))
            if step.enabled and getattr(step, "save_uint16", False) is True:
                # Which pixel type the TIFF outputs get is shown here only.
                lines.append("✓ " + tr("I0 補正（16 bit整数で保存）"))
            elif step.enabled:
                lines.append(f"✓ {name}")
            else:
                lines.append(tr("— {name}（無効）").format(name=name))
        if not lines:
            lines.append(tr("画像処理は設定されていません。"))
        return lines

    # ----------------------------------------------------------
    # Browse buttons
    # ----------------------------------------------------------

    def _browse_input_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, tr("入力ルートを選択"))
        if d:
            self.input_root_edit.setText(d)

    def _browse_tiff_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, tr("TIFF 出力ディレクトリを選択"),
            save_locations.start_path("processed_images"),
        )
        if d:
            save_locations.remember("processed_images", d)
            self.tiff_dir_edit.setText(d)

    def _browse_log_path(self) -> None:
        p, _ = QFileDialog.getSaveFileName(
            self, tr("ログファイル"), save_locations.start_path("reports"), tr("ログファイル (*.log)"),
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if p:
            save_locations.remember("reports", p)
            self.log_dir_edit.setText(p)

    # ----------------------------------------------------------
    # Scan
    # ----------------------------------------------------------

    def _on_discovery_mode_changed(self) -> None:
        """Show the input filters and guidance for the selected folder layout."""
        is_simple = self.discovery_combo.currentIndex() == 0
        # Simple mode: show only name_filter + recursive
        self._set_filter_row_visible(self.name_filter_edit, is_simple)
        self.recursive_box.setVisible(is_simple)
        # Three-level folder mode: show group and series filters.
        self._set_filter_row_visible(self.group_edit, not is_simple)
        self._set_filter_row_visible(self.series_filter_edit, not is_simple)
        # Update the explanation text
        if is_simple:
            self._mode_hint.setText(
                tr("各TIFFフォルダを、同じ画像処理設定で処理します。")
            )
        else:
            self._mode_hint.setText(
                tr(
                    "第1階層/第2階層/tif から探します（末尾のフォルダ名は tif）。"
                )
            )

    def _scan_tasks_silently(
        self, *, complain: bool = True
    ) -> Optional[List[BatchTask]]:
        """Discover tasks without updating the table; return None on failure.

        Show error dialogs only when ``complain`` is True.
        """
        root = self.input_root_edit.text().strip()
        if not root:
            if complain:
                QMessageBox.warning(
                    self, tr("入力を検索"), tr("入力ルートを指定してください。")
                )
            return None
        root_path = Path(root)
        if not root_path.is_dir():
            if complain:
                QMessageBox.warning(
                    self,
                    tr("入力を検索"),
                    tr("フォルダが見つかりません: {root}").format(root=root),
                )
            return None

        out_tiff = self.tiff_dir_edit.text().strip() or None
        out_tiff_path = Path(out_tiff) if out_tiff else None

        include_tiff = self.write_tiff_box.isChecked()
        include_tfolder = self.write_tfolder_box.isChecked()
        include_avi = self.write_avi_box.isChecked()
        if not (include_tiff or include_tfolder or include_avi):
            if complain:
                QMessageBox.warning(
                    self,
                    tr("入力を検索"),
                    tr("出力形式を少なくとも1つ選択してください。"),
                )
            return None

        is_simple = self.discovery_combo.currentIndex() == 0
        f_start = int(self.frame_start_spin.value())
        f_end = int(self.frame_end_spin.value())
        if f_end > 0 and f_end < f_start:
            if complain:
                QMessageBox.warning(
                    self,
                    tr("入力を検索"),
                    tr("書出し終了フレームは開始フレーム以上にしてください（0 は末尾）。"),
                )
            return None
        try:
            discovered: List[BatchTask]
            if is_simple:
                if out_tiff_path is None:
                    if complain:
                        QMessageBox.warning(
                            self,
                            tr("入力を検索"),
                            tr(
                                "このフォルダ構成では「外部TIFF出力先」を指定してください。"
                            ),
                        )
                    return None
                discovered = discover_subfolders_with_tifs(
                    root_path,
                    out_tiff_path,
                    name_filter=self.name_filter_edit.text().strip(),
                    recursive=self.recursive_box.isChecked(),
                    include_tiff=include_tiff,
                    include_avi=include_avi,
                    include_tiff_folder=include_tfolder,
                )
            else:
                # Three-level discovery supports single-TIFF and AVI outputs.
                if include_tfolder:
                    if complain:
                        QMessageBox.warning(
                            self,
                            tr("入力を検索"),
                            tr(
                                "3階層フォルダでは、連番TIFFフォルダへ出力できません。\n"
                                "連番ファイルのチェックを外すか、親フォルダ直下へ切り替えてください。"
                            ),
                        )
                    return None
                groups_text = self.group_edit.text().strip()
                groups = (
                    [name.strip() for name in groups_text.split(",") if name.strip()]
                    if groups_text else []
                )
                series_filter = self.series_filter_edit.text().strip()
                discovered = discover_three_level_tasks(
                    root_path,
                    group_dirs=groups,
                    series_filter=series_filter,
                    output_tiff_dir=out_tiff_path,
                    include_tiff=include_tiff,
                    include_avi=include_avi,
                )
            for t in discovered:
                t.frame_start_1based = f_start
                t.frame_end_1based = f_end
            return discovered
        except BatchOutputOverlapError:
            if complain:
                QMessageBox.warning(self, tr("入力の検索に失敗"), tr(
                    "複数の系列の出力先が重なっています。\n系列名を変えるか、系列ごとに保存先を分けてください。"))
            return None
        except Exception as exc:
            logger.exception("Failed to scan batch input tasks")
            if complain:
                QMessageBox.critical(
                    self,
                    tr("入力の検索に失敗"),
                    user_error_message(exc, context=ERROR_OPEN_DATA),
                )
            return None

    @staticmethod
    def _tasks_signature(tasks: List[BatchTask]) -> tuple:
        return tuple(
            (
                t.name,
                t.input_path,
                t.output_tiff,
                t.output_avi,
                t.output_tiff_folder,
                t.frame_start_1based,
                t.frame_end_1based,
            )
            for t in tasks
        )

    def _on_scan(self) -> None:
        tasks = self._scan_tasks_silently(complain=True)
        if tasks is None:
            return
        self._tasks = tasks
        self._populate_task_table(tasks)
        self._append_log(
            tr("処理対象を{count}件見つけました。").format(count=len(tasks))
        )
        self._update_buttons(idle=True)

    def _populate_task_table(self, tasks: List[BatchTask]) -> None:
        self.task_table.setRowCount(len(tasks))
        for i, t in enumerate(tasks):
            self.task_table.setItem(i, 0, QTableWidgetItem(t.name))
            self.task_table.setItem(i, 1, QTableWidgetItem(tr("待機")))
            self.task_table.setItem(i, 2, QTableWidgetItem("0"))
            self.task_table.setItem(i, 3, QTableWidgetItem(""))
            outs = []
            if t.output_tiff:
                outs.append(t.output_tiff.name)
            if t.output_tiff_folder:
                outs.append(t.output_tiff_folder.name + "/")
            if t.output_avi:
                outs.append(t.output_avi.name)
            self.task_table.setItem(i, 4, QTableWidgetItem(" + ".join(outs)))
        self.overall_bar.setRange(0, max(1, len(tasks)))
        self.overall_bar.setValue(0)
        self.frame_bar.setRange(0, 1)
        self.frame_bar.setValue(0)

    # ----------------------------------------------------------
    # Run / Cancel
    # ----------------------------------------------------------

    def _on_run(self) -> None:
        if not (
            self.write_tiff_box.isChecked()
            or self.write_tfolder_box.isChecked()
            or self.write_avi_box.isChecked()
        ):
            QMessageBox.warning(
                self,
                tr("一括処理を実行"),
                tr("出力形式を少なくとも1つ選択してください。"),
            )
            return

        # Take the window's settings as they are now, and list them.
        self.refresh_from_main_window()

        # Copy settings so edits in the non-modal image-processing window do
        # not change the pipeline while the worker is reading it.
        try:
            pipeline = ProcessingPipeline.from_json(self.pipeline.to_json())
        except Exception as exc:
            logger.exception("Batch pipeline snapshot failed")
            QMessageBox.critical(
                self,
                tr("一括処理に失敗"),
                user_error_message(exc, context=ERROR_GENERAL),
            )
            return

        # Require an enabled step before scanning inputs for processing.
        if not pipeline_has_enabled_step(pipeline):
            QMessageBox.warning(
                self,
                tr("一括処理を実行"),
                tr(
                    "有効な画像処理がありません。\n"
                    "画像処理画面で処理を追加・有効化するか、保存済みの設定を読み込んでください。"
                ),
            )
            return

        # Review AVI needs the intensity range measured by an enabled
        # Display range step for conversion to 8-bit pixels.
        if (
            self.write_avi_box.isChecked()
            and not pipeline_supports_review_avi(pipeline)
        ):
            QMessageBox.warning(
                self,
                tr("一括処理を実行"),
                tr(
                    "確認用AVIの書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
                    "この処理を追加・有効化するか、［8-bit AVI（確認用）］のチェックを外してください。"
                ),
            )
            return

        # ［16 bit整数で保存］: the settings and the background apply to every
        # series, so they stop the run here. Each series still checks its own
        # images, which only that series can fail.
        if self.write_tiff_box.isChecked() or self.write_tfolder_box.isChecked():
            try:
                check_static_conditions(pipeline)
                resolve_fixed_uint16_plan(pipeline, require_codec=True)
            except Exception as exc:
                logger.info("Batch refused for 16-bit integer output: %s", exc)
                QMessageBox.warning(
                    self,
                    tr("一括処理を実行"),
                    user_error_message(exc, context=ERROR_LOAD_SETTINGS),
                )
                return

        try:
            for step in pipeline.steps:
                if isinstance(step, OpticalDensityStep) and step.enabled:
                    step.background_snapshot(force_reload=True)
        except Exception as exc:
            logger.info("Batch refused for Optical density background: %s", exc)
            QMessageBox.warning(
                self,
                tr("一括処理を実行"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return

        # Rescan before Run to apply the current filters and output settings.
        rescanned = self._scan_tasks_silently(complain=True)
        if rescanned is None:
            return
        if not rescanned:
            QMessageBox.warning(
                self,
                tr("一括処理を実行"),
                tr("条件に合う処理対象が見つかりません。"),
            )
            return

        if not self._tasks:
            self._append_log(tr("処理対象を{count}件見つけました。").format(count=len(rescanned)))
        elif (
            self._tasks_signature(rescanned) != self._tasks_signature(self._tasks)
        ):
            self._append_log(
                tr(
                    "設定変更を反映し、処理対象を再検索しました: {old}件 → {new}件"
                ).format(old=len(self._tasks), new=len(rescanned))
            )
        self._tasks = rescanned
        self._populate_task_table(rescanned)

        log_path = self.log_dir_edit.text().strip() or None

        thread = BatchThread(
            pipeline,
            self._tasks,
            overwrite=self.overwrite_box.isChecked(),
            fps=float(self.fps_spin.value()),
            log_path=Path(log_path) if log_path else None,
            max_workers=int(self.workers_spin.value()),
        )
        thread.overall_progress.connect(self._on_overall_progress)
        thread.task_started.connect(self._on_task_started)
        thread.task_done.connect(self._on_task_done)
        thread.frame_progress.connect(self._on_frame_progress)
        thread.phase_progress.connect(self._on_phase_progress)
        thread.log_message.connect(self._append_log)
        thread.finished_batch.connect(self._on_batch_finished)
        thread.failed.connect(self._on_batch_failed)
        thread.finished.connect(self._on_thread_finished)

        self._thread = thread
        self._cancel_initiated = False
        # List exactly the copy that this run applies until the worker finishes.
        self._run_pipeline = pipeline
        self._refresh_pipeline_view()
        # Parallel mode cannot get per-frame progress, so frame_bar is set to
        # indeterminate (marquee) to visualize "in progress". It switches back to
        # normal mode once the first task completes (implemented in _on_task_done).
        max_workers = int(self.workers_spin.value())
        n_tasks = len(self._tasks)
        self._is_parallel = (max_workers >= 2 and n_tasks >= 2)
        if self._is_parallel:
            self.frame_bar.setRange(0, 0)   # Start marquee
            self.frame_bar.setFormat(
                tr("最大{workers}件を同時処理中…").format(
                    workers=max_workers
                )
            )
            self.overall_bar.setFormat(
                tr("全体: %v/%m 件（同時処理中）")
            )
        else:
            self.frame_bar.setRange(0, 1)
            self.frame_bar.setValue(0)
            self.frame_bar.setFormat(tr("画像: %v/%m"))
            self.overall_bar.setFormat(tr("全体: %v/%m 件"))
        self._update_buttons(idle=False)
        self._append_log(
            tr("一括処理を開始します: {tasks}件（同時処理数 {workers}）").format(
                tasks=n_tasks,
                workers=max_workers if self._is_parallel else 1,
            )
        )
        thread.start()

    def _on_cancel(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.cancel()
            self._cancel_initiated = True
            self._append_log(
                tr("中止を受け付けました。実行中の系列が終わるまで待ちます。")
                if self._is_parallel else tr("中止を受け付けました。現在の画像処理の区切りまで待ちます。")
            )

    # ----------------------------------------------------------
    # Slots
    # ----------------------------------------------------------

    def _on_overall_progress(self, cur: int, total: int) -> None:
        self.overall_bar.setRange(0, max(1, total))
        self.overall_bar.setValue(cur)
        # In parallel mode, also reflect the "number of tasks completed" in frame_bar
        # (the marquee has already been stopped by _on_task_done).
        if getattr(self, "_is_parallel", False) and self.frame_bar.maximum() > 0:
            self.frame_bar.setRange(0, max(1, total))
            self.frame_bar.setValue(cur)
            self.frame_bar.setFormat(
                tr("同時処理: {done}/{total}件完了").format(
                    done=cur,
                    total=total,
                )
            )

    def _on_task_started(self, idx: int, task: BatchTask) -> None:
        if 0 <= idx < self.task_table.rowCount():
            item = self.task_table.item(idx, 1)
            if item is not None:
                item.setText(tr("実行中"))
        # Keep parallel progress unchanged.  For serial tasks, show an
        # indeterminate bar until sampling or frame counts are available.
        if not getattr(self, "_is_parallel", False):
            self.frame_bar.setRange(0, 0)
            self.frame_bar.setValue(0)
            self.frame_bar.setFormat(tr("測定中…"))

    def _on_task_done(self, idx: int, result: BatchResult) -> None:
        if 0 <= idx < self.task_table.rowCount():
            self.task_table.setItem(
                idx, 1, QTableWidgetItem(_batch_status_label(result.status))
            )
            self.task_table.setItem(idx, 2, QTableWidgetItem(str(result.n_frames_written)))
            self.task_table.setItem(
                idx, 3, QTableWidgetItem(f"{result.elapsed_sec:.1f} s")
            )
        if not getattr(self, "_is_parallel", False):
            self.frame_bar.setRange(0, 1)
            self.frame_bar.setValue(1)
            self.frame_bar.setFormat(_batch_status_label(result.status))
        # In parallel mode, once one task completes, switch frame_bar over to a
        # "N completed / total" display (graduating from the marquee).
        if getattr(self, "_is_parallel", False):
            # Read the completed count off overall_bar
            n_done = self.overall_bar.value()
            n_total = self.overall_bar.maximum()
            self.frame_bar.setRange(0, max(1, n_total))
            self.frame_bar.setValue(n_done)
            self.frame_bar.setFormat(
                tr("同時処理: {done}/{total}件完了").format(
                    done=n_done,
                    total=n_total,
                )
            )

    def _on_frame_progress(self, _idx: int, cur: int, total: int) -> None:
        # Serial mode only. In parallel mode this signal never arrives. Reset
        # the format explicitly: _on_phase_progress may have left a
        # "measuring" label on the bar, and this is the real per-frame count.
        self.frame_bar.setRange(0, max(1, total))
        self.frame_bar.setValue(cur)
        self.frame_bar.setFormat(tr("画像: %v/%m"))

    def _on_phase_progress(self, _idx: int, phase: str, cur: int, total: int) -> None:
        # Serial tasks report fixed-pattern and CLAHE range sampling counts.
        # Parallel workers do not send this progress signal.
        if getattr(self, "_is_parallel", False):
            return
        label = {
            "fixed_pattern": tr("固定パターン除去の準備"),
            "clahe_range": tr("局所コントラスト調整の輝度範囲を測定"),
        }.get(phase, tr("前処理の測定"))
        self.frame_bar.setRange(0, max(1, total))
        self.frame_bar.setValue(cur)
        self.frame_bar.setFormat(tr("{label}: %v/%m").format(label=label))

    def _append_log(self, msg: str) -> None:
        self.log_view.append(msg)

    def _on_batch_finished(self, results: list) -> None:
        self.frame_bar.setRange(0, 1)
        self.frame_bar.setValue(1)
        self.frame_bar.setFormat(tr("完了"))
        n_ok = sum(1 for r in results if r.status == "ok")
        n_skip = sum(1 for r in results if r.status == "skipped")
        n_fail = sum(1 for r in results if r.status == "failed")
        result_by_name = {r.task.name: r for r in results}
        missing = 0
        for idx, task in enumerate(self._tasks):
            result = result_by_name.get(task.name)
            if result is not None:
                self._on_task_done(idx, result)
            else:
                missing += 1
                self.task_table.setItem(idx, 1, QTableWidgetItem(tr("中止")))
        n_cancel = sum(1 for r in results if r.status == "cancelled") + missing
        self._append_log(
            tr(
                "完了: 成功 {ok}件、スキップ {skipped}件、失敗 {failed}件、中止 {cancelled}件"
            ).format(
                ok=n_ok,
                skipped=n_skip,
                failed=n_fail,
                cancelled=n_cancel,
            )
        )
        n_unrecoverable = sum(
            1 for r in results
            if r.status == "ok" and r.value_scale is not None
            and _batch_unrecoverable_pixels(r) > 0
        )
        if n_unrecoverable:
            self._append_log(
                tr("元の値に戻せない画素があった系列: {k} 件").format(k=n_unrecoverable)
            )

    def _on_batch_failed(self, msg: str) -> None:
        self._append_log(tr("一括処理に失敗しました: {message}").format(message=msg))
        QMessageBox.critical(self, tr("一括処理に失敗"), msg)

    # ----------------------------------------------------------

    def _update_buttons(self, *, idle: bool) -> None:
        self.btn_scan.setEnabled(idle)
        self.btn_run.setEnabled(idle)
        self.btn_cancel.setEnabled(not idle)
        self.btn_close.setEnabled(idle)
        # The settings source cannot change while a batch is applying a copy.
        for control in (
            self._builtin_combo,
            self.btn_load_preset,
            self.btn_sync_preset,
        ):
            control.setEnabled(idle)

    def _on_thread_finished(self) -> None:
        """Unlock the dialog and list the steps that a new run would apply."""
        self._run_pipeline = None
        self._update_buttons(idle=True)
        self.refresh_from_main_window()

    def is_running(self) -> bool:
        """Whether a batch worker is still processing."""
        return self._thread is not None and self._thread.isRunning()

    def reject(self) -> None:  # type: ignore[override]
        """Send Esc through ``closeEvent`` while a batch is running.

        QDialog handles Esc by calling ``reject()``, which hides the dialog
        without a close event and would leave the worker running unseen.
        """
        if self.is_running():
            self.close()
            return
        super().reject()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        # If no thread is running, close normally
        if not self.is_running():
            super().closeEvent(event)
            return

        # Confirm if a cancel request has not been made yet
        if not self._cancel_initiated:
            ret = QMessageBox.question(
                self, tr("一括処理を実行中"),
                tr("一括処理を中断して閉じますか？"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ret != QMessageBox.Yes:
                event.ignore()
                return
            self._thread.cancel()
            self._cancel_initiated = True
            self._append_log(
                tr("中止を受け付けました。処理の停止を待っています。")
            )

        # Keep the dialog alive until the worker finishes, including on timeout.
        if self._thread.wait(3000):
            super().closeEvent(event)
            return

        QMessageBox.information(
            self, tr("中断中"),
            tr("中断処理中です。処理が停止してから、もう一度閉じてください。"),
        )
        event.ignore()
        return
