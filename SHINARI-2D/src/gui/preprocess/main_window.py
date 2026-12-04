"""Image-preprocessing window with pipeline controls, previews and export.

BC denotes brightness/contrast display-range measurement; FP denotes fixed
pattern removal. CLAHE is contrast-limited adaptive histogram equalization.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QSplitter,
    QStatusBar,
    QToolBar,
    QToolButton,
)

from src.preprocess.exporters import AviStackWriter, TiffFolderWriter, TiffStackWriter
from src.preprocess.integer_output import (
    check_input_format,
    check_static_conditions,
    integer_input_frames,
    integer_output_record,
    integer_output_requested,
    plan_for_stack,
)
from src.preprocess.output_transaction import (
    OutputTransactionGroup,
    is_windows_path_length_failure,
)
from src.preprocess.pipeline import ProcessingPipeline, resolve_frame_indices
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    OpticalDensityStep,
    SpatialSelfBackgroundStep,
    TemporalAverageStep,
    TemporalSpikeRemovalStep,
    apply_bc_to_uint8,
    ensure_float32,
)
from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
from src.gui import save_locations
from src.gui.preprocess.batch_dialog import (
    BatchDialog,
    output_path_too_long_message,
)
from src.gui.preprocess.histogram_widget import HistogramWidget
from src.gui.user_errors import (
    EXPORT as ERROR_EXPORT,
    LOAD_SETTINGS as ERROR_LOAD_SETTINGS,
    OPEN_DATA as ERROR_OPEN_DATA,
    PREVIEW as ERROR_PREVIEW,
    SAVE_FILE as ERROR_SAVE_FILE,
    frame_range_message,
    user_error_message,
)
from src.core.imaging import is_preprocessed_od_folder
from src.core.path_safety import first_path_conflict
from src.core.io_handler import atomic_write_text
from src.gui.widgets import BusyOverlay
from src.i18n import tr
from src.gui.preprocess.pipeline_panel import PipelinePanel
from src.gui.preprocess.preview_pane import PreviewPane
from src.gui.preprocess.step_panel import BCAdjustEditor, FixedPatternRemovalEditor

logger = logging.getLogger(__name__)


# ============================================================
# uint8 conversion helpers for display
# ============================================================

def _auto_stretch_uint8(arr: np.ndarray) -> np.ndarray:
    """Map finite frame extrema to 0–255 for display.

    Return zeros if no finite values remain, or mid-gray for a uniform frame.
    """
    a = np.asarray(arr)
    flat = a[np.isfinite(a)] if np.issubdtype(a.dtype, np.floating) else a.ravel()
    if flat.size == 0:
        return np.zeros_like(a, dtype=np.uint8)
    lo = float(np.min(flat))
    hi = float(np.max(flat))
    if hi <= lo:
        # Display a uniform image as mid-gray
        return np.full(a.shape, 128, dtype=np.uint8)
    norm = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def _bc_or_auto_uint8(
    arr: np.ndarray, bc_min: Optional[float], bc_max: Optional[float]
) -> np.ndarray:
    """Use an increasing display range when both limits exist; otherwise auto-stretch."""
    if bc_min is not None and bc_max is not None and bc_max > bc_min:
        return apply_bc_to_uint8(arr, bc_min, bc_max)
    return _auto_stretch_uint8(arr)


# ============================================================
# Export thread
# ============================================================

class _PreprocessExportValidationError(RuntimeError):
    """Export precondition failure; its message is shown to the user as is."""


def integer_output_done_lines(record: Dict[str, Any]) -> list[str]:
    """Completion lines for a 16-bit integer TIFF export.

    ``record`` holds ``integer_output_record`` fields and ``background_name``.
    The second line appears only when some pixels cannot be restored, and
    leaves out a kind whose count is 0.
    """
    lines = [
        tr("保存形式: 16 bit整数（保存値 ÷ {scale} ＝ 背景との比。背景: {bg_name}）").format(
            scale=int(record["value_scale"]),
            bg_name=str(record.get("background_name", "")),
        )
    ]
    background = int(record.get("background_invalid_pixels", 0))
    clipped = int(record.get("clipped_pixels", 0))
    frames = int(record.get("clipped_frames", 0))
    if background and clipped:
        lines.append(tr(
            "元の値に戻せない画素: 背景が 0 以下か有限の数でない {b} 個／枚、"
            "上限 65535 に収めた {n} 個（{frames} 枚）"
        ).format(b=background, n=clipped, frames=frames))
    elif background:
        lines.append(tr(
            "元の値に戻せない画素: 背景が 0 以下か有限の数でない {b} 個／枚"
        ).format(b=background))
    elif clipped:
        lines.append(tr(
            "元の値に戻せない画素: 上限 65535 に収めた {n} 個（{frames} 枚）"
        ).format(n=clipped, frames=frames))
    return lines


def _validate_tiff_output_folder(folder: Path) -> None:
    """Allow absent/empty folders or regular processed TIFF sequences and manifest."""

    if not folder.exists():
        return
    if folder.is_symlink() or not folder.is_dir() or any(
        child.is_symlink()
        or not child.is_file()
        or (
            re.fullmatch(r"(?:Img[0-9]{6,}|frame_[0-9]{4,})\.tiff?", child.name) is None
            and child.name != ".shinari_preprocess_manifest.json"
        )
        for child in folder.iterdir()
    ):
        raise _PreprocessExportValidationError(tr(
            "出力先フォルダを連番TIFFの保存先として使用できません。\n"
            "空のフォルダを選んでください。"
        ))


class ExportThread(QThread):
    """Stream processed frames to staged TIFF/AVI outputs.

    Each result is passed to its writer. Source loading, measurement samples
    and temporal windows may retain frames in memory. Staged outputs are
    committed after processing and writer closure complete successfully.
    """

    pipeline_progress = Signal(int, int, str)  # cur_step, total, name
    frame_progress = Signal(int, int)          # cur_frame, total_frames
    # (phase, sampled_count, total_samples), with phase 'fixed_pattern' or 'clahe_range'.
    measure_progress = Signal(str, int, int)
    done = Signal(str, dict)                   # output path, ctx
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        pipeline: ProcessingPipeline,
        stack: ImageStack,
        ref_slice: int,
        mode: str,                # "tiff" | "avi" | "both" | "tiff_folder"
        out_tiff: Optional[Path] = None,
        out_avi: Optional[Path] = None,
        out_tiff_folder: Optional[Path] = None,
        fps: float = 30.0,
        frame_start_1based: int = 1,
        frame_end_1based: int = 0,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.stack = stack
        self.ref_slice = ref_slice
        self.mode = mode
        self.out_tiff = out_tiff
        self.out_avi = out_avi
        self.out_tiff_folder = out_tiff_folder
        self.fps = fps
        self.frame_start_1based = int(frame_start_1based)
        self.frame_end_1based = int(frame_end_1based)
        self._cancel_flag = False

    def cancel(self) -> None:
        """Request cancellation at the next pipeline cancellation check."""
        self._cancel_flag = True

    def run(self) -> None:  # type: ignore[override]
        outputs: list[Path] = []
        try:
            outputs = [
                path for path, enabled in (
                    (self.out_tiff, self.mode in ("tiff", "both")),
                    (self.out_avi, self.mode in ("avi", "both")),
                    (self.out_tiff_folder, self.mode == "tiff_folder"),
                ) if path is not None and enabled
            ]
            source = str(getattr(self.stack, "source", "") or "")
            if first_path_conflict(outputs, [Path(source)] if source else []):
                raise _PreprocessExportValidationError(tr(
                    "出力先が入力または他の出力と重なっています。\n"
                    "元画像を保護するため、別の出力先を選んでください。"
                ))
            if self.mode == "tiff_folder" and self.out_tiff_folder is not None:
                _validate_tiff_output_folder(self.out_tiff_folder)
            with OutputTransactionGroup(outputs) as transaction:
                wrote, ctx = self._run_staged(transaction)
            if ctx.get("_cancelled"):
                self._emit_cancelled()
            else:
                self.done.emit(wrote, ctx)
        except Exception as exc:
            logger.exception("Export failed")
            if isinstance(exc, _PreprocessExportValidationError):
                message = str(exc)
            elif is_windows_path_length_failure(
                exc,
                outputs,
                [self.out_tiff_folder]
                if self.mode == "tiff_folder" and self.out_tiff_folder is not None
                else [],
            ):
                # Use the path-length guidance when Windows rejects a long output path.
                message = output_path_too_long_message()
            else:
                message = user_error_message(exc, context=ERROR_EXPORT)
            self.failed.emit(message)

    def _run_staged(self, transaction: OutputTransactionGroup) -> tuple[str, dict]:
        ctx: Dict[str, Any] = {"ref_slice": int(self.ref_slice)}

        # The streaming pass measures the display range after preprocessing.
        # Create the AVI writer from that measured context when its first frame arrives.
        wants_avi = self.mode in ("avi", "both") and self.out_avi is not None
        if wants_avi and not any(
            isinstance(s, BCAdjustStep) and s.enabled
            for s in self.pipeline.steps
        ):
            raise _PreprocessExportValidationError(
                tr(
                    "動画の書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
                    "処理パイプラインに追加するか有効にして、もう一度実行してください。"
                )
            )

        self.pipeline_progress.emit(0, 1, tr("測定中…"))

        # TIFF outputs store 16-bit integers when I0 or fixed OD encoding asks
        # for it; validate settings, backgrounds, and codecs before opening writers.
        wants_tiff = self.mode in ("tiff", "both") and self.out_tiff is not None
        wants_tfolder = self.mode == "tiff_folder" and self.out_tiff_folder is not None
        frame_indices = resolve_frame_indices(
            int(self.stack.n_frames),
            self.frame_start_1based,
            self.frame_end_1based,
        )
        for step in self.pipeline.steps:
            if isinstance(step, OpticalDensityStep) and step.enabled:
                step.background_snapshot(force_reload=True)
        fixed_plan = (
            resolve_fixed_uint16_plan(self.pipeline, require_codec=True)
            if wants_tiff or wants_tfolder else None
        )
        integer_plan = (
            None
            if fixed_plan is not None
            else (plan_for_stack(self.pipeline, self.stack) if wants_tiff or wants_tfolder else None)
        )
        frames = integer_input_frames(self.stack, integer_plan)

        # Open TIFF writers now; the AVI writer waits for the measured display range.
        tiff_w: Optional[TiffStackWriter] = None
        tfolder_w: Optional[TiffFolderWriter] = None
        avi_holder: Dict[str, Optional[AviStackWriter]] = {"w": None}
        stream_failed = False
        try:
            if wants_tiff:
                tiff_w = TiffStackWriter(transaction.staged_path(self.out_tiff))
                if fixed_plan is not None:
                    tiff_w.set_fixed_uint16_output(fixed_plan)
                else:
                    tiff_w.set_integer_output(integer_plan)
            if wants_tfolder:
                tfolder_w = TiffFolderWriter(transaction.staged_path(self.out_tiff_folder))
                if fixed_plan is not None:
                    tfolder_w.set_fixed_uint16_output(fixed_plan)
                else:
                    tfolder_w.set_integer_output(integer_plan)

            self.pipeline_progress.emit(1, 1, tr("画像を書き出し中…"))

            range_applied = {"done": False}

            def on_frame(idx: int, out: np.ndarray, _ctx: Dict[str, Any]) -> None:
                # Record the measured display range in TIFF metadata for later display.
                # Setting this metadata does not rescale the stored pixel values.
                if not range_applied["done"]:
                    bcm = _ctx.get("bc_min")
                    bcx = _ctx.get("bc_max")
                    if bcm is not None and bcx is not None:
                        if tiff_w is not None:
                            tiff_w.set_display_range(float(bcm), float(bcx))
                        if tfolder_w is not None:
                            tfolder_w.set_display_range(float(bcm), float(bcx))
                    range_applied["done"] = True
                if tiff_w is not None:
                    tiff_w.write_frame(idx, out, frame_ctx=_ctx)
                if tfolder_w is not None:
                    tfolder_w.write_frame(idx, out, frame_ctx=_ctx)
                if wants_avi:
                    if avi_holder["w"] is None:
                        # Convert AVI frames to 8-bit using the streaming pass's display range.
                        if "bc_min" not in _ctx or "bc_max" not in _ctx:
                            raise _PreprocessExportValidationError(
                                tr(
                                    "動画の書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
                                    "処理パイプラインに追加するか有効にして、もう一度実行してください。"
                                )
                            )
                        avi_holder["w"] = AviStackWriter(
                            transaction.staged_path(self.out_avi),
                            fps=self.fps,
                            bc_min=float(_ctx["bc_min"]),
                            bc_max=float(_ctx["bc_max"]),
                        )
                    avi_holder["w"].write_frame(idx, out)

            # Use the temporal streaming path when the pipeline has temporal steps.
            if self.pipeline.has_temporal_step():
                ctx = self.pipeline.apply_streaming_with_temporal(
                    frames,
                    ctx,
                    on_frame=on_frame,
                    cancel=lambda: self._cancel_flag,
                    progress_cb=self.frame_progress.emit,
                    phase_progress_cb=self.measure_progress.emit,
                    frame_indices=frame_indices,
                )
            else:
                ctx = self.pipeline.apply_streaming(
                    frames,
                    ctx,
                    on_frame=on_frame,
                    cancel=lambda: self._cancel_flag,
                    progress_cb=self.frame_progress.emit,
                    phase_progress_cb=self.measure_progress.emit,
                    frame_indices=frame_indices,
                )
        except Exception:
            stream_failed = True
            raise
        finally:
            # Attempt to close every writer before committing outputs, even if one close fails.
            close_error = None
            cancelled_now = bool(ctx.get("_cancelled") or self._cancel_flag)
            for writer in (tiff_w, tfolder_w, avi_holder["w"]):
                if writer is not None:
                    try:
                        if writer is tiff_w:
                            writer.close(verify=(not stream_failed and not cancelled_now))
                        else:
                            writer.close()
                    except Exception as exc:
                        if close_error is None:
                            close_error = exc
            if not stream_failed and close_error is not None:
                raise close_error

        if ctx.get("_cancelled") or self._cancel_flag:
            ctx["_cancelled"] = True
            return "", ctx

        if self.mode == "tiff_folder" and self.out_tiff_folder is not None:
            _validate_tiff_output_folder(self.out_tiff_folder)
        # Flushing and publishing can take minutes for large outputs after the
        # frame progress reached 100 %.
        self.pipeline_progress.emit(1, 1, tr("出力を保存先へ確定中…"))
        transaction.commit()

        counted_writer = tfolder_w if tfolder_w is not None else tiff_w
        if fixed_plan is not None and counted_writer is not None:
            fixed_summary = counted_writer.fixed_manifest_summary()
            fixed_summary["pipeline_json"] = self.pipeline.to_json()
            ctx["_fixed_uint16_output"] = fixed_summary
            if self.mode == "tiff_folder" and self.out_tiff_folder is not None:
                tmp_manifest = self.out_tiff_folder / f".pm-{uuid.uuid4().hex[:8]}.tmp"
                try:
                    tmp_manifest.write_text(
                        json.dumps(fixed_summary, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    os.replace(tmp_manifest, self.out_tiff_folder / ".shinari_preprocess_manifest.json")
                except Exception:
                    try:
                        tmp_manifest.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
        elif integer_plan is not None and counted_writer is not None:
            # The scale, background name and unrestorable pixels for the
            # completion message.
            record = integer_output_record(integer_plan, counted_writer)
            record["background_name"] = Path(integer_plan.background_path).name
            ctx["_integer_output"] = record

        written = []
        if self.out_tiff is not None and self.mode in ("tiff", "both"):
            written.append(str(self.out_tiff))
        if self.out_avi is not None and self.mode in ("avi", "both"):
            written.append(str(self.out_avi))
        if self.out_tiff_folder is not None and self.mode == "tiff_folder":
            written.append(str(self.out_tiff_folder))
        return "; ".join(written), ctx

    def _emit_cancelled(self) -> None:
        logger.info("Export cancelled by user.")
        self.cancelled.emit()


# ============================================================
# Preview worker
# ============================================================

class _PreviewMeasurementError(RuntimeError):
    """Preview measurement failure; its message is shown to the user as is."""


class PreviewWorker(QThread):
    """Compute a preview frame from an independent pipeline snapshot.

    The caller must isolate the pipeline from GUI edits and serialize preview
    and export access to the source stack. Source and generation identifiers
    let MainWindow discard obsolete results.
    """

    result_ready = Signal(np.ndarray, dict)  # (after_frame, ctx)
    failed = Signal(str)
    # Include the source and generation so obsolete preview errors can be ignored.
    failed_with_context = Signal(str, int, object)

    def __init__(
        self,
        main_window: "MainWindow",
        pipeline: ProcessingPipeline,
        idx: int,
        stack=None,
        generation: int = 0,
    ) -> None:
        super().__init__()
        self._win = main_window
        self.pipeline = pipeline
        self.idx = idx
        # Keep this run's source independent of later GUI source changes.
        self.stack = main_window.stack if stack is None else stack
        self.generation = int(generation)
        # Consume the saved outcome after QThread.finished, retaining the worker
        # while the native thread is still running.
        self.terminal_outcome: Optional[tuple[str, tuple[Any, ...]]] = None

    def run(self) -> None:  # type: ignore[override]
        try:
            stack = self.stack
            if stack is None or self.idx >= stack.n_frames:
                return
            cur = stack.get_frame(self.idx)
            pipeline = self.pipeline

            if pipeline.requires_composed_sequence():
                sequence = pipeline.composed_sequence(stack, ctx={"collect_diagnostics": True})
                after, ctx = sequence.frame_with_meta(self.idx)
            else:
                # Prepare the reference, temporal neighbors, fixed-pattern map and CLAHE range.
                ref_processed = self._win._compute_ref_for_bc(pipeline, stack=stack)

                ctx: Dict[str, Any] = {"collect_diagnostics": True}
                if ref_processed is not None:
                    ctx["ref_slice_data"] = ref_processed
                neighbors = self._win._gather_temporal_neighbors(
                    pipeline, self.idx, stack=stack
                )
                if neighbors is not None:
                    ctx["_temporal_neighbors"] = neighbors
                ctx.update(
                    self._win._get_or_compute_fp_state(pipeline, stack=stack)
                )
                clahe_range = self._win._get_or_compute_clahe_range(
                    pipeline, stack=stack
                )
                if clahe_range is not None:
                    ctx["clahe_range"] = clahe_range

                after = pipeline.apply_single(cur, ctx)
            ctx.pop("collect_diagnostics", None)
            # Pass the input frame to the GUI so it need not read the source again.
            ctx["_preview_before_frame"] = cur
            ctx["_preview_generation"] = self.generation
            ctx["_preview_stack_snapshot"] = stack
            self.terminal_outcome = ("ready", (after, ctx))
            self.result_ready.emit(after, ctx)
        except _PreviewMeasurementError as exc:
            logger.exception("Preview measurement failed")
            message = str(exc)
            self.terminal_outcome = (
                "failed",
                (message, self.generation, self.stack),
            )
            self.failed_with_context.emit(message, self.generation, self.stack)
            self.failed.emit(message)
        except Exception as exc:
            logger.exception("Preview update failed")
            message = user_error_message(exc, context=ERROR_PREVIEW)
            self.terminal_outcome = (
                "failed",
                (message, self.generation, self.stack),
            )
            self.failed_with_context.emit(message, self.generation, self.stack)
            self.failed.emit(message)


# ============================================================
# MainWindow
# ============================================================

class MainWindow(QMainWindow):
    # Not shipped with the product. Kept so that settings earlier versions saved
    # in presets/preprocess are still listed; the folder is usually absent.
    DEFAULT_PRESETS_DIR = (
        Path(__file__).resolve().parents[3] / "presets" / "preprocess"
    )

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("画像処理 — プレビューと調整"))
        self.resize(1500, 850)

        self.stack: Optional[ImageStack] = None
        # (dtype, channels) of the open input's first image, for the
        # ［16 bit整数で保存］ check; None while no input is open.
        self._input_format: Optional[tuple] = None
        self._export_thread: Optional[ExportThread] = None
        self._preview_worker: Optional[PreviewWorker] = None
        # Queue a new preview after the active worker finishes; do not run two at once.
        self._preview_stale: bool = False
        # Incremented at every source/frame/pipeline change.  A worker result
        # is paintable only when it was computed for the current generation.
        self._preview_generation: int = 0
        # Set by closeEvent before it waits for an in-flight preview.  Queued
        # result/error signals may be delivered after the wait, so preview
        # callbacks and scheduling must not start another worker while the
        # window is closing.
        self._preview_closing: bool = False

        self._build_ui()
        self._build_actions()

        # Delay the preview busy indicator by 200 ms to avoid showing it for short work.
        self._preview_busy = BusyOverlay(self.preview)
        self._preview_busy_timer = QTimer(self)
        self._preview_busy_timer.setSingleShot(True)
        self._preview_busy_timer.setInterval(200)  # ms
        self._preview_busy_timer.timeout.connect(self._show_preview_busy_overlay)

        # Timer to debounce recomputation on parameter changes
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)  # ms
        self._preview_timer.timeout.connect(self._update_preview_now)

        # Start with no processing steps; users can add steps or load saved settings.
        self.pipeline_panel.set_pipeline(self._make_default_pipeline())

    # ----------------------------------------------------------
    # UI
    # ----------------------------------------------------------

    def _build_ui(self) -> None:
        root = QSplitter(Qt.Horizontal)

        self.pipeline_panel = PipelinePanel()
        self.pipeline_panel.pipeline_changed.connect(self._cancel_roi_pick)
        self.pipeline_panel.pipeline_changed.connect(self._sync_preview_modes)
        self.pipeline_panel.pipeline_changed.connect(self._schedule_preview)
        self.pipeline_panel.bc_roi_pick_requested.connect(self._on_bc_roi_pick)
        # Reuse the preview's rectangle selection for the fixed-pattern measurement region.
        self.pipeline_panel.fp_roi_pick_requested.connect(self._on_fp_roi_pick)
        root.addWidget(self.pipeline_panel)

        right = QSplitter(Qt.Vertical)
        self.preview = PreviewPane()
        self.preview.frame_changed.connect(lambda _i: self._schedule_preview())
        self.preview.after_roi_selected.connect(self._on_after_roi_selected)
        right.addWidget(self.preview)

        self.histogram = HistogramWidget()
        right.addWidget(self.histogram)
        self.histogram.hide()

        right.setStretchFactor(0, 4)
        right.setStretchFactor(1, 1)

        root.addWidget(right)
        root.setStretchFactor(0, 1)
        root.setStretchFactor(1, 4)
        # Give step editors a minimum width of 320 pixels.
        self.pipeline_panel.setMinimumWidth(320)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self._pipeline_lock_notice = QLabel(tr("実行中は処理内容を変更できません"))

    def _build_actions(self) -> None:
        view_menu = self.menuBar().addMenu(tr("表示"))
        self._histogram_action = QAction(tr("ヒストグラムを表示"), self)
        self._histogram_action.setCheckable(True)
        self._histogram_action.toggled.connect(self.histogram.setVisible)
        view_menu.addAction(self._histogram_action)

        toolbar = QToolBar(tr("メイン"))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # Offer separate file and folder selection actions.
        act_open_file = QAction(tr("ファイルを開く…"), self)
        act_open_file.setToolTip(
            tr("1枚のTIFF画像、マルチページTIFF、AVI、MP4などの単一ファイルを開きます。")
        )
        act_open_file.triggered.connect(self._on_open_file)
        toolbar.addAction(act_open_file)

        act_open_folder = QAction(tr("フォルダを開く…"), self)
        act_open_folder.setToolTip(
            tr(
                "TIFF画像（.tif / .tiff）のフォルダを開きます。\n"
                "画像は必要に応じて1枚ずつ読み込みます。"
            )
        )
        act_open_folder.triggered.connect(self._on_open_folder)
        toolbar.addAction(act_open_folder)

        toolbar.addSeparator()

        self._act_load_preset = QAction(tr("プリセットを読み込む…"), self)
        self._act_load_preset.triggered.connect(self._on_load_preset)
        toolbar.addAction(self._act_load_preset)

        # List the settings the user saved.
        self._btn_builtin = QToolButton(self)
        self._btn_builtin.setText(tr("保存済み ▾"))
        self._btn_builtin.setPopupMode(QToolButton.InstantPopup)
        self._btn_builtin.setToolTip(
            tr("一覧から保存済みの画像処理設定を選んで読み込みます。")
        )
        self._builtin_menu = QMenu(self)
        self._rebuild_builtin_menu()
        # Rescan on opening so newly saved presets appear.
        self._builtin_menu.aboutToShow.connect(self._rebuild_builtin_menu)
        self._btn_builtin.setMenu(self._builtin_menu)
        # Keep the button visible even when the menu has no saved presets.
        toolbar.addWidget(self._btn_builtin)

        act_save_preset = QAction(tr("プリセットを保存…"), self)
        act_save_preset.triggered.connect(self._on_save_preset)
        toolbar.addAction(act_save_preset)

        toolbar.addSeparator()

        # Group export formats in one menu to limit toolbar width.
        export_btn = QToolButton(self)
        export_btn.setText(tr("書き出し ▾"))
        export_btn.setPopupMode(QToolButton.InstantPopup)
        export_btn.setToolTip(
            tr(
                "処理結果を TIFF / AVI として書き出します。\n"
                "TIFF の値は32 bit浮動小数点です（［I0 補正］の［16 bit整数で保存］をONにすると16 bit整数）。"
            )
        )
        export_menu = QMenu(self)

        act_export_tiff = QAction(tr("TIFF（単一ファイル）を書き出す…"), self)
        act_export_tiff.setToolTip(
            tr(
                "画像を1つのBigTIFFファイルに保存します。\n"
                "1枚ずつ保存する場合は［TIFFフォルダを書き出す］を選んでください。"
            )
        )
        act_export_tiff.triggered.connect(lambda: self._on_export(mode="tiff"))
        export_menu.addAction(act_export_tiff)

        act_export_tiff_folder = QAction(tr("TIFFフォルダを書き出す…"), self)
        act_export_tiff_folder.setToolTip(
            tr(
                "TIFFを1枚ずつ保存します。\n"
                "ファイル名: Img000000.tif, Img000001.tif, ...\n"
                "［固定スケール16 bit OD保存］では元のファイル名か frame_000001.tif, ..."
            )
        )
        act_export_tiff_folder.triggered.connect(
            lambda: self._on_export(mode="tiff_folder")
        )
        export_menu.addAction(act_export_tiff_folder)

        act_export_avi = QAction(tr("8-bit AVIを書き出す…"), self)
        act_export_avi.triggered.connect(lambda: self._on_export(mode="avi"))
        export_menu.addAction(act_export_avi)

        act_export_both = QAction(tr("TIFFとAVIを書き出す…"), self)
        act_export_both.setToolTip(tr("TIFF（単一ファイル）と8-bit AVIを同時出力"))
        act_export_both.triggered.connect(lambda: self._on_export(mode="both"))
        export_menu.addAction(act_export_both)

        export_btn.setMenu(export_menu)
        toolbar.addWidget(export_btn)

        toolbar.addSeparator()

        act_batch = QAction(tr("一括処理…"), self)
        act_batch.setToolTip(
            # The dialog discovers TIFF image folders only; videos and other
            # single files are batch-processed by scripts/preprocess_batch.py.
            tr("現在の画像処理を、複数のTIFFフォルダへまとめて適用します。")
        )
        act_batch.triggered.connect(self._on_batch)
        toolbar.addAction(act_batch)

    def set_pipeline_locked(self, locked: bool) -> None:
        """Hold the steps during a run; the preview and the step list stay usable."""
        self.pipeline_panel.set_editing_locked(locked)
        self._act_load_preset.setEnabled(not locked)
        self._btn_builtin.setEnabled(not locked)
        # Permanent, so temporary messages do not replace it. It joins the bar
        # only while locked: Qt counts a hidden status-bar widget in the bar's height.
        self.statusBar().removeWidget(self._pipeline_lock_notice)
        if locked:
            self.statusBar().addPermanentWidget(self._pipeline_lock_notice)
            self._pipeline_lock_notice.show()
            # A region selection already under way would otherwise edit a step.
            self._cancel_roi_pick()

    # ----------------------------------------------------------
    # File open
    # ----------------------------------------------------------

    def _on_open_file(self) -> None:
        """Open a single file (multi-page TIFF / video)."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("TIFF画像または動画ファイルを開く"),
            "",
            tr(
                "画像・動画 (*.tif *.tiff *.avi *.mp4 *.mov *.mkv);;"
                "TIFF画像 (*.tif *.tiff);;動画 (*.avi *.mp4 *.mov *.mkv);;"
                "すべてのファイル (*.*)"
            ),
        )
        if not path:
            return
        self._load_source(path)

    def _on_open_folder(self) -> None:
        """Open a folder containing a TIFF image sequence."""
        folder = QFileDialog.getExistingDirectory(
            self,
            tr("TIFF シーケンスフォルダを選択 (例: Img000001.tif 〜)"),
        )
        if not folder:
            return
        self._load_source(folder)

    def _load_source(self, path: str) -> None:
        if ((self._preview_worker is not None and self._preview_worker.isRunning())
                or (self._export_thread is not None and self._export_thread.isRunning())):
            self.statusBar().showMessage(tr("処理が完了してから入力を開き直してください。"), 5000)
            return
        self._preview_timer.stop()
        try:
            stack = ImageStack.from_path(path)
        except Exception as exc:
            logger.exception("Failed to load preprocessing source")
            QMessageBox.critical(
                self,
                tr("読み込みエラー"),
                user_error_message(exc, context=ERROR_OPEN_DATA),
            )
            return
        previous = self.stack
        self._last_before = None
        self._last_after = None
        self._fp_state_cache = None
        self.stack = stack
        close = getattr(previous, "close", None)
        if callable(close):
            close()
        # Read before any preview worker owns the stack. A source whose first
        # image cannot be described shows no input-type warning.
        try:
            self._input_format = stack.frame_format(0)
        except Exception:
            logger.debug("Could not read the input's first image type", exc_info=True)
            self._input_format = None
        self.pipeline_panel.set_input_format(self._input_format)
        self.preview.set_total_frames(stack.n_frames)
        self.preview.set_current_index(0)
        if Path(path).is_dir() and is_preprocessed_od_folder(Path(path)):
            self.statusBar().showMessage(
                tr("注: {path} は画像処理を済ませて書き出した画像です（{frames}枚、{width}×{height} px）。同じ処理を重ねないよう注意してください。").format(
                    path=path,
                    frames=stack.n_frames,
                    width=stack.width,
                    height=stack.height,
                )
            )
        else:
            self.statusBar().showMessage(
                tr("読込: {path}（{frames}枚、{width}×{height} px）").format(
                    path=path,
                    frames=stack.n_frames,
                    width=stack.width,
                    height=stack.height,
                )
            )
        # Keep the source name visible when temporary status messages replace the path.
        self.setWindowTitle(
            tr("画像処理 — {name}").format(name=Path(path).name)
        )
        self._schedule_preview()

    # ----------------------------------------------------------
    # Presets
    # ----------------------------------------------------------

    def _make_default_pipeline(self) -> ProcessingPipeline:
        """Start with an empty processing pipeline."""
        return ProcessingPipeline(steps=[])

    def _rebuild_builtin_menu(self) -> None:
        """Refresh saved presets in filename order; the menu owns its actions."""
        self._builtin_menu.clear()
        preset_files = save_locations.image_preset_files(self.DEFAULT_PRESETS_DIR)
        if not preset_files:
            act = QAction(tr("(保存済みの設定なし)"), self._builtin_menu)
            act.setEnabled(False)
            self._builtin_menu.addAction(act)
            return
        for f in preset_files:
            act = QAction(f.stem, self._builtin_menu)
            act.triggered.connect(lambda _checked=False, p=f: self._load_preset_file(p))
            self._builtin_menu.addAction(act)

    def _on_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("プリセット読込"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json)"),
        )
        if not path:
            return
        self._load_preset_file(Path(path))

    def _load_preset_file(self, path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8")
            # The Presets folder also holds analysis presets; one would
            # otherwise replace the steps with an empty list.
            if not save_locations.is_image_preset_text(text):
                QMessageBox.warning(
                    self,
                    tr("プリセット読込エラー"),
                    tr("このファイルは画像処理プリセットではないため、読み込みませんでした。\n"
                       "解析プリセットは［実行］タブの［プリセット読込］で読み込みます。"),
                )
                return
            pipeline = ProcessingPipeline.from_json(text)
        except Exception as exc:
            logger.exception("Failed to load preprocessing preset")
            QMessageBox.critical(
                self,
                tr("プリセット読込エラー"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return
        self.pipeline_panel.set_pipeline(pipeline)
        self.statusBar().showMessage(
            tr("プリセット読込: {name}").format(name=path.name), 4000
        )

    def _on_save_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("プリセット保存"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json)"),
        )
        if not path:
            return
        try:
            atomic_write_text(
                path, self.pipeline_panel.pipeline.to_json()
            )
        except Exception as exc:
            logger.exception("Failed to save preprocessing preset")
            QMessageBox.critical(
                self,
                tr("プリセット保存エラー"),
                user_error_message(exc, context=ERROR_SAVE_FILE),
            )
            return
        save_locations.remember("presets", path)
        self.statusBar().showMessage(
            tr("プリセット保存: {name}").format(name=path), 4000
        )

    # ----------------------------------------------------------
    # Preview update
    # ----------------------------------------------------------

    def _schedule_preview(self) -> None:
        if self._preview_closing:
            return
        self._preview_generation += 1
        if self._preview_worker is not None or self._export_thread is not None:
            self._preview_stale = True
            self._preview_timer.stop()
            return
        self._preview_timer.start()

    def _update_preview_now(self) -> None:
        if self.stack is None:
            return
        if self._preview_worker is not None or self._export_thread is not None:
            # The worker reference remains the owner until QThread.finished,
            # even after isRunning() turns false. Export has the same exclusive
            # ownership of ImageStack, including its cv2.VideoCapture cursor.
            self._preview_stale = True
            return
        self._start_preview_worker()

    def _start_preview_worker(self) -> None:
        if self._preview_closing:
            return
        if self.stack is None:
            return
        if self._preview_worker is not None or self._export_thread is not None:
            self._preview_stale = True
            return
        idx = self.preview.current_index()
        if idx >= self.stack.n_frames:
            return
        # Isolate the worker's pipeline from concurrent GUI parameter edits.
        try:
            pipeline_snapshot = ProcessingPipeline.from_json(
                self.pipeline_panel.pipeline.to_json()
            )
        except Exception as exc:
            logger.exception("Preview pipeline snapshot failed")
            self.statusBar().showMessage(
                user_error_message(exc, context=ERROR_PREVIEW), 6000
            )
            return

        self._preview_stale = False
        worker = PreviewWorker(
            self,
            pipeline_snapshot,
            idx,
            stack=self.stack,
            generation=self._preview_generation,
        )
        worker.finished.connect(self._on_preview_worker_finished)
        worker.finished.connect(worker.deleteLater)
        self._preview_worker = worker
        self._preview_busy_timer.start()
        worker.start()

    def _on_preview_worker_finished(
        self, worker: Optional[PreviewWorker] = None
    ) -> None:
        """Consume one preview outcome only after its native thread finishes."""

        finished_worker = worker if worker is not None else self.sender()
        if finished_worker is None or finished_worker is not self._preview_worker:
            return
        outcome = finished_worker.terminal_outcome
        self._preview_worker = None
        self._preview_busy_timer.stop()
        self._preview_busy.hide_busy()
        if self._preview_closing:
            return

        if outcome is not None:
            kind, payload = outcome
            if kind == "ready":
                after, ctx = payload
                self._on_preview_ready(after, ctx)
            else:
                msg, generation, stack_snapshot = payload
                self._on_preview_failed_context(
                    str(msg), int(generation), stack_snapshot
                )

        if self._preview_stale:
            self._preview_timer.stop()
            self._start_preview_worker()

    def _show_preview_busy_overlay(self) -> None:
        """Show the delayed busy indicator only while the preview worker is running."""
        if (
            not self._preview_closing
            and self._preview_worker is not None
            and self._preview_worker.isRunning()
        ):
            self._preview_busy.show_busy_indeterminate(
                tr("プレビュー再計算中…"), cancellable=False
            )

    def _sync_preview_modes(self) -> None:
        steps = self.pipeline_panel.pipeline.steps
        has_removed_bg = any(
            isinstance(s, SpatialSelfBackgroundStep) and s.enabled for s in steps
        )
        has_spike_mask = any(
            isinstance(s, TemporalSpikeRemovalStep) and s.enabled for s in steps
        )
        self.preview.set_available_after_modes(
            has_removed_bg=has_removed_bg,
            has_spike_mask=has_spike_mask,
        )

    def _on_preview_ready(self, after: np.ndarray, ctx: Dict[str, Any]) -> None:
        self._preview_busy_timer.stop()
        self._preview_busy.hide_busy()
        if self._preview_closing:
            return
        result_generation = ctx.pop("_preview_generation", None)
        result_stack = ctx.pop("_preview_stack_snapshot", None)
        if (
            result_generation is not None
            and (
                int(result_generation) != self._preview_generation
                or result_stack is not self.stack
            )
        ):
            # The source/frame/pipeline changed while this run was in flight.
            # Never paint the stale result, and consume the pending debounce
            # timer because the finished handler starts the replacement.
            self._preview_stale = True
            return
        cur = ctx.pop("_preview_before_frame", None)
        removed_bg = ctx.pop("diag_removed_background", None)
        spike_mask = ctx.pop("diag_spike_mask", None)
        spike_count = ctx.get("center_bright_spike_pixels")
        spike_unassessed = bool(ctx.get("diag_spike_unassessed", False))

        bc_min = ctx.get("bc_min")
        bc_max = ctx.get("bc_max")

        # Before uses each frame's finite extrema. After uses valid measured limits
        # or falls back to the same automatic stretch.
        if cur is not None:
            before_uint8 = _auto_stretch_uint8(cur)
            self.preview.set_before_image(before_uint8)
        after_uint8 = _bc_or_auto_uint8(after, bc_min, bc_max)
        steps = self.pipeline_panel.pipeline.steps
        has_removed_bg = any(
            isinstance(s, SpatialSelfBackgroundStep) and s.enabled for s in steps
        )
        has_spike_mask = any(
            isinstance(s, TemporalSpikeRemovalStep) and s.enabled for s in steps
        )
        self.preview.set_available_after_modes(
            has_removed_bg=has_removed_bg,
            has_spike_mask=has_spike_mask,
        )
        if has_removed_bg or has_spike_mask or removed_bg is not None or spike_mask is not None:
            removed_uint8 = _auto_stretch_uint8(removed_bg) if removed_bg is not None else None
            self.preview.set_after_diagnostics(
                after_uint8=after_uint8,
                removed_bg_uint8=removed_uint8,
                spike_mask=spike_mask,
                spike_count=spike_count,
                spike_unassessed=spike_unassessed,
            )
        else:
            self.preview.set_after_image(after_uint8)

        # Histogram
        self.histogram.set_data(after, bc_min, bc_max)

        # Update the live measurement label on the GUI thread.
        bc_editor = self.pipeline_panel.find_bc_editor()
        if bc_editor and bc_min is not None and bc_max is not None:
            bc_editor.update_measured(float(bc_min), float(bc_max))
            # Highlight the ROI on the After view
            bc_step = bc_editor.step
            assert isinstance(bc_step, BCAdjustStep)
            if bc_step.roi_width > 0 and bc_step.roi_height > 0:
                self.preview.show_after_roi(
                    bc_step.roi_x, bc_step.roi_y, bc_step.roi_width, bc_step.roi_height
                )
            else:
                self.preview.clear_after_roi()

    def _on_preview_failed(self, msg: str) -> None:
        self._preview_busy_timer.stop()
        self._preview_busy.hide_busy()
        if self._preview_closing:
            return
        logger.error("Preview update failed: %s", msg)
        self.statusBar().showMessage(msg, 10000)

    def _on_preview_failed_context(
        self, msg: str, generation: int, stack_snapshot
    ) -> None:
        """Ignore errors from a preview generation that is no longer current."""

        if (
            int(generation) != self._preview_generation
            or stack_snapshot is not self.stack
        ):
            self._preview_busy_timer.stop()
            self._preview_busy.hide_busy()
            self._preview_stale = True
            return
        self._on_preview_failed(msg)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Close workers before allowing Qt to destroy their owning widgets.

        The tracked batch dialog can refuse closing. Preview waits for completion;
        export receives a cancellation request. Keep the window open after a timeout.
        """

        # Ask the tracked batch dialog to close before changing this window's state.
        batch_dialog = getattr(self, "_batch_dialog", None)
        if batch_dialog is not None:
            try:
                refused = not batch_dialog.close()
            except RuntimeError:
                # Qt already destroyed the dialog; drop the stale reference.
                self._batch_dialog = None
            else:
                if refused:
                    self.statusBar().showMessage(
                        tr(
                            "一括処理を実行中です。一括処理の画面で中止してから、"
                            "もう一度画面を閉じてください。"
                        ),
                        10000,
                    )
                    event.ignore()
                    return
                self._batch_dialog = None

        self._preview_closing = True
        self._preview_stale = False
        self._preview_timer.stop()
        self._preview_busy_timer.stop()
        worker = self._preview_worker
        if worker is not None and worker.isRunning():
            if not worker.wait(5000):
                self._preview_closing = False
                self.statusBar().showMessage(
                    tr(
                        "プレビュー処理の完了を待っています。完了後、もう一度画面を閉じてください。"
                    ),
                    10000,
                )
                event.ignore()
                return
        self._preview_worker = None
        self._preview_busy.hide_busy()

        export_worker = self._export_thread
        if export_worker is not None and export_worker.isRunning():
            export_worker.cancel()
            if not export_worker.wait(5000):
                self._preview_closing = False
                self.statusBar().showMessage(
                    tr(
                        "書き出しを停止中です。現在の画像の処理が終わってから、"
                        "もう一度画面を閉じてください。"
                    ),
                    10000,
                )
                event.ignore()
                return
        self._export_thread = None
        self._last_before = None
        self._last_after = None
        self._fp_state_cache = None
        close = getattr(self.stack, "close", None)
        if callable(close):
            close()
        self.stack = None
        super().closeEvent(event)

    def _compute_ref_for_bc(
        self, pipeline: ProcessingPipeline, *, stack=None
    ) -> Optional[np.ndarray]:
        """Preprocess the reference for BCAdjustStep using all enabled non-BC steps."""
        stack = self.stack if stack is None else stack
        if stack is None:
            return None
        bc_step: Optional[BCAdjustStep] = None
        for s in pipeline.steps:
            if isinstance(s, BCAdjustStep) and s.enabled:
                bc_step = s
                break
        if bc_step is None:
            return None
        ref_idx = int(bc_step.ref_slice)
        if ref_idx < 0 or ref_idx >= stack.n_frames:
            from src.preprocess.steps.base import ReferenceImageOutOfRangeError
            raise ReferenceImageOutOfRangeError("reference index is outside the input", ref_slice=ref_idx, n_frames=stack.n_frames)
        ref = stack.get_frame(ref_idx)
        ctx_ref: Dict[str, Any] = {}
        # Also pass temporal neighbors for the reference (when TemporalAverage is included)
        neighbors = self._gather_temporal_neighbors(
            pipeline, ref_idx, stack=stack
        )
        if neighbors is not None:
            ctx_ref["_temporal_neighbors"] = neighbors
        # Also pass the fixed-pattern map or mask for the reference (when FP is included)
        ctx_ref.update(self._get_or_compute_fp_state(pipeline, stack=stack))
        # Also pass the common CLAHE range for the reference (when CLAHE is included)
        clahe_range = self._get_or_compute_clahe_range(pipeline, stack=stack)
        if clahe_range is not None:
            ctx_ref["clahe_range"] = clahe_range
        for step in pipeline.steps:
            if not step.enabled or isinstance(step, BCAdjustStep):
                continue
            ref = step.apply(ensure_float32(ref), ctx_ref)
        return ref

    def _get_or_compute_fp_state(
        self, pipeline: ProcessingPipeline, *, stack=None
    ) -> Dict[str, Any]:
        """Return the fixed-pattern context entries that export would measure.

        The result holds ``fixed_pattern_map`` (subtract mode) or
        ``fixed_pattern_detect_mask`` (automatic detection), or is empty when
        no measurement applies. It is cached for one source object and for the
        settings that determine it: the fixed-pattern settings other than the
        fill radius, and the enabled steps applied before that step.
        Preview uses at most 20 samples; export uses the configured sample count.
        """
        stack = self.stack if stack is None else stack
        if stack is None:
            return {}
        # Match ProcessingPipeline.measure_fixed_pattern's choice of step.
        fp_step: Optional[FixedPatternRemovalStep] = None
        fp_idx: Optional[int] = None
        for i, s in enumerate(pipeline.steps):
            if (
                isinstance(s, FixedPatternRemovalStep)
                and s.enabled
                and s.mode in ("subtract", "auto_inpaint")
            ):
                fp_step = s
                fp_idx = i
                break
        if fp_step is None or fp_idx is None:
            self._fp_state_cache = None
            return {}

        # Skip the computation if the ROI is unset (validate would error)
        if fp_step.roi_width <= 0 or fp_step.roi_height <= 0:
            self._fp_state_cache = None
            return {}

        # Cache key: every setting that changes the measured map or mask.
        preview_sample_count = min(20, int(fp_step.n_sample_frames))
        fp_settings = dict(fp_step.to_dict())
        fp_settings["n_sample_frames"] = preview_sample_count
        # The fill radius is used when filling pixels, not when selecting them.
        fp_settings.pop("inpaint_radius", None)
        pre_sig = tuple(
            (s.name, tuple(sorted(s.to_dict().items())))
            for s in pipeline.steps[:fp_idx]
            if s.enabled and not isinstance(s, BCAdjustStep)
        )
        key = (tuple(sorted(fp_settings.items())), pre_sig)
        # One tuple (source, key, entries) so the entry is replaced as a whole.
        # The source is compared by identity; id() can repeat after a release.
        cached = getattr(self, "_fp_state_cache", None)
        if cached is not None and cached[0] is stack and cached[1] == key:
            return dict(cached[2])

        # Cap the sample count to speed up the preview
        saved_n = fp_step.n_sample_frames
        fp_step.n_sample_frames = preview_sample_count
        try:
            ctx_tmp: Dict[str, Any] = {}
            ctx_tmp = pipeline.measure_fixed_pattern(stack, ctx_tmp)
        except Exception as exc:
            logger.exception("Fixed-pattern measurement failed")
            self._fp_state_cache = None
            raise _PreviewMeasurementError(tr(
                "固定パターンを測定できませんでした。\n"
                "入力画像と固定パターン除去の設定を確認してください。"
            )) from exc
        finally:
            fp_step.n_sample_frames = saved_n

        state = {
            name: ctx_tmp[name]
            for name in ("fixed_pattern_map", "fixed_pattern_detect_mask")
            if ctx_tmp.get(name) is not None
        }
        self._fp_state_cache = (stack, key, state)
        return dict(state)

    def _get_or_compute_clahe_range(
        self, pipeline: ProcessingPipeline, *, stack=None
    ) -> Optional[tuple]:
        """Cache the CLAHE quantization range by source and preceding step settings.

        Measurement uses the preview's fixed-pattern map or mask when
        available; its sampling limit can differ from export.
        """
        stack = self.stack if stack is None else stack
        if stack is None:
            return None
        clahe_idx: Optional[int] = None
        for i, s in enumerate(pipeline.steps):
            if isinstance(s, CLAHEStep) and s.enabled:
                clahe_idx = i
                break
        if clahe_idx is None:
            self._clahe_range_cache_key = None
            self._clahe_range_cache = None
            return None

        # Cache key: stack + the step configuration preceding CLAHE
        pre_sig = tuple(
            (s.name, bool(s.enabled), tuple(sorted(s.to_dict().items())))
            for s in pipeline.steps[:clahe_idx]
        )
        key = (id(stack), pre_sig)
        if getattr(self, "_clahe_range_cache_key", None) == key:
            return self._clahe_range_cache

        ctx_tmp: Dict[str, Any] = {}
        ctx_tmp.update(self._get_or_compute_fp_state(pipeline, stack=stack))
        try:
            ctx_tmp = pipeline.measure_clahe_range(stack, ctx_tmp)
        except Exception as exc:
            logger.exception("CLAHE range measurement failed")
            self._clahe_range_cache_key = None
            self._clahe_range_cache = None
            raise _PreviewMeasurementError(tr(
                "コントラスト調整範囲を測定できませんでした。\n"
                "入力画像とコントラスト調整の設定を確認してください。"
            )) from exc

        rng = ctx_tmp.get("clahe_range")
        self._clahe_range_cache_key = key
        self._clahe_range_cache = rng
        return rng

    def _gather_temporal_neighbors(
        self, pipeline: ProcessingPipeline, idx: int, *, stack=None
    ) -> Optional[list]:
        """Preprocess neighboring frames before the first enabled temporal-average step.

        Exclude the current frame and BC steps. Return None without a source or
        enabled temporal-average step.
        """
        stack = self.stack if stack is None else stack
        if stack is None:
            return None
        # Find the position of TemporalAverageStep
        temporal_idx: Optional[int] = None
        temporal_step: Optional[TemporalAverageStep] = None
        for i, s in enumerate(pipeline.steps):
            if isinstance(s, TemporalAverageStep) and s.enabled:
                temporal_idx = i
                temporal_step = s
                break
        if temporal_step is None or temporal_idx is None:
            return None

        n_total = int(stack.n_frames)
        start, stop = temporal_step._window_indices(idx, n_total)
        pre_steps = [
            s for s in pipeline.steps[:temporal_idx]
            if s.enabled and not isinstance(s, BCAdjustStep)
        ]
        # Carry over the common range if pre_steps includes CLAHE
        clahe_range = self._get_or_compute_clahe_range(pipeline, stack=stack)
        # Neighbors get the same fixed-pattern map or mask as the current frame.
        fp_state = self._get_or_compute_fp_state(pipeline, stack=stack)
        neighbors: list = []
        for j in range(start, stop):
            if j == idx:
                continue
            f = ensure_float32(stack.get_frame(j))
            local_ctx: Dict[str, Any] = dict(fp_state)
            if clahe_range is not None:
                local_ctx["clahe_range"] = clahe_range
            for step in pre_steps:
                f = step.apply(f, local_ctx)
            neighbors.append(f)
        return neighbors

    # ----------------------------------------------------------
    # BC ROI selection
    # ----------------------------------------------------------

    def _on_bc_roi_pick(self, editor: BCAdjustEditor) -> None:
        """Select the display-range measurement region in the After preview."""
        self._roi_target_editor = editor
        self.preview.set_after_roi_mode(True)
        self.statusBar().showMessage(
            tr("処理後ビューで矩形をドラッグし、測定範囲（ROI）を選択してください。"), 8000
        )

    def _on_fp_roi_pick(self, editor: FixedPatternRemovalEditor) -> None:
        """Select the fixed-pattern measurement region in the After preview."""
        self._roi_target_editor = editor
        self.preview.set_after_roi_mode(True)
        self.statusBar().showMessage(
            tr("処理後ビューで矩形をドラッグし、固定パターンの測定範囲を選択してください。"), 8000
        )

    def _cancel_roi_pick(self) -> None:
        self._roi_target_editor = None
        self.preview.set_after_roi_mode(False)

    def _on_after_roi_selected(self, x: int, y: int, w: int, h: int) -> None:
        editor = getattr(self, "_roi_target_editor", None)
        self._cancel_roi_pick()
        if editor is None or editor not in self.pipeline_panel._editors:
            return
        editor.update_roi_from_view(x, y, w, h)
        self.statusBar().showMessage(
            tr("ROIを更新しました: x={x}, y={y}, 幅={w}, 高さ={h}").format(
                x=x, y=y, w=w, h=h
            ),
            4000,
        )
        self._roi_target_editor = None

    # ----------------------------------------------------------
    # Export
    # ----------------------------------------------------------

    def _on_export(self, mode: str) -> None:
        if self.stack is None:
            QMessageBox.warning(self, tr("書き出し"), tr("先に画像を読み込んでください。"))
            return
        if self._export_thread is not None:
            QMessageBox.warning(
                self,
                tr("書き出し"),
                tr(
                    "別の書き出し処理を実行中です。\n"
                    "進行中の処理を完了または中止してから、もう一度実行してください。"
                ),
            )
            return
        if self._preview_worker is not None:
            QMessageBox.warning(
                self,
                tr("書き出し"),
                tr("プレビュー処理が完了してから書き出してください。"),
            )
            return
        # A TIFF export with 16-bit integer / fixed OD encoding stops before
        # any destination is chosen when settings, background, codec, or range
        # rule it out.
        f_start, f_end = self.preview.export_frame_range()
        try:
            resolve_frame_indices(int(self.stack.n_frames), f_start, f_end)
        except ValueError:
            QMessageBox.warning(
                self,
                tr("書き出し"),
                frame_range_message(f_start, f_end, int(self.stack.n_frames)),
            )
            return
        if mode in ("tiff", "both", "tiff_folder"):
            refusal = self._integer_output_refusal()
            if refusal is not None:
                QMessageBox.warning(self, tr("書き出し"), refusal)
                return
        try:
            for step in self.pipeline_panel.pipeline.steps:
                if isinstance(step, OpticalDensityStep) and step.enabled:
                    step.background_snapshot(force_reload=True)
        except Exception as exc:
            logger.info("OD background check failed before export: %s", exc)
            QMessageBox.warning(
                self,
                tr("書き出し"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return

        # Decide the output path(s)
        out_tiff: Optional[Path] = None
        out_avi: Optional[Path] = None
        out_tiff_folder: Optional[Path] = None
        if mode in ("tiff", "both"):
            p, _ = QFileDialog.getSaveFileName(
                self,
                tr("TIFF として保存"),
                save_locations.start_path("processed_images"),
                tr("TIFF画像 (*.tif *.tiff)"),
            )
            if not p:
                return
            save_locations.remember("processed_images", p)
            out_tiff = Path(p)
        if mode == "tiff_folder":
            d = QFileDialog.getExistingDirectory(
                self,
                tr("TIFFの出力先を選択（空または置換可能な連番TIFFのみ）"),
                save_locations.start_path("processed_images"),
            )
            if not d:
                return
            save_locations.remember("processed_images", d)
            out_tiff_folder = Path(d)
            try:
                _validate_tiff_output_folder(out_tiff_folder)
            except _PreprocessExportValidationError as exc:
                QMessageBox.warning(self, tr("書き出し"), str(exc))
                return
            # Confirm if folder is non-empty (avoid mixing with old data)
            try:
                if any(out_tiff_folder.iterdir()):
                    res = QMessageBox.question(
                        self, tr("確認"),
                        tr(
                            "フォルダ {folder} は空ではありません。\n"
                            "既存の連番画像を完成した画像一式へ置き換えます。続行しますか？"
                        ).format(folder=out_tiff_folder),
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    if res != QMessageBox.Yes:
                        return
            except FileNotFoundError:
                pass
        if mode in ("avi", "both"):
            p, _ = QFileDialog.getSaveFileName(
                self,
                tr("8-bit AVI として保存"),
                save_locations.start_path("processed_images"),
                tr("AVI動画 (*.avi)"),
            )
            if not p:
                return
            save_locations.remember("processed_images", p)
            out_avi = Path(p)

        # The source is read during export; keep output paths separate.
        chosen_outputs = [
            path
            for path in (out_tiff, out_tiff_folder, out_avi)
            if path is not None
        ]
        source_text = str(getattr(self.stack, "source", "") or "")
        protected_inputs = [Path(source_text)] if source_text else []
        conflict = first_path_conflict(chosen_outputs, protected_inputs)
        if conflict is not None:
            QMessageBox.warning(
                self,
                tr("書き出し"),
                tr(
                    "出力先 {dest} が入力または他の出力 {src} と重なっています。\n"
                    "別の出力先を選んでください。"
                ).format(dest=conflict[0], src=conflict[1]),
            )
            return

        # A modal file/folder dialog runs a nested Qt event loop. A pending
        # preview can therefore start while the user is choosing destinations;
        # recheck ownership after all dialogs close before sharing ImageStack.
        if self._preview_worker is not None:
            QMessageBox.warning(
                self,
                tr("書き出し"),
                tr("プレビュー処理が完了してから書き出してください。"),
            )
            return
        if self._export_thread is not None:
            return

        if self._preview_timer.isActive():
            self._preview_timer.stop()
            self._preview_stale = True

        # Resolve ref_slice
        ref_idx = 0
        for s in self.pipeline_panel.pipeline.steps:
            if isinstance(s, BCAdjustStep) and s.enabled:
                ref_idx = int(s.ref_slice)
                break

        # Start with indeterminate progress; measurement/frame callbacks provide totals.
        # The Cancel button requests cooperative cancellation.
        progress = QProgressDialog(tr("書き出し中…"), tr("処理を中止"), 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        # Hiding is left to thread.finished -> progress.close.  With the Qt
        # defaults the dialog resets and hides as soon as a measurement phase
        # reports its last sample (value == maximum), well before the export ends.
        progress.setAutoReset(False)
        progress.setAutoClose(False)
        progress.setMinimumDuration(0)

        thread = ExportThread(
            pipeline=self.pipeline_panel.pipeline,
            stack=self.stack,                # Pass the ImageStack as-is (streaming)
            ref_slice=ref_idx,
            mode=mode,
            out_tiff=out_tiff,
            out_avi=out_avi,
            out_tiff_folder=out_tiff_folder,
            frame_start_1based=f_start,
            frame_end_1based=f_end,
        )

        # Cancel button -> raise the thread's cancel flag
        progress.canceled.connect(thread.cancel)

        thread.pipeline_progress.connect(
            lambda cur, total, name: progress.setLabelText(name)
        )

        _measure_phase_labels = {
            "fixed_pattern": tr("固定パターン測定"),
            "clahe_range": tr("局所コントラスト調整の輝度範囲を測定"),
        }

        def _on_measure_progress(phase: str, cur: int, total: int) -> None:
            label = _measure_phase_labels.get(phase, phase)
            if total > 0:
                progress.setRange(0, total)
                progress.setValue(cur)
            progress.setLabelText(f"{label} {cur}/{total}")

        thread.measure_progress.connect(_on_measure_progress)

        def _on_frame_progress(cur: int, total: int) -> None:
            progress.setRange(0, max(1, total))
            progress.setValue(cur)
            progress.setLabelText(
                tr("画像を書き出し中: {cur}/{total}").format(
                    cur=cur, total=total
                )
            )

        thread.frame_progress.connect(_on_frame_progress)
        thread.done.connect(self._on_export_done)
        thread.failed.connect(self._on_export_failed)
        thread.cancelled.connect(self._on_export_cancelled)
        thread.finished.connect(progress.close)
        thread.finished.connect(self._on_export_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._export_thread = thread
        progress.show()
        thread.start()

    def _integer_output_refusal(self) -> Optional[str]:
        """Return why 16-bit integer / fixed OD export cannot start, or None."""
        pipeline = self.pipeline_panel.pipeline
        try:
            resolve_fixed_uint16_plan(pipeline, require_codec=True)
        except Exception as exc:
            logger.info("Fixed 16-bit OD export refused: %s", exc)
            return user_error_message(exc, context=ERROR_LOAD_SETTINGS)
        if not integer_output_requested(pipeline):
            return None
        try:
            check_static_conditions(pipeline)
            if self._input_format is not None:
                check_input_format(*self._input_format, frame_index=0)
        except Exception as exc:
            logger.info("16-bit integer export refused: %s", exc)
            # An unreadable background file gets the file-content guidance.
            return user_error_message(exc, context=ERROR_LOAD_SETTINGS)
        return None

    def _on_export_done(self, wrote: str, ctx: dict) -> None:
        if self._preview_closing:
            return
        self.statusBar().showMessage(
            tr("書き出し完了: {wrote}").format(wrote=wrote), 8000
        )
        lines = [tr("出力: {wrote}").format(wrote=wrote)]
        fixed_record = ctx.get("_fixed_uint16_output") if isinstance(ctx, dict) else None
        if fixed_record:
            off = fixed_record.get("offset")
            sc = fixed_record.get("scale")
            n_out = int(fixed_record.get("n_frames_written", 0))
            off_s = str(int(off)) if off is not None and float(off).is_integer() else str(off)
            sc_s = str(int(sc)) if sc is not None and float(sc).is_integer() else str(sc)
            lines.append(
                tr("保存形式: 固定16 bit OD（Q = rint({off} + {sc} × S), {n} 枚）").format(
                    off=off_s, sc=sc_s, n=n_out
                )
            )
        record = ctx.get("_integer_output") if isinstance(ctx, dict) else None
        if record:
            lines.extend(integer_output_done_lines(record))
        QMessageBox.information(self, tr("書き出し完了"), "\n".join(lines))

    def _on_export_failed(self, msg: str) -> None:
        if self._preview_closing:
            return
        QMessageBox.critical(self, tr("書き出し失敗"), msg)

    def _on_export_cancelled(self) -> None:
        if self._preview_closing:
            return
        msg = tr(
            "書き出しを中断しました。不完全な出力は破棄し、既存の保存先は変更していません。"
        )
        self.statusBar().showMessage(msg, 8000)
        QMessageBox.information(self, tr("書き出し中断"), msg)

    def _on_export_thread_finished(
        self, worker: Optional[ExportThread] = None
    ) -> None:
        """Release the finished export owner without racing a later export."""
        finished_worker = worker if worker is not None else self.sender()
        if finished_worker is not self._export_thread:
            return
        self._export_thread = None
        if not self._preview_closing and self._preview_stale:
            self._preview_timer.stop()
            self._start_preview_worker()

    # ----------------------------------------------------------
    # Batch
    # ----------------------------------------------------------

    def _on_batch(self) -> None:
        """Open the batch dialog using the current pipeline (non-modal).

        Keep one dialog per window: closeEvent() checks only the tracked
        dialog, so a visible or running one is raised instead of replaced.
        """
        existing = getattr(self, "_batch_dialog", None)
        if existing is not None:
            try:
                in_use = existing.isVisible() or existing.is_running()
            except RuntimeError:
                # Qt already destroyed the dialog; drop the stale reference.
                existing = None
                in_use = False
            if in_use:
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            # A closed, idle dialog is replaced so each opening starts fresh.
            if existing is not None:
                existing.deleteLater()
            self._batch_dialog = None

        if not self.pipeline_panel.pipeline.steps:
            QMessageBox.warning(
                self,
                tr("一括処理"),
                tr("パイプラインが空です。先にステップを設定してください。"),
            )
            return
        # Launch non-modally with this window as the parent
        dlg = BatchDialog(
            self.pipeline_panel.pipeline,
            parent=self,
            pipeline_provider=lambda: self.pipeline_panel.pipeline,
        )
        # The dialog lists and applies this window's settings as they change.
        self.pipeline_panel.pipeline_changed.connect(dlg.refresh_from_main_window)
        dlg.setModal(False)
        dlg.show()
        # Retain the dialog reference for closeEvent().
        self._batch_dialog = dlg
