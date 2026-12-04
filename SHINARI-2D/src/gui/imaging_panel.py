"""Sidebar controls for image preprocessing before DIC analysis.

The panel edits the preprocessing pipeline and synchronizes it with the preview
window. ``aip`` in internal names refers to image preprocessing.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.core import imaging
from src.core.dic_engine import INTENSITY_STAGE_NONE
from src.core.io_handler import atomic_write_text
from src.gui import save_locations, theme
from src.gui.user_errors import (
    GENERAL as ERROR_GENERAL,
    LOAD_SETTINGS as ERROR_LOAD_SETTINGS,
    SAVE_FILE as ERROR_SAVE_FILE,
    user_error_message,
)
from src.i18n import tr

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# ［16 bit整数で保存］ of the I0 correction
# ------------------------------------------------------------------

# (path, modification time) -> (dtype, channels) of the first image, or None.
_INPUT_FORMAT_CACHE: Dict[Tuple[str, int], Optional[Tuple[Any, int]]] = {}


def imaging_input_format(source: Optional[Path]) -> Optional[Tuple[Any, int]]:
    """Return (dtype, channels) of the first image of an image-processing input.

    The reader that processing uses decides, so the settings panel warns
    exactly when processing would stop. None means no input or a source that
    could not be read; the panel then shows no input-type warning.
    """
    if source is None:
        return None
    path = Path(source)
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key in _INPUT_FORMAT_CACHE:
        return _INPUT_FORMAT_CACHE[key]
    try:
        from src.preprocess.stack_io import ImageStack

        stack = ImageStack.from_path(path)
        try:
            input_format: Optional[Tuple[Any, int]] = stack.frame_format(0)
        finally:
            stack.close()
    except Exception:
        logger.debug("Could not read the first image type of %s", path, exc_info=True)
        input_format = None
    if len(_INPUT_FORMAT_CACHE) >= 16:
        _INPUT_FORMAT_CACHE.clear()
    _INPUT_FORMAT_CACHE[key] = input_format
    return input_format


def imaging_unrecoverable_pixels_notice(
    record: Optional[Mapping[str, Any]], n_frames: int,
) -> str:
    """The analysis notice for processed images saved with unrestorable pixels, or "".

    ``record`` holds the 16-bit fields of the image-processing cache's
    manifest (``ImagingResult.integer_output``); None means float32.
    """
    if not record:
        return ""
    # Loaded here, like the editor itself: the processing steps load with it.
    from src.preprocess.integer_output import unrecoverable_pixels

    count = unrecoverable_pixels(record, n_frames)
    if count <= 0:
        return ""
    return tr("画像処理の保存で、元の値に戻せない画素が {n} 個ありました。").format(n=count)


# ------------------------------------------------------------------
# Worker thread
# ------------------------------------------------------------------

def record_input_intensity_conversion(
    preset: Dict[str, Any], loader: object, *, plan=None,
    engine_offset: float = 0.0, engine_scale: float = 1.0,
    engine_stage: str = INTENSITY_STAGE_NONE,
    bright_outlier_scan=None,
) -> None:
    """Store only conversion metadata measured by this analysis loader."""
    getter = getattr(loader, "analysis_input_metadata", None)
    if plan is not None and callable(getter):
        metadata = copy.deepcopy(getter(mode=plan.mode, reason_codes=plan.reason_codes))
        metadata["engine_intensity_offset"] = float(engine_offset)
        metadata["engine_intensity_scale"] = float(engine_scale)
        metadata["engine_intensity_stage"] = str(engine_stage)
        metadata["bright_outlier_scan"] = copy.deepcopy(bright_outlier_scan)
        preset["input_intensity_conversion"] = metadata
        return
    getter = getattr(loader, "high_bit_display_metadata", None)
    metadata = getter() if callable(getter) else None
    preset.pop("input_intensity_conversion", None)
    if metadata is not None:
        preset["input_intensity_conversion"] = copy.deepcopy(metadata)


class ImagingThread(QThread):
    """Run the integrated preprocessing stage on a separate thread.

    signals:
        progress(int, int): (frames processed, total frames)
        status(str): phase display text
        finished_result(object): ``imaging.ImagingResult``
    """

    progress = Signal(int, int)
    status = Signal(str)
    finished_result = Signal(object)

    def __init__(
        self,
        source: Path,
        pipeline_json: str,
        out_dir: Optional[Path] = None,
        use_cache: bool = True,
        validation_sources: tuple[Path, ...] = (),
    ) -> None:
        super().__init__()
        self._source = Path(source)
        self._pipeline_json = pipeline_json
        self._out_dir = out_dir
        self._use_cache = use_cache
        self._validation_sources = validation_sources
        self._cancel = False

    def stop(self) -> None:
        """Request cancellation through the preprocessing callback."""
        self._cancel = True

    def run(self) -> None:  # type: ignore[override]
        try:
            self.status.emit(tr("処理済み画像の内容を確認中…"))
            for source in self._validation_sources:
                imaging.resolve_imaging_input(source, self._pipeline_json, cancel=lambda: self._cancel)
            source, already_processed = imaging.resolve_imaging_input(
                self._source, self._pipeline_json, cancel=lambda: self._cancel)
            imaging._check_cancel(lambda: self._cancel)
            if already_processed:
                manifest = imaging.read_manifest(source) or {}
                result = imaging.ImagingResult(ok=True, out_dir=source,
                    n_frames=int(manifest.get("n_frames", 0)), from_cache=True,
                    integer_output=imaging.integer_output_from_manifest(manifest))
            else:
                result = imaging.run_imaging(
                    source, self._pipeline_json, self._out_dir,
                    use_cache=self._use_cache, cancel=lambda: self._cancel,
                    progress_cb=lambda cur, total: self.progress.emit(int(cur), int(total)),
                    status_cb=self.status.emit)
        except imaging.ImagingCancelledError:
            result = imaging.ImagingResult(ok=False, cancelled=True,
                message=tr("画像処理をキャンセルしました。"))
        except Exception as exc:
            logger.exception("Integrated preprocessing validation failed")
            result = imaging.ImagingResult(ok=False, error=exc, message=str(exc))
        self.finished_result.emit(result)


# ------------------------------------------------------------------
# The panel itself
# ------------------------------------------------------------------

class ImagingPanel(QWidget):
    """The content of the sidebar "Image processing" tab.

    Parameters
    ----------
    source_path_provider
        A callback that returns the path of the input source currently loaded
        into SHINARI-2D (None if nothing is loaded). Used to auto-load the preview
        when the image-processing window is launched.
    """

    pipeline_changed = Signal()

    def __init__(
        self,
        source_path_provider: Optional[Callable[[], Optional[Path]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._source_path_provider = source_path_provider
        self._aip_window = None  # launched image-processing window (single instance)
        # If the initial pipeline transfer fails, ignore the editor's close
        # payload until an edit in that window has synchronized successfully.
        self._aip_pipeline_handoff_failed = False
        self._syncing_aip_pipeline = False
        self._settings_locked = False
        self._pipeline_panel = None  # integrated PipelinePanel, if import succeeds
        self._aip_error: Optional[str] = None
        self._build_ui()

    # ------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # --- Enable group ---
        grp_enable = QGroupBox(tr("解析前の画像処理"))
        lay_enable = QVBoxLayout(grp_enable)
        self._chk_enabled = QCheckBox(tr("解析前に画像処理を実行"))
        self._chk_enabled.setToolTip(
            tr("有効な処理を解析前に適用します。元画像は変更しません。\n"
               "同じ入力と設定の処理済み画像があれば、解析に再利用します。")
        )
        self._chk_enabled.toggled.connect(lambda _b: self.pipeline_changed.emit())
        lay_enable.addWidget(self._chk_enabled)
        root.addWidget(grp_enable)

        # --- Pipeline editing (integrated PipelinePanel) ---
        grp_pipe = QGroupBox(tr("処理内容"))
        lay_pipe = QVBoxLayout(grp_pipe)

        try:
            from src.gui.preprocess.pipeline_panel import PipelinePanel

            # The enclosing group already supplies the processing-step heading.
            self._pipeline_panel = PipelinePanel(show_title=False)
            self._pipeline_panel.pipeline_changed.connect(self._on_pipeline_edited)
            # The sidebar has no preview image, so a ROI drag-selection
            # request is routed to the full image-processing screen instead.
            self._pipeline_panel.bc_roi_pick_requested.connect(self._on_roi_pick_requested)
            self._pipeline_panel.fp_roi_pick_requested.connect(self._on_roi_pick_requested)
            self._pipeline_panel.setMinimumHeight(320)
            lay_pipe.addWidget(self._pipeline_panel)
            # Start with no processing steps. A saved preset is loaded
            # only when the user selects it for their own images.
        except Exception as exc:  # keep SHINARI-2D itself launchable even if the preprocessing GUI is broken
            logger.exception("ImagingPanel: 前処理 GUI を読み込めません")
            self._aip_error = user_error_message(exc, context=ERROR_GENERAL)
            lbl = QLabel(
                tr("画像前処理モジュールを読み込めないため、画像処理機能は無効です。\n{msg}").format(msg=self._aip_error)
            )
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color: {theme.c('status_error')}; font-size: 11px;")
            lay_pipe.addWidget(lbl)
            self._chk_enabled.setEnabled(False)

        # Preset row
        row = QVBoxLayout()
        self._btn_preset_load = QPushButton(tr("プリセット読込…"))
        self._btn_preset_load.clicked.connect(self._on_load_preset)
        row.addWidget(self._btn_preset_load)
        self._btn_preset_save = QPushButton(tr("保存…"))
        self._btn_preset_save.clicked.connect(self._on_save_preset)
        row.addWidget(self._btn_preset_save)
        self._btn_builtin = QToolButton()
        self._btn_builtin.setText(tr("保存済み ▾"))
        self._btn_builtin.setToolTip(tr(
            "一覧から保存済みの画像処理設定を選んで読み込みます。"
        ))
        self._btn_builtin.setPopupMode(QToolButton.InstantPopup)
        self._builtin_menu = QMenu(self._btn_builtin)
        self._btn_builtin.setMenu(self._builtin_menu)
        self._rebuild_builtin_menu()
        # Rescan on every opening: presets saved from the image-processing
        # window or from another tab appear without restarting.
        self._builtin_menu.aboutToShow.connect(self._rebuild_builtin_menu)
        # Always place the button so the sidebar layout does not depend on whether
        # presets exist. Without presets its menu says that none are available.
        row.addWidget(self._btn_builtin)
        row.addStretch(1)
        lay_pipe.addLayout(row)
        root.addWidget(grp_pipe, stretch=1)

        # --- Full editor window ---
        grp_launch = QGroupBox(tr("画像処理画面"))
        lay_launch = QVBoxLayout(grp_launch)
        self._btn_launch = QPushButton(tr("画像処理画面を起動…"))
        self._btn_launch.setObjectName("PrimaryButton")
        self._btn_launch.setToolTip(
            tr("プレビュー、ヒストグラム、範囲選択を備えた画像処理画面を開きます。\n"
               "処理内容の変更は、このタブにも反映されます。")
        )
        self._btn_launch.clicked.connect(self.launch_aip_window)
        lay_launch.addWidget(self._btn_launch)
        self._lbl_status = QLabel(tr("未実行"))
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        lay_launch.addWidget(self._lbl_status)
        root.addWidget(grp_launch)

        if self._pipeline_panel is None:
            for w in (self._btn_preset_load, self._btn_preset_save,
                      self._btn_builtin, self._btn_launch):
                w.setEnabled(False)

        root.addStretch(0)

    # ------------------------------------------------------------
    # Public API (used from app_window)
    # ------------------------------------------------------------

    def aip_available(self) -> bool:
        return self._pipeline_panel is not None

    def stage_enabled(self) -> bool:
        """Whether preprocessing is available and enabled for analysis."""
        return self.aip_available() and self._chk_enabled.isChecked()

    def set_settings_locked(self, locked: bool) -> None:
        """Stop every change to these settings, here and in the open window.

        The panel is not disabled as a whole: the step list has a scroll area
        of its own, and the lower steps could not be read if it stopped working.
        Opening the window and saving a preset stay available because neither
        changes a setting: the window opens with its editing held, and a preset
        records the steps the run is using.
        """
        locked = bool(locked)
        if locked == self._settings_locked:
            return
        self._settings_locked = locked
        if self._pipeline_panel is None:  # These controls are already off for good.
            return
        for control in (self._chk_enabled, self._btn_preset_load, self._btn_builtin):
            control.setEnabled(not locked)
        self._pipeline_panel.set_editing_locked(locked)
        if self._aip_window is not None:
            self._aip_window.set_pipeline_locked(locked)

    def set_stage_enabled(self, on: bool) -> None:
        # Allow disabling even while the controls are temporarily locked.
        if not on or self._chk_enabled.isEnabled():
            self._chk_enabled.setChecked(bool(on))

    def pipeline_json(self) -> str:
        """Return pipeline JSON, using an empty step list if the editor is unavailable."""
        if self._pipeline_panel is None:
            return json.dumps({"schema_version": "1.0", "steps": []})
        return self._pipeline_panel.pipeline.to_json()

    def set_pipeline_json(self, pipeline_json: str) -> bool:
        """Set the pipeline from JSON. Returns True on success."""
        if self._pipeline_panel is None:
            return False
        try:
            pipeline = imaging.load_pipeline_from_json(pipeline_json)
            self._pipeline_panel.set_pipeline(pipeline)
        except Exception:
            logger.exception("ImagingPanel: パイプライン JSON の適用に失敗")
            self.set_stage_enabled(False)
            return False
        return True

    def has_enabled_steps(self) -> bool:
        return imaging.has_enabled_steps(self.pipeline_json())

    def set_input_format(self, input_format: Optional[Tuple[Any, int]]) -> None:
        """Pass (dtype, channels) of the open input's first image to the step editors.

        None (no input) shows no input-type warning for ［16 bit整数で保存］.
        """
        if self._pipeline_panel is not None:
            self._pipeline_panel.set_input_format(input_format)

    def set_status_text(self, text: str) -> None:
        self._lbl_status.setText(text)

    def preset_state(self) -> Dict[str, Any]:
        """The dict saved into a SHINARI-2D preset / project."""
        try:
            pipeline = json.loads(self.pipeline_json())
        except ValueError:
            pipeline = {"schema_version": "1.0", "steps": []}
        return {"enabled": self.stage_enabled(), "pipeline": pipeline}

    def apply_preset_state(self, d: Optional[Dict[str, Any]]) -> bool:
        """Restore saved preprocessing settings; disable preprocessing on failure."""
        failure_message = tr(
            "画像処理設定を復元できなかったため、画像処理は無効にしました。\n"
            "互換性のあるプリセットを読み込み直してから再実行してください。"
        )
        if not isinstance(d, dict) or self._pipeline_panel is None:
            self.set_stage_enabled(False)
            self.set_status_text(failure_message.replace("\n", " "))
            return False
        # Turn the old pipeline off before touching the candidate. Success is
        # the only route that may restore the saved enabled state.
        self.set_stage_enabled(False)
        enabled_value = d.get("enabled", False)
        if not isinstance(enabled_value, bool):
            self.set_status_text(failure_message.replace("\n", " "))
            return False
        enabled = enabled_value
        pipe = d.get("pipeline")
        # Older disabled states may not contain a pipeline. They are safe: the
        # preprocessing stage remains OFF and no stale pipeline can execute.
        if pipe is None and not enabled:
            self.set_stage_enabled(False)
            return True
        if not isinstance(pipe, dict) or not self.set_pipeline_json(
            json.dumps(pipe, ensure_ascii=False)
        ):
            self.set_stage_enabled(False)
            self.set_status_text(failure_message.replace("\n", " "))
            return False
        self.set_stage_enabled(enabled)
        return True

    # ------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------

    def _presets_dir(self) -> Path:
        return imaging.PRESETS_DIR


    def _rebuild_builtin_menu(self) -> None:
        self._builtin_menu.clear()
        preset_files = save_locations.image_preset_files(self._presets_dir())
        if not preset_files:
            act = self._builtin_menu.addAction(tr("(プリセットなし)"))
            act.setEnabled(False)
            return
        for f in preset_files:
            act = self._builtin_menu.addAction(f.stem)
            act.triggered.connect(lambda _checked=False, p=f: self._load_preset_file(p))

    def _load_preset_file(self, path: Path) -> None:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except Exception as exc:
            logger.exception("Failed to read imaging preset")
            QMessageBox.critical(
                self,
                tr("プリセット読込エラー"),
                user_error_message(exc, context=ERROR_LOAD_SETTINGS),
            )
            return
        # The Presets folder also holds analysis presets. Without this check
        # one would replace the steps with an empty list and report success.
        if not save_locations.is_image_preset_text(text):
            QMessageBox.warning(
                self,
                tr("プリセット読込エラー"),
                tr("このファイルは画像処理プリセットではないため、読み込みませんでした。\n"
                   "解析プリセットは［実行］タブの［プリセット読込］で読み込みます。"),
            )
            return
        if not self.set_pipeline_json(text):
            QMessageBox.critical(
                self,
                tr("プリセット読込エラー"),
                user_error_message(ValueError(), context=ERROR_LOAD_SETTINGS),
            )
            return
        self.set_status_text(tr('プリセット読込: {name}').format(name=Path(path).name))

    def _on_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("画像処理プリセットを読込"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json);;すべてのファイル (*)")
        )
        if path:
            self._load_preset_file(Path(path))

    def _on_save_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, tr("画像処理プリセットを保存"),
            save_locations.start_path("presets"),
            tr("JSONファイル (*.json)")
        )
        if not path:
            return
        try:
            atomic_write_text(path, self.pipeline_json())
        except Exception as exc:
            logger.exception("Failed to save imaging preset")
            QMessageBox.critical(
                self,
                tr("プリセット保存エラー"),
                user_error_message(exc, context=ERROR_SAVE_FILE),
            )
            return
        save_locations.remember("presets", path)
        # A preset saved into the Presets folder appears in the Saved menu.
        self._rebuild_builtin_menu()
        self.set_status_text(tr('プリセット保存: {name}').format(name=Path(path).name))

    # ------------------------------------------------------------
    # Full image-processing window
    # ------------------------------------------------------------

    def launch_aip_window(self) -> None:
        """Open one image-processing window and synchronize its pipeline with this panel."""
        if self._pipeline_panel is None:
            QMessageBox.warning(self, tr("画像処理"),
                                tr("画像前処理モジュールを読み込めません。"))
            return
        if self._aip_window is not None:
            # Restore a minimized existing window before activating it.
            if self._aip_window.isMinimized():
                self._aip_window.showNormal()
            self._aip_window.raise_()
            self._aip_window.activateWindow()
            return
        try:
            win = _create_aip_window()
        except Exception as exc:
            logger.exception("Failed to launch the image-processing window")
            QMessageBox.critical(
                self,
                tr("画像処理"),
                user_error_message(exc, context=ERROR_GENERAL),
            )
            return

        handoff_failed = False
        pipeline_handoff_failed = False

        # Apply SHINARI-2D's current theme (QSS) to unify the look
        try:
            from src.gui.styles import get_app_style
            win.setStyleSheet(get_app_style())
        except Exception:
            pass
        # Apply the current theme colors to the histogram and preview.
        try:
            win.histogram.set_theme_colors(
                bg=theme.c("bg_pressed"), border=theme.c("border"),
                empty_text=theme.c("text_disabled"), label=theme.c("text_tab"))
        except Exception:
            logger.debug("画像処理ヒストグラムへのテーマ注入をスキップ", exc_info=True)
        try:
            win.preview.set_frame_colors(
                bg=theme.c("viewport_bg"), border=theme.c("border"))
        except Exception:
            logger.debug("画像処理プレビューへのテーマ注入をスキップ", exc_info=True)

        # Pass along the current pipeline (a deep copy via JSON)
        try:
            pipeline = imaging.load_pipeline_from_json(self.pipeline_json())
            win.pipeline_panel.set_pipeline(pipeline)
        except Exception:
            logger.exception("画像処理画面へのパイプライン引き渡しに失敗")
            handoff_failed = True
            pipeline_handoff_failed = True

        # If SHINARI-2D already has a source loaded, auto-load it into the preview
        src_path = None
        if self._source_path_provider is not None:
            try:
                src_path = self._source_path_provider()
            except Exception:
                logger.exception("画像処理画面へ渡す入力を取得できません")
                handoff_failed = True
                src_path = None
        if src_path:
            try:
                win._load_source(str(src_path))
            except Exception:
                logger.exception("画像処理画面へのソース読込に失敗")
                handoff_failed = True

        self._aip_window = win
        self._aip_pipeline_handoff_failed = pipeline_handoff_failed
        win.pipeline_panel.pipeline_changed.connect(self._sync_pipeline_from_aip)
        win.window_closed.connect(self._on_aip_window_closed)
        if self._settings_locked:
            win.set_pipeline_locked(True)
        win.show()
        if handoff_failed:
            message = tr(
                "現在の画像処理設定または入力を引き継げませんでした。\n"
                "画像処理画面で設定と入力を読み込み直してください。"
            )
            self.set_status_text(message.replace("\n", " "))
            QMessageBox.warning(self, tr("画像処理"), message)

    def _show_aip_sync_failure(self) -> None:
        message = tr(
            "画像処理画面と現在の設定を同期できませんでした。\n"
            "画像処理画面を閉じる前に、プリセットとして保存してください。"
        )
        self.set_status_text(message.replace("\n", " "))
        win = self._aip_window
        if win is not None:
            try:
                win.statusBar().showMessage(message.replace("\n", " "), 12000)
            except Exception:
                logger.debug("画像処理画面へ同期警告を表示できません", exc_info=True)

    def _sync_pipeline_from_aip(self) -> None:
        """Mirror an edit from the full editor into the embedded sidebar."""
        if self._syncing_aip_pipeline or self._aip_window is None:
            return
        if self._settings_locked:
            # The window's editing controls are off, so only something already
            # under way, such as an open preset dialog, can reach this point.
            self._push_pipeline_to_aip()
            return
        try:
            payload = self._aip_window.pipeline_panel.pipeline.to_json()
        except Exception:
            logger.warning("画像処理画面からのパイプライン同期に失敗", exc_info=True)
            self._show_aip_sync_failure()
            return
        self._syncing_aip_pipeline = True
        try:
            if self.set_pipeline_json(payload):
                self._aip_pipeline_handoff_failed = False
            else:
                self._show_aip_sync_failure()
        finally:
            self._syncing_aip_pipeline = False

    def _on_aip_window_closed(self, pipeline_json: str) -> None:
        """Sync the edited pipeline back when the image-processing screen closes."""
        if (
            not self._syncing_aip_pipeline
            and not self._aip_pipeline_handoff_failed
            and not self._settings_locked
            and self._pipeline_panel is not None
            and pipeline_json
        ):
            self._syncing_aip_pipeline = True
            try:
                if self.set_pipeline_json(pipeline_json):
                    self.set_status_text(tr("画像処理画面の編集内容を反映しました。"))
                else:
                    message = tr(
                        "画像処理画面の編集内容を反映できませんでした。\n"
                        "保存したプリセットを読み込み直してください。"
                    )
                    self.set_status_text(message.replace("\n", " "))
                    QMessageBox.warning(self, tr("画像処理"), message)
            finally:
                self._syncing_aip_pipeline = False
        self._aip_window = None
        self._aip_pipeline_handoff_failed = False

    def _push_pipeline_to_aip(self) -> None:
        """Show this panel's pipeline in the open image-processing window."""
        if self._syncing_aip_pipeline or self._aip_window is None:
            return
        self._syncing_aip_pipeline = True
        try:
            pipeline = imaging.load_pipeline_from_json(self.pipeline_json())
            self._aip_window.pipeline_panel.set_pipeline(pipeline)
        except Exception:
            logger.warning("画像処理サイドバーからのパイプライン同期に失敗", exc_info=True)
            self._show_aip_sync_failure()
        finally:
            self._syncing_aip_pipeline = False

    def _on_pipeline_edited(self) -> None:
        # Sidebar edits are mirrored immediately as well.  Without two-way
        # synchronization, closing the full editor could restore its stale
        # snapshot over a newer sidebar edit.
        self._push_pipeline_to_aip()
        self.pipeline_changed.emit()

    def _on_roi_pick_requested(self, _editor: object) -> None:
        """Offer the image-processing window for selecting an image region."""
        ret = QMessageBox.question(
            self, tr("範囲（ROI）の選択"),
            tr("範囲（ROI）のドラッグ選択は画像処理画面で行います。\n画像処理画面を起動しますか？"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if ret == QMessageBox.Yes:
            self.launch_aip_window()


# ------------------------------------------------------------------
# Integrated image-processing MainWindow subclass (adds close-sync)
# ------------------------------------------------------------------

_AipWindowClass = None


def _create_aip_window():
    """Lazily create and instantiate the image-processing MainWindow subclass."""
    global _AipWindowClass
    if _AipWindowClass is None:
        from src.gui.preprocess.main_window import MainWindow as _AipMainWindow

        class Shinari2DAipWindow(_AipMainWindow):
            """Image-processing window that reports edited pipeline JSON on close."""

            window_closed = Signal(str)

            def closeEvent(self, event) -> None:  # type: ignore[override]
                # The base class may reject the close while an export still
                # owns its QThread/writers.  Keep the panel's owner reference
                # and pipeline connection until the close is actually accepted.
                super().closeEvent(event)
                if not event.isAccepted():
                    return
                try:
                    payload = self.pipeline_panel.pipeline.to_json()
                except Exception:
                    payload = ""
                self.window_closed.emit(payload)

        _AipWindowClass = Shinari2DAipWindow
    return _AipWindowClass()
