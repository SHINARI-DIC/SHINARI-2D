"""Edit an ordered list of preprocessing steps.

The panel adds and removes steps; individual editors report parameter changes
and region-of-interest (ROI) selection requests through signals. After every
change the panel checks whether the I0 correction's ［16 bit整数で保存］ can be
used and shows the result in the I0 correction editors.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.preprocess.integer_output import (
    IntegerOutputUnavailableError,
    check_input_format,
    check_step_combination,
    scale_for_background,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedUint16EncodingStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OpticalDensityStep,
    OutlierRemovalStep,
    SpatialSelfBackgroundStep,
    TemporalAverageStep,
    TemporalSpikeRemovalStep,
)
from src.preprocess.steps.base import FixedUint16CombinationError
from src.preprocess.steps.fixed_uint16_encoding import resolve_fixed_uint16_plan
from src.i18n import tr
from src.gui.preprocess.step_panel import (
    BCAdjustEditor,
    FixedPatternRemovalEditor,
    FixedUint16EncodingEditor,
    I0CorrectionEditor,
    IntegerOutputUiState,
    StepEditor,
    TemporalSpikeRemovalEditor,
    integer_output_warning,
    make_editor,
)

logger = logging.getLogger(__name__)


# Keep the fixed-pattern editor for previously saved pipelines,
# but exclude that method from the addition menu.
_STEP_ADD_LABELS = {
    "I0 補正": lambda: I0CorrectionStep(),
    "光学濃度（OD）": lambda: OpticalDensityStep(),
    "対数変換 (Beer-Lambert)": lambda: LogTransformStep(),
    "外れ値除去": lambda: OutlierRemovalStep(),
    "時間方向外れ値除去": lambda: TemporalSpikeRemovalStep(),
    "時間方向平均": lambda: TemporalAverageStep(),
    "ガウシアンブラー": lambda: GaussianBlurStep(),
    "ガウシアンブラー減算": lambda: SpatialSelfBackgroundStep(),
    "局所コントラスト調整": lambda: CLAHEStep(),
    "固定スケール16 bit OD保存": lambda: FixedUint16EncodingStep(),
    "表示輝度範囲の測定": lambda: BCAdjustStep(),
}


class PipelinePanel(QWidget):
    """Panel that visualizes and edits a ProcessingPipeline."""

    pipeline_changed = Signal()
    # BC is the brightness/contrast compatibility name; the GUI measures a display range.
    bc_roi_pick_requested = Signal(object)  # Passes the BCAdjustEditor instance
    # ROI selection request from FixedPatternRemovalEditor (same object argument)
    fp_roi_pick_requested = Signal(object)

    def __init__(
        self, parent: Optional[QWidget] = None, *, show_title: bool = True
    ) -> None:
        super().__init__(parent)
        self.pipeline = ProcessingPipeline()
        self._editors: List[StepEditor] = []
        # (dtype, channels) of the open input's first image; None without an input.
        self._input_format: Optional[Tuple[Any, int]] = None
        # Omit the panel title when the parent provides a heading.
        self.show_title = show_title
        self._build_ui()
        self.pipeline_changed.connect(self._refresh_integer_output)
        self.pipeline_changed.connect(self._refresh_step_notes)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        if self.show_title:
            outer.addWidget(QLabel("<b>" + tr("処理パイプライン") + "</b>"))

        # Scrollable area showing the steps
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        # Keep horizontal scrolling disabled for the compact sidebar.
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._steps_container = QWidget()
        self._steps_layout = QVBoxLayout(self._steps_container)
        self._steps_layout.setContentsMargins(0, 0, 0, 0)
        self._steps_layout.setSpacing(2)
        self._steps_layout.addStretch(1)
        self._scroll.setWidget(self._steps_container)
        outer.addWidget(self._scroll, stretch=1)

        # Add UI
        add_row = QHBoxLayout()
        add_row.addWidget(QLabel(tr("追加:")))
        self._add_combo = QComboBox()
        # Allow the selector to shrink without sizing it to the longest label.
        self._add_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._add_combo.setMinimumContentsLength(6)
        # Use untranslated item data as the factory key in either language.
        for name in _STEP_ADD_LABELS:
            self._add_combo.addItem(tr(name), name)
        add_row.addWidget(self._add_combo, stretch=1)
        self._add_btn = QPushButton("+")
        self._add_btn.setMaximumWidth(32)
        # Use compact padding for the 32-pixel icon button.
        self._add_btn.setObjectName("IconButton")
        self._add_btn.clicked.connect(self._on_add_clicked)
        add_row.addWidget(self._add_btn)
        outer.addLayout(add_row)

    def set_editing_locked(self, locked: bool) -> None:
        """Stop every edit while the step list stays scrollable and readable."""
        self._steps_container.setEnabled(not locked)
        self._add_combo.setEnabled(not locked)
        self._add_btn.setEnabled(not locked)

    # ----------------------------------------------------------
    # Apply pipeline
    # ----------------------------------------------------------

    def set_pipeline(self, pipeline: ProcessingPipeline) -> None:
        """Edit the supplied model in this panel and emit pipeline_changed after changes."""
        self.pipeline = pipeline
        self._rebuild_editors()
        self.pipeline_changed.emit()

    def _rebuild_editors(self) -> None:
        # Remove existing editors
        for ed in self._editors:
            self._steps_layout.removeWidget(ed)
            ed.deleteLater()
        self._editors.clear()

        # Create new ones
        for step in self.pipeline.steps:
            ed = make_editor(step)
            self._connect_editor(ed)
            insert_at = self._steps_layout.count() - 1  # Before the trailing stretch
            self._steps_layout.insertWidget(insert_at, ed)
            self._editors.append(ed)

    def _connect_editor(self, ed: StepEditor) -> None:
        ed.params_changed.connect(self.pipeline_changed.emit)
        ed.enabled_changed.connect(lambda _b: self.pipeline_changed.emit())
        ed.remove_requested.connect(lambda e=ed: self._remove_editor(e))
        if isinstance(ed, BCAdjustEditor):
            ed.request_roi_pick.connect(lambda e=ed: self.bc_roi_pick_requested.emit(e))
        # The fixed pattern removal editor propagates ROI selection the same way
        if isinstance(ed, FixedPatternRemovalEditor):
            ed.request_roi_pick.connect(lambda e=ed: self.fp_roi_pick_requested.emit(e))

    # ----------------------------------------------------------

    def _on_add_clicked(self) -> None:
        key = self._add_combo.currentData()
        factory = _STEP_ADD_LABELS.get(key)
        if factory is None:
            return
        new_step = factory()
        index = self._insert_index_for(new_step)
        if index is None:
            self.pipeline.add_step(new_step)
            index = len(self._editors)
        else:
            self.pipeline.add_step(new_step, index)
        ed = make_editor(new_step)
        self._connect_editor(ed)
        # The layout holds the editors in step order followed by one stretch.
        self._steps_layout.insertWidget(index, ed)
        self._editors.insert(index, ed)
        self.pipeline_changed.emit()
        QTimer.singleShot(0, lambda e=ed: self._scroll_to_editor(e))

    def _insert_index_for(self, new_step) -> Optional[int]:
        """Return where a step added from the menu goes, or None for the end.

        Only ［表示輝度範囲の測定］ may follow the fixed 16-bit encoding, so
        any other step is inserted before the first encoding step.
        """
        if isinstance(new_step, (BCAdjustStep, FixedUint16EncodingStep)):
            return None
        for i, step in enumerate(self.pipeline.steps):
            if isinstance(step, FixedUint16EncodingStep):
                return i
        return None

    def _scroll_to_editor(self, ed: StepEditor) -> None:
        # The editor may have been removed before this deferred call ran.
        if ed not in self._editors:
            return
        try:
            self._scroll.ensureWidgetVisible(ed)
        except RuntimeError:
            logger.debug("Added step editor was deleted before scrolling", exc_info=True)

    def _remove_editor(self, ed: StepEditor) -> None:
        if ed not in self._editors:
            return
        idx = self._editors.index(ed)
        self.pipeline.remove_step(idx)
        self._editors.remove(ed)
        self._steps_layout.removeWidget(ed)
        ed.deleteLater()
        self.pipeline_changed.emit()

    # ----------------------------------------------------------

    def find_bc_editor(self) -> Optional[BCAdjustEditor]:
        """Return the first BCAdjustEditor (for updating the measurement display)."""
        for ed in self._editors:
            if isinstance(ed, BCAdjustEditor):
                return ed
        return None

    # ----------------------------------------------------------
    # ［16 bit整数で保存］ of the I0 correction
    # ----------------------------------------------------------

    def set_input_format(self, input_format: Optional[Tuple[Any, int]]) -> None:
        """Set the pixel type and channel count of the open input's first image.

        The window that holds the input calls this; None (no input) shows no
        warning about the input type.
        """
        self._input_format = (
            None if input_format is None
            else (input_format[0], int(input_format[1]))
        )
        self._refresh_integer_output()

    def _refresh_integer_output(self) -> None:
        fixed_msg = self._fixed_uint16_warning()
        for editor in self._editors:
            if isinstance(editor, I0CorrectionEditor):
                editor.set_integer_output_state(self._integer_output_state(editor))
            elif isinstance(editor, FixedUint16EncodingEditor):
                if editor.step.enabled:
                    editor.set_fixed_uint16_warning(fixed_msg)
                else:
                    editor.set_fixed_uint16_warning("")

    # Steps whose output values are much smaller than raw detector counts.
    _SMALL_VALUE_STEPS = ("optical_density", "log_transform", "i0_correction")

    def _refresh_step_notes(self) -> None:
        """Show the threshold note on temporal outlier removal after a small-value step."""
        small_values_before = False
        for editor in self._editors:
            step = editor.step
            if isinstance(editor, TemporalSpikeRemovalEditor):
                editor.set_placement_note(
                    bool(step.enabled)
                    and small_values_before
                    and float(step.base_offset) >= 1.0
                )
            if step.enabled and step.name in self._SMALL_VALUE_STEPS:
                small_values_before = True

    def _fixed_uint16_warning(self) -> str:
        try:
            resolve_fixed_uint16_plan(self.pipeline, require_codec=True)
            return ""
        except FixedUint16CombinationError as exc:
            if exc.reason == FixedUint16CombinationError.REASON_CONFLICT_I0_UINT16:
                return tr("I0 16 bit整数保存と併用できません")
            if exc.reason == FixedUint16CombinationError.REASON_OTHER_STEP_AFTER:
                return tr("後ろに［{step}］を置けません").format(
                    step=self._step_title(exc.conflict_step_name)
                )
            if exc.reason == FixedUint16CombinationError.REASON_MULTIPLE_FIXED:
                return tr("1 つのパイプラインに 1 つだけ有効にできます")
            if exc.reason == FixedUint16CombinationError.REASON_IMAGECODECS_UNAVAILABLE:
                return tr("圧縮TIFFに imagecodecs が必要です")
            return str(exc)

    def _integer_output_state(self, editor: I0CorrectionEditor) -> IntegerOutputUiState:
        """Grey out the option while it cannot apply, and name the cause while it is on."""
        step = editor.step
        if not step.enabled:
            # The option goes with its step: a disabled step writes float32.
            return IntegerOutputUiState(enabled=False)
        try:
            check_step_combination(self.pipeline)
            combination = None
        except IntegerOutputUnavailableError as exc:
            combination = exc
        if step.save_uint16 is not True:
            if combination is not None:
                # The tooltip names the cause only: the failure message would
                # also ask to turn off an option that is already off.
                return IntegerOutputUiState(
                    enabled=False,
                    tooltip=integer_output_warning(
                        combination.reason, self._step_title(combination.step_name)
                    ),
                )
            return IntegerOutputUiState()
        # The input type keeps the option usable: a preset can be used for
        # another input. Only the warning line names it.
        problem = (
            combination
            or self._background_problem(step)
            or self._input_problem()
        )
        if problem is None:
            return IntegerOutputUiState()
        return IntegerOutputUiState(
            warning=integer_output_warning(problem.reason, self._step_title(problem.step_name))
        )

    @staticmethod
    def _background_problem(step: I0CorrectionStep) -> Optional[IntegerOutputUnavailableError]:
        try:
            scale_for_background(step.background_max())
        except IntegerOutputUnavailableError as exc:
            return exc
        except Exception:
            # A missing or unreadable background has its own message when
            # processing starts; the option itself is not the cause.
            logger.debug("Background not checked for the 16-bit option", exc_info=True)
        return None

    def _input_problem(self) -> Optional[IntegerOutputUnavailableError]:
        if self._input_format is None:
            return None
        try:
            check_input_format(*self._input_format)
        except IntegerOutputUnavailableError as exc:
            return exc
        return None

    def _step_title(self, step_name: str) -> str:
        for editor in self._editors:
            if editor.step.enabled and editor.step.name == step_name:
                return editor.title()
        return step_name
