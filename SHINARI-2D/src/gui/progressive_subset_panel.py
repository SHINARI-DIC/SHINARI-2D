"""段階的サブセット縮小の設定画面。

研究モードの切替は詳細設定の表示だけを変え、解析設定値は保持する。
"""

from __future__ import annotations

import logging
from typing import Mapping, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.core.progressive_dic import ProgressiveSubsetConfig
from src.gui.user_errors import ANALYSIS, user_error_message
from src.gui.widgets import SnapSpinBox
from src.i18n import tr


logger = logging.getLogger(__name__)

# Each radius must exceed the one above it, so the maxima step up by 1 and a
# raised upper field always leaves room for the fields below it.
_RADIUS_MAXIMA = (198, 199, 200)


class ProgressiveSubsetPanel(QGroupBox):
    """測定点を固定し、サブセットを段階的に縮小する解析の設定。"""

    configuration_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(tr("段階的解析（研究モード）"), parent)
        self._target_subset_size = 21
        # The main search range; None until the main window passes it.
        self._search_range: Optional[int] = None
        self._research_mode = False
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        self.enabled_checkbox = QCheckBox(tr("段階的解析を使用"))
        self.enabled_checkbox.setChecked(False)
        self.enabled_checkbox.setToolTip(tr(
            "同じ測定点で、大きいサブセットの変位を次の小さいサブセットの探索に使います。\n"
            "誤った位置への移動を抑えるための方法です。"
        ))
        layout.addWidget(self.enabled_checkbox)

        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        layout.addWidget(self.summary_label)

        self.advanced_widget = QWidget()
        form = QFormLayout(self.advanced_widget)
        form.setContentsMargins(0, 0, 0, 0)
        # Place labels above controls to fit a narrow sidebar.
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)

        # Odd sizes only; the floor (subset size + 2) follows the subset size.
        self.start_subset_spin = SnapSpinBox(1)
        self.start_subset_spin.setRange(3, 401)
        self.start_subset_spin.setValue(33)
        self.start_subset_spin.setToolTip(tr("開始サブセットは最終サブセットより大きい奇数にしてください。"))
        form.addRow(tr("開始サブセット [px]:"), self.start_subset_spin)

        self.subset_step_spin = SnapSpinBox(0)
        self.subset_step_spin.setRange(2, 100)
        self.subset_step_spin.setValue(4)
        form.addRow(tr("縮小幅 [px]（偶数）:"), self.subset_step_spin)

        radii_row = QWidget()
        radii_layout = QGridLayout(radii_row)
        radii_layout.setContentsMargins(0, 0, 0, 0)
        radii_layout.setHorizontalSpacing(6)
        radii_layout.setVerticalSpacing(4)
        self.radius_spins: list[SnapSpinBox] = []
        for index, (value, maximum) in enumerate(
                zip((4, 8, 12), _RADIUS_MAXIMA)):
            spin = SnapSpinBox()
            spin.setRange(1, maximum)
            # A raised radius pushes the fields below it, so only a committed
            # value may do so, not a partly typed one.
            spin.setKeyboardTracking(False)
            spin.setValue(value)
            spin.setSuffix(" px")
            spin.setToolTip(tr("小さい半径から順に探索し、探索端にピークが残る場合は次の半径で再探索します。"))
            spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            radii_layout.addWidget(spin, index, 0)
            self.radius_spins.append(spin)
        radii_layout.setColumnStretch(0, 1)
        form.addRow(tr("局所探索半径:"), radii_row)
        layout.addWidget(self.advanced_widget)

        self.compatibility_label = QLabel()
        self.compatibility_label.setWordWrap(True)
        self.compatibility_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        layout.addWidget(self.compatibility_label)

        self.enabled_checkbox.toggled.connect(self._on_changed)
        self.start_subset_spin.valueChanged.connect(self._on_changed)
        self.subset_step_spin.valueChanged.connect(self._on_changed)
        for spin in self.radius_spins:
            spin.valueChanged.connect(self._on_changed)
        self.set_research_mode(False)
        self.set_compatibility(True)
        self._sync_limits()
        self._refresh_summary()

    def _sync_limits(self) -> bool:
        """Raise the start size and the lower radii to their limits.

        The start size stays at least 2 above the subset size, and each
        radius above the one before it. Return True when a value moved.
        """
        spins = (self.start_subset_spin, *self.radius_spins)
        was_blocked = [spin.blockSignals(True) for spin in spins]
        try:
            moved = self.start_subset_spin.set_floor(
                self._target_subset_size + 2
            )
            for upper, lower in zip(self.radius_spins, self.radius_spins[1:]):
                moved = lower.set_floor(upper.value() + 1) or moved
        finally:
            for spin, blocked in zip(spins, was_blocked):
                spin.blockSignals(blocked)
        return moved

    def _on_changed(self, *_args) -> None:
        self._sync_limits()
        self._sync_advanced_visibility()
        self._refresh_summary()
        self.configuration_changed.emit()

    def _sync_advanced_visibility(self) -> None:
        """Show numeric controls when research mode and the method are enabled."""

        self.advanced_widget.setVisible(
            self._research_mode and self.enabled_checkbox.isChecked()
        )

    def _input_problem(self) -> str:
        """数値欄が自分では直せない組合せがあれば、直し方を返す。

        開始サブセット（サブセットサイズより大きい奇数）・縮小幅（偶数）・
        半径の昇順は、欄が入力の時点で守る。残るのは、最大の半径が主画面の
        ［探索範囲:］を超える場合だけで、どちらの値を直すかは利用者が決める。
        解析開始時も同じ条件が検査される。
        """
        search_range = self._search_range
        if (search_range is not None
                and int(self.radius_spins[-1].value()) > search_range):
            return tr("最大の局所探索半径を、［探索範囲:］以下にしてください。")
        return ""

    def _refresh_summary(self) -> None:
        if not self.enabled_checkbox.isChecked():
            self.summary_label.setText(
                tr("OFF: 各画像を現在のサブセットサイズで直接解析します。")
            )
            return
        try:
            problem = self._input_problem()
            if problem:
                self.summary_label.setText(problem)
                return
            sequence = self.configuration().subset_sequence(
                self._target_subset_size
            )
            sequence_text = " → ".join(str(value) for value in sequence)
            self.summary_label.setText(
                tr("段階的に照合するときのサブセット: {sequence} px").format(
                    sequence=sequence_text
                )
            )
        except ValueError:
            self.summary_label.setText(tr("段階的解析の開始サブセット・縮小幅・局所探索半径を確認してください。"))
        except Exception as exc:
            logger.exception("段階的サブセット縮小の設定を解釈できません")
            self.summary_label.setText(user_error_message(exc, context=ANALYSIS))

    def set_target_subset_size(self, value: int) -> None:
        """DIC設定で指定された最終サブセットサイズを反映する。

        開始サブセットがサブセットサイズ+2 未満のときだけ、そこまで押し上げる。
        """
        target = int(value)
        if target <= 0:
            return
        # DICParameters rounds an even subset size up to the next odd size.
        if target % 2 == 0:
            target += 1
        self._target_subset_size = target
        moved = self._sync_limits()
        self._refresh_summary()
        if moved:
            self.configuration_changed.emit()

    def set_search_range(self, value: int) -> None:
        """主画面の［探索範囲:］を受け取り、最大の半径との関係を表示に反映する。"""
        self._search_range = int(value)
        self._refresh_summary()

    def set_research_mode(self, enabled: bool) -> None:
        """高度な数値欄の表示だけを切り替え、値は保持する。"""
        self._research_mode = bool(enabled)
        self._sync_advanced_visibility()

    def set_compatibility(
        self, compatible: bool, reason: str = "", *, carryover: bool = False,
    ) -> None:
        """現在の解析条件がこの方式に対応しているかを表示する。"""
        if compatible and carryover and self.enabled_checkbox.isChecked():
            self.compatibility_label.setText(tr(
                "ZNCC・固定参照で使用できます。"
            ))
            self.compatibility_label.setToolTip(tr(
                "IC-GNでは毎フレーム全点、放物線・ガウスでは前の解がない点や探索に失敗した点だけを、大きいサブセットから順に照合します。\n"
                "GPUは、対応条件を満たし、このPCでの動作確認に合格した場合に使えます。"
            ))
        elif compatible:
            self.compatibility_label.setText(tr(
                "ZNCC・固定参照で使用できます。"
            ))
            self.compatibility_label.setToolTip(tr(
                "サブピクセルは放物線・ガウス・IC-GNから選びます。\n"
                "GPUは、対応条件を満たし、このPCでの動作確認に合格した場合に使えます。"
            ))
        else:
            self.compatibility_label.setToolTip("")
            self.compatibility_label.setText(
                tr("現在の解析条件では使用できません: {reason}").format(
                    reason=reason
                )
            )
        # 非対応条件でも無効に戻せるよう、チェックボックスは操作可能にする。
        # 有効のまま解析を開始した場合は、計算側の設定検証がエラーを返す。
        self.enabled_checkbox.setEnabled(True)

    def configuration(self) -> ProgressiveSubsetConfig:
        return ProgressiveSubsetConfig(
            enabled=self.enabled_checkbox.isChecked(),
            start_subset_size=int(self.start_subset_spin.value()),
            subset_step=int(self.subset_step_spin.value()),
            refine_search_radii=tuple(
                int(spin.value()) for spin in self.radius_spins
            ),
        )

    def to_preset_value(self) -> dict[str, object]:
        return self.configuration().to_extra_value()

    def set_from_preset(self, value: object) -> None:
        config = ProgressiveSubsetConfig.from_value(value)
        if len(config.refine_search_radii) != len(self.radius_spins):
            raise ValueError("the GUI requires exactly three refinement radii")
        widgets = (
            self.enabled_checkbox,
            self.start_subset_spin,
            self.subset_step_spin,
            *self.radius_spins,
        )
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self.enabled_checkbox.setChecked(bool(config.enabled))
            # A floor left by the previous radii must not raise the new ones;
            # _sync_limits sets the floors again from the loaded values.
            for spin in self.radius_spins:
                spin.set_floor(None)
            self.start_subset_spin.setValue(int(config.start_subset_size))
            self.subset_step_spin.setValue(int(config.subset_step))
            for spin, radius in zip(
                    self.radius_spins, config.refine_search_radii):
                spin.setValue(int(radius))
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._sync_limits()
        self._sync_advanced_visibility()
        self._refresh_summary()
