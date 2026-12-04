"""Settings and status for correlation-weighted temporal integration.

The containing window handles calculation, cancellation, and result storage.
This panel provides settings and emits a calculation-request signal.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Mapping, Optional, Tuple, Union

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.core.temporal_integration import (
    ALGORITHM_VERSION,
    LEGACY_ALGORITHM_VERSIONS,
    MAX_DCT_MODE_COUNT,
    METHOD_ID,
    ConfidenceTemporalIntegrationParameters,
    temporal_mode_count,
)
from src.gui import theme
from src.i18n import tr


DEFAULT_WINDOW_FRAMES = 3
DEFAULT_CUTOFF_HZ = 0.0
# Qt spin boxes need numeric sentinels for values that have not been chosen.
UNSET_WINDOW_SPIN_VALUE = 0
# Zero hertz is a valid, strong smoothing choice, distinct from unset.
UNSET_CUTOFF_SPIN_VALUE = -1.0
PRESET_SCHEMA_VERSION = 1

StatusCount = Optional[Union[int, Tuple[int, int]]]


class TemporalIntegrationPanel(QWidget):
    """Settings and status for temporal integration using correlation weights.

    ``calculate_requested`` carries no arguments; the connected slot reads
    settings through :meth:`parameters`. ``parameters_changed`` is emitted for
    changes to values or enabled state, but not for research-mode visibility.
    """

    calculate_requested = Signal()
    parameters_changed = Signal()

    _STATUS_ALIASES = {
        "complete": "success",
        "completed": "success",
        "done": "success",
        "canceled": "cancelled",
    }
    _STATUS_STATES = frozenset(
        {"idle", "running", "success", "warning", "error", "cancelled"}
    )

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._research_mode = False
        self._status_state = "idle"
        self._effective_fps: Optional[float] = None
        self._result_count: Optional[int] = None
        self._sampling_context_valid = False
        self._sampling_block_reason = ""
        self._sampling_detail_help = ""
        self._calculate_base_help = ""
        self._build_ui()
        self.set_research_mode(False)
        self.set_status("idle")

    @staticmethod
    def _set_help(widget: QWidget, text: str) -> None:
        """Expose the same plain explanation to mouse and assistive users."""

        help_text = str(text)
        widget.setToolTip(help_text)
        widget.setWhatsThis(help_text)
        widget.setAccessibleDescription(help_text)

    @classmethod
    def _make_form_label(
        cls,
        text: str,
        object_name: str,
        help_text: str,
        *,
        buddy: Optional[QWidget] = None,
    ) -> QLabel:
        label = QLabel(str(text))
        label.setObjectName(object_name)
        label.setAccessibleName(str(text).rstrip(":"))
        cls._set_help(label, help_text)
        if buddy is not None:
            label.setBuddy(buddy)
        return label

    @classmethod
    def _make_value_label(
        cls, text: str, object_name: str, help_text: str,
    ) -> QLabel:
        label = QLabel(str(text))
        label.setObjectName(object_name)
        label.setWordWrap(True)
        label.setAccessibleName(str(text))
        cls._set_help(label, help_text)
        return label

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(7)

        title = QLabel(tr("相関重み付き時系列推定（研究モード）"))
        title.setObjectName("temporalIntegrationTitle")
        title.setWordWrap(True)
        title.setStyleSheet("font-weight: bold;")
        root.addWidget(title)

        explanation_help = tr(
            "解析済みの横・縦変位を、各画像の相関値を重みにして前後の画像から推定し直します。"
            "画像の照合位置は選び直さないため、誤った追跡位置を直接直す機能ではありません。"
            "急な変化が弱まることがあるので、計算後は生の結果と比較してください。"
        )
        explanation = QLabel(tr(
            "相関値を重みに、解析済み変位を前後の画像から推定します。\n"
            "急な変化が弱まることがあるため、生の結果と比較してください。"
        ))
        explanation.setObjectName("temporalIntegrationExplanation")
        explanation.setWordWrap(True)
        explanation.setStyleSheet(
            f"color: {theme.c('status_warn')}; font-size: 11px;"
        )
        self._set_help(explanation, explanation_help)
        root.addWidget(explanation)

        enabled_help = tr(
            "現在の生の結果から時系列推定を計算できるようにします。画像を再照合せず、"
            "相関ピークも選び直さないため、選択済みの誤った位置を直接修復する機能ではありません。"
            "チェックを入れただけでは計算せず、下の計算ボタンを押します。既定はOFFです。"
        )
        self._enabled_checkbox = QCheckBox(
            tr("相関重み付き時系列推定を使用")
        )
        self._enabled_checkbox.setObjectName("temporalIntegrationEnabled")
        self._enabled_checkbox.setAccessibleName(
            tr("相関重み付き時系列推定を使用")
        )
        self._enabled_checkbox.setChecked(False)
        self._set_help(self._enabled_checkbox, enabled_help)
        self._enabled_checkbox.toggled.connect(self._on_enabled_toggled)
        root.addWidget(self._enabled_checkbox)

        self._details_widget = QWidget(self)
        self._details_widget.setObjectName("temporalIntegrationDetails")
        details = QVBoxLayout(self._details_widget)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(7)
        root.addWidget(self._details_widget)

        self._summary_label = QLabel()
        self._summary_label.setObjectName("temporalIntegrationSummary")
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet(
            f"color: {theme.c('text_muted')}; font-size: 11px;"
        )
        details.addWidget(self._summary_label)

        self._research_group = QGroupBox(tr("変更できる設定"))
        self._research_group.setObjectName(
            "temporalIntegrationResearchSettings"
        )
        form = QFormLayout(self._research_group)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)

        window_help = tr(
            "中央の1枚を推定するために使う連続画像の枚数です。"
            "3以上の奇数を指定します。"
            "例えば5枚なら中央と前後2枚ずつを使います。"
            "大きいほど長い時間範囲でばらつきを抑えやすい一方、短い急変を弱め、計算量が増えます。"
            "系列の先頭と末尾の各（時間窓−1）/2枚は生の結果を保持します。"
            "初期状態は未設定です。"
            "解析結果は時間窓以上の枚数が必要です。"
        )
        self._window_spin = QSpinBox()
        self._window_spin.setObjectName("temporalIntegrationWindowFrames")
        self._window_spin.setRange(UNSET_WINDOW_SPIN_VALUE, 9999)
        self._window_spin.setSingleStep(2)
        self._window_spin.setKeyboardTracking(False)
        self._window_spin.setSpecialValueText(tr("未設定"))
        self._window_spin.setValue(UNSET_WINDOW_SPIN_VALUE)
        self._window_spin.setAccessibleName(tr("時間窓 [枚]:").rstrip(":"))
        window_help += "\n" + tr("先頭から末尾までの時間間隔は（枚数−1）/サンプリング周波数です。")
        self._set_help(self._window_spin, window_help)
        self._window_label = self._make_form_label(
            tr("時間窓 [枚]:"),
            "temporalIntegrationWindowLabel",
            window_help,
            buddy=self._window_spin,
        )
        self._window_spin.valueChanged.connect(self._on_window_changed)
        form.addRow(self._window_label, self._window_spin)

        cutoff_help = tr(
            "これより速い時間変化を主に抑えます。"
            "小さいほど強く滑らかにし、大きいほど速い変化を残します。"
            "撮影速度を解析のフレーム間隔で割ったサンプリング周波数の半分未満にしてください。"
            "0 Hzは時間窓内を一定とみなす最も強い設定です。"
            "初期状態は未設定です。"
            "サンプリング周波数の半分に近い値では生の結果とほぼ同じになり得ます。"
        )
        self._cutoff_spin = QDoubleSpinBox()
        self._cutoff_spin.setObjectName("temporalIntegrationCutoffHz")
        self._cutoff_spin.setRange(UNSET_CUTOFF_SPIN_VALUE, 1_000_000.0)
        self._cutoff_spin.setDecimals(3)
        self._cutoff_spin.setSingleStep(1.0)
        self._cutoff_spin.setKeyboardTracking(False)
        self._cutoff_spin.setSuffix(" Hz")
        self._cutoff_spin.setSpecialValueText(tr("未設定"))
        self._cutoff_spin.setValue(UNSET_CUTOFF_SPIN_VALUE)
        self._cutoff_spin.setAccessibleName(
            tr("遮断周波数 [Hz]:").rstrip(":")
        )
        self._set_help(self._cutoff_spin, cutoff_help)
        self._cutoff_label = self._make_form_label(
            tr("遮断周波数 [Hz]:"),
            "temporalIntegrationCutoffLabel",
            cutoff_help,
            buddy=self._cutoff_spin,
        )
        self._cutoff_spin.valueChanged.connect(self._on_cutoff_changed)
        form.addRow(self._cutoff_label, self._cutoff_spin)
        details.addWidget(self._research_group)

        fixed_group = QGroupBox(tr("現在方式の固定動作（変更不可）"))
        fixed_group.setObjectName("temporalIntegrationFixedBehavior")
        fixed_form = QFormLayout(fixed_group)
        fixed_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        fixed_form.setRowWrapPolicy(QFormLayout.WrapLongRows)

        input_help = tr(
            "各解析フレームで求めた生の横・縦変位と相関値を使います。後処理・補正と時系列フィルタの結果は入力にしません。推定結果と一緒に表示される相関値は元の画像照合の値で、時系列推定の信頼度ではありません。"
        )
        input_label = self._make_form_label(
            tr("入力結果:"), "temporalIntegrationInputLabel", input_help,
        )
        self._input_description = self._make_value_label(
            tr("生の結果の横・縦変位と相関値"),
            "temporalIntegrationInputDescription",
            input_help,
        )
        fixed_form.addRow(input_label, self._input_description)

        edge_help = tr(
            "系列の先頭と末尾の各（時間窓−1）/2枚は推定せず、生の結果を使います。"
            "時間窓を大きくすると、生の結果のまま残る端部も増えます。"
        )
        edge_label = self._make_form_label(
            tr("系列の端:"), "temporalIntegrationEdgeLabel", edge_help,
        )
        self._edge_description = self._make_value_label(
            "", "temporalIntegrationEdgeDescription", edge_help,
        )
        fixed_form.addRow(edge_label, self._edge_description)

        missing_help = tr(
            "中央の生の変位が欠測なら欠測のまま残し、推定に使える値が不足する場合や数値的に解けない場合も生の変位を保持します。"
            "欠測を補間する機能ではありません。"
            "同じ画像の別の点に推定値を適用した場合、ひずみは変位場全体から再計算されるため、生の変位を保持した点でもひずみが変わることがあります。"
        )
        missing_label = self._make_form_label(
            tr("欠測・情報不足:"),
            "temporalIntegrationMissingLabel",
            missing_help,
        )
        self._missing_description = self._make_value_label(
            tr("欠測は残し、情報不足・計算不能では生の変位を保持"),
            "temporalIntegrationMissingDescription",
            missing_help,
        )
        fixed_form.addRow(missing_label, self._missing_description)

        guard_help = tr(
            "推定変位と生の変位の二次元距離が2.0 pxを超える点では、推定値を適用せず生の変位を保持します。"
            "2.0 pxちょうどは受理します。"
            "これは補正量の制限で、誤りの検出や精度の保証ではありません。"
            "上限は固定値で、変更できません。"
        )
        guard_label = self._make_form_label(
            tr("補正量の制限:"),
            "temporalIntegrationSafetyGuardLabel",
            guard_help,
        )
        self._guard_description = self._make_value_label(
            tr("生の変位から2.0 pxを超える推定値は適用しない"),
            "temporalIntegrationSafetyGuardDescription",
            guard_help,
        )
        fixed_form.addRow(guard_label, self._guard_description)
        self._fixed_group = fixed_group
        fixed_group.hide()
        self._set_help(explanation, explanation_help + "\n" + input_help + "\n" + missing_help + "\n" + guard_help)
        details.addWidget(fixed_group)

        sampling_help = tr(
            "サンプリング周波数は、撮影速度を解析のフレーム間隔で割った、1秒あたりの解析画像数です。"
            "単位はHzです。"
            "正の値が必要で、遮断周波数はその半分未満にします。"
            "解析結果の枚数、時間窓の長さ、周波数の上限、保持する成分数と、計算できない理由を確認できます。"
        )
        self._sampling_base_help = sampling_help
        self._sampling_context_label = QLabel()
        self._sampling_context_label.setObjectName(
            "temporalIntegrationSamplingContext"
        )
        self._sampling_context_label.setWordWrap(True)
        self._set_help(self._sampling_context_label, sampling_help)
        details.addWidget(self._sampling_context_label)

        self._calculate_button = QPushButton(tr("時系列推定を計算"))
        self._calculate_button.setObjectName("PrimaryButton")
        self._calculate_button.setAccessibleName(tr("時系列推定を計算"))
        self._calculate_base_help = tr(
            "現在の生の結果から、生の結果とは別の時系列推定結果を計算します。"
            "画像を再照合せず、相関ピークも選び直しません。"
            "結果は計算完了後に利用でき、中止した場合も生の結果は変わりません。"
        )
        self._set_help(self._calculate_button, self._calculate_base_help)
        self._calculate_button.clicked.connect(
            lambda _checked=False: self.calculate_requested.emit()
        )
        details.addWidget(self._calculate_button)

        self._status_label = QLabel()
        self._status_label.setObjectName("temporalIntegrationStatus")
        self._status_label.setWordWrap(True)
        details.addWidget(self._status_label)

        diagnostics_help = tr(
            "1点時刻は、1つの測定点を1枚の画像で数えた1件です。"
            "全点時刻を分母として、推定した件数と、端部・欠測・情報不足・補正量が2.0 pxを超えたため生の変位を保持した件数を示します。"
            "補正上限を超えた件数は精度指標ではありません。"
            "該当画像を生の結果と比較してください。"
        )
        self._diagnostics_base_help = diagnostics_help
        self._diagnostics_label = QLabel()
        self._diagnostics_label.setObjectName("temporalIntegrationDiagnostics")
        self._diagnostics_label.setWordWrap(True)
        self._set_help(self._diagnostics_label, diagnostics_help)
        details.addWidget(self._diagnostics_label)

        self.clear_diagnostics()
        self._update_summary()
        self._sync_enabled_visibility()
        self._sync_calculate_enabled()

    def _on_enabled_toggled(self, _checked: bool) -> None:
        self.clear_diagnostics()
        self._sync_enabled_visibility()
        self._sync_calculate_enabled()
        self.parameters_changed.emit()

    def _sync_enabled_visibility(self) -> None:
        """Show enabled settings, with editable controls restricted to research mode."""

        enabled = self._enabled_checkbox.isChecked()
        self._details_widget.setVisible(enabled)
        self._research_group.setVisible(enabled and self._research_mode)
        self._fixed_group.setVisible(False)

    def _on_window_changed(self, value: int) -> None:
        corrected = self._coerce_window(value)
        if corrected != value:
            blocker = QSignalBlocker(self._window_spin)
            self._window_spin.setValue(corrected)
            del blocker
        self.clear_diagnostics()
        self._update_summary()
        self.parameters_changed.emit()

    def _on_cutoff_changed(self, value: float) -> None:
        # Only the minimum shows "unset"; a negative value above it would show
        # "-0.500 Hz" while being treated as unset, so snap it to unset.
        if UNSET_CUTOFF_SPIN_VALUE < float(value) < 0.0:
            blocker = QSignalBlocker(self._cutoff_spin)
            self._cutoff_spin.setValue(UNSET_CUTOFF_SPIN_VALUE)
            del blocker
        self.clear_diagnostics()
        self._update_summary()
        self.parameters_changed.emit()

    def _sync_calculate_enabled(self) -> None:
        enabled = self._enabled_checkbox.isChecked()
        running = self._status_state == "running"
        can_calculate = enabled and not running and self._sampling_context_valid
        self._calculate_button.setEnabled(can_calculate)

        reason = ""
        if running:
            reason = tr("相関重み付き時系列推定を計算中です。")
        elif not self._sampling_context_valid:
            reason = self._sampling_block_reason
        elif not enabled:
            reason = tr(
                "先に「相関重み付き時系列推定を使用」をチェックしてください。"
            )
        help_text = self._calculate_base_help
        if reason:
            help_text = tr(
                "{base}\n\n現在は計算できません：{reason}"
            ).format(base=help_text, reason=reason)
        self._set_help(self._calculate_button, help_text)

    def _update_summary(self) -> None:
        window = int(self._window_spin.value())
        cutoff = float(self._cutoff_spin.value())
        window_text = (tr("未設定") if not self.window_is_set()
                       else tr("{count}枚").format(count=window))
        cutoff_text = (tr("未設定") if not self.cutoff_is_set()
                       else f"{cutoff:g} Hz")
        text = tr(
            "時間窓: {window} / 遮断周波数: {cutoff}"
        ).format(window=window_text, cutoff=cutoff_text)
        self._summary_label.setText(text)
        self._summary_label.setAccessibleName(text)
        self._set_help(
            self._summary_label,
            text + "\n" + tr(
                "時間窓と遮断周波数に共通の推奨値はありません。"
                "計算後は、生の結果と比較してください。"
            ),
        )
        edge_text = (tr("時間窓を設定すると、先頭と末尾で生の結果のまま残る枚数が表示されます。")
                     if not self.window_is_set() else tr(
                         "先頭・末尾の各{count}枚は生の結果"
                     ).format(count=window // 2))
        self._edge_description.setText(edge_text)
        self._edge_description.setAccessibleName(edge_text)
        self._update_sampling_context_display()

    def _sampling_evaluation(self) -> tuple[str, bool, str]:
        """Return user-facing context, readiness and a blocking reason."""

        if self._effective_fps is None:
            reason = tr(
                "サンプリング周波数が不明です。"
                "入力設定で正の撮影速度を設定してください。"
            )
            self._sampling_detail_help = reason
            return tr("計算条件：{reason}").format(reason=reason), False, reason
        if self._result_count is None:
            reason = tr(
                "解析結果の枚数が未設定です。先にDIC解析を実行してください。"
            )
            self._sampling_detail_help = reason
            return tr("計算条件：{reason}").format(reason=reason), False, reason
        if not self.window_is_set():
            reason = tr(
                "時間窓が未設定です。撮影速度と残したい変化に合わせて入力してください。"
            )
            self._sampling_detail_help = reason
            return tr("計算条件：{reason}").format(reason=reason), False, reason
        if not self.cutoff_is_set():
            reason = tr(
                "遮断周波数が未設定です。撮影速度と残したい変化に合わせて入力してください。"
            )
            self._sampling_detail_help = reason
            return tr("計算条件：{reason}").format(reason=reason), False, reason

        fps = float(self._effective_fps)
        result_count = int(self._result_count)
        window = int(self._window_spin.value())
        cutoff = float(self._cutoff_spin.value())
        edge_frames = window // 2
        time_span_seconds = float(window - 1) / fps
        frequency_limit = fps / 2.0
        mode_count: Optional[int] = None
        if cutoff < frequency_limit:
            try:
                mode_count = temporal_mode_count(window, fps, cutoff)
            except ValueError:
                mode_count = None

        details = tr(
            "解析結果{count}枚 / サンプリング周波数{fps:g} Hz / 時間窓{duration:g}秒"
        ).format(
            count=result_count,
            fps=fps,
            duration=time_span_seconds,
        )
        self._sampling_detail_help = tr(
            "解析結果{count}枚、サンプリング周波数{fps:g} Hz。"
            "時間窓は{duration:g}秒で、先頭・末尾の各{edge}枚は生の結果です。"
            "遮断周波数は{limit:g} Hz未満にする必要があります。"
        ).format(
            count=result_count,
            fps=fps,
            duration=time_span_seconds,
            edge=edge_frames,
            limit=frequency_limit,
        )
        if mode_count is not None:
            self._sampling_detail_help += "\n" + tr(
                "保持する時間成分は{modes}/{window}個です（一定値と、あれば周波数の異なる余弦波）。"
            ).format(modes=mode_count, window=window)

        reason = ""
        if result_count < window:
            reason = tr(
                "解析結果は{count}枚ですが、時間窓{window}枚以上が必要です。"
            ).format(count=result_count, window=window)
        elif cutoff >= frequency_limit:
            reason = tr(
                "遮断周波数は{limit:g} Hz未満にしてください。"
                "現在値は{cutoff:g} Hzです。"
            ).format(cutoff=cutoff, limit=frequency_limit)
        elif mode_count is None:
            reason = tr(
                "現在のサンプリング周波数・時間窓・遮断周波数から計算条件を作れません。"
            )
        elif mode_count == window:
            reason = tr(
                "{window}個すべての時間成分を残す設定のため、生の結果と同じになります。"
                "遮断周波数を下げてください。"
            ).format(window=window)
        elif mode_count > MAX_DCT_MODE_COUNT:
            reason = tr(
                "保持する時間成分が{modes}個で、計算上限{limit}個を超えます。"
                "時間窓または遮断周波数を下げてください。"
            ).format(modes=mode_count, limit=MAX_DCT_MODE_COUNT)

        if reason:
            return (
                details + "\n" + tr("計算不可：{reason}").format(reason=reason),
                False,
                reason,
            )
        return details + "\n" + tr("この条件で計算できます。"), True, ""

    def _update_sampling_context_display(self) -> None:
        text, valid, reason = self._sampling_evaluation()
        self._sampling_context_valid = bool(valid)
        self._sampling_block_reason = str(reason)
        self._sampling_context_label.setText(text)
        self._sampling_context_label.setAccessibleName(text)
        self._sampling_context_label.setStyleSheet(
            f"color: {theme.c('status_info' if valid else 'status_warn')}; "
            "font-size: 11px;"
        )
        self._set_help(
            self._sampling_context_label,
            self._sampling_base_help + "\n\n"
            + (self._sampling_detail_help or text),
        )
        self._sync_calculate_enabled()

    @staticmethod
    def _coerce_window(value: object) -> int:
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)):
            return UNSET_WINDOW_SPIN_VALUE
        if int(value) <= 0:
            return UNSET_WINDOW_SPIN_VALUE
        window = min(9999, max(3, int(value)))
        if window % 2 == 0:
            window = window + 1 if window < 9999 else window - 1
        return window

    @staticmethod
    def _coerce_cutoff(value: object) -> float:
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)):
            return UNSET_CUTOFF_SPIN_VALUE
        cutoff = float(value)
        if not math.isfinite(cutoff) or cutoff < 0.0:
            return UNSET_CUTOFF_SPIN_VALUE
        return min(1_000_000.0, cutoff)

    def cutoff_is_set(self) -> bool:
        """Whether a user or loaded preset supplied a valid cutoff, including 0 Hz."""
        return self._cutoff_spin.value() >= 0.0

    def window_is_set(self) -> bool:
        """Whether a user or loaded preset supplied an odd window."""
        return self._window_spin.value() >= 3

    # ------------------------------------------------------------
    # Public host API
    # ------------------------------------------------------------

    def set_sampling_context(
        self, effective_fps: object, result_count: object,
    ) -> None:
        """Set sampling information used to check calculation requirements.

        ``effective_fps`` is the sampling frequency in Hz: the capture rate
        divided by the analysis frame interval. Invalid or non-positive values
        are treated as unavailable.
        ``result_count`` is the number of raw DIC results.
        Neither value is persisted by this panel or emitted as a parameter
        change.
        """

        fps: Optional[float] = None
        if (not isinstance(effective_fps, (bool, np.bool_))
                and isinstance(effective_fps, Real)):
            candidate_fps = float(effective_fps)
            if math.isfinite(candidate_fps) and candidate_fps > 0.0:
                fps = candidate_fps

        count: Optional[int] = None
        if (not isinstance(result_count, (bool, np.bool_))
                and isinstance(result_count, Integral)
                and int(result_count) >= 0):
            count = int(result_count)

        changed = fps != self._effective_fps or count != self._result_count
        self._effective_fps = fps
        self._result_count = count
        if changed:
            self.clear_diagnostics()
        self._update_sampling_context_display()

    @staticmethod
    def _diagnostic_count(metadata: Mapping[str, object], key: str) -> int:
        value = metadata.get(key)
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
                or int(value) < 0):
            raise ValueError(f"{key} must be a non-negative integer")
        return int(value)

    def set_diagnostics(self, metadata: object) -> bool:
        """Show counts for one completed temporal calculation.

        Returns ``False`` and clears the display if the expected diagnostic
        partition is incomplete or inconsistent.  Counts use one grid point at
        one image time as their unit; the full sample count is the denominator.
        """

        if not isinstance(metadata, Mapping):
            self.clear_diagnostics()
            return False
        try:
            total = self._diagnostic_count(metadata, "total_samples")
            interior = self._diagnostic_count(metadata, "interior_samples")
            edge = self._diagnostic_count(
                metadata, "edge_passthrough_samples"
            )
            integrated = self._diagnostic_count(
                metadata, "integrated_samples"
            )
            invalid = self._diagnostic_count(
                metadata, "invalid_target_samples"
            )
            insufficient = self._diagnostic_count(
                metadata, "insufficient_information_samples"
            )
            fallback = self._diagnostic_count(
                metadata, "large_correction_fallback_samples"
            )
            fallback_frames = self._diagnostic_count(
                metadata, "large_correction_fallback_frames"
            )
            n_frames = self._diagnostic_count(metadata, "n_frames")
            maximum_value = metadata.get(
                "maximum_proposed_correction_from_raw_px"
            )
            if (isinstance(maximum_value, (bool, np.bool_))
                    or not isinstance(maximum_value, Real)
                    or not math.isfinite(float(maximum_value))
                    or float(maximum_value) < 0.0):
                raise ValueError("maximum correction must be finite and non-negative")
            maximum = float(maximum_value)
            if interior + edge != total:
                raise ValueError("interior and edge counts must partition total")
            if integrated + invalid + insufficient + fallback != interior:
                raise ValueError("interior diagnostic counts must partition interior")
            if fallback_frames > n_frames:
                raise ValueError("fallback frame count cannot exceed n_frames")
        except (TypeError, ValueError):
            self.clear_diagnostics()
            return False

        text = tr(
            "推定 {integrated}/{total}（測定点×画像） / 情報不足 {insufficient} / 欠測 {invalid}\n"
            "生の変位を保持: 端部 {edge} / 補正量>2.0 px {fallback}（{fallback_frames}枚）"
        ).format(
            total=total,
            integrated=integrated,
            insufficient=insufficient,
            fallback=fallback,
            fallback_frames=fallback_frames,
            invalid=invalid,
            edge=edge,
        )
        self._diagnostics_label.setText(text)
        self._diagnostics_label.setAccessibleName(text)
        self._diagnostics_label.setStyleSheet(
            f"color: {theme.c('status_warn' if fallback else 'text_muted')}; "
            "font-size: 11px;"
        )
        self._set_help(
            self._diagnostics_label,
            self._diagnostics_base_help + "\n\n" + text + "\n" + tr(
                "分母は全{total}点時刻。"
                "補正量の制限を適用する前の最大変位差は{maximum:g} pxです。"
            ).format(total=total, maximum=maximum),
        )
        self._diagnostics_label.setVisible(True)
        return True

    def clear_diagnostics(self) -> None:
        """Hide diagnostic counts that no longer match current settings."""

        label = getattr(self, "_diagnostics_label", None)
        if label is None:
            return
        label.clear()
        label.setAccessibleName("")
        self._set_help(label, self._diagnostics_base_help)
        label.setVisible(False)

    def parameters(self) -> ConfidenceTemporalIntegrationParameters:
        """Return numeric settings, substituting 3 frames and 0 Hz when unset.

        This does not establish readiness. Check ``window_is_set`` and
        ``cutoff_is_set`` before calculation, along with the sampling conditions.
        """

        return ConfidenceTemporalIntegrationParameters(
            enabled=self._enabled_checkbox.isChecked(),
            window_frames=(int(self._window_spin.value())
                           if self.window_is_set() else DEFAULT_WINDOW_FRAMES),
            cutoff_hz=(float(self._cutoff_spin.value())
                       if self.cutoff_is_set() else DEFAULT_CUTOFF_HZ),
        )

    def to_preset_value(self) -> dict[str, object]:
        """Return a nested, JSON-compatible preset value."""

        params = self.parameters()
        return {
            "schema_version": PRESET_SCHEMA_VERSION,
            "method": METHOD_ID,
            "algorithm_version": ALGORITHM_VERSION,
            "parameters": {
                "enabled": bool(params.enabled),
                "window_frames": (int(params.window_frames)
                                  if self.window_is_set() else None),
                "cutoff_hz": (float(params.cutoff_hz)
                              if self.cutoff_is_set() else None),
            },
        }

    def set_from_preset(self, value: object) -> bool:
        """Load preset settings without changing research-mode visibility.

        Unsupported versions or methods and malformed containers return False
        without changing controls. Window and cutoff values are normalized to
        the control ranges; missing or invalid values remain unset.
        """

        if not isinstance(value, Mapping):
            return False
        # Accept legacy flat parameters; new presets are saved in the nested form
        # returned by to_preset_value().
        if "parameters" not in value:
            allowed_legacy = {"enabled", "window_frames", "cutoff_hz"}
            if set(value) - allowed_legacy:
                return False
            raw_params = value
            schema = PRESET_SCHEMA_VERSION
            method = METHOD_ID
        else:
            raw_params = value.get("parameters")
            schema = value.get("schema_version", PRESET_SCHEMA_VERSION)
            method = value.get("method", METHOD_ID)
            algorithm = value.get("algorithm_version", ALGORITHM_VERSION)
            if (
                algorithm != ALGORITHM_VERSION
                and (
                    not isinstance(algorithm, str)
                    or algorithm not in LEGACY_ALGORITHM_VERSIONS
                )
            ):
                return False
        if (isinstance(schema, (bool, np.bool_))
                or not isinstance(schema, Integral)
                or int(schema) != PRESET_SCHEMA_VERSION):
            return False
        if method != METHOD_ID:
            return False
        if not isinstance(raw_params, Mapping):
            return False

        enabled_value = raw_params.get("enabled", False)
        enabled = (
            bool(enabled_value)
            if isinstance(enabled_value, (bool, np.bool_)) else False
        )
        window = self._coerce_window(raw_params.get("window_frames"))
        cutoff = self._coerce_cutoff(
            raw_params.get("cutoff_hz")
        )

        blockers = (
            QSignalBlocker(self._enabled_checkbox),
            QSignalBlocker(self._window_spin),
            QSignalBlocker(self._cutoff_spin),
        )
        self._enabled_checkbox.setChecked(enabled)
        self._window_spin.setValue(window)
        self._cutoff_spin.setValue(cutoff)
        del blockers
        self.clear_diagnostics()
        self._update_summary()
        self._sync_enabled_visibility()
        self.parameters_changed.emit()
        return True

    def set_research_mode(self, enabled: bool) -> None:
        """Show or hide research controls without changing their values."""

        self._research_mode = bool(enabled)
        self._sync_enabled_visibility()

    def research_mode(self) -> bool:
        return self._research_mode

    @property
    def advanced_widget(self) -> QWidget:
        """Return the group box that holds the window and cutoff controls."""

        return self._research_group

    def set_status(
        self,
        state: str,
        text: Optional[str] = None,
        count: StatusCount = None,
    ) -> None:
        """Set status text/color and calculation-button availability.

        ``state`` is one of ``idle``, ``running``, ``success``, ``warning``,
        ``error`` or ``cancelled``.  ``count`` may be a completed count or a
        ``(completed, total)`` progress pair.
        """

        canonical = self._STATUS_ALIASES.get(str(state), str(state))
        if canonical not in self._STATUS_STATES:
            raise ValueError(f"unknown temporal-integration status: {state}")
        defaults = {
            "idle": tr("未計算"),
            "running": tr("計算中…"),
            "success": tr("完了"),
            "warning": tr("注意"),
            "error": tr("失敗"),
            "cancelled": tr("中止"),
        }
        message = defaults[canonical] if text is None else str(text)

        if count is None:
            display = tr("状態: {text}").format(text=message)
        elif (isinstance(count, tuple) and len(count) == 2
              and all(
                  isinstance(item, Integral)
                  and not isinstance(item, (bool, np.bool_))
                  for item in count
              )):
            done, total = int(count[0]), int(count[1])
            if done < 0 or total < 0 or done > total:
                raise ValueError("status progress must satisfy 0 <= done <= total")
            display = tr("状態: {text}（{done}/{total}）").format(
                text=message, done=done, total=total,
            )
        elif (isinstance(count, Integral)
              and not isinstance(count, (bool, np.bool_))
              and int(count) >= 0):
            display = tr("状態: {text}（処理数: {count}）").format(
                text=message, count=int(count),
            )
        else:
            raise ValueError("status count must be non-negative or (done, total)")

        colors = {
            "idle": theme.c("text_muted"),
            "running": theme.c("status_info"),
            "success": theme.c("status_ok"),
            "warning": theme.c("status_warn"),
            "error": theme.c("status_error"),
            "cancelled": theme.c("text_muted"),
        }
        self._status_state = canonical
        self._status_label.setText(display)
        self._status_label.setStyleSheet(
            f"color: {colors[canonical]}; font-size: 11px;"
        )
        self._sync_calculate_enabled()

    def status_state(self) -> str:
        return self._status_state


__all__ = [
    "DEFAULT_CUTOFF_HZ",
    "DEFAULT_WINDOW_FRAMES",
    "PRESET_SCHEMA_VERSION",
    "TemporalIntegrationPanel",
]
