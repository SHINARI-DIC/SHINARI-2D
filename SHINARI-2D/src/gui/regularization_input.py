"""Display regularization as a length while preserving the saved coefficient."""

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QDoubleSpinBox

from src.core.regularization_scale import (
    regularization_lambda_from_wavelength,
    regularization_wavelength_px,
)
from src.i18n import tr


class RegularizationWavelengthInput(QDoubleSpinBox):
    weightChanged = Signal(float)

    def __init__(self, step: int, max_step: int):
        super().__init__()
        # Keep the original weight and its grid. Redisplaying a rounded length,
        # or changing the grid for the next run, must not alter a saved result.
        self._step = self._reference_step = step
        self._reference_weight = 50.0
        self.setDecimals(2)
        self.setSingleStep(1.0)
        self.setKeyboardTracking(False)
        self.setMaximum(regularization_wavelength_px(100000.0, max_step))
        self.setToolTip(tr(
            "格子軸方向の正弦状の変位が、正則化後に振幅の90%を保つ波長です。\n"
            "長くするほど平滑化が強くなります。"
        ))
        self._show_length()
        self.valueChanged.connect(self._edit_length)

    @property
    def reference_weight(self) -> float:
        """Coefficient of the last edit or restore, also used on a muDIC mesh."""
        return self._reference_weight

    def weight(self, step: int | None = None) -> float:
        if step is None:
            step = self._step
        if step == self._reference_step:
            return self._reference_weight
        period = regularization_wavelength_px(self._reference_weight, self._reference_step)
        if period is None:
            return self._reference_weight
        return regularization_lambda_from_wavelength(max(period, 2 * step), step)

    def set_weight(self, weight: float, reference_step: int | None = None) -> None:
        before, prior_reference = self.weight(), self._reference_weight
        self._reference_weight = max(0.0, weight)
        self._reference_step = self._step if reference_step is None else reference_step
        self._show_length()
        after = self.weight()
        if after != before or self._reference_weight != prior_reference:
            self.weightChanged.emit(self._reference_weight)

    def set_grid_step(self, step: int) -> None:
        self._step = step
        self._show_length()

    def _show_length(self) -> None:
        period = regularization_wavelength_px(self.weight(), self._step)
        # Keep the special choice one display increment below the shortest
        # resolved wave, so either choice is reachable from the other.
        minimum = 2 * self._step - 10 ** -self.decimals()
        value = period if period is not None else minimum
        with QSignalBlocker(self):
            self.setSpecialValueText(tr("全波長で90%以上"))
            self.setMinimum(minimum)
            if value > self.maximum():
                self.setMaximum(value)
            self.setValue(value)

    def _edit_length(self, value: float) -> None:
        self.set_weight(0.0 if value == self.minimum()
                        else regularization_lambda_from_wavelength(value, self._step))

    def stepBy(self, steps: int) -> None:
        if self.value() == self.minimum() and steps > 0:
            self.setValue(2 * self._step)
            steps -= 1
        if steps:
            super().stepBy(steps)
