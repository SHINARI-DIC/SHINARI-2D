"""The wavelength selected in the UI describes the regularizer on the image grid."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from src.core.dic_engine import regularize_displacement
from src.core.regularization_scale import regularization_wavelength_px
from src.gui.ui_profile import UiProfile


def _expected_lambda(wavelength, step):
    return 1 / (144 * np.sin(np.pi * step / wavelength) ** 4)


def test_same_image_wavelength_retains_ninety_percent_at_two_grid_spacings(main_window):
    window = main_window
    wavelength = 80
    window._spin_step.setValue(2)
    window._chk_disp_reg.setChecked(True)
    window._spin_disp_reg_wavelength.setValue(wavelength)
    for step in (2, 4):
        window._spin_step.setValue(step)
        assert window._spin_disp_reg_wavelength.value() == wavelength
        params = window._build_current_params()
        assert params.step_size == step
        assert params.disp_reg_lambda == pytest.approx(_expected_lambda(wavelength, step))
        assert window._build_batch_params().disp_reg_lambda == params.disp_reg_lambda
        # Score four complete cycles, at least four cycles from either boundary.
        samples = np.arange(12 * wavelength // step)
        signal = np.sin(2 * np.pi * samples * step / wavelength)
        measured = np.tile(signal, (8, 1)).astype(np.float32)
        interior = slice(4 * wavelength // step, 8 * wavelength // step)
        for field in (measured, measured.T):
            out = regularize_displacement(field, params.disp_reg_lambda)
            recovered = (out[4, :] if field is measured else out[:, 4])[interior]
            amplitude = np.dot(recovered, signal[interior]) / np.sum(signal[interior] ** 2)
            assert amplitude == pytest.approx(0.90, abs=2e-5)


@pytest.mark.parametrize("lam", [0.0, 0.003, 1 / 144, 50.123456789, 2500.0, 100000.0])
def test_legacy_coefficient_survives_display_rounding_toggle_and_preset_reload(main_window, lam):
    window = main_window
    preset = {"method": "TplMatch", "step_size": 4,
              "disp_reg_enabled": True, "disp_reg_lambda": lam}
    assert window._apply_preset(preset)
    field = window._spin_disp_reg_wavelength
    if lam >= 1 / 144:
        expected = 4 * np.pi / np.arcsin((144 * lam) ** -0.25)
        assert abs(field.value() - expected) <= 0.5 * 10 ** -field.decimals() + 1e-10
        assert field.text() != field.specialValueText()
    else:
        assert regularization_wavelength_px(lam, 4) is None
        assert field.text() == field.specialValueText()
    assert window._build_current_params().disp_reg_lambda == lam
    window._chk_disp_reg.setChecked(False)
    assert window._build_current_params().disp_reg_lambda == 0
    saved = window._preset_dict()
    assert saved["disp_reg_lambda"] == lam
    assert window._apply_preset(saved)
    window._chk_disp_reg.setChecked(True)
    assert window._build_current_params().disp_reg_lambda == lam


def test_mudic_mesh_has_coefficient_input_instead_of_a_uniform_image_wavelength(main_window):
    window = main_window
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._chk_disp_reg.setChecked(True)
    window._spin_step.setValue(4)
    window._spin_disp_reg_wavelength.setValue(80)
    lam = window._build_current_params().disp_reg_lambda
    window._combo_method.setCurrentIndex(window._combo_method.findData("muDIC"))
    assert window._spin_disp_reg_wavelength.isHidden()
    assert not window._spin_disp_reg_lambda.isHidden()
    assert window._build_current_params().disp_reg_lambda == lam
    window._spin_disp_reg_lambda.setValue(50.0)
    window._spin_step.setValue(8)
    assert window._build_current_params().disp_reg_lambda == 50.0
    window._combo_method.setCurrentIndex(window._combo_method.findData("TplMatch"))
    assert window._spin_disp_reg_lambda.isHidden()
    assert not window._spin_disp_reg_wavelength.isHidden()
    grid_wavelength = regularization_wavelength_px(50.0, 4)
    assert window._build_current_params().disp_reg_lambda == pytest.approx(
        _expected_lambda(grid_wavelength, 8))


def test_typing_shortest_resolved_wave_replaces_a_weaker_legacy_weight(main_window):
    window = main_window
    assert window._apply_preset({"method": "TplMatch", "step_size": 4,
                                 "disp_reg_enabled": True, "disp_reg_lambda": 0.003})
    field = window._spin_disp_reg_wavelength
    assert field.text() == field.specialValueText()
    edit = field.lineEdit()
    edit.selectAll()
    QTest.keyClicks(edit, "8")
    QTest.keyClick(edit, Qt.Key_Return)
    assert field.value() == 8
    assert field.text() != field.specialValueText()
    assert window._build_current_params().disp_reg_lambda == pytest.approx(1 / 144)
    QTest.keyClick(field, Qt.Key_Down)
    assert field.text() == field.specialValueText()
    assert window._build_current_params().disp_reg_lambda == 0
    QTest.keyClick(field, Qt.Key_Up)
    assert field.value() == 8
    assert window._build_current_params().disp_reg_lambda == pytest.approx(1 / 144)


def test_editing_next_grid_keeps_existing_result_strain_and_cache_context(main_window):
    window = main_window
    window._spin_step.setValue(4)
    window._chk_disp_reg.setChecked(True)
    window._spin_disp_reg_wavelength.setValue(96)
    window._analysis_params = window._build_current_params()
    recorded = window._analysis_params.disp_reg_lambda
    correction_key = window._corrected_dialog_cache_key([])
    filter_key = window._tfilter_cache_key_now()
    window._spin_step.setValue(8)
    future = window._build_current_params()
    assert future.step_size == 8
    assert future.disp_reg_lambda == pytest.approx(_expected_lambda(96, 8))
    assert recorded == pytest.approx(_expected_lambda(96, 4))
    assert window._strain_measure_params()[0] == 4
    assert window._strain_measure_params()[3] == pytest.approx(recorded)
    assert window._corrected_dialog_cache_key([]) == correction_key
    assert window._tfilter_cache_key_now() == filter_key
    assert window._post_analysis_strain_params_preset()["disp_reg_lambda"] == pytest.approx(recorded)
