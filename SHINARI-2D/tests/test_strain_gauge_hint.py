"""The analysis hint exposes the nominal strain footprint and its limits."""

import os
from pathlib import Path

import re

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFontDatabase

from src.gui import ui_profile
from src.gui.app_window import MainWindow
from src.gui.ui_profile import UiProfile
from src.i18n import get_language, set_language


@pytest.mark.parametrize("language", ["ja", "en"])
def test_vsg_hint_uses_stencil_and_kernel_and_fits_small_window(
    app, monkeypatch, tmp_path, language,
):
    old_language = get_language()
    font_ids = []
    window = None
    # Keep the mode change away from this installation's saved preferences.
    monkeypatch.setattr(ui_profile, "_PREF_PATH", tmp_path / "app_preferences.json")
    monkeypatch.setattr(MainWindow, "_restore_layout_prefs", lambda self: None)
    monkeypatch.setattr(MainWindow, "_save_layout_prefs", lambda self: None)
    try:
        # Offscreen Qt may need explicit font discovery on Windows. Elsewhere,
        # use the platform fonts; no Windows font files are bundled or required.
        if os.name == "nt":
            font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for name in ("segoeui.ttf", "meiryo.ttc"):
                font_path = font_dir / name
                if font_path.is_file():
                    font_ids.append(QFontDatabase.addApplicationFont(str(font_path)))
        set_language(language)
        window = MainWindow()
        window._ui_profile_actions[UiProfile.RESEARCH].trigger()
        window._spin_subset.setValue(21)
        window._spin_step.setValue(10)
        window._spin_strain_window.setValue(1)
        window._spin_disp_smooth.setValue(0)
        window._chk_disp_reg.setChecked(False)
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("TplMatch"))
        # The English label puts a space between the number and "px"; the Japanese does not.
        unit = "px" if language == "ja" else " px"
        assert re.search(r"(?<!\d)41" + unit, window._lbl_vsg.text())
        expected_label = "ひずみ参照幅" if language == "ja" else "VSG size"
        expected_limit = "実効空間分解能" if language == "ja" else "spatial resolution"
        assert expected_label in window._lbl_vsg.text()
        assert expected_limit in window._lbl_vsg.toolTip()
        from PySide6.QtTest import QTest
        spin = window._spin_strain_window
        spin.lineEdit().selectAll()
        QTest.keyClicks(spin.lineEdit(), "2")
        QTest.keyClick(spin.lineEdit(), Qt.Key_Return)
        assert spin.value() == window._build_current_params().strain_window == 3
        assert spin.text() == "3"
        assert re.search(r"(?<!\d)41" + unit, window._lbl_vsg.text())
        window._spin_strain_window.setValue(5)
        assert f"61{unit}" in window._lbl_vsg.text()
        window._spin_disp_smooth.setValue(1)
        assert f"141{unit}" in window._lbl_vsg.text()
        assert "±4σ" in window._lbl_vsg.toolTip()

        window.resize(820, 620)
        window.show()
        window._tabs_panel.setCurrentIndex(2)
        app.processEvents()
        scroll = window._tabs_panel.widget(2)
        scroll.ensureWidgetVisible(window._lbl_vsg)
        app.processEvents()
        assert window.width() == 820 and window.height() == 620
        assert window._lbl_vsg.isVisible()
        assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert scroll.horizontalScrollBar().maximum() == 0
        assert (window._lbl_vsg.fontMetrics().horizontalAdvance(
            window._lbl_vsg.text()) <= window._lbl_vsg.width())
        assert window.grab().save(str(tmp_path / f"strain_footprint_{language}.png"))

        window._chk_disp_reg.setChecked(True)
        assert "ROI" in window._lbl_vsg.text()
        wavelength = window._spin_disp_reg_wavelength
        label = window._param_form.labelForField(wavelength)
        scroll.ensureWidgetVisible(wavelength)
        app.processEvents()
        assert wavelength.isVisible() and label.isVisible()
        assert label.fontMetrics().horizontalAdvance(label.text()) <= label.width()
        assert scroll.horizontalScrollBar().maximum() == 0
        window._chk_disp_reg.setChecked(False)
        assert f"141{unit}" in window._lbl_vsg.text()
        window._chk_disp_reg.setChecked(True)
        window._spin_disp_reg_wavelength.setValue(150)
        window._combo_subpixel.setCurrentIndex(
            window._combo_subpixel.findData("icgn"))
        window._combo_strain_source.setCurrentIndex(
            window._combo_strain_source.findData("icgn_affine"))
        assert f"21{unit}" in window._lbl_vsg.toolTip()
        assert f"21{unit}" in window._lbl_vsg.text()
        assert "IC-GN" in window._lbl_vsg.toolTip()
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("muDIC"))
        assert "muDIC" in window._lbl_vsg.toolTip()
        assert "141" not in window._lbl_vsg.text()
        window._combo_method.setCurrentIndex(
            window._combo_method.findData("TplMatch"))
        window._combo_strain_source.setCurrentIndex(
            window._combo_strain_source.findData("grid"))
        assert "ROI" in window._lbl_vsg.text()
    finally:
        try:
            if window is not None:
                window._shell_force_close = True
                window.close()
                window.deleteLater()
                app.sendPostedEvents(window, QEvent.DeferredDelete)
        finally:
            set_language(old_language)
            for font_id in font_ids:
                if font_id >= 0:
                    QFontDatabase.removeApplicationFont(font_id)
