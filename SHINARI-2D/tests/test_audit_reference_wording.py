"""Japanese and English controls and notices remain readable at 820x620."""
from __future__ import annotations

import json

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QMessageBox, QScrollArea, QToolTip

from src.gui.app_window import MainWindow
from src.gui.ui_profile import UiProfile
from src.i18n import get_language, set_language
from tests.test_standard_carryover_gui import readable_render_font


@pytest.mark.parametrize("language", ["ja", "en"])
def test_reference_update_tooltip_and_migration_notice_at_820_by_620(
        app, tmp_path, monkeypatch, readable_render_font, language):
    previous = get_language()
    set_language(language)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: pytest.fail("preset load failed"))
    window = MainWindow()  # app font was registered by the fixture before construction
    try:
        with readable_render_font(window):
            window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
            window.resize(820, 620)
            window.show()
            window._main_splitter.setSizes([270, 550])
            window._tabs_panel.setCurrentIndex(2)
            app.processEvents()
            preset = window._preset_dict()
            preset.update(method="TplMatch", subpixel_method="parabola",
                          update_reference=True, adaptive_reference=False)
            # Presets written before 1.18.0 have no carry-over key.
            preset.pop("fixed_reference_carryover", None)
            path = tmp_path / "legacy_reference.json"
            path.write_text(json.dumps(preset), encoding="utf-8")
            window._load_preset_path(path)
            expected = ("逐次の放物線・ガウスは廃止（次回は逐次初期値更新、保存済み結果は保持）"
                        if language == "ja" else
                        "Incremental parabolic/Gaussian: now initial guess, results kept")
            assert window.statusBar().currentMessage() == expected
            window._combo_subpixel.setCurrentIndex(window._combo_subpixel.findData("icgn"))
            app.processEvents()
            assert (window.width(), window.height()) == (820, 620)
            scroll = window._tabs_panel.widget(2)
            assert isinstance(scroll, QScrollArea)
            assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
            assert scroll.horizontalScrollBar().maximum() == 0
            control = window._chk_update_ref
            # The search-center row changes the form height in a later layout pass.
            for _ in range(5):
                app.processEvents()
            scroll.ensureWidgetVisible(control)
            app.processEvents()
            assert control.isVisible() and control.isEnabled()
            rect = control.rect()
            rect.moveTopLeft(control.mapTo(scroll.viewport(), rect.topLeft()))
            assert scroll.viewport().rect().contains(rect)
            tooltip = control.toolTip()
            assert len(tooltip.splitlines()) == 2
            assert all(len(line) <= 64 for line in tooltip.splitlines())
            if language == "en":
                assert tooltip == ("Matches each image to the previous one; with ZNCC, IC-GN only.\n"
                                   "Errors grow; large deformation: use “Incremental initial guess”.")
                assert len(expected) <= 64 and ";" not in expected
            metrics = QFontMetrics(window.font())
            assert all(metrics.inFontUcs4(ord(char)) for char in expected + tooltip if not char.isspace())
            assert window.statusBar().currentMessage() == expected
            permanent = [window._lbl_status_device, window._lbl_status_backend, window._lbl_status_log]
            available_width = min(widget.mapTo(window.statusBar(), QPoint()).x()
                                  for widget in permanent if widget.isVisible()) - 12
            assert metrics.horizontalAdvance(expected) < available_width
            assert window.grab().save(str(tmp_path / f"reference_wording_{language}.png"))
            QToolTip.showText(control.mapToGlobal(QPoint(0, control.height())), tooltip, control)
            app.processEvents()
            popups = [widget for widget in app.topLevelWidgets()
                      if widget.metaObject().className() == "QTipLabel" and widget.isVisible()]
            assert len(popups) == 1
            popup = popups[0]
            assert QToolTip.text() == tooltip
            # The real tooltip is a separate Qt window; save it separately.
            assert popup.width() <= 820 and popup.height() < 620
            assert popup.grab().save(str(tmp_path / f"reference_tooltip_{language}.png"))
            (tmp_path / f"reference_wording_{language}.json").write_text(json.dumps({
                "window": [window.width(), window.height()],
                "status": expected, "status_width": metrics.horizontalAdvance(expected),
                "status_available_width": available_width,
                "tooltip": tooltip, "line_lengths": [len(x) for x in tooltip.splitlines()],
                "tooltip_size": [popup.width(), popup.height()],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        QToolTip.hideText()
        window._shell_force_close = True
        assert window.close()
        window.deleteLater()
        app.processEvents()
        set_language(previous)
