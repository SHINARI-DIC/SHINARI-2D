import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QApplication, QPushButton

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import src.i18n as i18n
from src.preprocess.steps import (
    FixedPatternRemovalStep,
    GaussianBlurStep,
    LogTransformStep,
    OutlierRemovalStep,
    TemporalAverageStep,
)
from src.gui.preprocess.step_panel import make_editor


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_step_remove_button_text_style_and_minimum_dimensions():
    app = _app()
    editor = make_editor(GaussianBlurStep())
    try:
        button = editor.remove_button
        assert button.text() == "×"
        assert button.objectName() == "RemoveStepButton"
        assert button.toolTip()
        assert button.width() >= 24
        assert button.height() >= 24
        assert "#RemoveStepButton" in button.styleSheet()
    finally:
        editor.close()
        editor.deleteLater()
        app.processEvents()


def _assert_value_combo(editor, combo_name, field_name, expected_values):
    combo = getattr(editor, combo_name)
    values = [combo.itemData(i) for i in range(combo.count())]
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert values == list(expected_values)
    assert all(label and label != value for label, value in zip(labels, values))
    assert combo.currentData() == getattr(editor.step, field_name)

    for index, value in enumerate(expected_values):
        combo.setCurrentIndex(index)
        assert getattr(editor.step, field_name) == value


def test_selected_preprocess_combos_use_labels_and_tooltips_without_internal_names():
    app = _app()
    previous_language = i18n.get_language()
    i18n.set_language("ja")
    editors = [
        make_editor(OutlierRemovalStep(which="Dark")),
        make_editor(LogTransformStep(sign="positive")),
        make_editor(TemporalAverageStep(mode="trailing")),
        make_editor(
            FixedPatternRemovalStep(
                mode="subtract",
                baseline_mode="per_row",
            )
        ),
    ]
    try:
        _assert_value_combo(
            editors[0], "which_combo", "which", ("Bright", "Dark", "Both")
        )
        _assert_value_combo(
            editors[1], "sign_combo", "sign", ("negative", "positive")
        )
        _assert_value_combo(
            editors[2], "mode_combo", "mode", ("centered", "trailing")
        )
        _assert_value_combo(
            editors[3],
            "mode_combo",
            "mode",
            ("auto_inpaint", "subtract", "inpaint"),
        )
        _assert_value_combo(
            editors[3],
            "baseline_combo",
            "baseline_mode",
            ("local_median", "per_row", "global"),
        )

        tooltip_text = "\n".join(
            combo.toolTip()
            for combo in (
                editors[1].sign_combo,
                editors[2].mode_combo,
                editors[3].mode_combo,
                editors[3].baseline_combo,
            )
        )
        for internal_name in (
            "auto_inpaint",
            "cv2.inpaint",
            "local_median",
            "per_row",
            "centered:",
            "trailing:",
        ):
            assert internal_name not in tooltip_text
    finally:
        for editor in editors:
            editor.close()
            editor.deleteLater()
        app.processEvents()
        i18n.set_language(previous_language)


def test_selected_preprocess_editors_minimum_width_hint_is_at_most_240_in_ja_and_en():
    """The selected editors fit the 240 px sidebar in Japanese and English.

    Offscreen Qt has no fonts here and draws every character as a box of one
    width, which measures English labels by their character count. As in the
    other width tests, Segoe UI and Meiryo are registered and the editors are
    measured with Meiryo 9 pt.
    """
    app = _app()
    previous_language = i18n.get_language()
    previous_font = QFont(app.font())
    registered = []
    factories = (
        OutlierRemovalStep,
        LogTransformStep,
        TemporalAverageStep,
        FixedPatternRemovalStep,
    )
    try:
        for filename in ("segoeui.ttf", "meiryo.ttc"):
            path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
            if path.is_file():
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id >= 0:
                    registered.append(font_id)
        if "Meiryo" in QFontDatabase.families():
            app.setFont(QFont("Meiryo", 9))
        assert all(
            QFontMetrics(app.font()).inFontUcs4(ord(c))
            for c in "基準輝度Reference intensity"
        )
        for language in ("ja", "en"):
            i18n.set_language(language)
            for factory in factories:
                editor = make_editor(factory())
                try:
                    assert editor.minimumSizeHint().width() <= 240
                finally:
                    editor.close()
                    editor.deleteLater()
            app.processEvents()
    finally:
        i18n.set_language(previous_language)
        app.setFont(previous_font)
        for font_id in reversed(registered):
            QFontDatabase.removeApplicationFont(font_id)


def test_fixed_pattern_automatic_window_stays_zero_and_is_labelled_auto():
    """A stored automatic window (0) must stay 0 and not be shown as 3."""
    app = _app()
    previous_language = i18n.get_language()
    i18n.set_language("ja")
    editors = []
    try:
        step = FixedPatternRemovalStep(local_median_size=0)
        editor = make_editor(step)
        editors.append(editor)
        spin = editor.lmsize_spin
        assert spin.value() == spin.minimum()
        assert spin.text() == i18n.tr("自動")
        assert step.local_median_size == 0

        spin.setValue(5)
        assert step.local_median_size == 5
        spin.setValue(spin.minimum())
        assert step.local_median_size == 0

        explicit = FixedPatternRemovalStep(local_median_size=21)
        explicit_editor = make_editor(explicit)
        editors.append(explicit_editor)
        assert explicit_editor.lmsize_spin.value() == 21
        assert explicit.local_median_size == 21
    finally:
        for editor in editors:
            editor.close()
            editor.deleteLater()
        app.processEvents()
        i18n.set_language(previous_language)


def test_step_editor_controls_are_named_for_assistive_technology():
    """The enable box and the background browse button must not be unnamed."""
    from src.preprocess.steps import I0CorrectionStep

    app = _app()
    previous_language = i18n.get_language()
    editors = []
    try:
        for language in ("ja", "en", "fr"):
            i18n.set_language(language)
            editor = make_editor(I0CorrectionStep())
            editors.append(editor)
            assert editor.enabled_box.accessibleName() == i18n.tr(
                "{step}を有効にする"
            ).format(step=i18n.tr("I0 補正"))
            assert "{step}" not in editor.enabled_box.accessibleName()
            browse = editor.findChild(QPushButton, "IconButton")
            assert browse is not None
            assert browse.toolTip() == i18n.tr("背景画像を選択")
            assert browse.accessibleName() == i18n.tr("背景画像を選択")
    finally:
        for editor in editors:
            editor.close()
            editor.deleteLater()
        app.processEvents()
        i18n.set_language(previous_language)


def test_preview_selection_dragged_past_the_image_is_clipped_to_the_image():
    """A drag that leaves the image must still emit a rectangle inside it."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QImage, QMouseEvent
    from src.gui.preprocess.preview_pane import ZoomGraphicsView

    app = _app()
    view = ZoomGraphicsView()
    view.resize(240, 200)
    image = QImage(40, 30, QImage.Format_Grayscale8)
    image.fill(128)
    view.set_image(image)
    view.show()
    app.processEvents()
    view.set_roi_mode(True)
    selected = []
    view.roi_selected.connect(lambda x, y, w, h: selected.append((x, y, w, h)))

    def mouse(kind, scene_x, scene_y):
        position = QPointF(view.mapFromScene(QPointF(scene_x, scene_y)))
        buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
        return QMouseEvent(
            kind, position, view.mapToGlobal(position.toPoint()),
            Qt.LeftButton, buttons, Qt.NoModifier)

    view.mousePressEvent(mouse(QEvent.MouseButtonPress, -15.0, -12.0))
    view.mouseMoveEvent(mouse(QEvent.MouseMove, 70.0, 55.0))
    view.mouseReleaseEvent(mouse(QEvent.MouseButtonRelease, 70.0, 55.0))

    assert len(selected) == 1
    x, y, w, h = selected[0]
    assert x >= 0 and y >= 0
    assert x + w <= 40 and y + h <= 30
    assert w >= 38 and h >= 28
    view.close()


def test_preview_wheel_without_vertical_delta_does_not_zoom():
    """A horizontal-only or zero-delta wheel event must neither zoom nor sync."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QImage, QWheelEvent
    from src.gui.preprocess.preview_pane import ZoomGraphicsView

    app = _app()
    view = ZoomGraphicsView()
    view.resize(240, 200)
    image = QImage(40, 30, QImage.Format_Grayscale8)
    image.fill(128)
    view.set_image(image)
    view.show()
    app.processEvents()
    zoomed = []
    view.zoom_changed.connect(lambda factor, pivot: zoomed.append(factor))

    def wheel(dx, dy):
        position = QPointF(60.0, 50.0)
        return QWheelEvent(
            position, view.mapToGlobal(position.toPoint()), QPoint(0, 0),
            QPoint(dx, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)

    view.wheelEvent(wheel(0, 120))
    view.wheelEvent(wheel(0, 120))
    assert view._zoom_level == 2
    assert zoomed == [1.25, 1.25]

    for dx, dy in ((120, 0), (-120, 0), (0, 0)):
        event = wheel(dx, dy)
        view.wheelEvent(event)
        assert not event.isAccepted()
    assert view._zoom_level == 2
    assert zoomed == [1.25, 1.25]

    view.wheelEvent(wheel(0, -120))
    assert view._zoom_level == 1
    assert zoomed == [1.25, 1.25, 0.8]
    view.close()
