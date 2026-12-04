"""Device-pixel crosses and unchanged raster exports."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QTransform

from src.core.dic_engine import DICResult
from src.gui.app_window import _SubsetMarkerLayer, _SubsetMarkerLayerData


def _result(offset=0.0, correlation=0.95):
    x = np.array([[30.125, 70.5]]) + offset
    y = np.array([[30.25, 40.75]])
    return DICResult(
        displacements=np.full((1, 2, 2), 2.0),
        correlation=np.full((1, 2), correlation),
        exx=np.zeros((1, 2)), eyy=np.zeros((1, 2)), exy=np.zeros((1, 2)),
        grid_x=x, grid_y=y, backend="test")


def _prepare(w, monkeypatch, *, mode="subset_after", result=None):
    # Set controls without triggering work on a partially prepared fixture.
    with QSignalBlocker(w._chk_only_moving):
        w._chk_only_moving.setChecked(False)
    w._analysis_params = SimpleNamespace(
        step_size=10, subset_size=41, method="ZNCC")
    w._current_frame = np.full((96, 144, 3), 190, np.uint8)
    w._reference_frame = w._current_frame.copy()
    w._current_result = _result() if result is None else result
    w._results = [w._current_result]
    w._image_size = (96, 144)
    w._presented_frame_index = None
    w._pending_playback_display = None
    w._shell_tab_active = True
    monkeypatch.setattr(w, "_selected_display_mode", lambda: mode)
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "exx")
    monkeypatch.setattr(w, "_current_roi", lambda: None)
    monkeypatch.setattr(w, "_select_result_for_mode", lambda raw, _mode: raw)
    monkeypatch.setattr(w, "_update_stats_label", lambda *_: None)
    monkeypatch.setattr(w, "_update_quality_summary", lambda *_: None)
    monkeypatch.setattr(w, "_update_colorbar", lambda *_: None)
    monkeypatch.setattr(w, "_blend_overlay", lambda *_: None)
    monkeypatch.setattr(w, "_draw_vectors", lambda *_: None)
    monkeypatch.setattr(w, "_refresh_subset_picking", lambda: None)
    # These tests inspect one already prepared marker/image publication.
    # Worker scheduling is exercised by test_interactive_result_preparation.
    monkeypatch.setattr(w, "_prepare_playback_result", lambda *_args, **_kwargs: True)
    return w._current_result


def _rgba(image):
    converted = image.convertToFormat(QImage.Format_RGBA8888)
    raw = np.frombuffer(converted.constBits(), np.uint8,
                        count=converted.sizeInBytes())
    return raw.reshape(converted.height(), converted.bytesPerLine())[
        :, :converted.width() * 4].reshape(converted.height(), converted.width(), 4).copy()


def _lines(payload):
    return [line for group in payload.groups.values() for line in group]


class _PainterSpy:
    def __init__(self, transform=None):
        self.events = []
        self.pen = None
        self.transform = QTransform() if transform is None else transform

    def deviceTransform(self):
        return QTransform(self.transform)

    def save(self):
        self.events.append(("save",))

    def restore(self):
        self.events.append(("restore",))

    def setClipRect(self, *args):
        self.events.append(("clip", *args))

    def setRenderHint(self, *args):
        self.events.append(("hint", *args))

    def setPen(self, pen):
        self.pen = QPen(pen)

    def drawLines(self, lines):
        self.events.append(("lines", self.pen, list(lines)))

    def drawImage(self, *args):
        self.events.append(("image", *args))


@pytest.mark.parametrize("zoom", [0.25, 1.0, 4.0, 20.0])
@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_live_core_is_one_physical_pixel_at_zoom_and_dpr(app, tmp_path, zoom, dpr):
    data = _SubsetMarkerLayerData()
    data.rect = QRectF(-1024, -1024, 2048, 2048)
    data.add_cross(None, 0, 0, 40, (0, 255, 0), 1, 2048, 2048)
    layer = _SubsetMarkerLayer()
    layer.set_payload(data)
    image = QImage(256, 256, QImage.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.white)
    painter = QPainter(image)
    try:
        # Put the centre at physical (128,128), independently of DPR/zoom.
        painter.translate(128 / dpr, 128 / dpr)
        painter.scale(zoom, zoom)
        layer.paint(painter, None)
    finally:
        painter.end()
    pixels = _rgba(image)
    probe = 128 + min(20, int(20 * zoom * dpr))
    horizontal = pixels[123:134, probe, :3]
    vertical = pixels[probe, 123:134, :3]
    assert np.count_nonzero(np.any(horizontal != 255, axis=1)) == 1
    assert np.count_nonzero(np.any(vertical != 255, axis=1)) == 1
    assert image.save(str(tmp_path / f"cross_z{zoom:g}_d{dpr:g}.png"))


@pytest.mark.parametrize("zoom", [0.25, 1.0, 4.0, 20.0])
@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_mudic_outline_is_three_physical_pixels_with_one_pixel_core_and_clip(
        app, tmp_path, zoom, dpr):
    scale = zoom * dpr
    black = (0, 0, 0)
    magenta_bgr = (208, 64, 255)
    magenta_rgb = (255, 64, 208)
    for clipped in (False, True):
        data = _SubsetMarkerLayerData()
        # The small rect maps to physical [124,132) on both axes. Its four
        # edges clip the cross arms, while the unclipped probe avoids the
        # intersection and square caps even at the smallest scale.
        data.rect = (QRectF(-4 / scale, -4 / scale, 8 / scale, 8 / scale)
                     if clipped else QRectF(-1024, -1024, 2048, 2048))
        data.add_cross(None, 0, 0, 40, black, 3, 2048, 2048)
        data.add_cross(None, 0, 0, 40, magenta_bgr, 1, 2048, 2048)
        layer = _SubsetMarkerLayer()
        layer.set_payload(data)
        image = QImage(256, 256, QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.white)
        painter = QPainter(image)
        try:
            painter.translate(128 / dpr, 128 / dpr)
            painter.scale(zoom, zoom)
            painter.setClipRect(QRectF(-1024, -1024, 2048, 2048))
            painter.setPen(QPen(Qt.blue, 2))
            previous_transform = painter.worldTransform()
            previous_clip = painter.clipBoundingRect()
            previous_pen = painter.pen()
            previous_hints = painter.renderHints()
            layer.paint(painter, None)
            assert painter.worldTransform() == previous_transform
            assert painter.clipBoundingRect() == previous_clip
            assert painter.pen() == previous_pen
            assert painter.renderHints() == previous_hints
        finally:
            painter.end()
        pixels = _rgba(image)
        probe = 130 if clipped else 128 + min(20, int(20 * scale))
        horizontal = pixels[123:134, probe, :3]
        vertical = pixels[probe, 123:134, :3]
        expected = np.array([black, magenta_rgb, black], dtype=np.uint8)
        for cross_section in (horizontal, vertical):
            nonwhite = np.flatnonzero(np.any(cross_section != 255, axis=1))
            np.testing.assert_array_equal(nonwhite, [4, 5, 6])
            np.testing.assert_array_equal(cross_section[nonwhite], expected)
        if clipped:
            assert np.all(pixels[:124, :, :3] == 255)
            assert np.all(pixels[132:, :, :3] == 255)
            assert np.all(pixels[:, :124, :3] == 255)
            assert np.all(pixels[:, 132:, :3] == 255)
            for row, col in ((128, 124), (128, 131), (124, 128), (131, 128)):
                np.testing.assert_array_equal(pixels[row, col, :3], magenta_rgb)
        suffix = "clip" if clipped else "width"
        assert image.save(str(tmp_path / f"mudic_{suffix}_z{zoom:g}_d{dpr:g}.png"))


@pytest.mark.parametrize("sx,sy,tx", [
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (float("nan"), 1.0, 0.0), (float("inf"), 1.0, 0.0),
    (1.0, 1.0, float("nan")),
])
def test_invalid_device_transform_does_not_draw_or_change_painter(app, sx, sy, tx):
    data = _SubsetMarkerLayerData()
    data.rect = QRectF(0, 0, 100, 100)
    data.add_cross(None, 30, 30, 4, (0, 0, 0), 3, 100, 100)
    data.add_cross(None, 30, 30, 4, (208, 64, 255), 1, 100, 100)
    layer = _SubsetMarkerLayer()
    layer.set_payload(data)
    painter = _PainterSpy(QTransform(sx, 0, 0, sy, tx, 0))
    layer.paint(painter, None)
    assert painter.events == []


def test_layer_paints_outlines_then_exact_colour_cores_then_decorations(app):
    data = _SubsetMarkerLayerData()
    data.rect = QRectF(0, 0, 100, 100)
    data.add_cross(None, 30, 30, 4, (208, 64, 255), 1, 100, 100)
    data.add_cross(None, 30, 30, 4, (0, 0, 0), 3, 100, 100)
    data.add_cross(None, 60, 60, 4, (0, 200, 30), 1, 100, 100)
    data.set_decoration(np.zeros((100, 100, 4), np.uint8))
    layer = _SubsetMarkerLayer()
    layer.set_payload(data)
    painter = _PainterSpy(QTransform.fromScale(2.0, 2.0))
    layer.paint(painter, None)
    strokes = [event for event in painter.events if event[0] == "lines"]
    assert [event[1].widthF() for event in strokes] == [1.5, 0.0, 0.0]
    assert [event[1].isCosmetic() for event in strokes] == [False, True, True]
    assert strokes[0][1].widthF() * 2.0 == 3.0
    assert [event[1].color().getRgb()[:3] for event in strokes] == [
        (0, 0, 0), (255, 64, 208), (30, 200, 0)]
    assert ("hint", QPainter.Antialiasing, False) in painter.events
    assert ("hint", QPainter.SmoothPixmapTransform, False) in painter.events
    assert [event[0] for event in painter.events][-2:] == ["image", "restore"]
    assert layer.acceptedMouseButtons() == Qt.NoButton
    assert not layer.acceptHoverEvents()


@pytest.mark.parametrize("count", [400, 25600])
def test_dense_markers_keep_all_points_in_one_scene_item(main_window, count):
    view = main_window._viewport
    data = _SubsetMarkerLayerData()
    data.rect = QRectF(0, 0, 200, 200)
    for n in range(count):
        data.add_cross(None, n % 160, n // 160, 4, (0, 255, 0), 1, 200, 200)
    image = QImage(200, 200, QImage.Format_RGB32)
    image.fill(Qt.white)
    before = len(view.scene().items())
    view.set_result_image(image, data)
    assert len(view.scene().items()) == before == 2
    assert len(_lines(data)) == 2 * count
    spy = _PainterSpy()
    view._subset_marker_layer.paint(spy, None)
    calls = [event for event in spy.events if event[0] == "lines"]
    assert len(calls) == 1
    assert len(calls[0][2]) == 2 * count
    assert calls[0][1].widthF() == 0.0


@pytest.mark.parametrize("x,y,accepted", [
    (float("nan"), 30, False), (30, float("inf"), False),
    (-4, 30, False), (103, 30, False), (-3, 30, True),
    (30.125, 30.25, True),
])
def test_marker_visibility_and_subpixel_centres_match_raster_contract(x, y, accepted):
    data = _SubsetMarkerLayerData()
    data.add_cross(None, x, y, 3, (0, 255, 0), 1, 100, 100)
    assert len(_lines(data)) == (2 if accepted else 0)
    if accepted:
        horizontal, vertical = _lines(data)
        assert (horizontal.x1() + horizontal.x2()) / 2 == x
        assert horizontal.y1() == horizontal.y2() == y
        assert vertical.x1() == vertical.x2() == x
        assert (vertical.y1() + vertical.y2()) / 2 == y


@pytest.mark.parametrize("moving_only", [False, True])
def test_live_geometry_uses_the_same_movement_filter_and_quality_colours(
        main_window, monkeypatch, moving_only):
    w = main_window
    result = _prepare(w, monkeypatch)
    result.displacements[0, 0] = (0.25, 0)
    result.correlation[0] = [0.1, 0.99]
    with QSignalBlocker(w._chk_only_moving), QSignalBlocker(w._spin_move_threshold):
        w._chk_only_moving.setChecked(moving_only)
        w._spin_move_threshold.setValue(1.0)
    data = _SubsetMarkerLayerData()
    canvas = w._current_frame.copy()
    w._draw_subsets(canvas, result, marker_sink=data)
    expected = [1] if moving_only else [0, 1]
    assert len(_lines(data)) == 2 * len(expected)
    for col in expected:
        colour = w._quality_color(float(result.correlation[0, col]))
        horizontal = data.groups[(0, colour)][0]
        assert (horizontal.x1() + horizontal.x2()) / 2 == result.grid_x[0, col]
        assert horizontal.y1() == result.grid_y[0, col]
        assert horizontal.length() == 8
    np.testing.assert_array_equal(canvas, w._current_frame)


def test_mudic_keeps_magenta_and_black_outline(main_window, monkeypatch):
    w = main_window
    result = _prepare(w, monkeypatch, result=_result(correlation=np.nan))
    w._analysis_params.method = "muDIC"
    data = _SubsetMarkerLayerData()
    w._draw_subsets(w._current_frame.copy(), result, marker_sink=data)
    assert set(data.groups) == {(0, (208, 64, 255)), (3, (0, 0, 0))}
    assert all(len(lines) == 4 for lines in data.groups.values())
    w._analysis_params.method = "ZNCC"
    failed = _SubsetMarkerLayerData()
    w._draw_subsets(w._current_frame.copy(), result, marker_sink=failed)
    assert set(failed.groups) == {(0, (0, 0, 220))}


@pytest.mark.parametrize("thin", [False, True])
@pytest.mark.parametrize("method", ["ZNCC", "muDIC"])
def test_raster_default_keeps_original_width_antialiasing_and_fixed_point_coordinates(
        main_window, monkeypatch, thin, method):
    w = main_window
    result = _prepare(w, monkeypatch, result=_result(
        correlation=np.nan if method == "muDIC" else 0.95))
    w._analysis_params.method = method
    calls = []
    monkeypatch.setattr(cv2, "line", lambda _canvas, *args: calls.append(args))
    w._draw_subsets(w._current_frame.copy(), result, thin=thin)
    core_width = 1 if thin else 2  # existing subset-size-41 raster contract
    widths = [args[3] for args in calls]
    expected = (([core_width + 2] * 2 + [core_width] * 2) * 2
                if method == "muDIC" else [core_width] * 4)
    assert widths == expected
    assert all(args[4:] == (cv2.LINE_AA, 4) for args in calls)
    assert calls[0][:2] == ((418, 484), (546, 484))


@pytest.mark.parametrize("mode", ["subset_after", "subset_corrected", "vectors"])
def test_live_snapshot_uses_selected_result_while_default_export_stays_baked(
        main_window, monkeypatch, mode):
    w = main_window
    raw = _prepare(w, monkeypatch, mode=mode)
    chosen = raw if mode == "subset_after" else _result(offset=3.0)
    monkeypatch.setattr(w, "_select_result_for_mode", lambda _raw, _mode: chosen)
    w._update_display()
    data = w._viewport._subset_marker_layer._payload
    assert data is not None
    assert len(_lines(data)) == 4
    assert (_lines(data)[0].x1() + _lines(data)[0].x2()) / 2 == chosen.grid_x[0, 0]
    shown_background = _rgba(w._viewport._pixmap_item.pixmap().toImage())[:, :, :3]
    np.testing.assert_array_equal(shown_background, w._current_frame)
    for update_panels in (False, True):
        exported = w._compose_display_image(update_side_panels=update_panels)
        expected = w._current_frame.copy()
        w._draw_subsets(expected, chosen, thin=(mode == "vectors"))
        np.testing.assert_array_equal(exported, expected)
    assert w._viewport._subset_marker_layer._payload is data
    assert getattr(w, "_live_subset_markers", None) is None


def test_nested_export_ignores_the_live_collector(main_window, monkeypatch):
    w = main_window
    result = _prepare(w, monkeypatch)
    live = _SubsetMarkerLayerData()
    monkeypatch.setattr(w, "_live_subset_markers", live, raising=False)
    exported = w._compose_display_image(update_side_panels=False)
    expected = w._current_frame.copy()
    w._draw_subsets(expected, result)
    np.testing.assert_array_equal(exported, expected)
    assert not live.groups
    assert live.rect.isNull()
    assert live.decoration is None


def test_heatmap_keeps_pins_above_image_without_crosses(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch, mode="heatmap_raw")
    w._viewport._pins, w._viewport._active_pin = [(0, 0)], 0
    w._update_display()
    payload = w._viewport._subset_marker_layer._payload
    assert not payload.groups
    assert payload.decoration is not None
    assert w._viewport._subset_marker_layer.isVisible()
    assert w._viewport.pins() == [(0, 0)]


def test_hover_and_pins_keep_raster_geometry_and_layer_order(main_window, monkeypatch):
    from src.gui.plot_export import pin_color_bgr

    w = main_window
    result = _prepare(w, monkeypatch)
    w._viewport._selected_row, w._viewport._selected_col = 0, 0
    w._viewport._pins, w._viewport._active_pin = [(0, 0), (0, 1)], 1
    records = []

    def capture(kind, colour_index):
        def draw(canvas, *args):
            records.append((kind, canvas.shape[2], args[:colour_index],
                            args[colour_index], args[colour_index + 1:]))
            return canvas
        return draw

    with monkeypatch.context() as patcher:
        patcher.setattr(cv2, "circle", capture("circle", 2))
        patcher.setattr(cv2, "putText", capture("text", 4))
        for channels in (3, 4):
            canvas = np.zeros((96, 144, channels), np.uint8)
            w._draw_selected_subset_highlight(canvas, result)
            w._draw_pinned_subset_markers(canvas, result)
    three = [r for r in records if r[1] == 3]
    four = [r for r in records if r[1] == 4]
    assert len(three) == len(four) == 14
    for old, live in zip(three, four):
        assert old[0] == live[0]
        assert old[2] == live[2]
        assert live[3] == (*old[3], 255)
        assert old[4] == live[4]
    circles = [r for r in three if r[0] == "circle"]
    assert [r[2][1] for r in circles] == [128, 112, 144, 128, 32, 144, 128, 64]
    assert [r[3] for r in circles] == [
        (0, 0, 0), (0, 220, 255), (0, 0, 0), pin_color_bgr(0), pin_color_bgr(0),
        (0, 0, 0), pin_color_bgr(1), pin_color_bgr(1)]
    w._update_display()
    payload = w._viewport._subset_marker_layer._payload
    assert payload.decoration is not None
    assert payload.decoration.format() == QImage.Format_RGBA8888_Premultiplied
    assert np.any(_rgba(payload.decoration)[:, :, 3] > 0)
    assert payload.decoration.pixelColor(143, 0).alpha() == 0
    assert payload.decoration.pixelColor(70, 41).getRgb()[:3] == tuple(reversed(pin_color_bgr(1)))
    assert (w._viewport.selected_subset(), w._viewport.pins(),
            w._viewport.active_pin_index()) == ((0, 0), [(0, 0), (0, 1)], 1)


@pytest.mark.parametrize("transition", ["image", "heatmap", "no_result", "no_frames"])
def test_old_markers_do_not_survive_unrelated_image_or_result_clear(
        main_window, monkeypatch, transition):
    w = main_window
    _prepare(w, monkeypatch)
    w._update_display()
    old = w._viewport._subset_marker_layer._payload
    assert old.groups
    if transition == "image":
        image = QImage(48, 32, QImage.Format_RGB32)
        image.fill(Qt.white)
        w._viewport.set_image(image)
    else:
        if transition == "heatmap":
            monkeypatch.setattr(w, "_selected_display_mode", lambda: "heatmap_raw")
        else:
            w._current_result = None
            if transition == "no_frames":
                w._current_frame = w._reference_frame = None
        w._update_display()
    current = w._viewport._subset_marker_layer._payload
    assert current is not old
    assert current is None or not current.groups
    assert not w._viewport._subset_marker_layer.isVisible()


def test_composition_failure_keeps_the_previous_image_marker_pair(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    w._update_display()
    old = w._viewport._subset_marker_layer._payload
    old_pixels = _rgba(w._viewport._pixmap_item.pixmap().toImage())

    def fail(*, update_side_panels):
        assert update_side_panels is True
        raise RuntimeError("deliberate composition failure")

    monkeypatch.setattr(w, "_compose_display_image", fail)
    with pytest.raises(RuntimeError, match="deliberate composition failure"):
        w._update_display()
    assert w._viewport._subset_marker_layer._payload is old
    np.testing.assert_array_equal(_rgba(w._viewport._pixmap_item.pixmap().toImage()), old_pixels)
    assert getattr(w, "_live_subset_markers", None) is None


def test_frame_publication_keeps_the_single_argument_image_hook(main_window, monkeypatch):
    w = main_window
    _prepare(w, monkeypatch)
    images = []
    original = w._viewport.set_image

    def publish(image):
        images.append(image.copy())
        original(image)

    monkeypatch.setattr(w._viewport, "set_image", publish)
    w._update_display()
    old = w._viewport._subset_marker_layer._payload
    w._current_result = _result(offset=8)
    w._current_frame = np.full((96, 144, 3), 25, np.uint8)
    w._update_display()
    current = w._viewport._subset_marker_layer._payload
    assert len(images) == 2
    assert current is not old
    assert _rgba(images[-1])[0, 0, :3].tolist() == [25, 25, 25]
    assert (_lines(current)[0].x1() + _lines(current)[0].x2()) / 2 == 38.125
