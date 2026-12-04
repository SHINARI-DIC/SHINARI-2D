"""Screen-only publication, CPU export isolation, and viewport fallback."""
import gc
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from PySide6.QtCore import QRectF, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QGraphicsObject, QWidget

from src.core.dic_engine import DICResult
from src.gui.app_window import ZoomGraphicsView, _SubsetMarkerLayerData


def _screen_state(w, monkeypatch):
    yy, xx = np.indices((80, 100), dtype=np.float32)
    data = np.sin(xx / 10).astype(np.float32)
    result = DICResult(displacements=np.zeros((80, 100, 2), np.float32),
                       correlation=np.ones_like(data), exx=data,
                       eyy=np.zeros_like(data), exy=np.zeros_like(data),
                       grid_x=10 + xx * 2, grid_y=10 + yy * 2)
    w._current_frame = np.full((190, 230), 100, np.uint8)
    w._current_result = result
    monkeypatch.setattr(w, "_selected_display_mode", lambda: "heatmap_raw")
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "exx")
    monkeypatch.setattr(w, "_select_result_for_mode", lambda result, _mode: result)
    monkeypatch.setattr(w, "_draw_style", lambda: "cell_follow")
    monkeypatch.setattr(w, "_resolve_overlay_range", lambda *_: (-1., 1.))
    monkeypatch.setattr(w, "_render_step_size", lambda: 2)
    monkeypatch.setattr(w, "_update_quality_summary", lambda *_: None)
    monkeypatch.setattr(w, "_prepare_playback_result", lambda *_: True)
    monkeypatch.setattr(w, "_refresh_subset_picking", lambda: None)
    return result


def test_live_mesh_does_not_enter_direct_export(main_window, monkeypatch):
    w = main_window
    result = _screen_state(w, monkeypatch)
    before = {name: getattr(result, name).tobytes() for name in
              ("displacements", "correlation", "exx", "grid_x", "grid_y")}
    expected = w._compose_display_image(update_side_panels=False)
    sink = []
    monkeypatch.setattr(w, "_live_heatmap_payload", sink, raising=False)
    actual = w._compose_display_image(update_side_panels=False)
    assert sink == []
    np.testing.assert_array_equal(actual, expected)
    background = w._compose_display_image(update_side_panels=True)
    assert len(sink) == 1
    mesh, opacity = sink[0]
    assert mesh.style == "cell_follow" and mesh.image_size == (230, 190)
    assert opacity == w._slider_opacity.value() / 100.
    np.testing.assert_array_equal(background, np.full_like(background, 100))
    for name, original in before.items():
        assert getattr(result, name).tobytes() == original


def test_result_publication_pairs_background_and_mesh_then_clears(main_window, monkeypatch):
    w = main_window
    _screen_state(w, monkeypatch)
    events = []
    item = SimpleNamespace(clear=lambda: events.append("clear"),
                           publish=lambda *args: events.append(("publish", args)) or True)
    monkeypatch.setattr(w._viewport, "_gpu_heatmap_item", item)
    monkeypatch.setattr(w._viewport, "prepare_gpu_heatmap", lambda: True)
    monkeypatch.setattr(w._viewport, "set_image",
                        lambda image: events.append(("image", image.size())) or item.clear())
    w._update_display()
    assert events[0][0] == "image" and events[1] == "clear"
    assert events[2][0] == "publish" and events[2][1][0].style == "cell_follow"
    assert w._live_heatmap_payload is None
    events.clear()
    monkeypatch.setattr(w, "_selected_display_mode", lambda: "subset_before")
    w._update_display()
    assert events[0][0] == "image" and events[1] == "clear" and len(events) == 2


def test_live_bgr_publication_matches_rgb_oracle_and_retains_pixels(main_window, monkeypatch):
    """The screen boundary preserves channels, padded rows and owner lifetime."""
    w = main_window
    _screen_state(w, monkeypatch)
    monkeypatch.setattr(w._viewport, "prepare_gpu_heatmap", lambda: False)
    original_set_image = w._viewport.set_image
    captured = []

    def publish(image):
        captured.append(image)
        original_set_image(image)

    def rgb_pixels(image):
        rgb = image.convertToFormat(QImage.Format_RGB888)
        rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
        return rows[:, :rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3).copy()

    monkeypatch.setattr(w._viewport, "set_image", publish)
    pending = []
    monkeypatch.setattr(w, "_compose_display_image", lambda **_kwargs: pending.pop())
    # A three-channel slice of a four-channel image has a noncontiguous pixel
    # stride. The odd width also exercises QImage's padded converted RGB rows.
    for channels in (3, 4):
        yy, xx = np.indices((9, 13), dtype=np.uint8)
        storage = np.empty((9, 13, channels), np.uint8)
        storage[..., 0] = xx * 7 + yy
        storage[..., 1] = yy * 11 + 19
        storage[..., 2] = 231 - xx * 5
        if channels == 4:
            storage[..., 3] = 255
        source = storage[..., :3]
        source.setflags(write=False)
        owner_ref = weakref.ref(storage)
        expected_rgb = np.stack((source[..., 2], source[..., 1], source[..., 0]), axis=-1)
        pending.append(source)
        w._update_display()
        assert not pending and len(captured) == 1
        image = captured.pop()
        del source, storage
        gc.collect()
        if channels == 3:
            assert owner_ref() is not None
        np.testing.assert_array_equal(rgb_pixels(image), expected_rgb)
        del image
        gc.collect()
        assert owner_ref() is None
        np.testing.assert_array_equal(rgb_pixels(w._viewport._pixmap_item.pixmap().toImage()),
                                      expected_rgb)


class _Viewport(QWidget):
    ready = Signal(bool)
    failed = Signal(str)

    def cleanup(self):
        self.cleaned = True


class _Item(QGraphicsObject):
    failed = Signal(str)

    def __init__(self, viewport):
        super().__init__()
        self.closed = False
        self.mesh = None
        self.field_opacity = .6

    def boundingRect(self):
        return QRectF()

    def paint(self, *_args):
        pass

    def clear(self):
        self.mesh = None

    def publish(self, mesh, opacity):
        self.mesh, self.field_opacity = mesh, opacity
        return True

    def close(self):
        self.closed = True


def test_failed_hardware_keeps_notice_and_recovers_raster_view(app, monkeypatch):
    from src.gui import gpu_heatmap
    monkeypatch.setattr(QApplication, "platformName", lambda: "windows")
    monkeypatch.setattr(gpu_heatmap, "supported_platform", lambda: True)
    monkeypatch.setattr(gpu_heatmap, "hardware_context_decision", lambda: (True, "probe"))
    monkeypatch.setattr(gpu_heatmap, "GpuHeatmapViewport", _Viewport)
    monkeypatch.setattr(gpu_heatmap, "GpuHeatmapItem", _Item)
    view = ZoomGraphicsView()
    try:
        notice = view._preparation_notice
        view.set_preparation_message("preparing")
        assert not view.prepare_gpu_heatmap()
        viewport, item = view._gpu_heatmap_viewport, view._gpu_heatmap_item
        assert notice.parent() is viewport and not notice.isHidden()
        viewport.ready.emit(False)
        app.processEvents()
        assert view._gpu_heatmap_disabled and view._gpu_heatmap_item is None
        assert item.closed and viewport.cleaned
        assert type(view.viewport()) is QWidget and notice.parent() is view.viewport()
        assert view.preparation_message() == "preparing"
        assert not view.prepare_gpu_heatmap()
        view.set_result_image(QImage(10, 10, QImage.Format_RGB888), _SubsetMarkerLayerData())
        assert view._pixmap_item.pixmap().size().width() == 10
    finally:
        view.close()


def test_refused_hardware_probe_never_adds_an_opengl_viewport(app, monkeypatch):
    # Adding one to a shown window would recreate that window for nothing.
    from src.gui import gpu_heatmap
    monkeypatch.setattr(QApplication, "platformName", lambda: "windows")
    monkeypatch.setattr(gpu_heatmap, "supported_platform", lambda: True)
    monkeypatch.setattr(gpu_heatmap, "hardware_context_decision",
                        lambda: (False, "software renderer"))
    monkeypatch.setattr(gpu_heatmap, "GpuHeatmapViewport",
                        lambda *_a: pytest.fail("viewport created without hardware OpenGL"))
    view = ZoomGraphicsView()
    try:
        raster = view.viewport()
        assert not view.prepare_gpu_heatmap()
        assert view._gpu_heatmap_disabled and view.viewport() is raster
        assert not view.prepare_gpu_heatmap()
    finally:
        view.close()


def test_shell_window_gets_its_opengl_surface_before_the_first_show(app, monkeypatch):
    from src.gui import gpu_heatmap, shell_window
    primed = []
    monkeypatch.setattr(shell_window, "prime_window_surface",
                        lambda window: primed.append(window.isVisible()))
    monkeypatch.setattr(shell_window.ShellWindow, "add_project_tab", lambda self: None)
    window = shell_window.ShellWindow()
    try:
        assert primed == [False]
    finally:
        window.deleteLater()
    # Off Windows, or without hardware OpenGL, nothing is added.
    monkeypatch.setattr(gpu_heatmap, "hardware_context_decision", lambda: (False, "none"))
    plain = QWidget()
    assert not gpu_heatmap.prime_window_surface(plain)
    assert not plain.findChildren(gpu_heatmap.QOpenGLWidget)


def test_failed_gpu_keeps_last_complete_heatmap_while_next_frame_waits(main_window, app, monkeypatch):
    from src.gui.heatmap_mesh import rasterize_mesh
    w = main_window
    result = _screen_state(w, monkeypatch)
    view = w._viewport
    item = _Item(view)
    view._scene.addItem(item)
    view._gpu_heatmap_item = item
    monkeypatch.setattr(view, "prepare_gpu_heatmap", lambda: True)
    w._update_display()
    assert item.mesh is not None
    expected = rasterize_mesh(np.full((190, 230, 3), 100, np.uint8), item.mesh, item.field_opacity)
    assert np.any(expected != 100)
    # Controls can already describe a newer request. Recovery must use the
    # last published mesh, without calling its potentially expensive selector.
    w._pending_playback_display = ("waiting",)
    monkeypatch.setattr(w, "_resume_pending_playback_display", lambda: None)
    monkeypatch.setattr(w, "_select_result_for_mode",
                        lambda *_: (_ for _ in ()).throw(AssertionError("must not prepare new result")))
    view.disable_gpu_heatmap("simulated driver failure")
    app.processEvents()
    image = view._pixmap_item.pixmap().toImage().convertToFormat(QImage.Format_BGR888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    actual = pixels[:, :image.width() * 3].reshape(image.height(), image.width(), 3)
    np.testing.assert_array_equal(actual, expected)
    assert w._current_result is result and w._pending_playback_display == ("waiting",)
    assert item.closed and view._gpu_heatmap_disabled

