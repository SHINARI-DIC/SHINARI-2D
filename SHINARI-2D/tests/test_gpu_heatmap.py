import gc
import weakref
from types import SimpleNamespace, MethodType

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QTransform, QVector3D
from src.gui.heatmap_mesh import fixed_mesh, follow_mesh, dual_vertices
from src.gui.heatmap_mesh import rasterize_mesh
from src.gui.gpu_heatmap import hardware_decision, image_to_clip
from src.gui import gpu_heatmap as GH
from src.gui.overlay_render import paint_cell_quads
from src.gui import app_window as AW


@pytest.mark.parametrize("case", ["regular", "missing", "folded", "rounded"])
def test_follow_retains_every_cpu_quad_and_painter_order(case):
    rng = np.random.default_rng(20261027)
    rr, cc = np.indices((19, 23), dtype=float)
    gx, gy = 5 * cc - 12 + .21 * rr, 4 * rr - 9 + 2 * np.sin(cc / 7)
    if case == "missing":
        gx[6, 7] = np.nan
        gy[12, 8] = np.inf
    if case == "folded":
        gx[5:8, 6:9] -= 15
        gy[10:13, 4:7] += 12
    if case == "rounded":
        gx += rng.choice([-.5, .0, .5], gx.shape)
        gy += rng.choice([-.5, .0, .5], gy.shape)
    valid = rng.random(gx.shape) > .12
    norm = rng.integers(0, 256, gx.shape, dtype=np.uint8)
    lut = rng.integers(0, 256, (256, 3), dtype=np.uint8)
    mesh = follow_mesh(gx, gy, norm, valid, lut, (80, 100))
    vx, vy, finite = dual_vertices(gx, gy)
    actual, expected = np.zeros((80, 100, 3), np.uint8), np.zeros((80, 100, 3), np.uint8)
    paint_cell_quads(expected, vx, vy, finite & valid, norm, lut)
    for quad, source_id in zip(mesh.quads, mesh.source_ids):
        cv2.fillConvexPoly(actual, quad.astype(np.int32), tuple(map(int, lut[norm.ravel()[source_id]])), lineType=cv2.LINE_8)
    np.testing.assert_array_equal(actual, expected)
    assert np.all(np.diff(mesh.source_ids) > 0)
    assert mesh.vertices.shape == (len(mesh.source_ids) * 6, 5)
    np.testing.assert_array_equal(mesh.vertices.reshape(-1, 6, 5)[..., :2],
                                  mesh.quads[:, [0, 1, 2, 0, 2, 3], :].astype(np.float32) + .5)


@pytest.mark.parametrize("step", [2., 2.5, 5., 5.25])
def test_fixed_pixel_intervals_match_original_nearest_mapping(step):
    rng = np.random.default_rng(5)
    gy, gx = np.indices((9, 13), dtype=float)
    gx, gy = 15.2 + gx * step, 11.7 + gy * step
    indices = rng.integers(0, 256, gx.shape, dtype=np.uint8)
    valid = rng.random(gx.shape) > .15
    lut = rng.integers(0, 256, (256, 3), dtype=np.uint8)
    roi = (20, 17, 40, 35)
    mesh = fixed_mesh(gx, gy, indices, valid, lut, (80, 100), roi)
    values = indices.astype(float)
    values[~valid] = np.nan
    dummy = SimpleNamespace(_slider_opacity=SimpleNamespace(value=lambda: 100),
        _resolve_overlay_range=lambda *_: (0., 255.), _selected_overlay_key=lambda: "exx",
        _overlay_interpolation_flag=lambda: cv2.INTER_NEAREST,
        _overlay_follow_deformation=lambda: False, _fixed_overlay_grid=lambda _: (gx, gy),
        _analysis_display_roi=lambda: roi, _heatmap_lut=lambda: lut,
        _heatmap_colormap=lambda: lut[:, None, :])
    if hasattr(AW.MainWindow, "_overlay_compositor"):
        dummy._overlay_compositor = MethodType(AW.MainWindow._overlay_compositor, dummy)
    expected = np.zeros((80, 100, 3), np.uint8)
    AW.MainWindow._blend_overlay(dummy, expected, values, object())
    actual = np.zeros_like(expected)
    for quad, source_id in zip(mesh.quads, mesh.source_ids):
        x0, y0 = quad[0].astype(int)
        x1, y1 = quad[2].astype(int)
        x0, y0 = max(x0, int(mesh.clip_rect[0])), max(y0, int(mesh.clip_rect[1]))
        x1, y1 = min(x1, int(mesh.clip_rect[2])), min(y1, int(mesh.clip_rect[3]))
        if x1 > x0 and y1 > y0:
            actual[y0:y1, x0:x1] = lut[indices.ravel()[source_id]]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("renderer", ["llvmpipe (LLVM 15)", "GDI Generic", "Microsoft Basic Render Driver", "SwiftShader"])
def test_software_renderers_are_rejected(renderer):
    assert not hardware_decision("vendor", renderer, "4.6")[0]


def test_hardware_identity_accepts_capability_only_not_measurement():
    accepted, reason = hardware_decision("NVIDIA Corporation", "RTX 4080 SUPER", "4.6", major=4, minor=6)
    assert accepted and "accepted" in reason
    assert not hardware_decision("Intel", "UHD 770", "3.2", major=3, minor=2)[0]


@pytest.mark.parametrize("vendor",["Microsoft Corporation","Unknown Corporation"])
def test_unknown_vendor_cannot_match_ati_inside_corporation(vendor):
    assert not hardware_decision(vendor,"unlisted renderer","4.6",major=4,minor=6)[0]


@pytest.mark.parametrize("dpr", [1., 1.25, 2.])
def test_matrix_keeps_physical_pixel_centres_with_zoom_pan_and_dpr(dpr):
    transform = QTransform(1.25 * dpr, 0., 0., 1.25 * dpr, 31. * dpr, -17. * dpr)
    matrix = image_to_clip(transform, 800 * dpr, 600 * dpr)
    point = QPointF(95.5, 275.5)
    device = transform.map(point)
    clip = matrix.map(QVector3D(point.x(), point.y(), 0.))
    np.testing.assert_allclose([clip.x(), clip.y()],
        [2 * device.x() / (800 * dpr) - 1, 1 - 2 * device.y() / (600 * dpr)], atol=1e-7)


def test_large_mesh_is_single_contiguous_payload_and_does_not_mutate_results():
    yy, xx = np.indices((89, 219), dtype=float)
    gx, gy = 95 + xx * 5, 275 + yy * 5
    before = gx.copy(), gy.copy()
    indices = np.full(gx.shape, 128, np.uint8)
    mesh = follow_mesh(gx, gy, indices, np.ones_like(gx, bool),
                       np.zeros((256, 3), np.uint8), (2048, 2048))
    assert len(mesh.source_ids) == 19491
    assert mesh.vertices.flags.c_contiguous
    assert mesh.vertices.nbytes == 19491 * 6 * 5 * 4
    np.testing.assert_array_equal(gx, before[0])
    np.testing.assert_array_equal(gy, before[1])


def _small_mesh():
    yy, xx = np.indices((3, 4), dtype=float)
    return fixed_mesh(xx*5+10, yy*5+10, np.full(xx.shape,128,np.uint8),
                      np.ones(xx.shape,bool), np.zeros((256,3),np.uint8), (40,40))


def _viewport(**values):
    base = dict(identity={"accepted":True}, is_ready=True, devicePixelRatioF=lambda:1.)
    base.update(values)
    return SimpleNamespace(**base)


def test_payload_owned_immutable_and_latest_only(app):
    item = GH.GpuHeatmapItem(_viewport())
    old = _small_mesh()
    old_ref = weakref.ref(old)
    assert item.publish(old)
    for array in (old.vertices, old.quads, old.source_ids):
        assert not array.flags.writeable
    new = _small_mesh()
    assert item.publish(new, .7)
    del old
    gc.collect()
    assert old_ref() is None
    assert item.mesh is new and item.field_opacity == .7
    assert item.opacity() == 1.  # Do not shadow QGraphicsItem's opacity API.
    assert not hasattr(item, "records")
    item.clear()
    assert item.mesh is None and not item.isVisible()
    assert item.statistics["mesh_bytes"] == 0
    item.close()
    item.close()
    assert not item.publish(new)


@pytest.mark.parametrize("state", [dict(identity=None),dict(identity={"accepted":False}),dict(is_ready=False)])
def test_publish_waits_for_hardware_ready(app, state):
    item = GH.GpuHeatmapItem(_viewport(**state))
    assert not item.publish(_small_mesh())
    assert item.mesh is None and not item.isVisible()
    item.close()


def test_failed_payload_notifies_once_and_stays_disabled(app):
    item = GH.GpuHeatmapItem(_viewport())
    failures = []
    item.failed.connect(failures.append)
    assert not item.publish(_small_mesh(), float("nan"))
    assert not item.publish(_small_mesh(), .6)
    assert len(failures) == 1
    item.close()


def test_missing_context_notifies_cpu_fallback_without_painting(app):
    item = GH.GpuHeatmapItem(_viewport())
    item.publish(_small_mesh())
    failures = []
    item.failed.connect(failures.append)
    item.paint(None, None)
    assert len(failures) == 1 and "context" in failures[0]
    assert item.statistics["paint_count"] == 0
    item.close()


def test_platform_guard_blocks_offscreen_widget(app):
    assert not GH.supported_platform()
    with pytest.raises(RuntimeError, match="unsupported"):
        GH.GpuHeatmapViewport()


def test_resource_cleanup_requires_own_context_and_is_idempotent(app, monkeypatch):
    calls = []
    owner = object()
    monkeypatch.setattr(GH, "QOpenGLContext", SimpleNamespace(currentContext=lambda:owner))
    item = GH.GpuHeatmapItem(_viewport())
    item.context = owner
    class Buffer:
        def isCreated(self): return True
        def destroy(self): calls.append("buffer")
    class Program:
        def removeAllShaders(self): calls.append("program")
    item.mesh_buffer = Buffer()
    item.quad_buffer = Buffer()
    item.vao = Buffer()
    item.mesh_program = Program()
    item.compose_program = Program()
    item.publish(_small_mesh())
    item.close()
    assert calls == ["buffer"]*3+["program"]*2
    assert item.context is None and item.mesh is None
    assert item.mesh_buffer is None and item.uploaded_generation == -1
    item.close()
    assert len(calls) == 5
    item.context = object()
    with pytest.raises(RuntimeError,match="current context"):
        item.release_resources()
    assert len(calls) == 5
    item._drop_resources()


def test_shader_failure_restores_native_paint_state_and_reports_once(app, monkeypatch):
    events = []
    context = SimpleNamespace(functions=lambda: object())
    monkeypatch.setattr(GH,"QOpenGLContext", SimpleNamespace(currentContext=lambda:context))
    item = GH.GpuHeatmapItem(_viewport())
    item.publish(_small_mesh())
    monkeypatch.setattr(item,"_save",lambda f:{"viewport":[0,0,10,10]})
    monkeypatch.setattr(item,"_restore",lambda ctx,state:events.append("restored"))
    def fail(ctx): raise RuntimeError("controlled shader failure")
    monkeypatch.setattr(item,"_initialize",fail)
    painter = SimpleNamespace(deviceTransform=lambda:QTransform(),
                              beginNativePainting=lambda:events.append("begin"),
                              endNativePainting=lambda:events.append("end"))
    failures = []
    item.failed.connect(failures.append)
    item.paint(painter,None)
    item.paint(painter,None)
    assert events == ["begin","restored","end"]
    assert len(failures)==1 and "shader" in failures[0]
    item.close()


def test_viewport_cleanup_releases_items_before_done_current(monkeypatch):
    events = []
    first = SimpleNamespace(release_resources=lambda:events.append("released"))
    proxy = SimpleNamespace(_initialization_timer=SimpleNamespace(stop=lambda:None),
                            _gl_context=SimpleNamespace(isValid=lambda:True),_items=[first],
                            makeCurrent=lambda:events.append("current"),
                            doneCurrent=lambda:events.append("done"),is_ready=True,
                            ready=SimpleNamespace(emit=lambda value:events.append(value)))
    monkeypatch.setattr(GH,"QOpenGLContext",SimpleNamespace(currentContext=lambda:proxy._gl_context))
    GH.GpuHeatmapViewport.cleanup(proxy)
    assert events == ["current","released","done",False]
    assert proxy._gl_context is None and not proxy.is_ready


@pytest.mark.parametrize("closed",[False,True])
def test_late_initialization_cannot_revive_terminal_viewport(closed):
    proxy=SimpleNamespace(failure=None if closed else "timeout", _closing=closed)
    # No context access is available: the terminal check must precede it.
    GH.GpuHeatmapViewport.initializeGL(proxy)


@pytest.mark.parametrize("current",[False,True])
def test_cleanup_survives_context_failure_or_one_item_failure(monkeypatch,current):
    events=[]
    def broken():
        events.append("broken_release")
        raise RuntimeError("controlled release failure")
    first=SimpleNamespace(release_resources=broken,_drop_resources=lambda:events.append("drop_first"))
    second=SimpleNamespace(release_resources=lambda:events.append("second_release"),
                           _drop_resources=lambda:events.append("drop_second"))
    context=SimpleNamespace(isValid=lambda:True)
    proxy=SimpleNamespace(_initialization_timer=SimpleNamespace(stop=lambda:None),
                          _gl_context=context,_items=[first,second],
                          makeCurrent=lambda:events.append("make"),doneCurrent=lambda:events.append("done"),
                          is_ready=True,ready=SimpleNamespace(emit=lambda value:events.append(value)),
                          _fail=lambda message:events.append("failed"))
    monkeypatch.setattr(GH,"QOpenGLContext",SimpleNamespace(currentContext=lambda:context if current else None))
    GH.GpuHeatmapViewport.cleanup(proxy)
    assert proxy._gl_context is None and not proxy.is_ready
    if current:
        assert events==["make","broken_release","drop_first","second_release","done",False,"failed"]
    else:
        assert events==["make","drop_first","drop_second",False]


def test_fixed_outside_grid_keeps_allocations_bounded_to_image():
    yy,xx=np.indices((2,2),dtype=float)
    mesh=fixed_mesh(xx*1.e9-5.e8, yy*1.e9-5.e8, np.zeros((2,2),np.uint8),
                    np.ones((2,2),bool),np.zeros((256,3),np.uint8),(40,40))
    assert len(mesh.source_ids)<=4
    assert mesh.clip_rect==(0.,0.,40.,40.)
    absent=fixed_mesh(xx+1.e9,yy+1.e9,np.zeros((2,2),np.uint8),
                     np.ones((2,2),bool),np.zeros((256,3),np.uint8),(40,40))
    assert absent.vertices.size==0


@pytest.mark.parametrize("style",["cell_fixed","cell_follow"])
@pytest.mark.parametrize("case",["regular","missing","overlap"])
@pytest.mark.parametrize("alpha",[0.,.01,.26,.6,.99,1.])
def test_snapshot_raster_fallback_matches_unchanged_cpu(style,case,alpha):
    rng=np.random.default_rng(2033)
    yy,xx=np.indices((7,9),dtype=float)
    gx,gy=8.2+xx*5+.17*yy, 6.7+yy*4+.3*np.sin(xx)
    norm=rng.integers(0,256,gx.shape,dtype=np.uint8)
    values=norm.astype(float)
    if case=="missing":
        values[3,4]=np.nan
        gx[4,5]=np.nan
    elif case=="overlap":
        gx[2:5,2:5]-=8
        gy[3:6,4:6]-=5
    lut=rng.integers(0,256,(256,3),dtype=np.uint8)
    background=rng.integers(0,256,(47,59,3),dtype=np.uint8)
    untouched=background.copy()
    result=SimpleNamespace(grid_x=gx,grid_y=gy)
    roi=(10,8,35,26)
    facade=SimpleNamespace(_current_result=result,
        _slider_opacity=SimpleNamespace(value=lambda:round(alpha*100)),
        _resolve_overlay_range=lambda *_:(0.,255.),_selected_overlay_key=lambda:"exx",
        _overlay_interpolation_flag=lambda:cv2.INTER_NEAREST,
        _overlay_follow_deformation=lambda:style=="cell_follow",
        _fixed_overlay_grid=lambda _:(gx,gy),_analysis_display_roi=lambda:roi,
        _heatmap_lut=lambda:lut,_heatmap_colormap=lambda:cv2.COLORMAP_JET,
        _render_step_size=lambda:5)
    for name in ("_overlay_compositor","_blend_overlay_deformed"):
        setattr(facade,name,MethodType(getattr(AW.MainWindow,name),facade))
    expected=background.copy()
    AW.MainWindow._blend_overlay(facade,expected,values,result)
    valid=np.isfinite(values)
    packed=AW._overlay_values_to_uint8(values,0.,255.)
    mesh=(fixed_mesh(gx,gy,packed,valid,lut,background.shape,roi) if style=="cell_fixed"
          else follow_mesh(gx,gy,packed,valid,lut,background.shape,5))
    actual=rasterize_mesh(background,mesh,alpha)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(background,untouched)
    assert not np.shares_memory(actual,background)


def test_raster_fallback_rejects_mismatched_background():
    mesh=_small_mesh()
    with pytest.raises(ValueError,match="dimensions"):
        rasterize_mesh(np.zeros((20,20,3),np.uint8),mesh,.6)
