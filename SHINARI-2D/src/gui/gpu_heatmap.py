"""Screen-only hardware cell heatmap; numerical and export paths stay on CPU.

The view owns viewport replacement and reconnects its existing child overlays.
Connect ``failed`` with a queued slot: replacing a viewport inside paint is not
safe. Start with the CPU image, then publish a mesh after ``ready(True)``.
On failure the view must hide/clear the item, return to its QWidget viewport,
and redraw the current image through its ordinary CPU path.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
import re
import time
import weakref
import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal, QTimer
from PySide6.QtGui import (QGuiApplication, QMatrix4x4, QOffscreenSurface, QOpenGLContext,
                           QSurfaceFormat)
from PySide6.QtWidgets import QGraphicsObject
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject,
                             QOpenGLFramebufferObjectFormat, QOpenGLShader,
                             QOpenGLShaderProgram, QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .heatmap_mesh import CellMesh

GL_VENDOR, GL_RENDERER, GL_VERSION = 0x1F00, 0x1F01, 0x1F02
GL_FRAMEBUFFER, GL_FRAMEBUFFER_BINDING, GL_VIEWPORT = 0x8D40, 0x8CA6, 0x0BA2
GL_TEXTURE_2D, GL_TEXTURE0, GL_ACTIVE_TEXTURE, GL_TEXTURE_BINDING_2D = 0x0DE1, 0x84C0, 0x84E0, 0x8069
GL_BLEND, GL_DEPTH_TEST, GL_CULL_FACE, GL_SCISSOR_TEST, GL_STENCIL_TEST = 0x0BE2, 0x0B71, 0x0B44, 0x0C11, 0x0B90
GL_FRAMEBUFFER_SRGB, GL_MULTISAMPLE, GL_COLOR_BUFFER_BIT = 0x8DB9, 0x809D, 0x4000
GL_FLOAT, GL_TRIANGLES, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0x1406, 0x0004, 0x0302, 0x0303
GL_ONE, GL_FUNC_ADD, GL_COLOR_WRITEMASK = 1, 0x8006, 0x0C23
GL_CURRENT_PROGRAM, GL_ARRAY_BUFFER, GL_ARRAY_BUFFER_BINDING, GL_VERTEX_ARRAY_BINDING = 0x8B8D, 0x8892, 0x8894, 0x85B5
GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA = 0x80C9, 0x80C8, 0x80CB, 0x80CA
GL_BLEND_EQUATION_RGB, GL_BLEND_EQUATION_ALPHA = 0x8009, 0x883D


@lru_cache(maxsize=3)
def _query_function(kind):
    if os.name != "nt":
        raise RuntimeError("native GL queries require Windows")
    library = ctypes.WinDLL("opengl32.dll")
    scalar, name = {"int": (ctypes.c_int, "glGetIntegerv"),
                    "float": (ctypes.c_float, "glGetFloatv"),
                    "bool": (ctypes.c_ubyte, "glGetBooleanv")}[kind]
    function = getattr(library, name)
    function.argtypes = [ctypes.c_uint, ctypes.POINTER(scalar)]
    function.restype = None
    return scalar, function


def _query_gl(pname, kind="int", count=1):
    """Use explicitly sized GL 1.1 query buffers on Windows.

The installed PySide6 automatic multi-value glGetIntegerv(GL_VIEWPORT)
binding caused a native access violation in the first hidden hardware probe.
These three exported queries use the same current WGL context but no inferred
return-buffer length. These queries are used only on the Windows desktop path.
    """
    scalar, function = _query_function(kind)
    data = (scalar * count)()
    function(pname, data)
    values = list(data)
    return values[0] if count == 1 else values

MESH_VERTEX = """#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec3 color;
uniform mat4 imageToClip;
out vec3 vertexColor;
out vec2 scenePosition;
void main() {
  gl_Position = imageToClip * vec4(position, 0.0, 1.0);
  vertexColor = color;
  scenePosition = position;
}
"""
MESH_FRAGMENT = """#version 330 core
in vec3 vertexColor;
in vec2 scenePosition;
uniform vec4 clipRect;
out vec4 outputColor;
void main() {
  if (scenePosition.x < clipRect.x || scenePosition.y < clipRect.y ||
      scenePosition.x >= clipRect.z || scenePosition.y >= clipRect.w) discard;
  outputColor = vec4(vertexColor, 1.0);
}
"""
COMPOSE_VERTEX = """#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec2 texcoord;
out vec2 uv;
void main() { gl_Position = vec4(position, 0.0, 1.0); uv = texcoord; }
"""
COMPOSE_FRAGMENT = """#version 330 core
in vec2 uv;
uniform sampler2D fieldTexture;
uniform float opacity;
out vec4 outputColor;
void main() {
  vec4 field = texture(fieldTexture, uv);
  outputColor = vec4(field.rgb, field.a * opacity);
}
"""


def hardware_decision(vendor, renderer, version, desktop=True, major=3, minor=3):
    description = f"{vendor} {renderer}".lower()
    rejected = ("llvmpipe", "softpipe", "gdi generic", "microsoft basic render driver",
                "software rasterizer", "swiftshader", "opengl32sw", "swrast")
    if not vendor or not renderer or not version:
        return False, "missing OpenGL identity"
    if any(token in description for token in rejected):
        return False, "software renderer"
    if not desktop or (major, minor) < (3, 3):
        return False, "desktop OpenGL 3.3 is required"
    if re.match(r"^(?:nvidia|intel|ati|amd|advanced micro devices)\b", str(vendor).strip().lower()) is None:
        return False, "unrecognized hardware vendor"
    return True, "hardware context accepted"


def supported_platform():
    """Do not construct QOpenGLWidget on unsupported/offscreen Qt platforms."""
    app = QGuiApplication.instance()
    return os.name == "nt" and app is not None and app.platformName().lower() == "windows"


def _viewport_format():
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSamples(0)
    fmt.setDepthBufferSize(0)
    fmt.setStencilBufferSize(8)
    return fmt


@lru_cache(maxsize=1)
def hardware_context_decision():
    """Return ``(accepted, reason)`` for the OpenGL a viewport would get, probed once."""
    if not supported_platform():
        return False, "unsupported platform"
    try:
        surface = QOffscreenSurface()
        surface.setFormat(_viewport_format())
        surface.create()
        context = QOpenGLContext()
        context.setFormat(_viewport_format())
        if not context.create() or not context.makeCurrent(surface):
            return False, "OpenGL context creation failed"
        try:
            functions = context.functions()
            functions.initializeOpenGLFunctions()
            vendor, renderer, version = (functions.glGetString(key) for key in (GL_VENDOR, GL_RENDERER, GL_VERSION))
            fmt = context.format()
            return hardware_decision(vendor, renderer, version, not context.isOpenGLES(),
                                     fmt.majorVersion(), fmt.minorVersion())
        finally:
            context.doneCurrent()
            surface.destroy()
    except Exception as error:
        return False, f"{type(error).__name__}: {error}"


def prime_window_surface(window):
    """Give a window that is not shown yet the OpenGL surface the viewport needs.

    Qt destroys and recreates a shown window when its first OpenGL widget
    arrives, so the whole window would vanish for a moment when a large
    result is first drawn. A hidden child added before the first show avoids
    that. Without usable hardware OpenGL the window keeps its usual surface.
    """
    if not hardware_context_decision()[0]:
        return False
    primer = QOpenGLWidget(window)
    primer.setObjectName("GpuHeatmapSurfacePrimer")
    primer.hide()
    return True


class GpuHeatmapViewport(QOpenGLWidget):
    ready = Signal(bool)
    initialized = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent=None):
        if not supported_platform():
            raise RuntimeError("hardware heatmap viewport is unsupported on this platform")
        super().__init__(parent)
        self.setFormat(_viewport_format())
        self.identity = None
        self.is_ready = False
        self.failure = None
        self._items = weakref.WeakSet()
        self._gl_context = None
        self._closing = False
        self._initialization_timer = QTimer(self)
        self._initialization_timer.setSingleShot(True)
        self._initialization_timer.setInterval(3000)
        self._initialization_timer.timeout.connect(self._initialization_timeout)

    def _register_item(self, item):
        self._items.add(item)

    def _fail(self, reason):
        if self.failure is not None or self._closing:
            return
        self.failure = str(reason)
        self._initialization_timer.stop()
        self.is_ready = False
        self.ready.emit(False)
        self.failed.emit(self.failure)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.is_ready and self.failure is None and not self._closing:
            self._initialization_timer.start()

    def _initialization_timeout(self):
        if self.isVisible() and not self.is_ready:
            self._fail("OpenGL viewport initialization did not complete")

    def initializeGL(self):
        if self.failure is not None or self._closing:
            return
        try:
            context = self.context()
            if context is None or not context.isValid():
                raise RuntimeError("OpenGL context creation failed")
            self._gl_context = context
            context.aboutToBeDestroyed.connect(self.cleanup, Qt.DirectConnection)
            functions = context.functions()
            functions.initializeOpenGLFunctions()
            vendor, renderer, version = (functions.glGetString(key) for key in (GL_VENDOR, GL_RENDERER, GL_VERSION))
            fmt = context.format()
            accepted, reason = hardware_decision(vendor, renderer, version, not context.isOpenGLES(),
                                                 fmt.majorVersion(), fmt.minorVersion())
            self.identity = {"vendor": vendor, "renderer": renderer, "version": version,
                             "major": fmt.majorVersion(), "minor": fmt.minorVersion(),
                             "is_es": context.isOpenGLES(), "accepted": accepted, "reason": reason}
            self._initialization_timer.stop()
            self.initialized.emit(dict(self.identity))
            # A direct receiver may have disabled/closed the viewport. A late
            # initialization after the timeout must not revive a failed path.
            if self.failure is not None or self._closing:
                return
            if not accepted:
                self._fail(reason)
                return
            self.is_ready = True
            self.ready.emit(True)
        except Exception as error:
            self._fail(f"{type(error).__name__}: {error}")

    def cleanup(self):
        """Release all registered item objects while the owning context lives."""
        self._initialization_timer.stop()
        context = self._gl_context
        made_current = False
        errors = []
        try:
            try:
                if context is not None and context.isValid():
                    self.makeCurrent()
                    made_current = QOpenGLContext.currentContext() is context
            except RuntimeError as error:
                errors.append(str(error))
            for item in tuple(self._items):
                try:
                    if made_current:
                        item.release_resources()
                    else:
                        item._drop_resources()
                except Exception as error:
                    errors.append(str(error))
                    item._drop_resources()
        finally:
            try:
                if made_current:
                    try:
                        self.doneCurrent()
                    except RuntimeError as error:
                        errors.append(str(error))
            finally:
                self._gl_context = None
                was_ready = self.is_ready
                self.is_ready = False
                if was_ready:
                    self.ready.emit(False)
        if errors:
            self._fail("OpenGL cleanup failed: " + "; ".join(errors))

    def closeEvent(self, event):
        self._closing = True
        self.cleanup()
        super().closeEvent(event)


def _program(vertex, fragment):
    program = QOpenGLShaderProgram()
    for shader_type, text in ((QOpenGLShader.Vertex, vertex), (QOpenGLShader.Fragment, fragment)):
        if not program.addShaderFromSourceCode(shader_type, text):
            raise RuntimeError(program.log())
    if not program.link():
        raise RuntimeError(program.log())
    return program


def image_to_clip(transform, width, height):
    """QPainter's physical-device transform -> current GL viewport NDC."""
    return QMatrix4x4(
        2 * transform.m11() / width, 2 * transform.m21() / width, 0., 2 * transform.dx() / width - 1.,
        -2 * transform.m12() / height, -2 * transform.m22() / height, 0., 1. - 2 * transform.dy() / height,
        0., 0., 1., 0., 0., 0., 0., 1.)


class GpuHeatmapItem(QGraphicsObject):
    failed = Signal(str)

    def __init__(self, viewport: GpuHeatmapViewport):
        super().__init__()
        self.viewport = viewport
        self.setZValue(.5)  # background=0, existing subset/pin layer=1
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setAcceptHoverEvents(False)
        self.mesh = None
        self.field_opacity = .6
        self.generation = 0
        self.uploaded_generation = -1
        self.mesh_program = self.compose_program = None
        self.mesh_buffer = self.quad_buffer = self.vao = self.fbo = None
        self.failure = None
        self.context = None
        self._closed = False
        self._paint_count = 0
        self._last_paint = None
        if hasattr(viewport, "_register_item"):
            viewport._register_item(self)
        self.setVisible(False)

    @property
    def statistics(self):
        return {"paint_count": self._paint_count,
                "last_paint": None if self._last_paint is None else dict(self._last_paint),
                "failure": self.failure, "closed": self._closed,
                "mesh_bytes": 0 if self.mesh is None else self.mesh.vertices.nbytes}

    def _fail(self, reason):
        if self.failure is None:
            self.failure = str(reason)
            # The outer view connects this with QueuedConnection, switches its
            # viewport, and recomposes the current frame through the CPU path.
            self.failed.emit(self.failure)

    def boundingRect(self):
        return QRectF(0, 0, *(self.mesh.image_size if self.mesh is not None else (0, 0)))

    def publish(self, mesh: CellMesh, opacity=.6):
        if self._closed or self.failure is not None:
            return False
        identity = self.viewport.identity
        if (identity is None or not identity.get("accepted")
                or not getattr(self.viewport, "is_ready", True)):
            return False
        if (not isinstance(mesh, CellMesh) or not np.isfinite(opacity)
                or not 0. <= opacity <= 1.):
            self._fail("invalid heatmap payload or opacity")
            return False
        if self.mesh is None or mesh.image_size != self.mesh.image_size:
            self.prepareGeometryChange()
        self.mesh, self.field_opacity = mesh, float(opacity)
        self.generation += 1
        self.setVisible(True)
        self.update()
        return True

    def clear(self):
        """Remove the published field when the background image is replaced."""
        if self.mesh is not None:
            self.prepareGeometryChange()
        self.mesh = None
        self.setVisible(False)
        self.update()

    def close(self):
        """Idempotent close, before the view removes/replaces its viewport."""
        if self._closed:
            return
        self._closed = True
        self.clear()
        if self.context is not None and QOpenGLContext.currentContext() is self.context:
            self.release_resources()
            return
        try:
            if self.context is not None and self.viewport.isValid():
                self.viewport.makeCurrent()
                try:
                    self.release_resources()
                finally:
                    self.viewport.doneCurrent()
            else:
                self._drop_resources()
        except RuntimeError:
            # Qt already destroyed the context/viewport. Its shared resource
            # guards own driver cleanup; never invoke GL through a dead object.
            self._drop_resources()

    def _initialize(self, context):
        if self.context is not None and context is not self.context:
            raise RuntimeError("OpenGL context changed before resource cleanup")
        if self.mesh_program is not None:
            return
        self.context = context
        self.mesh_program = _program(MESH_VERTEX, MESH_FRAGMENT)
        self.compose_program = _program(COMPOSE_VERTEX, COMPOSE_FRAGMENT)
        # Resolve names through the QString overload, then use integer uniform
        # locations. The installed binding rejects the advertised bytes-name
        # overload for QMatrix4x4 even though the linked uniform exists.
        self.locations = {
            "matrix": self.mesh_program.uniformLocation("imageToClip"),
            "clip": self.mesh_program.uniformLocation("clipRect"),
            "texture": self.compose_program.uniformLocation("fieldTexture"),
            "opacity": self.compose_program.uniformLocation("opacity"),
        }
        if any(location < 0 for location in self.locations.values()):
            raise RuntimeError("required shader uniform is absent")
        self.vao = QOpenGLVertexArrayObject()
        if not self.vao.create():
            raise RuntimeError("could not create vertex array")
        self.mesh_buffer, self.quad_buffer = QOpenGLBuffer(), QOpenGLBuffer()
        for buffer in (self.mesh_buffer, self.quad_buffer):
            if not buffer.create():
                raise RuntimeError("could not create vertex buffer")
            buffer.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        # NDC and FBO texture share bottom-left origin.
        quad = np.array([[-1, -1, 0, 0], [1, -1, 1, 0], [1, 1, 1, 1],
                         [-1, -1, 0, 0], [1, 1, 1, 1], [-1, 1, 0, 1]], np.float32)
        self.quad_buffer.bind()
        self.quad_buffer.allocate(quad.tobytes(), quad.nbytes)
        self.quad_buffer.release()

    @staticmethod
    def _save(functions):
        f = functions
        caps = (GL_BLEND, GL_DEPTH_TEST, GL_CULL_FACE, GL_SCISSOR_TEST, GL_STENCIL_TEST,
                GL_FRAMEBUFFER_SRGB, GL_MULTISAMPLE)
        state = {"caps": {cap: bool(f.glIsEnabled(cap)) for cap in caps},
                 "framebuffer": _query_gl(GL_FRAMEBUFFER_BINDING),
                 "read_framebuffer": _query_gl(0x8CAA),
                 "viewport": _query_gl(GL_VIEWPORT, count=4),
                 "program": _query_gl(GL_CURRENT_PROGRAM),
                 "array_buffer": _query_gl(GL_ARRAY_BUFFER_BINDING),
                 "vao": _query_gl(GL_VERTEX_ARRAY_BINDING),
                 "active_texture": _query_gl(GL_ACTIVE_TEXTURE),
                 "clear_color": _query_gl(0x0C22, "float", 4),
                 "color_mask": _query_gl(GL_COLOR_WRITEMASK, "bool", 4),
                 "blend_func": [_query_gl(key) for key in
                                (GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA)],
                 "blend_equation": [_query_gl(key) for key in
                                    (GL_BLEND_EQUATION_RGB, GL_BLEND_EQUATION_ALPHA)]}
        f.glActiveTexture(GL_TEXTURE0)
        state["texture0"] = _query_gl(GL_TEXTURE_BINDING_2D)
        return state

    @staticmethod
    def _restore(context, state):
        f = context.functions()
        f.glBindFramebuffer(0x8CA8, state["read_framebuffer"])  # GL_READ_FRAMEBUFFER
        f.glBindFramebuffer(0x8CA9, state["framebuffer"])       # GL_DRAW_FRAMEBUFFER
        f.glViewport(*state["viewport"])
        f.glUseProgram(state["program"])
        context.extraFunctions().glBindVertexArray(state["vao"])
        f.glBindBuffer(GL_ARRAY_BUFFER, state["array_buffer"])
        f.glActiveTexture(GL_TEXTURE0)
        f.glBindTexture(GL_TEXTURE_2D, state["texture0"])
        f.glActiveTexture(state["active_texture"])
        f.glColorMask(*state["color_mask"])
        f.glClearColor(*state["clear_color"])
        f.glBlendFuncSeparate(*state["blend_func"])
        f.glBlendEquationSeparate(*state["blend_equation"])
        for cap, enabled in state["caps"].items():
            (f.glEnable if enabled else f.glDisable)(cap)

    def paint(self, painter, option, widget=None):
        if self.mesh is None or self.failure or self._closed:
            return
        identity = self.viewport.identity
        if identity is None or not identity["accepted"]:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            self._fail("no current OpenGL context during native painting")
            return
        began = time.perf_counter()
        transform = painter.deviceTransform()
        painter.beginNativePainting()
        state = None
        try:
            f = context.functions()
            state = self._save(f)
            self._initialize(context)
            width, height = state["viewport"][2:]
            if width <= 0 or height <= 0:
                return
            if self.fbo is None or self.fbo.size() != QSize(width, height):
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setAttachment(QOpenGLFramebufferObject.NoAttachment)
                fmt.setSamples(0)
                fmt.setInternalTextureFormat(0x8058)  # GL_RGBA8
                self.fbo = QOpenGLFramebufferObject(QSize(width, height), fmt)
                if not self.fbo.isValid():
                    raise RuntimeError("could not allocate transparent field framebuffer")
            self.vao.bind()
            upload_s = 0.
            if self.uploaded_generation != self.generation:
                started = time.perf_counter()
                data = self.mesh.vertices
                self.mesh_buffer.bind()
                self.mesh_buffer.allocate(data.tobytes(), data.nbytes)
                self.mesh_buffer.release()
                self.uploaded_generation = self.generation
                upload_s = time.perf_counter() - started
            for cap in state["caps"]:
                f.glDisable(cap)
            f.glColorMask(True, True, True, True)
            self.fbo.bind()
            f.glViewport(0, 0, width, height)
            f.glClearColor(0., 0., 0., 0.)
            f.glClear(GL_COLOR_BUFFER_BIT)
            self.mesh_program.bind()
            self.mesh_program.setUniformValue(self.locations["matrix"], image_to_clip(transform, width, height))
            self.mesh_program.setUniformValue(self.locations["clip"], *self.mesh.clip_rect)
            self.mesh_buffer.bind()
            self.mesh_program.enableAttributeArray(0)
            self.mesh_program.enableAttributeArray(1)
            self.mesh_program.setAttributeBuffer(0, GL_FLOAT, 0, 2, 20)
            self.mesh_program.setAttributeBuffer(1, GL_FLOAT, 8, 3, 20)
            f.glDrawArrays(GL_TRIANGLES, 0, len(self.mesh.vertices))
            # Composite the final cell color only once. Overlaps in the first
            # pass are opaque replacement, so they cannot accumulate opacity.
            f.glBindFramebuffer(GL_FRAMEBUFFER, state["framebuffer"])
            f.glViewport(*state["viewport"])
            f.glEnable(GL_BLEND)
            f.glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD)
            f.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
            f.glActiveTexture(GL_TEXTURE0)
            f.glBindTexture(GL_TEXTURE_2D, self.fbo.texture())
            f.glTexParameteri(GL_TEXTURE_2D, 0x2801, 0x2600)  # MIN_FILTER NEAREST
            f.glTexParameteri(GL_TEXTURE_2D, 0x2800, 0x2600)  # MAG_FILTER NEAREST
            f.glTexParameteri(GL_TEXTURE_2D, 0x2802, 0x812F)  # WRAP_S CLAMP_TO_EDGE
            f.glTexParameteri(GL_TEXTURE_2D, 0x2803, 0x812F)
            self.compose_program.bind()
            self.compose_program.setUniformValue1i(self.locations["texture"], 0)
            self.compose_program.setUniformValue1f(self.locations["opacity"], self.field_opacity)
            self.quad_buffer.bind()
            self.compose_program.enableAttributeArray(0)
            self.compose_program.enableAttributeArray(1)
            self.compose_program.setAttributeBuffer(0, GL_FLOAT, 0, 2, 16)
            self.compose_program.setAttributeBuffer(1, GL_FLOAT, 8, 2, 16)
            f.glDrawArrays(GL_TRIANGLES, 0, 6)
            error = int(f.glGetError())
            if error:
                raise RuntimeError(f"OpenGL error 0x{error:04x}")
            self._paint_count += 1
            self._last_paint = {"generation": self.generation, "style": self.mesh.style,
                                 "cells": len(self.mesh.source_ids), "vertices": len(self.mesh.vertices),
                                 "mesh_draw_calls": 1, "composite_draw_calls": 1,
                                 "upload_s": upload_s, "cpu_submit_s": time.perf_counter() - began,
                                 "fbo_size": [width, height], "fbo_rgba_bytes": width * height * 4,
                                 "dpr": self.viewport.devicePixelRatioF(),
                                 "device_transform": [transform.m11(), transform.m12(), transform.m21(),
                                                      transform.m22(), transform.dx(), transform.dy()]}
        except Exception as error:
            self._fail(f"{type(error).__name__}: {error}")
        finally:
            try:
                if state is not None:
                    self._restore(context, state)
            except Exception as error:
                self._fail(f"OpenGL state restore failed: {type(error).__name__}: {error}")
            finally:
                painter.endNativePainting()

    def _drop_resources(self):
        self.fbo = None
        self.mesh_buffer = self.quad_buffer = self.vao = None
        self.mesh_program = self.compose_program = None
        self.context = None
        self.uploaded_generation = -1

    def release_resources(self):
        """Release with the owning context current; keep only latest CPU mesh."""
        if self.context is None:
            return
        if QOpenGLContext.currentContext() is not self.context:
            raise RuntimeError("heatmap resource cleanup needs its current context")
        self.fbo = None
        for buffer in (self.mesh_buffer, self.quad_buffer):
            if buffer is not None and buffer.isCreated():
                buffer.destroy()
        if self.vao is not None and self.vao.isCreated():
            self.vao.destroy()
        for program in (self.mesh_program, self.compose_program):
            if program is not None:
                program.removeAllShaders()
        self._drop_resources()
