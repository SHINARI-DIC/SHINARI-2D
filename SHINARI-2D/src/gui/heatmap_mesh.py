"""Screen-only cell triangles; derived from the current CPU cell geometry.

No DICResult is changed. Positions are rounded exactly where the existing CPU
polygon painter rounds them. OpenGL triangle coverage may differ at raster
edges; this is not a replacement for the CPU PNG/video renderer.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class CellMesh:
    vertices: np.ndarray  # tightly packed float32: scene x,y, R,G,B
    source_ids: np.ndarray  # one original flat result index per retained quad
    # Before the scene shift. follow: rounded CPU pixel-centre polygons. fixed: pixel intervals
    # [left, right) x [top, bottom); right and bottom are exclusive.
    quads: np.ndarray
    clip_rect: tuple[float, float, float, float]
    image_size: tuple[int, int]  # width,height, original image scene coordinates
    style: str


def _validate(grid_x, grid_y, indices, valid, lut, image_shape):
    shape = np.asarray(indices).shape
    if (len(shape) != 2 or min(shape) < 1 or np.asarray(grid_x).shape != shape
            or np.asarray(grid_y).shape != shape or np.asarray(valid).shape != shape
            or np.asarray(indices).dtype != np.uint8 or np.asarray(lut).shape != (256, 3)
            or np.asarray(lut).dtype != np.uint8):
        raise ValueError("heatmap grids/mask/uint8 indices and 256x3 uint8 LUT must agree")
    if len(image_shape) < 2 or min(image_shape[:2]) < 1:
        raise ValueError("positive image dimensions are required")


def _filled(coordinates, valid):
    if valid.all() or not valid.any():
        return coordinates
    from scipy.ndimage import distance_transform_edt
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return coordinates[tuple(nearest)]


def dual_vertices(grid_x, grid_y):
    """Same midpoint/centroid construction as _blend_overlay_deformed."""
    gx, gy = np.asarray(grid_x, np.float64), np.asarray(grid_y, np.float64)
    valid = np.isfinite(gx) & np.isfinite(gy)
    rows, cols = gx.shape
    output = []
    for centers in (_filled(gx, valid), _filled(gy, valid)):
        vertices = np.empty((rows + 1, cols + 1), np.float64)
        vertices[1:-1, 1:-1] = .25 * (centers[:-1, :-1] + centers[:-1, 1:]
                                      + centers[1:, :-1] + centers[1:, 1:])
        vertices[0, 1:-1] = .5 * (centers[0, :-1] + centers[0, 1:])
        vertices[-1, 1:-1] = .5 * (centers[-1, :-1] + centers[-1, 1:])
        vertices[1:-1, 0] = .5 * (centers[:-1, 0] + centers[1:, 0])
        vertices[1:-1, -1] = .5 * (centers[:-1, -1] + centers[1:, -1])
        vertices[0, 0], vertices[0, -1] = centers[0, 0], centers[0, -1]
        vertices[-1, 0], vertices[-1, -1] = centers[-1, 0], centers[-1, -1]
        output.append(vertices)
    return *output, valid


def _pack(quads, source_ids, indices, lut, clip_rect, image_size, style, shift):
    # Each quad's two triangles stay consecutive in original row-major order.
    # The FBO draw disables blending, preserving last-cell-wins ownership.
    vertices = np.empty((len(quads), 6, 5), np.float32)
    for destination, source in enumerate((0, 1, 2, 0, 2, 3)):
        vertices[:, destination, :2] = quads[:, source, :]
    np.add(vertices[..., :2], np.float32(shift), out=vertices[..., :2])
    # Normalize the 256-entry table once, instead of an expanded per-cell
    # table. Float32 conversion/division is identical for every channel.
    color_table = np.asarray(lut, np.uint8)[:, ::-1].astype(np.float32) / np.float32(255)
    colors = color_table[np.asarray(indices).ravel()[source_ids]]
    vertices[..., 2:] = colors[:, None, :]
    vertices = vertices.reshape(-1, 5)
    source_ids = np.array(source_ids, dtype=np.int32, copy=True)
    quads = np.array(quads, copy=True)
    # The item owns just this frame's immutable payload. None of these arrays
    # shares storage with a numerical result or changes its writeable flag.
    for array in (vertices, source_ids, quads):
        array.setflags(write=False)
    return CellMesh(vertices, source_ids, quads, tuple(map(float, clip_rect)), image_size, style)


def _drawable_quads(vertex_x, vertex_y, drawable, width, height):
    """Check shared rounded vertices before expanding accepted cell quads.

    Rounding, float64 cross products, four-term area reduction and row order
    match the CPU polygon path. In particular, keep NumPy's existing int32
    conversion behaviour for coordinates outside the integer range.
    """
    finite_vertices = np.isfinite(vertex_x) & np.isfinite(vertex_y)
    ix = np.rint(np.where(np.isfinite(vertex_x), vertex_x, 0.)).astype(np.int32)
    iy = np.rint(np.where(np.isfinite(vertex_y), vertex_y, 0.)).astype(np.int32)
    selections = (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1])
    qx, qy = tuple(ix[s] for s in selections), tuple(iy[s] for s in selections)
    dx, dy = ix.astype(np.float64), iy.astype(np.float64)
    x, y = tuple(dx[s] for s in selections), tuple(dy[s] for s in selections)
    edges_x = tuple(x[(i + 1) % 4] - x[i] for i in range(4))
    edges_y = tuple(y[(i + 1) % 4] - y[i] for i in range(4))
    positive, negative = np.ones(drawable.shape, bool), np.ones(drawable.shape, bool)
    area_terms = np.empty((*drawable.shape, 4), np.float64)
    keep = drawable.copy()
    for i in range(4):
        following = (i + 1) % 4
        cross = edges_x[i] * edges_y[following] - edges_y[i] * edges_x[following]
        positive &= cross > 0.
        negative &= cross < 0.
        area_terms[..., i] = x[i] * y[following] - y[i] * x[following]
        keep &= finite_vertices[selections[i]]
    keep &= (positive | negative) & (np.abs(np.sum(area_terms, axis=-1)) >= 1.)
    xmin = np.minimum(np.minimum(qx[0], qx[1]), np.minimum(qx[2], qx[3]))
    xmax = np.maximum(np.maximum(qx[0], qx[1]), np.maximum(qx[2], qx[3]))
    ymin = np.minimum(np.minimum(qy[0], qy[1]), np.minimum(qy[2], qy[3]))
    ymax = np.maximum(np.maximum(qy[0], qy[1]), np.maximum(qy[2], qy[3]))
    keep &= (xmax >= 0) & (xmin < width) & (ymax >= 0) & (ymin < height)
    source_ids = np.flatnonzero(keep)
    quads = np.empty((len(source_ids), 4, 2), np.int32)
    for i in range(4):
        quads[:, i, 0] = qx[i][keep]
        quads[:, i, 1] = qy[i][keep]
    return quads, source_ids


def follow_mesh(grid_x, grid_y, indices, valid, lut, image_shape, step=5):
    _validate(grid_x, grid_y, indices, valid, lut, image_shape)
    gx, gy = np.asarray(grid_x, np.float64), np.asarray(grid_y, np.float64)
    height, width = image_shape[:2]
    rows, cols = gx.shape
    finite = np.isfinite(gx) & np.isfinite(gy)
    drawable = finite & np.asarray(valid, bool)
    if not drawable.any():
        return _pack(np.empty((0, 4, 2)), np.empty(0, np.int32), indices, lut,
                     (0, 0, 0, 0), (width, height), "cell_follow", .5)
    fx, fy = gx[drawable], gy[drawable]
    clip = (max(0, int(np.floor(fx.min()))), max(0, int(np.floor(fy.min()))),
            min(width, int(np.ceil(fx.max())) + 1), min(height, int(np.ceil(fy.max())) + 1))
    if rows < 2 or cols < 2:
        half = max(2, int(step // 2))
        centers = np.rint(np.stack([gx, gy], axis=-1)).reshape(-1, 2)
        offsets = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
        ids = np.flatnonzero(drawable)
        quads = centers[ids, None, :] + offsets
    else:
        vx, vy, _ = dual_vertices(gx, gy)
        quads, ids = _drawable_quads(vx, vy, drawable, width, height)
    # CPU polygon coordinates address pixel centers. Qt's image rectangle has
    # pixel centers at (index+.5); this converts raster coordinates, not results.
    return _pack(quads, ids, indices, lut, clip, (width, height), "cell_follow", .5)


def _nearest_regions(start, stop, low, high, count):
    pixels = np.arange(start, stop, dtype=np.float32)
    source = ((pixels - np.float32(low)) * np.float32((count - 1) / (high - low))
              if count > 1 and high > low else np.zeros_like(pixels))
    owners = cv2.remap(np.arange(count, dtype=np.float32)[None, :], source[None, :],
                      np.zeros((1, source.size), np.float32), cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.int32)
    starts = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]
    ends = np.r_[starts[1:], owners.size]
    return starts + start, ends + start, owners[starts]


def fixed_mesh(ref_x, ref_y, indices, valid, lut, image_shape, roi=None):
    """Match current fixed nearest mapping, including its half-step tie rule.

The compact 1-D OpenCV maps identify exact integer-pixel ownership. Rectangles
then cover those same pixel intervals in image-scene coordinates. No full
output-resolution owner image is cached or computed here.
    """
    _validate(ref_x, ref_y, indices, valid, lut, image_shape)
    gx, gy = np.asarray(ref_x, np.float64), np.asarray(ref_y, np.float64)
    height, width = image_shape[:2]
    rows, cols = np.asarray(indices).shape
    if not np.asarray(valid).any() or not np.isfinite(gx).any() or not np.isfinite(gy).any():
        return _pack(np.empty((0, 4, 2)), np.empty(0, np.int32), indices, lut,
                     (0, 0, 0, 0), (width, height), "cell_fixed", 0.)
    xlo, xhi, ylo, yhi = np.nanmin(gx), np.nanmax(gx), np.nanmin(gy), np.nanmax(gy)
    x0, x1 = max(0, int(np.rint(xlo))), min(width, int(np.rint(xhi)) + 1)
    y0, y1 = max(0, int(np.rint(ylo))), min(height, int(np.rint(yhi)) + 1)
    if x0 >= x1 or y0 >= y1:
        return _pack(np.empty((0, 4, 2)), np.empty(0, np.int32), indices, lut,
                     (0, 0, 0, 0), (width, height), "cell_fixed", 0.)
    xstarts, xends, owners_x = _nearest_regions(x0, x1, xlo, xhi, cols)
    ystarts, yends, owners_y = _nearest_regions(y0, y1, ylo, yhi, rows)
    left, top = np.meshgrid(xstarts, ystarts)
    right, bottom = np.meshgrid(xends, yends)
    quads = np.stack([np.stack([left, top], -1), np.stack([right, top], -1),
                      np.stack([right, bottom], -1), np.stack([left, bottom], -1)], -2)
    ids = owners_y[:, None] * cols + owners_x[None, :]
    keep = np.asarray(valid, bool).ravel()[ids]
    clip = [max(0, x0), max(0, y0), min(width, x1), min(height, y1)]
    if roi is not None:
        rx, ry, rw, rh = roi
        clip = [max(clip[0], rx), max(clip[1], ry), min(clip[2], rx + rw), min(clip[3], ry + rh)]
    return _pack(quads[keep], ids[keep], indices, lut, clip, (width, height), "cell_fixed", 0.)


def rasterize_mesh(background_bgr, mesh: CellMesh, opacity: float):
    """Recompose the last published snapshot when hardware display fails.

This rare recovery path reads only immutable mesh colors/rounded polygons and
its matching background. It never consults current UI settings, a DIC result,
or a pending preparation request. The caller retains its existing marker layer.
Output is independently owned uint8 BGR at the original image dimensions.
    """
    background = np.asarray(background_bgr)
    if (background.dtype != np.uint8 or background.ndim != 3 or background.shape[2] != 3
            or (background.shape[1], background.shape[0]) != mesh.image_size):
        raise ValueError("background must be uint8 BGR with the published mesh dimensions")
    if not np.isfinite(opacity) or not 0. <= opacity <= 1.:
        raise ValueError("opacity must be finite and between zero and one")
    if mesh.style not in ("cell_fixed", "cell_follow"):
        raise ValueError("unsupported cell mesh style")
    output = background.copy()
    if opacity == 0 or (mesh.style == "cell_fixed" and not len(mesh.source_ids)):
        return output
    height, width = background.shape[:2]
    x0, y0, x1, y1 = mesh.clip_rect
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(width, int(x1)), min(height, int(y1))
    if x1 <= x0 or y1 <= y0:
        return output
    # Values originally came from uint8 LUT/255. Rounding recovers those exact
    # channels; this does not re-quantize or recompute any scientific scalar.
    colors = np.rint(mesh.vertices.reshape(-1, 6, 5)[:, 0, 2:] * np.float32(255)).astype(np.uint8)[:, ::-1]
    overlay = background.copy()
    mask = None
    if mesh.style == "cell_fixed":
        mask = np.zeros((height, width), dtype=bool)
        for quad, color in zip(mesh.quads, colors):
            left, top = quad[0].astype(int)
            right, bottom = quad[2].astype(int)
            left, top, right, bottom = max(x0, left), max(y0, top), min(x1, right), min(y1, bottom)
            if left < right and top < bottom:
                overlay[top:bottom, left:right] = color
                mask[top:bottom, left:right] = True
    else:
        # Use the original full-image canvas. Clipping each polygon to a small
        # temporary ROI can alter OpenCV's integer edge rasterization.
        for quad, color in zip(mesh.quads, colors.tolist()):
            cv2.fillConvexPoly(overlay, quad.astype(np.int32), color, lineType=cv2.LINE_8)
    from .overlay_composite import OverlayCompositor
    region = (slice(y0, y1), slice(x0, x1))
    # Follow mode deliberately blends the entire bbox, including unpainted
    # pixels (overlay == background), as the original CPU function does.
    OverlayCompositor().blend_float32(output[region], overlay[region], float(opacity),
                                      None if mask is None else mask[region])
    return output
