"""Axial display regression. Synthetic result arrays only; no DIC execution."""
from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICResult, strain_fields_and_jacobian_from_displacement
from src.gui import app_window as aw
from src.gui.app_window import (
    _overlay_values_to_uint8, _fill_missing_overlay_indices,
    _bounded_smooth_follow_size, _resample_grid_nodes,
)

STYLES = ("smooth_fixed", "smooth_follow", "cell_fixed", "cell_follow")
SENTINEL = np.array([255, 0, 255], dtype=np.uint8)


def axis_error(actual, expected):
    return np.abs((np.asarray(actual) - expected + 90.0) % 180.0 - 90.0)


def select(combo, value):
    index = combo.findData(value)
    assert index >= 0
    blocked = combo.blockSignals(True)
    combo.setCurrentIndex(index)
    combo.blockSignals(blocked)


def case_result(case="A"):
    gx, gy = np.meshgrid(np.arange(60.0, 181.0, 8.0), np.arange(92.0, 165.0, 8.0))
    if case == "A":
        u = .003 * (gx - 120) + .00002 * (gy - 130) ** 2
        v = .012 * (gy - 130)
    else:
        u = .005 * (gx - 100)
        v = .02 * (gy - 100) + .000025 * (gx - 100) ** 2
    exx, eyy, exy, jac = strain_fields_and_jacobian_from_displacement(u, v, 8.0)
    result = DICResult(np.stack([u, v], -1), np.ones_like(u), exx, eyy, exy,
                       gx + u, gy + v, inplane_jacobian=jac)
    return result, gx, gy


def truth(case, x, y, following):
    if case == "A":
        y_ref = (y + .012 * 130) / 1.012 if following else y
        return np.degrees(.5 * np.arctan2(.00004 * (y_ref - 130), .003 - .012))
    x_ref = (x + .005 * 100) / 1.005 if following else x
    return np.degrees(.5 * np.arctan2(.00005 * (x_ref - 100), .005 - .02))


def checker_result():
    gx, gy = np.meshgrid(40 + 10.0 * np.arange(11), 30 + 10.0 * np.arange(9))
    shape = gx.shape
    sign = np.where(np.indices(shape).sum(axis=0) % 2, -1.0, 1.0)
    return DICResult(np.zeros(shape + (2,)), np.ones(shape),
                     np.full(shape, -.003), np.full(shape, .010), .0003 * sign,
                     gx, gy)


def configure(window, monkeypatch, result, key, style, limits=(-90., 90.)):
    select(window._combo_overlay, key)
    select(window._combo_draw_style, style)
    select(window._combo_overlay_cmap, "jet")
    window._slider_opacity.setValue(100)
    controls = ((window._spin_cbar_min, limits[0]), (window._spin_cbar_max, limits[1]))
    for control, value in controls:
        blocked = control.blockSignals(True)
        control.setValue(value)
        control.blockSignals(blocked)
    window._results = [result]
    window._current_result = result
    window._analysis_preset_snapshot = {"roi_enabled": False}
    monkeypatch.setattr(window, "_resolve_overlay_range", lambda *_: limits)


def render(window, result, key, *, legacy=False, shape=(220, 240)):
    image = np.empty(shape + (3,), dtype=np.uint8)
    image[:] = SENTINEL
    (_LegacyOverlay(window) if legacy else window)._blend_overlay(
        image, getattr(result, key), result)
    return image


def decode(window, image, limits=(-90., 90.)):
    lut = np.asarray(window._heatmap_lut(), dtype=np.int16)
    flat = image.reshape(-1, 3).astype(np.int16)
    drawn = ~np.all(flat == SENTINEL, axis=1)
    index = np.zeros(flat.shape[0], dtype=np.int32)
    distance = np.abs(flat[drawn, None, :] - lut[None, :, :]).max(axis=2)
    assert drawn.any() and np.all(distance.min(axis=1) == 0)
    index[drawn] = distance.argmin(axis=1)
    values = limits[0] + index / 255. * (limits[1] - limits[0])
    return values.reshape(image.shape[:2]), drawn.reshape(image.shape[:2])


@pytest.mark.parametrize("case", ["A", "B"])
@pytest.mark.parametrize("style", STYLES[:2])
def test_known_angle_fields_keep_the_axial_branch(main_window, monkeypatch, case, style):
    result, gx, gy = case_result(case)
    expected_grid = truth(case, gx, gy, False)
    # The product gradient/angle arrays are float32. For this fixture only,
    # allow two representable steps at 90 degrees before testing rendering.
    # The independent pixel-error limit below remains 2 degrees.
    grid_roundoff_deg = 2 * np.spacing(np.float32(90.0))
    assert axis_error(result.theta_p[1:-1, 1:-1], expected_grid[1:-1, 1:-1]).max() <= grid_roundoff_deg
    configure(main_window, monkeypatch, result, "theta_p", style)
    saved = {key: value.tobytes() for key, value in result.as_dict().items() if isinstance(value, np.ndarray)}
    image = render(main_window, result, "theta_p")
    values, drawn = decode(main_window, image)
    y, x = np.indices(values.shape)
    interior = (x >= 68) & (x <= 172) & (y >= 100) & (y <= 156)
    assert np.all(drawn[interior])  # do not improve the metric by dropping pixels
    errors = axis_error(values[interior], truth(case, x, y, style.endswith("follow"))[interior])
    assert errors.max() <= 2.0
    assert np.count_nonzero(errors > 45.0) == 0
    assert saved == {key: value.tobytes() for key, value in result.as_dict().items() if isinstance(value, np.ndarray)}


@pytest.mark.parametrize("style", STYLES[:2])
def test_checkerboard_has_no_false_horizontal_band(main_window, monkeypatch, style):
    result = checker_result()
    configure(main_window, monkeypatch, result, "theta_p", style)
    values, drawn = decode(main_window, render(main_window, result, "theta_p"))
    assert axis_error(values[drawn], 90.).max() <= 2.0
    assert np.count_nonzero(axis_error(values[drawn], 90.) > 45.) == 0


@pytest.mark.parametrize("key,style", [(key, style) for key in ("exx", "u") for style in STYLES]
                         + [("theta_p", style) for style in STYLES[2:]])
def test_scalar_and_cell_pixels_equal_frozen_legacy_path(main_window, monkeypatch, key, style):
    result, _, _ = case_result()
    # A real missing result and clipped ROI are part of the existing mask contract.
    result.exx[3, 4] = np.nan
    result.displacements[3, 4, 0] = np.nan
    limits = (-90., 90.) if key == "theta_p" else (-.5, .5)
    configure(main_window, monkeypatch, result, key, style, limits)
    main_window._analysis_preset_snapshot = {"roi_enabled": True, "roi": [65, 95, 110, 65]}
    np.testing.assert_array_equal(render(main_window, result, key),
                                  render(main_window, result, key, legacy=True))


def test_axial_components_survive_missing_fill_and_final_resize(main_window, monkeypatch):
    result = checker_result()
    result.exy[4, 5] = np.nan
    configure(main_window, monkeypatch, result, "theta_p", "smooth_follow")
    # Exercise the existing bounded-work route with a small fixture, not a giant allocation.
    monkeypatch.setattr(aw, "_SMOOTH_FOLLOW_MAX_PIXELS", 1200)
    seen = []
    original_resize = cv2.resize
    def capture(source, *args, **kwargs):
        seen.append((source.dtype, source.ndim))
        return original_resize(source, *args, **kwargs)
    monkeypatch.setattr(cv2, "resize", capture)
    image = render(main_window, result, "theta_p")
    assert sum(dtype == np.dtype("float32") for dtype, _ in seen) == 2
    values, drawn = decode(main_window, image)
    assert not drawn[70, 90]  # missing centre stays transparent
    assert axis_error(values[drawn], 90.).max() <= 2.0
    np.testing.assert_array_equal(drawn, ~np.all(render(main_window, result, "theta_p", legacy=True) == SENTINEL, axis=2))


@pytest.mark.parametrize("style", STYLES[:2])
def test_axial_cancellation_keeps_existing_draw_mask(main_window, monkeypatch, style):
    result = checker_result()
    sign = np.where(np.indices(result.exx.shape).sum(axis=0) % 2, -1., 1.)
    result.exx[:] = sign
    result.eyy[:] = -sign
    result.exy[:] = 0.
    configure(main_window, monkeypatch, result, "theta_p", style)
    actual = render(main_window, result, "theta_p")
    legacy = render(main_window, result, "theta_p", legacy=True)
    np.testing.assert_array_equal(np.all(actual == SENTINEL, axis=2), np.all(legacy == SENTINEL, axis=2))



class _LegacyOverlay:
    """Frozen pre-fix uint8 fill/resample/remap/resize path; other state delegates to the fixture."""
    def __init__(self, window):
        self.window = window

    def __getattr__(self, key):
        return getattr(self.window, key)

    def _blend_overlay(
        self,
        display: np.ndarray,
        data: np.ndarray,
        result: DICResult,
    ) -> None:
        """Color the selected scalar field and blend it into the display image.

        Fixed styles use reference positions; follow styles use tracked coordinates.
        """
        alpha = self._slider_opacity.value() / 100.0
        if alpha <= 0:
            return

        rng = self._resolve_overlay_range(data, self._selected_overlay_key())
        if rng is None:
            return
        d_min, d_max = rng
        if d_max <= d_min:
            return
        valid = np.isfinite(np.asarray(data, dtype=np.float64))
        if not valid.any():
            return
        norm = _overlay_values_to_uint8(data, d_min, d_max)

        # Draw the field at tracked coordinates when the style follows deformation.
        if self._overlay_follow_deformation():
            self._blend_overlay_deformed(
                display, norm, result, alpha, valid=valid,
                smooth=(self._overlay_interpolation_flag() == cv2.INTER_CUBIC),
            )
            return

        # Anchor fixed styles to the reference grid.
        gx, gy = self._fixed_overlay_grid(result)
        # nanmin/nanmax: avoid crashing on int(NaN) even if NaN coordinates
        # remain uncorrected after IC-GN rejection (a NaN cell just becomes a
        # hole in the later resize/blend). Abort if everything is NaN.
        if not (np.isfinite(gx).any() and np.isfinite(gy).any()):
            return
        x0 = int(np.rint(np.nanmin(gx))); y0 = int(np.rint(np.nanmin(gy)))
        x1 = int(np.rint(np.nanmax(gx))) + 1
        y1 = int(np.rint(np.nanmax(gy))) + 1
        roi_w = max(x1 - x0, 1); roi_h = max(y1 - y0, 1)

        # Use cubic interpolation for a smooth field or nearest-neighbor sampling for individual
        # subset values.
        interp_flag = self._overlay_interpolation_flag()
        filled_norm = _fill_missing_overlay_indices(norm, valid)
        rows, cols = norm.shape
        x_min = float(np.nanmin(gx)); x_max = float(np.nanmax(gx))
        y_min = float(np.nanmin(gy)); y_max = float(np.nanmax(gy))
        pixel_x = np.arange(roi_w, dtype=np.float32) + np.float32(x0)
        pixel_y = np.arange(roi_h, dtype=np.float32) + np.float32(y0)
        if cols > 1 and x_max > x_min:
            source_x = (pixel_x - np.float32(x_min)) * np.float32(
                (cols - 1) / (x_max - x_min))
        else:
            source_x = np.zeros_like(pixel_x)
        if rows > 1 and y_max > y_min:
            source_y = (pixel_y - np.float32(y_min)) * np.float32(
                (rows - 1) / (y_max - y_min))
        else:
            source_y = np.zeros_like(pixel_y)
        map_x, map_y = np.meshgrid(source_x, source_y)
        heatmap_roi = cv2.remap(
            filled_norm, map_x, map_y, interp_flag,
            borderMode=cv2.BORDER_REPLICATE,
        )
        valid_roi = cv2.remap(
            valid.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(bool)
        colored = cv2.applyColorMap(heatmap_roi, self._heatmap_colormap())

        # Clip the fixed reference rectangle to the configured analysis ROI
        # and the screen.  This only limits what is drawn; the rectangle itself
        # does not move with tracked motion.
        h_disp, w_disp = display.shape[:2]
        x_lo, y_lo = x0, y0
        x_hi, y_hi = x0 + roi_w, y0 + roi_h
        analysis_roi = self._analysis_display_roi()
        if analysis_roi is not None:
            rx, ry, rw, rh = analysis_roi
            x_lo = max(x_lo, rx); y_lo = max(y_lo, ry)
            x_hi = min(x_hi, rx + rw); y_hi = min(y_hi, ry + rh)

        x0c = max(0, x_lo); y0c = max(0, y_lo)
        x1c = min(w_disp, x_hi); y1c = min(h_disp, y_hi)
        if x1c <= x0c or y1c <= y0c:
            return

        # Slice of the colored array corresponding to the clipped display rectangle
        src_x0 = x0c - x0; src_y0 = y0c - y0
        src_x1 = src_x0 + (x1c - x0c); src_y1 = src_y0 + (y1c - y0c)
        ch = colored[src_y0:src_y1, src_x0:src_x1]
        valid_ch = valid_roi[src_y0:src_y1, src_x0:src_x1]
        roi_slice = display[y0c:y1c, x0c:x1c]

        blended = (
            alpha * ch.astype(np.float32) +
            (1 - alpha) * roi_slice.astype(np.float32)
        ).astype(np.uint8)
        roi_slice[valid_ch] = blended[valid_ch]


    def _blend_overlay_deformed(
        self,
        display: np.ndarray,
        norm: np.ndarray,
        result: DICResult,
        alpha: float,
        valid: Optional[np.ndarray] = None,
        smooth: bool = False,
    ) -> None:
        """Render the field at tracked subset coordinates.

        Smooth mode interpolates through an inverse warp. Cell mode builds a dual mesh
        around subset centers and uses each subset value without averaging neighboring
        values. Neither path reruns DIC.
        """
        rows, cols = norm.shape
        if valid is None:
            valid = np.ones_like(norm, dtype=bool)
        else:
            valid = np.asarray(valid, dtype=bool)
            if valid.shape != norm.shape:
                return
        # Use the coordinates of the selected result series, including any spatial correction or
        # temporal processing.
        pos = result if result is not None else self._current_result
        gx = np.asarray(pos.grid_x, dtype=np.float64)
        gy = np.asarray(pos.grid_y, dtype=np.float64)
        if gx.shape != norm.shape or gy.shape != norm.shape:
            # If the shapes don't match, retry with the raw current-frame result
            fb = self._current_result
            if fb is not None:
                gx = np.asarray(fb.grid_x, dtype=np.float64)
                gy = np.asarray(fb.grid_y, dtype=np.float64)
            if gx.shape != norm.shape or gy.shape != norm.shape:
                # Skip rendering when no matching coordinate array is available.
                return

        if smooth and rows >= 2 and cols >= 2:
            if self._blend_overlay_deformed_smooth(
                    display, norm, result, gx, gy, alpha, valid):
                return

        # grid_x/grid_y are **already the tracked (post-deformation) absolute
        # coordinates** (the corrected coordinates when corrected).
        # (= the same as draw_after in the subset-center cross _draw_subsets, which draws cx=grid_x.)
        # Adding displacement u,v would **double-count**, so they are used as-is.
        dx = gx
        dy = gy
        finite = np.isfinite(dx) & np.isfinite(dy)
        drawable = finite & valid

        h_disp, w_disp = display.shape[:2]
        # Post-deformation bounding box (clipped to the screen). Blending is done only within this rectangle.
        if not drawable.any():
            return
        fx = dx[drawable]; fy = dy[drawable]
        bx0 = max(0, int(np.floor(fx.min()))); by0 = max(0, int(np.floor(fy.min())))
        bx1 = min(w_disp, int(np.ceil(fx.max())) + 1)
        by1 = min(h_disp, int(np.ceil(fy.max())) + 1)
        if bx1 <= bx0 or by1 <= by0:
            return

        lut = self._heatmap_lut()                   # (256,3) BGR
        over = display.copy()
        # Invalid coordinates are never drawable; replace them only for the
        # integer fallback arrays to avoid NaN-to-integer conversion warnings.
        dxi = np.rint(np.where(finite, dx, 0.0)).astype(np.int32)
        dyi = np.rint(np.where(finite, dy, 0.0)).astype(np.int32)

        # A cell quadrilateral can't be formed with a grid smaller than 2x2 -> draw each point as a small block
        if rows < 2 or cols < 2:
            half = max(2, int(self._render_step_size() // 2))
            for r in range(rows):
                for c in range(cols):
                    if not drawable[r, c]:
                        continue
                    col_bgr = lut[int(norm[r, c])]
                    cx, cy = int(dxi[r, c]), int(dyi[r, c])
                    cv2.rectangle(
                        over, (cx - half, cy - half), (cx + half, cy + half),
                        (int(col_bgr[0]), int(col_bgr[1]), int(col_bgr[2])), -1,
                    )
        else:
            # Build a dual mesh around the tracked subset centers.  Each subset
            # owns one polygon bounded by midpoint/centroid vertices, so its raw
            # value can be shown without averaging the four neighboring values.
            # Missing coordinates are filled only to construct neighboring
            # boundaries; their own cells remain transparent via ``drawable``.
            geom_x = _fill_missing_overlay_indices(dx, finite)
            geom_y = _fill_missing_overlay_indices(dy, finite)
            vertex_x = np.empty((rows + 1, cols + 1), dtype=np.float64)
            vertex_y = np.empty((rows + 1, cols + 1), dtype=np.float64)
            for centers, vertices in ((geom_x, vertex_x), (geom_y, vertex_y)):
                vertices[1:-1, 1:-1] = 0.25 * (
                    centers[:-1, :-1] + centers[:-1, 1:]
                    + centers[1:, :-1] + centers[1:, 1:]
                )
                vertices[0, 1:-1] = 0.5 * (centers[0, :-1] + centers[0, 1:])
                vertices[-1, 1:-1] = 0.5 * (centers[-1, :-1] + centers[-1, 1:])
                vertices[1:-1, 0] = 0.5 * (centers[:-1, 0] + centers[1:, 0])
                vertices[1:-1, -1] = 0.5 * (centers[:-1, -1] + centers[1:, -1])
                vertices[0, 0] = centers[0, 0]
                vertices[0, -1] = centers[0, -1]
                vertices[-1, 0] = centers[-1, 0]
                vertices[-1, -1] = centers[-1, -1]

            from src.gui.overlay_render import paint_cell_quads
            paint_cell_quads(over, vertex_x, vertex_y, drawable, norm, lut)

        # Alpha-blend only within the post-deformation bbox (unpainted pixels are unchanged since over==display)
        reg = (slice(by0, by1), slice(bx0, bx1))
        blended = over[reg].astype(np.float32)
        background = display[reg].astype(np.float32)
        blended *= alpha
        background *= 1 - alpha
        blended += background
        display[reg] = blended.astype(np.uint8)


    def _blend_overlay_deformed_smooth(
        self,
        display: np.ndarray,
        norm: np.ndarray,
        result: DICResult,
        grid_x: np.ndarray,
        grid_y: np.ndarray,
        alpha: float,
        valid: np.ndarray,
    ) -> bool:
        """Interpolate a scalar field onto tracked coordinates using an inverse warp.

        Invert each bilinear grid cell without assuming small displacement
        gradients. Invalid values and folded cells remain transparent.
        """
        ref_x, ref_y = self._fixed_overlay_grid(result)
        gx = np.asarray(grid_x, dtype=np.float64)
        gy = np.asarray(grid_y, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if (ref_x.shape != norm.shape or ref_y.shape != norm.shape
                or gx.shape != norm.shape or gy.shape != norm.shape
                or valid.shape != norm.shape):
            return False

        coord_valid = (
            np.isfinite(ref_x) & np.isfinite(ref_y)
            & np.isfinite(gx) & np.isfinite(gy)
        )
        point_valid = valid & coord_valid
        if not point_valid.any():
            return False

        x0 = int(np.rint(np.nanmin(ref_x[coord_valid])))
        y0 = int(np.rint(np.nanmin(ref_y[coord_valid])))
        x1 = int(np.rint(np.nanmax(ref_x[coord_valid]))) + 1
        y1 = int(np.rint(np.nanmax(ref_y[coord_valid]))) + 1
        src_w = x1 - x0
        src_h = y1 - y0
        h_disp, w_disp = display.shape[:2]
        if src_w < 2 or src_h < 2:
            return False
        # Refuse pathological allocations caused by corrupt coordinates.
        if src_w * src_h > max(16_000_000, 4 * h_disp * w_disp):
            return False
        dense_w, dense_h = _bounded_smooth_follow_size(src_w, src_h)

        filled_norm = _fill_missing_overlay_indices(norm, point_valid)
        # Sparse arrays represent DIC grid nodes, not image-pixel centres.
        # cv2.resize uses a pixel-centre convention and shifts these values by
        # up to about half a grid step relative to the node-based sampler below.
        value_dense = _resample_grid_nodes(
            filled_norm, dense_w, dense_h, cv2.INTER_CUBIC)
        valid_dense = _resample_grid_nodes(
            point_valid.astype(np.uint8), dense_w, dense_h,
            cv2.INTER_NEAREST,
        )

        fx = gx[coord_valid]
        fy = gy[coord_valid]
        bx0 = max(0, int(np.floor(fx.min())))
        by0 = max(0, int(np.floor(fy.min())))
        bx1 = min(w_disp, int(np.ceil(fx.max())) + 1)
        by1 = min(h_disp, int(np.ceil(fy.max())) + 1)
        if bx1 <= bx0 or by1 <= by0:
            return True
        bbox_w = bx1 - bx0
        bbox_h = by1 - by0
        if bbox_w < 2 or bbox_h < 2:
            return False
        warp_w, warp_h = _bounded_smooth_follow_size(bbox_w, bbox_h)

        xx, yy = np.meshgrid(
            np.linspace(bx0, bx1 - 1, warp_w, dtype=np.float32),
            np.linspace(by0, by1 - 1, warp_h, dtype=np.float32),
        )
        from src.gui.overlay_render import inverse_tracked_grid
        geom_x = _fill_missing_overlay_indices(gx, coord_valid)
        geom_y = _fill_missing_overlay_indices(gy, coord_valid)
        ref_cross = (
            (ref_x[:-1, 1:] - ref_x[:-1, :-1])
            * (ref_y[1:, :-1] - ref_y[:-1, :-1])
            - (ref_y[:-1, 1:] - ref_y[:-1, :-1])
            * (ref_x[1:, :-1] - ref_x[:-1, :-1]))
        orientation = -1.0 if np.nanmedian(ref_cross) < 0.0 else 1.0
        source_col, source_row, inside = inverse_tracked_grid(
            geom_x, geom_y, xx, yy, coord_valid, orientation)
        map_x = source_col * (dense_w - 1) / (norm.shape[1] - 1)
        map_y = source_row * (dense_h - 1) / (norm.shape[0] - 1)
        mapped_valid = cv2.remap(
            valid_dense, map_x, map_y, cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        draw_mask = inside & mapped_valid
        if not draw_mask.any():
            return True

        mapped_values = cv2.remap(
            value_dense, map_x, map_y, cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if (warp_w, warp_h) != (bbox_w, bbox_h):
            mapped_values = cv2.resize(
                mapped_values, (bbox_w, bbox_h), interpolation=cv2.INTER_CUBIC)
            draw_mask = cv2.resize(
                draw_mask.astype(np.uint8), (bbox_w, bbox_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        indices = np.clip(np.rint(mapped_values), 0, 255).astype(np.uint8)
        colored = np.asarray(self._heatmap_lut(), dtype=np.uint8)[indices]
        roi_slice = display[by0:by1, bx0:bx1]
        blended = cv2.addWeighted(colored, alpha, roi_slice, 1 - alpha, 0)
        roi_slice[draw_mask] = blended[draw_mask]
        return True
