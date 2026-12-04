"""Warped reference templates for progressive matching combined with the carry-over.

The product's chain (dic_engine._match_progressive_carryover_point, since
1.23.0) warps the reference template of every stage of a point that has a
start by the start's four first derivatives before its translation-only
search: progressive_dic.template_warp_inverse gives A^-1 (None keeps the
plain template) and progressive_dic.warped_reference_template the warped
float32 subset (None, a footprint outside the image, keeps the plain template
as well). The worker imports no product code; template_warp_inverse is copied
below unchanged, and tests/test_gpu_progressive_warp.py fixes the copy to the
product's function, statement for statement and bit for bit.

From worker 0.14.0 a CUDA kernel makes the warped templates on the GPU
(progressive_carryover_backend.CudaTemplateWarp runs it). The kernel
(keys_warp_kernel_source) interpolates with
Keys' cubic kernel (a = -0.75, the weights of OpenCV's INTER_CUBIC) in
float64, whatever interpolation IC-GN uses, at positions that are not
rounded; the product's CPU uses the same kernel through cv2.warpAffine,
which rounds the positions to 1/32 px and sums float32 weights in float32,
so the two templates differ by that rounding. Everything else is the
product's: the footprint test, and the plain template where the gradients
give no A^-1 or the footprint leaves the image.

The functions below are the kernel's arithmetic reference and use neither
OpenCV nor CuPy. warp_inverses applies template_warp_inverse to many points.
warp_footprints applies the footprint test of warped_reference_template to
many points with the same float64 operations. The footprint box of a point
inside the image holds every pixel its template reads (the box keeps one
pixel to spare on each side of the 4 x 4 taps, so rounding never puts a tap
outside it); nonfinite_integral and boxes_hold_nonfinite find the boxes with
a non-finite reference pixel, whose templates are NaN.
prepare_keys_reference makes, once per reference, the float64 reference
with its non-finite pixels set to the median of the finite ones (a box with
one gives NaN, so the fill is never read); keys_weights and
sample_keys_templates interpolate it at the warped pixel positions;
kernel_templates is what the kernel writes for points inside the image, and
HostTemplateWarp its NumPy twin with the interface of CudaTemplateWarp;
keys_warp_templates puts the steps of one stage together. A point's pixel at
offset (dx, dy) samples the same position at every subset size, so
crop_templates cuts a smaller template out of a larger one of the same point
bit for bit. templates_are_flat is the product's flatness test of a warped
template. The unused quintic B-spline parts
(prepare_bspline5_reference, sample_bspline5_templates,
bspline5_kernel_templates, bspline5_warp_templates and
bspline5_warp_kernel_source) are kept; no session uses them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .remap_emulation import bspline5_prefilter, bspline5_sample

# The product's flatness limit on the float64 standard deviation of a subset
# (progressive_dic.match_seeded_subset); a flat warped template fails its
# stage as "reference_subset_is_flat".
FLAT_STD_LIMIT = 1.0e-12
# How the template of a point is made at a stage.
WARP_PLAIN = 0    # template_warp_inverse gave None: the plain template is matched
WARP_APPLIED = 1  # the warped template is matched
WARP_OUTSIDE = 2  # the warped footprint leaves the image: the plain template is matched
# The CUDA kernel of the warped templates (keys_warp_kernel_source): its name,
# and the threads of the one block that makes the template of one point.
WARP_KERNEL_NAME = "progressive_warp_keys"
WARP_KERNEL_THREADS = 128


def template_warp_inverse(
    template_gradient: Sequence[float],
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return ``A^-1`` for a warped template, or None when it stays unwarped.

    ``template_gradient`` is ``(du/dx, du/dy, dv/dx, dv/dy)`` and
    ``A = I + grad u`` maps an offset from the reference centre to the current
    image. None for exactly zero gradients (A = I), a non-finite value, or
    ``det A <= 0``, which no deformation that keeps the orientation produces.
    A length other than four raises ``ValueError``.
    (A copy of progressive_dic.template_warp_inverse.)
    """
    if len(template_gradient) != 4:
        raise ValueError("template_gradient must be (du/dx, du/dy, dv/dx, dv/dy)")
    ux, uy, vx, vy = (float(value) for value in template_gradient)
    if not all(math.isfinite(value) for value in (ux, uy, vx, vy)):
        return None
    if ux == 0.0 and uy == 0.0 and vx == 0.0 and vy == 0.0:
        return None
    a11, a12, a21, a22 = 1.0 + ux, uy, vx, 1.0 + vy
    det = a11 * a22 - a12 * a21
    if not det > 0.0:
        return None
    return ((a22 / det, -a12 / det), (-a21 / det, a11 / det))


def warp_inverses(gradients) -> Tuple[np.ndarray, np.ndarray]:
    """Apply template_warp_inverse to every row of a (k, 4) gradient array.

    Rows are (du/dx, du/dy, dv/dx, dv/dy). Returns ``(inverses, warp)``:
    float64 (k, 2, 2) holding A^-1 of row j where ``warp[j]`` is True, and
    zero where template_warp_inverse gives None (zero, non-finite or
    orientation-reversing gradients: the plain template).
    """
    values = np.asarray(gradients, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("gradients must be a (k, 4) array of (du/dx, du/dy, dv/dx, dv/dy)")
    inverses = np.zeros((len(values), 2, 2), dtype=np.float64)
    warp = np.zeros(len(values), dtype=bool)
    for j, row in enumerate(values.tolist()):
        inverse = template_warp_inverse(row)
        if inverse is not None:
            inverses[j] = inverse
            warp[j] = True
    return inverses, warp


def templates_are_flat(templates) -> np.ndarray:
    """The product's flatness test of each template of a (k, s, s) array: bool (k,).

    True where ``float(np.std(template, dtype=np.float64)) <= FLAT_STD_LIMIT``,
    one call per template as progressive_dic.match_seeded_subset makes it; a
    template with a NaN is not flat. The CUDA session judges its templates
    by the float64 standard deviation of the same pixels on the GPU.
    """
    values = np.asarray(templates)
    if values.ndim != 3:
        raise ValueError("templates must be a (k, s, s) array")
    return np.array([float(np.std(template, dtype=np.float64)) <= FLAT_STD_LIMIT
                     for template in values], dtype=bool)


# ---------------------------------------------------------------------------
# The footprint, non-finite and position parts of the CUDA kernel, and the
# unused quintic B-spline templates. Nothing below uses OpenCV or CuPy.
# ---------------------------------------------------------------------------


def _checked_subset_size(subset_size) -> int:
    ss = subset_size
    if isinstance(ss, (bool, np.bool_)) or not isinstance(ss, (int, np.integer)) or ss < 1 or ss % 2 != 1:
        raise ValueError("subset_size must be a positive odd integer")
    return int(ss)


def _checked_centres(centers) -> np.ndarray:
    centres = np.asarray(centers)
    if centres.ndim != 2 or centres.shape[1] != 2 or centres.dtype.kind not in "iu":
        raise ValueError("centers must be a (k, 2) integer array of (x, y)")
    return centres.astype(np.int64, copy=False)


def _checked_inverses(inverses, k) -> np.ndarray:
    if (not isinstance(inverses, np.ndarray) or inverses.dtype != np.float64
            or inverses.shape != (k, 2, 2)):
        raise ValueError("inverses must be float64 of shape (k, 2, 2) from warp_inverses")
    return inverses


def _checked_flags(flags, k, name) -> np.ndarray:
    values = np.asarray(flags)
    if values.dtype != np.bool_ or values.shape != (k,):
        raise ValueError(f"{name} must be a boolean array of length k")
    return values


def _reference32(reference) -> np.ndarray:
    """The reference as the worker holds it: a 2-D float32 image."""
    image = np.asarray(reference)
    if image.ndim != 2:
        raise ValueError("reference must be a 2-D image")
    return np.asarray(image, dtype=np.float32)


def bspline5_fill_nonfinite(reference) -> np.ndarray:
    """The float64 image that the templates read (KeysReference.image).

    The unused quintic coefficients are made from it. The
    reference as float32 (the worker's copy; 8-bit and 16-bit images
    convert exactly), then float64, with every non-finite pixel set to
    ``float(np.median(...))`` of the finite pixels, zero when no pixel is
    finite: the rule of the IC-GN sessions for a current image
    (FixedReferenceICGNSession.prepare_frame and the product's
    OpenCVBackend._icgn_prepare_frame). A finite image is returned unfilled.
    """
    image64 = _reference32(reference).astype(np.float64)
    finite = np.isfinite(image64)
    if finite.all():
        return image64
    fill = float(np.median(image64[finite])) if finite.any() else 0.0
    return np.where(finite, image64, fill)


def nonfinite_integral(reference) -> np.ndarray:
    """The integral image (int32, (H + 1) x (W + 1)) of the non-finite reference pixels.

    ``table[y, x]`` is the number of non-finite pixels of the float32
    reference in the rows above ``y`` and the columns left of ``x``;
    boxes_hold_nonfinite reads four entries per box.
    """
    image = _reference32(reference)
    height, width = image.shape
    if height * width > np.iinfo(np.int32).max:
        raise ValueError("the reference has too many pixels for an int32 integral image")
    table = np.zeros((height + 1, width + 1), dtype=np.int32)
    bad = ~np.isfinite(image)
    table[1:, 1:] = np.cumsum(np.cumsum(bad, axis=0, dtype=np.int32), axis=1, dtype=np.int32)
    return table


def boxes_hold_nonfinite(table, boxes) -> np.ndarray:
    """True where the inclusive box (x0, y0, x1, y1) holds a non-finite reference pixel.

    ``table`` is nonfinite_integral of the reference and ``boxes`` an integer
    (k, 4) array of boxes inside the image (warp_footprints gives them for the
    points inside).
    """
    values = np.asarray(table)
    rows = np.asarray(boxes)
    if values.ndim != 2 or values.dtype != np.int32:
        raise ValueError("table must be the int32 integral image of nonfinite_integral")
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
        raise ValueError("boxes must be a (k, 4) integer array of (x0, y0, x1, y1)")
    rows = rows.astype(np.int64, copy=False)
    x0, y0, x1, y1 = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    height, width = values.shape[0] - 1, values.shape[1] - 1
    if np.any((x0 < 0) | (y0 < 0) | (x1 < x0) | (y1 < y0) | (x1 >= width) | (y1 >= height)):
        raise ValueError("boxes must lie inside the image")
    total = (values[y1 + 1, x1 + 1].astype(np.int64) - values[y0, x1 + 1]
             - values[y1 + 1, x0] + values[y0, x0])
    return total > 0


@dataclass(frozen=True)
class BSpline5Reference:
    """What the warped templates read from one reference image (prepare_bspline5_reference).

    ``coefficients`` (float64, H x W): the quintic B-spline coefficients of
    bspline5_fill_nonfinite of the reference. ``nonfinite_table`` (int32,
    (H + 1) x (W + 1)): its nonfinite_integral. Both are read-only.
    """

    coefficients: np.ndarray
    nonfinite_table: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        height, width = self.coefficients.shape
        return int(height), int(width)


def prepare_bspline5_reference(reference) -> BSpline5Reference:
    """The coefficients and the non-finite table of a reference image, made once per reference.

    The coefficients are remap_emulation.bspline5_prefilter of
    bspline5_fill_nonfinite (SciPy's spline_filter with order 5 and the
    mirror boundary, bit for bit).
    """
    coefficients = bspline5_prefilter(bspline5_fill_nonfinite(reference))
    table = nonfinite_integral(reference)
    coefficients.flags.writeable = False
    table.flags.writeable = False
    return BSpline5Reference(coefficients, table)


def warp_footprints(centers, subset_size, inverses, image_shape) -> Tuple[np.ndarray, np.ndarray]:
    """The footprint test of warped_reference_template for many points at once.

    ``centers`` are integer reference centres (x, y), shape (k, 2), and
    ``inverses`` float64 (k, 2, 2) from warp_inverses. Returns ``(inside,
    boxes)``: ``inside`` (bool, k) is False exactly where
    warped_reference_template returns None, and ``boxes`` (int64, k x 4)
    holds the inclusive footprint box (x0, y0, x1, y1) of the points inside
    (zero elsewhere). The float64 operations and their order are the
    product's: ``reach_x = (|b11| + |b12|) * half``,
    ``x0 = floor(cx - reach_x) - 2``, ``x1 = floor(cx + reach_x) + 3`` and
    the same with b21, b22 for y; inside when 0 <= x0, 0 <= y0, x1 < W and
    y1 < H. An inverse beyond the float64 range (det A below about 1e-308),
    for which the product's int() raises OverflowError, is outside.
    """
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    height, width = (int(v) for v in image_shape)
    half = ss // 2
    reach_x = (np.abs(inv[:, 0, 0]) + np.abs(inv[:, 0, 1])) * half
    reach_y = (np.abs(inv[:, 1, 0]) + np.abs(inv[:, 1, 1])) * half
    cx = centres[:, 0].astype(np.float64)
    cy = centres[:, 1].astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        x0 = np.floor(cx - reach_x) - 2.0
        x1 = np.floor(cx + reach_x) + 3.0
        y0 = np.floor(cy - reach_y) - 2.0
        y1 = np.floor(cy + reach_y) + 3.0
        inside = (x0 >= 0.0) & (y0 >= 0.0) & (x1 < width) & (y1 < height)
    boxes = np.zeros((k, 4), dtype=np.int64)
    if inside.any():
        boxes[inside] = np.column_stack((x0, y0, x1, y1))[inside].astype(np.int64)
    return inside, boxes


def bspline5_template_coordinates(centers, subset_size, inverses) -> Tuple[np.ndarray, np.ndarray]:
    """The positions the warped template pixels sample: ``(x, y)``, float64 (k, s, s) each.

    Pixel (row r, column c) of a point, with ``dx = c - half`` and
    ``dy = r - half``, samples ``x = cx + ((b11 * dx) + (b12 * dy))`` and
    ``y = cy + ((b21 * dx) + (b22 * dy))``: every multiplication and
    addition one IEEE-754 binary64 operation in this order (no FMA; the CUDA
    kernel uses __dmul_rn and __dadd_rn). The same (dx, dy) of a point gives
    the same position at every subset size.
    """
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    offsets = np.arange(ss, dtype=np.float64) - float(ss // 2)
    dx = offsets[None, None, :]
    dy = offsets[None, :, None]
    cx = centres[:, 0].astype(np.float64)[:, None, None]
    cy = centres[:, 1].astype(np.float64)[:, None, None]
    b11, b12 = inv[:, 0, 0][:, None, None], inv[:, 0, 1][:, None, None]
    b21, b22 = inv[:, 1, 0][:, None, None], inv[:, 1, 1][:, None, None]
    x = cx + ((b11 * dx) + (b12 * dy))
    y = cy + ((b21 * dx) + (b22 * dy))
    return x, y


def sample_bspline5_templates(coefficients, centers, subset_size, inverses) -> np.ndarray:
    """Warped templates (float32, k x s x s) sampled from quintic B-spline coefficients.

    remap_emulation.bspline5_sample (SciPy's map_coordinates with order 5,
    the mirror boundary and no prefilter, bit for bit) at the positions of
    bspline5_template_coordinates, rounded to float32. No footprint or
    non-finite test; bspline5_warp_templates adds both.
    """
    x, y = bspline5_template_coordinates(centers, subset_size, inverses)
    if not x.size:
        return np.zeros(x.shape, dtype=np.float32)
    return bspline5_sample(coefficients, x, y).reshape(x.shape).astype(np.float32)


def bspline5_kernel_templates(prepared, centers, subset_size, inverses, nonfinite) -> np.ndarray:
    """What the unused quintic CUDA kernel writes for k points inside the image.

    float32 (k, s, s). Every pixel of a point whose ``nonfinite`` is True is
    NaN (the float32 of ``np.float32(np.nan)``, 0x7fc00000); every other
    point is sample_bspline5_templates of ``prepared.coefficients``. No
    footprint test: the caller passes the points that warp_footprints finds
    inside and the boxes_hold_nonfinite of their boxes.
    """
    if not isinstance(prepared, BSpline5Reference):
        raise ValueError("prepared must come from prepare_bspline5_reference")
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    bad = _checked_flags(nonfinite, k, "nonfinite")
    templates = np.empty((k, ss, ss), dtype=np.float32)
    templates[bad] = np.float32(np.nan)
    good = ~bad
    if good.any():
        templates[good] = sample_bspline5_templates(prepared.coefficients, centres[good], ss,
                                                    inv[good])
    return templates


@dataclass(frozen=True)
class StageTemplates:
    """The warped templates of k points at one subset size (keys_warp_templates).

    The unused bspline5_warp_templates returns the same container
    (named BSpline5Templates there).
    ``codes`` (int8, k): WARP_PLAIN, WARP_APPLIED or WARP_OUTSIDE.
    ``templates`` (float32, k x s x s): the warped template where the code is
    WARP_APPLIED (every pixel NaN where ``nonfinite``), zero elsewhere.
    ``nonfinite`` (bool, k): WARP_APPLIED and the footprint box holds a
    non-finite reference pixel. ``flat`` (bool, k): WARP_APPLIED and
    templates_are_flat (a NaN template is not flat).
    """

    codes: np.ndarray
    templates: np.ndarray
    nonfinite: np.ndarray
    flat: np.ndarray

    @property
    def applied(self) -> np.ndarray:
        return self.codes == WARP_APPLIED

    @property
    def applied_count(self) -> int:
        return int(np.count_nonzero(self.codes == WARP_APPLIED))

    @property
    def outside_count(self) -> int:
        return int(np.count_nonzero(self.codes == WARP_OUTSIDE))

    @property
    def croppable(self) -> np.ndarray:
        """Points whose template gives that of every smaller size by crop_templates.

        A smaller size of the same point has a footprint box inside this one,
        so it is inside the image and holds no non-finite pixel either.
        """
        return (self.codes == WARP_APPLIED) & ~self.nonfinite


# The container's name in the unused quintic parts.
BSpline5Templates = StageTemplates


def bspline5_warp_templates(prepared, centers, subset_size, inverses, warp) -> BSpline5Templates:
    """The warped templates of k points at one subset size: the NumPy reference of a stage.

    ``prepared`` comes from prepare_bspline5_reference of the reference
    image; ``centers`` are the integer reference centres (x, y), shape
    (k, 2), and ``inverses`` and ``warp`` come from warp_inverses. A point
    whose ``warp`` is False keeps its plain template (WARP_PLAIN). Every
    other point takes the footprint test of warped_reference_template
    (warp_footprints): outside the image, the plain template (WARP_OUTSIDE);
    inside, the quintic kernel's template (bspline5_kernel_templates, every
    pixel NaN when the footprint box holds a non-finite reference pixel;
    WARP_APPLIED). templates_are_flat judges the WARP_APPLIED templates.
    """
    if not isinstance(prepared, BSpline5Reference):
        raise ValueError("prepared must come from prepare_bspline5_reference")
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    flags = _checked_flags(warp, k, "warp")
    codes = np.full(k, WARP_PLAIN, dtype=np.int8)
    templates = np.zeros((k, ss, ss), dtype=np.float32)
    nonfinite = np.zeros(k, dtype=bool)
    flat = np.zeros(k, dtype=bool)
    todo = np.flatnonzero(flags)
    if todo.size:
        inside, boxes = warp_footprints(centres[todo], ss, inv[todo], prepared.shape)
        codes[todo[~inside]] = WARP_OUTSIDE
        made = todo[inside]
        if made.size:
            codes[made] = WARP_APPLIED
            bad = boxes_hold_nonfinite(prepared.nonfinite_table, boxes[inside])
            nonfinite[made] = bad
            templates[made] = bspline5_kernel_templates(prepared, centres[made], ss, inv[made], bad)
            flat[made] = templates_are_flat(templates[made])
    return BSpline5Templates(codes, templates, nonfinite, flat)


def crop_templates(templates, subset_size) -> np.ndarray:
    """The centre ``subset_size`` square of each template (k x S x S, S >= subset_size, both odd).

    For a point that keys_warp_templates (or bspline5_warp_templates) warped
    at size S without a non-finite pixel (StageTemplates.croppable), the
    crop is bit for bit its template at the smaller size.
    """
    values = np.asarray(templates)
    ss = _checked_subset_size(subset_size)
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("templates must be a (k, S, S) array")
    big = values.shape[1]
    if big % 2 != 1 or ss > big:
        raise ValueError("templates must be odd squares at least subset_size wide")
    start = (big - ss) // 2
    return np.ascontiguousarray(values[:, start:start + ss, start:start + ss])


# ---------------------------------------------------------------------------
# Keys' cubic templates in float64: the arithmetic
# reference of the CUDA kernel progressive_warp_keys. Nothing below uses
# OpenCV or CuPy.
# ---------------------------------------------------------------------------

# OpenCV's interpolateCubic: Keys' cubic kernel with a = -0.75 (Keys, 1981,
# https://doi.org/10.1109/TASSP.1981.1163711), and the constants of its four
# weights (every one exact in binary64).
KEYS_A = -0.75
KEYS_5A = -3.75
KEYS_8A = -6.0
KEYS_4A = -3.0
KEYS_A_PLUS_2 = 1.25
KEYS_A_PLUS_3 = 2.25
# The template pixels sample_keys_templates interpolates at once (memory
# only; the values do not depend on it).
_KEYS_CHUNK_PIXELS = 1 << 18


def keys_weights(t) -> np.ndarray:
    """The four weights of Keys' cubic kernel (a = -0.75) at fractional positions ``t``.

    float64, shape ``t.shape + (4,)``, for the taps at -1, 0, 1 and 2 from
    the floor of the position. OpenCV's interpolateCubic in float64, one
    IEEE-754 binary64 operation at a time in this order (the CUDA kernel's
    keys_weights uses __dadd_rn, __dsub_rn and __dmul_rn):
    ``t1 = t + 1; m = A*t1; m = m - 5A; m = m*t1; m = m + 8A; m = m*t1;
    w0 = m - 4A``, ``n = (A+2)*t; n = n - (A+3); n = n*t; n = n*t;
    w1 = n + 1``, ``u = 1 - t; q = (A+2)*u; q = q - (A+3); q = q*u;
    q = q*u; w2 = q + 1`` and ``w3 = ((1 - w0) - w1) - w2``. At t = 0 the
    weights are (0, 1, 0, 0) exactly, so whole-pixel positions read the
    pixel itself.
    """
    t = np.asarray(t, dtype=np.float64)
    t1 = t + 1.0
    m = KEYS_A * t1
    m = m - KEYS_5A
    m = m * t1
    m = m + KEYS_8A
    m = m * t1
    w0 = m - KEYS_4A
    n = KEYS_A_PLUS_2 * t
    n = n - KEYS_A_PLUS_3
    n = n * t
    n = n * t
    w1 = n + 1.0
    u = 1.0 - t
    q = KEYS_A_PLUS_2 * u
    q = q - KEYS_A_PLUS_3
    q = q * u
    q = q * u
    w2 = q + 1.0
    w3 = ((1.0 - w0) - w1) - w2
    return np.stack((w0, w1, w2, w3), axis=-1)


@dataclass(frozen=True)
class KeysReference:
    """What the Keys templates read from one reference image (prepare_keys_reference).

    ``image`` (float64, H x W, C order): bspline5_fill_nonfinite of the
    reference, every non-finite pixel set to the median of the finite ones
    (a footprint box with one gives a NaN template, so the fill is never
    read). ``nonfinite_table`` (int32, (H + 1) x (W + 1)): its
    nonfinite_integral. Both are read-only.
    """

    image: np.ndarray
    nonfinite_table: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        height, width = self.image.shape
        return int(height), int(width)


def prepare_keys_reference(reference) -> KeysReference:
    """The float64 image and the non-finite table of a reference image, made once per reference."""
    image = np.ascontiguousarray(bspline5_fill_nonfinite(reference), dtype=np.float64)
    table = nonfinite_integral(reference)
    image.flags.writeable = False
    table.flags.writeable = False
    return KeysReference(image, table)


def _keys_sample(image, x, y) -> np.ndarray:
    """The Keys interpolation of ``image`` at positions ``x``, ``y`` (float64 arrays): float32."""
    height, width = image.shape
    fx0 = np.floor(x)
    fy0 = np.floor(y)
    ix = fx0.astype(np.int64)
    iy = fy0.astype(np.int64)
    wx = keys_weights(x - fx0)
    wy = keys_weights(y - fy0)
    # The taps at -1, 0, 1 and 2 from the floor, clamped to the image as a
    # safety only: for a point that passes warp_footprints every tap lies in
    # its footprint box, so the clamp changes nothing.
    taps = np.arange(-1, 3, dtype=np.int64)
    cols = np.clip(ix[..., None] + taps, 0, width - 1)
    rows = np.clip(iy[..., None] + taps, 0, height - 1)
    total = None
    for j in range(4):
        p = image[rows[..., j, None], cols]
        w = wy[..., j, None] * wx
        r = p[..., 0] * w[..., 0]
        r = r + p[..., 1] * w[..., 1]
        r = r + p[..., 2] * w[..., 2]
        r = r + p[..., 3] * w[..., 3]
        total = r if total is None else total + r
    return total.astype(np.float32)


def sample_keys_templates(image, centers, subset_size, inverses) -> np.ndarray:
    """Warped templates (float32, k x s x s): Keys' cubic kernel on a float64 image.

    ``image`` is the float64 reference that the kernel reads
    (KeysReference.image). Pixel (row r, column c) of a point is sampled at
    the position (x, y) of bspline5_template_coordinates, the positions of
    the quintic kernel: ``fx0 = floor(x)``, ``ix = int(fx0)``,
    ``tx = x - fx0`` (y likewise) and the weights ``wx = keys_weights(tx)``,
    ``wy = keys_weights(ty)``. The 4 x 4 taps are the rows ``iy - 1 + j`` and
    the columns ``ix - 1 + i`` (j, i = 0..3), clamped to the image (a safety
    only). With ``w[j][i] = wy[j] * wx[i]`` each row sums
    ``r_j = ((p[j][0]*w[j][0] + p[j][1]*w[j][1]) + p[j][2]*w[j][2]) +
    p[j][3]*w[j][3]`` from its first product, the value is
    ``((r_0 + r_1) + r_2) + r_3`` (the order of OpenCV's float sum in
    remapBicubic), every operation one binary64 operation, and it is rounded
    to float32 (nearest, ties to even). No footprint or non-finite test;
    keys_warp_templates adds both.
    """
    values = np.asarray(image)
    if values.ndim != 2 or values.dtype != np.float64:
        raise ValueError("image must be a 2-D float64 image (KeysReference.image)")
    x, y = bspline5_template_coordinates(centers, subset_size, inverses)
    templates = np.empty(x.shape, dtype=np.float32)
    k, ss = x.shape[0], x.shape[1]
    step = max(1, _KEYS_CHUNK_PIXELS // (ss * ss))
    for start in range(0, k, step):
        stop = start + step
        templates[start:stop] = _keys_sample(values, x[start:stop], y[start:stop])
    return templates


def kernel_templates(prepared, centers, subset_size, inverses, nonfinite) -> np.ndarray:
    """What the CUDA kernel writes for k points inside the image: float32 (k, s, s).

    Every pixel of a point whose ``nonfinite`` is True is NaN (the float32
    of ``np.float32(np.nan)``, 0x7fc00000); every other point is
    sample_keys_templates of ``prepared.image``. No footprint test: the
    caller passes the points that warp_footprints finds inside and the
    boxes_hold_nonfinite of their boxes.
    """
    if not isinstance(prepared, KeysReference):
        raise ValueError("prepared must come from prepare_keys_reference")
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    bad = _checked_flags(nonfinite, k, "nonfinite")
    templates = np.empty((k, ss, ss), dtype=np.float32)
    templates[bad] = np.float32(np.nan)
    good = ~bad
    if good.any():
        templates[good] = sample_keys_templates(prepared.image, centres[good], ss, inv[good])
    return templates


class HostTemplateWarp:
    """The NumPy twin of progressive_carryover_backend.CudaTemplateWarp.

    Made once per reference (prepare_keys_reference). ``table`` and
    ``has_nonfinite`` serve the box test; ``templates`` returns what the
    kernel writes (kernel_templates: Keys' cubic kernel in float64) and a
    kernel time of zero. The emulated session of the CPU-only tests makes
    its templates with it.
    """

    def __init__(self, reference):
        self.prepared = prepare_keys_reference(reference)
        self.closed = False

    @property
    def table(self) -> np.ndarray:
        return self.prepared.nonfinite_table

    @property
    def has_nonfinite(self) -> bool:
        return bool(self.prepared.nonfinite_table[-1, -1])

    @property
    def shape(self) -> Tuple[int, int]:
        return self.prepared.shape

    def templates(self, centers, subset_size, inverses, nonfinite):
        """``(templates, kernel_ms)``: kernel_templates of the points and 0.0."""
        if self.closed:
            raise RuntimeError("the template warp is closed")
        return kernel_templates(self.prepared, centers, subset_size, inverses, nonfinite), 0.0

    def close(self):
        self.closed = True


def keys_warp_templates(prepared, centers, subset_size, inverses, warp) -> StageTemplates:
    """The warped templates of k points at one subset size: the NumPy reference of a stage.

    ``prepared`` comes from prepare_keys_reference of the reference image;
    ``centers`` are the integer reference centres (x, y), shape (k, 2), and
    ``inverses`` and ``warp`` come from warp_inverses. A point whose
    ``warp`` is False keeps its plain template (WARP_PLAIN). Every other
    point takes the footprint test of warped_reference_template
    (warp_footprints): outside the image, the plain template (WARP_OUTSIDE);
    inside, the kernel's template (kernel_templates: Keys' cubic kernel in
    float64, every pixel NaN when the footprint box holds a non-finite
    reference pixel; WARP_APPLIED). templates_are_flat judges the
    WARP_APPLIED templates. The steps of bspline5_warp_templates with the
    Keys kernel.
    """
    if not isinstance(prepared, KeysReference):
        raise ValueError("prepared must come from prepare_keys_reference")
    ss = _checked_subset_size(subset_size)
    centres = _checked_centres(centers)
    k = len(centres)
    inv = _checked_inverses(inverses, k)
    flags = _checked_flags(warp, k, "warp")
    codes = np.full(k, WARP_PLAIN, dtype=np.int8)
    templates = np.zeros((k, ss, ss), dtype=np.float32)
    nonfinite = np.zeros(k, dtype=bool)
    flat = np.zeros(k, dtype=bool)
    todo = np.flatnonzero(flags)
    if todo.size:
        inside, boxes = warp_footprints(centres[todo], ss, inv[todo], prepared.shape)
        codes[todo[~inside]] = WARP_OUTSIDE
        made = todo[inside]
        if made.size:
            codes[made] = WARP_APPLIED
            bad = boxes_hold_nonfinite(prepared.nonfinite_table, boxes[inside])
            nonfinite[made] = bad
            templates[made] = kernel_templates(prepared, centres[made], ss, inv[made], bad)
            flat[made] = templates_are_flat(templates[made])
    return StageTemplates(codes, templates, nonfinite, flat)


# ---------------------------------------------------------------------------
# The CUDA kernels: the unused quintic kernel (kept; no session
# compiles it) and the Keys kernel that
# progressive_carryover_backend.CudaTemplateWarp compiles.
# ---------------------------------------------------------------------------

_WARP_KERNEL_BODY = r"""
extern "C" __global__ void progressive_warp_bspline5(
    const double* __restrict__ coeffs,
    const int height,
    const int width,
    const int count,
    const int size,
    const int* __restrict__ center_x,
    const int* __restrict__ center_y,
    const double* __restrict__ inverses,
    const unsigned char* __restrict__ nonfinite,
    float* __restrict__ templates)
{
    // One block per point; each thread takes every blockDim.x-th pixel.
    const int point = (int)blockIdx.x;
    if (point >= count) return;
    const int pixels = size * size;
    float* out = templates + (size_t)point * (size_t)pixels;
    if (nonfinite[point]) {
        // The footprint box holds a non-finite reference pixel.
        const float nan_value = __int_as_float(0x7fc00000);
        for (int i = (int)threadIdx.x; i < pixels; i += (int)blockDim.x) out[i] = nan_value;
        return;
    }
    const int half = size / 2;
    const double cx = (double)center_x[point];
    const double cy = (double)center_y[point];
    const double b11 = inverses[(size_t)point * 4];
    const double b12 = inverses[(size_t)point * 4 + 1];
    const double b21 = inverses[(size_t)point * 4 + 2];
    const double b22 = inverses[(size_t)point * 4 + 3];
    for (int i = (int)threadIdx.x; i < pixels; i += (int)blockDim.x) {
        const int r = i / size;
        const int c = i - r * size;
        const double dx = (double)(c - half);
        const double dy = (double)(r - half);
        const double x = __dadd_rn(cx, __dadd_rn(__dmul_rn(b11, dx), __dmul_rn(b12, dy)));
        const double y = __dadd_rn(cy, __dadd_rn(__dmul_rn(b21, dx), __dmul_rn(b22, dy)));
        out[i] = __double2float_rn(sample_frame((const float*)0, coeffs, height, width, x, y));
    }
}
"""


def bspline5_warp_kernel_source() -> str:
    """The CUDA source of the warped templates: the quintic sampler of IC-GN, then the kernel.

    ``icgn_backend._SAMPLERS["bspline5"]`` (SciPy's map_coordinates with
    order 5 and the mirror boundary, operation for operation; the IC-GN
    kernels use the same text) followed by ``progressive_warp_bspline5``:
    one block of WARP_KERNEL_THREADS threads per point. A point whose
    ``nonfinite`` is set gets NaN in every pixel; every other pixel (row r,
    column c) samples the coefficients at the positions of
    bspline5_template_coordinates (__dmul_rn and __dadd_rn in that order, no
    FMA) and is rounded to float32 (__double2float_rn), as kernel_templates
    computes it. The taps read the coefficients of the whole image with the
    mirror boundary, so a tap one pixel outside the footprint box (a
    rounding case, weight below 1e-45) reads a finite coefficient. One text
    for every subset size and every IC-GN interpolation, and no shared
    memory, so one compiled function serves every stage.
    """
    from .icgn_backend import _SAMPLERS

    return _SAMPLERS["bspline5"] + _WARP_KERNEL_BODY


_KEYS_KERNEL_SOURCE = r"""
__device__ __forceinline__ void keys_weights(const double t, double* w)
{
    // OpenCV's interpolateCubic (a = -0.75) in double: one rounded operation
    // at a time in the order of progressive_warp.keys_weights (no FMA).
    const double t1 = __dadd_rn(t, 1.0);
    double m = __dmul_rn(-0.75, t1);
    m = __dsub_rn(m, -3.75);
    m = __dmul_rn(m, t1);
    m = __dadd_rn(m, -6.0);
    m = __dmul_rn(m, t1);
    w[0] = __dsub_rn(m, -3.0);
    double n = __dmul_rn(1.25, t);
    n = __dsub_rn(n, 2.25);
    n = __dmul_rn(n, t);
    n = __dmul_rn(n, t);
    w[1] = __dadd_rn(n, 1.0);
    const double u = __dsub_rn(1.0, t);
    double q = __dmul_rn(1.25, u);
    q = __dsub_rn(q, 2.25);
    q = __dmul_rn(q, u);
    q = __dmul_rn(q, u);
    w[2] = __dadd_rn(q, 1.0);
    w[3] = __dsub_rn(__dsub_rn(__dsub_rn(1.0, w[0]), w[1]), w[2]);
}

__device__ __forceinline__ int keys_clamp(const int k, const int limit)
{
    // A safety only: every tap of a point inside lies in its footprint box.
    return k < 0 ? 0 : (k >= limit ? limit - 1 : k);
}

__device__ __forceinline__ double keys_sample(
    const double* __restrict__ image, const int height, const int width,
    const double x, const double y)
{
    const double fx0 = floor(x);
    const double fy0 = floor(y);
    const int ix = (int)fx0;
    const int iy = (int)fy0;
    double wx[4];
    double wy[4];
    keys_weights(__dsub_rn(x, fx0), wx);
    keys_weights(__dsub_rn(y, fy0), wy);
    int col[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) col[i] = keys_clamp(ix - 1 + i, width);
    double sums[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const double* line = image + (size_t)keys_clamp(iy - 1 + j, height) * (size_t)width;
        double acc = __dmul_rn(line[col[0]], __dmul_rn(wy[j], wx[0]));
        acc = __dadd_rn(acc, __dmul_rn(line[col[1]], __dmul_rn(wy[j], wx[1])));
        acc = __dadd_rn(acc, __dmul_rn(line[col[2]], __dmul_rn(wy[j], wx[2])));
        acc = __dadd_rn(acc, __dmul_rn(line[col[3]], __dmul_rn(wy[j], wx[3])));
        sums[j] = acc;
    }
    return __dadd_rn(__dadd_rn(__dadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
}

extern "C" __global__ void progressive_warp_keys(
    const double* __restrict__ image,
    const int height,
    const int width,
    const int count,
    const int size,
    const int* __restrict__ center_x,
    const int* __restrict__ center_y,
    const double* __restrict__ inverses,
    const unsigned char* __restrict__ nonfinite,
    float* __restrict__ templates)
{
    // One block per point; each thread takes every blockDim.x-th pixel.
    const int point = (int)blockIdx.x;
    if (point >= count) return;
    const int pixels = size * size;
    float* out = templates + (size_t)point * (size_t)pixels;
    if (nonfinite[point]) {
        // The footprint box holds a non-finite reference pixel.
        const float nan_value = __int_as_float(0x7fc00000);
        for (int i = (int)threadIdx.x; i < pixels; i += (int)blockDim.x) out[i] = nan_value;
        return;
    }
    const int half = size / 2;
    const double cx = (double)center_x[point];
    const double cy = (double)center_y[point];
    const double b11 = inverses[(size_t)point * 4];
    const double b12 = inverses[(size_t)point * 4 + 1];
    const double b21 = inverses[(size_t)point * 4 + 2];
    const double b22 = inverses[(size_t)point * 4 + 3];
    for (int i = (int)threadIdx.x; i < pixels; i += (int)blockDim.x) {
        const int r = i / size;
        const int c = i - r * size;
        const double dx = (double)(c - half);
        const double dy = (double)(r - half);
        const double x = __dadd_rn(cx, __dadd_rn(__dmul_rn(b11, dx), __dmul_rn(b12, dy)));
        const double y = __dadd_rn(cy, __dadd_rn(__dmul_rn(b21, dx), __dmul_rn(b22, dy)));
        out[i] = __double2float_rn(keys_sample(image, height, width, x, y));
    }
}
"""


def keys_warp_kernel_source() -> str:
    """The CUDA source of the warped templates: Keys' cubic kernel in float64.

    keys_weights, keys_clamp and keys_sample, then ``progressive_warp_keys``
    (WARP_KERNEL_NAME): one block of WARP_KERNEL_THREADS threads per point,
    with the arguments of the quintic kernel except that the first is the
    float64 reference (KeysReference.image) instead of its coefficients. A
    point whose ``nonfinite`` is set gets NaN in every pixel; every other
    pixel (row r, column c) is sampled at the positions of
    bspline5_template_coordinates as sample_keys_templates samples it: the
    weights of keys_weights, the 4 x 4 taps from the floor (clamped to the
    image, a safety only), ``w[j][i] = wy[j] * wx[i]``, each row summed from
    its first product, the rows summed in order, every double addition,
    subtraction and multiplication one __dadd_rn, __dsub_rn or __dmul_rn
    (NVRTC's default --fmad=true would otherwise fuse a multiply and an
    add), and the sum rounded to float32 (__double2float_rn), as
    kernel_templates computes it. One text for every subset size and every
    IC-GN interpolation, with no shared memory, so one compiled function
    serves every stage.
    """
    return _KEYS_KERNEL_SOURCE
