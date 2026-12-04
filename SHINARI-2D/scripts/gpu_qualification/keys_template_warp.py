"""Keys' cubic warped reference templates in float64 on the CPU, with counted calls.

The GPU progressive carry-over (1.25.0) warps the reference template of every
stage with Keys' cubic kernel (a = -0.75, the weights of OpenCV's INTER_CUBIC)
computed in float64 at positions that are not rounded. The CPU product
(src.core.progressive_dic.warped_reference_template) uses the same kernel
through cv2.warpAffine, which rounds the positions to 1/32 px and sums
float32 weights in float32. KeysTemplateWarp makes the GPU's templates on the
CPU, called exactly as the product's function is, so that a CPU run, a
simulated worker session or a qualification script can substitute it for the
product's function (substitute_template_warp) and compare like with like:

* footprint: the product's lines, so it returns None exactly where the
  product's function does (the caller then matches the plain template);
* image: the reference as float32, then float64, with every non-finite
  pixel set to the median of the finite pixels (zero when none is finite),
  made once per reference image;
* a footprint box that holds a non-finite reference pixel gives a template
  of NaN only;
* pixel (row r, column c) with ``dx = c - half``, ``dy = r - half`` samples
  ``x = cx + ((b11 * dx) + (b12 * dy))``, ``y = cy + ((b21 * dx) +
  (b22 * dy))``; with ``fx0 = floor(x)``, ``tx = x - fx0`` (y likewise) the
  weights are those of keys_weights below, ``w[j][i] = wy[j] * wx[i]``, the
  taps are rows ``floor(y) - 1 + j`` and columns ``floor(x) - 1 + i``
  (j, i = 0..3, clamped to the image as a safety only), each row sums
  ``((p0*w0 + p1*w1) + p2*w2) + p3*w3`` from its first product, the value
  is ``((r0 + r1) + r2) + r3``, every operation one IEEE-754 binary64
  operation in this order, and it is rounded to float32 (nearest, ties to
  even).

These are the rules of the GPU worker's NumPy reference
(shinari_gpu_zncc.progressive_warp: keys_weights, prepare_keys_reference,
kernel_templates, HostTemplateWarp and keys_warp_templates), with the same
operations in the same order, so the templates are the same float32 bits;
the tests fix this module to it and to the product's footprint decisions.
This module imports neither the worker nor OpenCV.

TemplateWarpCounter wraps any function of that call form, the product's
included, and counts the templates and the None it returns. The reference
must not change in place while a KeysTemplateWarp holds its float64 image; a
different array object with other values makes a new one.
"""
from __future__ import annotations

import hashlib
import math
import threading
from contextlib import contextmanager

import numpy as np

__all__ = ["KeysTemplateWarp", "TemplateWarpCounter", "keys_weights",
           "substitute_template_warp"]

# OpenCV's interpolateCubic: Keys' cubic kernel with a = -0.75, and the
# constants of its four weights (every one exact in binary64).
KEYS_A = -0.75
KEYS_5A = -3.75
KEYS_8A = -6.0
KEYS_4A = -3.0
KEYS_A_PLUS_2 = 1.25
KEYS_A_PLUS_3 = 2.25


class TemplateWarpCounter:
    """Calls ``function`` (the call form of warped_reference_template) and counts its results.

    ``templates_returned`` and ``none_returned`` count the calls that
    returned a template and None. Safe to call from several threads.
    """

    def __init__(self, function):
        self._function = function
        self._count_lock = threading.Lock()
        self.templates_returned = 0
        self.none_returned = 0

    def __call__(self, reference, reference_center_xy, subset_size, inverse):
        made = self._function(reference, reference_center_xy, subset_size, inverse)
        with self._count_lock:
            if made is None:
                self.none_returned += 1
            else:
                self.templates_returned += 1
        return made

    def counts(self) -> dict:
        with self._count_lock:
            return {"templates_returned": self.templates_returned,
                    "none_returned": self.none_returned}


def keys_weights(t) -> np.ndarray:
    """The four weights of Keys' cubic kernel (a = -0.75) at fractional positions ``t``.

    float64, shape ``t.shape + (4,)``, for the taps at -1, 0, 1 and 2 from
    the floor of the position, one binary64 operation at a time in this
    order: ``t1 = t + 1; m = A*t1; m = m - 5A; m = m*t1; m = m + 8A;
    m = m*t1; w0 = m - 4A``, ``n = (A+2)*t; n = n - (A+3); n = n*t; n = n*t;
    w1 = n + 1``, ``u = 1 - t; q = (A+2)*u; q = q - (A+3); q = q*u;
    q = q*u; w2 = q + 1`` and ``w3 = ((1 - w0) - w1) - w2``.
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


def _keys_sample(image64: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Keys' cubic interpolation of the float64 ``image64`` at float64 ``x``, ``y``: float32."""
    height, width = image64.shape
    fx0 = np.floor(x)
    fy0 = np.floor(y)
    ix = fx0.astype(np.int64)
    iy = fy0.astype(np.int64)
    wx = keys_weights(x - fx0)
    wy = keys_weights(y - fy0)
    # Clamped to the image as a safety only: for a footprint inside the image
    # every tap lies in the footprint box, so the clamp changes nothing.
    taps = np.arange(-1, 3, dtype=np.int64)
    cols = np.clip(ix[..., None] + taps, 0, width - 1)
    rows = np.clip(iy[..., None] + taps, 0, height - 1)
    total = None
    for j in range(4):
        p = image64[rows[..., j, None], cols]
        w = wy[..., j, None] * wx
        r = p[..., 0] * w[..., 0]
        r = r + p[..., 1] * w[..., 1]
        r = r + p[..., 2] * w[..., 2]
        r = r + p[..., 3] * w[..., 3]
        total = r if total is None else total + r
    return total.astype(np.float32)


def _digest(image32: np.ndarray) -> str:
    data = np.ascontiguousarray(image32)
    return hashlib.sha256(str(data.shape).encode("ascii") + data.tobytes()).hexdigest()


class KeysTemplateWarp(TemplateWarpCounter):
    """warped_reference_template with Keys' cubic kernel in float64; see the module text.

    The float64 image of the last reference is kept: the same array object
    reuses it at once, another object with equal float32 values after a hash
    of its pixels, and other values make a new one (``reference_builds``
    counts the images made).
    """

    def __init__(self):
        super().__init__(self._warp)
        self._prepare_lock = threading.Lock()
        self._source = None
        self._digest = None
        self._image64 = None
        self._reference32 = None
        self._has_nonfinite = False
        self.reference_builds = 0

    def _prepared(self, reference):
        with self._prepare_lock:
            if reference is not self._source:
                image32 = np.asarray(reference, dtype=np.float32)
                digest = _digest(image32)
                if digest != self._digest:
                    image64 = image32.astype(np.float64)
                    finite = np.isfinite(image64)
                    has_nonfinite = not bool(finite.all())
                    if has_nonfinite:
                        fill = float(np.median(image64[finite])) if finite.any() else 0.0
                        image64 = np.where(finite, image64, fill)
                    image64 = np.ascontiguousarray(image64, dtype=np.float64)
                    image64.flags.writeable = False
                    self._image64 = image64
                    self._has_nonfinite = has_nonfinite
                    self._digest = digest
                    self.reference_builds += 1
                self._reference32 = image32
                self._source = reference
            return self._image64, self._reference32, self._has_nonfinite

    def _warp(self, reference, reference_center_xy, subset_size, inverse):
        ref = np.asarray(reference)
        ss = int(subset_size)
        half = ss // 2
        cx, cy = int(reference_center_xy[0]), int(reference_center_xy[1])
        (b11, b12), (b21, b22) = inverse
        # The footprint lines of progressive_dic.warped_reference_template.
        reach_x = (abs(b11) + abs(b12)) * half
        reach_y = (abs(b21) + abs(b22)) * half
        height, width = ref.shape
        x0 = int(math.floor(cx - reach_x)) - 2
        x1 = int(math.floor(cx + reach_x)) + 3
        y0 = int(math.floor(cy - reach_y)) - 2
        y1 = int(math.floor(cy + reach_y)) + 3
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
            return None
        image64, image32, has_nonfinite = self._prepared(ref)
        if has_nonfinite and not np.isfinite(image32[y0:y1 + 1, x0:x1 + 1]).all():
            return np.full((ss, ss), np.nan, dtype=np.float32)
        offsets = np.arange(ss, dtype=np.float64) - float(half)
        dx = offsets[None, :]
        dy = offsets[:, None]
        b11, b12, b21, b22 = (np.float64(v) for v in (b11, b12, b21, b22))
        x = np.float64(cx) + ((b11 * dx) + (b12 * dy))
        y = np.float64(cy) + ((b21 * dx) + (b22 * dy))
        return _keys_sample(image64, x, y)


@contextmanager
def substitute_template_warp(warp):
    """Inside the block, progressive_dic.match_seeded_subset warps its templates with ``warp``.

    ``warp`` has the call form of progressive_dic.warped_reference_template
    (a KeysTemplateWarp, or a TemplateWarpCounter of the product's
    function). Only calls in this process see it: a process the product
    starts keeps the product's function. The product's function is put back
    when the block ends, also when it raises.
    """
    from src.core import progressive_dic

    original = progressive_dic.warped_reference_template
    progressive_dic.warped_reference_template = warp
    try:
        yield warp
    finally:
        progressive_dic.warped_reference_template = original
