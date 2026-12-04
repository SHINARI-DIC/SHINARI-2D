"""NumPy reproductions of the image samplers used by SHINARI-2D IC-GN.

This module is the arithmetic reference for the GPU IC-GN kernels: the CUDA
samplers in ``icgn_backend`` follow the docstrings below operation by
operation. It imports NumPy and the standard library only (no OpenCV, no
SciPy, nothing from the product ``src`` package), so it also runs inside the
GPU worker.

The B-spline family is reproduced:

``bspline3``
    ``scipy.ndimage.spline_filter(img64, order=3, mode="mirror")`` followed
    by ``scipy.ndimage.map_coordinates(coeffs, (y, x), order=3,
    mode="mirror", prefilter=False)``. The reproduction follows the
    operation order of SciPy's ``ni_splines.c`` / ``ni_interpolation.c``
    (including SciPy's stored pole constant) and is bit for bit identical
    to SciPy 1.17.0 (the version in requirements.txt) and 1.18 on the test
    population. The CUDA implementation must agree with this module
    bit for bit.

``bspline5``
    ``scipy.ndimage.spline_filter(img64, order=5, mode="mirror")`` followed
    by ``scipy.ndimage.map_coordinates(coeffs, (y, x), order=5,
    mode="mirror", prefilter=False)``. Same sources and rules as bspline3,
    with two poles and 6 x 6 taps; ``pow(z, n - 1)`` is taken from
    :func:`integer_power`. Bit for bit identical to SciPy 1.17.0 on the
    test population. The CUDA implementation must agree with this module
    bit for bit.

Rules that the CUDA kernels in ``icgn_backend`` follow:

* Every float64 operation is one IEEE-754 binary64 operation with
  round-to-nearest-even. ``a*b + c`` must NOT be contracted into an FMA:
  use ``__dmul_rn`` / ``__dadd_rn``. The CPU reference (SciPy on x86-64)
  uses no FMA.
* Additions are performed exactly in the order written; no reassociation.
"""

# Provenance: the functions below re-implement, in NumPy, the arithmetic of
#   * SciPy scipy/ndimage/src/ni_splines.c and ni_interpolation.c (cubic and
#     quintic B-spline prefilters, interpolation weights and mirror boundary).
# They follow those sources operation by operation so that the results equal
# those of the library bit for bit. THIRD_PARTY_LICENSES.md reproduces the
# copyright notice and license terms of SciPy.
# integer_power is the ordinary square-and-multiply algorithm, written for
# this project; it is used because it gives the value SciPy 1.17.0 uses for
# pow(z, n - 1) (measured).

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "BSPLINE3_POLE",
    "bspline3_prefilter",
    "bspline3_sample",
    "BSPLINE5_POLES",
    "integer_power",
    "bspline5_prefilter",
    "bspline5_sample",
]

# Points processed per block; bounds the temporary memory of the gathers.
_CHUNK = 1 << 18

# ---------------------------------------------------------------------------
# SciPy cubic B-spline emulation
# ---------------------------------------------------------------------------

#: Pole of the cubic B-spline prefilter as SciPy stores it: the decimal
#: literal ``-0.267949192431122706472553658494127633`` rounded to float64,
#: i.e. ``-0x1.126145e9ecd56p-2`` (= -0.2679491924311227). This is NOT
#: ``math.sqrt(3.0) - 2.0`` (``-0x1.126145e9ecd58p-2``, one ulp further
#: from zero); using that value moves the coefficients by ~2e-13.
BSPLINE3_POLE = -0.267949192431122706472553658494127633


def _bspline3_filter_lines(c: np.ndarray) -> None:
    """Filter every column of ``c`` (float64, shape (n, m)) in place.

    One SciPy line filter (``apply_filter`` in ``ni_splines.c``, mode
    mirror, one pole) applied to all m lines at once along axis 0.
    """
    n = c.shape[0]
    if n <= 1:
        return
    z = BSPLINE3_POLE
    gain = (1.0 - z) * (1.0 - 1.0 / z)
    c *= gain
    # Causal initialisation for mirror boundaries.
    z_n_1 = math.pow(z, n - 1)
    c0 = c[0] + z_n_1 * c[n - 1]
    z_i = z
    for i in range(1, n - 1):
        c0 += z_i * (c[i] + z_n_1 * c[n - 1 - i])
        z_i *= z
    c[0] = c0 / (1.0 - z_n_1 * z_n_1)
    # Causal recursion.
    for i in range(1, n):
        c[i] += z * c[i - 1]
    # Anticausal initialisation and recursion.
    c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0)
    for i in range(n - 2, -1, -1):
        c[i] = z * (c[i + 1] - c[i])


def bspline3_prefilter(image64: np.ndarray) -> np.ndarray:
    """Cubic B-spline coefficients, as ``scipy.ndimage.spline_filter``.

    Equivalent to ``spline_filter(image64, order=3, mode="mirror")`` with
    float64 output. Input ``(H, W)`` of any real dtype (converted to
    float64); returns a new float64 ``(H, W)`` array.

    Exact arithmetic (float64 throughout, SciPy ``ni_splines.c`` order):
    the 1-D filter below is applied to every column (axis 0, lines of
    length ``n = H``) and then, on that result, to every row (axis 1,
    ``n = W``). A line with ``n == 1`` is left unchanged. For a line
    ``c[0..n-1]``::

        z    = -0x1.126145e9ecd56p-2                # pole, see BSPLINE3_POLE
        gain = (1.0 - z) * (1.0 - 1.0 / z)          # = 0x1.8000000000001p+2
        c[i] = c[i] * gain                          # for all i

        # causal initial value (mirror boundary)
        zn1  = pow(z, n - 1)
        c0   = c[0] + zn1 * c[n-1]
        zi   = z
        for i in 1 .. n-2:
            c0 = c0 + zi * (c[i] + zn1 * c[n-1-i])
            zi = zi * z
        c[0] = c0 / (1.0 - zn1 * zn1)

        for i in 1 .. n-1:  c[i] = c[i] + z * c[i-1]          # causal

        c[n-1] = ((z * c[n-2] + c[n-1]) * z) / (z * z - 1.0)  # anticausal init
        for i in n-2 .. 0:  c[i] = z * (c[i+1] - c[i])        # anticausal

    The causal-initialisation sum runs over the whole line (``zi``
    underflows to zero after about 570 iterations; later terms add +-0).
    ``pow`` is the C library ``pow`` (Python ``math.pow``); for n > ~40
    ``zn1`` is far below the float64 resolution of the result.
    """
    arr = np.array(image64, dtype=np.float64, order="C", copy=True)
    if arr.ndim != 2:
        raise ValueError("image64 must be a 2-D array")
    _bspline3_filter_lines(arr)
    rows = np.ascontiguousarray(arr.T)
    _bspline3_filter_lines(rows)
    return np.ascontiguousarray(rows.T)


def _mirror_coordinate(c: np.ndarray, n: int) -> np.ndarray:
    """SciPy ``map_coordinate`` for ``NI_EXTEND_MIRROR`` (float64)."""
    if n <= 1:
        return np.zeros_like(c)
    sz2 = float(2 * n - 2)
    out = c.copy()
    neg = c < 0.0
    if neg.any():
        v = c[neg]
        v = sz2 * np.trunc(-v / sz2) + v
        out[neg] = np.where(v <= float(1 - n), v + sz2, -v)
    pos = c > float(n - 1)
    if pos.any():
        v = c[pos]
        v = v - sz2 * np.trunc(v / sz2)
        out[pos] = np.where(v >= float(n), sz2 - v, v)
    return out


def _mirror_index(idx: np.ndarray, n: int) -> np.ndarray:
    """SciPy's integer mirror of a tap index (period ``2n - 2``)."""
    if n <= 1:
        return np.zeros_like(idx)
    s2 = 2 * n - 2
    out = idx.copy()
    neg = idx < 0
    if neg.any():
        v = idx[neg]
        v = s2 * ((-v) // s2) + v
        out[neg] = np.where(v <= 1 - n, v + s2, -v)
    pos = idx >= n
    if pos.any():
        v = idx[pos]
        v = v - s2 * (v // s2)
        out[pos] = np.where(v >= n, s2 - v, v)
    return out


def _bspline3_axis(c: np.ndarray, n: int) -> tuple[list, list]:
    """Mirror-mapped tap indices and cubic B-spline weights along one axis."""
    cc = _mirror_coordinate(c, n)
    fl = np.floor(cc)
    start = fl.astype(np.int64) - 1
    t = cc - fl
    u = 1.0 - t
    w1 = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0
    w2 = (u * u * (u - 2.0) * 3.0 + 4.0) / 6.0
    w0 = u * u * u / 6.0
    w3 = 1.0 - w0
    w3 = w3 - w1
    w3 = w3 - w2
    idx = [_mirror_index(start + k, n) for k in range(4)]
    return idx, [w0, w1, w2, w3]


def bspline3_sample(coeffs: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate a cubic B-spline, as ``scipy.ndimage.map_coordinates``.

    Equivalent to ``map_coordinates(coeffs, (y, x), order=3, mode="mirror",
    prefilter=False)``. ``coeffs`` float64 ``(H, W)`` (from
    :func:`bspline3_prefilter`); ``x`` (column) and ``y`` (row) of equal
    size, converted to float64 and flattened. Returns float64 ``(P,)``.

    Exact arithmetic per point, separately for each axis
    (``c = x, n = W`` and ``c = y, n = H``), all float64:

    1. Mirror the coordinate into ``[0, n-1]`` -- except that values in
       ``(n-1, n)`` are kept and handled by the tap mirror (SciPy
       ``map_coordinate``). With ``sz2 = 2n - 2`` (n == 1: ``c = 0``)::

           if c < 0:      c = sz2 * trunc(-c / sz2) + c
                          c = (c + sz2) if c <= 1 - n else -c
           elif c > n-1:  c = c - sz2 * trunc(c / sz2)
                          if c >= n: c = sz2 - c

    2. ``start = (int)floor(c) - 1``; ``t = c - floor(c)``; ``u = 1 - t``::

           w1 = (((t*t)*(t - 2))*3 + 4) / 6
           w2 = (((u*u)*(u - 2))*3 + 4) / 6
           w0 = ((u*u)*u) / 6
           w3 = ((1 - w0) - w1) - w2

    3. Tap indices ``k_j = start + j`` (j = 0..3), each mirrored with the
       integer rule (``s2 = 2n - 2``; n == 1: 0)::

           if k < 0:   k = s2 * ((-k) / s2) + k;  k = (k + s2) if k <= 1 - n else -k
           elif k >= n: k = k - s2 * (k / s2);    if k >= n: k = s2 - k

       (integer division truncates; ``-k`` is positive here).

    4. Accumulate in row-major tap order (y outer, x inner)::

           acc = 0.0
           for jy in 0..3: for jx in 0..3:
               acc = acc + (coeffs[ky[jy], kx[jx]] * wy[jy]) * wx[jx]

    Non-finite coordinates are not supported (IC-GN rejects them before
    sampling).
    """
    cf = np.asarray(coeffs, dtype=np.float64)
    if cf.ndim != 2:
        raise ValueError("coeffs must be a 2-D array")
    h, w = cf.shape
    xd = np.asarray(x, dtype=np.float64).reshape(-1)
    yd = np.asarray(y, dtype=np.float64).reshape(-1)
    if xd.shape != yd.shape:
        raise ValueError("x and y must have the same number of elements")
    out = np.empty(xd.shape, dtype=np.float64)
    for start in range(0, xd.size, _CHUNK):
        stop = min(start + _CHUNK, xd.size)
        kx, wx = _bspline3_axis(xd[start:stop], w)
        ky, wy = _bspline3_axis(yd[start:stop], h)
        acc = np.zeros(stop - start, dtype=np.float64)
        for jy in range(4):
            for jx in range(4):
                acc = acc + (cf[ky[jy], kx[jx]] * wy[jy]) * wx[jx]
        out[start:stop] = acc
    return out


# ---------------------------------------------------------------------------
# SciPy quintic B-spline emulation
# ---------------------------------------------------------------------------

#: Poles of the quintic B-spline prefilter as SciPy stores them
#: (``ni_splines.c``, order 5), in SciPy's order:
#: ``-0x1.b8e8be69086f0p-2`` (= -0.4305753470999738) and
#: ``-0x1.610b778d2f346p-5`` (= -0.04309628820326465).  The filter is applied
#: for the first pole and then, on that result, for the second.
BSPLINE5_POLES = (
    -0.430575347099973791851434783493520110,
    -0.043096288203264653822712376822550182,
)


def integer_power(z: float, k: int) -> float:
    """``z**k`` for an integer ``k >= 0`` by square-and-multiply in float64.

    The least significant bit of ``k`` is used first::

        r = z if (k & 1) else 1.0;  d = z;  k >>= 1
        while k > 0:  d = d * d;  if k & 1: r = r * d;  k >>= 1

    This is the value SciPy 1.17.0 (Windows wheel) uses for ``pow(z, n - 1)``
    in the prefilter; it differs from ``math.pow`` in the last bit for most k.
    """
    k = int(k)
    if k < 0:
        raise ValueError("k must be non-negative")
    r = float(z) if (k & 1) else 1.0
    d = float(z)
    k >>= 1
    while k > 0:
        d = d * d
        if k & 1:
            r = r * d
        k >>= 1
    return r


def _bspline_filter_one_pole(c: np.ndarray, z: float) -> None:
    """One causal/anticausal pass for the pole ``z`` (no gain), in place.

    The steps of ``_bspline3_filter_lines`` after the gain (SciPy
    ``ni_splines.c``, mirror boundary), with ``pow(z, n - 1)`` taken from
    :func:`integer_power`; ``c`` is float64 ``(n, m)`` with ``n >= 2`` and
    all m lines are filtered along axis 0.
    """
    n = c.shape[0]
    z_n_1 = integer_power(z, n - 1)
    c0 = c[0] + z_n_1 * c[n - 1]
    z_i = z
    for i in range(1, n - 1):
        c0 += z_i * (c[i] + z_n_1 * c[n - 1 - i])
        z_i *= z
    c[0] = c0 / (1.0 - z_n_1 * z_n_1)
    for i in range(1, n):
        c[i] += z * c[i - 1]
    c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0)
    for i in range(n - 2, -1, -1):
        c[i] = z * (c[i + 1] - c[i])


def _bspline5_filter_lines(c: np.ndarray) -> None:
    """Filter every column of ``c`` (float64, shape (n, m)) in place, order 5."""
    n = c.shape[0]
    if n <= 1:
        return
    gain = 1.0
    for z in BSPLINE5_POLES:
        gain *= (1.0 - z) * (1.0 - 1.0 / z)
    c *= gain
    for z in BSPLINE5_POLES:
        _bspline_filter_one_pole(c, z)


def bspline5_prefilter(image64: np.ndarray) -> np.ndarray:
    """Quintic B-spline coefficients, as ``scipy.ndimage.spline_filter``.

    Equivalent to ``spline_filter(image64, order=5, mode="mirror")`` with
    float64 output.  Columns (axis 0) first, then rows (axis 1) of that
    result.  A line with ``n == 1`` is left unchanged.  For one line::

        z0, z1 = BSPLINE5_POLES
        gain = ((1.0 - z0) * (1.0 - 1.0 / z0)) * ((1.0 - z1) * (1.0 - 1.0 / z1))
        c[i] = c[i] * gain                               # for all i
        for z in (z0, z1):                               # in this order
            zn1 = integer_power(z, n - 1)                # not math.pow
            c0  = c[0] + zn1 * c[n-1]
            zi  = z
            for i in 1 .. n-2:
                c0 = c0 + zi * (c[i] + zn1 * c[n-1-i])
                zi = zi * z
            c[0] = c0 / (1.0 - zn1 * zn1)
            for i in 1 .. n-1:  c[i] = c[i] + z * c[i-1]
            c[n-1] = ((z * c[n-2] + c[n-1]) * z) / (z * z - 1.0)
            for i in n-2 .. 0:  c[i] = z * (c[i+1] - c[i])
    """
    arr = np.array(image64, dtype=np.float64, order="C", copy=True)
    if arr.ndim != 2:
        raise ValueError("image64 must be a 2-D array")
    _bspline5_filter_lines(arr)
    rows = np.ascontiguousarray(arr.T)
    _bspline5_filter_lines(rows)
    return np.ascontiguousarray(rows.T)


def _bspline5_axis(c: np.ndarray, n: int) -> tuple[list, list]:
    """Mirror-mapped tap indices and quintic B-spline weights along one axis."""
    cc = _mirror_coordinate(c, n)
    fl = np.floor(cc)
    start = fl.astype(np.int64) - 2
    x = cc - fl
    z = 1.0 - x
    t = x * x
    w2 = t * (t * (0.25 - x / 12.0) - 0.5) + 0.55
    t = z * z
    w3 = t * (t * (0.25 - z / 12.0) - 0.5) + 0.55
    t = x + 1.0
    w1 = t * (t * (t * (t * (t / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425
    t = z + 1.0
    w4 = t * (t * (t * (t * (t / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425
    t = z * z
    w0 = z * t * t / 120.0
    w5 = 1.0 - w0
    w5 = w5 - w1
    w5 = w5 - w2
    w5 = w5 - w3
    w5 = w5 - w4
    idx = [_mirror_index(start + k, n) for k in range(6)]
    return idx, [w0, w1, w2, w3, w4, w5]


def bspline5_sample(coeffs: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate a quintic B-spline, as ``scipy.ndimage.map_coordinates``.

    Equivalent to ``map_coordinates(coeffs, (y, x), order=5, mode="mirror",
    prefilter=False)``.  Per axis (``c = x, n = W`` and ``c = y, n = H``),
    all float64: the coordinate mirror of :func:`bspline3_sample` step 1,
    then ``start = (int)floor(c) - 2``; ``t = c - floor(c)``; ``u = 1 - t``::

        q  = t*t;      w2 = q*(q*(0.25 - t/12) - 0.5) + 0.55
        q  = u*u;      w3 = q*(q*(0.25 - u/12) - 0.5) + 0.55
        q  = t + 1;    w1 = q*(q*(q*(q*(q/24 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425
        q  = u + 1;    w4 = q*(q*(q*(q*(q/24 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425
        q  = u*u;      w0 = ((u*q)*q) / 120
        w5 = ((((1 - w0) - w1) - w2) - w3) - w4

    Tap indices ``k_j = start + j`` (j = 0..5), each mirrored with the
    integer rule of :func:`bspline3_sample` step 3.  Accumulation in
    row-major tap order from 0.0: ``acc = acc + (coeffs[ky[jy], kx[jx]] *
    wy[jy]) * wx[jx]`` for jy in 0..5, jx in 0..5.
    """
    cf = np.asarray(coeffs, dtype=np.float64)
    if cf.ndim != 2:
        raise ValueError("coeffs must be a 2-D array")
    h, w = cf.shape
    xd = np.asarray(x, dtype=np.float64).reshape(-1)
    yd = np.asarray(y, dtype=np.float64).reshape(-1)
    if xd.shape != yd.shape:
        raise ValueError("x and y must have the same number of elements")
    out = np.empty(xd.shape, dtype=np.float64)
    for start in range(0, xd.size, _CHUNK):
        stop = min(start + _CHUNK, xd.size)
        kx, wx = _bspline5_axis(xd[start:stop], w)
        ky, wy = _bspline5_axis(yd[start:stop], h)
        acc = np.zeros(stop - start, dtype=np.float64)
        for jy in range(6):
            for jx in range(6):
                acc = acc + (cf[ky[jy], kx[jx]] * wy[jy]) * wx[jx]
        out[start:stop] = acc
    return out
