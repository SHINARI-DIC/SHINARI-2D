"""Optional post-processing of digital image correlation (DIC) displacement fields.

The pipeline detects locally inconsistent displacements and replaces selected
values with a local polynomial estimate. It can reduce isolated errors, but can
also alter genuine local deformation; the settings and their effect on the
measurement should be assessed for the data being analysed.

Stage 1: neighborhood-median outlier check
----------------------------------------
For each displacement component, use a 3x3 median including the centre cell::

    residual = component - median_3x3(component)
    scale = median_3x3(abs(residual))
    normalized_residual = abs(residual) / (scale + epsilon)

A point is flagged when either normalized residual exceeds the threshold, or
either component is non-finite. The defaults are a dimensionless threshold of
2.0 and epsilon = 0.1 px. Detection depends on the local field and threshold.

The window is mirrored at the grid edge, which counts the edge row twice: six
of the nine values at a top-row point come from that row, so a run of bad
points along the edge outvotes the row beneath it and looks normal. Each edge
point is therefore also compared with the straight line through the next two
rows (or columns) inward::

    expected = 2 * row1 - row2
    departure = min(abs(component - expected), abs(row0 - expected))
    allowance = abs(row1 - row2) + abs(row2 - row3) + scale at row1 + epsilon

where ``rowN`` is the running three-point median of the Nth row inward and
``row0`` that of the edge itself. Requiring both keeps this test to runs: a lone
point is the window's job and vanishes from ``row0``, while a run of two or
more survives it, and a good point between two bad ones fails on its own value.
The point is flagged when ``departure / allowance`` exceeds twice the
threshold. The line follows a uniform gradient
exactly, the differences absorb curvature of the size of the local gradient,
and the factor two covers the noise of the line, about twice that of a plain
residual. Points inside the grid are not affected.

This check is inspired by Westerweel and Scarano [1]. Their normalized median
test excludes the centre cell and computes neighboring residuals relative to
the tested cell's neighborhood median. Here the centre is included, and each
neighbor's residual uses its own neighborhood median. The API name
``detect_outliers_nmt`` refers to this variant, not the published test itself.

Stage 2: image reclassification followed by polynomial replacement
------------------------------------
Eligible CPU IC-GN results carry the best image-only alternative for each
initially flagged point. Originals compete on their re-evaluated image score.
Apply all selected alternatives together, recheck the entire displacement
field, then use the new classification for polynomial targets and supports.
Only finite points that pass this second check support the polynomial fit.
Legacy evidence remains readable but does not drive the new image policy.

Fit a polynomial to valid, unflagged values within a window of radius W grid
cells, then evaluate it at the target cell. The nominal window is
``(2W+1) x (2W+1)`` and is clipped at field edges. The polynomial basis is::

    z(x, y) = Σ_{i+j ≤ N} c_(i,j) · x^j · y^i

Degree N ranges from 0 (constant) to 3 (cubic); the default is 2 (quadratic).
The degree is reduced if the available points cannot support the requested
fit. A median is used if the matrix computation fails; with no usable values,
the input value is retained. ``outliers_only`` replaces flagged points, whereas
``all_points`` also smooths unflagged points using the same fitting rule.

References and background
-------------------------
[1] Westerweel, J., and Scarano, F. (2005). Universal outlier detection for PIV
    data. Experiments in Fluids, 39(6), 1096-1100.
    https://doi.org/10.1007/s00348-005-0016-6
[2] Sutton, M. A., Orteu, J. J., and Schreier, H. W. (2009). Image Correlation
    for Shape, Motion and Deformation Measurements. Springer.
[3] Pan, B. (2018). Digital image correlation for surface deformation
    measurement: historical developments, recent advances and future goals.
    Measurement Science and Technology, 29(8), 082001.
    https://doi.org/10.1088/1361-6501/aac55b
[4] Schrijer, F. F. J., and Scarano, F. (2008). Effect of predictor-corrector filtering
    on the stability and spatial resolution of iterative PIV interrogation.
    Experiments in Fluids, 45(5), 927-941.
    https://doi.org/10.1007/s00348-008-0511-7
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import Lock
from typing import Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.i18n import tr


# Identifies derived correction output, independently of saved image-candidate
# evidence. Change this when correction semantics invalidate derived caches.
CORRECTION_OUTPUT_POLICY_ID = "restore-unresolved-input-v1"


# ============================================================
# Parameters
# ============================================================

# Constants for the applicable-scope mode
MODE_OUTLIERS_ONLY = "outliers_only"
MODE_ALL_POINTS = "all_points"

# Valid range for the polynomial degree
DEGREE_MIN = 0
DEGREE_MAX = 3

# Valid range for the window radius (cell units) — radius=0 would only see itself, so invalid
WINDOW_MIN = 1
WINDOW_MAX = 8


@dataclass
class CorrectionParameters:
    """Settings for optional displacement outlier detection and replacement."""

    # ON/OFF
    enabled: bool = False
    # SHINARI neighborhood-median threshold (looser: 3.0, stricter: 1.5)
    outlier_threshold: float = 2.0
    # Local-residual-scale stabilization constant [px]
    epsilon_px: float = 0.1
    # Local polynomial fit window "radius" (cell units). Actual window size = (2W+1)x(2W+1)
    polyfit_window: int = 2
    # Polynomial degree (0=average, 1=plane, 2=quadratic, 3=cubic)
    polyfit_degree: int = 2
    # Applicable scope: "outliers_only" or "all_points"
    mode: str = MODE_OUTLIERS_ONLY

    def __post_init__(self) -> None:
        for name in ("outlier_threshold", "epsilon_px"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(tr("補正の閾値と安定化定数は、有限の正の値にしてください。"))
        if self.polyfit_degree < DEGREE_MIN or self.polyfit_degree > DEGREE_MAX:
            raise ValueError(
                tr('polyfit_degree は {DEGREE_MIN}..{DEGREE_MAX} の範囲で指定してください (現値: {polyfit_degree})').format(DEGREE_MIN=DEGREE_MIN, DEGREE_MAX=DEGREE_MAX, polyfit_degree=self.polyfit_degree)
            )
        if self.polyfit_window < WINDOW_MIN or self.polyfit_window > WINDOW_MAX:
            raise ValueError(
                tr('polyfit_window は {WINDOW_MIN}..{WINDOW_MAX} の範囲で指定してください (現値: {polyfit_window})').format(WINDOW_MIN=WINDOW_MIN, WINDOW_MAX=WINDOW_MAX, polyfit_window=self.polyfit_window)
            )
        if self.mode not in (MODE_OUTLIERS_ONLY, MODE_ALL_POINTS):
            raise ValueError(
                tr("mode は '{MODE_OUTLIERS_ONLY}' / '{MODE_ALL_POINTS}' のいずれか (現値: {mode})").format(MODE_OUTLIERS_ONLY=MODE_OUTLIERS_ONLY, MODE_ALL_POINTS=MODE_ALL_POINTS, mode=self.mode)
            )


# ============================================================
# Stage 1: neighborhood-median outlier check
# ============================================================

# Compare-exchange pairs (i, j) of the nine values of a 3x3 window: i receives
# the smaller value, j the larger, and position 4 ends with the median.  This is
# the 19-step median network of N. Devillard's opt_med9 (also OpenCV's 3x3
# median blur).  ``keep`` names the outputs that later steps still read; the
# discarded min/max of the last steps are not computed.
_MEDIAN9_NETWORK = (
    (1, 2, "both"), (4, 5, "both"), (7, 8, "both"),
    (0, 1, "both"), (3, 4, "both"), (6, 7, "both"),
    (1, 2, "both"), (4, 5, "both"), (7, 8, "both"),
    (0, 3, "max"), (5, 8, "min"), (4, 7, "both"),
    (3, 6, "max"), (1, 4, "max"), (2, 5, "min"),
    (4, 7, "min"), (4, 2, "both"), (6, 4, "max"), (4, 2, "min"),
)


def _median9_network(values):
    """Median of nine equally shaped NaN-free arrays, elementwise.

    min/max return one of their operands, so the result is the exact fifth
    order statistic. Only the sign of a zero can depend on which of two equal
    operands is returned; ``_median_3x3`` leaves such windows to np.median.
    """
    v = list(values)
    for i, j, keep in _MEDIAN9_NETWORK:
        low = np.minimum(v[i], v[j]) if keep != "max" else None
        if keep != "min":
            v[j] = np.maximum(v[i], v[j])
        if low is not None:
            v[i] = low
    return v[4]


def _window_any(mask_padded, rows, cols):
    """True where a 3x3 window of an already padded boolean mask has a True."""
    out = mask_padded[0:rows, 0:cols].copy()
    for r in range(3):
        for c in range(3):
            if r or c:
                out |= mask_padded[r:r + rows, c:c + cols]
    return out


def _median_3x3(arr: np.ndarray) -> np.ndarray:
    """Return a 3x3 median with symmetric padding, ignoring NaN values.

    Windows containing only NaNs return NaN; their RuntimeWarning is suppressed.

    Interior windows without NaN use a median network. Windows containing NaN,
    the outermost rows and columns, and windows whose median is a zero that a
    negative zero could tie with keep the original np.median/np.nanmedian
    calls on the same nine values, so every output bit matches that method.
    """
    a = arr.astype(np.float64)
    # Symmetric padding repeats the edge value: b a | a b c d | d c.
    padded = np.pad(a, 1, mode="symmetric")
    # Sliding window view: shape (rows, cols, 3, 3).
    # No memory copy occurs (stride trick).
    windows = sliding_window_view(padded, (3, 3))
    rows, cols = a.shape
    if rows < 3 or cols < 3 or a.size < 9:
        # Every window touches the border: the original path only.
        windows_flat = windows.reshape(rows, cols, 9)
        if not np.isnan(a).any():
            return np.median(windows_flat, axis=-1)
        return _median_3x3_rows(windows_flat.reshape(-1, 9)).reshape(a.shape)
    medians = _median9_network(
        padded[r:r + rows, c:c + cols] for r in range(3) for c in range(3))
    original = np.zeros((rows, cols), dtype=bool)
    original[0, :] = original[-1, :] = True
    original[:, 0] = original[:, -1] = True
    nan_padded = np.isnan(padded)
    nan_windows = _window_any(nan_padded, rows, cols) if nan_padded.any() else None
    negative_zero = (padded == 0.0) & np.signbit(padded)
    if negative_zero.any():
        original |= (medians == 0.0) & _window_any(negative_zero, rows, cols)
    if nan_windows is not None:
        original |= nan_windows
    picks = np.flatnonzero(original)
    if picks.size:
        r_idx, c_idx = np.divmod(picks, cols)
        # Rows in ascending window order with the same nine values in the same
        # order as the original (rows*cols, 9) copy.
        selected = windows[r_idx, c_idx].reshape(-1, 9)
        out = medians.reshape(-1)
        out[picks] = _median_3x3_rows(selected)
    return medians


def _median_3x3_rows(flat_rows: np.ndarray) -> np.ndarray:
    """The original median of (n, 9) window rows: np.median, np.nanmedian with NaN."""
    nan_rows = np.isnan(flat_rows).any(axis=1)
    medians = np.empty(flat_rows.shape[0], dtype=np.float64)
    medians[~nan_rows] = np.median(flat_rows[~nan_rows], axis=-1)
    if nan_rows.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            medians[nan_rows] = np.nanmedian(flat_rows[nan_rows], axis=-1)
    return medians


# The line through two rows doubles the first, which raises the noise of the
# departure to about twice that of a plain residual (see the module notes).
_EDGE_LINE_NOISE_GAIN = 2.0


def _median_of_three_along(line: np.ndarray) -> np.ndarray:
    """Running three-point median of a 1-D array, repeating its end values.

    NaN in a window gives NaN, which the caller's comparison leaves unflagged.
    """
    padded = np.pad(line, 1, mode="edge")
    a, b, c = padded[:-2], padded[1:-1], padded[2:]
    return (a + b + c - np.minimum(np.minimum(a, b), c)
            - np.maximum(np.maximum(a, b), c))


def _edge_departures(
    field: np.ndarray,
    scale: np.ndarray,
    threshold: float,
    epsilon: float,
) -> np.ndarray:
    """Flag grid-edge values that leave the line through the next two rows.

    See the module notes. A side with fewer than three rows or columns has no
    such line and contributes nothing; with exactly three, the curvature term
    of the allowance has no third row to read.
    """
    flags = np.zeros(field.shape, dtype=bool)
    for grid, spread, marks in ((field, scale, flags),
                                (field.T, scale.T, flags.T)):
        depth = grid.shape[0]
        if depth < 3:
            continue
        for edge, inward in ((0, 1), (-1, -1)):
            row1 = _median_of_three_along(grid[edge + inward])
            row2 = _median_of_three_along(grid[edge + 2 * inward])
            allowance = np.abs(row1 - row2) + spread[edge + inward] + epsilon
            if depth > 3:
                allowance = allowance + np.abs(
                    row2 - _median_of_three_along(grid[edge + 3 * inward]))
            expected = 2.0 * row1 - row2
            with np.errstate(invalid="ignore"):
                departure = np.minimum(
                    np.abs(grid[edge] - expected),
                    np.abs(_median_of_three_along(grid[edge]) - expected))
                marks[edge] |= departure > _EDGE_LINE_NOISE_GAIN * threshold * allowance
    return flags


def detect_outliers_nmt(
    u: np.ndarray,
    v: np.ndarray,
    threshold: float = 2.0,
    epsilon: float = 0.1,
) -> np.ndarray:
    """Outlier detection via a normalized-median variant (see module notes).

    Parameters
    ----------
    u, v : (rows, cols) arrays
        Horizontal and vertical displacement components, in pixels.
    threshold : float
        Dimensionless cutoff on the normalized residual; the default is 2.0.
        A larger value flags fewer points.
    epsilon : float
        Local-residual-scale regularization constant [px]. Prevents division by zero
        in flat regions where that scale is near zero.

    Returns
    -------
    outlier_mask : (rows, cols) bool
        True if either component exceeds the criterion or is non-finite.
    """
    if u.shape != v.shape:
        raise ValueError(tr("u と v は同じ形状である必要があります。"))

    u64 = u.astype(np.float64)
    v64 = v.astype(np.float64)

    u_med = _median_3x3(u64)
    u_resid = u64 - u_med
    u_mad = _median_3x3(np.abs(u_resid))
    u_norm = np.abs(u_resid) / (u_mad + epsilon)

    v_med = _median_3x3(v64)
    v_resid = v64 - v_med
    v_mad = _median_3x3(np.abs(v_resid))
    v_norm = np.abs(v_resid) / (v_mad + epsilon)

    # Flag non-finite input values as well as large normalized residuals.
    nan_mask = ~np.isfinite(u64) | ~np.isfinite(v64)
    return ((u_norm > threshold) | (v_norm > threshold) | nan_mask
            | _edge_departures(u64, u_mad, threshold, epsilon)
            | _edge_departures(v64, v_mad, threshold, epsilon))


# ============================================================
# Stage 2: local polynomial fitting
# ============================================================

def _num_poly_terms(degree: int) -> int:
    """Number of coefficients of a degree-N bivariate polynomial = (N+1)(N+2)/2."""
    return (degree + 1) * (degree + 2) // 2


def _build_design_matrix(
    x: np.ndarray, y: np.ndarray, degree: int
) -> np.ndarray:
    """Build the Vandermonde matrix for a bivariate polynomial.

    Order: row-major in order of i+j <= N. For example, N=2 gives
    [1, x, x^2, y, xy, y^2].
    The first column is always the constant term (1), so evaluating at the origin
    (0, 0) directly yields coefficient 0 as the value.
    """
    cols = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            cols.append((x ** j) * (y ** i))
    return np.column_stack(cols)


# Cache of "value at the window centre" weight kernels, keyed by
# (window, degree).  For a fully valid (2W+1)x(2W+1) window the least-squares
# problem is identical at every cell, so the fitted value at the centre is a
# fixed linear combination of the window values: row 0 of pinv(A).  That turns
# the per-point lstsq into one dot product per cell (see the fast path in
# fit_local_polynomial).
_FULL_WINDOW_WEIGHTS: dict = {}

# Fit geometry depends on support locations, not displacement values. Reuse
# successful geometry before building/ranking the matrix, across u/v and
# frames. Bound both entries and retained numerical data/key bytes; the small
# per-entry allowance also accounts for Python containers. The lock protects
# LRU mutations when independent correction callers share a process.
_POLYNOMIAL_GEOMETRY_MAX_ENTRIES = 4096
_POLYNOMIAL_GEOMETRY_MAX_BYTES = 4 * 1024 * 1024
_POLYNOMIAL_GEOMETRY_CACHE: OrderedDict = OrderedDict()
_POLYNOMIAL_GEOMETRY_BYTES = 0
_POLYNOMIAL_GEOMETRY_LOCK = Lock()


def _cached_polynomial_geometry(key):
    with _POLYNOMIAL_GEOMETRY_LOCK:
        cached = _POLYNOMIAL_GEOMETRY_CACHE.get(key)
        if cached is None:
            return None
        _POLYNOMIAL_GEOMETRY_CACHE.move_to_end(key)
        return cached[0]


def _remember_polynomial_geometry(key, ys, xs, weights):
    global _POLYNOMIAL_GEOMETRY_BYTES
    # Copy the pinv row: retaining its view would retain the complete matrix.
    geometry = (ys.copy(), xs.copy(), weights.copy())
    for array in geometry:
        array.setflags(write=False)
    size = sum(array.nbytes for array in geometry) + len(key[-1]) + 512
    if size > _POLYNOMIAL_GEOMETRY_MAX_BYTES:
        return
    with _POLYNOMIAL_GEOMETRY_LOCK:
        previous = _POLYNOMIAL_GEOMETRY_CACHE.pop(key, None)
        if previous is not None:
            _POLYNOMIAL_GEOMETRY_BYTES -= previous[1]
        _POLYNOMIAL_GEOMETRY_CACHE[key] = (geometry, size)
        _POLYNOMIAL_GEOMETRY_BYTES += size
        while (_POLYNOMIAL_GEOMETRY_BYTES > _POLYNOMIAL_GEOMETRY_MAX_BYTES
               or len(_POLYNOMIAL_GEOMETRY_CACHE) > _POLYNOMIAL_GEOMETRY_MAX_ENTRIES):
            _old_key, (_old_geometry, old_size) = _POLYNOMIAL_GEOMETRY_CACHE.popitem(last=False)
            _POLYNOMIAL_GEOMETRY_BYTES -= old_size


def _full_window_weights(window: int, degree: int) -> np.ndarray:
    key = (int(window), int(degree))
    cached = _FULL_WINDOW_WEIGHTS.get(key)
    if cached is not None:
        return cached
    k = 2 * window + 1
    coords = np.arange(-window, window + 1, dtype=np.float64)
    xs, ys = np.meshgrid(coords, coords)
    # Same effective-degree cap as the loop path: a (2W+1)-point axis resolves
    # at most degree 2W.
    eff_degree = max(0, min(degree, 2 * window))
    a = _build_design_matrix(xs.ravel(), ys.ravel(), eff_degree)
    weights = np.linalg.pinv(a)[0].reshape(k, k)
    _FULL_WINDOW_WEIGHTS[key] = weights
    return weights


_POLYNOMIAL_PREFILL_BLOCK = 128


def _prefill_polynomial_geometry(rows_fix, cols_fix, valid_mask, window, degree):
    """Prepare missing geometry using bounded batches of unchanged matrices.

    NumPy applies the same rank tolerance and pseudo-inverse calculation to
    each stacked matrix. A failed batch leaves its geometry uncached, so the
    scalar fit below retains its degree reduction and median fallback.
    """
    rows, cols = valid_mask.shape
    unseen = {}
    for r, c in zip(rows_fix, cols_fix):
        rs_lo, rs_hi = max(0, r - window), min(rows, r + window + 1)
        cs_lo, cs_hi = max(0, c - window), min(cols, c + window + 1)
        local_valid = valid_mask[rs_lo:rs_hi, cs_lo:cs_hi]
        key = (local_valid.shape, r - rs_lo, c - cs_lo, degree, local_valid.tobytes())
        if key in unseen or _cached_polynomial_geometry(key) is not None:
            continue
        ys, xs = np.where(local_valid)
        if ys.size == 0:
            continue
        effective = max(0, min(degree, int(np.unique(ys).size) - 1,
                               int(np.unique(xs).size) - 1))
        while effective >= 0 and ys.size < _num_poly_terms(effective):
            effective -= 1
        if effective >= 0:
            unseen[key] = (key, ys, xs, (xs + cs_lo) - c, (ys + rs_lo) - r, effective)
    pending = list(unseen.values())
    while pending:
        groups = {}
        for record in pending:
            groups.setdefault((record[1].size, record[-1]), []).append(record)
        pending = []
        for (_n_support, effective), records in groups.items():
            # The supported integer coordinates and polynomial terms are
            # exactly representable. Keep _build_design_matrix's column order.
            xs = np.stack([record[3] for record in records]).astype(np.float64)
            ys = np.stack([record[4] for record in records]).astype(np.float64)
            matrix = np.stack([(xs ** j) * (ys ** i)
                               for i in range(effective + 1)
                               for j in range(effective + 1 - i)], axis=-1)
            try:
                ranks = np.linalg.matrix_rank(matrix)
            except np.linalg.LinAlgError:
                continue
            full = ranks == _num_poly_terms(effective)
            for record, is_full in zip(records, full):
                if not is_full and effective > 0:
                    pending.append(record[:-1] + (effective - 1,))
            if not np.any(full):
                continue
            accepted = [record for record, is_full in zip(records, full) if is_full]
            try:
                weights = np.linalg.pinv(matrix[full])[:, 0, :]
            except np.linalg.LinAlgError:
                continue
            for record, row in zip(accepted, weights):
                _remember_polynomial_geometry(record[0], record[1], record[2], row)


def fit_local_polynomial(
    field: np.ndarray,
    points_to_fix: np.ndarray,
    window: int = 2,
    degree: int = 2,
    valid_mask: np.ndarray | None = None,
    *,
    return_success: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Replace the value at each cell where ``points_to_fix == True`` via a local polynomial fit.

    Parameters
    ----------
    field : (rows, cols) array
        Target scalar field (u or v).
    points_to_fix : (rows, cols) bool
        Cells where True are replaced.
    window : int
        Fit window radius (cell units). Actual window = ``(2W+1)×(2W+1)``.
    degree : int
        Polynomial degree (0..3).
    valid_mask : (rows, cols) bool or None
        Points to **include** in the fit; non-finite cells are always excluded.
        If None, ``~points_to_fix & finite`` is used.
    return_success : bool
        Also return a mask of cells actually estimated from usable support.
        An estimate equal to the input still succeeds; retaining the input
        because no usable support exists does not.

    Returns
    -------
    out : (rows, cols)
        A new float64 array with the selected values fitted where usable data
        are available. Insufficient local geometry reduces the degree; a failed
        matrix computation falls back to the local median. With no usable values,
        the input value is retained.
    success : (rows, cols) bool, optional
        Returned only when ``return_success`` is True. False for cells not
        targeted, cells without usable support, or a non-finite estimate.
    """
    rows, cols = field.shape
    if valid_mask is None:
        valid_mask = ~points_to_fix & np.isfinite(field)
    else:
        # Non-finite cells never enter the fit, even if the caller marks them valid.
        valid_mask = valid_mask & np.isfinite(field)

    out = field.astype(np.float64).copy()
    success = np.zeros_like(points_to_fix, dtype=bool)

    # Fully valid interior windows share a design matrix, so their fitted
    # centre values use cached weights. Other windows are handled individually.
    remaining_to_fix = points_to_fix
    usable = valid_mask & np.isfinite(field)
    k = 2 * window + 1
    if rows >= k and cols >= k and points_to_fix.any():
        window_ok_counts = sliding_window_view(
            usable.astype(np.float64), (k, k)).sum(axis=(2, 3))
        fully_valid = np.zeros_like(points_to_fix)
        fully_valid[window:rows - window, window:cols - window] = (
            window_ok_counts == float(k * k))
        fast = points_to_fix & fully_valid
        if fast.any():
            weights = _full_window_weights(window, degree)
            fitted = np.tensordot(
                sliding_window_view(field.astype(np.float64), (k, k)),
                weights, axes=([2, 3], [0, 1]))
            inner = fast[window:rows - window, window:cols - window]
            out[fast] = fitted[inner]
            success[fast] = np.isfinite(out[fast])
            remaining_to_fix = points_to_fix & ~fast

    # Reuse the centre-evaluation weights for matching local validity patterns.
    pattern_weights: dict = {}

    rs_fix, cs_fix = np.where(remaining_to_fix)
    prefilled_block = -1
    for target_index, (r, c) in enumerate(zip(rs_fix, cs_fix)):
        rs_lo = max(0, r - window); rs_hi = min(rows, r + window + 1)
        cs_lo = max(0, c - window); cs_hi = min(cols, c + window + 1)
        local_field = field[rs_lo:rs_hi, cs_lo:cs_hi]
        local_valid = valid_mask[rs_lo:rs_hi, cs_lo:cs_hi]

        geometry_key = (local_valid.shape, r - rs_lo, c - cs_lo, degree,
                        local_valid.tobytes())
        geometry = _cached_polynomial_geometry(geometry_key)
        block_index = target_index // _POLYNOMIAL_PREFILL_BLOCK
        if geometry is None and prefilled_block != block_index:
            block_stop = min(len(rs_fix), (block_index + 1) * _POLYNOMIAL_PREFILL_BLOCK)
            _prefill_polynomial_geometry(rs_fix[target_index:block_stop],
                                        cs_fix[target_index:block_stop],
                                        valid_mask, window, degree)
            prefilled_block = block_index
            geometry = _cached_polynomial_geometry(geometry_key)
        if geometry is not None:
            ys_loc, xs_loc, w0 = geometry
            z = local_field[ys_loc, xs_loc].astype(np.float64)
            out[r, c] = float(w0 @ z)
            success[r, c] = np.isfinite(out[r, c])
            continue

        ys_loc, xs_loc = np.where(local_valid)
        # The fallback median uses only finite, valid neighbors.
        local_usable = usable[rs_lo:rs_hi, cs_lo:cs_hi]

        # Reduce the degree to fit the available spatial distribution. Distinct
        # rows and columns give an initial cap; the rank check below also handles
        # arrangements such as points lying on a single diagonal.
        if ys_loc.size > 0:
            eff_degree = max(
                0,
                min(degree,
                    int(np.unique(ys_loc).size) - 1,
                    int(np.unique(xs_loc).size) - 1),
            )
        else:
            eff_degree = 0
        n_usable = int(local_usable.sum())
        if n_usable == 0:
            continue

        # Local coordinates centered on (r, c) for numerical stability
        x_loc = (xs_loc + cs_lo) - c
        y_loc = (ys_loc + rs_lo) - r
        z = local_field[ys_loc, xs_loc].astype(np.float64)

        A = None
        cache_geometry = True
        while eff_degree >= 0:
            n_terms = _num_poly_terms(eff_degree)
            if ys_loc.size >= n_terms:
                candidate_A = _build_design_matrix(
                    x_loc.astype(np.float64),
                    y_loc.astype(np.float64),
                    eff_degree,
                )
                try:
                    if int(np.linalg.matrix_rank(candidate_A)) == n_terms:
                        A = candidate_A
                        break
                except np.linalg.LinAlgError:
                    # A transient solver failure must not make a reduced
                    # degree permanent for this geometry in later calls.
                    cache_geometry = False
            eff_degree -= 1
        if A is None:
            out[r, c] = float(np.median(local_field[local_usable]))
            success[r, c] = np.isfinite(out[r, c])
            continue

        # The design matrix depends only on the validity pattern, the window
        # clipping and the centre offset -- reuse its pseudo-inverse row.
        pattern_key = (local_valid.shape, r - rs_lo, c - cs_lo, eff_degree,
                       local_valid.tobytes())
        w0 = pattern_weights.get(pattern_key)
        if w0 is None:
            try:
                # Row 0 of the pseudo-inverse = the weights that produce the
                # value evaluated at the origin (0, 0) = the constant term.
                w0 = np.linalg.pinv(A)[0]
            except np.linalg.LinAlgError:
                w0 = None
            pattern_weights[pattern_key] = w0 if w0 is not None else False
        elif w0 is False:
            w0 = None
        if w0 is not None:
            # Failed matrix computations retain the existing per-call median
            # fallback; only successful geometry is shared with later calls.
            if cache_geometry:
                _remember_polynomial_geometry(geometry_key, ys_loc, xs_loc, w0)
            out[r, c] = float(w0 @ z)
        else:
            # If the pseudo-inverse could not be computed, use the local median.
            out[r, c] = float(np.median(local_field[local_usable]))
        success[r, c] = np.isfinite(out[r, c])

    return (out, success) if return_success else out


# ============================================================
# Pipeline: detect → fit
# ============================================================

def apply_correction(
    u: np.ndarray,
    v: np.ndarray,
    params: CorrectionParameters,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the correction pipeline.

    Returns
    -------
    u_corrected, v_corrected, outlier_mask
        Corrected displacement arrays and the mask detected before replacement.
        If correction is disabled, return input copies and an all-False mask.
    """
    if not params.enabled:
        return u.copy(), v.copy(), np.zeros_like(u, dtype=bool)

    outlier_mask = detect_outliers_nmt(
        u, v, threshold=params.outlier_threshold, epsilon=params.epsilon_px
    )

    if params.mode == MODE_OUTLIERS_ONLY:
        points_to_fix = outlier_mask
    else:  # MODE_ALL_POINTS
        points_to_fix = np.ones_like(u, dtype=bool)

    valid_mask = (~outlier_mask) & np.isfinite(u) & np.isfinite(v)

    u_new = fit_local_polynomial(
        u, points_to_fix, params.polyfit_window, params.polyfit_degree,
        valid_mask=valid_mask,
    )
    v_new = fit_local_polynomial(
        v, points_to_fix, params.polyfit_window, params.polyfit_degree,
        valid_mask=valid_mask,
    )
    return u_new, v_new, outlier_mask


# ============================================================
# DICResult wrapper
# ============================================================

def _apply_reclassified_image_candidates(result, params, *, measure="engineering"):
    """Return the image-updated field before full-grid reclassification.

    Consume only a validated schema-3 image selection covering all currently
    flagged points. This stage never substitutes a polynomial or spatial prior
    for an image score, and does not alter the input result.
    """
    from .correlation_rematch import validate_evidence, evidence_covers_outliers
    from .dic_engine import strain_tensor_from_gradients, inplane_jacobian_from_gradients

    evidence = getattr(result, "rematch_evidence", None)
    if (params.mode != MODE_OUTLIERS_ONLY or not params.enabled or not isinstance(evidence, dict)
            or evidence.get("schema") != 3 or not validate_evidence(evidence, result)):
        return None
    initial = detect_outliers_nmt(result.u, result.v, threshold=params.outlier_threshold,
                                 epsilon=params.epsilon_px)
    if not evidence_covers_outliers(evidence, initial):
        import logging
        logging.getLogger(__name__).info(
            "Image rematching skipped: saved attempts do not cover all current "
            "outliers; rerun DIC with the current correction settings to regenerate "
            "image candidates. Using polynomial correction for the entire field.")
        return None
    rows = np.flatnonzero(initial.ravel()[evidence["point_index"]])
    if len(rows) == 0:
        return None
    # Promotion preserves final image scores and avoids artificial margin tests
    # caused by a float32 cast. Affine/UV/score/position update is atomic.
    uv = np.asarray(result.displacements, dtype=np.float64).copy()
    correlation = np.asarray(result.correlation, dtype=np.float64).copy()
    affine = [np.asarray(getattr(result, name), dtype=np.float64).copy() for name in
              ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")]
    gx = np.asarray(result.grid_x, dtype=np.float64).copy()
    gy = np.asarray(result.grid_y, dtype=np.float64).copy()
    input_source = getattr(result, "correction_source", None)
    source = (input_source.copy() if isinstance(input_source, np.ndarray)
              and input_source.shape == initial.shape and input_source.dtype == np.uint8
              and np.all(input_source <= 3) else np.zeros(initial.shape, dtype=np.uint8))
    indices = evidence["point_index"][rows]
    references = evidence["reference_xy"][np.searchsorted(evidence["processed_index"], indices)]
    uv.reshape(-1, 2)[indices] = evidence["candidate_uv"][rows]
    correlation.ravel()[indices] = evidence["candidate_corr"][rows]
    for component, field in enumerate(affine):
        field.ravel()[indices] = evidence["candidate_affine"][rows, component]
    gx.ravel()[indices] = references[:, 0] + uv.reshape(-1, 2)[indices, 0]
    gy.ravel()[indices] = references[:, 1] + uv.reshape(-1, 2)[indices, 1]
    source.ravel()[indices] = 1
    changes = dict(displacements=uv, correlation=correlation, grid_x=gx, grid_y=gy,
                   affine_dudx=affine[0], affine_dudy=affine[1], affine_dvdx=affine[2],
                   affine_dvdy=affine[3], rematch_evidence=None, correction_source=source)
    # The affine no-op path below returns unchanged strain. Refresh it here so
    # an image recovery that needs no polynomial fit cannot retain old strain.
    if getattr(result, "strain_from_affine", False):
        changes["exx"], changes["eyy"], changes["exy"] = strain_tensor_from_gradients(*affine, measure=measure)
        changes["inplane_jacobian"] = inplane_jacobian_from_gradients(*affine)
    return replace(result, **changes)


def apply_correction_to_result(
    result,
    params: CorrectionParameters,
    step_size: int,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    measure: str = "engineering",
    *,
    _unresolved_input=None,
):
    """Apply correction and recompute positions and strain in a ``DICResult``.

    Positions are reconstructed from the reference grid and corrected
    displacements where both are recoverable. Schema-3 image replacements are
    applied together before a new whole-grid outlier test. The resulting normal
    points support the unchanged polynomial algorithm; newly flagged neighbours
    also become fit targets. The four within-subset gradients are updated with
    image replacements and, where available, fitted using the new masks.
    Correlation retains the selected image score only for final image
    replacements; other points retain their input correlation.
    ``correction_source`` records original
    measurements (0), image replacements (1), successful fits (2), and points
    still unresolved after fitting (3). Unresolved points retain the input
    displacement, gradients and tracked coordinates, not a rejected image
    candidate; strain is derived from those final fields. Legacy schemas
    cannot enact this policy
    and use ordinary polynomial correction. No input arrays are mutated.

    Parameters
    ----------
    result : DICResult
        Analysis result to correct.
    params : CorrectionParameters
        Outlier detection and replacement settings.
    step_size : int
        Fallback spacing of the reference grid, in pixels.
    displacement_smoothing_sigma : float
        Gaussian standard deviation in grid cells before grid-derived strain.
        Zero skips this smoothing.
    strain_window : int
        Side length in grid cells for the local strain fit. Values below 3 use
        finite differences.
    disp_reg_lambda : float
        Regularization strength for the displacement field used to derive strain.
        Zero disables regularization.
    measure : str
        Strain definition passed to the strain calculation. Pass the original
        analysis setting to retain its definition; the default is engineering
        strain. Results derived from within-subset gradients do not use the
        three grid-smoothing parameters above.

    Returns
    -------
    DICResult
        A corrected result. Disabled correction returns the original object.
        When outlier-only correction leaves an affine-sourced displacement field
        unchanged, strain may be retained while correction metadata is updated.
    """
    # Deferred import to avoid a circular reference
    from .dic_engine import DICResult

    if not params.enabled:
        return result

    # The private recursive argument retains the caller's original field
    # while image candidates take part in the unchanged whole-grid fit.
    unresolved_input = result if _unresolved_input is None else _unresolved_input
    updated = _apply_reclassified_image_candidates(result, params, measure=measure)
    if updated is not None:
        # The ordinary correction path now sees the updated entire field and
        # classifies every point, including previously normal neighbours.
        corrected = apply_correction_to_result(updated, params, step_size,
            displacement_smoothing_sigma, strain_window, disp_reg_lambda, measure,
            _unresolved_input=unresolved_input)
        # Keep candidate quality only where the final value remains an
        # image replacement. Polynomial/unresolved points keep input quality.
        correlation = np.array(corrected.correlation, copy=True)
        restore = corrected.correction_source != 1
        correlation[restore] = result.correlation[restore]
        return replace(corrected, correlation=correlation)

    u_raw = result.displacements[..., 0]
    v_raw = result.displacements[..., 1]
    correction_source = None
    correlation_corr = result.correlation
    input_source = getattr(result, "correction_source", None)
    valid_input_source = (
        isinstance(input_source, np.ndarray) and input_source.shape == u_raw.shape
        and input_source.dtype == np.uint8 and np.all(input_source <= 3))
    if valid_input_source:
        _outlier_mask = detect_outliers_nmt(u_raw, v_raw,
            threshold=params.outlier_threshold, epsilon=params.epsilon_px)
        points_to_fix = (_outlier_mask if params.mode == MODE_OUTLIERS_ONLY
                         else np.ones_like(_outlier_mask, dtype=bool))
        valid_mask = (~_outlier_mask) & np.isfinite(u_raw) & np.isfinite(v_raw)
        u_corr, success_u = fit_local_polynomial(u_raw, points_to_fix,
            params.polyfit_window, params.polyfit_degree, valid_mask=valid_mask, return_success=True)
        v_corr, success_v = fit_local_polynomial(v_raw, points_to_fix,
            params.polyfit_window, params.polyfit_degree, valid_mask=valid_mask, return_success=True)
        correction_source = input_source.copy()
        correction_source[points_to_fix] = 3
        correction_source[success_u & success_v] = 2
    else:
        u_corr, v_corr, _outlier_mask = apply_correction(u_raw, v_raw, params)
        points_to_fix = (_outlier_mask if params.mode == MODE_OUTLIERS_ONLY
                         else np.ones_like(_outlier_mask, dtype=bool))

    unresolved = (correction_source == 3) if correction_source is not None else None
    has_unresolved = unresolved is not None and bool(np.any(unresolved))
    if has_unresolved:
        # Restore only after classification and fitting: rejected candidates
        # must not become new supports or change successful polynomial fits.
        u_corr[unresolved] = unresolved_input.displacements[..., 0][unresolved]
        v_corr[unresolved] = unresolved_input.displacements[..., 1][unresolved]

    # Retain the original within-subset gradients when neither displacement
    # component changes under outlier-only correction.
    mudic_postprocess = str(result.backend or "").lower().startswith("mudic") and (
        float(displacement_smoothing_sigma) > 0.0
        or int(strain_window) >= 3 or float(disp_reg_lambda) > 0.0)
    use_affine = bool(getattr(result, "strain_from_affine", False)) and not mudic_postprocess
    if (params.mode == MODE_OUTLIERS_ONLY
            and use_affine
            and not (_unresolved_input is not None and has_unresolved)
            and np.array_equal(u_corr, u_raw, equal_nan=True)
            and np.array_equal(v_corr, v_raw, equal_nan=True)):
        return (result if correction_source is None else replace(
            result, rematch_evidence=None, correction_source=correction_source,
            backend=(result.backend or "") + "+corrected"))

    if params.mode == MODE_ALL_POINTS:
        replacement_mask = points_to_fix
    else:
        u_unchanged = ((u_corr == u_raw)
                       | (np.isnan(u_corr) & np.isnan(u_raw)))
        v_unchanged = ((v_corr == v_raw)
                       | (np.isnan(v_corr) & np.isnan(v_raw)))
        replacement_mask = points_to_fix & ~(u_unchanged & v_unchanged)

    subset_map = getattr(result, "progressive_subset_size", None)
    subset_map_corrected = None
    if subset_map is not None:
        subset_map_array = np.asarray(subset_map)
        if subset_map_array.shape != u_raw.shape:
            raise ValueError(
                "progressive subset map and displacement shapes must match"
            )
        subset_map_corrected = subset_map_array.copy()
        # A fitted value no longer has a measured subset size.
        subset_map_corrected[(correction_source == 2)
                             if correction_source is not None
                             else replacement_mask] = 0

    # Grid spacing also supports reference-coordinate reconstruction when an
    # entire edge row or column has no measured displacement.
    from .dic_engine import (
        inplane_jacobian_from_gradients,
        result_reference_grid_spacing,
        strain_fields_and_jacobian_from_displacement,
        strain_tensor_from_gradients,
    )
    step = result_reference_grid_spacing(result, step_size)

    def _recover_reference_coordinate(
        tracked: np.ndarray,
        raw_displacement: np.ndarray,
        *,
        varying_axis: int,
        fallback_step: float,
    ) -> np.ndarray:
        """Recover missing coordinates of the rectilinear reference grid.

        At measured points ``tracked - raw_displacement`` gives the reference
        coordinate.  At a rejected sequential-reference point, ``tracked`` is the
        last successfully tracked *current* position and therefore cannot be used as
        the reference.  SHINARI grids are rectilinear: x varies by column and y by
        row.  Fill only missing reference coordinates from that one-dimensional axis,
        preserving every measured per-point value (including small muDIC/filtered
        deviations).
        """
        tracked_array = np.asarray(tracked, dtype=np.float64)
        raw_array = np.asarray(raw_displacement, dtype=np.float64)
        measured = np.isfinite(tracked_array) & np.isfinite(raw_array)
        reference = np.full(tracked_array.shape, np.nan, dtype=np.float64)
        reference[measured] = tracked_array[measured] - raw_array[measured]
        if np.all(measured):
            return reference

        reduce_axis = 0 if varying_axis == 1 else 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            axis_values = np.nanmedian(reference, axis=reduce_axis)
        axis_values = np.asarray(axis_values, dtype=np.float64)
        indices = np.arange(axis_values.size, dtype=np.float64)
        finite_indices = np.flatnonzero(np.isfinite(axis_values))
        if finite_indices.size == 0:
            return reference

        filled_axis = axis_values.copy()
        missing_axis = ~np.isfinite(filled_axis)
        if finite_indices.size == 1:
            anchor_index = int(finite_indices[0])
            anchor_value = float(filled_axis[anchor_index])
            filled_axis[missing_axis] = (
                anchor_value
                + (indices[missing_axis] - anchor_index) * float(fallback_step)
            )
        elif np.any(missing_axis):
            known_indices = indices[finite_indices]
            known_values = filled_axis[finite_indices]
            filled_axis[missing_axis] = np.interp(
                indices[missing_axis], known_indices, known_values
            )

            first, second = int(finite_indices[0]), int(finite_indices[1])
            left_slope = (filled_axis[second] - filled_axis[first]) / (second - first)
            before = indices < first
            filled_axis[before] = filled_axis[first] + (
                indices[before] - first
            ) * left_slope

            penultimate, last = int(finite_indices[-2]), int(finite_indices[-1])
            right_slope = (
                (filled_axis[last] - filled_axis[penultimate])
                / (last - penultimate)
            )
            after = indices > last
            filled_axis[after] = filled_axis[last] + (
                indices[after] - last
            ) * right_slope

        axis_grid = (
            np.broadcast_to(filled_axis.reshape(1, -1), reference.shape)
            if varying_axis == 1
            else np.broadcast_to(filled_axis.reshape(-1, 1), reference.shape)
        )
        missing_reference = ~np.isfinite(reference)
        reference[missing_reference] = axis_grid[missing_reference]
        return reference

    # For every recoverable point, set
    #     corrected tracked position = original reference + corrected displacement.
    # If the reference coordinate cannot be recovered, keep the last tracked
    # position.
    def _corrected_coordinate(
        tracked: np.ndarray,
        corrected_displacement: np.ndarray,
        reference_coordinate: np.ndarray,
    ) -> np.ndarray:
        tracked_array = np.asarray(tracked, dtype=np.float64)
        candidate = tracked_array.copy()
        corrected_finite = np.isfinite(corrected_displacement)
        reconstructable = corrected_finite & np.isfinite(reference_coordinate)
        candidate[reconstructable] = (
            reference_coordinate[reconstructable]
            + corrected_displacement[reconstructable]
        )
        return candidate

    reference_x = _recover_reference_coordinate(
        result.grid_x,
        u_raw,
        varying_axis=1,
        fallback_step=step[1],
    )
    reference_y = _recover_reference_coordinate(
        result.grid_y,
        v_raw,
        varying_axis=0,
        fallback_step=step[0],
    )
    grid_x_new = _corrected_coordinate(result.grid_x, u_corr, reference_x)
    grid_y_new = _corrected_coordinate(result.grid_y, v_corr, reference_y)
    if has_unresolved:
        # Copy the input coordinates directly, including missing positions
        # and signed zero; subtracting and adding displacement can round.
        grid_x_new[unresolved] = unresolved_input.grid_x[unresolved]
        grid_y_new[unresolved] = unresolved_input.grid_y[unresolved]

    # Preserve the analysis-time strain source. Affine-sourced results correct the
    # four stored within-subset gradients directly; grid-sourced results continue
    # through sigma smoothing and numerical differentiation (window fit when
    # strain_window>=3). The caller supplies the desired strain definition
    # through ``measure``.
    affine_corrected = None
    retain_image_gradients = (valid_input_source
                              and (np.any(input_source == 1) or has_unresolved)
                              and all(getattr(result, name, None) is not None for name in
                              ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")))
    if getattr(result, "strain_from_affine", False) or retain_image_gradients:
        affine_raw = (
            result.affine_dudx, result.affine_dudy,
            result.affine_dvdx, result.affine_dvdy,
        )
        if any(field is None for field in affine_raw):
            raise ValueError("局所変形勾配由来のひずみ情報が欠落しています")
        affine_corrected = tuple(
            fit_local_polynomial(
                np.asarray(field), points_to_fix,
                params.polyfit_window, params.polyfit_degree,
                valid_mask=(~_outlier_mask) & np.isfinite(field),
            )
            for field in affine_raw
        )
        if has_unresolved:
            # A gradient fit alone does not recover a point whose u/v fit
            # failed. Keep all four components from the original input.
            for field, name in zip(affine_corrected,
                    ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")):
                field[unresolved] = getattr(unresolved_input, name)[unresolved]
    if use_affine:
        exx_c, eyy_c, exy_c = strain_tensor_from_gradients(
            *affine_corrected, measure=measure)
        jacobian_c = inplane_jacobian_from_gradients(*affine_corrected)
    else:
        exx_c, eyy_c, exy_c, jacobian_c = (
            strain_fields_and_jacobian_from_displacement(
                u_corr, v_corr, step,
                measure=measure,
                displacement_smoothing_sigma=displacement_smoothing_sigma,
                strain_window=strain_window,
                disp_reg_lambda=disp_reg_lambda,
                reference_x=(reference_x if str(result.backend or "").lower().startswith("mudic") else None),
                reference_y=(reference_y if str(result.backend or "").lower().startswith("mudic") else None),
            )
        )

    return DICResult(
        displacements=np.stack([u_corr, v_corr], axis=-1),
        correlation=correlation_corr,
        exx=exx_c,
        eyy=eyy_c,
        exy=exy_c,
        grid_x=grid_x_new,
        grid_y=grid_y_new,
        backend=(result.backend or "") + "+corrected",
        affine_dudx=(affine_corrected[0] if affine_corrected is not None else None),
        affine_dudy=(affine_corrected[1] if affine_corrected is not None else None),
        affine_dvdx=(affine_corrected[2] if affine_corrected is not None else None),
        affine_dvdy=(affine_corrected[3] if affine_corrected is not None else None),
        strain_from_affine=use_affine,
        inplane_jacobian=jacobian_c,
        progressive_diagnostics=getattr(result, "progressive_diagnostics", None),
        progressive_subset_size=subset_map_corrected,
        rematch_evidence=None,
        correction_source=correction_source,
    )
