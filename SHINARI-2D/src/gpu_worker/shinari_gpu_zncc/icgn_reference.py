"""Reference implementation of fixed-reference IC-GN for the GPU worker.

This module defines the arithmetic of the GPU path; its CUDA kernels are
tested against it.  It contains two layers:

1. ``refine_batch``: inverse-compositional Gauss-Newton refinement of an
   affine or quadratic warp (``ICGNSettings.shape``) for a batch of subsets,
   written with NumPy in the same operation order as the CUDA kernels
   (float64 arithmetic and B-spline image samples).  The CUDA backend
   provides a function with the same signature.
2. Frame orchestration shared by both backends: search-boundary rejection,
   the first pass seeded by the integer ZNCC peak, the neighbour-seeded retry
   rounds, and the assembly of the ``(N, 12)`` result rows handed to the
   product engine.

The rules reproduce the product CPU path (``OpenCVBackend._icgn_precompute``,
``_icgn_refine``, ``_tplmatch_one_icgn_detail``, ``_icgn_seed_retry_pass``):
same domain (all subset pixels), gradients, Hessian, warp composition, convergence norm,
acceptance conditions, retry seeding and the limit on the distance from the
predicted displacement.  Three differences are intended: the inverses (the 6x6
or 12x12 Hessian, and the 6x6 matrix of a quadratic increment) are
partial-pivot Gauss-Jordan eliminations (as in the kernels) instead of
LAPACK, and sums are evaluated in the batched order; these two change results only
at the float64 rounding level.  The third is the analytic 2x2 inverse of the incremental affine warp (the CPU inverts a 3x3 matrix with np.linalg.inv; see refine_batch).

The quadratic shape (``_refine_batch_quadratic``) follows
``OpenCVBackend._icgn_precompute_quadratic`` and ``_icgn_refine_quadratic``:
twelve steepest-descent rows ``gx`` and ``gy`` times ``(1, xi, eta, xi^2/2,
xi*eta, eta^2/2)``, the 12x12 Hessian, the composition with the 6x6 matrix
of ``_quadratic_warp_matrix`` (Gao et al. (2015),
https://doi.org/10.1016/j.optlaseng.2014.05.013) and the early-stop norm
with the second-order terms at the subset edge.  Its warp ``p`` has twelve
columns: the affine six ``(u, du/dx, du/dy, v, dv/dx, dv/dy)`` followed by
``(d2u/dx2, d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2)``.

Algorithm references: Baker & Matthews (2004),
https://doi.org/10.1023/B:VISI.0000011205.11775.fd; Pan, Li & Tong (2013),
https://doi.org/10.1007/s11340-013-9717-6.  Interpolation order and
systematic error: Schreier, Braasch & Sutton (2000),
https://doi.org/10.1117/1.1314593.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .contracts import CompactZNCCResult, ZNCCGeometry


STATUS_ACCEPTED_CONVERGED = 0
STATUS_ACCEPTED_MAX_ITER = 1
STATUS_REFERENCE_OUT_OF_BOUNDS = 2
STATUS_REFERENCE_SINGULAR = 3
STATUS_SEED_INVALID = 4
STATUS_WARP_OUT_OF_BOUNDS = 5
STATUS_CURRENT_NONFINITE_OR_FLAT = 6
STATUS_UPDATE_SINGULAR_OR_NONFINITE = 7
STATUS_LOW_ZNCC = 8
STATUS_SEARCH_BOUNDARY = 9
# Set after the ZNCC gate on a warp that would otherwise be accepted
# (worker 0.14.5; final_warp_checks): the warp folds somewhere in the subset,
# or a refinement that started from a position matched in this image moved
# farther than PEAK_MOVE_LIMIT from it.
STATUS_WARP_FOLDED = 10
STATUS_MOVED_FROM_START = 11
STATUS_RUNNING = 255

STATUS_NAMES = {
    STATUS_ACCEPTED_CONVERGED: "ACCEPTED_CONVERGED",
    STATUS_ACCEPTED_MAX_ITER: "ACCEPTED_MAX_ITER",
    STATUS_REFERENCE_OUT_OF_BOUNDS: "REFERENCE_OUT_OF_BOUNDS",
    STATUS_REFERENCE_SINGULAR: "REFERENCE_SINGULAR",
    STATUS_SEED_INVALID: "SEED_INVALID",
    STATUS_WARP_OUT_OF_BOUNDS: "WARP_OUT_OF_BOUNDS",
    STATUS_CURRENT_NONFINITE_OR_FLAT: "CURRENT_NONFINITE_OR_FLAT",
    STATUS_UPDATE_SINGULAR_OR_NONFINITE: "UPDATE_SINGULAR_OR_NONFINITE",
    STATUS_LOW_ZNCC: "LOW_ZNCC",
    STATUS_SEARCH_BOUNDARY: "SEARCH_BOUNDARY",
    STATUS_WARP_FOLDED: "WARP_FOLDED",
    STATUS_MOVED_FROM_START: "MOVED_FROM_START",
}
# Largest status code a result row can carry (the product validates rows
# against the same value, ICGN_STATUS_MAX).
STATUS_MAX = STATUS_MOVED_FROM_START

# Limit [px] on the translation change, along x and along y, of a refinement
# that starts from a position matched in this image (an integer ZNCC peak or
# a progressive match). It equals the product's distinct-peak radius
# (ICGN_CANDIDATE_EXCLUSION_RADIUS = 3): peaks within 3 px along both axes
# are one peak, so a refinement that leaves that box has moved to another
# match than the one the search chose. The product's ICGN_PEAK_MOVE_LIMIT is
# the same value.
PEAK_MOVE_LIMIT = 3.0

INTERPOLATIONS = ("bspline3", "bspline5")
# B-spline interpolations: name -> (spline order, emulation prefilter, emulation sampler).
BSPLINE_INTERPOLATIONS = {
    "bspline3": (3, "bspline3_prefilter", "bspline3_sample"),
    "bspline5": (5, "bspline5_prefilter", "bspline5_sample"),
}
# Result row columns handed to the product engine (float64 matrix).
ROW_COLUMNS = (
    "index", "u", "v", "center_x", "center_y", "zncc",
    "du_dx", "du_dy", "dv_dx", "dv_dy", "status", "iterations",
)
ROW_WIDTH = len(ROW_COLUMNS)
# Shape functions (DICParameters.icgn_shape) and the width of their warp p:
# (u, du/dx, du/dy, v, dv/dx, dv/dy), followed for the quadratic shape by the
# six second derivatives (d2u/dx2, d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy,
# d2v/dy2). The fixed-reference rows above keep twelve columns for both.
SHAPES = ("affine", "quadratic")
P_WIDTHS = {"affine": 6, "quadratic": 12}
# Column of p for each entry of the quadratic solver order (u, du/dx, du/dy,
# d2u/dx2, d2u/dxdy, d2u/dy2, v, dv/dx, ...), the order of the CPU's
# _icgn_refine_quadratic. The permutation is its own inverse.
QUADRATIC_SOLVER_ORDER = (0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11)


def p_width(shape: str) -> int:
    """Width of the warp p of an IC-GN shape function (6 or 12)."""
    try:
        return P_WIDTHS[shape]
    except KeyError:
        raise ValueError(f"shape must be one of {SHAPES}") from None
# Grid-neighbour offsets (row, column) in the product's retry order.
NEIGHBOUR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


# Widen only the CUDA-score prefilter; OpenCV alone decides the trigger.
CANDIDATE_BOUND_SLACK = 1.0e-4

# The OpenCV recomputation of competing peaks runs in chunks of
# max(CHUNK_MIN, ceil(CHUNK_FRACTION * matched points)) subsets. Each row is
# computed on its own, so the chunk size never changes a result, and any
# number of subsets may require recomputation, as on the CPU.
CANDIDATE_RECOMPUTE_CHUNK_MIN = 64
CANDIDATE_RECOMPUTE_CHUNK_FRACTION = 0.10


def candidate_recompute_chunk(count: int) -> int:
    """Subsets per OpenCV candidate recomputation call for ``count`` matched points."""
    return max(1, int(CANDIDATE_RECOMPUTE_CHUNK_MIN),
               math.ceil(CANDIDATE_RECOMPUTE_CHUNK_FRACTION * int(count)))


def recompute_candidates_in_chunks(compute, rows, count: int) -> list:
    """Call ``compute`` on consecutive chunks of ``rows``; join the results in order.

    ``count`` is the number of matched points, the denominator of the chunk
    size (candidate_recompute_chunk).
    """
    rows = np.asarray(rows)
    chunk = candidate_recompute_chunk(count)
    results = []
    for start in range(0, rows.size, chunk):
        part = rows[start:start + chunk]
        found = compute(part)
        if len(found) != len(part):
            raise ValueError("candidate results must match the requested rows")
        results.extend(found)
    return results


def candidate_switch_fingerprint(state: np.ndarray) -> dict:
    """Identify the switched-row set without transferring an unbounded JSON list."""
    import hashlib
    state = np.asarray(state, dtype=np.int8).ravel()
    indices = np.flatnonzero(state == 2).astype("<i8", copy=False)
    payload = np.asarray([state.size], dtype="<i8").tobytes() + indices.tobytes()
    return {"point_count": int(state.size), "count": int(indices.size),
            "sha256": hashlib.sha256(payload).hexdigest()}


def accepted_mask(status: np.ndarray) -> np.ndarray:
    """Return which status codes mean an accepted (usable) result."""
    s = np.asarray(status)
    return (s == STATUS_ACCEPTED_CONVERGED) | (s == STATUS_ACCEPTED_MAX_ITER)


def warp_min_jacobian_det(p: np.ndarray, half: int, *, chunk: int = 2048) -> np.ndarray:
    """Smallest Jacobian determinant of each warp over the subset pixels.

    ``p`` holds warps in the row layout: the affine six ``(u, du/dx, du/dy,
    v, dv/dx, dv/dy)``, followed for the quadratic shape by ``(d2u/dx2,
    d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2)``. The mapping of the
    subset offset (xi, eta) is (xi + u(xi, eta), eta + v(xi, eta)); its
    Jacobian has J11 = 1 + u_x + u_xx xi + u_xy eta, J12 = u_y + u_xy xi +
    u_yy eta, J21 = v_x + v_xx xi + v_xy eta and J22 = 1 + v_y + v_xy xi +
    v_yy eta, each summed left to right, and det = J11 J22 - J12 J21. For a
    quadratic warp the determinant is evaluated at every integer offset
    -half..half (the ss^2 pixels the refinement samples) and the smallest is
    returned; an affine warp has one determinant. A non-finite value gives NaN.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in (6, 12):
        raise ValueError("p must have 6 or 12 columns")
    m = p.shape[0]
    out = np.empty(m, dtype=np.float64)
    if m == 0:
        return out
    with np.errstate(invalid="ignore", over="ignore"):
        if p.shape[1] == 6:
            det = (1.0 + p[:, 1]) * (1.0 + p[:, 5]) - p[:, 2] * p[:, 4]
            det[~np.isfinite(det)] = np.nan
            return det
        idx = np.arange(-int(half), int(half) + 1, dtype=np.float64)
        xi2d, eta2d = np.meshgrid(idx, idx)
        xi = xi2d.ravel()[None, :]
        eta = eta2d.ravel()[None, :]
        for start in range(0, m, int(chunk)):
            q = p[start:start + int(chunk)]
            ux, uy, vx, vy = q[:, 1:2], q[:, 2:3], q[:, 4:5], q[:, 5:6]
            uxx, uxy, uyy = q[:, 6:7], q[:, 7:8], q[:, 8:9]
            vxx, vxy, vyy = q[:, 9:10], q[:, 10:11], q[:, 11:12]
            j11 = 1.0 + ux + uxx * xi + uxy * eta
            j12 = uy + uxy * xi + uyy * eta
            j21 = vx + vxx * xi + vxy * eta
            j22 = 1.0 + vy + vxy * xi + vyy * eta
            det = j11 * j22 - j12 * j21
            # np.min returns NaN when any determinant is NaN; an infinite
            # product can also give -inf or NaN. Both count as not finite.
            low = det.min(axis=1)
            low[~np.all(np.isfinite(det), axis=1)] = np.nan
            out[start:start + int(chunk)] = low
    return out


def mark_folded(status: np.ndarray, p: np.ndarray, half: int,
                min_det: Optional[np.ndarray] = None) -> None:
    """Set STATUS_WARP_FOLDED on accepted rows whose warp folds (in place).

    A warp folds when its Jacobian determinant is zero or negative at some
    subset pixel (``warp_min_jacobian_det``), or is not finite there: the
    mapping turns the subset over and is not a deformation, whatever its
    ZNCC. ``min_det`` may supply that minimum for every row (the CUDA
    backend computes it on the device); otherwise it is computed here for
    the accepted rows.
    """
    acc = np.flatnonzero(accepted_mask(status))
    if acc.size == 0:
        return
    if min_det is None:
        low = warp_min_jacobian_det(np.asarray(p)[acc], half)
    else:
        low = np.asarray(min_det, dtype=np.float64)[acc]
    with np.errstate(invalid="ignore"):
        folded = ~(low > 0.0)
    status[acc[folded]] = STATUS_WARP_FOLDED


def mark_moved_from_start(status: np.ndarray, p: np.ndarray, initial_p: np.ndarray,
                          limit=PEAK_MOVE_LIMIT) -> None:
    """Set STATUS_MOVED_FROM_START on accepted rows that left their start (in place).

    A row moved when its translation changed by more than ``limit`` px along
    x or along y from the starting warp (columns 0 and 3 of ``p`` and of
    ``initial_p``, both relative to the same integer origin). ``limit`` is a
    number or one value per row; ``inf`` leaves a row unchecked. Apply it to
    refinements that start from a position matched in this image (an integer
    ZNCC peak or a progressive match), not to predicted starts, which have
    their own limits.
    """
    acc = accepted_mask(status)
    if not np.any(acc):
        return
    p = np.asarray(p, dtype=np.float64)
    start = np.asarray(initial_p, dtype=np.float64)
    bound = np.broadcast_to(np.asarray(limit, dtype=np.float64), acc.shape)
    with np.errstate(invalid="ignore"):
        kept = ((np.abs(p[:, 0] - start[:, 0]) <= bound)
                & (np.abs(p[:, 3] - start[:, 3]) <= bound))
    status[acc & ~kept] = STATUS_MOVED_FROM_START


@dataclass(frozen=True)
class ICGNSettings:
    """IC-GN solver settings; names follow ``DICParameters``."""

    interpolation: str = "bspline5"
    max_iter: int = 20
    conv_tol: float = 1.0e-2
    reject_zncc: float = 0.5
    seed_retry: bool = True
    seed_retry_max_dev: float = 2.0
    seed_retry_max_rounds: int = 8
    candidate_switch: bool = False
    candidate_trigger_delta: float = 0.02
    candidate_min_zncc: float = 0.99
    candidate_min_gain: float = 0.005
    candidate_limit: int = 3
    candidate_exclusion_radius: int = 3
    # Shape function: "affine" (six warp values) or "quadratic" (twelve).
    shape: str = "affine"

    def __post_init__(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}")
        if not isinstance(self.candidate_switch, (bool, np.bool_)):
            raise ValueError("candidate_switch must be a boolean")
        for name, low, high in (("candidate_trigger_delta", 0.0, 2.0),
                                ("candidate_min_zncc", -1.0, 1.0),
                                ("candidate_min_gain", 0.0, 2.0)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not math.isfinite(value) or not low <= value <= high):
                raise ValueError(f"{name} must be finite and within [{low}, {high}]")
        for name, low in (("candidate_limit", 2), ("candidate_exclusion_radius", 1)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or not low <= value <= 10):
                raise ValueError(f"{name} must be an integer within [{low}, 10]")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
        if isinstance(self.max_iter, bool) or int(self.max_iter) < 1:
            raise ValueError("max_iter must be a positive integer")
        if not math.isfinite(self.conv_tol) or self.conv_tol <= 0:
            raise ValueError("conv_tol must be finite and positive")
        if not math.isfinite(self.reject_zncc):
            raise ValueError("reject_zncc must be finite")
        if not math.isfinite(self.seed_retry_max_dev) or self.seed_retry_max_dev < 0:
            raise ValueError("seed_retry_max_dev must be finite and non-negative")
        if int(self.seed_retry_max_rounds) < 0:
            raise ValueError("seed_retry_max_rounds must be non-negative")


# Sides of a subset whose outside neighbours (the ring) lie outside the
# image, as in the product's ``OpenCVBackend._icgn_reference_ring``.
EDGE_LEFT = 1
EDGE_RIGHT = 2
EDGE_TOP = 4
EDGE_BOTTOM = 8


def subset_offsets(subset_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xi, eta)`` float64 offsets of all ``ss^2`` subset pixels.

    Row-major with ``eta`` outer and ``xi`` inner, as ``numpy.meshgrid`` of
    ``arange(ss) - half`` in the product precompute.
    """
    ss = int(subset_size)
    if ss < 5 or ss % 2 != 1:
        raise ValueError("subset_size must be an odd integer >= 5")
    idx = np.arange(ss) - ss // 2
    xi2d, eta2d = np.meshgrid(idx, idx)
    return xi2d.ravel().astype(np.float64), eta2d.ravel().astype(np.float64)


def reference_edges(center_x: np.ndarray, center_y: np.ndarray, subset_size: int,
                    height: int, width: int) -> np.ndarray:
    """Return the uint8 ring-side bits of subsets at integer centres.

    A bit is set when the pixels just outside that side of the subset leave
    the image: 1 left, 2 right, 4 top, 8 bottom.
    """
    half = int(subset_size) // 2
    cx = np.asarray(center_x, dtype=np.int64)
    cy = np.asarray(center_y, dtype=np.int64)
    edges = np.zeros(cx.shape, dtype=np.uint8)
    edges[cx - half - 1 < 0] |= EDGE_LEFT
    edges[cx + half + 1 >= int(width)] |= EDGE_RIGHT
    edges[cy - half - 1 < 0] |= EDGE_TOP
    edges[cy + half + 1 >= int(height)] |= EDGE_BOTTOM
    return edges


def template_gradients(f: np.ndarray, rings: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference gradients of float64 subsets ``f`` ``(m, ss, ss)``.

    ``rings`` ``(m, 4, ss)`` holds the pixels just outside each subset (left
    and right columns top to bottom, then the rows above and below it left
    to right). The arithmetic is the product's ``_icgn_precompute``:
    ``0.5 * (next - previous)`` for every pixel, and a zero derivative across
    a side whose bit is set in ``edges`` (the subset touches the image border
    there).
    """
    gx = np.empty_like(f)
    gy = np.empty_like(f)
    gx[:, :, 1:-1] = 0.5 * (f[:, :, 2:] - f[:, :, :-2])
    gx[:, :, 0] = 0.5 * (f[:, :, 1] - rings[:, 0])
    gx[:, :, -1] = 0.5 * (rings[:, 1] - f[:, :, -2])
    gy[:, 1:-1, :] = 0.5 * (f[:, 2:, :] - f[:, :-2, :])
    gy[:, 0, :] = 0.5 * (f[:, 1, :] - rings[:, 2])
    gy[:, -1, :] = 0.5 * (rings[:, 3] - f[:, -2, :])
    edges = np.asarray(edges, dtype=np.uint8)
    gx[(edges & EDGE_LEFT) != 0, :, 0] = 0.0
    gx[(edges & EDGE_RIGHT) != 0, :, -1] = 0.0
    gy[(edges & EDGE_TOP) != 0, 0, :] = 0.0
    gy[(edges & EDGE_BOTTOM) != 0, -1, :] = 0.0
    return gx, gy


@dataclass
class ReferencePrecomp:
    """Per-subset invariants of a fixed reference (see ``prepare_reference``)."""

    subset_size: int
    xi: np.ndarray          # (P,)
    eta: np.ndarray         # (P,)
    f_zm: np.ndarray        # (N, P) zero-mean subset intensities
    gx: np.ndarray          # (N, P) df/dx
    gy: np.ndarray          # (N, P) df/dy
    f_norm: np.ndarray      # (N,)
    hinv: np.ndarray        # (N, 6, 6), or (N, 12, 12) for the quadratic shape
    status: np.ndarray      # (N,) uint8: STATUS_RUNNING when usable
    center_x: np.ndarray    # (N,) int64 rounded centres
    center_y: np.ndarray    # (N,) int64
    shape: str = "affine"   # shape function of the steepest-descent images

    @property
    def half(self) -> int:
        return self.subset_size // 2

    @property
    def usable(self) -> np.ndarray:
        return self.status == STATUS_RUNNING


def _gauss_jordan_inverse(
    matrix: np.ndarray, gate: Optional[tuple[int, ...]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert a batch of k x k matrices as the CUDA kernels do.

    The method is that of ``icgn_prepare_reference`` in ``icgn_backend``:
    Gauss-Jordan elimination with partial pivoting (first row of maximal
    magnitude), row normalisation, then elimination of every other row.  A
    matrix ``H`` is singular when it has a non-finite entry, when a diagonal
    entry listed in ``gate`` is below 1e-6, when a pivot is exactly zero or
    non-finite, or when the inverse has a non-finite entry.  ``gate``
    defaults to the two translation entries of a Hessian, ``(0, k // 2)``:
    ``H[0, 0]`` and ``H[3, 3]`` for the affine 6x6, ``H[0, 0]`` and
    ``H[6, 6]`` for the quadratic 12x12 (the CPU's SSSIG rule); the 6x6
    matrix of a quadratic increment uses ``gate=()``.  Returns
    ``(inverse, singular)``; the inverse of a singular matrix is all NaN.
    """
    h = np.asarray(matrix, dtype=np.float64)
    n = h.shape[0]
    k = h.shape[1]
    if gate is None:
        gate = (0, k // 2)
    aug = np.zeros((n, k, 2 * k), dtype=np.float64)
    if n == 0:
        return aug[:, :, k:].copy(), np.zeros(0, dtype=bool)
    aug[:, :, :k] = h
    aug[:, :, k:] = np.eye(k)
    max_h = np.max(np.abs(h), axis=(1, 2))
    singular = ~np.isfinite(max_h)
    for index in gate:
        singular |= h[:, index, index] < 1.0e-6
    rows = np.arange(n)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for col in range(k):
            sub = np.abs(aug[:, col:, col])
            pivot_row = col + np.argmax(sub, axis=1)
            pivot_mag = sub[rows, pivot_row - col]
            # LAPACK getrf (the CPU's np.linalg.inv) reports singularity
            # only for an exactly zero pivot; keep the same classification.
            singular |= ~np.isfinite(pivot_mag) | (pivot_mag == 0.0)
            row_col = aug[rows, col].copy()
            row_piv = aug[rows, pivot_row].copy()
            aug[rows, col] = row_piv
            aug[rows, pivot_row] = row_col
            pivot = aug[:, col, col].copy()
            aug[:, col, :] = aug[:, col, :] / pivot[:, None]
            for row in range(k):
                if row == col:
                    continue
                factor = aug[:, row, col].copy()
                aug[:, row, :] = aug[:, row, :] - factor[:, None] * aug[:, col, :]
    inverse = aug[:, :, k:].copy()
    singular |= ~np.all(np.isfinite(inverse), axis=(1, 2))
    inverse[singular] = np.nan
    return inverse, singular


def prepare_reference(
    reference: np.ndarray,
    center_x: np.ndarray,
    center_y: np.ndarray,
    subset_size: int,
    *,
    inverse: str = "gauss_jordan",
    chunk: int = 16384,
    shape: str = "affine",
) -> ReferencePrecomp:
    """Compute the IC-GN invariants of every subset of a fixed reference.

    ``center_x``/``center_y`` are rounded integer centres.  The arithmetic is
    the product's ``_icgn_precompute`` (float64 reference values, central
    differences on all subset pixels using the ring just outside the subset
    (zero across a side at the image border), zero-mean intensities,
    steepest-descent images, Hessian) with the inverse computed by Gauss-Jordan elimination
    (``inverse="gauss_jordan"``, the kernel's method) or ``numpy.linalg.inv``
    (``inverse="lapack"``, the CPU's method).  Subsets whose template leaves
    the image get ``STATUS_REFERENCE_OUT_OF_BOUNDS``; flat or singular ones
    ``STATUS_REFERENCE_SINGULAR``; usable ones ``STATUS_RUNNING``.
    ``shape="quadratic"`` builds the twelve steepest-descent rows and the
    12x12 inverse of ``_icgn_precompute_quadratic`` (singular when ``H[0, 0]``
    or ``H[6, 6]`` is below 1e-6).
    """
    width_p = p_width(shape)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim != 2:
        raise ValueError("reference must be a 2D image")
    height, width = ref.shape
    ss = int(subset_size)
    half = ss // 2
    cx = np.asarray(center_x, dtype=np.int64)
    cy = np.asarray(center_y, dtype=np.int64)
    if cx.shape != cy.shape or cx.ndim != 1:
        raise ValueError("centres must be 1-D arrays of equal length")
    n = cx.size
    xi, eta = subset_offsets(ss)
    p = xi.size
    inside = (cx - half >= 0) & (cx + half < width) & (cy - half >= 0) & (cy + half < height)
    edges = reference_edges(cx, cy, ss, height, width)
    f_zm = np.full((n, p), np.nan, dtype=np.float64)
    gx = np.full((n, p), np.nan, dtype=np.float64)
    gy = np.full((n, p), np.nan, dtype=np.float64)
    f_norm = np.zeros(n, dtype=np.float64)
    hinv = np.full((n, width_p, width_p), np.nan, dtype=np.float64)
    if shape == "quadratic":
        # The CPU's _icgn_precompute_quadratic: (0.5 * xi) * xi, xi * eta, ...
        xx = 0.5 * xi * xi
        xy = xi * eta
        yy = 0.5 * eta * eta
    status = np.full(n, STATUS_REFERENCE_OUT_OF_BOUNDS, dtype=np.uint8)
    offs = np.arange(-half, half + 1)
    for start in range(0, n, int(chunk)):
        stop = min(n, start + int(chunk))
        sel = np.flatnonzero(inside[start:stop]) + start
        if sel.size == 0:
            continue
        rows_idx = cy[sel][:, None, None] + offs[None, :, None]
        cols_idx = cx[sel][:, None, None] + offs[None, None, :]
        f = ref[rows_idx, cols_idx]                       # (m, ss, ss)
        # Ring sides outside the image read a clipped pixel; their
        # derivative is replaced by zero in template_gradients.
        line_rows = cy[sel][:, None] + offs[None, :]
        line_cols = cx[sel][:, None] + offs[None, :]
        rings = np.stack([
            ref[line_rows, np.clip(cx[sel] - half - 1, 0, width - 1)[:, None]],
            ref[line_rows, np.clip(cx[sel] + half + 1, 0, width - 1)[:, None]],
            ref[np.clip(cy[sel] - half - 1, 0, height - 1)[:, None], line_cols],
            ref[np.clip(cy[sel] + half + 1, 0, height - 1)[:, None], line_cols],
        ], axis=1)                                        # (m, 4, ss)
        gxx, gyy = template_gradients(f, rings, edges[sel])
        f_int = f.reshape(sel.size, p)
        mean = f_int.sum(axis=1) / float(p)
        fz = f_int - mean[:, None]
        norm = np.sqrt((fz * fz).sum(axis=1))
        gxf = gxx.reshape(sel.size, p)
        gyf = gyy.reshape(sel.size, p)
        if shape == "quadratic":
            sd = np.stack([gxf, gxf * xi, gxf * eta, gxf * xx, gxf * xy, gxf * yy,
                           gyf, gyf * xi, gyf * eta, gyf * xx, gyf * xy, gyf * yy],
                          axis=1)  # (m, 12, P)
        else:
            sd = np.stack([gxf, gxf * xi, gxf * eta, gyf, gyf * xi, gyf * eta], axis=1)  # (m, 6, P)
        hess = np.einsum("nip,njp->nij", sd, sd)
        if inverse == "gauss_jordan":
            inv, singular = _gauss_jordan_inverse(hess)
        elif inverse == "lapack":
            singular = ((norm < 1.0e-6) | (hess[:, 0, 0] < 1.0e-6)
                        | (hess[:, width_p // 2, width_p // 2] < 1.0e-6))
            inv = np.full_like(hess, np.nan)
            good = ~singular
            if np.any(good):
                try:
                    inv[good] = np.linalg.inv(hess[good])
                except np.linalg.LinAlgError:
                    for k in np.flatnonzero(good):
                        try:
                            inv[k] = np.linalg.inv(hess[k])
                        except np.linalg.LinAlgError:
                            singular[k] = True
                singular |= ~np.all(np.isfinite(inv), axis=(1, 2))
        else:
            raise ValueError("inverse must be gauss_jordan or lapack")
        singular |= ~np.isfinite(norm) | (norm < 1.0e-6)
        f_zm[sel] = fz
        gx[sel] = gxf
        gy[sel] = gyf
        f_norm[sel] = norm
        hinv[sel] = inv
        status[sel] = np.where(singular, STATUS_REFERENCE_SINGULAR, STATUS_RUNNING).astype(np.uint8)
    return ReferencePrecomp(ss, xi, eta, f_zm, gx, gy, f_norm, hinv, status, cx, cy, shape)


# ----------------------------------------------------------------- sampling
def _emulation_module():
    try:
        from . import remap_emulation  # type: ignore
    except Exception:
        return None
    return remap_emulation


def prepare_current(current: np.ndarray, interpolation: str, *, backend: str = "auto") -> np.ndarray:
    """Prepare one current frame for sampling (once per frame).

    ``bspline3``/``bspline5``: B-spline coefficients of order 3 or 5
    (float64, mirror boundary) as ``scipy.ndimage.spline_filter`` computes
    them, from the NumPy emulation when available, else from SciPy.
    """
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    order, prefilter_name, _sampler_name = BSPLINE_INTERPOLATIONS[interpolation]
    image = np.asarray(current, dtype=np.float64)
    if not np.all(np.isfinite(image)):
        raise ValueError("current must contain only finite values")
    emulation = _emulation_module() if backend in ("auto", "emulation") else None
    if emulation is not None and hasattr(emulation, prefilter_name):
        return np.ascontiguousarray(getattr(emulation, prefilter_name)(image))
    if backend == "emulation":
        raise RuntimeError("remap_emulation is unavailable")
    from scipy.ndimage import spline_filter

    return np.ascontiguousarray(spline_filter(image, order=order, mode="mirror"))


def sample_points(
    prepared: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    interpolation: str,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Sample the prepared frame at float64 coordinates; returns float64.

    ``bspline3``/``bspline5`` reproduce ``scipy.ndimage.map_coordinates(
    order=3 or 5, mode="mirror", prefilter=False)`` on the coefficients.
    ``backend`` is ``"emulation"`` (NumPy reproduction, the kernel's
    specification), ``"opencv"`` (SciPy itself; the name is kept from earlier
    versions) or ``"auto"`` (emulation when importable, else SciPy).
    """
    x = np.asarray(wx, dtype=np.float64).ravel()
    y = np.asarray(wy, dtype=np.float64).ravel()
    if x.size == 0:
        return np.empty(0, dtype=np.float64)
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    emulation = _emulation_module() if backend in ("auto", "emulation") else None
    if interpolation in BSPLINE_INTERPOLATIONS:
        order, _prefilter_name, sampler_name = BSPLINE_INTERPOLATIONS[interpolation]
        if emulation is not None and hasattr(emulation, sampler_name):
            return np.asarray(getattr(emulation, sampler_name)(prepared, x, y), dtype=np.float64)
        if backend == "emulation":
            raise RuntimeError("remap_emulation is unavailable")
        from scipy.ndimage import map_coordinates

        return np.asarray(
            map_coordinates(prepared, (y, x), order=order, mode="mirror", prefilter=False),
            dtype=np.float64,
        )


# ------------------------------------------------------------------- refine
@dataclass
class RefineResult:
    """Output of ``refine_batch`` for the selected subsets (length M)."""

    p: np.ndarray            # (M, 6) final warp relative to the origin; (M, 12) quadratic
    zncc: np.ndarray         # (M,) final ZNCC, NaN when not evaluated
    iterations: np.ndarray   # (M,) int32
    status: np.ndarray       # (M,) uint8
    converged: np.ndarray    # (M,) bool


RefineFunction = Callable[..., RefineResult]


def refine_batch(
    prepared: np.ndarray,
    image_shape: tuple[int, int],
    settings: ICGNSettings,
    precomp: ReferencePrecomp,
    rows: np.ndarray,
    origin_x: np.ndarray,
    origin_y: np.ndarray,
    initial_p: np.ndarray,
    seed_valid: np.ndarray,
    *,
    backend: str = "auto",
    chunk: int = 4096,
) -> RefineResult:
    """Refine the affine warp of the subsets ``rows`` (indices into ``precomp``).

    ``origin_x``/``origin_y`` are the integer warp origins in current-frame
    coordinates, ``initial_p`` the starting warps relative to them and
    ``seed_valid`` which rows may run.  All subsets iterate in lockstep but
    independently, so the result of a subset does not depend on the batch.
    The arithmetic is the same as in the CUDA kernel: float64 throughout,
    including B-spline image samples, Baker-Matthews inverse composition with the
    analytic 2x2 inverse of the incremental warp, the edge-scaled convergence
    norm, and a final resample at the returned warp for the ZNCC acceptance
    test.  A warp that passes that test but folds somewhere in the subset
    gets ``STATUS_WARP_FOLDED`` (``mark_folded``); the limit on the distance
    from the start is the caller's (``mark_moved_from_start``), since only
    the caller knows whether a start was matched in this image.
    ``settings.shape="quadratic"`` refines the twelve-value warp
    (``_refine_batch_quadratic``); ``precomp`` must have the same shape.
    """
    if getattr(precomp, "shape", "affine") != settings.shape:
        raise ValueError("precomp shape differs from the IC-GN settings")
    if settings.shape == "quadratic":
        return _refine_batch_quadratic(
            prepared, image_shape, settings, precomp, rows, origin_x, origin_y,
            initial_p, seed_valid, backend=backend, chunk=chunk,
        )
    rows = np.asarray(rows, dtype=np.int64)
    m = rows.size
    height, width = (int(v) for v in image_shape)
    xi = precomp.xi
    eta = precomp.eta
    pcount = xi.size
    half = float(precomp.half)
    p = np.array(initial_p, dtype=np.float64, copy=True).reshape(m, 6)
    ox = np.asarray(origin_x, dtype=np.float64).reshape(m)
    oy = np.asarray(origin_y, dtype=np.float64).reshape(m)
    status = np.full(m, STATUS_RUNNING, dtype=np.uint8)
    pre_status = precomp.status[rows]
    status[pre_status != STATUS_RUNNING] = pre_status[pre_status != STATUS_RUNNING]
    seed_ok = np.asarray(seed_valid, dtype=bool).reshape(m) & np.all(np.isfinite(p), axis=1)
    seed_ok &= np.isfinite(ox) & np.isfinite(oy)
    status[(status == STATUS_RUNNING) & ~seed_ok] = STATUS_SEED_INVALID
    zncc = np.full(m, np.nan, dtype=np.float64)
    iterations = np.zeros(m, dtype=np.int32)
    converged = np.zeros(m, dtype=bool)
    f_zm = precomp.f_zm
    gxa = precomp.gx
    gya = precomp.gy
    f_norm = precomp.f_norm
    hinv = precomp.hinv
    tol = float(settings.conv_tol)
    reject = float(settings.reject_zncc)

    # Only the inner (ss-2)^2 pixels must map inside the image (as the
    # product's _icgn_refine); an outer pixel up to about 1 px outside reads
    # the mirror extension of the B-spline.
    outer = (np.abs(xi) >= half) | (np.abs(eta) >= half)

    def sample_rows(sel_rows: np.ndarray, pw: np.ndarray):
        """Return (g (k,P) float64, bad_oob (k,), bad_nonfinite (k,))."""
        wx = ox[sel_rows, None] + xi[None, :] + pw[:, 0:1] + pw[:, 1:2] * xi[None, :] + pw[:, 2:3] * eta[None, :]
        wy = oy[sel_rows, None] + eta[None, :] + pw[:, 3:4] + pw[:, 4:5] * xi[None, :] + pw[:, 5:6] * eta[None, :]
        finite = np.isfinite(wx) & np.isfinite(wy)
        inb = (wx >= 0.0) & (wx <= width - 1.0) & (wy >= 0.0) & (wy <= height - 1.0)
        oob = ~np.all(finite & (inb | outer[None, :]), axis=1)
        g = np.full(wx.shape, np.nan, dtype=np.float64)
        good = ~oob
        if np.any(good):
            g[good] = sample_points(
                prepared, wx[good].ravel(), wy[good].ravel(), settings.interpolation,
                backend=backend,
            ).reshape(-1, pcount)
        nonfinite = good & ~np.all(np.isfinite(g), axis=1)
        return g, oob, nonfinite

    for start in range(0, m, int(chunk)):
        stop = min(m, start + int(chunk))
        local = np.arange(start, stop)
        for _iteration in range(int(settings.max_iter)):
            active = local[status[local] == STATUS_RUNNING]
            if active.size == 0:
                break
            iterations[active] += 1
            g, oob, nonfinite = sample_rows(active, p[active])
            status[active[oob]] = STATUS_WARP_OUT_OF_BOUNDS
            status[active[nonfinite]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            ok = ~oob & ~nonfinite
            if not np.any(ok):
                continue
            a = active[ok]
            gg = g[ok]
            gmean = gg.sum(axis=1) / float(pcount)
            g_zm = gg - gmean[:, None]
            g_norm = np.sqrt((g_zm * g_zm).sum(axis=1))
            flat = ~np.isfinite(g_norm) | (g_norm < 1.0e-6)
            status[a[flat]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            if np.all(flat):
                continue
            a = a[~flat]
            g_zm = g_zm[~flat]
            g_norm = g_norm[~flat]
            r = rows[a]
            err = (f_norm[r] / g_norm)[:, None] * g_zm - f_zm[r]
            gxr = gxa[r]
            gyr = gya[r]
            b = np.stack([
                (gxr * err).sum(axis=1),
                (gxr * xi[None, :] * err).sum(axis=1),
                (gxr * eta[None, :] * err).sum(axis=1),
                (gyr * err).sum(axis=1),
                (gyr * xi[None, :] * err).sum(axis=1),
                (gyr * eta[None, :] * err).sum(axis=1),
            ], axis=1)
            dp = np.einsum("nij,nj->ni", hinv[r], b)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                a00 = 1.0 + dp[:, 1]
                a01 = dp[:, 2]
                a10 = dp[:, 4]
                a11 = 1.0 + dp[:, 5]
                det = a00 * a11 - a01 * a10
                # np.linalg.inv on the CPU raises only for an exactly singular
                # warp; a tiny determinant is inverted and the next sample
                # bounds / finiteness checks decide, so test det == 0 only.
                bad_update = ~np.all(np.isfinite(dp), axis=1) | ~np.isfinite(det) | (det == 0.0)
                inv00 = a11 / det
                inv01 = -a01 / det
                inv10 = -a10 / det
                inv11 = a00 / det
                pa = p[a]
                p00 = 1.0 + pa[:, 1]
                p01 = pa[:, 2]
                p10 = pa[:, 4]
                p11 = 1.0 + pa[:, 5]
                new00 = p00 * inv00 + p01 * inv10
                new01 = p00 * inv01 + p01 * inv11
                new10 = p10 * inv00 + p11 * inv10
                new11 = p10 * inv01 + p11 * inv11
                new_tx = pa[:, 0] - new00 * dp[:, 0] - new01 * dp[:, 3]
                new_ty = pa[:, 3] - new10 * dp[:, 0] - new11 * dp[:, 3]
                stop_sq = (
                    dp[:, 0] ** 2 + dp[:, 3] ** 2
                    + half * half * (dp[:, 1] ** 2 + dp[:, 2] ** 2 + dp[:, 4] ** 2 + dp[:, 5] ** 2)
                )
                stop_mag = np.sqrt(stop_sq)
            newp = np.column_stack([new_tx, new00 - 1.0, new01, new_ty, new10, new11 - 1.0])
            bad_update |= ~np.all(np.isfinite(newp), axis=1) | ~np.isfinite(stop_mag)
            good = ~bad_update
            p[a[good]] = newp[good]
            status[a[bad_update]] = STATUS_UPDATE_SINGULAR_OR_NONFINITE
            conv = good & (stop_mag < tol)
            converged[a[conv]] = True
            status[a[conv]] = STATUS_ACCEPTED_CONVERGED
        running = local[status[local] == STATUS_RUNNING]
        status[running] = STATUS_ACCEPTED_MAX_ITER
        # Score the exact warp that is returned (CPU: final sample_normalized()).
        acc = local[accepted_mask(status[local])]
        if acc.size:
            g, oob, nonfinite = sample_rows(acc, p[acc])
            status[acc[oob]] = STATUS_WARP_OUT_OF_BOUNDS
            status[acc[nonfinite]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            ok = ~oob & ~nonfinite
            if np.any(ok):
                a = acc[ok]
                gg = g[ok]
                gmean = gg.sum(axis=1) / float(pcount)
                g_zm = gg - gmean[:, None]
                g_norm = np.sqrt((g_zm * g_zm).sum(axis=1))
                flat = ~np.isfinite(g_norm) | (g_norm < 1.0e-6)
                status[a[flat]] = STATUS_CURRENT_NONFINITE_OR_FLAT
                a = a[~flat]
                if a.size:
                    r = rows[a]
                    diff = f_zm[r] / f_norm[r][:, None] - g_zm[~flat] / g_norm[~flat][:, None]
                    z = 1.0 - 0.5 * (diff * diff).sum(axis=1)
                    zncc[a] = z
                    low = ~np.isfinite(z) | (z < reject)
                    status[a[low]] = STATUS_LOW_ZNCC
    # A warp that passed the ZNCC gate but folds is not a deformation.
    mark_folded(status, p, int(precomp.half))
    return RefineResult(p=p, zncc=zncc, iterations=iterations, status=status, converged=converged)


def quadratic_increment_matrix(dq: np.ndarray) -> np.ndarray:
    """``(m, 6, 6)`` matrices of quadratic warps given in the solver order.

    The entries of ``_quadratic_warp_matrix`` of the product engine, each
    evaluated in its written order (Python precedence, left to right), for a
    batch ``dq`` ``(m, 12)`` ordered (u, du/dx, du/dy, d2u/dx2, d2u/dxdy,
    d2u/dy2, v, dv/dx, ...).  The matrix acts on the monomials (xi^2,
    xi*eta, eta^2, xi, eta, 1).
    """
    u, ux, uy, uxx, uxy, uyy, v, vx, vy, vxx, vxy, vyy = (dq[:, j] for j in range(12))
    a = 1.0 + ux
    b = uy
    c = vx
    d = 1.0 + vy
    matrix = np.zeros((dq.shape[0], 6, 6), dtype=np.float64)
    matrix[:, 0, 0] = a * a + u * uxx
    matrix[:, 0, 1] = 2.0 * a * b + 2.0 * u * uxy
    matrix[:, 0, 2] = b * b + u * uyy
    matrix[:, 0, 3] = 2.0 * u * a
    matrix[:, 0, 4] = 2.0 * u * b
    matrix[:, 0, 5] = u * u
    matrix[:, 1, 0] = a * c + 0.5 * (u * vxx + v * uxx)
    matrix[:, 1, 1] = a * d + b * c + u * vxy + v * uxy
    matrix[:, 1, 2] = b * d + 0.5 * (u * vyy + v * uyy)
    matrix[:, 1, 3] = u * c + v * a
    matrix[:, 1, 4] = u * d + v * b
    matrix[:, 1, 5] = u * v
    matrix[:, 2, 0] = c * c + v * vxx
    matrix[:, 2, 1] = 2.0 * c * d + 2.0 * v * vxy
    matrix[:, 2, 2] = d * d + v * vyy
    matrix[:, 2, 3] = 2.0 * v * c
    matrix[:, 2, 4] = 2.0 * v * d
    matrix[:, 2, 5] = v * v
    matrix[:, 3, 0] = 0.5 * uxx
    matrix[:, 3, 1] = uxy
    matrix[:, 3, 2] = 0.5 * uyy
    matrix[:, 3, 3] = a
    matrix[:, 3, 4] = b
    matrix[:, 3, 5] = u
    matrix[:, 4, 0] = 0.5 * vxx
    matrix[:, 4, 1] = vxy
    matrix[:, 4, 2] = 0.5 * vyy
    matrix[:, 4, 3] = c
    matrix[:, 4, 4] = d
    matrix[:, 4, 5] = v
    matrix[:, 5, 5] = 1.0
    return matrix


def compose_quadratic(q: np.ndarray, increment_inverse: np.ndarray) -> np.ndarray:
    """New warps ``W(q) . W(dq)^-1`` from the inverted increment matrices.

    Only rows 3 and 4 of ``M(q) @ M(dq)^-1`` hold the composed warp (rows
    0-2 are its truncated squares), so only they are formed.  Each entry is
    ``M(q)[r, 0] * inv[0, j]`` plus the products of k = 1..5 added in that
    order, and the warp is read back as the CPU's ``_icgn_refine_quadratic``
    does (second derivatives are twice rows 3 and 4 at columns 0 and 2).
    Returns ``(m, 12)`` in the solver order.
    """
    rows = (
        (0.5 * q[:, 3], q[:, 4], 0.5 * q[:, 5], 1.0 + q[:, 1], q[:, 2], q[:, 0]),
        (0.5 * q[:, 9], q[:, 10], 0.5 * q[:, 11], q[:, 7], 1.0 + q[:, 8], q[:, 6]),
    )
    composed = []
    for row in rows:
        total = row[0][:, None] * increment_inverse[:, 0, :]
        for k in range(1, 6):
            total = total + row[k][:, None] * increment_inverse[:, k, :]
        composed.append(total)
    c3, c4 = composed
    return np.column_stack([
        c3[:, 5], c3[:, 3] - 1.0, c3[:, 4], 2.0 * c3[:, 0], c3[:, 1], 2.0 * c3[:, 2],
        c4[:, 5], c4[:, 3], c4[:, 4] - 1.0, 2.0 * c4[:, 0], c4[:, 1], 2.0 * c4[:, 2],
    ])


def _refine_batch_quadratic(
    prepared: np.ndarray,
    image_shape: tuple[int, int],
    settings: ICGNSettings,
    precomp: ReferencePrecomp,
    rows: np.ndarray,
    origin_x: np.ndarray,
    origin_y: np.ndarray,
    initial_p: np.ndarray,
    seed_valid: np.ndarray,
    *,
    backend: str,
    chunk: int,
) -> RefineResult:
    """``refine_batch`` for the quadratic shape (the CPU's ``_icgn_refine_quadratic``).

    ``initial_p`` and the returned ``p`` have twelve columns: the affine six
    followed by the six second derivatives.  The solver works in the CPU's
    order (``QUADRATIC_SOLVER_ORDER``).  Per iteration: samples at
    ``x0 + xi + q0 + q1 xi + q2 eta + q3 xi^2/2 + q4 xi eta + q5 eta^2/2``
    (likewise y), evaluated left to right; the twelve sums of the
    steepest-descent images times the ZNSSD error; ``dq = H^-1 b``; the
    Gauss-Jordan inverse of the 6x6 increment matrix (singular only for an
    exactly zero or non-finite pivot, as LAPACK in the CPU's
    ``np.linalg.inv``); rows 3 and 4 of the composition; and the early-stop
    norm ``sqrt(dq0^2 + dq6^2 + (h dq1)^2 + (h dq2)^2 + (h dq7)^2 + (h dq8)^2
    + (h^2/2 dq3)^2 + (h^2 dq4)^2 + (h^2/2 dq5)^2 + (h^2/2 dq9)^2 + (h^2 dq10)^2
    + (h^2/2 dq11)^2)`` summed in that order, h the half width.  Statuses,
    bounds (inner (ss-2)^2 pixels inside the image) and the final resample are
    those of the affine ``refine_batch``.
    """
    rows = np.asarray(rows, dtype=np.int64)
    m = rows.size
    height, width = (int(v) for v in image_shape)
    xi = precomp.xi
    eta = precomp.eta
    pcount = xi.size
    half = float(precomp.half)
    h2 = half * half
    xx = 0.5 * xi * xi
    xy = xi * eta
    yy = 0.5 * eta * eta
    p = np.array(initial_p, dtype=np.float64, copy=True).reshape(m, 12)
    order = list(QUADRATIC_SOLVER_ORDER)
    q = p[:, order].copy()
    ox = np.asarray(origin_x, dtype=np.float64).reshape(m)
    oy = np.asarray(origin_y, dtype=np.float64).reshape(m)
    status = np.full(m, STATUS_RUNNING, dtype=np.uint8)
    pre_status = precomp.status[rows]
    status[pre_status != STATUS_RUNNING] = pre_status[pre_status != STATUS_RUNNING]
    seed_ok = np.asarray(seed_valid, dtype=bool).reshape(m) & np.all(np.isfinite(p), axis=1)
    seed_ok &= np.isfinite(ox) & np.isfinite(oy)
    status[(status == STATUS_RUNNING) & ~seed_ok] = STATUS_SEED_INVALID
    zncc = np.full(m, np.nan, dtype=np.float64)
    iterations = np.zeros(m, dtype=np.int32)
    converged = np.zeros(m, dtype=bool)
    f_zm = precomp.f_zm
    gxa = precomp.gx
    gya = precomp.gy
    f_norm = precomp.f_norm
    hinv = precomp.hinv
    tol = float(settings.conv_tol)
    reject = float(settings.reject_zncc)
    outer = (np.abs(xi) >= half) | (np.abs(eta) >= half)

    def sample_rows(sel_rows: np.ndarray, qw: np.ndarray):
        """Return (g (k,P) float64, bad_oob (k,), bad_nonfinite (k,))."""
        wx = (ox[sel_rows, None] + xi[None, :] + qw[:, 0:1] + qw[:, 1:2] * xi[None, :]
              + qw[:, 2:3] * eta[None, :] + qw[:, 3:4] * xx[None, :]
              + qw[:, 4:5] * xy[None, :] + qw[:, 5:6] * yy[None, :])
        wy = (oy[sel_rows, None] + eta[None, :] + qw[:, 6:7] + qw[:, 7:8] * xi[None, :]
              + qw[:, 8:9] * eta[None, :] + qw[:, 9:10] * xx[None, :]
              + qw[:, 10:11] * xy[None, :] + qw[:, 11:12] * yy[None, :])
        finite = np.isfinite(wx) & np.isfinite(wy)
        inb = (wx >= 0.0) & (wx <= width - 1.0) & (wy >= 0.0) & (wy <= height - 1.0)
        oob = ~np.all(finite & (inb | outer[None, :]), axis=1)
        g = np.full(wx.shape, np.nan, dtype=np.float64)
        good = ~oob
        if np.any(good):
            g[good] = sample_points(
                prepared, wx[good].ravel(), wy[good].ravel(), settings.interpolation,
                backend=backend,
            ).reshape(-1, pcount)
        nonfinite = good & ~np.all(np.isfinite(g), axis=1)
        return g, oob, nonfinite

    for start in range(0, m, int(chunk)):
        stop = min(m, start + int(chunk))
        local = np.arange(start, stop)
        for _iteration in range(int(settings.max_iter)):
            active = local[status[local] == STATUS_RUNNING]
            if active.size == 0:
                break
            iterations[active] += 1
            g, oob, nonfinite = sample_rows(active, q[active])
            status[active[oob]] = STATUS_WARP_OUT_OF_BOUNDS
            status[active[nonfinite]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            ok = ~oob & ~nonfinite
            if not np.any(ok):
                continue
            a = active[ok]
            gg = g[ok]
            gmean = gg.sum(axis=1) / float(pcount)
            g_zm = gg - gmean[:, None]
            g_norm = np.sqrt((g_zm * g_zm).sum(axis=1))
            flat = ~np.isfinite(g_norm) | (g_norm < 1.0e-6)
            status[a[flat]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            if np.all(flat):
                continue
            a = a[~flat]
            g_zm = g_zm[~flat]
            g_norm = g_norm[~flat]
            r = rows[a]
            err = (f_norm[r] / g_norm)[:, None] * g_zm - f_zm[r]
            gxr = gxa[r]
            gyr = gya[r]
            b = np.stack([
                (gxr * err).sum(axis=1),
                (gxr * xi[None, :] * err).sum(axis=1),
                (gxr * eta[None, :] * err).sum(axis=1),
                (gxr * xx[None, :] * err).sum(axis=1),
                (gxr * xy[None, :] * err).sum(axis=1),
                (gxr * yy[None, :] * err).sum(axis=1),
                (gyr * err).sum(axis=1),
                (gyr * xi[None, :] * err).sum(axis=1),
                (gyr * eta[None, :] * err).sum(axis=1),
                (gyr * xx[None, :] * err).sum(axis=1),
                (gyr * xy[None, :] * err).sum(axis=1),
                (gyr * yy[None, :] * err).sum(axis=1),
            ], axis=1)
            dq = np.einsum("nij,nj->ni", hinv[r], b)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                increment_inverse, singular = _gauss_jordan_inverse(
                    quadratic_increment_matrix(dq), gate=())
                newq = compose_quadratic(q[a], increment_inverse)
                stop_sq = (
                    dq[:, 0] ** 2 + dq[:, 6] ** 2
                    + (half * dq[:, 1]) ** 2 + (half * dq[:, 2]) ** 2
                    + (half * dq[:, 7]) ** 2 + (half * dq[:, 8]) ** 2
                    + (0.5 * h2 * dq[:, 3]) ** 2 + (h2 * dq[:, 4]) ** 2
                    + (0.5 * h2 * dq[:, 5]) ** 2
                    + (0.5 * h2 * dq[:, 9]) ** 2 + (h2 * dq[:, 10]) ** 2
                    + (0.5 * h2 * dq[:, 11]) ** 2
                )
                stop_mag = np.sqrt(stop_sq)
            bad_update = (~np.all(np.isfinite(dq), axis=1) | singular
                          | ~np.all(np.isfinite(newq), axis=1) | ~np.isfinite(stop_mag))
            good = ~bad_update
            q[a[good]] = newq[good]
            status[a[bad_update]] = STATUS_UPDATE_SINGULAR_OR_NONFINITE
            conv = good & (stop_mag < tol)
            converged[a[conv]] = True
            status[a[conv]] = STATUS_ACCEPTED_CONVERGED
        running = local[status[local] == STATUS_RUNNING]
        status[running] = STATUS_ACCEPTED_MAX_ITER
        # Score the exact warp that is returned (CPU: final sample_normalized()).
        acc = local[accepted_mask(status[local])]
        if acc.size:
            g, oob, nonfinite = sample_rows(acc, q[acc])
            status[acc[oob]] = STATUS_WARP_OUT_OF_BOUNDS
            status[acc[nonfinite]] = STATUS_CURRENT_NONFINITE_OR_FLAT
            ok = ~oob & ~nonfinite
            if np.any(ok):
                a = acc[ok]
                gg = g[ok]
                gmean = gg.sum(axis=1) / float(pcount)
                g_zm = gg - gmean[:, None]
                g_norm = np.sqrt((g_zm * g_zm).sum(axis=1))
                flat = ~np.isfinite(g_norm) | (g_norm < 1.0e-6)
                status[a[flat]] = STATUS_CURRENT_NONFINITE_OR_FLAT
                a = a[~flat]
                if a.size:
                    r = rows[a]
                    diff = f_zm[r] / f_norm[r][:, None] - g_zm[~flat] / g_norm[~flat][:, None]
                    z = 1.0 - 0.5 * (diff * diff).sum(axis=1)
                    zncc[a] = z
                    low = ~np.isfinite(z) | (z < reject)
                    status[a[low]] = STATUS_LOW_ZNCC
    p_out = q[:, order]
    # A warp that passed the ZNCC gate but folds is not a deformation.
    mark_folded(status, p_out, int(precomp.half))
    return RefineResult(p=p_out, zncc=zncc, iterations=iterations, status=status,
                        converged=converged)


def shift_quadratic_prediction(u, v, p, dx, dy):
    """Re-expand neighbours' quadratic warps at an offset (``shift_quadratic_warp``).

    ``u``/``v`` are the neighbours' total displacements, ``p`` their
    ``(k, 12)`` warps (affine six, then the second derivatives) and
    ``dx``/``dy`` the reference offsets from each neighbour to its target.
    Returns ``(u_pred, v_pred, (k, 10) gradients and second derivatives)``,
    the latter ordered (du/dx, du/dy, dv/dx, dv/dy, d2u/dx2, d2u/dxdy,
    d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2), with the product's operation order:
    ``u + ux dx + uy dy + 0.5 uxx dx dx + uxy dx dy + 0.5 uyy dy dy`` from
    the left, and ``ux + uxx dx + uxy dy`` for each first derivative.
    """
    ux, uy, vx, vy = p[:, 1], p[:, 2], p[:, 4], p[:, 5]
    uxx, uxy, uyy = p[:, 6], p[:, 7], p[:, 8]
    vxx, vxy, vyy = p[:, 9], p[:, 10], p[:, 11]
    u_pred = u + ux * dx + uy * dy + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy
    v_pred = v + vx * dx + vy * dy + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy
    rest = np.column_stack([
        ux + uxx * dx + uxy * dy,
        uy + uxy * dx + uyy * dy,
        vx + vxx * dx + vxy * dy,
        vy + vxy * dx + vyy * dy,
        uxx, uxy, uyy, vxx, vxy, vyy,
    ])
    return u_pred, v_pred, rest


# ------------------------------------------------------------ orchestration
def search_boundary_mask(
    compact: CompactZNCCResult,
    geometry: ZNCCGeometry,
    center_x: np.ndarray,
    center_y: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Return which integer peaks saturate the configured search range.

    Reproduces ``OpenCVBackend._peak_on_response_boundary``: a peak on the
    first/last response cell is rejected unless that edge is the physical
    image edge; a one-cell response is always rejected.  Invalid rows are
    not flagged here.
    """
    height, width = (int(v) for v in image_shape)
    half = geometry.half
    sr = geometry.search_range
    cx = np.asarray(center_x, dtype=np.int64)
    cy = np.asarray(center_y, dtype=np.int64)
    bounds = np.asarray(compact.response_bounds, dtype=np.int64)
    px = np.asarray(compact.peak_x, dtype=np.int64)
    py = np.asarray(compact.peak_y, dtype=np.int64)
    local_x = px - bounds[:, 0]
    local_y = py - bounds[:, 2]
    rw = bounds[:, 1] - bounds[:, 0]
    rh = bounds[:, 3] - bounds[:, 2]
    clipped_left = (cx - half - sr) < 0
    clipped_right = (cx + half + sr + 1) > width
    clipped_top = (cy - half - sr) < 0
    clipped_bottom = (cy + half + sr + 1) > height
    boundary = (
        (rw <= 1) | (rh <= 1)
        | ((local_x <= 0) & ~clipped_left)
        | ((local_y <= 0) & ~clipped_top)
        | ((local_x >= rw - 1) & ~clipped_right)
        | ((local_y >= rh - 1) & ~clipped_bottom)
    )
    return boundary & np.asarray(compact.valid, dtype=bool)


def grid_shape_from_centers(centers: np.ndarray) -> tuple[int, int]:
    """Return ``(rows, cols)`` of a row-major rectangular centre grid.

    Raises ``ValueError`` when the centres are not the raveled meshgrid of
    unique x and y coordinates (the product's grid layout).
    """
    pts = np.asarray(centers, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("centers must have shape (N, 2)")
    xs = np.unique(pts[:, 0])
    ys = np.unique(pts[:, 1])
    rows, cols = ys.size, xs.size
    if rows * cols != pts.shape[0]:
        raise ValueError("centers do not form a rectangular grid")
    xx, yy = np.meshgrid(xs, ys)
    if not (np.array_equal(xx.ravel(), pts[:, 0]) and np.array_equal(yy.ravel(), pts[:, 1])):
        raise ValueError("centers are not in row-major grid order")
    return int(rows), int(cols)


@dataclass
class ICGNFrameResult:
    """Per-subset outcome of one frame (length N, input-centre order)."""

    origin_x: np.ndarray      # (N,) integer warp origin used for the returned warp
    origin_y: np.ndarray
    p: np.ndarray             # (N, 6) warp relative to the origin; (N, 12) quadratic
    zncc: np.ndarray          # (N,)
    status: np.ndarray        # (N,) uint8
    iterations: np.ndarray    # (N,) int32
    retry_rounds: int
    rescued: int
    candidate_state: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    candidate_triggered: int = 0
    candidate_switched: int = 0

    def __post_init__(self) -> None:
        if self.candidate_state.size == 0:
            self.candidate_state = np.zeros(len(self.status), dtype=np.int8)

    @property
    def accepted(self) -> np.ndarray:
        return accepted_mask(self.status)


def run_fixed_reference_icgn(
    compact: CompactZNCCResult,
    geometry: ZNCCGeometry,
    centers: np.ndarray,
    precomp: ReferencePrecomp,
    prepared_current: np.ndarray,
    image_shape: tuple[int, int],
    settings: ICGNSettings,
    *,
    refine: Optional[RefineFunction] = None,
    candidate_fn: Optional[Callable[[np.ndarray], list[tuple[float, list[tuple[int, int, float]]]]]] = None,
    grid_shape: Optional[tuple[int, int]] = None,
    backend: str = "auto",
) -> ICGNFrameResult:
    """Run the first pass and the neighbour-seeded retry for one frame.

    ``compact`` is the integer ZNCC result of the frame; ``centers`` the
    supplied reference centres (``(N, 2)``); ``precomp`` the fixed-reference
    invariants for their rounded positions.  ``refine`` defaults to the NumPy
    ``refine_batch``; the CUDA backend passes its own implementation.  With
    the quadratic shape every start has twelve values (zero second
    derivatives for the first pass and the candidates) and a retry is
    predicted through the neighbour's quadratic warp, as
    ``shift_quadratic_warp`` does on the CPU.
    """
    refine_fn = refine if refine is not None else refine_batch
    width_p = p_width(settings.shape)
    pts = np.asarray(centers, dtype=np.float64)
    n = pts.shape[0]
    height, width = (int(v) for v in image_shape)
    half = precomp.half
    sr = geometry.search_range
    tx = precomp.center_x
    ty = precomp.center_y
    valid = np.asarray(compact.valid, dtype=bool)
    boundary = search_boundary_mask(compact, geometry, tx, ty, image_shape)
    px = np.asarray(compact.peak_x, dtype=np.int64)
    py = np.asarray(compact.peak_y, dtype=np.int64)
    origin_x = (tx + (px - sr)).astype(np.float64)
    origin_y = (ty + (py - sr)).astype(np.float64)
    seed_valid = valid & ~boundary & precomp.usable
    all_rows = np.arange(n)
    first_start = np.zeros((n, width_p), dtype=np.float64)
    first = refine_fn(
        prepared_current, image_shape, settings, precomp, all_rows,
        origin_x, origin_y, first_start, seed_valid,
        backend=backend,
    )
    p = np.array(first.p, dtype=np.float64)
    zncc = np.array(first.zncc, dtype=np.float64)
    status = np.array(first.status, dtype=np.uint8)
    # The first pass starts at the integer peak: a warp that left it is
    # another match than the one the search chose.
    mark_moved_from_start(status, p, first_start)
    iterations = np.array(first.iterations, dtype=np.int32)
    status[~valid] = STATUS_SEED_INVALID
    status[valid & boundary] = STATUS_SEARCH_BOUNDARY
    ok = accepted_mask(status)
    candidate_state = np.zeros(n, dtype=np.int8)
    if (settings.candidate_switch and settings.interpolation == "bspline5"
            and candidate_fn is not None and compact.outside_max is not None):
        score64 = np.asarray(compact.score, dtype=np.float64)
        outside64 = np.asarray(compact.outside_max, dtype=np.float64)
        pre = ok & np.isfinite(score64) & (
            outside64 >= score64 - settings.candidate_trigger_delta - CANDIDATE_BOUND_SLACK
        )
        pre_rows = np.flatnonzero(pre)
        valid_count = int(np.count_nonzero(valid))
        if pre_rows.size:
            results = recompute_candidates_in_chunks(candidate_fn, pre_rows, valid_count)
            candidate_rows, candidate_x, candidate_y, candidate_scores = [], [], [], []
            for raw_i, (rank1_score, candidates) in zip(pre_rows, results):
                i = int(raw_i)
                if not candidates or candidates[0][2] < rank1_score - settings.candidate_trigger_delta:
                    continue
                candidate_state[i] = 1
                for x, y, score_value in candidates:
                    candidate_rows.append(i)
                    candidate_x.append(x)
                    candidate_y.append(y)
                    candidate_scores.append(score_value)
            if candidate_rows:
                cand_rows = np.asarray(candidate_rows, dtype=np.int64)
                cand_x = np.asarray(candidate_x, dtype=np.int32)
                cand_y = np.asarray(candidate_y, dtype=np.int32)
                cand_score = np.asarray(candidate_scores, dtype=np.float32)
                # Reuse the existing boundary rule on a compact candidate batch.
                candidate_compact = CompactZNCCResult(
                    peak_x=cand_x, peak_y=cand_y, score=cand_score,
                    cross=np.repeat(cand_score[:, None], 5, axis=1),
                    valid=np.ones(len(cand_rows), dtype=bool), actual_device="candidate",
                    chunk_size=1, kernel_ms=0.0,
                    response_bounds=np.asarray(compact.response_bounds)[cand_rows],
                )
                keep = ~search_boundary_mask(candidate_compact, geometry, tx[cand_rows], ty[cand_rows], image_shape)
                cand_rows, cand_x, cand_y = cand_rows[keep], cand_x[keep], cand_y[keep]
                if cand_rows.size:
                    x0 = (tx[cand_rows] + (cand_x - sr)).astype(np.float64)
                    y0 = (ty[cand_rows] + (cand_y - sr)).astype(np.float64)
                    cand_start = np.zeros((len(cand_rows), width_p), dtype=np.float64)
                    result = refine_fn(
                        prepared_current, image_shape, settings, precomp, cand_rows,
                        x0, y0, cand_start,
                        np.ones(len(cand_rows), dtype=bool), backend=backend,
                    )
                    # Each competing peak is a start matched in this image.
                    mark_moved_from_start(result.status, result.p, cand_start)
                    acc = accepted_mask(result.status)
                    best = {}
                    for j, raw_i in enumerate(cand_rows):
                        i = int(raw_i)
                        if acc[j] and (i not in best or float(result.zncc[j]) > float(result.zncc[best[i]])):
                            best[i] = j
                    for i, j in best.items():
                        best_z = float(result.zncc[j])
                        if (best_z >= settings.candidate_min_zncc
                                and best_z >= float(zncc[i]) + settings.candidate_min_gain):
                            origin_x[i], origin_y[i] = x0[j], y0[j]
                            p[i], zncc[i] = result.p[j], result.zncc[j]
                            status[i], iterations[i] = result.status[j], result.iterations[j]
                            candidate_state[i] = 2
    rounds = 0
    rescued = 0
    if settings.seed_retry and settings.seed_retry_max_rounds > 0:
        if grid_shape is None:
            grid_shape = grid_shape_from_centers(pts)
        rows_count, cols_count = grid_shape
        if rows_count * cols_count != n:
            raise ValueError("grid_shape does not match the number of centres")
        retryable = valid & ~boundary & precomp.usable
        tpx = pts[:, 0]
        tpy = pts[:, 1]
        u_total = (origin_x + p[:, 0]) - tpx
        v_total = (origin_y + p[:, 3]) - tpy
        znc = np.where(ok, zncc, 0.0)
        for _round in range(int(settings.seed_retry_max_rounds)):
            pending = np.flatnonzero(~ok & retryable)
            if pending.size == 0:
                break
            rows_i = pending // cols_count
            cols_i = pending % cols_count
            best_n = np.full(pending.size, -1, dtype=np.int64)
            best_z = np.full(pending.size, -np.inf, dtype=np.float64)
            for dr, dc in NEIGHBOUR_OFFSETS:
                rr = rows_i + dr
                cc = cols_i + dc
                inside = (rr >= 0) & (rr < rows_count) & (cc >= 0) & (cc < cols_count)
                j = np.where(inside, rr * cols_count + cc, 0)
                cand = inside & ok[j]
                z = np.where(cand, znc[j], -np.inf)
                better = cand & (z > best_z)
                best_z = np.where(better, z, best_z)
                best_n = np.where(better, j, best_n)
            has_seed = best_n >= 0
            if not np.any(has_seed):
                break
            i = pending[has_seed]
            nb = best_n[has_seed]
            dx = tpx[i] - tpx[nb]
            dy = tpy[i] - tpy[nb]
            if width_p == 12:
                # The neighbour's quadratic warp re-expanded at the target:
                # displacement, gradients and second derivatives there.
                u_pred, v_pred, shifted = shift_quadratic_prediction(
                    u_total[nb], v_total[nb], p[nb], dx, dy)
                ux_n, uy_n, vx_n, vy_n = (shifted[:, j] for j in range(4))
                second = shifted[:, 4:10]
            else:
                ux_n = p[nb, 1]
                uy_n = p[nb, 2]
                vx_n = p[nb, 4]
                vy_n = p[nb, 5]
                u_pred = u_total[nb] + ux_n * dx + uy_n * dy
                v_pred = v_total[nb] + vx_n * dx + vy_n * dy
            ru = np.rint(u_pred)
            rv = np.rint(v_pred)
            x0 = tx[i].astype(np.float64) + ru
            y0 = ty[i].astype(np.float64) + rv
            fits = (
                np.isfinite(x0) & np.isfinite(y0)
                & (x0 - half >= 0) & (x0 + half < width) & (y0 - half >= 0) & (y0 + half < height)
            )
            p_init = np.column_stack([u_pred - ru, ux_n, uy_n, v_pred - rv, vx_n, vy_n])
            if width_p == 12:
                p_init = np.column_stack([p_init, second])
            result = refine_fn(
                prepared_current, image_shape, settings, precomp, i,
                x0, y0, p_init, fits, backend=backend,
            )
            acc = accepted_mask(result.status)
            u_new = (x0 + result.p[:, 0]) - tpx[i]
            v_new = (y0 + result.p[:, 3]) - tpy[i]
            with np.errstate(invalid="ignore"):
                dev = np.hypot(u_new - u_pred, v_new - v_pred)
            acc &= np.isfinite(dev) & (dev <= float(settings.seed_retry_max_dev))
            rounds += 1
            if not np.any(acc):
                break
            w = i[acc]
            origin_x[w] = x0[acc]
            origin_y[w] = y0[acc]
            p[w] = result.p[acc]
            zncc[w] = result.zncc[acc]
            status[w] = result.status[acc]
            iterations[w] = result.iterations[acc]
            ok[w] = True
            u_total[w] = u_new[acc]
            v_total[w] = v_new[acc]
            znc[w] = result.zncc[acc]
            rescued += int(acc.sum())
    return ICGNFrameResult(
        origin_x, origin_y, p, zncc, status, iterations, rounds, rescued,
        candidate_state=candidate_state,
        candidate_triggered=int(np.count_nonzero(candidate_state)),
        candidate_switched=int(np.count_nonzero(candidate_state == 2)),
    )


def rows_from_result(result: ICGNFrameResult, centers: np.ndarray, center_x: np.ndarray, center_y: np.ndarray) -> np.ndarray:
    """Assemble the ``(N, 12)`` float64 result rows for the product engine.

    Accepted rows carry the matched centre in the product CPU's arithmetic
    order (``cx_f = x0 + u``; ``new_cx = tpx + (cx_f - tx)``), the total
    displacement ``new_cx - tpx``, the final ZNCC and the four affine
    gradients.  Rejected rows carry NaN in every numeric column except
    ``status`` and ``iterations``.  ``index`` always equals the row number.
    """
    pts = np.asarray(centers, dtype=np.float64)
    n = pts.shape[0]
    tx = np.asarray(center_x, dtype=np.float64)
    ty = np.asarray(center_y, dtype=np.float64)
    rows = np.full((n, ROW_WIDTH), np.nan, dtype=np.float64)
    rows[:, 0] = np.arange(n, dtype=np.float64)
    acc = result.accepted
    cx_f = result.origin_x + result.p[:, 0]
    cy_f = result.origin_y + result.p[:, 3]
    new_cx = pts[:, 0] + (cx_f - tx)
    new_cy = pts[:, 1] + (cy_f - ty)
    rows[acc, 1] = new_cx[acc] - pts[acc, 0]
    rows[acc, 2] = new_cy[acc] - pts[acc, 1]
    rows[acc, 3] = new_cx[acc]
    rows[acc, 4] = new_cy[acc]
    rows[acc, 5] = result.zncc[acc]
    rows[acc, 6] = result.p[acc, 1]
    rows[acc, 7] = result.p[acc, 2]
    rows[acc, 8] = result.p[acc, 4]
    rows[acc, 9] = result.p[acc, 5]
    rows[:, 10] = result.status.astype(np.float64)
    rows[:, 11] = result.iterations.astype(np.float64)
    return rows


__all__ = [
    "BSPLINE_INTERPOLATIONS",
    "ICGNFrameResult",
    "ICGNSettings",
    "INTERPOLATIONS",
    "NEIGHBOUR_OFFSETS",
    "PEAK_MOVE_LIMIT",
    "P_WIDTHS",
    "QUADRATIC_SOLVER_ORDER",
    "ROW_COLUMNS",
    "ROW_WIDTH",
    "RefineResult",
    "ReferencePrecomp",
    "SHAPES",
    "STATUS_NAMES",
    "accepted_mask",
    "compose_quadratic",
    "grid_shape_from_centers",
    "mark_folded",
    "mark_moved_from_start",
    "p_width",
    "prepare_current",
    "prepare_reference",
    "quadratic_increment_matrix",
    "reference_edges",
    "refine_batch",
    "rows_from_result",
    "run_fixed_reference_icgn",
    "sample_points",
    "search_boundary_mask",
    "shift_quadratic_prediction",
    "subset_offsets",
    "template_gradients",
    "warp_min_jacobian_det",
]
